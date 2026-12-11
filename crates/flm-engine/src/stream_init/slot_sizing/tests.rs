use flm_stream::{
    SlotSizingDecision::{DeriveFromModel, HonourRequested},
    adaptive::{AdaptiveBudgetController, UmaAllocationAccounting},
};

use super::{
    ANDROID_MAX_POST_POOL_TRANSIENT_BYTES, IOS_PREFERRED_MIN_POST_POOL_TRANSIENT_BYTES,
    MIN_MEM_AVAILABLE_FOR_EMBED_WILLNEED_BYTES, MOBILE_POST_POOL_TRANSIENT_BYTES,
    PostPreloadEvictScope, PostPreloadPageCacheActions, PostPreloadPageCacheInputs,
    PostTrunkSlotLimits, android_post_pool_transient_reserve_bytes,
    compute_android_tier1_targets_post_reserve, derive_post_preload_page_cache_actions,
    derive_post_trunk_slot_cap_from_limits,
    gguf_mapped::{
        MemoryProbeMode, RoutedExpertBacking, advise_zero_copy_mapped_routed_experts_dontneed,
        model_has_zero_copy_mapped_routed_experts,
        should_apply_zero_copy_gguf_live_cap_in_pool_alloc,
    },
    ios_post_pool_transient_reserve_bytes, ios_tier1_slot_pool_bytes,
    is_significant_slot_shortfall, resolve_slot_count,
};
use crate::stream_init::{
    BrowserClassSDispatchPlan, ClassSPoolTopology, PostPreloadModeInputs, PreloadResidencyState,
    StreamPoolBacking, StreamTargetPlatform, normalize_post_preload_stream_mode_for_target,
};

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;
const SLOT_BYTES_8B: usize = 1_363_968;
const SLOT_BYTES_35B: usize = 1_810_432;
const PLANNED_SLOTS_8B: usize = 2944;
const PLANNED_SLOTS_35B: usize = 1760;
const STARVED_FLOOR_SLOTS: usize = 16;
const TOTAL_EXPERTS_8B: usize = 2944;
const TOTAL_EXPERTS_35B: usize = 10_240;

#[test]
fn honour_requested_does_not_shrink_to_engine_local_replan() {
    assert_eq!(
        resolve_slot_count(
            HonourRequested,
            PLANNED_SLOTS_8B,
            STARVED_FLOOR_SLOTS,
            TOTAL_EXPERTS_8B
        ),
        PLANNED_SLOTS_8B
    );
    assert_eq!(
        resolve_slot_count(
            HonourRequested,
            PLANNED_SLOTS_35B,
            STARVED_FLOOR_SLOTS,
            TOTAL_EXPERTS_35B
        ),
        PLANNED_SLOTS_35B
    );
}

#[test]
fn derive_from_model_and_bounds_clamp() {
    assert_eq!(
        resolve_slot_count(
            DeriveFromModel,
            PLANNED_SLOTS_8B,
            STARVED_FLOOR_SLOTS,
            TOTAL_EXPERTS_8B
        ),
        STARVED_FLOOR_SLOTS
    );
    assert_eq!(
        resolve_slot_count(
            HonourRequested,
            TOTAL_EXPERTS_8B * 2,
            STARVED_FLOOR_SLOTS,
            TOTAL_EXPERTS_8B
        ),
        TOTAL_EXPERTS_8B
    );
    assert_eq!(
        resolve_slot_count(DeriveFromModel, PLANNED_SLOTS_8B, 0, TOTAL_EXPERTS_8B),
        1
    );
}

#[test]
fn test_post_trunk_slot_cap_scales_dynamically_across_unknown_hardware_tiers() {
    let post_trunk_avail_mib = [1_200u64, 2_200, 3_100, 4_500, 6_000, 10_000, 18_000];
    let state_floor = 180 * MIB;

    let mut prev_8b = 0usize;
    let mut prev_35b = 0usize;
    for avail_mib in post_trunk_avail_mib {
        let avail = Some(avail_mib * MIB);
        let slots_8b = derive_post_trunk_slot_cap_from_limits(&PostTrunkSlotLimits {
            candidate_slots: 2944,
            total_experts: 2944,
            slot_bytes: SLOT_BYTES_8B,
            num_experts_per_tok: 8,
            moe_layers: 23,
            single_arena_cap: 1600,
            live_avail_bytes: avail,
            state_floor_bytes: state_floor,
            context_reserve_bytes: 0,
            fill_live_budget: false,
            mobile_budget: false,
            tier1_cap_bytes: None,
            is_configured_budget: false,
            discrete_vram_budget: false,
        });
        let slots_35b = derive_post_trunk_slot_cap_from_limits(&PostTrunkSlotLimits {
            candidate_slots: 3500,
            total_experts: 10_240,
            slot_bytes: SLOT_BYTES_35B,
            num_experts_per_tok: 8,
            moe_layers: 40,
            single_arena_cap: 1200,
            live_avail_bytes: avail,
            state_floor_bytes: state_floor,
            context_reserve_bytes: 0,
            fill_live_budget: false,
            mobile_budget: false,
            tier1_cap_bytes: None,
            is_configured_budget: false,
            discrete_vram_budget: false,
        });
        assert!((16..=2944).contains(&slots_8b));
        assert!((16..=10_240).contains(&slots_35b));
        assert!(slots_8b >= prev_8b);
        assert!(slots_35b >= prev_35b);
        prev_8b = slots_8b;
        prev_35b = slots_35b;
    }
}

/// iPhone 16 Pro, edge0-8b (run 6): 2.23 GB live after the trunk loaded.
const EDGE0_8B_SLOT_BYTES: usize = 1_327_104;
const IPHONE_LIVE_AVAIL: u64 = 2_230_000_000;
const PIXEL_FOLD_12GB_TOTAL_RAM: u64 = 12 * GIB;
const PIXEL_FOLD_POST_TRUNK_HEADROOM: u64 = 4_040_000_000;
const PIXEL_FOLD_RSS_ANON: u64 = 320 * MIB;
const STATE_FLOOR: u64 = 180 * MIB;
const CONTEXT_RESERVE: u64 = 56 * MIB;

fn edge0_8b_limits(
    live_avail_bytes: u64,
    fill_live_budget: bool,
    is_configured_budget: bool,
) -> PostTrunkSlotLimits {
    PostTrunkSlotLimits {
        candidate_slots: 1070,
        total_experts: TOTAL_EXPERTS_8B,
        slot_bytes: EDGE0_8B_SLOT_BYTES,
        num_experts_per_tok: 8,
        moe_layers: 23,
        single_arena_cap: 800,
        live_avail_bytes: Some(live_avail_bytes),
        state_floor_bytes: STATE_FLOOR,
        context_reserve_bytes: CONTEXT_RESERVE,
        fill_live_budget,
        mobile_budget: fill_live_budget,
        tier1_cap_bytes: None,
        is_configured_budget,
        discrete_vram_budget: false,
    }
}

fn pool_bytes(slots: usize) -> u64 {
    let Ok(slots_u64) = u64::try_from(slots) else {
        return u64::MAX;
    };
    let Ok(stride_u64) = u64::try_from(EDGE0_8B_SLOT_BYTES) else {
        return u64::MAX;
    };
    slots_u64.saturating_mul(stride_u64)
}

#[test]
fn phones_fill_the_plannable_budget_after_the_runtime_reserve() {
    let reserve = STATE_FLOOR + CONTEXT_RESERVE + MOBILE_POST_POOL_TRANSIENT_BYTES;
    let slot_bytes = pool_bytes(1);
    for live_avail in [IPHONE_LIVE_AVAIL, 3_500_000_000, 5_000_000_000] {
        let plannable = flm_common::memory_budget::plannable_memory_bytes(live_avail, true);
        let slots =
            derive_post_trunk_slot_cap_from_limits(&edge0_8b_limits(plannable, true, false));
        assert!(
            pool_bytes(slots) <= plannable - reserve,
            "the pool leaves the reserve"
        );
        assert!(
            pool_bytes(slots) + slot_bytes > plannable - reserve,
            "the pool takes every whole slot that fits ({live_avail} B live)"
        );
    }

    let iphone = flm_common::memory_budget::plannable_memory_bytes(IPHONE_LIVE_AVAIL, true);
    let iphone_slots =
        derive_post_trunk_slot_cap_from_limits(&edge0_8b_limits(iphone, true, false));
    assert!(iphone_slots > 734, "{iphone_slots} slots");

    let roomy = flm_common::memory_budget::plannable_memory_bytes(3_500_000_000, true);
    let roomy_slots = derive_post_trunk_slot_cap_from_limits(&edge0_8b_limits(roomy, true, false));
    assert!(
        roomy_slots > 1070 && pool_bytes(roomy_slots) > roomy >> 1,
        "neither the planned candidate, one arena nor half the budget caps it: {roomy_slots}"
    );
}

#[test]
fn phones_use_every_expert_slot_the_budget_allows() {
    let roomy = 8 * 1024 * MIB;
    let slots = derive_post_trunk_slot_cap_from_limits(&edge0_8b_limits(roomy, true, false));
    assert_eq!(
        slots, TOTAL_EXPERTS_8B,
        "a 16 GB phone keeps every expert resident"
    );
}

#[test]
fn desktops_leave_half_of_available_memory_to_other_applications() {
    let desktop_avail = 16 * 1024 * MIB;
    let slots =
        derive_post_trunk_slot_cap_from_limits(&edge0_8b_limits(desktop_avail, false, false));
    assert!(
        pool_bytes(slots) <= desktop_avail >> 1,
        "desktop pool {slots}"
    );
    assert!(slots <= 1070, "desktops stay within the planned candidate");

    let tight = 2 * 1024 * MIB;
    let tight_slots = derive_post_trunk_slot_cap_from_limits(&edge0_8b_limits(tight, false, false));
    assert!(
        pool_bytes(tight_slots)
            <= tight - STATE_FLOOR - CONTEXT_RESERVE - super::MIN_POST_POOL_FREE_HEADROOM_BYTES,
        "desktops keep the free-memory headroom after the pool"
    );
}

#[test]
fn configured_budgets_are_honoured() {
    let slots =
        derive_post_trunk_slot_cap_from_limits(&edge0_8b_limits(8 * 1024 * MIB, false, true));
    assert_eq!(
        slots, 1070,
        "a configured candidate is neither inflated nor arena-capped"
    );
}

#[test]
fn a_filling_pool_without_a_live_reading_keeps_the_planned_candidate() {
    let slots = derive_post_trunk_slot_cap_from_limits(&PostTrunkSlotLimits {
        live_avail_bytes: None,
        ..edge0_8b_limits(0, true, false)
    });
    assert_eq!(
        slots, 800,
        "no live reading: candidate, arena and topology limits apply"
    );
}

#[test]
fn the_android_tier1_cap_bounds_a_filling_pool() {
    let roomy = 8 * 1024 * MIB;
    let tier1 = 3 * 1024 * MIB;
    let slots = derive_post_trunk_slot_cap_from_limits(&PostTrunkSlotLimits {
        tier1_cap_bytes: Some(tier1),
        ..edge0_8b_limits(roomy, true, false)
    });
    assert!(
        pool_bytes(slots) <= tier1,
        "{slots} slots exceed the Tier-1 cap"
    );
    assert!(
        pool_bytes(slots + 1) > tier1,
        "the pool still takes every slot under the cap: {slots}"
    );

    let generous = derive_post_trunk_slot_cap_from_limits(&PostTrunkSlotLimits {
        tier1_cap_bytes: Some(64 * 1024 * MIB),
        ..edge0_8b_limits(2 * 1024 * MIB, true, false)
    });
    let uncapped =
        derive_post_trunk_slot_cap_from_limits(&edge0_8b_limits(2 * 1024 * MIB, true, false));
    assert_eq!(
        generous, uncapped,
        "a cap above the live budget changes nothing"
    );
}

#[test]
fn android_tier1_post_reserve_cap_deducts_runtime_and_transient_reserves_on_12gb_uma() {
    assert_eq!(
        android_post_pool_transient_reserve_bytes(512 * MIB),
        MOBILE_POST_POOL_TRANSIENT_BYTES
    );
    assert_eq!(
        android_post_pool_transient_reserve_bytes(8 * GIB),
        ANDROID_MAX_POST_POOL_TRANSIENT_BYTES
    );

    let runtime_reserve = STATE_FLOOR + CONTEXT_RESERVE;
    let transient_reserve =
        android_post_pool_transient_reserve_bytes(PIXEL_FOLD_POST_TRUNK_HEADROOM);
    let total_reserve = runtime_reserve + transient_reserve;
    let mem_not_visible = flm_stream::android_mem_not_visible_bytes(PIXEL_FOLD_12GB_TOTAL_RAM);

    let unreduced_dmabuf = AdaptiveBudgetController::compute_targets(
        UmaAllocationAccounting::GraphicsOrDmaBuf,
        PIXEL_FOLD_POST_TRUNK_HEADROOM,
        mem_not_visible,
        PIXEL_FOLD_RSS_ANON + runtime_reserve,
    );
    let post_reserve_dmabuf = compute_android_tier1_targets_post_reserve(
        UmaAllocationAccounting::GraphicsOrDmaBuf,
        PIXEL_FOLD_POST_TRUNK_HEADROOM,
        mem_not_visible,
        PIXEL_FOLD_RSS_ANON,
        runtime_reserve,
    );
    let expected_net_headroom = PIXEL_FOLD_POST_TRUNK_HEADROOM - total_reserve;
    assert_eq!(post_reserve_dmabuf.headroom_bytes, expected_net_headroom);
    assert_eq!(post_reserve_dmabuf.rss_file_bytes, 0);
    assert!(
        post_reserve_dmabuf.slot_pool_bytes < unreduced_dmabuf.slot_pool_bytes,
        "post-reserve dmabuf cap {} must be strictly below unreduced cap {}",
        post_reserve_dmabuf.slot_pool_bytes,
        unreduced_dmabuf.slot_pool_bytes
    );

    let slots_12gb = derive_post_trunk_slot_cap_from_limits(&PostTrunkSlotLimits {
        tier1_cap_bytes: Some(post_reserve_dmabuf.slot_pool_bytes),
        ..edge0_8b_limits(PIXEL_FOLD_POST_TRUNK_HEADROOM, true, false)
    });
    let slots_unreduced = derive_post_trunk_slot_cap_from_limits(&PostTrunkSlotLimits {
        tier1_cap_bytes: Some(unreduced_dmabuf.slot_pool_bytes),
        ..edge0_8b_limits(PIXEL_FOLD_POST_TRUNK_HEADROOM, true, false)
    });
    assert!(
        slots_12gb < slots_unreduced && (1_600..=1_950).contains(&slots_12gb),
        "12 GB UMA Mali-G710 slots ({slots_12gb}) must leave concurrent prefill/decode headroom vs unreduced ({slots_unreduced})"
    );
    assert!(
        pool_bytes(slots_12gb) + total_reserve < PIXEL_FOLD_POST_TRUNK_HEADROOM,
        "pool + runtime_reserve + transient reserve must stay strictly within post-trunk headroom"
    );

    let targets_16gb = compute_android_tier1_targets_post_reserve(
        UmaAllocationAccounting::GraphicsOrDmaBuf,
        8 * GIB,
        flm_stream::android_mem_not_visible_bytes(16 * GIB),
        PIXEL_FOLD_RSS_ANON,
        runtime_reserve,
    );
    let slots_16gb = derive_post_trunk_slot_cap_from_limits(&PostTrunkSlotLimits {
        tier1_cap_bytes: Some(targets_16gb.slot_pool_bytes),
        ..edge0_8b_limits(8 * GIB, true, false)
    });
    assert_eq!(slots_16gb, TOTAL_EXPERTS_8B);

    let post_reserve_anon = compute_android_tier1_targets_post_reserve(
        UmaAllocationAccounting::BilledToRssAnon,
        PIXEL_FOLD_POST_TRUNK_HEADROOM,
        mem_not_visible,
        PIXEL_FOLD_RSS_ANON,
        runtime_reserve,
    );
    assert_eq!(post_reserve_anon.headroom_bytes, expected_net_headroom);
    assert_eq!(
        post_reserve_anon.base_anon_bytes,
        PIXEL_FOLD_RSS_ANON + runtime_reserve
    );
}

#[test]
fn ios_tier1_post_reserve_prevents_8gb_jetsam_and_keeps_12gb_duo_fully_resident() {
    // Tight 6 GiB iPhone post-trunk headroom (1,024 MiB) -> 1/3 floor (341 MiB), never starves.
    assert_eq!(
        ios_post_pool_transient_reserve_bytes(1_024 * MIB),
        (1_024 * MIB).div_euclid(3)
    );
    // Busy 8 GiB iPhone 16 Pro (1,898 MiB) -> 512 MiB preferred floor.
    assert_eq!(
        ios_post_pool_transient_reserve_bytes(1_898 * MIB),
        IOS_PREFERRED_MIN_POST_POOL_TRANSIENT_BYTES
    );
    // Fresh 8 GiB iPhone 16 Pro (2,506 MiB observed on L173) -> 25% (~626 MiB), keeping
    // edge0-8b inside a single Metal arena (<= 1,617 slots) with > 600 MiB left for
    // concurrent sessions, 2,967-tok prefill scratch, and WKWebView.
    let fresh_8gb_avail = 2_627_560_912_u64;
    let runtime_reserve = 25_231_360_u64 + 56_623_104_u64;
    let ios_8gb_cap = ios_tier1_slot_pool_bytes(fresh_8gb_avail, runtime_reserve);
    let slots_8gb = derive_post_trunk_slot_cap_from_limits(&PostTrunkSlotLimits {
        candidate_slots: 1_646,
        total_experts: TOTAL_EXPERTS_8B,
        slot_bytes: EDGE0_8B_SLOT_BYTES,
        num_experts_per_tok: 8,
        moe_layers: 23,
        single_arena_cap: 1_617,
        live_avail_bytes: Some(fresh_8gb_avail),
        state_floor_bytes: 25_231_360,
        context_reserve_bytes: 56_623_104,
        fill_live_budget: true,
        mobile_budget: true,
        tier1_cap_bytes: Some(ios_8gb_cap),
        is_configured_budget: false,
        discrete_vram_budget: false,
    });
    assert!(
        (1_350..=1_500).contains(&slots_8gb),
        "8 GiB iPhone 16 Pro must stay comfortably below single-arena 1,617 with ~626 MiB reserve, got {slots_8gb}"
    );
    assert!(
        fresh_8gb_avail.saturating_sub(pool_bytes(slots_8gb) + runtime_reserve) >= 600 * MIB,
        "must preserve >= 600 MiB transient Jetsam headroom on fresh 8 GiB iPhone"
    );

    // 12 GiB iPhone Duo (~5.2 GiB post-trunk headroom) -> 1 GiB reserve, ALL 2,944 edge0-8b experts resident!
    let duo_12gb_avail = 5_200 * MIB;
    assert_eq!(
        ios_post_pool_transient_reserve_bytes(duo_12gb_avail),
        ANDROID_MAX_POST_POOL_TRANSIENT_BYTES
    );
    let ios_12gb_cap = ios_tier1_slot_pool_bytes(duo_12gb_avail, runtime_reserve);
    let slots_12gb = derive_post_trunk_slot_cap_from_limits(&PostTrunkSlotLimits {
        candidate_slots: TOTAL_EXPERTS_8B,
        total_experts: TOTAL_EXPERTS_8B,
        slot_bytes: EDGE0_8B_SLOT_BYTES,
        num_experts_per_tok: 8,
        moe_layers: 23,
        single_arena_cap: 1_617,
        live_avail_bytes: Some(duo_12gb_avail),
        state_floor_bytes: 25_231_360,
        context_reserve_bytes: 56_623_104,
        fill_live_budget: true,
        mobile_budget: true,
        tier1_cap_bytes: Some(ios_12gb_cap),
        is_configured_budget: false,
        discrete_vram_budget: false,
    });
    assert_eq!(
        slots_12gb, TOTAL_EXPERTS_8B,
        "12 GiB iPhone Duo must hold all 2,944 edge0-8b experts resident even with 1 GiB reserve"
    );
}

#[test]
fn post_preload_rss_file_duplicate_eviction_triggers_whenever_slots_preloaded() {
    let unplaced = TOTAL_EXPERTS_8B - 2_124;
    let unplaced_bytes = (unplaced as u64) * (EDGE0_8B_SLOT_BYTES as u64);
    let safety_wm = 1_536 * MIB;
    let ample_avail = safety_wm + unplaced_bytes + (3 * GIB);

    let uma_partial = derive_post_preload_page_cache_actions(PostPreloadPageCacheInputs {
        preloaded_experts: 2_124,
        total_experts: TOTAL_EXPERTS_8B,
        slot_bytes: EDGE0_8B_SLOT_BYTES,
        post_preload_avail_bytes: Some(ample_avail),
        safety_watermark_bytes: safety_wm,
        warm_on_start: false,
        os_memory_killer_platform: false,
        gpu_or_tied_word_embeddings: true,
    });
    assert_eq!(
        uma_partial,
        PostPreloadPageCacheActions {
            evict_duplicate_rss_file: true,
            evict_scope: PostPreloadEvictScope::FullArchive,
            warm_disjoint_page_cache: false,
            warm_host_word_embeddings: false,
        },
        "UMA partial preload (warm_on_start == false) must evict full duplicate RssFile archive"
    );

    let android_partial = derive_post_preload_page_cache_actions(PostPreloadPageCacheInputs {
        preloaded_experts: 2_124,
        total_experts: TOTAL_EXPERTS_8B,
        slot_bytes: EDGE0_8B_SLOT_BYTES,
        post_preload_avail_bytes: Some(ample_avail),
        safety_watermark_bytes: safety_wm,
        warm_on_start: true,
        os_memory_killer_platform: true,
        gpu_or_tied_word_embeddings: false,
    });
    assert_eq!(
        android_partial,
        PostPreloadPageCacheActions {
            evict_duplicate_rss_file: true,
            evict_scope: PostPreloadEvictScope::FullArchive,
            warm_disjoint_page_cache: false,
            warm_host_word_embeddings: false,
        },
        "Android/iOS must always evict full duplicate RssFile archive and skip PTE warmup"
    );

    let constrained_desktop = derive_post_preload_page_cache_actions(PostPreloadPageCacheInputs {
        preloaded_experts: 512,
        total_experts: TOTAL_EXPERTS_8B,
        slot_bytes: EDGE0_8B_SLOT_BYTES,
        post_preload_avail_bytes: Some(safety_wm + (256 * MIB)),
        safety_watermark_bytes: safety_wm,
        warm_on_start: true,
        os_memory_killer_platform: false,
        gpu_or_tied_word_embeddings: true,
    });
    assert_eq!(
        constrained_desktop.evict_scope,
        PostPreloadEvictScope::FullArchive,
        "RAM-constrained desktop must evict full archive when unplaced experts exceed MemAvailable"
    );

    let desktop_discrete_warm =
        derive_post_preload_page_cache_actions(PostPreloadPageCacheInputs {
            preloaded_experts: 1_000,
            total_experts: TOTAL_EXPERTS_8B,
            slot_bytes: EDGE0_8B_SLOT_BYTES,
            post_preload_avail_bytes: Some(
                safety_wm + unplaced_bytes + MIN_MEM_AVAILABLE_FOR_EMBED_WILLNEED_BYTES + GIB,
            ),
            safety_watermark_bytes: safety_wm,
            warm_on_start: true,
            os_memory_killer_platform: false,
            gpu_or_tied_word_embeddings: false,
        });
    assert_eq!(
        desktop_discrete_warm,
        PostPreloadPageCacheActions {
            evict_duplicate_rss_file: true,
            evict_scope: PostPreloadEvictScope::PreloadedRangesOnly,
            warm_disjoint_page_cache: true,
            warm_host_word_embeddings: true,
        }
    );

    let zero_preloaded_desktop =
        derive_post_preload_page_cache_actions(PostPreloadPageCacheInputs {
            preloaded_experts: 0,
            total_experts: TOTAL_EXPERTS_8B,
            slot_bytes: EDGE0_8B_SLOT_BYTES,
            post_preload_avail_bytes: Some(safety_wm + (8 * GIB)),
            safety_watermark_bytes: safety_wm,
            warm_on_start: false,
            os_memory_killer_platform: false,
            gpu_or_tied_word_embeddings: true,
        });
    assert!(!zero_preloaded_desktop.evict_duplicate_rss_file);
    assert_eq!(
        zero_preloaded_desktop.evict_scope,
        PostPreloadEvictScope::None
    );
}

#[test]
fn explicit_requests_on_phones_get_the_phone_budget_not_the_desktop_half() {
    let live = 5 * 1024 * MIB;
    let tier1 = 3 * 1024 * MIB;
    let auto = derive_post_trunk_slot_cap_from_limits(&PostTrunkSlotLimits {
        candidate_slots: TOTAL_EXPERTS_8B,
        tier1_cap_bytes: Some(tier1),
        ..edge0_8b_limits(live, true, false)
    });
    let explicit_all = derive_post_trunk_slot_cap_from_limits(&PostTrunkSlotLimits {
        candidate_slots: TOTAL_EXPERTS_8B,
        fill_live_budget: false,
        mobile_budget: true,
        tier1_cap_bytes: Some(tier1),
        ..edge0_8b_limits(live, true, false)
    });
    assert_eq!(
        explicit_all, auto,
        "requesting every expert never yields fewer slots than auto-sizing"
    );
    assert!(
        pool_bytes(explicit_all) > live >> 1 || pool_bytes(explicit_all + 1) > tier1,
        "not capped at half of available memory: {explicit_all}"
    );

    let explicit_small = derive_post_trunk_slot_cap_from_limits(&PostTrunkSlotLimits {
        candidate_slots: 300,
        fill_live_budget: false,
        mobile_budget: true,
        tier1_cap_bytes: Some(tier1),
        ..edge0_8b_limits(live, true, false)
    });
    assert_eq!(
        explicit_small, 300,
        "a smaller explicit request is honoured as is"
    );
}

#[test]
fn significant_slot_shortfall_tolerates_post_trunk_five_percent_drift() {
    assert!(!is_significant_slot_shortfall(1693, 1683, TOTAL_EXPERTS_8B));
    assert!(!is_significant_slot_shortfall(100, 95, TOTAL_EXPERTS_8B));
    assert!(is_significant_slot_shortfall(100, 94, TOTAL_EXPERTS_8B));
    assert!(is_significant_slot_shortfall(1693, 1200, TOTAL_EXPERTS_8B));
    assert!(!is_significant_slot_shortfall(
        TOTAL_EXPERTS_8B * 2,
        TOTAL_EXPERTS_8B,
        TOTAL_EXPERTS_8B
    ));
}

#[derive(Clone, Copy)]
enum TestPlanTopology {
    Mla,
    HybridKdaMla,
    Mamba2,
}

fn make_24l_plans(topology: TestPlanTopology) -> Vec<flm_common::LayerPlan> {
    (0..24usize)
        .map(|i| {
            let attn = match topology {
                TestPlanTopology::Mla => flm_common::AttentionKind::Mla,
                TestPlanTopology::HybridKdaMla => {
                    if i.rem_euclid(4) == 3 {
                        flm_common::AttentionKind::Mla
                    } else {
                        flm_common::AttentionKind::Kda
                    }
                }
                TestPlanTopology::Mamba2 => flm_common::AttentionKind::Mamba2,
            };
            let mlp = if i == 0 {
                flm_common::MlpKind::Dense
            } else {
                flm_common::MlpKind::Moe
            };
            flm_common::LayerPlan::new(
                flm_common::LayerIdx::new(i),
                attn,
                flm_common::CfgIdx::new(0),
                mlp,
                flm_common::CfgIdx::new(0),
            )
        })
        .collect()
}

fn run_mode_norm(
    slots: usize,
    plans: &[flm_common::LayerPlan],
    platform: StreamTargetPlatform,
) -> (flm_stream::StreamMode, BrowserClassSDispatchPlan) {
    let mut opts = flm_stream::StreamOptions {
        slots,
        mode: flm_stream::StreamMode::SoftMiss,
        slot_sizing: flm_stream::SlotSizingPolicy::default(),
        ..Default::default()
    };
    let plan = normalize_post_preload_stream_mode_for_target(
        &mut opts,
        PostPreloadModeInputs {
            topology: ClassSPoolTopology {
                pool_slots: slots,
                total_experts: TOTAL_EXPERTS_8B,
                moe_layers: 23,
                num_experts_per_tok: 8,
            },
            plans,
            residency: PreloadResidencyState::PartialClassS,
            backing: StreamPoolBacking::StoreBackedSlotPool,
            platform,
        },
    );
    (opts.mode, plan)
}

#[test]
fn browser_class_s_sub_fifty_percent_pools_and_kda_hybrid_ssot() {
    use BrowserClassSDispatchPlan as Plan;
    use StreamTargetPlatform as Target;
    let mla_plans = make_24l_plans(TestPlanTopology::Mla);
    let kda_mla_plans = make_24l_plans(TestPlanTopology::HybridKdaMla);
    let mamba2_plans = make_24l_plans(TestPlanTopology::Mamba2);

    for slots in [368usize, 512, 734, 1070, 1471] {
        for plans in [&mla_plans, &kda_mla_plans] {
            let (mode, plan) = run_mode_norm(slots, plans, Target::BrowserWasm);
            assert_eq!(mode, flm_stream::StreamMode::SoftMiss);
            assert_eq!(plan, Plan::SingleSubmitSoftMiss);
        }
    }
    let expected_windowed = Plan::WindowedVerify {
        window_count: 3,
        max_window_moe_layers: 8,
    };
    for slots in [64usize, 128, 256, 367] {
        let (mode, plan) = run_mode_norm(slots, &mla_plans, Target::BrowserWasm);
        assert_eq!(mode, flm_stream::StreamMode::Verify);
        assert_eq!(plan, expected_windowed);
        // L188.C GPU KDA recurrent-state snapshot/rollback enables WindowedVerify on hybrid KDA+MLA.
        let (kda_mode, kda_plan) = run_mode_norm(slots, &kda_mla_plans, Target::BrowserWasm);
        assert_eq!(kda_mode, flm_stream::StreamMode::Verify);
        assert_eq!(kda_plan, expected_windowed);
        // Recurrent layers without snapshot/rollback support (e.g. Mamba2) still fall back to PerLayerVerify.
        let (mamba_mode, mamba_plan) = run_mode_norm(slots, &mamba2_plans, Target::BrowserWasm);
        assert_eq!(mamba_mode, flm_stream::StreamMode::Verify);
        assert_eq!(mamba_plan, Plan::PerLayerVerify);
    }
    assert_eq!(
        run_mode_norm(734, &mla_plans, Target::Native),
        (flm_stream::StreamMode::Verify, expected_windowed)
    );
    assert_eq!(
        run_mode_norm(734, &kda_mla_plans, Target::Native),
        (flm_stream::StreamMode::Verify, expected_windowed)
    );
    assert_eq!(
        run_mode_norm(734, &mamba2_plans, Target::Native),
        (flm_stream::StreamMode::Verify, Plan::PerLayerVerify)
    );
    assert_eq!(
        run_mode_norm(32, &mla_plans, Target::BrowserWasm),
        (flm_stream::StreamMode::Verify, Plan::PerLayerVerify)
    );
}

const GPT_OSS_20B_SLOT_BYTES: usize = 13_219_200;
const GPT_OSS_20B_MOE_LAYERS: usize = 24;
const GPT_OSS_20B_EXPERTS_PER_LAYER: usize = 32;
const GPT_OSS_20B_TOTAL_EXPERTS: usize = GPT_OSS_20B_MOE_LAYERS * GPT_OSS_20B_EXPERTS_PER_LAYER;
const GPT_OSS_20B_TOP_K: usize = 4;
const GPT_OSS_SDK37_SINGLE_ARENA_CAP: usize = 161;
const GPT_OSS_SDK33_SINGLE_ARENA_CAP: usize = 19;
const GPT_OSS_STATE_FLOOR_BYTES: u64 = 68 * MIB;
const GPT_OSS_CONTEXT_RESERVE_BYTES: u64 = 20 * MIB;
const GPT_OSS_EXPLICIT_SAFE_SLOTS: usize = 96;
const GPT_OSS_EXPLICIT_UNSAFE_SLOTS: usize = 500;

fn gpt_oss_pool_bytes(slots: usize) -> u64 {
    let Ok(slots_u64) = u64::try_from(slots) else {
        return u64::MAX;
    };
    let Ok(stride_u64) = u64::try_from(GPT_OSS_20B_SLOT_BYTES) else {
        return u64::MAX;
    };
    slots_u64.saturating_mul(stride_u64)
}

#[test]
fn android_12gb_zero_copy_mxfp4_gpt_oss_auto_slot_sizing_and_lmk_headroom() {
    let runtime_reserve = GPT_OSS_STATE_FLOOR_BYTES + GPT_OSS_CONTEXT_RESERVE_BYTES;
    let mem_not_visible = flm_stream::android_mem_not_visible_bytes(PIXEL_FOLD_12GB_TOTAL_RAM);

    for (post_trunk_avail, expected_dmabuf_min, expected_dmabuf_max) in [
        (4 * GIB, 130usize, 155usize),
        (5 * GIB, 165usize, 195usize),
        (6 * GIB, 200usize, 235usize),
    ] {
        let withheld = flm_common::memory_budget::android_live_headroom_bytes(
            post_trunk_avail,
            PIXEL_FOLD_12GB_TOTAL_RAM,
        );
        let plannable = post_trunk_avail.saturating_sub(withheld);
        let transient = android_post_pool_transient_reserve_bytes(plannable);

        let dmabuf_targets = compute_android_tier1_targets_post_reserve(
            UmaAllocationAccounting::GraphicsOrDmaBuf,
            plannable,
            mem_not_visible,
            PIXEL_FOLD_RSS_ANON,
            runtime_reserve,
        );
        let pvr_targets = compute_android_tier1_targets_post_reserve(
            UmaAllocationAccounting::BilledToRssAnon,
            plannable,
            mem_not_visible,
            900 * MIB,
            runtime_reserve,
        );

        for single_arena_cap in [
            GPT_OSS_SDK37_SINGLE_ARENA_CAP,
            GPT_OSS_SDK33_SINGLE_ARENA_CAP,
        ] {
            let dmabuf_slots = derive_post_trunk_slot_cap_from_limits(&PostTrunkSlotLimits {
                candidate_slots: 64,
                total_experts: GPT_OSS_20B_TOTAL_EXPERTS,
                slot_bytes: GPT_OSS_20B_SLOT_BYTES,
                num_experts_per_tok: GPT_OSS_20B_TOP_K,
                moe_layers: GPT_OSS_20B_MOE_LAYERS,
                single_arena_cap,
                live_avail_bytes: Some(plannable),
                state_floor_bytes: GPT_OSS_STATE_FLOOR_BYTES,
                context_reserve_bytes: GPT_OSS_CONTEXT_RESERVE_BYTES,
                fill_live_budget: true,
                mobile_budget: true,
                tier1_cap_bytes: Some(dmabuf_targets.slot_pool_bytes),
                is_configured_budget: false,
                discrete_vram_budget: false,
            });
            assert!(
                (expected_dmabuf_min..=expected_dmabuf_max).contains(&dmabuf_slots),
                "12 GB Android Mali/Adreno (avail={} MiB, single_arena={single_arena_cap}) expected {expected_dmabuf_min}..={expected_dmabuf_max} slots, got {dmabuf_slots}",
                post_trunk_avail.div_euclid(MIB)
            );
            assert!(
                gpt_oss_pool_bytes(dmabuf_slots) + runtime_reserve + transient <= plannable,
                "SlotPool + runtime + transient reserves must stay within plannable Android headroom"
            );
            assert!(
                post_trunk_avail.saturating_sub(gpt_oss_pool_bytes(dmabuf_slots) + runtime_reserve)
                    >= withheld + transient,
                "Raw post-trunk MemAvailable must preserve full LMK watermark + transient headroom"
            );

            let pvr_slots = derive_post_trunk_slot_cap_from_limits(&PostTrunkSlotLimits {
                candidate_slots: 64,
                total_experts: GPT_OSS_20B_TOTAL_EXPERTS,
                slot_bytes: GPT_OSS_20B_SLOT_BYTES,
                num_experts_per_tok: GPT_OSS_20B_TOP_K,
                moe_layers: GPT_OSS_20B_MOE_LAYERS,
                single_arena_cap,
                live_avail_bytes: Some(plannable),
                state_floor_bytes: GPT_OSS_STATE_FLOOR_BYTES,
                context_reserve_bytes: GPT_OSS_CONTEXT_RESERVE_BYTES,
                fill_live_budget: true,
                mobile_budget: true,
                tier1_cap_bytes: Some(pvr_targets.slot_pool_bytes),
                is_configured_budget: false,
                discrete_vram_budget: false,
            });
            assert!(
                gpt_oss_pool_bytes(pvr_slots) <= pvr_targets.slot_pool_bytes,
                "BilledToRssAnon (PowerVR) pool {pvr_slots} must stay under MemoryLimiter:AnonSwap cap"
            );
            assert!(
                pvr_slots > GPT_OSS_EXPLICIT_SAFE_SLOTS,
                "BilledToRssAnon auto slots ({pvr_slots}) must scale above manual 96 slots at >= 4 GiB post-trunk avail"
            );

            // Explicit safe request (--slots 96) is honored as-is; unsafe --slots 500 is safely clamped.
            let explicit_safe = derive_post_trunk_slot_cap_from_limits(&PostTrunkSlotLimits {
                candidate_slots: GPT_OSS_EXPLICIT_SAFE_SLOTS,
                total_experts: GPT_OSS_20B_TOTAL_EXPERTS,
                slot_bytes: GPT_OSS_20B_SLOT_BYTES,
                num_experts_per_tok: GPT_OSS_20B_TOP_K,
                moe_layers: GPT_OSS_20B_MOE_LAYERS,
                single_arena_cap,
                live_avail_bytes: Some(plannable),
                state_floor_bytes: GPT_OSS_STATE_FLOOR_BYTES,
                context_reserve_bytes: GPT_OSS_CONTEXT_RESERVE_BYTES,
                fill_live_budget: false,
                mobile_budget: true,
                tier1_cap_bytes: Some(dmabuf_targets.slot_pool_bytes),
                is_configured_budget: false,
                discrete_vram_budget: false,
            });
            assert_eq!(explicit_safe, GPT_OSS_EXPLICIT_SAFE_SLOTS);

            let explicit_clamped = derive_post_trunk_slot_cap_from_limits(&PostTrunkSlotLimits {
                candidate_slots: GPT_OSS_EXPLICIT_UNSAFE_SLOTS,
                total_experts: GPT_OSS_20B_TOTAL_EXPERTS,
                slot_bytes: GPT_OSS_20B_SLOT_BYTES,
                num_experts_per_tok: GPT_OSS_20B_TOP_K,
                moe_layers: GPT_OSS_20B_MOE_LAYERS,
                single_arena_cap,
                live_avail_bytes: Some(plannable),
                state_floor_bytes: GPT_OSS_STATE_FLOOR_BYTES,
                context_reserve_bytes: GPT_OSS_CONTEXT_RESERVE_BYTES,
                fill_live_budget: false,
                mobile_budget: true,
                tier1_cap_bytes: Some(dmabuf_targets.slot_pool_bytes),
                is_configured_budget: false,
                discrete_vram_budget: false,
            });
            assert_eq!(
                explicit_clamped, dmabuf_slots,
                "unsafe explicit request must clamp to live Android Tier-1 LMK cap"
            );
        }
    }
}

#[test]
fn zero_copy_gguf_live_cap_predicate_targets_only_unsimulated_storeless_mapped_models() {
    use flm_stream::SlotSizingPolicy;

    assert!(should_apply_zero_copy_gguf_live_cap_in_pool_alloc(
        RoutedExpertBacking::ZeroCopyGgufMapped,
        MemoryProbeMode::LiveOs,
        SlotSizingPolicy::DynamicAuto,
        240,
        GPT_OSS_20B_TOTAL_EXPERTS,
    ));
    assert!(should_apply_zero_copy_gguf_live_cap_in_pool_alloc(
        RoutedExpertBacking::ZeroCopyGgufMapped,
        MemoryProbeMode::LiveOs,
        SlotSizingPolicy::Explicit,
        GPT_OSS_EXPLICIT_SAFE_SLOTS,
        GPT_OSS_20B_TOTAL_EXPERTS,
    ));
    assert!(!should_apply_zero_copy_gguf_live_cap_in_pool_alloc(
        RoutedExpertBacking::SafetensorsStore,
        MemoryProbeMode::LiveOs,
        SlotSizingPolicy::DynamicAuto,
        240,
        GPT_OSS_20B_TOTAL_EXPERTS,
    ));
    assert!(!should_apply_zero_copy_gguf_live_cap_in_pool_alloc(
        RoutedExpertBacking::ZeroCopyGgufMapped,
        MemoryProbeMode::SimulatedOverride,
        SlotSizingPolicy::DynamicAuto,
        240,
        GPT_OSS_20B_TOTAL_EXPERTS,
    ));
    assert!(!should_apply_zero_copy_gguf_live_cap_in_pool_alloc(
        RoutedExpertBacking::HeapOwned,
        MemoryProbeMode::LiveOs,
        SlotSizingPolicy::DynamicAuto,
        240,
        GPT_OSS_20B_TOTAL_EXPERTS,
    ));
    assert!(!should_apply_zero_copy_gguf_live_cap_in_pool_alloc(
        RoutedExpertBacking::ZeroCopyGgufMapped,
        MemoryProbeMode::LiveOs,
        SlotSizingPolicy::Explicit,
        GPT_OSS_20B_TOTAL_EXPERTS,
        GPT_OSS_20B_TOTAL_EXPERTS,
    ));
}

#[test]
fn zero_copy_gguf_mapped_detection_and_dontneed_advice_issue_real_os_syscalls() {
    use std::sync::Arc;

    use flm_model::{
        ModelConfig,
        model::{MlpModule, Model},
        modules::linear::{MappedGgufMxfp4Mat, Mxfp4Tile, QuantLinear, RepackedTiles},
    };
    use flm_safetensors::{GgufMappedStore, GgufTensorType, GgufWriter};

    const TEST_ROWS: usize = 128;
    const TEST_COLS: usize = 512;
    const GROUP_SIZE: usize = 32;
    const BLOCK_BYTES: usize = 17;
    const PROJ_BYTES: usize = TEST_ROWS * TEST_COLS.div_euclid(GROUP_SIZE) * BLOCK_BYTES;

    let tiny = flm_testkit::TinyModelSpec {
        num_layers: 2,
        num_experts: 2,
        hidden_size: 64,
        intermediate_size: 64,
        group_size: 64,
        vocab_size: 128,
    };
    let cfg = ModelConfig::from_json_str(&tiny.config_json_string()).expect("parse tiny config");
    let dev: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let mut model = Model::zeros(dev, &cfg);
    assert!(
        !model_has_zero_copy_mapped_routed_experts(&model),
        "heap-owned zeros model must not report zero-copy mapped GGUF experts"
    );

    let tmp = tempfile::tempdir().expect("create tempdir");
    let gguf_path = tmp.path().join("mapped_mxfp4.gguf");
    let mut writer = GgufWriter::new();
    writer.add_string("general.architecture", "gpt-oss");
    for name in [
        "blk.1.ffn_up_exps.weight",
        "blk.1.ffn_gate_exps.weight",
        "blk.1.ffn_down_exps.weight",
    ] {
        writer.add_tensor(
            name,
            vec![TEST_COLS as u64, TEST_ROWS as u64],
            GgufTensorType::Mxfp4,
            vec![0_u8; PROJ_BYTES],
        );
    }
    writer
        .write_to_file(&gguf_path)
        .expect("write synthetic MXFP4 GGUF");
    let store = Arc::new(GgufMappedStore::open(&gguf_path).expect("open mapped GGUF"));

    let make_mapped_linear = |tensor_name: &str| {
        let mat =
            MappedGgufMxfp4Mat::try_new(&store, tensor_name, 0..PROJ_BYTES, (TEST_ROWS, TEST_COLS))
                .expect("valid MappedGgufMxfp4Mat");
        QuantLinear::from_repacked_tiles(RepackedTiles::Mxfp4(Mxfp4Tile::MappedGguf(mat)))
    };

    let moe_layer = model
        .layers
        .get_mut(1)
        .expect("layer 1 exists in 2-layer tiny MoE");
    let MlpModule::Moe(moe) = &mut moe_layer.mlp else {
        panic!("layer 1 must be MoE");
    };
    let first_exp = moe.experts.first_mut().expect("expert 0 exists");
    first_exp.up_proj = make_mapped_linear("blk.1.ffn_up_exps.weight");
    first_exp.gate_proj = make_mapped_linear("blk.1.ffn_gate_exps.weight");
    first_exp.down_proj = make_mapped_linear("blk.1.ffn_down_exps.weight");

    assert!(
        model_has_zero_copy_mapped_routed_experts(&model),
        "model with MappedGgufMxfp4Mat routed experts must be detected"
    );

    flm_safetensors::advise::reset_advise_syscall_count();
    let advised = advise_zero_copy_mapped_routed_experts_dontneed(&model);
    assert_eq!(advised, 3, "all 3 mapped projections must be advised");
    let syscalls = flm_safetensors::advise::advise_syscall_count();
    assert!(
        syscalls >= 3,
        "expected >= 3 real OS madvise(MADV_DONTNEED) syscalls for >= 34 KiB mapped MXFP4 projections, got {syscalls}"
    );
}
