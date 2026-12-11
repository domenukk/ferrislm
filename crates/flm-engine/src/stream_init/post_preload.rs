//! Post-preload residency classification, streaming slot-pool sizing helpers, and `Class S`
//! multi-layer verification window dispatch selection (`L180.D`).

use std::sync::Arc;

use flm_model::model::Model;
use flm_stream::{SlotPool, StreamOptions};

use super::slot_sizing::{
    PostPreloadEvictScope, advise_zero_copy_mapped_routed_experts_dontneed,
    allocate_device_slot_pool, compute_live_post_trunk_slot_cap,
    has_live_memory_for_static_experts, is_significant_slot_shortfall, resolve_slot_count,
};

/// Clean-cache `MemAvailable` watermark (`1,536 MiB`) below which zero-copy mapped `GGUF` routed
/// expert eviction also reclaims unplaced (non-`SlotPool`) expert pages (`Track L207.A`).
///
/// Above this watermark, evicting strictly the experts copied into `SlotPool` removes 100% of
/// duplicate Tier-1 `RssFile` weight while keeping warm clean OS file-cache pages for unplaced
/// experts intact (avoiding unnecessary UFS re-fault stalls on cold passes).
pub(super) const ZERO_COPY_GGUF_UNPLACED_EVICT_MEM_WATERMARK_BYTES: u64 = 1_536 * 1024 * 1024;

/// Selective `MADV_PAGEOUT`/`MADV_DONTNEED` eviction plan for zero-copy mapped `GGUF` routed
/// experts after `SlotPool` preload (`Track L207.A`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ZeroCopyGgufEvictPlan {
    /// Do not advise any zero-copy mapped `GGUF` routed expert pages.
    Skip,
    /// Evict ONLY routed experts confirmed resident in `SlotPool` (`Residency::Resident`),
    /// preserving clean OS page-cache pages for unplaced experts.
    PreloadedOnly,
    /// Evict preloaded experts and also reclaim unplaced experts because post-preload
    /// `MemAvailable` fell below [`ZERO_COPY_GGUF_UNPLACED_EVICT_MEM_WATERMARK_BYTES`].
    PreloadedAndUnplaced,
}

/// Pure policy selecting which zero-copy mapped `GGUF` routed experts to advise `DontNeed` after
/// `SlotPool` preload (`Track L207.A`).
#[must_use]
pub(super) const fn select_zero_copy_gguf_evict_plan(
    scope: PostPreloadEvictScope,
    post_preload_avail_bytes: Option<u64>,
) -> ZeroCopyGgufEvictPlan {
    match scope {
        PostPreloadEvictScope::None => ZeroCopyGgufEvictPlan::Skip,
        PostPreloadEvictScope::PreloadedRangesOnly => ZeroCopyGgufEvictPlan::PreloadedOnly,
        PostPreloadEvictScope::FullArchive => match post_preload_avail_bytes {
            Some(avail) if avail < ZERO_COPY_GGUF_UNPLACED_EVICT_MEM_WATERMARK_BYTES => {
                ZeroCopyGgufEvictPlan::PreloadedAndUnplaced
            }
            Some(_) | None => ZeroCopyGgufEvictPlan::PreloadedOnly,
        },
    }
}

/// Returns `true` when pre-preload post-trunk cleanup should evict unplaced zero-copy `GGUF`
/// routed expert pages (`MemAvailable` already below
/// [`ZERO_COPY_GGUF_UNPLACED_EVICT_MEM_WATERMARK_BYTES`], `Track L207.A`).
#[must_use]
pub(super) const fn should_evict_zero_copy_gguf_unplaced_pre_pool(
    post_trunk_avail_bytes: Option<u64>,
) -> bool {
    matches!(
        post_trunk_avail_bytes,
        Some(avail) if avail < ZERO_COPY_GGUF_UNPLACED_EVICT_MEM_WATERMARK_BYTES
    )
}

fn probe_live_mem_available_bytes() -> Option<u64> {
    match flm_stream::read_mem_available_bytes() {
        Ok(avail) => Some(avail),
        Err(err) => {
            tracing::debug!(
                error = %err,
                "Failed probing MemAvailable for selective zero-copy GGUF eviction"
            );
            None
        }
    }
}

fn advise_zero_copy_mapped_experts_by_residency(
    model: &Model,
    residency: &flm_stream::ResidencyManager,
    evict_preloaded: bool,
    evict_unplaced: bool,
) -> usize {
    if !evict_preloaded && !evict_unplaced {
        return 0;
    }
    let mut advised = 0usize;
    for (layer_idx, layer) in model.layers.iter().enumerate() {
        if !layer.is_active() {
            continue;
        }
        let flm_model::model::MlpModule::Moe(ref moe) = layer.mlp else {
            continue;
        };
        let lid = flm_common::LayerIdx::new(layer_idx);
        for expert in &moe.experts {
            let eid = flm_common::ExpertId::new(expert.expert_id);
            let is_resident =
                matches!(residency.peek(lid, eid), flm_stream::Residency::Resident(_));
            let should_evict = if is_resident {
                evict_preloaded
            } else {
                evict_unplaced
            };
            if !should_evict {
                continue;
            }
            for proj in [&expert.up_proj, &expert.gate_proj, &expert.down_proj] {
                if proj
                    .repacked_tile_4x8()
                    .is_some_and(flm_model::modules::linear::RepackedTiles::is_zero_copy_mapped)
                {
                    proj.w_q.advise_range_dontneed();
                    advised = advised.saturating_add(1);
                }
            }
        }
    }
    advised
}

fn evict_linear_tensor_ranges_dontneed(linear: &flm_model::modules::linear::QuantLinear) {
    linear.w_q.advise_range_dontneed();
    linear.scales.advise_range_dontneed();
    linear.biases.advise_range_dontneed();
}

pub(super) fn evict_full_archive_duplicate_rss_file(model: &Model, evict_word_embeddings: bool) {
    model.lm_head.advise_archive_dontneed();
    if evict_word_embeddings {
        model.word_embeddings.advise_archive_dontneed();
    }
    if let Some(store) = &model.expert_store {
        if let Err(err) = store
            .safetensors()
            .advise_all(flm_safetensors::Advice::DontNeed)
        {
            tracing::debug!(error = %err, "Advisory DontNeed after preload returned warning");
        }
    } else {
        let post_trunk_avail = probe_live_mem_available_bytes();
        if should_evict_zero_copy_gguf_unplaced_pre_pool(post_trunk_avail) {
            let advised = advise_zero_copy_mapped_routed_experts_dontneed(model);
            tracing::debug!(
                advised,
                post_trunk_avail_bytes = ?post_trunk_avail,
                watermark_bytes = ZERO_COPY_GGUF_UNPLACED_EVICT_MEM_WATERMARK_BYTES,
                "Evicted unplaced zero-copy mapped GGUF expert pages below clean-cache watermark"
            );
        } else {
            tracing::debug!(
                post_trunk_avail_bytes = ?post_trunk_avail,
                watermark_bytes = ZERO_COPY_GGUF_UNPLACED_EVICT_MEM_WATERMARK_BYTES,
                "Preserved warm unplaced zero-copy mapped GGUF page cache above watermark"
            );
        }
    }
}

/// Evicts duplicate `SafeTensors` or zero-copy mapped `GGUF` `RssFile` pages after Tier-1 preload
/// according to `scope` (`L195.B`, `L207.A`).
pub(super) fn evict_post_preload_rss_file_by_scope(
    model: &Model,
    residency: &flm_stream::ResidencyManager,
    scope: PostPreloadEvictScope,
    evict_word_embeddings: bool,
) -> usize {
    match scope {
        PostPreloadEvictScope::None => 0,
        PostPreloadEvictScope::FullArchive => {
            if model.expert_store.is_some() {
                evict_full_archive_duplicate_rss_file(model, evict_word_embeddings);
                return 1;
            }
            model.lm_head.advise_archive_dontneed();
            if evict_word_embeddings {
                model.word_embeddings.advise_archive_dontneed();
            }
            // Always evict experts actually copied into `SlotPool` first so their duplicate clean
            // file-cache pages are immediately reclaimed before probing remaining `MemAvailable`.
            let preloaded_advised =
                advise_zero_copy_mapped_experts_by_residency(model, residency, true, false);
            let post_avail = probe_live_mem_available_bytes();
            let plan = select_zero_copy_gguf_evict_plan(scope, post_avail);
            let unplaced_advised = if matches!(plan, ZeroCopyGgufEvictPlan::PreloadedAndUnplaced) {
                advise_zero_copy_mapped_experts_by_residency(model, residency, false, true)
            } else {
                0
            };
            tracing::debug!(
                ?plan,
                preloaded_advised,
                unplaced_advised,
                post_avail_bytes = ?post_avail,
                watermark_bytes = ZERO_COPY_GGUF_UNPLACED_EVICT_MEM_WATERMARK_BYTES,
                "Applied selective post-preload zero-copy mapped GGUF RssFile eviction"
            );
            preloaded_advised.saturating_add(unplaced_advised)
        }
        PostPreloadEvictScope::PreloadedRangesOnly => {
            evict_linear_tensor_ranges_dontneed(&model.lm_head);
            if evict_word_embeddings {
                evict_linear_tensor_ranges_dontneed(&model.word_embeddings);
            }
            let Some(store) = &model.expert_store else {
                let preloaded_advised =
                    advise_zero_copy_mapped_experts_by_residency(model, residency, true, false);
                tracing::debug!(
                    preloaded_advised,
                    "Evicted only preloaded zero-copy mapped GGUF expert ranges from OS page cache"
                );
                return preloaded_advised;
            };
            let mut preloaded_pairs = Vec::new();
            for (layer_idx, layer) in model.layers.iter().enumerate() {
                let flm_model::model::MlpModule::Moe(ref moe) = layer.mlp else {
                    continue;
                };
                let lid = flm_common::LayerIdx::new(layer_idx);
                for exp_idx in 0..moe.num_experts {
                    let eid = flm_common::ExpertId::new(exp_idx);
                    if matches!(residency.peek(lid, eid), flm_stream::Residency::Resident(_)) {
                        preloaded_pairs.push((lid, eid));
                    }
                }
            }
            if preloaded_pairs.is_empty() {
                return 0;
            }
            let coalesced_spans =
                store.advise_experts_coalesced(&preloaded_pairs, flm_safetensors::Advice::DontNeed);
            tracing::debug!(
                preloaded_experts = preloaded_pairs.len(),
                coalesced_spans,
                "Evicted only preloaded Tier-1 expert ranges from OS page cache"
            );
            coalesced_spans
        }
    }
}

/// Canonical window count (`3`: e.g. `W0 = 1..=7`, `W1 = 8..=15`, `W2 = 16..=23` on a 24-layer MoE)
/// used to batch browser/WebGPU `StreamMode::Verify` router readbacks (`L103.B.1`, `L180.D`).
pub const BROWSER_CLASS_S_VERIFY_WINDOWS: usize = 3;

/// Minimum number of MoE layers required to form a multi-layer speculative `Verify` window (`L180.D`).
pub const MIN_LAYERS_PER_VERIFY_WINDOW: usize = 2;

/// Full-token active working-set multiplier (`2 * moe_layers * top_k`) for `wasm32` `SoftMiss` (`L180.D`).
///
/// Browser `wasm32` `Class S` auto-sized pools with at least this many slots stay in single-submit
/// [`flm_stream::StreamMode::SoftMiss`] even when overall expert coverage is below `50%`.
pub const BROWSER_SOFT_MISS_WORKING_SET_MULTIPLIER: usize = 2;

/// Dispatch batching strategy selected for a partial-residency (`Class S`) browser/WebGPU MoE pool (`L180.D`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BrowserClassSDispatchPlan {
    /// Single-submission `StreamMode::SoftMiss` (`1` GPU submit + `1` end-of-token summary `mapAsync`).
    SingleSubmitSoftMiss,
    /// Multi-layer windowed `StreamMode::Verify` batching (`<= 3` window `mapAsync`s on warm hit).
    WindowedVerify {
        /// Number of replay-idempotent multi-layer verification windows (`1..=3`).
        window_count: usize,
        /// Maximum number of MoE layers batched inside a single window.
        max_window_moe_layers: usize,
    },
    /// Per-layer `StreamMode::Verify` fallback for recurrent or sub-window pools.
    PerLayerVerify,
}

/// Minimum checkpoint byte size (`64 MiB`) above which unpacked mapped safetensors automatically
/// stream via `mmap` + per-`(expert, tensor)` `madvise(MADV_WILLNEED)` rather than unbuffered
/// sub-page-bounced `O_DIRECT` (`L188.C`).
#[cfg(not(target_arch = "wasm32"))]
pub(super) const AUTO_MMAP_WILLNEED_MIN_CHECKPOINT_BYTES: u64 = 64 * 1024 * 1024;

/// Returns `true` when `store` should stream via its mapped [`flm_stream::ExpertStore`] +
/// `MADV_WILLNEED` readahead instead of opening a page-cache-bypassing `DirectIoReader` (`L188.C`).
///
/// Honors explicit `FLM_STREAM_MMAP=1` (`true`) and `FLM_STREAM_MMAP=0` (`false`); in automatic
/// mode preserves `DirectIoReader` for repacked `EXPERT_BUNDLE_PACKED` checkpoints (`L183.D`) and
/// small fixtures while enabling kernel page-cache readahead on multi-shard/large unpacked models.
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub(super) fn should_prefer_mmap_expert_store(store: &flm_stream::ExpertStore) -> bool {
    if let Some(explicit_mmap) = flm_safetensors::advise::stream_mmap_override() {
        return explicit_mmap;
    }
    let st = store.safetensors();
    let src = st.source();
    if src.as_slice().is_none() || src.len() < AUTO_MMAP_WILLNEED_MIN_CHECKPOINT_BYTES {
        return false;
    }
    st.metadata()
        .get(flm_safetensors::METADATA_LAYOUT_KEY)
        .is_none_or(|v| v != flm_safetensors::METADATA_LAYOUT_EXPERT_BUNDLE_PACKED)
}

/// Execution target platform governing post-preload streaming mode selection (`L180.D`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StreamTargetPlatform {
    /// Native process with host threads and OS file I/O.
    Native,
    /// Browser `wasm32-unknown-unknown` Worker backed by `WebGPU` and async `mapAsync`.
    BrowserWasm,
}

impl StreamTargetPlatform {
    /// Returns the active compile-time target platform.
    #[must_use]
    pub const fn current() -> Self {
        if cfg!(target_arch = "wasm32") {
            Self::BrowserWasm
        } else {
            Self::Native
        }
    }
}

/// Post-preload expert residency completeness (`L180.D`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PreloadResidencyState {
    /// Every routed expert (or the full dense model) resides permanently on device.
    FullyResident,
    /// Only a subset of routed experts fits in the streaming `SlotPool` (`Class S`).
    PartialClassS,
}

/// Backing `SlotPool` and `ExpertStore` availability for cold-miss streaming repair (`L180.D`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StreamPoolBacking {
    /// No streaming `SlotPool` is allocated (no on-disk store).
    NoSlotPool,
    /// On-disk `ExpertStore` exists without an allocated `SlotPool`.
    StoreWithoutSlotPool,
    /// Streaming `SlotPool` allocated without an on-disk `ExpertStore`.
    SlotPoolOnly,
    /// Streaming `SlotPool` paired with a live `ExpertStore` for cold-miss repair.
    StoreBackedSlotPool,
}

impl StreamPoolBacking {
    /// Classify backing state from optional `SlotPool` and `ExpertStore` presence.
    #[must_use]
    pub const fn from_presence(has_slot_pool: bool, has_expert_store: bool) -> Self {
        match (has_slot_pool, has_expert_store) {
            (true, true) => Self::StoreBackedSlotPool,
            (true, false) => Self::SlotPoolOnly,
            (false, true) => Self::StoreWithoutSlotPool,
            (false, false) => Self::NoSlotPool,
        }
    }

    const fn has_slot_pool(self) -> bool {
        matches!(self, Self::SlotPoolOnly | Self::StoreBackedSlotPool)
    }

    const fn has_expert_store(self) -> bool {
        matches!(self, Self::StoreWithoutSlotPool | Self::StoreBackedSlotPool)
    }
}

/// Topology parameters describing a partially-resident `Class S` MoE slot pool (`L180.D`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClassSPoolTopology {
    /// Assignable expert slots in the active `SlotPool` (excluding Trap T8 overflow slot).
    pub pool_slots: usize,
    /// Total routed experts across all active MoE layers.
    pub total_experts: usize,
    /// Number of active MoE layers executed per token.
    pub moe_layers: usize,
    /// Active routed experts selected per MoE layer (`top_k`).
    pub num_experts_per_tok: usize,
}

impl ClassSPoolTopology {
    /// Minimum slot capacity (`2 * moe_layers * top_k`) for browser `wasm32` `SoftMiss` (`L180.D`).
    #[must_use]
    pub const fn browser_soft_miss_min_slots(self) -> usize {
        self.moe_layers
            .saturating_mul(self.num_experts_per_tok)
            .saturating_mul(BROWSER_SOFT_MISS_WORKING_SET_MULTIPLIER)
    }
}

/// Strongly-typed input bundle for [`normalize_post_preload_stream_mode_for_target`] (`L180.D`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PostPreloadModeInputs<'a> {
    /// Slot pool capacity and active MoE dimensions.
    pub topology: ClassSPoolTopology,
    /// Authoritative model layer plans checked by [`crate::state_machine::record::plan_verify_layer_windows`].
    pub plans: &'a [flm_common::LayerPlan],
    /// Whether preload placed every routed expert permanently in VRAM.
    pub residency: PreloadResidencyState,
    /// Backing `SlotPool` and `ExpertStore` presence.
    pub backing: StreamPoolBacking,
    /// Target execution platform (`Native` vs `BrowserWasm`).
    pub platform: StreamTargetPlatform,
}

/// Normalize `stream_options.mode` after preload and return its [`BrowserClassSDispatchPlan`] (`L180.D`).
///
/// Shares [`crate::state_machine::record::plan_verify_layer_windows`] as the single source of truth
/// for window feasibility and attention replay-idempotency (`Gqa`/`Mla` vs recurrent `Kda`).
#[must_use]
pub fn normalize_post_preload_stream_mode_for_target(
    stream_options: &mut StreamOptions,
    inputs: PostPreloadModeInputs<'_>,
) -> BrowserClassSDispatchPlan {
    let topology = inputs.topology;
    if topology.total_experts == 0 || inputs.residency == PreloadResidencyState::FullyResident {
        return BrowserClassSDispatchPlan::SingleSubmitSoftMiss;
    }
    if stream_options.mode == flm_stream::StreamMode::Resident {
        stream_options.mode = flm_stream::StreamMode::Verify;
    }
    let has_pool = inputs.backing.has_slot_pool();
    let half_resident = has_pool && topology.pool_slots.saturating_mul(2) >= topology.total_experts;
    let fits_browser_soft_miss = has_pool
        && topology.moe_layers > 0
        && topology.num_experts_per_tok > 0
        && topology.pool_slots >= topology.browser_soft_miss_min_slots();
    let downgrade_soft_miss = match inputs.platform {
        StreamTargetPlatform::BrowserWasm => has_pool && !half_resident && !fits_browser_soft_miss,
        StreamTargetPlatform::Native => true,
    };
    if inputs.backing.has_expert_store()
        && stream_options.slot_sizing != flm_stream::SlotSizingPolicy::Explicit
        && stream_options.mode == flm_stream::StreamMode::SoftMiss
        && downgrade_soft_miss
    {
        stream_options.mode = flm_stream::StreamMode::Verify;
    }
    if stream_options.mode == flm_stream::StreamMode::SoftMiss {
        return BrowserClassSDispatchPlan::SingleSubmitSoftMiss;
    }
    if has_pool {
        let (windows, window_count) = crate::state_machine::record::plan_verify_layer_windows(
            inputs.plans,
            topology.pool_slots,
            topology.num_experts_per_tok,
        );
        if let Some(max_window_moe_layers) = windows
            .get(..window_count)
            .and_then(|active| active.iter().map(|w| w.moe_count).max())
        {
            return BrowserClassSDispatchPlan::WindowedVerify {
                window_count,
                max_window_moe_layers,
            };
        }
    }
    BrowserClassSDispatchPlan::PerLayerVerify
}

#[must_use]
pub(super) fn normalize_post_preload_stream_mode(
    stream_options: &mut StreamOptions,
    inputs: PostPreloadModeInputs<'_>,
) -> BrowserClassSDispatchPlan {
    normalize_post_preload_stream_mode_for_target(stream_options, inputs)
}

pub(super) fn try_init_static_moe_residency(
    model: &Arc<Model>,
    stream_options: &mut StreamOptions,
    planned_policy: &flm_common::policy::ExecutionPolicy,
    total_experts: usize,
    slot_bytes: usize,
) -> bool {
    let requested_slots = stream_options.slots;
    let decision = stream_options.slot_sizing_decision();
    let has_store_or_sim =
        model.expert_store.is_some() || flm_stream::simulated_mem_available().is_some();
    let max_slots = flm_stream::MAX_SLOTS.max(total_experts);
    let is_sparse_shard = model.layers.iter().any(|l| !l.is_active());
    let shard_live_static_ok =
        has_live_memory_for_static_experts(model, planned_policy, total_experts, slot_bytes);
    let planned_slots = if (!has_store_or_sim || (is_sparse_shard && shard_live_static_ok))
        && stream_options.is_auto_sizing_enabled()
    {
        total_experts
    } else {
        planned_policy.slots.count().min(max_slots)
    };
    stream_options.slots = resolve_slot_count(
        decision,
        requested_slots.min(max_slots),
        planned_slots,
        total_experts,
    );
    if stream_options.slots >= total_experts
        && stream_options.is_auto_sizing_enabled()
        && has_store_or_sim
        && !shard_live_static_ok
    {
        stream_options.slots = total_experts.saturating_sub(1).max(1);
    }
    if stream_options.slots < total_experts {
        return false;
    }
    tracing::info!(
        total_experts,
        slot_bytes,
        "All MoE experts fit in device memory budget; using static per-layer GPU residency and single-submit fast path"
    );
    let gpu_ok = model.context.caps().max_workgroup_invocations
        >= gpu_compute::caps::MIN_COMPUTE_INVOCATIONS_PER_WORKGROUP;
    if model.context.is_lost() || !gpu_ok {
        return false;
    }
    if model.has_runtime_extensions() {
        return false;
    }
    if let Err(err) = model.ensure_kernels() {
        tracing::warn!(error = %err, "Failed to precompile GPU kernels during static residency init");
    }
    let static_upload = {
        let _high_priority = gpu_compute::device::MemoryPriorityScope::new(
            model.context.as_ref(),
            gpu_compute::device::MemoryPriority::High,
        );
        model.ensure_graph_weights_with_residency(
            flm_model::model::graph_weights::ExpertResidency::Static,
        )
    };
    if let Err(err) = static_upload {
        tracing::warn!(error = %err, "Failed to preload static GPU graph weights; falling back to SlotPool");
        return false;
    }
    model
        .context
        .set_default_memory_priority(gpu_compute::device::MemoryPriority::High);
    true
}

pub(super) fn preload_trunk_graph_weights(model: &Model, total_experts: usize) -> bool {
    if model.has_runtime_extensions() {
        return false;
    }
    let gpu_workgroup_supported = model.context.caps().max_workgroup_invocations
        >= gpu_compute::caps::MIN_COMPUTE_INVOCATIONS_PER_WORKGROUP;
    let mut dense_gpu_weights_resident =
        total_experts == 0 && model.model_dir().is_none() && !model.context.is_lost();
    if (model.model_dir().is_some() || model.expert_store.is_some())
        && !model.context.is_lost()
        && gpu_workgroup_supported
    {
        if let Err(err) = model.ensure_kernels() {
            tracing::warn!(error = %err, "Failed to precompile GPU kernels during streaming init");
        }
        let residency_mode = if total_experts > 0 {
            flm_model::model::graph_weights::ExpertResidency::Streaming
        } else {
            flm_model::model::graph_weights::ExpertResidency::Static
        };
        let trunk_upload = {
            let _high_priority = gpu_compute::device::MemoryPriorityScope::new(
                model.context.as_ref(),
                gpu_compute::device::MemoryPriority::High,
            );
            model.ensure_graph_weights_with_residency(residency_mode)
        };
        if let Err(err) = trunk_upload {
            tracing::warn!(error = %err, "Failed to preload GPU graph weights during streaming init");
        } else if total_experts == 0 {
            dense_gpu_weights_resident = true;
        }
    }
    dense_gpu_weights_resident
}

pub(super) fn allocate_post_trunk_moe_slot_pool(
    model: &Arc<Model>,
    stream_options: &mut StreamOptions,
    planned_policy: &flm_common::policy::ExecutionPolicy,
    total_experts: usize,
    slot_bytes: usize,
) -> Option<Arc<dyn SlotPool>> {
    let requested_slots = stream_options.slots;
    let decision = stream_options.slot_sizing_decision();
    let has_store_or_sim =
        model.expert_store.is_some() || flm_stream::simulated_mem_available().is_some();
    if has_store_or_sim
        && (stream_options.is_auto_sizing_enabled() || stream_options.slots < total_experts)
    {
        stream_options.slots = compute_live_post_trunk_slot_cap(
            model,
            planned_policy,
            slot_bytes,
            total_experts,
            stream_options.slots,
            stream_options.is_auto_sizing_enabled(),
        );
    }
    if decision == flm_stream::SlotSizingDecision::HonourRequested {
        if is_significant_slot_shortfall(requested_slots, stream_options.slots, total_experts) {
            tracing::warn!(
                requested_slots,
                realised_slots = stream_options.slots,
                total_experts,
                slot_bytes,
                "Expert slot pool sized below the requested count; expert cache will thrash"
            );
        } else if stream_options.slots < requested_slots.min(total_experts) {
            tracing::info!(
                requested_slots,
                realised_slots = stream_options.slots,
                total_experts,
                slot_bytes,
                "Expert slot pool adjusted within 5% post-trunk live memory drift"
            );
        }
    }
    allocate_device_slot_pool(model, stream_options, slot_bytes)
}

/// Allocates and preloads bounded streaming MoE resources (`SlotPool`, `ResidencyManager`,
/// `IoPool`) for a GPU `LayerRange` executor whose `GraphWeights` are already in
/// `ExpertResidency::Streaming` mode without calling `try_init_static_moe_residency`.
pub(crate) fn init_streamed_layer_range_resources(
    model: &Arc<Model>,
    planned_policy: &flm_common::policy::ExecutionPolicy,
) -> super::StreamInitState {
    let mut stream_options = super::stream_options_from_policy(model, planned_policy);
    if matches!(
        planned_policy.slots,
        flm_common::policy::SlotCapacity::Explicit(_)
    ) {
        stream_options.slot_sizing = flm_stream::SlotSizingPolicy::Explicit;
    }
    if model
        .context
        .as_ref()
        .as_any()
        .downcast_ref::<flm_ops::CpuDevice>()
        .is_some()
    {
        return super::StreamInitState {
            stream_options,
            slot_pool: None,
            io_pool: None,
            residency_template: None,
            is_fully_resident: true,
        };
    }
    let (mut total_experts, _active, mut max_experts_per_layer) =
        super::compute_expert_counts(model);
    let has_host_experts = total_experts > 0;
    let spec_layer_counts: Vec<usize> = model
        .layers
        .iter()
        .map(|layer| {
            if !layer.is_active() {
                return 0;
            }
            match &layer.mlp {
                flm_model::model::MlpModule::Moe(moe) => moe.experts.len().max(moe.num_experts),
                flm_model::model::MlpModule::Dense(_) => 0,
            }
        })
        .collect();
    if !has_host_experts {
        total_experts = spec_layer_counts
            .iter()
            .copied()
            .fold(0, usize::saturating_add);
        max_experts_per_layer = spec_layer_counts.iter().copied().fold(0, usize::max);
    }
    let slot_bytes = model.expert_bundle_bytes();
    if stream_options.io_threads <= flm_stream::DEFAULT_IO_THREADS {
        stream_options.io_threads = planned_policy.io_threads;
    }
    if total_experts == 0 || slot_bytes == 0 {
        return super::StreamInitState {
            stream_options,
            slot_pool: None,
            io_pool: None,
            residency_template: None,
            is_fully_resident: false,
        };
    }
    if let flm_common::policy::SlotCapacity::AllResident(n) = planned_policy.slots {
        stream_options.slots = if n == 0 {
            total_experts
        } else {
            n.min(total_experts)
        };
    }
    let slot_pool = allocate_post_trunk_moe_slot_pool(
        model,
        &mut stream_options,
        planned_policy,
        total_experts,
        slot_bytes,
    );
    let (residency_template, is_fully_resident) = match slot_pool.as_ref() {
        Some(pool) if pool.num_slots() > 0 && has_host_experts => {
            let preload_params = super::PreloadParams {
                total_experts,
                max_experts_per_layer,
                slot_bytes,
                non_expert_reserve_bytes: planned_policy.floor.non_expert_reserve_bytes(),
                warm_on_start: stream_options.warm_on_start,
                prefill_whole_layer: stream_options.prefill_whole_layer,
                worker_threads: stream_options.io_threads,
            };
            let outcome =
                super::preload_slot_pool_and_warm_page_cache(model, pool, &preload_params);
            let full = outcome.is_fully_resident(total_experts);
            (Some(outcome.residency), full)
        }
        Some(pool) if pool.num_slots() > 0 => (
            Some(flm_stream::ResidencyManager::new_with_topology(
                pool.num_slots(),
                &spec_layer_counts,
            )),
            false,
        ),
        _ => (None, false),
    };
    let io_pool = super::build_streaming_io_pool(
        model,
        slot_pool.as_ref(),
        stream_options.io_threads,
        is_fully_resident,
    );
    super::StreamInitState {
        stream_options,
        slot_pool,
        io_pool,
        residency_template,
        is_fully_resident,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use flm_common::{ExpertId, LayerIdx, SlotId};
    use flm_model::{
        ModelConfig,
        model::{MlpModule, Model},
        modules::linear::{MappedGgufMxfp4Mat, Mxfp4Tile, QuantLinear, RepackedTiles},
    };
    use flm_safetensors::{GgufMappedStore, GgufTensorType, GgufWriter};
    use flm_stream::ResidencyManager;

    use super::{
        PostPreloadEvictScope, ZERO_COPY_GGUF_UNPLACED_EVICT_MEM_WATERMARK_BYTES,
        ZeroCopyGgufEvictPlan, evict_full_archive_duplicate_rss_file,
        evict_post_preload_rss_file_by_scope, select_zero_copy_gguf_evict_plan,
        should_evict_zero_copy_gguf_unplaced_pre_pool,
    };

    const MIB: u64 = 1024 * 1024;
    const TEST_ROWS: usize = 128;
    const TEST_COLS: usize = 512;
    const GROUP_SIZE: usize = 32;
    const BLOCK_BYTES: usize = 17;
    const PROJ_BYTES: usize = TEST_ROWS * TEST_COLS.div_euclid(GROUP_SIZE) * BLOCK_BYTES;

    static SIM_MEM_TEST_LOCK: Mutex<()> = Mutex::new(());

    struct SimMemGuard;

    impl SimMemGuard {
        fn set(avail_bytes: Option<u64>) -> Self {
            flm_stream::set_simulated_mem_available(avail_bytes);
            Self
        }
    }

    impl Drop for SimMemGuard {
        fn drop(&mut self) {
            flm_stream::set_simulated_mem_available(None);
        }
    }

    #[test]
    fn selective_zero_copy_gguf_evict_policy_preserves_unplaced_cache_above_watermark() {
        let watermark = ZERO_COPY_GGUF_UNPLACED_EVICT_MEM_WATERMARK_BYTES;
        assert_eq!(watermark, 1_536 * MIB);
        assert_eq!(
            select_zero_copy_gguf_evict_plan(PostPreloadEvictScope::None, Some(256 * MIB)),
            ZeroCopyGgufEvictPlan::Skip
        );
        assert_eq!(
            select_zero_copy_gguf_evict_plan(
                PostPreloadEvictScope::PreloadedRangesOnly,
                Some(256 * MIB)
            ),
            ZeroCopyGgufEvictPlan::PreloadedOnly
        );
        assert_eq!(
            select_zero_copy_gguf_evict_plan(PostPreloadEvictScope::FullArchive, Some(watermark)),
            ZeroCopyGgufEvictPlan::PreloadedOnly
        );
        assert_eq!(
            select_zero_copy_gguf_evict_plan(
                PostPreloadEvictScope::FullArchive,
                Some(watermark + 512 * MIB)
            ),
            ZeroCopyGgufEvictPlan::PreloadedOnly
        );
        assert_eq!(
            select_zero_copy_gguf_evict_plan(
                PostPreloadEvictScope::FullArchive,
                Some(watermark - 1)
            ),
            ZeroCopyGgufEvictPlan::PreloadedAndUnplaced
        );
        assert_eq!(
            select_zero_copy_gguf_evict_plan(PostPreloadEvictScope::FullArchive, None),
            ZeroCopyGgufEvictPlan::PreloadedOnly
        );
        assert!(!should_evict_zero_copy_gguf_unplaced_pre_pool(Some(
            watermark
        )));
        assert!(!should_evict_zero_copy_gguf_unplaced_pre_pool(None));
        assert!(should_evict_zero_copy_gguf_unplaced_pre_pool(Some(
            watermark - 1
        )));
    }

    #[test]
    fn post_preload_selective_gguf_eviction_targets_preloaded_experts_above_watermark() {
        let _lock = SIM_MEM_TEST_LOCK
            .lock()
            .expect("SIM_MEM_TEST_LOCK not poisoned");

        let tiny = flm_testkit::TinyModelSpec {
            num_layers: 2,
            num_experts: 2,
            hidden_size: 64,
            intermediate_size: 64,
            group_size: 64,
            vocab_size: 128,
        };
        let cfg = ModelConfig::from_json_str(&tiny.config_json_string()).expect("parse config");
        let dev: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
        let mut model = Model::zeros(dev, &cfg);

        let tmp = tempfile::tempdir().expect("create tempdir");
        let gguf_path = tmp.path().join("post_preload_selective_mxfp4.gguf");
        let mut writer = GgufWriter::new();
        writer.add_string("general.architecture", "gpt-oss");
        for name in [
            "blk.1.ffn_up_exps.weight",
            "blk.1.ffn_gate_exps.weight",
            "blk.1.ffn_down_exps.weight",
        ] {
            writer.add_tensor(
                name,
                vec![TEST_COLS as u64, TEST_ROWS as u64, 2],
                GgufTensorType::Mxfp4,
                vec![0x55_u8; PROJ_BYTES * 2],
            );
        }
        writer
            .write_to_file(&gguf_path)
            .expect("write synthetic MXFP4 GGUF");
        let store = Arc::new(GgufMappedStore::open(&gguf_path).expect("open mapped GGUF"));

        let make_mapped = |tensor_name: &str, exp_idx: usize| {
            let start = exp_idx * PROJ_BYTES;
            let mat = MappedGgufMxfp4Mat::try_new(
                &store,
                tensor_name,
                start..start + PROJ_BYTES,
                (TEST_ROWS, TEST_COLS),
            )
            .expect("valid MappedGgufMxfp4Mat");
            QuantLinear::from_repacked_tiles(RepackedTiles::Mxfp4(Mxfp4Tile::MappedGguf(mat)))
        };

        let moe_layer = model.layers.get_mut(1).expect("layer 1 exists");
        let MlpModule::Moe(moe) = &mut moe_layer.mlp else {
            panic!("layer 1 must be MoE");
        };
        for (idx, expert) in moe.experts.iter_mut().enumerate().take(2) {
            expert.expert_id = idx;
            expert.up_proj = make_mapped("blk.1.ffn_up_exps.weight", idx);
            expert.gate_proj = make_mapped("blk.1.ffn_gate_exps.weight", idx);
            expert.down_proj = make_mapped("blk.1.ffn_down_exps.weight", idx);
        }

        // Only expert 0 was copied into `SlotPool`; expert 1 remains unplaced in OS file cache.
        let mut residency = ResidencyManager::new_with_topology(1, &[0, 2]);
        residency.mark_resident(LayerIdx::new(1), ExpertId::new(0), SlotId::new(0));

        // 1. Ample headroom (2 GiB >= 1,536 MiB): evict ONLY preloaded expert 0 (3 projections),
        //    never touching unplaced expert 1!
        {
            let _guard = SimMemGuard::set(Some(2_048 * MIB));
            flm_safetensors::advise::reset_advise_syscall_count();
            evict_full_archive_duplicate_rss_file(&model, false);
            assert_eq!(
                flm_safetensors::advise::advise_syscall_count(),
                0,
                "pre-pool cleanup must preserve unplaced GGUF expert pages when MemAvailable >= 1,536 MiB"
            );

            flm_safetensors::advise::reset_advise_syscall_count();
            let advised = evict_post_preload_rss_file_by_scope(
                &model,
                &residency,
                PostPreloadEvictScope::FullArchive,
                false,
            );
            assert_eq!(
                advised, 3,
                "FullArchive above 1,536 MiB must advise only preloaded expert 0's 3 projections"
            );
            assert_eq!(
                flm_safetensors::advise::advise_syscall_count(),
                3,
                "must issue exactly 3 madvise syscalls for preloaded expert 0 only"
            );
        }

        // 2. Tight memory (1,024 MiB < 1,536 MiB): FullArchive reclaims BOTH preloaded + unplaced
        //    (6 projections), while PreloadedRangesOnly still restricts eviction to expert 0 (3).
        {
            let _guard = SimMemGuard::set(Some(1_024 * MIB));
            flm_safetensors::advise::reset_advise_syscall_count();
            let advised_preloaded_only = evict_post_preload_rss_file_by_scope(
                &model,
                &residency,
                PostPreloadEvictScope::PreloadedRangesOnly,
                false,
            );
            assert_eq!(advised_preloaded_only, 3);
            assert_eq!(flm_safetensors::advise::advise_syscall_count(), 3);

            flm_safetensors::advise::reset_advise_syscall_count();
            let advised_tight = evict_post_preload_rss_file_by_scope(
                &model,
                &residency,
                PostPreloadEvictScope::FullArchive,
                false,
            );
            assert_eq!(
                advised_tight, 6,
                "FullArchive below 1,536 MiB must reclaim both preloaded and unplaced mapped experts"
            );
            assert_eq!(flm_safetensors::advise::advise_syscall_count(), 6);
        }
    }
}
