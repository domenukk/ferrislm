//! Hardware-probed post-trunk slot sizing and device `SlotPool` allocation helpers.

use std::sync::Arc;

use flm_model::model::{MlpModule, Model};
#[cfg(not(target_arch = "wasm32"))]
use flm_stream::VulkanSlotPool;
use flm_stream::{MultiChunkSlotPool, SlotPool, StreamOptions};

mod gguf_mapped;
mod page_cache;
#[cfg(test)]
mod tests;

pub(super) use gguf_mapped::advise_zero_copy_mapped_routed_experts_dontneed;
pub use page_cache::{
    MIN_MEM_AVAILABLE_FOR_EMBED_WILLNEED_BYTES, PostPreloadEvictScope, PostPreloadPageCacheActions,
    PostPreloadPageCacheInputs, STARTUP_DIP_RESAMPLE_ATTEMPTS, STARTUP_DIP_RESAMPLE_DELAY_MS,
    derive_post_preload_page_cache_actions, parse_proc_meminfo_reclaimable_file_cache_bytes,
    parse_proc_status_vm_swap_bytes,
};

/// Minimum free memory headroom (`768 MiB`) retained after `SlotPool` and runtime state allocation
/// on desktops and servers, where other applications share the memory.
const MIN_POST_POOL_FREE_HEADROOM_BYTES: u64 = 768 * 1024 * 1024;

/// Transient post-pool VRAM reserve (`256 MiB`) on discrete GPUs where `SlotPool` allocates from
/// dedicated `DEVICE_LOCAL` VRAM (`VK_EXT_memory_budget` already accounts for desktop compositor VRAM).
const DISCRETE_POST_POOL_VRAM_HEADROOM_BYTES: u64 = 256 * 1024 * 1024;

/// Planned room (`256 MiB`) for transient post-pool allocations on memory-killer platforms.
///
/// Covers pipeline compilation, prefill scratch, and driver objects after the `SlotPool`. The live
/// budget there already excludes [`flm_common::memory_budget::mobile_unplanned_headroom_bytes`].
pub const MOBILE_POST_POOL_TRANSIENT_BYTES: u64 = 256 * 1024 * 1024;

/// Right shift (`headroom_bytes >> 2`, i.e. `25%`) scaling Android's post-pool transient reserve.
///
/// Reserves UMA room for batched GPU prefill scratch (`Kda`/`Mla`/`Moe` tiles) and concurrent
/// `ModelGpuRuntimeCache` session states before computing the Tier-1 `SlotPool` cap.
pub const ANDROID_POST_POOL_TRANSIENT_HEADROOM_SHIFT: u32 = 2;

/// Upper bound (`1 GiB`) on mobile proportional post-pool transient reserve.
///
/// Ensures 16 GB+ Android UMA devices and 12 GiB iPhone Duo still keep all `2,944` routed experts
/// of an 8B MoE resident while 8–12 GB phones retain enough headroom for multi-turn prefill,
/// 3-way concurrent `ModelGpuRuntimeCache` sessions, and `WKWebView`.
pub const ANDROID_MAX_POST_POOL_TRANSIENT_BYTES: u64 = 1024 * 1024 * 1024;

/// Preferred minimum transient post-pool UMA reserve (`512 MiB`) on iOS (`>= 1.5 GiB` headroom).
///
/// On 8 GiB iPhones, `256 MiB` is exhausted by 3-way concurrent sessions, `1,024`-token Metal
/// prefill scratch, and in-process `WKWebView`, triggering Jetsam `SIGKILL` during long agentic
/// workstreams. Scaling `headroom / 4` with a `min(headroom / 3, 512 MiB)` floor keeps `~512–626 MiB`
/// free on 8 GiB iPhones while keeping all `2,944` `edge0-8b` experts resident on 12 GiB iPhone Duo.
pub(crate) const IOS_PREFERRED_MIN_POST_POOL_TRANSIENT_BYTES: u64 = 512 * 1024 * 1024;

/// Numerator (`19`) of the `95%` post-trunk slot realization threshold (`L178.B.1`).
pub const SLOT_SHORTFALL_THRASH_WARN_NUM: usize = 19;

/// Denominator (`20`) of the `95%` post-trunk slot realization threshold (`L178.B.1`).
pub const SLOT_SHORTFALL_THRASH_WARN_DEN: usize = 20;

/// Multiplier (`2`) establishing the minimum active-token double-buffer slot floor (`top_k * 2`).
const TOPOLOGY_FLOOR_TOPK_MULTIPLIER: usize = 2;

/// Divisor (`3`) scaling the preferred iOS transient post-pool headroom floor (`headroom / 3`).
const IOS_TRANSIENT_FLOOR_DIVISOR: u64 = 3;

/// Divisor (`2`) halving slot requests during device allocation backoff.
const ALLOC_BACKOFF_DIVISOR: usize = 2;

/// Check whether `realised_slots` falls below `95%` of `requested_slots.min(total_experts)`.
///
/// Distinguishes genuine memory shortfalls from `<= 5%` post-trunk live memory drift (`L178.B.1`).
#[must_use]
pub fn is_significant_slot_shortfall(
    requested_slots: usize,
    realised_slots: usize,
    total_experts: usize,
) -> bool {
    let target = requested_slots.min(total_experts);
    let scaled_realised = realised_slots.saturating_mul(SLOT_SHORTFALL_THRASH_WARN_DEN);
    let min_tolerated_scaled = target.saturating_mul(SLOT_SHORTFALL_THRASH_WARN_NUM);
    realised_slots < target && scaled_realised < min_tolerated_scaled
}

/// Allocate a chunked slot pool, halving the request down to `floor_slots` until accepted.
///
/// `slot_group` (the largest per-layer expert count) aligns chunks to whole layer partitions.
fn init_chunked_pool_with_backoff(
    device: &dyn gpu_compute::ComputeDevice,
    stream_options: &mut StreamOptions,
    slot_bytes: usize,
    floor_slots: usize,
    slot_group: usize,
) -> Option<Arc<dyn SlotPool>> {
    let requested = stream_options.slots;
    let mut attempt = requested;
    loop {
        let mut attempt_options = stream_options.clone();
        attempt_options.slots = attempt;
        match MultiChunkSlotPool::from_options_with_slot_size(
            device,
            &attempt_options,
            slot_bytes,
            slot_group,
        ) {
            Ok(pool) => {
                stream_options.slots = pool.num_slots();
                if attempt < requested {
                    tracing::warn!(
                        requested,
                        allocated = pool.num_slots(),
                        "Chunked SlotPool allocated below the requested residency after backoff"
                    );
                }
                let pool: Arc<dyn SlotPool> = Arc::new(pool);
                return Some(pool);
            }
            Err(err) if attempt > floor_slots => {
                let halved = attempt.div_euclid(ALLOC_BACKOFF_DIVISOR);
                let next = halved.max(floor_slots);
                tracing::warn!(
                    error = %err,
                    attempted_slots = attempt,
                    next_slots = next,
                    "Chunked SlotPool allocation failed; retrying with fewer slots"
                );
                attempt = next;
            }
            Err(err) => {
                tracing::error!(
                    error = %err,
                    attempted_slots = attempt,
                    floor_slots,
                    "Chunked SlotPool allocation failed down to the topology floor"
                );
                return None;
            }
        }
    }
}

/// Derive [`flm_common::policy::ExecutionPolicy`] and auto-sized slot pool capacity.
///
/// Honours `agent.toml` [`flm_common::policy::MemoryConfig`] overrides (`expert_cache_fraction`,
/// `host_reserve_bytes`) (`L76.E.1`).
///
/// # Errors
/// Returns [`flm_common::policy::ConfigError`] if configured memory limits exceed device capacity.
pub fn resolve_auto_slot_pool_for_profile(
    profile: &flm_common::policy::DeviceProfile,
    model: &flm_common::ModelSpec,
    config: &flm_common::policy::MemoryConfig,
) -> Result<(flm_common::policy::ExecutionPolicy, usize), flm_common::policy::ConfigError> {
    let shape = flm_common::policy::SessionShape::from_memory_config(config);
    let policy = flm_common::policy::plan_with_config(profile, model, &shape, config)?;
    let total_experts = model.total_routed_experts();
    let slots = if total_experts == 0 {
        0
    } else {
        resolve_slot_count(
            flm_stream::SlotSizingDecision::DeriveFromModel,
            policy.slots.count(),
            policy.slots.count(),
            total_experts,
        )
    };
    Ok((policy, slots))
}

/// Resolve the final expert slot-pool capacity (`docs/design/memory_budget_and_hot_path.md` §1.2).
///
/// Pure and device-free so the sizing rule is testable without a GPU or a loaded checkpoint.
pub(crate) fn resolve_slot_count(
    decision: flm_stream::SlotSizingDecision,
    requested_slots: usize,
    planned_slots: usize,
    total_experts: usize,
) -> usize {
    let chosen = match decision {
        flm_stream::SlotSizingDecision::HonourRequested => requested_slots,
        flm_stream::SlotSizingDecision::DeriveFromModel => planned_slots,
    };
    chosen.clamp(1, total_experts)
}

pub(crate) fn allocate_device_slot_pool(
    model: &Model,
    stream_options: &mut StreamOptions,
    slot_bytes: usize,
) -> Option<Arc<dyn SlotPool>> {
    let (total_experts, _active, slot_group) = crate::stream_init::compute_expert_counts(model);
    gguf_mapped::reconcile_zero_copy_gguf_live_slot_cap(
        model,
        stream_options,
        slot_bytes,
        total_experts,
    );
    let topology_floor = model
        .config
        .num_experts_per_tok
        .saturating_mul(TOPOLOGY_FLOOR_TOPK_MULTIPLIER)
        .max(flm_common::policy::MIN_SLOTS)
        .min(total_experts.max(1));
    if cfg!(target_arch = "wasm32")
        || !matches!(
            model.context.caps().upload_strategy,
            gpu_compute::UploadStrategy::DirectUnified
                | gpu_compute::UploadStrategy::StagingBufferCopy
        )
    {
        return init_chunked_pool_with_backoff(
            model.context.as_ref(),
            stream_options,
            slot_bytes,
            topology_floor,
            slot_group,
        );
    }
    #[cfg(target_arch = "wasm32")]
    {
        None
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let single_arena_slots =
            flm_stream::max_single_arena_slots(model.context.as_ref(), slot_bytes);
        if stream_options.slots > single_arena_slots {
            tracing::info!(
                requested_slots = stream_options.slots,
                single_arena_slots,
                topology_floor,
                "Slot request exceeds one bindable arena; using a chunked slot pool"
            );
            return init_chunked_pool_with_backoff(
                model.context.as_ref(),
                stream_options,
                slot_bytes,
                topology_floor,
                slot_group,
            );
        }
        match VulkanSlotPool::from_options_with_slot_size(
            model.context.as_ref(),
            stream_options,
            slot_bytes,
        ) {
            Ok(pool) => {
                stream_options.slots = pool.num_slots();
                let pool: Arc<dyn SlotPool> = Arc::new(pool);
                Some(pool)
            }
            Err(err) => {
                let fallback_start = stream_options
                    .slots
                    .div_euclid(ALLOC_BACKOFF_DIVISOR)
                    .max(topology_floor);
                tracing::warn!(
                    error = %err,
                    requested_slots = stream_options.slots,
                    fallback_start,
                    topology_floor,
                    "Single-arena Vulkan SlotPool allocation failed; backing off via chunked SlotPool"
                );
                if stream_options.slots <= topology_floor {
                    return None;
                }
                stream_options.slots = fallback_start;
                init_chunked_pool_with_backoff(
                    model.context.as_ref(),
                    stream_options,
                    slot_bytes,
                    topology_floor,
                    slot_group,
                )
            }
        }
    }
}

/// Maximum total routed expert footprint (`512 MiB`) permitted for `ExpertResidency::Static`
/// inside 32-bit `wasm32` linear memory; larger MoE checkpoints stream through `MultiChunkSlotPool`.
const WASM32_MAX_STATIC_EXPERT_BYTES: u64 = 512 * 1024 * 1024;

/// Returns a [`flm_common::ModelSpec`] narrowed strictly to `model`'s active decoder layers.
///
/// Sparse `LayerRange` workers use this to size slots, KV reserves, and static residency against
/// their loaded shard rather than the full unsharded checkpoint.
#[must_use]
pub fn shard_scoped_model_spec(model: &Model) -> flm_common::ModelSpec {
    let base = model.spec();
    let total_layers = model.layers.len();
    let active_count = model.layers.iter().filter(|l| l.is_active()).count();
    let has_embed = model.word_embeddings.out_features > 0
        && (!model.word_embeddings.w_q.is_empty() || model.word_embeddings.is_non_affine4());
    let has_head = model.lm_head.out_features > 0
        && (!model.lm_head.w_q.is_empty() || model.lm_head.is_non_affine4());
    if active_count == total_layers && (has_embed || has_head) {
        return base.clone();
    }
    let mut spec = base.clone();
    let mut new_attn_cfgs = Vec::new();
    let mut new_mlp_cfgs = Vec::new();
    let mut attn_remap = std::collections::BTreeMap::new();
    let mut mlp_remap = std::collections::BTreeMap::new();
    let mut active_plans = Vec::with_capacity(active_count);
    for (idx, layer) in model.layers.iter().enumerate() {
        if !layer.is_active() {
            continue;
        }
        let Some(orig_plan) = base.layers.get(idx) else {
            continue;
        };
        let old_attn = orig_plan.attn_cfg.get();
        let new_attn_idx = if let Some(mapped) = attn_remap.get(&old_attn).copied() {
            mapped
        } else {
            let next_idx = new_attn_cfgs.len();
            if let Some(cfg) = base.attn_cfgs.get(old_attn) {
                new_attn_cfgs.push(cfg.clone());
            }
            attn_remap.insert(old_attn, next_idx);
            next_idx
        };
        let old_mlp = orig_plan.mlp_cfg.get();
        let new_mlp_idx = if let Some(mapped) = mlp_remap.get(&old_mlp).copied() {
            mapped
        } else {
            let next_idx = new_mlp_cfgs.len();
            if let Some(cfg) = base.mlp_cfgs.get(old_mlp) {
                new_mlp_cfgs.push(cfg.clone());
            }
            mlp_remap.insert(old_mlp, next_idx);
            next_idx
        };
        let mut remapped = *orig_plan;
        match u16::try_from(new_attn_idx) {
            Ok(a_u16) => remapped.attn_cfg = flm_common::CfgIdx::new(a_u16),
            Err(err) => {
                tracing::warn!(layer = idx, error = %err, "shard_scoped_model_spec attn_cfg overflow");
            }
        }
        match u16::try_from(new_mlp_idx) {
            Ok(m_u16) => remapped.mlp_cfg = flm_common::CfgIdx::new(m_u16),
            Err(err) => {
                tracing::warn!(layer = idx, error = %err, "shard_scoped_model_spec mlp_cfg overflow");
            }
        }
        active_plans.push(remapped);
    }
    spec.layers = active_plans;
    if !new_attn_cfgs.is_empty() {
        spec.attn_cfgs = new_attn_cfgs;
    }
    if !new_mlp_cfgs.is_empty() {
        spec.mlp_cfgs = new_mlp_cfgs;
    }
    spec.dims.num_hidden_layers = spec.layers.len();
    if active_count < total_layers {
        if !has_embed && !has_head {
            spec.dims.vocab_size = 0;
        } else if has_embed != has_head {
            spec.dims.tie_word_embeddings = true;
        }
    }
    spec
}

pub(crate) fn has_live_memory_for_static_experts(
    model: &Model,
    planned_policy: &flm_common::policy::ExecutionPolicy,
    total_experts: usize,
    slot_bytes: usize,
) -> bool {
    let expert_bytes = (total_experts as u64).saturating_mul(slot_bytes as u64);
    if cfg!(target_arch = "wasm32") && expert_bytes > WASM32_MAX_STATIC_EXPERT_BYTES {
        return false;
    }
    let shard_spec = shard_scoped_model_spec(model);
    let shard_floor = flm_common::policy::compute_feasibility_floor(
        &shard_spec,
        &flm_common::policy::SessionShape::default(),
        planned_policy.io_threads,
    );
    let non_expert_reserve = planned_policy
        .floor
        .non_expert_reserve_bytes()
        .min(shard_floor.non_expert_reserve_bytes());
    let required = non_expert_reserve.saturating_add(expert_bytes);
    let alloc = model
        .context
        .memory_usage()
        .map_or(0, |u| u.allocated_bytes);
    let gpu_ok = model
        .context
        .memory_usage()
        .and_then(|u| u.available_bytes.filter(|&b| b > 0))
        .is_none_or(|avail| {
            let with_gtt = if let Some(gtt) = model.context.gtt_available_bytes() {
                avail.saturating_add(gtt)
            } else {
                avail
            };
            with_gtt.saturating_add(alloc) >= required
        });
    let os_ok = match (
        flm_stream::read_mem_available_bytes(),
        flm_stream::read_safety_watermark_bytes(),
    ) {
        (Ok(avail), Ok(wm)) => {
            let live_usable = avail.saturating_add(alloc).saturating_sub(wm);
            let is_unified = matches!(
                model.context.caps().upload_strategy,
                gpu_compute::UploadStrategy::DirectUnified
            ) || matches!(
                model.context.caps().kind_hint,
                gpu_compute::DeviceKindHint::IntegratedGpu
            );
            let effective_usable = if cfg!(target_os = "macos")
                && is_unified
                && flm_common::simulated_mem_available().is_none()
            {
                let host_uma_ceiling = flm_stream::read_mem_total_bytes().map_or(0, |total| {
                    total.saturating_sub(flm_common::memory_budget::default_host_reserve_bytes(
                        total,
                    ))
                });
                live_usable.max(host_uma_ceiling)
            } else {
                live_usable
            };
            effective_usable >= required
        }
        _ => true,
    };
    gpu_ok && os_ok
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct PostTrunkSlotLimits {
    pub(crate) candidate_slots: usize,
    pub(crate) total_experts: usize,
    pub(crate) slot_bytes: usize,
    pub(crate) num_experts_per_tok: usize,
    pub(crate) moe_layers: usize,
    pub(crate) single_arena_cap: usize,
    pub(crate) live_avail_bytes: Option<u64>,
    pub(crate) state_floor_bytes: u64,
    /// Attention-KV bytes kept for the protected context window
    /// ([`flm_common::memory_budget::context_floor_reserve_bytes`]).
    pub(crate) context_reserve_bytes: u64,
    /// Fill the live budget with expert slots (auto-sized pools on platforms that kill
    /// over-budget processes): every byte the runtime does not need is better spent on resident
    /// experts than left idle, and no other application shares a foreground app's budget there.
    pub(crate) fill_live_budget: bool,
    /// Size the live budget with the phone rule (whole live budget minus the runtime reserve and
    /// [`MOBILE_POST_POOL_TRANSIENT_BYTES`], up to [`Self::tier1_cap_bytes`]) instead of the
    /// desktop rule. Set on platforms that kill over-budget processes for both auto-sized pools
    /// and explicit slot requests, so an explicit request never gets fewer slots than auto-sizing.
    pub(crate) mobile_budget: bool,
    /// Upper bound on the pool's bytes from the platform's two-tier residency policy (Android:
    /// [`android_tier1_slot_pool_bytes`]); experts beyond it stay in the reclaimable page cache.
    pub(crate) tier1_cap_bytes: Option<u64>,
    pub(crate) is_configured_budget: bool,
    /// True when `live_avail_bytes` measures dedicated discrete GPU VRAM rather than shared host RAM.
    pub(crate) discrete_vram_budget: bool,
}

/// Pure calculation of the post-trunk expert slot cap from probed available memory, runtime state
/// floor, and single-arena bind limits across any device hardware.
///
/// With [`PostTrunkSlotLimits::fill_live_budget`] the pool takes the whole live budget minus the
/// runtime reserve and [`MOBILE_POST_POOL_TRANSIENT_BYTES`], up to
/// [`PostTrunkSlotLimits::tier1_cap_bytes`]; a chunked pool lifts the single-arena limit.
/// Otherwise (desktops and servers) the pool also leaves
/// [`MIN_POST_POOL_FREE_HEADROOM_BYTES`] and at least half of the available memory to the rest of
/// the system, and stays within the planned candidate.
#[must_use]
pub(crate) fn derive_post_trunk_slot_cap_from_limits(limits: &PostTrunkSlotLimits) -> usize {
    let PostTrunkSlotLimits {
        candidate_slots,
        total_experts,
        slot_bytes,
        num_experts_per_tok,
        moe_layers,
        single_arena_cap,
        live_avail_bytes,
        state_floor_bytes,
        context_reserve_bytes,
        fill_live_budget,
        mobile_budget,
        tier1_cap_bytes,
        is_configured_budget,
        discrete_vram_budget,
    } = *limits;
    if slot_bytes == 0 || total_experts == 0 {
        return candidate_slots;
    }
    let topology_floor = num_experts_per_tok
        .saturating_mul(TOPOLOGY_FLOOR_TOPK_MULTIPLIER)
        .max(flm_common::policy::MIN_SLOTS)
        .min(total_experts);
    let min_p = moe_layers
        .saturating_mul(num_experts_per_tok.saturating_mul(TOPOLOGY_FLOOR_TOPK_MULTIPLIER));
    let arena_target_cap = if single_arena_cap > 0 {
        let w = single_arena_cap
            .saturating_sub(TOPOLOGY_FLOOR_TOPK_MULTIPLIER)
            .max(1);
        let t = candidate_slots
            .min(min_p.saturating_mul(TOPOLOGY_FLOOR_TOPK_MULTIPLIER))
            .max(min_p);
        if single_arena_cap >= min_p {
            single_arena_cap
        } else {
            t.div_ceil(w).max(1).saturating_mul(w)
        }
    } else {
        candidate_slots
    };
    let runtime_reserve = state_floor_bytes.saturating_add(context_reserve_bytes);
    let live_budget_slots = live_avail_bytes.map_or(total_experts, |avail| {
        let slot_budget_bytes = if mobile_budget {
            let base_avail = avail
                .saturating_sub(runtime_reserve.saturating_add(MOBILE_POST_POOL_TRANSIENT_BYTES));
            match tier1_cap_bytes {
                Some(cap) => base_avail.min(cap),
                None => base_avail,
            }
        } else if discrete_vram_budget {
            avail.saturating_sub(
                runtime_reserve.saturating_add(DISCRETE_POST_POOL_VRAM_HEADROOM_BYTES),
            )
        } else {
            avail
                .saturating_sub(runtime_reserve.saturating_add(MIN_POST_POOL_FREE_HEADROOM_BYTES))
                .min(avail >> 1)
        };
        usize::try_from(slot_budget_bytes.div_euclid(slot_bytes as u64))
            .unwrap_or(total_experts)
            .max(topology_floor)
            .min(total_experts)
    });
    if fill_live_budget && live_avail_bytes.is_some() {
        live_budget_slots
    } else if is_configured_budget || (mobile_budget && live_avail_bytes.is_some()) {
        // Configured budgets and explicit requests on phones are honoured up to the live budget;
        // a chunked pool lifts the single-arena limit, so the arena target does not cap them.
        candidate_slots.min(live_budget_slots)
    } else {
        candidate_slots.min(arena_target_cap).min(live_budget_slots)
    }
}

/// Computes extra post-trunk GPU VRAM allocations that occur after `SlotPool` sizing on discrete
/// GPUs: [`crate::device_anchor_ring::DeviceAnchorRing`], pooled KDA `StreamMode::Verify` window
/// snapshot buffers, and per-layer DSA `device_indexer_k_buf` caches.
fn discrete_post_trunk_extra_vram_bytes(
    model: &Model,
    shard_spec: &flm_common::ModelSpec,
    context_tokens: usize,
) -> u64 {
    let recurrent = shard_spec.recurrent_state_bytes() as u64;
    let anchor_ring_bytes =
        (flm_common::memory_budget::DEFAULT_ANCHOR_RING_CAPACITY as u64).saturating_mul(recurrent);
    let verify_window_kda_bytes =
        recurrent.div_ceil(crate::stream_init::BROWSER_CLASS_S_VERIFY_WINDOWS as u64);
    let mut dsa_indexer_k_bytes = 0_u64;
    if context_tokens > 0 {
        for layer in &model.layers {
            if layer.is_active()
                && let flm_model::model::AttentionModule::Mla(mla) = &layer.attention
                && let Some(ref idx) = mla.dsa_indexer
            {
                let per_tok = (idx.spec.key_dim() as u64).saturating_mul(size_of::<f32>() as u64);
                dsa_indexer_k_bytes = dsa_indexer_k_bytes
                    .saturating_add(per_tok.saturating_mul(context_tokens as u64));
            }
        }
    }
    anchor_ring_bytes
        .saturating_add(verify_window_kda_bytes)
        .saturating_add(dsa_indexer_k_bytes)
}

#[derive(Debug, Clone, Copy)]
pub(super) struct LivePostTrunkCapInputs {
    pub(super) slot_bytes: usize,
    pub(super) total_experts: usize,
    pub(super) candidate_slots: usize,
    pub(super) state_floor_bytes: u64,
    pub(super) kv_precision: flm_common::policy::KvPrecision,
    pub(super) auto_sizing: bool,
    pub(super) is_configured_budget: bool,
}

fn read_total_ram_or_avail(avail: u64) -> u64 {
    match flm_stream::read_mem_total_bytes() {
        Ok(total) => total,
        Err(err) => {
            tracing::debug!(error = %err, "Failed reading MemTotal; falling back to available memory");
            avail
        }
    }
}

pub(super) fn compute_live_post_trunk_slot_cap_inner(
    model: &Model,
    shard_spec: &flm_common::ModelSpec,
    inputs: &LivePostTrunkCapInputs,
) -> usize {
    let single_arena_cap =
        flm_stream::max_single_arena_slots(model.context.as_ref(), inputs.slot_bytes);
    let moe_layers = model
        .layers
        .iter()
        .filter(|l| {
            l.is_active() && matches!(&l.mlp, MlpModule::Moe(moe) if !moe.experts.is_empty())
        })
        .count();
    let os_avail = match flm_stream::read_mem_available_bytes() {
        Ok(bytes) => Some(bytes),
        Err(err) => {
            tracing::debug!(error = %err, "Failed to read OS available memory for live slot cap");
            None
        }
    };
    let gpu_usage = model.context.memory_usage();
    let gpu_avail = if flm_common::simulated_mem_available().is_some() {
        None
    } else {
        gpu_usage.and_then(|u| u.available_bytes.filter(|&b| b > 0))
    };
    let os_avail = if cfg!(target_arch = "wasm32") && gpu_avail.is_none() {
        let gpu_allocated = gpu_usage.map_or(0, |u| u.allocated_bytes);
        os_avail.map(|avail| avail.saturating_sub(gpu_allocated))
    } else {
        os_avail
    };
    let mobile_budget =
        flm_common::memory_budget::OS_MEMORY_KILLER_PLATFORM && !inputs.is_configured_budget;
    let fill_live_budget = mobile_budget && inputs.auto_sizing;
    let discrete_vram_budget = matches!(
        model.context.caps().kind_hint,
        gpu_compute::DeviceKindHint::DiscreteGpu
    ) && matches!(
        model.context.caps().upload_strategy,
        gpu_compute::UploadStrategy::StagingBufferCopy
    ) && gpu_avail.is_some_and(|g| os_avail.is_none_or(|o| g <= o));
    let os_avail = if flm_common::simulated_mem_available().is_none() && !discrete_vram_budget {
        os_avail.map(|avail| {
            let total_ram = read_total_ram_or_avail(avail);
            let planned_slot_bytes = (inputs.candidate_slots.min(inputs.total_experts) as u64)
                .saturating_mul(inputs.slot_bytes as u64);
            let planned_usable = planned_slot_bytes
                .saturating_add(inputs.state_floor_bytes)
                .saturating_add(MOBILE_POST_POOL_TRANSIENT_BYTES)
                .saturating_add(flm_common::memory_budget::LIVE_UMA_HEADROOM_BYTES);
            page_cache::stabilize_live_os_avail_on_startup_dip(
                model,
                avail,
                total_ram,
                planned_usable,
                mobile_budget,
            )
        })
    } else {
        os_avail
    };
    let live_avail = match (os_avail, gpu_avail) {
        (Some(o), Some(g)) => Some(o.min(g)),
        (Some(o), None) => Some(o),
        (None, Some(g)) => Some(g),
        (None, None) => None,
    }
    .map(|avail| {
        let total_ram = read_total_ram_or_avail(avail);
        flm_common::memory_budget::plannable_live_memory_bytes(avail, total_ram)
    });
    let context_floor_toks = live_avail.map_or(0, |avail| {
        flm_common::memory_budget::context_floor_tokens(shard_spec, avail, inputs.kv_precision)
    });
    let context_reserve_bytes = live_avail.map_or(0, |avail| {
        flm_common::memory_budget::context_floor_reserve_bytes(
            shard_spec,
            avail,
            inputs.kv_precision,
        )
    });
    let state_floor = if discrete_vram_budget {
        inputs
            .state_floor_bytes
            .saturating_add(discrete_post_trunk_extra_vram_bytes(
                model,
                shard_spec,
                context_floor_toks,
            ))
    } else {
        inputs.state_floor_bytes
    };
    let tier1_cap_bytes = if cfg!(target_os = "android") && mobile_budget {
        live_avail.and_then(|headroom| {
            android_tier1_slot_pool_bytes(
                model,
                headroom,
                state_floor.saturating_add(context_reserve_bytes),
            )
        })
    } else if cfg!(target_os = "ios") && mobile_budget {
        live_avail.map(|headroom| {
            ios_tier1_slot_pool_bytes(headroom, state_floor.saturating_add(context_reserve_bytes))
        })
    } else {
        None
    };
    let slots = derive_post_trunk_slot_cap_from_limits(&PostTrunkSlotLimits {
        candidate_slots: inputs.candidate_slots,
        total_experts: inputs.total_experts,
        slot_bytes: inputs.slot_bytes,
        num_experts_per_tok: model.config.num_experts_per_tok,
        moe_layers,
        single_arena_cap,
        live_avail_bytes: live_avail,
        state_floor_bytes: state_floor,
        context_reserve_bytes,
        fill_live_budget,
        mobile_budget,
        tier1_cap_bytes,
        is_configured_budget: inputs.is_configured_budget,
        discrete_vram_budget,
    });
    tracing::info!(
        slots,
        candidate_slots = inputs.candidate_slots,
        total_experts = inputs.total_experts,
        slot_bytes = inputs.slot_bytes,
        ?live_avail,
        state_floor,
        context_reserve_bytes,
        fill_live_budget,
        mobile_budget,
        ?tier1_cap_bytes,
        "Sized the expert slot pool from live memory"
    );
    slots
}

/// Cap the expert slot pool by the memory that is live-available after the trunk loaded.
///
/// `auto_sizing` is false for an explicit slot request, which is honoured (and only clamped to the
/// live budget) even on platforms where an auto-sized pool fills the budget.
pub(crate) fn compute_live_post_trunk_slot_cap(
    model: &Model,
    planned_policy: &flm_common::policy::ExecutionPolicy,
    slot_bytes: usize,
    total_experts: usize,
    candidate_slots: usize,
    auto_sizing: bool,
) -> usize {
    let shard_spec = shard_scoped_model_spec(model);
    let shard_floor = flm_common::policy::compute_feasibility_floor(
        &shard_spec,
        &flm_common::policy::SessionShape::default(),
        planned_policy.io_threads,
    );
    let shard_state_floor = shard_floor
        .recurrent_state_bytes
        .saturating_add(shard_floor.activation_arena_bytes)
        .saturating_add(shard_floor.io_staging_bytes);
    let state_floor = planned_policy
        .floor
        .recurrent_state_bytes
        .saturating_add(planned_policy.floor.activation_arena_bytes)
        .saturating_add(planned_policy.floor.io_staging_bytes)
        .min(shard_state_floor);
    let is_configured_budget = matches!(
        planned_policy.memory_budget.source,
        flm_common::policy::BudgetSource::Configured { .. }
    );
    compute_live_post_trunk_slot_cap_inner(
        model,
        &shard_spec,
        &LivePostTrunkCapInputs {
            slot_bytes,
            total_experts,
            candidate_slots,
            state_floor_bytes: state_floor,
            kv_precision: planned_policy.quant.kv,
            auto_sizing,
            is_configured_budget,
        },
    )
}

/// Compute the transient post-pool UMA reserve withheld before sizing Android's Tier-1 `SlotPool`.
///
/// Scales as `clamp(headroom_bytes / 4, MOBILE_POST_POOL_TRANSIENT_BYTES, ANDROID_MAX_POST_POOL_TRANSIENT_BYTES)`.
#[must_use]
pub const fn android_post_pool_transient_reserve_bytes(headroom_bytes: u64) -> u64 {
    let proportional = headroom_bytes >> ANDROID_POST_POOL_TRANSIENT_HEADROOM_SHIFT;
    if proportional < MOBILE_POST_POOL_TRANSIENT_BYTES {
        MOBILE_POST_POOL_TRANSIENT_BYTES
    } else if proportional > ANDROID_MAX_POST_POOL_TRANSIENT_BYTES {
        ANDROID_MAX_POST_POOL_TRANSIENT_BYTES
    } else {
        proportional
    }
}

/// Compute the transient post-pool UMA reserve withheld before sizing iOS's `SlotPool`.
///
/// Scales as `clamp(headroom_bytes / 4, MOBILE_POST_POOL_TRANSIENT_BYTES, ANDROID_MAX_POST_POOL_TRANSIENT_BYTES)`,
/// raised to `min(headroom_bytes / 3, IOS_PREFERRED_MIN_POST_POOL_TRANSIENT_BYTES)` so 8 GiB
/// iPhones retain `~512–626 MiB` after `SlotPool` for concurrent sessions, Metal prefill scratch,
/// and `WKWebView`, while 12 GiB iPhone Duo retains `1 GiB` and still keeps `edge0-8b` fully resident.
#[must_use]
pub(crate) const fn ios_post_pool_transient_reserve_bytes(headroom_bytes: u64) -> u64 {
    let base = android_post_pool_transient_reserve_bytes(headroom_bytes);
    let one_third = headroom_bytes.div_euclid(IOS_TRANSIENT_FLOOR_DIVISOR);
    let preferred_floor = if one_third < IOS_PREFERRED_MIN_POST_POOL_TRANSIENT_BYTES {
        one_third
    } else {
        IOS_PREFERRED_MIN_POST_POOL_TRANSIENT_BYTES
    };
    if preferred_floor > base {
        preferred_floor
    } else {
        base
    }
}

/// iOS's Tier-1 `SlotPool` byte cap out of post-trunk `headroom_bytes`.
#[must_use]
pub(crate) const fn ios_tier1_slot_pool_bytes(
    headroom_bytes: u64,
    runtime_reserve_bytes: u64,
) -> u64 {
    let transient = ios_post_pool_transient_reserve_bytes(headroom_bytes);
    headroom_bytes.saturating_sub(runtime_reserve_bytes.saturating_add(transient))
}

/// Compute Android's Tier-1 (`SlotPool`) and Tier-2 (`RssFile`) byte targets after reserving
/// `runtime_reserve_bytes + android_post_pool_transient_reserve_bytes(headroom_bytes)`.
#[must_use]
pub const fn compute_android_tier1_targets_post_reserve(
    accounting: flm_stream::adaptive::UmaAllocationAccounting,
    headroom_bytes: u64,
    mem_not_visible_bytes: u64,
    rss_anon_bytes: u64,
    runtime_reserve_bytes: u64,
) -> flm_stream::adaptive::TierBudgetTargets {
    let transient_reserve_bytes = android_post_pool_transient_reserve_bytes(headroom_bytes);
    let post_pool_reserve_bytes = runtime_reserve_bytes.saturating_add(transient_reserve_bytes);
    let net_headroom_bytes = headroom_bytes.saturating_sub(post_pool_reserve_bytes);
    let base_anon_bytes = rss_anon_bytes.saturating_add(runtime_reserve_bytes);
    flm_stream::adaptive::AdaptiveBudgetController::compute_targets(
        accounting,
        net_headroom_bytes,
        mem_not_visible_bytes,
        base_anon_bytes,
    )
}

/// Android's Tier-1 (GPU slot pool) budget out of `headroom_bytes` (live available memory less
/// the safety watermark), per the two-tier residency policy (`docs/android.md` §1.3.5).
///
/// Deducts `runtime_reserve_bytes + android_post_pool_transient_reserve_bytes(headroom_bytes)`
/// first so prefill scratch, concurrent `ModelGpuRuntimeCache` session states, and positional-read
/// page cache always retain headroom on 12 GB UMA phones. Drivers that bill unified GPU memory to
/// graphics/`dmabuf` (`Mali`, `Adreno`) get 80 % of that post-reserve headroom. Drivers that bill
/// it to `RssAnon` (`Tensor G5` `PowerVR`) stay under 80 % of the backgrounded
/// `MemoryLimiter:AnonSwap` ceiling left after `rss_anon + runtime_reserve_bytes`. `None` when the
/// accounting cannot be probed.
fn android_tier1_slot_pool_bytes(
    model: &Model,
    headroom_bytes: u64,
    runtime_reserve_bytes: u64,
) -> Option<u64> {
    let accounting = match flm_stream::adaptive::probe_vulkan_anon_billing_for_device(
        model.context.as_ref(),
        None,
    ) {
        Ok(accounting) => accounting,
        Err(err) => {
            tracing::warn!(error = %err, "Could not probe how the GPU driver bills unified memory");
            return None;
        }
    };
    let total_ram = match flm_stream::read_mem_total_bytes() {
        Ok(bytes) => bytes,
        Err(err) => {
            tracing::warn!(error = %err, "Could not read MemTotal for Android residency budget");
            return None;
        }
    };
    let rss_anon_bytes = match flm_stream::adaptive::read_proc_self_rss_anon_bytes() {
        Ok(rss_anon) => rss_anon,
        Err(err) => {
            tracing::warn!(error = %err, "Could not read RssAnon for Android residency budget");
            0
        }
    };
    let targets = compute_android_tier1_targets_post_reserve(
        accounting,
        headroom_bytes,
        flm_stream::android_mem_not_visible_bytes(total_ram),
        rss_anon_bytes,
        runtime_reserve_bytes,
    );
    tracing::info!(
        ?accounting,
        raw_headroom_bytes = headroom_bytes,
        net_headroom_bytes = targets.headroom_bytes,
        runtime_reserve_bytes,
        post_pool_transient_bytes = android_post_pool_transient_reserve_bytes(headroom_bytes),
        mem_not_visible_bytes = targets.mem_not_visible_bytes,
        base_anon_bytes = targets.base_anon_bytes,
        slot_pool_bytes = targets.slot_pool_bytes,
        page_cache_bytes = targets.rss_file_bytes,
        "Android two-tier residency budget"
    );
    Some(targets.slot_pool_bytes)
}
