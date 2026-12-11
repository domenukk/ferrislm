//! Dynamic two-tier memory sizing and persistent I/O pool initialization.

use std::{path::Path, sync::Arc};

use flm_common::{ExpertId, LayerIdx, SlotId};
use flm_model::model::{MlpModule, Model};
use flm_stream::{IoPool, ResidencyManager, SlotPool, StreamOptions};

mod ondemand;
mod post_preload;
mod slot_sizing;
pub use flm_common::memory_budget::{
    InitialStreamResidencyMode, PrerouterPresence, STREAMED_MOE_FALLBACK_MIN_PREFETCH_DEPTH,
    STREAMED_MOE_PREROUTER_MIN_PREFETCH_DEPTH, SlotBudgetPolicy, StreamedPrefetchResolution,
    resolve_post_preload_prefetch_depth,
};
use ondemand::{build_preload_slot_tasks, init_residency_with_partitions};
pub(crate) use post_preload::init_streamed_layer_range_resources;
pub use post_preload::{
    BROWSER_CLASS_S_VERIFY_WINDOWS, BROWSER_SOFT_MISS_WORKING_SET_MULTIPLIER,
    BrowserClassSDispatchPlan, ClassSPoolTopology, MIN_LAYERS_PER_VERIFY_WINDOW,
    PostPreloadModeInputs, PreloadResidencyState, StreamPoolBacking, StreamTargetPlatform,
    normalize_post_preload_stream_mode_for_target,
};
use post_preload::{
    allocate_post_trunk_moe_slot_pool, normalize_post_preload_stream_mode,
    preload_trunk_graph_weights, try_init_static_moe_residency,
};
pub use slot_sizing::{
    ANDROID_MAX_POST_POOL_TRANSIENT_BYTES, ANDROID_POST_POOL_TRANSIENT_HEADROOM_SHIFT,
    MIN_MEM_AVAILABLE_FOR_EMBED_WILLNEED_BYTES, MOBILE_POST_POOL_TRANSIENT_BYTES,
    PostPreloadEvictScope, PostPreloadPageCacheActions, PostPreloadPageCacheInputs,
    SLOT_SHORTFALL_THRASH_WARN_DEN, SLOT_SHORTFALL_THRASH_WARN_NUM, STARTUP_DIP_RESAMPLE_ATTEMPTS,
    STARTUP_DIP_RESAMPLE_DELAY_MS, android_post_pool_transient_reserve_bytes,
    compute_android_tier1_targets_post_reserve, derive_post_preload_page_cache_actions,
    is_significant_slot_shortfall, parse_proc_meminfo_reclaimable_file_cache_bytes,
    parse_proc_status_vm_swap_bytes, resolve_auto_slot_pool_for_profile, shard_scoped_model_spec,
};

const fn classify_initial_stream_mode(mode: flm_stream::StreamMode) -> InitialStreamResidencyMode {
    match mode {
        flm_stream::StreamMode::Resident => InitialStreamResidencyMode::Resident,
        flm_stream::StreamMode::Verify
        | flm_stream::StreamMode::Replace
        | flm_stream::StreamMode::SoftMiss => InitialStreamResidencyMode::Streaming,
    }
}

const fn classify_slot_policy(policy: flm_stream::SlotSizingPolicy) -> SlotBudgetPolicy {
    match policy {
        flm_stream::SlotSizingPolicy::Explicit => SlotBudgetPolicy::Explicit,
        flm_stream::SlotSizingPolicy::DefaultAuto | flm_stream::SlotSizingPolicy::DynamicAuto => {
            SlotBudgetPolicy::Auto
        }
    }
}

pub use crate::prerouter_cascade::build_residual_gate_cascade_for_model;

/// Initialized streaming state for an [`crate::Engine`].
#[derive(Debug)]
pub(crate) struct StreamInitState {
    pub stream_options: StreamOptions,
    pub slot_pool: Option<Arc<dyn SlotPool>>,
    pub io_pool: Option<Arc<IoPool>>,
    pub residency_template: Option<ResidencyManager>,
    pub is_fully_resident: bool,
}

/// Returns the per-layer MoE expert count (`0` for dense or inactive MLP layers).
#[must_use]
pub fn model_layer_expert_counts(model: &Model) -> Vec<usize> {
    model
        .layers
        .iter()
        .map(|l| {
            if !l.is_active() {
                return 0;
            }
            match &l.mlp {
                MlpModule::Moe(moe) if !moe.experts.is_empty() => {
                    let mut max_id_span = 0usize;
                    for e in &moe.experts {
                        max_id_span = max_id_span.max(e.expert_id.saturating_add(1));
                    }
                    moe.experts.len().max(max_id_span)
                }
                MlpModule::Moe(_) | MlpModule::Dense(_) => 0,
            }
        })
        .collect()
}

pub(crate) fn compute_expert_counts(model: &Model) -> (usize, usize, usize) {
    let mut total_experts = 0usize;
    let mut active_experts_per_token = 0usize;
    let mut max_experts_per_layer = 0usize;

    for layer in &model.layers {
        if !layer.is_active() {
            continue;
        }
        if let MlpModule::Moe(moe) = &layer.mlp {
            let count = moe.experts.len();
            total_experts = total_experts.saturating_add(count);
            active_experts_per_token =
                active_experts_per_token.saturating_add(moe.top_k.min(count));
            max_experts_per_layer = max_experts_per_layer.max(count);
        }
    }

    (
        total_experts,
        active_experts_per_token,
        max_experts_per_layer,
    )
}

struct PreloadParams {
    total_experts: usize,
    max_experts_per_layer: usize,
    slot_bytes: usize,
    non_expert_reserve_bytes: u64,
    warm_on_start: bool,
    prefill_whole_layer: bool,
    worker_threads: usize,
}

/// What preload actually achieved, as opposed to what the pool had capacity for.
///
/// `preloaded_experts` is the count of experts that were genuinely written into a slot and marked
/// resident. It is **not** `min(num_slots, total_experts)`: per-layer partitions are capped by the
/// bindable window size, so a pool with enough total slots can still be unable to hold every
/// expert of every layer. Deciding full residency from capacity instead of from this count is what
/// previously disabled the `IoPool` while experts were still missing, turning a cache miss into a
/// silent zero result.
struct PreloadOutcome {
    residency: ResidencyManager,
    preloaded_experts: usize,
}

impl PreloadOutcome {
    const fn is_fully_resident(&self, total_experts: usize) -> bool {
        total_experts > 0 && self.preloaded_experts >= total_experts
    }
}

fn preload_slot_pool_and_warm_page_cache(
    model: &Arc<Model>,
    pool: &Arc<dyn SlotPool>,
    params: &PreloadParams,
) -> PreloadOutcome {
    const PRELOAD_WAVE_SLOTS: usize = 128;

    let target_preload = pool.num_slots().min(params.total_experts);
    let t0 = flm_common::Clock::now();
    let layer_expert_counts = model_layer_expert_counts(model);
    let mut residency = init_residency_with_partitions(model, pool.as_ref(), &layer_expert_counts);

    if !params.prefill_whole_layer {
        residency.reset_metrics();
        tracing::info!(
            total_experts = params.total_experts,
            pool_slots = pool.num_slots(),
            window_slots = pool.max_window_slots(),
            elapsed = ?t0.elapsed(),
            "Skipping eager expert preload (--prefill-ondemand); experts will load on demand"
        );
        return PreloadOutcome {
            residency,
            preloaded_experts: 0,
        };
    }

    let tasks = build_preload_slot_tasks(
        model,
        pool.as_ref(),
        &residency,
        &layer_expert_counts,
        target_preload,
    );
    let preload_succeeded: Arc<Vec<std::sync::atomic::AtomicBool>> = Arc::new(
        std::iter::repeat_with(|| std::sync::atomic::AtomicBool::new(false))
            .take(tasks.len())
            .collect(),
    );

    let preload_one =
        |m: &Model, p: &dyn SlotPool, layer_idx: usize, exp_idx: usize, slot: SlotId| -> bool {
            if let Some(layer) = m.layers.get(layer_idx)
                && let MlpModule::Moe(moe) = &layer.mlp
                && let Some(expert) = moe.experts.get(exp_idx)
            {
                match expert.write_into_slot(p, slot) {
                    Ok(_) => {
                        if let Some(store) = &m.expert_store {
                            store.advise_expert(
                                LayerIdx::new(layer_idx),
                                ExpertId::new(expert.expert_id),
                                flm_safetensors::Advice::DontNeed,
                            );
                        }
                        return true;
                    }
                    Err(e) => {
                        tracing::error!(
                            layer = layer_idx,
                            expert = expert.expert_id,
                            "Failed to preload slot bundle: {e}"
                        );
                    }
                }
            }
            false
        };

    let indexed_tasks: Vec<(usize, usize, usize, usize, SlotId)> = tasks
        .iter()
        .enumerate()
        .map(|(task_idx, &(l, e_idx, e_id, slot))| (task_idx, l, e_idx, e_id, slot))
        .collect();

    for wave in indexed_tasks.chunks(PRELOAD_WAVE_SLOTS) {
        if let Some(store) = &model.expert_store {
            let mut wave_pairs = [(LayerIdx::new(0), ExpertId::new(0)); PRELOAD_WAVE_SLOTS];
            let mut pair_count = 0usize;
            for &(_, layer_idx, _, expert_id, _) in wave {
                if let Some(dst) = wave_pairs.get_mut(pair_count) {
                    *dst = (LayerIdx::new(layer_idx), ExpertId::new(expert_id));
                    pair_count += 1;
                }
            }
            if let Some(active) = wave_pairs.get(..pair_count) {
                let spans =
                    store.advise_experts_coalesced(active, flm_safetensors::Advice::WillNeed);
                tracing::trace!(
                    experts = pair_count,
                    spans,
                    "Coalesced preload wave WillNeed"
                );
            }
        }
        match flm_common::Parallelism::host() {
            flm_common::Parallelism::Sequential => {
                for &(task_idx, layer_idx, exp_idx, _, slot) in wave {
                    if preload_one(model, pool.as_ref(), layer_idx, exp_idx, slot)
                        && let Some(flag) = preload_succeeded.get(task_idx)
                    {
                        flag.store(true, std::sync::atomic::Ordering::Release);
                    }
                }
            }
            flm_common::Parallelism::ScopedThreads { threads } => {
                let worker_threads = threads.get().min(params.worker_threads.max(1));
                let chunk_size = wave.len().div_ceil(worker_threads).max(1);
                let model_arc = Arc::clone(model);
                let pool_arc = Arc::clone(pool);
                let flags_arc = Arc::clone(&preload_succeeded);
                flm_common::parallelism::parallel_for_chunks(
                    wave,
                    chunk_size,
                    move |_idx, chunk| {
                        for &(task_idx, layer_idx, exp_idx, _, slot) in chunk {
                            if preload_one(&model_arc, pool_arc.as_ref(), layer_idx, exp_idx, slot)
                                && let Some(flag) = flags_arc.get(task_idx)
                            {
                                flag.store(true, std::sync::atomic::Ordering::Release);
                            }
                        }
                    },
                );
            }
        }
    }

    let mut current_slot = 0usize;
    for (flag, &(layer_idx, _, expert_id, slot)) in preload_succeeded.iter().zip(&tasks) {
        if flag.load(std::sync::atomic::Ordering::Acquire) {
            residency.mark_resident(LayerIdx::new(layer_idx), ExpertId::new(expert_id), slot);
            current_slot += 1;
        }
    }

    let is_fully_resident = params.total_experts > 0 && current_slot >= params.total_experts;
    let unplaced_experts = params.total_experts.saturating_sub(current_slot);
    apply_post_preload_page_cache_advice(model, &residency, params, current_slot, unplaced_experts);

    residency.reset_metrics();
    tracing::info!(
        preloaded_experts = current_slot,
        total_experts = params.total_experts,
        unplaced_experts,
        pool_slots = pool.num_slots(),
        window_slots = pool.max_window_slots(),
        is_fully_resident,
        elapsed = ?t0.elapsed(),
        "Preloaded experts into GPU slot pool"
    );
    PreloadOutcome {
        residency,
        preloaded_experts: current_slot,
    }
}

fn has_gpu_or_tied_word_embeddings(model: &Model) -> bool {
    model.config.tie_word_embeddings
        || model
            .cached_graph_weights
            .get()
            .is_some_and(|gw| gw.word_embeddings().is_some())
}

fn apply_post_preload_page_cache_advice(
    model: &Model,
    residency: &ResidencyManager,
    params: &PreloadParams,
    preloaded_experts: usize,
    unplaced_experts: usize,
) {
    let post_preload_avail_bytes = match flm_stream::read_mem_available_bytes() {
        Ok(avail) => Some(avail),
        Err(err) => {
            tracing::trace!(error = %err, "mem_available probe unavailable after preload");
            None
        }
    };
    let safety_watermark_bytes = match flm_stream::read_safety_watermark_bytes() {
        Ok(bytes) => bytes,
        Err(err) => {
            tracing::trace!(error = %err, "safety_watermark probe unavailable after preload");
            MIN_MEM_AVAILABLE_FOR_EMBED_WILLNEED_BYTES
        }
    };
    let gpu_or_tied_word_embeddings = has_gpu_or_tied_word_embeddings(model);
    let actions = derive_post_preload_page_cache_actions(PostPreloadPageCacheInputs {
        preloaded_experts,
        total_experts: params.total_experts,
        slot_bytes: params.slot_bytes,
        post_preload_avail_bytes,
        safety_watermark_bytes,
        warm_on_start: params.warm_on_start,
        os_memory_killer_platform: flm_common::memory_budget::OS_MEMORY_KILLER_PLATFORM,
        gpu_or_tied_word_embeddings,
    });
    if actions.evict_duplicate_rss_file {
        let evict_embed =
            gpu_or_tied_word_embeddings || flm_common::memory_budget::OS_MEMORY_KILLER_PLATFORM;
        let evicted_spans = post_preload::evict_post_preload_rss_file_by_scope(
            model,
            residency,
            actions.evict_scope,
            evict_embed,
        );
        tracing::trace!(
            evicted_spans,
            scope = ?actions.evict_scope,
            "Applied post-preload RssFile eviction scope"
        );
    }
    if actions.warm_host_word_embeddings {
        model.word_embeddings.advise_willneed();
    }
    if actions.warm_disjoint_page_cache
        && let Some(store) = &model.expert_store
        && store.safetensors().source().as_slice().is_some()
    {
        warm_disjoint_page_cache(model, store, residency, params, unplaced_experts);
    }
}

const OS_PAGE_BYTES: usize = 4096;
const WARM_EXPERTS_PER_LAYER_WAVE: usize = 4;
const WARM_WATERMARK_CHECK_BATCH: usize = 32;
const MIB_DIVISOR: u64 = 1024 * 1024;

fn touch_expert_bundle_pages(bundle: &flm_stream::ExpertBundleRef<'_>) {
    let mut acc = 0u8;
    for slice in bundle.as_slices() {
        for &byte in slice.iter().step_by(OS_PAGE_BYTES) {
            acc ^= byte;
        }
        if let Some(&last) = slice.last() {
            acc ^= last;
        }
    }
    std::hint::black_box(acc);
}

const PAGE_CACHE_WARM_HEADROOM_DIVISOR: u64 = 1;
const PAGE_CACHE_MIN_FREE_DIVISOR: u64 = 16;

fn warm_disjoint_page_cache(
    model: &Model,
    store: &Arc<flm_stream::ExpertStore>,
    residency: &ResidencyManager,
    params: &PreloadParams,
    remaining_experts: usize,
) {
    let (Ok(avail_after), Ok(total_ram_bytes), Ok(watermark_bytes)) = (
        flm_stream::read_mem_available_bytes(),
        flm_stream::read_mem_total_bytes(),
        flm_stream::read_safety_watermark_bytes(),
    ) else {
        return;
    };

    let free_floor_bytes = total_ram_bytes.div_euclid(PAGE_CACHE_MIN_FREE_DIVISOR);
    let effective_watermark_bytes = if flm_stream::simulated_mem_available().is_some() {
        watermark_bytes
    } else {
        watermark_bytes.min(free_floor_bytes)
    };
    let post_gpu_avail_after = avail_after.saturating_sub(params.non_expert_reserve_bytes);
    let page_cache_budget_bytes = post_gpu_avail_after
        .saturating_sub(effective_watermark_bytes)
        .div_euclid(PAGE_CACHE_WARM_HEADROOM_DIVISOR);
    let effective_slot_bytes = (params.slot_bytes.max(1)) as u64;
    let candidate_warm = page_cache_budget_bytes
        .div_euclid(effective_slot_bytes)
        .min(remaining_experts as u64);
    let max_warm_experts = usize::try_from(candidate_warm).unwrap_or(remaining_experts);

    if max_warm_experts == 0 {
        return;
    }

    let mut warm_candidates: Vec<(LayerIdx, ExpertId)> = Vec::with_capacity(max_warm_experts);
    let mut wave_start = 0usize;
    while wave_start < params.max_experts_per_layer && warm_candidates.len() < max_warm_experts {
        let wave_end = (wave_start + WARM_EXPERTS_PER_LAYER_WAVE).min(params.max_experts_per_layer);
        for (layer_idx, layer) in model.layers.iter().enumerate() {
            if warm_candidates.len() >= max_warm_experts {
                break;
            }
            if let MlpModule::Moe(moe) = &layer.mlp {
                for exp_idx in wave_start..wave_end {
                    if warm_candidates.len() >= max_warm_experts {
                        break;
                    }
                    if let Some(expert) = moe.experts.get(exp_idx) {
                        let l_idx = LayerIdx::new(layer_idx);
                        let e_id = ExpertId::new(expert.expert_id);
                        if residency.get_resident_slot(l_idx, e_id).is_none() {
                            warm_candidates.push((l_idx, e_id));
                        }
                    }
                }
            }
        }
        wave_start = wave_end;
    }

    let batch_guard_bytes = effective_slot_bytes.saturating_mul(WARM_WATERMARK_CHECK_BATCH as u64);
    let mut warmed_count = 0usize;
    let worker_threads = params.worker_threads.max(1);

    let required_avail_bytes = effective_watermark_bytes
        .saturating_add(params.non_expert_reserve_bytes)
        .saturating_add(batch_guard_bytes);
    let required_free_bytes = free_floor_bytes.saturating_add(batch_guard_bytes);

    for batch in warm_candidates.chunks(WARM_WATERMARK_CHECK_BATCH) {
        let avail_bytes = match flm_stream::read_mem_available_bytes() {
            Ok(bytes) => bytes,
            Err(err) => {
                tracing::warn!(error = %err, warmed_count, "Stopping Tier-2 OS page-cache warming: failed to probe available host memory");
                break;
            }
        };
        if avail_bytes <= required_avail_bytes {
            tracing::info!(
                avail_mib = avail_bytes.div_euclid(MIB_DIVISOR),
                required_avail_mib = required_avail_bytes.div_euclid(MIB_DIVISOR),
                non_expert_reserve_mib = params.non_expert_reserve_bytes.div_euclid(MIB_DIVISOR),
                warmed_count,
                "Stopping Tier-2 OS page-cache warming: available memory reached safety watermark plus pending GPU reserve"
            );
            break;
        }

        let free_bytes = match flm_stream::read_mem_free_bytes() {
            Ok(bytes) => bytes,
            Err(err) => {
                tracing::warn!(error = %err, warmed_count, "Stopping Tier-2 OS page-cache warming: failed to probe free host memory");
                break;
            }
        };
        if free_bytes <= required_free_bytes {
            tracing::info!(
                free_mib = free_bytes.div_euclid(MIB_DIVISOR),
                required_free_mib = required_free_bytes.div_euclid(MIB_DIVISOR),
                warmed_count,
                "Stopping Tier-2 OS page-cache warming: free memory reached pageout/kswapd floor"
            );
            break;
        }

        let warm_one = |st: &flm_stream::ExpertStore, l_idx: LayerIdx, e_id: ExpertId| match st
            .bundle(l_idx, e_id)
        {
            Ok(bundle) => {
                st.advise_expert(l_idx, e_id, flm_safetensors::Advice::WillNeed);
                touch_expert_bundle_pages(&bundle);
            }
            Err(err) => {
                tracing::warn!(layer = ?l_idx, expert = ?e_id, error = %err, "Failed to load expert bundle during Tier-2 OS page-cache warming");
            }
        };

        match flm_common::Parallelism::host() {
            flm_common::Parallelism::Sequential => {
                for &(l_idx, e_id) in batch {
                    warm_one(store, l_idx, e_id);
                }
            }
            flm_common::Parallelism::ScopedThreads { threads } => {
                let effective_threads = threads.get().min(worker_threads);
                let subchunk_size = batch.len().div_ceil(effective_threads).max(1);
                let store_arc = Arc::clone(store);
                flm_common::parallelism::parallel_for_chunks(
                    batch,
                    subchunk_size,
                    move |_idx, subchunk| {
                        for &(l_idx, e_id) in subchunk {
                            warm_one(&store_arc, l_idx, e_id);
                        }
                    },
                );
            }
        }
        warmed_count = warmed_count.saturating_add(batch.len());
    }

    let warmed_mib = (warmed_count as u64)
        .saturating_mul(effective_slot_bytes)
        .div_euclid(MIB_DIVISOR);
    tracing::info!(
        warmed_page_cache_experts = warmed_count,
        warmed_page_cache_mib = warmed_mib,
        page_cache_budget_mib = page_cache_budget_bytes.div_euclid(MIB_DIVISOR),
        watermark_mib = effective_watermark_bytes.div_euclid(MIB_DIVISOR),
        free_floor_mib = free_floor_bytes.div_euclid(MIB_DIVISOR),
        "Warmed disjoint Tier-2 OS page cache (RssFile) with PTE fault-in within safety watermarks"
    );
}

/// Load optional [`flm_config::MemoryConfig`] from directory config files if present.
#[must_use]
pub fn load_memory_config_from_dir(dir: &Path) -> flm_config::MemoryConfig {
    #[derive(serde::Deserialize, Default)]
    struct MemoryEnvelope {
        #[serde(default)]
        memory: flm_config::MemoryConfig,
    }

    for filename in &["flm.toml", "config.toml", "agent.toml"] {
        let path = dir.join(filename);
        let Ok(content) = std::fs::read_to_string(&path) else {
            continue;
        };
        match toml::from_str::<MemoryEnvelope>(&content) {
            Ok(env) if !env.memory.is_empty() => return env.memory,
            Ok(_) => {}
            Err(err) => {
                tracing::warn!(
                    path = %path.display(),
                    error = %err,
                    "Failed parsing MemoryEnvelope from TOML config"
                );
            }
        }
        match toml::from_str::<flm_config::FlmConfig>(&content) {
            Ok(cfg) if !cfg.memory.is_empty() => return cfg.memory,
            Ok(_) => {}
            Err(err) => {
                tracing::warn!(
                    path = %path.display(),
                    error = %err,
                    "Failed parsing FlmConfig from TOML config"
                );
            }
        }
    }

    for filename in &["config.json", "model_config.json"] {
        let path = dir.join(filename);
        let Ok(content) = std::fs::read_to_string(&path) else {
            continue;
        };
        match serde_json::from_str::<MemoryEnvelope>(&content) {
            Ok(env) if !env.memory.is_empty() => return env.memory,
            Ok(_) => {}
            Err(err) => {
                tracing::warn!(
                    path = %path.display(),
                    error = %err,
                    "Failed parsing MemoryEnvelope from JSON config"
                );
            }
        }
    }

    flm_config::ConfigLoader::new().load().map_or_else(
        |err| {
            tracing::warn!(
                error = %err,
                "ConfigLoader::load failed; defaulting to MemoryConfig::default()"
            );
            flm_config::MemoryConfig::default()
        },
        |r| r.config.memory,
    )
}

pub(crate) fn build_device_profile_for_model(
    model: &Model,
    pressure: flm_common::policy::MemoryPressure,
) -> flm_common::policy::DeviceProfile {
    const LIVE_UMA_HEADROOM_BYTES: u64 = 512 * 1024 * 1024;
    let caps = model.context.caps();
    let host_mem = flm_common::sys_mem::probe_host_memory();
    let total_ram_bytes = host_mem
        .map(|m| m.total_bytes)
        .or_else(|| match flm_stream::read_mem_total_bytes() {
            Ok(bytes) => Some(bytes),
            Err(err) => {
                tracing::debug!(error = %err, "read_mem_total_bytes failed in build_device_profile_for_model");
                None
            }
        })
        .unwrap_or_else(|| {
            tracing::warn!(
                "probe_host_memory and read_mem_total_bytes failed; defaulting to BASELINE_FALLBACK_TOTAL_RAM_BYTES"
            );
            flm_common::sys_mem::BASELINE_FALLBACK_TOTAL_RAM_BYTES
        });
    let raw_available_bytes = host_mem
        .map(|m| m.available_bytes)
        .or_else(|| match flm_stream::read_mem_available_bytes() {
            Ok(bytes) => Some(bytes),
            Err(err) => {
                tracing::debug!(error = %err, "read_mem_available_bytes failed in build_device_profile_for_model");
                None
            }
        })
        .unwrap_or_else(|| {
            tracing::warn!(
                "probe_host_memory and read_mem_available_bytes failed; defaulting to total_ram_bytes / 2"
            );
            total_ram_bytes >> 1
        });
    let max_storage_buffer_range = caps
        .max_storage_buffer_range
        .max(flm_common::policy::GIB_BYTES);
    let architecture = if matches!(
        caps.upload_strategy,
        gpu_compute::UploadStrategy::DirectUnified
    ) || matches!(caps.kind_hint, gpu_compute::DeviceKindHint::IntegratedGpu)
    {
        flm_common::policy::MemoryArchitecture::Unified
    } else {
        flm_common::policy::MemoryArchitecture::Discrete
    };
    let model_allocated_bytes = model
        .context
        .memory_usage()
        .map_or(0, |u| u.allocated_bytes);
    let host_uma_ceiling = total_ram_bytes.saturating_sub(
        flm_common::memory_budget::default_host_reserve_bytes(total_ram_bytes),
    );
    let live_usable = raw_available_bytes
        .saturating_add(model_allocated_bytes)
        .saturating_sub(LIVE_UMA_HEADROOM_BYTES);
    let available_budget_bytes = match architecture {
        flm_common::policy::MemoryArchitecture::Unified => {
            if flm_common::simulated_mem_available().is_some() || !cfg!(target_os = "macos") {
                live_usable.min(total_ram_bytes)
            } else {
                live_usable.max(host_uma_ceiling).min(total_ram_bytes)
            }
        }
        flm_common::policy::MemoryArchitecture::Discrete => raw_available_bytes,
    };
    let gpu_total_budget_bytes = model.context.memory_usage().and_then(|u| {
        u.available_bytes
            .filter(|&b| b > 0)
            .map(|a| a.saturating_add(u.allocated_bytes))
    });
    let device_local_budget_bytes = match architecture {
        flm_common::policy::MemoryArchitecture::Unified => available_budget_bytes,
        flm_common::policy::MemoryArchitecture::Discrete => gpu_total_budget_bytes
            .unwrap_or_else(|| available_budget_bytes.max(max_storage_buffer_range)),
    };
    let cores = flm_common::Parallelism::host().worker_count().max(1);
    flm_common::policy::DeviceProfile {
        memory: flm_common::policy::MemoryProfile {
            total_ram_bytes,
            available_budget_bytes,
            device_local_budget_bytes,
            pressure,
            architecture,
            reclaimable_breakdown: None,
        },
        storage: flm_common::probe_storage_profile(
            model.model_dir().unwrap_or_else(|| Path::new(".")),
        ),
        compute: flm_common::policy::ComputeProfile {
            subgroup_size: caps.subgroup.subgroup_size.max(32),
            has_subgroup_arithmetic: caps.subgroup.supports_arithmetic,
            has_f16_storage: caps.supports_f16,
            has_coop_matrix: caps.supports_cooperative_matrix,
            cores,
        },
        limits: flm_common::policy::DeviceLimits {
            max_storage_buffer_range,
            max_compute_workgroup_invocations: caps.max_workgroup_invocations.max(256),
            ..flm_common::policy::DeviceLimits::default()
        },
        thermal: flm_common::policy::ThermalProfile::default(),
    }
}

/// Derives an execution policy for the given model, memory pressure level, and memory configuration.
///
/// # Errors
/// Returns [`flm_common::policy::ConfigError`] if policy planning fails for the given model and configuration.
pub fn derive_policy_for_model(
    model: &Model,
    pressure: flm_common::policy::MemoryPressure,
    config: &flm_common::policy::MemoryConfig,
) -> Result<flm_common::policy::ExecutionPolicy, flm_common::policy::ConfigError> {
    let mut profile = build_device_profile_for_model(model, pressure);
    let shape = flm_common::policy::SessionShape::from_memory_config(config);
    let shard_spec = shard_scoped_model_spec(model);
    let is_cpu_device = matches!(
        model.context.caps().kind_hint,
        gpu_compute::DeviceKindHint::Cpu
    );
    if !is_cpu_device
        && !cfg!(target_arch = "wasm32")
        && matches!(
            profile.memory.architecture,
            flm_common::policy::MemoryArchitecture::Unified
        )
    {
        let adjusted_caps = flm_common::HostCapabilities::from_device_profile(&profile)
            .with_mmap_swap_headroom(&shard_spec, &shape);
        profile.memory.available_budget_bytes = profile
            .memory
            .available_budget_bytes
            .max(adjusted_caps.device_memory_bytes);
        profile.memory.device_local_budget_bytes = profile
            .memory
            .device_local_budget_bytes
            .max(adjusted_caps.device_memory_bytes);
    }
    flm_common::policy::plan_with_config(&profile, &shard_spec, &shape, config)
}

/// Derive the [`StreamOptions`] an [`flm_common::policy::ExecutionPolicy`] implies for `model`,
/// capping the slot request at the model's routed expert count.
pub(crate) fn stream_options_from_policy(
    model: &Model,
    policy: &flm_common::policy::ExecutionPolicy,
) -> StreamOptions {
    let mut opts = StreamOptions::from_execution_policy(policy);
    let (total_experts, _, _) = compute_expert_counts(model);
    if total_experts > 0 {
        let has_backing_store_or_sim =
            model.expert_store.is_some() || flm_stream::simulated_mem_available().is_some();
        if !has_backing_store_or_sim || opts.slots > total_experts {
            opts.slots = total_experts;
        }
        if opts.slots < total_experts {
            let resolution = resolve_post_preload_prefetch_depth(
                opts.prefetch_depth,
                classify_initial_stream_mode(opts.mode),
                classify_slot_policy(opts.slot_sizing),
                opts.slots,
                total_experts,
                false,
                PrerouterPresence::from_bool(model.has_prerouter()),
            );
            opts.prefetch_depth = resolution.effective_depth;
        }
    }
    opts
}

#[cfg(not(target_arch = "wasm32"))]
fn open_streaming_direct_io_reader(
    dir: &Path,
    quant: flm_stream::store::QuantScheme,
    store_uses_pread: bool,
) -> Option<Arc<flm_stream::DirectIoReader>> {
    match flm_stream::DirectIoReader::open_dir_with_quant(dir, quant) {
        Ok(reader) if !reader.mode().is_direct() && store_uses_pread => {
            tracing::info!(
                dir = %dir.display(),
                shards = reader.shard_count(),
                mode = ?reader.mode(),
                "DirectIoReader fell back to buffered pread; delegating streaming IoPool to positional-read ExpertStore (preserves Apple F_NOCACHE split & BulkLoadPageCacheBypass)"
            );
            None
        }
        Ok(reader) => {
            tracing::info!(
                dir = %dir.display(),
                shards = reader.shard_count(),
                mode = ?reader.mode(),
                "Opened DirectIoReader for streaming expert checkpoint"
            );
            Some(Arc::new(reader))
        }
        Err(err) => {
            tracing::warn!(
                dir = %dir.display(),
                error = %err,
                "DirectIoReader open failed; falling back to mmap ExpertStore IoPool"
            );
            None
        }
    }
}

fn build_streaming_io_pool(
    model: &Arc<Model>,
    slot_pool: Option<&Arc<dyn SlotPool>>,
    io_threads: usize,
    is_fully_resident: bool,
) -> Option<Arc<IoPool>> {
    let (pool, store) = slot_pool.zip(model.expert_store.as_ref())?;
    let worker_threads = flm_stream::io::io_worker_count(store, io_threads);
    #[cfg(not(target_arch = "wasm32"))]
    let direct_reader = if is_fully_resident || post_preload::should_prefer_mmap_expert_store(store)
    {
        None
    } else {
        let store_uses_pread = store.safetensors().source().as_slice().is_none();
        model
            .model_dir()
            .and_then(|dir| open_streaming_direct_io_reader(dir, store.quant(), store_uses_pread))
    };
    #[cfg(target_arch = "wasm32")]
    let direct_reader: Option<Arc<flm_stream::DirectIoReader>> = {
        if is_fully_resident {
            tracing::trace!("streaming IoPool initialized in fully-resident mode on wasm32");
        }
        None
    };

    let q_cap = if is_fully_resident {
        flm_stream::io::DEFAULT_QUEUE_CAPACITY
    } else {
        flm_stream::io::STREAM_IO_QUEUE_CAPACITY
    };
    let io = if let Some(direct) = direct_reader {
        Arc::new(IoPool::with_direct_io_and_queue_size(
            direct,
            Arc::clone(pool),
            worker_threads,
            q_cap,
        ))
    } else {
        Arc::new(IoPool::new_with_queue_and_pread_cache(
            Arc::clone(store),
            Arc::clone(pool),
            worker_threads,
            q_cap,
            is_fully_resident.then_some(0),
        ))
    };
    #[cfg(all(not(target_arch = "wasm32"), feature = "vulkan"))]
    maybe_attach_upload_timeline_gate(model, &io);
    Some(io)
}

/// Automatically construct a [`crate::oracle::PrerouterOracle`] when `model` has loaded checkpoint
/// prerouter weights (`PrerouterHead::load_layer_from_safetensors`, `L83.F.3`).
#[must_use]
pub fn build_default_oracle_for_model(model: &Model) -> Option<crate::oracle::PrerouterOracle> {
    let mut layer_weights = Vec::new();
    for (owner_idx, layer) in model.layers.iter().enumerate() {
        if let Some(head) = layer.prerouter.as_ref() {
            let consumer_layer = owner_idx.saturating_add(1);
            let weights = Arc::new(flm_ops::graph::PrerouterWeights {
                feat_dim: head.feat_dim,
                hidden_dim: head.hidden_dim,
                num_experts: head.num_experts,
                w_init: head.linear_init.weight.clone(),
                w_fc1: head.fc1.weight.clone(),
                w_fc2: head.fc2.weight.clone(),
            });
            layer_weights.push((consumer_layer, weights));
        }
    }
    if layer_weights.is_empty() {
        return None;
    }

    let is_cpu = model
        .context
        .as_ref()
        .as_any()
        .downcast_ref::<flm_ops::CpuDevice>()
        .is_some();
    let ctx = Some(Arc::clone(&model.context));
    let candidate_tiers: &[graph_device::OracleTier] = if is_cpu {
        &[graph_device::OracleTier::Tier4CpuScalarReference]
    } else {
        &[
            graph_device::OracleTier::Tier2AsyncVulkanQueue,
            graph_device::OracleTier::Tier3InlineVulkan,
            graph_device::OracleTier::Tier4CpuScalarReference,
        ]
    };

    let mut constructed = None;
    for &tier in candidate_tiers {
        match crate::oracle::PrerouterOracle::from_tier_with_layer_weights(
            tier,
            ctx.as_ref(),
            layer_weights.clone(),
        ) {
            Ok(o) => {
                constructed = Some(o);
                break;
            }
            Err(err) => {
                tracing::debug!(?tier, error = %err, "prerouter oracle tier unavailable; trying next tier");
            }
        }
    }
    let mut oracle = constructed?;
    oracle.set_routing_config(crate::oracle::PrerouterRoutingConfig::from_config(
        &model.config,
    ));
    Some(oracle.as_default_fallback())
}

/// Size and preload the expert slot pool, I/O pool and residency template for `model` under the
/// single authoritative `planned_policy` derived by the caller (`L164.D.2`).
pub(crate) fn init_streaming_resources(
    model: &Arc<Model>,
    mut stream_options: StreamOptions,
    planned_policy: &flm_common::policy::ExecutionPolicy,
) -> StreamInitState {
    if model
        .context
        .as_ref()
        .as_any()
        .downcast_ref::<flm_ops::CpuDevice>()
        .is_some()
    {
        return StreamInitState {
            stream_options,
            slot_pool: None,
            io_pool: None,
            residency_template: None,
            is_fully_resident: true,
        };
    }
    let (total_experts, _active_experts_per_token, max_experts_per_layer) =
        compute_expert_counts(model);
    let slot_bytes = model.expert_bundle_bytes();
    if stream_options.io_threads <= flm_stream::DEFAULT_IO_THREADS {
        stream_options.io_threads = planned_policy.io_threads;
    }

    if total_experts > 0
        && stream_options.prefill_whole_layer
        && try_init_static_moe_residency(
            model,
            &mut stream_options,
            planned_policy,
            total_experts,
            slot_bytes,
        )
    {
        return StreamInitState {
            stream_options,
            slot_pool: None,
            io_pool: None,
            residency_template: None,
            is_fully_resident: true,
        };
    }

    let dense_gpu_weights_resident = preload_trunk_graph_weights(model, total_experts);
    if flm_common::memory_budget::OS_MEMORY_KILLER_PLATFORM {
        post_preload::evict_full_archive_duplicate_rss_file(model, true);
    }
    let slot_pool = (total_experts > 0)
        .then(|| {
            allocate_post_trunk_moe_slot_pool(
                model,
                &mut stream_options,
                planned_policy,
                total_experts,
                slot_bytes,
            )
        })
        .flatten();

    let preload_params = PreloadParams {
        total_experts,
        max_experts_per_layer,
        slot_bytes,
        non_expert_reserve_bytes: planned_policy.floor.non_expert_reserve_bytes(),
        warm_on_start: stream_options.warm_on_start,
        prefill_whole_layer: stream_options.prefill_whole_layer,
        worker_threads: stream_options.io_threads,
    };
    let preload_outcome = slot_pool
        .as_ref()
        .filter(|pool| total_experts > 0 && pool.num_slots() > 0)
        .map(|pool| preload_slot_pool_and_warm_page_cache(model, pool, &preload_params));

    let is_fully_resident = dense_gpu_weights_resident
        || preload_outcome
            .as_ref()
            .is_some_and(|outcome| outcome.is_fully_resident(total_experts));
    let moe_layers = model
        .plans
        .iter()
        .filter(|p| matches!(p.mlp, flm_common::MlpKind::Moe))
        .count();
    let residency_state = if is_fully_resident {
        PreloadResidencyState::FullyResident
    } else {
        PreloadResidencyState::PartialClassS
    };
    let initial_mode = stream_options.mode;
    let pool_slots = slot_pool.as_ref().map_or(0, |p| p.num_slots());
    let dispatch_plan = normalize_post_preload_stream_mode(
        &mut stream_options,
        PostPreloadModeInputs {
            topology: ClassSPoolTopology {
                pool_slots,
                total_experts,
                moe_layers,
                num_experts_per_tok: model.config.num_experts_per_tok,
            },
            plans: &model.plans,
            residency: residency_state,
            backing: StreamPoolBacking::from_presence(
                slot_pool.is_some(),
                model.expert_store.is_some(),
            ),
            platform: StreamTargetPlatform::current(),
        },
    );
    let prefetch_res = resolve_post_preload_prefetch_depth(
        stream_options.prefetch_depth,
        classify_initial_stream_mode(initial_mode),
        classify_slot_policy(stream_options.slot_sizing),
        pool_slots,
        total_experts,
        is_fully_resident,
        PrerouterPresence::from_bool(model.has_prerouter()),
    );
    stream_options.prefetch_depth = prefetch_res.effective_depth;
    tracing::debug!(
        mode = ?stream_options.mode,
        prefetch_depth = stream_options.prefetch_depth,
        ?prefetch_res,
        ?dispatch_plan,
        moe_layers,
        "Post-preload mode"
    );
    model
        .context
        .set_default_memory_priority(gpu_compute::device::MemoryPriority::High);
    let residency_template = preload_outcome.map(|outcome| outcome.residency);
    let io_pool = build_streaming_io_pool(
        model,
        slot_pool.as_ref(),
        stream_options.io_threads,
        is_fully_resident,
    );
    if !is_fully_resident
        && pool_slots > 0
        && flm_common::memory_budget::OS_MEMORY_KILLER_PLATFORM
        && let Some(store) = model.expert_store.as_ref()
    {
        let reprobed_ubc = flm_common::sys_mem::probe_pread_page_cache_budget_bytes();
        let live_avail = match flm_stream::read_mem_available_bytes() {
            Ok(bytes) => Some(bytes),
            Err(err) => {
                tracing::debug!(error = %err, "post-pool live available memory probe unavailable");
                None
            }
        };
        if let Some(budget) =
            flm_safetensors::post_pool_pread_cache_budget_bytes(reprobed_ubc, live_avail)
        {
            let source = store.safetensors().source();
            let file_len = source.len_u64();
            source.tighten_page_cache_budget(budget);
            tracing::info!(
                pool_slots,
                file_len,
                reprobed_ubc = ?reprobed_ubc,
                live_avail = ?live_avail,
                post_pool_cache_budget_bytes = budget,
                nocache_prefix_bytes = file_len.saturating_sub(budget),
                "Tightened positional-read page-cache window after GPU slot-pool allocation"
            );
        }
    }

    if residency_template.is_none() || flm_common::memory_budget::OS_MEMORY_KILLER_PLATFORM {
        model.lm_head.advise_archive_dontneed();
        if total_experts == 0
            || has_gpu_or_tied_word_embeddings(model)
            || flm_common::memory_budget::OS_MEMORY_KILLER_PLATFORM
        {
            model.word_embeddings.advise_archive_dontneed();
        } else {
            match flm_stream::read_mem_available_bytes() {
                Ok(avail) if avail >= MIN_MEM_AVAILABLE_FOR_EMBED_WILLNEED_BYTES => {
                    model.word_embeddings.advise_willneed();
                }
                Ok(_) => model.word_embeddings.advise_archive_dontneed(),
                Err(err) => tracing::warn!(error = %err, "Failed to probe available host memory"),
            }
        }
    }

    StreamInitState {
        stream_options,
        slot_pool,
        io_pool,
        residency_template,
        is_fully_resident,
    }
}

#[cfg(all(not(target_arch = "wasm32"), feature = "vulkan"))]
const ENV_DISABLE_UPLOAD_TIMELINE_GATE: &str = "FLM_DISABLE_UPLOAD_TIMELINE_GATE";
#[cfg(all(not(target_arch = "wasm32"), feature = "vulkan"))]
const ENV_FLAG_ENABLED: &str = "1";

/// Attach a Vulkan [`flm_stream::UploadTimelineGate`] to `io_pool` so `IoPool` workers signal
/// expert upload completion directly to the GPU (`vkSignalSemaphore`) without host `wait_tickets`
/// stalls on both host-mapped UMA/ReBAR and unmapped discrete VRAM slot pools (`L172.A.3`, `L180.D`),
/// unless disabled via `FLM_DISABLE_UPLOAD_TIMELINE_GATE=1`.
#[cfg(all(not(target_arch = "wasm32"), feature = "vulkan"))]
pub(crate) fn maybe_attach_upload_timeline_gate(model: &Model, io_pool: &Arc<IoPool>) {
    if std::env::var_os(ENV_DISABLE_UPLOAD_TIMELINE_GATE).is_some_and(|v| v == ENV_FLAG_ENABLED) {
        return;
    }
    if !io_pool.slot_pool().supports_upload_timeline_gate() {
        return;
    }
    if let Some(vk_ctx) = model
        .context
        .as_ref()
        .as_any()
        .downcast_ref::<gpu_compute::vulkan::Context>()
    {
        match vk_ctx.timeline_semaphore(flm_stream::UploadTimelineGate::INITIAL_VALUE) {
            Ok(sem) => {
                io_pool.attach_upload_gate(Arc::new(flm_stream::UploadTimelineGate::new(
                    Arc::new(sem),
                )));
            }
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "Failed to create Vulkan timeline semaphore for UploadTimelineGate; falling back to host wait_tickets"
                );
            }
        }
    }
}
