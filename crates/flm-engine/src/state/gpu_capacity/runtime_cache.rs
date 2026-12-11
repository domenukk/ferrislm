//! Per-model GPU runtime cache (`ModelGpuRuntimeCache`) pooling `GpuDecodeState` slots,
//! `GpuPrefillScratch`, `SharedPrerouterWeights`, and `SharedResidualGateCascadeWeights` (`L184.A`, `L184.B`).

use std::sync::{
    Arc, Mutex, PoisonError,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

use flm_model::model::Model;

use super::{IDLE_DECODE_STATE_STRONG_COUNT, MAX_CACHED_GPU_DECODE_STATES};
use crate::state::GpuDecodeState;

struct CachedSharedPrerouter {
    device: Arc<dyn gpu_compute::ComputeDevice>,
    kernels: Arc<flm_ops::KernelRegistry>,
    weights: Option<Arc<crate::prerouter_device::SharedPrerouterWeights>>,
}

struct CachedSharedCascade {
    device: Arc<dyn gpu_compute::ComputeDevice>,
    weights: Option<Arc<crate::prerouter_cascade::SharedResidualGateCascadeWeights>>,
}

/// Diagnostic snapshot of per-model GPU runtime cache state (`L184.A`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ModelGpuCacheStats {
    /// Number of pooled [`GpuDecodeState`] slots currently retained for the model (`<= 4`).
    pub cached_decode_states: usize,
    /// Cumulative [`SharedPrerouterWeights`](crate::prerouter_device::SharedPrerouterWeights) device uploads performed.
    pub prerouter_weight_uploads: usize,
    /// Cumulative [`SharedResidualGateCascadeWeights`](crate::prerouter_cascade::SharedResidualGateCascadeWeights) device uploads performed.
    pub cascade_weight_uploads: usize,
    /// Whether batched prefill and decode GPU pipelines have been prewarmed for this model.
    pub pipelines_prewarmed: bool,
    /// Whether an idle [`crate::prefill::GpuPrefillScratch`] is currently pooled in the model cache (`L195.B`).
    pub has_cached_prefill_scratch: bool,
    /// Bytes held by any cached MLA `expanded_kv` prefill scratch buffer for `model.context` (`L195.B`).
    pub cached_expanded_kv_bytes: usize,
}

/// Cached model-scoped streaming resources (`SlotPool`, preloaded `ResidencyManager` template,
/// and `IoPool`) seeded by `Engine::new` or head-local `LayerRange` initialization so multiple
/// local layer-range executors on the same `Model` reuse one GPU slot pool instead of duplicating
/// multi-GB allocations.
#[derive(Debug, Clone)]
pub(crate) struct CachedModelStreamingResources {
    pub(crate) slot_pool: Arc<dyn flm_stream::SlotPool>,
    pub(crate) residency_template: Option<flm_stream::ResidencyManager>,
    pub(crate) io_pool: Option<Arc<flm_stream::IoPool>>,
}

#[derive(Default)]
pub(super) struct ModelGpuRuntimeCache {
    pub(super) decode_states: Mutex<Vec<Arc<GpuDecodeState>>>,
    shared_prefill_scratch: Mutex<Option<crate::prefill::GpuPrefillScratch>>,
    shared_prerouter: Mutex<Option<CachedSharedPrerouter>>,
    shared_cascade: Mutex<Option<CachedSharedCascade>>,
    streaming_resources: Mutex<Option<CachedModelStreamingResources>>,
    prerouter_weight_uploads: AtomicUsize,
    cascade_weight_uploads: AtomicUsize,
    pub(super) pipelines_prewarmed: AtomicBool,
}

impl ModelGpuRuntimeCache {
    fn snapshot_stats(&self) -> ModelGpuCacheStats {
        let cached_decode_states = self
            .decode_states
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len();
        let (has_cached_prefill_scratch, cached_expanded_kv_bytes) = {
            let guard = self
                .shared_prefill_scratch
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            (
                guard.is_some(),
                guard.as_ref().map_or(
                    0,
                    crate::prefill::gpu_batched_mla::prefill_scratch_expanded_kv_bytes,
                ),
            )
        };
        ModelGpuCacheStats {
            cached_decode_states,
            prerouter_weight_uploads: self.prerouter_weight_uploads.load(Ordering::Relaxed),
            cascade_weight_uploads: self.cascade_weight_uploads.load(Ordering::Relaxed),
            pipelines_prewarmed: self.pipelines_prewarmed.load(Ordering::Relaxed),
            has_cached_prefill_scratch,
            cached_expanded_kv_bytes,
        }
    }
}

/// Returns a snapshot of `model`'s [`ModelGpuCacheStats`] (`L184.A`).
#[must_use]
pub fn model_gpu_cache_stats(model: &Model) -> ModelGpuCacheStats {
    match peek_model_gpu_cache(model) {
        Some(c) => c.snapshot_stats(),
        None => ModelGpuCacheStats::default(),
    }
}

pub(super) fn get_or_init_model_gpu_cache(model: &Model) -> Arc<ModelGpuRuntimeCache> {
    let mut guard = model
        .cached_gpu_decode_state
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if let Some(ref any_arc) = *guard
        && let Ok(existing) = Arc::clone(any_arc).downcast::<ModelGpuRuntimeCache>()
    {
        return existing;
    }
    let fresh = Arc::new(ModelGpuRuntimeCache::default());
    let cloned = Arc::clone(&fresh);
    let as_any: Arc<dyn std::any::Any + Send + Sync> = cloned;
    *guard = Some(as_any);
    fresh
}

fn peek_model_gpu_cache(model: &Model) -> Option<Arc<ModelGpuRuntimeCache>> {
    let any_arc = {
        let guard = model
            .cached_gpu_decode_state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        Arc::clone(guard.as_ref()?)
    };
    match any_arc.downcast::<ModelGpuRuntimeCache>() {
        Ok(cache) => Some(cache),
        Err(unexpected) => {
            tracing::debug!(
                type_id = ?(*unexpected).type_id(),
                "cached_gpu_decode_state slot held unexpected non-cache payload"
            );
            None
        }
    }
}

pub(super) fn cache_gpu_decode_state(cache: &ModelGpuRuntimeCache, gpu: &Arc<GpuDecodeState>) {
    let mut guard = cache
        .decode_states
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if guard.len() < MAX_CACHED_GPU_DECODE_STATES {
        guard.push(Arc::clone(gpu));
        return;
    }
    if let Some(slot) = guard
        .iter_mut()
        .find(|entry| Arc::strong_count(entry) == IDLE_DECODE_STATE_STRONG_COUNT)
    {
        *slot = Arc::clone(gpu);
    }
}

fn ensure_cached_shared_prerouter(
    cache: &ModelGpuRuntimeCache,
    model: &Model,
    kernels: &Arc<flm_ops::KernelRegistry>,
) -> Option<Arc<crate::prerouter_device::SharedPrerouterWeights>> {
    let mut guard = cache
        .shared_prerouter
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if let Some(ref existing) = *guard
        && Arc::ptr_eq(&existing.device, &model.context)
        && Arc::ptr_eq(&existing.kernels, kernels)
        && existing
            .weights
            .as_ref()
            .is_none_or(|w| w.matches_device_and_dtype(&model.context, kernels.dtype))
    {
        return existing.weights.as_ref().map(Arc::clone);
    }
    if crate::prerouter_device::DevicePrerouterStage::probe(model, model.context.as_ref()).is_err()
    {
        *guard = Some(CachedSharedPrerouter {
            device: Arc::clone(&model.context),
            kernels: Arc::clone(kernels),
            weights: None,
        });
        return None;
    }
    match crate::prerouter_device::SharedPrerouterWeights::new(
        &model.context,
        model,
        kernels.as_ref(),
    ) {
        Ok(shared) => {
            let immutable_bytes = shared.immutable_buffer_bytes();
            tracing::debug!(
                immutable_bytes,
                "Cached SharedPrerouterWeights in ModelGpuRuntimeCache"
            );
            cache
                .prerouter_weight_uploads
                .fetch_add(1, Ordering::Relaxed);
            let arc = Arc::new(shared);
            *guard = Some(CachedSharedPrerouter {
                device: Arc::clone(&model.context),
                kernels: Arc::clone(kernels),
                weights: Some(Arc::clone(&arc)),
            });
            drop(guard);
            Some(arc)
        }
        Err(err) => {
            drop(guard);
            tracing::debug!(
                error = %err,
                "SharedPrerouterWeights::new failed; continuing without device prerouter"
            );
            None
        }
    }
}

fn ensure_cached_shared_cascade(
    cache: &ModelGpuRuntimeCache,
    model: &Model,
) -> Option<Arc<crate::prerouter_cascade::SharedResidualGateCascadeWeights>> {
    let mut guard = cache
        .shared_cascade
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if let Some(ref existing) = *guard
        && Arc::ptr_eq(&existing.device, &model.context)
    {
        return existing.weights.as_ref().map(Arc::clone);
    }
    match crate::prerouter_cascade::SharedResidualGateCascadeWeights::from_model(
        &model.context,
        model,
    ) {
        Ok(Some(shared)) => {
            let immutable_bytes = shared.immutable_buffer_bytes();
            tracing::debug!(
                immutable_bytes,
                "Cached SharedResidualGateCascadeWeights in ModelGpuRuntimeCache"
            );
            cache.cascade_weight_uploads.fetch_add(1, Ordering::Relaxed);
            let arc = Arc::new(shared);
            *guard = Some(CachedSharedCascade {
                device: Arc::clone(&model.context),
                weights: Some(Arc::clone(&arc)),
            });
            drop(guard);
            Some(arc)
        }
        Ok(None) => {
            *guard = Some(CachedSharedCascade {
                device: Arc::clone(&model.context),
                weights: None,
            });
            drop(guard);
            None
        }
        Err(err) => {
            drop(guard);
            tracing::debug!(
                error = %err,
                "SharedResidualGateCascadeWeights::from_model skipped"
            );
            None
        }
    }
}

pub(super) fn seed_cached_shared_prerouter(
    model: &Model,
    kernels: &Arc<flm_ops::KernelRegistry>,
    shared: &Arc<crate::prerouter_device::SharedPrerouterWeights>,
) {
    if !shared.matches_device_and_dtype(&model.context, kernels.dtype) {
        return;
    }
    let cache = get_or_init_model_gpu_cache(model);
    let mut guard = cache
        .shared_prerouter
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if guard.is_none() {
        cache
            .prerouter_weight_uploads
            .fetch_add(1, Ordering::Relaxed);
        *guard = Some(CachedSharedPrerouter {
            device: Arc::clone(&model.context),
            kernels: Arc::clone(kernels),
            weights: Some(Arc::clone(shared)),
        });
    }
}

pub(crate) fn seed_cached_model_streaming_resources(
    model: &Model,
    resources: CachedModelStreamingResources,
) {
    let cache = get_or_init_model_gpu_cache(model);
    let mut guard = cache
        .streaming_resources
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if guard.is_none() {
        *guard = Some(resources);
    }
}

pub(crate) fn lookup_cached_model_streaming_resources(
    model: &Model,
) -> Option<CachedModelStreamingResources> {
    let cache = peek_model_gpu_cache(model)?;
    cache
        .streaming_resources
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

pub(super) fn seed_cached_shared_cascade(
    model: &Model,
    shared: &Arc<crate::prerouter_cascade::SharedResidualGateCascadeWeights>,
) {
    if !Arc::ptr_eq(&shared.device, &model.context) {
        return;
    }
    let cache = get_or_init_model_gpu_cache(model);
    let mut guard = cache
        .shared_cascade
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if guard.is_none() {
        cache.cascade_weight_uploads.fetch_add(1, Ordering::Relaxed);
        *guard = Some(CachedSharedCascade {
            device: Arc::clone(&model.context),
            weights: Some(Arc::clone(shared)),
        });
    }
}

impl GpuDecodeState {
    pub(crate) fn ensure_model_shared_prerouter_and_cascade(
        model: &Model,
        kernels: &Arc<flm_ops::KernelRegistry>,
    ) -> (
        Option<Arc<crate::prerouter_device::SharedPrerouterWeights>>,
        Option<Arc<crate::prerouter_cascade::SharedResidualGateCascadeWeights>>,
    ) {
        let cache = get_or_init_model_gpu_cache(model);
        let prerouter = ensure_cached_shared_prerouter(&cache, model, kernels);
        let cascade = ensure_cached_shared_cascade(&cache, model);
        (prerouter, cascade)
    }
}

pub(super) fn restore_to_model_cache(
    cache: &ModelGpuRuntimeCache,
    scratch: crate::prefill::GpuPrefillScratch,
) {
    let mut guard = cache
        .shared_prefill_scratch
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let replace = guard
        .as_ref()
        .is_none_or(|existing| existing.max_chunk_m <= scratch.max_chunk_m);
    if replace {
        *guard = Some(scratch);
    }
}

pub(crate) fn take_shared_or_session_prefill_scratch(
    model: &Model,
    gpu: &GpuDecodeState,
) -> Option<crate::prefill::GpuPrefillScratch> {
    if let Some(local) = gpu.take_prefill_scratch() {
        return Some(local);
    }
    let cache = peek_model_gpu_cache(model)?;
    cache
        .shared_prefill_scratch
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .take()
}

pub(crate) fn restore_shared_or_session_prefill_scratch(
    model: &Model,
    gpu: &GpuDecodeState,
    scratch: crate::prefill::GpuPrefillScratch,
) {
    if let Some(cache) = peek_model_gpu_cache(model) {
        restore_to_model_cache(&cache, scratch);
    } else {
        gpu.restore_prefill_scratch(scratch);
    }
}

/// Pure predicate checking whether `allocated_bytes` exceeds `device_vram_bytes` (`L195.B`).
#[must_use]
pub const fn is_vram_oversubscribed_for_budget(
    allocated_bytes: u64,
    device_vram_bytes: Option<u64>,
) -> bool {
    match device_vram_bytes {
        Some(vram_bytes) => vram_bytes > 0 && allocated_bytes > vram_bytes,
        None => false,
    }
}

/// Probes the `DEVICE_LOCAL` VRAM budget (`bytes`) of `device`, or `None` when unreported (`L195.B`).
#[must_use]
pub fn probe_device_vram_bytes(device: &dyn gpu_compute::ComputeDevice) -> Option<u64> {
    #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
    if let Some(vk_ctx) = device
        .as_any()
        .downcast_ref::<gpu_compute::vulkan::Context>()
    {
        if let Some(budget) = vk_ctx.memory_budget()
            && budget.total_device_memory > 0
        {
            return Some(budget.total_device_memory);
        }
        let local_heap_bytes = vk_ctx
            .device_info()
            .memory_heaps
            .iter()
            .filter(|h| h.is_device_local)
            .fold(0u64, |acc, h| acc.saturating_add(h.size));
        if local_heap_bytes > 0 {
            return Some(local_heap_bytes);
        }
    }
    let usage = device.memory_usage()?;
    if let Some(avail) = usage.available_bytes {
        return if avail == 0 && usage.allocated_bytes > 0 {
            Some(usage.allocated_bytes.saturating_sub(1).max(1))
        } else {
            Some(usage.allocated_bytes.saturating_add(avail))
        };
    }
    probe_linux_discrete_vram_total_bytes(device)
}

#[cfg(target_os = "linux")]
fn probe_linux_discrete_vram_total_bytes(device: &dyn gpu_compute::ComputeDevice) -> Option<u64> {
    const DRM_ROOT: &str = "/sys/class/drm";
    const CARD_PREFIX: &str = "card";
    const VRAM_TOTAL_FILE: &str = "mem_info_vram_total";
    if !matches!(
        device.caps().kind_hint,
        gpu_compute::DeviceKindHint::DiscreteGpu
    ) {
        return None;
    }
    let entries = match std::fs::read_dir(DRM_ROOT) {
        Ok(rd) => rd,
        Err(err) => {
            tracing::debug!(error = %err, "failed reading /sys/class/drm for discrete VRAM probe");
            return None;
        }
    };
    let mut best: Option<u64> = None;
    for entry_res in entries {
        let entry = match entry_res {
            Ok(e) => e,
            Err(err) => {
                tracing::debug!(error = %err, "failed iterating /sys/class/drm entry");
                continue;
            }
        };
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if !name_str.starts_with(CARD_PREFIX) || name_str.contains('-') {
            continue;
        }
        let vram_path = entry.path().join("device").join(VRAM_TOTAL_FILE);
        let raw = match std::fs::read_to_string(&vram_path) {
            Ok(s) => s,
            Err(err) => {
                tracing::trace!(path = %vram_path.display(), error = %err, "skipping DRM card without mem_info_vram_total");
                continue;
            }
        };
        match raw.trim().parse::<u64>() {
            Ok(bytes) if bytes > 0 => {
                best = Some(best.map_or(bytes, |prev| prev.max(bytes)));
            }
            Ok(_) => {}
            Err(err) => {
                tracing::debug!(path = %vram_path.display(), error = %err, "invalid mem_info_vram_total value");
            }
        }
    }
    best
}

#[cfg(not(target_os = "linux"))]
const fn probe_linux_discrete_vram_total_bytes(
    _device: &dyn gpu_compute::ComputeDevice,
) -> Option<u64> {
    None
}

/// Returns `true` when `device`'s current `allocated_bytes` exceeds its `DEVICE_LOCAL` VRAM (`L195.B`).
#[must_use]
pub fn is_device_vram_oversubscribed(device: &dyn gpu_compute::ComputeDevice) -> bool {
    let Some(usage) = device.memory_usage() else {
        return false;
    };
    is_vram_oversubscribed_for_budget(usage.allocated_bytes, probe_device_vram_bytes(device))
}

/// Drops idle `GpuPrefillScratch` (from both `session` and `ModelGpuRuntimeCache`) and cached MLA
/// `expanded_kv` scratch when transitioning into decode while VRAM is oversubscribed (`L195.B`).
///
/// Accepts an optional `vram_budget_override` (`None` probes `model.context` directly) and returns
/// `true` if at least one idle prefill scratch buffer was reclaimed.
pub fn reclaim_idle_prefill_vram_with_budget(
    model: &Model,
    session: &crate::state::SessionState,
    vram_budget_override: Option<u64>,
) -> bool {
    let oversubscribed = match vram_budget_override {
        Some(vram_bytes) => match model.context.memory_usage() {
            Some(usage) => {
                is_vram_oversubscribed_for_budget(usage.allocated_bytes, Some(vram_bytes))
            }
            None => false,
        },
        None => is_device_vram_oversubscribed(model.context.as_ref()),
    };
    if !oversubscribed {
        return false;
    }
    let mut reclaimed = session
        .gpu_state
        .as_ref()
        .is_some_and(|gpu| gpu.take_prefill_scratch().is_some());
    if let Some(cache) = peek_model_gpu_cache(model) {
        if cache
            .shared_prefill_scratch
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
            .is_some()
        {
            reclaimed = true;
        }
        let guard = cache
            .decode_states
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        for slot in guard.iter() {
            if Arc::strong_count(slot) == IDLE_DECODE_STATE_STRONG_COUNT
                && slot.take_prefill_scratch().is_some()
            {
                reclaimed = true;
            }
        }
    }
    if reclaimed {
        tracing::debug!(
            "Reclaimed idle GpuPrefillScratch / expanded_kv buffers under VRAM oversubscription"
        );
    }
    reclaimed
}

/// Drops idle `GpuPrefillScratch` and cached MLA `expanded_kv` buffers when `model.context` VRAM
/// is oversubscribed (`device_allocated_bytes > device_vram_bytes`, `L195.B`).
pub fn reclaim_idle_prefill_vram_if_oversubscribed(
    model: &Model,
    session: &crate::state::SessionState,
) -> bool {
    reclaim_idle_prefill_vram_with_budget(model, session, None)
}
