//! Persistent weak-device weight and geometry buffer caches + submission/upload telemetry
//! for GPU `ViT`, `VisionTower`, `VisionPatchProjector`, `AudioEncoder`, and `AudioTower` (`L180.E`).
//!
//! Stores [`Arc<dyn DeviceBuffer>`] keyed by [`Weak<dyn ComputeDevice>`] and exact 64-bit FNV-1a
//! content/shape digests — never storing [`GpuTensor`] or strong [`Arc<dyn ComputeDevice>`] in any
//! static table so dropping a [`ComputeDevice`] never leaks `VkDevice` handles.

use std::sync::{
    Arc, Mutex, Weak,
    atomic::{AtomicU64, Ordering},
};

use flm_common::{DType, Error, Result, Shape};
use flm_ops::tensor::GpuTensor;
use gpu_compute::{ComputeDevice, ComputeKernel, KernelId, PerDevice, buffer::DeviceBuffer};

use crate::modules::device_kernel_cache::{CachedKernel, get_or_compile_per_device};

const FNV1A64_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A64_PRIME: u64 = 0x0100_0000_01b3;
const MAX_WEAK_CACHE_ENTRIES: usize = 512;
const BYTES_PER_F32: u64 = 4;
const BRIDGE_WORKGROUP_SIZE: u32 = 64;
const UNSHUFFLE_2D_MODE: u32 = 3;
const ID_VISION_SPATIAL_UNSHUFFLE_2D: KernelId = KernelId::new("vision_spatial_unshuffle_2d");
const ENTRY_VISION_SPATIAL_UNSHUFFLE_2D: &str = "generic_unshuffle_2d_main";

static VIT_GPU_SUBMISSIONS_TOTAL: AtomicU64 = AtomicU64::new(0);
static VIT_GPU_SUBMISSIONS_LAST_CALL: AtomicU64 = AtomicU64::new(0);
static VIT_GPU_WEIGHT_UPLOAD_BYTES_TOTAL: AtomicU64 = AtomicU64::new(0);

static AUDIO_GPU_SUBMISSIONS_TOTAL: AtomicU64 = AtomicU64::new(0);
static AUDIO_GPU_SUBMISSIONS_LAST_CALL: AtomicU64 = AtomicU64::new(0);
static AUDIO_GPU_WEIGHT_UPLOAD_BYTES_TOTAL: AtomicU64 = AtomicU64::new(0);

static MULTIMODAL_GPU_SUBMITS: AtomicU64 = AtomicU64::new(0);
static MULTIMODAL_GPU_WEIGHT_UPLOADS: AtomicU64 = AtomicU64::new(0);
static MULTIMODAL_GPU_CACHE_HITS: AtomicU64 = AtomicU64::new(0);

/// Reset multimodal (`ViT` & `Audio`) GPU command-submission and weight-cache telemetry counters (`L180.E`).
pub fn reset_multimodal_gpu_telemetry() {
    MULTIMODAL_GPU_SUBMITS.store(0, Ordering::Relaxed);
    MULTIMODAL_GPU_WEIGHT_UPLOADS.store(0, Ordering::Relaxed);
    MULTIMODAL_GPU_CACHE_HITS.store(0, Ordering::Relaxed);
}

/// Total synchronous multimodal (`ViT` & `Audio`) GPU command-stream submissions recorded since reset (`L180.E`).
#[must_use]
pub fn multimodal_gpu_submit_count() -> u64 {
    MULTIMODAL_GPU_SUBMITS.load(Ordering::Relaxed)
}

/// Total multimodal (`ViT` & `Audio`) weight cache misses that uploaded new device buffers since reset (`L180.E`).
#[must_use]
pub fn multimodal_gpu_weight_upload_count() -> u64 {
    MULTIMODAL_GPU_WEIGHT_UPLOADS.load(Ordering::Relaxed)
}

/// Total multimodal (`ViT` & `Audio`) weight cache hits served from resident device buffers since reset (`L180.E`).
#[must_use]
pub fn multimodal_gpu_weight_cache_hits() -> u64 {
    MULTIMODAL_GPU_CACHE_HITS.load(Ordering::Relaxed)
}

/// Prune dropped [`ComputeDevice`] entries across all `ViT` and `Audio` weight/scratch caches and
/// return the number of remaining live cached weight entries (`L180.E`).
///
/// # Errors
/// Returns [`Error::Compute`] if any cache lock fails.
pub fn prune_and_count_multimodal_weight_caches() -> Result<usize> {
    let mut total = 0usize;
    total += super::gpu::prune_vit_weight_caches();
    total += super::tower_gpu::prune_vision_tower_weight_caches();
    total += super::checkpoint_tower_gpu::prune_ckpt_vision_tower_cache();
    total += crate::modules::audio::gpu::prune_audio_weight_caches();
    total += crate::modules::audio::encoder_gpu::prune_ckpt_audio_tower_cache();
    Ok(total)
}

/// Total GPU command-recorder submissions executed across `ViT` / `VisionTower` / `VisionPatchProjector` (`L180.E`).
#[must_use]
pub fn vit_gpu_submissions_total() -> u64 {
    VIT_GPU_SUBMISSIONS_TOTAL.load(Ordering::Relaxed)
}

/// GPU command-recorder submissions executed by the most recent `ViT` / `VisionTower` / `VisionPatchProjector` call (`L180.E`).
#[must_use]
pub fn vit_gpu_submissions_last_call() -> u64 {
    VIT_GPU_SUBMISSIONS_LAST_CALL.load(Ordering::Relaxed)
}

/// Total device weight upload bytes across `ViT` / `VisionTower` / `VisionPatchProjector` (`L180.E`).
#[must_use]
pub fn vit_gpu_weight_upload_bytes_total() -> u64 {
    VIT_GPU_WEIGHT_UPLOAD_BYTES_TOTAL.load(Ordering::Relaxed)
}

/// Reset `ViT` GPU submission and weight-upload telemetry counters (`L180.E`).
pub fn reset_vit_gpu_telemetry() {
    VIT_GPU_SUBMISSIONS_TOTAL.store(0, Ordering::Relaxed);
    VIT_GPU_SUBMISSIONS_LAST_CALL.store(0, Ordering::Relaxed);
    VIT_GPU_WEIGHT_UPLOAD_BYTES_TOTAL.store(0, Ordering::Relaxed);
}

/// Total GPU command-recorder submissions executed across `AudioEncoder` / `AudioTower` (`L180.E`).
#[must_use]
pub fn audio_gpu_submissions_total() -> u64 {
    AUDIO_GPU_SUBMISSIONS_TOTAL.load(Ordering::Relaxed)
}

/// GPU command-recorder submissions executed by the most recent `AudioEncoder` / `AudioTower` call (`L180.E`).
#[must_use]
pub fn audio_gpu_submissions_last_call() -> u64 {
    AUDIO_GPU_SUBMISSIONS_LAST_CALL.load(Ordering::Relaxed)
}

/// Total device weight upload bytes across `AudioEncoder` / `AudioTower` (`L180.E`).
#[must_use]
pub fn audio_gpu_weight_upload_bytes_total() -> u64 {
    AUDIO_GPU_WEIGHT_UPLOAD_BYTES_TOTAL.load(Ordering::Relaxed)
}

/// Reset `AudioEncoder` / `AudioTower` GPU submission and weight-upload telemetry counters (`L180.E`).
pub fn reset_audio_gpu_telemetry() {
    AUDIO_GPU_SUBMISSIONS_TOTAL.store(0, Ordering::Relaxed);
    AUDIO_GPU_SUBMISSIONS_LAST_CALL.store(0, Ordering::Relaxed);
    AUDIO_GPU_WEIGHT_UPLOAD_BYTES_TOTAL.store(0, Ordering::Relaxed);
}

#[inline]
pub(crate) fn record_vit_submission(count: u64) {
    VIT_GPU_SUBMISSIONS_TOTAL.fetch_add(count, Ordering::Relaxed);
    VIT_GPU_SUBMISSIONS_LAST_CALL.store(count, Ordering::Relaxed);
    MULTIMODAL_GPU_SUBMITS.fetch_add(count, Ordering::Relaxed);
}

#[inline]
pub(crate) fn record_vit_weight_upload_bytes(bytes: u64) {
    VIT_GPU_WEIGHT_UPLOAD_BYTES_TOTAL.fetch_add(bytes, Ordering::Relaxed);
}

#[inline]
pub(crate) fn record_audio_submission(count: u64) {
    AUDIO_GPU_SUBMISSIONS_TOTAL.fetch_add(count, Ordering::Relaxed);
    AUDIO_GPU_SUBMISSIONS_LAST_CALL.store(count, Ordering::Relaxed);
    MULTIMODAL_GPU_SUBMITS.fetch_add(count, Ordering::Relaxed);
}

#[inline]
pub(crate) fn record_audio_weight_upload_bytes(bytes: u64) {
    AUDIO_GPU_WEIGHT_UPLOAD_BYTES_TOTAL.fetch_add(bytes, Ordering::Relaxed);
}

/// Device-resident storage buffer handle without a strong [`Arc<dyn ComputeDevice>`] reference.
#[derive(Debug, Clone)]
pub(crate) struct CachedDeviceTensor {
    storage: Arc<dyn DeviceBuffer>,
    dtype: DType,
    shape: Shape,
}

impl CachedDeviceTensor {
    pub(crate) fn upload_f32(
        dev: &Arc<dyn ComputeDevice>,
        shape: Shape,
        data: &[f32],
        is_audio: bool,
    ) -> Result<Self> {
        let tensor = GpuTensor::from_f32(Arc::clone(dev), shape, data)?;
        let bytes = (data.len() as u64).saturating_mul(BYTES_PER_F32);
        if is_audio {
            record_audio_weight_upload_bytes(bytes);
        } else {
            record_vit_weight_upload_bytes(bytes);
        }
        Ok(Self {
            storage: tensor.storage,
            dtype: DType::F32,
            shape,
        })
    }

    pub(crate) fn upload_u32_uncounted(
        dev: &Arc<dyn ComputeDevice>,
        shape: Shape,
        data: &[u32],
    ) -> Result<Self> {
        let tensor = GpuTensor::from_u32(Arc::clone(dev), shape, data)?;
        Ok(Self {
            storage: tensor.storage,
            dtype: DType::U32,
            shape,
        })
    }

    pub(crate) fn upload_f32_uncounted(
        dev: &Arc<dyn ComputeDevice>,
        shape: Shape,
        data: &[f32],
    ) -> Result<Self> {
        let tensor = GpuTensor::from_f32(Arc::clone(dev), shape, data)?;
        Ok(Self {
            storage: tensor.storage,
            dtype: DType::F32,
            shape,
        })
    }

    #[must_use]
    pub(crate) fn to_gpu_tensor(&self, dev: &Arc<dyn ComputeDevice>) -> GpuTensor {
        GpuTensor {
            context: Arc::clone(dev),
            storage: Arc::clone(&self.storage),
            offset: 0,
            dtype: self.dtype,
            shape: self.shape,
        }
    }
}

/// FNV-1a 64-bit digest builder over shapes and `f32` weight slices.
#[derive(Debug, Clone, Copy)]
pub(crate) struct WeightDigestBuilder(u64);

impl WeightDigestBuilder {
    #[must_use]
    pub(crate) const fn new(tag: u64) -> Self {
        Self(FNV1A64_OFFSET_BASIS ^ tag)
    }

    pub(crate) fn push_usize(&mut self, val: usize) {
        let v64 = val as u64;
        for b in v64.to_le_bytes() {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(FNV1A64_PRIME);
        }
    }

    pub(crate) fn push_f32_slice(&mut self, data: &[f32]) {
        self.push_usize(data.len());
        let u32_words: &[u32] = bytemuck::cast_slice(data);
        let (pairs, remainder) = u32_words.as_chunks::<2>();
        for &[lo, hi] in pairs {
            let combined = u64::from(lo) | (u64::from(hi) << 32);
            self.0 ^= combined;
            self.0 = self.0.wrapping_mul(FNV1A64_PRIME);
        }
        for &rem in remainder {
            self.0 ^= u64::from(rem);
            self.0 = self.0.wrapping_mul(FNV1A64_PRIME);
        }
    }

    pub(crate) fn push_opt_f32_slice(&mut self, opt: Option<&[f32]>) {
        match opt {
            Some(s) => {
                self.push_usize(1);
                self.push_f32_slice(s);
            }
            None => self.push_usize(0),
        }
    }

    #[must_use]
    pub(crate) const fn finish(self) -> u64 {
        self.0
    }
}

type DeviceCacheEntry<T> = (usize, Weak<dyn ComputeDevice>, u64, Arc<T>);

/// Struct-local or static-table weak-device cache mapping `(Weak<dyn ComputeDevice>, digest)` -> `Arc<T>`.
pub(crate) struct WeakDeviceWeightCache<T> {
    entries: Mutex<Vec<DeviceCacheEntry<T>>>,
    track_telemetry: bool,
}

impl<T> std::fmt::Debug for WeakDeviceWeightCache<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WeakDeviceWeightCache")
            .finish_non_exhaustive()
    }
}

impl<T> Default for WeakDeviceWeightCache<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> WeakDeviceWeightCache<T> {
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            entries: Mutex::new(Vec::new()),
            track_telemetry: true,
        }
    }

    #[must_use]
    pub(crate) const fn new_untracked() -> Self {
        Self {
            entries: Mutex::new(Vec::new()),
            track_telemetry: false,
        }
    }

    pub(crate) fn prune(&self) {
        let mut guard = match self.entries.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.retain(|(_, w, _, _)| w.strong_count() > 0);
    }

    pub(crate) fn prune_and_count(&self) -> usize {
        let mut guard = match self.entries.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.retain(|(_, w, _, _)| w.strong_count() > 0);
        guard.len()
    }

    pub(crate) fn get_or_try_insert_with<F>(
        &self,
        device: &Arc<dyn ComputeDevice>,
        digest: u64,
        build: F,
    ) -> Result<Arc<T>>
    where
        F: FnOnce() -> Result<T>,
    {
        let dev_ptr = Arc::as_ptr(device).cast::<()>().addr();
        let target_weak = Arc::downgrade(device);
        {
            let mut guard = match self.entries.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.retain(|(_, w, _, _)| w.strong_count() > 0);
            if let Some((_, _, _, val)) = guard
                .iter()
                .find(|(ptr, w, d, _)| *ptr == dev_ptr && *d == digest && w.ptr_eq(&target_weak))
            {
                let out = Arc::clone(val);
                drop(guard);
                if self.track_telemetry {
                    MULTIMODAL_GPU_CACHE_HITS.fetch_add(1, Ordering::Relaxed);
                }
                return Ok(out);
            }
        }
        let created = Arc::new(build()?);
        if self.track_telemetry {
            MULTIMODAL_GPU_WEIGHT_UPLOADS.fetch_add(1, Ordering::Relaxed);
        }
        let mut guard = match self.entries.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.retain(|(_, w, _, _)| w.strong_count() > 0);
        if guard.len() >= MAX_WEAK_CACHE_ENTRIES {
            guard.remove(0);
        }
        guard.push((dev_ptr, target_weak, digest, Arc::clone(&created)));
        drop(guard);
        Ok(created)
    }
}

/// Compile or retrieve the embedded SPIR-V 2D spatial unshuffle kernel (`generic_unshuffle_2d_main`).
pub(crate) fn get_or_compile_spatial_unshuffle_2d(
    device: &Arc<dyn ComputeDevice>,
) -> Result<Arc<dyn ComputeKernel>> {
    static CACHE: PerDevice<CachedKernel> = PerDevice::new();
    get_or_compile_per_device(&CACHE, device, || {
        let tpl = flm_ops::shader::multimodal_bridges::Params::builder()
            .workgroup_size(BRIDGE_WORKGROUP_SIZE)
            .mode(UNSHUFFLE_2D_MODE)
            .build()
            .template();
        let spec = flm_ops::embedded_spirv::resolve_kernel_spec(
            device.as_ref(),
            ID_VISION_SPATIAL_UNSHUFFLE_2D,
            ENTRY_VISION_SPATIAL_UNSHUFFLE_2D,
            Some(&tpl),
            None,
        );
        device
            .compile(&spec)
            .map_err(|e| Error::Compute(format!("compile vision_spatial_unshuffle_2d failed: {e}")))
    })
}
