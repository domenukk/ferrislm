//! Vulkan / WebGPU compute accelerator for Strata packs (`L189.A`, `L191.C`).
//!
//! Compiles portable WGSL compute shaders (`qmv_q8_0`, `qmv_q4_0`, `qmv_q3_k`, `qmv_iq4_nl`,
//! `strata_bf16_gemv`, and `strata_nvfp4_gemv`) and streams hot matrices (`output.weight`,
//! per-layer `router`, `latent_dense` `D`/`U`, and `shared_expert`) from
//! [`crate::strata::storage::StrataWeightBackend`] into device-local VRAM in `<= 8 MiB` host/WASM chunks
//! within `vram_budget_bytes` and `max_storage_buffer_range`, executing across RADV `W6400`,
//! `Mali-G710`, Metal, and `wasm32` WebGPU.

mod dispatch;
mod moe_batch;
pub(crate) mod moe_gpu;
#[cfg(test)]
mod tests;
mod upload;

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};

pub(crate) use dispatch::InFlightSharedExpertGpu;
use flm_common::{DType, Error, Result, Shape, WeightScheme};
use flm_ops::{
    kernels::{
        moe_kquant::compile_swiglu_down_kquant_kernel,
        qmv_kquant::{
            KquantMatmulTensors, compile_qmv_kquant_kernel, kquant_bytes_to_words, qmv_kquant_gpu,
        },
        strata::{
            compile_strata_bf16_gemv_kernel, compile_strata_nvfp4_gemv_kernel,
            strata_bf16_gemv_gpu, strata_nvfp4_gemv_gpu, strata_pack_le_u32_words,
        },
    },
    tensor::GpuTensor,
};
use flm_simd::Q8_BLOCK_ELEMS;
use gpu_compute::{device::ComputeDevice, kernel::ComputeKernel};
use upload::{
    ChunkedWeightUploader, GpuHostScratch, ResidentGpuLinear, ResidentLayerLatentDuGpu,
    ResidentLayerSharedExpertGpu, pack_hot_weights_from_backend, resolve_linear_kind,
    upload_linear_from_slice,
};
pub(in crate::strata) use upload::{
    align_f32_stride, should_skip_small_uma_shared_expert, usize_to_u64_saturating,
};

use super::{
    layout::TrunkLayout,
    storage::{LatentDenseSpec, StrataWeightBackend},
};

/// Policy controlling how [`StrataGpuAccel`] uploads and dispatches linear/MoE projections (`L189.A`, `L191.C`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum StrataGpuPolicy {
    /// Disable GPU dispatch (pure multi-core SIMD CPU).
    Disabled,
    /// Greedily pin hot weights (`output.weight`, per-layer `router`, `latent_dense` `D`/`U`, and
    /// `shared_expert`) inside `vram_budget_bytes` and `max_storage_buffer_range`.
    #[default]
    Auto,
    /// Force `output.weight` (`LM head`) onto GPU and fail loudly if upload or execution fails.
    ForceLmHead,
    /// Force all hot matrices AND streamed MoE/trunk GEMVs (`BF16`, `KQuant`, `NVFP4`) onto GPU.
    ForceAll,
}

pub(super) struct StrataGpuKernels {
    pub(super) qmv_q8_0: Arc<dyn ComputeKernel>,
    pub(super) qmv_q4_0: Arc<dyn ComputeKernel>,
    pub(super) swiglu_down_q8_0: Arc<dyn ComputeKernel>,
    pub(super) swiglu_down_q4_0: Arc<dyn ComputeKernel>,
    pub(super) zero_expert_idx_buf: GpuTensor,
    pub(super) qmv_q3_k: Arc<dyn ComputeKernel>,
    pub(super) qmv_iq4_nl: Arc<dyn ComputeKernel>,
    pub(super) bf16_gemv: Arc<dyn ComputeKernel>,
    pub(super) nvfp4_gemv: Arc<dyn ComputeKernel>,
}

impl StrataGpuKernels {
    fn compile(device: &Arc<dyn ComputeDevice>) -> Result<Self> {
        let q8_scheme = WeightScheme::Affine8 {
            group: Q8_BLOCK_ELEMS,
        };
        let q4_scheme = WeightScheme::Affine4 {
            group: Q8_BLOCK_ELEMS,
        };
        let dev_ref = device.as_ref();
        Ok(Self {
            qmv_q8_0: compile_qmv_kquant_kernel(dev_ref, q8_scheme, DType::F32, false)?,
            qmv_q4_0: compile_qmv_kquant_kernel(dev_ref, q4_scheme, DType::F32, false)?,
            swiglu_down_q8_0: compile_swiglu_down_kquant_kernel(dev_ref, q8_scheme, DType::F32)?,
            swiglu_down_q4_0: compile_swiglu_down_kquant_kernel(dev_ref, q4_scheme, DType::F32)?,
            zero_expert_idx_buf: GpuTensor::from_u32(
                Arc::clone(device),
                Shape::from([1]),
                &[0u32],
            )?,
            qmv_q3_k: compile_qmv_kquant_kernel(dev_ref, WeightScheme::Q3K, DType::F32, false)?,
            qmv_iq4_nl: compile_qmv_kquant_kernel(dev_ref, WeightScheme::Iq4Nl, DType::F32, false)?,
            bf16_gemv: compile_strata_bf16_gemv_kernel(dev_ref)?,
            nvfp4_gemv: compile_strata_nvfp4_gemv_kernel(dev_ref)?,
        })
    }
}

/// Compiled Strata GPU kernels, VRAM-resident hot weights, and live dispatch telemetry (`L191.C`).
pub struct StrataGpuAccel {
    device: Arc<dyn ComputeDevice>,
    policy: StrataGpuPolicy,
    kernels: StrataGpuKernels,
    lm_head: Option<ResidentGpuLinear>,
    routers: Vec<Option<ResidentGpuLinear>>,
    latent_du: Vec<Option<ResidentLayerLatentDuGpu>>,
    shared_experts: Vec<Option<ResidentLayerSharedExpertGpu>>,
    host_scratch: Mutex<GpuHostScratch>,
    cached_stream: Mutex<Option<gpu_compute::CommandStream>>,
    packed_readback: Mutex<Option<GpuTensor>>,
    vram_bytes_used: u64,
    dispatch_all_uploaded_layers: bool,
    dispatch_count: AtomicU64,
    sync_count: AtomicU64,
}

impl std::fmt::Debug for StrataGpuAccel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StrataGpuAccel")
            .field("device", &self.device.name())
            .field("policy", &self.policy)
            .field("vram_bytes_used", &self.vram_bytes_used())
            .field("has_any_gpu_weights", &self.has_any_gpu_weights())
            .field("gpu_dispatch_count", &self.gpu_dispatch_count())
            .field("gpu_sync_count", &self.gpu_sync_count())
            .finish_non_exhaustive()
    }
}

/// Quantized `output.weight` (`LM head`) descriptor for optional GPU VRAM pinning.
#[derive(Debug, Clone, Copy)]
pub struct StrataLmHeadSpec<'a> {
    /// Raw GGUF weight bytes (`Q8_0`, `Q4_0`, or `BF16`).
    pub raw_weights: &'a [u8],
    /// GGML tensor type ID (`STRATA_TYPE_Q8_0`, `STRATA_TYPE_Q4_0`, or `STRATA_TYPE_BF16`).
    pub ggml_type: u32,
    /// Input hidden dimension (`K`).
    pub in_features: usize,
    /// Output vocabulary dimension (`N`).
    pub out_features: usize,
}

/// Batched GEMV shape (`y[batch, out_features] = x[batch, in_features] @ W^T`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchedGemvShape {
    /// Number of vectors in the batch.
    pub batch: usize,
    /// Output feature dimension (`N`).
    pub out_features: usize,
    /// Input feature dimension (`K`).
    pub in_features: usize,
}

/// Single-vector GEMV shape (`y[out_features] = x[in_features] @ W^T`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GemvShape {
    /// Output feature dimension (`N`).
    pub out_features: usize,
    /// Input feature dimension (`K`).
    pub in_features: usize,
}

/// Borrowed latent-dense spec and UMA memory hint for hot-weight VRAM packing (`L195.C`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct HotWeightPackSpec<'a> {
    pub(crate) du: &'a LatentDenseSpec,
    pub(crate) profile_is_uma: bool,
}

impl StrataGpuAccel {
    /// Compile all Strata WGSL compute kernels on `device` and optionally upload `lm_head_spec`
    /// (`Q8_0`, `Q4_0`, or `BF16`) into device-local VRAM (`L189.A`, `L191.C`).
    ///
    /// # Errors
    /// Returns [`Error::Compute`] or [`Error::InvalidDType`] if shader compilation fails, or if
    /// `policy == StrataGpuPolicy::ForceLmHead` and `output.weight` cannot be uploaded.
    pub fn new(
        device: Arc<dyn ComputeDevice>,
        policy: StrataGpuPolicy,
        vram_budget_bytes: u64,
        lm_head_spec: Option<StrataLmHeadSpec<'_>>,
    ) -> Result<Self> {
        let kernels = StrataGpuKernels::compile(&device)?;
        let mut max_act = 1usize;
        let mut max_rb = 1usize;
        let lm_head = match (policy, lm_head_spec) {
            (StrataGpuPolicy::Disabled, _) | (_, None) => None,
            (
                StrataGpuPolicy::Auto | StrataGpuPolicy::ForceLmHead | StrataGpuPolicy::ForceAll,
                Some(StrataLmHeadSpec {
                    raw_weights: raw,
                    ggml_type,
                    in_features,
                    out_features,
                }),
            ) => {
                max_act = max_act.max(in_features);
                max_rb = max_rb.max(out_features);
                let caps = device.caps();
                let max_bind = caps.max_storage_buffer_range.min(caps.max_buffer_size);
                let need_bytes = raw.len() as u64;
                let total_bytes = need_bytes
                    .saturating_add(((in_features + out_features) * size_of::<f32>()) as u64);
                let fits_caps = resolve_linear_kind(ggml_type, &kernels).is_some()
                    && need_bytes <= max_bind
                    && (policy == StrataGpuPolicy::ForceLmHead || total_bytes <= vram_budget_bytes);
                if fits_caps {
                    let mut uploader = ChunkedWeightUploader::with_max_tensor_bytes(raw.len());
                    match upload_linear_from_slice(
                        &device,
                        &kernels,
                        &mut uploader,
                        raw,
                        ggml_type,
                        in_features,
                        out_features,
                    ) {
                        Ok(Some(res_lin)) => Some(res_lin),
                        Ok(None) if policy == StrataGpuPolicy::ForceLmHead => {
                            return Err(Error::Compute(format!(
                                "ForceLmHead unsupported output.weight type {ggml_type}"
                            )));
                        }
                        Ok(None) => None,
                        Err(err) if policy == StrataGpuPolicy::ForceLmHead => return Err(err),
                        Err(err) => {
                            tracing::warn!(
                                device = %device.name(),
                                bytes = need_bytes,
                                error = %err,
                                "skipping optional GPU LM head upload; CPU SIMD path remains active"
                            );
                            None
                        }
                    }
                } else if policy == StrataGpuPolicy::ForceLmHead {
                    return Err(Error::Compute(format!(
                        "ForceLmHead could not upload output.weight (type={ggml_type}, bytes={need_bytes}, max_binding={max_bind})"
                    )));
                } else {
                    None
                }
            }
        };
        let vram_bytes_used = lm_head.as_ref().map_or(0, |h| h.uploaded_bytes);
        Ok(Self {
            device,
            policy,
            kernels,
            lm_head,
            routers: Vec::new(),
            latent_du: Vec::new(),
            shared_experts: Vec::new(),
            host_scratch: Mutex::new(GpuHostScratch::with_capacities(max_act, max_rb)),
            cached_stream: Mutex::new(None),
            packed_readback: Mutex::new(None),
            vram_bytes_used,
            dispatch_all_uploaded_layers: true,
            dispatch_count: AtomicU64::new(0),
            sync_count: AtomicU64::new(0),
        })
    }

    /// Compile Strata WGSL compute kernels and stream hot matrices (`output.weight`, per-layer
    /// `router`, `latent_dense` `D`/`U`, and `shared_expert`) from `backend` into VRAM (`L191.C`).
    pub(crate) fn open_from_backend(
        device: Arc<dyn ComputeDevice>,
        policy: StrataGpuPolicy,
        vram_budget_bytes: u64,
        backend: &StrataWeightBackend,
        layout: &TrunkLayout,
        du: &LatentDenseSpec,
    ) -> Result<Self> {
        Self::open_from_backend_with_uma(
            device,
            policy,
            vram_budget_bytes,
            backend,
            layout,
            HotWeightPackSpec {
                du,
                profile_is_uma: false,
            },
        )
    }

    /// Compile Strata WGSL compute kernels and stream hot matrices from `backend` into VRAM,
    /// propagating an explicit [`flm_common::policy::MemoryArchitecture::Unified`] hint (`L195.C`).
    pub(crate) fn open_from_backend_with_uma(
        device: Arc<dyn ComputeDevice>,
        policy: StrataGpuPolicy,
        vram_budget_bytes: u64,
        backend: &StrataWeightBackend,
        layout: &TrunkLayout,
        spec: HotWeightPackSpec<'_>,
    ) -> Result<Self> {
        let kernels = StrataGpuKernels::compile(&device)?;
        let packed = pack_hot_weights_from_backend(
            &device,
            &kernels,
            policy,
            vram_budget_bytes,
            backend,
            layout,
            spec,
        )?;
        Ok(Self {
            device,
            policy,
            kernels,
            lm_head: packed.lm_head,
            routers: packed.routers,
            latent_du: packed.latent_du,
            shared_experts: packed.shared_experts,
            host_scratch: Mutex::new(packed.host_scratch),
            cached_stream: Mutex::new(None),
            packed_readback: Mutex::new(None),
            vram_bytes_used: packed.vram_bytes_used,
            dispatch_all_uploaded_layers: packed.dispatch_all_uploaded_layers,
            dispatch_count: AtomicU64::new(0),
            sync_count: AtomicU64::new(0),
        })
    }

    /// Device name reported by `gpu-compute`.
    #[inline]
    #[must_use]
    pub fn device_name(&self) -> &str {
        self.device.name()
    }

    /// Configured [`StrataGpuPolicy`].
    #[inline]
    #[must_use]
    pub const fn policy(&self) -> StrataGpuPolicy {
        self.policy
    }

    /// Total device-local VRAM bytes occupied by pinned Strata hot weights and scratch buffers.
    #[inline]
    #[must_use]
    pub const fn vram_bytes_used(&self) -> u64 {
        self.vram_bytes_used
    }

    /// Returns `true` if `output.weight` is pinned in device-local VRAM.
    #[inline]
    #[must_use]
    pub const fn has_gpu_lm_head(&self) -> bool {
        self.lm_head.is_some()
    }

    /// Number of layers whose `BF16` router is pinned on GPU (`L195.C`).
    #[inline]
    #[must_use]
    pub fn uploaded_router_count(&self) -> usize {
        self.routers.iter().filter(|r| r.is_some()).count()
    }

    /// Number of layers whose `latent_dense` (`D`/`U`) is pinned on GPU (`L195.C`).
    #[inline]
    #[must_use]
    pub fn uploaded_latent_du_count(&self) -> usize {
        self.latent_du.iter().filter(|d| d.is_some()).count()
    }

    /// Number of layers whose fused `shared_expert` is pinned on GPU (`L195.C`).
    #[inline]
    #[must_use]
    pub fn uploaded_shared_expert_count(&self) -> usize {
        self.shared_experts.iter().filter(|s| s.is_some()).count()
    }

    /// Returns `true` if ANY hot matrix (`lm_head`, `router`, `latent_dense` `D`/`U`, or
    /// `shared_expert`) is pinned on GPU (`L191.C`).
    #[inline]
    #[must_use]
    pub fn has_any_gpu_weights(&self) -> bool {
        self.lm_head.is_some()
            || self.routers.iter().any(Option::is_some)
            || self.latent_du.iter().any(Option::is_some)
            || self.shared_experts.iter().any(Option::is_some)
    }

    /// Cumulative number of GPU compute kernel dispatches executed by this accelerator (`L191.C`).
    #[inline]
    #[must_use]
    pub fn gpu_dispatch_count(&self) -> u64 {
        self.dispatch_count.load(Ordering::Relaxed)
    }

    #[inline]
    pub(crate) fn record_dispatch(&self, count: u64) {
        self.dispatch_count.fetch_add(count, Ordering::Relaxed);
    }

    /// Cumulative number of synchronized `CommandStream` readback barriers executed by this
    /// accelerator (`L191.C`).
    #[inline]
    #[must_use]
    pub fn gpu_sync_count(&self) -> u64 {
        self.sync_count.load(Ordering::Relaxed)
    }

    #[inline]
    pub(super) fn record_sync(&self, count: u64) {
        self.sync_count.fetch_add(count, Ordering::Relaxed);
    }

    /// Execute a batched `BF16 × F32 -> F32` GEMV on GPU (`strata_bf16_gemv.tmpl.wgsl`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::Compute`] on failure.
    pub fn run_bf16_gemv(
        &self,
        raw_bf16: &[u8],
        x: &[f32],
        shape: BatchedGemvShape,
        scale: f32,
    ) -> Result<Vec<f32>> {
        let BatchedGemvShape {
            batch,
            out_features,
            in_features,
        } = shape;
        let words = strata_pack_le_u32_words(raw_bf16)?;
        let w_t =
            GpuTensor::from_u32(Arc::clone(&self.device), Shape::from([words.len()]), &words)?;
        let x_t = GpuTensor::from_f32(
            Arc::clone(&self.device),
            Shape::from([batch, in_features]),
            x,
        )?;
        let y_t =
            GpuTensor::alloc_f32(Arc::clone(&self.device), Shape::from([batch, out_features]))?;
        strata_bf16_gemv_gpu(
            self.device.as_ref(),
            &self.kernels.bf16_gemv,
            &x_t,
            &w_t,
            &y_t,
            (batch, out_features, in_features),
            scale,
        )?;
        self.record_dispatch(1);
        y_t.read_f32()
    }

    /// Execute a batched `NVFP4 × F32 -> F32` GEMV on GPU (`strata_nvfp4_gemv.tmpl.wgsl`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::Compute`] on failure.
    pub fn run_nvfp4_gemv(
        &self,
        raw_nvfp4: &[u8],
        x: &[f32],
        shape: BatchedGemvShape,
        global_scale: f32,
    ) -> Result<Vec<f32>> {
        let BatchedGemvShape {
            batch,
            out_features,
            in_features,
        } = shape;
        let words = strata_pack_le_u32_words(raw_nvfp4)?;
        let w_t =
            GpuTensor::from_u32(Arc::clone(&self.device), Shape::from([words.len()]), &words)?;
        let x_t = GpuTensor::from_f32(
            Arc::clone(&self.device),
            Shape::from([batch, in_features]),
            x,
        )?;
        let y_t =
            GpuTensor::alloc_f32(Arc::clone(&self.device), Shape::from([batch, out_features]))?;
        strata_nvfp4_gemv_gpu(
            self.device.as_ref(),
            &self.kernels.nvfp4_gemv,
            &x_t,
            &w_t,
            &y_t,
            (batch, out_features, in_features),
            global_scale,
        )?;
        self.record_dispatch(1);
        y_t.read_f32()
    }

    /// Execute a native GGUF block (`Q8_0`, `Q4_0`, `Q3_K`, `IQ4_NL`) GEMV on GPU (`qmv_kquant`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidDType`], [`Error::InvalidShape`], or [`Error::Compute`] on failure.
    pub fn run_kquant_gemv(
        &self,
        scheme: WeightScheme,
        raw_weights: &[u8],
        x: &[f32],
        shape: GemvShape,
    ) -> Result<Vec<f32>> {
        let GemvShape {
            out_features,
            in_features,
        } = shape;
        let kernel = match scheme {
            WeightScheme::Affine8 {
                group: Q8_BLOCK_ELEMS,
            } => &self.kernels.qmv_q8_0,
            WeightScheme::Affine4 {
                group: Q8_BLOCK_ELEMS,
            } => &self.kernels.qmv_q4_0,
            WeightScheme::Q3K => &self.kernels.qmv_q3_k,
            WeightScheme::Iq4Nl => &self.kernels.qmv_iq4_nl,
            other => {
                return Err(Error::InvalidDType(format!(
                    "StrataGpuAccel::run_kquant_gemv unsupported scheme {other:?}"
                )));
            }
        };
        let words = kquant_bytes_to_words(raw_weights);
        let w_t =
            GpuTensor::from_u32(Arc::clone(&self.device), Shape::from([words.len()]), &words)?;
        let x_t = GpuTensor::from_f32(Arc::clone(&self.device), Shape::from([in_features]), x)?;
        let y_t = GpuTensor::alloc_f32(Arc::clone(&self.device), Shape::from([out_features]))?;
        qmv_kquant_gpu(
            kernel.as_ref(),
            &KquantMatmulTensors {
                x: &x_t,
                w_q: &w_t,
                out: &y_t,
                proj_bias: None,
            },
            scheme,
            (out_features, in_features),
        )?;
        self.record_dispatch(1);
        y_t.read_f32()
    }
}
