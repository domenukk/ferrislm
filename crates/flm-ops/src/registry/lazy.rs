//! Lazy `OnceLock` pipeline compilation and fallible variant lookup for [`super::KernelRegistry`].

use std::{
    fmt,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
};

use flm_common::{DType, Error, Result};
use gpu_compute::{
    device::ComputeDevice,
    dispatch::Dispatch,
    error::DeviceError,
    kernel::{ComputeKernel, KernelId, KernelSpec},
    recorder::CommandRecorder,
    reflect::BindingInfo,
};

use super::helpers::{
    Affine8Kernels, KernelBuildContext, MultimodalKernels, scalar_type, wgsl_u32,
};
use crate::{
    kernels::{
        ID_FUSED_MOE_ROUTER, ID_IMAGE_PATCHIFY_BICUBIC, ID_IMAGE_PATCHIFY_BILINEAR,
        ID_IMAGE_PATCHIFY_VIDEO_BICUBIC, ID_MOE_COMBINE, ID_MOE_ROUTER, ID_PIXEL_UNSHUFFLE,
        ID_PIXEL_UNSHUFFLE_MEAN, ID_PREROUTER, ID_SCATTER_ROWS, ID_SOFTMAX_TOPK, ID_SORT_BY_EXPERT,
        ID_STFT_MEL, ID_UNSORT, IMAGE_PATCHIFY_WORKGROUP_SIZE, MOE_COMBINE_WORKGROUP_SIZE,
        MOE_ROUTER_WORKGROUP_SIZE, PIXEL_UNSHUFFLE_WORKGROUP_SIZE, SCATTER_ROWS_WORKGROUP_SIZE,
        SORT_BY_EXPERT_WORKGROUP_SIZE, STFT_MEL_ENTRY, STFT_MEL_N_FFT, STFT_MEL_N_FREQS,
        STFT_MEL_WORKGROUP_SIZE,
        gemv_lora::{ID_QMV_LORA_EPILOGUE, ID_RMSNORM_QMV_LORA_EPILOGUE},
        kv_precision::{ID_GQA_DECODE_BF16, ID_GQA_DECODE_FP8_E4M3, KV_PRECISION_WORKGROUP_SIZE},
        mxfp4_fp8::{
            ID_DEQUANT_FP8_E4M3, ID_DEQUANT_MXFP4, ID_QMV_FP8_E4M3, ID_QMV_MXFP4,
            MXFP4_FP8_WORKGROUP_SIZE,
        },
        quantize::ID_QUANTIZE_AFFINE4,
    },
    shader,
};

/// Maximum supported `tile_m` for `qmm_small_m` and `gather_qmm_small_m` variants (`L139.D.2`).
pub const MAX_SMALL_M_VARIANT_TILE_M: u32 = 64;

/// Required quantization group size alignment for `qmm_small_m` variants (`8` nibbles per `u32`).
pub const SMALL_M_GROUP_SIZE_ALIGNMENT: u32 = 8;

/// Maximum supported `LoRA` rank for `lora_down_batch_variant` (`L139.D.2`).
pub const MAX_LORA_DOWN_BATCH_RANK: u32 = 512;

/// Total number of named pipelines in [`super::KernelRegistry`] compiled lazily via [`OnceLock`] (`L139.D.2`).
pub const LAZY_NAMED_PIPELINE_COUNT: usize = 35;

const NUM_EXPERTS: u32 = wgsl_u32(crate::kernels::moe::NUM_EXPERTS);
const NUM_GROUPS: u32 = wgsl_u32(crate::kernels::moe::NUM_GROUPS);
const EXPERTS_PER_GROUP: u32 = wgsl_u32(crate::kernels::moe::EXPERTS_PER_GROUP);
const TOP_K: u32 = wgsl_u32(crate::kernels::moe::TOPK);
const PREROUTER_HIDDEN_DIM: u32 = wgsl_u32(crate::kernels::prerouter::PREROUTER_HIDDEN_DIM);

const IMAGE_PATCHIFY_ENTRY: &str = "image_patchify_kernel";
const PIXEL_UNSHUFFLE_ENTRY: &str = "pixel_unshuffle_kernel";
const SCATTER_ROWS_ENTRY: &str = "scatter_rows_kernel";
const ROUTER_SIGMOID_GROUP_ENTRY: &str = "router_sigmoid_group_kernel";
const ROUTER_SOFTMAX_TOPK_ENTRY: &str = "router_softmax_topk_kernel";
const GATHER_SORT_ENTRY: &str = "gather_sort_kernel";
const SCATTER_UNSORT_ENTRY: &str = "scatter_unsort_kernel";
const MOE_COMBINE_ENTRY: &str = "moe_combine_kernel";
const PREROUTER_ENTRY: &str = "prerouter_kernel";
const QMV_4BIT_LORA_ENTRY: &str = "qmv_4bit_kernel";
const RMSNORM_QMV_LORA_ENTRY: &str = "rmsnorm_qmv_kernel";

#[derive(Debug)]
pub(crate) struct ShaderNormalizingDevice(pub(crate) Arc<dyn ComputeDevice>);

impl ComputeDevice for ShaderNormalizingDevice {
    fn as_any(&self) -> &dyn core::any::Any {
        self.0.as_any()
    }
    fn backend_kind(&self) -> gpu_compute::device::BackendKind {
        self.0.backend_kind()
    }
    fn supports_spirv(&self) -> bool {
        self.0.supports_spirv()
    }
    fn name(&self) -> &str {
        self.0.name()
    }
    fn caps(&self) -> &gpu_compute::DeviceCaps {
        self.0.caps()
    }
    #[cfg(any(feature = "vulkan", feature = "wgpu", feature = "spirv"))]
    fn target_dialect(&self) -> wgsl_tmpl::TargetDialect {
        self.0.target_dialect()
    }
    fn alloc(
        &self,
        desc: &gpu_compute::buffer::BufferDesc,
    ) -> core::result::Result<Arc<dyn gpu_compute::buffer::DeviceBuffer>, DeviceError> {
        self.0.alloc(desc)
    }
    fn is_pipeline_compilation_tracked(&self) -> bool {
        true
    }
    fn compile(
        &self,
        spec: &KernelSpec<'_>,
    ) -> core::result::Result<Arc<dyn ComputeKernel>, DeviceError> {
        if !self.0.is_pipeline_compilation_tracked() {
            gpu_compute::device::record_pipeline_compile(&spec.id);
        }
        if self.0.as_any().downcast_ref::<crate::CpuDevice>().is_some() {
            let alias_id = if spec.id == crate::kernels::q8_1::ID_QUANTIZE_Q8_1 {
                Some(ID_QUANTIZE_AFFINE4)
            } else {
                None
            };
            if let Some(target_id) = alias_id {
                let canonical =
                    crate::device::cpu::CanonicalKernel::try_from(target_id).map_err(|err| {
                        DeviceError::CompilationFailed {
                            id: spec.id,
                            reason: err.to_string(),
                        }
                    })?;
                return Ok(Arc::new(crate::device::cpu::CpuKernel::new(
                    spec.id, canonical,
                )));
            }
            return self.0.compile(spec);
        }
        if let gpu_compute::KernelSource::Wgsl { source, template } = &spec.source
            && spec.entry_point == "moe_topk_radix_select"
        {
            let norm_spec = KernelSpec {
                id: spec.id,
                entry_point: "moe_topk_radix_select_main",
                source: gpu_compute::KernelSource::Wgsl {
                    source,
                    template: *template,
                },
            };
            return self.0.compile(&norm_spec);
        }
        self.0.compile(spec)
    }
    fn compile_count(&self) -> usize {
        self.0.compile_count()
    }
    fn recorder(&self) -> core::result::Result<Box<dyn CommandRecorder>, DeviceError> {
        self.0.recorder()
    }
    fn enqueue_read(
        &self,
        buffer: &dyn gpu_compute::buffer::DeviceBuffer,
        offset: usize,
        len: usize,
    ) -> core::result::Result<gpu_compute::ReadbackTicket, DeviceError> {
        self.0.enqueue_read(buffer, offset, len)
    }
    fn poll_read(
        &self,
        ticket: gpu_compute::ReadbackTicket,
    ) -> core::result::Result<Option<Vec<u8>>, DeviceError> {
        self.0.poll_read(ticket)
    }
}

type LazyCompileFn = Box<dyn Fn() -> Result<Arc<dyn ComputeKernel>> + Send + Sync>;

/// Lazily compiled [`ComputeKernel`] backed by a [`OnceLock`] (`L139.D.2`).
///
/// Defers WGSL expansion and backend pipeline creation until first dispatch or explicit
/// [`Self::try_compile`] lookup while preserving `Arc<dyn ComputeKernel>` field compatibility.
pub struct LazyComputeKernel {
    id: KernelId,
    workgroup_size_hint: [u32; 3],
    cell: OnceLock<Arc<dyn ComputeKernel>>,
    compile_lock: Mutex<()>,
    lazy_compile_count: Arc<AtomicUsize>,
    compile_fn: LazyCompileFn,
}

impl fmt::Debug for LazyComputeKernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LazyComputeKernel")
            .field("id", &self.id)
            .field("workgroup_size_hint", &self.workgroup_size_hint)
            .field("initialized", &self.cell.get().is_some())
            .finish_non_exhaustive()
    }
}

impl LazyComputeKernel {
    pub(super) fn new<F>(
        id: KernelId,
        workgroup_size_hint: [u32; 3],
        lazy_compile_count: Arc<AtomicUsize>,
        compile_fn: F,
    ) -> Self
    where
        F: Fn() -> Result<Arc<dyn ComputeKernel>> + Send + Sync + 'static,
    {
        Self {
            id,
            workgroup_size_hint,
            cell: OnceLock::new(),
            compile_lock: Mutex::new(()),
            lazy_compile_count,
            compile_fn: Box::new(compile_fn),
        }
    }

    /// Returns `true` if the underlying compute pipeline has already been compiled into the [`OnceLock`].
    #[must_use]
    pub fn is_initialized(&self) -> bool {
        self.cell.get().is_some()
    }

    /// Fallibly compiles (or returns the already cached) inner [`ComputeKernel`].
    ///
    /// # Errors
    /// Returns [`Error`] if WGSL expansion or backend pipeline compilation fails.
    pub fn try_compile(&self) -> Result<Arc<dyn ComputeKernel>> {
        self.ensure_compiled().cloned()
    }

    fn ensure_compiled(&self) -> Result<&Arc<dyn ComputeKernel>> {
        if let Some(compiled) = self.cell.get() {
            return Ok(compiled);
        }
        let _guard = match self.compile_lock.lock() {
            Ok(guard) => guard,
            Err(poisoned) => {
                tracing::warn!(kernel = %self.id, "recovering poisoned lazy kernel compile mutex");
                poisoned.into_inner()
            }
        };
        if let Some(compiled) = self.cell.get() {
            return Ok(compiled);
        }
        let compiled = (self.compile_fn)()?;
        match self.cell.set(compiled) {
            Ok(()) => {
                self.lazy_compile_count.fetch_add(1, Ordering::AcqRel);
            }
            Err(_already_set) => {
                tracing::debug!(kernel = %self.id, "lazy kernel OnceLock concurrently initialized");
            }
        }
        self.cell.get().ok_or_else(|| {
            Error::Compute(format!(
                "lazy kernel OnceLock empty after initialization for {}",
                self.id
            ))
        })
    }
}

impl ComputeKernel for LazyComputeKernel {
    fn as_any(&self) -> &dyn core::any::Any {
        match self.ensure_compiled() {
            Ok(compiled) => compiled.as_ref().as_any(),
            Err(err) => {
                tracing::warn!(
                    kernel = %self.id,
                    error = %err,
                    "lazy kernel compilation failed during as_any; returning wrapper to surface DeviceError"
                );
                self
            }
        }
    }

    fn id(&self) -> KernelId {
        self.id
    }

    fn workgroup_size(&self) -> [u32; 3] {
        match self.ensure_compiled() {
            Ok(compiled) => compiled.workgroup_size(),
            Err(err) => {
                tracing::warn!(
                    kernel = %self.id,
                    error = %err,
                    "lazy kernel compilation failed during workgroup_size query"
                );
                self.workgroup_size_hint
            }
        }
    }

    fn bindings(&self) -> &[BindingInfo] {
        match self.ensure_compiled() {
            Ok(compiled) => compiled.bindings(),
            Err(err) => {
                tracing::warn!(
                    kernel = %self.id,
                    error = %err,
                    "lazy kernel compilation failed during bindings query"
                );
                &[]
            }
        }
    }

    fn binding_count(&self) -> usize {
        match self.ensure_compiled() {
            Ok(compiled) => compiled.binding_count(),
            Err(err) => {
                tracing::warn!(
                    kernel = %self.id,
                    error = %err,
                    "lazy kernel compilation failed during binding_count query"
                );
                0
            }
        }
    }

    fn push_constant_size(&self) -> u32 {
        match self.ensure_compiled() {
            Ok(compiled) => compiled.push_constant_size(),
            Err(err) => {
                tracing::warn!(
                    kernel = %self.id,
                    error = %err,
                    "lazy kernel compilation failed during push_constant_size query"
                );
                0
            }
        }
    }

    fn linear(&self, items: u32) -> Dispatch {
        let wg_x = self.workgroup_size()[0].max(1);
        Dispatch::x(items.div_ceil(wg_x))
    }

    fn grid(&self, width: u32, height: u32) -> Dispatch {
        let wg = self.workgroup_size();
        let wg_x = wg[0].max(1);
        let wg_y = wg[1].max(1);
        Dispatch::xy(width.div_ceil(wg_x), height.div_ceil(wg_y))
    }
}

/// Validates `(tile_m, group_size)` arguments for `qmm_small_m_variant` and `gather_qmm_small_m_variant`.
pub(super) fn validate_small_m_variant_args(
    kernel_name: &str,
    has_kernel: bool,
    tile_m: u32,
    group_size: u32,
) -> Result<()> {
    if !has_kernel {
        return Err(Error::Compute(format!(
            "{kernel_name} kernel is disabled on this registry"
        )));
    }
    if tile_m == 0
        || tile_m > MAX_SMALL_M_VARIANT_TILE_M
        || group_size == 0
        || !group_size.is_multiple_of(SMALL_M_GROUP_SIZE_ALIGNMENT)
    {
        return Err(Error::Compute(format!(
            "invalid {kernel_name} variant parameters: tile_m={tile_m} (must be in 1..={MAX_SMALL_M_VARIANT_TILE_M}), group_size={group_size} (must be a positive multiple of {SMALL_M_GROUP_SIZE_ALIGNMENT})"
        )));
    }
    Ok(())
}

/// Validates `rank` for `lora_down_batch_variant`.
pub(super) fn validate_lora_down_batch_variant_rank(has_kernel: bool, rank: u32) -> Result<()> {
    if !has_kernel {
        return Err(Error::Compute(
            "lora_down_batch kernel is disabled on this registry".to_owned(),
        ));
    }
    if rank == 0 || rank > MAX_LORA_DOWN_BATCH_RANK {
        return Err(Error::Compute(format!(
            "invalid lora_down_batch variant rank={rank} (must be in 1..={MAX_LORA_DOWN_BATCH_RANK})"
        )));
    }
    Ok(())
}

/// Validates `top_k` for `sample_reduce_variant`.
pub(super) fn validate_sample_reduce_variant_top_k(has_kernel: bool, top_k: u32) -> Result<()> {
    if !has_kernel {
        return Err(Error::Compute(
            "sample_reduce kernel is disabled on this registry".to_owned(),
        ));
    }
    let max_top_k = crate::kernels::sampling::SAMPLE_REDUCE_WG_SIZE;
    if top_k == 0 || top_k > max_top_k {
        return Err(Error::Compute(format!(
            "invalid sample_reduce variant top_k={top_k} (must be in 1..={max_top_k})"
        )));
    }
    Ok(())
}

/// Compiles the eager `(lora_down_batch, qmv_lora_epilogue)` kernels while deferring `rmsnorm_qmv_lora_epilogue`.
pub(super) fn compile_eager_lora_epilogue_kernels(
    device: &dyn ComputeDevice,
) -> Result<(Arc<dyn ComputeKernel>, Arc<dyn ComputeKernel>)> {
    let quant_group_size = u32::try_from(crate::kernels::qgemm::QUANT_GROUP_SIZE).unwrap_or(64);
    let words_per_group = quant_group_size.div_euclid(8).max(1);
    let down_kernel = crate::kernels::gemv_lora::compile_lora_down_batch_with_rank(device, 16)?;

    let qmv_wgsl = shader::qmv::Params::builder()
        .scalar(shader::qmv::Scalar::F32)
        .workgroup_size(64)
        .nibbles_per_word(8)
        .quant_group_size(quant_group_size)
        .words_per_group(words_per_group)
        .subgroup(false)
        .with_bias(false)
        .enable_lora_epilogue(true)
        .lora_rank(16)
        .use_q8_1_activation(false)
        .has_packed_dot4(false)
        .use_texel_buffer(false)
        .build()
        .expand()
        .map_err(|e| Error::Compute(format!("expand qmv_lora_epilogue failed: {e}")))?;
    let spec = crate::embedded_spirv::resolve_kernel_spec(
        device,
        ID_QMV_LORA_EPILOGUE,
        QMV_4BIT_LORA_ENTRY,
        None,
        Some(&qmv_wgsl),
    );
    let qmv_kernel = device
        .compile(&spec)
        .map_err(|e| Error::Compute(format!("compile qmv_lora_epilogue failed: {e}")))?;

    Ok((down_kernel, qmv_kernel))
}

/// Compiles the lazy `rmsnorm_qmv_lora_epilogue` kernel (`L139.D.2`).
pub(super) fn compile_rmsnorm_qmv_lora_epilogue_kernel(
    device: &dyn ComputeDevice,
) -> Result<Arc<dyn ComputeKernel>> {
    let quant_group_size = u32::try_from(crate::kernels::qgemm::QUANT_GROUP_SIZE).unwrap_or(64);
    let words_per_group = quant_group_size.div_euclid(8).max(1);
    let rms_qmv_wgsl = shader::rmsnorm_qmv::Params::builder()
        .scalar(shader::rmsnorm_qmv::Scalar::F32)
        .workgroup_size(64)
        .nibbles_per_word(8)
        .quant_group_size(quant_group_size)
        .words_per_group(words_per_group)
        .subgroup(false)
        .enable_lora_epilogue(true)
        .lora_rank(16)
        .build()
        .expand()
        .map_err(|e| Error::Compute(format!("expand rmsnorm_qmv_lora_epilogue failed: {e}")))?;
    let spec = crate::embedded_spirv::resolve_kernel_spec(
        device,
        ID_RMSNORM_QMV_LORA_EPILOGUE,
        RMSNORM_QMV_LORA_ENTRY,
        None,
        Some(&rms_qmv_wgsl),
    );
    device
        .compile(&spec)
        .map_err(|e| Error::Compute(format!("compile rmsnorm_qmv_lora_epilogue failed: {e}")))
}

pub(super) fn build_mxfp4_fp8_kernels(ctx: &mut KernelBuildContext<'_>) -> Result<Affine8Kernels> {
    let wg = [MXFP4_FP8_WORKGROUP_SIZE, 1, 1];
    let deq_mxfp4_tpl = shader::qmv_mxfp4_fp8::Params::builder()
        .workgroup_size(MXFP4_FP8_WORKGROUP_SIZE)
        .is_fp8(false)
        .dequant(true)
        .build()
        .template();
    let dequant_mxfp4 =
        ctx.compile_lazy(ID_DEQUANT_MXFP4, "dequant_mxfp4_kernel", wg, &deq_mxfp4_tpl)?;

    let qmv_mxfp4_tpl = shader::qmv_mxfp4_fp8::Params::builder()
        .workgroup_size(MXFP4_FP8_WORKGROUP_SIZE)
        .is_fp8(false)
        .dequant(false)
        .build()
        .template();
    let qmv_mxfp4 = ctx.compile_lazy(ID_QMV_MXFP4, "qmv_mxfp4_kernel", wg, &qmv_mxfp4_tpl)?;

    let deq_fp8_tpl = shader::qmv_mxfp4_fp8::Params::builder()
        .workgroup_size(MXFP4_FP8_WORKGROUP_SIZE)
        .is_fp8(true)
        .dequant(true)
        .build()
        .template();
    let dequant_fp8_e4m3 = ctx.compile_lazy(
        ID_DEQUANT_FP8_E4M3,
        "dequant_fp8_e4m3_kernel",
        wg,
        &deq_fp8_tpl,
    )?;

    let qmv_fp8_tpl = shader::qmv_mxfp4_fp8::Params::builder()
        .workgroup_size(MXFP4_FP8_WORKGROUP_SIZE)
        .is_fp8(true)
        .dequant(false)
        .build()
        .template();
    let qmv_fp8_e4m3 =
        ctx.compile_lazy(ID_QMV_FP8_E4M3, "qmv_fp8_e4m3_kernel", wg, &qmv_fp8_tpl)?;

    Ok((dequant_mxfp4, qmv_mxfp4, dequant_fp8_e4m3, qmv_fp8_e4m3))
}

pub(super) fn build_multimodal_kernels(
    ctx: &mut KernelBuildContext<'_>,
) -> Result<MultimodalKernels> {
    let patch_wg = [IMAGE_PATCHIFY_WORKGROUP_SIZE, 1, 1];
    let patchify_bicubic_tpl = shader::image_patchify::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .bicubic(true)
        .patch(14)
        .merge(2)
        .temporal(1)
        .workgroup_size(IMAGE_PATCHIFY_WORKGROUP_SIZE)
        .build()
        .template();
    let image_patchify_bicubic = ctx.compile_lazy(
        ID_IMAGE_PATCHIFY_BICUBIC,
        IMAGE_PATCHIFY_ENTRY,
        patch_wg,
        &patchify_bicubic_tpl,
    )?;

    let patchify_bilinear_tpl = shader::image_patchify::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .bicubic(false)
        .patch(14)
        .merge(2)
        .temporal(1)
        .workgroup_size(IMAGE_PATCHIFY_WORKGROUP_SIZE)
        .build()
        .template();
    let image_patchify_bilinear = ctx.compile_lazy(
        ID_IMAGE_PATCHIFY_BILINEAR,
        IMAGE_PATCHIFY_ENTRY,
        patch_wg,
        &patchify_bilinear_tpl,
    )?;

    let patchify_video_bicubic_tpl = shader::image_patchify::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .bicubic(true)
        .patch(14)
        .merge(2)
        .temporal(2)
        .workgroup_size(IMAGE_PATCHIFY_WORKGROUP_SIZE)
        .build()
        .template();
    let image_patchify_video_bicubic = ctx.compile_lazy(
        ID_IMAGE_PATCHIFY_VIDEO_BICUBIC,
        IMAGE_PATCHIFY_ENTRY,
        patch_wg,
        &patchify_video_bicubic_tpl,
    )?;

    let unshuffle_wg = [PIXEL_UNSHUFFLE_WORKGROUP_SIZE, 1, 1];
    let unshuffle_tpl = shader::pixel_unshuffle::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .workgroup_size(PIXEL_UNSHUFFLE_WORKGROUP_SIZE)
        .merge(2)
        .reduce(0)
        .build()
        .template();
    let pixel_unshuffle = ctx.compile_lazy(
        ID_PIXEL_UNSHUFFLE,
        PIXEL_UNSHUFFLE_ENTRY,
        unshuffle_wg,
        &unshuffle_tpl,
    )?;

    let unshuffle_mean_tpl = shader::pixel_unshuffle::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .workgroup_size(PIXEL_UNSHUFFLE_WORKGROUP_SIZE)
        .merge(2)
        .reduce(1)
        .build()
        .template();
    let pixel_unshuffle_mean = ctx.compile_lazy(
        ID_PIXEL_UNSHUFFLE_MEAN,
        PIXEL_UNSHUFFLE_ENTRY,
        unshuffle_wg,
        &unshuffle_mean_tpl,
    )?;

    let scatter_rows_tpl = shader::scatter_rows::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .workgroup_size(SCATTER_ROWS_WORKGROUP_SIZE)
        .build()
        .template();
    let scatter_rows = ctx.compile(ID_SCATTER_ROWS, SCATTER_ROWS_ENTRY, &scatter_rows_tpl)?;

    let stft_mel_tpl = shader::stft_mel::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .workgroup_size(STFT_MEL_WORKGROUP_SIZE)
        .n_fft(STFT_MEL_N_FFT)
        .n_freqs(STFT_MEL_N_FREQS)
        .build()
        .template();
    let stft_mel = ctx.compile_lazy(
        ID_STFT_MEL,
        STFT_MEL_ENTRY,
        [STFT_MEL_WORKGROUP_SIZE, 1, 1],
        &stft_mel_tpl,
    )?;

    Ok((
        image_patchify_bicubic,
        image_patchify_bilinear,
        image_patchify_video_bicubic,
        pixel_unshuffle,
        pixel_unshuffle_mean,
        scatter_rows,
        stft_mel,
    ))
}

#[derive(Debug)]
pub(super) struct MoeKernels {
    pub(super) moe_router: Arc<dyn ComputeKernel>,
    pub(super) fused_moe_router: Arc<dyn ComputeKernel>,
    pub(super) router_gemv_logits: Arc<dyn ComputeKernel>,
    pub(super) router_topk_group_select: Arc<dyn ComputeKernel>,
    pub(super) softmax_topk: Arc<dyn ComputeKernel>,
    pub(super) sort_by_expert: Arc<dyn ComputeKernel>,
    pub(super) unsort: Arc<dyn ComputeKernel>,
    pub(super) moe_combine: Arc<dyn ComputeKernel>,
    pub(super) prerouter: Arc<dyn ComputeKernel>,
}

pub(super) fn build_moe_kernels(ctx: &mut KernelBuildContext<'_>) -> Result<MoeKernels> {
    use crate::kernels::router::{
        ID_ROUTER_GEMV_LOGITS, ID_ROUTER_TOPK_GROUP_SELECT, ROUTER_GEMV_LOGITS_ENTRY,
        ROUTER_TOPK_GROUP_SELECT_ENTRY,
    };
    let subgroup =
        ctx.device.caps().subgroup.supports_arithmetic && ctx.device.caps().subgroup.supports_basic;
    let moe_base = shader::moe::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .workgroup_size(MOE_ROUTER_WORKGROUP_SIZE)
        .num_experts(NUM_EXPERTS)
        .num_groups(NUM_GROUPS)
        .experts_per_group(EXPERTS_PER_GROUP)
        .top_k(TOP_K)
        .fused_router(false)
        .softmax_router(false)
        .subgroup(subgroup)
        .build();
    let moe_tpl = moe_base.template();
    let moe_router = ctx.compile(ID_MOE_ROUTER, ROUTER_SIGMOID_GROUP_ENTRY, &moe_tpl)?;

    let fused_moe_tpl = shader::moe::Params {
        subgroup,
        fused_router: true,
        ..moe_base
    }
    .template();
    let fused_moe_router = ctx.compile(
        ID_FUSED_MOE_ROUTER,
        ROUTER_SIGMOID_GROUP_ENTRY,
        &fused_moe_tpl,
    )?;

    let gemv_logits_tpl = shader::moe::Params {
        subgroup,
        fused_router: true,
        softmax_router: true,
        top_k: 0,
        ..moe_base
    }
    .template();
    let router_gemv_logits = ctx.compile(
        ID_ROUTER_GEMV_LOGITS,
        ROUTER_GEMV_LOGITS_ENTRY,
        &gemv_logits_tpl,
    )?;

    let topk_select_tpl = shader::moe::Params {
        subgroup,
        fused_router: true,
        softmax_router: true,
        top_k: TOP_K,
        ..moe_base
    }
    .template();
    let router_topk_group_select = ctx.compile(
        ID_ROUTER_TOPK_GROUP_SELECT,
        ROUTER_TOPK_GROUP_SELECT_ENTRY,
        &topk_select_tpl,
    )?;

    let softmax_tpl = shader::moe::Params {
        subgroup: false,
        softmax_router: true,
        ..moe_base
    }
    .template();
    let softmax_topk = ctx.compile(ID_SOFTMAX_TOPK, ROUTER_SOFTMAX_TOPK_ENTRY, &softmax_tpl)?;

    let sort_tpl = shader::sort_by_expert::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .workgroup_size(SORT_BY_EXPERT_WORKGROUP_SIZE)
        .build()
        .template();
    let sort_wg = [SORT_BY_EXPERT_WORKGROUP_SIZE, 1, 1];
    let sort_by_expert =
        ctx.compile_lazy(ID_SORT_BY_EXPERT, GATHER_SORT_ENTRY, sort_wg, &sort_tpl)?;
    let unsort = ctx.compile_lazy(ID_UNSORT, SCATTER_UNSORT_ENTRY, sort_wg, &sort_tpl)?;

    let moe_combine_tpl = shader::moe_combine::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .workgroup_size(MOE_COMBINE_WORKGROUP_SIZE)
        .build()
        .template();
    let moe_combine = ctx.compile(ID_MOE_COMBINE, MOE_COMBINE_ENTRY, &moe_combine_tpl)?;

    let prerouter_tpl = shader::prerouter::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .workgroup_size(crate::kernels::prerouter::DEFAULT_WORKGROUP_SIZE)
        .prerouter_hidden_dim(PREROUTER_HIDDEN_DIM)
        .build()
        .template();
    let prerouter = ctx.compile(ID_PREROUTER, PREROUTER_ENTRY, &prerouter_tpl)?;

    Ok(MoeKernels {
        moe_router,
        fused_moe_router,
        router_gemv_logits,
        router_topk_group_select,
        softmax_topk,
        sort_by_expert,
        unsort,
        moe_combine,
        prerouter,
    })
}

/// Compiles the `gqa_decode_bf16` or `gqa_decode_fp8_e4m3` pipeline directly on `device` (`L139.D.2`).
pub(crate) fn compile_gqa_kv_precision_kernel(
    device: &dyn ComputeDevice,
    dtype: DType,
    is_fp8: bool,
) -> Result<Arc<dyn ComputeKernel>> {
    scalar_type(dtype)?;
    let (id, entry_point) = if is_fp8 {
        (ID_GQA_DECODE_FP8_E4M3, "gqa_decode_fp8_e4m3_kernel")
    } else {
        (ID_GQA_DECODE_BF16, "gqa_decode_bf16_kernel")
    };
    let sg = &device.caps().subgroup;
    let subgroup = sg.supports_basic && sg.supports_arithmetic;
    let tpl = shader::kv_precision_attn::Params::builder()
        .workgroup_size(KV_PRECISION_WORKGROUP_SIZE)
        .is_gqa(true)
        .is_fp8(is_fp8)
        .subgroup(subgroup)
        .build()
        .template();
    let spec =
        crate::embedded_spirv::resolve_kernel_spec(device, id, entry_point, Some(&tpl), None);
    device
        .compile(&spec)
        .map_err(|err| Error::Compute(format!("compile {id} failed: {err}")))
}

/// Pre-registered `OnceLock` slot for `(tile_m, group_size)` small-M variants (`L139.D.2`).
pub type SmallMVariantSlot = ((u32, u32), OnceLock<Arc<dyn ComputeKernel>>);

/// Pre-registered `OnceLock` slot for `u32`-keyed variants (`lora_down_batch` / `sample_reduce`, `L139.D.2`).
pub type U32VariantSlot = (u32, OnceLock<Arc<dyn ComputeKernel>>);

pub(super) type DynamicSmallMVariants = Mutex<Vec<((u32, u32), Arc<dyn ComputeKernel>)>>;
pub(super) type DynamicU32Variants = Mutex<Vec<(u32, Arc<dyn ComputeKernel>)>>;
pub(super) type SmallMCompileFn =
    fn(&dyn ComputeDevice, u32, u32) -> Result<Arc<dyn ComputeKernel>>;
pub(super) type U32CompileFn = fn(&dyn ComputeDevice, u32) -> Result<Arc<dyn ComputeKernel>>;

pub(super) type ParameterizedVariantTables = (
    Vec<SmallMVariantSlot>,
    Vec<SmallMVariantSlot>,
    Vec<U32VariantSlot>,
    Vec<U32VariantSlot>,
);

pub(super) fn build_parameterized_variant_tables(
    lora_down_batch: &Arc<dyn ComputeKernel>,
    sample_reduce: &Arc<dyn ComputeKernel>,
) -> ParameterizedVariantTables {
    let prewarm_tiles: [u32; 3] = [2, 4, 8];
    let prewarm_group_sizes: [u32; 3] = [32, 64, 128];
    let mut parameterized_qmm_small_m = Vec::with_capacity(9);
    let mut parameterized_gather_qmm_small_m = Vec::with_capacity(9);
    for &tile_m in &prewarm_tiles {
        for &group_size in &prewarm_group_sizes {
            parameterized_qmm_small_m.push(((tile_m, group_size), OnceLock::new()));
            parameterized_gather_qmm_small_m.push(((tile_m, group_size), OnceLock::new()));
        }
    }

    let prewarm_lora_ranks: [u32; 4] = [8, 16, 32, 64];
    let mut parameterized_lora_down_batch = Vec::with_capacity(4);
    for &rank in &prewarm_lora_ranks {
        let cell = if rank == 16 {
            OnceLock::from(Arc::clone(lora_down_batch))
        } else {
            OnceLock::new()
        };
        parameterized_lora_down_batch.push((rank, cell));
    }

    let prewarm_top_k: [u32; 3] = [4, 8, 16];
    let mut parameterized_sample_reduce = Vec::with_capacity(3);
    for &top_k in &prewarm_top_k {
        let cell = if top_k == 4 {
            OnceLock::from(Arc::clone(sample_reduce))
        } else {
            OnceLock::new()
        };
        parameterized_sample_reduce.push((top_k, cell));
    }

    (
        parameterized_qmm_small_m,
        parameterized_gather_qmm_small_m,
        parameterized_lora_down_batch,
        parameterized_sample_reduce,
    )
}

pub(super) fn resolve_small_m_variant(
    registry: &super::KernelRegistry,
    kernel_name: &'static str,
    base_lazy_id: KernelId,
    (tile_m, group_size): (u32, u32),
    table: &[SmallMVariantSlot],
    dynamic: &DynamicSmallMVariants,
    compile_fn: SmallMCompileFn,
) -> Result<Arc<dyn ComputeKernel>> {
    validate_small_m_variant_args(
        kernel_name,
        registry.has_kernel(kernel_name),
        tile_m,
        group_size,
    )?;
    for &((m, gs), ref cell) in table {
        if m == tile_m && gs == group_size {
            if let Some(k) = cell.get() {
                return Ok(Arc::clone(k));
            }
            let compiled = if tile_m == 8 && group_size == 32 {
                registry.try_get_lazy_pipeline(base_lazy_id)?
            } else {
                compile_fn(registry.device.as_ref(), tile_m, group_size)?
            };
            match cell.set(Arc::clone(&compiled)) {
                Ok(()) => {
                    if !(tile_m == 8 && group_size == 32) {
                        registry.lazy_compile_count.fetch_add(1, Ordering::AcqRel);
                    }
                }
                Err(_already_set) => {
                    tracing::debug!(
                        kernel_name,
                        tile_m,
                        group_size,
                        "small_m_variant OnceLock concurrently initialized"
                    );
                }
            }
            return Ok(compiled);
        }
    }
    let mut guard = match dynamic.lock() {
        Ok(guard) => guard,
        Err(poisoned) => {
            tracing::warn!(kernel_name, "recovering poisoned dynamic_small_m mutex");
            poisoned.into_inner()
        }
    };
    if let Some((_, existing)) = guard
        .iter()
        .find(|&&((m, gs), _)| m == tile_m && gs == group_size)
    {
        return Ok(Arc::clone(existing));
    }
    let compiled = compile_fn(registry.device.as_ref(), tile_m, group_size)?;
    guard.push(((tile_m, group_size), Arc::clone(&compiled)));
    drop(guard);
    registry.lazy_compile_count.fetch_add(1, Ordering::AcqRel);
    Ok(compiled)
}

pub(super) fn resolve_packed_small_m_variant(
    registry: &super::KernelRegistry,
    kernel_name: &'static str,
    (tile_m, group_size): (u32, u32),
    dynamic: &DynamicSmallMVariants,
    compile_fn: SmallMCompileFn,
) -> Result<Arc<dyn ComputeKernel>> {
    validate_small_m_variant_args(
        kernel_name,
        registry.has_kernel(kernel_name),
        tile_m,
        group_size,
    )?;
    let mut guard = match dynamic.lock() {
        Ok(guard) => guard,
        Err(poisoned) => {
            tracing::warn!(kernel_name, "recovering poisoned packed_small_m mutex");
            poisoned.into_inner()
        }
    };
    if let Some((_, existing)) = guard
        .iter()
        .find(|&&((m, gs), _)| m == tile_m && gs == group_size)
    {
        return Ok(Arc::clone(existing));
    }
    let compiled = compile_fn(registry.device.as_ref(), tile_m, group_size)?;
    guard.push(((tile_m, group_size), Arc::clone(&compiled)));
    drop(guard);
    registry.lazy_compile_count.fetch_add(1, Ordering::AcqRel);
    Ok(compiled)
}

pub(super) fn resolve_u32_variant(
    registry: &super::KernelRegistry,
    key: u32,
    table: &[U32VariantSlot],
    dynamic: &DynamicU32Variants,
    compile_fn: U32CompileFn,
) -> Result<Arc<dyn ComputeKernel>> {
    for &(table_key, ref cell) in table {
        if table_key == key {
            if let Some(k) = cell.get() {
                return Ok(Arc::clone(k));
            }
            let compiled = compile_fn(registry.device.as_ref(), key)?;
            match cell.set(Arc::clone(&compiled)) {
                Ok(()) => {
                    registry.lazy_compile_count.fetch_add(1, Ordering::AcqRel);
                }
                Err(_already_set) => {
                    tracing::debug!(key, "u32_variant OnceLock concurrently initialized");
                }
            }
            return Ok(compiled);
        }
    }
    let mut guard = match dynamic.lock() {
        Ok(guard) => guard,
        Err(poisoned) => {
            tracing::warn!(key, "recovering poisoned dynamic_u32_variant mutex");
            poisoned.into_inner()
        }
    };
    if let Some((_, existing)) = guard.iter().find(|&&(k_val, _)| k_val == key) {
        return Ok(Arc::clone(existing));
    }
    let compiled = compile_fn(registry.device.as_ref(), key)?;
    guard.push((key, Arc::clone(&compiled)));
    drop(guard);
    Ok(compiled)
}

pub use super::plan_table::CachedMatmulPlanTable;
pub(super) use super::plan_table::dispatch_matmul_plan_impl;

impl super::KernelRegistry {
    /// Lazily compiles and returns `kda_chunkwise_wy_kernel` (`ID_KDA_CHUNKWISE_WY`, `L110.C.1`).
    ///
    /// # Errors
    /// Returns [`Error::Compute`] if compilation fails on the device.
    pub fn kda_chunkwise_wy_kernel(&self) -> Result<&dyn ComputeKernel> {
        self.init_once_cell(
            &self.kda_chunkwise_wy,
            1,
            crate::kernels::kda::compile_kda_chunkwise_wy_kernel,
        )
        .map(|(k, _)| k.as_ref())
    }

    /// Lazily compiles and returns `kda_recurrent_step_batch_kernel` (`ID_KDA_RECURRENT_STEP_KERNEL`, `L110.C.1`).
    ///
    /// # Errors
    /// Returns [`Error::Compute`] if compilation fails on the device.
    pub fn kda_recurrent_step_batch_kernel(&self) -> Result<&dyn ComputeKernel> {
        self.init_once_cell(
            &self.kda_recurrent_step_batch,
            1,
            crate::kernels::kda::compile_kda_recurrent_step_batch_kernel,
        )
        .map(Arc::as_ref)
    }

    /// Lazily compiles and returns `(prefill_absorbed, kv_b_proj, prefill_expanded)` (`L110.B.1`).
    ///
    /// # Errors
    /// Returns [`Error::Compute`] if compilation fails on the device.
    pub fn mla_prefill_absorbed_kernels(
        &self,
    ) -> Result<(&dyn ComputeKernel, &dyn ComputeKernel, &dyn ComputeKernel)> {
        self.init_once_cell(
            &self.mla_prefill_absorbed,
            3,
            crate::kernels::mla::compile_mla_prefill_absorbed_kernels,
        )
        .map(|k| {
            (
                k.prefill_absorbed.as_ref(),
                k.kv_b_proj.as_ref(),
                k.prefill_expanded.as_ref(),
            )
        })
    }

    /// Lazily compiles and returns `mla_prefill_absorbed_q4_kernel` (`ID_MLA_PREFILL_ABSORBED_Q4`, `L180.A`).
    ///
    /// # Errors
    /// Returns [`Error::Compute`] if compilation fails on the device.
    pub fn mla_prefill_absorbed_q4_kernel(&self) -> Result<&dyn ComputeKernel> {
        self.init_once_cell(
            &self.mla_prefill_absorbed_q4,
            1,
            crate::kernels::mla_prefill_absorbed::compile_mla_prefill_absorbed_q4_kernel,
        )
        .map(Arc::as_ref)
    }

    /// Lazily compiles and returns `embed_gather_4bit_packed` (`ID_EMBED_GATHER_4BIT_PACKED`, `L180.A`).
    ///
    /// # Errors
    /// Returns [`Error::Compute`] if compilation fails on the device.
    pub fn embed_gather_4bit_packed_kernel(&self) -> Result<&dyn ComputeKernel> {
        let dtype = self.dtype;
        let dev = Arc::clone(&self.device);
        self.init_once_cell(&self.embed_gather_packed_slot, 1, move |_ctx| {
            crate::kernels::embed_gather::get_or_compile_embed_gather_4bit_packed_kernel(
                &dev, dtype,
            )
        })
        .map(Arc::as_ref)
    }

    /// Returns the already-initialized `embed_gather_4bit_packed` kernel if compiled.
    #[must_use]
    pub fn embed_gather_4bit_packed_cached(&self) -> Option<&Arc<dyn ComputeKernel>> {
        self.embed_gather_packed_slot.get()
    }

    /// Lazily compiles and returns `mmq_4bit_packed` (`ID_MMQ_PACKED`, `PACKED_SB = true`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidDType`] or [`Error::Compute`] if compilation fails on the device.
    pub fn mmq_4bit_packed_kernel(&self) -> Result<&Arc<dyn ComputeKernel>> {
        let dtype = self.dtype;
        let shared_dev = Arc::clone(&self.device);
        self.init_once_cell(&self.mmq_4bit_packed_slot, 1, move |_ctx| {
            let norm_dev = ShaderNormalizingDevice(shared_dev);
            crate::kernels::qgemm::compile_mmq_packed_kernel(&norm_dev, dtype, false)
        })
    }

    /// Lazily compiles and returns `mmq_4bit_packed_bias` (`ID_MMQ_PACKED_BIAS`, `PACKED_SB = true`,
    /// `WITH_BIAS = true`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidDType`] or [`Error::Compute`] if compilation fails on the device.
    pub fn mmq_4bit_packed_bias_kernel(&self) -> Result<&Arc<dyn ComputeKernel>> {
        let dtype = self.dtype;
        let shared_dev = Arc::clone(&self.device);
        self.init_once_cell(&self.mmq_4bit_packed_bias_slot, 1, move |_ctx| {
            let norm_dev = ShaderNormalizingDevice(shared_dev);
            crate::kernels::qgemm::compile_mmq_packed_kernel(&norm_dev, dtype, true)
        })
    }
}
