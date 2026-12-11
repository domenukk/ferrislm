//! Internal pipeline builder helpers for [`super::KernelRegistry`].

use std::sync::{Arc, atomic::AtomicUsize};

use flm_common::{DType, Error, Result};
use gpu_compute::{
    device::ComputeDevice,
    kernel::{ComputeKernel, KernelId, KernelSpec},
    provider::{KernelProviderRegistry, ProviderId},
};

use super::{
    ERR_DTYPE_UNSUPPORTED,
    lazy::{LazyComputeKernel, build_multimodal_kernels, build_mxfp4_fp8_kernels},
};
use crate::{
    kernels::{
        AFFINE8_DEQUANT_WORKGROUP_SIZE, AFFINE8_QUANTIZE_WORKGROUP_SIZE, CONV_WORKGROUP_SIZE,
        DEQUANT_AFFINE8_ENTRY, DEQUANT_WORKGROUP_SIZE, ELEMENTWISE_WORKGROUP_SIZE,
        EMBED_GATHER_WORKGROUP_SIZE, GEMM_F32_ENTRY, GEMM_F32_TILE_K, GEMM_F32_TILE_M,
        GEMM_F32_TILE_N, GEMM_TILE_K, GEMM_TILE_M, GEMM_TILE_N, GQA_ATTENTION_WORKGROUP_SIZE,
        ID_ADD, ID_ARGMAX, ID_ARGMAX_MASKED, ID_CLIP_NAN_GUARD, ID_CLIP_NAN_GUARD_INPLACE,
        ID_DEQUANT_4BIT, ID_DEQUANT_AFFINE8, ID_EMBED_GATHER_4BIT, ID_EMBED_LOOKUP_4BIT,
        ID_GATE_HEAD, ID_GATHER_QMV_4BIT, ID_GELU_ERF, ID_GELU_TANH, ID_GEMM, ID_GEMM_BIAS,
        ID_GEMM_F32, ID_GEMV_LORA_A, ID_GEMV_LORA_B_ADD, ID_GQA_DECODE, ID_GQA_PREFILL,
        ID_KDA_CHUNK, ID_KDA_GATING, ID_KDA_NORM_QK, ID_KDA_RECURRENT, ID_LAYERNORM, ID_MLA_DECODE,
        ID_MLA_PREFILL, ID_MROPE_INTERLEAVED, ID_MROPE_NEOX, ID_MROPE_POSITIONS, ID_QMV_4BIT,
        ID_QMV_4BIT_BIAS, ID_QMV_AFFINE8, ID_QMV_AFFINE8_BIAS, ID_QUANTIZE_AFFINE4,
        ID_QUANTIZE_AFFINE8, ID_REPETITION_PENALTY, ID_RMSNORM, ID_RMSNORM_GATED, ID_RMSNORM_GEMMA,
        ID_RMSNORM_INPLACE, ID_RMSNORM_QMV, ID_ROPE_INTERLEAVED, ID_ROPE_NEOX,
        ID_SHORT_CONV1D_DECODE, ID_SHORT_CONV1D_PREFILL, ID_SILU, ID_SWIGLU, ID_SWIGLU_DOWN_PROJ,
        KDA_WORKGROUP_SIZE, MLA_WORKGROUP_SIZE, NORM_WORKGROUP_SIZE, QMV_AFFINE8_ENTRY,
        QUANTIZE_AFFINE4_ENTRY, QUANTIZE_AFFINE8_ENTRY, QUANTIZE_WORKGROUP_SIZE,
        RMSNORM_QMV_WORKGROUP_SIZE, ROPE_MODE_LINEAR, ROPE_MODE_MROPE, ROPE_WORKGROUP_SIZE,
        SWIGLU_WORKGROUP_SIZE,
        kv_precision::{
            ID_GQA_DECODE_BF16, ID_GQA_DECODE_FP8_E4M3, ID_MLA_DECODE_BF16, ID_MLA_DECODE_FP8_E4M3,
            KV_PRECISION_WORKGROUP_SIZE,
        },
        mrope_positions::{MROPE_POSITIONS_ENTRY, MROPE_POSITIONS_WORKGROUP_SIZE},
        rope::{MROPE_WORKGROUP_SIZE, ROPE_INTERLEAVED_ENTRY, ROPE_NEOX_ENTRY},
    },
    shader,
};

/// Maps the runtime [`DType`] onto the shared generated [`shader::Scalar`] domain enum.
pub(super) fn scalar_type(dtype: DType) -> Result<shader::Scalar> {
    match dtype {
        DType::F32 => Ok(shader::Scalar::F32),
        DType::F16 => Ok(shader::Scalar::F16),
        other => Err(Error::InvalidDType(format!(
            "{ERR_DTYPE_UNSUPPORTED}: {other}"
        ))),
    }
}

const ERR_SIZE_EXCEEDS_U32: &str = "model constant does not fit in a WGSL u32";
const ERR_MAGNITUDE_EXCEEDS_F32: &str = "model constant does not fit in a WGSL f32";

pub(super) const fn wgsl_u32(value: usize) -> u32 {
    assert!(value <= u32::MAX as usize, "{}", ERR_SIZE_EXCEEDS_U32);
    let [b0, b1, b2, b3, ..] = value.to_le_bytes();
    u32::from_le_bytes([b0, b1, b2, b3])
}

const fn wgsl_f32(value: f64) -> f32 {
    assert!(
        value >= -(f32::MAX as f64) && value <= f32::MAX as f64,
        "{}",
        ERR_MAGNITUDE_EXCEEDS_F32
    );
    // NOLINT: the assertion above proves the magnitude is representable
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the assertion above proves the magnitude is representable"
    )]
    let narrowed = value as f32;
    narrowed
}

/// Shader-side `u32` mirrors of the host model constants, narrowed once at compile time.
const QUANT_GROUP_SIZE: u32 = wgsl_u32(crate::kernels::qgemm::QUANT_GROUP_SIZE);
const WORDS_PER_GROUP: u32 = wgsl_u32(flm_quant::WORDS_PER_GROUP);
const NIBBLES_PER_WORD: u32 = wgsl_u32(flm_quant::NIBBLES_PER_U32);
const BYTES_PER_WORD: u32 = wgsl_u32(flm_quant::BYTES_PER_U32);
const AFFINE8_WORDS_PER_GROUP: u32 = wgsl_u32(flm_quant::AFFINE8_WORDS_PER_GROUP);
const ROTARY_DIM: u32 = wgsl_u32(crate::kernels::rope::ROTARY_DIM);
const MROPE_ROTARY_DIM: u32 = wgsl_u32(crate::kernels::rope::MROPE_ROTARY_DIM);
const ROPE_THETA: f32 = wgsl_f32(crate::kernels::rope::ROPE_THETA);
const MLA_NUM_HEADS: u32 = wgsl_u32(crate::kernels::mla::MLA_NUM_HEADS);
const MLA_QK_HEAD_DIM: u32 = wgsl_u32(crate::kernels::mla::MLA_QK_HEAD_DIM);
const MLA_QK_NOPE_DIM: u32 = wgsl_u32(crate::kernels::mla::MLA_QK_NOPE_DIM);
const MLA_QK_ROPE_DIM: u32 = wgsl_u32(crate::kernels::mla::MLA_QK_ROPE_DIM);
const MLA_V_HEAD_DIM: u32 = wgsl_u32(crate::kernels::mla::MLA_V_HEAD_DIM);
const MLA_KV_LORA_RANK: u32 = wgsl_u32(crate::kernels::mla::MLA_KV_LORA_RANK);
const MLA_LATENT_CACHE_DIM: u32 = wgsl_u32(crate::kernels::mla::MLA_LATENT_CACHE_DIM);
const SHORT_CONV_KERNEL_SIZE: u32 = wgsl_u32(crate::kernels::conv::SHORT_CONV_KERNEL_SIZE);
const SHORT_CONV_STATE_LEN: u32 = wgsl_u32(crate::kernels::conv::SHORT_CONV_STATE_LEN);
const DEFAULT_FUSED_LORA_RANK: u32 = wgsl_u32(crate::kernels::DEFAULT_FUSED_LORA_RANK);

/// Kernel entry point names.
const SILU_ENTRY: &str = "silu_kernel";
const ADD_ENTRY: &str = "add_kernel";
const GELU_ERF_ENTRY: &str = "gelu_erf_kernel";
const GELU_TANH_ENTRY: &str = "gelu_tanh_kernel";
const CLIP_NAN_GUARD_ENTRY: &str = "clip_nan_guard_kernel";
const CLIP_NAN_GUARD_INPLACE_ENTRY: &str = "clip_nan_guard_inplace_kernel";
const SWIGLU_ENTRY: &str = "swiglu_kernel";
const RMSNORM_ENTRY: &str = "rmsnorm_kernel";
const RMSNORM_INPLACE_ENTRY: &str = "rmsnorm_inplace_kernel";
const RMSNORM_GATED_ENTRY: &str = "rmsnorm_gated_kernel";
const LAYERNORM_ENTRY: &str = "layernorm_kernel";
const QMV_4BIT_ENTRY: &str = "qmv_4bit_kernel";
const GATHER_QMV_4BIT_ENTRY: &str = "gather_qmv_4bit_kernel";
const DEQUANT_4BIT_ENTRY: &str = "dequant_4bit_kernel";
const EMBED_LOOKUP_4BIT_ENTRY: &str = "embed_lookup_4bit_kernel";
const EMBED_GATHER_4BIT_ENTRY: &str = "embed_gather_4bit_kernel";
const RMSNORM_QMV_ENTRY: &str = "rmsnorm_qmv_kernel";
const SWIGLU_DOWN_PROJ_ENTRY: &str = "swiglu_down_proj_kernel";
const GEMM_4BIT_ENTRY: &str = "gemm_4bit_kernel";
const KDA_RECURRENT_ENTRY: &str = "kda_recurrent_kernel";
const KDA_CHUNK_ENTRY: &str = "kda_chunk_kernel";
const MLA_DECODE_ENTRY: &str = "mla_decode_kernel";
const MLA_PREFILL_ENTRY: &str = "mla_prefill_kernel";
const GQA_DECODE_ENTRY: &str = "gqa_decode_kernel";
const GQA_PREFILL_ENTRY: &str = "gqa_prefill_kernel";
const SHORT_CONV1D_DECODE_ENTRY: &str = "short_conv1d_decode_kernel";
const SHORT_CONV1D_PREFILL_ENTRY: &str = "short_conv1d_prefill_kernel";
const ARGMAX_ENTRY: &str = "argmax_kernel";
const REPETITION_PENALTY_ENTRY: &str = "repetition_penalty_kernel";
const GATE_HEAD_ENTRY: &str = "gate_head_kernel";
const KDA_NORM_QK_ENTRY: &str = "kda_norm_qk_kernel";
const KDA_GATING_ENTRY: &str = "kda_gating_kernel";
const GEMV_LORA_A_ENTRY: &str = "gemv_lora_a_kernel";
const GEMV_LORA_B_ADD_ENTRY: &str = "gemv_lora_b_add_kernel";

pub(super) struct KernelBuildContext<'a> {
    pub(super) device: &'a dyn ComputeDevice,
    pub(super) shared_device: Arc<dyn ComputeDevice>,
    pub(super) dtype: DType,
    pub(super) providers: &'a KernelProviderRegistry,
    pub(super) active_providers: &'a mut Vec<ProviderId>,
    pub(super) lazy_compile_count: Arc<AtomicUsize>,
    pub(super) lazy_pipelines: &'a mut Vec<Arc<LazyComputeKernel>>,
}

use crate::embedded_spirv::lookup_embedded_for_template;

impl KernelBuildContext<'_> {
    pub(super) fn compile(
        &mut self,
        id: KernelId,
        entry_point: &'static str,
        template: &gpu_compute::Template,
    ) -> Result<Arc<dyn ComputeKernel>> {
        let spec = if self.device.supports_spirv()
            && let Some(spv) = lookup_embedded_for_template(id.as_str(), entry_point, template)
        {
            KernelSpec::from_spirv(id, spv.words, spv.bindings, spv.workgroup_size)
                .with_entry_point(spv.entry_point)
                .with_push_constant_size(spv.push_constant_size)
        } else {
            tracing::debug!("COMPILE MISS: id={} entry={}", id.as_str(), entry_point);
            KernelSpec::new(id, "")
                .with_entry_point(entry_point)
                .with_template(template)
        };
        let wgsl_kernel = self.device.compile(&spec)?;

        if let Some(provider) = self.providers.find_provider(id, self.device.caps()) {
            match provider.compile(id, &spec) {
                Ok(custom_kernel) => {
                    let pid = provider.id();
                    if !self.active_providers.contains(&pid) {
                        self.active_providers.push(pid);
                    }
                    return Ok(custom_kernel);
                }
                Err(err) => {
                    let pid = provider.id();
                    self.active_providers.retain(|&active_id| active_id != pid);
                    tracing::warn!(
                        kernel = %id,
                        provider = %pid,
                        error = %err,
                        "Kernel provider compilation failed; falling back to WGSL implementation"
                    );
                    return Ok(wgsl_kernel);
                }
            }
        }
        Ok(wgsl_kernel)
    }

    pub(super) fn compile_lazy(
        &mut self,
        id: KernelId,
        entry_point: &'static str,
        workgroup_size_hint: [u32; 3],
        template: &gpu_compute::Template,
    ) -> Result<Arc<dyn ComputeKernel>> {
        if self
            .providers
            .find_provider(id, self.device.caps())
            .is_some()
        {
            return self.compile(id, entry_point, template);
        }
        let expanded = template.expand().map_err(|err| {
            Error::Compute(format!("failed to expand WGSL template for {id}: {err}"))
        })?;
        let dev = Arc::clone(&self.shared_device);
        let embedded = if dev.supports_spirv() {
            lookup_embedded_for_template(id.as_str(), entry_point, template)
        } else {
            None
        };
        let lazy = Arc::new(LazyComputeKernel::new(
            id,
            workgroup_size_hint,
            Arc::clone(&self.lazy_compile_count),
            move || {
                let spec = if let Some(spv) = embedded {
                    KernelSpec::from_spirv(id, spv.words, spv.bindings, spv.workgroup_size)
                        .with_entry_point(entry_point)
                        .with_push_constant_size(spv.push_constant_size)
                } else {
                    KernelSpec::new(id, &expanded).with_entry_point(entry_point)
                };
                dev.compile(&spec)
                    .map_err(|err| Error::Compute(format!("compile {id} failed: {err}")))
            },
        ));
        self.lazy_pipelines.push(Arc::clone(&lazy));
        Ok(lazy)
    }

    pub(super) fn register_lazy_fn<F>(
        &mut self,
        id: KernelId,
        workgroup_size_hint: [u32; 3],
        compile_fn: F,
    ) -> Arc<dyn ComputeKernel>
    where
        F: Fn() -> Result<Arc<dyn ComputeKernel>> + Send + Sync + 'static,
    {
        let lazy = Arc::new(LazyComputeKernel::new(
            id,
            workgroup_size_hint,
            Arc::clone(&self.lazy_compile_count),
            compile_fn,
        ));
        self.lazy_pipelines.push(Arc::clone(&lazy));
        lazy
    }
}

#[derive(Debug)]
pub(super) struct ActivationKernels {
    pub(super) silu: Arc<dyn ComputeKernel>,
    pub(super) gelu_erf: Arc<dyn ComputeKernel>,
    pub(super) gelu_tanh: Arc<dyn ComputeKernel>,
    pub(super) clip_nan_guard: Arc<dyn ComputeKernel>,
    pub(super) clip_nan_guard_inplace: Arc<dyn ComputeKernel>,
    pub(super) swiglu: Arc<dyn ComputeKernel>,
    pub(super) rmsnorm: Arc<dyn ComputeKernel>,
    pub(super) rmsnorm_inplace: Arc<dyn ComputeKernel>,
    pub(super) rmsnorm_gemma: Arc<dyn ComputeKernel>,
    pub(super) rmsnorm_gated: Arc<dyn ComputeKernel>,
    pub(super) layernorm: Arc<dyn ComputeKernel>,
    pub(super) gate_head: Arc<dyn ComputeKernel>,
    pub(super) add: Arc<dyn ComputeKernel>,
}

pub(super) fn build_activation_kernels(
    ctx: &mut KernelBuildContext<'_>,
) -> Result<ActivationKernels> {
    let elem_wg = [ELEMENTWISE_WORKGROUP_SIZE, 1, 1];
    let elementwise_params = shader::elementwise::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .workgroup_size(ELEMENTWISE_WORKGROUP_SIZE)
        .clip_nan_guard(false)
        .in_place(false)
        .build();
    let elementwise_tpl = elementwise_params.template();
    let silu = ctx.compile(ID_SILU, SILU_ENTRY, &elementwise_tpl)?;
    let add = ctx.compile(ID_ADD, ADD_ENTRY, &elementwise_tpl)?;
    let gelu_erf = ctx.compile_lazy(ID_GELU_ERF, GELU_ERF_ENTRY, elem_wg, &elementwise_tpl)?;
    let gelu_tanh = ctx.compile_lazy(ID_GELU_TANH, GELU_TANH_ENTRY, elem_wg, &elementwise_tpl)?;
    let clip_tpl = shader::elementwise::Params {
        clip_nan_guard: true,
        ..elementwise_params
    }
    .template();
    let clip_nan_guard = ctx.compile(ID_CLIP_NAN_GUARD, CLIP_NAN_GUARD_ENTRY, &clip_tpl)?;
    let clip_inplace_tpl = shader::elementwise::Params {
        clip_nan_guard: true,
        in_place: true,
        ..elementwise_params
    }
    .template();
    let clip_nan_guard_inplace = ctx.compile(
        ID_CLIP_NAN_GUARD_INPLACE,
        CLIP_NAN_GUARD_INPLACE_ENTRY,
        &clip_inplace_tpl,
    )?;
    let gate_head = ctx.compile(ID_GATE_HEAD, GATE_HEAD_ENTRY, &elementwise_tpl)?;

    let swiglu_tpl = shader::swiglu::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .workgroup_size(SWIGLU_WORKGROUP_SIZE)
        .build()
        .template();
    let swiglu = ctx.compile(ID_SWIGLU, SWIGLU_ENTRY, &swiglu_tpl)?;

    let subgroup =
        ctx.device.caps().subgroup.supports_basic && ctx.device.caps().subgroup.supports_arithmetic;

    let norm_params = shader::norm::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .workgroup_size(NORM_WORKGROUP_SIZE)
        .subgroup(subgroup)
        .one_plus_weight(false)
        .layernorm(false)
        .in_place(false)
        .build();
    let norm_tpl = norm_params.template();
    let rmsnorm = ctx.compile(ID_RMSNORM, RMSNORM_ENTRY, &norm_tpl)?;

    let norm_inplace_tpl = shader::norm::Params {
        in_place: true,
        ..norm_params
    }
    .template();
    let rmsnorm_inplace =
        ctx.compile(ID_RMSNORM_INPLACE, RMSNORM_INPLACE_ENTRY, &norm_inplace_tpl)?;

    let norm_gemma_tpl = shader::norm::Params {
        one_plus_weight: true,
        ..norm_params
    }
    .template();
    let rmsnorm_gemma = ctx.compile(ID_RMSNORM_GEMMA, RMSNORM_ENTRY, &norm_gemma_tpl)?;

    let layernorm_tpl = shader::norm::Params {
        layernorm: true,
        ..norm_params
    }
    .template();
    let layernorm = ctx.compile(ID_LAYERNORM, LAYERNORM_ENTRY, &layernorm_tpl)?;

    let norm_gated_tpl = shader::norm_gated::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .workgroup_size(NORM_WORKGROUP_SIZE)
        .subgroup(subgroup)
        .build()
        .template();
    let rmsnorm_gated = ctx.compile(ID_RMSNORM_GATED, RMSNORM_GATED_ENTRY, &norm_gated_tpl)?;

    Ok(ActivationKernels {
        silu,
        gelu_erf,
        gelu_tanh,
        clip_nan_guard,
        clip_nan_guard_inplace,
        swiglu,
        rmsnorm,
        rmsnorm_inplace,
        rmsnorm_gemma,
        rmsnorm_gated,
        layernorm,
        gate_head,
        add,
    })
}

#[derive(Debug)]
pub(super) struct QuantKernels {
    pub(super) qmv: Arc<dyn ComputeKernel>,
    pub(super) qmv_bias: Arc<dyn ComputeKernel>,
    pub(super) gather_qmv: Arc<dyn ComputeKernel>,
    pub(super) dequant: Arc<dyn ComputeKernel>,
    pub(super) quantize_affine4: Arc<dyn ComputeKernel>,
    pub(super) quantize_affine8: Arc<dyn ComputeKernel>,
    pub(super) dequant_affine8: Arc<dyn ComputeKernel>,
    pub(super) qmv_affine8: Arc<dyn ComputeKernel>,
    pub(super) qmv_affine8_bias: Arc<dyn ComputeKernel>,
    pub(super) dequant_mxfp4: Arc<dyn ComputeKernel>,
    pub(super) qmv_mxfp4: Arc<dyn ComputeKernel>,
    pub(super) dequant_fp8_e4m3: Arc<dyn ComputeKernel>,
    pub(super) qmv_fp8_e4m3: Arc<dyn ComputeKernel>,
    pub(super) embed_lookup: Arc<dyn ComputeKernel>,
    pub(super) embed_gather: Arc<dyn ComputeKernel>,
    pub(super) rmsnorm_qmv: Arc<dyn ComputeKernel>,
    pub(super) swiglu_down_proj: Arc<dyn ComputeKernel>,
    pub(super) gemv_lora_a: Arc<dyn ComputeKernel>,
    pub(super) gemv_lora_b_add: Arc<dyn ComputeKernel>,
    pub(super) gemm: Arc<dyn ComputeKernel>,
    pub(super) gemm_bias: Arc<dyn ComputeKernel>,
    pub(super) gemm_f32: Arc<dyn ComputeKernel>,
    pub(super) image_patchify_bicubic: Arc<dyn ComputeKernel>,
    pub(super) image_patchify_bilinear: Arc<dyn ComputeKernel>,
    pub(super) image_patchify_video_bicubic: Arc<dyn ComputeKernel>,
    pub(super) pixel_unshuffle: Arc<dyn ComputeKernel>,
    pub(super) pixel_unshuffle_mean: Arc<dyn ComputeKernel>,
    pub(super) scatter_rows: Arc<dyn ComputeKernel>,
    pub(super) stft_mel: Arc<dyn ComputeKernel>,
}

fn build_lora_kernels(
    ctx: &mut KernelBuildContext<'_>,
) -> Result<(Arc<dyn ComputeKernel>, Arc<dyn ComputeKernel>)> {
    let template = shader::gemv_lora::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .workgroup_size(crate::kernels::gemv_lora::LORA_WORKGROUP_SIZE)
        .build()
        .template();
    let gemv_lora_a = ctx.compile(ID_GEMV_LORA_A, GEMV_LORA_A_ENTRY, &template)?;
    let gemv_lora_b_add = ctx.compile(ID_GEMV_LORA_B_ADD, GEMV_LORA_B_ADD_ENTRY, &template)?;
    Ok((gemv_lora_a, gemv_lora_b_add))
}

pub(super) type Affine8Kernels = (
    Arc<dyn ComputeKernel>,
    Arc<dyn ComputeKernel>,
    Arc<dyn ComputeKernel>,
    Arc<dyn ComputeKernel>,
);

pub(super) type MultimodalKernels = (
    Arc<dyn ComputeKernel>,
    Arc<dyn ComputeKernel>,
    Arc<dyn ComputeKernel>,
    Arc<dyn ComputeKernel>,
    Arc<dyn ComputeKernel>,
    Arc<dyn ComputeKernel>,
    Arc<dyn ComputeKernel>,
);

fn build_affine8_kernels(
    ctx: &mut KernelBuildContext<'_>,
    sg_size: u32,
    subgroup: bool,
) -> Result<Affine8Kernels> {
    let quant_tpl = shader::qmv_affine8::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .workgroup_size(AFFINE8_QUANTIZE_WORKGROUP_SIZE)
        .bytes_per_word(BYTES_PER_WORD)
        .quant_group_size(QUANT_GROUP_SIZE)
        .words_per_group(AFFINE8_WORDS_PER_GROUP)
        .subgroup(false)
        .with_bias(false)
        .quantize(true)
        .dequant(false)
        .build()
        .template();
    let quantize_affine8 = ctx.compile(ID_QUANTIZE_AFFINE8, QUANTIZE_AFFINE8_ENTRY, &quant_tpl)?;

    let dequant_tpl = shader::qmv_affine8::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .workgroup_size(AFFINE8_DEQUANT_WORKGROUP_SIZE)
        .bytes_per_word(BYTES_PER_WORD)
        .quant_group_size(QUANT_GROUP_SIZE)
        .words_per_group(AFFINE8_WORDS_PER_GROUP)
        .subgroup(false)
        .with_bias(false)
        .quantize(false)
        .dequant(true)
        .build()
        .template();
    let dequant_affine8 = ctx.compile_lazy(
        ID_DEQUANT_AFFINE8,
        DEQUANT_AFFINE8_ENTRY,
        [AFFINE8_DEQUANT_WORKGROUP_SIZE, 1, 1],
        &dequant_tpl,
    )?;

    let qmv_base = shader::qmv_affine8::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .workgroup_size(sg_size)
        .bytes_per_word(BYTES_PER_WORD)
        .quant_group_size(QUANT_GROUP_SIZE)
        .words_per_group(AFFINE8_WORDS_PER_GROUP)
        .subgroup(subgroup)
        .with_bias(false)
        .quantize(false)
        .dequant(false)
        .build();
    let qmv_tpl = qmv_base.template();
    let qmv_wg = [sg_size, 1, 1];
    let qmv_affine8 = ctx.compile_lazy(ID_QMV_AFFINE8, QMV_AFFINE8_ENTRY, qmv_wg, &qmv_tpl)?;

    let qmv_bias_tpl = shader::qmv_affine8::Params {
        with_bias: true,
        ..qmv_base
    }
    .template();
    let qmv_affine8_bias = ctx.compile_lazy(
        ID_QMV_AFFINE8_BIAS,
        QMV_AFFINE8_ENTRY,
        qmv_wg,
        &qmv_bias_tpl,
    )?;

    Ok((
        quantize_affine8,
        dequant_affine8,
        qmv_affine8,
        qmv_affine8_bias,
    ))
}

pub(super) fn build_quant_kernels(ctx: &mut KernelBuildContext<'_>) -> Result<QuantKernels> {
    const MIN_QMV_WORKGROUP_SIZE: u32 = 16;
    const FALLBACK_QMV_WORKGROUP_SIZE: u32 = 64;
    const MAX_QMV_WORKGROUP_SIZE: u32 = 128;
    const MULTI_ROW_SUBGROUP_SIZE: u32 = 32;
    let caps = ctx.device.caps();
    let eff_sg = caps.effective_subgroup_size();
    let sg_size = if eff_sg >= MIN_QMV_WORKGROUP_SIZE {
        eff_sg.clamp(MIN_QMV_WORKGROUP_SIZE, MAX_QMV_WORKGROUP_SIZE)
    } else {
        FALLBACK_QMV_WORKGROUP_SIZE
    };
    let subgroup = caps.subgroup.supports_basic && caps.subgroup.supports_arithmetic;

    let multi_row_wg = if subgroup && eff_sg == MULTI_ROW_SUBGROUP_SIZE && ctx.dtype == DType::F32 {
        crate::kernels::qgemm::MULTI_ROW_PACK_WORKGROUP_SIZE
    } else {
        sg_size
    };

    let qmv_params = shader::qmv::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .workgroup_size(multi_row_wg)
        .quant_group_size(QUANT_GROUP_SIZE)
        .words_per_group(WORDS_PER_GROUP)
        .nibbles_per_word(NIBBLES_PER_WORD)
        .subgroup(subgroup)
        .with_bias(false)
        .enable_lora_epilogue(false)
        .lora_rank(DEFAULT_FUSED_LORA_RANK)
        .use_q8_1_activation(false)
        .has_packed_dot4(false)
        .use_texel_buffer(false)
        .build();
    let qmv_tpl = qmv_params.template();
    let qmv = ctx.compile(ID_QMV_4BIT, QMV_4BIT_ENTRY, &qmv_tpl)?;

    let qmv_bias_tpl = shader::qmv::Params {
        workgroup_size: sg_size,
        with_bias: true,
        ..qmv_params
    }
    .template();
    let qmv_bias = ctx.compile(ID_QMV_4BIT_BIAS, QMV_4BIT_ENTRY, &qmv_bias_tpl)?;

    let gather_qmv_tpl = shader::gather_qmv::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .workgroup_size(sg_size)
        .quant_group_size(QUANT_GROUP_SIZE)
        .words_per_group(WORDS_PER_GROUP)
        .nibbles_per_word(NIBBLES_PER_WORD)
        .subgroup(subgroup)
        .build()
        .template();
    let gather_qmv = ctx.compile(ID_GATHER_QMV_4BIT, GATHER_QMV_4BIT_ENTRY, &gather_qmv_tpl)?;

    let dequant_tpl = shader::dequant::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .workgroup_size(DEQUANT_WORKGROUP_SIZE)
        .quant_group_size(QUANT_GROUP_SIZE)
        .nibbles_per_word(NIBBLES_PER_WORD)
        .build()
        .template();
    let dequant = ctx.compile_lazy(
        ID_DEQUANT_4BIT,
        DEQUANT_4BIT_ENTRY,
        [DEQUANT_WORKGROUP_SIZE, 1, 1],
        &dequant_tpl,
    )?;
    let embed_lookup = ctx.compile(ID_EMBED_LOOKUP_4BIT, EMBED_LOOKUP_4BIT_ENTRY, &dequant_tpl)?;

    let quantize_tpl = shader::quantize::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .workgroup_size(QUANTIZE_WORKGROUP_SIZE)
        .quant_group_size(QUANT_GROUP_SIZE)
        .words_per_group(WORDS_PER_GROUP)
        .nibbles_per_word(NIBBLES_PER_WORD)
        .build()
        .template();
    let quantize_affine4 = ctx.compile_lazy(
        ID_QUANTIZE_AFFINE4,
        QUANTIZE_AFFINE4_ENTRY,
        [QUANTIZE_WORKGROUP_SIZE, 1, 1],
        &quantize_tpl,
    )?;

    let (quantize_affine8, dequant_affine8, qmv_affine8, qmv_affine8_bias) =
        build_affine8_kernels(ctx, sg_size, subgroup)?;
    let (dequant_mxfp4, qmv_mxfp4, dequant_fp8_e4m3, qmv_fp8_e4m3) = build_mxfp4_fp8_kernels(ctx)?;

    let embed_gather_tpl = shader::embed_gather::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .workgroup_size(EMBED_GATHER_WORKGROUP_SIZE)
        .quant_group_size(QUANT_GROUP_SIZE)
        .nibbles_per_word(NIBBLES_PER_WORD)
        .build()
        .template();
    let embed_gather = ctx.compile(
        ID_EMBED_GATHER_4BIT,
        EMBED_GATHER_4BIT_ENTRY,
        &embed_gather_tpl,
    )?;

    let rmsnorm_qmv_wg = if subgroup {
        multi_row_wg
    } else {
        RMSNORM_QMV_WORKGROUP_SIZE
    };
    let rmsnorm_qmv_tpl = shader::rmsnorm_qmv::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .workgroup_size(rmsnorm_qmv_wg)
        .quant_group_size(QUANT_GROUP_SIZE)
        .words_per_group(WORDS_PER_GROUP)
        .nibbles_per_word(NIBBLES_PER_WORD)
        .subgroup(subgroup)
        .enable_lora_epilogue(false)
        .lora_rank(DEFAULT_FUSED_LORA_RANK)
        .build()
        .template();
    let rmsnorm_qmv = ctx.compile(ID_RMSNORM_QMV, RMSNORM_QMV_ENTRY, &rmsnorm_qmv_tpl)?;

    let swiglu_down_proj_tpl = shader::swiglu_down_proj::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .workgroup_size(multi_row_wg)
        .quant_group_size(QUANT_GROUP_SIZE)
        .words_per_group(WORDS_PER_GROUP)
        .nibbles_per_word(NIBBLES_PER_WORD)
        .subgroup(subgroup)
        .build()
        .template();
    let swiglu_down_proj = ctx.compile(
        ID_SWIGLU_DOWN_PROJ,
        SWIGLU_DOWN_PROJ_ENTRY,
        &swiglu_down_proj_tpl,
    )?;

    let (gemv_lora_a, gemv_lora_b_add) = build_lora_kernels(ctx)?;

    let gemm_params = shader::gemm::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .tile_m(GEMM_TILE_M)
        .tile_n(GEMM_TILE_N)
        .tile_k(GEMM_TILE_K)
        .quant_group_size(QUANT_GROUP_SIZE)
        .nibbles_per_word(NIBBLES_PER_WORD)
        .with_bias(false)
        .build();
    let gemm_tpl = gemm_params.template();
    let gemm = ctx.compile(ID_GEMM, GEMM_4BIT_ENTRY, &gemm_tpl)?;

    let gemm_bias_tpl = shader::gemm::Params {
        with_bias: true,
        ..gemm_params
    }
    .template();
    let gemm_bias = ctx.compile(ID_GEMM_BIAS, GEMM_4BIT_ENTRY, &gemm_bias_tpl)?;

    let gemm_f32_tpl = shader::gemm_f32::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .tile_m(GEMM_F32_TILE_M)
        .tile_n(GEMM_F32_TILE_N)
        .tile_k(GEMM_F32_TILE_K)
        .build()
        .template();
    let gemm_f32 = ctx.compile_lazy(
        ID_GEMM_F32,
        GEMM_F32_ENTRY,
        [GEMM_F32_TILE_N, GEMM_F32_TILE_M, 1],
        &gemm_f32_tpl,
    )?;

    let (
        image_patchify_bicubic,
        image_patchify_bilinear,
        image_patchify_video_bicubic,
        pixel_unshuffle,
        pixel_unshuffle_mean,
        scatter_rows,
        stft_mel,
    ) = build_multimodal_kernels(ctx)?;

    Ok(QuantKernels {
        qmv,
        qmv_bias,
        gather_qmv,
        dequant,
        quantize_affine4,
        quantize_affine8,
        dequant_affine8,
        qmv_affine8,
        qmv_affine8_bias,
        dequant_mxfp4,
        qmv_mxfp4,
        dequant_fp8_e4m3,
        qmv_fp8_e4m3,
        embed_lookup,
        embed_gather,
        rmsnorm_qmv,
        swiglu_down_proj,
        gemv_lora_a,
        gemv_lora_b_add,
        gemm,
        gemm_bias,
        gemm_f32,
        image_patchify_bicubic,
        image_patchify_bilinear,
        image_patchify_video_bicubic,
        pixel_unshuffle,
        pixel_unshuffle_mean,
        scatter_rows,
        stft_mel,
    })
}

#[derive(Debug)]
pub(super) struct SequenceKernels {
    pub(super) rope_interleaved: Arc<dyn ComputeKernel>,
    pub(super) rope_neox: Arc<dyn ComputeKernel>,
    pub(super) mrope_interleaved: Arc<dyn ComputeKernel>,
    pub(super) mrope_neox: Arc<dyn ComputeKernel>,
    pub(super) mrope_positions: Arc<dyn ComputeKernel>,
    pub(super) kda_recurrent: Arc<dyn ComputeKernel>,
    pub(super) kda_chunk: Arc<dyn ComputeKernel>,
    pub(super) mla_decode: Arc<dyn ComputeKernel>,
    pub(super) mla_prefill: Arc<dyn ComputeKernel>,
    pub(super) mla_decode_absorbed_bf16: Arc<dyn ComputeKernel>,
    pub(super) mla_decode_absorbed_fp8_e4m3: Arc<dyn ComputeKernel>,
    pub(super) gqa_decode: Arc<dyn ComputeKernel>,
    pub(super) gqa_prefill: Arc<dyn ComputeKernel>,
    pub(super) gqa_decode_bf16: Arc<dyn ComputeKernel>,
    pub(super) gqa_decode_fp8_e4m3: Arc<dyn ComputeKernel>,
    pub(super) short_conv1d_decode: Arc<dyn ComputeKernel>,
    pub(super) short_conv1d_prefill: Arc<dyn ComputeKernel>,
    pub(super) argmax: Arc<dyn ComputeKernel>,
    pub(super) argmax_masked: Arc<dyn ComputeKernel>,
    pub(super) repetition_penalty: Arc<dyn ComputeKernel>,
    pub(super) kda_norm_qk: Arc<dyn ComputeKernel>,
    pub(super) kda_gating: Arc<dyn ComputeKernel>,
    pub(super) kda_prologue_fused: Arc<dyn ComputeKernel>,
    pub(super) kda_recurrent_rmsnorm_gated: Arc<dyn ComputeKernel>,
}

type KdaKernels = (
    Arc<dyn ComputeKernel>,
    Arc<dyn ComputeKernel>,
    Arc<dyn ComputeKernel>,
    Arc<dyn ComputeKernel>,
    Arc<dyn ComputeKernel>,
    Arc<dyn ComputeKernel>,
);

fn build_kda_kernels(ctx: &mut KernelBuildContext<'_>) -> Result<KdaKernels> {
    use crate::kernels::kda::{
        ID_KDA_PROLOGUE_FUSED, ID_KDA_RECURRENT_RMSNORM_GATED, KDA_PROLOGUE_FUSED_ENTRY,
        KDA_RECURRENT_RMSNORM_GATED_ENTRY,
    };

    let subgroup =
        ctx.device.caps().subgroup.supports_basic && ctx.device.caps().subgroup.supports_arithmetic;
    let kda_tpl = shader::kda::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .workgroup_size(KDA_WORKGROUP_SIZE)
        .subgroup(subgroup)
        .build()
        .template();
    let recurrent = ctx.compile(ID_KDA_RECURRENT, KDA_RECURRENT_ENTRY, &kda_tpl)?;
    let chunk = ctx.compile_lazy(
        ID_KDA_CHUNK,
        KDA_CHUNK_ENTRY,
        [KDA_WORKGROUP_SIZE, 1, 1],
        &kda_tpl,
    )?;

    let kda_norm_qk_tpl = shader::kda_norm_qk::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .workgroup_size(KDA_WORKGROUP_SIZE)
        .subgroup(subgroup)
        .build()
        .template();
    let norm_qk = ctx.compile(ID_KDA_NORM_QK, KDA_NORM_QK_ENTRY, &kda_norm_qk_tpl)?;

    let kda_gating_tpl = shader::kda_gating::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .workgroup_size(KDA_WORKGROUP_SIZE)
        .build()
        .template();
    let gating = ctx.compile(ID_KDA_GATING, KDA_GATING_ENTRY, &kda_gating_tpl)?;

    let prologue_min_bindings: u32 = 15;
    let recurrent_min_bindings: u32 = 9;
    let max_bindings = ctx.device.caps().max_bindings_per_dispatch;

    let prologue_fused = if max_bindings >= prologue_min_bindings {
        let prologue_fused_tpl = shader::kda_prologue_fused::Params::builder()
            .scalar(scalar_type(ctx.dtype)?)
            .workgroup_size(KDA_WORKGROUP_SIZE)
            .kernel_size(SHORT_CONV_KERNEL_SIZE)
            .state_len(SHORT_CONV_STATE_LEN)
            .subgroup(subgroup)
            .build()
            .template();
        ctx.compile(
            ID_KDA_PROLOGUE_FUSED,
            KDA_PROLOGUE_FUSED_ENTRY,
            &prologue_fused_tpl,
        )?
    } else {
        Arc::clone(&gating)
    };

    let recurrent_rmsnorm_gated = if max_bindings >= recurrent_min_bindings {
        let recurrent_rmsnorm_gated_tpl = shader::kda_recurrent_rmsnorm_gated::Params::builder()
            .scalar(scalar_type(ctx.dtype)?)
            .workgroup_size(KDA_WORKGROUP_SIZE)
            .subgroup(subgroup)
            .build()
            .template();
        ctx.compile(
            ID_KDA_RECURRENT_RMSNORM_GATED,
            KDA_RECURRENT_RMSNORM_GATED_ENTRY,
            &recurrent_rmsnorm_gated_tpl,
        )?
    } else {
        Arc::clone(&recurrent)
    };

    Ok((
        recurrent,
        chunk,
        norm_qk,
        gating,
        prologue_fused,
        recurrent_rmsnorm_gated,
    ))
}

fn build_mla_kernels(
    ctx: &mut KernelBuildContext<'_>,
) -> Result<(Arc<dyn ComputeKernel>, Arc<dyn ComputeKernel>)> {
    let subgroup =
        ctx.device.caps().subgroup.supports_basic && ctx.device.caps().subgroup.supports_arithmetic;
    let mla_tpl = shader::mla::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .workgroup_size(MLA_WORKGROUP_SIZE)
        .num_heads(MLA_NUM_HEADS)
        .qk_head_dim(MLA_QK_HEAD_DIM)
        .qk_nope_dim(MLA_QK_NOPE_DIM)
        .qk_rope_dim(MLA_QK_ROPE_DIM)
        .v_head_dim(MLA_V_HEAD_DIM)
        .kv_lora_rank(MLA_KV_LORA_RANK)
        .latent_cache_dim(MLA_LATENT_CACHE_DIM)
        .subgroup(subgroup)
        .build()
        .template();
    let mla_decode = ctx.compile(ID_MLA_DECODE, MLA_DECODE_ENTRY, &mla_tpl)?;
    let mla_prefill = ctx.compile(ID_MLA_PREFILL, MLA_PREFILL_ENTRY, &mla_tpl)?;
    Ok((mla_decode, mla_prefill))
}

fn build_gqa_kernels(
    ctx: &mut KernelBuildContext<'_>,
) -> Result<(Arc<dyn ComputeKernel>, Arc<dyn ComputeKernel>)> {
    let subgroup =
        ctx.device.caps().subgroup.supports_basic && ctx.device.caps().subgroup.supports_arithmetic;
    let gqa_tpl = shader::attention_gqa::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .workgroup_size(GQA_ATTENTION_WORKGROUP_SIZE)
        .subgroup(subgroup)
        .build()
        .template();
    let gqa_decode = ctx.compile(ID_GQA_DECODE, GQA_DECODE_ENTRY, &gqa_tpl)?;
    let gqa_prefill = ctx.compile(ID_GQA_PREFILL, GQA_PREFILL_ENTRY, &gqa_tpl)?;
    Ok((gqa_decode, gqa_prefill))
}

fn build_conv_kernels(
    ctx: &mut KernelBuildContext<'_>,
) -> Result<(Arc<dyn ComputeKernel>, Arc<dyn ComputeKernel>)> {
    let conv_tpl = shader::conv::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .workgroup_size(CONV_WORKGROUP_SIZE)
        .kernel_size(SHORT_CONV_KERNEL_SIZE)
        .state_len(SHORT_CONV_STATE_LEN)
        .build()
        .template();
    let decode = ctx.compile(ID_SHORT_CONV1D_DECODE, SHORT_CONV1D_DECODE_ENTRY, &conv_tpl)?;
    let prefill = ctx.compile_lazy(
        ID_SHORT_CONV1D_PREFILL,
        SHORT_CONV1D_PREFILL_ENTRY,
        [CONV_WORKGROUP_SIZE, 1, 1],
        &conv_tpl,
    )?;
    Ok((decode, prefill))
}

type SamplingKernels = (
    Arc<dyn ComputeKernel>,
    Arc<dyn ComputeKernel>,
    Arc<dyn ComputeKernel>,
);

fn build_sampling_kernels(ctx: &mut KernelBuildContext<'_>) -> Result<SamplingKernels> {
    let samp_wg = [crate::kernels::sampling::SAMPLING_WORKGROUP_SIZE, 1, 1];
    let argmax_params = shader::argmax::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .workgroup_size(crate::kernels::sampling::SAMPLING_WORKGROUP_SIZE)
        .with_mask(false)
        .build();
    let argmax_tpl = argmax_params.template();
    let argmax = ctx.compile(ID_ARGMAX, ARGMAX_ENTRY, &argmax_tpl)?;

    let argmax_masked_tpl = shader::argmax::Params {
        with_mask: true,
        ..argmax_params
    }
    .template();
    let argmax_masked =
        ctx.compile_lazy(ID_ARGMAX_MASKED, ARGMAX_ENTRY, samp_wg, &argmax_masked_tpl)?;

    let rep_tpl = shader::repetition_penalty::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .workgroup_size(crate::kernels::sampling::SAMPLING_WORKGROUP_SIZE)
        .build()
        .template();
    let repetition_penalty =
        ctx.compile(ID_REPETITION_PENALTY, REPETITION_PENALTY_ENTRY, &rep_tpl)?;
    Ok((argmax, argmax_masked, repetition_penalty))
}

fn build_kv_precision_kernels(ctx: &mut KernelBuildContext<'_>) -> Result<Affine8Kernels> {
    let wg = [KV_PRECISION_WORKGROUP_SIZE, 1, 1];
    let sg = &ctx.device.caps().subgroup;
    let subgroup = sg.supports_basic && sg.supports_arithmetic;
    let mla_bf16_tpl = shader::kv_precision_attn::Params::builder()
        .workgroup_size(KV_PRECISION_WORKGROUP_SIZE)
        .is_gqa(false)
        .is_fp8(false)
        .subgroup(false)
        .build()
        .template();
    let mla_bf16 = ctx.compile_lazy(
        ID_MLA_DECODE_BF16,
        "mla_decode_absorbed_bf16_kernel",
        wg,
        &mla_bf16_tpl,
    )?;

    let mla_fp8_tpl = shader::kv_precision_attn::Params::builder()
        .workgroup_size(KV_PRECISION_WORKGROUP_SIZE)
        .is_gqa(false)
        .is_fp8(true)
        .subgroup(false)
        .build()
        .template();
    let mla_fp8 = ctx.compile_lazy(
        ID_MLA_DECODE_FP8_E4M3,
        "mla_decode_absorbed_fp8_e4m3_kernel",
        wg,
        &mla_fp8_tpl,
    )?;

    let gqa_bf16_tpl = shader::kv_precision_attn::Params::builder()
        .workgroup_size(KV_PRECISION_WORKGROUP_SIZE)
        .is_gqa(true)
        .is_fp8(false)
        .subgroup(subgroup)
        .build()
        .template();
    let gqa_bf16 = ctx.compile(ID_GQA_DECODE_BF16, "gqa_decode_bf16_kernel", &gqa_bf16_tpl)?;

    let gqa_fp8_tpl = shader::kv_precision_attn::Params::builder()
        .workgroup_size(KV_PRECISION_WORKGROUP_SIZE)
        .is_gqa(true)
        .is_fp8(true)
        .subgroup(subgroup)
        .build()
        .template();
    let gqa_fp8 = ctx.compile(
        ID_GQA_DECODE_FP8_E4M3,
        "gqa_decode_fp8_e4m3_kernel",
        &gqa_fp8_tpl,
    )?;

    Ok((mla_bf16, mla_fp8, gqa_bf16, gqa_fp8))
}

pub(super) fn build_sequence_kernels(ctx: &mut KernelBuildContext<'_>) -> Result<SequenceKernels> {
    let rope_tpl = shader::rope::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .workgroup_size(ROPE_WORKGROUP_SIZE)
        .rope_theta(ROPE_THETA)
        .rotary_dim(ROTARY_DIM)
        .rope_mode(ROPE_MODE_LINEAR)
        .custom_freqs(false)
        .build()
        .template();
    let rope_interleaved = ctx.compile(ID_ROPE_INTERLEAVED, ROPE_INTERLEAVED_ENTRY, &rope_tpl)?;
    let rope_neox = ctx.compile(ID_ROPE_NEOX, ROPE_NEOX_ENTRY, &rope_tpl)?;

    let mrope_wg = [MROPE_WORKGROUP_SIZE, 1, 1];
    let mrope_tpl = shader::rope::Params::builder()
        .scalar(scalar_type(ctx.dtype)?)
        .workgroup_size(MROPE_WORKGROUP_SIZE)
        .rope_theta(ROPE_THETA)
        .rotary_dim(MROPE_ROTARY_DIM)
        .rope_mode(ROPE_MODE_MROPE)
        .custom_freqs(false)
        .build()
        .template();
    let mrope_interleaved = ctx.compile_lazy(
        ID_MROPE_INTERLEAVED,
        ROPE_INTERLEAVED_ENTRY,
        mrope_wg,
        &mrope_tpl,
    )?;
    let mrope_neox = ctx.compile_lazy(ID_MROPE_NEOX, ROPE_NEOX_ENTRY, mrope_wg, &mrope_tpl)?;

    let mrope_pos_tpl = shader::mrope_positions::Params::builder()
        .workgroup_size(MROPE_POSITIONS_WORKGROUP_SIZE)
        .build()
        .template();
    let mrope_positions = ctx.compile_lazy(
        ID_MROPE_POSITIONS,
        MROPE_POSITIONS_ENTRY,
        [MROPE_POSITIONS_WORKGROUP_SIZE, 1, 1],
        &mrope_pos_tpl,
    )?;

    let (
        kda_recurrent,
        kda_chunk,
        kda_norm_qk,
        kda_gating,
        kda_prologue_fused,
        kda_recurrent_rmsnorm_gated,
    ) = build_kda_kernels(ctx)?;
    let (mla_decode, mla_prefill) = build_mla_kernels(ctx)?;
    let (gqa_decode, gqa_prefill) = build_gqa_kernels(ctx)?;
    let (
        mla_decode_absorbed_bf16,
        mla_decode_absorbed_fp8_e4m3,
        gqa_decode_bf16,
        gqa_decode_fp8_e4m3,
    ) = build_kv_precision_kernels(ctx)?;
    let (short_conv1d_decode, short_conv1d_prefill) = build_conv_kernels(ctx)?;
    let (argmax, argmax_masked, repetition_penalty) = build_sampling_kernels(ctx)?;

    Ok(SequenceKernels {
        rope_interleaved,
        rope_neox,
        mrope_interleaved,
        mrope_neox,
        mrope_positions,
        kda_recurrent,
        kda_chunk,
        mla_decode,
        mla_prefill,
        mla_decode_absorbed_bf16,
        mla_decode_absorbed_fp8_e4m3,
        gqa_decode,
        gqa_prefill,
        gqa_decode_bf16,
        gqa_decode_fp8_e4m3,
        short_conv1d_decode,
        short_conv1d_prefill,
        argmax,
        argmax_masked,
        repetition_penalty,
        kda_norm_qk,
        kda_gating,
        kda_prologue_fused,
        kda_recurrent_rmsnorm_gated,
    })
}

pub use super::plan_table::{
    GpuMatmulTraceEvent, MatmulMBucket, MatmulPlanCacheKey, MatmulProjectionKind,
};
