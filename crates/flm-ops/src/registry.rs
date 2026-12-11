//! Kernel registry for compiling and caching all WGSL compute pipelines.

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

use flm_common::{DType, Error, Instant, Result};
use gpu_compute::{
    buffer::BufferRef,
    device::ComputeDevice,
    dispatch::Dispatch,
    error::DeviceError,
    kernel::{ComputeKernel, KernelId},
    layout::ShaderType,
    provider::{KernelProviderRegistry, ProviderId},
    recorder::CommandRecorder,
};
use tracing::debug;

pub use crate::kernels::{
    affine8::{ID_DEQUANT_AFFINE8, ID_QMV_AFFINE8, ID_QMV_AFFINE8_BIAS, ID_QUANTIZE_AFFINE8},
    attention_gqa::{ID_GQA_DECODE, ID_GQA_PREFILL},
    conv::{ID_SHORT_CONV1D_DECODE, ID_SHORT_CONV1D_PREFILL},
    elementwise::{
        ID_ADD, ID_CLIP_NAN_GUARD, ID_CLIP_NAN_GUARD_INPLACE, ID_GELU_ERF, ID_GELU_TANH, ID_SILU,
        ID_SWIGLU,
    },
    embed_gather::{EMBED_GATHER_WORKGROUP_SIZE, ID_EMBED_GATHER_4BIT},
    gemm::{GEMM_TILE_K, GEMM_TILE_M, GEMM_TILE_N, ID_GEMM, ID_GEMM_BIAS},
    gemm_f32::{GEMM_F32_TILE_K, GEMM_F32_TILE_M, GEMM_F32_TILE_N, ID_GEMM_F32},
    gemv_lora::{ID_GEMV_LORA_A, ID_GEMV_LORA_B_ADD},
    image_patchify::{
        ID_IMAGE_PATCHIFY_BICUBIC, ID_IMAGE_PATCHIFY_BILINEAR, ID_IMAGE_PATCHIFY_VIDEO_BICUBIC,
        IMAGE_PATCHIFY_WORKGROUP_SIZE,
    },
    kda::{
        ID_GATE_HEAD, ID_KDA_CHUNK, ID_KDA_GATING, ID_KDA_NORM_QK, ID_KDA_PROLOGUE_FUSED,
        ID_KDA_RECURRENT, ID_KDA_RECURRENT_RMSNORM_GATED,
    },
    mla::{ID_MLA_DECODE, ID_MLA_DECODE_DSA, ID_MLA_PREFILL},
    moe::{
        ID_FUSED_MOE_ROUTER, ID_MOE_COMBINE, ID_MOE_ROUTER, ID_ROUTER_GEMV_LOGITS,
        ID_ROUTER_TOPK_GROUP_SELECT, ID_SORT_BY_EXPERT, ID_UNSORT,
    },
    mrope_positions::{ID_MROPE_POSITIONS, MROPE_POSITIONS_ENTRY, MROPE_POSITIONS_WORKGROUP_SIZE},
    norm::{ID_LAYERNORM, ID_RMSNORM, ID_RMSNORM_GATED, ID_RMSNORM_GEMMA, ID_RMSNORM_INPLACE},
    pixel_unshuffle::{
        ID_PIXEL_UNSHUFFLE, ID_PIXEL_UNSHUFFLE_MEAN, PIXEL_UNSHUFFLE_WORKGROUP_SIZE,
    },
    prerouter::ID_PREROUTER,
    qgemm::{
        ID_DEQUANT_4BIT, ID_EMBED_LOOKUP_4BIT, ID_GATHER_QMV_4BIT, ID_MMQ, ID_MMQ_BIAS,
        ID_MMQ_PACKED, ID_MMQ_PACKED_BIAS, ID_QMV_4BIT, ID_QMV_4BIT_BIAS, ID_RMSNORM_QMV,
        ID_SWIGLU_DOWN_PROJ, MMQ_TILE_M, MMQ_TILE_N, MmqBlockFormat, MmqPackedTensors, MmqParams,
        compile_mmq_kernel, compile_mmq_packed_kernel, mmq_cpu, mmq_gpu, mmq_packed_cpu,
        mmq_packed_gpu,
    },
    quantize::{ID_QUANTIZE_AFFINE4, QUANTIZE_AFFINE4_ENTRY, QUANTIZE_WORKGROUP_SIZE},
    rope::{
        ID_MROPE_INTERLEAVED, ID_MROPE_NEOX, ID_ROPE_INTERLEAVED, ID_ROPE_NEOX,
        MROPE_ROTARY_DIM_U32, MROPE_WORKGROUP_SIZE, ROPE_MODE_LINEAR, ROPE_MODE_MROPE,
    },
    router::ID_SOFTMAX_TOPK,
    sampling::{ID_ARGMAX, ID_ARGMAX_MASKED, ID_REPETITION_PENALTY},
    scatter_rows::{ID_SCATTER_ROWS, SCATTER_ROWS_WORKGROUP_SIZE},
    stft_mel::{
        ID_STFT_MEL, STFT_MEL_ENTRY, STFT_MEL_N_FFT, STFT_MEL_N_FREQS, STFT_MEL_WORKGROUP_SIZE,
    },
};
use crate::tensor::GpuTensor;

mod helpers;
pub mod lazy;
pub mod plan_table;

pub use helpers::{GpuMatmulTraceEvent, MatmulMBucket, MatmulPlanCacheKey, MatmulProjectionKind};
use helpers::{
    KernelBuildContext, build_activation_kernels, build_quant_kernels, build_sequence_kernels,
};
use lazy::{
    DynamicSmallMVariants, DynamicU32Variants, ShaderNormalizingDevice, build_moe_kernels,
    build_parameterized_variant_tables, compile_eager_lora_epilogue_kernels,
    compile_rmsnorm_qmv_lora_epilogue_kernel, validate_lora_down_batch_variant_rank,
    validate_sample_reduce_variant_top_k,
};
pub use lazy::{
    LAZY_NAMED_PIPELINE_COUNT, LazyComputeKernel, MAX_LORA_DOWN_BATCH_RANK,
    MAX_SMALL_M_VARIANT_TILE_M, SMALL_M_GROUP_SIZE_ALIGNMENT, SmallMVariantSlot, U32VariantSlot,
};
pub use plan_table::{CachedMatmulPlanTable, DecodeIndirectKernels};

#[cfg(feature = "f16")]
const ERR_DEVICE_NO_F16: &str = "device does not support f16 precision";
#[cfg(not(feature = "f16"))]
const ERR_F16_FEATURE_REQUIRED: &str = "f16 pipeline compilation requires the 'f16' cargo feature";
pub(super) const ERR_DTYPE_UNSUPPORTED: &str =
    "pipeline compilation not supported for requested dtype";

/// Records a typed compute dispatch without allocation.
///
/// Calls `bytemuck::bytes_of(params)` to map typed shader parameters `P` into
/// byte slice format for the underlying [`CommandRecorder`].
///
/// # Errors
///
/// Returns a [`DeviceError`] if recording or parameter validation fails on the recorder.
#[inline]
pub fn dispatch_with<P: ShaderType>(
    recorder: &mut dyn CommandRecorder,
    kernel: &dyn ComputeKernel,
    mut grid: Dispatch,
    bindings: &[BufferRef<'_>],
    params: &P,
) -> core::result::Result<(), DeviceError> {
    let raw_bytes = bytemuck::bytes_of(params);
    let kid = kernel.id();
    crate::kernels::attention_gqa::validate_qkv_prep_push_constants(kid, raw_bytes).map_err(
        |err| DeviceError::ExecutionFailed {
            reason: err.to_string(),
        },
    )?;
    if kernel.workgroup_size()[0] == crate::kernels::qgemm::MULTI_ROW_PACK_WORKGROUP_SIZE
        && let Some((out_slice, in_slice)) = raw_bytes.get(0..4).zip(raw_bytes.get(4..8))
    {
        let mut out_arr = [0u8; 4];
        let mut in_arr = [0u8; 4];
        out_arr.copy_from_slice(out_slice);
        in_arr.copy_from_slice(in_slice);
        let out_features =
            u32::from_le_bytes(out_arr) & crate::kernels::qgemm::QMV_OUT_FEATURES_MASK;
        let in_features = u32::from_le_bytes(in_arr);
        let grid_x_masked = grid.x & crate::kernels::qgemm::QMV_OUT_FEATURES_MASK;
        if kid == ID_SWIGLU_DOWN_PROJ && grid_x_masked == out_features {
            grid.x = crate::kernels::qgemm::swiglu_down_proj_workgroups_x(
                kernel.workgroup_size()[0],
                out_features,
                in_features,
            );
        } else if kid == ID_QMV_4BIT
            && (grid_x_masked == out_features
                || (out_features > 65_535
                    && grid.x == 65_535
                    && grid.y == out_features.div_ceil(65_535)))
        {
            grid = crate::kernels::qgemm::qmv_4bit_dispatch(kernel, out_features);
        } else if kid == ID_RMSNORM_QMV
            && (grid_x_masked == out_features
                || (out_features > 65_535
                    && grid.x == 65_535
                    && grid.y == out_features.div_ceil(65_535)))
        {
            grid = crate::kernels::qgemm::rmsnorm_qmv_dispatch(kernel, out_features);
        } else if (kid == ID_QMV_AFFINE8 || kid == ID_QMV_AFFINE8_BIAS)
            && grid_x_masked == out_features
        {
            grid.x = crate::kernels::affine8::qmv_affine8_workgroups_x(
                kernel.workgroup_size()[0],
                out_features,
                in_features,
            );
        }
    }
    recorder.dispatch(kernel, grid, bindings, raw_bytes)
}

/// Central registry holding all precompiled and lazy `OnceLock` WGSL compute pipelines.
#[derive(Debug)]
pub struct KernelRegistry {
    /// Compute device owning the compiled pipelines.
    pub device: Arc<dyn ComputeDevice>,
    /// Tensor data type used for compiled pipelines.
    pub dtype: DType,
    /// Kernel provider registry consulted for accelerated overrides.
    pub providers: KernelProviderRegistry,
    /// Provider IDs actively supplying one or more compiled pipelines.
    pub active_providers: Vec<ProviderId>,
    /// `SiLU` activation kernel.
    pub silu: Arc<dyn ComputeKernel>,
    /// GELU (erf) activation kernel.
    pub gelu_erf: Arc<dyn ComputeKernel>,
    /// GELU (tanh) activation kernel.
    pub gelu_tanh: Arc<dyn ComputeKernel>,
    /// Post-layer NaN & clip guard kernel (Trap T1).
    pub clip_nan_guard: Arc<dyn ComputeKernel>,
    /// In-place post-layer NaN & clip guard kernel (`clip_nan_guard_inplace`).
    pub clip_nan_guard_inplace: Arc<dyn ComputeKernel>,
    /// Elementwise add (residual).
    pub add: Arc<dyn ComputeKernel>,
    /// `SwiGLU` kernel.
    pub swiglu: Arc<dyn ComputeKernel>,
    /// Standard `RMSNorm` kernel.
    pub rmsnorm: Arc<dyn ComputeKernel>,
    /// In-place `RMSNorm` kernel (`rmsnorm_inplace`).
    pub rmsnorm_inplace: Arc<dyn ComputeKernel>,
    /// Fused residual `Add + RMSNorm` kernel (`L110.G.1`).
    pub fused_add_rms_norm: Arc<dyn ComputeKernel>,
    /// Gemma `(1 + w)` `RMSNorm` kernel.
    pub rmsnorm_gemma: Arc<dyn ComputeKernel>,
    /// Gated `RMSNorm` kernel (`KDA` `o_norm`).
    pub rmsnorm_gated: Arc<dyn ComputeKernel>,
    /// `LayerNorm` with mean subtraction and bias.
    pub layernorm: Arc<dyn ComputeKernel>,
    /// Quantized 4-bit GEMV decode kernel.
    pub qmv_4bit: Arc<dyn ComputeKernel>,
    /// Quantized 4-bit GEMV with bias kernel.
    pub qmv_4bit_bias: Arc<dyn ComputeKernel>,
    /// Expert-gathered quantized 4-bit GEMV decode kernel.
    pub gather_qmv_4bit: Arc<dyn ComputeKernel>,
    /// 4-bit tensor dequantization kernel.
    pub dequant_4bit: Arc<dyn ComputeKernel>,
    /// 4-bit affine tensor quantization kernel (`quantize_affine4`).
    pub quantize_affine4: Arc<dyn ComputeKernel>,
    /// 8-bit affine tensor quantization kernel (`quantize_affine8`, L74.A.3).
    pub quantize_affine8: Arc<dyn ComputeKernel>,
    /// 8-bit affine tensor dequantization kernel (`dequant_affine8`, L74.A.3).
    pub dequant_affine8: Arc<dyn ComputeKernel>,
    /// Quantized 8-bit GEMV decode kernel (`qmv_affine8`, L74.A.3).
    pub qmv_affine8: Arc<dyn ComputeKernel>,
    /// Quantized 8-bit GEMV with bias kernel (`qmv_affine8_bias`, L74.A.3).
    pub qmv_affine8_bias: Arc<dyn ComputeKernel>,
    /// `MXFP4` tensor dequantization kernel (`dequant_mxfp4`, L74.B.4).
    pub dequant_mxfp4: Arc<dyn ComputeKernel>,
    /// `MXFP4` GEMV decode kernel (`qmv_mxfp4`, L74.B.4).
    pub qmv_mxfp4: Arc<dyn ComputeKernel>,
    /// `Fp8E4m3` tensor dequantization kernel (`dequant_fp8_e4m3`, L74.B.4).
    pub dequant_fp8_e4m3: Arc<dyn ComputeKernel>,
    /// `Fp8E4m3` GEMV decode kernel (`qmv_fp8_e4m3`, L74.B.4).
    pub qmv_fp8_e4m3: Arc<dyn ComputeKernel>,
    /// Fast single-token embedding row dequantization kernel.
    pub embed_lookup_4bit: Arc<dyn ComputeKernel>,
    /// Batched embedding gather and dequantization kernel for prefill.
    pub embed_gather_4bit: Arc<dyn ComputeKernel>,
    /// Fused `RMSNorm + QMV` 4-bit decode kernel.
    pub rmsnorm_qmv: Arc<dyn ComputeKernel>,
    /// Fused `SwiGLU + down_proj` 4-bit decode kernel.
    pub swiglu_down_proj: Arc<dyn ComputeKernel>,
    /// 2D workgroup-tiled 4-bit GEMM kernel.
    pub gemm_4bit: Arc<dyn ComputeKernel>,
    /// 2D workgroup-tiled 4-bit GEMM with projection bias kernel.
    pub gemm_4bit_bias: Arc<dyn ComputeKernel>,
    /// Workgroup-tiled integer dot-product `MMQ` kernel (`mmq_4bit`, `L137.A.1`).
    pub mmq_4bit: Arc<dyn ComputeKernel>,
    /// Workgroup-tiled integer dot-product `MMQ` with projection bias kernel (`mmq_4bit_bias`, `L137.A.1`).
    pub mmq_4bit_bias: Arc<dyn ComputeKernel>,
    /// `BlockQ8_1` activation quantization kernel (`quantize_q8_1`, `L110.A.2` / `L137.A.1`).
    pub quantize_q8_1: Arc<dyn ComputeKernel>,
    /// General dense 2D workgroup-tiled GEMM kernel (`NN` / `NT` / `TN`, L74.C.2).
    pub gemm_f32: Arc<dyn ComputeKernel>,
    /// Fused image patchification with bicubic resampling kernel.
    pub image_patchify_bicubic: Arc<dyn ComputeKernel>,
    /// Fused image patchification with bilinear resampling kernel.
    pub image_patchify_bilinear: Arc<dyn ComputeKernel>,
    /// Fused video temporal patchification with bicubic resampling kernel (TEMPORAL = 2).
    pub image_patchify_video_bicubic: Arc<dyn ComputeKernel>,
    /// Pixel unshuffle concatenation spatial token merger kernel.
    pub pixel_unshuffle: Arc<dyn ComputeKernel>,
    /// Pixel unshuffle mean-pooling spatial token merger kernel.
    pub pixel_unshuffle_mean: Arc<dyn ComputeKernel>,
    /// Indexed row scatter kernel (`out[indices[i], :] = src[i, :]`).
    pub scatter_rows: Arc<dyn ComputeKernel>,
    /// Batched Hann-windowed STFT power spectrum and Mel filterbank log-energy projection kernel.
    pub stft_mel: Arc<dyn ComputeKernel>,
    /// `LoRA` down-projection (`x * A`) kernel.
    pub gemv_lora_a: Arc<dyn ComputeKernel>,
    /// `LoRA` up-projection with scaling and residual add (`y += scale * (h * B)`) kernel.
    pub gemv_lora_b_add: Arc<dyn ComputeKernel>,
    /// Stacked `LoRA` down-projection batch kernel (`ID_LORA_DOWN_BATCH`, `L83.A.3`).
    pub lora_down_batch: Arc<dyn ComputeKernel>,
    /// Fused 4-bit `QMV` + `LoRA` epilogue kernel (`ID_QMV_LORA_EPILOGUE`, `L83.A.3`).
    pub qmv_lora_epilogue: Arc<dyn ComputeKernel>,
    /// Fused `RMSNorm` + 4-bit `QMV` + `LoRA` epilogue kernel (`ID_RMSNORM_QMV_LORA_EPILOGUE`, `L83.A.3`).
    pub rmsnorm_qmv_lora_epilogue: Arc<dyn ComputeKernel>,
    /// `MoE` top-k routing kernel (group-limited sigmoid).
    pub moe_router: Arc<dyn ComputeKernel>,
    /// Single-workgroup fused `MoE` routing kernel (`M = 1` decode, L13.47).
    pub fused_moe_router: Arc<dyn ComputeKernel>,
    /// Pass 1 multi-workgroup coalesced `MoE` router GEMV kernel (`L169.C.1`).
    pub router_gemv_logits: Arc<dyn ComputeKernel>,
    /// Pass 2 `MoE` router sigmoid/softmax group top-k selection kernel (`L169.C.1`).
    pub router_topk_group_select: Arc<dyn ComputeKernel>,
    /// Standard `MoE` softmax top-k routing kernel.
    pub softmax_topk: Arc<dyn ComputeKernel>,
    /// GPU radix-select MoE top-k routing kernel for large expert counts (`E >= 256`, `L148.A.2`).
    pub moe_topk_radix_select: Arc<dyn ComputeKernel>,
    /// `MoE` token sorting by expert ID kernel.
    pub sort_by_expert: Arc<dyn ComputeKernel>,
    /// `MoE` token unsorting kernel.
    pub unsort: Arc<dyn ComputeKernel>,
    /// `MoE` weighted expert output combine kernel.
    pub moe_combine: Arc<dyn ComputeKernel>,
    /// Two-layer MLP prerouter head kernel.
    pub prerouter: Arc<dyn ComputeKernel>,
    /// Interleaved `RoPE` kernel (Bailing/GLM).
    pub rope_interleaved: Arc<dyn ComputeKernel>,
    /// `NeoX` half-split `RoPE` kernel (Llama/Qwen/Mistral).
    pub rope_neox: Arc<dyn ComputeKernel>,
    /// Multimodal 3D Interleaved `M-RoPE` kernel.
    pub mrope_interleaved: Arc<dyn ComputeKernel>,
    /// Multimodal 3D `NeoX` half-split `M-RoPE` kernel.
    pub mrope_neox: Arc<dyn ComputeKernel>,
    /// Multimodal 3D `M-RoPE` position ID generator kernel.
    pub mrope_positions: Arc<dyn ComputeKernel>,
    /// KDA single-token recurrent state update kernel.
    pub kda_recurrent: Arc<dyn ComputeKernel>,
    /// KDA chunked prefill recurrent state update kernel.
    pub kda_chunk: Arc<dyn ComputeKernel>,
    /// MLA single-token latent KV decode attention kernel.
    pub mla_decode: Arc<dyn ComputeKernel>,
    /// MLA single-token indexed DSA sparse decode attention kernel (`ID_MLA_DECODE_DSA`, `L158.C.2`).
    pub mla_decode_dsa: Arc<dyn ComputeKernel>,
    /// MLA Split-K stage-0 query weight absorption kernel (`ID_MLA_ABSORB_Q`, `L75.H.4`).
    pub mla_absorb_q: Arc<dyn ComputeKernel>,
    /// MLA Split-K stage-1 scoring kernel (`ID_MLA_DECODE_SPLITK`, `L83.A.3`).
    pub mla_decode_splitk: Arc<dyn ComputeKernel>,
    /// MLA Split-K stage-2 log-sum-exp reduction kernel (`ID_MLA_DECODE_REDUCE`, `L83.A.3`).
    pub mla_decode_reduce: Arc<dyn ComputeKernel>,
    /// MLA multi-token prefill causal attention kernel.
    pub mla_prefill: Arc<dyn ComputeKernel>,
    /// MLA absorbed decode kernel with `KvPrecision::Bf16` cache (`mla_decode_absorbed_bf16`, L74.B.5).
    pub mla_decode_absorbed_bf16: Arc<dyn ComputeKernel>,
    /// MLA absorbed decode kernel with `KvPrecision::Fp8E4m3` cache (`mla_decode_absorbed_fp8_e4m3`, L74.B.5).
    pub mla_decode_absorbed_fp8_e4m3: Arc<dyn ComputeKernel>,
    /// GQA single-token decode attention kernel.
    pub gqa_decode: Arc<dyn ComputeKernel>,
    /// GQA multi-token prefill causal attention kernel.
    pub gqa_prefill: Arc<dyn ComputeKernel>,
    /// GQA decode attention kernel with `KvPrecision::Bf16` cache (`gqa_decode_bf16`, L74.B.5).
    pub gqa_decode_bf16: Arc<dyn ComputeKernel>,
    /// GQA decode attention kernel with `KvPrecision::Fp8E4m3` cache (`gqa_decode_fp8_e4m3`, L74.B.5).
    pub gqa_decode_fp8_e4m3: Arc<dyn ComputeKernel>,
    /// Causal depthwise short conv1d decode kernel.
    pub short_conv1d_decode: Arc<dyn ComputeKernel>,
    /// Causal depthwise short conv1d prefill kernel.
    pub short_conv1d_prefill: Arc<dyn ComputeKernel>,
    /// Argmax greedy sampling kernel.
    pub argmax: Arc<dyn ComputeKernel>,
    /// Masked argmax greedy sampling kernel.
    pub argmax_masked: Arc<dyn ComputeKernel>,
    /// On-GPU `sample_reduce` top-K / Gumbel-Max candidate reduction kernel (`ID_SAMPLE_REDUCE`, `L83.A.3`).
    pub sample_reduce: Arc<dyn ComputeKernel>,
    /// On-GPU MoE slot resolution kernel (`ID_ROUTER_RESOLVE_SLOTS`).
    pub router_resolve_slots: Arc<dyn ComputeKernel>,
    /// On-GPU stochastic sampling kernel (`ID_STOCHASTIC_SAMPLE`).
    pub stochastic_sample: Arc<dyn ComputeKernel>,
    /// Small-M batched quantized GEMM kernel (`ID_QMM_SMALL_M`, `L83.G.1`).
    pub qmm_small_m: Arc<dyn ComputeKernel>,
    /// Small-M routed MoE gather quantized GEMM kernel (`ID_GATHER_QMM_SMALL_M`, `L83.G.1`).
    pub gather_qmm_small_m: Arc<dyn ComputeKernel>,
    /// Lazily compiled parameterized variants of `ID_QMM_SMALL_M` keyed by `(tile_m, group_size)` (`L83.G.1` / `L139.D.2`).
    pub parameterized_qmm_small_m: Vec<SmallMVariantSlot>,
    /// Lazily compiled parameterized variants of `ID_GATHER_QMM_SMALL_M` keyed by `(tile_m, group_size)` (`L83.G.1` / `L139.D.2`).
    pub parameterized_gather_qmm_small_m: Vec<SmallMVariantSlot>,
    /// Lazily compiled parameterized variants of `ID_LORA_DOWN_BATCH` keyed by `rank` (`L83.G.1` / `L139.D.2`).
    pub parameterized_lora_down_batch: Vec<U32VariantSlot>,
    /// Lazily compiled parameterized variants of `ID_SAMPLE_REDUCE` keyed by `top_k` (`L83.G.1` / `L139.D.2`).
    pub parameterized_sample_reduce: Vec<U32VariantSlot>,
    /// Device compile count immediately upon completion of registry initialization (`L83.G.1`).
    pub init_compile_count: usize,
    /// Repetition penalty kernel.
    pub repetition_penalty: Arc<dyn ComputeKernel>,
    /// Head-wise output gating kernel.
    pub gate_head: Arc<dyn ComputeKernel>,
    /// KDA query and key L2 normalization kernel.
    pub kda_norm_qk: Arc<dyn ComputeKernel>,
    /// KDA safe gating kernel.
    pub kda_gating: Arc<dyn ComputeKernel>,
    /// Fused KDA prologue (`short_conv1d_decode + kda_norm_qk + kda_gating`) kernel (`L115.A.3`).
    pub kda_prologue_fused: Arc<dyn ComputeKernel>,
    /// Fused KDA recurrent + gated `RMSNorm` kernel (`L115.A.3`).
    pub kda_recurrent_rmsnorm_gated: Arc<dyn ComputeKernel>,
    /// Explicitly masked/unavailable kernel identifiers for device capability validation.
    pub disabled_kernels: Vec<&'static str>,
    lazy_pipelines: Vec<Arc<LazyComputeKernel>>,
    lazy_compile_count: Arc<AtomicUsize>,
    dynamic_qmm_small_m: DynamicSmallMVariants,
    dynamic_gather_qmm_small_m: DynamicSmallMVariants,
    pub(crate) dynamic_qmm_small_m_packed: DynamicSmallMVariants,
    pub(crate) dynamic_gather_qmm_small_m_packed: DynamicSmallMVariants,
    dynamic_lora_down_batch: DynamicU32Variants,
    dynamic_sample_reduce: DynamicU32Variants,
    cached_matmul_plans: std::sync::RwLock<Option<Arc<CachedMatmulPlanTable>>>,
    pub(crate) dynamic_kquant: Mutex<Vec<plan_table::KquantCacheEntry>>,
    pub(crate) dynamic_affine8: Mutex<Vec<plan_table::Affine8CacheEntry>>,
    pub(crate) kv_cache_write_f32_slot: std::sync::OnceLock<Arc<dyn ComputeKernel>>,
    pub(crate) mla_q4_slot: std::sync::OnceLock<crate::kernels::mla::MlaQ4Kernels>,
    pub(crate) kda_chunkwise_wy: std::sync::OnceLock<(Arc<dyn ComputeKernel>, usize)>,
    pub(crate) kda_recurrent_step_batch: std::sync::OnceLock<Arc<dyn ComputeKernel>>,
    pub(crate) mla_prefill_absorbed:
        std::sync::OnceLock<crate::kernels::mla::MlaPrefillAbsorbedKernels>,
    pub(crate) mla_prefill_absorbed_q4: std::sync::OnceLock<Arc<dyn ComputeKernel>>,
    pub(crate) embed_gather_packed_slot: std::sync::OnceLock<Arc<dyn ComputeKernel>>,
    pub(crate) mmq_4bit_packed_slot: std::sync::OnceLock<Arc<dyn ComputeKernel>>,
    pub(crate) mmq_4bit_packed_bias_slot: std::sync::OnceLock<Arc<dyn ComputeKernel>>,
    pub(crate) gemm_tiled_slots:
        [std::sync::OnceLock<Arc<dyn ComputeKernel>>; GEMM_TILED_SLOT_COUNT],
    decode_indirect: std::sync::OnceLock<DecodeIndirectKernels>,
}

pub(crate) const GEMM_TILED_SLOT_COUNT: usize = 5;

fn validate_dtype(device: &dyn ComputeDevice, dtype: DType) -> Result<()> {
    if !device.caps().supports_f16 && dtype == DType::F16 {
        #[cfg(feature = "f16")]
        return Err(Error::Compute(ERR_DEVICE_NO_F16.to_owned()));
        #[cfg(not(feature = "f16"))]
        return Err(Error::InvalidDType(ERR_F16_FEATURE_REQUIRED.to_owned()));
    }
    match dtype {
        DType::F32 => Ok(()),
        #[cfg(feature = "f16")]
        DType::F16 => Ok(()),
        #[cfg(not(feature = "f16"))]
        DType::F16 => Err(Error::InvalidDType(ERR_F16_FEATURE_REQUIRED.to_owned())),
        other => Err(Error::InvalidDType(format!(
            "{ERR_DTYPE_UNSUPPORTED}: {other}"
        ))),
    }
}

impl KernelRegistry {
    /// Returns the default hardware-accelerated [`KernelProviderRegistry`] (`CoopMatrixQmm`, `MetalSimdgroup`).
    #[must_use]
    pub fn default_providers() -> KernelProviderRegistry {
        KernelProviderRegistry::new()
            .with_provider(Arc::new(
                crate::coop_matrix_qmm::CoopMatrixQmmProvider::new(),
            ))
            .with_provider(Arc::new(
                crate::metal_simdgroup::MetalSimdgroupGemmProvider::new(),
            ))
    }

    /// Compiles compute pipelines for `device` with auto-registered hardware providers (`L137.A.1`).
    ///
    /// # Errors
    /// Returns an error if any shader compilation or pipeline creation fails.
    pub fn new_for_device(device: Arc<dyn ComputeDevice>) -> Result<Self> {
        Self::new_with_providers(device, DType::F32, Self::default_providers())
    }

    /// Compiles WGSL compute shaders and builds the kernel registry with default F32 precision.
    ///
    /// # Errors
    /// Returns an error if any shader compilation or pipeline creation fails.
    pub fn new(device: Arc<dyn ComputeDevice>) -> Result<Self> {
        Self::new_for_device(device)
    }

    /// Compiles WGSL compute shaders for the specified data type.
    ///
    /// # Errors
    /// Returns an error if the data type is unsupported, device features are missing, or compilation fails.
    pub fn new_with_dtype(device: Arc<dyn ComputeDevice>, dtype: DType) -> Result<Self> {
        Self::new_with_providers(device, dtype, Self::default_providers())
    }

    /// Compiles compute shaders with custom registered kernel providers (DESIGN §3.5.3).
    ///
    /// # Errors
    /// Returns an error if the data type is unsupported, device features are missing, or compilation fails.
    pub fn new_with_providers(
        device: Arc<dyn ComputeDevice>,
        dtype: DType,
        providers: KernelProviderRegistry,
    ) -> Result<Self> {
        use crate::kernels::sampling::{
            compile_router_resolve_slots_kernel, compile_sample_reduce_kernel,
            compile_stochastic_sample_kernel,
        };
        validate_dtype(device.as_ref(), dtype)?;
        let t0 = Instant::now();
        let compile_dev: Arc<dyn ComputeDevice> =
            Arc::new(ShaderNormalizingDevice(Arc::clone(&device)));
        let mut active_providers = providers.active_provider_ids(device.caps());
        let lazy_compile_count = Arc::new(AtomicUsize::new(0));
        let mut lazy_pipelines = Vec::with_capacity(LAZY_NAMED_PIPELINE_COUNT);
        let mut ctx = KernelBuildContext {
            device: compile_dev.as_ref(),
            shared_device: Arc::clone(&compile_dev),
            dtype,
            providers: &providers,
            active_providers: &mut active_providers,
            lazy_compile_count: Arc::clone(&lazy_compile_count),
            lazy_pipelines: &mut lazy_pipelines,
        };

        let act = build_activation_kernels(&mut ctx)?;
        let q = build_quant_kernels(&mut ctx)?;
        let moe = build_moe_kernels(&mut ctx)?;
        let seq = build_sequence_kernels(&mut ctx)?;
        let extra = register_extra_lazy_kernels(&mut ctx, &compile_dev, &device, dtype);
        let (lora_down_batch, qmv_lora_epilogue) =
            compile_eager_lora_epilogue_kernels(compile_dev.as_ref())?;
        let mla_decode_dsa =
            crate::kernels::mla::compile_mla_decode_dsa_kernel(compile_dev.as_ref())?;
        let mla_absorb_q = crate::kernels::mla::compile_mla_absorb_q_kernel(compile_dev.as_ref())?;
        let (mla_decode_splitk, mla_decode_reduce) =
            crate::kernels::mla::compile_mla_decode_splitk_kernels(compile_dev.as_ref())?;
        let sample_reduce = compile_sample_reduce_kernel(compile_dev.as_ref())?;
        let router_resolve_slots = compile_router_resolve_slots_kernel(compile_dev.as_ref())?;
        let stochastic_sample = compile_stochastic_sample_kernel(compile_dev.as_ref())?;
        let (
            parameterized_qmm_small_m,
            parameterized_gather_qmm_small_m,
            parameterized_lora_down_batch,
            parameterized_sample_reduce,
        ) = build_parameterized_variant_tables(&lora_down_batch, &sample_reduce);
        let fused_add_rms_norm =
            crate::kernels::elementwise::compile_fused_add_rms_norm_kernel(device.as_ref(), dtype)?;
        let init_compile_count = device.compile_count();
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        debug!(
            "KernelRegistry ({dtype}) initialized in {elapsed_ms:.2}ms ({} providers, {} lazy)",
            active_providers.len(),
            lazy_pipelines.len()
        );

        Ok(Self {
            device,
            dtype,
            providers,
            active_providers,
            silu: act.silu,
            gelu_erf: act.gelu_erf,
            gelu_tanh: act.gelu_tanh,
            clip_nan_guard: act.clip_nan_guard,
            clip_nan_guard_inplace: act.clip_nan_guard_inplace,
            add: act.add,
            swiglu: act.swiglu,
            rmsnorm: act.rmsnorm,
            rmsnorm_inplace: act.rmsnorm_inplace,
            fused_add_rms_norm,
            rmsnorm_gemma: act.rmsnorm_gemma,
            rmsnorm_gated: act.rmsnorm_gated,
            layernorm: act.layernorm,
            qmv_4bit: q.qmv,
            qmv_4bit_bias: q.qmv_bias,
            gather_qmv_4bit: q.gather_qmv,
            dequant_4bit: q.dequant,
            quantize_affine4: q.quantize_affine4,
            quantize_affine8: q.quantize_affine8,
            dequant_affine8: q.dequant_affine8,
            qmv_affine8: q.qmv_affine8,
            qmv_affine8_bias: q.qmv_affine8_bias,
            dequant_mxfp4: q.dequant_mxfp4,
            qmv_mxfp4: q.qmv_mxfp4,
            dequant_fp8_e4m3: q.dequant_fp8_e4m3,
            qmv_fp8_e4m3: q.qmv_fp8_e4m3,
            embed_lookup_4bit: q.embed_lookup,
            embed_gather_4bit: q.embed_gather,
            rmsnorm_qmv: q.rmsnorm_qmv,
            swiglu_down_proj: q.swiglu_down_proj,
            gemm_4bit: q.gemm,
            gemm_4bit_bias: q.gemm_bias,
            mmq_4bit: extra.mmq_4bit,
            mmq_4bit_bias: extra.mmq_4bit_bias,
            quantize_q8_1: extra.quantize_q8_1,
            gemm_f32: q.gemm_f32,
            image_patchify_bicubic: q.image_patchify_bicubic,
            image_patchify_bilinear: q.image_patchify_bilinear,
            image_patchify_video_bicubic: q.image_patchify_video_bicubic,
            pixel_unshuffle: q.pixel_unshuffle,
            pixel_unshuffle_mean: q.pixel_unshuffle_mean,
            scatter_rows: q.scatter_rows,
            stft_mel: q.stft_mel,
            gemv_lora_a: q.gemv_lora_a,
            gemv_lora_b_add: q.gemv_lora_b_add,
            lora_down_batch,
            qmv_lora_epilogue,
            rmsnorm_qmv_lora_epilogue: extra.rmsnorm_qmv_lora_epilogue,
            moe_router: moe.moe_router,
            fused_moe_router: moe.fused_moe_router,
            router_gemv_logits: moe.router_gemv_logits,
            router_topk_group_select: moe.router_topk_group_select,
            softmax_topk: moe.softmax_topk,
            moe_topk_radix_select: extra.moe_topk_radix_select,
            sort_by_expert: moe.sort_by_expert,
            unsort: moe.unsort,
            moe_combine: moe.moe_combine,
            prerouter: moe.prerouter,
            rope_interleaved: seq.rope_interleaved,
            rope_neox: seq.rope_neox,
            mrope_interleaved: seq.mrope_interleaved,
            mrope_neox: seq.mrope_neox,
            mrope_positions: seq.mrope_positions,
            kda_recurrent: seq.kda_recurrent,
            kda_chunk: seq.kda_chunk,
            mla_decode: seq.mla_decode,
            mla_decode_dsa,
            mla_absorb_q,
            mla_decode_splitk,
            mla_decode_reduce,
            mla_prefill: seq.mla_prefill,
            mla_decode_absorbed_bf16: seq.mla_decode_absorbed_bf16,
            mla_decode_absorbed_fp8_e4m3: seq.mla_decode_absorbed_fp8_e4m3,
            gqa_decode: seq.gqa_decode,
            gqa_prefill: seq.gqa_prefill,
            gqa_decode_bf16: seq.gqa_decode_bf16,
            gqa_decode_fp8_e4m3: seq.gqa_decode_fp8_e4m3,
            short_conv1d_decode: seq.short_conv1d_decode,
            short_conv1d_prefill: seq.short_conv1d_prefill,
            argmax: seq.argmax,
            argmax_masked: seq.argmax_masked,
            sample_reduce,
            router_resolve_slots,
            stochastic_sample,
            qmm_small_m: extra.qmm_small_m,
            gather_qmm_small_m: extra.gather_qmm_small_m,
            parameterized_qmm_small_m,
            parameterized_gather_qmm_small_m,
            parameterized_lora_down_batch,
            parameterized_sample_reduce,
            init_compile_count,
            repetition_penalty: seq.repetition_penalty,
            gate_head: act.gate_head,
            kda_norm_qk: seq.kda_norm_qk,
            kda_gating: seq.kda_gating,
            kda_prologue_fused: seq.kda_prologue_fused,
            kda_recurrent_rmsnorm_gated: seq.kda_recurrent_rmsnorm_gated,
            disabled_kernels: Vec::new(),
            lazy_pipelines,
            lazy_compile_count,
            dynamic_qmm_small_m: Mutex::new(Vec::new()),
            dynamic_gather_qmm_small_m: Mutex::new(Vec::new()),
            dynamic_qmm_small_m_packed: Mutex::new(Vec::new()),
            dynamic_gather_qmm_small_m_packed: Mutex::new(Vec::new()),
            dynamic_lora_down_batch: Mutex::new(Vec::new()),
            dynamic_sample_reduce: Mutex::new(Vec::new()),
            cached_matmul_plans: std::sync::RwLock::new(None),
            dynamic_kquant: Mutex::new(Vec::new()),
            dynamic_affine8: Mutex::new(Vec::new()),
            kv_cache_write_f32_slot: std::sync::OnceLock::new(),
            mla_q4_slot: std::sync::OnceLock::new(),
            kda_chunkwise_wy: std::sync::OnceLock::new(),
            kda_recurrent_step_batch: std::sync::OnceLock::new(),
            mla_prefill_absorbed: std::sync::OnceLock::new(),
            mla_prefill_absorbed_q4: std::sync::OnceLock::new(),
            embed_gather_packed_slot: std::sync::OnceLock::new(),
            mmq_4bit_packed_slot: std::sync::OnceLock::new(),
            mmq_4bit_packed_bias_slot: std::sync::OnceLock::new(),
            gemm_tiled_slots: [const { std::sync::OnceLock::new() }; GEMM_TILED_SLOT_COUNT],
            decode_indirect: std::sync::OnceLock::new(),
        })
    }

    /// Compiles all WGSL compute shaders for F16 precision.
    ///
    /// # Errors
    /// Returns an error if the context lacks `Feature::F16` or shader compilation fails.
    #[cfg(feature = "f16")]
    pub fn new_f16(device: Arc<dyn ComputeDevice>) -> Result<Self> {
        Self::new_with_dtype(device, DType::F16)
    }

    /// Whether this build can construct an `f16` registry (`Self::new_f16`, the `f16` feature).
    ///
    /// Without it every [`KernelRegistry`] compiles `f32` pipelines, so callers holding only a
    /// kernel whose bindings carry no reflected element type (embedded SPIR-V) can still rely on
    /// `f32` activations.
    #[must_use]
    pub const fn f16_registry_available() -> bool {
        cfg!(feature = "f16")
    }

    /// Returns the active provider IDs that successfully compiled one or more pipelines.
    #[must_use]
    pub fn active_providers(&self) -> &[ProviderId] {
        &self.active_providers
    }

    /// Returns a reference to the provider registry.
    #[must_use]
    pub const fn providers(&self) -> &KernelProviderRegistry {
        &self.providers
    }

    /// Returns the number of named pipelines registered with lazy [`std::sync::OnceLock`] compilation (`L139.D.2`).
    #[must_use]
    pub const fn lazy_pipeline_count(&self) -> usize {
        self.lazy_pipelines.len()
    }

    /// Returns the number of lazy [`std::sync::OnceLock`] named pipelines that have been compiled so far (`L139.D.2`).
    #[must_use]
    pub fn initialized_lazy_pipeline_count(&self) -> usize {
        self.lazy_pipelines
            .iter()
            .filter(|p| p.is_initialized())
            .count()
    }

    /// Returns `true` if the lazy [`std::sync::OnceLock`] pipeline with `id` has already been compiled (`L139.D.2`).
    #[must_use]
    pub fn is_lazy_pipeline_initialized(&self, id: KernelId) -> bool {
        self.lazy_pipelines
            .iter()
            .any(|p| p.id() == id && p.is_initialized())
    }

    pub(crate) fn lazy_pipeline_arc(&self, id: KernelId) -> Option<Arc<LazyComputeKernel>> {
        self.lazy_pipelines.iter().find(|p| p.id() == id).cloned()
    }

    pub(crate) fn new_lazy_kernel<F>(
        id: KernelId,
        workgroup_size_hint: [u32; 3],
        compile_fn: F,
    ) -> Arc<LazyComputeKernel>
    where
        F: Fn() -> Result<Arc<dyn ComputeKernel>> + Send + Sync + 'static,
    {
        Arc::new(LazyComputeKernel::new(
            id,
            workgroup_size_hint,
            Arc::new(AtomicUsize::new(0)),
            compile_fn,
        ))
    }

    /// Fallibly compiles (or returns the cached) lazy [`std::sync::OnceLock`] pipeline matching `id` (`L139.D.2`).
    ///
    /// # Errors
    /// Returns [`Error::Compute`] if `id` is disabled, unknown, or fails to compile on the device.
    pub fn try_get_lazy_pipeline(&self, id: KernelId) -> Result<Arc<dyn ComputeKernel>> {
        if self.disabled_kernels.contains(&id.as_str()) {
            return Err(Error::Compute(format!(
                "{id} kernel is disabled on this registry"
            )));
        }
        for lazy in &self.lazy_pipelines {
            if lazy.id() == id {
                return lazy.try_compile();
            }
        }
        Err(Error::Compute(format!("unknown lazy pipeline id: {id}")))
    }

    pub(crate) fn init_once_cell<'a, T, F>(
        &'a self,
        cell: &'a std::sync::OnceLock<T>,
        count: usize,
        compile: F,
    ) -> Result<&'a T>
    where
        F: FnOnce(&dyn ComputeDevice) -> Result<T>,
    {
        if let Some(val) = cell.get() {
            return Ok(val);
        }
        let val = compile(self.device.as_ref())?;
        match cell.set(val) {
            Ok(()) => {
                self.lazy_compile_count.fetch_add(count, Ordering::AcqRel);
            }
            Err(_existing) => {
                debug!("OnceLock initialized concurrently");
            }
        }
        cell.get()
            .ok_or_else(|| Error::Compute("OnceLock missing after init".into()))
    }

    /// Compiles all deferred [`std::sync::OnceLock`] pipelines and parameterized variants (`L139.D.2`).
    ///
    /// # Errors
    /// Returns [`Error`] if any deferred pipeline fails to compile.
    pub fn warm_all_lazy_pipelines(&self) -> Result<usize> {
        let mut count = 0usize;
        for lazy in &self.lazy_pipelines {
            lazy.try_compile()?;
            count += 1;
        }
        for &((tile_m, group_size), _) in &self.parameterized_qmm_small_m {
            self.qmm_small_m_variant(tile_m, group_size)?;
            count += 1;
        }
        for &((tile_m, group_size), _) in &self.parameterized_gather_qmm_small_m {
            self.gather_qmm_small_m_variant(tile_m, group_size)?;
            count += 1;
        }
        for &(rank, _) in &self.parameterized_lora_down_batch {
            self.lora_down_batch_variant(rank)?;
            count += 1;
        }
        for &(top_k, _) in &self.parameterized_sample_reduce {
            self.sample_reduce_variant(top_k)?;
            count += 1;
        }
        self.decode_indirect_kernels()?;
        count += plan_table::DECODE_INDIRECT_PIPELINE_COUNT;
        Ok(count)
    }

    /// Creates a lazy [`crate::kernels::SelfHostedKernelSuite`] sharing this registry's `OnceLock` pipelines (`L139.D.2`).
    #[must_use]
    pub fn self_hosted_suite(&self) -> crate::kernels::SelfHostedKernelSuite {
        crate::kernels::SelfHostedKernelSuite::from_registry(self)
    }

    /// Resolves the [`MatmulPlan`] for token count `m` and `weight_scheme`, honoring [`Self::disable_kernel`] (`L137.A.1`).
    #[must_use]
    pub fn matmul_plan(&self, m: usize, weight_scheme: flm_common::WeightScheme) -> MatmulPlan {
        match MatmulPlan::resolve(m, weight_scheme, self.device.caps()) {
            MatmulPlan::Mmv => MatmulPlan::Mmv,
            MatmulPlan::SmallMMmq if self.has_kernel("qmm_small_m") => MatmulPlan::SmallMMmq,
            MatmulPlan::CoopMat2Direct if self.has_kernel(KERNEL_ID_QMM_COOPMAT2_DIRECT) => {
                MatmulPlan::CoopMat2Direct
            }
            MatmulPlan::CoopMat16 | MatmulPlan::CoopMat2Direct if self.has_kernel("qmm_4bit") => {
                MatmulPlan::CoopMat16
            }
            MatmulPlan::CoopMat16 | MatmulPlan::CoopMat2Direct
                if self.device.caps().has_integer_dot_product && self.has_kernel("mmq_4bit") =>
            {
                MatmulPlan::IntegerMmq
            }
            MatmulPlan::SimdgroupMatrix8 if self.has_kernel("qmm_4bit") => {
                MatmulPlan::SimdgroupMatrix8
            }
            MatmulPlan::IntegerMmq if self.has_kernel("mmq_4bit") => MatmulPlan::IntegerMmq,
            MatmulPlan::SmallMMmq
            | MatmulPlan::CoopMat16
            | MatmulPlan::CoopMat2Direct
            | MatmulPlan::SimdgroupMatrix8
            | MatmulPlan::IntegerMmq
            | MatmulPlan::HandTiledWgsl => MatmulPlan::HandTiledWgsl,
        }
    }

    /// Dispatches quantized matrix multiplication (`C = A @ W^T`) according to [`Self::matmul_plan`] (`L137.A.1`).
    ///
    /// # Errors
    /// Returns [`Error`] if kernel execution or dimension validation fails.
    pub fn dispatch_matmul_plan(
        &self,
        tensors: &crate::kernels::gemm::GemmTensors<'_>,
        m: usize,
        n: usize,
        k: usize,
        weight_scheme: flm_common::WeightScheme,
    ) -> Result<MatmulPlan> {
        lazy::dispatch_matmul_plan_impl(self, tensors, m, n, k, weight_scheme)
    }

    /// Disable a specific kernel identifier (simulating a device lacking support for that kernel).
    pub fn disable_kernel(&mut self, kernel_id: &'static str) {
        if !self.disabled_kernels.contains(&kernel_id) {
            self.disabled_kernels.push(kernel_id);
        }
    }

    /// Check whether a named compute kernel is available and enabled on this registry.
    #[must_use]
    pub fn has_kernel(&self, kernel_id: &str) -> bool {
        !self.disabled_kernels.contains(&kernel_id)
            && (KNOWN_IDS.contains(&kernel_id)
                || kernel_id == ID_MLA_DECODE_DSA.as_str()
                || kernel_id == ID_ROUTER_GEMV_LOGITS.as_str()
                || kernel_id == ID_ROUTER_TOPK_GROUP_SELECT.as_str()
                || self
                    .lazy_pipelines
                    .iter()
                    .any(|p| p.id().as_str() == kernel_id))
    }

    /// Verify that all required compute kernels for a [`flm_common::WeightScheme`] are available on this registry.
    ///
    /// # Errors
    /// Returns the missing kernel identifier (`&'static str`) if the scheme is not supported.
    pub fn supports_weight_scheme(
        &self,
        scheme: flm_common::WeightScheme,
    ) -> core::result::Result<(), &'static str> {
        for &kernel_id in crate::kernels::mxfp4_fp8::required_kernels_for_scheme(scheme) {
            if !self.has_kernel(kernel_id) {
                return Err(kernel_id);
            }
        }
        Ok(())
    }

    /// Records a typed compute dispatch without allocation.
    ///
    /// # Errors
    /// Returns a [`DeviceError`] if recording or parameter validation fails on the recorder.
    #[inline]
    pub fn dispatch_with<P: ShaderType>(
        &self,
        recorder: &mut dyn CommandRecorder,
        kernel: &dyn ComputeKernel,
        grid: Dispatch,
        bindings: &[BufferRef<'_>],
        params: &P,
    ) -> core::result::Result<(), DeviceError> {
        dispatch_with(recorder, kernel, grid, bindings, params)
    }

    /// Returns the number of uncached kernel compilations after [`KernelRegistry`] initialization (`L83.G.1`).
    #[must_use]
    pub fn compile_count_after_init(&self) -> usize {
        let accounted = self
            .init_compile_count
            .saturating_add(self.lazy_compile_count.load(Ordering::Acquire));
        self.device.compile_count().saturating_sub(accounted)
    }

    /// Retrieve or lazily compile the `ID_QMM_SMALL_M` variant matching `(tile_m, group_size)` (`L83.G.1` / `L139.D.2`).
    ///
    /// # Errors
    /// Returns [`Error::Compute`] if disabled, invalid, or compilation fails.
    pub fn qmm_small_m_variant(
        &self,
        tile_m: u32,
        group_size: u32,
    ) -> Result<Arc<dyn ComputeKernel>> {
        lazy::resolve_small_m_variant(
            self,
            "qmm_small_m",
            crate::kernels::sampling::ID_QMM_SMALL_M,
            (tile_m, group_size),
            &self.parameterized_qmm_small_m,
            &self.dynamic_qmm_small_m,
            crate::kernels::sampling::compile_qmm_small_m_kernel,
        )
    }

    /// Retrieve or lazily compile the `ID_GATHER_QMM_SMALL_M` variant matching `(tile_m, group_size)` (`L83.G.1` / `L139.D.2`).
    ///
    /// # Errors
    /// Returns [`Error::Compute`] if disabled, invalid, or compilation fails.
    pub fn gather_qmm_small_m_variant(
        &self,
        tile_m: u32,
        group_size: u32,
    ) -> Result<Arc<dyn ComputeKernel>> {
        lazy::resolve_small_m_variant(
            self,
            "gather_qmm_small_m",
            crate::kernels::sampling::ID_GATHER_QMM_SMALL_M,
            (tile_m, group_size),
            &self.parameterized_gather_qmm_small_m,
            &self.dynamic_gather_qmm_small_m,
            crate::kernels::sampling::compile_gather_qmm_small_m_kernel,
        )
    }

    /// Retrieve or lazily compile the `ID_QMM_SMALL_M_PACKED` variant matching `(tile_m, group_size)` (`L180.A`).
    ///
    /// # Errors
    /// Returns [`Error::Compute`] if disabled, invalid, or compilation fails.
    pub fn qmm_small_m_packed_variant(
        &self,
        tile_m: u32,
        group_size: u32,
    ) -> Result<Arc<dyn ComputeKernel>> {
        lazy::resolve_packed_small_m_variant(
            self,
            "qmm_small_m",
            (tile_m, group_size),
            &self.dynamic_qmm_small_m_packed,
            crate::kernels::sampling::compile_qmm_small_m_packed_kernel,
        )
    }

    /// Retrieve or lazily compile the `ID_GATHER_QMM_SMALL_M_PACKED` variant matching `(tile_m, group_size)` (`L180.A`).
    ///
    /// # Errors
    /// Returns [`Error::Compute`] if disabled, invalid, or compilation fails.
    pub fn gather_qmm_small_m_packed_variant(
        &self,
        tile_m: u32,
        group_size: u32,
    ) -> Result<Arc<dyn ComputeKernel>> {
        lazy::resolve_packed_small_m_variant(
            self,
            "gather_qmm_small_m",
            (tile_m, group_size),
            &self.dynamic_gather_qmm_small_m_packed,
            crate::kernels::sampling::compile_gather_qmm_small_m_packed_kernel,
        )
    }

    /// Retrieve or lazily compile the `ID_LORA_DOWN_BATCH` variant matching `rank` (`L83.G.1` / `L139.D.2`).
    ///
    /// # Errors
    /// Returns [`Error::Compute`] if disabled, invalid, or compilation fails.
    pub fn lora_down_batch_variant(&self, rank: u32) -> Result<Arc<dyn ComputeKernel>> {
        validate_lora_down_batch_variant_rank(self.has_kernel("lora_down_batch"), rank)?;
        lazy::resolve_u32_variant(
            self,
            rank,
            &self.parameterized_lora_down_batch,
            &self.dynamic_lora_down_batch,
            crate::kernels::gemv_lora::compile_lora_down_batch_with_rank,
        )
    }

    /// Retrieve or lazily compile the `ID_SAMPLE_REDUCE` variant matching `top_k` (`L83.G.1` / `L139.D.2`).
    ///
    /// # Errors
    /// Returns [`Error::Compute`] if disabled, invalid, or compilation fails.
    pub fn sample_reduce_variant(&self, top_k: u32) -> Result<Arc<dyn ComputeKernel>> {
        validate_sample_reduce_variant_top_k(self.has_kernel("sample_reduce"), top_k)?;
        lazy::resolve_u32_variant(
            self,
            top_k,
            &self.parameterized_sample_reduce,
            &self.dynamic_sample_reduce,
            crate::kernels::sampling::compile_sample_reduce_with_top_k,
        )
    }

    /// Binds a session-resolved [`CachedMatmulPlanTable`] onto this registry (`L140.A.1`).
    pub fn set_cached_matmul_plans(&self, table: Arc<CachedMatmulPlanTable>) {
        match self.cached_matmul_plans.write() {
            Ok(mut guard) => *guard = Some(table),
            Err(poisoned) => *poisoned.into_inner() = Some(table),
        }
    }

    /// Returns the currently bound [`CachedMatmulPlanTable`], if any (`L140.A.1`).
    #[must_use]
    pub fn cached_matmul_plans(&self) -> Option<Arc<CachedMatmulPlanTable>> {
        match self.cached_matmul_plans.read() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    /// Looks up the cached [`MatmulPlan`] for `(layer_idx, kind, m_tokens)`, falling back to [`Self::matmul_plan`] (`L140.A.1`).
    #[must_use]
    pub fn cached_or_resolve_plan(
        &self,
        layer_idx: Option<usize>,
        kind: MatmulProjectionKind,
        m_tokens: usize,
        weight_scheme: flm_common::WeightScheme,
    ) -> MatmulPlan {
        if let Some(table) = self.cached_matmul_plans()
            && let Some(plan) = table.get_for_m(layer_idx, kind, m_tokens)
        {
            return plan;
        }
        self.matmul_plan(m_tokens, weight_scheme)
    }

    /// Dispatches GPU radix-select MoE top-k router (`L148.A.2`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Compute`] if execution fails.
    pub fn moe_topk_radix_select(
        &self,
        scores: &GpuTensor,
        out_indices: &GpuTensor,
        out_weights: &GpuTensor,
        top_k: usize,
        norm_topk: bool,
    ) -> Result<()> {
        crate::kernels::router::router_moe_topk_radix_select_gpu(
            self.moe_topk_radix_select.as_ref(),
            scores,
            out_indices,
            out_weights,
            top_k,
            norm_topk,
        )
    }

    /// Dispatches the 5-binding indexed Sparse MLA decode kernel (`ID_MLA_DECODE_DSA`, `L158.C.2`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dimension validation or GPU execution fails.
    pub fn mla_decode_dsa(&self, args: &crate::kernels::mla::MlaDecodeDsaArgs<'_>) -> Result<()> {
        crate::kernels::mla::mla_decode_dsa_gpu(self.mla_decode_dsa.as_ref(), args)
    }
}

struct ExtraLazyKernels {
    mmq_4bit: Arc<dyn ComputeKernel>,
    mmq_4bit_bias: Arc<dyn ComputeKernel>,
    quantize_q8_1: Arc<dyn ComputeKernel>,
    rmsnorm_qmv_lora_epilogue: Arc<dyn ComputeKernel>,
    moe_topk_radix_select: Arc<dyn ComputeKernel>,
    qmm_small_m: Arc<dyn ComputeKernel>,
    gather_qmm_small_m: Arc<dyn ComputeKernel>,
}

fn register_extra_lazy_kernels(
    ctx: &mut KernelBuildContext<'_>,
    compile_dev: &Arc<dyn ComputeDevice>,
    device: &Arc<dyn ComputeDevice>,
    dtype: DType,
) -> ExtraLazyKernels {
    use crate::kernels::{
        router::{ID_MOE_TOPK_RADIX_SELECT, compile_moe_topk_radix_select_kernel},
        sampling::{
            ID_GATHER_QMM_SMALL_M, ID_QMM_SMALL_M, compile_gather_qmm_small_m_kernel,
            compile_qmm_small_m_kernel,
        },
    };
    let dev_mmq = Arc::clone(compile_dev);
    let mmq_4bit = ctx.register_lazy_fn(ID_MMQ, [256, 1, 1], move || {
        compile_mmq_kernel(dev_mmq.as_ref(), dtype, false)
    });
    let dev_mmq_bias = Arc::clone(compile_dev);
    let mmq_4bit_bias = ctx.register_lazy_fn(ID_MMQ_BIAS, [256, 1, 1], move || {
        compile_mmq_kernel(dev_mmq_bias.as_ref(), dtype, true)
    });
    let dev_q8 = Arc::clone(compile_dev);
    let quantize_q8_1 = ctx.register_lazy_fn(
        crate::kernels::q8_1::ID_QUANTIZE_Q8_1,
        [crate::kernels::q8_1::QUANTIZE_Q8_1_WORKGROUP_SIZE, 1, 1],
        move || crate::kernels::q8_1::compile_quantize_q8_1_kernel(dev_q8.as_ref()),
    );
    let dev_rms_lora = Arc::clone(compile_dev);
    let rmsnorm_qmv_lora_epilogue = ctx.register_lazy_fn(
        crate::kernels::gemv_lora::ID_RMSNORM_QMV_LORA_EPILOGUE,
        [64, 1, 1],
        move || compile_rmsnorm_qmv_lora_epilogue_kernel(dev_rms_lora.as_ref()),
    );
    let dev_radix = Arc::clone(device);
    let moe_topk_radix_select =
        ctx.register_lazy_fn(ID_MOE_TOPK_RADIX_SELECT, [64, 1, 1], move || {
            compile_moe_topk_radix_select_kernel(dev_radix.as_ref(), 64)
        });
    let dev_qmm_small = Arc::clone(device);
    let qmm_small_m = ctx.register_lazy_fn(ID_QMM_SMALL_M, [64, 1, 1], move || {
        compile_qmm_small_m_kernel(dev_qmm_small.as_ref(), 8, 32)
    });
    let dev_gather_small = Arc::clone(device);
    let gather_qmm_small_m = ctx.register_lazy_fn(ID_GATHER_QMM_SMALL_M, [64, 1, 1], move || {
        compile_gather_qmm_small_m_kernel(dev_gather_small.as_ref(), 8, 32)
    });
    ExtraLazyKernels {
        mmq_4bit,
        mmq_4bit_bias,
        quantize_q8_1,
        rmsnorm_qmv_lora_epilogue,
        moe_topk_radix_select,
        qmm_small_m,
        gather_qmm_small_m,
    }
}

mod trace;
pub use trace::*;
