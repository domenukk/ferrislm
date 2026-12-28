//! Operation test and performance matrix (`L142.D.1`, `docs/design/llama_cpp_parity.md` §12.4).
//!
//! Enforces dual-path parity (GPU execution vs CPU reference) across all registered
//! kernel variants, shape grids, and data types with calibrated tolerances.

#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_common::{DType, Error, Result, Shape};
use flm_quant::{bf16_bits_to_f32, f32_to_bf16_bits};
use gpu_compute::{device::ComputeDevice, dispatch::Dispatch, kernel::KernelId};

use crate::{
    CpuDevice, GpuTensor,
    kernels::{
        affine8::{ID_DEQUANT_AFFINE8, ID_QMV_AFFINE8, ID_QMV_AFFINE8_BIAS, ID_QUANTIZE_AFFINE8},
        attention_gqa::{ID_GQA_DECODE, ID_GQA_PREFILL},
        conv::{ID_SHORT_CONV1D_DECODE, ID_SHORT_CONV1D_PREFILL},
        dispatch_kernel_sync,
        elementwise::{
            ID_ADD, ID_CLIP_NAN_GUARD, ID_CLIP_NAN_GUARD_INPLACE, ID_GELU_ERF, ID_GELU_TANH,
            ID_SILU, ID_SWIGLU,
        },
        embed_gather::ID_EMBED_GATHER_4BIT,
        gemm::{GemmCpuInputs, ID_GEMM, ID_GEMM_BIAS, gemm_cpu},
        gemm_f32::ID_GEMM_F32,
        gemv_lora::{
            ID_GEMV_LORA_A, ID_GEMV_LORA_B_ADD, ID_LORA_DOWN_BATCH, ID_QMV_LORA_EPILOGUE,
            ID_RMSNORM_QMV_LORA_EPILOGUE,
        },
        image_patchify::{
            ID_IMAGE_PATCHIFY_BICUBIC, ID_IMAGE_PATCHIFY_BILINEAR, ID_IMAGE_PATCHIFY_VIDEO_BICUBIC,
        },
        kda::{
            ID_GATE_HEAD, ID_KDA_CHUNK, ID_KDA_CHUNKWISE_WY, ID_KDA_GATING, ID_KDA_NORM_QK,
            ID_KDA_PROLOGUE_FUSED, ID_KDA_RECURRENT, ID_KDA_RECURRENT_RMSNORM_GATED,
            ID_KDA_RECURRENT_STEP_KERNEL,
        },
        kv_precision::ID_KV_CACHE_WRITE_F32,
        mla::{
            ID_MLA_ABSORB_Q, ID_MLA_DECODE, ID_MLA_DECODE_DSA, ID_MLA_DECODE_REDUCE,
            ID_MLA_DECODE_SPLITK, ID_MLA_PREFILL,
        },
        moe::{ID_MOE_COMBINE, ID_MOE_ROUTER, ID_SORT_BY_EXPERT, ID_UNSORT},
        mrope_positions::ID_MROPE_POSITIONS,
        norm::{
            ID_FUSED_ADD_RMS_NORM, ID_LAYERNORM, ID_RMSNORM, ID_RMSNORM_GATED, ID_RMSNORM_GEMMA,
            ID_RMSNORM_INPLACE,
        },
        pixel_unshuffle::{ID_PIXEL_UNSHUFFLE, ID_PIXEL_UNSHUFFLE_MEAN},
        prerouter::ID_PREROUTER,
        q8_1::ID_QUANTIZE_Q8_1,
        qgemm::{
            ID_DEQUANT_4BIT, ID_EMBED_LOOKUP_4BIT, ID_GATHER_QMV_4BIT, ID_MMQ, ID_MMQ_BIAS,
            ID_MMQ_PACKED, ID_MMQ_PACKED_BIAS, ID_QMV_4BIT, ID_QMV_4BIT_BIAS, ID_RMSNORM_QMV,
            ID_SWIGLU_DOWN_PROJ, MmqBlockFormat, MmqPackedTensors, mmq_packed_cpu, mmq_packed_gpu,
        },
        quantize::ID_QUANTIZE_AFFINE4,
        rope::{ID_MROPE_INTERLEAVED, ID_MROPE_NEOX, ID_ROPE_INTERLEAVED, ID_ROPE_NEOX},
        router::{
            ID_FUSED_MOE_ROUTER, ID_MOE_TOPK_RADIX_SELECT, ID_ROUTER_GEMV_LOGITS,
            ID_ROUTER_TOPK_GROUP_SELECT, ID_SOFTMAX_TOPK,
        },
        sampling::{
            GatherQmmSmallMParams, ID_ARGMAX, ID_ARGMAX_MASKED, ID_GATHER_QMM_SMALL_M,
            ID_GATHER_QMM_SMALL_M_PACKED, ID_QMM_SMALL_M, ID_QMM_SMALL_M_PACKED,
            ID_REPETITION_PENALTY, ID_ROUTER_RESOLVE_SLOTS, ID_SAMPLE_REDUCE, ID_STOCHASTIC_SAMPLE,
            QmmSmallMParams,
        },
        scatter_rows::ID_SCATTER_ROWS,
        stft_mel::ID_STFT_MEL,
    },
    registry::KernelRegistry,
};

const VARIANT_QMM_SMALL_M_PACKED: &str = "qmm_small_m_packed";
const VARIANT_GATHER_QMM_SMALL_M_PACKED: &str = "gather_qmm_small_m_packed";
const PACKED_SMALL_M_TILE_M: u32 = 8;
const PACKED_SMALL_M_GROUP_SIZE: u32 = 64;
const PACKED_SMALL_M_OUT_DIM: usize = 16;
const PACKED_SMALL_M_OUT_DIM_U32: u32 = 16;
const PACKED_SMALL_M_IN_DIM: usize = 128;
const PACKED_SMALL_M_IN_DIM_U32: u32 = 128;
const PACKED_SMALL_M_WORDS_PER_ROW: usize = PACKED_SMALL_M_IN_DIM.div_euclid(8);
const PACKED_SMALL_M_GROUPS_PER_ROW: usize =
    PACKED_SMALL_M_IN_DIM.div_euclid(PACKED_SMALL_M_GROUP_SIZE as usize);
const PACKED_DENSE_M_ROWS: usize = 8;
const PACKED_DENSE_M_ROWS_U32: u32 = 8;
const PACKED_GATHER_M_ROWS: usize = 4;
const PACKED_GATHER_M_ROWS_U32: u32 = 4;
const PACKED_GATHER_NUM_EXPERTS: usize = 3;
const PACKED_GATHER_NUM_EXPERTS_U32: u32 = 3;
const PACKED_GATHER_UNIQUE_SLOTS: [u32; 2] = [2, 0];
const PACKED_GATHER_TOKEN_MASKS: [u32; 2] = [0b1011, 0b1101];
const PACKED_GATHER_NUM_UNIQUE: usize = PACKED_GATHER_UNIQUE_SLOTS.len();
const PACKED_GATHER_NUM_UNIQUE_U32: u32 = 2;
const BF16_HIGH_SHIFT: u32 = 16;

/// A single operation test case within the operation matrix (`L142.D.1`).
#[derive(Debug, Clone, PartialEq)]
pub struct OpCase {
    /// Canonical kernel identifier.
    pub kernel_id: KernelId,
    /// Human-readable variant description.
    pub variant: &'static str,
    /// Primary input dimension.
    pub size: usize,
    /// Element data type.
    pub dtype: DType,
    /// Relative L2 tolerance between CPU reference and GPU output.
    pub tolerance: f32,
}

impl OpCase {
    /// Creates a new `OpCase`.
    #[must_use]
    pub const fn new(
        kernel_id: KernelId,
        variant: &'static str,
        size: usize,
        dtype: DType,
        tolerance: f32,
    ) -> Self {
        Self {
            kernel_id,
            variant,
            size,
            dtype,
            tolerance,
        }
    }
}

/// Comprehensive static table of all registered `flm-ops` kernel variants (`L142.D.1`).
pub const OP_CASES: &[OpCase] = &[
    OpCase::new(ID_ADD, "vector_add_f32", 1024, DType::F32, 1e-6),
    OpCase::new(ID_CLIP_NAN_GUARD, "clip_nan_f32", 1024, DType::F32, 1e-6),
    OpCase::new(
        ID_CLIP_NAN_GUARD_INPLACE,
        "clip_nan_inplace_f32",
        1024,
        DType::F32,
        1e-6,
    ),
    OpCase::new(ID_GELU_ERF, "gelu_erf_f32", 1024, DType::F32, 1e-5),
    OpCase::new(ID_GELU_TANH, "gelu_tanh_f32", 1024, DType::F32, 1e-5),
    OpCase::new(ID_SILU, "silu_f32", 1024, DType::F32, 1e-5),
    OpCase::new(ID_SWIGLU, "swiglu_f32", 1024, DType::F32, 1e-5),
    OpCase::new(ID_RMSNORM, "rmsnorm_f32", 1024, DType::F32, 1e-5),
    OpCase::new(
        ID_RMSNORM_INPLACE,
        "rmsnorm_inplace_f32",
        1024,
        DType::F32,
        1e-5,
    ),
    OpCase::new(
        ID_FUSED_ADD_RMS_NORM,
        "fused_add_rmsnorm_f32",
        1024,
        DType::F32,
        1e-5,
    ),
    OpCase::new(
        ID_RMSNORM_GEMMA,
        "rmsnorm_gemma_f32",
        1024,
        DType::F32,
        1e-5,
    ),
    OpCase::new(
        ID_RMSNORM_GATED,
        "rmsnorm_gated_f32",
        1024,
        DType::F32,
        1e-5,
    ),
    OpCase::new(ID_LAYERNORM, "layernorm_f32", 1024, DType::F32, 1e-5),
    OpCase::new(ID_QMV_4BIT, "qmv_4bit_f32", 2048, DType::F32, 5e-3),
    OpCase::new(
        ID_QMV_4BIT_BIAS,
        "qmv_4bit_bias_f32",
        2048,
        DType::F32,
        5e-3,
    ),
    OpCase::new(
        ID_GATHER_QMV_4BIT,
        "gather_qmv_4bit_f32",
        2048,
        DType::F32,
        5e-3,
    ),
    OpCase::new(ID_DEQUANT_4BIT, "dequant_4bit_f32", 2048, DType::F32, 5e-3),
    OpCase::new(
        ID_DEQUANT_AFFINE8,
        "dequant_affine8_f32",
        1024,
        DType::F32,
        1e-3,
    ),
    OpCase::new(ID_QMV_AFFINE8, "qmv_affine8_f32", 1024, DType::F32, 1e-3),
    OpCase::new(
        ID_QMV_AFFINE8_BIAS,
        "qmv_affine8_bias_f32",
        1024,
        DType::F32,
        1e-3,
    ),
    OpCase::new(
        ID_QUANTIZE_AFFINE4,
        "quantize_affine4_f32",
        1024,
        DType::F32,
        5e-3,
    ),
    OpCase::new(
        ID_QUANTIZE_AFFINE8,
        "quantize_affine8_f32",
        1024,
        DType::F32,
        1e-3,
    ),
    OpCase::new(
        ID_EMBED_LOOKUP_4BIT,
        "embed_lookup_4bit",
        128,
        DType::U32,
        1e-6,
    ),
    OpCase::new(
        ID_EMBED_GATHER_4BIT,
        "embed_gather_4bit",
        128,
        DType::U32,
        1e-6,
    ),
    OpCase::new(ID_RMSNORM_QMV, "rmsnorm_qmv_f32", 1024, DType::F32, 5e-3),
    OpCase::new(
        ID_SWIGLU_DOWN_PROJ,
        "swiglu_down_proj_f32",
        1024,
        DType::F32,
        5e-3,
    ),
    OpCase::new(ID_GEMM, "gemm_4bit_m16", 1024, DType::F32, 5e-3),
    OpCase::new(ID_GEMM_BIAS, "gemm_4bit_bias_m16", 1024, DType::F32, 5e-3),
    OpCase::new(ID_MMQ, "mmq_4bit_m16", 1024, DType::F32, 5e-3),
    OpCase::new(ID_MMQ_BIAS, "mmq_4bit_bias_m16", 1024, DType::F32, 5e-3),
    OpCase::new(ID_MMQ_PACKED, "mmq_4bit_packed_m16", 1024, DType::F32, 5e-3),
    OpCase::new(
        ID_MMQ_PACKED_BIAS,
        "mmq_4bit_packed_bias_m16",
        1024,
        DType::F32,
        5e-3,
    ),
    OpCase::new(
        ID_QUANTIZE_Q8_1,
        "quantize_q8_1_f32",
        1024,
        DType::F32,
        1e-3,
    ),
    OpCase::new(ID_GEMM_F32, "gemm_f32_m16", 512, DType::F32, 1e-5),
    OpCase::new(
        ID_IMAGE_PATCHIFY_BICUBIC,
        "image_patchify_bicubic",
        512,
        DType::F32,
        1e-4,
    ),
    OpCase::new(
        ID_IMAGE_PATCHIFY_BILINEAR,
        "image_patchify_bilinear",
        512,
        DType::F32,
        1e-4,
    ),
    OpCase::new(
        ID_IMAGE_PATCHIFY_VIDEO_BICUBIC,
        "image_patchify_video",
        512,
        DType::F32,
        1e-4,
    ),
    OpCase::new(ID_PIXEL_UNSHUFFLE, "pixel_unshuffle", 512, DType::F32, 1e-6),
    OpCase::new(
        ID_PIXEL_UNSHUFFLE_MEAN,
        "pixel_unshuffle_mean",
        512,
        DType::F32,
        1e-6,
    ),
    OpCase::new(ID_SCATTER_ROWS, "scatter_rows", 256, DType::F32, 1e-6),
    OpCase::new(ID_STFT_MEL, "stft_mel", 512, DType::F32, 1e-4),
    OpCase::new(ID_GEMV_LORA_A, "gemv_lora_a", 512, DType::F32, 1e-5),
    OpCase::new(ID_GEMV_LORA_B_ADD, "gemv_lora_b_add", 512, DType::F32, 1e-5),
    OpCase::new(ID_LORA_DOWN_BATCH, "lora_down_batch", 512, DType::F32, 1e-5),
    OpCase::new(
        ID_QMV_LORA_EPILOGUE,
        "qmv_lora_epilogue",
        512,
        DType::F32,
        5e-3,
    ),
    OpCase::new(
        ID_RMSNORM_QMV_LORA_EPILOGUE,
        "rmsnorm_qmv_lora_epilogue",
        512,
        DType::F32,
        5e-3,
    ),
    OpCase::new(ID_MOE_ROUTER, "moe_router_sigmoid", 128, DType::F32, 1e-5),
    OpCase::new(
        ID_FUSED_MOE_ROUTER,
        "fused_moe_router",
        128,
        DType::F32,
        1e-5,
    ),
    OpCase::new(
        ID_ROUTER_GEMV_LOGITS,
        "router_gemv_logits",
        128,
        DType::F32,
        1e-5,
    ),
    OpCase::new(
        ID_ROUTER_TOPK_GROUP_SELECT,
        "router_topk_group_select",
        128,
        DType::F32,
        1e-5,
    ),
    OpCase::new(ID_SOFTMAX_TOPK, "softmax_topk", 64, DType::F32, 1e-5),
    OpCase::new(
        ID_MOE_TOPK_RADIX_SELECT,
        "moe_topk_radix_select",
        256,
        DType::F32,
        1e-5,
    ),
    OpCase::new(ID_SORT_BY_EXPERT, "sort_by_expert", 128, DType::U32, 1e-6),
    OpCase::new(ID_UNSORT, "unsort", 128, DType::U32, 1e-6),
    OpCase::new(ID_MOE_COMBINE, "moe_combine", 512, DType::F32, 1e-5),
    OpCase::new(ID_PREROUTER, "prerouter_mlp", 128, DType::F32, 1e-5),
    OpCase::new(
        ID_ROPE_INTERLEAVED,
        "rope_interleaved",
        256,
        DType::F32,
        1e-5,
    ),
    OpCase::new(ID_ROPE_NEOX, "rope_neox", 256, DType::F32, 1e-5),
    OpCase::new(
        ID_MROPE_INTERLEAVED,
        "mrope_interleaved",
        256,
        DType::F32,
        1e-5,
    ),
    OpCase::new(ID_MROPE_NEOX, "mrope_neox", 256, DType::F32, 1e-5),
    OpCase::new(ID_MROPE_POSITIONS, "mrope_positions", 256, DType::U32, 1e-6),
    OpCase::new(ID_KDA_RECURRENT, "kda_recurrent", 128, DType::F32, 1e-5),
    OpCase::new(ID_KDA_CHUNK, "kda_chunk", 128, DType::F32, 1e-5),
    OpCase::new(
        ID_KDA_CHUNKWISE_WY,
        "kda_chunkwise_wy",
        128,
        DType::F32,
        1e-5,
    ),
    OpCase::new(
        ID_KDA_RECURRENT_RMSNORM_GATED,
        "kda_recurrent_rmsnorm_gated",
        128,
        DType::F32,
        1e-5,
    ),
    OpCase::new(
        ID_KDA_RECURRENT_STEP_KERNEL,
        "kda_recurrent_step_kernel",
        128,
        DType::F32,
        1e-5,
    ),
    OpCase::new(ID_KDA_NORM_QK, "kda_norm_qk", 128, DType::F32, 1e-5),
    OpCase::new(ID_KDA_GATING, "kda_gating", 128, DType::F32, 1e-5),
    OpCase::new(
        ID_KDA_PROLOGUE_FUSED,
        "kda_prologue_fused",
        128,
        DType::F32,
        1e-5,
    ),
    OpCase::new(ID_GATE_HEAD, "gate_head", 128, DType::F32, 1e-5),
    OpCase::new(ID_MLA_DECODE, "mla_decode", 256, DType::F32, 1e-4),
    OpCase::new(ID_MLA_DECODE_DSA, "mla_decode_dsa", 256, DType::F32, 1e-4),
    OpCase::new(ID_MLA_ABSORB_Q, "mla_absorb_q", 256, DType::F32, 1e-5),
    OpCase::new(
        ID_MLA_DECODE_SPLITK,
        "mla_decode_splitk",
        256,
        DType::F32,
        1e-4,
    ),
    OpCase::new(
        ID_MLA_DECODE_REDUCE,
        "mla_decode_reduce",
        256,
        DType::F32,
        1e-5,
    ),
    OpCase::new(ID_MLA_PREFILL, "mla_prefill", 256, DType::F32, 1e-4),
    OpCase::new(ID_GQA_DECODE, "gqa_decode", 256, DType::F32, 1e-4),
    OpCase::new(ID_GQA_PREFILL, "gqa_prefill", 256, DType::F32, 1e-4),
    OpCase::new(
        ID_KV_CACHE_WRITE_F32,
        "kv_cache_write_f32",
        256,
        DType::F32,
        1e-6,
    ),
    OpCase::new(
        ID_SHORT_CONV1D_DECODE,
        "short_conv1d_decode",
        128,
        DType::F32,
        1e-5,
    ),
    OpCase::new(
        ID_SHORT_CONV1D_PREFILL,
        "short_conv1d_prefill",
        128,
        DType::F32,
        1e-5,
    ),
    OpCase::new(ID_ARGMAX, "argmax", 1024, DType::F32, 1e-6),
    OpCase::new(ID_ARGMAX_MASKED, "argmax_masked", 1024, DType::F32, 1e-6),
    OpCase::new(
        ID_REPETITION_PENALTY,
        "repetition_penalty",
        1024,
        DType::F32,
        1e-5,
    ),
    OpCase::new(ID_SAMPLE_REDUCE, "sample_reduce", 1024, DType::F32, 1e-5),
    OpCase::new(
        ID_ROUTER_RESOLVE_SLOTS,
        "router_resolve_slots",
        32,
        DType::U32,
        1e-6,
    ),
    OpCase::new(
        ID_STOCHASTIC_SAMPLE,
        "stochastic_sample",
        1024,
        DType::F32,
        1e-4,
    ),
    OpCase::new(ID_QMM_SMALL_M, "qmm_small_m", 1024, DType::F32, 5e-3),
    OpCase::new(
        ID_QMM_SMALL_M_PACKED,
        "qmm_small_m_packed",
        1024,
        DType::F32,
        1e-4,
    ),
    OpCase::new(
        ID_GATHER_QMM_SMALL_M,
        "gather_qmm_small_m",
        1024,
        DType::F32,
        5e-3,
    ),
    OpCase::new(
        ID_GATHER_QMM_SMALL_M_PACKED,
        "gather_qmm_small_m_packed",
        1024,
        DType::F32,
        1e-4,
    ),
];

/// Result of executing an operation benchmark run.
#[derive(Debug, Clone, PartialEq)]
pub struct OpPerfResult {
    /// Kernel variant name.
    pub variant: String,
    /// Measured execution time in microseconds.
    pub elapsed_micros: f64,
    /// Effective memory bandwidth in GB/s.
    pub effective_bandwidth_gbps: f64,
}

/// Retrieve all registered `OpCase` items, optionally filtered by name or kernel ID pattern.
#[must_use]
pub fn filter_op_cases(filter: Option<&str>) -> Vec<&'static OpCase> {
    match filter {
        None => OP_CASES.iter().collect(),
        Some(pat) => {
            let pat_lower = pat.to_lowercase();
            OP_CASES
                .iter()
                .filter(|c| {
                    c.kernel_id.as_str().to_lowercase().contains(&pat_lower)
                        || c.variant.to_lowercase().contains(&pat_lower)
                })
                .collect()
        }
    }
}

pub(crate) fn verify_parity_slice(
    variant: &str,
    actual: &[f32],
    expected: &[f32],
    tolerance: f32,
) -> Result<()> {
    if actual.len() != expected.len() {
        return Err(Error::Compute(format!(
            "{variant}: output length mismatch ({} != {})",
            actual.len(),
            expected.len()
        )));
    }
    let mut diff_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for (idx, (&act, &exp)) in actual.iter().zip(expected.iter()).enumerate() {
        if !act.is_finite() || !exp.is_finite() {
            return Err(Error::Compute(format!(
                "{variant}: non-finite value at index {idx} (actual={act}, expected={exp})"
            )));
        }
        let d = f64::from(act) - f64::from(exp);
        diff_sq += d * d;
        ref_sq += f64::from(exp) * f64::from(exp);
    }
    if ref_sq == 0.0 {
        return Err(Error::Compute(format!(
            "{variant}: reference output is identically zero"
        )));
    }
    let rel_l2 = (diff_sq / ref_sq).sqrt();
    if rel_l2 > f64::from(tolerance) {
        return Err(Error::Compute(format!(
            "{variant}: relative L2 error {rel_l2:.3e} exceeds tolerance {tolerance:.3e}"
        )));
    }
    Ok(())
}

fn synth_packed_f32(len: usize, scale: f32, bias: f32) -> Vec<f32> {
    (0..len)
        .map(|idx| {
            let step = f32::from(((idx * 7 + 3) % 29).to_le_bytes()[0]);
            (step - 14.0) * scale + bias
        })
        .collect()
}

fn synth_packed_w_q(words: usize) -> Vec<u32> {
    (0..words)
        .map(|idx| {
            let [b0, b1, b2, b3, ..] = (idx as u64).to_le_bytes();
            let idx_u32 = u32::from_le_bytes([b0, b1, b2, b3]);
            0x3579_BDF1_u32.wrapping_add(idx_u32.wrapping_mul(0x0102_0304))
        })
        .collect()
}

fn pack_bf16x2_scales_biases(scales: &[f32], biases: &[f32]) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
    let mut packed = Vec::with_capacity(scales.len());
    let mut rounded_scales = Vec::with_capacity(scales.len());
    let mut rounded_biases = Vec::with_capacity(biases.len());
    for (&scale, &bias) in scales.iter().zip(biases.iter()) {
        let s_bits = f32_to_bf16_bits(scale);
        let b_bits = f32_to_bf16_bits(bias);
        packed.push(u32::from(s_bits) | (u32::from(b_bits) << BF16_HIGH_SHIFT));
        rounded_scales.push(bf16_bits_to_f32(s_bits));
        rounded_biases.push(bf16_bits_to_f32(b_bits));
    }
    (packed, rounded_scales, rounded_biases)
}

fn verify_packed_gpu_device(
    case: &OpCase,
    registry: &KernelRegistry,
    device: &dyn ComputeDevice,
) -> Result<()> {
    if !core::ptr::addr_eq(registry.device.as_ref(), device) {
        return Err(Error::Compute(format!(
            "{}: registry device (`{}`) does not match target device (`{}`)",
            case.variant,
            registry.device.name(),
            device.name()
        )));
    }
    if device.as_any().is::<CpuDevice>() {
        return Err(Error::Compute(format!(
            "{} OpCase requires a real GPU device, not CpuDevice",
            case.variant
        )));
    }
    Ok(())
}

fn eval_qmm_small_m_packed(
    case: &OpCase,
    registry: &KernelRegistry,
    device: &dyn ComputeDevice,
) -> Result<()> {
    verify_packed_gpu_device(case, registry, device)?;
    let dev = &registry.device;
    let kern =
        registry.qmm_small_m_packed_variant(PACKED_SMALL_M_TILE_M, PACKED_SMALL_M_GROUP_SIZE)?;

    let act_mat = synth_packed_f32(PACKED_DENSE_M_ROWS * PACKED_SMALL_M_IN_DIM, 0.05, 0.01);
    let w_q = synth_packed_w_q(PACKED_SMALL_M_OUT_DIM * PACKED_SMALL_M_WORDS_PER_ROW);
    let raw_scales = synth_packed_f32(
        PACKED_SMALL_M_OUT_DIM * PACKED_SMALL_M_GROUPS_PER_ROW,
        0.01,
        0.05,
    );
    let raw_biases = synth_packed_f32(
        PACKED_SMALL_M_OUT_DIM * PACKED_SMALL_M_GROUPS_PER_ROW,
        0.01,
        -0.03,
    );
    let (packed_sb, rounded_scales, rounded_biases) =
        pack_bf16x2_scales_biases(&raw_scales, &raw_biases);

    let mut cpu_out = vec![0.0_f32; PACKED_DENSE_M_ROWS * PACKED_SMALL_M_OUT_DIM];
    gemm_cpu(&mut GemmCpuInputs {
        a: &act_mat,
        w_q: &w_q,
        scales: &rounded_scales,
        biases: &rounded_biases,
        proj_bias: None,
        m: PACKED_DENSE_M_ROWS,
        n: PACKED_SMALL_M_OUT_DIM,
        k: PACKED_SMALL_M_IN_DIM,
        out_c: &mut cpu_out,
    })?;

    let gpu_a = GpuTensor::from_f32(
        Arc::clone(dev),
        Shape::from([PACKED_DENSE_M_ROWS, PACKED_SMALL_M_IN_DIM]),
        &act_mat,
    )?;
    let gpu_w = GpuTensor::from_u32(
        Arc::clone(dev),
        Shape::from([PACKED_SMALL_M_OUT_DIM, PACKED_SMALL_M_WORDS_PER_ROW]),
        &w_q,
    )?;
    let gpu_packed_sb = GpuTensor::from_u32(
        Arc::clone(dev),
        Shape::from([PACKED_SMALL_M_OUT_DIM, PACKED_SMALL_M_GROUPS_PER_ROW]),
        &packed_sb,
    )?;
    let gpu_y = GpuTensor::alloc_f32(
        Arc::clone(dev),
        Shape::from([PACKED_DENSE_M_ROWS, PACKED_SMALL_M_OUT_DIM]),
    )?;
    let params = QmmSmallMParams {
        m_tokens: PACKED_DENSE_M_ROWS_U32,
        out_features: PACKED_SMALL_M_OUT_DIM_U32,
        in_features: PACKED_SMALL_M_IN_DIM_U32,
        pad: 0,
    };
    dispatch_kernel_sync(
        dev.as_ref(),
        kern.as_ref(),
        Dispatch::linear(PACKED_SMALL_M_OUT_DIM_U32),
        &[&gpu_a, &gpu_w, &gpu_packed_sb, &gpu_y],
        &params,
    )?;
    verify_parity_slice(case.variant, &gpu_y.read_f32()?, &cpu_out, case.tolerance)
}

fn eval_gather_qmm_small_m_packed(
    case: &OpCase,
    registry: &KernelRegistry,
    device: &dyn ComputeDevice,
) -> Result<()> {
    verify_packed_gpu_device(case, registry, device)?;
    let dev = &registry.device;
    let kern = registry
        .gather_qmm_small_m_packed_variant(PACKED_SMALL_M_TILE_M, PACKED_SMALL_M_GROUP_SIZE)?;

    let expert_words = PACKED_SMALL_M_OUT_DIM * PACKED_SMALL_M_WORDS_PER_ROW;
    let expert_groups = PACKED_SMALL_M_OUT_DIM * PACKED_SMALL_M_GROUPS_PER_ROW;
    let act_mat = synth_packed_f32(PACKED_GATHER_M_ROWS * PACKED_SMALL_M_IN_DIM, 0.05, 0.01);
    let w_q = synth_packed_w_q(PACKED_GATHER_NUM_EXPERTS * expert_words);
    let raw_scales = synth_packed_f32(PACKED_GATHER_NUM_EXPERTS * expert_groups, 0.01, 0.05);
    let raw_biases = synth_packed_f32(PACKED_GATHER_NUM_EXPERTS * expert_groups, 0.01, -0.03);
    let (packed_sb, rounded_scales, rounded_biases) =
        pack_bf16x2_scales_biases(&raw_scales, &raw_biases);

    let out_elems = PACKED_GATHER_M_ROWS * PACKED_GATHER_NUM_UNIQUE * PACKED_SMALL_M_OUT_DIM;
    let zero_out = vec![0.0_f32; out_elems];
    let gpu_a = GpuTensor::from_f32(
        Arc::clone(dev),
        Shape::from([PACKED_GATHER_M_ROWS, PACKED_SMALL_M_IN_DIM]),
        &act_mat,
    )?;
    let gpu_slots = GpuTensor::from_u32(
        Arc::clone(dev),
        Shape::from([PACKED_GATHER_NUM_UNIQUE]),
        &PACKED_GATHER_UNIQUE_SLOTS,
    )?;
    let gpu_mask = GpuTensor::from_u32(
        Arc::clone(dev),
        Shape::from([PACKED_GATHER_NUM_UNIQUE]),
        &PACKED_GATHER_TOKEN_MASKS,
    )?;
    let gpu_w = GpuTensor::from_u32(
        Arc::clone(dev),
        Shape::from([
            PACKED_GATHER_NUM_EXPERTS,
            PACKED_SMALL_M_OUT_DIM,
            PACKED_SMALL_M_WORDS_PER_ROW,
        ]),
        &w_q,
    )?;
    let gpu_packed_sb = GpuTensor::from_u32(
        Arc::clone(dev),
        Shape::from([
            PACKED_GATHER_NUM_EXPERTS,
            PACKED_SMALL_M_OUT_DIM,
            PACKED_SMALL_M_GROUPS_PER_ROW,
        ]),
        &packed_sb,
    )?;
    let gpu_y = GpuTensor::from_f32(
        Arc::clone(dev),
        Shape::from([
            PACKED_GATHER_M_ROWS,
            PACKED_GATHER_NUM_UNIQUE,
            PACKED_SMALL_M_OUT_DIM,
        ]),
        &zero_out,
    )?;
    let params = GatherQmmSmallMParams {
        m_tokens: PACKED_GATHER_M_ROWS_U32,
        out_features: PACKED_SMALL_M_OUT_DIM_U32,
        in_features: PACKED_SMALL_M_IN_DIM_U32,
        num_unique_experts: PACKED_GATHER_NUM_UNIQUE_U32,
        overflow_slot_idx: PACKED_GATHER_NUM_EXPERTS_U32,
    };
    dispatch_kernel_sync(
        dev.as_ref(),
        kern.as_ref(),
        Dispatch::new(PACKED_SMALL_M_OUT_DIM_U32, PACKED_GATHER_NUM_UNIQUE_U32, 1),
        &[
            &gpu_a,
            &gpu_slots,
            &gpu_mask,
            &gpu_w,
            &gpu_packed_sb,
            &gpu_y,
        ],
        &params,
    )?;

    let mut cpu_out = vec![0.0_f32; out_elems];
    for (u_idx, (&slot, &mask)) in PACKED_GATHER_UNIQUE_SLOTS
        .iter()
        .zip(PACKED_GATHER_TOKEN_MASKS.iter())
        .enumerate()
    {
        let exp_idx = usize::try_from(slot)
            .map_err(|err| Error::Compute(format!("expert slot conversion failed: {err}")))?;
        let w_start = exp_idx * expert_words;
        let sb_start = exp_idx * expert_groups;
        let exp_w_q = w_q
            .get(w_start..w_start + expert_words)
            .ok_or_else(|| Error::Compute("packed gather w_q slice out of bounds".to_owned()))?;
        let exp_scales = rounded_scales
            .get(sb_start..sb_start + expert_groups)
            .ok_or_else(|| Error::Compute("packed gather scales slice out of bounds".to_owned()))?;
        let exp_biases = rounded_biases
            .get(sb_start..sb_start + expert_groups)
            .ok_or_else(|| Error::Compute("packed gather biases slice out of bounds".to_owned()))?;
        let mut exp_ref = vec![0.0_f32; PACKED_GATHER_M_ROWS * PACKED_SMALL_M_OUT_DIM];
        gemm_cpu(&mut GemmCpuInputs {
            a: &act_mat,
            w_q: exp_w_q,
            scales: exp_scales,
            biases: exp_biases,
            proj_bias: None,
            m: PACKED_GATHER_M_ROWS,
            n: PACKED_SMALL_M_OUT_DIM,
            k: PACKED_SMALL_M_IN_DIM,
            out_c: &mut exp_ref,
        })?;
        for tok in 0..PACKED_GATHER_M_ROWS {
            if (mask & (1_u32 << tok)) != 0 {
                let src_start = tok * PACKED_SMALL_M_OUT_DIM;
                let dst_start = (tok * PACKED_GATHER_NUM_UNIQUE + u_idx) * PACKED_SMALL_M_OUT_DIM;
                let src = exp_ref
                    .get(src_start..src_start + PACKED_SMALL_M_OUT_DIM)
                    .ok_or_else(|| {
                        Error::Compute("packed gather ref row out of bounds".to_owned())
                    })?;
                let dst = cpu_out
                    .get_mut(dst_start..dst_start + PACKED_SMALL_M_OUT_DIM)
                    .ok_or_else(|| {
                        Error::Compute("packed gather cpu_out row out of bounds".to_owned())
                    })?;
                dst.copy_from_slice(src);
            }
        }
    }
    verify_parity_slice(case.variant, &gpu_y.read_f32()?, &cpu_out, case.tolerance)
}

fn eval_mmq_packed(
    case: &OpCase,
    registry: &KernelRegistry,
    device: &dyn ComputeDevice,
    with_bias: bool,
) -> Result<()> {
    if !core::ptr::addr_eq(registry.device.as_ref(), device) {
        return Err(Error::Compute(format!(
            "{}: registry device (`{}`) does not match target device (`{}`)",
            case.variant,
            registry.device.name(),
            device.name()
        )));
    }
    let dev = &registry.device;
    let kern = if with_bias {
        registry.mmq_4bit_packed_bias_kernel()?
    } else {
        registry.mmq_4bit_packed_kernel()?
    };
    registry.try_get_lazy_pipeline(ID_QUANTIZE_Q8_1)?;

    let act_mat = synth_packed_f32(PACKED_DENSE_M_ROWS * PACKED_SMALL_M_IN_DIM, 0.05, 0.01);
    let w_q = synth_packed_w_q(PACKED_SMALL_M_OUT_DIM * PACKED_SMALL_M_WORDS_PER_ROW);
    let raw_scales = synth_packed_f32(
        PACKED_SMALL_M_OUT_DIM * PACKED_SMALL_M_GROUPS_PER_ROW,
        0.01,
        0.05,
    );
    let raw_biases = synth_packed_f32(
        PACKED_SMALL_M_OUT_DIM * PACKED_SMALL_M_GROUPS_PER_ROW,
        0.01,
        -0.03,
    );
    let pbias = synth_packed_f32(PACKED_SMALL_M_OUT_DIM, 0.03, 0.2);
    let (packed_sb, _, _) = pack_bf16x2_scales_biases(&raw_scales, &raw_biases);

    let mut cpu_out = vec![0.0_f32; PACKED_DENSE_M_ROWS * PACKED_SMALL_M_OUT_DIM];
    mmq_packed_cpu(
        &act_mat,
        &w_q,
        &packed_sb,
        with_bias.then_some(pbias.as_slice()),
        (
            PACKED_DENSE_M_ROWS,
            PACKED_SMALL_M_OUT_DIM,
            PACKED_SMALL_M_IN_DIM,
        ),
        &mut cpu_out,
        MmqBlockFormat::Affine4,
    )?;

    let gpu_a = GpuTensor::from_f32(
        Arc::clone(dev),
        Shape::from([PACKED_DENSE_M_ROWS, PACKED_SMALL_M_IN_DIM]),
        &act_mat,
    )?;
    let gpu_w = GpuTensor::from_u32(
        Arc::clone(dev),
        Shape::from([PACKED_SMALL_M_OUT_DIM, PACKED_SMALL_M_WORDS_PER_ROW]),
        &w_q,
    )?;
    let gpu_packed_sb = GpuTensor::from_u32(
        Arc::clone(dev),
        Shape::from([PACKED_SMALL_M_OUT_DIM, PACKED_SMALL_M_GROUPS_PER_ROW]),
        &packed_sb,
    )?;
    let gpu_pbias = GpuTensor::from_f32(
        Arc::clone(dev),
        Shape::from([PACKED_SMALL_M_OUT_DIM]),
        &pbias,
    )?;
    let gpu_y = GpuTensor::alloc_f32(
        Arc::clone(dev),
        Shape::from([PACKED_DENSE_M_ROWS, PACKED_SMALL_M_OUT_DIM]),
    )?;
    let tensors = MmqPackedTensors {
        a: &gpu_a,
        w_q: &gpu_w,
        packed_sb: &gpu_packed_sb,
        out_c: &gpu_y,
        proj_bias: with_bias.then_some(&gpu_pbias),
    };
    mmq_packed_gpu(
        kern.as_ref(),
        registry.quantize_q8_1.as_ref(),
        &tensors,
        (
            PACKED_DENSE_M_ROWS,
            PACKED_SMALL_M_OUT_DIM,
            PACKED_SMALL_M_IN_DIM,
        ),
        MmqBlockFormat::Affine4,
    )?;
    verify_parity_slice(case.variant, &gpu_y.read_f32()?, &cpu_out, case.tolerance)
}

/// Run a single `OpCase` in test mode, asserting dual-path parity between reference CPU and target device.
///
/// # Errors
/// Returns [`crate::Error`] if execution fails or relative L2 error exceeds `case.tolerance`.
pub fn test_op_case(
    case: &OpCase,
    registry: &KernelRegistry,
    device: &dyn ComputeDevice,
) -> Result<()> {
    if case.variant == VARIANT_QMM_SMALL_M_PACKED {
        eval_qmm_small_m_packed(case, registry, device)?;
    } else if case.variant == VARIANT_GATHER_QMM_SMALL_M_PACKED {
        eval_gather_qmm_small_m_packed(case, registry, device)?;
    } else if case.kernel_id == ID_MMQ_PACKED || case.kernel_id == ID_MMQ_PACKED_BIAS {
        eval_mmq_packed(case, registry, device, case.kernel_id == ID_MMQ_PACKED_BIAS)?;
    } else {
        crate::kernels::op_matrix_eval::eval_op_case(case, registry, device)?;
    }
    tracing::debug!(
        kernel = case.kernel_id.as_str(),
        variant = case.variant,
        "OpCase verified on {}",
        device.name()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
    fn open_wgpu_device_for_test() -> Option<gpu_compute::wgpu::WgpuDevice> {
        match gpu_compute::wgpu::WgpuDevice::new_with_options(
            gpu_compute::wgpu::WgpuDeviceOptions::default(),
        ) {
            Ok(dev) => Some(dev),
            Err(err) => {
                let reason = err.to_string();
                assert!(
                    !flm_testkit::gpu::require_gpu_env(),
                    "FLM_REQUIRE_GPU=1 set but wgpu device init failed: {reason}"
                );
                flm_testkit::gpu::warn_gpu_skip("wgpu", &reason);
                None
            }
        }
    }

    #[cfg(feature = "vulkan")]
    fn open_vulkan_context_for_test() -> Option<gpu_compute::vulkan::Context> {
        match gpu_compute::vulkan::Context::new() {
            Ok(ctx) => Some(ctx),
            Err(err) => {
                flm_testkit::gpu::skip_without_vulkan(&err.to_string());
                None
            }
        }
    }

    fn find_case(id: KernelId) -> &'static OpCase {
        OP_CASES
            .iter()
            .find(|c| c.kernel_id == id)
            .unwrap_or_else(|| panic!("missing OpCase for {id}"))
    }

    fn find_case_by_variant(variant: &str) -> &'static OpCase {
        OP_CASES
            .iter()
            .find(|c| c.variant == variant)
            .unwrap_or_else(|| panic!("missing OpCase for variant {variant}"))
    }

    #[test]
    fn test_inplace_op_cases_cpu_and_gpu_parity() -> Result<()> {
        let clip_case = find_case(ID_CLIP_NAN_GUARD_INPLACE);
        let norm_case = find_case(ID_RMSNORM_INPLACE);

        let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
        let cpu_reg = KernelRegistry::new(Arc::clone(&cpu_dev))?;
        test_op_case(clip_case, &cpu_reg, cpu_dev.as_ref())?;
        test_op_case(norm_case, &cpu_reg, cpu_dev.as_ref())?;

        #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
        if let Some(wgpu_raw) = open_wgpu_device_for_test() {
            let wgpu_dev: Arc<dyn ComputeDevice> = Arc::new(wgpu_raw);
            let wgpu_reg = KernelRegistry::new(Arc::clone(&wgpu_dev))?;
            test_op_case(clip_case, &wgpu_reg, wgpu_dev.as_ref())?;
            test_op_case(norm_case, &wgpu_reg, wgpu_dev.as_ref())?;
        }

        #[cfg(feature = "vulkan")]
        if let Some(vk_ctx) = open_vulkan_context_for_test() {
            let vk_dev: Arc<dyn ComputeDevice> = Arc::new(vk_ctx);
            let vk_reg = KernelRegistry::new(Arc::clone(&vk_dev))?;
            test_op_case(clip_case, &vk_reg, vk_dev.as_ref())?;
            test_op_case(norm_case, &vk_reg, vk_dev.as_ref())?;
        }

        Ok(())
    }

    #[test]
    fn test_packed_small_m_op_cases_gpu_parity_and_cpu_rejection() -> Result<()> {
        let dense_packed = find_case_by_variant(VARIANT_QMM_SMALL_M_PACKED);
        let gather_packed = find_case_by_variant(VARIANT_GATHER_QMM_SMALL_M_PACKED);
        assert_eq!(dense_packed.kernel_id, ID_QMM_SMALL_M_PACKED);
        assert_eq!(gather_packed.kernel_id, ID_GATHER_QMM_SMALL_M_PACKED);

        let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
        let cpu_reg = KernelRegistry::new(Arc::clone(&cpu_dev))?;
        assert!(test_op_case(dense_packed, &cpu_reg, cpu_dev.as_ref()).is_err());
        assert!(test_op_case(gather_packed, &cpu_reg, cpu_dev.as_ref()).is_err());

        #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
        if let Some(wgpu_raw) = open_wgpu_device_for_test() {
            let wgpu_dev: Arc<dyn ComputeDevice> = Arc::new(wgpu_raw);
            let wgpu_reg = KernelRegistry::new(Arc::clone(&wgpu_dev))?;
            test_op_case(dense_packed, &wgpu_reg, wgpu_dev.as_ref())?;
            test_op_case(gather_packed, &wgpu_reg, wgpu_dev.as_ref())?;
        }

        #[cfg(feature = "vulkan")]
        if let Some(vk_ctx) = open_vulkan_context_for_test() {
            let vk_dev: Arc<dyn ComputeDevice> = Arc::new(vk_ctx);
            let vk_reg = KernelRegistry::new(Arc::clone(&vk_dev))?;
            test_op_case(dense_packed, &vk_reg, vk_dev.as_ref())?;
            test_op_case(gather_packed, &vk_reg, vk_dev.as_ref())?;
        }

        Ok(())
    }

    #[test]
    fn test_verify_parity_slice_gate_r_rejects_bad_outputs() {
        let expected = [1.0_f32, -2.0, 3.5, -0.75];
        assert!(verify_parity_slice("exact", &expected, &expected, 1e-6).is_ok());

        let perturbed = [1.0_f32, -2.0, 3.6, -0.75];
        assert!(verify_parity_slice("perturbed", &perturbed, &expected, 1e-5).is_err());

        let with_nan = [1.0_f32, f32::NAN, 3.5, -0.75];
        assert!(verify_parity_slice("nan", &with_nan, &expected, 1.0).is_err());

        let zeros = [0.0_f32; 4];
        assert!(verify_parity_slice("zeros", &zeros, &zeros, 1.0).is_err());
    }

    #[test]
    fn test_mmq_packed_op_cases_cpu_and_gpu_parity() -> Result<()> {
        let packed = find_case(ID_MMQ_PACKED);
        let packed_bias = find_case(ID_MMQ_PACKED_BIAS);

        let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
        let cpu_reg = KernelRegistry::new(Arc::clone(&cpu_dev))?;
        test_op_case(packed, &cpu_reg, cpu_dev.as_ref())?;
        test_op_case(packed_bias, &cpu_reg, cpu_dev.as_ref())?;

        #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
        if let Some(wgpu_raw) = open_wgpu_device_for_test() {
            let wgpu_dev: Arc<dyn ComputeDevice> = Arc::new(wgpu_raw);
            let wgpu_reg = KernelRegistry::new(Arc::clone(&wgpu_dev))?;
            test_op_case(packed, &wgpu_reg, wgpu_dev.as_ref())?;
            test_op_case(packed_bias, &wgpu_reg, wgpu_dev.as_ref())?;
        }

        #[cfg(feature = "vulkan")]
        if let Some(vk_ctx) = open_vulkan_context_for_test() {
            let vk_dev: Arc<dyn ComputeDevice> = Arc::new(vk_ctx);
            let vk_reg = KernelRegistry::new(Arc::clone(&vk_dev))?;
            test_op_case(packed, &vk_reg, vk_dev.as_ref())?;
            test_op_case(packed_bias, &vk_reg, vk_dev.as_ref())?;
        }

        Ok(())
    }
}
