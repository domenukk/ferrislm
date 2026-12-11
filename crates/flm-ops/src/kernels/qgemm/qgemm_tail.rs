//! Fused `SwiGLU` down-projection, expert-gathered GEMV, 4-bit dequant/embedding lookup,
//! Adreno texel-buffer WGSL rendering, and integer dot-product `MMQ` kernels (`L115.A.1`, `L137.A.1`).

use bytemuck::{Pod, Zeroable};
use flm_common::{Error, Result};
use gpu_compute::{
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId},
    layout::ShaderType,
};

use super::{
    DEQUANT_WORKGROUP_SIZE, DequantParams, FLAT_LAYOUT_WINDOW_BASE_SLOT,
    FLAT_LAYOUT_WINDOW_SLOT_COUNT, GatherQmvParams, ID_SWIGLU_DOWN_PROJ, QUANT_GROUP_SIZE,
    SwigluDownProjParams,
};
use crate::tensor::GpuTensor;

/// Tensors for fused `SwiGLU` + 4-bit down projection GEMV GPU dispatch.
#[derive(Debug)]
pub struct SwigluDownProjTensors<'a> {
    /// Gate projection activations.
    pub gate: &'a GpuTensor,
    /// Up projection activations.
    pub up: &'a GpuTensor,
    /// Selected expert indices.
    pub expert_indices: &'a GpuTensor,
    /// Packed 4-bit weights `W_q` for down projection.
    pub w_q: &'a GpuTensor,
    /// Scale factors for down projection.
    pub scales: &'a GpuTensor,
    /// Biases for down projection.
    pub biases: &'a GpuTensor,
    /// Output buffer.
    pub out: &'a GpuTensor,
}

/// Workgroup size threshold at which two sub-128-word rows are packed per workgroup (`L115.A.1`).
pub const MULTI_ROW_PACK_WORKGROUP_SIZE: u32 = 128;
/// Maximum `u32` words per row (`in_features = 512` at 8 nibbles/word) eligible for `ROWS_PER_WORKGROUP = 2` packing (`L115.A.1`).
pub const MULTI_ROW_MAX_ACTIVE_WORDS: u32 = 64;
/// Number of output rows packed per 128-lane workgroup when `active_u32_per_row <= 64` (`L115.A.1`).
pub const MULTI_ROW_ROWS_PER_WORKGROUP: u32 = 2;
/// Number of output rows packed per 128-lane workgroup when `active_u32_per_row > 64` (`4` warps × `2` rows).
pub const MULTI_ROW_WIDE_ROWS_PER_WORKGROUP: u32 = 8;

/// Computes the workgroup count along `X` for `swiglu_down_proj_kernel` (`L115.A.1`).
#[must_use]
pub const fn swiglu_down_proj_workgroups_x(
    workgroup_size_x: u32,
    out_features: u32,
    in_features: u32,
) -> u32 {
    let out_features = out_features & super::SWIGLU_DOWN_OUT_FEATURES_MASK;
    let active_u32_per_row = in_features >> 3;
    if workgroup_size_x == MULTI_ROW_PACK_WORKGROUP_SIZE {
        if active_u32_per_row <= MULTI_ROW_MAX_ACTIVE_WORDS {
            out_features.div_ceil(MULTI_ROW_ROWS_PER_WORKGROUP)
        } else {
            out_features.div_ceil(MULTI_ROW_WIDE_ROWS_PER_WORKGROUP)
        }
    } else {
        out_features
    }
}

/// Compiles `swiglu_down_proj_kernel` with an explicit `workgroup_size` (`L115.A.1`).
///
/// # Errors
/// Returns [`Error::Compute`] if WGSL expansion or pipeline compilation fails.
pub fn compile_swiglu_down_proj_kernel_with_wg(
    device: &dyn gpu_compute::ComputeDevice,
    workgroup_size: u32,
    subgroup: bool,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    let tpl = crate::shader::swiglu_down_proj::Params::builder()
        .scalar(crate::shader::swiglu_down_proj::Scalar::F32)
        .workgroup_size(workgroup_size)
        .quant_group_size(u32::try_from(QUANT_GROUP_SIZE).unwrap_or(32))
        .words_per_group(u32::try_from(QUANT_GROUP_SIZE >> 3).unwrap_or(4))
        .nibbles_per_word(8)
        .subgroup(subgroup)
        .build()
        .template();
    device
        .compile(&gpu_compute::KernelSpec {
            id: ID_SWIGLU_DOWN_PROJ,
            entry_point: "swiglu_down_proj_kernel",
            source: gpu_compute::KernelSource::Wgsl {
                source: crate::shader::swiglu_down_proj::SOURCE,
                template: Some(&tpl),
            },
        })
        .map_err(|e| Error::Compute(format!("compile swiglu_down_proj failed: {e}")))
}

/// Dispatch fused `SwiGLU` + 4-bit down projection GEMV on GPU.
///
/// # Errors
/// Returns an error if dispatching the GPU kernel fails or feature dimensions overflow `u32`.
pub fn swiglu_down_proj_gpu(
    kernel: &dyn ComputeKernel,
    tensors: &SwigluDownProjTensors<'_>,
    out_features: usize,
    in_features: usize,
) -> Result<()> {
    let num_experts = tensors.w_q.shape.first().copied().unwrap_or(1);
    let num_experts_u32 = u32::try_from(num_experts)
        .map_err(|e| Error::Compute(format!("num_experts overflow: {e}")))?;
    let params = SwigluDownProjParams {
        out_features: u32::try_from(out_features)
            .map_err(|e| Error::Compute(format!("out_features overflow: {e}")))?,
        in_features: u32::try_from(in_features)
            .map_err(|e| Error::Compute(format!("in_features overflow: {e}")))?,
        num_experts: num_experts_u32,
        slot_stride_words: 0,
        proj_w_offset_words: 0,
        proj_s_offset_bytes: 0,
        proj_b_offset_bytes: 0,
        window_base_slot: FLAT_LAYOUT_WINDOW_BASE_SLOT,
        window_slot_count: FLAT_LAYOUT_WINDOW_SLOT_COUNT,
        overflow_slot_idx: num_experts_u32,
        swiglu_limit: 0.0,
        reserved_align: 0,
    };
    let k_count = tensors
        .expert_indices
        .shape
        .as_slice()
        .first()
        .copied()
        .unwrap_or(1);
    let k_u32 = u32::try_from(k_count)
        .map_err(|e| Error::Compute(format!("expert_indices count overflow: {e}")))?;
    let wgs_x = swiglu_down_proj_workgroups_x(
        kernel.workgroup_size()[0],
        params.out_features,
        params.in_features,
    );
    crate::kernels::dispatch_kernel_sync(
        tensors.gate.device().as_ref(),
        kernel,
        Dispatch::xy(wgs_x, k_u32),
        &[
            tensors.gate,
            tensors.up,
            tensors.expert_indices,
            tensors.w_q,
            tensors.scales,
            tensors.biases,
            tensors.out,
        ],
        &params,
    )
}

/// Expert-gathered quantized matrix-vector multiplication tensors for GPU dispatch.
#[derive(Debug)]
pub struct GatherQmvTensors<'a> {
    /// Activation vector `x`.
    pub x: &'a GpuTensor,
    /// Selected expert indices.
    pub expert_indices: &'a GpuTensor,
    /// Packed 4-bit weights for all experts.
    pub w_q: &'a GpuTensor,
    /// Scale factors for all experts.
    pub scales: &'a GpuTensor,
    /// Biases for all experts.
    pub biases: &'a GpuTensor,
    /// Output buffer.
    pub out: &'a GpuTensor,
}

/// Dispatch expert-gathered 4-bit GEMV on GPU.
///
/// # Errors
/// Returns an error if dispatching the GPU kernel fails or dimensions overflow `u32`.
pub fn gather_qmv_gpu(
    kernel: &dyn ComputeKernel,
    tensors: &GatherQmvTensors<'_>,
    out_features: usize,
    in_features: usize,
    top_k: usize,
    num_experts: usize,
) -> Result<()> {
    let num_experts_u32 = u32::try_from(num_experts)
        .map_err(|e| Error::Compute(format!("num_experts overflow: {e}")))?;
    let params = GatherQmvParams {
        out_features: u32::try_from(out_features)
            .map_err(|e| Error::Compute(format!("out_features overflow: {e}")))?,
        in_features: u32::try_from(in_features)
            .map_err(|e| Error::Compute(format!("in_features overflow: {e}")))?,
        top_k: u32::try_from(top_k).map_err(|e| Error::Compute(format!("top_k overflow: {e}")))?,
        num_experts: num_experts_u32,
        slot_stride_words: 0,
        proj_w_offset_words: 0,
        proj_s_offset_bytes: 0,
        proj_b_offset_bytes: 0,
        window_base_slot: FLAT_LAYOUT_WINDOW_BASE_SLOT,
        window_slot_count: FLAT_LAYOUT_WINDOW_SLOT_COUNT,
        overflow_slot_idx: num_experts_u32,
    };
    crate::kernels::dispatch_kernel_sync(
        tensors.x.device().as_ref(),
        kernel,
        Dispatch::new(params.out_features, params.top_k, 1),
        &[
            tensors.x,
            tensors.expert_indices,
            tensors.w_q,
            tensors.scales,
            tensors.biases,
            tensors.out,
        ],
        &params,
    )
}

/// Dispatch full tensor or slice 4-bit dequantization on GPU.
///
/// # Errors
/// Returns an error if dispatching the GPU kernel fails or dimensions overflow `u32`.
pub fn dequant_4bit_gpu(
    kernel: &dyn ComputeKernel,
    w_q: &GpuTensor,
    scales: &GpuTensor,
    biases: &GpuTensor,
    out_f32: &GpuTensor,
    rows: usize,
    in_features: usize,
) -> Result<()> {
    let params = DequantParams {
        total_elements: u32::try_from(rows * in_features)
            .map_err(|e| Error::Compute(format!("total_elements overflow: {e}")))?,
        in_features: u32::try_from(in_features)
            .map_err(|e| Error::Compute(format!("in_features overflow: {e}")))?,
    };
    let total_wgs = params.total_elements.div_ceil(DEQUANT_WORKGROUP_SIZE);
    let max_x = crate::kernels::affine8::MAX_GRID_DIM_X;
    let grid = if total_wgs <= max_x {
        Dispatch::x(total_wgs)
    } else {
        Dispatch::xy(max_x, total_wgs.div_ceil(max_x))
    };
    crate::kernels::dispatch_kernel_sync(
        w_q.device().as_ref(),
        kernel,
        grid,
        &[w_q, scales, biases, out_f32],
        &params,
    )
}

/// Dispatch fast single-token embedding row dequantization on GPU.
///
/// # Errors
/// Returns an error if dispatching the GPU kernel fails or token/hidden dimension overflow `u32`.
pub fn embed_lookup_4bit_gpu(
    kernel: &dyn ComputeKernel,
    w_q: &GpuTensor,
    scales: &GpuTensor,
    biases: &GpuTensor,
    out_f32: &GpuTensor,
    token_id: usize,
    hidden_dim: usize,
) -> Result<()> {
    let params = DequantParams {
        total_elements: u32::try_from(token_id)
            .map_err(|e| Error::Compute(format!("token_id overflow: {e}")))?,
        in_features: u32::try_from(hidden_dim)
            .map_err(|e| Error::Compute(format!("hidden_dim overflow: {e}")))?,
    };
    let grid_size = params.in_features.div_ceil(DEQUANT_WORKGROUP_SIZE);
    crate::kernels::dispatch_kernel_sync(
        w_q.device().as_ref(),
        kernel,
        Dispatch::x(grid_size),
        &[w_q, scales, biases, out_f32],
        &params,
    )
}

/// Render `qmv.tmpl.wgsl` with `USE_TEXEL_BUFFER = use_texel_buffer` for Qualcomm Adreno
/// `VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER` (`R32G32B32A32_UINT`) vs storage-buffer parity (`L110.N.1`).
///
/// # Errors
/// Returns an error if WGSL template expansion fails.
pub fn render_qmv_wgsl_with_texel_buffer(use_texel_buffer: bool) -> Result<String> {
    let tpl = crate::shader::qmv::Params::builder()
        .scalar(crate::shader::Scalar::F32)
        .workgroup_size(64)
        .nibbles_per_word(8)
        .quant_group_size(32)
        .words_per_group(4)
        .subgroup(false)
        .with_bias(false)
        .enable_lora_epilogue(false)
        .lora_rank(16)
        .use_q8_1_activation(false)
        .has_packed_dot4(false)
        .use_texel_buffer(use_texel_buffer)
        .build()
        .template();
    tpl.expand()
        .map_err(|e| Error::Compute(format!("failed to render qmv.tmpl.wgsl: {e}")))
}

/// Kernel identifier for tiled integer dot-product MMQ (`mmq_4bit`, `L137.A.1`).
pub const ID_MMQ: KernelId = KernelId::new("mmq_4bit");
/// Kernel identifier for tiled integer dot-product MMQ with projection bias (`mmq_4bit_bias`, `L137.A.1`).
pub const ID_MMQ_BIAS: KernelId = KernelId::new("mmq_4bit_bias");
/// Kernel identifier for tiled integer dot-product MMQ reading `bf16x2` `packed_sb` (`mmq_4bit_packed`).
pub const ID_MMQ_PACKED: KernelId = KernelId::new("mmq_4bit_packed");
/// Kernel identifier for tiled integer dot-product MMQ reading `bf16x2` `packed_sb` with projection bias (`mmq_4bit_packed_bias`).
pub const ID_MMQ_PACKED_BIAS: KernelId = KernelId::new("mmq_4bit_packed_bias");
/// Entry point name for `mmq.tmpl.wgsl`.
pub const MMQ_ENTRY: &str = "mmq_4bit_kernel";
/// Workgroup tile height (`M`) for `mmq.tmpl.wgsl`.
pub const MMQ_TILE_M: u32 = 32;
/// Workgroup tile width (`N`) for `mmq.tmpl.wgsl`.
pub const MMQ_TILE_N: u32 = 32;
const MMQ_QUANT_GROUP_SIZE_U32: u32 = 64;
const _: () = assert!(MMQ_QUANT_GROUP_SIZE_U32 as usize == QUANT_GROUP_SIZE);
const MMQ_NIBBLES_PER_WORD: usize = 8;
const MMQ_WORDS_PER_Q8_BLOCK: usize = 4;
const BF16_LO_MASK: u32 = 0xFFFF;
const BF16_HI_MASK: u32 = 0xFFFF_0000;
const BF16_LO_SHIFT: u32 = 16;
const K_IQ4_NL_LUT: [i32; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Weight quantization block format selector for `mmq.tmpl.wgsl` (`L137.A.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MmqBlockFormat {
    /// 4-bit unsigned affine blocks (`Q4_0` / `Affine4`).
    Affine4 = 0,
    /// `Q4_K` super-blocks unpacked into per-sub-block `(scale, min)` affine parameters.
    Q4K = 1,
    /// `IQ4_NL` non-linear 4-bit codebook (`K_IQ4_NL`).
    Iq4Nl = 2,
}

impl MmqBlockFormat {
    /// Maps a [`flm_common::WeightScheme`] to its corresponding [`MmqBlockFormat`].
    #[must_use]
    pub const fn from_scheme(scheme: flm_common::WeightScheme) -> Self {
        match scheme {
            flm_common::WeightScheme::Q4K
            | flm_common::WeightScheme::Q6K
            | flm_common::WeightScheme::Q5K
            | flm_common::WeightScheme::Q3K
            | flm_common::WeightScheme::Q2K => Self::Q4K,
            flm_common::WeightScheme::Iq4Nl | flm_common::WeightScheme::Iq4Xs => Self::Iq4Nl,
            flm_common::WeightScheme::Plain
            | flm_common::WeightScheme::Affine4 { .. }
            | flm_common::WeightScheme::Affine8 { .. }
            | flm_common::WeightScheme::Gptq4 { .. }
            | flm_common::WeightScheme::Awq4 { .. }
            | flm_common::WeightScheme::Mxfp4
            | flm_common::WeightScheme::Fp8E4m3 { .. } => Self::Affine4,
        }
    }

    /// Returns the `u32` push-constant discriminant consumed by `mmq.tmpl.wgsl`.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }
}

/// Push-constant parameters for `mmq.tmpl.wgsl` (`L137.A.1`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct MmqParams {
    /// Number of token rows (`M`).
    pub m: u32,
    /// Number of output columns (`N`).
    pub n: u32,
    /// Reduction dimension (`K`).
    pub k: u32,
    /// Weight block format discriminant ([`MmqBlockFormat::as_u32`]).
    pub block_format: u32,
}

fn compile_mmq_kernel_inner(
    device: &dyn gpu_compute::ComputeDevice,
    dtype: flm_common::DType,
    with_bias: bool,
    packed_sb: bool,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    let scalar = match dtype {
        flm_common::DType::F32 => crate::shader::Scalar::F32,
        flm_common::DType::F16 => crate::shader::Scalar::F16,
        other => {
            return Err(Error::InvalidDType(format!(
                "mmq_4bit supports only F32 and F16, got {other}"
            )));
        }
    };
    let id = match (packed_sb, with_bias) {
        (true, true) => ID_MMQ_PACKED_BIAS,
        (true, false) => ID_MMQ_PACKED,
        (false, true) => ID_MMQ_BIAS,
        (false, false) => ID_MMQ,
    };
    if device.as_any().downcast_ref::<crate::CpuDevice>().is_some() {
        let base_id = if with_bias {
            crate::kernels::gemm::ID_GEMM_BIAS
        } else {
            crate::kernels::gemm::ID_GEMM
        };
        let canonical = crate::device::cpu::CanonicalKernel::try_from(base_id)
            .map_err(|e| Error::Compute(format!("canonical kernel lookup failed: {e}")))?;
        return Ok(std::sync::Arc::new(crate::device::cpu::CpuKernel::new(
            id, canonical,
        )));
    }
    let tpl = crate::shader::mmq::Params::builder()
        .scalar(scalar)
        .tile_m(MMQ_TILE_M)
        .tile_n(MMQ_TILE_N)
        .quant_group_size(MMQ_QUANT_GROUP_SIZE_U32)
        .has_packed_dot4(device.caps().has_integer_dot_product)
        .with_bias(with_bias)
        .packed_sb(packed_sb)
        .build()
        .template();
    let spec = crate::embedded_spirv::resolve_kernel_spec(device, id, MMQ_ENTRY, Some(&tpl), None);
    device
        .compile(&spec)
        .map_err(|e| crate::kernels::device_error(&e))
}

/// Compiles `mmq.tmpl.wgsl` (`mmq_4bit_kernel`, separate `scales`/`biases`) for `device` (`L137.A.1`).
///
/// # Errors
/// Returns [`Error::InvalidDType`] if `dtype` is neither `F32` nor `F16`, or [`Error::Compute`] on compile failure.
pub fn compile_mmq_kernel(
    device: &dyn gpu_compute::ComputeDevice,
    dtype: flm_common::DType,
    with_bias: bool,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    compile_mmq_kernel_inner(device, dtype, with_bias, false)
}

/// Compiles `mmq.tmpl.wgsl` (`mmq_4bit_kernel`, `PACKED_SB = true` `bf16x2`) for `device`.
///
/// # Errors
/// Returns [`Error::InvalidDType`] if `dtype` is neither `F32` nor `F16`, or [`Error::Compute`] on compile failure.
pub fn compile_mmq_packed_kernel(
    device: &dyn gpu_compute::ComputeDevice,
    dtype: flm_common::DType,
    with_bias: bool,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    compile_mmq_kernel_inner(device, dtype, with_bias, true)
}

/// Exact CPU reference for integer `BlockQ8_1` tiled `MMQ` (`L137.A.1`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if dimensions or buffer lengths mismatch.
pub fn mmq_cpu(
    inputs: &mut crate::kernels::gemm::GemmCpuInputs<'_>,
    block_format: MmqBlockFormat,
) -> Result<()> {
    if !inputs.k.is_multiple_of(QUANT_GROUP_SIZE) {
        return Err(Error::InvalidShape(format!(
            "K ({}) must be a multiple of QUANT_GROUP_SIZE ({QUANT_GROUP_SIZE})",
            inputs.k
        )));
    }
    if inputs.a.len() < inputs.m.saturating_mul(inputs.k)
        || inputs.out_c.len() < inputs.m.saturating_mul(inputs.n)
    {
        return Err(Error::InvalidShape(
            "activation or output slice shorter than m * k / m * n".to_owned(),
        ));
    }
    let words_per_row = inputs.k.div_euclid(MMQ_NIBBLES_PER_WORD);
    let groups_per_row = inputs.k.div_euclid(QUANT_GROUP_SIZE);
    let blocks_per_row = inputs.k.div_euclid(crate::kernels::q8_1::Q8_1_BLOCK_ELEMS);

    for (m_idx, out_row) in inputs
        .out_c
        .chunks_exact_mut(inputs.n)
        .take(inputs.m)
        .enumerate()
    {
        let a_slice = inputs
            .a
            .get(m_idx * inputs.k..(m_idx + 1) * inputs.k)
            .unwrap_or(&[]);
        let q8_blocks = flm_quant::quantize_vec_q8_1(a_slice);
        for (n_idx, out_cell) in out_row.iter_mut().enumerate() {
            let mut acc = 0.0_f32;
            for (blk_k, q8_blk) in q8_blocks.iter().take(blocks_per_row).enumerate() {
                let g_idx =
                    (blk_k * crate::kernels::q8_1::Q8_1_BLOCK_ELEMS).div_euclid(QUANT_GROUP_SIZE);
                let scale_idx = n_idx * groups_per_row + g_idx;
                let s_w = inputs.scales.get(scale_idx).copied().unwrap_or(0.0);
                let b_w = if block_format == MmqBlockFormat::Iq4Nl {
                    0.0
                } else {
                    inputs.biases.get(scale_idx).copied().unwrap_or(0.0)
                };
                let w_base = n_idx * words_per_row + blk_k * MMQ_WORDS_PER_Q8_BLOCK;
                let mut dot_f32 = 0.0_f32;
                for sub_w in 0..MMQ_WORDS_PER_Q8_BLOCK {
                    let w_word = match inputs.w_q.get(w_base + sub_w) {
                        Some(&w) => w,
                        None => 0,
                    };
                    for nib in 0..MMQ_NIBBLES_PER_WORD {
                        let raw_u32 = (w_word >> (nib * 4)) & 0xF;
                        let w_q_val = if block_format == MmqBlockFormat::Iq4Nl {
                            match K_IQ4_NL_LUT.get(raw_u32 as usize) {
                                Some(&k) => k,
                                None => 0,
                            }
                        } else {
                            raw_u32.cast_signed()
                        };
                        let x_q_i8 = match q8_blk.qs.get(sub_w * MMQ_NIBBLES_PER_WORD + nib) {
                            Some(&q) => q,
                            None => 0,
                        };
                        let w_q_i16 = match i16::try_from(w_q_val).as_ref() {
                            Ok(&val) => val,
                            Err(_overflow) => 0,
                        };
                        dot_f32 += f32::from(w_q_i16) * f32::from(x_q_i8);
                    }
                }
                acc += (s_w * q8_blk.d) * dot_f32 + b_w * q8_blk.sum;
            }
            if let Some(bias) = inputs.proj_bias {
                acc += bias.get(n_idx).copied().unwrap_or(0.0);
            }
            *out_cell = acc;
        }
    }
    Ok(())
}

/// Dispatches activation quantization (`quantize_q8_1`) followed by `mmq_4bit_kernel` on GPU (`L137.A.1`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `k` is not aligned to [`QUANT_GROUP_SIZE`], or [`Error::Compute`] on failure.
pub fn mmq_gpu(
    mmq_kernel: &dyn ComputeKernel,
    quantize_q8_1_kernel: &dyn ComputeKernel,
    tensors: &crate::kernels::gemm::GemmTensors<'_>,
    m: usize,
    n: usize,
    k: usize,
    block_format: MmqBlockFormat,
) -> Result<()> {
    if !k.is_multiple_of(QUANT_GROUP_SIZE) {
        return Err(Error::InvalidShape(format!(
            "K ({k}) must be a multiple of QUANT_GROUP_SIZE ({QUANT_GROUP_SIZE})"
        )));
    }
    let device = tensors.a.device();
    if device.as_any().downcast_ref::<crate::CpuDevice>().is_some() {
        let (a, w_q, scales, biases) = (
            tensors.a.read_f32()?,
            tensors.w_q.read_u32()?,
            tensors.scales.read_f32()?,
            tensors.biases.read_f32()?,
        );
        let proj_bias = tensors.proj_bias.map(GpuTensor::read_f32).transpose()?;
        let mut out_c = vec![0.0_f32; m.saturating_mul(n)];
        let mut cpu_in = crate::kernels::gemm::GemmCpuInputs {
            a: &a,
            w_q: &w_q,
            scales: &scales,
            biases: &biases,
            proj_bias: proj_bias.as_deref(),
            m,
            n,
            k,
            out_c: &mut out_c,
        };
        mmq_cpu(&mut cpu_in, block_format)?;
        return tensors.out_c.write_f32(&out_c);
    }
    let m_u32 = u32::try_from(m).map_err(|e| Error::Compute(format!("m overflow: {e}")))?;
    let n_u32 = u32::try_from(n).map_err(|e| Error::Compute(format!("n overflow: {e}")))?;
    let k_u32 = u32::try_from(k).map_err(|e| Error::Compute(format!("k overflow: {e}")))?;
    let total_elems = m.saturating_mul(k);
    let num_blocks = total_elems.div_ceil(crate::kernels::q8_1::Q8_1_BLOCK_ELEMS);
    let q8_words = (num_blocks * crate::kernels::q8_1::Q8_1_WORDS_PER_BLOCK)
        .max(crate::kernels::q8_1::Q8_1_WORDS_PER_BLOCK);
    let x_q8_buf = gpu_compute::TypedBuffer::<u32>::storage(device.as_ref(), q8_words)
        .map_err(|e| crate::kernels::device_error(&e))?;
    let q8_params = crate::kernels::q8_1::QuantizeQ8_1Params {
        num_elements: u32::try_from(total_elems)
            .map_err(|e| Error::Compute(format!("num_elements overflow: {e}")))?,
        num_blocks: u32::try_from(num_blocks)
            .map_err(|e| Error::Compute(format!("num_blocks overflow: {e}")))?,
    };
    let q8_grid = Dispatch::x(
        q8_params
            .num_blocks
            .div_ceil(crate::kernels::q8_1::QUANTIZE_Q8_1_WORKGROUP_SIZE)
            .max(1),
    );
    crate::kernels::dispatch_kernel_sync(
        device.as_ref(),
        quantize_q8_1_kernel,
        q8_grid,
        &[tensors.a, &x_q8_buf],
        &q8_params,
    )?;
    let mmq_params = MmqParams {
        m: m_u32,
        n: n_u32,
        k: k_u32,
        block_format: block_format.as_u32(),
    };
    let mmq_grid = Dispatch::xy(n_u32.div_ceil(MMQ_TILE_N), m_u32.div_ceil(MMQ_TILE_M));
    if let Some(proj_bias) = tensors.proj_bias {
        crate::kernels::dispatch_kernel_sync(
            device.as_ref(),
            mmq_kernel,
            mmq_grid,
            &[
                &x_q8_buf,
                tensors.w_q,
                tensors.scales,
                tensors.biases,
                tensors.out_c,
                proj_bias,
            ],
            &mmq_params,
        )
    } else {
        crate::kernels::dispatch_kernel_sync(
            device.as_ref(),
            mmq_kernel,
            mmq_grid,
            &[
                &x_q8_buf,
                tensors.w_q,
                tensors.scales,
                tensors.biases,
                tensors.out_c,
            ],
            &mmq_params,
        )
    }
}

/// GPU tensor bundle for `PACKED_SB = true` (`bf16x2`) integer dot-product `MMQ`.
#[derive(Debug)]
pub struct MmqPackedTensors<'a> {
    /// Input activation matrix `A` (`[M, K]`, `f32`).
    pub a: &'a GpuTensor,
    /// Packed 4-bit weights `W_q` (`[N, K / 8]`, `u32`).
    pub w_q: &'a GpuTensor,
    /// Packed `bf16x2` `(scale_lo, bias_hi)` words (`[N, K / 64]`, `u32`).
    pub packed_sb: &'a GpuTensor,
    /// Output matrix `C` (`[M, N]`, `f32`/`f16`).
    pub out_c: &'a GpuTensor,
    /// Optional additive projection bias (`[N]`).
    pub proj_bias: Option<&'a GpuTensor>,
}

/// Unpacks one `bf16x2` packed `(scale_lo, bias_hi)` word into `(scale_f32, bias_f32)`, matching
/// `mmq.tmpl.wgsl` and `gemm.tmpl.wgsl`.
#[must_use]
pub const fn unpack_packed_bf16x2_sb(word: u32) -> (f32, f32) {
    (
        f32::from_bits((word & BF16_LO_MASK) << BF16_LO_SHIFT),
        f32::from_bits(word & BF16_HI_MASK),
    )
}

/// Exact CPU reference for `PACKED_SB = true` (`bf16x2`) integer `BlockQ8_1` tiled `MMQ`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if dimensions or buffer lengths mismatch.
pub fn mmq_packed_cpu(
    a: &[f32],
    w_q: &[u32],
    packed_sb: &[u32],
    proj_bias: Option<&[f32]>,
    (m, n, k): (usize, usize, usize),
    out_c: &mut [f32],
    block_format: MmqBlockFormat,
) -> Result<()> {
    let mut scales = Vec::with_capacity(packed_sb.len());
    let mut biases = Vec::with_capacity(packed_sb.len());
    for &word in packed_sb {
        let (scale, bias) = unpack_packed_bf16x2_sb(word);
        scales.push(scale);
        biases.push(bias);
    }
    let mut inputs = crate::kernels::gemm::GemmCpuInputs {
        a,
        w_q,
        scales: &scales,
        biases: &biases,
        proj_bias,
        m,
        n,
        k,
        out_c,
    };
    mmq_cpu(&mut inputs, block_format)
}

/// Dispatches `quantize_q8_1` followed by `mmq_4bit_packed` (`PACKED_SB = true`) on GPU.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `k` is not aligned to [`QUANT_GROUP_SIZE`], or [`Error::Compute`] on failure.
pub fn mmq_packed_gpu(
    mmq_packed_kernel: &dyn ComputeKernel,
    quantize_q8_1_kernel: &dyn ComputeKernel,
    tensors: &MmqPackedTensors<'_>,
    (m, n, k): (usize, usize, usize),
    block_format: MmqBlockFormat,
) -> Result<()> {
    if !k.is_multiple_of(QUANT_GROUP_SIZE) {
        return Err(Error::InvalidShape(format!(
            "K ({k}) must be a multiple of QUANT_GROUP_SIZE ({QUANT_GROUP_SIZE})"
        )));
    }
    let device = tensors.a.device();
    if device.as_any().downcast_ref::<crate::CpuDevice>().is_some() {
        let (a, w_q, packed_sb) = (
            tensors.a.read_f32()?,
            tensors.w_q.read_u32()?,
            tensors.packed_sb.read_u32()?,
        );
        let proj_bias = tensors.proj_bias.map(GpuTensor::read_f32).transpose()?;
        let mut out_c = vec![0.0_f32; m.saturating_mul(n)];
        mmq_packed_cpu(
            &a,
            &w_q,
            &packed_sb,
            proj_bias.as_deref(),
            (m, n, k),
            &mut out_c,
            block_format,
        )?;
        return tensors.out_c.write_f32(&out_c);
    }
    let m_u32 = u32::try_from(m).map_err(|e| Error::Compute(format!("m overflow: {e}")))?;
    let n_u32 = u32::try_from(n).map_err(|e| Error::Compute(format!("n overflow: {e}")))?;
    let k_u32 = u32::try_from(k).map_err(|e| Error::Compute(format!("k overflow: {e}")))?;
    let total_elems = m.saturating_mul(k);
    let num_blocks = total_elems.div_ceil(crate::kernels::q8_1::Q8_1_BLOCK_ELEMS);
    let q8_words = (num_blocks * crate::kernels::q8_1::Q8_1_WORDS_PER_BLOCK)
        .max(crate::kernels::q8_1::Q8_1_WORDS_PER_BLOCK);
    let x_q8_buf = gpu_compute::TypedBuffer::<u32>::storage(device.as_ref(), q8_words)
        .map_err(|e| crate::kernels::device_error(&e))?;
    let q8_params = crate::kernels::q8_1::QuantizeQ8_1Params {
        num_elements: u32::try_from(total_elems)
            .map_err(|e| Error::Compute(format!("num_elements overflow: {e}")))?,
        num_blocks: u32::try_from(num_blocks)
            .map_err(|e| Error::Compute(format!("num_blocks overflow: {e}")))?,
    };
    let q8_grid = Dispatch::x(
        q8_params
            .num_blocks
            .div_ceil(crate::kernels::q8_1::QUANTIZE_Q8_1_WORKGROUP_SIZE)
            .max(1),
    );
    crate::kernels::dispatch_kernel_sync(
        device.as_ref(),
        quantize_q8_1_kernel,
        q8_grid,
        &[tensors.a, &x_q8_buf],
        &q8_params,
    )?;
    let mmq_params = MmqParams {
        m: m_u32,
        n: n_u32,
        k: k_u32,
        block_format: block_format.as_u32(),
    };
    let mmq_grid = Dispatch::xy(n_u32.div_ceil(MMQ_TILE_N), m_u32.div_ceil(MMQ_TILE_M));
    if let Some(proj_bias) = tensors.proj_bias {
        crate::kernels::dispatch_kernel_sync(
            device.as_ref(),
            mmq_packed_kernel,
            mmq_grid,
            &[
                &x_q8_buf,
                tensors.w_q,
                tensors.packed_sb,
                tensors.out_c,
                proj_bias,
            ],
            &mmq_params,
        )
    } else {
        crate::kernels::dispatch_kernel_sync(
            device.as_ref(),
            mmq_packed_kernel,
            mmq_grid,
            &[&x_q8_buf, tensors.w_q, tensors.packed_sb, tensors.out_c],
            &mmq_params,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::super::{QUANT_GROUP_SIZE, QmvBiasCpuInputs, qmv_bias_cpu};

    #[test]
    fn test_qmv_bias_cpu_adds_bias() {
        let in_features = 64;
        let out_features = 2;
        let x = vec![1.0f32; in_features];
        let w_q = vec![0u32; out_features * in_features.div_euclid(8)];
        let scales = vec![1.0f32; out_features * in_features.div_euclid(QUANT_GROUP_SIZE)];
        let biases = vec![0.0f32; out_features * in_features.div_euclid(QUANT_GROUP_SIZE)];
        let proj_bias = vec![3.5f32, -1.5f32];
        let mut out = vec![0.0f32; out_features];
        let mut inputs = QmvBiasCpuInputs {
            x: &x,
            w_q: &w_q,
            scales: &scales,
            biases: &biases,
            proj_bias: &proj_bias,
            out_features,
            in_features,
            out: &mut out,
        };
        qmv_bias_cpu(&mut inputs).unwrap();
        assert!((out[0] - 3.5).abs() < 1e-5);
        assert!((out[1] - (-1.5)).abs() < 1e-5);
    }
}
