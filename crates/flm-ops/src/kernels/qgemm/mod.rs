//! Quantized matrix multiplication, dequantization, and embedding lookup (4-bit affine).

use bytemuck::{Pod, Zeroable};
use flm_common::{Error, Result};
use gpu_compute::{
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId},
};

/// Kernel identifier for single-token 4-bit GEMV (`qmv_4bit`).
pub const ID_QMV_4BIT: KernelId = KernelId::new("qmv_4bit");
/// Kernel identifier for single-token 4-bit GEMV with projection bias (`qmv_4bit_bias`, L12.28).
pub const ID_QMV_4BIT_BIAS: KernelId = KernelId::new("qmv_4bit_bias");
/// Kernel identifier for expert-gathered 4-bit GEMV (`gather_qmv_4bit`).
pub const ID_GATHER_QMV_4BIT: KernelId = KernelId::new("gather_qmv_4bit");
/// Kernel identifier for multi-row cluster expert-gathered 4-bit GEMV (`gather_qmv_4bit_mr16`).
pub const ID_GATHER_QMV_4BIT_MR16: KernelId = KernelId::new("gather_qmv_4bit_mr16");
/// Kernel identifier for 4-bit dequantization (`dequant_4bit`).
pub const ID_DEQUANT_4BIT: KernelId = KernelId::new("dequant_4bit");
/// Kernel identifier for 4-bit embedding lookup (`embed_lookup_4bit`).
pub const ID_EMBED_LOOKUP_4BIT: KernelId = KernelId::new("embed_lookup_4bit");
/// Kernel identifier for fused `RMSNorm + QMV` (`rmsnorm_qmv`).
pub const ID_RMSNORM_QMV: KernelId = KernelId::new("rmsnorm_qmv");
/// Kernel identifier for fused `SwiGLU + down_proj` (`swiglu_down_proj`).
pub const ID_SWIGLU_DOWN_PROJ: KernelId = KernelId::new("swiglu_down_proj");
/// Kernel identifier for multi-row cluster fused `SwiGLU + down_proj` (`swiglu_down_proj_mr16`).
pub const ID_SWIGLU_DOWN_PROJ_MR16: KernelId = KernelId::new("swiglu_down_proj_mr16");
use flm_quant::{
    QuantizedMatrix, QuantizedShape, StackedQuantizedWeights,
    dequant::dequant_affine_row as quant_dequant_row,
    matmul::{
        MAX_STACK_GROUPS, compute_x_group_sums, gather_qmv as quant_gather_qmv, qmv as quant_qmv,
    },
};
use gpu_compute::layout::ShaderType;

use crate::tensor::GpuTensor;

/// Standard group size for 4-bit affine quantization.
pub const QUANT_GROUP_SIZE: usize = 64;

/// `@workgroup_size` of `dequant.wgsl` (`dequant_4bit_kernel`, `embed_lookup_4bit_kernel`): one
/// thread per dequantised element.
///
/// The registry compiles the template with this value; every host-side dispatch must size its
/// grid as `elements.div_ceil(DEQUANT_WORKGROUP_SIZE)`.
pub const DEQUANT_WORKGROUP_SIZE: u32 = 256;

/// `@workgroup_size` of `rmsnorm_qmv.wgsl` (`rmsnorm_qmv_kernel`): one workgroup per output
/// row, lanes striding over quantisation groups.
///
/// The registry compiles the template with this value; hosts dispatch `out_features`
/// workgroups, so no host-side grid math depends on it. (`qmv`, `gather_qmv` and
/// `swiglu_down_proj` are compiled with the device subgroup size instead.)
pub const RMSNORM_QMV_WORKGROUP_SIZE: u32 = 64;

/// Push constant parameters for single-token 4-bit GEMV (`qmv_4bit`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct QmvParams {
    /// Number of output features (rows).
    pub out_features: u32,
    /// Number of input features (columns).
    pub in_features: u32,
}

/// Window base slot for the flat stacked expert layout.
///
/// The flat layout addresses experts directly by global index rather than through a bound
/// `SlotPool` window, so the MoE kernels select `within_stack` (bounded by `num_experts`) instead
/// of `within_window` (see `shaders/include/moe_window_guard.tmpl.wgsl`). The window fields are
/// therefore inert on this path — this is not a sentinel that the shader tests for, it is the
/// identity value for a bound the shader does not consult.
pub const FLAT_LAYOUT_WINDOW_BASE_SLOT: u32 = 0;

/// Window slot count for the flat stacked expert layout.
///
/// See [`FLAT_LAYOUT_WINDOW_BASE_SLOT`]: the window is inert for the flat stacked layout.
pub const FLAT_LAYOUT_WINDOW_SLOT_COUNT: u32 = 0;

/// Expert-stack count for a non-MoE dispatch that addresses exactly one weight matrix.
///
/// The `SwiGLU` down-projection kernel applies `moe_window_guard` unconditionally and bounds
/// `expert_id` against `num_experts` on the flat path, so a dense MLP — which binds a single
/// weight matrix at index `0` — must declare a stack of one. Passing `0` would fail
/// `within_stack` and make the kernel write `Scalar(0.0)`, silently zeroing the projection
/// rather than failing loudly.
pub const SINGLE_MATRIX_STACK_COUNT: u32 = 1;

/// Push constant parameters for expert-indexed 4-bit GEMV (`gather_qmv_4bit`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType, Default)]
pub struct GatherQmvParams {
    /// Number of output features per expert.
    pub out_features: u32,
    /// Number of input features.
    pub in_features: u32,
    /// Number of selected experts (top-k).
    pub top_k: u32,
    /// Total number of experts in the model.
    pub num_experts: u32,
    /// Stride in 32-bit words between slots in the `SlotPool` arena (0 if flat stacked array).
    pub slot_stride_words: u32,
    /// Offset in words within a slot for projection weights.
    pub proj_w_offset_words: u32,
    /// Offset in bytes within a slot for projection scales.
    pub proj_s_offset_bytes: u32,
    /// Offset in bytes within a slot for projection biases.
    pub proj_b_offset_bytes: u32,
    /// Global slot index where the bound window begins.
    pub window_base_slot: u32,
    /// Number of contiguous slots covered by this window.
    pub window_slot_count: u32,
    /// Trap T8 zeroed overflow slot index (`num_slots` in `SlotPool`, or `num_experts` when flat).
    pub overflow_slot_idx: u32,
}

/// Push constant parameters for 4-bit dequantization (`dequant_4bit` and `embed_lookup_4bit`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct DequantParams {
    /// Total number of elements (or token row index for `embed_lookup`).
    pub total_elements: u32,
    /// Number of input features (columns per row).
    pub in_features: u32,
}

/// Push constant parameters for fused `RMSNorm` + 4-bit GEMV decode.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct RmsnormQmvParams {
    /// Number of output features (rows of $W$).
    pub out_features: u32,
    /// Number of input features (columns of $W$, must equal norm dimension).
    pub in_features: u32,
    /// Numerical stability epsilon for `RMSNorm` variance.
    pub eps: f32,
}

/// Push constant parameters for fused `SwiGLU` + 4-bit down projection GEMV decode.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct SwigluDownProjParams {
    /// Number of output features (rows of $W_{\text{down}}$).
    pub out_features: u32,
    /// Number of input features (intermediate dimension).
    pub in_features: u32,
    /// Total number of experts in the model.
    pub num_experts: u32,
    /// Word stride between adjacent slots in the slot pool arena (0 = flat stacked layout).
    pub slot_stride_words: u32,
    /// Word offset of quantized down projection weights within an expert bundle.
    pub proj_w_offset_words: u32,
    /// Byte offset of down projection scales within an expert bundle.
    pub proj_s_offset_bytes: u32,
    /// Byte offset of down projection biases within an expert bundle.
    pub proj_b_offset_bytes: u32,
    /// Global slot index where the bound window begins.
    pub window_base_slot: u32,
    /// Number of contiguous slots covered by this window.
    pub window_slot_count: u32,
    /// Trap T8 zeroed overflow slot index (`num_slots` in `SlotPool`, or `num_experts` when flat).
    pub overflow_slot_idx: u32,
    /// Fused NaN-preserving clamped-`SwiGLU` limit (`<= 0.0` disables clamping; `L201`).
    pub swiglu_limit: f32,
    /// 16-byte WebGPU uniform alignment word (`0`; total struct size = `48` bytes).
    pub reserved_align: u32,
}

const _: () = assert!(size_of::<SwigluDownProjParams>() == 48);

/// Exact CPU reference for 4-bit affine quantized matrix-vector multiplication (y = x @ W^T).
///
/// # Errors
///
/// Returns an error if dimension mismatch occurs.
pub fn qmv_cpu(
    x: &[f32],
    w_q: &[u32],
    scales: &[f32],
    biases: &[f32],
    out_features: usize,
    in_features: usize,
    out: &mut [f32],
) -> Result<()> {
    let matrix = QuantizedMatrix::from_dims(
        w_q,
        scales,
        biases,
        out_features,
        in_features,
        QUANT_GROUP_SIZE,
    );
    quant_qmv(x, &matrix, out)
}

/// Inputs for 4-bit affine quantized GEMV with additive projection bias CPU reference.
#[derive(Debug)]
pub struct QmvBiasCpuInputs<'a> {
    /// Activation vector `x`.
    pub x: &'a [f32],
    /// Packed 4-bit weights `W_q`.
    pub w_q: &'a [u32],
    /// Scale factors.
    pub scales: &'a [f32],
    /// Biases.
    pub biases: &'a [f32],
    /// Additive projection bias.
    pub proj_bias: &'a [f32],
    /// Number of output features.
    pub out_features: usize,
    /// Number of input features.
    pub in_features: usize,
    /// Output buffer.
    pub out: &'a mut [f32],
}

/// Exact CPU reference for 4-bit affine quantized GEMV with additive projection bias (`y = x @ W^T + bias`, L12.28).
///
/// # Errors
///
/// Returns an error if dimension mismatch occurs.
pub fn qmv_bias_cpu(inputs: &mut QmvBiasCpuInputs<'_>) -> Result<()> {
    if inputs.proj_bias.len() != inputs.out_features {
        return Err(Error::InvalidShape(format!(
            "proj_bias length {} != out_features {}",
            inputs.proj_bias.len(),
            inputs.out_features
        )));
    }
    qmv_cpu(
        inputs.x,
        inputs.w_q,
        inputs.scales,
        inputs.biases,
        inputs.out_features,
        inputs.in_features,
        inputs.out,
    )?;
    for (o, &b) in inputs.out.iter_mut().zip(inputs.proj_bias.iter()) {
        *o += b;
    }
    Ok(())
}

/// Expert-gathered quantized matrix-vector multiplication inputs for CPU reference.
#[derive(Debug)]
pub struct GatherQmvCpuInputs<'a> {
    /// Activation vector `x`.
    pub x: &'a [f32],
    /// Expert indices.
    pub expert_indices: &'a [u32],
    /// Packed 4-bit weights for all experts.
    pub w_q: &'a [u32],
    /// Scale factors.
    pub scales: &'a [f32],
    /// Biases.
    pub biases: &'a [f32],
    /// Output features per expert.
    pub out_features: usize,
    /// Input features.
    pub in_features: usize,
    /// Output slice.
    pub out: &'a mut [f32],
}

/// Exact CPU reference for expert-indexed gather 4-bit GEMV.
///
/// # Errors
///
/// Returns an error if dimension mismatch occurs or computation fails.
pub fn gather_qmv_cpu(inputs: &mut GatherQmvCpuInputs<'_>) -> Result<()> {
    if inputs.expert_indices.is_empty() {
        return Ok(());
    }
    let num_experts = inputs
        .expert_indices
        .iter()
        .copied()
        .max()
        .map_or(0, |m| m as usize)
        + 1;
    let shape = QuantizedShape::new(inputs.out_features, inputs.in_features, QUANT_GROUP_SIZE);
    let stacked =
        StackedQuantizedWeights::new(inputs.w_q, inputs.scales, inputs.biases, num_experts, shape);
    stacked.validate()?;

    let first_expert = inputs.expert_indices.first().copied();
    let groups_per_row = shape.groups_per_row();
    if groups_per_row <= MAX_STACK_GROUPS {
        let mut stack_sums = [0.0f32; MAX_STACK_GROUPS];
        if let Some(sums) = stack_sums.get_mut(..groups_per_row) {
            compute_x_group_sums(inputs.x, inputs.in_features, QUANT_GROUP_SIZE, sums);
            for (k_idx, (out_slice, &expert_idx)) in inputs
                .out
                .chunks_exact_mut(inputs.out_features)
                .zip(inputs.expert_indices)
                .enumerate()
            {
                if k_idx > 0 && Some(expert_idx) == first_expert {
                    out_slice.fill(0.0);
                } else {
                    let expert_mat = stacked.expert_matrix(expert_idx as usize)?;
                    expert_mat.qmv_scratch(inputs.x, Some(sums), out_slice)?;
                }
            }
            return Ok(());
        }
    }

    let mut heap_sums = vec![0.0f32; groups_per_row];
    compute_x_group_sums(
        inputs.x,
        inputs.in_features,
        QUANT_GROUP_SIZE,
        &mut heap_sums,
    );
    for (k_idx, (out_slice, &expert_idx)) in inputs
        .out
        .chunks_exact_mut(inputs.out_features)
        .zip(inputs.expert_indices)
        .enumerate()
    {
        if k_idx > 0 && Some(expert_idx) == first_expert {
            out_slice.fill(0.0);
        } else {
            let expert_mat = stacked.expert_matrix(expert_idx as usize)?;
            expert_mat.qmv_scratch(inputs.x, Some(&mut heap_sums), out_slice)?;
        }
    }
    Ok(())
}

/// Exact CPU reference for dequantizing 4-bit affine packed weights to f32.
///
/// # Errors
///
/// Returns an error if weight dimensions or slice sizes do not align.
pub fn dequant_4bit_cpu(
    w_q: &[u32],
    scales: &[f32],
    biases: &[f32],
    rows: usize,
    in_features: usize,
    out: &mut [f32],
) -> Result<()> {
    flm_quant::dequant::dequant_into(
        w_q,
        scales,
        biases,
        rows,
        in_features,
        QUANT_GROUP_SIZE,
        out,
    )
}

/// Exact CPU reference for fast single-token embedding row dequantization.
///
/// # Errors
///
/// Returns an error if token id is out of bounds or dimensions mismatch.
pub fn embed_lookup_4bit_cpu(
    w_q: &[u32],
    scales: &[f32],
    biases: &[f32],
    token_id: usize,
    hidden_dim: usize,
    out: &mut [f32],
) -> Result<()> {
    let words_per_row = hidden_dim.div_ceil(8);
    let groups_per_row = hidden_dim.div_ceil(QUANT_GROUP_SIZE);

    let w_row = w_q
        .get(token_id * words_per_row..(token_id + 1) * words_per_row)
        .ok_or_else(|| Error::InvalidShape("w_q index out of bounds".to_owned()))?;
    let s_row = scales
        .get(token_id * groups_per_row..(token_id + 1) * groups_per_row)
        .ok_or_else(|| Error::InvalidShape("scales index out of bounds".to_owned()))?;
    let b_row = biases
        .get(token_id * groups_per_row..(token_id + 1) * groups_per_row)
        .ok_or_else(|| Error::InvalidShape("biases index out of bounds".to_owned()))?;

    quant_dequant_row(w_row, s_row, b_row, hidden_dim, QUANT_GROUP_SIZE, out);
    Ok(())
}

/// Inputs for fused `RMSNorm` + 4-bit GEMV CPU reference.
#[derive(Debug)]
pub struct RmsnormQmvCpuInputs<'a> {
    /// Input activation vector `x`.
    pub x: &'a [f32],
    /// `RMSNorm` scale weights `gamma`.
    pub norm_weight: &'a [f32],
    /// Epsilon for numerical stability in `RMSNorm`.
    pub eps: f32,
    /// Packed 4-bit weights `W_q`.
    pub w_q: &'a [u32],
    /// Scale factors.
    pub scales: &'a [f32],
    /// Biases.
    pub biases: &'a [f32],
    /// Number of output features.
    pub out_features: usize,
    /// Number of input features.
    pub in_features: usize,
    /// Output buffer.
    pub out: &'a mut [f32],
}

/// Exact CPU reference for fused `RMSNorm` + 4-bit GEMV: `y = (rmsnorm(x, norm_weight, eps)) @ W^T`.
///
/// # Errors
///
/// Returns an error if dimensions mismatch or computation fails.
pub fn rmsnorm_qmv_cpu(inputs: &mut RmsnormQmvCpuInputs<'_>) -> Result<()> {
    if inputs.x.len() != inputs.in_features
        || inputs.norm_weight.len() != inputs.in_features
        || inputs.out.len() != inputs.out_features
    {
        return Err(Error::Compute(
            "dimension mismatch in rmsnorm_qmv_cpu".to_owned(),
        ));
    }

    let mut norm_x = vec![0.0f32; inputs.in_features];
    crate::kernels::norm::rmsnorm_cpu(inputs.x, inputs.norm_weight, inputs.eps, &mut norm_x);
    qmv_cpu(
        &norm_x,
        inputs.w_q,
        inputs.scales,
        inputs.biases,
        inputs.out_features,
        inputs.in_features,
        inputs.out,
    )
}

/// Inputs for fused `SwiGLU` + 4-bit down projection GEMV CPU reference.
#[derive(Debug)]
pub struct SwigluDownProjCpuInputs<'a> {
    /// Gate activations.
    pub gate: &'a [f32],
    /// Up activations.
    pub up: &'a [f32],
    /// Selected expert indices.
    pub expert_indices: &'a [u32],
    /// Packed 4-bit down projection weights `W_down`.
    pub w_q: &'a [u32],
    /// Scale factors.
    pub scales: &'a [f32],
    /// Biases.
    pub biases: &'a [f32],
    /// Number of output features.
    pub out_features: usize,
    /// Number of input features (intermediate dimension).
    pub in_features: usize,
    /// Output buffer.
    pub out: &'a mut [f32],
}

const ERR_SWIGLU_DIM_MISMATCH: &str = "dimension mismatch in swiglu_down_proj_cpu";
const ERR_SWIGLU_OFFSET_OVERFLOW: &str = "offset calculation overflowed in swiglu_down_proj_cpu";
const ERR_SWIGLU_GATE_OOB: &str = "gate slice bounds exceeded in swiglu_down_proj_cpu";
const ERR_SWIGLU_UP_OOB: &str = "up slice bounds exceeded in swiglu_down_proj_cpu";
const ERR_SWIGLU_OUT_OOB: &str = "out slice bounds exceeded in swiglu_down_proj_cpu";

/// Exact CPU reference for fused `SwiGLU` + 4-bit down projection GEMV: `y = (silu(gate) * up) @ W_down^T`.
///
/// # Errors
///
/// Returns an error if dimensions mismatch or computation fails.
pub fn swiglu_down_proj_cpu(inputs: &mut SwigluDownProjCpuInputs<'_>) -> Result<()> {
    let k = inputs.expert_indices.len().max(1);
    if inputs.gate.len() != inputs.in_features * k
        || inputs.up.len() != inputs.in_features * k
        || inputs.out.len() != inputs.out_features * k
    {
        return Err(Error::Compute(ERR_SWIGLU_DIM_MISMATCH.to_owned()));
    }

    let num_experts = match inputs.expert_indices.iter().copied().max() {
        Some(max_id) => max_id as usize + 1,
        None => 1,
    };
    let shape = QuantizedShape::new(inputs.out_features, inputs.in_features, QUANT_GROUP_SIZE);
    let stacked =
        StackedQuantizedWeights::new(inputs.w_q, inputs.scales, inputs.biases, num_experts, shape);

    let first_expert = inputs.expert_indices.first().copied();
    let mut inter = vec![0.0f32; inputs.in_features];
    for (k_idx, &expert_id) in inputs.expert_indices.iter().enumerate() {
        let in_start = k_idx
            .checked_mul(inputs.in_features)
            .ok_or_else(|| Error::Compute(ERR_SWIGLU_OFFSET_OVERFLOW.to_owned()))?;
        let in_end = in_start
            .checked_add(inputs.in_features)
            .ok_or_else(|| Error::Compute(ERR_SWIGLU_OFFSET_OVERFLOW.to_owned()))?;
        let gate_slice = inputs
            .gate
            .get(in_start..in_end)
            .ok_or_else(|| Error::Compute(ERR_SWIGLU_GATE_OOB.to_owned()))?;
        let up_slice = inputs
            .up
            .get(in_start..in_end)
            .ok_or_else(|| Error::Compute(ERR_SWIGLU_UP_OOB.to_owned()))?;

        let out_start = k_idx
            .checked_mul(inputs.out_features)
            .ok_or_else(|| Error::Compute(ERR_SWIGLU_OFFSET_OVERFLOW.to_owned()))?;
        let out_end = out_start
            .checked_add(inputs.out_features)
            .ok_or_else(|| Error::Compute(ERR_SWIGLU_OFFSET_OVERFLOW.to_owned()))?;
        let out_slice = inputs
            .out
            .get_mut(out_start..out_end)
            .ok_or_else(|| Error::Compute(ERR_SWIGLU_OUT_OOB.to_owned()))?;

        if k_idx > 0 && Some(expert_id) == first_expert {
            out_slice.fill(0.0);
        } else {
            crate::kernels::elementwise::swiglu_cpu(gate_slice, up_slice, &mut inter);
            quant_gather_qmv(&inter, &stacked, expert_id as usize, out_slice)?;
        }
    }
    Ok(())
}

/// Quantized matrix-vector multiplication tensors for GPU execution.
#[derive(Debug)]
pub struct QmvTensors<'a> {
    /// Input activation vector.
    pub x: &'a GpuTensor,
    /// Packed 4-bit weights tensor.
    pub w_q: &'a GpuTensor,
    /// Scale factors tensor.
    pub scales: &'a GpuTensor,
    /// Biases tensor.
    pub biases: &'a GpuTensor,
    /// Output vector tensor.
    pub out: &'a GpuTensor,
}

/// Number of output rows packed per 128-lane workgroup in `qmv_4bit` (`4` warps × `2` rows).
pub const QMV_MULTI_ROW_ROWS_PER_WORKGROUP: u32 = 8;
/// Output feature threshold for high-occupancy `1`-row-per-warp packing (`4` rows/workgroup).
pub const QMV_SMALL_OUT_THRESHOLD: u32 = 2048;
/// Number of output rows packed per 128-lane workgroup when `out_features <= QMV_SMALL_OUT_THRESHOLD`.
pub const QMV_SMALL_OUT_ROWS_PER_WORKGROUP: u32 = 4;

/// Selects the `WORKGROUP_SIZE == 128` row-packing factor (`4` or `8` rows/workgroup) for `qmv_4bit`.
#[must_use]
pub const fn qmv_rows_per_workgroup(out_features: u32) -> u32 {
    let out_features = out_features & QMV_OUT_FEATURES_MASK;
    if out_features <= QMV_SMALL_OUT_THRESHOLD {
        QMV_SMALL_OUT_ROWS_PER_WORKGROUP
    } else {
        QMV_MULTI_ROW_ROWS_PER_WORKGROUP
    }
}

/// High bit of [`QmvParams::out_features`] requesting in-place residual accumulation (`out_y += x @ W^T`).
pub const QMV_ACCUMULATE_OUT_FLAG: u32 = 0x8000_0000;
/// Bitmask extracting the row count from [`QmvParams::out_features`].
pub const QMV_OUT_FEATURES_MASK: u32 = 0x7FFF_FFFF;
/// High bit of [`SwigluDownProjParams::out_features`] requesting in-place residual accumulation.
pub const SWIGLU_DOWN_ACCUMULATE_OUT_FLAG: u32 = 0x8000_0000;
/// Bitmask extracting the row count from [`SwigluDownProjParams::out_features`].
pub const SWIGLU_DOWN_OUT_FEATURES_MASK: u32 = 0x7FFF_FFFF;

/// Computes the 2D dispatch grid for `qmv_4bit` (`ID_QMV_4BIT`), accounting for
/// `WORKGROUP_SIZE == 128` dynamic `8`/`16`-row-per-workgroup packing and the 65,535 per-axis limit.
#[must_use]
pub fn qmv_4bit_dispatch(kernel: &dyn ComputeKernel, out_features: u32) -> Dispatch {
    let out_features = out_features & QMV_OUT_FEATURES_MASK;
    let total_wgs = if kernel.id() == ID_QMV_4BIT
        && kernel.workgroup_size()[0] == MULTI_ROW_PACK_WORKGROUP_SIZE
    {
        out_features.div_ceil(qmv_rows_per_workgroup(out_features))
    } else {
        out_features
    };
    if total_wgs <= 65_535 {
        Dispatch::xy(total_wgs, 1)
    } else {
        Dispatch::xy(65_535, total_wgs.div_ceil(65_535))
    }
}

/// Computes the 2D dispatch grid for `rmsnorm_qmv_kernel`, packing `4` or `8` rows per 128-lane workgroup.
#[must_use]
pub fn rmsnorm_qmv_dispatch(kernel: &dyn ComputeKernel, out_features: u32) -> Dispatch {
    let out_features = out_features & QMV_OUT_FEATURES_MASK;
    let total_wgs = if kernel.id() == ID_RMSNORM_QMV
        && kernel.workgroup_size()[0] == MULTI_ROW_PACK_WORKGROUP_SIZE
    {
        out_features.div_ceil(qmv_rows_per_workgroup(out_features))
    } else {
        out_features
    };
    if total_wgs <= 65_535 {
        Dispatch::xy(total_wgs, 1)
    } else {
        Dispatch::xy(65_535, total_wgs.div_ceil(65_535))
    }
}

/// Dispatch 4-bit GEMV on GPU (`qmv_4bit`).
///
/// # Errors
/// Returns an error if dispatching the GPU kernel fails or feature dimensions overflow `u32`.
pub fn qmv_gpu(
    kernel: &dyn ComputeKernel,
    tensors: &QmvTensors<'_>,
    out_features: usize,
    in_features: usize,
) -> Result<()> {
    let params = QmvParams {
        out_features: u32::try_from(out_features)
            .map_err(|e| Error::Compute(format!("out_features overflow: {e}")))?,
        in_features: u32::try_from(in_features)
            .map_err(|e| Error::Compute(format!("in_features overflow: {e}")))?,
    };
    let grid = qmv_4bit_dispatch(kernel, params.out_features);
    crate::kernels::dispatch_kernel_sync(
        tensors.x.device().as_ref(),
        kernel,
        grid,
        &[
            tensors.x,
            tensors.w_q,
            tensors.scales,
            tensors.biases,
            tensors.out,
        ],
        &params,
    )
}

/// Dispatch 4-bit GEMV with additive projection bias on GPU (`qmv_4bit_bias`, L12.28).
///
/// # Errors
/// Returns an error if dispatching the GPU kernel fails or feature dimensions overflow `u32`.
pub fn qmv_bias_gpu(
    kernel: &dyn ComputeKernel,
    tensors: &QmvTensors<'_>,
    proj_bias: &GpuTensor,
    out_features: usize,
    in_features: usize,
) -> Result<()> {
    let params = QmvParams {
        out_features: u32::try_from(out_features)
            .map_err(|e| Error::Compute(format!("out_features overflow: {e}")))?,
        in_features: u32::try_from(in_features)
            .map_err(|e| Error::Compute(format!("in_features overflow: {e}")))?,
    };
    let (grid_x, grid_y) = if params.out_features <= 65535 {
        (params.out_features, 1)
    } else {
        (65535, params.out_features.div_ceil(65535))
    };
    crate::kernels::dispatch_kernel_sync(
        tensors.x.device().as_ref(),
        kernel,
        Dispatch::xy(grid_x, grid_y),
        &[
            tensors.x,
            tensors.w_q,
            tensors.scales,
            tensors.biases,
            tensors.out,
            proj_bias,
        ],
        &params,
    )
}

/// Tensors for fused `RMSNorm` + 4-bit GEMV GPU dispatch.
#[derive(Debug)]
pub struct RmsnormQmvTensors<'a> {
    /// Input activation vector `x`.
    pub x: &'a GpuTensor,
    /// `RMSNorm` scale weights `gamma`.
    pub norm_weight: &'a GpuTensor,
    /// Packed 4-bit weights `W_q`.
    pub w_q: &'a GpuTensor,
    /// Scale factors.
    pub scales: &'a GpuTensor,
    /// Biases.
    pub biases: &'a GpuTensor,
    /// Output buffer.
    pub out: &'a GpuTensor,
}

/// Dispatch fused `RMSNorm` + 4-bit GEMV on GPU.
///
/// # Errors
/// Returns an error if dispatching the GPU kernel fails or feature dimensions overflow `u32`.
pub fn rmsnorm_qmv_gpu(
    kernel: &dyn ComputeKernel,
    tensors: &RmsnormQmvTensors<'_>,
    out_features: usize,
    in_features: usize,
    eps: f32,
) -> Result<()> {
    let params = RmsnormQmvParams {
        out_features: u32::try_from(out_features)
            .map_err(|e| Error::Compute(format!("out_features overflow: {e}")))?,
        in_features: u32::try_from(in_features)
            .map_err(|e| Error::Compute(format!("in_features overflow: {e}")))?,
        eps,
    };
    let grid = rmsnorm_qmv_dispatch(kernel, params.out_features);
    crate::kernels::dispatch_kernel_sync(
        tensors.x.device().as_ref(),
        kernel,
        grid,
        &[
            tensors.x,
            tensors.norm_weight,
            tensors.w_q,
            tensors.scales,
            tensors.biases,
            tensors.out,
        ],
        &params,
    )
}

pub mod packed_fb;
mod qgemm_tail;
pub use packed_fb::{
    ID_GATHER_QMV_4BIT_PACKED_FB, ID_QMV_4BIT_PACKED_FB, ID_QMV_LORA_EPILOGUE_PACKED_FB,
    ID_RMSNORM_QMV_PACKED_FB, ID_SWIGLU_DOWN_PROJ_PACKED_FB, PackedFallbackKind,
    get_or_compile_packed_qgemv_fallback, lookup_cached_packed_qgemv_fallbacks,
};
pub use qgemm_tail::*;
