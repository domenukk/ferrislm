//! Prerouter speculative routing prediction head kernel and CPU reference.
//!
//! Evaluates `logits = linear_init(feats) + fc2(gelu_erf(fc1(feats)))` in a single
//! fused WGSL compute kernel or reference CPU pass.

#![forbid(unsafe_code)]

use bytemuck::{Pod, Zeroable};
use flm_common::{Error, Result};
use gpu_compute::{
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId},
    layout::ShaderType,
};

use crate::{kernels::elementwise::gelu_erf_cpu, tensor::GpuTensor};

/// Kernel identifier for the fused prerouter head.
pub const ID_PREROUTER: KernelId = KernelId::new("prerouter");

/// Default feature vector dimension: $1792 = 1536 + 2 \times 128$ (`docs/design/target_model.md` §2.5).
pub const PREROUTER_FEAT_DIM: usize = 1792;

/// Default hidden layer dimension ($512$).
pub const PREROUTER_HIDDEN_DIM: usize = 512;

/// Number of `MoE` experts ($128$).
pub const NUM_EXPERTS: usize = 128;

/// `@workgroup_size` of `prerouter.wgsl` (`prerouter_kernel`): one workgroup per token, lanes
/// striding over the hidden dimension.
///
/// The registry compiles the template with this value; hosts dispatch one workgroup per token,
/// so no host-side grid math depends on it.
pub const DEFAULT_WORKGROUP_SIZE: u32 = 128;

/// Entry point function name for the prerouter compute shader.
pub const PREROUTER_ENTRY: &str = "prerouter_kernel";
/// Kernel identifier for multi-workgroup cooperative packed-`f16x2` prerouter `FC1 + GELU` (`L188.B`).
pub const ID_PREROUTER_FC1_F16: KernelId = KernelId::new("prerouter_fc1_f16");
/// Entry point for [`ID_PREROUTER_FC1_F16`].
pub const PREROUTER_FC1_F16_ENTRY: &str = "prerouter_fc1_f16_kernel";
/// Kernel identifier for multi-workgroup cooperative packed-`f16x2` prerouter `linear_init + FC2` (`L188.B`).
pub const ID_PREROUTER_OUT_F16: KernelId = KernelId::new("prerouter_out_f16");
/// Entry point for [`ID_PREROUTER_OUT_F16`].
pub const PREROUTER_OUT_F16_ENTRY: &str = "prerouter_out_f16_kernel";
/// Output rows evaluated cooperatively per workgroup in [`ID_PREROUTER_FC1_F16`] and [`ID_PREROUTER_OUT_F16`].
pub const PREROUTER_F16_ROWS_PER_WG: u32 = 4;
/// Number of IEEE-754 `f16` weights packed into each `u32` word (`unpack2x16float`).
pub const PREROUTER_F16_PAIR_WIDTH: usize = 2;
const F16_HIGH_HALF_SHIFT_BITS: u32 = 16;
const F16_ZERO_HALF_BITS: u32 = 0;
const SINGLE_DISPATCH_Z: u32 = 1;
/// Kernel identifier for on-GPU prerouter input assembly (`h_L` ‖ `topk_cur` ‖ `topk_prev`,
/// `L103.E.1`).
pub const ID_PREROUTER_TOPK_PACK: KernelId = KernelId::new("prerouter_topk_pack");
/// Entry point of `prerouter_topk_pack.tmpl.wgsl`.
pub const PREROUTER_TOPK_PACK_ENTRY: &str = "prerouter_topk_pack_main";
/// Kernel identifier for the fused Layer-0 `ResidualGateCascade` lookahead (`L103.D.1`).
pub const ID_RESIDUAL_GATE_LOOKAHEAD: KernelId = KernelId::new("residual_gate_lookahead");
/// Entry point of `residual_gate_lookahead.tmpl.wgsl`.
pub const RESIDUAL_GATE_LOOKAHEAD_ENTRY: &str = "residual_gate_lookahead_main";

/// Push constant parameters for the fused prerouter kernel.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct PrerouterParams {
    /// Dimension of the input feature vector ($1792$).
    pub feat_dim: u32,
    /// Dimension of the intermediate hidden representation ($512$).
    pub hidden_dim: u32,
    /// Number of prediction expert logits ($128$).
    pub num_experts: u32,
    /// Optional top-k count parameter.
    pub topk: u32,
}

/// Inputs for the prerouter exact CPU reference implementation.
#[derive(Debug)]
pub struct PrerouterCpuInputs<'a> {
    /// Input feature vector.
    pub in_feats: &'a [f32],
    /// Residual linear projection weights `[num_experts, feat_dim]`.
    pub w_init: &'a [f32],
    /// First MLP layer projection weights `[hidden_dim, feat_dim]`.
    pub w_fc1: &'a [f32],
    /// Second MLP layer projection weights `[num_experts, hidden_dim]`.
    pub w_fc2: &'a [f32],
    /// Input feature dimension.
    pub feat_dim: usize,
    /// Intermediate hidden dimension.
    pub hidden_dim: usize,
    /// Output expert logit dimension.
    pub num_experts: usize,
    /// Output buffer for predicted logits.
    pub out_logits: &'a mut [f32],
}

#[inline]
fn dot_f32_simd8(a: &[f32], b: &[f32]) -> f32 {
    const LANES: usize = 8;
    let len = a.len().min(b.len());
    let a_prefix = a.get(..len).unwrap_or(a);
    let b_prefix = b.get(..len).unwrap_or(b);
    let (a_chunks, a_rem) = a_prefix.as_chunks::<LANES>();
    let (b_chunks, b_rem) = b_prefix.as_chunks::<LANES>();
    let acc = a_chunks
        .iter()
        .zip(b_chunks)
        .fold(wide::f32x8::ZERO, |acc, (&ac, &bc)| {
            wide::f32x8::new(ac).mul_add(wide::f32x8::new(bc), acc)
        });
    a_rem
        .iter()
        .zip(b_rem)
        .fold(acc.reduce_add(), |s, (&av, &bv)| av.mul_add(bv, s))
}

/// Exact CPU reference implementation for prerouter head:
/// `logits = linear_init(feats) + fc2(gelu_erf(fc1(feats)))`
///
/// # Panics
///
/// Panics if input slices do not match dimensions specified in `inputs`.
pub fn prerouter_cpu(inputs: &mut PrerouterCpuInputs<'_>) {
    assert_eq!(inputs.in_feats.len(), inputs.feat_dim);
    assert_eq!(inputs.w_init.len(), inputs.num_experts * inputs.feat_dim);
    assert_eq!(inputs.w_fc1.len(), inputs.hidden_dim * inputs.feat_dim);
    assert_eq!(inputs.w_fc2.len(), inputs.num_experts * inputs.hidden_dim);
    assert_eq!(inputs.out_logits.len(), inputs.num_experts);
    assert!(inputs.hidden_dim <= PREROUTER_HIDDEN_DIM);
    let mut h1 = [0.0f32; PREROUTER_HIDDEN_DIM];
    let feat_dim = inputs.feat_dim;
    let hidden_dim = inputs.hidden_dim;

    // 1. FC1 + GELU: h1 = gelu_erf(w_fc1 @ in_feats)
    for (h1_slot, w_row) in h1
        .iter_mut()
        .take(hidden_dim)
        .zip(inputs.w_fc1.chunks_exact(feat_dim))
    {
        *h1_slot = gelu_erf_cpu(dot_f32_simd8(w_row, inputs.in_feats));
    }

    // 2. linear_init + FC2: logits = (w_init @ in_feats) + (w_fc2 @ h1)
    let h1_slice = h1.get(..hidden_dim).unwrap_or(&h1);
    for ((out_slot, w_init_row), w_fc2_row) in inputs
        .out_logits
        .iter_mut()
        .take(inputs.num_experts)
        .zip(inputs.w_init.chunks_exact(feat_dim))
        .zip(inputs.w_fc2.chunks_exact(hidden_dim))
    {
        let sum_init = dot_f32_simd8(w_init_row, inputs.in_feats);
        let sum_fc2 = dot_f32_simd8(w_fc2_row, h1_slice);
        *out_slot = sum_init + sum_fc2;
    }
}

/// GPU tensor bindings for prerouter execution.
#[derive(Debug)]
pub struct PrerouterTensors<'a> {
    /// Input feature vector buffer.
    pub in_feats: &'a GpuTensor,
    /// Residual projection weights buffer.
    pub w_init: &'a GpuTensor,
    /// FC1 projection weights buffer.
    pub w_fc1: &'a GpuTensor,
    /// FC2 projection weights buffer.
    pub w_fc2: &'a GpuTensor,
    /// Output predicted logits buffer.
    pub out_logits: &'a GpuTensor,
}

/// Dispatches the fused prerouter kernel on GPU.
///
/// # Errors
///
/// Inputs for the batched prerouter exact CPU reference implementation.
#[derive(Debug)]
pub struct PrerouterBatchedCpuInputs<'a> {
    /// Stacked input feature vectors `[batch_size, feat_dim]`.
    pub in_feats: &'a [f32],
    /// Stacked residual projection weights `[batch_size, num_experts, feat_dim]`.
    pub w_init: &'a [f32],
    /// Stacked first MLP layer projection weights `[batch_size, hidden_dim, feat_dim]`.
    pub w_fc1: &'a [f32],
    /// Stacked second MLP layer projection weights `[batch_size, num_experts, hidden_dim]`.
    pub w_fc2: &'a [f32],
    /// Input feature dimension.
    pub feat_dim: usize,
    /// Intermediate hidden dimension.
    pub hidden_dim: usize,
    /// Output expert logit dimension.
    pub num_experts: usize,
    /// Number of batched heads.
    pub batch_size: usize,
    /// Output buffer for predicted logits `[batch_size, num_experts]`.
    pub out_logits: &'a mut [f32],
}

/// Exact CPU reference implementation for batched prerouter heads:
/// `logits[b] = linear_init[b](feats[b]) + fc2[b](gelu_erf(fc1[b](feats[b])))`
///
/// # Panics
///
/// Panics if input slices do not match dimensions specified in `inputs`.
pub fn prerouter_batched_cpu(inputs: &mut PrerouterBatchedCpuInputs<'_>) {
    let bs = inputs.batch_size;
    assert_eq!(inputs.in_feats.len(), bs * inputs.feat_dim);
    assert_eq!(
        inputs.w_init.len(),
        bs * inputs.num_experts * inputs.feat_dim
    );
    assert_eq!(inputs.w_fc1.len(), bs * inputs.hidden_dim * inputs.feat_dim);
    assert_eq!(
        inputs.w_fc2.len(),
        bs * inputs.num_experts * inputs.hidden_dim
    );
    assert_eq!(inputs.out_logits.len(), bs * inputs.num_experts);
    assert!(inputs.hidden_dim <= PREROUTER_HIDDEN_DIM);

    if bs == 0 {
        return;
    }

    let feat_dim = inputs.feat_dim;
    let hidden_dim = inputs.hidden_dim;
    let num_experts = inputs.num_experts;

    for (b, cur_out) in inputs.out_logits.chunks_exact_mut(num_experts).enumerate() {
        let feat_offset = b * feat_dim;
        let init_offset = b * (num_experts * feat_dim);
        let fc1_offset = b * (hidden_dim * feat_dim);
        let fc2_offset = b * (num_experts * hidden_dim);

        let cur_feats = inputs
            .in_feats
            .get(feat_offset..feat_offset + feat_dim)
            .unwrap_or(&[]);
        let cur_w_init = inputs
            .w_init
            .get(init_offset..init_offset + num_experts * feat_dim)
            .unwrap_or(&[]);
        let cur_w_fc1 = inputs
            .w_fc1
            .get(fc1_offset..fc1_offset + hidden_dim * feat_dim)
            .unwrap_or(&[]);
        let cur_w_fc2 = inputs
            .w_fc2
            .get(fc2_offset..fc2_offset + num_experts * hidden_dim)
            .unwrap_or(&[]);

        let mut single_inputs = PrerouterCpuInputs {
            in_feats: cur_feats,
            w_init: cur_w_init,
            w_fc1: cur_w_fc1,
            w_fc2: cur_w_fc2,
            feat_dim,
            hidden_dim,
            num_experts,
            out_logits: cur_out,
        };
        prerouter_cpu(&mut single_inputs);
    }
}

/// Dispatches the fused prerouter kernel on GPU.
///
/// # Errors
///
/// Returns an error if dispatching fails or dimensions overflow `u32`.
pub fn prerouter_gpu(
    kernel: &dyn ComputeKernel,
    tensors: &PrerouterTensors<'_>,
    feat_dim: usize,
    hidden_dim: usize,
    num_experts: usize,
    topk: usize,
) -> Result<()> {
    prerouter_batched_gpu(kernel, tensors, feat_dim, hidden_dim, num_experts, topk, 1)
}

/// Dispatches the batched prerouter kernel on GPU across `batch_size` heads.
///
/// # Errors
///
/// Returns an error if dispatching fails or dimensions overflow `u32`.
pub fn prerouter_batched_gpu(
    kernel: &dyn ComputeKernel,
    tensors: &PrerouterTensors<'_>,
    feat_dim: usize,
    hidden_dim: usize,
    num_experts: usize,
    topk: usize,
    batch_size: usize,
) -> Result<()> {
    let params = PrerouterParams {
        feat_dim: u32::try_from(feat_dim)
            .map_err(|e| Error::Compute(format!("feat_dim overflow: {e}")))?,
        hidden_dim: u32::try_from(hidden_dim)
            .map_err(|e| Error::Compute(format!("hidden_dim overflow: {e}")))?,
        num_experts: u32::try_from(num_experts)
            .map_err(|e| Error::Compute(format!("num_experts overflow: {e}")))?,
        topk: u32::try_from(topk).map_err(|e| Error::Compute(format!("topk overflow: {e}")))?,
    };
    let batch_u32 = u32::try_from(batch_size)
        .map_err(|e| Error::Compute(format!("batch_size overflow: {e}")))?;

    crate::kernels::dispatch_kernel_sync(
        tensors.in_feats.device().as_ref(),
        kernel,
        Dispatch::new(batch_u32, 1, 1),
        &[
            tensors.in_feats,
            tensors.w_init,
            tensors.w_fc1,
            tensors.w_fc2,
            tensors.out_logits,
        ],
        &params,
    )
}

/// Compile the on-GPU prerouter input assembly kernel (`ID_PREROUTER_TOPK_PACK`), which packs
/// `h_L` with the one-hot `topk_cur` / `topk_prev` slices without a host round-trip.
///
/// # Errors
/// Returns [`Error::Compute`] if shader template expansion or pipeline compilation fails.
pub fn compile_prerouter_topk_pack_kernel(
    device: &dyn gpu_compute::ComputeDevice,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    crate::kernels::compile_single_variant_kernel(
        device,
        ID_PREROUTER_TOPK_PACK,
        PREROUTER_TOPK_PACK_ENTRY,
        crate::shader::prerouter_topk_pack::TEST_MATRIX
            .first()
            .copied()
            .map(crate::shader::prerouter_topk_pack::Params::expand),
    )
}

/// Compile the fused Layer-0 `ResidualGateCascade` lookahead kernel
/// (`ID_RESIDUAL_GATE_LOOKAHEAD`), which emits the top-`M_early` prefetch candidates for the
/// cascade layers from `RMSNorm(h_0)`.
///
/// # Errors
/// Returns [`Error::Compute`] if shader template expansion or pipeline compilation fails.
pub fn compile_residual_gate_lookahead_kernel(
    device: &dyn gpu_compute::ComputeDevice,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    crate::kernels::compile_single_variant_kernel(
        device,
        ID_RESIDUAL_GATE_LOOKAHEAD,
        RESIDUAL_GATE_LOOKAHEAD_ENTRY,
        crate::shader::residual_gate_lookahead::TEST_MATRIX
            .first()
            .copied()
            .map(crate::shader::residual_gate_lookahead::Params::expand),
    )
}

/// Number of packed `u32` (`f16x2`) words required to store one weight row of length `row_dim`.
#[must_use]
pub const fn packed_f16x2_row_words(row_dim: usize) -> usize {
    row_dim.div_ceil(PREROUTER_F16_PAIR_WIDTH)
}

/// Pack a row-major `[num_rows, row_dim]` `f32` matrix into `[num_rows, div_ceil(row_dim, 2)]`
/// IEEE-754 `f16x2` `u32` words compatible with WGSL `unpack2x16float` (`L188.B`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `weights.len() != num_rows * row_dim` or arithmetic overflows.
pub fn pack_prerouter_rows_f16x2(
    weights: &[f32],
    num_rows: usize,
    row_dim: usize,
) -> Result<Vec<u32>> {
    let expected = num_rows
        .checked_mul(row_dim)
        .ok_or_else(|| Error::InvalidShape("prerouter f16x2 matrix size overflow".to_owned()))?;
    if weights.len() != expected {
        return Err(Error::InvalidShape(format!(
            "prerouter f16x2 pack length mismatch: got {}, expected {expected} ({num_rows}x{row_dim})",
            weights.len()
        )));
    }
    let row_words = packed_f16x2_row_words(row_dim);
    let total_words = num_rows
        .checked_mul(row_words)
        .ok_or_else(|| Error::InvalidShape("prerouter f16x2 word count overflow".to_owned()))?;
    let mut out = Vec::with_capacity(total_words);
    if row_dim == 0 {
        return Ok(out);
    }
    for row in weights.chunks_exact(row_dim) {
        for pair in row.chunks(PREROUTER_F16_PAIR_WIDTH) {
            let lo = match pair.first() {
                Some(&v) => u32::from(half::f16::from_f32(v).to_bits()),
                None => F16_ZERO_HALF_BITS,
            };
            let hi = match pair.get(1) {
                Some(&v) => u32::from(half::f16::from_f32(v).to_bits()),
                None => F16_ZERO_HALF_BITS,
            };
            out.push(lo | (hi << F16_HIGH_HALF_SHIFT_BITS));
        }
    }
    Ok(out)
}

/// Compile the two-pass multi-workgroup cooperative packed-`f16x2` prerouter kernels (`L188.B`).
///
/// Returns `(fc1_kernel, out_kernel)`. Uses standard WGSL `unpack2x16float` and workgroup shared
/// memory reduction so all subgroup sizes (`SG16`/`SG32`/`SG64`), Lavapipe, and `wasm32` WebGPU
/// execute without requiring optional shader-f16 storage buffer features when `dtype == DType::F32`.
///
/// # Errors
/// Returns [`Error::InvalidDType`] if `dtype` is unsupported, or [`Error::Compute`] on compile failure.
pub fn compile_prerouter_f16_kernels(
    device: &dyn gpu_compute::ComputeDevice,
    dtype: flm_common::DType,
) -> Result<(
    std::sync::Arc<dyn ComputeKernel>,
    std::sync::Arc<dyn ComputeKernel>,
)> {
    let scalar = match dtype {
        flm_common::DType::F32 => crate::shader::prerouter::Scalar::F32,
        flm_common::DType::F16 => crate::shader::prerouter::Scalar::F16,
        other => {
            return Err(Error::InvalidDType(format!(
                "packed f16 prerouter requires F32 or F16 activation dtype, got {other:?}"
            )));
        }
    };
    let hidden_template_dim = u32::try_from(PREROUTER_HIDDEN_DIM)
        .map_err(|e| Error::InvalidShape(format!("PREROUTER_HIDDEN_DIM u32 overflow: {e}")))?;
    let fc1_src = crate::shader::prerouter::Params::builder()
        .scalar(scalar)
        .workgroup_size(DEFAULT_WORKGROUP_SIZE)
        .prerouter_hidden_dim(hidden_template_dim)
        .packed_f16_fc1(true)
        .build()
        .expand();
    let out_src = crate::shader::prerouter::Params::builder()
        .scalar(scalar)
        .workgroup_size(DEFAULT_WORKGROUP_SIZE)
        .prerouter_hidden_dim(hidden_template_dim)
        .packed_f16_out(true)
        .build()
        .expand();
    let fc1 = crate::kernels::compile_single_variant_kernel(
        device,
        ID_PREROUTER_FC1_F16,
        PREROUTER_FC1_F16_ENTRY,
        Some(fc1_src),
    )?;
    let out = crate::kernels::compile_single_variant_kernel(
        device,
        ID_PREROUTER_OUT_F16,
        PREROUTER_OUT_F16_ENTRY,
        Some(out_src),
    )?;
    Ok((fc1, out))
}

/// Bindings and geometry for [`record_prerouter_f16_mlp`] (`L188.B`).
pub struct PrerouterF16Dispatch<'a> {
    /// Compiled `prerouter_fc1_f16_kernel`.
    pub fc1_kernel: &'a dyn ComputeKernel,
    /// Compiled `prerouter_out_f16_kernel`.
    pub out_kernel: &'a dyn ComputeKernel,
    /// Input feature buffer `[batch_heads, feat_dim]`.
    pub in_feats: &'a dyn gpu_compute::Binding,
    /// Intermediate GELU hidden activation scratch `[batch_heads, hidden_dim]`.
    pub h1_scratch: &'a dyn gpu_compute::Binding,
    /// Packed `f16x2` `w_init` buffer `[total_heads, num_experts, div_ceil(feat_dim, 2)]`.
    pub w_init_f16x2: &'a dyn gpu_compute::Binding,
    /// Packed `f16x2` `w_fc1` buffer `[total_heads, hidden_dim, div_ceil(feat_dim, 2)]`.
    pub w_fc1_f16x2: &'a dyn gpu_compute::Binding,
    /// Packed `f16x2` `w_fc2` buffer `[total_heads, num_experts, div_ceil(hidden_dim, 2)]`.
    pub w_fc2_f16x2: &'a dyn gpu_compute::Binding,
    /// Output expert logit buffer `[batch_heads, num_experts]`.
    pub out_logits: &'a dyn gpu_compute::Binding,
    /// Input feature dimension per head.
    pub feat_dim: usize,
    /// Intermediate hidden dimension per head.
    pub hidden_dim: usize,
    /// Output expert count per head.
    pub num_experts: usize,
    /// Number of consecutive heads evaluated in this dispatch (`1` for per-layer, `num_heads` for batched).
    pub batch_heads: usize,
    /// Starting head index in the stacked `w_*_f16x2` weight buffers (`0` for batched, `head_idx` for single).
    pub head_offset: usize,
}

impl core::fmt::Debug for PrerouterF16Dispatch<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PrerouterF16Dispatch")
            .field("feat_dim", &self.feat_dim)
            .field("hidden_dim", &self.hidden_dim)
            .field("num_experts", &self.num_experts)
            .field("batch_heads", &self.batch_heads)
            .field("head_offset", &self.head_offset)
            .finish_non_exhaustive()
    }
}

/// Record the two-pass multi-workgroup cooperative packed-`f16x2` prerouter MLP (`FC1 + GELU`,
/// barrier, `linear_init + FC2`, barrier) into `cmd` (`L188.B`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] on dimension overflow or [`Error::Compute`] on dispatch failure.
pub fn record_prerouter_f16_mlp(
    cmd: &mut gpu_compute::CommandStream,
    d: &PrerouterF16Dispatch<'_>,
) -> Result<()> {
    if d.batch_heads == 0 || d.num_experts == 0 {
        return Ok(());
    }
    let feat_dim = u32::try_from(d.feat_dim)
        .map_err(|e| Error::InvalidShape(format!("prerouter feat_dim u32 overflow: {e}")))?;
    let hidden_dim = u32::try_from(d.hidden_dim)
        .map_err(|e| Error::InvalidShape(format!("prerouter hidden_dim u32 overflow: {e}")))?;
    let num_experts = u32::try_from(d.num_experts)
        .map_err(|e| Error::InvalidShape(format!("prerouter num_experts u32 overflow: {e}")))?;
    let batch_y = u32::try_from(d.batch_heads)
        .map_err(|e| Error::InvalidShape(format!("prerouter batch_heads u32 overflow: {e}")))?;
    let head_offset = u32::try_from(d.head_offset)
        .map_err(|e| Error::InvalidShape(format!("prerouter head_offset u32 overflow: {e}")))?;

    let params = PrerouterParams {
        feat_dim,
        hidden_dim,
        num_experts,
        topk: head_offset,
    };
    let push_bytes = bytemuck::bytes_of(&params);

    if hidden_dim > 0 {
        let fc1_groups_x = hidden_dim.div_ceil(PREROUTER_F16_ROWS_PER_WG);
        cmd.dispatch_with(
            d.fc1_kernel,
            Dispatch::new(fc1_groups_x, batch_y, SINGLE_DISPATCH_Z),
            &[d.in_feats, d.w_fc1_f16x2, d.h1_scratch],
            push_bytes,
        )
        .map_err(|e| Error::Compute(format!("prerouter_fc1_f16 dispatch failed: {e}")))?;
        cmd.barrier(
            gpu_compute::recorder::Stage::Compute,
            gpu_compute::recorder::Stage::Compute,
        )
        .map_err(|e| Error::Compute(format!("prerouter_fc1_f16 barrier failed: {e}")))?;
    }

    let out_groups_x = num_experts.div_ceil(PREROUTER_F16_ROWS_PER_WG);
    cmd.dispatch_with(
        d.out_kernel,
        Dispatch::new(out_groups_x, batch_y, SINGLE_DISPATCH_Z),
        &[
            d.in_feats,
            d.h1_scratch,
            d.w_init_f16x2,
            d.w_fc2_f16x2,
            d.out_logits,
        ],
        push_bytes,
    )
    .map_err(|e| Error::Compute(format!("prerouter_out_f16 dispatch failed: {e}")))?;
    cmd.barrier(
        gpu_compute::recorder::Stage::Compute,
        gpu_compute::recorder::Stage::Compute,
    )
    .map_err(|e| Error::Compute(format!("prerouter_out_f16 barrier failed: {e}")))
}

/// CPU reference matching the packed IEEE-754 `f16` weight representation with `f32` accumulation (`L188.B`).
pub fn prerouter_f16_cpu(inputs: &mut PrerouterCpuInputs<'_>) {
    let mut h1 = vec![0.0_f32; inputs.hidden_dim];
    for (h_slot, w_row) in h1
        .iter_mut()
        .zip(inputs.w_fc1.chunks_exact(inputs.feat_dim.max(1)))
    {
        if inputs.feat_dim == 0 {
            *h_slot = 0.0;
            continue;
        }
        let sum = w_row
            .iter()
            .zip(inputs.in_feats.iter())
            .fold(0.0_f32, |acc, (&w, &x)| {
                half::f16::from_f32(w).to_f32().mul_add(x, acc)
            });
        *h_slot = gelu_erf_cpu(sum);
    }
    for (e, out_slot) in inputs
        .out_logits
        .iter_mut()
        .take(inputs.num_experts)
        .enumerate()
    {
        let sum_init = if inputs.feat_dim > 0
            && let Some(row) = inputs
                .w_init
                .get(e * inputs.feat_dim..(e + 1) * inputs.feat_dim)
        {
            row.iter()
                .zip(inputs.in_feats.iter())
                .fold(0.0_f32, |acc, (&w, &x)| {
                    half::f16::from_f32(w).to_f32().mul_add(x, acc)
                })
        } else {
            0.0
        };
        let sum_fc2 = if inputs.hidden_dim > 0
            && let Some(row) = inputs
                .w_fc2
                .get(e * inputs.hidden_dim..(e + 1) * inputs.hidden_dim)
        {
            row.iter().zip(h1.iter()).fold(0.0_f32, |acc, (&w, &a)| {
                half::f16::from_f32(w).to_f32().mul_add(a, acc)
            })
        } else {
            0.0
        };
        *out_slot = sum_init + sum_fc2;
    }
}
#[cfg(test)]
mod tests {
    use core::mem::{align_of, size_of};

    use super::*;

    #[test]
    fn test_prerouter_params_layout() {
        assert_eq!(
            size_of::<PrerouterParams>(),
            16,
            "PrerouterParams must be 16 bytes for push constants"
        );
        assert_eq!(align_of::<PrerouterParams>(), 4);
    }

    #[test]
    fn test_prerouter_cpu_computation() {
        let feat_dim = 4;
        let hidden_dim = 4;
        let num_experts = 4;

        let in_feats = [1.0f32, 2.0, 3.0, 4.0];
        let w_init = vec![0.1f32; num_experts * feat_dim];
        let w_fc1 = vec![0.05f32; hidden_dim * feat_dim];
        let w_fc2 = vec![0.2f32; num_experts * hidden_dim];
        let mut out_logits = [0.0f32; 4];

        let mut inputs = PrerouterCpuInputs {
            in_feats: &in_feats,
            w_init: &w_init,
            w_fc1: &w_fc1,
            w_fc2: &w_fc2,
            feat_dim,
            hidden_dim,
            num_experts,
            out_logits: &mut out_logits,
        };

        prerouter_cpu(&mut inputs);

        // Verify all 4 outputs are non-zero and finite
        for &val in &out_logits {
            assert!(val.is_finite());
            assert!(val > 0.0);
        }
    }

    #[test]
    fn test_prerouter_batched_cpu_bit_identical() {
        let feat_dim = 4;
        let hidden_dim = 4;
        let num_experts = 4;
        let batch_size = 3;

        let in_feats = vec![
            1.0f32, 2.0, 3.0, 4.0, // batch 0
            0.5, 1.5, 2.5, 3.5, // batch 1
            -1.0, 0.0, 1.0, 2.0, // batch 2
        ];
        let w_init = vec![0.1f32; batch_size * num_experts * feat_dim];
        let w_fc1 = vec![0.05f32; batch_size * hidden_dim * feat_dim];
        let w_fc2 = vec![0.2f32; batch_size * num_experts * hidden_dim];

        let mut batched_out = vec![0.0f32; batch_size * num_experts];
        let mut batched_inputs = PrerouterBatchedCpuInputs {
            in_feats: &in_feats,
            w_init: &w_init,
            w_fc1: &w_fc1,
            w_fc2: &w_fc2,
            feat_dim,
            hidden_dim,
            num_experts,
            batch_size,
            out_logits: &mut batched_out,
        };
        prerouter_batched_cpu(&mut batched_inputs);

        for b in 0..batch_size {
            let mut single_out = vec![0.0f32; num_experts];
            let mut single_inputs = PrerouterCpuInputs {
                in_feats: &in_feats[b * feat_dim..(b + 1) * feat_dim],
                w_init: &w_init[b * num_experts * feat_dim..(b + 1) * num_experts * feat_dim],
                w_fc1: &w_fc1[b * hidden_dim * feat_dim..(b + 1) * hidden_dim * feat_dim],
                w_fc2: &w_fc2[b * num_experts * hidden_dim..(b + 1) * num_experts * hidden_dim],
                feat_dim,
                hidden_dim,
                num_experts,
                out_logits: &mut single_out,
            };
            prerouter_cpu(&mut single_inputs);
            assert_eq!(
                &batched_out[b * num_experts..(b + 1) * num_experts],
                &single_out[..]
            );
        }
    }

    fn verify_packed_f16_mlp_on_device(
        device: &std::sync::Arc<dyn gpu_compute::ComputeDevice>,
        feat_dim: usize,
        hidden_dim: usize,
        num_experts: usize,
        num_heads: usize,
    ) {
        const MAX_ABS_TOL: f32 = 2e-3;
        let (fc1_kernel, out_kernel) =
            compile_prerouter_f16_kernels(device.as_ref(), flm_common::DType::F32)
                .expect("compile f16 prerouter kernels");

        let make_vals = |len: usize, scale: f32, seed: u64| -> Vec<f32> {
            (0..len)
                .map(|i| {
                    let s = seed
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add((i as u64).wrapping_mul(1_442_695_040_888_963_407) + 1);
                    let raw16 = u16::try_from(s >> 48).expect("16-bit shift fits u16");
                    let centered = (f32::from(raw16) / 32_768.0) - 1.0;
                    centered * scale
                })
                .collect()
        };
        let in_feats = make_vals(num_heads * feat_dim, 0.5, 11);
        let w_init = make_vals(num_heads * num_experts * feat_dim, 0.04, 23);
        let w_fc1 = make_vals(num_heads * hidden_dim * feat_dim, 0.04, 37);
        let w_fc2 = make_vals(num_heads * num_experts * hidden_dim, 0.04, 53);

        let init_packed =
            pack_prerouter_rows_f16x2(&w_init, num_heads * num_experts, feat_dim).expect("pack");
        let fc1_packed =
            pack_prerouter_rows_f16x2(&w_fc1, num_heads * hidden_dim, feat_dim).expect("pack");
        let fc2_packed =
            pack_prerouter_rows_f16x2(&w_fc2, num_heads * num_experts, hidden_dim).expect("pack");

        let alloc = device.as_ref();
        let w_init_buf = gpu_compute::TypedBuffer::storage_from(alloc, &init_packed).expect("buf");
        let w_fc1_buf = gpu_compute::TypedBuffer::storage_from(alloc, &fc1_packed).expect("buf");
        let w_fc2_buf = gpu_compute::TypedBuffer::storage_from(alloc, &fc2_packed).expect("buf");

        let mut expected = vec![0.0_f32; num_heads * num_experts];
        for h in 0..num_heads {
            let mut ref_in = PrerouterCpuInputs {
                in_feats: &in_feats[h * feat_dim..(h + 1) * feat_dim],
                w_init: &w_init[h * num_experts * feat_dim..(h + 1) * num_experts * feat_dim],
                w_fc1: &w_fc1[h * hidden_dim * feat_dim..(h + 1) * hidden_dim * feat_dim],
                w_fc2: &w_fc2[h * num_experts * hidden_dim..(h + 1) * num_experts * hidden_dim],
                feat_dim,
                hidden_dim,
                num_experts,
                out_logits: &mut expected[h * num_experts..(h + 1) * num_experts],
            };
            prerouter_f16_cpu(&mut ref_in);
        }

        // 1. Batched multi-WG dispatch (`batch_heads = num_heads`, `head_offset = 0`).
        let feats_buf = gpu_compute::TypedBuffer::storage_from(alloc, &in_feats).expect("feats");
        let h1_buf =
            gpu_compute::TypedBuffer::<f32>::storage(alloc, num_heads * hidden_dim).expect("h1");
        let out_buf =
            gpu_compute::TypedBuffer::<f32>::storage(alloc, num_heads * num_experts).expect("out");
        let mut cmd = gpu_compute::CommandStream::new(std::sync::Arc::clone(device));
        cmd.begin().expect("begin batched");
        record_prerouter_f16_mlp(
            &mut cmd,
            &PrerouterF16Dispatch {
                fc1_kernel: fc1_kernel.as_ref(),
                out_kernel: out_kernel.as_ref(),
                in_feats: &feats_buf,
                h1_scratch: &h1_buf,
                w_init_f16x2: &w_init_buf,
                w_fc1_f16x2: &w_fc1_buf,
                w_fc2_f16x2: &w_fc2_buf,
                out_logits: &out_buf,
                feat_dim,
                hidden_dim,
                num_experts,
                batch_heads: num_heads,
                head_offset: 0,
            },
        )
        .expect("record batched");
        cmd.submit_and_wait().expect("submit and wait batched");
        let got_batched = out_buf.read().expect("read batched");
        for (i, (&g, &e)) in got_batched.iter().zip(&expected).enumerate() {
            assert!(
                (g - e).abs() <= MAX_ABS_TOL,
                "batched mismatch at {i}: got {g}, expected {e}",
            );
        }

        // 2. Single-head multi-WG dispatch (`batch_heads = 1`, `head_offset = head`).
        let single_h1 = gpu_compute::TypedBuffer::<f32>::storage(alloc, hidden_dim).expect("sh1");
        let single_out =
            gpu_compute::TypedBuffer::<f32>::storage(alloc, num_experts).expect("sout");
        for head in 0..num_heads {
            let single_feats = gpu_compute::TypedBuffer::storage_from(
                alloc,
                &in_feats[head * feat_dim..(head + 1) * feat_dim],
            )
            .expect("sfeats");
            let mut scmd = gpu_compute::CommandStream::new(std::sync::Arc::clone(device));
            scmd.begin().expect("begin single");
            record_prerouter_f16_mlp(
                &mut scmd,
                &PrerouterF16Dispatch {
                    fc1_kernel: fc1_kernel.as_ref(),
                    out_kernel: out_kernel.as_ref(),
                    in_feats: &single_feats,
                    h1_scratch: &single_h1,
                    w_init_f16x2: &w_init_buf,
                    w_fc1_f16x2: &w_fc1_buf,
                    w_fc2_f16x2: &w_fc2_buf,
                    out_logits: &single_out,
                    feat_dim,
                    hidden_dim,
                    num_experts,
                    batch_heads: 1,
                    head_offset: head,
                },
            )
            .expect("record single");
            scmd.submit_and_wait().expect("submit and wait single");
            let got_single = single_out.read().expect("read single");
            let exp_slice = &expected[head * num_experts..(head + 1) * num_experts];
            for (e_idx, (&g, &e)) in got_single.iter().zip(exp_slice).enumerate() {
                assert!(
                    (g - e).abs() <= MAX_ABS_TOL,
                    "single head {head} expert {e_idx}: got {g}, expected {e}",
                );
            }
        }
    }

    #[test]
    fn test_l188b_packed_f16_multi_wg_prerouter_vulkan_and_wgpu_parity() {
        // Verify exact 8B & 35B byte footprint (zero dual f32 copy): 37.5 MiB (8B) and 132.0 MiB (35B).
        let bytes_8b = 16usize
            * (128 * packed_f16x2_row_words(2304)
                + 384 * packed_f16x2_row_words(2304)
                + 128 * packed_f16x2_row_words(384))
            * size_of::<u32>();
        assert_eq!(bytes_8b, 39_321_600);
        let bytes_35b = 33usize
            * (256 * packed_f16x2_row_words(2560)
                + 512 * packed_f16x2_row_words(2560)
                + 256 * packed_f16x2_row_words(512))
            * size_of::<u32>();
        assert_eq!(bytes_35b, 138_412_032);

        let mut backends = 0usize;
        match gpu_compute::vulkan::Context::new() {
            Ok(vk) => {
                let dev: std::sync::Arc<dyn gpu_compute::ComputeDevice> = std::sync::Arc::new(vk);
                verify_packed_f16_mlp_on_device(&dev, 257, 384, 128, 3);
                verify_packed_f16_mlp_on_device(&dev, 512, 512, 256, 2);
                backends += 1;
            }
            Err(err) => tracing::warn!(error = %err, "Vulkan unavailable in f16 prerouter test"),
        }
        match gpu_compute::wgpu::WgpuDevice::new() {
            Ok(wgpu_ctx) => {
                let dev: std::sync::Arc<dyn gpu_compute::ComputeDevice> =
                    std::sync::Arc::new(wgpu_ctx);
                verify_packed_f16_mlp_on_device(&dev, 257, 384, 128, 3);
                verify_packed_f16_mlp_on_device(&dev, 512, 512, 256, 2);
                backends += 1;
            }
            Err(err) => tracing::warn!(error = %err, "wgpu unavailable in f16 prerouter test"),
        }
        assert!(backends > 0, "expected Vulkan or wgpu device");
    }
}
