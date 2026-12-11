//! `LoRA` delta matrix-vector multiplication kernels ($h = A \cdot x$, $y \mathrel{+}= \text{scale} \cdot B \cdot h$).

use bytemuck::{Pod, Zeroable};
use flm_common::Result;
use gpu_compute::{
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId},
    layout::ShaderType,
};

/// Kernel identifier for `LoRA` down-projection ($h = A \cdot x$).
pub const ID_GEMV_LORA_A: KernelId = KernelId::new("gemv_lora_a");

/// Kernel identifier for `LoRA` up-projection accumulate ($y \mathrel{+}= \text{scale} \cdot B \cdot h$).
pub const ID_GEMV_LORA_B_ADD: KernelId = KernelId::new("gemv_lora_b_add");

/// Workgroup size for `LoRA` compute dispatches.
pub const LORA_WORKGROUP_SIZE: u32 = 64;

/// Push constant parameters for `LoRA` GEMV operations.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct GemvLoraParams {
    /// Number of input features (columns of matrix $A$).
    pub in_features: u32,
    /// Number of output features (rows of matrix $B$).
    pub out_features: u32,
    /// `LoRA` rank ($r$, rows of $A$ and columns of $B$, typically 16).
    pub rank: u32,
    /// Scaling factor $\alpha / r$ (typically 2.0).
    pub scale: f32,
}

/// Compute `LoRA` down-projection on CPU: $h\[r\] = \sum_{k} A\[r, k\] \cdot x\[k\]$.
///
/// # Panics
/// Panics if buffer dimensions do not match the declared rank and `in_features`.
pub fn gemv_lora_a_cpu(
    x: &[f32],
    lora_a: &[f32],
    rank: usize,
    in_features: usize,
    out_h: &mut [f32],
) {
    assert_eq!(x.len(), in_features, "input vector length mismatch");
    assert_eq!(lora_a.len(), rank * in_features, "matrix A length mismatch");
    assert_eq!(out_h.len(), rank, "output vector h length mismatch");

    for (h_val, a_row) in out_h.iter_mut().zip(lora_a.chunks_exact(in_features)) {
        *h_val = a_row.iter().zip(x).map(|(&a, &xi)| a * xi).sum();
    }
}

/// Compute `LoRA` up-projection accumulate on CPU: $y\[i\] \mathrel{+}= \text{scale} \cdot \sum_{r} B\[i, r\] \cdot h\[r\]$.
///
/// # Panics
/// Panics if buffer dimensions do not match the declared rank and `out_features`.
pub fn gemv_lora_b_add_cpu(
    h: &[f32],
    lora_b: &[f32],
    rank: usize,
    out_features: usize,
    scale: f32,
    out_y: &mut [f32],
) {
    assert_eq!(h.len(), rank, "vector h length mismatch");
    assert_eq!(
        lora_b.len(),
        out_features * rank,
        "matrix B length mismatch"
    );
    assert_eq!(out_y.len(), out_features, "vector y length mismatch");

    for (y_val, b_row) in out_y.iter_mut().zip(lora_b.chunks_exact(rank)) {
        let dot: f32 = b_row.iter().zip(h).map(|(&b, &hi)| b * hi).sum();
        *y_val += scale * dot;
    }
}

/// Compute full `LoRA` delta in-place on CPU: $y \mathrel{+}= \text{scale} \cdot (B @ (A @ x))$.
///
/// # Panics
/// Panics if buffer lengths are mismatched.
pub fn gemv_lora_cpu(
    x: &[f32],
    lora_a: &[f32],
    lora_b: &[f32],
    params: &GemvLoraParams,
    out_y: &mut [f32],
) {
    let rank = params.rank as usize;
    let in_features = params.in_features as usize;
    let out_features = params.out_features as usize;
    let mut h = vec![0.0f32; rank];
    gemv_lora_a_cpu(x, lora_a, rank, in_features, &mut h);
    gemv_lora_b_add_cpu(&h, lora_b, rank, out_features, params.scale, out_y);
}

/// Dispatch `LoRA` down-projection $h = A \cdot x$ synchronously on GPU.
///
/// # Errors
/// Returns error if kernel downcast or execution fails.
pub fn gemv_lora_a_sync(
    device: &dyn gpu_compute::ComputeDevice,
    kernel: &dyn ComputeKernel,
    x: &dyn gpu_compute::Binding,
    lora_a: &dyn gpu_compute::Binding,
    out_h: &dyn gpu_compute::Binding,
    in_features: u32,
    rank: u32,
) -> Result<()> {
    let params = GemvLoraParams {
        in_features,
        out_features: 0,
        rank,
        scale: 1.0,
    };
    crate::kernels::dispatch_kernel_sync(
        device,
        kernel,
        Dispatch::new(rank, 1, 1),
        &[x, lora_a, out_h],
        &params,
    )
}

/// Dispatch `LoRA` up-projection accumulate $y \mathrel{+}= \text{scale} \cdot B \cdot h$ synchronously on GPU.
///
/// # Errors
/// Returns error if kernel downcast or execution fails.
pub fn gemv_lora_b_add_sync(
    device: &dyn gpu_compute::ComputeDevice,
    kernel: &dyn ComputeKernel,
    h: &dyn gpu_compute::Binding,
    lora_b: &dyn gpu_compute::Binding,
    out_y: &dyn gpu_compute::Binding,
    params: &GemvLoraParams,
) -> Result<()> {
    let grid_x = params.out_features.div_ceil(LORA_WORKGROUP_SIZE);
    crate::kernels::dispatch_kernel_sync(
        device,
        kernel,
        Dispatch::new(grid_x, 1, 1),
        &[h, lora_b, out_y],
        params,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gemv_lora_cpu_parity() {
        let in_features = 64;
        let out_features = 128;
        let rank = 16;
        let scale = 2.0f32;

        let x: Vec<f32> = (0..in_features)
            .map(|i| {
                (f32::from(match u16::try_from(i).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                }) * 0.1)
                    .sin()
            })
            .collect();
        let lora_a: Vec<f32> = (0..rank * in_features)
            .map(|i| {
                (f32::from(match u16::try_from(i).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                }) * 0.05)
                    .cos()
                    * 0.1
            })
            .collect();
        let lora_b: Vec<f32> = (0..out_features * rank)
            .map(|i| {
                (f32::from(match u16::try_from(i).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                }) * 0.03)
                    .sin()
                    * 0.1
            })
            .collect();

        let mut y_orig: Vec<f32> = (0..out_features)
            .map(|i| {
                (f32::from(match u16::try_from(i).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                }) * 0.2)
                    .cos()
            })
            .collect();
        let mut y_target = y_orig.clone();

        let params = GemvLoraParams {
            in_features: match u32::try_from(in_features).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            },
            out_features: match u32::try_from(out_features).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            },
            rank: match u32::try_from(rank).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            },
            scale,
        };

        gemv_lora_cpu(&x, &lora_a, &lora_b, &params, &mut y_target);

        let mut h = vec![0.0f32; rank];
        gemv_lora_a_cpu(&x, &lora_a, rank, in_features, &mut h);
        gemv_lora_b_add_cpu(&h, &lora_b, rank, out_features, scale, &mut y_orig);

        for (i, (&a, &b)) in y_orig.iter().zip(&y_target).enumerate() {
            assert!((a - b).abs() < 1e-6, "Mismatch at {i}: {a} vs {b}");
        }
    }
}

/// Kernel identifier for stacked `lora_down_batch.tmpl.wgsl` (`L75.H.5`).
pub const ID_LORA_DOWN_BATCH: KernelId = KernelId::new("lora_down_batch");
/// Kernel identifier for `qmv.tmpl.wgsl` with `ENABLE_LORA_EPILOGUE = true` (`L75.H.5`).
pub const ID_QMV_LORA_EPILOGUE: KernelId = KernelId::new("qmv_lora_epilogue");
/// Kernel identifier for `rmsnorm_qmv.tmpl.wgsl` with `ENABLE_LORA_EPILOGUE = true` (`L75.H.5`).
pub const ID_RMSNORM_QMV_LORA_EPILOGUE: KernelId = KernelId::new("rmsnorm_qmv_lora_epilogue");

/// Default `LoRA` rank supported by the fused epilogue (`16`).
pub const DEFAULT_FUSED_LORA_RANK: usize = 16;
/// Maximum stacked projections per shared input vector (`8` covers `KDA` `[q, k, v, f, b, g]`).
pub const MAX_STACKED_LORA_PROJS: u32 = 8;

const LORA_DOWN_BATCH_ENTRY: &str = "lora_down_batch_kernel";
const QMV_4BIT_LORA_ENTRY: &str = "qmv_4bit_kernel";
const RMSNORM_QMV_LORA_ENTRY: &str = "rmsnorm_qmv_kernel";

/// Push constants for `lora_down_batch.tmpl.wgsl` (`L75.H.5`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct LoraDownBatchParams {
    /// Input feature dimension (`in_features`).
    pub in_features: u32,
    /// Total stacked rank rows (`K_proj * LORA_RANK`).
    pub total_rank_rows: u32,
    /// Alignment padding.
    pub pad0: u32,
    /// Alignment padding.
    pub pad1: u32,
}

/// Push constants for `qmv.tmpl.wgsl` when `ENABLE_LORA_EPILOGUE = true` (`L75.H.5`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct QmvLoraEpilogueParams {
    /// Output rows.
    pub out_features: u32,
    /// Input columns.
    pub in_features: u32,
    /// `LoRA` scaling factor (`alpha / r`).
    pub lora_scale: f32,
    /// Offset into stacked `lora_z` (`proj_idx * LORA_RANK`).
    pub lora_offset: u32,
}

/// Stacked per-input `LoRA` down-projection micro-dispatch on CPU (`L75.H.5`).
///
/// Computes `out_z[0..total_rank_rows] = stacked_lora_a[total_rank_rows, in_features] @ x[in_features]`.
///
/// # Panics
/// Panics if `out_z.len != total_rank_rows`.
pub fn lora_down_batch_cpu(
    x: &[f32],
    stacked_lora_a: &[f32],
    in_features: usize,
    total_rank_rows: usize,
    out_z: &mut [f32],
) {
    assert_eq!(
        out_z.len(),
        total_rank_rows,
        "out_z length must equal total_rank_rows"
    );
    for (row, z_slot) in out_z.iter_mut().enumerate() {
        let a_row = stacked_lora_a
            .get(row * in_features..(row + 1) * in_features)
            .unwrap_or(&[]);
        *z_slot = a_row.iter().zip(x.iter()).map(|(&a, &xv)| a * xv).sum();
    }
}

/// Quantized weight and `LoRA` operands for CPU 4-bit `QMV` + `LoRA` epilogue (`L75.H.5`).
#[derive(Debug, Clone, Copy)]
pub struct Qmv4BitLoraCpuSpec<'a> {
    /// Packed 4-bit quantized base weights.
    pub w_q: &'a [u32],
    /// Group scales.
    pub scales: &'a [f32],
    /// Group zero-point biases.
    pub biases: &'a [f32],
    /// Optional additive projection bias.
    pub proj_bias: Option<&'a [f32]>,
    /// Stacked low-rank intermediate activations (`z = x @ A^T`).
    pub lora_z: &'a [f32],
    /// `LoRA` up-projection matrix `B`.
    pub lora_b: &'a [f32],
    /// `LoRA` scaling factor (`alpha / rank`).
    pub lora_scale: f32,
    /// Offset into `lora_z` for this projection.
    pub lora_offset: usize,
    /// `LoRA` rank (`r`).
    pub rank: usize,
    /// Output feature dimension (`N`).
    pub out_features: usize,
    /// Input feature dimension (`K`).
    pub in_features: usize,
    /// Quantization group size.
    pub group_size: usize,
}

/// Fused 4-bit `QMV` + `LoRA` epilogue on CPU (`L75.H.5`).
///
/// Dequantizes 4-bit weights (`w_q`, `scales`, `biases`) and folds
/// `z[0..rank] @ lora_B[row, 0..rank] * lora_scale` directly into each output row's
/// reduction epilogue without an intermediate `lora_B` or `add_scaled` pass.
///
/// # Panics
/// Panics if `out_y.len != spec.out_features`.
pub fn qmv_4bit_lora_epilogue_cpu(x: &[f32], spec: &Qmv4BitLoraCpuSpec<'_>, out_y: &mut [f32]) {
    assert_eq!(
        out_y.len(),
        spec.out_features,
        "out_y length must equal out_features"
    );
    let num_groups = spec.in_features.div_euclid(spec.group_size);
    let words_per_row = spec.in_features.div_euclid(8);
    let words_per_group = spec.group_size.div_euclid(8);
    let z_slice = spec
        .lora_z
        .get(spec.lora_offset..spec.lora_offset + spec.rank)
        .unwrap_or(&[]);

    for (row, y_slot) in out_y.iter_mut().enumerate() {
        let mut base_dot = 0.0f32;
        for g in 0..num_groups {
            let scale = spec
                .scales
                .get(row * num_groups + g)
                .copied()
                .unwrap_or(0.0);
            let bias = spec
                .biases
                .get(row * num_groups + g)
                .copied()
                .unwrap_or(0.0);
            let word_start = row * words_per_row + g * words_per_group;
            for w_idx in 0..words_per_group {
                let Some(&packed) = spec.w_q.get(word_start + w_idx) else {
                    continue;
                };
                let col_base = g * spec.group_size + w_idx * 8;
                for nib in 0..8 {
                    let q_val =
                        f32::from(match u8::try_from((packed >> (nib * 4)) & 0xF).as_ref() {
                            Ok(&val) => val,
                            Err(_overflow) => 0,
                        });
                    let w_val = q_val.mul_add(scale, bias);
                    let xv = x.get(col_base + nib).copied().unwrap_or(0.0);
                    base_dot += w_val * xv;
                }
            }
        }
        if let Some(pb) = spec.proj_bias
            && let Some(&pb_val) = pb.get(row)
        {
            base_dot += pb_val;
        }
        let b_row = spec
            .lora_b
            .get(row * spec.rank..(row + 1) * spec.rank)
            .unwrap_or(&[]);
        let lora_dot: f32 = z_slice
            .iter()
            .zip(b_row.iter())
            .map(|(&zv, &bv)| zv * bv)
            .sum();
        *y_slot = lora_dot.mul_add(spec.lora_scale, base_dot);
    }
}

/// Fused `RMSNorm` + 4-bit `QMV` + `LoRA` epilogue on CPU (`L75.H.5`).
pub fn rmsnorm_qmv_4bit_lora_epilogue_cpu(
    x: &[f32],
    norm_weight: &[f32],
    eps: f32,
    spec: &Qmv4BitLoraCpuSpec<'_>,
    out_y: &mut [f32],
) {
    let in_f = f32::from(u16::try_from(spec.in_features).map_or(1, |v| v.max(1)));
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / in_f;
    let inv_rms = (mean_sq + eps).powf(-0.5);
    let x_norm: Vec<f32> = x
        .iter()
        .zip(norm_weight.iter())
        .map(|(&xv, &nw)| xv * inv_rms * nw)
        .collect();
    let norm_spec = Qmv4BitLoraCpuSpec {
        proj_bias: None,
        ..*spec
    };
    qmv_4bit_lora_epilogue_cpu(&x_norm, &norm_spec, out_y);
}

/// Record a stacked `lora_down_batch` (`ID_LORA_DOWN_BATCH`) micro-dispatch into `cmd`.
///
/// # Errors
/// Returns [`flm_common::Error::Compute`] if recording into `cmd` fails.
pub fn record_lora_down_batch(
    cmd: &mut gpu_compute::CommandStream,
    down_kernel: &dyn ComputeKernel,
    in_x: &dyn gpu_compute::Binding,
    stacked_lora_a: &dyn gpu_compute::Binding,
    out_z: &dyn gpu_compute::Binding,
    in_features: u32,
    total_rank_rows: u32,
) -> Result<()> {
    record_lora_down_batch_at_offset(
        cmd,
        down_kernel,
        [in_x, stacked_lora_a, out_z],
        (in_features, total_rank_rows, 0),
    )
}

/// Record a `lora_down_batch` (`ID_LORA_DOWN_BATCH`) micro-dispatch writing at `out_offset` in `out_z`.
///
/// # Errors
/// Returns [`flm_common::Error::Compute`] if recording into `cmd` fails.
pub fn record_lora_down_batch_at_offset(
    cmd: &mut gpu_compute::CommandStream,
    down_kernel: &dyn ComputeKernel,
    operands: [&dyn gpu_compute::Binding; 3],
    (in_features, total_rank_rows, out_offset): (u32, u32, u32),
) -> Result<()> {
    let [in_x, lora_a, out_z] = operands;
    let in_bytes = u64::from(in_features).saturating_mul(4);
    let mat_bytes = u64::from(total_rank_rows).saturating_mul(in_bytes);
    if total_rank_rows > 0
        && !down_kernel.as_any().is::<crate::device::cpu::CpuKernel>()
        && crate::metal_decode::supports_metal_decode_msl(cmd.device().as_ref())
        && in_x.element_layout().size() == Some(4)
        && lora_a.element_layout().size() == Some(4)
        && out_z.element_layout().size() == Some(4)
        && in_x.size_bytes() >= in_bytes
        && lora_a.size_bytes() >= mat_bytes
        && let Ok(max_out_elems) = u32::try_from(out_z.size_bytes() >> 2)
    {
        let metal_k = crate::metal_decode::get_or_compile_metal_f32_gemv_kernel(
            cmd.device(),
            crate::metal_decode::MetalF32GemvKind::LoraDownBatch,
        )?;
        let params = LoraDownBatchParams {
            in_features,
            total_rank_rows,
            pad0: out_offset,
            pad1: max_out_elems,
        };
        return cmd
            .dispatch_with(
                metal_k.as_ref(),
                crate::metal_decode::metal_f32_gemv_grid(total_rank_rows),
                &operands,
                bytemuck::bytes_of(&params),
            )
            .map_err(|e| {
                flm_common::Error::Compute(format!("metal lora_down_batch dispatch failed: {e}"))
            });
    }
    let params = LoraDownBatchParams {
        in_features,
        total_rank_rows,
        pad0: out_offset,
        pad1: 0,
    };
    cmd.dispatch_with(
        down_kernel,
        Dispatch::linear(total_rank_rows),
        &operands,
        bytemuck::bytes_of(&params),
    )
    .map_err(|e| flm_common::Error::Compute(format!("lora_down_batch dispatch failed: {e}")))
}

/// Buffer bindings for a fused 4-bit `QMV` + `LoRA` epilogue GPU dispatch (`L75.H.5`).
#[derive(Debug, Clone, Copy)]
pub struct QmvLoraEpilogueBindings<'a> {
    /// Input activation vector (`x`).
    pub in_x: &'a dyn gpu_compute::Binding,
    /// Packed 4-bit quantized base weights (`w_q`).
    pub w_q: &'a dyn gpu_compute::Binding,
    /// Group scales.
    pub scales: &'a dyn gpu_compute::Binding,
    /// Group biases.
    pub biases: &'a dyn gpu_compute::Binding,
    /// Output activation vector (`y`).
    pub out_y: &'a dyn gpu_compute::Binding,
    /// Optional/zero projection bias buffer.
    pub proj_bias: &'a dyn gpu_compute::Binding,
    /// Stacked low-rank intermediate buffer (`lora_z`).
    pub lora_z: &'a dyn gpu_compute::Binding,
    /// `LoRA` up-projection matrix buffer (`lora_b`).
    pub lora_b: &'a dyn gpu_compute::Binding,
}

/// Record a fused 4-bit `QMV` + `LoRA` epilogue (`ID_QMV_LORA_EPILOGUE`) dispatch into `cmd`.
///
/// # Errors
/// Returns [`flm_common::Error::Compute`] if recording into `cmd` fails.
pub fn record_qmv_lora_epilogue(
    cmd: &mut gpu_compute::CommandStream,
    qmv_lora_kernel: &dyn ComputeKernel,
    bindings: &QmvLoraEpilogueBindings<'_>,
    params: &QmvLoraEpilogueParams,
) -> Result<()> {
    cmd.dispatch_with(
        qmv_lora_kernel,
        Dispatch::linear(params.out_features),
        &[
            bindings.in_x,
            bindings.w_q,
            bindings.scales,
            bindings.biases,
            bindings.out_y,
            bindings.proj_bias,
            bindings.lora_z,
            bindings.lora_b,
        ],
        bytemuck::bytes_of(params),
    )
    .map_err(|e| flm_common::Error::Compute(format!("qmv_lora_epilogue dispatch failed: {e}")))
}

/// Compile `lora_down_batch` GPU kernel with parameterized `LoRA` rank (`L83.G.1`).
///
/// # Errors
/// Returns [`flm_common::Error::Compute`] if WGSL expansion or compilation fails.
pub fn compile_lora_down_batch_with_rank(
    device: &dyn gpu_compute::ComputeDevice,
    rank: u32,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    let down_tmpl = crate::shader::lora_down_batch::Params::builder()
        .scalar(crate::shader::lora_down_batch::Scalar::F32)
        .workgroup_size(LORA_WORKGROUP_SIZE)
        .lora_rank(rank)
        .max_stacked_projs(MAX_STACKED_LORA_PROJS)
        .build()
        .template();
    let spec = crate::embedded_spirv::resolve_kernel_spec(
        device,
        ID_LORA_DOWN_BATCH,
        LORA_DOWN_BATCH_ENTRY,
        Some(&down_tmpl),
        None,
    );
    device
        .compile(&spec)
        .map_err(|e| flm_common::Error::Compute(format!("compile lora_down_batch failed: {e}")))
}

/// Tuple of compiled `(lora_down_batch, qmv_lora_epilogue, rmsnorm_qmv_lora_epilogue)` GPU kernels.
pub type FusedLoraEpilogueKernels = (
    std::sync::Arc<dyn ComputeKernel>,
    std::sync::Arc<dyn ComputeKernel>,
    std::sync::Arc<dyn ComputeKernel>,
);

/// Compile `(lora_down_batch, qmv_lora_epilogue, rmsnorm_qmv_lora_epilogue)` GPU kernels (`L75.H.5`).
///
/// # Errors
/// Returns [`flm_common::Error::Compute`] if WGSL expansion or compilation fails.
pub fn compile_fused_lora_epilogue_kernels(
    device: &dyn gpu_compute::ComputeDevice,
) -> Result<FusedLoraEpilogueKernels> {
    let group_size = u32::try_from(crate::kernels::qgemm::QUANT_GROUP_SIZE).unwrap_or(64);
    compile_fused_lora_epilogue_kernels_with_group_size(device, group_size)
}

/// Compile `(lora_down_batch, qmv_lora_epilogue, rmsnorm_qmv_lora_epilogue)` GPU kernels with an explicit quantization group size (`L75.H.5`).
///
/// # Errors
/// Returns [`flm_common::Error::Compute`] if WGSL expansion or compilation fails.
pub fn compile_fused_lora_epilogue_kernels_with_group_size(
    device: &dyn gpu_compute::ComputeDevice,
    quant_group_size: u32,
) -> Result<FusedLoraEpilogueKernels> {
    let words_per_group = quant_group_size.div_euclid(8).max(1);
    let down_kernel = compile_lora_down_batch_with_rank(device, 16)?;

    let qmv_wgsl = crate::shader::qmv::Params::builder()
        .scalar(crate::shader::qmv::Scalar::F32)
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
        .map_err(|e| flm_common::Error::Compute(format!("expand qmv_lora_epilogue failed: {e}")))?;
    let qmv_spec = crate::embedded_spirv::resolve_kernel_spec(
        device,
        ID_QMV_LORA_EPILOGUE,
        QMV_4BIT_LORA_ENTRY,
        None,
        Some(&qmv_wgsl),
    );
    let qmv_kernel = device.compile(&qmv_spec).map_err(|e| {
        flm_common::Error::Compute(format!("compile qmv_lora_epilogue failed: {e}"))
    })?;

    let rms_qmv_wgsl = crate::shader::rmsnorm_qmv::Params::builder()
        .scalar(crate::shader::rmsnorm_qmv::Scalar::F32)
        .workgroup_size(64)
        .nibbles_per_word(8)
        .quant_group_size(quant_group_size)
        .words_per_group(words_per_group)
        .subgroup(false)
        .enable_lora_epilogue(true)
        .lora_rank(16)
        .build()
        .expand()
        .map_err(|e| {
            flm_common::Error::Compute(format!("expand rmsnorm_qmv_lora_epilogue failed: {e}"))
        })?;
    let rms_qmv_spec = crate::embedded_spirv::resolve_kernel_spec(
        device,
        ID_RMSNORM_QMV_LORA_EPILOGUE,
        RMSNORM_QMV_LORA_ENTRY,
        None,
        Some(&rms_qmv_wgsl),
    );
    let rms_qmv_kernel = device.compile(&rms_qmv_spec).map_err(|e| {
        flm_common::Error::Compute(format!("compile rmsnorm_qmv_lora_epilogue failed: {e}"))
    })?;

    Ok((down_kernel, qmv_kernel, rms_qmv_kernel))
}
