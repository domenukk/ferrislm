//! CPU reference dispatchers for `Affine8`, `GemmF32`, and `RmsnormQmvLoraEpilogue` kernels.

use gpu_compute::{buffer::BufferRef, error::DeviceError};

use super::common::{
    extract_params, get_binding, read_f32_vec, read_u32_vec, write_f32_slice, write_u32_slice,
};
use crate::kernels::{
    affine8::{
        DequantAffine8Params, QmvAffine8Params, QuantizeAffine8Params, dequant_affine8_cpu,
        qmv_affine8_cpu, quantize_affine8_cpu,
    },
    gemm_f32::{GemmF32Spec, GemmLayout, gemm_f32_cpu},
};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CpuGemmF32Params {
    m: u32,
    n: u32,
    k: u32,
    layout: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CpuRmsLoraPush {
    out_features: u32,
    in_features: u32,
    eps: f32,
    lora_scale: f32,
    lora_offset: u32,
}

pub(super) fn dispatch_quantize_affine8(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: QuantizeAffine8Params = extract_params(params)?;
    let in_weights = read_f32_vec(get_binding(bindings, 0)?)?;
    let wq_ref = get_binding(bindings, 1)?;
    let scales_ref = get_binding(bindings, 2)?;
    let biases_ref = get_binding(bindings, 3)?;
    let estimator = if p.estimator == 1 {
        flm_quant::Estimator::MseSearch
    } else {
        flm_quant::Estimator::RoundToNearest
    };
    let quantized = quantize_affine8_cpu(
        &in_weights,
        p.out_features as usize,
        p.in_features as usize,
        estimator,
    )
    .map_err(|e| DeviceError::ExecutionFailed {
        reason: e.to_string(),
    })?;
    write_u32_slice(wq_ref, &quantized.w_q)?;
    write_f32_slice(scales_ref, &quantized.scales)?;
    write_f32_slice(biases_ref, &quantized.biases)
}

pub(super) fn dispatch_dequant_affine8(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: DequantAffine8Params = extract_params(params)?;
    let w_q = read_u32_vec(get_binding(bindings, 0)?)?;
    let scales = read_f32_vec(get_binding(bindings, 1)?)?;
    let biases = read_f32_vec(get_binding(bindings, 2)?)?;
    let out_ref = get_binding(bindings, 3)?;
    let in_feat = p.in_features as usize;
    let total = p.total_elements as usize;
    let Some(rows) = total.checked_div(in_feat) else {
        return Err(DeviceError::ExecutionFailed {
            reason: "dequant_affine8_f32: in_features must be non-zero".to_owned(),
        });
    };
    let mut out = vec![0.0_f32; total];
    dequant_affine8_cpu(&w_q, &scales, &biases, &mut out, rows, in_feat).map_err(|e| {
        DeviceError::ExecutionFailed {
            reason: e.to_string(),
        }
    })?;
    write_f32_slice(out_ref, &out)
}

pub(super) fn dispatch_qmv_affine8(
    bindings: &[BufferRef<'_>],
    params: &[u8],
    with_bias: bool,
) -> Result<(), DeviceError> {
    const OUT_MASK: u32 = 0x7FFF_FFFF;
    const ACCUM_FLAG: u32 = 0x8000_0000;
    let p: QmvAffine8Params = extract_params(params)?;
    let x = read_f32_vec(get_binding(bindings, 0)?)?;
    let w_q = read_u32_vec(get_binding(bindings, 1)?)?;
    let scales = read_f32_vec(get_binding(bindings, 2)?)?;
    let biases = read_f32_vec(get_binding(bindings, 3)?)?;
    let out_ref = get_binding(bindings, 4)?;
    let out_feat = (p.out_features & OUT_MASK) as usize;
    let accumulate = (p.out_features & ACCUM_FLAG) != 0;
    let in_feat = p.in_features as usize;
    let proj_bias = if with_bias {
        Some(read_f32_vec(get_binding(bindings, 5)?)?)
    } else {
        None
    };
    let mut out = read_f32_vec(out_ref)?;
    let out_total = out.len();
    let batch_rows = if in_feat > 0 && out_feat > 0 {
        x.len()
            .div_euclid(in_feat)
            .min(out_total.div_euclid(out_feat))
            .max(1)
    } else {
        1
    };
    if !accumulate {
        let needed = batch_rows * out_feat;
        if out.len() < needed {
            out.resize(needed, 0.0_f32);
        }
    }
    let mut row_out = vec![0.0_f32; out_feat];
    for row in 0..batch_rows {
        let x_start = row * in_feat;
        let x_slice =
            x.get(x_start..x_start + in_feat)
                .ok_or_else(|| DeviceError::ExecutionFailed {
                    reason: format!("qmv_affine8 input slice out of range for batch row {row}"),
                })?;
        qmv_affine8_cpu(
            x_slice,
            &w_q,
            &scales,
            &biases,
            &mut row_out,
            out_feat,
            in_feat,
        )
        .map_err(|e| DeviceError::ExecutionFailed {
            reason: e.to_string(),
        })?;
        if let Some(ref b) = proj_bias {
            for (dst, &b_val) in row_out.iter_mut().zip(b.iter()) {
                *dst += b_val;
            }
        }
        let y_start = row * out_feat;
        let dst_slice = out.get_mut(y_start..y_start + out_feat).ok_or_else(|| {
            DeviceError::ExecutionFailed {
                reason: format!("qmv_affine8 output slice out of range for batch row {row}"),
            }
        })?;
        if accumulate {
            for (dst, &val) in dst_slice.iter_mut().zip(row_out.iter()) {
                *dst += val;
            }
        } else {
            dst_slice.copy_from_slice(&row_out);
        }
    }
    write_f32_slice(out_ref, &out)
}

pub(super) fn dispatch_gemm_f32(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: CpuGemmF32Params = extract_params(params)?;
    let mat_a = read_f32_vec(get_binding(bindings, 0)?)?;
    let mat_b = read_f32_vec(get_binding(bindings, 1)?)?;
    let out_ref = get_binding(bindings, 2)?;
    let (m, n, k) = (p.m as usize, p.n as usize, p.k as usize);
    let layout = if p.layout == 1 {
        GemmLayout::NT
    } else {
        GemmLayout::NN
    };
    let mut out = vec![0.0_f32; m * n];
    gemm_f32_cpu(&mat_a, &mat_b, &mut out, GemmF32Spec::new(m, n, k, layout)).map_err(|e| {
        DeviceError::ExecutionFailed {
            reason: e.to_string(),
        }
    })?;
    write_f32_slice(out_ref, &out)
}

pub(super) fn dispatch_rmsnorm_qmv_lora_epilogue(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: CpuRmsLoraPush = extract_params(params)?;
    let x = read_f32_vec(get_binding(bindings, 0)?)?;
    let norm_w = read_f32_vec(get_binding(bindings, 1)?)?;
    let w_q = read_u32_vec(get_binding(bindings, 2)?)?;
    let scales = read_f32_vec(get_binding(bindings, 3)?)?;
    let biases = read_f32_vec(get_binding(bindings, 4)?)?;
    let out_ref = get_binding(bindings, 5)?;
    let lora_z = read_f32_vec(get_binding(bindings, 6)?)?;
    let lora_b = read_f32_vec(get_binding(bindings, 7)?)?;
    let out_feat = p.out_features as usize;
    let in_feat = p.in_features as usize;
    let rank = crate::kernels::gemv_lora::DEFAULT_FUSED_LORA_RANK;
    let mut out = vec![0.0_f32; out_feat];
    let spec = crate::kernels::gemv_lora::Qmv4BitLoraCpuSpec {
        w_q: &w_q,
        scales: &scales,
        biases: &biases,
        proj_bias: None,
        lora_z: &lora_z,
        lora_b: &lora_b,
        lora_scale: p.lora_scale,
        lora_offset: p.lora_offset as usize,
        rank,
        out_features: out_feat,
        in_features: in_feat,
        group_size: crate::kernels::qgemm::QUANT_GROUP_SIZE,
    };
    crate::kernels::gemv_lora::rmsnorm_qmv_4bit_lora_epilogue_cpu(
        &x, &norm_w, p.eps, &spec, &mut out,
    );
    write_f32_slice(out_ref, &out)
}
