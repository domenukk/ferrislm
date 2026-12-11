//! CPU dispatch for native `4.25 bpw` OCP `MXFP4` `MoE` gather GEMV and fused `SwiGLU` down-projection.

use gpu_compute::{buffer::BufferRef, dispatch::Dispatch, error::DeviceError};

use super::common::{extract_params, get_binding, read_f32_vec, read_u32_vec, write_f32_slice};
use crate::kernels::moe_mxfp4::{
    MOE_MXFP4_OUT_FEATURES_MASK, MoeMxfp4Params, gather_qmv_mxfp4_cpu, swiglu_down_proj_mxfp4_cpu,
};

pub(super) fn dispatch_gather_qmv_mxfp4(
    has_bias: bool,
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: MoeMxfp4Params = extract_params(params)?;
    let in_x = read_f32_vec(get_binding(bindings, 0)?)?;
    let expert_indices = read_u32_vec(get_binding(bindings, 1)?)?;
    let w_q = read_u32_vec(get_binding(bindings, 2)?)?;
    let scales_e8m0 = read_u32_vec(get_binding(bindings, 3)?)?;
    let (bias_rows, canon_ids, out_ref) = if has_bias {
        (
            Some(read_f32_vec(get_binding(bindings, 4)?)?),
            Some(read_u32_vec(get_binding(bindings, 5)?)?),
            get_binding(bindings, 6)?,
        )
    } else {
        (None, None, get_binding(bindings, 4)?)
    };
    let mut out_y = read_f32_vec(out_ref)?;
    let bias_pair = match (bias_rows.as_deref(), canon_ids.as_deref()) {
        (Some(b), Some(c)) => Some((b, c)),
        _ => None,
    };
    gather_qmv_mxfp4_cpu(
        &in_x,
        &expert_indices,
        &w_q,
        &scales_e8m0,
        bias_pair,
        &p,
        &mut out_y,
    )
    .map_err(|err| DeviceError::ExecutionFailed {
        reason: err.to_string(),
    })?;
    write_f32_slice(out_ref, &out_y)
}

pub(super) fn dispatch_swiglu_down_mxfp4(
    has_bias: bool,
    grid: Dispatch,
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: MoeMxfp4Params = extract_params(params)?;
    let gate = read_f32_vec(get_binding(bindings, 0)?)?;
    let up = read_f32_vec(get_binding(bindings, 1)?)?;
    let expert_indices = read_u32_vec(get_binding(bindings, 2)?)?;
    let w_q = read_u32_vec(get_binding(bindings, 3)?)?;
    let scales_e8m0 = read_u32_vec(get_binding(bindings, 4)?)?;
    let (bias_rows, canon_ids, out_ref) = if has_bias {
        (
            Some(read_f32_vec(get_binding(bindings, 5)?)?),
            Some(read_u32_vec(get_binding(bindings, 6)?)?),
            get_binding(bindings, 7)?,
        )
    } else {
        (None, None, get_binding(bindings, 5)?)
    };
    let mut out_y = read_f32_vec(out_ref)?;
    let out_feat = (p.out_features & MOE_MXFP4_OUT_FEATURES_MASK) as usize;
    let slots = if grid.y > 0 {
        grid.y as usize
    } else if out_feat > 0 {
        out_y.len().div_euclid(out_feat)
    } else {
        0
    };
    let bias_pair = match (bias_rows.as_deref(), canon_ids.as_deref()) {
        (Some(b), Some(c)) => Some((b, c)),
        _ => None,
    };
    swiglu_down_proj_mxfp4_cpu(
        (&gate, &up),
        &expert_indices,
        (&w_q, &scales_e8m0),
        bias_pair,
        &p,
        slots,
        &mut out_y,
    )
    .map_err(|err| DeviceError::ExecutionFailed {
        reason: err.to_string(),
    })?;
    write_f32_slice(out_ref, &out_y)
}
