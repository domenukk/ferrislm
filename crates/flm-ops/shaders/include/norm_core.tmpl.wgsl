/*! ---
name: norm_core
description: "RMS and Layernorm reduction fragments for ferrisLM"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - SUBGROUP = bool
--- */

//!include "./wg_reduce.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = SUBGROUP

//!if SUBGROUP
/// Computes `1 / sqrt(mean(x^2) + eps)` over `in_x[base_idx .. base_idx + dim]` keeping accumulation in f32.
fn rms_inv_scale(
    base_idx: u32,
    dim: u32,
    tid: u32,
    lane_id: u32,
    sg_size: u32,
    eps: f32,
) -> Scalar {
    var local_sum_sq = 0.0f;
    var i = tid;
    while (i < dim) {
        let v = f32(in_x[base_idx + i]);
        local_sum_sq += v * v;
        i += WORKGROUP_SIZE;
    }

    let total = wg_reduce_sum_f32(local_sum_sq, tid, lane_id, sg_size);
    let mean_sq_f32 = total / f32(dim);
    return Scalar(inverseSqrt(mean_sq_f32 + eps));
}
//!else
/// Computes `1 / sqrt(mean(x^2) + eps)` over `in_x[base_idx .. base_idx + dim]` keeping accumulation in f32.
fn rms_inv_scale(
    base_idx: u32,
    dim: u32,
    tid: u32,
    eps: f32,
) -> Scalar {
    var local_sum_sq = 0.0f;
    var i = tid;
    while (i < dim) {
        let v = f32(in_x[base_idx + i]);
        local_sum_sq += v * v;
        i += WORKGROUP_SIZE;
    }

    let total = wg_reduce_sum_f32(local_sum_sq, tid);
    let mean_sq_f32 = total / f32(dim);
    return Scalar(inverseSqrt(mean_sq_f32 + eps));
}
//!endif

/// Dispatches rms_inv_scale with or without SUBGROUP acceleration.
fn compute_inv_rms(
    base_idx: u32,
    dim: u32,
    tid: u32,
//!if SUBGROUP
    lane_id: u32,
    sg_size: u32,
//!endif
    eps: f32,
) -> Scalar {
//!if SUBGROUP
    return rms_inv_scale(base_idx, dim, tid, lane_id, sg_size, eps);
//!else
    return rms_inv_scale(base_idx, dim, tid, eps);
//!endif
}
