/*! ---
name: norm
description: "RMSNorm & LayerNorm kernel for ferrisLM Computes out = rmsnorm(x, weight) Prologue/core/epilogue per DESIGN.md 6.4: the core (sum of squares, workgroup reduction, inverse RMS) lives in include/wg_reduce.tmpl.wgsl and is shared verbatim with norm_gated.tmpl.wgsl and rmsnorm_qmv.tmpl.wgsl. Only the epilogue below is specific to it."
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - LAYERNORM = bool
  - SUBGROUP = bool
  - ONE_PLUS_WEIGHT = bool
  - IN_PLACE = bool
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 256, LAYERNORM: false, SUBGROUP: false, ONE_PLUS_WEIGHT: false, IN_PLACE: false }
  - { Scalar: f32, WORKGROUP_SIZE: 256, LAYERNORM: false, SUBGROUP: false, ONE_PLUS_WEIGHT: true, IN_PLACE: false }
  - { Scalar: f32, WORKGROUP_SIZE: 256, LAYERNORM: true, SUBGROUP: false, ONE_PLUS_WEIGHT: false, IN_PLACE: false }
  - { Scalar: f32, WORKGROUP_SIZE: 256, LAYERNORM: false, SUBGROUP: true, ONE_PLUS_WEIGHT: false, IN_PLACE: false }
  - { Scalar: f32, WORKGROUP_SIZE: 256, LAYERNORM: false, SUBGROUP: true, ONE_PLUS_WEIGHT: true, IN_PLACE: false }
  - { Scalar: f32, WORKGROUP_SIZE: 256, LAYERNORM: true, SUBGROUP: true, ONE_PLUS_WEIGHT: false, IN_PLACE: false }
  - { Scalar: f16, WORKGROUP_SIZE: 256, LAYERNORM: true, SUBGROUP: true, ONE_PLUS_WEIGHT: true, IN_PLACE: false }
  - { Scalar: f32, WORKGROUP_SIZE: 256, LAYERNORM: false, SUBGROUP: false, ONE_PLUS_WEIGHT: false, IN_PLACE: true }
  - { Scalar: f32, WORKGROUP_SIZE: 256, LAYERNORM: false, SUBGROUP: true, ONE_PLUS_WEIGHT: false, IN_PLACE: true }
  - { Scalar: f16, WORKGROUP_SIZE: 256, LAYERNORM: false, SUBGROUP: false, ONE_PLUS_WEIGHT: false, IN_PLACE: true }
  - { Scalar: f16, WORKGROUP_SIZE: 256, LAYERNORM: false, SUBGROUP: true, ONE_PLUS_WEIGHT: false, IN_PLACE: true }
--- */


//!include "./include/norm_core.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = SUBGROUP

struct NormParams {
    hidden_dim: u32,
    eps: f32,
}

var<push_constant> params: NormParams;

//!if LAYERNORM
@group(0) @binding(0) var<storage, read> in_x: array<Scalar>;
@group(0) @binding(1) var<storage, read> in_weight: array<Scalar>;
@group(0) @binding(2) var<storage, read> in_bias: array<Scalar>;
@group(0) @binding(3) var<storage, read_write> out_y: array<Scalar>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn layernorm_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32, @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    let tid = lid.x;
    let dim = params.hidden_dim;
    let base_idx = wid.x * dim;

    var local_sum = 0.0f;
    var local_sum_sq = 0.0f;
    var i = tid;
    while (i < dim) {
        let v = f32(in_x[base_idx + i]);
        local_sum += v;
        local_sum_sq += v * v;
        i += WORKGROUP_SIZE;
    }

//!if SUBGROUP
    let total_sum = wg_reduce_sum_f32(local_sum, tid, lane_id, sg_size);
    let total_sq = wg_reduce_sum_f32(local_sum_sq, tid, lane_id, sg_size);
//!else
    let total_sum = wg_reduce_sum_f32(local_sum, tid);
    let total_sq = wg_reduce_sum_f32(local_sum_sq, tid);
//!endif

    let mean = total_sum / f32(dim);
    let mean_sq = total_sq / f32(dim);

    let variance = max(0.0f, mean_sq - mean * mean);
    let inv_std = Scalar(inverseSqrt(variance + params.eps));

    var j = tid;
    while (j < dim) {
        let idx = base_idx + j;
        out_y[idx] = (in_x[idx] - Scalar(mean)) * inv_std * in_weight[j] + in_bias[j];
        j += WORKGROUP_SIZE;
    }
}
//!else
//!if IN_PLACE
@group(0) @binding(0) var<storage, read_write> in_x: array<Scalar>;
@group(0) @binding(1) var<storage, read> in_weight: array<Scalar>;
//!else
@group(0) @binding(0) var<storage, read> in_x: array<Scalar>;
@group(0) @binding(1) var<storage, read> in_weight: array<Scalar>;
@group(0) @binding(2) var<storage, read_write> out_y: array<Scalar>;
//!endif

//!include "./include/rmsnorm_row_prologue.tmpl.wgsl" with Scalar = Scalar, SUBGROUP = SUBGROUP

//!if ONE_PLUS_WEIGHT
/// Gemma / Gemma-2 / Gemma-3 / Gemma-4 unit-offset RMSNorm scaling (`x * inv_rms * (1.0 + w)`).
fn rms_norm_unit_offset(x_val: Scalar, inv_rms: Scalar, w_val: Scalar) -> Scalar {
    return x_val * inv_rms * (Scalar(1.0) + w_val);
}
//!endif

//!if IN_PLACE
@compute @workgroup_size(WORKGROUP_SIZE)
fn rmsnorm_inplace_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32, @builtin(subgroup_size) sg_size: u32,
//!endif
) {
//!if SUBGROUP
    let row = evaluate_rmsnorm_row(lid, wid, lane_id, sg_size);
//!else
    let row = evaluate_rmsnorm_row(lid, wid);
//!endif
    var j = row.tid;
    while (j < row.dim) {
        let idx = row.base_idx + j;
//!if ONE_PLUS_WEIGHT
        in_x[idx] = rms_norm_unit_offset(in_x[idx], row.inv_rms, in_weight[j]);
//!else
        in_x[idx] = in_x[idx] * row.inv_rms * in_weight[j];
//!endif
        j += WORKGROUP_SIZE;
    }
}
//!else
@compute @workgroup_size(WORKGROUP_SIZE)
fn rmsnorm_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32, @builtin(subgroup_size) sg_size: u32,
//!endif
) {
//!if SUBGROUP
    let row = evaluate_rmsnorm_row(lid, wid, lane_id, sg_size);
//!else
    let row = evaluate_rmsnorm_row(lid, wid);
//!endif
    var j = row.tid;
    while (j < row.dim) {
        let idx = row.base_idx + j;
//!if ONE_PLUS_WEIGHT
        out_y[idx] = rms_norm_unit_offset(in_x[idx], row.inv_rms, in_weight[j]);
//!else
        out_y[idx] = in_x[idx] * row.inv_rms * in_weight[j];
//!endif
        j += WORKGROUP_SIZE;
    }
}
//!endif
//!endif
