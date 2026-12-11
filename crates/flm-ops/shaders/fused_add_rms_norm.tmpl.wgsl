/*! ---
name: fused_add_rms_norm
description: "Fused residual Add + RMSNorm kernel: updates residual_inout = residual_inout + delta in-place and computes norm_out = rms_norm(residual_inout, weight, eps) in a single workgroup pass."
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - SUBGROUP = bool
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 256, SUBGROUP: false }
  - { Scalar: f16, WORKGROUP_SIZE: 256, SUBGROUP: true }
  - { Scalar: f32, WORKGROUP_SIZE: 256, SUBGROUP: true }
--- */


//!include "./include/wg_reduce.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = SUBGROUP

struct FusedAddRmsNormParams {
    hidden_dim: u32,
    eps: f32,
}

var<push_constant> params: FusedAddRmsNormParams;

@group(0) @binding(0) var<storage, read_write> residual_inout: array<Scalar>;
@group(0) @binding(1) var<storage, read> in_delta: array<Scalar>;
@group(0) @binding(2) var<storage, read> in_weight: array<Scalar>;
@group(0) @binding(3) var<storage, read_write> norm_out: array<Scalar>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn fused_add_rms_norm_kernel(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) group_id: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(subgroup_size) sg_width: u32
//!endif
) {
    let lane = local_id.x;
    let hidden = params.hidden_dim;
    let row_offset = group_id.x * hidden;

    var acc_sq = 0.0f;
    for (var col = lane; col < hidden; col += WORKGROUP_SIZE) {
        let idx = row_offset + col;
        let fused_val = residual_inout[idx] + in_delta[idx];
        residual_inout[idx] = fused_val;
        let vf = f32(fused_val);
        acc_sq += vf * vf;
    }

//!if SUBGROUP
    let sum_sq = wg_reduce_sum_f32(acc_sq, lane, sg_lane, sg_width);
//!else
    let sum_sq = wg_reduce_sum_f32(acc_sq, lane);
//!endif

    let rsqrt_scale = Scalar(inverseSqrt(sum_sq / f32(hidden) + params.eps));

    for (var col = lane; col < hidden; col += WORKGROUP_SIZE) {
        let idx = row_offset + col;
        norm_out[idx] = residual_inout[idx] * rsqrt_scale * in_weight[col];
    }
}
