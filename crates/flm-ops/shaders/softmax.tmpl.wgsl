/*! ---
name: softmax
description: "Numerically stable row-wise Softmax compute kernel for ferrisLM Supports portable workgroup shared-memory reductions (SUBGROUP = false) and hardware subgroup warp reductions (SUBGROUP = true, enable subgroups;) as well as Shader-F16 (enable f16;) via Scalar = enum(f32, f16)."
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - SUBGROUP = bool
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 256, SUBGROUP: false }
  - { Scalar: f16, WORKGROUP_SIZE: 256, SUBGROUP: true }
--- */


//!include "./include/wg_reduce.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = SUBGROUP

struct SoftmaxParams {
    cols: u32,
    scale: f32,
}

var<push_constant> params: SoftmaxParams;

@group(0) @binding(0) var<storage, read> in_x: array<Scalar>;
@group(0) @binding(1) var<storage, read_write> out_y: array<Scalar>;

const NEG_INF_F32: f32 = -1e30;
const MIN_DENOM_EPS: f32 = 1e-20;

@compute @workgroup_size(WORKGROUP_SIZE)
fn softmax_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32, @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    let tid = lid.x;
    let cols = params.cols;
    let base_idx = wid.x * cols;
    let scale = params.scale;

    var local_max = NEG_INF_F32;
    var i = tid;
    while (i < cols) {
        let val = f32(in_x[base_idx + i]) * scale;
        local_max = max(local_max, val);
        i += WORKGROUP_SIZE;
    }

//!if SUBGROUP
    let row_max = wg_reduce_max_f32(local_max, tid, lane_id, sg_size);
//!else
    let row_max = wg_reduce_max_f32(local_max, tid);
//!endif

    var local_sum = 0.0f;
    var j = tid;
    while (j < cols) {
        let val = f32(in_x[base_idx + j]) * scale;
        local_sum += exp(val - row_max);
        j += WORKGROUP_SIZE;
    }

//!if SUBGROUP
    let total_sum = wg_reduce_sum_f32(local_sum, tid, lane_id, sg_size);
//!else
    let total_sum = wg_reduce_sum_f32(local_sum, tid);
//!endif
    let inv_sum = 1.0f / max(total_sum, MIN_DENOM_EPS);

    var k = tid;
    while (k < cols) {
        let idx = base_idx + k;
        let val = f32(in_x[idx]) * scale;
        out_y[idx] = Scalar(exp(val - row_max) * inv_sum);
        k += WORKGROUP_SIZE;
    }
}
