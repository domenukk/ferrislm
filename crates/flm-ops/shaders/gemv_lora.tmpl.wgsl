/*! ---
name: gemv_lora
description: "LoRA delta matrix-vector multiplication for ferrisLM Computes: 1. gemv_lora_a_kernel: out_h[r] = sum_k in_mat[r * in_features + k] * in_vec[k] 2. gemv_lora_b_add_kernel: out_y[i] += scale * sum_r in_mat[i * rank + r] * in_vec[r]"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 64 }
  - { Scalar: f16, WORKGROUP_SIZE: 64 }
--- */

//!include "./include/common.tmpl.wgsl" with Scalar = Scalar
//!include "./include/reduce.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = false

struct GemvLoraParams {
    in_features: u32,
    out_features: u32,
    rank: u32,
    scale: f32,
}

var<push_constant> params: GemvLoraParams;

@group(0) @binding(0) var<storage, read> in_vec: array<Scalar>;
@group(0) @binding(1) var<storage, read> in_mat: array<Scalar>;
@group(0) @binding(2) var<storage, read_write> out_vec: array<Scalar>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn gemv_lora_a_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>
) {
    let r = wid.x;
    if (r >= params.rank) {
        return;
    }
    let tid = lid.x;
    let in_features = params.in_features;
    let base_a = r * in_features;

    var sum = Scalar(0.0);
    for (var k = tid; k < in_features; k += WORKGROUP_SIZE) {
        sum += in_mat[base_a + k] * in_vec[k];
    }
    let total = row_reduce_add(sum, tid);

    if (tid == 0u) {
        out_vec[r] = total;
    }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn gemv_lora_b_add_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>
) {
    let idx = wid.x * WORKGROUP_SIZE + lid.x;
    if (idx >= params.out_features) {
        return;
    }

    let rank = params.rank;
    let base_b = idx * rank;
    var sum = Scalar(0.0);
    for (var r = 0u; r < rank; r = r + 1u) {
        sum += in_mat[base_b + r] * in_vec[r];
    }

    out_vec[idx] += Scalar(params.scale) * sum;
}
