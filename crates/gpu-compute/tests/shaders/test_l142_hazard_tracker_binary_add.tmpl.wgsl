/*! ---
name: test_l142_hazard_tracker_binary_add
description: "Binary add kernel for hazard tracker tests."
--- */

@group(0) @binding(0) var<storage, read> lhs: array<u32>;
@group(0) @binding(1) var<storage, read> rhs: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;
struct BinaryAddParams {
    scale: u32,
    bias: u32,
}
var<push_constant> add_params: BinaryAddParams;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) invocation_id: vec3<u32>) {
    let elem_idx = invocation_id.x;
    out[elem_idx] = (lhs[elem_idx] * add_params.scale) + rhs[elem_idx] + add_params.bias;
}
