/*! ---
name: subgroup_ops
description: "Parameterized WGSL compute shader for subgroup operations. Supports templated WORKGROUP_SIZE size."
params:
  - WORKGROUP_SIZE: u32
test-matrix:
  - { WORKGROUP_SIZE: 64 }
--- */

@group(0) @binding(0) var<storage, read>       input:  array<u32>;
@group(0) @binding(1) var<storage, read_write> output: array<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let in_bounds = id.x < arrayLength(&input);
    var val = 0u;
    if (in_bounds) {
        val = input[id.x];
    }
    // Subgroup addition across all invocations in the subgroup (uniform control flow, W3C WGSL §14.7).
    let sum = subgroupAdd(val);
    if (in_bounds) {
        output[id.x] = sum;
    }
}
