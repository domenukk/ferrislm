/*! ---
name: double_into
description: "Writes input[idx] * 2 into a second binding; first pipeline of the descriptor-cache zero-alloc test."
--- */

@group(0) @binding(0) var<storage, read_write> input: array<u32>;
@group(0) @binding(1) var<storage, read_write> output: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&output)) { return; }
    output[id.x] = input[id.x] * 2u;
}
