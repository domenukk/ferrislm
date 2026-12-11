/*! ---
name: f16_test
description: "f16_test WGSL compute shader template"
--- */


@group(0) @binding(0) var<storage, read>       input:  array<f16>;
@group(0) @binding(1) var<storage, read_write> output: array<f16>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&input)) { return; }
    output[id.x] = input[id.x] * f16(2.0);
}
