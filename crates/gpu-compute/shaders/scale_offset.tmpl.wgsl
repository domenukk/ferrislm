/*! ---
name: scale_offset
description: "out = in * scale + offset.x, used to demonstrate push constant layout rules. WGSL aligns `vec3<f32>` to 16 bytes, so `offset` starts at byte 16 and the block is 32 bytes long -- not the 16 a C transliteration would produce."
params:
  - WORKGROUP_SIZE = u32
test-matrix:
  - { WORKGROUP_SIZE: 64 }
--- */

// Two `array<f32>` storage buffers: interchangeable by position, distinct by name.
@group(0) @binding(0) var<storage, read>       input:  array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

struct Transform {
    scale: f32,
    offset: vec3<f32>,
}
var<push_constant> transform: Transform;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&output)) { return; }
    output[id.x] = input[id.x] * transform.scale + transform.offset.x;
}
