/*! ---
name: add_one
description: "One add per element: as close to no work as a dispatch can do, so a benchmark measures submission overhead rather than the shader."
params:
  - WORKGROUP_SIZE = u32
test-matrix:
  - { WORKGROUP_SIZE: 64 }
  - { WORKGROUP_SIZE: 128 }
--- */

@group(0) @binding(0) var<storage, read_write> data: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&data)) { return; }
    data[id.x] = data[id.x] + 1.0;
}
