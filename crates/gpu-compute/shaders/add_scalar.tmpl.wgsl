/*! ---
name: add_scalar
description: "Parameterized WGSL compute shader for element-wise operations. Supports templated WORKGROUP_SIZE size, DELTA value, and optional bounds check."
params:
  - WORKGROUP_SIZE = u32
  - DELTA = f32
  - BOUNDS_CHECK = bool
test-matrix:
  - { WORKGROUP_SIZE: 64, DELTA: 1.0, BOUNDS_CHECK: false }
  - { WORKGROUP_SIZE: 64, DELTA: 2.0, BOUNDS_CHECK: true }
--- */

@group(0) @binding(0) var<storage, read_write> data: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    //!if BOUNDS_CHECK
    if (id.x >= arrayLength(&data)) { return; }
    //!endif
    data[id.x] += DELTA;
}
