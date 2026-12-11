/*! ---
name: templated
description: "Templated shader: workgroup size, an optional bounds check and a shared include."
params:
  - WORKGROUP_SIZE: u32
  - FACTOR: f32
  - BOUNDS_CHECK: bool
  - SATURATE: bool
test-matrix:
  - { WORKGROUP_SIZE: 64, FACTOR: 2.0, BOUNDS_CHECK: false, SATURATE: false }
  - { WORKGROUP_SIZE: 64, FACTOR: 2.0, BOUNDS_CHECK: true, SATURATE: true }
--- */

//!include "./common.tmpl.wgsl"

@group(0) @binding(0) var<storage, read_write> data: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    //!if BOUNDS_CHECK
    if (id.x >= arrayLength(&data)) { return; }
    //!endif

    //!if SATURATE
    data[id.x] = saturate(scale_by(data[id.x], FACTOR));
    //!else
    data[id.x] = scale_by(data[id.x], FACTOR);
    //!endif
}
