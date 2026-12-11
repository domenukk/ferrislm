/*! ---
name: scalar_alias
description: "Proves a bound type parameter reaches naga as a native `alias` and a bound value parameter as a native `const`: the element type is used in an `array`, a `vec4` and a value constructor, and the workgroup size is the `const` itself rather than a pasted literal."
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 64 }
  - { Scalar: f16, WORKGROUP_SIZE: 64 }
--- */

@group(0) @binding(0) var<storage, read_write> data: array<Scalar>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&data)) { return; }
    let ones = vec4<Scalar>(Scalar(1.0));
    data[id.x] = data[id.x] * Scalar(2.0) + ones.x;
}
