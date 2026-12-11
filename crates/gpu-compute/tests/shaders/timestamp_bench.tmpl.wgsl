/*! ---
name: timestamp_bench
description: "Parameterized compute shader for timestamp benchmarking. Supports templated WORKGROUP_SIZE size and ITERATIONS count."
params:
  - WORKGROUP_SIZE: u32
  - ITERATIONS: u32
test-matrix:
  - { WORKGROUP_SIZE: 64, ITERATIONS: 100 }
--- */

@group(0) @binding(0)
var<storage, read_write> data: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    var x = data[id.x];
    for (var i = 0u; i < ITERATIONS; i = i + 1u) {
        x = sqrt(x * 1.0001 + 0.0001);
    }
    data[id.x] = x;
}
