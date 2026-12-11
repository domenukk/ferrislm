/*! ---
name: fma_loop
description: "A long dependent FMA chain per element, so arithmetic dominates and dispatch overhead becomes negligible. The counterpart to `add_one.wgsl` in a benchmark."
params:
  - WORKGROUP_SIZE = u32
  - ITERATIONS = u32
test-matrix:
  - { WORKGROUP_SIZE: 64, ITERATIONS: 16 }
--- */

@group(0) @binding(0) var<storage, read_write> data: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&data)) { return; }

    var v = data[id.x];
    for (var i = 0u; i < ITERATIONS; i++) {
        // Chosen to stay near 1.0: the point is to burn cycles without the value
        // drifting to infinity or flushing to zero.
        v = v * 1.0000001 + 0.0000001;
    }
    data[id.x] = v;
}
