/*! ---
name: atomic_add
description: "Parameterized WGSL atomic operations shader. Supports templated WORKGROUP_SIZE size and NUM_SLOTS."
params:
  - WORKGROUP_SIZE: u32
  - NUM_SLOTS: u32
test-matrix:
  - { WORKGROUP_SIZE: 64, NUM_SLOTS: 16 }
--- */

@group(0) @binding(0)
var<storage, read_write> counters: array<atomic<u32>>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let slot = id.x % NUM_SLOTS;
    atomicAdd(&counters[slot], 1u);
}
