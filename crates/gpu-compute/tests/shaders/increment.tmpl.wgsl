/*! ---
name: increment
description: "Increments every element, used to check that repeated dispatches accumulate."
--- */

@group(0) @binding(0) var<storage, read_write> data: array<u32>;

@compute @workgroup_size(32)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&data)) { return; }
    data[id.x] = data[id.x] + 1u;
}
