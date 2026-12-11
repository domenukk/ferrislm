/*! ---
name: two_entry_points
description: "Two compute entry points, so the builder has to be told which one to compile."
--- */

@group(0) @binding(0) var<storage, read_write> data: array<f32>;

@compute @workgroup_size(16)
fn negate(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&data)) { return; }
    data[id.x] = -data[id.x];
}

@compute @workgroup_size(32)
fn square(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&data)) { return; }
    data[id.x] = data[id.x] * data[id.x];
}
