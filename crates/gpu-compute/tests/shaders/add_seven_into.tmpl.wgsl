/*! ---
name: add_seven_into
description: "Writes data_a[idx] + 7 into a second binding; second pipeline of the descriptor-cache zero-alloc test."
--- */

@group(0) @binding(0) var<storage, read_write> data_a: array<u32>;
@group(0) @binding(1) var<storage, read_write> data_b: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&data_b)) { return; }
    data_b[id.x] = data_a[id.x] + 7u;
}
