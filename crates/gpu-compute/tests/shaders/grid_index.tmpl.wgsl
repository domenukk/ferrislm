/*! ---
name: grid_index
description: "Writes the linear index of each cell, exercising a 2D workgroup shape."
--- */

struct Dims {
    width: u32,
    height: u32,
}
var<push_constant> dims: Dims;

@group(0) @binding(0) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= dims.width || id.y >= dims.height) { return; }
    out[id.y * dims.width + id.x] = id.y * dims.width + id.x;
}
