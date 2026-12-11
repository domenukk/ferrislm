/*! ---
name: binding_group_one
description: "Binds group 1. The runtime only supports group 0, so this must be rejected with `Error::UnsupportedBindingGroup` rather than silently binding nothing."
--- */

@group(1) @binding(0) var<storage, read_write> data: array<f32>;

@compute @workgroup_size(1)
fn main() { data[0] = 1.0; }
