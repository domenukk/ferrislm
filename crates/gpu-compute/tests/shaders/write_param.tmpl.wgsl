/*! ---
name: write_param
description: "Writes push-constant value into out_buf[slot_idx] to test uniform ring staging."
--- */

struct Params {
    slot_idx: u32,
    value: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<storage, read_write> out_buf: array<u32>;
var<push_constant> params: Params;

@compute @workgroup_size(1)
fn main() {
    out_buf[params.slot_idx] = params.value;
}
