/*! ---
name: l192a_indirect_scale
description: "Writes scaled 2D workgroup coordinates into out_words to test indirect dispatch and zero-grid handling."
--- */

struct ScaleParams {
    factor: u32,
    base_slot: u32,
    _p0: u32,
    _p1: u32,
}

var<push_constant> params: ScaleParams;

@group(0) @binding(0) var<storage, read_write> out_words: array<u32>;

@compute @workgroup_size(1, 1, 1)
fn write_indirect_consumer(@builtin(workgroup_id) wid: vec3<u32>) {
    let idx = params.base_slot + wid.y * 2u + wid.x;
    out_words[idx] = (wid.y + 1u) * params.factor + wid.x;
}
