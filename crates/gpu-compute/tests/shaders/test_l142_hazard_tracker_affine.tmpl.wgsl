/*! ---
name: test_l142_hazard_tracker_affine
description: "Affine transformation kernel for hazard tracker tests."
--- */

@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
struct Params {
    offset: u32,
    count: u32,
}
var<push_constant> params: Params;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    out[i] = src[i] * params.offset + params.count;
}
