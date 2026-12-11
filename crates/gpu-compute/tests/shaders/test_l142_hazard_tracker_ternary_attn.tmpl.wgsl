/*! ---
name: test_l142_hazard_tracker_ternary_attn
description: "Ternary attention kernel for hazard tracker tests."
--- */

@group(0) @binding(0) var<storage, read> q: array<u32>;
@group(0) @binding(1) var<storage, read> k: array<u32>;
@group(0) @binding(2) var<storage, read> v: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    out[i] = (q[i] ^ k[i]) + v[i];
}
