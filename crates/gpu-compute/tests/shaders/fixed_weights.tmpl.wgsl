/*! ---
name: fixed_weights
description: "A fixed-size uniform array, so the element count is part of the contract rather than something the host gets to choose."
--- */

@group(0) @binding(0) var<uniform> weights: array<vec4<f32>, 4>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= arrayLength(&out)) { return; }
    var total = 0.0;
    for (var i = 0u; i < 4u; i++) {
        total += weights[i].x + weights[i].y + weights[i].z + weights[i].w;
    }
    out[gid.x] = total;
}
