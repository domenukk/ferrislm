/*! ---
name: uniform_scaled
description: "Mixes storage and uniform bindings: out = a * b + scale.x"
--- */

@group(0) @binding(0) var<storage, read>       a:     array<f32>;
@group(0) @binding(1) var<storage, read>       b:     array<f32>;
@group(0) @binding(2) var<uniform>             scale: vec4<f32>;
@group(0) @binding(3) var<storage, read_write> out:   array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&a)) { return; }
    out[id.x] = a[id.x] * b[id.x] + scale.x;
}
