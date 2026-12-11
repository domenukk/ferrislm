/*! ---
name: transform
description: "The motivating case for field-level layout checking. WGSL aligns `vec3<f32>` to 16 bytes, so `offset` lands at byte 16 and the block is 32 bytes. A naive Rust mirror -- `#[repr(C)] struct { scale: f32, offset: [f32; 3] }` -- puts `offset` at byte 4 and is 16 bytes. Only a field-by-field comparison rejects it; a size-only check on a same-sized near miss would let the shader read garbage."
--- */

struct Transform {
    scale: f32,
    offset: vec3<f32>,
}
var<push_constant> transform: Transform;

@group(0) @binding(0) var<storage, read_write> points: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= arrayLength(&points)) { return; }
    let p = points[gid.x];
    points[gid.x] = vec4<f32>(p.xyz * transform.scale + transform.offset, p.w);
}
