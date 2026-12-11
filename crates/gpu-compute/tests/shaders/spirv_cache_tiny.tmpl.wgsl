/*! ---
name: spirv_cache_tiny
description: "Tiny identity shader for SPIR-V disk cache roundtrip tests."
--- */

@group(0) @binding(0) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    out[id.x] = f32(id.x);
}
