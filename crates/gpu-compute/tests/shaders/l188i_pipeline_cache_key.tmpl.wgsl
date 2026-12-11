/*! ---
name: l188i_pipeline_cache_key
description: "Minimal compute shader fixture verifying deterministic WebGPU pipeline cache key stability across comments and CRLF."
--- */
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read_write> b: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    b[gid.x] = a[gid.x];
}
