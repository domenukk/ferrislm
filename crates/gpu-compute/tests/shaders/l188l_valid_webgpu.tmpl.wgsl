/*! ---
name: l188l_valid_webgpu
description: "Valid W3C WebGPU compute shader with 16-byte-aligned uniform block and uniform workgroupBarrier."
--- */
struct Uniforms {
    count: u32,
    scale: f32,
    pad0: u32,
    pad1: u32,
}
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(1) @binding(0) var<uniform> params: Uniforms;
var<workgroup> sh_scratch: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    sh_scratch[tid] = select(0.0, src[tid], tid < params.count);
    workgroupBarrier();
    if (tid < params.count) {
        dst[tid] = sh_scratch[63u - tid] * params.scale;
    }
}
