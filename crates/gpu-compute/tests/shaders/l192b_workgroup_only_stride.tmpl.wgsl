/*! ---
name: l192b_workgroup_only_stride
description: "Compute shader with workgroup-only array and bounded loop exercising WgpuShaderBoundsPolicy and VUID-StandaloneSpirv-None-10684."
--- */
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;

var<workgroup> sh_tile: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    sh_tile[tid] = src[tid];
    workgroupBarrier();

    var acc: f32 = 0.0;
    for (var step: u32 = 0u; step < 4u; step = step + 1u) {
        let idx = (tid + step) & 63u;
        acc = fma(sh_tile[idx], f32(step + 1u) * 0.25, acc);
    }
    dst[tid] = acc;
}
