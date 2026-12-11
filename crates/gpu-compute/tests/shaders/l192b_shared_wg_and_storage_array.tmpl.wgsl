/*! ---
name: l192b_shared_wg_and_storage_array
description: "Compute shader declaring identical array<f32, 64> in both var<storage> and var<workgroup>."
--- */
struct SharedArrayBuffer {
    values: array<f32, 64>,
}

@group(0) @binding(0) var<storage, read> src_buf: SharedArrayBuffer;
@group(0) @binding(1) var<storage, read_write> dst_buf: SharedArrayBuffer;

var<workgroup> sh_values: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    sh_values[tid] = src_buf.values[tid] * 2.0;
    workgroupBarrier();
    dst_buf.values[tid] = sh_values[63u - tid] + sh_values[tid] * 0.5;
}
