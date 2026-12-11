/*! ---
name: l192b_storage_only_stride
description: "Compute shader with storage-only fixed array verifying explicit ArrayStride preservation."
--- */
struct FixedStorage {
    values: array<f32, 64>,
}

@group(0) @binding(0) var<storage, read> src_buf: FixedStorage;
@group(0) @binding(1) var<storage, read_write> dst_buf: FixedStorage;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    dst_buf.values[tid] = src_buf.values[tid] * 3.0 - 1.25;
}
