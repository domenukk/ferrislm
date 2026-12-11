/*! ---
name: unique_cache_dir
description: "XOR-and-add compute shader for per-context cache_dir isolation and serial sync tests."
--- */

@group(0) @binding(0) var<storage, read_write> data: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < arrayLength(&data)) {
        data[idx] = (data[idx] ^ 0x5A5AA5A5u) + 17u;
    }
}
