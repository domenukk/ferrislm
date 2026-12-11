/*! ---
name: test_metal_shared_double
description: "Doubles each u32 element and adds 1 across separate read/write storage buffers for Metal shared-buffer tests."
--- */

@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < arrayLength(&dst)) {
        dst[i] = src[i] * 2u + 1u;
    }
}
