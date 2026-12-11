/*! ---
name: kv_cache_write
description: "Zero-blit compute KV cache f32 row copy/scatter for single-token GQA and MLA decode"
params:
  - WORKGROUP_SIZE = u32
test-matrix:
  - { WORKGROUP_SIZE: 64 }
--- */

struct KvCacheWriteParams {
    num_elements: u32,
    dst_offset_a: u32,
    dst_offset_b: u32,
    write_second: u32,
}
var<push_constant> params: KvCacheWriteParams;

@group(0) @binding(0) var<storage, read> src_a: array<f32>;
@group(0) @binding(1) var<storage, read> src_b: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst_cache: array<f32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.num_elements) {
        return;
    }
    dst_cache[params.dst_offset_a + idx] = src_a[idx];
    if (params.write_second != 0u) {
        dst_cache[params.dst_offset_b + idx] = src_b[idx];
    }
}
