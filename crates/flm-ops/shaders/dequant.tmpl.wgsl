/*! ---
name: dequant
description: "4-bit affine dequantization (MLX format) for ferrisLM"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - NIBBLES_PER_WORD = u32
  - QUANT_GROUP_SIZE = u32
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 256, NIBBLES_PER_WORD: 8, QUANT_GROUP_SIZE: 64 }
  - { Scalar: f16, WORKGROUP_SIZE: 256, NIBBLES_PER_WORD: 8, QUANT_GROUP_SIZE: 64 }
--- */

struct DequantParams {
    total_elements: u32,
    in_features: u32,
}

var<push_constant> params: DequantParams;

@group(0) @binding(0) var<storage, read> w_q: array<u32>;
@group(0) @binding(1) var<storage, read> scales: array<Scalar>;
@group(0) @binding(2) var<storage, read> biases: array<Scalar>;
@group(0) @binding(3) var<storage, read_write> out_f32: array<Scalar>;

//!include "./include/dequant_core.tmpl.wgsl" with Scalar = Scalar, QUANT_GROUP_SIZE = QUANT_GROUP_SIZE, CODES_PER_WORD = NIBBLES_PER_WORD, CODE_BITS = 4

@compute @workgroup_size(WORKGROUP_SIZE)
fn dequant_4bit_kernel(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    dequant_affine_element_2d(gid, num_wg, WORKGROUP_SIZE);
}

// embed_lookup_4bit_kernel:
// Dequantizes a single token's embedding row.
// token_id is passed as params.total_elements (or row).
// in_features is embedding hidden dimension (e.g. 1536).
@compute @workgroup_size(WORKGROUP_SIZE)
fn embed_lookup_4bit_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col = gid.x;
    let in_feat = params.in_features;
    if (col >= in_feat) {
        return;
    }

    let token_id = params.total_elements; // token row index
    out_f32[col] = dequant_affine_at(token_id, col);
}
