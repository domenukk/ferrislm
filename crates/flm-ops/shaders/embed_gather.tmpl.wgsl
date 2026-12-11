/*! ---
name: embed_gather
description: "Batched token embedding gather and 4-bit affine dequantization for ferrisLM prefill"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - NIBBLES_PER_WORD = u32
  - QUANT_GROUP_SIZE = u32
  - PACKED_SB = bool := false
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 256, NIBBLES_PER_WORD: 8, QUANT_GROUP_SIZE: 64 }
  - { Scalar: f16, WORKGROUP_SIZE: 256, NIBBLES_PER_WORD: 8, QUANT_GROUP_SIZE: 64 }
  - { Scalar: f32, WORKGROUP_SIZE: 256, NIBBLES_PER_WORD: 8, QUANT_GROUP_SIZE: 64, PACKED_SB: true }
  - { Scalar: f16, WORKGROUP_SIZE: 256, NIBBLES_PER_WORD: 8, QUANT_GROUP_SIZE: 64, PACKED_SB: true }
--- */

struct EmbedGatherParams {
    num_tokens: u32,
    hidden_dim: u32,
    has_positions: u32,
    vocab_size: u32,
}

var<push_constant> params: EmbedGatherParams;

@group(0) @binding(0) var<storage, read> tokens: array<u32>;
@group(0) @binding(1) var<storage, read> positions: array<u32>;
@group(0) @binding(2) var<storage, read> w_q: array<u32>;
//!if PACKED_SB
@group(0) @binding(3) var<storage, read> packed_sb: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_h: array<Scalar>;
//!else
@group(0) @binding(3) var<storage, read> scales: array<Scalar>;
@group(0) @binding(4) var<storage, read> biases: array<Scalar>;
@group(0) @binding(5) var<storage, read_write> out_h: array<Scalar>;
//!endif

@compute @workgroup_size(WORKGROUP_SIZE)
fn embed_gather_4bit_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>
) {
    let token_idx = wid.y;
    let col = wid.x * WORKGROUP_SIZE + lid.x;

    if (token_idx >= params.num_tokens || col >= params.hidden_dim) {
        return;
    }

    var out_row = token_idx;
    if (params.has_positions != 0u) {
        out_row = positions[token_idx];
    }

    let token_id = tokens[token_idx];
    if (params.vocab_size > 0u && token_id >= params.vocab_size) {
        out_h[out_row * params.hidden_dim + col] = Scalar(0.0);
        return;
    }

    let group_idx = col / QUANT_GROUP_SIZE;
    let num_groups_per_row = params.hidden_dim / QUANT_GROUP_SIZE;
    let grp_flat = token_id * num_groups_per_row + group_idx;
//!if PACKED_SB
    let sb = packed_sb[grp_flat];
    let scale = Scalar(bitcast<f32>(sb << 16u));
    let bias = Scalar(bitcast<f32>(sb & 0xFFFF0000u));
//!else
    let scale = scales[grp_flat];
    let bias = biases[grp_flat];
//!endif

    let u32_per_row = params.hidden_dim / NIBBLES_PER_WORD;
    let word_idx = col / NIBBLES_PER_WORD;
    let nibble_idx = col % NIBBLES_PER_WORD;
    let packed = w_q[token_id * u32_per_row + word_idx];

    let nibble = (packed >> (nibble_idx * 4u)) & 0xFu;
    out_h[out_row * params.hidden_dim + col] = scale * Scalar(nibble) + bias;
}
