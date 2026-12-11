/*! ---
name: kda_compressed_state
description: "Compressed KDA recurrent state kernel (L103.G.1) supporting Bf16WithF32Accum and Fp8E4m3Anchor"
params:
  - WORKGROUP_SIZE = u32
test-matrix:
  - { WORKGROUP_SIZE: 128 }
--- */

//!include "./include/common.tmpl.wgsl" with Scalar = f32

struct KdaCompressedParams {
    num_heads: u32,
    head_dim: u32,
    precision_mode: u32,
    scale_bits: u32,
}

@group(0) @binding(0) var<storage, read_write> state_bf16_packed: array<u32>;
@group(0) @binding(1) var<storage, read> q_in: array<f32>;
@group(0) @binding(2) var<storage, read> k_in: array<f32>;
@group(0) @binding(3) var<storage, read> v_in: array<f32>;
@group(0) @binding(4) var<storage, read> decay_alpha: array<f32>;
@group(0) @binding(5) var<storage, read> beta_in: array<f32>;
@group(0) @binding(6) var<storage, read_write> out_attn: array<f32>;
var<push_constant> params: KdaCompressedParams;

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn kda_bf16_f32_accum_main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let head = wg_id.x;
    let row = lid.x;
    if (head >= params.num_heads || row >= params.head_dim) {
        return;
    }

    let d = params.head_dim;
    let head_offset = head * d;
    let words_per_row = d / 2u;
    let row_word_base = (head * d + row) * words_per_row;
    let beta = beta_in[head];
    let q_scale = bitcast<f32>(params.scale_bits);

    // 1. Unpack bf16 -> f32 registers, apply decay alpha_j, and compute Sk_row = sum_j (alpha_j * S[row, j]) * k[j].
    var sk_row: f32 = 0.0;
    for (var w: u32 = 0u; w < words_per_row; w = w + 1u) {
        let pair = bf16_pair_to_vec2(state_bf16_packed[row_word_base + w]);
        let j0 = w * 2u;
        let j1 = j0 + 1u;
        let s0 = pair.x * exp(decay_alpha[head_offset + j0]);
        let s1 = pair.y * exp(decay_alpha[head_offset + j1]);
        sk_row = sk_row + s0 * k_in[head_offset + j0] + s1 * k_in[head_offset + j1];
    }

    // 2. Delta-rule update in f32: S_new[row, j] = s_decayed + beta * (v[row] - sk_row) * k[j],
    // pack back to bf16, and accumulate readout o[row] = sum_j S_new[row, j] * (q[j] * q_scale).
    let delta_v = beta * (v_in[head_offset + row] - sk_row);
    var out_val: f32 = 0.0;
    for (var w: u32 = 0u; w < words_per_row; w = w + 1u) {
        let pair = bf16_pair_to_vec2(state_bf16_packed[row_word_base + w]);
        let j0 = w * 2u;
        let j1 = j0 + 1u;
        let s0_new = pair.x * exp(decay_alpha[head_offset + j0]) + delta_v * k_in[head_offset + j0];
        let s1_new = pair.y * exp(decay_alpha[head_offset + j1]) + delta_v * k_in[head_offset + j1];
        state_bf16_packed[row_word_base + w] = vec2_to_bf16_pair(vec2<f32>(s0_new, s1_new));
        out_val = out_val
            + s0_new * q_in[head_offset + j0]
            + s1_new * q_in[head_offset + j1];
    }
    out_attn[head_offset + row] = out_val * q_scale;
}
