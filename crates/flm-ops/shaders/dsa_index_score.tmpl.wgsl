/*! ---
name: dsa_index_score
description: "DeepSeek-V3.2 / V4 Dynamic Sparse Attention (DSA) Lightning Indexer scoring shader (L137.C.2): S_{t,s} = sum_h w_{t,h} * ReLU(q_{t,h}^I . k_s^I)"
params:
  - WORKGROUP_SIZE = u32
  - INDIRECT_POS = bool := false
test-matrix:
  - { WORKGROUP_SIZE: 64 }
  - { WORKGROUP_SIZE: 64, INDIRECT_POS: true }
--- */

//!include "./include/fp8_e4m3.tmpl.wgsl"

struct DsaIndexScoreParams {
    seq_len: u32,
    index_n_heads: u32,
    index_head_dim: u32,
    use_fp8_cache: u32,
}

@group(0) @binding(0) var<storage, read> q_idx: array<f32>;
@group(0) @binding(1) var<storage, read> w_head: array<f32>;
@group(0) @binding(2) var<storage, read> k_idx_f32: array<f32>;
@group(0) @binding(3) var<storage, read> k_idx_fp8_words: array<u32>;
@group(0) @binding(4) var<storage, read> k_idx_scales: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_scores: array<f32>;
//!if INDIRECT_POS
@group(0) @binding(6) var<storage, read> step_words: array<u32>;
//!endif
var<push_constant> params: DsaIndexScoreParams;

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn dsa_index_score_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let s = gid.x;
//!if INDIRECT_POS
    let active_seq_len = min(step_words[1u], arrayLength(&out_scores));
//!else
    let active_seq_len = params.seq_len;
//!endif
    if (s >= active_seq_len) {
        return;
    }

    let n_heads = params.index_n_heads;
    let head_dim = params.index_head_dim;
    var total_score: f32 = 0.0;

    if (params.use_fp8_cache != 0u) {
        let words_per_tok = (head_dim + 3u) / 4u;
        let tok_word_base = s * words_per_tok;
        let tok_scale = k_idx_scales[s];
        for (var h: u32 = 0u; h < n_heads; h = h + 1u) {
            let q_base = h * head_dim;
            var dot_acc: f32 = 0.0;
            for (var d: u32 = 0u; d < head_dim; d = d + 1u) {
                let word = k_idx_fp8_words[tok_word_base + (d >> 2u)];
                let k_val = decode_fp8_word(word, d, tok_scale);
                dot_acc = dot_acc + q_idx[q_base + d] * k_val;
            }
            let relu_dot = max(dot_acc, 0.0);
            total_score = total_score + w_head[h] * relu_dot;
        }
    } else {
        let k_base = s * head_dim;
        for (var h: u32 = 0u; h < n_heads; h = h + 1u) {
            let q_base = h * head_dim;
            var dot_acc: f32 = 0.0;
            for (var d: u32 = 0u; d < head_dim; d = d + 1u) {
                dot_acc = dot_acc + q_idx[q_base + d] * k_idx_f32[k_base + d];
            }
            let relu_dot = max(dot_acc, 0.0);
            total_score = total_score + w_head[h] * relu_dot;
        }
    }

    out_scores[s] = total_score;
}
