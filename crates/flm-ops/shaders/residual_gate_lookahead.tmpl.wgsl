/*! ---
name: residual_gate_lookahead
description: "Fused Layer-0 ResidualGateCascade lookahead shader (L103.D.1) emitting top-M_early prefetch candidates"
params:
  - WORKGROUP_SIZE = u32
test-matrix:
  - { WORKGROUP_SIZE: 64 }
--- */

//!include "./include/wg_reduce.tmpl.wgsl" with Scalar = f32, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = false

fn bf16_lo_to_f32(word: u32) -> f32 {
    return bitcast<f32>((word & 0xFFFFu) << 16u);
}

fn bf16_hi_to_f32(word: u32) -> f32 {
    return bitcast<f32>(word & 0xFFFF0000u);
}

struct CascadeLookaheadParams {
    hidden_dim: u32,
    num_experts: u32,
    num_layers: u32,
    m_early: u32,
    rms_eps_bits: u32,
}

@group(0) @binding(0) var<storage, read> h_0: array<f32>;
@group(0) @binding(1) var<storage, read> rms_norm_weights: array<f32>;
@group(0) @binding(2) var<storage, read> w_gate_bf16_packed: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_probs: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_top_m_early: array<u32>;
var<push_constant> params: CascadeLookaheadParams;

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn residual_gate_lookahead_main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let layer_offset = wg_id.x;
    if (layer_offset >= params.num_layers) {
        return;
    }

    let hidden_dim = params.hidden_dim;
    let num_experts = params.num_experts;
    let eps = bitcast<f32>(params.rms_eps_bits);
    let expert_idx = local_id.x;

    // Parallel workgroup reduction for RMSNorm(h_0) normalization scale.
    var partial_sq: f32 = 0.0;
    for (var d: u32 = expert_idx; d < hidden_dim; d = d + WORKGROUP_SIZE) {
        let v = h_0[d];
        partial_sq = partial_sq + v * v;
    }
    let sum_sq = wg_reduce_sum_f32(partial_sq, expert_idx);
    let inv_rms = 1.0 / sqrt(sum_sq / f32(hidden_dim) + eps);

    // Evaluate W_gate^(l) * RMSNorm(h_0) for each expert row assigned to this lane.
    let norm_base = layer_offset * hidden_dim;
    let words_per_row = hidden_dim / 2u;
    let gate_layer_base_words = layer_offset * num_experts * words_per_row;
    let prob_base = layer_offset * num_experts;

    for (var e: u32 = expert_idx; e < num_experts; e = e + WORKGROUP_SIZE) {
        var dot: f32 = 0.0;
        let row_word_base = gate_layer_base_words + e * words_per_row;
        for (var w_idx: u32 = 0u; w_idx < words_per_row; w_idx = w_idx + 1u) {
            let packed = w_gate_bf16_packed[row_word_base + w_idx];
            let d0 = w_idx * 2u;
            let d1 = d0 + 1u;
            let x0 = h_0[d0] * inv_rms * rms_norm_weights[norm_base + d0];
            let x1 = h_0[d1] * inv_rms * rms_norm_weights[norm_base + d1];
            dot = dot + bf16_lo_to_f32(packed) * x0 + bf16_hi_to_f32(packed) * x1;
        }
        out_probs[prob_base + e] = dot;
    }
    storageBarrier();
    workgroupBarrier();

    // Lane 0 performs numerically stable softmax and selects top-M_early (12) candidates.
    if (expert_idx == 0u) {
        var max_logit: f32 = out_probs[prob_base];
        for (var e: u32 = 1u; e < num_experts; e = e + 1u) {
            max_logit = max(max_logit, out_probs[prob_base + e]);
        }

        var exp_sum: f32 = 0.0;
        for (var e: u32 = 0u; e < num_experts; e = e + 1u) {
            let p = exp(out_probs[prob_base + e] - max_logit);
            out_probs[prob_base + e] = p;
            exp_sum = exp_sum + p;
        }

        let inv_sum = 1.0 / max(exp_sum, 1e-20);
        for (var e: u32 = 0u; e < num_experts; e = e + 1u) {
            out_probs[prob_base + e] = out_probs[prob_base + e] * inv_sum;
        }

        let top_base = layer_offset * params.m_early;
        for (var k: u32 = 0u; k < params.m_early; k = k + 1u) {
            var best_idx: u32 = 0u;
            var best_prob: f32 = -1.0;
            for (var e: u32 = 0u; e < num_experts; e = e + 1u) {
                var already_picked: u32 = 0u;
                for (var prev: u32 = 0u; prev < k; prev = prev + 1u) {
                    if (out_top_m_early[top_base + prev] == e) {
                        already_picked = 1u;
                    }
                }
                if (already_picked == 0u) {
                    let cand_p = out_probs[prob_base + e];
                    if (cand_p > best_prob) {
                        best_prob = cand_p;
                        best_idx = e;
                    }
                }
            }
            out_top_m_early[top_base + k] = best_idx;
        }
    }
}
