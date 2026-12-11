/*! ---
name: moe_topk_radix_select
description: "GPU radix-select MoE top-k for large expert counts (E >= 256) with deterministic lowest-index tie breaking (L148.A.2)"
types:
  - ScoreDtype = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
test-matrix:
  - { WORKGROUP_SIZE: 64, ScoreDtype: f32 }
--- */

//!include "./include/radix_select_core.tmpl.wgsl"

const NEG_INF_F32: f32 = -3.402823466e+38;

struct MoeTopkRadixParams {
    num_experts: u32,
    top_k: u32,
    norm_topk: u32,
    router_denom_eps: f32,
}

var<push_constant> params: MoeTopkRadixParams;

@group(0) @binding(0) var<storage, read> in_scores: array<ScoreDtype>;
@group(0) @binding(1) var<storage, read_write> out_indices: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_weights: array<f32>;

var<workgroup> wg_selected_indices: array<u32, 32>;
var<workgroup> wg_selected_scores: array<f32, 32>;

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn moe_topk_radix_select_main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let total_e = params.num_experts;
    let k_limit = min(params.top_k, 32u);

    // Parallel rank computation across workgroup threads with exact lowest-index tie breaking
    var cand = tid;
    loop {
        if (cand >= total_e) {
            break;
        }
        let cand_score = f32(in_scores[cand]);
        var rank: u32 = 0u;
        for (var other: u32 = 0u; other < total_e; other = other + 1u) {
            let other_score = f32(in_scores[other]);
            if (candidate_better(other_score, other, cand_score, cand)) {
                rank = rank + 1u;
            }
        }
        if (rank < k_limit) {
            wg_selected_indices[rank] = cand;
            wg_selected_scores[rank] = cand_score;
        }
        cand = cand + WORKGROUP_SIZE;
    }

    workgroupBarrier();

    if (tid == 0u) {
        var sum_weights: f32 = 0.0;
        if (params.norm_topk != 0u) {
            var max_s: f32 = NEG_INF_F32;
            for (var i: u32 = 0u; i < k_limit; i = i + 1u) {
                if (wg_selected_scores[i] > max_s) {
                    max_s = wg_selected_scores[i];
                }
            }
            for (var i: u32 = 0u; i < k_limit; i = i + 1u) {
                let exp_val = exp(wg_selected_scores[i] - max_s);
                wg_selected_scores[i] = exp_val;
                sum_weights = sum_weights + exp_val;
            }
            let inv_denom = 1.0 / max(sum_weights, params.router_denom_eps);
            for (var i: u32 = 0u; i < k_limit; i = i + 1u) {
                out_indices[i] = wg_selected_indices[i];
                out_weights[i] = wg_selected_scores[i] * inv_denom;
            }
        } else {
            for (var i: u32 = 0u; i < k_limit; i = i + 1u) {
                out_indices[i] = wg_selected_indices[i];
                out_weights[i] = wg_selected_scores[i];
            }
        }
    }
}
