/*! ---
name: prerouter_features
description: "On-device assembly of the per-head prerouter feature vectors [h | one-hot(current top-k of the owner layer) | one-hot(previous-token top-k of the owner layer)] (L100.B.1)"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 256 }
  - { Scalar: f16, WORKGROUP_SIZE: 256 }
--- */

struct PrerouterFeaturesParams {
    hidden_dim: u32,
    num_experts: u32,
    top_k: u32,
    num_layers: u32,
}

var<push_constant> params: PrerouterFeaturesParams;

// Final hidden state of the token, `[hidden_dim]`.
@group(0) @binding(0) var<storage, read> in_hidden: array<Scalar>;
// Routed expert ids, `[HISTORY_SLOTS][num_layers][top_k]`; slot 0 = current token,
// slot 1 = previous token. Entries >= num_experts (e.g. the empty marker) select nothing.
@group(0) @binding(1) var<storage, read> in_expert_history: array<u32>;
// Owner layer of every head, `[num_heads]`.
@group(0) @binding(2) var<storage, read> in_owner_layers: array<u32>;
// Assembled features, `[num_heads][hidden_dim + HISTORY_SLOTS * num_experts]`.
@group(0) @binding(3) var<storage, read_write> out_feats: array<Scalar>;

const HISTORY_SLOTS: u32 = 2u;
// Canonical edge0-8b prerouter one-hot feature slice offsets (`1536..1664` for `topk_cur`, `1664..1792` for `topk_prev`, `L103.E.1`).
const TOPK_CUR_SLICE_OFFSET: u32 = 1536u;
const TOPK_PREV_SLICE_OFFSET: u32 = 1664u;
const TOTAL_PREROUTER_FEATURE_DIM: u32 = 1792u;

fn prerouter_one_hot_offset(slot: u32, expert: u32) -> u32 {
    if (slot == 0u) {
        return TOPK_CUR_SLICE_OFFSET + expert;
    }
    return TOPK_PREV_SLICE_OFFSET + expert;
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn prerouter_features_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>
) {
    let head = wid.y;
    let feat_idx = wid.x * WORKGROUP_SIZE + lid.x;
    let feat_dim = params.hidden_dim + HISTORY_SLOTS * params.num_experts;
    if (feat_idx >= feat_dim) {
        return;
    }
    let out_idx = head * feat_dim + feat_idx;
    if (feat_idx < params.hidden_dim) {
        out_feats[out_idx] = in_hidden[feat_idx];
        return;
    }
    let one_hot_idx = feat_idx - params.hidden_dim;
    let slot = one_hot_idx / params.num_experts;
    let expert = one_hot_idx - slot * params.num_experts;
    let owner = in_owner_layers[head];
    let base = (slot * params.num_layers + owner) * params.top_k;
    var hit = Scalar(0.0);
    for (var k = 0u; k < params.top_k; k = k + 1u) {
        if (in_expert_history[base + k] == expert) {
            hit = Scalar(1.0);
        }
    }
    out_feats[out_idx] = hit;
}
