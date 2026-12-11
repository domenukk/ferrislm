/*! ---
name: dsa_topk_select
description: "DeepSeek-V3.2 / V4 Dynamic Sparse Attention (DSA) Top-K position selector shader (L137.C.2) with deterministic tie-breaking and dense limit"
params:
  - WORKGROUP_SIZE = u32
  - SUBGROUP = bool
  - INDIRECT_POS = bool := false
test-matrix:
  - { WORKGROUP_SIZE: 64, SUBGROUP: false }
  - { WORKGROUP_SIZE: 64, SUBGROUP: true }
  - { WORKGROUP_SIZE: 64, SUBGROUP: false, INDIRECT_POS: true }
  - { WORKGROUP_SIZE: 64, SUBGROUP: true, INDIRECT_POS: true }
--- */

struct DsaTopkSelectParams {
    seq_len: u32,
    index_topk: u32,
    block_granularity: u32,
    _pad0: u32,
}

@group(0) @binding(0) var<storage, read> in_scores: array<f32>;
@group(0) @binding(1) var<storage, read_write> out_positions: array<u32>;
//!if INDIRECT_POS
@group(0) @binding(2) var<storage, read> step_words: array<u32>;
//!endif
var<push_constant> params: DsaTopkSelectParams;

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn dsa_topk_select_main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
//!if INDIRECT_POS
    let total_t = min(step_words[1u], arrayLength(&in_scores));
    let k_limit = min(params.index_topk, arrayLength(&out_positions));
//!else
    let total_t = params.seq_len;
    let k_limit = params.index_topk;
//!endif

    if (k_limit >= total_t) {
        var idx = tid;
        loop {
            if (idx >= total_t) {
                break;
            }
            out_positions[idx] = idx;
            idx = idx + WORKGROUP_SIZE;
        }
        return;
    }

    var cand = tid;
    loop {
        if (cand >= total_t) {
            break;
        }
        let cand_score = in_scores[cand];
        var rank: u32 = 0u;
        for (var other: u32 = 0u; other < total_t; other = other + 1u) {
            let other_score = in_scores[other];
//!if SUBGROUP
            let better_flag = select(0u, 1u, other_score > cand_score || (other_score == cand_score && other < cand));
            rank = rank + better_flag;
//!else
            if (other_score > cand_score || (other_score == cand_score && other < cand)) {
                rank = rank + 1u;
            }
//!endif
        }
        if (rank < k_limit) {
            out_positions[rank] = cand;
        }
        cand = cand + WORKGROUP_SIZE;
    }

    workgroupBarrier();

    if (tid == 0u) {
        for (var i: u32 = 1u; i < k_limit; i = i + 1u) {
            let key_pos = out_positions[i];
            var cur: u32 = i;
            loop {
                if (cur == 0u) {
                    break;
                }
                let prev_pos = out_positions[cur - 1u];
                if (prev_pos <= key_pos) {
                    break;
                }
                out_positions[cur] = prev_pos;
                cur = cur - 1u;
            }
            out_positions[cur] = key_pos;
        }
    }
}
