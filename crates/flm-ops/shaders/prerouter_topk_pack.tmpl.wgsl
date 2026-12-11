/*! ---
name: prerouter_topk_pack
description: "On-GPU Prerouter input feature assembly shader (L103.E.1) packing h_L, topk_cur, and topk_prev"
params:
  - WORKGROUP_SIZE = u32
test-matrix:
  - { WORKGROUP_SIZE: 256 }
--- */

struct PrerouterTopkPackParams {
    hidden_size: u32,
    num_experts: u32,
    top_k: u32,
    owner_layer: u32,
}

@group(0) @binding(0) var<storage, read> h_layer: array<f32>;
@group(0) @binding(1) var<storage, read> topk_cur: array<u32>;
@group(0) @binding(2) var<storage, read> topk_prev: array<u32>;
@group(0) @binding(3) var<storage, read_write> prerouter_input: array<f32>;
var<push_constant> params: PrerouterTopkPackParams;

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn prerouter_topk_pack_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let feat_dim = params.hidden_size + 2u * params.num_experts;
    if (idx < params.hidden_size) {
        prerouter_input[idx] = h_layer[idx];
    } else if (idx < feat_dim) {
        prerouter_input[idx] = 0.0;
    }
    workgroupBarrier();

    if (idx == 0u) {
        let cur_offset = params.hidden_size;
        let prev_offset = params.hidden_size + params.num_experts;
        let base_idx = params.owner_layer * params.top_k;
        for (var i: u32 = 0u; i < params.top_k; i = i + 1u) {
            let cur_expert = topk_cur[base_idx + i];
            if (cur_expert < params.num_experts) {
                prerouter_input[cur_offset + cur_expert] = 1.0;
            }
            let prev_expert = topk_prev[base_idx + i];
            if (prev_expert < params.num_experts) {
                prerouter_input[prev_offset + prev_expert] = 1.0;
            }
        }
    }
}
