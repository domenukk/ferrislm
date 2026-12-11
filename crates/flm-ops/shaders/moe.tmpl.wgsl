/*! ---
name: moe
description: "Mixture of Experts Router kernels for ferrisLM Supports: 1. Softmax top-k routing (Mixtral, Qwen3-MoE) 2. Fused single-dispatch Sigmoid Group router (DeepSeek-V3 / Bailing) 3. Sigmoid Group router with traps T5, T6, T7 and subgroup top-k reduction (L10.9)"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - EXPERTS_PER_GROUP = u32
  - NUM_EXPERTS = u32
  - NUM_GROUPS = u32
  - TOP_K = u32
  - FUSED_ROUTER = bool
  - SOFTMAX_ROUTER = bool
  - SUBGROUP = bool
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 128, EXPERTS_PER_GROUP: 16, NUM_EXPERTS: 128, NUM_GROUPS: 8, TOP_K: 8, FUSED_ROUTER: false, SOFTMAX_ROUTER: false, SUBGROUP: false }
  - { Scalar: f32, WORKGROUP_SIZE: 128, EXPERTS_PER_GROUP: 16, NUM_EXPERTS: 128, NUM_GROUPS: 8, TOP_K: 8, FUSED_ROUTER: false, SOFTMAX_ROUTER: false, SUBGROUP: true }
  - { Scalar: f16, WORKGROUP_SIZE: 128, EXPERTS_PER_GROUP: 16, NUM_EXPERTS: 128, NUM_GROUPS: 8, TOP_K: 8, FUSED_ROUTER: false, SOFTMAX_ROUTER: false, SUBGROUP: false }
  - { Scalar: f16, WORKGROUP_SIZE: 128, EXPERTS_PER_GROUP: 16, NUM_EXPERTS: 128, NUM_GROUPS: 8, TOP_K: 8, FUSED_ROUTER: false, SOFTMAX_ROUTER: false, SUBGROUP: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, EXPERTS_PER_GROUP: 16, NUM_EXPERTS: 128, NUM_GROUPS: 8, TOP_K: 8, FUSED_ROUTER: true, SOFTMAX_ROUTER: false, SUBGROUP: false }
  - { Scalar: f32, WORKGROUP_SIZE: 128, EXPERTS_PER_GROUP: 16, NUM_EXPERTS: 128, NUM_GROUPS: 8, TOP_K: 8, FUSED_ROUTER: true, SOFTMAX_ROUTER: false, SUBGROUP: true }
  - { Scalar: f16, WORKGROUP_SIZE: 128, EXPERTS_PER_GROUP: 16, NUM_EXPERTS: 128, NUM_GROUPS: 8, TOP_K: 8, FUSED_ROUTER: true, SOFTMAX_ROUTER: false, SUBGROUP: false }
  - { Scalar: f16, WORKGROUP_SIZE: 128, EXPERTS_PER_GROUP: 16, NUM_EXPERTS: 128, NUM_GROUPS: 8, TOP_K: 8, FUSED_ROUTER: true, SOFTMAX_ROUTER: false, SUBGROUP: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, EXPERTS_PER_GROUP: 16, NUM_EXPERTS: 128, NUM_GROUPS: 8, TOP_K: 8, FUSED_ROUTER: false, SOFTMAX_ROUTER: true, SUBGROUP: false }
  - { Scalar: f16, WORKGROUP_SIZE: 128, EXPERTS_PER_GROUP: 16, NUM_EXPERTS: 128, NUM_GROUPS: 8, TOP_K: 8, FUSED_ROUTER: false, SOFTMAX_ROUTER: true, SUBGROUP: false }
  - { Scalar: f32, WORKGROUP_SIZE: 64, EXPERTS_PER_GROUP: 16, NUM_EXPERTS: 128, NUM_GROUPS: 8, TOP_K: 0, FUSED_ROUTER: true, SOFTMAX_ROUTER: true, SUBGROUP: false }
  - { Scalar: f32, WORKGROUP_SIZE: 64, EXPERTS_PER_GROUP: 16, NUM_EXPERTS: 128, NUM_GROUPS: 8, TOP_K: 0, FUSED_ROUTER: true, SOFTMAX_ROUTER: true, SUBGROUP: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, EXPERTS_PER_GROUP: 16, NUM_EXPERTS: 128, NUM_GROUPS: 8, TOP_K: 0, FUSED_ROUTER: true, SOFTMAX_ROUTER: true, SUBGROUP: false }
  - { Scalar: f32, WORKGROUP_SIZE: 128, EXPERTS_PER_GROUP: 16, NUM_EXPERTS: 128, NUM_GROUPS: 8, TOP_K: 0, FUSED_ROUTER: true, SOFTMAX_ROUTER: true, SUBGROUP: true }
  - { Scalar: f16, WORKGROUP_SIZE: 128, EXPERTS_PER_GROUP: 16, NUM_EXPERTS: 128, NUM_GROUPS: 8, TOP_K: 0, FUSED_ROUTER: true, SOFTMAX_ROUTER: true, SUBGROUP: false }
  - { Scalar: f16, WORKGROUP_SIZE: 128, EXPERTS_PER_GROUP: 16, NUM_EXPERTS: 128, NUM_GROUPS: 8, TOP_K: 0, FUSED_ROUTER: true, SOFTMAX_ROUTER: true, SUBGROUP: true }
  - { Scalar: f32, WORKGROUP_SIZE: 256, EXPERTS_PER_GROUP: 16, NUM_EXPERTS: 128, NUM_GROUPS: 8, TOP_K: 0, FUSED_ROUTER: true, SOFTMAX_ROUTER: true, SUBGROUP: false }
  - { Scalar: f32, WORKGROUP_SIZE: 256, EXPERTS_PER_GROUP: 16, NUM_EXPERTS: 128, NUM_GROUPS: 8, TOP_K: 0, FUSED_ROUTER: true, SOFTMAX_ROUTER: true, SUBGROUP: true }
  - { Scalar: f32, WORKGROUP_SIZE: 64, EXPERTS_PER_GROUP: 16, NUM_EXPERTS: 128, NUM_GROUPS: 8, TOP_K: 8, FUSED_ROUTER: true, SOFTMAX_ROUTER: true, SUBGROUP: false }
  - { Scalar: f32, WORKGROUP_SIZE: 64, EXPERTS_PER_GROUP: 16, NUM_EXPERTS: 128, NUM_GROUPS: 8, TOP_K: 8, FUSED_ROUTER: true, SOFTMAX_ROUTER: true, SUBGROUP: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, EXPERTS_PER_GROUP: 16, NUM_EXPERTS: 128, NUM_GROUPS: 8, TOP_K: 8, FUSED_ROUTER: true, SOFTMAX_ROUTER: true, SUBGROUP: false }
  - { Scalar: f32, WORKGROUP_SIZE: 128, EXPERTS_PER_GROUP: 16, NUM_EXPERTS: 128, NUM_GROUPS: 8, TOP_K: 8, FUSED_ROUTER: true, SOFTMAX_ROUTER: true, SUBGROUP: true }
  - { Scalar: f16, WORKGROUP_SIZE: 128, EXPERTS_PER_GROUP: 16, NUM_EXPERTS: 128, NUM_GROUPS: 8, TOP_K: 8, FUSED_ROUTER: true, SOFTMAX_ROUTER: true, SUBGROUP: false }
  - { Scalar: f16, WORKGROUP_SIZE: 128, EXPERTS_PER_GROUP: 16, NUM_EXPERTS: 128, NUM_GROUPS: 8, TOP_K: 8, FUSED_ROUTER: true, SOFTMAX_ROUTER: true, SUBGROUP: true }
  - { Scalar: f32, WORKGROUP_SIZE: 256, EXPERTS_PER_GROUP: 16, NUM_EXPERTS: 128, NUM_GROUPS: 8, TOP_K: 8, FUSED_ROUTER: true, SOFTMAX_ROUTER: true, SUBGROUP: false }
  - { Scalar: f32, WORKGROUP_SIZE: 256, EXPERTS_PER_GROUP: 16, NUM_EXPERTS: 128, NUM_GROUPS: 8, TOP_K: 8, FUSED_ROUTER: true, SOFTMAX_ROUTER: true, SUBGROUP: true }
--- */

//!if SUBGROUP
fn ballot_first_lane(b: vec4<u32>) -> u32 {
    if (b.x != 0u) {
        return firstTrailingBit(b.x);
    } else if (b.y != 0u) {
        return firstTrailingBit(b.y) + 32u;
    } else if (b.z != 0u) {
        return firstTrailingBit(b.z) + 64u;
    } else if (b.w != 0u) {
        return firstTrailingBit(b.w) + 96u;
    }
    return 0xFFFFFFFFu;
}
//!endif

//!include "./include/common.tmpl.wgsl" with Scalar = Scalar

//!match Scalar
//!case f16
const NEG_INF: f16 = -65504.0h;
//!case f32
const NEG_INF: f32 = -1e30;
//!endmatch

//!if SOFTMAX_ROUTER && !FUSED_ROUTER
struct SoftmaxTopkParams {
    num_experts: u32,
    top_k: u32,
    norm_topk: u32,
    router_denom_eps: f32,
}

var<push_constant> params: SoftmaxTopkParams;

@group(0) @binding(0) var<storage, read> in_logits: array<Scalar>;
@group(0) @binding(1) var<storage, read_write> out_indices: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_weights: array<Scalar>;

var<workgroup> sh_scores: array<Scalar, 512>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn router_softmax_topk_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let tid = lid.x;
    let n = min(params.num_experts, 512u);
    let top_k = min(params.top_k, n);

    if (tid == 0u) {
        var m = NEG_INF;
        for (var i = 0u; i < n; i = i + 1u) {
            if (in_logits[i] > m) {
                m = in_logits[i];
            }
        }

        var s = 0.0f;
        for (var i = 0u; i < n; i = i + 1u) {
            let exp_v = exp(in_logits[i] - m);
            sh_scores[i] = exp_v;
            s += f32(exp_v);
        }

        let inv_sum = Scalar(1.0 / max(f32(s), params.router_denom_eps));
        for (var i = 0u; i < n; i = i + 1u) {
            sh_scores[i] = sh_scores[i] * inv_sum;
        }

        var topk_sum = 0.0f;
        for (var k = 0u; k < top_k; k = k + 1u) {
            var best_val = NEG_INF;
            var best_idx = 0u;
            for (var i = 0u; i < n; i = i + 1u) {
                if (sh_scores[i] > best_val) {
                    best_val = sh_scores[i];
                    best_idx = i;
                }
            }
            out_indices[k] = best_idx;
            out_weights[k] = best_val;
            topk_sum += f32(best_val);
            sh_scores[best_idx] = NEG_INF;
        }

        if (params.norm_topk != 0u) {
            let inv_topk = Scalar(1.0 / max(f32(topk_sum), params.router_denom_eps));
            for (var k = 0u; k < top_k; k = k + 1u) {
                out_weights[k] = out_weights[k] * inv_topk;
            }
        }
    }
    workgroupBarrier();
}
//!else
//!if SOFTMAX_ROUTER && FUSED_ROUTER && TOP_K == 0
struct FusedRouterParams {
    hidden_dim: u32,
    routed_scaling: f32,
    topk_group: u32,
    router_denom_eps: f32,
    slot_base: u32,
    num_experts: u32,
    is_softmax: u32,
    top_k: u32,
}

var<push_constant> params: FusedRouterParams;

@group(0) @binding(0) var<storage, read> in_x: array<Scalar>;
@group(0) @binding(1) var<storage, read> gate_weight: array<Scalar>;
@group(0) @binding(2) var<storage, read_write> out_logits: array<Scalar>;

var<workgroup> wg_gemv_reduce: array<f32, WORKGROUP_SIZE>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn router_gemv_logits_kernel(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32,
    @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    let e = wid.x;
    let tid = lid.x;
    let h_dim = params.hidden_dim;
    let n_exp = select(NUM_EXPERTS, params.num_experts, params.num_experts > 0u);

    var acc = 0.0f;
    if (e < n_exp) {
        let row_offset = e * h_dim;
        let h_vec4 = h_dim / 4u;
        for (var idx4 = tid; idx4 < h_vec4; idx4 = idx4 + WORKGROUP_SIZE) {
            let col = idx4 * 4u;
            let w_base = row_offset + col;
            let x0 = f32(in_x[col]);
            let x1 = f32(in_x[col + 1u]);
            let x2 = f32(in_x[col + 2u]);
            let x3 = f32(in_x[col + 3u]);
            let w0 = f32(gate_weight[w_base]);
            let w1 = f32(gate_weight[w_base + 1u]);
            let w2 = f32(gate_weight[w_base + 2u]);
            let w3 = f32(gate_weight[w_base + 3u]);
            acc += (w0 * x0 + w1 * x1) + (w2 * x2 + w3 * x3);
        }
        let tail_start = h_vec4 * 4u + tid;
        for (var col = tail_start; col < h_dim; col = col + WORKGROUP_SIZE) {
            acc += f32(gate_weight[row_offset + col]) * f32(in_x[col]);
        }
    }

//!if SUBGROUP
    let sg_sum = subgroupAdd(acc);
    let sg_id = tid / sg_size;
    let num_subgroups = (WORKGROUP_SIZE + sg_size - 1u) / sg_size;
    if (lane_id == 0u) {
        wg_gemv_reduce[sg_id] = sg_sum;
    }
    workgroupBarrier();
    if (tid == 0u && e < n_exp) {
        var total = 0.0f;
        for (var s = 0u; s < num_subgroups; s = s + 1u) {
            total += wg_gemv_reduce[s];
        }
        out_logits[e] = Scalar(total);
    }
//!else
    wg_gemv_reduce[tid] = acc;
    workgroupBarrier();
    for (var half_wg = WORKGROUP_SIZE >> 1u; half_wg > 0u; half_wg = half_wg >> 1u) {
        if (tid < half_wg) {
            wg_gemv_reduce[tid] += wg_gemv_reduce[tid + half_wg];
        }
        workgroupBarrier();
    }
    if (tid == 0u && e < n_exp) {
        out_logits[e] = Scalar(wg_gemv_reduce[0u]);
    }
//!endif
}
//!else

//!if FUSED_ROUTER
struct FusedRouterParams {
    hidden_dim: u32,
    routed_scaling: f32,
    topk_group: u32,
    router_denom_eps: f32,
    slot_base: u32,
    num_experts: u32,
    is_softmax: u32,
    top_k: u32,
}

var<push_constant> params: FusedRouterParams;

//!if SOFTMAX_ROUTER
@group(0) @binding(0) var<storage, read> in_logits: array<Scalar>;
@group(0) @binding(1) var<storage, read> expert_bias: array<Scalar>;
@group(0) @binding(2) var<storage, read_write> out_indices: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_weights: array<Scalar>;
//!else
@group(0) @binding(0) var<storage, read> in_x: array<Scalar>;
@group(0) @binding(1) var<storage, read> gate_weight: array<Scalar>;
@group(0) @binding(2) var<storage, read> expert_bias: array<Scalar>;
@group(0) @binding(3) var<storage, read_write> out_indices: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_weights: array<Scalar>;
//!endif

var<workgroup> raw_scores: array<Scalar, 512>;
var<workgroup> select_scores: array<Scalar, 512>;
//!else
struct RouterParams {
    routed_scaling: f32,
    topk_group: u32,
    router_denom_eps: f32,
    pad: u32,
}

var<push_constant> params: RouterParams;

@group(0) @binding(0) var<storage, read> in_logits: array<Scalar>;
@group(0) @binding(1) var<storage, read> expert_bias: array<Scalar>;
@group(0) @binding(2) var<storage, read_write> out_indices: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_weights: array<Scalar>;

var<workgroup> raw_scores: array<Scalar, NUM_EXPERTS>;
var<workgroup> select_scores: array<Scalar, NUM_EXPERTS>;
//!endif

var<workgroup> group_scores: array<Scalar, NUM_GROUPS>;
var<workgroup> group_kept: array<u32, NUM_GROUPS>;
//!if SUBGROUP
var<workgroup> wg_sg_top_score: array<Scalar, WORKGROUP_SIZE>;
var<workgroup> wg_sg_top_lane: array<u32, WORKGROUP_SIZE>;
//!endif

fn evaluate_sigmoid_group_routing(
    tid: u32,
    n_exp: u32,
    k_count: u32,
    topk_group: u32,
    routed_scaling: f32,
    router_denom_eps: f32,
    slot_base: u32,
    is_softmax: bool,
//!if SUBGROUP
    lane_id: u32,
    sg_size: u32,
//!endif
) {
    let experts_per_group = select(EXPERTS_PER_GROUP, max(1u, n_exp / NUM_GROUPS), NUM_GROUPS > 0u);
    let active_groups = min(NUM_GROUPS, (n_exp + experts_per_group - 1u) / experts_per_group);

//!if SUBGROUP
    let sg_id = tid / sg_size;
    let num_subgroups = (WORKGROUP_SIZE + sg_size - 1u) / sg_size;
    if (!is_softmax) {
        if (sg_size >= experts_per_group && (sg_size % experts_per_group == 0u) && n_exp <= WORKGROUP_SIZE) {
            let chunks_in_sg = sg_size / experts_per_group;
            let my_chunk = lane_id / experts_per_group;
            var my_select_score = NEG_INF;
            if (tid < n_exp) {
                my_select_score = select_scores[tid];
            }

            for (var chunk = 0u; chunk < chunks_in_sg; chunk = chunk + 1u) {
                let in_chunk = (my_chunk == chunk) && (tid < n_exp);
                let s1 = select(NEG_INF, my_select_score, in_chunk);
                let max1 = subgroupMax(s1);
                let is_top1 = (s1 == max1) && in_chunk && (max1 > NEG_INF);
                let top1_lane = ballot_first_lane(subgroupBallot(is_top1));

                let s2 = select(s1, NEG_INF, lane_id == top1_lane);
                let max2 = subgroupMax(s2);

                if (lane_id == chunk * experts_per_group && tid < n_exp) {
                    let group_id = tid / experts_per_group;
                    if (group_id < NUM_GROUPS) {
                        let g_sum = select(max1, max1 + max2, max2 > NEG_INF);
                        group_scores[group_id] = select(g_sum, NEG_INF, group_id >= active_groups);
                    }
                }
            }
        } else if (tid < NUM_GROUPS) {
            let group_id = tid;
            let base = group_id * experts_per_group;
            var top1 = NEG_INF;
            var top2 = NEG_INF;
            for (var i = 0u; i < experts_per_group; i = i + 1u) {
                let idx = base + i;
                var v = NEG_INF;
                if (idx < n_exp) {
                    v = select_scores[idx];
                }
                if (v > top1) {
                    top2 = top1;
                    top1 = v;
                } else if (v > top2) {
                    top2 = v;
                }
            }
            group_scores[group_id] = select(top1, top1 + top2, top2 > NEG_INF);
        }
    }
    workgroupBarrier();
//!else
    if (!is_softmax && tid < NUM_GROUPS) {
        let group_id = tid;
        let base = group_id * experts_per_group;
        var top1 = NEG_INF;
        var top2 = NEG_INF;
        for (var i = 0u; i < experts_per_group; i = i + 1u) {
            let idx = base + i;
            var v = NEG_INF;
            if (idx < n_exp) {
                v = select_scores[idx];
            }
            if (v > top1) {
                top2 = top1;
                top1 = v;
            } else if (v > top2) {
                top2 = v;
            }
        }
        group_scores[group_id] = select(top1, top1 + top2, top2 > NEG_INF);
    }
    workgroupBarrier();
//!endif

    if (!is_softmax && topk_group > 0u && topk_group < active_groups && tid == 0u) {
        for (var g = 0u; g < NUM_GROUPS; g = g + 1u) {
            group_kept[g] = 0u;
        }
        for (var pick = 0u; pick < topk_group; pick = pick + 1u) {
            var best_val = NEG_INF;
            var best_g = 0u;
            for (var g = 0u; g < active_groups; g = g + 1u) {
                if (group_kept[g] == 0u && group_scores[g] > best_val) {
                    best_val = group_scores[g];
                    best_g = g;
                }
            }
            group_kept[best_g] = 1u;
        }
    }
    workgroupBarrier();

    if (!is_softmax && topk_group > 0u && topk_group < active_groups) {
        for (var idx = tid; idx < n_exp; idx = idx + WORKGROUP_SIZE) {
            let my_group = idx / experts_per_group;
            if (my_group < NUM_GROUPS && group_kept[my_group] == 0u) {
                select_scores[idx] = NEG_INF;
            }
        }
    }
    workgroupBarrier();

//!if SUBGROUP
    let experts_per_thread = max(1u, (n_exp + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE);

    for (var k = 0u; k < k_count; k = k + 1u) {
        var reg_active_score = NEG_INF;
        var reg_active_expert = 0xFFFFFFFFu;
        for (var c = 0u; c < experts_per_thread; c = c + 1u) {
            let idx = tid * experts_per_thread + c;
            if (idx < n_exp) {
                let s = select_scores[idx];
                if (s > reg_active_score) {
                    reg_active_score = s;
                    reg_active_expert = idx;
                }
            }
        }

        let sg_max = subgroupMax(reg_active_score);
        let is_sg_top = (reg_active_score == sg_max) && (reg_active_score > NEG_INF) && (reg_active_expert < n_exp);
        let elected_lane = ballot_first_lane(subgroupBallot(is_sg_top));

        if (lane_id == elected_lane) {
            wg_sg_top_score[sg_id] = reg_active_score;
            wg_sg_top_lane[sg_id] = reg_active_expert;
        } else if (elected_lane == 0xFFFFFFFFu && lane_id == 0u) {
            wg_sg_top_score[sg_id] = NEG_INF;
            wg_sg_top_lane[sg_id] = 0xFFFFFFFFu;
        }
        workgroupBarrier();

        if (!is_softmax && tid == 0u) {
            var global_best_score = NEG_INF;
            var global_best_expert = 0xFFFFFFFFu;
            for (var s = 0u; s < num_subgroups; s = s + 1u) {
                let s_score = wg_sg_top_score[s];
                let s_expert = wg_sg_top_lane[s];
                if (s_expert != 0xFFFFFFFFu && (s_score > global_best_score || (s_score == global_best_score && s_expert < global_best_expert))) {
                    global_best_score = s_score;
                    global_best_expert = s_expert;
                }
            }
            if (global_best_expert == 0xFFFFFFFFu || global_best_score == NEG_INF) {
                for (var e = 0u; e < n_exp; e = e + 1u) {
                    var already_chosen = false;
                    for (var prev = 0u; prev < k; prev = prev + 1u) {
                        if (out_indices[prev] == e + slot_base) {
                            already_chosen = true;
                            break;
                        }
                    }
                    if (!already_chosen) {
                        global_best_expert = e;
                        break;
                    }
                }
                if (global_best_expert == 0xFFFFFFFFu) {
                    global_best_expert = 0u;
                }
                out_indices[k] = global_best_expert + slot_base;
                out_weights[k] = Scalar(0.0);
            } else {
                out_indices[k] = global_best_expert + slot_base;
                out_weights[k] = raw_scores[global_best_expert];
                select_scores[global_best_expert] = NEG_INF;
            }
        }
        workgroupBarrier();
    }

    if (!is_softmax && tid == 0u) {
        var weight_sum = 0.0f;
        for (var k = 0u; k < k_count; k = k + 1u) {
            weight_sum += f32(out_weights[k]);
        }

        let inv_sum = Scalar(routed_scaling / max(f32(weight_sum), router_denom_eps));
        for (var k = 0u; k < k_count; k = k + 1u) {
            out_weights[k] = out_weights[k] * inv_sum;
        }
    }
//!else
    if (!is_softmax && tid == 0u) {
        for (var k = 0u; k < k_count; k = k + 1u) {
            var best_score = NEG_INF;
            var best_expert = 0xFFFFFFFFu;
            for (var e = 0u; e < n_exp; e = e + 1u) {
                if (select_scores[e] > best_score) {
                    best_score = select_scores[e];
                    best_expert = e;
                }
            }
            if (best_expert == 0xFFFFFFFFu || best_score == NEG_INF) {
                for (var e = 0u; e < n_exp; e = e + 1u) {
                    var already_chosen = false;
                    for (var prev = 0u; prev < k; prev = prev + 1u) {
                        if (out_indices[prev] == e + slot_base) {
                            already_chosen = true;
                            break;
                        }
                    }
                    if (!already_chosen) {
                        best_expert = e;
                        break;
                    }
                }
                if (best_expert == 0xFFFFFFFFu) {
                    best_expert = 0u;
                }
                out_indices[k] = best_expert + slot_base;
                out_weights[k] = Scalar(0.0);
            } else {
                out_indices[k] = best_expert + slot_base;
                out_weights[k] = raw_scores[best_expert];
                select_scores[best_expert] = NEG_INF;
            }
        }

        var weight_sum = 0.0f;
        for (var k = 0u; k < k_count; k = k + 1u) {
            weight_sum += f32(out_weights[k]);
        }

        let inv_sum = Scalar(routed_scaling / max(f32(weight_sum), router_denom_eps));
        for (var k = 0u; k < k_count; k = k + 1u) {
            out_weights[k] = out_weights[k] * inv_sum;
        }
    }
//!endif
}

//!if FUSED_ROUTER
const ROUTER_FLAG_SOFTMAX: u32 = 1u;
const ROUTER_FLAG_LOGIT_BIAS: u32 = 2u;

fn store_fused_router_logit(e: u32, raw_sum: f32, is_softmax: bool, has_logit_bias: bool) {
    var shifted = raw_sum;
    if (has_logit_bias) {
        shifted = shifted + f32(expert_bias[e]);
    }
    if (is_softmax) {
        raw_scores[e] = Scalar(shifted);
    } else {
        let s = Scalar(1.0 / (1.0 + exp(-shifted)));
        raw_scores[e] = s;
        var sel = s;
        if (!has_logit_bias) {
            sel = sel + expert_bias[e];
        }
        select_scores[e] = sel;
    }
}

fn finalize_fused_router_selection(
    tid: u32,
    n_exp: u32,
    k_count: u32,
//!if SUBGROUP
    lane_id: u32,
    sg_size: u32,
//!endif
) {
    let routed_scaling = params.routed_scaling;
    let topk_group = params.topk_group;
    let router_denom_eps = params.router_denom_eps;
    let slot_base = params.slot_base;
    let is_softmax = (params.is_softmax & ROUTER_FLAG_SOFTMAX) != 0u;

    let clamp_limit = min(NUM_EXPERTS, 512u);
    for (var e = n_exp + tid; e < clamp_limit; e = e + WORKGROUP_SIZE) {
        raw_scores[e] = Scalar(0.0);
        select_scores[e] = NEG_INF;
    }
    workgroupBarrier();

    if (is_softmax && tid == 0u) {
        let is_logit_bias = (params.is_softmax & ROUTER_FLAG_LOGIT_BIAS) != 0u;
        if (is_logit_bias) {
            for (var i = 0u; i < n_exp; i = i + 1u) {
                select_scores[i] = raw_scores[i];
            }
            var topk_max = -1e30f;
            for (var k = 0u; k < k_count; k = k + 1u) {
                var best_val = NEG_INF;
                var best_idx = 0u;
                for (var i = 0u; i < n_exp; i = i + 1u) {
                    if (select_scores[i] > best_val) {
                        best_val = select_scores[i];
                        best_idx = i;
                    }
                }
                out_indices[k] = slot_base + best_idx;
                out_weights[k] = best_val;
                topk_max = max(topk_max, f32(best_val));
                select_scores[best_idx] = NEG_INF;
            }
            var topk_sum = 0.0f;
            for (var k = 0u; k < k_count; k = k + 1u) {
                let ev = exp(f32(out_weights[k]) - topk_max);
                out_weights[k] = Scalar(ev);
                topk_sum += ev;
            }
            let inv_topk = Scalar(routed_scaling / max(topk_sum, router_denom_eps));
            for (var k = 0u; k < k_count; k = k + 1u) {
                out_weights[k] = out_weights[k] * inv_topk;
            }
        } else {
            var m = -1e30f;
            for (var i = 0u; i < n_exp; i = i + 1u) {
                let val = f32(raw_scores[i]);
                if (val > m) {
                    m = val;
                }
            }
            var s = 0.0f;
            for (var i = 0u; i < n_exp; i = i + 1u) {
                let exp_v = exp(f32(raw_scores[i]) - m);
                select_scores[i] = Scalar(exp_v);
                s += exp_v;
            }
            let inv_sum = 1.0f / max(s, router_denom_eps);
            for (var i = 0u; i < n_exp; i = i + 1u) {
                select_scores[i] = Scalar(f32(select_scores[i]) * inv_sum);
            }
            var topk_sum = 0.0f;
            for (var k = 0u; k < k_count; k = k + 1u) {
                var best_val = NEG_INF;
                var best_idx = 0u;
                for (var i = 0u; i < n_exp; i = i + 1u) {
                    if (select_scores[i] > best_val) {
                        best_val = select_scores[i];
                        best_idx = i;
                    }
                }
                out_indices[k] = slot_base + best_idx;
                out_weights[k] = best_val;
                topk_sum += f32(best_val);
                select_scores[best_idx] = NEG_INF;
            }
            let inv_topk = Scalar(routed_scaling / max(topk_sum, router_denom_eps));
            for (var k = 0u; k < k_count; k = k + 1u) {
                out_weights[k] = out_weights[k] * inv_topk;
            }
        }
    }

    evaluate_sigmoid_group_routing(
        tid,
        n_exp,
        k_count,
        topk_group,
        routed_scaling,
        router_denom_eps,
        slot_base,
        is_softmax,
//!if SUBGROUP
        lane_id,
        sg_size,
//!endif
    );
}
//!endif

//!if SOFTMAX_ROUTER && FUSED_ROUTER
@compute @workgroup_size(WORKGROUP_SIZE)
fn router_topk_group_select_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32,
    @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    let tid = lid.x;
    let is_softmax = (params.is_softmax & ROUTER_FLAG_SOFTMAX) != 0u;
    let has_logit_bias = (params.is_softmax & ROUTER_FLAG_LOGIT_BIAS) != 0u;
    let n_exp = min(select(NUM_EXPERTS, params.num_experts, params.num_experts > 0u), 512u);
    let k_count = min(select(TOP_K, params.top_k, params.top_k > 0u), n_exp);

    for (var e = tid; e < n_exp; e = e + WORKGROUP_SIZE) {
        store_fused_router_logit(e, f32(in_logits[e]), is_softmax, has_logit_bias);
    }

    finalize_fused_router_selection(
        tid,
        n_exp,
        k_count,
//!if SUBGROUP
        lane_id,
        sg_size,
//!endif
    );
}
//!else
@compute @workgroup_size(WORKGROUP_SIZE)
fn router_sigmoid_group_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32,
    @builtin(subgroup_size) sg_size: u32
//!endif
) {
    let tid = lid.x;
//!if FUSED_ROUTER
    let h_dim = params.hidden_dim;
    let is_softmax = (params.is_softmax & ROUTER_FLAG_SOFTMAX) != 0u;
    let has_logit_bias = (params.is_softmax & ROUTER_FLAG_LOGIT_BIAS) != 0u;
    let n_exp = min(select(NUM_EXPERTS, params.num_experts, params.num_experts > 0u), 512u);
    let k_count = min(select(TOP_K, params.top_k, params.top_k > 0u), n_exp);

//!if SUBGROUP
    let sg_id = tid / sg_size;
    let num_subgroups = (WORKGROUP_SIZE + sg_size - 1u) / sg_size;
    let num_tiles = n_exp / 4u;
    let num_tile_rounds = (num_tiles + num_subgroups - 1u) / num_subgroups;
    for (var round = 0u; round < num_tile_rounds; round += 1u) {
        let tile = round * num_subgroups + sg_id;
        let e0 = tile * 4u;
        let e1 = e0 + 1u;
        let e2 = e0 + 2u;
        let e3 = e0 + 3u;
        var acc0: f32 = 0.0;
        var acc1: f32 = 0.0;
        var acc2: f32 = 0.0;
        var acc3: f32 = 0.0;
        if (tile < num_tiles) {
            let row0 = e0 * h_dim;
            let row1 = e1 * h_dim;
            let row2 = e2 * h_dim;
            let row3 = e3 * h_dim;
            for (var col = lane_id; col < h_dim; col += sg_size) {
                let xv = f32(in_x[col]);
                acc0 += f32(gate_weight[row0 + col]) * xv;
                acc1 += f32(gate_weight[row1 + col]) * xv;
                acc2 += f32(gate_weight[row2 + col]) * xv;
                acc3 += f32(gate_weight[row3 + col]) * xv;
            }
        }
        let sum0 = subgroupAdd(acc0);
        let sum1 = subgroupAdd(acc1);
        let sum2 = subgroupAdd(acc2);
        let sum3 = subgroupAdd(acc3);
        if (tile < num_tiles && lane_id == 0u) {
            store_fused_router_logit(e0, sum0, is_softmax, has_logit_bias);
            store_fused_router_logit(e1, sum1, is_softmax, has_logit_bias);
            store_fused_router_logit(e2, sum2, is_softmax, has_logit_bias);
            store_fused_router_logit(e3, sum3, is_softmax, has_logit_bias);
        }
    }
    let tail_base = num_tiles * 4u;
    let tail_count = n_exp - tail_base;
    let tail_rounds = (tail_count + num_subgroups - 1u) / num_subgroups;
    for (var round = 0u; round < tail_rounds; round += 1u) {
        let e = tail_base + round * num_subgroups + sg_id;
        var acc: f32 = 0.0;
        if (e < n_exp) {
            let row = e * h_dim;
            for (var col = lane_id; col < h_dim; col += sg_size) {
                acc += f32(gate_weight[row + col]) * f32(in_x[col]);
            }
        }
        let sum = subgroupAdd(acc);
        if (e < n_exp && lane_id == 0u) {
            store_fused_router_logit(e, sum, is_softmax, has_logit_bias);
        }
    }
//!else
    for (var e = tid; e < n_exp; e += WORKGROUP_SIZE) {
        var logit: f32 = 0.0;
        let base_w = e * h_dim;
        for (var i = 0u; i < h_dim; i = i + 1u) {
            logit += f32(gate_weight[base_w + i]) * f32(in_x[i]);
        }
        store_fused_router_logit(e, logit, is_softmax, has_logit_bias);
    }
//!endif
    finalize_fused_router_selection(
        tid,
        n_exp,
        k_count,
//!if SUBGROUP
        lane_id,
        sg_size,
//!endif
    );
//!else
    for (var idx = tid; idx < NUM_EXPERTS; idx += WORKGROUP_SIZE) {
        let score = sigmoid(in_logits[idx]);
        raw_scores[idx] = score;
        select_scores[idx] = score + expert_bias[idx];
    }
    workgroupBarrier();

    evaluate_sigmoid_group_routing(
        tid,
        NUM_EXPERTS,
        TOP_K,
        params.topk_group,
        params.routed_scaling,
        params.router_denom_eps,
        0u,
        false,
//!if SUBGROUP
        lane_id,
        sg_size,
//!endif
    );
//!endif
}
//!endif
//!endif
//!endif
