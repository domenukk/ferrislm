/*! ---
name: gqa_core
description: "Grouped-query attention for one (query head, query token) pair or one (kv_head, gqa_ratio query-head group), shared by attention_gqa (f32/f16 K and V) and kv_precision_attn (bf16, FP8 E4M3, Q8_0, or Q4_0 KV cache). Stages the query head(s) in workgroup memory, streams the visible key history once per KV head through the online softmax of online_softmax.tmpl.wgsl and accumulates the value rows in place (DESIGN 6.4 core)."
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - SUBGROUP = bool
  - HAS_SINKS = bool := false
--- */

//!include "./online_softmax.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = SUBGROUP

/// Largest head dimension the workgroup-memory staging below supports.
const GQA_MAX_HEAD_DIM: u32 = 512u;
/// Maximum `gqa_ratio = num_heads / num_kv_heads` staged in workgroup memory (`8 * 128 = 1024`).
const GQA_MAX_GROUP_RATIO: u32 = 8u;
const GQA_GROUP_STRIDE_DIM: u32 = 128u;
const GQA_GROUP_BUF_LEN: u32 = 1024u;
/// High bit of `sliding_window` indicating `wid.x` indexes a KV head group (`0 .. num_kv_heads`).
const GQA_HEAD_GROUP_FLAG: u32 = 0x80000000u;
/// Second-highest bit of `sliding_window` enabling fused sigmoid output gating (`in_q[gate_offset + out_base + i]`).
const GQA_OUTPUT_GATE_FLAG: u32 = 0x40000000u;
/// Bit 29 of `sliding_window` selecting 2-stage Split-K LSE reduction (`gqa_decode_splitk_reduce`).
const GQA_SPLITK_REDUCE_FLAG: u32 = 0x20000000u;
/// Bits 24..28 of `sliding_window`: `(split_k - 1)` for 2-stage Split-K decode (`1..=32` splits),
/// or `rows % br` (`0..=7`) for `Br x Bc` tiled chunk prefill.
const GQA_SPLITK_SHIFT: u32 = 24u;
const GQA_SPLITK_MASK: u32 = 0x1Fu;
const GQA_PREFILL_TAIL_MASK: u32 = 0x7u;
const GQA_WINDOW_MASK: u32 = 0x00FFFFFFu;
const GQA_MAX_FLASH_WARPS: u32 = 8u;
const GQA_FLASH_STRIDE_DIM: u32 = 256u;
const GQA_GROUP_MAX_HEAD_DIM: u32 = 256u;

/// Attention geometry and softmax controls shared by every GQA kernel. The field order is
/// the host push-constant layout (`flm_ops::kernels::attention_gqa::GqaParams`).
struct GqaParams {
    seq_len: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    scale: f32,
    softcap: f32,
    sliding_window: u32,
}

/// Per-group online softmax rescale factors (`alpha`, `beta`) across `gqa_ratio` query heads.
var<workgroup> sh_k_tok: array<f32, GQA_MAX_GROUP_RATIO>;
var<workgroup> sh_v_tok: array<f32, GQA_MAX_GROUP_RATIO>;
/// Grouped query heads `[gqa_ratio, head_dim]` (`0..1024`), also aliased as single-head `sh_q` (`0..512`).
var<workgroup> sh_q_group: array<Scalar, GQA_GROUP_BUF_LEN>;
var<workgroup> v_weighted_group: array<f32, GQA_GROUP_STRIDE_DIM>;
var<workgroup> max_score_group: array<f32, GQA_MAX_GROUP_RATIO>;
var<workgroup> sum_exp_group: array<f32, GQA_MAX_GROUP_RATIO>;
var<workgroup> sh_warp_m: array<f32, GQA_MAX_FLASH_WARPS>;
var<workgroup> sh_warp_l: array<f32, GQA_MAX_FLASH_WARPS>;
var<workgroup> sh_warp_v: array<f32, 2048>;

/// True when `head` lies outside the dispatch or `cfg` exceeds what the kernel supports.
fn gqa_head_out_of_range(cfg: GqaParams, head: u32) -> bool {
    return head >= cfg.num_heads
        || cfg.num_kv_heads == 0u
        || cfg.head_dim == 0u
        || cfg.head_dim > GQA_MAX_HEAD_DIM;
}

/// Key/value head that query head `head` attends to.
fn gqa_kv_head(cfg: GqaParams, head: u32) -> u32 {
    let group_size = cfg.num_heads / cfg.num_kv_heads;
    return head / group_size;
}

/// First key position visible under the sliding window for a history of `history_len` tokens.
fn gqa_window_start(cfg: GqaParams, history_len: u32) -> u32 {
    var start: u32 = 0u;
    let win = cfg.sliding_window & GQA_WINDOW_MASK;
    if (win > 0u && history_len > win) {
        start = history_len - win;
    }
    return start;
}

fn gqa_apply_softcap(raw_score: f32, softcap: f32) -> f32 {
    if (softcap > 0.0) {
        let capped = clamp(raw_score / softcap, -10.0, 10.0);
        let exp2x = exp(2.0 * capped);
        return softcap * (exp2x - 1.0) / (exp2x + 1.0);
    }
    return raw_score;
}

/// Computes `alpha / (l_val * alpha + exp(sink - new_m) + EPS_SUM)` where
/// `new_m = max(m_val, sink)` and `alpha = exp(m_val - new_m)` when `HAS_SINKS` is enabled
/// (absorbing `exp(sink - new_m)` virtual probability mass with zero value contribution), or
/// `1.0 / (l_val + EPS_SUM)` when sinks are absent.
fn gqa_merge_sink_inv_denom(q_head: u32, m_val: f32, l_val: f32) -> f32 {
//!if HAS_SINKS
    let sink = attn_sinks[q_head];
    let new_m = max(m_val, sink);
    let alpha = exp(m_val - new_m);
    let beta_sink = exp(sink - new_m);
    return alpha / (l_val * alpha + beta_sink + EPS_SUM);
//!else
    let _unused_h = q_head;
    let _unused_m = m_val;
    return 1.0 / (l_val + EPS_SUM);
//!endif
}

/// Attends the query at `in_q[q_base ..]` over keys `0 .. history_len` of `kv_head` and
/// writes the normalised result to `out_attn[out_base ..]`. `q_rows` is the number of query
/// rows packed into `in_q` (`1` for decode, `cfg.seq_len` for prefill) so fused output gates
/// resolve at `in_q[q_rows * num_heads * head_dim + out_base + i]`.
fn gqa_attend(
    cfg: GqaParams,
    q_head: u32,
    kv_head: u32,
    q_base: u32,
    history_len: u32,
    out_base: u32,
    q_rows: u32,
    tid: u32,
//!if SUBGROUP
    lane_id: u32,
    sg_size: u32,
//!endif
) {
    let head_dim = cfg.head_dim;
    if (head_dim == 0u) {
        return;
    }
    let apply_gate = (cfg.sliding_window & GQA_OUTPUT_GATE_FLAG) != 0u;
    let gate_offset = q_rows * cfg.num_heads * head_dim;

//!if SUBGROUP
    if ((sg_size == 16u || sg_size == 32u || sg_size == 64u)
        && WORKGROUP_SIZE == 128u
        && head_dim <= GQA_FLASH_STRIDE_DIM) {
        let warp_id = tid / sg_size;
        let num_warps = WORKGROUP_SIZE / sg_size;
        let lane = lane_id;
        let min_t = gqa_window_start(cfg, history_len);
        let span_t = select(0u, history_len - min_t, history_len > min_t);
        let max_dim_idx = max(head_dim, 1u) - 1u;
        var m_w: f32 = -1e30;
        var l_w: f32 = 0.0;

        if (head_dim == sg_size * 4u) {
            let half_dim = head_dim >> 1u;
            let d0 = 2u * lane; let d1 = d0 + 1u; let d2 = d0 + half_dim; let d3 = d2 + 1u;
            let q0 = f32(in_q[q_base + d0]); let q1 = f32(in_q[q_base + d1]);
            let q2 = f32(in_q[q_base + d2]); let q3 = f32(in_q[q_base + d3]);
            var v0: f32 = 0.0; var v1: f32 = 0.0; var v2: f32 = 0.0; var v3: f32 = 0.0;
            let rounds_n = (span_t + num_warps - 1u) / num_warps;
            for (var rnd = 0u; rnd < rounds_n; rnd = rnd + 1u) {
                let t = min_t + rnd * num_warps + warp_id;
                let valid_t = t < history_len;
                let kv_base = (t * cfg.num_kv_heads + kv_head) * head_dim;
                var dot_part: f32 = 0.0;
                if (valid_t) {
                    dot_part = q0 * f32(load_k(kv_base + d0)) + q1 * f32(load_k(kv_base + d1))
                        + q2 * f32(load_k(kv_base + d2)) + q3 * f32(load_k(kv_base + d3));
                }
                let dot_sum = subgroupAdd(dot_part);
                if (valid_t) {
                    let score = gqa_apply_softcap(dot_sum * cfg.scale, cfg.softcap);
                    let new_m = max(m_w, score);
                    let alpha = exp(m_w - new_m);
                    let beta = exp(score - new_m);
                    l_w = l_w * alpha + beta;
                    m_w = new_m;
                    v0 = v0 * alpha + beta * f32(load_v(kv_base + d0));
                    v1 = v1 * alpha + beta * f32(load_v(kv_base + d1));
                    v2 = v2 * alpha + beta * f32(load_v(kv_base + d2));
                    v3 = v3 * alpha + beta * f32(load_v(kv_base + d3));
                }
            }
            let wv_base = warp_id * GQA_FLASH_STRIDE_DIM;
            sh_warp_v[wv_base + d0] = v0; sh_warp_v[wv_base + d1] = v1;
            sh_warp_v[wv_base + d2] = v2; sh_warp_v[wv_base + d3] = v3;
        } else if (head_dim == sg_size * 8u) {
            let qtr = head_dim >> 2u;
            let d0 = 2u * lane; let d1 = d0 + 1u; let d2 = d0 + qtr; let d3 = d2 + 1u;
            let d4 = d0 + 2u * qtr; let d5 = d4 + 1u; let d6 = d0 + 3u * qtr; let d7 = d6 + 1u;
            let q0 = f32(in_q[q_base + d0]); let q1 = f32(in_q[q_base + d1]);
            let q2 = f32(in_q[q_base + d2]); let q3 = f32(in_q[q_base + d3]);
            let q4 = f32(in_q[q_base + d4]); let q5 = f32(in_q[q_base + d5]);
            let q6 = f32(in_q[q_base + d6]); let q7 = f32(in_q[q_base + d7]);
            var v0: f32 = 0.0; var v1: f32 = 0.0; var v2: f32 = 0.0; var v3: f32 = 0.0;
            var v4: f32 = 0.0; var v5: f32 = 0.0; var v6: f32 = 0.0; var v7: f32 = 0.0;
            let rounds_n = (span_t + num_warps - 1u) / num_warps;
            for (var rnd = 0u; rnd < rounds_n; rnd = rnd + 1u) {
                let t = min_t + rnd * num_warps + warp_id;
                let valid_t = t < history_len;
                let kv_base = (t * cfg.num_kv_heads + kv_head) * head_dim;
                var dot_part: f32 = 0.0;
                if (valid_t) {
                    dot_part = q0 * f32(load_k(kv_base + d0)) + q1 * f32(load_k(kv_base + d1))
                        + q2 * f32(load_k(kv_base + d2)) + q3 * f32(load_k(kv_base + d3))
                        + q4 * f32(load_k(kv_base + d4)) + q5 * f32(load_k(kv_base + d5))
                        + q6 * f32(load_k(kv_base + d6)) + q7 * f32(load_k(kv_base + d7));
                }
                let dot_sum = subgroupAdd(dot_part);
                if (valid_t) {
                    let score = gqa_apply_softcap(dot_sum * cfg.scale, cfg.softcap);
                    let new_m = max(m_w, score);
                    let alpha = exp(m_w - new_m);
                    let beta = exp(score - new_m);
                    l_w = l_w * alpha + beta;
                    m_w = new_m;
                    v0 = v0 * alpha + beta * f32(load_v(kv_base + d0));
                    v1 = v1 * alpha + beta * f32(load_v(kv_base + d1));
                    v2 = v2 * alpha + beta * f32(load_v(kv_base + d2));
                    v3 = v3 * alpha + beta * f32(load_v(kv_base + d3));
                    v4 = v4 * alpha + beta * f32(load_v(kv_base + d4));
                    v5 = v5 * alpha + beta * f32(load_v(kv_base + d5));
                    v6 = v6 * alpha + beta * f32(load_v(kv_base + d6));
                    v7 = v7 * alpha + beta * f32(load_v(kv_base + d7));
                }
            }
            let wv_base = warp_id * GQA_FLASH_STRIDE_DIM;
            sh_warp_v[wv_base + d0] = v0; sh_warp_v[wv_base + d1] = v1;
            sh_warp_v[wv_base + d2] = v2; sh_warp_v[wv_base + d3] = v3;
            sh_warp_v[wv_base + d4] = v4; sh_warp_v[wv_base + d5] = v5;
            sh_warp_v[wv_base + d6] = v6; sh_warp_v[wv_base + d7] = v7;
        } else {
            // Generic FlashDecoding across sg_size in {16, 32, 64} and head_dim <= 256 (<= 16 slots/lane).
            var q_s: array<f32, 16>;
            var v_s: array<f32, 16>;
            for (var s = 0u; s < 16u; s = s + 1u) {
                let d = lane + s * sg_size;
                q_s[s] = select(0.0, f32(in_q[q_base + min(d, max_dim_idx)]), d < head_dim);
                v_s[s] = 0.0;
            }
            let slots = (head_dim + sg_size - 1u) / sg_size;
            let rounds_n = (span_t + num_warps - 1u) / num_warps;
            for (var rnd = 0u; rnd < rounds_n; rnd = rnd + 1u) {
                let t = min_t + rnd * num_warps + warp_id;
                let valid_t = t < history_len;
                let kv_base = (t * cfg.num_kv_heads + kv_head) * head_dim;
                var dot_part: f32 = 0.0;
                if (valid_t) {
                    for (var s = 0u; s < slots; s = s + 1u) {
                        let d = lane + s * sg_size;
                        if (d < head_dim) { dot_part += q_s[s] * f32(load_k(kv_base + d)); }
                    }
                }
                let dot_sum = subgroupAdd(dot_part);
                if (valid_t) {
                    let score = gqa_apply_softcap(dot_sum * cfg.scale, cfg.softcap);
                    let new_m = max(m_w, score);
                    let alpha = exp(m_w - new_m);
                    let beta = exp(score - new_m);
                    l_w = l_w * alpha + beta;
                    m_w = new_m;
                    for (var s = 0u; s < slots; s = s + 1u) {
                        let d = lane + s * sg_size;
                        if (d < head_dim) { v_s[s] = v_s[s] * alpha + beta * f32(load_v(kv_base + d)); }
                    }
                }
            }
            for (var s = 0u; s < 16u; s = s + 1u) {
                let d = lane + s * sg_size;
                if (d < head_dim) { sh_warp_v[warp_id * GQA_FLASH_STRIDE_DIM + d] = v_s[s]; }
            }
        }

        if (lane == 0u) {
            sh_warp_m[warp_id] = m_w;
            sh_warp_l[warp_id] = l_w;
        }
        workgroupBarrier();

        var m_all: f32 = -1e30;
        for (var w = 0u; w < num_warps; w = w + 1u) {
            if (sh_warp_l[w] > 0.0) {
                m_all = max(m_all, sh_warp_m[w]);
            }
        }
        var l_all: f32 = 0.0;
        for (var w = 0u; w < num_warps; w = w + 1u) {
            if (sh_warp_l[w] > 0.0) {
                l_all += sh_warp_l[w] * exp(sh_warp_m[w] - m_all);
            }
        }
        let inv_l = gqa_merge_sink_inv_denom(q_head, m_all, l_all);
        for (var i = tid; i < head_dim; i += WORKGROUP_SIZE) {
            var merged: f32 = 0.0;
            for (var w = 0u; w < num_warps; w = w + 1u) {
                if (sh_warp_l[w] > 0.0) {
                    merged += sh_warp_v[w * GQA_FLASH_STRIDE_DIM + i] * exp(sh_warp_m[w] - m_all);
                }
            }
            var val = merged * inv_l;
            if (apply_gate) {
                let g_logit = f32(in_q[gate_offset + out_base + i]);
                val = val / (1.0 + exp(-g_logit));
            }
            out_attn[out_base + i] = Scalar(val);
        }
        return;
    }
//!endif

    for (var i = tid; i < head_dim; i += WORKGROUP_SIZE) {
        sh_q_group[i] = in_q[q_base + i];
        sh_warp_v[i] = 0.0;
    }

    if (tid == 0u) {
        max_score = NEG_INF;
        sum_exp = 0.0;
    }
    workgroupBarrier();

    let min_t = gqa_window_start(cfg, history_len);
    for (var t = min_t; t < history_len; t = t + 1u) {
        let kv_base = (t * cfg.num_kv_heads + kv_head) * head_dim;
        var thread_dot = Scalar(0.0);
        for (var i = tid; i < head_dim; i += WORKGROUP_SIZE) {
            thread_dot += sh_q_group[i] * load_k(kv_base + i);
        }

//!if SUBGROUP
        let dot_total = attention_dot_reduce(thread_dot, tid, lane_id, sg_size);
//!else
        let dot_total = attention_dot_reduce(thread_dot, tid);
//!endif
        let step = online_softmax_step(dot_total, cfg.scale, cfg.softcap, max_score, sum_exp);
        apply_softmax_step(step, tid);

        let alpha = wg_alpha;
        let beta = wg_beta;
        for (var i = tid; i < head_dim; i += WORKGROUP_SIZE) {
            sh_warp_v[i] = sh_warp_v[i] * alpha + beta * f32(load_v(kv_base + i));
        }
        workgroupBarrier();
    }

    let inv_sum_exp = gqa_merge_sink_inv_denom(q_head, max_score, sum_exp);
    for (var i = tid; i < head_dim; i += WORKGROUP_SIZE) {
        var val = sh_warp_v[i] * inv_sum_exp;
        if (apply_gate) {
            let g_logit = f32(in_q[gate_offset + out_base + i]);
            val = val / (1.0 + exp(-g_logit));
        }
        out_attn[out_base + i] = Scalar(val);
    }
}

const GQA_GROUP_LANES_PER_HEAD: u32 = 16u;
const GQA_GROUP_ELEMS_PER_LANE: u32 = 8u;
/// Half-buffer stride inside `v_weighted_group` (`2 * 64 = 128`) for single-barrier ping-pong
/// subgroup partial reductions across up to `GQA_MAX_GROUP_RATIO = 8` heads × `8` subgroups (`L180.C`).
const GQA_GROUP_PINGPONG_STRIDE: u32 = 64u;
const GQA_GROUP_NEG_INF: f32 = -1e30;

fn gqa_store_group_head_elem(
    cfg: GqaParams,
    kv_head: u32,
    gqa_ratio: u32,
    g: u32,
    dim_idx: u32,
    v_sum: f32,
    m_val: f32,
    exp_sum: f32,
) {
    let head_dim = cfg.head_dim;
    let apply_gate = (cfg.sliding_window & GQA_OUTPUT_GATE_FLAG) != 0u;
    let gate_offset = cfg.num_heads * head_dim;
    let q_head = kv_head * gqa_ratio + g;
    let out_base = q_head * head_dim;
    var val = v_sum * gqa_merge_sink_inv_denom(q_head, m_val, exp_sum);
    if (apply_gate) {
        let g_logit = f32(in_q[gate_offset + out_base + dim_idx]);
        val = val / (1.0 + exp(-g_logit));
    }
    out_attn[out_base + dim_idx] = Scalar(val);
}

fn gqa_store_group_stage1_elem(
    cfg: GqaParams,
    kv_head: u32,
    gqa_ratio: u32,
    split_idx: u32,
    g: u32,
    dim_idx: u32,
    v_sum: f32,
) {
    let q_head = kv_head * gqa_ratio + g;
    let partial_stride = cfg.head_dim + 2u;
    let dst_base = (split_idx * cfg.num_heads + q_head) * partial_stride;
    out_attn[dst_base + dim_idx] = Scalar(v_sum);
}

fn gqa_store_group_stage1_lse(
    cfg: GqaParams,
    kv_head: u32,
    gqa_ratio: u32,
    split_idx: u32,
    g: u32,
    m_val: f32,
    l_val: f32,
) {
    let q_head = kv_head * gqa_ratio + g;
    let partial_stride = cfg.head_dim + 2u;
    let dst_base = (split_idx * cfg.num_heads + q_head) * partial_stride;
    out_attn[dst_base + cfg.head_dim] = Scalar(select(GQA_GROUP_NEG_INF, m_val, l_val > 0.0));
    out_attn[dst_base + cfg.head_dim + 1u] = Scalar(l_val);
}

fn gqa_flush_group_head_pair(
    cfg: GqaParams,
    kv_head: u32,
    gqa_ratio: u32,
    split_idx: u32,
    is_stage1: bool,
    g: u32,
    tid: u32,
    v0: f32,
    v1: f32,
    m_val: f32,
    l_val: f32,
) {
    let d0 = tid;
    let d1 = tid + GQA_GROUP_STRIDE_DIM;
    let has_d0 = d0 < cfg.head_dim;
    let has_d1 = d1 < cfg.head_dim;
    if (is_stage1) {
        if (has_d0) {
            gqa_store_group_stage1_elem(cfg, kv_head, gqa_ratio, split_idx, g, d0, v0);
        }
        if (has_d1) {
            gqa_store_group_stage1_elem(cfg, kv_head, gqa_ratio, split_idx, g, d1, v1);
        }
        if (tid == 0u) {
            gqa_store_group_stage1_lse(cfg, kv_head, gqa_ratio, split_idx, g, m_val, l_val);
        }
    } else {
        if (has_d0) {
            gqa_store_group_head_elem(cfg, kv_head, gqa_ratio, g, d0, v0, m_val, l_val);
        }
        if (has_d1) {
            gqa_store_group_head_elem(cfg, kv_head, gqa_ratio, g, d1, v1, m_val, l_val);
        }
    }
}

/// Stage-2 zero-barrier LSE reduction for 2-stage sequence Split-K GQA decode (`L188.E`).
/// Reads `partial_buf` through `load_k` (`[split_k, num_heads, head_dim + 2]`) and writes
/// final normalized (and optionally sigmoid-gated) `out_attn[q_head * head_dim ..]`.
fn gqa_decode_splitk_reduce(cfg: GqaParams, q_head: u32, tid: u32) {
    if (gqa_head_out_of_range(cfg, q_head)) {
        return;
    }
    let head_dim = cfg.head_dim;
    let split_k = ((cfg.sliding_window >> GQA_SPLITK_SHIFT) & GQA_SPLITK_MASK) + 1u;
    let apply_gate = (cfg.sliding_window & GQA_OUTPUT_GATE_FLAG) != 0u;
    let gate_offset = cfg.num_heads * head_dim;
    let out_base = q_head * head_dim;
    let partial_stride = head_dim + 2u;

    var m_all: f32 = GQA_GROUP_NEG_INF;
    for (var s = 0u; s < split_k; s = s + 1u) {
        let base = (s * cfg.num_heads + q_head) * partial_stride;
        let l_s = f32(load_k(base + head_dim + 1u));
        if (l_s > 0.0) {
            m_all = max(m_all, f32(load_k(base + head_dim)));
        }
    }
    var l_all: f32 = 0.0;
    for (var s = 0u; s < split_k; s = s + 1u) {
        let base = (s * cfg.num_heads + q_head) * partial_stride;
        let l_s = f32(load_k(base + head_dim + 1u));
        if (l_s > 0.0) {
            l_all += l_s * exp(f32(load_k(base + head_dim)) - m_all);
        }
    }
    let inv_l = gqa_merge_sink_inv_denom(q_head, m_all, l_all);
    for (var d = tid; d < head_dim; d += WORKGROUP_SIZE) {
        var merged: f32 = 0.0;
        for (var s = 0u; s < split_k; s = s + 1u) {
            let base = (s * cfg.num_heads + q_head) * partial_stride;
            let l_s = f32(load_k(base + head_dim + 1u));
            if (l_s > 0.0) {
                merged += f32(load_k(base + d)) * exp(f32(load_k(base + head_dim)) - m_all);
            }
        }
        var val = merged * inv_l;
        if (apply_gate) {
            let g_logit = f32(in_q[gate_offset + out_base + d]);
            val = val / (1.0 + exp(-g_logit));
        }
        out_attn[out_base + d] = Scalar(val);
    }
}

/// Attends all `gqa_ratio = num_heads / num_kv_heads` query heads sharing `kv_head` (`Br = gqa_ratio`)
/// over split `split_idx` of `split_k` (`split_k == 1` writes final output; `split_k > 1` writes
/// stage-1 unnormalized `(v_acc, m, l)` partials), reading each `K` and `V` vector strictly once
/// for `head_dim <= 256` (`L110.I.1`, `L180.C`, `L188.E`).
fn gqa_decode_kv_group(
    cfg: GqaParams,
    kv_head: u32,
    split_idx: u32,
    split_k: u32,
    tid: u32,
//!if SUBGROUP
    lane_id: u32,
    sg_size: u32,
//!endif
) {
    if (kv_head >= cfg.num_kv_heads
        || split_idx >= split_k
        || cfg.num_kv_heads == 0u
        || cfg.head_dim == 0u
        || cfg.head_dim > GQA_MAX_HEAD_DIM) {
        return;
    }
    let gqa_ratio = cfg.num_heads / cfg.num_kv_heads;
    let head_dim = cfg.head_dim;
    let is_stage1 = split_k > 1u;
    let min_t_all = gqa_window_start(cfg, cfg.seq_len);
    let total_t = select(0u, cfg.seq_len - min_t_all, cfg.seq_len > min_t_all);
    let chunk_t = (total_t + split_k - 1u) / split_k;
    let t_start = min_t_all + min(split_idx * chunk_t, total_t);
    let t_end = min_t_all + min((split_idx + 1u) * chunk_t, total_t);

//!if SUBGROUP
    let slots = (head_dim + sg_size - 1u) / sg_size;
    if ((sg_size == 16u || sg_size == 32u || sg_size == 64u)
        && WORKGROUP_SIZE == GQA_GROUP_STRIDE_DIM
        && head_dim <= GQA_GROUP_MAX_HEAD_DIM
        && gqa_ratio <= GQA_MAX_GROUP_RATIO
        && gqa_ratio * slots <= 32u) {
        // Zero-barrier warp-strided Flash-Decoding across all `gqa_ratio` Q-heads sharing `kv_head`.
        let warp_id = tid / sg_size;
        let num_warps = WORKGROUP_SIZE / sg_size;
        let lane = lane_id;
        var q_flat: array<f32, 32>;
        var v_flat: array<f32, 32>;
        var m_w: array<f32, GQA_MAX_GROUP_RATIO>;
        var l_w: array<f32, GQA_MAX_GROUP_RATIO>;
        for (var i = 0u; i < 32u; i = i + 1u) {
            q_flat[i] = 0.0;
            v_flat[i] = 0.0;
        }
        for (var g = 0u; g < GQA_MAX_GROUP_RATIO; g = g + 1u) {
            m_w[g] = GQA_GROUP_NEG_INF;
            l_w[g] = 0.0;
            if (g < gqa_ratio) {
                let q_head = kv_head * gqa_ratio + g;
                let q_base = q_head * head_dim;
                for (var s = 0u; s < slots; s = s + 1u) {
                    let d = lane + s * sg_size;
                    if (d < head_dim) {
                        q_flat[g * slots + s] = f32(in_q[q_base + d]);
                    }
                }
            }
        }
        var k_buf: array<f32, 16>;
        var v_buf: array<f32, 16>;
        var a_tmp: array<f32, GQA_MAX_GROUP_RATIO>;
        var b_tmp: array<f32, GQA_MAX_GROUP_RATIO>;
        let span_t = select(0u, t_end - t_start, t_end > t_start);
        let rounds_n = (span_t + num_warps - 1u) / num_warps;
        for (var rnd = 0u; rnd < rounds_n; rnd = rnd + 1u) {
            let t = t_start + rnd * num_warps + warp_id;
            let valid_t = t < t_end;
            let kv_base = (t * cfg.num_kv_heads + kv_head) * head_dim;
            if (valid_t) {
                for (var s = 0u; s < slots; s = s + 1u) {
                    let d = lane + s * sg_size;
                    k_buf[s] = select(0.0, f32(load_k(kv_base + min(d, head_dim - 1u))), d < head_dim);
                }
            }
            for (var g = 0u; g < gqa_ratio; g = g + 1u) {
                var dot_part: f32 = 0.0;
                if (valid_t) {
                    for (var s = 0u; s < slots; s = s + 1u) {
                        dot_part += q_flat[g * slots + s] * k_buf[s];
                    }
                }
                let dot_sum = subgroupAdd(dot_part);
                if (valid_t) {
                    let score = gqa_apply_softcap(dot_sum * cfg.scale, cfg.softcap);
                    let prev_m = m_w[g];
                    let new_m = max(prev_m, score);
                    let alpha = exp(prev_m - new_m);
                    let beta = exp(score - new_m);
                    m_w[g] = new_m;
                    l_w[g] = l_w[g] * alpha + beta;
                    a_tmp[g] = alpha;
                    b_tmp[g] = beta;
                }
            }
            if (valid_t) {
                for (var s = 0u; s < slots; s = s + 1u) {
                    let d = lane + s * sg_size;
                    v_buf[s] = select(0.0, f32(load_v(kv_base + min(d, head_dim - 1u))), d < head_dim);
                }
                for (var g = 0u; g < gqa_ratio; g = g + 1u) {
                    let alpha = a_tmp[g];
                    let beta = b_tmp[g];
                    for (var s = 0u; s < slots; s = s + 1u) {
                        let idx = g * slots + s;
                        v_flat[idx] = v_flat[idx] * alpha + beta * v_buf[s];
                    }
                }
            }
        }

        for (var g = 0u; g < gqa_ratio; g = g + 1u) {
            if (lane == 0u) {
                sh_warp_m[warp_id] = m_w[g];
                sh_warp_l[warp_id] = l_w[g];
            }
            for (var s = 0u; s < slots; s = s + 1u) {
                let d = lane + s * sg_size;
                if (d < head_dim) {
                    sh_warp_v[warp_id * GQA_FLASH_STRIDE_DIM + d] = v_flat[g * slots + s];
                }
            }
            workgroupBarrier();

            var m_all: f32 = GQA_GROUP_NEG_INF;
            for (var w = 0u; w < num_warps; w = w + 1u) {
                if (sh_warp_l[w] > 0.0) {
                    m_all = max(m_all, sh_warp_m[w]);
                }
            }
            var l_all: f32 = 0.0;
            for (var w = 0u; w < num_warps; w = w + 1u) {
                if (sh_warp_l[w] > 0.0) {
                    l_all += sh_warp_l[w] * exp(sh_warp_m[w] - m_all);
                }
            }
            for (var d = tid; d < head_dim; d += WORKGROUP_SIZE) {
                var merged: f32 = 0.0;
                for (var w = 0u; w < num_warps; w = w + 1u) {
                    if (sh_warp_l[w] > 0.0) {
                        merged += sh_warp_v[w * GQA_FLASH_STRIDE_DIM + d]
                            * exp(sh_warp_m[w] - m_all);
                    }
                }
                if (is_stage1) {
                    gqa_store_group_stage1_elem(cfg, kv_head, gqa_ratio, split_idx, g, d, merged);
                } else {
                    gqa_store_group_head_elem(cfg, kv_head, gqa_ratio, g, d, merged, m_all, l_all);
                }
            }
            if (is_stage1 && tid == 0u) {
                gqa_store_group_stage1_lse(cfg, kv_head, gqa_ratio, split_idx, g, m_all, l_all);
            }
            workgroupBarrier();
        }
        return;
    }
//!endif

    if (gqa_ratio <= GQA_MAX_GROUP_RATIO
        && head_dim <= GQA_GROUP_MAX_HEAD_DIM
        && WORKGROUP_SIZE == GQA_GROUP_STRIDE_DIM) {
        let d0 = tid;
        let d1 = tid + GQA_GROUP_STRIDE_DIM;
        let has_d0 = d0 < head_dim;
        let has_d1 = d1 < head_dim;
        var q_reg0: array<f32, GQA_MAX_GROUP_RATIO>;
        var q_reg1: array<f32, GQA_MAX_GROUP_RATIO>;
        var v_acc0: array<f32, GQA_MAX_GROUP_RATIO>;
        var v_acc1: array<f32, GQA_MAX_GROUP_RATIO>;
        for (var g = 0u; g < GQA_MAX_GROUP_RATIO; g = g + 1u) {
            if (g < gqa_ratio) {
                let q_head = kv_head * gqa_ratio + g;
                let q_base = q_head * head_dim;
                q_reg0[g] = select(0.0, f32(in_q[q_base + min(d0, head_dim - 1u)]), has_d0);
                q_reg1[g] = select(0.0, f32(in_q[q_base + min(d1, head_dim - 1u)]), has_d1);
            } else {
                q_reg0[g] = 0.0;
                q_reg1[g] = 0.0;
            }
            v_acc0[g] = 0.0;
            v_acc1[g] = 0.0;
        }

//!if SUBGROUP
        let can_sg_reduce =
            (sg_size == 16u) || (sg_size == 32u) || (sg_size == 64u) || (sg_size == 128u);
        if (can_sg_reduce) {
            let num_sgs = WORKGROUP_SIZE / sg_size;
            let sg_id = tid / sg_size;
            var m_reg: array<f32, GQA_MAX_GROUP_RATIO>;
            var l_reg: array<f32, GQA_MAX_GROUP_RATIO>;
            for (var g = 0u; g < GQA_MAX_GROUP_RATIO; g = g + 1u) {
                m_reg[g] = GQA_GROUP_NEG_INF;
                l_reg[g] = 0.0;
            }
            for (var t = t_start; t < t_end; t = t + 1u) {
                let kv_base = (t * cfg.num_kv_heads + kv_head) * head_dim;
                let k0 = select(0.0, f32(load_k(kv_base + min(d0, head_dim - 1u))), has_d0);
                let v0 = select(0.0, f32(load_v(kv_base + min(d0, head_dim - 1u))), has_d0);
                let k1 = select(0.0, f32(load_k(kv_base + min(d1, head_dim - 1u))), has_d1);
                let v1 = select(0.0, f32(load_v(kv_base + min(d1, head_dim - 1u))), has_d1);
                if (sg_size == 128u) {
                    for (var g = 0u; g < GQA_MAX_GROUP_RATIO; g = g + 1u) {
                        if (g < gqa_ratio) {
                            let dot_total = subgroupAdd(q_reg0[g] * k0 + q_reg1[g] * k1);
                            let score = gqa_apply_softcap(dot_total * cfg.scale, cfg.softcap);
                            let prev_m = m_reg[g];
                            let new_m = max(prev_m, score);
                            let alpha = exp(prev_m - new_m);
                            let beta = exp(score - new_m);
                            m_reg[g] = new_m;
                            l_reg[g] = l_reg[g] * alpha + beta;
                            v_acc0[g] = v_acc0[g] * alpha + beta * v0;
                            v_acc1[g] = v_acc1[g] * alpha + beta * v1;
                        }
                    }
                } else {
                    let bank = ((t - t_start) & 1u) * GQA_GROUP_PINGPONG_STRIDE;
                    for (var g = 0u; g < GQA_MAX_GROUP_RATIO; g = g + 1u) {
                        if (g < gqa_ratio) {
                            let sg_sum = subgroupAdd(q_reg0[g] * k0 + q_reg1[g] * k1);
                            if (lane_id == 0u) {
                                v_weighted_group[bank + g * num_sgs + sg_id] = sg_sum;
                            }
                        }
                    }
                    workgroupBarrier();
                    for (var g = 0u; g < GQA_MAX_GROUP_RATIO; g = g + 1u) {
                        if (g < gqa_ratio) {
                            let base_sg = bank + g * num_sgs;
                            var dot_total: f32 = 0.0;
                            for (var c = 0u; c < num_sgs; c = c + 1u) {
                                dot_total = dot_total + v_weighted_group[base_sg + c];
                            }
                            let score = gqa_apply_softcap(dot_total * cfg.scale, cfg.softcap);
                            let prev_m = m_reg[g];
                            let new_m = max(prev_m, score);
                            let alpha = exp(prev_m - new_m);
                            let beta = exp(score - new_m);
                            m_reg[g] = new_m;
                            l_reg[g] = l_reg[g] * alpha + beta;
                            v_acc0[g] = v_acc0[g] * alpha + beta * v0;
                            v_acc1[g] = v_acc1[g] * alpha + beta * v1;
                        }
                    }
                }
            }
            for (var g = 0u; g < GQA_MAX_GROUP_RATIO; g = g + 1u) {
                if (g < gqa_ratio) {
                    gqa_flush_group_head_pair(
                        cfg, kv_head, gqa_ratio, split_idx, is_stage1, g, tid,
                        v_acc0[g], v_acc1[g], m_reg[g], l_reg[g],
                    );
                }
            }
            return;
        }
//!endif
        if (tid < GQA_MAX_GROUP_RATIO) {
            max_score_group[tid] = GQA_GROUP_NEG_INF;
            sum_exp_group[tid] = 0.0;
            sh_k_tok[tid] = 0.0;
            sh_v_tok[tid] = 0.0;
        }
        workgroupBarrier();

        for (var t = t_start; t < t_end; t = t + 1u) {
            let kv_base = (t * cfg.num_kv_heads + kv_head) * head_dim;
            let k0 = select(0.0, f32(load_k(kv_base + min(d0, head_dim - 1u))), has_d0);
            let v0 = select(0.0, f32(load_v(kv_base + min(d0, head_dim - 1u))), has_d0);
            let k1 = select(0.0, f32(load_k(kv_base + min(d1, head_dim - 1u))), has_d1);
            let v1 = select(0.0, f32(load_v(kv_base + min(d1, head_dim - 1u))), has_d1);
            for (var g = 0u; g < GQA_MAX_GROUP_RATIO; g = g + 1u) {
                sh_q_group[g * GQA_GROUP_STRIDE_DIM + tid] = Scalar(q_reg0[g] * k0 + q_reg1[g] * k1);
            }
            workgroupBarrier();

            let red_g = tid / GQA_GROUP_LANES_PER_HEAD;
            let red_lane = tid % GQA_GROUP_LANES_PER_HEAD;
            let red_base = red_g * GQA_GROUP_STRIDE_DIM + red_lane * GQA_GROUP_ELEMS_PER_LANE;
            var lane_sum: f32 = 0.0;
            for (var j = 0u; j < GQA_GROUP_ELEMS_PER_LANE; j = j + 1u) {
                lane_sum = lane_sum + f32(sh_q_group[red_base + j]);
            }
            v_weighted_group[tid] = lane_sum;
            workgroupBarrier();

            if (tid < gqa_ratio) {
                let head_base = tid * GQA_GROUP_LANES_PER_HEAD;
                var dot_total: f32 = 0.0;
                for (var l = 0u; l < GQA_GROUP_LANES_PER_HEAD; l = l + 1u) {
                    dot_total = dot_total + v_weighted_group[head_base + l];
                }
                let score = gqa_apply_softcap(dot_total * cfg.scale, cfg.softcap);
                let prev_m = max_score_group[tid];
                let new_m = max(prev_m, score);
                let alpha = exp(prev_m - new_m);
                let beta = exp(score - new_m);
                max_score_group[tid] = new_m;
                sum_exp_group[tid] = sum_exp_group[tid] * alpha + beta;
                sh_k_tok[tid] = alpha;
                sh_v_tok[tid] = beta;
            }
            workgroupBarrier();

            for (var g = 0u; g < GQA_MAX_GROUP_RATIO; g = g + 1u) {
                v_acc0[g] = v_acc0[g] * sh_k_tok[g] + sh_v_tok[g] * v0;
                v_acc1[g] = v_acc1[g] * sh_k_tok[g] + sh_v_tok[g] * v1;
            }
        }

        for (var g = 0u; g < GQA_MAX_GROUP_RATIO; g = g + 1u) {
            if (g < gqa_ratio) {
                gqa_flush_group_head_pair(
                    cfg, kv_head, gqa_ratio, split_idx, is_stage1, g, tid,
                    v_acc0[g], v_acc1[g], max_score_group[g], sum_exp_group[g],
                );
            }
        }
    } else {
        for (var g = 0u; g < gqa_ratio; g = g + 1u) {
            let q_head = kv_head * gqa_ratio + g;
            let q_base = q_head * head_dim;
//!if SUBGROUP
            gqa_attend(cfg, q_head, kv_head, q_base, cfg.seq_len, q_base, 1u, tid, lane_id, sg_size);
//!else
            gqa_attend(cfg, q_head, kv_head, q_base, cfg.seq_len, q_base, 1u, tid);
//!endif
            workgroupBarrier();
        }
    }
}

/// Decode: one query head (`workgroups_x == num_heads`), one KV head group
/// (`workgroups_x == num_kv_heads`, `GQA_HEAD_GROUP_FLAG`), 2-stage Split-K stage 1
/// (`workgroups_x == num_kv_heads * split_k`, `GQA_HEAD_GROUP_FLAG | ((split_k - 1) << 24)`), or
/// 2-stage Split-K stage 2 LSE reduce (`GQA_SPLITK_REDUCE_FLAG`).
fn gqa_decode_head(
    cfg: GqaParams,
    head: u32,
    tid: u32,
//!if SUBGROUP
    lane_id: u32,
    sg_size: u32,
//!endif
) {
    if ((cfg.sliding_window & GQA_SPLITK_REDUCE_FLAG) != 0u) {
        gqa_decode_splitk_reduce(cfg, head, tid);
        return;
    }
    if ((cfg.sliding_window & GQA_HEAD_GROUP_FLAG) != 0u) {
        let split_k = ((cfg.sliding_window >> GQA_SPLITK_SHIFT) & GQA_SPLITK_MASK) + 1u;
        let kv_head = select(head, head % cfg.num_kv_heads, split_k > 1u && cfg.num_kv_heads > 0u);
        let split_idx = select(0u, head / cfg.num_kv_heads, split_k > 1u && cfg.num_kv_heads > 0u);
        let clean_cfg = GqaParams(
            cfg.seq_len,
            cfg.num_heads,
            cfg.num_kv_heads,
            cfg.head_dim,
            cfg.scale,
            cfg.softcap,
            cfg.sliding_window & (GQA_OUTPUT_GATE_FLAG | GQA_WINDOW_MASK),
        );
//!if SUBGROUP
        gqa_decode_kv_group(clean_cfg, kv_head, split_idx, split_k, tid, lane_id, sg_size);
//!else
        gqa_decode_kv_group(clean_cfg, kv_head, split_idx, split_k, tid);
//!endif
        return;
    }
    if (gqa_head_out_of_range(cfg, head)) {
        return;
    }
    let q_base = head * cfg.head_dim;
//!if SUBGROUP
    gqa_attend(cfg, head, gqa_kv_head(cfg, head), q_base, cfg.seq_len, q_base, 1u, tid, lane_id, sg_size);
//!else
    gqa_attend(cfg, head, gqa_kv_head(cfg, head), q_base, cfg.seq_len, q_base, 1u, tid);
//!endif
}

/// Prefill: query head `head` of token `cur_pos` against the causal history `0 ..= cur_pos`.
/// Queries and outputs are token-major, `[seq_len, num_heads, head_dim]`.
fn gqa_prefill_head(
    cfg: GqaParams,
    head: u32,
    cur_pos: u32,
    tid: u32,
//!if SUBGROUP
    lane_id: u32,
    sg_size: u32,
//!endif
) {
    if (cur_pos >= cfg.seq_len || gqa_head_out_of_range(cfg, head)) {
        return;
    }
    let q_tok_stride = cfg.num_heads * cfg.head_dim;
    let q_base = cur_pos * q_tok_stride + head * cfg.head_dim;
//!if SUBGROUP
    gqa_attend(
        cfg,
        head,
        gqa_kv_head(cfg, head),
        q_base,
        cur_pos + 1u,
        q_base,
        cfg.seq_len,
        tid,
        lane_id,
        sg_size,
    );
//!else
    gqa_attend(cfg, head, gqa_kv_head(cfg, head), q_base, cur_pos + 1u, q_base, cfg.seq_len, tid);
//!endif
}

//!include "./gqa_prefill_core.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE
