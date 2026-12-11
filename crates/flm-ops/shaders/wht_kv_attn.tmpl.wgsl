/*! ---
name: wht_kv_attn
description: "Zero-per-token-WHT GQA and absorbed MLA decode attention over WHT-KV4 caches with optional WHT-2bit sparse paging, bf16 centroids, and explicit sink folding (Track L197)."
params:
  - WORKGROUP_SIZE = u32
  - WHT_BLOCK = u32
  - SUBGROUP = bool
  - IS_MLA = bool := false
  - SPARSE_PAGED = bool := false
  - USE_CENTROIDS = bool := false
  - USE_Q4_KVB = bool := false
  - INDIRECT_POS = bool := false
  - KV_LORA_RANK = u32 := 512
  - QK_ROPE_DIM = u32 := 64
test-matrix:
  - { WORKGROUP_SIZE: 128, WHT_BLOCK: 128, SUBGROUP: false }
  - { WORKGROUP_SIZE: 128, WHT_BLOCK: 128, SUBGROUP: true }
  - { WORKGROUP_SIZE: 128, WHT_BLOCK: 128, SUBGROUP: true, INDIRECT_POS: true }
  - { WORKGROUP_SIZE: 128, WHT_BLOCK: 128, SUBGROUP: true, SPARSE_PAGED: true }
  - { WORKGROUP_SIZE: 128, WHT_BLOCK: 128, SUBGROUP: true, SPARSE_PAGED: true, USE_CENTROIDS: true }
  - { WORKGROUP_SIZE: 128, WHT_BLOCK: 128, SUBGROUP: true, SPARSE_PAGED: true, USE_CENTROIDS: true, INDIRECT_POS: true }
  - { WORKGROUP_SIZE: 128, WHT_BLOCK: 128, SUBGROUP: false, SPARSE_PAGED: true, USE_CENTROIDS: true, INDIRECT_POS: true }
  - { WORKGROUP_SIZE: 64, WHT_BLOCK: 64, SUBGROUP: false }
  - { WORKGROUP_SIZE: 64, WHT_BLOCK: 64, SUBGROUP: true, SPARSE_PAGED: true, USE_CENTROIDS: true }
  - { WORKGROUP_SIZE: 128, WHT_BLOCK: 128, SUBGROUP: false, IS_MLA: true, KV_LORA_RANK: 512, QK_ROPE_DIM: 64 }
  - { WORKGROUP_SIZE: 128, WHT_BLOCK: 128, SUBGROUP: true, IS_MLA: true, KV_LORA_RANK: 512, QK_ROPE_DIM: 64 }
  - { WORKGROUP_SIZE: 128, WHT_BLOCK: 128, SUBGROUP: true, IS_MLA: true, SPARSE_PAGED: true, INDIRECT_POS: true, KV_LORA_RANK: 512, QK_ROPE_DIM: 64 }
  - { WORKGROUP_SIZE: 128, WHT_BLOCK: 128, SUBGROUP: true, IS_MLA: true, USE_Q4_KVB: true, KV_LORA_RANK: 512, QK_ROPE_DIM: 64 }
  - { WORKGROUP_SIZE: 128, WHT_BLOCK: 128, SUBGROUP: true, IS_MLA: true, USE_Q4_KVB: true, SPARSE_PAGED: true, INDIRECT_POS: true, KV_LORA_RANK: 512, QK_ROPE_DIM: 64 }
  - { WORKGROUP_SIZE: 128, WHT_BLOCK: 128, SUBGROUP: true, IS_MLA: true, KV_LORA_RANK: 256, QK_ROPE_DIM: 64 }
  - { WORKGROUP_SIZE: 64, WHT_BLOCK: 64, SUBGROUP: true, IS_MLA: true, KV_LORA_RANK: 64, QK_ROPE_DIM: 16 }
--- */

//!if SUBGROUP
enable subgroups;
//!endif

//!include "./include/wht_core.tmpl.wgsl" with WHT_BLOCK = WHT_BLOCK, SUBGROUP = SUBGROUP

const WHT_ATTN_FLAG_USE_DC_MEAN: u32 = 1u;
const WHT_ATTN_FLAG_HAS_SINK: u32 = 2u;
const WHT_ATTN_FLAG_HAS_HEAD_SINKS: u32 = 4u;
const WHT_ATTN_WINDOW_MASK: u32 = 0x00FFFFFFu;
const WHT_ATTN_NEG_INF: f32 = -1.0e30;
const WHT_SOFTCAP_CLAMP: f32 = 10.0;
const WHT_INVALID_PAGE: u32 = 0xFFFFFFFFu;

const WHT_RED_BANKS_LEN: u32 = WORKGROUP_SIZE * 2u;
const WHT_GAUSS4_LUT_LEN: u32 = 16u;

var<workgroup> sh_red: array<f32, WHT_RED_BANKS_LEN>;
var<workgroup> sh_gauss4: array<f32, WHT_GAUSS4_LUT_LEN>;

fn wht_apply_softcap(raw_score: f32, softcap: f32) -> f32 {
    if (softcap > 0.0) {
        let capped = clamp(raw_score / softcap, -WHT_SOFTCAP_CLAMP, WHT_SOFTCAP_CLAMP);
        let exp2x = exp(2.0 * capped);
        return softcap * (exp2x - 1.0) / (exp2x + 1.0);
    }
    return raw_score;
}

fn wht_window_start(sliding_window: u32, history_len: u32) -> u32 {
    let win = sliding_window & WHT_ATTN_WINDOW_MASK;
    return select(0u, history_len - win, win > 0u && history_len > win);
}

fn wht_token_slot(pos: u32, cap_tokens: u32) -> u32 {
    return select(pos, pos % cap_tokens, cap_tokens > 0u);
}

fn wht_decode_lane_sh(scales_word: u32, nibble_word: u32, scale_shift: u32, nib_shift: u32) -> f32 {
    let sigma = bitcast<f32>((scales_word << scale_shift) & 0xFFFF0000u);
    let nib = (nibble_word >> nib_shift) & 0x0Fu;
    return sigma * sh_gauss4[nib];
}

/// Ping-pong workgroup sum reduction returning the identical sum on every lane.
///
/// Alternating `red_parity` eliminates trailing loop barriers across consecutive tokens:
/// iteration `t + 1` writes the opposite bank and synchronizes before iteration `t + 2`
/// reuses bank `t`.
fn wht_reduce_sum(
    val: f32,
    tid: u32,
//!if SUBGROUP
    lane_id: u32,
    sg_size: u32,
//!endif
    red_parity: ptr<function, u32>,
) -> f32 {
//!if SUBGROUP
    let sg_sum = subgroupAdd(val);
    if (sg_size >= WORKGROUP_SIZE) {
        return sg_sum;
    }
    let bank = *red_parity;
    *red_parity = bank ^ 1u;
    let slot_base = bank * WORKGROUP_SIZE;
    if (lane_id == 0u) {
        sh_red[slot_base + (tid / sg_size)] = sg_sum;
    }
    workgroupBarrier();
    let num_warps = (WORKGROUP_SIZE + sg_size - 1u) / sg_size;
    if (num_warps <= sg_size) {
        let safe_lane = select(0u, lane_id, lane_id < num_warps);
        let warp_val = select(0.0, sh_red[slot_base + safe_lane], lane_id < num_warps);
        return subgroupAdd(warp_val);
    }
    var total = 0.0;
    for (var w = 0u; w < num_warps; w = w + 1u) {
        total = total + sh_red[slot_base + w];
    }
    return total;
//!else
    let bank = *red_parity;
    *red_parity = bank ^ 1u;
    let slot_base = bank * WORKGROUP_SIZE;
    sh_red[slot_base + tid] = val;
    workgroupBarrier();
    for (var stride = WORKGROUP_SIZE >> 1u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            sh_red[slot_base + tid] = sh_red[slot_base + tid] + sh_red[slot_base + tid + stride];
        }
        workgroupBarrier();
    }
    return sh_red[slot_base];
//!endif
}

/// Updates thread-local online-softmax state `(run_max, run_sum)` and returns `(alpha, beta)`.
///
/// Every lane passes the identical broadcast `score` from `wht_reduce_sum`, so no shared writes
/// or post-softmax barrier are required.
fn wht_softmax_step(score: f32, sm: ptr<function, vec2<f32>>) -> vec2<f32> {
    let prev_max = (*sm).x;
    let prev_sum = (*sm).y;
    if (prev_sum == 0.0) {
        *sm = vec2<f32>(score, 1.0);
        return vec2<f32>(0.0, 1.0);
    }
    if (score > prev_max) {
        let a = exp(prev_max - score);
        *sm = vec2<f32>(score, prev_sum * a + 1.0);
        return vec2<f32>(a, 1.0);
    }
    let b = exp(score - prev_max);
    *sm = vec2<f32>(prev_max, prev_sum + b);
    return vec2<f32>(1.0, b);
}

//!if !IS_MLA

const GQA_WHT_MAX_HEAD_DIM: u32 = 512u;
const GQA_WHT_SH_DIM: u32 = WORKGROUP_SIZE * 4u;

//!include "./include/gqa_params_header.tmpl.wgsl" with IS_WHT_KV4 = true

@group(0) @binding(0) var<storage, read> in_q: array<f32>;
@group(0) @binding(1) var<storage, read> in_k_words: array<u32>;
@group(0) @binding(2) var<storage, read> in_v_words: array<u32>;
@group(0) @binding(3) var<storage, read> dc_mean: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_attn: array<f32>;
//!if SPARSE_PAGED && USE_CENTROIDS && INDIRECT_POS
@group(0) @binding(5) var<storage, read> selected_pages: array<u32>;
@group(0) @binding(6) var<storage, read> page_centroids: array<u32>;
@group(0) @binding(7) var<storage, read> step_words: array<u32>;
//!endif
//!if SPARSE_PAGED && USE_CENTROIDS && !INDIRECT_POS
@group(0) @binding(5) var<storage, read> selected_pages: array<u32>;
@group(0) @binding(6) var<storage, read> page_centroids: array<u32>;
//!endif
//!if SPARSE_PAGED && !USE_CENTROIDS && INDIRECT_POS
@group(0) @binding(5) var<storage, read> selected_pages: array<u32>;
@group(0) @binding(6) var<storage, read> step_words: array<u32>;
//!endif
//!if SPARSE_PAGED && !USE_CENTROIDS && !INDIRECT_POS
@group(0) @binding(5) var<storage, read> selected_pages: array<u32>;
//!endif
//!if !SPARSE_PAGED && INDIRECT_POS
@group(0) @binding(5) var<storage, read> step_words: array<u32>;
//!endif

// Rotated query buffer (1,024 B at WG=64, 2,048 B at WG=128), reused for output inverse-WHT.
// Total workgroup memory <= 3,648 B (sh_wht 512 + sh_red 1024 + sh_gauss4 64 + sh_q_rot 2048).
var<workgroup> sh_q_rot: array<f32, GQA_WHT_SH_DIM>;

//!include "./include/wht_q_rotate.tmpl.wgsl" with WHT_BLOCK = WHT_BLOCK, SUBGROUP = SUBGROUP

fn gqa_attend_range(
    t_begin: u32,
    t_end: u32,
    words_per_token: u32,
    kv_head_off: u32,
    head_dim: u32,
    key_bias: f32,
    q_rot: vec4<f32>,
    tid: u32,
//!if SUBGROUP
    lane_id: u32,
    sg_size: u32,
//!endif
    red_parity: ptr<function, u32>,
    sm: ptr<function, vec2<f32>>,
    v_acc: ptr<function, vec4<f32>>,
) {
    let d_in_sb = tid & 63u;
    let scale_shift = select(16u, 0u, (d_in_sb & 32u) != 0u);
    let w_in_sb = 1u + (d_in_sb >> 3u);
    let nib_shift = (d_in_sb & 7u) * 4u;
    let sb_step = (WORKGROUP_SIZE >> 6u) * WHT_KV4_WORDS_PER_SUPERBLOCK;
    let sb0 = (tid >> 6u) * WHT_KV4_WORDS_PER_SUPERBLOCK;
    let sb1 = sb0 + sb_step;
    let sb2 = sb0 + 2u * sb_step;
    let sb3 = sb0 + 3u * sb_step;
    let has0 = tid < head_dim;
    let has1 = tid + WORKGROUP_SIZE < head_dim;
    let has2 = tid + 2u * WORKGROUP_SIZE < head_dim;
    let has3 = tid + 3u * WORKGROUP_SIZE < head_dim;

    for (var t = t_begin; t < t_end; t = t + 1u) {
        let slot = wht_token_slot(t, params.cap_tokens);
        let tok_off = slot * words_per_token + kv_head_off;
        // Issue K and V superblock word loads back-to-back before `sh_gauss4` LDS lookups
        // so both DRAM round-trips overlap in flight with `wht_reduce_sum` + online softmax.
        var ks0 = 0u;
        var kp0 = 0u;
        var vs0 = 0u;
        var vp0 = 0u;
        var ks1 = 0u;
        var kp1 = 0u;
        var vs1 = 0u;
        var vp1 = 0u;
        var ks2 = 0u;
        var kp2 = 0u;
        var vs2 = 0u;
        var vp2 = 0u;
        var ks3 = 0u;
        var kp3 = 0u;
        var vs3 = 0u;
        var vp3 = 0u;
        if (has0) {
            let b0 = tok_off + sb0;
            ks0 = in_k_words[b0];
            kp0 = in_k_words[b0 + w_in_sb];
            vs0 = in_v_words[b0];
            vp0 = in_v_words[b0 + w_in_sb];
        }
        if (has1) {
            let b1 = tok_off + sb1;
            ks1 = in_k_words[b1];
            kp1 = in_k_words[b1 + w_in_sb];
            vs1 = in_v_words[b1];
            vp1 = in_v_words[b1 + w_in_sb];
        }
        if (has2) {
            let b2 = tok_off + sb2;
            ks2 = in_k_words[b2];
            kp2 = in_k_words[b2 + w_in_sb];
            vs2 = in_v_words[b2];
            vp2 = in_v_words[b2 + w_in_sb];
        }
        if (has3) {
            let b3 = tok_off + sb3;
            ks3 = in_k_words[b3];
            kp3 = in_k_words[b3 + w_in_sb];
            vs3 = in_v_words[b3];
            vp3 = in_v_words[b3 + w_in_sb];
        }
        var part = 0.0;
        if (has0) {
            part = part + q_rot.x * wht_decode_lane_sh(ks0, kp0, scale_shift, nib_shift);
        }
        if (has1) {
            part = part + q_rot.y * wht_decode_lane_sh(ks1, kp1, scale_shift, nib_shift);
        }
        if (has2) {
            part = part + q_rot.z * wht_decode_lane_sh(ks2, kp2, scale_shift, nib_shift);
        }
        if (has3) {
            part = part + q_rot.w * wht_decode_lane_sh(ks3, kp3, scale_shift, nib_shift);
        }
//!if SUBGROUP
        let dot_rot = wht_reduce_sum(part, tid, lane_id, sg_size, red_parity);
//!else
        let dot_rot = wht_reduce_sum(part, tid, red_parity);
//!endif
        let score = wht_apply_softcap((dot_rot + key_bias) * params.scale, params.softcap);
        let ab = wht_softmax_step(score, sm);
        var cur = (*v_acc) * ab.x;
        let b = ab.y;
        if (has0) {
            cur.x = cur.x + b * wht_decode_lane_sh(vs0, vp0, scale_shift, nib_shift);
        }
        if (has1) {
            cur.y = cur.y + b * wht_decode_lane_sh(vs1, vp1, scale_shift, nib_shift);
        }
        if (has2) {
            cur.z = cur.z + b * wht_decode_lane_sh(vs2, vp2, scale_shift, nib_shift);
        }
        if (has3) {
            cur.w = cur.w + b * wht_decode_lane_sh(vs3, vp3, scale_shift, nib_shift);
        }
        *v_acc = cur;
    }
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn gqa_decode_wht_kv4_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32, @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    let head = wid.x;
    let tid = lid.x;
    let head_dim = params.head_dim;
    if (head >= params.num_heads
        || params.num_kv_heads == 0u
        || head_dim == 0u
        || head_dim > GQA_WHT_MAX_HEAD_DIM
        || head_dim > GQA_WHT_SH_DIM
        || (head_dim % WHT_BLOCK) != 0u) {
        return;
    }

    if (tid < WHT_GAUSS4_LUT_LEN) {
        sh_gauss4[tid] = decode_gauss4(tid);
    }

    let kv_head = head / (params.num_heads / params.num_kv_heads);
    let q_base = head * head_dim;
    let mu_base = kv_head * head_dim;
    let use_dc = (params.flags & WHT_ATTN_FLAG_USE_DC_MEAN) != 0u;
    let has_sink = (params.flags & WHT_ATTN_FLAG_HAS_SINK) != 0u;
    let has_head_sinks = (params.flags & WHT_ATTN_FLAG_HAS_HEAD_SINKS) != 0u;
    let has_any_sink = has_sink || has_head_sinks;
    let fold_dc_into_sink = has_any_sink && params.softcap <= 0.0;
    var red_parity: u32 = 0u;

    var q_dot_mu = 0.0;
    if (use_dc) {
        var mu_part = 0.0;
        for (var d_base = 0u; d_base < head_dim; d_base = d_base + WORKGROUP_SIZE) {
            let d = d_base + tid;
            if (d < head_dim) {
                mu_part = mu_part + in_q[q_base + d] * dc_mean[mu_base + d];
            }
        }
//!if SUBGROUP
        q_dot_mu = wht_reduce_sum(mu_part, tid, lane_id, sg_size, &red_parity);
//!else
        q_dot_mu = wht_reduce_sum(mu_part, tid, &red_parity);
//!endif
    }
    let key_bias = select(q_dot_mu, 0.0, fold_dc_into_sink);

    let num_blocks = head_dim / WHT_BLOCK;
//!if SUBGROUP
    wht_rotate_q_blocks(q_base, num_blocks, tid, lane_id, sg_size);
//!else
    wht_rotate_q_blocks(q_base, num_blocks, tid);
//!endif

    let q_rot = vec4<f32>(
        select(0.0, sh_q_rot[min(tid, GQA_WHT_SH_DIM - 1u)], tid < head_dim),
        select(0.0, sh_q_rot[min(tid + WORKGROUP_SIZE, GQA_WHT_SH_DIM - 1u)], tid + WORKGROUP_SIZE < head_dim),
        select(0.0, sh_q_rot[min(tid + 2u * WORKGROUP_SIZE, GQA_WHT_SH_DIM - 1u)], tid + 2u * WORKGROUP_SIZE < head_dim),
        select(0.0, sh_q_rot[min(tid + 3u * WORKGROUP_SIZE, GQA_WHT_SH_DIM - 1u)], tid + 3u * WORKGROUP_SIZE < head_dim),
    );

//!if INDIRECT_POS
    let raw_seq = step_words[1u];
    let active_seq_len = select(raw_seq, min(raw_seq, params.cap_tokens), params.cap_tokens > 0u);
//!else
    let active_seq_len = params.seq_len;
//!endif
    let win_start = wht_window_start(params.sliding_window, active_seq_len);
    let words_per_head = (head_dim / WHT_KV4_SUPERBLOCK_ELEMS) * WHT_KV4_WORDS_PER_SUPERBLOCK;
    let words_per_token = params.num_kv_heads * words_per_head;
    let kv_head_off = kv_head * words_per_head;
    var sm = vec2<f32>(WHT_ATTN_NEG_INF, 0.0);
    var v_acc = vec4<f32>(0.0);

//!if SPARSE_PAGED
    let anchor_end = min(params.anchor_tokens, active_seq_len);
    let raw_recent = select(0u, active_seq_len - params.recent_window, active_seq_len > params.recent_window);
    let recent_start = max(anchor_end, raw_recent);

//!if SUBGROUP
    gqa_attend_range(win_start, anchor_end, words_per_token, kv_head_off, head_dim, key_bias, q_rot, tid, lane_id, sg_size, &red_parity, &sm, &v_acc);
//!else
    gqa_attend_range(win_start, anchor_end, words_per_token, kv_head_off, head_dim, key_bias, q_rot, tid, &red_parity, &sm, &v_acc);
//!endif

    let page_sz = max(params.page_tokens, 1u);
    let total_far_pages = (recent_start - anchor_end + page_sz - 1u) / page_sz;
    let sel_base = kv_head * params.selected_pages_stride;
    let sel_count = params.num_selected_pages;

//!if USE_CENTROIDS
    let bf16_w = (head_dim + 1u) >> 1u;
    let rec_w = 1u + 2u * bf16_w;
    var sel_cursor: u32 = 0u;
    for (var p = 0u; p < total_far_pages; p = p + 1u) {
        loop {
            if (sel_cursor >= sel_count || selected_pages[sel_base + sel_cursor] >= p) {
                break;
            }
            sel_cursor = sel_cursor + 1u;
        }
        var is_sel = false;
        if (sel_cursor < sel_count) {
            is_sel = selected_pages[sel_base + sel_cursor] == p;
        }
        let raw_p_start = anchor_end + p * page_sz;
        let p_end = min(raw_p_start + page_sz, recent_start);
        if (is_sel) {
//!if SUBGROUP
            gqa_attend_range(max(raw_p_start, win_start), p_end, words_per_token, kv_head_off, head_dim, key_bias, q_rot, tid, lane_id, sg_size, &red_parity, &sm, &v_acc);
//!else
            gqa_attend_range(max(raw_p_start, win_start), p_end, words_per_token, kv_head_off, head_dim, key_bias, q_rot, tid, &red_parity, &sm, &v_acc);
//!endif
        } else if (p_end > win_start && p < params.num_far_pages) {
            let c_base = (p * params.num_kv_heads + kv_head) * rec_w;
            let c_len = page_centroids[c_base];
            if (c_len > 0u) {
                let kc_base = c_base + 1u;
                let vc_base = kc_base + bf16_w;
                let d1 = tid + WORKGROUP_SIZE;
                let d2 = tid + 2u * WORKGROUP_SIZE;
                let d3 = tid + 3u * WORKGROUP_SIZE;
                var c_part = 0.0;
                if (tid < head_dim) {
                    c_part = c_part + q_rot.x * wht_unpack_bf16(page_centroids[kc_base + (tid >> 1u)], tid);
                }
                if (d1 < head_dim) {
                    c_part = c_part + q_rot.y * wht_unpack_bf16(page_centroids[kc_base + (d1 >> 1u)], d1);
                }
                if (d2 < head_dim) {
                    c_part = c_part + q_rot.z * wht_unpack_bf16(page_centroids[kc_base + (d2 >> 1u)], d2);
                }
                if (d3 < head_dim) {
                    c_part = c_part + q_rot.w * wht_unpack_bf16(page_centroids[kc_base + (d3 >> 1u)], d3);
                }
//!if SUBGROUP
                let c_dot = wht_reduce_sum(c_part, tid, lane_id, sg_size, &red_parity);
//!else
                let c_dot = wht_reduce_sum(c_part, tid, &red_parity);
//!endif
                let c_score = wht_apply_softcap((c_dot + key_bias) * params.scale, params.softcap) + log(f32(c_len));
                let ab = wht_softmax_step(c_score, &sm);
                var cur = v_acc * ab.x;
                let b = ab.y;
                if (tid < head_dim) {
                    cur.x = cur.x + b * wht_unpack_bf16(page_centroids[vc_base + (tid >> 1u)], tid);
                }
                if (d1 < head_dim) {
                    cur.y = cur.y + b * wht_unpack_bf16(page_centroids[vc_base + (d1 >> 1u)], d1);
                }
                if (d2 < head_dim) {
                    cur.z = cur.z + b * wht_unpack_bf16(page_centroids[vc_base + (d2 >> 1u)], d2);
                }
                if (d3 < head_dim) {
                    cur.w = cur.w + b * wht_unpack_bf16(page_centroids[vc_base + (d3 >> 1u)], d3);
                }
                v_acc = cur;
            }
        }
    }
//!else
    var prev_page: u32 = WHT_INVALID_PAGE;
    for (var si = 0u; si < sel_count; si = si + 1u) {
        let p = selected_pages[sel_base + si];
        if (p < total_far_pages && p != prev_page) {
            prev_page = p;
            let raw_p_start = anchor_end + p * page_sz;
//!if SUBGROUP
            gqa_attend_range(max(raw_p_start, win_start), min(raw_p_start + page_sz, recent_start), words_per_token, kv_head_off, head_dim, key_bias, q_rot, tid, lane_id, sg_size, &red_parity, &sm, &v_acc);
//!else
            gqa_attend_range(max(raw_p_start, win_start), min(raw_p_start + page_sz, recent_start), words_per_token, kv_head_off, head_dim, key_bias, q_rot, tid, &red_parity, &sm, &v_acc);
//!endif
        }
    }
//!endif

//!if SUBGROUP
    gqa_attend_range(max(recent_start, win_start), active_seq_len, words_per_token, kv_head_off, head_dim, key_bias, q_rot, tid, lane_id, sg_size, &red_parity, &sm, &v_acc);
//!else
    gqa_attend_range(max(recent_start, win_start), active_seq_len, words_per_token, kv_head_off, head_dim, key_bias, q_rot, tid, &red_parity, &sm, &v_acc);
//!endif
//!else
//!if SUBGROUP
    gqa_attend_range(win_start, active_seq_len, words_per_token, kv_head_off, head_dim, key_bias, q_rot, tid, lane_id, sg_size, &red_parity, &sm, &v_acc);
//!else
    gqa_attend_range(win_start, active_seq_len, words_per_token, kv_head_off, head_dim, key_bias, q_rot, tid, &red_parity, &sm, &v_acc);
//!endif
//!endif

    if (has_any_sink) {
        var raw_sink = params.sink_logit;
        if (has_head_sinks) {
            let sink_off = select(0u, params.num_kv_heads * head_dim, use_dc) + head;
            raw_sink = dc_mean[sink_off];
        }
        let sink_eff = select(raw_sink, raw_sink - q_dot_mu * params.scale, fold_dc_into_sink);
        let ab = wht_softmax_step(sink_eff, &sm);
        v_acc = v_acc * ab.x;
    }

    let scaled = v_acc * select(0.0, 1.0 / sm.y, sm.y > 0.0);
    if (tid < head_dim) { sh_q_rot[tid] = scaled.x; }
    if (tid + WORKGROUP_SIZE < head_dim) { sh_q_rot[tid + WORKGROUP_SIZE] = scaled.y; }
    if (tid + 2u * WORKGROUP_SIZE < head_dim) { sh_q_rot[tid + 2u * WORKGROUP_SIZE] = scaled.z; }
    if (tid + 3u * WORKGROUP_SIZE < head_dim) { sh_q_rot[tid + 3u * WORKGROUP_SIZE] = scaled.w; }
    workgroupBarrier();

    for (var b = 0u; b < num_blocks; b = b + 1u) {
        let b_off = b * WHT_BLOCK;
        if (tid < WHT_BLOCK) { sh_wht[tid] = sh_q_rot[b_off + tid]; }
        workgroupBarrier();
//!if SUBGROUP
        wht_unrotate_sh(tid, lane_id, sg_size);
//!else
        wht_unrotate_sh(tid);
//!endif
        if (tid < WHT_BLOCK) { out_attn[q_base + b_off + tid] = sh_wht[tid]; }
        workgroupBarrier();
    }
}

//!else

const MLA_LATENT_KV4_WORDS: u32 = (KV_LORA_RANK / WHT_KV4_SUPERBLOCK_ELEMS) * WHT_KV4_WORDS_PER_SUPERBLOCK;
const MLA_ROPE_BF16_WORDS: u32 = (QK_ROPE_DIM + 1u) >> 1u;
const MLA_TOKEN_STRIDE_WORDS: u32 = MLA_LATENT_KV4_WORDS + MLA_ROPE_BF16_WORDS;
const MLA_Q4_WORDS_PER_ROW: u32 = KV_LORA_RANK >> 3u;
const MLA_Q4_GROUPS_PER_ROW: u32 = KV_LORA_RANK >> 6u;

/// 64-byte (4 x 16-byte) uniform-aligned push constants matching `MlaWhtKv4Params`.
struct MlaWhtKv4Params {
    seq_len: u32,
    num_heads: u32,
    qk_nope_dim: u32,
    v_head_dim: u32,
    scale: f32,
    softcap: f32,
    sliding_window: u32,
    flags: u32,
    sink_logit: f32,
    cap_tokens: u32,
    anchor_tokens: u32,
    recent_window: u32,
    page_tokens: u32,
    num_selected_pages: u32,
    selected_pages_stride: u32,
    _pad0: u32,
}

var<push_constant> params: MlaWhtKv4Params;

@group(0) @binding(0) var<storage, read> in_q: array<f32>;
@group(0) @binding(1) var<storage, read> kv_latent_words: array<u32>;
@group(0) @binding(2) var<storage, read> dc_mean: array<f32>;
//!if USE_Q4_KVB
@group(0) @binding(3) var<storage, read> kv_b_wq: array<u32>;
@group(0) @binding(4) var<storage, read> kv_b_packed_sb: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_attn: array<f32>;
//!if SPARSE_PAGED && INDIRECT_POS
@group(0) @binding(6) var<storage, read> selected_pages: array<u32>;
@group(0) @binding(7) var<storage, read> step_words: array<u32>;
//!endif
//!if SPARSE_PAGED && !INDIRECT_POS
@group(0) @binding(6) var<storage, read> selected_pages: array<u32>;
//!endif
//!if !SPARSE_PAGED && INDIRECT_POS
@group(0) @binding(6) var<storage, read> step_words: array<u32>;
//!endif
//!else
@group(0) @binding(3) var<storage, read> kv_b_proj: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_attn: array<f32>;
//!if SPARSE_PAGED && INDIRECT_POS
@group(0) @binding(5) var<storage, read> selected_pages: array<u32>;
@group(0) @binding(6) var<storage, read> step_words: array<u32>;
//!endif
//!if SPARSE_PAGED && !INDIRECT_POS
@group(0) @binding(5) var<storage, read> selected_pages: array<u32>;
//!endif
//!if !SPARSE_PAGED && INDIRECT_POS
@group(0) @binding(5) var<storage, read> step_words: array<u32>;
//!endif
//!endif

// Shared absorbed query & weighted-latent scratch (reused across stages; <= 3,904 B total at 512/64).
var<workgroup> sh_qc: array<f32, KV_LORA_RANK>;
var<workgroup> sh_q_rope: array<f32, QK_ROPE_DIM>;

fn mla_attend_range(
    t_begin: u32,
    t_end: u32,
    key_bias: f32,
    qc4: vec4<f32>,
    q_rope_reg: f32,
    tid: u32,
//!if SUBGROUP
    lane_id: u32,
    sg_size: u32,
//!endif
    red_parity: ptr<function, u32>,
    sm: ptr<function, vec2<f32>>,
    c_acc: ptr<function, vec4<f32>>,
) {
    let d_in_sb = tid & 63u;
    let scale_shift = select(16u, 0u, (d_in_sb & 32u) != 0u);
    let w_in_sb = 1u + (d_in_sb >> 3u);
    let nib_shift = (d_in_sb & 7u) * 4u;
    let sb_step = (WORKGROUP_SIZE >> 6u) * WHT_KV4_WORDS_PER_SUPERBLOCK;
    let sb0 = (tid >> 6u) * WHT_KV4_WORDS_PER_SUPERBLOCK;
    let sb1 = sb0 + sb_step;
    let sb2 = sb0 + 2u * sb_step;
    let sb3 = sb0 + 3u * sb_step;
    let has0 = tid < KV_LORA_RANK;
    let has1 = tid + WORKGROUP_SIZE < KV_LORA_RANK;
    let has2 = tid + 2u * WORKGROUP_SIZE < KV_LORA_RANK;
    let has3 = tid + 3u * WORKGROUP_SIZE < KV_LORA_RANK;
    let has_rope = tid < QK_ROPE_DIM;
    let rope_w_off = MLA_LATENT_KV4_WORDS + (tid >> 1u);
    let rope_shift = select(16u, 0u, (tid & 1u) != 0u);

    for (var t = t_begin; t < t_end; t = t + 1u) {
        let slot = wht_token_slot(t, params.cap_tokens);
        let tok_base = slot * MLA_TOKEN_STRIDE_WORDS;
        // Issue all latent + RoPE global loads before `sh_gauss4` LDS lookups to avoid serializing
        // VRAM round-trips when the KV cache exceeds L3/Infinity Cache.
        var s0 = 0u;
        var p0 = 0u;
        var s1 = 0u;
        var p1 = 0u;
        var s2 = 0u;
        var p2 = 0u;
        var s3 = 0u;
        var p3 = 0u;
        var rw = 0u;
        if (has0) {
            let b0 = tok_base + sb0;
            s0 = kv_latent_words[b0];
            p0 = kv_latent_words[b0 + w_in_sb];
        }
        if (has1) {
            let b1 = tok_base + sb1;
            s1 = kv_latent_words[b1];
            p1 = kv_latent_words[b1 + w_in_sb];
        }
        if (has2) {
            let b2 = tok_base + sb2;
            s2 = kv_latent_words[b2];
            p2 = kv_latent_words[b2 + w_in_sb];
        }
        if (has3) {
            let b3 = tok_base + sb3;
            s3 = kv_latent_words[b3];
            p3 = kv_latent_words[b3 + w_in_sb];
        }
        if (QK_ROPE_DIM <= WORKGROUP_SIZE && has_rope) {
            rw = kv_latent_words[tok_base + rope_w_off];
        }
        var kv4 = vec4<f32>(0.0);
        if (has0) {
            kv4.x = wht_decode_lane_sh(s0, p0, scale_shift, nib_shift);
        }
        if (has1) {
            kv4.y = wht_decode_lane_sh(s1, p1, scale_shift, nib_shift);
        }
        if (has2) {
            kv4.z = wht_decode_lane_sh(s2, p2, scale_shift, nib_shift);
        }
        if (has3) {
            kv4.w = wht_decode_lane_sh(s3, p3, scale_shift, nib_shift);
        }
        var part = dot(qc4, kv4);
        if (QK_ROPE_DIM <= WORKGROUP_SIZE) {
            if (has_rope) {
                part = part + q_rope_reg * bitcast<f32>((rw << rope_shift) & 0xFFFF0000u);
            }
        } else {
            let rope_base = tok_base + MLA_LATENT_KV4_WORDS;
            for (var r_base = 0u; r_base < QK_ROPE_DIM; r_base = r_base + WORKGROUP_SIZE) {
                let r = r_base + tid;
                if (r < QK_ROPE_DIM) {
                    part = part + sh_q_rope[r] * wht_unpack_bf16(kv_latent_words[rope_base + (r >> 1u)], r);
                }
            }
        }
//!if SUBGROUP
        let dot_val = wht_reduce_sum(part, tid, lane_id, sg_size, red_parity);
//!else
        let dot_val = wht_reduce_sum(part, tid, red_parity);
//!endif
        let score = wht_apply_softcap((dot_val + key_bias) * params.scale, params.softcap);
        let ab = wht_softmax_step(score, sm);
        *c_acc = (*c_acc) * ab.x + ab.y * kv4;
    }
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn mla_decode_wht_kv4_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32, @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    if (wid.x >= params.num_heads) {
        return;
    }
    let head = wid.x;
    let tid = lid.x;

    if (tid < WHT_GAUSS4_LUT_LEN) {
        sh_gauss4[tid] = decode_gauss4(tid);
    }

    let nope_dim = params.qk_nope_dim;
    let v_dim = params.v_head_dim;
    let q_base = head * (nope_dim + QK_ROPE_DIM);
    let head_proj_base = head * (nope_dim + v_dim);
    let use_dc = (params.flags & WHT_ATTN_FLAG_USE_DC_MEAN) != 0u;
    let has_sink = (params.flags & WHT_ATTN_FLAG_HAS_SINK) != 0u;
    let fold_dc_into_sink = has_sink && params.softcap <= 0.0;

    var q_rope_reg = 0.0;
    if (tid < QK_ROPE_DIM) {
        q_rope_reg = in_q[q_base + nope_dim + tid];
    }
    if (QK_ROPE_DIM > WORKGROUP_SIZE) {
        for (var r_base = 0u; r_base < QK_ROPE_DIM; r_base = r_base + WORKGROUP_SIZE) {
            let r = r_base + tid;
            if (r < QK_ROPE_DIM) {
                sh_q_rope[r] = in_q[q_base + nope_dim + r];
            }
        }
    }

//!if USE_Q4_KVB
    for (var w_base = 0u; w_base < MLA_Q4_WORDS_PER_ROW; w_base = w_base + WORKGROUP_SIZE) {
        let w = w_base + tid;
        if (w < MLA_Q4_WORDS_PER_ROW) {
            let g = w >> 3u;
            var lo = vec4<f32>(0.0);
            var hi = vec4<f32>(0.0);
            for (var i = 0u; i < nope_dim; i = i + 1u) {
                let qv = in_q[q_base + i];
                let row = head_proj_base + i;
                let packed = kv_b_wq[row * MLA_Q4_WORDS_PER_ROW + w];
                let sb = kv_b_packed_sb[row * MLA_Q4_GROUPS_PER_ROW + g];
                let s = qv * bitcast<f32>(sb << 16u);
                let bv = vec4<f32>(qv * bitcast<f32>(sb & 0xFFFF0000u));
                lo = lo + s * vec4<f32>(
                    f32(packed & 0x0Fu),
                    f32((packed >> 4u) & 0x0Fu),
                    f32((packed >> 8u) & 0x0Fu),
                    f32((packed >> 12u) & 0x0Fu),
                ) + bv;
                hi = hi + s * vec4<f32>(
                    f32((packed >> 16u) & 0x0Fu),
                    f32((packed >> 20u) & 0x0Fu),
                    f32((packed >> 24u) & 0x0Fu),
                    f32((packed >> 28u) & 0x0Fu),
                ) + bv;
            }
            let col = w * 8u;
            sh_qc[col + 0u] = lo.x;
            sh_qc[col + 1u] = lo.y;
            sh_qc[col + 2u] = lo.z;
            sh_qc[col + 3u] = lo.w;
            sh_qc[col + 4u] = hi.x;
            sh_qc[col + 5u] = hi.y;
            sh_qc[col + 6u] = hi.z;
            sh_qc[col + 7u] = hi.w;
        }
    }
//!else
    for (var j_base = 0u; j_base < KV_LORA_RANK; j_base = j_base + WORKGROUP_SIZE) {
        let j = j_base + tid;
        if (j < KV_LORA_RANK) {
            var sum = 0.0;
            let col_base = head_proj_base * KV_LORA_RANK + j;
            for (var i = 0u; i < nope_dim; i = i + 1u) {
                sum = sum + in_q[q_base + i] * kv_b_proj[col_base + i * KV_LORA_RANK];
            }
            sh_qc[j] = sum;
        }
    }
//!endif
    workgroupBarrier();

    var red_parity: u32 = 0u;
    var qc_dot_mu = 0.0;
    if (use_dc) {
        var mu_part = 0.0;
        for (var j_base = 0u; j_base < KV_LORA_RANK; j_base = j_base + WORKGROUP_SIZE) {
            let j = j_base + tid;
            if (j < KV_LORA_RANK) {
                mu_part = mu_part + sh_qc[j] * dc_mean[j];
            }
        }
//!if SUBGROUP
        qc_dot_mu = wht_reduce_sum(mu_part, tid, lane_id, sg_size, &red_parity);
//!else
        qc_dot_mu = wht_reduce_sum(mu_part, tid, &red_parity);
//!endif
    }
    let key_bias = select(qc_dot_mu, 0.0, fold_dc_into_sink);

    let num_blocks = KV_LORA_RANK / WHT_BLOCK;
    for (var b = 0u; b < num_blocks; b = b + 1u) {
        let b_off = b * WHT_BLOCK;
        if (tid < WHT_BLOCK) { sh_wht[tid] = sh_qc[b_off + tid]; }
        workgroupBarrier();
//!if SUBGROUP
        wht_rotate_sh(tid, lane_id, sg_size);
//!else
        wht_rotate_sh(tid);
//!endif
        if (tid < WHT_BLOCK) { sh_qc[b_off + tid] = sh_wht[tid]; }
        workgroupBarrier();
    }

    let qc4 = vec4<f32>(
        select(0.0, sh_qc[min(tid, KV_LORA_RANK - 1u)], tid < KV_LORA_RANK),
        select(0.0, sh_qc[min(tid + WORKGROUP_SIZE, KV_LORA_RANK - 1u)], tid + WORKGROUP_SIZE < KV_LORA_RANK),
        select(0.0, sh_qc[min(tid + 2u * WORKGROUP_SIZE, KV_LORA_RANK - 1u)], tid + 2u * WORKGROUP_SIZE < KV_LORA_RANK),
        select(0.0, sh_qc[min(tid + 3u * WORKGROUP_SIZE, KV_LORA_RANK - 1u)], tid + 3u * WORKGROUP_SIZE < KV_LORA_RANK),
    );

//!if INDIRECT_POS
    let raw_seq = step_words[1u];
    let active_seq_len = select(raw_seq, min(raw_seq, params.cap_tokens), params.cap_tokens > 0u);
//!else
    let active_seq_len = params.seq_len;
//!endif
    let win_start = wht_window_start(params.sliding_window, active_seq_len);
    var sm = vec2<f32>(WHT_ATTN_NEG_INF, 0.0);
    var c_acc = vec4<f32>(0.0);

//!if SPARSE_PAGED
    let anchor_end = min(params.anchor_tokens, active_seq_len);
    let raw_recent = select(0u, active_seq_len - params.recent_window, active_seq_len > params.recent_window);
    let recent_start = max(anchor_end, raw_recent);
//!if SUBGROUP
    mla_attend_range(win_start, anchor_end, key_bias, qc4, q_rope_reg, tid, lane_id, sg_size, &red_parity, &sm, &c_acc);
//!else
    mla_attend_range(win_start, anchor_end, key_bias, qc4, q_rope_reg, tid, &red_parity, &sm, &c_acc);
//!endif
    let page_sz = max(params.page_tokens, 1u);
    let total_far_pages = (recent_start - anchor_end + page_sz - 1u) / page_sz;
    var prev_page: u32 = WHT_INVALID_PAGE;
    for (var si = 0u; si < params.num_selected_pages; si = si + 1u) {
        let p = selected_pages[si];
        if (p < total_far_pages && p != prev_page) {
            prev_page = p;
            let raw_p_start = anchor_end + p * page_sz;
//!if SUBGROUP
            mla_attend_range(max(raw_p_start, win_start), min(raw_p_start + page_sz, recent_start), key_bias, qc4, q_rope_reg, tid, lane_id, sg_size, &red_parity, &sm, &c_acc);
//!else
            mla_attend_range(max(raw_p_start, win_start), min(raw_p_start + page_sz, recent_start), key_bias, qc4, q_rope_reg, tid, &red_parity, &sm, &c_acc);
//!endif
        }
    }
//!if SUBGROUP
    mla_attend_range(max(recent_start, win_start), active_seq_len, key_bias, qc4, q_rope_reg, tid, lane_id, sg_size, &red_parity, &sm, &c_acc);
//!else
    mla_attend_range(max(recent_start, win_start), active_seq_len, key_bias, qc4, q_rope_reg, tid, &red_parity, &sm, &c_acc);
//!endif
//!else
//!if SUBGROUP
    mla_attend_range(win_start, active_seq_len, key_bias, qc4, q_rope_reg, tid, lane_id, sg_size, &red_parity, &sm, &c_acc);
//!else
    mla_attend_range(win_start, active_seq_len, key_bias, qc4, q_rope_reg, tid, &red_parity, &sm, &c_acc);
//!endif
//!endif

    var sink_exp = 0.0;
    if (has_sink) {
        let sink_eff = select(params.sink_logit, params.sink_logit - qc_dot_mu * params.scale, fold_dc_into_sink);
        let ab = wht_softmax_step(sink_eff, &sm);
        c_acc = c_acc * ab.x;
        sink_exp = ab.y;
    }

    let total_sum = sm.y;
    let inv_sum = select(0.0, 1.0 / total_sum, total_sum > 0.0);
    let attn_mass = select(0.0, max((total_sum - sink_exp) * inv_sum, 0.0), total_sum > 0.0);
    let c_norm = c_acc * inv_sum;

    if (tid < KV_LORA_RANK) { sh_qc[tid] = c_norm.x; }
    if (tid + WORKGROUP_SIZE < KV_LORA_RANK) { sh_qc[tid + WORKGROUP_SIZE] = c_norm.y; }
    if (tid + 2u * WORKGROUP_SIZE < KV_LORA_RANK) { sh_qc[tid + 2u * WORKGROUP_SIZE] = c_norm.z; }
    if (tid + 3u * WORKGROUP_SIZE < KV_LORA_RANK) { sh_qc[tid + 3u * WORKGROUP_SIZE] = c_norm.w; }
    workgroupBarrier();

    for (var b = 0u; b < num_blocks; b = b + 1u) {
        let b_off = b * WHT_BLOCK;
        if (tid < WHT_BLOCK) { sh_wht[tid] = sh_qc[b_off + tid]; }
        workgroupBarrier();
//!if SUBGROUP
        wht_unrotate_sh(tid, lane_id, sg_size);
//!else
        wht_unrotate_sh(tid);
//!endif
        if (tid < WHT_BLOCK) {
            let idx = b_off + tid;
            sh_qc[idx] = sh_wht[tid] + select(0.0, attn_mass * dc_mean[idx], use_dc);
        }
        workgroupBarrier();
    }

    let out_base = head * v_dim;
    let v_proj_base = head_proj_base + nope_dim;
//!if USE_Q4_KVB
    for (var d_base = 0u; d_base < v_dim; d_base = d_base + WORKGROUP_SIZE) {
        let d = d_base + tid;
        let d_safe = min(d, max(v_dim, 1u) - 1u);
        let row = v_proj_base + d_safe;
        var sum = 0.0;
        for (var w = 0u; w < MLA_Q4_WORDS_PER_ROW; w = w + 1u) {
            let packed = kv_b_wq[row * MLA_Q4_WORDS_PER_ROW + w];
            let sb = kv_b_packed_sb[row * MLA_Q4_GROUPS_PER_ROW + (w >> 3u)];
            let sc = bitcast<f32>(sb << 16u);
            let bi = bitcast<f32>(sb & 0xFFFF0000u);
            let col = w * 8u;
            let lo = vec4<f32>(sh_qc[col], sh_qc[col + 1u], sh_qc[col + 2u], sh_qc[col + 3u]);
            let hi = vec4<f32>(sh_qc[col + 4u], sh_qc[col + 5u], sh_qc[col + 6u], sh_qc[col + 7u]);
            let qlo = vec4<f32>(
                f32(packed & 0x0Fu),
                f32((packed >> 4u) & 0x0Fu),
                f32((packed >> 8u) & 0x0Fu),
                f32((packed >> 12u) & 0x0Fu),
            );
            let qhi = vec4<f32>(
                f32((packed >> 16u) & 0x0Fu),
                f32((packed >> 20u) & 0x0Fu),
                f32((packed >> 24u) & 0x0Fu),
                f32((packed >> 28u) & 0x0Fu),
            );
            let x_sum = dot(lo, vec4<f32>(1.0)) + dot(hi, vec4<f32>(1.0));
            sum = sum + sc * (dot(lo, qlo) + dot(hi, qhi)) + bi * x_sum;
        }
        if (d < v_dim) {
            out_attn[out_base + d] = sum;
        }
    }
//!else
    for (var d_base = 0u; d_base < v_dim; d_base = d_base + WORKGROUP_SIZE) {
        let d = d_base + tid;
        let d_safe = min(d, max(v_dim, 1u) - 1u);
        let row_off = (v_proj_base + d_safe) * KV_LORA_RANK;
        var sum = 0.0;
        for (var j = 0u; j < KV_LORA_RANK; j = j + 1u) {
            sum = sum + sh_qc[j] * kv_b_proj[row_off + j];
        }
        if (d < v_dim) {
            out_attn[out_base + d] = sum;
        }
    }
//!endif
}

//!endif
