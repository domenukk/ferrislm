/*! ---
name: wht_page_score
description: "Training-free WHT-2bit far-page max-dot scoring and deterministic Top-K page selection (Track L197)."
params:
  - WORKGROUP_SIZE = u32
  - WHT_BLOCK = u32
  - SUBGROUP = bool
  - IS_TOPK = bool := false
  - INDIRECT_POS = bool := false
test-matrix:
  - { WORKGROUP_SIZE: 64, WHT_BLOCK: 128, SUBGROUP: false, IS_TOPK: true }
  - { WORKGROUP_SIZE: 64, WHT_BLOCK: 128, SUBGROUP: true, IS_TOPK: true }
  - { WORKGROUP_SIZE: 64, WHT_BLOCK: 128, SUBGROUP: true, IS_TOPK: true, INDIRECT_POS: true }
  - { WORKGROUP_SIZE: 128, WHT_BLOCK: 128, SUBGROUP: false, IS_TOPK: false }
  - { WORKGROUP_SIZE: 128, WHT_BLOCK: 128, SUBGROUP: true, IS_TOPK: false }
  - { WORKGROUP_SIZE: 128, WHT_BLOCK: 128, SUBGROUP: true, IS_TOPK: false, INDIRECT_POS: true }
  - { WORKGROUP_SIZE: 64, WHT_BLOCK: 64, SUBGROUP: false, IS_TOPK: false }
  - { WORKGROUP_SIZE: 64, WHT_BLOCK: 64, SUBGROUP: true, IS_TOPK: false, INDIRECT_POS: true }
--- */

//!if SUBGROUP
enable subgroups;
//!endif

const WHT_PAGE_NEG_INF: f32 = -1.0e30;
const WHT_PAGE_INVALID: u32 = 0xFFFFFFFFu;
const WHT_PAGE_FLAG_Q_PREROTATED: u32 = 1u;

fn wht_compute_far_pages(seq_len: u32, anchor: u32, recent: u32, page_tokens: u32) -> u32 {
    if (page_tokens == 0u) {
        return seq_len;
    }
    let after_recent = select(0u, seq_len - recent, seq_len > recent);
    let far_tokens = select(0u, after_recent - anchor, after_recent > anchor);
    if (far_tokens == 0u) {
        return 0u;
    }
    return (far_tokens + page_tokens - 1u) / page_tokens;
}

//!if IS_TOPK

/// 32-byte (2 x 16-byte) uniform-aligned push constants matching `WhtPageTopkParams`.
struct WhtPageTopkParams {
    seq_len: u32,
    num_kv_groups: u32,
    top_k: u32,
    score_stride: u32,
    out_stride: u32,
    anchor_tokens: u32,
    recent_window: u32,
    page_tokens: u32,
}

var<push_constant> params: WhtPageTopkParams;

@group(0) @binding(0) var<storage, read> in_page_scores: array<f32>;
@group(0) @binding(1) var<storage, read_write> out_selected_pages: array<u32>;
//!if INDIRECT_POS
@group(0) @binding(2) var<storage, read> step_words: array<u32>;
//!endif

const TOPK_RADIX_BINS: u32 = 256u;
const TOPK_RADIX_PASSES: u32 = 4u;
const TOPK_RADIX_BITS: u32 = 8u;
const TOPK_RADIX_MASK: u32 = 0xFFu;
const TOPK_SH_SEL_CAP: u32 = 128u;
const F32_SIGN_BIT: u32 = 0x80000000u;
const F32_ABS_MASK: u32 = 0x7FFFFFFFu;
const F32_INF_BITS: u32 = 0x7F800000u;

// 256-bin radix histogram (1,024 B) + selection staging (512 B) + strip flags (256 B) + scalars (16 B) = 1,808 B.
var<workgroup> sh_hist: array<atomic<u32>, TOPK_RADIX_BINS>;
var<workgroup> sh_sel: array<u32, TOPK_SH_SEL_CAP>;
var<workgroup> sh_eq_flags: array<u32, WORKGROUP_SIZE>;
var<workgroup> sh_target_byte: u32;
var<workgroup> sh_rem: u32;
var<workgroup> sh_out_cnt: atomic<u32>;
var<workgroup> sh_strip_cnt: atomic<u32>;

/// Maps an IEEE-754 `f32` score to a strictly order-preserving `u32` radix key.
///
/// Any NaN maps to `0u` (strictly below `-inf` = `0x007FFFFFu`), and `-0.0` / `+0.0` both
/// canonicalize to `0x80000000u` so equal scores tie-break deterministically by page index.
fn score_to_radix_key(score: f32) -> u32 {
    let bits = bitcast<u32>(score);
    let abs_bits = bits & F32_ABS_MASK;
    if (abs_bits > F32_INF_BITS) {
        return 0u;
    }
    if (abs_bits == 0u) {
        return F32_SIGN_BIT;
    }
    let is_neg = (bits & F32_SIGN_BIT) != 0u;
    return select(bits | F32_SIGN_BIT, ~bits, is_neg);
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn wht_page_topk_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let kv_group = wid.x;
    let tid = lid.x;
    if (kv_group >= params.num_kv_groups) {
        return;
    }

//!if INDIRECT_POS
    let active_seq = step_words[1u];
//!else
    let active_seq = params.seq_len;
//!endif
    let raw_pages = wht_compute_far_pages(
        active_seq,
        params.anchor_tokens,
        params.recent_window,
        params.page_tokens,
    );
    let total_pages = min(raw_pages, params.score_stride);
    let k_cap = min(params.top_k, params.out_stride);
    let out_base = kv_group * params.out_stride;
    let score_base = kv_group * params.score_stride;

    if (k_cap == 0u) {
        return;
    }

    if (k_cap >= total_pages) {
        for (var i = tid; i < k_cap; i = i + WORKGROUP_SIZE) {
            out_selected_pages[out_base + i] = select(WHT_PAGE_INVALID, i, i < total_pages);
        }
        return;
    }

    // O(total_pages) 4-pass 8-bit MSB radix-select finds the exact k_cap-th largest key.
    if (tid == 0u) {
        sh_rem = k_cap;
        atomicStore(&sh_out_cnt, 0u);
    }
    var prefix: u32 = 0u;
    var prefix_mask: u32 = 0u;
    for (var radix_pass = 0u; radix_pass < TOPK_RADIX_PASSES; radix_pass = radix_pass + 1u) {
        let shift = (TOPK_RADIX_PASSES - 1u - radix_pass) * TOPK_RADIX_BITS;
        for (var b = tid; b < TOPK_RADIX_BINS; b = b + WORKGROUP_SIZE) {
            atomicStore(&sh_hist[b], 0u);
        }
        workgroupBarrier();
        for (var p = tid; p < total_pages; p = p + WORKGROUP_SIZE) {
            let key = score_to_radix_key(in_page_scores[score_base + p]);
            if ((key & prefix_mask) == prefix) {
                let bucket = (key >> shift) & TOPK_RADIX_MASK;
                atomicAdd(&sh_hist[bucket], 1u);
            }
        }
        workgroupBarrier();
        if (tid == 0u) {
            var cur_rem = sh_rem;
            var chosen = 0u;
            for (var bin_step = 0u; bin_step < TOPK_RADIX_BINS; bin_step = bin_step + 1u) {
                let bin = (TOPK_RADIX_BINS - 1u) - bin_step;
                let cnt = atomicLoad(&sh_hist[bin]);
                if (cnt >= cur_rem) {
                    chosen = bin;
                    break;
                }
                cur_rem = cur_rem - cnt;
            }
            sh_target_byte = chosen;
            sh_rem = cur_rem;
        }
        workgroupBarrier();
        let chosen_byte = sh_target_byte;
        prefix = prefix | (chosen_byte << shift);
        prefix_mask = prefix_mask | (TOPK_RADIX_MASK << shift);
    }

    let threshold = prefix;
    let eq_need = sh_rem;
    let use_sh_sel = k_cap <= TOPK_SH_SEL_CAP;

    // Emit all pages with score strictly above `threshold` (`k_cap - eq_need` pages).
    for (var p = tid; p < total_pages; p = p + WORKGROUP_SIZE) {
        let key = score_to_radix_key(in_page_scores[score_base + p]);
        if (key > threshold) {
            let dst = atomicAdd(&sh_out_cnt, 1u);
            if (use_sh_sel) {
                sh_sel[dst] = p;
            } else {
                out_selected_pages[out_base + dst] = p;
            }
        }
    }
    workgroupBarrier();

    // Emit the exact `eq_need` lowest-index pages tied at `threshold` (uniform barriers for WebGPU).
    let base_eq_dst = k_cap - eq_need;
    var eq_emitted = 0u;
    for (var strip = 0u; strip < total_pages; strip = strip + WORKGROUP_SIZE) {
        if (tid == 0u) {
            atomicStore(&sh_strip_cnt, 0u);
        }
        workgroupBarrier();
        let p = strip + tid;
        let is_eq = eq_emitted < eq_need
            && p < total_pages
            && score_to_radix_key(in_page_scores[score_base + p]) == threshold;
        sh_eq_flags[tid] = select(0u, 1u, is_eq);
        if (is_eq) {
            atomicAdd(&sh_strip_cnt, 1u);
        }
        workgroupBarrier();
        let strip_cnt = atomicLoad(&sh_strip_cnt);
        if (strip_cnt > 0u) {
            if (is_eq) {
                var prior = 0u;
                for (var j = 0u; j < tid; j = j + 1u) {
                    prior = prior + sh_eq_flags[j];
                }
                if (eq_emitted + prior < eq_need) {
                    let dst = base_eq_dst + eq_emitted + prior;
                    if (use_sh_sel) {
                        sh_sel[dst] = p;
                    } else {
                        out_selected_pages[out_base + dst] = p;
                    }
                }
            }
            eq_emitted = eq_emitted + strip_cnt;
        }
        workgroupBarrier();
    }

    // Sort selected page indices ascending in shared memory when `k_cap <= 128`.
    if (use_sh_sel) {
        if (tid == 0u) {
            for (var i = 1u; i < k_cap; i = i + 1u) {
                let key_page = sh_sel[i];
                var cur = i;
                loop {
                    if (cur == 0u) {
                        break;
                    }
                    let prev_page = sh_sel[cur - 1u];
                    if (prev_page <= key_page) {
                        break;
                    }
                    sh_sel[cur] = prev_page;
                    cur = cur - 1u;
                }
                sh_sel[cur] = key_page;
            }
        }
        workgroupBarrier();
        for (var i = tid; i < k_cap; i = i + WORKGROUP_SIZE) {
            out_selected_pages[out_base + i] = sh_sel[i];
        }
    } else if (tid == 0u) {
        for (var i = 1u; i < k_cap; i = i + 1u) {
            let key_page = out_selected_pages[out_base + i];
            var cur = i;
            loop {
                if (cur == 0u) {
                    break;
                }
                let prev_page = out_selected_pages[out_base + cur - 1u];
                if (prev_page <= key_page) {
                    break;
                }
                out_selected_pages[out_base + cur] = prev_page;
                cur = cur - 1u;
            }
            out_selected_pages[out_base + cur] = key_page;
        }
    }
}

//!else

//!include "./include/wht_core.tmpl.wgsl" with WHT_BLOCK = WHT_BLOCK, SUBGROUP = SUBGROUP

const WHT_SCORE_MAX_DIM: u32 = 512u;

/// 48-byte (3 x 16-byte) uniform-aligned push constants matching `WhtPageScoreParams`.
struct WhtPageScoreParams {
    seq_len: u32,
    num_heads: u32,
    num_kv_groups: u32,
    head_dim: u32,
    anchor_tokens: u32,
    recent_window: u32,
    page_tokens: u32,
    score_stride: u32,
    cap_tokens: u32,
    sketch_words_per_token: u32,
    sketch_words_per_group: u32,
    flags: u32,
}

var<push_constant> params: WhtPageScoreParams;

@group(0) @binding(0) var<storage, read> in_q: array<f32>;
@group(0) @binding(1) var<storage, read> sketch_words: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_page_scores: array<f32>;
//!if INDIRECT_POS
@group(0) @binding(3) var<storage, read> step_words: array<u32>;
//!endif

// Staged rotated query (2,048 B) + reduction scratch (512 B) + sh_wht (<= 512 B) + sh_gauss2 (16 B) = <= 3,088 B.
var<workgroup> sh_q_rot: array<f32, WHT_SCORE_MAX_DIM>;
var<workgroup> sh_max_red: array<f32, WORKGROUP_SIZE>;
var<workgroup> sh_gauss2: array<f32, 4>;

//!include "./include/wht_q_rotate.tmpl.wgsl" with WHT_BLOCK = WHT_BLOCK, SUBGROUP = SUBGROUP

fn dot_sketch_word(q_base: u32, word: u32) -> f32 {
    let q0 = vec4<f32>(
        sh_q_rot[q_base + 0u],
        sh_q_rot[q_base + 1u],
        sh_q_rot[q_base + 2u],
        sh_q_rot[q_base + 3u],
    );
    let g0 = vec4<f32>(
        sh_gauss2[word & 3u],
        sh_gauss2[(word >> 2u) & 3u],
        sh_gauss2[(word >> 4u) & 3u],
        sh_gauss2[(word >> 6u) & 3u],
    );
    let q1 = vec4<f32>(
        sh_q_rot[q_base + 4u],
        sh_q_rot[q_base + 5u],
        sh_q_rot[q_base + 6u],
        sh_q_rot[q_base + 7u],
    );
    let g1 = vec4<f32>(
        sh_gauss2[(word >> 8u) & 3u],
        sh_gauss2[(word >> 10u) & 3u],
        sh_gauss2[(word >> 12u) & 3u],
        sh_gauss2[(word >> 14u) & 3u],
    );
    let q2 = vec4<f32>(
        sh_q_rot[q_base + 8u],
        sh_q_rot[q_base + 9u],
        sh_q_rot[q_base + 10u],
        sh_q_rot[q_base + 11u],
    );
    let g2 = vec4<f32>(
        sh_gauss2[(word >> 16u) & 3u],
        sh_gauss2[(word >> 18u) & 3u],
        sh_gauss2[(word >> 20u) & 3u],
        sh_gauss2[(word >> 22u) & 3u],
    );
    let q3 = vec4<f32>(
        sh_q_rot[q_base + 12u],
        sh_q_rot[q_base + 13u],
        sh_q_rot[q_base + 14u],
        sh_q_rot[q_base + 15u],
    );
    let g3 = vec4<f32>(
        sh_gauss2[(word >> 24u) & 3u],
        sh_gauss2[(word >> 26u) & 3u],
        sh_gauss2[(word >> 28u) & 3u],
        sh_gauss2[(word >> 30u) & 3u],
    );
    return dot(q0, g0) + dot(q1, g1) + dot(q2, g2) + dot(q3, g3);
}

fn dot_wht_2bit_sh(sk_base: u32, dim: u32) -> f32 {
    var total = 0.0;
    let full_sbs = dim / WHT_SKETCH_SUPERBLOCK_ELEMS;
    for (var sb = 0u; sb < full_sbs; sb = sb + 1u) {
        let w_base = sk_base + sb * WHT_SKETCH_WORDS_PER_SUPERBLOCK;
        let q_sb = sb * WHT_SKETCH_SUPERBLOCK_ELEMS;
        let scales = sketch_words[w_base];
        let s0 = wht_unpack_bf16(scales, 0u);
        let s1 = wht_unpack_bf16(scales, 1u);
        var sub0 = 0.0;
        var sub1 = 0.0;
        for (var w = 0u; w < WHT_SKETCH_WORDS_PER_SUBBLOCK; w = w + 1u) {
            sub0 = sub0 + dot_sketch_word(q_sb + w * 16u, sketch_words[w_base + 1u + w]);
            sub1 = sub1 + dot_sketch_word(q_sb + 64u + w * 16u, sketch_words[w_base + 5u + w]);
        }
        total = total + s0 * sub0 + s1 * sub1;
    }
    let rem = dim - full_sbs * WHT_SKETCH_SUPERBLOCK_ELEMS;
    if (rem == WHT_SKETCH_SUBBLOCK_ELEMS) {
        let w_base = sk_base + full_sbs * WHT_SKETCH_WORDS_PER_SUPERBLOCK;
        let q_sb = full_sbs * WHT_SKETCH_SUPERBLOCK_ELEMS;
        let s0 = wht_unpack_bf16(sketch_words[w_base], 0u);
        var sub0 = 0.0;
        for (var w = 0u; w < WHT_SKETCH_WORDS_PER_SUBBLOCK; w = w + 1u) {
            sub0 = sub0 + dot_sketch_word(q_sb + w * 16u, sketch_words[w_base + 1u + w]);
        }
        total = total + s0 * sub0;
    }
    return total;
}

fn reduce_max_wg(
    val: f32,
    tid: u32,
//!if SUBGROUP
    lane_id: u32,
    sg_size: u32,
//!endif
) -> f32 {
//!if SUBGROUP
    let sg_m = subgroupMax(val);
    if (sg_size >= WORKGROUP_SIZE) {
        return sg_m;
    }
    if (lane_id == 0u) {
        sh_max_red[tid / sg_size] = sg_m;
    }
    workgroupBarrier();
    let num_warps = (WORKGROUP_SIZE + sg_size - 1u) / sg_size;
    if (num_warps <= sg_size) {
        let safe_lane = select(0u, lane_id, lane_id < num_warps);
        let warp_v = select(WHT_PAGE_NEG_INF, sh_max_red[safe_lane], lane_id < num_warps);
        return subgroupMax(warp_v);
    }
    var total_m = WHT_PAGE_NEG_INF;
    for (var w = 0u; w < num_warps; w = w + 1u) {
        total_m = max(total_m, sh_max_red[w]);
    }
    return total_m;
//!else
    sh_max_red[tid] = val;
    workgroupBarrier();
    for (var stride = WORKGROUP_SIZE >> 1u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            sh_max_red[tid] = max(sh_max_red[tid], sh_max_red[tid + stride]);
        }
        workgroupBarrier();
    }
    return sh_max_red[0u];
//!endif
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn wht_page_score_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32,
    @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    let page_idx = wid.x;
    let kv_group = wid.y;
    let tid = lid.x;
    let dim = params.head_dim;

    if (kv_group >= params.num_kv_groups
        || params.num_kv_groups == 0u
        || params.page_tokens == 0u
        || dim == 0u
        || dim > WHT_SCORE_MAX_DIM
        || (dim % WHT_BLOCK) != 0u
        || page_idx >= params.score_stride) {
        return;
    }

//!if INDIRECT_POS
    let raw_seq = step_words[1u];
    let active_seq = select(raw_seq, min(raw_seq, params.cap_tokens), params.cap_tokens > 0u);
//!else
    let active_seq = params.seq_len;
//!endif
    let active_far_pages = wht_compute_far_pages(
        active_seq,
        params.anchor_tokens,
        params.recent_window,
        params.page_tokens,
    );
    if (page_idx >= active_far_pages) {
        if (tid == 0u) {
            out_page_scores[kv_group * params.score_stride + page_idx] = WHT_PAGE_NEG_INF;
        }
        return;
    }

    let anchor_end = min(params.anchor_tokens, active_seq);
    let raw_recent_start = select(
        0u,
        active_seq - params.recent_window,
        active_seq > params.recent_window,
    );
    let recent_start = max(anchor_end, raw_recent_start);
    let page_start = anchor_end + page_idx * params.page_tokens;
    let page_end = min(page_start + params.page_tokens, recent_start);
    let page_len = select(0u, page_end - page_start, page_end > page_start);
    if (page_len == 0u) {
        if (tid == 0u) {
            out_page_scores[kv_group * params.score_stride + page_idx] = WHT_PAGE_NEG_INF;
        }
        return;
    }

    if (tid < 4u) {
        sh_gauss2[tid] = decode_gauss2(tid);
    }

    let gqa_ratio = params.num_heads / params.num_kv_groups;
    let q_prerotated = (params.flags & WHT_PAGE_FLAG_Q_PREROTATED) != 0u;
    let num_blocks = dim / WHT_BLOCK;
    let group_word_off = kv_group * params.sketch_words_per_group;

    var group_score_sum = 0.0;
    for (var g = 0u; g < gqa_ratio; g = g + 1u) {
        let head = kv_group * gqa_ratio + g;
        let q_base = head * dim;
        if (q_prerotated) {
            for (var d = tid; d < dim; d = d + WORKGROUP_SIZE) {
                sh_q_rot[d] = in_q[q_base + d];
            }
            workgroupBarrier();
        } else {
//!if SUBGROUP
            wht_rotate_q_blocks(q_base, num_blocks, tid, lane_id, sg_size);
//!else
            wht_rotate_q_blocks(q_base, num_blocks, tid);
//!endif
        }

        var local_max = WHT_PAGE_NEG_INF;
        for (var off = tid; off < page_len; off = off + WORKGROUP_SIZE) {
            let abs_pos = page_start + off;
            let slot = select(abs_pos, abs_pos % params.cap_tokens, params.cap_tokens > 0u);
            let sk_base = slot * params.sketch_words_per_token + group_word_off;
            let s = dot_wht_2bit_sh(sk_base, dim);
            local_max = max(local_max, s);
        }
//!if SUBGROUP
        let head_max = reduce_max_wg(local_max, tid, lane_id, sg_size);
//!else
        let head_max = reduce_max_wg(local_max, tid);
//!endif
        group_score_sum = group_score_sum + head_max;
    }

    if (tid == 0u) {
        out_page_scores[kv_group * params.score_stride + page_idx] = group_score_sum;
    }
}

//!endif
