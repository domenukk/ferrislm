/*! ---
name: gqa_prefill_core
description: "Chunked GQA prefill kernels (Br x Bc KV-shared FlashAttention tile and per-head 32-key tiled attention) included by gqa_core.tmpl.wgsl."
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
--- */

/// Keys scored together per iteration of `gqa_attend_tiled`.
const GQA_TILE_KEYS: u32 = 32u;
/// Lanes splitting one key's dot product in `gqa_attend_tiled`.
const GQA_TILE_PARTS: u32 = WORKGROUP_SIZE / GQA_TILE_KEYS;
/// Output dimensions accumulated per lane in `gqa_attend_tiled` (`GQA_MAX_HEAD_DIM` wide heads).
const GQA_TILE_DIMS: u32 = GQA_MAX_HEAD_DIM / WORKGROUP_SIZE;
/// Running-max seed of `gqa_attend_tiled` (its arithmetic is `f32` for every `Scalar`).
const GQA_TILE_NEG_INF: f32 = -1e30;

/// Per-lane partial dot products of the current key tile, `[GQA_TILE_KEYS][GQA_TILE_PARTS]`.
var<workgroup> sh_tile_partials: array<f32, WORKGROUP_SIZE>;
/// Softmax scores of the current key tile.
var<workgroup> sh_tile_scores: array<f32, GQA_TILE_KEYS>;

/// Chunked prefill: either per-(head, row) (`wid = (h, r)`, legacy) or `Br x Bc` KV-shared tiled
/// prefill (`GQA_HEAD_GROUP_FLAG`: `wid = (kv_head, tile_y)`, `rows = num_wg.y`, `tail = bits 24..26`).
fn gqa_prefill_chunk_head(
    cfg: GqaParams,
    head: u32,
    row: u32,
    rows: u32,
    tid: u32,
) {
    if ((cfg.sliding_window & GQA_HEAD_GROUP_FLAG) != 0u) {
        if (head >= cfg.num_kv_heads
            || cfg.num_kv_heads == 0u
            || cfg.head_dim == 0u
            || cfg.head_dim > GQA_GROUP_MAX_HEAD_DIM
            || WORKGROUP_SIZE != GQA_GROUP_STRIDE_DIM) {
            return;
        }
        let gqa_ratio = cfg.num_heads / cfg.num_kv_heads;
        if (gqa_ratio == 0u || gqa_ratio > 16u) {
            return;
        }
        let br = min(16u / gqa_ratio, 8u);
        let tail = (cfg.sliding_window >> GQA_SPLITK_SHIFT) & GQA_PREFILL_TAIL_MASK;
        let total_rows = rows * br - select(0u, br - tail, tail != 0u);
        if (total_rows > cfg.seq_len || row * br >= total_rows) {
            return;
        }
        let clean_cfg = GqaParams(
            cfg.seq_len,
            cfg.num_heads,
            cfg.num_kv_heads,
            cfg.head_dim,
            cfg.scale,
            cfg.softcap,
            cfg.sliding_window & (GQA_OUTPUT_GATE_FLAG | GQA_WINDOW_MASK),
        );
        gqa_attend_prefill_tiled(clean_cfg, head, row, br, total_rows, tid);
        return;
    }
    if (rows > cfg.seq_len || row >= rows || gqa_head_out_of_range(cfg, head)) {
        return;
    }
    let q_base = (row * cfg.num_heads + head) * cfg.head_dim;
    let history_len = cfg.seq_len - rows + row + 1u;
    gqa_attend_tiled(cfg, head, gqa_kv_head(cfg, head), q_base, history_len, q_base, rows, tid);
}

/// `Br x Bc` (`Bc = 8`) KV-shared FlashAttention chunk prefill (`L188.E`): stages each K/V tile
/// strictly once in `sh_warp_v[2048]` and shares it across `br * gqa_ratio <= 16` queries.
fn gqa_attend_prefill_tiled(
    cfg: GqaParams,
    kv_head: u32,
    tile_y: u32,
    br: u32,
    total_rows: u32,
    tid: u32,
) {
    let head_dim = cfg.head_dim;
    let gqa_ratio = cfg.num_heads / cfg.num_kv_heads;
    let row_start = tile_y * br;
    let tile_rows = min(br, total_rows - row_start);
    let q_slot = tid >> 3u;
    let d_lane = tid & 7u;
    let local_r = q_slot / gqa_ratio;
    let local_g = q_slot % gqa_ratio;
    let active_q = (local_r < tile_rows) && (local_g < gqa_ratio);
    let q_row = row_start + local_r;
    let q_head = kv_head * gqa_ratio + local_g;
    let q_slots_d = (head_dim + 7u) >> 3u;

    var q_reg: array<f32, 32>;
    var o_acc: array<f32, 32>;
    for (var k = 0u; k < 32u; k = k + 1u) {
        q_reg[k] = 0.0;
        o_acc[k] = 0.0;
    }
    if (active_q) {
        let q_base = (q_row * cfg.num_heads + q_head) * head_dim;
        for (var k = 0u; k < q_slots_d; k = k + 1u) {
            let d = d_lane + (k << 3u);
            if (d < head_dim) {
                q_reg[k] = f32(in_q[q_base + d]);
            }
        }
    }

    var running_max = GQA_TILE_NEG_INF;
    var running_sum = 0.0;
    let tile_min_t = gqa_window_start(cfg, cfg.seq_len - total_rows + row_start + 1u);
    let tile_max_history = cfg.seq_len - total_rows + row_start + tile_rows;

    for (var t0 = tile_min_t; t0 < tile_max_history; t0 += 8u) {
        let tile_len = min(8u, tile_max_history - t0);
        let total_kv = tile_len * head_dim;
        for (var idx = tid; idx < total_kv; idx += WORKGROUP_SIZE) {
            let j = idx / head_dim;
            let d = idx % head_dim;
            sh_warp_v[idx] = f32(load_k(((t0 + j) * cfg.num_kv_heads + kv_head) * head_dim + d));
        }
        workgroupBarrier();

        for (var j = 0u; j < tile_len; j = j + 1u) {
            var partial = 0.0f;
            if (active_q) {
                let k_base = j * head_dim;
                for (var k = 0u; k < q_slots_d; k = k + 1u) {
                    let d = d_lane + (k << 3u);
                    if (d < head_dim) {
                        partial += q_reg[k] * sh_warp_v[k_base + d];
                    }
                }
            }
            sh_q_group[((q_slot << 3u) + j) * 8u + d_lane] = Scalar(partial);
        }
        workgroupBarrier();

        let pair_q = tid >> 3u;
        let pair_j = tid & 7u;
        var score_val = GQA_TILE_NEG_INF;
        if (pair_j < tile_len) {
            let p_r = pair_q / gqa_ratio;
            let p_g = pair_q % gqa_ratio;
            if (p_r < tile_rows && p_g < gqa_ratio) {
                let p_hist = cfg.seq_len - total_rows + row_start + p_r + 1u;
                let p_min_t = gqa_window_start(cfg, p_hist);
                let key_pos = t0 + pair_j;
                if (key_pos >= p_min_t && key_pos < p_hist) {
                    let p_base = tid << 3u;
                    var dot_sum = 0.0f;
                    for (var l = 0u; l < 8u; l = l + 1u) {
                        dot_sum += f32(sh_q_group[p_base + l]);
                    }
                    score_val = gqa_apply_softcap(dot_sum * cfg.scale, cfg.softcap);
                }
            }
        }
        sh_tile_partials[tid] = score_val;
        for (var idx = tid; idx < total_kv; idx += WORKGROUP_SIZE) {
            let j = idx / head_dim;
            let d = idx % head_dim;
            sh_warp_v[idx] = f32(load_v(((t0 + j) * cfg.num_kv_heads + kv_head) * head_dim + d));
        }
        workgroupBarrier();

        if (active_q) {
            let s_base = q_slot << 3u;
            var tile_max = GQA_TILE_NEG_INF;
            for (var j = 0u; j < tile_len; j = j + 1u) {
                tile_max = max(tile_max, sh_tile_partials[s_base + j]);
            }
            if (tile_max > GQA_TILE_NEG_INF) {
                let new_max = max(running_max, tile_max);
                let rescale = select(0.0, exp(running_max - new_max), running_max > GQA_TILE_NEG_INF);
                running_sum *= rescale;
                for (var k = 0u; k < q_slots_d; k = k + 1u) {
                    o_acc[k] *= rescale;
                }
                for (var j = 0u; j < tile_len; j = j + 1u) {
                    let s_j = sh_tile_partials[s_base + j];
                    if (s_j > GQA_TILE_NEG_INF) {
                        let w = exp(s_j - new_max);
                        running_sum += w;
                        let v_base = j * head_dim;
                        for (var k = 0u; k < q_slots_d; k = k + 1u) {
                            let d = d_lane + (k << 3u);
                            if (d < head_dim) {
                                o_acc[k] += w * sh_warp_v[v_base + d];
                            }
                        }
                    }
                }
                running_max = new_max;
            }
        }
        workgroupBarrier();
    }

    if (active_q) {
        let inv_sum = gqa_merge_sink_inv_denom(q_head, running_max, running_sum);
        let out_base = (q_row * cfg.num_heads + q_head) * head_dim;
        let apply_gate = (cfg.sliding_window & GQA_OUTPUT_GATE_FLAG) != 0u;
        let gate_offset = total_rows * cfg.num_heads * head_dim;
        for (var k = 0u; k < q_slots_d; k = k + 1u) {
            let d = d_lane + (k << 3u);
            if (d < head_dim) {
                var val = o_acc[k] * inv_sum;
                if (apply_gate) {
                    let g_logit = f32(in_q[gate_offset + out_base + d]);
                    val = val / (1.0 + exp(-g_logit));
                }
                out_attn[out_base + d] = Scalar(val);
            }
        }
    }
}

/// Attends the query at `in_q[q_base ..]` over keys `0 .. history_len` of `kv_head` like
/// `gqa_attend`, but `GQA_TILE_KEYS` keys at a time.
fn gqa_attend_tiled(
    cfg: GqaParams,
    q_head: u32,
    kv_head: u32,
    q_base: u32,
    history_len: u32,
    out_base: u32,
    q_rows: u32,
    tid: u32,
) {
    let head_dim = cfg.head_dim;
    let apply_gate = (cfg.sliding_window & GQA_OUTPUT_GATE_FLAG) != 0u;
    let gate_offset = q_rows * cfg.num_heads * head_dim;
    for (var i = tid; i < head_dim; i += WORKGROUP_SIZE) {
        sh_q_group[i] = in_q[q_base + i];
    }
    var acc: array<f32, GQA_TILE_DIMS>;
    for (var d = 0u; d < GQA_TILE_DIMS; d = d + 1u) {
        acc[d] = 0.0;
    }
    var running_max = GQA_TILE_NEG_INF;
    var running_sum = 0.0;
    workgroupBarrier();

    let key_lane = tid / GQA_TILE_PARTS;
    let part = tid % GQA_TILE_PARTS;
    for (var t0 = gqa_window_start(cfg, history_len); t0 < history_len; t0 += GQA_TILE_KEYS) {
        let tile_len = min(GQA_TILE_KEYS, history_len - t0);
        var partial = 0.0;
        if (key_lane < tile_len) {
            let kv_base = ((t0 + key_lane) * cfg.num_kv_heads + kv_head) * head_dim;
            for (var i = part; i < head_dim; i += GQA_TILE_PARTS) {
                partial += f32(sh_q_group[i]) * f32(load_k(kv_base + i));
            }
        }
        sh_tile_partials[tid] = partial;
        workgroupBarrier();

        if (tid < GQA_TILE_KEYS) {
            var score = GQA_TILE_NEG_INF;
            if (tid < tile_len) {
                var dot = 0.0;
                for (var p = 0u; p < GQA_TILE_PARTS; p = p + 1u) {
                    dot += sh_tile_partials[tid * GQA_TILE_PARTS + p];
                }
                score = gqa_apply_softcap(dot * cfg.scale, cfg.softcap);
            }
            sh_tile_scores[tid] = score;
        }
        workgroupBarrier();

        var tile_max = GQA_TILE_NEG_INF;
        for (var j = 0u; j < tile_len; j = j + 1u) {
            tile_max = max(tile_max, sh_tile_scores[j]);
        }
        let new_max = max(running_max, tile_max);
        let rescale = exp(running_max - new_max);
        running_sum *= rescale;
        for (var d = 0u; d < GQA_TILE_DIMS; d = d + 1u) {
            acc[d] *= rescale;
        }
        for (var j = 0u; j < tile_len; j = j + 1u) {
            let weight = exp(sh_tile_scores[j] - new_max);
            running_sum += weight;
            let kv_base = ((t0 + j) * cfg.num_kv_heads + kv_head) * head_dim;
            for (var d = 0u; d < GQA_TILE_DIMS; d = d + 1u) {
                let dim = tid + d * WORKGROUP_SIZE;
                if (dim < head_dim) {
                    acc[d] += weight * f32(load_v(kv_base + dim));
                }
            }
        }
        running_max = new_max;
    }

    let inv_sum = gqa_merge_sink_inv_denom(q_head, running_max, running_sum);
    for (var d = 0u; d < GQA_TILE_DIMS; d = d + 1u) {
        let dim = tid + d * WORKGROUP_SIZE;
        if (dim < head_dim) {
            var val = acc[d] * inv_sum;
            if (apply_gate) {
                let g_logit = f32(in_q[gate_offset + out_base + dim]);
                val = val / (1.0 + exp(-g_logit));
            }
            out_attn[out_base + dim] = Scalar(val);
        }
    }
}
