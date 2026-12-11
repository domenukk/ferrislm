/*! ---
name: gqa_qkv_prep_core
description: "Shared single-token decode and multi-row batched prefill GQA Q/K RMSNorm + Cody-Waite table RoPE + F32/Bf16 KV-cache write core."
params:
  - WORKGROUP_SIZE = u32
  - BATCHED = bool
  - SUBGROUP = bool
--- */

//!include "./bf16_pack.tmpl.wgsl"

const ROPE_INV_HALF_PI: f32 = 6.366197466850e-01f;
const ROPE_HALF_PI_C1: f32 = 1.570312500000e+00f;
const ROPE_HALF_PI_C2: f32 = 4.837512969971e-04f;
const ROPE_HALF_PI_C3: f32 = 7.549789954896e-08f;
const ROPE_FREQ_HI_MASK: u32 = 0xfffff000u;

var<workgroup> sh_head: array<f32, 512>;
var<workgroup> sh_sum: array<f32, WORKGROUP_SIZE>;

fn rope_sin_cos(freq: f32, pos: f32) -> vec2<f32> {
    let freq_hi = bitcast<f32>(bitcast<u32>(freq) & ROPE_FREQ_HI_MASK);
    let freq_lo = freq - freq_hi;
    let angle_hi = pos * freq_hi;
    let angle_lo = pos * freq_lo;
    let q_f32 = round((angle_hi + angle_lo) * ROPE_INV_HALF_PI);
    let q_int = i32(q_f32) & 3;
    let r = (((angle_hi - q_f32 * ROPE_HALF_PI_C1) + angle_lo) - q_f32 * ROPE_HALF_PI_C2)
        - q_f32 * ROPE_HALF_PI_C3;
    let r2 = r * r;
    let sin_r = r + r * r2 * (-1.6666667163e-01f + r2 * (8.3333337680e-03f + r2 * (-1.9841270114e-04f)));
    let cos_r = 1.0f
        + r2 * (-0.5f + r2 * (4.1666667908e-02f + r2 * (-1.3888889225e-03f + r2 * 2.4801587642e-05f)));
    if (q_int == 1) {
        return vec2<f32>(cos_r, -sin_r);
    }
    if (q_int == 2) {
        return vec2<f32>(-sin_r, -cos_r);
    }
    if (q_int == 3) {
        return vec2<f32>(-cos_r, sin_r);
    }
    return vec2<f32>(sin_r, cos_r);
}

fn reduce_tree_sh_sum(tid: u32, sq_sum: f32) -> f32 {
    sh_sum[tid] = sq_sum;
    workgroupBarrier();
    for (var stride = WORKGROUP_SIZE >> 1u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            sh_sum[tid] += sh_sum[tid + stride];
        }
        workgroupBarrier();
    }
    return sh_sum[0u];
}

//!if BATCHED
fn run_gqa_qkv_prep(
    lid: vec3<u32>,
    wid: vec3<u32>,
) {
    let wg = wid.x;
    let row = wid.y;
    let tid = lid.x;
    if (row >= params.rows) {
        return;
    }

    let head_dim = params.head_dim;
    if (head_dim > 512u) {
        return;
    }
    let q_dim = params.num_heads * head_dim;
    let kv_dim = params.num_kv_heads * head_dim;
    let is_bf16 = (params.flags & 8u) != 0u;
    let is_gated = (params.flags & 16u) != 0u;
    let q_out_cols = select(q_dim, 2u * q_dim, is_gated);
    let total_qkv = q_out_cols + 2u * kv_dim;
    let row_src_base = row * total_qkv;
    let pos = params.start_pos + row;
    let words_per_token = select(kv_dim, kv_dim >> 1u, is_bf16);
    let k_row_words = pos * words_per_token;
    let v_row_words = params.value_offset + k_row_words;
    let total_qk = params.num_heads + params.num_kv_heads;

    if (wg == total_qk) {
        let v_src_base = row_src_base + q_out_cols + kv_dim;
        if (is_bf16) {
            let half_kv = kv_dim >> 1u;
            for (var p = tid; p < half_kv; p += WORKGROUP_SIZE) {
                kv_cache[v_row_words + p] =
                    pack_f32_pair_to_bf16_u32(src[v_src_base + 2u * p], src[v_src_base + 2u * p + 1u]);
            }
        } else {
            for (var i = tid; i < kv_dim; i += WORKGROUP_SIZE) {
                kv_cache[v_row_words + i] = bitcast<u32>(src[v_src_base + i]);
            }
        }
        return;
    }
    if (wg == total_qk + 1u) {
        if (is_gated) {
            let g_src = row_src_base + q_dim;
            let g_dst = params.gate_offset + row * q_dim;
            for (var c = tid; c < q_dim; c += WORKGROUP_SIZE) {
                qg_buf[g_dst + c] = src[g_src + c];
            }
        }
        return;
    }
    if (wg > total_qk + 1u) {
        return;
    }

    let is_q = wg < params.num_heads;
    let has_norm = select((params.flags & 2u) != 0u, (params.flags & 1u) != 0u, is_q);
    let is_neox = (params.flags & 4u) != 0u;
    let head_idx = select(wg - params.num_heads, wg, is_q);
    let head_src_base = select(
        row_src_base + q_out_cols + head_idx * head_dim,
        row_src_base + head_idx * head_dim,
        is_q,
    );

    var sq_sum: f32 = 0.0;
    for (var d = tid; d < head_dim; d += WORKGROUP_SIZE) {
        let val = src[head_src_base + d];
        sh_head[d] = val;
        sq_sum += val * val;
    }

    if (has_norm) {
        let total_sq = reduce_tree_sh_sum(tid, sq_sum);
        let eps = select(params.k_eps, params.q_eps, is_q);
        let inv_rms = inverseSqrt(total_sq / f32(head_dim) + eps);
        for (var d = tid; d < head_dim; d += WORKGROUP_SIZE) {
            let nw = select(k_norm_w[d], q_norm_w[d], is_q);
            sh_head[d] = sh_head[d] * inv_rms * nw;
        }
    }
    workgroupBarrier();

    let rotary_dim = min(params.rotary_dim, min(head_dim, 512u));
    let half_rotary = rotary_dim >> 1u;
    let safe_rope_offset = head_dim - min(head_dim, rotary_dim);
    let rope_start = select(safe_rope_offset, 0u, is_neox);
    for (var pair_idx = tid; pair_idx < half_rotary; pair_idx += WORKGROUP_SIZE) {
        let idx0 = select(rope_start + 2u * pair_idx, rope_start + pair_idx, is_neox);
        let idx1 = select(idx0 + 1u, rope_start + half_rotary + pair_idx, is_neox);
        let sc = rope_sin_cos(inv_freq[pair_idx], f32(pos));
        let cos_val = sc.y * params.attn_scaling;
        let sin_val = sc.x * params.attn_scaling;
        let x0 = sh_head[idx0];
        let x1 = sh_head[idx1];
        sh_head[idx0] = x0 * cos_val - x1 * sin_val;
        sh_head[idx1] = x0 * sin_val + x1 * cos_val;
    }
    workgroupBarrier();

    if (is_q) {
        let q_dst = row * q_dim + head_idx * head_dim;
        for (var d = tid; d < head_dim; d += WORKGROUP_SIZE) {
            qg_buf[q_dst + d] = sh_head[d];
        }
    } else if (is_bf16) {
        let half_head = head_dim >> 1u;
        let k_word_base = k_row_words + head_idx * half_head;
        for (var p = tid; p < half_head; p += WORKGROUP_SIZE) {
            kv_cache[k_word_base + p] =
                pack_f32_pair_to_bf16_u32(sh_head[2u * p], sh_head[2u * p + 1u]);
        }
    } else {
        let k_dst = k_row_words + head_idx * head_dim;
        for (var d = tid; d < head_dim; d += WORKGROUP_SIZE) {
            kv_cache[k_dst + d] = bitcast<u32>(sh_head[d]);
        }
    }
}
//!else
fn run_gqa_qkv_prep(
    lid: vec3<u32>,
    wid: vec3<u32>,
    params: PrepParams,
//!if SUBGROUP
    sg_lane: u32,
    sg_width: u32,
//!endif
) {
    let wg = wid.x;
    let tid = lid.x;
    let head_dim = params.head_dim;
    if (head_dim > 512u) {
        return;
    }
    let total_qk = params.num_heads + params.num_kv_heads;

    if (wg == total_qk) {
        let kv_dim = params.num_kv_heads * head_dim;
        if ((params.flags & 8u) != 0u) {
            let half_kv = kv_dim / 2u;
            for (var p = tid; p < half_kv; p += WORKGROUP_SIZE) {
                kv_cache[params.v_cache_offset + p] =
                    pack_f32_pair_to_bf16_u32(v_buf[2u * p], v_buf[2u * p + 1u]);
            }
        } else {
            for (var i = tid; i < kv_dim; i += WORKGROUP_SIZE) {
                kv_cache[params.v_cache_offset + i] = bitcast<u32>(v_buf[i]);
            }
        }
        return;
    }
    if (wg > total_qk) {
        return;
    }

    let is_q = wg < params.num_heads;
    let has_norm = select((params.flags & 2u) != 0u, (params.flags & 1u) != 0u, is_q);
    let is_neox = (params.flags & 4u) != 0u;
    let is_bf16 = (params.flags & 8u) != 0u;
    let head_idx = select(wg - params.num_heads, wg, is_q);
    let src_base = head_idx * head_dim;

    let rotary_dim = min(params.rotary_dim, min(head_dim, 512u));
    let half_rotary = rotary_dim / 2u;
    let safe_rope_offset = head_dim - min(head_dim, rotary_dim);
    let rope_start = select(safe_rope_offset, 0u, is_neox);
    let rope_end = rope_start + rotary_dim;

    if (is_q && !has_norm) {
        for (var pair_idx = tid; pair_idx < half_rotary; pair_idx += WORKGROUP_SIZE) {
            let idx0 = select(rope_start + 2u * pair_idx, rope_start + pair_idx, is_neox);
            let idx1 = select(idx0 + 1u, rope_start + half_rotary + pair_idx, is_neox);
            let sc = rope_sin_cos(inv_freq[pair_idx], f32(params.pos));
            let cos_val = sc.y * params.attn_scaling;
            let sin_val = sc.x * params.attn_scaling;
            let x0 = q_buf[src_base + idx0];
            let x1 = q_buf[src_base + idx1];
            q_buf[src_base + idx0] = x0 * cos_val - x1 * sin_val;
            q_buf[src_base + idx1] = x0 * sin_val + x1 * cos_val;
        }
        return;
    }

    var sq_sum: f32 = 0.0;
    for (var d = tid; d < head_dim; d += WORKGROUP_SIZE) {
        let val = select(k_buf[src_base + d], q_buf[src_base + d], is_q);
        sh_head[d] = val;
        sq_sum += val * val;
    }

    if (has_norm) {
//!if SUBGROUP
        var total_sq = 0.0f;
        if ((sg_width == 16u || sg_width == 32u || sg_width == 64u) && WORKGROUP_SIZE == 128u) {
            let sg_sq = subgroupAdd(sq_sum);
            if (sg_lane == 0u) {
                sh_sum[tid / sg_width] = sg_sq;
            }
            workgroupBarrier();
            let num_sgs = WORKGROUP_SIZE / sg_width;
            for (var w = 0u; w < num_sgs; w += 1u) {
                total_sq += sh_sum[w];
            }
        } else {
            total_sq = reduce_tree_sh_sum(tid, sq_sum);
        }
//!else
        let total_sq = reduce_tree_sh_sum(tid, sq_sum);
//!endif
        let eps = select(params.k_eps, params.q_eps, is_q);
        let inv_rms = inverseSqrt(total_sq / f32(head_dim) + eps);
        for (var d = tid; d < head_dim; d += WORKGROUP_SIZE) {
            let nw = select(k_norm_w[d], q_norm_w[d], is_q);
            sh_head[d] = sh_head[d] * inv_rms * nw;
        }
    }
    workgroupBarrier();

    for (var pair_idx = tid; pair_idx < half_rotary; pair_idx += WORKGROUP_SIZE) {
        let idx0 = select(rope_start + 2u * pair_idx, rope_start + pair_idx, is_neox);
        let idx1 = select(idx0 + 1u, rope_start + half_rotary + pair_idx, is_neox);
        let sc = rope_sin_cos(inv_freq[pair_idx], f32(params.pos));
        let cos_val = sc.y * params.attn_scaling;
        let sin_val = sc.x * params.attn_scaling;
        let x0 = sh_head[idx0];
        let x1 = sh_head[idx1];
        let r0 = x0 * cos_val - x1 * sin_val;
        let r1 = x0 * sin_val + x1 * cos_val;
        if (is_q) {
            q_buf[src_base + idx0] = r0;
            q_buf[src_base + idx1] = r1;
        } else if (is_bf16) {
            sh_head[idx0] = r0;
            sh_head[idx1] = r1;
        } else {
            let k_dst = params.k_cache_offset + src_base;
            kv_cache[k_dst + idx0] = bitcast<u32>(r0);
            kv_cache[k_dst + idx1] = bitcast<u32>(r1);
        }
    }

    if (!is_q && is_bf16) {
        workgroupBarrier();
        let half_head = head_dim / 2u;
        let k_word_base = params.k_cache_offset + head_idx * half_head;
        for (var p = tid; p < half_head; p += WORKGROUP_SIZE) {
            kv_cache[k_word_base + p] =
                pack_f32_pair_to_bf16_u32(sh_head[2u * p], sh_head[2u * p + 1u]);
        }
    } else if (!is_q || has_norm) {
        for (var d = tid; d < head_dim; d += WORKGROUP_SIZE) {
            if (d < rope_start || d >= rope_end) {
                if (is_q) {
                    q_buf[src_base + d] = sh_head[d];
                } else {
                    kv_cache[params.k_cache_offset + src_base + d] = bitcast<u32>(sh_head[d]);
                }
            }
        }
    }
}
//!endif
