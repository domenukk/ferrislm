/*! ---
name: gqa_qkv_prep_common
description: "Shared per-head RMSNorm, table RoPE, and BF16/F32 KV-cache helpers for GQA QKV prep shaders."
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
--- */

//!include "./bf16_pack.tmpl.wgsl"
//!include "./rope_core.tmpl.wgsl" with Scalar = Scalar

var<workgroup> sh_head: array<f32, 256>;
var<workgroup> sh_sum: array<f32, WORKGROUP_SIZE>;

fn reduce_tree_sum_f32(tid: u32, sq_sum: f32) -> f32 {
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

fn normalize_sh_head(
    tid: u32,
    head_dim: u32,
    total_sq: f32,
    eps: f32,
    is_q: bool,
) {
    let inv_rms = inverseSqrt(total_sq / f32(head_dim) + eps);
    for (var d = tid; d < head_dim; d += WORKGROUP_SIZE) {
        let nw = select(f32(k_norm_w[d]), f32(q_norm_w[d]), is_q);
        sh_head[d] = sh_head[d] * inv_rms * nw;
    }
}

fn rope_pair_indices(
    rope_start: u32,
    half_rotary: u32,
    pair_idx: u32,
    is_neox: bool,
) -> vec2<u32> {
    let idx0 = select(rope_start + 2u * pair_idx, rope_start + pair_idx, is_neox);
    let idx1 = select(idx0 + 1u, rope_start + half_rotary + pair_idx, is_neox);
    return vec2<u32>(idx0, idx1);
}

fn eval_scaled_rope_pair(
    x0: f32,
    x1: f32,
    freq: f32,
    pos_f32: f32,
    attn_scaling: f32,
) -> vec2<f32> {
    let sc = rope_sin_cos(freq, pos_f32);
    let cos_val = sc.y * attn_scaling;
    let sin_val = sc.x * attn_scaling;
    return vec2<f32>(x0 * cos_val - x1 * sin_val, x0 * sin_val + x1 * cos_val);
}

fn compute_rope_start(head_dim: u32, rotary_dim: u32, is_neox: bool) -> u32 {
    let safe_rope_offset = head_dim - min(head_dim, rotary_dim);
    return select(safe_rope_offset, 0u, is_neox);
}

fn eval_sh_head_rope_pair(
    tid: u32,
    rope_start: u32,
    half_rotary: u32,
    is_neox: bool,
    pos_f32: f32,
    attn_scaling: f32,
) -> vec4<f32> {
    let pair = rope_pair_indices(rope_start, half_rotary, tid, is_neox);
    let rot = eval_scaled_rope_pair(
        sh_head[pair.x],
        sh_head[pair.y],
        inv_freq[tid],
        pos_f32,
        attn_scaling,
    );
    return vec4<f32>(f32(pair.x), f32(pair.y), rot.x, rot.y);
}

fn write_k_cache_from_sh_head(
    tid: u32,
    head_dim: u32,
    head_idx: u32,
    k_cache_offset: u32,
    is_bf16: bool,
) {
    if (is_bf16) {
        let half_head = head_dim >> 1u;
        let k_word_base = k_cache_offset + head_idx * half_head;
        for (var p = tid; p < half_head; p += WORKGROUP_SIZE) {
            kv_cache[k_word_base + p] =
                pack_f32_pair_to_bf16_u32(sh_head[2u * p], sh_head[2u * p + 1u]);
        }
    } else {
        let k_dst = k_cache_offset + head_idx * head_dim;
        for (var d = tid; d < head_dim; d += WORKGROUP_SIZE) {
            kv_cache[k_dst + d] = bitcast<u32>(sh_head[d]);
        }
    }
}
