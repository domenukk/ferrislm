/*! ---
name: kv_precision_attn
description: "KvPrecision::Bf16, KvPrecision::Fp8E4m3, KvPrecision::Q8_0, and KvPrecision::Q4_0 cache variants of mla_decode_absorbed and attention_gqa for ferrisLM. The GQA variants bind the packed cache and route every K/V load through load_k/load_v (including dot4I8Packed Q8_0 / Q4_0 MMQ decoding); the attention itself is include/gqa_core.tmpl.wgsl, shared with attention_gqa."
params:
  - WORKGROUP_SIZE = u32
  - IS_GQA = bool
  - IS_FP8 = bool
  - SUBGROUP = bool
  - INDIRECT_POS = bool := false
  - HAS_SINKS = bool := false
test-matrix:
  - { WORKGROUP_SIZE: 128, IS_GQA: false, IS_FP8: false, SUBGROUP: false }
  - { WORKGROUP_SIZE: 128, IS_GQA: false, IS_FP8: false, SUBGROUP: false, INDIRECT_POS: true }
  - { WORKGROUP_SIZE: 128, IS_GQA: false, IS_FP8: true, SUBGROUP: false }
  - { WORKGROUP_SIZE: 128, IS_GQA: true, IS_FP8: false, SUBGROUP: false }
  - { WORKGROUP_SIZE: 128, IS_GQA: true, IS_FP8: false, SUBGROUP: true }
  - { WORKGROUP_SIZE: 128, IS_GQA: true, IS_FP8: false, SUBGROUP: false, INDIRECT_POS: true }
  - { WORKGROUP_SIZE: 128, IS_GQA: true, IS_FP8: false, SUBGROUP: true, INDIRECT_POS: true }
  - { WORKGROUP_SIZE: 128, IS_GQA: true, IS_FP8: false, SUBGROUP: false, HAS_SINKS: true }
  - { WORKGROUP_SIZE: 128, IS_GQA: true, IS_FP8: false, SUBGROUP: true, HAS_SINKS: true }
  - { WORKGROUP_SIZE: 128, IS_GQA: true, IS_FP8: false, SUBGROUP: false, INDIRECT_POS: true, HAS_SINKS: true }
  - { WORKGROUP_SIZE: 128, IS_GQA: true, IS_FP8: false, SUBGROUP: true, INDIRECT_POS: true, HAS_SINKS: true }
  - { WORKGROUP_SIZE: 128, IS_GQA: true, IS_FP8: true, SUBGROUP: false }
  - { WORKGROUP_SIZE: 128, IS_GQA: true, IS_FP8: true, SUBGROUP: true }
  - { WORKGROUP_SIZE: 128, IS_GQA: true, IS_FP8: true, SUBGROUP: true, INDIRECT_POS: true }
  - { WORKGROUP_SIZE: 128, IS_GQA: true, IS_FP8: true, SUBGROUP: false, HAS_SINKS: true }
  - { WORKGROUP_SIZE: 128, IS_GQA: true, IS_FP8: true, SUBGROUP: true, HAS_SINKS: true }
  - { WORKGROUP_SIZE: 128, IS_GQA: true, IS_FP8: true, SUBGROUP: false, INDIRECT_POS: true, HAS_SINKS: true }
  - { WORKGROUP_SIZE: 128, IS_GQA: true, IS_FP8: true, SUBGROUP: true, INDIRECT_POS: true, HAS_SINKS: true }
--- */

//!include "./include/common.tmpl.wgsl" with Scalar = f32
//!include "./include/fp8_e4m3.tmpl.wgsl"

//!if IS_GQA && IS_FP8
/// Decode element `idx` of a Q8_0 block-quantized cache (`36 B` = `9` u32 words per `32` elements)
/// using WGSL `dot4I8Packed` to extract the signed 8-bit integer lane without branching.
fn decode_q8_0_elem(word_scale: u32, packed_i8x4: u32, idx: u32) -> f32 {
    let d_scale = bitcast<f32>(word_scale);
    let lane_shift = (idx & 3u) * 8u;
    let one_hot_i8x4 = 1u << lane_shift;
    let q_val = dot4I8Packed(packed_i8x4, one_hot_i8x4);
    return f32(q_val) * d_scale;
}

/// Decode element `idx` of a Q4_0 block-quantized cache (`18 B` per `32` elements = `9` u32 words per `64` elements)
/// using WGSL `dot4I8Packed` over unpacked signed nibbles.
fn decode_q4_0_elem(scales_word: u32, nibbles_word: u32, idx: u32) -> f32 {
    let sub_idx = (idx >> 5u) & 1u;
    let d_scale = decode_bf16_word(scales_word, sub_idx);
    let lane = idx & 7u;
    let raw_nibble = (nibbles_word >> (lane * 4u)) & 0x0Fu;
    let signed_i8_low = (raw_nibble - 8u) & 0xFFu;
    let q_val = dot4I8Packed(signed_i8_low, 1u);
    return f32(q_val) * d_scale;
}
//!endif

//!if IS_GQA

//!include "./include/gqa_core.tmpl.wgsl" with Scalar = f32, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = SUBGROUP, HAS_SINKS = HAS_SINKS

//!include "./include/gqa_params_header.tmpl.wgsl" with IS_WHT_KV4 = false

@group(0) @binding(0) var<storage, read> in_q: array<f32>;
@group(0) @binding(1) var<storage, read> in_k_words: array<u32>;
@group(0) @binding(2) var<storage, read> in_v_words: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_attn: array<f32>;
//!if HAS_SINKS && INDIRECT_POS
@group(0) @binding(4) var<storage, read> attn_sinks: array<f32>;
@group(0) @binding(5) var<storage, read> step_words: array<u32>;
//!endif
//!if HAS_SINKS && !INDIRECT_POS
@group(0) @binding(4) var<storage, read> attn_sinks: array<f32>;
//!endif
//!if !HAS_SINKS && INDIRECT_POS
@group(0) @binding(4) var<storage, read> step_words: array<u32>;
//!endif

/// Packed K: element `idx` of the flattened `[seq_len, num_kv_heads, head_dim]` cache.
fn load_k(idx: u32) -> f32 {
//!if IS_FP8
    if (params._pad0 == 1u) {
        let block_idx = idx >> 5u;
        let in_block = idx & 31u;
        let base_word = block_idx * 9u;
        return decode_q8_0_elem(
            in_k_words[base_word],
            in_k_words[base_word + 1u + (in_block >> 2u)],
            in_block,
        );
    }
    if (params._pad0 == 2u) {
        let sb_idx = idx >> 6u;
        let in_sb = idx & 63u;
        let base_word = sb_idx * 9u;
        return decode_q4_0_elem(
            in_k_words[base_word],
            in_k_words[base_word + 1u + (in_sb >> 3u)],
            in_sb,
        );
    }
    return decode_fp8_word(in_k_words[idx >> 2u], idx, params.k_scale);
//!else
    return decode_bf16_word(in_k_words[idx >> 1u], idx);
//!endif
}

/// Packed V: element `idx` of the flattened `[seq_len, num_kv_heads, head_dim]` cache.
fn load_v(idx: u32) -> f32 {
//!if IS_FP8
    if (params._pad0 == 1u) {
        let block_idx = idx >> 5u;
        let in_block = idx & 31u;
        let base_word = block_idx * 9u;
        return decode_q8_0_elem(
            in_v_words[base_word],
            in_v_words[base_word + 1u + (in_block >> 2u)],
            in_block,
        );
    }
    if (params._pad0 == 2u) {
        let sb_idx = idx >> 6u;
        let in_sb = idx & 63u;
        let base_word = sb_idx * 9u;
        return decode_q4_0_elem(
            in_v_words[base_word],
            in_v_words[base_word + 1u + (in_sb >> 3u)],
            in_sb,
        );
    }
    return decode_fp8_word(in_v_words[idx >> 2u], idx, params.v_scale);
//!else
    return decode_bf16_word(in_v_words[idx >> 1u], idx);
//!endif
}

@compute @workgroup_size(WORKGROUP_SIZE)
//!if IS_FP8
fn gqa_decode_fp8_e4m3_kernel(
//!else
fn gqa_decode_bf16_kernel(
//!endif
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32,
    @builtin(subgroup_size) sg_size: u32,
//!endif
) {
//!if INDIRECT_POS
    let active_seq_len = select(
        step_words[1u],
        min(step_words[1u], params.cap_tokens),
        params.cap_tokens > 0u,
    );
//!else
    let active_seq_len = params.seq_len;
//!endif
    let attn = GqaParams(
        active_seq_len,
        params.num_heads,
        params.num_kv_heads,
        params.head_dim,
        params.scale,
        params.softcap,
        params.sliding_window,
    );
//!if SUBGROUP
    gqa_decode_head(attn, wid.x, lid.x, lane_id, sg_size);
//!else
    gqa_decode_head(attn, wid.x, lid.x);
//!endif
}

//!if !INDIRECT_POS
/// Chunked prefill over the packed cache (`gqa_prefill_chunk_head`): workgroup `(h, r)` attends
/// query head `h` of chunk row `r`, the chunk being the last `num_workgroups.y` tokens of the
/// `params.seq_len`-token history.
@compute @workgroup_size(WORKGROUP_SIZE)
//!if IS_FP8
fn gqa_prefill_chunk_fp8_e4m3_kernel(
//!else
fn gqa_prefill_chunk_bf16_kernel(
//!endif
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let attn = GqaParams(
        params.seq_len,
        params.num_heads,
        params.num_kv_heads,
        params.head_dim,
        params.scale,
        params.softcap,
        params.sliding_window,
    );
    gqa_prefill_chunk_head(attn, wid.x, wid.y, num_wg.y, lid.x);
}
//!endif

//!else

//!include "./include/online_softmax.tmpl.wgsl" with Scalar = f32, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = false

struct MlaKvQuantParams {
    seq_len: u32,
    num_heads: u32,
    kv_lora_rank: u32,
    qk_nope_dim: u32,
    qk_rope_dim: u32,
    v_head_dim: u32,
    scale: f32,
    kv_scale: f32,
}

var<push_constant> params: MlaKvQuantParams;

@group(0) @binding(0) var<storage, read> in_q: array<f32>;
@group(0) @binding(1) var<storage, read> kv_cache_words: array<u32>;
@group(0) @binding(2) var<storage, read> kv_b_proj: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_attn: array<f32>;
//!if INDIRECT_POS
@group(0) @binding(4) var<storage, read> step_words: array<u32>;
//!endif

var<workgroup> qc: array<f32, 512>;
var<workgroup> c_weighted: array<f32, 512>;
var<workgroup> sh_q_nope: array<f32, 128>;
var<workgroup> sh_q_rope: array<f32, 64>;

@compute @workgroup_size(WORKGROUP_SIZE)
//!if IS_FP8
fn mla_decode_absorbed_fp8_e4m3_kernel(
//!else
fn mla_decode_absorbed_bf16_kernel(
//!endif
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let head = wid.x;
    let tid = lid.x;
    if (head >= params.num_heads) {
        return;
    }

    let kv_rank = params.kv_lora_rank;
    let nope_dim = params.qk_nope_dim;
    let rope_dim = params.qk_rope_dim;
    let v_dim = params.v_head_dim;
    let q_head_dim = nope_dim + rope_dim;
    let kv_head_dim = nope_dim + v_dim;
    let cache_stride = kv_rank + rope_dim;

    let q_base = head * q_head_dim;
    for (var i = tid; i < nope_dim; i += WORKGROUP_SIZE) {
        sh_q_nope[i] = in_q[q_base + i];
    }
    for (var i = tid; i < rope_dim; i += WORKGROUP_SIZE) {
        sh_q_rope[i] = in_q[q_base + nope_dim + i];
    }
    workgroupBarrier();

    // Stage 1: absorb q_nope into kv_b_proj -> qc[512]
    let head_proj_base = head * kv_head_dim;
    for (var j = tid; j < kv_rank; j += WORKGROUP_SIZE) {
        var sum = 0.0;
        let col_base = head_proj_base * kv_rank + j;
        for (var d = 0u; d < nope_dim; d = d + 1u) {
            sum += sh_q_nope[d] * kv_b_proj[col_base + d * kv_rank];
        }
        qc[j] = sum;
        c_weighted[j] = 0.0;
    }

    if (tid == 0u) {
        max_score = NEG_INF;
        sum_exp = 0.0;
    }
    workgroupBarrier();

    // Stage 2: stream over quantized latent cache
//!if INDIRECT_POS
    let active_seq_len = step_words[1u];
//!else
    let active_seq_len = params.seq_len;
//!endif
    for (var t = 0u; t < active_seq_len; t = t + 1u) {
        let tok_base = t * cache_stride;
        var thread_dot = 0.0;
        for (var j = tid; j < kv_rank; j += WORKGROUP_SIZE) {
            let elem_idx = tok_base + j;
//!if IS_FP8
            let c_val = decode_fp8_word(kv_cache_words[elem_idx >> 2u], elem_idx, params.kv_scale);
//!else
            let c_val = decode_bf16_word(kv_cache_words[elem_idx >> 1u], elem_idx);
//!endif
            thread_dot += qc[j] * c_val;
        }
        let rope_base = tok_base + kv_rank;
        for (var r = tid; r < rope_dim; r += WORKGROUP_SIZE) {
            let elem_idx = rope_base + r;
//!if IS_FP8
            let kr_val = decode_fp8_word(kv_cache_words[elem_idx >> 2u], elem_idx, params.kv_scale);
//!else
            let kr_val = decode_bf16_word(kv_cache_words[elem_idx >> 1u], elem_idx);
//!endif
            thread_dot += sh_q_rope[r] * kr_val;
        }

        let dot_total = attention_dot_reduce(thread_dot, tid);
        let step = online_softmax_step(dot_total, params.scale, 0.0, max_score, sum_exp);
        apply_softmax_step(step, tid);

        let alpha = wg_alpha;
        let beta = wg_beta;
        for (var j = tid; j < kv_rank; j += WORKGROUP_SIZE) {
            let elem_idx = tok_base + j;
//!if IS_FP8
            let c_val = decode_fp8_word(kv_cache_words[elem_idx >> 2u], elem_idx, params.kv_scale);
//!else
            let c_val = decode_bf16_word(kv_cache_words[elem_idx >> 1u], elem_idx);
//!endif
            c_weighted[j] = c_weighted[j] * alpha + beta * c_val;
        }
        workgroupBarrier();
    }

    // Stage 3: project c_weighted[512] through W_UV -> out_attn[128]
    let inv_sum_exp = 1.0 / (sum_exp + EPS_SUM);
    let out_base = head * v_dim;
    let v_proj_base = head_proj_base + nope_dim;
    for (var d = tid; d < v_dim; d += WORKGROUP_SIZE) {
        var sum = 0.0;
        let row_offset = (v_proj_base + d) * kv_rank;
        for (var j = 0u; j < kv_rank; j = j + 1u) {
            sum += c_weighted[j] * kv_b_proj[row_offset + j];
        }
        out_attn[out_base + d] = sum * inv_sum_exp;
    }
}

//!endif
