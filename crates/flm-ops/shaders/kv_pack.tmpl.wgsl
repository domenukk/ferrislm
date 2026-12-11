/*! ---
name: kv_pack
description: "Packs f32 KV cache activations into BF16 (2 values/word), FP8 E4M3 (4 values/word), or Q4_0 (9 words/64 values) on GPU"
params:
  - WORKGROUP_SIZE = u32
  - IS_FP8 = bool
  - IS_Q4_0 = bool := false
  - INDIRECT_POS = bool := false
test-matrix:
  - { WORKGROUP_SIZE: 64, IS_FP8: false }
  - { WORKGROUP_SIZE: 64, IS_FP8: true }
  - { WORKGROUP_SIZE: 64, IS_FP8: false, IS_Q4_0: true }
  - { WORKGROUP_SIZE: 64, IS_FP8: false, INDIRECT_POS: true }
  - { WORKGROUP_SIZE: 64, IS_FP8: true, INDIRECT_POS: true }
  - { WORKGROUP_SIZE: 64, IS_FP8: false, IS_Q4_0: true, INDIRECT_POS: true }
--- */

//!if INDIRECT_POS
struct PackKvParams {
    num_elements: u32,
    base_word_offset: u32,
    cap_tokens: u32,
    words_per_token: u32,
}
//!else
struct PackKvParams {
    num_elements: u32,
    out_word_offset: u32,
}
//!endif
var<push_constant> params: PackKvParams;

@group(0) @binding(0) var<storage, read> in_f32: array<f32>;
@group(0) @binding(1) var<storage, read_write> out_words: array<u32>;
//!if INDIRECT_POS
@group(0) @binding(2) var<storage, read> step_words: array<u32>;
//!endif

fn resolve_out_word_offset() -> u32 {
//!if INDIRECT_POS
    let cur_pos = step_words[0u];
    let cur_slot = select(cur_pos, cur_pos % params.cap_tokens, params.cap_tokens > 0u);
    return params.base_word_offset + cur_slot * params.words_per_token;
//!else
    return params.out_word_offset;
//!endif
}

//!if IS_Q4_0

//!include "./include/bf16_pack.tmpl.wgsl"

const Q4_0_SUPERBLOCK_ELEMS: u32 = 64u;
const Q4_0_SUBBLOCK_ELEMS: u32 = 32u;
const Q4_0_WORDS_PER_SUPERBLOCK: u32 = 9u;
const Q4_0_WORDS_PER_SUBBLOCK: u32 = 4u;
const Q4_0_LANES_PER_WORD: u32 = 8u;
const Q4_MIN_INT: f32 = -8.0;
const Q4_MAX_INT: f32 = 7.0;
const Q4_BIAS: i32 = 8;

fn round_ties_away(x: f32) -> f32 {
    return select(ceil(x - 0.5), floor(x + 0.5), x >= 0.0);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let sb_idx = gid.x;
    let total_sbs = (params.num_elements + Q4_0_SUPERBLOCK_ELEMS - 1u) / Q4_0_SUPERBLOCK_ELEMS;
    if (sb_idx >= total_sbs) {
        return;
    }
    let elem_base = sb_idx * Q4_0_SUPERBLOCK_ELEMS;
    var max0 = 0.0;
    var max1 = 0.0;
    for (var i = 0u; i < Q4_0_SUBBLOCK_ELEMS; i = i + 1u) {
        let idx0 = elem_base + i;
        if (idx0 < params.num_elements) {
            max0 = max(max0, abs(in_f32[idx0]));
        }
        let idx1 = idx0 + Q4_0_SUBBLOCK_ELEMS;
        if (idx1 < params.num_elements) {
            max1 = max(max1, abs(in_f32[idx1]));
        }
    }
    let raw_d0 = select(0.0, max0 / Q4_MAX_INT, max0 > 0.0);
    let raw_d1 = select(0.0, max1 / Q4_MAX_INT, max1 > 0.0);
    let scales_word = pack_f32_pair_to_bf16_u32(raw_d0, raw_d1);
    let d0 = bitcast<f32>((scales_word & 0xFFFFu) << 16u);
    let d1 = bitcast<f32>(scales_word & 0xFFFF0000u);
    let out_base = resolve_out_word_offset() + sb_idx * Q4_0_WORDS_PER_SUPERBLOCK;
    out_words[out_base] = scales_word;

    for (var sub = 0u; sub < 2u; sub = sub + 1u) {
        let d_val = select(d0, d1, sub == 1u);
        let inv = select(0.0, 1.0 / d_val, d_val > 0.0);
        let sub_elem_base = elem_base + sub * Q4_0_SUBBLOCK_ELEMS;
        let sub_word_base = out_base + 1u + sub * Q4_0_WORDS_PER_SUBBLOCK;
        for (var w = 0u; w < Q4_0_WORDS_PER_SUBBLOCK; w = w + 1u) {
            var packed_word = 0u;
            let w_base = sub_elem_base + w * Q4_0_LANES_PER_WORD;
            for (var lane = 0u; lane < Q4_0_LANES_PER_WORD; lane = lane + 1u) {
                let idx = w_base + lane;
                let v = select(0.0, in_f32[idx], idx < params.num_elements);
                let q = clamp(round_ties_away(v * inv), Q4_MIN_INT, Q4_MAX_INT);
                let nibble = u32(i32(q) + Q4_BIAS) & 0x0Fu;
                packed_word = packed_word | (nibble << (lane * 4u));
            }
            out_words[sub_word_base + w] = packed_word;
        }
    }
}

//!else
//!if IS_FP8

fn f32_to_fp8_e4m3_byte(val: f32) -> u32 {
    let bits = bitcast<u32>(val);
    let s = (bits >> 31u) & 1u;
    let sign_bit = s << 7u;
    let mag = abs(val);
    if (mag == 0.0 || (bits & 0x7F800000u) == 0x7F800000u) {
        return 0u;
    }
    let clamped_mag = min(mag, 448.0);
    let min_normal = 0.015625;
    if (clamped_mag < min_normal) {
        let sub = min(round(clamped_mag * 512.0), 7.0);
        let m = u32(sub);
        if (m == 0u) { return 0u; }
        return sign_bit | m;
    }
    let mag_bits = bitcast<u32>(clamped_mag);
    let f32_exp = i32((mag_bits >> 23u) & 0xFFu) - 127;
    let biased_e4m3 = clamp(f32_exp + 7, 1, 15);
    let scale = bitcast<f32>(u32(biased_e4m3 - 7 + 127) << 23u);
    let norm_mant = ((clamped_mag / scale) - 1.0) * 8.0;
    var m = u32(clamp(round(norm_mant), 0.0, 8.0));
    var e = u32(biased_e4m3);
    if (m == 8u) {
        if (e < 15u) {
            e = e + 1u;
            m = 0u;
        } else {
            m = 6u;
        }
    }
    if (e == 15u && m >= 7u) {
        m = 6u;
    }
    return sign_bit | (e << 3u) | (m & 7u);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let word_idx = gid.x;
    let total_words = (params.num_elements + 3u) / 4u;
    if (word_idx >= total_words) {
        return;
    }
    let elem_idx = word_idx * 4u;
    var word = 0u;
    for (var b = 0u; b < 4u; b = b + 1u) {
        var v = 0.0;
        if (elem_idx + b < params.num_elements) {
            v = in_f32[elem_idx + b];
        }
        let code = f32_to_fp8_e4m3_byte(v);
        word = word | (code << (b * 8u));
    }
    out_words[resolve_out_word_offset() + word_idx] = word;
}

//!else

//!include "./include/bf16_pack.tmpl.wgsl"

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let word_idx = gid.x;
    let total_words = (params.num_elements + 1u) / 2u;
    if (word_idx >= total_words) {
        return;
    }
    let elem_idx = word_idx * 2u;
    let v0 = in_f32[elem_idx];
    var v1 = 0.0;
    if (elem_idx + 1u < params.num_elements) {
        v1 = in_f32[elem_idx + 1u];
    }
    out_words[resolve_out_word_offset() + word_idx] = pack_f32_pair_to_bf16_u32(v0, v1);
}

//!endif
//!endif
