/*! ---
name: qgemv_core
description: "The unified group-major quantized GEMV reduction core. Evaluates Q4WordDot partials over groups and applies affine scales/biases. Supports both dense and MoE layouts via IS_MOE, plus Q8_1 integer dot-product activation quantization via USE_Q8_1_ACTIVATION (L110.A.2) and Adreno uniform_texel_buffer 128-bit weight fetch via USE_TEXEL_BUFFER (L110.N.1). The Q4_K / IQ4_NL bodies reuse the kquant_common helpers shared with the K-quant family kernels (L148.A.1)."
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - NIBBLES_PER_WORD = u32
  - WORDS_PER_GROUP = u32
  - SUBGROUP = bool
  - IS_MOE = bool
  - USE_Q8_1_ACTIVATION = bool
  - HAS_PACKED_DOT4 = bool
  - USE_TEXEL_BUFFER = bool
  - PACKED_SB = bool := false
--- */

fn qgemv_load_sb_f32(sb_idx: u32) -> vec2<f32> {
//!if PACKED_SB
    let sb = packed_sb[sb_idx];
    return vec2<f32>(bitcast<f32>(sb << 16u), bitcast<f32>(sb & 0xFFFF0000u));
//!else
    return vec2<f32>(f32(scales[sb_idx]), f32(biases[sb_idx]));
//!endif
}

//!include "./addressing.tmpl.wgsl" with Scalar = Scalar
// `K_IQ4_NL`, `unpack_q4_k_scale_min` and `decode_iq4_nl_nibble` are shared with the K-quant
// family kernels (`qmv_kquant`, `mmq_kquant`, `kquant_block`) through one fragment (`L148.A.1`).
//!include "./kquant_common.tmpl.wgsl"

//!if USE_TEXEL_BUFFER
fn load_w_q_word(word_idx: u32) -> u32 {
    let texel: vec4<u32> = textureLoad(w_q_tex, i32(word_idx >> 2u), 0);
    return texel[word_idx & 3u];
}
//!else
fn load_w_q_word(word_idx: u32) -> u32 {
    return w_q[word_idx];
}
//!endif

//!if USE_Q8_1_ACTIVATION
//!include "./quant.tmpl.wgsl" with HAS_PACKED_DOT4 = HAS_PACKED_DOT4

var<workgroup> shared_q8: array<u32, 512>;
var<workgroup> shared_block_f32: array<f32, WORKGROUP_SIZE>;
var<workgroup> shared_block_i32: array<i32, WORKGROUP_SIZE>;

struct Q8RowReduction {
    f32_sum: f32,
    i32_sum: i32,
}

fn qgemv_reduce_dense_row_q8_1(
    out_row: u32,
    num_groups: u32,
    u32_per_row: u32,
    tid: u32,
) -> Q8RowReduction {
    let total_blocks = (params.in_features + 31u) / 32u;
    let row_u32 = out_row * u32_per_row;
    let row_sb = out_row * num_groups;

    var row_f32_acc: f32 = 0.0;
    var row_i32_acc: i32 = 0;
    var tile_base: u32 = 0u;

    while (tile_base < total_blocks) {
        let tile_blocks = min(WORKGROUP_SIZE, total_blocks - tile_base);
        let tile_q8_words = tile_blocks * 8u;

        var s_idx = tid;
        while (s_idx < tile_q8_words) {
            let b = s_idx / 8u;
            let w = s_idx % 8u;
            shared_q8[s_idx] = in_q8[(tile_base + b) * 10u + w];
            s_idx = s_idx + WORKGROUP_SIZE;
        }
        workgroupBarrier();

        var prod_w: f32 = 0.0;
        var prod_b: f32 = 0.0;
        var blk_i32: i32 = 0;

        if (tid < tile_blocks) {
            let blk_idx = tile_base + tid;
            let g = (blk_idx * 32u) / (WORDS_PER_GROUP * NIBBLES_PER_WORD);
            let w_base = row_u32 + blk_idx * 4u;
            let q8_sh_base = tid * 8u;

            for (var sub_w: u32 = 0u; sub_w < 4u; sub_w = sub_w + 1u) {
                let w_word = load_w_q_word(w_base + sub_w);
                let x_lo = shared_q8[q8_sh_base + sub_w * 2u];
                let x_hi = shared_q8[q8_sh_base + sub_w * 2u + 1u];
                blk_i32 = blk_i32 + q8_dot8_word(w_word, x_lo, x_hi);
            }

            let d_x = bitcast<f32>(in_q8[blk_idx * 10u + 8u]);
            let sum_x = bitcast<f32>(in_q8[blk_idx * 10u + 9u]);
            let sb_pair = qgemv_load_sb_f32(row_sb + g);
            let s_w = sb_pair.x;
            let b_w = sb_pair.y;
            let eff_scale = s_w * d_x;
            prod_w = eff_scale * f32(blk_i32);
            prod_b = b_w * sum_x;
        }

        shared_block_f32[tid] = prod_w;
        shared_block_i32[tid] = blk_i32;
        workgroupBarrier();

        if (tid < tile_blocks) {
            shared_block_f32[tid] = shared_block_f32[tid] + prod_b;
        }
        workgroupBarrier();

        if (tid == 0u) {
            for (var k: u32 = 0u; k < tile_blocks; k = k + 1u) {
                row_f32_acc = row_f32_acc + shared_block_f32[k];
                row_i32_acc = row_i32_acc + shared_block_i32[k];
            }
        }
        workgroupBarrier();

        tile_base = tile_base + WORKGROUP_SIZE;
    }

    return Q8RowReduction(row_f32_acc, row_i32_acc);
}
//!else
/// Decode and dot-product one 32-weight sub-block `j in 0..7` of a 144-byte (`36` `u32` words)
/// `Q4_K` super-block starting at `sb_base_u32` against `load_act8(base_col + ...)` (`L137.B.1`).
fn qgemv_decode_q4_k_subblock_dot(sb_base_u32: u32, j: u32, base_col: u32) -> f32 {
    let d_dmin = flm_unpack2x16float(load_w_q_word(sb_base_u32));
    let w0 = load_w_q_word(sb_base_u32 + 1u);
    let w1 = load_w_q_word(sb_base_u32 + 2u);
    let w2 = load_w_q_word(sb_base_u32 + 3u);
    let sc_m = unpack_q4_k_scale_min(j, w0, w1, w2);
    let eff_scale = d_dmin.x * f32(sc_m.x);
    let eff_min = d_dmin.y * f32(sc_m.y);

    let chunk = j >> 1u;
    let is_hi = (j & 1u) != 0u;
    let qs_base_u32 = sb_base_u32 + 4u + chunk * 8u;
    var acc: f32 = 0.0;
    for (var pair: u32 = 0u; pair < 4u; pair = pair + 1u) {
        let act8 = load_act8(base_col + pair * 8u);
        let packed_e = load_w_q_word(qs_base_u32 + pair * 2u);
        let packed_o = load_w_q_word(qs_base_u32 + pair * 2u + 1u);
        for (var b: u32 = 0u; b < 4u; b = b + 1u) {
            let byte_e = (packed_e >> (b * 8u)) & 0xFFu;
            let nib_e = select(byte_e & 0xFu, (byte_e >> 4u) & 0xFu, is_hi);
            acc = acc + (eff_scale * f32(nib_e) - eff_min) * f32(act8.lo[b]);

            let byte_o = (packed_o >> (b * 8u)) & 0xFFu;
            let nib_o = select(byte_o & 0xFu, (byte_o >> 4u) & 0xFu, is_hi);
            acc = acc + (eff_scale * f32(nib_o) - eff_min) * f32(act8.hi[b]);
        }
    }
    return acc;
}

/// Decode and dot-product one 32-weight `IQ4_NL` block (`f16` scale `d_bits_u32` + four `u32` words
/// `qs_base_u32..qs_base_u32 + 4`) against `load_act8(base_col + ...)` (`L137.B.1`).
fn qgemv_decode_iq4_nl_block_dot(d_bits_u32: u32, qs_base_u32: u32, base_col: u32) -> f32 {
    let d = flm_unpack2x16float(d_bits_u32).x;
    var acc: f32 = 0.0;
    for (var pair: u32 = 0u; pair < 2u; pair = pair + 1u) {
        let act_lo8 = load_act8(base_col + pair * 8u);
        let act_hi8 = load_act8(base_col + 16u + pair * 8u);
        let packed_e = load_w_q_word(qs_base_u32 + pair * 2u);
        let packed_o = load_w_q_word(qs_base_u32 + pair * 2u + 1u);
        for (var b: u32 = 0u; b < 4u; b = b + 1u) {
            let byte_e = (packed_e >> (b * 8u)) & 0xFFu;
            let w_e_lo = decode_iq4_nl_nibble(byte_e & 0xFu);
            let w_e_hi = decode_iq4_nl_nibble((byte_e >> 4u) & 0xFu);
            acc = acc + d * (w_e_lo * f32(act_lo8.lo[b]) + w_e_hi * f32(act_hi8.lo[b]));

            let byte_o = (packed_o >> (b * 8u)) & 0xFFu;
            let w_o_lo = decode_iq4_nl_nibble(byte_o & 0xFu);
            let w_o_hi = decode_iq4_nl_nibble((byte_o >> 4u) & 0xFu);
            acc = acc + d * (w_o_lo * f32(act_lo8.hi[b]) + w_o_hi * f32(act_hi8.hi[b]));
        }
    }
    return acc;
}

//!if IS_MOE
fn qgemv_reduce_moe_row(
    guard: MoeWindowGuard,
    out_row: u32,
    tid: u32,
//!if SUBGROUP
    lane_id: u32,
    sg_size: u32,
//!endif
) -> Scalar {
    var thread_acc = Scalar(0.0);
    let active_u32_per_row = guard.num_groups * WORDS_PER_GROUP;
    var w_idx = tid;
    let row_u32 = select(
        guard.moe_base_u32 + out_row * guard.u32_per_row,
        guard.offsets.base_u32,
        guard.is_slot_pool,
    );
    let row_sb = guard.moe_base_sb + out_row * guard.num_groups;

    while (w_idx < active_u32_per_row) {
        let g = word_to_group(w_idx, WORDS_PER_GROUP);
        let base_col = word_to_col(w_idx, NIBBLES_PER_WORD);
        let dot = q4_word_dot(load_w_q_word(row_u32 + w_idx), load_act8(base_col));
        var s: Scalar;
        var b: Scalar;
        if (guard.is_slot_pool) {
            s = slot_bf16(guard.offsets.slot_base_word, guard.offsets.local_s_byte + g * 2u);
            b = slot_bf16(guard.offsets.slot_base_word, guard.offsets.local_b_byte + g * 2u);
        } else {
            let sb_pair = qgemv_load_sb_f32(row_sb + g);
            s = Scalar(sb_pair.x);
            b = Scalar(sb_pair.y);
        }
        thread_acc += q4_affine(dot, s, b);
        w_idx += WORKGROUP_SIZE;
    }

//!if SUBGROUP
    return wg_reduce_sum(thread_acc, tid, lane_id, sg_size);
//!else
    return wg_reduce_sum(thread_acc, tid);
//!endif
}
//!else
fn qgemv_reduce_dense_row(
    out_row: u32,
    num_groups: u32,
    u32_per_row: u32,
    tid: u32,
//!if SUBGROUP
    lane_id: u32,
    sg_size: u32,
//!endif
) -> Scalar {
    var thread_acc = Scalar(0.0);
    let active_u32_per_row = num_groups * WORDS_PER_GROUP;
    var w_idx = tid;
    let row_u32 = out_row * u32_per_row;
    let row_sb = out_row * num_groups;

    if (WORDS_PER_GROUP == 36u) {
        var sb_sub = tid;
        let total_subblocks = num_groups * 8u;
        while (sb_sub < total_subblocks) {
            let sb_idx = sb_sub >> 3u;
            let j = sb_sub & 7u;
            let sb_base_u32 = row_u32 + sb_idx * 36u;
            let base_col = sb_idx * 256u + j * 32u;
            thread_acc += Scalar(qgemv_decode_q4_k_subblock_dot(sb_base_u32, j, base_col));
            sb_sub += WORKGROUP_SIZE;
        }
    } else if (WORDS_PER_GROUP == 9u) {
        var blk_idx = tid;
        while (blk_idx < num_groups) {
            let blk_base_u32 = row_u32 + blk_idx * 5u;
            let d_bits_u32 = load_w_q_word(blk_base_u32);
            let base_col = blk_idx * 32u;
            thread_acc += Scalar(qgemv_decode_iq4_nl_block_dot(d_bits_u32, blk_base_u32 + 1u, base_col));
            blk_idx += WORKGROUP_SIZE;
        }
    } else {
        while (w_idx < active_u32_per_row) {
            let g = word_to_group(w_idx, WORDS_PER_GROUP);
            let base_col = word_to_col(w_idx, NIBBLES_PER_WORD);
            let dot = q4_word_dot(load_w_q_word(row_u32 + w_idx), load_act8(base_col));
            let sb_pair = qgemv_load_sb_f32(row_sb + g);
            thread_acc += q4_affine(dot, Scalar(sb_pair.x), Scalar(sb_pair.y));
            w_idx += WORKGROUP_SIZE;
        }
    }

//!if SUBGROUP
    return wg_reduce_sum(thread_acc, tid, lane_id, sg_size);
//!else
    return wg_reduce_sum(thread_acc, tid);
//!endif
}
//!endif
//!endif
