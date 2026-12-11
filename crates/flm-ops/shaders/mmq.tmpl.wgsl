/*! ---
name: mmq
description: "Workgroup-tiled integer dot-product MMQ (M > 8) over BlockQ8_1 activations and 4-bit weights (Affine4/Q4_0, Q4_K, IQ4_NL) using dot4I8Packed (L137.A.1). Tile geometry, Q8_1 staging, the packed dot and the write-back are shared with mmq_kquant through mmq_tile_core (L148.A.1)."
types:
  - Scalar = enum(f32, f16)
params:
  - TILE_M = u32
  - TILE_N = u32
  - QUANT_GROUP_SIZE = u32
  - HAS_PACKED_DOT4 = bool
  - WITH_BIAS = bool
  - PACKED_SB = bool := false
test-matrix:
  - { Scalar: f32, TILE_M: 32, TILE_N: 32, QUANT_GROUP_SIZE: 64, HAS_PACKED_DOT4: true, WITH_BIAS: false, PACKED_SB: false }
  - { Scalar: f32, TILE_M: 32, TILE_N: 32, QUANT_GROUP_SIZE: 64, HAS_PACKED_DOT4: false, WITH_BIAS: false, PACKED_SB: false }
  - { Scalar: f16, TILE_M: 32, TILE_N: 32, QUANT_GROUP_SIZE: 64, HAS_PACKED_DOT4: true, WITH_BIAS: true, PACKED_SB: false }
  - { Scalar: f32, TILE_M: 32, TILE_N: 32, QUANT_GROUP_SIZE: 64, HAS_PACKED_DOT4: true, WITH_BIAS: false, PACKED_SB: true }
  - { Scalar: f32, TILE_M: 32, TILE_N: 32, QUANT_GROUP_SIZE: 64, HAS_PACKED_DOT4: false, WITH_BIAS: false, PACKED_SB: true }
  - { Scalar: f16, TILE_M: 32, TILE_N: 32, QUANT_GROUP_SIZE: 64, HAS_PACKED_DOT4: true, WITH_BIAS: true, PACKED_SB: true }
--- */

struct MmqParams {
    m: u32,
    n: u32,
    k: u32,
    block_format: u32,
}

var<push_constant> params: MmqParams;

@group(0) @binding(0) var<storage, read> in_q8: array<u32>;
@group(0) @binding(1) var<storage, read> w_q: array<u32>;
//!include "./include/q4_sb_out_bindings.tmpl.wgsl" with Scalar = Scalar, PACKED_SB = PACKED_SB, WITH_BIAS = WITH_BIAS

//!include "./include/mmq_tile_core.tmpl.wgsl" with Scalar = Scalar, TILE_M = TILE_M, TILE_N = TILE_N, HAS_PACKED_DOT4 = HAS_PACKED_DOT4, WITH_BIAS = WITH_BIAS
//!include "./include/kquant_common.tmpl.wgsl"

const W_WORDS_PER_BLOCK: u32 = 4u;
const NIBBLES_PER_WORD: u32 = 8u;

const TILE_W_I8X4_WORDS: u32 = TILE_N * Q8_I8X4_PER_BLOCK;

const BLOCK_FORMAT_IQ4_NL: u32 = 2u;

var<workgroup> tile_w_i8x4: array<u32, TILE_W_I8X4_WORDS>;
var<workgroup> tile_w_scale: array<f32, TILE_N>;
var<workgroup> tile_w_bias: array<f32, TILE_N>;

fn unpack_u4_lo_i8x4(w_u32: u32) -> u32 {
    let even_nibbles = w_u32 & 0x0F0F0F0Fu;
    let odd_nibbles = (w_u32 >> 4u) & 0x0F0F0F0Fu;
    return (even_nibbles & 0x00FFu)
        | ((odd_nibbles & 0x00FFu) << 8u)
        | (((even_nibbles >> 8u) & 0x00FFu) << 16u)
        | (((odd_nibbles >> 8u) & 0x00FFu) << 24u);
}

fn unpack_u4_hi_i8x4(w_u32: u32) -> u32 {
    let even_nibbles = w_u32 & 0x0F0F0F0Fu;
    let odd_nibbles = (w_u32 >> 4u) & 0x0F0F0F0Fu;
    return ((even_nibbles >> 16u) & 0x00FFu)
        | (((odd_nibbles >> 16u) & 0x00FFu) << 8u)
        | (((even_nibbles >> 24u) & 0x00FFu) << 16u)
        | (((odd_nibbles >> 24u) & 0x00FFu) << 24u);
}

fn unpack_iq4_nl_quad(w_u32: u32, base_nib: u32) -> u32 {
    let b0 = u32(K_IQ4_NL[(w_u32 >> ((base_nib + 0u) * 4u)) & 0xFu]) & 0xFFu;
    let b1 = u32(K_IQ4_NL[(w_u32 >> ((base_nib + 1u) * 4u)) & 0xFu]) & 0xFFu;
    let b2 = u32(K_IQ4_NL[(w_u32 >> ((base_nib + 2u) * 4u)) & 0xFu]) & 0xFFu;
    let b3 = u32(K_IQ4_NL[(w_u32 >> ((base_nib + 3u) * 4u)) & 0xFu]) & 0xFFu;
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}

@compute @workgroup_size(WG_X, WG_Y, 1)
fn mmq_4bit_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.y * WG_X + lid.x;
    let num_k_blocks = (params.k + Q8_BLOCK_ELEMS - 1u) / Q8_BLOCK_ELEMS;
    let u32_per_row = params.k / NIBBLES_PER_WORD;
    let num_groups_per_row = params.k / QUANT_GROUP_SIZE;

    var acc: array<f32, THREAD_ACC>;
    for (var i = 0u; i < THREAD_ACC; i = i + 1u) {
        acc[i] = 0.0;
    }

    for (var blk_k = 0u; blk_k < num_k_blocks; blk_k = blk_k + 1u) {
        // 1. Collaboratively stage TILE_M BlockQ8_1 activation records into workgroup memory.
        mmq_stage_x_tile(tid, wid.y * TILE_M, params.m, num_k_blocks, blk_k);

        // 2. Collaboratively unpack TILE_N weight blocks (4 u32 -> 8 i8x4 words) + scale/bias.
        for (var w_idx = tid; w_idx < TILE_N * W_WORDS_PER_BLOCK; w_idx = w_idx + NUM_THREADS) {
            let local_n = w_idx / W_WORDS_PER_BLOCK;
            let sub_w = w_idx % W_WORDS_PER_BLOCK;
            let gn = wid.x * TILE_N + local_n;
            let dst_i8x4 = local_n * 8u + sub_w * 2u;

            if (gn < params.n) {
                let w_word = w_q[gn * u32_per_row + blk_k * W_WORDS_PER_BLOCK + sub_w];
                if (params.block_format == BLOCK_FORMAT_IQ4_NL) {
                    tile_w_i8x4[dst_i8x4] = unpack_iq4_nl_quad(w_word, 0u);
                    tile_w_i8x4[dst_i8x4 + 1u] = unpack_iq4_nl_quad(w_word, 4u);
                } else {
                    tile_w_i8x4[dst_i8x4] = unpack_u4_lo_i8x4(w_word);
                    tile_w_i8x4[dst_i8x4 + 1u] = unpack_u4_hi_i8x4(w_word);
                }
            } else {
                tile_w_i8x4[dst_i8x4] = 0u;
                tile_w_i8x4[dst_i8x4 + 1u] = 0u;
            }
        }

        for (var n_idx = tid; n_idx < TILE_N; n_idx = n_idx + NUM_THREADS) {
            let gn = wid.x * TILE_N + n_idx;
            if (gn < params.n) {
                let g_idx = (blk_k * Q8_BLOCK_ELEMS) / QUANT_GROUP_SIZE;
                let sb_val = gemm_load_sb(gn * num_groups_per_row + g_idx);
                tile_w_scale[n_idx] = sb_val.x;
                if (params.block_format == BLOCK_FORMAT_IQ4_NL) {
                    tile_w_bias[n_idx] = 0.0;
                } else {
                    tile_w_bias[n_idx] = sb_val.y;
                }
            } else {
                tile_w_scale[n_idx] = 0.0;
                tile_w_bias[n_idx] = 0.0;
            }
        }

        workgroupBarrier();

        // 3. 4x4 register-blocked integer dot-product accumulation.
        let m_thread_base = lid.y * THREAD_M;
        let n_thread_base = lid.x * THREAD_N;

        for (var dm = 0u; dm < THREAD_M; dm = dm + 1u) {
            let local_m = m_thread_base + dm;
            let x_base = local_m * Q8_WORDS_PER_BLOCK;
            let x0 = tile_x_q8[x_base + 0u];
            let x1 = tile_x_q8[x_base + 1u];
            let x2 = tile_x_q8[x_base + 2u];
            let x3 = tile_x_q8[x_base + 3u];
            let x4 = tile_x_q8[x_base + 4u];
            let x5 = tile_x_q8[x_base + 5u];
            let x6 = tile_x_q8[x_base + 6u];
            let x7 = tile_x_q8[x_base + 7u];
            let d_x = bitcast<f32>(tile_x_q8[x_base + Q8_D_WORD]);
            let sum_x = bitcast<f32>(tile_x_q8[x_base + Q8_SUM_WORD]);

            for (var dn = 0u; dn < THREAD_N; dn = dn + 1u) {
                let local_n = n_thread_base + dn;
                let w_base = local_n * 8u;
                let dot_i32 = mmq_dot4_s8(tile_w_i8x4[w_base + 0u], x0)
                    + mmq_dot4_s8(tile_w_i8x4[w_base + 1u], x1)
                    + mmq_dot4_s8(tile_w_i8x4[w_base + 2u], x2)
                    + mmq_dot4_s8(tile_w_i8x4[w_base + 3u], x3)
                    + mmq_dot4_s8(tile_w_i8x4[w_base + 4u], x4)
                    + mmq_dot4_s8(tile_w_i8x4[w_base + 5u], x5)
                    + mmq_dot4_s8(tile_w_i8x4[w_base + 6u], x6)
                    + mmq_dot4_s8(tile_w_i8x4[w_base + 7u], x7);

                let s_w = tile_w_scale[local_n];
                let b_w = tile_w_bias[local_n];
                let reg_idx = dm * THREAD_N + dn;
                acc[reg_idx] = acc[reg_idx] + (s_w * d_x) * f32(dot_i32) + b_w * sum_x;
            }
        }

        workgroupBarrier();
    }

    // 4. Write 4x4 register tile back to global output C[M, N].
    mmq_store_tile(
        &acc,
        wid.y * TILE_M + lid.y * THREAD_M,
        wid.x * TILE_N + lid.x * THREAD_N,
        params.m,
        params.n,
    );
}
