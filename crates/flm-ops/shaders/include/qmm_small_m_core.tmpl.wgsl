/*! ---
name: qmm_small_m_core
description: "Regime A small-batch (M in 2..=MAX_M) 4-bit affine GEMM core shared by qmm_small_m (dense) and gather_qmm_small_m (expert-union MoE, IS_MOE). Supports USE_Q8_1_ACTIVATION (L110.A.2)."
params:
  - WORKGROUP_SIZE = u32
  - QUANT_GROUP_SIZE = u32
  - MAX_M = u32
  - IS_MOE = bool
  - USE_Q8_1_ACTIVATION = bool
  - HAS_PACKED_DOT4 = bool
  - PACKED_SB = bool := false
--- */

fn small_m_load_sb(g_idx: u32) -> vec2<f32> {
//!if PACKED_SB
    let sb = packed_sb[g_idx];
    return vec2<f32>(bitcast<f32>(sb << 16u), bitcast<f32>(sb & 0xFFFF0000u));
//!else
    return vec2<f32>(f32(scales[g_idx]), f32(biases[g_idx]));
//!endif
}

/// Nibble geometry of the MLX affine 4-bit format: eight LSB-first codes per u32.
const SMALL_M_NIBBLES_PER_WORD: u32 = 8u;
const SMALL_M_NIBBLE_BITS: u32 = 4u;
const SMALL_M_NIBBLE_MASK: u32 = 0xFu;

/// Per-token partials staged by every thread: token-major, `WORKGROUP_SIZE` lanes each.
var<workgroup> wg_acc: array<f32, MAX_M * WORKGROUP_SIZE>;

//!if USE_Q8_1_ACTIVATION
//!include "./quant.tmpl.wgsl" with HAS_PACKED_DOT4 = HAS_PACKED_DOT4

var<workgroup> shared_q8: array<u32, 512>;
var<workgroup> wg_acc_i32: array<i32, MAX_M * WORKGROUP_SIZE>;

/// Optimisation barrier for the Q8_1 float epilogue: pins every f32 rounding step so the
/// driver compiler cannot fuse `a * b + c` into an FMA (Metal via MoltenVK compiles with fast
/// math and otherwise contracts the epilogue, drifting the result by a few ULP from the CPU
/// reference). `opaque_word` is the raw `d` word of the activation block, loaded from memory,
/// so the predicate cannot be folded at compile time. Only the all-ones bit pattern (a NaN
/// that `quantize_q8_1` never emits) flips the mask, and flipping a NaN's low bit still yields
/// a NaN, so the value is unchanged for every input.
fn q8_epilogue_barrier(v: f32, opaque_word: u32) -> f32 {
    let mask: u32 = select(0u, 1u, opaque_word == 0xFFFFFFFFu);
    return bitcast<f32>(bitcast<u32>(v) ^ mask);
}
//!endif

/// Accumulates weight row `weight_row` against the first `m_count` token activations and
/// publishes this thread's partials into `wg_acc`; the caller issues the `workgroupBarrier()`.
///
/// Under `IS_MOE`, bit `m` of `active_mask` selects the tokens routed to this expert; the
/// others keep a zero partial.
///
/// The partials never cross a function boundary as an `array<f32, MAX_M>` value: SPIRV-Cross
/// (MoltenVK) aborts the SPIR-V -> MSL conversion with "Unknown storage class used for copying
/// arrays" when it forwards such a call whose operands all derive from push-constant or
/// workgroup loads.
fn small_m_stage_row_partials(
    weight_row: u32,
    tid: u32,
    m_count: u32,
//!if IS_MOE
    active_mask: u32,
//!endif
) {
    let in_feat = params.in_features;
    let words_per_row = in_feat / SMALL_M_NIBBLES_PER_WORD;
    let groups_per_row = in_feat / QUANT_GROUP_SIZE;

    var acc: array<f32, MAX_M>;
    for (var m = 0u; m < MAX_M; m = m + 1u) {
        acc[m] = 0.0;
    }

//!if USE_Q8_1_ACTIVATION
    var acc_i32: array<i32, MAX_M>;
    for (var m = 0u; m < MAX_M; m = m + 1u) {
        acc_i32[m] = 0;
    }
    let blocks_per_row = (in_feat + 31u) / 32u;
    var tile_base: u32 = 0u;
    while (tile_base < blocks_per_row) {
        let tile_blocks = min(WORKGROUP_SIZE, blocks_per_row - tile_base);
        let tile_q8_words = tile_blocks * 8u;

        for (var m = 0u; m < m_count; m = m + 1u) {
            var s_idx = tid;
            let token_block_base = m * blocks_per_row + tile_base;
            while (s_idx < tile_q8_words) {
                let b = s_idx / 8u;
                let w = s_idx % 8u;
                shared_q8[s_idx] = in_q8[(token_block_base + b) * 10u + w];
                s_idx = s_idx + WORKGROUP_SIZE;
            }
            workgroupBarrier();

            if (tid < tile_blocks) {
                let blk_idx = tile_base + tid;
                let g_idx = weight_row * groups_per_row + ((blk_idx * 32u) / QUANT_GROUP_SIZE);
                let sb_pair = small_m_load_sb(g_idx);
                let scale = sb_pair.x;
                let bias = sb_pair.y;
                let w_base = weight_row * words_per_row + blk_idx * 4u;
                let q8_sh_base = tid * 8u;

                var blk_i32: i32 = 0;
                for (var sub_w: u32 = 0u; sub_w < 4u; sub_w = sub_w + 1u) {
                    let w_word = w_q[w_base + sub_w];
                    let x_lo = shared_q8[q8_sh_base + sub_w * 2u];
                    let x_hi = shared_q8[q8_sh_base + sub_w * 2u + 1u];
                    blk_i32 = blk_i32 + q8_dot8_word(w_word, x_lo, x_hi);
                }

                let d_word = in_q8[(token_block_base + tid) * 10u + 8u];
                let d_x = bitcast<f32>(d_word);
                let sum_x = bitcast<f32>(in_q8[(token_block_base + tid) * 10u + 9u]);
                // L110.A.1 epilogue `(scale * d_x) * f32(dot) + bias * sum_x`, rounded after
                // every operation exactly like `cpu_gather_qmm_q8_1_reference` (and like
                // qgemv_core, whose shared-memory staging already splits these steps).
                let eff_scale = q8_epilogue_barrier(scale * d_x, d_word);
                let prod_w = q8_epilogue_barrier(eff_scale * f32(blk_i32), d_word);
                let prod_b = q8_epilogue_barrier(bias * sum_x, d_word);
                let blk_val = q8_epilogue_barrier(prod_w + prod_b, d_word);
//!if IS_MOE
                if ((active_mask & (1u << m)) != 0u) {
                    acc[m] = acc[m] + blk_val;
                    acc_i32[m] = acc_i32[m] + blk_i32;
                }
//!else
                acc[m] = acc[m] + blk_val;
                acc_i32[m] = acc_i32[m] + blk_i32;
//!endif
            }
            workgroupBarrier();
        }
        tile_base = tile_base + WORKGROUP_SIZE;
    }
    for (var m = 0u; m < m_count; m = m + 1u) {
        wg_acc_i32[m * WORKGROUP_SIZE + tid] = acc_i32[m];
    }
//!else
    for (var w_idx = tid; w_idx < words_per_row; w_idx = w_idx + WORKGROUP_SIZE) {
        let col_base = w_idx * SMALL_M_NIBBLES_PER_WORD;
        let g_idx = weight_row * groups_per_row + (col_base / QUANT_GROUP_SIZE);
        let sb_pair = small_m_load_sb(g_idx);
        let scale = sb_pair.x;
        let bias = sb_pair.y;
        let packed = w_q[weight_row * words_per_row + w_idx];

        for (var nib = 0u; nib < SMALL_M_NIBBLES_PER_WORD; nib = nib + 1u) {
            let q = f32((packed >> (nib * SMALL_M_NIBBLE_BITS)) & SMALL_M_NIBBLE_MASK);
            let w_val = q * scale + bias;
            let col = col_base + nib;
            for (var m = 0u; m < m_count; m = m + 1u) {
//!if IS_MOE
                if ((active_mask & (1u << m)) != 0u) {
                    let x_val = f32(in_x[m * in_feat + col]);
                    acc[m] = acc[m] + x_val * w_val;
                }
//!else
                let x_val = f32(in_x[m * in_feat + col]);
                acc[m] = acc[m] + x_val * w_val;
//!endif
            }
        }
    }
//!endif
    for (var m = 0u; m < m_count; m = m + 1u) {
        wg_acc[m * WORKGROUP_SIZE + tid] = acc[m];
    }
}

/// Serial sum of token `m`'s staged partials in lane order (matches the CPU reference).
fn small_m_token_sum(m: u32) -> f32 {
    var sum = 0.0;
    for (var lane = 0u; lane < WORKGROUP_SIZE; lane = lane + 1u) {
        sum = sum + wg_acc[m * WORKGROUP_SIZE + lane];
    }
    return sum;
}

//!if USE_Q8_1_ACTIVATION
fn small_m_token_sum_i32(m: u32) -> i32 {
    var sum: i32 = 0;
    for (var lane = 0u; lane < WORKGROUP_SIZE; lane = lane + 1u) {
        sum = sum + wg_acc_i32[m * WORKGROUP_SIZE + lane];
    }
    return sum;
}
//!endif
