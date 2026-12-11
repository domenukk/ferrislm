/*! ---
name: mmq_kquant
description: "Workgroup-tiled integer dot-product MMQ (M > 8) over BlockQ8_1 activations and native GGUF 256-weight K-quant / I-quant super-blocks (Q6_K, Q5_K, Q4_K, Q3_K, Q2_K, IQ4_XS) using dot4I8Packed. Every 32-weight Q8_1 activation block is paired with the KQ_SUBS_PER_Q8_BLOCK (1 or 2) weight sub-blocks it covers; the staged i8x4 weight words come from the shared kquant_block body, and the affine min term uses d_x * sum(i8) over exactly the sub-block's activations so 16-weight sub-blocks (Q6_K, Q3_K, Q2_K) keep their own scale and min. Compiled once per WeightScheme via SUB_BITS / HIGH_BITS / SCALE_BITS / HAS_MIN / LUT (L148.A.1)."
types:
  - Scalar = enum(f32, f16)
params:
  - TILE_M = u32
  - TILE_N = u32
  - HAS_PACKED_DOT4 = bool
  - WITH_BIAS = bool
  - SUB_BITS = u32
  - HIGH_BITS = u32
  - SCALE_BITS = u32
  - HAS_MIN = bool
  - LUT = bool
test-matrix:
  - { Scalar: f32, TILE_M: 32, TILE_N: 32, HAS_PACKED_DOT4: true, WITH_BIAS: false, SUB_BITS: 4, HIGH_BITS: 2, SCALE_BITS: 8, HAS_MIN: false, LUT: false }
  - { Scalar: f32, TILE_M: 32, TILE_N: 32, HAS_PACKED_DOT4: false, WITH_BIAS: false, SUB_BITS: 4, HIGH_BITS: 1, SCALE_BITS: 6, HAS_MIN: true, LUT: false }
  - { Scalar: f16, TILE_M: 32, TILE_N: 32, HAS_PACKED_DOT4: true, WITH_BIAS: true, SUB_BITS: 4, HIGH_BITS: 0, SCALE_BITS: 6, HAS_MIN: true, LUT: false }
  - { Scalar: f32, TILE_M: 32, TILE_N: 32, HAS_PACKED_DOT4: false, WITH_BIAS: false, SUB_BITS: 2, HIGH_BITS: 1, SCALE_BITS: 6, HAS_MIN: false, LUT: false }
  - { Scalar: f32, TILE_M: 32, TILE_N: 32, HAS_PACKED_DOT4: false, WITH_BIAS: true, SUB_BITS: 2, HIGH_BITS: 0, SCALE_BITS: 4, HAS_MIN: true, LUT: false }
  - { Scalar: f32, TILE_M: 32, TILE_N: 32, HAS_PACKED_DOT4: true, WITH_BIAS: false, SUB_BITS: 4, HIGH_BITS: 0, SCALE_BITS: 6, HAS_MIN: false, LUT: true }
--- */

struct MmqKquantParams {
    m: u32,
    n: u32,
    k: u32,
}

var<push_constant> params: MmqKquantParams;

@group(0) @binding(0) var<storage, read> in_q8: array<u32>;
@group(0) @binding(1) var<storage, read> w_q: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_c: array<Scalar>;
//!if WITH_BIAS
@group(0) @binding(3) var<storage, read> proj_bias: array<Scalar>;
//!endif

//!include "./include/mmq_tile_core.tmpl.wgsl" with Scalar = Scalar, TILE_M = TILE_M, TILE_N = TILE_N, HAS_PACKED_DOT4 = HAS_PACKED_DOT4, WITH_BIAS = WITH_BIAS
//!include "./include/kquant_common.tmpl.wgsl"
//!include "./include/kquant_block.tmpl.wgsl" with SUB_BITS = SUB_BITS, HIGH_BITS = HIGH_BITS, SCALE_BITS = SCALE_BITS, HAS_MIN = HAS_MIN, LUT = LUT

/// 8-weight chunks per 32-weight activation block.
const CHUNKS_PER_Q8_BLOCK: u32 = KQ_Q8_BLOCK_ELEMS / KQ_CHUNK_ELEMS;
/// Activation blocks per 256-weight super-block.
const Q8_BLOCKS_PER_SUPER_BLOCK: u32 = KQ_SUPER_BLOCK_ELEMS / KQ_Q8_BLOCK_ELEMS;
/// `i8x4` words per weight sub-block inside one activation block.
const W_I8X4_PER_SUB: u32 = Q8_I8X4_PER_BLOCK / KQ_SUBS_PER_Q8_BLOCK;
/// Four packed `i8` ones: `dot4I8Packed(x, ONES_I8X4)` is the signed byte sum of `x`.
const ONES_I8X4: u32 = 0x01010101u;

const TILE_W_I8X4_WORDS: u32 = TILE_N * Q8_I8X4_PER_BLOCK;
const TILE_W_SUBS: u32 = TILE_N * KQ_SUBS_PER_Q8_BLOCK;

var<workgroup> tile_w_i8x4: array<u32, TILE_W_I8X4_WORDS>;
var<workgroup> tile_w_scale: array<f32, TILE_W_SUBS>;
//!if HAS_MIN
var<workgroup> tile_w_min: array<f32, TILE_W_SUBS>;
//!endif

/// Raw block-byte word fetch consumed by `kquant_block`.
fn load_w_q_word(word_idx: u32) -> u32 {
    return w_q[word_idx];
}

/// Stages the `i8x4` weight words of activation block `blk_k` for the tile's `TILE_N` rows.
fn stage_weight_words(tid: u32, tile_n0: u32, blk_k: u32, num_superblocks: u32) {
    let sb_idx = blk_k / Q8_BLOCKS_PER_SUPER_BLOCK;
    let chunk0 = (blk_k % Q8_BLOCKS_PER_SUPER_BLOCK) * CHUNKS_PER_Q8_BLOCK;
    for (var idx = tid; idx < TILE_N * CHUNKS_PER_Q8_BLOCK; idx = idx + NUM_THREADS) {
        let local_n = idx / CHUNKS_PER_Q8_BLOCK;
        let q = idx % CHUNKS_PER_Q8_BLOCK;
        let gn = tile_n0 + local_n;
        let dst = local_n * Q8_I8X4_PER_BLOCK + q * 2u;
        if (gn < params.n) {
            let sb_byte = (gn * num_superblocks + sb_idx) * KQ_BYTES_PER_BLOCK;
            let chunk = chunk0 + q;
            let words = kq_chunk_i8x4(sb_byte, chunk / KQ_CHUNKS_PER_SUB, chunk % KQ_CHUNKS_PER_SUB);
            tile_w_i8x4[dst] = words.x;
            tile_w_i8x4[dst + 1u] = words.y;
        } else {
            tile_w_i8x4[dst] = 0u;
            tile_w_i8x4[dst + 1u] = 0u;
        }
    }
}

/// Stages the `(scale, min)` of every weight sub-block covered by activation block `blk_k`.
fn stage_weight_scales(tid: u32, tile_n0: u32, blk_k: u32, num_superblocks: u32) {
    let sb_idx = blk_k / Q8_BLOCKS_PER_SUPER_BLOCK;
    let j0 = (blk_k % Q8_BLOCKS_PER_SUPER_BLOCK) * KQ_SUBS_PER_Q8_BLOCK;
    for (var idx = tid; idx < TILE_W_SUBS; idx = idx + NUM_THREADS) {
        let local_n = idx / KQ_SUBS_PER_Q8_BLOCK;
        let s = idx % KQ_SUBS_PER_Q8_BLOCK;
        let gn = tile_n0 + local_n;
        if (gn < params.n) {
            let sb_byte = (gn * num_superblocks + sb_idx) * KQ_BYTES_PER_BLOCK;
            let sm = kq_scale_min(sb_byte, j0 + s);
            tile_w_scale[idx] = sm.scale;
//!if HAS_MIN
            tile_w_min[idx] = sm.min;
//!endif
        } else {
            tile_w_scale[idx] = 0.0;
//!if HAS_MIN
            tile_w_min[idx] = 0.0;
//!endif
        }
    }
}

/// Register-cached activation row of one staged 32-weight `Q8_1` block, reused across all `THREAD_N` columns.
struct MmqCachedActRow {
    words: array<u32, Q8_I8X4_PER_BLOCK>,
    d_x: f32,
//!if HAS_MIN
    sub_sum_x: array<f32, KQ_SUBS_PER_Q8_BLOCK>,
//!endif
}

fn load_cached_act_row(local_m: u32) -> MmqCachedActRow {
    let x_base = local_m * Q8_WORDS_PER_BLOCK;
    var row: MmqCachedActRow;
    for (var i: u32 = 0u; i < Q8_I8X4_PER_BLOCK; i = i + 1u) {
        row.words[i] = tile_x_q8[x_base + i];
    }
    row.d_x = bitcast<f32>(tile_x_q8[x_base + Q8_D_WORD]);
//!if HAS_MIN
    if (KQ_SUBS_PER_Q8_BLOCK == 1u) {
        row.sub_sum_x[0u] = bitcast<f32>(tile_x_q8[x_base + Q8_SUM_WORD]);
    } else {
        for (var s: u32 = 0u; s < KQ_SUBS_PER_Q8_BLOCK; s = s + 1u) {
            var sum_i32: i32 = 0;
            for (var w: u32 = 0u; w < W_I8X4_PER_SUB; w = w + 1u) {
                sum_i32 = sum_i32 + mmq_dot4_s8(ONES_I8X4, row.words[s * W_I8X4_PER_SUB + w]);
            }
            row.sub_sum_x[s] = row.d_x * f32(sum_i32);
        }
    }
//!endif
    return row;
}

/// Contribution of one `(row, local_n)` cell for the staged activation block: per sub-block
/// `scale * d_x * dot(w, x) - min * d_x * sum(x)`.
fn cell_row_contribution(row: MmqCachedActRow, local_n: u32) -> f32 {
    let w_base = local_n * Q8_I8X4_PER_BLOCK;
    var scaled_dot: f32 = 0.0;
//!if HAS_MIN
    var min_term: f32 = 0.0;
//!endif
    for (var s: u32 = 0u; s < KQ_SUBS_PER_Q8_BLOCK; s = s + 1u) {
        var dot_i32: i32 = 0;
        let sub_off = s * W_I8X4_PER_SUB;
        for (var w: u32 = 0u; w < W_I8X4_PER_SUB; w = w + 1u) {
            dot_i32 = dot_i32 + mmq_dot4_s8(tile_w_i8x4[w_base + sub_off + w], row.words[sub_off + w]);
        }
        let sub = local_n * KQ_SUBS_PER_Q8_BLOCK + s;
        scaled_dot = scaled_dot + tile_w_scale[sub] * f32(dot_i32);
//!if HAS_MIN
        min_term = min_term + tile_w_min[sub] * row.sub_sum_x[s];
//!endif
    }
//!if HAS_MIN
    return row.d_x * scaled_dot - min_term;
//!else
    return row.d_x * scaled_dot;
//!endif
}

@compute @workgroup_size(WG_X, WG_Y, 1)
fn mmq_kquant_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.y * WG_X + lid.x;
    let tile_m0 = wid.y * TILE_M;
    let tile_n0 = wid.x * TILE_N;
    let m_thread_base = lid.y * THREAD_M;
    let n_thread_base = lid.x * THREAD_N;
    let num_k_blocks = params.k / Q8_BLOCK_ELEMS;
    let num_superblocks = params.k / KQ_SUPER_BLOCK_ELEMS;

    var acc: array<f32, THREAD_ACC>;
    for (var i = 0u; i < THREAD_ACC; i = i + 1u) {
        acc[i] = 0.0;
    }

    for (var blk_k = 0u; blk_k < num_k_blocks; blk_k = blk_k + 1u) {
        // Stage one 32-wide activation block and the weight sub-blocks it covers, then
        // accumulate active rows of the thread's 4x4 register tile before the next block is staged.
        mmq_stage_x_tile(tid, tile_m0, params.m, num_k_blocks, blk_k);
        stage_weight_words(tid, tile_n0, blk_k, num_superblocks);
        stage_weight_scales(tid, tile_n0, blk_k, num_superblocks);
        workgroupBarrier();
        for (var dm = 0u; dm < THREAD_M; dm = dm + 1u) {
            if (tile_m0 + m_thread_base + dm < params.m) {
                let row = load_cached_act_row(m_thread_base + dm);
                for (var dn = 0u; dn < THREAD_N; dn = dn + 1u) {
                    let reg_idx = dm * THREAD_N + dn;
                    acc[reg_idx] = acc[reg_idx] + cell_row_contribution(row, n_thread_base + dn);
                }
            }
        }
        workgroupBarrier();
    }
    mmq_store_tile(&acc, tile_m0 + m_thread_base, tile_n0 + n_thread_base, params.m, params.n);
}
