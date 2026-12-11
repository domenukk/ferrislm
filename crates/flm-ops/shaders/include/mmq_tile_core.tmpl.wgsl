/*! ---
name: mmq_tile_core
description: "Shared scaffolding of the workgroup-tiled integer MMQ kernels (mmq, mmq_kquant): the 4x4 register-blocked thread geometry, the BlockQ8_1 record layout, the staged activation tile, the dot4I8Packed / portable signed-byte dot, and the guarded C[M, N] write-back with optional projection bias. Contract: the including module MUST declare `var<storage, read> in_q8: array<u32>`, `var<storage, read_write> out_c: array<Scalar>` and, when WITH_BIAS, `var<storage, read> proj_bias: array<Scalar>` (L137.A.1, L148.A.1)."
types:
  - Scalar = enum(f32, f16)
params:
  - TILE_M = u32
  - TILE_N = u32
  - HAS_PACKED_DOT4 = bool
  - WITH_BIAS = bool
--- */

/// Output rows owned by one thread.
const THREAD_M: u32 = 4u;
/// Output columns owned by one thread.
const THREAD_N: u32 = 4u;
const WG_X: u32 = TILE_N / THREAD_N;
const WG_Y: u32 = TILE_M / THREAD_M;
const NUM_THREADS: u32 = WG_X * WG_Y;
/// Register accumulators per thread (`THREAD_M * THREAD_N`).
const THREAD_ACC: u32 = THREAD_M * THREAD_N;

/// Activations per `BlockQ8_1` record.
const Q8_BLOCK_ELEMS: u32 = 32u;
/// `BlockQ8_1` record: 8 `i8x4` words + `f32 d` + `f32 d * sum(q)`.
const Q8_WORDS_PER_BLOCK: u32 = 10u;
/// Word index of `d` inside a `BlockQ8_1` record.
const Q8_D_WORD: u32 = 8u;
/// Word index of `d * sum(q)` inside a `BlockQ8_1` record.
const Q8_SUM_WORD: u32 = 9u;
/// `i8x4` words per `BlockQ8_1` record.
const Q8_I8X4_PER_BLOCK: u32 = 8u;

const TILE_X_Q8_WORDS: u32 = TILE_M * Q8_WORDS_PER_BLOCK;

var<workgroup> tile_x_q8: array<u32, TILE_X_Q8_WORDS>;

/// Signed 4 × `i8` dot product of two packed words.
fn mmq_dot4_s8(w_i8x4: u32, x_i8x4: u32) -> i32 {
//!if HAS_PACKED_DOT4
    return dot4I8Packed(w_i8x4, x_i8x4);
//!else
    let w_s32 = bitcast<i32>(w_i8x4);
    let x_s32 = bitcast<i32>(x_i8x4);
    let w0 = extractBits(w_s32, 0u, 8u);
    let w1 = extractBits(w_s32, 8u, 8u);
    let w2 = extractBits(w_s32, 16u, 8u);
    let w3 = extractBits(w_s32, 24u, 8u);
    let x0 = extractBits(x_s32, 0u, 8u);
    let x1 = extractBits(x_s32, 8u, 8u);
    let x2 = extractBits(x_s32, 16u, 8u);
    let x3 = extractBits(x_s32, 24u, 8u);
    return w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
//!endif
}

/// Collaboratively stages the `TILE_M` `BlockQ8_1` records of activation block `blk_k`
/// (rows `m_tile_base..`, zero beyond `m_total`) into `tile_x_q8`.
fn mmq_stage_x_tile(tid: u32, m_tile_base: u32, m_total: u32, num_k_blocks: u32, blk_k: u32) {
    for (var idx = tid; idx < TILE_X_Q8_WORDS; idx = idx + NUM_THREADS) {
        let local_m = idx / Q8_WORDS_PER_BLOCK;
        let word_in_blk = idx % Q8_WORDS_PER_BLOCK;
        let gm = m_tile_base + local_m;
        if (gm < m_total) {
            let src_blk = gm * num_k_blocks + blk_k;
            tile_x_q8[idx] = in_q8[src_blk * Q8_WORDS_PER_BLOCK + word_in_blk];
        } else {
            tile_x_q8[idx] = 0u;
        }
    }
}

/// Writes the thread's `THREAD_M x THREAD_N` register tile to `out_c[M, N]`, adding `proj_bias`
/// when WITH_BIAS; cells outside `(m_total, n_total)` are skipped.
fn mmq_store_tile(
    acc: ptr<function, array<f32, THREAD_ACC>>,
    gm_base: u32,
    gn_base: u32,
    m_total: u32,
    n_total: u32,
) {
    for (var dm = 0u; dm < THREAD_M; dm = dm + 1u) {
        let gm = gm_base + dm;
        if (gm < m_total) {
            for (var dn = 0u; dn < THREAD_N; dn = dn + 1u) {
                let gn = gn_base + dn;
                if (gn < n_total) {
                    var val = (*acc)[dm * THREAD_N + dn];
//!if WITH_BIAS
                    val = val + f32(proj_bias[gn]);
//!endif
                    out_c[gm * n_total + gn] = Scalar(val);
                }
            }
        }
    }
}
