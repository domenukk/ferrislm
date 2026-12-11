//! Fused 4-row tile `Affine4 × Q8_1` matrix-vector kernels (`L141.C.1`).
//!
//! One call evaluates a whole interleaved 4-row weight tile against every activation block
//! of a row vector. Calling [`crate::table::CpuKernelTable::dot_affine4_q8_1_x4`] once per
//! block pays four scalar horizontal sums and a scalar affine epilogue per block. The fused
//! kernels here instead unpack each weight block once (reusing it for every token), reduce the
//! four row dots into one `i32x4`, and run the epilogue `acc += (scale * d) * dot + bias * sum`
//! on all four lanes at once in safe `wide` code. The epilogue uses separate multiplies and adds
//! in the scalar reference order (no FMA contraction), so every tier is bit-identical to
//! [`qmv_tile_affine4_q8_1_with`].
#![forbid(unsafe_code)]

use wide::{f32x4, i8x16, i32x4};

use crate::{
    blocks::{BlockQ8_1, Q8_BLOCK_ELEMS, i32_to_f32},
    kernels::simd::{I8x32, IntDot, load_i8x32, unpack_nibble_words, with_int_dot},
    table::DotAffine4Q8_1X4Fn,
    tier::CpuKernelTier,
};

/// Output rows per interleaved weight tile.
pub const TILE_LANES: usize = 4;
/// Packed nibble words per row for one 32-element activation block.
pub const ROW_BLOCK_WORDS: usize = 4;
/// Packed nibble words per tile for one 32-element activation block.
pub const TILE_BLOCK_WORDS: usize = TILE_LANES * ROW_BLOCK_WORDS;

/// Interleaved packed nibbles of one tile for one activation block (row-major `[row][word]`).
pub type TileBlockWords = [u32; TILE_BLOCK_WORDS];
/// One `f32` value per tile lane (scale, bias, or output row).
pub type TileLanes = [f32; TILE_LANES];

/// Read access to a 32-element `Q8_1` activation block.
///
/// Lets crates with their own identical-layout block type call the fused tile kernels
/// without copying or reinterpreting activations.
pub trait Q8_1Block {
    /// Quantization step scale `d`.
    fn d(&self) -> f32;
    /// Pre-scaled sum `d * sum(qs)`.
    fn sum(&self) -> f32;
    /// Quantized signed 8-bit values.
    fn qs(&self) -> &[i8; Q8_BLOCK_ELEMS];
}

impl Q8_1Block for BlockQ8_1 {
    #[inline]
    fn d(&self) -> f32 {
        self.d
    }

    #[inline]
    fn sum(&self) -> f32 {
        self.sum
    }

    #[inline]
    fn qs(&self) -> &[i8; Q8_BLOCK_ELEMS] {
        &self.qs
    }
}

/// Split one tile block into its four per-row word slices.
#[inline]
const fn split_rows(words: &TileBlockWords) -> [&[u32]; TILE_LANES] {
    let (r0, rest) = words.split_at(ROW_BLOCK_WORDS);
    let (r1, rest) = rest.split_at(ROW_BLOCK_WORDS);
    let (r2, r3) = rest.split_at(ROW_BLOCK_WORDS);
    [r0, r1, r2, r3]
}

/// Accumulate one 32-element block's 4-lane dot products into `acc` in scalar reference order.
#[inline]
#[must_use]
pub fn accumulate_tile_lanes(
    acc: TileLanes,
    dots: [i32; TILE_LANES],
    scales: &TileLanes,
    biases: &TileLanes,
    d: f32,
    sum: f32,
) -> TileLanes {
    [
        acc[0] + ((scales[0] * d) * i32_to_f32(dots[0]) + biases[0] * sum),
        acc[1] + ((scales[1] * d) * i32_to_f32(dots[1]) + biases[1] * sum),
        acc[2] + ((scales[2] * d) * i32_to_f32(dots[2]) + biases[2] * sum),
        acc[3] + ((scales[3] * d) * i32_to_f32(dots[3]) + biases[3] * sum),
    ]
}

/// Evaluate one tile by composing a 4-row block dot with the scalar affine epilogue.
///
/// `tile_words[b]` holds the tile nibbles for activation block `b`. `scales[g]` and
/// `biases[g]` hold per-lane parameters for quantization group `g`, which spans
/// `blocks_per_group` activation blocks; `widen` converts them to `f32`. Blocks without
/// matching weights or parameters contribute nothing, so callers must validate shapes first.
/// With `f32` parameters this is the bit-exact reference for every tier.
#[must_use]
pub fn qmv_tile_affine4_q8_1_with<S: Copy, B: Copy, X: Q8_1Block>(
    dot_x4: DotAffine4Q8_1X4Fn,
    tile_words: &[TileBlockWords],
    scales: &[[S; TILE_LANES]],
    biases: &[[B; TILE_LANES]],
    blocks_per_group: usize,
    x: &[X],
    widen: (impl Fn(S) -> f32, impl Fn(B) -> f32),
) -> TileLanes {
    let (widen_scale, widen_bias) = widen;
    let mut acc = [0.0f32; TILE_LANES];
    if blocks_per_group == 0 {
        return acc;
    }
    let groups = x
        .chunks(blocks_per_group)
        .zip(tile_words.chunks(blocks_per_group))
        .zip(scales.iter().zip(biases));
    for ((group_blocks, group_words), (sc, bi)) in groups {
        let sc = sc.map(&widen_scale);
        let bi = bi.map(&widen_bias);
        for (blk, words) in group_blocks.iter().zip(group_words) {
            let [w0, w1, w2, w3] = split_rows(words);
            let dots = dot_x4(blk.qs(), w0, w1, w2, w3);
            acc = accumulate_tile_lanes(acc, dots, &sc, &bi, blk.d(), blk.sum());
        }
    }
    acc
}

/// Trait for dequantization scale and bias parameters supporting zero-alloc conversion to `f32`.
pub trait ScaleBiasParam: Copy + Send + Sync + 'static {
    /// Convert parameter to `f32` in scalar reference order.
    fn to_f32(self) -> f32;

    /// Zero-copy `f32` view of interleaved tile parameters, available only when `Self` is `f32`.
    #[must_use]
    fn as_f32_tile_lanes(_params: &[[Self; TILE_LANES]]) -> Option<&[TileLanes]> {
        None
    }
}

/// Alias for [`ScaleBiasParam`] used by tile kernel signatures.
pub use ScaleBiasParam as TileParam;

impl ScaleBiasParam for f32 {
    #[inline]
    fn to_f32(self) -> f32 {
        self
    }

    #[inline]
    fn as_f32_tile_lanes(params: &[[Self; TILE_LANES]]) -> Option<&[TileLanes]> {
        Some(params)
    }
}

impl ScaleBiasParam for half::bf16 {
    #[inline]
    fn to_f32(self) -> f32 {
        f32::from(self)
    }
}

impl ScaleBiasParam for half::f16 {
    #[inline]
    fn to_f32(self) -> f32 {
        f32::from(self)
    }
}

/// Shared safe Rust fused 4-row tile GEMM loop across `NT` token rows.
///
/// Converts group scales/biases once per group and streams the weight tile once across all `NT` tokens.
#[inline]
#[must_use]
pub fn qmm_tile_fused<const NT: usize, S: TileParam, B: TileParam, X: Q8_1Block>(
    tile_words: &[TileBlockWords],
    scales: &[[S; TILE_LANES]],
    biases: &[[B; TILE_LANES]],
    blocks_per_group: usize,
    x: [&[X]; NT],
    mut row_dot_x4: impl FnMut(
        &[i8; Q8_BLOCK_ELEMS],
        &[u32],
        &[u32],
        &[u32],
        &[u32],
    ) -> [i32; TILE_LANES],
) -> [TileLanes; NT] {
    let mut acc = [[0.0f32; TILE_LANES]; NT];
    if blocks_per_group == 0 {
        return acc;
    }
    let groups = tile_words
        .chunks(blocks_per_group)
        .zip(scales.iter().zip(biases))
        .enumerate();
    for (group_idx, (group_words, (sc, bi))) in groups {
        let block_base = group_idx * blocks_per_group;
        let sc_f32 = sc.map(S::to_f32);
        let bi_f32 = bi.map(B::to_f32);
        for (offset, words) in group_words.iter().enumerate() {
            let b = block_base + offset;
            let [w0, w1, w2, w3] = split_rows(words);
            for (acc_tok, x_tok) in acc.iter_mut().zip(&x) {
                let Some(blk) = x_tok.get(b) else {
                    continue;
                };
                let dots = row_dot_x4(blk.qs(), w0, w1, w2, w3);
                *acc_tok =
                    accumulate_tile_lanes(*acc_tok, dots, &sc_f32, &bi_f32, blk.d(), blk.sum());
            }
        }
    }
    acc
}

/// Shared safe Rust fused 4-row tile GEMV loop parameterized by an inlined 4-row dot closure.
#[inline]
#[must_use]
pub fn qmv_tile_fused<S: TileParam, B: TileParam, X: Q8_1Block>(
    tile_words: &[TileBlockWords],
    scales: &[[S; TILE_LANES]],
    biases: &[[B; TILE_LANES]],
    blocks_per_group: usize,
    x: &[X],
    row_dot_x4: impl FnMut(&[i8; Q8_BLOCK_ELEMS], &[u32], &[u32], &[u32], &[u32]) -> [i32; TILE_LANES],
) -> TileLanes {
    let [lanes] = qmm_tile_fused(
        tile_words,
        scales,
        biases,
        blocks_per_group,
        [x],
        row_dot_x4,
    );
    lanes
}

/// Shared safe Rust fused dual-tile (`a` and `b`) GEMV loop sharing a single pass over `x`.
#[inline]
#[must_use]
pub fn qmv_tile_pair_fused<S: TileParam, B: TileParam, X: Q8_1Block>(
    tile_a: (&[TileBlockWords], &[[S; TILE_LANES]], &[[B; TILE_LANES]]),
    tile_b: (&[TileBlockWords], &[[S; TILE_LANES]], &[[B; TILE_LANES]]),
    blocks_per_group: usize,
    x: &[X],
    mut row_dot_x4: impl FnMut(
        &[i8; Q8_BLOCK_ELEMS],
        &[u32],
        &[u32],
        &[u32],
        &[u32],
    ) -> [i32; TILE_LANES],
) -> (TileLanes, TileLanes) {
    let mut acc_a = [0.0f32; TILE_LANES];
    let mut acc_b = [0.0f32; TILE_LANES];
    if blocks_per_group == 0 {
        return (acc_a, acc_b);
    }
    let groups = x
        .chunks(blocks_per_group)
        .zip(
            tile_a
                .0
                .chunks(blocks_per_group)
                .zip(tile_b.0.chunks(blocks_per_group)),
        )
        .zip(
            tile_a
                .1
                .iter()
                .zip(tile_a.2)
                .zip(tile_b.1.iter().zip(tile_b.2)),
        );
    for ((group_blocks, (words_a, words_b)), ((sc_a, bi_a), (sc_b, bi_b))) in groups {
        let scale_left = sc_a.map(S::to_f32);
        let bias_left = bi_a.map(B::to_f32);
        let scale_right = sc_b.map(S::to_f32);
        let bias_right = bi_b.map(B::to_f32);
        for ((blk, wa), wb) in group_blocks.iter().zip(words_a).zip(words_b) {
            let qs = blk.qs();
            let d = blk.d();
            let sum = blk.sum();
            let [wa0, wa1, wa2, wa3] = split_rows(wa);
            let dots_a = row_dot_x4(qs, wa0, wa1, wa2, wa3);
            acc_a = accumulate_tile_lanes(acc_a, dots_a, &scale_left, &bias_left, d, sum);
            let [wb0, wb1, wb2, wb3] = split_rows(wb);
            let dots_b = row_dot_x4(qs, wb0, wb1, wb2, wb3);
            acc_b = accumulate_tile_lanes(acc_b, dots_b, &scale_right, &bias_right, d, sum);
        }
    }
    (acc_a, acc_b)
}

/// Maximum tokens evaluated per pass over a 4-row affine weight tile in [`qmm_tile_affine4_q8_1_for_tier`].
pub const MAX_AFFINE4_GEMM_TOKENS: usize = 4;

/// The four rows of one tile block, unpacked to 4-bit codes (`0..=15`).
#[inline]
fn unpack_tile(words: &TileBlockWords) -> [I8x32; TILE_LANES] {
    let (rows, _) = words.as_chunks::<ROW_BLOCK_WORDS>();
    let mut out = [[i8x16::ZERO; 2]; TILE_LANES];
    for (dst, &row) in out.iter_mut().zip(rows) {
        *dst = unpack_nibble_words(row);
    }
    out
}

/// `[row0, row1, row2, row3]` integer dots of an unpacked tile block with one activation block.
#[inline]
fn row_dots<D: IntDot>(dot: D, rows: &[I8x32; TILE_LANES], q: I8x32) -> i32x4 {
    dot.dot32_rows4(rows, q)
}

/// `acc + ((scale · d) · dot + bias · sum)` on all four lanes, in scalar reference order (no FMA
/// contraction), so it is bit-identical to [`accumulate_tile_lanes`].
#[inline]
fn accumulate_lanes_vec(
    acc: f32x4,
    dots: i32x4,
    params: (f32x4, f32x4),
    d: f32,
    sum: f32,
) -> f32x4 {
    let (sc, bi) = params;
    acc + ((sc * f32x4::splat(d)) * dots.round_float() + bi * f32x4::splat(sum))
}

/// Group parameters widened to `f32` lanes.
#[inline]
fn lanes_f32<P: TileParam>(params: &[P; TILE_LANES]) -> f32x4 {
    f32x4::new(params.map(P::to_f32))
}

/// Fused multi-token tile kernel: each weight block is unpacked once and reused for every token.
#[inline]
fn qmm_tile_simd<D: IntDot, const NT: usize, S: TileParam, B: TileParam, X: Q8_1Block>(
    dot: D,
    tile: (&[TileBlockWords], &[[S; TILE_LANES]], &[[B; TILE_LANES]]),
    blocks_per_group: usize,
    x: [&[X]; NT],
) -> [TileLanes; NT] {
    let (tile_words, scales, biases) = tile;
    let mut acc = [f32x4::ZERO; NT];
    if blocks_per_group == 0 {
        return acc.map(f32x4::to_array);
    }
    let groups = tile_words
        .chunks(blocks_per_group)
        .zip(scales.iter().zip(biases))
        .enumerate();
    for (group_idx, (group_words, (sc, bi))) in groups {
        let params = (lanes_f32(sc), lanes_f32(bi));
        let block_base = group_idx * blocks_per_group;
        for (offset, words) in group_words.iter().enumerate() {
            let rows = unpack_tile(words);
            for (acc_tok, x_tok) in acc.iter_mut().zip(&x) {
                let Some(blk) = x_tok.get(block_base + offset) else {
                    continue;
                };
                let dots = row_dots(dot, &rows, load_i8x32(blk.qs()));
                *acc_tok = accumulate_lanes_vec(*acc_tok, dots, params, blk.d(), blk.sum());
            }
        }
    }
    acc.map(f32x4::to_array)
}

/// Fused dual-tile kernel sharing each activation block load across both tiles.
#[inline]
fn qmv_tile_pair_simd<D: IntDot, S: TileParam, B: TileParam, X: Q8_1Block>(
    dot: D,
    tile_a: (&[TileBlockWords], &[[S; TILE_LANES]], &[[B; TILE_LANES]]),
    tile_b: (&[TileBlockWords], &[[S; TILE_LANES]], &[[B; TILE_LANES]]),
    blocks_per_group: usize,
    x: &[X],
) -> (TileLanes, TileLanes) {
    let mut acc_a = f32x4::ZERO;
    let mut acc_b = f32x4::ZERO;
    if blocks_per_group == 0 {
        return (acc_a.to_array(), acc_b.to_array());
    }
    let groups = x
        .chunks(blocks_per_group)
        .zip(
            tile_a
                .0
                .chunks(blocks_per_group)
                .zip(tile_b.0.chunks(blocks_per_group)),
        )
        .zip(
            tile_a
                .1
                .iter()
                .zip(tile_a.2)
                .zip(tile_b.1.iter().zip(tile_b.2)),
        );
    for ((group_blocks, (words_a, words_b)), ((sc_a, bi_a), (sc_b, bi_b))) in groups {
        let params_a = (lanes_f32(sc_a), lanes_f32(bi_a));
        let params_b = (lanes_f32(sc_b), lanes_f32(bi_b));
        for ((blk, wa), wb) in group_blocks.iter().zip(words_a).zip(words_b) {
            let q = load_i8x32(blk.qs());
            let (d, sum) = (blk.d(), blk.sum());
            let dots_a = row_dots(dot, &unpack_tile(wa), q);
            acc_a = accumulate_lanes_vec(acc_a, dots_a, params_a, d, sum);
            let dots_b = row_dots(dot, &unpack_tile(wb), q);
            acc_b = accumulate_lanes_vec(acc_b, dots_b, params_b, d, sum);
        }
    }
    (acc_a.to_array(), acc_b.to_array())
}

/// Evaluate one tile with the fastest fused kernel for `tier`.
///
/// SIMD tiers run the fused `wide` kernel (with `sdot` on `AArch64` NEON tiers); the scalar tier
/// composes `dot_x4` with the scalar epilogue. Operands are as in [`qmv_tile_affine4_q8_1_with`].
/// The caller guarantees the CPU supports `tier`, exactly as for every other
/// [`crate::table::CpuKernelTable`] entry.
#[must_use]
pub fn qmv_tile_affine4_q8_1_for_tier<S: TileParam, B: TileParam, X: Q8_1Block>(
    tier: CpuKernelTier,
    dot_x4: DotAffine4Q8_1X4Fn,
    tile_words: &[TileBlockWords],
    scales: &[[S; TILE_LANES]],
    biases: &[[B; TILE_LANES]],
    blocks_per_group: usize,
    x: &[X],
) -> TileLanes {
    let [lanes] = qmm_tile_affine4_q8_1_for_tier(
        tier,
        dot_x4,
        tile_words,
        scales,
        biases,
        blocks_per_group,
        [x],
    );
    lanes
}

/// Evaluate one 4-row affine weight tile across `NT` token rows in a single pass over the tile's
/// packed nibbles, scales, and biases.
#[must_use]
pub fn qmm_tile_affine4_q8_1_for_tier<const NT: usize, S: TileParam, B: TileParam, X: Q8_1Block>(
    tier: CpuKernelTier,
    dot_x4: DotAffine4Q8_1X4Fn,
    tile_words: &[TileBlockWords],
    scales: &[[S; TILE_LANES]],
    biases: &[[B; TILE_LANES]],
    blocks_per_group: usize,
    x: [&[X]; NT],
) -> [TileLanes; NT] {
    if tier == CpuKernelTier::Scalar {
        return qmm_tile_fused(
            tile_words,
            scales,
            biases,
            blocks_per_group,
            x,
            |qs, w0, w1, w2, w3| dot_x4(qs, w0, w1, w2, w3),
        );
    }
    let tile = (tile_words, scales, biases);
    with_int_dot!(tier, |dot| qmm_tile_simd(dot, tile, blocks_per_group, x))
}

/// Evaluate two 4-row affine weight tiles (`a` and `b`) against one token activation row `x` in a
/// single pass over `x`, sharing each activation block's load across both tiles.
#[must_use]
pub fn qmv_tile_pair_affine4_q8_1_for_tier<S: TileParam, B: TileParam, X: Q8_1Block>(
    tier: CpuKernelTier,
    dot_x4: DotAffine4Q8_1X4Fn,
    tile_a: (&[TileBlockWords], &[[S; TILE_LANES]], &[[B; TILE_LANES]]),
    tile_b: (&[TileBlockWords], &[[S; TILE_LANES]], &[[B; TILE_LANES]]),
    blocks_per_group: usize,
    x: &[X],
) -> (TileLanes, TileLanes) {
    if tier == CpuKernelTier::Scalar {
        return qmv_tile_pair_fused(tile_a, tile_b, blocks_per_group, x, |qs, w0, w1, w2, w3| {
            dot_x4(qs, w0, w1, w2, w3)
        });
    }
    with_int_dot!(tier, |dot| qmv_tile_pair_simd(
        dot,
        tile_a,
        tile_b,
        blocks_per_group,
        x
    ))
}
