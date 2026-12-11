//! Interleaved 4-row tile weight repacking (`Q4Tile4x8Matrix`) for CPU `Affine4` GEMV/GEMM (`L110.A.3`).
//!
//! Standard row-major quantized matrices (`[out_features, in_features / 8]`) require the CPU
//! 4-row dot kernel to fetch from 4 independent memory streams separated by `in_features / 2` bytes
//! (`~2–8 KB`), triggering hardware L1D prefetcher stream exhaustion and cache set conflicts.
//!
//! [`repack_q4_tile_4x8`] transposes groups of `4` consecutive output rows (`r0..r3`) and `32`
//! input columns (`4 × u32` = `16 B` per row) into a single contiguous `16-u32` (`64 B` = 1 CPU
//! cache line) tile `[r0_w0..r0_w3, r1_w0..r1_w3, r2_w0..r2_w3, r3_w0..r3_w3]` alongside
//! `[S; 4]` scales and `[B; 4]` biases per quantization group.
//!
//! Both [`repack_q4_tile_4x8`] and [`unpack_q4_tile_4x8`] form a **bijective (lossless)** transform,
//! and [`compute_qmv_repacked_4x8`] evaluates the exact same floating-point accumulation order as
//! [`crate::q8_act::compute_qmv_with_q8_1_isa`], guaranteeing **0-ULP bit-for-bit identical `f32`
//! outputs** (`repacked_out[i].to_bits() == unpacked_out[i].to_bits()`), including non-multiple-of-4
//! `out_features` tails.

use flm_common::{Error, Result};
use flm_simd::{Int8DotIsa, Q4_WORDS_PER_BLOCK32, Q8_BLOCK_ELEMS};

use crate::{
    format::{NIBBLES_PER_U32, unpack_u32_nibbles_f32},
    matmul::{QuantizedMatrix, QuantizedShape, ScaleBiasParam},
    q8_act::{BlockQ8_1, quantize_row_q8_1},
};

/// Number of output rows interleaved per tile (`4`).
pub const TILE_ROWS: usize = flm_cpu_kernels::kernels::tile_qmv::TILE_LANES;
/// Number of output rows in a paired 2-tile (`8`-lane) evaluation (`8`).
pub(crate) const PAIR_ROWS: usize = 2 * TILE_ROWS;

/// Concatenates two 4-lane tile outputs into a single 8-lane (`PAIR_ROWS`) array.
#[inline]
#[must_use]
pub(crate) const fn concat_tile_pair(a: [f32; TILE_ROWS], b: [f32; TILE_ROWS]) -> [f32; PAIR_ROWS] {
    [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
}

/// Number of `u32` words in a single `4-row × 32-column` tile (`4 rows * 4 u32 = 16 u32` = `64 B`).
pub const TILE_U32_WORDS: usize = TILE_ROWS * Q4_WORDS_PER_BLOCK32;

static CPU_REPACK_ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
static REPACKED_LAYOUT_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static REPACKED_QMV_INVOCATIONS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Returns `true` when load-time 4-row tile weight repacking is enabled (`[cpu] repack = true`, `L141.C.1`).
#[inline]
#[must_use]
pub fn cpu_repack_enabled() -> bool {
    CPU_REPACK_ENABLED.load(std::sync::atomic::Ordering::Acquire)
}

/// Enable or disable load-time 4-row tile weight repacking (`[cpu] repack`, `L141.C.1`).
#[inline]
pub fn set_cpu_repack_enabled(enabled: bool) {
    CPU_REPACK_ENABLED.store(enabled, std::sync::atomic::Ordering::Release);
}

/// Returns the number of resident projections repacked into 4-row interleaved tile layout (`L141.C.1`).
#[inline]
#[must_use]
pub fn repacked_layout_count() -> u64 {
    REPACKED_LAYOUT_COUNT.load(std::sync::atomic::Ordering::Acquire)
}

/// Reset the [`repacked_layout_count`] counter to zero (`L141.C.1`).
#[inline]
pub fn reset_repacked_layout_count() {
    REPACKED_LAYOUT_COUNT.store(0, std::sync::atomic::Ordering::Release);
}

/// Increment the [`repacked_layout_count`] counter by 1 and return the new value (`L141.C.1`).
#[inline]
pub fn increment_repacked_layout_count() -> u64 {
    REPACKED_LAYOUT_COUNT.fetch_add(1, std::sync::atomic::Ordering::AcqRel) + 1
}

/// Returns the number of GEMV/GEMM calls executed on a repacked 4-row tile layout (`L141.C.1`).
#[inline]
#[must_use]
pub fn repacked_qmv_invocations() -> u64 {
    REPACKED_QMV_INVOCATIONS.load(std::sync::atomic::Ordering::Acquire)
}

/// Reset the [`repacked_qmv_invocations`] counter to zero (`L141.C.1`).
#[inline]
pub fn reset_repacked_qmv_invocations() {
    REPACKED_QMV_INVOCATIONS.store(0, std::sync::atomic::Ordering::Release);
}

#[inline]
pub(crate) fn record_repacked_qmv_invocations(count: u64) {
    REPACKED_QMV_INVOCATIONS.fetch_add(count, std::sync::atomic::Ordering::Relaxed);
}

/// Owned row-major quantized buffers returned by [`unpack_q4_tile_4x8`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnpackedQ4Matrix<S = f32, B = f32> {
    /// Quantized matrix shape metadata (`(out_features, in_features, group_size)`).
    pub shape: QuantizedShape,
    /// Packed 4-bit weights in row-major order (`[out_features, in_features / 8]`).
    pub w_q: Vec<u32>,
    /// Per-group scale factors in row-major order (`[out_features, in_features / group_size]`).
    pub scales: Vec<S>,
    /// Per-group additive biases in row-major order (`[out_features, in_features / group_size]`).
    pub biases: Vec<B>,
    /// Output feature dimension (`N`).
    pub out_features: usize,
    /// Input feature dimension (`K`).
    pub in_features: usize,
    /// Quantization group size (`32`, `64`, or `128`).
    pub group_size: usize,
}

impl<S: ScaleBiasParam, B: ScaleBiasParam> UnpackedQ4Matrix<S, B> {
    /// Borrow this owned buffer set as a [`QuantizedMatrix`] view.
    #[inline]
    #[must_use]
    pub fn as_quantized_matrix(&self) -> QuantizedMatrix<'_, S, B> {
        QuantizedMatrix::from_dims(
            &self.w_q,
            &self.scales,
            &self.biases,
            self.out_features,
            self.in_features,
            self.group_size,
        )
    }
}

/// Cache-line-aligned 4-row interleaved 4-bit quantized weight matrix (`L110.A.3`, `L141.C.1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q4Tile4x8Matrix<S = f32, B = f32> {
    /// Quantized matrix shape metadata (`(out_features, in_features, group_size)`).
    pub shape: QuantizedShape,
    /// Interleaved 4-row tiles: `[num_row_tiles, col_blocks32, 4_rows * 4_u32]`.
    pub tile_words: std::sync::Arc<[[u32; TILE_U32_WORDS]]>,
    /// Interleaved 4-row group scales: `[num_row_tiles, groups_per_row, 4_rows]`.
    pub tiled_scales: std::sync::Arc<[[S; TILE_ROWS]]>,
    /// Interleaved 4-row group biases: `[num_row_tiles, groups_per_row, 4_rows]`.
    pub tiled_biases: std::sync::Arc<[[B; TILE_ROWS]]>,
    /// Original (unpadded) output rows (`N`).
    pub out_features: usize,
    /// Input columns (`K`, multiple of `32`).
    pub in_features: usize,
    /// Quantization group size (`32`, `64`, or `128`).
    pub group_size: usize,
    /// Number of 4-row tiles (`out_features.div_ceil(4)`).
    pub num_row_tiles: usize,
    /// Number of 32-column blocks per row (`in_features / 32`).
    pub col_blocks32: usize,
    /// Number of quantization groups per row (`in_features / group_size`).
    pub groups_per_row: usize,
}

impl<S: ScaleBiasParam, B: ScaleBiasParam> Q4Tile4x8Matrix<S, B> {
    /// Logical resident weight byte count (`w_q + scales + biases` for `out_features × in_features`).
    #[inline]
    #[must_use]
    pub const fn resident_weight_bytes(&self) -> usize {
        let w_bytes =
            self.out_features * self.col_blocks32 * Q4_WORDS_PER_BLOCK32 * size_of::<u32>();
        let s_bytes = self.out_features * self.groups_per_row * size_of::<S>();
        let b_bytes = self.out_features * self.groups_per_row * size_of::<B>();
        w_bytes + s_bytes + b_bytes
    }

    /// Physical allocated byte count of the 4-row tiled buffers.
    #[inline]
    #[must_use]
    pub fn storage_bytes(&self) -> usize {
        self.tile_words.len() * size_of::<[u32; TILE_U32_WORDS]>()
            + self.tiled_scales.len() * size_of::<[S; TILE_ROWS]>()
            + self.tiled_biases.len() * size_of::<[B; TILE_ROWS]>()
    }

    /// Validate internal buffer lengths and alignment invariants.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if any dimension or buffer length is inconsistent.
    pub fn validate(&self) -> Result<()> {
        if self.in_features == 0 || !self.in_features.is_multiple_of(Q8_BLOCK_ELEMS) {
            return Err(Error::InvalidShape(format!(
                "Q4Tile4x8Matrix: in_features ({}) must be non-zero and a multiple of {Q8_BLOCK_ELEMS}",
                self.in_features
            )));
        }
        if self.group_size == 0 || !self.group_size.is_multiple_of(Q8_BLOCK_ELEMS) {
            return Err(Error::InvalidShape(format!(
                "Q4Tile4x8Matrix: group_size ({}) must be a multiple of {Q8_BLOCK_ELEMS}",
                self.group_size
            )));
        }
        let expected_tiles = self.out_features.div_ceil(TILE_ROWS);
        let expected_blocks = self.in_features.div_euclid(Q8_BLOCK_ELEMS);
        let expected_groups = self.in_features.div_euclid(self.group_size);
        if self.num_row_tiles != expected_tiles
            || self.col_blocks32 != expected_blocks
            || self.groups_per_row != expected_groups
        {
            return Err(Error::InvalidShape(
                "Q4Tile4x8Matrix metadata dimensions mismatch".to_owned(),
            ));
        }
        if self.tile_words.len() != expected_tiles * expected_blocks {
            return Err(Error::InvalidShape(format!(
                "Q4Tile4x8Matrix: tile_words.len() ({}) != {}",
                self.tile_words.len(),
                expected_tiles * expected_blocks
            )));
        }
        if self.tiled_scales.len() != expected_tiles * expected_groups
            || self.tiled_biases.len() != expected_tiles * expected_groups
        {
            return Err(Error::InvalidShape(
                "Q4Tile4x8Matrix: tiled_scales or tiled_biases length mismatch".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Repack a standard row-major [`QuantizedMatrix`] into a 4-row interleaved [`Q4Tile4x8Matrix`] (`L110.A.3`).
///
/// Output buffers are allocated once in their final shared storage (see
/// [`crate::repack_rows`]); [`crate::repack_rows::repack_q4_tile_4x8_rows`] builds the same
/// matrix from row blocks streamed by the caller.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `mat` fails validation or `mat.group_size` is not a multiple of `32`.
pub fn repack_q4_tile_4x8<S: ScaleBiasParam + Default, B: ScaleBiasParam + Default>(
    mat: &QuantizedMatrix<'_, S, B>,
) -> Result<Q4Tile4x8Matrix<S, B>> {
    mat.validate()?;
    let mut out = crate::repack_rows::TileOutputs::new(mat.shape)?;
    let (Some(w_q), Some(scales), Some(biases)) = (
        mat.w_q.get(..mat.shape.total_words()),
        mat.scales.get(..mat.shape.total_groups()),
        mat.biases.get(..mat.shape.total_groups()),
    ) else {
        return Err(Error::InvalidShape(format!(
            "repack_q4_tile_4x8: buffers shorter than {:?}",
            mat.shape
        )));
    };
    out.pack_rows(0, w_q, scales, biases)?;
    Ok(out.finish())
}

/// Inverse transform of [`repack_q4_tile_4x8`]: unpacks a [`Q4Tile4x8Matrix`] back into row-major
/// [`UnpackedQ4Matrix`] (`unpack_q4_tile_4x8(repack_q4_tile_4x8(W)) == W`).
#[must_use]
pub fn unpack_q4_tile_4x8<S: ScaleBiasParam + Default, B: ScaleBiasParam + Default>(
    repacked: &Q4Tile4x8Matrix<S, B>,
) -> UnpackedQ4Matrix<S, B> {
    let words_per_row = repacked.col_blocks32 * Q4_WORDS_PER_BLOCK32;
    let groups_per_row = repacked.groups_per_row;
    let mut w_q = vec![0u32; repacked.out_features * words_per_row];
    let mut scales = vec![S::default(); repacked.out_features * groups_per_row];
    let mut biases = vec![B::default(); repacked.out_features * groups_per_row];

    for tile_idx in 0..repacked.num_row_tiles {
        let base_row = tile_idx * TILE_ROWS;

        for blk_idx in 0..repacked.col_blocks32 {
            let Some(blk_words) = repacked
                .tile_words
                .get(tile_idx * repacked.col_blocks32 + blk_idx)
            else {
                continue;
            };
            let w_col_start = blk_idx * Q4_WORDS_PER_BLOCK32;

            for lane in 0..TILE_ROWS {
                let row = base_row + lane;
                if row < repacked.out_features {
                    let src_slice = blk_words
                        .get(lane * Q4_WORDS_PER_BLOCK32..(lane + 1) * Q4_WORDS_PER_BLOCK32);
                    let row_start = row * words_per_row + w_col_start;
                    let dst_slice = w_q.get_mut(row_start..row_start + Q4_WORDS_PER_BLOCK32);
                    if let (Some(src), Some(dst)) = (src_slice, dst_slice) {
                        dst.copy_from_slice(src);
                    }
                }
            }
        }

        for grp_idx in 0..groups_per_row {
            let param_idx = tile_idx * groups_per_row + grp_idx;
            let Some(sc_pack) = repacked.tiled_scales.get(param_idx) else {
                continue;
            };
            let Some(bi_pack) = repacked.tiled_biases.get(param_idx) else {
                continue;
            };

            for lane in 0..TILE_ROWS {
                let row = base_row + lane;
                if row < repacked.out_features {
                    let dst_idx = row * groups_per_row + grp_idx;
                    if let (Some(&s_val), Some(dst_s)) =
                        (sc_pack.get(lane), scales.get_mut(dst_idx))
                    {
                        *dst_s = s_val;
                    }
                    if let (Some(&b_val), Some(dst_b)) =
                        (bi_pack.get(lane), biases.get_mut(dst_idx))
                    {
                        *dst_b = b_val;
                    }
                }
            }
        }
    }

    UnpackedQ4Matrix {
        shape: repacked.shape,
        w_q,
        scales,
        biases,
        out_features: repacked.out_features,
        in_features: repacked.in_features,
        group_size: repacked.group_size,
    }
}

/// Dequantize one logical row of a [`Q4Tile4x8Matrix`] into `out` without unpacking the matrix.
///
/// Evaluates `scale * q + bias` per weight, the same expression and order as the row-major
/// dequantizers, so the result is bit-identical to unpacking and then dequantizing.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `row >= out_features`, `out.len() != in_features`, or the
/// tile buffers are shorter than its metadata claims.
pub fn dequant_q4_tile_row<S: ScaleBiasParam, B: ScaleBiasParam>(
    repacked: &Q4Tile4x8Matrix<S, B>,
    row: usize,
    out: &mut [f32],
) -> Result<()> {
    if row >= repacked.out_features || out.len() != repacked.in_features {
        return Err(Error::InvalidShape(format!(
            "dequant_q4_tile_row: row {row} / out.len() {} outside ({}, {})",
            out.len(),
            repacked.out_features,
            repacked.in_features
        )));
    }
    let tile_idx = row.div_euclid(TILE_ROWS);
    let lane = row.rem_euclid(TILE_ROWS);
    let lane_words = lane * Q4_WORDS_PER_BLOCK32..(lane + 1) * Q4_WORDS_PER_BLOCK32;
    let blocks_per_group = repacked.group_size.div_euclid(Q8_BLOCK_ELEMS).max(1);
    let missing = || Error::InvalidShape("dequant_q4_tile_row: tile buffer too short".to_owned());
    for (blk_idx, out_block) in out
        .as_chunks_mut::<Q8_BLOCK_ELEMS>()
        .0
        .iter_mut()
        .enumerate()
    {
        let words = repacked
            .tile_words
            .get(tile_idx * repacked.col_blocks32 + blk_idx)
            .and_then(|block| block.get(lane_words.clone()))
            .ok_or_else(missing)?;
        let param_idx = tile_idx * repacked.groups_per_row + blk_idx.div_euclid(blocks_per_group);
        let scale = repacked
            .tiled_scales
            .get(param_idx)
            .and_then(|lanes| lanes.get(lane))
            .ok_or_else(missing)?
            .to_f32();
        let bias = repacked
            .tiled_biases
            .get(param_idx)
            .and_then(|lanes| lanes.get(lane))
            .ok_or_else(missing)?
            .to_f32();
        for (out_word, &word) in out_block
            .as_chunks_mut::<NIBBLES_PER_U32>()
            .0
            .iter_mut()
            .zip(words)
        {
            for (weight, code) in out_word.iter_mut().zip(unpack_u32_nibbles_f32(word)) {
                *weight = scale * code + bias;
            }
        }
    }
    Ok(())
}

use crate::shape::{QUANT_TOKENS_PER_CHUNK, TOKEN_BLOCK, TileBlockShape};

type TileView<'a, S, B> = (
    &'a [[u32; TILE_U32_WORDS]],
    &'a [[S; TILE_ROWS]],
    &'a [[B; TILE_ROWS]],
);

#[inline]
fn get_repacked_tile_view<S: ScaleBiasParam, B: ScaleBiasParam>(
    repacked: &Q4Tile4x8Matrix<S, B>,
    tile_idx: usize,
) -> Option<TileView<'_, S, B>> {
    let words_start = tile_idx.checked_mul(repacked.col_blocks32)?;
    let params_start = tile_idx.checked_mul(repacked.groups_per_row)?;
    let tile_words = repacked
        .tile_words
        .get(words_start..words_start + repacked.col_blocks32)?;
    let scales = repacked
        .tiled_scales
        .get(params_start..params_start + repacked.groups_per_row)?;
    let biases = repacked
        .tiled_biases
        .get(params_start..params_start + repacked.groups_per_row)?;
    Some((tile_words, scales, biases))
}

/// Evaluate one interleaved 4-row tile of `repacked` against one activation row `x_q8`.
///
/// Uses the fused [`flm_cpu_kernels::CpuKernelTable::qmv_tile_affine4_q8_1`] kernel across all
/// [`ScaleBiasParam`] types (`f32`, `bf16`, `f16`). Lanes past `out_features` in the last tile
/// evaluate the zero padding. Out-of-range `tile_idx` yields zeros; callers validate shapes first.
#[must_use]
pub fn qmv_repacked_tile<S: ScaleBiasParam, B: ScaleBiasParam>(
    repacked: &Q4Tile4x8Matrix<S, B>,
    tile_idx: usize,
    x_q8: &[BlockQ8_1],
    table: &flm_cpu_kernels::CpuKernelTable,
) -> [f32; TILE_ROWS] {
    let [lanes] = qmm_repacked_tile(repacked, tile_idx, [x_q8], table);
    lanes
}

/// Evaluate one interleaved 4-row tile of `repacked` across `NT` activation rows in one pass.
#[inline]
#[must_use]
pub fn qmm_repacked_tile<const NT: usize, S: ScaleBiasParam, B: ScaleBiasParam>(
    repacked: &Q4Tile4x8Matrix<S, B>,
    tile_idx: usize,
    x_q8: [&[BlockQ8_1]; NT],
    table: &flm_cpu_kernels::CpuKernelTable,
) -> [[f32; TILE_ROWS]; NT] {
    let blocks_per_group = repacked.group_size.div_euclid(Q8_BLOCK_ELEMS);
    let Some((tile_words, scales, biases)) = get_repacked_tile_view(repacked, tile_idx) else {
        return [[0.0; TILE_ROWS]; NT];
    };
    table.qmm_tile_affine4_q8_1(tile_words, scales, biases, blocks_per_group, x_q8)
}

/// Evaluate two consecutive 4-row tiles (`tile_idx` and `tile_idx + 1`) against one activation row.
#[inline]
#[must_use]
pub fn qmv_repacked_tile_pair<S: ScaleBiasParam, B: ScaleBiasParam>(
    repacked: &Q4Tile4x8Matrix<S, B>,
    first_tile_idx: usize,
    second_tile_idx: usize,
    x_q8: &[BlockQ8_1],
    table: &flm_cpu_kernels::CpuKernelTable,
) -> ([f32; TILE_ROWS], [f32; TILE_ROWS]) {
    let blocks_per_group = repacked.group_size.div_euclid(Q8_BLOCK_ELEMS);
    let (Some(first_tile), Some(second_tile)) = (
        get_repacked_tile_view(repacked, first_tile_idx),
        get_repacked_tile_view(repacked, second_tile_idx),
    ) else {
        return (
            qmv_repacked_tile(repacked, first_tile_idx, x_q8, table),
            qmv_repacked_tile(repacked, second_tile_idx, x_q8, table),
        );
    };
    table.qmv_tile_pair_affine4_q8_1(first_tile, second_tile, blocks_per_group, x_q8)
}

pub(crate) fn evaluate_repacked_tiles_qmv_slice<S: ScaleBiasParam, B: ScaleBiasParam>(
    repacked: &Q4Tile4x8Matrix<S, B>,
    x_q8: &[BlockQ8_1],
    tile_start: usize,
    out_slice: &mut [f32],
    table: &flm_cpu_kernels::CpuKernelTable,
) {
    let full_tiles = out_slice.len().div_euclid(TILE_ROWS);
    let num_local_tiles = out_slice.len().div_ceil(TILE_ROWS);
    let mut local_tile = 0usize;

    while local_tile + 2 <= full_tiles {
        let tile_idx = tile_start + local_tile;
        if tile_idx + 1 >= repacked.num_row_tiles {
            break;
        }
        let local_row = local_tile * TILE_ROWS;
        let (acc_a, acc_b) = qmv_repacked_tile_pair(repacked, tile_idx, tile_idx + 1, x_q8, table);
        if let Some(dst) = out_slice.get_mut(local_row..local_row + 2 * TILE_ROWS) {
            let (dst_a, dst_b) = dst.split_at_mut(TILE_ROWS);
            dst_a.copy_from_slice(&acc_a);
            dst_b.copy_from_slice(&acc_b);
        }
        local_tile += 2;
    }

    while local_tile < num_local_tiles {
        let tile_idx = tile_start + local_tile;
        if tile_idx >= repacked.num_row_tiles {
            break;
        }
        let local_row = local_tile * TILE_ROWS;
        let valid_lanes = (out_slice.len() - local_row).min(TILE_ROWS);
        let acc = qmv_repacked_tile(repacked, tile_idx, x_q8, table);

        if let (Some(dst), Some(src)) = (
            out_slice.get_mut(local_row..local_row + valid_lanes),
            acc.get(..valid_lanes),
        ) {
            dst.copy_from_slice(src);
        }
        local_tile += 1;
    }
}

/// Evaluate `out = W * x` on a 4-row interleaved [`Q4Tile4x8Matrix`] with [`BlockQ8_1`] activations.
///
/// Dispatches via [`flm_cpu_kernels::CpuKernelTable`] (`L110.A.3`, `L141.C.1`) and is guaranteed
/// to produce **0-ULP bit-for-bit identical `f32` outputs** to [`crate::q8_act::compute_qmv_with_q8_1_isa`].
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `repacked`, `x_q8`, or `out` dimensions mismatch.
pub fn compute_qmv_repacked_4x8_with_q8_1<
    S: ScaleBiasParam + 'static,
    B: ScaleBiasParam + 'static,
>(
    repacked: &Q4Tile4x8Matrix<S, B>,
    x_q8: &[BlockQ8_1],
    out: &mut [f32],
    isa: Int8DotIsa,
) -> Result<()> {
    repacked.validate()?;
    if x_q8.len() != repacked.col_blocks32 {
        return Err(Error::InvalidShape(format!(
            "compute_qmv_repacked_4x8_with_q8_1: x_q8.len() ({}) != col_blocks32 ({})",
            x_q8.len(),
            repacked.col_blocks32
        )));
    }
    if out.len() != repacked.out_features {
        return Err(Error::InvalidShape(format!(
            "compute_qmv_repacked_4x8_with_q8_1: out.len() ({}) != out_features ({})",
            out.len(),
            repacked.out_features
        )));
    }

    let table = match isa {
        Int8DotIsa::PortableScalar => flm_cpu_kernels::CpuKernelTable::scalar(),
        Int8DotIsa::PortableWideSimd => flm_cpu_kernels::active_table(),
    };

    #[cfg(not(target_arch = "wasm32"))]
    if repacked.shape.total_words() >= crate::matmul::MIN_PARALLEL_WORDS
        && repacked.out_features >= 64
        && flm_common::parallelism::active_parallel_scopes() == 0
    {
        let pool_threads = flm_common::parallelism::CpuThreadPool::global_num_threads();
        let tiles_per_chunk = repacked.num_row_tiles.div_ceil(pool_threads.max(1)).max(1);
        let chunk_rows = tiles_per_chunk * TILE_ROWS;
        if pool_threads > 1 && out.len() > chunk_rows {
            flm_common::parallel_scoped::scoped_chunks_mut(
                out,
                chunk_rows,
                |chunk_idx, out_chunk| {
                    let worker_guard = crate::matmul::enter_matmul_worker();
                    evaluate_repacked_tiles_qmv_slice(
                        repacked,
                        x_q8,
                        chunk_idx * tiles_per_chunk,
                        out_chunk,
                        table,
                    );
                    drop(worker_guard);
                },
            );
            record_repacked_qmv_invocations(1);
            return Ok(());
        }
    }

    evaluate_repacked_tiles_qmv_slice(repacked, x_q8, 0, out, table);
    record_repacked_qmv_invocations(1);
    Ok(())
}

/// Evaluate `out = W * x` on a 4-row interleaved [`Q4Tile4x8Matrix`] (`L110.A.3`, `L141.C.1`).
///
/// Quantizes `x` once into thread-local [`BlockQ8_1`] blocks and executes [`compute_qmv_repacked_4x8_with_q8_1`].
///
/// # Errors
/// Returns [`Error::InvalidShape`] if dimensions mismatch.
pub fn compute_qmv_repacked_4x8<S: ScaleBiasParam + 'static, B: ScaleBiasParam + 'static>(
    repacked: &Q4Tile4x8Matrix<S, B>,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    if x.len() != repacked.in_features {
        return Err(Error::InvalidShape(format!(
            "compute_qmv_repacked_4x8: x.len() ({}) != in_features ({})",
            x.len(),
            repacked.in_features
        )));
    }
    crate::q8_act::with_q8_1_tls_scratch(repacked.col_blocks32, |x_q8| {
        quantize_row_q8_1(x, x_q8);
        compute_qmv_repacked_4x8_with_q8_1(repacked, x_q8, out, Int8DotIsa::detect())
    })
}

impl<S: ScaleBiasParam, B: ScaleBiasParam> Q4Tile4x8Matrix<S, B> {
    fn block_shape_for_group(
        &self,
        num_tokens: usize,
        group_work_bytes: usize,
        group_mats: usize,
    ) -> TileBlockShape {
        TileBlockShape::for_group(
            self.num_row_tiles,
            num_tokens,
            group_work_bytes,
            group_mats,
            flm_cpu_kernels::kernels::tile_qmv::MAX_AFFINE4_GEMM_TOKENS,
        )
    }

    fn eval_column_block(
        &self,
        first_tile: usize,
        table: &flm_cpu_kernels::CpuKernelTable,
        x_q8: &[BlockQ8_1],
        mut out: flm_common::parallel_scoped::ColumnBlockMut<'_, f32>,
    ) {
        let first_token = out.row_start();
        let xs = |t: usize| {
            let token = first_token + t;
            x_q8.get(token * self.col_blocks32..(token + 1) * self.col_blocks32)
                .unwrap_or(&[])
        };
        let (tokens, cols) = (out.rows(), out.cols());
        if tokens == 1 {
            self.eval_column_block_single_token(first_tile, table, xs(0), out);
            return;
        }
        let max_gemm = flm_cpu_kernels::kernels::tile_qmv::MAX_AFFINE4_GEMM_TOKENS;
        let eval_grp = |out: &mut flm_common::parallel_scoped::ColumnBlockMut<'_, f32>,
                        tile_idx: usize,
                        first_col: usize,
                        count: usize,
                        token: usize,
                        group: usize| {
            macro_rules! run_group {
                ($nt:literal) => {
                    store_affine_tile_lanes(
                        out,
                        first_col,
                        count,
                        token,
                        &qmm_repacked_tile(
                            self,
                            tile_idx,
                            std::array::from_fn::<_, $nt, _>(|i| xs(token + i)),
                            table,
                        ),
                    )
                };
            }
            match group {
                1 => run_group!(1),
                2 => run_group!(2),
                3 => run_group!(3),
                _ => run_group!(4),
            }
        };
        for token_start in (0..tokens).step_by(TOKEN_BLOCK) {
            let token_end = (token_start + TOKEN_BLOCK).min(tokens);
            for (local_tile, first_col) in (0..cols).step_by(TILE_ROWS).enumerate() {
                let count = (cols - first_col).min(TILE_ROWS);
                let tile_idx = first_tile + local_tile;
                let mut token = token_start;
                while token < token_end {
                    let group = (token_end - token).min(max_gemm);
                    eval_grp(&mut out, tile_idx, first_col, count, token, group);
                    token += group;
                }
            }
        }
    }

    fn eval_column_block_single_token(
        &self,
        first_tile: usize,
        table: &flm_cpu_kernels::CpuKernelTable,
        x0: &[BlockQ8_1],
        mut out: flm_common::parallel_scoped::ColumnBlockMut<'_, f32>,
    ) {
        let cols = out.cols();
        let full_tiles = cols.div_euclid(TILE_ROWS);
        let total_tiles = cols.div_ceil(TILE_ROWS);
        let mut local_tile = 0;
        while local_tile + 2 <= full_tiles {
            let first_col = local_tile * TILE_ROWS;
            let tile_idx = first_tile + local_tile;
            let (acc_a, acc_b) = qmv_repacked_tile_pair(self, tile_idx, tile_idx + 1, x0, table);
            if let Some(row) = out.row_mut(0)
                && let Some(dst) = row.get_mut(first_col..first_col + 2 * TILE_ROWS)
            {
                let (dst_a, dst_b) = dst.split_at_mut(TILE_ROWS);
                dst_a.copy_from_slice(&acc_a);
                dst_b.copy_from_slice(&acc_b);
            }
            local_tile += 2;
        }
        while local_tile < total_tiles {
            let first_col = local_tile * TILE_ROWS;
            let count = (cols - first_col).min(TILE_ROWS);
            let acc = qmv_repacked_tile(self, first_tile + local_tile, x0, table);
            if let Some(row) = out.row_mut(0)
                && let (Some(dst), Some(src)) =
                    (row.get_mut(first_col..first_col + count), acc.get(..count))
            {
                dst.copy_from_slice(src);
            }
            local_tile += 1;
        }
    }

    /// `Y_i = X W_i^T` for projections sharing one activation (`q`/`k`/`v`): quantizes `x` once
    /// and claims all output blocks from one pool dispatch.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if matrices disagree on `in_features` or buffers are too small.
    pub fn qmm_group<const N: usize>(
        mats: [&Self; N],
        x: &[f32],
        num_tokens: usize,
        ys: [&mut [f32]; N],
    ) -> Result<()> {
        let Some(first) = mats.first() else {
            return Ok(());
        };
        let (in_features, col_blocks32) = (first.in_features, first.col_blocks32);
        if x.len() < num_tokens.saturating_mul(in_features) {
            return Err(Error::InvalidShape(
                "Q4Tile4x8Matrix::qmm_group: input x buffer too small".to_owned(),
            ));
        }
        let group_work_bytes = mats
            .iter()
            .map(|m| m.storage_bytes())
            .sum::<usize>()
            .saturating_mul(num_tokens);
        let shapes = mats.map(|mat| mat.block_shape_for_group(num_tokens, group_work_bytes, N));
        let mut splits = Vec::with_capacity(N);
        for ((mat, y), shape) in mats.iter().zip(ys).zip(&shapes) {
            mat.validate()?;
            let y_len = num_tokens * mat.out_features;
            let Some(data) = y.get_mut(..y_len).filter(|slice| {
                slice.len() == y_len
                    && mat.in_features == in_features
                    && mat.col_blocks32 == col_blocks32
            }) else {
                return Err(Error::InvalidShape(format!(
                    "Q4Tile4x8Matrix::qmm_group: matrix [{}, {}] needs y {y_len} and K {in_features}",
                    mat.out_features, mat.in_features
                )));
            };
            splits.push(shape.split(data, mat.out_features, TILE_ROWS));
        }
        if num_tokens == 0 {
            return Ok(());
        }
        let Ok(splits) = <[flm_common::parallel_scoped::ColumnSplit<'_, f32>; N]>::try_from(splits)
        else {
            return Err(Error::InvalidShape(
                "Q4Tile4x8Matrix::qmm_group: output count mismatch".to_owned(),
            ));
        };
        let table = match Int8DotIsa::detect() {
            Int8DotIsa::PortableScalar => flm_cpu_kernels::CpuKernelTable::scalar(),
            Int8DotIsa::PortableWideSimd => flm_cpu_kernels::active_table(),
        };
        with_quantized_affine_activations(x, num_tokens, in_features, col_blocks32, |x_q8| {
            flm_common::parallel_scoped::scoped_column_block_groups_mut(
                splits,
                |split, block, view| {
                    if let (Some(mat), Some(shape)) = (mats.get(split), shapes.get(split)) {
                        let worker_guard = crate::matmul::enter_matmul_worker();
                        mat.eval_column_block(block * shape.tiles, table, x_q8, view);
                        drop(worker_guard);
                    }
                },
            );
        });
        record_repacked_qmv_invocations(
            match u64::try_from(num_tokens.saturating_mul(N)).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 1,
            },
        );
        Ok(())
    }

    /// Fused gated MLP input: `out = act(X G^T, X U^T)` evaluated tile by tile, sharing one
    /// activation quantization and one pool dispatch with zero intermediate `gate`/`up` buffers.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `gate` and `up` differ in shape or `x`/`out` are too small.
    pub fn qmm_glu<A>(
        gate: &Self,
        up: &Self,
        x: &[f32],
        num_tokens: usize,
        activation: &A,
        out: &mut [f32],
    ) -> Result<()>
    where
        A: Fn(&mut [f32], &[f32]) + Sync,
    {
        gate.validate()?;
        up.validate()?;
        let out_len = num_tokens * gate.out_features;
        let same_shape = gate.out_features == up.out_features
            && gate.in_features == up.in_features
            && gate.col_blocks32 == up.col_blocks32;
        if x.len() < num_tokens.saturating_mul(gate.in_features) {
            return Err(Error::InvalidShape(
                "Q4Tile4x8Matrix::qmm_glu: input x buffer too small".to_owned(),
            ));
        }
        let Some(out) = out
            .get_mut(..out_len)
            .filter(|slice| slice.len() == out_len && same_shape)
        else {
            return Err(Error::InvalidShape(format!(
                "Q4Tile4x8Matrix::qmm_glu: gate [{}, {}] / up [{}, {}] need matching shapes and out {out_len}",
                gate.out_features, gate.in_features, up.out_features, up.in_features
            )));
        };
        if num_tokens == 0 || gate.out_features == 0 {
            return Ok(());
        }
        let group_work_bytes = gate
            .storage_bytes()
            .saturating_add(up.storage_bytes())
            .saturating_mul(num_tokens);
        let shape = gate.block_shape_for_group(num_tokens, group_work_bytes, 1);
        let table = match Int8DotIsa::detect() {
            Int8DotIsa::PortableScalar => flm_cpu_kernels::CpuKernelTable::scalar(),
            Int8DotIsa::PortableWideSimd => flm_cpu_kernels::active_table(),
        };
        with_quantized_affine_activations(
            x,
            num_tokens,
            gate.in_features,
            gate.col_blocks32,
            |x_q8| {
                flm_common::parallel_scoped::scoped_column_blocks_mut(
                    shape.split(out, gate.out_features, TILE_ROWS),
                    |block, view| {
                        let worker_guard = crate::matmul::enter_matmul_worker();
                        gate.eval_glu_column_block(
                            up,
                            block * shape.tiles,
                            table,
                            x_q8,
                            activation,
                            view,
                        );
                        drop(worker_guard);
                    },
                );
            },
        );
        record_repacked_qmv_invocations(match u64::try_from(num_tokens * 2).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 2,
        });
        Ok(())
    }

    fn eval_glu_column_block<A>(
        &self,
        up: &Self,
        first_tile: usize,
        table: &flm_cpu_kernels::CpuKernelTable,
        x_q8: &[BlockQ8_1],
        activation: &A,
        mut view: flm_common::parallel_scoped::ColumnBlockMut<'_, f32>,
    ) where
        A: Fn(&mut [f32], &[f32]) + Sync,
    {
        let first_token = view.row_start();
        let xs = |t: usize| {
            let token = first_token + t;
            x_q8.get(token * self.col_blocks32..(token + 1) * self.col_blocks32)
                .unwrap_or(&[])
        };
        let (tokens, cols) = (view.rows(), view.cols());
        let full_tiles = cols.div_euclid(TILE_ROWS);
        let total_tiles = cols.div_ceil(TILE_ROWS);
        if tokens == 1 {
            let x0 = xs(0);
            let mut local_tile = 0usize;
            while local_tile + 2 <= full_tiles {
                let first_col = local_tile * TILE_ROWS;
                let tile_idx = first_tile + local_tile;
                let (ga, gb) = qmv_repacked_tile_pair(self, tile_idx, tile_idx + 1, x0, table);
                let (ua, ub) = qmv_repacked_tile_pair(up, tile_idx, tile_idx + 1, x0, table);
                let mut g8 = concat_tile_pair(ga, gb);
                let u8 = concat_tile_pair(ua, ub);
                activation(&mut g8, &u8);
                if let Some(row) = view.row_mut(0)
                    && let Some(dst) = row.get_mut(first_col..first_col + PAIR_ROWS)
                {
                    dst.copy_from_slice(&g8);
                }
                local_tile += 2;
            }
            while local_tile < total_tiles {
                let first_col = local_tile * TILE_ROWS;
                let count = (cols - first_col).min(TILE_ROWS);
                let tile_idx = first_tile + local_tile;
                let mut g = qmv_repacked_tile(self, tile_idx, x0, table);
                let u = qmv_repacked_tile(up, tile_idx, x0, table);
                if let (Some(gs), Some(us)) = (g.get_mut(..count), u.get(..count)) {
                    activation(gs, us);
                }
                if let Some(row) = view.row_mut(0)
                    && let (Some(dst), Some(src)) =
                        (row.get_mut(first_col..first_col + count), g.get(..count))
                {
                    dst.copy_from_slice(src);
                }
                local_tile += 1;
            }
            return;
        }
        let max_gemm = flm_cpu_kernels::kernels::tile_qmv::MAX_AFFINE4_GEMM_TOKENS;
        for token_start in (0..tokens).step_by(TOKEN_BLOCK) {
            let token_end = (token_start + TOKEN_BLOCK).min(tokens);
            let mut local_tile = 0usize;
            while local_tile + 2 <= full_tiles {
                let first_col = local_tile * TILE_ROWS;
                let tile_idx = first_tile + local_tile;
                let mut token = token_start;
                while token < token_end {
                    let grp = (token_end - token).min(max_gemm);
                    macro_rules! run_pair {
                        ($nt:literal) => {{
                            let x_n = std::array::from_fn::<_, $nt, _>(|i| xs(token + i));
                            let ga = qmm_repacked_tile(self, tile_idx, x_n, table);
                            let gb = qmm_repacked_tile(self, tile_idx + 1, x_n, table);
                            let ua = qmm_repacked_tile(up, tile_idx, x_n, table);
                            let ub = qmm_repacked_tile(up, tile_idx + 1, x_n, table);
                            for (t, ((&ga_t, &gb_t), (&ua_t, &ub_t))) in
                                ga.iter().zip(&gb).zip(ua.iter().zip(&ub)).enumerate()
                            {
                                let mut g8 = concat_tile_pair(ga_t, gb_t);
                                let u8 = concat_tile_pair(ua_t, ub_t);
                                activation(&mut g8, &u8);
                                if let Some(row) = view.row_mut(token + t)
                                    && let Some(dst) = row.get_mut(first_col..first_col + PAIR_ROWS)
                                {
                                    dst.copy_from_slice(&g8);
                                }
                            }
                        }};
                    }
                    match grp {
                        1 => run_pair!(1),
                        2 => run_pair!(2),
                        3 => run_pair!(3),
                        _ => run_pair!(4),
                    }
                    token += grp;
                }
                local_tile += 2;
            }
            while local_tile < total_tiles {
                let first_col = local_tile * TILE_ROWS;
                let count = (cols - first_col).min(TILE_ROWS);
                let tile_idx = first_tile + local_tile;
                let mut token = token_start;
                while token < token_end {
                    let grp = (token_end - token).min(max_gemm);
                    macro_rules! run_single {
                        ($nt:literal) => {{
                            let x_n = std::array::from_fn::<_, $nt, _>(|i| xs(token + i));
                            let mut g = qmm_repacked_tile(self, tile_idx, x_n, table);
                            let u = qmm_repacked_tile(up, tile_idx, x_n, table);
                            for (gr, ur) in g.iter_mut().zip(&u) {
                                if let (Some(gs), Some(us)) = (gr.get_mut(..count), ur.get(..count))
                                {
                                    activation(gs, us);
                                }
                            }
                            store_affine_tile_lanes(&mut view, first_col, count, token, &g);
                        }};
                    }
                    match grp {
                        1 => run_single!(1),
                        2 => run_single!(2),
                        3 => run_single!(3),
                        _ => run_single!(4),
                    }
                    token += grp;
                }
                local_tile += 1;
            }
        }
    }
}

#[inline]
fn store_affine_tile_lanes<const NT: usize>(
    out: &mut flm_common::parallel_scoped::ColumnBlockMut<'_, f32>,
    first_col: usize,
    count: usize,
    first_token: usize,
    accs: &[[f32; TILE_ROWS]; NT],
) {
    for (offset, acc) in accs.iter().enumerate() {
        if let Some(row) = out.row_mut(first_token + offset)
            && let (Some(dst), Some(src)) =
                (row.get_mut(first_col..first_col + count), acc.get(..count))
        {
            dst.copy_from_slice(src);
        }
    }
}

fn with_quantized_affine_activations(
    x: &[f32],
    num_tokens: usize,
    in_features: usize,
    col_blocks32: usize,
    body: impl FnOnce(&[BlockQ8_1]),
) {
    crate::q8_act::with_q8_1_tls_scratch(num_tokens * col_blocks32, |x_q8| {
        if num_tokens <= QUANT_TOKENS_PER_CHUNK {
            for (x_tok, q8_tok) in x
                .chunks_exact(in_features)
                .zip(x_q8.chunks_exact_mut(col_blocks32))
                .take(num_tokens)
            {
                quantize_row_q8_1(x_tok, q8_tok);
            }
        } else {
            let tokens_per_chunk_blocks = QUANT_TOKENS_PER_CHUNK * col_blocks32;
            flm_common::parallel_scoped::scoped_chunks_mut(
                x_q8,
                tokens_per_chunk_blocks,
                |chunk, q8_chunk| {
                    let first_elem = chunk * QUANT_TOKENS_PER_CHUNK * in_features;
                    let x_chunk = x.get(first_elem..).unwrap_or(&[]);
                    for (x_tok, q8_tok) in x_chunk
                        .chunks_exact(in_features)
                        .zip(q8_chunk.chunks_exact_mut(col_blocks32))
                    {
                        quantize_row_q8_1(x_tok, q8_tok);
                    }
                },
            );
        }
        body(x_q8);
    });
}

/// Evaluate batched `out = X @ W^T` (`num_tokens` rows) on a 4-row interleaved [`Q4Tile4x8Matrix`]
/// via [`flm_cpu_kernels::CpuKernelTable::qmm_tile_affine4_q8_1`] (`L141.C.1`).
///
/// Keeps each 4-row weight tile hot in L1 cache across [`flm_cpu_kernels::kernels::tile_qmv::MAX_AFFINE4_GEMM_TOKENS`]
/// activation rows per pass and writes directly into `out` via [`flm_common::parallel_scoped::scoped_column_blocks_mut`].
///
/// # Errors
/// Returns [`Error::InvalidShape`] if dimensions mismatch.
pub fn compute_qmm_repacked_4x8<S: ScaleBiasParam + 'static, B: ScaleBiasParam + 'static>(
    repacked: &Q4Tile4x8Matrix<S, B>,
    x: &[f32],
    num_tokens: usize,
    out: &mut [f32],
) -> Result<()> {
    repacked.validate()?;
    let in_features = repacked.in_features;
    let out_features = repacked.out_features;
    if x.len() < num_tokens.saturating_mul(in_features) {
        return Err(Error::InvalidShape(
            "compute_qmm_repacked_4x8: input x buffer too small".to_owned(),
        ));
    }
    if out.len() < num_tokens.saturating_mul(out_features) {
        return Err(Error::InvalidShape(
            "compute_qmm_repacked_4x8: output buffer too small".to_owned(),
        ));
    }
    if num_tokens == 0 || out_features == 0 {
        return Ok(());
    }
    if num_tokens == 1 {
        let x_row = x.get(..in_features).map_or(&[][..], |s| s);
        let out_row = out.get_mut(..out_features).map_or(&mut [][..], |s| s);
        return compute_qmv_repacked_4x8(repacked, x_row, out_row);
    }
    Q4Tile4x8Matrix::qmm_group([repacked], x, num_tokens, [out])
}

pub use crate::repack_gguf::*;
