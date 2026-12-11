//! Allocation-exact and row-streamed construction of [`Q4Tile4x8Matrix`] (`L170.B.2`).
//!
//! [`repack_q4_tile_4x8`](crate::repack::repack_q4_tile_4x8) and [`repack_q4_tile_4x8_rows`] share
//! `TileOutputs`, which allocates every interleaved output buffer exactly once in its final
//! `Arc<[_]>` storage. Building a `Vec` and converting it with `Arc::from` would copy the whole
//! matrix and leave the freed `Vec` pages in the process footprint (Darwin's allocator keeps freed
//! large blocks resident), tripling the apparent cost of every repacked projection on iOS.
//!
//! [`repack_q4_tile_4x8_rows`] additionally pulls row-major rows in blocks of
//! [`REPACK_ROWS_PER_BLOCK`] from a caller callback, so a projection read from storage is repacked
//! without materialising its row-major copy: peak memory is the tiles plus one staging block.

use std::{ops::Range, sync::Arc};

use flm_common::{Error, Result};
use flm_simd::{Q4_WORDS_PER_BLOCK32, Q8_BLOCK_ELEMS};

use crate::{
    matmul::{QuantizedShape, ScaleBiasParam},
    repack::{Q4Tile4x8Matrix, TILE_ROWS, TILE_U32_WORDS},
};

/// Output rows staged per [`repack_q4_tile_4x8_rows`] callback (a multiple of [`TILE_ROWS`]).
pub const REPACK_ROWS_PER_BLOCK: usize = 512;

/// `Arc<[T]>` of `len` copies of `value`, allocated in place (`TrustedLen` collection).
fn arc_filled<T: Copy>(value: T, len: usize) -> Arc<[T]> {
    std::iter::repeat_n(value, len).collect()
}

/// Interleaved tile buffers of one [`Q4Tile4x8Matrix`] under construction.
pub(crate) struct TileOutputs<S, B> {
    shape: QuantizedShape,
    num_row_tiles: usize,
    col_blocks32: usize,
    groups_per_row: usize,
    words_per_row: usize,
    tile_words: Arc<[[u32; TILE_U32_WORDS]]>,
    tiled_scales: Arc<[[S; TILE_ROWS]]>,
    tiled_biases: Arc<[[B; TILE_ROWS]]>,
}

impl<S: ScaleBiasParam + Default, B: ScaleBiasParam + Default> TileOutputs<S, B> {
    /// Allocate zeroed tile buffers for `shape`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] unless `group_size` is a non-zero multiple of `32`.
    pub(crate) fn new(shape: QuantizedShape) -> Result<Self> {
        let QuantizedShape {
            out_features,
            in_features,
            group_size,
        } = shape;
        if group_size == 0 || !group_size.is_multiple_of(Q8_BLOCK_ELEMS) {
            return Err(Error::InvalidShape(format!(
                "repack_q4_tile_4x8: group_size ({group_size}) must be a non-zero multiple of {Q8_BLOCK_ELEMS}"
            )));
        }
        let num_row_tiles = out_features.div_ceil(TILE_ROWS);
        let col_blocks32 = in_features.div_euclid(Q8_BLOCK_ELEMS);
        let groups_per_row = shape.groups_per_row();
        let param_len = num_row_tiles.saturating_mul(groups_per_row);
        Ok(Self {
            shape,
            num_row_tiles,
            col_blocks32,
            groups_per_row,
            words_per_row: shape.words_per_row(),
            tile_words: arc_filled(
                [0_u32; TILE_U32_WORDS],
                num_row_tiles.saturating_mul(col_blocks32),
            ),
            tiled_scales: arc_filled([S::default(); TILE_ROWS], param_len),
            tiled_biases: arc_filled([B::default(); TILE_ROWS], param_len),
        })
    }

    /// Interleave the row-major rows `first_row..` held in `w_q` / `scales` / `biases` (whole rows,
    /// `first_row` a multiple of [`TILE_ROWS`]) into their tiles.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if the rows are misaligned, ragged, or past `out_features`.
    pub(crate) fn pack_rows(
        &mut self,
        first_row: usize,
        w_q: &[u32],
        scales: &[S],
        biases: &[B],
    ) -> Result<()> {
        let (wpr, gpr) = (self.words_per_row, self.groups_per_row);
        let rows = if wpr == 0 {
            0
        } else {
            w_q.len().div_euclid(wpr)
        };
        if !first_row.is_multiple_of(TILE_ROWS)
            || w_q.len() != rows.saturating_mul(wpr)
            || scales.len() != rows.saturating_mul(gpr)
            || biases.len() != rows.saturating_mul(gpr)
            || first_row.saturating_add(rows) > self.shape.out_features
        {
            return Err(Error::InvalidShape(format!(
                "repack_q4_tile_4x8: row block at {first_row} ({} words, {} scales, {} biases) does not match {:?}",
                w_q.len(),
                scales.len(),
                biases.len(),
                self.shape
            )));
        }
        let first_tile = first_row.div_euclid(TILE_ROWS);
        let blocks = self.col_blocks32;
        let (Some(words), Some(tile_scales), Some(tile_biases)) = (
            Arc::get_mut(&mut self.tile_words),
            Arc::get_mut(&mut self.tiled_scales),
            Arc::get_mut(&mut self.tiled_biases),
        ) else {
            return Err(Error::InvalidShape(
                "repack_q4_tile_4x8: tile buffers shared during construction".to_owned(),
            ));
        };
        let (Some(dst_words), Some(dst_scales), Some(dst_biases)) = (
            words.get_mut(first_tile.saturating_mul(blocks)..),
            tile_scales.get_mut(first_tile.saturating_mul(gpr)..),
            tile_biases.get_mut(first_tile.saturating_mul(gpr)..),
        ) else {
            return Err(Error::InvalidShape(format!(
                "repack_q4_tile_4x8: first_tile ({first_tile}) exceeds tile buffer capacity ({})",
                self.num_row_tiles
            )));
        };
        let sources = w_q
            .chunks(TILE_ROWS * wpr)
            .zip(scales.chunks(TILE_ROWS * gpr))
            .zip(biases.chunks(TILE_ROWS * gpr));
        let targets = dst_words
            .chunks_mut(blocks)
            .zip(dst_scales.chunks_mut(gpr))
            .zip(dst_biases.chunks_mut(gpr));
        for (((tile_w, tile_s), tile_b), ((out_w, out_s), out_b)) in sources.zip(targets) {
            for (lane, w_row) in tile_w.chunks_exact(wpr).enumerate() {
                for (src, dst) in w_row
                    .as_chunks::<Q4_WORDS_PER_BLOCK32>()
                    .0
                    .iter()
                    .zip(out_w.iter_mut())
                {
                    if let Some(lane_words) =
                        dst.as_chunks_mut::<Q4_WORDS_PER_BLOCK32>().0.get_mut(lane)
                    {
                        lane_words.copy_from_slice(src);
                    }
                }
            }
            let param_rows = tile_s.chunks_exact(gpr).zip(tile_b.chunks_exact(gpr));
            for (lane, (s_row, b_row)) in param_rows.enumerate() {
                let params = s_row.iter().zip(b_row);
                for ((&scale, &bias), (out_scale, out_bias)) in
                    params.zip(out_s.iter_mut().zip(out_b.iter_mut()))
                {
                    if let (Some(s), Some(b)) = (out_scale.get_mut(lane), out_bias.get_mut(lane)) {
                        *s = scale;
                        *b = bias;
                    }
                }
            }
        }
        Ok(())
    }

    /// Finish construction.
    pub(crate) fn finish(self) -> Q4Tile4x8Matrix<S, B> {
        Q4Tile4x8Matrix {
            shape: self.shape,
            tile_words: self.tile_words,
            tiled_scales: self.tiled_scales,
            tiled_biases: self.tiled_biases,
            out_features: self.shape.out_features,
            in_features: self.shape.in_features,
            group_size: self.shape.group_size,
            num_row_tiles: self.num_row_tiles,
            col_blocks32: self.col_blocks32,
            groups_per_row: self.groups_per_row,
        }
    }
}

/// Repack a row-major 4-bit affine matrix of `shape`, read block by block through `fill_rows`,
/// into a [`Q4Tile4x8Matrix`] identical to [`repack_q4_tile_4x8`](crate::repack::repack_q4_tile_4x8).
///
/// `fill_rows(rows, w_q, scales, biases)` must write the row-major packed words
/// (`rows.len() * words_per_row`) and the scales / biases (`rows.len() * groups_per_row`) of
/// output rows `rows`; at most [`REPACK_ROWS_PER_BLOCK`] rows are requested per call.
///
/// # Errors
/// Returns [`Error::InvalidShape`] for unsupported shapes and propagates `fill_rows` errors.
pub fn repack_q4_tile_4x8_rows<S, B, F>(
    shape: QuantizedShape,
    mut fill_rows: F,
) -> Result<Q4Tile4x8Matrix<S, B>>
where
    S: ScaleBiasParam + Default,
    B: ScaleBiasParam + Default,
    F: FnMut(Range<usize>, &mut [u32], &mut [S], &mut [B]) -> Result<()>,
{
    let mut out = TileOutputs::new(shape)?;
    let (wpr, gpr) = (shape.words_per_row(), shape.groups_per_row());
    let block_rows = REPACK_ROWS_PER_BLOCK.min(shape.out_features);
    let mut w_stage = vec![0_u32; block_rows.saturating_mul(wpr)];
    let mut s_stage = vec![S::default(); block_rows.saturating_mul(gpr)];
    let mut b_stage = vec![B::default(); block_rows.saturating_mul(gpr)];
    let mut first_row = 0;
    while first_row < shape.out_features {
        let rows = shape.out_features.saturating_sub(first_row).min(block_rows);
        let (Some(w), Some(s), Some(b)) = (
            w_stage.get_mut(..rows.saturating_mul(wpr)),
            s_stage.get_mut(..rows.saturating_mul(gpr)),
            b_stage.get_mut(..rows.saturating_mul(gpr)),
        ) else {
            return Err(Error::InvalidShape(format!(
                "repack_q4_tile_4x8_rows: staging block of {rows} rows exceeds {block_rows}"
            )));
        };
        fill_rows(first_row..first_row.saturating_add(rows), w, s, b)?;
        out.pack_rows(first_row, w, s, b)?;
        first_row = first_row.saturating_add(rows);
    }
    Ok(out.finish())
}
