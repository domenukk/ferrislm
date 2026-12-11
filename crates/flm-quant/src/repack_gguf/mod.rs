//! Interleaved 4-row tile weight repacking for GGUF K-quant and block-quant CPU GEMV/GEMM (`L180.B`).
//!
//! Covers `Q4_K`, `Q5_K`, `Q6_K`, `Q3_K`, `Q2_K`, `IQ4_XS`, `IQ4_NL`, and `Q8_0`.
//!
//! Transposes groups of `4` consecutive output rows (`r0..r3`) per column block or super-block
//! into contiguous 4-row tiles (`[num_row_tiles, blocks_per_row, 4]`), eliminating 4-stream L1D
//! prefetcher thrashing while preserving exact floating-point accumulation order through
//! [`flm_cpu_kernels::CpuKernelTable`].

mod codecs;
mod repack_gguf_tail;

pub use codecs::{GgufWireBlock, decode_gguf_wire_blocks, encode_gguf_wire_blocks};
use flm_common::{Error, Result, parallel_scoped::scoped_chunks_mut};
use flm_cpu_kernels::CpuKernelTable;
use flm_simd::Q8_BLOCK_ELEMS;
pub use repack_gguf_tail::*;

use crate::{
    calibration::quantizers::round_clamp_i8,
    convert::{f16_bits_to_f32, f32_to_f16_bits},
    gguf_blocks::BlockQ8_0,
    iq4_nl::{BLOCK_IQ4_NL_BYTES, BLOCK_IQ4_XS_BYTES, BlockIQ4_NL, BlockIQ4_XS},
    k_quants::{
        BLOCK_Q2_K_BYTES, BLOCK_Q3_K_BYTES, BLOCK_Q4_K_BYTES, BLOCK_Q5_K_BYTES, BLOCK_Q6_K_BYTES,
        BlockQ2_K, BlockQ3_K, BlockQ4_K, BlockQ5_K, BlockQ6_K, BlockQ8_K, QK_K, quantize_row_q8_k,
        with_q8_k_tls_scratch,
    },
    q8_act::{BlockQ8_1, quantize_row_q8_1, with_q8_1_tls_scratch},
    repack::{TILE_ROWS, record_repacked_qmv_invocations},
};

/// Minimum matrix element count (`out_features * in_features`) before fanning GGUF tile QMV across [`flm_common::Parallelism`].
const MIN_PARALLEL_GGUF_ELEMS: usize = 64 * 1024;
/// Minimum rows per parallel worker chunk (aligned to `TILE_ROWS = 4`).
const MIN_PARALLEL_CHUNK_ROWS: usize = 64;

pub(crate) fn parallel_row_chunk_size(out_features: usize, in_features: usize) -> usize {
    if out_features.saturating_mul(in_features) < MIN_PARALLEL_GGUF_ELEMS {
        return out_features.max(TILE_ROWS);
    }
    let workers = flm_common::Parallelism::host_gemv_worker_count();
    if workers <= 1 {
        return out_features.max(TILE_ROWS);
    }
    out_features
        .div_ceil(workers * 4)
        .max(MIN_PARALLEL_CHUNK_ROWS)
        .next_multiple_of(TILE_ROWS)
}

/// Exact byte size of a single [`BlockQ8_0`] block (`2 B` `f16` `d` + `32 B` `qs` = `34 B`).
pub const BLOCK_Q8_0_BYTES: usize = 34;

/// Decode a single 34-byte `Q8_0` block without heap allocation (`L180.B`).
#[inline]
#[must_use]
pub fn decode_q8_0_block(chunk: &[u8; BLOCK_Q8_0_BYTES]) -> BlockQ8_0 {
    <BlockQ8_0 as GgufWireBlock<Q8_BLOCK_ELEMS, BLOCK_Q8_0_BYTES>>::from_gguf_chunk(chunk)
}

/// Append a single [`BlockQ8_0`] in canonical 34-byte GGUF layout to `out` (`L180.B`).
#[inline]
pub fn encode_q8_0_block_into(blk: &BlockQ8_0, out: &mut Vec<u8>) {
    let mut buf = [0_u8; BLOCK_Q8_0_BYTES];
    <BlockQ8_0 as GgufWireBlock<Q8_BLOCK_ELEMS, BLOCK_Q8_0_BYTES>>::write_gguf_chunk(blk, &mut buf);
    out.extend_from_slice(&buf);
}

/// Maximum signed 8-bit integer magnitude (`127.0`) for [`BlockQ8_0`].
const MAX_Q8_0_F32: f32 = 127.0;

/// Quantize a 32-element `f32` slice into a single [`BlockQ8_0`] block (`L141.C.1`).
#[must_use]
pub fn quantize_block_q8_0(src: &[f32; Q8_BLOCK_ELEMS]) -> BlockQ8_0 {
    let mut amax = 0.0f32;
    for &v in src {
        if v.is_finite() {
            amax = amax.max(v.abs());
        }
    }
    if amax == 0.0 {
        return BlockQ8_0 {
            d: 0,
            qs: [0i8; Q8_BLOCK_ELEMS],
        };
    }
    let d_bits = f32_to_f16_bits(amax / MAX_Q8_0_F32);
    let d_f32 = f16_bits_to_f32(d_bits);
    let inv_d = if d_f32 > 0.0 { 1.0 / d_f32 } else { 0.0 };
    let mut qs = [0i8; Q8_BLOCK_ELEMS];
    for (dst, &v) in qs.iter_mut().zip(src.iter()) {
        *dst = round_clamp_i8(v * inv_d, -127, 127);
    }
    BlockQ8_0 { d: d_bits, qs }
}

/// Quantize a contiguous slice of `f32` weights into [`BlockQ8_0`] blocks (`L141.C.1`).
pub fn quantize_row_q8_0(x: &[f32], out: &mut [BlockQ8_0]) {
    let (chunks, _) = x.as_chunks::<Q8_BLOCK_ELEMS>();
    for (dst, chunk) in out.iter_mut().zip(chunks.iter()) {
        *dst = quantize_block_q8_0(chunk);
    }
}

/// Dequantize a slice of [`BlockQ8_0`] blocks into `out` (`L141.C.1`).
pub fn dequantize_row_q8_0(blocks: &[BlockQ8_0], out: &mut [f32]) {
    let (out_chunks, _) = out.as_chunks_mut::<Q8_BLOCK_ELEMS>();
    for (blk, dst) in blocks.iter().zip(out_chunks.iter_mut()) {
        blk.dequantize_into(dst);
    }
}

/// Evaluate `out = W * x` for a row-major [`BlockQ8_0`] weight matrix `W` via [`CpuKernelTable`] (`L141.C.1`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if dimensions mismatch.
pub fn qmv_q8_0(
    w_q8_0: &[BlockQ8_0],
    out_features: usize,
    in_features: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    if in_features == 0 || !in_features.is_multiple_of(Q8_BLOCK_ELEMS) {
        return Err(Error::InvalidShape(format!(
            "qmv_q8_0: in_features ({in_features}) must be a non-zero multiple of {Q8_BLOCK_ELEMS}"
        )));
    }
    let col_blocks32 = in_features.div_euclid(Q8_BLOCK_ELEMS);
    if w_q8_0.len() != out_features * col_blocks32
        || x.len() != in_features
        || out.len() != out_features
    {
        return Err(Error::InvalidShape(
            "qmv_q8_0: weight, x, or out slice length mismatch".to_owned(),
        ));
    }
    let table = flm_cpu_kernels::active_table();
    with_q8_1_tls_scratch(col_blocks32, |x_q8| {
        quantize_row_q8_1(x, x_q8);
        for (row_w, dst) in w_q8_0.chunks_exact(col_blocks32).zip(out.iter_mut()) {
            let mut sum = 0.0f32;
            for (w_blk, x_blk) in row_w.iter().zip(x_q8.iter()) {
                sum += (table.vec_dot_q8_0_q8_1)(
                    f16_bits_to_f32(w_blk.d),
                    &w_blk.qs,
                    x_blk.d,
                    x_blk.sum,
                    &x_blk.qs,
                );
            }
            *dst = sum;
        }
    });
    Ok(())
}

fn repack_tiles_core<B: Copy>(
    fn_name: &str,
    blocks: &[B],
    zero_blk: B,
    out_features: usize,
    in_features: usize,
    group_elems: usize,
) -> Result<(Vec<[B; TILE_ROWS]>, usize, usize)> {
    if in_features == 0 || !in_features.is_multiple_of(group_elems) {
        return Err(Error::InvalidShape(format!(
            "{fn_name}: in_features ({in_features}) must be a non-zero multiple of {group_elems}"
        )));
    }
    let blocks_per_row = in_features.div_euclid(group_elems);
    if blocks.len() != out_features.saturating_mul(blocks_per_row) {
        return Err(Error::InvalidShape(format!(
            "{fn_name}: blocks.len() ({}) != out_features ({out_features}) * blocks_per_row ({blocks_per_row})",
            blocks.len()
        )));
    }
    let num_row_tiles = out_features.div_ceil(TILE_ROWS);
    let mut tiled = vec![[zero_blk; TILE_ROWS]; num_row_tiles * blocks_per_row];
    for (row, row_src) in blocks.chunks_exact(blocks_per_row).enumerate() {
        let tile_idx = row.div_euclid(TILE_ROWS);
        let lane = row % TILE_ROWS;
        if let Some(tile_dst) =
            tiled.get_mut(tile_idx * blocks_per_row..(tile_idx + 1) * blocks_per_row)
        {
            for (pack, &blk) in tile_dst.iter_mut().zip(row_src) {
                if let Some(slot) = pack.get_mut(lane) {
                    *slot = blk;
                }
            }
        }
    }
    Ok((tiled, num_row_tiles, blocks_per_row))
}

pub(crate) fn repack_tiles_from_wire_bytes<const ELEMS: usize, const BYTES: usize, B>(
    label: &str,
    raw_bytes: &[u8],
    out_features: usize,
    in_features: usize,
) -> Result<(Vec<[B; TILE_ROWS]>, usize, usize)>
where
    B: GgufWireBlock<ELEMS, BYTES>,
{
    if in_features == 0 || !in_features.is_multiple_of(ELEMS) {
        return Err(Error::InvalidShape(format!(
            "{label}: in_features ({in_features}) must be a non-zero multiple of {ELEMS}"
        )));
    }
    let blocks_per_row = in_features.div_euclid(ELEMS);
    let (chunks, rem) = raw_bytes.as_chunks::<BYTES>();
    if !rem.is_empty() || chunks.len() != out_features.saturating_mul(blocks_per_row) {
        return Err(Error::InvalidShape(format!(
            "{label}: raw_bytes ({}) != {out_features} * {blocks_per_row} * {BYTES}",
            raw_bytes.len()
        )));
    }
    let num_row_tiles = out_features.div_ceil(TILE_ROWS);
    let mut tiled = vec![[B::ZERO; TILE_ROWS]; num_row_tiles * blocks_per_row];
    for (row, row_chunks) in chunks.chunks_exact(blocks_per_row).enumerate() {
        let tile_idx = row.div_euclid(TILE_ROWS);
        let lane = row % TILE_ROWS;
        if let Some(tile_dst) =
            tiled.get_mut(tile_idx * blocks_per_row..(tile_idx + 1) * blocks_per_row)
        {
            for (pack, chunk) in tile_dst.iter_mut().zip(row_chunks) {
                if let Some(slot) = pack.get_mut(lane) {
                    *slot = B::from_gguf_chunk(chunk);
                }
            }
        }
    }
    Ok((tiled, num_row_tiles, blocks_per_row))
}

fn unpack_tiles_core<B: Copy>(
    tiled_blocks: &[[B; TILE_ROWS]],
    zero_blk: B,
    out_features: usize,
    num_row_tiles: usize,
    blocks_per_row: usize,
) -> Vec<B> {
    let mut out = vec![zero_blk; out_features * blocks_per_row];
    for tile_idx in 0..num_row_tiles {
        let base_row = tile_idx * TILE_ROWS;
        for blk_idx in 0..blocks_per_row {
            let Some(pack) = tiled_blocks.get(tile_idx * blocks_per_row + blk_idx) else {
                continue;
            };
            for lane in 0..TILE_ROWS {
                let row = base_row + lane;
                if row < out_features
                    && let (Some(&blk), Some(dst)) =
                        (pack.get(lane), out.get_mut(row * blocks_per_row + blk_idx))
                {
                    *dst = blk;
                }
            }
        }
    }
    out
}

pub(crate) fn unpack_tiles_to_wire_bytes<const ELEMS: usize, const BYTES: usize, B>(
    tiled_blocks: &[[B; TILE_ROWS]],
    out_features: usize,
    blocks_per_row: usize,
) -> Vec<u8>
where
    B: GgufWireBlock<ELEMS, BYTES>,
{
    let mut out = vec![0u8; out_features * blocks_per_row * BYTES];
    let (dst_chunks, _) = out.as_chunks_mut::<BYTES>();
    for (row, dst_row) in dst_chunks.chunks_exact_mut(blocks_per_row).enumerate() {
        let tile_idx = row.div_euclid(TILE_ROWS);
        let lane = row % TILE_ROWS;
        if let Some(src_tile) =
            tiled_blocks.get(tile_idx * blocks_per_row..(tile_idx + 1) * blocks_per_row)
        {
            for (dst_chunk, pack) in dst_row.iter_mut().zip(src_tile) {
                if let Some(blk) = pack.get(lane) {
                    blk.write_gguf_chunk(dst_chunk);
                }
            }
        }
    }
    out
}

pub(crate) fn permute_tiled_heads_2<B: Copy>(
    src_tiled: &[[B; TILE_ROWS]],
    zero_blk: B,
    out_features: usize,
    blocks_per_row: usize,
    num_heads: usize,
    head_dim: usize,
) -> Vec<[B; TILE_ROWS]> {
    let num_row_tiles = out_features.div_ceil(TILE_ROWS);
    let mut dst_tiled = vec![[zero_blk; TILE_ROWS]; num_row_tiles * blocks_per_row];
    let q_dim = num_heads.saturating_mul(head_dim);
    let mut copy_row = |src_row: usize, dst_row: usize| {
        let (s_tile, s_lane) = (src_row.div_euclid(TILE_ROWS), src_row % TILE_ROWS);
        let (d_tile, d_lane) = (dst_row.div_euclid(TILE_ROWS), dst_row % TILE_ROWS);
        for blk_idx in 0..blocks_per_row {
            if let Some(&blk) = src_tiled
                .get(s_tile * blocks_per_row + blk_idx)
                .and_then(|p| p.get(s_lane))
                && let Some(dst_slot) = dst_tiled
                    .get_mut(d_tile * blocks_per_row + blk_idx)
                    .and_then(|p| p.get_mut(d_lane))
            {
                *dst_slot = blk;
            }
        }
    };
    for h in 0..num_heads {
        let q_src = h * 2 * head_dim;
        let q_dst = h * head_dim;
        for r in 0..head_dim {
            copy_row(q_src + r, q_dst + r);
            copy_row(q_src + head_dim + r, q_dim + q_dst + r);
        }
    }
    dst_tiled
}

/// Generic 4-row interleaved 256-weight super-block matrix (`Q4_K`, `Q5_K`, `Q6_K`, `Q3_K`, `Q2_K`, `IQ4_XS`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SuperblockTile4x8Matrix<B, const BLOCK_BYTES: usize> {
    /// Interleaved 4-row super-blocks: `[num_row_tiles, superblocks_per_row, 4_rows]`.
    pub tiled_blocks: Vec<[B; TILE_ROWS]>,
    /// Original (unpadded) output rows (`N`).
    pub out_features: usize,
    /// Input columns (`K`, multiple of `256`).
    pub in_features: usize,
    /// Number of 4-row tiles (`out_features.div_ceil(4)`).
    pub num_row_tiles: usize,
    /// Number of 256-weight super-blocks per row (`in_features / 256`).
    pub superblocks_per_row: usize,
}

impl<B, const BLOCK_BYTES: usize> SuperblockTile4x8Matrix<B, BLOCK_BYTES> {
    /// Validate internal buffer lengths and alignment invariants.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if dimensions or buffer lengths are inconsistent.
    pub fn validate(&self) -> Result<()> {
        if self.in_features == 0 || !self.in_features.is_multiple_of(QK_K) {
            return Err(Error::InvalidShape(format!(
                "SuperblockTile4x8Matrix: in_features ({}) must be a non-zero multiple of {QK_K}",
                self.in_features
            )));
        }
        let expected_tiles = self.out_features.div_ceil(TILE_ROWS);
        let expected_sbs = self.in_features.div_euclid(QK_K);
        if self.num_row_tiles != expected_tiles || self.superblocks_per_row != expected_sbs {
            return Err(Error::InvalidShape(
                "SuperblockTile4x8Matrix metadata dimensions mismatch".to_owned(),
            ));
        }
        if self.tiled_blocks.len() != expected_tiles * expected_sbs {
            return Err(Error::InvalidShape(format!(
                "SuperblockTile4x8Matrix: tiled_blocks.len() ({}) != {}",
                self.tiled_blocks.len(),
                expected_tiles * expected_sbs
            )));
        }
        Ok(())
    }

    /// Logical resident weight bytes (`out_features * superblocks_per_row * BLOCK_BYTES`).
    #[inline]
    #[must_use]
    pub const fn resident_weight_bytes(&self) -> usize {
        self.out_features * self.superblocks_per_row * BLOCK_BYTES
    }

    pub(crate) fn from_wire_bytes(
        label: &str,
        raw_bytes: &[u8],
        out_features: usize,
        in_features: usize,
    ) -> Result<Self>
    where
        B: GgufWireBlock<QK_K, BLOCK_BYTES>,
    {
        let (tiled_blocks, num_row_tiles, superblocks_per_row) =
            repack_tiles_from_wire_bytes::<QK_K, BLOCK_BYTES, B>(
                label,
                raw_bytes,
                out_features,
                in_features,
            )?;
        Ok(Self {
            tiled_blocks,
            out_features,
            in_features,
            num_row_tiles,
            superblocks_per_row,
        })
    }

    pub(crate) fn dequant_row_into(&self, tile_idx: usize, lane: usize, out: &mut [f32])
    where
        B: GgufWireBlock<QK_K, BLOCK_BYTES>,
    {
        let (chunks, _) = out.as_chunks_mut::<QK_K>();
        for (sb_idx, dst) in chunks.iter_mut().enumerate() {
            if let Some(w_blk) = self
                .tiled_blocks
                .get(tile_idx * self.superblocks_per_row + sb_idx)
                .and_then(|pack| pack.get(lane))
            {
                w_blk.dequantize_block_into(dst);
            }
        }
    }
}

/// Generic 4-row interleaved 32-weight block matrix (`IQ4_NL`, `Q8_0`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block32Tile4x8Matrix<B, const BLOCK_BYTES: usize> {
    /// Interleaved 4-row 32-weight blocks: `[num_row_tiles, col_blocks32, 4_rows]`.
    pub tiled_blocks: Vec<[B; TILE_ROWS]>,
    /// Original (unpadded) output rows (`N`).
    pub out_features: usize,
    /// Input columns (`K`, multiple of `32`).
    pub in_features: usize,
    /// Number of 4-row tiles (`out_features.div_ceil(4)`).
    pub num_row_tiles: usize,
    /// Number of 32-weight blocks per row (`in_features / 32`).
    pub col_blocks32: usize,
}

impl<B, const BLOCK_BYTES: usize> Block32Tile4x8Matrix<B, BLOCK_BYTES> {
    /// Validate internal buffer lengths and alignment invariants.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if dimensions or buffer lengths are inconsistent.
    pub fn validate(&self) -> Result<()> {
        if self.in_features == 0 || !self.in_features.is_multiple_of(Q8_BLOCK_ELEMS) {
            return Err(Error::InvalidShape(format!(
                "Block32Tile4x8Matrix: in_features ({}) must be a non-zero multiple of {Q8_BLOCK_ELEMS}",
                self.in_features
            )));
        }
        let expected_tiles = self.out_features.div_ceil(TILE_ROWS);
        let expected_blocks = self.in_features.div_euclid(Q8_BLOCK_ELEMS);
        if self.num_row_tiles != expected_tiles || self.col_blocks32 != expected_blocks {
            return Err(Error::InvalidShape(
                "Block32Tile4x8Matrix metadata dimensions mismatch".to_owned(),
            ));
        }
        if self.tiled_blocks.len() != expected_tiles * expected_blocks {
            return Err(Error::InvalidShape(format!(
                "Block32Tile4x8Matrix: tiled_blocks.len() ({}) != {}",
                self.tiled_blocks.len(),
                expected_tiles * expected_blocks
            )));
        }
        Ok(())
    }

    /// Logical resident weight bytes (`out_features * col_blocks32 * BLOCK_BYTES`).
    #[inline]
    #[must_use]
    pub const fn resident_weight_bytes(&self) -> usize {
        self.out_features * self.col_blocks32 * BLOCK_BYTES
    }

    pub(crate) fn from_wire_bytes(
        label: &str,
        raw_bytes: &[u8],
        out_features: usize,
        in_features: usize,
    ) -> Result<Self>
    where
        B: GgufWireBlock<Q8_BLOCK_ELEMS, BLOCK_BYTES>,
    {
        let (tiled_blocks, num_row_tiles, col_blocks32) =
            repack_tiles_from_wire_bytes::<Q8_BLOCK_ELEMS, BLOCK_BYTES, B>(
                label,
                raw_bytes,
                out_features,
                in_features,
            )?;
        Ok(Self {
            tiled_blocks,
            out_features,
            in_features,
            num_row_tiles,
            col_blocks32,
        })
    }

    pub(crate) fn dequant_row_into(&self, tile_idx: usize, lane: usize, out: &mut [f32])
    where
        B: GgufWireBlock<Q8_BLOCK_ELEMS, BLOCK_BYTES>,
    {
        let (chunks, _) = out.as_chunks_mut::<Q8_BLOCK_ELEMS>();
        for (blk_idx, dst) in chunks.iter_mut().enumerate() {
            if let Some(w_blk) = self
                .tiled_blocks
                .get(tile_idx * self.col_blocks32 + blk_idx)
                .and_then(|pack| pack.get(lane))
            {
                w_blk.dequantize_block_into(dst);
            }
        }
    }
}

/// 4-row interleaved [`BlockQ4_K`] super-block matrix (`144` B/superblock).
pub type Q4KTile4x8Matrix = SuperblockTile4x8Matrix<BlockQ4_K, BLOCK_Q4_K_BYTES>;
/// 4-row interleaved [`BlockQ5_K`] super-block matrix (`176` B/superblock, `L180.B`).
pub type Q5KTile4x8Matrix = SuperblockTile4x8Matrix<BlockQ5_K, BLOCK_Q5_K_BYTES>;
/// 4-row interleaved [`BlockQ6_K`] super-block matrix (`210` B/superblock).
pub type Q6KTile4x8Matrix = SuperblockTile4x8Matrix<BlockQ6_K, BLOCK_Q6_K_BYTES>;
/// 4-row interleaved [`BlockQ3_K`] super-block matrix (`110` B/superblock, `L180.B`).
pub type Q3KTile4x8Matrix = SuperblockTile4x8Matrix<BlockQ3_K, BLOCK_Q3_K_BYTES>;
/// 4-row interleaved [`BlockQ2_K`] super-block matrix (`84` B/superblock, `L180.B`).
pub type Q2KTile4x8Matrix = SuperblockTile4x8Matrix<BlockQ2_K, BLOCK_Q2_K_BYTES>;
/// 4-row interleaved [`BlockIQ4_XS`] super-block matrix (`136` B/superblock, `L180.B`).
pub type Iq4XsTile4x8Matrix = SuperblockTile4x8Matrix<BlockIQ4_XS, BLOCK_IQ4_XS_BYTES>;
/// 4-row interleaved [`BlockIQ4_NL`] block matrix (`18` B/block).
pub type Iq4NlTile4x8Matrix = Block32Tile4x8Matrix<BlockIQ4_NL, BLOCK_IQ4_NL_BYTES>;
/// 4-row interleaved [`BlockQ8_0`] block matrix (`34` B/block).
pub type Q8_0Tile4x8Matrix = Block32Tile4x8Matrix<BlockQ8_0, BLOCK_Q8_0_BYTES>;

pub(crate) fn eval_superblock_qmv<B: Sync, const BLOCK_BYTES: usize>(
    repacked: &SuperblockTile4x8Matrix<B, BLOCK_BYTES>,
    x_q8_k: &[BlockQ8_K],
    out: &mut [f32],
    tile_fn: impl Fn(&[[B; TILE_ROWS]], &[BlockQ8_K]) -> [f32; TILE_ROWS] + Sync,
) -> Result<()> {
    repacked.validate()?;
    if x_q8_k.len() != repacked.superblocks_per_row || out.len() != repacked.out_features {
        return Err(Error::InvalidShape(
            "superblock tile qmv: x_q8_k or out length mismatch".to_owned(),
        ));
    }
    let chunk_rows = parallel_row_chunk_size(repacked.out_features, repacked.in_features);
    let sbs = repacked.superblocks_per_row;
    scoped_chunks_mut(out, chunk_rows, |chunk_idx, out_chunk| {
        let start_tile = (chunk_idx * chunk_rows).div_euclid(TILE_ROWS);
        let tiles_in_chunk = out_chunk.len().div_ceil(TILE_ROWS);
        for local_tile in 0..tiles_in_chunk {
            let tile_idx = start_tile + local_tile;
            let local_row = local_tile * TILE_ROWS;
            let valid_lanes = (out_chunk.len() - local_row).min(TILE_ROWS);
            if let Some(tile_slice) = repacked
                .tiled_blocks
                .get(tile_idx * sbs..(tile_idx + 1) * sbs)
            {
                let acc = tile_fn(tile_slice, x_q8_k);
                if let (Some(dst), Some(src)) = (
                    out_chunk.get_mut(local_row..local_row + valid_lanes),
                    acc.get(..valid_lanes),
                ) {
                    dst.copy_from_slice(src);
                }
            }
        }
    });
    record_repacked_qmv_invocations(1);
    Ok(())
}

macro_rules! define_superblock_tile_fns {
    (
        mat =
        $mat_ty:ty,blk =
        $blk_ty:ty,repack =
        $repack_fn:ident,unpack =
        $unpack_fn:ident,qmv_q8 =
        $qmv_q8_fn:ident,qmv =
        $qmv_fn:ident,table_method =
        $table_method:ident $(,)?
    ) => {
        /// Repack a row-major super-block slice into a 4-row interleaved tile matrix (`L141.C.1`, `L180.B`).
        ///
        /// # Errors
        /// Returns [`Error::InvalidShape`] if `in_features` is not a positive multiple of `256` or `blocks.len()` mismatches.
        pub fn $repack_fn(
            blocks: &[$blk_ty],
            out_features: usize,
            in_features: usize,
        ) -> Result<$mat_ty> {
            let (tiled_blocks, num_row_tiles, superblocks_per_row) = repack_tiles_core(
                stringify!($repack_fn),
                blocks,
                <$blk_ty as GgufWireBlock<QK_K, _>>::ZERO,
                out_features,
                in_features,
                QK_K,
            )?;
            Ok(SuperblockTile4x8Matrix {
                tiled_blocks,
                out_features,
                in_features,
                num_row_tiles,
                superblocks_per_row,
            })
        }

        /// Unpack a 4-row interleaved super-block tile matrix back to row-major blocks.
        #[must_use]
        pub fn $unpack_fn(repacked: &$mat_ty) -> Vec<$blk_ty> {
            unpack_tiles_core(
                &repacked.tiled_blocks,
                <$blk_ty as GgufWireBlock<QK_K, _>>::ZERO,
                repacked.out_features,
                repacked.num_row_tiles,
                repacked.superblocks_per_row,
            )
        }

        /// Evaluate `out = W * x` with pre-quantized [`BlockQ8_K`] activations and `table`.
        ///
        /// # Errors
        /// Returns [`Error::InvalidShape`] if dimensions mismatch.
        pub fn $qmv_q8_fn(
            repacked: &$mat_ty,
            x_q8_k: &[BlockQ8_K],
            out: &mut [f32],
            table: &CpuKernelTable,
        ) -> Result<()> {
            eval_superblock_qmv(repacked, x_q8_k, out, |s, xq| table.$table_method(s, xq))
        }

        /// Evaluate `out = W * x` using [`flm_cpu_kernels::active_table`].
        ///
        /// # Errors
        /// Returns [`Error::InvalidShape`] if dimensions mismatch.
        pub fn $qmv_fn(repacked: &$mat_ty, x: &[f32], out: &mut [f32]) -> Result<()> {
            if x.len() != repacked.in_features {
                return Err(Error::InvalidShape(format!(
                    "{}: x.len() ({}) != in_features ({})",
                    stringify!($qmv_fn),
                    x.len(),
                    repacked.in_features
                )));
            }
            let table = flm_cpu_kernels::active_table();
            with_q8_k_tls_scratch(repacked.superblocks_per_row, |x_q8_k| {
                quantize_row_q8_k(x, x_q8_k);
                $qmv_q8_fn(repacked, x_q8_k, out, table)
            })
        }
    };
}

define_superblock_tile_fns!(
    mat = Q4KTile4x8Matrix,
    blk = BlockQ4_K,
    repack = repack_q4_k_tile_4x8,
    unpack = unpack_q4_k_tile_4x8,
    qmv_q8 = compute_qmv_repacked_q4_k_with_q8_k,
    qmv = compute_qmv_repacked_q4_k,
    table_method = qmv_tile_q4_k_q8_k,
);

define_superblock_tile_fns!(
    mat = Q5KTile4x8Matrix,
    blk = BlockQ5_K,
    repack = repack_q5_k_tile_4x8,
    unpack = unpack_q5_k_tile_4x8,
    qmv_q8 = compute_qmv_repacked_q5_k_with_q8_k,
    qmv = compute_qmv_repacked_q5_k,
    table_method = qmv_tile_q5_k_q8_k,
);

define_superblock_tile_fns!(
    mat = Q3KTile4x8Matrix,
    blk = BlockQ3_K,
    repack = repack_q3_k_tile_4x8,
    unpack = unpack_q3_k_tile_4x8,
    qmv_q8 = compute_qmv_repacked_q3_k_with_q8_k,
    qmv = compute_qmv_repacked_q3_k,
    table_method = qmv_tile_q3_k_q8_k,
);

define_superblock_tile_fns!(
    mat = Q2KTile4x8Matrix,
    blk = BlockQ2_K,
    repack = repack_q2_k_tile_4x8,
    unpack = unpack_q2_k_tile_4x8,
    qmv_q8 = compute_qmv_repacked_q2_k_with_q8_k,
    qmv = compute_qmv_repacked_q2_k,
    table_method = qmv_tile_q2_k_q8_k,
);

define_superblock_tile_fns!(
    mat = Iq4XsTile4x8Matrix,
    blk = BlockIQ4_XS,
    repack = repack_iq4_xs_tile_4x8,
    unpack = unpack_iq4_xs_tile_4x8,
    qmv_q8 = compute_qmv_repacked_iq4_xs_with_q8_k,
    qmv = compute_qmv_repacked_iq4_xs,
    table_method = qmv_tile_iq4_xs_q8_k,
);

/// Repack a row-major [`BlockIQ4_NL`] matrix into a 4-row interleaved [`Iq4NlTile4x8Matrix`] (`L141.C.1`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `in_features` is not a non-zero multiple of `32` or `blocks.len()` mismatches.
pub fn repack_iq4_nl_tile_4x8(
    blocks: &[BlockIQ4_NL],
    out_features: usize,
    in_features: usize,
) -> Result<Iq4NlTile4x8Matrix> {
    let (tiled_blocks, num_row_tiles, col_blocks32) = repack_tiles_core(
        "repack_iq4_nl_tile_4x8",
        blocks,
        BlockIQ4_NL::ZERO,
        out_features,
        in_features,
        Q8_BLOCK_ELEMS,
    )?;
    Ok(Block32Tile4x8Matrix {
        tiled_blocks,
        out_features,
        in_features,
        num_row_tiles,
        col_blocks32,
    })
}

/// Inverse transform of [`repack_iq4_nl_tile_4x8`].
#[must_use]
pub fn unpack_iq4_nl_tile_4x8(repacked: &Iq4NlTile4x8Matrix) -> Vec<BlockIQ4_NL> {
    unpack_tiles_core(
        &repacked.tiled_blocks,
        BlockIQ4_NL::ZERO,
        repacked.out_features,
        repacked.num_row_tiles,
        repacked.col_blocks32,
    )
}

/// Evaluate `out = W * x` on a 4-row interleaved [`Iq4NlTile4x8Matrix`] with pre-quantized [`BlockQ8_1`] activations.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if dimensions mismatch.
pub fn compute_qmv_repacked_iq4_nl_with_q8_1(
    repacked: &Iq4NlTile4x8Matrix,
    x_q8: &[BlockQ8_1],
    out: &mut [f32],
    table: &CpuKernelTable,
) -> Result<()> {
    repacked.validate()?;
    if x_q8.len() != repacked.col_blocks32 || out.len() != repacked.out_features {
        return Err(Error::InvalidShape(
            "compute_qmv_repacked_iq4_nl_with_q8_1: x_q8 or out length mismatch".to_owned(),
        ));
    }
    let chunk_rows = parallel_row_chunk_size(repacked.out_features, repacked.in_features);
    let col_blocks32 = repacked.col_blocks32;
    scoped_chunks_mut(out, chunk_rows, |chunk_idx, out_chunk| {
        let start_tile = (chunk_idx * chunk_rows).div_euclid(TILE_ROWS);
        let tiles_in_chunk = out_chunk.len().div_ceil(TILE_ROWS);
        for local_tile in 0..tiles_in_chunk {
            let tile_idx = start_tile + local_tile;
            let local_row = local_tile * TILE_ROWS;
            let valid_lanes = (out_chunk.len() - local_row).min(TILE_ROWS);
            if let Some(tile_slice) = repacked
                .tiled_blocks
                .get(tile_idx * col_blocks32..(tile_idx + 1) * col_blocks32)
            {
                let acc = table.qmv_tile_iq4_nl_q8_1(tile_slice, x_q8);
                if let (Some(dst), Some(src)) = (
                    out_chunk.get_mut(local_row..local_row + valid_lanes),
                    acc.get(..valid_lanes),
                ) {
                    dst.copy_from_slice(src);
                }
            }
        }
    });
    record_repacked_qmv_invocations(1);
    Ok(())
}

/// Evaluate `out = W * x` on a 4-row interleaved [`Iq4NlTile4x8Matrix`] via [`flm_cpu_kernels::active_table`].
///
/// # Errors
/// Returns [`Error::InvalidShape`] if dimensions mismatch.
pub fn compute_qmv_repacked_iq4_nl(
    repacked: &Iq4NlTile4x8Matrix,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    if x.len() != repacked.in_features {
        return Err(Error::InvalidShape(format!(
            "compute_qmv_repacked_iq4_nl: x.len() ({}) != in_features ({})",
            x.len(),
            repacked.in_features
        )));
    }
    let table = flm_cpu_kernels::active_table();
    with_q8_1_tls_scratch(repacked.col_blocks32, |x_q8| {
        quantize_row_q8_1(x, x_q8);
        compute_qmv_repacked_iq4_nl_with_q8_1(repacked, x_q8, out, table)
    })
}

/// Repack a row-major [`BlockQ8_0`] matrix into a 4-row interleaved [`Q8_0Tile4x8Matrix`] (`L141.C.1`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `in_features` is not a non-zero multiple of `32` or `blocks.len()` mismatches.
pub fn repack_q8_0_tile_4x8(
    blocks: &[BlockQ8_0],
    out_features: usize,
    in_features: usize,
) -> Result<Q8_0Tile4x8Matrix> {
    let (tiled_blocks, num_row_tiles, col_blocks32) = repack_tiles_core(
        "repack_q8_0_tile_4x8",
        blocks,
        BlockQ8_0::ZERO,
        out_features,
        in_features,
        Q8_BLOCK_ELEMS,
    )?;
    Ok(Block32Tile4x8Matrix {
        tiled_blocks,
        out_features,
        in_features,
        num_row_tiles,
        col_blocks32,
    })
}

/// Inverse transform of [`repack_q8_0_tile_4x8`].
#[must_use]
pub fn unpack_q8_0_tile_4x8(repacked: &Q8_0Tile4x8Matrix) -> Vec<BlockQ8_0> {
    unpack_tiles_core(
        &repacked.tiled_blocks,
        BlockQ8_0::ZERO,
        repacked.out_features,
        repacked.num_row_tiles,
        repacked.col_blocks32,
    )
}

/// Evaluate `out = W * x` on a 4-row interleaved [`Q8_0Tile4x8Matrix`] with pre-quantized [`BlockQ8_1`] activations.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if dimensions mismatch.
pub fn compute_qmv_repacked_q8_0_with_q8_1(
    repacked: &Q8_0Tile4x8Matrix,
    x_q8: &[BlockQ8_1],
    out: &mut [f32],
    table: &CpuKernelTable,
) -> Result<()> {
    repacked.validate()?;
    if x_q8.len() != repacked.col_blocks32 || out.len() != repacked.out_features {
        return Err(Error::InvalidShape(
            "compute_qmv_repacked_q8_0_with_q8_1: x_q8 or out length mismatch".to_owned(),
        ));
    }

    let chunk_rows = parallel_row_chunk_size(repacked.out_features, repacked.in_features);
    let col_blocks32 = repacked.col_blocks32;
    scoped_chunks_mut(out, chunk_rows, |chunk_idx, out_chunk| {
        let start_tile = (chunk_idx * chunk_rows).div_euclid(TILE_ROWS);
        let tiles_in_chunk = out_chunk.len().div_ceil(TILE_ROWS);
        let mut local_tile = 0;
        while local_tile + 1 < tiles_in_chunk {
            let first_tile = start_tile + local_tile;
            let second_tile = first_tile + 1;
            let local_row = local_tile * TILE_ROWS;
            if local_row + 2 * TILE_ROWS <= out_chunk.len()
                && let (Some(first_slice), Some(second_slice)) = (
                    repacked
                        .tiled_blocks
                        .get(first_tile * col_blocks32..(first_tile + 1) * col_blocks32),
                    repacked
                        .tiled_blocks
                        .get(second_tile * col_blocks32..(second_tile + 1) * col_blocks32),
                )
            {
                let (first_acc, second_acc) =
                    table.qmv_tile_pair_q8_0_q8_1(first_slice, second_slice, x_q8);
                if let Some(first_dst) = out_chunk.get_mut(local_row..local_row + TILE_ROWS) {
                    first_dst.copy_from_slice(&first_acc);
                }
                if let Some(second_dst) =
                    out_chunk.get_mut(local_row + TILE_ROWS..local_row + 2 * TILE_ROWS)
                {
                    second_dst.copy_from_slice(&second_acc);
                }
                local_tile += 2;
                continue;
            }
            break;
        }
        while local_tile < tiles_in_chunk {
            let tile_idx = start_tile + local_tile;
            let local_row = local_tile * TILE_ROWS;
            let valid_lanes = (out_chunk.len() - local_row).min(TILE_ROWS);
            if let Some(tile_slice) = repacked
                .tiled_blocks
                .get(tile_idx * col_blocks32..(tile_idx + 1) * col_blocks32)
            {
                let acc = table.qmv_tile_q8_0_q8_1(tile_slice, x_q8);
                if let (Some(dst), Some(src)) = (
                    out_chunk.get_mut(local_row..local_row + valid_lanes),
                    acc.get(..valid_lanes),
                ) {
                    dst.copy_from_slice(src);
                }
            }
            local_tile += 1;
        }
    });

    record_repacked_qmv_invocations(1);
    Ok(())
}

/// Evaluate `out = W * x` on a 4-row interleaved [`Q8_0Tile4x8Matrix`] via [`flm_cpu_kernels::active_table`].
///
/// # Errors
/// Returns [`Error::InvalidShape`] if dimensions mismatch.
pub fn compute_qmv_repacked_q8_0(
    repacked: &Q8_0Tile4x8Matrix,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    if x.len() != repacked.in_features {
        return Err(Error::InvalidShape(format!(
            "compute_qmv_repacked_q8_0: x.len() ({}) != in_features ({})",
            x.len(),
            repacked.in_features
        )));
    }
    let table = flm_cpu_kernels::active_table();
    with_q8_1_tls_scratch(repacked.col_blocks32, |x_q8| {
        quantize_row_q8_1(x, x_q8);
        compute_qmv_repacked_q8_0_with_q8_1(repacked, x_q8, out, table)
    })
}
