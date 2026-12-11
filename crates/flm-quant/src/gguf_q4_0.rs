//! Lossless GGUF `Q4_0` weights in the interleaved 8-row [`flm_cpu_kernels::BlockQ4_0x8`] layout for CPU GEMV/GEMM.
//!
//! A `Q4_0` block stores 32 weights as `w = d · (code − 8)` with one `f16` scale. Repacking only
//! moves bytes: each [`flm_cpu_kernels::BlockQ4_0x8`] gathers the same column block of 8 consecutive rows (eight
//! scales, then the nibble bytes interleaved at 4-byte granularity), so storage stays at the
//! file's 18 bytes per 32 weights and every weight dequantizes bit-identically. Products run on
//! the [`flm_cpu_kernels::Q4_0x8Kernel`] micro-kernels with [`crate::q8_act::BlockQ8_1`] activations: GEMV evaluates one token
//! per call, GEMM up to [`flm_cpu_kernels::kernels::tile_q4_0::MAX_GEMM_TOKENS`] tokens per pass over a weight tile.

use std::sync::Arc;

use flm_common::{
    Error, Result,
    parallel_scoped::{
        ColumnBlockMut, ColumnSplit, scoped_chunks_mut, scoped_column_block_groups_mut,
        scoped_column_blocks_mut,
    },
};
use flm_cpu_kernels::{
    BlockQ4_0x8, Q4_0x8Kernel,
    kernels::tile_q4_0::{MAX_GEMM_TOKENS, Q4_0_ROW_BLOCK_BYTES, Q4_0X8_ROWS, RowLanes},
};
use flm_simd::{Int8DotIsa, Q8_BLOCK_ELEMS};
use half::f16;

use crate::{
    q8_act::{BlockQ8_1, quantize_row_q8_1, with_q8_1_tls_scratch},
    shape::{QUANT_TOKENS_PER_CHUNK, TOKEN_BLOCK, TileBlockShape},
};

/// Bytes per GGUF `Q4_0` block: a little-endian `f16` scale followed by 16 nibble bytes.
pub const BLOCK_Q4_0_BYTES: usize = SCALE_BYTES + Q4_0_ROW_BLOCK_BYTES;
/// Byte length of the leading `f16` scale of a `Q4_0` block.
const SCALE_BYTES: usize = 2;

/// GGUF `Q4_0` matrix (`[out_features, in_features]`) stored as 8-row [`BlockQ4_0x8`] tiles.
#[derive(Clone, Debug, PartialEq)]
pub struct Q4_0x8Matrix {
    /// `[row_tiles, col_blocks]` tiles; rows past `out_features` are zero padding.
    blocks: Arc<[BlockQ4_0x8]>,
    out_features: usize,
    in_features: usize,
    col_blocks: usize,
}

impl Q4_0x8Matrix {
    /// Weights sharing one scale (one `Q4_0` block).
    pub const GROUP_SIZE: usize = Q8_BLOCK_ELEMS;

    /// Repacks a row-major GGUF `Q4_0` tensor without changing any weight.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `in_features` is not a non-zero multiple of 32 or `raw`
    /// is not exactly `out_features · in_features / 32` blocks.
    pub fn from_gguf_bytes(raw: &[u8], out_features: usize, in_features: usize) -> Result<Self> {
        if in_features == 0 || !in_features.is_multiple_of(Q8_BLOCK_ELEMS) {
            return Err(Error::InvalidShape(format!(
                "Q4_0x8Matrix: in_features ({in_features}) must be a non-zero multiple of {Q8_BLOCK_ELEMS}"
            )));
        }
        let col_blocks = in_features.div_euclid(Q8_BLOCK_ELEMS);
        let (src, tail) = raw.as_chunks::<BLOCK_Q4_0_BYTES>();
        if src.len() != out_features.saturating_mul(col_blocks) || !tail.is_empty() {
            return Err(Error::InvalidShape(format!(
                "Q4_0x8Matrix: {} bytes is not {out_features} x {col_blocks} Q4_0 blocks",
                raw.len()
            )));
        }
        let row_tiles = out_features.div_ceil(Q4_0X8_ROWS);
        let mut blocks = vec![BlockQ4_0x8::ZERO; row_tiles.saturating_mul(col_blocks)];
        for (row, src_row) in src.chunks_exact(col_blocks).enumerate() {
            let (tile, lane) = (row.div_euclid(Q4_0X8_ROWS), row.rem_euclid(Q4_0X8_ROWS));
            let dst_tile = blocks
                .get_mut(tile * col_blocks..(tile + 1) * col_blocks)
                .ok_or_else(|| {
                    Error::InvalidShape(format!("Q4_0x8Matrix: row {row} has no tile"))
                })?;
            for (dst, block) in dst_tile.iter_mut().zip(src_row) {
                let (scale, qs) = block.split_at(SCALE_BYTES);
                let to_err = |e: std::array::TryFromSliceError| {
                    Error::Tensor(format!("Q4_0x8Matrix: row {row}: {e}"))
                };
                let d = f16::from_le_bytes(scale.try_into().map_err(to_err)?);
                dst.set_row(lane, d, qs.try_into().map_err(to_err)?);
            }
        }
        Ok(Self {
            blocks: blocks.into(),
            out_features,
            in_features,
            col_blocks,
        })
    }

    /// Output rows (`N`).
    #[must_use]
    pub const fn out_features(&self) -> usize {
        self.out_features
    }

    /// Input columns (`K`).
    #[must_use]
    pub const fn in_features(&self) -> usize {
        self.in_features
    }

    /// Logical weight bytes in the GGUF encoding (18 bytes per 32 weights).
    #[must_use]
    pub const fn resident_weight_bytes(&self) -> usize {
        self.out_features * self.col_blocks * BLOCK_Q4_0_BYTES
    }

    /// Resident bytes, including the zero rows that pad the last tile.
    #[must_use]
    pub fn storage_bytes(&self) -> usize {
        self.blocks.len() * size_of::<BlockQ4_0x8>()
    }

    /// Permute interleaved `[q_0, gate_0, q_1, gate_1, ...]` head rows directly in `Q4_0x8` tile
    /// layout with zero `Vec<f32>` dequantization and zero `Affine8` expansion (`L180.B`).
    #[must_use]
    pub fn deinterleave_heads_2(&self, num_heads: usize, head_dim: usize) -> Self {
        let q_dim = num_heads.saturating_mul(head_dim);
        if self.out_features != q_dim.saturating_mul(2) {
            return self.clone();
        }
        let mut dst_blocks = vec![BlockQ4_0x8::ZERO; self.blocks.len()];
        let copy_row = |dst_blocks: &mut [BlockQ4_0x8], src_row: usize, dst_row: usize| {
            let (s_tile, s_lane) = (src_row.div_euclid(Q4_0X8_ROWS), src_row % Q4_0X8_ROWS);
            let (d_tile, d_lane) = (dst_row.div_euclid(Q4_0X8_ROWS), dst_row % Q4_0X8_ROWS);
            let src_slice = self.tile(s_tile);
            let Some(dst_slice) =
                dst_blocks.get_mut(d_tile * self.col_blocks..(d_tile + 1) * self.col_blocks)
            else {
                return;
            };
            for (src_blk, dst_blk) in src_slice.iter().zip(dst_slice) {
                let d = match src_blk.d.get(s_lane).copied() {
                    Some(val) => val,
                    None => f16::ZERO,
                };
                let mut row_qs = [0u8; Q4_0_ROW_BLOCK_BYTES];
                for (j, slot) in row_qs.iter_mut().enumerate() {
                    let lo = match src_blk.code(s_lane, j).as_ref() {
                        Some(&val) => val,
                        None => 0,
                    };
                    let hi = match src_blk.code(s_lane, j + Q4_0_ROW_BLOCK_BYTES).as_ref() {
                        Some(&val) => val,
                        None => 0,
                    };
                    *slot = (lo & 0x0F) | ((hi & 0x0F) << 4);
                }
                dst_blk.set_row(d_lane, d, &row_qs);
            }
        };
        for h in 0..num_heads {
            let q_src = h * 2 * head_dim;
            let q_dst = h * head_dim;
            for r in 0..head_dim {
                copy_row(&mut dst_blocks, q_src + r, q_dst + r);
                copy_row(&mut dst_blocks, q_src + head_dim + r, q_dim + q_dst + r);
            }
        }
        Self {
            blocks: dst_blocks.into(),
            out_features: self.out_features,
            in_features: self.in_features,
            col_blocks: self.col_blocks,
        }
    }

    /// Dequantizes row `row` (`d · (code − 8)` per weight) into `out`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `row` is out of range or `out.len() != in_features`.
    pub fn dequant_row(&self, row: usize, out: &mut [f32]) -> Result<()> {
        if row >= self.out_features || out.len() != self.in_features {
            return Err(Error::InvalidShape(format!(
                "Q4_0x8Matrix::dequant_row: row {row} of {}, out {} of {}",
                self.out_features,
                out.len(),
                self.in_features
            )));
        }
        let lane = row.rem_euclid(Q4_0X8_ROWS);
        for (block, dst) in self
            .tile(row.div_euclid(Q4_0X8_ROWS))
            .iter()
            .zip(out.as_chunks_mut::<Q8_BLOCK_ELEMS>().0.iter_mut())
        {
            for (col, w) in dst.iter_mut().enumerate() {
                *w = block.weight(lane, col).unwrap_or(0.0);
            }
        }
        Ok(())
    }

    /// `y = W x` for one activation row.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `x` or `y` do not match the matrix shape.
    pub fn qmv(&self, x: &[f32], y: &mut [f32]) -> Result<()> {
        self.qmm(x, 1, y)
    }

    /// `Y = X Wᵀ` for `num_tokens` activation rows (`x`: `[num_tokens, K]`, `y`: `[num_tokens, N]`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `x` or `y` are shorter than the shapes require.
    pub fn qmm(&self, x: &[f32], num_tokens: usize, y: &mut [f32]) -> Result<()> {
        Self::qmm_group([self], x, num_tokens, [y])
    }

    /// `Yᵢ = X Wᵢᵀ` for matrices that share one activation (`q`/`k`/`v`): the activations are
    /// quantized once and every output block of every matrix is claimed from one pool dispatch.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if the matrices disagree on `in_features` or `x`/`ys` are
    /// shorter than the shapes require.
    pub fn qmm_group<const N: usize>(
        mats: [&Self; N],
        x: &[f32],
        num_tokens: usize,
        ys: [&mut [f32]; N],
    ) -> Result<()> {
        let Some(in_features) = mats.first().map(|m| m.in_features) else {
            return Ok(());
        };
        let group_work_bytes = mats
            .iter()
            .map(|m| m.storage_bytes())
            .sum::<usize>()
            .saturating_mul(num_tokens);
        let shapes = mats.map(|mat| mat.block_shape_for_group(num_tokens, group_work_bytes, N));
        let mut opt_splits: [Option<ColumnSplit<'_, f32>>; N] = std::array::from_fn(|_idx| None);
        for (((mat, y), shape), dst_slot) in mats.iter().zip(ys).zip(&shapes).zip(&mut opt_splits) {
            let y_len = num_tokens * mat.out_features;
            let y = y
                .get_mut(..y_len)
                .filter(|_slice| mat.in_features == in_features);
            let Some(data) = y else {
                return Err(Error::InvalidShape(format!(
                    "Q4_0x8Matrix::qmm_group: matrix [{}, {}] needs y {y_len} and K {in_features}",
                    mat.out_features, mat.in_features
                )));
            };
            *dst_slot = Some(shape.split(data, mat.out_features, Q4_0X8_ROWS));
        }
        let Some(&first_shape) = shapes.first() else {
            return Ok(());
        };
        let mut splits_iter = opt_splits.into_iter();
        let splits: [ColumnSplit<'_, f32>; N] =
            std::array::from_fn(|_idx| match splits_iter.next().flatten() {
                Some(s) => s,
                None => first_shape.split(&mut [], 0, Q4_0X8_ROWS),
            });
        with_quantized_activations(x, num_tokens, in_features, |kernel, x_q8| {
            scoped_column_block_groups_mut(splits, |split, block, view| {
                if let (Some(mat), Some(shape)) = (mats.get(split), shapes.get(split)) {
                    let first_tile = block * shape.tiles;
                    mat.eval_block(&Plain { mat, first_tile }, kernel, x_q8, view);
                }
            });
        })
    }

    /// Fused gated MLP input: `out = act(X Gᵀ, X Uᵀ)` evaluated tile by tile, so the gate and up
    /// projections share one activation quantization, one pool dispatch and no intermediate
    /// buffers. `activation(gate, up)` overwrites `gate` in place (e.g. `SwiGLU`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `gate` and `up` differ in shape or `x`/`out` are shorter
    /// than the shapes require.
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
        let out_len = num_tokens * gate.out_features;
        let same_shape = gate.out_features == up.out_features && gate.in_features == up.in_features;
        let Some(out) = out.get_mut(..out_len).filter(|_slice| same_shape) else {
            return Err(Error::InvalidShape(format!(
                "Q4_0x8Matrix::qmm_glu: gate [{}, {}] / up [{}, {}] need matching shapes and out {out_len}",
                gate.out_features, gate.in_features, up.out_features, up.in_features
            )));
        };
        let group_work_bytes = gate
            .storage_bytes()
            .saturating_add(up.storage_bytes())
            .saturating_mul(num_tokens);
        let shape = gate.block_shape_for_group(num_tokens, group_work_bytes, 1);
        with_quantized_activations(x, num_tokens, gate.in_features, |kernel, x_q8| {
            scoped_column_blocks_mut(
                shape.split(out, gate.out_features, Q4_0X8_ROWS),
                |block, view| {
                    let product = Glu {
                        gate,
                        up,
                        first_tile: block * shape.tiles,
                        activation,
                    };
                    gate.eval_block(&product, kernel, x_q8, view);
                },
            );
        })
    }

    fn tile(&self, tile: usize) -> &[BlockQ4_0x8] {
        self.blocks
            .get(tile * self.col_blocks..(tile + 1) * self.col_blocks)
            .unwrap_or(&[])
    }

    const fn row_tiles(&self) -> usize {
        self.out_features.div_ceil(Q4_0X8_ROWS)
    }

    /// Shape of the dynamically claimed work items of a `num_tokens`-token product.
    fn block_shape_for_group(
        &self,
        num_tokens: usize,
        group_work_bytes: usize,
        group_mats: usize,
    ) -> TileBlockShape {
        TileBlockShape::for_group(
            self.row_tiles(),
            num_tokens,
            group_work_bytes,
            group_mats,
            MAX_GEMM_TOKENS,
        )
    }

    /// Evaluates the output columns of `out` for each of its tokens, [`TOKEN_BLOCK`] tokens at a
    /// time so the activations stay in L2 while the block's weight tiles are reused across them.
    /// Pairs of full 8-row tiles are evaluated together via [`TileProduct::eval_pair`].
    fn eval_block<P: TileProduct>(
        &self,
        product: &P,
        kernel: Q4_0x8Kernel,
        x_q8: &[BlockQ8_1],
        mut out: ColumnBlockMut<'_, f32>,
    ) {
        let first_token = out.row_start();
        let xs = |t: usize| {
            let token = first_token + t;
            x_q8.get(token * self.col_blocks..(token + 1) * self.col_blocks)
                .unwrap_or(&[])
        };
        let (tokens, cols) = (out.rows(), out.cols());
        let full_tiles = cols.div_euclid(Q4_0X8_ROWS);
        let total_tiles = cols.div_ceil(Q4_0X8_ROWS);
        if tokens == 1 {
            let x0 = [xs(0)];
            let mut local_tile = 0;
            while local_tile + 2 <= full_tiles {
                let first_col = local_tile * Q4_0X8_ROWS;
                TileLanes::store_pair(
                    &mut out,
                    first_col,
                    0,
                    &product.eval_pair(kernel, local_tile, x0),
                );
                local_tile += 2;
            }
            while local_tile < total_tiles {
                let first_col = local_tile * Q4_0X8_ROWS;
                let lanes = TileLanes {
                    first_col,
                    count: (cols - first_col).min(Q4_0X8_ROWS),
                };
                lanes.store(
                    &mut out,
                    0,
                    &product.eval(kernel, local_tile, lanes.count, x0),
                );
                local_tile += 1;
            }
            return;
        }
        for token_start in (0..tokens).step_by(TOKEN_BLOCK) {
            let token_end = (token_start + TOKEN_BLOCK).min(tokens);
            for (local_tile, first_col) in (0..cols).step_by(Q4_0X8_ROWS).enumerate() {
                let lanes = TileLanes {
                    first_col,
                    count: (cols - first_col).min(Q4_0X8_ROWS),
                };
                let mut token = token_start;
                while token < token_end {
                    let group = (token_end - token).min(MAX_GEMM_TOKENS);
                    match group {
                        1 => lanes.store(
                            &mut out,
                            token,
                            &product.eval(kernel, local_tile, lanes.count, [xs(token)]),
                        ),
                        2 => lanes.store(
                            &mut out,
                            token,
                            &product.eval(
                                kernel,
                                local_tile,
                                lanes.count,
                                std::array::from_fn::<_, 2, _>(|i| xs(token + i)),
                            ),
                        ),
                        3 => lanes.store(
                            &mut out,
                            token,
                            &product.eval(
                                kernel,
                                local_tile,
                                lanes.count,
                                std::array::from_fn::<_, 3, _>(|i| xs(token + i)),
                            ),
                        ),
                        _ => lanes.store(
                            &mut out,
                            token,
                            &product.eval(
                                kernel,
                                local_tile,
                                lanes.count,
                                std::array::from_fn::<_, MAX_GEMM_TOKENS, _>(|i| xs(token + i)),
                            ),
                        ),
                    }
                    token += group;
                }
            }
        }
    }
}

/// Quantizes `x` (`[num_tokens, in_features]`) to [`BlockQ8_1`] in parallel into thread-local
/// scratch and hands it to `body` with the active kernel tier.
fn with_quantized_activations(
    x: &[f32],
    num_tokens: usize,
    in_features: usize,
    body: impl FnOnce(Q4_0x8Kernel, &[BlockQ8_1]),
) -> Result<()> {
    let x_len = num_tokens * in_features;
    let Some(x) = x.get(..x_len) else {
        return Err(Error::InvalidShape(format!(
            "Q4_0x8Matrix: {num_tokens} tokens need x {x_len}, got {}",
            x.len()
        )));
    };
    if num_tokens == 0 {
        return Ok(());
    }
    let kernel = match Int8DotIsa::detect() {
        Int8DotIsa::PortableScalar => Q4_0x8Kernel::Scalar,
        Int8DotIsa::PortableWideSimd => Q4_0x8Kernel::active(),
    };
    let col_blocks = in_features.div_ceil(Q8_BLOCK_ELEMS);
    with_q8_1_tls_scratch(num_tokens * col_blocks, |x_q8| {
        let tokens_per_chunk_blocks = QUANT_TOKENS_PER_CHUNK * col_blocks;
        scoped_chunks_mut(x_q8, tokens_per_chunk_blocks, |chunk, q8_chunk| {
            let first_elem = chunk * QUANT_TOKENS_PER_CHUNK * in_features;
            let x_chunk = x.get(first_elem..).unwrap_or(&[]);
            for (x_tok, q8_tok) in x_chunk
                .chunks_exact(in_features)
                .zip(q8_chunk.chunks_exact_mut(col_blocks))
            {
                quantize_row_q8_1(x_tok, q8_tok);
            }
        });
        body(kernel, x_q8);
    });
    Ok(())
}

/// Products of one or two weight tiles of a column block with up to [`MAX_GEMM_TOKENS`] tokens.
trait TileProduct: Sync {
    /// Results of the block's `local_tile` (whose first `count` lanes are real columns).
    fn eval<const NT: usize>(
        &self,
        kernel: Q4_0x8Kernel,
        local_tile: usize,
        count: usize,
        x: [&[BlockQ8_1]; NT],
    ) -> [RowLanes; NT];

    /// Results of two consecutive full 8-row tiles (`local_tile` and `local_tile + 1`).
    fn eval_pair<const NT: usize>(
        &self,
        kernel: Q4_0x8Kernel,
        local_tile: usize,
        x: [&[BlockQ8_1]; NT],
    ) -> ([RowLanes; NT], [RowLanes; NT]) {
        (
            self.eval(kernel, local_tile, Q4_0X8_ROWS, x),
            self.eval(kernel, local_tile + 1, Q4_0X8_ROWS, x),
        )
    }
}

/// Plain `X Wᵀ` tile products of the block starting at `first_tile`.
struct Plain<'a> {
    mat: &'a Q4_0x8Matrix,
    first_tile: usize,
}

impl TileProduct for Plain<'_> {
    fn eval<const NT: usize>(
        &self,
        kernel: Q4_0x8Kernel,
        local_tile: usize,
        _count: usize,
        x: [&[BlockQ8_1]; NT],
    ) -> [RowLanes; NT] {
        kernel.gemm(self.mat.tile(self.first_tile + local_tile), x)
    }

    fn eval_pair<const NT: usize>(
        &self,
        kernel: Q4_0x8Kernel,
        local_tile: usize,
        x: [&[BlockQ8_1]; NT],
    ) -> ([RowLanes; NT], [RowLanes; NT]) {
        let tile = self.first_tile + local_tile;
        kernel.gemm_pair(self.mat.tile(tile), self.mat.tile(tile + 1), x)
    }
}

/// Gated tile products `act(X Gᵀ, X Uᵀ)` of the block starting at `first_tile`.
struct Glu<'a, A> {
    gate: &'a Q4_0x8Matrix,
    up: &'a Q4_0x8Matrix,
    first_tile: usize,
    activation: &'a A,
}

impl<A: Fn(&mut [f32], &[f32]) + Sync> TileProduct for Glu<'_, A> {
    fn eval<const NT: usize>(
        &self,
        kernel: Q4_0x8Kernel,
        local_tile: usize,
        count: usize,
        x: [&[BlockQ8_1]; NT],
    ) -> [RowLanes; NT] {
        let tile = self.first_tile + local_tile;
        let (mut gate, up) = if NT == 1 {
            kernel.gemm_pair(self.gate.tile(tile), self.up.tile(tile), x)
        } else {
            (
                kernel.gemm(self.gate.tile(tile), x),
                kernel.gemm(self.up.tile(tile), x),
            )
        };
        for (g, u) in gate.iter_mut().zip(&up) {
            if let (Some(g), Some(u)) = (g.get_mut(..count), u.get(..count)) {
                (self.activation)(g, u);
            }
        }
        gate
    }
}

/// Output columns of one weight tile inside a column block.
#[derive(Clone, Copy, Debug)]
struct TileLanes {
    first_col: usize,
    count: usize,
}

impl TileLanes {
    /// Writes the tile results of tokens `first_token..first_token + NT` into `out`.
    fn store<const NT: usize>(
        self,
        out: &mut ColumnBlockMut<'_, f32>,
        first_token: usize,
        accs: &[RowLanes; NT],
    ) {
        for (offset, acc) in accs.iter().enumerate() {
            if let Some(row) = out.row_mut(first_token + offset)
                && let (Some(dst), Some(src)) = (
                    row.get_mut(self.first_col..self.first_col + self.count),
                    acc.get(..self.count),
                )
            {
                dst.copy_from_slice(src);
            }
        }
    }

    /// Writes the results of two consecutive full 8-row tiles starting at `first_col`.
    fn store_pair<const NT: usize>(
        out: &mut ColumnBlockMut<'_, f32>,
        first_col: usize,
        first_token: usize,
        (accs_a, accs_b): &([RowLanes; NT], [RowLanes; NT]),
    ) {
        for (offset, (acc_a, acc_b)) in accs_a.iter().zip(accs_b).enumerate() {
            if let Some(row) = out.row_mut(first_token + offset)
                && let Some(dst) = row.get_mut(first_col..first_col + 2 * Q4_0X8_ROWS)
            {
                let (dst_a, dst_b) = dst.split_at_mut(Q4_0X8_ROWS);
                dst_a.copy_from_slice(acc_a);
                dst_b.copy_from_slice(acc_b);
            }
        }
    }
}
