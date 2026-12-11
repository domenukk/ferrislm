//! `Q6KTile4x8Matrix` helpers and unified [`GgufTile4x8Matrix`] (`Q4_K`, `Q5_K`, `Q6_K`, `Q3_K`,
//! `Q2_K`, `IQ4_XS`, `IQ4_NL`, `Q8_0`) dispatch (`L141.C.1`, `L180.B`).

use flm_common::{
    Error, Result,
    parallel_scoped::{
        ColumnBlockMut, ColumnSplit, scoped_chunks_mut, scoped_column_block_groups_mut,
        scoped_column_blocks_mut,
    },
};
use flm_cpu_kernels::CpuKernelTable;
use flm_safetensors::GgufTensorType;
use flm_simd::Q8_BLOCK_ELEMS;

use super::{
    Block32Tile4x8Matrix, BlockQ8_0, GgufWireBlock, Iq4NlTile4x8Matrix, Iq4XsTile4x8Matrix,
    Q2KTile4x8Matrix, Q3KTile4x8Matrix, Q4KTile4x8Matrix, Q5KTile4x8Matrix, Q6KTile4x8Matrix,
    Q8_0Tile4x8Matrix, SuperblockTile4x8Matrix, compute_qmv_repacked_iq4_nl,
    compute_qmv_repacked_iq4_xs, compute_qmv_repacked_q2_k, compute_qmv_repacked_q3_k,
    compute_qmv_repacked_q4_k, compute_qmv_repacked_q5_k, compute_qmv_repacked_q8_0,
    eval_superblock_qmv, permute_tiled_heads_2, repack_tiles_core, unpack_tiles_core,
    unpack_tiles_to_wire_bytes,
};
use crate::{
    iq4_nl::{BlockIQ4_NL, BlockIQ4_XS},
    k_quants::{
        BLOCK_Q6_K_BYTES, BlockQ2_K, BlockQ3_K, BlockQ4_K, BlockQ5_K, BlockQ6_K, BlockQ8_K, QK_K,
        quantize_row_q8_k, with_q8_k_tls_scratch,
    },
    q8_act::{BlockQ8_1, quantize_row_q8_1, with_q8_1_tls_scratch},
    repack::{PAIR_ROWS, TILE_ROWS, concat_tile_pair, record_repacked_qmv_invocations},
    shape::{QUANT_TOKENS_PER_CHUNK, TOKEN_BLOCK, TileBlockShape},
};

/// Decode a single 210-byte `Q6_K` super-block without heap allocation (`L180.B`).
#[inline]
#[must_use]
pub fn decode_q6_k_block(chunk: &[u8; BLOCK_Q6_K_BYTES]) -> BlockQ6_K {
    <BlockQ6_K as GgufWireBlock<QK_K, BLOCK_Q6_K_BYTES>>::from_gguf_chunk(chunk)
}

/// Append a single [`BlockQ6_K`] in canonical 210-byte GGUF layout to `out` (`L180.B`).
#[inline]
pub fn encode_q6_k_block_into(blk: &BlockQ6_K, out: &mut Vec<u8>) {
    let mut buf = [0_u8; BLOCK_Q6_K_BYTES];
    <BlockQ6_K as GgufWireBlock<QK_K, BLOCK_Q6_K_BYTES>>::write_gguf_chunk(blk, &mut buf);
    out.extend_from_slice(&buf);
}

/// Repack a row-major [`BlockQ6_K`] matrix into a 4-row interleaved [`Q6KTile4x8Matrix`] (`L141.C.1`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `in_features` is not a non-zero multiple of `256` or `blocks.len()` mismatches.
pub fn repack_q6_k_tile_4x8(
    blocks: &[BlockQ6_K],
    out_features: usize,
    in_features: usize,
) -> Result<Q6KTile4x8Matrix> {
    let (tiled_blocks, num_row_tiles, superblocks_per_row) = repack_tiles_core(
        "repack_q6_k_tile_4x8",
        blocks,
        BlockQ6_K::ZERO,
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

/// Inverse transform of [`repack_q6_k_tile_4x8`].
#[must_use]
pub fn unpack_q6_k_tile_4x8(repacked: &Q6KTile4x8Matrix) -> Vec<BlockQ6_K> {
    unpack_tiles_core(
        &repacked.tiled_blocks,
        BlockQ6_K::ZERO,
        repacked.out_features,
        repacked.num_row_tiles,
        repacked.superblocks_per_row,
    )
}

/// Evaluate `out = W * x` on a 4-row interleaved [`Q6KTile4x8Matrix`] with pre-quantized [`BlockQ8_K`] activations.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if dimensions mismatch.
pub fn compute_qmv_repacked_q6_k_with_q8_k(
    repacked: &Q6KTile4x8Matrix,
    x_q8_k: &[BlockQ8_K],
    out: &mut [f32],
) -> Result<()> {
    let table = flm_cpu_kernels::active_table();
    eval_superblock_qmv(repacked, x_q8_k, out, |s, xq| {
        table.qmv_tile_q6_k_q8_k(s, xq)
    })
}

/// Evaluate `out = W * x` on a 4-row interleaved [`Q6KTile4x8Matrix`] (`L141.C.1`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if dimensions mismatch.
pub fn compute_qmv_repacked_q6_k(
    repacked: &Q6KTile4x8Matrix,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    if x.len() != repacked.in_features {
        return Err(Error::InvalidShape(format!(
            "compute_qmv_repacked_q6_k: x.len() ({}) != in_features ({})",
            x.len(),
            repacked.in_features
        )));
    }
    with_q8_k_tls_scratch(repacked.superblocks_per_row, |x_q8_k| {
        quantize_row_q8_k(x, x_q8_k);
        compute_qmv_repacked_q6_k_with_q8_k(repacked, x_q8_k, out)
    })
}

/// Unified 4-row interleaved GGUF tile matrix covering all 256-weight K-quant / I-quant super-blocks
/// (`Q4_K`, `Q5_K`, `Q6_K`, `Q3_K`, `Q2_K`, `IQ4_XS`) and 32-weight (`IQ4_NL`, `Q8_0`) blocks (`L180.B`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GgufTile4x8Matrix {
    /// 4-row interleaved `Q4_K` super-blocks (`144` B/superblock).
    Q4K(Q4KTile4x8Matrix),
    /// 4-row interleaved `Q5_K` super-blocks (`176` B/superblock).
    Q5K(Q5KTile4x8Matrix),
    /// 4-row interleaved `Q6_K` super-blocks (`210` B/superblock).
    Q6K(Q6KTile4x8Matrix),
    /// 4-row interleaved `Q3_K` super-blocks (`110` B/superblock).
    Q3K(Q3KTile4x8Matrix),
    /// 4-row interleaved `Q2_K` super-blocks (`84` B/superblock).
    Q2K(Q2KTile4x8Matrix),
    /// 4-row interleaved `IQ4_XS` super-blocks (`136` B/superblock).
    Iq4Xs(Iq4XsTile4x8Matrix),
    /// 4-row interleaved `IQ4_NL` blocks (`18` B/block).
    Iq4Nl(Iq4NlTile4x8Matrix),
    /// 4-row interleaved `Q8_0` blocks (`34` B/block).
    Q8_0(Q8_0Tile4x8Matrix),
}

/// Alias naming the unified tiled K-quant / GGUF matrix representation (`L180.B`).
pub type TiledKquant = GgufTile4x8Matrix;

impl GgufTile4x8Matrix {
    /// Source [`GgufTensorType`] of this tiled matrix.
    #[inline]
    #[must_use]
    pub const fn ggml_type(&self) -> GgufTensorType {
        match self {
            Self::Q4K(_) => GgufTensorType::Q4K,
            Self::Q5K(_) => GgufTensorType::Q5K,
            Self::Q6K(_) => GgufTensorType::Q6K,
            Self::Q3K(_) => GgufTensorType::Q3K,
            Self::Q2K(_) => GgufTensorType::Q2K,
            Self::Iq4Xs(_) => GgufTensorType::Iq4Xs,
            Self::Iq4Nl(_) => GgufTensorType::Iq4Nl,
            Self::Q8_0(_) => GgufTensorType::Q8_0,
        }
    }

    /// Output rows (`N`).
    #[inline]
    #[must_use]
    pub const fn out_features(&self) -> usize {
        match self {
            Self::Q4K(m) => m.out_features,
            Self::Q5K(m) => m.out_features,
            Self::Q6K(m) => m.out_features,
            Self::Q3K(m) => m.out_features,
            Self::Q2K(m) => m.out_features,
            Self::Iq4Xs(m) => m.out_features,
            Self::Iq4Nl(m) => m.out_features,
            Self::Q8_0(m) => m.out_features,
        }
    }

    /// Input columns (`K`).
    #[inline]
    #[must_use]
    pub const fn in_features(&self) -> usize {
        match self {
            Self::Q4K(m) => m.in_features,
            Self::Q5K(m) => m.in_features,
            Self::Q6K(m) => m.in_features,
            Self::Q3K(m) => m.in_features,
            Self::Q2K(m) => m.in_features,
            Self::Iq4Xs(m) => m.in_features,
            Self::Iq4Nl(m) => m.in_features,
            Self::Q8_0(m) => m.in_features,
        }
    }

    /// Elements per block or super-block (`256` for K-quants / `IQ4_XS`, `32` for `Q8_0` / `IQ4_NL`).
    #[inline]
    #[must_use]
    pub const fn group_size(&self) -> usize {
        match self {
            Self::Q4K(_)
            | Self::Q5K(_)
            | Self::Q6K(_)
            | Self::Q3K(_)
            | Self::Q2K(_)
            | Self::Iq4Xs(_) => QK_K,
            Self::Iq4Nl(_) | Self::Q8_0(_) => Q8_BLOCK_ELEMS,
        }
    }

    /// Logical resident weight byte count of this repacked matrix.
    #[inline]
    #[must_use]
    pub const fn resident_weight_bytes(&self) -> usize {
        match self {
            Self::Q4K(m) => m.resident_weight_bytes(),
            Self::Q5K(m) => m.resident_weight_bytes(),
            Self::Q6K(m) => m.resident_weight_bytes(),
            Self::Q3K(m) => m.resident_weight_bytes(),
            Self::Q2K(m) => m.resident_weight_bytes(),
            Self::Iq4Xs(m) => m.resident_weight_bytes(),
            Self::Iq4Nl(m) => m.resident_weight_bytes(),
            Self::Q8_0(m) => m.resident_weight_bytes(),
        }
    }

    /// Physical byte count of the tiled buffers (including row padding in the final tile).
    #[inline]
    #[must_use]
    pub const fn storage_bytes(&self) -> usize {
        match self {
            Self::Q4K(m) => size_of_val(m.tiled_blocks.as_slice()),
            Self::Q5K(m) => size_of_val(m.tiled_blocks.as_slice()),
            Self::Q6K(m) => size_of_val(m.tiled_blocks.as_slice()),
            Self::Q3K(m) => size_of_val(m.tiled_blocks.as_slice()),
            Self::Q2K(m) => size_of_val(m.tiled_blocks.as_slice()),
            Self::Iq4Xs(m) => size_of_val(m.tiled_blocks.as_slice()),
            Self::Iq4Nl(m) => size_of_val(m.tiled_blocks.as_slice()),
            Self::Q8_0(m) => size_of_val(m.tiled_blocks.as_slice()),
        }
    }

    /// Dequantizes row `row` into `out` directly from the 4-row tile layout (`0` heap allocations).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `row >= out_features` or `out.len() != in_features`.
    pub fn dequant_row(&self, row: usize, out: &mut [f32]) -> Result<()> {
        let out_features = self.out_features();
        let in_features = self.in_features();
        if row >= out_features || out.len() != in_features {
            return Err(Error::InvalidShape(format!(
                "GgufTile4x8Matrix::dequant_row: row {row} of {out_features}, out {} of {in_features}",
                out.len()
            )));
        }
        let tile_idx = row.div_euclid(TILE_ROWS);
        let lane = row % TILE_ROWS;
        match self {
            Self::Q4K(m) => m.dequant_row_into(tile_idx, lane, out),
            Self::Q5K(m) => m.dequant_row_into(tile_idx, lane, out),
            Self::Q6K(m) => m.dequant_row_into(tile_idx, lane, out),
            Self::Q3K(m) => m.dequant_row_into(tile_idx, lane, out),
            Self::Q2K(m) => m.dequant_row_into(tile_idx, lane, out),
            Self::Iq4Xs(m) => m.dequant_row_into(tile_idx, lane, out),
            Self::Iq4Nl(m) => m.dequant_row_into(tile_idx, lane, out),
            Self::Q8_0(m) => m.dequant_row_into(tile_idx, lane, out),
        }
        Ok(())
    }

    /// Permute interleaved `[q_0, gate_0, ...]` head rows directly inside the 4-row tile layout
    /// without unpacking to `f32` or expanding to `Affine8` (`L180.B`).
    #[must_use]
    pub fn deinterleave_heads_2(&self, num_heads: usize, head_dim: usize) -> Self {
        let q_dim = num_heads.saturating_mul(head_dim);
        if self.out_features() != q_dim.saturating_mul(2) {
            return self.clone();
        }
        let perm_sb =
            |m_out: usize, m_in: usize, m_tiles: usize, m_sbs: usize| (m_out, m_in, m_tiles, m_sbs);
        match self {
            Self::Q4K(m) => {
                let (out_features, in_features, num_row_tiles, superblocks_per_row) = perm_sb(
                    m.out_features,
                    m.in_features,
                    m.num_row_tiles,
                    m.superblocks_per_row,
                );
                Self::Q4K(SuperblockTile4x8Matrix {
                    tiled_blocks: permute_tiled_heads_2(
                        &m.tiled_blocks,
                        BlockQ4_K::ZERO,
                        out_features,
                        superblocks_per_row,
                        num_heads,
                        head_dim,
                    ),
                    out_features,
                    in_features,
                    num_row_tiles,
                    superblocks_per_row,
                })
            }
            Self::Q5K(m) => Self::Q5K(SuperblockTile4x8Matrix {
                tiled_blocks: permute_tiled_heads_2(
                    &m.tiled_blocks,
                    BlockQ5_K::ZERO,
                    m.out_features,
                    m.superblocks_per_row,
                    num_heads,
                    head_dim,
                ),
                ..*m
            }),
            Self::Q6K(m) => Self::Q6K(SuperblockTile4x8Matrix {
                tiled_blocks: permute_tiled_heads_2(
                    &m.tiled_blocks,
                    BlockQ6_K::ZERO,
                    m.out_features,
                    m.superblocks_per_row,
                    num_heads,
                    head_dim,
                ),
                ..*m
            }),
            Self::Q3K(m) => Self::Q3K(SuperblockTile4x8Matrix {
                tiled_blocks: permute_tiled_heads_2(
                    &m.tiled_blocks,
                    BlockQ3_K::ZERO,
                    m.out_features,
                    m.superblocks_per_row,
                    num_heads,
                    head_dim,
                ),
                ..*m
            }),
            Self::Q2K(m) => Self::Q2K(SuperblockTile4x8Matrix {
                tiled_blocks: permute_tiled_heads_2(
                    &m.tiled_blocks,
                    BlockQ2_K::ZERO,
                    m.out_features,
                    m.superblocks_per_row,
                    num_heads,
                    head_dim,
                ),
                ..*m
            }),
            Self::Iq4Xs(m) => Self::Iq4Xs(SuperblockTile4x8Matrix {
                tiled_blocks: permute_tiled_heads_2(
                    &m.tiled_blocks,
                    BlockIQ4_XS::ZERO,
                    m.out_features,
                    m.superblocks_per_row,
                    num_heads,
                    head_dim,
                ),
                ..*m
            }),
            Self::Iq4Nl(m) => Self::Iq4Nl(Block32Tile4x8Matrix {
                tiled_blocks: permute_tiled_heads_2(
                    &m.tiled_blocks,
                    BlockIQ4_NL::ZERO,
                    m.out_features,
                    m.col_blocks32,
                    num_heads,
                    head_dim,
                ),
                ..*m
            }),
            Self::Q8_0(m) => Self::Q8_0(Block32Tile4x8Matrix {
                tiled_blocks: permute_tiled_heads_2(
                    &m.tiled_blocks,
                    BlockQ8_0::ZERO,
                    m.out_features,
                    m.col_blocks32,
                    num_heads,
                    head_dim,
                ),
                ..*m
            }),
        }
    }

    /// Number of 4-row tiles (`out_features.div_ceil(4)`).
    #[inline]
    #[must_use]
    pub const fn num_row_tiles(&self) -> usize {
        match self {
            Self::Q4K(m) => m.num_row_tiles,
            Self::Q5K(m) => m.num_row_tiles,
            Self::Q6K(m) => m.num_row_tiles,
            Self::Q3K(m) => m.num_row_tiles,
            Self::Q2K(m) => m.num_row_tiles,
            Self::Iq4Xs(m) => m.num_row_tiles,
            Self::Iq4Nl(m) => m.num_row_tiles,
            Self::Q8_0(m) => m.num_row_tiles,
        }
    }

    /// Validate internal buffer lengths and alignment invariants.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if dimensions or buffer lengths are inconsistent.
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Q4K(m) => m.validate(),
            Self::Q5K(m) => m.validate(),
            Self::Q6K(m) => m.validate(),
            Self::Q3K(m) => m.validate(),
            Self::Q2K(m) => m.validate(),
            Self::Iq4Xs(m) => m.validate(),
            Self::Iq4Nl(m) => m.validate(),
            Self::Q8_0(m) => m.validate(),
        }
    }

    #[inline]
    const fn needs_q8_1(&self) -> bool {
        matches!(self, Self::Iq4Nl(_) | Self::Q8_0(_))
    }

    #[inline]
    const fn needs_q8_k(&self) -> bool {
        !self.needs_q8_1()
    }

    #[inline]
    fn eval_tile(
        &self,
        tile_idx: usize,
        act_blocks32: &[BlockQ8_1],
        act_superblocks: &[BlockQ8_K],
        table: &CpuKernelTable,
    ) -> [f32; TILE_ROWS] {
        match self {
            Self::Q4K(m) => {
                let sbs = m.superblocks_per_row;
                m.tiled_blocks
                    .get(tile_idx * sbs..(tile_idx + 1) * sbs)
                    .map_or([0.0; TILE_ROWS], |s| {
                        table.qmv_tile_q4_k_q8_k(s, act_superblocks)
                    })
            }
            Self::Q5K(m) => {
                let sbs = m.superblocks_per_row;
                m.tiled_blocks
                    .get(tile_idx * sbs..(tile_idx + 1) * sbs)
                    .map_or([0.0; TILE_ROWS], |s| {
                        table.qmv_tile_q5_k_q8_k(s, act_superblocks)
                    })
            }
            Self::Q6K(m) => {
                let sbs = m.superblocks_per_row;
                m.tiled_blocks
                    .get(tile_idx * sbs..(tile_idx + 1) * sbs)
                    .map_or([0.0; TILE_ROWS], |s| {
                        table.qmv_tile_q6_k_q8_k(s, act_superblocks)
                    })
            }
            Self::Q3K(m) => {
                let sbs = m.superblocks_per_row;
                m.tiled_blocks
                    .get(tile_idx * sbs..(tile_idx + 1) * sbs)
                    .map_or([0.0; TILE_ROWS], |s| {
                        table.qmv_tile_q3_k_q8_k(s, act_superblocks)
                    })
            }
            Self::Q2K(m) => {
                let sbs = m.superblocks_per_row;
                m.tiled_blocks
                    .get(tile_idx * sbs..(tile_idx + 1) * sbs)
                    .map_or([0.0; TILE_ROWS], |s| {
                        table.qmv_tile_q2_k_q8_k(s, act_superblocks)
                    })
            }
            Self::Iq4Xs(m) => {
                let sbs = m.superblocks_per_row;
                m.tiled_blocks
                    .get(tile_idx * sbs..(tile_idx + 1) * sbs)
                    .map_or([0.0; TILE_ROWS], |s| {
                        table.qmv_tile_iq4_xs_q8_k(s, act_superblocks)
                    })
            }
            Self::Iq4Nl(m) => {
                let blks = m.col_blocks32;
                m.tiled_blocks
                    .get(tile_idx * blks..(tile_idx + 1) * blks)
                    .map_or([0.0; TILE_ROWS], |s| {
                        table.qmv_tile_iq4_nl_q8_1(s, act_blocks32)
                    })
            }
            Self::Q8_0(m) => {
                let blks = m.col_blocks32;
                m.tiled_blocks
                    .get(tile_idx * blks..(tile_idx + 1) * blks)
                    .map_or([0.0; TILE_ROWS], |s| {
                        table.qmv_tile_q8_0_q8_1(s, act_blocks32)
                    })
            }
        }
    }

    fn eval_column_block(
        &self,
        first_tile: usize,
        table: &CpuKernelTable,
        acts: GgufQuantizedActSlices<'_>,
        mut out: ColumnBlockMut<'_, f32>,
    ) {
        let first_token = out.row_start();
        let in_features = self.in_features();
        let blks32 = in_features.div_euclid(Q8_BLOCK_ELEMS);
        let sbs = in_features.div_euclid(QK_K);
        let x8_1 = |t: usize| {
            let tok = first_token + t;
            acts.q8_1
                .get(tok * blks32..(tok + 1) * blks32)
                .unwrap_or(&[])
        };
        let x8_k = |t: usize| {
            let tok = first_token + t;
            acts.q8_k.get(tok * sbs..(tok + 1) * sbs).unwrap_or(&[])
        };
        let (tokens, cols) = (out.rows(), out.cols());
        for token_start in (0..tokens).step_by(TOKEN_BLOCK) {
            let token_end = (token_start + TOKEN_BLOCK).min(tokens);
            let mut local_tile = 0usize;
            let mut first_col = 0usize;
            while first_col + PAIR_ROWS <= cols {
                let tile_idx = first_tile + local_tile;
                for token in token_start..token_end {
                    let (acc_a, acc_b) =
                        self.eval_tile_pair(tile_idx, x8_1(token), x8_k(token), table);
                    let acc8 = concat_tile_pair(acc_a, acc_b);
                    if let Some(row) = out.row_mut(token)
                        && let Some(dst) = row.get_mut(first_col..first_col + PAIR_ROWS)
                    {
                        dst.copy_from_slice(&acc8);
                    }
                }
                local_tile += 2;
                first_col += PAIR_ROWS;
            }
            while first_col < cols {
                let count = (cols - first_col).min(TILE_ROWS);
                let tile_idx = first_tile + local_tile;
                for token in token_start..token_end {
                    let acc = self.eval_tile(tile_idx, x8_1(token), x8_k(token), table);
                    if let Some(row) = out.row_mut(token)
                        && let (Some(dst), Some(src)) =
                            (row.get_mut(first_col..first_col + count), acc.get(..count))
                    {
                        dst.copy_from_slice(src);
                    }
                }
                local_tile += 1;
                first_col += TILE_ROWS;
            }
        }
    }

    /// Evaluate `out = W * x` using the active [`flm_cpu_kernels::CpuKernelTable`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if dimensions mismatch.
    pub fn compute_qmv(&self, x: &[f32], out: &mut [f32]) -> Result<()> {
        match self {
            Self::Q4K(m) => compute_qmv_repacked_q4_k(m, x, out),
            Self::Q5K(m) => compute_qmv_repacked_q5_k(m, x, out),
            Self::Q6K(m) => compute_qmv_repacked_q6_k(m, x, out),
            Self::Q3K(m) => compute_qmv_repacked_q3_k(m, x, out),
            Self::Q2K(m) => compute_qmv_repacked_q2_k(m, x, out),
            Self::Iq4Xs(m) => compute_qmv_repacked_iq4_xs(m, x, out),
            Self::Iq4Nl(m) => compute_qmv_repacked_iq4_nl(m, x, out),
            Self::Q8_0(m) => compute_qmv_repacked_q8_0(m, x, out),
        }
    }

    /// Evaluate `Y = X * W^T` for `num_tokens` activation rows (`x`: `[num_tokens, K]`, `out`: `[num_tokens, N]`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if dimensions mismatch.
    pub fn compute_qmm(&self, x: &[f32], num_tokens: usize, out: &mut [f32]) -> Result<()> {
        self.validate()?;
        let in_features = self.in_features();
        let out_features = self.out_features();
        if x.len() < num_tokens.saturating_mul(in_features)
            || out.len() < num_tokens.saturating_mul(out_features)
        {
            return Err(Error::InvalidShape(format!(
                "GgufTile4x8Matrix::compute_qmm: x ({}) or out ({}) too small for {num_tokens} tokens of [{out_features}, {in_features}]",
                x.len(),
                out.len()
            )));
        }
        if num_tokens == 0 || out_features == 0 {
            return Ok(());
        }
        if num_tokens == 1 {
            let x_row = x.get(..in_features).map_or(&[][..], |s| s);
            let out_row = out.get_mut(..out_features).map_or(&mut [][..], |s| s);
            return self.compute_qmv(x_row, out_row);
        }
        Self::qmm_group([self], x, num_tokens, [out])
    }

    /// `Y_i = X W_i^T` for projections sharing one activation (`q`/`k`/`v`).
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
        let in_features = first.in_features();
        if x.len() < num_tokens.saturating_mul(in_features) {
            return Err(Error::InvalidShape(
                "GgufTile4x8Matrix::qmm_group: input x buffer too small".to_owned(),
            ));
        }
        let group_work_bytes = mats
            .iter()
            .map(|m| m.storage_bytes())
            .sum::<usize>()
            .saturating_mul(num_tokens);
        let shapes = mats.map(|mat| {
            TileBlockShape::for_group(mat.num_row_tiles(), num_tokens, group_work_bytes, N, 1)
        });
        let mut opt_splits: [Option<ColumnSplit<'_, f32>>; N] = std::array::from_fn(|_idx| None);
        let mut needs_q8_1 = false;
        let mut needs_q8_k = false;
        for (((mat, y), shape), dst_slot) in mats.iter().zip(ys).zip(&shapes).zip(&mut opt_splits) {
            mat.validate()?;
            needs_q8_1 |= mat.needs_q8_1();
            needs_q8_k |= mat.needs_q8_k();
            let y_len = num_tokens * mat.out_features();
            let Some(data) = y
                .get_mut(..y_len)
                .filter(|slice| slice.len() == y_len && mat.in_features() == in_features)
            else {
                return Err(Error::InvalidShape(format!(
                    "GgufTile4x8Matrix::qmm_group: matrix [{}, {}] needs y {y_len} and K {in_features}",
                    mat.out_features(),
                    mat.in_features()
                )));
            };
            *dst_slot = Some(shape.split(data, mat.out_features(), TILE_ROWS));
        }
        if num_tokens == 0 {
            return Ok(());
        }
        let Some(&first_shape) = shapes.first() else {
            return Ok(());
        };
        let mut splits_iter = opt_splits.into_iter();
        let splits: [ColumnSplit<'_, f32>; N] =
            std::array::from_fn(|_idx| match splits_iter.next().flatten() {
                Some(s) => s,
                None => first_shape.split(&mut [], 0, TILE_ROWS),
            });
        let table = flm_cpu_kernels::active_table();
        with_quantized_gguf_activations(
            x,
            num_tokens,
            in_features,
            needs_q8_1,
            needs_q8_k,
            |acts| {
                scoped_column_block_groups_mut(splits, |split, block, view| {
                    if let (Some(mat), Some(shape)) = (mats.get(split), shapes.get(split)) {
                        let worker_guard = crate::matmul::enter_matmul_worker();
                        mat.eval_column_block(block * shape.tiles, table, acts, view);
                        drop(worker_guard);
                    }
                });
            },
        );
        record_repacked_qmv_invocations(
            match u64::try_from(num_tokens.saturating_mul(N)).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 1,
            },
        );
        Ok(())
    }

    /// Fused gated MLP input: `out = act(X G^T, X U^T)` evaluated tile by tile.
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
        let out_features = gate.out_features();
        let in_features = gate.in_features();
        let out_len = num_tokens * out_features;
        let same_shape = out_features == up.out_features() && in_features == up.in_features();
        if x.len() < num_tokens.saturating_mul(in_features) {
            return Err(Error::InvalidShape(
                "GgufTile4x8Matrix::qmm_glu: input x buffer too small".to_owned(),
            ));
        }
        let Some(out) = out
            .get_mut(..out_len)
            .filter(|slice| slice.len() == out_len && same_shape)
        else {
            return Err(Error::InvalidShape(format!(
                "GgufTile4x8Matrix::qmm_glu: gate [{out_features}, {in_features}] / up [{}, {}] need matching shapes and out {out_len}",
                up.out_features(),
                up.in_features()
            )));
        };
        if num_tokens == 0 || out_features == 0 {
            return Ok(());
        }
        let group_work_bytes = gate
            .storage_bytes()
            .saturating_add(up.storage_bytes())
            .saturating_mul(num_tokens);
        let shape =
            TileBlockShape::for_group(gate.num_row_tiles(), num_tokens, group_work_bytes, 1, 1);
        let table = flm_cpu_kernels::active_table();
        let needs_q8_1 = gate.needs_q8_1() || up.needs_q8_1();
        let needs_q8_k = gate.needs_q8_k() || up.needs_q8_k();
        with_quantized_gguf_activations(
            x,
            num_tokens,
            in_features,
            needs_q8_1,
            needs_q8_k,
            |acts| {
                scoped_column_blocks_mut(
                    shape.split(out, out_features, TILE_ROWS),
                    |block, view| {
                        let worker_guard = crate::matmul::enter_matmul_worker();
                        gate.eval_glu_column_block(
                            up,
                            block * shape.tiles,
                            table,
                            acts,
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

    #[inline]
    fn eval_tile_pair(
        &self,
        tile_idx: usize,
        act_blocks32: &[BlockQ8_1],
        act_superblocks: &[BlockQ8_K],
        table: &CpuKernelTable,
    ) -> ([f32; TILE_ROWS], [f32; TILE_ROWS]) {
        if let Self::Q8_0(m) = self {
            let blks = m.col_blocks32;
            if let (Some(sa), Some(sb)) = (
                m.tiled_blocks.get(tile_idx * blks..(tile_idx + 1) * blks),
                m.tiled_blocks
                    .get((tile_idx + 1) * blks..(tile_idx + 2) * blks),
            ) {
                return table.qmv_tile_pair_q8_0_q8_1(sa, sb, act_blocks32);
            }
        }
        (
            self.eval_tile(tile_idx, act_blocks32, act_superblocks, table),
            self.eval_tile(tile_idx + 1, act_blocks32, act_superblocks, table),
        )
    }

    fn eval_glu_column_block<A>(
        &self,
        up: &Self,
        first_tile: usize,
        table: &CpuKernelTable,
        acts: GgufQuantizedActSlices<'_>,
        activation: &A,
        mut view: ColumnBlockMut<'_, f32>,
    ) where
        A: Fn(&mut [f32], &[f32]) + Sync,
    {
        let first_token = view.row_start();
        let in_features = self.in_features();
        let blks32 = in_features.div_euclid(Q8_BLOCK_ELEMS);
        let sbs = in_features.div_euclid(QK_K);
        let x8_1 = |t: usize| {
            let tok = first_token + t;
            acts.q8_1
                .get(tok * blks32..(tok + 1) * blks32)
                .unwrap_or(&[])
        };
        let x8_k = |t: usize| {
            let tok = first_token + t;
            acts.q8_k.get(tok * sbs..(tok + 1) * sbs).unwrap_or(&[])
        };
        let (tokens, cols) = (view.rows(), view.cols());
        for token_start in (0..tokens).step_by(TOKEN_BLOCK) {
            let token_end = (token_start + TOKEN_BLOCK).min(tokens);
            let mut local_tile = 0usize;
            let mut first_col = 0usize;
            while first_col + PAIR_ROWS <= cols {
                let tile_idx = first_tile + local_tile;
                for token in token_start..token_end {
                    let q1 = x8_1(token);
                    let qk = x8_k(token);
                    let (ga, gb) = self.eval_tile_pair(tile_idx, q1, qk, table);
                    let (ua, ub) = up.eval_tile_pair(tile_idx, q1, qk, table);
                    let mut g8 = concat_tile_pair(ga, gb);
                    let u8 = concat_tile_pair(ua, ub);
                    activation(&mut g8, &u8);
                    if let Some(row) = view.row_mut(token)
                        && let Some(dst) = row.get_mut(first_col..first_col + PAIR_ROWS)
                    {
                        dst.copy_from_slice(&g8);
                    }
                }
                local_tile += 2;
                first_col += PAIR_ROWS;
            }
            while first_col < cols {
                let count = (cols - first_col).min(TILE_ROWS);
                let tile_idx = first_tile + local_tile;
                for token in token_start..token_end {
                    let q1 = x8_1(token);
                    let qk = x8_k(token);
                    let mut g = self.eval_tile(tile_idx, q1, qk, table);
                    let u = up.eval_tile(tile_idx, q1, qk, table);
                    if let (Some(gs), Some(us)) = (g.get_mut(..count), u.get(..count)) {
                        activation(gs, us);
                    }
                    if let Some(row) = view.row_mut(token)
                        && let (Some(dst), Some(src)) =
                            (row.get_mut(first_col..first_col + count), g.get(..count))
                    {
                        dst.copy_from_slice(src);
                    }
                }
                local_tile += 1;
                first_col += TILE_ROWS;
            }
        }
    }
}

#[derive(Clone, Copy)]
struct GgufQuantizedActSlices<'a> {
    q8_1: &'a [BlockQ8_1],
    q8_k: &'a [BlockQ8_K],
}

fn with_quantized_gguf_activations(
    x: &[f32],
    num_tokens: usize,
    in_features: usize,
    needs_q8_1: bool,
    needs_q8_k: bool,
    body: impl FnOnce(GgufQuantizedActSlices<'_>),
) {
    let blks32 = if needs_q8_1 {
        in_features.div_euclid(Q8_BLOCK_ELEMS)
    } else {
        0
    };
    let sbs = if needs_q8_k {
        in_features.div_euclid(QK_K)
    } else {
        0
    };
    with_q8_1_tls_scratch(num_tokens * blks32, |q8_1| {
        if needs_q8_1 {
            if num_tokens <= QUANT_TOKENS_PER_CHUNK {
                for (x_tok, q_tok) in x
                    .chunks_exact(in_features)
                    .zip(q8_1.chunks_exact_mut(blks32))
                    .take(num_tokens)
                {
                    quantize_row_q8_1(x_tok, q_tok);
                }
            } else {
                let chunk_blks = QUANT_TOKENS_PER_CHUNK * blks32;
                scoped_chunks_mut(q8_1, chunk_blks, |chunk, q_chunk| {
                    let first_elem = chunk * QUANT_TOKENS_PER_CHUNK * in_features;
                    let x_chunk = x.get(first_elem..).unwrap_or(&[]);
                    for (x_tok, q_tok) in x_chunk
                        .chunks_exact(in_features)
                        .zip(q_chunk.chunks_exact_mut(blks32))
                    {
                        quantize_row_q8_1(x_tok, q_tok);
                    }
                });
            }
        }
        with_q8_k_tls_scratch(num_tokens * sbs, |q8_k| {
            if needs_q8_k {
                if num_tokens <= QUANT_TOKENS_PER_CHUNK {
                    for (x_tok, q_tok) in x
                        .chunks_exact(in_features)
                        .zip(q8_k.chunks_exact_mut(sbs))
                        .take(num_tokens)
                    {
                        quantize_row_q8_k(x_tok, q_tok);
                    }
                } else {
                    let chunk_sbs = QUANT_TOKENS_PER_CHUNK * sbs;
                    scoped_chunks_mut(q8_k, chunk_sbs, |chunk, q_chunk| {
                        let first_elem = chunk * QUANT_TOKENS_PER_CHUNK * in_features;
                        let x_chunk = x.get(first_elem..).unwrap_or(&[]);
                        for (x_tok, q_tok) in x_chunk
                            .chunks_exact(in_features)
                            .zip(q_chunk.chunks_exact_mut(sbs))
                        {
                            quantize_row_q8_k(x_tok, q_tok);
                        }
                    });
                }
            }
            body(GgufQuantizedActSlices { q8_1, q8_k });
        });
    });
}

/// Repack raw GGUF tensor bytes into a [`GgufTile4x8Matrix`] in a single zero-intermediate-`Vec` pass (`L180.B`).
///
/// Covers `Q4_K`, `Q5_K`, `Q6_K`, `Q3_K`, `Q2_K`, `IQ4_XS`, `IQ4_NL`, and `Q8_0`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `raw_bytes` or dimensions are invalid for `dtype`.
pub fn repack_gguf_bytes_tile_4x8(
    dtype: GgufTensorType,
    raw_bytes: &[u8],
    out_features: usize,
    in_features: usize,
) -> Result<Option<GgufTile4x8Matrix>> {
    match dtype {
        GgufTensorType::Q4K => {
            Q4KTile4x8Matrix::from_wire_bytes("Q4_K", raw_bytes, out_features, in_features)
                .map(|m| Some(GgufTile4x8Matrix::Q4K(m)))
        }
        GgufTensorType::Q5K => {
            Q5KTile4x8Matrix::from_wire_bytes("Q5_K", raw_bytes, out_features, in_features)
                .map(|m| Some(GgufTile4x8Matrix::Q5K(m)))
        }
        GgufTensorType::Q6K => {
            Q6KTile4x8Matrix::from_wire_bytes("Q6_K", raw_bytes, out_features, in_features)
                .map(|m| Some(GgufTile4x8Matrix::Q6K(m)))
        }
        GgufTensorType::Q3K => {
            Q3KTile4x8Matrix::from_wire_bytes("Q3_K", raw_bytes, out_features, in_features)
                .map(|m| Some(GgufTile4x8Matrix::Q3K(m)))
        }
        GgufTensorType::Q2K => {
            Q2KTile4x8Matrix::from_wire_bytes("Q2_K", raw_bytes, out_features, in_features)
                .map(|m| Some(GgufTile4x8Matrix::Q2K(m)))
        }
        GgufTensorType::Iq4Xs => {
            Iq4XsTile4x8Matrix::from_wire_bytes("IQ4_XS", raw_bytes, out_features, in_features)
                .map(|m| Some(GgufTile4x8Matrix::Iq4Xs(m)))
        }
        GgufTensorType::Iq4Nl => {
            Iq4NlTile4x8Matrix::from_wire_bytes("IQ4_NL", raw_bytes, out_features, in_features)
                .map(|m| Some(GgufTile4x8Matrix::Iq4Nl(m)))
        }
        GgufTensorType::Q8_0 => {
            Q8_0Tile4x8Matrix::from_wire_bytes("Q8_0", raw_bytes, out_features, in_features)
                .map(|m| Some(GgufTile4x8Matrix::Q8_0(m)))
        }
        _ => Ok(None),
    }
}

/// Unpack a [`GgufTile4x8Matrix`] directly into canonical row-major GGUF block bytes (`L180.B`).
#[must_use]
pub fn unpack_gguf_bytes_tile_4x8(repacked: &GgufTile4x8Matrix) -> Vec<u8> {
    match repacked {
        GgufTile4x8Matrix::Q4K(m) => {
            unpack_tiles_to_wire_bytes(&m.tiled_blocks, m.out_features, m.superblocks_per_row)
        }
        GgufTile4x8Matrix::Q5K(m) => {
            unpack_tiles_to_wire_bytes(&m.tiled_blocks, m.out_features, m.superblocks_per_row)
        }
        GgufTile4x8Matrix::Q6K(m) => {
            unpack_tiles_to_wire_bytes(&m.tiled_blocks, m.out_features, m.superblocks_per_row)
        }
        GgufTile4x8Matrix::Q3K(m) => {
            unpack_tiles_to_wire_bytes(&m.tiled_blocks, m.out_features, m.superblocks_per_row)
        }
        GgufTile4x8Matrix::Q2K(m) => {
            unpack_tiles_to_wire_bytes(&m.tiled_blocks, m.out_features, m.superblocks_per_row)
        }
        GgufTile4x8Matrix::Iq4Xs(m) => {
            unpack_tiles_to_wire_bytes(&m.tiled_blocks, m.out_features, m.superblocks_per_row)
        }
        GgufTile4x8Matrix::Iq4Nl(m) => {
            unpack_tiles_to_wire_bytes(&m.tiled_blocks, m.out_features, m.col_blocks32)
        }
        GgufTile4x8Matrix::Q8_0(m) => {
            unpack_tiles_to_wire_bytes(&m.tiled_blocks, m.out_features, m.col_blocks32)
        }
    }
}
