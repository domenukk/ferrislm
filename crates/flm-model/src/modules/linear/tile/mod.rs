//! CPU-resident interleaved and lossless tile weights of a [`super::QuantLinear`], by source format.

mod bonsai;
mod gguf;
mod gpu;
mod mxfp4;

#[cfg(not(target_arch = "wasm32"))]
use std::sync::Mutex;
use std::{
    cell::RefCell,
    mem::size_of,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use flm_quant::{
    Affine8QuantizedMat, AffineBitsQuantizedMat, BYTES_PER_U32, Fp8E4m3QuantizedMat,
    GgufTile4x8Matrix, MXFP4_GROUP_SIZE, Q4_0x8Matrix, Q4Tile4x8Matrix, QuantizedMatrix,
    QuantizedShape, matmul,
};

pub(crate) use self::gguf::{
    build_gguf_affine8_tiles, build_gguf_hadamard_unrotated_affine8_tiles,
    try_build_gguf_kquant_tiles_from_store,
};
use self::gguf::{permute_affine_bits_heads_2, permute_affine8_heads_2, permute_kquant_heads_2};
pub use self::{
    bonsai::{BonsaiRawBytes, BonsaiTernaryMat, is_bonsai_ternary_type},
    mxfp4::{MappedGgufMxfp4Mat, Mxfp4Tile},
};
#[cfg(not(target_arch = "wasm32"))]
use crate::constants::NIBBLES_PER_U32;

const ERR_TOKEN_EXCEEDS_VOCAB: &str = "embedding token id exceeds vocabulary";
const ERR_OUT_CAPACITY: &str = "embedding output buffer too small";
const ERR_ROW_OUT_OF_RANGE: &str = "projection row index out of range";
const ERR_DIM_MISMATCH: &str = "projection activation/output slice length mismatch";
const ERR_INVALID_POS: &str = "invalid embedding position";
const ERR_POS_SHORTER: &str = "embedding positions shorter than tokens";
const MAX_EXACT_F32_ROW_STACK: usize = 4096;
const AFFINE4_TILE_ROWS: usize = 4;
#[cfg(not(target_arch = "wasm32"))]
const MIN_PARALLEL_ROW_RANGE_ROWS: usize = 64;
#[cfg(not(target_arch = "wasm32"))]
const MIN_PARALLEL_DEQUANT_ELEMS: usize = matmul::MIN_PARALLEL_WORDS * NIBBLES_PER_U32;

thread_local! {
    static ROW_DEQUANT_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

static NEXT_REPACKED_TILE_ID: AtomicU64 = AtomicU64::new(1);

/// Allocates a monotonically increasing unique identifier for a [`RepackedTiles`] instance (`L172.C.1`).
#[must_use]
pub(crate) fn next_repacked_tile_id() -> u64 {
    NEXT_REPACKED_TILE_ID.fetch_add(1, Ordering::Relaxed)
}

/// Unpacked row-major 4-bit affine `(w_q, scales, biases)` buffers.
pub type UnpackedQuantArcs = (Arc<[u32]>, Arc<[half::bf16]>, Arc<[half::bf16]>);

/// Backing storage for the little-endian `u32` word view of native GGUF block weights (`L180.B`).
#[derive(Debug, Clone)]
pub enum KquantWords {
    /// Zero-copy `u32` slice borrowed directly from a 4-byte-aligned [`flm_safetensors::GgufMappedStore`].
    Mapped {
        /// Keep-alive handle to the mapped or slice-backed GGUF archive.
        store: Arc<flm_safetensors::GgufMappedStore>,
        /// Tensor key inside `store`.
        tensor_name: Arc<str>,
        /// Exact tensor byte length (`word_len * 4`).
        byte_len: usize,
    },
    /// Single-copy `Arc<[u32]>` buffer when tail-padded to 4 bytes or constructed without a store.
    Owned {
        /// Packed little-endian `u32` words.
        words: Arc<[u32]>,
    },
}

impl KquantWords {
    /// Returns `true` when borrowing directly from a [`flm_safetensors::GgufMappedStore`] (`0` host copies).
    #[must_use]
    pub const fn is_zero_copy_mapped(&self) -> bool {
        matches!(self, Self::Mapped { .. })
    }
}

impl std::ops::Deref for KquantWords {
    type Target = [u32];

    fn deref(&self) -> &[u32] {
        match self {
            Self::Mapped {
                store,
                tensor_name,
                byte_len,
            } => match store.tensor_bytes(tensor_name) {
                Ok(bytes) if bytes.len() == *byte_len => {
                    match bytemuck::try_cast_slice::<u8, u32>(bytes) {
                        Ok(words) => words,
                        Err(err) => {
                            tracing::warn!(tensor = %tensor_name, error = %err, "KquantWords::Mapped slice alignment mismatch");
                            &[]
                        }
                    }
                }
                Ok(bytes) => {
                    tracing::warn!(tensor = %tensor_name, got = bytes.len(), expected = *byte_len, "KquantWords::Mapped byte_len mismatch");
                    &[]
                }
                Err(err) => {
                    tracing::warn!(tensor = %tensor_name, error = %err, "KquantWords::Mapped tensor lookup failed");
                    &[]
                }
            },
            Self::Owned { words } => words,
        }
    }
}

impl PartialEq for KquantWords {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl Eq for KquantWords {}

/// Native GGUF block matrix preserved in raw block layout for zero-bloat GPU execution (`L180.B`).
///
/// Covers 256-weight super-blocks (`Q6_K`, `Q5_K`, `Q4_K`, `IQ4_XS`, `Q3_K`, `Q2_K`) and
/// 32-weight native blocks (`Q4_0`, `IQ4_NL`, `Q8_0`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KquantRawMat {
    /// Source GGUF block encoding.
    pub ggml_type: flm_safetensors::GgufTensorType,
    /// Canonical [`flm_common::WeightScheme`].
    pub scheme: flm_common::WeightScheme,
    /// Exact unpadded GGUF payload byte length (`out_features * row_bytes`).
    pub raw_byte_len: usize,
    /// Zero-copy mapped or single-`Arc` little-endian `u32` word view bound directly as `w_q` on GPU.
    pub w_q: KquantWords,
    /// Output rows (`N`).
    pub out_features: usize,
    /// Input columns (`K`, positive multiple of `256`).
    pub in_features: usize,
}

impl KquantRawMat {
    /// Zero-copy raw byte view of the unpadded GGUF block payload (`raw_byte_len` bytes).
    #[must_use]
    pub fn raw_bytes(&self) -> &[u8] {
        let bytes = bytemuck::cast_slice::<u32, u8>(&self.w_q);
        bytes.get(..self.raw_byte_len).unwrap_or(bytes)
    }

    /// Returns `true` when `w_q` borrows directly from a [`flm_safetensors::GgufMappedStore`] (`0` host copies).
    #[must_use]
    pub const fn is_zero_copy_mapped(&self) -> bool {
        self.w_q.is_zero_copy_mapped()
    }
}

/// Interleaved or native lossless quantized weights of a projection (`L141.C.1`, `L172.C.1`).
#[derive(Debug, Clone, PartialEq)]
pub enum RepackedTiles {
    /// 4-row affine 4-bit tiles with `bf16` scales and biases (ferrisLM safetensors checkpoints).
    Affine4Bf16(Q4Tile4x8Matrix<half::bf16, half::bf16>),
    /// 8-row GGUF `Q4_0` tiles, bit-identical to the file's weights.
    Q4_0(Q4_0x8Matrix),
    /// 4-row GGUF `Q4_K`, `IQ4_NL`, `Q8_0`, or `Q6_K` tiles, bit-identical to the file's weights.
    Gguf(GgufTile4x8Matrix),
    /// Native 256-weight GGUF K-quant / `IQ4_XS` super-blocks for GPU `qmv_kquant` / `mmq_kquant`.
    Kquant(KquantRawMat),
    /// Lossless 8-bit affine (`WeightScheme::Affine8`) weights, scales, and biases.
    Affine8(Affine8QuantizedMat),
    /// Native MLX `2`/`3`/`5`/`6`-bit affine continuous bitstream weights with exact `BF16` or `F16` scales/biases.
    AffineBits(AffineBitsQuantizedMat),
    /// Lossless `MXFP4` (`WeightScheme::Mxfp4`) E2M1 nibbles and E8M0 block scales (owned or zero-copy GGUF-mapped).
    Mxfp4(Mxfp4Tile),
    /// Lossless `Fp8E4m3` (`WeightScheme::Fp8E4m3`) packed bytes and per-block `f32` scales.
    Fp8E4m3(Fp8E4m3QuantizedMat),
    /// Compact `PrismML` `Ternary-Bonsai` (`Q1_0` / `Q2_0` / `PQ2_0` / `PTQ1_0`) raw bytes with
    /// optional runtime Sylvester Walsh-Hadamard rotation (`Track L207.C`).
    BonsaiTernary(Box<BonsaiTernaryMat>),
}

fn row_span<T>(
    buf: &[T],
    start_row: usize,
    end_row: usize,
    stride: usize,
) -> flm_common::Result<&[T]> {
    buf.get(start_row * stride..end_row * stride)
        .ok_or_else(|| flm_common::Error::InvalidShape(ERR_ROW_OUT_OF_RANGE.to_owned()))
}

/// Shape-only view handed to the affine dispatchers alongside a tile (they read the tile).
const fn shape_view(
    tile: &Q4Tile4x8Matrix<half::bf16, half::bf16>,
) -> QuantizedMatrix<'static, half::bf16, half::bf16> {
    QuantizedMatrix::from_dims(
        &[],
        &[],
        &[],
        tile.out_features,
        tile.in_features,
        tile.group_size,
    )
}

impl RepackedTiles {
    /// Output rows (`N`).
    #[must_use]
    pub const fn out_features(&self) -> usize {
        match self {
            Self::Affine4Bf16(tile) => tile.out_features,
            Self::Q4_0(matrix) => matrix.out_features(),
            Self::Gguf(matrix) => matrix.out_features(),
            Self::Kquant(mat) => mat.out_features,
            Self::Affine8(mat) => mat.out_features,
            Self::AffineBits(mat) => mat.out_features,
            Self::Mxfp4(mat) => mat.out_features(),
            Self::Fp8E4m3(mat) => mat.out_features,
            Self::BonsaiTernary(mat) => mat.out_features,
        }
    }

    /// Input columns (`K`).
    #[must_use]
    pub const fn in_features(&self) -> usize {
        match self {
            Self::Affine4Bf16(tile) => tile.in_features,
            Self::Q4_0(matrix) => matrix.in_features(),
            Self::Gguf(matrix) => matrix.in_features(),
            Self::Kquant(mat) => mat.in_features,
            Self::Affine8(mat) => mat.in_features,
            Self::AffineBits(mat) => mat.in_features,
            Self::Mxfp4(mat) => mat.in_features(),
            Self::Fp8E4m3(mat) => mat.in_features,
            Self::BonsaiTernary(mat) => mat.in_features,
        }
    }

    /// Weights sharing one scale.
    #[must_use]
    pub const fn group_size(&self) -> usize {
        match self {
            Self::Affine4Bf16(tile) => tile.group_size,
            Self::Q4_0(_) => Q4_0x8Matrix::GROUP_SIZE,
            Self::Gguf(matrix) => matrix.group_size(),
            Self::Kquant(mat) => mat.ggml_type.block_traits().0,
            Self::Affine8(mat) => mat.group_size,
            Self::AffineBits(mat) => mat.group_size,
            Self::Mxfp4(_) => MXFP4_GROUP_SIZE,
            Self::Fp8E4m3(mat) => mat.block_size,
            Self::BonsaiTernary(mat) => mat.group_size(),
        }
    }

    /// Returns `true` when borrowing zero-copy directly from a mapped GGUF store (`0 B` heap copy).
    #[must_use]
    pub const fn is_zero_copy_mapped(&self) -> bool {
        match self {
            Self::Kquant(mat) => mat.is_zero_copy_mapped(),
            Self::Mxfp4(mat) => mat.is_zero_copy_mapped(),
            Self::BonsaiTernary(mat) => mat.is_zero_copy_mapped(),
            Self::Affine4Bf16(_)
            | Self::Q4_0(_)
            | Self::Gguf(_)
            | Self::Affine8(_)
            | Self::AffineBits(_)
            | Self::Fp8E4m3(_) => false,
        }
    }

    /// Release OS page-cache frames (`Advice::DontNeed`) for GGUF-mapped tiles.
    pub fn advise_dontneed(&self) {
        match self {
            Self::Kquant(mat) => {
                if let KquantWords::Mapped {
                    store, tensor_name, ..
                } = &mat.w_q
                    && let Err(err) = store.advise_tensor_dontneed(tensor_name)
                {
                    tracing::debug!(
                        tensor = %tensor_name,
                        error = %err,
                        "Kquant mapped DontNeed advice skipped"
                    );
                }
            }
            Self::Mxfp4(mat) => mat.advise_dontneed(),
            Self::BonsaiTernary(mat) => mat.advise_dontneed(),
            Self::Affine4Bf16(_)
            | Self::Q4_0(_)
            | Self::Gguf(_)
            | Self::Affine8(_)
            | Self::AffineBits(_)
            | Self::Fp8E4m3(_) => {}
        }
    }

    /// Heap-allocated `RssAnon` bytes owned directly by this tile (`0` for zero-copy GGUF-mapped tiles).
    #[must_use]
    pub fn host_heap_bytes(&self) -> usize {
        match self {
            Self::Kquant(m) if m.is_zero_copy_mapped() => 0,
            Self::Mxfp4(m) => m.host_heap_bytes(),
            Self::BonsaiTernary(m) => m.host_heap_bytes(),
            _ => self.storage_bytes(),
        }
    }

    /// Logical resident weight bytes in the source encoding.
    #[must_use]
    pub const fn resident_weight_bytes(&self) -> usize {
        match self {
            Self::Affine4Bf16(tile) => tile.resident_weight_bytes(),
            Self::Q4_0(matrix) => matrix.resident_weight_bytes(),
            Self::Gguf(matrix) => matrix.resident_weight_bytes(),
            Self::Kquant(m) => m.raw_byte_len,
            Self::Affine8(m) => (m.w_q.len() + m.scales.len() + m.biases.len()) * size_of::<u32>(),
            Self::AffineBits(m) => {
                m.w_q.len() * size_of::<u32>()
                    + (m.scales_f16.len() + m.biases_f16.len()) * size_of::<u16>()
            }
            Self::Mxfp4(m) => m.resident_weight_bytes(),
            Self::Fp8E4m3(m) => (m.w_q.len() + m.scales.len()) * size_of::<u32>(),
            Self::BonsaiTernary(m) => m.resident_weight_bytes(),
        }
    }

    /// Physical bytes of the tiled buffers (including padding of the last tile).
    #[must_use]
    pub fn storage_bytes(&self) -> usize {
        match self {
            Self::Affine4Bf16(tile) => tile.storage_bytes(),
            Self::Q4_0(matrix) => matrix.storage_bytes(),
            Self::Gguf(matrix) => matrix.storage_bytes(),
            Self::Kquant(m) => m.w_q.len() * size_of::<u32>(),
            Self::Affine8(_)
            | Self::AffineBits(_)
            | Self::Mxfp4(_)
            | Self::Fp8E4m3(_)
            | Self::BonsaiTernary(_) => self.resident_weight_bytes(),
        }
    }

    /// Evaluate `y = W x` using exact `f32` activations without `Q8_1` / `Q8_K` activation quantization (`L173.D.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `x` or `y` do not match the tile shape.
    pub fn qmv_exact_f32(&self, x: &[f32], y: &mut [f32]) -> flm_common::Result<()> {
        self.qmm_exact_f32(x, 1, y)
    }

    /// Evaluate `y = X W^T` for `num_tokens` rows using exact `f32` activations (`L173.D.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `x` or `y` do not match `num_tokens` and the tile shape.
    pub fn qmm_exact_f32(
        &self,
        x: &[f32],
        num_tokens: usize,
        y: &mut [f32],
    ) -> flm_common::Result<()> {
        let in_f = self.in_features();
        let out_f = self.out_features();
        if x.len() < num_tokens.saturating_mul(in_f) || y.len() < num_tokens.saturating_mul(out_f) {
            return Err(flm_common::Error::InvalidShape(ERR_DIM_MISMATCH.to_owned()));
        }
        if num_tokens == 0 {
            return Ok(());
        }
        let mut row_stack = [0.0_f32; MAX_EXACT_F32_ROW_STACK];
        let mut row_heap: Vec<f32>;
        let row_w: &mut [f32] = if let Some(s) = row_stack.get_mut(..in_f) {
            s
        } else {
            row_heap = vec![0.0_f32; in_f];
            &mut row_heap
        };
        for row in 0..out_f {
            self.dequant_row(row, row_w)?;
            for tok in 0..num_tokens {
                let x_row = x
                    .get(tok * in_f..(tok + 1) * in_f)
                    .ok_or_else(|| flm_common::Error::InvalidShape(ERR_DIM_MISMATCH.to_owned()))?;
                let dst = y
                    .get_mut(tok * out_f + row)
                    .ok_or_else(|| flm_common::Error::InvalidShape(ERR_DIM_MISMATCH.to_owned()))?;
                *dst = flm_simd::dot_f32(row_w, x_row);
            }
        }
        if num_tokens == 1 {
            matmul::record_qmv_invocations(1);
        } else {
            matmul::record_qmm_invocations(1);
        }
        Ok(())
    }

    /// `y = W x` for one activation row.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `x` or `y` do not match the tile shape.
    pub fn qmv(&self, x: &[f32], y: &mut [f32]) -> flm_common::Result<()> {
        let exact_f32 = flm_quant::q8_act::is_exact_f32_activations_forced();
        match self {
            Self::Affine4Bf16(_) | Self::Q4_0(_) | Self::Gguf(_) if exact_f32 => {
                self.qmv_exact_f32(x, y)
            }
            Self::Affine4Bf16(tile) => {
                matmul::qmv_with_optional_repacked_4x8(x, &shape_view(tile), Some(tile), y)
            }
            Self::Q4_0(matrix) => matrix.qmv(x, y),
            Self::Gguf(matrix) => matrix.compute_qmv(x, y),
            Self::Kquant(mat) => flm_ops::kernels::qmv_kquant::kquant_matmul_cpu(
                mat.scheme,
                mat.raw_bytes(),
                x,
                y,
                (1, mat.out_features, mat.in_features),
            ),
            Self::Affine8(mat) => flm_quant::qmv_affine8(
                &mat.w_q,
                &mat.scales,
                &mat.biases,
                x,
                QuantizedShape {
                    out_features: mat.out_features,
                    in_features: mat.in_features,
                    group_size: mat.group_size,
                },
                y,
            ),
            Self::AffineBits(mat) => flm_quant::qmv_affine_bits_packed_sb(mat, x, y),
            Self::Mxfp4(mat) => mat.qmv(x, y),
            Self::Fp8E4m3(mat) => flm_quant::qmv_fp8_e4m3(
                &mat.w_q,
                &mat.scales,
                x,
                mat.out_features,
                mat.in_features,
                mat.block_size,
                y,
            ),
            Self::BonsaiTernary(mat) => mat.qmv(x, y),
        }
    }

    /// Evaluate `out = W[start_row..start_row + num_rows, :] * x` in `O(num_rows * K)`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `start_row + num_rows > out_features` or slices mismatch.
    pub fn qmv_row_range(
        &self,
        start_row: usize,
        num_rows: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> flm_common::Result<()> {
        if num_rows == 0 {
            return Ok(());
        }
        let end_row = start_row.saturating_add(num_rows);
        if end_row > self.out_features() || out.len() != num_rows || x.len() != self.in_features() {
            return Err(flm_common::Error::InvalidShape(
                ERR_ROW_OUT_OF_RANGE.to_owned(),
            ));
        }
        if start_row == 0 && num_rows == self.out_features() {
            return self.qmv(x, out);
        }
        let exact_f32 = flm_quant::q8_act::is_exact_f32_activations_forced();
        match self {
            Self::Affine4Bf16(tile) if !exact_f32 => {
                qmv_row_range_affine4_parallel(tile, start_row, num_rows, x, out)
            }
            Self::Kquant(mat) => {
                let row_bytes =
                    flm_ops::kernels::qmv_kquant::kquant_row_bytes(mat.scheme, mat.in_features)?;
                let raw_slice = row_span(mat.raw_bytes(), start_row, end_row, row_bytes)?;
                flm_ops::kernels::qmv_kquant::kquant_matmul_cpu(
                    mat.scheme,
                    raw_slice,
                    x,
                    out,
                    (1, num_rows, mat.in_features),
                )
            }
            Self::Affine8(mat) => {
                let wpr = mat.in_features.div_ceil(BYTES_PER_U32);
                let gpr = mat.in_features.div_ceil(mat.group_size.max(1));
                let shape = QuantizedShape {
                    out_features: num_rows,
                    in_features: mat.in_features,
                    group_size: mat.group_size,
                };
                flm_quant::qmv_affine8(
                    row_span(&mat.w_q, start_row, end_row, wpr)?,
                    row_span(&mat.scales, start_row, end_row, gpr)?,
                    row_span(&mat.biases, start_row, end_row, gpr)?,
                    x,
                    shape,
                    out,
                )
            }
            Self::Mxfp4(mat) => mat.qmv_row_range(start_row, num_rows, x, out),
            Self::BonsaiTernary(mat) => mat.qmv_row_range(start_row, num_rows, x, out),
            Self::Fp8E4m3(mat) => {
                let wpr = mat.in_features.div_ceil(BYTES_PER_U32);
                let gpr = mat.in_features.div_ceil(mat.block_size.max(1));
                flm_quant::qmv_fp8_e4m3(
                    row_span(&mat.w_q, start_row, end_row, wpr)?,
                    row_span(&mat.scales, start_row, end_row, gpr)?,
                    x,
                    num_rows,
                    mat.in_features,
                    mat.block_size,
                    out,
                )
            }
            Self::Q4_0(_) if !exact_f32 => with_quantized_q8_1_activation(x, |x_q| {
                self.qmv_dequant_rows_parallel(start_row, x_q, out)
            }),
            Self::Gguf(mat) if !exact_f32 => match mat {
                GgufTile4x8Matrix::Iq4Nl(_) | GgufTile4x8Matrix::Q8_0(_) => {
                    with_quantized_q8_1_activation(x, |x_q| {
                        self.qmv_dequant_rows_parallel(start_row, x_q, out)
                    })
                }
                GgufTile4x8Matrix::Q4K(_)
                | GgufTile4x8Matrix::Q5K(_)
                | GgufTile4x8Matrix::Q6K(_)
                | GgufTile4x8Matrix::Q3K(_)
                | GgufTile4x8Matrix::Q2K(_)
                | GgufTile4x8Matrix::Iq4Xs(_) => with_quantized_q8_k_activation(x, |x_q| {
                    self.qmv_dequant_rows_parallel(start_row, x_q, out)
                }),
            },
            Self::Affine4Bf16(_) | Self::AffineBits(_) | Self::Q4_0(_) | Self::Gguf(_) => {
                self.qmv_dequant_rows_parallel(start_row, x, out)
            }
        }
    }

    fn qmv_dequant_rows_parallel(
        &self,
        start_row: usize,
        x_eff: &[f32],
        out: &mut [f32],
    ) -> flm_common::Result<()> {
        let in_f = self.in_features();
        let eval_slice = |base_row: usize, dst_chunk: &mut [f32]| -> flm_common::Result<()> {
            ROW_DEQUANT_SCRATCH.with(|cell| {
                let mut scratch = cell.borrow_mut();
                if scratch.len() != in_f {
                    scratch.resize(in_f, 0.0);
                }
                for (offset, dst) in dst_chunk.iter_mut().enumerate() {
                    self.dequant_row(base_row.saturating_add(offset), &mut scratch)?;
                    *dst = flm_simd::dot_f32(&scratch, x_eff);
                }
                Ok(())
            })
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            let num_rows = out.len();
            if num_rows >= MIN_PARALLEL_ROW_RANGE_ROWS
                && num_rows.saturating_mul(in_f) >= MIN_PARALLEL_DEQUANT_ELEMS
                && flm_common::parallelism::active_parallel_scopes() == 0
            {
                let threads = flm_common::parallelism::CpuThreadPool::global_num_threads();
                let chunk_rows = num_rows.div_ceil(threads.max(1)).max(1);
                if threads > 1 && num_rows > chunk_rows {
                    let first_err: Mutex<Option<flm_common::Error>> = Mutex::new(None);
                    flm_common::parallel_scoped::scoped_chunks_mut(
                        out,
                        chunk_rows,
                        |chunk_idx, out_chunk| {
                            let guard = matmul::enter_matmul_worker();
                            let row_base =
                                start_row.saturating_add(chunk_idx.saturating_mul(chunk_rows));
                            if let Err(err) = eval_slice(row_base, out_chunk) {
                                record_first_err(&first_err, err);
                            }
                            drop(guard);
                        },
                    );
                    if let Some(err) = take_first_err(&first_err) {
                        return Err(err);
                    }
                    return Ok(());
                }
            }
        }
        eval_slice(start_row, out)
    }

    /// `y = X W^T` for `num_tokens` activation rows.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `x` or `y` do not match the tile shape.
    pub fn qmm(&self, x: &[f32], num_tokens: usize, y: &mut [f32]) -> flm_common::Result<()> {
        let exact_f32 = flm_quant::q8_act::is_exact_f32_activations_forced();
        match self {
            Self::Affine4Bf16(_) | Self::Q4_0(_) | Self::Gguf(_) if exact_f32 => {
                self.qmm_exact_f32(x, num_tokens, y)
            }
            Self::Affine4Bf16(tile) => matmul::qmm_with_optional_repacked_4x8(
                x,
                &shape_view(tile),
                Some(tile),
                num_tokens,
                y,
            ),
            Self::Q4_0(matrix) => matrix.qmm(x, num_tokens, y),
            Self::Gguf(matrix) => matrix.compute_qmm(x, num_tokens, y),
            Self::Kquant(mat) => flm_ops::kernels::qmv_kquant::kquant_matmul_cpu(
                mat.scheme,
                mat.raw_bytes(),
                x,
                y,
                (num_tokens, mat.out_features, mat.in_features),
            ),
            Self::Affine8(mat) => flm_quant::qmm_affine8(
                &mat.w_q,
                &mat.scales,
                &mat.biases,
                x,
                QuantizedShape::new(mat.out_features, mat.in_features, mat.group_size),
                num_tokens,
                y,
            ),
            Self::Mxfp4(mat) => mat.qmm(x, num_tokens, y),
            Self::BonsaiTernary(mat) => mat.qmm(x, num_tokens, y),
            Self::AffineBits(_) | Self::Fp8E4m3(_) => {
                let in_f = self.in_features();
                let out_f = self.out_features();
                if x.len() < num_tokens.saturating_mul(in_f)
                    || y.len() < num_tokens.saturating_mul(out_f)
                {
                    return Err(flm_common::Error::InvalidShape(ERR_DIM_MISMATCH.to_owned()));
                }
                for tok in 0..num_tokens {
                    let x_row = x.get(tok * in_f..(tok + 1) * in_f).ok_or_else(|| {
                        flm_common::Error::InvalidShape(ERR_DIM_MISMATCH.to_owned())
                    })?;
                    let y_row = y.get_mut(tok * out_f..(tok + 1) * out_f).ok_or_else(|| {
                        flm_common::Error::InvalidShape(ERR_DIM_MISMATCH.to_owned())
                    })?;
                    self.qmv(x_row, y_row)?;
                }
                Ok(())
            }
        }
    }

    /// Dequantizes row `row` into `out` straight from the tile layout.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `row` is out of range or `out.len() != in_features`.
    pub fn dequant_row(&self, row: usize, out: &mut [f32]) -> flm_common::Result<()> {
        match self {
            Self::Affine4Bf16(tile) => flm_quant::dequant_q4_tile_row(tile, row, out),
            Self::Q4_0(matrix) => matrix.dequant_row(row, out),
            Self::Gguf(matrix) => matrix.dequant_row(row, out),
            Self::Kquant(mat) => {
                let rbl =
                    flm_ops::kernels::qmv_kquant::kquant_row_bytes(mat.scheme, mat.in_features)?;
                let rb = row_span(mat.raw_bytes(), row, row + 1, rbl)?;
                flm_quant::dequant_gguf_tensor(mat.ggml_type, rb, out)
            }
            Self::Affine8(mat) => {
                let wpr = mat.in_features.div_ceil(BYTES_PER_U32);
                let gpr = mat.in_features.div_ceil(mat.group_size.max(1));
                flm_quant::dequant_affine8_row(
                    row_span(&mat.w_q, row, row + 1, wpr)?,
                    row_span(&mat.scales, row, row + 1, gpr)?,
                    row_span(&mat.biases, row, row + 1, gpr)?,
                    mat.group_size,
                    out,
                )
            }
            Self::AffineBits(mat) => {
                let wpr = flm_quant::packed_affine_bits_row_words(mat.in_features, mat.bits)
                    .ok_or_else(|| flm_common::Error::InvalidShape(ERR_DIM_MISMATCH.to_owned()))?;
                let gpr = flm_quant::num_groups(mat.in_features, mat.group_size)?;
                flm_quant::dequant_affine_bits_row_bf16_or_f16(
                    row_span(&mat.w_q, row, row + 1, wpr)?,
                    row_span(&mat.scales_f16, row, row + 1, gpr)?,
                    row_span(&mat.biases_f16, row, row + 1, gpr)?,
                    mat.group_size,
                    mat.bits,
                    mat.scales_are_bf16,
                    out,
                )
            }
            Self::Mxfp4(mat) => mat.dequant_row(row, out),
            Self::Fp8E4m3(mat) => {
                let wpr = mat.in_features.div_ceil(BYTES_PER_U32);
                let gpr = mat.in_features.div_ceil(mat.block_size.max(1));
                flm_quant::dequant_fp8_e4m3(
                    row_span(&mat.w_q, row, row + 1, wpr)?,
                    row_span(&mat.scales, row, row + 1, gpr)?,
                    1,
                    mat.in_features,
                    mat.block_size,
                    out,
                )
            }
            Self::BonsaiTernary(mat) => mat.dequant_row(row, out),
        }
    }

    /// Native [`flm_common::WeightScheme`] of this tile.
    #[must_use]
    pub const fn weight_scheme(&self) -> flm_common::WeightScheme {
        match self {
            Self::Affine4Bf16(tile) => flm_common::WeightScheme::Affine4 {
                group: tile.group_size,
            },
            Self::Q4_0(_) => flm_common::WeightScheme::Affine4 {
                group: Q4_0x8Matrix::GROUP_SIZE,
            },
            Self::Gguf(mat) => match mat {
                GgufTile4x8Matrix::Q4K(_) => flm_common::WeightScheme::Q4K,
                GgufTile4x8Matrix::Q5K(_) => flm_common::WeightScheme::Q5K,
                GgufTile4x8Matrix::Q6K(_) => flm_common::WeightScheme::Q6K,
                GgufTile4x8Matrix::Q3K(_) => flm_common::WeightScheme::Q3K,
                GgufTile4x8Matrix::Q2K(_) => flm_common::WeightScheme::Q2K,
                GgufTile4x8Matrix::Iq4Xs(_) => flm_common::WeightScheme::Iq4Xs,
                GgufTile4x8Matrix::Iq4Nl(_) => flm_common::WeightScheme::Iq4Nl,
                GgufTile4x8Matrix::Q8_0(_) => flm_common::WeightScheme::Affine8 {
                    group: mat.group_size(),
                },
            },
            Self::Kquant(mat) => mat.scheme,
            Self::Affine8(mat) => flm_common::WeightScheme::Affine8 {
                group: mat.group_size,
            },
            Self::AffineBits(mat) => flm_common::WeightScheme::Affine4 {
                group: mat.group_size,
            },
            Self::Mxfp4(_) => flm_common::WeightScheme::Mxfp4,
            Self::Fp8E4m3(mat) => flm_common::WeightScheme::Fp8E4m3 {
                block: mat.block_size,
            },
            Self::BonsaiTernary(mat) => flm_common::WeightScheme::Affine4 {
                group: mat.group_size(),
            },
        }
    }

    /// Losslessly unpacks `Affine4Bf16` 4x8 tiles into row-major `(w_q, scales, biases)` buffers.
    ///
    /// Returns `None` for non-`Affine4Bf16` formats (`Affine8`, `AffineBits`, `Q4_0`, `Gguf`, `Mxfp4`, `Fp8E4m3`, `BonsaiTernary`),
    /// never dequantizing to `f32` or re-quantizing to lossy 4-bit `Affine4` (`L172.C.1`).
    #[must_use]
    pub fn unpack_affine4_bf16(&self) -> Option<UnpackedQuantArcs> {
        match self {
            Self::Affine4Bf16(tile) => {
                let unpacked = flm_quant::unpack_q4_tile_4x8(tile);
                Some((
                    unpacked.w_q.into(),
                    unpacked.scales.into(),
                    unpacked.biases.into(),
                ))
            }
            Self::Q4_0(_)
            | Self::Gguf(_)
            | Self::Kquant(_)
            | Self::Affine8(_)
            | Self::AffineBits(_)
            | Self::Mxfp4(_)
            | Self::Fp8E4m3(_)
            | Self::BonsaiTernary(_) => None,
        }
    }

    /// Permutes rows from interleaved `[q_0, gate_0, q_1, gate_1, ...]` per head to
    /// `[q_0, q_1, ..., gate_0, gate_1, ...]` without losing block accuracy.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if lossless GGUF/`Q4_0`/`AffineBits` block re-encoding fails.
    pub fn deinterleave_heads_2(
        &self,
        num_heads: usize,
        head_dim: usize,
    ) -> flm_common::Result<Option<Self>> {
        let q_dim = num_heads.saturating_mul(head_dim);
        if self.out_features() != q_dim.saturating_mul(2) {
            return Ok(Some(self.clone()));
        }
        match self {
            Self::Affine8(mat) => Ok(Some(Self::Affine8(permute_affine8_heads_2(
                mat, num_heads, head_dim,
            )))),
            Self::AffineBits(mat) => permute_affine_bits_heads_2(mat, num_heads, head_dim)
                .map(Self::AffineBits)
                .map(Some),
            Self::Q4_0(m) => Ok(Some(Self::Q4_0(
                m.deinterleave_heads_2(num_heads, head_dim),
            ))),
            Self::Gguf(g) => Ok(Some(Self::Gguf(
                g.deinterleave_heads_2(num_heads, head_dim),
            ))),
            Self::Kquant(k) => permute_kquant_heads_2(k, num_heads, head_dim).map(Some),
            Self::BonsaiTernary(b) => b
                .deinterleave_heads_2(num_heads, head_dim)
                .map(|m| Some(Self::BonsaiTernary(Box::new(m)))),
            Self::Affine4Bf16(_) => Ok(None),
            Self::Mxfp4(_) | Self::Fp8E4m3(_) => Err(flm_common::Error::InvalidShape(
                "deinterleave_heads_2 is unsupported for Mxfp4 and Fp8E4m3 tiles".to_owned(),
            )),
        }
    }

    /// Gathers and dequantizes embedding rows for `tokens` into `out` (`[rows, in_features]`).
    ///
    /// Token `i` lands in row `positions[i]` when `positions` is given, else in row `i`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if a token exceeds the vocabulary, `positions` is shorter than
    /// `tokens`, or `out` is too small.
    pub fn embed_gather(
        &self,
        tokens: &[u32],
        positions: Option<&[u32]>,
        out: &mut [f32],
    ) -> flm_common::Result<()> {
        let hidden = self.in_features();
        let out_f = self.out_features();
        for (idx, &token) in tokens.iter().enumerate() {
            let row = usize::try_from(token).map_err(|e| {
                flm_common::Error::Tensor(format!("{ERR_TOKEN_EXCEEDS_VOCAB}: {token} ({e})"))
            })?;
            if row >= out_f {
                return Err(flm_common::Error::Tensor(format!(
                    "{ERR_TOKEN_EXCEEDS_VOCAB}: {token} >= {out_f}"
                )));
            }
            let dst_row = match positions {
                Some(ps) => {
                    let pos = *ps.get(idx).ok_or_else(|| {
                        flm_common::Error::InvalidShape(ERR_POS_SHORTER.to_owned())
                    })?;
                    usize::try_from(pos).map_err(|e| {
                        flm_common::Error::InvalidShape(format!("{ERR_INVALID_POS}: {e}"))
                    })?
                }
                None => idx,
            };
            let start = dst_row.saturating_mul(hidden);
            let dst = out
                .get_mut(start..start.saturating_add(hidden))
                .ok_or_else(|| flm_common::Error::InvalidShape(ERR_OUT_CAPACITY.to_owned()))?;
            self.dequant_row(row, dst)?;
        }
        Ok(())
    }
}

fn qmv_row_range_affine4_parallel(
    tile: &Q4Tile4x8Matrix<half::bf16, half::bf16>,
    start_row: usize,
    num_rows: usize,
    x: &[f32],
    out: &mut [f32],
) -> flm_common::Result<()> {
    let rem_lane = start_row.rem_euclid(AFFINE4_TILE_ROWS);
    let head = if rem_lane == 0 {
        0
    } else {
        (AFFINE4_TILE_ROWS - rem_lane).min(num_rows)
    };
    if head > 0 {
        let head_out = out
            .get_mut(..head)
            .ok_or_else(|| flm_common::Error::InvalidShape(ERR_ROW_OUT_OF_RANGE.to_owned()))?;
        flm_quant::compute_qmv_repacked_4x8_row_range(tile, start_row, head, x, head_out)?;
    }
    let aligned_start = start_row.saturating_add(head);
    let Some(rem_out) = out.get_mut(head..) else {
        return Ok(());
    };
    let rem_rows = rem_out.len();
    if rem_rows == 0 {
        return Ok(());
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let words = rem_rows.saturating_mul(tile.in_features.div_euclid(NIBBLES_PER_U32));
        if words >= matmul::MIN_PARALLEL_WORDS
            && rem_rows >= MIN_PARALLEL_ROW_RANGE_ROWS
            && flm_common::parallelism::active_parallel_scopes() == 0
        {
            let threads = flm_common::parallelism::CpuThreadPool::global_num_threads();
            let tiles = rem_rows.div_ceil(AFFINE4_TILE_ROWS);
            let tiles_per_chunk = tiles.div_ceil(threads.max(1)).max(1);
            let chunk_rows = tiles_per_chunk.saturating_mul(AFFINE4_TILE_ROWS);
            if threads > 1 && rem_rows > chunk_rows {
                let first_err: Mutex<Option<flm_common::Error>> = Mutex::new(None);
                flm_common::parallel_scoped::scoped_chunks_mut(
                    rem_out,
                    chunk_rows,
                    |chunk_idx, out_chunk| {
                        let guard = matmul::enter_matmul_worker();
                        let row_base =
                            aligned_start.saturating_add(chunk_idx.saturating_mul(chunk_rows));
                        if let Err(err) = flm_quant::compute_qmv_repacked_4x8_row_range(
                            tile,
                            row_base,
                            out_chunk.len(),
                            x,
                            out_chunk,
                        ) {
                            record_first_err(&first_err, err);
                        }
                        drop(guard);
                    },
                );
                if let Some(err) = take_first_err(&first_err) {
                    return Err(err);
                }
                return Ok(());
            }
        }
    }
    flm_quant::compute_qmv_repacked_4x8_row_range(tile, aligned_start, rem_rows, x, rem_out)
}

fn with_quantized_q8_1_activation<R>(x: &[f32], f: impl FnOnce(&[f32]) -> R) -> R {
    let n_blocks = flm_quant::BlockQ8_1::blocks_for_len(x.len());
    let mut stack = [0.0_f32; MAX_EXACT_F32_ROW_STACK];
    let mut heap = Vec::new();
    let dst: &mut [f32] = if let Some(s) = stack.get_mut(..x.len()) {
        s
    } else {
        heap.resize(x.len(), 0.0);
        &mut heap
    };
    flm_quant::with_q8_1_tls_scratch(n_blocks, |blocks| {
        flm_quant::quantize_row_q8_1(x, blocks);
        for (out_chunk, blk) in dst.chunks_mut(flm_simd::Q8_BLOCK_ELEMS).zip(blocks.iter()) {
            for (d, &q) in out_chunk.iter_mut().zip(blk.qs.iter()) {
                *d = f32::from(q) * blk.d;
            }
        }
    });
    f(dst)
}

fn with_quantized_q8_k_activation<R>(x: &[f32], f: impl FnOnce(&[f32]) -> R) -> R {
    let n_blocks = x.len().div_ceil(flm_quant::QK_K);
    let mut stack = [0.0_f32; MAX_EXACT_F32_ROW_STACK];
    let mut heap = Vec::new();
    let dst: &mut [f32] = if let Some(s) = stack.get_mut(..x.len()) {
        s
    } else {
        heap.resize(x.len(), 0.0);
        &mut heap
    };
    flm_quant::with_q8_k_tls_scratch(n_blocks, |blocks| {
        flm_quant::quantize_row_q8_k(x, blocks);
        for (out_chunk, blk) in dst.chunks_mut(flm_quant::QK_K).zip(blocks.iter()) {
            for (d, &q) in out_chunk.iter_mut().zip(blk.qs.iter()) {
                *d = f32::from(q) * blk.d;
            }
        }
    });
    f(dst)
}

#[cfg(not(target_arch = "wasm32"))]
fn record_first_err(slot: &Mutex<Option<flm_common::Error>>, err: flm_common::Error) {
    match slot.lock() {
        Ok(mut guard) => {
            if guard.is_none() {
                *guard = Some(err);
            }
        }
        Err(poisoned) => {
            let mut guard = poisoned.into_inner();
            if guard.is_none() {
                *guard = Some(err);
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn take_first_err(slot: &Mutex<Option<flm_common::Error>>) -> Option<flm_common::Error> {
    match slot.lock() {
        Ok(mut guard) => guard.take(),
        Err(poisoned) => poisoned.into_inner().take(),
    }
}
