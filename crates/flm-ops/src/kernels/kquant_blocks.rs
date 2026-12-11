//! Byte-exact host codecs between raw GGUF K-quant / block-quant payloads and [`flm_quant`] structs (`L180.B`).
//!
//! Covers `BlockQ6_K`, `BlockQ5_K`, `BlockQ4_K`, `BlockQ3_K`, `BlockQ2_K`, `BlockIQ4_XS`, plus
//! zero-heap stack-block dequantization across `Q4_0`, `Q8_0`, and `IQ4_NL` via the shared
//! [`flm_quant::repack_gguf::GgufWireBlock`] codecs.

use flm_common::{Error, Result, WeightScheme};
use flm_quant::{
    BLOCK_IQ4_NL_BYTES, BLOCK_IQ4_XS_BYTES, BLOCK_Q2_K_BYTES, BLOCK_Q3_K_BYTES, BLOCK_Q4_0_BYTES,
    BLOCK_Q4_K_BYTES, BLOCK_Q5_K_BYTES, BLOCK_Q6_K_BYTES, BLOCK_Q8_0_BYTES, BlockIQ4_NL,
    BlockIQ4_XS, BlockQ2_K, BlockQ3_K, BlockQ4_K, BlockQ5_K, BlockQ6_K, BlockQ8_0, Q8_BLOCK_ELEMS,
    QK_K,
    gguf_blocks::BlockQ4_0,
    repack_gguf::{GgufWireBlock, decode_gguf_wire_blocks, encode_gguf_wire_blocks},
};

/// Native super-block payload of one K-quant / I-quant projection, decoded losslessly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KquantBlocks {
    /// `Q6_K` super-blocks (`210` bytes each).
    Q6K(Vec<BlockQ6_K>),
    /// `Q5_K` super-blocks (`176` bytes each).
    Q5K(Vec<BlockQ5_K>),
    /// `Q4_K` super-blocks (`144` bytes each).
    Q4K(Vec<BlockQ4_K>),
    /// `Q3_K` super-blocks (`110` bytes each).
    Q3K(Vec<BlockQ3_K>),
    /// `Q2_K` super-blocks (`84` bytes each).
    Q2K(Vec<BlockQ2_K>),
    /// `IQ4_XS` super-blocks (`136` bytes each).
    Iq4Xs(Vec<BlockIQ4_XS>),
}

/// Decodes `Q6_K` super-blocks (`ql[128] | qh[64] | scales[16] i8 | d f16`).
///
/// # Errors
/// Returns [`Error::Quant`] if `bytes` is not a multiple of [`BLOCK_Q6_K_BYTES`].
pub fn decode_q6_k_blocks(bytes: &[u8]) -> Result<Vec<BlockQ6_K>> {
    decode_gguf_wire_blocks("Q6_K", bytes)
}

/// Encodes `Q6_K` super-blocks into their GGUF byte layout (inverse of [`decode_q6_k_blocks`]).
#[must_use]
pub fn encode_q6_k_blocks(blocks: &[BlockQ6_K]) -> Vec<u8> {
    encode_gguf_wire_blocks(blocks)
}

/// Decodes `Q5_K` super-blocks (`d f16 | dmin f16 | scales[12] | qh[32] | qs[128]`).
///
/// # Errors
/// Returns [`Error::Quant`] if `bytes` is not a multiple of [`BLOCK_Q5_K_BYTES`].
pub fn decode_q5_k_blocks(bytes: &[u8]) -> Result<Vec<BlockQ5_K>> {
    decode_gguf_wire_blocks("Q5_K", bytes)
}

/// Encodes `Q5_K` super-blocks into their GGUF byte layout (inverse of [`decode_q5_k_blocks`]).
#[must_use]
pub fn encode_q5_k_blocks(blocks: &[BlockQ5_K]) -> Vec<u8> {
    encode_gguf_wire_blocks(blocks)
}

/// Decodes `Q4_K` super-blocks (`d f16 | dmin f16 | scales[12] | qs[128]`).
///
/// # Errors
/// Returns [`Error::Quant`] if `bytes` is not a multiple of [`BLOCK_Q4_K_BYTES`].
pub fn decode_q4_k_blocks(bytes: &[u8]) -> Result<Vec<BlockQ4_K>> {
    decode_gguf_wire_blocks("Q4_K", bytes)
}

/// Encodes `Q4_K` super-blocks into their GGUF byte layout (inverse of [`decode_q4_k_blocks`]).
#[must_use]
pub fn encode_q4_k_blocks(blocks: &[BlockQ4_K]) -> Vec<u8> {
    encode_gguf_wire_blocks(blocks)
}

/// Decodes `Q3_K` super-blocks (`hmask[32] | qs[64] | scales[12] | d f16`).
///
/// # Errors
/// Returns [`Error::Quant`] if `bytes` is not a multiple of [`BLOCK_Q3_K_BYTES`].
pub fn decode_q3_k_blocks(bytes: &[u8]) -> Result<Vec<BlockQ3_K>> {
    decode_gguf_wire_blocks("Q3_K", bytes)
}

/// Encodes `Q3_K` super-blocks into their GGUF byte layout (inverse of [`decode_q3_k_blocks`]).
#[must_use]
pub fn encode_q3_k_blocks(blocks: &[BlockQ3_K]) -> Vec<u8> {
    encode_gguf_wire_blocks(blocks)
}

/// Decodes `Q2_K` super-blocks (`scales[16] | qs[64] | d f16 | dmin f16`).
///
/// # Errors
/// Returns [`Error::Quant`] if `bytes` is not a multiple of [`BLOCK_Q2_K_BYTES`].
pub fn decode_q2_k_blocks(bytes: &[u8]) -> Result<Vec<BlockQ2_K>> {
    decode_gguf_wire_blocks("Q2_K", bytes)
}

/// Encodes `Q2_K` super-blocks into their GGUF byte layout (inverse of [`decode_q2_k_blocks`]).
#[must_use]
pub fn encode_q2_k_blocks(blocks: &[BlockQ2_K]) -> Vec<u8> {
    encode_gguf_wire_blocks(blocks)
}

/// Decodes `IQ4_XS` super-blocks (`d f16 | scales_h u16 | scales_l[4] | qs[128]`).
///
/// # Errors
/// Returns [`Error::Quant`] if `bytes` is not a multiple of [`BLOCK_IQ4_XS_BYTES`].
pub fn decode_iq4_xs_blocks(bytes: &[u8]) -> Result<Vec<BlockIQ4_XS>> {
    decode_gguf_wire_blocks("IQ4_XS", bytes)
}

/// Encodes `IQ4_XS` super-blocks into their GGUF byte layout (inverse of [`decode_iq4_xs_blocks`]).
#[must_use]
pub fn encode_iq4_xs_blocks(blocks: &[BlockIQ4_XS]) -> Vec<u8> {
    encode_gguf_wire_blocks(blocks)
}

fn dequant_one_chunk<const ELEMS: usize, const BYTES: usize, B>(
    scheme: WeightScheme,
    raw: &[u8],
    out: &mut [f32],
) -> Result<()>
where
    B: GgufWireBlock<ELEMS, BYTES>,
{
    let chunk = raw.first_chunk::<BYTES>().ok_or_else(|| {
        Error::Quant(format!(
            "{scheme:?} block truncated: got {} bytes, need {BYTES}",
            raw.len()
        ))
    })?;
    let out_len = out.len();
    let dst = out.first_chunk_mut::<ELEMS>().ok_or_else(|| {
        Error::InvalidShape(format!(
            "{scheme:?} block output slice too short: got {out_len}, need {ELEMS}"
        ))
    })?;
    B::from_gguf_chunk(chunk).dequantize_block_into(dst);
    Ok(())
}

fn dequant_exact_superblock<const BYTES: usize, B>(
    scheme: WeightScheme,
    sb_bytes: &[u8],
    out: &mut [f32; QK_K],
) -> Result<()>
where
    B: GgufWireBlock<QK_K, BYTES>,
{
    let chunk: &[u8; BYTES] = sb_bytes.try_into().map_err(|_err| {
        Error::Quant(format!(
            "{scheme:?} super-block length {} does not match expected {BYTES}-byte super-block",
            sb_bytes.len()
        ))
    })?;
    B::from_gguf_chunk(chunk).dequantize_block_into(out);
    Ok(())
}

/// Decodes and dequantizes one raw `scheme` super-block directly into `out` without heap allocation.
///
/// # Errors
/// Returns [`Error::Quant`] if `scheme` is not a 256-weight super-block format or `sb_bytes.len()`
/// does not equal the exact byte width of one `scheme` super-block.
pub fn dequantize_superblock_bytes_into(
    scheme: WeightScheme,
    sb_bytes: &[u8],
    out: &mut [f32; QK_K],
) -> Result<()> {
    match scheme {
        WeightScheme::Q6K => {
            dequant_exact_superblock::<BLOCK_Q6_K_BYTES, BlockQ6_K>(scheme, sb_bytes, out)
        }
        WeightScheme::Q5K => {
            dequant_exact_superblock::<BLOCK_Q5_K_BYTES, BlockQ5_K>(scheme, sb_bytes, out)
        }
        WeightScheme::Q4K => {
            dequant_exact_superblock::<BLOCK_Q4_K_BYTES, BlockQ4_K>(scheme, sb_bytes, out)
        }
        WeightScheme::Q3K => {
            dequant_exact_superblock::<BLOCK_Q3_K_BYTES, BlockQ3_K>(scheme, sb_bytes, out)
        }
        WeightScheme::Q2K => {
            dequant_exact_superblock::<BLOCK_Q2_K_BYTES, BlockQ2_K>(scheme, sb_bytes, out)
        }
        WeightScheme::Iq4Xs => {
            dequant_exact_superblock::<BLOCK_IQ4_XS_BYTES, BlockIQ4_XS>(scheme, sb_bytes, out)
        }
        other => Err(Error::Quant(format!(
            "{other:?} is not a 256-weight K-quant / I-quant super-block scheme"
        ))),
    }
}

/// Dequantize one raw GGUF block of `scheme` directly into `out` (`0` heap allocations, `L180.B`).
///
/// Supports both 256-weight super-blocks (`Q6_K`, `Q5_K`, `Q4_K`, `Q3_K`, `Q2_K`, `IQ4_XS`) and
/// 32-weight native GGUF blocks (`Q4_0`, `IQ4_NL`, `Q8_0`).
///
/// # Errors
/// Returns [`Error::Quant`] or [`Error::InvalidShape`] if `raw` or `out` is too short or `scheme` is unsupported.
#[inline]
pub fn dequantize_raw_gguf_block_into(
    scheme: WeightScheme,
    raw: &[u8],
    out: &mut [f32],
) -> Result<()> {
    match scheme {
        WeightScheme::Q6K => {
            dequant_one_chunk::<QK_K, BLOCK_Q6_K_BYTES, BlockQ6_K>(scheme, raw, out)
        }
        WeightScheme::Q5K => {
            dequant_one_chunk::<QK_K, BLOCK_Q5_K_BYTES, BlockQ5_K>(scheme, raw, out)
        }
        WeightScheme::Q4K => {
            dequant_one_chunk::<QK_K, BLOCK_Q4_K_BYTES, BlockQ4_K>(scheme, raw, out)
        }
        WeightScheme::Q3K => {
            dequant_one_chunk::<QK_K, BLOCK_Q3_K_BYTES, BlockQ3_K>(scheme, raw, out)
        }
        WeightScheme::Q2K => {
            dequant_one_chunk::<QK_K, BLOCK_Q2_K_BYTES, BlockQ2_K>(scheme, raw, out)
        }
        WeightScheme::Iq4Xs => {
            dequant_one_chunk::<QK_K, BLOCK_IQ4_XS_BYTES, BlockIQ4_XS>(scheme, raw, out)
        }
        WeightScheme::Iq4Nl => {
            dequant_one_chunk::<Q8_BLOCK_ELEMS, BLOCK_IQ4_NL_BYTES, BlockIQ4_NL>(scheme, raw, out)
        }
        WeightScheme::Affine4 {
            group: Q8_BLOCK_ELEMS,
        } => dequant_one_chunk::<Q8_BLOCK_ELEMS, BLOCK_Q4_0_BYTES, BlockQ4_0>(scheme, raw, out),
        WeightScheme::Affine8 {
            group: Q8_BLOCK_ELEMS,
        } => dequant_one_chunk::<Q8_BLOCK_ELEMS, BLOCK_Q8_0_BYTES, BlockQ8_0>(scheme, raw, out),
        other => Err(Error::Quant(format!(
            "{other:?} is not a supported native GGUF block scheme"
        ))),
    }
}

impl KquantBlocks {
    /// Decodes a raw GGUF payload of `scheme` super-blocks.
    ///
    /// # Errors
    /// Returns [`Error::Quant`] if `scheme` is not a 256-weight super-block format or the payload
    /// length is not a whole number of blocks.
    pub fn decode(scheme: WeightScheme, bytes: &[u8]) -> Result<Self> {
        match scheme {
            WeightScheme::Q6K => decode_q6_k_blocks(bytes).map(Self::Q6K),
            WeightScheme::Q5K => decode_q5_k_blocks(bytes).map(Self::Q5K),
            WeightScheme::Q4K => decode_q4_k_blocks(bytes).map(Self::Q4K),
            WeightScheme::Q3K => decode_q3_k_blocks(bytes).map(Self::Q3K),
            WeightScheme::Q2K => decode_q2_k_blocks(bytes).map(Self::Q2K),
            WeightScheme::Iq4Xs => decode_iq4_xs_blocks(bytes).map(Self::Iq4Xs),
            other => Err(Error::Quant(format!(
                "{other:?} is not a 256-weight K-quant / I-quant super-block scheme"
            ))),
        }
    }

    /// Re-encodes the blocks into their GGUF byte layout.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        match self {
            Self::Q6K(b) => encode_q6_k_blocks(b),
            Self::Q5K(b) => encode_q5_k_blocks(b),
            Self::Q4K(b) => encode_q4_k_blocks(b),
            Self::Q3K(b) => encode_q3_k_blocks(b),
            Self::Q2K(b) => encode_q2_k_blocks(b),
            Self::Iq4Xs(b) => encode_iq4_xs_blocks(b),
        }
    }

    /// The [`WeightScheme`] these blocks belong to.
    #[must_use]
    pub const fn scheme(&self) -> WeightScheme {
        match self {
            Self::Q6K(_) => WeightScheme::Q6K,
            Self::Q5K(_) => WeightScheme::Q5K,
            Self::Q4K(_) => WeightScheme::Q4K,
            Self::Q3K(_) => WeightScheme::Q3K,
            Self::Q2K(_) => WeightScheme::Q2K,
            Self::Iq4Xs(_) => WeightScheme::Iq4Xs,
        }
    }

    /// Number of super-blocks.
    #[must_use]
    pub const fn len(&self) -> usize {
        match self {
            Self::Q6K(b) => b.len(),
            Self::Q5K(b) => b.len(),
            Self::Q4K(b) => b.len(),
            Self::Q3K(b) => b.len(),
            Self::Q2K(b) => b.len(),
            Self::Iq4Xs(b) => b.len(),
        }
    }

    /// `true` if there are no super-blocks.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Dequantizes super-block `idx` into `out` through the canonical [`flm_quant`] codec.
    ///
    /// # Errors
    /// Returns [`Error::Quant`] if `idx` is out of range.
    pub fn dequantize_block_into(&self, idx: usize, out: &mut [f32; QK_K]) -> Result<()> {
        let missing = || {
            Error::Quant(format!(
                "super-block index {idx} out of range ({})",
                self.len()
            ))
        };
        match self {
            Self::Q6K(b) => b.get(idx).ok_or_else(missing)?.dequantize_into(out),
            Self::Q5K(b) => b.get(idx).ok_or_else(missing)?.dequantize_into(out),
            Self::Q4K(b) => b.get(idx).ok_or_else(missing)?.dequantize_into(out),
            Self::Q3K(b) => b.get(idx).ok_or_else(missing)?.dequantize_into(out),
            Self::Q2K(b) => b.get(idx).ok_or_else(missing)?.dequantize_into(out),
            Self::Iq4Xs(b) => b.get(idx).ok_or_else(missing)?.dequantize_into(out),
        }
        Ok(())
    }

    /// Dequantizes every super-block in order (`len() * 256` values).
    ///
    /// # Errors
    /// Returns [`Error::Quant`] if a block index is unreachable.
    pub fn dequantize_all(&self) -> Result<Vec<f32>> {
        let mut out = vec![0.0_f32; self.len() * QK_K];
        for (idx, dst) in out.as_chunks_mut::<QK_K>().0.iter_mut().enumerate() {
            let mut block = [0.0_f32; QK_K];
            self.dequantize_block_into(idx, &mut block)?;
            dst.copy_from_slice(&block);
        }
        Ok(out)
    }
}
