//! Canonical zero-allocation single-block GGUF wire codecs and `flm_cpu_kernels` trait impls (`L180.B`).
//!
//! Eliminates duplicated byte-level GGUF block decoding/encoding across `repack_gguf`, `q8_act`,
//! `gguf_blocks`, and `flm-ops::kernels::kquant_blocks`.

use flm_common::{Error, Result};
use flm_cpu_kernels::kernels::tile_gguf::{
    IQ4_NL_QS_BYTES, IQ4_XS_QS_BYTES, IQ4_XS_SCALES_L_BYTES, Iq4NlBlock, Iq4XsBlock, Q2_K_QS_BYTES,
    Q2_K_SCALES_BYTES, Q2kBlock, Q3_K_HMASK_BYTES, Q3_K_QS_BYTES, Q3kBlock, Q4_K_QS_BYTES,
    Q4kBlock, Q5_K_QH_BYTES, Q5_K_QS_BYTES, Q5kBlock, Q8_0Block,
};
use flm_simd::Q8_BLOCK_ELEMS;

use super::BLOCK_Q8_0_BYTES;
use crate::{
    gguf_blocks::{BlockQ4_0, BlockQ8_0},
    gguf_q4_0::BLOCK_Q4_0_BYTES,
    iq4_nl::{BLOCK_IQ4_NL_BYTES, BLOCK_IQ4_XS_BYTES, BlockIQ4_NL, BlockIQ4_XS},
    k_quants::{
        BLOCK_Q2_K_BYTES, BLOCK_Q3_K_BYTES, BLOCK_Q4_K_BYTES, BLOCK_Q5_K_BYTES, BLOCK_Q6_K_BYTES,
        BlockQ2_K, BlockQ3_K, BlockQ4_K, BlockQ5_K, BlockQ6_K, K_SCALE_BYTES, K_SUBBLOCKS_16, QK_K,
    },
};

/// Canonical lossless wire codec for a fixed-size GGUF quantization block (`L180.B`).
pub trait GgufWireBlock<const ELEMS: usize, const BYTES: usize>:
    Copy + PartialEq + Eq + Send + Sync + 'static
{
    /// Zero-initialized padding block (`0.0` weight contribution).
    const ZERO: Self;

    /// Decode a single block from its exact little-endian GGUF byte chunk (`0` heap allocations).
    fn from_gguf_chunk(chunk: &[u8; BYTES]) -> Self;

    /// Encode this block into its exact little-endian GGUF byte chunk (`0` heap allocations).
    fn write_gguf_chunk(&self, dst: &mut [u8; BYTES]);

    /// Dequantize all `ELEMS` weights of this block into `out`.
    fn dequantize_block_into(&self, out: &mut [f32; ELEMS]);
}

#[inline]
fn read_le_u16(src: &[u8], off: usize) -> u16 {
    let b0 = match src.get(off) {
        Some(&val) => val,
        None => 0,
    };
    let b1 = match src.get(off + 1) {
        Some(&val) => val,
        None => 0,
    };
    u16::from_le_bytes([b0, b1])
}

#[inline]
fn write_le_u16(dst: &mut [u8], off: usize, val: u16) {
    if let Some(sub) = dst.get_mut(off..off + 2) {
        sub.copy_from_slice(&val.to_le_bytes());
    }
}

#[inline]
fn copy_sub<const N: usize>(src: &[u8], off: usize) -> [u8; N] {
    let mut out = [0u8; N];
    if let Some(sub) = src.get(off..off + N) {
        out.copy_from_slice(sub);
    }
    out
}

#[inline]
fn put_sub(dst: &mut [u8], off: usize, src: &[u8]) {
    if let Some(sub) = dst.get_mut(off..off + src.len()) {
        sub.copy_from_slice(src);
    }
}

impl GgufWireBlock<Q8_BLOCK_ELEMS, BLOCK_Q4_0_BYTES> for BlockQ4_0 {
    const ZERO: Self = Self { d: 0, qs: [0; 16] };

    #[inline]
    fn from_gguf_chunk(chunk: &[u8; BLOCK_Q4_0_BYTES]) -> Self {
        Self {
            d: read_le_u16(chunk, 0),
            qs: copy_sub::<16>(chunk, 2),
        }
    }

    #[inline]
    fn write_gguf_chunk(&self, dst: &mut [u8; BLOCK_Q4_0_BYTES]) {
        write_le_u16(dst, 0, self.d);
        put_sub(dst, 2, &self.qs);
    }

    #[inline]
    fn dequantize_block_into(&self, out: &mut [f32; Q8_BLOCK_ELEMS]) {
        self.dequantize_into(out);
    }
}

impl GgufWireBlock<Q8_BLOCK_ELEMS, BLOCK_Q8_0_BYTES> for BlockQ8_0 {
    const ZERO: Self = Self {
        d: 0,
        qs: [0i8; Q8_BLOCK_ELEMS],
    };

    #[inline]
    fn from_gguf_chunk(chunk: &[u8; BLOCK_Q8_0_BYTES]) -> Self {
        let raw_qs = copy_sub::<Q8_BLOCK_ELEMS>(chunk, 2);
        Self {
            d: read_le_u16(chunk, 0),
            qs: raw_qs.map(u8::cast_signed),
        }
    }

    #[inline]
    fn write_gguf_chunk(&self, dst: &mut [u8; BLOCK_Q8_0_BYTES]) {
        write_le_u16(dst, 0, self.d);
        put_sub(dst, 2, &self.qs.map(i8::cast_unsigned));
    }

    #[inline]
    fn dequantize_block_into(&self, out: &mut [f32; Q8_BLOCK_ELEMS]) {
        self.dequantize_into(out);
    }
}

impl GgufWireBlock<Q8_BLOCK_ELEMS, BLOCK_IQ4_NL_BYTES> for BlockIQ4_NL {
    const ZERO: Self = Self::zeroed();

    #[inline]
    fn from_gguf_chunk(chunk: &[u8; BLOCK_IQ4_NL_BYTES]) -> Self {
        Self {
            d: read_le_u16(chunk, 0),
            qs: copy_sub::<IQ4_NL_QS_BYTES>(chunk, 2),
        }
    }

    #[inline]
    fn write_gguf_chunk(&self, dst: &mut [u8; BLOCK_IQ4_NL_BYTES]) {
        write_le_u16(dst, 0, self.d);
        put_sub(dst, 2, &self.qs);
    }

    #[inline]
    fn dequantize_block_into(&self, out: &mut [f32; Q8_BLOCK_ELEMS]) {
        self.dequantize_into(out);
    }
}

impl GgufWireBlock<QK_K, BLOCK_Q4_K_BYTES> for BlockQ4_K {
    const ZERO: Self = Self::zeroed();

    #[inline]
    fn from_gguf_chunk(chunk: &[u8; BLOCK_Q4_K_BYTES]) -> Self {
        Self {
            d: read_le_u16(chunk, 0),
            dmin: read_le_u16(chunk, 2),
            scales: copy_sub::<K_SCALE_BYTES>(chunk, 4),
            qs: copy_sub::<Q4_K_QS_BYTES>(chunk, 16),
        }
    }

    #[inline]
    fn write_gguf_chunk(&self, dst: &mut [u8; BLOCK_Q4_K_BYTES]) {
        write_le_u16(dst, 0, self.d);
        write_le_u16(dst, 2, self.dmin);
        put_sub(dst, 4, &self.scales);
        put_sub(dst, 16, &self.qs);
    }

    #[inline]
    fn dequantize_block_into(&self, out: &mut [f32; QK_K]) {
        self.dequantize_into(out);
    }
}

impl GgufWireBlock<QK_K, BLOCK_Q5_K_BYTES> for BlockQ5_K {
    const ZERO: Self = Self::zeroed();

    #[inline]
    fn from_gguf_chunk(chunk: &[u8; BLOCK_Q5_K_BYTES]) -> Self {
        Self {
            d: read_le_u16(chunk, 0),
            dmin: read_le_u16(chunk, 2),
            scales: copy_sub::<K_SCALE_BYTES>(chunk, 4),
            qh: copy_sub::<Q5_K_QH_BYTES>(chunk, 16),
            qs: copy_sub::<Q5_K_QS_BYTES>(chunk, 48),
        }
    }

    #[inline]
    fn write_gguf_chunk(&self, dst: &mut [u8; BLOCK_Q5_K_BYTES]) {
        write_le_u16(dst, 0, self.d);
        write_le_u16(dst, 2, self.dmin);
        put_sub(dst, 4, &self.scales);
        put_sub(dst, 16, &self.qh);
        put_sub(dst, 48, &self.qs);
    }

    #[inline]
    fn dequantize_block_into(&self, out: &mut [f32; QK_K]) {
        self.dequantize_into(out);
    }
}

impl GgufWireBlock<QK_K, BLOCK_Q6_K_BYTES> for BlockQ6_K {
    const ZERO: Self = Self::zeroed();

    #[inline]
    fn from_gguf_chunk(chunk: &[u8; BLOCK_Q6_K_BYTES]) -> Self {
        let raw_sc = copy_sub::<K_SUBBLOCKS_16>(chunk, 192);
        Self {
            ql: copy_sub::<128>(chunk, 0),
            qh: copy_sub::<64>(chunk, 128),
            scales: raw_sc.map(u8::cast_signed),
            d: read_le_u16(chunk, 208),
        }
    }

    #[inline]
    fn write_gguf_chunk(&self, dst: &mut [u8; BLOCK_Q6_K_BYTES]) {
        put_sub(dst, 0, &self.ql);
        put_sub(dst, 128, &self.qh);
        put_sub(dst, 192, &self.scales.map(i8::cast_unsigned));
        write_le_u16(dst, 208, self.d);
    }

    #[inline]
    fn dequantize_block_into(&self, out: &mut [f32; QK_K]) {
        self.dequantize_into(out);
    }
}

impl GgufWireBlock<QK_K, BLOCK_Q3_K_BYTES> for BlockQ3_K {
    const ZERO: Self = Self::zeroed();

    #[inline]
    fn from_gguf_chunk(chunk: &[u8; BLOCK_Q3_K_BYTES]) -> Self {
        Self {
            hmask: copy_sub::<Q3_K_HMASK_BYTES>(chunk, 0),
            qs: copy_sub::<Q3_K_QS_BYTES>(chunk, 32),
            scales: copy_sub::<K_SCALE_BYTES>(chunk, 96),
            d: read_le_u16(chunk, 108),
        }
    }

    #[inline]
    fn write_gguf_chunk(&self, dst: &mut [u8; BLOCK_Q3_K_BYTES]) {
        put_sub(dst, 0, &self.hmask);
        put_sub(dst, 32, &self.qs);
        put_sub(dst, 96, &self.scales);
        write_le_u16(dst, 108, self.d);
    }

    #[inline]
    fn dequantize_block_into(&self, out: &mut [f32; QK_K]) {
        self.dequantize_into(out);
    }
}

impl GgufWireBlock<QK_K, BLOCK_Q2_K_BYTES> for BlockQ2_K {
    const ZERO: Self = Self::zeroed();

    #[inline]
    fn from_gguf_chunk(chunk: &[u8; BLOCK_Q2_K_BYTES]) -> Self {
        Self {
            scales: copy_sub::<Q2_K_SCALES_BYTES>(chunk, 0),
            qs: copy_sub::<Q2_K_QS_BYTES>(chunk, 16),
            d: read_le_u16(chunk, 80),
            dmin: read_le_u16(chunk, 82),
        }
    }

    #[inline]
    fn write_gguf_chunk(&self, dst: &mut [u8; BLOCK_Q2_K_BYTES]) {
        put_sub(dst, 0, &self.scales);
        put_sub(dst, 16, &self.qs);
        write_le_u16(dst, 80, self.d);
        write_le_u16(dst, 82, self.dmin);
    }

    #[inline]
    fn dequantize_block_into(&self, out: &mut [f32; QK_K]) {
        self.dequantize_into(out);
    }
}

impl GgufWireBlock<QK_K, BLOCK_IQ4_XS_BYTES> for BlockIQ4_XS {
    const ZERO: Self = Self::zeroed();

    #[inline]
    fn from_gguf_chunk(chunk: &[u8; BLOCK_IQ4_XS_BYTES]) -> Self {
        Self {
            d: read_le_u16(chunk, 0),
            scales_h: read_le_u16(chunk, 2),
            scales_l: copy_sub::<IQ4_XS_SCALES_L_BYTES>(chunk, 4),
            qs: copy_sub::<IQ4_XS_QS_BYTES>(chunk, 8),
        }
    }

    #[inline]
    fn write_gguf_chunk(&self, dst: &mut [u8; BLOCK_IQ4_XS_BYTES]) {
        write_le_u16(dst, 0, self.d);
        write_le_u16(dst, 2, self.scales_h);
        put_sub(dst, 4, &self.scales_l);
        put_sub(dst, 8, &self.qs);
    }

    #[inline]
    fn dequantize_block_into(&self, out: &mut [f32; QK_K]) {
        self.dequantize_into(out);
    }
}

/// Decode a contiguous slice of raw GGUF bytes into `Vec<B>`.
///
/// # Errors
/// Returns [`Error::Quant`] if `bytes.len()` is not an exact multiple of `BYTES`.
pub fn decode_gguf_wire_blocks<const ELEMS: usize, const BYTES: usize, B>(
    label: &str,
    bytes: &[u8],
) -> Result<Vec<B>>
where
    B: GgufWireBlock<ELEMS, BYTES>,
{
    let (chunks, rem) = bytes.as_chunks::<BYTES>();
    if !rem.is_empty() {
        return Err(Error::Quant(format!(
            "{label} byte payload length ({}) is not divisible by {BYTES}",
            bytes.len()
        )));
    }
    Ok(chunks.iter().map(B::from_gguf_chunk).collect())
}

/// Encode a slice of GGUF blocks into their contiguous wire byte representation.
#[must_use]
pub fn encode_gguf_wire_blocks<const ELEMS: usize, const BYTES: usize, B>(blocks: &[B]) -> Vec<u8>
where
    B: GgufWireBlock<ELEMS, BYTES>,
{
    let mut out = vec![0u8; blocks.len() * BYTES];
    let (dst_chunks, _) = out.as_chunks_mut::<BYTES>();
    for (src, dst) in blocks.iter().zip(dst_chunks) {
        src.write_gguf_chunk(dst);
    }
    out
}

impl Q4kBlock for BlockQ4_K {
    #[inline]
    fn d_bits(&self) -> u16 {
        self.d
    }
    #[inline]
    fn dmin_bits(&self) -> u16 {
        self.dmin
    }
    #[inline]
    fn scales(&self) -> &[u8; K_SCALE_BYTES] {
        &self.scales
    }
    #[inline]
    fn qs(&self) -> &[u8; Q4_K_QS_BYTES] {
        &self.qs
    }
}

impl Q5kBlock for BlockQ5_K {
    #[inline]
    fn d_bits(&self) -> u16 {
        self.d
    }
    #[inline]
    fn dmin_bits(&self) -> u16 {
        self.dmin
    }
    #[inline]
    fn scales(&self) -> &[u8; K_SCALE_BYTES] {
        &self.scales
    }
    #[inline]
    fn qh(&self) -> &[u8; Q5_K_QH_BYTES] {
        &self.qh
    }
    #[inline]
    fn qs(&self) -> &[u8; Q5_K_QS_BYTES] {
        &self.qs
    }
}

impl Q3kBlock for BlockQ3_K {
    #[inline]
    fn d_bits(&self) -> u16 {
        self.d
    }
    #[inline]
    fn hmask(&self) -> &[u8; Q3_K_HMASK_BYTES] {
        &self.hmask
    }
    #[inline]
    fn qs(&self) -> &[u8; Q3_K_QS_BYTES] {
        &self.qs
    }
    #[inline]
    fn scales(&self) -> &[u8; K_SCALE_BYTES] {
        &self.scales
    }
}

impl Q2kBlock for BlockQ2_K {
    #[inline]
    fn d_bits(&self) -> u16 {
        self.d
    }
    #[inline]
    fn dmin_bits(&self) -> u16 {
        self.dmin
    }
    #[inline]
    fn scales(&self) -> &[u8; Q2_K_SCALES_BYTES] {
        &self.scales
    }
    #[inline]
    fn qs(&self) -> &[u8; Q2_K_QS_BYTES] {
        &self.qs
    }
}

impl Iq4XsBlock for BlockIQ4_XS {
    #[inline]
    fn d_bits(&self) -> u16 {
        self.d
    }
    #[inline]
    fn scales_h(&self) -> u16 {
        self.scales_h
    }
    #[inline]
    fn scales_l(&self) -> &[u8; IQ4_XS_SCALES_L_BYTES] {
        &self.scales_l
    }
    #[inline]
    fn qs(&self) -> &[u8; IQ4_XS_QS_BYTES] {
        &self.qs
    }
}

impl Iq4NlBlock for BlockIQ4_NL {
    #[inline]
    fn d_bits(&self) -> u16 {
        self.d
    }
    #[inline]
    fn qs(&self) -> &[u8; IQ4_NL_QS_BYTES] {
        &self.qs
    }
}

impl Q8_0Block for BlockQ8_0 {
    #[inline]
    fn d_bits(&self) -> u16 {
        self.d
    }
    #[inline]
    fn qs(&self) -> &[i8; Q8_BLOCK_ELEMS] {
        &self.qs
    }
}
