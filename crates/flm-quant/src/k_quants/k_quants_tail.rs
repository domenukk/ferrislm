//! `BlockQ8_K` activation super-block, row quantize/dequantize helpers, and K-quant integer dot-product / GEMV kernels (`L110.F.1`, `L137.B.2`).

use flm_common::{Error, Result};
use flm_safetensors::gguf::ImportanceRow;
use flm_simd::{Int8DotIsa, Q8_BLOCK_ELEMS};

use super::{
    BlockQ2_K, BlockQ3_K, BlockQ4_K, BlockQ5_K, BlockQ6_K, K_SUBBLOCKS, K_SUBBLOCKS_16,
    MAX_Q8_K_F32, QK_K, extract_imatrix_chunk, get_scale_min_k4, unpack_scales_q3_k,
};
use crate::calibration::quantizers::{i32_to_f32, round_clamp_i8};

/// Number of 16-element sub-segments per 256-weight [`BlockQ8_K`] (`16`).
pub const Q8_K_BSUMS_LEN: usize = 16;

/// 256-element `i8` quantized activation super-block (`BlockQ8_K`) paired with K-quant super-blocks.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockQ8_K {
    /// Super-block `f32` scale (`d = amax / 127.0`).
    pub d: f32,
    /// 256 signed `i8` quantized activation values.
    pub qs: [i8; QK_K],
    /// Pre-computed 16-bit signed sums of each 16-element sub-segment (`16` segments × `16` elements).
    pub bsums: [i16; Q8_K_BSUMS_LEN],
}

impl Default for BlockQ8_K {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl BlockQ8_K {
    /// Construct an all-zero [`BlockQ8_K`].
    #[inline]
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            d: 0.0,
            qs: [0i8; QK_K],
            bsums: [0i16; Q8_K_BSUMS_LEN],
        }
    }

    /// Quantize a 256-element `f32` activation slice into a [`BlockQ8_K`] super-block.
    #[must_use]
    pub fn quantize_superblock(src: &[f32; QK_K]) -> Self {
        let (src_chunks8, _) = src.as_chunks::<8>();
        let mut amax_lanes = [0.0f32; 8];
        for chunk in src_chunks8 {
            for (m, &v) in amax_lanes.iter_mut().zip(chunk) {
                let a = v.abs();
                if a > *m {
                    *m = a;
                }
            }
        }
        let amax = amax_lanes.into_iter().fold(0.0f32, f32::max);
        if amax == 0.0 || !amax.is_finite() {
            return Self::zeroed();
        }

        let d = amax / MAX_Q8_K_F32;
        let inv_d = 1.0 / d;
        let mut qs = [0i8; QK_K];
        let mut bsums = [0i16; Q8_K_BSUMS_LEN];

        for (seg_idx, (src_seg, qs_seg)) in src
            .as_chunks::<16>()
            .0
            .iter()
            .zip(qs.as_chunks_mut::<16>().0.iter_mut())
            .enumerate()
        {
            let mut seg_sum = 0i16;
            for (q_slot, &v) in qs_seg.iter_mut().zip(src_seg.iter()) {
                let q = round_clamp_i8(v * inv_d, -127, 127);
                *q_slot = q;
                seg_sum = seg_sum.saturating_add(i16::from(q));
            }
            if let Some(bs_slot) = bsums.get_mut(seg_idx) {
                *bs_slot = seg_sum;
            }
        }
        Self { d, qs, bsums }
    }
}

fn quantize_row_k<B>(
    x: &[f32],
    imatrix: Option<&ImportanceRow>,
    out: &mut [B],
    quant_plain: fn(&[f32; QK_K]) -> B,
    quant_fn: fn(&[f32; QK_K], Option<&[f32; QK_K]>) -> B,
) {
    let (chunks, _) = x.as_chunks::<QK_K>();
    for (idx, (dst, chunk)) in out.iter_mut().zip(chunks.iter()).enumerate() {
        *dst = match extract_imatrix_chunk(imatrix, idx) {
            Some(w_chunk) => quant_fn(chunk, Some(&w_chunk)),
            None => quant_plain(chunk),
        };
    }
}

fn dequantize_row_k<B>(blocks: &[B], out: &mut [f32], dequant_fn: fn(&B, &mut [f32; QK_K])) {
    let (out_chunks, _) = out.as_chunks_mut::<QK_K>();
    for (blk, dst) in blocks.iter().zip(out_chunks.iter_mut()) {
        dequant_fn(blk, dst);
    }
}

/// Quantize a slice of `f32` weights into [`BlockQ4_K`] super-blocks.
pub fn quantize_row_q4_k(x: &[f32], out: &mut [BlockQ4_K]) {
    quantize_row_q4_k_with_imatrix(x, None, out);
}

/// Quantize a slice of `f32` weights into [`BlockQ4_K`] super-blocks with optional [`ImportanceRow`] (`L137.B.2`).
pub fn quantize_row_q4_k_with_imatrix(
    x: &[f32],
    imatrix: Option<&ImportanceRow>,
    out: &mut [BlockQ4_K],
) {
    quantize_row_k(
        x,
        imatrix,
        out,
        BlockQ4_K::quantize_superblock,
        BlockQ4_K::quantize_superblock_with_imatrix,
    );
}

/// Dequantize a slice of [`BlockQ4_K`] super-blocks into `out`.
pub fn dequantize_row_q4_k(blocks: &[BlockQ4_K], out: &mut [f32]) {
    dequantize_row_k(blocks, out, BlockQ4_K::dequantize_into);
}

/// Quantize a slice of `f32` weights into [`BlockQ2_K`] super-blocks (`L137.B.2`).
pub fn quantize_row_q2_k(x: &[f32], out: &mut [BlockQ2_K]) {
    quantize_row_q2_k_with_imatrix(x, None, out);
}

/// Quantize a slice of `f32` weights into [`BlockQ2_K`] super-blocks with optional [`ImportanceRow`] (`L137.B.2`).
pub fn quantize_row_q2_k_with_imatrix(
    x: &[f32],
    imatrix: Option<&ImportanceRow>,
    out: &mut [BlockQ2_K],
) {
    quantize_row_k(
        x,
        imatrix,
        out,
        BlockQ2_K::quantize_superblock,
        BlockQ2_K::quantize_superblock_with_imatrix,
    );
}

/// Dequantize a slice of [`BlockQ2_K`] super-blocks into `out` (`L137.B.2`).
pub fn dequantize_row_q2_k(blocks: &[BlockQ2_K], out: &mut [f32]) {
    dequantize_row_k(blocks, out, BlockQ2_K::dequantize_into);
}

/// Quantize a slice of `f32` weights into [`BlockQ3_K`] super-blocks (`L137.B.2`).
pub fn quantize_row_q3_k(x: &[f32], out: &mut [BlockQ3_K]) {
    quantize_row_q3_k_with_imatrix(x, None, out);
}

/// Quantize a slice of `f32` weights into [`BlockQ3_K`] super-blocks with optional [`ImportanceRow`] (`L137.B.2`).
pub fn quantize_row_q3_k_with_imatrix(
    x: &[f32],
    imatrix: Option<&ImportanceRow>,
    out: &mut [BlockQ3_K],
) {
    quantize_row_k(
        x,
        imatrix,
        out,
        BlockQ3_K::quantize_superblock,
        BlockQ3_K::quantize_superblock_with_imatrix,
    );
}

/// Dequantize a slice of [`BlockQ3_K`] super-blocks into `out` (`L137.B.2`).
pub fn dequantize_row_q3_k(blocks: &[BlockQ3_K], out: &mut [f32]) {
    dequantize_row_k(blocks, out, BlockQ3_K::dequantize_into);
}

/// Quantize a slice of `f32` weights into [`BlockQ5_K`] super-blocks (`L137.B.2`).
pub fn quantize_row_q5_k(x: &[f32], out: &mut [BlockQ5_K]) {
    quantize_row_q5_k_with_imatrix(x, None, out);
}

/// Quantize a slice of `f32` weights into [`BlockQ5_K`] super-blocks with optional [`ImportanceRow`] (`L137.B.2`).
pub fn quantize_row_q5_k_with_imatrix(
    x: &[f32],
    imatrix: Option<&ImportanceRow>,
    out: &mut [BlockQ5_K],
) {
    quantize_row_k(
        x,
        imatrix,
        out,
        BlockQ5_K::quantize_superblock,
        BlockQ5_K::quantize_superblock_with_imatrix,
    );
}

/// Dequantize a slice of [`BlockQ5_K`] super-blocks into `out` (`L137.B.2`).
pub fn dequantize_row_q5_k(blocks: &[BlockQ5_K], out: &mut [f32]) {
    dequantize_row_k(blocks, out, BlockQ5_K::dequantize_into);
}

/// Quantize a slice of `f32` weights into [`BlockQ6_K`] super-blocks (`L137.B.2`).
pub fn quantize_row_q6_k(x: &[f32], out: &mut [BlockQ6_K]) {
    quantize_row_q6_k_with_imatrix(x, None, out);
}

/// Quantize a slice of `f32` weights into [`BlockQ6_K`] super-blocks with optional [`ImportanceRow`] (`L137.B.2`).
pub fn quantize_row_q6_k_with_imatrix(
    x: &[f32],
    imatrix: Option<&ImportanceRow>,
    out: &mut [BlockQ6_K],
) {
    quantize_row_k(
        x,
        imatrix,
        out,
        BlockQ6_K::quantize_superblock,
        BlockQ6_K::quantize_superblock_with_imatrix,
    );
}

/// Dequantize a slice of [`BlockQ6_K`] super-blocks into `out` (`L137.B.2`).
pub fn dequantize_row_q6_k(blocks: &[BlockQ6_K], out: &mut [f32]) {
    dequantize_row_k(blocks, out, BlockQ6_K::dequantize_into);
}

/// Quantize a slice of `f32` activations into [`BlockQ8_K`] super-blocks.
pub fn quantize_row_q8_k(x: &[f32], out: &mut [BlockQ8_K]) {
    let (chunks, _) = x.as_chunks::<QK_K>();
    for (dst, chunk) in out.iter_mut().zip(chunks.iter()) {
        *dst = BlockQ8_K::quantize_superblock(chunk);
    }
}

thread_local! {
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static Q8_K_TLS_SCRATCH: std::cell::RefCell<Vec<BlockQ8_K>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Borrow a thread-local [`BlockQ8_K`] scratch slice of length `num_blocks`, growing if needed (`0` steady-state heap allocations).
pub fn with_q8_k_tls_scratch<R, F>(num_blocks: usize, f: F) -> R
where
    F: FnOnce(&mut [BlockQ8_K]) -> R,
{
    Q8_K_TLS_SCRATCH.with(|cell| {
        let mut buf = cell.take();
        if buf.len() < num_blocks {
            buf.resize(num_blocks, BlockQ8_K::zeroed());
        }
        let out = if let Some(slice) = buf.get_mut(..num_blocks) {
            f(slice)
        } else {
            f(&mut [])
        };
        let _prev = cell.replace(buf);
        out
    })
}

/// Evaluate the integer SIMD dot product of a row of [`BlockQ4_K`] super-blocks against a row of
/// [`BlockQ8_K`] activation super-blocks on a specific [`Int8DotIsa`] (`L110.F.1`).
#[inline]
#[must_use]
pub fn group_dot_q4_k_q8_k_isa(
    w_blocks: &[BlockQ4_K],
    x_blocks: &[BlockQ8_K],
    isa: Int8DotIsa,
) -> f32 {
    let mut total = 0.0f32;
    for (w_blk, x_blk) in w_blocks.iter().zip(x_blocks.iter()) {
        if x_blk.d == 0.0 {
            continue;
        }
        let (d_all, dmin_all) = (w_blk.d_f32() * x_blk.d, w_blk.dmin_f32() * x_blk.d);
        let (mut sum_scaled_i32, mut sum_min_i32) = (0i32, 0i32);
        for j in 0..K_SUBBLOCKS {
            let (sc_j, m_j) = get_scale_min_k4(j, &w_blk.scales);
            let packed_u4 = w_blk.subblock_packed_u32(j);
            let q8_sub = x_blk
                .qs
                .get(j * Q8_BLOCK_ELEMS..(j + 1) * Q8_BLOCK_ELEMS)
                .map_or(&[][..], |s| s);
            sum_scaled_i32 += i32::from(sc_j) * isa.group_dot_q4_q8(q8_sub, &packed_u4);
            let bsum0 = i32::from(match x_blk.bsums.get(j * 2) {
                Some(&val) => val,
                None => 0,
            });
            let bsum1 = i32::from(match x_blk.bsums.get(j * 2 + 1) {
                Some(&val) => val,
                None => 0,
            });
            sum_min_i32 += i32::from(m_j) * (bsum0 + bsum1);
        }
        total += d_all * i32_to_f32(sum_scaled_i32) - dmin_all * i32_to_f32(sum_min_i32);
    }
    total
}

/// Evaluate the integer SIMD dot product of a row of [`BlockQ4_K`] super-blocks against [`BlockQ8_K`] (`L110.F.1`).
#[inline]
#[must_use]
pub fn group_dot_q4_k_q8_k(w_blocks: &[BlockQ4_K], x_blocks: &[BlockQ8_K]) -> f32 {
    group_dot_q4_k_q8_k_isa(w_blocks, x_blocks, Int8DotIsa::detect())
}

/// Evaluate the integer dot product of a row of [`BlockQ2_K`] super-blocks against [`BlockQ8_K`] (`L137.B.2`).
#[inline]
#[must_use]
pub fn group_dot_q2_k_q8_k(w_blocks: &[BlockQ2_K], x_blocks: &[BlockQ8_K]) -> f32 {
    let mut total = 0.0f32;
    for (w_blk, x_blk) in w_blocks.iter().zip(x_blocks.iter()) {
        if x_blk.d == 0.0 {
            continue;
        }
        let (d_all, dmin_all) = (w_blk.d_f32() * x_blk.d, w_blk.dmin_f32() * x_blk.d);
        let (mut sum_scaled_i32, mut sum_min_i32) = (0i32, 0i32);
        for j in 0..K_SUBBLOCKS_16 {
            let sc_byte = match w_blk.scales.get(j) {
                Some(&val) => val,
                None => 0,
            };
            let (sc_j, m_j) = (i32::from(sc_byte & 0x0F), i32::from(sc_byte >> 4));
            let (half, s_idx, sub_half) = (j >> 3, (j >> 1) & 3, j & 1);
            let shift = (s_idx * 2) & 7;
            let mut sub_dot = 0i32;
            for l in 0..16 {
                let q_byte = match w_blk.qs.get(half * 32 + sub_half * 16 + l) {
                    Some(&val) => val,
                    None => 0,
                };
                let q = i32::from((q_byte >> shift) & 0x03);
                let x_q = i32::from(match x_blk.qs.get(j * 16 + l) {
                    Some(&val) => val,
                    None => 0,
                });
                sub_dot += q * x_q;
            }
            sum_scaled_i32 += sc_j * sub_dot;
            sum_min_i32 += m_j
                * i32::from(match x_blk.bsums.get(j) {
                    Some(&val) => val,
                    None => 0,
                });
        }
        total += d_all * i32_to_f32(sum_scaled_i32) - dmin_all * i32_to_f32(sum_min_i32);
    }
    total
}

/// Evaluate the integer dot product of a row of [`BlockQ3_K`] super-blocks against [`BlockQ8_K`] (`L137.B.2`).
#[inline]
#[must_use]
pub fn group_dot_q3_k_q8_k(w_blocks: &[BlockQ3_K], x_blocks: &[BlockQ8_K]) -> f32 {
    let mut total = 0.0f32;
    for (w_blk, x_blk) in w_blocks.iter().zip(x_blocks.iter()) {
        if x_blk.d == 0.0 {
            continue;
        }
        let d_all = w_blk.d_f32() * x_blk.d;
        let sc_i8 = unpack_scales_q3_k(&w_blk.scales);
        let mut sum_i32 = 0i32;
        for j in 0..K_SUBBLOCKS_16 {
            let sc_j = i32::from(match sc_i8.get(j) {
                Some(&val) => val,
                None => 0,
            });
            let (half, s_idx, sub_half) = (j >> 3, (j >> 1) & 3, j & 1);
            let (shift, h_bit) = ((s_idx * 2) & 7, (half * 4 + s_idx) & 7);
            let mut sub_dot = 0i32;
            for l in 0..16 {
                let byte_idx = sub_half * 16 + l;
                let q_low = ((match w_blk.qs.get(half * 32 + byte_idx) {
                    Some(&val) => val,
                    None => 0,
                }) >> shift)
                    & 0x03;
                let q_hi = (((match w_blk.hmask.get(byte_idx) {
                    Some(&val) => val,
                    None => 0,
                }) >> h_bit)
                    & 0x01)
                    << 2;
                let q_signed = i32::from(q_low | q_hi) - 4;
                let x_q = i32::from(match x_blk.qs.get(j * 16 + l) {
                    Some(&val) => val,
                    None => 0,
                });
                sub_dot += q_signed * x_q;
            }
            sum_i32 += sc_j * sub_dot;
        }
        total += d_all * i32_to_f32(sum_i32);
    }
    total
}

/// Evaluate the integer dot product of a row of [`BlockQ5_K`] super-blocks against [`BlockQ8_K`] (`L137.B.2`).
#[inline]
#[must_use]
pub fn group_dot_q5_k_q8_k(w_blocks: &[BlockQ5_K], x_blocks: &[BlockQ8_K]) -> f32 {
    let mut total = 0.0f32;
    for (w_blk, x_blk) in w_blocks.iter().zip(x_blocks.iter()) {
        if x_blk.d == 0.0 {
            continue;
        }
        let (d_all, dmin_all) = (w_blk.d_f32() * x_blk.d, w_blk.dmin_f32() * x_blk.d);
        let (mut sum_scaled_i32, mut sum_min_i32) = (0i32, 0i32);
        for chunk in 0..4 {
            let (j_lo, j_hi) = (chunk * 2, chunk * 2 + 1);
            let (sc_lo, m_lo) = get_scale_min_k4(j_lo, &w_blk.scales);
            let (sc_hi, m_hi) = get_scale_min_k4(j_hi, &w_blk.scales);
            let (mut dot_lo, mut dot_hi) = (0i32, 0i32);
            for k in 0..Q8_BLOCK_ELEMS {
                let low_nibble_byte = match w_blk.qs.get(chunk * Q8_BLOCK_ELEMS + k) {
                    Some(&val) => val,
                    None => 0,
                };
                let high_bit_byte = match w_blk.qh.get(k) {
                    Some(&val) => val,
                    None => 0,
                };
                let q_lo = i32::from(
                    (low_nibble_byte & 0x0F) | (((high_bit_byte >> (j_lo & 7)) & 1) << 4),
                );
                let q_hi = i32::from(
                    ((low_nibble_byte >> 4) & 0x0F) | (((high_bit_byte >> (j_hi & 7)) & 1) << 4),
                );
                let x_lo = i32::from(match x_blk.qs.get(j_lo * Q8_BLOCK_ELEMS + k) {
                    Some(&val) => val,
                    None => 0,
                });
                let x_hi = i32::from(match x_blk.qs.get(j_hi * Q8_BLOCK_ELEMS + k) {
                    Some(&val) => val,
                    None => 0,
                });
                dot_lo += q_lo * x_lo;
                dot_hi += q_hi * x_hi;
            }
            sum_scaled_i32 += i32::from(sc_lo) * dot_lo + i32::from(sc_hi) * dot_hi;
            let bsum_lo = i32::from(match x_blk.bsums.get(j_lo * 2) {
                Some(&val) => val,
                None => 0,
            }) + i32::from(match x_blk.bsums.get(j_lo * 2 + 1) {
                Some(&val) => val,
                None => 0,
            });
            let bsum_hi = i32::from(match x_blk.bsums.get(j_hi * 2) {
                Some(&val) => val,
                None => 0,
            }) + i32::from(match x_blk.bsums.get(j_hi * 2 + 1) {
                Some(&val) => val,
                None => 0,
            });
            sum_min_i32 += i32::from(m_lo) * bsum_lo + i32::from(m_hi) * bsum_hi;
        }
        total += d_all * i32_to_f32(sum_scaled_i32) - dmin_all * i32_to_f32(sum_min_i32);
    }
    total
}

impl flm_cpu_kernels::kernels::tile_gguf::Q8kBlock for BlockQ8_K {
    #[inline]
    fn d(&self) -> f32 {
        self.d
    }

    #[inline]
    fn qs(&self) -> &[i8; QK_K] {
        &self.qs
    }

    #[inline]
    fn bsums(&self) -> &[i16; flm_cpu_kernels::kernels::tile_gguf::Q8_K_BSUMS] {
        &self.bsums
    }
}

impl flm_cpu_kernels::kernels::tile_gguf::Q6kBlock for BlockQ6_K {
    #[inline]
    fn d_bits(&self) -> u16 {
        self.d
    }

    #[inline]
    fn ql(&self) -> &[u8; flm_cpu_kernels::kernels::tile_gguf::Q6_K_QL_BYTES] {
        &self.ql
    }

    #[inline]
    fn qh(&self) -> &[u8; flm_cpu_kernels::kernels::tile_gguf::Q6_K_QH_BYTES] {
        &self.qh
    }

    #[inline]
    fn scales(&self) -> &[i8; flm_cpu_kernels::kernels::tile_gguf::Q6_K_SCALES] {
        &self.scales
    }
}

/// Evaluate the integer dot product of a single [`BlockQ6_K`] super-block against [`BlockQ8_K`] (`L137.B.2`).
#[inline]
#[must_use]
pub fn dot_block_q6_k_q8_k(w_blk: &BlockQ6_K, x_blk: &BlockQ8_K) -> f32 {
    flm_cpu_kernels::active_table().vec_dot_q6_k_q8_k(w_blk, x_blk)
}

/// Evaluate the integer dot product of a row of [`BlockQ6_K`] super-blocks against [`BlockQ8_K`] (`L137.B.2`).
#[inline]
#[must_use]
pub fn group_dot_q6_k_q8_k(w_blocks: &[BlockQ6_K], x_blocks: &[BlockQ8_K]) -> f32 {
    let mut total = 0.0f32;
    for (w_blk, x_blk) in w_blocks.iter().zip(x_blocks.iter()) {
        total += dot_block_q6_k_q8_k(w_blk, x_blk);
    }
    total
}

fn validate_k_qmv_shapes(
    fn_name: &str,
    num_blocks: usize,
    out_features: usize,
    in_features: usize,
    x_len: usize,
    out_len: usize,
) -> Result<usize> {
    if in_features == 0 || !in_features.is_multiple_of(QK_K) {
        return Err(Error::InvalidShape(format!(
            "{fn_name}: in_features ({in_features}) must be a non-zero multiple of {QK_K}"
        )));
    }
    let blocks_per_row = in_features.div_euclid(QK_K);
    if num_blocks != out_features * blocks_per_row
        || x_len != in_features
        || out_len != out_features
    {
        return Err(Error::InvalidShape(format!(
            "{fn_name}: slice length mismatch (blocks={num_blocks}, out={out_features}, in={in_features})"
        )));
    }
    Ok(blocks_per_row)
}

fn qmv_k_generic<B>(
    fn_name: &str,
    w: &[B],
    out_features: usize,
    in_features: usize,
    x: &[f32],
    out: &mut [f32],
    dot_fn: impl Fn(&[B], &[BlockQ8_K]) -> f32,
) -> Result<()> {
    let blocks_per_row = validate_k_qmv_shapes(
        fn_name,
        w.len(),
        out_features,
        in_features,
        x.len(),
        out.len(),
    )?;
    with_q8_k_tls_scratch(blocks_per_row, |x_q8_k| {
        quantize_row_q8_k(x, x_q8_k);
        for (row_w, dst) in w.chunks_exact(blocks_per_row).zip(out.iter_mut()) {
            *dst = dot_fn(row_w, x_q8_k);
        }
    });
    Ok(())
}

/// Evaluate `out = W * x` for a [`BlockQ4_K`] weight matrix `W` (`L110.F.1`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if dimensions mismatch.
pub fn qmv_q4_k(
    w_q4_k: &[BlockQ4_K],
    out_features: usize,
    in_features: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    let isa = Int8DotIsa::detect();
    qmv_k_generic(
        "qmv_q4_k",
        w_q4_k,
        out_features,
        in_features,
        x,
        out,
        |r, xq| group_dot_q4_k_q8_k_isa(r, xq, isa),
    )
}

/// Evaluate `out = W * x` for a [`BlockQ2_K`] weight matrix `W` (`L137.B.2`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if dimensions mismatch.
pub fn qmv_q2_k(
    w_q2_k: &[BlockQ2_K],
    out_features: usize,
    in_features: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    qmv_k_generic(
        "qmv_q2_k",
        w_q2_k,
        out_features,
        in_features,
        x,
        out,
        group_dot_q2_k_q8_k,
    )
}

/// Evaluate `out = W * x` for a [`BlockQ3_K`] weight matrix `W` (`L137.B.2`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if dimensions mismatch.
pub fn qmv_q3_k(
    w_q3_k: &[BlockQ3_K],
    out_features: usize,
    in_features: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    qmv_k_generic(
        "qmv_q3_k",
        w_q3_k,
        out_features,
        in_features,
        x,
        out,
        group_dot_q3_k_q8_k,
    )
}

/// Evaluate `out = W * x` for a [`BlockQ5_K`] weight matrix `W` (`L137.B.2`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if dimensions mismatch.
pub fn qmv_q5_k(
    w_q5_k: &[BlockQ5_K],
    out_features: usize,
    in_features: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    qmv_k_generic(
        "qmv_q5_k",
        w_q5_k,
        out_features,
        in_features,
        x,
        out,
        group_dot_q5_k_q8_k,
    )
}

/// Evaluate `out = W * x` for a [`BlockQ6_K`] weight matrix `W` (`L137.B.2`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if dimensions mismatch.
pub fn qmv_q6_k(
    w_q6_k: &[BlockQ6_K],
    out_features: usize,
    in_features: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    qmv_k_generic(
        "qmv_q6_k",
        w_q6_k,
        out_features,
        in_features,
        x,
        out,
        group_dot_q6_k_q8_k,
    )
}
