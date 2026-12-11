//! Unified CPU quantized matrix-vector dispatch (`Affine4`, `Q4_K`, `IQ4_NL`, `L137.B.1`).

use std::sync::atomic::Ordering;

use flm_common::{Error, Result};
use flm_simd::Q8_BLOCK_ELEMS;

use super::{
    Q8_ACT_DOT_INVOCATIONS, ROW_TILE_X4,
    dot::{vec_dot_iq4_nl_q8_1, vec_dot_q4_k_q8_k, vec_dot_q4_k_q8_k_4row},
    is_exact_f32_activations_forced, quantize_row_q8_1, with_q8_1_tls_scratch,
};
use crate::matmul::QuantizedMatrix;

/// Unified CPU quantized weight view supporting `Affine4`, `Q4_K`, and `IQ4_NL` (`L137.B.1`).
#[derive(Clone, Copy, Debug)]
pub enum CpuQuantWeights<'a> {
    /// 4-bit affine weights with `f32` scales and biases.
    Affine4F32(QuantizedMatrix<'a, f32, f32>),
    /// 4-bit affine weights with `bf16` scales and biases.
    Affine4Bf16(QuantizedMatrix<'a, half::bf16, half::bf16>),
    /// 4-bit affine weights with `f16` scales and biases.
    Affine4F16(QuantizedMatrix<'a, half::f16, half::f16>),
    /// Hierarchical 256-weight `Q4_K` super-blocks (`4.50 bpw`).
    Q4K {
        /// Packed `BlockQ4_K` slice (`out_features * (in_features / 256)`).
        blocks: &'a [crate::k_quants::BlockQ4_K],
        /// Output rows (`N`).
        out_features: usize,
        /// Input columns (`K`, multiple of `256`).
        in_features: usize,
    },
    /// Non-linear 4-bit `IQ4_NL` codebook blocks (`4.50 bpw`).
    Iq4Nl {
        /// Packed `BlockIQ4_NL` slice (`out_features * (in_features / 32)`).
        blocks: &'a [crate::iq4_nl::BlockIQ4_NL],
        /// Output rows (`N`).
        out_features: usize,
        /// Input columns (`K`, multiple of `32`).
        in_features: usize,
    },
}

fn qmv_cpu_q4k(
    blocks: &[crate::k_quants::BlockQ4_K],
    out_features: usize,
    in_features: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<()> {
    let dst = y
        .get_mut(..out_features)
        .ok_or_else(|| Error::Quant("Output y buffer too small for qmv_cpu(Q4K)".to_owned()))?;
    let exact_f32 = is_exact_f32_activations_forced();
    if !exact_f32
        && in_features > 0
        && in_features.is_multiple_of(crate::k_quants::QK_K)
        && let Some(x_in) = x.get(..in_features)
    {
        let row_blks = in_features.div_euclid(crate::k_quants::QK_K);
        if out_features > 0 && blocks.len() >= out_features.saturating_mul(row_blks) {
            crate::k_quants::with_q8_k_tls_scratch(row_blks, |x_q8| {
                crate::k_quants::quantize_row_q8_k(x_in, x_q8);
                let mut r = 0usize;
                while r + ROW_TILE_X4 <= out_features {
                    let dots = vec_dot_q4_k_q8_k_4row(
                        blocks.get(r * row_blks..(r + 1) * row_blks).unwrap_or(&[]),
                        blocks
                            .get((r + 1) * row_blks..(r + 2) * row_blks)
                            .unwrap_or(&[]),
                        blocks
                            .get((r + 2) * row_blks..(r + 3) * row_blks)
                            .unwrap_or(&[]),
                        blocks
                            .get((r + 3) * row_blks..(r + ROW_TILE_X4) * row_blks)
                            .unwrap_or(&[]),
                        x_q8,
                    );
                    if let Some(dest_chunk) = dst.get_mut(r..r + ROW_TILE_X4) {
                        dest_chunk.copy_from_slice(&dots);
                    }
                    r += ROW_TILE_X4;
                }
                while r < out_features {
                    if let Some(dest_slot) = dst.get_mut(r) {
                        *dest_slot = vec_dot_q4_k_q8_k(
                            blocks.get(r * row_blks..(r + 1) * row_blks).unwrap_or(&[]),
                            x_q8,
                        );
                    }
                    r += 1;
                }
            });
            return Ok(());
        }
    }
    let x_in = x.get(..in_features).unwrap_or(x);
    crate::k_quants::qmv_q4_k(blocks, out_features, in_features, x_in, dst)?;
    if !exact_f32 {
        Q8_ACT_DOT_INVOCATIONS.fetch_add(1, Ordering::Relaxed);
    }
    Ok(())
}

fn qmv_cpu_iq4nl(
    blocks: &[crate::iq4_nl::BlockIQ4_NL],
    out_features: usize,
    in_features: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<()> {
    let dst = y
        .get_mut(..out_features)
        .ok_or_else(|| Error::Quant("Output y buffer too small for qmv_cpu(Iq4Nl)".to_owned()))?;
    let exact_f32 = is_exact_f32_activations_forced();
    if !exact_f32
        && in_features > 0
        && in_features.is_multiple_of(Q8_BLOCK_ELEMS)
        && let Some(x_in) = x.get(..in_features)
    {
        let row_blks = in_features.div_euclid(Q8_BLOCK_ELEMS);
        if out_features > 0 && blocks.len() == out_features.saturating_mul(row_blks) {
            with_q8_1_tls_scratch(row_blks, |x_q8| {
                quantize_row_q8_1(x_in, x_q8);
                for (row_w, slot) in blocks.chunks_exact(row_blks).zip(dst.iter_mut()) {
                    *slot = vec_dot_iq4_nl_q8_1(row_w, x_q8);
                }
            });
            return Ok(());
        }
    }
    let x_in = x.get(..in_features).unwrap_or(x);
    crate::iq4_nl::qmv_iq4_nl(blocks, out_features, in_features, x_in, dst)?;
    if !exact_f32 {
        Q8_ACT_DOT_INVOCATIONS.fetch_add(1, Ordering::Relaxed);
    }
    Ok(())
}

/// Unified CPU quantized matrix-vector multiplication (`y = x @ W^T`) dispatching across
/// `Affine4` (`qmv_q8_1`), `Q4_K` (`qmv_q4_k`), and `IQ4_NL` (`qmv_iq4_nl`) (`L137.B.1`).
///
/// # Errors
/// Returns [`Error::Quant`] if dimensions are invalid.
pub fn qmv_cpu(weights: &CpuQuantWeights<'_>, x: &[f32], y: &mut [f32]) -> Result<()> {
    match weights {
        CpuQuantWeights::Affine4F32(mat) => crate::matmul::qmv_generic(x, mat, None, y),
        CpuQuantWeights::Affine4Bf16(mat) => crate::matmul::qmv_generic(x, mat, None, y),
        CpuQuantWeights::Affine4F16(mat) => crate::matmul::qmv_generic(x, mat, None, y),
        CpuQuantWeights::Q4K {
            blocks,
            out_features,
            in_features,
        } => qmv_cpu_q4k(blocks, *out_features, *in_features, x, y),
        CpuQuantWeights::Iq4Nl {
            blocks,
            out_features,
            in_features,
        } => qmv_cpu_iq4nl(blocks, *out_features, *in_features, x, y),
    }
}
