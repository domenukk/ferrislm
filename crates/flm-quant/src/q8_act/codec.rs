//! Wire-format codecs (`Q4_K`, `IQ4_NL`) delegating to [`crate::repack_gguf::GgufWireBlock`]
//! and repacked 4x8 row-range evaluation for `q8_act` (`L180.B`).

use flm_common::{Error, Result};

use super::{quantize_row_q8_1, with_q8_1_tls_scratch};
use crate::{
    matmul::ScaleBiasParam,
    repack_gguf::{GgufWireBlock, decode_gguf_wire_blocks, encode_gguf_wire_blocks},
};

/// Decode a single 144-byte `Q4_K` super-block without heap allocation (`L180.B`).
#[inline]
#[must_use]
pub fn decode_q4_k_block(
    chunk: &[u8; crate::k_quants::BLOCK_Q4_K_BYTES],
) -> crate::k_quants::BlockQ4_K {
    <crate::k_quants::BlockQ4_K as GgufWireBlock<
        { crate::k_quants::QK_K },
        { crate::k_quants::BLOCK_Q4_K_BYTES },
    >>::from_gguf_chunk(chunk)
}

/// Append a single [`crate::k_quants::BlockQ4_K`] in canonical 144-byte GGUF layout to `out` (`L180.B`).
#[inline]
pub fn encode_q4_k_block_into(blk: &crate::k_quants::BlockQ4_K, out: &mut Vec<u8>) {
    let mut buf = [0_u8; crate::k_quants::BLOCK_Q4_K_BYTES];
    <crate::k_quants::BlockQ4_K as GgufWireBlock<
        { crate::k_quants::QK_K },
        { crate::k_quants::BLOCK_Q4_K_BYTES },
    >>::write_gguf_chunk(blk, &mut buf);
    out.extend_from_slice(&buf);
}

/// Decode a single 18-byte `IQ4_NL` block without heap allocation (`L180.B`).
#[inline]
#[must_use]
pub fn decode_iq4_nl_block(
    chunk: &[u8; crate::iq4_nl::BLOCK_IQ4_NL_BYTES],
) -> crate::iq4_nl::BlockIQ4_NL {
    <crate::iq4_nl::BlockIQ4_NL as GgufWireBlock<
        { flm_simd::Q8_BLOCK_ELEMS },
        { crate::iq4_nl::BLOCK_IQ4_NL_BYTES },
    >>::from_gguf_chunk(chunk)
}

/// Append a single [`crate::iq4_nl::BlockIQ4_NL`] in canonical 18-byte GGUF layout to `out` (`L180.B`).
#[inline]
pub fn encode_iq4_nl_block_into(blk: &crate::iq4_nl::BlockIQ4_NL, out: &mut Vec<u8>) {
    let mut buf = [0_u8; crate::iq4_nl::BLOCK_IQ4_NL_BYTES];
    <crate::iq4_nl::BlockIQ4_NL as GgufWireBlock<
        { flm_simd::Q8_BLOCK_ELEMS },
        { crate::iq4_nl::BLOCK_IQ4_NL_BYTES },
    >>::write_gguf_chunk(blk, &mut buf);
    out.extend_from_slice(&buf);
}

/// Decode a raw byte slice (`144` bytes per super-block) into [`crate::k_quants::BlockQ4_K`] blocks (`L137.B.1`).
///
/// # Errors
/// Returns [`Error::Quant`] if `bytes.len()` is not a multiple of [`crate::k_quants::BLOCK_Q4_K_BYTES`] (`144`).
pub fn decode_q4_k_blocks_from_bytes(bytes: &[u8]) -> Result<Vec<crate::k_quants::BlockQ4_K>> {
    decode_gguf_wire_blocks("Q4_K", bytes)
}

/// Encode [`crate::k_quants::BlockQ4_K`] blocks into canonical 144-byte GGUF wire format (`L137.B.1`).
#[must_use]
pub fn encode_q4_k_blocks_to_bytes(blocks: &[crate::k_quants::BlockQ4_K]) -> Vec<u8> {
    encode_gguf_wire_blocks(blocks)
}

/// Decode a raw byte slice (`18` bytes per block) into [`crate::iq4_nl::BlockIQ4_NL`] blocks (`L137.B.1`).
///
/// # Errors
/// Returns [`Error::Quant`] if `bytes.len()` is not a multiple of [`crate::iq4_nl::BLOCK_IQ4_NL_BYTES`] (`18`).
pub fn decode_iq4_nl_blocks_from_bytes(bytes: &[u8]) -> Result<Vec<crate::iq4_nl::BlockIQ4_NL>> {
    decode_gguf_wire_blocks("IQ4_NL", bytes)
}

/// Encode [`crate::iq4_nl::BlockIQ4_NL`] blocks into canonical 18-byte GGUF wire format (`L137.B.1`).
#[must_use]
pub fn encode_iq4_nl_blocks_to_bytes(blocks: &[crate::iq4_nl::BlockIQ4_NL]) -> Vec<u8> {
    encode_gguf_wire_blocks(blocks)
}

/// Evaluate a contiguous row slice of a [`crate::repack::Q4Tile4x8Matrix`] in `O(num_rows * K)`.
///
/// Computes `out = W[start_row..start_row + num_rows, :] * x` without touching unrequested tiles
/// or unpacking the matrix (`L141.C.1`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `x`, `out`, or `start_row..start_row + num_rows` are out of bounds.
pub fn compute_qmv_repacked_4x8_row_range<
    S: ScaleBiasParam + 'static,
    B: ScaleBiasParam + 'static,
>(
    repacked: &crate::repack::Q4Tile4x8Matrix<S, B>,
    start_row: usize,
    num_rows: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    use crate::repack::{TILE_ROWS, evaluate_repacked_tiles_qmv_slice, qmv_repacked_tile};
    if num_rows == 0 {
        return Ok(());
    }
    if x.len() != repacked.in_features
        || out.len() != num_rows
        || start_row.saturating_add(num_rows) > repacked.out_features
    {
        return Err(Error::InvalidShape(format!(
            "compute_qmv_repacked_4x8_row_range: invalid range {start_row}..{} for ({}, {})",
            start_row.saturating_add(num_rows),
            repacked.out_features,
            repacked.in_features,
        )));
    }
    let table = flm_cpu_kernels::active_table();
    with_q8_1_tls_scratch(repacked.col_blocks32, |x_q8| {
        quantize_row_q8_1(x, x_q8);
        let first_lane = start_row.rem_euclid(TILE_ROWS);
        let head_copied = if first_lane == 0 {
            0
        } else {
            let head_tile = start_row.div_euclid(TILE_ROWS);
            let head_acc = qmv_repacked_tile(repacked, head_tile, x_q8, table);
            let count = (TILE_ROWS - first_lane).min(num_rows);
            if let (Some(dst), Some(src)) = (
                out.get_mut(..count),
                head_acc.get(first_lane..first_lane + count),
            ) {
                dst.copy_from_slice(src);
            }
            count
        };
        if let Some(rem_out) = out.get_mut(head_copied..)
            && !rem_out.is_empty()
        {
            let aligned_tile_start = (start_row + head_copied).div_euclid(TILE_ROWS);
            evaluate_repacked_tiles_qmv_slice(repacked, x_q8, aligned_tile_start, rem_out, table);
        }
        Ok(())
    })
}
