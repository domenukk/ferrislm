//! RFC 8878 Zstandard payload compression and decompression codec (`POST /v1/responses`).
//!
//! Normative Reference: RFC 8878 (Zstandard Compression and The `application/zstd` Media Type).

#![forbid(unsafe_code)]

use std::io::Read as _;

use ruzstd::decoding::{
    StreamingDecoder,
    errors::{
        BlockHeaderReadError, BlockSizeError, DecodeBlockContentError, DecompressBlockError,
        FrameDecoderError,
    },
};
use xxhash_rust::xxh64::xxh64;

use crate::error::ApiError;

/// RFC 8878 Zstandard frame magic number (`0xFD2FB528` in little-endian).
pub const ZSTD_MAGIC: [u8; 4] = [0x28, 0xB5, 0x2F, 0xFD];

/// Maximum decompressed Zstandard payload size (`16 MiB`) to prevent decompression bombs.
pub const MAX_DECOMPRESSED_ZSTD_BYTES: usize = 16 * 1024 * 1024;

/// Maximum sliding-window allocation (`32 MiB`) accepted for non-single-segment Zstandard frames.
pub const MAX_ZSTD_WINDOW_BYTES: u64 = 32 * 1024 * 1024;

/// Alias for [`encode_zstd_frame`] used by `Content-Encoding: zstd` integration tests.
pub use encode_zstd_frame as zstd_compress_frame;

const ZSTD_MAGIC_U32: u32 = 0xFD2F_B528;
const ZSTD_SKIPPABLE_MAGIC_MIN: u32 = 0x184D_2A50;
const ZSTD_SKIPPABLE_MAGIC_MAX: u32 = 0x184D_2A5F;
const ZSTD_SKIPPABLE_HEADER_BYTES: usize = 8;

const ZSTD_MAX_BLOCK_BYTES: usize = 131_072;
const ZSTD_MIN_RLE_RUN_BYTES: usize = 8;
const ZSTD_BLOCK_TYPE_RAW: u32 = 0;
const ZSTD_BLOCK_TYPE_RLE: u32 = 1;

const FHD_FCS_4BYTE_SINGLE_SEGMENT: u8 = 0xA0;
const FHD_FCS_8BYTE_SINGLE_SEGMENT: u8 = 0xE0;
const FHD_CONTENT_CHECKSUM_BIT: u8 = 0b0000_0100;
const FHD_RESERVED_BIT: u8 = 0b0000_1000;
const FHD_SINGLE_SEGMENT_BIT: u8 = 0b0010_0000;
const FCS_TWO_BYTE_OFFSET: u64 = 256;
const XXH64_ZSTD_SEED: u64 = 0;

/// Compute the RFC 8878 32-bit frame content checksum (low 32 bits of `XXH64(payload, 0)`).
#[must_use]
pub fn zstd_content_checksum(payload: &[u8]) -> u32 {
    let digest = xxh64(payload, XXH64_ZSTD_SEED);
    let [b0, b1, b2, b3, _, _, _, _] = digest.to_le_bytes();
    u32::from_le_bytes([b0, b1, b2, b3])
}

/// Write a single-segment RFC 8878 Zstandard frame header using 32-bit `Frame_Content_Size` up to
/// `u32::MAX` and 64-bit `Frame_Content_Size` (`fcs_flag = 3`) for payloads above `u32::MAX`.
pub(crate) fn write_zstd_frame_header(out: &mut Vec<u8>, content_len: u64, with_checksum: bool) {
    out.extend_from_slice(&ZSTD_MAGIC);
    let checksum_bits = if with_checksum {
        FHD_CONTENT_CHECKSUM_BIT
    } else {
        0
    };
    match u32::try_from(content_len) {
        Ok(len_u32) => {
            out.push(FHD_FCS_4BYTE_SINGLE_SEGMENT | checksum_bits);
            out.extend_from_slice(&len_u32.to_le_bytes());
        }
        Err(_overflow) => {
            out.push(FHD_FCS_8BYTE_SINGLE_SEGMENT | checksum_bits);
            out.extend_from_slice(&content_len.to_le_bytes());
        }
    }
}

fn write_block_header(out: &mut Vec<u8>, is_last: bool, block_type: u32, block_size: usize) {
    let size_u32 = u32::try_from(block_size).unwrap_or_else(|err| {
        tracing::warn!(error = %err, block_size, "Zstandard block size exceeded u32");
        0
    });
    let header_u24 = u32::from(is_last) | (block_type << 1) | (size_u32 << 3);
    let [b0, b1, b2, _] = header_u24.to_le_bytes();
    out.extend_from_slice(&[b0, b1, b2]);
}

fn uniform_run_len(slice: &[u8], max_len: usize) -> usize {
    let Some(&first) = slice.first() else {
        return 0;
    };
    let limit = slice.len().min(max_len);
    let mut len = 1usize;
    while len < limit && slice.get(len) == Some(&first) {
        len += 1;
    }
    len
}

/// Encode a byte slice into a valid RFC 8878 Zstandard frame.
///
/// Uses `RLE_Block` compression on uniform runs, `Raw_Block` framing on heterogeneous spans,
/// 64-bit `Frame_Content_Size` support above `u32::MAX`, and a verified 32-bit `XXH64` content
/// checksum (`Content_Checksum_Flag = 1`).
#[must_use]
pub fn encode_zstd_frame(payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len().min(ZSTD_MAX_BLOCK_BYTES).saturating_add(24));
    let content_len = match u64::try_from(payload.len()).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u64::MAX,
    };
    write_zstd_frame_header(&mut out, content_len, true);

    if payload.is_empty() {
        write_block_header(&mut out, true, ZSTD_BLOCK_TYPE_RAW, 0);
    } else {
        let mut pos = 0usize;
        while pos < payload.len() {
            let Some(tail) = payload.get(pos..) else {
                break;
            };
            let run = uniform_run_len(tail, ZSTD_MAX_BLOCK_BYTES);
            if run >= ZSTD_MIN_RLE_RUN_BYTES
                && let Some(&repeated_byte) = tail.first()
            {
                let next_pos = pos.saturating_add(run);
                write_block_header(
                    &mut out,
                    next_pos == payload.len(),
                    ZSTD_BLOCK_TYPE_RLE,
                    run,
                );
                out.push(repeated_byte);
                pos = next_pos;
                continue;
            }

            let max_raw_end = payload.len().min(pos.saturating_add(ZSTD_MAX_BLOCK_BYTES));
            let mut cursor = pos.saturating_add(run.max(1)).min(max_raw_end);
            while cursor < max_raw_end {
                let Some(lookahead) = payload.get(cursor..) else {
                    break;
                };
                let ahead_run = uniform_run_len(lookahead, ZSTD_MIN_RLE_RUN_BYTES);
                if ahead_run >= ZSTD_MIN_RLE_RUN_BYTES {
                    break;
                }
                cursor = cursor.saturating_add(ahead_run.max(1)).min(max_raw_end);
            }
            if let Some(raw_chunk) = payload.get(pos..cursor) {
                write_block_header(
                    &mut out,
                    cursor == payload.len(),
                    ZSTD_BLOCK_TYPE_RAW,
                    raw_chunk.len(),
                );
                out.extend_from_slice(raw_chunk);
            }
            pos = cursor;
        }
    }

    let checksum = zstd_content_checksum(payload);
    out.extend_from_slice(&checksum.to_le_bytes());
    out
}

#[derive(Debug, Clone, Copy)]
struct ParsedZstdFrameHeader {
    content_size: Option<u64>,
    window_size: Option<u64>,
    has_checksum: bool,
}

fn decode_window_descriptor(wd: u8) -> Option<u64> {
    let exponent = u32::from(wd >> 3);
    let mantissa = u64::from(wd & 0x07);
    let window_log = 10_u32.saturating_add(exponent);
    let window_base = 1_u64.checked_shl(window_log)?;
    let window_add = (window_base >> 3).checked_mul(mantissa)?;
    window_base.checked_add(window_add)
}

fn inspect_zstd_frame_header(bytes: &[u8]) -> Result<ParsedZstdFrameHeader, ApiError> {
    if bytes.len() < 5 || bytes.get(0..4) != Some(&ZSTD_MAGIC) {
        return Err(ApiError::bad_request(
            "Invalid zstd frame: missing RFC 8878 magic header (0xFD2FB528)",
        ));
    }
    let fhd = bytes
        .get(4)
        .copied()
        .ok_or_else(|| ApiError::bad_request("Truncated zstd frame header descriptor"))?;
    if (fhd & FHD_RESERVED_BIT) != 0 {
        return Err(ApiError::bad_request(
            "Invalid zstd frame: reserved Frame_Header_Descriptor bit must be zero",
        ));
    }

    let fcs_flag = (fhd >> 6) & 0b11;
    let single_segment = (fhd & FHD_SINGLE_SEGMENT_BIT) != 0;
    let has_checksum = (fhd & FHD_CONTENT_CHECKSUM_BIT) != 0;
    let dict_id_flag = fhd & 0b11;

    let mut pos = 5usize;
    let window_size = if single_segment {
        None
    } else {
        let wd = bytes
            .get(pos)
            .copied()
            .ok_or_else(|| ApiError::bad_request("Truncated zstd window descriptor"))?;
        pos = pos.saturating_add(1);
        let ws = decode_window_descriptor(wd).ok_or_else(|| ApiError::PayloadTooLarge {
            message: "Zstandard frame window descriptor overflows u64".to_owned(),
        })?;
        Some(ws)
    };

    let dict_field_size = match dict_id_flag {
        0 => 0usize,
        1 => 1usize,
        2 => 2usize,
        _ => 4usize,
    };
    pos = pos.saturating_add(dict_field_size);
    if pos > bytes.len() {
        return Err(ApiError::bad_request("Truncated zstd dictionary ID field"));
    }

    let content_size = match fcs_flag {
        0 if !single_segment => None,
        0 => {
            let b0 = bytes
                .get(pos)
                .copied()
                .ok_or_else(|| ApiError::bad_request("Truncated 1-byte zstd Frame_Content_Size"))?;
            Some(u64::from(b0))
        }
        1 => {
            let s = bytes
                .get(pos..pos.saturating_add(2))
                .ok_or_else(|| ApiError::bad_request("Truncated 2-byte zstd Frame_Content_Size"))?;
            let &[b0, b1] = s else {
                return Err(ApiError::bad_request(
                    "Truncated 2-byte zstd Frame_Content_Size",
                ));
            };
            Some(u64::from(u16::from_le_bytes([b0, b1])).saturating_add(FCS_TWO_BYTE_OFFSET))
        }
        2 => {
            let s = bytes
                .get(pos..pos.saturating_add(4))
                .ok_or_else(|| ApiError::bad_request("Truncated 4-byte zstd Frame_Content_Size"))?;
            let &[b0, b1, b2, b3] = s else {
                return Err(ApiError::bad_request(
                    "Truncated 4-byte zstd Frame_Content_Size",
                ));
            };
            Some(u64::from(u32::from_le_bytes([b0, b1, b2, b3])))
        }
        _ => {
            let s = bytes
                .get(pos..pos.saturating_add(8))
                .ok_or_else(|| ApiError::bad_request("Truncated 8-byte zstd Frame_Content_Size"))?;
            let &[b0, b1, b2, b3, b4, b5, b6, b7] = s else {
                return Err(ApiError::bad_request(
                    "Truncated 8-byte zstd Frame_Content_Size",
                ));
            };
            Some(u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7]))
        }
    };

    Ok(ParsedZstdFrameHeader {
        content_size,
        window_size,
        has_checksum,
    })
}

fn read_u32_le(bytes: &[u8]) -> Option<u32> {
    let &[b0, b1, b2, b3] = bytes.get(0..4)? else {
        return None;
    };
    Some(u32::from_le_bytes([b0, b1, b2, b3]))
}

const fn is_ruzstd_size_limit_error(err: &FrameDecoderError) -> bool {
    matches!(
        err,
        FrameDecoderError::WindowSizeTooBig { .. }
            | FrameDecoderError::TargetTooSmall
            | FrameDecoderError::FailedToReadBlockHeader(BlockHeaderReadError::BlockSizeError(
                BlockSizeError::BlockSizeTooLarge { .. }
            ))
            | FrameDecoderError::FailedToReadBlockBody(
                DecodeBlockContentError::DecompressBlockError(
                    DecompressBlockError::DecompressedSizeTooLarge { .. }
                )
            )
    )
}

fn map_ruzstd_init_error(err: &FrameDecoderError, effective_limit: usize) -> ApiError {
    if is_ruzstd_size_limit_error(err) {
        ApiError::PayloadTooLarge {
            message: format!(
                "Zstandard frame window or target exceeds maximum allowed size ({effective_limit} bytes): {err}"
            ),
        }
    } else {
        ApiError::bad_request(format!("Invalid zstd frame header: {err}"))
    }
}

fn map_ruzstd_read_error(err: &std::io::Error, effective_limit: usize) -> ApiError {
    if let Some(frame_err) = err
        .get_ref()
        .and_then(|inner| inner.downcast_ref::<FrameDecoderError>())
        && is_ruzstd_size_limit_error(frame_err)
    {
        return ApiError::PayloadTooLarge {
            message: format!(
                "Decompressed zstd block exceeds maximum allowed size ({effective_limit} bytes): {frame_err}"
            ),
        };
    }
    ApiError::bad_request(format!("Corrupt zstd frame body: {err}"))
}

fn decode_single_zstd_frame(
    cursor: &mut &[u8],
    out: &mut Vec<u8>,
    effective_limit: usize,
) -> Result<(), ApiError> {
    let header = inspect_zstd_frame_header(cursor)?;
    let remaining_limit = effective_limit.saturating_sub(out.len());
    let remaining_limit_u64 = match u64::try_from(remaining_limit).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u64::MAX,
    };

    if let Some(declared_fcs) = header.content_size
        && declared_fcs > remaining_limit_u64
    {
        return Err(ApiError::PayloadTooLarge {
            message: format!(
                "Declared zstd Frame_Content_Size ({declared_fcs} bytes) exceeds maximum allowed size ({effective_limit} bytes)"
            ),
        });
    }
    if let Some(window_bytes) = header.window_size
        && window_bytes > MAX_ZSTD_WINDOW_BYTES
    {
        return Err(ApiError::PayloadTooLarge {
            message: format!(
                "Zstandard frame window size ({window_bytes} bytes) exceeds maximum allowed window ({MAX_ZSTD_WINDOW_BYTES} bytes)"
            ),
        });
    }

    let mut decoder =
        StreamingDecoder::new_with_max_window_size(&mut *cursor, MAX_ZSTD_WINDOW_BYTES)
            .map_err(|err| map_ruzstd_init_error(&err, effective_limit))?;
    let frame_start = out.len();
    let take_limit = remaining_limit_u64.saturating_add(1);
    let frame_bytes = std::io::Read::take(&mut decoder, take_limit)
        .read_to_end(out)
        .map_err(|err| map_ruzstd_read_error(&err, effective_limit))?;

    if frame_bytes > remaining_limit || out.len() > effective_limit {
        return Err(ApiError::PayloadTooLarge {
            message: format!(
                "Decompressed zstd payload exceeds maximum allowed size ({effective_limit} bytes)"
            ),
        });
    }
    if !decoder.decoder.is_finished() {
        return Err(ApiError::bad_request(
            "Truncated zstd frame: stream ended before final block or checksum",
        ));
    }

    let decoded_u64 = match u64::try_from(frame_bytes).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u64::MAX,
    };
    if let Some(declared_fcs) = header.content_size
        && decoded_u64 != declared_fcs
    {
        return Err(ApiError::bad_request(format!(
            "Zstandard Frame_Content_Size mismatch: header declared {declared_fcs} bytes, decoded {decoded_u64} bytes"
        )));
    }

    if header.has_checksum {
        let expected = decoder
            .decoder
            .get_checksum_from_data()
            .ok_or_else(|| ApiError::bad_request("Truncated zstd content checksum"))?;
        let frame_slice = out
            .get(frame_start..)
            .ok_or_else(|| ApiError::bad_request("Invalid decoded zstd frame slice"))?;
        let actual = zstd_content_checksum(frame_slice);
        if actual != expected {
            return Err(ApiError::bad_request(format!(
                "Zstandard content checksum mismatch: expected 0x{expected:08x}, computed 0x{actual:08x}"
            )));
        }
    }

    Ok(())
}

/// Decompress an RFC 8878 Zstandard (`Content-Encoding: zstd`) request body in pure Rust.
///
/// Supports `Raw_Block` (`0`), `RLE_Block` (`1`), and `Compressed_Block` (`2`), concatenated
/// multi-frame streams, skippable frames (`0x184D2A50..=0x184D2A5F`), and `XXH64` content
/// checksum verification under strict [`MAX_DECOMPRESSED_ZSTD_BYTES`] bounds.
///
/// # Errors
/// Returns [`ApiError::PayloadTooLarge`] (`413`) if the declared or decompressed payload exceeds
/// the byte cap, or [`ApiError::BadRequest`] (`400`) if framing, blocks, or checksums are corrupt.
pub fn decompress_zstd_payload(bytes: &[u8]) -> Result<Vec<u8>, ApiError> {
    decompress_zstd_payload_bounded(bytes, MAX_DECOMPRESSED_ZSTD_BYTES)
}

/// Decompress an RFC 8878 Zstandard (`Content-Encoding: zstd`) request body bounded by
/// `max_body_bytes.min(MAX_DECOMPRESSED_ZSTD_BYTES)` (`P1-2`).
///
/// # Errors
/// Returns [`ApiError::PayloadTooLarge`] (`413`) when declared or decompressed output exceeds the
/// effective limit, or [`ApiError::BadRequest`] (`400`) on malformed or corrupt Zstandard frames.
pub fn decompress_zstd_payload_bounded(
    bytes: &[u8],
    max_body_bytes: usize,
) -> Result<Vec<u8>, ApiError> {
    if bytes.is_empty() {
        return Err(ApiError::bad_request("Invalid zstd payload: empty body"));
    }
    let effective_limit = max_body_bytes.min(MAX_DECOMPRESSED_ZSTD_BYTES);
    let mut cursor = bytes;
    let mut out = Vec::new();

    while !cursor.is_empty() {
        let magic = read_u32_le(cursor).ok_or_else(|| {
            ApiError::bad_request("Truncated zstd stream: trailing bytes shorter than 4-byte magic")
        })?;
        if (ZSTD_SKIPPABLE_MAGIC_MIN..=ZSTD_SKIPPABLE_MAGIC_MAX).contains(&magic) {
            let len_slice = cursor
                .get(4..ZSTD_SKIPPABLE_HEADER_BYTES)
                .ok_or_else(|| ApiError::bad_request("Truncated zstd skippable frame header"))?;
            let skip_len_u32 = read_u32_le(len_slice)
                .ok_or_else(|| ApiError::bad_request("Truncated zstd skippable frame length"))?;
            let skip_len = usize::try_from(skip_len_u32).map_err(|err| {
                ApiError::bad_request(format!("Invalid zstd skippable frame length: {err}"))
            })?;
            let total_skip = ZSTD_SKIPPABLE_HEADER_BYTES
                .checked_add(skip_len)
                .ok_or_else(|| {
                    ApiError::bad_request("Zstandard skippable frame length overflow")
                })?;
            cursor = cursor
                .get(total_skip..)
                .ok_or_else(|| ApiError::bad_request("Truncated zstd skippable frame payload"))?;
            continue;
        }
        if magic != ZSTD_MAGIC_U32 {
            return Err(ApiError::bad_request(format!(
                "Invalid zstd frame magic 0x{magic:08X}: expected 0x{ZSTD_MAGIC_U32:08X}"
            )));
        }
        decode_single_zstd_frame(&mut cursor, &mut out, effective_limit)?;
    }

    Ok(out)
}

/// Asynchronously decompress a Zstandard (`Content-Encoding: zstd`) request body in pure Rust (`BUG-04`, `P1-2`).
///
/// # Errors
/// Returns [`ApiError`] if the payload is malformed or corrupt, exceeds `max_body_bytes`, or
/// background worker joining fails.
#[cfg(not(target_arch = "wasm32"))]
pub async fn decompress_zstd_payload_async(
    bytes: axum::body::Bytes,
    max_body_bytes: usize,
) -> Result<Vec<u8>, ApiError> {
    tokio::task::spawn_blocking(move || decompress_zstd_payload_bounded(&bytes, max_body_bytes))
        .await
        .map_err(|join_err| {
            ApiError::internal(
                format!("zstd decompression worker panicked or aborted: {join_err}"),
                crate::names::ERROR_TYPE_SERVER,
            )
        })?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_decompress_zstd_payload_rejects_oversized_rle_bomb() {
        /// `Window_Descriptor` encoding a 128 KiB window (`exponent = 7` -> `2^(10+7) = 131_072` B),
        /// valid for RFC 8878 §3.1.1.2.4 128 KiB `RLE_Block` headers (`max = min(window, 128 KiB)`).
        const WINDOW_DESC_128_KIB: u8 = 0x38;
        // Valid 128 KiB RFC 8878 RLE blocks repeated 129 times (16.125 MiB > 16 MiB cap).
        let mut frame = Vec::new();
        frame.extend_from_slice(&ZSTD_MAGIC);
        frame.push(0x00); // fcs_flag = 0, single_segment = 0 (unknown FCS)
        frame.push(WINDOW_DESC_128_KIB);
        let chunk_size = u32::try_from(ZSTD_MAX_BLOCK_BYTES).expect("128 KiB fits u32");
        for idx in 0..129_u32 {
            let is_last = u32::from(idx == 128);
            let bh = is_last | (ZSTD_BLOCK_TYPE_RLE << 1) | (chunk_size << 3);
            let [b0, b1, b2, _] = bh.to_le_bytes();
            frame.extend_from_slice(&[b0, b1, b2, b'A']);
        }
        let err = decompress_zstd_payload(&frame)
            .expect_err("Oversized RLE_Block zstd bomb must be rejected before exhausting memory");
        assert!(
            matches!(err, ApiError::PayloadTooLarge { .. }),
            "expected PayloadTooLarge (413), got {err:?}"
        );
    }

    #[test]
    fn test_encode_zstd_frame_rle_checksum_and_64bit_fcs_header() {
        // Mixed heterogeneous + uniform run payload exercises Raw_Block + RLE_Block + XXH64 checksum.
        let mut payload = Vec::from(&b"{\"input\":\""[..]);
        payload.extend(std::iter::repeat_n(b'x', 4096));
        payload.extend_from_slice(b"\"}");

        let encoded = encode_zstd_frame(&payload);
        assert!(
            encoded.len() < 128,
            "RLE compression must shrink 4 KiB uniform run; got {} bytes",
            encoded.len()
        );
        let decoded = decompress_zstd_payload(&encoded).expect("decode valid RLE+Raw frame");
        assert_eq!(decoded, payload);

        // Flipping a single checksum bit must fail decode loudly.
        let mut corrupted = encoded;
        if let Some(last) = corrupted.last_mut() {
            *last ^= 0x01;
        }
        let cksum_err = decompress_zstd_payload(&corrupted)
            .expect_err("corrupted content checksum must be rejected");
        assert!(matches!(cksum_err, ApiError::BadRequest { .. }));

        // Verify > u32::MAX content size writes 8-byte FCS header and rejects upfront with 413.
        let huge_len = u64::from(u32::MAX) + 42;
        let mut huge_hdr = Vec::new();
        write_zstd_frame_header(&mut huge_hdr, huge_len, true);
        assert_eq!(huge_hdr.len(), 13, "4B magic + 1B FHD + 8B FCS");
        let parsed = inspect_zstd_frame_header(&huge_hdr).expect("parse 64-bit FCS header");
        assert_eq!(parsed.content_size, Some(huge_len));
        assert!(parsed.has_checksum);
        let huge_err = decompress_zstd_payload_bounded(&huge_hdr, 1024)
            .expect_err("oversize 64-bit FCS must fail upfront before allocating");
        assert!(matches!(huge_err, ApiError::PayloadTooLarge { .. }));
    }
}
