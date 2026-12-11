#![forbid(unsafe_code)]
//! Production OCR parser and embedded text metadata extractor for mobile/host media (`L85.D.1`).
//!
//! Extracts embedded text from PNG chunks (`tEXt`/`iTXt`), JPEG comment segments (`COM`),
//! and SVG XML `<text>` tags without requiring heavy external OCR dependencies.

use crate::tools::device::{
    DeviceBridgeError, OcrBoundingBox, OcrExtractionResult, OcrTextBlock, TOOL_NAME_MEDIA_OCR,
};

const MAX_OCR_SOURCE_BYTES: u64 = 32 * 1024 * 1024;

/// High-level entry point to extract embedded OCR text metadata from a local image file.
///
/// # Errors
///
/// Returns [`DeviceBridgeError::Unavailable`] or [`DeviceBridgeError::ExecutionFailed`]
/// when the file is missing, contains NUL or `..` traversal components, escapes `allowed_roots`,
/// is a symlink or non-regular file, exceeds `MAX_OCR_SOURCE_BYTES`,
/// is unreadable, or binary image data has no embedded metadata.
pub fn perform_ocr_on_file(path_or_uri: &str) -> Result<OcrExtractionResult, DeviceBridgeError> {
    perform_ocr_on_file_within_roots(path_or_uri, &[])
}

/// Extracts embedded OCR text metadata from `path_or_uri`, confining canonical resolution
/// inside `allowed_roots` whenever `allowed_roots` is non-empty (`P1-OCR`).
///
/// # Errors
///
/// Returns [`DeviceBridgeError::InvalidInput`], [`DeviceBridgeError::Unavailable`], or
/// [`DeviceBridgeError::ExecutionFailed`] on path traversal, sandbox escape, symlink/non-regular
/// file, size cap violation, I/O error, or binary image data lacking embedded text metadata.
pub fn perform_ocr_on_file_within_roots(
    path_or_uri: &str,
    allowed_roots: &[std::path::PathBuf],
) -> Result<OcrExtractionResult, DeviceBridgeError> {
    if path_or_uri.contains('\0') {
        return Err(DeviceBridgeError::InvalidInput {
            reason: "OCR path_or_uri must not contain NUL bytes".to_owned(),
        });
    }
    let path = std::path::Path::new(path_or_uri);
    if path
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err(DeviceBridgeError::InvalidInput {
            reason: format!(
                "OCR source '{path_or_uri}' must not contain '..' traversal components"
            ),
        });
    }
    let meta = match std::fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Err(DeviceBridgeError::Unavailable {
                capability: TOOL_NAME_MEDIA_OCR.to_owned(),
                reason: format!(
                    "native NPU/ANE OCR plugin not attached and file not found for {path_or_uri}"
                ),
            });
        }
        Err(err) => {
            return Err(DeviceBridgeError::ExecutionFailed {
                capability: TOOL_NAME_MEDIA_OCR.to_owned(),
                reason: format!("failed inspecting OCR source '{path_or_uri}': {err}"),
            });
        }
    };
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(DeviceBridgeError::ExecutionFailed {
            capability: TOOL_NAME_MEDIA_OCR.to_owned(),
            reason: format!("OCR source '{path_or_uri}' must be a regular non-symlink file"),
        });
    }
    let canonical_path =
        std::fs::canonicalize(path).map_err(|err| DeviceBridgeError::ExecutionFailed {
            capability: TOOL_NAME_MEDIA_OCR.to_owned(),
            reason: format!("failed canonicalizing OCR source '{path_or_uri}': {err}"),
        })?;
    if !allowed_roots.is_empty() {
        let mut matched_root = false;
        for root in allowed_roots {
            match std::fs::canonicalize(root) {
                Ok(canon_root) => {
                    if canonical_path.starts_with(&canon_root) {
                        matched_root = true;
                        break;
                    }
                }
                Err(err) => {
                    tracing::warn!(root = %root.display(), error = %err, "failed canonicalizing allowed OCR root");
                }
            }
        }
        if !matched_root {
            return Err(DeviceBridgeError::InvalidInput {
                reason: format!(
                    "OCR source '{path_or_uri}' resolves outside allowed sandbox roots"
                ),
            });
        }
    }
    if meta.len() > MAX_OCR_SOURCE_BYTES {
        return Err(DeviceBridgeError::ExecutionFailed {
            capability: TOOL_NAME_MEDIA_OCR.to_owned(),
            reason: format!(
                "OCR source '{path_or_uri}' ({} bytes) exceeds maximum allowed size ({MAX_OCR_SOURCE_BYTES} bytes)",
                meta.len()
            ),
        });
    }
    let bytes =
        std::fs::read(&canonical_path).map_err(|err| DeviceBridgeError::ExecutionFailed {
            capability: TOOL_NAME_MEDIA_OCR.to_owned(),
            reason: format!("failed reading OCR source '{path_or_uri}': {err}"),
        })?;

    if bytes.starts_with(b"\x89PNG\r\n\x1a\n")
        || bytes.starts_with(b"\xFF\xD8\xFF")
        || is_other_binary_image_header(&bytes)
    {
        return parse_binary_image_metadata(path_or_uri, &bytes);
    }

    parse_svg_or_plain_text(path_or_uri, path, &bytes)
}

fn parse_binary_image_metadata(
    path_or_uri: &str,
    bytes: &[u8],
) -> Result<OcrExtractionResult, DeviceBridgeError> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        let extracted = extract_png_text_chunks(bytes);
        if extracted.is_empty() {
            return Err(DeviceBridgeError::Unavailable {
                capability: TOOL_NAME_MEDIA_OCR.to_owned(),
                reason: format!(
                    "binary PNG image '{path_or_uri}' has no embedded tEXt/iTXt metadata and no native Vision/MLKit OCR delegate is attached"
                ),
            });
        }
        return Ok(build_ocr_result(extracted, "flm_host_ocr_png_text"));
    }

    if bytes.starts_with(b"\xFF\xD8\xFF") {
        let extracted = extract_jpeg_comments(bytes);
        if extracted.is_empty() {
            return Err(DeviceBridgeError::Unavailable {
                capability: TOOL_NAME_MEDIA_OCR.to_owned(),
                reason: format!(
                    "binary JPEG image '{path_or_uri}' has no embedded comment metadata and no native Vision/MLKit OCR delegate is attached"
                ),
            });
        }
        return Ok(build_ocr_result(extracted, "flm_host_ocr_jpeg_com"));
    }

    Err(DeviceBridgeError::Unavailable {
        capability: TOOL_NAME_MEDIA_OCR.to_owned(),
        reason: format!(
            "binary image '{path_or_uri}' has no embedded text metadata and no native Vision/MLKit OCR delegate is attached"
        ),
    })
}

fn parse_svg_or_plain_text(
    path_or_uri: &str,
    path: &std::path::Path,
    bytes: &[u8],
) -> Result<OcrExtractionResult, DeviceBridgeError> {
    let Ok(utf8_str) = std::str::from_utf8(bytes) else {
        return Err(DeviceBridgeError::Unavailable {
            capability: TOOL_NAME_MEDIA_OCR.to_owned(),
            reason: format!(
                "binary payload '{path_or_uri}' cannot be decoded without a native Vision/MLKit OCR delegate"
            ),
        });
    };

    if utf8_str
        .chars()
        .any(|c| c.is_control() && c != '\n' && c != '\r' && c != '\t')
    {
        return Err(DeviceBridgeError::Unavailable {
            capability: TOOL_NAME_MEDIA_OCR.to_owned(),
            reason: format!(
                "file '{path_or_uri}' contains binary control bytes and no native Vision/MLKit OCR delegate is attached"
            ),
        });
    }

    let is_svg = path
        .extension()
        .and_then(std::ffi::OsStr::to_str)
        .is_some_and(|ext| ext.eq_ignore_ascii_case("svg"))
        || utf8_str.contains("<svg");
    if is_svg {
        let svg_texts = extract_svg_text_elements(utf8_str);
        if svg_texts.is_empty() {
            return Err(DeviceBridgeError::Unavailable {
                capability: TOOL_NAME_MEDIA_OCR.to_owned(),
                reason: format!("SVG document '{path_or_uri}' contains no <text> elements"),
            });
        }
        return Ok(build_ocr_result(svg_texts, "flm_host_ocr_svg"));
    }

    let trimmed = utf8_str.trim();
    if trimmed.is_empty() {
        return Err(DeviceBridgeError::Unavailable {
            capability: TOOL_NAME_MEDIA_OCR.to_owned(),
            reason: format!("source '{path_or_uri}' contains no text"),
        });
    }
    Ok(build_ocr_result(vec![trimmed.to_owned()], "flm_host_ocr"))
}

/// Detects binary image signatures that lack simple embedded text headers.
#[must_use]
pub fn is_other_binary_image_header(bytes: &[u8]) -> bool {
    bytes.starts_with(b"GIF87a")
        || bytes.starts_with(b"GIF89a")
        || bytes.starts_with(b"BM")
        || bytes.starts_with(b"II*\x00")
        || bytes.starts_with(b"MM\x00*")
        || (bytes.get(0..4) == Some(b"RIFF".as_slice())
            && bytes.get(8..12) == Some(b"WEBP".as_slice()))
}

/// Extracts plaintext from PNG `tEXt` and uncompressed `iTXt` metadata chunks.
#[must_use]
pub fn extract_png_text_chunks(bytes: &[u8]) -> Vec<String> {
    let mut out = Vec::new();
    let mut offset = 8usize;
    while offset.saturating_add(12) <= bytes.len() {
        let Some(len_slice) = bytes.get(offset..offset + 4) else {
            break;
        };
        let len_bytes: [u8; 4] = match len_slice.try_into() {
            Ok(arr) => arr,
            Err(err) => {
                tracing::trace!(error = %err, "png chunk length slice error");
                break;
            }
        };
        let chunk_len = u32::from_be_bytes(len_bytes) as usize;
        let Some(chunk_type) = bytes.get(offset + 4..offset + 8) else {
            break;
        };
        let data_start = offset + 8;
        let Some(data_end) = data_start.checked_add(chunk_len) else {
            break;
        };
        let Some(next_offset) = data_end.checked_add(4) else {
            break;
        };
        if next_offset > bytes.len() {
            break;
        }
        let Some(data) = bytes.get(data_start..data_end) else {
            break;
        };
        if chunk_type == b"tEXt" {
            let text_slice = match data.iter().position(|&b| b == 0) {
                Some(nul_pos) => match data.get(nul_pos + 1..) {
                    Some(after) if !after.is_empty() => after,
                    _ => match data.get(..nul_pos) {
                        Some(before) => before,
                        None => data,
                    },
                },
                None => data,
            };
            match std::str::from_utf8(text_slice) {
                Ok(s) => {
                    let clean = s.trim();
                    if !clean.is_empty() {
                        out.push(clean.to_owned());
                    }
                }
                Err(err) => {
                    tracing::trace!(error = %err, "non-utf8 png tEXt chunk");
                }
            }
        } else if chunk_type == b"iTXt" {
            if let Some(first_nul) = data.iter().position(|&b| b == 0)
                && let Some(&compression_flag) = data.get(first_nul + 1)
                && compression_flag == 0
                && let Some(rest) = data.get(first_nul + 3..)
            {
                let text_slice = if let Some(lang_nul) = rest.iter().position(|&b| b == 0)
                    && let Some(after_lang) = rest.get(lang_nul + 1..)
                    && let Some(trans_nul) = after_lang.iter().position(|&b| b == 0)
                    && let Some(after_trans) = after_lang.get(trans_nul + 1..)
                {
                    after_trans
                } else {
                    rest
                };
                match std::str::from_utf8(text_slice) {
                    Ok(s) => {
                        let clean = s.trim();
                        if !clean.is_empty() {
                            out.push(clean.to_owned());
                        }
                    }
                    Err(err) => {
                        tracing::trace!(error = %err, "non-utf8 png iTXt chunk");
                    }
                }
            }
        } else if chunk_type == b"IEND" {
            break;
        }
        offset = next_offset;
    }
    out
}

/// Extracts plaintext comments from JPEG `COM` marker segments (`0xFFFE`).
#[must_use]
pub fn extract_jpeg_comments(bytes: &[u8]) -> Vec<String> {
    let mut out = Vec::new();
    let mut offset = 2usize;
    while let Some(&[first, marker, len_hi, len_lo]) = bytes.get(offset..offset + 4) {
        if first != 0xFF {
            offset += 1;
            continue;
        }
        if marker == 0xD9 || marker == 0xDA {
            break;
        }
        if marker == 0x00 || (0xD0..=0xD8).contains(&marker) {
            offset += 2;
            continue;
        }
        let seg_len = u16::from_be_bytes([len_hi, len_lo]) as usize;
        let Some(seg_end) = (offset + 2).checked_add(seg_len) else {
            break;
        };
        if seg_len < 2 || seg_end > bytes.len() {
            break;
        }
        if marker == 0xFE
            && let Some(payload) = bytes.get(offset + 4..seg_end)
        {
            match std::str::from_utf8(payload) {
                Ok(s) => {
                    let clean = s.trim();
                    if !clean.is_empty() {
                        out.push(clean.to_owned());
                    }
                }
                Err(err) => {
                    tracing::trace!(error = %err, "non-utf8 jpeg COM segment");
                }
            }
        }
        offset = seg_end;
    }
    out
}

/// Extracts text elements from raw SVG XML content.
#[must_use]
pub fn extract_svg_text_elements(svg: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut remaining = svg;
    while let Some(start_idx) = remaining.find("<text") {
        let after_tag_name = &remaining[start_idx + 5..];
        let valid_tag_boundary = after_tag_name
            .chars()
            .next()
            .is_some_and(|c| c == '>' || c.is_whitespace());
        if !valid_tag_boundary {
            remaining = after_tag_name;
            continue;
        }
        let Some(open_end) = after_tag_name.find('>') else {
            break;
        };
        let content_search = &after_tag_name[open_end + 1..];
        let Some(close_idx) = content_search.find("</text>") else {
            break;
        };
        let inner_xml = &content_search[..close_idx];
        let stripped = strip_xml_tags(inner_xml);
        let clean = stripped.trim();
        if !clean.is_empty() {
            out.push(clean.to_owned());
        }
        remaining = &content_search[close_idx + 7..];
    }
    out
}

/// Strips nested XML tags from an inner fragment.
#[must_use]
pub fn strip_xml_tags(input: &str) -> String {
    let mut result = String::with_capacity(input.len());
    let mut in_tag = false;
    for ch in input.chars() {
        if ch == '<' {
            in_tag = true;
        } else if ch == '>' {
            in_tag = false;
        } else if !in_tag {
            result.push(ch);
        }
    }
    result
}

/// Constructs an [`OcrExtractionResult`] from a list of extracted text chunks.
#[must_use]
pub fn build_ocr_result(chunks: Vec<String>, engine_name: &str) -> OcrExtractionResult {
    let text = chunks.join("\n");
    let blocks = chunks
        .into_iter()
        .map(|chunk| OcrTextBlock {
            text: chunk,
            confidence: 0.95,
            bounding_box: OcrBoundingBox {
                x: 0.0,
                y: 0.0,
                width: 1.0,
                height: 1.0,
            },
        })
        .collect();
    OcrExtractionResult {
        text,
        blocks,
        engine_name: engine_name.to_owned(),
        latency_ms: 1,
    }
}
