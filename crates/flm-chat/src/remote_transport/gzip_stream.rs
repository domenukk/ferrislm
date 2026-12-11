#![forbid(unsafe_code)]
//! Bounded, zip-bomb-proof, multi-member RFC 1952 streaming `flate2` gzip decompression,
//! CGNAT socket keepalive constants, and SSRF-hardened `DELETE /v1/chat/completions/{id}` abort helper.

use std::{
    io::{Error as IoError, ErrorKind},
    time::Duration,
};

use flate2::{Crc, Decompress, FlushDecompress, Status};

/// Canonical `Accept-Encoding` header value sent on SSE and JSON HTTP requests.
pub const ACCEPT_ENCODING_GZIP_IDENTITY: &str = "gzip, identity";

/// Idle connection pool timeout (`25 s`) staying safely under `30–60 s` mobile CGNAT NAT table expiry.
pub const MOBILE_CGNAT_POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(25);

/// TCP keepalive probe interval (`15 s`) keeping cellular sockets warm across long prefill/tool gaps.
pub const MOBILE_CGNAT_TCP_KEEPALIVE: Duration = Duration::from_secs(15);

/// Bounded timeout (`3 s`) for best-effort `DELETE /v1/chat/completions/{id}` abort notifications.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const FLM_SERVE_ABORT_DELETE_TIMEOUT: Duration = Duration::from_secs(3);

/// Default maximum decompressed bytes emitted by a single `push_compressed` step (`2 MiB`, `< 4 MiB` peak RAM).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const DEFAULT_MAX_GZIP_CHUNK_DECOMPRESSED_BYTES: usize = 2 * 1024 * 1024;

/// Default maximum total decompressed bytes across an entire gzip SSE stream (`32 MiB`).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const DEFAULT_MAX_GZIP_TOTAL_DECOMPRESSED_BYTES: usize = 32 * 1024 * 1024;

/// Maximum decompressed bytes read from non-2xx HTTP error response bodies (`256 KiB`).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const MAX_REMOTE_ERROR_BODY_BYTES: usize = 256 * 1024;

/// Maximum wall-clock timeout for reading non-2xx HTTP error response bodies (`5 s`).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const REMOTE_ERROR_BODY_TIMEOUT: Duration = Duration::from_secs(5);

const GZIP_SCRATCH_CHUNK_BYTES: usize = 16 * 1024;
const MAX_GZIP_HEADER_BYTES: usize = 64 * 1024;
const GZIP_FIXED_HEADER_LEN: usize = 10;
const GZIP_TRAILER_LEN: usize = 8;
const GZIP_MAGIC_0: u8 = 0x1f;
const GZIP_MAGIC_1: u8 = 0x8b;
const GZIP_CM_DEFLATE: u8 = 0x08;
const GZIP_FLG_FHCRC: u8 = 0x02;
const GZIP_FLG_FEXTRA: u8 = 0x04;
const GZIP_FLG_FNAME: u8 = 0x08;
const GZIP_FLG_FCOMMENT: u8 = 0x10;
const GZIP_FLG_RESERVED_MASK: u8 = 0b1110_0000;

enum GzipMemberState {
    Header {
        buf: Vec<u8>,
    },
    Deflate {
        decompress: Box<Decompress>,
        crc: Crc,
    },
    Trailer {
        buf: [u8; GZIP_TRAILER_LEN],
        filled: usize,
        expected_crc: u32,
        expected_isize: u32,
    },
}

fn parse_gzip_header_len(buf: &[u8]) -> Result<Option<usize>, IoError> {
    if let Some(&b0) = buf.first()
        && b0 != GZIP_MAGIC_0
    {
        return Err(IoError::new(
            ErrorKind::InvalidData,
            "invalid gzip magic byte 0",
        ));
    }
    if let Some(&b1) = buf.get(1)
        && b1 != GZIP_MAGIC_1
    {
        return Err(IoError::new(
            ErrorKind::InvalidData,
            "invalid gzip magic byte 1",
        ));
    }
    if buf.len() < GZIP_FIXED_HEADER_LEN {
        return Ok(None);
    }
    let &[_, _, cm, flg, ..] = buf else {
        return Ok(None);
    };
    if cm != GZIP_CM_DEFLATE {
        return Err(IoError::new(
            ErrorKind::InvalidData,
            format!("unsupported gzip compression method {cm}"),
        ));
    }
    if flg & GZIP_FLG_RESERVED_MASK != 0 {
        return Err(IoError::new(
            ErrorKind::InvalidData,
            "reserved gzip header flags are set",
        ));
    }
    let mut pos = GZIP_FIXED_HEADER_LEN;
    if flg & GZIP_FLG_FEXTRA != 0 {
        let Some(&[x0, x1, ..]) = buf.get(pos..) else {
            return Ok(None);
        };
        let xlen = usize::from(u16::from_le_bytes([x0, x1]));
        let after_extra = pos.saturating_add(2).saturating_add(xlen);
        if buf.len() < after_extra {
            return Ok(None);
        }
        pos = after_extra;
    }
    if flg & GZIP_FLG_FNAME != 0 {
        let Some(rel_nul) = buf.get(pos..).and_then(|s| s.iter().position(|&b| b == 0)) else {
            return Ok(None);
        };
        pos = pos.saturating_add(rel_nul).saturating_add(1);
    }
    if flg & GZIP_FLG_FCOMMENT != 0 {
        let Some(rel_nul) = buf.get(pos..).and_then(|s| s.iter().position(|&b| b == 0)) else {
            return Ok(None);
        };
        pos = pos.saturating_add(rel_nul).saturating_add(1);
    }
    if flg & GZIP_FLG_FHCRC != 0 {
        let Some(&[c0, c1, ..]) = buf.get(pos..) else {
            return Ok(None);
        };
        let expected_crc16 = u16::from_le_bytes([c0, c1]);
        let mut hdr_crc = Crc::new();
        if let Some(hdr_prefix) = buf.get(..pos) {
            hdr_crc.update(hdr_prefix);
        }
        let actual_crc16 = (hdr_crc.sum() & 0xffff) as u16;
        if actual_crc16 != expected_crc16 {
            return Err(IoError::new(
                ErrorKind::InvalidData,
                "gzip header FHCRC16 mismatch",
            ));
        }
        pos = pos.saturating_add(2);
    }
    Ok(Some(pos))
}

fn append_bounded_slice(
    out: &mut Vec<u8>,
    slice: &[u8],
    max_chunk_bytes: usize,
    total_decompressed: &mut usize,
    max_total_bytes: usize,
) -> Result<(), IoError> {
    if slice.is_empty() {
        return Ok(());
    }
    let next_chunk_len = out.len().saturating_add(slice.len());
    if next_chunk_len > max_chunk_bytes {
        return Err(IoError::new(
            ErrorKind::InvalidData,
            format!(
                "gzip chunk decompressed output ({next_chunk_len} bytes) exceeded {max_chunk_bytes} byte limit"
            ),
        ));
    }
    let next_total_len = total_decompressed.saturating_add(slice.len());
    if next_total_len > max_total_bytes {
        return Err(IoError::new(
            ErrorKind::InvalidData,
            format!(
                "gzip stream total decompressed output ({next_total_len} bytes) exceeded {max_total_bytes} byte limit"
            ),
        ));
    }
    if out.capacity().saturating_sub(out.len()) < slice.len() {
        let cap_ceiling = max_chunk_bytes.min(
            max_total_bytes
                .saturating_sub(*total_decompressed)
                .saturating_add(out.len()),
        );
        let desired = next_chunk_len
            .max(out.capacity().saturating_mul(2))
            .min(cap_ceiling);
        out.reserve_exact(desired.saturating_sub(out.len()));
    }
    out.extend_from_slice(slice);
    *total_decompressed = next_total_len;
    Ok(())
}

/// Incremental, zip-bomb-proof, multi-member RFC 1952 streaming gzip decompressor.
pub(crate) struct StreamingGzipDecoder {
    state: GzipMemberState,
    completed_members: usize,
    total_decompressed_bytes: usize,
    max_chunk_decompressed_bytes: usize,
    max_total_decompressed_bytes: usize,
}

impl std::fmt::Debug for StreamingGzipDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamingGzipDecoder")
            .field("completed_members", &self.completed_members)
            .field("total_decompressed_bytes", &self.total_decompressed_bytes)
            .finish_non_exhaustive()
    }
}

impl StreamingGzipDecoder {
    /// Creates a new bounded streaming gzip decoder (`2 MiB` per chunk, `32 MiB` total stream ceiling).
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::with_limits(
            DEFAULT_MAX_GZIP_CHUNK_DECOMPRESSED_BYTES,
            DEFAULT_MAX_GZIP_TOTAL_DECOMPRESSED_BYTES,
        )
    }

    /// Creates a bounded streaming gzip decoder with explicit per-chunk and total decompressed byte caps.
    #[must_use]
    pub(crate) fn with_limits(
        max_chunk_decompressed_bytes: usize,
        max_total_decompressed_bytes: usize,
    ) -> Self {
        Self {
            state: GzipMemberState::Header { buf: Vec::new() },
            completed_members: 0,
            total_decompressed_bytes: 0,
            max_chunk_decompressed_bytes: max_chunk_decompressed_bytes.max(1),
            max_total_decompressed_bytes: max_total_decompressed_bytes.max(1),
        }
    }

    /// Feeds a compressed byte chunk and drains newly decompressed bytes, enforcing hard caps before allocation.
    pub(crate) fn push_compressed(&mut self, mut chunk: &[u8]) -> Result<Vec<u8>, IoError> {
        let mut out = Vec::new();
        let mut scratch = [0u8; GZIP_SCRATCH_CHUNK_BYTES];

        'outer: while !chunk.is_empty() {
            match &mut self.state {
                GzipMemberState::Header { buf } => {
                    let prev_len = buf.len();
                    let max_copy = MAX_GZIP_HEADER_BYTES
                        .saturating_add(1)
                        .saturating_sub(prev_len)
                        .min(chunk.len());
                    if let Some(prefix) = chunk.get(..max_copy) {
                        buf.extend_from_slice(prefix);
                    }
                    if let Some(hdr_len) = parse_gzip_header_len(buf)? {
                        let consumed_from_chunk = hdr_len.saturating_sub(prev_len);
                        chunk = chunk.get(consumed_from_chunk..).unwrap_or(&[]);
                        self.state = GzipMemberState::Deflate {
                            decompress: Box::new(Decompress::new(false)),
                            crc: Crc::new(),
                        };
                    } else {
                        if buf.len() > MAX_GZIP_HEADER_BYTES {
                            return Err(IoError::new(
                                ErrorKind::InvalidData,
                                "gzip header exceeded maximum 64 KiB limit",
                            ));
                        }
                        break 'outer;
                    }
                }
                GzipMemberState::Deflate { decompress, crc } => loop {
                    let before_in = decompress.total_in();
                    let before_out = decompress.total_out();
                    let status = decompress
                        .decompress(chunk, &mut scratch, FlushDecompress::None)
                        .map_err(|err| {
                            IoError::new(
                                ErrorKind::InvalidData,
                                format!("gzip deflate decode failed: {err}"),
                            )
                        })?;
                    let consumed = usize::try_from(decompress.total_in().saturating_sub(before_in))
                        .unwrap_or(chunk.len());
                    let produced =
                        usize::try_from(decompress.total_out().saturating_sub(before_out))
                            .unwrap_or(scratch.len());
                    chunk = chunk.get(consumed..).unwrap_or(&[]);

                    if produced > 0
                        && let Some(plain_slice) = scratch.get(..produced)
                    {
                        append_bounded_slice(
                            &mut out,
                            plain_slice,
                            self.max_chunk_decompressed_bytes,
                            &mut self.total_decompressed_bytes,
                            self.max_total_decompressed_bytes,
                        )?;
                        crc.update(plain_slice);
                    }

                    match status {
                        Status::StreamEnd => {
                            let expected_crc = crc.sum();
                            let expected_isize = crc.amount();
                            self.state = GzipMemberState::Trailer {
                                buf: [0u8; GZIP_TRAILER_LEN],
                                filled: 0,
                                expected_crc,
                                expected_isize,
                            };
                            break;
                        }
                        Status::Ok | Status::BufError => {
                            if (consumed == 0 && produced == 0)
                                || (chunk.is_empty() && produced < GZIP_SCRATCH_CHUNK_BYTES)
                            {
                                break 'outer;
                            }
                        }
                    }
                },
                GzipMemberState::Trailer {
                    buf,
                    filled,
                    expected_crc,
                    expected_isize,
                } => {
                    let need = GZIP_TRAILER_LEN.saturating_sub(*filled);
                    let take_n = need.min(chunk.len());
                    if let (Some(dst), Some(src)) =
                        (buf.get_mut(*filled..*filled + take_n), chunk.get(..take_n))
                    {
                        dst.copy_from_slice(src);
                    }
                    *filled += take_n;
                    chunk = chunk.get(take_n..).unwrap_or(&[]);
                    if *filled == GZIP_TRAILER_LEN {
                        let actual_crc = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
                        let actual_isize = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
                        if actual_crc != *expected_crc || actual_isize != *expected_isize {
                            return Err(IoError::new(
                                ErrorKind::InvalidData,
                                "gzip member trailer CRC32 or ISIZE mismatch",
                            ));
                        }
                        self.completed_members = self.completed_members.saturating_add(1);
                        self.state = GzipMemberState::Header { buf: Vec::new() };
                    }
                }
            }
        }

        Ok(out)
    }

    /// Finalizes the gzip stream at EOF, ensuring no partial member or unverified trailer remains.
    pub(crate) fn finish(self) -> Result<Vec<u8>, IoError> {
        match self.state {
            GzipMemberState::Header { buf } if buf.is_empty() && self.completed_members > 0 => {
                Ok(Vec::new())
            }
            _ => Err(IoError::new(
                ErrorKind::UnexpectedEof,
                "unexpected EOF in incomplete gzip stream",
            )),
        }
    }
}

/// Returns `true` when `content_encoding` indicates `gzip` (`x-gzip` or `gzip`).
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub(crate) fn is_gzip_content_encoding(content_encoding: Option<&str>) -> bool {
    content_encoding.is_some_and(|enc| {
        enc.split(',').any(|tok| {
            let t = tok.trim();
            t.eq_ignore_ascii_case("gzip") || t.eq_ignore_ascii_case("x-gzip")
        })
    })
}

/// Decompresses an in-memory HTTP body buffer up to `max_bytes` if `is_gzip` is `true`, returning UTF-8 text.
///
/// # Errors
/// Returns an error string if the decompressed payload exceeds `max_bytes`, fails CRC32/deflate, or is invalid UTF-8.
pub fn decode_possibly_gzipped_utf8_bounded(
    raw_bytes: &[u8],
    is_gzip: bool,
    max_bytes: usize,
) -> Result<String, String> {
    let plain = if is_gzip {
        let mut dec = StreamingGzipDecoder::with_limits(max_bytes, max_bytes);
        let mut out = dec
            .push_compressed(raw_bytes)
            .map_err(|err| format!("gzip decompression failed: {err}"))?;
        let tail = dec
            .finish()
            .map_err(|err| format!("gzip trailer verification failed: {err}"))?;
        out.extend_from_slice(&tail);
        out
    } else {
        if raw_bytes.len() > max_bytes {
            return Err(format!(
                "response body ({} bytes) exceeded {max_bytes} byte limit",
                raw_bytes.len()
            ));
        }
        raw_bytes.to_vec()
    };
    String::from_utf8(plain).map_err(|err| format!("response body is not valid UTF-8: {err}"))
}

/// Reads an HTTP `reqwest::Response` stream chunk-by-chunk under `timeout`, enforcing `max_bytes`
/// on both compressed and decompressed bytes before allocation.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) async fn read_bounded_response_utf8(
    response: reqwest::Response,
    is_gzip: bool,
    max_bytes: usize,
    timeout: Duration,
) -> Result<String, String> {
    use futures::StreamExt as _;

    if !is_gzip
        && let Some(content_len) = response.content_length()
        && content_len > max_bytes as u64
    {
        return Err(format!(
            "HTTP response Content-Length {content_len} exceeds {max_bytes} byte limit"
        ));
    }

    let read_fut = async move {
        let mut stream = response.bytes_stream();
        if is_gzip {
            let mut dec = StreamingGzipDecoder::with_limits(max_bytes, max_bytes);
            let mut out = Vec::new();
            while let Some(chunk_res) = stream.next().await {
                let chunk = chunk_res.map_err(|err| format!("HTTP body stream error: {err}"))?;
                let plain = dec
                    .push_compressed(&chunk)
                    .map_err(|err| format!("gzip decompression failed: {err}"))?;
                if out.len().saturating_add(plain.len()) > max_bytes {
                    return Err(format!(
                        "decompressed HTTP body exceeded {max_bytes} byte limit"
                    ));
                }
                out.extend_from_slice(&plain);
            }
            let tail = dec
                .finish()
                .map_err(|err| format!("gzip trailer verification failed: {err}"))?;
            if out.len().saturating_add(tail.len()) > max_bytes {
                return Err(format!(
                    "decompressed HTTP body exceeded {max_bytes} byte limit"
                ));
            }
            out.extend_from_slice(&tail);
            String::from_utf8(out).map_err(|err| format!("response body is not valid UTF-8: {err}"))
        } else {
            let mut raw = Vec::new();
            while let Some(chunk_res) = stream.next().await {
                let chunk = chunk_res.map_err(|err| format!("HTTP body stream error: {err}"))?;
                if raw.len().saturating_add(chunk.len()) > max_bytes {
                    return Err(format!("HTTP body exceeded {max_bytes} byte limit"));
                }
                raw.extend_from_slice(&chunk);
            }
            String::from_utf8(raw).map_err(|err| format!("response body is not valid UTF-8: {err}"))
        }
    };

    tokio::time::timeout(timeout, read_fut)
        .await
        .map_err(|elapsed| format!("HTTP body read timed out after {elapsed}"))?
}

/// Formats `DELETE <origin>/v1/chat/completions/<completion_id>` from the active completion endpoint URL.
///
/// Rejects path-traversal segments (`"."`, `".."`, slashes, `%`, control/whitespace) and encodes `:` as `%3A`.
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub(crate) fn build_flm_serve_delete_url(
    completions_url: &str,
    completion_id: &str,
) -> Option<String> {
    if completion_id.is_empty()
        || completion_id
            .bytes()
            .any(|b| b.is_ascii_whitespace() || b.is_ascii_control())
    {
        return None;
    }
    let clean_id = completion_id.trim();
    if clean_id.is_empty()
        || clean_id == "."
        || clean_id == ".."
        || clean_id.contains("..")
        || clean_id
            .bytes()
            .any(|b| !(b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b':')))
    {
        return None;
    }
    let mut encoded_seg = String::with_capacity(clean_id.len() + 8);
    for ch in clean_id.chars() {
        if ch == ':' {
            encoded_seg.push_str("%3A");
        } else {
            encoded_seg.push(ch);
        }
    }
    let without_frag = completions_url
        .split_once('#')
        .map_or(completions_url, |(head, _)| head);
    let (base_path, query_opt) = match without_frag.split_once('?') {
        Some((p, q)) => (p.trim_end_matches('/'), Some(q)),
        None => (without_frag.trim_end_matches('/'), None),
    };
    if base_path.is_empty() {
        return None;
    }
    Some(match query_opt {
        Some(q) if !q.is_empty() => format!("{base_path}/{encoded_seg}?{q}"),
        _ => format!("{base_path}/{encoded_seg}"),
    })
}
