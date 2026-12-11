//! Bounded pure-Rust `flate2` multi-member `gzip` decompression for non-streaming JSON responses
//! and `Sync`-flushed incremental SSE streams (`P2-4`).

#![forbid(unsafe_code)]

#[cfg(not(target_arch = "wasm32"))]
use std::io::Read as _;

use futures::StreamExt as _;

use crate::client::error::RemoteClientError;

/// Maximum decompressed JSON response body size (`32 MiB`) for `RemoteBackend` (`P2-4`).
pub(super) const MAX_REMOTE_JSON_RESPONSE_BYTES: usize = 32 * 1024 * 1024;

/// Maximum response body size (`32 MiB`) read over local `AF_UNIX` sockets (`P2-4`).
#[cfg(unix)]
pub(super) const MAX_UNIX_SOCKET_RESPONSE_BYTES: usize = 32 * 1024 * 1024;

#[cfg(not(target_arch = "wasm32"))]
const MAX_GZIP_STREAM_CHUNK_OUTPUT_BYTES: usize = 8 * 1024 * 1024;
#[cfg(not(target_arch = "wasm32"))]
const GZIP_SCRATCH_BYTES: usize = 16 * 1024;
#[cfg(not(target_arch = "wasm32"))]
const GZIP_MAX_WINDOW_BITS: u8 = 15;
#[cfg(not(target_arch = "wasm32"))]
const ENCODING_GZIP: &str = "gzip";
#[cfg(not(target_arch = "wasm32"))]
const ENCODING_X_GZIP: &str = "x-gzip";

/// Check whether `headers` declares `Content-Encoding: gzip` (or `x-gzip`).
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub(super) fn response_has_gzip_encoding(headers: &reqwest::header::HeaderMap) -> bool {
    let Some(val) = headers.get(reqwest::header::CONTENT_ENCODING) else {
        return false;
    };
    let Ok(s) = val.to_str() else {
        return false;
    };
    let trimmed = s.trim();
    trimmed.eq_ignore_ascii_case(ENCODING_GZIP) || trimmed.eq_ignore_ascii_case(ENCODING_X_GZIP)
}

/// Read and (when `Content-Encoding: gzip` is present) bounded-decompress a JSON/text response body.
pub(super) async fn read_bounded_remote_response_text(
    resp: reqwest::Response,
    max_bytes: usize,
) -> Result<String, RemoteClientError> {
    #[cfg(not(target_arch = "wasm32"))]
    let is_gzip = response_has_gzip_encoding(resp.headers());

    let mut stream = resp.bytes_stream();
    let mut raw = Vec::new();
    while let Some(chunk_res) = stream.next().await {
        let chunk = chunk_res?;
        if raw.len().saturating_add(chunk.len()) > max_bytes {
            return Err(RemoteClientError::Stream(format!(
                "Remote response body exceeded {max_bytes} byte cap"
            )));
        }
        raw.extend_from_slice(&chunk);
    }

    #[cfg(not(target_arch = "wasm32"))]
    if is_gzip {
        let limit_u64 = (max_bytes as u64).saturating_add(1);
        let decoder = flate2::read::MultiGzDecoder::new(raw.as_slice());
        let mut bounded = decoder.take(limit_u64);
        let mut plain = Vec::with_capacity(raw.len().saturating_mul(2).min(max_bytes));
        bounded.read_to_end(&mut plain).map_err(|err| {
            RemoteClientError::Stream(format!("Invalid gzip response payload: {err}"))
        })?;
        if plain.len() > max_bytes {
            return Err(RemoteClientError::Stream(format!(
                "Decompressed gzip response body exceeded {max_bytes} byte cap"
            )));
        }
        return Ok(String::from_utf8_lossy(&plain).into_owned());
    }

    Ok(String::from_utf8_lossy(&raw).into_owned())
}

#[cfg(not(target_arch = "wasm32"))]
fn decompress_gzip_chunk_multi_member(
    decompressor: &mut flate2::Decompress,
    mut input: &[u8],
) -> Result<Vec<u8>, RemoteClientError> {
    let mut out = Vec::new();
    let mut scratch = [0_u8; GZIP_SCRATCH_BYTES];
    while !input.is_empty() {
        let before_in = decompressor.total_in();
        let before_out = decompressor.total_out();
        let status = decompressor
            .decompress(input, &mut scratch, flate2::FlushDecompress::None)
            .map_err(|err| {
                RemoteClientError::Stream(format!("Invalid gzip SSE stream chunk: {err}"))
            })?;
        let consumed = usize::try_from(decompressor.total_in().saturating_sub(before_in))
            .map_or(0, |n| n.min(input.len()));
        let produced = usize::try_from(decompressor.total_out().saturating_sub(before_out))
            .map_or(0, |n| n.min(scratch.len()));
        if out.len().saturating_add(produced) > MAX_GZIP_STREAM_CHUNK_OUTPUT_BYTES {
            return Err(RemoteClientError::Stream(format!(
                "Decompressed gzip SSE chunk exceeded {MAX_GZIP_STREAM_CHUNK_OUTPUT_BYTES} byte cap"
            )));
        }
        if let Some(slice) = scratch.get(..produced) {
            out.extend_from_slice(slice);
        }
        input = input.get(consumed..).unwrap_or(&[]);
        match status {
            flate2::Status::StreamEnd => {
                *decompressor = flate2::Decompress::new_gzip(GZIP_MAX_WINDOW_BITS);
            }
            flate2::Status::Ok | flate2::Status::BufError => {
                if consumed == 0 && produced == 0 {
                    break;
                }
            }
        }
    }
    Ok(out)
}

/// Convert a `reqwest::Response` into a boxed byte-chunk stream, transparently applying bounded
/// incremental multi-member `flate2` decompression when `Content-Encoding: gzip` is present (`P2-4`).
#[cfg(not(target_arch = "wasm32"))]
pub(super) fn into_decoded_sse_byte_stream(
    resp: reqwest::Response,
) -> futures::stream::BoxStream<'static, Result<Vec<u8>, RemoteClientError>> {
    let is_gzip = response_has_gzip_encoding(resp.headers());
    let raw_stream = resp.bytes_stream();
    if !is_gzip {
        return raw_stream
            .map(|res| res.map(|b| b.to_vec()).map_err(RemoteClientError::Http))
            .boxed();
    }
    let init = (
        raw_stream,
        flate2::Decompress::new_gzip(GZIP_MAX_WINDOW_BITS),
        false,
    );
    futures::stream::unfold(init, |(mut inner, mut decomp, halted)| async move {
        if halted {
            return None;
        }
        loop {
            match inner.next().await {
                Some(Ok(bytes)) => {
                    if bytes.is_empty() {
                        continue;
                    }
                    match decompress_gzip_chunk_multi_member(&mut decomp, &bytes) {
                        Ok(plain) if plain.is_empty() => {}
                        Ok(plain) => return Some((Ok(plain), (inner, decomp, false))),
                        Err(err) => return Some((Err(err), (inner, decomp, true))),
                    }
                }
                Some(Err(req_err)) => {
                    return Some((Err(RemoteClientError::Http(req_err)), (inner, decomp, true)));
                }
                None => return None,
            }
        }
    })
    .boxed()
}
