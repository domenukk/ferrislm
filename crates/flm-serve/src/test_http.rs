//! Minimal HTTP/1.1 loopback test server helper that drains the full request
//! (headers + `Content-Length` body) before writing and shutting down cleanly,
//! avoiding TCP RST (`ECONNRESET`) races on macOS/BSD when clients send headers
//! and JSON bodies in separate segments.

#![forbid(unsafe_code)]

use std::io;

use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
};

const HTTP_HEADER_TERMINATOR: &[u8] = b"\r\n\r\n";
const CONTENT_LENGTH_HEADER_PREFIX: &str = "content-length:";
const READ_CHUNK_SIZE: usize = 2048;
const MAX_TEST_HTTP_REQUEST_BYTES: usize = 256 * 1024;

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(HTTP_HEADER_TERMINATOR.len())
        .position(|window| window == HTTP_HEADER_TERMINATOR)
        .map(|pos| pos + HTTP_HEADER_TERMINATOR.len())
}

fn parse_content_length(headers_bytes: &[u8]) -> usize {
    let headers = String::from_utf8_lossy(headers_bytes);
    for line in headers.lines() {
        let lower = line.to_ascii_lowercase();
        if let Some(raw_len) = lower.strip_prefix(CONTENT_LENGTH_HEADER_PREFIX) {
            match raw_len.trim().parse::<usize>() {
                Ok(len) => return len,
                Err(err) => {
                    tracing::trace!(
                        error = %err,
                        raw = raw_len.trim(),
                        "ignoring non-numeric Content-Length in test HTTP request"
                    );
                }
            }
        }
    }
    0
}

/// Reads one complete HTTP/1.1 request (headers plus any `Content-Length` body)
/// from `stream`, writes `response`, flushes, and performs a clean TCP write
/// half-close.
pub(crate) async fn read_http_request_and_reply(
    stream: &mut TcpStream,
    response: &[u8],
) -> io::Result<String> {
    let mut raw = Vec::with_capacity(READ_CHUNK_SIZE);
    let mut chunk = [0_u8; READ_CHUNK_SIZE];
    let mut expected_total: Option<usize> = None;

    while raw.len() < MAX_TEST_HTTP_REQUEST_BYTES {
        if let Some(target) = expected_total
            && raw.len() >= target
        {
            break;
        }
        let read_bytes = stream.read(&mut chunk).await?;
        if read_bytes == 0 {
            break;
        }
        if let Some(slice) = chunk.get(..read_bytes) {
            raw.extend_from_slice(slice);
        }
        if expected_total.is_none()
            && let Some(header_end) = find_header_end(&raw)
            && let Some(headers) = raw.get(..header_end)
        {
            let content_len = parse_content_length(headers);
            expected_total = Some(header_end.saturating_add(content_len));
        }
    }

    stream.write_all(response).await?;
    stream.flush().await?;
    stream.shutdown().await?;
    Ok(String::from_utf8_lossy(&raw).into_owned())
}
