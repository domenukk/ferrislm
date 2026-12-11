#![forbid(unsafe_code)]
//! HTTP/1.1 transport client, header parsing, chunked decoding, and content-type enforcement.

#[cfg(not(target_arch = "wasm32"))]
use std::sync::{Arc, OnceLock};
use std::{collections::HashMap, fmt::Write as _, time::Duration};

use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, ReadBuf};
#[cfg(not(target_arch = "wasm32"))]
use tokio_rustls::{
    TlsConnector,
    client::TlsStream,
    rustls::{ClientConfig, RootCertStore, pki_types::ServerName},
};

use super::{
    DEFAULT_HTTP_PORT, DEFAULT_HTTPS_PORT, ParsedUrl, SCHEME_HTTP, SCHEME_HTTPS,
    format_http_host_header,
};
use crate::{tool::ToolError, types::ToolName};

/// Maximum allowed HTTP response headers size in bytes (32 KiB).
pub const MAX_HEADER_BYTES: usize = 32 * 1024;

/// Maximum declared size of a single HTTP/1.1 chunk in bytes (32 MiB).
pub const MAX_CHUNK_SIZE_BYTES: usize = 32 * 1024 * 1024;

/// Buffer chunk size for reading HTTP streams (4 KiB).
pub const STREAM_READ_CHUNK_BYTES: usize = 4096;

/// Default per-operation socket read/write timeout (`20s`).
pub const DEFAULT_HTTP_IO_TIMEOUT: Duration = super::DEFAULT_READ_TIMEOUT;

const CRLF_BYTES: &[u8; 2] = b"\r\n";
const CRLF_LEN: usize = 2;
const CHUNK_EXTENSION_DELIMITER: char = ';';
const CHUNK_SIZE_HEX_RADIX: u32 = 16;

fn io_timeout_err(tool_name: &ToolName, timeout: Duration) -> ToolError {
    let timeout_ms = match u64::try_from(timeout.as_millis()) {
        Ok(ms) => ms,
        Err(err) => {
            tracing::warn!(error = %err, "timeout millis exceeded u64");
            3_600_000
        }
    };
    ToolError::Timeout {
        name: tool_name.clone(),
        timeout_ms,
    }
}

/// HTTP header name for Content-Type.
pub const HEADER_CONTENT_TYPE: &str = "content-type";

/// HTTP header name for Location (redirects).
pub const HEADER_LOCATION: &str = "location";

/// HTTP header name for Content-Length.
pub const HEADER_CONTENT_LENGTH: &str = "content-length";

/// HTTP header name for Transfer-Encoding.
pub const HEADER_TRANSFER_ENCODING: &str = "transfer-encoding";

/// Media type prefix for all text formats.
pub const MIME_TEXT_PREFIX: &str = "text/";

/// Media type for JSON data.
pub const MIME_APP_JSON: &str = "application/json";

/// Media type for XML data.
pub const MIME_APP_XML: &str = "application/xml";

/// Media type for Javascript scripts.
pub const MIME_APP_JAVASCRIPT: &str = "application/javascript";

/// Alternative media type for Javascript scripts.
pub const MIME_APP_X_JAVASCRIPT: &str = "application/x-javascript";

/// Media type for XHTML XML documents.
pub const MIME_APP_XHTML_XML: &str = "application/xhtml+xml";

/// Default fallback Content-Type if omitted by server.
pub const DEFAULT_FALLBACK_CONTENT_TYPE: &str = "text/plain";

/// User-Agent header value sent by the agent.
pub const AGENT_USER_AGENT: &str = concat!("ferrislm-agent/", env!("CARGO_PKG_VERSION"));

/// Accept header specifying supported text and data media types.
pub const AGENT_ACCEPT_HEADER: &str =
    "text/*, application/json, application/xml, application/javascript, application/xhtml+xml";

/// Minimum HTTP redirect status code (300).
pub const HTTP_STATUS_REDIRECT_MIN: u16 = 300;

/// Maximum HTTP redirect status code (399).
pub const HTTP_STATUS_REDIRECT_MAX: u16 = 399;

/// HTTP Status 301 Moved Permanently.
pub const HTTP_STATUS_MOVED_PERMANENTLY: u16 = 301;

/// HTTP Status 302 Found.
pub const HTTP_STATUS_FOUND: u16 = 302;

/// HTTP Status 303 See Other.
pub const HTTP_STATUS_SEE_OTHER: u16 = 303;

/// HTTP Status 307 Temporary Redirect.
pub const HTTP_STATUS_TEMPORARY_REDIRECT: u16 = 307;

/// HTTP Status 308 Permanent Redirect.
pub const HTTP_STATUS_PERMANENT_REDIRECT: u16 = 308;

/// Checks if a media type string is in the allowed text/structured formats list.
#[must_use]
pub fn is_allowed_content_type(content_type_header: &str) -> bool {
    let media_type = content_type_header
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();

    if media_type.is_empty() {
        return false;
    }

    if media_type.starts_with(MIME_TEXT_PREFIX) {
        return true;
    }

    if media_type == MIME_APP_JSON || media_type.ends_with("+json") {
        return true;
    }

    if media_type == MIME_APP_XML
        || media_type == MIME_APP_XHTML_XML
        || media_type.ends_with("+xml")
    {
        return true;
    }

    if media_type == MIME_APP_JAVASCRIPT || media_type == MIME_APP_X_JAVASCRIPT {
        return true;
    }

    false
}

/// Checks whether an HTTP status code indicates a redirect (3xx).
#[must_use]
pub const fn is_redirect_status(code: u16) -> bool {
    code == HTTP_STATUS_MOVED_PERMANENTLY
        || code == HTTP_STATUS_FOUND
        || code == HTTP_STATUS_SEE_OTHER
        || code == HTTP_STATUS_TEMPORARY_REDIRECT
        || code == HTTP_STATUS_PERMANENT_REDIRECT
        || (code >= HTTP_STATUS_REDIRECT_MIN && code <= HTTP_STATUS_REDIRECT_MAX)
}

/// Unified HTTP stream supporting plaintext TCP and TLS transport.
#[derive(Debug)]
pub enum HttpStream {
    /// Plaintext TCP stream.
    Plain(tokio::net::TcpStream),
    /// TLS-encrypted TCP stream.
    #[cfg(not(target_arch = "wasm32"))]
    Tls(Box<TlsStream<tokio::net::TcpStream>>),
}

impl AsyncRead for HttpStream {
    fn poll_read(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        match self.get_mut() {
            Self::Plain(s) => std::pin::Pin::new(s).poll_read(cx, buf),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Tls(s) => std::pin::Pin::new(s.as_mut()).poll_read(cx, buf),
        }
    }
}

impl AsyncWrite for HttpStream {
    fn poll_write(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        buf: &[u8],
    ) -> std::task::Poll<std::io::Result<usize>> {
        match self.get_mut() {
            Self::Plain(s) => std::pin::Pin::new(s).poll_write(cx, buf),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Tls(s) => std::pin::Pin::new(s.as_mut()).poll_write(cx, buf),
        }
    }

    fn poll_flush(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        match self.get_mut() {
            Self::Plain(s) => std::pin::Pin::new(s).poll_flush(cx),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Tls(s) => std::pin::Pin::new(s.as_mut()).poll_flush(cx),
        }
    }

    fn poll_shutdown(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        match self.get_mut() {
            Self::Plain(s) => std::pin::Pin::new(s).poll_shutdown(cx),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Tls(s) => std::pin::Pin::new(s.as_mut()).poll_shutdown(cx),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
static TLS_CONFIG: OnceLock<Arc<ClientConfig>> = OnceLock::new();

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn get_tls_config() -> Arc<ClientConfig> {
    TLS_CONFIG
        .get_or_init(|| {
            let mut root_store = RootCertStore::empty();
            root_store.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
            let config = ClientConfig::builder()
                .with_root_certificates(root_store)
                .with_no_client_auth();
            Arc::new(config)
        })
        .clone()
}

/// Connects to the target socket address and initiates TLS handshake if scheme is HTTPS.
///
/// # Errors
/// Returns [`ToolError`] if TCP connection, TLS configuration, or TLS handshake fails.
#[cfg(not(target_arch = "wasm32"))]
pub async fn connect_stream(
    target_addr: std::net::SocketAddr,
    parsed: &ParsedUrl,
    tool_name: &ToolName,
    timeout: Duration,
) -> Result<HttpStream, ToolError> {
    let tcp_stream = tokio::time::timeout(timeout, tokio::net::TcpStream::connect(target_addr))
        .await
        .map_err(|elapsed| {
            tracing::trace!(%elapsed, "TCP connection timed out");
            let timeout_ms = match u64::try_from(timeout.as_millis()) {
                Ok(ms) => ms,
                Err(err) => {
                    tracing::warn!(error = %err, "timeout millis exceeded u64");
                    u64::MAX
                }
            };
            ToolError::Timeout {
                name: tool_name.clone(),
                timeout_ms,
            }
        })?
        .map_err(|err| ToolError::Unavailable {
            name: tool_name.clone(),
            detail: format!("TCP connection to {target_addr} failed: {err}"),
        })?;

    if parsed.scheme == SCHEME_HTTPS {
        let tls_config = get_tls_config();
        let connector = TlsConnector::from(tls_config);
        let server_name =
            ServerName::try_from(parsed.host.clone()).map_err(|err| ToolError::InvalidArgs {
                name: tool_name.clone(),
                reason: format!("invalid DNS server name '{}' for TLS: {err}", parsed.host),
            })?;
        let tls_stream = tokio::time::timeout(timeout, connector.connect(server_name, tcp_stream))
            .await
            .map_err(|elapsed| {
                tracing::trace!(%elapsed, "TLS handshake timed out");
                let timeout_ms = match u64::try_from(timeout.as_millis()) {
                    Ok(ms) => ms,
                    Err(err) => {
                        tracing::warn!(error = %err, "timeout millis exceeded u64");
                        u64::MAX
                    }
                };
                ToolError::Timeout {
                    name: tool_name.clone(),
                    timeout_ms,
                }
            })?
            .map_err(|err| ToolError::Unavailable {
                name: tool_name.clone(),
                detail: format!("TLS handshake failed with '{}': {err}", parsed.host),
            })?;
        Ok(HttpStream::Tls(Box::new(tls_stream)))
    } else {
        Ok(HttpStream::Plain(tcp_stream))
    }
}

/// Interleaves resolved IPv4 and IPv6 addresses so a single unreachable address
/// family (e.g. black-holed IPv6 on corporate or mobile Wi-Fi) cannot starve the other.
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub fn order_addrs_interleaved(addrs: &[std::net::SocketAddr]) -> Vec<std::net::SocketAddr> {
    let mut v4 = Vec::new();
    let mut v6 = Vec::new();
    for &addr in addrs {
        match addr {
            std::net::SocketAddr::V4(_) => v4.push(addr),
            std::net::SocketAddr::V6(_) => v6.push(addr),
        }
    }
    let mut ordered = Vec::with_capacity(addrs.len());
    let mut i4 = v4.into_iter();
    let mut i6 = v6.into_iter();
    let prefer_v4_first = addrs.first().is_some_and(std::net::SocketAddr::is_ipv4);
    loop {
        let first_next = if prefer_v4_first {
            i4.next()
        } else {
            i6.next()
        };
        let second_next = if prefer_v4_first {
            i6.next()
        } else {
            i4.next()
        };
        match (first_next, second_next) {
            (Some(a), Some(b)) => {
                ordered.push(a);
                ordered.push(b);
            }
            (Some(a), None) => ordered.push(a),
            (None, Some(b)) => ordered.push(b),
            (None, None) => break,
        }
    }
    ordered
}

/// Minimum per-candidate connect budget when trying multiple validated addresses.
#[cfg(not(target_arch = "wasm32"))]
const MIN_MULTI_ADDR_ATTEMPT_TIMEOUT: Duration = Duration::from_millis(2_500);

/// Connects to the first reachable socket address in `addrs` (interleaving IPv4 and IPv6)
/// within the overall `timeout` budget, initiating a TLS handshake for `https`.
///
/// Callers **must** validate every element of `addrs` against SSRF policy before calling.
///
/// # Errors
/// Returns [`ToolError`] if `addrs` is empty or every candidate fails/times out.
#[cfg(not(target_arch = "wasm32"))]
pub async fn connect_stream_any(
    addrs: &[std::net::SocketAddr],
    parsed: &ParsedUrl,
    tool_name: &ToolName,
    timeout: Duration,
) -> Result<HttpStream, ToolError> {
    let candidates = order_addrs_interleaved(addrs);
    if candidates.is_empty() {
        return Err(ToolError::NotFound {
            name: tool_name.clone(),
            detail: format!("no valid socket address resolved for '{}'", parsed.host),
        });
    }
    if candidates.len() == 1
        && let Some(&only) = candidates.first()
    {
        return connect_stream(only, parsed, tool_name, timeout).await;
    }

    let deadline = std::time::Instant::now() + timeout;
    let mut last_err: Option<ToolError> = None;
    for (idx, &addr) in candidates.iter().enumerate() {
        let remaining = deadline.saturating_duration_since(std::time::Instant::now());
        if remaining.is_zero() {
            return Err(last_err.unwrap_or_else(|| io_timeout_err(tool_name, timeout)));
        }
        let left_count = candidates.len().saturating_sub(idx);
        let attempt_timeout = if left_count <= 1 {
            remaining
        } else {
            let rem_ms = u64::try_from(remaining.as_millis()).unwrap_or_else(|err| {
                tracing::trace!(error = %err, "remaining connect millis exceeded u64");
                u64::MAX
            });
            let denom = u64::try_from(left_count).unwrap_or_else(|err| {
                tracing::trace!(error = %err, "candidate count exceeded u64");
                1
            });
            let slice = Duration::from_millis(rem_ms.div_euclid(denom.max(1)).max(1));
            slice.max(MIN_MULTI_ADDR_ATTEMPT_TIMEOUT).min(remaining)
        };
        match connect_stream(addr, parsed, tool_name, attempt_timeout).await {
            Ok(stream) => return Ok(stream),
            Err(err) => {
                tracing::debug!(
                    host = %parsed.host,
                    addr = %addr,
                    error = %err,
                    "connect attempt failed; trying next resolved address if available"
                );
                last_err = Some(err);
            }
        }
    }
    Err(last_err.unwrap_or_else(|| io_timeout_err(tool_name, timeout)))
}

/// Formats and writes an HTTP/1.1 GET request to the socket stream using [`DEFAULT_HTTP_IO_TIMEOUT`].
///
/// # Errors
///
/// Returns [`ToolError`] if request formatting fails or socket write fails.
pub async fn send_request<S: AsyncWriteExt + Unpin>(
    stream: &mut S,
    parsed: &ParsedUrl,
    custom_headers: Option<&std::collections::BTreeMap<String, crate::tools::MemoryValue>>,
) -> Result<(), ToolError> {
    send_request_with_timeout(stream, parsed, custom_headers, DEFAULT_HTTP_IO_TIMEOUT).await
}

/// Formats and writes an HTTP/1.1 GET request to the socket stream with an explicit `io_timeout`.
///
/// Deduplicates `User-Agent`, `Accept`, and `Accept-Encoding` when supplied in `custom_headers`,
/// and defaults `Accept-Encoding: identity` so text/JSON callers do not receive compressed bytes.
///
/// # Errors
///
/// Returns [`ToolError`] if request formatting fails or socket write fails/times out.
pub async fn send_request_with_timeout<S: AsyncWriteExt + Unpin>(
    stream: &mut S,
    parsed: &ParsedUrl,
    custom_headers: Option<&std::collections::BTreeMap<String, crate::tools::MemoryValue>>,
    io_timeout: Duration,
) -> Result<(), ToolError> {
    let host_hdr = format_http_host_header(
        &parsed.host,
        parsed.port,
        (parsed.scheme == SCHEME_HTTP && parsed.port == DEFAULT_HTTP_PORT)
            || (parsed.scheme == SCHEME_HTTPS && parsed.port == DEFAULT_HTTPS_PORT),
    );

    let has_custom_ua = custom_headers
        .is_some_and(|hdrs| hdrs.keys().any(|k| k.eq_ignore_ascii_case("user-agent")));
    let has_custom_accept =
        custom_headers.is_some_and(|hdrs| hdrs.keys().any(|k| k.eq_ignore_ascii_case("accept")));
    let has_custom_accept_encoding = custom_headers.is_some_and(|hdrs| {
        hdrs.keys()
            .any(|k| k.eq_ignore_ascii_case("accept-encoding"))
    });

    let mut req_str = format!(
        "GET {} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n",
        parsed.path_and_query, host_hdr
    );
    if !has_custom_ua {
        req_str.push_str("User-Agent: ");
        req_str.push_str(AGENT_USER_AGENT);
        req_str.push_str("\r\n");
    }
    if !has_custom_accept {
        req_str.push_str("Accept: ");
        req_str.push_str(AGENT_ACCEPT_HEADER);
        req_str.push_str("\r\n");
    }
    if !has_custom_accept_encoding {
        req_str.push_str("Accept-Encoding: identity\r\n");
    }

    if let Some(headers_obj) = custom_headers {
        for (key, val) in headers_obj {
            if key.contains(['\r', '\n', ':', '\0']) || key.chars().any(char::is_whitespace) {
                return Err(ToolError::InvalidArgs {
                    name: ToolName::new(crate::names::TOOL_NAME_HTTP_FETCH),
                    reason: format!("invalid character in header name: '{key}'"),
                });
            }
            if key.eq_ignore_ascii_case(HEADER_TRANSFER_ENCODING) {
                return Err(ToolError::InvalidArgs {
                    name: ToolName::new(crate::names::TOOL_NAME_HTTP_FETCH),
                    reason: "caller-supplied Transfer-Encoding header is forbidden".to_owned(),
                });
            }
            let val_str = val.as_str().unwrap_or("");
            if val_str.contains(['\r', '\n', '\0']) {
                return Err(ToolError::InvalidArgs {
                    name: ToolName::new(crate::names::TOOL_NAME_HTTP_FETCH),
                    reason: format!("invalid character in header value for '{key}'"),
                });
            }
            if !key.eq_ignore_ascii_case("host")
                && !key.eq_ignore_ascii_case("connection")
                && !key.eq_ignore_ascii_case(HEADER_CONTENT_LENGTH)
            {
                write!(req_str, "{key}: {val_str}\r\n").map_err(|err| {
                    ToolError::ExecutionFailed {
                        name: ToolName::new(crate::names::TOOL_NAME_HTTP_FETCH),
                        message: format!("failed to format request header '{key}': {err}"),
                    }
                })?;
            }
        }
    }
    req_str.push_str("\r\n");

    let fetch_tool_name = ToolName::new(crate::names::TOOL_NAME_HTTP_FETCH);
    tokio::time::timeout(io_timeout, stream.write_all(req_str.as_bytes()))
        .await
        .map_err(|_elapsed| io_timeout_err(&fetch_tool_name, io_timeout))?
        .map_err(|err| ToolError::Unavailable {
            name: fetch_tool_name,
            detail: format!("failed to write HTTP request: {err}"),
        })?;

    Ok(())
}

/// Reads HTTP response headers from the socket stream using [`DEFAULT_HTTP_IO_TIMEOUT`].
///
/// # Errors
///
/// Returns [`ToolError`] if reading fails, header size exceeds cap, or unexpected EOF occurs.
pub async fn read_headers<S: AsyncReadExt + Unpin>(
    stream: &mut S,
) -> Result<(u16, String, HashMap<String, String>, Vec<u8>), ToolError> {
    read_headers_with_timeout(stream, DEFAULT_HTTP_IO_TIMEOUT).await
}

/// Reads HTTP response headers from the socket stream with an explicit `io_timeout`.
///
/// # Errors
///
/// Returns [`ToolError`] if reading fails, times out, header size exceeds cap, or unexpected EOF occurs.
pub async fn read_headers_with_timeout<S: AsyncReadExt + Unpin>(
    stream: &mut S,
    io_timeout: Duration,
) -> Result<(u16, String, HashMap<String, String>, Vec<u8>), ToolError> {
    let mut buffer = Vec::with_capacity(STREAM_READ_CHUNK_BYTES);
    let mut temp_buf = [0u8; STREAM_READ_CHUNK_BYTES];

    let delimiter_pos = loop {
        if let Some(pos) = buffer.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
        if buffer.len() > MAX_HEADER_BYTES {
            return Err(ToolError::TooLarge {
                name: ToolName::new(crate::names::TOOL_NAME_HTTP_FETCH),
                detail: format!("HTTP response headers exceeded limit of {MAX_HEADER_BYTES} bytes"),
            });
        }
        let fetch_tool_name = ToolName::new(crate::names::TOOL_NAME_HTTP_FETCH);
        let bytes_read = tokio::time::timeout(io_timeout, stream.read(&mut temp_buf))
            .await
            .map_err(|_elapsed| io_timeout_err(&fetch_tool_name, io_timeout))?
            .map_err(|err| ToolError::Unavailable {
                name: fetch_tool_name,
                detail: format!("failed to read HTTP headers: {err}"),
            })?;
        if bytes_read == 0 {
            return Err(ToolError::ExecutionFailed {
                name: ToolName::new(crate::names::TOOL_NAME_HTTP_FETCH),
                message: "unexpected EOF before HTTP header delimiter was found".to_owned(),
            });
        }
        if let Some(slice) = temp_buf.get(..bytes_read) {
            buffer.extend_from_slice(slice);
        }
    };

    let header_bytes = buffer.get(..delimiter_pos).unwrap_or(&[]);
    let header_str = String::from_utf8_lossy(header_bytes);
    let remainder = buffer.get(delimiter_pos + 4..).unwrap_or(&[]).to_vec();

    let (status_code, status_text, headers_map) = parse_raw_headers(&header_str)?;
    Ok((status_code, status_text, headers_map, remainder))
}

/// Parses raw HTTP response header lines into status code, status text, and lowercase headers map.
///
/// # Errors
///
/// Returns [`ToolError::ExecutionFailed`] if the status code cannot be parsed or HTTP version is invalid.
pub fn parse_raw_headers(
    header_str: &str,
) -> Result<(u16, String, HashMap<String, String>), ToolError> {
    let mut lines = header_str.split("\r\n");
    let status_line = lines.next().unwrap_or("").trim();
    let mut status_parts = status_line.splitn(3, ' ');
    let http_ver = status_parts.next().unwrap_or("");
    if !http_ver.starts_with("HTTP/1.") {
        tracing::warn!(
            http_version = http_ver,
            "malformed or unexpected HTTP protocol version in response"
        );
        return Err(ToolError::ExecutionFailed {
            name: ToolName::new(crate::names::TOOL_NAME_HTTP_FETCH),
            message: format!("invalid or unsupported HTTP version in status line: '{http_ver}'"),
        });
    }

    let code_str = status_parts.next().unwrap_or("");
    let status_text = status_parts.next().unwrap_or("").to_owned();

    let status_code = code_str
        .parse::<u16>()
        .map_err(|err| ToolError::ExecutionFailed {
            name: ToolName::new(crate::names::TOOL_NAME_HTTP_FETCH),
            message: format!("invalid HTTP response status code '{code_str}': {err}"),
        })?;

    let mut headers = HashMap::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        if let Some((name, val)) = line.split_once(':') {
            headers.insert(name.trim().to_ascii_lowercase(), val.trim().to_owned());
        }
    }

    Ok((status_code, status_text, headers))
}

/// Reads HTTP response body (Content-Length delimited or until connection EOF), enforcing `max_bytes`.
///
/// # Errors
///
/// Returns [`ToolError`] if reading fails.
pub async fn read_body<S: AsyncReadExt + Unpin, H: std::hash::BuildHasher + Sync>(
    stream: &mut S,
    remainder: Vec<u8>,
    headers: &HashMap<String, String, H>,
    max_bytes: usize,
) -> Result<(String, usize, bool), ToolError> {
    read_body_with_timeout(
        stream,
        remainder,
        headers,
        max_bytes,
        DEFAULT_HTTP_IO_TIMEOUT,
    )
    .await
}

/// Reads HTTP response body with an explicit overall `io_timeout`, enforcing `max_bytes`.
///
/// # Errors
///
/// Returns [`ToolError`] if reading fails or times out.
pub async fn read_body_with_timeout<S: AsyncReadExt + Unpin, H: std::hash::BuildHasher + Sync>(
    stream: &mut S,
    remainder: Vec<u8>,
    headers: &HashMap<String, String, H>,
    max_bytes: usize,
    io_timeout: Duration,
) -> Result<(String, usize, bool), ToolError> {
    let (body_bytes, _raw_len, truncated) =
        read_body_bytes_with_timeout(stream, remainder, headers, max_bytes, io_timeout).await?;
    let safe_text = truncate_to_utf8(&body_bytes, max_bytes);
    let bytes_read = safe_text.len();
    Ok((safe_text.to_owned(), bytes_read, truncated))
}

/// Reads raw HTTP response body bytes (Content-Length, chunked, or until EOF), enforcing `max_bytes`
/// without UTF-8 lossy conversion or UTF-8 boundary truncation so binary downloads remain intact.
///
/// # Errors
///
/// Returns [`ToolError`] if reading or chunk decoding fails.
pub async fn read_body_bytes<S: AsyncReadExt + Unpin, H: std::hash::BuildHasher + Sync>(
    stream: &mut S,
    remainder: Vec<u8>,
    headers: &HashMap<String, String, H>,
    max_bytes: usize,
) -> Result<(Vec<u8>, usize, bool), ToolError> {
    read_body_bytes_with_timeout(
        stream,
        remainder,
        headers,
        max_bytes,
        DEFAULT_HTTP_IO_TIMEOUT,
    )
    .await
}

/// Reads raw HTTP response body bytes with an explicit `io_timeout`, enforcing `max_bytes`.
///
/// # Errors
///
/// Returns [`ToolError`] if reading or chunk decoding fails or times out.
pub async fn read_body_bytes_with_timeout<
    S: AsyncReadExt + Unpin,
    H: std::hash::BuildHasher + Sync,
>(
    stream: &mut S,
    remainder: Vec<u8>,
    headers: &HashMap<String, String, H>,
    max_bytes: usize,
    io_timeout: Duration,
) -> Result<(Vec<u8>, usize, bool), ToolError> {
    let fetch_tool_name = ToolName::new(crate::names::TOOL_NAME_HTTP_FETCH);
    let is_chunked = headers
        .get(HEADER_TRANSFER_ENCODING)
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));

    if is_chunked {
        return tokio::time::timeout(
            io_timeout,
            read_chunked_body_bytes(stream, remainder, max_bytes),
        )
        .await
        .map_err(|_elapsed| io_timeout_err(&fetch_tool_name, io_timeout))?;
    }

    let content_length =
        headers
            .get(HEADER_CONTENT_LENGTH)
            .and_then(|v| match v.parse::<usize>() {
                Ok(len) => Some(len),
                Err(parse_err) => {
                    tracing::debug!(
                        error = %parse_err,
                        raw_header = %v,
                        "Failed to parse Content-Length header as usize"
                    );
                    None
                }
            });

    let mut body_bytes = remainder;
    let max_probe_len = max_bytes.saturating_add(1);
    if body_bytes.len() > max_probe_len {
        body_bytes.truncate(max_probe_len);
    }
    let target_len = content_length.unwrap_or(max_probe_len).min(max_probe_len);

    let mut chunk_buf = [0u8; STREAM_READ_CHUNK_BYTES];
    while body_bytes.len() < target_len {
        let to_read = STREAM_READ_CHUNK_BYTES.min(target_len.saturating_sub(body_bytes.len()));
        let read_target = bounded_read_slice(&mut chunk_buf, to_read)?;
        let read_outcome = tokio::time::timeout(io_timeout, stream.read(read_target))
            .await
            .map_err(|_elapsed| io_timeout_err(&fetch_tool_name, io_timeout))?;
        let n = match read_outcome {
            Ok(count) => count,
            Err(err)
                if content_length.is_none()
                    && !body_bytes.is_empty()
                    && err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                tracing::debug!(
                    bytes_received = body_bytes.len(),
                    error = %err,
                    "EOF-delimited HTTP/TLS response closed without close_notify; keeping received body"
                );
                break;
            }
            Err(err) => {
                return Err(ToolError::Unavailable {
                    name: fetch_tool_name.clone(),
                    detail: format!("failed to read response body: {err}"),
                });
            }
        };
        if n == 0 {
            break;
        }
        if let Some(slice) = chunk_buf.get(..n) {
            body_bytes.extend_from_slice(slice);
        }
    }

    let truncated =
        body_bytes.len() > max_bytes || content_length.is_some_and(|len| len > max_bytes);
    if body_bytes.len() > max_bytes {
        body_bytes.truncate(max_bytes);
    }
    let bytes_read = body_bytes.len();

    Ok((body_bytes, bytes_read, truncated))
}

fn bounded_read_slice(buf: &mut [u8], max_len: usize) -> Result<&mut [u8], ToolError> {
    let clamped = buf.len().min(max_len);
    buf.get_mut(..clamped)
        .ok_or_else(|| ToolError::ExecutionFailed {
            name: ToolName::new(crate::names::TOOL_NAME_HTTP_FETCH),
            message: format!("read slice bound {clamped} exceeded buffer length"),
        })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChunkStreamOutcome {
    Complete,
    Truncated,
    Eof,
}

async fn read_chunk_header_size<S: AsyncReadExt + Unpin>(
    stream: &mut S,
    buffer: &mut Vec<u8>,
) -> Result<Option<usize>, ToolError> {
    let fetch_tool_name = ToolName::new(crate::names::TOOL_NAME_HTTP_FETCH);
    let mut read_buf = [0u8; STREAM_READ_CHUNK_BYTES];
    let header_scan_cap = MAX_HEADER_BYTES.saturating_add(CRLF_LEN);
    let line_end = loop {
        if let Some(pos) = buffer.windows(CRLF_LEN).position(|w| w == CRLF_BYTES) {
            if pos > MAX_HEADER_BYTES {
                return Err(ToolError::TooLarge {
                    name: ToolName::new(crate::names::TOOL_NAME_HTTP_FETCH),
                    detail: format!(
                        "HTTP chunk header line ({pos} bytes) exceeds maximum {MAX_HEADER_BYTES} bytes"
                    ),
                });
            }
            break pos;
        }
        if buffer.len() > MAX_HEADER_BYTES {
            return Err(ToolError::TooLarge {
                name: ToolName::new(crate::names::TOOL_NAME_HTTP_FETCH),
                detail: format!(
                    "HTTP chunk header line exceeds maximum {MAX_HEADER_BYTES} bytes without CRLF"
                ),
            });
        }
        let max_read =
            STREAM_READ_CHUNK_BYTES.min(header_scan_cap.saturating_sub(buffer.len()).max(1));
        let hdr_target = bounded_read_slice(&mut read_buf, max_read)?;
        let n = tokio::time::timeout(DEFAULT_HTTP_IO_TIMEOUT, stream.read(hdr_target))
            .await
            .map_err(|_elapsed| io_timeout_err(&fetch_tool_name, DEFAULT_HTTP_IO_TIMEOUT))?
            .map_err(|err| ToolError::Unavailable {
                name: fetch_tool_name.clone(),
                detail: format!("failed to read chunked stream header: {err}"),
            })?;
        if n == 0 {
            if buffer.is_empty() {
                return Ok(None);
            }
            return Err(ToolError::ExecutionFailed {
                name: ToolName::new(crate::names::TOOL_NAME_HTTP_FETCH),
                message: "unexpected EOF inside unterminated HTTP chunk header".to_owned(),
            });
        }
        if let Some(slice) = read_buf.get(..n) {
            buffer.extend_from_slice(slice);
        }
    };

    let line_slice = buffer.get(..line_end).unwrap_or(&[]);
    let line_str = String::from_utf8_lossy(line_slice);
    let hex_str = line_str
        .split(CHUNK_EXTENSION_DELIMITER)
        .next()
        .unwrap_or("")
        .trim();
    let chunk_size = usize::from_str_radix(hex_str, CHUNK_SIZE_HEX_RADIX).map_err(|err| {
        ToolError::ExecutionFailed {
            name: ToolName::new(crate::names::TOOL_NAME_HTTP_FETCH),
            message: format!("invalid chunk size hex '{hex_str}': {err}"),
        }
    })?;
    if chunk_size > MAX_CHUNK_SIZE_BYTES {
        return Err(ToolError::TooLarge {
            name: ToolName::new(crate::names::TOOL_NAME_HTTP_FETCH),
            detail: format!(
                "HTTP chunked transfer size {chunk_size} exceeds maximum {MAX_CHUNK_SIZE_BYTES} bytes"
            ),
        });
    }

    buffer.drain(..line_end.saturating_add(CRLF_LEN));
    Ok(Some(chunk_size))
}

async fn read_chunk_data<S: AsyncReadExt + Unpin>(
    stream: &mut S,
    buffer: &mut Vec<u8>,
    collected: &mut Vec<u8>,
    chunk_size: usize,
    max_bytes: usize,
) -> Result<ChunkStreamOutcome, ToolError> {
    let fetch_tool_name = ToolName::new(crate::names::TOOL_NAME_HTTP_FETCH);
    let remaining_allowance = max_bytes.saturating_sub(collected.len());
    let mut read_buf = [0u8; STREAM_READ_CHUNK_BYTES];

    if chunk_size > remaining_allowance {
        let from_buf = buffer.len().min(remaining_allowance);
        if let Some(part) = buffer.get(..from_buf) {
            collected.extend_from_slice(part);
        }
        buffer.clear();
        let mut still_needed = remaining_allowance.saturating_sub(from_buf);
        while still_needed > 0 {
            let to_read = STREAM_READ_CHUNK_BYTES.min(still_needed);
            let bounded_target = bounded_read_slice(&mut read_buf, to_read)?;
            let n = tokio::time::timeout(DEFAULT_HTTP_IO_TIMEOUT, stream.read(bounded_target))
                .await
                .map_err(|_elapsed| io_timeout_err(&fetch_tool_name, DEFAULT_HTTP_IO_TIMEOUT))?
                .map_err(|err| ToolError::Unavailable {
                    name: fetch_tool_name.clone(),
                    detail: format!("failed to read bounded chunk data: {err}"),
                })?;
            if n == 0 {
                break;
            }
            if let Some(slice) = read_buf.get(..n) {
                collected.extend_from_slice(slice);
            }
            still_needed = still_needed.saturating_sub(n);
        }
        return Ok(ChunkStreamOutcome::Truncated);
    }

    let from_buf = buffer.len().min(chunk_size);
    if let Some(part) = buffer.get(..from_buf) {
        collected.extend_from_slice(part);
    }
    buffer.drain(..from_buf);
    let mut left_in_chunk = chunk_size.saturating_sub(from_buf);
    while left_in_chunk > 0 {
        let to_read = STREAM_READ_CHUNK_BYTES.min(left_in_chunk);
        let chunk_target = bounded_read_slice(&mut read_buf, to_read)?;
        let n = tokio::time::timeout(DEFAULT_HTTP_IO_TIMEOUT, stream.read(chunk_target))
            .await
            .map_err(|_elapsed| io_timeout_err(&fetch_tool_name, DEFAULT_HTTP_IO_TIMEOUT))?
            .map_err(|err| ToolError::Unavailable {
                name: fetch_tool_name.clone(),
                detail: format!("failed to read chunk data: {err}"),
            })?;
        if n == 0 {
            return Ok(ChunkStreamOutcome::Eof);
        }
        if let Some(slice) = read_buf.get(..n) {
            collected.extend_from_slice(slice);
        }
        left_in_chunk = left_in_chunk.saturating_sub(n);
    }

    while buffer.len() < CRLF_LEN {
        let n = tokio::time::timeout(DEFAULT_HTTP_IO_TIMEOUT, stream.read(&mut read_buf))
            .await
            .map_err(|_elapsed| io_timeout_err(&fetch_tool_name, DEFAULT_HTTP_IO_TIMEOUT))?
            .map_err(|err| ToolError::Unavailable {
                name: fetch_tool_name.clone(),
                detail: format!("failed to read chunk CRLF terminator: {err}"),
            })?;
        if n == 0 {
            return Ok(ChunkStreamOutcome::Eof);
        }
        if let Some(slice) = read_buf.get(..n) {
            buffer.extend_from_slice(slice);
        }
    }
    if buffer.get(..CRLF_LEN) != Some(CRLF_BYTES) {
        return Err(ToolError::ExecutionFailed {
            name: ToolName::new(crate::names::TOOL_NAME_HTTP_FETCH),
            message: "missing CRLF terminator after HTTP chunk payload".to_owned(),
        });
    }
    buffer.drain(..CRLF_LEN);
    Ok(ChunkStreamOutcome::Complete)
}

/// Reads chunked HTTP transfer encoding stream with bounded header scanning ([`MAX_HEADER_BYTES`])
/// and streaming payload bounds (`<= max_bytes` retained in RAM).
///
/// # Errors
///
/// Returns [`ToolError`] if a chunk header exceeds [`MAX_HEADER_BYTES`], chunk syntax is invalid,
/// a single chunk declares more than [`MAX_CHUNK_SIZE_BYTES`], or reading fails.
pub async fn read_chunked_body<S: AsyncReadExt + Unpin>(
    stream: &mut S,
    buffer: Vec<u8>,
    max_bytes: usize,
) -> Result<(String, usize, bool), ToolError> {
    let (collected, _raw_len, truncated) =
        read_chunked_body_bytes(stream, buffer, max_bytes).await?;
    let safe_text = truncate_to_utf8(&collected, max_bytes);
    let bytes_read = safe_text.len();
    Ok((safe_text.to_owned(), bytes_read, truncated))
}

/// Reads raw chunked HTTP transfer encoding bytes up to `max_bytes` without UTF-8 conversion.
///
/// # Errors
///
/// Returns [`ToolError`] if a chunk header exceeds [`MAX_HEADER_BYTES`], chunk syntax is invalid,
/// a single chunk declares more than [`MAX_CHUNK_SIZE_BYTES`], or reading fails.
pub async fn read_chunked_body_bytes<S: AsyncReadExt + Unpin>(
    stream: &mut S,
    mut buffer: Vec<u8>,
    max_bytes: usize,
) -> Result<(Vec<u8>, usize, bool), ToolError> {
    let mut collected = Vec::new();
    let mut truncated = false;

    while let Some(chunk_size) = read_chunk_header_size(stream, &mut buffer).await? {
        if chunk_size == 0 {
            break;
        }
        match read_chunk_data(stream, &mut buffer, &mut collected, chunk_size, max_bytes).await? {
            ChunkStreamOutcome::Complete => {}
            ChunkStreamOutcome::Truncated => {
                truncated = true;
                break;
            }
            ChunkStreamOutcome::Eof => {
                break;
            }
        }
    }

    if collected.len() > max_bytes {
        collected.truncate(max_bytes);
        truncated = true;
    }
    let bytes_read = collected.len();
    Ok((collected, bytes_read, truncated))
}

pub use super::truncate_to_utf8;

#[cfg(test)]
mod tests {
    use std::{error::Error, time::Duration};

    use tokio::io::AsyncWriteExt;

    use super::{MAX_CHUNK_SIZE_BYTES, MAX_HEADER_BYTES, read_chunked_body};
    use crate::tool::ToolError;

    const SMALL_BODY_CAP_BYTES: usize = 128;
    const PARTIAL_PEER_SEND_BYTES: usize = 200;
    const HEADER_OVERSHOOT_BYTES: usize = 256;
    const DUPLEX_CAPACITY_BYTES: usize = 65_536;
    const BOUNDED_TEST_TIMEOUT: Duration = Duration::from_secs(2);
    const STREAMING_RETURN_TIMEOUT: Duration = Duration::from_millis(500);

    #[tokio::test]
    async fn chunk_header_exceeding_max_header_bytes_without_crlf_is_rejected()
    -> Result<(), Box<dyn Error>> {
        let (mut client, mut server) = tokio::io::duplex(DUPLEX_CAPACITY_BYTES);
        let oversized_len = MAX_HEADER_BYTES + HEADER_OVERSHOOT_BYTES;
        let writer = tokio::spawn(async move {
            let mut header = b"10;ext=".to_vec();
            header.resize(oversized_len, b'a');
            if let Err(err) = server.write_all(&header).await {
                tracing::trace!(error = %err, "peer closed after rejecting oversized header");
            }
        });

        let err = tokio::time::timeout(
            BOUNDED_TEST_TIMEOUT,
            read_chunked_body(&mut client, Vec::new(), SMALL_BODY_CAP_BYTES),
        )
        .await?;
        writer.abort();
        assert!(
            matches!(err, Err(ToolError::TooLarge { .. })),
            "expected ToolError::TooLarge for CRLF-less chunk header, got {err:?}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn huge_declared_chunk_size_streams_only_max_bytes_without_buffering_full_chunk()
    -> Result<(), Box<dyn Error>> {
        let (mut client, mut server) = tokio::io::duplex(4096);
        let peer = tokio::spawn(async move {
            let header = format!("{MAX_CHUNK_SIZE_BYTES:x}\r\n");
            if let Err(err) = server.write_all(header.as_bytes()).await {
                tracing::trace!(error = %err, "header write closed");
                return;
            }
            let sample = vec![b'Z'; PARTIAL_PEER_SEND_BYTES];
            if let Err(err) = server.write_all(&sample).await {
                tracing::trace!(error = %err, "sample write closed");
                return;
            }
            tokio::time::sleep(Duration::from_secs(30)).await;
        });

        let (body, bytes_read, truncated) = tokio::time::timeout(
            STREAMING_RETURN_TIMEOUT,
            read_chunked_body(&mut client, Vec::new(), SMALL_BODY_CAP_BYTES),
        )
        .await??;
        peer.abort();
        assert!(truncated);
        assert_eq!(bytes_read, SMALL_BODY_CAP_BYTES);
        assert_eq!(body.len(), SMALL_BODY_CAP_BYTES);
        assert!(body.bytes().all(|b| b == b'Z'));
        Ok(())
    }

    #[tokio::test]
    async fn chunked_reader_handles_exact_boundary_and_rejects_bad_terminator()
    -> Result<(), Box<dyn Error>> {
        let mut exact_stream: &[u8] = b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
        let (exact_body, exact_len, exact_trunc) =
            read_chunked_body(&mut exact_stream, Vec::new(), 11).await?;
        assert_eq!(exact_body, "hello world");
        assert_eq!(exact_len, 11);
        assert!(!exact_trunc);

        let mut over_stream: &[u8] = b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
        let (over_body, over_len, over_trunc) =
            read_chunked_body(&mut over_stream, Vec::new(), 8).await?;
        assert_eq!(over_body, "hello wo");
        assert_eq!(over_len, 8);
        assert!(over_trunc);

        let mut bad_term: &[u8] = b"5\r\nhelloXX0\r\n\r\n";
        let bad_res = read_chunked_body(&mut bad_term, Vec::new(), 64).await;
        assert!(matches!(bad_res, Err(ToolError::ExecutionFailed { .. })));
        Ok(())
    }
}
