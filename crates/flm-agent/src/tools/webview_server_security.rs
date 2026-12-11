#![forbid(unsafe_code)]
//! Percent-decoding path containment, candidate file symlink checks, and `/__flm_rpc` CSRF guards
//! for [`super::webview_server::LocalWorkspaceWebServer`] (`SEC-12`).

use std::{
    fmt,
    path::{Component, Path},
};

use crate::tools::webview_backend::resolve_contained_workspace_path;

/// Custom HTTP header carrying the per-server ephemeral CSRF token for `POST /__flm_rpc`.
pub(crate) const HEADER_FLM_CSRF_TOKEN: &str = "x-flm-csrf-token";
/// Maximum permitted loopback HTTP response size (8 MiB) for `webview_inspect` / `webview_runtime` (`P0-2`).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const MAX_LOOPBACK_RESPONSE_BYTES: usize = 8 * 1024 * 1024;
const LOOPBACK_HTTP_SCHEME: &str = "http://";
const LOOPBACK_HTTPS_SCHEME: &str = "https://";
const LOOPBACK_HOST_IPV4: &str = "127.0.0.1";
const LOOPBACK_HOST_LOCALHOST: &str = "localhost";
const LOOPBACK_HOST_IPV6: &str = "::1";
const LOOPBACK_DEFAULT_HTTP_PORT: u16 = 80;
const ASCII_CONTROL_LIMIT: u8 = 0x20;
const ASCII_DEL_BYTE: u8 = 0x7f;
const LOOPBACK_CSRF_TOKEN_BYTES: usize = 16;
#[cfg(not(target_arch = "wasm32"))]
const LOOPBACK_HTTP_READ_TIMEOUT_SECS: u64 = 2;
#[cfg(not(target_arch = "wasm32"))]
const LOOPBACK_HTTP_STATUS_OK: u16 = 200;

/// Typed error returned when CSPRNG CSRF token generation fails (`P0-8`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CsrfTokenError {
    reason: &'static str,
}

impl CsrfTokenError {
    const fn new(reason: &'static str) -> Self {
        Self { reason }
    }
}

impl fmt::Display for CsrfTokenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.reason)
    }
}

impl std::error::Error for CsrfTokenError {}

/// Encodes 16 CSPRNG bytes into a 32-char lowercase hex CSRF token, rejecting all-zero output (`P0-8`).
///
/// # Errors
/// Returns [`CsrfTokenError`] if `raw` is all zeros (uninitialized or broken entropy source).
pub(crate) fn encode_csrf_token_bytes(
    raw: [u8; LOOPBACK_CSRF_TOKEN_BYTES],
) -> Result<String, CsrfTokenError> {
    if raw.iter().all(|&b| b == 0) {
        return Err(CsrfTokenError::new(
            "CSPRNG produced degenerate all-zero CSRF token; failing closed",
        ));
    }
    let mut out = String::with_capacity(LOOPBACK_CSRF_TOKEN_BYTES * 2);
    for b in raw {
        let Some(hi) = char::from_digit(u32::from(b >> 4), 16) else {
            return Err(CsrfTokenError::new("failed hex-encoding CSRF high nibble"));
        };
        let Some(lo) = char::from_digit(u32::from(b & 0x0f), 16) else {
            return Err(CsrfTokenError::new("failed hex-encoding CSRF low nibble"));
        };
        out.push(hi);
        out.push(lo);
    }
    Ok(out)
}

/// Generates a 128-bit hex CSPRNG CSRF token for [`super::webview_server::LocalWorkspaceWebServer`] (`P0-8`).
///
/// Fails CLOSED with [`CsrfTokenError`] if the OS/ring CSPRNG fails or yields all-zero entropy.
///
/// # Errors
/// Returns [`CsrfTokenError`] if secure random byte generation fails.
pub(crate) fn generate_server_csrf_token() -> Result<String, CsrfTokenError> {
    let mut raw = [0_u8; LOOPBACK_CSRF_TOKEN_BYTES];
    #[cfg(not(target_arch = "wasm32"))]
    {
        if let Err(err) = rustls::crypto::aws_lc_rs::default_provider()
            .secure_random
            .fill(&mut raw)
        {
            tracing::error!(error = ?err, "CSPRNG fill failed for webview CSRF token");
            return Err(CsrfTokenError::new(
                "ring CSPRNG fill failed for webview CSRF token",
            ));
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        if let Err(err) = getrandom::getrandom(&mut raw) {
            tracing::error!(error = ?err, "wasm32 getrandom failed for webview CSRF token");
            return Err(CsrfTokenError::new(
                "wasm32 getrandom failed for webview CSRF token",
            ));
        }
    }
    encode_csrf_token_bytes(raw)
}

/// Validated strict loopback HTTP URL parsed for `webview_inspect` / `webview_runtime` (`P0-2`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedLoopbackHttpUrl {
    /// Original Host header value (`127.0.0.1:port`, `localhost:port`, or `[::1]:port`).
    pub(crate) host_header: String,
    /// Canonical `127.0.0.1:<port>` authority string for [`crate::tools::WebViewSessionRegistry`] lookup.
    pub(crate) registry_authority: String,
    /// Validated non-zero TCP port.
    pub(crate) port: u16,
    /// Sanitized request path beginning with `/` (never containing CR/LF, control chars, or `\`).
    pub(crate) request_path: String,
}

/// Outcome of classifying an HTTP/HTTPS URL against strict loopback rules (`P0-2`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum LoopbackUrlClassification {
    /// Not an `http://` or `https://` URL (e.g., workspace-relative file path).
    NotHttp,
    /// Validated strict loopback HTTP URL (`127.0.0.1`, `localhost`, or `[::1]`).
    Loopback(ParsedLoopbackHttpUrl),
    /// Non-loopback external HTTP/HTTPS URL (valid syntax, subject to `allow_external_navigation`).
    External,
}

/// Local workspace targets reject CR/LF, NUL and every other control byte, but allow plain
/// spaces: workspace paths legitimately contain them (`my page.html`, iOS `Application Support`).
pub(crate) fn contains_forbidden_local_path_ctrl(value: &str) -> bool {
    value
        .bytes()
        .any(|b| b < ASCII_CONTROL_LIMIT || b == ASCII_DEL_BYTE)
}

pub(crate) fn contains_forbidden_url_ctrl_or_ws(value: &str) -> bool {
    value.bytes().any(|b| {
        b == b'\r'
            || b == b'\n'
            || b == 0
            || b < ASCII_CONTROL_LIMIT
            || b == ASCII_DEL_BYTE
            || b.is_ascii_whitespace()
    })
}

/// Strictly parses and classifies a navigation or script URL (`P0-2`).
///
/// Rejects CR/LF, NUL, control characters, whitespace, embedded `@` userinfo, backslashes `\`,
/// malformed brackets/ports, and treats lookalikes such as `http://localhost.attacker.example`
/// or `http://127.0.0.1.nip.io` as [`LoopbackUrlClassification::External`].
///
/// # Errors
/// Returns a descriptive error string if an `http://`/`https://` URL contains forbidden control
/// characters, userinfo (`@`), backslashes (`\`), or malformed host/port authority syntax.
pub(crate) fn classify_strict_loopback_http_url(
    raw_url: &str,
) -> Result<LoopbackUrlClassification, String> {
    let trimmed = raw_url.trim();
    let lower_scheme_prefix = trimmed.get(..LOOPBACK_HTTPS_SCHEME.len());
    let is_http = trimmed
        .get(..LOOPBACK_HTTP_SCHEME.len())
        .is_some_and(|p| p.eq_ignore_ascii_case(LOOPBACK_HTTP_SCHEME));
    let is_https =
        lower_scheme_prefix.is_some_and(|p| p.eq_ignore_ascii_case(LOOPBACK_HTTPS_SCHEME));
    if !is_http && !is_https {
        if contains_forbidden_local_path_ctrl(trimmed) {
            return Err("URL contains forbidden CR/LF, NUL, or control characters".to_owned());
        }
        return Ok(LoopbackUrlClassification::NotHttp);
    }

    if contains_forbidden_url_ctrl_or_ws(trimmed) {
        return Err(
            "HTTP URL contains forbidden CR/LF, NUL, control, or whitespace characters".to_owned(),
        );
    }
    if trimmed.contains('\\') {
        return Err("HTTP URL contains forbidden backslash character".to_owned());
    }

    let scheme_len = if is_https {
        LOOPBACK_HTTPS_SCHEME.len()
    } else {
        LOOPBACK_HTTP_SCHEME.len()
    };
    let Some(rest) = trimmed.get(scheme_len..) else {
        return Err("HTTP URL is missing authority after scheme".to_owned());
    };
    let (authority, raw_tail) = match rest.split_once('/') {
        Some((auth, tail)) => (auth, format!("/{tail}")),
        None => (rest, "/".to_owned()),
    };
    if authority.is_empty()
        || authority.contains('@')
        || authority.contains('?')
        || authority.contains('#')
    {
        return Err(
            "HTTP URL authority is empty or contains forbidden '@', '?', or '#'".to_owned(),
        );
    }
    if raw_tail.contains('#') {
        return Err("HTTP URL request path contains unstripped fragment '#'".to_owned());
    }

    if is_https {
        return Ok(LoopbackUrlClassification::External);
    }

    let (is_exact_loopback, host_header, port) =
        if let Some(after_open) = authority.strip_prefix('[') {
            let Some((ipv6_host, tail)) = after_open.split_once(']') else {
                return Err("HTTP URL authority has unclosed IPv6 bracket".to_owned());
            };
            let port = parse_optional_authority_port(tail)?;
            let exact = ipv6_host.eq_ignore_ascii_case(LOOPBACK_HOST_IPV6);
            (exact, format!("[{ipv6_host}]:{port}"), port)
        } else {
            if authority.contains('[') || authority.contains(']') {
                return Err("HTTP URL authority contains stray brackets".to_owned());
            }
            let (host, port) = match authority.rsplit_once(':') {
                Some((h, port_str)) => {
                    if h.is_empty() || h.contains(':') {
                        return Err("HTTP URL authority has malformed host:port syntax".to_owned());
                    }
                    let p = parse_nonzero_port(port_str)?;
                    (h, p)
                }
                None => (authority, LOOPBACK_DEFAULT_HTTP_PORT),
            };
            let exact = host.eq_ignore_ascii_case(LOOPBACK_HOST_IPV4)
                || host.eq_ignore_ascii_case(LOOPBACK_HOST_LOCALHOST);
            (exact, format!("{host}:{port}"), port)
        };

    if !is_exact_loopback {
        return Ok(LoopbackUrlClassification::External);
    }

    Ok(LoopbackUrlClassification::Loopback(ParsedLoopbackHttpUrl {
        host_header,
        registry_authority: format!("{LOOPBACK_HOST_IPV4}:{port}"),
        port,
        request_path: raw_tail,
    }))
}

fn parse_optional_authority_port(tail: &str) -> Result<u16, String> {
    if tail.is_empty() {
        return Ok(LOOPBACK_DEFAULT_HTTP_PORT);
    }
    let Some(port_str) = tail.strip_prefix(':') else {
        return Err("HTTP URL authority has trailing characters after IPv6 host".to_owned());
    };
    parse_nonzero_port(port_str)
}

fn parse_nonzero_port(port_str: &str) -> Result<u16, String> {
    let port = port_str
        .parse::<u16>()
        .map_err(|err| format!("HTTP URL has invalid port '{port_str}': {err}"))?;
    if port == 0 {
        return Err("HTTP URL port must be non-zero".to_owned());
    }
    Ok(port)
}

/// Structured HTTP/1.1 request dispatched to an active workspace loopback server.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct LoopbackHttpRequest<'a> {
    /// Upper-case HTTP verb (`GET`, `POST`, `PUT`, `PATCH`, `DELETE`, `HEAD`, `OPTIONS`).
    pub(crate) method: &'a str,
    /// Validated strict loopback URL components.
    pub(crate) parsed: &'a ParsedLoopbackHttpUrl,
    /// Raw original URL string for diagnostics.
    pub(crate) original_url: &'a str,
    /// Optional `Content-Type` header value (e.g. `application/json`).
    pub(crate) content_type: Option<&'a str>,
    /// Optional extra `(name, value)` request headers.
    pub(crate) extra_headers: &'a [(String, String)],
    /// Optional request body bytes.
    pub(crate) body: Option<&'a [u8]>,
    /// Maximum permitted response size in bytes.
    pub(crate) max_bytes: usize,
}

#[cfg(not(target_arch = "wasm32"))]
const ALLOWED_LOOPBACK_HTTP_METHODS: [&str; 7] =
    ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"];

#[cfg(not(target_arch = "wasm32"))]
fn decode_chunked_body(raw: &str) -> Result<String, String> {
    let mut out = String::new();
    let mut rest = raw;
    loop {
        let Some((size_line, after_size)) = rest.split_once("\r\n") else {
            return Err("malformed chunked loopback HTTP response".to_owned());
        };
        let size_hex = size_line.split(';').next().unwrap_or(size_line).trim();
        let chunk_len = usize::from_str_radix(size_hex, 16)
            .map_err(|err| format!("invalid chunk size '{size_hex}': {err}"))?;
        if chunk_len == 0 {
            break;
        }
        let Some(chunk_bytes) = after_size.as_bytes().get(..chunk_len) else {
            return Err("truncated chunked loopback HTTP response".to_owned());
        };
        let chunk_str = std::str::from_utf8(chunk_bytes)
            .map_err(|err| format!("non-UTF-8 chunk in loopback HTTP response: {err}"))?;
        out.push_str(chunk_str);
        let tail_start = chunk_len.saturating_add(2);
        rest = after_size.get(tail_start..).unwrap_or("");
    }
    Ok(out)
}

/// Executes an HTTP/1.1 request (`GET`, `POST`, etc.) against an active workspace loopback server
/// registered in [`crate::tools::WebViewSessionRegistry::shared`], returning `(status_code, body)`.
///
/// # Errors
/// Returns an error string if the authority is not an active workspace server, the method/headers
/// contain forbidden characters, I/O fails, or the response exceeds `req.max_bytes`.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn send_active_loopback_http(
    req: &LoopbackHttpRequest<'_>,
) -> Result<(u16, String), String> {
    use std::{
        io::{Read as _, Write as _},
        net::{Ipv4Addr, SocketAddr, TcpStream},
        time::Duration,
    };

    if !crate::tools::WebViewSessionRegistry::shared()
        .has_active_server_on_authority(&req.parsed.registry_authority)
    {
        return Err(format!(
            "PermissionDenied: loopback target '{}' is not an active workspace server registered in WebViewSessionRegistry",
            req.original_url
        ));
    }

    let method = req.method.trim().to_ascii_uppercase();
    if !ALLOWED_LOOPBACK_HTTP_METHODS.contains(&method.as_str()) {
        return Err(format!("unsupported loopback HTTP method '{}'", req.method));
    }
    if contains_forbidden_url_ctrl_or_ws(&req.parsed.request_path)
        || contains_forbidden_url_ctrl_or_ws(&req.parsed.host_header)
    {
        return Err(
            "HTTP request target or Host header contains forbidden control characters".to_owned(),
        );
    }
    if let Some(ct) = req.content_type
        && contains_forbidden_local_path_ctrl(ct)
    {
        return Err("HTTP Content-Type header contains forbidden control characters".to_owned());
    }

    let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, req.parsed.port));
    let mut stream =
        TcpStream::connect_timeout(&addr, Duration::from_secs(LOOPBACK_HTTP_READ_TIMEOUT_SECS))
            .map_err(|err| {
                format!(
                    "loopback HTTP connect to '{}' failed: {err}",
                    req.parsed.registry_authority
                )
            })?;
    if let Err(err) =
        stream.set_read_timeout(Some(Duration::from_secs(LOOPBACK_HTTP_READ_TIMEOUT_SECS)))
    {
        tracing::debug!(error = %err, "failed setting read timeout on loopback client");
    }
    if let Err(err) =
        stream.set_write_timeout(Some(Duration::from_secs(LOOPBACK_HTTP_READ_TIMEOUT_SECS)))
    {
        tracing::debug!(error = %err, "failed setting write timeout on loopback client");
    }

    let body_bytes = req.body.unwrap_or(&[]);
    let mut wire_headers = format!(
        "{method} {} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n",
        req.parsed.request_path, req.parsed.host_header
    );
    if let Some(ct) = req.content_type.map(str::trim).filter(|s| !s.is_empty()) {
        wire_headers.push_str("Content-Type: ");
        wire_headers.push_str(ct);
        wire_headers.push_str("\r\n");
    }
    for (hk, hv) in req.extra_headers {
        let kt = hk.trim();
        let vt = hv.trim();
        if kt.is_empty()
            || kt.eq_ignore_ascii_case("host")
            || kt.eq_ignore_ascii_case("connection")
            || kt.eq_ignore_ascii_case("content-length")
            || kt.eq_ignore_ascii_case("content-type")
            || contains_forbidden_local_path_ctrl(kt)
            || contains_forbidden_local_path_ctrl(vt)
            || kt.bytes().any(|b| b.is_ascii_whitespace() || b == b':')
        {
            continue;
        }
        wire_headers.push_str(kt);
        wire_headers.push_str(": ");
        wire_headers.push_str(vt);
        wire_headers.push_str("\r\n");
    }
    if (!body_bytes.is_empty() || matches!(method.as_str(), "POST" | "PUT" | "PATCH"))
        && let Err(err) = fmt::Write::write_fmt(
            &mut wire_headers,
            format_args!("Content-Length: {}\r\n", body_bytes.len()),
        )
    {
        return Err(format!("failed formatting Content-Length header: {err}"));
    }
    wire_headers.push_str("\r\n");

    stream
        .write_all(wire_headers.as_bytes())
        .map_err(|err| format!("failed writing HTTP {method} headers to loopback server: {err}"))?;
    if !body_bytes.is_empty() {
        stream.write_all(body_bytes).map_err(|err| {
            format!("failed writing HTTP {method} body to loopback server: {err}")
        })?;
    }
    stream
        .flush()
        .map_err(|err| format!("failed flushing HTTP {method} to loopback server: {err}"))?;

    let read_cap = match u64::try_from(req.max_bytes) {
        Ok(val) => val.saturating_add(1),
        Err(err) => {
            tracing::debug!(error = %err, max_bytes = req.max_bytes, "max_bytes overflowed u64");
            u64::MAX
        }
    };
    let mut raw_resp = Vec::new();
    stream
        .take(read_cap)
        .read_to_end(&mut raw_resp)
        .map_err(|err| format!("failed reading HTTP response from loopback server: {err}"))?;
    if raw_resp.len() > req.max_bytes {
        return Err(format!(
            "ResponseTooLarge: loopback HTTP response from '{}' exceeded maximum allowed {} bytes",
            req.original_url, req.max_bytes
        ));
    }

    let resp = String::from_utf8(raw_resp).map_err(|err| {
        format!(
            "loopback HTTP response from '{}' is not valid UTF-8: {err}",
            req.original_url
        )
    })?;
    let Some((headers, raw_body)) = resp.split_once("\r\n\r\n") else {
        return Err(format!(
            "malformed HTTP response from loopback server '{}'",
            req.original_url
        ));
    };
    let first_line = headers.lines().next().unwrap_or("");
    let status_code = first_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| match s.parse::<u16>() {
            Ok(code) => Some(code),
            Err(parse_err) => {
                tracing::trace!(error = %parse_err, "invalid HTTP status code in loopback response");
                None
            }
        })
        .unwrap_or(LOOPBACK_HTTP_STATUS_OK);

    let is_chunked = headers.lines().skip(1).any(|line| {
        line.split_once(':').is_some_and(|(k, v)| {
            k.trim().eq_ignore_ascii_case("transfer-encoding")
                && v.to_ascii_lowercase().contains("chunked")
        })
    });
    let body = if is_chunked {
        decode_chunked_body(raw_body)?
    } else {
        raw_body.to_owned()
    };
    Ok((status_code, body))
}

/// Fetches a UTF-8 HTTP response from an active workspace loopback server registered in
/// [`crate::tools::WebViewSessionRegistry::shared`], enforcing [`MAX_LOOPBACK_RESPONSE_BYTES`] (`P0-2`).
///
/// # Errors
/// Returns an error string if the authority is not an active workspace server, I/O fails,
/// the response exceeds [`MAX_LOOPBACK_RESPONSE_BYTES`], or the HTTP response is malformed / `>= 400`.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn fetch_active_loopback_http_text(
    parsed: &ParsedLoopbackHttpUrl,
    original_url: &str,
    max_bytes: usize,
) -> Result<(u16, String), String> {
    let (status_code, body) = send_active_loopback_http(&LoopbackHttpRequest {
        method: "GET",
        parsed,
        original_url,
        content_type: None,
        extra_headers: &[],
        body: None,
        max_bytes,
    })?;
    if status_code >= 400 {
        return Err(format!(
            "HTTP {status_code} when requesting '{original_url}'"
        ));
    }
    Ok((status_code, body))
}

fn constant_time_eq(a: &str, b: &str) -> bool {
    if a.is_empty() || a.len() != b.len() {
        return false;
    }
    a.bytes()
        .zip(b.bytes())
        .fold(0_u8, |acc, (x, y)| acc | (x ^ y))
        == 0
}

/// Percent-decodes an incoming HTTP request path before asset checks (`SEC-12`).
///
/// Rejects `%00`, `%2f`/`%2F`, `%5c`/`%5C`, raw backslashes, NUL bytes, invalid UTF-8, and `..` traversal.
pub(crate) fn percent_decode_and_sanitize_req_path(
    raw_req_path: &str,
) -> Result<String, &'static str> {
    let path_only = raw_req_path
        .split(['?', '#'])
        .next()
        .unwrap_or(raw_req_path);
    if path_only.contains('\\') || path_only.contains('\0') {
        return Err("request path contains forbidden backslash or NUL byte");
    }
    let bytes = path_only.as_bytes();
    let mut decoded_bytes = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while let Some(&cur) = bytes.get(i) {
        if cur == b'%' {
            let Some(&hi_ch) = bytes.get(i + 1) else {
                return Err("incomplete percent-encoding in request path");
            };
            let Some(&lo_ch) = bytes.get(i + 2) else {
                return Err("incomplete percent-encoding in request path");
            };
            let (Some(hi), Some(lo)) = (
                char::from(hi_ch).to_digit(16),
                char::from(lo_ch).to_digit(16),
            ) else {
                return Err("invalid hex digit in percent-encoded request path");
            };
            let Ok(byte_val) = u8::try_from((hi << 4) | lo) else {
                return Err("percent-decoded byte overflow");
            };
            if matches!(byte_val, 0x00 | b'/' | b'\\' | b'%') {
                return Err(
                    "forbidden percent-encoded NUL, path separator, or nested percent (%00/%2f/%5c/%25)",
                );
            }
            decoded_bytes.push(byte_val);
            i += 3;
        } else {
            decoded_bytes.push(cur);
            i += 1;
        }
    }
    let decoded = match std::str::from_utf8(&decoded_bytes) {
        Ok(s) => s,
        Err(utf8_err) => {
            tracing::debug!(error = %utf8_err, "invalid UTF-8 in percent-decoded webview request path");
            return Err("percent-decoded request path is not valid UTF-8");
        }
    };
    let trimmed = decoded.trim_start_matches('/');
    if trimmed.is_empty() {
        return Ok("index.html".to_owned());
    }
    let mut normalized_parts = Vec::new();
    for comp in Path::new(trimmed).components() {
        match comp {
            Component::Normal(seg) => {
                let Some(seg_str) = seg.to_str() else {
                    return Err("non-UTF-8 path component");
                };
                if seg_str.is_empty() {
                    continue;
                }
                normalized_parts.push(seg_str);
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err("parent directory traversal ('..') is forbidden in request path");
            }
        }
    }
    if normalized_parts.is_empty() {
        Ok("index.html".to_owned())
    } else {
        Ok(normalized_parts.join("/"))
    }
}

/// Checks whether `rel` (already percent-decoded) targets a protected, hidden, secret, or symlinked path (`SEC-12`).
#[must_use]
pub(crate) fn is_forbidden_webview_asset_path(root: &Path, rel: &str) -> bool {
    let clean_rel = rel
        .split(['?', '#'])
        .next()
        .unwrap_or(rel)
        .trim_start_matches('/');
    if clean_rel.is_empty() {
        return false;
    }
    if crate::tools::fs::is_ferrislm_path(clean_rel)
        || crate::tools::fs::is_secret_file_path(Path::new(clean_rel))
    {
        return true;
    }
    for comp in Path::new(clean_rel).components() {
        match comp {
            Component::ParentDir => return true,
            Component::Normal(seg) => {
                if let Some(s) = seg.to_str() {
                    let lower = s.to_ascii_lowercase();
                    if matches!(
                        lower.as_str(),
                        ".git"
                            | ".jj"
                            | ".flm"
                            | ".ferrislm"
                            | ".claude"
                            | ".opencode"
                            | "opencode.json"
                            | ".ssh"
                            | ".aws"
                            | ".gnupg"
                            | "secrets.toml"
                    ) || lower == ".env"
                        || lower.starts_with(".env.")
                    {
                        return true;
                    }
                }
            }
            Component::CurDir | Component::RootDir | Component::Prefix(_) => {}
        }
    }
    let Ok(full_path) = resolve_contained_workspace_path(root, "", clean_rel) else {
        return true;
    };
    if is_forbidden_resolved_candidate(root, &full_path) {
        return true;
    }
    let cur_ext = full_path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    for sib_ext in ["ts", "tsx", "mts", "scss"] {
        if cur_ext != sib_ext {
            let sib = full_path.with_extension(sib_ext);
            if is_forbidden_resolved_candidate(root, &sib) {
                return true;
            }
        }
    }
    false
}

/// Verifies that an extension-substituted candidate (`ts_candidate`, `scss_candidate`) is not a symlink or escape (`SEC-12`).
#[must_use]
pub(crate) fn is_forbidden_resolved_candidate(root: &Path, candidate: &Path) -> bool {
    if crate::tools::fs::is_protected_config_resolved_path(candidate, root)
        || crate::tools::fs::is_secret_file_path(candidate)
    {
        return true;
    }
    match std::fs::symlink_metadata(candidate) {
        Ok(meta) if meta.file_type().is_symlink() => return true,
        Ok(_) => match (
            flm_config::security::canonicalize_clean(root),
            flm_config::security::canonicalize_clean(candidate),
        ) {
            (Ok(canon_root), Ok(canon_cand)) => {
                if !canon_cand.starts_with(&canon_root) {
                    return true;
                }
            }
            _ => return true,
        },
        Err(err) => {
            tracing::trace!(path = %candidate.display(), error = %err, "webview asset absent on symlink check");
        }
    }
    match candidate.strip_prefix(root) {
        Ok(rel) => {
            for comp in rel.components() {
                if let Component::Normal(seg) = comp
                    && let Some(s) = seg.to_str()
                {
                    let lower = s.to_ascii_lowercase();
                    if matches!(
                        lower.as_str(),
                        ".git"
                            | ".jj"
                            | ".flm"
                            | ".ferrislm"
                            | ".claude"
                            | ".opencode"
                            | "opencode.json"
                            | ".ssh"
                            | ".aws"
                            | ".gnupg"
                            | "secrets.toml"
                    ) || lower == ".env"
                        || lower.starts_with(".env.")
                    {
                        return true;
                    }
                }
            }
        }
        Err(err) => {
            tracing::trace!(error = %err, path = %candidate.display(), "candidate outside root prefix");
        }
    }
    false
}

/// Parsed HTTP headers inspected by [`verify_rpc_csrf_headers`] (`SEC-12`).
pub(crate) struct RpcCsrfHeaderSet<'a> {
    pub(crate) host: Result<Option<&'a str>, ()>,
    pub(crate) origin: Result<Option<&'a str>, ()>,
    pub(crate) sec_fetch_site: Result<Option<&'a str>, ()>,
    pub(crate) csrf_token: Result<Option<&'a str>, ()>,
    pub(crate) content_type: Option<&'a str>,
}

/// Validates raw HTTP/1.1 request headers for `POST /__flm_rpc` (`SEC-12`).
#[must_use]
pub(crate) fn verify_raw_http_rpc_headers<FHost, FOrigin>(
    headers_section: &str,
    expected_csrf: &str,
    is_loopback_host: FHost,
    is_loopback_origin: FOrigin,
) -> bool
where
    FHost: Fn(&str) -> bool,
    FOrigin: Fn(&str) -> bool,
{
    let mut host_val: Option<&str> = None;
    let mut origin_val: Option<&str> = None;
    let mut sec_fetch_site_val: Option<&str> = None;
    let mut csrf_val: Option<&str> = None;
    let mut ct_val: Option<&str> = None;
    for line in headers_section.lines().skip(1) {
        let Some((name, val)) = line.split_once(':') else {
            continue;
        };
        let k = name.trim();
        let v = val.trim();
        if k.eq_ignore_ascii_case("host") {
            if !v.is_ascii() {
                return false;
            }
            host_val = Some(v);
        } else if k.eq_ignore_ascii_case("origin") {
            if !v.is_ascii() {
                return false;
            }
            origin_val = Some(v);
        } else if k.eq_ignore_ascii_case("sec-fetch-site") {
            if !v.is_ascii() {
                return false;
            }
            sec_fetch_site_val = Some(v);
        } else if k.eq_ignore_ascii_case(HEADER_FLM_CSRF_TOKEN) {
            if !v.is_ascii() {
                return false;
            }
            csrf_val = Some(v);
        } else if k.eq_ignore_ascii_case("content-type") {
            ct_val = Some(v);
        }
    }
    let hdrs = RpcCsrfHeaderSet {
        host: Ok(host_val),
        origin: Ok(origin_val),
        sec_fetch_site: Ok(sec_fetch_site_val),
        csrf_token: Ok(csrf_val),
        content_type: ct_val,
    };
    verify_rpc_csrf_headers(&hdrs, expected_csrf, is_loopback_host, is_loopback_origin)
}

/// Validates `POST /__flm_rpc` headers against DNS-rebinding and cross-site request forgery (`SEC-12`).
#[must_use]
pub(crate) fn verify_rpc_csrf_headers<FHost, FOrigin>(
    headers: &RpcCsrfHeaderSet<'_>,
    expected_csrf: &str,
    is_loopback_host: FHost,
    is_loopback_origin: FOrigin,
) -> bool
where
    FHost: Fn(&str) -> bool,
    FOrigin: Fn(&str) -> bool,
{
    let (Ok(Some(host)), Ok(origin), Ok(sec_fetch_site), Ok(csrf_header_val)) = (
        headers.host,
        headers.origin,
        headers.sec_fetch_site,
        headers.csrf_token,
    ) else {
        return false;
    };
    if !is_loopback_host(host) {
        return false;
    }
    let ct_ok = headers.content_type.is_some_and(|ct| {
        ct.trim()
            .to_ascii_lowercase()
            .starts_with("application/json")
    });
    if !ct_ok {
        return false;
    }
    if let Some(sfs) = sec_fetch_site
        && !sfs.eq_ignore_ascii_case("same-origin")
        && !sfs.eq_ignore_ascii_case("none")
    {
        return false;
    }
    let origin_ok = match origin {
        Some(orig) => is_loopback_origin(orig),
        None => false,
    };
    if origin.is_some() && !origin_ok {
        return false;
    }
    let token_matches =
        csrf_header_val.is_some_and(|tok| constant_time_eq(tok.trim(), expected_csrf));
    origin_ok || token_matches
}
