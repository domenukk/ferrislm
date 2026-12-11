//! MCP OAuth 2.0 PKCE loopback authentication (`L131.C.1`).
//!
//! Implements:
//! - **RFC 8414** OAuth 2.0 Authorization Server Metadata discovery (`/.well-known/oauth-authorization-server`).
//! - **RFC 7591** OAuth 2.0 Dynamic Client Registration (`POST /register`).
//! - **RFC 7636** PKCE (`S256` challenge `BASE64URL_NO_PAD(SHA256(code_verifier))`).
//! - Ephemeral loopback HTTP callback listener on `127.0.0.1:0/oauth/callback`.
//! - Strict `0600` file-mode credential store (`OAuthCredentialStore`).

use std::{
    collections::BTreeMap,
    net::SocketAddr,
    path::{Path, PathBuf},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
#[cfg(not(target_arch = "wasm32"))]
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
};

use crate::mcp::McpError;

fn oauth_proto_err(reason: impl Into<String>) -> McpError {
    McpError::ProtocolError {
        server_id: "oauth".to_owned(),
        reason: reason.into(),
    }
}

fn oauth_io_err(reason: impl Into<String>) -> McpError {
    McpError::Transport {
        server_id: "oauth".to_owned(),
        reason: reason.into(),
    }
}

/// Required PKCE code challenge method (`S256`).
pub const PKCE_CHALLENGE_METHOD_S256: &str = "S256";
/// Loopback OAuth 2.0 callback path.
pub const OAUTH_CALLBACK_PATH: &str = "/oauth/callback";
/// Required Unix file permission mode (`0600`) for persisted OAuth credentials.
pub const OAUTH_CREDENTIAL_FILE_MODE: u32 = 0o600;
/// Well-known RFC 8414 OAuth 2.0 authorization server discovery path.
pub const WELL_KNOWN_OAUTH_SERVER_PATH: &str = "/.well-known/oauth-authorization-server";
/// Default per-phase DNS/connect/read/write timeout (`20s`) for OAuth 2.0 PKCE HTTP exchanges.
pub const DEFAULT_OAUTH_IO_TIMEOUT: Duration = Duration::from_secs(20);

#[cfg(not(target_arch = "wasm32"))]
async fn oauth_timeout<F, T, E: std::fmt::Display>(label: &str, fut: F) -> Result<T, McpError>
where
    F: Future<Output = Result<T, E>>,
{
    tokio::time::timeout(DEFAULT_OAUTH_IO_TIMEOUT, fut)
        .await
        .map_err(|elapsed| oauth_io_err(format!("{label} timed out after {elapsed}")))?
        .map_err(|e| oauth_io_err(format!("{label}: {e}")))
}

const BASE64URL_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

fn b64url_char(six_bits: u32) -> char {
    let idx = (six_bits & 0x3F) as usize;
    char::from(BASE64URL_ALPHABET.get(idx).copied().unwrap_or(b'A'))
}

/// Encode `bytes` using RFC 4648 §5 URL-safe Base64 without `=` padding.
#[must_use]
pub fn base64url_encode_no_pad(bytes: &[u8]) -> String {
    let mut out = String::with_capacity((bytes.len() * 4).div_ceil(3));
    for chunk in bytes.chunks(3) {
        match *chunk {
            [b0, b1, b2] => {
                let triple = (u32::from(b0) << 16) | (u32::from(b1) << 8) | u32::from(b2);
                out.push(b64url_char(triple >> 18));
                out.push(b64url_char(triple >> 12));
                out.push(b64url_char(triple >> 6));
                out.push(b64url_char(triple));
            }
            [b0, b1] => {
                let triple = (u32::from(b0) << 16) | (u32::from(b1) << 8);
                out.push(b64url_char(triple >> 18));
                out.push(b64url_char(triple >> 12));
                out.push(b64url_char(triple >> 6));
            }
            [b0] => {
                let triple = u32::from(b0) << 16;
                out.push(b64url_char(triple >> 18));
                out.push(b64url_char(triple >> 12));
            }
            _ => {}
        }
    }
    out
}

/// RFC 7636 PKCE verifier and `S256` challenge pair.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PkceChallengePair {
    /// High-entropy code verifier (43..=128 URL-safe chars).
    pub code_verifier: String,
    /// `BASE64URL_NO_PAD(SHA256(code_verifier))`.
    pub code_challenge: String,
    /// Challenge method (`"S256"`).
    pub challenge_method: String,
}

impl PkceChallengePair {
    /// Generate a fresh 384-bit OS-CSPRNG PKCE `S256` challenge pair (`SEC-03`).
    #[must_use]
    pub fn generate() -> Self {
        let mut raw = [0_u8; 48];
        fill_os_csprng(&mut raw);
        let verifier = base64url_encode_no_pad(&raw);
        Self::from_verifier(verifier)
    }

    /// Construct a PKCE `S256` challenge pair from a known `code_verifier`.
    #[must_use]
    pub fn from_verifier(code_verifier: String) -> Self {
        let digest = Sha256::digest(code_verifier.as_bytes());
        let code_challenge = base64url_encode_no_pad(&digest);
        Self {
            code_verifier,
            code_challenge,
            challenge_method: PKCE_CHALLENGE_METHOD_S256.to_owned(),
        }
    }
}

fn fill_os_csprng(buf: &mut [u8]) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        if let Err(err) = rustls::crypto::aws_lc_rs::default_provider()
            .secure_random
            .fill(buf)
        {
            tracing::error!(error = ?err, "OS CSPRNG fill failed in oauth_pkce");
            #[cfg(unix)]
            {
                use std::io::Read as _;
                match std::fs::File::open("/dev/urandom") {
                    Ok(mut urandom) => {
                        if let Err(read_err) = urandom.read_exact(buf) {
                            tracing::error!(error = %read_err, "/dev/urandom fallback read failed");
                        }
                    }
                    Err(open_err) => {
                        tracing::error!(error = %open_err, "opening /dev/urandom fallback failed");
                    }
                }
            }
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        if let Err(err) = getrandom::getrandom(buf) {
            tracing::error!(error = ?err, "wasm32 getrandom failed in oauth_pkce");
        }
    }
}

fn constant_time_str_eq(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len() != bb.len() {
        return false;
    }
    let mut diff = 0_u8;
    for (&x, &y) in ab.iter().zip(bb.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// RFC 8414 OAuth 2.0 Authorization Server Metadata document.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OAuthServerMetadata {
    /// Authorization server issuer identifier URL.
    pub issuer: String,
    /// URL of the authorization server's authorization endpoint.
    pub authorization_endpoint: String,
    /// URL of the authorization server's token endpoint.
    pub token_endpoint: String,
    /// Optional RFC 7591 dynamic client registration endpoint URL.
    #[serde(default)]
    pub registration_endpoint: Option<String>,
    /// Optional token revocation endpoint URL.
    #[serde(default)]
    pub revocation_endpoint: Option<String>,
    /// Supported OAuth scopes.
    #[serde(default)]
    pub scopes_supported: Vec<String>,
    /// Supported PKCE challenge methods (`["S256"]`).
    #[serde(default)]
    pub code_challenge_methods_supported: Vec<String>,
}

/// RFC 7591 Dynamic Client Registration request payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DynamicClientRegistrationRequest {
    /// Human-readable client name (`"flm-mcp-client"`).
    pub client_name: String,
    /// Loopback redirect URIs (`["http://127.0.0.1:<port>/oauth/callback"]`).
    pub redirect_uris: Vec<String>,
    /// Requested OAuth 2.0 grant types.
    pub grant_types: Vec<String>,
    /// Requested OAuth 2.0 response types.
    pub response_types: Vec<String>,
    /// Authentication method for the token endpoint (`"none"` for public PKCE clients).
    pub token_endpoint_auth_method: String,
}

/// RFC 7591 Dynamic Client Registration response payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DynamicClientRegistrationResponse {
    /// Dynamically issued OAuth 2.0 client identifier.
    pub client_id: String,
    /// Optional client secret if issued by the server.
    #[serde(default)]
    pub client_secret: Option<String>,
    /// Registered redirect URIs echoed by the server.
    #[serde(default)]
    pub redirect_uris: Vec<String>,
}

/// Token response returned by `POST /token`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OAuthTokenResponse {
    /// Issued Bearer access token.
    pub access_token: String,
    /// Token type (`"Bearer"`).
    #[serde(default = "default_bearer_token_type")]
    pub token_type: String,
    /// Optional lifetime in seconds.
    #[serde(default)]
    pub expires_in: Option<u64>,
    /// Optional refresh token for offline renewal.
    #[serde(default)]
    pub refresh_token: Option<String>,
    /// Granted scope list.
    #[serde(default)]
    pub scope: Option<String>,
}

fn default_bearer_token_type() -> String {
    "Bearer".to_owned()
}

/// Persisted OAuth 2.0 PKCE credential record for an MCP server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OAuthTokenCredential {
    /// Target MCP server identifier.
    pub server: String,
    /// Authorization server issuer URL.
    pub issuer: String,
    /// Dynamically registered or configured `client_id`.
    pub client_id: String,
    /// Token endpoint used for refresh.
    pub token_endpoint: String,
    /// Active access token.
    pub access_token: String,
    /// Optional refresh token.
    pub refresh_token: Option<String>,
    /// Token type (`"Bearer"`).
    pub token_type: String,
    /// Optional lifetime in seconds.
    pub expires_in: Option<u64>,
    /// UNIX timestamp (seconds) when the token was obtained.
    pub obtained_at_epoch_secs: u64,
    /// Optional scope string.
    pub scope: Option<String>,
}

/// Callback query parameters captured by [`LoopbackOAuthCallbackServer`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OAuthCallbackReceipt {
    /// Authorization code returned by the `IdP`.
    pub code: String,
    /// State parameter verified against CSRF token.
    pub state: String,
}

/// Ephemeral loopback HTTP listener bound to `127.0.0.1:0/oauth/callback`.
#[derive(Debug)]
pub struct LoopbackOAuthCallbackServer {
    #[cfg(not(target_arch = "wasm32"))]
    listener: TcpListener,
    local_addr: SocketAddr,
}

impl LoopbackOAuthCallbackServer {
    /// Bind an ephemeral loopback listener on `127.0.0.1:0`.
    ///
    /// # Errors
    /// Returns [`McpError`] if binding `127.0.0.1:0` fails.
    pub async fn bind() -> Result<Self, McpError> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let listener = TcpListener::bind("127.0.0.1:0")
                .await
                .map_err(|e| oauth_io_err(e.to_string()))?;
            let local_addr = listener
                .local_addr()
                .map_err(|e| oauth_io_err(e.to_string()))?;
            Ok(Self {
                listener,
                local_addr,
            })
        }
        #[cfg(target_arch = "wasm32")]
        {
            Err(oauth_io_err(
                "Loopback TCP OAuth callback server is not available on wasm32",
            ))
        }
    }

    /// Return the bound loopback socket address (`127.0.0.1:<port>`).
    #[must_use]
    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Return the full loopback redirect URI (`http://127.0.0.1:<port>/oauth/callback`).
    #[must_use]
    pub fn redirect_uri(&self) -> String {
        format!(
            "http://127.0.0.1:{}{OAUTH_CALLBACK_PATH}",
            self.local_addr.port()
        )
    }

    /// Wait for the authorization redirect callback, validate `expected_state`, and return the code.
    ///
    /// # Errors
    /// Returns [`McpError`] on timeout, malformed request, or CSRF `state` mismatch.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn wait_for_callback(
        self,
        expected_state: &str,
        timeout: Duration,
    ) -> Result<OAuthCallbackReceipt, McpError> {
        let accept_fut = async {
            loop {
                let (mut stream, _) = self
                    .listener
                    .accept()
                    .await
                    .map_err(|e| oauth_io_err(e.to_string()))?;
                let mut buf = vec![0u8; 4096];
                let n = oauth_timeout("OAuth callback read", stream.read(&mut buf)).await?;
                if n == 0 {
                    continue;
                }
                let req_text = String::from_utf8_lossy(buf.get(..n).unwrap_or(&buf));
                let first_line = req_text.lines().next().unwrap_or("");
                let Some(path_and_query) = first_line.split_whitespace().nth(1) else {
                    continue;
                };
                let (req_path, query) = match path_and_query.split_once('?') {
                    Some((p, q)) => (p, q),
                    None => (path_and_query, ""),
                };
                if req_path != OAUTH_CALLBACK_PATH {
                    let not_found =
                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                    if let Err(write_err) = stream.write_all(not_found).await {
                        tracing::debug!(
                            error = %write_err,
                            path = %req_path,
                            "Failed writing 404 to non-callback loopback request"
                        );
                    }
                    continue;
                }

                let mut code = None;
                let mut state = None;
                for pair in query.split('&') {
                    if let Some((k, v)) = pair.split_once('=') {
                        let decoded = percent_decode(v);
                        match k {
                            "code" => code = Some(decoded),
                            "state" => state = Some(decoded),
                            _ => {}
                        }
                    }
                }

                let code = code.ok_or_else(|| {
                    oauth_proto_err("OAuth callback missing 'code' query parameter".to_owned())
                })?;
                let state = state.ok_or_else(|| {
                    oauth_proto_err("OAuth callback missing 'state' query parameter".to_owned())
                })?;

                if !constant_time_str_eq(&state, expected_state) {
                    let err_body = "<html><body><h1>OAuth State Mismatch</h1></body></html>";
                    let resp = format!(
                        "HTTP/1.1 400 Bad Request\r\nContent-Type: text/html\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        err_body.len(),
                        err_body
                    );
                    if let Err(write_err) = stream.write_all(resp.as_bytes()).await {
                        tracing::debug!("Failed writing OAuth error response: {write_err}");
                    }
                    return Err(oauth_proto_err(
                        "OAuth callback CSRF state mismatch (state values redacted)".to_owned(),
                    ));
                }

                let ok_body = "<html><body><h1>FerrisLM MCP Authentication Complete</h1><p>You may close this window.</p></body></html>";
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    ok_body.len(),
                    ok_body
                );
                stream
                    .write_all(resp.as_bytes())
                    .await
                    .map_err(|e| oauth_io_err(e.to_string()))?;
                stream
                    .flush()
                    .await
                    .map_err(|e| oauth_io_err(e.to_string()))?;

                return Ok(OAuthCallbackReceipt { code, state });
            }
        };

        tokio::time::timeout(timeout, accept_fut)
            .await
            .map_err(|elapsed| {
                oauth_proto_err(format!(
                    "Timed out after {elapsed} waiting for loopback OAuth callback"
                ))
            })?
    }

    /// Wait for the authorization redirect callback on `wasm32` (returns an unsupported-platform error).
    ///
    /// # Errors
    /// Always returns [`McpError::Transport`] on `wasm32`.
    #[cfg(target_arch = "wasm32")]
    pub async fn wait_for_callback(
        self,
        _expected_state: &str,
        _timeout: Duration,
    ) -> Result<OAuthCallbackReceipt, McpError> {
        Err(oauth_io_err(
            "Loopback TCP OAuth callback server is not available on wasm32",
        ))
    }
}

fn percent_encode(input: &str) -> String {
    const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(input.len() + 8);
    for b in input.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(char::from(b));
        } else {
            out.push('%');
            out.push(char::from(
                HEX_UPPER.get(usize::from(b >> 4)).copied().unwrap_or(b'0'),
            ));
            out.push(char::from(
                HEX_UPPER
                    .get(usize::from(b & 0x0F))
                    .copied()
                    .unwrap_or(b'0'),
            ));
        }
    }
    out
}

#[cfg(not(target_arch = "wasm32"))]
fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while let Some(&b) = bytes.get(i) {
        if b == b'%'
            && let (Some(&b_hi), Some(&b_lo)) = (bytes.get(i + 1), bytes.get(i + 2))
            && let (Some(h), Some(l)) =
                (char::from(b_hi).to_digit(16), char::from(b_lo).to_digit(16))
            && let Ok(decoded) = u8::try_from((h << 4) | l)
        {
            out.push(decoded);
            i += 3;
            continue;
        } else if b == b'+' {
            out.push(b' ');
            i += 1;
            continue;
        }
        out.push(b);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[cfg(not(target_arch = "wasm32"))]
fn is_literal_loopback_oauth_host(host: &str) -> bool {
    let lower = host.trim().trim_end_matches('.').to_ascii_lowercase();
    lower == "127.0.0.1" || lower == "::1" || lower == "localhost"
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_oauth_port_1_to_65535(url: &str, port_s: &str) -> Result<u16, McpError> {
    let parsed_port = port_s
        .parse::<u16>()
        .map_err(|e| oauth_proto_err(format!("Invalid port in '{url}': {e}")))?;
    if parsed_port == 0 {
        return Err(oauth_proto_err(format!(
            "Invalid port 0 in '{url}': port must be in 1..=65535"
        )));
    }
    Ok(parsed_port)
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_http_url(url: &str) -> Result<(bool, String, u16, String), McpError> {
    if url.chars().any(|c| c.is_control() || c.is_whitespace()) || url.contains('\\') {
        return Err(oauth_proto_err(format!(
            "Invalid HTTP URL '{url}': contains whitespace, backslash, or control characters"
        )));
    }
    let (is_tls, stripped, default_port) = if let Some(rest) = url.strip_prefix("https://") {
        (true, rest, 443_u16)
    } else if let Some(rest) = url.strip_prefix("http://") {
        (false, rest, 80_u16)
    } else {
        return Err(oauth_proto_err(format!("Invalid HTTP URL '{url}'")));
    };
    let (host_port, raw_tail) = match stripped.find(['/', '?', '#', '\\']) {
        Some(idx) => (&stripped[..idx], &stripped[idx..]),
        None => (stripped, "/"),
    };
    let tail_no_frag = raw_tail.split_once('#').map_or(raw_tail, |(p, _)| p);
    let path = if tail_no_frag.is_empty() {
        "/".to_owned()
    } else if tail_no_frag.starts_with('/') {
        tail_no_frag.to_owned()
    } else {
        format!("/{tail_no_frag}")
    };
    if host_port.is_empty() || host_port.contains('@') {
        return Err(oauth_proto_err(format!("Invalid authority in '{url}'")));
    }
    let (host, port) = if host_port.contains(']') || host_port.starts_with('[') {
        if !host_port.starts_with('[') {
            return Err(oauth_proto_err(format!(
                "Invalid IPv6 bracket authority in '{url}'"
            )));
        }
        let Some(bracket_end) = host_port.find(']') else {
            return Err(oauth_proto_err(format!(
                "Unterminated IPv6 bracket in '{url}'"
            )));
        };
        let host_v6 = &host_port[1..bracket_end];
        if host_v6.is_empty() {
            return Err(oauth_proto_err(format!("Empty IPv6 literal in '{url}'")));
        }
        if let Err(v6_err) = host_v6.parse::<std::net::Ipv6Addr>() {
            return Err(oauth_proto_err(format!(
                "Invalid IPv6 literal in '{url}': {v6_err}"
            )));
        }
        let after = &host_port[bracket_end + 1..];
        let parsed_port = if after.is_empty() {
            default_port
        } else if let Some(port_s) = after.strip_prefix(':') {
            parse_oauth_port_1_to_65535(url, port_s)?
        } else {
            return Err(oauth_proto_err(format!(
                "Trailing garbage after IPv6 literal in '{url}'"
            )));
        };
        (host_v6.to_owned(), parsed_port)
    } else if let Some((h, p)) = host_port.rsplit_once(':') {
        if h.is_empty() || h.contains(':') || h.contains('[') {
            return Err(oauth_proto_err(format!("Invalid host in '{url}'")));
        }
        let parsed_port = parse_oauth_port_1_to_65535(url, p)?;
        (h.to_owned(), parsed_port)
    } else {
        if host_port.contains('[') {
            return Err(oauth_proto_err(format!("Invalid host in '{url}'")));
        }
        (host_port.to_owned(), default_port)
    };
    if host.is_empty() {
        return Err(oauth_proto_err(format!("Empty host in '{url}'")));
    }
    Ok((is_tls, host, port, path))
}

#[cfg(not(target_arch = "wasm32"))]
fn validate_oauth_endpoint_policy_ext(
    url: &str,
    allow_loopback_host: bool,
    allow_plaintext_loopback: bool,
) -> Result<(bool, String, u16, String), McpError> {
    let (is_tls, host, port, path) = parse_http_url(url)?;
    let is_loopback_host = is_literal_loopback_oauth_host(&host);
    if !(is_tls || allow_plaintext_loopback && is_loopback_host) {
        return Err(oauth_proto_err(format!(
            "OAuth endpoint '{url}' must use https:// (plaintext http:// downgrade or non-loopback http:// is forbidden)"
        )));
    }
    let effective_allow_loopback = allow_loopback_host && is_loopback_host;
    if !effective_allow_loopback && flm_config::is_ssrf_blocked_hostname(&host) {
        return Err(oauth_proto_err(format!(
            "SSRF protection blocked OAuth endpoint '{url}' hostname '{host}'"
        )));
    }
    if let Some(ip) = flm_config::ssrf::parse_ip_or_numeric_host(&host)
        && flm_config::ssrf::is_ssrf_blocked_ip_with_options(&ip, effective_allow_loopback)
    {
        return Err(oauth_proto_err(format!(
            "SSRF protection blocked OAuth endpoint '{url}' IP '{ip}'"
        )));
    }
    Ok((is_tls, host, port, path))
}

#[cfg(not(target_arch = "wasm32"))]
async fn simple_http_request(
    method: &str,
    url: &str,
    content_type: Option<&str>,
    body: Option<&str>,
) -> Result<(u16, String), McpError> {
    const MAX_OAUTH_HTTP_RESPONSE_BYTES: u64 = 4 * 1024 * 1024;
    let (_pre_tls, pre_host, _pre_port, _pre_path) = parse_http_url(url)?;
    let allow_loopback = is_literal_loopback_oauth_host(&pre_host);
    let (is_tls, host, port, path) =
        validate_oauth_endpoint_policy_ext(url, allow_loopback, allow_loopback)?;
    if let Some(ct) = content_type
        && ct.chars().any(|c| matches!(c, '\r' | '\n' | '\0'))
    {
        return Err(oauth_proto_err(
            "Invalid CR/LF in Content-Type header".to_owned(),
        ));
    }
    let resolved_addrs: Vec<SocketAddr> =
        oauth_timeout("DNS lookup", tokio::net::lookup_host((host.as_str(), port)))
            .await?
            .collect();
    if resolved_addrs.is_empty() {
        return Err(oauth_io_err(format!(
            "DNS lookup returned no addresses for {host}:{port}"
        )));
    }
    for sock_addr in &resolved_addrs {
        if flm_config::ssrf::is_ssrf_blocked_ip_with_options(&sock_addr.ip(), allow_loopback) {
            return Err(oauth_proto_err(format!(
                "SSRF protection blocked OAuth endpoint '{url}' resolved IP {}",
                sock_addr.ip()
            )));
        }
    }
    let tcp = oauth_timeout("TCP connect", TcpStream::connect(&resolved_addrs[..])).await?;
    let mut stream = if is_tls {
        let connector =
            tokio_rustls::TlsConnector::from(crate::tools::http::client::get_tls_config());
        let server_name = rustls::pki_types::ServerName::try_from(host.clone())
            .map_err(|e| oauth_proto_err(format!("Invalid TLS server name '{host}': {e}")))?;
        let tls_stream =
            oauth_timeout("TLS handshake", connector.connect(server_name, tcp)).await?;
        crate::tools::http::client::HttpStream::Tls(Box::new(tls_stream))
    } else {
        crate::tools::http::client::HttpStream::Plain(tcp)
    };

    let payload = body.unwrap_or("");
    let content_type_hdr =
        content_type.map_or_else(String::new, |ct| format!("Content-Type: {ct}\r\n"));
    let host_hdr = crate::tools::http::format_http_host_header(
        &host,
        port,
        (is_tls && port == 443) || (!is_tls && port == 80),
    );
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {host_hdr}\r\nAccept: application/json\r\n{content_type_hdr}Content-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    oauth_timeout("OAuth HTTP write", stream.write_all(req.as_bytes())).await?;
    oauth_timeout("OAuth HTTP flush", stream.flush()).await?;

    let mut raw_resp = Vec::new();
    let read_len = oauth_timeout(
        "OAuth HTTP read",
        (&mut stream)
            .take(MAX_OAUTH_HTTP_RESPONSE_BYTES + 1)
            .read_to_end(&mut raw_resp),
    )
    .await?;
    let exceeded_cap = match u64::try_from(read_len) {
        Ok(n) => n > MAX_OAUTH_HTTP_RESPONSE_BYTES,
        Err(conv_err) => {
            tracing::warn!(error = %conv_err, "OAuth response read_len exceeded u64");
            true
        }
    };
    if exceeded_cap {
        return Err(oauth_proto_err(format!(
            "OAuth HTTP response exceeded {MAX_OAUTH_HTTP_RESPONSE_BYTES} bytes"
        )));
    }
    let resp_str = String::from_utf8_lossy(&raw_resp);
    let (headers, resp_body) = resp_str
        .split_once("\r\n\r\n")
        .or_else(|| resp_str.split_once("\n\n"))
        .ok_or_else(|| oauth_proto_err("Malformed HTTP response headers".to_owned()))?;
    let status_line = headers.lines().next().unwrap_or("");
    let mut status_parts = status_line.split_whitespace();
    let status_code = match status_parts.next() {
        Some(proto) if proto.starts_with("HTTP/1.") => status_parts.next(),
        _ => None,
    }
    .and_then(|s| match s.parse::<u16>() {
        Ok(v) => Some(v),
        Err(err) => {
            tracing::debug!(error = %err, input = %s, "failed to parse HTTP status code");
            None
        }
    })
    .ok_or_else(|| oauth_proto_err(format!("Invalid HTTP status line '{status_line}'")))?;
    Ok((status_code, resp_body.trim().to_owned()))
}

#[cfg(target_arch = "wasm32")]
async fn simple_http_request(
    _method: &str,
    _url: &str,
    _content_type: Option<&str>,
    _body: Option<&str>,
) -> Result<(u16, String), McpError> {
    Err(oauth_io_err(
        "Raw TCP OAuth HTTP requests are not available on wasm32",
    ))
}

mod credential_store;
pub use credential_store::*;
