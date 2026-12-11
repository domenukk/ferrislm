//! HTTP/HTTPS transport and `GITHUB_TOKEN` host-pinning helpers for `pr_github` (`B-12`).

#![forbid(unsafe_code)]

use serde::Serialize;
use serde_json::Value;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
};

const OFFICIAL_GITHUB_API_HOST: &str = "api.github.com";
const GITHUB_API_CONNECT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(15);
const GITHUB_API_REQUEST_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);
const MAX_GITHUB_API_RESPONSE_BYTES: u64 = 8 * 1024 * 1024;

fn parse_loopback_http(url: &str) -> Option<(String, u16, String)> {
    let rest = url.strip_prefix("http://")?;
    let (host_port, path) = match rest.split_once('/') {
        Some((hp, p)) => (hp, format!("/{p}")),
        None => (rest, "/".to_owned()),
    };
    let (host, port_str) = host_port.split_once(':')?;
    let port = match port_str.parse::<u16>() {
        Ok(p) => p,
        Err(err) => {
            tracing::debug!(error = %err, input = %port_str, "failed parsing port in loopback HTTP URL");
            return None;
        }
    };
    Some((host.to_owned(), port, path))
}

fn parse_http_json_response(url: &str, raw_response: &str) -> Result<Value, String> {
    let (headers, body) = raw_response
        .split_once("\r\n\r\n")
        .or_else(|| raw_response.split_once("\n\n"))
        .ok_or_else(|| format!("Malformed HTTP response from '{url}'"))?;
    if let Some(status_line) = headers.lines().next()
        && let Some(code_str) = status_line.split_whitespace().nth(1)
        && let Ok(status_code) = code_str.parse::<u16>()
        && !(200..300).contains(&status_code)
    {
        return Err(format!("HTTP {status_code} from '{url}': {}", body.trim()));
    }
    serde_json::from_str(body.trim()).map_err(|e| format!("JSON parse error from '{url}': {e}"))
}

fn resolve_github_auth_token() -> Option<String> {
    for var in ["GITHUB_TOKEN", "GH_TOKEN"] {
        match std::env::var(var) {
            Ok(val) => {
                let trimmed = val.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_owned());
                }
            }
            Err(err) => {
                tracing::trace!(var, error = %err, "GitHub auth env var not set");
            }
        }
    }
    None
}

/// Determines whether `GITHUB_TOKEN` / `GH_TOKEN` may be attached to `url` (`B-12`).
///
/// Strictly requires `https://` and pins to `api.github.com` unless `allow_custom_api_token` is explicitly enabled.
#[must_use]
pub fn should_attach_github_token(url: &str, allow_custom_api_token: bool) -> bool {
    let trimmed = url.trim();
    if !trimmed.to_ascii_lowercase().starts_with("https://") {
        return false;
    }
    let Some(host) = flm_serve::config::extract_host_from_url(trimmed) else {
        return false;
    };
    host.eq_ignore_ascii_case(OFFICIAL_GITHUB_API_HOST) || allow_custom_api_token
}

pub(super) async fn http_get_json(
    url: &str,
    allow_custom_api_token: bool,
) -> Result<Value, String> {
    if url.trim().to_ascii_lowercase().starts_with("https://") {
        if flm_serve::config::extract_host_from_url(url).is_none() {
            return Err(format!("Invalid HTTPS GitHub API URL '{url}'"));
        }
        flm_serve::ensure_rustls_crypto_provider();
        let client = reqwest::Client::builder()
            .user_agent("flm-cli")
            .connect_timeout(GITHUB_API_CONNECT_TIMEOUT)
            .timeout(GITHUB_API_REQUEST_TIMEOUT)
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|e| format!("Failed building HTTPS client: {e}"))?;
        let mut req = client.get(url).header("Accept", "application/json");
        if should_attach_github_token(url, allow_custom_api_token)
            && let Some(tok) = resolve_github_auth_token()
        {
            req = req.bearer_auth(tok);
        }
        let resp = req
            .send()
            .await
            .map_err(|e| format!("HTTPS GET failed for '{url}': {e}"))?;
        let status = resp.status();
        let body_text = resp
            .text()
            .await
            .map_err(|e| format!("Failed reading HTTPS body from '{url}': {e}"))?;
        if !status.is_success() {
            return Err(format!(
                "HTTP {} from '{url}': {}",
                status.as_u16(),
                body_text.trim()
            ));
        }
        return serde_json::from_str(body_text.trim())
            .map_err(|e| format!("JSON parse error from '{url}': {e}"));
    }
    let Some((host, port, path)) = parse_loopback_http(url) else {
        return Err(format!("Unsupported or non-loopback URL '{url}'"));
    };
    if !flm_serve::config::is_loopback_host(&host) {
        return Err(format!(
            "Refusing cleartext HTTP GitHub API request to non-loopback host '{host}'"
        ));
    }
    let mut stream = tokio::time::timeout(
        GITHUB_API_CONNECT_TIMEOUT,
        TcpStream::connect((host.as_str(), port)),
    )
    .await
    .map_err(|elapsed| format!("Connect timeout to {host}:{port}: {elapsed}"))?
    .map_err(|e| format!("Connect error to {host}:{port}: {e}"))?;
    let req = format!(
        "GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nUser-Agent: flm-cli\r\nAccept: application/json\r\nConnection: close\r\n\r\n"
    );
    let buf = tokio::time::timeout(GITHUB_API_REQUEST_TIMEOUT, async {
        stream
            .write_all(req.as_bytes())
            .await
            .map_err(|e| format!("Write error: {e}"))?;
        let mut out = Vec::new();
        stream
            .take(MAX_GITHUB_API_RESPONSE_BYTES)
            .read_to_end(&mut out)
            .await
            .map_err(|e| format!("Read error: {e}"))?;
        Ok::<Vec<u8>, String>(out)
    })
    .await
    .map_err(|elapsed| format!("Request timeout for '{url}': {elapsed}"))??;
    let text = String::from_utf8_lossy(&buf);
    parse_http_json_response(url, &text)
}

pub(super) async fn http_post_json<T: Serialize + Sync + ?Sized>(
    url: &str,
    payload: &T,
    allow_custom_api_token: bool,
) -> Result<Value, String> {
    if url.trim().to_ascii_lowercase().starts_with("https://") {
        if flm_serve::config::extract_host_from_url(url).is_none() {
            return Err(format!("Invalid HTTPS GitHub API URL '{url}'"));
        }
        flm_serve::ensure_rustls_crypto_provider();
        let client = reqwest::Client::builder()
            .user_agent("flm-cli")
            .connect_timeout(GITHUB_API_CONNECT_TIMEOUT)
            .timeout(GITHUB_API_REQUEST_TIMEOUT)
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|e| format!("Failed building HTTPS client: {e}"))?;
        let mut req = client.post(url).json(payload);
        if should_attach_github_token(url, allow_custom_api_token)
            && let Some(tok) = resolve_github_auth_token()
        {
            req = req.bearer_auth(tok);
        }
        let resp = req
            .send()
            .await
            .map_err(|e| format!("HTTPS POST failed for '{url}': {e}"))?;
        let status = resp.status();
        let body_text = resp
            .text()
            .await
            .map_err(|e| format!("Failed reading HTTPS response from '{url}': {e}"))?;
        if !status.is_success() {
            return Err(format!(
                "HTTP {} from '{url}': {}",
                status.as_u16(),
                body_text.trim()
            ));
        }
        return serde_json::from_str(body_text.trim())
            .map_err(|e| format!("JSON parse error from '{url}': {e}"));
    }
    let Some((host, port, path)) = parse_loopback_http(url) else {
        return Err(format!("Unsupported or non-loopback URL '{url}'"));
    };
    if !flm_serve::config::is_loopback_host(&host) {
        return Err(format!(
            "Refusing cleartext HTTP GitHub API POST to non-loopback host '{host}'"
        ));
    }
    let body_str = serde_json::to_string(payload).map_err(|e| e.to_string())?;
    let mut stream = tokio::time::timeout(
        GITHUB_API_CONNECT_TIMEOUT,
        TcpStream::connect((host.as_str(), port)),
    )
    .await
    .map_err(|elapsed| format!("Connect timeout to {host}:{port}: {elapsed}"))?
    .map_err(|e| format!("Connect error to {host}:{port}: {e}"))?;
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {host}:{port}\r\nUser-Agent: flm-cli\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body_str.len(),
        body_str
    );
    let buf = tokio::time::timeout(GITHUB_API_REQUEST_TIMEOUT, async {
        stream
            .write_all(req.as_bytes())
            .await
            .map_err(|e| format!("Write error: {e}"))?;
        let mut out = Vec::new();
        stream
            .take(MAX_GITHUB_API_RESPONSE_BYTES)
            .read_to_end(&mut out)
            .await
            .map_err(|e| format!("Read error: {e}"))?;
        Ok::<Vec<u8>, String>(out)
    })
    .await
    .map_err(|elapsed| format!("Request timeout for '{url}': {elapsed}"))??;
    let text = String::from_utf8_lossy(&buf);
    parse_http_json_response(url, &text)
}
