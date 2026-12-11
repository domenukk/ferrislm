//! Configuration validation and resolution helpers.
//!
//! Enforces AGENTS.md §4, §6, and `docs/design/serve.md` §16.7 for security posture.

#![forbid(unsafe_code)]

use std::{net::IpAddr, path::PathBuf};

use crate::{
    config::ServeOptions,
    error::{ApiError, ConfigError},
    names,
};

/// Extract the hostname or IP component from a URL string using strict RFC 3986 / WHATWG validation.
///
/// Rejects URLs containing raw `'\\'` in the authority, embedded `username`/`password` userinfo (`@`),
/// whitespace/control characters, invalid ports, or schemes outside `http`, `https`, `ws`, and `wss`
/// (matched case-insensitively, `B-03`).
#[must_use]
pub fn extract_host_from_url(url: &str) -> Option<&str> {
    let trimmed = url.trim();
    if trimmed.is_empty() || trimmed.bytes().any(|b| b <= 0x20 || b == 0x7f) {
        return None;
    }
    let (scheme, after_scheme) = trimmed.split_once("://")?;
    if !scheme.eq_ignore_ascii_case("http")
        && !scheme.eq_ignore_ascii_case("https")
        && !scheme.eq_ignore_ascii_case("ws")
        && !scheme.eq_ignore_ascii_case("wss")
    {
        return None;
    }

    let authority = after_scheme.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() || authority.contains('\\') || authority.contains('@') {
        return None;
    }

    let extracted = if authority.starts_with('[') {
        let end_bracket = authority.find(']')?;
        let bracketed_host = authority.get(..=end_bracket)?;
        let inner_v6 = authority.get(1..end_bracket)?;
        match inner_v6.parse::<std::net::Ipv6Addr>() {
            Ok(_addr) => {}
            Err(err) => {
                tracing::trace!(error = %err, "invalid bracketed IPv6 literal in URL");
                return None;
            }
        }
        let after_bracket = authority.get(end_bracket + 1..).unwrap_or("");
        if !after_bracket.is_empty() {
            let port_str = after_bracket.strip_prefix(':')?;
            if port_str.is_empty() {
                return None;
            }
            match port_str.parse::<u16>() {
                Ok(_port) => {}
                Err(err) => {
                    tracing::trace!(error = %err, "invalid port in bracketed URL");
                    return None;
                }
            }
        }
        bracketed_host
    } else {
        if authority.contains('[') || authority.contains(']') {
            return None;
        }
        if let Some((host, port_str)) = authority.split_once(':') {
            if host.is_empty() || port_str.is_empty() || port_str.contains(':') {
                return None;
            }
            match port_str.parse::<u16>() {
                Ok(_port) => {}
                Err(err) => {
                    tracing::trace!(error = %err, "invalid port in URL authority");
                    return None;
                }
            }
            host
        } else {
            authority
        }
    };

    #[cfg(feature = "client")]
    {
        let parsed = match reqwest::Url::parse(trimmed) {
            Ok(parsed) => parsed,
            Err(err) => {
                tracing::trace!(error = %err, "URL rejected by reqwest::Url::parse");
                return None;
            }
        };
        if !parsed.username().is_empty() || parsed.password().is_some() {
            return None;
        }
        let parsed_host = parsed.host_str()?;
        let norm_parsed = parsed_host
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or(parsed_host);
        let norm_extracted = extracted
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or(extracted);
        if let (Ok(ip_a), Ok(ip_b)) = (
            norm_parsed.parse::<IpAddr>(),
            norm_extracted.parse::<IpAddr>(),
        ) {
            if ip_a != ip_b {
                return None;
            }
        } else if !norm_parsed.eq_ignore_ascii_case(norm_extracted) {
            return None;
        }
    }

    (!extracted.is_empty()).then_some(extracted)
}

/// Check whether the given hostname or IP string corresponds to a loopback interface.
#[must_use]
pub fn is_loopback_host(host: &str) -> bool {
    let trimmed = host.trim();
    let inner = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
    if inner.eq_ignore_ascii_case(names::HOST_LOCALHOST) {
        return true;
    }
    match inner.parse::<IpAddr>() {
        Ok(ip) => ip.is_loopback(),
        Err(err) => {
            tracing::trace!("Host '{host}' is not a raw IP address: {err}");
            false
        }
    }
}

/// Resolve the API key from `--api-key-file` or `FLM_API_KEY` environment variable.
///
/// # Errors
/// Returns [`ConfigError`] if the API key file cannot be read.
pub fn resolve_api_key(options: &ServeOptions) -> Result<Option<String>, ConfigError> {
    if let Some(ref key_path) = options.api_key_file {
        let raw = std::fs::read_to_string(key_path).map_err(|e| {
            ConfigError::Invalid(format!(
                "Failed to read API key file {}: {e}",
                key_path.display()
            ))
        })?;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(ConfigError::Invalid(format!(
                "API key file {} is empty",
                key_path.display()
            )));
        }
        return Ok(Some(trimmed.to_owned()));
    }
    match std::env::var(names::ENV_FLM_API_KEY) {
        Ok(env_key) => {
            let trimmed = env_key.trim();
            if !trimmed.is_empty() {
                return Ok(Some(trimmed.to_owned()));
            }
        }
        Err(std::env::VarError::NotPresent) => {}
        Err(err @ std::env::VarError::NotUnicode(_)) => {
            tracing::warn!("Invalid unicode in {}: {err}", names::ENV_FLM_API_KEY);
        }
    }
    Ok(None)
}

/// Validate TLS configuration options.
///
/// # Errors
/// Returns [`ConfigError`] if only one of `--tls-cert` or `--tls-key` is supplied,
/// or if either file does not exist.
pub fn validate_tls(cert: Option<&PathBuf>, key: Option<&PathBuf>) -> Result<(), ConfigError> {
    match (cert, key) {
        (Some(c), Some(k)) => {
            if !c.exists() {
                return Err(ConfigError::Invalid(format!(
                    "TLS cert file does not exist: {}",
                    c.display()
                )));
            }
            if !k.exists() {
                return Err(ConfigError::Invalid(format!(
                    "TLS key file does not exist: {}",
                    k.display()
                )));
            }
            Ok(())
        }
        (Some(_), None) | (None, Some(_)) => Err(ConfigError::Invalid(
            names::MSG_TLS_CONFIG_INCOMPLETE.to_owned(),
        )),
        (None, None) => Ok(()),
    }
}

/// Validate that a transport URL conforms to security policy (`docs/design/serve.md` §16.7, `L14.20`).
///
/// # Errors
/// Returns [`ApiError::BadRequest`] if plaintext HTTP/WS is used with a non-loopback host
/// and `allow_insecure` is `false`.
pub fn validate_transport_url(url_str: &str, allow_insecure: bool) -> Result<(), ApiError> {
    let trimmed = url_str.trim();
    let Some((scheme, _rest)) = trimmed.split_once("://") else {
        return Err(ApiError::bad_request(
            "URL must begin with http://, https://, ws://, or wss://",
        ));
    };
    let is_https = scheme.eq_ignore_ascii_case("https") || scheme.eq_ignore_ascii_case("wss");
    let is_http = scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("ws");
    if !is_https && !is_http {
        return Err(ApiError::bad_request(
            "URL must begin with http://, https://, ws://, or wss://",
        ));
    }

    let Some(host) = extract_host_from_url(trimmed) else {
        return Err(ApiError::bad_request("Invalid transport URL format"));
    };

    if is_https || is_loopback_host(host) {
        return Ok(());
    }

    if allow_insecure {
        tracing::warn!(
            "Insecure plaintext transport allowed for remote host '{host}' via --allow-insecure-transport"
        );
        Ok(())
    } else {
        Err(ApiError::bad_request(names::MSG_INSECURE_TRANSPORT_REFUSED))
    }
}

/// Validate bind address, CORS wildcard policy, and TLS options.
///
/// # Errors
/// Returns [`ConfigError`] if bind address lacks auth without flag, CORS wildcard is used with API key, or TLS is incomplete.
pub fn validate_options(
    options: &ServeOptions,
    api_key: Option<&str>,
    host: &str,
) -> Result<(), ConfigError> {
    let has_auth =
        api_key.is_some_and(|k| !k.trim().is_empty()) || !options.named_api_keys.is_empty();
    let is_loopback = is_loopback_host(host);
    if !is_loopback && !has_auth && !options.insecure_no_auth {
        return Err(ConfigError::Invalid(format!(
            "Refusing to bind non-loopback address '{host}' without authentication. Specify --api-key-file, set {}=..., configure named_api_keys, or pass --insecure-no-auth",
            names::ENV_FLM_API_KEY
        )));
    }
    if has_auth
        && options
            .cors_origins
            .iter()
            .any(|o| o == names::CORS_ALLOW_ALL)
    {
        return Err(ConfigError::Invalid(
            names::MSG_CORS_WILDCARD_WITH_KEY.to_owned(),
        ));
    }
    if let Some(ref sock_path) = options.unix_socket_path {
        crate::endpoint::validate_unix_socket_path(sock_path)?;
        #[cfg(not(unix))]
        {
            return Err(ConfigError::Invalid(format!(
                "Unix domain socket listener '{}' is only supported on Unix platforms (Linux, macOS, Android, iOS); use loopback TCP (127.0.0.1) on Windows",
                sock_path.display()
            )));
        }
    }
    for peer in &options.cluster_peers {
        validate_transport_url(&peer.url, options.allow_insecure_transport).map_err(|err| {
            ConfigError::Invalid(format!(
                "cluster peer '{}' url '{}': {err}",
                peer.name, peer.url
            ))
        })?;
    }
    validate_tls(options.tls_cert.as_ref(), options.tls_key.as_ref())
}
