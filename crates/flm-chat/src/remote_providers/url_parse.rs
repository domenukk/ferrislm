#![forbid(unsafe_code)]
//! Strictly-typed HTTP/HTTPS authority, path, query, and fragment URL parser for remote providers.
//!
//! Enforces explicit `http://` / `https://` scheme validation, rejects empty authorities (`"https://"`),
//! rejects embedded `@` userinfo credentials (`https://generativelanguage.googleapis.com@evil.com`),
//! validates explicit `:port` values in `1..=65535`, handles bracketed IPv6 literals (`[::1]:8080`),
//! strips at most a single trailing FQDN dot (`.`) on host canonicalization, and preserves `?query`
//! and `#fragment` suffixes across path normalization.

use std::{fmt, net::Ipv6Addr, str::FromStr};

/// Canonical Google Gemini native REST API hostname.
pub const GEMINI_API_HOST: &str = "generativelanguage.googleapis.com";

/// Canonical Anthropic Messages API hostname.
pub const ANTHROPIC_API_HOST: &str = "api.anthropic.com";

/// Canonical `/v1beta` path prefix for bare Google Gemini origins.
pub const GEMINI_V1BETA_PATH_SUFFIX: &str = "/v1beta";

const DEFAULT_HTTP_PORT: u16 = 80;
const DEFAULT_HTTPS_PORT: u16 = 443;

/// Validated HTTP or HTTPS scheme of a provider endpoint URL.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EndpointScheme {
    /// Cleartext `http://` transport.
    Http,
    /// TLS `https://` transport.
    Https,
}

impl EndpointScheme {
    /// Returns the canonical lowercase scheme identifier (`"http"` or `"https"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Http => "http",
            Self::Https => "https",
        }
    }

    /// Returns the standard default TCP port (`80` for HTTP, `443` for HTTPS).
    #[must_use]
    pub const fn default_port(self) -> u16 {
        match self {
            Self::Http => DEFAULT_HTTP_PORT,
            Self::Https => DEFAULT_HTTPS_PORT,
        }
    }
}

/// Structured validation failure returned by [`parse_endpoint_url`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EndpointUrlParseError {
    /// Input URL was empty or whitespace-only.
    EmptyUrl,
    /// Input URL contained whitespace, ASCII control bytes, or backslashes.
    InvalidCharacters,
    /// Input URL omitted `://` or used a scheme other than `http` / `https`.
    UnsupportedScheme(String),
    /// Authority host was missing (e.g. `"https://"` or `"https:///v1"`).
    EmptyHost,
    /// Authority contained `@` userinfo credentials (`user@host`), enabling host-spoofing confusion.
    UserinfoForbidden,
    /// Bracketed IPv6 literal was unclosed or syntactically invalid.
    InvalidIpv6Host(String),
    /// Hostname contained malformed DNS dots or forbidden delimiter characters.
    InvalidHost(String),
    /// Port component was empty, non-numeric, `0`, or `> 65535`.
    InvalidPort(String),
}

impl fmt::Display for EndpointUrlParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyUrl => f.write_str("endpoint URL must not be empty"),
            Self::InvalidCharacters => {
                f.write_str("endpoint URL contains whitespace, control characters, or backslashes")
            }
            Self::UnsupportedScheme(scheme) => write!(
                f,
                "unsupported endpoint URL scheme '{scheme}'; expected http:// or https://"
            ),
            Self::EmptyHost => f.write_str("endpoint URL is missing an authority host"),
            Self::UserinfoForbidden => {
                f.write_str("endpoint URL must not embed '@' userinfo in authority")
            }
            Self::InvalidIpv6Host(detail) => write!(f, "invalid IPv6 host literal: {detail}"),
            Self::InvalidHost(host) => write!(f, "invalid endpoint authority host '{host}'"),
            Self::InvalidPort(port) => {
                write!(f, "invalid endpoint port '{port}'; expected 1..=65535")
            }
        }
    }
}

impl std::error::Error for EndpointUrlParseError {}

/// Validated, structured decomposition of an `http://` or `https://` provider endpoint URL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedEndpointUrl<'a> {
    /// Validated `http` or `https` scheme.
    pub scheme: EndpointScheme,
    /// Canonical lowercase host (with at most one trailing FQDN `.` stripped; bracketed for IPv6).
    pub canonical_host: String,
    /// Explicit validated port in `1..=65535`, if present in the authority.
    pub explicit_port: Option<u16>,
    /// Raw path slice (starting with `'/'`, or `""` when absent), excluding `?query` and `#fragment`.
    pub path: &'a str,
    /// Raw query slice without leading `'?'`, if `'?'` was present before `'#'`.
    pub query: Option<&'a str>,
    /// Raw fragment slice without leading `'#'`, if `'#'` was present.
    pub fragment: Option<&'a str>,
}

impl ParsedEndpointUrl<'_> {
    /// Returns `true` when `canonical_host` is exactly `generativelanguage.googleapis.com`.
    #[must_use]
    pub fn is_gemini_api_host(&self) -> bool {
        self.canonical_host == GEMINI_API_HOST
    }

    /// Returns `true` when `canonical_host` is exactly `api.anthropic.com`.
    #[must_use]
    pub fn is_anthropic_api_host(&self) -> bool {
        self.canonical_host == ANTHROPIC_API_HOST
    }

    /// Returns the host without surrounding IPv6 `[` `]` brackets (for `SocketAddr` / DNS lookup).
    #[must_use]
    pub fn host_without_brackets(&self) -> &str {
        self.canonical_host
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or(self.canonical_host.as_str())
    }

    /// Returns `explicit_port` if specified, or the scheme's default port (`80` / `443`).
    #[must_use]
    pub fn effective_port(&self) -> u16 {
        self.explicit_port
            .unwrap_or_else(|| self.scheme.default_port())
    }

    /// Returns `true` when `canonical_host` refers to a loopback address (`localhost`, `127.0.0.0/8`,
    /// `[::1]`, `[::ffff:127.0.0.1]`, or an alternative numeric loopback literal).
    #[must_use]
    pub fn is_loopback_host(&self) -> bool {
        let unbracketed = self.host_without_brackets();
        if unbracketed == flm_config::security::HOST_LOCALHOST {
            return true;
        }
        match flm_config::security::parse_ip_or_numeric_host(unbracketed) {
            Some(std::net::IpAddr::V4(v4)) => v4.is_loopback(),
            Some(std::net::IpAddr::V6(v6)) => {
                v6.is_loopback() || v6.to_ipv4_mapped().is_some_and(|v4| v4.is_loopback())
            }
            None => false,
        }
    }

    /// Reconstructs the canonicalized URL preserving `path`, `query`, and `fragment`.
    #[must_use]
    pub fn to_normalized_url(&self) -> String {
        self.format_with_path(self.path)
    }

    /// Returns the path with repeated trailing `'/'` characters collapsed (`""` for bare origin).
    #[must_use]
    pub fn normalized_path(&self) -> String {
        let stripped = self.path.trim_end_matches('/');
        stripped.to_owned()
    }

    /// Reconstructs the URL using `target_path` while preserving the original `?query` and `#fragment`.
    #[must_use]
    pub fn format_with_path(&self, target_path: &str) -> String {
        self.format_with_parts(target_path, self.query, self.fragment)
    }

    /// Reconstructs the URL with explicit `target_path`, `query`, and `fragment` components.
    #[must_use]
    pub fn format_with_parts(
        &self,
        target_path: &str,
        query: Option<&str>,
        fragment: Option<&str>,
    ) -> String {
        let mut out = String::with_capacity(
            self.scheme.as_str().len() + 3 + self.canonical_host.len() + target_path.len() + 32,
        );
        out.push_str(self.scheme.as_str());
        out.push_str("://");
        out.push_str(&self.canonical_host);
        if let Some(port) = self.explicit_port {
            out.push(':');
            out.push_str(&port.to_string());
        }
        if !target_path.is_empty() {
            if !target_path.starts_with('/') {
                out.push('/');
            }
            out.push_str(target_path);
        }
        if let Some(q) = query {
            out.push('?');
            out.push_str(q);
        }
        if let Some(frag) = fragment {
            out.push('#');
            out.push_str(frag);
        }
        out
    }
}

fn parse_validated_port(port_str: &str) -> Result<u16, EndpointUrlParseError> {
    if port_str.is_empty() || !port_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(EndpointUrlParseError::InvalidPort(port_str.to_owned()));
    }
    let port = port_str
        .parse::<u16>()
        .map_err(|_overflow| EndpointUrlParseError::InvalidPort(port_str.to_owned()))?;
    if port == 0 {
        return Err(EndpointUrlParseError::InvalidPort(port_str.to_owned()));
    }
    Ok(port)
}

fn parse_authority_host_and_port(
    authority: &str,
) -> Result<(String, Option<u16>), EndpointUrlParseError> {
    if authority.is_empty() {
        return Err(EndpointUrlParseError::EmptyHost);
    }
    if authority.contains('@') {
        return Err(EndpointUrlParseError::UserinfoForbidden);
    }
    if let Some(after_open) = authority.strip_prefix('[') {
        let Some((ipv6_raw, tail)) = after_open.split_once(']') else {
            return Err(EndpointUrlParseError::InvalidIpv6Host(
                "unclosed '[' bracket".to_owned(),
            ));
        };
        let ipv6 = Ipv6Addr::from_str(ipv6_raw)
            .map_err(|err| EndpointUrlParseError::InvalidIpv6Host(err.to_string()))?;
        let explicit_port = if tail.is_empty() {
            None
        } else if let Some(port_str) = tail.strip_prefix(':') {
            Some(parse_validated_port(port_str)?)
        } else {
            return Err(EndpointUrlParseError::InvalidHost(authority.to_owned()));
        };
        return Ok((format!("[{ipv6}]"), explicit_port));
    }

    let (host_part, explicit_port) = match authority.rsplit_once(':') {
        Some((h, port_str)) => {
            if h.contains(':') {
                return Err(EndpointUrlParseError::InvalidIpv6Host(
                    "IPv6 literal must be enclosed in '[' and ']'".to_owned(),
                ));
            }
            (h, Some(parse_validated_port(port_str)?))
        }
        None => (authority, None),
    };

    let stripped_fqdn = host_part.strip_suffix('.').unwrap_or(host_part);
    if stripped_fqdn.is_empty() {
        return Err(EndpointUrlParseError::EmptyHost);
    }
    if stripped_fqdn.starts_with('.')
        || stripped_fqdn.ends_with('.')
        || stripped_fqdn.contains("..")
        || !stripped_fqdn
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '.' | '-' | '_'))
    {
        return Err(EndpointUrlParseError::InvalidHost(host_part.to_owned()));
    }
    if stripped_fqdn.parse::<std::net::Ipv4Addr>().is_err()
        && flm_config::ssrf::parse_ip_or_numeric_host(stripped_fqdn).is_some()
    {
        return Err(EndpointUrlParseError::InvalidHost(host_part.to_owned()));
    }

    Ok((stripped_fqdn.to_ascii_lowercase(), explicit_port))
}

/// Parses and validates an `http://` or `https://` endpoint URL into [`ParsedEndpointUrl`].
///
/// # Errors
/// Returns [`EndpointUrlParseError`] if the scheme is not `http`/`https`, the host is missing or
/// malformed, `@` userinfo is present, or `:port` is outside `1..=65535`.
pub fn parse_endpoint_url(raw: &str) -> Result<ParsedEndpointUrl<'_>, EndpointUrlParseError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(EndpointUrlParseError::EmptyUrl);
    }
    if trimmed
        .chars()
        .any(|ch| ch.is_whitespace() || ch.is_control())
    {
        return Err(EndpointUrlParseError::InvalidCharacters);
    }

    let (before_fragment, fragment) = match trimmed.split_once('#') {
        Some((head, frag)) => (head, Some(frag)),
        None => (trimmed, None),
    };
    let (origin_and_path, query) = match before_fragment.split_once('?') {
        Some((head, q)) => (head, Some(q)),
        None => (before_fragment, None),
    };
    if origin_and_path.contains('\\') {
        return Err(EndpointUrlParseError::InvalidCharacters);
    }

    let Some((raw_scheme, after_scheme)) = origin_and_path.split_once("://") else {
        return Err(EndpointUrlParseError::UnsupportedScheme(
            origin_and_path.to_owned(),
        ));
    };
    let scheme = if raw_scheme.eq_ignore_ascii_case("https") {
        EndpointScheme::Https
    } else if raw_scheme.eq_ignore_ascii_case("http") {
        EndpointScheme::Http
    } else {
        return Err(EndpointUrlParseError::UnsupportedScheme(
            raw_scheme.to_owned(),
        ));
    };

    let (authority, path) = match after_scheme.find('/') {
        Some(idx) => (&after_scheme[..idx], &after_scheme[idx..]),
        None => (after_scheme, ""),
    };
    let (canonical_host, explicit_port) = parse_authority_host_and_port(authority)?;

    Ok(ParsedEndpointUrl {
        scheme,
        canonical_host,
        explicit_port,
        path,
        query,
        fragment,
    })
}

/// Merges `key=value` into an optional URL query string without duplicating existing keys or `'?'`.
#[must_use]
pub(crate) fn merge_query_parameter(
    existing_query: Option<&str>,
    key: &str,
    value: &str,
) -> String {
    let target_pair = format!("{key}={value}");
    let Some(raw_q) = existing_query else {
        return target_pair;
    };
    let mut parts: Vec<String> = Vec::new();
    let mut replaced = false;
    for segment in raw_q.split('&') {
        if segment.is_empty() {
            continue;
        }
        let seg_key = segment.split_once('=').map_or(segment, |(k, _)| k);
        if seg_key.eq_ignore_ascii_case(key) {
            if !replaced {
                parts.push(target_pair.clone());
                replaced = true;
            }
        } else {
            parts.push(segment.to_owned());
        }
    }
    if !replaced {
        parts.push(target_pair);
    }
    parts.join("&")
}
