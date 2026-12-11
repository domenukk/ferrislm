#![forbid(unsafe_code)]
//! HTTP fetch agent tool with strict SSRF protection and security sandboxing.
//!
//! Implements milestone **L16.10** providing [`HttpFetchTool`] with:
//! - Hard denial on loopback (`127.0.0.0/8`, `::1`), private RFC 1918 (`10.0.0.0/8`, `172.16.0.0/12`,
//!   `192.168.0.0/16`), link-local (`169.254.0.0/16`, `fe80::/10`), ULA (`fc00::/7`), and cloud metadata
//!   (`169.254.169.254`, `metadata.google.internal`, `instance-data`).
//! - Bypass mitigation: decimal IPs (`2130706433`), octal, hex, shortened dotted notation, and IPv4-mapped IPv6.
//! - Pre-request URL inspection, post-DNS IP resolution verification, and re-evaluation after every redirect hop.
//! - Direct socket binding to verified IP addresses to eliminate DNS rebinding attacks.
//! - Configurable [`HostAllowlist`].
//! - Strict content-type restriction to text and structured formats (`text/*`, `application/json`,
//!   `application/xml`, `application/javascript`, `application/xhtml+xml`).
//! - Configurable response size caps (default 1 MiB, max 4 MiB) and redirect limit (default 5 hops).

#[cfg(not(target_arch = "wasm32"))]
/// HTTP/1.1 client transport and response decoding.
pub mod client;
/// First-class RESTful HTTP request tool (`http_request`).
pub mod request;
/// SSRF verification, IP pinning, and redirect policy enforcement.
pub mod ssrf;
#[cfg(not(target_arch = "wasm32"))]
/// SSRF-safe web fetcher (wget) and Reader Mode extractor.
pub mod wget;

#[cfg(not(target_arch = "wasm32"))]
pub use client::*;
#[cfg(not(target_arch = "wasm32"))]
mod native;
#[cfg(not(target_arch = "wasm32"))]
pub use native::*;
pub use request::*;
pub use ssrf::{
    ALIBABA_METADATA_IPV4, CLOUD_METADATA_IPV4, HOST_INSTANCE_DATA, HOST_LOCALHOST, HOST_METADATA,
    HOST_METADATA_GOOGLE, HOST_METADATA_TENCENT, is_rfc1918_ipv4, is_ssrf_blocked_hostname,
    is_ssrf_blocked_ip, is_ssrf_blocked_ip_ext, is_ssrf_blocked_ip_with_options,
    is_ssrf_blocked_ipv4, is_ssrf_blocked_ipv6, parse_alternative_ipv4, parse_ip_or_numeric_host,
};
#[cfg(not(target_arch = "wasm32"))]
pub use wget::*;

use crate::tool::ToolError;

/// Truncates a byte slice up to `max_len` bytes at a valid UTF-8 character boundary.
#[must_use]
pub fn truncate_to_utf8(bytes: &[u8], max_len: usize) -> &str {
    let sub = bytes.get(..bytes.len().min(max_len)).unwrap_or(bytes);
    match std::str::from_utf8(sub) {
        Ok(s) => s,
        Err(err) => {
            let valid_slice = sub.get(..err.valid_up_to()).unwrap_or(&[]);
            std::str::from_utf8(valid_slice).unwrap_or("")
        }
    }
}

/// Formats an HTTP/1.1 `Host` header value, bracketing bare IPv6 literals (`[::1]` / `[::1]:8080`).
#[cfg(any(not(target_arch = "wasm32"), feature = "tool-webview"))]
#[must_use]
pub(crate) fn format_http_host_header(host: &str, port: u16, is_default_port: bool) -> String {
    let bracketed = if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]")
    } else {
        host.to_owned()
    };
    if is_default_port {
        bracketed
    } else {
        format!("{bracketed}:{port}")
    }
}

#[cfg(target_arch = "wasm32")]
/// Tool name constant for `web_fetch`.
pub const TOOL_NAME_WEB_FETCH: &str = "web_fetch";
#[cfg(target_arch = "wasm32")]
/// Tool name alias constant for `wget`.
pub const TOOL_NAME_WGET: &str = "wget";

/// Configurable host allowlist and egress domain blocklist for HTTP fetch operations (`L85.B.6`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostAllowlist {
    /// Allows all public hosts (still strictly subject to SSRF blocks).
    AllPublic,
    /// Allows only hosts matching the configured patterns (still strictly subject to SSRF blocks).
    Explicit(Vec<String>),
    /// Enforces explicit `blocked_domains` deny-list alongside optional `allowed_domains` (`FlmConfig.network`).
    Policy {
        /// Permitted domain patterns (empty means all non-blocked public domains).
        allowed_domains: Vec<String>,
        /// Explicitly blocked domain patterns (`FlmConfig.network.blocked_domains`).
        blocked_domains: Vec<String>,
    },
}

fn host_matches_domain_pattern(clean_host: &str, raw_pattern: &str) -> bool {
    let clean_pattern = raw_pattern
        .trim()
        .trim_end_matches('.')
        .to_ascii_lowercase();
    if clean_pattern.is_empty() {
        return false;
    }
    if clean_pattern == "*" {
        return true;
    }
    let suffix = clean_pattern.strip_prefix("*.").unwrap_or(&clean_pattern);
    clean_host == suffix || clean_host.ends_with(&format!(".{suffix}"))
}

impl HostAllowlist {
    /// Creates a wildcard allowlist permitting all public hosts.
    #[must_use]
    pub const fn all_public() -> Self {
        Self::AllPublic
    }

    /// Creates an explicit allowlist from a collection of host patterns.
    #[must_use]
    pub fn new(patterns: Vec<String>) -> Self {
        if patterns.is_empty() {
            Self::AllPublic
        } else {
            Self::Explicit(patterns)
        }
    }

    /// Creates a [`HostAllowlist`] directly from [`flm_config::NetworkConfig`], enforcing `blocked_domains` (`L85.B.6`).
    #[must_use]
    pub fn from_network_config(net: &flm_config::NetworkConfig) -> Self {
        Self::Policy {
            allowed_domains: net.allowed_domains.clone(),
            blocked_domains: net.blocked_domains.clone(),
        }
    }

    /// Attaches explicit `blocked_domains` to this [`HostAllowlist`] (`L85.B.6`).
    #[must_use]
    pub fn with_blocked_domains(self, blocked_domains: Vec<String>) -> Self {
        match self {
            Self::AllPublic => Self::Policy {
                allowed_domains: Vec::new(),
                blocked_domains,
            },
            Self::Explicit(allowed_domains) => Self::Policy {
                allowed_domains,
                blocked_domains,
            },
            Self::Policy {
                allowed_domains,
                blocked_domains: mut existing,
            } => {
                existing.extend(blocked_domains);
                Self::Policy {
                    allowed_domains,
                    blocked_domains: existing,
                }
            }
        }
    }

    /// Checks if a given hostname is permitted by this allowlist and not present in `blocked_domains`.
    #[must_use]
    pub fn is_allowed(&self, host: &str) -> bool {
        let clean_host = host.trim().trim_end_matches('.').to_ascii_lowercase();
        match self {
            Self::AllPublic => true,
            Self::Explicit(patterns) => patterns
                .iter()
                .any(|pattern| host_matches_domain_pattern(&clean_host, pattern)),
            Self::Policy {
                allowed_domains,
                blocked_domains,
            } => {
                if blocked_domains
                    .iter()
                    .any(|blocked| host_matches_domain_pattern(&clean_host, blocked))
                {
                    return false;
                }
                if allowed_domains.is_empty() {
                    true
                } else {
                    allowed_domains
                        .iter()
                        .any(|allowed| host_matches_domain_pattern(&clean_host, allowed))
                }
            }
        }
    }
}

impl Default for HostAllowlist {
    fn default() -> Self {
        Self::all_public()
    }
}

pub(crate) fn network_config_explicitly_allows_loopback(net: &flm_config::NetworkConfig) -> bool {
    net.allowed_domains.iter().any(|d| {
        matches!(
            d.trim().to_ascii_lowercase().as_str(),
            "127.0.0.1" | "localhost" | "::1" | "[::1]"
        )
    })
}

/// Default port for HTTP scheme (80).
pub const DEFAULT_HTTP_PORT: u16 = 80;

/// Default port for HTTPS scheme (443).
pub const DEFAULT_HTTPS_PORT: u16 = 443;

/// HTTP URL scheme constant.
pub const SCHEME_HTTP: &str = "http";

/// HTTPS URL scheme constant.
pub const SCHEME_HTTPS: &str = "https";

/// Returns `true` if `header_name` is an authentication, session, cookie, or secret-bearing HTTP header
/// that must be stripped on cross-origin redirects (`SEC-14`).
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub(crate) fn is_sensitive_or_auth_header(header_name: &str) -> bool {
    let lower = header_name.trim().to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "authorization"
            | "proxy-authorization"
            | "cookie"
            | "set-cookie"
            | "www-authenticate"
            | "x-api-key"
            | "api-key"
            | "x-goog-api-key"
            | "x-mcp-token"
            | "x-csrf-token"
            | "x-flm-csrf-token"
    ) || lower.contains("auth")
        || lower.contains("token")
        || lower.contains("key")
        || lower.contains("secret")
        || lower.contains("session")
        || lower.contains("credential")
        || lower.contains("cookie")
}

/// Parsed representation of an HTTP/HTTPS URL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedUrl {
    /// URL scheme (`http` or `https`).
    pub scheme: String,
    /// Hostname or IP string.
    pub host: String,
    /// Port number (`1..=65535`).
    pub port: u16,
    /// Path and query string (e.g. `/index.html?key=val`).
    pub path_and_query: String,
}

impl ParsedUrl {
    /// Parses and sanitizes a raw URL string.
    ///
    /// # Errors
    /// Returns [`ToolError::InvalidArgs`] if the URL is malformed, uses an unsupported scheme,
    /// contains userinfo/backslashes, or specifies an invalid IPv6 literal or port (`0` or `> 65535`).
    pub fn parse(raw_url: &str) -> Result<Self, ToolError> {
        Self::parse_for_tool(
            raw_url,
            &crate::types::ToolName::new(crate::names::TOOL_NAME_HTTP_FETCH),
        )
    }

    /// Parses and sanitizes `raw_url`, attributing any error to `tool_name`.
    ///
    /// # Errors
    /// Returns [`ToolError`] if `raw_url` violates HTTP/HTTPS authority, port, or surrogate rules.
    pub fn parse_for_tool(
        raw_url: &str,
        tool_name: &crate::types::ToolName,
    ) -> Result<Self, ToolError> {
        let trimmed = raw_url.trim();
        if trimmed.chars().any(|c| c.is_control() || c.is_whitespace()) {
            return Err(ToolError::InvalidArgs {
                name: tool_name.clone(),
                reason: "URL contains forbidden whitespace or control characters".to_owned(),
            });
        }
        let Some((scheme_part, rest)) = trimmed.split_once("://") else {
            return Err(ToolError::InvalidArgs {
                name: tool_name.clone(),
                reason: "missing URL scheme delimiter '://'".to_owned(),
            });
        };

        let scheme = scheme_part.to_ascii_lowercase();
        if scheme != SCHEME_HTTP && scheme != SCHEME_HTTPS {
            return Err(ToolError::InvalidArgs {
                name: tool_name.clone(),
                reason: format!(
                    "unsupported URL scheme '{scheme}': only '{SCHEME_HTTP}' and '{SCHEME_HTTPS}' are currently supported"
                ),
            });
        }

        let (authority, path_query, had_backslash_delimiter) = Self::split_authority_and_path(rest);
        if had_backslash_delimiter || authority.contains('\\') {
            return Err(ToolError::InvalidArgs {
                name: tool_name.clone(),
                reason: "backslash character in URL authority is forbidden".to_owned(),
            });
        }
        if authority.contains(llm_tool::SURROGATE_TOKEN_PREFIX) {
            return Err(ToolError::PermissionDenied {
                name: tool_name.clone(),
                permission: crate::permission::Permission::Network,
                reason: "surrogate tokens are forbidden inside URL host/authority".to_owned(),
            });
        }
        if authority.contains('@') {
            return Err(ToolError::InvalidArgs {
                name: tool_name.clone(),
                reason: "credentials / userinfo in URL authority are forbidden".to_owned(),
            });
        }

        let (host, port) = Self::parse_host_and_port(authority, &scheme, tool_name)?;
        if host.contains(['<', '>', '\\', '\0']) {
            return Err(ToolError::InvalidArgs {
                name: tool_name.clone(),
                reason: format!("invalid characters in URL hostname '{host}'"),
            });
        }
        let path_and_query = if path_query.is_empty() {
            "/".to_owned()
        } else if !path_query.starts_with('/') {
            format!("/{path_query}")
        } else {
            path_query.to_owned()
        };

        Ok(Self {
            scheme,
            host,
            port,
            path_and_query,
        })
    }

    fn split_authority_and_path(rest: &str) -> (&str, &str, bool) {
        let end_idx = rest.find(['/', '?', '#', '\\']).unwrap_or(rest.len());
        let had_backslash_delimiter = rest.as_bytes().get(end_idx) == Some(&b'\\');
        let authority = rest.get(..end_idx).unwrap_or(rest);
        let remainder = rest.get(end_idx..).unwrap_or("");
        let path_query = match remainder.find('#') {
            Some(frag_idx) => remainder.get(..frag_idx).unwrap_or(remainder),
            None => remainder,
        };
        (authority, path_query, had_backslash_delimiter)
    }

    fn parse_host_and_port(
        authority: &str,
        scheme: &str,
        tool_name: &crate::types::ToolName,
    ) -> Result<(String, u16), ToolError> {
        if authority.is_empty() {
            return Err(ToolError::InvalidArgs {
                name: tool_name.clone(),
                reason: "URL authority / host cannot be empty".to_owned(),
            });
        }

        let default_port = if scheme == SCHEME_HTTP {
            DEFAULT_HTTP_PORT
        } else {
            DEFAULT_HTTPS_PORT
        };

        if authority.starts_with('[') {
            let Some(closing_bracket) = authority.find(']') else {
                return Err(ToolError::InvalidArgs {
                    name: tool_name.clone(),
                    reason: "unclosed bracket in IPv6 address".to_owned(),
                });
            };
            let host = authority.get(1..closing_bracket).unwrap_or("");
            if host.is_empty() || host.contains(['[', ']']) {
                return Err(ToolError::InvalidArgs {
                    name: tool_name.clone(),
                    reason: format!("invalid bracketed IPv6 address '[{host}]'"),
                });
            }
            if let Err(v6_err) = host.parse::<std::net::Ipv6Addr>() {
                return Err(ToolError::InvalidArgs {
                    name: tool_name.clone(),
                    reason: format!("invalid bracketed IPv6 address '[{host}]': {v6_err}"),
                });
            }
            let after_bracket = authority.get(closing_bracket + 1..).unwrap_or("");
            let port = if after_bracket.is_empty() {
                default_port
            } else if let Some(port_str) = after_bracket.strip_prefix(':') {
                let parsed_port =
                    port_str
                        .parse::<u16>()
                        .map_err(|err| ToolError::InvalidArgs {
                            name: tool_name.clone(),
                            reason: format!("invalid port number '{port_str}': {err}"),
                        })?;
                if parsed_port == 0 {
                    return Err(ToolError::InvalidArgs {
                        name: tool_name.clone(),
                        reason: "URL port 0 is forbidden (expected 1..=65535)".to_owned(),
                    });
                }
                parsed_port
            } else {
                return Err(ToolError::InvalidArgs {
                    name: tool_name.clone(),
                    reason: format!(
                        "unexpected trailing characters '{after_bracket}' after IPv6 bracket"
                    ),
                });
            };
            return Ok((host.to_owned(), port));
        }

        if authority.contains(['[', ']']) {
            return Err(ToolError::InvalidArgs {
                name: tool_name.clone(),
                reason: format!("malformed IPv6 bracket in URL authority '{authority}'"),
            });
        }

        if let Some((host_part, port_str)) = authority.rsplit_once(':') {
            if host_part.is_empty() || host_part.contains(':') {
                return Err(ToolError::InvalidArgs {
                    name: tool_name.clone(),
                    reason: format!(
                        "invalid host or unbracketed IPv6 literal in URL authority '{authority}'"
                    ),
                });
            }
            let parsed_port = port_str
                .parse::<u16>()
                .map_err(|err| ToolError::InvalidArgs {
                    name: tool_name.clone(),
                    reason: format!("invalid port number '{port_str}': {err}"),
                })?;
            if parsed_port == 0 {
                return Err(ToolError::InvalidArgs {
                    name: tool_name.clone(),
                    reason: "URL port 0 is forbidden (expected 1..=65535)".to_owned(),
                });
            }
            return Ok((host_part.to_owned(), parsed_port));
        }

        Ok((authority.to_owned(), default_port))
    }

    /// Reconstructs the canonical URL string from this parsed structure.
    #[must_use]
    pub fn to_url_string(&self) -> String {
        let is_default_port = (self.scheme == SCHEME_HTTP && self.port == DEFAULT_HTTP_PORT)
            || (self.scheme == SCHEME_HTTPS && self.port == DEFAULT_HTTPS_PORT);

        let host_part = if self.host.contains(':') && !self.host.starts_with('[') {
            format!("[{}]", self.host)
        } else {
            self.host.clone()
        };

        if is_default_port {
            format!("{}://{}{}", self.scheme, host_part, self.path_and_query)
        } else {
            format!(
                "{}://{}:{}{}",
                self.scheme, host_part, self.port, self.path_and_query
            )
        }
    }
}

/// Resolves a redirect target location against a base URL.
///
/// # Errors
/// Returns [`ToolError::InvalidArgs`] if the redirect URL is malformed or uses a forbidden scheme.
pub fn resolve_redirect_url(base: &ParsedUrl, location: &str) -> Result<String, ToolError> {
    let trimmed = location.trim();
    if trimmed.is_empty() {
        return Err(ToolError::InvalidArgs {
            name: crate::types::ToolName::new(crate::names::TOOL_NAME_HTTP_FETCH),
            reason: "redirect Location header cannot be empty".to_owned(),
        });
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") {
        let parsed = ParsedUrl::parse(trimmed)?;
        return Ok(parsed.to_url_string());
    }
    if let Some(colon_idx) = trimmed.find(':') {
        let slash_or_query_idx = trimmed.find(['/', '?', '#']).unwrap_or(trimmed.len());
        if colon_idx < slash_or_query_idx {
            let bad_scheme = trimmed.get(..colon_idx).unwrap_or(trimmed);
            return Err(ToolError::InvalidArgs {
                name: crate::types::ToolName::new(crate::names::TOOL_NAME_HTTP_FETCH),
                reason: format!(
                    "unsupported redirect scheme '{bad_scheme}': only http and https are allowed"
                ),
            });
        }
    }

    if let Some(proto_rel) = trimmed.strip_prefix("//") {
        let full = format!("{}://{proto_rel}", base.scheme);
        let parsed = ParsedUrl::parse(&full)?;
        return Ok(parsed.to_url_string());
    }

    let new_path = if trimmed.starts_with('/') {
        trimmed.to_owned()
    } else {
        let base_path = base.path_and_query.split('?').next().unwrap_or("/");
        let base_dir = base_path
            .rfind('/')
            .and_then(|idx| base_path.get(..=idx))
            .unwrap_or("/");
        format!("{base_dir}{trimmed}")
    };
    let candidate = ParsedUrl {
        scheme: base.scheme.clone(),
        host: base.host.clone(),
        port: base.port,
        path_and_query: new_path,
    };
    Ok(ParsedUrl::parse(&candidate.to_url_string())?.to_url_string())
}
