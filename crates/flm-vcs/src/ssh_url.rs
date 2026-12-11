//! SSH and Smart-HTTPS Git remote URL parsing, validation, and key algorithm definitions.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::engine::VcsError;

/// Default GitHub SSH host (`"github.com"`).
pub const DEFAULT_GITHUB_HOST: &str = "github.com";
/// Default SSH port (`22`).
pub const DEFAULT_SSH_PORT: u16 = 22;
/// Wildcard host pattern allowing a key to authenticate against any SSH Git host.
pub const SSH_HOST_WILDCARD: &str = "*";

/// Supported SSH public/private key algorithms for Git over SSH.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SshKeyAlgorithm {
    /// OpenSSH `ssh-ed25519` (recommended default).
    Ed25519,
    /// OpenSSH `ecdsa-sha2-nistp256`.
    EcdsaNistp256,
    /// OpenSSH `rsa-sha2-256` / `ssh-rsa`.
    RsaSha2_256,
}

/// Serializable metadata descriptor for an [`SshKeyAlgorithm`] variant exposed over FFI/CLI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SshKeyAlgorithmDescriptor {
    /// Canonical wire name (`ed25519`, `ecdsa_nistp256`, `rsa_sha2_256`).
    pub wire_name: String,
    /// Canonical OpenSSH key type prefix (`ssh-ed25519`, `ecdsa-sha2-nistp256`, `ssh-rsa`).
    pub openssh_prefix: String,
    /// Human-readable UI label.
    pub display_label: String,
}

impl SshKeyAlgorithm {
    /// All canonical [`SshKeyAlgorithm`] variants in declaration order.
    pub const ALL: [Self; 3] = [Self::Ed25519, Self::EcdsaNistp256, Self::RsaSha2_256];

    /// Canonical wire identifier (`"ed25519"`, `"ecdsa_nistp256"`, `"rsa_sha2_256"`).
    #[must_use]
    pub const fn wire_name(self) -> &'static str {
        match self {
            Self::Ed25519 => "ed25519",
            Self::EcdsaNistp256 => "ecdsa_nistp256",
            Self::RsaSha2_256 => "rsa_sha2_256",
        }
    }

    /// Canonical OpenSSH key type identifier (`"ssh-ed25519"`, etc.).
    #[must_use]
    pub const fn openssh_key_type(self) -> &'static str {
        match self {
            Self::Ed25519 => "ssh-ed25519",
            Self::EcdsaNistp256 => "ecdsa-sha2-nistp256",
            Self::RsaSha2_256 => "ssh-rsa",
        }
    }

    /// Human-readable UI/CLI display label.
    #[must_use]
    pub const fn display_label(self) -> &'static str {
        match self {
            Self::Ed25519 => "Ed25519 (Recommended)",
            Self::EcdsaNistp256 => "ECDSA NIST P-256",
            Self::RsaSha2_256 => "RSA SHA2-256",
        }
    }

    /// Parses an [`SshKeyAlgorithm`] from its canonical wire name or OpenSSH prefix.
    ///
    /// # Errors
    ///
    /// Returns [`VcsError::InvalidOperation`] if `raw` does not match any supported algorithm.
    pub fn from_wire_or_openssh(raw: &str) -> Result<Self, VcsError> {
        let clean = raw.trim();
        for alg in Self::ALL {
            if alg.wire_name() == clean || alg.openssh_key_type() == clean {
                return Ok(alg);
            }
        }
        Err(VcsError::InvalidOperation {
            detail: format!("unsupported SSH key algorithm '{clean}'"),
        })
    }

    /// Returns the canonical descriptor list for all [`SshKeyAlgorithm`] variants.
    #[must_use]
    pub fn descriptors() -> Vec<SshKeyAlgorithmDescriptor> {
        Self::ALL
            .into_iter()
            .map(|alg| SshKeyAlgorithmDescriptor {
                wire_name: alg.wire_name().to_owned(),
                openssh_prefix: alg.openssh_key_type().to_owned(),
                display_label: alg.display_label().to_owned(),
            })
            .collect()
    }
}

/// Strongly-typed parsed SSH or HTTPS Git remote specification exposed across Rust and FFI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SshOrHttpsGitRemoteSpec {
    /// SSH/Git username (`"git"`).
    pub user: String,
    /// Remote hostname (e.g. `"github.com"`).
    pub host: String,
    /// Remote TCP port (`22` for SSH, `443` for HTTPS).
    pub port: u16,
    /// Repository path without leading slash (e.g. `"owner/repo.git"`).
    pub repo_path: String,
    /// Whether the remote is an HTTPS/HTTP Smart-Git remote rather than SSH.
    pub is_https_remote: bool,
    /// Canonical SCP-style string (`git@host:owner/repo.git`) or HTTPS URI.
    pub scp_string: String,
    /// Canonical Smart-HTTPS URI (`https://host/owner/repo.git`).
    pub canonical_https_uri: String,
    /// Inferred short repository directory name (e.g. `"repo"`).
    pub display_repo_name: String,
}

/// Strongly-typed parsed SSH Git remote URL (`git@github.com:owner/repo.git` or `ssh://...`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SshGitRemoteUrl {
    /// SSH username (typically `"git"`).
    pub user: String,
    /// Remote hostname (e.g. `"github.com"`, `"gitlab.com"`).
    pub host: String,
    /// Remote TCP port (`22` by default).
    pub port: u16,
    /// Repository path on the remote server without leading slash (e.g. `"owner/repo.git"`).
    pub repo_path: String,
}

impl SshGitRemoteUrl {
    /// Returns `true` if `raw_url` looks like an SSH Git URL (`user@host:path` or `ssh://...`).
    #[must_use]
    pub fn is_ssh_git_url(raw_url: &str) -> bool {
        let trimmed = raw_url.trim();
        if trimmed.starts_with("ssh://") || trimmed.starts_with("git+ssh://") {
            return true;
        }
        if trimmed.contains("://") || trimmed.starts_with('/') || trimmed.starts_with('.') {
            return false;
        }
        if let Some((user_part, after_at)) = trimmed.split_once('@')
            && !user_part.is_empty()
        {
            if let Some(after_bracket) = after_at.strip_prefix('[') {
                if let Some((_ipv6, after_close)) = after_bracket.split_once(']')
                    && let Some(path) = after_close.strip_prefix(':')
                {
                    return !path.is_empty() && !path.starts_with('/');
                }
                return false;
            }
            if let Some((_host, path)) = after_at.split_once(':') {
                return !path.is_empty() && !path.starts_with('/');
            }
        }
        false
    }

    /// Parses and validates an SSH Git URL (`git@github.com:owner/repo.git` or `ssh://git@github.com:22/owner/repo.git`).
    ///
    /// Rejects leading `-` flags or shell metacharacters to prevent `ProxyCommand` / SSH argument injection.
    ///
    /// # Errors
    ///
    /// Returns [`VcsError::InvalidOperation`] if the URL is malformed or contains unsafe characters.
    pub fn parse(raw_url: &str) -> Result<Self, VcsError> {
        let trimmed = raw_url.trim();
        if trimmed.is_empty() {
            return Err(VcsError::InvalidOperation {
                detail: "empty SSH Git remote URL".to_owned(),
            });
        }
        let (user, host, port, repo_path) = if let Some(rest) = trimmed
            .strip_prefix("ssh://")
            .or_else(|| trimmed.strip_prefix("git+ssh://"))
        {
            let (authority, path_part) =
                rest.split_once('/')
                    .ok_or_else(|| VcsError::InvalidOperation {
                        detail: format!("SSH URL '{trimmed}' is missing repository path"),
                    })?;
            let (user_str, host_port) = authority.split_once('@').unwrap_or(("git", authority));
            let (host_str, port_num) =
                parse_host_and_optional_port(host_port, DEFAULT_SSH_PORT, trimmed)?;
            (
                user_str.to_owned(),
                host_str,
                port_num,
                path_part.trim_start_matches('/').to_owned(),
            )
        } else if let Some((user_str, after_at)) = trimmed.split_once('@') {
            let (ipv6_str, rest) = if let Some(after_open) = after_at.strip_prefix('[') {
                let (ipv6_raw, tail) =
                    after_open
                        .split_once(']')
                        .ok_or_else(|| VcsError::InvalidOperation {
                            detail: format!("unclosed '[' in SCP-style SSH IPv6 URL '{trimmed}'"),
                        })?;
                let canon_v6 = validate_ipv6_host_literal(ipv6_raw, trimmed)?;
                (Some(canon_v6), tail)
            } else {
                (None, after_at)
            };
            if let Some(canon_v6) = ipv6_str {
                let path_part =
                    rest.strip_prefix(':')
                        .ok_or_else(|| VcsError::InvalidOperation {
                            detail: format!(
                                "SCP-style SSH IPv6 URL '{trimmed}' must include ']:path'"
                            ),
                        })?;
                (
                    user_str.to_owned(),
                    canon_v6,
                    DEFAULT_SSH_PORT,
                    path_part.trim_start_matches('/').to_owned(),
                )
            } else {
                let (host_str, path_part) =
                    after_at
                        .split_once(':')
                        .ok_or_else(|| VcsError::InvalidOperation {
                            detail: format!(
                                "SCP-style SSH URL '{trimmed}' must include 'user@host:path'"
                            ),
                        })?;
                (
                    user_str.to_owned(),
                    canonicalize_ssh_host(host_str),
                    DEFAULT_SSH_PORT,
                    path_part.trim_start_matches('/').to_owned(),
                )
            }
        } else {
            return Err(VcsError::InvalidOperation {
                detail: format!("unrecognized SSH Git remote URL format: '{trimmed}'"),
            });
        };
        validate_ssh_component("user", &user)?;
        validate_ssh_component("host", &host)?;
        validate_ssh_repo_path(&repo_path)?;
        Ok(Self {
            user,
            host,
            port,
            repo_path,
        })
    }

    fn formatted_uri_host(&self) -> String {
        if self.host.contains(':') {
            format!("[{}]", self.host)
        } else {
            self.host.clone()
        }
    }

    /// Returns the canonical `ssh://user@host[:port]/repo_path` URI.
    #[must_use]
    pub fn to_canonical_ssh_uri(&self) -> String {
        let host_fmt = self.formatted_uri_host();
        if self.port == DEFAULT_SSH_PORT {
            format!("ssh://{}@{host_fmt}/{}", self.user, self.repo_path)
        } else {
            format!(
                "ssh://{}@{host_fmt}:{}/{}",
                self.user, self.port, self.repo_path
            )
        }
    }

    /// Returns the SCP-style `user@host:repo_path` string.
    #[must_use]
    pub fn to_scp_string(&self) -> String {
        format!(
            "{}@{}:{}",
            self.user,
            self.formatted_uri_host(),
            self.repo_path
        )
    }

    /// Rewrites this SSH remote to its Smart-HTTP (`http://` for loopback, `https://` otherwise) URL.
    #[must_use]
    pub fn to_smart_http_url(&self) -> String {
        let scheme = if self.host == "127.0.0.1" || self.host == "localhost" || self.host == "::1" {
            "http"
        } else {
            "https"
        };
        let host_fmt = self.formatted_uri_host();
        if self.port == DEFAULT_SSH_PORT || self.port == 443 || self.port == 80 {
            format!("{scheme}://{host_fmt}/{}", self.repo_path)
        } else {
            format!("{scheme}://{host_fmt}:{}/{}", self.port, self.repo_path)
        }
    }

    /// Infers the default workspace directory name from the repository path (e.g. `"repo"`).
    #[must_use]
    pub fn display_repo_name(&self) -> String {
        self.repo_path
            .trim_end_matches('/')
            .trim_end_matches(".git")
            .rsplit('/')
            .next()
            .filter(|s| !s.is_empty())
            .unwrap_or("repo")
            .to_owned()
    }

    /// Parses either an SSH Git remote (`git@host:owner/repo.git` or `ssh://...`) or an
    /// HTTP/HTTPS Smart-Git remote (`https://host/owner/repo.git`) into a canonical [`SshOrHttpsGitRemoteSpec`].
    ///
    /// # Errors
    ///
    /// Returns [`VcsError::InvalidOperation`] if `raw_url` is malformed or contains path traversal/metacharacters.
    pub fn parse_ssh_or_https(raw_url: &str) -> Result<SshOrHttpsGitRemoteSpec, VcsError> {
        let trimmed = raw_url.trim();
        if let Some((scheme, rest)) = trimmed
            .strip_prefix("https://")
            .map(|r| ("https", r))
            .or_else(|| trimmed.strip_prefix("http://").map(|r| ("http", r)))
        {
            let (authority, path_raw) =
                rest.split_once('/')
                    .ok_or_else(|| VcsError::InvalidOperation {
                        detail: format!("HTTP(S) Git URL '{trimmed}' is missing repository path"),
                    })?;
            let host_port = authority.rsplit_once('@').map_or(authority, |(_u, hp)| hp);
            let default_port = if scheme == "https" { 443u16 } else { 80u16 };
            let (host, port) = parse_host_and_optional_port(host_port, default_port, trimmed)?;
            let repo_path = path_raw.trim_start_matches('/').to_owned();
            validate_ssh_component("host", &host)?;
            validate_ssh_repo_path(&repo_path)?;
            let has_git_ext = Path::new(&repo_path)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("git"));
            let clean_git_path = if has_git_ext {
                repo_path.clone()
            } else {
                format!("{repo_path}.git")
            };
            let host_fmt = if host.contains(':') {
                format!("[{host}]")
            } else {
                host.clone()
            };
            let canonical_https_uri = if port == 443 || port == 80 {
                format!("{scheme}://{host_fmt}/{clean_git_path}")
            } else {
                format!("{scheme}://{host_fmt}:{port}/{clean_git_path}")
            };
            let display_repo_name = repo_path
                .trim_end_matches('/')
                .trim_end_matches(".git")
                .rsplit('/')
                .next()
                .filter(|s| !s.is_empty())
                .unwrap_or("repo")
                .to_owned();
            return Ok(SshOrHttpsGitRemoteSpec {
                user: "git".to_owned(),
                host,
                port,
                repo_path,
                is_https_remote: true,
                scp_string: canonical_https_uri.clone(),
                canonical_https_uri,
                display_repo_name,
            });
        }

        let ssh = Self::parse(trimmed)?;
        let ssh_has_git_ext = Path::new(&ssh.repo_path)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("git"));
        let clean_git_path = if ssh_has_git_ext {
            ssh.repo_path.clone()
        } else {
            format!("{}.git", ssh.repo_path)
        };
        let canonical_https_uri = format!("https://{}/{clean_git_path}", ssh.formatted_uri_host());
        Ok(SshOrHttpsGitRemoteSpec {
            user: ssh.user.clone(),
            host: ssh.host.clone(),
            port: ssh.port,
            repo_path: ssh.repo_path.clone(),
            is_https_remote: false,
            scp_string: ssh.to_scp_string(),
            canonical_https_uri,
            display_repo_name: ssh.display_repo_name(),
        })
    }
}

pub(crate) fn canonicalize_ssh_host(raw_host: &str) -> String {
    let trimmed = raw_host.trim();
    let unbracketed = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
    if unbracketed.contains(':') {
        match unbracketed.parse::<std::net::Ipv6Addr>() {
            Ok(ip) => return ip.to_string(),
            Err(_not_ipv6) => {}
        }
    }
    unbracketed.trim_end_matches('.').to_owned()
}

pub(crate) fn canonicalize_ssh_host_lower(raw_host: &str) -> String {
    canonicalize_ssh_host(raw_host).to_ascii_lowercase()
}

fn validate_ipv6_host_literal(ipv6_lit: &str, full_url: &str) -> Result<String, VcsError> {
    match ipv6_lit.parse::<std::net::Ipv6Addr>() {
        Ok(ip) => Ok(ip.to_string()),
        Err(err) => Err(VcsError::InvalidOperation {
            detail: format!("invalid bracketed IPv6 host '[{ipv6_lit}]' in '{full_url}': {err}"),
        }),
    }
}

fn parse_host_and_optional_port(
    host_port: &str,
    default_port: u16,
    full_url: &str,
) -> Result<(String, u16), VcsError> {
    if let Some(after_open) = host_port.strip_prefix('[') {
        let (ipv6_lit, rest_port) =
            after_open
                .split_once(']')
                .ok_or_else(|| VcsError::InvalidOperation {
                    detail: format!("unclosed '[' in IPv6 host '{full_url}'"),
                })?;
        let canon_ipv6 = validate_ipv6_host_literal(ipv6_lit, full_url)?;
        let port_num = if rest_port.is_empty() {
            default_port
        } else if let Some(p_str) = rest_port.strip_prefix(':') {
            p_str
                .parse::<u16>()
                .map_err(|err| VcsError::InvalidOperation {
                    detail: format!("invalid port '{p_str}' in '{full_url}': {err}"),
                })?
        } else {
            return Err(VcsError::InvalidOperation {
                detail: format!("unexpected trailing characters after ']' in '{full_url}'"),
            });
        };
        Ok((canon_ipv6, port_num))
    } else if let Some((h, p_str)) = host_port.split_once(':') {
        if p_str.contains(':') {
            return Err(VcsError::InvalidOperation {
                detail: format!("IPv6 host in '{full_url}' must be enclosed in '[...]'"),
            });
        }
        let port_num = p_str
            .parse::<u16>()
            .map_err(|err| VcsError::InvalidOperation {
                detail: format!("invalid port '{p_str}' in '{full_url}': {err}"),
            })?;
        Ok((canonicalize_ssh_host(h), port_num))
    } else {
        Ok((canonicalize_ssh_host(host_port), default_port))
    }
}

pub(crate) fn validate_ssh_component(field: &str, value: &str) -> Result<(), VcsError> {
    if value.is_empty() || value.starts_with('-') {
        return Err(VcsError::InvalidOperation {
            detail: format!("invalid SSH {field} '{value}': cannot be empty or start with '-'"),
        });
    }
    if value.chars().any(|ch| {
        ch.is_control()
            || ch.is_whitespace()
            || matches!(ch, ';' | '|' | '&' | '$' | '`' | '\'' | '"' | '\\' | '/')
    }) {
        return Err(VcsError::InvalidOperation {
            detail: format!("invalid SSH {field} '{value}': contains forbidden characters"),
        });
    }
    Ok(())
}

pub(crate) fn validate_ssh_repo_path(repo_path: &str) -> Result<(), VcsError> {
    if repo_path.is_empty() || repo_path.starts_with('-') || repo_path.contains("..") {
        return Err(VcsError::InvalidOperation {
            detail: format!(
                "invalid SSH repository path '{repo_path}': cannot be empty, start with '-', or contain '..'"
            ),
        });
    }
    if repo_path.chars().any(|ch| {
        ch.is_control()
            || ch.is_whitespace()
            || matches!(ch, ';' | '|' | '&' | '$' | '`' | '\'' | '"' | '\\')
    }) {
        return Err(VcsError::InvalidOperation {
            detail: format!("invalid SSH repository path '{repo_path}': contains metacharacters"),
        });
    }
    Ok(())
}
