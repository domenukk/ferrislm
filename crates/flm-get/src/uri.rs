//! Universal model source URI parser (`L144.B.1`).
//!
//! Parses model URIs across Hugging Face Hub (`hf://<org>/<repo>[:<QUANT>]`),
//! Ollama registries (`ollama://[<host>/][<namespace>/]<model>[:<tag>]`),
//! and local filesystem paths.

use std::{
    fmt,
    path::{Path, PathBuf},
    str::FromStr,
};

use serde::{Deserialize, Serialize};

use crate::{
    error::{HubError, Result},
    types::RepoId,
};

/// Universal model source specification parsed from a CLI argument, configuration entry, or API request.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "scheme", rename_all = "snake_case")]
pub enum ModelSourceUri {
    /// Hugging Face Hub model repository with optional quantization tag and git revision.
    Hf {
        /// Repository identifier (`<org>/<repo>`).
        repo_id: RepoId,
        /// Explicit quantization tag (e.g. `Q4_K_M`, `Q8_0`).
        quant: Option<String>,
        /// Optional git revision override (branch, tag, or commit SHA).
        revision: Option<String>,
    },
    /// Ollama registry reference.
    Ollama {
        /// Optional custom registry host (e.g. `registry.ollama.ai` or `localhost:11434`).
        host: Option<String>,
        /// Optional namespace (e.g. `library` or account name).
        namespace: Option<String>,
        /// Model identifier.
        model: String,
        /// Image tag (e.g. `latest`, `8b`, `q4_k_m`).
        tag: Option<String>,
    },
    /// Local filesystem path to a model file or directory.
    Local {
        /// Path on the local filesystem.
        path: PathBuf,
    },
}

impl ModelSourceUri {
    /// Parses a model source URI string into a strongly-typed [`ModelSourceUri`].
    ///
    /// # Formats supported:
    /// - `hf://<org>/<repo>[:<QUANT>]` (with optional `@<revision>`)
    /// - `ollama://[<host>/][<namespace>/]<model>[:<tag>]`
    /// - `file://<path>`
    /// - `<path>` (plain filesystem path)
    ///
    /// # Errors
    /// Returns [`HubError::InvalidRepoId`] or [`HubError::InvalidUrl`] if syntax is malformed.
    pub fn parse(input: &str) -> Result<Self> {
        let trimmed = input.trim();
        if trimmed.is_empty() {
            return Err(HubError::InvalidRepoId {
                input: String::new(),
                reason: "model source URI cannot be empty",
            });
        }

        if let Some(hf_rest) = trimmed.strip_prefix("hf://") {
            return Self::parse_hf(hf_rest, trimmed);
        }

        if let Some(ollama_rest) = trimmed.strip_prefix("ollama://") {
            return Self::parse_ollama(ollama_rest, trimmed);
        }

        if let Some(file_rest) = trimmed.strip_prefix("file://") {
            return Ok(Self::Local {
                path: PathBuf::from(file_rest),
            });
        }

        Ok(Self::Local {
            path: PathBuf::from(trimmed),
        })
    }

    fn parse_hf(rest: &str, original: &str) -> Result<Self> {
        let (repo_and_rev, quant) = match rest.split_once(':') {
            Some((before_colon, after_colon)) => {
                let q = after_colon.trim();
                let quant_opt = if q.is_empty() {
                    None
                } else {
                    Some(q.to_owned())
                };
                (before_colon, quant_opt)
            }
            None => (rest, None),
        };

        let (repo_str, revision) = match repo_and_rev.split_once('@') {
            Some((before_at, rev)) => {
                let r = rev.trim();
                let rev_opt = if r.is_empty() {
                    None
                } else {
                    Some(r.to_owned())
                };
                (before_at, rev_opt)
            }
            None => (repo_and_rev, None),
        };

        let repo_id = RepoId::parse(repo_str).map_err(|err| {
            tracing::warn!(error = %err, original_input = original, "Failed parsing RepoId in hf:// URI");
            err
        })?;

        Ok(Self::Hf {
            repo_id,
            quant,
            revision,
        })
    }

    fn parse_ollama(rest: &str, original: &str) -> Result<Self> {
        let clean = rest.trim().trim_matches('/');
        if clean.is_empty() {
            return Err(HubError::InvalidUrl {
                url: original.to_owned(),
                reason: "ollama URI must contain a model name",
            });
        }
        if clean.contains("..")
            || clean.contains('\\')
            || clean.chars().any(|ch| {
                ch.is_control() || ch.is_whitespace() || matches!(ch, '@' | '?' | '#' | '%')
            })
        {
            return Err(HubError::InvalidUrl {
                url: original.to_owned(),
                reason: "ollama URI contains path traversal, userinfo, query, or forbidden characters",
            });
        }

        let segments: Vec<&str> = clean.split('/').collect();
        if segments
            .iter()
            .any(|seg| seg.trim().is_empty() || seg.trim() == ".")
        {
            return Err(HubError::InvalidUrl {
                url: original.to_owned(),
                reason: "ollama URI contains empty or relative path segments",
            });
        }
        let (host, namespace, model_spec) = match segments.as_slice() {
            [model] => (None, None, *model),
            [ns, model] => (None, Some((*ns).to_owned()), *model),
            [h, ns, model] => {
                if !is_valid_ollama_host_authority(h) {
                    return Err(HubError::InvalidUrl {
                        url: original.to_owned(),
                        reason: "ollama URI contains an invalid registry host or port",
                    });
                }
                (Some((*h).to_owned()), Some((*ns).to_owned()), *model)
            }
            _ => {
                return Err(HubError::InvalidUrl {
                    url: original.to_owned(),
                    reason: "ollama URI contains too many path segments (expected [host/][namespace/]model[:tag])",
                });
            }
        };

        let (model, tag) = match model_spec.split_once(':') {
            Some((m, t)) => {
                let t_trim = t.trim();
                let tag_opt = if t_trim.is_empty() {
                    None
                } else {
                    Some(t_trim.to_owned())
                };
                (m.trim().to_owned(), tag_opt)
            }
            None => (model_spec.trim().to_owned(), None),
        };

        if model.is_empty() {
            return Err(HubError::InvalidUrl {
                url: original.to_owned(),
                reason: "ollama URI model name cannot be empty",
            });
        }

        Ok(Self::Ollama {
            host,
            namespace,
            model,
            tag,
        })
    }

    /// Returns `true` if this URI points to a Hugging Face Hub repository.
    #[must_use]
    pub const fn is_hf(&self) -> bool {
        matches!(self, Self::Hf { .. })
    }

    /// Returns `true` if this URI points to an Ollama registry model.
    #[must_use]
    pub const fn is_ollama(&self) -> bool {
        matches!(self, Self::Ollama { .. })
    }

    /// Returns `true` if this URI points to a local filesystem path.
    #[must_use]
    pub const fn is_local(&self) -> bool {
        matches!(self, Self::Local { .. })
    }

    /// Returns the requested quantization tag if specified on an `hf://` URI.
    #[must_use]
    pub fn quant(&self) -> Option<&str> {
        match self {
            Self::Hf { quant, .. } => quant.as_deref(),
            Self::Ollama { tag, .. } => tag.as_deref(),
            Self::Local { .. } => None,
        }
    }

    /// Returns the target repository identifier for `hf://` URIs.
    #[must_use]
    pub const fn repo_id(&self) -> Option<&RepoId> {
        match self {
            Self::Hf { repo_id, .. } => Some(repo_id),
            Self::Ollama { .. } | Self::Local { .. } => None,
        }
    }

    /// Returns the optional git revision override for `hf://` URIs.
    #[must_use]
    pub fn revision(&self) -> Option<&str> {
        match self {
            Self::Hf { revision, .. } => revision.as_deref(),
            Self::Ollama { .. } | Self::Local { .. } => None,
        }
    }

    /// Returns the local filesystem path for `local://` or plain path URIs.
    #[must_use]
    pub fn local_path(&self) -> Option<&Path> {
        match self {
            Self::Local { path } => Some(path.as_path()),
            Self::Hf { .. } | Self::Ollama { .. } => None,
        }
    }
}

impl FromStr for ModelSourceUri {
    type Err = HubError;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse(s)
    }
}

impl fmt::Display for ModelSourceUri {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Hf {
                repo_id,
                quant,
                revision,
            } => {
                f.write_str("hf://")?;
                write!(f, "{repo_id}")?;
                if let Some(rev) = revision {
                    write!(f, "@{rev}")?;
                }
                if let Some(q) = quant {
                    write!(f, ":{q}")?;
                }
                Ok(())
            }
            Self::Ollama {
                host,
                namespace,
                model,
                tag,
            } => {
                f.write_str("ollama://")?;
                if let Some(h) = host {
                    write!(f, "{h}/")?;
                }
                if let Some(ns) = namespace {
                    write!(f, "{ns}/")?;
                }
                write!(f, "{model}")?;
                if let Some(t) = tag {
                    write!(f, ":{t}")?;
                }
                Ok(())
            }
            Self::Local { path } => write!(f, "{}", path.display()),
        }
    }
}

pub(crate) fn is_valid_ollama_host_authority(host: &str) -> bool {
    if host.is_empty()
        || host.contains("..")
        || host.chars().any(|ch| {
            ch.is_control()
                || ch.is_whitespace()
                || matches!(ch, '@' | '?' | '#' | '%' | '/' | '\\')
        })
    {
        return false;
    }
    if let Some(after_open) = host.strip_prefix('[') {
        let Some((ipv6_lit, rest_port)) = after_open.split_once(']') else {
            return false;
        };
        if let Err(err) = ipv6_lit.parse::<std::net::Ipv6Addr>() {
            tracing::trace!(error = %err, ipv6_lit, "invalid IPv6 literal in ollama URI");
            return false;
        }
        if rest_port.is_empty() {
            return true;
        }
        return match rest_port.strip_prefix(':') {
            Some(p_str) => matches!(p_str.parse::<u16>(), Ok(p) if p > 0),
            None => false,
        };
    }
    let hostname = match host.split_once(':') {
        Some((h, p_str)) => {
            if p_str.contains(':') {
                return false;
            }
            match p_str.parse::<u16>() {
                Ok(p) if p > 0 => h,
                _ => return false,
            }
        }
        None => host,
    };
    !hostname.is_empty()
        && !hostname.starts_with('.')
        && !hostname.ends_with('.')
        && !hostname.starts_with('-')
        && !hostname.ends_with('-')
        && hostname
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '-' | '.' | '_'))
}
