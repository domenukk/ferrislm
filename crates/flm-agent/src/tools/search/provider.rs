#![forbid(unsafe_code)]
//! Web search provider trait, data models, and API key management.
//!
//! Enforces API key hygiene by ensuring secrets are never accepted from conversation
//! or tool arguments, never logged above `trace`, and masked in all display and debug formats.

use std::{fmt, fmt::Write as _, future::Future, pin::Pin};

use serde::{Deserialize, Serialize};

use crate::{
    names::{ARG_QUERY, ENV_FLM_WEB_SEARCH_API_KEY, MASKED_SECRET, TOOL_NAME_WEB_SEARCH},
    tool::ToolError,
    types::ToolName,
};

/// A single search result entry returned by a [`WebSearchProvider`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchResult {
    /// Title of the search result item.
    pub title: String,
    /// Canonical URL of the result page.
    pub url: String,
    /// Descriptive snippet or summary of the content.
    pub snippet: String,
}

impl SearchResult {
    /// Creates a new search result entry.
    #[must_use]
    pub const fn new(title: String, url: String, snippet: String) -> Self {
        Self {
            title,
            url,
            snippet,
        }
    }
}

/// Secure wrapper for an API key preventing accidental leakage in logs or debug displays.
#[derive(Clone, PartialEq, Eq, Default)]
pub struct ApiKey(String);

impl ApiKey {
    /// Creates a new secure `ApiKey` wrapper.
    #[must_use]
    pub fn new(key: impl Into<String>) -> Self {
        Self(key.into())
    }

    /// Exposes the underlying secret value for authorized HTTP authorization headers.
    #[must_use]
    pub fn expose_secret(&self) -> &str {
        &self.0
    }

    /// Returns `true` if the key contains no characters.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("ApiKey").field(&MASKED_SECRET).finish()
    }
}

impl fmt::Display for ApiKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(MASKED_SECRET)
    }
}

impl Serialize for ApiKey {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_str(MASKED_SECRET)
    }
}

impl<'de> Deserialize<'de> for ApiKey {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let s = String::deserialize(deserializer)?;
        Ok(Self::new(s))
    }
}

/// Resolves the web search API key strictly from the environment variable.
///
/// Under no circumstances is the API key resolved from conversation messages or tool arguments.
/// The resolution is logged strictly at `trace` level with the secret value masked.
#[must_use]
pub fn resolve_api_key_from_env() -> Option<ApiKey> {
    match std::env::var(ENV_FLM_WEB_SEARCH_API_KEY) {
        Ok(val) => {
            let trimmed = val.trim();
            if trimmed.is_empty() {
                tracing::trace!("web search API key environment variable is empty");
                None
            } else {
                tracing::trace!("resolved web search API key from environment variable");
                Some(ApiKey::new(trimmed))
            }
        }
        Err(std::env::VarError::NotPresent) => {
            tracing::trace!("web search API key environment variable not present");
            None
        }
        Err(std::env::VarError::NotUnicode(_)) => {
            tracing::warn!(
                "web search API key environment variable contains invalid unicode bytes"
            );
            None
        }
    }
}

/// Boxed pinned future for asynchronous web search provider execution.
pub type SearchFuture<'a> =
    Pin<Box<dyn Future<Output = Result<Vec<SearchResult>, ToolError>> + Send + 'a>>;

/// Pluggable web search provider interface.
pub trait WebSearchProvider: Send + Sync + fmt::Debug {
    /// Executes a web search for the given query, returning up to `limit` results.
    fn search<'a>(&'a self, query: &'a str, limit: usize) -> SearchFuture<'a>;
}

/// Validates search query text against size and content constraints.
///
/// # Errors
///
/// Returns [`ToolError::InvalidArgs`] if the query is empty, whitespace-only, or exceeds 1000 characters.
pub fn validate_search_query(query: &str) -> Result<String, ToolError> {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return Err(ToolError::InvalidArgs {
            name: ToolName::new(TOOL_NAME_WEB_SEARCH),
            reason: format!("argument '{ARG_QUERY}' cannot be empty or whitespace-only"),
        });
    }

    if trimmed.len() > 1000 {
        return Err(ToolError::InvalidArgs {
            name: ToolName::new(TOOL_NAME_WEB_SEARCH),
            reason: format!(
                "argument '{ARG_QUERY}' of length {} exceeds maximum allowed length of 1000 characters",
                trimmed.len()
            ),
        });
    }

    Ok(trimmed.to_owned())
}

/// Structured failure record captured from a single search backend attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchBackendFailure {
    /// Canonical identifier of the backend that failed (e.g. `"ddg_html"`, `"bing_html"`).
    pub backend: &'static str,
    /// Concrete [`ToolError`] returned by the backend.
    pub error: ToolError,
}

impl SearchBackendFailure {
    /// Creates a new backend failure record.
    #[must_use]
    pub const fn new(backend: &'static str, error: ToolError) -> Self {
        Self { backend, error }
    }
}

/// Builds an explicit [`ToolError::Unavailable`] summarizing every failed search backend.
///
/// Ensures no underlying error (bot challenge, HTTP status, timeout, or `NetworkConfig` denial)
/// is ever hidden behind another failure.
#[must_use]
pub fn aggregate_backend_failures(context: &str, failures: &[SearchBackendFailure]) -> ToolError {
    let mut detail = String::from(context);
    if !failures.is_empty() {
        detail.push_str(": ");
        for (idx, failure) in failures.iter().enumerate() {
            if idx > 0 {
                detail.push_str("; ");
            }
            if let Err(err) = write!(detail, "{} => {}", failure.backend, failure.error) {
                tracing::error!(
                    error = %err,
                    backend = failure.backend,
                    "failed formatting aggregate search backend error"
                );
            }
        }
    }
    ToolError::Unavailable {
        name: ToolName::new(TOOL_NAME_WEB_SEARCH),
        detail,
    }
}
