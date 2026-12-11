#![forbid(unsafe_code)]
//! Web search agent tool implementing [`Tool`] with network permissions.

use std::{sync::Arc, time::Duration};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    names::TOOL_NAME_WEB_SEARCH,
    permission::Permission,
    tool::{Tool, ToolError, ToolFuture, ToolSpec},
    tools::search::{
        mock::MockSearchProvider,
        provider::{SearchResult, WebSearchProvider, validate_search_query},
    },
};

/// Strongly typed arguments for web search.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct WebSearchArgs {
    /// The search query string to execute.
    pub query: String,
    /// Optional maximum number of search results to return.
    #[serde(default)]
    pub limit: Option<usize>,
}

/// Strongly typed response payload for web search.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebSearchResult<'a> {
    /// Sanitized search query.
    pub query: &'a str,
    /// Number of results returned.
    pub count: usize,
    /// Results list.
    pub results: Vec<SearchResult>,
}

/// Default maximum number of results to return per query (5).
pub const DEFAULT_SEARCH_RESULT_LIMIT: usize = 5;

/// Upper limit cap on search results (10).
pub const MAX_SEARCH_RESULT_LIMIT: usize = 10;

/// Web search agent tool delegating to a pluggable [`WebSearchProvider`].
#[derive(Debug, Clone)]
pub struct WebSearchTool {
    provider: Arc<dyn WebSearchProvider>,
    spec: ToolSpec,
    default_limit: usize,
    max_limit: usize,
    timeout: Duration,
}

impl WebSearchTool {
    /// Creates a new `WebSearchTool` backed by the provided search provider using the `[agent]`
    /// configured tool timeout (`L75.J.5`).
    #[must_use]
    pub fn new(provider: Arc<dyn WebSearchProvider>) -> Self {
        let default_tunables = flm_config::AgentTunablesConfig::default();
        let spec =
            ToolSpec::for_rust_tool::<Self>(crate::prompts::render_tool_web_search_description());

        Self {
            provider,
            spec,
            default_limit: DEFAULT_SEARCH_RESULT_LIMIT,
            max_limit: MAX_SEARCH_RESULT_LIMIT,
            timeout: default_tunables.tool_timeout(),
        }
    }

    /// Creates a `WebSearchTool` with its execution timeout resolved from `[agent]` in `config` (`L75.J.5`).
    #[must_use]
    pub fn with_config(
        provider: Arc<dyn WebSearchProvider>,
        config: &flm_config::FlmConfig,
    ) -> Self {
        Self::new(provider).with_timeout(config.agent.tool_timeout())
    }

    /// Creates a `WebSearchTool` initialized with the default HTTP search provider (`L126.A.1`).
    #[must_use]
    pub fn with_default_provider() -> Self {
        Self::new(Arc::new(
            crate::tools::search::http::HttpSearchProvider::default_provider(),
        ))
    }

    /// Creates a `WebSearchTool` initialized with an in-memory mock search provider.
    #[must_use]
    pub fn with_mock() -> Self {
        Self::new(Arc::new(MockSearchProvider::new()))
    }

    /// Configures execution timeout.
    #[must_use]
    pub const fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Configures default and maximum search result limits.
    #[must_use]
    pub const fn with_limits(mut self, default_limit: usize, max_limit: usize) -> Self {
        self.default_limit = default_limit;
        self.max_limit = max_limit;
        self
    }

    /// Returns a reference to the active search provider.
    #[must_use]
    pub fn provider(&self) -> &Arc<dyn WebSearchProvider> {
        &self.provider
    }

    async fn execute_async(&self, args: &Value) -> Result<Value, ToolError> {
        self.spec.validate_args(args)?;

        let parsed_args =
            WebSearchArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("missing or invalid arguments for web_search: {err}"),
            })?;

        let clean_query = validate_search_query(&parsed_args.query)?;
        let limit = parsed_args
            .limit
            .map_or(self.default_limit, |l| l.clamp(1, self.max_limit));

        let results_future = self.provider.search(&clean_query, limit);
        let timeout_ms = match u64::try_from(self.timeout.as_millis()) {
            Ok(ms) => ms,
            Err(err) => {
                tracing::warn!(error = %err, "WebSearchTool timeout millis exceeded u64, clamping");
                u64::MAX
            }
        };

        let results = tokio::time::timeout(self.timeout, results_future)
            .await
            .map_err(|elapsed| {
                tracing::warn!(error = %elapsed, query = %clean_query, "WebSearchTool timed out");
                ToolError::Timeout {
                    name: self.name().clone(),
                    timeout_ms,
                }
            })??;

        let res = WebSearchResult {
            query: &clean_query,
            count: results.len(),
            results,
        };
        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing search result: {err}"),
        })
    }
}

impl Default for WebSearchTool {
    fn default() -> Self {
        Self::with_default_provider()
    }
}

impl Tool for WebSearchTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Network
    }

    fn timeout(&self) -> Duration {
        self.timeout
    }

    fn execute<'a>(&'a self, args: &'a Value) -> ToolFuture<'a> {
        Box::pin(self.execute_async(args))
    }
}

crate::impl_rust_tool_for!(
    WebSearchTool,
    TOOL_NAME_WEB_SEARCH,
    WebSearchArgs,
    crate::prompts::render_tool_web_search_description()
);
