#![forbid(unsafe_code)]
//! Pluggable web search provider infrastructure and `web_search` agent tool.
//!
//! Implements milestone **L16.11** with:
//! - [`WebSearchProvider`] pluggable trait for offline mocks and live search APIs.
//! - [`MockSearchProvider`] for deterministic test harnesses.
//! - [`HttpSearchProvider`] for zero-key public web search (`DuckDuckGo` HTML, `MediaWiki`,
//!   `DuckDuckGo` Instant Answer, bounded `Bing` HTML fallback) and custom JSON endpoints.
//! - [`ddg_html`] tag-aware HTML result extractors and explicit anti-bot challenge detection.
//! - API key isolation via [`ApiKey`] resolved exclusively from `FLM_WEB_SEARCH_API_KEY`.
//! - [`WebSearchTool`] integrating network permissions and structured result limits.

pub mod ddg_html;
pub mod http;
pub mod mock;
pub mod provider;
pub mod tool;

pub use ddg_html::{
    DEFAULT_BING_HTML_SEARCH_ENDPOINT, DEFAULT_DDG_HTML_SEARCH_ENDPOINT,
    HTTP_STATUS_DDG_BOT_CHALLENGE, clean_html_text, decode_ddg_redirect_url, decode_html_entities,
    detect_search_challenge, parse_bing_html_results, parse_ddg_html_results,
};
#[cfg(not(target_arch = "wasm32"))]
pub use http::PublicSearchEndpoints;
pub use http::{DEFAULT_SEARCH_HTTP_TIMEOUT, HttpSearchProvider};
pub use mock::MockSearchProvider;
pub use provider::{
    ApiKey, SearchBackendFailure, SearchFuture, SearchResult, WebSearchProvider,
    aggregate_backend_failures, resolve_api_key_from_env, validate_search_query,
};
pub use tool::{DEFAULT_SEARCH_RESULT_LIMIT, MAX_SEARCH_RESULT_LIMIT, WebSearchTool};
