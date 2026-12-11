#![forbid(unsafe_code)]
//! Generic HTTP search provider implementation.
//!
//! Supports zero-key public web search via concurrent `DuckDuckGo` HTML
//! (`html.duckduckgo.com/html/`), `MediaWiki` Action API v2 (`en.wikipedia.org`), and
//! `DuckDuckGo` Instant Answer JSON (`api.duckduckgo.com`) with bounded `Bing` HTML
//! (`www.bing.com/search`) fallback on native targets, plus custom / API-key JSON endpoints
//! configured via `FLM_WEB_SEARCH_ENDPOINT` and `FLM_WEB_SEARCH_API_KEY` (`SearXNG`,
//! Tavily, Exa, Brave Search `web.results`, Serper `organic`, or standard `{"results": [...]}`).

use std::{collections::HashSet, fmt, time::Duration};

use serde::Deserialize;
use serde_json::Value;

#[cfg(not(target_arch = "wasm32"))]
use crate::tools::http::{HttpFetchArgs, HttpFetchTool};
#[cfg(target_arch = "wasm32")]
use crate::tools::http::{
    HttpMethod, HttpRequestArgs, HttpRequestResult, HttpRequestTool, ResponseFormat,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::tools::search::{
    ddg_html::{
        DEFAULT_BING_HTML_SEARCH_ENDPOINT, DEFAULT_DDG_HTML_SEARCH_ENDPOINT,
        HTTP_STATUS_DDG_BOT_CHALLENGE, MAX_HTML_SCAN_BYTES, parse_bing_html_results,
        parse_ddg_html_results,
    },
    provider::{SearchBackendFailure, aggregate_backend_failures},
};
use crate::{
    names::{AUTH_BEARER_PREFIX, HEADER_AUTHORIZATION, TOOL_NAME_WEB_SEARCH},
    tool::ToolError,
    tools::search::{
        ddg_html::{
            clean_html_text, detect_search_challenge, is_bing_search_url, is_ddg_api_url,
            is_ddg_html_url, is_domain_or_subdomain, is_loopback_http_url, is_wikipedia_api_url,
            parse_search_url,
        },
        provider::{
            ApiKey, SearchFuture, SearchResult, WebSearchProvider, resolve_api_key_from_env,
        },
    },
    types::ToolName,
};

/// Default timeout for HTTP search provider requests (10 seconds).
pub const DEFAULT_SEARCH_HTTP_TIMEOUT: Duration = Duration::from_secs(10);

/// Environment variable overriding the default HTTP search endpoint URL (`L126.A.1`).
pub const ENV_FLM_WEB_SEARCH_ENDPOINT: &str = "FLM_WEB_SEARCH_ENDPOINT";

/// Default zero-key public JSON search endpoint (`MediaWiki` Action API v2 search) (`L126.A.1`).
pub const DEFAULT_PUBLIC_SEARCH_ENDPOINT: &str = "https://en.wikipedia.org/w/api.php?action=query&list=search&format=json&formatversion=2&errorformat=plaintext&origin=*";

/// Companion zero-key public JSON instant-answer endpoint (`DuckDuckGo` Instant Answer API).
pub const DEFAULT_INSTANT_ANSWER_ENDPOINT: &str =
    "https://api.duckduckgo.com/?format=json&no_html=1&skip_disambig=1";

const HEADER_BRAVE_TOKEN: &str = "X-Subscription-Token";
const HEADER_USER_AGENT: &str = "User-Agent";
const HEADER_API_USER_AGENT: &str = "Api-User-Agent";
#[cfg(not(target_arch = "wasm32"))]
const HEADER_ACCEPT: &str = "Accept";
#[cfg(not(target_arch = "wasm32"))]
const HEADER_ACCEPT_LANGUAGE: &str = "Accept-Language";
#[cfg(not(target_arch = "wasm32"))]
const ACCEPT_HTML_VALUE: &str = "text/html, application/xhtml+xml";
#[cfg(not(target_arch = "wasm32"))]
const ACCEPT_LANGUAGE_EN_VALUE: &str = "en-US,en;q=0.9";

const WIKIPEDIA_HOST_MARKER: &str = "wikipedia.org";
const DDG_API_HOST_MARKER: &str = "api.duckduckgo.com";
const DDG_HTML_HOST_MARKER: &str = "html.duckduckgo.com";
const BRAVE_API_HOST: &str = "api.search.brave.com";
const BING_HOST_MARKER: &str = "bing.com";

#[cfg(not(target_arch = "wasm32"))]
const BACKEND_LABEL_DDG_HTML: &str = "ddg_html";
#[cfg(not(target_arch = "wasm32"))]
const BACKEND_LABEL_BING_HTML: &str = "bing_html";
#[cfg(not(target_arch = "wasm32"))]
const BACKEND_LABEL_WIKIPEDIA: &str = "wikipedia";
#[cfg(not(target_arch = "wasm32"))]
const BACKEND_LABEL_DDG_INSTANT: &str = "ddg_instant";
#[cfg(not(target_arch = "wasm32"))]
const INITIAL_PUBLIC_BACKENDS_COUNT: usize = 3;

const HTTP_STATUS_ERROR_MIN: u16 = 400;
const DDG_TITLE_SPLIT_DELIMITER: &str = " - ";
const MAX_DDG_SPLIT_TITLE_LEN: usize = 80;
const FALLBACK_DDG_TITLE_CHARS: usize = 72;

/// Endpoint bundle used by zero-config multi-backend public web search on native targets.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublicSearchEndpoints {
    /// Primary `DuckDuckGo` HTML web search endpoint.
    pub ddg_html: String,
    /// Fallback `Bing` HTML web search endpoint queried once if `ddg_html` fails or returns empty.
    pub bing_html: String,
    /// `MediaWiki` Action API v2 search endpoint.
    pub wikipedia: String,
    /// `DuckDuckGo` Instant Answer JSON endpoint.
    pub ddg_instant: String,
}

#[cfg(not(target_arch = "wasm32"))]
impl Default for PublicSearchEndpoints {
    fn default() -> Self {
        Self {
            ddg_html: DEFAULT_DDG_HTML_SEARCH_ENDPOINT.to_owned(),
            bing_html: DEFAULT_BING_HTML_SEARCH_ENDPOINT.to_owned(),
            wikipedia: DEFAULT_PUBLIC_SEARCH_ENDPOINT.to_owned(),
            ddg_instant: DEFAULT_INSTANT_ANSWER_ENDPOINT.to_owned(),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SearchRequestMode {
    JsonApi,
    HtmlPage,
}

#[cfg(not(target_arch = "wasm32"))]
struct RawHttpResponse {
    status_code: u16,
    status_text: String,
    content: String,
}

#[derive(Debug, Default)]
struct DdgInstantAnswerHits {
    primary: Vec<SearchResult>,
    related: Vec<SearchResult>,
}

/// Generic HTTP web search provider communicating with zero-key public backends and JSON search APIs.
pub struct HttpSearchProvider {
    endpoint_url: String,
    api_key: Option<ApiKey>,
    #[cfg(not(target_arch = "wasm32"))]
    fetch_tool: HttpFetchTool,
    #[cfg(not(target_arch = "wasm32"))]
    public_endpoints: Option<PublicSearchEndpoints>,
    #[cfg(target_arch = "wasm32")]
    request_tool: HttpRequestTool,
    timeout: Duration,
    explicit_loopback: bool,
}

impl fmt::Debug for HttpSearchProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HttpSearchProvider")
            .field("endpoint_url", &self.endpoint_url)
            .field("api_key", &self.api_key)
            .field("timeout", &self.timeout)
            .finish_non_exhaustive()
    }
}

impl Default for HttpSearchProvider {
    fn default() -> Self {
        Self::default_provider()
    }
}

impl HttpSearchProvider {
    /// Creates a new `HttpSearchProvider` with an explicit endpoint URL and optional API key.
    #[must_use]
    pub fn new(endpoint_url: impl Into<String>, api_key: Option<ApiKey>) -> Self {
        Self {
            endpoint_url: endpoint_url.into(),
            api_key,
            #[cfg(not(target_arch = "wasm32"))]
            fetch_tool: HttpFetchTool::new().with_timeout(DEFAULT_SEARCH_HTTP_TIMEOUT),
            #[cfg(not(target_arch = "wasm32"))]
            public_endpoints: None,
            #[cfg(target_arch = "wasm32")]
            request_tool: HttpRequestTool::new(),
            timeout: DEFAULT_SEARCH_HTTP_TIMEOUT,
            explicit_loopback: false,
        }
    }

    /// Creates the default `HttpSearchProvider` backed by `FLM_WEB_SEARCH_ENDPOINT` (if set)
    /// or zero-config public search (`DuckDuckGo` HTML, `MediaWiki`, `DuckDuckGo` Instant Answer,
    /// with bounded `Bing` HTML fallback).
    #[must_use]
    pub fn default_provider() -> Self {
        let (endpoint, api_key) = match std::env::var(ENV_FLM_WEB_SEARCH_ENDPOINT) {
            Ok(val) if !val.trim().is_empty() => {
                let trimmed = val.trim().to_owned();
                let key = if trimmed == DEFAULT_PUBLIC_SEARCH_ENDPOINT
                    || is_unauthenticated_public_search_host(&trimmed)
                {
                    None
                } else {
                    resolve_api_key_from_env()
                };
                (trimmed, key)
            }
            Ok(_) | Err(std::env::VarError::NotPresent) => {
                (DEFAULT_PUBLIC_SEARCH_ENDPOINT.to_owned(), None)
            }
            Err(std::env::VarError::NotUnicode(_)) => {
                tracing::warn!(
                    env = ENV_FLM_WEB_SEARCH_ENDPOINT,
                    "web search endpoint environment variable contains non-UTF-8 bytes; using default public endpoints"
                );
                (DEFAULT_PUBLIC_SEARCH_ENDPOINT.to_owned(), None)
            }
        };
        let is_loopback = is_loopback_http_url(&endpoint);
        Self::new(endpoint, api_key).with_allow_loopback(is_loopback)
    }

    /// Creates an `HttpSearchProvider` resolving the API key from the environment variable
    /// (omitting credentials for unauthenticated public search hosts).
    #[must_use]
    pub fn from_env(endpoint_url: impl Into<String>) -> Self {
        let endpoint = endpoint_url.into();
        let api_key = if endpoint == DEFAULT_PUBLIC_SEARCH_ENDPOINT
            || is_unauthenticated_public_search_host(&endpoint)
        {
            None
        } else {
            resolve_api_key_from_env()
        };
        Self::new(endpoint, api_key)
    }

    /// Overrides the multi-backend public search endpoints (for mirrors or hermetic integration tests).
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn with_public_endpoints(mut self, endpoints: PublicSearchEndpoints) -> Self {
        self.public_endpoints = Some(endpoints);
        self
    }

    /// Returns the configured endpoint URL (`L126.A.1`).
    #[must_use]
    pub fn endpoint_url(&self) -> &str {
        &self.endpoint_url
    }

    /// Configures custom timeout for both the search provider and its underlying HTTP fetcher.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self.fetch_tool = self.fetch_tool.with_timeout(timeout);
        self
    }

    /// Configures custom timeout for the search provider on `wasm32`.
    #[cfg(target_arch = "wasm32")]
    #[must_use]
    pub const fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Configures loopback allowance for testing or local search services (e.g. local `SearXNG`).
    #[must_use]
    pub fn with_allow_loopback(mut self, allow: bool) -> Self {
        self.explicit_loopback = allow;
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.fetch_tool = self.fetch_tool.with_allow_loopback(allow);
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.request_tool = self.request_tool.with_allow_loopback(allow);
        }
        self
    }

    /// Applies [`flm_config::NetworkConfig`] allowlist / `blocked_domains` / loopback rules.
    #[must_use]
    pub fn with_network_config(mut self, net: &flm_config::NetworkConfig) -> Self {
        let keep_loopback = self.explicit_loopback
            || crate::tools::http::network_config_explicitly_allows_loopback(net);
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.fetch_tool = self
                .fetch_tool
                .with_network_config(net)
                .with_allow_loopback(keep_loopback);
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.request_tool = self
                .request_tool
                .with_network_config(net)
                .with_allow_loopback(keep_loopback);
        }
        self
    }

    fn build_request_url_for(endpoint_url: &str, query: &str, limit: usize) -> String {
        let encoded_query = url_encode(query);
        let delimiter = if endpoint_url.contains('?') { '&' } else { '?' };
        if is_wikipedia_api_url(endpoint_url) {
            format!(
                "{endpoint_url}{delimiter}srsearch={encoded_query}&srlimit={limit}&q={encoded_query}&limit={limit}"
            )
        } else if is_ddg_api_url(endpoint_url) || is_ddg_html_url(endpoint_url) {
            format!("{endpoint_url}{delimiter}q={encoded_query}")
        } else if is_brave_api_host(endpoint_url) || is_bing_search_url(endpoint_url) {
            format!("{endpoint_url}{delimiter}q={encoded_query}&count={limit}")
        } else {
            format!("{endpoint_url}{delimiter}q={encoded_query}&limit={limit}")
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn build_request_args(
        full_url: &str,
        mode: SearchRequestMode,
        api_key: Option<&ApiKey>,
    ) -> Result<Value, ToolError> {
        let mut headers = std::collections::BTreeMap::new();
        match mode {
            SearchRequestMode::JsonApi => {
                if let Some(auth) = auth_header_for_url(full_url, api_key) {
                    insert_native_header(&mut headers, auth.name, auth.value);
                }
                if is_wikipedia_host(full_url) {
                    let ua = crate::tools::WIKIPEDIA_API_USER_AGENT.to_owned();
                    insert_native_header(&mut headers, HEADER_USER_AGENT.to_owned(), ua.clone());
                    insert_native_header(&mut headers, HEADER_API_USER_AGENT.to_owned(), ua);
                }
            }
            SearchRequestMode::HtmlPage => {
                insert_native_header(
                    &mut headers,
                    HEADER_ACCEPT.to_owned(),
                    ACCEPT_HTML_VALUE.to_owned(),
                );
                insert_native_header(
                    &mut headers,
                    HEADER_ACCEPT_LANGUAGE.to_owned(),
                    ACCEPT_LANGUAGE_EN_VALUE.to_owned(),
                );
            }
        }

        let args = HttpFetchArgs {
            url: full_url.to_owned(),
            headers: if headers.is_empty() {
                None
            } else {
                Some(headers)
            },
            max_bytes: Some(MAX_HTML_SCAN_BYTES),
        };
        serde_json::to_value(args).map_err(|err| ToolError::Internal {
            name: ToolName::new(TOOL_NAME_WEB_SEARCH),
            message: format!("failed to serialize search HTTP fetch arguments: {err}"),
        })
    }

    #[cfg(target_arch = "wasm32")]
    fn build_request_args(full_url: &str, api_key: Option<&ApiKey>) -> Result<Value, ToolError> {
        let mut headers = std::collections::BTreeMap::new();
        if let Some(auth) = auth_header_for_url(full_url, api_key) {
            insert_wasm_header(&mut headers, auth.name, auth.value);
        }
        if is_wikipedia_host(full_url) {
            let ua = crate::tools::WIKIPEDIA_API_USER_AGENT.to_owned();
            insert_wasm_header(&mut headers, HEADER_USER_AGENT.to_owned(), ua.clone());
            insert_wasm_header(&mut headers, HEADER_API_USER_AGENT.to_owned(), ua);
        }
        let args = HttpRequestArgs {
            url: full_url.to_owned(),
            method: HttpMethod::Get,
            query_params: std::collections::BTreeMap::new(),
            headers,
            body: None,
            response_format: ResponseFormat::Auto,
            save_path: None,
        };
        serde_json::to_value(args).map_err(|err| ToolError::Internal {
            name: ToolName::new(TOOL_NAME_WEB_SEARCH),
            message: format!("failed to serialize wasm32 search request arguments: {err}"),
        })
    }

    fn parse_search_results_strict(
        json_body: &Value,
        limit: usize,
    ) -> Result<Vec<SearchResult>, ToolError> {
        match MediaWikiSearchEnvelope::deserialize(json_body) {
            Ok(envelope) => {
                let mut wiki_results = Vec::with_capacity(envelope.query.search.len().min(limit));
                for hit in envelope.query.search.into_iter().take(limit) {
                    let title = hit.title.trim();
                    if title.is_empty() {
                        continue;
                    }
                    let clean_snippet = clean_html_text(&hit.snippet);
                    let slug = title.replace(' ', "_");
                    let url = format!("https://en.wikipedia.org/wiki/{}", url_encode(&slug));
                    wiki_results.push(SearchResult::new(title.to_owned(), url, clean_snippet));
                }
                return Ok(wiki_results);
            }
            Err(err) => {
                tracing::trace!(error = %err, "search response is not a MediaWiki v2 envelope");
            }
        }

        match BraveSearchEnvelope::deserialize(json_body) {
            Ok(envelope) => return Self::convert_raw_items_strict(envelope.web.results, limit),
            Err(err) => {
                tracing::trace!(error = %err, "search response is not a Brave web envelope");
            }
        }

        match SerperOrganicEnvelope::deserialize(json_body) {
            Ok(serper) => return Self::convert_raw_items_strict(serper.organic, limit),
            Err(err) => {
                tracing::trace!(error = %err, "search response is not a Serper organic envelope");
            }
        }

        match DuckDuckGoInstantAnswerEnvelope::deserialize(json_body) {
            Ok(ddg) if ddg.has_any_ddg_field() => {
                let hits = extract_ddg_instant_answer_hits(ddg, limit);
                return Ok(merge_unique_results(limit, &[&hits.primary, &hits.related]));
            }
            Ok(_) => {}
            Err(err) => {
                tracing::trace!(
                    error = %err,
                    "search response is not a DuckDuckGo Instant Answer envelope"
                );
            }
        }

        match RawSearchEnvelope::deserialize(json_body) {
            Ok(envelope) => return Self::convert_raw_items_strict(envelope.results, limit),
            Err(err) => {
                tracing::trace!(error = %err, "search response is not a standard results envelope");
            }
        }

        match Vec::<RawSearchItem>::deserialize(json_body) {
            Ok(items) => return Self::convert_raw_items_strict(items, limit),
            Err(err) => {
                tracing::trace!(error = %err, "search response is not a raw search result array");
            }
        }

        if json_body.as_object().is_some_and(serde_json::Map::is_empty) {
            return Ok(Vec::new());
        }

        Err(ToolError::ExecutionFailed {
            name: ToolName::new(TOOL_NAME_WEB_SEARCH),
            message: "unrecognized search provider JSON response schema (expected MediaWiki query.search, Brave web.results, Serper organic, DuckDuckGo Instant Answer, {\"results\": [...]}, or result array)".to_owned(),
        })
    }

    fn convert_raw_items_strict(
        items: Vec<RawSearchItem>,
        limit: usize,
    ) -> Result<Vec<SearchResult>, ToolError> {
        let had_items = !items.is_empty();
        let converted: Vec<SearchResult> = items
            .into_iter()
            .filter_map(Self::convert_raw_item)
            .take(limit)
            .collect();
        if had_items && limit > 0 && converted.is_empty() {
            return Err(ToolError::ExecutionFailed {
                name: ToolName::new(TOOL_NAME_WEB_SEARCH),
                message: "search provider returned non-empty result entries missing both title and url/link fields".to_owned(),
            });
        }
        Ok(converted)
    }

    fn convert_raw_item(item: RawSearchItem) -> Option<SearchResult> {
        let title = item.title.as_deref().unwrap_or("").trim().to_owned();
        let url = item
            .url
            .or(item.link)
            .as_deref()
            .unwrap_or("")
            .trim()
            .to_owned();
        let snippet = item
            .snippet
            .or(item.description)
            .or(item.content)
            .as_deref()
            .unwrap_or("")
            .trim()
            .to_owned();

        if url.is_empty() && title.is_empty() {
            None
        } else {
            Some(SearchResult::new(title, url, snippet))
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    async fn fetch_raw_native(
        &self,
        full_url: &str,
        mode: SearchRequestMode,
        api_key: Option<&ApiKey>,
    ) -> Result<RawHttpResponse, ToolError> {
        let request_args = Self::build_request_args(full_url, mode, api_key)?;
        let outcome = self.fetch_tool.execute_async(&request_args).await?;
        let fetch_outcome =
            HttpFetchOutcome::deserialize(&outcome).map_err(|err| ToolError::ExecutionFailed {
                name: ToolName::new(TOOL_NAME_WEB_SEARCH),
                message: format!("invalid search fetch response: {err}"),
            })?;
        Ok(RawHttpResponse {
            status_code: fetch_outcome.status_code,
            status_text: fetch_outcome.status_text,
            content: fetch_outcome.content,
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    async fn fetch_and_parse_html_endpoint(
        &self,
        full_url: &str,
        backend_label: &'static str,
        limit: usize,
        parser: fn(&str, usize) -> Vec<SearchResult>,
    ) -> Result<Vec<SearchResult>, ToolError> {
        let resp = self
            .fetch_raw_native(full_url, SearchRequestMode::HtmlPage, None)
            .await?;
        let challenge_err = |reason: &str| ToolError::Unavailable {
            name: ToolName::new(TOOL_NAME_WEB_SEARCH),
            detail: format!(
                "search backend '{backend_label}' returned a bot challenge ({reason}, HTTP {})",
                resp.status_code
            ),
        };
        if (resp.status_code == HTTP_STATUS_DDG_BOT_CHALLENGE
            || resp.status_code >= HTTP_STATUS_ERROR_MIN)
            && let Some(reason) = detect_search_challenge(resp.status_code, &resp.content)
        {
            return Err(challenge_err(reason));
        }
        if resp.status_code >= HTTP_STATUS_ERROR_MIN {
            return Err(ToolError::Unavailable {
                name: ToolName::new(TOOL_NAME_WEB_SEARCH),
                detail: format!(
                    "search backend '{backend_label}' HTTP request failed with status {} ({})",
                    resp.status_code, resp.status_text
                ),
            });
        }
        if resp.content.trim().is_empty() {
            return Err(ToolError::Unavailable {
                name: ToolName::new(TOOL_NAME_WEB_SEARCH),
                detail: format!("search backend '{backend_label}' returned an empty HTML response"),
            });
        }
        let results = parser(&resp.content, limit);
        if results.is_empty()
            && let Some(reason) = detect_search_challenge(resp.status_code, &resp.content)
        {
            return Err(challenge_err(reason));
        }
        Ok(results)
    }

    async fn fetch_endpoint_json(
        &self,
        full_url: &str,
        api_key: Option<&ApiKey>,
    ) -> Result<Value, ToolError> {
        #[cfg(not(target_arch = "wasm32"))]
        let (status_code, status_text, content) = {
            let resp = self
                .fetch_raw_native(full_url, SearchRequestMode::JsonApi, api_key)
                .await?;
            (resp.status_code, resp.status_text, resp.content)
        };

        #[cfg(target_arch = "wasm32")]
        let (status_code, status_text, content) = {
            let request_args = Self::build_request_args(full_url, api_key)?;
            let outcome = crate::tool::Tool::execute(&self.request_tool, &request_args).await?;
            let req_res = HttpRequestResult::deserialize(&outcome).map_err(|err| {
                ToolError::ExecutionFailed {
                    name: ToolName::new(TOOL_NAME_WEB_SEARCH),
                    message: format!("invalid wasm32 search fetch response: {err}"),
                }
            })?;
            if req_res.status_code < HTTP_STATUS_ERROR_MIN
                && let Some(json_body) = req_res.json_body
            {
                return Ok(Value::from(json_body));
            }
            let text_body = if let Some(text) = req_res.text_body {
                text
            } else {
                tracing::trace!("wasm32 search fetch returned no text_body");
                String::new()
            };
            (req_res.status_code, String::new(), text_body)
        };

        if status_code >= HTTP_STATUS_ERROR_MIN {
            return Err(ToolError::Unavailable {
                name: ToolName::new(TOOL_NAME_WEB_SEARCH),
                detail: format!(
                    "search provider HTTP request failed with status {status_code} ({status_text})"
                ),
            });
        }

        serde_json::from_str::<Value>(&content).map_err(|err| {
            if let Some(challenge_reason) = detect_search_challenge(status_code, &content) {
                ToolError::Unavailable {
                    name: ToolName::new(TOOL_NAME_WEB_SEARCH),
                    detail: format!(
                        "search backend returned a bot challenge ({challenge_reason}, HTTP {status_code})"
                    ),
                }
            } else {
                ToolError::ExecutionFailed {
                    name: ToolName::new(TOOL_NAME_WEB_SEARCH),
                    message: format!("failed to parse search provider JSON response: {err}"),
                }
            }
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    async fn execute_public_search(
        &self,
        endpoints: &PublicSearchEndpoints,
        query: &str,
        limit: usize,
    ) -> Result<Vec<SearchResult>, ToolError> {
        let ddg_html_url = Self::build_request_url_for(&endpoints.ddg_html, query, limit);
        let wiki_url = Self::build_request_url_for(&endpoints.wikipedia, query, limit);
        let ddg_ia_url = Self::build_request_url_for(&endpoints.ddg_instant, query, limit);

        let (ddg_html_res, wiki_res, ddg_ia_res) = tokio::join!(
            self.fetch_and_parse_html_endpoint(
                &ddg_html_url,
                BACKEND_LABEL_DDG_HTML,
                limit,
                parse_ddg_html_results,
            ),
            self.fetch_endpoint_json(&wiki_url, None),
            self.fetch_endpoint_json(&ddg_ia_url, None),
        );

        let mut failures = Vec::new();
        let ddg_html_hits = match ddg_html_res {
            Ok(hits) => hits,
            Err(err) => {
                record_backend_failure(&mut failures, BACKEND_LABEL_DDG_HTML, err);
                Vec::new()
            }
        };
        let wiki_hits =
            match wiki_res.and_then(|json| Self::parse_search_results_strict(&json, limit)) {
                Ok(hits) => hits,
                Err(err) => {
                    record_backend_failure(&mut failures, BACKEND_LABEL_WIKIPEDIA, err);
                    Vec::new()
                }
            };
        let ddg_ia_hits =
            match ddg_ia_res.and_then(|json| parse_ddg_instant_answer_strict(&json, limit)) {
                Ok(hits) => hits,
                Err(err) => {
                    record_backend_failure(&mut failures, BACKEND_LABEL_DDG_INSTANT, err);
                    DdgInstantAnswerHits::default()
                }
            };

        let mut attempted_count = INITIAL_PUBLIC_BACKENDS_COUNT;
        let bing_html_hits = if ddg_html_hits.is_empty() {
            attempted_count = attempted_count.saturating_add(1);
            let bing_url = Self::build_request_url_for(&endpoints.bing_html, query, limit);
            match self
                .fetch_and_parse_html_endpoint(
                    &bing_url,
                    BACKEND_LABEL_BING_HTML,
                    limit,
                    parse_bing_html_results,
                )
                .await
            {
                Ok(hits) => hits,
                Err(err) => {
                    record_backend_failure(&mut failures, BACKEND_LABEL_BING_HTML, err);
                    Vec::new()
                }
            }
        } else {
            Vec::new()
        };

        if failures.len() >= attempted_count {
            return Err(aggregate_backend_failures(
                "all default public web search backends failed",
                &failures,
            ));
        }

        let merged = merge_unique_results(
            limit,
            &[
                &ddg_html_hits,
                &bing_html_hits,
                &ddg_ia_hits.primary,
                &wiki_hits,
                &ddg_ia_hits.related,
            ],
        );
        if merged.is_empty() && !failures.is_empty() {
            return Err(aggregate_backend_failures(
                "public web search returned no results and one or more backends failed",
                &failures,
            ));
        }
        Ok(merged)
    }

    async fn execute_search(
        &self,
        query: &str,
        limit: usize,
    ) -> Result<Vec<SearchResult>, ToolError> {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref custom_public) = self.public_endpoints {
            return Box::pin(self.execute_public_search(custom_public, query, limit)).await;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if self.endpoint_url == DEFAULT_PUBLIC_SEARCH_ENDPOINT {
            let defaults = PublicSearchEndpoints::default();
            return Box::pin(self.execute_public_search(&defaults, query, limit)).await;
        }

        let full_url = Self::build_request_url_for(&self.endpoint_url, query, limit);
        #[cfg(not(target_arch = "wasm32"))]
        if is_ddg_html_url(&self.endpoint_url) {
            return self
                .fetch_and_parse_html_endpoint(
                    &full_url,
                    BACKEND_LABEL_DDG_HTML,
                    limit,
                    parse_ddg_html_results,
                )
                .await;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if is_bing_search_url(&self.endpoint_url) {
            return self
                .fetch_and_parse_html_endpoint(
                    &full_url,
                    BACKEND_LABEL_BING_HTML,
                    limit,
                    parse_bing_html_results,
                )
                .await;
        }

        let api_key = if self.endpoint_url == DEFAULT_PUBLIC_SEARCH_ENDPOINT
            || is_unauthenticated_public_search_host(&full_url)
        {
            None
        } else {
            self.api_key.as_ref()
        };
        let parsed_json = self.fetch_endpoint_json(&full_url, api_key).await?;
        Self::parse_search_results_strict(&parsed_json, limit)
    }
}

struct SearchAuthHeader {
    name: String,
    value: String,
}

fn auth_header_for_url(full_url: &str, api_key: Option<&ApiKey>) -> Option<SearchAuthHeader> {
    let key = api_key?;
    if is_unauthenticated_public_search_host(full_url) {
        return None;
    }
    if is_brave_api_host(full_url) {
        Some(SearchAuthHeader {
            name: HEADER_BRAVE_TOKEN.to_owned(),
            value: key.expose_secret().to_owned(),
        })
    } else {
        Some(SearchAuthHeader {
            name: HEADER_AUTHORIZATION.to_owned(),
            value: format!("{AUTH_BEARER_PREFIX}{}", key.expose_secret()),
        })
    }
}

fn parsed_url_host_lower(raw_url: &str) -> Option<String> {
    parse_search_url(raw_url).map(|parsed| parsed.host.to_ascii_lowercase())
}

fn is_brave_api_host(raw_url: &str) -> bool {
    parsed_url_host_lower(raw_url).is_some_and(|host| host == BRAVE_API_HOST)
}

fn is_wikipedia_host(raw_url: &str) -> bool {
    parsed_url_host_lower(raw_url)
        .is_some_and(|host| is_domain_or_subdomain(&host, WIKIPEDIA_HOST_MARKER))
}

fn is_unauthenticated_public_search_host(raw_url: &str) -> bool {
    parsed_url_host_lower(raw_url).is_some_and(|host| {
        is_domain_or_subdomain(&host, WIKIPEDIA_HOST_MARKER)
            || host == DDG_API_HOST_MARKER
            || host == DDG_HTML_HOST_MARKER
            || is_domain_or_subdomain(&host, BING_HOST_MARKER)
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn record_backend_failure(
    failures: &mut Vec<SearchBackendFailure>,
    backend: &'static str,
    err: ToolError,
) {
    tracing::warn!(backend, error = %err, "public web search backend failed");
    failures.push(SearchBackendFailure::new(backend, err));
}

#[cfg(not(target_arch = "wasm32"))]
fn insert_native_header(
    headers: &mut std::collections::BTreeMap<String, crate::tools::MemoryValue>,
    name: String,
    value: String,
) {
    if headers
        .insert(name, crate::tools::MemoryValue::Text(value))
        .is_some()
    {
        tracing::trace!("overwrote duplicate header in search HTTP request");
    }
}

#[cfg(target_arch = "wasm32")]
fn insert_wasm_header(
    headers: &mut std::collections::BTreeMap<String, String>,
    name: String,
    value: String,
) {
    if headers.insert(name, value).is_some() {
        tracing::trace!("overwrote duplicate header in wasm32 search HTTP request");
    }
}

fn normalize_dedup_url(raw_url: &str) -> String {
    let trimmed = raw_url.trim();
    let without_fragment = trimmed
        .split_once('#')
        .map_or(trimmed, |(head, _frag)| head);
    without_fragment.trim_end_matches('/').to_ascii_lowercase()
}

fn merge_unique_results(limit: usize, buckets: &[&[SearchResult]]) -> Vec<SearchResult> {
    let mut merged = Vec::with_capacity(limit);
    let mut seen = HashSet::new();
    for bucket in buckets {
        for item in *bucket {
            if merged.len() >= limit {
                return merged;
            }
            let url_key = normalize_dedup_url(&item.url);
            let dedup_key = if url_key.is_empty() {
                item.title.trim().to_ascii_lowercase()
            } else {
                url_key
            };
            if dedup_key.is_empty() || !seen.insert(dedup_key) {
                continue;
            }
            merged.push(item.clone());
        }
    }
    merged
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_ddg_instant_answer_strict(
    json_body: &Value,
    limit: usize,
) -> Result<DdgInstantAnswerHits, ToolError> {
    if json_body.as_object().is_some_and(serde_json::Map::is_empty) {
        return Ok(DdgInstantAnswerHits::default());
    }
    match DuckDuckGoInstantAnswerEnvelope::deserialize(json_body) {
        Ok(ddg) if ddg.has_any_ddg_field() => Ok(extract_ddg_instant_answer_hits(ddg, limit)),
        Ok(_) => {
            tracing::warn!(
                "DuckDuckGo Instant Answer returned non-empty JSON matching no expected DDG fields"
            );
            Err(ToolError::ExecutionFailed {
                name: ToolName::new(TOOL_NAME_WEB_SEARCH),
                message: "DuckDuckGo Instant Answer returned unrecognized non-empty JSON payload"
                    .to_owned(),
            })
        }
        Err(err) => {
            tracing::warn!(
                error = %err,
                "failed to deserialize DuckDuckGo Instant Answer JSON response"
            );
            Err(ToolError::ExecutionFailed {
                name: ToolName::new(TOOL_NAME_WEB_SEARCH),
                message: format!("failed to parse DuckDuckGo Instant Answer envelope: {err}"),
            })
        }
    }
}

fn extract_ddg_instant_answer_hits(
    ddg: DuckDuckGoInstantAnswerEnvelope,
    limit: usize,
) -> DdgInstantAnswerHits {
    let mut primary = Vec::new();
    let abstract_text = ddg.abstract_text.as_deref().unwrap_or("").trim();
    let abstract_url = ddg.abstract_url.as_deref().unwrap_or("").trim();
    if !abstract_text.is_empty() && !abstract_url.is_empty() {
        let heading = ddg.heading.as_deref().unwrap_or("").trim();
        let title = if heading.is_empty() {
            abstract_url.to_owned()
        } else {
            heading.to_owned()
        };
        primary.push(SearchResult::new(
            title,
            abstract_url.to_owned(),
            abstract_text.to_owned(),
        ));
    }
    if let Some(results) = ddg.results {
        for item in results {
            if primary.len() >= limit {
                break;
            }
            let url = item.first_url.trim();
            let text = item.text.trim();
            if url.is_empty() || text.is_empty() {
                continue;
            }
            primary.push(SearchResult::new(
                split_ddg_title(text),
                url.to_owned(),
                text.to_owned(),
            ));
        }
    }
    let mut related = Vec::new();
    if let Some(topics) = ddg.related_topics {
        collect_ddg_topics(&topics, limit, &mut related);
    }
    DdgInstantAnswerHits { primary, related }
}

fn collect_ddg_topics(entries: &[DdgTopicEntry], limit: usize, out: &mut Vec<SearchResult>) {
    for entry in entries {
        if out.len() >= limit {
            return;
        }
        match entry {
            DdgTopicEntry::Group(group) => collect_ddg_topics(&group.topics, limit, out),
            DdgTopicEntry::Leaf(leaf) => {
                let url = leaf.first_url.trim();
                let text = leaf.text.trim();
                if url.is_empty() || text.is_empty() {
                    continue;
                }
                out.push(SearchResult::new(
                    split_ddg_title(text),
                    url.to_owned(),
                    text.to_owned(),
                ));
            }
        }
    }
}

fn split_ddg_title(text: &str) -> String {
    if let Some((head, _tail)) = text.split_once(DDG_TITLE_SPLIT_DELIMITER) {
        let trimmed = head.trim();
        if !trimmed.is_empty() && trimmed.len() <= MAX_DDG_SPLIT_TITLE_LEN {
            return trimmed.to_owned();
        }
    }
    let mut out = String::new();
    for (idx, ch) in text.chars().enumerate() {
        if idx >= FALLBACK_DDG_TITLE_CHARS {
            out.push('…');
            break;
        }
        out.push(ch);
    }
    out
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, Deserialize)]
struct HttpFetchOutcome {
    status_code: u16,
    #[serde(default)]
    status_text: String,
    #[serde(default)]
    content: String,
}

#[derive(Debug, Clone, Deserialize)]
struct MediaWikiSearchHitWire {
    #[serde(default)]
    title: String,
    #[serde(default)]
    snippet: String,
}

#[derive(Debug, Clone, Deserialize)]
struct MediaWikiSearchQueryWire {
    search: Vec<MediaWikiSearchHitWire>,
}

#[derive(Debug, Clone, Deserialize)]
struct MediaWikiSearchEnvelope {
    query: MediaWikiSearchQueryWire,
}

#[derive(Debug, Clone, Deserialize)]
struct BraveWebBlockWire {
    results: Vec<RawSearchItem>,
}

#[derive(Debug, Clone, Deserialize)]
struct BraveSearchEnvelope {
    web: BraveWebBlockWire,
}

#[derive(Debug, Clone, Deserialize)]
struct SerperOrganicEnvelope {
    organic: Vec<RawSearchItem>,
}

#[derive(Debug, Clone, Deserialize)]
struct DdgLinkItemWire {
    #[serde(rename = "FirstURL", default)]
    first_url: String,
    #[serde(rename = "Text", default)]
    text: String,
}

#[derive(Debug, Clone, Deserialize)]
struct DdgTopicGroupWire {
    #[serde(rename = "Topics")]
    topics: Vec<DdgTopicEntry>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum DdgTopicEntry {
    Group(DdgTopicGroupWire),
    Leaf(DdgLinkItemWire),
}

#[derive(Debug, Clone, Deserialize)]
struct DuckDuckGoInstantAnswerEnvelope {
    #[serde(rename = "Heading", default)]
    heading: Option<String>,
    #[serde(rename = "AbstractText", default)]
    abstract_text: Option<String>,
    #[serde(rename = "AbstractURL", default)]
    abstract_url: Option<String>,
    #[serde(rename = "Results", default)]
    results: Option<Vec<DdgLinkItemWire>>,
    #[serde(rename = "RelatedTopics", default)]
    related_topics: Option<Vec<DdgTopicEntry>>,
}

impl DuckDuckGoInstantAnswerEnvelope {
    const fn has_any_ddg_field(&self) -> bool {
        self.heading.is_some()
            || self.abstract_text.is_some()
            || self.abstract_url.is_some()
            || self.results.is_some()
            || self.related_topics.is_some()
    }
}

#[derive(Debug, Clone, Deserialize)]
struct RawSearchItem {
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    url: Option<String>,
    #[serde(default)]
    link: Option<String>,
    #[serde(default)]
    snippet: Option<String>,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    content: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawSearchEnvelope {
    results: Vec<RawSearchItem>,
}

impl WebSearchProvider for HttpSearchProvider {
    fn search<'a>(&'a self, query: &'a str, limit: usize) -> SearchFuture<'a> {
        Box::pin(self.execute_search(query, limit))
    }
}

fn url_encode(input: &str) -> String {
    let mut encoded = String::with_capacity(input.len());
    for byte in input.bytes() {
        match byte {
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                encoded.push(byte as char);
            }
            b' ' => encoded.push('+'),
            _ => {
                use std::fmt::Write as _;
                if let Err(e) = write!(encoded, "%{byte:02X}") {
                    tracing::error!("failed to hex encode url byte: {e}");
                }
            }
        }
    }
    encoded
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn brave_host_check_and_public_host_auth_omission() {
        let key = ApiKey::new("secret-token-value");
        for url in [
            "https://en.wikipedia.org/w/api.php?action=query&q=rust",
            "https://api.duckduckgo.com/?q=rust",
            "https://html.duckduckgo.com/html/?q=rust",
            "https://www.bing.com/search?q=rust",
        ] {
            assert!(auth_header_for_url(url, Some(&key)).is_none());
            let args =
                HttpSearchProvider::build_request_args(url, SearchRequestMode::JsonApi, Some(&key))
                    .expect("build public args");
            let hdrs = args.get("headers").and_then(Value::as_object);
            assert!(
                hdrs.is_none_or(|h| !h.contains_key(HEADER_AUTHORIZATION)
                    && !h.contains_key(HEADER_BRAVE_TOKEN))
            );
        }

        let brave = auth_header_for_url(
            "https://api.search.brave.com/res/v1/web/search?q=rust",
            Some(&key),
        )
        .expect("brave auth header");
        assert_eq!(brave.name, HEADER_BRAVE_TOKEN);

        for non_brave in [
            "https://evil.example/?q=api.search.brave.com",
            "https://api.search.brave.com.evil.example/search",
        ] {
            assert!(!is_brave_api_host(non_brave));
            let hdr = auth_header_for_url(non_brave, Some(&key)).expect("custom bearer header");
            assert_eq!(hdr.name, HEADER_AUTHORIZATION);
        }
    }
}
