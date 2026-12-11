#![forbid(unsafe_code)]
//! Native SSRF-hardened `HttpFetchTool` execution and redirect validation.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    net::SocketAddr,
    time::Duration,
};

use serde::{Deserialize, Serialize};

use super::{
    HostAllowlist, ParsedUrl, SCHEME_HTTP, SCHEME_HTTPS,
    client::{
        self, DEFAULT_FALLBACK_CONTENT_TYPE, HEADER_CONTENT_TYPE, HEADER_LOCATION,
        is_allowed_content_type, is_redirect_status,
    },
    is_sensitive_or_auth_header, resolve_redirect_url,
    ssrf::{is_ssrf_blocked_hostname, is_ssrf_blocked_ip_with_options, parse_ip_or_numeric_host},
};
use crate::{
    permission::Permission,
    tool::{Tool, ToolError, ToolFuture, ToolSpec},
};

/// Default maximum response body size in bytes (1 MiB).
pub const DEFAULT_MAX_FETCH_BYTES: usize = 1024 * 1024;

/// Upper limit cap on configurable response body size (4 MiB).
pub const MAX_FETCH_BYTES_LIMIT: usize = 4 * 1024 * 1024;

/// Default maximum number of HTTP redirects allowed (5).
pub const DEFAULT_MAX_REDIRECTS: usize = 5;

/// Default execution timeout for HTTP fetch operations (10 seconds).
pub const DEFAULT_HTTP_TIMEOUT: Duration = Duration::from_secs(10);

/// Argument name for target URL.
pub const ARG_URL: &str = "url";

/// Argument name for optional HTTP request headers.
pub const ARG_HEADERS: &str = "headers";

/// Argument name for optional maximum bytes limit.
pub const ARG_MAX_BYTES: &str = "max_bytes";

/// Outcome of an individual HTTP fetch hop (either a redirect URL or complete response payload).
#[derive(Debug)]
enum FetchHopOutcome {
    Redirect(String),
    Complete(serde_json::Value),
}

/// Strongly typed arguments for the HTTP fetch tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct HttpFetchArgs {
    /// URL to fetch.
    pub url: String,
    /// Optional HTTP request headers object.
    #[serde(default)]
    pub headers: Option<BTreeMap<String, crate::tools::MemoryValue>>,
    /// Optional maximum response body bytes to read.
    #[serde(default)]
    pub max_bytes: Option<usize>,
}

/// Strongly typed response payload for the HTTP fetch tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct HttpFetchResult<'a> {
    /// Final URL after redirects.
    pub url: &'a str,
    /// HTTP status code.
    pub status_code: u16,
    /// HTTP status text phrase.
    pub status_text: &'a str,
    /// Response headers map.
    pub headers: &'a HashMap<String, String>,
    /// Content-Type header string.
    pub content_type: &'a str,
    /// Body content string.
    pub content: String,
    /// Number of bytes read.
    pub bytes_read: usize,
    /// Whether body content was truncated.
    pub truncated: bool,
    /// Number of redirects followed.
    pub redirect_count: usize,
}

#[derive(Default)]
struct FetchRedirectState {
    initial_origin: Option<(String, String, u16)>,
    saw_https: bool,
    redirect_count: usize,
}

/// HTTP Fetch agent tool providing SSRF-hardened egress.
#[derive(Debug, Clone)]
pub struct HttpFetchTool {
    spec: ToolSpec,
    allowlist: HostAllowlist,
    max_redirects: usize,
    default_max_bytes: usize,
    timeout: Duration,
    allow_loopback: bool,
    surrogate_vault: Option<llm_tool::SurrogateVault>,
    surrogate_host_bindings: Option<crate::tool_outcome::SurrogateHostBindings>,
}

impl HttpFetchTool {
    /// Creates a new `HttpFetchTool` with default production configuration.
    #[must_use]
    pub fn new() -> Self {
        Self::with_config(
            HostAllowlist::all_public(),
            DEFAULT_MAX_REDIRECTS,
            DEFAULT_MAX_FETCH_BYTES,
            DEFAULT_HTTP_TIMEOUT,
        )
    }

    /// Creates a new `HttpFetchTool` with a custom host allowlist.
    #[must_use]
    pub fn with_allowlist(allowlist: HostAllowlist) -> Self {
        Self::with_config(
            allowlist,
            DEFAULT_MAX_REDIRECTS,
            DEFAULT_MAX_FETCH_BYTES,
            DEFAULT_HTTP_TIMEOUT,
        )
    }

    /// Creates a new `HttpFetchTool` with full parameters.
    #[must_use]
    pub fn with_config(
        allowlist: HostAllowlist,
        max_redirects: usize,
        default_max_bytes: usize,
        timeout: Duration,
    ) -> Self {
        let spec =
            ToolSpec::for_rust_tool::<Self>(crate::prompts::render_tool_http_fetch_description());

        Self {
            spec,
            allowlist,
            max_redirects,
            default_max_bytes,
            timeout,
            allow_loopback: false,
            surrogate_vault: None,
            surrogate_host_bindings: None,
        }
    }

    /// Attaches an explicit [`llm_tool::SurrogateVault`] for `<surrogate:kind:id>` resolution and redaction.
    #[must_use]
    pub fn with_surrogate_vault(mut self, vault: llm_tool::SurrogateVault) -> Self {
        self.surrogate_vault = Some(vault);
        self
    }

    /// Attaches explicit [`crate::tool_outcome::SurrogateHostBindings`] restricting `<surrogate:kind:id>` resolution (`SEC-14`).
    #[must_use]
    pub fn with_surrogate_host_bindings(
        mut self,
        bindings: crate::tool_outcome::SurrogateHostBindings,
    ) -> Self {
        self.surrogate_host_bindings = Some(bindings);
        self
    }

    /// Returns a reference to the explicit [`llm_tool::SurrogateVault`], if attached.
    #[must_use]
    pub const fn surrogate_vault(&self) -> Option<&llm_tool::SurrogateVault> {
        self.surrogate_vault.as_ref()
    }

    /// Configures the execution timeout for DNS lookup, connect, and socket I/O.
    #[must_use]
    pub const fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Configures whether loopback addresses are permitted (testing only).
    #[must_use]
    pub const fn with_allow_loopback(mut self, allow: bool) -> Self {
        self.allow_loopback = allow;
        self
    }

    /// Configures `HttpFetchTool` directly from [`flm_config::NetworkConfig`], enforcing `blocked_domains` (`L85.B.6`).
    #[must_use]
    pub fn with_network_config(mut self, net: &flm_config::NetworkConfig) -> Self {
        self.allowlist = HostAllowlist::from_network_config(net);
        self.allow_loopback = super::network_config_explicitly_allows_loopback(net);
        self
    }

    /// Returns the active [`HostAllowlist`].
    #[must_use]
    pub const fn allowlist(&self) -> &HostAllowlist {
        &self.allowlist
    }

    /// Returns whether loopback connections are permitted.
    #[must_use]
    pub const fn allow_loopback(&self) -> bool {
        self.allow_loopback
    }

    pub(crate) async fn execute_async(
        &self,
        args: &serde_json::Value,
    ) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;

        let mut parsed_args =
            HttpFetchArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("missing or invalid arguments for http_fetch: {err}"),
            })?;

        let initial_parsed = ParsedUrl::parse_for_tool(&parsed_args.url, self.name())?;
        let explicit_bindings = self.surrogate_host_bindings.as_ref();
        crate::tool_outcome::verify_surrogates_allowed_for_host(
            self.name(),
            &parsed_args.url,
            &initial_parsed.host,
            &self.allowlist,
            self.allow_loopback,
            explicit_bindings,
        )?;

        let explicit_vault = self.surrogate_vault.as_ref();
        let resolved_url = crate::tool_outcome::resolve_ambient_surrogates_in_str(
            self.name(),
            &parsed_args.url,
            explicit_vault,
        )?;
        let mut surrogate_header_names = BTreeSet::new();
        if let Some(ref mut headers_map) = parsed_args.headers {
            let mut resolved_headers = BTreeMap::new();
            for (k, v) in &*headers_map {
                crate::tool_outcome::verify_surrogates_allowed_for_host(
                    self.name(),
                    k,
                    &initial_parsed.host,
                    &self.allowlist,
                    self.allow_loopback,
                    explicit_bindings,
                )?;
                let mut json_v = serde_json::Value::from(v.clone());
                crate::tool_outcome::verify_json_surrogates_allowed_for_host(
                    self.name(),
                    &json_v,
                    &initial_parsed.host,
                    &self.allowlist,
                    self.allow_loopback,
                    explicit_bindings,
                )?;
                let had_surrogate = k.contains(llm_tool::SURROGATE_TOKEN_PREFIX)
                    || json_v
                        .to_string()
                        .contains(llm_tool::SURROGATE_TOKEN_PREFIX);
                let rk = crate::tool_outcome::resolve_ambient_surrogates_in_str(
                    self.name(),
                    k,
                    explicit_vault,
                )?;
                let resolved_count = crate::tool_outcome::resolve_ambient_surrogates_in_json(
                    self.name(),
                    &mut json_v,
                    explicit_vault,
                )?;
                if had_surrogate || resolved_count > 0 {
                    surrogate_header_names.insert(rk.trim().to_ascii_lowercase());
                }
                let resolved_mv = crate::tools::MemoryValue::from(json_v);
                resolved_headers.insert(rk, resolved_mv);
            }
            *headers_map = resolved_headers;
        }
        let active_vault = self
            .surrogate_vault
            .clone()
            .or_else(crate::tool_outcome::current_surrogate_vault);

        let url_str = &resolved_url;
        let custom_headers = parsed_args.headers.as_ref();
        let max_bytes = parsed_args.max_bytes.map_or(self.default_max_bytes, |mb| {
            mb.clamp(1, MAX_FETCH_BYTES_LIMIT)
        });

        let timeout_ms = match u64::try_from(self.timeout.as_millis()) {
            Ok(ms) => ms,
            Err(err) => {
                tracing::warn!(error = %err, "HttpFetchTool timeout millis exceeded u64, clamping");
                u64::MAX
            }
        };

        let fetch_future =
            self.execute_fetch_loop(url_str, custom_headers, &surrogate_header_names, max_bytes);
        let mut result_val = tokio::time::timeout(self.timeout, fetch_future)
            .await
            .map_err(|elapsed| {
                tracing::warn!(error = %elapsed, url = %url_str, "HttpFetchTool timed out");
                ToolError::Timeout {
                    name: self.name().clone(),
                    timeout_ms,
                }
            })??;
        crate::tool_outcome::redact_json_with_surrogate_vault(
            active_vault.as_ref(),
            &mut result_val,
        );
        Ok(result_val)
    }

    fn handle_redirect(
        &self,
        parsed_url: &ParsedUrl,
        status_code: u16,
        headers_map: &HashMap<String, String>,
        redirect_count: &mut usize,
        current_url: &str,
    ) -> Result<String, ToolError> {
        *redirect_count = redirect_count.saturating_add(1);
        if *redirect_count > self.max_redirects {
            return Err(ToolError::TooLarge {
                name: self.name().clone(),
                detail: format!(
                    "exceeded maximum redirects limit of {} hops (last URL: '{current_url}')",
                    self.max_redirects
                ),
            });
        }

        let loc_header =
            headers_map
                .get(HEADER_LOCATION)
                .ok_or_else(|| ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: format!("redirect status {status_code} missing Location header"),
                })?;

        resolve_redirect_url(parsed_url, loc_header)
    }

    fn validate_content_type(
        &self,
        headers_map: &HashMap<String, String>,
    ) -> Result<String, ToolError> {
        let raw_content_type = headers_map
            .get(HEADER_CONTENT_TYPE)
            .cloned()
            .unwrap_or_else(|| DEFAULT_FALLBACK_CONTENT_TYPE.to_owned());

        if !is_allowed_content_type(&raw_content_type) {
            return Err(ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!(
                    "unsupported Content-Type '{raw_content_type}': only text, JSON, XML, and Javascript types are permitted"
                ),
            });
        }
        Ok(raw_content_type)
    }

    fn build_success_payload(
        current_url: &str,
        status_code: u16,
        status_text: &str,
        headers_map: &HashMap<String, String>,
        raw_content_type: &str,
        body_info: (String, usize, bool),
        redirect_count: usize,
    ) -> serde_json::Value {
        let (content, bytes_read, truncated) = body_info;
        let res = HttpFetchResult {
            url: current_url,
            status_code,
            status_text,
            headers: headers_map,
            content_type: raw_content_type,
            content,
            bytes_read,
            truncated,
            redirect_count,
        };
        serde_json::to_value(res).unwrap_or_else(|err| {
            tracing::error!("failed serializing http fetch result: {err}");
            serde_json::Value::Object(serde_json::Map::new())
        })
    }

    fn remaining_deadline_budget(
        &self,
        deadline: std::time::Instant,
    ) -> Result<Duration, ToolError> {
        let remaining = deadline.saturating_duration_since(std::time::Instant::now());
        if remaining.is_zero() {
            let timeout_ms = u64::try_from(self.timeout.as_millis()).unwrap_or_else(|err| {
                tracing::warn!(error = %err, "HttpFetchTool timeout millis exceeded u64");
                u64::MAX
            });
            return Err(ToolError::Timeout {
                name: self.name().clone(),
                timeout_ms,
            });
        }
        Ok(remaining)
    }

    async fn execute_fetch_hop(
        &self,
        current_url: &str,
        custom_headers: Option<&BTreeMap<String, crate::tools::MemoryValue>>,
        surrogate_header_names: &BTreeSet<String>,
        loop_state: &mut FetchRedirectState,
        max_bytes: usize,
        deadline: std::time::Instant,
    ) -> Result<FetchHopOutcome, ToolError> {
        let parsed_url = ParsedUrl::parse_for_tool(current_url, self.name())?;
        if loop_state.saw_https && parsed_url.scheme == SCHEME_HTTP {
            return Err(ToolError::PermissionDenied {
                name: self.name().clone(),
                permission: Permission::Network,
                reason: "HTTPS-to-HTTP protocol downgrade redirect is forbidden".to_owned(),
            });
        }
        loop_state.saw_https |= parsed_url.scheme == SCHEME_HTTPS;
        let current_origin = (
            parsed_url.scheme.clone(),
            parsed_url.host.to_ascii_lowercase(),
            parsed_url.port,
        );
        let is_cross_origin = if let Some(orig) = loop_state.initial_origin.as_ref() {
            orig != &current_origin
        } else {
            loop_state.initial_origin = Some(current_origin);
            false
        };

        // Servers the sandbox itself started (`http.server`, `webview_inspect` `serve`) are
        // reachable on loopback for the first hop only, so redirects cannot reach other local
        // services; any other loopback target still needs the explicit `allow_loopback` opt-in.
        let is_own_sandbox_server = loop_state.redirect_count == 0
            && crate::tools::python_requests::is_exempt_embedded_loopback_url(current_url, None);
        let hop_allow_loopback = (self.allow_loopback || is_own_sandbox_server)
            && (loop_state.redirect_count == 0 || !is_cross_origin);
        let target_addrs = self
            .validate_and_resolve(
                &parsed_url,
                hop_allow_loopback,
                self.remaining_deadline_budget(deadline)?,
            )
            .await?;

        let mut stream = client::connect_stream_any(
            &target_addrs,
            &parsed_url,
            self.name(),
            self.remaining_deadline_budget(deadline)?,
        )
        .await?;

        let filtered_headers: Option<BTreeMap<String, crate::tools::MemoryValue>> =
            if is_cross_origin {
                custom_headers.map(|hdrs| {
                    hdrs.iter()
                        .filter(|(k, _)| {
                            !is_sensitive_or_auth_header(k)
                                && !surrogate_header_names.contains(&k.trim().to_ascii_lowercase())
                        })
                        .map(|(k, v)| (k.clone(), v.clone()))
                        .collect()
                })
            } else {
                None
            };
        let effective_headers = if is_cross_origin {
            filtered_headers.as_ref()
        } else {
            custom_headers
        };

        client::send_request_with_timeout(
            &mut stream,
            &parsed_url,
            effective_headers,
            self.remaining_deadline_budget(deadline)?,
        )
        .await?;

        let (status_code, status_text, headers_map, remainder) = client::read_headers_with_timeout(
            &mut stream,
            self.remaining_deadline_budget(deadline)?,
        )
        .await?;

        if is_redirect_status(status_code) {
            let next_url = self.handle_redirect(
                &parsed_url,
                status_code,
                &headers_map,
                &mut loop_state.redirect_count,
                current_url,
            )?;
            return Ok(FetchHopOutcome::Redirect(next_url));
        }

        let raw_content_type = self.validate_content_type(&headers_map)?;
        let body_info = client::read_body_with_timeout(
            &mut stream,
            remainder,
            &headers_map,
            max_bytes,
            self.remaining_deadline_budget(deadline)?,
        )
        .await?;
        let payload = Self::build_success_payload(
            current_url,
            status_code,
            &status_text,
            &headers_map,
            &raw_content_type,
            body_info,
            loop_state.redirect_count,
        );

        Ok(FetchHopOutcome::Complete(payload))
    }

    async fn execute_fetch_loop(
        &self,
        start_url: &str,
        custom_headers: Option<&BTreeMap<String, crate::tools::MemoryValue>>,
        surrogate_header_names: &BTreeSet<String>,
        max_bytes: usize,
    ) -> Result<serde_json::Value, ToolError> {
        let mut current_url = start_url.to_owned();
        let mut loop_state = FetchRedirectState::default();
        let deadline = std::time::Instant::now() + self.timeout;

        loop {
            match self
                .execute_fetch_hop(
                    &current_url,
                    custom_headers,
                    surrogate_header_names,
                    &mut loop_state,
                    max_bytes,
                    deadline,
                )
                .await?
            {
                FetchHopOutcome::Redirect(next_url) => {
                    current_url = next_url;
                }
                FetchHopOutcome::Complete(result) => {
                    return Ok(result);
                }
            }
        }
    }

    fn validate_host_pre_resolution(
        &self,
        parsed: &ParsedUrl,
        hop_allow_loopback: bool,
    ) -> Result<bool, ToolError> {
        let lower_host = parsed.host.trim_end_matches('.').to_ascii_lowercase();
        let is_loopback_host = lower_host == "localhost"
            || lower_host.ends_with(".localhost")
            || parse_ip_or_numeric_host(&parsed.host).is_some_and(|ip| ip.is_loopback());
        if (!hop_allow_loopback || !is_loopback_host) && is_ssrf_blocked_hostname(&parsed.host) {
            return Err(ToolError::PermissionDenied {
                name: self.name().clone(),
                permission: Permission::Network,
                reason: format!(
                    "SSRF protection blocked access to restricted host '{}'",
                    parsed.host
                ),
            });
        }

        if let Some(ip) = parse_ip_or_numeric_host(&parsed.host)
            && is_ssrf_blocked_ip_with_options(&ip, hop_allow_loopback)
        {
            return Err(ToolError::PermissionDenied {
                name: self.name().clone(),
                permission: Permission::Network,
                reason: format!("SSRF protection blocked access to restricted IP address '{ip}'"),
            });
        }

        if !self.allowlist.is_allowed(&parsed.host) {
            return Err(ToolError::PermissionDenied {
                name: self.name().clone(),
                permission: Permission::Network,
                reason: format!("host '{}' is not in the allowed host list", parsed.host),
            });
        }

        Ok(hop_allow_loopback && is_loopback_host)
    }

    fn validate_resolved_addrs(
        &self,
        host: &str,
        addrs: &[SocketAddr],
        allow_resolved_loopback: bool,
    ) -> Result<Vec<SocketAddr>, ToolError> {
        if addrs.is_empty() {
            return Err(ToolError::NotFound {
                name: self.name().clone(),
                detail: format!("no IP addresses resolved for host '{host}'"),
            });
        }

        for socket_addr in addrs {
            if is_ssrf_blocked_ip_with_options(&socket_addr.ip(), allow_resolved_loopback) {
                return Err(ToolError::PermissionDenied {
                    name: self.name().clone(),
                    permission: Permission::Network,
                    reason: format!(
                        "SSRF protection blocked access: host '{host}' resolved to restricted IP '{}'",
                        socket_addr.ip()
                    ),
                });
            }
        }

        Ok(addrs.to_vec())
    }

    async fn validate_and_resolve(
        &self,
        parsed: &ParsedUrl,
        hop_allow_loopback: bool,
        lookup_timeout: Duration,
    ) -> Result<Vec<SocketAddr>, ToolError> {
        let allow_resolved_loopback =
            self.validate_host_pre_resolution(parsed, hop_allow_loopback)?;

        let timeout_ms = u64::try_from(lookup_timeout.as_millis()).unwrap_or_else(|err| {
            tracing::trace!(error = %err, "lookup_timeout millis exceeded u64");
            u64::MAX
        });
        let addr_iter = tokio::time::timeout(
            lookup_timeout,
            tokio::net::lookup_host((parsed.host.as_str(), parsed.port)),
        )
        .await
        .map_err(|_elapsed| ToolError::Timeout {
            name: self.name().clone(),
            timeout_ms,
        })?
        .map_err(|err| ToolError::Unavailable {
            name: self.name().clone(),
            detail: format!(
                "failed to resolve hostname '{}:{}': {err}",
                parsed.host, parsed.port
            ),
        })?;

        let addrs: Vec<SocketAddr> = addr_iter.collect();
        self.validate_resolved_addrs(&parsed.host, &addrs, allow_resolved_loopback)
    }
}

impl Default for HttpFetchTool {
    fn default() -> Self {
        Self::new()
    }
}

impl Tool for HttpFetchTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Network
    }

    fn timeout(&self) -> Duration {
        self.timeout
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(self.execute_async(args))
    }
}

crate::impl_rust_tool_for!(
    HttpFetchTool,
    crate::names::TOOL_NAME_HTTP_FETCH,
    HttpFetchArgs,
    crate::prompts::render_tool_http_fetch_description()
);
