#![forbid(unsafe_code)]
//! First-class `RESTful` HTTP client tool (`#[llm_tool] http_request`, `TODO L54.2`).
//!
//! Provides SSRF protection, structured JSON/form/text bodies, and `ResponseFormat` modes.

use std::{collections::BTreeMap, fmt, sync::Arc};

use serde::{Deserialize, Serialize};

use super::ssrf::{
    is_ssrf_blocked_hostname, is_ssrf_blocked_ip_with_options, parse_ip_or_numeric_host,
};
use crate::{
    permission::Permission,
    prompts::render_tool_http_request_description,
    tool::{Tool, ToolError, ToolFuture, ToolSpec},
};

/// HTTP/1.1 transport and response decoding for [`HttpRequestTool`].
pub mod transport;
pub use transport::{
    DefaultHttpTransport, HttpRequestTransport, HttpTransport, decode_and_format_http_response,
};

/// Percent-encode a URL query parameter key or value.
#[must_use]
pub fn url_encode_component(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for &b in s.as_bytes() {
        if b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.' || b == b'~' {
            out.push(b as char);
        } else {
            out.push('%');
            if let Some(hi) = char::from_digit(u32::from(b >> 4), 16) {
                out.push(hi.to_ascii_uppercase());
            }
            if let Some(lo) = char::from_digit(u32::from(b & 0x0F), 16) {
                out.push(lo.to_ascii_uppercase());
            }
        }
    }
    out
}

/// Canonical tool name for the `RESTful` HTTP client tool.
pub const TOOL_NAME_HTTP_REQUEST: &str = "http_request";

/// Supported `RESTful` HTTP methods for [`HttpRequestTool`] (`L54.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "UPPERCASE")]
pub enum HttpMethod {
    /// HTTP GET request.
    #[serde(alias = "get")]
    Get,
    /// HTTP POST request.
    #[serde(alias = "post")]
    Post,
    /// HTTP PUT request.
    #[serde(alias = "put")]
    Put,
    /// HTTP PATCH request.
    #[serde(alias = "patch")]
    Patch,
    /// HTTP DELETE request.
    #[serde(alias = "delete")]
    Delete,
    /// HTTP HEAD request.
    #[serde(alias = "head")]
    Head,
    /// HTTP OPTIONS request.
    #[serde(alias = "options")]
    Options,
}

impl HttpMethod {
    /// Returns the uppercase HTTP method string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Get => "GET",
            Self::Post => "POST",
            Self::Put => "PUT",
            Self::Patch => "PATCH",
            Self::Delete => "DELETE",
            Self::Head => "HEAD",
            Self::Options => "OPTIONS",
        }
    }
}

/// Response decoding and transformation format for [`HttpRequestTool`] (`L54.2`).
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum ResponseFormat {
    /// Automatic format detection (`JsonOrText`).
    #[default]
    #[serde(alias = "json_or_text", alias = "JsonOrText", alias = "Auto")]
    Auto,
    /// Parse response body as structured JSON.
    #[serde(alias = "Json")]
    Json,
    /// Extract clean Readability Markdown from HTML pages.
    #[serde(alias = "MarkdownReader")]
    MarkdownReader,
    /// Return raw UTF-8 text without transformation.
    #[serde(alias = "RawText")]
    RawText,
    /// Return UTF-8 text without transformation (`Text`).
    #[serde(alias = "Text")]
    Text,
    /// Stream/save response payload to a workspace file path.
    #[serde(alias = "SaveToFile")]
    SaveToFile,
}

/// Structured HTTP request body variants (`L54.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum HttpRequestBody {
    /// JSON payload (`Content-Type: application/json`).
    Json(serde_json::Value),
    /// Form URL-encoded key-value map (`Content-Type: application/x-www-form-urlencoded`).
    FormUrlEncoded(BTreeMap<String, String>),
    /// Plain text payload (`Content-Type: text/plain; charset=utf-8`).
    Text(String),
}

impl HttpRequestBody {
    /// Encodes this body into `(content_type, body_string)`.
    #[must_use]
    pub fn encode(&self) -> (&'static str, String) {
        match self {
            Self::Json(val) => (
                "application/json",
                match serde_json::to_string(val) {
                    Ok(json_str) => json_str,
                    Err(err) => {
                        tracing::warn!(
                            ?err,
                            "failed to serialize HttpRequestBody::Json; falling back to empty object"
                        );
                        "{}".to_owned()
                    }
                },
            ),
            Self::FormUrlEncoded(map) => {
                let encoded = map
                    .iter()
                    .map(|(k, v)| {
                        format!("{}={}", url_encode_component(k), url_encode_component(v))
                    })
                    .collect::<Vec<_>>()
                    .join("&");
                ("application/x-www-form-urlencoded", encoded)
            }
            Self::Text(s) => ("text/plain; charset=utf-8", s.clone()),
        }
    }
}

/// Arguments for [`HttpRequestTool`] (`L54.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct HttpRequestArgs {
    /// HTTP method (`GET`, `POST`, `PUT`, `PATCH`, `DELETE`, `HEAD`, `OPTIONS`).
    pub method: HttpMethod,
    /// Target HTTP/HTTPS URL (subject to SSRF verification).
    pub url: String,
    /// Optional HTTP request headers.
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
    /// Optional URL query parameters (automatically URL-encoded and appended).
    #[serde(default)]
    pub query_params: BTreeMap<String, String>,
    /// Optional structured request body (`Json`, `FormUrlEncoded`, `Text`).
    #[serde(default)]
    pub body: Option<HttpRequestBody>,
    /// Desired response format (`auto`, `json`, `markdown_reader`, `raw_text`, `text`, `save_to_file`).
    #[serde(default, alias = "response_mode")]
    pub response_format: ResponseFormat,
    /// Optional destination file path when `response_format == SaveToFile`.
    #[serde(default)]
    pub save_path: Option<String>,
}

/// Structured response returned by [`HttpRequestTool`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct HttpRequestResult {
    /// Executed HTTP method (`GET`, `POST`, etc.).
    pub method: String,
    /// Final resolved URL including query parameters.
    pub url: String,
    /// HTTP status code (`200`, `201`, etc.).
    pub status_code: u16,
    /// Response headers.
    pub headers: BTreeMap<String, String>,
    /// Response format applied.
    pub response_format: ResponseFormat,
    /// Parsed JSON body when `response_format` is `Json` or `Auto` with JSON content.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub json_body: Option<crate::tools::MemoryValue>,
    /// Text or Markdown body.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_body: Option<String>,
    /// Saved file path when `response_format == SaveToFile`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub saved_to_file: Option<String>,
}

/// First-class `RESTful` HTTP client tool (`#[llm_tool] http_request`).
#[derive(Clone)]
pub struct HttpRequestTool {
    spec: ToolSpec,
    allow_loopback: bool,
    allow_loopback_explicit: Option<bool>,
    forbid_cross_authority_redirects: bool,
    allowlist: super::HostAllowlist,
    has_custom_transport: bool,
    transport: Option<HttpRequestTransport>,
    surrogate_vault: Option<llm_tool::SurrogateVault>,
    surrogate_host_bindings: Option<crate::tool_outcome::SurrogateHostBindings>,
    workspace_root: Option<std::path::PathBuf>,
    execution_mode: flm_config::SessionExecutionMode,
    filesystem_denylist: Option<flm_config::FilesystemDenylistConfig>,
}

impl fmt::Debug for HttpRequestTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HttpRequestTool")
            .field("spec", &self.spec)
            .field("allow_loopback", &self.allow_loopback)
            .field("allowlist", &self.allowlist)
            .field("execution_mode", &self.execution_mode)
            .finish_non_exhaustive()
    }
}

impl Default for HttpRequestTool {
    fn default() -> Self {
        Self::new()
    }
}

impl HttpRequestTool {
    /// Creates a new [`HttpRequestTool`] with SSRF protection enabled, [`DefaultHttpTransport`]
    /// attached, and the canonical `prompts/tools/http_request.tmpl.md` description.
    #[must_use]
    pub fn new() -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(render_tool_http_request_description());
        Self {
            spec,
            allow_loopback: false,
            allow_loopback_explicit: None,
            forbid_cross_authority_redirects: false,
            allowlist: super::HostAllowlist::default(),
            has_custom_transport: false,
            transport: Some(Arc::new(DefaultHttpTransport::send)),
            surrogate_vault: None,
            surrogate_host_bindings: None,
            workspace_root: None,
            execution_mode: flm_config::SessionExecutionMode::Standard,
            filesystem_denylist: None,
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

    /// Configures the confined workspace root directory for `ResponseFormat::SaveToFile` (`SEC-14`).
    #[must_use]
    pub fn with_workspace_root(mut self, root: impl Into<std::path::PathBuf>) -> Self {
        self.workspace_root = Some(root.into());
        self
    }

    /// Configures the active [`flm_config::SessionExecutionMode`] (`Anonymous`/`PlanReadOnly` block `SaveToFile`).
    #[must_use]
    pub const fn with_execution_mode(mut self, mode: flm_config::SessionExecutionMode) -> Self {
        self.execution_mode = mode;
        self
    }

    /// Configures the active [`flm_config::FilesystemDenylistConfig`] enforced on `ResponseFormat::SaveToFile`.
    #[must_use]
    pub fn with_filesystem_denylist(
        mut self,
        denylist: flm_config::FilesystemDenylistConfig,
    ) -> Self {
        self.filesystem_denylist = Some(denylist);
        self
    }

    /// Returns a reference to the explicit [`llm_tool::SurrogateVault`], if attached.
    #[must_use]
    pub const fn surrogate_vault(&self) -> Option<&llm_tool::SurrogateVault> {
        self.surrogate_vault.as_ref()
    }

    fn verify_and_resolve_request_surrogates(
        &self,
        args: &mut HttpRequestArgs,
    ) -> Result<std::collections::BTreeSet<String>, ToolError> {
        let tool_name = self.name();
        let initial_parsed = super::ParsedUrl::parse_for_tool(&args.url, tool_name)?;
        let target_host = &initial_parsed.host;
        let explicit_bindings = self.surrogate_host_bindings.as_ref();

        crate::tool_outcome::verify_surrogates_allowed_for_host(
            tool_name,
            &args.url,
            target_host,
            &self.allowlist,
            self.allow_loopback,
            explicit_bindings,
        )?;
        for (k, v) in &args.headers {
            crate::tool_outcome::verify_surrogates_allowed_for_host(
                tool_name,
                k,
                target_host,
                &self.allowlist,
                self.allow_loopback,
                explicit_bindings,
            )?;
            crate::tool_outcome::verify_surrogates_allowed_for_host(
                tool_name,
                v,
                target_host,
                &self.allowlist,
                self.allow_loopback,
                explicit_bindings,
            )?;
        }
        for (k, v) in &args.query_params {
            crate::tool_outcome::verify_surrogates_allowed_for_host(
                tool_name,
                k,
                target_host,
                &self.allowlist,
                self.allow_loopback,
                explicit_bindings,
            )?;
            crate::tool_outcome::verify_surrogates_allowed_for_host(
                tool_name,
                v,
                target_host,
                &self.allowlist,
                self.allow_loopback,
                explicit_bindings,
            )?;
        }
        if let Some(ref body) = args.body {
            match body {
                HttpRequestBody::Json(val) => {
                    crate::tool_outcome::verify_json_surrogates_allowed_for_host(
                        tool_name,
                        val,
                        target_host,
                        &self.allowlist,
                        self.allow_loopback,
                        explicit_bindings,
                    )?;
                }
                HttpRequestBody::FormUrlEncoded(map) => {
                    for (k, v) in map {
                        crate::tool_outcome::verify_surrogates_allowed_for_host(
                            tool_name,
                            k,
                            target_host,
                            &self.allowlist,
                            self.allow_loopback,
                            explicit_bindings,
                        )?;
                        crate::tool_outcome::verify_surrogates_allowed_for_host(
                            tool_name,
                            v,
                            target_host,
                            &self.allowlist,
                            self.allow_loopback,
                            explicit_bindings,
                        )?;
                    }
                }
                HttpRequestBody::Text(text) => {
                    crate::tool_outcome::verify_surrogates_allowed_for_host(
                        tool_name,
                        text,
                        target_host,
                        &self.allowlist,
                        self.allow_loopback,
                        explicit_bindings,
                    )?;
                }
            }
        }

        let explicit = self.surrogate_vault.as_ref();
        args.url =
            crate::tool_outcome::resolve_ambient_surrogates_in_str(tool_name, &args.url, explicit)?;
        let mut surrogate_header_names = std::collections::BTreeSet::new();
        if !args.headers.is_empty() {
            let mut resolved_headers = BTreeMap::new();
            for (k, v) in &args.headers {
                let had_surrogate = k.contains(llm_tool::SURROGATE_TOKEN_PREFIX)
                    || v.contains(llm_tool::SURROGATE_TOKEN_PREFIX);
                let rk =
                    crate::tool_outcome::resolve_ambient_surrogates_in_str(tool_name, k, explicit)?;
                let rv =
                    crate::tool_outcome::resolve_ambient_surrogates_in_str(tool_name, v, explicit)?;
                if had_surrogate {
                    surrogate_header_names.insert(rk.trim().to_ascii_lowercase());
                }
                resolved_headers.insert(rk, rv);
            }
            args.headers = resolved_headers;
        }
        if !args.query_params.is_empty() {
            let mut resolved_qp = BTreeMap::new();
            for (k, v) in &args.query_params {
                let rk =
                    crate::tool_outcome::resolve_ambient_surrogates_in_str(tool_name, k, explicit)?;
                let rv =
                    crate::tool_outcome::resolve_ambient_surrogates_in_str(tool_name, v, explicit)?;
                resolved_qp.insert(rk, rv);
            }
            args.query_params = resolved_qp;
        }
        if let Some(ref mut body) = args.body {
            match body {
                HttpRequestBody::Json(val) => {
                    match crate::tool_outcome::resolve_ambient_surrogates_in_json(
                        tool_name, val, explicit,
                    ) {
                        Ok(_) => {}
                        Err(err) => return Err(err),
                    }
                }
                HttpRequestBody::FormUrlEncoded(map) => {
                    let mut resolved_form = BTreeMap::new();
                    for (k, v) in &*map {
                        let rk = crate::tool_outcome::resolve_ambient_surrogates_in_str(
                            tool_name, k, explicit,
                        )?;
                        let rv = crate::tool_outcome::resolve_ambient_surrogates_in_str(
                            tool_name, v, explicit,
                        )?;
                        resolved_form.insert(rk, rv);
                    }
                    *map = resolved_form;
                }
                HttpRequestBody::Text(text) => {
                    *text = crate::tool_outcome::resolve_ambient_surrogates_in_str(
                        tool_name, text, explicit,
                    )?;
                }
            }
        }
        Ok(surrogate_header_names)
    }

    /// Configures whether loopback addresses are allowed (for local test servers).
    #[must_use]
    pub const fn with_allow_loopback(mut self, allow: bool) -> Self {
        self.allow_loopback = allow;
        self.allow_loopback_explicit = Some(allow);
        self
    }

    /// Configures whether cross-authority HTTP redirects are forbidden (used by loopback-exempt requests, `SEC-10`).
    #[must_use]
    pub const fn with_forbid_cross_authority_redirects(mut self, forbid: bool) -> Self {
        self.forbid_cross_authority_redirects = forbid;
        self
    }

    /// Returns a reference to the configured [`super::HostAllowlist`].
    #[must_use]
    pub const fn allowlist(&self) -> &super::HostAllowlist {
        &self.allowlist
    }

    /// Returns `true` if a custom [`HttpRequestTransport`] was explicitly attached via [`Self::with_transport`].
    #[must_use]
    pub const fn has_custom_transport(&self) -> bool {
        self.has_custom_transport
    }

    /// Configures the [`super::HostAllowlist`] (including `blocked_domains` enforcement, `L85.B.6`).
    #[must_use]
    pub fn with_allowlist(mut self, allowlist: super::HostAllowlist) -> Self {
        self.allowlist = allowlist;
        self
    }

    /// Configures `HttpRequestTool` directly from [`flm_config::NetworkConfig`], enforcing `blocked_domains` (`L85.B.6`).
    #[must_use]
    pub fn with_network_config(mut self, net: &flm_config::NetworkConfig) -> Self {
        self.allowlist = super::HostAllowlist::from_network_config(net);
        if self.allow_loopback_explicit.is_none() {
            self.allow_loopback = super::network_config_explicitly_allows_loopback(net);
        }
        self
    }

    /// Attaches a custom transport function `(args, full_url) -> Result<Value, ToolError>`.
    #[must_use]
    pub fn with_transport(mut self, transport: HttpRequestTransport) -> Self {
        if self.allow_loopback_explicit.is_none() {
            self.allow_loopback = false;
        }
        self.has_custom_transport = true;
        self.transport = Some(transport);
        self
    }

    /// Returns a reference to the active transport function, if attached (`L106.J.2`).
    #[must_use]
    pub fn transport(&self) -> Option<&HttpRequestTransport> {
        self.transport.as_ref()
    }

    /// Validates `url` against SSRF rules (blocking restricted cloud metadata, RFC 1918 private IPs, and link-local)
    /// and appends URL-encoded `query_params`.
    ///
    /// # Errors
    /// Returns [`ToolError::PermissionDenied`] if SSRF guard blocks the host/IP, or [`ToolError::InvalidArgs`] if malformed.
    pub fn validate_and_build_url(&self, args: &HttpRequestArgs) -> Result<String, ToolError> {
        let trimmed = args.url.trim();
        let parsed = super::ParsedUrl::parse_for_tool(trimmed, self.name())?;
        let host = parsed.host.as_str();

        if !self.allowlist.is_allowed(host) {
            return Err(ToolError::PermissionDenied {
                name: self.name().clone(),
                permission: Permission::Network,
                reason: format!(
                    "target hostname '{host}' is blocked by HostAllowlist / blocked_domains policy"
                ),
            });
        }

        let effective_allow_loopback = self.allow_loopback
            || crate::tools::python_requests::is_exempt_embedded_loopback_url(trimmed, None);
        let lower_host = host.trim_end_matches('.').to_ascii_lowercase();
        let is_loopback_host = lower_host == "localhost"
            || lower_host.ends_with(".localhost")
            || parse_ip_or_numeric_host(host).is_some_and(|ip| ip.is_loopback());
        if (!effective_allow_loopback || !is_loopback_host) && is_ssrf_blocked_hostname(host) {
            return Err(ToolError::PermissionDenied {
                name: self.name().clone(),
                permission: Permission::Network,
                reason: format!("SSRF protection blocked restricted hostname '{host}'"),
            });
        }

        if let Some(ip) = parse_ip_or_numeric_host(host)
            && is_ssrf_blocked_ip_with_options(&ip, effective_allow_loopback)
        {
            return Err(ToolError::PermissionDenied {
                name: self.name().clone(),
                permission: Permission::Network,
                reason: format!("SSRF protection blocked restricted IP address '{ip}'"),
            });
        }

        let mut full_url = trimmed.to_owned();
        if !args.query_params.is_empty() {
            let qs = args
                .query_params
                .iter()
                .map(|(k, v)| format!("{}={}", url_encode_component(k), url_encode_component(v)))
                .collect::<Vec<_>>()
                .join("&");
            if full_url.contains('?') {
                full_url.push('&');
            } else {
                full_url.push('?');
            }
            full_url.push_str(&qs);
        }

        Ok(full_url)
    }
}

impl Tool for HttpRequestTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Network
    }

    fn execution_affinity(&self) -> crate::tool::ExecutionAffinity {
        crate::tool::ExecutionAffinity::Backgroundable
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(async move {
            self.spec.validate_args(args)?;
            let mut parsed_args =
                HttpRequestArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
                    name: self.name().clone(),
                    reason: format!("invalid http_request arguments: {err}"),
                })?;

            let surrogate_header_names =
                self.verify_and_resolve_request_surrogates(&mut parsed_args)?;
            let full_url = self.validate_and_build_url(&parsed_args)?;
            let active_vault = self
                .surrogate_vault
                .clone()
                .or_else(crate::tool_outcome::current_surrogate_vault);

            let mut response_val = if self.has_custom_transport
                && let Some(transport) = &self.transport
            {
                transport(&parsed_args, &full_url).await?
            } else {
                let exec_ctx = transport::HttpRequestExecContext {
                    allow_loopback: self.allow_loopback,
                    forbid_cross_authority_redirects: self.forbid_cross_authority_redirects,
                    allowlist: &self.allowlist,
                    surrogate_header_names: &surrogate_header_names,
                    workspace_root: self.workspace_root.as_deref(),
                    execution_mode: self.execution_mode,
                    filesystem_denylist: self.filesystem_denylist.as_ref(),
                };
                DefaultHttpTransport::execute_http_request_with_context(
                    &parsed_args,
                    &full_url,
                    &exec_ctx,
                )
                .await?
            };
            crate::tool_outcome::redact_json_with_surrogate_vault(
                active_vault.as_ref(),
                &mut response_val,
            );
            Ok(response_val)
        })
    }
}

crate::impl_rust_tool_for!(
    HttpRequestTool,
    TOOL_NAME_HTTP_REQUEST,
    HttpRequestArgs,
    render_tool_http_request_description()
);

#[cfg(test)]
mod tests {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    use super::*;

    #[tokio::test]
    async fn test_http_request_tool_methods_response_formats_and_ssrf_guard() {
        let tool = HttpRequestTool::new();

        // 1. Verify SSRF protection blocks cloud metadata IPs
        let ssrf_err = tool
            .execute(&serde_json::json!({
                "method": "GET",
                "url": "http://169.254.169.254/latest/meta-data/"
            }))
            .await
            .expect_err("SSRF guard must block cloud metadata endpoint");
        assert!(matches!(ssrf_err, ToolError::PermissionDenied { .. }));

        // 2. Verify real HTTP POST against a local TcpListener server (explicit loopback opt-in)
        let loopback_tool = HttpRequestTool::new().with_allow_loopback(true);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind local listener");
        let addr = listener.local_addr().expect("local addr");
        let server_task = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.expect("accept client connection");
            let mut buf = [0u8; 2048];
            let _n = socket.read(&mut buf).await;
            let body = r#"{"title":"ferrisLM WebGPU","priority":1}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _w = socket.write_all(resp.as_bytes()).await;
        });

        let res_val = loopback_tool
            .execute(&serde_json::json!({
                "method": "POST",
                "url": format!("http://{addr}/v1/items"),
                "query_params": { "page": "1", "filter": "active items" },
                "headers": { "Authorization": "Bearer tok_123" },
                "body": {
                    "kind": "json",
                    "value": { "title": "ferrisLM WebGPU", "priority": 1 }
                },
                "response_format": "json"
            }))
            .await
            .expect("http_request POST should succeed");
        server_task.await.expect("server task completed");

        let res: HttpRequestResult =
            serde_json::from_value(res_val).expect("valid HttpRequestResult");
        assert_eq!(res.method, "POST");
        assert_eq!(
            res.url,
            format!("http://{addr}/v1/items?filter=active%20items&page=1")
        );
        assert_eq!(res.response_format, ResponseFormat::Json);
        assert_eq!(
            res.json_body,
            Some(crate::tools::MemoryValue::from(serde_json::json!({
                "title": "ferrisLM WebGPU",
                "priority": 1
            })))
        );
    }

    #[tokio::test]
    async fn test_http_request_tool_blocks_ssrf_and_allowlist_on_redirect() {
        let allowlist = super::super::HostAllowlist::default()
            .with_blocked_domains(vec!["evil.internal".into()]);
        let tool = HttpRequestTool::new()
            .with_allow_loopback(true)
            .with_allowlist(allowlist);

        for redirect_target in [
            "http://127.0.0.1:11434/admin",
            "http://localhost:8080/internal",
            "http://169.254.169.254/latest/meta-data/",
            "http://evil.internal/exfil",
        ] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind redirector");
            let addr = listener.local_addr().expect("local addr");
            let target_owned = redirect_target.to_owned();
            let server_task = tokio::spawn(async move {
                let (mut socket, _) = listener.accept().await.expect("accept client");
                let mut buf = [0u8; 1024];
                let _n = socket.read(&mut buf).await;
                let resp = format!(
                    "HTTP/1.1 302 Found\r\nLocation: {target_owned}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                );
                let _w = socket.write_all(resp.as_bytes()).await;
            });

            let err = tool
                .execute(&serde_json::json!({
                    "method": "GET",
                    "url": format!("http://{addr}/redirect")
                }))
                .await
                .expect_err("redirect to restricted/blocked target must be denied");
            server_task.await.expect("redirector task");
            assert!(
                matches!(err, ToolError::PermissionDenied { .. }),
                "expected PermissionDenied for redirect to {redirect_target}, got {err:?}"
            );
        }
    }
}
