#![forbid(unsafe_code)]
//! HTTP/1.1 transport and response decoding for [`super::HttpRequestTool`].

use std::{collections::BTreeMap, sync::Arc};

#[cfg(not(target_arch = "wasm32"))]
use super::HttpMethod;
use super::{
    super::ssrf::{
        is_ssrf_blocked_hostname, is_ssrf_blocked_ip_with_options, parse_ip_or_numeric_host,
    },
    HttpRequestArgs, HttpRequestResult, ResponseFormat, TOOL_NAME_HTTP_REQUEST,
};
use crate::{
    permission::Permission,
    tool::{ToolError, ToolFuture},
};

/// Pluggable HTTP transport trait for [`super::HttpRequestTool`] (`L126.A.1`).
pub trait HttpTransport: Send + Sync + 'static {
    /// Executes an HTTP request for `args` against the validated `full_url`.
    fn send(&self, args: &HttpRequestArgs, full_url: &str) -> ToolFuture<'static>;
}

impl<F> HttpTransport for F
where
    F: Fn(&HttpRequestArgs, &str) -> ToolFuture<'static> + Send + Sync + 'static,
{
    fn send(&self, args: &HttpRequestArgs, full_url: &str) -> ToolFuture<'static> {
        (self)(args, full_url)
    }
}

/// Pluggable HTTP transport handler for deterministic unit testing and cross-platform execution.
pub type HttpRequestTransport =
    Arc<dyn Fn(&HttpRequestArgs, &str) -> ToolFuture<'static> + Send + Sync + 'static>;

/// Default real network HTTP/1.1 transport for [`super::HttpRequestTool`] (`L126.A.1`).
#[derive(Debug, Clone, Copy, Default)]
pub struct DefaultHttpTransport;

/// Internal execution context for [`DefaultHttpTransport::execute_http_request_with_context`] (`SEC-14`).
pub(crate) struct HttpRequestExecContext<'a> {
    pub(crate) allow_loopback: bool,
    pub(crate) forbid_cross_authority_redirects: bool,
    pub(crate) allowlist: &'a super::super::HostAllowlist,
    pub(crate) surrogate_header_names: &'a std::collections::BTreeSet<String>,
    pub(crate) workspace_root: Option<&'a std::path::Path>,
    pub(crate) execution_mode: flm_config::SessionExecutionMode,
    pub(crate) filesystem_denylist: Option<&'a flm_config::FilesystemDenylistConfig>,
}

impl DefaultHttpTransport {
    /// Transport entrypoint compatible with [`HttpRequestTransport`] (`Arc::new(DefaultHttpTransport::send)`).
    pub fn send(args: &HttpRequestArgs, full_url: &str) -> ToolFuture<'static> {
        let args_cloned = args.clone();
        let url_cloned = full_url.to_owned();
        Box::pin(async move { Self::execute_http_request(&args_cloned, &url_cloned).await })
    }

    /// Executes a real network HTTP request and decodes the response according to `parsed_args.response_format`.
    ///
    /// # Errors
    /// Returns [`ToolError`] if socket connection, HTTP framing, JSON parsing, or file saving fails.
    pub async fn execute_http_request(
        parsed_args: &HttpRequestArgs,
        full_url: &str,
    ) -> Result<serde_json::Value, ToolError> {
        Self::execute_http_request_with_policy(
            parsed_args,
            full_url,
            false,
            &super::super::HostAllowlist::default(),
        )
        .await
    }

    /// Executes a real network HTTP request while enforcing `allow_loopback` and `allowlist` on every hop.
    ///
    /// # Errors
    /// Returns [`ToolError`] if SSRF/allowlist validation, socket connection, HTTP framing, or decoding fails.
    pub async fn execute_http_request_with_policy(
        parsed_args: &HttpRequestArgs,
        full_url: &str,
        allow_loopback: bool,
        allowlist: &super::super::HostAllowlist,
    ) -> Result<serde_json::Value, ToolError> {
        Self::execute_http_request_with_options(
            parsed_args,
            full_url,
            allow_loopback,
            false,
            allowlist,
        )
        .await
    }

    /// Executes a real network HTTP request with explicit loopback and cross-authority redirect controls (`SEC-10`, `SEC-14`).
    ///
    /// # Errors
    /// Returns [`ToolError`] if SSRF/allowlist/redirect validation, socket connection, HTTP framing, or decoding fails.
    pub async fn execute_http_request_with_options(
        parsed_args: &HttpRequestArgs,
        full_url: &str,
        allow_loopback: bool,
        forbid_cross_authority_redirects: bool,
        allowlist: &super::super::HostAllowlist,
    ) -> Result<serde_json::Value, ToolError> {
        let empty_surrogate_headers = std::collections::BTreeSet::new();
        let exec_ctx = HttpRequestExecContext {
            allow_loopback,
            forbid_cross_authority_redirects,
            allowlist,
            surrogate_header_names: &empty_surrogate_headers,
            workspace_root: None,
            execution_mode: flm_config::SessionExecutionMode::Standard,
            filesystem_denylist: None,
        };
        Self::execute_http_request_with_context(parsed_args, full_url, &exec_ctx).await
    }

    /// Executes a real network HTTP request with full redirect, surrogate-header, workspace, and execution-mode enforcement (`SEC-14`).
    ///
    /// # Errors
    /// Returns [`ToolError`] if SSRF/allowlist/redirect validation, socket connection, HTTP framing, or file saving fails.
    pub(crate) async fn execute_http_request_with_context(
        parsed_args: &HttpRequestArgs,
        full_url: &str,
        exec_ctx: &HttpRequestExecContext<'_>,
    ) -> Result<serde_json::Value, ToolError> {
        let (status_code, resp_headers, raw_body_bytes) = Self::perform_raw_http_io(
            parsed_args,
            full_url,
            exec_ctx.allow_loopback,
            exec_ctx.forbid_cross_authority_redirects,
            exec_ctx.allowlist,
            exec_ctx.surrogate_header_names,
        )
        .await?;
        let res = decode_and_format_http_response_bytes_in_workspace(
            parsed_args,
            full_url,
            status_code,
            resp_headers,
            &raw_body_bytes,
            (
                exec_ctx.workspace_root,
                exec_ctx.execution_mode,
                exec_ctx.filesystem_denylist,
            ),
        )?;
        serde_json::to_value(res).map_err(|e| ToolError::Internal {
            name: crate::types::ToolName::new(TOOL_NAME_HTTP_REQUEST),
            message: format!("failed to serialize HttpRequestResponse: {e}"),
        })
    }

    fn validate_hop_target(
        tool_name: &crate::types::ToolName,
        host: &str,
        hop_allow_loopback: bool,
        allowlist: &super::super::HostAllowlist,
    ) -> Result<bool, ToolError> {
        if !allowlist.is_allowed(host) {
            return Err(ToolError::PermissionDenied {
                name: tool_name.clone(),
                permission: Permission::Network,
                reason: format!(
                    "target hostname '{host}' is blocked by HostAllowlist / blocked_domains policy"
                ),
            });
        }

        let lower_host = host.trim_end_matches('.').to_ascii_lowercase();
        let is_loopback_host = lower_host == "localhost"
            || lower_host.ends_with(".localhost")
            || parse_ip_or_numeric_host(host).is_some_and(|ip| ip.is_loopback());
        if (!hop_allow_loopback || !is_loopback_host) && is_ssrf_blocked_hostname(host) {
            return Err(ToolError::PermissionDenied {
                name: tool_name.clone(),
                permission: Permission::Network,
                reason: format!("SSRF protection blocked restricted hostname '{host}'"),
            });
        }

        if let Some(ip) = parse_ip_or_numeric_host(host)
            && is_ssrf_blocked_ip_with_options(&ip, hop_allow_loopback)
        {
            return Err(ToolError::PermissionDenied {
                name: tool_name.clone(),
                permission: Permission::Network,
                reason: format!("SSRF protection blocked restricted IP address '{ip}'"),
            });
        }

        let is_explicit_loopback = hop_allow_loopback && is_loopback_host;
        Ok(is_explicit_loopback)
    }

    #[cfg(not(target_arch = "wasm32"))]
    async fn perform_raw_http_io(
        parsed_args: &HttpRequestArgs,
        full_url: &str,
        allow_loopback: bool,
        forbid_cross_authority_redirects: bool,
        allowlist: &super::super::HostAllowlist,
        surrogate_header_names: &std::collections::BTreeSet<String>,
    ) -> Result<(u16, BTreeMap<String, String>, Vec<u8>), ToolError> {
        use std::fmt::Write as _;

        use tokio::io::AsyncWriteExt as _;

        let tool_name = crate::types::ToolName::new(TOOL_NAME_HTTP_REQUEST);
        let mut current_url = full_url.to_owned();
        let mut redirect_count: usize = 0;
        let mut initial_origin: Option<(String, String, u16)> = None;
        let mut saw_https = false;
        let mut active_method = parsed_args.method;
        let mut drop_body_on_redirect = false;
        let mut last_redirect_status: Option<u16> = None;

        loop {
            let parsed = super::super::ParsedUrl::parse_for_tool(&current_url, &tool_name)?;
            if saw_https && parsed.scheme == super::super::SCHEME_HTTP {
                return Err(ToolError::PermissionDenied {
                    name: tool_name,
                    permission: Permission::Network,
                    reason: "HTTPS-to-HTTP protocol downgrade redirect is forbidden".to_owned(),
                });
            }
            saw_https |= parsed.scheme == super::super::SCHEME_HTTPS;
            let current_origin = (
                parsed.scheme.clone(),
                parsed.host.to_ascii_lowercase(),
                parsed.port,
            );
            let is_cross_origin = if let Some(orig) = &initial_origin {
                let cross = orig != &current_origin;
                if cross && forbid_cross_authority_redirects {
                    return Err(ToolError::PermissionDenied {
                        name: tool_name,
                        permission: Permission::Network,
                        reason: "cross-origin redirect from loopback-exempt request is forbidden"
                            .to_owned(),
                    });
                }
                if cross
                    && matches!(last_redirect_status, Some(307 | 308))
                    && parsed_args.body.is_some()
                    && !drop_body_on_redirect
                {
                    return Err(ToolError::PermissionDenied {
                        name: tool_name,
                        permission: Permission::Network,
                        reason: "cross-origin 307/308 redirect carrying request body is forbidden"
                            .to_owned(),
                    });
                }
                cross
            } else {
                initial_origin = Some(current_origin);
                false
            };
            // Servers the sandbox itself started (`http.server`, `webview_inspect` `serve`) are
            // reachable on loopback for the first hop only, so redirects cannot reach other local
            // services; any other loopback target still needs the explicit `allow_loopback` opt-in.
            let is_own_sandbox_server = redirect_count == 0
                && crate::tools::python_requests::is_exempt_embedded_loopback_url(
                    &current_url,
                    None,
                );
            let hop_allow_loopback =
                (allow_loopback || is_own_sandbox_server) && redirect_count == 0;
            let is_explicit_loopback =
                Self::validate_hop_target(&tool_name, &parsed.host, hop_allow_loopback, allowlist)?;

            let host_for_lookup = parsed.host.clone();
            let port_for_lookup = parsed.port;
            let connect_timeout = super::super::DEFAULT_CONNECT_TIMEOUT;
            let read_timeout = super::super::DEFAULT_READ_TIMEOUT;
            let connect_timeout_ms = connect_timeout.as_secs().saturating_mul(1_000);
            let read_timeout_ms = read_timeout.as_secs().saturating_mul(1_000);
            let lookup_res = tokio::time::timeout(
                connect_timeout,
                tokio::net::lookup_host((host_for_lookup.as_str(), port_for_lookup)),
            )
            .await
            .map_err(|_elapsed| ToolError::Timeout {
                name: tool_name.clone(),
                timeout_ms: connect_timeout_ms,
            })?
            .map(Iterator::collect::<Vec<std::net::SocketAddr>>);
            let addrs: Vec<std::net::SocketAddr> = match lookup_res {
                Ok(vec) => vec,
                Err(err) => {
                    return Err(ToolError::Unavailable {
                        name: tool_name,
                        detail: format!(
                            "failed to resolve hostname '{}:{}': {err}",
                            parsed.host, parsed.port
                        ),
                    });
                }
            };

            if addrs.is_empty() {
                return Err(ToolError::NotFound {
                    name: tool_name,
                    detail: format!("no socket address resolved for '{}'", parsed.host),
                });
            }

            for addr in &addrs {
                if is_ssrf_blocked_ip_with_options(&addr.ip(), is_explicit_loopback) {
                    return Err(ToolError::PermissionDenied {
                        name: tool_name,
                        permission: Permission::Network,
                        reason: format!(
                            "resolved address '{}' is blocked by SSRF prevention policy",
                            addr.ip()
                        ),
                    });
                }
            }

            let mut stream = super::super::client::connect_stream_any(
                &addrs,
                &parsed,
                &tool_name,
                super::super::DEFAULT_HTTP_TIMEOUT,
            )
            .await?;

            let (body_content_type, body_payload) = if drop_body_on_redirect {
                (None, String::new())
            } else {
                match &parsed_args.body {
                    Some(b) => {
                        let (ct, encoded) = b.encode();
                        (Some(ct), encoded)
                    }
                    None => (None, String::new()),
                }
            };

            let host_hdr = crate::tools::http::format_http_host_header(
                &parsed.host,
                parsed.port,
                (parsed.scheme == super::super::SCHEME_HTTP
                    && parsed.port == super::super::DEFAULT_HTTP_PORT)
                    || (parsed.scheme == super::super::SCHEME_HTTPS
                        && parsed.port == super::super::DEFAULT_HTTPS_PORT),
            );

            let has_custom_ua = parsed_args
                .headers
                .keys()
                .any(|k| k.eq_ignore_ascii_case("user-agent"));
            let has_custom_accept = parsed_args
                .headers
                .keys()
                .any(|k| k.eq_ignore_ascii_case("accept"));
            let has_custom_accept_encoding = parsed_args
                .headers
                .keys()
                .any(|k| k.eq_ignore_ascii_case("accept-encoding"));

            let mut req_str = format!(
                "{} {} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n",
                active_method.as_str(),
                parsed.path_and_query,
                host_hdr,
            );
            if !has_custom_ua {
                req_str.push_str("User-Agent: ");
                req_str.push_str(super::super::client::AGENT_USER_AGENT);
                req_str.push_str("\r\n");
            }
            if !has_custom_accept {
                req_str.push_str("Accept: */*\r\n");
            }
            if !has_custom_accept_encoding {
                req_str.push_str("Accept-Encoding: identity\r\n");
            }

            let mut has_content_type = false;
            for (k, v) in &parsed_args.headers {
                if k.contains(['\r', '\n', ':', '\0'])
                    || k.chars().any(char::is_whitespace)
                    || v.contains(['\r', '\n', '\0'])
                {
                    return Err(ToolError::InvalidArgs {
                        name: tool_name,
                        reason: format!(
                            "invalid control or whitespace character in HTTP header '{k}'"
                        ),
                    });
                }
                if k.eq_ignore_ascii_case("transfer-encoding") {
                    return Err(ToolError::InvalidArgs {
                        name: tool_name,
                        reason: "caller-supplied Transfer-Encoding header is forbidden".to_owned(),
                    });
                }
                if k.eq_ignore_ascii_case("host")
                    || k.eq_ignore_ascii_case("connection")
                    || k.eq_ignore_ascii_case("content-length")
                {
                    continue;
                }
                if is_cross_origin
                    && (super::super::is_sensitive_or_auth_header(k)
                        || surrogate_header_names.contains(&k.trim().to_ascii_lowercase()))
                {
                    continue;
                }
                if k.eq_ignore_ascii_case("content-type") {
                    if drop_body_on_redirect {
                        continue;
                    }
                    has_content_type = true;
                }
                write!(req_str, "{k}: {v}\r\n").map_err(|err| ToolError::Internal {
                    name: tool_name.clone(),
                    message: format!("failed formatting header '{k}': {err}"),
                })?;
            }

            if let Some(ct) = body_content_type
                && !has_content_type
            {
                write!(req_str, "Content-Type: {ct}\r\n").map_err(|err| ToolError::Internal {
                    name: tool_name.clone(),
                    message: format!("failed formatting Content-Type header: {err}"),
                })?;
            }
            if !body_payload.is_empty()
                || matches!(
                    active_method,
                    HttpMethod::Post | HttpMethod::Put | HttpMethod::Patch
                )
            {
                write!(req_str, "Content-Length: {}\r\n", body_payload.len()).map_err(|err| {
                    ToolError::Internal {
                        name: tool_name.clone(),
                        message: format!("failed formatting Content-Length header: {err}"),
                    }
                })?;
            }
            req_str.push_str("\r\n");

            tokio::time::timeout(read_timeout, stream.write_all(req_str.as_bytes()))
                .await
                .map_err(|_elapsed| ToolError::Timeout {
                    name: tool_name.clone(),
                    timeout_ms: read_timeout_ms,
                })?
                .map_err(|err| ToolError::Unavailable {
                    name: tool_name.clone(),
                    detail: format!("failed to write HTTP request headers: {err}"),
                })?;
            if !body_payload.is_empty() {
                tokio::time::timeout(read_timeout, stream.write_all(body_payload.as_bytes()))
                    .await
                    .map_err(|_elapsed| ToolError::Timeout {
                        name: tool_name.clone(),
                        timeout_ms: read_timeout_ms,
                    })?
                    .map_err(|err| ToolError::Unavailable {
                        name: tool_name.clone(),
                        detail: format!("failed to write HTTP request body: {err}"),
                    })?;
            }
            tokio::time::timeout(read_timeout, stream.flush())
                .await
                .map_err(|_elapsed| ToolError::Timeout {
                    name: tool_name.clone(),
                    timeout_ms: read_timeout_ms,
                })?
                .map_err(|err| ToolError::Unavailable {
                    name: tool_name.clone(),
                    detail: format!("failed to flush HTTP request stream: {err}"),
                })?;

            let (status_code, _status_text, headers_map, remainder) =
                super::super::client::read_headers_with_timeout(&mut stream, read_timeout).await?;

            if super::super::client::is_redirect_status(status_code) {
                redirect_count = redirect_count.saturating_add(1);
                if redirect_count > super::super::DEFAULT_MAX_REDIRECTS {
                    return Err(ToolError::TooLarge {
                        name: tool_name,
                        detail: format!(
                            "exceeded maximum redirects limit of {} hops",
                            super::super::DEFAULT_MAX_REDIRECTS
                        ),
                    });
                }
                if let Some(loc) = headers_map.get(super::super::client::HEADER_LOCATION) {
                    if matches!(status_code, 301..=303)
                        && matches!(
                            active_method,
                            HttpMethod::Post | HttpMethod::Put | HttpMethod::Patch
                        )
                    {
                        active_method = HttpMethod::Get;
                        drop_body_on_redirect = true;
                    }
                    last_redirect_status = Some(status_code);
                    current_url = super::super::resolve_redirect_url(&parsed, loc)?;
                    continue;
                }
            }

            let raw_body_bytes = if active_method == HttpMethod::Head {
                Vec::new()
            } else {
                let (content_bytes, _bytes_read, _truncated) =
                    super::super::client::read_body_bytes_with_timeout(
                        &mut stream,
                        remainder,
                        &headers_map,
                        super::super::DEFAULT_WGET_MAX_BYTES,
                        read_timeout,
                    )
                    .await?;
                content_bytes
            };

            let resp_headers: BTreeMap<String, String> = headers_map.into_iter().collect();
            return Ok((status_code, resp_headers, raw_body_bytes));
        }
    }

    #[cfg(target_arch = "wasm32")]
    async fn perform_raw_http_io(
        _parsed_args: &HttpRequestArgs,
        full_url: &str,
        allow_loopback: bool,
        _forbid_cross_authority_redirects: bool,
        allowlist: &super::super::HostAllowlist,
        _surrogate_header_names: &std::collections::BTreeSet<String>,
    ) -> Result<(u16, BTreeMap<String, String>, Vec<u8>), ToolError> {
        core::future::ready(()).await;
        let tool_name = crate::types::ToolName::new(TOOL_NAME_HTTP_REQUEST);
        let parsed = super::super::ParsedUrl::parse_for_tool(full_url, &tool_name)?;
        match Self::validate_hop_target(&tool_name, &parsed.host, allow_loopback, allowlist) {
            Ok(_) => {}
            Err(err) => return Err(err),
        }
        Err(ToolError::Unavailable {
            name: tool_name,
            detail: format!(
                "wasm32 HTTP request for '{full_url}' requires an attached browser fetch HttpTransport"
            ),
        })
    }
}

impl HttpTransport for DefaultHttpTransport {
    fn send(&self, args: &HttpRequestArgs, full_url: &str) -> ToolFuture<'static> {
        Self::send(args, full_url)
    }
}

fn is_denied_by_filesystem_denylist(
    path: &std::path::Path,
    denylist: Option<&flm_config::FilesystemDenylistConfig>,
) -> bool {
    let mut cfg = flm_config::FlmConfig::default();
    if let Some(dl) = denylist {
        cfg.filesystem.denylist.clone_from(dl);
    }
    cfg.is_path_hard_denied(path) || flm_config::FlmConfig::default().is_path_hard_denied(path)
}

fn save_http_response_to_workspace(
    raw_save_path: Option<&str>,
    raw_body: &[u8],
    workspace_root: Option<&std::path::Path>,
    execution_mode: flm_config::SessionExecutionMode,
    filesystem_denylist: Option<&flm_config::FilesystemDenylistConfig>,
) -> Result<String, ToolError> {
    let tool_name = crate::types::ToolName::new(TOOL_NAME_HTTP_REQUEST);
    if matches!(
        execution_mode,
        flm_config::SessionExecutionMode::Anonymous
            | flm_config::SessionExecutionMode::PlanReadOnly
    ) {
        return Err(ToolError::PermissionDenied {
            name: tool_name,
            permission: Permission::WriteLocal,
            reason: format!(
                "ResponseFormat::SaveToFile is forbidden in {execution_mode:?} execution mode"
            ),
        });
    }

    let root = workspace_root
        .map(std::path::Path::to_path_buf)
        .or_else(|| {
            crate::tool_outcome::current_tool_ctx()
                .map(|ctx| ctx.workspace.root().to_path_buf())
        })
        .ok_or_else(|| ToolError::PermissionDenied {
            name: tool_name.clone(),
            permission: Permission::WriteLocal,
            reason: "ResponseFormat::SaveToFile requires a configured workspace root (unconfined temporary directory writes are forbidden)".to_owned(),
        })?;

    std::fs::create_dir_all(&root).map_err(|err| ToolError::ExecutionFailed {
        name: tool_name.clone(),
        message: format!(
            "failed to ensure workspace directory '{}': {err}",
            root.display()
        ),
    })?;
    let canon_root = std::fs::canonicalize(&root).map_err(|err| ToolError::ExecutionFailed {
        name: tool_name.clone(),
        message: format!(
            "failed to canonicalize workspace directory '{}': {err}",
            root.display()
        ),
    })?;

    let generated_name;
    let target_str = match raw_save_path.map(str::trim) {
        Some(non_empty) if !non_empty.is_empty() => non_empty,
        _ => {
            generated_name = format!(
                "http_response_{}_{}.out",
                std::process::id(),
                crate::types::UnixTimestampMs::now().as_u64()
            );
            generated_name.as_str()
        }
    };

    if crate::tools::fs::is_ferrislm_path(target_str)
        || crate::tools::fs::is_secret_file_path(std::path::Path::new(target_str))
        || is_denied_by_filesystem_denylist(std::path::Path::new(target_str), filesystem_denylist)
    {
        return Err(ToolError::PermissionDenied {
            name: tool_name,
            permission: Permission::WriteLocal,
            reason: format!(
                "refusing to write HTTP response to protected or denylisted path '{target_str}'"
            ),
        });
    }

    let resolved_path = flm_config::security::resolve_sandboxed_path(&canon_root, target_str)
        .map_err(|err| ToolError::PermissionDenied {
            name: tool_name.clone(),
            permission: Permission::WriteLocal,
            reason: format!("save_path '{target_str}' rejected by workspace sandbox: {err}"),
        })?;

    if crate::tools::fs::is_protected_config_resolved_path(&resolved_path, &canon_root)
        || crate::tools::fs::is_secret_file_path(&resolved_path)
        || is_denied_by_filesystem_denylist(&resolved_path, filesystem_denylist)
        || resolved_path
            .strip_prefix(&canon_root)
            .is_ok_and(|rel| is_denied_by_filesystem_denylist(rel, filesystem_denylist))
    {
        return Err(ToolError::PermissionDenied {
            name: tool_name,
            permission: Permission::WriteLocal,
            reason: format!(
                "refusing to write HTTP response to protected or denylisted workspace file '{}'",
                resolved_path.display()
            ),
        });
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        crate::tools::fs::perform_atomic_write_bytes(
            &tool_name,
            &resolved_path,
            raw_body,
            target_str,
        )?;
    }
    #[cfg(target_arch = "wasm32")]
    {
        tracing::trace!(
            body_bytes = raw_body.len(),
            path = %resolved_path.display(),
            "ResponseFormat::SaveToFile requested on wasm32"
        );
        Err(ToolError::Unavailable {
            name: tool_name,
            detail: "ResponseFormat::SaveToFile atomic filesystem write is unavailable on wasm32"
                .to_owned(),
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    Ok(resolved_path.to_string_lossy().into_owned())
}

#[cfg(not(target_arch = "wasm32"))]
fn extract_markdown_from_html_body(raw_body: &str, full_url: &str) -> String {
    let extracted = super::super::ReaderModeExtractor::extract(raw_body, full_url);
    if !extracted.content_markdown.trim().is_empty() {
        return extracted.content_markdown;
    }
    strip_html_tags_fallback(raw_body)
}

#[cfg(target_arch = "wasm32")]
fn extract_markdown_from_html_body(raw_body: &str, _full_url: &str) -> String {
    strip_html_tags_fallback(raw_body)
}

fn strip_html_tags_fallback(raw_body: &str) -> String {
    let mut out = String::with_capacity(raw_body.len());
    let mut in_tag = false;
    for ch in raw_body.chars() {
        if ch == '<' {
            in_tag = true;
        } else if ch == '>' {
            in_tag = false;
        } else if !in_tag {
            out.push(ch);
        }
    }
    out.trim().to_owned()
}

/// Decodes and transforms an HTTP response body according to [`ResponseFormat`] (`L126.A.1`).
///
/// # Errors
/// Returns [`ToolError`] if JSON parsing fails in `ResponseFormat::Json` or disk write fails in `ResponseFormat::SaveToFile`.
pub fn decode_and_format_http_response(
    parsed_args: &HttpRequestArgs,
    full_url: &str,
    status_code: u16,
    resp_headers: BTreeMap<String, String>,
    raw_body: String,
) -> Result<HttpRequestResult, ToolError> {
    decode_and_format_http_response_in_workspace(
        parsed_args,
        full_url,
        status_code,
        resp_headers,
        raw_body,
        None,
        flm_config::SessionExecutionMode::Standard,
    )
}

pub(crate) fn decode_and_format_http_response_in_workspace(
    parsed_args: &HttpRequestArgs,
    full_url: &str,
    status_code: u16,
    resp_headers: BTreeMap<String, String>,
    raw_body: String,
    workspace_root: Option<&std::path::Path>,
    execution_mode: flm_config::SessionExecutionMode,
) -> Result<HttpRequestResult, ToolError> {
    let raw_bytes = raw_body.into_bytes();
    decode_and_format_http_response_bytes_in_workspace(
        parsed_args,
        full_url,
        status_code,
        resp_headers,
        &raw_bytes,
        (workspace_root, execution_mode, None),
    )
}

pub(crate) fn decode_and_format_http_response_bytes_in_workspace(
    parsed_args: &HttpRequestArgs,
    full_url: &str,
    status_code: u16,
    resp_headers: BTreeMap<String, String>,
    raw_body_bytes: &[u8],
    (workspace_root, execution_mode, filesystem_denylist): (
        Option<&std::path::Path>,
        flm_config::SessionExecutionMode,
        Option<&flm_config::FilesystemDenylistConfig>,
    ),
) -> Result<HttpRequestResult, ToolError> {
    let tool_name = crate::types::ToolName::new(TOOL_NAME_HTTP_REQUEST);
    if parsed_args.response_format == ResponseFormat::SaveToFile {
        let saved_str = save_http_response_to_workspace(
            parsed_args.save_path.as_deref(),
            raw_body_bytes,
            workspace_root,
            execution_mode,
            filesystem_denylist,
        )?;
        let lossy_preview = String::from_utf8_lossy(raw_body_bytes).into_owned();
        return Ok(HttpRequestResult {
            method: parsed_args.method.as_str().to_owned(),
            url: full_url.to_owned(),
            status_code,
            headers: resp_headers,
            response_format: parsed_args.response_format,
            json_body: None,
            text_body: Some(lossy_preview),
            saved_to_file: Some(saved_str),
        });
    }
    let raw_body = super::super::truncate_to_utf8(raw_body_bytes, raw_body_bytes.len()).to_owned();
    let (json_body, text_body, saved_to_file) = match parsed_args.response_format {
        ResponseFormat::Json => {
            let parsed_json = serde_json::from_str::<crate::tools::MemoryValue>(&raw_body)
                .map_err(|err| ToolError::ExecutionFailed {
                    name: tool_name,
                    message: format!(
                        "failed to parse HTTP response body as JSON in ResponseFormat::Json: {err}"
                    ),
                })?;
            (Some(parsed_json), Some(raw_body), None)
        }
        ResponseFormat::MarkdownReader => {
            let md = extract_markdown_from_html_body(&raw_body, full_url);
            (None, Some(md), None)
        }
        ResponseFormat::RawText | ResponseFormat::Text | ResponseFormat::SaveToFile => {
            (None, Some(raw_body), None)
        }
        ResponseFormat::Auto => {
            match serde_json::from_str::<crate::tools::MemoryValue>(&raw_body) {
                Ok(val) => (Some(val), Some(raw_body), None),
                Err(err) => {
                    tracing::debug!(
                        ?err,
                        "HTTP response body is not JSON in ResponseFormat::Auto; returning as text"
                    );
                    (None, Some(raw_body), None)
                }
            }
        }
    };

    Ok(HttpRequestResult {
        method: parsed_args.method.as_str().to_owned(),
        url: full_url.to_owned(),
        status_code,
        headers: resp_headers,
        response_format: parsed_args.response_format,
        json_body,
        text_body,
        saved_to_file,
    })
}
