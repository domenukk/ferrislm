#![forbid(unsafe_code)]
//! SSRF-safe `web_fetch` / `wget` tool and Reader Mode HTML-to-Markdown extractor.
//!
//! Implements milestones **L27.21** and **L27.22** providing:
//! - Strict SSRF validation blocking loopback (`127.0.0.0/8`, `::1`), link-local (`169.254.0.0/16`),
//!   cloud metadata endpoints (`169.254.169.254`, `metadata.google.internal`), and private RFC 1918
//!   subnets (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`) unless explicitly allowed.
//! - DNS resolution check prior to socket connection to prevent DNS rebinding.
//! - Direct IP socket binding and redirect re-evaluation (up to 5 hops).
//! - [`ReaderModeExtractor`]: cleans HTML, removes boilerplate/scripts/ads, and converts content to Markdown.
//! - Web source citation pill generation (`[🌐 domain — Article Title]`).
//! - Optional saving of fetched articles/datasets directly into the project workspace sandbox.

use std::{
    collections::HashMap,
    net::{IpAddr, SocketAddr},
    path::{Path, PathBuf},
    time::Duration,
};

use serde::{Deserialize, Serialize};

use super::{
    DEFAULT_MAX_REDIRECTS, ParsedUrl, client,
    ssrf::{is_ssrf_blocked_hostname, is_ssrf_blocked_ip_ext},
};
use crate::{
    permission::Permission,
    tool::{Tool, ToolError, ToolFuture, ToolSpec},
    types::ToolName,
};

/// Default maximum fetch response body size for wget (10 MiB).
pub const DEFAULT_WGET_MAX_BYTES: usize = 10 * 1024 * 1024;

/// Upper limit cap on response body size (10 MiB).
pub const MAX_WGET_BYTES_LIMIT: usize = 10 * 1024 * 1024;

/// Default connect timeout (10 seconds).
pub const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// Default read timeout (20 seconds).
pub const DEFAULT_READ_TIMEOUT: Duration = Duration::from_secs(20);

/// Argument name for raw fetch mode flag.
pub const ARG_RAW: &str = "raw";

/// Argument name for saving to workspace flag.
pub const ARG_SAVE_TO_WORKSPACE: &str = "save_to_workspace";

/// Argument name for custom output filename.
pub const ARG_OUTPUT_FILENAME: &str = "output_filename";

/// Tool name constant for `web_fetch`.
pub const TOOL_NAME_WEB_FETCH: &str = "web_fetch";

/// Tool name alias constant for `wget`.
pub const TOOL_NAME_WGET: &str = "wget";

/// HTML-to-Markdown Reader Mode extractor.
#[derive(Debug, Clone, Copy, Default)]
pub struct ReaderModeExtractor;

impl ReaderModeExtractor {
    /// Extracts clean readable Markdown, title, domain, and metadata from raw HTML.
    #[must_use]
    pub fn extract(html: &str, url: &str) -> ReaderModeResult {
        let domain = extract_domain_from_url(url);
        let title = extract_html_title(html, &domain);
        let stripped = strip_noise_elements(html);
        let markdown = convert_html_nodes_to_markdown(&stripped);
        let clean_markdown = cleanup_markdown_spacing(&markdown);
        let word_count = count_words(&clean_markdown);
        let citation_pill = format!("[🌐 {domain} — {title}]");

        ReaderModeResult {
            url: url.to_owned(),
            domain,
            title,
            content_markdown: clean_markdown,
            word_count,
            citation_pill,
        }
    }
}

/// Structured outcome of Reader Mode extraction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReaderModeResult {
    /// Source URL.
    pub url: String,
    /// Extracted host domain name.
    pub domain: String,
    /// Extracted page title.
    pub title: String,
    /// Clean GitHub-Flavored Markdown text.
    pub content_markdown: String,
    /// Estimated word count.
    pub word_count: usize,
    /// Interactive chat citation pill representation.
    pub citation_pill: String,
}

/// Arguments for the `web_fetch` / `wget` tool (`L84.A.6`: LAN access is strictly operator config, never a model argument).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct WebFetchArgs {
    /// Target URL to fetch.
    pub url: String,
    /// If true, returns the raw body instead of parsed Reader Mode Markdown.
    #[serde(default)]
    pub raw: bool,
    /// If true, saves the extracted document into the project workspace.
    #[serde(default)]
    pub save_to_workspace: bool,
    /// Optional filename when saving into the project workspace.
    #[serde(default)]
    pub output_filename: Option<String>,
    /// Optional maximum response size in bytes.
    #[serde(default)]
    pub max_bytes: Option<usize>,
}

/// Output payload from `web_fetch` / `wget` tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebFetchResult {
    /// Fetched URL.
    pub url: String,
    /// Host domain.
    pub domain: String,
    /// Article / page title.
    pub title: String,
    /// Clean Markdown or raw content.
    pub content: String,
    /// Word count of extracted content.
    pub word_count: usize,
    /// Response size in bytes.
    pub bytes_fetched: usize,
    /// Path where the file was saved in the workspace, if requested.
    pub saved_path: Option<String>,
    /// Chat citation pill string.
    pub citation_pill: String,
}

/// Production SSRF-safe web fetcher tool (`web_fetch` / `wget`).
#[derive(Debug, Clone)]
pub struct WebFetchTool {
    spec: ToolSpec,
    workspace_root: Option<PathBuf>,
    allow_loopback: bool,
    allow_lan_default: bool,
    max_bytes_limit: usize,
    allowlist: super::HostAllowlist,
    surrogate_vault: Option<llm_tool::SurrogateVault>,
    surrogate_host_bindings: Option<crate::tool_outcome::SurrogateHostBindings>,
    execution_mode: flm_config::SessionExecutionMode,
}

impl WebFetchTool {
    /// Creates a new `WebFetchTool` with standard secure defaults.
    #[must_use]
    pub fn new() -> Self {
        let spec =
            ToolSpec::for_rust_tool::<Self>(crate::prompts::render_tool_web_fetch_description());

        Self {
            spec,
            workspace_root: None,
            allow_loopback: false,
            allow_lan_default: false,
            max_bytes_limit: MAX_WGET_BYTES_LIMIT,
            allowlist: super::HostAllowlist::default(),
            surrogate_vault: None,
            surrogate_host_bindings: None,
            execution_mode: flm_config::SessionExecutionMode::Standard,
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

    /// Configures the active [`flm_config::SessionExecutionMode`] (`Anonymous`/`PlanReadOnly` block `save_to_workspace`).
    #[must_use]
    pub const fn with_execution_mode(mut self, mode: flm_config::SessionExecutionMode) -> Self {
        self.execution_mode = mode;
        self
    }

    /// Sets the workspace root directory for saving downloaded articles.
    #[must_use]
    pub fn with_workspace_root(mut self, root: impl Into<PathBuf>) -> Self {
        self.workspace_root = Some(root.into());
        self
    }

    /// Configures whether loopback addresses (`127.0.0.1`, `localhost`, `::1`) are permitted.
    #[must_use]
    pub const fn with_allow_loopback(mut self, allow: bool) -> Self {
        self.allow_loopback = allow;
        self
    }

    /// Configures default LAN access permission.
    #[must_use]
    pub const fn with_lan_access(mut self, allow: bool) -> Self {
        self.allow_lan_default = allow;
        self
    }

    /// Configures the [`super::HostAllowlist`] (including `blocked_domains` enforcement, `L85.B.6`).
    #[must_use]
    pub fn with_allowlist(mut self, allowlist: super::HostAllowlist) -> Self {
        self.allowlist = allowlist;
        self
    }

    /// Configures `WebFetchTool` directly from [`flm_config::NetworkConfig`], enforcing `blocked_domains` (`L85.B.6`).
    #[must_use]
    pub fn with_network_config(mut self, net: &flm_config::NetworkConfig) -> Self {
        self.allow_lan_default = net.allow_lan_access;
        self.allow_loopback = super::network_config_explicitly_allows_loopback(net);
        self.allowlist = super::HostAllowlist::from_network_config(net);
        self
    }

    /// Returns the configured [`super::HostAllowlist`].
    #[must_use]
    pub const fn allowlist(&self) -> &super::HostAllowlist {
        &self.allowlist
    }
}

impl Default for WebFetchTool {
    fn default() -> Self {
        Self::new()
    }
}

impl Tool for WebFetchTool {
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
            let parsed_args: WebFetchArgs =
                serde_json::from_value(args.clone()).map_err(|err| ToolError::InvalidArgs {
                    name: self.spec.name.clone(),
                    reason: format!("invalid web_fetch arguments: {err}"),
                })?;

            let max_bytes = parsed_args
                .max_bytes
                .unwrap_or(DEFAULT_WGET_MAX_BYTES)
                .min(self.max_bytes_limit);

            let initial_parsed = ParsedUrl::parse_for_tool(&parsed_args.url, &self.spec.name)?;
            crate::tool_outcome::verify_surrogates_allowed_for_host(
                &self.spec.name,
                &parsed_args.url,
                &initial_parsed.host,
                &self.allowlist,
                self.allow_loopback,
                self.surrogate_host_bindings.as_ref(),
            )?;
            let resolved_url = crate::tool_outcome::resolve_ambient_surrogates_in_str(
                &self.spec.name,
                &parsed_args.url,
                self.surrogate_vault.as_ref(),
            )?;
            let active_vault = self
                .surrogate_vault
                .clone()
                .or_else(crate::tool_outcome::current_surrogate_vault);

            let allow_lan = self.allow_lan_default;
            let (body_str, final_url) = fetch_url_ssrf_safe(
                &resolved_url,
                max_bytes,
                self.allow_loopback,
                allow_lan,
                &self.allowlist,
                &self.spec.name,
            )
            .await?;

            let domain = extract_domain_from_url(&final_url);

            let (content, title, word_count, citation_pill) = if parsed_args.raw {
                let title = format!("Raw dataset from {domain}");
                let words = count_words(&body_str);
                let pill = format!("[🌐 {domain} — {title}]");
                (body_str.clone(), title, words, pill)
            } else {
                let reader = ReaderModeExtractor::extract(&body_str, &final_url);
                (
                    reader.content_markdown,
                    reader.title,
                    reader.word_count,
                    reader.citation_pill,
                )
            };

            let saved_path = if parsed_args.save_to_workspace {
                Some(
                    save_content_to_workspace(
                        self.workspace_root.as_deref(),
                        self.execution_mode,
                        &title,
                        &domain,
                        &content,
                        parsed_args.output_filename.as_deref(),
                        &self.spec.name,
                    )
                    .await?,
                )
            } else {
                None
            };

            let result = WebFetchResult {
                url: final_url,
                domain,
                title,
                content,
                word_count,
                bytes_fetched: body_str.len(),
                saved_path,
                citation_pill,
            };

            let mut response_val =
                serde_json::to_value(&result).map_err(|err| ToolError::ExecutionFailed {
                    name: self.spec.name.clone(),
                    message: format!("failed to serialize web_fetch result: {err}"),
                })?;
            crate::tool_outcome::redact_json_with_surrogate_vault(
                active_vault.as_ref(),
                &mut response_val,
            );
            Ok(response_val)
        })
    }
}

crate::impl_rust_tool_for!(
    WebFetchTool,
    TOOL_NAME_WEB_FETCH,
    WebFetchArgs,
    crate::prompts::render_tool_web_fetch_description()
);

async fn fetch_url_ssrf_safe(
    raw_url: &str,
    max_bytes: usize,
    allow_loopback: bool,
    allow_lan: bool,
    allowlist: &super::HostAllowlist,
    tool_name: &ToolName,
) -> Result<(String, String), ToolError> {
    let mut current_url = raw_url.to_owned();
    let mut redirects = 0;
    let mut saw_https = false;

    loop {
        if redirects > DEFAULT_MAX_REDIRECTS {
            return Err(ToolError::ExecutionFailed {
                name: tool_name.clone(),
                message: format!("exceeded maximum redirect limit of {DEFAULT_MAX_REDIRECTS}"),
            });
        }

        let parsed = ParsedUrl::parse(&current_url).map_err(|err| ToolError::InvalidArgs {
            name: tool_name.clone(),
            reason: format!("invalid target URL '{current_url}': {err}"),
        })?;

        if saw_https && parsed.scheme == super::SCHEME_HTTP {
            return Err(ToolError::PermissionDenied {
                name: tool_name.clone(),
                permission: Permission::Network,
                reason: "HTTPS-to-HTTP protocol downgrade redirect is forbidden".to_owned(),
            });
        }
        saw_https |= parsed.scheme == super::SCHEME_HTTPS;

        if !allowlist.is_allowed(&parsed.host) {
            return Err(ToolError::PermissionDenied {
                name: tool_name.clone(),
                permission: Permission::Network,
                reason: format!(
                    "target hostname '{}' is blocked by HostAllowlist / blocked_domains policy",
                    parsed.host
                ),
            });
        }

        // Servers the sandbox itself started (`http.server`, `webview_inspect` `serve`) are
        // reachable on loopback for the first hop only, so redirects cannot reach other local
        // services; any other loopback target still needs the explicit `allow_loopback` opt-in.
        let is_own_sandbox_server = redirects == 0
            && crate::tools::python_requests::is_exempt_embedded_loopback_url(&current_url, None);
        let hop_allow_loopback = (allow_loopback || is_own_sandbox_server) && redirects == 0;
        let hop_allow_lan = allow_lan && redirects == 0;
        let lower_host = parsed.host.trim_end_matches('.').to_ascii_lowercase();
        let is_loopback_host = lower_host == "localhost"
            || lower_host.ends_with(".localhost")
            || super::ssrf::parse_ip_or_numeric_host(&parsed.host)
                .is_some_and(|ip| ip.is_loopback());
        if (!hop_allow_loopback || !is_loopback_host) && is_ssrf_blocked_hostname(&parsed.host) {
            return Err(ToolError::PermissionDenied {
                name: tool_name.clone(),
                permission: Permission::Network,
                reason: format!(
                    "target hostname '{}' is blocked by SSRF policy",
                    parsed.host
                ),
            });
        }

        let resolved_ips = resolve_and_verify_ips(
            &parsed.host,
            parsed.port,
            hop_allow_loopback,
            hop_allow_lan,
            tool_name,
        )
        .await?;
        let (status, headers, body_str) =
            execute_single_http_get(&parsed, &resolved_ips, max_bytes, tool_name).await?;

        if client::is_redirect_status(status) {
            let Some(loc) = headers.get(client::HEADER_LOCATION) else {
                return Err(ToolError::ExecutionFailed {
                    name: tool_name.clone(),
                    message: format!("HTTP {status} redirect missing Location header"),
                });
            };
            current_url = super::resolve_redirect_url(&parsed, loc)?;
            redirects += 1;
            continue;
        }

        if status >= 400 {
            return Err(ToolError::ExecutionFailed {
                name: tool_name.clone(),
                message: format!("HTTP request failed with status code {status}"),
            });
        }

        return Ok((body_str, current_url));
    }
}

async fn resolve_and_verify_ips(
    host: &str,
    port: u16,
    allow_loopback: bool,
    allow_lan: bool,
    tool_name: &ToolName,
) -> Result<Vec<IpAddr>, ToolError> {
    if let Some(ip) = super::ssrf::parse_ip_or_numeric_host(host) {
        if is_ssrf_blocked_ip_ext(&ip, allow_loopback, allow_lan) {
            return Err(ToolError::PermissionDenied {
                name: tool_name.clone(),
                permission: Permission::Network,
                reason: format!("target IP address '{ip}' is blocked by SSRF policy"),
            });
        }
        return Ok(vec![ip]);
    }

    let addrs_iter = tokio::time::timeout(
        DEFAULT_CONNECT_TIMEOUT,
        tokio::net::lookup_host((host, port)),
    )
    .await
    .map_err(|_elapsed| ToolError::Timeout {
        name: tool_name.clone(),
        timeout_ms: DEFAULT_CONNECT_TIMEOUT.as_secs().saturating_mul(1_000),
    })?
    .map_err(|err| ToolError::Unavailable {
        name: tool_name.clone(),
        detail: format!("DNS resolution failed for '{host}:{port}': {err}"),
    })?;

    let mut allowed_ips = Vec::new();
    for socket_addr in addrs_iter {
        let ip = socket_addr.ip();
        if is_ssrf_blocked_ip_ext(&ip, allow_loopback, allow_lan) {
            return Err(ToolError::PermissionDenied {
                name: tool_name.clone(),
                permission: Permission::Network,
                reason: format!("DNS for host '{host}' resolved to blocked SSRF address '{ip}'"),
            });
        }
        allowed_ips.push(ip);
    }

    if allowed_ips.is_empty() {
        return Err(ToolError::Unavailable {
            name: tool_name.clone(),
            detail: format!("no valid IP addresses resolved for '{host}'"),
        });
    }
    Ok(allowed_ips)
}

async fn execute_single_http_get(
    parsed: &ParsedUrl,
    resolved_ips: &[IpAddr],
    max_bytes: usize,
    tool_name: &ToolName,
) -> Result<(u16, HashMap<String, String>, String), ToolError> {
    let socket_targets: Vec<SocketAddr> = resolved_ips
        .iter()
        .map(|&ip| SocketAddr::new(ip, parsed.port))
        .collect();
    let mut stream =
        client::connect_stream_any(&socket_targets, parsed, tool_name, DEFAULT_CONNECT_TIMEOUT)
            .await?;

    let read_timeout_ms = DEFAULT_READ_TIMEOUT.as_secs().saturating_mul(1_000);
    tokio::time::timeout(
        DEFAULT_READ_TIMEOUT,
        client::send_request(&mut stream, parsed, None),
    )
    .await
    .map_err(|_elapsed| ToolError::Timeout {
        name: tool_name.clone(),
        timeout_ms: read_timeout_ms,
    })??;
    let (status, _text, headers, initial_bytes) =
        tokio::time::timeout(DEFAULT_READ_TIMEOUT, client::read_headers(&mut stream))
            .await
            .map_err(|_elapsed| ToolError::Timeout {
                name: tool_name.clone(),
                timeout_ms: read_timeout_ms,
            })??;

    if client::is_redirect_status(status) {
        return Ok((status, headers, String::new()));
    }

    let (body_text, _bytes_read, _truncated) = tokio::time::timeout(
        DEFAULT_READ_TIMEOUT,
        client::read_body(&mut stream, initial_bytes, &headers, max_bytes),
    )
    .await
    .map_err(|_elapsed| ToolError::Timeout {
        name: tool_name.clone(),
        timeout_ms: read_timeout_ms,
    })??;

    Ok((status, headers, body_text))
}

async fn save_content_to_workspace(
    workspace_root: Option<&Path>,
    execution_mode: flm_config::SessionExecutionMode,
    title: &str,
    domain: &str,
    content: &str,
    custom_filename: Option<&str>,
    tool_name: &ToolName,
) -> Result<String, ToolError> {
    if matches!(
        execution_mode,
        flm_config::SessionExecutionMode::Anonymous
            | flm_config::SessionExecutionMode::PlanReadOnly
    ) {
        return Err(ToolError::PermissionDenied {
            name: tool_name.clone(),
            permission: Permission::WriteLocal,
            reason: format!(
                "web_fetch save_to_workspace is forbidden in {execution_mode:?} execution mode"
            ),
        });
    }

    let root = workspace_root
        .map(Path::to_path_buf)
        .or_else(|| {
            crate::tool_outcome::current_tool_ctx().map(|ctx| ctx.workspace.root().to_path_buf())
        })
        .ok_or_else(|| ToolError::ExecutionFailed {
            name: tool_name.clone(),
            message: "cannot save to workspace: no workspace root directory configured".to_owned(),
        })?;

    if let Some(custom) = custom_filename {
        let trimmed = custom.trim();
        if trimmed.contains('\0')
            || Path::new(trimmed)
                .components()
                .any(|c| matches!(c, std::path::Component::ParentDir))
        {
            return Err(ToolError::PermissionDenied {
                name: tool_name.clone(),
                permission: Permission::WriteLocal,
                reason: format!("path traversal or NUL byte is forbidden in '{trimmed}'"),
            });
        }
        if crate::tools::fs::is_secret_file_path(Path::new(trimmed))
            || crate::tools::fs::is_ferrislm_path(trimmed)
        {
            return Err(crate::tools::fs::secret_file_access_denied(
                tool_name,
                Permission::WriteLocal,
            ));
        }
    }

    let filename = if let Some(custom) = custom_filename {
        sanitize_filename(custom)
    } else {
        let base_slug = sanitize_filename(title);
        let slug = if base_slug.is_empty() {
            domain.replace('.', "_")
        } else {
            base_slug
        };
        format!("{slug}.md")
    };

    if filename.is_empty() {
        return Err(ToolError::InvalidArgs {
            name: tool_name.clone(),
            reason: "invalid or empty target filename".to_owned(),
        });
    }

    if crate::tools::fs::is_secret_file_path(Path::new(&filename))
        || crate::tools::fs::is_ferrislm_path(&filename)
    {
        return Err(crate::tools::fs::secret_file_access_denied(
            tool_name,
            Permission::WriteLocal,
        ));
    }

    tokio::fs::create_dir_all(&root)
        .await
        .map_err(|err| ToolError::ExecutionFailed {
            name: tool_name.clone(),
            message: format!("failed to create workspace directory: {err}"),
        })?;

    let canonical_root =
        tokio::fs::canonicalize(&root)
            .await
            .map_err(|err| ToolError::ExecutionFailed {
                name: tool_name.clone(),
                message: format!("failed to canonicalize workspace root: {err}"),
            })?;

    let target_path = flm_config::security::resolve_sandboxed_path(&canonical_root, &filename)
        .map_err(|err| ToolError::PermissionDenied {
            name: tool_name.clone(),
            permission: Permission::WriteLocal,
            reason: format!("target path '{filename}' rejected by workspace sandbox: {err}"),
        })?;

    if crate::tools::fs::is_protected_config_resolved_path(&target_path, &canonical_root)
        || crate::tools::fs::is_secret_file_path(&target_path)
    {
        return Err(crate::tools::fs::secret_file_access_denied(
            tool_name,
            Permission::WriteLocal,
        ));
    }

    crate::tools::fs::perform_atomic_write_bytes(
        tool_name,
        &target_path,
        content.as_bytes(),
        &filename,
    )?;

    Ok(target_path.to_string_lossy().to_string())
}

fn extract_domain_from_url(url: &str) -> String {
    if let Some((_scheme, rest)) = url.split_once("://") {
        let host_part = rest.split(['/', '?', '#', ':']).next().unwrap_or("");
        if !host_part.is_empty() {
            return host_part.to_ascii_lowercase();
        }
    }
    "web".to_owned()
}

fn extract_html_title(html: &str, default_domain: &str) -> String {
    let lower = html.to_ascii_lowercase();
    if let Some((start_idx, tag_end)) = lower.find("<title").and_then(|start| {
        html.get(start..)
            .and_then(|s| s.find('>'))
            .map(|end| (start, end))
    }) {
        let after_tag = &html[start_idx + tag_end + 1..];
        if let Some(close_idx) = after_tag.to_ascii_lowercase().find("</title>") {
            let title_text = &after_tag[..close_idx];
            let decoded = decode_html_entities(title_text).trim().to_owned();
            if !decoded.is_empty() {
                return decoded;
            }
        }
    }

    if let Some((start_idx, tag_end)) = lower.find("<h1").and_then(|start| {
        html.get(start..)
            .and_then(|s| s.find('>'))
            .map(|end| (start, end))
    }) {
        let after_tag = &html[start_idx + tag_end + 1..];
        if let Some(close_idx) = after_tag.to_ascii_lowercase().find("</h1>") {
            let raw_h1 = strip_tags(&after_tag[..close_idx]);
            let decoded = decode_html_entities(raw_h1.trim());
            if !decoded.is_empty() {
                return decoded;
            }
        }
    }

    format!("Article from {default_domain}")
}

struct NoiseTagPattern {
    open: &'static str,
    close: &'static str,
}

const fn noise_tag(open: &'static str, close: &'static str) -> NoiseTagPattern {
    NoiseTagPattern { open, close }
}

const NOISE_TAG_PATTERNS: &[NoiseTagPattern] = &[
    noise_tag("<script", "</script>"),
    noise_tag("<style", "</style>"),
    noise_tag("<nav", "</nav>"),
    noise_tag("<header", "</header>"),
    noise_tag("<footer", "</footer>"),
    noise_tag("<aside", "</aside>"),
    noise_tag("<form", "</form>"),
    noise_tag("<noscript", "</noscript>"),
    noise_tag("<svg", "</svg>"),
    noise_tag("<iframe", "</iframe>"),
    noise_tag("<object", "</object>"),
    noise_tag("<embed", "</embed>"),
    noise_tag("<template", "</template>"),
    noise_tag("<canvas", "</canvas>"),
];

const fn is_html_tag_name_boundary(byte: Option<u8>) -> bool {
    matches!(
        byte,
        None | Some(b'>' | b'/' | b' ' | b'\t' | b'\n' | b'\r')
    )
}

fn strip_noise_elements(html: &str) -> String {
    let lower = html.to_ascii_lowercase();
    let mut out = String::with_capacity(html.len());
    let bytes = html.as_bytes();
    let mut idx = 0;

    while idx < html.len() {
        if bytes.get(idx) != Some(&b'<') {
            if let Some(offset) = html.get(idx..).and_then(|s| s.find('<')) {
                if let Some(chunk) = html.get(idx..idx + offset) {
                    out.push_str(chunk);
                }
                idx += offset;
            } else {
                if let Some(rest) = html.get(idx..) {
                    out.push_str(rest);
                }
                break;
            }
            continue;
        }

        if html[idx..].starts_with("<!--") {
            if let Some(comment_end) = html[idx..].find("-->") {
                idx += comment_end + 3;
                continue;
            }
            break;
        }

        let mut skipped = false;
        let lower_rest = &lower[idx..];
        for pat in NOISE_TAG_PATTERNS {
            if lower_rest.starts_with(pat.open)
                && is_html_tag_name_boundary(lower_rest.as_bytes().get(pat.open.len()).copied())
            {
                if let Some(end_tag) = lower_rest.find(pat.close) {
                    idx += end_tag + pat.close.len();
                    skipped = true;
                    break;
                } else if let Some(self_close) = html[idx..].find('>') {
                    idx += self_close + 1;
                    skipped = true;
                    break;
                }
            }
        }
        if skipped {
            continue;
        }

        if !lower_rest.starts_with("</")
            && let Some(tag_end) = html[idx..].find('>')
        {
            let tag_str = &lower[idx..=idx + tag_end];
            let is_hidden = tag_str.contains("display:none")
                || tag_str.contains("display: none")
                || tag_str.contains("visibility:hidden")
                || tag_str.contains("visibility: hidden")
                || tag_str.contains("font-size:0")
                || tag_str.contains("font-size: 0")
                || tag_str.contains("opacity:0")
                || tag_str.contains("opacity: 0")
                || tag_str.contains("text-indent:-")
                || tag_str.contains("left:-999")
                || tag_str.contains("top:-999")
                || tag_str.contains(" hidden>")
                || tag_str.contains(" hidden ")
                || tag_str.contains(" hidden=")
                || tag_str.contains("aria-hidden=\"true\"")
                || tag_str.contains("aria-hidden='true'");

            if is_hidden {
                let tag_name = tag_str[1..]
                    .split([' ', '>', '/'])
                    .next()
                    .unwrap_or("")
                    .trim();
                if !tag_name.is_empty() {
                    let close_pat = format!("</{tag_name}>");
                    if let Some(close_idx) = lower_rest.find(&close_pat) {
                        idx += close_idx + close_pat.len();
                        continue;
                    }
                }
                idx += tag_end + 1;
                continue;
            }
        }

        out.push('<');
        idx += 1;
    }

    out
}

fn convert_html_nodes_to_markdown(html: &str) -> String {
    let mut out = String::with_capacity(html.len());
    let mut cursor = 0;
    let bytes = html.as_bytes();

    while cursor < html.len() {
        if bytes.get(cursor) == Some(&b'<') {
            if let Some(tag_end_offset) = html.get(cursor..).and_then(|s| s.find('>')) {
                if let Some(tag_content) = html.get(cursor + 1..cursor + tag_end_offset) {
                    handle_html_tag(tag_content, &mut out);
                }
                cursor += tag_end_offset + 1;
                continue;
            }
            if let Some(rest) = html.get(cursor..) {
                out.push_str(&decode_html_entities(rest));
            }
            break;
        }

        let Some(rest) = html.get(cursor..) else {
            break;
        };
        let next_tag = rest.find('<').unwrap_or(rest.len());
        if next_tag == 0 {
            break;
        }
        if let Some(text_chunk) = rest.get(..next_tag) {
            out.push_str(&decode_html_entities(text_chunk));
        }
        cursor += next_tag;
    }

    out
}

fn handle_html_tag(tag: &str, out: &mut String) {
    let clean = tag.trim().to_ascii_lowercase();
    let (is_close, rest) = match clean.strip_prefix('/') {
        Some(r) => (true, r.trim_start()),
        None => (false, clean.as_str()),
    };
    let name = rest
        .split(|c: char| c.is_ascii_whitespace() || c == '/')
        .next()
        .unwrap_or("");
    match (is_close, name) {
        (false, "h1") => out.push_str("\n\n# "),
        (false, "h2") => out.push_str("\n\n## "),
        (false, "h3") => out.push_str("\n\n### "),
        (false, "h4") => out.push_str("\n\n#### "),
        (false, "h5") => out.push_str("\n\n##### "),
        (false, "h6") => out.push_str("\n\n###### "),
        (true, "h1" | "h2" | "h3" | "h4" | "h5" | "h6") | (false, "br" | "hr") => out.push('\n'),
        (false, "p") => out.push_str("\n\n"),
        (false, "li") => out.push_str("\n- "),
        (false, "blockquote") => out.push_str("\n> "),
        (false, "pre" | "code") => out.push_str(" `"),
        (true, "pre" | "code") => out.push_str("` "),
        (_, "strong" | "b") => out.push_str("**"),
        (_, "em" | "i") => out.push('*'),
        _ => {}
    }
}

fn strip_tags(html: &str) -> String {
    let mut out = String::new();
    let mut in_tag = false;
    for ch in html.chars() {
        if ch == '<' {
            in_tag = true;
        } else if ch == '>' {
            in_tag = false;
        } else if !in_tag {
            out.push(ch);
        }
    }
    out
}

fn decode_html_entities(text: &str) -> String {
    text.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
        .replace("&nbsp;", " ")
        .replace("&mdash;", "—")
        .replace("&ndash;", "–")
        .replace("&hellip;", "…")
        .replace("&copy;", "©")
        .replace("&reg;", "®")
        .replace("&trade;", "™")
        .replace("&#169;", "©")
        .replace("&#8212;", "—")
        .replace("&#8211;", "–")
        .replace("&#8216;", "‘")
        .replace("&#8217;", "’")
        .replace("&#8220;", "“")
        .replace("&#8221;", "”")
}

fn cleanup_markdown_spacing(md: &str) -> String {
    let mut lines = Vec::new();
    let mut empty_count = 0;

    for line in md.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            empty_count += 1;
            if empty_count <= 2 {
                lines.push("");
            }
        } else {
            empty_count = 0;
            lines.push(trimmed);
        }
    }

    lines.join("\n").trim().to_owned()
}

fn count_words(text: &str) -> usize {
    text.split_whitespace().count()
}

fn sanitize_filename(name: &str) -> String {
    let trimmed = name.trim();
    if trimmed.is_empty()
        || trimmed == "."
        || trimmed == ".."
        || trimmed.starts_with('.')
        || trimmed.contains("..")
    {
        return String::new();
    }
    let cleaned = trimmed
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '-' || c == '_' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect::<String>()
        .trim_matches(|c| c == '_' || c == '.')
        .to_ascii_lowercase();
    if cleaned.is_empty()
        || cleaned == "."
        || cleaned == ".."
        || cleaned.starts_with('.')
        || cleaned.contains("..")
    {
        String::new()
    } else {
        cleaned
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_convert_html_unclosed_lt_terminates_and_strip_noise_preserves_content() {
        assert_eq!(
            convert_html_nodes_to_markdown("hello < unclosed"),
            "hello < unclosed"
        );
        assert_eq!(convert_html_nodes_to_markdown("<"), "<");
        assert_eq!(
            convert_html_nodes_to_markdown("<p>ok</p> trailing <"),
            "\n\nok trailing <"
        );

        let cleaned = strip_noise_elements(
            "before<script>evil()</script><p>mid</p><!-- c --><style>x</style>after",
        );
        assert_eq!(cleaned, "before<p>mid</p>after");
    }

    #[test]
    fn test_sanitize_filename_preserves_extension_and_rejects_dot_dot_and_secrets() {
        assert_eq!(sanitize_filename("article.md"), "article.md");
        assert_eq!(sanitize_filename("Report_v1.2.JSON"), "report_v1.2.json");
        assert_eq!(sanitize_filename("."), "");
        assert_eq!(sanitize_filename(".."), "");
        assert_eq!(sanitize_filename("../secret.txt"), "");
        assert_eq!(sanitize_filename(".env"), "");
        assert_eq!(sanitize_filename("foo..bar.md"), "");
    }

    #[tokio::test]
    async fn test_save_content_to_workspace_rejects_secret_files_and_preserves_dot_extension() {
        let dir = tempfile::tempdir().expect("tempdir");
        let tool_name = ToolName::new(TOOL_NAME_WEB_FETCH);

        let secret_err = save_content_to_workspace(
            Some(dir.path()),
            flm_config::SessionExecutionMode::Standard,
            "Title",
            "example.com",
            "body",
            Some("secrets.toml"),
            &tool_name,
        )
        .await
        .expect_err("writing secrets.toml must be denied");
        assert!(matches!(secret_err, ToolError::PermissionDenied { .. }));

        let traversal_err = save_content_to_workspace(
            Some(dir.path()),
            flm_config::SessionExecutionMode::Standard,
            "Title",
            "example.com",
            "body",
            Some(".."),
            &tool_name,
        )
        .await
        .expect_err("writing '..' must be rejected");
        assert!(matches!(
            traversal_err,
            ToolError::InvalidArgs { .. } | ToolError::PermissionDenied { .. }
        ));

        let saved = save_content_to_workspace(
            Some(dir.path()),
            flm_config::SessionExecutionMode::Standard,
            "Title",
            "example.com",
            "# Hello",
            Some("article.md"),
            &tool_name,
        )
        .await
        .expect("saving article.md succeeds");
        assert!(
            saved.ends_with("article.md"),
            "expected saved path ending with article.md, got {saved}"
        );
    }
}
