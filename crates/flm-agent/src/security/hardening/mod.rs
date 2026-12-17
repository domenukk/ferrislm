//! Tool-execution hardening and validation.
//!
//! Provides schema pre-validation prior to invocation, per-call timeout enforcement,
//! output payload truncation with explicit markers, bounded concurrency execution,
//! and stable error formatting for observations.

use std::{fmt::Write as _, sync::Arc, time::Duration};

use serde::{Deserialize, Serialize};
use tokio::sync::Semaphore;

use crate::{
    parser::{ParsedToolCall, TAG_TOOL_RESPONSE_END, TAG_TOOL_RESPONSE_START},
    permission::Permission,
    policy::Decision,
    provenance::Provenance,
    registry::ToolRegistry,
    tool::{MAX_PARALLEL_TOOL_CALLS, TOOL_ARGS_MAX_BYTES, TOOL_RESULT_MAX_BYTES, ToolError},
    types::{ConversationId, ToolCallId, ToolName},
};

pub mod observation_store;
pub use observation_store::{
    ByteProvenanceRegistry, MCP_PROVENANCE_URL_PREFIX, PlanCapabilitySet, SpillDisposition,
    global_byte_provenance_registry, is_untrusted_mcp_provenance,
    load_bytes_and_provenance_in_scope, record_with_spill_disposition,
    truncate_tool_result_with_disposition, untrusted_mcp_provenance,
};

/// Prefix marker appended when tool output is truncated.
pub const TRUNCATION_MARKER_PREFIX: &str = "\n[truncated ";

/// Suffix marker appended when tool output is truncated.
pub const TRUNCATION_MARKER_SUFFIX: &str = " bytes]";

/// Extra string capacity reserved for truncation marker formatting (32).
pub const TRUNCATION_MARKER_EXTRA_CAPACITY: usize = 32;

/// Denial reason string when security policy rejects execution.
pub const REASON_POLICY_DENIED: &str = "execution denied by security policy";

/// Denial reason string when execution requires user authorization that was not granted.
pub const REASON_USER_AUTH_REQUIRED: &str = "execution requires explicit user authorization";

/// Truncates a string to at most `max_bytes` (plus the truncation marker), respecting UTF-8
/// character boundaries.
///
/// For windows `>= 64` bytes, strips the middle while preserving both the head and tail
/// (`<N bytes omitted>`) alongside `[truncated N bytes]`.
#[must_use]
pub fn truncate_tool_result(s: &str, max_bytes: usize) -> (String, bool, usize) {
    if s.len() <= max_bytes {
        return (s.to_owned(), false, 0);
    }

    if max_bytes >= 64 {
        let usable_budget = if max_bytes >= 256 {
            max_bytes.saturating_sub(TRUNCATION_MARKER_EXTRA_CAPACITY * 2)
        } else {
            max_bytes
        };
        let head_budget = (usable_budget * 3).div_euclid(5);
        let tail_budget = usable_budget.saturating_sub(head_budget);

        let mut head_end = head_budget;
        while head_end > 0 && !s.is_char_boundary(head_end) {
            head_end = head_end.saturating_sub(1);
        }

        let mut tail_start = s.len().saturating_sub(tail_budget);
        while tail_start < s.len() && !s.is_char_boundary(tail_start) {
            tail_start = tail_start.saturating_add(1);
        }

        if head_end < tail_start {
            let truncated_bytes = tail_start.saturating_sub(head_end);
            let mut truncated_text = String::with_capacity(
                max_bytes.saturating_add(TRUNCATION_MARKER_EXTRA_CAPACITY * 2),
            );
            if let Some(prefix) = s.get(..head_end) {
                truncated_text.push_str(prefix);
            }
            let bytes_str = truncated_bytes.to_string();
            truncated_text.push_str("\n... <");
            truncated_text.push_str(&bytes_str);
            truncated_text.push_str(
                " bytes omitted; use read_observation(ref=..., pattern=...) to grep or inspect> ...",
            );
            truncated_text.push_str(TRUNCATION_MARKER_PREFIX);
            truncated_text.push_str(&bytes_str);
            truncated_text.push_str(TRUNCATION_MARKER_SUFFIX);
            truncated_text.push('\n');
            if let Some(suffix) = s.get(tail_start..) {
                truncated_text.push_str(suffix);
            }
            return (truncated_text, true, truncated_bytes);
        }
    }

    let mut boundary = max_bytes;
    while boundary > 0 && !s.is_char_boundary(boundary) {
        boundary = boundary.saturating_sub(1);
    }

    let truncated_bytes = s.len().saturating_sub(boundary);
    let mut truncated_text =
        String::with_capacity(boundary.saturating_add(TRUNCATION_MARKER_EXTRA_CAPACITY));
    if let Some(prefix) = s.get(..boundary) {
        truncated_text.push_str(prefix);
    }
    truncated_text.push_str(TRUNCATION_MARKER_PREFIX);
    if let Err(e) = write!(truncated_text, "{truncated_bytes}") {
        tracing::error!("failed to format truncated bytes: {e}");
    }
    truncated_text.push_str(TRUNCATION_MARKER_SUFFIX);

    (truncated_text, true, truncated_bytes)
}

/// Formats a [`ToolError`] into a stable JSON observation with injection delimiters neutralized.
#[must_use]
pub fn format_tool_error(err: &ToolError) -> String {
    let mut err_resp = err.to_error_response();
    if let std::borrow::Cow::Owned(clean) =
        crate::quarantine::neutralize_delimiter_rules_cow(&err_resp.message)
    {
        err_resp.message = clean;
    }
    serde_json::to_string(&err_resp).unwrap_or_else(|ser_err| {
        tracing::warn!("failed to serialize tool error to json: {ser_err}");
        let safe_msg = md_tmpl::escape_json_str(&err_resp.message);
        format!(
            r#"{{"code":"{}","message":"{}","retryable":{}}}"#,
            err_resp.code, safe_msg, err_resp.retryable
        )
    })
}

pub use crate::quarantine::{
    TAG_COMPACTED_UNTRUSTED_SUMMARY_CLOSE, TAG_COMPACTED_UNTRUSTED_SUMMARY_OPEN,
    TAG_PRESERVED_ACTIVE_SKILLS_CLOSE, TAG_PRESERVED_ACTIVE_SKILLS_OPEN,
    TAG_PRESERVED_BOOKMARKS_CLOSE, TAG_PRESERVED_BOOKMARKS_OPEN, TAG_PRESERVED_USER_PROMPTS_CLOSE,
    TAG_PRESERVED_USER_PROMPTS_OPEN, TAG_PRESERVED_WORKSPACE_FILES_CLOSE,
    TAG_PRESERVED_WORKSPACE_FILES_OPEN, TAG_PROJECT_CONTEXT_CLOSE, TAG_PROJECT_CONTEXT_OPEN,
    TAG_TRAJECTORY_CONTEXT_CLOSE, TAG_TRAJECTORY_CONTEXT_OPEN, UNTRUSTED_QUARANTINE_CLOSE_TAG,
    UNTRUSTED_QUARANTINE_OPEN_TAG, has_invisible_chars, quarantine_output_idempotent,
    sanitize_outbound_reply, strip_invisible, strip_invisible_str,
};

/// Returns `true` if the string contains `ChatML`, role headers, tool-calling special delimiters,
/// or FLM structural frame tags ([`crate::quarantine::contains_unneutralized_delimiters`]).
#[must_use]
pub fn has_injection_delimiters(raw: &str) -> bool {
    crate::quarantine::contains_unneutralized_delimiters(raw)
}

/// Neutralizes `ChatML`, role headers, quarantine tags, and tool-calling delimiters in a single
/// two-stage pass via [`crate::quarantine::neutralize_delimiter_rules`].
#[must_use]
pub fn neutralize_chatml_delimiters(raw: &str) -> String {
    crate::quarantine::neutralize_delimiter_rules(raw)
}

/// Wraps untrusted tool output in the `<untrusted_tool_output>` quarantine frame using
/// [`crate::prompts::quarantine_untrusted_via_md_tmpl`].
#[must_use]
pub fn quarantine_untrusted_tool_output(raw: &str) -> String {
    if is_quarantined(raw) {
        return raw.to_owned();
    }
    let inner_body =
        crate::quarantine::strip_outer_quarantine_tags(raw).map_or(raw, |(_, _, body)| body);
    let stripped = strip_invisible_str(inner_body);
    crate::prompts::quarantine_untrusted_via_md_tmpl(stripped.as_ref())
}

/// Sanitizes untrusted project instruction text (`AGENTS.md`, `CLAUDE.md`, `FLM.md`, etc.).
///
/// Strips invisible characters via `md_tmpl::strip_invisible_str`, neutralizes delimiters, and
/// wraps the payload in `<untrusted_tool_output>` + `<tool_output_quarantine>` (`L70.B.1`).
#[must_use]
pub fn sanitize_project_instructions(raw: &str) -> String {
    let stripped = strip_invisible_str(raw);
    let defanged = crate::quarantine::neutralize_delimiter_rules_cow(stripped.as_ref());
    format!(
        "{UNTRUSTED_QUARANTINE_OPEN_TAG}\n{}\n{defanged}\n{}\n{UNTRUSTED_QUARANTINE_CLOSE_TAG}",
        crate::quarantine::TOOL_OUTPUT_QUARANTINE_OPEN_TAG,
        crate::quarantine::TOOL_OUTPUT_QUARANTINE_CLOSE_TAG,
    )
}

/// Returns `true` if `raw` is a verified quarantine envelope with zero un-neutralized delimiters
/// ([`crate::quarantine::is_quarantined_output`]).
#[must_use]
pub fn is_quarantined(raw: &str) -> bool {
    crate::quarantine::is_quarantined_output(raw)
}

/// Ampersand character (`&`).
pub const CHAR_AMP: char = '&';
/// NUL byte character (`\0`).
pub const CHAR_NUL: char = '\0';
/// Empty string constant (`""`).
pub const EMPTY_STR: &str = "";
/// Empty JSON object literal (`"{}"`).
pub const EMPTY_JSON_OBJECT: &str = "{}";

/// Raw ampersand string (`"&"`).
pub const STR_AMP: &str = "&";
/// Raw less-than string (`"<"`).
pub const STR_LT: &str = "<";
/// Raw greater-than string (`">"`).
pub const STR_GT: &str = ">";
/// Raw double-quote string (`"\""`).
pub const STR_QUOT: &str = "\"";
/// Raw single-quote string (`"'"`).
pub const STR_APOS: &str = "'";

/// XML entity string for ampersand (`&amp;`).
pub const XML_AMP: &str = "&amp;";
/// XML entity string for less-than (`&lt;`).
pub const XML_LT: &str = "&lt;";
/// XML entity string for greater-than (`&gt;`).
pub const XML_GT: &str = "&gt;";
/// XML entity string for double quotation mark (`&quot;`).
pub const XML_QUOT: &str = "&quot;";
/// XML entity string for apostrophe (`&apos;`).
pub const XML_APOS: &str = "&apos;";
/// XML numeric entity string for apostrophe (`&#39;`).
pub const XML_NUMERIC_APOS: &str = "&#39;";

/// Escaped newline string representation (`\n`).
pub const ESCAPED_NEWLINE: &str = "\\n";
/// Escaped carriage return string representation (`\r`).
pub const ESCAPED_RETURN: &str = "\\r";
/// Escaped NUL byte string representation (`\0`).
pub const ESCAPED_NUL: &str = "\\0";

/// Character-to-entity mapping rules for standard XML text nodes.
pub const XML_TEXT_ESCAPE_RULES: &[(char, &str)] = &[
    (CHAR_AMP, XML_AMP),
    (md_tmpl::consts::ANGLE_OPEN, XML_LT),
    (md_tmpl::consts::ANGLE_CLOSE, XML_GT),
    (md_tmpl::consts::QUOTE_DOUBLE, XML_QUOT),
    (md_tmpl::consts::QUOTE_SINGLE, XML_NUMERIC_APOS),
];

/// Character-to-entity mapping rules for XML attribute values.
pub const XML_ATTR_ESCAPE_RULES: &[(char, &str)] = &[
    (CHAR_AMP, XML_AMP),
    (md_tmpl::consts::ANGLE_OPEN, XML_LT),
    (md_tmpl::consts::ANGLE_CLOSE, XML_GT),
    (md_tmpl::consts::QUOTE_DOUBLE, XML_QUOT),
    (md_tmpl::consts::QUOTE_SINGLE, XML_APOS),
    (md_tmpl::consts::CHAR_NEWLINE, ESCAPED_NEWLINE),
    (md_tmpl::consts::CHAR_CR, ESCAPED_RETURN),
    (CHAR_NUL, ESCAPED_NUL),
];

/// Character-to-entity mapping rules for XML element body values.
pub const XML_BODY_ESCAPE_RULES: &[(char, &str)] = &[
    (CHAR_AMP, XML_AMP),
    (md_tmpl::consts::ANGLE_OPEN, XML_LT),
    (md_tmpl::consts::ANGLE_CLOSE, XML_GT),
    (CHAR_NUL, ESCAPED_NUL),
];

/// Canonical XML entity replacements and their decoded forms, re-exported from [`md_tmpl::XML_DECODE_PAIRS`].
pub const XML_DECODE_PAIRS: &[(&str, &str)] = md_tmpl::XML_DECODE_PAIRS;

/// Escapes standard XML characters (`&`, `<`, `>`, `"`, `'`) via [`md_tmpl::escape_xml_str`].
#[must_use]
pub fn escape_xml_text(s: &str) -> String {
    md_tmpl::escape_xml_str(s).into_owned()
}

/// Decodes standard XML entity references back into their character representation in a single pass via [`md_tmpl::decode_xml_str`].
#[must_use]
pub fn decode_xml_text(s: &str) -> String {
    md_tmpl::decode_xml_str(s).into_owned()
}

/// Escapes a string for safe inclusion in an XML attribute value after neutralizing LLM control delimiters.
#[must_use]
pub fn escape_xml_attr(raw: &str) -> String {
    let neutralized = crate::quarantine::neutralize_delimiter_rules_cow(raw.trim());
    md_tmpl::escape_xml_attr_str(neutralized.trim()).into_owned()
}

/// Escapes an XML element body value after neutralizing LLM control delimiters.
#[must_use]
pub fn escape_xml_body(raw: &str) -> String {
    let neutralized = crate::quarantine::neutralize_delimiter_rules_cow(raw.trim());
    md_tmpl::escape_xml_body_str(neutralized.trim()).into_owned()
}

/// Renders a tool result [`serde_json::Value`] into its untruncated observation string.
///
/// Split out of [`format_tool_result_value`] so the full bytes can be handed to the
/// [`crate::observation::ObservationStore`] *before* truncation drops the middle of them.
#[must_use]
pub fn render_tool_result_value(value: &serde_json::Value) -> String {
    if let Some(s) = value.as_str() {
        return s.to_owned();
    }
    match serde_json::from_value::<crate::tool_outcome::CancelledToolEnvelope>(value.clone()) {
        Ok(env) if env.cancelled_by_user => return env.observation,
        Ok(_) => {}
        Err(err) => {
            tracing::trace!(error = %err, "tool result value is not a CancelledToolEnvelope");
        }
    }
    serde_json::to_string(value).unwrap_or_else(|ser_err| {
        tracing::warn!("failed to serialize tool result value: {ser_err}");
        EMPTY_JSON_OBJECT.to_owned()
    })
}

/// Formats a tool result [`serde_json::Value`] into a string, truncating if it exceeds `max_bytes`.
#[must_use]
pub fn format_tool_result_value(
    value: &serde_json::Value,
    max_bytes: usize,
) -> (String, bool, usize) {
    truncate_tool_result(
        &crate::tools::model_view::fit_tool_output(&render_tool_result_value(value), max_bytes),
        max_bytes,
    )
}

/// Wraps a raw observation string into `<tool_response>...</tool_response>`.
#[must_use]
pub fn format_tool_response(output: &str) -> String {
    format!("{TAG_TOOL_RESPONSE_START}{output}{TAG_TOOL_RESPONSE_END}")
}

/// Structured outcome of a hardened tool invocation with provenance metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardenedToolOutput {
    /// Unique identifier of the tool call.
    pub id: ToolCallId,
    /// Name of the invoked tool.
    pub name: ToolName,
    /// Raw output payload or formatted error string.
    pub output: String,
    /// Whether the invocation resulted in an error.
    pub is_error: bool,
    /// Whether the output was truncated.
    pub was_truncated: bool,
    /// Number of bytes truncated if truncated.
    pub truncated_bytes: usize,
    /// Provenance origin and trust classification.
    pub provenance: Provenance,
    /// Whether the invocation was cancelled by user or timeout (`L80.B.2`).
    pub was_cancelled: bool,
}

impl HardenedToolOutput {
    /// Creates a successful tool output with explicit provenance.
    #[must_use]
    pub const fn success(
        id: ToolCallId,
        name: ToolName,
        output: String,
        was_truncated: bool,
        truncated_bytes: usize,
        provenance: Provenance,
    ) -> Self {
        Self {
            id,
            name,
            output,
            is_error: false,
            was_truncated,
            truncated_bytes,
            provenance,
            was_cancelled: false,
        }
    }

    /// Creates an error tool output from a [`ToolError`] with explicit provenance.
    #[must_use]
    pub fn error(id: ToolCallId, name: ToolName, err: &ToolError, provenance: Provenance) -> Self {
        Self {
            id,
            name,
            output: format_tool_error(err),
            is_error: true,
            was_truncated: false,
            truncated_bytes: 0,
            provenance,
            was_cancelled: false,
        }
    }

    /// Creates a cancelled tool output with rendered observation (`L80.B.2`).
    #[must_use]
    pub const fn cancelled(
        id: ToolCallId,
        name: ToolName,
        output: String,
        provenance: Provenance,
    ) -> Self {
        Self {
            id,
            name,
            output,
            is_error: false,
            was_truncated: false,
            truncated_bytes: 0,
            provenance,
            was_cancelled: true,
        }
    }

    /// Returns the observation wrapped in `<tool_response>` tags.
    #[must_use]
    pub fn to_tool_response(&self) -> String {
        format_tool_response(&self.output)
    }
}

/// Validates arguments against schema and size limits without executing the tool.
///
/// # Errors
///
/// Returns [`ToolError`] if arguments exceed [`TOOL_ARGS_MAX_BYTES`] or fail JSON schema validation.
pub fn prevalidate_tool_args(
    tool_spec: &crate::tool::ToolSpec,
    args: &serde_json::Value,
) -> Result<(), ToolError> {
    let raw_args = serde_json::to_vec(args).map_err(|e| ToolError::InvalidArgs {
        name: tool_spec.name.clone(),
        reason: format!("failed to serialize arguments: {e}"),
    })?;

    if raw_args.len() > TOOL_ARGS_MAX_BYTES {
        return Err(ToolError::TooLarge {
            name: tool_spec.name.clone(),
            detail: format!(
                "arguments payload of {} bytes exceeds maximum allowed {} bytes",
                raw_args.len(),
                TOOL_ARGS_MAX_BYTES
            ),
        });
    }

    tool_spec.validate_args(args)
}

fn validate_decision(
    tool: &dyn crate::tool::Tool,
    tool_name: &ToolName,
    decision: Decision,
) -> Result<(), ToolError> {
    match decision {
        Decision::Deny => Err(ToolError::PermissionDenied {
            name: tool_name.clone(),
            permission: tool.permission(),
            reason: REASON_POLICY_DENIED.to_owned(),
        }),
        Decision::AskUser => Err(ToolError::PermissionDenied {
            name: tool_name.clone(),
            permission: tool.permission(),
            reason: REASON_USER_AUTH_REQUIRED.to_owned(),
        }),
        Decision::Approve => Ok(()),
    }
}

async fn execute_tool_with_timeout(
    tool: &dyn crate::tool::Tool,
    tool_name: &ToolName,
    args: &serde_json::Value,
) -> Result<serde_json::Value, ToolError> {
    let timeout_duration = tool.timeout();
    let timeout_ms = match u64::try_from(timeout_duration.as_millis()) {
        Ok(ms) => ms,
        Err(err) => {
            tracing::warn!(error = %err, "Tool timeout millis exceeded u64, clamping");
            u64::MAX
        }
    };

    let exec_future = tool.execute(args);
    let Ok(res) =
        crate::tools::schedule::driver::timeout_future(timeout_duration, exec_future).await
    else {
        tracing::warn!("tool '{tool_name}' execution timed out after {timeout_ms}ms");
        return Err(ToolError::Timeout {
            name: tool_name.clone(),
            timeout_ms,
        });
    };
    res
}

/// Namespace separator for MCP tool wire identifiers (`__`).
pub const MCP_TOOL_NAMESPACE_SEP: &str = "__";
/// Alternative URI argument key (`uri`).
pub const ARG_URI: &str = "uri";
/// Synthetic provenance scheme prefix for web search queries (`web_search://`).
pub const WEB_SEARCH_PROVENANCE_PREFIX: &str = "web_search://";
/// Synthetic provenance URL assigned when injection delimiters are detected in local tool output.
pub const INJECTION_DETECTED_PROVENANCE_URL: &str = "untrusted://injection_detected";
/// JSON Schema key for object property definitions (`properties`).
pub const SCHEMA_KEY_PROPERTIES: &str = "properties";
/// Validation error message when `run_async` is not a JSON boolean.
pub const ERR_RUN_ASYNC_NOT_BOOL: &str = "argument 'run_async' expected type 'boolean'";
/// Status and outcome label for tools promoted to asynchronous execution (`PendingAsync`).
pub const STATUS_PENDING_ASYNC: &str = "PendingAsync";

#[derive(Serialize)]
struct PendingAsyncEnvelope<'a> {
    status: &'static str,
    outcome: &'static str,
    task_id: &'a str,
    tool_name: &'a str,
    status_summary: &'a str,
}

fn is_loopback_http_url(raw_url: &str) -> bool {
    let trimmed = raw_url.trim().to_ascii_lowercase();
    let authority_part = trimmed
        .strip_prefix("http://")
        .map_or("", |rest| rest.split(['/', '?', '#']).next().unwrap_or(""));
    if authority_part.contains('@') {
        return false;
    }
    for prefix in ["http://127.0.0.1", "http://localhost", "http://[::1]"] {
        if let Some(rest) = trimmed.strip_prefix(prefix)
            && (rest.is_empty() || rest.starts_with(':') || rest.starts_with('/'))
        {
            return true;
        }
    }
    false
}

/// `file://` scheme prefix: a `webview_inspect` target on the local filesystem, never network content.
const FILE_URL_PREFIX: &str = "file://";

/// Returns `true` when `tool_name` inspects a trusted local workspace asset or loopback server.
///
/// Requires `raw_output` to contain zero prompt-injection delimiters.
#[must_use]
pub fn is_trusted_local_or_loopback_target(
    tool_name: &str,
    args: &serde_json::Value,
    raw_output: &str,
) -> bool {
    if !raw_output.is_empty()
        && (has_injection_delimiters(raw_output) || is_quarantined(raw_output))
    {
        return false;
    }
    if !matches!(
        tool_name,
        crate::names::TOOL_NAME_WEBVIEW_INSPECT
            | crate::names::TOOL_NAME_WEB_FETCH
            | crate::names::TOOL_NAME_HTTP_REQUEST
            | crate::names::TOOL_NAME_HTTP_FETCH
    ) {
        return false;
    }
    let target_opt = args
        .get(crate::names::ARG_URL)
        .or_else(|| args.get(ARG_URI))
        .or_else(|| args.get(crate::names::ARG_PATH))
        .and_then(serde_json::Value::as_str);
    let Some(target) = target_opt else {
        return tool_name == crate::names::TOOL_NAME_WEBVIEW_INSPECT;
    };
    let trimmed = target.trim();
    if trimmed.is_empty() {
        return tool_name == crate::names::TOOL_NAME_WEBVIEW_INSPECT;
    }
    if !trimmed.starts_with("http://") && !trimmed.starts_with("https://") {
        let is_webview_file_url = tool_name == crate::names::TOOL_NAME_WEBVIEW_INSPECT
            && trimmed
                .get(..FILE_URL_PREFIX.len())
                .is_some_and(|p| p.eq_ignore_ascii_case(FILE_URL_PREFIX));
        return (!trimmed.contains("://")
            || trimmed.starts_with("flm-sandbox://")
            || is_webview_file_url)
            && !trimmed.contains('@');
    }
    if !is_loopback_http_url(trimmed) {
        return false;
    }
    if tool_name == crate::names::TOOL_NAME_HTTP_FETCH {
        return crate::tools::python_requests::is_exempt_embedded_loopback_url(trimmed, None);
    }
    true
}

fn mcp_registered_tool_provenance(mcp_tool: &crate::mcp::McpRegisteredTool) -> Provenance {
    let server_name = mcp_tool.server_id().to_owned();
    match mcp_tool.transport_description() {
        Some(desc) => match desc.kind {
            crate::mcp::TransportKind::Stdio => Provenance::McpStdio { server_name },
            crate::mcp::TransportKind::StreamableHttp => Provenance::McpHttp {
                server_name,
                url: desc.endpoint,
            },
            crate::mcp::TransportKind::InProcess => Provenance::UntrustedMcp { server_name },
        },
        None => Provenance::UntrustedMcp { server_name },
    }
}

fn determine_call_provenance(
    registry: &ToolRegistry,
    tool_name: &ToolName,
    args: &serde_json::Value,
) -> Provenance {
    if let Some(tool) = registry.get(tool_name) {
        if let Some(mcp_tool) = tool
            .as_any()
            .and_then(|any| any.downcast_ref::<crate::mcp::McpRegisteredTool>())
        {
            return mcp_registered_tool_provenance(mcp_tool);
        }
        let declared_prov = tool.tool_provenance();
        if tool_name.as_str().contains(MCP_TOOL_NAMESPACE_SEP)
            || declared_prov == llm_tool::ToolProvenance::ExternalMcp
        {
            return untrusted_mcp_provenance(tool_name.as_str());
        }
        if tool.permission() == Permission::Network
            || declared_prov == llm_tool::ToolProvenance::UntrustedNetwork
        {
            if is_trusted_local_or_loopback_target(tool_name.as_str(), args, "") {
                return Provenance::Local;
            }
            let url_opt = args
                .get(crate::names::ARG_URL)
                .or_else(|| args.get(ARG_URI))
                .and_then(serde_json::Value::as_str)
                .map(ToOwned::to_owned)
                .or_else(|| {
                    args.get(crate::names::ARG_QUERY)
                        .and_then(serde_json::Value::as_str)
                        .map(|q| format!("{WEB_SEARCH_PROVENANCE_PREFIX}{q}"))
                });
            Provenance::for_tool_execution(Permission::Network, url_opt)
        } else {
            Provenance::Local
        }
    } else if tool_name.as_str().contains(MCP_TOOL_NAMESPACE_SEP) {
        Provenance::Unregistered {
            tool_name: tool_name.as_str().to_owned(),
        }
    } else {
        Provenance::Local
    }
}

/// Field name for the optional per-call asynchronous execution flag (`L72.B.4`).
pub const ARG_RUN_ASYNC: &str = "run_async";

/// Extracts and strips an optional `"run_async": bool` property from `args` when not explicitly
/// declared in `tool_spec.parameters["properties"]` (`L72.B.4`).
///
/// # Errors
/// Returns [`ToolError::InvalidArgs`] if `"run_async"` is present but is not a JSON boolean.
pub fn strip_optional_run_async_arg(
    tool_spec: &crate::tool::ToolSpec,
    args: &serde_json::Value,
) -> Result<(serde_json::Value, bool), ToolError> {
    let mut cleaned = args.clone();
    let schema_defines_run_async = tool_spec
        .parameters
        .get(SCHEMA_KEY_PROPERTIES)
        .and_then(serde_json::Value::as_object)
        .is_some_and(|props| props.contains_key(ARG_RUN_ASYNC));

    let mut run_async = false;
    if let Some(obj) = cleaned.as_object_mut()
        && let Some(val) = obj.get(ARG_RUN_ASYNC)
    {
        let Some(flag) = val.as_bool() else {
            return Err(ToolError::InvalidArgs {
                name: tool_spec.name.clone(),
                reason: ERR_RUN_ASYNC_NOT_BOOL.to_owned(),
            });
        };
        run_async = flag;
        if !schema_defines_run_async {
            obj.remove(ARG_RUN_ASYNC);
        }
    }
    Ok((cleaned, run_async))
}

async fn dispatch_unwrapped_registry_tool(
    registry: &ToolRegistry,
    call: &ParsedToolCall,
    tool_name: ToolName,
    decision: Decision,
    provenance: Provenance,
) -> HardenedToolOutput {
    if registry.contains(&tool_name) {
        if decision == Decision::Deny {
            let err = ToolError::PermissionDenied {
                name: tool_name.clone(),
                permission: Permission::Pure,
                reason: format!("tool '{tool_name}' is denied by security policy"),
            };
            return HardenedToolOutput::error(call.id.clone(), tool_name, &err, provenance);
        }
        if decision == Decision::AskUser {
            let err = ToolError::PermissionDenied {
                name: tool_name.clone(),
                permission: Permission::Pure,
                reason: format!("tool '{tool_name}' requires user confirmation"),
            };
            return HardenedToolOutput::error(call.id.clone(), tool_name, &err, provenance);
        }
        return match registry
            .inner
            .dispatch(
                tool_name.as_str(),
                call.arguments.clone(),
                registry.tool_context(),
            )
            .await
        {
            Ok(out) => {
                let active_vault = registry.active_surrogate_vault();
                let output = crate::tool_outcome::redact_with_surrogate_vault(
                    active_vault.as_ref(),
                    out.content(),
                )
                .into_owned();
                HardenedToolOutput {
                    id: call.id.clone(),
                    name: tool_name,
                    output,
                    is_error: false,
                    was_truncated: false,
                    truncated_bytes: 0,
                    was_cancelled: false,
                    provenance,
                }
            }
            Err(err_msg) => {
                let err = ToolError::ExecutionFailed {
                    name: tool_name.clone(),
                    message: err_msg.to_string(),
                };
                HardenedToolOutput::error(call.id.clone(), tool_name, &err, provenance)
            }
        };
    }
    let err = ToolError::UnknownTool {
        name: tool_name.clone(),
    };
    HardenedToolOutput::error(call.id.clone(), tool_name, &err, provenance)
}

fn resolve_propagated_tool_ctx(
    registry: &ToolRegistry,
    tool_name: &ToolName,
    run_id: &str,
    call_id: &str,
) -> Result<crate::tool_outcome::ToolCtx, ToolError> {
    if let Some(existing) = crate::tool_outcome::current_tool_ctx() {
        return Ok(existing
            .with_tool_call_id(call_id)
            .with_optional_surrogate_vault(registry.active_surrogate_vault()));
    }
    let workspace = if let Some(shared) = registry.workspace_context() {
        Arc::new(shared.snapshot())
    } else {
        Arc::new(build_fallback_workspace_ctx(tool_name)?)
    };
    Ok(
        crate::tool_outcome::ToolCtx::with_channel(crate::CancellationToken::new(), workspace)
            .0
            .with_run_id(run_id.to_owned())
            .with_tool_call_id(call_id)
            .with_optional_surrogate_vault(registry.active_surrogate_vault()),
    )
}

#[cfg(not(target_arch = "wasm32"))]
fn build_fallback_workspace_ctx(
    tool_name: &ToolName,
) -> Result<crate::WorkspaceContext, ToolError> {
    crate::WorkspaceContext::new(flm_config::security::resolve_writable_temp_dir()).map_err(|err| {
        ToolError::Internal {
            name: tool_name.clone(),
            message: format!("failed to initialize fallback WorkspaceContext: {err}"),
        }
    })
}

#[cfg(target_arch = "wasm32")]
fn build_fallback_workspace_ctx(
    tool_name: &ToolName,
) -> Result<crate::WorkspaceContext, ToolError> {
    let root_path = flm_config::security::resolve_writable_temp_dir();
    if root_path.as_os_str().is_empty() {
        return Err(ToolError::Internal {
            name: tool_name.clone(),
            message: "empty fallback workspace path on wasm32".to_owned(),
        });
    }
    Ok(crate::WorkspaceContext::with_vfs(
        crate::sandbox::WorkspaceRoot::from_canonical_path("default", root_path.clone()),
        crate::sandbox::RelativePathBuf::root(),
        Arc::new(crate::sandbox::InMemoryBoxVfs::new(root_path)),
    ))
}

mod hardening_tail;
#[cfg(test)]
mod tests;
pub use apply_patch::ApplyPatchTool;
pub use codesearch::{
    CodeSearchArgs, CodeSearchHit, CodeSearchResult, CodeSearchSymbolKind, CodeSearchTool,
    DEFAULT_CODESEARCH_LIMIT, TOOL_NAME_CODESEARCH,
};
pub use edit_file::{
    BLOCK_ANCHOR_MIN_SIMILARITY, BlockAnchorReplacer, CONTEXT_AWARE_MIN_SIMILARITY,
    CascadeReplaceOutcome, ContextAwareReplacer, EditFileTool, EscapeNormalizedReplacer,
    ExactReplacer, FuzzyReplaceTier, IndentationFlexibleReplacer, LineTrimmedReplacer,
    MultiOccurrenceReplacer, TrimmedBoundaryReplacer, WhitespaceNormalizedReplacer,
    apply_9_tier_fuzzy_cascade, levenshtein_distance, normalized_levenshtein_similarity,
};
pub use hardening_tail::*;
pub use multiedit::{
    MultiEditArgs, MultiEditHunkSpec, MultiEditResult, MultiEditTool, TOOL_NAME_MULTIEDIT,
};
pub use post_edit_hook::{
    CustomFormatterFn, DiagnosticSeverity, FileDiagnostic, LanguageFormatterKind,
    LspDiagnosticsArgs, LspDiagnosticsTool, MAX_DIAGNOSTIC_PROJECT_FILES, PostEditFormatOutcome,
    PostEditOutcome, PostEditPipeline, TOOL_NAME_LSP_DIAGNOSTICS, analyze_file_syntax_diagnostics,
    render_diagnostics_xml,
};
pub use write_file::{FileWriteTool, TOOL_NAME_WRITE_FILE, WriteFileAliasTool, WriteFileTool};

pub use crate::{
    post_edit_hook,
    tools::{
        apply_patch, codesearch,
        fs::{edit_file, multiedit, write_file},
    },
};
