#![forbid(unsafe_code)]
//! First-class tool execution outcomes (`ToolOutcome`) and user cancellation actors (`CancelActor`).
//!
//! Also defines streaming subprocess events (`ToolStreamEvent`) and execution context (`ToolCtx`)
//! (`L75.B.2`, `L75.C.1`).

use std::{
    future::Future,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

/// Maximum number of post-cancellation acknowledgement steps granted to the model (`L75.B.2`).
///
/// After a running tool is cancelled by the user, the rendered `Role::Tool` observation is
/// appended to the conversation and the model is given `[agent].max_post_cancel_steps` steps with
/// tool calls disabled (`tool_choice = none`) to acknowledge the cancellation. The value is
/// owned by `flm-config` (`[agent].max_post_cancel_steps`, `L75.J.5`) and re-exported here.
pub use flm_config::MAX_POST_CANCEL_STEPS;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use crate::{
    sandbox::WorkspaceContext,
    subagent::CancellationToken,
    tool::{ToolError, ToolFuture},
    tool_prompts::render_tool_result_cancelled,
};

/// Coalescing flush interval (in milliseconds) for streaming subprocess stdout/stderr (`L75.C.1`).
pub const TOOL_STREAM_FLUSH_MS: u64 = 16;

/// Default bounded channel capacity for [`ToolCtx::sink`] (`L81.F`).
pub const DEFAULT_TOOL_STREAM_CAPACITY: usize = 256;

/// Maximum byte size of a single coalesced [`ToolStreamEvent`] frame (`16 KiB`, `L81.F`).
pub const MAX_TOOL_STREAM_FRAME_BYTES: usize = 16 * 1024;

/// Maximum total byte budget retained in memory per tool call stream buffer (`512 KiB`, `L81.F`).
pub const MAX_TOOL_STREAM_BUFFER_BYTES: usize = 512 * 1024;

/// Maximum number of [`ToolStreamEvent`] frames retained in the per-tool ring buffer (`L81.F`).
pub const MAX_TOOL_STREAM_RETAINED_EVENTS: usize = DEFAULT_TOOL_STREAM_CAPACITY;

/// JSON envelope field key for [`CancelledToolEnvelope::cancelled_by_user`].
pub const KEY_CANCELLED_BY_USER: &str = "cancelled_by_user";
/// JSON envelope field key for [`CancelledToolEnvelope::tool`].
pub const KEY_CANCELLED_TOOL: &str = "tool";
/// JSON envelope field key for [`CancelledToolEnvelope::by`].
pub const KEY_CANCELLED_BY: &str = "by";
/// JSON envelope field key for [`CancelledToolEnvelope::elapsed_ms`].
pub const KEY_CANCELLED_ELAPSED_MS: &str = "elapsed_ms";
/// JSON envelope field key for [`CancelledToolEnvelope::partial`].
pub const KEY_CANCELLED_PARTIAL: &str = "partial";
/// JSON envelope field key for [`CancelledToolEnvelope::observation`].
pub const KEY_CANCELLED_OBSERVATION: &str = "observation";

const CANCELLED_ENVELOPE_FIELD_COUNT: usize = 6;
pub(crate) const SURROGATE_VAULT_TOOL_NAME: &str = "surrogate_vault";

static LAST_STREAM_TIMESTAMP_MS: AtomicU64 = AtomicU64::new(0);

/// Returns a strictly increasing monotonic millisecond timestamp for [`ToolStreamEvent`] (`L75.C.1`).
#[must_use]
pub fn next_stream_timestamp_ms() -> u64 {
    let now_ms = crate::types::UnixTimestampMs::now().as_u64();
    let mut prev = LAST_STREAM_TIMESTAMP_MS.load(Ordering::Relaxed);
    loop {
        let candidate = if now_ms > prev {
            now_ms
        } else {
            prev.saturating_add(1)
        };
        match LAST_STREAM_TIMESTAMP_MS.compare_exchange_weak(
            prev,
            candidate,
            Ordering::SeqCst,
            Ordering::Relaxed,
        ) {
            Ok(_) => return candidate,
            Err(actual) => prev = actual,
        }
    }
}

/// Actor that triggered cancellation of an in-flight tool invocation (`L75.B.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CancelActor {
    /// Explicit interactive user cancellation (e.g., `Ctrl-C` or UI stop button).
    User,
    /// Wall-clock or idle timeout expiration.
    Timeout,
    /// Cascaded cancellation from an ancestor turn or parent subagent.
    ParentCancel,
}

impl CancelActor {
    /// Stable string label for prompt interpolation and telemetry.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Timeout => "timeout",
            Self::ParentCancel => "parent_cancel",
        }
    }
}

/// Three-way outcome of a tool invocation (`L75.B.2`).
///
/// Replaces legacy cancellation error variants so user cancellation preserves partial
/// stdout/stderr and renders `prompts/tools/tool_result_cancelled.tmpl.md` as a `Role::Tool`
/// observation rather than an opaque error string.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ToolOutcome {
    /// Tool completed normally with a JSON payload.
    Succeeded(serde_json::Value),
    /// Tool was cancelled before completion; carries captured partial output and elapsed time.
    CancelledByUser {
        /// Partial stdout/stderr harvested from the tool before termination.
        partial: String,
        /// Wall-clock duration (in milliseconds) elapsed prior to cancellation.
        elapsed_ms: u64,
        /// Actor that initiated the cancellation.
        by: CancelActor,
    },
    /// Tool failed due to validation, policy denial, sandbox violation, I/O, or execution error.
    Err(ToolError),
}

/// Structured envelope produced when tool execution is cancelled (`L75.B.2`, `L80.B.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CancelledToolEnvelope {
    /// Cancellation marker flag.
    pub cancelled_by_user: bool,
    /// Invoked tool name.
    #[serde(default)]
    pub tool: String,
    /// Actor that initiated the cancellation.
    #[serde(default = "default_cancel_actor")]
    pub by: CancelActor,
    /// Wall-clock duration (in milliseconds) elapsed prior to cancellation.
    #[serde(default)]
    pub elapsed_ms: u64,
    /// Partial stdout/stderr captured prior to cancellation.
    #[serde(default)]
    pub partial: String,
    /// Rendered Markdown observation.
    #[serde(default)]
    pub observation: String,
}

#[must_use]
const fn default_cancel_actor() -> CancelActor {
    CancelActor::User
}

impl From<CancelledToolEnvelope> for serde_json::Value {
    fn from(envelope: CancelledToolEnvelope) -> Self {
        let mut map = serde_json::Map::with_capacity(CANCELLED_ENVELOPE_FIELD_COUNT);
        map.insert(
            KEY_CANCELLED_BY_USER.to_owned(),
            Self::Bool(envelope.cancelled_by_user),
        );
        map.insert(KEY_CANCELLED_TOOL.to_owned(), Self::String(envelope.tool));
        map.insert(
            KEY_CANCELLED_BY.to_owned(),
            Self::String(envelope.by.as_str().to_owned()),
        );
        map.insert(
            KEY_CANCELLED_ELAPSED_MS.to_owned(),
            Self::Number(serde_json::Number::from(envelope.elapsed_ms)),
        );
        map.insert(
            KEY_CANCELLED_PARTIAL.to_owned(),
            Self::String(envelope.partial),
        );
        map.insert(
            KEY_CANCELLED_OBSERVATION.to_owned(),
            Self::String(envelope.observation),
        );
        Self::Object(map)
    }
}

impl ToolOutcome {
    /// Renders a [`ToolOutcome::CancelledByUser`] into the canonical `Role::Tool` observation
    /// defined by `prompts/tools/tool_result_cancelled.tmpl.md` (`L75.B.2`).
    #[must_use]
    pub fn render_cancelled_observation(
        tool_name: &str,
        partial: &str,
        elapsed_ms: u64,
        by: CancelActor,
    ) -> String {
        render_tool_result_cancelled(tool_name, by.as_str(), elapsed_ms, partial)
    }

    /// Converts a `serde_json::Value` returned by a tool into a typed [`ToolOutcome`], detecting
    /// embedded cancellation envelopes produced by streaming subprocesses (`L75.B.2`).
    #[must_use]
    pub fn from_tool_result(result: Result<serde_json::Value, ToolError>) -> Self {
        match result {
            Ok(val) => {
                if val
                    .get(KEY_CANCELLED_BY_USER)
                    .and_then(serde_json::Value::as_bool)
                    == Some(true)
                {
                    match serde_json::from_value::<CancelledToolEnvelope>(val.clone()) {
                        Ok(env) if env.cancelled_by_user => {
                            return Self::CancelledByUser {
                                partial: env.partial,
                                elapsed_ms: env.elapsed_ms,
                                by: env.by,
                            };
                        }
                        Ok(_) => {}
                        Err(err) => {
                            tracing::debug!(error = %err, "Failed to deserialize CancelledToolEnvelope despite cancelled_by_user=true");
                        }
                    }
                }
                Self::Succeeded(val)
            }
            Err(err) => Self::Err(err),
        }
    }

    /// Serializes [`ToolOutcome::CancelledByUser`] as a structured JSON envelope carrying the
    /// rendered `prompts/tools/tool_result_cancelled.tmpl.md` observation.
    #[must_use]
    pub fn cancelled_json_value(
        tool_name: &str,
        partial: &str,
        elapsed_ms: u64,
        by: CancelActor,
    ) -> serde_json::Value {
        let observation = Self::render_cancelled_observation(tool_name, partial, elapsed_ms, by);
        let envelope = CancelledToolEnvelope {
            cancelled_by_user: true,
            tool: tool_name.to_owned(),
            by,
            elapsed_ms,
            partial: partial.to_owned(),
            observation,
        };
        serde_json::Value::from(envelope)
    }
}

/// UI presentation policy for live tool stream events (`L75.C.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Visibility {
    /// Streamed output is rendered in a collapsible drawer that starts collapsed (`shell`, `python`).
    CollapsedByDefault,
    /// Streamed output is hidden from the primary transcript (`file_read`).
    Hidden,
    /// Streamed output is expanded inline by default.
    Expanded,
}

impl Visibility {
    /// Returns the canonical [`Visibility`] for a given tool name (`L75.C.1`).
    #[must_use]
    pub fn for_tool(tool_name: &str) -> Self {
        match tool_name {
            crate::names::TOOL_NAME_FILE_READ
            | crate::names::TOOL_NAME_LIST_DIR
            | crate::names::TOOL_NAME_SEARCH_FILES => Self::Hidden,
            // `shell`, `python`, and every other streaming tool start collapsed.
            _ => Self::CollapsedByDefault,
        }
    }
}

/// Incremental streaming output event emitted by a running tool (`L75.C.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ToolStreamEvent {
    /// Coalesced stdout chunk or line from a subprocess or interpreter.
    Stdout {
        /// Output text.
        line: String,
        /// Strictly increasing millisecond timestamp.
        timestamp_ms: u64,
    },
    /// Coalesced stderr chunk or line from a subprocess.
    Stderr {
        /// Error output text.
        line: String,
        /// Strictly increasing millisecond timestamp.
        timestamp_ms: u64,
    },
    /// Structured progress notification from a tool suspension point.
    Progress {
        /// Human-readable progress message.
        message: String,
        /// Strictly increasing millisecond timestamp.
        timestamp_ms: u64,
    },
}

impl ToolStreamEvent {
    /// Constructs a [`ToolStreamEvent::Stdout`] with a strictly increasing timestamp.
    #[must_use]
    pub fn stdout(line: impl Into<String>) -> Self {
        Self::Stdout {
            line: line.into(),
            timestamp_ms: next_stream_timestamp_ms(),
        }
    }

    /// Constructs a [`ToolStreamEvent::Stderr`] with a strictly increasing timestamp.
    #[must_use]
    pub fn stderr(line: impl Into<String>) -> Self {
        Self::Stderr {
            line: line.into(),
            timestamp_ms: next_stream_timestamp_ms(),
        }
    }

    /// Constructs a [`ToolStreamEvent::Progress`] with a strictly increasing timestamp.
    #[must_use]
    pub fn progress(message: impl Into<String>) -> Self {
        Self::Progress {
            message: message.into(),
            timestamp_ms: next_stream_timestamp_ms(),
        }
    }

    /// Returns the millisecond timestamp of this event.
    #[must_use]
    pub const fn timestamp_ms(&self) -> u64 {
        match self {
            Self::Stdout { timestamp_ms, .. }
            | Self::Stderr { timestamp_ms, .. }
            | Self::Progress { timestamp_ms, .. } => *timestamp_ms,
        }
    }

    /// Returns the text payload of this event.
    #[must_use]
    pub fn text(&self) -> &str {
        match self {
            Self::Stdout { line, .. } | Self::Stderr { line, .. } => line,
            Self::Progress { message, .. } => message,
        }
    }
}

/// Thread-safe per-token hostname bindings for [`llm_tool::SurrogateVault`] handles (`SEC-14`).
#[derive(Debug, Clone, Default)]
pub struct SurrogateHostBindings(
    Arc<std::sync::RwLock<std::collections::HashMap<String, Vec<String>>>>,
);

impl SurrogateHostBindings {
    /// Creates an empty [`SurrogateHostBindings`] map.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Pins `token` (e.g., `"<surrogate:api_key:1>"`) so it may only be resolved when the HTTP
    /// destination hostname matches one of `allowed_hosts` (exact host or `*.example.com` suffix).
    pub fn bind_token_hosts<I, S>(&self, token: &str, allowed_hosts: I)
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let normalized: Vec<String> = allowed_hosts
            .into_iter()
            .map(|h| h.into().trim().trim_end_matches('.').to_ascii_lowercase())
            .filter(|h| !h.is_empty())
            .collect();
        let mut guard = self
            .0
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(token.trim().to_owned(), normalized);
    }

    /// Returns the normalized allowed hosts registered for `token`, if explicitly bound.
    #[must_use]
    pub fn allowed_hosts_for_token(&self, token: &str) -> Option<Vec<String>> {
        let guard = self
            .0
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.get(token.trim()).cloned()
    }

    /// Evaluates whether `token` is permitted for `host`:
    /// - `Some(true)` if `token` has an explicit host binding matching `host`,
    /// - `Some(false)` if `token` has an explicit host binding that does NOT match `host`,
    /// - `None` if `token` has no explicit host binding registered in this map.
    #[must_use]
    pub fn is_token_allowed_for_host(&self, token: &str, host: &str) -> Option<bool> {
        let patterns = self.allowed_hosts_for_token(token)?;
        if patterns.is_empty() {
            return Some(false);
        }
        let clean_host = host.trim().trim_end_matches('.').to_ascii_lowercase();
        let matched = patterns.iter().any(|pattern| {
            if pattern == "*" {
                return false;
            }
            let suffix = pattern.strip_prefix("*.").unwrap_or(pattern.as_str());
            clean_host == suffix || clean_host.ends_with(&format!(".{suffix}"))
        });
        Some(matched)
    }
}

/// Execution context passed into [`crate::tool::Tool::execute`] / [`crate::tool::Tool::execute_with_ctx`] (`L75.C.1`).
#[derive(Debug, Clone)]
pub struct ToolCtx {
    /// Bounded channel sink receiving live [`ToolStreamEvent`] frames.
    pub sink: mpsc::Sender<ToolStreamEvent>,
    /// Cooperative cancellation token scoped to this specific tool invocation.
    pub token: CancellationToken,
    /// Sandboxed workspace root and path containment context.
    pub workspace: Arc<WorkspaceContext>,
    /// Optional active agent run identifier owning this tool invocation (`L80.I.1`).
    pub run_id: Option<String>,
    /// Optional tool invocation identifier (`call_...`, `L92.B.1`).
    pub tool_call_id: Option<String>,
    /// Optional terminal execution sink for live output mirroring (`L92.B.1`).
    pub terminal_sink: Option<Arc<dyn crate::terminal::TerminalExecutionSink>>,
    /// Optional session-scoped [`llm_tool::SurrogateVault`] for host-pinned `<surrogate:kind:id>` tokens.
    pub surrogate_vault: Option<llm_tool::SurrogateVault>,
    /// Optional per-token hostname bindings restricting outbound `<surrogate:kind:id>` resolution (`SEC-14`).
    pub surrogate_host_bindings: Option<SurrogateHostBindings>,
}

impl ToolCtx {
    /// Creates a new [`ToolCtx`] with an explicit stream sink, cancellation token, and workspace.
    #[must_use]
    pub const fn new(
        sink: mpsc::Sender<ToolStreamEvent>,
        token: CancellationToken,
        workspace: Arc<WorkspaceContext>,
    ) -> Self {
        Self {
            sink,
            token,
            workspace,
            run_id: None,
            tool_call_id: None,
            terminal_sink: None,
            surrogate_vault: None,
            surrogate_host_bindings: None,
        }
    }

    /// Creates a default [`ToolCtx`] with a fresh channel and token for tests or standalone calls,
    /// returning both the context and the stream receiver.
    #[must_use]
    pub fn with_channel(
        token: CancellationToken,
        workspace: Arc<WorkspaceContext>,
    ) -> (Self, mpsc::Receiver<ToolStreamEvent>) {
        let (sink, rx) = mpsc::channel(DEFAULT_TOOL_STREAM_CAPACITY);
        (
            Self {
                sink,
                token,
                workspace,
                run_id: None,
                tool_call_id: None,
                terminal_sink: None,
                surrogate_vault: None,
                surrogate_host_bindings: None,
            },
            rx,
        )
    }

    /// Attaches the active agent `run_id` to this [`ToolCtx`] (`L80.I.1`).
    #[must_use]
    pub fn with_run_id(mut self, run_id: impl Into<String>) -> Self {
        self.run_id = Some(run_id.into());
        self
    }

    /// Attaches the tool invocation `tool_call_id` to this [`ToolCtx`] (`L92.B.1`).
    #[must_use]
    pub fn with_tool_call_id(mut self, tool_call_id: impl Into<String>) -> Self {
        self.tool_call_id = Some(tool_call_id.into());
        self
    }

    /// Attaches an optional [`crate::terminal::TerminalExecutionSink`] to this [`ToolCtx`] (`L92.B.1`).
    #[must_use]
    pub fn with_terminal_sink(
        mut self,
        sink: Arc<dyn crate::terminal::TerminalExecutionSink>,
    ) -> Self {
        self.terminal_sink = Some(sink);
        self
    }

    /// Attaches a session-scoped [`llm_tool::SurrogateVault`] to this [`ToolCtx`].
    #[must_use]
    pub fn with_surrogate_vault(mut self, vault: llm_tool::SurrogateVault) -> Self {
        self.surrogate_vault = Some(vault);
        self
    }

    /// Attaches an optional session-scoped [`llm_tool::SurrogateVault`] to this [`ToolCtx`].
    #[must_use]
    pub fn with_optional_surrogate_vault(
        mut self,
        vault: Option<llm_tool::SurrogateVault>,
    ) -> Self {
        if vault.is_some() {
            self.surrogate_vault = vault;
        }
        self
    }

    /// Attaches [`SurrogateHostBindings`] to this [`ToolCtx`] (`SEC-14`).
    #[must_use]
    pub fn with_surrogate_host_bindings(mut self, bindings: SurrogateHostBindings) -> Self {
        self.surrogate_host_bindings = Some(bindings);
        self
    }

    /// Returns a reference to the attached [`llm_tool::SurrogateVault`], if any.
    #[must_use]
    pub const fn surrogate_vault(&self) -> Option<&llm_tool::SurrogateVault> {
        self.surrogate_vault.as_ref()
    }

    /// Mints an opaque [`llm_tool::SurrogateHandle`] (`<surrogate:kind:id>`) in this context's vault.
    ///
    /// # Errors
    /// Returns [`ToolError`] if no [`llm_tool::SurrogateVault`] is attached or if `kind`/`raw_value` is invalid.
    pub fn mint_surrogate(
        &self,
        kind: &str,
        raw_value: impl Into<String>,
    ) -> Result<llm_tool::SurrogateHandle, ToolError> {
        let Some(ref vault) = self.surrogate_vault else {
            return Err(ToolError::Internal {
                name: crate::types::ToolName::new(SURROGATE_VAULT_TOOL_NAME),
                message: "ToolCtx::mint_surrogate called without an attached SurrogateVault"
                    .to_owned(),
            });
        };
        vault
            .mint(kind, raw_value)
            .map_err(|err| ToolError::InvalidArgs {
                name: crate::types::ToolName::new(SURROGATE_VAULT_TOOL_NAME),
                reason: err.to_string(),
            })
    }

    /// Resolves all `<surrogate:kind:id>` tokens in `input` fail-closed against this context's vault.
    ///
    /// # Errors
    /// Returns [`ToolError::PermissionDenied`] if `input` contains any unknown, forged, or malformed surrogate token.
    pub fn resolve_surrogates(
        &self,
        tool_name: &crate::types::ToolName,
        input: &str,
    ) -> Result<String, ToolError> {
        resolve_ambient_surrogates_in_str(tool_name, input, self.surrogate_vault.as_ref())
    }

    /// Redacts any minted raw values occurring in `output` back into `<surrogate:kind:id>` tokens,
    /// returning [`std::borrow::Cow::Borrowed`] with zero overhead when no vault is attached.
    #[must_use]
    pub fn redact_surrogates<'a>(&self, output: &'a str) -> std::borrow::Cow<'a, str> {
        redact_with_surrogate_vault(self.surrogate_vault.as_ref(), output)
    }

    /// Emits a [`ToolStreamEvent`] through the bounded [`Self::sink`] channel after clamping
    /// the frame payload to [`MAX_TOOL_STREAM_FRAME_BYTES`], applying cooperative backpressure
    /// when the downstream consumer is full (`L81.F`).
    ///
    /// # Errors
    /// Returns [`mpsc::error::SendError`] if the stream receiver has been dropped.
    pub async fn emit_governed(
        &self,
        event: ToolStreamEvent,
    ) -> Result<(), mpsc::error::SendError<ToolStreamEvent>> {
        let mut gov = ToolStreamGovernor::default();
        let clamped = gov.clamp_event(event);
        self.sink.send(clamped).await
    }
}

/// Byte-budget governor and coalescing ring-buffer controller for live tool streams (`L81.F`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolStreamGovernor {
    max_buffer_bytes: usize,
    max_frame_bytes: usize,
    retained_bytes: usize,
    total_emitted_bytes: u64,
    dropped_or_truncated_bytes: u64,
    evicted_frames: u64,
}

impl Default for ToolStreamGovernor {
    fn default() -> Self {
        Self::new(MAX_TOOL_STREAM_BUFFER_BYTES, MAX_TOOL_STREAM_FRAME_BYTES)
    }
}

impl ToolStreamGovernor {
    /// Creates a new [`ToolStreamGovernor`] with explicit buffer and per-frame byte limits.
    #[must_use]
    pub const fn new(max_buffer_bytes: usize, max_frame_bytes: usize) -> Self {
        Self {
            max_buffer_bytes,
            max_frame_bytes,
            retained_bytes: 0,
            total_emitted_bytes: 0,
            dropped_or_truncated_bytes: 0,
            evicted_frames: 0,
        }
    }

    /// Current byte count retained in the governed ring buffer.
    #[must_use]
    pub const fn retained_bytes(&self) -> usize {
        self.retained_bytes
    }

    /// Configured maximum byte budget for the governed ring buffer.
    #[must_use]
    pub const fn max_buffer_bytes(&self) -> usize {
        self.max_buffer_bytes
    }

    /// Configured maximum byte size of a single frame.
    #[must_use]
    pub const fn max_frame_bytes(&self) -> usize {
        self.max_frame_bytes
    }

    /// Total raw bytes observed across all governed stream events.
    #[must_use]
    pub const fn total_emitted_bytes(&self) -> u64 {
        self.total_emitted_bytes
    }

    /// Total bytes dropped via frame truncation or ring-buffer eviction.
    #[must_use]
    pub const fn dropped_or_truncated_bytes(&self) -> u64 {
        self.dropped_or_truncated_bytes
    }

    /// Number of older frames evicted to stay within `max_buffer_bytes`.
    #[must_use]
    pub const fn evicted_frames(&self) -> u64 {
        self.evicted_frames
    }

    /// Clamps a single [`ToolStreamEvent`] so its text payload never exceeds `max_frame_bytes`.
    #[must_use]
    pub fn clamp_event(&mut self, event: ToolStreamEvent) -> ToolStreamEvent {
        let raw_len = event.text().len();
        self.total_emitted_bytes = self.total_emitted_bytes.saturating_add(raw_len as u64);
        if raw_len <= self.max_frame_bytes {
            return event;
        }
        let cut = floor_utf8_boundary(event.text(), self.max_frame_bytes);
        let dropped = raw_len.saturating_sub(cut);
        self.dropped_or_truncated_bytes = self
            .dropped_or_truncated_bytes
            .saturating_add(dropped as u64);
        let truncated_slice = event.text().get(..cut).unwrap_or("");
        match event {
            ToolStreamEvent::Stdout { timestamp_ms, .. } => ToolStreamEvent::Stdout {
                line: truncated_slice.to_owned(),
                timestamp_ms,
            },
            ToolStreamEvent::Stderr { timestamp_ms, .. } => ToolStreamEvent::Stderr {
                line: truncated_slice.to_owned(),
                timestamp_ms,
            },
            ToolStreamEvent::Progress { timestamp_ms, .. } => ToolStreamEvent::Progress {
                message: truncated_slice.to_owned(),
                timestamp_ms,
            },
        }
    }

    /// Inserts `item` of size `item_bytes` into `ring`, evicting the oldest entries until
    /// `retained_bytes <= max_buffer_bytes` and `ring.len <= MAX_TOOL_STREAM_RETAINED_EVENTS`.
    pub fn push_bounded<T>(
        &mut self,
        ring: &mut std::collections::VecDeque<(usize, T)>,
        item_bytes: usize,
        item: T,
    ) {
        let effective_bytes = item_bytes.min(self.max_buffer_bytes);
        while (!ring.is_empty()
            && self.retained_bytes.saturating_add(effective_bytes) > self.max_buffer_bytes)
            || ring.len() >= MAX_TOOL_STREAM_RETAINED_EVENTS
        {
            if let Some((evicted_len, _)) = ring.pop_front() {
                self.retained_bytes = self.retained_bytes.saturating_sub(evicted_len);
                self.evicted_frames = self.evicted_frames.saturating_add(1);
                self.dropped_or_truncated_bytes = self
                    .dropped_or_truncated_bytes
                    .saturating_add(evicted_len as u64);
            }
        }
        self.retained_bytes = self.retained_bytes.saturating_add(effective_bytes);
        ring.push_back((effective_bytes, item));
    }
}

#[must_use]
const fn floor_utf8_boundary(text: &str, max_bytes: usize) -> usize {
    if max_bytes >= text.len() {
        return text.len();
    }
    let mut idx = max_bytes;
    while idx > 0 && !text.is_char_boundary(idx) {
        idx = idx.saturating_sub(1);
    }
    idx
}

mod surrogate_scope;
pub use surrogate_scope::*;
pub(crate) use surrogate_scope::{
    verify_json_surrogates_allowed_for_host, verify_surrogates_allowed_for_host,
};
