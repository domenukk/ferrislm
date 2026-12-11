//! Strongly typed identifiers, records, metadata, and enums for Flm Chat.

use std::{fmt, ops::Deref};

pub use flm_agent::{
    ApprovalId, BranchId, ConfigFingerprint, ConversationId, ExecutionPath, MalformedIdError,
    MessageId, RoutingReason, SessionId, TokenCount, ToolCallId, ToolName, TurnId, is_valid_id_str,
};
use serde::{Deserialize, Serialize};

use crate::error::ChatError;
pub use crate::{
    model_card::{
        BoundChatMessage, ModelBinding, ModelCardBackendKind, fork_branch_for_regenerate,
        parse_composer_model_pin,
    },
    run::RunId,
};

/// Default limit of items per paged query.
pub const DEFAULT_PAGE_LIMIT: usize = 50;

/// Default frequency (in completed turns) between conversation tree snapshot saves.
pub const DEFAULT_SNAPSHOT_INTERVAL_TURNS: usize = 10;

/// Default channel buffer capacity for event and actor streams.
pub const DEFAULT_CHANNEL_CAPACITY: usize = 64;

/// Built-in preset name for general assistant.
pub const PRESET_NAME_ASSISTANT: &str = "assistant";

/// Initial branch identifier assigned to the first root message of a conversation.
pub const INITIAL_ROOT_BRANCH_ID: &str = "b_1";

/// Default identifier for an unbranched root conversation before nodes are added.
pub const DEFAULT_BRANCH_ID: &str = INITIAL_ROOT_BRANCH_ID;

/// String discriminator for stop finish reason.
pub const FINISH_REASON_STOP: &str = "stop";

/// String discriminator for length finish reason.
pub const FINISH_REASON_LENGTH: &str = "length";

/// String discriminator for tool calls finish reason.
pub const FINISH_REASON_TOOL_CALLS: &str = "tool_calls";

/// String discriminator for cancelled finish reason.
pub const FINISH_REASON_CANCELLED: &str = "cancelled";

/// String discriminator for error finish reason.
pub const FINISH_REASON_ERROR: &str = "error";

/// String discriminator for the canonical `.flm.jsonl` trajectory export format.
pub const EXPORT_FORMAT_JSONL: &str = "jsonl";

/// String discriminator for Markdown export format.
pub const EXPORT_FORMAT_MARKDOWN: &str = "markdown";

/// Short alias accepted by `/export md`.
pub const EXPORT_FORMAT_MARKDOWN_SHORT: &str = "md";

/// String discriminator for single-use tool approval.
pub const APPROVAL_ALLOW_ONCE: &str = "allow_once";

/// String discriminator for session-wide tool approval.
pub const APPROVAL_ALLOW_CONVERSATION: &str = "allow_conversation";

/// String discriminator for tool denial.
pub const APPROVAL_DENY: &str = "deny";

/// Events log filename within conversation directory.
pub const FILE_EVENTS: &str = "events.jsonl";

/// Tree snapshot filename within conversation directory.
pub const FILE_SNAPSHOT: &str = "snapshot.json";

/// Global index filename within store directory.
pub const FILE_INDEX: &str = "index.json";

/// Conversations directory name within store directory.
pub const DIR_CONVERSATIONS: &str = "conversations";

/// Strong newtype for event identifiers.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct EventId(pub String);

impl EventId {
    /// Creates a new event identifier.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Generates a new random event identifier.
    #[must_use]
    pub fn generate() -> Self {
        Self(uuid::Uuid::new_v4().to_string())
    }

    /// Accesses the underlying string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Deref for EventId {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<str> for EventId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for EventId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Strong newtype for preset identifiers.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PresetId(pub String);

impl PresetId {
    /// Creates a new preset identifier.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Returns the built-in assistant preset ID.
    #[must_use]
    pub fn assistant() -> Self {
        Self(PRESET_NAME_ASSISTANT.to_owned())
    }

    /// Accesses the underlying string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Deref for PresetId {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<str> for PresetId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl TryFrom<&str> for PresetId {
    type Error = ChatError;

    fn try_from(s: &str) -> Result<Self, Self::Error> {
        if is_valid_id_str(s) {
            Ok(Self(s.to_owned()))
        } else {
            Err(ChatError::MalformedId {
                details: format!(
                    "malformed PresetId '{s}': must not be empty or contain null bytes"
                ),
            })
        }
    }
}

impl TryFrom<String> for PresetId {
    type Error = ChatError;

    fn try_from(s: String) -> Result<Self, Self::Error> {
        if is_valid_id_str(&s) {
            Ok(Self(s))
        } else {
            Err(ChatError::MalformedId {
                details: format!(
                    "malformed PresetId '{s}': must not be empty or contain null bytes"
                ),
            })
        }
    }
}

impl fmt::Display for PresetId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl Default for PresetId {
    fn default() -> Self {
        Self::assistant()
    }
}

/// User approval decision for interactive tool execution requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalDecision {
    /// Allow this single execution only.
    AllowOnce,
    /// Allow this tool for the remainder of the conversation.
    AllowConversation,
    /// Deny tool execution.
    Deny,
}

impl ApprovalDecision {
    /// Returns the static string representation of the decision.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AllowOnce => APPROVAL_ALLOW_ONCE,
            Self::AllowConversation => APPROVAL_ALLOW_CONVERSATION,
            Self::Deny => APPROVAL_DENY,
        }
    }

    /// Returns `true` if the tool call was approved.
    #[must_use]
    pub const fn is_allowed(self) -> bool {
        matches!(self, Self::AllowOnce | Self::AllowConversation)
    }
}

impl fmt::Display for ApprovalDecision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Format selector for conversation export.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportFormat {
    /// Canonical lossless `.flm.jsonl` trajectory (all branches, tool call IDs, re-importable).
    Jsonl,
    /// Rendered Markdown document along the active cursor branch.
    Markdown,
}

impl ExportFormat {
    /// Returns the static string representation of the export format.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Jsonl => EXPORT_FORMAT_JSONL,
            Self::Markdown => EXPORT_FORMAT_MARKDOWN,
        }
    }
}

impl fmt::Display for ExportFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Status of a conversation turn in `flm-chat`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnExecutionStatus {
    /// Turn is currently executing / streaming.
    Streaming,
    /// Turn completed normally.
    Completed,
    /// Turn was stopped/cancelled by the user.
    StoppedByUser,
    /// Turn failed with an error.
    Failed,
    /// Turn was interrupted by crash, restart, or degradation policy (`L69.E.3`).
    Interrupted,
}

impl TurnExecutionStatus {
    /// Returns the static string representation of the execution status.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Streaming => "streaming",
            Self::Completed => "completed",
            Self::StoppedByUser => "stopped_by_user",
            Self::Failed => "failed",
            Self::Interrupted => "interrupted",
        }
    }

    /// Returns `true` if the turn is actively streaming.
    #[must_use]
    pub const fn is_streaming(self) -> bool {
        matches!(self, Self::Streaming)
    }

    /// Returns `true` if the turn completed normally.
    #[must_use]
    pub const fn is_completed(self) -> bool {
        matches!(self, Self::Completed)
    }

    /// Returns `true` if the turn was stopped by the user.
    #[must_use]
    pub const fn is_stopped_by_user(self) -> bool {
        matches!(self, Self::StoppedByUser)
    }

    /// Returns `true` if the turn failed.
    #[must_use]
    pub const fn is_failed(self) -> bool {
        matches!(self, Self::Failed)
    }

    /// Returns `true` if the turn was interrupted.
    #[must_use]
    pub const fn is_interrupted(self) -> bool {
        matches!(self, Self::Interrupted)
    }
}

impl fmt::Display for TurnExecutionStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Reason a turn or token generation stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    /// Naturally reached end of sequence or stop token.
    Stop,
    /// Reached maximum token budget.
    Length,
    /// Model emitted tool call requests.
    ToolCalls,
    /// Turn was explicitly stopped/cancelled by user or client.
    Cancelled,
    /// Turn stopped due to runtime or tool execution error.
    Error,
}

impl FinishReason {
    /// Returns the static string representation of the finish reason.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Stop => FINISH_REASON_STOP,
            Self::Length => FINISH_REASON_LENGTH,
            Self::ToolCalls => FINISH_REASON_TOOL_CALLS,
            Self::Cancelled => FINISH_REASON_CANCELLED,
            Self::Error => FINISH_REASON_ERROR,
        }
    }
}

impl fmt::Display for FinishReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Token usage accounting for a completed turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct Usage {
    /// Prompt tokens ingested during prefill.
    pub prompt_tokens: u32,
    /// Completion tokens generated during decode.
    pub completion_tokens: u32,
    /// Total tokens processed in turn.
    pub total_tokens: u32,
}

/// Per-turn performance telemetry counters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct TurnStats {
    /// Time to first token in milliseconds.
    #[serde(default)]
    pub ttft_ms: f32,
    /// Output decoding throughput in tokens per second.
    #[serde(default)]
    pub decode_tok_s: f32,
    /// Total wall duration of the turn in milliseconds.
    #[serde(default)]
    pub total_duration_ms: f32,
    /// Number of tool invocations performed during this turn.
    #[serde(default)]
    pub tool_call_count: u32,
    /// Number of completion tokens generated in this turn.
    #[serde(default)]
    pub tokens_generated: u32,
    /// Number of prompt tokens ingested during prefill.
    #[serde(default)]
    pub prompt_tokens: u32,
}

/// Real-time live inference telemetry frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct StatsFrame {
    /// Current decoding rate in tokens per second.
    pub tokens_per_second: f32,
    /// Current time to first token in milliseconds.
    pub ttft_ms: f32,
    /// Average inter-token latency in milliseconds.
    pub inter_token_latency_ms: f32,
    /// Median inter-token latency in milliseconds (p50).
    #[serde(default)]
    pub inter_token_latency_p50_ms: f32,
    /// 95th-percentile inter-token latency in milliseconds (p95).
    #[serde(default)]
    pub inter_token_latency_p95_ms: f32,
    /// Prefill throughput in tokens per second.
    #[serde(default)]
    pub prefill_tokens_per_second: f32,
    /// Number of active conversation sessions in memory.
    pub active_sessions: usize,
    /// Current generation queue depth.
    pub queue_depth: usize,
    /// Prompt tokens ingested in the most recent turn.
    #[serde(default)]
    pub turn_tokens_in: u32,
    /// Completion tokens generated in the most recent turn.
    #[serde(default)]
    pub turn_tokens_out: u32,
    /// Total tokens processed in the most recent turn.
    #[serde(default)]
    pub turn_tokens_total: u32,
    /// Cumulative prompt tokens in the current conversation.
    #[serde(default)]
    pub conv_tokens_in: u32,
    /// Cumulative completion tokens in the current conversation.
    #[serde(default)]
    pub conv_tokens_out: u32,
    /// Cumulative total tokens in the current conversation.
    #[serde(default)]
    pub conv_tokens_total: u32,
    /// Lifetime prompt tokens processed across all conversations.
    #[serde(default)]
    pub lifetime_tokens_in: u64,
    /// Lifetime completion tokens processed across all conversations.
    #[serde(default)]
    pub lifetime_tokens_out: u64,
    /// Lifetime total tokens processed across all conversations.
    #[serde(default)]
    pub lifetime_tokens_total: u64,
    /// Active context tokens in use.
    #[serde(default)]
    pub context_used: u32,
    /// Context window limit/budget as a typed tri-state (`ContextCapacity`).
    #[serde(default)]
    pub context_budget: flm_common::ContextCapacity,
    /// Number of context compaction events executed.
    #[serde(default)]
    pub compaction_count: u32,
    /// Cumulative memory reclaimed by compactions in bytes.
    #[serde(default)]
    pub memory_reclaimed_bytes: u64,
    /// Current host process peak RSS in bytes.
    #[serde(default)]
    pub host_rss_bytes: u64,
}

/// Canonical `<SYSTEM>` notice injected when prompt text was transcribed via Speech-to-Text (host `speech_to_text` plugin).
///
/// Explicitly instructs the agent that the prompt was transcribed from speech and may contain
/// misheard words, phonetic substitutions, homophones, or mis-transcribed codebase identifiers.
pub const SPEECH_TO_TEXT_SYSTEM_TAG: &str = "<SYSTEM> The following is speech to text and may be misheard, assume it might be a similar sounding word, homophone, or codebase identifier. </SYSTEM>";

/// MIME type prefix for image attachments.
pub const MIME_PREFIX_IMAGE: &str = "image/";
/// MIME type prefix for video attachments.
pub const MIME_PREFIX_VIDEO: &str = "video/";
/// MIME type prefix for audio attachments.
pub const MIME_PREFIX_AUDIO: &str = "audio/";

/// Provenance of a user message turn (`Typed`, `SpeechToText`, or `NativeMultimodalAudio`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "snake_case")]
pub enum InputProvenance {
    /// Standard keyboard/typed text input.
    #[default]
    Typed,
    /// Transcribed from microphone or audio file via Speech-to-Text (host `speech_to_text` plugin).
    SpeechToText,
    /// Sent directly as native audio waveform/tokens to an audio-capable multimodal model (`supports_audio == true`).
    NativeMultimodalAudio,
}

/// Content-addressed attachment metadata reference.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttachmentRef {
    /// SHA-256 hex digest of attachment data.
    pub hash: String,
    /// Original file name.
    pub name: String,
    /// MIME type.
    pub mime_type: String,
    /// File size in bytes.
    pub size_bytes: u64,
}

impl AttachmentRef {
    /// Returns `true` if this attachment is an image (`image/*`).
    #[must_use]
    pub fn is_image(&self) -> bool {
        self.mime_type.starts_with(MIME_PREFIX_IMAGE)
    }

    /// Returns `true` if this attachment is a video (`video/*`).
    #[must_use]
    pub fn is_video(&self) -> bool {
        self.mime_type.starts_with(MIME_PREFIX_VIDEO)
    }

    /// Returns `true` if this attachment is a voice or audio file (`audio/*`).
    #[must_use]
    pub fn is_audio(&self) -> bool {
        self.mime_type.starts_with(MIME_PREFIX_AUDIO)
    }

    /// Converts this attachment reference to a tokenizer [`flm_tokenizer::ContentPart`].
    ///
    /// # Errors
    /// Returns [`ChatError::MalformedId`] if the hash cannot be parsed as a 32-byte [`flm_tokenizer::MediaRef`],
    /// or [`ChatError::InvalidArgument`] if the MIME type is unsupported for media content parts.
    pub fn to_content_part(&self) -> Result<flm_tokenizer::ContentPart, ChatError> {
        let media_ref =
            flm_tokenizer::MediaRef::from_hex(&self.hash).map_err(|e| ChatError::MalformedId {
                details: format!("invalid attachment hash {}: {e}", self.hash),
            })?;
        if self.is_image() {
            Ok(flm_tokenizer::ContentPart::Image(media_ref))
        } else if self.is_video() {
            Ok(flm_tokenizer::ContentPart::Video(media_ref))
        } else if self.is_audio() {
            Ok(flm_tokenizer::ContentPart::Audio(media_ref))
        } else {
            Err(ChatError::InvalidArgument {
                reason: format!(
                    "unsupported MIME type for media content part: {}",
                    self.mime_type
                ),
            })
        }
    }
}

/// Measured wall-clock execution time of one tool call, persisted on the message node that
/// holds its [`flm_agent::ContentPart::ToolResult`] so reloaded history can show real durations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallTiming {
    /// Tool call identifier matching the `ToolCall` / `ToolResult` content parts.
    pub id: ToolCallId,
    /// Execution duration in milliseconds, as reported by [`crate::events::ChatEvent::ToolResult`].
    pub duration_ms: u64,
}

impl ToolCallTiming {
    /// Builds a timing record for `id`, clamping `duration` at `u64::MAX` milliseconds.
    #[must_use]
    pub const fn from_duration(id: ToolCallId, duration: std::time::Duration) -> Self {
        let duration_ms = duration
            .as_secs()
            .saturating_mul(1_000)
            .saturating_add(duration.subsec_millis() as u64);
        Self { id, duration_ms }
    }
}

/// Inline line-level code review comment attached by the user from the File/Diff Inspector.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LineCommentAnchor {
    /// Canonical workspace-relative or file path (e.g., `"crates/flm-stream/src/slots.rs"`).
    pub file_path: String,
    /// 1-indexed line number in the file or diff hunk.
    pub line_number: usize,
    /// Optional source/diff line snippet at `line_number`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line_content: Option<String>,
    /// User's comment/instruction anchored to `(file_path, line_number)`.
    pub comment: String,
}

impl LineCommentAnchor {
    /// Wraps `value` in the shortest `CommonMark` backtick fence that does not appear inside `value`.
    #[must_use]
    fn wrap_inline_code_span(value: &str) -> String {
        let mut max_run = 0usize;
        let mut current_run = 0usize;
        for ch in value.chars() {
            if ch == '`' {
                current_run += 1;
                if current_run > max_run {
                    max_run = current_run;
                }
            } else {
                current_run = 0;
            }
        }
        let fence = "`".repeat(max_run + 1);
        let needs_padding = max_run > 0
            && (value.starts_with('`')
                || value.ends_with('`')
                || value.starts_with(' ')
                || value.ends_with(' '));
        if needs_padding {
            format!("{fence} {value} {fence}")
        } else {
            format!("{fence}{value}{fence}")
        }
    }

    /// Formats a possibly multi-line comment body so continuation lines stay indented under the item.
    #[must_use]
    fn format_comment_body(comment: &str) -> String {
        let trimmed = comment.trim().replace("\r\n", "\n").replace('\r', "\n");
        let mut lines = trimmed.split('\n');
        let Some(first) = lines.next() else {
            return String::new();
        };
        let mut out = first.to_owned();
        for continuation in lines {
            out.push_str("\n    ");
            out.push_str(continuation);
        }
        out
    }

    /// Normalizes a single-line span (`file_path` or `line_content`) by collapsing `\r\n`, `\r`, and `\n` into spaces.
    #[must_use]
    fn sanitize_single_line_span(raw: &str) -> String {
        raw.trim().replace("\r\n", "\n").replace(['\r', '\n'], " ")
    }

    /// Formats this line comment anchor into a markdown-structured XML entry for the agent context.
    #[must_use]
    pub fn format_for_prompt(&self) -> String {
        let safe_path = Self::sanitize_single_line_span(&self.file_path);
        let wrapped_path = Self::wrap_inline_code_span(&safe_path);
        let formatted_comment = Self::format_comment_body(&self.comment);
        let safe_line = self.line_number.max(1);
        match &self.line_content {
            Some(code) if !code.trim().is_empty() => {
                let single_line_code = Self::sanitize_single_line_span(code);
                let wrapped_code = Self::wrap_inline_code_span(&single_line_code);
                format!(
                    "- file: {wrapped_path}, line: {safe_line}\n  code: {wrapped_code}\n  comment: {formatted_comment}"
                )
            }
            _ => {
                format!("- file: {wrapped_path}, line: {safe_line}\n  comment: {formatted_comment}")
            }
        }
    }
}

/// User input payload submitted to start or continue a turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UserInput {
    /// Main user prompt text.
    pub text: String,
    /// Optional attachment references.
    #[serde(default)]
    pub attachments: Vec<AttachmentRef>,
    /// Optional inline line-level code/diff comments (`(filename, line)` anchors).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub line_comments: Vec<LineCommentAnchor>,
    /// Optional explicit reasoning (`<think>`) override for this turn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_thinking: Option<bool>,
    /// Optional explicit model override selected for this message turn (e.g., `"edge0-8b"` or `"edge0-35b"`).
    /// Must be permitted by the user's `allowed_models` configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_override: Option<String>,
    /// Provenance of the user input (`Typed`, `SpeechToText`, or `NativeMultimodalAudio`).
    #[serde(default)]
    pub input_provenance: InputProvenance,
}

impl UserInput {
    /// Creates a simple text-only user input.
    #[must_use]
    pub fn text(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            attachments: Vec::new(),
            line_comments: Vec::new(),
            enable_thinking: None,
            model_override: None,
            input_provenance: InputProvenance::Typed,
        }
    }

    /// Creates a user input transcribed via Speech-to-Text (host `speech_to_text` plugin).
    #[must_use]
    pub fn speech_to_text(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            attachments: Vec::new(),
            line_comments: Vec::new(),
            enable_thinking: None,
            model_override: None,
            input_provenance: InputProvenance::SpeechToText,
        }
    }

    /// Creates user input with attachments.
    #[must_use]
    pub fn with_attachments(text: impl Into<String>, attachments: Vec<AttachmentRef>) -> Self {
        Self {
            text: text.into(),
            attachments,
            line_comments: Vec::new(),
            enable_thinking: None,
            model_override: None,
            input_provenance: InputProvenance::Typed,
        }
    }

    /// Sets an explicit model override for this turn (`"edge0-8b"`, `"edge0-35b"`, etc.).
    #[must_use]
    pub fn with_model_override(mut self, model_id: impl Into<String>) -> Self {
        self.model_override = Some(model_id.into());
        self
    }

    /// Attaches inline `(file_path, line_number)` review comments to this user turn.
    #[must_use]
    pub fn with_line_comments(mut self, comments: Vec<LineCommentAnchor>) -> Self {
        self.line_comments = comments;
        self
    }

    /// Sets explicit thinking override.
    #[must_use]
    pub const fn with_thinking(mut self, enable_thinking: bool) -> Self {
        self.enable_thinking = Some(enable_thinking);
        self
    }

    /// Sets explicit input provenance (`Typed`, `SpeechToText`, or `NativeMultimodalAudio`).
    #[must_use]
    pub const fn with_provenance(mut self, provenance: InputProvenance) -> Self {
        self.input_provenance = provenance;
        self
    }

    /// Returns the effective prompt text sent to the LLM.
    ///
    /// Automatically prepends [`SPEECH_TO_TEXT_SYSTEM_TAG`] when `input_provenance == InputProvenance::SpeechToText`
    /// and `<code_review_comments>` when `line_comments` are attached.
    #[must_use]
    pub fn effective_prompt_text(&self) -> String {
        const SYSTEM_TAG_OPEN: &str = "<SYSTEM>";
        let mut sections = Vec::new();
        if self.input_provenance == InputProvenance::SpeechToText
            && !self.text.trim().is_empty()
            && !self.text.contains(SYSTEM_TAG_OPEN)
        {
            sections.push(SPEECH_TO_TEXT_SYSTEM_TAG.to_owned());
        }
        if !self.line_comments.is_empty() {
            let formatted_entries: Vec<String> = self
                .line_comments
                .iter()
                .map(LineCommentAnchor::format_for_prompt)
                .collect();
            let already_present = formatted_entries
                .iter()
                .all(|entry| self.text.contains(entry));
            if !already_present {
                let formatted = formatted_entries.join("\n");
                sections.push(format!(
                    "<code_review_comments>\n{formatted}\n</code_review_comments>"
                ));
            }
        }
        if !self.text.trim().is_empty() {
            sections.push(self.text.trim().to_owned());
        }
        if sections.is_empty() {
            self.text.clone()
        } else {
            sections.join("\n")
        }
    }

    /// Validates that attached images or audio files are supported by the target model's capabilities.
    ///
    /// Checks `supports_vision` and `supports_audio` or `InputProvenance::SpeechToText`.
    ///
    /// # Errors
    /// Returns [`ChatError::UnsupportedModality`] if an image is attached when `supports_vision == false`,
    /// or if raw audio is attached when `supports_audio == false` without Speech-to-Text transcription.
    pub fn validate_modalities(
        &self,
        model: &str,
        supports_vision: bool,
        supports_audio: bool,
    ) -> Result<(), ChatError> {
        for att in &self.attachments {
            if att.is_image() && !supports_vision {
                return Err(ChatError::UnsupportedModality {
                    model: model.to_owned(),
                    modality: att.mime_type.clone(),
                    reason: "active model does not support vision/image inputs; switch to a multimodal checkpoint (e.g. edge0-35b) or remove image attachments".to_owned(),
                });
            }
            if att.is_audio()
                && !supports_audio
                && self.input_provenance != InputProvenance::SpeechToText
            {
                return Err(ChatError::UnsupportedModality {
                    model: model.to_owned(),
                    modality: att.mime_type.clone(),
                    reason: "active model does not support native audio inputs; transcribe audio via Speech-to-Text (InputProvenance::SpeechToText) or switch to an audio-capable model".to_owned(),
                });
            }
        }
        Ok(())
    }

    /// Converts this composer user input into an engine/tokenizer [`flm_tokenizer::ChatMessage`].
    ///
    /// Preserves user prompt text (including code review comments and speech-to-text tag via
    /// [`Self::effective_prompt_text`]) and media attachments as [`flm_tokenizer::ContentPart`] items.
    ///
    /// # Errors
    /// Returns [`ChatError`] if any attachment digest cannot be parsed as a [`flm_tokenizer::MediaRef`].
    pub fn to_chat_message(&self) -> Result<flm_tokenizer::ChatMessage, ChatError> {
        let mut parts = Vec::new();
        let prompt_text = self.effective_prompt_text();
        if !prompt_text.is_empty() {
            parts.push(flm_tokenizer::ContentPart::Text(prompt_text));
        }
        for att in &self.attachments {
            parts.push(att.to_content_part()?);
        }
        if parts.is_empty() {
            parts.push(flm_tokenizer::ContentPart::Text(String::new()));
        }
        Ok(flm_tokenizer::ChatMessage::user(parts))
    }
}

/// Pagination parameters for listing operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Page {
    /// 0-based offset.
    pub offset: usize,
    /// Maximum number of items to return.
    pub limit: usize,
}

impl Page {
    /// Creates a page specification.
    #[must_use]
    pub const fn new(offset: usize, limit: usize) -> Self {
        Self { offset, limit }
    }
}

impl Default for Page {
    fn default() -> Self {
        Self {
            offset: 0,
            limit: DEFAULT_PAGE_LIMIT,
        }
    }
}

/// Lightweight summary metadata describing a conversation for list/search views.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConversationSummary {
    /// Unique conversation identifier.
    pub id: ConversationId,
    /// Human-readable title.
    pub title: String,
    /// Creation timestamp (UTC seconds).
    pub created_at: u64,
    /// Last update timestamp (UTC seconds).
    pub updated_at: u64,
    /// Total message node count across all branches.
    pub message_count: usize,
    /// Active branch identifier at the cursor.
    pub active_branch: BranchId,
    /// Preset used by this conversation.
    pub preset: PresetId,
    /// Monotonic UTC timestamp in milliseconds of the last user/assistant/tool activity (`L95.A.1`).
    #[serde(default)]
    pub last_activity_at_ms: u64,
    /// Whether the user has pinned this conversation to the top of the overview (`L95.A.1`).
    #[serde(default)]
    pub is_pinned: bool,
    /// Whether the user has archived this conversation out of the primary active list.
    #[serde(default)]
    pub is_archived: bool,
    /// Current real-time execution or human-decision state (`L95.A.1`).
    #[serde(default)]
    pub live_state: crate::overview::ConversationLiveState,
    /// Unread badge classification (`None`, `CompletedUnread`, `DecisionRequired`, `ErrorUnread`, `L95.C.1`).
    #[serde(default)]
    pub unread_badge: crate::overview::UnreadBadgeKind,
    /// Count of background turns that completed while this conversation was unfocused (`L95.C.1`).
    #[serde(default)]
    pub unread_turn_count: u32,
    /// UTC timestamp in milliseconds when the user last viewed/focused this conversation (`L95.C.1`).
    #[serde(default)]
    pub last_read_at_ms: u64,
    /// Single-line truncated preview of the latest message or pending decision (`L95.A.1`).
    #[serde(default)]
    pub last_message_preview: Option<String>,
    /// Last message identifier viewed/read in this conversation (`Track L95.C.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_read_message_id: Option<MessageId>,
    /// Cumulative prompt tokens processed for this conversation.
    #[serde(default)]
    pub total_prompt_tokens: u64,
    /// Cumulative completion tokens generated for this conversation.
    #[serde(default)]
    pub total_completion_tokens: u64,
    /// Average decoding speed in tokens per second.
    #[serde(default)]
    pub tokens_per_second: u32,
    /// Average time to first token in milliseconds.
    #[serde(default)]
    pub ttft_ms: u32,
}

/// Retrieves the current system time in UTC seconds.
#[must_use]
pub fn current_timestamp_secs() -> u64 {
    let now = time::OffsetDateTime::now_utc().unix_timestamp();
    match u64::try_from(now.max(0)) {
        Ok(secs) => secs,
        Err(err) => {
            tracing::warn!("system timestamp before unix epoch or overflowed u64: {err}");
            0
        }
    }
}

mod types_tail;
pub use types_tail::{
    ThinkingMode, current_timestamp_millis, current_timestamp_millis_i64, measure_attachment_tokens,
};
