#![forbid(unsafe_code)]
//! Domain model and structure mirrors for external types from `flm-chat` and `flm-agent`.

pub use flm_agent::{
    ContentPart, Permission, Role,
    terminal::{DiagnosticSeverity, DiagnosticSlice, TerminalBlockStatus},
};
use flm_chat::types::{BranchId, ConversationId, MessageId, PresetId, RunId, ToolCallId, TurnId};
pub use flm_chat::{
    McpRpcDirection, McpRpcLogEntry, SteerMode,
    catalogue::ModelStatus,
    queue::{QueueItemKind, QueueState, QueuedMessageItem, TurnQueueController},
    run::{
        ModelRef, RunPriority, RunSnapshot, RunSpec, RunStatus, SessionExecutionMode,
        SuspendReason, SwarmActivitySummary,
    },
    search::{ConversationSearchResult, HighlightOffset},
    session_state::{AdapterIdentity, ConversationPrefixLease, InFlightTurnRef, SessionState},
    trajectory_page::{TrajectoryMessage, TrajectoryPage},
    trajectory_view::HumanPromptAnchor,
    types::{
        ApprovalDecision, AttachmentRef, ConversationSummary, ExportFormat, FinishReason,
        InputProvenance, LineCommentAnchor, StatsFrame, ToolCallTiming, TurnExecutionStatus,
        TurnStats, Usage, UserInput,
    },
};
pub use flm_common::ContextCapacity;

/// Mirror of [`ContentPart`].
#[flutter_rust_bridge::frb(mirror(ContentPart))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum _ContentPart {
    /// Standard text part.
    Text(String),
    /// Output from a reasoning channel.
    Reasoning(String),
    /// Request to call a tool.
    ToolCall {
        /// Type-safe tool call ID.
        id: ToolCallId,
        /// Name of the tool.
        name: String,
        /// JSON-encoded arguments for the tool.
        arguments: String,
    },
    /// Result of a tool call.
    ToolResult {
        /// ID corresponding to the `ToolCall`.
        id: ToolCallId,
        /// String output of the tool.
        output: String,
        /// Whether the tool execution resulted in an error.
        is_error: bool,
    },
}

/// Mirror of [`HumanPromptAnchor`].
#[flutter_rust_bridge::frb(mirror(HumanPromptAnchor))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct _HumanPromptAnchor {
    /// Unique identifier of the user prompt message node.
    pub message_id: MessageId,
    /// 1-indexed human turn number along the active branch (`1, 2, ...`).
    pub turn_number: u32,
    /// 0-indexed message position in `ConversationTree::active_messages`.
    pub message_index: usize,
    /// First line snippet of the prompt.
    pub snippet: String,
    /// Number of tool execution steps occurring after this prompt before the next human prompt.
    pub following_tool_steps: u32,
}

/// Mirror of [`ToolCallTiming`].
#[flutter_rust_bridge::frb(mirror(ToolCallTiming))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct _ToolCallTiming {
    /// Tool call identifier matching the `ToolCall` / `ToolResult` content parts.
    pub id: ToolCallId,
    /// Execution duration in milliseconds.
    pub duration_ms: u64,
}

/// Mirror of [`TrajectoryMessage`].
#[flutter_rust_bridge::frb(mirror(TrajectoryMessage))]
#[derive(Debug, Clone, PartialEq)]
pub struct _TrajectoryMessage {
    /// Unique message identifier assigned by the Rust store.
    pub id: MessageId,
    /// Author role.
    pub role: Role,
    /// Ordered content parts (text, reasoning, tool calls, tool results).
    pub content: Vec<ContentPart>,
    /// Creation timestamp (Unix epoch seconds), if recorded.
    pub created_at_secs: Option<u64>,
    /// Model that produced the message (assistant turns only).
    pub model: Option<String>,
    /// Completion token count recorded at turn end, if known.
    pub completion_token_count: Option<u32>,
    /// Turn performance statistics recorded at turn end, if known.
    pub stats: Option<TurnStats>,
    /// Turn execution status recorded on the tree node.
    pub execution_status: Option<TurnExecutionStatus>,
    /// Content-addressed attachments referenced by this message.
    pub attachments: Vec<AttachmentRef>,
    /// Branch identifiers of all sibling nodes sharing this node's parent (including itself).
    pub sibling_branches: Vec<BranchId>,
    /// Index of this node within `sibling_branches`.
    pub active_sibling_index: usize,
    /// Canonical effective token count for this message.
    pub effective_tokens: u32,
    /// Measured execution durations of the tool calls answered in this message.
    pub tool_timings: Vec<ToolCallTiming>,
}

/// Mirror of [`TrajectoryPage`].
#[flutter_rust_bridge::frb(mirror(TrajectoryPage))]
#[derive(Debug, Clone, PartialEq)]
pub struct _TrajectoryPage {
    /// Messages in chronological order within `[start_index..end_index)`.
    pub messages: Vec<TrajectoryMessage>,
    /// Total number of messages in the active branch trajectory.
    pub total_messages: usize,
    /// Inclusive start index of `messages` within the full trajectory.
    pub start_index: usize,
    /// Exclusive end index of `messages` within the full trajectory.
    pub end_index: usize,
    /// Whether older messages exist before `start_index`.
    pub has_older: bool,
    /// Index of every human prompt in the trajectory for the jump bar.
    pub human_prompt_anchors: Vec<HumanPromptAnchor>,
    /// Total context token count across this trajectory page.
    pub total_tokens: u32,
}

/// Mirror of [`ApprovalDecision`].
#[flutter_rust_bridge::frb(mirror(ApprovalDecision))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum _ApprovalDecision {
    /// Allow this tool call once.
    AllowOnce,
    /// Allow this tool call for the remainder of the conversation.
    AllowConversation,
    /// Deny this tool call.
    Deny,
}

/// Mirror of [`ExportFormat`].
#[flutter_rust_bridge::frb(mirror(ExportFormat))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum _ExportFormat {
    /// Canonical lossless `.flm.jsonl` trajectory.
    Jsonl,
    /// Export as Markdown.
    Markdown,
}

/// Mirror of [`FinishReason`].
#[flutter_rust_bridge::frb(mirror(FinishReason))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum _FinishReason {
    /// Normal completion.
    Stop,
    /// Maximum token length reached.
    Length,
    /// Stopped for tool call execution.
    ToolCalls,
    /// Cancelled by user.
    Cancelled,
    /// Errored during turn execution.
    Error,
}

/// Mirror of [`Permission`].
#[flutter_rust_bridge::frb(mirror(Permission))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum _Permission {
    /// Pure computation without side effects.
    Pure,
    /// Read-only local file access.
    ReadLocal,
    /// Modifying local file access.
    WriteLocal,
    /// Network access.
    Network,
    /// Unrestricted or dangerous action.
    Dangerous,
    /// Mutating agent or system configuration (`agent.toml`).
    ConfigWrite,
}

/// Mirror of [`ModelStatus`].
#[flutter_rust_bridge::frb(mirror(ModelStatus))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum _ModelStatus {
    /// Ready for inference.
    Ready,
    /// Downloading model weights.
    Downloading,
    /// Repacking model files.
    Repacking,
    /// Failed to download or load.
    Failed,
}

/// Mirror of [`StatsFrame`].
#[flutter_rust_bridge::frb(mirror(StatsFrame))]
#[derive(Debug, Clone, PartialEq)]
pub struct _StatsFrame {
    /// Generation throughput in tokens per second.
    pub tokens_per_second: f32,
    /// Time to first token in milliseconds.
    pub ttft_ms: f32,
    /// Inter-token latency in milliseconds.
    pub inter_token_latency_ms: f32,
    /// Median inter-token latency in milliseconds (p50).
    pub inter_token_latency_p50_ms: f32,
    /// 95th-percentile inter-token latency in milliseconds (p95).
    pub inter_token_latency_p95_ms: f32,
    /// Prefill throughput in tokens per second.
    pub prefill_tokens_per_second: f32,
    /// Number of active sessions.
    pub active_sessions: usize,
    /// Queue depth of pending requests.
    pub queue_depth: usize,
    /// Prompt tokens ingested in the most recent turn.
    pub turn_tokens_in: u32,
    /// Completion tokens generated in the most recent turn.
    pub turn_tokens_out: u32,
    /// Total tokens processed in the most recent turn.
    pub turn_tokens_total: u32,
    /// Cumulative prompt tokens in the current conversation.
    pub conv_tokens_in: u32,
    /// Cumulative completion tokens in the current conversation.
    pub conv_tokens_out: u32,
    /// Cumulative total tokens in the current conversation.
    pub conv_tokens_total: u32,
    /// Lifetime prompt tokens processed across all conversations.
    pub lifetime_tokens_in: u64,
    /// Lifetime completion tokens processed across all conversations.
    pub lifetime_tokens_out: u64,
    /// Lifetime total tokens processed across all conversations.
    pub lifetime_tokens_total: u64,
    /// Active context tokens in use.
    pub context_used: u32,
    /// Context window limit/budget as a typed tri-state (`ContextCapacity`).
    pub context_budget: ContextCapacity,
    /// Number of context compaction events executed.
    pub compaction_count: u32,
    /// Cumulative memory reclaimed by compactions in bytes.
    pub memory_reclaimed_bytes: u64,
    /// Current host process peak RSS in bytes.
    pub host_rss_bytes: u64,
}

/// Mirror of [`Usage`].
#[flutter_rust_bridge::frb(mirror(Usage))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct _Usage {
    /// Number of prompt tokens processed.
    pub prompt_tokens: u32,
    /// Number of completion tokens generated.
    pub completion_tokens: u32,
    /// Total tokens consumed.
    pub total_tokens: u32,
}

/// Mirror of [`TurnStats`].
#[flutter_rust_bridge::frb(mirror(TurnStats))]
#[derive(Debug, Clone, PartialEq)]
pub struct _TurnStats {
    /// Time to first token in milliseconds.
    pub ttft_ms: f32,
    /// Decode throughput in tokens per second.
    pub decode_tok_s: f32,
    /// Total turn duration in milliseconds.
    pub total_duration_ms: f32,
    /// Total number of tool calls executed.
    pub tool_call_count: u32,
    /// Number of tokens generated.
    pub tokens_generated: u32,
    /// Number of prompt tokens.
    pub prompt_tokens: u32,
}

/// Mirror of [`AttachmentRef`].
#[flutter_rust_bridge::frb(mirror(AttachmentRef))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct _AttachmentRef {
    /// Content hash identifier.
    pub hash: String,
    /// Original file name.
    pub name: String,
    /// MIME type.
    pub mime_type: String,
    /// Size in bytes.
    pub size_bytes: u64,
}

/// Mirror of [`InputProvenance`].
#[flutter_rust_bridge::frb(mirror(InputProvenance))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum _InputProvenance {
    /// Standard keyboard/typed text input.
    Typed,
    /// Transcribed from microphone or audio file via Speech-to-Text.
    SpeechToText,
    /// Sent directly as native audio waveform/tokens to an audio-capable multimodal model.
    NativeMultimodalAudio,
}

/// Mirror of [`LineCommentAnchor`].
#[flutter_rust_bridge::frb(mirror(LineCommentAnchor))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct _LineCommentAnchor {
    /// Canonical workspace-relative or file path.
    pub file_path: String,
    /// 1-indexed line number in the file or diff hunk.
    pub line_number: usize,
    /// Optional source/diff line snippet at `line_number`.
    pub line_content: Option<String>,
    /// User's comment/instruction anchored to `(file_path, line_number)`.
    pub comment: String,
}

/// Mirror of [`UserInput`].
#[flutter_rust_bridge::frb(mirror(UserInput))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct _UserInput {
    /// Text prompt from the user.
    pub text: String,
    /// Attached files.
    pub attachments: Vec<AttachmentRef>,
    /// Optional inline line-level code/diff comments.
    pub line_comments: Vec<LineCommentAnchor>,
    /// Optional system prompt instructions.
    pub enable_thinking: Option<bool>,
    /// Optional model override for this turn.
    pub model_override: Option<String>,
    /// Provenance of the user input.
    pub input_provenance: InputProvenance,
}

/// Mirror of [`ConversationSummary`].
#[flutter_rust_bridge::frb(mirror(ConversationSummary))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct _ConversationSummary {
    /// Unique conversation ID.
    pub id: ConversationId,
    /// Conversation title.
    pub title: String,
    /// Creation timestamp (Unix epoch seconds).
    pub created_at: u64,
    /// Last update timestamp (Unix epoch seconds).
    pub updated_at: u64,
    /// Total message count.
    pub message_count: usize,
    /// Active branch ID.
    pub active_branch: BranchId,
    /// Selected preset ID.
    pub preset: PresetId,
}

/// Mirror of [`Role`].
#[flutter_rust_bridge::frb(mirror(Role))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum _Role {
    /// System prompt.
    System,
    /// User input.
    User,
    /// Assistant response.
    Assistant,
    /// Tool result.
    Tool,
}

/// Mirror of [`TurnExecutionStatus`].
#[flutter_rust_bridge::frb(mirror(TurnExecutionStatus), unignore)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum _TurnExecutionStatus {
    /// Actively streaming.
    Streaming,
    /// Finished cleanly.
    Completed,
    /// Cancelled by user.
    StoppedByUser,
    /// Failed with error.
    Failed,
    /// Interrupted by crash or policy degradation.
    Interrupted,
}

/// Mirror of [`QueueItemKind`].
#[flutter_rust_bridge::frb(mirror(QueueItemKind))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum _QueueItemKind {
    /// Standard next turn prompt.
    NextTurn,
    /// Multi-step checklist step.
    TaskStep {
        /// Step index.
        step_index: u32,
        /// Total steps.
        total_steps: u32,
    },
}

/// Mirror of [`QueueState`].
#[flutter_rust_bridge::frb(mirror(QueueState))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum _QueueState {
    /// Actively processing.
    Active,
    /// Paused awaiting tool approval.
    PausedForApproval,
    /// Paused due to error.
    PausedOnError,
}

/// Mirror of [`QueuedMessageItem`].
#[flutter_rust_bridge::frb(mirror(QueuedMessageItem))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct _QueuedMessageItem {
    /// Item identifier.
    pub queue_id: String,
    /// Queue item kind.
    pub kind: QueueItemKind,
    /// Text prompt.
    pub prompt_text: String,
    /// Attached file IDs.
    pub attachment_ids: Vec<String>,
    /// Creation timestamp in milliseconds.
    pub created_at_ms: i64,
}

/// Mirror of [`TurnQueueController`].
#[flutter_rust_bridge::frb(mirror(TurnQueueController))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct _TurnQueueController {
    /// Conversation owning this queue.
    pub conversation_id: ConversationId,
    /// Queued items list.
    pub items: Vec<QueuedMessageItem>,
    /// Current queue state.
    pub state: QueueState,
}

/// Mirror of [`HighlightOffset`].
#[flutter_rust_bridge::frb(mirror(HighlightOffset))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct _HighlightOffset {
    /// Byte start offset.
    pub start: usize,
    /// Byte end offset.
    pub end: usize,
}

/// Mirror of [`ConversationSearchResult`].
#[flutter_rust_bridge::frb(mirror(ConversationSearchResult))]
#[derive(Debug, Clone, PartialEq)]
pub struct _ConversationSearchResult {
    /// Conversation ID.
    pub conversation_id: ConversationId,
    /// Optional message ID.
    pub message_id: Option<MessageId>,
    /// Conversation title.
    pub conversation_title: String,
    /// Author role.
    pub role: Option<Role>,
    /// Ranking score.
    pub score: f32,
    /// Result snippet text.
    pub snippet: String,
    /// Matching highlight byte offsets.
    pub highlight_offsets: Vec<HighlightOffset>,
    /// Timestamp (UTC seconds).
    pub timestamp: u64,
}

/// Mirror of [`RunPriority`].
#[flutter_rust_bridge::frb(mirror(RunPriority))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum _RunPriority {
    /// High-priority foreground interactive user request.
    Interactive,
    /// Medium-priority background task or speculative prefetch.
    Background,
    /// Low-priority batch processing or auto-titling.
    Bulk,
}

/// Mirror of [`SessionExecutionMode`]; must list every variant of the mirrored enum.
#[flutter_rust_bridge::frb(mirror(SessionExecutionMode))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum _SessionExecutionMode {
    /// Full persistence, app-local auto-approval, interactive popups for external files/shell.
    Standard,
    /// Zero disk persistence (RAM-only), disk-mutating tools denied.
    Anonymous,
    /// Auto-approves operations while enforcing hard denylist guardrails.
    Yolo,
    /// Plan mode (read-only exploration).
    PlanReadOnly,
}

/// Mirror of [`ModelRef`].
#[flutter_rust_bridge::frb(mirror(ModelRef))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct _ModelRef {
    /// Target backend provider ("local", "ollama", "remote", etc.).
    pub backend: String,
    /// Model identifier or file path.
    pub model: String,
}

/// Mirror of [`SteerMode`].
#[flutter_rust_bridge::frb(mirror(SteerMode))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum _SteerMode {
    /// Cancels the current tool call only, delivers `CancelledByUser` plus a `<user_steer>` content part.
    Interrupt,
    /// Queues the text as the next observation after the current tool finishes.
    AfterCurrentTool,
    /// Appends the text to `TABLE_TURN_QUEUE` to execute on the next turn.
    NextTurn,
}

/// Mirror of [`AdapterIdentity`].
#[flutter_rust_bridge::frb(mirror(AdapterIdentity))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct _AdapterIdentity {
    /// Canonical adapter identifier (e.g. `"lora-sql-v1"`).
    pub adapter_id: String,
    /// Optional 64-character hex SHA-256 digest of the adapter weights.
    pub sha256_hex: Option<String>,
    /// Fixed-point adapter scale in milli-units (`1000` = `1.0`).
    pub scale_milli: u32,
}

/// Mirror of [`ConversationPrefixLease`].
#[flutter_rust_bridge::frb(mirror(ConversationPrefixLease))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct _ConversationPrefixLease {
    /// Conversation owning this cached prefix.
    pub conversation_id: ConversationId,
    /// Adapter active when this prefix was cached (`None` = base model without LoRA).
    pub adapter: Option<AdapterIdentity>,
    /// Deterministic prefix compatibility digest incorporating the conversation and adapter.
    pub prefix_digest: u64,
    /// Cached token count in this conversation's prefix.
    pub cached_tokens: usize,
    /// Generation counter incremented ONLY when this conversation's adapter or prefix is invalidated.
    pub generation: u64,
}

/// Mirror of [`SuspendReason`].
#[flutter_rust_bridge::frb(mirror(SuspendReason))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum _SuspendReason {
    /// Assigned limits were hit.
    BudgetExhausted,
    /// The user explicitly intercepted the loop.
    UserPaused,
}

/// Mirror of [`RunStatus`].
#[flutter_rust_bridge::frb(mirror(RunStatus))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum _RunStatus {
    /// Run is admitted but waiting in scheduler admission queue.
    Queued {
        /// 0-based position in queue.
        position: u32,
    },
    /// Actively executing prefill or decode generation.
    Running,
    /// Suspended due to budget exhaustion or user pause.
    Suspended {
        /// Reason the run was suspended.
        reason: SuspendReason,
    },
    /// Suspended during tool execution idle gap.
    Yielded {
        /// Optional estimated idle duration in milliseconds.
        expected_idle_ms: Option<u64>,
    },
    /// Cleanly finished all generation steps.
    Completed,
    /// Cancelled cleanly on request with preserved partial transcript.
    Stopped,
    /// Terminated abnormally with an error explanation.
    Failed {
        /// Error description.
        reason: String,
    },
}

/// Mirror of [`RunSpec`].
#[flutter_rust_bridge::frb(mirror(RunSpec))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct _RunSpec {
    /// Target conversation identifier.
    pub conversation: ConversationId,
    /// Target branch identifier.
    pub branch: BranchId,
    /// Bound backend and model pair.
    pub model: ModelRef,
    /// Initial scheduling priority class.
    pub priority: RunPriority,
    /// Session execution mode.
    pub mode: SessionExecutionMode,
    /// Optional parent run identifier forming the swarm run tree.
    pub parent: Option<RunId>,
    /// Optional override to enable or disable reasoning/thinking for this specific turn.
    pub enable_thinking_override: Option<bool>,
}

/// Mirror of [`RunSnapshot`].
#[flutter_rust_bridge::frb(mirror(RunSnapshot))]
#[derive(Debug, Clone, PartialEq)]
pub struct _RunSnapshot {
    /// Unique run identifier.
    pub id: RunId,
    /// Associated turn identifier if attached to a conversational exchange.
    pub turn_id: Option<TurnId>,
    /// Run specification parameters.
    pub spec: RunSpec,
    /// Current lifecycle status.
    pub status: RunStatus,
    /// Creation timestamp (Unix epoch seconds).
    pub created_at: u64,
    /// Last update timestamp (Unix epoch seconds).
    pub updated_at: u64,
    /// Prompt tokens processed.
    pub prompt_tokens: u32,
    /// Generated output tokens.
    pub completion_tokens: u32,
    /// Time to first token in milliseconds if recorded.
    pub ttft_ms: Option<f32>,
    /// Decode throughput in tokens per second if recorded.
    pub tok_per_sec: Option<f32>,
    /// Error diagnostic details if failed.
    pub error: Option<String>,
}

/// Mirror of [`SwarmActivitySummary`].
#[flutter_rust_bridge::frb(mirror(SwarmActivitySummary))]
#[derive(Debug, Clone, PartialEq)]
pub struct _SwarmActivitySummary {
    /// Number of runs currently in flight (`Running`, `Queued`, or `Yielded`).
    pub active_runs: u32,
    /// Number of runs waiting in the admission queue (`Queued`).
    pub queued_runs: u32,
    /// Aggregate decode throughput (`tok/s`) summed across all `Running` agents.
    pub aggregate_tok_per_sec: f32,
    /// Mean time-to-first-token (`ms`) across active runs that have recorded TTFT.
    pub mean_ttft_ms: Option<f32>,
    /// Pre-formatted human-readable pill label.
    pub display_label: String,
}

/// Mirror of [`InFlightTurnRef`].
#[flutter_rust_bridge::frb(mirror(InFlightTurnRef))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct _InFlightTurnRef {
    /// Conversation containing the active turn.
    pub conv_id: ConversationId,
    /// Identifier of the turn currently generating or executing.
    pub turn_id: TurnId,
    /// Unix timestamp in seconds when the turn began execution.
    pub started_at_secs: u64,
}

/// Mirror of [`SessionState`].
#[flutter_rust_bridge::frb(mirror(SessionState))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct _SessionState {
    /// Currently focused conversation ID, if any.
    pub active_conversation_id: Option<ConversationId>,
    /// DOM or scroll anchor to restore viewport position.
    pub scroll_anchor: Option<String>,
    /// Uncommitted draft text in the composer input box.
    pub composer_draft: String,
    /// Queued prompt backlog messages waiting to be sent.
    pub backlog: Vec<String>,
    /// Model identifier override active for this session.
    pub model_override: Option<String>,
    /// Session execution mode override (Standard, Autonomous, YOLO, Anonymous).
    pub session_mode_override: Option<SessionExecutionMode>,
    /// Serialized layout configuration for the workbench / split panes.
    pub workbench_layout: Option<String>,
    /// Turn in flight when the session was persisted, if any.
    pub in_flight: Option<InFlightTurnRef>,
}

/// Mirror of [`McpRpcDirection`].
#[flutter_rust_bridge::frb(mirror(McpRpcDirection))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum _McpRpcDirection {
    /// Inbound frame received from an MCP server or client.
    Inbound,
    /// Outbound frame sent to an MCP server or client.
    Outbound,
}

/// Mirror of [`McpRpcLogEntry`].
#[flutter_rust_bridge::frb(mirror(McpRpcLogEntry))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct _McpRpcLogEntry {
    /// Unix timestamp in milliseconds when the frame was recorded.
    pub timestamp_ms: u64,
    /// Traffic direction (Inbound or Outbound).
    pub direction: McpRpcDirection,
    /// Identifier of the MCP server involved.
    pub server_id: String,
    /// JSON-RPC method name (e.g. `tools/list`, `tools/call`, `initialize`).
    pub method: String,
    /// Full or summarized JSON payload of the request or response frame.
    pub json_payload: String,
    /// Round-trip or processing latency in milliseconds (0 for outbound requests).
    pub latency_ms: u64,
}

/// Mirror of [`DiagnosticSeverity`].
#[flutter_rust_bridge::frb(mirror(DiagnosticSeverity))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum _DiagnosticSeverity {
    /// Fatal error or compile break.
    Error,
    /// Non-fatal diagnostic warning.
    Warning,
    /// Informational note or hint.
    Note,
}

/// Mirror of [`DiagnosticSlice`].
#[flutter_rust_bridge::frb(mirror(DiagnosticSlice))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct _DiagnosticSlice {
    /// Optional workspace file path associated with the diagnostic.
    pub file_path: Option<String>,
    /// Optional 1-based line number.
    pub line: Option<usize>,
    /// Optional 1-based column number.
    pub column: Option<usize>,
    /// Diagnostic severity level.
    pub severity: DiagnosticSeverity,
    /// Optional compiler/linter error code (e.g. `E0308`).
    pub error_code: Option<String>,
    /// Primary human-readable diagnostic message.
    pub message: String,
    /// Raw compiler output block for this diagnostic.
    pub raw_block: String,
}

/// Mirror of [`TerminalBlockStatus`].
#[flutter_rust_bridge::frb(mirror(TerminalBlockStatus))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum _TerminalBlockStatus {
    /// Currently executing; streaming live output deltas.
    Running,
    /// Completed with exit code 0 or successful evaluation.
    Succeeded,
    /// Completed with non-zero exit code or error.
    Failed {
        /// Process exit status or error code.
        exit_code: i32,
    },
    /// Execution was cancelled or interrupted.
    Cancelled,
}
