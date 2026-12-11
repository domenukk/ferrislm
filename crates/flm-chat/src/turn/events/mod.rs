//! Unified event taxonomy, transport formats, and serialization for Flm Chat.

use std::{fmt, time::Duration};

use flm_agent::Permission;
use serde::{Deserialize, Serialize};

pub use crate::types::EventId;
use crate::{
    error::ChatError,
    types::{
        ApprovalId, BranchId, ConversationId, FinishReason, MessageId, StatsFrame, ToolCallId,
        ToolName, TurnId, TurnStats, Usage, current_timestamp_secs,
    },
};

/// Tag string for `TurnStarted` event variant.
pub const EVENT_TYPE_TURN_STARTED: &str = "turn_started";

/// Tag string for `Resumed` event variant (`L69.E.2`).
pub const EVENT_TYPE_RESUMED: &str = "resumed";

/// Tag string for `Queued` event variant.
pub const EVENT_TYPE_QUEUED: &str = "queued";

/// Tag string for `Delta` event variant.
pub const EVENT_TYPE_DELTA: &str = "delta";

/// Tag string for `AssistantDelta` event variant (`L69.D.2`).
pub const EVENT_TYPE_ASSISTANT_DELTA: &str = "assistant_delta";

/// Tag string for `Reasoning` event variant.
pub const EVENT_TYPE_REASONING: &str = "reasoning";

/// Tag string for `ThinkingDelta` event variant (`L69.D.2`).
pub const EVENT_TYPE_THINKING_DELTA: &str = "thinking_delta";

/// Tag string for `TurnCommitted` event variant (`L69.D.2`).
pub const EVENT_TYPE_TURN_COMMITTED: &str = "turn_committed";

/// Tag string for `ToolCall` event variant.
pub const EVENT_TYPE_TOOL_CALL: &str = "tool_call";

/// Tag string for `ApprovalRequest` event variant.
pub const EVENT_TYPE_APPROVAL_REQUEST: &str = "approval_request";

/// Tag string for `ToolResult` event variant.
pub const EVENT_TYPE_TOOL_RESULT: &str = "tool_result";

/// Tag string for `ContextCompacted` event variant.
pub const EVENT_TYPE_CONTEXT_COMPACTED: &str = "context_compacted";

/// Tag string for `Stats` event variant.
pub const EVENT_TYPE_STATS: &str = "stats";

/// Tag string for `InferenceTelemetry` event variant (`L47.2`).
pub const EVENT_TYPE_INFERENCE_TELEMETRY: &str = "inference_telemetry";

/// Tag string for `UserQuestionRequested` event variant (`L46.3`).
pub const EVENT_TYPE_USER_QUESTION_REQUESTED: &str = "user_question_requested";

/// Tag string for `Title` event variant.
pub const EVENT_TYPE_TITLE: &str = "title";

/// Tag string for `Done` event variant.
pub const EVENT_TYPE_DONE: &str = "done";

/// Tag string for `Error` event variant.
pub const EVENT_TYPE_ERROR: &str = "error";

/// Tag string for `ConflictResolutionRequired` event variant (`L71.C.3`).
pub const EVENT_TYPE_CONFLICT_RESOLUTION_REQUIRED: &str = "conflict_resolution_required";

/// Tag string for the `EventLoss` dropped-events marker (`L75.C.3`).
pub const EVENT_TYPE_EVENT_LOSS: &str = "event_loss";

/// Tag string for `ToolStream` incremental subprocess/tool output event (`L75.C.1`).
pub const EVENT_TYPE_TOOL_STREAM: &str = "tool_stream";

/// Tag string for `ApprovalWithdrawn` event variant (`L75.B.3`).
pub const EVENT_TYPE_APPROVAL_WITHDRAWN: &str = "approval_withdrawn";

/// Tag string for `BtwStreamDelta` ephemeral side-query stream delta (`L78.A.2`).
pub const EVENT_TYPE_BTW_STREAM_DELTA: &str = "btw_stream_delta";

/// Tag string for `OperationProgress` long-running operation stage event (`L80.H.7`).
pub const EVENT_TYPE_OPERATION_PROGRESS: &str = "operation_progress";

/// Tag string for `TerminalBlockStarted` live terminal command block start (`L92.B.1`).
pub const EVENT_TYPE_TERMINAL_BLOCK_STARTED: &str = "terminal_block_started";

/// Tag string for `TerminalOutputDelta` live terminal stdout/stderr chunk (`L92.B.1`).
pub const EVENT_TYPE_TERMINAL_OUTPUT_DELTA: &str = "terminal_output_delta";

/// Tag string for `TerminalBlockFinished` live terminal command block completion (`L92.B.1`).
pub const EVENT_TYPE_TERMINAL_BLOCK_FINISHED: &str = "terminal_block_finished";

/// Long-running operation category reported via [`ChatEvent::OperationProgress`] (`L80.H.7`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OperationKind {
    /// Mounting a local or remote model checkpoint into the active runtime.
    ModelMount,
    /// Downloading and verifying a model repository from the hub.
    Download,
    /// Quantizing or repacking model weights offline.
    Quantize,
    /// Prefilling prompt tokens into the KV cache.
    Prefill,
    /// Compacting conversation context history.
    Compaction,
}

pub use OperationKind::{Compaction, Download, ModelMount, Prefill, Quantize};

impl OperationKind {
    /// Returns the static `snake_case` tag identifying this operation kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ModelMount => "model_mount",
            Self::Download => "download",
            Self::Quantize => "quantize",
            Self::Prefill => "prefill",
            Self::Compaction => "compaction",
        }
    }
}

impl fmt::Display for OperationKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Lifecycle stage of a long-running operation reported in [`OperationProgress`] (`L80.H.7`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "status", content = "detail", rename_all = "snake_case")]
pub enum OperationStage {
    /// Validating model directory, manifest, and configuration files.
    Validating,
    /// Initializing GPU compute device (Vulkan / Metal / WebGPU).
    InitializingDevice,
    /// Loading safetensors weights and building the model execution graph.
    LoadingWeights,
    /// Deriving memory budget and execution plan (`StorageProfile`, `IoPool`, KV cache).
    PlanningExecution,
    /// Starting the local inference worker runtime and mounting into the router.
    StartingRuntime,
    /// Fetching repository manifest or metadata.
    FetchingManifest,
    /// Resuming an interrupted download from a partial `.part` file on disk (`Range: bytes=<offset>-`).
    Resuming {
        /// Human-readable continuation summary generated by `flm-get`.
        detail: String,
    },
    /// Transferring or processing chunks (`done` of `total`).
    Transferring,
    /// Retrying after a transient server/network error or stall with exponential backoff.
    Retrying {
        /// 1-based retry attempt number.
        attempt: u32,
        /// Maximum configured retry attempts.
        max_attempts: u32,
        /// Backoff delay in milliseconds before the next attempt.
        next_retry_in_ms: u64,
        /// Concrete diagnostic reason for the retry.
        reason: String,
    },
    /// Verifying cryptographic checksums (SHA-256).
    Verifying,
    /// Repacking or quantizing tensor blocks to 4096-byte page alignment.
    Repacking,
    /// Executing prompt prefill chunks into the paged KV cache.
    Prefilling,
    /// Summarizing and compacting older conversation context turns.
    Compacting,
    /// Memory pressure trim event (`on_trim_memory` / OOM reclamation).
    MemoryTrimmed {
        /// Human-readable description of the memory trim action.
        detail: String,
    },
    /// Thermal throttling state transition surfaced to the user.
    ThermalThrottled {
        /// Human-readable description of thermal state.
        detail: String,
    },
    /// Operation was cancelled by the user (`cancel_download`).
    Cancelled,
    /// Operation completed successfully.
    Completed,
    /// Operation failed with an explicit diagnostic reason.
    Failed {
        /// Concrete diagnostic failure message.
        reason: String,
    },
}

impl OperationStage {
    /// Returns the static label identifying this stage variant.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Validating => "Validating",
            Self::InitializingDevice => "InitializingDevice",
            Self::LoadingWeights => "LoadingWeights",
            Self::PlanningExecution => "PlanningExecution",
            Self::StartingRuntime => "StartingRuntime",
            Self::FetchingManifest => "FetchingManifest",
            Self::Resuming { .. } => "Resuming",
            Self::Transferring => "Transferring",
            Self::Retrying { .. } => "Retrying",
            Self::Verifying => "Verifying",
            Self::Repacking => "Repacking",
            Self::Prefilling => "Prefilling",
            Self::Compacting => "Compacting",
            Self::MemoryTrimmed { .. } => "MemoryTrimmed",
            Self::ThermalThrottled { .. } => "ThermalThrottled",
            Self::Cancelled => "Cancelled",
            Self::Completed => "Completed",
            Self::Failed { .. } => "Failed",
        }
    }

    /// Returns a human-readable detail message for stages that carry structured metadata (`Resuming`, `Retrying`, `Failed`, `MemoryTrimmed`, `ThermalThrottled`).
    #[must_use]
    pub fn status_detail(&self) -> Option<String> {
        match self {
            Self::Resuming { detail }
            | Self::MemoryTrimmed { detail }
            | Self::ThermalThrottled { detail } => Some(detail.clone()),
            Self::Retrying {
                attempt,
                max_attempts,
                next_retry_in_ms,
                reason,
            } => Some(format!(
                "Retry {attempt}/{max_attempts} in {next_retry_in_ms}ms: {reason}"
            )),
            Self::Failed { reason } => Some(reason.clone()),
            _ => None,
        }
    }

    /// Returns `true` when this stage represents a failure (`OperationStage::Failed`).
    #[must_use]
    pub const fn is_failed(&self) -> bool {
        matches!(self, Self::Failed { .. })
    }

    /// Returns `true` when this stage represents a terminal state (`Completed`, `Cancelled`, or `Failed`).
    #[must_use]
    pub const fn is_terminal(&self) -> bool {
        matches!(
            self,
            Self::Completed | Self::Cancelled | Self::Failed { .. }
        )
    }

    /// Returns the diagnostic failure message when `self` is [`OperationStage::Failed`].
    #[must_use]
    pub const fn failure_reason(&self) -> Option<&str> {
        match self {
            Self::Failed { reason } => Some(reason.as_str()),
            _ => None,
        }
    }
}

impl fmt::Display for OperationStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Structured progress and diagnostic event payload for long-running operations (`L80.H.7`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OperationProgress {
    /// Category of long-running operation (`ModelMount`, `Download`, `Quantize`, `Prefill`, `Compaction`).
    pub op: OperationKind,
    /// Units (stages, bytes, tensors, or tokens) completed so far.
    pub done: u64,
    /// Total expected units for the operation (`0` if indeterminate).
    pub total: u64,
    /// Current stage or terminal status of the operation.
    pub stage: OperationStage,
}

impl OperationProgress {
    /// Constructs a new [`OperationProgress`] snapshot.
    #[must_use]
    pub const fn new(op: OperationKind, done: u64, total: u64, stage: OperationStage) -> Self {
        Self {
            op,
            done,
            total,
            stage,
        }
    }

    /// Converts this [`OperationProgress`] into a [`ChatEvent::OperationProgress`].
    #[must_use]
    pub fn into_chat_event(self) -> ChatEvent {
        ChatEvent::OperationProgress {
            op: self.op,
            done: self.done,
            total: self.total,
            stage: self.stage,
        }
    }
}

impl From<OperationProgress> for ChatEvent {
    fn from(progress: OperationProgress) -> Self {
        progress.into_chat_event()
    }
}

/// Nanoseconds per millisecond conversion factor.
const NS_PER_MS: f64 = 1_000_000.0;

/// Nanoseconds per second conversion factor.
const NS_PER_SEC: f64 = 1_000_000_000.0;

/// Percentage multiplier for human-readable hit-rate formatting.
const PERCENT_SCALE: f64 = 100.0;

/// Default backend label when none is specified.
pub const DEFAULT_TELEMETRY_BACKEND_LABEL: &str = "WebGPU";

/// Real-time 10Hz hardware and token timing metrics computed from measured timestamps (`L47.2`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct InferenceTelemetry {
    /// Measured prefill throughput in tokens per second.
    pub prefill_tokens_per_sec: f64,
    /// Measured time to first token (`TTFT`) in milliseconds.
    pub time_to_first_token_ms: f64,
    /// Measured instantaneous/EMA decode throughput in tokens per second.
    pub decode_tokens_per_sec: f64,
    /// Measured inter-token latency (`TPOT`) in milliseconds per token.
    pub ms_per_token: f64,
    /// Active GPU VRAM allocation in bytes.
    pub vram_used_bytes: u64,
    /// Active host RAM usage in bytes.
    pub ram_used_bytes: u64,
    /// Measured MoE expert cache hit rate (`0.0..=1.0`), or `None` when not measured.
    pub expert_cache_hit_rate: Option<f64>,
}

fn u64_to_f64_lossless(value: u64) -> f64 {
    let high: u32 = u32::try_from(value >> 32).into_iter().sum();
    let low: u32 = u32::try_from(value & 0xFFFF_FFFF).into_iter().sum();
    f64::from(high) * 4_294_967_296.0 + f64::from(low)
}

fn saturating_usize_to_u32(value: usize) -> u32 {
    #[cfg(target_pointer_width = "64")]
    let clamped = {
        const MAX_TELEMETRY_TOKEN_COUNT: usize = 0xFFFF_FFFF;
        value.min(MAX_TELEMETRY_TOKEN_COUNT)
    };
    #[cfg(not(target_pointer_width = "64"))]
    let clamped = value;
    u32::try_from(clamped).into_iter().sum()
}

impl InferenceTelemetry {
    /// Computes [`InferenceTelemetry`] strictly from measured monotonic token timestamps.
    ///
    /// `token_timestamps_ns[0]` is the request start timestamp, `token_timestamps_ns[1]` is the
    /// first emitted token timestamp (`TTFT`), and `token_timestamps_ns[2..]` are subsequent decode
    /// token emission timestamps.
    #[must_use]
    pub fn from_measured_timestamps(
        prompt_tokens: u32,
        token_timestamps_ns: &[u64],
        vram_used_bytes: u64,
        ram_used_bytes: u64,
        resident_expert_hits: u64,
        total_expert_queries: u64,
    ) -> Self {
        let (time_to_first_token_ms, prefill_tokens_per_sec) =
            if let (Some(&start_ns), Some(&first_ns)) =
                (token_timestamps_ns.first(), token_timestamps_ns.get(1))
            {
                let first_token_elapsed_ns = first_ns.saturating_sub(start_ns);
                let elapsed_f64 = u64_to_f64_lossless(first_token_elapsed_ns);
                let first_token_millis = elapsed_f64 / NS_PER_MS;
                let prefill_tps = if first_token_elapsed_ns > 0 {
                    f64::from(prompt_tokens) * NS_PER_SEC / elapsed_f64
                } else {
                    0.0
                };
                (first_token_millis, prefill_tps)
            } else {
                (0.0, 0.0)
            };

        let (decode_tokens_per_sec, ms_per_token) = if token_timestamps_ns.len() >= 3
            && let (Some(&first_ns), Some(&last_ns)) =
                (token_timestamps_ns.get(1), token_timestamps_ns.last())
        {
            let decode_count = saturating_usize_to_u32(token_timestamps_ns.len().saturating_sub(2));
            let decode_span_ns = last_ns.saturating_sub(first_ns);
            if decode_span_ns > 0 && decode_count > 0 {
                let span_f64 = u64_to_f64_lossless(decode_span_ns);
                let tps = f64::from(decode_count) * NS_PER_SEC / span_f64;
                let tpot = span_f64 / NS_PER_MS / f64::from(decode_count);
                (tps, tpot)
            } else {
                (0.0, 0.0)
            }
        } else {
            (0.0, 0.0)
        };

        let expert_cache_hit_rate = if total_expert_queries > 0 {
            let clamped_hits = resident_expert_hits.min(total_expert_queries);
            Some(u64_to_f64_lossless(clamped_hits) / u64_to_f64_lossless(total_expert_queries))
        } else {
            None
        };

        Self {
            prefill_tokens_per_sec,
            time_to_first_token_ms,
            decode_tokens_per_sec,
            ms_per_token,
            vram_used_bytes,
            ram_used_bytes,
            expert_cache_hit_rate,
        }
    }
}

/// Event payload streamed in [`ChatEvent::InferenceTelemetry`] (`L47.2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InferenceTelemetryEvent {
    /// Measured prefill throughput in tokens per second.
    pub prefill_tokens_per_sec: f64,
    /// Measured time to first token (`TTFT`) in milliseconds.
    pub time_to_first_token_ms: f64,
    /// Measured instantaneous/EMA decode throughput in tokens per second.
    pub decode_tokens_per_sec: f64,
    /// Measured inter-token latency (`TPOT`) in milliseconds per token.
    pub ms_per_token: f64,
    /// Active GPU VRAM allocation in bytes.
    pub vram_used_bytes: u64,
    /// Active host RAM usage in bytes.
    pub ram_used_bytes: u64,
    /// Measured MoE expert cache hit rate (`0.0..=1.0`), or `None` when not measured.
    pub expert_cache_hit_rate: Option<f64>,
    /// Active execution backend label (e.g. `"WebGPU"`, `"Vulkan"`, `"CPU"`).
    #[serde(default = "default_telemetry_backend_label")]
    pub backend_label: String,
    /// Prompt token count for the active turn.
    #[serde(default)]
    pub prompt_tokens: u32,
    /// Generated completion token count so far.
    #[serde(default)]
    pub generated_tokens: u32,
}

fn default_telemetry_backend_label() -> String {
    DEFAULT_TELEMETRY_BACKEND_LABEL.to_owned()
}

impl InferenceTelemetryEvent {
    /// Constructs an [`InferenceTelemetryEvent`] from a measured [`InferenceTelemetry`] snapshot.
    #[must_use]
    pub fn from_telemetry(
        telemetry: InferenceTelemetry,
        backend_label: impl Into<String>,
        prompt_tokens: u32,
        generated_tokens: u32,
    ) -> Self {
        Self {
            prefill_tokens_per_sec: telemetry.prefill_tokens_per_sec,
            time_to_first_token_ms: telemetry.time_to_first_token_ms,
            decode_tokens_per_sec: telemetry.decode_tokens_per_sec,
            ms_per_token: telemetry.ms_per_token,
            vram_used_bytes: telemetry.vram_used_bytes,
            ram_used_bytes: telemetry.ram_used_bytes,
            expert_cache_hit_rate: telemetry.expert_cache_hit_rate,
            backend_label: backend_label.into(),
            prompt_tokens,
            generated_tokens,
        }
    }

    /// Computes an [`InferenceTelemetryEvent`] directly from real measured token timestamps.
    #[must_use]
    pub fn from_measured_timestamps(
        prompt_tokens: u32,
        token_timestamps_ns: &[u64],
        vram_used_bytes: u64,
        ram_used_bytes: u64,
        resident_expert_hits: u64,
        total_expert_queries: u64,
        backend_label: impl Into<String>,
    ) -> Self {
        let telemetry = InferenceTelemetry::from_measured_timestamps(
            prompt_tokens,
            token_timestamps_ns,
            vram_used_bytes,
            ram_used_bytes,
            resident_expert_hits,
            total_expert_queries,
        );
        let generated_tokens = saturating_usize_to_u32(token_timestamps_ns.len().saturating_sub(1));
        Self::from_telemetry(telemetry, backend_label, prompt_tokens, generated_tokens)
    }

    /// Extracts the core [`InferenceTelemetry`] struct.
    #[must_use]
    pub const fn as_telemetry(&self) -> InferenceTelemetry {
        InferenceTelemetry {
            prefill_tokens_per_sec: self.prefill_tokens_per_sec,
            time_to_first_token_ms: self.time_to_first_token_ms,
            decode_tokens_per_sec: self.decode_tokens_per_sec,
            ms_per_token: self.ms_per_token,
            vram_used_bytes: self.vram_used_bytes,
            ram_used_bytes: self.ram_used_bytes,
            expert_cache_hit_rate: self.expert_cache_hit_rate,
        }
    }

    /// Formats the compact Live Speed Pill string for the chat header (`⚡ 42.8 tok/s | TTFT 180ms | Cache 96.4% | WebGPU`).
    #[must_use]
    pub fn format_header_pill(&self) -> String {
        if let Some(hit_rate) = self.expert_cache_hit_rate {
            let hit_pct = hit_rate * PERCENT_SCALE;
            format!(
                "⚡ {:.1} tok/s | TTFT {:.0}ms | Cache {:.1}% | {}",
                self.decode_tokens_per_sec,
                self.time_to_first_token_ms,
                hit_pct,
                self.backend_label
            )
        } else {
            format!(
                "⚡ {:.1} tok/s | TTFT {:.0}ms | {}",
                self.decode_tokens_per_sec, self.time_to_first_token_ms, self.backend_label
            )
        }
    }
}

/// Static string header for `OpenAI` SSE chunks.
pub(crate) const OPENAI_CHUNK_OBJECT: &str = "chat.completion.chunk";

/// Static payload for `OpenAI` stream termination.
pub(crate) const OPENAI_DONE_MARKER: &str = "data: [DONE]\n\n";

/// Unified event enum covering stream deltas, thinking blocks, tool calls, approvals, and terminal states.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ChatEvent {
    /// A new generation turn has commenced.
    TurnStarted {
        /// Active turn ID.
        turn: TurnId,
        /// Message ID generated for this turn.
        message: MessageId,
    },

    /// Active turn was resumed mid-stream after a restart or crash (`L69.E.2`).
    Resumed {
        /// Active turn ID.
        turn: TurnId,
        /// Message ID being continued.
        message: MessageId,
        /// Number of tokens already committed prior to resumption.
        from_token_count: usize,
    },

    /// The turn is waiting in the runtime queue.
    Queued {
        /// 0-based queue position.
        position: u32,
    },

    /// Incremental piece of generated text.
    Delta {
        /// Content snippet.
        text: String,
    },

    /// Durable streaming delta chunk for assistant content (`L69.D.2`).
    AssistantDelta {
        /// Associated turn identifier.
        turn_id: TurnId,
        /// Monotonic delta sequence number within the turn.
        seq: u64,
        /// Explicit token identifiers belonging to this delta chunk.
        token_ids: Vec<u32>,
        /// Text snippet generated in this delta chunk.
        text: String,
    },

    /// Incremental snippet from the reasoning (`<think>`) channel.
    Reasoning {
        /// Reasoning text.
        text: String,
    },

    /// Durable streaming delta chunk for reasoning/thinking content (`L69.D.2`).
    ThinkingDelta {
        /// Associated turn identifier.
        turn_id: TurnId,
        /// Monotonic delta sequence number within the turn.
        seq: u64,
        /// Explicit token identifiers belonging to this delta chunk.
        token_ids: Vec<u32>,
        /// Reasoning text snippet generated in this delta chunk.
        text: String,
    },

    /// Marker indicating that turn streaming has committed and deltas are compacted (`L69.D.2`).
    TurnCommitted {
        /// Associated turn identifier.
        turn_id: TurnId,
    },

    /// Model emitted or updated a tool invocation call.
    ToolCall {
        /// Tool call identifier.
        id: ToolCallId,
        /// Name of the requested tool.
        name: ToolName,
        /// JSON arguments delta string.
        args_delta: String,
    },

    /// Execution requires interactive user authorization.
    ApprovalRequest {
        /// Unique approval request ID.
        id: ApprovalId,
        /// Tool requesting execution.
        tool: ToolName,
        /// Parsed tool arguments.
        args: serde_json::Value,
        /// Permission category.
        permission: Permission,
        /// Optional configuration change diff preview (`L69.F.2`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        config_preview: Option<flm_agent::ConfigChangePreview>,
    },

    /// Execution suspended awaiting an interactive user question answer (`L46.3`, `L107.B.1`).
    UserQuestionRequested {
        /// Unique question request identifier.
        question_id: String,
        /// Question prompt text presented to the user.
        question: String,
        /// Selectable option strings.
        options: Vec<String>,
        /// Whether multiple options may be selected (`true` = checkboxes, `false` = radio buttons).
        allow_multiple: bool,
        /// Optional context explaining why the question is being asked.
        context_why: Option<String>,
        /// Ordered multi-question batch specifications (`L107.B.1`).
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        questions: Vec<flm_agent::QuestionSpec>,
    },

    /// Execution result of a tool invocation.
    ToolResult {
        /// Tool call ID that produced this result.
        id: ToolCallId,
        /// Whether tool execution succeeded without error.
        ok: bool,
        /// Truncated string summary of output.
        preview: String,
        /// Execution wall time.
        duration: Duration,
    },

    /// Conversation history context was compacted/summarized.
    ContextCompacted {
        /// Estimated token count before compaction.
        #[serde(default)]
        before_tokens: u32,
        /// Estimated token count after compaction.
        #[serde(default)]
        after_tokens: u32,
        /// Number of full conversation turns evicted from the active window.
        #[serde(default)]
        evicted_turns: u32,
        /// Number of older messages removed from active window.
        removed_messages: u32,
        /// Number of active bookmarks preserved in `<preserved_bookmarks>`.
        #[serde(default)]
        preserved_bookmarks_count: u32,
        /// Number of initial/important user prompts preserved in `<preserved_user_prompts>`.
        #[serde(default)]
        preserved_user_prompts_count: u32,
        /// Concise preview snippet of the generated rolling summary.
        #[serde(default)]
        summary_preview: String,
        /// Summary node message ID.
        summary: MessageId,
    },

    /// Real-time live inference statistics frame.
    Stats(StatsFrame),

    /// Real-time 10Hz inference speed pill and hardware telemetry event (`L47.2`).
    InferenceTelemetry(InferenceTelemetryEvent),

    /// Auto-generated or user-assigned conversation title.
    Title {
        /// New title text.
        text: String,
    },

    /// Generation turn successfully terminated.
    Done {
        /// Reason turn finished.
        reason: FinishReason,
        /// Total token usage metrics.
        usage: Usage,
        /// Turn performance telemetry.
        stats: TurnStats,
    },

    /// Turn failed with an error.
    Error(ChatError),

    /// Swarm subagent merge encountered overlapping edits requiring user resolution (`L71.C.3`).
    ConflictResolutionRequired(flm_vcs::ConflictResolutionCard),

    /// Dropped-events marker (`L75.C.3`): a bounded transport that had to drop events emits it with
    /// the exact count, so the UI resynchronizes from the journaled store instead of silently
    /// missing events. Dart turn streams carry every event's JSON directly and never drop.
    EventLoss {
        /// Exact count of events dropped during the stall window.
        dropped: u32,
        /// Monotonic event sequence number of the first dropped event in this stall window.
        since_seq: u64,
    },

    /// Incremental streaming stdout/stderr/progress event emitted by a running tool (`L75.C.1`).
    ToolStream {
        /// Tool call ID that produced this stream event.
        call_id: ToolCallId,
        /// Monotonic 0-indexed sequence number for this tool call's stream events.
        seq: u64,
        /// Underlying tool stream event payload and timestamp.
        event: flm_agent::ToolStreamEvent,
        /// Presentation visibility policy (`CollapsedByDefault` for `shell`/`python`, `Hidden` for `file_read`).
        visibility: flm_agent::Visibility,
    },

    /// Interactive tool approval request was withdrawn due to turn cancellation or expiry (`L75.B.3`).
    ApprovalWithdrawn {
        /// Approval request identifier.
        id: ApprovalId,
    },
    /// Incremental streaming text delta for an ephemeral `/btw` side query (`L78.A.2`).
    BtwStreamDelta {
        /// Monotonic delta sequence number within the `/btw` query.
        seq: u64,
        /// Ephemeral answer text snippet.
        text: String,
    },
    /// Structured progress and lifecycle stage for a long-running operation (`L80.H.7`).
    OperationProgress {
        /// Category of long-running operation (`ModelMount`, `Download`, `Quantize`, `Prefill`, `Compaction`).
        op: OperationKind,
        /// Units (stages, bytes, tensors, or tokens) completed so far.
        done: u64,
        /// Total expected units for the operation.
        total: u64,
        /// Current stage or terminal status of the operation.
        stage: OperationStage,
    },
    /// Live workspace terminal command block started (`L92.B.1`, `L92.B.2`).
    TerminalBlockStarted {
        /// Monotonic command block identifier.
        block_id: flm_agent::CommandBlockId,
        /// Execution origin (`UserShell`, `AgentShell`, `AgentPython`, `VerifyProbe`).
        origin: flm_agent::TerminalExecutionOrigin,
        /// Command string or script snippet executed.
        command: String,
        /// Working directory when the block began.
        cwd: std::path::PathBuf,
    },
    /// Live workspace terminal output chunk (`L92.B.1`, `L92.B.2`).
    TerminalOutputDelta {
        /// Monotonic command block identifier.
        block_id: flm_agent::CommandBlockId,
        /// Monotonic sequence number within the session.
        seq: u64,
        /// Output text chunk.
        text: String,
        /// True when emitted on standard error (`stderr`).
        is_stderr: bool,
    },
    /// Live workspace terminal command block completed (`L92.B.1`, `L92.B.2`).
    TerminalBlockFinished {
        /// Monotonic command block identifier.
        block_id: flm_agent::CommandBlockId,
        /// Terminal lifecycle status (`Succeeded`, `Failed`, `Interrupted`).
        status: flm_agent::TerminalBlockStatus,
        /// Total execution duration in milliseconds.
        duration_ms: Option<u64>,
        /// Extracted structured traceback / compiler diagnostic slices.
        diagnostic_slices: Vec<flm_agent::DiagnosticSlice>,
    },
    /// Conversation overview summary updated (`live_state`, `unread_badge`, `last_activity_at_ms`, `L95.A.1`).
    ConversationSummaryUpdated {
        /// Updated conversation summary snapshot.
        summary: Box<crate::types::ConversationSummary>,
    },
    /// App-wide attention or decision alert emitted (`L95.D.1`).
    AttentionAlert {
        /// Structured attention alert payload.
        alert: Box<crate::attention::AttentionAlert>,
    },
    /// Non-blocking structured user notice (`Info`, `Success`, `Warning`, `Error`) routed to a 4-slot placement (`L107.A.1`).
    UserNotice(crate::notifications::UserNotice),
    /// Parallel ensemble turn was initiated (`L112.C.1`).
    EnsembleTurnCreated {
        /// Associated turn identifier.
        turn_id: TurnId,
        /// Root message identifier holding the ensemble group.
        base_message_id: MessageId,
        /// Number of parallel branches spawned.
        branch_count: u32,
    },
    /// Real-time progress update for an active ensemble branch (`L112.C.1`).
    EnsembleBranchUpdated {
        /// Associated turn identifier.
        turn_id: TurnId,
        /// Branch identifier.
        branch_id: BranchId,
        /// Instantaneous generation throughput (tokens/sec).
        tok_per_sec: f32,
        /// Whether this branch has concluded generation.
        is_complete: bool,
    },
    /// An ensemble turn was resolved via winner selection, 3-way merge, or hard split (`L112.C.1`).
    EnsembleTurnResolved {
        /// Associated turn identifier.
        turn_id: TurnId,
        /// Chosen resolution outcome description.
        resolution_kind: String,
    },
    /// Unified live execution & connection phase transition across `OsSystem`, `LocalWeights`, and `CloudApi` (`§12.5`).
    LivePhaseChanged(crate::nerd_stats::LivePhaseSnapshot),
}

/// Event type tag for [`ChatEvent::ConversationSummaryUpdated`].
pub const EVENT_TYPE_CONVERSATION_SUMMARY_UPDATED: &str = "conversation_summary_updated";
/// Event type tag for [`ChatEvent::AttentionAlert`].
pub const EVENT_TYPE_ATTENTION_ALERT: &str = "attention_alert";
/// Event type tag for [`ChatEvent::UserNotice`].
pub const EVENT_TYPE_USER_NOTICE: &str = "user_notice";
/// Event type tag for [`ChatEvent::EnsembleTurnCreated`].
pub const EVENT_TYPE_ENSEMBLE_TURN_CREATED: &str = "ensemble_turn_created";
/// Event type tag for [`ChatEvent::EnsembleBranchUpdated`].
pub const EVENT_TYPE_ENSEMBLE_BRANCH_UPDATED: &str = "ensemble_branch_updated";
/// Event type tag for [`ChatEvent::EnsembleTurnResolved`].
pub const EVENT_TYPE_ENSEMBLE_TURN_RESOLVED: &str = "ensemble_turn_resolved";
/// Event type tag for [`ChatEvent::LivePhaseChanged`].
pub const EVENT_TYPE_LIVE_PHASE_CHANGED: &str = "live_phase_changed";

mod events_tail;
pub use events_tail::{ChatEventRecord, format_cli_compaction_box};

pub use crate::events_sse::*;
