#![forbid(unsafe_code)]
//! Event type mirror for [`ChatEvent`] from `flm-chat`.

use std::time::Duration;

use flm_agent::Permission;
pub use flm_chat::ChatEvent;
use flm_chat::{
    ChatError,
    types::{
        ApprovalId, FinishReason, MessageId, StatsFrame, ToolCallId, ToolName, TurnId, TurnStats,
        Usage,
    },
};

/// Mirror of [`ChatEvent`].
#[flutter_rust_bridge::frb(mirror(ChatEvent))]
#[derive(Debug, Clone, PartialEq)]
pub enum _ChatEvent {
    /// Turn generation has started.
    TurnStarted {
        /// Active turn ID.
        turn: TurnId,
        /// Assistant message ID being generated.
        message: MessageId,
    },
    /// Turn is queued waiting for capacity.
    Queued {
        /// Position in queue.
        position: u32,
    },
    /// Assistant response token chunk delta.
    Delta {
        /// Text delta content.
        text: String,
    },
    /// Assistant reasoning token chunk.
    Reasoning {
        /// Reasoning delta content.
        text: String,
    },
    /// Assistant invoked a tool call.
    ToolCall {
        /// Tool call ID.
        id: ToolCallId,
        /// Tool name.
        name: ToolName,
        /// Streaming tool arguments delta.
        args_delta: String,
    },
    /// Tool invocation requires user approval.
    ApprovalRequest {
        /// Approval request ID.
        id: ApprovalId,
        /// Tool being invoked.
        tool: ToolName,
        /// Proposed arguments.
        args: serde_json::Value,
        /// Required permission level.
        permission: Permission,
        /// Optional configuration change diff preview.
        config_preview: Option<flm_agent::ConfigChangePreview>,
    },
    /// Tool call completed execution.
    ToolResult {
        /// Tool call ID.
        id: ToolCallId,
        /// Tool execution succeeded.
        ok: bool,
        /// Text preview of the result.
        preview: String,
        /// Execution duration.
        duration: Duration,
    },
    /// Context was compacted.
    ContextCompacted {
        /// Number of older messages removed from prompt context.
        removed_messages: u32,
        /// Summary message ID representing removed messages.
        summary: MessageId,
    },
    /// Performance statistics frame.
    Stats(
        /// Enclosed statistics frame.
        StatsFrame,
    ),
    /// Conversation title was generated or updated.
    Title {
        /// Generated title text.
        text: String,
    },
    /// Turn completed.
    Done {
        /// Completion reason.
        reason: FinishReason,
        /// Token usage summary.
        usage: Usage,
        /// Turn performance statistics.
        stats: TurnStats,
    },
    /// Turn execution error.
    Error(
        /// Enclosed error details.
        ChatError,
    ),
}
