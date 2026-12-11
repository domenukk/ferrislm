//! Submodule `events_tail` extracted from `events.rs` (`L113.B`).

pub(super) use super::*;

impl ChatEvent {
    /// Extracts [`OperationProgress`] when `self` is [`ChatEvent::OperationProgress`].
    #[must_use]
    pub fn as_operation_progress(&self) -> Option<OperationProgress> {
        match self {
            Self::OperationProgress {
                op,
                done,
                total,
                stage,
            } => Some(OperationProgress {
                op: *op,
                done: *done,
                total: *total,
                stage: stage.clone(),
            }),
            _ => None,
        }
    }

    /// Returns the static tag string identifying this event variant.
    #[must_use]
    pub const fn event_type(&self) -> &'static str {
        match self {
            Self::TurnStarted { .. } => EVENT_TYPE_TURN_STARTED,
            Self::Resumed { .. } => EVENT_TYPE_RESUMED,
            Self::Queued { .. } => EVENT_TYPE_QUEUED,
            Self::Delta { .. } => EVENT_TYPE_DELTA,
            Self::AssistantDelta { .. } => EVENT_TYPE_ASSISTANT_DELTA,
            Self::Reasoning { .. } => EVENT_TYPE_REASONING,
            Self::ThinkingDelta { .. } => EVENT_TYPE_THINKING_DELTA,
            Self::TurnCommitted { .. } => EVENT_TYPE_TURN_COMMITTED,
            Self::ToolCall { .. } => EVENT_TYPE_TOOL_CALL,
            Self::ApprovalRequest { .. } => EVENT_TYPE_APPROVAL_REQUEST,
            Self::ApprovalWithdrawn { .. } => EVENT_TYPE_APPROVAL_WITHDRAWN,
            Self::UserQuestionRequested { .. } => EVENT_TYPE_USER_QUESTION_REQUESTED,
            Self::ToolResult { .. } => EVENT_TYPE_TOOL_RESULT,
            Self::ContextCompacted { .. } => EVENT_TYPE_CONTEXT_COMPACTED,
            Self::Stats(_) => EVENT_TYPE_STATS,
            Self::InferenceTelemetry(_) => EVENT_TYPE_INFERENCE_TELEMETRY,
            Self::Title { .. } => EVENT_TYPE_TITLE,
            Self::Done { .. } => EVENT_TYPE_DONE,
            Self::Error(_) => EVENT_TYPE_ERROR,
            Self::ConflictResolutionRequired(_) => EVENT_TYPE_CONFLICT_RESOLUTION_REQUIRED,
            Self::EventLoss { .. } => EVENT_TYPE_EVENT_LOSS,
            Self::ToolStream { .. } => EVENT_TYPE_TOOL_STREAM,
            Self::BtwStreamDelta { .. } => EVENT_TYPE_BTW_STREAM_DELTA,
            Self::OperationProgress { .. } => EVENT_TYPE_OPERATION_PROGRESS,
            Self::TerminalBlockStarted { .. } => EVENT_TYPE_TERMINAL_BLOCK_STARTED,
            Self::TerminalOutputDelta { .. } => EVENT_TYPE_TERMINAL_OUTPUT_DELTA,
            Self::TerminalBlockFinished { .. } => EVENT_TYPE_TERMINAL_BLOCK_FINISHED,
            Self::ConversationSummaryUpdated { .. } => EVENT_TYPE_CONVERSATION_SUMMARY_UPDATED,
            Self::AttentionAlert { .. } => EVENT_TYPE_ATTENTION_ALERT,
            Self::UserNotice(_) => EVENT_TYPE_USER_NOTICE,
            Self::EnsembleTurnCreated { .. } => EVENT_TYPE_ENSEMBLE_TURN_CREATED,
            Self::EnsembleBranchUpdated { .. } => EVENT_TYPE_ENSEMBLE_BRANCH_UPDATED,
            Self::EnsembleTurnResolved { .. } => EVENT_TYPE_ENSEMBLE_TURN_RESOLVED,
            Self::LivePhaseChanged(_) => EVENT_TYPE_LIVE_PHASE_CHANGED,
        }
    }

    /// Renders a styled terminal ANSI summary box when `self` is [`ChatEvent::ContextCompacted`].
    #[must_use]
    pub fn format_cli_compaction_box(&self) -> Option<String> {
        match self {
            Self::ContextCompacted {
                before_tokens,
                after_tokens,
                evicted_turns,
                removed_messages,
                preserved_bookmarks_count,
                preserved_user_prompts_count,
                summary_preview,
                summary,
            } => {
                let cce = flm_agent::ContextCompactedEvent {
                    before_tokens: *before_tokens,
                    after_tokens: *after_tokens,
                    evicted_turns: *evicted_turns,
                    removed_messages: *removed_messages,
                    preserved_bookmarks_count: *preserved_bookmarks_count,
                    preserved_user_prompts_count: *preserved_user_prompts_count,
                    summary_preview: summary_preview.clone(),
                    summary_generated: true,
                    summary_message_id: Some(summary.clone()),
                };
                Some(cce.format_cli_banner())
            }
            _ => None,
        }
    }

    /// Serializes this event into WebSocket text frame JSON.
    ///
    /// # Errors
    /// Returns [`ChatError::Serialization`] if JSON serialization fails.
    pub fn to_ws_json(&self) -> Result<String, ChatError> {
        serde_json::to_string(self).map_err(ChatError::from)
    }

    /// Deserializes a WebSocket JSON frame into a [`ChatEvent`].
    ///
    /// # Errors
    /// Returns [`ChatError::Serialization`] if JSON parsing fails.
    pub fn from_ws_json(json: &str) -> Result<Self, ChatError> {
        serde_json::from_str(json).map_err(ChatError::from)
    }

    /// Reduces this event into an `OpenAI`-compatible SSE text chunk format.
    ///
    /// Returns `None` for events that do not map to `OpenAI` streaming chunks.
    #[must_use]
    pub fn to_openai_sse_chunk(&self, chunk_id: &str, model: &str) -> Option<String> {
        let timestamp = current_timestamp_secs();
        match self {
            Self::Delta { text } | Self::AssistantDelta { text, .. } => {
                Some(sse_delta_chunk(chunk_id, model, timestamp, text))
            }
            Self::Reasoning { text } | Self::ThinkingDelta { text, .. } => {
                Some(sse_reasoning_chunk(chunk_id, model, timestamp, text))
            }
            Self::ToolCall {
                id,
                name,
                args_delta,
            } => Some(sse_tool_call_chunk(
                chunk_id, model, timestamp, id, name, args_delta,
            )),
            Self::Done { reason, usage, .. } => {
                Some(sse_done_chunk(chunk_id, model, timestamp, *reason, usage))
            }
            Self::Error(err) => Some(sse_error_chunk(err)),
            Self::TurnStarted { .. }
            | Self::Queued { .. }
            | Self::ApprovalRequest { .. }
            | Self::ApprovalWithdrawn { .. }
            | Self::UserQuestionRequested { .. }
            | Self::ToolResult { .. }
            | Self::ContextCompacted { .. }
            | Self::Stats(_)
            | Self::InferenceTelemetry(_)
            | Self::Title { .. }
            | Self::TurnCommitted { .. }
            | Self::Resumed { .. }
            | Self::ConflictResolutionRequired(_)
            | Self::EventLoss { .. }
            | Self::BtwStreamDelta { .. }
            | Self::OperationProgress { .. }
            | Self::TerminalBlockStarted { .. }
            | Self::TerminalOutputDelta { .. }
            | Self::TerminalBlockFinished { .. }
            | Self::ConversationSummaryUpdated { .. }
            | Self::AttentionAlert { .. }
            | Self::UserNotice(_)
            | Self::EnsembleTurnCreated { .. }
            | Self::EnsembleBranchUpdated { .. }
            | Self::EnsembleTurnResolved { .. }
            | Self::LivePhaseChanged(_)
            | Self::ToolStream { .. } => None,
        }
    }
}

/// Free function helper rendering the styled ANSI compaction summary box when `event` is [`ChatEvent::ContextCompacted`].
#[must_use]
pub fn format_cli_compaction_box(event: &ChatEvent) -> Option<String> {
    event.format_cli_compaction_box()
}

impl fmt::Display for ChatEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.event_type())
    }
}

/// Durable record wrapping a [`ChatEvent`] with persistence envelope metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatEventRecord {
    /// Unique event entry ID.
    pub id: EventId,
    /// Conversation owning this event.
    pub conversation_id: ConversationId,
    /// Turn ID during which this event was emitted.
    pub turn_id: Option<TurnId>,
    /// UTC timestamp (seconds).
    pub timestamp: u64,
    /// Event body.
    pub event: ChatEvent,
}

impl ChatEventRecord {
    /// Creates a new event record with auto-generated ID and current timestamp.
    #[must_use]
    pub fn new(conversation_id: ConversationId, turn_id: Option<TurnId>, event: ChatEvent) -> Self {
        Self {
            id: EventId::generate(),
            conversation_id,
            turn_id,
            timestamp: current_timestamp_secs(),
            event,
        }
    }
}
