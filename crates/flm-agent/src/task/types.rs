#![forbid(unsafe_code)]
//! Strongly-typed task records, kinds, statuses, and checkpoints for durable execution.

use std::fmt;

use serde::{Deserialize, Serialize};

pub use crate::types::{ConversationId, MessageId, ModelId, TaskId, ToolCallId, TurnId};
use crate::{
    agent_loop::budgets::AgentBudgets,
    message::Message,
    names::{
        TASK_KIND_GENERATION, TASK_KIND_MODEL_DOWNLOAD, TASK_KIND_SUMMARISE, TASK_KIND_TITLE_GEN,
        TASK_KIND_TOOL_CALL, TASK_STATUS_CANCELLED, TASK_STATUS_COMPLETED, TASK_STATUS_FAILED,
        TASK_STATUS_PENDING, TASK_STATUS_RUNNING, TASK_STATUS_SUSPENDED,
    },
};

/// Returns the current Unix timestamp in seconds.
#[must_use]
pub fn current_timestamp_secs() -> u64 {
    flm_common::Clock::now_epoch_ms().div_euclid(1000)
}

/// Discriminant describing the functional kind and domain payload of a durable task.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", content = "payload")]
pub enum TaskKind {
    /// Multi-step conversation generation turn.
    Generation {
        /// Associated turn identifier.
        turn: TurnId,
    },
    /// Standalone asynchronous tool execution.
    ToolCall {
        /// Unique tool call invocation identifier.
        id: ToolCallId,
    },
    /// Context compaction conversation summarization task.
    Summarise {
        /// Target conversation identifier.
        conv: ConversationId,
    },
    /// Automated conversation title generation.
    TitleGen {
        /// Target conversation identifier.
        conv: ConversationId,
    },
    /// Background model weights bundle download.
    ModelDownload {
        /// Target model identifier.
        model: ModelId,
    },
}

impl TaskKind {
    /// Returns the canonical kind string identifier.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Generation { .. } => TASK_KIND_GENERATION,
            Self::ToolCall { .. } => TASK_KIND_TOOL_CALL,
            Self::Summarise { .. } => TASK_KIND_SUMMARISE,
            Self::TitleGen { .. } => TASK_KIND_TITLE_GEN,
            Self::ModelDownload { .. } => TASK_KIND_MODEL_DOWNLOAD,
        }
    }
}

impl fmt::Display for TaskKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Lifecycle status of a durable task.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", content = "reason")]
pub enum TaskStatus {
    /// Task is queued and waiting for initial dispatch.
    Pending,
    /// Task is actively executing on worker or engine.
    Running,
    /// Task execution is paused or backgrounded.
    Suspended,
    /// Task successfully finished all steps.
    Completed,
    /// Task terminated abnormally with an error reason.
    Failed {
        /// Explanation of failure.
        reason: String,
    },
    /// Task was explicitly cancelled by user or signal.
    Cancelled,
}

impl TaskStatus {
    /// Returns whether the task is currently active/in-flight and requires recovery on startup.
    #[must_use]
    pub const fn is_in_flight(&self) -> bool {
        matches!(self, Self::Pending | Self::Running | Self::Suspended)
    }

    /// Returns whether the task has reached a terminal state.
    #[must_use]
    pub const fn is_terminal(&self) -> bool {
        matches!(
            self,
            Self::Completed | Self::Failed { .. } | Self::Cancelled
        )
    }

    /// Returns the canonical status string identifier.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Pending => TASK_STATUS_PENDING,
            Self::Running => TASK_STATUS_RUNNING,
            Self::Suspended => TASK_STATUS_SUSPENDED,
            Self::Completed => TASK_STATUS_COMPLETED,
            Self::Failed { .. } => TASK_STATUS_FAILED,
            Self::Cancelled => TASK_STATUS_CANCELLED,
        }
    }
}

impl fmt::Display for TaskStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Checkpoint snapshot storing everything needed to resume generation without KV persistence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskCheckpoint {
    /// Current step index in multi-step agent loop.
    pub step: usize,
    /// Tree leaf message identifier at this checkpoint.
    pub head: MessageId,
    /// Tool calls that were requested and pending dispatch at checkpoint time.
    pub pending_tool_calls: Vec<ToolCallId>,
    /// Tool calls that have completed execution in this turn.
    pub completed_tool_calls: Vec<ToolCallId>,
    /// Reconstructed conversation messages for the turn.
    pub messages: Vec<Message>,
    /// Snapshot of remaining resource budgets.
    pub budgets_remaining: AgentBudgets,
    /// Random generator seed for deterministic turn replay.
    pub seed: Option<u64>,
    /// Persisted execution taint state across step and crash/resume boundaries.
    #[serde(default)]
    pub turn_taint: crate::provenance::TurnTaint,
    /// Checkpoint update timestamp (UTC seconds).
    pub updated_at: u64,
}

impl TaskCheckpoint {
    /// Creates an initial checkpoint for starting a turn.
    #[must_use]
    pub fn new_initial(head: MessageId, messages: Vec<Message>, budgets: AgentBudgets) -> Self {
        let mut turn_taint = crate::provenance::TurnTaint::new();
        turn_taint.reconstruct_from_messages(&messages);
        Self {
            step: 0,
            head,
            pending_tool_calls: Vec::new(),
            completed_tool_calls: Vec::new(),
            messages,
            budgets_remaining: budgets,
            seed: None,
            turn_taint,
            updated_at: current_timestamp_secs(),
        }
    }
}

/// Full durable task record persisted on disk with write-ahead checkpoints.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskRecord {
    /// Unique task identifier.
    pub id: TaskId,
    /// Task functional category and payload.
    pub kind: TaskKind,
    /// Current lifecycle status.
    pub status: TaskStatus,
    /// Step-level checkpoint state for resume-on-start.
    pub checkpoint: TaskCheckpoint,
    /// Number of execution attempts.
    pub attempts: u32,
    /// Creation timestamp (UTC seconds).
    pub created_at: u64,
    /// Last update timestamp (UTC seconds).
    pub updated_at: u64,
    /// Optional failure or diagnostic details.
    pub error: Option<String>,
}

impl TaskRecord {
    /// Creates a new task record in `Pending` status.
    #[must_use]
    pub fn new(id: TaskId, kind: TaskKind, checkpoint: TaskCheckpoint) -> Self {
        let now = current_timestamp_secs();
        Self {
            id,
            kind,
            status: TaskStatus::Pending,
            checkpoint,
            attempts: 0,
            created_at: now,
            updated_at: now,
            error: None,
        }
    }

    /// Marks the task as running, incrementing attempt counter.
    pub fn mark_running(&mut self) {
        self.status = TaskStatus::Running;
        self.attempts = self.attempts.saturating_add(1);
        self.updated_at = current_timestamp_secs();
    }

    /// Marks the task as completed.
    pub fn mark_completed(&mut self) {
        self.status = TaskStatus::Completed;
        self.updated_at = current_timestamp_secs();
    }

    /// Marks the task as failed with an explanation.
    pub fn mark_failed(&mut self, reason: impl Into<String>) {
        let reason_str = reason.into();
        self.error = Some(reason_str.clone());
        self.status = TaskStatus::Failed { reason: reason_str };
        self.updated_at = current_timestamp_secs();
    }

    /// Updates the checkpoint state and timestamp.
    pub fn update_checkpoint(&mut self, checkpoint: TaskCheckpoint) {
        self.checkpoint = checkpoint;
        self.updated_at = current_timestamp_secs();
    }
}
