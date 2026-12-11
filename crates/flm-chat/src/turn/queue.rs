//! Dual-mode message queue data model and controller for Flm Chat.
//!
//! Provides support for both Mode A (Next-Turn Prompt Queue) and Mode B
//! (Multi-Step Autonomous Task Queue) with approval and error pause gates.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::types::{ConversationId, current_timestamp_millis_i64};

/// Discriminator tag for active queue state.
pub const QUEUE_STATE_ACTIVE: &str = "active";

/// Discriminator tag for queue paused waiting for tool approval.
pub const QUEUE_STATE_PAUSED_APPROVAL: &str = "paused_for_approval";

/// Discriminator tag for queue paused due to an error.
pub const QUEUE_STATE_PAUSED_ERROR: &str = "paused_on_error";

/// Classification of queued user prompts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum QueueItemKind {
    /// Standard follow-up prompt executed after the current turn completes.
    NextTurn,
    /// Step in a multi-step checklist execution queue.
    TaskStep {
        /// 1-based step index.
        step_index: u32,
        /// Total steps in the checklist.
        total_steps: u32,
    },
}

impl QueueItemKind {
    /// Returns `true` if this item is a standard next-turn prompt.
    #[must_use]
    pub const fn is_next_turn(&self) -> bool {
        matches!(self, Self::NextTurn)
    }

    /// Returns `true` if this item is a multi-step task checklist step.
    #[must_use]
    pub const fn is_task_step(&self) -> bool {
        matches!(self, Self::TaskStep { .. })
    }

    /// Returns `(step_index, total_steps)` if this item is a `TaskStep`.
    #[must_use]
    pub const fn step_info(&self) -> Option<(u32, u32)> {
        match self {
            Self::TaskStep {
                step_index,
                total_steps,
            } => Some((*step_index, *total_steps)),
            Self::NextTurn => None,
        }
    }
}

impl fmt::Display for QueueItemKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NextTurn => f.write_str("next_turn"),
            Self::TaskStep {
                step_index,
                total_steps,
            } => write!(f, "task_step({step_index}/{total_steps})"),
        }
    }
}

/// Execution and pause state of the per-conversation message queue.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "snake_case")]
pub enum QueueState {
    /// Queue is active and will automatically dispatch the next prompt.
    #[default]
    Active,
    /// Queue is paused waiting for user interactive tool approval.
    PausedForApproval,
    /// Queue is paused due to an unrecoverable tool or generation error.
    PausedOnError,
}

impl QueueState {
    /// Returns the static string representation of the queue state.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Active => QUEUE_STATE_ACTIVE,
            Self::PausedForApproval => QUEUE_STATE_PAUSED_APPROVAL,
            Self::PausedOnError => QUEUE_STATE_PAUSED_ERROR,
        }
    }

    /// Returns `true` if the queue is active and ready to dispatch.
    #[must_use]
    pub const fn is_active(self) -> bool {
        matches!(self, Self::Active)
    }

    /// Returns `true` if the queue is paused for tool approval.
    #[must_use]
    pub const fn is_paused_for_approval(self) -> bool {
        matches!(self, Self::PausedForApproval)
    }

    /// Returns `true` if the queue is paused due to an error.
    #[must_use]
    pub const fn is_paused_on_error(self) -> bool {
        matches!(self, Self::PausedOnError)
    }

    /// Returns `true` if the queue is paused for any reason.
    #[must_use]
    pub const fn is_paused(self) -> bool {
        !self.is_active()
    }
}

impl fmt::Display for QueueState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A queued prompt message or task step awaiting execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueuedMessageItem {
    /// Unique item identifier in the queue.
    pub queue_id: String,
    /// Item kind (`NextTurn` or `TaskStep`).
    pub kind: QueueItemKind,
    /// Prompt text to submit.
    pub prompt_text: String,
    /// Optional attachment hashes or IDs.
    #[serde(default)]
    pub attachment_ids: Vec<String>,
    /// Creation timestamp in UTC milliseconds.
    pub created_at_ms: i64,
}

impl QueuedMessageItem {
    /// Creates a new next-turn prompt queue item.
    #[must_use]
    pub fn next_turn(prompt_text: impl Into<String>, attachment_ids: Vec<String>) -> Self {
        Self {
            queue_id: uuid::Uuid::new_v4().to_string(),
            kind: QueueItemKind::NextTurn,
            prompt_text: prompt_text.into(),
            attachment_ids,
            created_at_ms: current_timestamp_millis_i64(),
        }
    }

    /// Creates a new multi-step task checklist step item.
    #[must_use]
    pub fn task_step(
        prompt_text: impl Into<String>,
        step_index: u32,
        total_steps: u32,
        attachment_ids: Vec<String>,
    ) -> Self {
        Self {
            queue_id: uuid::Uuid::new_v4().to_string(),
            kind: QueueItemKind::TaskStep {
                step_index,
                total_steps,
            },
            prompt_text: prompt_text.into(),
            attachment_ids,
            created_at_ms: current_timestamp_millis_i64(),
        }
    }
}

/// Controller managing sequential message queueing and execution lifecycle per conversation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnQueueController {
    /// Conversation identifier this queue is bound to.
    pub conversation_id: ConversationId,
    /// Ordered list of pending queued messages.
    pub items: Vec<QueuedMessageItem>,
    /// Current execution or pause state of the queue.
    pub state: QueueState,
}

impl TurnQueueController {
    /// Creates a new empty turn queue controller for a conversation.
    #[must_use]
    pub const fn new(conversation_id: ConversationId) -> Self {
        Self {
            conversation_id,
            items: Vec::new(),
            state: QueueState::Active,
        }
    }

    /// Appends a new item to the queue. Returns the updated queue depth.
    pub fn enqueue(&mut self, item: QueuedMessageItem) -> usize {
        self.items.push(item);
        self.items.len()
    }

    /// Removes and returns the next item from the head of the queue if queue is active.
    pub fn dequeue_next(&mut self) -> Option<QueuedMessageItem> {
        if self.state.is_active() && !self.items.is_empty() {
            Some(self.items.remove(0))
        } else {
            None
        }
    }

    /// Peeks at the next item in the queue without removing it.
    #[must_use]
    pub fn peek_next(&self) -> Option<&QueuedMessageItem> {
        self.items.first()
    }

    /// Removes a specific item by its `queue_id`.
    pub fn remove(&mut self, queue_id: &str) -> Option<QueuedMessageItem> {
        if let Some(idx) = self.items.iter().position(|i| i.queue_id == queue_id) {
            Some(self.items.remove(idx))
        } else {
            None
        }
    }

    /// Reorders an item from `from_index` to `to_index`.
    pub fn reorder(&mut self, from_index: usize, to_index: usize) -> bool {
        let len = self.items.len();
        if from_index >= len || to_index >= len {
            return false;
        }
        let item = self.items.remove(from_index);
        self.items.insert(to_index, item);
        true
    }

    /// Edits the text and attachment contents of a queued item in place.
    pub fn edit_item(
        &mut self,
        queue_id: &str,
        new_text: String,
        new_attachments: Vec<String>,
    ) -> bool {
        if let Some(item) = self.items.iter_mut().find(|i| i.queue_id == queue_id) {
            item.prompt_text = new_text;
            item.attachment_ids = new_attachments;
            true
        } else {
            false
        }
    }

    /// Pauses the queue awaiting interactive tool approval.
    pub const fn pause_for_approval(&mut self) {
        self.state = QueueState::PausedForApproval;
    }

    /// Pauses the queue due to an error.
    pub const fn pause_on_error(&mut self) {
        self.state = QueueState::PausedOnError;
    }

    /// Resumes the queue back to active state.
    pub const fn resume(&mut self) {
        self.state = QueueState::Active;
    }

    /// Clears all queued items from the queue.
    pub fn clear(&mut self) {
        self.items.clear();
    }

    /// Returns the number of items in the queue.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.items.len()
    }

    /// Returns `true` if the queue is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}
