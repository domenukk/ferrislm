#![forbid(unsafe_code)]
//! Run-scoped unique message and tool call identifiers (`L164.B.4`).
//!
//! Step counters restart at `0` on every [`super::AgentLoop`] run, so IDs derived from the step alone
//! (`asst_step_0`, `call_0`) collide across turns of the same conversation. A [`RunIdScope`] mixes a
//! random per-run nonce into every ID it allocates; messages the loop injects outside the
//! assistant/tool step pairing (inbox batches, steering notes, corrective observations) draw from a
//! per-run monotonic sequence.

use std::sync::atomic::{AtomicU64, Ordering};

use fast_rands::Rand;

use super::budgets::{ASST_STEP_ID_PREFIX, TOOL_STEP_ID_PREFIX};
use crate::{
    parser::POSITIONAL_TOOL_CALL_ID_PREFIX,
    types::{MessageId, ToolCallId},
};

/// Prefix for messages the loop injects into history (inbox batches, steering, observations).
pub const INJECTED_MESSAGE_ID_PREFIX: &str = "loop_msg_";

/// Random per-run namespace for message and tool call IDs.
#[derive(Debug)]
pub struct RunIdScope {
    nonce: u64,
    injected: AtomicU64,
}

impl RunIdScope {
    /// Allocates a fresh scope from a randomly seeded `fast_rands` generator.
    #[must_use]
    pub fn generate() -> Self {
        Self {
            nonce: fast_rands::RomuDuoJrRand::new().next(),
            injected: AtomicU64::new(0),
        }
    }

    /// Message ID of the assistant message produced at `step`.
    #[must_use]
    pub fn assistant_message_id(&self, step: usize) -> MessageId {
        MessageId::new(format!("{ASST_STEP_ID_PREFIX}{:016x}_{step}", self.nonce))
    }

    /// Message ID of the tool-result message produced at `step`.
    #[must_use]
    pub fn tool_message_id(&self, step: usize) -> MessageId {
        MessageId::new(format!("{TOOL_STEP_ID_PREFIX}{:016x}_{step}", self.nonce))
    }

    /// Next unique ID for a message the loop injects into history.
    pub fn next_injected_message_id(&self) -> MessageId {
        let seq = self.injected.fetch_add(1, Ordering::Relaxed);
        MessageId::new(format!(
            "{INJECTED_MESSAGE_ID_PREFIX}{:016x}_{seq}",
            self.nonce
        ))
    }

    /// Tool call ID of the `index`-th call emitted at `step`.
    #[must_use]
    pub fn tool_call_id(&self, step: usize, index: usize) -> ToolCallId {
        ToolCallId::new(format!(
            "{POSITIONAL_TOOL_CALL_ID_PREFIX}{:016x}_{step}_{index}",
            self.nonce
        ))
    }
}
