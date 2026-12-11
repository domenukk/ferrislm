#![forbid(unsafe_code)]
//! Agent loop diagnostic and lifecycle events.

use std::{fmt, time::Duration};

use serde::{Deserialize, Serialize};

use crate::{
    agent_loop::budgets::AgentPhase,
    provenance::Provenance,
    types::{ToolCallId, ToolName},
};

/// Event emitted when the agent loop enters the `Execute` phase, signaling an idle gap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Yielded {
    /// Estimated idle duration during tool execution, if known.
    pub expected_idle: Option<Duration>,
}

/// Handler notified when the agent loop yields during tool execution.
pub trait YieldHandler: Send + Sync {
    /// Called when the agent loop yields entering tool execution.
    fn on_yield(&self, event: Yielded);

    /// Demotes a parent session returning an RAII guard that restores parent state on drop (`L83.B.5`).
    fn demote_parent(
        &self,
        _parent_id: &crate::types::SessionId,
    ) -> Option<Box<dyn std::any::Any + Send>> {
        None
    }
}

/// A no-op yield handler.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoopYieldHandler;

impl YieldHandler for NoopYieldHandler {
    fn on_yield(&self, _event: Yielded) {}
}

/// A closure-backed yield handler.
pub struct FnYieldHandler<F>
where
    F: Fn(Yielded) + Send + Sync,
{
    handler: F,
}

impl<F> fmt::Debug for FnYieldHandler<F>
where
    F: Fn(Yielded) + Send + Sync,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("FnYieldHandler")
    }
}

impl<F> FnYieldHandler<F>
where
    F: Fn(Yielded) + Send + Sync,
{
    /// Creates a new closure-backed yield handler.
    #[must_use]
    pub const fn new(handler: F) -> Self {
        Self { handler }
    }
}

impl<F> YieldHandler for FnYieldHandler<F>
where
    F: Fn(Yielded) + Send + Sync,
{
    fn on_yield(&self, event: Yielded) {
        (self.handler)(event);
    }
}

/// Diagnostic event emitted during agent loop execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AgentLoopEvent {
    /// The agent transitioned into a new lifecycle phase.
    PhaseTransition {
        /// Step index (0-based).
        step: usize,
        /// New lifecycle phase.
        phase: AgentPhase,
    },
    /// Content token chunk emitted by backend.
    TokenChunk(String),
    /// Reasoning token chunk emitted by backend `<think>`.
    ReasoningChunk(String),
    /// Tool-gap yielded notification.
    Yielded(Yielded),
    /// Tool invocation started.
    ToolExecutionStarted {
        /// ID of tool call.
        call_id: ToolCallId,
        /// Name of tool.
        name: ToolName,
    },
    /// Tool invocation completed with provenance.
    ToolExecutionCompleted {
        /// ID of tool call.
        call_id: ToolCallId,
        /// Name of tool.
        name: ToolName,
        /// Whether tool execution returned an error.
        is_error: bool,
        /// Provenance tracking the origin of the tool output.
        provenance: Provenance,
    },
    /// Context window compaction started (emitted before running the active-model LLM summarization pass).
    ContextCompactionStarted {
        /// Estimated token count before compaction.
        before_tokens: u32,
        /// Available context token budget.
        available_tokens: u32,
        /// Number of older turns outside the protected tail scheduled for summarization/eviction.
        candidate_turns: u32,
        /// Maximum output token budget allocated exclusively for the LLM prose summary.
        summary_token_budget: u32,
    },
    /// Context window history was compacted to adhere to token budget limits.
    ContextCompacted(crate::context::ContextCompactedEvent),
}
