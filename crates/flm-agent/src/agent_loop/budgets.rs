#![forbid(unsafe_code)]
//! Execution budgets, lifecycle phases, termination reasons, and telemetry statistics.

use std::{fmt, time::Duration};

use serde::{Deserialize, Serialize};

use crate::{message::Message, tool::MAX_PARALLEL_TOOL_CALLS};

/// Default maximum number of loop steps per turn (8).
pub const DEFAULT_MAX_STEPS: usize = 8;

/// Default maximum total tool calls per turn (16).
pub const DEFAULT_MAX_TOOL_CALLS: usize = 16;

/// Default maximum tokens generated per turn (4096).
pub const DEFAULT_TOKEN_BUDGET: usize = 4096;

/// Default wall clock execution timeout (5 minutes).
pub const DEFAULT_WALL_CLOCK_TIMEOUT: Duration = Duration::from_mins(5);

/// Default sampling temperature for model generation (0.7).
pub const DEFAULT_GENERATION_TEMPERATURE: f32 = 0.7;

/// Default nucleus sampling top-p for model generation (0.9).
pub const DEFAULT_GENERATION_TOP_P: f32 = 0.9;

/// Message ID for injected system prompt messages.
pub const SYSTEM_MESSAGE_ID: &str = "msg_system";

/// Prefix for assistant step message IDs.
pub const ASST_STEP_ID_PREFIX: &str = "asst_step_";

/// Prefix for tool step message IDs.
pub const TOOL_STEP_ID_PREFIX: &str = "tool_step_";

/// Lifecycle phases of the agent execution loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AgentPhase {
    /// Rendering prompt from history and tool specifications.
    Render,
    /// Model inference generating tokens.
    Generate,
    /// Parsing assistant output and extracting tool calls.
    Parse,
    /// Evaluating security policies and user approvals.
    Approve,
    /// Executing approved tools and emitting tool-gap yield.
    Execute,
    /// Feeding tool results back into conversation history.
    Observe,
    /// Loop execution completed.
    Done,
}

/// Category of budget that can be exceeded by an agent run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BudgetKind {
    /// Maximum allowed loop steps exceeded.
    Steps,
    /// Maximum allowed tool calls exceeded.
    ToolCalls,
    /// Maximum allowed token generation budget exceeded.
    Tokens,
    /// Wall clock timeout exceeded.
    WallClock,
}

impl fmt::Display for BudgetKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Steps => f.write_str("steps"),
            Self::ToolCalls => f.write_str("tool_calls"),
            Self::Tokens => f.write_str("tokens"),
            Self::WallClock => f.write_str("wall_clock"),
        }
    }
}

/// Strongly-typed reason explaining why the agent loop terminated.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum FinishReason {
    /// Completed normally with a final assistant message.
    Stop,
    /// Generation stopped because token length or context limit was reached.
    Length,
    /// Generation stopped at tool call phase without execution.
    ToolCalls,
    /// Generation stopped due to content filtering or moderation.
    ContentFilter,
    /// Execution halted because an infinite tool call loop or cycle was detected.
    LoopDetected {
        /// Diagnostic description of the detected loop or cycle.
        details: String,
    },
    /// Wall-clock execution timeout expired.
    Timeout,
    /// An explicit step, tool call, or token budget was exceeded.
    BudgetExceeded(BudgetKind),
    /// Execution was cancelled by caller or signal.
    Cancelled,
    /// The model kept emitting unparseable tool calls after every corrective observation.
    MalformedToolCalls {
        /// Consecutive malformed steps, including the final one.
        attempts: usize,
    },
    /// Fatal error encountered during generation or dispatch.
    Error(String),
}

/// Execution budgets constraining an agent run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentBudgets {
    /// Maximum allowed loop steps (`Render -> ... -> Observe`).
    pub max_steps: usize,
    /// Maximum total tool calls across the entire turn.
    pub max_tool_calls: usize,
    /// Maximum total generated tokens across all steps.
    pub token_budget: usize,
    /// Maximum total wall clock duration allowed.
    pub wall_clock_timeout: Duration,
    /// Maximum parallel tool invocations.
    pub max_parallel_tool_calls: usize,
    /// Maximum post-cancellation acknowledgement steps granted to the model (`L80.B.2`).
    pub max_post_cancel_steps: usize,
}

impl Default for AgentBudgets {
    fn default() -> Self {
        Self {
            max_steps: DEFAULT_MAX_STEPS,
            max_tool_calls: DEFAULT_MAX_TOOL_CALLS,
            token_budget: DEFAULT_TOKEN_BUDGET,
            wall_clock_timeout: DEFAULT_WALL_CLOCK_TIMEOUT,
            max_parallel_tool_calls: MAX_PARALLEL_TOOL_CALLS,
            max_post_cancel_steps: flm_config::AgentTunablesConfig::default().max_post_cancel_steps,
        }
    }
}

impl AgentBudgets {
    /// Creates a new `AgentBudgets` configuration with defaults.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the maximum post-cancellation acknowledgement steps (`L80.B.2`).
    #[must_use]
    pub const fn with_max_post_cancel_steps(mut self, steps: usize) -> Self {
        self.max_post_cancel_steps = steps;
        self
    }

    /// Sets the maximum loop steps budget.
    #[must_use]
    pub const fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.max_steps = max_steps;
        self
    }

    /// Sets the maximum tool calls budget.
    #[must_use]
    pub const fn with_max_tool_calls(mut self, max_tool_calls: usize) -> Self {
        self.max_tool_calls = max_tool_calls;
        self
    }

    /// Sets the maximum token generation budget.
    #[must_use]
    pub const fn with_token_budget(mut self, token_budget: usize) -> Self {
        self.token_budget = token_budget;
        self
    }

    /// Sets the wall-clock execution timeout.
    #[must_use]
    pub const fn with_wall_clock_timeout(mut self, timeout: Duration) -> Self {
        self.wall_clock_timeout = timeout;
        self
    }

    /// Sets the maximum parallel tool calls limit.
    #[must_use]
    pub const fn with_max_parallel_tool_calls(mut self, parallel: usize) -> Self {
        self.max_parallel_tool_calls = parallel;
        self
    }
}

/// Timeout semantics applied to [`AgentBudgets::wall_clock_timeout`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum AgentTimeoutMode {
    /// Hard cap on total elapsed wall-clock time from turn start.
    #[default]
    WallClock,
    /// Cap on inactivity time since the last streamed token event or tool completion.
    Inactivity,
}

/// Execution telemetry and statistics for an agent turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct AgentStats {
    /// Number of loop steps executed.
    pub steps: usize,
    /// Total tool calls invoked.
    pub tool_calls: usize,
    /// Total tokens generated during the turn.
    pub tokens_consumed: usize,
    /// Total elapsed wall clock time.
    pub wall_clock_duration: Duration,
    /// Number of prefix tokens reused or cached during the turn.
    #[serde(default)]
    pub cached_prefix_tokens: usize,
    /// Total time spent waiting on model inference / token streaming across all steps.
    #[serde(default)]
    pub generation_duration: Duration,
    /// Total time spent executing tool calls across all steps.
    #[serde(default)]
    pub tool_execution_duration: Duration,
}

/// Final outcome of executing an agent loop turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentOutcome {
    /// Updated conversation history with assistant and tool messages.
    pub messages: Vec<Message>,
    /// Termination reason.
    pub finish_reason: FinishReason,
    /// Telemetry and execution metrics.
    pub stats: AgentStats,
    /// Non-blocking turn suspension state when `wait_for` parks the turn on pending handles (`L72.B.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parked: Option<crate::tools::schedule::ParkedTurn>,
}

/// Step-level control flow decision returned by each `AgentLoop` step (`L72.B.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum StepControl {
    /// Continue to the next `Render -> Generate -> ... -> Observe` iteration.
    Continue,
    /// Suspend the turn in `IdleAwaitingInbox` without blocking or polling (`L72.B.1`).
    Park(crate::tools::schedule::ParkedTurn),
    /// Terminate the turn with the given [`FinishReason`].
    Complete(FinishReason),
}

impl AgentOutcome {
    /// Returns the terminal [`StepControl`] decision that concluded this turn (`L72.B.1`).
    #[must_use]
    pub fn step_control(&self) -> StepControl {
        if let Some(parked) = &self.parked {
            StepControl::Park(parked.clone())
        } else {
            StepControl::Complete(self.finish_reason.clone())
        }
    }
}
