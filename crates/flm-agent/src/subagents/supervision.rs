//! Sub-Agent Supervision, Attach & Steer (L30.13 - L30.20)

use serde::{Deserialize, Serialize};

pub use crate::subagent_fork::{ContextForkMode, SubagentSpec};

/// Budget limitations for a subagent run.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct RunBudget {
    /// Maximum tokens the subagent can consume.
    pub max_tokens: u64,
    /// Maximum number of tool execution steps allowed.
    pub max_tool_calls: u32,
    /// Total wall clock execution limits in milliseconds.
    pub max_wall_clock_ms: u64,
}

/// A structured summary contract returned by a child subagent to its parent context.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ResultContract {
    /// Result summary written by the subagent.
    pub summary: String,
    /// Links and citations used by the subagent during execution.
    pub citations: Vec<String>,
    /// Paths to generated artifacts.
    pub artifacts: Vec<String>,
}

/// Reason for a run being suspended.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum SuspendReason {
    /// Assigned limits were hit.
    BudgetExhausted,
    /// The user explicitly intercepted the loop.
    UserPaused,
}

/// Current state of a subagent run.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum RunState {
    /// Run is currently executing.
    Running,
    /// Run is paused, awaiting intervention or budget refilling.
    Suspended(SuspendReason),
    /// Run has successfully terminated with isolated output.
    Completed(ResultContract),
    /// Run was cancelled externally.
    Cancelled,
    /// Run failed with a critical internal engine layer error.
    Failed(String),
}

/// Modes for attaching to a running subagent.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum AttachMode {
    /// Request the most recent `tail` events of execution.
    Replay {
        /// Count of recent events to stream immediately.
        tail: usize,
    },
    /// Subscribes directly to active streaming without historical playback.
    LiveOnly,
}

/// A view snapshot into the current active state of a subagent run.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RunView {
    /// The current state metric.
    pub state: RunState,
    /// Immediate view of consumption against limits.
    pub budget_remaining: RunBudget,
    /// Indicates number of unread steering messages queued.
    pub queued_notes: usize,
}

/// A human or supervisor generated steering instruction formatted as a prompt note.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct UserNote {
    /// Textually embedded direction.
    pub note: String,
}

/// Default maximum recursion depth for supervised subagent spawning (`L79.B.2`).
pub const DEFAULT_MAX_SUBAGENT_DEPTH: u32 = 3;

impl RunBudget {
    /// Return the wall-clock timeout as a [`std::time::Duration`].
    #[must_use]
    pub const fn max_wall_clock(&self) -> std::time::Duration {
        std::time::Duration::from_millis(self.max_wall_clock_ms)
    }

    /// Return the default maximum recursion depth (`DEFAULT_MAX_SUBAGENT_DEPTH`).
    #[must_use]
    pub const fn max_depth(&self) -> u32 {
        DEFAULT_MAX_SUBAGENT_DEPTH
    }
}

/// Handle to manage and interact with a running subagent synchronously on the orchestrator thread.
#[derive(Debug)]
pub struct RunHandle {
    /// Current internal execution state tracking.
    pub state: RunState,
    /// Approved constraints against which the subagent is currently operating.
    pub budget: RunBudget,
    /// Thread-safe queued instructions pending the next tool gap.
    pub notes: Vec<UserNote>,
    /// Current nesting depth (`0` for root, `parent.depth + 1` for child).
    pub depth: u32,
    /// Maximum allowed recursion depth.
    pub max_depth: u32,
    /// Cumulative tokens consumed by this run.
    pub consumed_tokens: u64,
    /// Cumulative tool calls executed by this run.
    pub consumed_tool_calls: u32,
    /// True while KV cache and trajectory state remain resident across suspension/resumption.
    pub kv_state_preserved: bool,
    /// Preserved trajectory notes/turns across suspension and `grant_budget` resumption.
    pub trajectory_messages: Vec<String>,
}

impl RunHandle {
    /// Establishes a new run handle with the specific allotted budget.
    #[must_use]
    pub const fn new(budget: RunBudget) -> Self {
        Self {
            state: RunState::Running,
            budget,
            notes: Vec::new(),
            depth: 0,
            max_depth: DEFAULT_MAX_SUBAGENT_DEPTH,
            consumed_tokens: 0,
            consumed_tool_calls: 0,
            kv_state_preserved: true,
            trajectory_messages: Vec::new(),
        }
    }

    /// Record token and tool-call usage; if budget is reached, suspends with [`SuspendReason::BudgetExhausted`] (never fails) while preserving KV and trajectory state (`L79.B.2`).
    pub fn record_usage(
        &mut self,
        tokens_delta: u64,
        tool_calls_delta: u32,
        trajectory_entry: Option<String>,
    ) -> RunState {
        self.consumed_tokens = self.consumed_tokens.saturating_add(tokens_delta);
        self.consumed_tool_calls = self.consumed_tool_calls.saturating_add(tool_calls_delta);
        if let Some(entry) = trajectory_entry {
            self.trajectory_messages.push(entry);
        }
        self.kv_state_preserved = true;
        let tokens_exhausted =
            self.budget.max_tokens > 0 && self.consumed_tokens >= self.budget.max_tokens;
        let tools_exhausted = self.budget.max_tool_calls > 0
            && self.consumed_tool_calls >= self.budget.max_tool_calls;
        if tokens_exhausted || tools_exhausted {
            self.state = RunState::Suspended(SuspendReason::BudgetExhausted);
        }
        self.state.clone()
    }

    /// Safely computes instantaneous diagnostic data via an active attachment.
    #[must_use]
    pub fn attach(&self, _mode: AttachMode) -> RunView {
        RunView {
            state: self.state.clone(),
            budget_remaining: RunBudget {
                max_tokens: self.budget.max_tokens.saturating_sub(self.consumed_tokens),
                max_tool_calls: self
                    .budget
                    .max_tool_calls
                    .saturating_sub(self.consumed_tool_calls),
                max_wall_clock_ms: self.budget.max_wall_clock_ms,
            },
            queued_notes: self.notes.len(),
        }
    }

    /// Queues a `UserNote` to dynamically pivot the direction at the next tool boundary.
    pub fn steer(&mut self, note: String) {
        self.notes.push(UserNote { note });
    }

    /// Requests preemptive cooperative suspension.
    pub fn pause(&mut self) {
        if self.state == RunState::Running {
            self.state = RunState::Suspended(SuspendReason::UserPaused);
        }
    }

    /// Evicts the subagent scheduling state immediately by setting to Cancelled.
    pub fn cancel(&mut self) {
        self.state = RunState::Cancelled;
    }

    /// Slices additional resource capacity onto the underlying run allowance, resuming in-place without losing KV or trajectory state (`L79.B.2`).
    pub fn grant_budget(&mut self, additional: RunBudget) {
        self.budget.max_tokens = self.budget.max_tokens.saturating_add(additional.max_tokens);
        self.budget.max_tool_calls = self
            .budget
            .max_tool_calls
            .saturating_add(additional.max_tool_calls);
        self.budget.max_wall_clock_ms = self
            .budget
            .max_wall_clock_ms
            .saturating_add(additional.max_wall_clock_ms);
        if self.state == RunState::Suspended(SuspendReason::BudgetExhausted) {
            let tokens_ok =
                self.budget.max_tokens == 0 || self.consumed_tokens < self.budget.max_tokens;
            let tools_ok = self.budget.max_tool_calls == 0
                || self.consumed_tool_calls < self.budget.max_tool_calls;
            if tokens_ok && tools_ok {
                self.state = RunState::Running;
            }
        }
    }

    /// Trigger evaluation threshold exhaust testing manually.
    pub fn exhaust_budget(&mut self) {
        self.kv_state_preserved = true;
        self.state = RunState::Suspended(SuspendReason::BudgetExhausted);
    }

    /// Consumes and clears all pending buffered instructions.
    pub fn check_notes_and_isolation(&mut self) -> Vec<UserNote> {
        let n = self.notes.clone();
        self.notes.clear();
        n
    }

    /// Finishes the cycle encapsulating outputs cleanly inside limits defined by L30.18 Context Isolation rules.
    pub fn finish(&mut self, contract: ResultContract) {
        self.state = RunState::Completed(contract);
    }
}

impl crate::subagent::SubagentSupervisor {
    /// Registers a supervised subagent run with [`RunBudget`] and enforces `requested_caps ⊆ parent_caps` (`L79.B.2`).
    ///
    /// # Errors
    /// Returns an error string if `requested_caps` is not a subset (`⊆`) of `parent_caps`.
    pub fn register_supervised_budget_and_caps(
        &self,
        run_id: &str,
        budget: RunBudget,
        parent_caps: crate::host_capabilities::CapabilitySet,
        requested_caps: crate::host_capabilities::CapabilitySet,
    ) -> Result<(), String> {
        let _depth = self.register_supervised_child_with_depth(
            run_id,
            budget,
            0,
            DEFAULT_MAX_SUBAGENT_DEPTH,
            parent_caps,
            requested_caps,
        )?;
        Ok(())
    }

    /// Registers a supervised child run enforcing `requested_caps ⊆ parent_caps` and `depth = parent.depth + 1 <= max_depth` (`L79.B.2`).
    ///
    /// # Errors
    /// Returns an error string if `requested_caps` is not a subset of `parent_caps` or `depth > max_depth`.
    pub fn register_supervised_child_with_depth(
        &self,
        run_id: &str,
        budget: RunBudget,
        parent_depth: u32,
        max_depth: u32,
        parent_caps: crate::host_capabilities::CapabilitySet,
        requested_caps: crate::host_capabilities::CapabilitySet,
    ) -> Result<u32, String> {
        if !requested_caps.is_subset_of(&parent_caps) {
            return Err(format!(
                "Subagent '{run_id}' CapabilitySet violates subset invariant: requested {requested_caps:?} is not a subset of parent {parent_caps:?}"
            ));
        }
        let child_depth = parent_depth.saturating_add(1);
        if child_depth > max_depth {
            return Err(format!(
                "Subagent '{run_id}' depth {child_depth} exceeds max_depth {max_depth}"
            ));
        }
        let mut handle = RunHandle::new(budget);
        handle.depth = child_depth;
        handle.max_depth = max_depth;
        self.lock_inner()
            .supervision_handles
            .insert(run_id.to_owned(), (handle, requested_caps));
        Ok(child_depth)
    }

    /// Grants additional [`RunBudget`] to `run_id` and resumes if suspended with [`SuspendReason::BudgetExhausted`] (`L79.B.2`).
    #[must_use]
    pub fn grant_budget(&self, run_id: &str, additional: RunBudget) -> bool {
        let mut guard = self.lock_inner();
        if let Some((handle, _caps)) = guard.supervision_handles.get_mut(run_id) {
            handle.grant_budget(additional);
            true
        } else {
            false
        }
    }

    /// Suspends `run_id` with [`SuspendReason::BudgetExhausted`] (`L79.B.2`).
    #[must_use]
    pub fn exhaust_budget(&self, run_id: &str) -> bool {
        let mut guard = self.lock_inner();
        if let Some((handle, _caps)) = guard.supervision_handles.get_mut(run_id) {
            handle.exhaust_budget();
            true
        } else {
            false
        }
    }

    /// Completes `run_id` with a [`ResultContract`] (`L79.B.2`).
    #[must_use]
    pub fn complete_with_contract(&self, run_id: &str, contract: ResultContract) -> bool {
        let mut guard = self.lock_inner();
        if let Some((handle, _caps)) = guard.supervision_handles.get_mut(run_id) {
            handle.finish(contract);
            true
        } else {
            false
        }
    }

    /// Returns a [`RunView`] snapshot for `run_id` (`L79.B.2`).
    #[must_use]
    pub fn supervision_view(&self, run_id: &str, mode: AttachMode) -> Option<RunView> {
        self.lock_inner()
            .supervision_handles
            .get(run_id)
            .map(|(handle, _caps)| handle.attach(mode))
    }

    /// Returns the assigned [`RunBudget`] and [`crate::host_capabilities::CapabilitySet`] for `run_id` (`L79.B.2`).
    #[must_use]
    pub fn get_budget_and_caps(
        &self,
        run_id: &str,
    ) -> Option<(RunBudget, crate::host_capabilities::CapabilitySet)> {
        self.lock_inner()
            .runs
            .get(run_id)
            .map(|n| (n.budget, n.capability_set))
    }

    /// Returns the completed [`ResultContract`] for `run_id` if present (`L79.B.2`).
    #[must_use]
    pub fn get_result_contract(&self, run_id: &str) -> Option<ResultContract> {
        self.lock_inner()
            .runs
            .get(run_id)
            .and_then(|n| n.result_contract.clone())
    }

    /// Returns the [`SuspendReason`] for `run_id` if suspended (`L79.B.2`).
    #[must_use]
    pub fn get_suspend_reason(&self, run_id: &str) -> Option<SuspendReason> {
        self.lock_inner()
            .runs
            .get(run_id)
            .and_then(|n| n.suspend_reason.clone())
    }

    /// Links `subagent_id` to its parent background task (`L73.D.1`, `L73.D.2`).
    pub fn set_parent_task_id(
        &self,
        subagent_id: &str,
        parent_task_id: crate::durable::AsyncTaskId,
    ) {
        let mut guard = self.lock_inner();
        if let Some(node) = guard.runs.get_mut(subagent_id) {
            node.parent_task_id = Some(parent_task_id);
        }
    }

    /// Records newly generated token count for `subagent_id` (`L73.D.2`).
    pub fn record_tokens_generated(&self, subagent_id: &str, tokens: u64) {
        let mut guard = self.lock_inner();
        if let Some(node) = guard.runs.get_mut(subagent_id) {
            node.tokens_generated = node.tokens_generated.saturating_add(tokens);
        }
    }

    /// Records execution step progress and latest tool call for `subagent_id` (`L73.D.2`).
    pub fn record_step(&self, subagent_id: &str, step_index: u32, last_tool: Option<String>) {
        let mut guard = self.lock_inner();
        if let Some(node) = guard.runs.get_mut(subagent_id) {
            node.step_index = step_index;
            node.last_tool_call = last_tool;
        }
    }

    /// Updates the live delta preview string for `subagent_id` (`L73.D.2`).
    pub fn update_live_delta(&self, subagent_id: &str, preview: &str) {
        let mut guard = self.lock_inner();
        if let Some(node) = guard.runs.get_mut(subagent_id) {
            preview.clone_into(&mut node.live_delta_preview);
        }
    }

    /// Cooperatively pauses a running subagent (`SuspendReason::UserPaused`) and logs the action (`L79.B.2`).
    #[must_use]
    pub fn pause_run(&self, subagent_id: &str) -> bool {
        let Some(resolved) = self.resolve_subagent_key(subagent_id) else {
            return false;
        };
        {
            let mut guard = self.lock_inner();
            let Some(node) = guard.runs.get_mut(&resolved) else {
                return false;
            };
            if node.status.is_some() {
                return false;
            }
            node.suspend_reason = Some(SuspendReason::UserPaused);
            node.execution_control.pause();
            let _offset = node.log_ring.append("[supervisor] Paused by user\n");
            let budget = node.budget;
            let caps = node.capability_set;
            guard
                .supervision_handles
                .entry(resolved)
                .or_insert_with(|| (RunHandle::new(budget), caps))
                .0
                .pause();
        }
        true
    }

    /// Resumes a paused subagent (`SuspendReason`) and logs the action (`L79.B.2`).
    #[must_use]
    pub fn resume_run(&self, subagent_id: &str) -> bool {
        let Some(resolved) = self.resolve_subagent_key(subagent_id) else {
            return false;
        };
        {
            let mut guard = self.lock_inner();
            let Some(node) = guard.runs.get_mut(&resolved) else {
                return false;
            };
            if node.status.is_some() {
                return false;
            }
            node.suspend_reason = None;
            node.execution_control.resume();
            let _offset = node.log_ring.append("[supervisor] Resumed by user\n");
            if let Some((handle, _)) = guard.supervision_handles.get_mut(&resolved)
                && matches!(handle.state, RunState::Suspended(_))
            {
                handle.state = RunState::Running;
            }
        }
        true
    }

    /// Steers a subagent by queueing a [`UserNote`] directive, updating its live preview, and logging to its ring (`L79.B.2`).
    #[must_use]
    pub fn steer_run(&self, subagent_id: &str, directive: &str) -> bool {
        let Some(resolved) = self.resolve_subagent_key(subagent_id) else {
            return false;
        };
        {
            let mut guard = self.lock_inner();
            let Some(node) = guard.runs.get_mut(&resolved) else {
                return false;
            };
            node.live_delta_preview = format!("[steered] {directive}");
            let _offset = node.log_ring.append(&format!("[steer] {directive}\n"));
            let budget = node.budget;
            let caps = node.capability_set;
            guard
                .supervision_handles
                .entry(resolved)
                .or_insert_with(|| (RunHandle::new(budget), caps))
                .0
                .steer(directive.to_owned());
        }
        true
    }

    /// Returns all pending [`UserNote`] steering instructions queued for `subagent_id`.
    #[must_use]
    pub fn pending_notes(&self, subagent_id: &str) -> Vec<UserNote> {
        let Some(resolved) = self.resolve_subagent_key(subagent_id) else {
            return Vec::new();
        };
        self.lock_inner()
            .supervision_handles
            .get(&resolved)
            .map_or_else(Vec::new, |(handle, _)| handle.notes.clone())
    }

    /// Consumes and clears all pending [`UserNote`] steering instructions queued for `subagent_id`.
    #[must_use]
    pub fn take_pending_notes(&self, subagent_id: &str) -> Vec<UserNote> {
        let Some(resolved) = self.resolve_subagent_key(subagent_id) else {
            return Vec::new();
        };
        self.lock_inner()
            .supervision_handles
            .get_mut(&resolved)
            .map_or_else(Vec::new, |(handle, _)| handle.check_notes_and_isolation())
    }

    /// Returns the [`crate::execution_control::ExecutionControlHandle`] bound to `subagent_id`, if registered.
    #[must_use]
    pub fn execution_control_for_run(
        &self,
        subagent_id: &str,
    ) -> Option<crate::execution_control::ExecutionControlHandle> {
        let resolved = self.resolve_subagent_key(subagent_id)?;
        self.lock_inner()
            .runs
            .get(&resolved)
            .map(|n| n.execution_control.clone())
    }
}
