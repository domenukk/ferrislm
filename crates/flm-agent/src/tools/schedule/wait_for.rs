#![forbid(unsafe_code)]
//! Non-blocking `wait_for` resolution, settled/pending partitioning, and [`ParkedTurn`] state (`TODO L72.B.1`).

use serde::{Deserialize, Serialize};

use crate::{
    durable::{
        AsyncHandle, AsyncTaskId, DurableAsyncTaskRecord, DurableAsyncTaskState,
        DurableTimerRecord, DurableTimerState, TimerId,
    },
    inbox::{AsyncToolRuntime, IdleAwaitingInbox},
    tool::ToolError,
    tools::schedule::{
        manage::{MAX_UNSUPERVISED_PARK_MS, ParkTimeoutBudget, WakePolicy},
        summary::{NonEmptyVec, PaginationCursor, TaskSummary},
        wheel::TimerWheelService,
    },
    types::ToolName,
};

/// Strongly-typed response envelope returned by `ManageTasksTool::execute` (`L72.A.4`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ManageTasksResponse {
    /// Bounded task/subagent and timer summary list (`<= 384 B` per row).
    List {
        /// Summarized tasks and subagents.
        tasks: Vec<TaskSummary>,
        /// Active/disarmed timers.
        timers: Vec<DurableTimerRecord>,
        /// Optional pagination cursor.
        cursor: Option<PaginationCursor>,
    },
}

/// Result snapshot for a single handle that had already reached a terminal state when `wait_for` was invoked (`L72.B.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SettledHandleResult {
    /// Handle identifier (`task_*`, `sub_*`, `tmr_*`).
    pub handle: AsyncHandle,
    /// Terminal state label (`completed`, `cancelled`, `interrupted_by_restart`, `fired`, `disarmed`).
    pub terminal_state: String,
    /// Optional concise task summary projection (`<= 384 B`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task_summary: Option<TaskSummary>,
    /// Optional output or reason preview.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

impl SettledHandleResult {
    /// Builds a [`SettledHandleResult`] from a terminal [`DurableAsyncTaskRecord`].
    #[must_use]
    pub fn from_task_record(handle: AsyncHandle, rec: &DurableAsyncTaskRecord) -> Self {
        let (state_str, detail) = match &rec.state {
            DurableAsyncTaskState::Completed { output_text, .. } => {
                ("completed".to_owned(), Some(output_text.clone()))
            }
            DurableAsyncTaskState::Cancelled { cancelled_at_ms } => (
                "cancelled".to_owned(),
                Some(format!("cancelled at {cancelled_at_ms}")),
            ),
            DurableAsyncTaskState::InterruptedByRestart { interrupted_at_ms } => (
                "interrupted_by_restart".to_owned(),
                Some(format!("interrupted at {interrupted_at_ms}")),
            ),
            DurableAsyncTaskState::Running => ("running".to_owned(), None),
        };
        Self {
            handle,
            terminal_state: state_str,
            task_summary: Some(TaskSummary::from_record(rec)),
            detail,
        }
    }

    /// Builds a [`SettledHandleResult`] from a terminal [`DurableTimerRecord`].
    #[must_use]
    pub fn from_timer_record(handle: AsyncHandle, timer: &DurableTimerRecord) -> Self {
        let (state_str, detail) = match &timer.state {
            DurableTimerState::Fired { fired_at_ms } => {
                ("fired".to_owned(), Some(format!("fired at {fired_at_ms}")))
            }
            DurableTimerState::Disarmed { reason } => ("disarmed".to_owned(), Some(reason.clone())),
            DurableTimerState::Armed => ("armed".to_owned(), None),
        };
        Self {
            handle,
            terminal_state: state_str,
            task_summary: None,
            detail,
        }
    }
}

/// Non-blocking outcome of `ManageTasksRequest::WaitFor` (`L72.B.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum WaitForOutcome {
    /// Every requested handle (or at least one under `WakePolicy::Any`) is already in a terminal state;
    /// returns immediately without registering [`IdleAwaitingInbox`] or parking the turn.
    Settled {
        /// Terminal results for the settled handles.
        results: Vec<SettledHandleResult>,
    },
    /// At least one requested handle is still pending; [`IdleAwaitingInbox`] has been registered on
    /// the run's [`crate::inbox::AgentInbox`] so the loop stops after this tool batch with `StepControl::Park`.
    Parked {
        /// Non-empty list of handles still running/armed.
        pending: NonEmptyVec<AsyncHandle>,
        /// Subset of handles that were already terminal when `wait_for` was called.
        already_settled: Vec<SettledHandleResult>,
        /// Mandatory supervisor check-in deadline (unix ms, `<= 15 min`).
        next_check_in_at_ms: u64,
    },
}

/// Turn suspension descriptor carried by `StepControl::Park` and `FinishReason::Parked` (`L72.B.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParkedTurn {
    /// Suspended agent run identifier.
    pub run_id: String,
    /// Non-empty set of active handles the turn is parked on.
    pub pending_handles: NonEmptyVec<AsyncHandle>,
    /// Wakeup policy governing when the parked turn should resume (`L72.B.1`).
    pub wake_policy: WakePolicy,
    /// Optional `RadixKvCache` snapshot ID for `< 15 ms` hot resumption.
    pub radix_kv_snapshot_id: Option<String>,
    /// Mandatory supervisor check-in deadline (unix ms).
    pub next_check_in_at_ms: u64,
    /// Timestamp (ms) when the session yielded to `IdleAwaitingInbox`.
    pub entered_idle_at_ms: u64,
}

/// Stack-allocated wake-handle set bounded by [`crate::tools::schedule::manage::MAX_PARK_WAKE_HANDLES`] (`32`)
/// so checking wake conditions performs **0 heap allocations** (`L72.F.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StackWakeHandleSet {
    slots: [Option<AsyncHandle>; crate::tools::schedule::manage::MAX_PARK_WAKE_HANDLES],
    len: usize,
}

/// Error returned when [`StackWakeHandleSet::push`] exceeds [`crate::tools::schedule::manage::MAX_PARK_WAKE_HANDLES`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StackWakeSetOverflow;

impl StackWakeHandleSet {
    /// Creates an empty [`StackWakeHandleSet`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            slots: [None; crate::tools::schedule::manage::MAX_PARK_WAKE_HANDLES],
            len: 0,
        }
    }

    /// Inserts `handle` into the stack set if not already present and capacity (`32`) permits.
    ///
    /// # Errors
    /// Returns [`StackWakeSetOverflow`] if `len == MAX_PARK_WAKE_HANDLES`.
    pub fn push(&mut self, handle: AsyncHandle) -> Result<(), StackWakeSetOverflow> {
        if self.contains(handle) {
            return Ok(());
        }
        let Some(slot) = self.slots.get_mut(self.len) else {
            return Err(StackWakeSetOverflow);
        };
        *slot = Some(handle);
        self.len = self.len.saturating_add(1);
        Ok(())
    }

    /// Returns `true` if `handle` is in this stack wake set (`0` heap allocations).
    #[must_use]
    pub fn contains(&self, handle: AsyncHandle) -> bool {
        let mut i = 0;
        while i < self.len {
            if self.slots.get(i).copied().flatten() == Some(handle) {
                return true;
            }
            i = i.saturating_add(1);
        }
        false
    }

    /// Returns the number of handles in this wake set.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if no handles are present.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Default for StackWakeHandleSet {
    fn default() -> Self {
        Self::new()
    }
}

/// Borrowed parameters for [`execute_wait_for`] (`L72.B.1`).
#[derive(Debug, Clone, Copy)]
pub struct WaitForArgs<'a> {
    /// Owning run identifier (`run_*`).
    pub owner_run_id: &'a str,
    /// Tool name for error attribution (`manage_tasks`).
    pub tool_name: &'a ToolName,
    /// Non-empty set of handles to resolve or park on.
    pub handles: &'a NonEmptyVec<AsyncHandle>,
    /// Wake policy (`Any` vs. `All`).
    pub wake: WakePolicy,
    /// Requested park timeout budget.
    pub timeout: ParkTimeoutBudget,
    /// Current monotonic/wall-clock timestamp in milliseconds.
    pub now_ms: u64,
}

/// Synchronously resolves every handle in `handles` and partitions into `already_settled` vs. `pending` (`L72.B.1`).
///
/// Either returns [`WaitForOutcome::Settled`] (registering **no** idle state) or registers
/// [`IdleAwaitingInbox`] on `runtime.inbox` and returns [`WaitForOutcome::Parked`].
/// Never `.await`s and **never** calls `inbox.drain_messages(...)`.
///
/// # Errors
/// Returns [`ToolError::NotFound`] if any handle in `handles` is unknown or [`ToolError::InvalidArgs`]
/// if `handles.len > MAX_PARK_WAKE_HANDLES`.
pub fn execute_wait_for(
    runtime: &AsyncToolRuntime,
    timer_wheel: &TimerWheelService,
    args: &WaitForArgs<'_>,
) -> Result<WaitForOutcome, ToolError> {
    let owner_run_id = args.owner_run_id;
    let tool_name = args.tool_name;
    let handles = args.handles;
    let wake = args.wake;
    let timeout = args.timeout;
    let now_ms = args.now_ms;
    if handles.as_slice().len() > crate::tools::schedule::manage::MAX_PARK_WAKE_HANDLES {
        return Err(ToolError::InvalidArgs {
            name: tool_name.clone(),
            reason: format!(
                "wait_for handles count ({}) exceeds MAX_PARK_WAKE_HANDLES ({})",
                handles.as_slice().len(),
                crate::tools::schedule::manage::MAX_PARK_WAKE_HANDLES
            ),
        });
    }
    let mut stack_set = StackWakeHandleSet::new();
    let mut pending_vec: Vec<AsyncHandle> = Vec::new();
    let mut pending_task_ids: Vec<AsyncTaskId> = Vec::new();
    let mut armed_timer_ids: Vec<TimerId> = Vec::new();
    let mut already_settled: Vec<SettledHandleResult> = Vec::new();

    for h in handles.as_slice() {
        if stack_set.push(*h).is_err() {
            return Err(ToolError::InvalidArgs {
                name: tool_name.clone(),
                reason: format!(
                    "wait_for handles exceed MAX_PARK_WAKE_HANDLES ({})",
                    crate::tools::schedule::manage::MAX_PARK_WAKE_HANDLES
                ),
            });
        }
        match *h {
            AsyncHandle::Task(_) | AsyncHandle::Subagent(_) => {
                let rec = runtime
                    .task_status(h.as_str())
                    .ok_or_else(|| ToolError::NotFound {
                        name: tool_name.clone(),
                        detail: format!("unknown handle '{h}' in wait_for"),
                    })?;
                if matches!(rec.state, DurableAsyncTaskState::Running) {
                    pending_vec.push(*h);
                    pending_task_ids.push(rec.task_id);
                } else {
                    already_settled.push(SettledHandleResult::from_task_record(*h, &rec));
                }
            }
            AsyncHandle::Timer(tmr) => {
                let timer = timer_wheel
                    .timer_status(tmr)
                    .ok_or_else(|| ToolError::NotFound {
                        name: tool_name.clone(),
                        detail: format!("unknown handle '{h}' in wait_for"),
                    })?;
                if matches!(timer.state, DurableTimerState::Armed) {
                    pending_vec.push(*h);
                    armed_timer_ids.push(tmr);
                } else {
                    already_settled.push(SettledHandleResult::from_timer_record(*h, &timer));
                }
            }
            AsyncHandle::Question(_) | AsyncHandle::Intent(_) | AsyncHandle::Subscription(_) => {
                return Err(ToolError::NotFound {
                    name: tool_name.clone(),
                    detail: format!("unknown handle '{h}' in wait_for"),
                });
            }
        }
    }

    // If nothing is pending (or WakePolicy::Any and at least one handle is already settled),
    // clear any prior IdleAwaitingInbox and return Settled immediately!
    if pending_vec.is_empty() || (wake == WakePolicy::Any && !already_settled.is_empty()) {
        let cleared = runtime.inbox().clear_idle_awaiting(owner_run_id);
        tracing::trace!(owner_run_id = %owner_run_id, cleared, "cleared idle awaiting state on immediate wait_for settle");
        return Ok(WaitForOutcome::Settled {
            results: already_settled,
        });
    }

    let pending = NonEmptyVec::new(pending_vec).map_err(|reason| ToolError::ExecutionFailed {
        name: tool_name.clone(),
        message: reason.to_owned(),
    })?;
    let earliest_timer_ms = timer_wheel.earliest_armed_fire_at_ms();
    let (_clamped_timeout_ms, next_check_in_at_ms) = crate::task_lease::clamp_park_timeout_budget(
        timeout.0.min(MAX_UNSUPERVISED_PARK_MS),
        earliest_timer_ms,
        now_ms,
    );

    runtime.inbox().set_idle_awaiting(IdleAwaitingInbox {
        run_id: owner_run_id.to_owned(),
        pending_handles: pending.clone(),
        pending_task_ids,
        armed_timer_ids,
        wake_policy: wake,
        next_check_in_at_ms,
        radix_kv_snapshot_id: None,
        entered_idle_at_ms: now_ms,
    });
    timer_wheel.wakeup_notify().notify_one();
    timer_wheel.wakeup_notify().notify_waiters();

    Ok(WaitForOutcome::Parked {
        pending,
        already_settled,
        next_check_in_at_ms,
    })
}
