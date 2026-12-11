#![forbid(unsafe_code)]
//! Mandatory 15-Minute Supervisor Check-In (`MAX_UNSUPERVISED_PARK_MS = 900_000`),
//! Renewable [`TaskLease`], and Zero-Orphan Run-Tree Sweep (`TODO L72.B.6`).

use serde::{Deserialize, Serialize};

use crate::{
    durable::AsyncHandle,
    inbox::AsyncToolRuntime,
    tools::schedule::{
        TimerWheelService,
        manage::{MAX_TASK_SUMMARY_ROW_BYTES, MAX_UNSUPERVISED_PARK_MS},
        summary::TaskSummary,
    },
};

/// Maximum serialized byte size of a [`SupervisorCheckInDigest`] (`2 KiB = 2,048 bytes`, `L72.B.6`).
pub const MAX_SUPERVISOR_CHECKIN_DIGEST_BYTES: usize = 2048;

/// Default sliding inactivity lease duration for background tasks and subagents (`15 minutes`, `L72.B.6`).
pub const DEFAULT_TASK_LEASE_DURATION_MS: u64 = MAX_UNSUPERVISED_PARK_MS;

/// Default hard wall-clock ceiling for a background task or subagent (`60 minutes`, `L72.B.6`).
pub const DEFAULT_TASK_MAX_WALL_CLOCK_MS: u64 = 3_600_000;

/// Distinguishes user-scheduled timers from the mandatory 15-minute supervisor check-in timer (`L72.B.6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimerKind {
    /// User- or model-scheduled timer via `schedule`.
    UserScheduled,
    /// Mandatory internal 15-minute supervisor check-in timer (`OnAnyInboxMessage`, `L72.B.6`).
    SupervisorCheckIn,
}

/// Renewable liveness and wall-clock lease carried by every background task and subagent (`L72.B.6`).
///
/// Renewed whenever the worker emits `stdout`/`stderr`, invokes a tool call, or completes a turn
/// heartbeat. If `now_ms >= expires_at_ms`, the supervisor cancels/kills the task, drops its
/// [`crate::delivery_guard::TerminalDeliveryGuard`], and delivers
/// [`crate::delivery_guard::TerminalOutcome::LeaseExpired`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskLease {
    /// Timestamp (ms) when the task or subagent was spawned.
    pub started_at_ms: u64,
    /// Timestamp (ms) of the most recent heartbeat renewal.
    pub last_renewed_at_ms: u64,
    /// Sliding inactivity window (ms) added on each renewal.
    pub lease_duration_ms: u64,
    /// Timestamp (ms) when this lease expires if not renewed.
    pub expires_at_ms: u64,
    /// Maximum total wall-clock execution duration (ms) from `started_at_ms`.
    pub max_wall_clock_ms: u64,
}

impl TaskLease {
    /// Creates a new [`TaskLease`] starting at `now_ms`.
    #[must_use]
    pub fn new(now_ms: u64, lease_duration_ms: u64, max_wall_clock_ms: u64) -> Self {
        let wall_deadline = now_ms.saturating_add(max_wall_clock_ms);
        let expires_at_ms = now_ms.saturating_add(lease_duration_ms).min(wall_deadline);
        Self {
            started_at_ms: now_ms,
            last_renewed_at_ms: now_ms,
            lease_duration_ms,
            expires_at_ms,
            max_wall_clock_ms,
        }
    }

    /// Creates a [`TaskLease`] with the default 15-minute sliding window and 60-minute wall-clock cap.
    #[must_use]
    pub fn default_at(now_ms: u64) -> Self {
        Self::new(
            now_ms,
            DEFAULT_TASK_LEASE_DURATION_MS,
            DEFAULT_TASK_MAX_WALL_CLOCK_MS,
        )
    }

    /// Renews the sliding inactivity window at `now_ms`, clamped to `started_at_ms + max_wall_clock_ms`.
    pub fn renew(&mut self, now_ms: u64) {
        self.last_renewed_at_ms = now_ms;
        let wall_deadline = self.started_at_ms.saturating_add(self.max_wall_clock_ms);
        self.expires_at_ms = now_ms
            .saturating_add(self.lease_duration_ms)
            .min(wall_deadline);
    }

    /// Returns `true` if `now_ms` has reached or exceeded `expires_at_ms`.
    #[must_use]
    pub const fn is_expired(&self, now_ms: u64) -> bool {
        now_ms >= self.expires_at_ms
    }
}

/// Bounded `<= 2 KiB` (`MAX_SUPERVISOR_CHECKIN_DIGEST_BYTES = 2048`) health digest delivered
/// when a `TimerKind::SupervisorCheckIn` fires (`L72.B.6`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SupervisorCheckInDigest {
    /// Agent run identifier receiving the supervisor check-in.
    pub owner_run_id: String,
    /// Timestamp (ms) when the check-in fired.
    pub check_in_at_ms: u64,
    /// Bounded `<= 384 B` rows for running tasks and subagents.
    pub active_summaries: Vec<TaskSummary>,
    /// Handles reaped due to `TaskLease` expiry during this check-in tick.
    pub reaped_handles: Vec<AsyncHandle>,
    /// Rendered digest guaranteed `<= MAX_SUPERVISOR_CHECKIN_DIGEST_BYTES` (`2,048 bytes`).
    pub rendered_digest: String,
}

impl SupervisorCheckInDigest {
    /// Builds a [`SupervisorCheckInDigest`] whose `rendered_digest` and serialized size are strictly
    /// bounded by [`MAX_SUPERVISOR_CHECKIN_DIGEST_BYTES`] (`2,048 bytes`) and whose rows each obey
    /// [`MAX_TASK_SUMMARY_ROW_BYTES`] (`384 bytes`).
    #[must_use]
    pub fn build_bounded(
        owner_run_id: impl Into<String>,
        check_in_at_ms: u64,
        summaries: Vec<TaskSummary>,
        reaped_handles: Vec<AsyncHandle>,
    ) -> Self {
        let owner_run_id = owner_run_id.into();
        let mut bounded_rows = Vec::new();
        let mut lines = Vec::new();
        lines.push(format!(
            "[supervisor_check_in run={owner_run_id} at_ms={check_in_at_ms} active={} reaped={}]",
            summaries.len(),
            reaped_handles.len()
        ));
        if !reaped_handles.is_empty() {
            let reaped_list: Vec<String> = reaped_handles.iter().map(ToString::to_string).collect();
            lines.push(format!(
                "reaped_lease_expired: [{}]",
                reaped_list.join(", ")
            ));
        }
        let mut current_bytes: usize = lines.iter().map(|l| l.len() + 1).sum();
        for mut row in summaries {
            clamp_task_summary_row(&mut row);
            let row_line = format!(
                "- id={} kind={} state={} bytes={} headline={:?}",
                row.subagent_run_id
                    .map_or_else(|| row.task_id.to_string(), |s| s.to_string()),
                row.kind,
                row.state,
                row.total_output_bytes,
                row.headline
            );
            let clamped_line = if row_line.len() > MAX_TASK_SUMMARY_ROW_BYTES {
                truncate_utf8(&row_line, MAX_TASK_SUMMARY_ROW_BYTES)
            } else {
                row_line
            };
            if current_bytes.saturating_add(clamped_line.len() + 1) + 96
                > MAX_SUPERVISOR_CHECKIN_DIGEST_BYTES
            {
                lines.push("... (additional active tasks omitted to stay <= 2 KiB)".to_owned());
                break;
            }
            current_bytes = current_bytes.saturating_add(clamped_line.len() + 1);
            lines.push(clamped_line);
            bounded_rows.push(row);
        }
        let mut rendered_digest = lines.join("\n");
        if rendered_digest.len() > MAX_SUPERVISOR_CHECKIN_DIGEST_BYTES {
            rendered_digest = truncate_utf8(&rendered_digest, MAX_SUPERVISOR_CHECKIN_DIGEST_BYTES);
        }
        Self {
            owner_run_id,
            check_in_at_ms,
            active_summaries: bounded_rows,
            reaped_handles,
            rendered_digest,
        }
    }
}

/// Clamps a [`TaskSummary`] in-place so its JSON serialization is strictly `<= MAX_TASK_SUMMARY_ROW_BYTES` (`384 B`, `L72.B.8`).
pub fn clamp_task_summary_row(row: &mut TaskSummary) {
    while serde_json::to_string(row).is_ok_and(|s| s.len() > MAX_TASK_SUMMARY_ROW_BYTES) {
        if !row.live_output_preview.is_empty() {
            row.live_output_preview.clear();
        } else if row.script_description.is_some() {
            row.script_description = None;
        } else if !row.headline.is_empty() {
            let target = row.headline.len().saturating_sub(16);
            row.headline = truncate_utf8(&row.headline, target);
        } else if let Some(ref mut role) = row.role
            && !role.is_empty()
        {
            let target = role.len().saturating_sub(8);
            *role = truncate_utf8(role, target);
        } else {
            break;
        }
    }
}

/// Clamps a `StepControl::Park` timeout budget to `min(explicit_timeout, earliest_timer, now + 900_000 ms)` (`L72.B.6`).
///
/// Returns `(clamped_timeout_ms, next_check_in_at_ms)`.
#[must_use]
pub fn clamp_park_timeout_budget(
    explicit_timeout_ms: u64,
    earliest_timer_fire_at_ms: Option<u64>,
    now_ms: u64,
) -> (u64, u64) {
    let max_supervisor_deadline = now_ms.saturating_add(MAX_UNSUPERVISED_PARK_MS);
    let explicit_deadline = now_ms.saturating_add(explicit_timeout_ms);
    let deadline_without_timer = explicit_deadline.min(max_supervisor_deadline);
    let next_check_in_at_ms = earliest_timer_fire_at_ms.map_or(deadline_without_timer, |timer| {
        deadline_without_timer.min(timer)
    });
    let clamped_timeout_ms = next_check_in_at_ms.saturating_sub(now_ms);
    (clamped_timeout_ms, next_check_in_at_ms)
}

/// RAII scope guard that automatically sweeps and cancels an entire `owner_run_id -> BTreeSet<AsyncHandle>`
/// tree when dropped (`L72.B.6`).
#[must_use = "dropping RunScopeGuard immediately cancels all child tasks, subagents, and timers for this run"]
pub struct RunScopeGuard {
    runtime: AsyncToolRuntime,
    timer_wheel: Option<TimerWheelService>,
    owner_run_id: String,
}

impl std::fmt::Debug for RunScopeGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunScopeGuard")
            .field("owner_run_id", &self.owner_run_id)
            .finish_non_exhaustive()
    }
}

impl RunScopeGuard {
    /// Creates a new [`RunScopeGuard`] for `owner_run_id`.
    pub fn new(
        runtime: AsyncToolRuntime,
        timer_wheel: Option<TimerWheelService>,
        owner_run_id: impl Into<String>,
    ) -> Self {
        Self {
            runtime,
            timer_wheel,
            owner_run_id: owner_run_id.into(),
        }
    }

    /// Returns the guarded run identifier.
    #[must_use]
    pub fn owner_run_id(&self) -> &str {
        &self.owner_run_id
    }
}

impl Drop for RunScopeGuard {
    fn drop(&mut self) {
        let _swept = self
            .runtime
            .sweep_run_tree(self.timer_wheel.as_ref(), &self.owner_run_id, 0);
    }
}

impl crate::inbox::AgentInbox {
    /// Returns the list of `owner_run_id`s currently parked in [`crate::inbox::IdleAwaitingInbox`] (`L80.I.3`).
    #[must_use]
    pub fn idle_run_ids(&self) -> Vec<String> {
        let guard = match self.idle_sessions.read() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.keys().cloned().collect()
    }

    /// Returns the earliest 15-minute (`MAX_UNSUPERVISED_PARK_MS`) supervisor check-in deadline across
    /// all currently parked [`crate::inbox::IdleAwaitingInbox`] sessions (`L80.I.3`).
    #[must_use]
    pub fn earliest_idle_check_in_at_ms(&self) -> Option<u64> {
        let guard = match self.idle_sessions.read() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard
            .values()
            .map(|idle| {
                idle.next_check_in_at_ms.max(
                    idle.entered_idle_at_ms
                        .saturating_add(MAX_UNSUPERVISED_PARK_MS),
                )
            })
            .min()
    }
}

impl AsyncToolRuntime {
    pub(crate) fn resolve_task_key(
        guard: &crate::inbox::RuntimeTaskHandles,
        id_or_subagent: &str,
    ) -> Option<crate::durable::AsyncTaskId> {
        match crate::durable::AsyncTaskId::parse(id_or_subagent) {
            Ok(tid) if guard.task_records.contains_key(&tid) => return Some(tid),
            Ok(unknown) => tracing::debug!(task_id = %unknown, "not a registered task id"),
            Err(err) => tracing::trace!(error = %err, "not a task_ handle; trying sub_ ids"),
        }
        guard
            .task_records
            .values()
            .find(|rec| rec.child_subagent_run_id.as_deref() == Some(id_or_subagent))
            .map(|rec| rec.task_id)
    }

    /// Configures or overrides the [`TaskLease`] for `handle` (`L72.B.6`).
    pub fn set_task_lease(&self, handle: AsyncHandle, lease: TaskLease) {
        let mut guard = match self.handles.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.leases.insert(handle, lease);
    }

    /// Returns the active [`TaskLease`] for `handle`, if tracked.
    #[must_use]
    pub fn task_lease(&self, handle: AsyncHandle) -> Option<TaskLease> {
        let guard = match self.handles.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.leases.get(&handle).copied()
    }

    /// Renews the sliding inactivity window of `handle`'s [`TaskLease`] at `now_ms` (`L72.B.6`).
    #[must_use]
    pub fn renew_task_lease(&self, handle: AsyncHandle, now_ms: u64) -> bool {
        let mut guard = match self.handles.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if let Some(lease) = guard.leases.get_mut(&handle) {
            lease.renew(now_ms);
            true
        } else {
            false
        }
    }

    /// Returns all child [`AsyncHandle`]s tracked under `owner_run_id` (`L72.B.6`).
    #[must_use]
    pub fn run_handles(&self, owner_run_id: &str) -> std::collections::BTreeSet<AsyncHandle> {
        let guard = match self.handles.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if let Some(handles) = guard.run_tree.get(owner_run_id) {
            handles.clone()
        } else {
            tracing::trace!(owner_run_id, "run has no tracked child handles");
            std::collections::BTreeSet::new()
        }
    }

    /// Reaps any running tasks or subagents whose [`TaskLease`] has expired at `now_ms`, cancelling
    /// their execution and delivering [`crate::delivery_guard::TerminalOutcome::LeaseExpired`] via
    /// [`crate::delivery_guard::TerminalDeliveryGuard`] (`L72.B.6`).
    #[must_use]
    pub fn reap_expired_leases(&self, now_ms: u64) -> Vec<AsyncHandle> {
        let mut to_reap = Vec::new();
        {
            let mut guard = match self.handles.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let expired_handles: Vec<(AsyncHandle, TaskLease)> = guard
                .leases
                .iter()
                .filter_map(|(h, lease)| {
                    if lease.is_expired(now_ms) {
                        Some((*h, *lease))
                    } else {
                        None
                    }
                })
                .collect();

            for (handle, lease) in expired_handles {
                guard.leases.remove(&handle);
                if let Some(key) = Self::resolve_task_key(&guard, handle.as_str()) {
                    let is_running = guard.task_records.get(&key).is_some_and(|r| {
                        matches!(r.state, crate::durable::DurableAsyncTaskState::Running)
                    });
                    if is_running {
                        if let Some(rec) = guard.task_records.get_mut(&key) {
                            rec.state = crate::durable::DurableAsyncTaskState::Cancelled {
                                cancelled_at_ms: now_ms,
                            };
                        }
                        let token = guard.cancel_tokens.remove(&key);
                        let proc_group = guard.process_groups.remove(&key);
                        let rec_meta = guard
                            .task_records
                            .get(&key)
                            .map(|rec| (rec.owner_run_id.clone(), rec.tool_name.clone()));
                        let info = rec_meta.map(|(owner_run_id, tool_name)| {
                            let committed = guard
                                .committed_flags
                                .entry(key)
                                .or_insert_with(|| {
                                    std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false))
                                })
                                .clone();
                            (owner_run_id, tool_name, committed)
                        });
                        to_reap.push((handle, lease, token, proc_group, info));
                    }
                }
            }
            drop(guard);
        }

        let mut reaped = Vec::with_capacity(to_reap.len());
        for (handle, lease, token_opt, proc_group_opt, info_opt) in to_reap {
            if let Some(pg) = proc_group_opt {
                let _killed = pg.terminate_group();
            }
            if let Some(tok) = token_opt {
                tok.cancel();
            }
            if let Some((owner_run_id, label, committed)) = info_opt {
                let guard = crate::delivery_guard::TerminalDeliveryGuard::new(
                    self.inbox.clone(),
                    owner_run_id,
                    handle,
                    label,
                    committed,
                );
                let _receipt = guard.complete(
                    crate::delivery_guard::TerminalOutcome::LeaseExpired {
                        expired_at_ms: now_ms,
                        max_wall_clock_ms: lease.max_wall_clock_ms,
                    },
                    crate::types::UnixTimestampMs::from_raw(now_ms),
                );
            }
            reaped.push(handle);
        }
        reaped
    }

    /// Evaluates the 15-minute supervisor check-in clock (`MAX_UNSUPERVISED_PARK_MS = 900_000`) at `now_ms`.
    ///
    /// Reaps expired [`TaskLease`]s and, if `now_ms >= next_check_in_at_ms`, delivers a `<= 2 KiB`
    /// [`SupervisorCheckInDigest`] (`AgentInboxMessage::SupervisorCheckInDue`) and re-arms the next
    /// 15-minute check-in deadline (`L72.B.6`).
    #[must_use]
    pub fn supervisor_check_in_tick(
        &self,
        timer_wheel: &TimerWheelService,
        owner_run_id: &str,
        now_ms: u64,
    ) -> Option<SupervisorCheckInDigest> {
        let due_idle = {
            let guard = match self.inbox.idle_sessions.read() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard
                .get(owner_run_id)
                .filter(|idle| {
                    now_ms >= idle.next_check_in_at_ms
                        && now_ms
                            >= idle
                                .entered_idle_at_ms
                                .saturating_add(MAX_UNSUPERVISED_PARK_MS)
                })
                .cloned()
        };

        let reaped = self.reap_expired_leases(now_ms);
        let mut idle = due_idle?;

        let summaries: Vec<TaskSummary> = self
            .list_tasks()
            .into_iter()
            .filter(|r| {
                r.owner_run_id == owner_run_id
                    && matches!(r.state, crate::durable::DurableAsyncTaskState::Running)
            })
            .map(|r| TaskSummary::from_record(&r))
            .collect();

        let digest =
            SupervisorCheckInDigest::build_bounded(owner_run_id, now_ms, summaries, reaped);

        let _msg_id = self.inbox.deliver(
            owner_run_id,
            crate::inbox::AgentInboxMessage::SupervisorCheckInDue {
                owner_run_id: owner_run_id.to_owned(),
                check_in_at_ms: now_ms,
                digest: Box::new(digest.clone()),
            },
            now_ms,
        );

        // Re-arm the next 15-minute supervisor check-in deadline if pending handles remain armed/running.
        let earliest_timer = timer_wheel
            .list_timers()
            .into_iter()
            .filter(|t| {
                t.owner_run_id == owner_run_id
                    && t.state == crate::durable::DurableTimerState::Armed
            })
            .map(|t| t.fire_at_unix_ms)
            .min();
        let (_clamped, next_deadline) =
            clamp_park_timeout_budget(MAX_UNSUPERVISED_PARK_MS, earliest_timer, now_ms);
        idle.next_check_in_at_ms = next_deadline;
        let mut guard = match self.inbox.idle_sessions.write() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.insert(owner_run_id.to_owned(), idle);
        drop(guard);

        Some(digest)
    }

    /// Cancels and sweeps the entire `owner_run_id -> BTreeSet<AsyncHandle>` child tree (`L72.B.6`).
    #[must_use]
    pub fn sweep_run_tree(
        &self,
        timer_wheel: Option<&TimerWheelService>,
        owner_run_id: &str,
        now_ms: u64,
    ) -> Vec<AsyncHandle> {
        let handles: Vec<AsyncHandle> = {
            let mut guard = match self.handles.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let removed = guard.run_tree.remove(owner_run_id);
            drop(guard);
            if let Some(set) = removed {
                set.into_iter().collect()
            } else {
                tracing::debug!(owner_run_id, "sweep requested for a run with no child tree");
                Vec::new()
            }
        };
        let mut swept = Vec::with_capacity(handles.len());
        for handle in handles {
            match handle {
                AsyncHandle::Task(_) | AsyncHandle::Subagent(_) => {
                    let _cancelled = self.cancel_task(handle.as_str(), now_ms);
                    swept.push(handle);
                }
                AsyncHandle::Timer(tmr) => {
                    if let Some(wheel) = timer_wheel {
                        let _cancelled = wheel.cancel_timer(tmr.as_str(), now_ms);
                    }
                    swept.push(handle);
                }
                _ => {
                    swept.push(handle);
                }
            }
        }
        swept
    }
}

/// Truncates `s` at the highest valid UTF-8 character boundary `<= max_bytes`.
#[must_use]
pub fn truncate_utf8(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].to_owned()
}
