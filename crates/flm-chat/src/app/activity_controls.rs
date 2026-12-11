#![forbid(unsafe_code)]
//! Instant User Cancel, Stop, Pause, & Unregister Controls on [`crate::ChatApp`] (`L73.D.3`).
//!
//! Provides immediate, cascading user control over every active background entity:
//! 1. **Stop / Cancel Running Tool or Python Script** ([`ChatApp::cancel_task`], [`ChatApp::cancel_all_tasks`]):
//!    aborts the running tool or `monty` Python VM, terminates any spawned OS process group
//!    (`killpg(pgid, SIGKILL)`), and cascades cancellation to all child subagents (`parent_task_id == Some(task_id)`).
//! 2. **Stop / Cancel Subagent** ([`ChatApp::cancel_subagent`], [`ChatApp::cancel_all_subagents`]):
//!    cancels the target subagent in [`flm_agent::SubagentSupervisor`] and [`flm_agent::AsyncToolRuntime`],
//!    transitioning its status to `CancelledByUser` (`SubagentCancelledByUser`).
//! 3. **Unregister / Pause / Resume Scheduled Task** ([`ChatApp::unregister_scheduled_task`],
//!    [`ChatApp::set_scheduled_task_enabled`], [`ChatApp::unregister_all_scheduled_tasks`]):
//!    disarms/toggles the timer in [`flm_agent::TimerWheelService`] and persists the change to
//!    [`crate::ledger_store::RedbDurableLedgerStore`] (`TABLE_SCHEDULED_TIMERS`).

use flm_agent::{AsyncTaskId, DurableAsyncTaskState, DurableTimerState, SubagentRunId, TimerId};

use crate::{
    ChatApp, ChatError,
    ledger_store::RedbDurableLedgerStore,
    scripts::{ScheduledTaskState, now_unix_ms},
};

const PAUSED_BY_USER_REASON: &str = "Paused by user";
const STATE_RUNNING: &str = "running";
const STATE_PAUSED: &str = "paused";

fn matches_timer_key(raw_key: &str, target: TimerId, idx: usize) -> bool {
    if raw_key == target.as_str() {
        return true;
    }
    match TimerId::parse(raw_key) {
        Ok(parsed) => return parsed == target,
        Err(err) => {
            tracing::trace!(error = %err, raw_key, "raw timer key is not canonical TimerId; falling back to FNV-1a hash");
        }
    }
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in raw_key.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    let candidate = if hash == 0 {
        TimerId::from_seq((idx as u64).saturating_add(100))
    } else {
        TimerId::from_seq(hash)
    };
    candidate == target
}

impl ChatApp {
    fn cancel_task_without_refresh(&self, task_id: AsyncTaskId, now_ms: u64) -> bool {
        let tools_reg = self.tools();
        let ctx = tools_reg.execution_context();

        // 1. Cancel the parent task first so it cannot spawn new child subagents while we cascade.
        let task_cancelled = ctx.runtime.cancel_task(task_id.as_str(), now_ms);
        let orch_cancelled = {
            let mut orch = self
                .inner
                .runtime_persistence
                .durable_orchestrator
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            orch.cancel_task_or_timer(task_id.as_str(), now_ms)
        };

        // 2. Cascade cancellation to all child subagents whose `parent_task_id == Some(task_id)`.
        let child_subagents: Vec<SubagentRunId> = ctx
            .subagent_supervisor
            .list_summaries(now_ms)
            .into_iter()
            .filter(|sub| sub.parent_task_id == Some(task_id))
            .map(|sub| sub.run_id)
            .collect();

        let mut any_child_cancelled = false;
        for child_id in child_subagents {
            let sub_cancelled = ctx.subagent_supervisor.cancel(child_id.as_str());
            let rt_cancelled = ctx.runtime.cancel_task(child_id.as_str(), now_ms);
            any_child_cancelled = any_child_cancelled || sub_cancelled || rt_cancelled;
        }

        task_cancelled || orch_cancelled || any_child_cancelled
    }

    fn cancel_subagent_without_refresh(&self, run_id: SubagentRunId, now_ms: u64) -> bool {
        let tools_reg = self.tools();
        let ctx = tools_reg.execution_context();

        let sup_cancelled = ctx.subagent_supervisor.cancel(run_id.as_str());
        let rt_cancelled = ctx.runtime.cancel_task(run_id.as_str(), now_ms);
        sup_cancelled || rt_cancelled
    }

    fn unregister_scheduled_task_without_refresh(
        &self,
        timer_id: TimerId,
        now_ms: u64,
    ) -> Result<bool, ChatError> {
        let tools_reg = self.tools();
        let ctx = tools_reg.execution_context();

        let mut wheel_removed = ctx
            .timer_wheel
            .unregister_scheduled_task(timer_id.as_str(), now_ms);
        let orch_removed = {
            let mut orch = self
                .inner
                .runtime_persistence
                .durable_orchestrator
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let cancelled = orch.cancel_task_or_timer(timer_id.as_str(), now_ms);
            cancelled | orch.remove_timer(timer_id.as_str())
        };

        let mut redb_removed = false;
        match RedbDurableLedgerStore::open_in_dir(self.store_dir()) {
            Ok(ledger) => {
                let mut records = ledger.load_scheduled_scripts()?;
                let keys_to_remove: Vec<String> = records
                    .keys()
                    .enumerate()
                    .filter_map(|(idx, k)| matches_timer_key(k, timer_id, idx).then_some(k.clone()))
                    .collect();
                for key in keys_to_remove {
                    if records.remove(&key).is_some() {
                        wheel_removed |= ctx.timer_wheel.unregister_scheduled_task(&key, now_ms);
                        redb_removed = true;
                    }
                }
                if redb_removed {
                    ledger.save_scheduled_scripts(&records)?;
                }
            }
            Err(err) => {
                tracing::warn!(error = %err, "durable ledger store unavailable during unregister_scheduled_task");
            }
        }

        Ok(wheel_removed || orch_removed || redb_removed)
    }

    /// Immediately stops a running background tool or Python script (`task_id`), kills any
    /// associated OS process group (`killpg`), and cascades cancellation to all child subagents
    /// spawned by `task_id` (`parent_task_id == Some(task_id)`) (`L73.D.3`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if state persistence fails.
    pub fn cancel_task(&self, task_id: AsyncTaskId) -> Result<bool, ChatError> {
        let now_ms = now_unix_ms();
        let cancelled = self.cancel_task_without_refresh(task_id, now_ms);
        let snapshot = self.refresh_activity_snapshot_at(now_ms);
        tracing::trace!(
            sequence = snapshot.sequence,
            %task_id,
            cancelled,
            "refreshed activity snapshot after cancel_task"
        );
        Ok(cancelled)
    }

    /// Cancels all currently running background tasks and their child subagents (`L73.D.3`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if cancelling any task fails.
    pub fn cancel_all_tasks(&self) -> Result<usize, ChatError> {
        let now_ms = now_unix_ms();
        let tools_reg = self.tools();
        let running_ids: Vec<AsyncTaskId> = tools_reg
            .execution_context()
            .runtime
            .list_tasks()
            .into_iter()
            .filter(|rec| matches!(rec.state, DurableAsyncTaskState::Running))
            .map(|rec| rec.task_id)
            .collect();

        let mut cancelled_count = 0usize;
        for task_id in running_ids {
            if self.cancel_task_without_refresh(task_id, now_ms) {
                cancelled_count = cancelled_count.saturating_add(1);
            }
        }
        let snapshot = self.refresh_activity_snapshot_at(now_ms);
        tracing::trace!(
            sequence = snapshot.sequence,
            cancelled_count,
            "refreshed activity snapshot after cancel_all_tasks"
        );
        Ok(cancelled_count)
    }

    /// Immediately cancels a running child subagent (`run_id`), setting its status to
    /// `CancelledByUser` (`SubagentCancelledByUser`) and delivering a terminal cancellation notice
    /// to its parent (`L73.D.3`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if state persistence fails.
    pub fn cancel_subagent(&self, run_id: SubagentRunId) -> Result<bool, ChatError> {
        let now_ms = now_unix_ms();
        let cancelled = self.cancel_subagent_without_refresh(run_id, now_ms);
        let snapshot = self.refresh_activity_snapshot_at(now_ms);
        tracing::trace!(
            sequence = snapshot.sequence,
            %run_id,
            cancelled,
            "refreshed activity snapshot after cancel_subagent"
        );
        Ok(cancelled)
    }

    /// Cancels all currently running or paused child subagents (`L73.D.3`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if cancelling any subagent fails.
    pub fn cancel_all_subagents(&self) -> Result<usize, ChatError> {
        let now_ms = now_unix_ms();
        let tools_reg = self.tools();
        let active_subagents: Vec<SubagentRunId> = tools_reg
            .execution_context()
            .subagent_supervisor
            .list_summaries(now_ms)
            .into_iter()
            .filter(|sub| sub.state == STATE_RUNNING || sub.state == STATE_PAUSED)
            .map(|sub| sub.run_id)
            .collect();

        let mut cancelled_count = 0usize;
        for run_id in active_subagents {
            if self.cancel_subagent_without_refresh(run_id, now_ms) {
                cancelled_count = cancelled_count.saturating_add(1);
            }
        }
        let snapshot = self.refresh_activity_snapshot_at(now_ms);
        tracing::trace!(
            sequence = snapshot.sequence,
            cancelled_count,
            "refreshed activity snapshot after cancel_all_subagents"
        );
        Ok(cancelled_count)
    }

    /// Disarms a scheduled task or cron job in [`flm_agent::TimerWheelService`] and deletes its
    /// durable record from `TABLE_SCHEDULED_TIMERS` in `trajectories.redb` (`L73.D.3`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if updating the durable ledger fails.
    pub fn unregister_scheduled_task(&self, timer_id: TimerId) -> Result<bool, ChatError> {
        let now_ms = now_unix_ms();
        let removed = self.unregister_scheduled_task_without_refresh(timer_id, now_ms)?;
        let snapshot = self.refresh_activity_snapshot_at(now_ms);
        tracing::trace!(
            sequence = snapshot.sequence,
            %timer_id,
            removed,
            "refreshed activity snapshot after unregister_scheduled_task"
        );
        Ok(removed)
    }

    /// Pauses (`enabled = false`) or resumes (`enabled = true`) a scheduled task or cron job
    /// without deleting its schedule (`L73.D.3`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if updating the durable ledger fails.
    pub fn set_scheduled_task_enabled(
        &self,
        timer_id: TimerId,
        enabled: bool,
    ) -> Result<bool, ChatError> {
        let now_ms = now_unix_ms();
        let tools_reg = self.tools();
        let ctx = tools_reg.execution_context();

        let mut wheel_updated = ctx
            .timer_wheel
            .set_scheduled_task_enabled(timer_id.as_str(), enabled);

        let mut orch_updated = false;
        {
            let mut orch = self
                .inner
                .runtime_persistence
                .durable_orchestrator
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut snap = orch.export_ledger_snapshot();
            for (idx, (key, timer)) in snap.scheduled_timers.iter_mut().enumerate() {
                if matches_timer_key(key, timer_id, idx) {
                    timer.state = if enabled {
                        DurableTimerState::Armed
                    } else {
                        DurableTimerState::Disarmed {
                            reason: PAUSED_BY_USER_REASON.to_owned(),
                        }
                    };
                    orch_updated = true;
                }
            }
            if orch_updated {
                orch.restore_ledger_snapshot(snap);
            }
        }

        let mut redb_updated = false;
        match RedbDurableLedgerStore::open_in_dir(self.store_dir()) {
            Ok(ledger) => {
                let mut records = ledger.load_scheduled_scripts()?;
                let matching_keys: Vec<String> = records
                    .keys()
                    .enumerate()
                    .filter_map(|(idx, k)| matches_timer_key(k, timer_id, idx).then_some(k.clone()))
                    .collect();
                for key in matching_keys {
                    if let Some(rec) = records.get_mut(&key) {
                        if enabled {
                            rec.timer.state = DurableTimerState::Armed;
                            rec.task.state = ScheduledTaskState::Armed;
                        } else {
                            let reason = PAUSED_BY_USER_REASON.to_owned();
                            rec.timer.state = DurableTimerState::Disarmed {
                                reason: reason.clone(),
                            };
                            rec.task.state = ScheduledTaskState::Disarmed { reason };
                        }
                        wheel_updated |= ctx.timer_wheel.set_scheduled_task_enabled(&key, enabled);
                        redb_updated = true;
                    }
                }
                if redb_updated {
                    ledger.save_scheduled_scripts(&records)?;
                }
            }
            Err(err) => {
                tracing::warn!(error = %err, "durable ledger store unavailable during set_scheduled_task_enabled");
            }
        }

        let snapshot = self.refresh_activity_snapshot_at(now_ms);
        tracing::trace!(
            sequence = snapshot.sequence,
            %timer_id,
            enabled,
            "refreshed activity snapshot after set_scheduled_task_enabled"
        );
        Ok(wheel_updated || orch_updated || redb_updated)
    }

    /// Unregisters and deletes all scheduled tasks and cron jobs (`L73.D.3`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if unregistering any timer fails.
    pub fn unregister_all_scheduled_tasks(&self) -> Result<usize, ChatError> {
        let now_ms = now_unix_ms();
        let snap = self.activity_snapshot();
        let timer_ids: Vec<TimerId> = snap.timers.iter().map(|t| t.timer_id).collect();

        let mut removed_count = 0usize;
        for tid in timer_ids {
            if self.unregister_scheduled_task_without_refresh(tid, now_ms)? {
                removed_count = removed_count.saturating_add(1);
            }
        }
        let snapshot = self.refresh_activity_snapshot_at(now_ms);
        tracing::trace!(
            sequence = snapshot.sequence,
            removed_count,
            "refreshed activity snapshot after unregister_all_scheduled_tasks"
        );
        Ok(removed_count)
    }

    /// Cooperatively pauses a running child subagent (`subagent_id`) and refreshes the activity snapshot (`L79.B.2`).
    #[must_use]
    pub fn pause_subagent(&self, subagent_id: &str) -> bool {
        let now_ms = now_unix_ms();
        let paused = self
            .tools()
            .execution_context()
            .subagent_supervisor
            .pause_run(subagent_id);
        let snapshot = self.refresh_activity_snapshot_at(now_ms);
        tracing::trace!(
            sequence = snapshot.sequence,
            subagent_id,
            paused,
            "refreshed activity snapshot after pause_subagent"
        );
        paused
    }

    /// Resumes a paused child subagent (`subagent_id`) and refreshes the activity snapshot (`L79.B.2`).
    #[must_use]
    pub fn resume_subagent(&self, subagent_id: &str) -> bool {
        let now_ms = now_unix_ms();
        let resumed = self
            .tools()
            .execution_context()
            .subagent_supervisor
            .resume_run(subagent_id);
        let snapshot = self.refresh_activity_snapshot_at(now_ms);
        tracing::trace!(
            sequence = snapshot.sequence,
            subagent_id,
            resumed,
            "refreshed activity snapshot after resume_subagent"
        );
        resumed
    }

    /// Steers a child subagent (`subagent_id`) with `directive` and refreshes the activity snapshot (`L79.B.2`).
    #[must_use]
    pub fn steer_subagent(&self, subagent_id: &str, directive: &str) -> bool {
        let now_ms = now_unix_ms();
        let steered = self
            .tools()
            .execution_context()
            .subagent_supervisor
            .steer_run(subagent_id, directive);
        let snapshot = self.refresh_activity_snapshot_at(now_ms);
        tracing::trace!(
            sequence = snapshot.sequence,
            subagent_id,
            steered,
            "refreshed activity snapshot after steer_subagent"
        );
        steered
    }
}
