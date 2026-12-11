#![forbid(unsafe_code)]
//! Deferred Timer & Cron Scheduling Engine (`TimerWheelService`, `L56.1`, `L56.2`).

use std::{
    collections::BTreeMap,
    path::{Component, Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

use crate::{
    delivery_guard::{CancellationReason, TerminalDeliveryGuard, TerminalOutcome},
    durable::{
        AsyncHandle, AsyncTaskId, AsyncTaskKind, DurableAsyncTaskRecord, DurableAsyncTaskState,
        DurableTimerRecord, DurableTimerState, TimerId,
    },
    inbox::{AgentInbox, AgentInboxMessage, AsyncToolRuntime},
    notification_bridge::{
        HostNotificationBridge, MethodChannelNotificationBridge, NotificationPermissionError,
        OsDeliveryStatus, OsNotificationReceipt,
    },
    tool::Tool,
    tools::{
        PythonTool,
        python::PythonLogStreamSink,
        schedule::{
            MS_PER_SECOND,
            types::{
                CronSchedule, LifecycleTransition, MonotonicInstant, OsNotificationRecord,
                PersistedTimerMeta, ScheduleToolArgs, ScheduledPayload, ScheduledTimerRecord,
                parse_cancel_condition, parse_fire_at_unix_ms,
            },
        },
    },
    types::UnixTimestampMs,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::{tool::ToolError, types::ToolName};

const DEFAULT_BACKGROUND_PYTHON_HEAP_LIMIT_MB: u64 = 32;

#[derive(serde::Serialize)]
struct ScheduledPythonTaskArgs<'a> {
    timer_id: &'a str,
    description: Option<&'a str>,
    ram_budget_class: Option<&'a str>,
}

#[derive(serde::Serialize)]
struct ScheduledPythonExecInputs<'a> {
    argv: &'a [String],
}

#[derive(serde::Serialize)]
struct ScheduledPythonExecArgs<'a> {
    code: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    inputs: Option<ScheduledPythonExecInputs<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    session: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reset_session: Option<bool>,
}
const BYTES_PER_MIB: usize = 1024 * 1024;
const SCHEDULED_PYTHON_TOOL_NAME: &str = "python";

#[derive(Debug, Clone)]
struct ManagedTimerEntry {
    record: DurableTimerRecord,
    payload: ScheduledPayload,
    ram_budget_class: Option<String>,
    enabled: bool,
    armed_monotonic_ms: MonotonicInstant,
    armed_wall_unix_ms: u64,
    target_delay_ms: u64,
    cron_schedule: Option<CronSchedule>,
    max_iterations: Option<u32>,
    iterations_fired: u32,
    committed: Arc<AtomicBool>,
}

impl ManagedTimerEntry {
    fn persisted_meta(&self) -> PersistedTimerMeta {
        PersistedTimerMeta {
            cron_expr: self.cron_schedule.as_ref().map(|c| c.raw_expr().to_owned()),
            max_iterations: self.max_iterations,
            iterations_fired: self.iterations_fired,
            enabled: self.enabled,
            ram_budget_class: self.ram_budget_class.clone(),
        }
    }

    fn sync_wire_prompt(&mut self) {
        let meta = self.persisted_meta();
        self.record.prompt = self.payload.to_wire_prompt_with_meta(&meta);
    }

    fn inbox_prompt_text(&self) -> String {
        match &self.payload {
            ScheduledPayload::AgentWakeupPrompt { prompt } => prompt.clone(),
            ScheduledPayload::PythonScript { .. } | ScheduledPayload::WorkspaceScript { .. } => {
                self.payload.to_wire_prompt()
            }
        }
    }

    fn from_durable_record(rec: DurableTimerRecord, now_ms: u64) -> Self {
        let (payload, meta) = ScheduledPayload::decode_wire_prompt(&rec.prompt);
        let cron_schedule =
            meta.cron_expr
                .as_deref()
                .and_then(|expr| match CronSchedule::parse(expr) {
                    Ok(parsed) => Some(parsed),
                    Err(err) => {
                        tracing::warn!(
                            timer_id = %rec.timer_id,
                            cron_expr = expr,
                            error = %err,
                            "failed to parse persisted cron_expr during timer recovery"
                        );
                        None
                    }
                });
        let target_delay_ms = rec.fire_at_unix_ms.saturating_sub(now_ms);
        Self {
            record: rec,
            payload,
            ram_budget_class: meta.ram_budget_class,
            enabled: meta.enabled,
            armed_monotonic_ms: MonotonicInstant::from_millis(now_ms),
            armed_wall_unix_ms: now_ms,
            target_delay_ms,
            cron_schedule,
            max_iterations: meta.max_iterations,
            iterations_fired: meta.iterations_fired,
            committed: Arc::new(AtomicBool::new(false)),
        }
    }
}

/// Deferred Timer and Cron Scheduling Engine connected to [`AgentInbox`] (`L56.1`, `L56.2`, `L72.B.3`, `L72.B.5`, `L72.C.2`, `L72.C.3`, `L73.C.1`, `L73.H.1`).
#[derive(Clone)]
pub struct TimerWheelService {
    inbox: AgentInbox,
    timers: Arc<Mutex<BTreeMap<TimerId, ManagedTimerEntry>>>,
    os_notifications: Arc<Mutex<Vec<OsNotificationRecord>>>,
    notification_bridge: Arc<Mutex<Option<Arc<dyn HostNotificationBridge>>>>,
    notification_receipts: Arc<Mutex<Vec<OsNotificationReceipt>>>,
    python_tool: Arc<Mutex<PythonTool>>,
    workspace_root: Arc<Mutex<Option<PathBuf>>>,
    runtime: Arc<Mutex<Option<AsyncToolRuntime>>>,
    background_python_heap_limit_mb: Arc<AtomicU64>,
    seq: Arc<AtomicU64>,
    task_seq: Arc<AtomicU64>,
    suspended_credit_ms: Arc<AtomicU64>,
    wakeup_notify: Arc<tokio::sync::Notify>,
}

impl std::fmt::Debug for TimerWheelService {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TimerWheelService").finish_non_exhaustive()
    }
}

/// Locks `m`, recovering the guard from a poisoned mutex (the protected state is plain data that
/// stays consistent across a panicking holder).
pub(crate) fn lock_unpoisoned<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    match m.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    }
}

impl TimerWheelService {
    /// Creates a new [`TimerWheelService`] wired to `inbox`.
    #[must_use]
    pub fn new(inbox: AgentInbox) -> Self {
        Self {
            inbox,
            timers: Arc::new(Mutex::new(BTreeMap::new())),
            os_notifications: Arc::new(Mutex::new(Vec::new())),
            notification_bridge: Arc::new(Mutex::new(Some(Arc::new(
                MethodChannelNotificationBridge::default(),
            )))),
            notification_receipts: Arc::new(Mutex::new(Vec::new())),
            python_tool: Arc::new(Mutex::new(PythonTool::new())),
            workspace_root: Arc::new(Mutex::new(None)),
            runtime: Arc::new(Mutex::new(None)),
            background_python_heap_limit_mb: Arc::new(AtomicU64::new(
                DEFAULT_BACKGROUND_PYTHON_HEAP_LIMIT_MB,
            )),
            seq: Arc::new(AtomicU64::new(0)),
            task_seq: Arc::new(AtomicU64::new(50_000)),
            suspended_credit_ms: Arc::new(AtomicU64::new(0)),
            wakeup_notify: Arc::new(tokio::sync::Notify::new()),
        }
    }

    /// Attaches a configured [`PythonTool`] (e.g. synced with [`crate::ToolRegistry`]) so scheduled Python jobs can invoke `tools.*` (`L73.C.1`).
    #[must_use]
    pub fn with_python_tool(self, python_tool: PythonTool) -> Self {
        *lock_unpoisoned(&self.python_tool) = python_tool;
        self
    }

    /// Dynamically updates the [`PythonTool`] used to execute scheduled Python jobs (`L73.C.1`).
    pub fn set_python_tool(&self, python_tool: PythonTool) {
        *lock_unpoisoned(&self.python_tool) = python_tool;
    }

    /// Configures the sandbox workspace root directory used to resolve `ScheduledPayload::WorkspaceScript` paths.
    pub fn set_workspace_root(&self, root: Option<PathBuf>) {
        *lock_unpoisoned(&self.workspace_root) = root;
    }

    /// Attaches an [`AsyncToolRuntime`] so scheduled Python jobs stream stdout into `LogRingBuffer` (`L73.C.1`).
    #[must_use]
    pub fn with_async_runtime(self, runtime: AsyncToolRuntime) -> Self {
        *lock_unpoisoned(&self.runtime) = Some(runtime);
        self
    }

    /// Dynamically attaches an [`AsyncToolRuntime`] (`L73.C.1`).
    pub fn set_async_runtime(&self, runtime: AsyncToolRuntime) {
        *lock_unpoisoned(&self.runtime) = Some(runtime);
    }

    /// Returns a reference to the underlying [`AgentInbox`] (`L80.I.3`).
    #[must_use]
    pub const fn inbox(&self) -> &AgentInbox {
        &self.inbox
    }

    /// Returns a clone of the attached [`AsyncToolRuntime`], if configured (`L80.I.3`).
    #[must_use]
    pub fn async_runtime(&self) -> Option<AsyncToolRuntime> {
        lock_unpoisoned(&self.runtime).clone()
    }

    /// Configures the `monty` heap cap in MiB enforced when a scheduled job runs in `RamBudgetClass::BackgroundService` (`L73.C.3`, `L73.H.1`).
    #[must_use]
    pub fn with_background_python_heap_limit_mb(self, limit_mb: u64) -> Self {
        self.background_python_heap_limit_mb
            .store(limit_mb.max(1), Ordering::SeqCst);
        self
    }

    /// Dynamically updates the background Python heap cap in MiB (`L73.C.3`, `L73.H.1`).
    pub fn set_background_python_heap_limit_mb(&self, limit_mb: u64) {
        self.background_python_heap_limit_mb
            .store(limit_mb.max(1), Ordering::SeqCst);
    }

    /// Attaches a custom [`HostNotificationBridge`] (`L72.C.5`).
    #[must_use]
    pub fn with_notification_bridge(self, bridge: Arc<dyn HostNotificationBridge>) -> Self {
        *lock_unpoisoned(&self.notification_bridge) = Some(bridge);
        self
    }

    /// Dynamically sets the [`HostNotificationBridge`] (`L72.C.5`).
    pub fn set_notification_bridge(&self, bridge: Arc<dyn HostNotificationBridge>) {
        *lock_unpoisoned(&self.notification_bridge) = Some(bridge);
    }

    /// Returns all [`OsNotificationReceipt`]s recorded by `notify_user_os: true` timers (`L72.C.5`).
    #[must_use]
    pub fn notification_receipts(&self) -> Vec<OsNotificationReceipt> {
        lock_unpoisoned(&self.notification_receipts).clone()
    }

    /// Returns the [`tokio::sync::Notify`] signaled whenever a timer is scheduled, cancelled, or reconciled (`L72.C.2`).
    #[must_use]
    pub fn wakeup_notify(&self) -> Arc<tokio::sync::Notify> {
        Arc::clone(&self.wakeup_notify)
    }

    /// Returns the earliest `fire_at_unix_ms` across all currently armed and enabled timers (`L72.C.2`).
    #[must_use]
    pub fn earliest_armed_fire_at_ms(&self) -> Option<u64> {
        let guard = lock_unpoisoned(&self.timers);
        guard
            .values()
            .filter(|e| e.enabled && e.record.state == DurableTimerState::Armed)
            .map(|e| e.record.fire_at_unix_ms)
            .min()
    }

    /// Schedules a new one-shot or recurring timer and persists it in [`crate::durable::DurableOrchestrator`].
    ///
    /// # Errors
    /// Returns an error string if the schedule parameters (`delay_seconds`, `cron_expr`, etc.) are invalid.
    pub fn schedule(
        &self,
        owner_run_id: impl Into<String>,
        args: &ScheduleToolArgs,
        now_ms: u64,
    ) -> Result<DurableTimerRecord, String> {
        self.schedule_with_basis(
            owner_run_id,
            args,
            MonotonicInstant::from_millis(now_ms),
            now_ms,
        )
    }

    /// Schedules a new timer with an explicit `(MonotonicInstant, UnixTimestampMs)` basis (`L72.C.3`).
    ///
    /// # Errors
    /// Returns an error string if the schedule parameters (`delay_seconds`, `cron_expr`, etc.) are invalid.
    pub fn schedule_with_basis(
        &self,
        owner_run_id: impl Into<String>,
        args: &ScheduleToolArgs,
        armed_monotonic_ms: MonotonicInstant,
        now_ms: u64,
    ) -> Result<DurableTimerRecord, String> {
        let owner_run_id = owner_run_id.into();
        let seq = self.seq.fetch_add(1, Ordering::SeqCst).saturating_add(1);
        let timer_id = TimerId::from_seq(seq);

        let mut cron_schedule = None;
        let mut repeat_interval_ms = None;

        let fire_at_unix_ms = if let Some(ref cron_str) = args.cron_expr {
            let parsed = CronSchedule::parse(cron_str)?;
            let next_ms = parsed
                .next_fire_after_unix_ms(now_ms)
                .ok_or_else(|| format!("cron expression '{cron_str}' has no future fire time"))?;
            cron_schedule = Some(parsed);
            next_ms
        } else if let Some(interval_secs) = args.interval_seconds {
            if interval_secs == 0 {
                return Err("interval_seconds must be greater than 0".to_owned());
            }
            let interval_ms = interval_secs.saturating_mul(MS_PER_SECOND);
            repeat_interval_ms = Some(interval_ms);
            now_ms.saturating_add(interval_ms)
        } else if let Some(delay_secs) = args.delay_seconds {
            now_ms.saturating_add(delay_secs.saturating_mul(MS_PER_SECOND))
        } else if let Some(ref iso) = args.fire_at_iso {
            parse_fire_at_unix_ms(iso)?
        } else {
            return Err(
                "must specify one of delay_seconds, fire_at_iso, interval_seconds, or cron_expr"
                    .to_owned(),
            );
        };
        let target_delay_ms = fire_at_unix_ms.saturating_sub(now_ms);
        let cancel_condition = parse_cancel_condition(args.cancel_condition.as_deref())?;
        let resolved_payload = args.resolved_payload();
        let meta = PersistedTimerMeta {
            cron_expr: cron_schedule.as_ref().map(|c| c.raw_expr().to_owned()),
            max_iterations: args.max_iterations,
            iterations_fired: 0,
            enabled: true,
            ram_budget_class: args.ram_budget_class.clone(),
        };
        let wire_prompt = resolved_payload.to_wire_prompt_with_meta(&meta);
        let record = DurableTimerRecord {
            timer_id: timer_id.to_string(),
            owner_run_id,
            fire_at_unix_ms,
            repeat_interval_ms,
            prompt: wire_prompt,
            cancel_condition,
            notify_user_os: args.notify_user_os,
            state: DurableTimerState::Armed,
        };
        lock_unpoisoned(self.inbox.orchestrator()).schedule_timer(record.clone());
        if args.notify_user_os {
            lock_unpoisoned(&self.os_notifications).push(OsNotificationRecord {
                timer_id,
                body: resolved_payload.summary_label(),
                fire_at_unix_ms,
            });
        }
        lock_unpoisoned(&self.timers).insert(
            timer_id,
            ManagedTimerEntry {
                record: record.clone(),
                payload: resolved_payload,
                ram_budget_class: args.ram_budget_class.clone(),
                enabled: true,
                armed_monotonic_ms,
                armed_wall_unix_ms: now_ms,
                target_delay_ms,
                cron_schedule,
                max_iterations: args.max_iterations,
                iterations_fired: 0,
                committed: Arc::new(AtomicBool::new(false)),
            },
        );
        self.wakeup_notify.notify_waiters();
        Ok(record)
    }

    fn sync_timers_with_orchestrator(
        &self,
        now_ms: u64,
        update_existing: bool,
        clear_first: bool,
    ) -> Vec<TimerId> {
        let orch_timers = lock_unpoisoned(self.inbox.orchestrator()).list_timers();
        let mut guard = lock_unpoisoned(&self.timers);
        if clear_first {
            guard.clear();
        }
        let mut inserted = Vec::new();
        for rec in orch_timers {
            let tid = match TimerId::parse(&rec.timer_id) {
                Ok(parsed) => parsed,
                Err(err) => {
                    tracing::trace!(timer_id = %rec.timer_id, error = %err, "skipping non-TimerId orchestrator record");
                    continue;
                }
            };
            if let Some(existing) = guard.get_mut(&tid) {
                if update_existing
                    && (existing.record.state != rec.state
                        || existing.record.fire_at_unix_ms != rec.fire_at_unix_ms
                        || existing.record.prompt != rec.prompt)
                {
                    *existing = ManagedTimerEntry::from_durable_record(rec, now_ms);
                }
            } else {
                guard.insert(tid, ManagedTimerEntry::from_durable_record(rec, now_ms));
                inserted.push(tid);
            }
        }
        drop(guard);
        if clear_first {
            self.wakeup_notify.notify_waiters();
        }
        inserted
    }

    /// Re-arms any `Armed` [`DurableTimerRecord`]s present in [`crate::durable::DurableOrchestrator`]
    /// that are not yet loaded into this [`TimerWheelService`] (`L73.C.1` / `L73.H.1`).
    #[must_use]
    pub fn recover_from_orchestrator(&self, now_ms: u64) -> Vec<TimerId> {
        self.sync_timers_with_orchestrator(now_ms, false, false)
    }

    /// Synchronizes all in-memory timers with [`crate::durable::DurableOrchestrator`], updating any
    /// changed state/fire-time and inserting newly recovered timers.
    #[must_use]
    pub fn sync_from_orchestrator(&self, now_ms: u64) -> Vec<TimerId> {
        self.sync_timers_with_orchestrator(now_ms, true, false)
    }

    /// Replaces the in-memory timer table from [`crate::durable::DurableOrchestrator`] (used after `.flmstate` import).
    #[must_use]
    pub fn reload_from_orchestrator(&self, now_ms: u64) -> usize {
        self.sync_timers_with_orchestrator(now_ms, true, true).len()
    }

    /// Enables or pauses a scheduled task by timer ID without deleting it (`L73.D.3`, `L73.H.1`).
    #[must_use]
    pub fn set_scheduled_task_enabled(&self, timer_id: &str, enabled: bool) -> bool {
        let updated_rec = {
            let mut guard = lock_unpoisoned(&self.timers);
            if let Some((_, entry)) = guard.iter_mut().find(|(k, _)| k.as_str() == timer_id) {
                entry.enabled = enabled;
                entry.sync_wire_prompt();
                Some(entry.record.clone())
            } else {
                None
            }
        };
        if let Some(rec) = updated_rec {
            lock_unpoisoned(self.inbox.orchestrator()).schedule_timer(rec);
            self.wakeup_notify.notify_waiters();
            true
        } else {
            false
        }
    }

    /// Returns whether a scheduled timer is currently enabled (`Some(true)`) or paused (`Some(false)`).
    #[must_use]
    pub fn is_scheduled_task_enabled(&self, timer_id: &str) -> Option<bool> {
        let guard = lock_unpoisoned(&self.timers);
        guard
            .iter()
            .find(|(k, _)| k.as_str() == timer_id)
            .map(|(_, e)| e.enabled)
    }

    /// Disarms and completely removes a scheduled task from [`TimerWheelService`] and [`crate::durable::DurableOrchestrator`] (`L73.D.3`, `L73.H.1`).
    #[must_use]
    pub fn remove_scheduled_task(&self, timer_id: &str, now_ms: u64) -> bool {
        let _cancelled = self.cancel_timer(timer_id, now_ms);
        let removed_local = match TimerId::parse(timer_id) {
            Ok(tid) => lock_unpoisoned(&self.timers).remove(&tid).is_some(),
            Err(err) => {
                tracing::debug!(
                    ?err,
                    timer_id,
                    "failed to parse TimerId in remove_scheduled_task"
                );
                false
            }
        };
        let removed_orch = lock_unpoisoned(self.inbox.orchestrator()).remove_timer(timer_id);
        self.wakeup_notify.notify_waiters();
        removed_local || removed_orch
    }

    /// Alias for [`Self::remove_scheduled_task`] matching `unregister_scheduled_task` (`L73.D.3`).
    #[must_use]
    pub fn unregister_scheduled_task(&self, timer_id: &str, now_ms: u64) -> bool {
        self.remove_scheduled_task(timer_id, now_ms)
    }

    /// Reconciles all armed timers against an OS [`LifecycleTransition`] (`Suspend`, `Resume`, or `WallClockJump`)
    /// and immediately fires any overdue timers with exact `overdue_by_ms` (`L72.C.3`).
    #[must_use]
    pub fn reconcile_lifecycle(&self, transition: LifecycleTransition) -> Vec<TimerId> {
        let (now_mono, now_wall) = match transition {
            LifecycleTransition::Suspend {
                monotonic_ms,
                wall_unix_ms,
            } => (monotonic_ms, wall_unix_ms),
            LifecycleTransition::Resume {
                monotonic_ms,
                wall_unix_ms,
                suspended_duration_ms,
            } => {
                self.suspended_credit_ms
                    .fetch_add(suspended_duration_ms, Ordering::SeqCst);
                (monotonic_ms, wall_unix_ms)
            }
            LifecycleTransition::WallClockJump {
                monotonic_ms,
                new_wall_unix_ms,
                ..
            } => (monotonic_ms, new_wall_unix_ms),
        };
        let fired = self.tick_reconciled(MonotonicInstant::from_millis(now_mono), now_wall);
        self.wakeup_notify.notify_waiters();
        fired
    }

    /// Evaluates all armed timers at `now_ms`, firing any due or overdue timers into [`AgentInbox`]
    /// and re-arming recurring timers.
    #[must_use]
    pub fn tick(&self, now_ms: u64) -> Vec<TimerId> {
        self.tick_reconciled(MonotonicInstant::from_millis(now_ms), now_ms)
    }

    fn sync_disarmed_from_orch(&self, guard: &mut BTreeMap<TimerId, ManagedTimerEntry>) {
        let orch = lock_unpoisoned(self.inbox.orchestrator());
        for (id, entry) in guard.iter_mut() {
            if entry.record.state == DurableTimerState::Armed
                && let Some(orch_state) = orch.timer_state(id.as_str())
                && matches!(orch_state, DurableTimerState::Disarmed { .. })
            {
                entry.record.state = orch_state.clone();
            }
        }
    }

    /// Evaluates all armed timers reconciling both `now_monotonic` and `now_wall_ms` (`L72.C.3`).
    #[must_use]
    pub fn tick_reconciled(
        &self,
        now_monotonic: MonotonicInstant,
        now_wall_ms: u64,
    ) -> Vec<TimerId> {
        let mut fired_ids = Vec::new();
        let mut recurring_deliveries = Vec::new();
        let mut terminal_deliveries = Vec::new();
        let mut script_jobs_to_run = Vec::new();
        let suspended_credit = self.suspended_credit_ms.load(Ordering::SeqCst);

        let mut os_notif_to_dispatch = Vec::new();
        {
            let mut guard = lock_unpoisoned(&self.timers);
            self.sync_disarmed_from_orch(&mut guard);

            for (id, entry) in guard.iter_mut() {
                if !entry.enabled || entry.record.state != DurableTimerState::Armed {
                    continue;
                }
                let mono_elapsed = now_monotonic
                    .as_millis()
                    .saturating_add(suspended_credit)
                    .saturating_sub(entry.armed_monotonic_ms.as_millis());
                let wall_elapsed = now_wall_ms.saturating_sub(entry.armed_wall_unix_ms);
                let reconciled_elapsed = mono_elapsed.max(wall_elapsed);
                let wall_due = now_wall_ms >= entry.record.fire_at_unix_ms;
                let mono_due = reconciled_elapsed >= entry.target_delay_ms;

                if wall_due || mono_due {
                    let scheduled_at_ms = entry.record.fire_at_unix_ms;
                    let overdue_by_ms = if wall_due {
                        now_wall_ms
                            .saturating_sub(scheduled_at_ms)
                            .max(reconciled_elapsed.saturating_sub(entry.target_delay_ms))
                    } else {
                        reconciled_elapsed.saturating_sub(entry.target_delay_ms)
                    };
                    entry.iterations_fired = entry.iterations_fired.saturating_add(1);
                    fired_ids.push(*id);
                    if matches!(
                        entry.payload,
                        ScheduledPayload::PythonScript { .. }
                            | ScheduledPayload::WorkspaceScript { .. }
                    ) {
                        script_jobs_to_run.push((
                            *id,
                            entry.record.owner_run_id.clone(),
                            entry.payload.clone(),
                            entry.ram_budget_class.clone(),
                        ));
                    }
                    if entry.record.notify_user_os {
                        os_notif_to_dispatch.push(OsNotificationRecord {
                            timer_id: *id,
                            body: entry.payload.summary_label(),
                            fire_at_unix_ms: scheduled_at_ms,
                        });
                    }

                    let reached_max = entry
                        .max_iterations
                        .is_some_and(|max| entry.iterations_fired >= max);

                    let next_fire_pair = if reached_max {
                        None
                    } else if let Some(ref cron) = entry.cron_schedule {
                        cron.next_fire_after_unix_ms(now_wall_ms)
                            .map(|next| (next, next.saturating_sub(now_wall_ms)))
                    } else {
                        entry
                            .record
                            .repeat_interval_ms
                            .map(|iv| (now_wall_ms.saturating_add(iv), iv))
                    };
                    let rearmed = if let Some((next_fire, delay)) = next_fire_pair {
                        entry.record.fire_at_unix_ms = next_fire;
                        entry.armed_monotonic_ms = MonotonicInstant::from_millis(
                            now_monotonic.as_millis().saturating_add(suspended_credit),
                        );
                        entry.armed_wall_unix_ms = now_wall_ms;
                        entry.target_delay_ms = delay;
                        true
                    } else {
                        false
                    };

                    let inbox_prompt = entry.inbox_prompt_text();
                    if rearmed {
                        entry.sync_wire_prompt();
                        lock_unpoisoned(self.inbox.orchestrator())
                            .schedule_timer(entry.record.clone());
                        recurring_deliveries.push((
                            *id,
                            entry.record.owner_run_id.clone(),
                            AgentInboxMessage::TimerFired {
                                timer_id: *id,
                                prompt: inbox_prompt,
                                scheduled_at_ms,
                                fired_at_ms: now_wall_ms,
                                overdue_by_ms,
                            },
                        ));
                        continue;
                    }

                    entry.record.state = DurableTimerState::Fired {
                        fired_at_ms: now_wall_ms,
                    };
                    entry.sync_wire_prompt();
                    lock_unpoisoned(self.inbox.orchestrator()).schedule_timer(entry.record.clone());
                    terminal_deliveries.push((
                        *id,
                        entry.record.owner_run_id.clone(),
                        inbox_prompt,
                        scheduled_at_ms,
                        overdue_by_ms,
                        Arc::clone(&entry.committed),
                    ));
                }
            }
        }

        if !os_notif_to_dispatch.is_empty() {
            let bridge_opt = lock_unpoisoned(&self.notification_bridge).clone();
            let mut receipts_guard = lock_unpoisoned(&self.notification_receipts);
            for os_rec in os_notif_to_dispatch {
                let receipt = match bridge_opt.as_ref() {
                    Some(bridge) => match bridge.dispatch_os_notification(&os_rec) {
                        Ok(r) => r,
                        Err(err) => OsNotificationReceipt {
                            timer_id: os_rec.timer_id,
                            status: match err {
                                NotificationPermissionError::PermissionDenied {
                                    platform,
                                    reason,
                                } => {
                                    OsDeliveryStatus::PermissionDeniedFallback { platform, reason }
                                }
                                NotificationPermissionError::BridgeDisconnected {
                                    reason, ..
                                } => OsDeliveryStatus::BridgeUnavailableFallback { reason },
                            },
                            in_app_inbox_delivered: true,
                        },
                    },
                    None => OsNotificationReceipt {
                        timer_id: os_rec.timer_id,
                        status: OsDeliveryStatus::BridgeUnavailableFallback {
                            reason: "no HostNotificationBridge configured".to_owned(),
                        },
                        in_app_inbox_delivered: true,
                    },
                };
                receipts_guard.push(receipt);
            }
        }

        for (timer_id, recipient, msg) in recurring_deliveries {
            let _msg_id = self.inbox.deliver_terminal_handle(
                &recipient,
                AsyncHandle::Timer(timer_id),
                msg,
                now_wall_ms,
            );
        }
        for (timer_id, owner_run_id, prompt, scheduled_at_ms, overdue_by_ms, committed) in
            terminal_deliveries
        {
            let delivery_guard = TerminalDeliveryGuard::new(
                self.inbox.clone(),
                owner_run_id,
                AsyncHandle::Timer(timer_id),
                prompt.clone(),
                committed,
            );
            let _receipt = delivery_guard.complete(
                TerminalOutcome::TimerFired {
                    prompt,
                    scheduled_at_ms,
                    fired_at_ms: now_wall_ms,
                    overdue_by_ms,
                },
                UnixTimestampMs::from_raw(now_wall_ms),
            );
        }

        for (timer_id, owner_run_id, payload, ram_budget_class) in script_jobs_to_run {
            self.execute_scheduled_payload(
                timer_id,
                &owner_run_id,
                &payload,
                ram_budget_class.as_deref(),
                now_wall_ms,
            );
        }

        fired_ids
    }

    fn validate_scheduled_script_path(rel_path: &str) -> Result<&Path, String> {
        let trimmed = rel_path.trim();
        if trimmed.is_empty() || trimmed.contains('\0') {
            return Err(format!(
                "invalid scheduled workspace script path '{rel_path}': path cannot be empty"
            ));
        }
        let path = Path::new(trimmed);
        if path.is_absolute()
            || path.components().any(|c| {
                matches!(
                    c,
                    Component::ParentDir | Component::RootDir | Component::Prefix(_)
                )
            })
        {
            return Err(format!(
                "refusing scheduled workspace script '{rel_path}': path traversal ('..') and absolute paths are prohibited"
            ));
        }
        if !path.components().any(|c| matches!(c, Component::Normal(_))) {
            return Err(format!(
                "invalid scheduled workspace script path '{rel_path}': must name a relative script file"
            ));
        }
        if crate::tools::fs::is_secret_file_path(path) {
            return Err(crate::tools::fs::ERR_MSG_SECRET_FILE_ACCESS_PROHIBITED.to_owned());
        }
        Ok(path)
    }

    fn resolve_scheduled_python_source(
        &self,
        payload: &ScheduledPayload,
    ) -> Option<(Result<String, String>, Option<String>)> {
        match payload {
            ScheduledPayload::PythonScript { code, description } => {
                Some((Ok(code.clone()), description.clone()))
            }
            ScheduledPayload::WorkspaceScript { request } => {
                let code = if let Some(ref inline) = request.inline_code {
                    Ok(inline.clone())
                } else if request.runner == "system_shell" {
                    Err(format!(
                        "scheduled shell script '{}' requires ChatApp ScriptRunner rather than embedded Monty Python",
                        request.rel_path
                    ))
                } else {
                    let ws_root = lock_unpoisoned(&self.workspace_root).clone();
                    Self::validate_scheduled_script_path(&request.rel_path).and_then(
                        |validated_path| {
                            let resolved = match ws_root {
                                Some(ref base) if base.is_dir() => {
                                    crate::tools::FsSandbox::new(base)
                                        .map_err(|e| format!("workspace sandbox error: {e}"))
                                        .and_then(|sb| {
                                            sb.resolve_sandboxed(&request.rel_path)
                                                .map_err(|v| v.to_string())
                                        })?
                                }
                                Some(base) => base.join(validated_path),
                                None => validated_path.to_path_buf(),
                            };
                            std::fs::read_to_string(resolved).map_err(|e| {
                                format!(
                                    "failed to read workspace script '{}': {e}",
                                    request.rel_path
                                )
                            })
                        },
                    )
                };
                Some((code, Some(request.rel_path.clone())))
            }
            ScheduledPayload::AgentWakeupPrompt { .. } => None,
        }
    }

    fn prepare_scheduled_python_task(
        &self,
        owner_run_id: &str,
        args_json: String,
        ram_budget_class: Option<&str>,
        now_wall_ms: u64,
    ) -> (AsyncTaskId, Option<AsyncToolRuntime>, PythonTool) {
        let runtime_opt = lock_unpoisoned(&self.runtime).clone();
        let task_id = if let Some(ref rt) = runtime_opt {
            let (tid, cancel_token) = rt.register_background_task_record(
                owner_run_id,
                SCHEDULED_PYTHON_TOOL_NAME,
                args_json,
                now_wall_ms,
            );
            tracing::trace!(
                task_id = %tid,
                cancelled = cancel_token.is_cancelled(),
                "registered scheduled background python task"
            );
            tid
        } else {
            let seq = self
                .task_seq
                .fetch_add(1, Ordering::SeqCst)
                .saturating_add(1);
            let tid = AsyncTaskId::from_seq(seq);
            let rec = DurableAsyncTaskRecord {
                task_id: tid,
                owner_run_id: owner_run_id.to_owned(),
                tool_name: SCHEDULED_PYTHON_TOOL_NAME.to_owned(),
                kind: AsyncTaskKind::ToolCall {
                    tool_name: SCHEDULED_PYTHON_TOOL_NAME.to_owned(),
                },
                args_json,
                idempotency: crate::durable::ToolIdempotencyClass::ExternalSideEffect,
                pre_edit_vfs_snapshot_id: None,
                child_subagent_run_id: None,
                live_output_tail: String::new(),
                state: DurableAsyncTaskState::Running,
                started_at_ms: now_wall_ms,
                workspace_context: None,
            };
            lock_unpoisoned(self.inbox.orchestrator()).register_async_task(rec);
            tid
        };

        let mut py_tool = lock_unpoisoned(&self.python_tool).fork_bridge_state(None);
        if let Some(cls) = ram_budget_class {
            py_tool = py_tool.with_ram_budget_class(cls);
        }
        if ram_budget_class == Some("background_service") {
            let heap_mb = self.background_python_heap_limit_mb.load(Ordering::SeqCst);
            let heap_mb_usize = usize::try_from(heap_mb).unwrap_or_else(|err| {
                tracing::warn!(
                    ?err,
                    heap_mb,
                    "background_python_heap_limit_mb overflowed usize"
                );
                32
            });
            let ctrl = crate::ExecutionControlHandle::default();
            ctrl.reset_for_new_execution(heap_mb_usize.saturating_mul(BYTES_PER_MIB));
            py_tool = py_tool.with_execution_control(ctrl);
        }
        if let Some(ref rt) = runtime_opt {
            py_tool = py_tool.with_log_stream_sink(PythonLogStreamSink {
                runtime: rt.clone(),
                owner_run_id: owner_run_id.to_owned(),
                task_id,
                notify_on_log_bytes: None,
                terminal_sink: None,
                block_id: None,
            });
        }
        (task_id, runtime_opt, py_tool)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn execute_python_on_dedicated_runtime(
        timer_id: TimerId,
        py_tool: &PythonTool,
        exec_args: &serde_json::Value,
    ) -> Result<serde_json::Value, ToolError> {
        let rt_err = |msg: String| ToolError::Internal {
            name: ToolName::new(SCHEDULED_PYTHON_TOOL_NAME),
            message: msg,
        };
        match tokio::runtime::Handle::try_current() {
            Ok(rt_handle)
                if rt_handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread =>
            {
                tokio::task::block_in_place(|| rt_handle.block_on(py_tool.execute(exec_args)))
            }
            Ok(_current_thread) => {
                let thread_tool = py_tool.clone();
                let thread_args = exec_args.clone();
                let handle = std::thread::Builder::new()
                    .name(format!("flm-sched-{}", timer_id.as_str()))
                    .spawn(move || {
                        tokio::runtime::Builder::new_current_thread()
                            .enable_all()
                            .build()
                            .map_err(|err| format!("failed creating tokio runtime: {err}"))
                            .map(|rt| rt.block_on(thread_tool.execute(&thread_args)))
                    })
                    .map_err(|err| {
                        rt_err(format!("failed spawning scheduled python thread: {err}"))
                    })?;
                match handle.join() {
                    Ok(Ok(res)) => res,
                    Ok(Err(msg)) => Err(rt_err(msg)),
                    Err(panic_err) => Err(rt_err(format!(
                        "scheduled python thread panicked: {panic_err:?}"
                    ))),
                }
            }
            Err(err) => {
                tracing::trace!(error = %err, "no active tokio runtime for scheduled tool; creating temporary runtime");
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .map_err(|e| rt_err(format!("failed creating tokio runtime: {e}")))?;
                rt.block_on(py_tool.execute(exec_args))
            }
        }
    }

    fn execute_scheduled_payload(
        &self,
        timer_id: TimerId,
        owner_run_id: &str,
        payload: &ScheduledPayload,
        ram_budget_class: Option<&str>,
        now_wall_ms: u64,
    ) {
        let Some((code_res, label)) = self.resolve_scheduled_python_source(payload) else {
            return;
        };

        let args_json = match serde_json::to_string(&ScheduledPythonTaskArgs {
            timer_id: timer_id.as_str(),
            description: label.as_deref(),
            ram_budget_class,
        }) {
            Ok(serialized) => serialized,
            Err(err) => {
                tracing::warn!(?err, "failed serializing ScheduledPythonTaskArgs");
                String::from("{}")
            }
        };

        let (task_id, runtime_opt, py_tool) = self.prepare_scheduled_python_task(
            owner_run_id,
            args_json,
            ram_budget_class,
            now_wall_ms,
        );

        #[cfg(not(target_arch = "wasm32"))]
        let start = std::time::Instant::now();
        #[cfg(target_arch = "wasm32")]
        let start_mono = MonotonicInstant::now();

        let (output_text, is_error) = match code_res {
            Ok(code) => {
                let script_argv: Option<Vec<String>> = match payload {
                    ScheduledPayload::WorkspaceScript { request } => {
                        let mut argv = Vec::with_capacity(request.args.len().saturating_add(1));
                        argv.push(request.rel_path.clone());
                        argv.extend(request.args.iter().cloned());
                        Some(argv)
                    }
                    ScheduledPayload::PythonScript { .. }
                    | ScheduledPayload::AgentWakeupPrompt { .. } => None,
                };
                let session_name = format!("sched_{}", timer_id.as_str());
                let exec_args = match serde_json::to_value(ScheduledPythonExecArgs {
                    code: &code,
                    inputs: script_argv
                        .as_deref()
                        .map(|argv| ScheduledPythonExecInputs { argv }),
                    session: Some(session_name.clone()),
                    reset_session: Some(true),
                }) {
                    Ok(val) => val,
                    Err(err) => {
                        tracing::warn!(?err, "failed serializing ScheduledPythonExecArgs");
                        serde_json::Value::Object(serde_json::Map::new())
                    }
                };
                py_tool.set_script_session_id(Some(session_name));
                #[cfg(not(target_arch = "wasm32"))]
                let exec_res =
                    Self::execute_python_on_dedicated_runtime(timer_id, &py_tool, &exec_args);
                #[cfg(target_arch = "wasm32")]
                let exec_res = futures::executor::block_on(py_tool.execute(&exec_args));
                py_tool.set_script_session_id(None);
                match exec_res {
                    Ok(val) => {
                        match serde_json::from_value::<crate::tools::PythonToolResult>(val) {
                            Ok(parsed) => {
                                let res_val = serde_json::Value::from(parsed.result);
                                let text = match res_val {
                                    serde_json::Value::Null => parsed.stdout,
                                    serde_json::Value::String(s) if parsed.stdout.is_empty() => s,
                                    other if parsed.stdout.is_empty() => other.to_string(),
                                    other => format!("{}{other}", parsed.stdout),
                                };
                                (text, false)
                            }
                            Err(err) => {
                                tracing::warn!(?err, "failed decoding scheduled PythonToolResult");
                                (err.to_string(), true)
                            }
                        }
                    }
                    Err(err) => (err.to_string(), true),
                }
            }
            Err(err_msg) => (err_msg, true),
        };

        #[cfg(not(target_arch = "wasm32"))]
        let duration_ms = crate::tools::schedule::types::duration_to_millis(
            start.elapsed(),
            "scheduled python execution duration",
        );
        #[cfg(target_arch = "wasm32")]
        let duration_ms = MonotonicInstant::now()
            .as_millis()
            .saturating_sub(start_mono.as_millis());

        if let Some(ref rt) = runtime_opt {
            if !output_text.is_empty()
                && let Err(err) = rt.append_task_log(task_id.as_str(), &output_text)
            {
                tracing::debug!(?err, "scheduled python job append_task_log skipped");
            }
            let completed =
                rt.complete_task(task_id.as_str(), output_text.clone(), is_error, now_wall_ms);
            tracing::trace!(task_id = %task_id, completed, "completed scheduled python runtime task");
        } else {
            let owner = lock_unpoisoned(self.inbox.orchestrator()).complete_async_task(
                &task_id,
                output_text.clone(),
                is_error,
                now_wall_ms,
            );
            tracing::trace!(task_id = %task_id, has_owner = owner.is_some(), "completed scheduled python orchestrator task");
        }

        let msg_id = self.inbox.deliver(
            owner_run_id,
            AgentInboxMessage::AsyncToolCompleted {
                task_id,
                tool_name: SCHEDULED_PYTHON_TOOL_NAME.to_owned(),
                duration_ms,
                is_error,
                output_text,
            },
            now_wall_ms,
        );
        tracing::trace!(%msg_id, %task_id, duration_ms, "delivered scheduled python completion to inbox");
    }

    /// Returns the dual monotonic + wall-clock [`ScheduledTimerRecord`] for `timer_id` (`L72.C.3`).
    #[must_use]
    pub fn scheduled_timer_record(&self, timer_id: TimerId) -> Option<ScheduledTimerRecord> {
        let guard = lock_unpoisoned(&self.timers);
        let record = guard.get(&timer_id).map(|entry| ScheduledTimerRecord {
            durable: entry.record.clone(),
            armed_monotonic_ms: entry.armed_monotonic_ms,
            armed_wall_unix_ms: entry.armed_wall_unix_ms,
            target_delay_ms: entry.target_delay_ms,
        });
        drop(guard);
        record
    }

    /// Looks up a single timer record by string ID.
    #[must_use]
    pub fn get_timer(&self, timer_id: &str) -> Option<DurableTimerRecord> {
        lock_unpoisoned(&self.timers)
            .get(timer_id)
            .map(|e| e.record.clone())
    }

    /// Looks up a single timer record by [`TimerId`].
    #[must_use]
    pub fn timer_status(&self, timer_id: TimerId) -> Option<DurableTimerRecord> {
        self.get_timer(timer_id.as_str())
    }

    /// Lists all tracked timer records (synchronizing with `DurableOrchestrator`).
    #[must_use]
    pub fn list_timers(&self) -> Vec<DurableTimerRecord> {
        let mut guard = lock_unpoisoned(&self.timers);
        self.sync_disarmed_from_orch(&mut guard);
        guard.values().map(|e| e.record.clone()).collect()
    }

    /// Disarms a scheduled timer by ID (`manage_tasks(action="cancel")`) and delivers a terminal [`AgentInboxMessage`] via [`TerminalDeliveryGuard`] (`L72.B.5`).
    #[must_use]
    pub fn cancel_timer(&self, timer_id: &str, now_ms: u64) -> bool {
        let guard_info = if let Some((tid, entry)) = lock_unpoisoned(&self.timers)
            .iter_mut()
            .find(|(k, _)| k.as_str() == timer_id)
            && entry.record.state == DurableTimerState::Armed
        {
            entry.record.state = DurableTimerState::Disarmed {
                reason: format!("Cancelled via manage_tasks at {now_ms}"),
            };
            Some((
                *tid,
                entry.record.owner_run_id.clone(),
                entry.record.prompt.clone(),
                Arc::clone(&entry.committed),
            ))
        } else {
            None
        };
        let orch_cancelled =
            lock_unpoisoned(self.inbox.orchestrator()).cancel_task_or_timer(timer_id, now_ms);

        if let Some((tid, owner_run_id, prompt, committed)) = guard_info {
            let delivery_guard = TerminalDeliveryGuard::new(
                self.inbox.clone(),
                owner_run_id,
                AsyncHandle::Timer(tid),
                prompt,
                committed,
            );
            let _receipt = delivery_guard.complete(
                TerminalOutcome::Cancelled {
                    by: CancellationReason::ExplicitCancel,
                },
                UnixTimestampMs::from_raw(now_ms),
            );
            true
        } else {
            orch_cancelled
        }
    }

    /// Returns all registered native OS background notifications (`notify_user_os: true`).
    #[must_use]
    pub fn os_notifications(&self) -> Vec<OsNotificationRecord> {
        lock_unpoisoned(&self.os_notifications).clone()
    }
}
