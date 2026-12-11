//! Durable scheduler that fires workspace scripts from persisted timers.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicU64, Ordering},
    },
};

use flm_agent::{
    AgentInbox, AgentInboxMessage,
    durable::{DurableOrchestrator, DurableTimerRecord, DurableTimerState, TimerCancelCondition},
    tools::CronSchedule,
};
pub use heartbeat::parse_stage0_wakeup_output;

use super::{
    RunScriptRequest, SCHEDULED_SCRIPTS_LEDGER_FILE, SCHEDULED_SCRIPTS_OWNER_RUN_ID,
    SCHEDULED_TASK_ID_PREFIX, ScheduleScriptRequest, ScheduleSpec, ScheduledScriptRecord,
    ScheduledScriptTask, ScheduledTaskState, ScriptRunOutcome, ScriptRunSummary,
    TOOL_NAME_RUN_SCRIPT, collect_run_summary, spawn_script_run,
};
use crate::{ChatApp, ChatError, ledger_store::RedbDurableLedgerStore};

const MS_PER_SECOND: u64 = 1_000;
const PAUSED_BY_USER_REASON: &str = "Paused by user";

static SCHEDULED_SCRIPTS_LEDGER_EPOCH: AtomicU64 = AtomicU64::new(1);

/// Persistent scheduler for workspace scripts backed by [`DurableOrchestrator`] and [`RedbDurableLedgerStore`] (`TABLE_SCHEDULED_TIMERS`).
#[derive(Clone)]
pub struct ScriptScheduler {
    inbox: AgentInbox,
    ledger_path: PathBuf,
    redb_ledger: RedbDurableLedgerStore,
    records: Arc<Mutex<BTreeMap<String, ScheduledScriptRecord>>>,
    observed_epoch: Arc<AtomicU64>,
    last_heartbeat_ms: Arc<Mutex<Option<u64>>>,
}

impl std::fmt::Debug for ScriptScheduler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScriptScheduler")
            .field("ledger_path", &self.ledger_path)
            .finish_non_exhaustive()
    }
}

fn lock_ignoring_poison<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn timer_state_to_task_state(state: &DurableTimerState) -> ScheduledTaskState {
    match state {
        DurableTimerState::Armed => ScheduledTaskState::Armed,
        DurableTimerState::Fired { fired_at_ms } => ScheduledTaskState::Fired {
            fired_at_ms: *fired_at_ms,
        },
        DurableTimerState::Disarmed { reason } => ScheduledTaskState::Disarmed {
            reason: reason.clone(),
        },
    }
}

fn first_fire_at(spec: &ScheduleSpec, now_ms: u64) -> Result<u64, ChatError> {
    match spec {
        ScheduleSpec::DelaySeconds { seconds } => {
            Ok(now_ms.saturating_add(seconds.saturating_mul(MS_PER_SECOND)))
        }
        ScheduleSpec::Cron { expr } => {
            let cron = CronSchedule::parse(expr).map_err(|reason| ChatError::InvalidArgument {
                reason: format!("invalid cron expression '{expr}': {reason}"),
            })?;
            cron.next_fire_after_unix_ms(now_ms)
                .ok_or_else(|| ChatError::InvalidArgument {
                    reason: format!("cron expression '{expr}' has no future fire time"),
                })
        }
    }
}

fn next_fire_after(spec: &ScheduleSpec, now_ms: u64) -> Option<u64> {
    match spec {
        ScheduleSpec::DelaySeconds { .. } => None,
        ScheduleSpec::Cron { expr } => match CronSchedule::parse(expr) {
            Ok(cron) => cron.next_fire_after_unix_ms(now_ms),
            Err(reason) => {
                tracing::error!(%expr, %reason, "persisted cron expression no longer parses");
                None
            }
        },
    }
}

fn render_run_output(summary: &ScriptRunSummary) -> String {
    let mut out = String::new();
    if !summary.stdout_tail.is_empty() {
        out.push_str("[stdout]\n");
        out.push_str(&summary.stdout_tail);
    }
    if !summary.stderr_tail.is_empty() {
        out.push_str("[stderr]\n");
        out.push_str(&summary.stderr_tail);
    }
    match &summary.outcome {
        ScriptRunOutcome::Exited { code } => {
            out.push_str("[exit] ");
            out.push_str(&code.to_string());
            out.push('\n');
        }
        ScriptRunOutcome::Denied { reason } => {
            out.push_str("[denied] ");
            out.push_str(reason);
            out.push('\n');
        }
        ScriptRunOutcome::Unavailable { reason } => {
            out.push_str("[unavailable] ");
            out.push_str(reason);
            out.push('\n');
        }
        ScriptRunOutcome::Failed { reason } => {
            out.push_str("[failed] ");
            out.push_str(reason);
            out.push('\n');
        }
    }
    out
}

impl ScriptScheduler {
    /// Opens the scheduler at `store_dir`, loading `TABLE_SCHEDULED_TIMERS` from `trajectories.redb`,
    /// absorbing any legacy [`crate::scripts::LEGACY_SCHEDULED_SCRIPTS_FILENAME`], and re-arms persisted timers inside a fresh [`DurableOrchestrator`].
    ///
    /// # Errors
    /// Returns [`ChatError::Io`] when the ledger cannot be read and [`ChatError::Serialization`]
    /// when it is malformed.
    pub fn open(store_dir: &Path) -> Result<Self, ChatError> {
        let redb_ledger = RedbDurableLedgerStore::open_in_dir(store_dir)?;
        let ledger_path = store_dir.join(SCHEDULED_SCRIPTS_LEDGER_FILE);
        let legacy_path = store_dir.join(super::LEGACY_SCHEDULED_SCRIPTS_FILENAME);
        let mut records = redb_ledger.load_scheduled_scripts()?;
        if legacy_path.is_file() {
            let raw = std::fs::read_to_string(&legacy_path)?;
            let legacy: BTreeMap<String, ScheduledScriptRecord> = serde_json::from_str(&raw)?;
            let mut absorbed = false;
            for (k, v) in legacy {
                if let std::collections::btree_map::Entry::Vacant(entry) = records.entry(k) {
                    entry.insert(v);
                    absorbed = true;
                }
            }
            if absorbed {
                redb_ledger.save_scheduled_scripts(&records)?;
            }
            std::fs::remove_file(&legacy_path)?;
        }

        let mut orchestrator = DurableOrchestrator::new();
        for record in records.values() {
            orchestrator.schedule_timer(record.timer.clone());
        }
        let inbox = AgentInbox::new(Arc::new(Mutex::new(orchestrator)));
        let epoch = SCHEDULED_SCRIPTS_LEDGER_EPOCH.load(Ordering::Acquire);
        Ok(Self {
            inbox,
            ledger_path,
            redb_ledger,
            records: Arc::new(Mutex::new(records)),
            observed_epoch: Arc::new(AtomicU64::new(epoch)),
            last_heartbeat_ms: Arc::new(Mutex::new(None)),
        })
    }

    /// Signals all open [`ScriptScheduler`] instances to reload `TABLE_SCHEDULED_SCRIPTS` from `redb`
    /// on their next read or mutation (e.g. after `.flmstate` import or external ledger edits).
    pub fn bump_ledger_epoch() {
        let _prev = SCHEDULED_SCRIPTS_LEDGER_EPOCH.fetch_add(1, Ordering::AcqRel);
    }

    /// Reloads all persisted script tasks from `redb`, replacing in-memory cache and re-syncing
    /// the internal orchestrator.
    ///
    /// # Errors
    /// Returns [`ChatError`] if `redb` cannot be read.
    pub fn reload_from_ledger(&self) -> Result<(), ChatError> {
        let fresh = self.redb_ledger.load_scheduled_scripts()?;
        let mut orch = lock_ignoring_poison(self.orchestrator());
        let mut snap = orch.export_ledger_snapshot();
        snap.scheduled_timers.clear();
        for record in fresh.values() {
            snap.scheduled_timers
                .insert(record.timer.timer_id.clone(), record.timer.clone());
        }
        orch.restore_ledger_snapshot(snap);
        drop(orch);
        *lock_ignoring_poison(&self.records) = fresh;
        self.observed_epoch.store(
            SCHEDULED_SCRIPTS_LEDGER_EPOCH.load(Ordering::Acquire),
            Ordering::Release,
        );
        Ok(())
    }

    fn sync_if_ledger_epoch_changed(&self) {
        let current = SCHEDULED_SCRIPTS_LEDGER_EPOCH.load(Ordering::Acquire);
        if self.observed_epoch.load(Ordering::Acquire) != current
            && let Err(err) = self.reload_from_ledger()
        {
            tracing::warn!(error = %err, "failed reloading ScriptScheduler after ledger epoch change");
        }
    }

    /// Returns the [`AgentInbox`] that receives `TimerFired` and run completion messages.
    #[must_use]
    pub const fn inbox(&self) -> &AgentInbox {
        &self.inbox
    }

    /// Returns the shared [`DurableOrchestrator`] mirroring every scheduled timer.
    #[must_use]
    pub const fn orchestrator(&self) -> &Arc<Mutex<DurableOrchestrator>> {
        self.inbox.orchestrator()
    }

    /// Returns the [`RedbDurableLedgerStore`] backing this scheduler (`L72.D.1`).
    #[must_use]
    pub const fn ledger_store(&self) -> &RedbDurableLedgerStore {
        &self.redb_ledger
    }

    fn persist_locked(
        &self,
        records: &BTreeMap<String, ScheduledScriptRecord>,
    ) -> Result<(), ChatError> {
        self.redb_ledger.save_scheduled_scripts(records)?;
        Ok(())
    }

    fn write_timer(&self, timer: &DurableTimerRecord) {
        lock_ignoring_poison(self.orchestrator()).schedule_timer(timer.clone());
    }

    /// Schedules `req` and persists it so it survives a restart.
    ///
    /// # Errors
    /// Returns [`ChatError::InvalidArgument`] for an invalid cron expression or empty label and
    /// [`ChatError::Io`] / [`ChatError::Serialization`] when the ledger cannot be written.
    pub fn schedule(
        &self,
        req: ScheduleScriptRequest,
        now_ms: u64,
    ) -> Result<ScheduledScriptTask, ChatError> {
        self.sync_if_ledger_epoch_changed();
        let label = req.label.trim();
        if label.is_empty() {
            return Err(ChatError::InvalidArgument {
                reason: "scheduled task label cannot be empty".to_owned(),
            });
        }
        let fire_at_unix_ms = first_fire_at(&req.spec, now_ms)?;
        let task_id = format!(
            "{SCHEDULED_TASK_ID_PREFIX}{}",
            uuid::Uuid::new_v4().simple()
        );
        let is_bundled =
            req.script.root_id == "bundle" || req.script.rel_path.starts_with("bundle://");
        if let flm_agent::ios_appstore_policy::IosAppStoreOutcome::IgnoredWithSyslog {
            syslog_message,
        } = flm_agent::ios_appstore_policy::check_background_automation_or_ignore(
            flm_agent::HostCapabilities::detect().target_family,
            is_bundled,
            true,
            flm_agent::ios_appstore_policy::IOS_RESTRICTED_FEATURES_ENABLED,
        ) {
            return Ok(ScheduledScriptTask {
                task_id,
                label: label.to_owned(),
                script: req.script,
                spec: req.spec,
                fire_at_unix_ms,
                state: ScheduledTaskState::Disarmed {
                    reason: syslog_message,
                },
                created_at_ms: now_ms,
                fired_count: 0,
                last_run: None,
            });
        }
        let ws_payload = flm_agent::ScheduledPayload::WorkspaceScript {
            request: flm_agent::ScheduledWorkspaceScriptRequest {
                root_id: req.script.root_id.clone(),
                rel_path: req.script.rel_path.clone(),
                runner: match req.script.runner {
                    super::ScriptRunner::EmbeddedPython => "embedded_python".to_owned(),
                    super::ScriptRunner::SystemPython => "system_python".to_owned(),
                    super::ScriptRunner::SystemShell => "system_shell".to_owned(),
                },
                args: req.script.args.clone(),
                inline_code: None,
            },
        };
        let timer = DurableTimerRecord {
            timer_id: task_id.clone(),
            owner_run_id: SCHEDULED_SCRIPTS_OWNER_RUN_ID.to_owned(),
            fire_at_unix_ms,
            repeat_interval_ms: None,
            prompt: ws_payload.to_wire_prompt(),
            cancel_condition: TimerCancelCondition::Never,
            notify_user_os: false,
            state: DurableTimerState::Armed,
        };
        let task = ScheduledScriptTask {
            task_id: task_id.clone(),
            label: label.to_owned(),
            script: req.script,
            spec: req.spec,
            fire_at_unix_ms,
            state: ScheduledTaskState::Armed,
            created_at_ms: now_ms,
            fired_count: 0,
            last_run: None,
        };
        let record = ScheduledScriptRecord {
            task: task.clone(),
            timer,
        };

        self.write_timer(&record.timer);
        let mut records = lock_ignoring_poison(&self.records);
        records.insert(task_id, record);
        let persist_res = self.persist_locked(&records);
        drop(records);
        persist_res?;
        Ok(task)
    }

    /// Lists every scheduled task, synchronizing lifecycle state from the orchestrator.
    #[must_use]
    pub fn list(&self) -> Vec<ScheduledScriptTask> {
        self.sync_if_ledger_epoch_changed();
        let orch_timers: BTreeMap<String, DurableTimerRecord> =
            lock_ignoring_poison(self.orchestrator())
                .list_timers()
                .into_iter()
                .map(|t| (t.timer_id.clone(), t))
                .collect();
        let mut records = lock_ignoring_poison(&self.records);
        for (id, record) in records.iter_mut() {
            if let Some(orch_timer) = orch_timers.get(id) {
                record.timer.state = orch_timer.state.clone();
                record.task.state = timer_state_to_task_state(&orch_timer.state);
            }
        }
        records.values().map(|r| r.task.clone()).collect()
    }

    /// Returns the task with `task_id`, if it exists.
    #[must_use]
    pub fn get(&self, task_id: &str) -> Option<ScheduledScriptTask> {
        self.sync_if_ledger_epoch_changed();
        lock_ignoring_poison(&self.records)
            .get(task_id)
            .map(|r| r.task.clone())
    }

    /// Returns the earliest fire time among armed tasks, or `None` when nothing is armed.
    #[must_use]
    pub fn next_due_at_ms(&self) -> Option<u64> {
        self.list()
            .into_iter()
            .filter(|task| matches!(task.state, ScheduledTaskState::Armed))
            .map(|task| task.fire_at_unix_ms)
            .min()
    }

    /// Pauses (`enabled = false`) or resumes (`enabled = true`) a scheduled script task in-place
    /// without losing `task_id`, `fired_count`, or `last_run`.
    ///
    /// # Errors
    /// Returns [`ChatError::InvalidArgument`] for an unknown task id or invalid cron spec, and
    /// ledger write errors.
    pub fn set_enabled(
        &self,
        task_id: &str,
        enabled: bool,
        now_ms: u64,
    ) -> Result<bool, ChatError> {
        self.sync_if_ledger_epoch_changed();
        let mut records = lock_ignoring_poison(&self.records);
        let Some(record) = records.get_mut(task_id) else {
            return Err(ChatError::InvalidArgument {
                reason: format!("unknown scheduled task '{task_id}'"),
            });
        };
        if enabled {
            if record.task.fire_at_unix_ms <= now_ms {
                let next_ms = first_fire_at(&record.task.spec, now_ms)?;
                record.task.fire_at_unix_ms = next_ms;
                record.timer.fire_at_unix_ms = next_ms;
            }
            record.timer.state = DurableTimerState::Armed;
            record.task.state = ScheduledTaskState::Armed;
            self.write_timer(&record.timer);
        } else {
            let _cancelled =
                lock_ignoring_poison(self.orchestrator()).cancel_task_or_timer(task_id, now_ms);
            let reason = PAUSED_BY_USER_REASON.to_owned();
            record.timer.state = DurableTimerState::Disarmed {
                reason: reason.clone(),
            };
            record.task.state = ScheduledTaskState::Disarmed { reason };
            self.write_timer(&record.timer);
        }
        let persist_res = self.persist_locked(&records);
        drop(records);
        persist_res?;
        Ok(true)
    }

    /// Cancels an armed task; returns `false` when it was not armed.
    ///
    /// # Errors
    /// Returns [`ChatError::InvalidArgument`] for an unknown task id and ledger write errors.
    pub fn cancel(&self, task_id: &str, now_ms: u64) -> Result<bool, ChatError> {
        self.sync_if_ledger_epoch_changed();
        let mut records = lock_ignoring_poison(&self.records);
        let Some(record) = records.get_mut(task_id) else {
            return Err(ChatError::InvalidArgument {
                reason: format!("unknown scheduled task '{task_id}'"),
            });
        };
        let is_cancelled =
            lock_ignoring_poison(self.orchestrator()).cancel_task_or_timer(task_id, now_ms);
        let persist_res = if is_cancelled {
            let reason = format!("Cancelled by user at {now_ms}");
            record.timer.state = DurableTimerState::Disarmed {
                reason: reason.clone(),
            };
            record.task.state = ScheduledTaskState::Disarmed { reason };
            self.persist_locked(&records)
        } else {
            Ok(())
        };
        drop(records);
        persist_res?;
        Ok(is_cancelled)
    }

    /// Removes a task from the ledger entirely (armed tasks are disarmed first).
    ///
    /// # Errors
    /// Returns [`ChatError::InvalidArgument`] for an unknown task id and ledger write errors.
    pub fn remove(&self, task_id: &str, now_ms: u64) -> Result<ScheduledScriptTask, ChatError> {
        self.sync_if_ledger_epoch_changed();
        let mut records = lock_ignoring_poison(&self.records);
        let Some(record) = records.remove(task_id) else {
            return Err(ChatError::InvalidArgument {
                reason: format!("unknown scheduled task '{task_id}'"),
            });
        };
        let disarmed =
            lock_ignoring_poison(self.orchestrator()).cancel_task_or_timer(task_id, now_ms);
        tracing::debug!(task_id, disarmed, "removed scheduled script task");
        let persist_res = self.persist_locked(&records);
        drop(records);
        persist_res?;
        Ok(record.task)
    }

    /// Returns the scripts of every armed task whose fire time has passed and transitions them
    /// to fired (one-shot) or re-armed (cron), delivering `TimerFired` into the inbox.
    ///
    /// # Errors
    /// Returns ledger write errors.
    pub fn fire_due(&self, now_ms: u64) -> Result<Vec<(String, RunScriptRequest)>, ChatError> {
        self.sync_if_ledger_epoch_changed();
        let mut due = Vec::new();
        let mut records = lock_ignoring_poison(&self.records);
        let mut changed = false;
        for record in records.values_mut() {
            let armed_in_orch = lock_ignoring_poison(self.orchestrator())
                .list_timers()
                .into_iter()
                .any(|t| t.timer_id == record.task.task_id && t.state == DurableTimerState::Armed);
            if !armed_in_orch || now_ms < record.timer.fire_at_unix_ms {
                continue;
            }
            let scheduled_at_ms = record.timer.fire_at_unix_ms;
            record.task.fired_count = record.task.fired_count.saturating_add(1);
            let parsed_timer_id = flm_agent::TimerId::parse(&record.timer.timer_id)
                .unwrap_or_else(|err| {
                    tracing::debug!(timer_id = %record.timer.timer_id, error = %err, "Synthesizing TimerId from fired_count");
                    flm_agent::TimerId::from_seq(u64::from(record.task.fired_count))
                });
            self.inbox.deliver(
                SCHEDULED_SCRIPTS_OWNER_RUN_ID,
                AgentInboxMessage::TimerFired {
                    timer_id: parsed_timer_id,
                    prompt: record.task.label.clone(),
                    scheduled_at_ms,
                    fired_at_ms: now_ms,
                    overdue_by_ms: now_ms.saturating_sub(scheduled_at_ms),
                },
                now_ms,
            );
            if let Some(next) = next_fire_after(&record.task.spec, now_ms) {
                record.timer.fire_at_unix_ms = next;
                record.task.fire_at_unix_ms = next;
                record.timer.state = DurableTimerState::Armed;
                record.task.state = ScheduledTaskState::Armed;
            } else {
                record.timer.state = DurableTimerState::Fired {
                    fired_at_ms: now_ms,
                };
                record.task.state = ScheduledTaskState::Fired {
                    fired_at_ms: now_ms,
                };
            }
            self.write_timer(&record.timer);
            due.push((record.task.task_id.clone(), record.task.script.clone()));
            changed = true;
        }
        let persist_res = if changed {
            self.persist_locked(&records)
        } else {
            Ok(())
        };
        drop(records);
        persist_res?;
        Ok(due)
    }

    /// Stores `summary` as the last run of `task_id` and delivers the outcome into the inbox.
    ///
    /// # Errors
    /// Returns [`ChatError::InvalidArgument`] for an unknown task id and ledger write errors.
    pub fn record_run(
        &self,
        task_id: &str,
        summary: ScriptRunSummary,
        now_ms: u64,
    ) -> Result<(), ChatError> {
        let mut records = lock_ignoring_poison(&self.records);
        let Some(record) = records.get_mut(task_id) else {
            return Err(ChatError::InvalidArgument {
                reason: format!("unknown scheduled task '{task_id}'"),
            });
        };
        let is_error = !matches!(
            summary.outcome,
            ScriptRunOutcome::Exited {
                code: super::EXIT_CODE_SUCCESS
            }
        );
        let parsed_task_id = flm_agent::AsyncTaskId::parse(task_id).unwrap_or_else(|err| {
            tracing::debug!(task_id, error = %err, "Synthesizing AsyncTaskId from fired_count");
            flm_agent::AsyncTaskId::from_seq(u64::from(record.task.fired_count))
        });
        self.inbox.deliver(
            SCHEDULED_SCRIPTS_OWNER_RUN_ID,
            AgentInboxMessage::AsyncToolCompleted {
                task_id: parsed_task_id,
                tool_name: TOOL_NAME_RUN_SCRIPT.to_owned(),
                duration_ms: summary.duration_ms,
                is_error,
                output_text: render_run_output(&summary),
            },
            now_ms,
        );
        record.task.last_run = Some(summary);
        let persist_res = self.persist_locked(&records);
        drop(records);
        persist_res
    }

    /// Runs the script of `task_id` immediately through the regular runner, increments `fired_count`,
    /// mirrors completion into `app.agent_inbox()`, and records the result.
    ///
    /// # Errors
    /// Returns [`ChatError::InvalidArgument`] for an unknown task id and ledger write errors.
    pub async fn run_now(
        &self,
        app: &ChatApp,
        task_id: &str,
    ) -> Result<ScriptRunSummary, ChatError> {
        self.sync_if_ledger_epoch_changed();
        let Some(task) = self.get(task_id) else {
            return Err(ChatError::InvalidArgument {
                reason: format!("unknown scheduled task '{task_id}'"),
            });
        };
        let started_ms = super::now_unix_ms();
        let new_fired_count = {
            let mut records = lock_ignoring_poison(&self.records);
            if let Some(rec) = records.get_mut(task_id) {
                rec.task.fired_count = rec.task.fired_count.saturating_add(1);
                let cnt = rec.task.fired_count;
                let persist_res = self.persist_locked(&records);
                drop(records);
                persist_res?;
                cnt
            } else {
                1
            }
        };
        let parsed_timer_id = flm_agent::TimerId::parse(task_id).unwrap_or_else(|err| {
            tracing::debug!(task_id, error = %err, "Synthesizing TimerId for run_now inbox notice");
            flm_agent::TimerId::from_seq(u64::from(new_fired_count))
        });
        let fired_msg = AgentInboxMessage::TimerFired {
            timer_id: parsed_timer_id,
            prompt: task.label.clone(),
            scheduled_at_ms: started_ms,
            fired_at_ms: started_ms,
            overdue_by_ms: 0,
        };
        let _self_msg = self.inbox.deliver(
            SCHEDULED_SCRIPTS_OWNER_RUN_ID,
            fired_msg.clone(),
            started_ms,
        );
        if !std::ptr::eq(&raw const self.inbox, app.agent_inbox()) {
            let _app_msg =
                app.agent_inbox()
                    .deliver(SCHEDULED_SCRIPTS_OWNER_RUN_ID, fired_msg, started_ms);
        }
        let rx = spawn_script_run(app.clone(), task.script);
        let summary = collect_run_summary(rx).await;
        let finished_ms = super::now_unix_ms();
        self.record_run(task_id, summary.clone(), finished_ms)?;
        self.mirror_run_completion_to_app_inbox(
            app,
            task_id,
            &summary,
            new_fired_count,
            finished_ms,
        );
        Ok(summary)
    }

    fn mirror_run_completion_to_app_inbox(
        &self,
        app: &ChatApp,
        task_id: &str,
        summary: &ScriptRunSummary,
        fired_count: u32,
        now_ms: u64,
    ) {
        if std::ptr::eq(&raw const self.inbox, app.agent_inbox()) {
            return;
        }
        let is_error = !matches!(
            summary.outcome,
            ScriptRunOutcome::Exited {
                code: super::EXIT_CODE_SUCCESS
            }
        );
        let parsed_task_id = flm_agent::AsyncTaskId::parse(task_id).unwrap_or_else(|err| {
            tracing::debug!(task_id, error = %err, "Synthesizing AsyncTaskId for app inbox mirror");
            flm_agent::AsyncTaskId::from_seq(u64::from(fired_count.max(1)))
        });
        let _msg_id = app.agent_inbox().deliver(
            SCHEDULED_SCRIPTS_OWNER_RUN_ID,
            AgentInboxMessage::AsyncToolCompleted {
                task_id: parsed_task_id,
                tool_name: TOOL_NAME_RUN_SCRIPT.to_owned(),
                duration_ms: summary.duration_ms,
                is_error,
                output_text: render_run_output(summary),
            },
            now_ms,
        );
    }

    /// Fires every due task at `now_ms`, runs each script to completion, and records the results.
    ///
    /// Also evaluates the two-stage `HEARTBEAT.md` proactive loop when `[heartbeat].enabled` is `true` (`L138.B.1`).
    ///
    /// # Errors
    /// Returns ledger write errors.
    pub async fn tick(&self, app: &ChatApp, now_ms: u64) -> Result<Vec<String>, ChatError> {
        let due = self.fire_due(now_ms)?;
        let mut fired = Vec::with_capacity(due.len());
        for (task_id, script) in due {
            let task_snapshot = self.get(&task_id);
            if !std::ptr::eq(&raw const self.inbox, app.agent_inbox())
                && let Some(ref task) = task_snapshot
            {
                let parsed_timer_id = flm_agent::TimerId::parse(&task_id).unwrap_or_else(|err| {
                    tracing::debug!(task_id = %task_id, error = %err, "Synthesizing TimerId for app inbox mirror");
                    flm_agent::TimerId::from_seq(u64::from(task.fired_count.max(1)))
                });
                let _app_timer_msg = app.agent_inbox().deliver(
                    SCHEDULED_SCRIPTS_OWNER_RUN_ID,
                    AgentInboxMessage::TimerFired {
                        timer_id: parsed_timer_id,
                        prompt: task.label.clone(),
                        scheduled_at_ms: now_ms,
                        fired_at_ms: now_ms,
                        overdue_by_ms: 0,
                    },
                    now_ms,
                );
            }
            let rx = spawn_script_run(app.clone(), script);
            let mut summary = collect_run_summary(rx).await;
            if summary.outcome
                == (ScriptRunOutcome::Exited {
                    code: super::EXIT_CODE_SUCCESS,
                })
            {
                let (action, _, reason) = parse_stage0_wakeup_output(&summary.stdout_tail);
                if action == flm_config::HeartbeatAction::Wake {
                    let wake_reason =
                        reason.unwrap_or_else(|| summary.stdout_tail.trim().to_owned());
                    let wake_prompt = format!("[Scheduled Python Wakeup: {task_id}] {wake_reason}");
                    if let Err(err) = app
                        .execute_scheduled_wakeup_prompt(
                            flm_config::DEFAULT_HEARTBEAT_TARGET_CONVERSATION_ID,
                            &task_id,
                            wake_prompt,
                            now_ms,
                        )
                        .await
                    {
                        tracing::warn!(
                            task_id = %task_id,
                            error = %err,
                            "Scheduled Python wakeup agent generation failed"
                        );
                        summary.outcome = ScriptRunOutcome::Failed {
                            reason: err.clone(),
                        };
                        if !summary.stderr_tail.is_empty() && !summary.stderr_tail.ends_with('\n') {
                            summary.stderr_tail.push('\n');
                        }
                        summary.stderr_tail.push_str(&err);
                    }
                }
            }
            let completed_ms = super::now_unix_ms();
            let fired_cnt = task_snapshot.as_ref().map_or(1, |t| t.fired_count.max(1));
            if let Err(err) = self.record_run(&task_id, summary.clone(), completed_ms) {
                tracing::warn!(
                    task_id = %task_id,
                    error = %err,
                    "Failed recording scheduled script run; continuing remaining due tasks"
                );
            }
            self.mirror_run_completion_to_app_inbox(
                app,
                &task_id,
                &summary,
                fired_cnt,
                completed_ms,
            );
            fired.push(task_id);
        }
        let hb_res = if app.config_snapshot().heartbeat.enabled
            || app.inner().config.agent_config.heartbeat.enabled
        {
            Some(
                self.evaluate_heartbeat_if_due_for_app(app, app.store_dir(), now_ms)
                    .await,
            )
        } else {
            None
        };
        app.release_post_batch_resources();
        if let Some(res) = hb_res {
            let hb_outcome = res?;
            if hb_outcome.escalated_to_inbox {
                fired.push(HEARTBEAT_INBOX_SUBJECT.to_owned());
            }
        }
        Ok(fired)
    }

    /// Executes Stage 0A (`Monty` Python gatekeeper script) directly (`0` LLM calls) (`L138.B.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if the Python gatekeeper fails or exceeds the 2 MiB RAM ceiling.
    pub async fn run_stage0_python(
        script_source: &str,
        workspace_root: Option<&Path>,
    ) -> Result<HeartbeatStage0Output, ChatError> {
        run_stage0_python_gatekeeper(script_source, workspace_root).await
    }

    /// Executes Stage 0B (`ModelTierSlot::Tiny` checklist triage, `max_tokens = 64`, `0` main-model calls) (`L138.B.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if `SmartTierScheduler` admission or `Tiny` backend generation fails.
    pub async fn run_stage0_tiny(
        checklist_markdown: &str,
        tiny_backend: Option<&dyn flm_agent::InferenceBackend>,
    ) -> Result<HeartbeatStage0Output, ChatError> {
        run_stage0_tiny_checklist(checklist_markdown, tiny_backend).await
    }
}

mod heartbeat;
use heartbeat::{
    HEARTBEAT_INBOX_SUBJECT, HeartbeatStage0Output, run_stage0_python_gatekeeper,
    run_stage0_tiny_checklist,
};
