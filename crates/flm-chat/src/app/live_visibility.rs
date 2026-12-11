#![forbid(unsafe_code)]
//! Total Live Visibility Tree in [`flm_agent::AgentActivitySnapshot`] (`L73.D.2`).
//!
//! Bridges [`flm_agent::AsyncExecutionContext::refresh_activity_snapshot`] with [`crate::ChatApp`]'s
//! durable scheduled-script ledger (`TABLE_SCHEDULED_TIMERS`) and orchestrator timers so any
//! caller inspecting [`ChatApp::activity_snapshot`] sees:
//! 1. **Running Tools & Python Scripts** (`TaskSummary` with `script_description`, `cwd`,
//!    `active_nested_tool`, `ram_used_bytes`, `ram_budget_class`, and `child_subagent_runs`).
//! 2. **Running Subagents** (`SubagentRunSummary` with `parent_task_id`, `model_id`, `state`,
//!    `step_index`, `tokens_generated`, `last_tool_call`, and `live_delta_preview`).
//! 3. **Scheduled Tasks & Cron Jobs** (`TimerSummary` with `schedule_spec`, `payload_kind`,
//!    `description`, `next_fire_at_unix_ms`, `last_fired_at_unix_ms`, `iterations_remaining`,
//!    `enabled`, and `os_alarm_registered`).

use std::sync::Arc;

use flm_agent::{
    AgentActivitySnapshot, DurableTimerState, ScheduledPayload, SubagentRunSummary, TaskSummary,
    TimerId, TimerSummary,
};

use crate::{
    ChatApp,
    ledger_store::RedbDurableLedgerStore,
    scripts::{ScheduleSpec, ScheduledScriptRecord, ScheduledTaskState, now_unix_ms},
};

const PAYLOAD_KIND_PYTHON_SCRIPT: &str = "PythonScript";
const PAYLOAD_KIND_PROMPT: &str = "Prompt";
const STATE_ARMED: &str = "armed";
const STATE_FIRED: &str = "fired";
const STATE_DISARMED: &str = "disarmed";

fn synthesize_timer_id(raw_id: &str, fallback_seq: u64) -> TimerId {
    match TimerId::parse(raw_id) {
        Ok(parsed) => return parsed,
        Err(err) => {
            tracing::trace!(error = %err, raw_id, "raw timer id is not canonical TimerId; synthesizing deterministic id");
        }
    }
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in raw_id.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    if hash == 0 {
        TimerId::from_seq(fallback_seq.max(1))
    } else {
        TimerId::from_seq(hash)
    }
}

fn schedule_spec_to_display(spec: &ScheduleSpec) -> (Option<String>, String) {
    match spec {
        ScheduleSpec::DelaySeconds { seconds } => (None, format!("in {seconds}s")),
        ScheduleSpec::Cron { expr } => (Some(expr.clone()), format!("cron: {expr}")),
    }
}

fn scheduled_record_to_timer_summary(
    record: &ScheduledScriptRecord,
    fallback_seq: u64,
    wheel_enabled: Option<bool>,
) -> TimerSummary {
    let timer_id = synthesize_timer_id(&record.task.task_id, fallback_seq);
    let (state_str, is_armed, last_fired_ms) = match &record.task.state {
        ScheduledTaskState::Armed => (STATE_ARMED.to_owned(), true, None),
        ScheduledTaskState::Fired { fired_at_ms } => {
            (STATE_FIRED.to_owned(), false, Some(*fired_at_ms))
        }
        ScheduledTaskState::Disarmed { .. } => (STATE_DISARMED.to_owned(), false, None),
    };
    let (cron_expr, spec_str) = schedule_spec_to_display(&record.task.spec);
    let enabled = wheel_enabled.unwrap_or(is_armed);
    TimerSummary {
        timer_id,
        owner_run_id: record.timer.owner_run_id.clone(),
        prompt: record.task.label.clone(),
        state: state_str,
        fire_at_unix_ms: record.task.fire_at_unix_ms,
        repeat_interval_ms: record.timer.repeat_interval_ms,
        cron_expr,
        schedule_spec: Some(spec_str),
        payload_kind: PAYLOAD_KIND_PYTHON_SCRIPT.to_owned(),
        description: record.task.label.clone(),
        next_fire_at_unix_ms: record.task.fire_at_unix_ms,
        last_fired_at_unix_ms: last_fired_ms.or_else(|| {
            record
                .task
                .last_run
                .as_ref()
                .map(|summary| summary.started_at_ms)
        }),
        iterations_remaining: None,
        enabled,
        os_alarm_registered: is_armed && enabled,
    }
}

fn enrich_task_summaries(
    tasks: &mut [TaskSummary],
    ctx: &flm_agent::AsyncExecutionContext,
    subagents: &[SubagentRunSummary],
) {
    let raw_records = ctx.runtime.list_tasks();
    for task in tasks {
        if let Some(rec) = raw_records.iter().find(|r| r.task_id == task.task_id)
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(&rec.args_json)
        {
            if let Some(desc) = val
                .get("description")
                .or_else(|| val.get("script_description"))
                .and_then(serde_json::Value::as_str)
            {
                task.script_description = Some(desc.to_owned());
            }
            if task.cwd.is_none()
                && let Some(cwd_str) = val.get("cwd").and_then(serde_json::Value::as_str)
            {
                task.cwd = Some(cwd_str.to_owned());
            }
        }
        task.child_subagent_runs = subagents
            .iter()
            .filter(|sub| sub.parent_task_id == Some(task.task_id))
            .cloned()
            .collect();
    }
}

impl ChatApp {
    fn merge_orchestrator_timers(
        &self,
        ctx: &flm_agent::AsyncExecutionContext,
        timers: &mut Vec<TimerSummary>,
    ) {
        let orch_timers = self
            .inner
            .runtime_persistence
            .durable_orchestrator
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .list_timers();
        for (idx, rec) in orch_timers.into_iter().enumerate() {
            let tid = synthesize_timer_id(&rec.timer_id, (idx as u64).saturating_add(1));
            if timers.iter().any(|existing| existing.timer_id == tid) {
                continue;
            }
            let is_armed = rec.state == DurableTimerState::Armed;
            let enabled = ctx
                .timer_wheel
                .is_scheduled_task_enabled(&rec.timer_id)
                .unwrap_or(is_armed);
            let payload_kind = match rec.payload() {
                ScheduledPayload::PythonScript { .. }
                | ScheduledPayload::WorkspaceScript { .. } => PAYLOAD_KIND_PYTHON_SCRIPT,
                ScheduledPayload::AgentWakeupPrompt { .. } => PAYLOAD_KIND_PROMPT,
            };
            let state_str = match rec.state {
                DurableTimerState::Armed => STATE_ARMED,
                DurableTimerState::Fired { .. } => STATE_FIRED,
                DurableTimerState::Disarmed { .. } => STATE_DISARMED,
            };
            timers.push(TimerSummary {
                timer_id: tid,
                owner_run_id: rec.owner_run_id.clone(),
                prompt: rec.prompt.clone(),
                state: state_str.to_owned(),
                fire_at_unix_ms: rec.fire_at_unix_ms,
                repeat_interval_ms: rec.repeat_interval_ms,
                cron_expr: None,
                schedule_spec: rec.repeat_interval_ms.map(|ms| format!("every {ms}ms")),
                payload_kind: payload_kind.to_owned(),
                description: rec.prompt,
                next_fire_at_unix_ms: rec.fire_at_unix_ms,
                last_fired_at_unix_ms: match rec.state {
                    DurableTimerState::Fired { fired_at_ms } => Some(fired_at_ms),
                    _ => None,
                },
                iterations_remaining: None,
                enabled,
                os_alarm_registered: is_armed && enabled,
            });
        }
    }

    fn merge_ledger_scheduled_scripts(
        &self,
        ctx: &flm_agent::AsyncExecutionContext,
        timers: &mut Vec<TimerSummary>,
    ) {
        match RedbDurableLedgerStore::open_in_dir(self.store_dir()) {
            Ok(ledger) => match ledger.load_scheduled_scripts() {
                Ok(records) => {
                    for (idx, record) in records.values().enumerate() {
                        let tid = synthesize_timer_id(
                            &record.task.task_id,
                            (idx as u64).saturating_add(100),
                        );
                        let wheel_enabled = ctx
                            .timer_wheel
                            .is_scheduled_task_enabled(&record.task.task_id)
                            .or_else(|| ctx.timer_wheel.is_scheduled_task_enabled(tid.as_str()));
                        if let Some(existing) = timers.iter_mut().find(|t| t.timer_id == tid) {
                            if let Some(en) = wheel_enabled {
                                existing.enabled = en;
                            }
                            continue;
                        }
                        timers.push(scheduled_record_to_timer_summary(
                            record,
                            (idx as u64).saturating_add(100),
                            wheel_enabled,
                        ));
                    }
                }
                Err(err) => {
                    tracing::debug!(error = %err, "failed loading scheduled scripts for activity snapshot");
                }
            },
            Err(err) => {
                tracing::debug!(error = %err, "durable ledger store unavailable for activity snapshot");
            }
        }
    }

    /// Returns the latest unified [`AgentActivitySnapshot`] across active tools, Python scripts,
    /// child subagents, and scheduled timers (`L73.D.2`).
    #[must_use]
    pub fn activity_snapshot(&self) -> Arc<AgentActivitySnapshot> {
        self.refresh_activity_snapshot_at(now_unix_ms())
    }

    /// Recomputes and atomically publishes the unified [`AgentActivitySnapshot`] at the current
    /// wall-clock timestamp (`L73.D.2`).
    #[must_use]
    pub fn refresh_activity_snapshot(&self) -> Arc<AgentActivitySnapshot> {
        self.refresh_activity_snapshot_at(now_unix_ms())
    }

    /// Recomputes and atomically publishes the unified [`AgentActivitySnapshot`] at `now_ms` (`L73.D.2`).
    #[must_use]
    pub fn refresh_activity_snapshot_at(&self, now_ms: u64) -> Arc<AgentActivitySnapshot> {
        let tools_reg = self.tools();
        let ctx = tools_reg.execution_context();
        let base = ctx.refresh_activity_snapshot(now_ms);

        let subagents: Vec<SubagentRunSummary> = base.subagents.iter().cloned().collect();
        let mut tasks: Vec<TaskSummary> = base.tasks.iter().cloned().collect();
        enrich_task_summaries(&mut tasks, ctx, &subagents);

        let mut timers: Vec<TimerSummary> = base.timers.iter().cloned().collect();
        self.merge_orchestrator_timers(ctx, &mut timers);
        self.merge_ledger_scheduled_scripts(ctx, &mut timers);

        let merged = Arc::new(AgentActivitySnapshot {
            sequence: base.sequence.wrapping_add(1),
            captured_at_ms: now_ms,
            tasks: Arc::from(tasks),
            subagents: Arc::from(subagents),
            timers: Arc::from(timers),
            goals: Arc::clone(&base.goals),
            open_questions: Arc::clone(&base.open_questions),
            pending_intents: Arc::clone(&base.pending_intents),
            parked: base.parked.clone(),
        });
        ctx.activity_snapshot_swap().store(Arc::clone(&merged));
        merged
    }
}
