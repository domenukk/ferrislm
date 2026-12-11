#![forbid(unsafe_code)]
//! FFI entrypoints for Live Visibility (`AgentActivitySnapshot`) and Instant User Cancel, Stop,
//! Pause, & Unregister Controls (`L73.D.2`, `L73.D.3`).

use flm_agent::{AsyncTaskId, SubagentRunId, TimerId};
use flm_chat::{
    ChatError,
    scripts::{SCHEDULED_TASK_ID_PREFIX, ScriptScheduler, now_unix_ms},
};

use crate::{api::scripts::scheduler_for, state::get_app};

const LEGACY_FABRICATED_SCRIPT_TIMER_PREFIX: &str = "tmr_sst_";

fn normalize_scheduled_control_id(raw: &str) -> String {
    if let Some(rest) = raw.strip_prefix(LEGACY_FABRICATED_SCRIPT_TIMER_PREFIX) {
        format!("{SCHEDULED_TASK_ID_PREFIX}{rest}")
    } else {
        raw.to_owned()
    }
}

fn parse_async_task_id(raw: &str) -> Result<AsyncTaskId, ChatError> {
    AsyncTaskId::parse(raw).map_err(|reason| ChatError::InvalidArgument {
        reason: format!("invalid task_id '{raw}': {reason}"),
    })
}

fn parse_subagent_run_id(raw: &str) -> Result<SubagentRunId, ChatError> {
    SubagentRunId::parse(raw).map_err(|reason| ChatError::InvalidArgument {
        reason: format!("invalid subagent run_id '{raw}': {reason}"),
    })
}

fn parse_timer_id(raw: &str) -> Result<TimerId, ChatError> {
    TimerId::parse(raw).map_err(|reason| ChatError::InvalidArgument {
        reason: format!("invalid timer_id '{raw}': {reason}"),
    })
}

/// Returns the live unified [`flm_agent::AgentActivitySnapshot`] serialized as JSON (`L73.D.2`).
///
/// # Errors
/// Returns [`ChatError`] if the global [`flm_chat::ChatApp`] is not initialized or serialization fails.
pub fn activity_snapshot_json() -> Result<String, ChatError> {
    let app = get_app()?;
    let snap = app.activity_snapshot();
    serde_json::to_string(&*snap).map_err(ChatError::from)
}

/// Stops a running background tool or Python script (`task_id`), killing any associated OS
/// process group and cascading cancellation to all child subagents (`L73.D.3`).
///
/// # Errors
/// Returns [`ChatError`] if `task_id` is invalid or [`flm_chat::ChatApp`] is not initialized.
pub fn cancel_task(task_id: String) -> Result<bool, ChatError> {
    let app = get_app()?;
    let parsed = parse_async_task_id(&task_id)?;
    drop(task_id);
    app.cancel_task(parsed)
}

/// Stops all currently running background tasks and their child subagents (`L73.D.3`).
///
/// # Errors
/// Returns [`ChatError`] if [`flm_chat::ChatApp`] is not initialized.
pub fn cancel_all_tasks() -> Result<usize, ChatError> {
    let app = get_app()?;
    app.cancel_all_tasks()
}

/// Stops a single child subagent run (`run_id`) (`L73.D.3`).
///
/// # Errors
/// Returns [`ChatError`] if `run_id` is invalid or [`flm_chat::ChatApp`] is not initialized.
pub fn cancel_subagent(run_id: String) -> Result<bool, ChatError> {
    let app = get_app()?;
    let parsed = parse_subagent_run_id(&run_id)?;
    drop(run_id);
    app.cancel_subagent(parsed)
}

/// Stops all currently active child subagent runs (`L73.D.3`).
///
/// # Errors
/// Returns [`ChatError`] if [`flm_chat::ChatApp`] is not initialized.
pub fn cancel_all_subagents() -> Result<usize, ChatError> {
    let app = get_app()?;
    app.cancel_all_subagents()
}

/// Disarms and deletes a scheduled task (`timer_id` — supports both `sst_*` scripts and `tmr_*` agent timers) (`L73.D.3`).
///
/// # Errors
/// Returns [`ChatError`] if `timer_id` is invalid or [`flm_chat::ChatApp`] is not initialized.
pub fn unregister_scheduled_task(timer_id: String) -> Result<bool, ChatError> {
    let app = get_app()?;
    let normalized = normalize_scheduled_control_id(&timer_id);
    drop(timer_id);
    let now_ms = now_unix_ms();
    if normalized.starts_with(SCHEDULED_TASK_ID_PREFIX) {
        let scheduler = scheduler_for(&app)?;
        let removed_script = if scheduler.get(&normalized).is_some() {
            let _removed = scheduler.remove(&normalized, now_ms)?;
            true
        } else {
            false
        };
        let removed_orch = app
            .remove_orchestrator_timer_and_persist(&normalized, now_ms)?
            .is_some();
        let _snap = app.activity_snapshot();
        return Ok(removed_script || removed_orch);
    }
    let parsed = parse_timer_id(&normalized)?;
    let removed_app = app.unregister_scheduled_task(parsed)?;
    let removed_orch = app
        .remove_orchestrator_timer_and_persist(&normalized, now_ms)?
        .is_some();
    ScriptScheduler::bump_ledger_epoch();
    Ok(removed_app || removed_orch)
}

/// Pauses (`enabled = false`) or resumes (`enabled = true`) a scheduled task (`sst_*` or `tmr_*`) (`L73.D.3`).
///
/// # Errors
/// Returns [`ChatError`] if `timer_id` is invalid or [`flm_chat::ChatApp`] is not initialized.
pub fn set_scheduled_task_enabled(timer_id: String, enabled: bool) -> Result<bool, ChatError> {
    let app = get_app()?;
    let normalized = normalize_scheduled_control_id(&timer_id);
    drop(timer_id);
    let now_ms = now_unix_ms();
    if normalized.starts_with(SCHEDULED_TASK_ID_PREFIX) {
        let scheduler = scheduler_for(&app)?;
        let updated = scheduler.set_enabled(&normalized, enabled, now_ms)?;
        let _orch_updated =
            app.set_orchestrator_timer_enabled_and_persist(&normalized, enabled, now_ms)?;
        let _snap = app.activity_snapshot();
        return Ok(updated);
    }
    let parsed = parse_timer_id(&normalized)?;
    let updated_app = app.set_scheduled_task_enabled(parsed, enabled)?;
    let updated_orch =
        app.set_orchestrator_timer_enabled_and_persist(&normalized, enabled, now_ms)?;
    ScriptScheduler::bump_ledger_epoch();
    Ok(updated_app || updated_orch)
}

/// Unregisters and deletes all scheduled tasks and cron jobs (`sst_*` and `tmr_*`) (`L73.D.3`).
///
/// # Errors
/// Returns [`ChatError`] if [`flm_chat::ChatApp`] is not initialized.
pub fn unregister_all_scheduled_tasks() -> Result<usize, ChatError> {
    let app = get_app()?;
    let now_ms = now_unix_ms();
    let scheduler = scheduler_for(&app)?;
    let script_ids: Vec<String> = scheduler.list().into_iter().map(|t| t.task_id).collect();
    let mut removed_scripts = 0usize;
    for task_id in script_ids {
        if scheduler.get(&task_id).is_some() {
            let _removed = scheduler.remove(&task_id, now_ms)?;
            let _orch = app.remove_orchestrator_timer_and_persist(&task_id, now_ms)?;
            removed_scripts = removed_scripts.saturating_add(1);
        }
    }
    let removed_timers = app.unregister_all_scheduled_tasks()?;
    app.persist_durable_orchestrator()?;
    ScriptScheduler::bump_ledger_epoch();
    Ok(removed_scripts.saturating_add(removed_timers))
}
