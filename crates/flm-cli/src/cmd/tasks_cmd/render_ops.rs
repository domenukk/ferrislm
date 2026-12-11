//! Rendering, `LogRingBuffer` tailing, cancellation, wait, and open-question answer helpers for `flm tasks` (`L72.E.2`, `L72.E.6`).

#![forbid(unsafe_code)]

use std::time::Duration;

use flm_agent::{
    AsyncHandle, QuestionId, TimerId,
    delivery_guard::AsyncExecutionContext,
    durable::DurableAsyncTaskState,
    tools::schedule::{LogWindow, UnixTimestampMs},
};
use flm_common::{Error, Result};

use super::{DEFAULT_LOG_FOLLOW_CHUNK_BYTES, DEFAULT_LOG_FOLLOW_POLL_MS};

pub(super) const KIND_SCHEDULED_SCRIPT: &str = "scheduled_script";
const KIND_SUBAGENT: &str = "subagent";
const KIND_TIMER: &str = "timer";
const KIND_TASK: &str = "task";

#[derive(Debug, serde::Serialize)]
pub(super) struct TaskUnregisterReportJson<'a> {
    pub(super) id: &'a str,
    pub(super) unregistered: bool,
}

#[derive(Debug, serde::Serialize)]
pub(super) struct TaskCancelReportJson<'a> {
    pub(super) id: &'a str,
    pub(super) cancelled: bool,
    pub(super) kind: &'static str,
}

#[derive(Debug, serde::Serialize)]
pub(super) struct TasksTickReportJson<'a> {
    pub(super) fired_count: usize,
    pub(super) fired_task_ids: &'a [String],
}

#[derive(Debug, serde::Serialize)]
pub(super) struct TaskEnabledReportJson<'a> {
    pub(super) id: &'a str,
    pub(super) enabled: bool,
}

#[derive(Debug, serde::Serialize)]
pub(super) struct TaskDisabledReportJson<'a> {
    pub(super) id: &'a str,
    pub(super) disabled: bool,
}

#[derive(Debug, serde::Serialize)]
struct TaskLogsReportJson<'a> {
    id: &'a str,
    follow: bool,
    initial_offset: u64,
    next_byte_offset: u64,
    total_bytes_written: u64,
    output: &'a str,
}

#[derive(Debug, serde::Serialize)]
struct TaskWaitReportJson<'a> {
    waited_ids: &'a [String],
    all_settled: bool,
}

#[derive(Debug, serde::Serialize)]
struct TaskAnswerReportJson<'a, M> {
    question_id: &'a str,
    answered: bool,
    skipped: bool,
    inbox_msg_id: &'a M,
}

pub(super) fn not_found_err(msg: impl Into<String>) -> Error {
    Error::Io(std::io::Error::new(
        std::io::ErrorKind::NotFound,
        msg.into(),
    ))
}

pub(super) fn render_list(ctx: &AsyncExecutionContext, json_output: bool) -> Result<String> {
    let snap = ctx.activity_snapshot();
    if json_output {
        return serde_json::to_string_pretty(&*snap).map_err(Error::Json);
    }

    let mut rows = Vec::with_capacity(16);
    rows.push(format!(
        "{:<22} {:<10} {:<12} {:<18} DETAILS",
        "ID", "KIND", "STATE", "NAME / ROLE"
    ));
    rows.push("-".repeat(84));

    for task in snap.tasks.iter() {
        rows.push(format!(
            "{:<22} {:<10} {:<12} {:<18} {}",
            task.task_id,
            task.kind,
            task.state,
            task.role.as_deref().unwrap_or("-"),
            task.headline
        ));
    }
    for sub in snap.subagents.iter() {
        rows.push(format!(
            "{:<22} {:<10} {:<12} {:<18} {} ({} B)",
            sub.run_id, "subagent", sub.status, sub.role, sub.model_tier, sub.total_log_bytes
        ));
    }
    for tmr in snap.timers.iter() {
        rows.push(format!(
            "{:<22} {:<10} {:<12} {:<18} fire_at={}ms",
            tmr.timer_id, "timer", tmr.state, tmr.prompt, tmr.fire_at_unix_ms
        ));
    }
    for goal in snap.goals.iter() {
        rows.push(format!(
            "{:<22} {:<10} {:<12} {:<18} iter={}/{}",
            goal.goal_id,
            "goal",
            goal.status,
            goal.statement,
            goal.iteration_count,
            goal.max_iterations
        ));
    }
    for qst in snap.open_questions.iter() {
        rows.push(format!(
            "{:<22} {:<10} {:<12} {:<18} options={}",
            qst.question_id,
            "question",
            "open",
            qst.question,
            qst.options.len()
        ));
    }
    if let Some(ref parked) = snap.parked {
        let handles_str: Vec<String> = parked
            .awaited_handles
            .iter()
            .map(ToString::to_string)
            .collect();
        rows.push(format!(
            "PARKED TURN: run={} policy={:?} awaiting=[{}]",
            parked.run_id,
            parked.wake_policy,
            handles_str.join(", ")
        ));
    }
    rows.push(String::new());
    Ok(rows.join("\n"))
}

pub(super) fn render_status(
    ctx: &AsyncExecutionContext,
    id: &str,
    json_output: bool,
) -> Result<String> {
    let snap = ctx.activity_snapshot();
    if let Some(sub) = snap.subagents.iter().find(|s| s.run_id.as_str() == id) {
        if json_output {
            return serde_json::to_string_pretty(sub).map_err(Error::Json);
        }
        return Ok(format!(
            "ID: {}\nKIND: subagent\nSTATE: {}\nROLE: {}\nMODEL: {}\nLOG_BYTES: {}\nTAIL: {}",
            sub.run_id, sub.status, sub.role, sub.model_tier, sub.total_log_bytes, sub.latest_tail
        ));
    }
    if let Some(task) = snap.tasks.iter().find(|t| t.task_id.as_str() == id) {
        if json_output {
            return serde_json::to_string_pretty(task).map_err(Error::Json);
        }
        return Ok(format!(
            "ID: {}\nKIND: {}\nSTATE: {}\nHEADLINE: {}",
            task.task_id, task.kind, task.state, task.headline
        ));
    }
    if let Some(tmr) = snap.timers.iter().find(|t| t.timer_id.as_str() == id) {
        if json_output {
            return serde_json::to_string_pretty(tmr).map_err(Error::Json);
        }
        return Ok(format!(
            "ID: {}\nKIND: timer\nSTATE: {}\nFIRE_AT_MS: {}\nPROMPT: {}",
            tmr.timer_id, tmr.state, tmr.fire_at_unix_ms, tmr.prompt
        ));
    }
    if let Some(qst) = snap
        .open_questions
        .iter()
        .find(|q| q.question_id.as_str() == id)
    {
        if json_output {
            return serde_json::to_string_pretty(qst).map_err(Error::Json);
        }
        return Ok(format!(
            "ID: {}\nKIND: question\nSTATE: open\nQUESTION: {}\nOPTIONS: {}",
            qst.question_id,
            qst.question,
            qst.options.join(", ")
        ));
    }
    if let Some(goal) = snap.goals.iter().find(|g| g.goal_id == id) {
        if json_output {
            return serde_json::to_string_pretty(goal).map_err(Error::Json);
        }
        return Ok(format!(
            "ID: {}\nKIND: goal\nSTATE: {}\nITERATIONS: {}/{}\nSTATEMENT: {}",
            goal.goal_id, goal.status, goal.iteration_count, goal.max_iterations, goal.statement
        ));
    }

    Err(not_found_err(format!("Task or handle '{id}' not found")))
}

pub(super) async fn render_logs(
    ctx: &AsyncExecutionContext,
    id: &str,
    follow: bool,
    initial_offset: u64,
    max_polls: usize,
    json_output: bool,
) -> Result<String> {
    let ring = ctx
        .runtime
        .task_log_ring(id)
        .map_err(|_unused| not_found_err(format!("LogRingBuffer for '{id}' not found")))?;

    let mut next_byte_offset = initial_offset;
    let mut accumulated = String::new();
    let mut polls = 0usize;

    loop {
        let window = LogWindow::byte_range(next_byte_offset, DEFAULT_LOG_FOLLOW_CHUNK_BYTES);
        let (chunk, total_written, _completeness) = ring.slice_window(window);
        if !chunk.is_empty() {
            accumulated.push_str(&chunk);
            next_byte_offset = total_written as u64;
        }

        polls = polls.saturating_add(1);
        if !follow {
            break;
        }

        let is_terminal = ctx.runtime.task_status(id).is_some_and(|rec| {
            matches!(
                rec.state,
                DurableAsyncTaskState::Completed { .. }
                    | DurableAsyncTaskState::Cancelled { .. }
                    | DurableAsyncTaskState::InterruptedByRestart { .. }
            )
        });

        if is_terminal && ring.total_bytes_written() <= next_byte_offset {
            break;
        }
        if max_polls > 0 && polls >= max_polls {
            break;
        }

        tokio::time::sleep(Duration::from_millis(DEFAULT_LOG_FOLLOW_POLL_MS)).await;
    }

    if json_output {
        let payload = TaskLogsReportJson {
            id,
            follow,
            initial_offset,
            next_byte_offset,
            total_bytes_written: ring.total_bytes_written(),
            output: &accumulated,
        };
        return serde_json::to_string_pretty(&payload).map_err(Error::Json);
    }

    Ok(accumulated)
}

pub(super) fn execute_cancel(
    ctx: &AsyncExecutionContext,
    id: &str,
    now_ms: u64,
    json_output: bool,
) -> Result<String> {
    if id.starts_with("sub_") {
        let stopped = ctx.subagent_supervisor.cancel(id);
        let task_cancelled = ctx.runtime.cancel_task(id, now_ms);
        if !stopped && !task_cancelled {
            return Err(not_found_err(format!("Subagent '{id}' not found")));
        }
        let snap = ctx.refresh_activity_snapshot(now_ms);
        tracing::trace!(
            active_tasks = snap.tasks.len(),
            "refreshed activity snapshot"
        );
        if json_output {
            return serde_json::to_string(&TaskCancelReportJson {
                id,
                cancelled: true,
                kind: KIND_SUBAGENT,
            })
            .map_err(Error::Json);
        }
        return Ok(format!("Cancelled subagent {id}"));
    }
    if id.starts_with("tmr_") {
        let tmr_id = TimerId::parse(id)
            .map_err(|err| not_found_err(format!("Invalid timer id '{id}': {err}")))?;
        let cancelled = ctx.timer_wheel.cancel_timer(tmr_id.as_str(), now_ms);
        if !cancelled {
            return Err(not_found_err(format!(
                "Timer '{id}' not found or already disarmed"
            )));
        }
        let snap = ctx.refresh_activity_snapshot(now_ms);
        tracing::trace!(
            active_tasks = snap.tasks.len(),
            "refreshed activity snapshot"
        );
        if json_output {
            return serde_json::to_string(&TaskCancelReportJson {
                id,
                cancelled: true,
                kind: KIND_TIMER,
            })
            .map_err(Error::Json);
        }
        return Ok(format!("Cancelled timer {id}"));
    }

    let cancelled = ctx.runtime.cancel_task(id, now_ms);
    if !cancelled {
        return Err(not_found_err(format!("Task '{id}' not found")));
    }
    let snap = ctx.refresh_activity_snapshot(now_ms);
    tracing::trace!(
        active_tasks = snap.tasks.len(),
        "refreshed activity snapshot"
    );
    if json_output {
        return serde_json::to_string(&TaskCancelReportJson {
            id,
            cancelled: true,
            kind: KIND_TASK,
        })
        .map_err(Error::Json);
    }
    Ok(format!("Cancelled task {id}"))
}

pub(super) async fn execute_wait(
    ctx: &AsyncExecutionContext,
    ids: &[String],
    timeout_ms: u64,
    json_output: bool,
) -> Result<String> {
    let now_ms = UnixTimestampMs::now().as_u64();
    for raw_id in ids {
        let handle = raw_id
            .parse::<AsyncHandle>()
            .map_err(|err| not_found_err(format!("Invalid or unknown handle '{raw_id}': {err}")))?;
        let exists = match handle {
            AsyncHandle::Task(tid) => ctx.runtime.task_status(tid.as_str()).is_some(),
            AsyncHandle::Subagent(sid) => {
                ctx.runtime.task_status(sid.as_str()).is_some()
                    || ctx
                        .subagent_supervisor
                        .status(sid.as_str(), now_ms)
                        .is_some()
            }
            AsyncHandle::Timer(tmid) => ctx
                .timer_wheel
                .list_timers()
                .iter()
                .any(|t| t.timer_id == tmid.as_str()),
            AsyncHandle::Question(qid) => ctx
                .activity_snapshot()
                .open_questions
                .iter()
                .any(|q| q.question_id == qid),
            AsyncHandle::Intent(iid) => ctx
                .activity_snapshot()
                .pending_intents
                .iter()
                .any(|i| i.intent_id == iid),
            AsyncHandle::Subscription(eid) => {
                ctx.subscription_engine.get_subscription(eid).is_some()
            }
        };
        if !exists {
            return Err(not_found_err(format!("Handle '{raw_id}' not found")));
        }
    }

    let deadline = tokio::time::Instant::now() + Duration::from_millis(timeout_ms);
    loop {
        let all_settled = ids.iter().all(|id| {
            ctx.runtime.task_status(id).is_some_and(|rec| {
                matches!(
                    rec.state,
                    DurableAsyncTaskState::Completed { .. }
                        | DurableAsyncTaskState::Cancelled { .. }
                        | DurableAsyncTaskState::InterruptedByRestart { .. }
                )
            })
        });
        if all_settled || tokio::time::Instant::now() >= deadline {
            if json_output {
                return serde_json::to_string(&TaskWaitReportJson {
                    waited_ids: ids,
                    all_settled,
                })
                .map_err(Error::Json);
            }
            return Ok(format!(
                "Wait completed for [{}] (all_settled={all_settled})",
                ids.join(", ")
            ));
        }
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
}

pub(super) fn execute_answer(
    ctx: &AsyncExecutionContext,
    question_id: &str,
    response: &str,
    skip: bool,
    now_ms: u64,
    json_output: bool,
) -> Result<String> {
    let qid = QuestionId::parse(question_id)
        .map_err(|err| not_found_err(format!("Invalid question ID '{question_id}': {err}")))?;
    let msg_id = ctx
        .answer_open_question(
            qid,
            if skip {
                Vec::new()
            } else {
                vec![response.to_owned()]
            },
            if skip {
                None
            } else {
                Some(response.to_owned())
            },
            skip,
            now_ms,
        )
        .map_err(not_found_err)?;

    if json_output {
        return serde_json::to_string(&TaskAnswerReportJson {
            question_id: qid.as_str(),
            answered: true,
            skipped: skip,
            inbox_msg_id: &msg_id,
        })
        .map_err(Error::Json);
    }
    Ok(format!(
        "Answered question {} (msg_id={msg_id})",
        qid.as_str()
    ))
}
