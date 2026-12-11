//! Submodule `runner_tail` extracted from `runner.rs` (`L113.B`).

pub(super) use super::*;

/// Spawns `req` on the Tokio runtime and returns the receiving end of its event stream.
///
/// Request resolution errors are surfaced as a final [`ScriptRunEvent::Denied`] carrying the
/// error text so that the stream always terminates with a typed event.
#[must_use]
pub fn spawn_script_run(app: ChatApp, req: RunScriptRequest) -> mpsc::Receiver<ScriptRunEvent> {
    let (tx, rx) = mpsc::channel(SCRIPT_EVENT_CHANNEL_CAPACITY);
    crate::ownership::spawn_background_owned(
        None,
        crate::ownership::AsyncTaskKind::Subprocess,
        async move {
            if let Err(err) = run_script_into(&app, req, &tx).await {
                emit(
                    &tx,
                    ScriptRunEvent::Denied {
                        reason: err.to_string(),
                    },
                )
                .await;
            }
        },
    );
    rx
}

pub(super) fn append_tail(buf: &mut String, line: &str) {
    buf.push_str(line);
    buf.push('\n');
    if buf.len() > RUN_SUMMARY_TAIL_MAX_BYTES {
        let mut cut = buf.len() - RUN_SUMMARY_TAIL_MAX_BYTES;
        while cut < buf.len() && !buf.is_char_boundary(cut) {
            cut += 1;
        }
        buf.drain(..cut);
    }
}

/// Drains a script event stream into a [`ScriptRunSummary`].
pub async fn collect_run_summary(mut rx: mpsc::Receiver<ScriptRunEvent>) -> ScriptRunSummary {
    let mut summary = ScriptRunSummary {
        started_at_ms: now_unix_ms(),
        duration_ms: 0,
        outcome: ScriptRunOutcome::Failed {
            reason: "run ended without an exit status".to_owned(),
        },
        stdout_tail: String::new(),
        stderr_tail: String::new(),
    };
    let mut was_cancelled = false;
    while let Some(event) = rx.recv().await {
        match event {
            ScriptRunEvent::Started { started_at_ms, .. } => summary.started_at_ms = started_at_ms,
            ScriptRunEvent::Stdout { line } => append_tail(&mut summary.stdout_tail, &line),
            ScriptRunEvent::Stderr { line } => {
                if line == SCRIPT_CANCELLED_STDERR_LINE {
                    was_cancelled = true;
                }
                append_tail(&mut summary.stderr_tail, &line);
            }
            ScriptRunEvent::ReturnValue { value_json } => {
                append_tail(&mut summary.stdout_tail, &value_json);
            }
            ScriptRunEvent::Exited { code, duration_ms } => {
                summary.duration_ms = duration_ms;
                summary.outcome = if was_cancelled {
                    ScriptRunOutcome::Failed {
                        reason: SCRIPT_CANCELLED_OUTCOME_REASON.to_owned(),
                    }
                } else {
                    ScriptRunOutcome::Exited { code }
                };
            }
            ScriptRunEvent::Denied { reason } => {
                summary.outcome = ScriptRunOutcome::Denied { reason };
            }
            ScriptRunEvent::Unavailable { reason, .. } => {
                summary.outcome = ScriptRunOutcome::Unavailable { reason };
            }
        }
    }
    summary
}
