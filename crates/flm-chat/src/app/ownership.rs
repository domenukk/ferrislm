#![forbid(unsafe_code)]
//! Hierarchical task ownership re-exports and chat-scoped tool stream helpers (`L75.B.2`, `L75.C.1`, `L75.D.1`).

use std::{collections::VecDeque, sync::Arc, time::Instant};

#[cfg(not(target_arch = "wasm32"))]
pub use flm_agent::ownership::spawn_managed;
use flm_agent::{
    CancelActor, CancellationToken, ToolCtx, ToolError, ToolName, ToolOutcome, ToolRegistry,
    ToolStreamEvent, Visibility, with_tool_ctx,
};
pub use flm_agent::{
    DEFAULT_TOOL_STREAM_CAPACITY, MAX_TOOL_STREAM_BUFFER_BYTES, MAX_TOOL_STREAM_FRAME_BYTES,
    MAX_TOOL_STREAM_RETAINED_EVENTS, ToolStreamGovernor,
    ownership::{
        AsyncTaskKind, OWNED_TASK_ID_PREFIX, OwnedTask, SUBPROCESS_TERM_GRACE, TaskOwnershipTree,
        reap_process_group_graceful, reap_process_group_handle, spawn_background_owned,
        spawn_detached,
    },
};
use tokio::sync::mpsc;

use crate::{events::ChatEvent, types::ToolCallId};

fn coalesce_ready_stream_burst(
    first: ToolStreamEvent,
    stream_rx: &mut mpsc::Receiver<ToolStreamEvent>,
) -> (ToolStreamEvent, Option<ToolStreamEvent>) {
    match first {
        ToolStreamEvent::Stdout {
            mut line,
            timestamp_ms,
        } => {
            let mut leftover = None;
            while line.len() < MAX_TOOL_STREAM_FRAME_BYTES {
                let Ok(next_ev) = stream_rx.try_recv() else {
                    break;
                };
                match next_ev {
                    ToolStreamEvent::Stdout {
                        line: next_line, ..
                    } => {
                        line.push('\n');
                        line.push_str(&next_line);
                    }
                    other => {
                        leftover = Some(other);
                        break;
                    }
                }
            }
            (ToolStreamEvent::Stdout { line, timestamp_ms }, leftover)
        }
        ToolStreamEvent::Stderr {
            mut line,
            timestamp_ms,
        } => {
            let mut leftover = None;
            while line.len() < MAX_TOOL_STREAM_FRAME_BYTES {
                let Ok(next_ev) = stream_rx.try_recv() else {
                    break;
                };
                match next_ev {
                    ToolStreamEvent::Stderr {
                        line: next_line, ..
                    } => {
                        line.push('\n');
                        line.push_str(&next_line);
                    }
                    other => {
                        leftover = Some(other);
                        break;
                    }
                }
            }
            (ToolStreamEvent::Stderr { line, timestamp_ms }, leftover)
        }
        other @ ToolStreamEvent::Progress { .. } => (other, None),
    }
}

struct GovernedStreamForwarder<'a> {
    stream_rx: &'a mut mpsc::Receiver<ToolStreamEvent>,
    governor: &'a mut ToolStreamGovernor,
    retained: &'a mut VecDeque<(usize, ChatEvent)>,
    call_id: &'a ToolCallId,
    seq: &'a mut u64,
    visibility: Visibility,
    stream_tx: &'a mpsc::Sender<ChatEvent>,
}

async fn forward_governed_stream_event(ev: ToolStreamEvent, ctx: &mut GovernedStreamForwarder<'_>) {
    let mut next_ev = Some(ev);
    while let Some(current) = next_ev {
        let (coalesced, leftover) = coalesce_ready_stream_burst(current, ctx.stream_rx);
        next_ev = leftover;
        let clamped = ctx.governor.clamp_event(coalesced);
        let frame_bytes = clamped.text().len();
        let chat_ev = ChatEvent::ToolStream {
            call_id: ctx.call_id.clone(),
            seq: *ctx.seq,
            event: clamped,
            visibility: ctx.visibility,
        };
        *ctx.seq = ctx.seq.saturating_add(1);
        if ctx.stream_tx.capacity() > 0 {
            if let Err(err) = ctx.stream_tx.send(chat_ev.clone()).await {
                tracing::trace!("stream_tx closed while forwarding tool stream frame: {err}");
            }
        } else if let Err(err) = ctx.stream_tx.try_send(chat_ev.clone()) {
            tracing::trace!("stream_tx congested; dropping live frame from UI pipe: {err}");
        }
        ctx.governor
            .push_bounded(ctx.retained, frame_bytes, chat_ev);
    }
}

async fn drain_ready_stream_events(ctx: &mut GovernedStreamForwarder<'_>) {
    while let Ok(ev) = ctx.stream_rx.try_recv() {
        forward_governed_stream_event(ev, ctx).await;
    }
}

fn build_scoped_tool_ctx(
    tools: &ToolRegistry,
    call_id: &ToolCallId,
    cancel_token: CancellationToken,
) -> (ToolCtx, mpsc::Receiver<ToolStreamEvent>) {
    let workspace = tools.workspace_context().map_or_else(
        || {
            let ctx = match flm_agent::WorkspaceContext::new(std::env::temp_dir()) {
                Ok(w) => w,
                Err(err) => {
                    tracing::debug!(error = %err, "WorkspaceContext::new(temp_dir) failed; using default");
                    flm_agent::WorkspaceContext::default()
                }
            };
            Arc::new(ctx)
        },
        |shared| Arc::new(shared.snapshot()),
    );
    let (tool_ctx, stream_rx) = ToolCtx::with_channel(cancel_token, workspace);
    let mut tool_ctx = tool_ctx
        .with_run_id(tools.execution_context().run_id.clone())
        .with_tool_call_id(call_id.as_str())
        .with_optional_surrogate_vault(tools.active_surrogate_vault());
    if let Some(sink) = tools.execution_context().terminal_sink() {
        tool_ctx = tool_ctx.with_terminal_sink(sink);
    }
    (tool_ctx, stream_rx)
}

async fn execute_authorized_or_hardened(
    tools: &ToolRegistry,
    tool_name: &ToolName,
    args: &serde_json::Value,
    call_id: &ToolCallId,
) -> Result<serde_json::Value, ToolError> {
    let can_use_hardened = tools.is_tool_enabled(tool_name.as_str())
        && tools.get(tool_name).is_some_and(|tool| {
            !tools.policy().deny.contains(&tool.permission())
                && tools.policy().get_override(tool_name) != Some(flm_agent::Decision::Deny)
        });
    if !can_use_hardened {
        return tools.dispatch_authorized(tool_name, args).await;
    }
    let parsed_call = flm_agent::ParsedToolCall {
        id: call_id.clone(),
        index: 0,
        name: tool_name.as_str().to_owned(),
        arguments_raw: args.to_string(),
        arguments: args.clone(),
        was_repaired: false,
    };
    let hardened = flm_agent::execute_single_hardened(
        tools,
        &parsed_call,
        flm_agent::Decision::Approve,
        Some(tools.observation_store().scope()),
    )
    .await;
    if hardened.is_error {
        let parsed_err = match serde_json::from_str::<serde_json::Value>(&hardened.output) {
            Ok(v) => v
                .get("error")
                .and_then(|e| e.get("message"))
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned),
            Err(err) => {
                tracing::trace!(error = %err, "tool error output is plain text rather than JSON");
                None
            }
        };
        let message = parsed_err.unwrap_or(hardened.output);
        Err(ToolError::ExecutionFailed {
            name: tool_name.clone(),
            message,
        })
    } else {
        let val = serde_json::from_str::<serde_json::Value>(&hardened.output)
            .unwrap_or(serde_json::Value::String(hardened.output));
        Ok(val)
    }
}

fn build_dispatch_outcome(
    raw_res: Result<serde_json::Value, ToolError>,
    emitted_stream_events: &[ChatEvent],
    cancelled: bool,
    elapsed_ms: u64,
) -> ToolOutcome {
    if !cancelled {
        return ToolOutcome::from_tool_result(raw_res);
    }
    let partial = match &raw_res {
        Ok(v) => v
            .get("partial")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .to_owned(),
        Err(err) => {
            tracing::warn!(error = %err, "subagent turn failed; salvaging partial streamed text");
            emitted_stream_events
                .iter()
                .filter_map(|ev| match ev {
                    ChatEvent::ToolStream { event, .. } => Some(event.text()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("\n")
        }
    };
    ToolOutcome::CancelledByUser {
        partial,
        elapsed_ms,
        by: CancelActor::User,
    }
}

/// Executes an authorized tool invocation inside a scoped [`ToolCtx`] governed by `cancel_token`.
///
/// Forwards live [`flm_agent::ToolStreamEvent`]s as [`ChatEvent::ToolStream`] frames onto `stream_tx`
/// before returning the final [`ToolOutcome`] (`L75.B.1`, `L75.B.2`, `L75.C.1`, `L81.F`).
pub async fn dispatch_tool_with_token(
    tools: &ToolRegistry,
    tool_name: &ToolName,
    args: &serde_json::Value,
    call_id: &ToolCallId,
    stream_tx: &mpsc::Sender<ChatEvent>,
    parent_token: &CancellationToken,
) -> (ToolOutcome, Vec<ChatEvent>, bool) {
    let start_t = Instant::now();
    let cancel_token = parent_token.child_token();
    let (tool_ctx, mut stream_rx) = build_scoped_tool_ctx(tools, call_id, cancel_token.clone());
    let visibility = Visibility::for_tool(tool_name.as_str());
    let mut dispatch_fut = with_tool_ctx(
        tool_ctx,
        execute_authorized_or_hardened(tools, tool_name, args, call_id),
    );
    let mut seq: u64 = 0;
    let mut cancelled = false;
    let mut governor = ToolStreamGovernor::default();
    let mut retained_stream_events: VecDeque<(usize, ChatEvent)> = VecDeque::new();

    let raw_res = loop {
        tokio::select! {
            biased;
            maybe_ev = stream_rx.recv() => {
                if let Some(ev) = maybe_ev {
                    let mut fwd = GovernedStreamForwarder {
                        stream_rx: &mut stream_rx,
                        governor: &mut governor,
                        retained: &mut retained_stream_events,
                        call_id,
                        seq: &mut seq,
                        visibility,
                        stream_tx,
                    };
                    forward_governed_stream_event(ev, &mut fwd).await;
                }
            }
            () = parent_token.cancelled(), if !cancelled => {
                cancelled = true;
                cancel_token.cancel();
                let mut fwd = GovernedStreamForwarder {
                    stream_rx: &mut stream_rx,
                    governor: &mut governor,
                    retained: &mut retained_stream_events,
                    call_id,
                    seq: &mut seq,
                    visibility,
                    stream_tx,
                };
                drain_ready_stream_events(&mut fwd).await;
                break Err(ToolError::ExecutionFailed {
                    name: tool_name.clone(),
                    message: String::new(),
                });
            }
            res = &mut dispatch_fut => {
                let mut fwd = GovernedStreamForwarder {
                    stream_rx: &mut stream_rx,
                    governor: &mut governor,
                    retained: &mut retained_stream_events,
                    call_id,
                    seq: &mut seq,
                    visibility,
                    stream_tx,
                };
                drain_ready_stream_events(&mut fwd).await;
                break res;
            }
        }
    };

    let emitted_stream_events: Vec<ChatEvent> = retained_stream_events
        .into_iter()
        .map(|(_, ev)| ev)
        .collect();
    let millis = start_t.elapsed().as_millis();
    let elapsed_ms = match u64::try_from(millis.min(u128::from(u64::MAX))).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u64::MAX,
    };
    let outcome = build_dispatch_outcome(raw_res, &emitted_stream_events, cancelled, elapsed_ms);

    (outcome, emitted_stream_events, cancelled)
}

/// Formats a [`ToolOutcome`] into `(ok, preview_text)` for [`ChatEvent::ToolResult`] (`L75.B.2`).
#[must_use]
pub fn format_tool_outcome_preview(tool_name: &ToolName, outcome: &ToolOutcome) -> (bool, String) {
    let (ok, raw_preview) = match outcome {
        ToolOutcome::Succeeded(serde_json::Value::String(s)) => (true, s.clone()),
        ToolOutcome::Succeeded(val) => match serde_json::to_string(val) {
            Ok(s) => (true, s),
            Err(err) => {
                tracing::warn!("failed serializing tool return value to JSON: {err}");
                (true, val.to_string())
            }
        },
        ToolOutcome::CancelledByUser {
            partial,
            elapsed_ms,
            by,
        } => (
            false,
            ToolOutcome::render_cancelled_observation(
                tool_name.as_str(),
                partial,
                *elapsed_ms,
                *by,
            ),
        ),
        ToolOutcome::Err(err) => (false, err.to_string()),
    };
    if raw_preview.len() > flm_agent::TOOL_RESULT_MAX_BYTES
        && !raw_preview.contains("\n[truncated ")
    {
        let fitted = flm_agent::tools::model_view::fit_tool_output(
            &raw_preview,
            flm_agent::TOOL_RESULT_MAX_BYTES,
        );
        let (truncated, _, _) =
            flm_agent::truncate_tool_result(&fitted, flm_agent::TOOL_RESULT_MAX_BYTES);
        (ok, truncated)
    } else {
        (ok, raw_preview)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_coalesce_ready_stream_burst_preserves_stream_variants_and_blank_lines() {
        let (tx, mut rx) = mpsc::channel(16);
        let first = ToolStreamEvent::Stdout {
            line: "first".to_owned(),
            timestamp_ms: 10,
        };
        tx.send(ToolStreamEvent::Stdout {
            line: String::new(),
            timestamp_ms: 11,
        })
        .await
        .expect("send blank stdout");
        tx.send(ToolStreamEvent::Stdout {
            line: "third".to_owned(),
            timestamp_ms: 12,
        })
        .await
        .expect("send third stdout");
        tx.send(ToolStreamEvent::Stderr {
            line: "err_a".to_owned(),
            timestamp_ms: 13,
        })
        .await
        .expect("send first stderr");
        tx.send(ToolStreamEvent::Stderr {
            line: String::new(),
            timestamp_ms: 14,
        })
        .await
        .expect("send blank stderr");
        tx.send(ToolStreamEvent::Stderr {
            line: "err_b".to_owned(),
            timestamp_ms: 15,
        })
        .await
        .expect("send second stderr");
        tx.send(ToolStreamEvent::Progress {
            message: "50%".to_owned(),
            timestamp_ms: 16,
        })
        .await
        .expect("send progress");

        let (chat_tx, mut chat_rx) = mpsc::channel(16);
        let mut governor = ToolStreamGovernor::default();
        let mut retained = VecDeque::new();
        let call_id = ToolCallId::new("call_test");
        let mut seq = 0;
        let mut fwd = GovernedStreamForwarder {
            stream_rx: &mut rx,
            governor: &mut governor,
            retained: &mut retained,
            call_id: &call_id,
            seq: &mut seq,
            visibility: Visibility::for_tool("bash"),
            stream_tx: &chat_tx,
        };
        forward_governed_stream_event(first, &mut fwd).await;

        assert_eq!(retained.len(), 3);
        let ev0 = chat_rx.recv().await.expect("stdout frame");
        let ev1 = chat_rx.recv().await.expect("stderr frame");
        let ev2 = chat_rx.recv().await.expect("progress frame");

        assert!(matches!(
            ev0,
            ChatEvent::ToolStream {
                seq: 0,
                event: ToolStreamEvent::Stdout { ref line, .. },
                ..
            } if line == "first\n\nthird"
        ));
        assert!(matches!(
            ev1,
            ChatEvent::ToolStream {
                seq: 1,
                event: ToolStreamEvent::Stderr { ref line, .. },
                ..
            } if line == "err_a\n\nerr_b"
        ));
        assert!(matches!(
            ev2,
            ChatEvent::ToolStream {
                seq: 2,
                event: ToolStreamEvent::Progress { ref message, .. },
                ..
            } if message == "50%"
        ));
    }
}
