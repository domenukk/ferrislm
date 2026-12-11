// verification-level: V5
//! `L81.F` — Tool Stream Backpressure & Buffer Memory Governor
//! (`crates/flm-chat/src/ownership.rs`, `crates/flm-agent/src/tool_outcome.rs`).
//!
//! Verifies:
//! 1. `ToolStreamGovernor` clamps individual frames to `MAX_TOOL_STREAM_FRAME_BYTES` (`16 KiB`)
//!    and bounds the retained per-tool event ring to `MAX_TOOL_STREAM_BUFFER_BYTES` (`512 KiB`)
//!    and `MAX_TOOL_STREAM_RETAINED_EVENTS` (`DEFAULT_TOOL_STREAM_CAPACITY` = `256`).
//! 2. `dispatch_tool_with_token` streams a `100 MiB` (`104_857_600` bytes) stdout/stderr burst
//!    over `ToolCtx` with cooperative bounded `mpsc` backpressure while keeping the retained
//!    in-memory buffer strictly `<= MAX_TOOL_STREAM_BUFFER_BYTES` (`512 KiB`, well under `100 MB`).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::collections::VecDeque;

use flm_agent::{
    AsyncFunctionTool, CancellationToken, DEFAULT_TOOL_STREAM_CAPACITY,
    MAX_TOOL_STREAM_BUFFER_BYTES, MAX_TOOL_STREAM_FRAME_BYTES, MAX_TOOL_STREAM_RETAINED_EVENTS,
    Permission, Policy, ToolCallId, ToolError, ToolName, ToolOutcome, ToolRegistry, ToolSpec,
    ToolStreamEvent, ToolStreamGovernor, current_tool_ctx,
    execution_control::probe_process_rss_bytes,
};
use flm_chat::{ChatEvent, ownership::dispatch_tool_with_token};
use tokio::sync::mpsc;

const HUNDRED_MIB_BYTES: usize = 100 * 1024 * 1024;
const BURST_CHUNK_BYTES: usize = 64 * 1024;
const BURST_ITERATIONS: usize = HUNDRED_MIB_BYTES.div_euclid(BURST_CHUNK_BYTES);

#[test]
fn test_tool_stream_governor_bounds_hundred_megabyte_burst_under_half_megabyte() {
    assert_eq!(DEFAULT_TOOL_STREAM_CAPACITY, 256);
    assert_eq!(MAX_TOOL_STREAM_FRAME_BYTES, 16 * 1024);
    assert_eq!(MAX_TOOL_STREAM_BUFFER_BYTES, 512 * 1024);
    assert_eq!(MAX_TOOL_STREAM_RETAINED_EVENTS, 256);

    let mut governor = ToolStreamGovernor::default();
    let mut ring: VecDeque<(usize, ToolStreamEvent)> = VecDeque::new();
    let chunk = "x".repeat(BURST_CHUNK_BYTES);

    for _ in 0..BURST_ITERATIONS {
        let ev = ToolStreamEvent::stdout(chunk.clone());
        let clamped = governor.clamp_event(ev);
        let len = clamped.text().len();
        assert!(
            len <= MAX_TOOL_STREAM_FRAME_BYTES,
            "Single governed frame must be clamped to {MAX_TOOL_STREAM_FRAME_BYTES} bytes, got {len}"
        );
        governor.push_bounded(&mut ring, len, clamped);
        assert!(
            governor.retained_bytes() <= MAX_TOOL_STREAM_BUFFER_BYTES,
            "Retained buffer must never exceed {MAX_TOOL_STREAM_BUFFER_BYTES} bytes, got {}",
            governor.retained_bytes()
        );
        assert!(
            ring.len() <= MAX_TOOL_STREAM_RETAINED_EVENTS,
            "Retained frame count must never exceed {MAX_TOOL_STREAM_RETAINED_EVENTS}, got {}",
            ring.len()
        );
    }

    assert_eq!(governor.total_emitted_bytes(), HUNDRED_MIB_BYTES as u64);
    assert!(governor.retained_bytes() <= MAX_TOOL_STREAM_BUFFER_BYTES);
    assert!(governor.dropped_or_truncated_bytes() > 99 * 1024 * 1024);
    assert!(governor.evicted_frames() > 0);
}

#[tokio::test]
async fn test_dispatch_tool_with_token_backpressure_caps_memory_on_burst_stream() {
    let rss_before = probe_process_rss_bytes();

    let mut registry = ToolRegistry::new(Policy::permissive());
    let schema: serde_json::Value =
        serde_json::from_str(r#"{"type":"object","properties":{}}"#).expect("valid schema");

    // Emit 1,600 frames through `ToolCtx::emit_governed` (with a 64 KiB payload each = 100 MiB raw burst)
    // while the downstream `stream_tx` receiver is intentionally small (capacity 16) and not drained
    // until after completion, verifying cooperative backpressure + governor prevent OOM and deadlock.
    let spec = ToolSpec::new(
        ToolName::new("burst_logger"),
        "Emit high-throughput stdout burst logs",
        schema,
    );
    let burst_tool = AsyncFunctionTool::new(spec, Permission::Pure, |_args| {
        Box::pin(async move {
            let ctx = current_tool_ctx().ok_or_else(|| ToolError::ExecutionFailed {
                name: ToolName::new("burst_logger"),
                message: "missing task-local ToolCtx".to_owned(),
            })?;
            let payload = "L".repeat(BURST_CHUNK_BYTES);
            for idx in 0..BURST_ITERATIONS {
                let ev = if idx % 8 == 0 {
                    ToolStreamEvent::stderr(payload.clone())
                } else {
                    ToolStreamEvent::stdout(payload.clone())
                };
                if ctx.emit_governed(ev).await.is_err() {
                    break;
                }
            }
            Ok(serde_json::Value::String("burst_done".to_owned()))
        })
    });
    registry
        .register(burst_tool)
        .expect("register burst_tool in ToolRegistry");

    let (stream_tx, _stream_rx) = mpsc::channel::<ChatEvent>(16);
    let cancel_token = CancellationToken::new();
    let tool_name = ToolName::new("burst_logger");
    let call_id = ToolCallId::new("call_burst_1");
    let empty_args: serde_json::Value =
        serde_json::from_str("{}").expect("parse empty object args");

    let (outcome, retained_events, was_cancelled) = dispatch_tool_with_token(
        &registry,
        &tool_name,
        &empty_args,
        &call_id,
        &stream_tx,
        &cancel_token,
    )
    .await;

    assert!(!was_cancelled);
    assert!(matches!(outcome, ToolOutcome::Succeeded(_)));
    assert!(
        retained_events.len() <= MAX_TOOL_STREAM_RETAINED_EVENTS,
        "Retained stream events ({}) must not exceed MAX_TOOL_STREAM_RETAINED_EVENTS ({MAX_TOOL_STREAM_RETAINED_EVENTS})",
        retained_events.len()
    );

    let retained_total_bytes: usize = retained_events
        .iter()
        .map(|ev| match ev {
            ChatEvent::ToolStream { event, .. } => event.text().len(),
            _ => 0,
        })
        .sum();
    assert!(
        retained_total_bytes <= MAX_TOOL_STREAM_BUFFER_BYTES,
        "Retained stream buffer bytes ({retained_total_bytes}) must stay capped at MAX_TOOL_STREAM_BUFFER_BYTES ({MAX_TOOL_STREAM_BUFFER_BYTES})"
    );

    let rss_after = probe_process_rss_bytes();
    let rss_delta = rss_after.saturating_sub(rss_before);
    assert!(
        rss_delta < HUNDRED_MIB_BYTES,
        "Process RSS delta ({rss_delta} bytes) must stay capped under 100 MiB ({HUNDRED_MIB_BYTES} bytes)"
    );
}
