// verification-level: V5
//! Integration test for L76.F.4: Continuous Real-Time User Feedback Pipeline Across Queue,
//!
//! Prefill, Reasoning, & Decode (`crates/flm-runtime/src/types.rs`, `crates/flm-runtime/src/worker/slice.rs`).
#![cfg(test)]

use std::time::Duration;

use flm_runtime::{
    FinishReason, GenerateRequest, Runtime, RuntimeOptions, Scheduling, SessionExecutionMode,
    StateTieringConfig, TokenEvent,
};
use flm_testkit::tiny_model::TinyModelSpec;

const BLOCKER_TOKEN_LEN: usize = 64;
const QUEUED_ONE_TOKEN_LEN: usize = 64;
const CHUNKED_PROMPT_TOKEN_LEN: usize = 520;
const DECODE_MAX_TOKENS: usize = 6;
const STATS_HZ: u32 = 10;
const RECV_TIMEOUT: Duration = Duration::from_mins(1);

fn verify_acceptance_and_queue(events: &[TokenEvent]) -> Result<(), Box<dyn std::error::Error>> {
    // Verify Stage 1: Accepted at queue_pos = 2 with non-zero estimated_wait_ms
    let first_event = events.first().ok_or("expected at least one TokenEvent")?;
    match *first_event {
        TokenEvent::Accepted {
            queue_pos,
            estimated_wait_ms,
        } => {
            assert_eq!(
                queue_pos, 2,
                "target request must be accepted at queue_pos 2"
            );
            assert!(
                estimated_wait_ms > 0,
                "queued request must report positive estimated_wait_ms, got {estimated_wait_ms}"
            );
        }
        ref other => return Err(format!("expected Accepted first, got {other:?}").into()),
    }

    // Verify Stage 2: QueuePositionUpdate as earlier requests drain
    let queue_updates: Vec<(u32, u64)> = events
        .iter()
        .filter_map(|ev| match *ev {
            TokenEvent::QueuePositionUpdate {
                queue_pos,
                estimated_wait_ms,
            } => Some((queue_pos, estimated_wait_ms)),
            _ => None,
        })
        .collect();
    assert!(
        !queue_updates.is_empty(),
        "expected QueuePositionUpdate events as earlier requests drain, got {events:?}"
    );
    assert!(
        queue_updates.iter().any(|&(pos, _)| pos == 0),
        "expected QueuePositionUpdate reaching queue_pos == 0 when dequeued, got {queue_updates:?}"
    );

    Ok(())
}

fn verify_prefill_stages(events: &[TokenEvent]) -> Result<usize, Box<dyn std::error::Error>> {
    // Verify Stage 3: PrefillStarted { total_tokens: 520, cached_tokens: 0 }
    let prefill_started_idx = events
        .iter()
        .position(|ev| {
            matches!(
                ev,
                TokenEvent::PrefillStarted {
                    total_tokens: 520,
                    cached_tokens: 0
                }
            )
        })
        .ok_or("expected TokenEvent::PrefillStarted { total_tokens: 520, cached_tokens: 0 }")?;

    // Verify Stage 4: PrefillProgress at every <= 256-token chunk boundary (256, 512, 520)
    let mut progress_steps = Vec::new();
    for (idx, ev) in events.iter().enumerate() {
        if let TokenEvent::PrefillProgress {
            processed_tokens,
            total_tokens,
            elapsed_ms,
            tokens_per_sec,
            ..
        } = *ev
        {
            assert!(
                idx > prefill_started_idx,
                "PrefillProgress must occur after PrefillStarted"
            );
            assert_eq!(total_tokens, 520);
            assert!(elapsed_ms > 0.0, "elapsed_ms must be > 0.0");
            assert!(tokens_per_sec > 0.0, "tokens_per_sec must be > 0.0");
            progress_steps.push(processed_tokens);
        }
    }
    assert!(
        progress_steps.len() >= 3,
        "520-token prompt must emit >= 3 PrefillProgress events across <= 256-token chunks, got {progress_steps:?}"
    );
    assert_eq!(
        progress_steps.last().copied(),
        Some(520),
        "final PrefillProgress must reach 520/520 tokens"
    );

    // Verify Stage 5: Prefilled with ttft_ms, prompt_tokens, cached_tokens, prefill_tokens_per_sec
    let prefilled_idx = events
        .iter()
        .position(|ev| match *ev {
            TokenEvent::Prefilled {
                prompt_tokens,
                cached_tokens,
                ttft_ms,
                prefill_tokens_per_sec,
                ..
            } => {
                prompt_tokens.get() == 520
                    && cached_tokens == 0
                    && ttft_ms > 0.0
                    && prefill_tokens_per_sec > 0.0
            }
            _ => false,
        })
        .ok_or("expected TokenEvent::Prefilled with 520 prompt_tokens and positive telemetry")?;
    assert!(
        prefilled_idx > prefill_started_idx,
        "Prefilled must occur after PrefillStarted"
    );

    Ok(prefilled_idx)
}

fn verify_decode_and_terminal(
    events: &[TokenEvent],
    prefilled_idx: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    // Verify Stage 6 & 7: Reasoning (<think>...</think>) followed by visible Delta tokens
    if let Some(first_reasoning_idx) = events
        .iter()
        .position(|ev| matches!(ev, TokenEvent::Reasoning { text } if !text.is_empty()))
    {
        assert!(
            first_reasoning_idx > prefilled_idx,
            "Reasoning must occur after Prefilled"
        );
        let first_delta_idx = events
            .iter()
            .position(|ev| {
                matches!(ev, TokenEvent::Delta { text, .. } if !text.is_empty())
                    || matches!(ev, TokenEvent::Token(text) if !text.is_empty())
            })
            .ok_or("expected non-empty visible TokenEvent::Delta / Token during decode")?;
        assert!(
            first_delta_idx > first_reasoning_idx,
            "Visible decode Delta must occur after initial Reasoning span"
        );
    } else {
        let first_delta_idx = events
            .iter()
            .position(|ev| {
                matches!(ev, TokenEvent::Delta { text, .. } if !text.is_empty())
                    || matches!(ev, TokenEvent::Token(text) if !text.is_empty())
            })
            .ok_or("expected non-empty visible TokenEvent::Delta / Token during decode")?;
        assert!(
            first_delta_idx > prefilled_idx,
            "Visible decode Delta must occur after Prefilled"
        );
    }

    // Verify Stage 8: Periodic 10 Hz Stats(StatsFrame) emitted during active execution
    let stats_count = events
        .iter()
        .filter(|ev| matches!(ev, TokenEvent::Stats(_)))
        .count();
    assert!(
        stats_count >= 1,
        "expected >= 1 10 Hz TokenEvent::Stats(StatsFrame) frames, got {stats_count}"
    );

    // Verify Stage 9: Terminal Done / Finished event
    let last_event = events.last().ok_or("expected terminal event")?;
    match last_event {
        TokenEvent::Done { reason, usage } => {
            assert!(
                matches!(reason, FinishReason::Length | FinishReason::Stop),
                "unexpected finish reason: {reason:?}"
            );
            assert_eq!(usage.prompt_tokens, 520);
            assert!(usage.completion_tokens >= 1);
        }
        TokenEvent::Finished { reason, stats } => {
            assert!(
                matches!(reason, FinishReason::Length | FinishReason::Stop),
                "unexpected finish reason: {reason:?}"
            );
            assert!(stats.tokens_per_second >= 0.0);
        }
        other => return Err(format!("unexpected terminal event: {other:?}").into()),
    }

    Ok(())
}

#[tokio::test]
async fn test_continuous_feedback_stream() -> Result<(), Box<dyn std::error::Error>> {
    let spill_dir = tempfile::tempdir()?;
    let options = RuntimeOptions {
        max_sessions: None,
        max_active_prefill_slots: 1,
        max_queue_depth: 16,
        scheduling: Scheduling::Exclusive,
        stats_hz: STATS_HZ,
        state_tiering: StateTieringConfig {
            spill_dir: Some(spill_dir.path().to_path_buf()),
            ..StateTieringConfig::default()
        },
        ..RuntimeOptions::default()
    };
    let spec = TinyModelSpec {
        num_layers: 1,
        num_experts: 4,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: 512,
    };
    let config_json = spec.config_json_string().replace(
        "\"max_position_embeddings\": 512",
        "\"max_position_embeddings\": 2048",
    );
    let runtime = Runtime::with_dummy_engine(&config_json, options)
        .expect("dummy engine construction must succeed");

    // 1. Submit an initial active request (queue_pos = 0) and a middle request (queue_pos = 1),
    // followed by our target observed request at queue_pos = 2 with a 520-token prompt
    // (spanning 3 chunks of <= 256 tokens) and `enable_thinking: Some(true)`.
    let req_blocker = GenerateRequest {
        prompt_tokens: Some(vec![1u32; BLOCKER_TOKEN_LEN]),
        max_tokens: Some(2),
        greedy: true,
        mode: SessionExecutionMode::Anonymous,
        ..GenerateRequest::default()
    };
    let req_middle = GenerateRequest {
        prompt_tokens: Some(vec![2u32; QUEUED_ONE_TOKEN_LEN]),
        max_tokens: Some(2),
        greedy: true,
        mode: SessionExecutionMode::Anonymous,
        ..GenerateRequest::default()
    };
    let req_target = GenerateRequest {
        prompt_tokens: Some(vec![3u32; CHUNKED_PROMPT_TOKEN_LEN]),
        max_tokens: Some(DECODE_MAX_TOKENS),
        greedy: true,
        enable_thinking: Some(true),
        mode: SessionExecutionMode::Anonymous,
        ..GenerateRequest::default()
    };

    let mut handle_blocker = runtime.submit(req_blocker)?;
    let mut handle_middle = runtime.submit(req_middle)?;
    let mut handle_target = runtime.submit(req_target)?;

    // Drain blocker and middle handles in background so the queue advances deterministically.
    let drain_first = tokio::spawn(async move {
        while let Some(ev) = handle_blocker.recv().await {
            if matches!(ev, TokenEvent::Done { .. } | TokenEvent::Finished { .. }) {
                break;
            }
        }
    });
    let drain_second = tokio::spawn(async move {
        while let Some(ev) = handle_middle.recv().await {
            if matches!(ev, TokenEvent::Done { .. } | TokenEvent::Finished { .. }) {
                break;
            }
        }
    });

    let mut events = Vec::new();
    while let Ok(Some(ev)) = tokio::time::timeout(RECV_TIMEOUT, handle_target.recv()).await {
        let is_terminal = matches!(
            ev,
            TokenEvent::Done { .. } | TokenEvent::Finished { .. } | TokenEvent::Failed(_)
        );
        events.push(ev);
        if is_terminal {
            break;
        }
    }

    drain_first.await?;
    drain_second.await?;

    verify_acceptance_and_queue(&events)?;
    let prefilled_idx = verify_prefill_stages(&events)?;
    verify_decode_and_terminal(&events, prefilled_idx)?;

    Ok(())
}

#[tokio::test]
async fn test_persistent_cpu_session_clamps_prefill_chunks_to_256()
-> Result<(), Box<dyn std::error::Error>> {
    let spill_dir = tempfile::tempdir()?;
    let options = RuntimeOptions {
        max_sessions: Some(4),
        max_active_prefill_slots: 1,
        max_queue_depth: 16,
        scheduling: Scheduling::Exclusive,
        stats_hz: STATS_HZ,
        state_tiering: StateTieringConfig {
            spill_dir: Some(spill_dir.path().to_path_buf()),
            ..StateTieringConfig::default()
        },
        ..RuntimeOptions::default()
    };
    let spec = TinyModelSpec {
        num_layers: 1,
        num_experts: 4,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: 512,
    };
    let config_json = spec.config_json_string().replace(
        "\"max_position_embeddings\": 512",
        "\"max_position_embeddings\": 2048",
    );
    let runtime = Runtime::with_dummy_cpu_engine(&config_json, options)
        .expect("CPU dummy engine construction must succeed");
    assert!(
        runtime.engine().force_cpu,
        "CPU dummy engine must initialize force_cpu == true"
    );

    // Submit a persistent Standard session (`is_anon = false`) with a 520-token prompt on CPU.
    // Even though the dummy engine configures `prefill_chunk_size = 2048`, `engine.force_cpu = true`
    // must clamp the sub-chunk size to `MAX_CANCELLATION_CHUNK_TOKENS` (256), emitting progress at
    // 256, 512, and 520 tokens.
    let unique_suffix = spill_dir
        .path()
        .file_name()
        .and_then(|os| os.to_str())
        .ok_or("tempdir must have UTF-8 basename")?;
    let req_persistent = GenerateRequest {
        prompt_tokens: Some(vec![3u32; CHUNKED_PROMPT_TOKEN_LEN]),
        max_tokens: Some(2),
        greedy: true,
        mode: SessionExecutionMode::Standard,
        session_id: Some(flm_runtime::SessionId::new(format!(
            "persistent-cpu-session-{unique_suffix}"
        ))),
        ..GenerateRequest::default()
    };

    let mut handle = runtime.submit(req_persistent)?;
    let mut progress_steps = Vec::new();
    while let Ok(Some(ev)) = tokio::time::timeout(RECV_TIMEOUT, handle.recv()).await {
        if let TokenEvent::PrefillProgress {
            processed_tokens,
            total_tokens,
            ..
        } = ev
        {
            assert_eq!(total_tokens, 520);
            progress_steps.push(processed_tokens);
        }
        if matches!(
            ev,
            TokenEvent::Done { .. } | TokenEvent::Finished { .. } | TokenEvent::Failed(_)
        ) {
            break;
        }
    }

    assert_eq!(
        progress_steps,
        vec![256, 512, 520],
        "persistent CPU session with 2048 prefill_chunk_size must clamp sub-chunks to 256 tokens"
    );

    Ok(())
}
