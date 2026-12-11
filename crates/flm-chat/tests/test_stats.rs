// verification-level: V5
//! Integration tests for `TurnStats`, `AggregateStats`, `RollingStatsWindow`, and `StatsTracker`.
#![cfg(test)]

use std::{
    error::Error,
    path::{Path, PathBuf},
    sync::Arc,
};

use flm_agent::{
    BackendCaps, GenerateFuture, GenerateRequest, InferenceBackend, TokenCount, TokenEvent,
};
use flm_chat::{
    AggregateStats, ChatApp, ChatConfig, DEFAULT_MODEL_NAME, ModelStatus, PresetId,
    RollingStatsWindow, StatsTracker, TurnStats, Usage, UserInput,
};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Result<Self, std::io::Error> {
        let path = std::env::temp_dir().join(format!("{prefix}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if let Err(e) = std::fs::remove_dir_all(&self.path) {
            tracing::warn!(path = %self.path.display(), "failed to remove temp dir: {e}");
        }
    }
}

#[derive(Debug, Clone)]
struct SimpleMockBackend {
    caps: BackendCaps,
}

impl SimpleMockBackend {
    const fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: flm_agent::ExecutionPath::Mock,
            },
        }
    }
}

impl InferenceBackend for SimpleMockBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let is_title_prompt = req
            .messages
            .first()
            .and_then(|m| m.content.first())
            .is_some_and(|p| match p {
                flm_agent::ContentPart::Text(t) => {
                    t.contains(concat!("Summarize the following", " initial user request"))
                }
                _ => false,
            });

        if is_title_prompt {
            return Box::pin(async move {
                let handle: Box<dyn flm_agent::GenerationHandle> = Box::new(SimpleMockHandle {
                    events: vec![
                        TokenEvent::Content("Test Title".to_owned()),
                        TokenEvent::Finish,
                    ]
                    .into_iter(),
                });
                Ok(handle)
            });
        }

        let events = vec![
            TokenEvent::Content("Hello ".to_owned()),
            TokenEvent::Content("world!".to_owned()),
            TokenEvent::Finish,
        ];

        Box::pin(async move {
            let handle: Box<dyn flm_agent::GenerationHandle> = Box::new(SimpleMockHandle {
                events: events.into_iter(),
            });
            Ok(handle)
        })
    }
}

#[derive(Debug)]
struct SimpleMockHandle {
    events: std::vec::IntoIter<TokenEvent>,
}

impl flm_agent::GenerationHandle for SimpleMockHandle {
    fn next_event(&mut self) -> flm_agent::NextEventFuture<'_> {
        Box::pin(async move { self.events.next() })
    }

    fn abort(&mut self) {}
}

#[test]
fn test_aggregate_stats_running_averages() {
    let mut agg = AggregateStats::default();
    assert_eq!(agg.total_turns, 0);

    let stats1 = TurnStats {
        ttft_ms: 100.0,
        decode_tok_s: 50.0,
        total_duration_ms: 200.0,
        tool_call_count: 1,
        tokens_generated: 10,
        prompt_tokens: 20,
    };
    let usage1 = Usage {
        prompt_tokens: 20,
        completion_tokens: 10,
        total_tokens: 30,
    };
    agg.record_turn(&stats1, &usage1);

    assert_eq!(agg.total_turns, 1);
    assert_eq!(agg.total_prompt_tokens, 20);
    assert_eq!(agg.total_completion_tokens, 10);
    assert_eq!(agg.total_tokens, 30);
    assert_eq!(agg.total_tool_calls, 1);
    assert!((agg.avg_ttft_ms - 100.0).abs() < f32::EPSILON);
    assert!((agg.avg_decode_tok_s - 50.0).abs() < f32::EPSILON);

    let stats2 = TurnStats {
        ttft_ms: 200.0,
        decode_tok_s: 70.0,
        total_duration_ms: 300.0,
        tool_call_count: 0,
        tokens_generated: 20,
        prompt_tokens: 40,
    };
    let usage2 = Usage {
        prompt_tokens: 40,
        completion_tokens: 20,
        total_tokens: 60,
    };
    agg.record_turn(&stats2, &usage2);

    assert_eq!(agg.total_turns, 2);
    assert_eq!(agg.total_prompt_tokens, 60);
    assert_eq!(agg.total_completion_tokens, 30);
    assert_eq!(agg.total_tokens, 90);
    assert_eq!(agg.total_tool_calls, 1);
    assert!((agg.avg_ttft_ms - 150.0).abs() < 1e-4);
    assert!((agg.avg_decode_tok_s - 60.0).abs() < 1e-4);
}

#[test]
fn test_rolling_stats_window_eviction_and_frames() {
    let mut window = RollingStatsWindow::new(2);
    assert_eq!(window.sample_count(), 0);
    assert!(window.average_ttft().abs() < f32::EPSILON);
    assert!(window.average_decode_tok_s().abs() < f32::EPSILON);

    // Sample 1: 10ms TTFT, 100 tok/s => 10ms inter-token
    window.record_sample(10.0, 100.0, 100.0, 10);
    assert_eq!(window.sample_count(), 1);
    assert!((window.average_ttft() - 10.0).abs() < f32::EPSILON);
    assert!((window.average_decode_tok_s() - 100.0).abs() < f32::EPSILON);
    assert!((window.average_inter_token_latency() - 10.0).abs() < f32::EPSILON);

    // Sample 2: 20ms TTFT, 200 tok/s => 5ms inter-token
    window.record_sample(20.0, 200.0, 50.0, 10);
    assert_eq!(window.sample_count(), 2);
    assert!((window.average_ttft() - 15.0).abs() < f32::EPSILON);
    assert!((window.average_decode_tok_s() - 150.0).abs() < f32::EPSILON);
    assert!((window.average_inter_token_latency() - 7.5).abs() < f32::EPSILON);

    let frame = window.current_frame(4, 2);
    assert_eq!(frame.active_sessions, 4);
    assert_eq!(frame.queue_depth, 2);
    assert!((frame.ttft_ms - 15.0).abs() < f32::EPSILON);

    // Sample 3: pushes out Sample 1 (capacity = 2)
    window.record_sample(30.0, 300.0, 33.3, 10);
    assert_eq!(window.sample_count(), 2);
    assert!((window.average_ttft() - 25.0).abs() < f32::EPSILON);
    assert!((window.average_decode_tok_s() - 250.0).abs() < f32::EPSILON);
}

#[tokio::test]
async fn test_stats_tracker_async_recording() {
    let tracker = StatsTracker::with_capacity(8);
    let initial_lifetime = tracker.lifetime_stats().await;
    assert_eq!(initial_lifetime.total_turns, 0);

    let stats = TurnStats {
        ttft_ms: 80.0,
        decode_tok_s: 40.0,
        total_duration_ms: 150.0,
        tool_call_count: 2,
        tokens_generated: 15,
        prompt_tokens: 30,
    };
    let usage = Usage {
        prompt_tokens: 30,
        completion_tokens: 15,
        total_tokens: 45,
    };

    let frame = tracker.record_turn(&stats, &usage, 1, 0).await;
    assert_eq!(frame.active_sessions, 1);
    assert!((frame.ttft_ms - 80.0).abs() < f32::EPSILON);

    let lifetime = tracker.lifetime_stats().await;
    assert_eq!(lifetime.total_turns, 1);
    assert_eq!(lifetime.total_tool_calls, 2);
    assert_eq!(lifetime.total_tokens, 45);

    let live_frame = tracker.live_frame(2, 1).await;
    assert_eq!(live_frame.active_sessions, 2);
    assert_eq!(live_frame.queue_depth, 1);
}

#[tokio::test]
async fn test_chat_app_conversation_and_lifetime_stats() -> Result<(), Box<dyn Error>> {
    let temp = TempDir::new("flm-chat-stats-lifecycle")?;
    let backend = Arc::new(SimpleMockBackend::new());
    let cfg = ChatConfig::new(temp.path());
    let app = ChatApp::open(cfg, backend).await?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;

    let conv1 = app.create(PresetId::assistant()).await?;
    let mut stream1 = app
        .send(conv1.clone(), UserInput::text("Message 1"))
        .await?;
    while let Some(ev) = stream1.next().await {
        assert_ne!(ev.event_type(), "");
    }

    let conv1_stats = app.conversation_stats(&conv1).await?;
    assert_eq!(conv1_stats.total_turns, 1);
    assert!(conv1_stats.total_completion_tokens > 0);

    let conv2 = app.create(PresetId::assistant()).await?;
    let mut stream2 = app
        .send(conv2.clone(), UserInput::text("Message 2"))
        .await?;
    while let Some(ev) = stream2.next().await {
        assert_ne!(ev.event_type(), "");
    }

    let conv2_stats = app.conversation_stats(&conv2).await?;
    assert_eq!(conv2_stats.total_turns, 1);

    let lifetime = app.lifetime_stats().await;
    assert_eq!(lifetime.total_turns, 2);
    assert_eq!(
        lifetime.total_completion_tokens,
        conv1_stats.total_completion_tokens + conv2_stats.total_completion_tokens
    );

    let frame = app.live_stats_frame().await;
    assert!(frame.tokens_per_second >= 0.0);
    assert!(frame.ttft_ms >= 0.0);
    Ok(())
}

#[tokio::test]
async fn test_stats_tracker_p50_p95_prefill_compaction_and_rss_in_stats_frame() {
    let tracker = StatsTracker::with_context_capacity(
        16,
        flm_common::ContextCapacity::Known(flm_common::TokenCount::new(4_096)),
    );

    // Record 3 turns with known decode rates (100 tok/s -> 10ms ITL, 50 tok/s -> 20ms ITL, 25 tok/s -> 40ms ITL)
    // and known prefill rates (100 prompt tokens in 100ms = 1000 tok/s).
    let turns = [
        (100.0_f32, 100.0_f32, 100_u32, 20_u32),
        (100.0_f32, 50.0_f32, 100_u32, 30_u32),
        (100.0_f32, 25.0_f32, 100_u32, 50_u32),
    ];
    let mut last_frame = tracker.live_frame(1, 0).await;
    for (ttft_ms, decode_tok_s, prompt_tokens, completion_tokens) in turns {
        let stats = TurnStats {
            ttft_ms,
            decode_tok_s,
            total_duration_ms: 250.0,
            tool_call_count: 1,
            tokens_generated: completion_tokens,
            prompt_tokens,
        };
        let usage = Usage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
        };
        last_frame = tracker.record_turn(&stats, &usage, 2, 1).await;
    }

    // Sorted ITLs: [10.0, 20.0, 40.0] -> p50 = 20.0ms, p95 = 40.0ms
    assert!((last_frame.inter_token_latency_p50_ms - 20.0).abs() < 1e-3);
    assert!((last_frame.inter_token_latency_p95_ms - 40.0).abs() < 1e-3);
    assert!((last_frame.prefill_tokens_per_second - 1_000.0).abs() < 1e-2);
    assert_eq!(last_frame.turn_tokens_in, 100);
    assert_eq!(last_frame.turn_tokens_out, 50);
    assert_eq!(last_frame.turn_tokens_total, 150);
    assert_eq!(last_frame.conv_tokens_in, 300);
    assert_eq!(last_frame.conv_tokens_out, 100);
    assert_eq!(last_frame.conv_tokens_total, 400);
    assert_eq!(last_frame.lifetime_tokens_in, 300);
    assert_eq!(last_frame.lifetime_tokens_out, 100);
    assert_eq!(last_frame.lifetime_tokens_total, 400);
    assert_eq!(last_frame.context_used, 400);
    assert_eq!(
        last_frame.context_budget,
        flm_common::ContextCapacity::Known(flm_common::TokenCount::new(4_096))
    );
    assert!(last_frame.host_rss_bytes > 0);

    // Record compaction reclaiming 2 MiB and compacting context_used down to 180 tokens
    let compacted_frame = tracker.record_compaction(2 * 1024 * 1024, 180, 2, 0).await;
    assert_eq!(compacted_frame.compaction_count, 1);
    assert_eq!(compacted_frame.memory_reclaimed_bytes, 2 * 1024 * 1024);
    assert_eq!(compacted_frame.context_used, 180);
}
