// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance tests for `L114.A.2`: `StatsFrame.context_budget` is derived from
//! `BackendCaps::max_context_length` (`ModelConfig.max_position_embeddings`), never a hardcoded `8192`.
#![cfg(test)]

use flm_agent::{BackendCaps, ExecutionPath, TokenCount};
use flm_chat::{StatsTracker, TurnStats, Usage};
use flm_common::{ContextCapacity, resolve_context_capacity};

#[tokio::test]
async fn test_two_fixture_checkpoints_yield_exact_model_derived_capacities() {
    let max_pos_4k: usize = 4_096;
    let max_pos_32k: usize = 32_768;

    let caps_4k = BackendCaps {
        supports_reasoning: true,
        supports_tools: true,
        max_context_length: TokenCount::new(match u32::try_from(max_pos_4k).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        }),
        execution_path: ExecutionPath::CpuReference,
    };
    let caps_32k = BackendCaps {
        supports_reasoning: true,
        supports_tools: true,
        max_context_length: TokenCount::new(match u32::try_from(max_pos_32k).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        }),
        execution_path: ExecutionPath::GpuVulkan,
    };

    let tracker_4k = StatsTracker::with_backend_caps(&caps_4k);
    let tracker_32k = StatsTracker::with_backend_caps(&caps_32k);

    let frame_4k = tracker_4k.live_frame(1, 0).await;
    let frame_32k = tracker_32k.live_frame(1, 0).await;

    assert_eq!(
        frame_4k.context_budget,
        ContextCapacity::Known(flm_common::TokenCount::new(4_096))
    );
    assert_eq!(
        frame_32k.context_budget,
        ContextCapacity::Known(flm_common::TokenCount::new(32_768))
    );
    assert_eq!(
        frame_32k.context_budget,
        resolve_context_capacity(max_pos_32k)
    );

    // Verify that `context_used` is never silently clamped to `context_budget` on overflow.
    let turn_stats = TurnStats {
        ttft_ms: 12.0,
        decode_tok_s: 80.0,
        total_duration_ms: 100.0,
        tool_call_count: 0,
        tokens_generated: 500,
        prompt_tokens: 4_000,
    };
    let usage = Usage {
        prompt_tokens: 4_000,
        completion_tokens: 500,
        total_tokens: 4_500,
    };
    let recorded_4k = tracker_4k.record_turn(&turn_stats, &usage, 1, 0).await;
    assert_eq!(recorded_4k.context_used, 4_500);
    assert_eq!(
        recorded_4k.context_budget,
        ContextCapacity::Known(flm_common::TokenCount::new(4_096))
    );
}
