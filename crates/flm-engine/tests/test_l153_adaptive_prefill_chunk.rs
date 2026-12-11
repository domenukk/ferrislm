// verification-level: V5
//! Integration tests for `L153.H.5`: adaptive prefill chunk size controller.
#![cfg(test)]

use std::time::Duration;

use flm_common::MemoryBudget;
use flm_engine::prefill::{
    AdaptiveChunkAdjustment, AdaptiveChunkConfig, AdaptivePrefillChunkController,
    DEFAULT_MAX_BUDGET_CHUNK_TOKENS, DEFAULT_MIN_PREFILL_CHUNK_TOKENS,
};

const TARGET_LATENCY_MS: f64 = 50.0;
const INITIAL_CHUNK_TOKENS: usize = 256;
const MIN_CHUNK_TOKENS: usize = 64;
const MAX_CHUNK_TOKENS: usize = 2048;
const FAST_DEVICE_US_PER_TOKEN: u64 = 10;
const SLOW_DEVICE_US_PER_TOKEN: u64 = 600;
const MEDIUM_DEVICE_US_PER_TOKEN: u64 = 95;
const MAX_CONVERGENCE_STEPS: usize = 8;

fn simulate_chunk_duration(tokens: usize, micros_per_token: u64) -> Duration {
    Duration::from_micros((tokens as u64).saturating_mul(micros_per_token))
}

#[test]
fn fast_device_scales_chunk_size_up_to_memory_budget_ceiling() -> flm_common::Result<()> {
    let config = AdaptiveChunkConfig {
        min_chunk_tokens: DEFAULT_MIN_PREFILL_CHUNK_TOKENS,
        initial_chunk_tokens: INITIAL_CHUNK_TOKENS,
        max_budget_chunk_tokens: DEFAULT_MAX_BUDGET_CHUNK_TOKENS,
        target_chunk_latency_ms: TARGET_LATENCY_MS,
        ewma_alpha: 0.6,
    };
    let mut controller = AdaptivePrefillChunkController::new(config)?;
    assert_eq!(controller.current_chunk_size().get(), INITIAL_CHUNK_TOKENS);

    let mut previous = controller.current_chunk_size().get();
    for _ in 0..MAX_CONVERGENCE_STEPS {
        let current = controller.current_chunk_size().get();
        let duration = simulate_chunk_duration(current, FAST_DEVICE_US_PER_TOKEN);
        let outcome = controller.observe_chunk_latency(current, duration)?;
        assert!(
            outcome.next_chunk_size.get() >= previous,
            "fast device chunk size must increase monotonically: prev={previous}, next={}",
            outcome.next_chunk_size.get()
        );
        previous = outcome.next_chunk_size.get();
        if previous == MAX_CHUNK_TOKENS {
            break;
        }
    }

    assert_eq!(
        controller.current_chunk_size().get(),
        MAX_CHUNK_TOKENS,
        "fast device must scale up to max_budget_chunk_tokens (2048)"
    );
    Ok(())
}

#[test]
fn slow_device_scales_chunk_size_down_to_minimum_bound() -> flm_common::Result<()> {
    let config = AdaptiveChunkConfig {
        min_chunk_tokens: MIN_CHUNK_TOKENS,
        initial_chunk_tokens: INITIAL_CHUNK_TOKENS,
        max_budget_chunk_tokens: MAX_CHUNK_TOKENS,
        target_chunk_latency_ms: TARGET_LATENCY_MS,
        ewma_alpha: 0.6,
    };
    let mut controller = AdaptivePrefillChunkController::new(config)?;

    let mut previous = controller.current_chunk_size().get();
    for _ in 0..MAX_CONVERGENCE_STEPS {
        let current = controller.current_chunk_size().get();
        let duration = simulate_chunk_duration(current, SLOW_DEVICE_US_PER_TOKEN);
        let outcome = controller.observe_chunk_latency(current, duration)?;
        assert!(
            outcome.next_chunk_size.get() <= previous,
            "slow device chunk size must decrease monotonically: prev={previous}, next={}",
            outcome.next_chunk_size.get()
        );
        previous = outcome.next_chunk_size.get();
        if previous == MIN_CHUNK_TOKENS {
            break;
        }
    }

    assert_eq!(
        controller.current_chunk_size().get(),
        MIN_CHUNK_TOKENS,
        "slow device must scale down to min_chunk_tokens (64)"
    );
    Ok(())
}

#[test]
fn simulated_device_profile_converges_monotonically_within_bounded_steps() -> flm_common::Result<()>
{
    let budget = MemoryBudget::default();
    let config = AdaptiveChunkConfig::from_memory_budget(&budget, TARGET_LATENCY_MS)?;
    let mut controller = AdaptivePrefillChunkController::new(config)?;

    let mut converged_step: Option<usize> = None;
    let mut previous = controller.current_chunk_size().get();
    for step in 0..MAX_CONVERGENCE_STEPS {
        let current = controller.current_chunk_size().get();
        let duration = simulate_chunk_duration(current, MEDIUM_DEVICE_US_PER_TOKEN);
        let outcome = controller.observe_chunk_latency(current, duration)?;
        assert!(
            outcome.next_chunk_size.get() >= previous,
            "monotonic convergence violated at step {step}: prev={previous}, next={}",
            outcome.next_chunk_size.get()
        );
        previous = outcome.next_chunk_size.get();
        if outcome.adjustment == AdaptiveChunkAdjustment::Converged {
            converged_step = Some(step);
            break;
        }
    }

    assert!(
        converged_step.is_some(),
        "controller must reach Converged state within {MAX_CONVERGENCE_STEPS} steps"
    );
    assert_eq!(
        controller.current_chunk_size().get(),
        512,
        "medium device (~95us/token, 50ms budget) must converge to 512-token chunks"
    );
    Ok(())
}

#[test]
fn test_gate_r_pinned_chunk_size_fails_scaling() -> flm_common::Result<()> {
    let config = AdaptiveChunkConfig {
        min_chunk_tokens: INITIAL_CHUNK_TOKENS,
        initial_chunk_tokens: INITIAL_CHUNK_TOKENS,
        max_budget_chunk_tokens: INITIAL_CHUNK_TOKENS,
        target_chunk_latency_ms: TARGET_LATENCY_MS,
        ewma_alpha: 0.6,
    };
    let mut controller = AdaptivePrefillChunkController::new(config)?;
    let duration = simulate_chunk_duration(INITIAL_CHUNK_TOKENS, FAST_DEVICE_US_PER_TOKEN);
    let outcome = controller.observe_chunk_latency(INITIAL_CHUNK_TOKENS, duration)?;
    assert_ne!(
        outcome.next_chunk_size.get(),
        MAX_CHUNK_TOKENS,
        "Gate R verification: pinned controller cannot scale up to MAX_CHUNK_TOKENS"
    );
    assert_eq!(outcome.next_chunk_size.get(), INITIAL_CHUNK_TOKENS);
    Ok(())
}

#[test]
fn engine_prefill_loop_dynamically_adapts_chunk_sizes_across_prompt()
-> Result<(), Box<dyn std::error::Error>> {
    use std::sync::Arc;

    use flm_engine::{
        Engine, ModelConfig, PrefillChunkSize, SessionState,
        prefill::{last_prefill_adaptive_chunk_sizes, set_prefill_adaptive_chunk_config_override},
    };
    use flm_testkit::TinyModelSpec;
    use flm_tokenizer::BpeTokenizer;
    use gpu_compute::vulkan::Context;

    let raw_ctx = match Context::new() {
        Ok(ctx) => ctx,
        Err(err) => {
            assert!(
                !flm_testkit::gpu::require_gpu_env(),
                "Vulkan compute context is required but failed to initialize: {err}"
            );
            flm_testkit::gpu::warn_no_gpu();
            return Ok(());
        }
    };
    let spec = TinyModelSpec {
        num_layers: 2,
        num_experts: 4,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: 256,
    };
    let mut model_cfg = ModelConfig::from_json_str(&spec.config_json_string())?;
    model_cfg.max_position_embeddings = 2048;
    let engine = Engine::with_dummy(
        Arc::new(raw_ctx),
        &model_cfg,
        Arc::new(BpeTokenizer::dummy()),
    )?;

    // Configure adaptive controller to start at 16 tokens and scale up to 64 tokens
    // under a generous 5000ms target latency budget.
    let override_cfg = AdaptiveChunkConfig {
        min_chunk_tokens: 16,
        initial_chunk_tokens: 16,
        max_budget_chunk_tokens: 64,
        target_chunk_latency_ms: 5000.0,
        ewma_alpha: 1.0,
    };
    set_prefill_adaptive_chunk_config_override(Some(override_cfg));

    // 16 + 32 + 64 = 112 tokens
    let prompt: Vec<u32> = (0..112u32).map(|i| i % 120 + 1).collect();
    let mut state = SessionState::from_config(&engine.model.config);
    let mut logits = vec![0.0_f32; 256];
    let res = flm_engine::prefill(
        &engine.model,
        &prompt,
        &mut state,
        Some(PrefillChunkSize::new(16)?),
        &mut logits,
    );
    set_prefill_adaptive_chunk_config_override(None);
    res?;

    let observed_chunks = last_prefill_adaptive_chunk_sizes();
    assert_eq!(
        observed_chunks,
        vec![16, 32, 64],
        "run_gpu_batched dynamic while-loop must scale chunk size from 16 -> 32 -> 64 across the prompt"
    );
    Ok(())
}

/// Prefill dominated by a fixed per-chunk cost (weights or experts streamed from storage once per
/// chunk) must not shrink chunks: halving loses throughput, so the controller reverts and pins the
/// larger size instead of converging on the latency target.
#[test]
fn fixed_per_chunk_cost_reverts_scale_down_and_pins_larger_chunk() -> flm_common::Result<()> {
    const FIXED_CHUNK_COST_MS: u64 = 2_000;
    const PER_TOKEN_US: u64 = 1_000;
    const STREAMED_INITIAL_TOKENS: usize = 512;
    let config = AdaptiveChunkConfig {
        min_chunk_tokens: MIN_CHUNK_TOKENS,
        initial_chunk_tokens: STREAMED_INITIAL_TOKENS,
        max_budget_chunk_tokens: MAX_CHUNK_TOKENS,
        target_chunk_latency_ms: TARGET_LATENCY_MS,
        ewma_alpha: 0.5,
    };
    let mut controller = AdaptivePrefillChunkController::new(config)?;
    let streamed_duration = |tokens: usize| {
        Duration::from_millis(FIXED_CHUNK_COST_MS)
            + Duration::from_micros((tokens as u64).saturating_mul(PER_TOKEN_US))
    };

    let first = controller.observe_chunk_latency(
        STREAMED_INITIAL_TOKENS,
        streamed_duration(STREAMED_INITIAL_TOKENS),
    )?;
    assert_eq!(first.adjustment, AdaptiveChunkAdjustment::ScaledDown);
    let probe = first.next_chunk_size.get();
    assert!(probe < STREAMED_INITIAL_TOKENS);

    let reverted = controller.observe_chunk_latency(probe, streamed_duration(probe))?;
    assert_eq!(reverted.adjustment, AdaptiveChunkAdjustment::ScaledUp);
    assert_eq!(reverted.next_chunk_size.get(), STREAMED_INITIAL_TOKENS);

    for _ in 0..MAX_CONVERGENCE_STEPS {
        let current = controller.current_chunk_size().get();
        let outcome = controller.observe_chunk_latency(current, streamed_duration(current))?;
        assert!(
            outcome.next_chunk_size.get() >= STREAMED_INITIAL_TOKENS,
            "pinned throughput floor violated: next={}",
            outcome.next_chunk_size.get()
        );
    }
    // A short tail chunk must not be mistaken for a throughput regression.
    let tail = controller.observe_chunk_latency(37, streamed_duration(37))?;
    assert!(tail.next_chunk_size.get() >= STREAMED_INITIAL_TOKENS);
    Ok(())
}
