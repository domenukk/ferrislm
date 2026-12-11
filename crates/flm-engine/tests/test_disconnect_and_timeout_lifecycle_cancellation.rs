// verification-level: V5
//! Integration test for `ChunkedPrefill` <= 256-token boundary cancellation,
//! `SessionState` rollback, and slot pin release.
#![cfg(test)]

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use flm_engine::{
    Engine, SessionState,
    prefill::{
        ActivePrefillCancelGuard, ChunkedPrefill, MAX_CANCELLATION_CHUNK_TOKENS,
        PrefillCancelOutcome, PrefillChunkSize,
    },
};
use flm_model::ModelConfig;
use flm_tokenizer::BpeTokenizer;

const TINY_NUM_LAYERS: usize = 1;
const TINY_NUM_EXPERTS: usize = 4;
const TINY_HIDDEN_SIZE: usize = 64;
const TINY_INTERMEDIATE_SIZE: usize = 128;
const TINY_GROUP_SIZE: usize = 64;
const TINY_VOCAB_SIZE: usize = 512;
const CHUNK_TEST_TOKENS: usize = 1024;

fn test_model_config() -> Result<ModelConfig, Box<dyn std::error::Error>> {
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: TINY_NUM_LAYERS,
        num_experts: TINY_NUM_EXPERTS,
        hidden_size: TINY_HIDDEN_SIZE,
        intermediate_size: TINY_INTERMEDIATE_SIZE,
        group_size: TINY_GROUP_SIZE,
        vocab_size: TINY_VOCAB_SIZE,
    };
    let json_str = spec.config_json_string();
    let config = ModelConfig::from_json_str(&json_str)?;
    Ok(config)
}

fn require_test_engine() -> Option<Arc<Engine>> {
    let context = match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            assert!(
                !flm_testkit::gpu::require_gpu_env(),
                "Vulkan compute context is required but failed to initialize: {err}"
            );
            flm_testkit::gpu::warn_no_gpu();
            return None;
        }
    };
    let config = test_model_config().expect("valid tiny model config");
    let tokenizer = Arc::new(BpeTokenizer::dummy());
    let engine = Engine::with_dummy(context, &config, tokenizer).expect("dummy engine");
    Some(Arc::new(engine))
}

#[test]
fn test_disconnect_and_timeout_lifecycle_cancellation() -> Result<(), Box<dyn std::error::Error>> {
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let mut state = SessionState::for_model(&engine.model);
    let initial_tokens = vec![1_u32, 2, 3, 4];
    let mut initial_logits = vec![0.0_f32; engine.model.config.vocab_size];
    ChunkedPrefill::new(PrefillChunkSize::new(MAX_CANCELLATION_CHUNK_TOKENS)?).run(
        &engine.model,
        &initial_tokens,
        &mut state,
        &mut initial_logits,
    )?;
    let committed_step = state.step;
    assert_eq!(committed_step, initial_tokens.len());

    // 1. Verify run_cancellable_with_hook aborts at <= 256-token boundary,
    // restores SessionState and out_logits, and clears all slot pins.
    let cancel_token = Arc::new(AtomicBool::new(false));
    let cancel_trigger = Arc::clone(&cancel_token);
    let long_tokens = vec![7_u32; CHUNK_TEST_TOKENS];
    let sentinel_logits = vec![42.0_f32; engine.model.config.vocab_size];
    let mut out_logits = sentinel_logits.clone();

    let mut chunks_seen = 0_usize;
    let outcome = ChunkedPrefill::new(PrefillChunkSize::new(512)?).run_cancellable_with_hook(
        &engine.model,
        &long_tokens,
        &mut state,
        &mut out_logits,
        &cancel_token,
        |chunk_idx, processed| {
            if chunk_idx > 0 {
                chunks_seen = chunks_seen.saturating_add(1);
                assert!(
                    processed <= MAX_CANCELLATION_CHUNK_TOKENS,
                    "chunk boundary {processed} exceeded MAX_CANCELLATION_CHUNK_TOKENS ({MAX_CANCELLATION_CHUNK_TOKENS})"
                );
                cancel_trigger.store(true, Ordering::Release);
            }
        },
    )?;

    assert_eq!(
        outcome,
        PrefillCancelOutcome::Cancelled {
            tokens_before_rollback: MAX_CANCELLATION_CHUNK_TOKENS,
            chunks_before_rollback: 1,
        }
    );
    assert_eq!(chunks_seen, 1, "must abort immediately after first chunk");
    assert_eq!(
        state.step, committed_step,
        "SessionState step must be rolled back to pre-prefill value"
    );
    assert_eq!(
        out_logits, sentinel_logits,
        "out_logits must be restored on cancelled prefill"
    );
    if let Some(ref residency) = state.residency {
        assert_eq!(
            residency.num_pinned(),
            0,
            "all residency slot pins must be released on cancelled prefill"
        );
    }
    if let Some(ref gpu) = state.gpu_state {
        assert!(
            gpu.pending_unpin_stack
                .lock()
                .expect("unpin stack lock")
                .is_none(),
            "pending_unpin_stack must be empty on cancelled prefill"
        );
    }

    // 2. Verify ActivePrefillCancelGuard propagates cancellation into standard ChunkedPrefill::run
    let tls_cancel = Arc::new(AtomicBool::new(true));
    let _guard = ActivePrefillCancelGuard::enter(Arc::clone(&tls_cancel));
    let res = ChunkedPrefill::new(PrefillChunkSize::new(512)?).run(
        &engine.model,
        &long_tokens,
        &mut state,
        &mut out_logits,
    );
    assert!(
        res.is_err(),
        "ChunkedPrefill::run must return an error and rollback when ActivePrefillCancelGuard is signalled"
    );
    assert_eq!(
        state.step, committed_step,
        "SessionState step must remain rolled back when cancelled via ActivePrefillCancelGuard"
    );

    Ok(())
}
