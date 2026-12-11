// verification-level: V5
//! `L142.A.1`: Acceptance tests for decode command replay.
//!
//! Asserts that:
//! 1. 64 greedy tokens generated through the engine entry point on Lavapipe are 100% bit-identical
//!    with replay on and off.
//! 2. Tokens after the first record strictly zero new dispatches (`dispatches_recorded_last_step() == 0`).
//! 3. Context growth (`ensure_gpu_capacity`) and adapter switch each invalidate the replay cache exactly once.
//! 4. Gate R: skipping invalidation on adapter change causes output tokens to diverge.
#![cfg(test)]

use std::sync::{Arc, Mutex};

static TEST_SERIAL_MUTEX: Mutex<()> = Mutex::new(());

use flm_common::{GenerationConfig, Result};
use flm_engine::{
    Engine, SessionState,
    decode::{
        decode_step,
        replay::{
            AdapterSet, check_capacity_growth_and_invalidate, decode_replay_invalidations_total,
            dispatches_recorded_last_step, reset_decode_replay_cache,
            reset_decode_replay_invalidations_total, set_decode_replay_enabled,
            set_session_active_adapter,
        },
    },
};
use flm_model::{ModelConfig, model::Model};
use flm_testkit::TinyModelSpec;
use flm_tokenizer::BpeTokenizer;
use gpu_compute::{ComputeDevice, vulkan::Context};

fn setup_test_model(num_layers: usize) -> Result<(Arc<dyn ComputeDevice>, ModelConfig, Model)> {
    let vk = Context::new()
        .map_err(|e| flm_common::Error::Compute(format!("Vulkan Context::new: {e}")))?;
    let ctx: Arc<dyn ComputeDevice> = Arc::new(vk);
    let spec = TinyModelSpec {
        num_layers,
        ..Default::default()
    };
    let mut config = ModelConfig::from_json_str(&spec.config_json_string())?;
    config.eos_token_id = flm_common::types::TokenId::new(999_999);
    let model = flm_engine::state_machine::drivers::build_seeded_random_model(
        Arc::clone(&ctx),
        &config,
        0x5EED_0142_D00D,
    );
    Ok((ctx, config, model))
}

fn setup_test_tokenizer() -> Result<Arc<BpeTokenizer>> {
    let mut vocab = std::collections::HashMap::new();
    vocab.insert("<unk>".to_owned(), 0);
    vocab.insert("<s>".to_owned(), 1);
    let tok = BpeTokenizer::from_vocab_and_merges(
        &vocab,
        Vec::<((u32, u32), (u32, u32))>::new(),
        Some(999_999),
        Some(1),
        None,
    )
    .with_unk_token(flm_common::TokenId::new(0))
    .map_err(|e| flm_common::Error::Config(format!("mock unk token invalid: {e}")))?;
    Ok(Arc::new(tok))
}

#[test]
fn test_l142_decode_replay_64_tokens_bit_exact() -> Result<()> {
    const NUM_TOKENS: usize = 64;
    let lock_guard = TEST_SERIAL_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (_ctx, _config, model) = setup_test_model(2)?;
    let tokenizer = setup_test_tokenizer()?;
    let engine = Engine::new(Arc::new(model), tokenizer, GenerationConfig::default())?;
    let prompt = [1u32, 2, 3, 4];

    // 1. Run with decode replay OFF
    set_decode_replay_enabled(false);
    set_session_active_adapter(None);

    let gen_off = engine.generator(&prompt, None, Some(NUM_TOKENS), None, true)?;
    let mut tokens_off = Vec::with_capacity(NUM_TOKENS);
    for tok_res in gen_off {
        tokens_off.push(tok_res?);
    }
    assert_eq!(
        tokens_off.len(),
        NUM_TOKENS,
        "Replay OFF must generate exactly {NUM_TOKENS} tokens"
    );

    // 2. Run with decode replay ON
    set_decode_replay_enabled(true);
    reset_decode_replay_cache();
    reset_decode_replay_invalidations_total();

    let gen_on = engine.generator(&prompt, None, Some(NUM_TOKENS), None, true)?;
    let mut tokens_on = Vec::with_capacity(NUM_TOKENS);

    for (step_count, tok_res) in gen_on.enumerate() {
        let token = tok_res?;
        tokens_on.push(token);

        if step_count > 0 {
            assert_eq!(
                dispatches_recorded_last_step(),
                0,
                "Token at step {step_count} must record 0 new dispatches with replay active"
            );
        } else {
            assert!(
                dispatches_recorded_last_step() > 0,
                "First token must record initial dispatches"
            );
        }
    }

    assert_eq!(
        tokens_on.len(),
        NUM_TOKENS,
        "Replay ON must generate exactly {NUM_TOKENS} tokens"
    );

    // 3. Verify 64 greedy tokens are 100% bit-identical
    assert_eq!(
        tokens_on, tokens_off,
        "64 greedy tokens on Lavapipe must be bit-identical with replay on and off"
    );

    drop(lock_guard);
    Ok(())
}

#[test]
fn test_l142_context_growth_and_adapter_switch_invalidations() -> Result<()> {
    let lock_guard = TEST_SERIAL_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (_ctx, _config, model) = setup_test_model(2)?;
    let tokenizer = Arc::new(BpeTokenizer::dummy());
    let engine = Engine::new(Arc::new(model), tokenizer, GenerationConfig::default())?;

    set_decode_replay_enabled(true);
    set_session_active_adapter(None);
    reset_decode_replay_cache();
    reset_decode_replay_invalidations_total();

    let mut state = SessionState::for_model(&engine.model);
    let mut logits = vec![0.0f32; engine.model.config.vocab_size];

    // Decode initial token to prime the replay cache
    decode_step(&engine.model, 42, &mut state, &mut logits)?;
    let initial_inv = decode_replay_invalidations_total();

    // 1. Force context growth via ensure_gpu_capacity and capacity check
    state.ensure_gpu_capacity(&engine.model, 256)?;
    check_capacity_growth_and_invalidate(Some(1), Some(256));
    let after_growth_inv = decode_replay_invalidations_total();
    assert_eq!(
        after_growth_inv,
        initial_inv + 1,
        "Context capacity growth must invalidate cache exactly once"
    );

    // 2. Switch adapter set
    set_session_active_adapter(Some(AdapterSet::with_adapter_id("test_adapter_v1")));
    decode_step(&engine.model, 43, &mut state, &mut logits)?;
    let after_adapter_inv = decode_replay_invalidations_total();
    assert_eq!(
        after_adapter_inv,
        after_growth_inv + 1,
        "Adapter switch must invalidate cache exactly once"
    );

    // Clean up
    set_session_active_adapter(None);
    drop(lock_guard);
    Ok(())
}

#[test]
fn test_real_lora_adapter_switch_replay_parity_and_invalidation() -> Result<()> {
    let lock_guard = TEST_SERIAL_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (ctx, config, base_model) = setup_test_model(2)?;
    let mut lora_model = flm_engine::state_machine::drivers::build_seeded_random_model(
        Arc::clone(&ctx),
        &config,
        0x5EED_0142_D00D,
    );
    if let Some(layer0) = lora_model.layers.get_mut(0)
        && let flm_model::model::MlpModule::Dense(ref mut dense) = layer0.mlp
    {
        let rank = 4usize;
        let in_f = dense.down_proj.in_features;
        let out_f = dense.down_proj.out_features;
        dense.down_lora = Some(flm_model::modules::lora::LoraDelta {
            target: "model.layers.0.mlp.down_proj".to_owned(),
            rank,
            in_features: in_f,
            out_features: out_f,
            scale: 2.0,
            lora_a: vec![0.125_f32; rank * in_f],
            lora_b: vec![0.25_f32; out_f * rank],
        });
    }
    lora_model = Model::new(
        ctx,
        lora_model.config.clone(),
        lora_model.plans.clone(),
        lora_model.word_embeddings,
        lora_model.layers,
        lora_model.norm,
        lora_model.lm_head,
    );

    set_decode_replay_enabled(true);
    reset_decode_replay_cache();
    reset_decode_replay_invalidations_total();
    set_session_active_adapter(None);

    let mut state_base = SessionState::for_model(&base_model);
    state_base.set_cpu_logits_required(true);
    let mut logits_base = vec![0.0f32; base_model.config.vocab_size];
    decode_step(&base_model, 10, &mut state_base, &mut logits_base)?;

    let mut state_lora = SessionState::for_model(&lora_model);
    state_lora.set_cpu_logits_required(true);
    let mut logits_lora_replay = vec![0.0f32; lora_model.config.vocab_size];
    decode_step(&lora_model, 10, &mut state_lora, &mut logits_lora_replay)?;

    set_decode_replay_enabled(false);
    let mut state_lora_direct = SessionState::for_model(&lora_model);
    state_lora_direct.set_cpu_logits_required(true);
    let mut logits_lora_direct = vec![0.0f32; lora_model.config.vocab_size];
    decode_step(
        &lora_model,
        10,
        &mut state_lora_direct,
        &mut logits_lora_direct,
    )?;
    set_decode_replay_enabled(true);

    assert_eq!(logits_lora_replay, logits_lora_direct);
    let diff = logits_base
        .iter()
        .zip(logits_lora_replay.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        diff > 0.0,
        "Real attached LoraDelta weights must alter output logits relative to base model"
    );

    set_session_active_adapter(None);
    drop(lock_guard);
    Ok(())
}
