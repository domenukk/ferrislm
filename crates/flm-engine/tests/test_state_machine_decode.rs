// verification-level: V5
//! Integration tests for explicit state machine decode loop and drivers.
#![cfg(test)]

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use flm_common::{GenerationConfig, LayerIdx, TokenId};
use flm_engine::{
    DecodeStateMachine, DecodeStep, Engine, GpuCompletion, LogitsMut, NativePollCompletion,
    SessionState, StepOutput, decode_step_async, decode_step_async_with_waiter, decode_step_native,
};
use flm_model::{ModelConfig, model::Model};
use flm_stream::{ResidencyManager, SlotPool, StreamOptions, VulkanSlotPool};
use flm_testkit::TinyModelSpec;
use flm_tokenizer::BpeTokenizer;
use gpu_compute::{ComputeDevice, vulkan::Context};

fn create_tiny_model() -> (Arc<dyn ComputeDevice>, ModelConfig, Model) {
    let ctx: Arc<dyn ComputeDevice> =
        Arc::new(Context::new().expect("Vulkan Context::new must succeed in test environment"));
    let spec = TinyModelSpec::default();
    let config = ModelConfig::from_json_str(&spec.config_json_string())
        .expect("TinyModelSpec config JSON must parse");
    let model = flm_engine::state_machine::drivers::build_seeded_random_model(
        Arc::clone(&ctx),
        &config,
        0x5EED_D00D_0002,
    );
    (ctx, config, model)
}

fn setup_streaming_session(
    ctx: &dyn ComputeDevice,
    config: &ModelConfig,
) -> (Arc<dyn SlotPool>, SessionState, SessionState) {
    let stream_options = StreamOptions::default();
    let pool = VulkanSlotPool::from_options(ctx, &stream_options)
        .expect("VulkanSlotPool::from_options must succeed");
    let num_slots = pool.num_slots();
    let slot_pool: Arc<dyn SlotPool> = Arc::new(pool);

    let state_a = SessionState::from_config(config)
        .with_slot_pool(Arc::clone(&slot_pool))
        .with_residency(ResidencyManager::new(num_slots));
    let state_b = SessionState::from_config(config)
        .with_slot_pool(Arc::clone(&slot_pool))
        .with_residency(ResidencyManager::new(num_slots));

    (slot_pool, state_a, state_b)
}

#[derive(Debug, Default)]
struct CountingAsyncWaiter {
    routing_waits: AtomicUsize,
    token_waits: AtomicUsize,
}

impl GpuCompletion for CountingAsyncWaiter {
    async fn await_readback<'a>(
        &'a self,
        device: &'a dyn ComputeDevice,
        ticket: gpu_compute::ReadbackTicket,
    ) -> flm_common::Result<Vec<u8>> {
        let poller = NativePollCompletion::new();
        let bytes = poller.await_readback(device, ticket).await?;
        if bytes.len() == 4 {
            self.token_waits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.routing_waits.fetch_add(1, Ordering::Relaxed);
        }
        Ok(bytes)
    }
}

#[test]
fn test_state_machine_step_by_step_lifecycle() -> flm_common::Result<()> {
    let (ctx, config, model) = create_tiny_model();
    let (slot_pool, mut state, state_unused) = setup_streaming_session(ctx.as_ref(), &config);
    assert!(slot_pool.num_slots() > 0);
    assert_eq!(state_unused.step, 0);

    let mut logits = vec![0.0f32; config.vocab_size];
    let token = 17u32;

    let mut sm = DecodeStateMachine::new(&model, token, &mut state, &mut logits)?;

    assert_eq!(sm.step(), DecodeStep::Record(LayerIdx::new(0)));
    assert!(!sm.is_done());

    // Layer 0 is dense -> advances to Record(1)
    sm.advance_record()?;
    assert_eq!(sm.step(), DecodeStep::Record(LayerIdx::new(1)));

    // Layer 1 is MoE -> records router and submits -> AwaitRouting(1)
    sm.advance_record()?;
    assert_eq!(sm.step(), DecodeStep::AwaitRouting(LayerIdx::new(1)));

    // Suspension Point 1: wait and resolve routing -> AwaitToken
    sm.wait_routing_sync(LayerIdx::new(1))?;
    assert_eq!(sm.step(), DecodeStep::AwaitToken);

    // Suspension Point 2: wait and finalize token -> Done(token)
    sm.wait_token_sync()?;
    assert_eq!(sm.step(), DecodeStep::Done(TokenId::new(token)));
    assert!(sm.is_done());
    drop(sm);
    assert_eq!(state.step, 1);
    assert_eq!(state.token_history, vec![token]);
    Ok(())
}

#[test]
fn test_single_step_native_vs_async_bit_identical() -> flm_common::Result<()> {
    let (ctx, config, model) = create_tiny_model();
    let (slot_pool, mut host_state, mut web_state) = setup_streaming_session(ctx.as_ref(), &config);
    assert!(slot_pool.num_slots() > 0);

    let mut host_logits = vec![0.0f32; config.vocab_size];
    let mut web_logits = vec![0.0f32; config.vocab_size];
    let token = 42u32;

    decode_step_native(&model, token, &mut host_state, &mut host_logits)?;
    futures::executor::block_on(decode_step_async(
        &model,
        token,
        &mut web_state,
        &mut web_logits,
    ))?;

    assert_eq!(host_logits.len(), web_logits.len());
    for (i, (&s, &a)) in host_logits.iter().zip(web_logits.iter()).enumerate() {
        assert_eq!(
            s.to_bits(),
            a.to_bits(),
            "Logit bit mismatch at index {i}: {s} vs {a}"
        );
    }

    assert_eq!(host_state.step, web_state.step);
    assert_eq!(host_state.token_history, web_state.token_history);
    Ok(())
}

#[test]
fn test_multi_token_rollout_sequence_identity() -> flm_common::Result<()> {
    let (ctx, config, model) = create_tiny_model();
    assert!(!ctx.is_lost());
    assert_eq!(config.vocab_size, 256);

    let model_arc = Arc::new(model);
    let tokenizer: Arc<dyn flm_tokenizer::Tokenizer> = Arc::new(BpeTokenizer::dummy());
    let engine = Engine::new(
        model_arc,
        tokenizer,
        GenerationConfig {
            max_new_tokens: Some(8),
            temperature: 0.0,
            ..Default::default()
        },
    )?;

    let prompt = [1u32, 2u32, 3u32];
    let mut host_gen = engine.generator(&prompt, None, Some(8), None, true)?;
    let mut web_gen = engine.generator_async(&prompt, None, Some(8), None, true)?;

    let mut host_tokens = Vec::new();
    let mut web_tokens = Vec::new();

    for tok_res in &mut host_gen {
        let tok = tok_res?;
        host_tokens.push(tok);
    }

    while let Some(tok_res) = futures::executor::block_on(web_gen.next_token()) {
        let tok = tok_res?;
        web_tokens.push(tok);
    }

    assert!(
        !host_tokens.is_empty(),
        "Tokens generated must not be empty"
    );
    assert_eq!(
        host_tokens, web_tokens,
        "Generated token sequences must be identical between native and async drivers"
    );
    Ok(())
}

#[test]
fn test_custom_async_wait_adapter_suspension_points() -> flm_common::Result<()> {
    let (ctx, config, model) = create_tiny_model();
    let (slot_pool, host_state, mut web_state) = setup_streaming_session(ctx.as_ref(), &config);
    assert!(slot_pool.num_slots() > 0);
    assert_eq!(host_state.step, 0);

    let mut web_logits = vec![0.0f32; config.vocab_size];
    let waiter = CountingAsyncWaiter::default();

    futures::executor::block_on(decode_step_async_with_waiter(
        &model,
        7u32,
        &mut web_state,
        &mut web_logits,
        &waiter,
    ))?;

    // 2 layers: Layer 0 dense (0 suspensions), Layer 1 MoE (1 routing suspension)
    assert_eq!(
        waiter.routing_waits.load(Ordering::Relaxed),
        1,
        "Expected exactly 1 routing suspension for 1 MoE layer"
    );
    // Exactly 1 token logits suspension per step
    assert_eq!(
        waiter.token_waits.load(Ordering::Relaxed),
        1,
        "Expected exactly 1 token logits suspension per step"
    );
    Ok(())
}

#[test]
fn test_fast_path_sync_vs_async_bit_identical() -> flm_common::Result<()> {
    let (ctx, config, model) = create_tiny_model();
    assert!(!ctx.is_lost());

    let mut host_state = SessionState::from_config(&config);
    let mut web_state = SessionState::from_config(&config);
    let mut host_logits = vec![0.0f32; config.vocab_size];
    let mut web_logits = vec![0.0f32; config.vocab_size];
    let token = 99u32;

    decode_step_native(&model, token, &mut host_state, &mut host_logits)?;
    futures::executor::block_on(decode_step_async(
        &model,
        token,
        &mut web_state,
        &mut web_logits,
    ))?;

    assert_eq!(host_logits.len(), web_logits.len());
    for (i, (&s, &a)) in host_logits.iter().zip(web_logits.iter()).enumerate() {
        assert_eq!(
            s.to_bits(),
            a.to_bits(),
            "Fast path logit mismatch at {i}: {s} vs {a}"
        );
    }
    Ok(())
}

#[test]
fn test_decode_step_rejects_empty_or_mismatched_logits_slice() {
    let (_ctx, config, model) = create_tiny_model();
    let mut state = SessionState::from_config(&config);
    let mut empty_logits: [f32; 0] = [];
    let res_empty = decode_step_native(&model, 1u32, &mut state, &mut empty_logits);
    assert!(
        matches!(res_empty, Err(flm_common::Error::InvalidShape(_))),
        "decode_step_native must reject empty logits slice with InvalidShape"
    );

    let mut short_logits = vec![0.0f32; config.vocab_size.saturating_sub(1)];
    let res_short = decode_step_native(&model, 1u32, &mut state, &mut short_logits);
    assert!(
        matches!(res_short, Err(flm_common::Error::InvalidShape(_))),
        "decode_step_native must reject wrong-length logits slice with InvalidShape"
    );
}

#[test]
fn test_prefill_intermediate_step_native_lifecycle() -> flm_common::Result<()> {
    let (_ctx, config, model) = create_tiny_model();
    let mut state = SessionState::from_config(&config);
    flm_engine::prefill_intermediate_step_native(&model, 5u32, &mut state)?;
    assert_eq!(state.step, 1);
    assert_eq!(state.token_history, vec![5u32]);
    Ok(())
}

#[test]
fn test_partially_resident_layer_device_lut_zero_miss_mask_fast_path() -> flm_common::Result<()> {
    let (ctx, config, model) = create_tiny_model();
    let (slot_pool, mut state, _) = setup_streaming_session(ctx.as_ref(), &config);

    // Restrict ResidencyManager to `num_hidden_layers * top_k` slots (`2 * 2 = 4` total across 2 layers,
    // so each layer holds at most 2 of its 4 experts and `has_any_miss_in_layer` remains true).
    let partial_slots = config.num_hidden_layers * config.num_experts_per_tok;
    assert!(
        config.num_experts_per_tok < config.num_experts,
        "num_experts_per_tok ({}) must be < num_experts ({})",
        config.num_experts_per_tok,
        config.num_experts
    );
    state = state
        .with_slot_pool(Arc::clone(&slot_pool))
        .with_residency(ResidencyManager::new(partial_slots));

    let mut logits_step1 = vec![0.0f32; config.vocab_size];
    let mut logits_step2 = vec![0.0f32; config.vocab_size];

    // Step 1: misses occur and populate the routed top-k experts for both layers into DeviceResidencyLut.
    decode_step_native(&model, 17u32, &mut state, &mut logits_step1)?;
    let populated_residency = state
        .residency()
        .expect("residency must be present")
        .clone();
    assert!(
        populated_residency
            .device_lut()
            .has_any_miss_in_layer(LayerIdx::new(1), config.num_experts),
        "Layer 1 must remain partially resident (has_any_miss_in_layer == true)"
    );

    // Step 2: replay token 17u32 from step 0 with the populated ResidencyManager so the exact same
    // top-k experts are routed while Layer 1 is still partially resident (`miss_mask == 0` in
    // `router_masks_buf`), exercising the L83.A.4 zero-miss GPU LUT hit path in `wait_routing_sync`.
    let mut state_step2 = SessionState::from_config(&config)
        .with_slot_pool(slot_pool)
        .with_residency(populated_residency);
    let mut sm = DecodeStateMachine::new(&model, 17u32, &mut state_step2, &mut logits_step2)?;
    sm.advance_record()?;
    sm.advance_record()?;
    sm.wait_routing_sync(LayerIdx::new(1))?;
    assert_eq!(
        sm.layer_miss_mask, 0,
        "L83.A.4 zero-miss-mask GPU LUT hit path must skip host repair and leave layer_miss_mask == 0"
    );
    sm.wait_token_sync()?;
    drop(sm);
    assert_eq!(state_step2.step, 1);
    assert_eq!(logits_step1, logits_step2);
    assert!(
        logits_step2.iter().all(|v| v.is_finite()),
        "All logits after L83.A.4 zero-miss-mask decode step must be finite"
    );
    Ok(())
}

#[test]
fn test_prefill_intermediate_async_awaits_token_fence_on_dense_and_moe_models()
-> flm_common::Result<()> {
    const DENSE_SEED: u64 = 0x5EED_D00D_0099;
    const PROMPT_TOKENS: [u32; 4] = [3, 9, 14, 21];

    let ctx: Arc<dyn ComputeDevice> =
        Arc::new(Context::new().expect("Vulkan Context::new must succeed in test environment"));
    let mut dense_config =
        ModelConfig::from_json_str(&TinyModelSpec::default().config_json_string())
            .expect("TinyModelSpec config JSON must parse");
    dense_config.first_k_dense_replace = dense_config.num_hidden_layers;
    dense_config.num_experts = 0;
    dense_config.num_experts_per_tok = 0;
    let dense_model = flm_engine::state_machine::drivers::build_seeded_random_model(
        Arc::clone(&ctx),
        &dense_config,
        DENSE_SEED,
    );
    assert!(
        dense_model
            .plans
            .iter()
            .all(|plan| plan.mlp == flm_common::MlpKind::Dense),
        "dense_model must have exclusively dense MLP layers"
    );

    let mut sync_state = SessionState::from_config(&dense_config);
    let mut async_state = SessionState::from_config(&dense_config);
    let mut sync_logits = vec![0.0f32; dense_config.vocab_size];
    let mut async_logits = vec![0.0f32; dense_config.vocab_size];
    let waiter = CountingAsyncWaiter::default();

    for (idx, &token) in PROMPT_TOKENS.iter().enumerate() {
        let is_intermediate = idx + 1 < PROMPT_TOKENS.len();
        if is_intermediate {
            flm_engine::prefill_intermediate_step_native(&dense_model, token, &mut sync_state)?;
        } else {
            decode_step_native(&dense_model, token, &mut sync_state, &mut sync_logits)?;
        }

        let output = if is_intermediate {
            StepOutput::PrefillIntermediate
        } else {
            StepOutput::Logits(LogitsMut::new(&mut async_logits))
        };
        let mut sm =
            DecodeStateMachine::new_with_output(&dense_model, token, &mut async_state, output)?;
        while !sm.is_done() {
            match sm.step() {
                DecodeStep::Record(_) => sm.advance_record()?,
                DecodeStep::AwaitRouting(layer) => {
                    futures::executor::block_on(sm.wait_routing_async(layer, &waiter))?;
                }
                DecodeStep::AwaitToken => {
                    futures::executor::block_on(sm.wait_token_async(&waiter))?;
                }
                DecodeStep::Done(_) => break,
            }
        }
        drop(sm);

        let profile = async_state
            .last_stage_profile
            .expect("wait_token_async must record last_stage_profile on every token");
        assert_eq!(
            profile.fences, 1,
            "token index {idx} (is_intermediate={is_intermediate}) must record 1 GPU completion fence"
        );
        assert_eq!(
            profile.readbacks, 1,
            "token index {idx} (is_intermediate={is_intermediate}) must record 1 synchronization readback"
        );
    }

    assert_eq!(
        waiter.routing_waits.load(Ordering::Relaxed),
        0,
        "dense model must have 0 MoE routing waits"
    );
    assert_eq!(
        waiter.token_waits.load(Ordering::Relaxed),
        PROMPT_TOKENS.len(),
        "wait_token_async must await out_token_id_buf 4-byte fence on every intermediate and final token"
    );
    assert_eq!(sync_state.step, async_state.step);
    assert_eq!(sync_state.token_history, async_state.token_history);
    for (i, (&s, &a)) in sync_logits.iter().zip(async_logits.iter()).enumerate() {
        assert_eq!(
            s.to_bits(),
            a.to_bits(),
            "Dense multi-token async prefill logit mismatch at index {i}: {s} vs {a}"
        );
    }

    // Also verify MoE streaming session intermediate prefill awaits the 4-byte token fence.
    let (_moe_ctx, moe_config, moe_model) = create_tiny_model();
    let (_slot_pool, _unused, mut moe_async_state) =
        setup_streaming_session(moe_model.context.as_ref(), &moe_config);
    let moe_waiter = CountingAsyncWaiter::default();
    let mut moe_sm = DecodeStateMachine::new_with_output(
        &moe_model,
        PROMPT_TOKENS[0],
        &mut moe_async_state,
        StepOutput::PrefillIntermediate,
    )?;
    while !moe_sm.is_done() {
        match moe_sm.step() {
            DecodeStep::Record(_) => moe_sm.advance_record()?,
            DecodeStep::AwaitRouting(layer) => {
                futures::executor::block_on(moe_sm.wait_routing_async(layer, &moe_waiter))?;
            }
            DecodeStep::AwaitToken => {
                futures::executor::block_on(moe_sm.wait_token_async(&moe_waiter))?;
            }
            DecodeStep::Done(_) => break,
        }
    }
    drop(moe_sm);
    assert_eq!(
        moe_waiter.token_waits.load(Ordering::Relaxed),
        1,
        "MoE intermediate prefill step must also await out_token_id_buf 4-byte completion fence"
    );
    Ok(())
}
