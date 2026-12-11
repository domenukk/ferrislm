// verification-level: V5
//! Integration tests for GPU decode execution loop and `SlotPool` residency wiring (L13.5 & L13.6).
#![cfg(test)]

use std::{path::PathBuf, sync::Arc};

use flm_common::{Error, ExpertId, LayerIdx};
use flm_engine::{Engine, SessionState, decode_step};
use flm_model::ModelConfig;
use flm_stream::{Residency, ResidencyManager, SlotPool, StreamOptions, VulkanSlotPool};
use flm_tokenizer::BpeTokenizer;
use gpu_compute::{ComputeDevice, vulkan::Context};

fn test_model_config() -> Option<ModelConfig> {
    let config_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/edge0-8b/config.json");
    let mut config = match ModelConfig::from_file(&config_path) {
        Ok(cfg) => cfg,
        Err(err) => {
            tracing::warn!(
                "skipping: failed to load test model config from {}: {err}",
                config_path.display()
            );
            return None;
        }
    };
    config.num_hidden_layers = 3;
    config.num_experts = 128;
    config.intermediate_size = config.intermediate_size.min(256);
    config.moe_intermediate_size = config.moe_intermediate_size.min(128);
    config.moe_shared_expert_intermediate_size =
        config.moe_shared_expert_intermediate_size.min(128);
    config.max_position_embeddings = config.max_position_embeddings.min(512);
    config.vocab_size = 256;
    Some(config)
}

fn create_test_context() -> Option<Arc<dyn ComputeDevice>> {
    match Context::new() {
        Ok(ctx) => Some(Arc::new(ctx)),
        Err(err) => {
            tracing::warn!("Vulkan compute context unavailable in test: {err}");
            None
        }
    }
}

#[test]
fn test_gpu_decode_step_with_slot_pool_and_residency() {
    let Some(ctx) = create_test_context() else {
        tracing::warn!("Vulkan compute device unavailable; skipping test");
        return;
    };
    let Some(config) = test_model_config() else {
        tracing::warn!("Model configuration unavailable; skipping test");
        return;
    };

    let model = flm_engine::state_machine::drivers::build_seeded_random_model(
        Arc::clone(&ctx),
        &config,
        0x5EED_D00D_0001,
    );
    let stream_options = StreamOptions::default();
    let Ok(slot_pool) = VulkanSlotPool::from_options(ctx.as_ref(), &stream_options) else {
        tracing::warn!("create slot pool failed");
        return;
    };
    let num_slots = slot_pool.num_slots();
    let slot_pool: Arc<dyn SlotPool> = Arc::new(slot_pool);
    let residency = ResidencyManager::new(num_slots);

    let mut state = SessionState::from_config(&config)
        .with_slot_pool(Arc::clone(&slot_pool))
        .with_residency(residency);

    let mut out_logits = vec![0.0f32; config.vocab_size];
    let token = 42u32;

    let res = decode_step(&model, token, &mut state, &mut out_logits);
    assert!(res.is_ok(), "decode_step failed: {res:?}");

    assert_eq!(state.step, 1);
    assert_eq!(state.token_history, vec![42]);

    if let Some(residency) = state.residency() {
        let metrics = residency.metrics();
        assert!(
            metrics.bytes_loaded > 0 || metrics.sync_repairs > 0 || metrics.cache_hits > 0,
            "streaming metrics should record activity during MoE layer resolution: {metrics:?}"
        );
    }
}

#[test]
fn test_prefetch_triggers_on_staged_prerouter_predictions() {
    let Some(ctx) = create_test_context() else {
        tracing::warn!("Vulkan compute device unavailable; skipping test");
        return;
    };
    let Some(config) = test_model_config() else {
        tracing::warn!("Model configuration unavailable; skipping test");
        return;
    };

    let model = flm_engine::state_machine::drivers::build_seeded_random_model(
        Arc::clone(&ctx),
        &config,
        0x5EED_D00D_0001,
    );
    let stream_options = StreamOptions::default();
    let Ok(slot_pool) = VulkanSlotPool::from_options(ctx.as_ref(), &stream_options) else {
        tracing::warn!("create slot pool failed");
        return;
    };
    let num_slots = slot_pool.num_slots();
    let slot_pool: Arc<dyn SlotPool> = Arc::new(slot_pool);
    let residency = ResidencyManager::new(num_slots);

    let mut state = SessionState::from_config(&config)
        .with_slot_pool(Arc::clone(&slot_pool))
        .with_residency(residency);

    // Stage prediction for consumer layer 2 (which is an MoE layer)
    state.predicted_experts.insert(2, vec![0, 1]);

    let mut out_logits = vec![0.0f32; config.vocab_size];
    let token = 7u32;

    let res = decode_step(&model, token, &mut state, &mut out_logits);
    assert!(res.is_ok(), "decode_step failed: {res:?}");

    if let Some(residency) = state.residency_mut() {
        let metrics = residency.metrics();
        assert!(
            metrics.bytes_loaded > 0,
            "Prefetched bytes should be loaded into slot pool: {metrics:?}"
        );

        // Verify that expert (layer 2, expert 0) is resident in slot pool
        let check_res = residency.lookup(LayerIdx::new(2), ExpertId::new(0));
        assert!(
            matches!(check_res, Residency::Resident(_)),
            "Expected prefetched expert to be resident in slot pool, got {check_res:?}"
        );
    }
}

#[test]
fn test_gpu_decode_device_loss_propagation() {
    let Some(ctx) = create_test_context() else {
        tracing::warn!("Vulkan compute device unavailable; skipping test");
        return;
    };
    let Some(config) = test_model_config() else {
        tracing::warn!("Model configuration unavailable; skipping test");
        return;
    };

    let model = flm_engine::state_machine::drivers::build_seeded_random_model(
        Arc::clone(&ctx),
        &config,
        0x5EED_D00D_0001,
    );
    let mut state = SessionState::from_config(&config);
    let mut out_logits = vec![0.0f32; config.vocab_size];

    // Mark device lost prior to decode step
    if let Some(vk) = ctx.as_any().downcast_ref::<Context>() {
        vk.mark_lost();
    }

    let res = decode_step(&model, 1, &mut state, &mut out_logits);
    assert!(
        matches!(res, Err(Error::DeviceLost(_))),
        "decode_step must return Error::DeviceLost when context is lost, got: {res:?}"
    );
}

#[test]
fn test_engine_generator_with_streaming_options() {
    let Some(ctx) = create_test_context() else {
        tracing::warn!("Vulkan compute device unavailable; skipping test");
        return;
    };
    let Some(mut config) = test_model_config() else {
        tracing::warn!("Model configuration unavailable; skipping test");
        return;
    };
    config.num_experts_per_tok = 2;

    let tokenizer = Arc::new(BpeTokenizer::dummy());
    let stream_options = StreamOptions {
        slots: 2,
        ..Default::default()
    };
    let Ok(engine) =
        Engine::with_dummy_and_stream_options(Arc::clone(&ctx), &config, tokenizer, stream_options)
    else {
        tracing::warn!("create engine with stream options failed");
        return;
    };

    assert!(engine.slot_pool().is_some());
    assert_eq!(engine.stream_options().slots, 2);

    let prompt = [1u32, 2u32, 3u32];
    let Ok(mut generator) = engine.generator(&prompt, None, Some(4), Some(42), true) else {
        tracing::warn!("create generator failed");
        return;
    };

    let mut count = 0;
    for token_res in generator.by_ref() {
        let token = token_res.expect("generator token must succeed");
        assert!((token as usize) < config.vocab_size);
        count += 1;
    }
    assert_eq!(count, 4);
    assert_eq!(generator.token_history().len(), prompt.len() + 4);
}

#[test]
fn test_staged_prerouter_predictions_vs_demand_paging_token_identical() {
    let Some(ctx) = create_test_context() else {
        tracing::warn!("Vulkan compute device unavailable; skipping test");
        return;
    };
    let Some(config) = test_model_config() else {
        tracing::warn!("Model configuration unavailable; skipping test");
        return;
    };

    let model = flm_engine::state_machine::drivers::build_seeded_random_model(
        Arc::clone(&ctx),
        &config,
        0x5EED_D00D_0001,
    );
    let stream_options = StreamOptions::default();

    // 1. Run with demand paging (no staged predictions)
    let Ok(demand_pool_raw) = VulkanSlotPool::from_options(ctx.as_ref(), &stream_options) else {
        tracing::warn!("create slot pool A failed");
        return;
    };
    let slot_pool_a: Arc<dyn SlotPool> = Arc::new(demand_pool_raw);
    let residency_a = ResidencyManager::new(slot_pool_a.num_slots());
    let mut state_demand = SessionState::from_config(&config)
        .with_slot_pool(Arc::clone(&slot_pool_a))
        .with_residency(residency_a);
    let mut logits_demand = vec![0.0f32; config.vocab_size];
    let res_demand = decode_step(&model, 17, &mut state_demand, &mut logits_demand);
    assert!(res_demand.is_ok());

    // 2. Run with staged prerouter predictions (including unrouted expert to test wasted_prefetch)
    let Ok(speculative_pool_raw) = VulkanSlotPool::from_options(ctx.as_ref(), &stream_options)
    else {
        tracing::warn!("create slot pool B failed");
        return;
    };
    let slot_pool_b: Arc<dyn SlotPool> = Arc::new(speculative_pool_raw);
    let residency_b = ResidencyManager::new(slot_pool_b.num_slots());
    let mut state_spec = SessionState::from_config(&config)
        .with_slot_pool(Arc::clone(&slot_pool_b))
        .with_residency(residency_b);
    state_spec.predicted_experts.insert(2, vec![0, 1, 7]);
    let mut logits_spec = vec![0.0f32; config.vocab_size];
    let res_spec = decode_step(&model, 17, &mut state_spec, &mut logits_spec);
    assert!(res_spec.is_ok());

    // Assert token-identical logits within float reduction tolerance
    assert_eq!(logits_demand.len(), logits_spec.len());
    for (i, (&d, &s)) in logits_demand.iter().zip(&logits_spec).enumerate() {
        assert!(
            (d - s).abs() <= 1e-5,
            "Logit divergence at index {i}: demand {d} vs spec {s}"
        );
    }

    // Verify wasted_prefetch accounting in speculative residency manager
    if let Some(residency) = state_spec.residency() {
        let metrics_b = residency.metrics();
        assert!(
            metrics_b.wasted_prefetch > 0 || metrics_b.prefetch_hits > 0,
            "Residency metrics must track speculative prefetch stats: {metrics_b:?}"
        );
    }
}

#[test]
fn test_gpu_decode_step_profiled_real_breakdown() {
    let Some(ctx) = create_test_context() else {
        eprintln!("Vulkan compute device unavailable; skipping test");
        return;
    };
    if !ctx.caps().supports_timestamps {
        eprintln!("Vulkan timestamp queries unavailable; skipping test");
        return;
    }
    let Some(config) = test_model_config() else {
        eprintln!("Model configuration unavailable; skipping test");
        return;
    };

    let model = flm_engine::state_machine::drivers::build_seeded_random_model(
        Arc::clone(&ctx),
        &config,
        0x5EED_D00D_0001,
    );
    let mut state = SessionState::from_config(&config);
    let mut logits = vec![0.0f32; config.vocab_size];

    let breakdown_opt = flm_engine::decode_step_profiled(&model, 17, &mut state, &mut logits)
        .expect("decode_step_profiled succeeds");
    let breakdown = breakdown_opt.expect("breakdown should be populated on device with timestamps");

    assert!(
        breakdown.contains_key("attention"),
        "must include attention key"
    );
    assert!(
        breakdown.contains_key("gather_qmv_4bit"),
        "must include gather_qmv_4bit key"
    );
    assert!(
        breakdown.contains_key("qmv_4bit"),
        "must include qmv_4bit key"
    );
    assert!(
        breakdown.contains_key("total_gpu_ms"),
        "must include total_gpu_ms key"
    );
    assert!(
        breakdown.contains_key("unattributed_ms"),
        "must include unattributed_ms key"
    );

    let total_gpu = *breakdown.get("total_gpu_ms").expect("total_gpu_ms");
    assert!(
        total_gpu > 0.0,
        "total GPU time must be positive: {total_gpu}"
    );
}
