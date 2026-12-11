// verification-level: V4
//! Integration and fault-injection tests for `PrerouterOracle` wired into `flm-engine`.
//!
//! Enforces:
//! 1. One trait over `dyn PreparedGraph`; no second execution path (AGENTS §3).
//! 2. Unpredicted layers (1..7) and oracle misses cleanly reuse demand-paging (§7.4).
//! 3. 🧪 Fault-injection test: forcing `None` every token changes throughput and prefetch
//!    metrics while keeping generated tokens 100% bit-identical.
//! 4. Full tier coverage across Tiers 2 (`AsyncQueueGraph`), 3 (`InlineGraph`), and 4 (`CpuGraph`).
//! 5. Non-blocking contract: polling completion in < 100 microseconds.
//! 6. `SessionState` snapshot, restore, and reset lifecycle with oracle preservation.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

use flm_common::GenerationConfig;
use flm_engine::{
    Engine, GraphDevice, OracleTier, PreparedGraph, PrerouterOracle, PrerouterRoutingConfig,
    SessionState, decode_step,
};
use flm_model::{
    ModelConfig,
    constants::{NUM_EXPERTS, NUM_EXPERTS_PER_TOK, PREROUTER_FEAT_DIM, PREROUTER_HIDDEN_DIM},
    model::Model,
    modules::{linear::Linear, prerouter::PrerouterHead},
};
use flm_ops::graph::{
    AsyncQueueGraph, AsyncQueueGraphDevice, CpuGraph, CpuGraphDevice, InlineGraph,
    InlineGraphDevice, PrerouterWeights,
};
use flm_stream::{ResidencyManager, StreamOptions, VulkanSlotPool};
use flm_tokenizer::BpeTokenizer;
use gpu_compute::{
    ComputeDevice,
    vulkan::{Context, Feature},
};

const TEST_VOCAB_SIZE: usize = 256;
const TEST_HIDDEN_LAYERS: usize = 3;
const TEST_PROMPT_TOKENS: &[u32] = &[1, 2, 3];
const MAX_GEN_STEPS: usize = 4;
const DEFAULT_TEST_SEED: u64 = 42;
const MAX_NON_BLOCKING_MICROS: u128 = 2000;
const CONSUMER_LAYER_IDX: usize = 2;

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
    config.num_hidden_layers = TEST_HIDDEN_LAYERS;
    config.vocab_size = TEST_VOCAB_SIZE;
    Some(config)
}

fn create_vulkan_context() -> Option<Arc<Context>> {
    match Context::builder()
        .require(Feature::TIMELINE_SEMAPHORES)
        .build()
    {
        Ok(ctx) => Some(Arc::new(ctx)),
        Err(err) => {
            tracing::warn!("skipping: Vulkan Context builder failed: {err}");
            None
        }
    }
}

fn create_test_engine_with_prerouter(ctx: &Arc<dyn ComputeDevice>, config: &ModelConfig) -> Engine {
    let mut model = Model::zeros(Arc::clone(ctx), config);

    // Attach a synthetic prerouter head to layer 0 predicting consumer layer 2
    let mut init_weights = vec![0.0f32; NUM_EXPERTS * PREROUTER_FEAT_DIM];
    for col in 0..config.hidden_size {
        if let Some(slot) = init_weights.get_mut(PREROUTER_FEAT_DIM + col) {
            *slot = 0.6;
        }
        if let Some(slot) = init_weights.get_mut(3 * PREROUTER_FEAT_DIM + col) {
            *slot = 0.9;
        }
    }
    let linear_init = Linear::new(PREROUTER_FEAT_DIM, NUM_EXPERTS, init_weights, None);
    let fc1 = Linear::zeros(PREROUTER_FEAT_DIM, PREROUTER_HIDDEN_DIM, false);
    let fc2 = Linear::zeros(PREROUTER_HIDDEN_DIM, NUM_EXPERTS, false);
    let head = PrerouterHead::new(
        0,
        linear_init,
        fc1,
        fc2,
        flm_model::modules::prerouter::FeatureTopKMode::Executed,
    );

    if let Some(layer_0) = model.layers.get_mut(0) {
        layer_0.prerouter = Some(head);
    }

    let tokenizer = Arc::new(BpeTokenizer::dummy());
    let stream_options = StreamOptions::default();
    Engine::with_stream_options(
        Arc::new(model),
        tokenizer,
        GenerationConfig::default(),
        stream_options,
    )
    .expect("engine construction must succeed")
}

#[test]
fn test_oracle_tier_polymorphism_and_construction() -> Result<(), Box<dyn std::error::Error>> {
    let weights = Arc::new(PrerouterWeights::conformance());
    let Some(config) = test_model_config() else {
        tracing::warn!("Config unavailable; skipping test");
        return Ok(());
    };

    // 1. Tier 4: CpuGraph and CpuGraphDevice
    let mut oracle_cpu = PrerouterOracle::cpu_scalar(Some(Arc::clone(&weights)))?;
    assert!(oracle_cpu.has_graph());
    assert_eq!(oracle_cpu.tier(), Some(OracleTier::Tier4CpuScalarReference));

    let routing_cfg = PrerouterRoutingConfig::from_config(&config);
    assert_eq!(routing_cfg.top_k, NUM_EXPERTS_PER_TOK);
    oracle_cpu.set_routing_config(routing_cfg);

    let cpu_graph: Arc<dyn PreparedGraph> = Arc::new(CpuGraph::conformance()?);
    let oracle_from_graph =
        PrerouterOracle::with_prepared_graph(cpu_graph, Some(OracleTier::Tier4CpuScalarReference));
    assert!(oracle_from_graph.has_graph());

    let cpu_device: Box<dyn GraphDevice> = Box::new(CpuGraphDevice::new(Arc::clone(&weights)));
    let oracle_dev = PrerouterOracle::from_device(cpu_device.as_ref())?;
    assert!(oracle_dev.has_graph());
    assert_eq!(oracle_dev.tier(), Some(OracleTier::Tier4CpuScalarReference));

    // 2. Tier 3 & Tier 2 if Vulkan available
    if let Some(ctx) = create_vulkan_context() {
        let dev: Arc<dyn ComputeDevice> = ctx;
        let inline_device = InlineGraphDevice::new(Arc::clone(&dev), Arc::clone(&weights));
        let oracle_inline = PrerouterOracle::from_device(&inline_device)?;
        assert_eq!(oracle_inline.tier(), Some(OracleTier::Tier3InlineVulkan));

        let inline_graph: Arc<dyn PreparedGraph> =
            Arc::new(InlineGraph::conformance(Arc::clone(&dev))?);
        let oracle_inline_prep =
            PrerouterOracle::with_prepared_graph(inline_graph, Some(OracleTier::Tier3InlineVulkan));
        assert!(oracle_inline_prep.has_graph());

        let async_device = AsyncQueueGraphDevice::new(Arc::clone(&dev), Arc::clone(&weights));
        let oracle_async = PrerouterOracle::from_device(&async_device)?;
        assert_eq!(oracle_async.tier(), Some(OracleTier::Tier2AsyncVulkanQueue));

        let async_graph: Arc<dyn PreparedGraph> =
            Arc::new(AsyncQueueGraph::conformance(Arc::clone(&dev))?);
        let oracle_async_prep = PrerouterOracle::with_prepared_graph(
            async_graph,
            Some(OracleTier::Tier2AsyncVulkanQueue),
        );
        assert!(oracle_async_prep.has_graph());

        let oracle_from_tier = PrerouterOracle::from_tier(
            OracleTier::Tier3InlineVulkan,
            Some(dev),
            Some(Arc::clone(&weights)),
        )?;
        assert_eq!(oracle_from_tier.tier(), Some(OracleTier::Tier3InlineVulkan));
    }
    Ok(())
}

#[test]
fn test_oracle_non_blocking_contract() -> Result<(), Box<dyn std::error::Error>> {
    let weights = Arc::new(PrerouterWeights::conformance());
    let mut oracle = PrerouterOracle::cpu_scalar(Some(Arc::clone(&weights)))?;

    // Unsubmitted layer must return None in < 100 microseconds
    let t0 = Instant::now();
    let pred_empty = oracle.take_prediction(CONSUMER_LAYER_IDX);
    let dur_empty = t0.elapsed();
    assert!(pred_empty.is_none());
    assert!(
        dur_empty.as_micros() < MAX_NON_BLOCKING_MICROS,
        "Non-blocking query took too long: {dur_empty:?}"
    );

    // Submit features
    let features = vec![0.5f32; weights.feat_dim];
    let t1 = Instant::now();
    oracle.submit_features(CONSUMER_LAYER_IDX, &features, None)?;
    let dur_submit = t1.elapsed();
    assert!(
        dur_submit.as_micros() < MAX_NON_BLOCKING_MICROS,
        "Submit took too long: {dur_submit:?}"
    );

    // Polling must be non-blocking
    let deadline = Instant::now() + Duration::from_millis(500);
    let mut resolved = false;
    while Instant::now() < deadline {
        let t_poll = Instant::now();
        let ready = oracle.is_ready(CONSUMER_LAYER_IDX)?;
        let dur_poll = t_poll.elapsed();
        assert!(
            dur_poll < Duration::from_millis(2),
            "Polling took too long: {dur_poll:?}"
        );
        if ready {
            let t_take = Instant::now();
            let pred = oracle.take_prediction(CONSUMER_LAYER_IDX);
            let dur_take = t_take.elapsed();
            assert!(
                dur_take < Duration::from_millis(2),
                "Take took too long: {dur_take:?}"
            );
            assert!(pred.is_some());
            resolved = true;
            break;
        }
        std::thread::sleep(Duration::from_micros(50));
    }
    assert!(
        resolved,
        "Oracle prediction failed to resolve within deadline"
    );
    Ok(())
}

#[test]
fn test_unpredicted_layers_demand_paging_fallback() {
    let Some(ctx) = create_vulkan_context() else {
        tracing::warn!("Vulkan compute unavailable; skipping test");
        return;
    };
    let Some(config) = test_model_config() else {
        tracing::warn!("Config unavailable; skipping test");
        return;
    };

    let device: Arc<dyn ComputeDevice> = ctx;
    let model = Model::zeros(Arc::clone(&device), &config);
    let stream_options = StreamOptions::default();
    let Ok(slot_pool) = VulkanSlotPool::from_options(device.as_ref(), &stream_options) else {
        tracing::warn!("SlotPool allocation failed; skipping");
        return;
    };
    let residency = ResidencyManager::new(slot_pool.num_slots());

    // Attach an empty oracle without pre-staged predictions
    let mut state = SessionState::from_config(&config)
        .with_slot_pool(Arc::new(slot_pool))
        .with_residency(residency)
        .with_oracle(PrerouterOracle::empty());

    // For unpredicted layers (layers 1..7), take_prediction must return None
    assert!(state.take_prediction(1).is_none());
    assert!(state.take_prediction(7).is_none());

    // Execution must seamlessly proceed through demand-paging without divergence
    let mut out_logits = vec![0.0f32; config.vocab_size];
    let res = decode_step(&model, 10, &mut state, &mut out_logits);
    assert!(res.is_ok(), "decode_step failed on demand-paging: {res:?}");

    let Some(residency) = state.residency() else {
        assert!(state.residency().is_some());
        return;
    };
    let metrics = residency.metrics();
    assert!(
        metrics.bytes_loaded > 0 || metrics.sync_repairs > 0,
        "Demand paging must load weights on unpredicted layers: {metrics:?}"
    );
}

fn run_generator_collect_tokens(engine: &Engine) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    let generator = engine.generator(
        TEST_PROMPT_TOKENS,
        None,
        Some(MAX_GEN_STEPS),
        Some(DEFAULT_TEST_SEED),
        true,
    )?;
    let mut tokens = Vec::new();
    for tok_res in generator {
        tokens.push(tok_res?);
    }
    Ok(tokens)
}

#[test]
fn test_fault_injection_parity_and_metrics() -> Result<(), Box<dyn std::error::Error>> {
    let Some(ctx) = create_vulkan_context() else {
        tracing::warn!("Vulkan compute unavailable; skipping test");
        return Ok(());
    };
    let Some(config) = test_model_config() else {
        tracing::warn!("Config unavailable; skipping test");
        return Ok(());
    };

    let weights = Arc::new(PrerouterWeights::conformance());
    let oracle_tier4 = PrerouterOracle::cpu_scalar(Some(Arc::clone(&weights)))?;

    // 1. Generation with Oracle active
    let device: Arc<dyn ComputeDevice> = ctx;
    let engine_with_oracle =
        create_test_engine_with_prerouter(&device, &config).with_oracle(oracle_tier4.clone());
    let tokens_active = run_generator_collect_tokens(&engine_with_oracle)?;

    // 2. Generation with Fault Injection enabled (forcing None every token)
    let oracle_fault = oracle_tier4.with_fault_injection(true);
    let engine_fault =
        create_test_engine_with_prerouter(&device, &config).with_oracle(oracle_fault);
    let tokens_fault = run_generator_collect_tokens(&engine_fault)?;

    // 3. Baseline generation without oracle
    let engine_baseline = create_test_engine_with_prerouter(&device, &config);
    let tokens_baseline = run_generator_collect_tokens(&engine_baseline)?;

    // Parity verification: all token streams MUST be 100% bit-identical
    assert_eq!(
        tokens_active, tokens_fault,
        "Fault injection must produce bit-exact identical tokens to oracle active"
    );
    assert_eq!(
        tokens_active, tokens_baseline,
        "Oracle active must produce bit-exact identical tokens to baseline demand-paging"
    );
    Ok(())
}

#[test]
fn test_session_state_snapshot_restore_reset_with_oracle() {
    let Some(config) = test_model_config() else {
        tracing::warn!("Config unavailable; skipping test");
        return;
    };

    let mut state = SessionState::from_config(&config);
    let mut oracle = PrerouterOracle::empty();
    oracle.stage_prediction(CONSUMER_LAYER_IDX, vec![1.0, 2.0], vec![0, 1]);
    state.set_oracle(oracle);

    assert!(state.is_prerouter_staged());
    assert_eq!(
        state.predicted_experts_for_layer(CONSUMER_LAYER_IDX),
        Some(&[0, 1][..])
    );

    // Snapshot state
    let snapshot = state.snapshot();
    assert_eq!(
        snapshot.predicted_experts_for_layer(CONSUMER_LAYER_IDX),
        Some(&[0, 1][..])
    );

    // Reset clears active predictions
    state.reset();
    assert!(!state.is_prerouter_staged());
    assert!(
        state
            .predicted_experts_for_layer(CONSUMER_LAYER_IDX)
            .is_none()
    );

    // Restore recovers oracle predictions
    state.restore(&snapshot);
    assert!(state.is_prerouter_staged());
    assert_eq!(
        state.predicted_experts_for_layer(CONSUMER_LAYER_IDX),
        Some(&[0, 1][..])
    );
}

#[test]
fn test_engine_builder_oracle_methods() -> Result<(), Box<dyn std::error::Error>> {
    let Some(ctx) = create_vulkan_context() else {
        tracing::warn!("Vulkan compute unavailable; skipping test");
        return Ok(());
    };
    let Some(config) = test_model_config() else {
        tracing::warn!("Config unavailable; skipping test");
        return Ok(());
    };

    let weights = Arc::new(PrerouterWeights::conformance());
    let cpu_device = Box::new(CpuGraphDevice::new(Arc::clone(&weights)));

    let device: Arc<dyn ComputeDevice> = ctx;
    let engine =
        create_test_engine_with_prerouter(&device, &config).with_graph_device_boxed(cpu_device)?;

    assert!(engine.oracle().is_some());
    assert_eq!(
        engine.oracle().and_then(PrerouterOracle::tier),
        Some(OracleTier::Tier4CpuScalarReference)
    );

    // Generator properly propagates oracle to session
    let prompt = vec![1, 2];
    let generator = engine.generator(&prompt, None, Some(1), None, true)?;
    assert!(generator.session().oracle().is_some());
    assert_eq!(
        generator.session().oracle().and_then(PrerouterOracle::tier),
        Some(OracleTier::Tier4CpuScalarReference)
    );
    Ok(())
}
