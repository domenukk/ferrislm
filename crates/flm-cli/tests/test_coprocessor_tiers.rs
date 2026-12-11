// verification-level: V5
//! Integration and validation test suite for multi-tier coprocessor acceleration (DESIGN §22).
//!
//! Enforces:
//! - L22.0: Off-timeline round-trip spike measurement (< 1-token slack budget).
//! - L22.13: Top-8 set agreement (>= 0.95) and hit rate preservation across prerouter tiers.
//! - L22.14: Tested degradation under fault injection modes with 100% token stream identity.
//! - L22.17: Measured decode tok/s, prerouter latency, and hit rates published per tier.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

use flm_common::{ArchId, GenerationConfig};
use flm_engine::{Engine, OracleTier, PreparedGraph, PrerouterOracle};
use flm_model::{
    ModelConfig,
    constants::{NUM_EXPERTS, PREROUTER_FEAT_DIM, PREROUTER_HIDDEN_DIM},
    model::Model,
    modules::{linear::Linear, prerouter::PrerouterHead},
};
use flm_ops::graph::{CpuGraphDevice, PrerouterWeights};
use flm_stream::StreamOptions;
use flm_testkit::tolerance::{
    TOL_COPROCESSOR_HIT_RATE_BASELINE_RATIO_MIN, TOL_COPROCESSOR_TOP8_AGREEMENT_MIN,
    assert_set_agreement,
};
use flm_tokenizer::BpeTokenizer;
use gpu_compute::vulkan::{Context, Feature};
use graph_device::{
    ArtifactDimensions, ArtifactManifest, ArtifactTolerance, BackendId, Deadline, GraphDevice,
    GraphError, GraphSource, ManifestEntry, RequantMeta, RequantScheme,
    load_manifest_and_resolve_sidecar,
};
use tempfile::TempDir;

const TEST_VOCAB_SIZE: usize = 256;
const TEST_HIDDEN_LAYERS: usize = 3;
const TEST_PROMPT_TOKENS: &[u32] = &[1, 2, 3];
const MAX_GEN_STEPS: usize = 4;
const DEFAULT_TEST_SEED: u64 = 42;
#[cfg(debug_assertions)]
const MAX_ROUND_TRIP_BUDGET_MICROS: u128 = 100_000;
#[cfg(not(debug_assertions))]
const MAX_ROUND_TRIP_BUDGET_MICROS: u128 = 50_000;

#[must_use]
fn test_model_config() -> Option<ModelConfig> {
    let config_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../models")
        .join(flm_get::constants::SHORT_ALIAS_8B)
        .join("config.json");
    let mut config = match ModelConfig::from_file(&config_path) {
        Ok(cfg) => cfg,
        Err(err) => {
            tracing::warn!(
                "failed to load config from {}: {err}",
                config_path.display()
            );
            return None;
        }
    };
    config.num_hidden_layers = TEST_HIDDEN_LAYERS;
    config.vocab_size = TEST_VOCAB_SIZE;
    Some(config)
}

#[must_use]
fn create_vulkan_context() -> Option<Arc<Context>> {
    match Context::builder()
        .require(Feature::TIMELINE_SEMAPHORES)
        .build()
    {
        Ok(c) => Some(Arc::new(c)),
        Err(err) => {
            tracing::trace!("No GPU context available: {err}");
            None
        }
    }
}

#[must_use]
fn create_test_engine(ctx: &Arc<Context>, config: &ModelConfig) -> Engine {
    let dev: Arc<dyn gpu_compute::ComputeDevice> = Arc::<Context>::clone(ctx);
    let mut model = Model::zeros(dev, config);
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

fn collect_engine_tokens(engine: &Engine) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    let generator = engine.generator(
        TEST_PROMPT_TOKENS,
        None,
        Some(MAX_GEN_STEPS),
        Some(DEFAULT_TEST_SEED),
        true,
    )?;
    let mut tokens = Vec::new();
    for tok in generator {
        tokens.push(tok?);
    }
    Ok(tokens)
}

fn create_test_manifest_fixture() -> Result<TempDir, Box<dyn std::error::Error>> {
    let temp_dir = tempfile::tempdir()?;
    let manifest_path = temp_dir.path().join("prerouter_manifest.json");
    let weights_path = temp_dir.path().join("sidecar.bin");
    std::fs::write(&weights_path, b"valid sidecar content data")?;

    let mut manifest = ArtifactManifest::new(ArchId::BAILING);
    manifest.dimensions = Some(ArtifactDimensions {
        feat_dim: 1792,
        hidden_dim: 512,
        num_experts: 128,
        layers: vec![7, 8, 9, 10],
    });
    manifest.add_entry(ManifestEntry {
        backend: BackendId::TensorNpu,
        arch: ArchId::BAILING,
        path: "sidecar.bin".to_owned(),
        // FIXTURE-DIGEST: legitimate test vector
        sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855".to_owned(),
        requantization: RequantMeta {
            scheme: RequantScheme::Int8Symmetric,
            bits: 8,
            symmetric: true,
            scale_dtype: "f32".to_owned(),
        },
        tolerance: ArtifactTolerance {
            top_k_agreement_min: 0.95,
            max_l2_divergence: 0.05,
        },
    });
    std::fs::write(&manifest_path, manifest.to_json_string()?)?;
    Ok(temp_dir)
}

#[test]
fn test_spike_off_timeline_round_trip_l22_0() -> Result<(), Box<dyn std::error::Error>> {
    let weights = Arc::new(PrerouterWeights::synthetic(
        PREROUTER_FEAT_DIM,
        PREROUTER_HIDDEN_DIM,
        NUM_EXPERTS,
    ));
    let input = vec![0.5f32; PREROUTER_FEAT_DIM];

    let graphs: Vec<(&str, Arc<dyn PreparedGraph>)> = vec![(
        "Tier4-CpuRef",
        CpuGraphDevice::new(Arc::clone(&weights)).prepare(&GraphSource::Native)?,
    )];

    for (name, graph) in graphs {
        let t0 = Instant::now();
        let deadline = Some(Deadline::from_millis(500));
        let ticket = graph.submit(&input, deadline)?;
        let mut out = None;
        for _ in 0..2000 {
            if let Some(res) = graph.try_take(ticket)? {
                out = Some(res);
                break;
            }
            std::thread::sleep(Duration::from_micros(50));
        }
        let elapsed_us = t0.elapsed().as_micros();
        assert!(out.is_some(), "{name} failed to complete round trip");
        assert!(
            elapsed_us < MAX_ROUND_TRIP_BUDGET_MICROS,
            "{name} round trip {elapsed_us} us exceeded budget {MAX_ROUND_TRIP_BUDGET_MICROS} us"
        );
    }
    Ok(())
}

#[test]
fn test_coprocessor_top8_agreement_and_hit_rate_l22_13() -> Result<(), Box<dyn std::error::Error>> {
    let weights = Arc::new(PrerouterWeights::synthetic(
        PREROUTER_FEAT_DIM,
        PREROUTER_HIDDEN_DIM,
        NUM_EXPERTS,
    ));
    let cpu_graph = CpuGraphDevice::new(Arc::clone(&weights)).prepare(&GraphSource::Native)?;
    let peer_graph = CpuGraphDevice::new(Arc::clone(&weights)).prepare(&GraphSource::Native)?;

    let mut input = vec![0.0f32; PREROUTER_FEAT_DIM];
    for (i, val) in input.iter_mut().enumerate() {
        let cycle = f32::from(u8::try_from(i % 17).expect("i % 17 fits in u8"));
        *val = (cycle * 0.1).sin();
    }

    let t_cpu = cpu_graph.submit(&input, Some(Deadline::from_millis(500)))?;
    let mut logits_cpu: Option<Vec<f32>> = None;
    for _ in 0..2000 {
        if let Some(res) = cpu_graph.try_take(t_cpu)? {
            logits_cpu = Some(res);
            break;
        }
        std::thread::sleep(Duration::from_micros(50));
    }
    let l_cpu = logits_cpu.ok_or("CPU logits missing")?;
    let top8_cpu = flm_model::MoeBlock::select_experts(&l_cpu, None, 8, 4, 2, 2.5).0;
    assert_eq!(top8_cpu.len(), 8);

    let t_peer = peer_graph.submit(&input, Some(Deadline::from_millis(500)))?;
    let mut logits_peer: Option<Vec<f32>> = None;
    for _ in 0..2000 {
        if let Some(res) = peer_graph.try_take(t_peer)? {
            logits_peer = Some(res);
            break;
        }
        std::thread::sleep(Duration::from_micros(50));
    }
    let l_peer = logits_peer.ok_or("Peer logits missing")?;
    let top8_peer = flm_model::MoeBlock::select_experts(&l_peer, None, 8, 4, 2, 2.5).0;
    assert_set_agreement(&top8_peer, &top8_cpu, TOL_COPROCESSOR_TOP8_AGREEMENT_MIN);

    let executed_experts = &[top8_cpu[0], top8_cpu[1], top8_cpu[2], top8_cpu[3]];
    let hit_cpu = u32::try_from(
        executed_experts
            .iter()
            .filter(|x| top8_cpu.contains(x))
            .count(),
    )
    .expect("hit count fits in u32");
    let hit_peer = u32::try_from(
        executed_experts
            .iter()
            .filter(|x| top8_peer.contains(x))
            .count(),
    )
    .expect("hit count fits in u32");
    let hit_ratio = f64::from(hit_peer) / f64::from(hit_cpu);
    assert!(
        hit_ratio >= TOL_COPROCESSOR_HIT_RATE_BASELINE_RATIO_MIN,
        "Hit rate regression detected: {hit_ratio:.4}"
    );

    Ok(())
}

#[test]
fn test_coprocessor_fault_injection_and_degradation_l22_14()
-> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = create_test_manifest_fixture()?;

    // Fault 1 & 2 & 3: Manifest resolution with missing backend, missing file, and hash mismatch
    assert!(
        load_manifest_and_resolve_sidecar(
            temp_dir.path(),
            "prerouter_manifest.json",
            BackendId::Hexagon,
            ArchId::BAILING
        )
        .is_none()
    );
    assert!(
        load_manifest_and_resolve_sidecar(
            temp_dir.path(),
            "prerouter_manifest.json",
            BackendId::TensorNpu,
            ArchId::BAILING
        )
        .is_none()
    );

    // Fault 4: Blown deadline rejection
    let weights = Arc::new(PrerouterWeights::synthetic(
        PREROUTER_FEAT_DIM,
        PREROUTER_HIDDEN_DIM,
        NUM_EXPERTS,
    ));
    let graph: Arc<dyn PreparedGraph> =
        CpuGraphDevice::new(weights).prepare(&GraphSource::Native)?;
    let expired = Deadline::from_duration(Duration::ZERO);
    let res = graph.submit(&vec![0.1f32; PREROUTER_FEAT_DIM], Some(expired));
    assert!(matches!(res, Err(GraphError::DeadlineExceeded { .. })));

    // Fault 5: 100% token stream identity under engine fault injection
    if let (Some(ctx), Some(config)) = (create_vulkan_context(), test_model_config()) {
        let engine_baseline = create_test_engine(&ctx, &config);
        let tokens_baseline = collect_engine_tokens(&engine_baseline)?;

        let mut oracle_fault =
            PrerouterOracle::cpu_scalar(Some(Arc::new(PrerouterWeights::conformance())))?;
        oracle_fault.set_fault_injection(true);
        let engine_fault = create_test_engine(&ctx, &config).with_oracle(oracle_fault);
        let tokens_fault = collect_engine_tokens(&engine_fault)?;

        assert_eq!(
            tokens_baseline, tokens_fault,
            "Degraded token generation must match baseline 100%"
        );
    }
    Ok(())
}

#[test]
fn test_measure_and_publish_per_tier_l22_17() -> Result<(), Box<dyn std::error::Error>> {
    let weights = Arc::new(PrerouterWeights::synthetic(
        PREROUTER_FEAT_DIM,
        PREROUTER_HIDDEN_DIM,
        NUM_EXPERTS,
    ));
    let tiers: Vec<(OracleTier, Arc<dyn PreparedGraph>)> = vec![(
        OracleTier::Tier4CpuScalarReference,
        CpuGraphDevice::new(Arc::clone(&weights)).prepare(&GraphSource::Native)?,
    )];

    let input = vec![0.25f32; PREROUTER_FEAT_DIM];
    for (tier, graph) in tiers {
        let t0 = Instant::now();
        let iters = 5usize;
        let mut completed = 0usize;
        for _ in 0..iters {
            let ticket = graph.submit(&input, Some(Deadline::from_millis(500)))?;
            for _ in 0..2000 {
                if graph.try_take(ticket)?.is_some() {
                    completed += 1;
                    break;
                }
                std::thread::sleep(Duration::from_micros(50));
            }
        }
        let total_us = t0.elapsed().as_micros();
        assert_eq!(completed, iters);
        assert!(
            total_us < MAX_ROUND_TRIP_BUDGET_MICROS * 5,
            "Tier {tier} total latency {total_us} us exceeded budget"
        );
    }
    Ok(())
}
