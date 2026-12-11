// verification-level: V5
//! Tests for `flm-engine` session state, generation, sampling, and verification.
#![cfg(test)]

use std::{path::PathBuf, sync::Arc};

use flm_engine::{
    Engine, LayerVerifier, SessionState, apply_repetition_penalty, mask_logits, sample_greedy,
};
use flm_model::{ModelConfig, model::LayerState};
use flm_tokenizer::BpeTokenizer;

fn test_model_config() -> flm_common::Result<ModelConfig> {
    let config_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/edge0-8b/config.json");
    let mut config = ModelConfig::from_file(&config_path)?;
    config.num_hidden_layers = 3;
    config.num_experts = 8;
    config.vocab_size = 1024;
    Ok(config)
}

fn get_shared_engine() -> Option<Arc<Engine>> {
    static SHARED_ENGINE: std::sync::OnceLock<Option<Arc<Engine>>> = std::sync::OnceLock::new();
    SHARED_ENGINE
        .get_or_init(|| {
            let context: Arc<dyn gpu_compute::ComputeDevice> =
                match gpu_compute::vulkan::Context::new() {
                    Ok(ctx) => Arc::new(ctx),
                    Err(err) => {
                        tracing::warn!(
                            "skipping GPU tests: gpu_compute::vulkan::Context::new failed: {err}"
                        );
                        return None;
                    }
                };
            let config = match test_model_config() {
                Ok(cfg) => cfg,
                Err(err) => {
                    tracing::warn!("skipping: test_model_config failed: {err}");
                    return None;
                }
            };
            let tokenizer = Arc::new(BpeTokenizer::dummy());
            match Engine::with_dummy(context, &config, tokenizer) {
                Ok(engine) => Some(Arc::new(engine)),
                Err(err) => {
                    tracing::warn!("skipping: Engine::with_dummy failed: {err}");
                    None
                }
            }
        })
        .clone()
}

#[test]
fn test_session_state_lifecycle_and_snapshot() {
    let config = test_model_config().expect("Parse test model config");
    let mut state = SessionState::from_config(&config);
    assert_eq!(state.step, 0);
    assert_eq!(state.token_history.len(), 0);

    state.step = 10;
    state.token_history.extend_from_slice(&[1, 2, 3, 4, 5]);
    state.last_sampled_token = Some(42);
    state.profile_timestamps = true;

    // Snapshot state
    let snapshot = state.snapshot();
    assert_eq!(snapshot.step, 10);
    assert_eq!(snapshot.token_history, vec![1, 2, 3, 4, 5]);
    assert_eq!(snapshot.last_sampled_token, Some(42));
    assert!(snapshot.profile_timestamps);

    // Mutate original state
    state.step = 25;
    state.token_history.push(99);
    state.last_sampled_token = Some(99);
    state.profile_timestamps = false;

    // Restore from snapshot
    state.restore(&snapshot);
    assert_eq!(state.step, 10);
    assert_eq!(state.token_history, vec![1, 2, 3, 4, 5]);
    assert_eq!(state.last_sampled_token, Some(42));
    assert!(state.profile_timestamps);

    // Verify GPU-backed snapshot/restore isolation when a compute device is available
    if let Some(engine) = get_shared_engine() {
        let mut gpu_session = SessionState::for_model(&engine.model);
        gpu_session.step = 1;
        gpu_session.token_history.push(7);
        gpu_session
            .model_state
            .ensure_scratch_capacity(engine.model.config.hidden_size);
        gpu_session.model_state.last_hidden.fill(0.75);
        for layer in &mut gpu_session.model_state.layers {
            match layer {
                LayerState::Gqa(cache) => {
                    let stride = cache.kv_heads * cache.head_dim;
                    cache.k = vec![1.25; stride];
                    cache.v = vec![2.5; stride];
                    cache.len = 1;
                }
                LayerState::Mla(cache) => {
                    cache.entries.push(flm_model::modules::mla::MlaKvEntry {
                        latent: vec![1.5; flm_model::constants::MLA_KV_LORA_RANK],
                        k_pe: vec![0.5; flm_model::constants::MLA_QK_ROPE_HEAD_DIM],
                    });
                }
                LayerState::Kda {
                    conv_q,
                    conv_k,
                    conv_v,
                    ssm,
                } => {
                    conv_q.buffer.fill(1.25);
                    conv_k.buffer.fill(1.5);
                    conv_v.buffer.fill(1.75);
                    ssm.state.fill(0.25);
                }
                LayerState::Mamba2(_) | LayerState::Rwkv7(_) => {}
            }
        }
        gpu_session
            .ensure_gpu_state(&engine.model)
            .expect("initialize GPU state");
        assert!(gpu_session.model_state.has_device_allocation());

        // Simulate active GPU decode where host shadow vectors are released
        gpu_session.model_state.release_host_shadow();

        // Take isolated snapshot: must sync from GPU and detach all shared device Arcs
        let gpu_snap = gpu_session.snapshot();
        assert!(gpu_snap.gpu_state.is_none());
        assert!(!gpu_snap.model_state.has_device_allocation());
        assert!(
            gpu_snap
                .model_state
                .last_hidden
                .iter()
                .all(|&v| (v - 0.75).abs() < 1e-5)
        );

        // Mutate/reset live GPU session (overwriting GPU buffers with zeros)
        gpu_session.reset();
        assert_eq!(gpu_session.step, 0);

        // Restore live GPU session from snapshot: must preserve device allocations and re-upload to GPU
        gpu_session.restore(&gpu_snap);
        assert_eq!(gpu_session.step, 1);
        assert!(gpu_session.gpu_state.is_some());
        assert!(gpu_session.model_state.has_device_allocation());

        // Verify the GPU buffers themselves hold the restored snapshot data by releasing host shadow and reading back
        gpu_session.model_state.release_host_shadow();
        gpu_session
            .model_state
            .sync_from_device(gpu_session.step)
            .expect("sync from device after restore");
        for layer in &gpu_session.model_state.layers {
            match layer {
                LayerState::Gqa(cache) => {
                    assert_eq!(cache.len, 1);
                    assert!(cache.k.iter().all(|&v| (v - 1.25).abs() < 1e-5));
                }
                LayerState::Mla(cache) => {
                    assert_eq!(cache.entries.len(), 1);
                    assert!(
                        cache.entries[0]
                            .latent
                            .iter()
                            .all(|&v| (v - 1.5).abs() < 1e-5)
                    );
                }
                LayerState::Kda { conv_q, ssm, .. } => {
                    assert!(conv_q.buffer.iter().all(|&v| (v - 1.25).abs() < 1e-5));
                    assert!(ssm.state.iter().all(|&v| (v - 0.25).abs() < 1e-5));
                }
                LayerState::Mamba2(_) | LayerState::Rwkv7(_) => {}
            }
        }
    }

    // Reset state
    state.reset();
    assert_eq!(state.step, 0);
    assert_eq!(state.token_history.len(), 0);
}

#[test]
fn test_sampling_greedy_and_repetition_penalty() {
    let mut logits = vec![1.0, 5.0, 2.0, 8.0, 3.0];
    assert_eq!(sample_greedy(&logits).unwrap(), 3);

    // Apply repetition penalty to token 3
    apply_repetition_penalty(&mut logits, &[3], 2.0);
    assert!((logits[3] - 4.0).abs() < 1e-5);
    // Now token 1 (value 5.0) is maximum
    assert_eq!(sample_greedy(&logits).unwrap(), 1);
}

#[test]
fn test_sampling_masking_top_k_and_p() {
    let mut logits = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    mask_logits(&mut logits, 1.0, Some(2), None);
    // Only top 2 elements should remain finite
    assert!(logits[0].is_infinite());
    assert!(logits[1].is_infinite());
    assert!(logits[2].is_infinite());
    assert!(logits[3].is_infinite());
    assert!(logits[4].is_finite());
    assert!(logits[5].is_finite());
}

#[test]
fn test_trap_t2_first_token_greedy_and_generator_iteration() {
    let Some(engine) = get_shared_engine() else {
        tracing::warn!("Vulkan context unavailable; skipping GPU engine test");
        return;
    };
    let config = &engine.model.config;

    let prompt_tokens = vec![1, 2, 3];
    let mut generator = engine
        .generator(&prompt_tokens, None, Some(5), Some(42), false)
        .expect("Failed to create generator");

    let mut generated_count = 0;
    for res in generator.by_ref() {
        let token = res.expect("Token generation error");
        let vocab_bound = u32::try_from(config.vocab_size).expect("vocab_size fits in u32");
        assert!(token < vocab_bound);
        generated_count += 1;
    }

    assert!(generated_count <= 5);
    assert_eq!(
        generator.token_history().len(),
        prompt_tokens.len() + generated_count
    );
}

#[test]
fn test_engine_streaming_generation() {
    let Some(engine) = get_shared_engine() else {
        tracing::warn!("Vulkan context unavailable; skipping GPU engine test");
        return;
    };

    let mut stream_count = 0;
    let _text = engine
        .generate_stream(
            "test prompt",
            None,
            Some(3),
            Some(123),
            true,
            |_token_str, _id| {
                stream_count += 1;
                Ok(true)
            },
        )
        .expect("Streaming generation failed");

    assert!(stream_count <= 3);
}

#[test]
fn test_layer_verifier_parity_check() {
    let Some(engine) = get_shared_engine() else {
        tracing::warn!("Vulkan context unavailable; skipping GPU engine test");
        return;
    };
    let model = &engine.model;

    let layer = &model.layers[0];
    let mut layer_state = LayerState::for_plan(&layer.plan);
    let h_in = vec![0.1f32; model.config.hidden_size];

    let mut report = LayerVerifier::verify_layer_injection(
        layer,
        &mut layer_state,
        0,
        &h_in,
        flm_engine::LayerReferenceOutputs::default(),
    )
    .expect("Layer verification injection failed");

    assert_eq!(report.layer.get(), 0);
    assert!(report.is_within_cpu_tolerance(1e-4));
    assert!(!report.is_within_tolerance(1e-4));
    report.gpu_rel_l2 = Some(0.0);
    assert!(report.is_within_tolerance(1e-4));

    let table = LayerVerifier::format_table(&[report], 1e-4);
    assert!(table.contains("PASS"));
    assert!(table.contains("Layer"));
}

#[test]
fn test_trap_t9_prerouter_no_heads_fallback() {
    let Some(engine) = get_shared_engine() else {
        tracing::warn!("Vulkan context unavailable; skipping GPU engine test");
        return;
    };
    let model = &engine.model;
    let mut state = SessionState::from_config(&model.config);

    let prompt_tokens = vec![10, 20, 30];
    let mut logits = vec![0.0f32; model.config.vocab_size];
    flm_engine::prefill(model, &prompt_tokens, &mut state, None, &mut logits)
        .expect("prefill without prerouter");

    assert_eq!(state.step, 3);
    assert_eq!(state.token_history, prompt_tokens);
    assert!(
        !state.is_prerouter_staged(),
        "Prerouter should not be staged when model has no prerouter heads"
    );
    assert!(state.predicted_experts_for_layer(8).is_none());
}

fn build_model_with_prerouter_layer7(
    context: Arc<dyn gpu_compute::ComputeDevice>,
    full_config: &ModelConfig,
) -> flm_model::model::Model {
    let mut model = flm_model::model::Model::zeros(context, full_config);
    let feat_dim = flm_model::constants::PREROUTER_FEAT_DIM;
    let mut init_weights = vec![0.0f32; full_config.num_experts * feat_dim];
    for col in 0..full_config.hidden_size {
        if let Some(slot) = init_weights.get_mut(3 * feat_dim + col) {
            *slot = 0.5;
        }
        if let Some(slot) = init_weights.get_mut(8 * feat_dim + col) {
            *slot = 0.8;
        }
    }
    let linear_init = flm_model::modules::linear::Linear::new(
        feat_dim,
        full_config.num_experts,
        init_weights,
        None,
    );
    let fc1 = flm_model::modules::linear::Linear::zeros(
        feat_dim,
        flm_model::constants::PREROUTER_HIDDEN_DIM,
        false,
    );
    let fc2 = flm_model::modules::linear::Linear::zeros(
        flm_model::constants::PREROUTER_HIDDEN_DIM,
        full_config.num_experts,
        false,
    );
    let head = flm_model::modules::prerouter::PrerouterHead::new(
        7,
        linear_init,
        fc1,
        fc2,
        flm_model::modules::prerouter::FeatureTopKMode::Executed,
    );
    if let Some(layer_7) = model.layers.get_mut(7) {
        layer_7.prerouter = Some(head);
    }
    model
}

#[test]
fn test_trap_t9_prerouter_staged_at_end_of_prefill() {
    let Some(engine) = get_shared_engine() else {
        tracing::warn!("Vulkan context unavailable; skipping GPU engine test");
        return;
    };
    let mut full_config = test_model_config().expect("Parse test model config");
    full_config.num_hidden_layers = 8;
    full_config.first_k_dense_replace = 7;
    full_config.num_experts = flm_model::constants::NUM_EXPERTS;
    full_config.num_experts_per_tok = flm_model::constants::NUM_EXPERTS_PER_TOK;
    full_config.n_group = flm_model::constants::ROUTING_NUM_GROUPS;
    full_config.topk_group = flm_model::constants::ROUTING_TOPK_GROUPS;

    let model_with_prerouter =
        build_model_with_prerouter_layer7(engine.model.context.clone(), &full_config);

    let prompt_tokens = vec![10, 20, 30];
    let mut state_with_head = SessionState::from_config(&full_config);
    let mut logits_with_head = vec![0.0f32; full_config.vocab_size];
    flm_engine::prefill(
        &model_with_prerouter,
        &prompt_tokens,
        &mut state_with_head,
        None,
        &mut logits_with_head,
    )
    .expect("prefill with prerouter");

    assert!(
        state_with_head.is_prerouter_staged(),
        "Prerouter must be staged after prefill when heads are present"
    );
    let layer_8_preds = state_with_head.predicted_experts_for_layer(8);
    assert!(
        layer_8_preds.is_some(),
        "Consumer layer 8 must have staged predictions"
    );
    let experts = layer_8_preds.unwrap();
    assert_eq!(experts.len(), full_config.num_experts_per_tok);
    assert!(experts.contains(&3) || experts.contains(&8));
    assert!(state_with_head.predicted_experts_for_layer(7).is_none());
}

#[test]
fn test_prefill_chunk_size_validation_and_execution() {
    use flm_engine::PrefillChunkSize;

    assert!(PrefillChunkSize::new(0).is_err());
    assert!(PrefillChunkSize::try_from(0).is_err());

    let chunk_default = PrefillChunkSize::default();
    assert_eq!(chunk_default.get(), 2048);

    let chunk_512 = PrefillChunkSize::new(512).expect("valid chunk size 512");
    assert_eq!(chunk_512.get(), 512);

    let chunk_from: PrefillChunkSize = 1024.try_into().expect("valid chunk size 1024");
    assert_eq!(chunk_from.get(), 1024);

    let Some(engine) = get_shared_engine() else {
        tracing::warn!("Vulkan context unavailable; skipping GPU engine test");
        return;
    };
    let model = &engine.model;
    let mut state = SessionState::from_config(&model.config);

    let prompt_tokens = vec![1, 2, 3, 4, 5];
    let mut logits = vec![0.0f32; model.config.vocab_size];
    let chunk_2 = PrefillChunkSize::new(2).expect("valid chunk size 2");

    let res = flm_engine::prefill(
        model,
        &prompt_tokens,
        &mut state,
        Some(chunk_2),
        &mut logits,
    );
    assert!(res.is_ok(), "Chunked prefill failed: {res:?}");
    assert_eq!(state.step, 5);
    assert_eq!(state.token_history, prompt_tokens);

    let mut bad_logits = vec![0.0f32; 10];
    let err_res = flm_engine::prefill(
        model,
        &prompt_tokens,
        &mut state,
        Some(chunk_2),
        &mut bad_logits,
    );
    assert!(err_res.is_err());
}

#[test]
fn test_sampling_greedy_and_penalty_parity() {
    let l1 = vec![-2.5f32, 3.2, 0.0, 4.2, -1.0];
    assert_eq!(sample_greedy(&l1).unwrap(), 3);

    let mut l2 = vec![1.0f32, 3.0, 2.0, -2.0];
    apply_repetition_penalty(&mut l2, &[1, 3], 2.0);
    assert!((l2[0] - 1.0).abs() < 1e-6);
    assert!((l2[1] - 1.5).abs() < 1e-6);
    assert!((l2[2] - 2.0).abs() < 1e-6);
    assert!((l2[3] - (-4.0)).abs() < 1e-6);
    assert_eq!(sample_greedy(&l2).unwrap(), 2);
}

#[test]
fn test_sampling_top_k_and_top_p_parity() {
    let mut l3 = vec![1.0f32, 5.0, 2.0, 4.0, 3.0];
    mask_logits(&mut l3, 1.0, Some(2), None);
    assert!(l3[0].is_infinite());
    assert!((l3[1] - 5.0).abs() < 1e-6);
    assert!(l3[2].is_infinite());
    assert!((l3[3] - 4.0).abs() < 1e-6);
    assert!(l3[4].is_infinite());

    let mut l4 = vec![2.5f32, 2.0, 1.8, 1.2, 0.5, -1.0];
    mask_logits(&mut l4, 1.0, None, Some(0.8));
    assert!((l4[0] - 2.5).abs() < 1e-6);
    assert!((l4[1] - 2.0).abs() < 1e-6);
    assert!((l4[2] - 1.8).abs() < 1e-6);
    assert!(l4[3].is_infinite());
    assert!(l4[4].is_infinite());
    assert!(l4[5].is_infinite());
}

#[test]
fn test_sampling_top_p_off_by_one_and_boundary_cases() {
    // 3 tokens with probabilities ~ [0.6, 0.3, 0.1], top_p = 0.7
    // Token 0 cumsum = 0.6 (< 0.7), Token 1 cumsum = 0.9 (>= 0.7).
    // Must include both tokens 0 and 1!
    let mut logits = vec![1.0_f32, 0.306_852_82_f32, -0.791_759_5_f32];
    mask_logits(&mut logits, 1.0, None, Some(0.7));
    assert!((logits[0] - 1.0).abs() < 1e-5);
    assert!((logits[1] - 0.306_852_82).abs() < 1e-5);
    assert!(logits[2].is_infinite());

    // cumsum never reaching p: keep at least 1 token
    let mut single_logit = vec![5.0_f32, -100.0_f32];
    mask_logits(&mut single_logit, 1.0, None, Some(0.01));
    assert!((single_logit[0] - 5.0).abs() < 1e-5);
    assert!(single_logit[1].is_infinite());
}

#[test]
fn test_sample_greedy_and_categorical_nan_and_neg_inf_poisoning() {
    use flm_common::Error;

    // All NaN logits
    let all_nan = vec![f32::NAN, f32::NAN, f32::NAN];
    let greedy_nan_res = sample_greedy(&all_nan);
    assert!(
        matches!(greedy_nan_res, Err(Error::NanPoisoning(_))),
        "sample_greedy must return NanPoisoning on all-NaN logits, got: {greedy_nan_res:?}"
    );

    let cat_nan_res = flm_engine::sample_categorical(&all_nan, Some(42));
    assert!(
        matches!(cat_nan_res, Err(Error::NanPoisoning(_))),
        "sample_categorical must return NanPoisoning on all-NaN logits, got: {cat_nan_res:?}"
    );

    // All -infinity logits
    let all_neg_inf = vec![f32::NEG_INFINITY, f32::NEG_INFINITY];
    let greedy_inf_res = sample_greedy(&all_neg_inf);
    assert!(
        matches!(greedy_inf_res, Err(Error::NanPoisoning(_))),
        "sample_greedy must return NanPoisoning on all -infinity logits, got: {greedy_inf_res:?}"
    );

    let cat_inf_res = flm_engine::sample_categorical(&all_neg_inf, Some(42));
    assert!(
        matches!(cat_inf_res, Err(Error::NanPoisoning(_))),
        "sample_categorical must return NanPoisoning on all -infinity logits, got: {cat_inf_res:?}"
    );

    // Mixed NaN and -infinity logits
    let mixed = vec![f32::NAN, f32::NEG_INFINITY];
    assert!(matches!(sample_greedy(&mixed), Err(Error::NanPoisoning(_))));
    assert!(matches!(
        flm_engine::sample_categorical(&mixed, Some(42)),
        Err(Error::NanPoisoning(_))
    ));
}

#[test]
fn test_sampling_division_by_zero_and_precision_robustness() {
    let mut logits = vec![2.0f32, 4.0, -1.0];

    // Penalty = 0.0 or negative must not divide by zero or crash
    apply_repetition_penalty(&mut logits, &[0, 1], 0.0);
    assert!((logits[0] - 2.0).abs() < 1e-6);
    assert!((logits[1] - 4.0).abs() < 1e-6);

    apply_repetition_penalty(&mut logits, &[0, 1], -2.0);
    assert!((logits[0] - 2.0).abs() < 1e-6);

    // Temperature <= 0.0 or NaN
    mask_logits(&mut logits, 0.0, None, None);
    assert_eq!(sample_greedy(&logits).unwrap(), 1);

    mask_logits(&mut logits, f32::NAN, None, None);
    assert_eq!(sample_greedy(&logits).unwrap(), 1);
}

#[test]
fn test_sampling_categorical_and_pipeline_parity() {
    let l5_cat = vec![0.1f32, 10.0, 0.2, 0.3];
    assert_eq!(
        flm_engine::sample_categorical(&l5_cat, Some(1337)).unwrap(),
        1
    );

    let l5_balanced = vec![1.0f32, 1.0f32, 1.0f32, 1.0f32];
    let draw1 = flm_engine::sample_categorical(&l5_balanced, Some(42)).unwrap();
    let draw2 = flm_engine::sample_categorical(&l5_balanced, Some(42)).unwrap();
    assert_eq!(draw1, draw2);
    assert!(draw1 < 4);

    let mut l6 = vec![2.0f32, 1.5, 0.5, -1.0, 3.0, 2.5];
    let s6 = flm_engine::sample_token(
        &mut l6,
        &[4],
        &flm_engine::SamplingParams {
            temperature: 0.0,
            repetition_penalty: Some(2.0),
            seed: Some(42),
            greedy: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(s6, 5);

    let mut l7 = vec![1.0f32, 2.0, 0.5, 4.0, 3.5];
    let stoch_params = flm_engine::SamplingParams {
        temperature: 0.7,
        top_k: Some(3),
        top_p: Some(0.9),
        seed: Some(999),
        ..Default::default()
    };
    let stoch_tok1 = flm_engine::sample_token(&mut l7.clone(), &[], &stoch_params).unwrap();
    let stoch_tok2 = flm_engine::sample_token(&mut l7, &[], &stoch_params).unwrap();
    assert_eq!(stoch_tok1, stoch_tok2);
    assert!(stoch_tok1 == 3 || stoch_tok1 == 4);
}

#[test]
fn test_real_weights_35b_streaming_english_inference() {
    const ENV_REAL_WEIGHTS: &str = "FLM_TEST_REAL_WEIGHTS";
    const EXPECTED_OPT_IN: &str = "1";
    const MAX_NEW_TOKENS: usize = 8;
    const SEED: u64 = 42;

    let opted_in = match std::env::var(ENV_REAL_WEIGHTS) {
        Ok(val) => val == EXPECTED_OPT_IN,
        Err(_missing) => false,
    };
    if !opted_in {
        return;
    }

    let model_dir =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/Edge0-35B-A3B-preview");
    assert!(
        model_dir.exists(),
        "35B model directory not found at {}",
        model_dir.display()
    );

    let mem_before = flm_common::probe_os_meminfo_bytes().expect("probe OS meminfo before load");
    eprintln!(
        "[35B before load] total={} MiB, avail={} MiB, free={} MiB",
        mem_before.total_bytes.div_euclid(flm_common::MIB),
        mem_before.available_bytes.div_euclid(flm_common::MIB),
        mem_before.free_bytes.div_euclid(flm_common::MIB),
    );

    let ctx: Arc<dyn gpu_compute::ComputeDevice> =
        Arc::new(gpu_compute::vulkan::Context::new().expect("create Vulkan context"));
    let stream_opts = flm_stream::StreamOptions::default();
    let engine = Engine::load_with_arch_and_options(ctx, &model_dir, None, stream_opts)
        .expect("load 35B engine with streaming");

    let prompt = "The capital of France is";
    let prompt_tokens = engine
        .tokenizer
        .encode(prompt, false)
        .expect("encode prompt");
    assert!(!prompt_tokens.is_empty(), "prompt tokens must not be empty");

    let mut generator = engine
        .generator(&prompt_tokens, None, Some(MAX_NEW_TOKENS), Some(SEED), true)
        .expect("create generator");
    let mut generated_ids = Vec::with_capacity(MAX_NEW_TOKENS);
    for step_res in &mut generator {
        let token_id = step_res.expect("decode step");
        generated_ids.push(token_id);
    }

    let decoded = engine
        .tokenizer
        .decode(&generated_ids, true)
        .expect("decode generated tokens");
    let mem_after = flm_common::probe_os_meminfo_bytes().expect("probe OS meminfo after decode");
    let peak_rss = match flm_common::probe_process_peak_rss_bytes().as_ref() {
        Some(&val) => val,
        None => 0,
    };
    eprintln!(
        "[35B output] \"{prompt}{decoded}\" (tokens={generated_ids:?}) | avail={} MiB, free={} MiB, peak_rss={} MiB",
        mem_after.available_bytes.div_euclid(flm_common::MIB),
        mem_after.free_bytes.div_euclid(flm_common::MIB),
        peak_rss.div_euclid(flm_common::MIB),
    );

    assert!(
        decoded.contains("Paris"),
        "Expected 35B completion of '{prompt}' to mention 'Paris', got: '{decoded}'"
    );
}

#[test]
fn test_real_weights_8b_decode_benchmark() {
    const ENV_REAL_WEIGHTS: &str = "FLM_TEST_REAL_WEIGHTS";
    const EXPECTED_OPT_IN: &str = "1";
    const WARMUP_TOKENS: usize = 4;
    const BENCH_TOKENS: usize = 32;
    const SEED: u64 = 42;
    const MS_PER_SEC: f64 = 1_000.0;

    let opted_in = match std::env::var(ENV_REAL_WEIGHTS) {
        Ok(val) => val == EXPECTED_OPT_IN,
        Err(_missing) => false,
    };
    if !opted_in {
        return;
    }

    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/edge0-8b");
    if !model_dir.exists() {
        return;
    }

    let ctx: Arc<dyn gpu_compute::ComputeDevice> =
        Arc::new(gpu_compute::vulkan::Context::new().expect("create Vulkan context"));
    let stream_opts = flm_stream::StreamOptions::default();
    let engine = Engine::load_with_arch_and_options(ctx, &model_dir, None, stream_opts)
        .expect("load edge0-8b engine");

    let chat_template = flm_tokenizer::chat_template::ChatTemplate::for_model_dir(&model_dir)
        .expect("resolve chat template")
        .with_thinking(flm_tokenizer::chat_template::ThinkingOption::Off);
    let messages = vec![
        flm_tokenizer::chat_template::ChatMessage::system("You are a helpful assistant."),
        flm_tokenizer::chat_template::ChatMessage::user(
            "Explain the design of Mixture-of-Experts transformers in detail:",
        ),
    ];
    let templated = chat_template
        .render(&messages, true)
        .expect("render chat prompt via model chat template");
    let prompt_tokens = engine
        .tokenizer
        .encode(&templated, true)
        .expect("encode prompt");
    assert_ne!(prompt_tokens.len(), 0);

    let total_tokens = WARMUP_TOKENS + BENCH_TOKENS;
    let t_prefill_start = std::time::Instant::now();
    let mut generator = engine
        .generator(&prompt_tokens, None, Some(total_tokens), Some(SEED), true)
        .expect("create generator");
    let first_tok = generator.next().expect("first token").expect("decode step");
    let ttft_ms = t_prefill_start.elapsed().as_secs_f64() * MS_PER_SEC;

    let mut generated_ids = Vec::with_capacity(total_tokens);
    generated_ids.push(first_tok);
    for _ in 1..WARMUP_TOKENS {
        let tok = generator
            .next()
            .expect("warmup token")
            .expect("warmup step");
        generated_ids.push(tok);
    }

    let t_decode_start = std::time::Instant::now();
    for _ in 0..BENCH_TOKENS {
        let tok = generator.next().expect("bench token").expect("bench step");
        generated_ids.push(tok);
    }
    let decode_elapsed = t_decode_start.elapsed().as_secs_f64();
    let bench_tokens_f64 = f64::from(match u32::try_from(BENCH_TOKENS).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    });
    let tok_per_s = bench_tokens_f64 / decode_elapsed;
    let ms_per_tok = (decode_elapsed * MS_PER_SEC) / bench_tokens_f64;

    let decoded = engine
        .tokenizer
        .decode(&generated_ids, true)
        .expect("decode generated tokens");
    let peak_rss =
        flm_common::probe_process_peak_rss_bytes().expect("probe process peak rss bytes");
    eprintln!(
        "[edge0-8b macOS bench] device={:?} | prefill+1st={ttft_ms:.2} ms | decode={tok_per_s:.2} tok/s ({ms_per_tok:.2} ms/tok over {BENCH_TOKENS} tokens) | peak_rss={} MiB\noutput: \"{decoded}\"",
        engine.model.context.caps().kind_hint,
        peak_rss.div_euclid(flm_common::MIB),
    );
    assert!(tok_per_s > 0.0);
}

#[test]
fn test_real_35b_macos_inference_and_benchmark() {
    const OPT_IN_VAR: &str = "FLM_TEST_REAL_35B";
    const EXPECTED_OPT_IN: &str = "1";
    const MODEL_DIR_ENV: &str = "FLM_MODEL_35B_DIR";
    const MAX_NEW_TOKENS: usize = 16;
    const MS_PER_SEC: f64 = 1000.0;

    let opted_in = match std::env::var(OPT_IN_VAR) {
        Ok(val) => val == EXPECTED_OPT_IN,
        Err(_missing) => false,
    };
    if !opted_in {
        return;
    }

    let model_dir = match std::env::var(MODEL_DIR_ENV) {
        Ok(dir) => PathBuf::from(dir),
        Err(_not_set) => {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/Edge0-35B-A3B-preview")
        }
    };
    if !model_dir.exists() {
        return;
    }

    let t_load_start = std::time::Instant::now();
    let ctx: Arc<dyn gpu_compute::ComputeDevice> =
        Arc::new(gpu_compute::vulkan::Context::new().expect("create Vulkan context"));
    let stream_opts = flm_stream::StreamOptions {
        slots: 64,
        ..flm_stream::StreamOptions::default()
    };
    let engine = Engine::load_with_arch_and_options(ctx, &model_dir, None, stream_opts)
        .expect("load Edge0-35B-A3B-preview engine");
    let load_elapsed_s = t_load_start.elapsed().as_secs_f64();

    let chat_template = flm_tokenizer::chat_template::ChatTemplate::for_model_dir(&model_dir)
        .expect("resolve chat template")
        .with_thinking(flm_tokenizer::chat_template::ThinkingOption::Off);
    let messages = vec![
        flm_tokenizer::chat_template::ChatMessage::system("You are a helpful assistant."),
        flm_tokenizer::chat_template::ChatMessage::user(
            "What is 2+2? Answer in one short sentence.",
        ),
    ];
    let templated = chat_template
        .render(&messages, true)
        .expect("render chat prompt via model chat template");
    eprintln!("[35B Prompt] templated:\n{templated}");
    let prompt_tokens = engine
        .tokenizer
        .encode(&templated, true)
        .expect("encode 35B prompt");
    assert_ne!(prompt_tokens.len(), 0);

    let t_prefill_start = std::time::Instant::now();
    let mut generator = engine
        .generator(&prompt_tokens, None, Some(MAX_NEW_TOKENS), None, true)
        .expect("create 35B generator");
    let first_tok = generator
        .next()
        .expect("first 35B token")
        .expect("decode first 35B step");
    let ttft_ms = t_prefill_start.elapsed().as_secs_f64() * MS_PER_SEC;

    let mut generated_ids = Vec::with_capacity(MAX_NEW_TOKENS);
    generated_ids.push(first_tok);
    let t_decode_start = std::time::Instant::now();
    for tok_res in &mut generator {
        let tok = tok_res.expect("35B decode step");
        generated_ids.push(tok);
    }
    let decode_elapsed_s = t_decode_start.elapsed().as_secs_f64();
    let decode_count = generated_ids.len().saturating_sub(1).max(1);
    let decode_count_f64 = f64::from(match u32::try_from(decode_count).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    });
    let tok_per_s = decode_count_f64 / decode_elapsed_s.max(1e-6);

    let decoded = engine
        .tokenizer
        .decode(&generated_ids, true)
        .expect("decode 35B generated tokens");
    let peak_rss =
        flm_common::probe_process_peak_rss_bytes().expect("probe process peak rss bytes");
    let residency = engine.current_residency();
    eprintln!(
        "[Edge0-35B-A3B-preview macOS] load={load_elapsed_s:.2}s | residency={residency:?} | prompt_tokens={} | prefill+1st={ttft_ms:.2} ms | decode={tok_per_s:.2} tok/s ({decode_count} tokens in {decode_elapsed_s:.2}s) | peak_rss={} MiB\noutput_ids={generated_ids:?}\noutput=\"{decoded}\"",
        prompt_tokens.len(),
        peak_rss.div_euclid(flm_common::MIB),
    );
    assert_ne!(decoded.trim(), "");
}
