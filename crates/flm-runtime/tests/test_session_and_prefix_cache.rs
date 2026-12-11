// verification-level: V5
//!
//!
//! test
//! Unit and integration tests for session registry, LRU/TTL eviction, and prefix cache.
#![cfg(test)]

use std::{
    sync::Arc,
    thread::sleep,
    time::{Duration, Instant},
};

use flm_engine::{Engine, SessionState};
use flm_model::ModelConfig;
use flm_runtime::{
    ESTIMATED_SESSION_STATE_BYTES, FNV_OFFSET_BASIS_64, GenerateRequest, KDA_CONV_STATE_BYTES,
    KDA_RECURRENT_BYTES_PER_ELEM, KDA_RECURRENT_HEAD_DIM, KDA_RECURRENT_HEADS,
    KDA_RECURRENT_LAYERS, KDA_RECURRENT_STATE_BYTES, LocalBackend, PrefixHash, RuntimeOptions,
    SessionId, SessionRegistry, TokenEvent, common_prefix_length, compute_rolling_prefix_hashes,
};
use flm_tokenizer::BpeTokenizer;

fn test_model_config() -> Result<ModelConfig, Box<dyn std::error::Error>> {
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: 1,
        num_experts: 8,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: 1024,
    };
    let json_str = spec.config_json_string();
    let config = ModelConfig::from_json_str(&json_str)?;
    Ok(config)
}

fn create_test_engine() -> Option<Arc<Engine>> {
    let context = match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            tracing::warn!(error = %err, "Vulkan compute context initialization failed");
            return None;
        }
    };
    let config = match test_model_config() {
        Ok(cfg) => cfg,
        Err(err) => {
            tracing::error!(error = %err, "Failed to load test model config");
            return None;
        }
    };
    let tokenizer = Arc::new(BpeTokenizer::dummy());
    match Engine::with_dummy(context, &config, tokenizer) {
        Ok(engine) => Some(Arc::new(engine)),
        Err(err) => {
            tracing::error!(error = %err, "Failed to initialize dummy engine");
            None
        }
    }
}

fn require_test_engine() -> Option<Arc<Engine>> {
    if let Some(engine) = create_test_engine() {
        Some(engine)
    } else {
        assert!(
            !flm_testkit::gpu::require_gpu_env(),
            "Vulkan compute context is required but failed to initialize"
        );
        flm_testkit::gpu::warn_no_gpu();
        None
    }
}

#[test]
fn test_kda_recurrent_state_cost_invariants() {
    assert_eq!(KDA_RECURRENT_LAYERS, 18);
    assert_eq!(KDA_RECURRENT_HEADS, 16);
    assert_eq!(KDA_RECURRENT_HEAD_DIM, 128);
    assert_eq!(KDA_RECURRENT_BYTES_PER_ELEM, 4);

    let expected_kda_bytes = 18 * 16 * 128 * 128 * 4;
    assert_eq!(KDA_RECURRENT_STATE_BYTES, expected_kda_bytes);
    assert_eq!(KDA_RECURRENT_STATE_BYTES, 18_874_368);

    assert_eq!(KDA_CONV_STATE_BYTES, 1_327_104);
    assert_eq!(
        ESTIMATED_SESSION_STATE_BYTES,
        KDA_RECURRENT_STATE_BYTES + KDA_CONV_STATE_BYTES
    );
}

#[test]
fn test_session_registry_lru_eviction() -> Result<(), Box<dyn std::error::Error>> {
    let mut registry = SessionRegistry::new(2, Duration::from_mins(5));
    assert_eq!(registry.active_count(), 0);

    let s1_id = SessionId::new("session-1");
    let s2_id = SessionId::new("session-2");
    let s3_id = SessionId::new("session-3");

    let cfg = test_model_config()?;
    let state1 = SessionState::from_config(&cfg);
    let state2 = SessionState::from_config(&cfg);
    let state3 = SessionState::from_config(&cfg);

    registry.insert_or_update(&s1_id, state1, vec![0.0]);
    registry.insert_or_update(&s2_id, state2, vec![0.0]);
    assert_eq!(registry.active_count(), 2);

    let s1_ref = registry.get_mut(&s1_id);
    assert!(s1_ref.is_some());

    registry.insert_or_update(&s3_id, state3, vec![0.0]);
    assert_eq!(registry.active_count(), 2);

    assert!(
        registry.get(&s2_id).is_none(),
        "s2 should have been evicted by LRU"
    );
    assert!(
        registry.get(&s1_id).is_some(),
        "s1 was accessed recently, should remain"
    );
    assert!(
        registry.get(&s3_id).is_some(),
        "s3 was just inserted, should remain"
    );
    assert!(registry.total_memory_bytes() > 0);
    Ok(())
}

#[test]
fn test_session_registry_ttl_expiration() -> Result<(), Box<dyn std::error::Error>> {
    let mut registry = SessionRegistry::new(4, Duration::from_millis(50));
    let s1_id = SessionId::new("session-ttl-1");
    let s2_id = SessionId::new("session-ttl-2");

    let cfg = test_model_config()?;
    let state1 = SessionState::from_config(&cfg);
    let state2 = SessionState::from_config(&cfg);

    registry.insert_or_update(&s1_id, state1, vec![0.0]);
    registry.insert_or_update(&s2_id, state2, vec![0.0]);
    assert_eq!(registry.active_count(), 2);

    sleep(Duration::from_millis(60));

    let evicted = registry.evict_expired(Instant::now());
    assert_eq!(evicted, 2);
    assert_eq!(registry.active_count(), 0);
    Ok(())
}

#[test]
fn test_prefix_rolling_hash_and_matching() {
    let empty = PrefixHash::empty();
    assert_eq!(empty.get(), FNV_OFFSET_BASIS_64);

    let tokens = [101u32, 202, 303, 404];
    let hash_direct = PrefixHash::from_tokens(&tokens);
    let hash_incremental = PrefixHash::from_tokens(&[])
        .extend(101)
        .extend(202)
        .extend(303)
        .extend(404);
    assert_eq!(hash_direct, hash_incremental);

    let rolling = compute_rolling_prefix_hashes(&tokens);
    assert_eq!(rolling.len(), 4);
    assert_eq!(rolling[3], hash_direct);

    let prefix_len = common_prefix_length(&[1, 2, 3, 4, 5], &[1, 2, 3, 9, 10]);
    assert_eq!(prefix_len, 3);

    let no_match = common_prefix_length(&[9, 2, 3], &[1, 2, 3]);
    assert_eq!(no_match, 0);
}

#[test]
fn test_session_registry_prefix_search() -> Result<(), Box<dyn std::error::Error>> {
    let mut registry = SessionRegistry::new(4, Duration::from_mins(5));
    let s1_id = SessionId::new("session-prefixed");

    let cfg = test_model_config()?;
    let mut state = SessionState::from_config(&cfg);
    state.token_history = vec![10, 20, 30, 40];

    registry.insert_or_update(&s1_id, state, vec![0.5f32]);

    // Diverged prompt: history has 4 tokens, prompt diverges at index 3.
    // Recurrence invariant: state cannot be rolled back, so it must NOT match.
    let diverged_prompt = vec![10, 20, 30, 99, 100];
    assert!(
        registry
            .find_longest_prefix_match(&diverged_prompt)
            .is_none(),
        "Partial history mismatch must not reuse recurrent state"
    );

    // Shorter prompt: history has 4 tokens, prompt has 3 tokens.
    // Cannot rollback recurrent hidden state.
    let shorter_prompt = vec![10, 20, 30];
    assert!(
        registry
            .find_longest_prefix_match(&shorter_prompt)
            .is_none(),
        "Shorter prompt must not reuse uncheckpointed state"
    );

    // Exact continuation: prompt starts with the full history [10, 20, 30, 40].
    let valid_prompt = vec![10, 20, 30, 40, 99, 100];
    let match_result = registry.find_longest_prefix_match(&valid_prompt);
    let (matched_id, matched_len, _, _) =
        match_result.expect("Should find exact prefix continuation match");
    assert_eq!(matched_id, s1_id);
    assert_eq!(matched_len, 4);
    Ok(())
}

#[tokio::test]
async fn test_session_pinning_and_reuse() -> Result<(), Box<dyn std::error::Error>> {
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let backend = LocalBackend::from_engine(engine, RuntimeOptions::default())?;
    let session_id = SessionId::new("test-pinned-turn-session");

    let req1 = GenerateRequest {
        prompt_tokens: Some(vec![10, 20, 30]),
        max_tokens: Some(2),
        greedy: true,
        session_id: Some(session_id.clone()),
        ..GenerateRequest::default()
    };
    let mut h1 = backend.submit(req1)?;
    let mut turn1_history = vec![10, 20, 30];
    while let Some(event) = h1.recv().await {
        if let TokenEvent::Delta { token, .. } = event {
            turn1_history.push(token.get());
        }
        if matches!(event, TokenEvent::Done { .. }) {
            break;
        }
    }

    let mut turn2_prompt = turn1_history;
    turn2_prompt.extend_from_slice(&[40, 50]);
    let req2 = GenerateRequest {
        prompt_tokens: Some(turn2_prompt.clone()),
        max_tokens: Some(2),
        greedy: true,
        session_id: Some(session_id),
        ..GenerateRequest::default()
    };
    let mut h2 = backend.submit(req2)?;
    let mut saw_prefill = false;
    while let Some(event) = h2.recv().await {
        if let TokenEvent::Prefilled { prompt_tokens, .. } = event {
            saw_prefill = true;
            let prompt_tokens_usize = match usize::try_from(prompt_tokens.get()) {
                Ok(v) => v,
                Err(e) => panic!("prompt_tokens does not fit in usize: {e}"),
            };
            assert_eq!(prompt_tokens_usize, turn2_prompt.len());
        }
        if matches!(event, TokenEvent::Done { .. }) {
            break;
        }
    }
    assert!(saw_prefill, "Second turn must emit prefill event");
    Ok(())
}

async fn run_timed_generate(
    backend: &LocalBackend,
    prompt_tokens: Vec<u32>,
) -> Result<(Duration, Vec<u32>), Box<dyn std::error::Error>> {
    let req = GenerateRequest {
        prompt_tokens: Some(prompt_tokens),
        max_tokens: Some(1),
        greedy: true,
        ..GenerateRequest::default()
    };
    let mut handle = backend.submit(req)?;
    let mut ttft = Duration::ZERO;
    let mut generated = Vec::new();
    while let Some(event) = handle.recv().await {
        if let TokenEvent::Prefilled { ttft: t, .. } = event {
            ttft = t;
        }
        if let TokenEvent::Delta { token, .. } = event {
            generated.push(token.get());
        }
        if matches!(event, TokenEvent::Done { .. }) {
            break;
        }
    }
    Ok((ttft, generated))
}

#[tokio::test]
async fn test_prefix_cache_ttft_delta_measurement_reporting()
-> Result<(), Box<dyn std::error::Error>> {
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let backend = LocalBackend::from_engine(engine, RuntimeOptions::default())?;
    let cold_prompt: Vec<u32> = (1u32..=16).collect();

    // 1. Cold prefill measurement (16 tokens)
    let (cold_ttft, generated) = run_timed_generate(&backend, cold_prompt.clone()).await?;
    assert!(
        cold_ttft > Duration::ZERO,
        "Cold prefill must record positive TTFT"
    );

    // 2. Warm prefix cache hit: prompt starts with the full history [cold_prompt..., generated...],
    // followed by new tokens. This strictly satisfies the Autoregressive Recurrence Invariant.
    let mut warm_prompt = cold_prompt;
    warm_prompt.extend(&generated);
    warm_prompt.push(17);
    warm_prompt.push(18);

    let (warm_ttft, _) = run_timed_generate(&backend, warm_prompt).await?;
    assert!(
        warm_ttft > Duration::ZERO,
        "Warm prefill must record positive TTFT"
    );

    let cold_ms = cold_ttft.as_secs_f64() * 1000.0;
    let warm_ms = warm_ttft.as_secs_f64() * 1000.0;
    let delta_ms = cold_ms - warm_ms;
    let speedup = if warm_ms > 0.0 {
        cold_ms / warm_ms
    } else {
        1.0
    };

    tracing::info!(
        cold_ttft_ms = cold_ms,
        warm_ttft_ms = warm_ms,
        delta_ms,
        speedup_ratio = speedup,
        "Measured prefix cache TTFT performance delta"
    );

    assert!(
        warm_ttft < cold_ttft,
        "Warm prefix hit TTFT ({warm_ms:.2} ms) should be strictly lower than cold prefill TTFT ({cold_ms:.2} ms)"
    );
    Ok(())
}
