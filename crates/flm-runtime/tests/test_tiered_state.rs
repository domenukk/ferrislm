// verification-level: V5
//! Integration tests for tiered session state lifecycle and numerical resume parity.
#![cfg(test)]

use std::sync::Arc;

use flm_engine::{Engine, SessionState};
use flm_model::ModelConfig;
use flm_runtime::{
    ColdSpillStore, GenerateRequest, LocalBackend, RuntimeOptions, SessionId, SessionRegistry,
    StateTieringConfig, TieredSessionState, TokenEvent,
};
use flm_testkit::tolerance::{TOL_MLX_OP_BF16, assert_rel_l2};
use flm_tokenizer::BpeTokenizer;

/// Serialises the tests in this binary: each one builds and tears down its own Vulkan
/// context, and Mesa Lavapipe's LLVM JIT is not safe against concurrent context
/// lifecycles inside one process (observed as a `SIGSEGV` at exit under full-workspace
/// load). Async tests take it with `lock.await`, sync tests with `blocking_lock`.
static TEST_MUTEX: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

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
fn test_tiered_state_demotion_ladder() -> Result<(), Box<dyn std::error::Error>> {
    let _serial = TEST_MUTEX.blocking_lock();
    let cfg = test_model_config()?;
    let temp_dir = tempfile::tempdir()?;
    let spill_store = ColdSpillStore::new(Some(temp_dir.path().to_path_buf()));

    let dummy_history = vec![101, 102, 103, 104];
    let dummy_logits = vec![0.5f32, -0.25f32, 1.75f32, 0.0f32];
    let mut dummy_session = SessionState::from_config(&cfg);
    dummy_session.token_history = dummy_history.clone();

    let mut tiered = TieredSessionState::new_hot(dummy_session, dummy_logits);
    assert_eq!(tiered.tier(), flm_runtime::SessionTier::Hot);
    assert_eq!(tiered.history_len(), 4);
    assert_eq!(tiered.token_history(), &dummy_history[..]);

    // Demote Hot -> Warm (bf16)
    tiered.demote_to_warm();
    assert_eq!(tiered.tier(), flm_runtime::SessionTier::Warm);
    assert_eq!(tiered.history_len(), 4);
    assert_eq!(tiered.token_history(), &dummy_history[..]);

    // Demote Warm -> Cold (disk spill)
    let s_id = SessionId::new("demote-ladder-sess");
    let prefix_hash = flm_runtime::compute_rolling_prefix_hashes(&dummy_history)[3];
    tiered.demote_to_cold(&spill_store, &s_id, prefix_hash)?;
    assert_eq!(tiered.tier(), flm_runtime::SessionTier::Cold);
    assert_eq!(tiered.history_len(), 4);

    // Demote Cold -> Evicted
    tiered.demote_to_evicted(&spill_store, prefix_hash)?;
    assert_eq!(tiered.tier(), flm_runtime::SessionTier::Evicted);
    assert_eq!(tiered.history_len(), 4);

    Ok(())
}

#[test]
fn test_warm_bf16_numerical_parity() -> Result<(), Box<dyn std::error::Error>> {
    let _serial = TEST_MUTEX.blocking_lock();
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };
    let cfg = test_model_config()?;

    let original_floats = vec![0.123_456_79f32, -1.987_654_3f32, 42.0f32, 0.003_906_25f32];
    let dummy_history = vec![1, 2, 3];
    let mut dummy_session = SessionState::from_config(&cfg);
    dummy_session.token_history = dummy_history;

    let mut tiered = TieredSessionState::new_hot(dummy_session, original_floats.clone());
    tiered.demote_to_warm();

    let temp_dir = tempfile::tempdir()?;
    let spill_store = ColdSpillStore::new(Some(temp_dir.path().to_path_buf()));

    let (restored_state, restored_logits) = tiered.promote_to_hot(&engine, &spill_store)?;
    assert_eq!(restored_state.token_history, vec![1, 2, 3]);
    assert_rel_l2(restored_logits, &original_floats, TOL_MLX_OP_BF16);

    Ok(())
}

#[test]
fn test_cold_spill_disk_roundtrip_parity() -> Result<(), Box<dyn std::error::Error>> {
    let _serial = TEST_MUTEX.blocking_lock();
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };
    let cfg = test_model_config()?;

    let original_floats = vec![1.25f32, -3.5f32, 0.0f32, 99.125f32];
    let dummy_history = vec![10, 20, 30];
    let mut dummy_session = SessionState::from_config(&cfg);
    dummy_session.token_history = dummy_history.clone();

    let temp_dir = tempfile::tempdir()?;
    let spill_store = ColdSpillStore::new(Some(temp_dir.path().to_path_buf()));

    let mut tiered = TieredSessionState::new_hot(dummy_session, original_floats.clone());
    let s_id = SessionId::new("cold-spill-parity");
    let prefix_hash = flm_runtime::compute_rolling_prefix_hashes(&dummy_history)[2];
    tiered.demote_to_cold(&spill_store, &s_id, prefix_hash)?;
    assert_eq!(tiered.tier(), flm_runtime::SessionTier::Cold);

    let (restored_state, restored_logits) = tiered.promote_to_hot(&engine, &spill_store)?;
    assert_eq!(restored_state.token_history, dummy_history);
    assert_rel_l2(restored_logits, &original_floats, TOL_MLX_OP_BF16);

    Ok(())
}

#[tokio::test]
async fn test_session_registry_tier_promotions_and_demotions()
-> Result<(), Box<dyn std::error::Error>> {
    let _serial = TEST_MUTEX.lock().await;
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };
    let cfg = test_model_config()?;

    let temp_dir = tempfile::tempdir()?;
    let tiering_config = StateTieringConfig {
        max_hot_sessions: 2,
        max_warm_sessions: 2,
        max_cold_sessions: 2,
        spill_dir: Some(temp_dir.path().to_path_buf()),
    };
    let mut registry =
        SessionRegistry::new(4, std::time::Duration::from_mins(5)).with_tiering(tiering_config);

    let s1 = SessionId::new("sess-1");
    let s2 = SessionId::new("sess-2");
    let s3 = SessionId::new("sess-3");

    let mut state1 = SessionState::from_config(&cfg);
    state1.token_history = vec![1, 2];
    let mut state2 = SessionState::from_config(&cfg);
    state2.token_history = vec![3, 4];
    let mut state3 = SessionState::from_config(&cfg);
    state3.token_history = vec![5, 6];

    registry.insert_or_update(&s1, state1, vec![0.1f32]);
    registry.insert_or_update(&s2, state2, vec![0.2f32]);
    // Inserting s3 should demote s1 from Hot to Warm
    registry.insert_or_update(&s3, state3, vec![0.3f32]);

    let counts = registry.tier_counts();
    assert_eq!(counts.hot, 2);
    assert_eq!(counts.warm, 1);
    assert_eq!(
        registry.get(&s1).map(flm_runtime::SessionEntry::tier),
        Some(flm_runtime::SessionTier::Warm)
    );

    // Accessing s1 promotes it back to Hot
    let spill_store = registry.spill_store().clone();
    if let Some(entry) = registry.get_mut(&s1) {
        let (promoted_state, promoted_logits) = entry.ensure_hot(&engine, &spill_store)?;
        assert_eq!(promoted_state.token_history, vec![1, 2]);
        assert_eq!(promoted_logits.len(), 1);
    }
    assert_eq!(
        registry.get(&s1).map(flm_runtime::SessionEntry::tier),
        Some(flm_runtime::SessionTier::Hot)
    );

    Ok(())
}

#[tokio::test]
async fn test_multi_token_resume_parity_under_demotion() -> Result<(), Box<dyn std::error::Error>> {
    let _serial = TEST_MUTEX.lock().await;
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let options = RuntimeOptions {
        state_tiering: StateTieringConfig {
            max_hot_sessions: 1,
            max_warm_sessions: 2,
            max_cold_sessions: 4,
            ..Default::default()
        },
        ..RuntimeOptions::default()
    };
    let backend = LocalBackend::from_engine(engine, options)?;

    let sess_a = SessionId::new("parity-session-a");
    let sess_b = SessionId::new("parity-session-b");

    // Generate with session A
    let req_a1 = GenerateRequest {
        prompt: Some("First turn for parity test session A".to_owned()),
        max_tokens: Some(3),
        session_id: Some(sess_a.clone()),
        ..GenerateRequest::default()
    };
    let mut handle_a1 = backend.submit(req_a1)?;
    while let Some(ev) = handle_a1.recv().await {
        if matches!(ev, TokenEvent::Done { .. } | TokenEvent::Failed(_)) {
            break;
        }
    }

    // Generate with session B (will demote session A to Warm/Cold)
    let req_b = GenerateRequest {
        prompt: Some("Session B triggering demotion of session A".to_owned()),
        max_tokens: Some(3),
        session_id: Some(sess_b),
        ..GenerateRequest::default()
    };
    let mut handle_b = backend.submit(req_b)?;
    while let Some(ev) = handle_b.recv().await {
        if matches!(ev, TokenEvent::Done { .. } | TokenEvent::Failed(_)) {
            break;
        }
    }

    // Resume session A (promotes from Warm/Cold back to Hot)
    let req_a2 = GenerateRequest {
        prompt: Some("First turn for parity test session A continuation prompt".to_owned()),
        max_tokens: Some(3),
        session_id: Some(sess_a),
        ..GenerateRequest::default()
    };
    let mut handle_a2 = backend.submit(req_a2)?;
    let mut tokens_resumed = 0;
    while let Some(ev) = handle_a2.recv().await {
        if let TokenEvent::Delta { .. } = ev {
            tokens_resumed += 1;
        }
    }
    assert_eq!(tokens_resumed, 3);

    backend.shutdown();
    Ok(())
}
