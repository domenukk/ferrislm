// verification-level: V5
//! Acceptance tests for `L100.D.1`:
//!
//! 1. `Engine::park` / `Engine::resume` with zero history re-prefill on resume.
//! 2. Park emits a cancellable progress operation with real-time lifecycle tracking.
//! 3. Parked model holds zero device allocations (buffers released, mmap weights retained).
//! 4. `SessionId = (ConversationId, BranchId, ConfigFingerprint)` prevents restoration into wrong model.
#![cfg(test)]

use std::{
    sync::{Arc, atomic::AtomicBool},
    time::Duration,
};

use flm_engine::{Engine, ParkResumePhase, SessionState, prefill::prefill};
use flm_model::ModelConfig;
use flm_runtime::{
    PrincipalScope, RuntimeError, SessionEntry, SessionId, SessionRegistry, SessionTier,
    prefix_cache::ConfigFingerprint,
};
use flm_tokenizer::bpe::BpeTokenizer;

const TEST_VOCAB_SIZE: usize = 1024;
const TEST_NUM_LAYERS: usize = 2;
const TEST_HIDDEN_SIZE: usize = 64;
const TEST_INTERMEDIATE_SIZE: usize = 128;
const TEST_GROUP_SIZE: usize = 64;
const TEST_NUM_EXPERTS: usize = 8;
const TEST_REGISTRY_CAPACITY: usize = 16;
const TEST_REGISTRY_TTL_SECS: u64 = 600;
const TEST_FINGERPRINT_RAW_A: u64 = 0x100D_0001;
const TEST_FINGERPRINT_RAW_B: u64 = 0x100D_0002;
const TEST_MODEL_ID: &str = "flm-test-model";
const TEST_CONVERSATION_ID: &str = "conv_park_resume";
const TEST_BRANCH_MAIN: &str = "main_branch";
const TEST_PROMPT_TOKEN_COUNT: u32 = 16;
const TEST_TAIL_TOKEN_COUNT: u32 = 4;

fn test_model_config() -> flm_common::Result<ModelConfig> {
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: TEST_NUM_LAYERS,
        num_experts: TEST_NUM_EXPERTS,
        hidden_size: TEST_HIDDEN_SIZE,
        intermediate_size: TEST_INTERMEDIATE_SIZE,
        group_size: TEST_GROUP_SIZE,
        vocab_size: TEST_VOCAB_SIZE,
    };
    ModelConfig::from_json_str(&spec.config_json_string())
}

fn test_engine(config: &ModelConfig) -> flm_common::Result<Option<Engine>> {
    let Ok(raw_ctx) = gpu_compute::vulkan::Context::new() else {
        return Ok(None);
    };
    let context: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(raw_ctx);
    let tokenizer: Arc<dyn flm_tokenizer::Tokenizer> = Arc::new(BpeTokenizer::dummy());
    Engine::with_dummy(context, config, tokenizer).map(Some)
}

#[test]
fn test_model_park_emits_cancellable_operation() -> flm_common::Result<()> {
    let config = test_model_config()?;
    let Some(engine) = test_engine(&config)? else {
        return Ok(());
    };
    let fp = ConfigFingerprint::from_raw(TEST_FINGERPRINT_RAW_A);
    let mut registry = SessionRegistry::new(
        TEST_REGISTRY_CAPACITY,
        Duration::from_secs(TEST_REGISTRY_TTL_SECS),
    );

    let sid = SessionId::scoped(TEST_CONVERSATION_ID, TEST_BRANCH_MAIN, &fp);
    let mut state = SessionState::for_model(&engine.model);
    state.force_cpu = true;
    state.step = 8;
    state.token_history = (1..=8u32).collect();

    registry.insert_or_update_scoped(
        &sid,
        PrincipalScope::default(),
        fp,
        state,
        vec![0.0_f32; TEST_VOCAB_SIZE],
        Vec::new(),
    );

    // 1. Verify pre-cancelled token aborts park immediately
    let cancel_token = Arc::new(AtomicBool::new(true));
    let err =
        registry.park_model_sessions(&engine, TEST_MODEL_ID, fp, Some(Arc::clone(&cancel_token)));
    assert!(
        matches!(err, Err(RuntimeError::Cancelled)),
        "Pre-cancelled park must return RuntimeError::Cancelled"
    );

    // 2. Verify normal park succeeds and emits live CancellableParkOperation with phases
    let active_token = Arc::new(AtomicBool::new(false));
    let (parked, op) = registry
        .park_model_sessions(&engine, TEST_MODEL_ID, fp, Some(active_token))
        .expect("park_model_sessions must succeed when not cancelled");

    assert_eq!(op.model_id(), TEST_MODEL_ID);
    assert!(!op.is_cancelled());
    assert_eq!(parked.phases.len(), 3);
    assert_eq!(parked.phases[0], ParkResumePhase::SnapshottingSessions);
    assert_eq!(parked.phases[1], ParkResumePhase::ReleasingGpuBuffers);
    assert_eq!(parked.phases[2], ParkResumePhase::Parked);

    let latest = op.latest_progress().expect("latest progress must exist");
    assert_eq!(latest.phase, ParkResumePhase::Parked);
    assert!((latest.pct - 100.0).abs() < f32::EPSILON);
    assert_eq!(latest.sessions_processed, 1);
    assert_eq!(latest.total_sessions, 1);

    Ok(())
}

#[test]
fn test_parked_model_holds_zero_device_allocations() -> flm_common::Result<()> {
    let config = test_model_config()?;
    let Some(engine) = test_engine(&config)? else {
        return Ok(());
    };
    let fp = ConfigFingerprint::from_raw(TEST_FINGERPRINT_RAW_A);
    let mut registry = SessionRegistry::new(
        TEST_REGISTRY_CAPACITY,
        Duration::from_secs(TEST_REGISTRY_TTL_SECS),
    );

    let sid = SessionId::scoped(TEST_CONVERSATION_ID, TEST_BRANCH_MAIN, &fp);
    let mut state = SessionState::for_model(&engine.model);
    state.force_cpu = true;
    state.step = 16;
    state.token_history = (1..=16u32).collect();

    registry.insert_or_update_scoped(
        &sid,
        PrincipalScope::default(),
        fp,
        state,
        vec![0.0_f32; TEST_VOCAB_SIZE],
        Vec::new(),
    );

    // Park model sessions in registry
    let (parked_sessions, _) = registry
        .park_model_sessions(&engine, TEST_MODEL_ID, fp, None)
        .expect("park_model_sessions must succeed");

    assert_eq!(parked_sessions.session_ids.len(), 1);

    // Engine must hold zero active device allocations once parked
    assert!(
        !engine.has_device_allocations(),
        "Engine::has_device_allocations must be false post-park"
    );
    assert_eq!(
        engine.total_device_allocations(),
        0,
        "Engine::total_device_allocations must be 0 post-park"
    );

    // Direct Engine::park test
    let mut engine_session = SessionState::for_model(&engine.model);
    engine_session.force_cpu = true;
    engine_session.step = 8;
    engine_session.token_history = (1..=8u32).collect();

    let parked_engine = engine
        .park(
            TEST_MODEL_ID,
            &mut [(TEST_BRANCH_MAIN, &mut engine_session)],
        )
        .expect("Engine::park must succeed");

    assert!(
        !parked_engine.has_device_allocations(),
        "ParkedEngineState::has_device_allocations must be false"
    );
    assert_eq!(
        parked_engine.total_device_allocations(),
        0,
        "ParkedEngineState::total_device_allocations must be 0"
    );
    assert!(
        parked_engine.mmap_weights_retained,
        "Weights mmap must be retained across park"
    );

    Ok(())
}

#[test]
fn test_model_resume_prefills_only_tail_reports_not_history() -> flm_common::Result<()> {
    let config = test_model_config()?;
    let Some(engine) = test_engine(&config)? else {
        return Ok(());
    };
    let fp = ConfigFingerprint::from_raw(TEST_FINGERPRINT_RAW_A);
    let mut registry = SessionRegistry::new(
        TEST_REGISTRY_CAPACITY,
        Duration::from_secs(TEST_REGISTRY_TTL_SECS),
    );

    let sid = SessionId::scoped(TEST_CONVERSATION_ID, TEST_BRANCH_MAIN, &fp);
    let prompt_tokens: Vec<u32> = (1..=TEST_PROMPT_TOKEN_COUNT).collect();
    let tail_delta_tokens: Vec<u32> = (1001..=1000 + TEST_TAIL_TOKEN_COUNT).collect();

    // 1. Initial prefill of prompt tokens
    let mut session = SessionState::for_model(&engine.model);
    session.force_cpu = true;
    let mut logits = vec![0.0_f32; TEST_VOCAB_SIZE];
    prefill(
        &engine.model,
        &prompt_tokens,
        &mut session,
        None,
        &mut logits,
    )?;
    assert_eq!(session.step, prompt_tokens.len());
    assert_eq!(session.token_history, prompt_tokens);

    registry.insert_or_update_scoped(
        &sid,
        PrincipalScope::default(),
        fp,
        session,
        logits.clone(),
        Vec::new(),
    );

    // 2. Park the model sessions
    let (parked, _) = registry
        .park_model_sessions(&engine, TEST_MODEL_ID, fp, None)
        .expect("park_model_sessions must succeed");

    assert_eq!(
        registry.get(&sid).map(SessionEntry::tier),
        Some(SessionTier::Warm),
        "Parked session must be demoted to Warm tier"
    );

    // 3. Resume model with incoming tail reports delta
    let tail_reports = [(&sid, tail_delta_tokens.as_slice())];
    let mut resumed_logits = vec![0.0_f32; TEST_VOCAB_SIZE];
    let outcomes = registry
        .resume_model_sessions(&engine, fp, &parked, &tail_reports, &mut resumed_logits)
        .expect("resume_model_sessions must succeed");

    assert_eq!(outcomes.len(), 1);
    assert_eq!(
        outcomes[0].re_prefilled_history_tokens, 0,
        "History tokens must NOT be re-prefilled on resume (L100.D.1)"
    );
    assert_eq!(
        outcomes[0].tail_tokens_prefilled,
        tail_delta_tokens.len(),
        "Only tail reports delta tokens must be prefilled on resume"
    );

    // Verify session state post-resume
    let entry = registry.get(&sid).expect("resumed session must exist");
    assert_eq!(
        entry.tier(),
        SessionTier::Hot,
        "Resumed session must be promoted back to Hot tier"
    );
    assert_eq!(
        entry.token_history().len(),
        prompt_tokens.len() + tail_delta_tokens.len(),
        "Token history must equal prompt_tokens + tail_delta_tokens"
    );

    Ok(())
}

#[test]
fn test_session_id_fingerprint_mismatch_rejected() -> flm_common::Result<()> {
    let config = test_model_config()?;
    let Some(engine) = test_engine(&config)? else {
        return Ok(());
    };
    let fp_a = ConfigFingerprint::from_raw(TEST_FINGERPRINT_RAW_A);
    let fp_b = ConfigFingerprint::from_raw(TEST_FINGERPRINT_RAW_B);

    let mut registry = SessionRegistry::new(
        TEST_REGISTRY_CAPACITY,
        Duration::from_secs(TEST_REGISTRY_TTL_SECS),
    );

    let sid = SessionId::scoped(TEST_CONVERSATION_ID, TEST_BRANCH_MAIN, &fp_a);
    let mut state = SessionState::for_model(&engine.model);
    state.force_cpu = true;
    state.step = 4;
    state.token_history = vec![1, 2, 3, 4];

    registry.insert_or_update_scoped(
        &sid,
        PrincipalScope::default(),
        fp_a,
        state,
        vec![0.0_f32; TEST_VOCAB_SIZE],
        Vec::new(),
    );

    let (parked, _) = registry
        .park_model_sessions(&engine, TEST_MODEL_ID, fp_a, None)
        .expect("park_model_sessions must succeed");

    // Attempting to resume with mismatched target model fingerprint must be refused
    let tail_tokens = [10u32];
    let tail_reports = [(&sid, tail_tokens.as_slice())];
    let mut logits = vec![0.0_f32; TEST_VOCAB_SIZE];

    let err = registry.resume_model_sessions(&engine, fp_b, &parked, &tail_reports, &mut logits);
    assert!(
        matches!(err, Err(RuntimeError::InvalidRequest(_))),
        "Resume under mismatched model fingerprint must be rejected with InvalidRequest"
    );

    Ok(())
}
