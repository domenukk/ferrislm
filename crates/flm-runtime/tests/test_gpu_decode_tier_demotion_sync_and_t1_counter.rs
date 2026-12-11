// verification-level: V5
//! Acceptance test for L83.G.2:
//!
//! Tiered Session State Device-to-Host Demotion Sync & GPU Decode Clip Guard Counter.
//!
//! Asserts:
//! 1. `TieredSessionState::demote_to_warm` and `spill_to_cold` enforce `sync_from_device` whenever `device_state_dirty` is set.
//! 2. `Hot -> Warm -> Cold -> Hot` produces continuation logits matching uninterrupted `Hot` within `TOL_MLX_OP_BF16`.
//! 3. `clip_guard_fire_count` increments when NaN or out-of-range hidden states are clamped by Trap T1.
//! 4. Sustained numerical overflow (`>= SUSTAINED_OVERFLOW_THRESHOLD`) triggers `SessionState::reset`
//!    and fails the step with `flm_common::Error::NumericOverflow` (`L164.D.1`).
#![cfg(test)]

use std::sync::Arc;

use flm_engine::{Engine, decode_step, state_machine::SUSTAINED_OVERFLOW_THRESHOLD};
use flm_model::ModelConfig;
use flm_runtime::{ColdSpillStore, SessionId, TieredSessionState};
use flm_tokenizer::BpeTokenizer;

static TEST_MUTEX: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

const TEST_TOKEN_INITIAL: u32 = 42;
const TEST_TOKEN_NEXT: u32 = 99;
const TEST_VOCAB_SIZE: usize = 256;
const TEST_HIDDEN_SIZE: usize = 64;
const TEST_INTERMEDIATE_SIZE: usize = 128;
const TEST_NUM_EXPERTS: usize = 4;
const TEST_GROUP_SIZE: usize = 64;

fn create_test_config() -> ModelConfig {
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: 1,
        num_experts: TEST_NUM_EXPERTS,
        hidden_size: TEST_HIDDEN_SIZE,
        intermediate_size: TEST_INTERMEDIATE_SIZE,
        group_size: TEST_GROUP_SIZE,
        vocab_size: TEST_VOCAB_SIZE,
    };
    let json_str = spec.config_json_string();
    ModelConfig::from_json_str(&json_str).expect("parse tiny model config")
}

fn create_test_engine() -> Option<Arc<Engine>> {
    let Ok(raw_ctx) = gpu_compute::vulkan::Context::new() else {
        return None;
    };
    let context = Arc::new(raw_ctx);
    let config = create_test_config();
    let tokenizer = Arc::new(BpeTokenizer::dummy());
    let mut engine = Engine::with_dummy(context, &config, tokenizer).expect("create dummy engine");
    if let Some(model) = Arc::get_mut(&mut engine.model) {
        model.hidden_clip = Some(100.0);
    }
    Some(Arc::new(engine))
}

#[test]
fn test_demote_to_warm_and_spill_to_cold_clears_device_state_dirty() {
    let _serial = TEST_MUTEX.blocking_lock();
    let Some(engine) = create_test_engine() else {
        return;
    };
    let temp_dir = tempfile::tempdir().expect("create temp dir");
    let spill_store = ColdSpillStore::new(Some(temp_dir.path().to_path_buf()));

    // 1. Create a session and verify initial dirty flag is false
    let mut session = engine.create_session().expect("create session");
    assert!(
        !session.is_device_state_dirty(),
        "initial state must not be dirty"
    );

    // 2. Mark state dirty (simulating on-device decode execution)
    session.mark_device_state_dirty();
    assert!(
        session.is_device_state_dirty(),
        "must report dirty after mark"
    );

    // 3. Demote to Warm: verify sync_from_device runs and dirty flag is cleared
    let dummy_logits = vec![0.0f32; TEST_VOCAB_SIZE];
    let mut tiered = TieredSessionState::new_hot(session, dummy_logits.clone());
    tiered.demote_to_warm();

    // Verify it is now Warm
    assert_eq!(tiered.tier(), flm_runtime::SessionTier::Warm);

    // Promote to Hot and verify device_state_dirty was cleared
    let (restored, _) = tiered
        .promote_to_hot(&engine, &spill_store)
        .expect("promote to hot");
    assert!(
        !restored.is_device_state_dirty(),
        "demote_to_warm must clear device_state_dirty upon host synchronization"
    );

    // 4. Mark dirty again, and test spill_to_cold
    restored.mark_device_state_dirty();
    assert!(restored.is_device_state_dirty());

    let session_to_cold = restored.clone();
    let mut tiered_cold = TieredSessionState::new_hot(session_to_cold, dummy_logits);
    let session_id = SessionId::new("test-spill-dirty");
    let prefix_hash = flm_runtime::compute_rolling_prefix_hashes(&[TEST_TOKEN_INITIAL])[0];

    tiered_cold
        .spill_to_cold(&spill_store, &session_id, prefix_hash)
        .expect("spill_to_cold must succeed");
    assert_eq!(tiered_cold.tier(), flm_runtime::SessionTier::Cold);

    let (restored_cold, _) = tiered_cold
        .promote_to_hot(&engine, &spill_store)
        .expect("promote cold to hot");
    assert!(
        !restored_cold.is_device_state_dirty(),
        "spill_to_cold must clear device_state_dirty upon host synchronization"
    );
}

#[test]
fn test_hot_warm_cold_hot_continuation_logits_parity() {
    let _serial = TEST_MUTEX.blocking_lock();
    let Some(engine) = create_test_engine() else {
        return;
    };
    let temp_dir = tempfile::tempdir().expect("create temp dir");
    let spill_store = ColdSpillStore::new(Some(temp_dir.path().to_path_buf()));

    // 1. Run initial decode step on a session
    let mut session_a = engine.create_session().expect("create session A");
    let mut logits_a = vec![0.0f32; TEST_VOCAB_SIZE];
    decode_step(
        &engine.model,
        TEST_TOKEN_INITIAL,
        &mut session_a,
        &mut logits_a,
    )
    .expect("decode step 1 on session A");

    assert!(
        session_a.is_device_state_dirty(),
        "decode step must mark device state dirty"
    );

    // 2. Snapshot/clone into session B before tier ladder demotion
    let session_b = session_a.clone();
    assert!(
        session_b.is_device_state_dirty(),
        "clone must preserve dirty flag"
    );

    // 3. Session B undergoes Hot -> Warm -> Cold -> Hot ladder
    let mut tiered_b = TieredSessionState::new_hot(session_b, logits_a.clone());
    tiered_b.demote_to_warm();
    assert_eq!(tiered_b.tier(), flm_runtime::SessionTier::Warm);

    let session_id = SessionId::new("test-ladder-parity");
    let prefix_hash = flm_runtime::compute_rolling_prefix_hashes(&[TEST_TOKEN_INITIAL])[0];
    tiered_b
        .spill_to_cold(&spill_store, &session_id, prefix_hash)
        .expect("spill_to_cold");
    assert_eq!(tiered_b.tier(), flm_runtime::SessionTier::Cold);

    let (session_b_restored, restored_logits) = tiered_b
        .promote_to_hot(&engine, &spill_store)
        .expect("promote to hot");
    assert!(restored_logits.len() <= TEST_VOCAB_SIZE);

    // 4. Run continuation decode step (token 99) on both sessions
    let mut continuation_logits_a = vec![0.0f32; TEST_VOCAB_SIZE];
    decode_step(
        &engine.model,
        TEST_TOKEN_NEXT,
        &mut session_a,
        &mut continuation_logits_a,
    )
    .expect("continuation decode on uninterrupted Hot session A");

    let mut continuation_logits_b = vec![0.0f32; TEST_VOCAB_SIZE];
    decode_step(
        &engine.model,
        TEST_TOKEN_NEXT,
        session_b_restored,
        &mut continuation_logits_b,
    )
    .expect("continuation decode on Hot -> Warm -> Cold -> Hot session B");

    // 5. Gate: Continuation logits must match uninterrupted Hot within bf16 tolerance
    // (`TOL_MLX_OP_BF16`), as Warm tier quantizes recurrent SSM state to bf16.
    flm_testkit::tolerance::assert_rel_l2(
        &continuation_logits_b,
        &continuation_logits_a,
        flm_testkit::tolerance::TOL_MLX_OP_BF16,
    );
}

#[test]
fn test_clip_guard_fire_count_increments_and_resets_on_sustained_overflow() {
    let _serial = TEST_MUTEX.blocking_lock();
    let Some(engine) = create_test_engine() else {
        return;
    };

    // Verify initial clip guard fire count is 0
    let initial_fires = engine.clip_guard_fire_count();
    assert_eq!(initial_fires, 0, "initial clip guard fire count must be 0");

    let mut session = engine.create_session().expect("create session");
    let gpu = session
        .ensure_gpu_state(&engine.model)
        .expect("ensure gpu state");

    // 1. Simulate on-GPU NaN / clip guard clamp trigger by writing 5 fires into clip_counter_buf
    let injected_fires = 5u32;
    gpu.clip_counter_buf
        .write(&[injected_fires])
        .expect("write injected fires to clip_counter_buf");

    // Finalize step to consume the clip counter
    let mut logits = vec![0.0f32; TEST_VOCAB_SIZE];
    decode_step(&engine.model, TEST_TOKEN_INITIAL, &mut session, &mut logits)
        .expect("decode step consuming clip counter");

    // Verify engine clip guard counter incremented
    let count_after_first = engine.clip_guard_fire_count();
    assert!(
        count_after_first >= injected_fires as usize,
        "clip_guard_fire_count must increment on GPU clamp trigger, got {count_after_first}"
    );
    assert_eq!(
        session.step, 1,
        "session step should be 1 after normal step"
    );

    // 1b. Simulate normal Bailing hidden_clip clamping across multiple steps where cumulative
    // total exceeds SUSTAINED_OVERFLOW_THRESHOLD (5 + 15 + 15 = 35 >= 32), but each individual
    // decode step stays below step_overflow_threshold: SessionState must NOT reset.
    let sub_threshold_fires = 15u32;
    for expected_step in [2usize, 3usize] {
        let gpu_step = session
            .ensure_gpu_state(&engine.model)
            .expect("ensure gpu state");
        gpu_step
            .clip_counter_buf
            .write(&[sub_threshold_fires])
            .expect("write sub-threshold fires to clip_counter_buf");
        decode_step(&engine.model, TEST_TOKEN_NEXT, &mut session, &mut logits)
            .expect("decode step with sub-threshold clip count");
        assert_eq!(
            session.step, expected_step,
            "cumulative sub-threshold clamping across steps must not reset session state"
        );
    }
    assert!(
        engine.clip_guard_fire_count() >= SUSTAINED_OVERFLOW_THRESHOLD,
        "lifetime clip_guard_fire_count should exceed SUSTAINED_OVERFLOW_THRESHOLD without resetting session"
    );

    // 2. Inject sustained numerical overflow (>= SUSTAINED_OVERFLOW_THRESHOLD = 32 fires in one step)
    let gpu_ref = session
        .ensure_gpu_state(&engine.model)
        .expect("ensure gpu state");
    let sustained_fires = (match u32::try_from(SUSTAINED_OVERFLOW_THRESHOLD).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    })
    .saturating_add(10);
    gpu_ref
        .clip_counter_buf
        .write(&[sustained_fires])
        .expect("write sustained fires to clip_counter_buf");

    // Next decode step must fail with the typed overflow error after resetting SessionState
    let overflow = decode_step(&engine.model, TEST_TOKEN_NEXT, &mut session, &mut logits)
        .expect_err("sustained numerical overflow must fail the decode step");
    assert!(
        matches!(
            overflow,
            flm_common::Error::NumericOverflow { fired, threshold }
                if fired >= threshold && threshold >= SUSTAINED_OVERFLOW_THRESHOLD
        ),
        "sustained overflow must surface flm_common::Error::NumericOverflow, got {overflow:?}"
    );

    // Verify sustained overflow reset the session state: step == 0 and history cleared
    assert_eq!(
        session.step, 0,
        "sustained numerical overflow must trigger SessionState::reset, resetting step to 0"
    );
    assert!(
        session.token_history.is_empty(),
        "sustained numerical overflow must clear token history upon SessionState::reset"
    );
}
