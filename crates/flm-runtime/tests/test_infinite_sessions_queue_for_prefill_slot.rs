// verification-level: V5
//! Integration tests for L76.F.1: Infinite Sessions via Prefill Admission Queue & Gated Execution Slots.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::{Arc, atomic::AtomicBool};

use flm_agent::TurnId;
use flm_engine::Engine;
use flm_model::ModelConfig;
use flm_runtime::{
    DEFAULT_CONCURRENT_PREFILL_SLOTS, DEFAULT_MAX_ACTIVE_PREFILL_SLOTS, FinishReason,
    GenerateRequest, LocalBackend, PrefillAdmissionQueue, PrefillAdmissionTracker, RunPriority,
    Runtime, RuntimeOptions, Scheduling, SessionId, StateTieringConfig, TokenEvent,
};
use flm_tokenizer::BpeTokenizer;
use tokio::sync::mpsc;

const TINY_HIDDEN_SIZE: usize = 64;
const TINY_INTERMEDIATE_SIZE: usize = 128;
const TINY_VOCAB_SIZE: usize = 1024;
const TINY_NUM_LAYERS: usize = 1;
const TINY_GROUP_SIZE: usize = 64;
const TINY_NUM_EXPERTS: usize = 8;

const INFINITE_SESSION_COUNT: usize = 8;
const SINGLE_PREFILL_SLOT: usize = 1;
const DUAL_PREFILL_SLOTS: usize = 2;
const TIER_MAX_HOT: usize = 2;
const TIER_MAX_WARM: usize = 3;
const TIER_MAX_COLD: usize = 12;
const OPERATOR_CAP_SESSIONS: usize = 3;
const OPERATOR_CAP_TOTAL_REQUESTS: usize = 6;
const GENERATED_TOKENS_PER_TURN: usize = 3;
const TEST_QUEUE_DEPTH: usize = 64;
const CHANNEL_CAPACITY: usize = 16;

const BASE_PROMPT_TOKENS: [u32; 4] = [10, 20, 30, 40];
const EXTENDED_PROMPT_SUFFIX: [u32; 3] = [50, 60, 70];

const SESSION_PREFIX_INFINITE: &str = "inf-session-";
const SESSION_PREFIX_CAPPED: &str = "capped-session-";
const SESSION_ID_BULK_1: &str = "prio-bulk-1";
const SESSION_ID_BULK_2: &str = "prio-bulk-2";
const SESSION_ID_BG_1: &str = "prio-bg-1";
const SESSION_ID_INTERACTIVE_1: &str = "prio-interactive-1";
const SESSION_ID_INTERACTIVE_2: &str = "prio-interactive-2";
const TURN_PREFIX_PRIO: &str = "turn-prio-";

fn test_model_config() -> Result<ModelConfig, Box<dyn std::error::Error>> {
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: TINY_NUM_LAYERS,
        num_experts: TINY_NUM_EXPERTS,
        hidden_size: TINY_HIDDEN_SIZE,
        intermediate_size: TINY_INTERMEDIATE_SIZE,
        group_size: TINY_GROUP_SIZE,
        vocab_size: TINY_VOCAB_SIZE,
    };
    let json_str = spec.config_json_string();
    let config = ModelConfig::from_json_str(&json_str)?;
    Ok(config)
}

fn require_test_engine() -> Option<Arc<Engine>> {
    let Ok(raw_ctx) = gpu_compute::vulkan::Context::new() else {
        return None;
    };
    let context = Arc::new(raw_ctx);
    let config = test_model_config().expect("parse test model config");
    let tokenizer = Arc::new(BpeTokenizer::dummy());
    let mut engine = Engine::with_dummy(context, &config, tokenizer).expect("create dummy engine");
    engine.force_cpu = true;
    Some(Arc::new(engine))
}

fn session_prompt_tokens(session_idx: usize) -> Vec<u32> {
    let mut tokens = Vec::with_capacity(BASE_PROMPT_TOKENS.len() + 1);
    tokens.extend_from_slice(&BASE_PROMPT_TOKENS);
    let idx_u32 = match u32::try_from(session_idx).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    tokens.push(100 + idx_u32);
    tokens
}

#[test]
fn test_default_options_enable_infinite_sessions_and_gated_prefill_slots() {
    let default_opts = RuntimeOptions::default();
    assert_eq!(
        default_opts.max_sessions, None,
        "RuntimeOptions::max_sessions must default to None (infinite sessions delegated to Hot->Warm->Cold tiering)"
    );
    assert_eq!(
        default_opts.max_active_prefill_slots, DEFAULT_MAX_ACTIVE_PREFILL_SLOTS,
        "RuntimeOptions::max_active_prefill_slots must default to DEFAULT_MAX_ACTIVE_PREFILL_SLOTS (1)"
    );
    assert_eq!(
        default_opts.effective_max_sessions(),
        usize::MAX,
        "effective_max_sessions() must return usize::MAX when max_sessions is None"
    );
    assert_eq!(
        default_opts.effective_prefill_slots(),
        DEFAULT_MAX_ACTIVE_PREFILL_SLOTS
    );

    let concurrent_opts = RuntimeOptions::concurrent();
    assert_eq!(concurrent_opts.max_sessions, None);
    assert_eq!(
        concurrent_opts.max_active_prefill_slots, DEFAULT_CONCURRENT_PREFILL_SLOTS,
        "RuntimeOptions::concurrent() must default max_active_prefill_slots to 2"
    );
}

#[test]
fn test_prefill_admission_queue_fifo_and_priority_ordering() {
    let tracker = Arc::new(PrefillAdmissionTracker::new(SINGLE_PREFILL_SLOT));
    let mut queue = PrefillAdmissionQueue::new(SINGLE_PREFILL_SLOT, Arc::clone(&tracker));

    let make_enqueued =
        |q: &mut PrefillAdmissionQueue, seq_idx: usize, sid: &str, priority: RunPriority| {
            let (tx, _rx) = mpsc::channel(CHANNEL_CAPACITY);
            let req = GenerateRequest {
                prompt_tokens: Some(BASE_PROMPT_TOKENS.to_vec()),
                max_tokens: Some(GENERATED_TOKENS_PER_TURN),
                session_id: Some(SessionId::new(sid)),
                priority,
                ..GenerateRequest::default()
            };
            q.enqueue(
                TurnId::new(format!("{TURN_PREFIX_PRIO}{seq_idx}")),
                Box::new(req),
                tx,
                Arc::new(AtomicBool::new(false)),
            );
        };

    // Enqueue 5 requests across Bulk, Background, and Interactive priorities while slot 0 is free
    make_enqueued(&mut queue, 1, SESSION_ID_BULK_1, RunPriority::Bulk);
    make_enqueued(&mut queue, 2, SESSION_ID_BULK_2, RunPriority::Bulk);
    make_enqueued(&mut queue, 3, SESSION_ID_BG_1, RunPriority::Background);
    make_enqueued(
        &mut queue,
        4,
        SESSION_ID_INTERACTIVE_1,
        RunPriority::Interactive,
    );
    make_enqueued(
        &mut queue,
        5,
        SESSION_ID_INTERACTIVE_2,
        RunPriority::Interactive,
    );

    assert_eq!(queue.len(), 5);
    assert!(queue.has_available_slot());

    // Wave 1: Only 1 active prefill slot is available; must admit Interactive #1 first (highest priority, earliest FIFO within Interactive)
    let first = queue.try_acquire_next();
    assert!(first.is_some(), "Expected first admission to succeed");
    let first_sid = first
        .as_ref()
        .and_then(|t| t.req.session_id.as_ref())
        .map(SessionId::as_str);
    assert_eq!(first_sid, Some(SESSION_ID_INTERACTIVE_1));

    // While slot is occupied, no additional prefill can be admitted
    assert!(!queue.has_available_slot());
    assert!(
        queue.try_acquire_next().is_none(),
        "Saturated prefill slot must gate further admissions until release_slot()"
    );

    // Release slot -> Interactive #2 must be admitted next (FIFO within Interactive)
    queue.release_slot();
    let second_sid = queue
        .try_acquire_next()
        .and_then(|t| t.req.session_id)
        .map(|s| s.as_str().to_owned());
    assert_eq!(second_sid.as_deref(), Some(SESSION_ID_INTERACTIVE_2));

    // Release slot -> Background #1 must be admitted next
    queue.release_slot();
    let third_sid = queue
        .try_acquire_next()
        .and_then(|t| t.req.session_id)
        .map(|s| s.as_str().to_owned());
    assert_eq!(third_sid.as_deref(), Some(SESSION_ID_BG_1));

    // Release slot -> Bulk #1 then Bulk #2 in FIFO order
    queue.release_slot();
    let fourth_sid = queue
        .try_acquire_next()
        .and_then(|t| t.req.session_id)
        .map(|s| s.as_str().to_owned());
    assert_eq!(fourth_sid.as_deref(), Some(SESSION_ID_BULK_1));

    queue.release_slot();
    let fifth_sid = queue
        .try_acquire_next()
        .and_then(|t| t.req.session_id)
        .map(|s| s.as_str().to_owned());
    assert_eq!(fifth_sid.as_deref(), Some(SESSION_ID_BULK_2));
    queue.release_slot();

    let snap = tracker.snapshot();
    assert_eq!(snap.max_active_slots, SINGLE_PREFILL_SLOT);
    assert_eq!(snap.peak_active_slots, SINGLE_PREFILL_SLOT);
    assert_eq!(snap.total_enqueued, 5);
    assert_eq!(snap.total_admitted, 5);
    assert_eq!(snap.active_slots, 0);
    assert_eq!(snap.queued_requests, 0);
}

#[tokio::test]
async fn test_infinite_sessions_queue_for_prefill_slot_and_tier_without_eviction()
-> Result<(), Box<dyn std::error::Error>> {
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let temp_dir = tempfile::tempdir()?;
    let tiering = StateTieringConfig {
        max_hot_sessions: TIER_MAX_HOT,
        max_warm_sessions: TIER_MAX_WARM,
        max_cold_sessions: TIER_MAX_COLD,
        spill_dir: Some(temp_dir.path().to_path_buf()),
    };
    let options = RuntimeOptions {
        max_sessions: None,
        max_active_prefill_slots: SINGLE_PREFILL_SLOT,
        max_queue_depth: TEST_QUEUE_DEPTH,
        scheduling: Scheduling::RoundRobin {
            quantum_tokens: flm_runtime::DEFAULT_QUANTUM_TOKENS,
        },
        state_tiering: tiering,
        ..RuntimeOptions::default()
    };

    let runtime = Runtime::new(engine, options)?;

    // Submit N = 8 sessions concurrently (N > max_active_prefill_slots = 1, and N > max_hot + max_warm = 5)
    let mut handles = Vec::with_capacity(INFINITE_SESSION_COUNT);
    for session_idx in 0..INFINITE_SESSION_COUNT {
        let sid = SessionId::new(format!("{SESSION_PREFIX_INFINITE}{session_idx}"));
        let req = GenerateRequest {
            prompt_tokens: Some(session_prompt_tokens(session_idx)),
            max_tokens: Some(GENERATED_TOKENS_PER_TURN),
            temperature: 0.0,
            session_id: Some(sid),
            ..GenerateRequest::default()
        };
        let handle = runtime.submit(req)?;
        handles.push(handle);
    }

    for (idx, mut handle) in handles.into_iter().enumerate() {
        let mut saw_prefilled = false;
        let mut delta_count = 0usize;
        let mut finish_reason = None;

        while let Some(event) = handle.recv().await {
            match event {
                TokenEvent::Prefilled { .. } => {
                    saw_prefilled = true;
                }
                TokenEvent::Delta { .. } => {
                    delta_count += 1;
                }
                TokenEvent::Done { reason, .. } => {
                    finish_reason = Some(reason);
                    break;
                }
                TokenEvent::Failed(err) => {
                    return Err(format!("Session {idx} failed unexpectedly: {err}").into());
                }
                _ => {}
            }
        }

        assert!(
            saw_prefilled,
            "Session {idx} must emit TokenEvent::Prefilled after acquiring prefill slot"
        );
        assert_eq!(
            delta_count, GENERATED_TOKENS_PER_TURN,
            "Session {idx} must generate all requested tokens"
        );
        assert!(
            matches!(
                finish_reason,
                Some(FinishReason::Length | FinishReason::Stop)
            ),
            "Session {idx} must complete cleanly, got {finish_reason:?}"
        );
    }

    let prefill_stats = runtime.prefill_admission_stats();
    assert_eq!(prefill_stats.max_active_slots, SINGLE_PREFILL_SLOT);
    assert!(
        prefill_stats.peak_active_slots <= SINGLE_PREFILL_SLOT,
        "Peak active prefill slots ({}) must never exceed max_active_prefill_slots ({})",
        prefill_stats.peak_active_slots,
        SINGLE_PREFILL_SLOT
    );
    assert_eq!(
        prefill_stats.total_enqueued,
        u64::try_from(INFINITE_SESSION_COUNT)?,
        "All N sessions must enter the prefill admission queue"
    );
    assert_eq!(
        prefill_stats.total_admitted,
        u64::try_from(INFINITE_SESSION_COUNT)?,
        "All N sessions must be admitted sequentially through the prefill slot gate"
    );
    assert_eq!(prefill_stats.active_slots, 0);
    assert_eq!(prefill_stats.queued_requests, 0);

    // Verify all 8 sessions are retained via Hot -> Warm -> Cold tiering without session-limit eviction
    let stats = runtime.stats();
    assert_eq!(
        stats.active_sessions, INFINITE_SESSION_COUNT,
        "With max_sessions: None, all {INFINITE_SESSION_COUNT} sessions must be retained across Hot/Warm/Cold tiers"
    );
    let tier_counts = stats.tier_counts.expect("tier_counts present");
    assert_eq!(
        tier_counts.evicted, 0,
        "Zero sessions should be evicted when max_sessions is None"
    );
    assert!(
        tier_counts.cold > 0,
        "Sessions exceeding Hot ({TIER_MAX_HOT}) + Warm ({TIER_MAX_WARM}) must spill to Cold tier (got {tier_counts:?})"
    );

    // Submit a second turn on session 0 (which was demoted to Cold tier) to prove Cold -> Hot promotion and prefix reuse
    let mut extended_tokens = session_prompt_tokens(0);
    extended_tokens.extend_from_slice(&EXTENDED_PROMPT_SUFFIX);
    let follow_up_req = GenerateRequest {
        prompt_tokens: Some(extended_tokens),
        max_tokens: Some(GENERATED_TOKENS_PER_TURN),
        temperature: 0.0,
        session_id: Some(SessionId::new(format!("{SESSION_PREFIX_INFINITE}0"))),
        ..GenerateRequest::default()
    };
    let mut follow_up_handle = runtime.submit(follow_up_req)?;
    let mut reused_tokens = 0u32;
    while let Some(event) = follow_up_handle.recv().await {
        if let TokenEvent::Done { reason, usage } = event {
            assert!(matches!(reason, FinishReason::Length | FinishReason::Stop));
            reused_tokens = usage.cached_tokens.unwrap_or(0);
            break;
        }
    }
    assert!(
        reused_tokens > 0,
        "Cold-spilled session 0 must be promoted back to Hot and reuse prefix tokens on turn 2"
    );

    runtime.shutdown();
    Ok(())
}

#[tokio::test]
async fn test_dual_prefill_slots_and_optional_operator_cap()
-> Result<(), Box<dyn std::error::Error>> {
    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let options = RuntimeOptions {
        max_sessions: Some(OPERATOR_CAP_SESSIONS),
        max_active_prefill_slots: DUAL_PREFILL_SLOTS,
        max_queue_depth: TEST_QUEUE_DEPTH,
        scheduling: Scheduling::Exclusive,
        ..RuntimeOptions::default()
    };
    let backend = LocalBackend::from_engine(engine, options)?;

    let mut handles = Vec::with_capacity(OPERATOR_CAP_TOTAL_REQUESTS);
    for idx in 0..OPERATOR_CAP_TOTAL_REQUESTS {
        let sid = SessionId::new(format!("{SESSION_PREFIX_CAPPED}{idx}"));
        let req = GenerateRequest {
            prompt_tokens: Some(session_prompt_tokens(idx)),
            max_tokens: Some(GENERATED_TOKENS_PER_TURN),
            temperature: 0.0,
            session_id: Some(sid),
            ..GenerateRequest::default()
        };
        handles.push(backend.submit(req)?);
    }

    for mut handle in handles {
        while let Some(event) = handle.recv().await {
            match event {
                TokenEvent::Done { reason, .. } => {
                    assert!(matches!(reason, FinishReason::Length | FinishReason::Stop));
                    break;
                }
                TokenEvent::Failed(err) => {
                    return Err(format!("Unexpected failure: {err}").into());
                }
                _ => {}
            }
        }
    }

    let prefill_stats = backend.runtime().prefill_admission_stats();
    assert_eq!(prefill_stats.max_active_slots, DUAL_PREFILL_SLOTS);
    assert!(
        prefill_stats.peak_active_slots <= DUAL_PREFILL_SLOTS,
        "Peak active prefill slots ({}) must be <= DUAL_PREFILL_SLOTS ({})",
        prefill_stats.peak_active_slots,
        DUAL_PREFILL_SLOTS
    );
    assert_eq!(
        prefill_stats.total_admitted,
        u64::try_from(OPERATOR_CAP_TOTAL_REQUESTS)?
    );

    let stats = backend.current_stats();
    assert_eq!(
        stats.active_sessions, OPERATOR_CAP_SESSIONS,
        "Explicit operator cap Some({OPERATOR_CAP_SESSIONS}) must cap retained sessions at {OPERATOR_CAP_SESSIONS}"
    );

    backend.shutdown();
    Ok(())
}
