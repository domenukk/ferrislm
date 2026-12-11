// verification-level: V5
//! Acceptance test for Persisting Pre-Generation Anchor to Disk Prefix Cache (`Track L153.H.3`).
//!
//! Asserts that:
//! 1. The pre-generation anchor captured at prompt completion is persisted to the disk prefix cache.
//! 2. An application restart / fresh backend instance loads the persisted anchor from disk.
//! 3. The first request after relaunch reports `ReuseOutcome::AnchorRestore` on divergent history.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_agent::TokenCount;
use flm_common::GenerationConfig;
use flm_engine::Engine;
use flm_runtime::{
    GenerateRequest, LocalBackend, PrincipalScope, ReuseOutcome, RuntimeOptions, SessionId,
    TokenEvent, TtftBreakdown, get_scoped_session_ctx_checkpoints,
    take_scoped_session_ctx_checkpoints, take_session_ctx_checkpoints,
};
use flm_testkit::{DEFAULT_SMOKE_SEED, SmokeArchFamily, SmokeCheckpointSpec};
use flm_tokenizer::BpeTokenizer;
use gpu_compute::{ComputeDevice, vulkan::Context};
use tempfile::TempDir;
use tokio::sync::Mutex;

static TEST_MUTEX: Mutex<()> = Mutex::const_new(());

const INITIAL_PROMPT_LEN_U32: u32 = 5;
const INITIAL_PROMPT_LEN: usize = INITIAL_PROMPT_LEN_U32 as usize;
const INITIAL_PROMPT_TOKENS: [u32; INITIAL_PROMPT_LEN] = [10, 20, 30, 40, 50];
const DIVERGENT_SUFFIX_TOKENS: [u32; 4] = [88, 89, 90, 91];
const MAX_DECODE_TOKENS: usize = 2;
const PERSIST_SESSION_ID: &str = "test-disk-anchor-persistence-session";

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

struct TestEngineFixture {
    engine: Arc<Engine>,
    ckpt_dir: TempDir,
}

fn require_test_engine() -> TestResult<Option<TestEngineFixture>> {
    let raw_ctx = match Context::new() {
        Ok(ctx) => ctx,
        Err(err) => {
            tracing::warn!(error = %err, "Failed to create Vulkan context for test engine");
            assert!(
                !flm_testkit::gpu::require_gpu_env(),
                "Vulkan compute context is required but failed to initialize: {err}"
            );
            flm_testkit::gpu::warn_no_gpu();
            return Ok(None);
        }
    };
    let context: Arc<dyn ComputeDevice> = Arc::new(raw_ctx);
    let ckpt_dir = tempfile::tempdir()?;
    let ckpt_path = SmokeCheckpointSpec::new(SmokeArchFamily::Llama)
        .with_seed(DEFAULT_SMOKE_SEED)
        .create_in_dir(ckpt_dir.path())?;
    let model = flm_model::load_model_from_dir_with_arch(context, &ckpt_path, None)?;
    let tokenizer = Arc::new(BpeTokenizer::dummy());
    let engine = Engine::new(Arc::new(model), tokenizer, GenerationConfig::default())?;
    Ok(Some(TestEngineFixture {
        engine: Arc::new(engine),
        ckpt_dir,
    }))
}

fn extract_breakdown_and_cached(events: &[TokenEvent]) -> (Option<TtftBreakdown>, u32) {
    let mut bd = None;
    let mut cached = 0u32;
    for event in events {
        match event {
            TokenEvent::TtftBreakdown { breakdown } => {
                bd = Some(breakdown.clone());
            }
            TokenEvent::Prefilled { cached_tokens, .. } => {
                cached = *cached_tokens;
            }
            _ => {}
        }
    }
    (bd, cached)
}

fn isolated_runtime_options(spill_dir: &TempDir) -> RuntimeOptions {
    let mut options = RuntimeOptions::default();
    options.prefix_cache.min_reused_tokens = TokenCount::new(INITIAL_PROMPT_LEN_U32);
    options.state_tiering.spill_dir = Some(spill_dir.path().to_path_buf());
    options
}

#[tokio::test]
async fn test_pregen_anchor_persisted_to_disk_restores_after_relaunch() -> TestResult {
    let lock_guard = TEST_MUTEX.lock().await;

    let Some(TestEngineFixture { engine, ckpt_dir }) = require_test_engine()? else {
        drop(lock_guard);
        return Ok(());
    };

    let spill_dir = tempfile::tempdir()?;
    let session_id = SessionId::new(PERSIST_SESSION_ID);
    // Clear any previous in-memory checkpoint state for this session
    drop(take_session_ctx_checkpoints(&session_id));

    // 1. Initial run: execute turn 1 and let anchor persist to the isolated spill_dir
    let options = isolated_runtime_options(&spill_dir);
    let backend1 = LocalBackend::from_engine(Arc::clone(&engine), options.clone())?;

    let p1_tokens = INITIAL_PROMPT_TOKENS.to_vec();
    let req1 = GenerateRequest {
        prompt_tokens: Some(p1_tokens.clone()),
        max_tokens: Some(MAX_DECODE_TOKENS),
        greedy: true,
        session_id: Some(session_id.clone()),
        ..GenerateRequest::default()
    };

    let mut h1 = backend1.submit(req1)?;
    while let Some(event) = h1.recv().await {
        if matches!(event, TokenEvent::Done { .. }) {
            break;
        }
    }
    drop(h1);
    // 2. Verify Turn 1 captured the in-memory checkpoint before Runtime::shutdown clears static state,
    // then shut down backend1 to flush background disk persistence and simulate application exit.
    let reg_id_1 = backend1.registry_id();
    let default_scope = PrincipalScope::default();
    assert!(
        !get_scoped_session_ctx_checkpoints(reg_id_1, &default_scope, &session_id).is_empty(),
        "In-memory checkpoint must have been captured in turn 1"
    );
    backend1.shutdown();
    drop(backend1);
    assert!(
        take_scoped_session_ctx_checkpoints(reg_id_1, &default_scope, &session_id).is_empty(),
        "Runtime shutdown must leave zero in-memory static checkpoints across relaunch"
    );

    // 3. Relaunch: create a fresh backend instance with zero in-memory session registry state
    let backend2 = LocalBackend::from_engine(engine, options)?;

    // 4. Submit turn 2 with divergent reasoning-stripped history
    let mut p2_tokens = p1_tokens;
    p2_tokens.extend_from_slice(&DIVERGENT_SUFFIX_TOKENS);

    let req2 = GenerateRequest {
        prompt_tokens: Some(p2_tokens),
        max_tokens: Some(MAX_DECODE_TOKENS),
        greedy: true,
        session_id: Some(session_id),
        ..GenerateRequest::default()
    };

    let mut h2 = backend2.submit(req2)?;
    let mut events2 = Vec::new();
    while let Some(event) = h2.recv().await {
        let is_done = matches!(event, TokenEvent::Done { .. });
        events2.push(event);
        if is_done {
            break;
        }
    }
    drop(h2);
    backend2.shutdown();
    drop(backend2);

    let (bd_opt, cached) = extract_breakdown_and_cached(&events2);
    let bd = bd_opt.expect("Relaunched turn 2 must emit TtftBreakdown");

    // Acceptance requirement: Restart reports ReuseOutcome::AnchorRestore on the first request after relaunch!
    assert_eq!(
        cached, INITIAL_PROMPT_LEN_U32,
        "Turn 2 after relaunch must restore anchor from disk at position {INITIAL_PROMPT_LEN} (got {cached})"
    );
    assert_eq!(
        bd.reuse_outcome,
        ReuseOutcome::AnchorRestore {
            anchor_position: INITIAL_PROMPT_LEN_U32,
        },
        "Turn 2 after relaunch must report ReuseOutcome::AnchorRestore"
    );

    drop(spill_dir);
    drop(ckpt_dir);
    drop(lock_guard);
    Ok(())
}
