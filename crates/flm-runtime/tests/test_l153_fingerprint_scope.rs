// verification-level: V5
//! Acceptance test for KV-Affecting Config Fingerprint Scope (`Track L153.A.4`).
//!
//! Asserts that:
//! 1. Two requests with different tool sets but a shared 200-token system prefix reuse the shared prefix.
//! 2. A different `LoRA` adapter identity still misses the cache.
//! 3. Gate R: hashing tool definitions into `ConfigFingerprint` breaks shared-prefix reuse between different tool sets.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_agent::{TokenCount, ToolName, ToolSpec};
use flm_engine::Engine;
use flm_model::ModelConfig;
use flm_runtime::{
    AdapterIdentity, AdapterSetDigest, GenerateRequest, LocalBackend, ReuseOutcome, RuntimeOptions,
    SessionId, TokenEvent, TtftBreakdown, stage_request_tools_with_key,
};
use flm_tokenizer::BpeTokenizer;
use tokio::sync::Mutex;

const TEST_VOCAB_SIZE: usize = 1024;
const SHARED_PREFIX_TOKEN_COUNT: usize = 200;

static TEST_MUTEX: Mutex<()> = Mutex::const_new(());

fn test_model_config() -> Result<ModelConfig, Box<dyn std::error::Error>> {
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: 1,
        num_experts: 8,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: TEST_VOCAB_SIZE,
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

fn extract_breakdown_and_prefilled(events: &[TokenEvent]) -> (TtftBreakdown, TokenCount, u32) {
    let mut breakdown_opt = None;
    let mut prefilled_prompt = None;
    let mut prefilled_cached = None;

    for ev in events {
        match ev {
            TokenEvent::Prefilled {
                prompt_tokens,
                cached_tokens,
                ..
            } => {
                prefilled_prompt = Some(*prompt_tokens);
                prefilled_cached = Some(*cached_tokens);
            }
            TokenEvent::TtftBreakdown { breakdown } => {
                breakdown_opt = Some(breakdown.clone());
            }
            _ => {}
        }
    }

    let breakdown = breakdown_opt.expect("Expected TokenEvent::TtftBreakdown in event stream");
    let prompt_tokens = prefilled_prompt.expect("Expected TokenEvent::Prefilled in event stream");
    let cached_tokens = prefilled_cached.expect("Expected cached_tokens in Prefilled event");
    (breakdown, prompt_tokens, cached_tokens)
}

fn create_tool_set_a() -> Vec<ToolSpec> {
    vec![ToolSpec::new(
        ToolName::new("calculator"),
        "Math calculator".to_owned(),
        serde_json::json!({ "type": "object", "properties": { "expr": { "type": "string" } } }),
    )]
}

fn create_tool_set_b() -> Vec<ToolSpec> {
    vec![
        ToolSpec::new(
            ToolName::new("search_files"),
            "Find files matching regex".to_owned(),
            serde_json::json!({ "type": "object", "properties": { "pattern": { "type": "string" } } }),
        ),
        ToolSpec::new(
            ToolName::new("git_status"),
            "Check repo status".to_owned(),
            serde_json::json!({ "type": "object" }),
        ),
    ]
}

#[tokio::test]
async fn test_fingerprint_scope_reuses_shared_system_prefix_across_tool_sets()
-> Result<(), Box<dyn std::error::Error>> {
    let lock_guard = TEST_MUTEX.lock().await;

    let Some(engine) = require_test_engine() else {
        drop(lock_guard);
        return Ok(());
    };

    let mut options = RuntimeOptions::default();
    options.prefix_cache.ctx_checkpoints = 200;
    options.prefix_cache.min_reused_tokens = TokenCount::new(16);
    let backend = LocalBackend::from_engine(engine, options)?;
    let session_id = SessionId::new("test-fingerprint-scope-session");

    // Construct 200-token shared system prefix
    let shared_system_prefix: Vec<u32> = (0..SHARED_PREFIX_TOKEN_COUNT)
        .map(|i| match u32::try_from(i % 250 + 10).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        })
        .collect();

    // Request 1: Tools A, Adapter None, 200-token shared system prefix
    let p1_tokens = shared_system_prefix.clone();

    let tools_a = create_tool_set_a();
    let (fp1, key1) = stage_request_tools_with_key(&tools_a, None, AdapterIdentity::None);

    let req1 = GenerateRequest {
        prompt_tokens: Some(p1_tokens.clone()),
        max_tokens: Some(0),
        greedy: true,
        session_id: Some(session_id.clone()),
        config_fingerprint: Some(fp1),
        staged_tools_key: Some(key1),
        ..GenerateRequest::default()
    };

    let mut turn1_history = p1_tokens.clone();
    let mut h1 = backend.submit(req1)?;
    let mut events1 = Vec::new();
    while let Some(event) = h1.recv().await {
        if let TokenEvent::Delta { token, .. } = event {
            turn1_history.push(token.get());
        }
        let is_done = matches!(event, TokenEvent::Done { .. });
        events1.push(event);
        if is_done {
            break;
        }
    }

    let (breakdown1, _prompt1, cached1) = extract_breakdown_and_prefilled(&events1);
    assert_eq!(cached1, 0, "Request 1 must be cold prefill");
    assert_eq!(breakdown1.reuse_outcome, ReuseOutcome::Cold);

    // Request 2: Tools B (DIFFERENT tool set!), Adapter None (SAME adapter), shared 200-token prefix
    let mut p2_tokens = turn1_history.clone();
    p2_tokens.extend_from_slice(&[401, 402, 403, 404]); // Suffix 2

    let tools_b = create_tool_set_b();
    let (fp2, key2) = stage_request_tools_with_key(&tools_b, None, AdapterIdentity::None);

    // Invariant: Fingerprints must be equal because adapter is identical, despite tool differences!
    assert_eq!(
        fp1, fp2,
        "ConfigFingerprint must be identical when adapter matches, independent of tool declarations"
    );

    let req2 = GenerateRequest {
        prompt_tokens: Some(p2_tokens),
        max_tokens: Some(2),
        greedy: true,
        session_id: Some(session_id.clone()),
        config_fingerprint: Some(fp2),
        staged_tools_key: Some(key2),
        ..GenerateRequest::default()
    };

    let mut h2 = backend.submit(req2)?;
    let mut events2 = Vec::new();
    while let Some(event) = h2.recv().await {
        let is_done = matches!(event, TokenEvent::Done { .. });
        events2.push(event);
        if is_done {
            break;
        }
    }

    let (breakdown2, _prompt2, cached2) = extract_breakdown_and_prefilled(&events2);

    // Invariant: Shared 200-token system prefix must be reused across different tool sets!
    assert!(
        cached2 as usize >= SHARED_PREFIX_TOKEN_COUNT,
        "Request 2 must reuse at least the 200-token shared prefix (got cached={cached2}, expected >= {SHARED_PREFIX_TOKEN_COUNT})"
    );
    assert!(
        matches!(
            breakdown2.reuse_outcome,
            ReuseOutcome::Extension | ReuseOutcome::AnchorRestore { .. }
        ),
        "Expected prefix cache reuse outcome, got {:?}",
        breakdown2.reuse_outcome
    );

    // Request 3: Different LoRA Adapter Identity -> MUST MISS
    let different_adapter = AdapterIdentity::from_digest(AdapterSetDigest([0x77; 32]));
    let (fp3, key3) = stage_request_tools_with_key(&tools_a, None, different_adapter);
    assert_ne!(
        fp1, fp3,
        "Distinct adapter identity must produce distinct ConfigFingerprint"
    );

    let mut p3_tokens = shared_system_prefix.clone();
    p3_tokens.extend_from_slice(&[501, 502]);

    let req3 = GenerateRequest {
        prompt_tokens: Some(p3_tokens),
        max_tokens: Some(2),
        greedy: true,
        session_id: Some(session_id),
        config_fingerprint: Some(fp3),
        staged_tools_key: Some(key3),
        ..GenerateRequest::default()
    };

    let mut h3 = backend.submit(req3)?;
    let mut events3 = Vec::new();
    while let Some(event) = h3.recv().await {
        let is_done = matches!(event, TokenEvent::Done { .. });
        events3.push(event);
        if is_done {
            break;
        }
    }

    let (breakdown3, _prompt3, cached3) = extract_breakdown_and_prefilled(&events3);
    assert_eq!(
        cached3, 0,
        "Different adapter identity must not reuse cache from another adapter"
    );
    assert!(
        matches!(
            breakdown3.reuse_outcome,
            ReuseOutcome::Miss { .. } | ReuseOutcome::Cold
        ),
        "Expected miss outcome for different adapter, got {:?}",
        breakdown3.reuse_outcome
    );

    drop(lock_guard);
    Ok(())
}
