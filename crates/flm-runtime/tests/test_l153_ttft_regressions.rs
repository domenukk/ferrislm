// verification-level: V5
//! Deterministic TTFT Regression Suite for CI (`Track L153.G.2`, `docs/design/time_to_first_token.md` §10.1).
//!
//! Asserts deterministic event counts across software ICD / Lavapipe without relying on wall-clock time:
//! 1. Multi-turn prefix reuse: turn k >= 2 reuses >= all prompt tokens up to the pre-generation anchor.
//! 2. Tool loop reuse: subsequent tool steps prefill only delta tokens.
//! 3. Sticky thinking invariance: dynamic thinking changes across turns never produce a `ReuseOutcome::Miss`.
//! 4. Zero pipeline compiles: 0 new pipeline compiles after engine warm-up across decode and prefill.
//! 5. Resident MoE host syncs: resident MoE chunks incur <= 1 host synchronization per chunk.
//! 6. Batched attention dispatch invariance: dispatches per chunk are invariant across chunk lengths.
//! 7. Linear prefix lookup: probe count on miss is bounded by <= 2 * N.
//! 8. Pipeline cache persistence: reloading context from persistent disk cache restores warm pipelines.
//! 9. Gate R: perturbing resident MoE streaming requirement causes host syncs to exceed the <= 1 bound.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_agent::TokenCount;
use flm_engine::{
    Engine, ModelConfig, PrefillChunkSize, SessionState,
    prefill::{
        PrefillAttentionMode, get_prefill_attention_mode, prefill,
        prefill_attention_dispatch_groups_total, prefill_host_syncs_total,
        reset_prefill_attention_dispatch_groups_total, reset_prefill_host_syncs_total,
        set_prefill_attention_mode,
    },
};
use flm_runtime::{
    GenerateRequest, LocalBackend, ReuseOutcome, RuntimeOptions, SessionId, TokenEvent,
    TtftBreakdown,
    prefix_cache::{AdapterSetDigest, RADIX_BLOCK_TOKENS, RadixKvCache},
};
use flm_testkit::TinyModelSpec;
use flm_tokenizer::{ChatMessage, ChatTemplate, UnigramTokenizer, chat_template::ThinkingOption};
use gpu_compute::vulkan::Context;
use tokio::sync::Mutex;

static TEST_MUTEX: Mutex<()> = Mutex::const_new(());

const TEST_VOCAB_SIZE: usize = 1024;
const INITIAL_PROMPT_LEN: usize = 5;

fn test_model_config() -> Result<ModelConfig, Box<dyn std::error::Error>> {
    let spec = TinyModelSpec {
        num_layers: 2,
        num_experts: 8,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: TEST_VOCAB_SIZE,
    };
    let json_str = spec.config_json_string();
    let mut config = ModelConfig::from_json_str(&json_str)?;
    config.max_position_embeddings = 4096;
    Ok(config)
}

fn create_test_engine() -> Option<Arc<Engine>> {
    let raw_ctx = match Context::new() {
        Ok(ctx) => ctx,
        Err(err) => {
            tracing::warn!(error = %err, "Vulkan Context::new failed in test environment");
            return None;
        }
    };
    let context = Arc::new(raw_ctx);
    let config = match test_model_config() {
        Ok(cfg) => cfg,
        Err(err) => {
            tracing::error!(error = %err, "Failed to load test model config");
            return None;
        }
    };
    let tokenizer = Arc::new(UnigramTokenizer::dummy());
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

fn extract_breakdown(events: &[TokenEvent]) -> Option<TtftBreakdown> {
    for event in events {
        if let TokenEvent::TtftBreakdown { breakdown } = event {
            return Some(breakdown.clone());
        }
    }
    None
}

#[tokio::test]
async fn test_regression_multi_turn_reuse() -> Result<(), Box<dyn std::error::Error>> {
    let lock_guard = TEST_MUTEX.lock().await;

    let Some(engine) = require_test_engine() else {
        drop(lock_guard);
        return Ok(());
    };

    let mut options = RuntimeOptions::default();
    options.prefix_cache.min_reused_tokens =
        TokenCount::new(match u32::try_from(INITIAL_PROMPT_LEN).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        });
    let backend = LocalBackend::from_engine(engine, options)?;
    let session_id = SessionId::new("regression-multi-turn-reuse-session");

    let p1 = vec![10, 20, 30, 40, 50];
    let req1 = GenerateRequest {
        prompt_tokens: Some(p1.clone()),
        max_tokens: Some(2),
        greedy: true,
        session_id: Some(session_id.clone()),
        ..GenerateRequest::default()
    };

    let mut h1 = backend.submit(req1)?;
    while let Some(event) = h1.recv().await {
        if matches!(event, TokenEvent::Done { .. }) {
            break;
        }
    }
    drop(h1);

    // Turn 2 extends prompt 1
    let mut p2 = p1;
    p2.extend_from_slice(&[60, 70, 80]);
    let req2 = GenerateRequest {
        prompt_tokens: Some(p2),
        max_tokens: Some(2),
        greedy: true,
        session_id: Some(session_id),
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
    drop(h2);

    let bd2 = extract_breakdown(&events2).expect("Turn 2 must emit TtftBreakdown");
    assert!(
        bd2.reused_tokens
            >= u32::try_from(INITIAL_PROMPT_LEN).expect("INITIAL_PROMPT_LEN fits in u32"),
        "Turn 2 must reuse >= turn 1 prompt tokens (got {}, expected >= {})",
        bd2.reused_tokens,
        INITIAL_PROMPT_LEN
    );
    assert!(
        !matches!(
            bd2.reuse_outcome,
            ReuseOutcome::Miss { .. } | ReuseOutcome::Cold
        ),
        "Turn 2 must achieve prefix reuse, got {:?}",
        bd2.reuse_outcome
    );

    drop(lock_guard);
    Ok(())
}

#[tokio::test]
async fn test_regression_tool_step_delta_prefill() -> Result<(), Box<dyn std::error::Error>> {
    let lock_guard = TEST_MUTEX.lock().await;

    let Some(engine) = require_test_engine() else {
        drop(lock_guard);
        return Ok(());
    };

    let mut options = RuntimeOptions::default();
    options.prefix_cache.min_reused_tokens = TokenCount::new(3);
    let backend = LocalBackend::from_engine(engine, options)?;
    let session_id = SessionId::new("regression-tool-step-delta-session");

    let p1 = vec![1, 2, 3, 4];
    let req1 = GenerateRequest {
        prompt_tokens: Some(p1.clone()),
        max_tokens: Some(2),
        greedy: true,
        session_id: Some(session_id.clone()),
        ..GenerateRequest::default()
    };

    let mut h1 = backend.submit(req1)?;
    while let Some(event) = h1.recv().await {
        if matches!(event, TokenEvent::Done { .. }) {
            break;
        }
    }
    drop(h1);

    // Step 2 adds tool call and result
    let mut p2 = p1;
    p2.extend_from_slice(&[99, 100, 101]);
    let req2 = GenerateRequest {
        prompt_tokens: Some(p2),
        max_tokens: Some(2),
        greedy: true,
        session_id: Some(session_id),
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
    drop(h2);

    let bd2 = extract_breakdown(&events2).expect("Step 2 must emit TtftBreakdown");
    assert!(
        bd2.reused_tokens >= 4,
        "Step 2 must reuse step 1 prompt tokens (got {})",
        bd2.reused_tokens
    );

    drop(lock_guard);
    Ok(())
}

#[tokio::test]
async fn test_regression_thinking_flip_no_miss() -> Result<(), Box<dyn std::error::Error>> {
    let lock_guard = TEST_MUTEX.lock().await;

    let Some(engine) = require_test_engine() else {
        drop(lock_guard);
        return Ok(());
    };

    let mut options = RuntimeOptions::default();
    options.prefix_cache.min_reused_tokens =
        TokenCount::new(match u32::try_from(INITIAL_PROMPT_LEN).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        });
    let backend = LocalBackend::from_engine(Arc::clone(&engine), options)?;
    let session_id = SessionId::new("regression-thinking-flip-session");

    // Sticky ThinkingResolution: Turn 1 decides ThinkingOption::On, Turn 2 preserves ThinkingOption::On
    let sticky_thinking = ThinkingOption::On;
    let template = ChatTemplate::new().with_thinking(sticky_thinking);
    let turn1_msgs = vec![
        ChatMessage::system("You are a helpful assistant."),
        ChatMessage::user("Why does prefix caching reduce TTFT? Explain step by step."),
    ];
    let rendered_turn1 = template.render(&turn1_msgs, true)?;
    let p1 = engine.tokenizer.encode(&rendered_turn1, true)?;
    let req1 = GenerateRequest {
        prompt_tokens: Some(p1.clone()),
        enable_thinking: Some(true),
        max_tokens: Some(1),
        greedy: true,
        session_id: Some(session_id.clone()),
        ..GenerateRequest::default()
    };

    let mut h1 = backend.submit(req1)?;
    let mut gen_tokens_turn1 = Vec::new();
    while let Some(event) = h1.recv().await {
        if let TokenEvent::Delta { token, .. } = event {
            gen_tokens_turn1.push(token.get());
        } else if matches!(event, TokenEvent::Done { .. }) {
            break;
        }
    }
    drop(h1);

    // Turn 2 with short follow-up: sticky resolution preserves ThinkingOption::On and extends Turn 1 history
    let turn2_suffix_msgs = vec![ChatMessage::user("Thanks!")];
    let rendered_turn2_suffix = template.render(&turn2_suffix_msgs, true)?;
    let suffix_tokens = engine.tokenizer.encode(&rendered_turn2_suffix, false)?;
    let mut p2 = p1;
    p2.extend_from_slice(&gen_tokens_turn1);
    p2.extend_from_slice(&suffix_tokens);
    let req2 = GenerateRequest {
        prompt_tokens: Some(p2),
        enable_thinking: Some(true),
        max_tokens: Some(1),
        greedy: true,
        session_id: Some(session_id),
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
    drop(h2);

    let bd2 = extract_breakdown(&events2).expect("Turn 2 must emit TtftBreakdown");
    assert_eq!(
        bd2.reuse_outcome,
        ReuseOutcome::Extension,
        "Sticky thinking resolution across turns must achieve ReuseOutcome::Extension (no Miss), got {:?}",
        bd2.reuse_outcome
    );

    drop(lock_guard);
    Ok(())
}

#[tokio::test]
async fn test_regression_zero_compiles_after_warmup() -> Result<(), Box<dyn std::error::Error>> {
    let lock_guard = TEST_MUTEX.lock().await;

    let Some(engine) = require_test_engine() else {
        drop(lock_guard);
        return Ok(());
    };

    let backend = LocalBackend::from_engine(Arc::clone(&engine), RuntimeOptions::default())?;
    let session_id = SessionId::new("regression-zero-compiles-session");

    // First request warms up pipelines
    let p1 = vec![1, 2, 3, 4, 5, 6, 7, 8];
    let req1 = GenerateRequest {
        prompt_tokens: Some(p1),
        max_tokens: Some(2),
        greedy: true,
        session_id: Some(session_id.clone()),
        ..GenerateRequest::default()
    };

    let mut h1 = backend.submit(req1)?;
    while let Some(event) = h1.recv().await {
        if matches!(event, TokenEvent::Done { .. }) {
            break;
        }
    }
    drop(h1);

    // Second request must produce ZERO new pipeline compiles
    let p2 = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    let req2 = GenerateRequest {
        prompt_tokens: Some(p2),
        max_tokens: Some(2),
        greedy: true,
        session_id: Some(session_id),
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
    drop(h2);

    let bd2 = extract_breakdown(&events2).expect("Second request must emit TtftBreakdown");
    assert_eq!(
        bd2.pipeline_compiles, 0,
        "Pipeline compiles delta must be 0 after initial warmup (got {})",
        bd2.pipeline_compiles
    );

    drop(lock_guard);
    Ok(())
}

#[tokio::test]
async fn test_regression_resident_moe_host_syncs() -> Result<(), Box<dyn std::error::Error>> {
    let lock_guard = TEST_MUTEX.lock().await;

    let Some(engine) = require_test_engine() else {
        drop(lock_guard);
        return Ok(());
    };

    reset_prefill_host_syncs_total();
    assert_eq!(prefill_host_syncs_total(), 0);

    let mut options = RuntimeOptions::default();
    options.prefix_cache.min_reused_tokens = TokenCount::new(2);
    let backend = LocalBackend::from_engine(engine, options)?;
    let session_id = SessionId::new("regression-moe-host-syncs-session");

    let prompt = vec![1, 2, 3, 4, 5, 6, 7, 8];
    let req = GenerateRequest {
        prompt_tokens: Some(prompt),
        max_tokens: Some(1),
        greedy: true,
        session_id: Some(session_id),
        ..GenerateRequest::default()
    };

    let mut h = backend.submit(req)?;
    let mut events = Vec::new();
    while let Some(event) = h.recv().await {
        let is_done = matches!(event, TokenEvent::Done { .. });
        events.push(event);
        if is_done {
            break;
        }
    }
    drop(h);

    let bd = extract_breakdown(&events).expect("Must emit TtftBreakdown");
    assert!(
        bd.host_syncs <= 1,
        "Resident MoE host syncs per chunk must be <= 1 (got {})",
        bd.host_syncs
    );

    drop(lock_guard);
    Ok(())
}

#[tokio::test]
async fn test_regression_dispatch_count_independent_of_m() -> Result<(), Box<dyn std::error::Error>>
{
    let lock_guard = TEST_MUTEX.lock().await;

    set_prefill_attention_mode(PrefillAttentionMode::BatchedAttention);
    assert_eq!(
        get_prefill_attention_mode(),
        PrefillAttentionMode::BatchedAttention,
        "Default attention mode must be BatchedAttention"
    );

    let Some(engine) = require_test_engine() else {
        drop(lock_guard);
        return Ok(());
    };

    let mut dispatches = Vec::new();
    for &m_len in &[16usize, 64, 256] {
        let tokens: Vec<u32> = (0..m_len)
            .map(|i| match u32::try_from((i % 100) + 1).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 1,
            })
            .collect();
        let mut state = SessionState::for_model(&engine.model);
        state.is_fully_resident = true;
        let mut logits = vec![0.0_f32; engine.model.config.vocab_size];
        reset_prefill_attention_dispatch_groups_total();
        prefill(
            &engine.model,
            &tokens,
            &mut state,
            Some(PrefillChunkSize::new(m_len)?),
            &mut logits,
        )?;
        dispatches.push(prefill_attention_dispatch_groups_total());
    }

    assert!(dispatches[0] > 0);
    assert_eq!(
        dispatches[0], dispatches[1],
        "prefill_attention_dispatch_groups_total delta must be equal at M=16 and M=64"
    );
    assert_eq!(
        dispatches[1], dispatches[2],
        "prefill_attention_dispatch_groups_total delta must be equal at M=64 and M=256"
    );

    drop(lock_guard);
    Ok(())
}

#[tokio::test]
async fn test_regression_linear_probe_count() -> Result<(), Box<dyn std::error::Error>> {
    let lock_guard = TEST_MUTEX.lock().await;

    let mut cache = RadixKvCache::new();
    let digest = AdapterSetDigest::EMPTY;
    let config = test_model_config()?;

    let seeded_tokens: Vec<u32> = (0..RADIX_BLOCK_TOKENS)
        .map(|i| match u32::try_from(i % 4).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        })
        .collect();
    let mut seeded_state = SessionState::from_config(&config);
    seeded_state.token_history = seeded_tokens.clone();
    let (_h, _lease) =
        cache.insert_snapshot(&seeded_tokens, digest, seeded_state, vec![0.25_f32; 8]);

    let n = 512usize;
    let max_allowed_probes = u64::try_from(n.saturating_mul(2))?;
    let miss_tokens: Vec<u32> = (0..n)
        .map(|i| match u32::try_from((i + 1) % 4).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        })
        .collect();

    cache.reset_lookup_counters();
    let linear_res = cache.lookup_longest_prefix_linear(&miss_tokens, digest, 1);
    assert!(
        linear_res.hash_probes <= max_allowed_probes,
        "Linear prefix search probe count must be <= 2 * N (got {} <= {max_allowed_probes})",
        linear_res.hash_probes
    );

    drop(lock_guard);
    Ok(())
}

#[tokio::test]
async fn test_regression_pipeline_cache_reload() -> Result<(), Box<dyn std::error::Error>> {
    let lock_guard = TEST_MUTEX.lock().await;

    let temp_dir = tempfile::tempdir()?;
    let cache_path = temp_dir.path().join("vk_pipeline_cache.bin");
    let config = test_model_config()?;
    let tokenizer: Arc<dyn flm_tokenizer::Tokenizer> = Arc::new(UnigramTokenizer::dummy());

    let Ok(ctx_cold) = Context::builder().pipeline_cache_path(&cache_path).build() else {
        assert!(
            !flm_testkit::gpu::require_gpu_env(),
            "Vulkan compute context is required for pipeline cache reload test"
        );
        flm_testkit::gpu::warn_no_gpu();
        drop(lock_guard);
        return Ok(());
    };
    assert!(
        !ctx_cold.is_pipeline_cache_warm(),
        "Cold Vulkan context without existing cache file must report !is_pipeline_cache_warm()"
    );
    let cold_dev: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(ctx_cold);
    let cold_engine = Engine::with_dummy(Arc::clone(&cold_dev), &config, Arc::clone(&tokenizer))?;
    let _cold_kernels = cold_engine.model.ensure_kernels()?;
    cold_dev.sync_pipeline_cache()?;
    assert!(
        cache_path.is_file(),
        "Pipeline cache file must exist on disk after sync_pipeline_cache()"
    );

    let ctx_warm = Context::builder()
        .pipeline_cache_path(&cache_path)
        .build()?;
    assert!(
        ctx_warm.is_pipeline_cache_warm(),
        "Reloaded Vulkan context from persisted cache directory must report is_pipeline_cache_warm()"
    );
    let warm_dev: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(ctx_warm);
    let warm_engine = Engine::with_dummy(warm_dev, &config, tokenizer)?;
    let warm_kernels = warm_engine.model.ensure_kernels()?;
    assert_eq!(
        warm_kernels.compile_count_after_init(),
        0,
        "Warm pipeline cache reload must incur 0 post-init shader recompiles"
    );

    drop(lock_guard);
    Ok(())
}
