// verification-level: V5
#![forbid(unsafe_code)]
//! Integration and numerical equivalence tests for `L145.A.1`:
//! Chunk-level cache reuse with RoPE context shifting (`[serve] cache_reuse_min_tokens`).
//!
//! Verifies:
//! 1. A moved 64-token chunk is reused from cache, the cached-token counter grows by 64,
//!    and output logits equal full prefill within the RoPE tolerance of `docs/design/numerics_and_quant.md`
//!    (`flm_testkit::tolerance::TOL_ROPE_CPU_GPU_F32`).
//! 2. Gate R: skipping K rotation causes logits to diverge from full prefill (`rel_l2 > TOL_ROPE_CPU_GPU_F32`).
//! 3. Server HTTP serving returns `x-flm-cached-tokens` reflecting chunk reuse and increments
//!    `total_prefix_reused_tokens_count`.
#![cfg(test)]

use std::sync::Arc;

use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use flm_engine::{
    AttentionModule, Model, ModelConfig, PrefillChunkSize, QuantLinear, SessionState, bf16,
    create_cpu_device, prefill::prefill,
};
use flm_runtime::RuntimeOptions;
use flm_serve::{
    AppState, InferenceBackend, RuntimeBackend, ServeConfig, build_router,
    inference::chunk_cache::ChunkCache,
    names::{
        HEADER_CONTENT_TYPE, HEADER_FLM_CACHED_TOKENS, HEADER_FLM_SESSION, MIME_APPLICATION_JSON,
    },
};
use flm_testkit::tolerance::{TOL_ROPE_CPU_GPU_F32, rel_l2};
use tower::ServiceExt;

const CHAT_COMPLETIONS_URI: &str = "/v1/chat/completions";
const TEST_MODEL: &str = "test-l145-model";
const PARITY_SEED: u64 = 0x51A7_CAFE_D00D_BEEF;

fn randomize_quant_linear(proj: &mut QuantLinear, mut state: u64) {
    let w_q: Vec<u32> = (0..proj.w_q.len())
        .map(|_idx| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 32) as u32
        })
        .collect();
    let scale_val = 0.02f32;
    let bias_val = -8.0f32 * scale_val;
    let scales = vec![bf16::from_f32(scale_val); proj.scales.len()];
    let biases = vec![bf16::from_f32(bias_val); proj.biases.len()];
    *proj = QuantLinear::new(
        proj.in_features,
        proj.out_features,
        proj.group_size,
        w_q,
        scales,
        biases,
    );
}

fn build_seeded_1layer_model() -> Model {
    let device = create_cpu_device();
    let spec = flm_testkit::tiny::llama::TinyLlamaSpec {
        variant: flm_testkit::tiny::llama::LlamaVariant::Llama,
        num_layers: 1,
        hidden_size: 64,
        intermediate_size: 128,
        vocab_size: 256,
        quant: flm_common::QuantScheme::Plain {
            dtype: flm_common::DType::BF16,
        },
    };
    let mut config = match ModelConfig::from_json_str(&spec.config_json_string()) {
        Ok(cfg) => cfg,
        Err(err) => panic!("TinyLlamaSpec config JSON must parse: {err}"),
    };
    config.max_position_embeddings = 512;
    let mut model = Model::zeros(device, &config);

    randomize_quant_linear(&mut model.word_embeddings, PARITY_SEED);
    randomize_quant_linear(&mut model.lm_head, PARITY_SEED ^ 0xDEAD_BEEF_CAFE);

    if let Some(layer) = model.layers.get_mut(0) {
        if let AttentionModule::Gqa(ref mut gqa) = layer.attention {
            randomize_quant_linear(&mut gqa.q_proj, PARITY_SEED ^ 0x1111);
            randomize_quant_linear(&mut gqa.k_proj, PARITY_SEED ^ 0x2222);
            randomize_quant_linear(&mut gqa.v_proj, PARITY_SEED ^ 0x3333);
            randomize_quant_linear(&mut gqa.o_proj, PARITY_SEED ^ 0x4444);
        } else {
            panic!("Layer 0 of Llama must have Gqa attention");
        }
        layer.input_layernorm.weight = vec![1.0f32; config.hidden_size];
        layer.post_attention_layernorm.weight = vec![1.0f32; config.hidden_size];
    }
    model.norm.weight = vec![1.0f32; config.hidden_size];
    model
}

#[test]
fn test_l145_cache_reuse_shifted_chunk_logits_equivalence_and_gate_r() {
    let model = build_seeded_1layer_model();

    // 64-token chunk to be moved and reused
    let chunk_64: Vec<u32> = (0..64).map(|i| 32 + (i * 7 + 3) % 200).collect();
    // 32-token prefix to displace the chunk in Prompt B
    let prefix_32: Vec<u32> = (0..32).map(|i| 32 + (i * 11 + 5) % 200).collect();
    let query_token = 101_u32;

    // Prompt A: chunk_64 at position 0..64 followed by query_token at 64
    let mut prompt_a = chunk_64.clone();
    prompt_a.push(query_token);

    // Prompt B: prefix_32 at 0..32, chunk_64 moved to 32..96, query_token at 96
    let mut prompt_b = prefix_32;
    prompt_b.extend_from_slice(&chunk_64);
    prompt_b.push(query_token);

    // Turn 1: Prefill Prompt A to populate chunk cache at source position 0
    let mut session_a = SessionState::for_model(&model);
    session_a.force_cpu = true;
    let mut logits_a = vec![0.0f32; model.config.vocab_size];
    match prefill(
        &model,
        &prompt_a,
        &mut session_a,
        Some(PrefillChunkSize::DEFAULT),
        &mut logits_a,
    ) {
        Ok(()) => {}
        Err(err) => panic!("Turn 1 prefill of Prompt A failed: {err}"),
    }

    let mut chunk_cache = ChunkCache::new(64);
    assert_eq!(chunk_cache.min_tokens(), 64);
    assert_eq!(chunk_cache.total_reused_tokens(), 0);
    chunk_cache.record_session_chunk(&session_a, &model, &chunk_64, 0);
    assert_eq!(chunk_cache.len(), 1);

    // 1. Full prefill of Prompt B from scratch (reference logits)
    let mut session_full = SessionState::for_model(&model);
    session_full.force_cpu = true;
    let mut full_logits = vec![0.0f32; model.config.vocab_size];
    match prefill(
        &model,
        &prompt_b,
        &mut session_full,
        Some(PrefillChunkSize::DEFAULT),
        &mut full_logits,
    ) {
        Ok(()) => {}
        Err(err) => panic!("Full prefill of Prompt B failed: {err}"),
    }

    // 2. Prefill of Prompt B using chunk cache reuse (with K rotation)
    let mut session_reused = SessionState::for_model(&model);
    session_reused.force_cpu = true;
    let mut reused_logits = vec![0.0f32; model.config.vocab_size];
    let reused_count = match chunk_cache.prefill_with_chunk_cache(
        &model,
        &prompt_b,
        &mut session_reused,
        Some(PrefillChunkSize::DEFAULT),
        &mut reused_logits,
        false,
    ) {
        Ok(count) => count,
        Err(err) => panic!("Chunk cache prefill failed: {err}"),
    };

    assert_eq!(
        reused_count, 64,
        "Exactly 64 moved tokens must be reused from chunk cache"
    );
    assert_eq!(
        chunk_cache.total_reused_tokens(),
        64,
        "Cumulative cached-token counter must grow by 64"
    );

    let l2 = rel_l2(&reused_logits, &full_logits);
    tracing::info!("Chunk reuse rel_l2 vs full prefill: {l2:.6e}");
    assert!(
        l2 <= TOL_ROPE_CPU_GPU_F32,
        "Logits with rotated K must match full prefill within RoPE tolerance ({TOL_ROPE_CPU_GPU_F32}), got {l2:.6e}"
    );

    // 3. Gate R: Skip K rotation -> logits diverge and test fails
    let mut chunk_cache_gate_r = ChunkCache::new(64);
    chunk_cache_gate_r.record_session_chunk(&session_a, &model, &chunk_64, 0);
    let mut session_no_rot = SessionState::for_model(&model);
    session_no_rot.force_cpu = true;
    let mut no_rot_logits = vec![0.0f32; model.config.vocab_size];
    match chunk_cache_gate_r.prefill_with_chunk_cache(
        &model,
        &prompt_b,
        &mut session_no_rot,
        Some(PrefillChunkSize::DEFAULT),
        &mut no_rot_logits,
        true, // Gate R: skip K rotation!
    ) {
        Ok(_) => {}
        Err(err) => panic!("No-rot prefill failed: {err}"),
    }

    let no_rot_l2 = rel_l2(&no_rot_logits, &full_logits);
    tracing::info!(
        reused_l2 = l2,
        no_rot_l2 = no_rot_l2,
        "Gate R comparison: reused vs unrotated logits"
    );
    assert!(
        no_rot_l2 > TOL_ROPE_CPU_GPU_F32,
        "Gate R violated: unrotated keys unexpectedly matched full prefill logits: {no_rot_l2:.6e}"
    );
    assert!(
        no_rot_l2 > 1e-2,
        "Gate R: unrotated keys must diverge significantly from full prefill: got {no_rot_l2:.6e}"
    );
}

#[tokio::test]
async fn test_l145_server_chunk_cache_reuse_header_and_counter_grow()
-> Result<(), Box<dyn std::error::Error>> {
    let options = RuntimeOptions::default();
    let model_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .join("models")
        .join("flm-tiny");
    let device =
        flm_engine::device::select_compute_device(flm_engine::device::DevicePreference::Cpu)
            .expect("cpu device");
    let engine = Arc::new(flm_engine::Engine::load(device, &model_dir).expect("load flm-tiny"));
    let rt = Arc::new(flm_runtime::Runtime::new(engine, options).expect("start runtime"));
    let backend = Arc::new(
        RuntimeBackend::new_with_model(rt, TEST_MODEL)
            .with_chat_template_style(flm_serve::inference::template::ChatTemplateStyle::ChatMl)
            .with_cache_reuse_min_tokens(64),
    );
    assert_eq!(backend.cache_reuse_min_tokens(), 64);

    let serve_config = ServeConfig {
        cache_reuse_min_tokens: 64,
        ..ServeConfig::default()
    };
    let backend_dyn: Arc<dyn InferenceBackend> = backend.clone();
    let state = Arc::new(AppState::new(backend_dyn, serve_config));
    let router = build_router(state.clone());

    // Deterministic >=64-token chunk text within flm-tiny 512 max_position_embeddings
    let chunk_text = (0..32)
        .map(|i| format!("tok{}", i * 7 + 3))
        .collect::<Vec<_>>()
        .join(" ");

    // Turn 1: register prompt with chunk in session
    let turn1_payload = serde_json::json!({
        "model": TEST_MODEL,
        "messages": [
            {
                "role": "user",
                "content": format!("Here is context chunk: {chunk_text}")
            }
        ],
        "max_tokens": 2
    });
    let req1 = Request::builder()
        .method("POST")
        .uri(CHAT_COMPLETIONS_URI)
        .header(HEADER_CONTENT_TYPE, MIME_APPLICATION_JSON)
        .header(HEADER_FLM_SESSION, "session-l145-turn-1")
        .body(Body::from(turn1_payload.to_string()))?;
    let resp1 = router.clone().oneshot(req1).await?;
    let status = resp1.status();
    let body_bytes = axum::body::to_bytes(resp1.into_body(), 10000).await?;
    let body_str = String::from_utf8_lossy(&body_bytes);
    assert_eq!(status, StatusCode::OK, "Turn 1 request failed: {body_str}");

    // Turn 2: send prompt where the 64-token chunk reappears shifted later
    let turn2_payload = serde_json::json!({
        "model": TEST_MODEL,
        "messages": [
            {
                "role": "user",
                "content": format!("Displaced filler prefix words before chunk: {chunk_text} final query")
            }
        ],
        "max_tokens": 2
    });
    let req2 = Request::builder()
        .method("POST")
        .uri(CHAT_COMPLETIONS_URI)
        .header(HEADER_CONTENT_TYPE, MIME_APPLICATION_JSON)
        .header(HEADER_FLM_SESSION, "session-l145-turn-1")
        .body(Body::from(turn2_payload.to_string()))?;
    let resp2 = router.oneshot(req2).await?;
    assert_eq!(resp2.status(), StatusCode::OK);

    // Verify cached tokens header reflects reuse
    let cached_hdr = resp2
        .headers()
        .get(HEADER_FLM_CACHED_TOKENS)
        .and_then(|h| match h.to_str() {
            Ok(s) => match s.parse::<usize>() {
                Ok(v) => Some(v),
                Err(err) => {
                    tracing::warn!(error = %err, "Failed to parse cached tokens header");
                    None
                }
            },
            Err(err) => {
                tracing::warn!(error = %err, "Failed to convert cached tokens header to string");
                None
            }
        });

    tracing::info!(cached_tokens_header = ?cached_hdr, "Turn 2 cached tokens response");
    let Some(cached_count) = cached_hdr else {
        panic!("Turn 2 response must include {HEADER_FLM_CACHED_TOKENS} header");
    };
    assert!(
        cached_count >= 64,
        "x-flm-cached-tokens header must report >= 64 reused chunk tokens, got {cached_count}"
    );
    assert!(
        state.total_prefix_reused_tokens_count() >= 64,
        "Reused chunk tokens must grow AppState total_prefix_reused_tokens_count by >= 64, got {}",
        state.total_prefix_reused_tokens_count()
    );

    Ok(())
}
