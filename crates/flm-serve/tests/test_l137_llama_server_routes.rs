// verification-level: V5
//! Integration tests for `llama.cpp` `llama-server` parity endpoints (`L137.F.1`).
//!
//! Covers `docs/design/llama_cpp_parity.md` §4.5, §6.1–§6.2, and §8.5–§8.6:
//! 1. Cross-encoder and decoder `/v1/rerank`, `/v1/reranking`, `/rerank`, `/reranking`
//!    batched via `PackedPrefillSuperChunk`.
//! 2. Fill-in-the-Middle `/infill` and `/v1/infill` with `FimTokens { pre, suf, mid, pad, rep, sep }`
//!    and `input_extra: [{ filename, text }]` repository context chunk budgeting + IDE bridge wiring.
//! 3. `POST /apply-template` (rendering `messages` + `tools` without inference) and token counting
//!    routes `POST /v1/chat/completions/input_tokens`, `POST /v1/responses/input_tokens`, and
//!    `POST /v1/messages/count_tokens`.
//! 4. `POST /slots/{id}?action=save|restore|erase` backed by `ColdSpillStore::{spill, load, remove}`
//!    with strict `slot_save_dir` path traversal containment (`400 Bad Request` on `..`, `/`, `\`).
//! 5. `GET /lora-adapters` and `POST /lora-adapters` per-adapter runtime `scale: f32` control.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use flm_serve::{
    AnthropicCountTokensResponse, ApplyTemplateResponse, FimModelFamily, FimTokens,
    InfillExtraChunk, InfillRequest, InputTokensCountResponse, LlamaCppCompletionResponse,
    LoraAdapterScaleEntry, RerankResponse, RerankTemplateStyle, ServeConfig, SlotEraseResponse,
    SlotRestoreResponse, SlotSaveResponse,
    api::{
        ide_context::{
            IdeContextBridgeHub, IdeContextUpdateRequest, build_ide_fim_prompt,
            ide_context_to_infill_extra,
        },
        llamacpp::{
            build_infill_prompt, set_slot_save_dir_for_state, slot_save_dir_for_state,
            validate_slot_filename,
        },
        lora::{LoadLoraResponse, lora_adapter_scale},
        rerank::build_rerank_prefill_super_chunks,
    },
    router::build_router,
    state::AppState,
};
use flm_testkit::MockBackend;
use serde_json::json;
use tower::ServiceExt;

async fn send_json(
    app: &axum::Router,
    method: &str,
    uri: &str,
    payload: Option<serde_json::Value>,
) -> (StatusCode, Vec<u8>) {
    let body = match payload {
        Some(val) => Body::from(val.to_string()),
        None => Body::empty(),
    };
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json")
        .body(body)
        .expect("build request");
    let resp = app.clone().oneshot(req).await.expect("oneshot request");
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), 256 * 1024)
        .await
        .expect("read response body")
        .to_vec();
    (status, bytes)
}

#[tokio::test]
async fn test_rerank_cross_encoder_and_decoder_routes_and_super_chunk_batching() {
    let backend = Arc::new(MockBackend::new("bge-reranker-v2-m3"));
    let state = Arc::new(AppState::new(backend, ServeConfig::default()));
    let app = build_router(state);

    let docs = vec![
        "Cooking pasta with olive oil and garlic in a skillet.",
        "Paged KV cache block tables and continuous batching in Rust LLM serving.",
        "Gardening tips for growing tomatoes in spring.",
    ];

    for route in ["/v1/rerank", "/v1/reranking", "/rerank", "/reranking"] {
        let (status, bytes) = send_json(
            &app,
            "POST",
            route,
            Some(json!({
                "model": "bge-reranker-v2-m3",
                "query": "Rust LLM serving paged KV cache batching",
                "documents": docs,
                "top_n": 2,
                "return_documents": true
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "route {route} failed");
        let parsed: RerankResponse =
            serde_json::from_slice(&bytes).expect("parse RerankResponse JSON");
        assert_eq!(parsed.object, "list");
        assert_eq!(parsed.model, "bge-reranker-v2-m3");
        assert_eq!(parsed.results.len(), 2);
        // Document 1 has the highest lexical + embedding alignment with the query.
        assert_eq!(parsed.results[0].index, 1);
        assert!(
            parsed.results[0].relevance_score > parsed.results[1].relevance_score,
            "expected descending relevance scores: {:?}",
            parsed.results
        );
        assert_eq!(
            parsed.results[0].document.as_ref().map(|d| d.text.as_str()),
            Some(docs[1])
        );
        assert!(parsed.usage.prompt_tokens > 0);
        assert_eq!(parsed.usage.total_tokens, parsed.usage.prompt_tokens);
    }

    // Verify decoder-based rerank style (e.g. Qwen3-Reranker) and return_documents=false.
    let (status, bytes) = send_json(
        &app,
        "POST",
        "/v1/rerank",
        Some(json!({
            "model": "Qwen3-Reranker-4B",
            "query": "olive oil garlic pasta recipe",
            "documents": [
                {"text": "Kernel fusion in Vulkan compute shaders"},
                {"text": "Cooking pasta with olive oil and garlic"}
            ],
            "return_documents": false
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let parsed: RerankResponse =
        serde_json::from_slice(&bytes).expect("parse decoder RerankResponse");
    assert_eq!(
        RerankTemplateStyle::resolve_for_model("Qwen3-Reranker-4B"),
        RerankTemplateStyle::DecoderYesNo
    );
    assert_eq!(parsed.results[0].index, 1);
    assert!(parsed.results[0].document.is_none());

    // Verify PackedPrefillSuperChunk batching for multi-candidate rerank pairs.
    let pair_token_lists = vec![
        vec![1u32; 48],
        vec![2u32; 64],
        vec![3u32; 52],
        vec![4u32; 70],
    ];
    let super_chunks = build_rerank_prefill_super_chunks(&pair_token_lists);
    assert_ne!(super_chunks.len(), 0);
    let total_batched_tokens: usize = super_chunks.iter().map(|c| c.packed_tokens.len()).sum();
    assert_eq!(total_batched_tokens, 48 + 64 + 52 + 70);
}

#[tokio::test]
async fn test_infill_fim_tokens_input_extra_budgeting_and_ide_context_wiring() {
    let qwen_fim = FimTokens::resolve_for_model("Qwen2.5-Coder-7B");
    assert_eq!(qwen_fim.pre, "<|fim_prefix|>");
    assert_eq!(qwen_fim.suf, "<|fim_suffix|>");
    assert_eq!(qwen_fim.mid, "<|fim_middle|>");
    assert_eq!(qwen_fim.rep, "<|repo_name|>");
    assert_eq!(qwen_fim.sep, "<|file_sep|>");

    let starcoder_fim = FimTokens::for_family(FimModelFamily::StarCoder);
    assert_eq!(starcoder_fim.pre, "<fim_prefix>");
    assert_eq!(starcoder_fim.sep, "<filename>");

    let deepseek_fim = FimTokens::resolve_for_model("deepseek-coder-6.7b");
    assert_eq!(deepseek_fim.pre, "<｜fim▁begin｜>");
    assert_eq!(deepseek_fim.suf, "<｜fim▁hole｜>");
    assert_eq!(deepseek_fim.mid, "<｜fim▁end｜>");

    let codestral_fim = FimTokens::resolve_for_model("codestral-22b");
    assert_eq!(codestral_fim.pre, "[PREFIX]");
    assert_eq!(codestral_fim.suf, "[SUFFIX]");
    assert_eq!(codestral_fim.mid, "[MIDDLE]");

    // Verify input_extra budgeting drops chunks that exceed the remaining context budget.
    let req = InfillRequest {
        input_prefix: "fn add(a: i32, b: i32) -> i32 {\n    ".to_owned(),
        input_suffix: "\n}\n".to_owned(),
        input_extra: vec![
            InfillExtraChunk {
                filename: "src/math.rs".to_owned(),
                text: "pub const OFFSET: i32 = 1;\n".to_owned(),
            },
            InfillExtraChunk {
                filename: "src/huge.rs".to_owned(),
                text: "x".repeat(2048),
            },
        ],
        repo_name: Some("ferrislm".to_owned()),
        max_context_tokens: Some(140),
        ..InfillRequest::default()
    };
    let built = build_infill_prompt(&req, "Qwen2.5-Coder-7B", 140, |s| s.len().div_ceil(4));
    assert_eq!(built.included_extra_chunks, 1);
    assert_eq!(built.dropped_extra_chunks, 1);
    assert!(built.prompt.contains("<|repo_name|>ferrislm\n"));
    assert!(built.prompt.contains("<|file_sep|>src/math.rs\n"));
    assert!(!built.prompt.contains("src/huge.rs"));
    assert!(built.prompt.contains("<|fim_prefix|>fn add"));
    assert!(built.prompt.contains("<|fim_suffix|>\n}\n<|fim_middle|>"));

    // Verify IDE bridge consumer wiring into FIM prompt builder.
    let ide_hub = IdeContextBridgeHub::new();
    let ide_req = IdeContextUpdateRequest {
        ide_name: "zed".to_owned(),
        workspace_root: Some("ferrislm".to_owned()),
        active_file: "src/lib.rs".to_owned(),
        cursor_line: 10,
        cursor_column: Some(5),
        selection_range: None,
        selected_text: Some("pub struct Engine;".to_owned()),
        visible_diagnostics: Vec::new(),
    };
    let _snap = ide_hub.publish_context(ide_req.clone());
    let extra = ide_context_to_infill_extra(&ide_req);
    assert_eq!(extra.filename, "src/lib.rs");
    assert!(extra.text.contains("pub struct Engine;"));
    let ide_fim = build_ide_fim_prompt(&ide_req, "impl Engine {", "}", "Qwen2.5-Coder", 512);
    assert_eq!(ide_fim.included_extra_chunks, 1);
    assert!(ide_fim.prompt.contains("<|file_sep|>src/lib.rs"));

    // End-to-end HTTP POST /infill and POST /v1/infill
    let backend = Arc::new(MockBackend::new("Qwen2.5-Coder-7B"));
    let state = Arc::new(AppState::new(backend, ServeConfig::default()));
    let app = build_router(state);

    for route in ["/infill", "/v1/infill"] {
        let (status, bytes) = send_json(
            &app,
            "POST",
            route,
            Some(json!({
                "input_prefix": "fn greet() -> &'static str { ",
                "input_suffix": " }",
                "input_extra": [
                    {"filename": "src/constants.rs", "text": "pub const GREETING: &str = \"hello\";"}
                ],
                "n_predict": 8
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "route {route} failed");
        let resp: LlamaCppCompletionResponse =
            serde_json::from_slice(&bytes).expect("parse infill completion response");
        assert_ne!(resp.content, "");
        assert!(resp.prompt.contains("<|file_sep|>src/constants.rs"));
        assert!(resp.prompt.contains("<|fim_prefix|>fn greet()"));
        assert!(resp.prompt.contains("<|fim_suffix|> }<|fim_middle|>"));
    }
}

#[tokio::test]
async fn test_apply_template_and_input_token_count_endpoints_without_inference() {
    let backend = Arc::new(MockBackend::new("qwen3-coder"));
    let state = Arc::new(AppState::new(backend, ServeConfig::default()));
    let app = build_router(Arc::clone(&state));

    // 1. POST /apply-template renders messages + tools without invoking backend generation.
    let (status, bytes) = send_json(
        &app,
        "POST",
        "/apply-template",
        Some(json!({
            "messages": [
                {"role": "system", "content": "You are a helpful coding assistant."},
                {"role": "user", "content": "Read Cargo.toml"}
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "Read a file from disk",
                        "parameters": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                            "required": ["path"]
                        }
                    }
                }
            ]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let tpl_resp: ApplyTemplateResponse =
        serde_json::from_slice(&bytes).expect("parse ApplyTemplateResponse");
    assert!(
        tpl_resp
            .prompt
            .contains("You are a helpful coding assistant.")
    );
    assert!(tpl_resp.prompt.contains("Read Cargo.toml"));
    assert!(tpl_resp.prompt.contains("read_file"));
    assert_eq!(
        state
            .total_completion_tokens
            .load(std::sync::atomic::Ordering::Relaxed),
        0,
        "/apply-template must not execute model inference"
    );

    // 2. POST /v1/chat/completions/input_tokens
    let (status, bytes) = send_json(
        &app,
        "POST",
        "/v1/chat/completions/input_tokens",
        Some(json!({
            "messages": [
                {"role": "user", "content": "Count the tokens in this chat message."}
            ]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let chat_tokens: InputTokensCountResponse =
        serde_json::from_slice(&bytes).expect("parse chat InputTokensCountResponse");
    assert_eq!(chat_tokens.object, "input_tokens");
    assert!(chat_tokens.input_tokens > 0);
    assert_eq!(chat_tokens.input_tokens, chat_tokens.tokens.len());

    // 3. POST /v1/responses/input_tokens
    let (status, bytes) = send_json(
        &app,
        "POST",
        "/v1/responses/input_tokens",
        Some(json!({
            "instructions": "Be concise.",
            "input": "How many tokens are in this Responses API request?"
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let resp_tokens: InputTokensCountResponse =
        serde_json::from_slice(&bytes).expect("parse responses InputTokensCountResponse");
    assert_eq!(resp_tokens.object, "response.input_tokens");
    assert!(resp_tokens.input_tokens > 0);
    assert_eq!(resp_tokens.input_tokens, resp_tokens.tokens.len());

    // 4. POST /v1/messages/count_tokens
    let (status, bytes) = send_json(
        &app,
        "POST",
        "/v1/messages/count_tokens",
        Some(json!({
            "system": "System prompt for Anthropic token counting.",
            "messages": [
                {"role": "user", "content": "Hello Claude-compatible token counter!"}
            ]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let anthropic_tokens: AnthropicCountTokensResponse =
        serde_json::from_slice(&bytes).expect("parse AnthropicCountTokensResponse");
    assert!(anthropic_tokens.input_tokens > 0);
    assert_eq!(anthropic_tokens.input_tokens, anthropic_tokens.tokens.len());
    assert_eq!(
        state
            .total_completion_tokens
            .load(std::sync::atomic::Ordering::Relaxed),
        0,
        "token counting endpoints must not execute model inference"
    );
}

#[tokio::test]
async fn test_slots_save_restore_erase_cold_spill_and_path_traversal_containment() {
    let backend = Arc::new(MockBackend::new("slot-test-model"));
    let state = Arc::new(AppState::new(backend, ServeConfig::default()));
    let temp_slot_dir =
        std::env::temp_dir().join(format!("flm_test_l137_slots_{}", std::process::id()));
    if let Err(err) = std::fs::remove_dir_all(&temp_slot_dir) {
        tracing::debug!(error = %err, "pre-clean temp_slot_dir");
    }
    set_slot_save_dir_for_state(&state, temp_slot_dir.clone());
    assert_eq!(slot_save_dir_for_state(&state), temp_slot_dir);

    let app = build_router(Arc::clone(&state));

    // Path traversal and forbidden character validation must return 400 Bad Request.
    for malicious in [
        "../escape.bin",
        "../../etc/passwd",
        "nested/slot.bin",
        "nested\\slot.bin",
        "..",
        ".",
        "bad$name.bin",
    ] {
        assert!(
            validate_slot_filename(malicious).is_err(),
            "expected validate_slot_filename to reject {malicious}"
        );
        let (status, _) = send_json(
            &app,
            "POST",
            "/slots/0?action=save",
            Some(json!({ "filename": malicious })),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "expected 400 Bad Request for malicious slot filename {malicious}"
        );
    }

    // 1. Save slot 0 state via ColdSpillStore
    let (status, bytes) = send_json(
        &app,
        "POST",
        "/slots/0?action=save",
        Some(json!({
            "filename": "session_slot_0.bin",
            "n_tokens": 96
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let save_resp: SlotSaveResponse =
        serde_json::from_slice(&bytes).expect("parse SlotSaveResponse");
    assert_eq!(save_resp.id_slot, 0);
    assert_eq!(save_resp.filename, "session_slot_0.bin");
    assert_eq!(save_resp.n_saved, 96);
    assert!(save_resp.n_written > 0);
    let saved_file = temp_slot_dir.join("session_slot_0.bin");
    assert!(
        saved_file.exists(),
        "expected spilled slot file to exist on disk"
    );

    // 2. Restore slot 0 state via ColdSpillStore
    let (status, bytes) = send_json(
        &app,
        "POST",
        "/slots/0?action=restore",
        Some(json!({
            "filename": "session_slot_0.bin"
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let restore_resp: SlotRestoreResponse =
        serde_json::from_slice(&bytes).expect("parse SlotRestoreResponse");
    assert_eq!(restore_resp.id_slot, 0);
    assert_eq!(restore_resp.filename, "session_slot_0.bin");
    assert_eq!(restore_resp.n_restored, 96);
    assert!(restore_resp.n_read > 0);

    // 3. Erase slot 0 state via ColdSpillStore
    let (status, bytes) = send_json(
        &app,
        "POST",
        "/slots/0?action=erase",
        Some(json!({
            "filename": "session_slot_0.bin"
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let erase_resp: SlotEraseResponse =
        serde_json::from_slice(&bytes).expect("parse SlotEraseResponse");
    assert_eq!(erase_resp.id_slot, 0);
    assert_eq!(erase_resp.n_erased, 96);
    assert!(
        !saved_file.exists(),
        "expected ColdSpillStore::remove to delete slot snapshot file on erase"
    );

    if let Err(err) = std::fs::remove_dir_all(&temp_slot_dir) {
        tracing::debug!(error = %err, "post-clean temp_slot_dir");
    }
}

#[tokio::test]
async fn test_lora_adapters_get_and_post_runtime_scale_updates() {
    let lora_dir = tempfile::tempdir().expect("create lora tempdir");
    let backend = Arc::new(MockBackend::new("lora-test-model"));
    let state = Arc::new(
        AppState::new(backend, ServeConfig::default()).with_lora_dir(lora_dir.path().to_path_buf()),
    );
    let app = build_router(Arc::clone(&state));

    let adapter_path = lora_dir
        .path()
        .join(format!("test_l137_lora_{}.safetensors", std::process::id()));
    {
        let header_json = br#"{"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight":{"dtype":"F32","shape":[4,64],"data_offsets":[0,1024]},"base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight":{"dtype":"F32","shape":[64,4],"data_offsets":[1024,2048]}}"#;
        let header_len = (header_json.len() as u64).to_le_bytes();
        let mut bytes = Vec::with_capacity(8 + header_json.len() + 2048);
        bytes.extend_from_slice(&header_len);
        bytes.extend_from_slice(header_json);
        bytes.resize(bytes.len() + 2048, 0u8);
        std::fs::write(&adapter_path, bytes).expect("write test safetensors");
    }

    // Load an adapter via POST /v1/lora/load
    let (status, bytes) = send_json(
        &app,
        "POST",
        "/v1/lora/load",
        Some(json!({
            "name": "sql_expert",
            "path": adapter_path,
            "target_layers": [0, 1]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let load_res: LoadLoraResponse =
        serde_json::from_slice(&bytes).expect("parse LoadLoraResponse");
    assert!(load_res.success);

    // GET /lora-adapters returns id=0 with default scale=1.0
    let (status, bytes) = send_json(&app, "GET", "/lora-adapters", None).await;
    assert_eq!(status, StatusCode::OK);
    let entries: Vec<LoraAdapterScaleEntry> =
        serde_json::from_slice(&bytes).expect("parse GET /lora-adapters");
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].id, 0);
    assert_eq!(entries[0].name, "sql_expert");
    assert!((entries[0].scale - 1.0).abs() < f32::EPSILON);

    // POST /lora-adapters updates scale for id=0 to 0.75
    let (status, bytes) = send_json(
        &app,
        "POST",
        "/lora-adapters",
        Some(json!([
            {"id": 0, "scale": 0.75}
        ])),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let updated: Vec<LoraAdapterScaleEntry> =
        serde_json::from_slice(&bytes).expect("parse POST /lora-adapters");
    assert_eq!(updated.len(), 1);
    assert_eq!(updated[0].id, 0);
    assert!((updated[0].scale - 0.75).abs() < 1e-6);
    assert!((lora_adapter_scale(&state.lora_manager, "sql_expert") - 0.75).abs() < 1e-6);

    // Unknown adapter ID returns 404 Not Found
    let (status, _) = send_json(
        &app,
        "POST",
        "/lora-adapters",
        Some(json!([
            {"id": 99, "scale": 0.5}
        ])),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    if let Err(err) = std::fs::remove_file(&adapter_path) {
        tracing::debug!(error = %err, "post-clean adapter_path");
    }
}
