// verification-level: V5
//! Integration tests for [`WebLocalBackend`] in flm-web.
#![cfg(test)]
#![cfg(not(target_arch = "wasm32"))]

use std::collections::VecDeque;

use flm_agent::{
    ContentPart, ExecutionPath, GenerateRequest, GenerationHandle, InferenceBackend, Message,
    MessageId, MessageMeta, Role, RunPriority, SessionExecutionMode, TokenCount, TokenEvent,
};
use flm_web::{EngineComponent, WebError, WebGenerationHandle, WebLocalBackend};

fn create_test_message(id: &str, text: &str) -> Message {
    Message {
        id: MessageId(id.to_owned()),
        role: Role::User,
        content: vec![ContentPart::Text(text.to_owned())],
        meta: MessageMeta::default(),
    }
}

#[tokio::test]
async fn test_web_local_backend_caps() {
    let backend = WebLocalBackend::new();
    let caps = backend.caps();

    assert_eq!(caps.execution_path, ExecutionPath::WebGpu);
    assert_eq!(caps.max_context_length, TokenCount::new(4096));
    assert!(caps.supports_reasoning);
    assert!(caps.supports_tools);
}

#[tokio::test]
async fn test_web_local_backend_generate_and_consume() {
    let backend = WebLocalBackend::new();
    assert!(!backend.is_loaded());
    let req = GenerateRequest {
        messages: vec![create_test_message("msg-1", "tell me about ssd experts")],
        temperature: 0.7,
        top_p: 0.9,
        top_k: None,
        min_p: None,
        repetition_penalty: None,
        enable_thinking: None,
        reasoning_budget: None,
        max_tokens: Some(TokenCount::new(100)),
        session_id: None,
        priority: RunPriority::Interactive,
        mode: SessionExecutionMode::Standard,
        partial_token_ids: None,
        seed: None,
        tools: Vec::new(),
        tool_choice: None,
        grammar_schema: None,
    };

    let pipeline_err = backend
        .execute_generation_pipeline(&req)
        .await
        .expect_err("uninitialised backend must refuse generation pipeline");
    assert!(
        matches!(
            pipeline_err,
            WebError::EngineNotInitialised {
                missing: EngineComponent::Engine,
            }
        ),
        "unexpected pipeline error: {pipeline_err}"
    );

    let Err(gen_err) = backend.generate(req).await else {
        panic!("uninitialised backend must refuse generate()");
    };
    assert!(
        gen_err.contains("Engine not initialised"),
        "unexpected generate() error: {gen_err}"
    );
}

#[tokio::test]
async fn test_web_local_backend_abort() {
    let backend = WebLocalBackend::new();
    let req = GenerateRequest {
        messages: vec![create_test_message("msg-2", "streaming test")],
        temperature: 0.0,
        top_p: 1.0,
        top_k: None,
        min_p: None,
        repetition_penalty: None,
        enable_thinking: None,
        reasoning_budget: None,
        max_tokens: None,
        session_id: None,
        priority: RunPriority::Interactive,
        mode: SessionExecutionMode::Standard,
        partial_token_ids: None,
        seed: None,
        tools: Vec::new(),
        tool_choice: None,
        grammar_schema: None,
    };

    let Err(err) = backend.generate(req).await else {
        panic!("uninitialised backend must refuse to generate");
    };
    assert!(
        err.contains("Engine not initialised"),
        "unexpected error: {err}"
    );

    let mut handle = WebGenerationHandle::new(VecDeque::from([
        TokenEvent::Content("hello".to_owned()),
        TokenEvent::Finish,
    ]));
    handle.abort();

    let event = handle.next_event().await;
    assert_eq!(event, Some(TokenEvent::Finish));
}

#[tokio::test]
async fn test_web_local_backend_multi_model_english_inference() {
    use std::{path::Path, sync::Arc};

    use flm_engine::Engine;
    use flm_ops::CpuDevice;
    use flm_tokenizer::load_tokenizer_from_json;
    use flm_web::{WorkerHost, WorkerRequest, WorkerResponse};
    use gpu_compute::ComputeDevice;

    let candidate_tiny = Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../models/flm-tiny"
    ));
    let fallback_qwen = Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../models/qwen3.5-0.8b"
    ));
    let fallback_qwen_mlx = Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../models/Qwen3.5-0.8B-MLX-4bit"
    ));
    let tiny_dir = if candidate_tiny.join("model.safetensors").is_file()
        && !candidate_tiny.join("fixture_manifest.json").is_file()
    {
        candidate_tiny
    } else if fallback_qwen.join("model.safetensors").is_file() {
        fallback_qwen
    } else if fallback_qwen_mlx.join("model.safetensors").is_file() {
        fallback_qwen_mlx
    } else {
        candidate_tiny
    };
    assert!(
        tiny_dir.join("model.safetensors").is_file(),
        "real English checkpoint model.safetensors must exist at {}",
        tiny_dir.display()
    );
    let tok_bytes = std::fs::read(tiny_dir.join("tokenizer.json")).expect("read tokenizer.json");
    let tok_val: serde_json::Value =
        serde_json::from_slice(&tok_bytes).expect("parse tokenizer.json");
    let tokenizer = load_tokenizer_from_json(&tok_val).expect("load_tokenizer_from_json");
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let engine = Arc::new(Engine::load(cpu_dev, tiny_dir).expect("Engine::load flm-tiny"));
    let backend = WebLocalBackend::from_engine(engine, tokenizer);
    let mut host = WorkerHost::with_backend(backend);

    let mut responses = Vec::new();
    host.handle_request(
        WorkerRequest::Generate {
            request_id: 77,
            messages: vec![create_test_message(
                "msg-france",
                "What is the capital of France? Answer in one short sentence.",
            )],
            temperature: 0.0,
            top_p: 1.0,
            top_k: None,
            max_tokens: Some(16),
            seed: None,
            session_id: None,
            enable_thinking: None,
            reasoning_budget: None,
            client_handles_tool_calls: false,
        },
        |resp| responses.push(resp),
    )
    .await
    .expect("WorkerHost::handle_request must succeed on flm-tiny");

    let streamed_text: String = responses
        .iter()
        .filter_map(|r| match r {
            WorkerResponse::TokenChunk {
                text,
                is_reasoning: false,
                ..
            } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert!(
        streamed_text.contains("Paris"),
        "WebLocalBackend + WorkerHost must stream coherent English containing 'Paris', got: {streamed_text:?}"
    );

    if std::env::var("FLM_TEST_REAL_WEIGHTS").is_ok_and(|v| v == "1") {
        for (model_subdir, prompt) in [
            (
                "minicpm5-2b",
                "What is the capital of France? Answer in one word.",
            ),
            (
                "gemma-4-e4b",
                "What is the capital of France? Answer in one word.",
            ),
            (
                "edge0-8b",
                "What is the capital of France? Answer in one word.",
            ),
            (
                "edge0-35b",
                "What is the capital of France? Answer in one word.",
            ),
        ] {
            let model_dir =
                Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../models/{model_subdir}"));
            if !model_dir.join("model.safetensors").is_file()
                && !model_dir.join("model.safetensors.index.json").is_file()
            {
                continue;
            }
            let model_tok = flm_tokenizer::load_tokenizer_from_dir(&model_dir)
                .expect("load model tokenizer from dir");
            let dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
            let model_engine = Arc::new(
                Engine::load(dev, &model_dir)
                    .expect("Engine::load real model")
                    .with_force_cpu(true),
            );
            let model_backend = WebLocalBackend::from_engine(model_engine, model_tok);
            let mut model_host = WorkerHost::with_backend(model_backend);
            let mut model_resps = Vec::new();
            model_host
                .handle_request(
                    WorkerRequest::Generate {
                        request_id: 88,
                        messages: vec![create_test_message("msg-real", prompt)],
                        temperature: 0.0,
                        top_p: 1.0,
                        top_k: None,
                        max_tokens: Some(8),
                        seed: None,
                        session_id: None,
                        enable_thinking: None,
                        reasoning_budget: None,
                        client_handles_tool_calls: false,
                    },
                    |resp| model_resps.push(resp),
                )
                .await
                .expect("WorkerHost::handle_request on real model");
            let model_text: String = model_resps
                .iter()
                .filter_map(|r| match r {
                    WorkerResponse::TokenChunk {
                        text,
                        is_reasoning: false,
                        ..
                    } => Some(text.as_str()),
                    _ => None,
                })
                .collect();
            assert!(
                model_text.contains("Paris"),
                "WebLocalBackend + WorkerHost on {model_subdir} must produce English containing 'Paris', got: {model_text:?}"
            );
        }
    }
}

#[tokio::test]
async fn test_web_local_backend_reuses_kv_session_prefix_and_recycles_gpu_buffers() {
    use std::{path::Path, sync::Arc};

    use flm_engine::Engine;
    use flm_ops::CpuDevice;
    use flm_tokenizer::load_tokenizer_from_json;
    use gpu_compute::ComputeDevice;

    let tiny_dir = Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../models/flm-tiny"
    ));
    let tok_bytes = std::fs::read(tiny_dir.join("tokenizer.json")).expect("read tokenizer.json");
    let tok_val: serde_json::Value =
        serde_json::from_slice(&tok_bytes).expect("parse tokenizer.json");
    let tokenizer = load_tokenizer_from_json(&tok_val).expect("load_tokenizer_from_json");
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let engine = Arc::new(Engine::load(cpu_dev, tiny_dir).expect("Engine::load flm-tiny"));
    let backend = WebLocalBackend::from_engine(engine, tokenizer);
    assert_eq!(backend.cached_sessions_count(), 0);

    let turn1_req = GenerateRequest {
        messages: vec![create_test_message(
            "m1",
            "What is the capital of France? Answer in one short sentence.",
        )],
        temperature: 0.0,
        top_p: 1.0,
        top_k: None,
        min_p: None,
        repetition_penalty: None,
        enable_thinking: None,
        reasoning_budget: None,
        max_tokens: Some(TokenCount::new(4)),
        session_id: Some(flm_agent::types::SessionId::new("conv-france")),
        priority: RunPriority::Interactive,
        mode: SessionExecutionMode::Standard,
        partial_token_ids: None,
        seed: None,
        tools: Vec::new(),
        tool_choice: None,
        grammar_schema: None,
    };
    let _h1 = backend
        .execute_generation_pipeline(&turn1_req)
        .await
        .expect("turn 1 generation");
    assert_eq!(backend.cached_sessions_count(), 1);

    let turn2_req = GenerateRequest {
        messages: vec![
            create_test_message(
                "m1",
                "What is the capital of France? Answer in one short sentence.",
            ),
            Message {
                id: MessageId("m2".to_owned()),
                role: Role::Assistant,
                content: vec![ContentPart::Text("Paris.".to_owned())],
                meta: MessageMeta::default(),
            },
            create_test_message("m3", "And Germany?"),
        ],
        ..turn1_req.clone()
    };
    let _h2 = backend
        .execute_generation_pipeline(&turn2_req)
        .await
        .expect("turn 2 generation reuses prefix session");
    assert_eq!(
        backend.cached_sessions_count(),
        1,
        "Turn 2 continuation must reuse the existing cached SessionState prefix"
    );

    for idx in 0..5 {
        let independent_req = GenerateRequest {
            messages: vec![create_test_message(
                &format!("ind-{idx}"),
                &format!("Independent prompt number {idx}"),
            )],
            session_id: None,
            ..turn1_req.clone()
        };
        let _h = backend
            .execute_generation_pipeline(&independent_req)
            .await
            .expect("independent generation");
    }
    assert_eq!(
        backend.cached_sessions_count(),
        4,
        "Session cache must remain bounded at MAX_CACHED_WEB_SESSIONS (4) while recycling evicted sessions"
    );
}

#[tokio::test]
async fn test_web_local_backend_wgpu_downlevel_and_single_token_prefill_english_inference() {
    use std::{path::Path, sync::Arc};

    use flm_tokenizer::load_tokenizer_from_json;
    use flm_web::{
        ModelArtefact, OpfsHandleMultiplexer, VerifiedManifest, VerifiedManifestExt,
        VerifiedOpfsModelDir, WorkerHost, WorkerRequest, WorkerResponse,
        opfs_handle::{clear_mock_files, lock_mock_test, register_mock_file},
    };
    use gpu_compute::wgpu::{WgpuDevice, WgpuDeviceOptions};
    use sha2::{Digest, Sha256};

    let qwen_dir = Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../models/Qwen3.5-0.8B-MLX-4bit"
    ));
    if !qwen_dir.join("model.safetensors").is_file() {
        return;
    }
    let _mock_guard = lock_mock_test();
    clear_mock_files();

    let repo_id = "test-org/flm-tiny-english";
    let mut verified = VerifiedManifest::default();
    for file_name in [
        "config.json",
        "tokenizer.json",
        "model.safetensors.index.json",
        "model.safetensors",
    ] {
        let raw = std::fs::read(qwen_dir.join(file_name)).expect("read qwen file");
        let size = raw.len() as u64;
        let sha_hex = hex::encode(Sha256::digest(&raw));
        let opfs_key = format!("test-org__flm-tiny-english__{file_name}");
        register_mock_file(&opfs_key, raw);
        verified.add_verified(ModelArtefact::new(opfs_key, size, sha_hex));
    }
    let manifest_bytes = serde_json::to_vec(&verified).expect("serialize verified manifest");
    register_mock_file(
        "test-org__flm-tiny-english__.flm_verified.json",
        manifest_bytes,
    );

    let verified_dir = VerifiedOpfsModelDir::verify_in_opfs(repo_id)
        .await
        .expect("verify_in_opfs on Qwen3.5");
    let wgpu_dev = Arc::new(
        WgpuDevice::new_with_options(WgpuDeviceOptions {
            force_downlevel_limits: false,
            force_disable_subgroups: true,
            ..WgpuDeviceOptions::default()
        })
        .expect("WgpuDevice::new_with_options"),
    );
    let mux = Arc::new(OpfsHandleMultiplexer::new());
    let (mut engine_arc, tokenizer) = flm_web::backend::load_engine_from_opfs_with_multiplexer(
        &verified_dir,
        Arc::clone(&wgpu_dev),
        &mux,
    )
    .await
    .expect("load_engine_from_opfs_with_multiplexer");
    Arc::get_mut(&mut engine_arc)
        .expect("unique engine Arc")
        .prefill_chunk_size = flm_engine::PrefillChunkSize::new(1).expect("chunk_size=1");
    let backend = WebLocalBackend::with_engine_and_tokenizer(wgpu_dev, engine_arc, tokenizer)
        .with_max_context_length(Some(1024));
    let tok_bytes = std::fs::read(qwen_dir.join("tokenizer.json")).expect("read tokenizer.json");
    let tok_val: serde_json::Value =
        serde_json::from_slice(&tok_bytes).expect("parse tokenizer.json");
    let parsed_tok = load_tokenizer_from_json(&tok_val).expect("load_tokenizer_from_json");
    assert!(parsed_tok.vocab_size() > 100_000);

    let mut host = WorkerHost::with_backend(backend).with_opfs_multiplexer(mux);
    let mut responses = Vec::new();
    host.handle_request(
        WorkerRequest::Generate {
            request_id: 99,
            messages: vec![create_test_message(
                "msg-france-opfs-wgpu",
                "What is the capital of France? Answer in one short sentence.",
            )],
            temperature: 0.0,
            top_p: 1.0,
            top_k: None,
            max_tokens: Some(16),
            seed: None,
            session_id: None,
            enable_thinking: None,
            reasoning_budget: None,
            client_handles_tool_calls: false,
        },
        |resp| responses.push(resp),
    )
    .await
    .expect("WorkerHost::handle_request on OPFS + WgpuDevice");

    clear_mock_files();

    let streamed_text: String = responses
        .iter()
        .filter_map(|r| match r {
            WorkerResponse::TokenChunk {
                text,
                is_reasoning: false,
                ..
            } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert!(
        streamed_text.contains("Paris"),
        "OPFS + WgpuDevice on Qwen3.5-0.8B must contain 'Paris', got: {streamed_text:?}"
    );
}
