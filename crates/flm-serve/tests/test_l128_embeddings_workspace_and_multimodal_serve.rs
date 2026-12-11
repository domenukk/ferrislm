// verification-level: V5
//! Integration tests for `L128.A.1`:
//! 1. Real model hidden-state embeddings (`Backend::embed`, `/v1/embeddings`, `/api/embed`).
//! 2. Strict workspace path containment (`resolve_contained_workspace_path`) & non-truncating writes (`content: None` -> 400).
//! 3. Multimodal `PromptPlan` `MediaSlot` preservation (`generate_stream_with_plan`) & Anthropic base64 image decoding + incremental SSE streaming.
#![cfg(test)]

use std::{
    path::PathBuf,
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use base64::Engine as _;
use flm_runtime::RuntimeOptions;
use flm_serve::{
    api::flm::resolve_contained_workspace_path,
    backend::{EmbeddingEngine, InferenceBackend, embed_model_tokens},
    config::ServeConfig,
    inference::RuntimeBackend,
    router::build_router,
    state::AppState,
};
use serde_json::{Value, json};
use tower::ServiceExt;

fn create_unique_temp_dir(label: &str) -> Result<PathBuf, String> {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| format!("system time error: {e}"))?
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("flm_l128_{label}_{}_{nanos}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| format!("create_dir_all failed: {e}"))?;
    Ok(dir)
}

fn build_test_app() -> (axum::Router, Arc<RuntimeBackend>) {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .join("models")
        .join("flm-tiny");
    let device =
        flm_engine::device::select_compute_device(flm_engine::device::DevicePreference::Cpu)
            .expect("cpu device");
    let engine = Arc::new(flm_engine::Engine::load(device, &model_dir).expect("load flm-tiny"));
    let runtime = Arc::new(
        flm_runtime::Runtime::new(engine, RuntimeOptions::default()).expect("start runtime"),
    );
    let backend = Arc::new(RuntimeBackend::new_with_model(
        Arc::clone(&runtime),
        "qwen3-vl-test",
    ));
    let backend_dyn: Arc<dyn InferenceBackend> = backend.clone();
    let state = Arc::new(AppState::new(backend_dyn, ServeConfig::default()).with_runtime(runtime));
    (build_router(state), backend)
}

#[tokio::test]
async fn test_l128_workspace_containment_and_non_truncating_writes() -> Result<(), String> {
    let root = create_unique_temp_dir("workspace")?;
    let outside_file = root
        .parent()
        .ok_or_else(|| "missing parent dir".to_owned())?
        .join(format!("l128_outside_secret_{}.txt", std::process::id()));
    std::fs::write(&outside_file, "top-secret-outside")
        .map_err(|e| format!("write outside file failed: {e}"))?;

    let inside_file = root.join("important.txt");
    std::fs::write(&inside_file, "preserve-existing-bytes")
        .map_err(|e| format!("write inside file failed: {e}"))?;

    #[cfg(unix)]
    {
        let symlink_path = root.join("escape_link.txt");
        std::os::unix::fs::symlink(&outside_file, &symlink_path)
            .map_err(|e| format!("symlink failed: {e}"))?;
        let symlink_status = resolve_contained_workspace_path(&root, "escape_link.txt");
        assert_eq!(
            symlink_status,
            Err(StatusCode::FORBIDDEN),
            "symlink escaping workspace root must return 403 Forbidden"
        );
    }

    let outside_filename = outside_file
        .file_name()
        .ok_or_else(|| "missing outside file_name".to_owned())?
        .to_string_lossy()
        .to_string();
    let rel_escape = format!("../{outside_filename}");
    assert_eq!(
        resolve_contained_workspace_path(&root, &rel_escape),
        Err(StatusCode::FORBIDDEN)
    );
    assert_eq!(
        resolve_contained_workspace_path(&root, &format!("sub/../../{outside_filename}")),
        Err(StatusCode::FORBIDDEN)
    );
    let outside_str = outside_file.to_string_lossy().to_string();
    assert_eq!(
        resolve_contained_workspace_path(&root, &outside_str),
        Err(StatusCode::FORBIDDEN)
    );

    // Point active workspace root to our isolated `root` directory
    // SAFETY: tests run with `--test-threads=1`.
    unsafe {
        std::env::set_var("FLM_WORKSPACE_ROOT", &root);
    }

    let (app, _backend) = build_test_app();

    // 1. HTTP `read_file` with `../` traversal -> 403 Forbidden
    let req_traversal = Request::builder()
        .method("POST")
        .uri("/v1/flm/workspace/read_file")
        .header("content-type", "application/json")
        .body(Body::from(json!({ "path": rel_escape }).to_string()))
        .map_err(|e| format!("request build failed: {e}"))?;
    let resp_traversal = app
        .clone()
        .oneshot(req_traversal)
        .await
        .map_err(|e| format!("oneshot failed: {e}"))?;
    assert_eq!(resp_traversal.status(), StatusCode::FORBIDDEN);

    // 2. HTTP `write_file` with `content: None` -> 400 Bad Request, preserving existing file content!
    let req_missing_content = Request::builder()
        .method("POST")
        .uri("/v1/flm/workspace/write_file")
        .header("content-type", "application/json")
        .body(Body::from(json!({ "path": "important.txt" }).to_string()))
        .map_err(|e| format!("request build failed: {e}"))?;
    let resp_missing = app
        .clone()
        .oneshot(req_missing_content)
        .await
        .map_err(|e| format!("oneshot failed: {e}"))?;
    assert_eq!(resp_missing.status(), StatusCode::BAD_REQUEST);

    let disk_after = std::fs::read_to_string(&inside_file)
        .map_err(|e| format!("read inside_file failed: {e}"))?;
    assert_eq!(
        disk_after, "preserve-existing-bytes",
        "write_file with content: None must not truncate existing file"
    );

    // 3. HTTP `write_file` with valid path and content -> 200 OK
    let req_valid_write = Request::builder()
        .method("POST")
        .uri("/v1/flm/workspace/write_file")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({ "path": "nested/new_note.txt", "content": "hello workspace" }).to_string(),
        ))
        .map_err(|e| format!("request build failed: {e}"))?;
    let resp_valid_write = app
        .oneshot(req_valid_write)
        .await
        .map_err(|e| format!("oneshot failed: {e}"))?;
    assert_eq!(resp_valid_write.status(), StatusCode::OK);
    let nested_content = std::fs::read_to_string(root.join("nested/new_note.txt"))
        .map_err(|e| format!("read nested file failed: {e}"))?;
    assert_eq!(nested_content, "hello workspace");

    std::fs::remove_file(&outside_file).map_err(|e| format!("remove outside file failed: {e}"))?;
    std::fs::remove_dir_all(&root).map_err(|e| format!("remove root dir failed: {e}"))?;
    Ok(())
}

#[tokio::test]
async fn test_l128_embeddings_endpoints_use_backend_embed() -> Result<(), String> {
    let (app, backend) = build_test_app();

    // 1. Test `/v1/embeddings`
    let req_v1 = Request::builder()
        .method("POST")
        .uri("/v1/embeddings")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": "qwen3-vl-test",
                "input": ["alpha token sequence", "beta token sequence"],
                "dimensions": 32
            })
            .to_string(),
        ))
        .map_err(|e| format!("request build failed: {e}"))?;
    let resp_v1 = app
        .clone()
        .oneshot(req_v1)
        .await
        .map_err(|e| format!("oneshot failed: {e}"))?;
    assert_eq!(resp_v1.status(), StatusCode::OK);
    let bytes_v1 = to_bytes(resp_v1.into_body(), usize::MAX)
        .await
        .map_err(|e| format!("collect body failed: {e}"))?;
    let json_v1: Value =
        serde_json::from_slice(&bytes_v1).map_err(|e| format!("parse json failed: {e}"))?;
    let data = json_v1["data"]
        .as_array()
        .ok_or_else(|| "missing data array".to_owned())?;
    assert_eq!(data.len(), 2);

    let vec0: Vec<f32> = serde_json::from_value(data[0]["embedding"].clone())
        .map_err(|e| format!("decode embedding 0 failed: {e}"))?;
    let vec1: Vec<f32> = serde_json::from_value(data[1]["embedding"].clone())
        .map_err(|e| format!("decode embedding 1 failed: {e}"))?;
    assert_eq!(vec0.len(), 32);
    assert_eq!(vec1.len(), 32);

    // Verify L2 normalization (`||v||_2 == 1.0`)
    let norm0: f32 = vec0.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm1: f32 = vec1.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!(
        (norm0 - 1.0).abs() < 1e-4,
        "expected unit L2 norm for vec0, got {norm0}"
    );
    assert!(
        (norm1 - 1.0).abs() < 1e-4,
        "expected unit L2 norm for vec1, got {norm1}"
    );
    assert_ne!(
        vec0, vec1,
        "distinct token inputs must yield distinct hidden-state embeddings"
    );

    let rt = backend.runtime().expect("attached runtime");
    let toks0 = backend.encode("alpha token sequence", false)?;
    assert_eq!(
        vec0,
        embed_model_tokens(&rt.engine().model, &toks0, 32)?,
        "/v1/embeddings must return exact vector from backend.embed"
    );
    let emb_engine = EmbeddingEngine::new(Arc::clone(rt));
    let batch_vecs =
        emb_engine.embed_batch(&["alpha token sequence", "beta token sequence"], 32)?;
    assert_eq!(batch_vecs.len(), 2);
    assert_eq!(batch_vecs[0], vec0);
    assert_eq!(batch_vecs[1], vec1);

    // 2. Test Ollama `/api/embed`
    let req_ollama = Request::builder()
        .method("POST")
        .uri("/api/embed")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": "qwen3-vl-test",
                "input": "ollama embedding test",
                "dimensions": 24
            })
            .to_string(),
        ))
        .map_err(|e| format!("request build failed: {e}"))?;
    let resp_ollama = app
        .oneshot(req_ollama)
        .await
        .map_err(|e| format!("oneshot failed: {e}"))?;
    assert_eq!(resp_ollama.status(), StatusCode::OK);
    let bytes_ollama = to_bytes(resp_ollama.into_body(), usize::MAX)
        .await
        .map_err(|e| format!("collect body failed: {e}"))?;
    let json_ollama: Value =
        serde_json::from_slice(&bytes_ollama).map_err(|e| format!("parse json failed: {e}"))?;
    let emb_ollama: Vec<f32> = serde_json::from_value(json_ollama["embeddings"][0].clone())
        .map_err(|e| format!("decode embeddings[0] failed: {e}"))?;
    assert_eq!(emb_ollama.len(), 24);
    let norm_ollama: f32 = emb_ollama.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm_ollama - 1.0).abs() < 1e-4);

    let toks_ollama = backend.encode("ollama embedding test", false)?;
    assert_eq!(
        emb_ollama,
        embed_model_tokens(&rt.engine().model, &toks_ollama, 24)?,
        "/api/embed must return exact vector from backend.embed"
    );

    Ok(())
}

#[tokio::test]
async fn test_l128_anthropic_base64_image_decodes_media_slots_and_streams_sse() -> Result<(), String>
{
    let (app, backend) = build_test_app();

    // Minimal 1x1 PNG payload encoded as base64
    let raw_image_bytes: Vec<u8> = vec![
        0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, b'I', b'H', b'D',
        b'R',
    ];
    let b64_image = base64::engine::general_purpose::STANDARD.encode(&raw_image_bytes);

    let req_messages = Request::builder()
        .method("POST")
        .uri("/v1/messages")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": "qwen3-vl-test",
                "max_tokens": 8,
                "stream": true,
                "messages": [{
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": b64_image
                            }
                        },
                        {
                            "type": "text",
                            "text": "Describe this image."
                        }
                    ]
                }]
            })
            .to_string(),
        ))
        .map_err(|e| format!("request build failed: {e}"))?;

    let resp = app
        .oneshot(req_messages)
        .await
        .map_err(|e| format!("oneshot failed: {e}"))?;
    assert_eq!(resp.status(), StatusCode::OK);

    let body_bytes = to_bytes(resp.into_body(), usize::MAX)
        .await
        .map_err(|e| format!("collect body failed: {e}"))?;
    let sse_text =
        String::from_utf8(body_bytes.to_vec()).map_err(|e| format!("utf8 failed: {e}"))?;
    assert!(
        sse_text.contains("event: message_start"),
        "expected message_start SSE event in stream: {sse_text}"
    );
    assert!(
        sse_text.contains("event: content_block_delta"),
        "expected incremental content_block_delta SSE events in stream: {sse_text}"
    );
    assert!(
        sse_text.contains("event: message_stop"),
        "expected message_stop SSE event in stream: {sse_text}"
    );

    // Verify `generate_stream_with_plan` received a `PromptPlan` containing the decoded `MediaSlot` bytes
    let plan = backend.last_prompt_plan().ok_or_else(|| {
        "expected PromptPlan recorded by RuntimeBackend::generate_stream_with_plan".to_owned()
    })?;
    assert_eq!(
        plan.media().len(),
        1,
        "expected 1 decoded MediaSlot in PromptPlan"
    );
    assert_eq!(plan.media()[0].kind, flm_tokenizer::MediaKind::Image);
    assert!(
        matches!(
            &plan.media()[0].source,
            flm_tokenizer::MediaSource::Bytes(b) if b.as_slice() == raw_image_bytes.as_slice()
        ),
        "expected MediaSource::Bytes matching decoded base64 PNG bytes"
    );

    Ok(())
}
