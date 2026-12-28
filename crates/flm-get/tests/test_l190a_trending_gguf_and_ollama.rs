// verification-level: V5
//! Acceptance test suite for `L190.A`:
//! 1. Live trending search URL drops hardcoded `&filter=safetensors` while keeping explicit filters.
//! 2. Compatibility verdicts exclude PEFT/LoRA adapters (`adapter_config.json` without base weights)
//!    and non-generative video/image/audio diffusion pipelines BEFORE `detect_supported_arch`, while
//!    accepting GGUF-only repos (`unsloth/*-GGUF`, `google/*-gguf`, `prism-ml/*-GGUF`, `bailing`)
//!    with recommended quant tags and single-quant disk estimates.
//! 3. `SelectedGguf` download against a local mock HTTP server hosting 5 `.gguf` quants + 2
//!    `mmproj` files fetches ONLY the selected quant + paired `mmproj` + companion metadata
//!    (`0` HTTP requests for unselected quants!), for both explicit `:QUANT` and bare GGUF repos.
//! 4. `ollama://` pulls handle `application/vnd.ollama.image.draft`, materialize loadable
//!    `model.gguf` / `mmproj.gguf` / `draft.gguf`, persist `ollama_manifest.json` /
//!    `chat_template.tmpl.md` / `generation_config.json` / `system_prompt.txt`, and re-pull
//!    with `0` downloaded bytes.
#![forbid(unsafe_code)]
#![cfg(test)]

mod common;

use std::{
    collections::HashMap,
    net::SocketAddr,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use axum::{
    Router,
    body::Body,
    extract::{Path as AxumPath, State},
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
    routing::get,
};
use flm_get::{
    DownloadCancel, FlmCompatibilityVerdict, HubClient, HubDownloadProgress, HubProvider,
    HubSearchQuery, ModelSourceUri, OllamaLayerDescriptor, OllamaLayerKind, OllamaManifest,
    OllamaPullOptions, build_hub_search_url, compute_git_blob_sha1_hex, compute_sha256_hex,
    hub::{
        extract_quant_tag, is_mmproj_file, recommend_gguf_quant_from_paths,
        split_hf_source_and_quant,
    },
    ollama::{ollama_local_dir_name, pull_ollama_model_with_progress},
    parse_hub_models_search_json, parse_repo_tree_or_revision_json, pull_ollama_model,
};
use serde::Serialize;
use tempfile::TempDir;
use tokio::sync::RwLock;

#[test]
fn test_search_url_allows_gguf_by_default_and_preserves_explicit_safetensors_filter() {
    let default_query = HubSearchQuery::default();
    let default_url = build_hub_search_url(&HubProvider::HuggingFace, &default_query);
    assert!(
        !default_url.contains("filter=safetensors"),
        "default Hub search URL must not hardcode filter=safetensors: {default_url}"
    );
    assert!(default_url.contains("expand[]=siblings"));
    assert!(default_url.contains("expand[]=tags"));

    let explicit_st_query = HubSearchQuery {
        filter_tags: vec!["safetensors".to_owned(), "4-bit".to_owned()],
        ..HubSearchQuery::default()
    };
    let st_url = build_hub_search_url(&HubProvider::HuggingFace, &explicit_st_query);
    assert!(st_url.contains("&filter=safetensors"));
    assert!(st_url.contains("&filter=4-bit"));
}

const SAMPLE_TRENDING_LORA_DIFFUSION_GGUF_JSON: &[u8] = br#"[
    {
        "id": "harness-hub/Qwen3.8-27B-pi-adapted",
        "downloads": 95000,
        "likes": 880,
        "trendingScore": 999.0,
        "pipeline_tag": "image-text-to-text",
        "tags": ["peft", "safetensors", "lora", "base_model:Qwen/Qwen3.8-27B", "base_model:adapter:Qwen/Qwen3.8-27B"],
        "siblings": [
            {"rfilename": "README.md", "size": 2048},
            {"rfilename": "adapter_config.json", "size": 1024},
            {"rfilename": "adapter_model.safetensors", "size": 150000000}
        ]
    },
    {
        "id": "wan/Qwen-Image-To-Video-14B",
        "downloads": 80000,
        "likes": 710,
        "trendingScore": 950.0,
        "pipeline_tag": "image-to-video",
        "tags": ["safetensors", "diffusers", "qwen3"],
        "siblings": [
            {"rfilename": "model.safetensors", "size": 14000000000}
        ]
    },
    {
        "id": "inworld/voice-isolator",
        "downloads": 40000,
        "likes": 510,
        "trendingScore": 910.0,
        "pipeline_tag": "audio-to-audio",
        "tags": ["safetensors"],
        "siblings": [{"rfilename": "model.safetensors", "size": 500000000}]
    },
    {
        "id": "acme/Bark-TTS-4B",
        "downloads": 35000,
        "likes": 430,
        "trendingScore": 900.0,
        "pipeline_tag": "text-to-speech",
        "tags": ["safetensors", "bark"],
        "siblings": [{"rfilename": "model.safetensors", "size": 8000000000}]
    },
    {
        "id": "acme/Llama-Image-Text-To-Video-8B",
        "downloads": 25000,
        "likes": 320,
        "trendingScore": 890.0,
        "pipeline_tag": "image-text-to-video",
        "tags": ["safetensors", "llama"],
        "siblings": [{"rfilename": "model.safetensors", "size": 16000000000}]
    },
    {
        "id": "acme/Gemma-Text-To-Image-4B",
        "downloads": 20000,
        "likes": 250,
        "trendingScore": 880.0,
        "pipeline_tag": "text-to-image",
        "tags": ["safetensors", "gemma3"],
        "siblings": [{"rfilename": "model.safetensors", "size": 8000000000}]
    },
    {
        "id": "acme/Qwen-Image-To-Image-4B",
        "downloads": 18000,
        "likes": 210,
        "trendingScore": 870.0,
        "pipeline_tag": "image-to-image",
        "tags": ["safetensors", "qwen3"],
        "siblings": [{"rfilename": "model.safetensors", "size": 8000000000}]
    },
    {
        "id": "unsloth/Qwen3.8-27B-GGUF",
        "gguf": {"architecture": "qwen35"},
        "downloads": 120000,
        "likes": 620,
        "trendingScore": 650.0,
        "usedStorage": 380000000000,
        "pipeline_tag": "text-generation",
        "tags": ["gguf", "unsloth", "base_model:Qwen/Qwen3.8-27B"],
        "siblings": [
            {"rfilename": "Qwen3.8-27B-UD-Q4_K_XL.gguf", "size": 16500000000},
            {"rfilename": "Qwen3.8-27B-Q4_K_M.gguf", "size": 16200000000},
            {"rfilename": "Qwen3.8-27B-Q8_0.gguf", "size": 29000000000},
            {"rfilename": "mmproj-BF16.gguf", "size": 800000000}
        ]
    },
    {
        "id": "google/gemma-4-12B-it-qat-q4_0-gguf",
        "gguf": {"architecture": "gemma4"},
        "downloads": 95000,
        "likes": 540,
        "trendingScore": 520.0,
        "pipeline_tag": "image-text-to-text",
        "tags": ["gguf", "gemma4"],
        "siblings": [
            {"rfilename": "gemma-4-12b-it-qat-q4_0.gguf", "size": 7100000000}
        ]
    },
    {
        "id": "prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
        "gguf": {"architecture": "qwen35"},
        "downloads": 74000,
        "likes": 480,
        "trendingScore": 480.0,
        "pipeline_tag": "text-generation",
        "tags": ["llama.cpp", "llama-cpp", "gguf", "base_model:Qwen/Qwen3.8-27B"],
        "siblings": [
            {"rfilename": "Ternary-Bonsai-2.5-27B-Q2_0.gguf", "size": 9500000000},
            {"rfilename": "Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf", "size": 750000000}
        ]
    },
    {
        "id": "inclusionAI/Ling-Bailing-16B-GGUF",
        "gguf": {"architecture": "bailing"},
        "downloads": 42000,
        "likes": 310,
        "trendingScore": 390.0,
        "pipeline_tag": "text-generation",
        "tags": ["llama.cpp", "gguf"],
        "siblings": [
            {"rfilename": "Ling-Bailing-16B-UD-Q4_K_XL.gguf", "size": 9800000000}
        ]
    },
    {
        "id": "mystery/Unknown-Custom-GGUF",
        "downloads": 12000,
        "likes": 90,
        "trendingScore": 250.0,
        "pipeline_tag": "text-generation",
        "tags": ["llama.cpp", "gguf"],
        "siblings": [
            {"rfilename": "custom-IQ4_XS.gguf", "size": 2100000000}
        ]
    }
]"#;

#[test]
fn test_verdict_rejects_lora_adapters_and_diffusion_while_accepting_gguf_repos() {
    let payload = SAMPLE_TRENDING_LORA_DIFFUSION_GGUF_JSON;

    // 1. Inspect verdicts unfiltered first
    let all_query = HubSearchQuery {
        include_pinned: false,
        compatible_only: false,
        limit: 20,
        ..HubSearchQuery::default()
    };
    let all = parse_hub_models_search_json(payload, &all_query).expect("parse unfiltered");
    assert_eq!(all.len(), 12);

    // Top-ranked result MUST be a real runnable GGUF model, NEVER the 999-score LoRA adapter or
    // non-ArchRegistry TTS repo!
    assert_eq!(all[0].repo_id, "unsloth/Qwen3.8-27B-GGUF");

    for unsupported_id in [
        "harness-hub/Qwen3.8-27B-pi-adapted",
        "wan/Qwen-Image-To-Video-14B",
        "inworld/voice-isolator",
        "acme/Bark-TTS-4B",
        "acme/Llama-Image-Text-To-Video-8B",
        "acme/Gemma-Text-To-Image-4B",
        "acme/Qwen-Image-To-Image-4B",
    ] {
        let item = all
            .iter()
            .find(|m| m.repo_id == unsupported_id)
            .unwrap_or_else(|| panic!("missing {unsupported_id}"));
        assert!(
            matches!(
                item.compatibility,
                FlmCompatibilityVerdict::Unsupported { .. }
            ),
            "repo {unsupported_id} must be Unsupported, got {:?}",
            item.compatibility
        );
    }

    let qwen_gguf = all
        .iter()
        .find(|m| m.repo_id == "unsloth/Qwen3.8-27B-GGUF")
        .expect("unsloth qwen gguf");
    assert_eq!(
        qwen_gguf.compatibility,
        FlmCompatibilityVerdict::SupportedQuantized {
            arch: "qwen3".to_owned(),
            bits: 4,
        }
    );
    assert_eq!(qwen_gguf.quantization_hint.as_deref(), Some("Q4_K_M"));
    assert!(
        qwen_gguf.tags.iter().any(|t| t == "gguf_quant:Q4_K_M"),
        "recommended quant tag must be surfaced in tags: {:?}",
        qwen_gguf.tags
    );
    // Single-quant size (Q4_K_M + mmproj = 17.0 GB), NOT 380 GB usedStorage across all quants!
    assert_eq!(
        qwen_gguf.estimated_disk_bytes,
        Some(16_200_000_000 + 800_000_000)
    );

    let gemma_gguf = all
        .iter()
        .find(|m| m.repo_id == "google/gemma-4-12B-it-qat-q4_0-gguf")
        .expect("google gemma4 gguf");
    assert_eq!(
        gemma_gguf.compatibility,
        FlmCompatibilityVerdict::SupportedQuantized {
            arch: "gemma4".to_owned(),
            bits: 4,
        }
    );

    let bonsai_gguf = all
        .iter()
        .find(|m| m.repo_id == "prism-ml/Ternary-Bonsai-2.5-27B-GGUF")
        .expect("prism bonsai gguf");
    assert_eq!(
        bonsai_gguf.compatibility,
        FlmCompatibilityVerdict::SupportedQuantized {
            arch: "qwen3".to_owned(),
            bits: 2,
        },
        "Ternary-Bonsai Hadamard Q2_0 is supported in L207, got {:?}",
        bonsai_gguf.compatibility
    );

    let bailing_gguf = all
        .iter()
        .find(|m| m.repo_id == "inclusionAI/Ling-Bailing-16B-GGUF")
        .expect("bailing gguf");
    assert_eq!(
        bailing_gguf.compatibility,
        FlmCompatibilityVerdict::SupportedQuantized {
            arch: "bailing".to_owned(),
            bits: 4,
        }
    );
    assert_eq!(
        bailing_gguf.quantization_hint.as_deref(),
        Some("UD-Q4_K_XL")
    );

    let unknown_gguf = all
        .iter()
        .find(|m| m.repo_id == "mystery/Unknown-Custom-GGUF")
        .expect("unknown gguf");
    assert_eq!(
        unknown_gguf.compatibility,
        FlmCompatibilityVerdict::InspectRequired
    );

    // 2. compatible_only: true (flm search default) filters out all LoRA and diffusion noise
    let compat_query = HubSearchQuery {
        include_pinned: false,
        compatible_only: true,
        limit: 20,
        ..HubSearchQuery::default()
    };
    let compat = parse_hub_models_search_json(payload, &compat_query).expect("parse compatible");
    assert_eq!(compat.len(), 5);
    assert_eq!(compat[0].repo_id, "unsloth/Qwen3.8-27B-GGUF");
    assert!(
        compat
            .iter()
            .all(|m| !matches!(m.compatibility, FlmCompatibilityVerdict::Unsupported { .. }))
    );
}

#[test]
fn test_unsloth_quant_tags_mmproj_variants_and_gguf_subdir_tree_visibility() {
    assert_eq!(
        extract_quant_tag("Qwen3.5-4B-UD-Q4_K_XL.gguf").as_deref(),
        Some("UD-Q4_K_XL")
    );
    assert_eq!(
        extract_quant_tag("Qwen3.5-4B-UD-IQ4_XS.gguf").as_deref(),
        Some("UD-IQ4_XS")
    );
    assert_eq!(
        extract_quant_tag("Qwen3.5-4B-Q2_K_XL.gguf").as_deref(),
        Some("Q2_K_XL")
    );
    assert_eq!(
        extract_quant_tag("Qwen3.5-4B-Q3_K_XL.gguf").as_deref(),
        Some("Q3_K_XL")
    );
    assert_eq!(
        extract_quant_tag("Qwen3.5-4B-Q4_K_XL.gguf").as_deref(),
        Some("Q4_K_XL")
    );
    assert_eq!(
        extract_quant_tag("Qwen3.5-4B-IQ4_XS.gguf").as_deref(),
        Some("IQ4_XS")
    );
    assert!(is_mmproj_file("mmproj-BF16.gguf"));
    assert!(is_mmproj_file("Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf"));
    assert!(!is_mmproj_file("Qwen3.5-4B-UD-Q4_K_XL.gguf"));
    assert_eq!(
        recommend_gguf_quant_from_paths([
            "Model-Q8_0.gguf",
            "Model-UD-Q4_K_XL.gguf",
            "Model-IQ4_XS.gguf",
            "mmproj-BF16.gguf",
        ])
        .as_deref(),
        Some("UD-Q4_K_XL")
    );

    // GGUF-only repo with gguf/ subdirectory must NOT be dropped by tree parser
    let gguf_subdir_tree = br#"[
        {"type":"file","oid":"a94a8fe5ccb19ba61c4c0873d391e987982fbbd3","size":64,"path":"README.md"},
        {"type":"file","oid":"0beec7b5ea3f0fdbc95d0dd47f3c5bc275da8a33","size":4096,"path":"gguf/model-Q4_K_M.gguf"}
    ]"#;
    let parsed_gguf_only =
        parse_repo_tree_or_revision_json(gguf_subdir_tree, "gguf_subdir").expect("parse tree");
    let gguf_paths: Vec<&str> = parsed_gguf_only.iter().map(|e| e.path.as_str()).collect();
    assert_eq!(gguf_paths, vec!["README.md", "gguf/model-Q4_K_M.gguf"]);

    // SafeTensors repo with redundant gguf/ export subdir still skips gguf/
    let st_with_gguf_tree = br#"[
        {"type":"file","oid":"a94a8fe5ccb19ba61c4c0873d391e987982fbbd3","size":128,"path":"config.json"},
        {"type":"file","oid":"1beec7b5ea3f0fdbc95d0dd47f3c5bc275da8a33","size":4096,"path":"model.safetensors"},
        {"type":"file","oid":"0beec7b5ea3f0fdbc95d0dd47f3c5bc275da8a33","size":4096,"path":"gguf/model-Q4_K_M.gguf"}
    ]"#;
    let parsed_st =
        parse_repo_tree_or_revision_json(st_with_gguf_tree, "st_subdir").expect("parse st tree");
    let st_paths: Vec<&str> = parsed_st.iter().map(|e| e.path.as_str()).collect();
    assert_eq!(st_paths, vec!["config.json", "model.safetensors"]);
}

type RecordedFileRequests = Arc<Mutex<Vec<(String, Option<String>)>>>;

#[derive(Clone)]
struct MockHfRepoState {
    tree_json: String,
    files: Arc<HashMap<String, Vec<u8>>>,
    tree_fetches: Arc<AtomicU64>,
    requested_files: RecordedFileRequests,
}

#[derive(Serialize)]
struct MockTreeEntryWire {
    #[serde(rename = "type")]
    entry_type: &'static str,
    oid: String,
    size: u64,
    path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    lfs: Option<MockLfsWire>,
}

#[derive(Serialize)]
struct MockLfsWire {
    oid: String,
    size: u64,
}

async fn handle_hf_tree(
    AxumPath((_owner, _repo, _rev)): AxumPath<(String, String, String)>,
    State(state): State<Arc<MockHfRepoState>>,
) -> Response {
    state.tree_fetches.fetch_add(1, Ordering::SeqCst);
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "application/json")],
        Body::from(state.tree_json.clone()),
    )
        .into_response()
}

async fn handle_hf_resolve(
    AxumPath((_owner, _repo, _rev, file_path)): AxumPath<(String, String, String, String)>,
    headers: HeaderMap,
    State(state): State<Arc<MockHfRepoState>>,
) -> Response {
    let range_hdr = headers
        .get(header::RANGE)
        .map(|v| v.to_str().expect("valid UTF-8 Range header").to_owned());
    state
        .requested_files
        .lock()
        .expect("lock requested_files")
        .push((file_path.clone(), range_hdr.clone()));
    let Some(bytes) = state.files.get(&file_path) else {
        return (
            StatusCode::NOT_FOUND,
            [(header::CONTENT_TYPE, "text/plain")],
            Body::from(format!("missing: {file_path}")),
        )
            .into_response();
    };
    let total = bytes.len();
    let (status, slice_start) = if let Some(ref raw_range) = range_hdr
        && let Some(start_str) = raw_range
            .strip_prefix("bytes=")
            .and_then(|rest| rest.strip_suffix('-'))
        && let Ok(start) = start_str.parse::<usize>()
        && start < total
    {
        (StatusCode::PARTIAL_CONTENT, start)
    } else {
        (StatusCode::OK, 0)
    };
    let body_slice = bytes[slice_start..].to_vec();
    let chunked: Vec<Result<Vec<u8>, std::io::Error>> = body_slice
        .chunks(8 * 1024)
        .map(|chunk| Ok(chunk.to_vec()))
        .collect();
    let mut builder = Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, "application/octet-stream")
        .header(header::ACCEPT_RANGES, "bytes")
        .header(header::CONTENT_LENGTH, body_slice.len().to_string());
    if status == StatusCode::PARTIAL_CONTENT {
        let end = total.saturating_sub(1);
        builder = builder.header(
            header::CONTENT_RANGE,
            format!("bytes {slice_start}-{end}/{total}"),
        );
    }
    builder
        .body(Body::from_stream(futures::stream::iter(chunked)))
        .expect("build mock hf response")
}

async fn spawn_mock_hf_server(
    files_map: HashMap<String, Vec<u8>>,
) -> (SocketAddr, Arc<AtomicU64>, RecordedFileRequests) {
    let mut tree_entries = Vec::new();
    for (path, bytes) in &files_map {
        let is_lfs = flm_get::is_gguf_file(path)
            || std::path::Path::new(path).extension().is_some_and(|ext| {
                ext.eq_ignore_ascii_case("gguf_file") || ext.eq_ignore_ascii_case("safetensors")
            });
        let (oid, lfs) = if is_lfs {
            let sha256 = compute_sha256_hex(bytes);
            (
                "0000000000000000000000000000000000000000".to_owned(),
                Some(MockLfsWire {
                    oid: sha256,
                    size: bytes.len() as u64,
                }),
            )
        } else {
            (compute_git_blob_sha1_hex(bytes), None)
        };
        tree_entries.push(MockTreeEntryWire {
            entry_type: "file",
            oid,
            size: bytes.len() as u64,
            path: path.clone(),
            lfs,
        });
    }
    let tree_json = serde_json::to_string(&tree_entries).expect("serialize tree");
    let tree_fetches = Arc::new(AtomicU64::new(0));
    let requested_files = Arc::new(Mutex::new(Vec::new()));
    let state = Arc::new(MockHfRepoState {
        tree_json,
        files: Arc::new(files_map),
        tree_fetches: Arc::clone(&tree_fetches),
        requested_files: Arc::clone(&requested_files),
    });
    let app = Router::new()
        .route("/api/models/{owner}/{repo}/tree/{rev}", get(handle_hf_tree))
        .route(
            "/{owner}/{repo}/resolve/{rev}/{*file_path}",
            get(handle_hf_resolve),
        )
        .with_state(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock HF server");
    let addr = listener.local_addr().expect("local addr");
    tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, app).await {
            tracing::error!("mock HF server failed: {err}");
        }
    });
    (addr, tree_fetches, requested_files)
}

#[tokio::test]
async fn test_selected_gguf_download_fetches_only_selected_quant_and_mmproj_zero_unselected() {
    let mut repo_files: HashMap<String, Vec<u8>> = HashMap::new();
    repo_files.insert(
        "Model-Q2_K_XL.gguf".to_owned(),
        b"GGUF_UNSELECTED_Q2_K_XL".to_vec(),
    );
    repo_files.insert(
        "Model-Q3_K_XL.gguf".to_owned(),
        b"GGUF_UNSELECTED_Q3_K_XL".to_vec(),
    );
    repo_files.insert(
        "Model-Q4_K_M.gguf".to_owned(),
        b"GGUF_DEFAULT_Q4_K_M_WEIGHTS".to_vec(),
    );
    repo_files.insert(
        "Model-UD-Q4_K_XL.gguf".to_owned(),
        b"GGUF_EXPLICIT_UD_Q4_K_XL_WEIGHTS".to_vec(),
    );
    repo_files.insert(
        "Model-Q8_0.gguf".to_owned(),
        b"GGUF_UNSELECTED_Q8_0".to_vec(),
    );
    repo_files.insert(
        "mmproj-BF16.gguf".to_owned(),
        b"GGUF_PAIRED_MMPROJ_BF16".to_vec(),
    );
    repo_files.insert(
        "mmproj-F32.gguf".to_owned(),
        b"GGUF_UNSELECTED_MMPROJ_F32".to_vec(),
    );
    repo_files.insert(
        "config.json".to_owned(),
        br#"{"model_type":"qwen3"}"#.to_vec(),
    );
    repo_files.insert(
        "tokenizer.json".to_owned(),
        br#"{"version":"1.0"}"#.to_vec(),
    );
    repo_files.insert(
        "chat_template.jinja".to_owned(),
        b"{{ messages[0].content }}".to_vec(),
    );
    repo_files.insert("README.md".to_owned(), b"# Mock GGUF Repo".to_vec());
    repo_files.insert(
        "imatrix_unsloth.gguf_file".to_owned(),
        b"UNNEEDED_IMATRIX_BLOB".to_vec(),
    );

    let (addr, _tree_fetches, requested_files) = spawn_mock_hf_server(repo_files).await;
    let mut cfg = common::hermetic_config();
    cfg.endpoint_override = Some(format!("http://{addr}"));
    let client = HubClient::with_config(cfg);

    // Case A: Explicit quant `hf://unsloth/Mock-Qwen-GGUF:UD-Q4_K_XL`
    let (source_a, quant_a) =
        split_hf_source_and_quant("hf://unsloth/Mock-Qwen-GGUF:UD-Q4_K_XL").expect("split quant");
    assert_eq!(quant_a.as_deref(), Some("UD-Q4_K_XL"));
    let tmp_a = TempDir::new().expect("tempdir A");
    let (dir_a, sel_a) = client
        .download_model_with_quant_cancel(
            &source_a,
            quant_a.as_deref(),
            tmp_a.path(),
            None,
            DownloadCancel::never(),
            |_p| {},
        )
        .await
        .expect("download explicit UD-Q4_K_XL");
    let sel_a = sel_a.expect("SelectedGguf must be returned");
    assert_eq!(sel_a.quant_tag, "UD-Q4_K_XL");
    assert!(dir_a.join("Model-UD-Q4_K_XL.gguf").is_file());
    assert!(dir_a.join("mmproj-BF16.gguf").is_file());
    assert!(dir_a.join("config.json").is_file());
    assert!(dir_a.join("tokenizer.json").is_file());
    assert!(dir_a.join("chat_template.jinja").is_file());

    let reqs_a = requested_files.lock().expect("lock reqs A").clone();
    for forbidden in [
        "Model-Q2_K_XL.gguf",
        "Model-Q3_K_XL.gguf",
        "Model-Q4_K_M.gguf",
        "Model-Q8_0.gguf",
        "mmproj-F32.gguf",
        "imatrix_unsloth.gguf_file",
    ] {
        assert!(
            !reqs_a.iter().any(|(r, _)| r == forbidden),
            "0 requests allowed for unselected file '{forbidden}', got: {reqs_a:?}"
        );
        assert!(
            !dir_a.join(forbidden).exists(),
            "unselected file '{forbidden}' must not exist on disk"
        );
    }

    // Case B: Bare GGUF repo `unsloth/Mock-Qwen-GGUF` (auto-selects Q4_K_M default quant!)
    requested_files.lock().expect("clear reqs").clear();
    let (source_b, quant_b) =
        split_hf_source_and_quant("unsloth/Mock-Qwen-GGUF").expect("split bare repo");
    assert!(quant_b.is_none());
    let tmp_b = TempDir::new().expect("tempdir B");
    let (dir_b, sel_b) = client
        .download_model_with_quant_cancel(
            &source_b,
            quant_b.as_deref(),
            tmp_b.path(),
            None,
            DownloadCancel::never(),
            |_p| {},
        )
        .await
        .expect("download bare GGUF repo");
    let sel_b = sel_b.expect("SelectedGguf must be returned for bare GGUF repo");
    assert_eq!(sel_b.quant_tag, "Q4_K_M");
    assert!(dir_b.join("Model-Q4_K_M.gguf").is_file());
    assert!(dir_b.join("mmproj-BF16.gguf").is_file());

    let reqs_b = requested_files.lock().expect("lock reqs B").clone();
    for forbidden in [
        "Model-Q2_K_XL.gguf",
        "Model-Q3_K_XL.gguf",
        "Model-UD-Q4_K_XL.gguf",
        "Model-Q8_0.gguf",
        "mmproj-F32.gguf",
    ] {
        assert!(
            !reqs_b.iter().any(|(r, _)| r == forbidden),
            "bare GGUF pull must make 0 requests for unselected quant '{forbidden}', got: {reqs_b:?}"
        );
    }
}

#[derive(Clone, Default)]
struct MockOllamaState {
    manifests: Arc<RwLock<HashMap<String, String>>>,
    blobs: Arc<RwLock<HashMap<String, Vec<u8>>>>,
    bytes_served: Arc<AtomicU64>,
}

async fn handle_ollama_manifest(
    AxumPath((namespace, model, tag)): AxumPath<(String, String, String)>,
    State(state): State<Arc<MockOllamaState>>,
) -> Response {
    let key = format!("{namespace}/{model}/{tag}");
    let found = state.manifests.read().await.get(&key).cloned();
    match found {
        Some(json) => (
            StatusCode::OK,
            [(
                "content-type",
                "application/vnd.docker.distribution.manifest.v2+json",
            )],
            Body::from(json),
        )
            .into_response(),
        None => (
            StatusCode::NOT_FOUND,
            [("content-type", "text/plain")],
            Body::from("not found"),
        )
            .into_response(),
    }
}

async fn handle_ollama_blob(
    AxumPath((_namespace, _model, digest)): AxumPath<(String, String, String)>,
    State(state): State<Arc<MockOllamaState>>,
) -> Response {
    let found = state.blobs.read().await.get(&digest).cloned();
    match found {
        Some(bytes) => {
            state
                .bytes_served
                .fetch_add(bytes.len() as u64, Ordering::SeqCst);
            (
                StatusCode::OK,
                [("content-type", "application/octet-stream")],
                Body::from(bytes),
            )
                .into_response()
        }
        None => (
            StatusCode::NOT_FOUND,
            [("content-type", "text/plain")],
            Body::from("not found"),
        )
            .into_response(),
    }
}

async fn spawn_mock_ollama_server(state: Arc<MockOllamaState>) -> SocketAddr {
    let manifest_route = "/v2/{namespace}/{model}/manifests/{tag}";
    let blob_route = "/v2/{namespace}/{model}/blobs/{blob_id}";
    let app = Router::new()
        .route(manifest_route, get(handle_ollama_manifest))
        .route(blob_route, get(handle_ollama_blob))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock ollama");
    let addr = listener.local_addr().expect("ollama local addr");
    tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, app).await {
            tracing::error!("mock ollama server failed: {err}");
        }
    });
    addr
}

#[tokio::test]
async fn test_ollama_pull_with_draft_layer_materializes_gguf_and_persists_metadata() {
    let state = Arc::new(MockOllamaState::default());

    let model_bytes = b"GGUF\x03\x00\x00\x00GEMMA4_MODEL_PAYLOAD".to_vec();
    let projector_bytes = b"GGUF\x03\x00\x00\x00GEMMA4_MMPROJ_PAYLOAD".to_vec();
    let draft_bytes = b"GGUF\x03\x00\x00\x00GEMMA4_DRAFT_PAYLOAD".to_vec();
    let template_bytes =
        b"{{ if .System }}{{ .System }}{{ end }}{{ range .Messages }}{{ .Role }}: {{ .Content }}{{ end }}"
            .to_vec();
    let params_bytes =
        br#"{"draft_num_predict":3,"temperature":1.0,"top_k":64,"top_p":0.95}"#.to_vec();
    let system_bytes = b"You are Gemma 4.".to_vec();
    let license_bytes = b"Gemma Terms of Use".to_vec();

    let layers_spec: Vec<(&str, Vec<u8>)> = vec![
        ("application/vnd.ollama.image.model", model_bytes.clone()),
        (
            "application/vnd.ollama.image.projector",
            projector_bytes.clone(),
        ),
        ("application/vnd.ollama.image.draft", draft_bytes.clone()),
        ("application/vnd.ollama.image.template", template_bytes),
        ("application/vnd.ollama.image.params", params_bytes),
        ("application/vnd.ollama.image.system", system_bytes),
        ("application/vnd.ollama.image.license", license_bytes),
    ];

    let mut descriptors = Vec::new();
    for (media_type, bytes) in layers_spec {
        let digest = format!("sha256:{}", compute_sha256_hex(&bytes));
        let size = bytes.len() as u64;
        state.blobs.write().await.insert(digest.clone(), bytes);
        descriptors.push(OllamaLayerDescriptor {
            media_type: media_type.to_owned(),
            digest,
            size,
            from: None,
        });
    }

    let manifest = OllamaManifest {
        schema_version: 2,
        media_type: Some("application/vnd.docker.distribution.manifest.v2+json".to_owned()),
        config: Some(OllamaLayerDescriptor {
            media_type: "application/vnd.docker.container.image.v1+json".to_owned(),
            digest: format!("sha256:{}", "a".repeat(64)),
            size: 241,
            from: None,
        }),
        layers: descriptors,
    };
    let manifest_json = serde_json::to_string(&manifest).expect("serialize manifest");
    // Direct manifest parse must accept `application/vnd.ollama.image.draft`
    let parsed_manifest = OllamaManifest::parse(manifest_json.as_bytes()).expect("parse draft");
    assert_eq!(
        parsed_manifest.layers[2].kind().expect("draft kind"),
        OllamaLayerKind::Draft
    );

    state
        .manifests
        .write()
        .await
        .insert("library/gemma4/latest".to_owned(), manifest_json);

    let addr = spawn_mock_ollama_server(Arc::clone(&state)).await;

    let mut cfg = common::hermetic_config();
    cfg.endpoint_override = Some(format!("http://{addr}"));
    let client = HubClient::with_config(cfg);
    let uri = ModelSourceUri::parse(&format!("ollama://{addr}/library/gemma4:latest"))
        .expect("parse ollama uri");
    let dest = TempDir::new().expect("tempdir ollama");

    let pulled = pull_ollama_model(&client, &uri, dest.path())
        .await
        .expect("pull ollama gemma4 with draft layer");

    assert_eq!(pulled.model_path, Some(dest.path().join("model.gguf")));
    assert_eq!(pulled.projector_path, Some(dest.path().join("mmproj.gguf")));
    assert_eq!(pulled.draft_path, Some(dest.path().join("draft.gguf")));
    assert_eq!(
        std::fs::read(dest.path().join("model.gguf")).expect("read model.gguf"),
        model_bytes
    );
    assert_eq!(
        std::fs::read(dest.path().join("mmproj.gguf")).expect("read mmproj.gguf"),
        projector_bytes
    );
    assert_eq!(
        std::fs::read(dest.path().join("draft.gguf")).expect("read draft.gguf"),
        draft_bytes
    );

    assert!(dest.path().join("ollama_manifest.json").is_file());
    assert!(dest.path().join("manifest.json").is_file());
    assert!(dest.path().join("chat_template.tmpl.md").is_file());
    assert!(dest.path().join("generation_config.json").is_file());
    assert_eq!(
        std::fs::read_to_string(dest.path().join("system_prompt.txt")).expect("read system prompt"),
        "You are Gemma 4."
    );

    let loaded_sampling = flm_common::sampling::ModelSamplingDefaults::from_model_dir(dest.path());
    assert_eq!(loaded_sampling.temperature, Some(1.0));
    assert_eq!(loaded_sampling.top_k, Some(64));
    assert_eq!(loaded_sampling.top_p, Some(0.95));

    // Re-pull into the same directory must download 0 bytes
    let repulled = pull_ollama_model(&client, &uri, dest.path())
        .await
        .expect("repull cached ollama gemma4");
    assert_eq!(repulled.bytes_downloaded, 0);

    // Pull with progress callback emits FetchingManifest, Downloading, and Ready
    let dest_prog = TempDir::new().expect("tempdir ollama progress");
    let mut progress_events = Vec::new();
    let _pulled_prog = pull_ollama_model_with_progress(
        &client,
        &uri,
        dest_prog.path(),
        &OllamaPullOptions::default(),
        |evt| progress_events.push(evt),
    )
    .await
    .expect("pull ollama with progress");
    assert!(
        progress_events
            .iter()
            .any(|e| matches!(e, HubDownloadProgress::FetchingManifest { .. })),
        "expected FetchingManifest event, got {progress_events:?}"
    );
    assert!(
        progress_events
            .iter()
            .any(|e| matches!(e, HubDownloadProgress::Downloading { .. })),
        "expected Downloading event, got {progress_events:?}"
    );
    assert!(
        progress_events
            .iter()
            .any(|e| matches!(e, HubDownloadProgress::Ready { .. })),
        "expected Ready event, got {progress_events:?}"
    );

    // Tag folder naming SSOT isolates :e4b vs :26b vs :latest
    assert_eq!(
        ollama_local_dir_name("gemma4", Some("e4b")),
        "ollama_gemma4_e4b"
    );
    assert_eq!(
        ollama_local_dir_name("gemma4", Some("26b")),
        "ollama_gemma4_26b"
    );
    assert_eq!(
        ollama_local_dir_name("gemma4", Some("latest")),
        "ollama_gemma4"
    );
}

#[tokio::test]
async fn test_selected_gguf_midfile_progress_range_resume_and_single_manifest_fetch() {
    // 1. GGUF repo: verify mid-file chunked progress AND HTTP 206 Range resume from pre-existing .part
    const GGUF_PAYLOAD_LEN: usize = 128 * 1024;
    const RESUME_PREFIX_LEN: usize = 48 * 1024;
    let q4_bytes: Vec<u8> = (0..GGUF_PAYLOAD_LEN)
        .map(|i| u8::try_from(i % 251).expect("byte"))
        .collect();
    let mut gguf_files = HashMap::new();
    gguf_files.insert("Model-Q4_K_M.gguf".to_owned(), q4_bytes.clone());
    gguf_files.insert("Model-Q8_0.gguf".to_owned(), vec![0xAA; 64 * 1024]);
    gguf_files.insert(
        "tokenizer.json".to_owned(),
        br#"{"version":"1.0"}"#.to_vec(),
    );

    let (gguf_addr, gguf_tree_fetches, gguf_reqs) = spawn_mock_hf_server(gguf_files).await;
    let mut cfg = common::hermetic_config();
    cfg.endpoint_override = Some(format!("http://{gguf_addr}"));
    cfg.chunk_size_bytes = 8 * 1024;
    cfg.max_parallel_files = 1;
    let client = HubClient::with_config(cfg);
    let (gguf_source, gguf_quant) =
        split_hf_source_and_quant("hf://unsloth/Mock-Range-GGUF:Q4_K_M").expect("split");

    // 1a. Fresh download emits intermediate mid-file progress events (0 < done < total)
    let tmp_fresh = TempDir::new().expect("tempdir fresh");
    let mut fresh_events = Vec::new();
    let (fresh_dir, fresh_sel) = client
        .download_model_with_quant_cancel(
            &gguf_source,
            gguf_quant.as_deref(),
            tmp_fresh.path(),
            None,
            DownloadCancel::never(),
            |evt| fresh_events.push(evt),
        )
        .await
        .expect("fresh GGUF download");
    assert_eq!(fresh_sel.expect("selected").quant_tag, "Q4_K_M");
    assert_eq!(gguf_tree_fetches.load(Ordering::SeqCst), 1);
    assert_eq!(
        fresh_events
            .iter()
            .filter(|e| matches!(e, HubDownloadProgress::FetchingManifest { .. }))
            .count(),
        1
    );
    let has_mid_file_event = fresh_events.iter().any(|e| {
        matches!(
            e,
            HubDownloadProgress::Downloading {
                current_file,
                done_bytes,
                total_bytes,
                ..
            } if current_file == "Model-Q4_K_M.gguf"
                && *done_bytes > 0
                && *done_bytes < *total_bytes
        )
    });
    assert!(
        has_mid_file_event,
        "GGUF download must emit mid-file Downloading progress events, got: {fresh_events:?}"
    );
    assert_eq!(
        std::fs::read(fresh_dir.join("Model-Q4_K_M.gguf")).expect("read fresh gguf"),
        q4_bytes
    );

    // 1b. Pre-existing .part file resumes via HTTP 206 Range without re-downloading byte 0
    gguf_reqs.lock().expect("clear reqs").clear();
    let tmp_resume = TempDir::new().expect("tempdir resume");
    let target_resume_dir = tmp_resume.path().join("Mock-Range-GGUF");
    std::fs::create_dir_all(&target_resume_dir).expect("create resume dir");
    std::fs::write(
        target_resume_dir.join("Model-Q4_K_M.gguf.part"),
        &q4_bytes[..RESUME_PREFIX_LEN],
    )
    .expect("seed .part file");

    let mut resume_events = Vec::new();
    let (resumed_dir, _) = client
        .download_model_with_quant_cancel(
            &gguf_source,
            gguf_quant.as_deref(),
            tmp_resume.path(),
            None,
            DownloadCancel::never(),
            |evt| resume_events.push(evt),
        )
        .await
        .expect("resumed GGUF download");

    let recorded = gguf_reqs.lock().expect("lock recorded").clone();
    let expected_range = format!("bytes={RESUME_PREFIX_LEN}-");
    assert!(
        recorded
            .iter()
            .any(|(path, rng)| path == "Model-Q4_K_M.gguf"
                && rng.as_deref() == Some(expected_range.as_str())),
        "GGUF resume must issue Range: {expected_range}, got: {recorded:?}"
    );
    assert!(
        !recorded.iter().any(|(path, _)| path == "Model-Q8_0.gguf"),
        "unselected Q8_0 quant must never be requested during resume: {recorded:?}"
    );
    assert!(
        resume_events.iter().any(|e| matches!(
            e,
            HubDownloadProgress::Resuming {
                current_file,
                resumed_file_bytes,
                ..
            } if current_file == "Model-Q4_K_M.gguf"
                && *resumed_file_bytes == RESUME_PREFIX_LEN as u64
        )),
        "expected Resuming progress event at offset {RESUME_PREFIX_LEN}, got: {resume_events:?}"
    );
    assert_eq!(
        std::fs::read(resumed_dir.join("Model-Q4_K_M.gguf")).expect("read resumed gguf"),
        q4_bytes
    );

    // 2. SafeTensors repo via download_model_with_quant_cancel fetches tree manifest EXACTLY ONCE
    let st_header = b"{}";
    let mut st_payload = Vec::with_capacity(16 * 1024);
    st_payload.extend_from_slice(
        &u64::try_from(st_header.len())
            .expect("header len fits u64")
            .to_le_bytes(),
    );
    st_payload.extend_from_slice(st_header);
    st_payload.extend(std::iter::repeat_n(0x55u8, 16 * 1024));
    let mut st_files = HashMap::new();
    st_files.insert(
        "config.json".to_owned(),
        br#"{"model_type":"llama"}"#.to_vec(),
    );
    st_files.insert("model.safetensors".to_owned(), st_payload);
    let (st_addr, st_tree_fetches, _st_reqs) = spawn_mock_hf_server(st_files).await;
    let mut st_cfg = common::hermetic_config();
    st_cfg.endpoint_override = Some(format!("http://{st_addr}"));
    let st_client = HubClient::with_config(st_cfg);
    let (st_source, st_quant) =
        split_hf_source_and_quant("acme/Mock-SafeTensors").expect("split st");
    assert!(st_quant.is_none());

    let tmp_st = TempDir::new().expect("tempdir st");
    let mut st_events = Vec::new();
    let (st_dir, st_selected) = st_client
        .download_model_with_quant_cancel(
            &st_source,
            None,
            tmp_st.path(),
            None,
            DownloadCancel::never(),
            |evt| st_events.push(evt),
        )
        .await
        .expect("safetensors download");
    assert!(st_selected.is_none());
    assert!(st_dir.join("model.safetensors").is_file());
    assert_eq!(
        st_tree_fetches.load(Ordering::SeqCst),
        1,
        "SafeTensors repo must fetch /tree manifest exactly once"
    );
    assert_eq!(
        st_events
            .iter()
            .filter(|e| matches!(e, HubDownloadProgress::FetchingManifest { .. }))
            .count(),
        1,
        "SafeTensors repo must emit FetchingManifest exactly once, got: {st_events:?}"
    );
}
