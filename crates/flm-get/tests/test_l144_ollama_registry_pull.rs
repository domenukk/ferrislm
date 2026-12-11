// verification-level: V5
#![forbid(unsafe_code)]
//! Integration and acceptance tests for `L144.B.2`:
//! Ollama registry pull `ollama://[<host>/][<namespace>/]<model>[:<tag>]`.
//!
//! Verifies:
//! 1. All 14 `application/vnd.ollama.image.*` media types map correctly to [`OllamaLayerKind`].
//! 2. SHA-256 digest mismatch deletes the blob and errors.
//! 3. Re-pulling an already-downloaded model downloads 0 bytes.
//! 4. Gate R: skipping digest verification allows corrupted blob to succeed and fails the test.
//! 5. Unknown media types are rejected with an error explicitly naming the type string.
//! 6. Universal model source resolution produces [`flm_get::SelectedGguf`].
#![cfg(test)]

mod common;

use std::{
    collections::{HashMap, HashSet},
    net::SocketAddr,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use axum::{
    Router,
    body::Body,
    extract::{Path as AxumPath, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::get,
};
use flm_get::{
    HubClient, ModelSourceUri, OllamaDownloadedLayer, OllamaLayerDescriptor, OllamaLayerKind,
    OllamaManifest, OllamaPullOptions, PulledOllamaModel, compute_sha256_hex, pull_ollama_model,
    pull_ollama_model_with_options, resolve_model_source_uri,
};
use tempfile::TempDir;
use tokio::sync::RwLock;

#[derive(Clone, Default)]
struct MockRegistryState {
    manifests: Arc<RwLock<HashMap<String, String>>>,
    blobs: Arc<RwLock<HashMap<String, Vec<u8>>>>,
    blob_bytes_served: Arc<AtomicU64>,
}

async fn handle_manifest(
    AxumPath((namespace, model, tag)): AxumPath<(String, String, String)>,
    State(state): State<Arc<MockRegistryState>>,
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
            Body::from(format!("manifest not found: {key}")),
        )
            .into_response(),
    }
}

async fn handle_blob(
    AxumPath((_namespace, _model, digest)): AxumPath<(String, String, String)>,
    State(state): State<Arc<MockRegistryState>>,
) -> Response {
    let found = state.blobs.read().await.get(&digest).cloned();
    match found {
        Some(bytes) => {
            state
                .blob_bytes_served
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
            Body::from(format!("blob not found: {digest}")),
        )
            .into_response(),
    }
}

async fn spawn_mock_ollama_registry(
    state: Arc<MockRegistryState>,
) -> Result<SocketAddr, std::io::Error> {
    let app = Router::new()
        .route(
            "/v2/{namespace}/{model}/manifests/{tag}",
            get(handle_manifest),
        )
        .route("/v2/{namespace}/{model}/blobs/{digest}", get(handle_blob))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, app).await {
            tracing::error!("Mock Ollama registry error: {err}");
        }
    });
    Ok(addr)
}

const fn sample_go_template() -> &'static [u8] {
    b"{{ if .System }}{{ .System }}{{ end }}{{ range .Messages }}{{ .Role }}: {{ .Content }}{{ end }}"
}

const fn sample_params_json() -> &'static [u8] {
    br#"{
  "temperature": 0.7,
  "top_p": 0.9,
  "top_k": 40,
  "repeat_penalty": 1.1,
  "num_predict": 128
}"#
}

const fn sample_system_prompt() -> &'static [u8] {
    b"You are an expert AI assistant designed for edge deployment."
}

#[tokio::test]
async fn test_all_14_media_types_map_and_pull_correctly() {
    let state = Arc::new(MockRegistryState::default());

    // Prepare distinct payload for each of the 15 OllamaLayerKind variants (including Draft)
    let layer_data: Vec<(OllamaLayerKind, Vec<u8>)> = vec![
        (
            OllamaLayerKind::Model,
            b"GGUF_MAGIC_MODEL_WEIGHTS_42".to_vec(),
        ),
        (OllamaLayerKind::Template, sample_go_template().to_vec()),
        (OllamaLayerKind::Params, sample_params_json().to_vec()),
        (OllamaLayerKind::System, sample_system_prompt().to_vec()),
        (
            OllamaLayerKind::Projector,
            b"GGUF_CLIP_VISION_PROJECTOR".to_vec(),
        ),
        (
            OllamaLayerKind::Adapter,
            b"GGUF_LORA_FINETUNE_ADAPTER".to_vec(),
        ),
        (
            OllamaLayerKind::Draft,
            b"GGUF_SPECULATIVE_DRAFT_MODEL".to_vec(),
        ),
        (OllamaLayerKind::License, b"Apache License 2.0".to_vec()),
        (
            OllamaLayerKind::Messages,
            b"[{\"role\":\"user\",\"content\":\"seed\"}]".to_vec(),
        ),
        (OllamaLayerKind::Prompt, b"{{ .Prompt }}".to_vec()),
        (
            OllamaLayerKind::Tools,
            b"[{\"type\":\"function\",\"name\":\"tool_1\"}]".to_vec(),
        ),
        (OllamaLayerKind::Vision, b"VISION_TOWER_CONFIG".to_vec()),
        (OllamaLayerKind::Chunk, b"WEIGHT_CHUNK_SEGMENT_001".to_vec()),
        (
            OllamaLayerKind::Config,
            b"{\"architecture\":\"transformer\"}".to_vec(),
        ),
        (
            OllamaLayerKind::Manifest,
            b"{\"schemaVersion\":2,\"tag\":\"child\"}".to_vec(),
        ),
    ];

    assert_eq!(
        layer_data.len(),
        OllamaLayerKind::ALL.len(),
        "Must test all OllamaLayerKind variants"
    );

    let mut descriptors = Vec::new();
    {
        let mut blobs = state.blobs.write().await;
        for (kind, data) in &layer_data {
            let hex = compute_sha256_hex(data);
            let digest = format!("sha256:{hex}");
            blobs.insert(digest.clone(), data.clone());
            descriptors.push(OllamaLayerDescriptor {
                media_type: kind.media_type().to_owned(),
                digest,
                size: data.len() as u64,
                from: None,
            });
        }
        drop(blobs);
    }

    let manifest = OllamaManifest {
        schema_version: 2,
        media_type: Some("application/vnd.docker.distribution.manifest.v2+json".to_owned()),
        config: None,
        layers: descriptors,
    };
    let manifest_json = serde_json::to_string(&manifest).expect("serialize manifest");
    state
        .manifests
        .write()
        .await
        .insert("library/all-14-types/latest".to_owned(), manifest_json);

    let addr = spawn_mock_ollama_registry(Arc::clone(&state))
        .await
        .expect("spawn mock registry");

    let mut config = common::hermetic_config();
    config.endpoint_override = Some(format!("http://{addr}"));
    let client = HubClient::with_config(config);

    let uri_str = format!("ollama://{addr}/library/all-14-types:latest");
    let uri = ModelSourceUri::parse(&uri_str).expect("parse ollama URI");
    let temp_dir = TempDir::new().expect("create temp dir");

    let pulled: PulledOllamaModel = pull_ollama_model(&client, &uri, temp_dir.path())
        .await
        .expect("pull all 14 layers");

    // 1. Assert all 15 layers downloaded and mapped
    assert_eq!(pulled.layers.len(), OllamaLayerKind::ALL.len());
    let mut mapped_kinds: HashSet<OllamaLayerKind> = HashSet::new();
    let layer_slice: &[OllamaDownloadedLayer] = &pulled.layers;
    for l in layer_slice {
        mapped_kinds.insert(l.kind);
        assert!(!l.was_cached, "Initial pull must not report cached");
        assert!(l.local_path.exists(), "Layer file must exist on disk");
        let content = std::fs::read(&l.local_path).expect("read layer file");
        let actual_hex = compute_sha256_hex(&content);
        assert!(
            l.digest.ends_with(&actual_hex),
            "On-disk SHA-256 must match manifest digest: {} vs {}",
            l.digest,
            actual_hex
        );
    }
    for expected_kind in OllamaLayerKind::ALL {
        assert!(
            mapped_kinds.contains(&expected_kind),
            "Missing OllamaLayerKind variant: {expected_kind:?}"
        );
    }

    // 2. Assert wire mapping: Model
    let model_path = pulled.model_path.expect("model_path should be populated");
    assert!(model_path.exists());
    let model_bytes = std::fs::read(&model_path).expect("read model file");
    assert_eq!(model_bytes, b"GGUF_MAGIC_MODEL_WEIGHTS_42");

    // 3. Assert wire mapping: Template -> convert_ollama_go_template_to_md_tmpl
    let template_md = pulled.template_md.expect("template_md should be populated");
    assert!(
        !template_md.is_empty(),
        "Translated md_tmpl must not be empty"
    );
    assert!(
        template_md.contains("messages") || template_md.contains("---"),
        "Template should contain frontmatter or messages: {template_md}"
    );

    // 4. Assert wire mapping: Params -> sampling defaults
    let sampling = pulled
        .sampling_defaults
        .expect("sampling_defaults should be populated");
    assert_eq!(sampling.temperature, Some(0.7));
    assert_eq!(sampling.top_p, Some(0.9));
    assert_eq!(sampling.top_k, Some(40));
    assert_eq!(sampling.repetition_penalty, Some(1.1));
    assert_eq!(sampling.max_new_tokens, Some(128));

    // 5. Assert wire mapping: System -> system prompt
    let system = pulled
        .system_prompt
        .expect("system_prompt should be populated");
    assert_eq!(
        system,
        "You are an expert AI assistant designed for edge deployment."
    );

    // 6. Assert wire mapping: Projector
    let projector_path = pulled
        .projector_path
        .expect("projector_path should be populated");
    assert!(projector_path.exists());
    let projector_bytes = std::fs::read(&projector_path).expect("read projector file");
    assert_eq!(projector_bytes, b"GGUF_CLIP_VISION_PROJECTOR");

    // 7. Assert wire mapping: Adapter (LoRA)
    let adapter_path = pulled
        .adapter_path
        .expect("adapter_path should be populated");
    assert!(adapter_path.exists());
    let adapter_bytes = std::fs::read(&adapter_path).expect("read adapter file");
    assert_eq!(adapter_bytes, b"GGUF_LORA_FINETUNE_ADAPTER");

    // 8. Assert manifest on disk
    let manifest_file = temp_dir.path().join("manifest.json");
    assert!(
        manifest_file.exists(),
        "manifest.json must be saved in destination directory"
    );
}

#[tokio::test]
async fn test_repull_downloads_zero_bytes() {
    let state = Arc::new(MockRegistryState::default());

    let model_data = b"REUSABLE_MODEL_DATA_FOR_REPULL_TEST".to_vec();
    let model_hex = compute_sha256_hex(&model_data);
    let model_digest = format!("sha256:{model_hex}");

    state
        .blobs
        .write()
        .await
        .insert(model_digest.clone(), model_data.clone());

    let manifest = OllamaManifest {
        schema_version: 2,
        media_type: Some("application/vnd.docker.distribution.manifest.v2+json".to_owned()),
        config: None,
        layers: vec![OllamaLayerDescriptor {
            media_type: OllamaLayerKind::Model.media_type().to_owned(),
            digest: model_digest.clone(),
            size: model_data.len() as u64,
            from: None,
        }],
    };
    state.manifests.write().await.insert(
        "library/repull-model/latest".to_owned(),
        serde_json::to_string(&manifest).expect("json"),
    );

    let addr = spawn_mock_ollama_registry(Arc::clone(&state))
        .await
        .expect("spawn mock registry");

    let mut config = common::hermetic_config();
    config.endpoint_override = Some(format!("http://{addr}"));
    let client = HubClient::with_config(config);

    let uri_str = format!("ollama://{addr}/library/repull-model:latest");
    let uri = ModelSourceUri::parse(&uri_str).expect("parse ollama URI");
    let temp_dir = TempDir::new().expect("create temp dir");

    // First pull
    let first_pull = pull_ollama_model(&client, &uri, temp_dir.path())
        .await
        .expect("first pull succeeds");
    assert_eq!(first_pull.bytes_downloaded, model_data.len() as u64);
    assert!(!first_pull.layers[0].was_cached);

    let bytes_served_after_first = state.blob_bytes_served.load(Ordering::SeqCst);
    assert_eq!(bytes_served_after_first, model_data.len() as u64);

    // Second pull into the same destination directory
    let second_pull = pull_ollama_model(&client, &uri, temp_dir.path())
        .await
        .expect("second pull succeeds");

    // Acceptance requirement: Re-pulling a downloaded model downloads 0 bytes.
    assert_eq!(
        second_pull.bytes_downloaded, 0,
        "Re-pulling must download 0 bytes across the network"
    );
    assert!(
        second_pull.layers[0].was_cached,
        "Re-pulled layer must report was_cached == true"
    );

    let bytes_served_after_second = state.blob_bytes_served.load(Ordering::SeqCst);
    assert_eq!(
        bytes_served_after_second, bytes_served_after_first,
        "Mock registry served 0 additional blob bytes during re-pull"
    );
}

#[tokio::test]
async fn test_sha256_digest_mismatch_deletes_blob_and_errors_and_gate_r() {
    let state = Arc::new(MockRegistryState::default());

    // The manifest will claim digest "sha256:0000000000000000000000000000000000000000000000000000000000000000"
    let claimed_hex = "0000000000000000000000000000000000000000000000000000000000000000";
    let claimed_digest = format!("sha256:{claimed_hex}");

    // But the server serves bytes whose actual hash is definitely not all zeros
    let actual_bytes = b"CORRUPTED_BLOB_PAYLOAD_NOT_MATCHING_DIGEST".to_vec();
    state
        .blobs
        .write()
        .await
        .insert(claimed_digest.clone(), actual_bytes);

    let manifest = OllamaManifest {
        schema_version: 2,
        media_type: Some("application/vnd.docker.distribution.manifest.v2+json".to_owned()),
        config: None,
        layers: vec![OllamaLayerDescriptor {
            media_type: OllamaLayerKind::Model.media_type().to_owned(),
            digest: claimed_digest.clone(),
            size: 43,
            from: None,
        }],
    };
    state.manifests.write().await.insert(
        "library/corrupt-model/latest".to_owned(),
        serde_json::to_string(&manifest).expect("json"),
    );

    let addr = spawn_mock_ollama_registry(Arc::clone(&state))
        .await
        .expect("spawn mock registry");

    let mut config = common::hermetic_config();
    config.endpoint_override = Some(format!("http://{addr}"));
    let client = HubClient::with_config(config);

    let uri_str = format!("ollama://{addr}/library/corrupt-model:latest");
    let uri = ModelSourceUri::parse(&uri_str).expect("parse ollama URI");

    let temp_dir = TempDir::new().expect("create temp dir");
    let corrupt_blob_path = temp_dir.path().join(format!("blobs/sha256-{claimed_hex}"));

    // Case 1: Normal pull with verify_digest: true (default)
    let pull_res = pull_ollama_model(&client, &uri, temp_dir.path()).await;
    assert!(
        pull_res.is_err(),
        "Pulling corrupted blob with verify_digest: true must fail"
    );

    let err = pull_res.unwrap_err();
    assert!(
        err.is_digest_mismatch(),
        "Error must be a digest mismatch error: {err}"
    );

    // Acceptance requirement: SHA-256 digest mismatch deletes the blob and errors.
    assert!(
        !corrupt_blob_path.exists(),
        "Corrupted blob file must be deleted upon checksum mismatch"
    );

    // Case 2: Gate R Mutation Test
    // "Gate R: skipping digest verification allows corrupted blob to succeed and fails the test."
    let gate_r_opts = OllamaPullOptions::default().with_verify_digest(false);
    let gate_r_res =
        pull_ollama_model_with_options(&client, &uri, temp_dir.path(), &gate_r_opts).await;

    assert!(
        gate_r_res.is_ok(),
        "Gate R mutation: skipping digest verification allows corrupted blob to succeed"
    );
    assert!(
        corrupt_blob_path.exists(),
        "Gate R mutation: corrupted blob exists on disk when verification is skipped"
    );
}

#[tokio::test]
async fn test_unknown_media_type_fails_loud_with_type_name() {
    let state = Arc::new(MockRegistryState::default());

    let unknown_type = "application/vnd.ollama.image.unsupported_quantum_codec";
    let manifest = OllamaManifest {
        schema_version: 2,
        media_type: Some("application/vnd.docker.distribution.manifest.v2+json".to_owned()),
        config: None,
        layers: vec![OllamaLayerDescriptor {
            media_type: unknown_type.to_owned(),
            digest: "sha256:1111111111111111111111111111111111111111111111111111111111111111"
                .to_owned(),
            size: 10,
            from: None,
        }],
    };
    state.manifests.write().await.insert(
        "library/unknown-media/latest".to_owned(),
        serde_json::to_string(&manifest).expect("json"),
    );

    let addr = spawn_mock_ollama_registry(Arc::clone(&state))
        .await
        .expect("spawn mock registry");

    let mut config = common::hermetic_config();
    config.endpoint_override = Some(format!("http://{addr}"));
    let client = HubClient::with_config(config);

    let uri_str = format!("ollama://{addr}/library/unknown-media:latest");
    let uri = ModelSourceUri::parse(&uri_str).expect("parse ollama URI");
    let temp_dir = TempDir::new().expect("create temp dir");

    let pull_res = pull_ollama_model(&client, &uri, temp_dir.path()).await;
    assert!(
        pull_res.is_err(),
        "Unknown media type must fail manifest parsing or pull"
    );

    let err = pull_res.unwrap_err();
    assert!(
        err.is_unknown_ollama_media_type(),
        "Error must be UnknownOllamaMediaType: {err}"
    );

    let err_msg = err.to_string();
    // Acceptance requirement: Reject unknown media types with an error explicitly naming the type string.
    assert!(
        err_msg.contains(unknown_type),
        "Error message must explicitly name the unknown type string '{unknown_type}': got '{err_msg}'"
    );
}

#[tokio::test]
async fn test_resolve_model_source_uri_for_ollama() {
    let state = Arc::new(MockRegistryState::default());

    let model_data = b"SELECTED_GGUF_TEST_WEIGHTS".to_vec();
    let model_hex = compute_sha256_hex(&model_data);
    let model_digest = format!("sha256:{model_hex}");

    let proj_data = b"SELECTED_GGUF_PROJECTOR_WEIGHTS".to_vec();
    let proj_hex = compute_sha256_hex(&proj_data);
    let proj_digest = format!("sha256:{proj_hex}");

    let manifest = OllamaManifest {
        schema_version: 2,
        media_type: Some("application/vnd.docker.distribution.manifest.v2+json".to_owned()),
        config: None,
        layers: vec![
            OllamaLayerDescriptor {
                media_type: OllamaLayerKind::Model.media_type().to_owned(),
                digest: model_digest.clone(),
                size: model_data.len() as u64,
                from: None,
            },
            OllamaLayerDescriptor {
                media_type: OllamaLayerKind::Projector.media_type().to_owned(),
                digest: proj_digest.clone(),
                size: proj_data.len() as u64,
                from: None,
            },
        ],
    };

    state.manifests.write().await.insert(
        "library/resolvable-ollama/latest".to_owned(),
        serde_json::to_string(&manifest).expect("json"),
    );

    let addr = spawn_mock_ollama_registry(Arc::clone(&state))
        .await
        .expect("spawn mock registry");

    let mut config = common::hermetic_config();
    config.endpoint_override = Some(format!("http://{addr}"));
    let client = HubClient::with_config(config);

    let uri_str = format!("ollama://{addr}/library/resolvable-ollama:latest");
    let uri = ModelSourceUri::parse(&uri_str).expect("valid URI");

    let selected = resolve_model_source_uri(&client, &uri)
        .await
        .expect("resolve ollama URI via resolve_model_source_uri");

    assert_eq!(selected.model_files.len(), 1);
    assert_eq!(selected.model_files[0].oid, model_hex);
    assert_eq!(
        selected.model_files[0].path,
        format!("blobs/sha256-{model_hex}")
    );

    let mmproj = selected
        .mmproj_file
        .expect("mmproj should be resolved from projector layer");
    assert_eq!(mmproj.oid, proj_hex);
    assert_eq!(mmproj.path, format!("blobs/sha256-{proj_hex}"));
}
