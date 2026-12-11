// verification-level: V5
//! Integration tests for `ModelCatalogue`, status markers, disk usage, and readiness validation.
#![cfg(test)]

use std::{
    error::Error,
    path::{Path, PathBuf},
    sync::Arc,
};

use flm_agent::{
    BackendCaps, GenerateFuture, GenerateRequest, InferenceBackend, TokenCount, TokenEvent,
};
use flm_chat::{
    ChatApp, ChatConfig, ChatError, DEFAULT_MODEL_NAME, FILE_CONFIG_JSON, FILE_DOWNLOADING_MARKER,
    FILE_FAILED_MARKER, FILE_MODEL_SPEC, FILE_REPACKING_MARKER, ModelCatalogue, ModelEntry,
    ModelStatus, PresetId, UserInput, calculate_dir_disk_usage,
};
use flm_common::{
    ActKind, ArchId, ArchQuirks, DType, DenseMlpSpec, Dims, MlpSpec, ModelSpec, NormKind, NormSpec,
    QuantScheme, ResidencyPolicy, RopeScaling, RopeSpec, RopeStyle, StreamOptions,
};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Result<Self, std::io::Error> {
        let path = std::env::temp_dir().join(format!("{prefix}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if let Err(e) = std::fs::remove_dir_all(&self.path) {
            tracing::warn!(path = %self.path.display(), "failed to remove temp dir: {e}");
        }
    }
}

#[derive(Debug, Clone)]
struct SimpleMockBackend {
    caps: BackendCaps,
}

impl SimpleMockBackend {
    const fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: flm_agent::ExecutionPath::Mock,
            },
        }
    }
}

impl InferenceBackend for SimpleMockBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let is_title_prompt = req
            .messages
            .first()
            .and_then(|m| m.content.first())
            .is_some_and(|p| match p {
                flm_agent::ContentPart::Text(t) => {
                    t.contains(concat!("Summarize the following", " initial user request"))
                }
                _ => false,
            });

        if is_title_prompt {
            return Box::pin(async move {
                let handle: Box<dyn flm_agent::GenerationHandle> = Box::new(SimpleMockHandle {
                    events: vec![
                        TokenEvent::Content("Test Title".to_owned()),
                        TokenEvent::Finish,
                    ]
                    .into_iter(),
                });
                Ok(handle)
            });
        }

        let events = vec![
            TokenEvent::Content("Mock output".to_owned()),
            TokenEvent::Finish,
        ];

        Box::pin(async move {
            let handle: Box<dyn flm_agent::GenerationHandle> = Box::new(SimpleMockHandle {
                events: events.into_iter(),
            });
            Ok(handle)
        })
    }
}

#[derive(Debug)]
struct SimpleMockHandle {
    events: std::vec::IntoIter<TokenEvent>,
}

impl flm_agent::GenerationHandle for SimpleMockHandle {
    fn next_event(&mut self) -> flm_agent::NextEventFuture<'_> {
        Box::pin(async move { self.events.next() })
    }

    fn abort(&mut self) {}
}

fn sample_spec() -> ModelSpec {
    ModelSpec {
        arch: ArchId::LLAMA,
        dims: Dims {
            hidden_size: 4096,
            vocab_size: 32000,
            num_hidden_layers: 32,
            max_position_embeddings: 8192,
            tie_word_embeddings: false,
        },
        layers: vec![],
        attn_cfgs: vec![],
        mlp_cfgs: vec![MlpSpec::Dense(DenseMlpSpec {
            intermediate: 11008,
            act: ActKind::Silu,
        })],
        rope: RopeSpec {
            theta: 10000.0,
            style: RopeStyle::Neox,
            partial_rotary_factor: 1.0,
            scaling: RopeScaling::None,
        },
        norm: NormSpec {
            eps: 1e-5,
            kind: NormKind::RmsNorm,
        },
        quant: QuantScheme::Plain { dtype: DType::BF16 },
        residency: ResidencyPolicy::StreamedExperts(StreamOptions::default()),
        quirks: ArchQuirks::default(),
    }
}

#[test]
fn test_model_status_properties_and_serde() -> Result<(), Box<dyn Error>> {
    let statuses = [
        (ModelStatus::Ready, "ready", true),
        (ModelStatus::Downloading, "downloading", false),
        (ModelStatus::Repacking, "repacking", false),
        (ModelStatus::Failed, "failed", false),
    ];

    for (status, expected_str, expected_ready) in statuses {
        assert_eq!(status.as_str(), expected_str);
        assert_eq!(status.is_ready(), expected_ready);
        assert_eq!(format!("{status}"), expected_str);

        let json = serde_json::to_string(&status)?;
        let parsed: ModelStatus = serde_json::from_str(&json)?;
        assert_eq!(parsed, status);
    }
    Ok(())
}

#[tokio::test]
async fn test_calculate_dir_disk_usage() -> Result<(), Box<dyn Error>> {
    let temp = TempDir::new("flm-disk-usage")?;
    let base = temp.path();

    let missing = base.join("nonexistent");
    let missing_usage = calculate_dir_disk_usage(&missing).await?;
    assert_eq!(missing_usage, 0);

    let sub_a = base.join("sub_a");
    tokio::fs::create_dir_all(&sub_a).await?;
    tokio::fs::write(sub_a.join("file1.bin"), vec![1u8; 100]).await?;
    tokio::fs::write(sub_a.join("file2.bin"), vec![2u8; 250]).await?;

    let sub_b = base.join("sub_b").join("nested");
    tokio::fs::create_dir_all(&sub_b).await?;
    tokio::fs::write(sub_b.join("file3.bin"), vec![3u8; 400]).await?;

    let total = calculate_dir_disk_usage(base).await?;
    assert_eq!(total, 750);
    Ok(())
}

async fn setup_mock_model_directories(
    models_root: &Path,
    spec: &ModelSpec,
) -> Result<(), Box<dyn Error>> {
    // 1. Ready model with model_spec.json
    let m1_dir = models_root.join("ready-model");
    tokio::fs::create_dir_all(&m1_dir).await?;
    tokio::fs::write(m1_dir.join(FILE_MODEL_SPEC), serde_json::to_vec(spec)?).await?;
    tokio::fs::write(m1_dir.join("weights.flm"), vec![0u8; 500]).await?;

    // 2. Ready model with config.json and weight file
    let m2_dir = models_root.join("config-model");
    tokio::fs::create_dir_all(&m2_dir).await?;
    tokio::fs::write(m2_dir.join(FILE_CONFIG_JSON), serde_json::to_vec(spec)?).await?;
    tokio::fs::write(m2_dir.join("model.safetensors"), vec![0u8; 64]).await?;

    // 3. Downloading model with marker
    let m3_dir = models_root.join("dl-model");
    tokio::fs::create_dir_all(&m3_dir).await?;
    tokio::fs::write(
        m3_dir.join(FILE_DOWNLOADING_MARKER),
        "Downloading chunk 2/5",
    )
    .await?;

    // 4. Repacking model with marker
    let m4_dir = models_root.join("repack-model");
    tokio::fs::create_dir_all(&m4_dir).await?;
    tokio::fs::write(m4_dir.join(FILE_REPACKING_MARKER), "Quantizing weights").await?;

    // 5. Failed model with marker
    let m5_dir = models_root.join("fail-model");
    tokio::fs::create_dir_all(&m5_dir).await?;
    tokio::fs::write(m5_dir.join(FILE_FAILED_MARKER), "Checksum mismatch").await?;

    // 6. Empty model dir (fails)
    let m6_dir = models_root.join("empty-model");
    tokio::fs::create_dir_all(&m6_dir).await?;
    Ok(())
}

#[tokio::test]
async fn test_catalogue_scan_with_specs_and_status_markers() -> Result<(), Box<dyn Error>> {
    let temp = TempDir::new("flm-catalogue-scan")?;
    let models_root = temp.path().join("models");
    tokio::fs::create_dir_all(&models_root).await?;

    let spec = sample_spec();
    setup_mock_model_directories(&models_root, &spec).await?;

    let mut catalogue = ModelCatalogue::new(&models_root);
    let scanned = catalogue.scan().await?;
    assert_eq!(scanned.len(), 5);

    assert_eq!(catalogue.get_status("ready-model"), ModelStatus::Ready);
    let m1_entry = catalogue.get_model("ready-model").ok_or("m1 missing")?;
    assert_eq!(m1_entry.status, ModelStatus::Ready);
    assert!(m1_entry.spec.is_some());
    assert!(m1_entry.disk_usage_bytes > 500);

    assert_eq!(catalogue.get_status("config-model"), ModelStatus::Ready);
    assert_eq!(catalogue.get_status("dl-model"), ModelStatus::Downloading);
    let m3_entry = catalogue.get_model("dl-model").ok_or("m3 missing")?;
    assert_eq!(
        m3_entry.status_message.as_deref(),
        Some("Downloading chunk 2/5")
    );

    assert_eq!(catalogue.get_status("repack-model"), ModelStatus::Repacking);
    assert_eq!(catalogue.get_status("fail-model"), ModelStatus::Failed);
    let m5_entry = catalogue.get_model("fail-model").ok_or("m5 missing")?;
    assert_eq!(
        m5_entry.status_message.as_deref(),
        Some("Checksum mismatch")
    );

    assert_eq!(catalogue.get_status("empty-model"), ModelStatus::Failed);
    assert_eq!(
        catalogue.get_status("unregistered-model"),
        ModelStatus::Failed
    );
    Ok(())
}

#[test]
fn test_catalogue_missing_model_returns_failed() {
    let catalogue = ModelCatalogue::new("/tmp/models");
    assert_eq!(
        catalogue.get_status("nonexistent-model"),
        ModelStatus::Failed
    );
}

#[test]
fn test_catalogue_with_model() {
    let catalogue = ModelCatalogue::with_model("edge0-8b", ModelStatus::Ready);
    assert_eq!(catalogue.get_status("edge0-8b"), ModelStatus::Ready);
    assert_eq!(catalogue.get_status("other-model"), ModelStatus::Failed);
}

#[test]
fn test_catalogue_memory_operations() {
    let mut catalogue = ModelCatalogue::new("/tmp/models");
    assert_eq!(catalogue.get_status("custom-model"), ModelStatus::Failed);
    let entry = ModelEntry::new(
        "custom-model",
        PathBuf::from("/tmp/models/custom-model"),
        ModelStatus::Ready,
        1024,
        None,
    );
    catalogue.register_model(entry);

    assert_eq!(catalogue.list_models().len(), 1);
    assert_eq!(catalogue.get_status("custom-model"), ModelStatus::Ready);

    catalogue.set_status(
        "custom-model",
        ModelStatus::Repacking,
        Some("busy".to_owned()),
    );
    assert_eq!(catalogue.get_status("custom-model"), ModelStatus::Repacking);
    let updated = catalogue.get_model("custom-model");
    assert!(updated.is_some());
    assert_eq!(updated.map(|e| e.status), Some(ModelStatus::Repacking));

    let removed = catalogue.remove_model("custom-model");
    assert!(removed.is_some());
    assert!(catalogue.get_model("custom-model").is_none());
}

#[tokio::test]
async fn test_chat_app_model_not_ready_validation() -> Result<(), Box<dyn Error>> {
    let temp = TempDir::new("flm-chat-ready-validation")?;
    let models_root = temp.path().join("models");
    let default_model_dir = models_root.join(DEFAULT_MODEL_NAME);
    tokio::fs::create_dir_all(&default_model_dir).await?;
    tokio::fs::write(
        default_model_dir.join(FILE_DOWNLOADING_MARKER),
        "Downloading model weights 10%",
    )
    .await?;

    let backend = Arc::new(SimpleMockBackend::new());
    let cfg = ChatConfig::new(temp.path());
    let app = Box::pin(ChatApp::open(cfg, backend)).await?;

    let conv_id = app.create(PresetId::assistant()).await?;

    // 1. send should be refused because default model is Downloading
    let send_res = app.send(conv_id.clone(), UserInput::text("Hi")).await;
    match send_res {
        Err(ChatError::ModelNotReady { model, status }) => {
            assert_eq!(model, DEFAULT_MODEL_NAME);
            assert_eq!(status, ModelStatus::Downloading);
        }
        other => panic!("expected ModelNotReady error, got {other:?}"),
    }

    // 2. Set model status to Ready, now send should succeed
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;
    assert_eq!(
        app.model_status(DEFAULT_MODEL_NAME).await,
        ModelStatus::Ready
    );

    let mut stream = app.send(conv_id.clone(), UserInput::text("Hi")).await?;
    let mut received = 0;
    while let Some(ev) = stream.next().await {
        assert_ne!(ev.event_type(), "");
        received += 1;
    }
    assert!(received > 0);

    // 3. Mark model as Failed, verify regenerate is refused
    app.set_model_status(
        DEFAULT_MODEL_NAME,
        ModelStatus::Failed,
        Some("disk error".to_owned()),
    )
    .await;
    let tree = app.get_conversation(&conv_id).await?;
    let last_id = tree
        .active_messages()
        .last()
        .ok_or("no message")?
        .id
        .clone();
    let regen_res = app.regenerate(conv_id.clone(), last_id).await;
    assert!(matches!(
        regen_res,
        Err(ChatError::ModelNotReady {
            status: ModelStatus::Failed,
            ..
        })
    ));

    Ok(())
}

#[tokio::test]
async fn test_catalogue_scan_if_stale_reuses_fresh_scan_and_rescans_explicitly()
-> Result<(), Box<dyn Error>> {
    let temp = TempDir::new("flm-chat-scan-if-stale")?;
    let models_root = temp.path().join("models");
    tokio::fs::create_dir_all(&models_root).await?;

    let spec = sample_spec();
    setup_mock_model_directories(&models_root, &spec).await?;

    let mut catalogue = ModelCatalogue::new(&models_root);
    let initial = catalogue.scan().await?;
    assert_eq!(initial.len(), 5);

    // Mutate in-memory status; scan_if_stale within TTL must return the cached state
    // without re-walking the directory tree and overwriting in-memory status.
    catalogue.set_status("ready-model", ModelStatus::Repacking, None);
    let cached = catalogue.scan_if_stale().await?;
    assert_eq!(cached.len(), 5);
    assert_eq!(catalogue.get_status("ready-model"), ModelStatus::Repacking);

    // Explicit scan() must re-read disk state immediately.
    let rescanned = catalogue.scan().await?;
    assert_eq!(rescanned.len(), 5);
    assert_eq!(catalogue.get_status("ready-model"), ModelStatus::Ready);
    Ok(())
}

#[tokio::test]
async fn test_submit_or_queue_when_model_unavailable_and_auto_drain_on_ready()
-> Result<(), Box<dyn Error>> {
    let temp = TempDir::new("flm-chat-queue-when-unavailable")?;
    let models_root = temp.path().join("models");
    let default_model_dir = models_root.join(DEFAULT_MODEL_NAME);
    tokio::fs::create_dir_all(&default_model_dir).await?;
    tokio::fs::write(
        default_model_dir.join(FILE_DOWNLOADING_MARKER),
        "Downloading model weights 25%",
    )
    .await?;

    let backend = Arc::new(SimpleMockBackend::new());
    let cfg = ChatConfig::new(temp.path());
    let app = Box::pin(ChatApp::open(cfg, backend)).await?;
    let conv_id = app.create(PresetId::assistant()).await?;

    // 1. Submitting via submit_or_queue_when_unavailable while model is Downloading
    //    must NOT start a turn and must enqueue the message into the turn queue.
    let outcome = app
        .submit_or_queue_when_unavailable(
            conv_id.clone(),
            UserInput::text("Queued while downloading"),
        )
        .await?;
    let queued_id = match outcome {
        flm_chat::SubmitOrQueueOutcome::Queued {
            queue_id,
            depth,
            pending_model_status: Some((model, status)),
        } => {
            assert_eq!(depth, 1);
            assert_eq!(model, DEFAULT_MODEL_NAME);
            assert_eq!(status, ModelStatus::Downloading);
            queue_id
        }
        other => panic!(
            "expected SubmitOrQueueOutcome::Queued with Downloading status, got {}",
            matches!(other, flm_chat::SubmitOrQueueOutcome::Started(_))
        ),
    };

    let queue_before = app.get_queue(&conv_id).await;
    assert_eq!(queue_before.len(), 1);
    assert_eq!(
        queue_before.items.first().map(|i| i.prompt_text.as_str()),
        Some("Queued while downloading")
    );
    let tree_before = app.get_conversation(&conv_id).await?;
    assert!(
        tree_before.active_messages().is_empty(),
        "no message should be appended to conversation before model is ready"
    );

    // 2. interrupt_and_send_now must also refuse to dequeue or send while model is Downloading.
    let interrupt_res = app
        .interrupt_and_send_now(conv_id.clone(), &queued_id, None)
        .await;
    assert!(matches!(
        interrupt_res,
        Err(ChatError::ModelNotReady {
            status: ModelStatus::Downloading,
            ..
        })
    ));
    assert_eq!(
        app.get_queue(&conv_id).await.len(),
        1,
        "failed interrupt_and_send_now must not remove queued item"
    );

    // 3. Transitioning model to Ready automatically drains and executes the queued turn!
    let mut event_rx = app.subscribe_events();
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;

    let mut saw_done = false;
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(3);
    while tokio::time::Instant::now() < deadline {
        match tokio::time::timeout(std::time::Duration::from_millis(200), event_rx.recv()).await {
            Ok(Ok(flm_chat::ChatEvent::Done { .. })) => {
                saw_done = true;
                break;
            }
            Ok(Ok(_other_ev)) => {}
            Ok(Err(tokio::sync::broadcast::error::RecvError::Lagged(skipped))) => {
                tracing::debug!(skipped, "event_rx lagged while waiting for Done");
            }
            Err(elapsed) => {
                tracing::trace!(%elapsed, "polling next 200ms window until deadline");
            }
            Ok(Err(tokio::sync::broadcast::error::RecvError::Closed)) => break,
        }
    }
    assert!(
        saw_done,
        "queued turn must automatically drain and finish once model becomes Ready"
    );
    assert_eq!(app.get_queue(&conv_id).await.len(), 0);
    let tree_after = app.get_conversation(&conv_id).await?;
    assert!(
        tree_after
            .nodes
            .values()
            .any(|node| node.content_text().contains("Queued while downloading")),
        "drained queued prompt must appear in conversation trajectory"
    );

    Ok(())
}

fn write_test_gguf_v3(path: &Path, arch: &str, ctx_len: u32, tensor_dim: u64) {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes());
    buf.extend_from_slice(&2u64.to_le_bytes());
    let write_str = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };
    write_str(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    write_str(&mut buf, arch);
    write_str(&mut buf, &format!("{arch}.context_length"));
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&ctx_len.to_le_bytes());
    write_str(&mut buf, "blk.0.ffn_gate.weight");
    buf.extend_from_slice(&2u32.to_le_bytes());
    buf.extend_from_slice(&tensor_dim.to_le_bytes());
    buf.extend_from_slice(&tensor_dim.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes());
    std::fs::write(path, buf).expect("write test gguf");
}

#[tokio::test]
async fn test_item10_geometry_modality_cache_hits_and_mutation_invalidation()
-> Result<(), Box<dyn Error>> {
    assert_eq!(
        flm_chat::catalogue::CATALOGUE_SCAN_CACHE_TTL,
        std::time::Duration::from_secs(30)
    );

    let temp = TempDir::new("flm-chat-item10-cache")?;
    let models_root = temp.path().join("models");
    let gguf_dir = models_root.join("synthetic-gguf-item10");
    std::fs::create_dir_all(&gguf_dir)?;
    write_test_gguf_v3(&gguf_dir.join("weights-q4_k_m.gguf"), "llama", 16_384, 512);
    // Write a vision config.json to test modality caching through ChatApp::list_catalogue.
    std::fs::write(
        gguf_dir.join(FILE_CONFIG_JSON),
        r#"{"model_type":"multimodal_test","vision_config":{"hidden_size":64}}"#,
    )?;

    let gguf_entry = ModelEntry::new(
        "synthetic-gguf-item10",
        gguf_dir.clone(),
        ModelStatus::Ready,
        2048,
        None,
    );
    let card1 = flm_chat::catalogue::ModelCard::from_entry(
        &gguf_entry,
        flm_common::model_card::ModelResidency::Unloaded,
        flm_chat::catalogue::ModelMeasurements::Unmeasured,
        flm_agent::capabilities::ModelCapabilities::local_default(TokenCount(0)),
    );
    assert_eq!(card1.geometry.params_total, 512 * 512);
    assert_eq!(card1.geometry.max_context, 16_384);

    // Delete the GGUF file on disk: subsequent from_entry and structural_total_params MUST hit cache.
    std::fs::remove_file(gguf_dir.join("weights-q4_k_m.gguf"))?;
    let card2 = flm_chat::catalogue::ModelCard::from_entry(
        &gguf_entry,
        flm_common::model_card::ModelResidency::Unloaded,
        flm_chat::catalogue::ModelMeasurements::Unmeasured,
        flm_agent::capabilities::ModelCapabilities::local_default(TokenCount(0)),
    );
    assert_eq!(card2.geometry.params_total, 512 * 512);
    assert_eq!(
        flm_chat::catalogue::ModelCard::structural_total_params(&gguf_entry),
        Some(512 * 512),
        "structural_total_params must hit ResolvedGeometryExtras cache with zero disk re-probing"
    );

    // Rewrite GGUF with larger dimension, then verify catalogue mutation invalidates both
    // the 30s scan cache and the geometry/modality cache immediately!
    write_test_gguf_v3(&gguf_dir.join("weights-q4_k_m.gguf"), "llama", 32_768, 1024);

    let mut catalogue = ModelCatalogue::new(&models_root);
    let first_scan = catalogue.scan().await?;
    assert_eq!(first_scan.len(), 1);
    assert!(catalogue.is_scan_fresh());

    // Drop a second model on disk; while TTL is fresh, scan_if_stale reuses cache.
    let second_dir = models_root.join("synthetic-gguf-item10-second");
    std::fs::create_dir_all(&second_dir)?;
    write_test_gguf_v3(&second_dir.join("second-q4_k.gguf"), "llama", 8_192, 256);
    assert_eq!(catalogue.scan_if_stale().await?.len(), 1);

    // Register mutation must immediately invalidate both scan TTL and geometry cache.
    catalogue.register_model(gguf_entry.clone());
    assert!(
        !catalogue.is_scan_fresh(),
        "register_model must immediately invalidate scan TTL cache"
    );
    assert_eq!(
        flm_chat::catalogue::ModelCard::structural_total_params(&gguf_entry),
        Some(1024 * 1024),
        "register_model must immediately invalidate cached structural_total_params"
    );
    let refreshed_scan = catalogue.scan_if_stale().await?;
    assert_eq!(
        refreshed_scan.len(),
        2,
        "scan_if_stale after register_model must re-scan disk immediately"
    );

    // Prune mutation must also immediately invalidate scan TTL.
    let pruned = catalogue
        .prune_model("synthetic-gguf-item10-second")
        .await?;
    assert!(pruned.is_some());
    assert!(
        !catalogue.is_scan_fresh(),
        "prune_model must immediately invalidate scan TTL cache"
    );

    // Verify ChatApp unlocked scan + modality caching across repeated list_catalogue/snapshot calls.
    let backend = Arc::new(SimpleMockBackend::new());
    let cfg = ChatConfig::new(temp.path());
    let app = Box::pin(ChatApp::open(cfg, backend)).await?;
    let catalogue_rows = app.list_catalogue().await?;
    let matched_row = catalogue_rows
        .iter()
        .find(|r| r.id == "synthetic-gguf-item10")
        .ok_or("missing synthetic-gguf-item10 row")?;
    assert!(matched_row.modality.supports_vision);

    // Rewrite config.json to text-only on disk without mutating catalogue: cached modality persists.
    std::fs::write(
        gguf_dir.join(FILE_CONFIG_JSON),
        r#"{"model_type":"text_only_test"}"#,
    )?;
    let snap = app.capture_scheduler_runtime_snapshot().await;
    assert_eq!(
        snap.model_supports_vision.get("synthetic-gguf-item10"),
        Some(&true),
        "Auto-turn scheduler snapshot must hit cached modality without re-reading config.json"
    );

    // Delete model via ChatApp::delete_model -> invalidates immediately.
    app.delete_model("synthetic-gguf-item10").await?;
    let rows_after_delete = app.list_catalogue().await?;
    assert!(
        rows_after_delete
            .iter()
            .all(|r| r.id != "synthetic-gguf-item10"),
        "delete_model must immediately invalidate catalogue cache"
    );
    Ok(())
}
