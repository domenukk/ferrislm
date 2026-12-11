// verification-level: V5
#![forbid(unsafe_code)]
#![cfg(test)]
//! Gate R tests for model deletion safety, external-directory protection, symlink containment,
//! complete-weight verification, vanished-entry pruning, and active-model cleanup guards.

use std::{error::Error, path::PathBuf, sync::Arc};

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, InferenceBackend, TokenCount,
    TokenEvent,
    backend::{GenerationHandle, NextEventFuture},
};
use flm_chat::{
    BackendTarget, ChatApp, ChatConfig, ChatError, FILE_CONFIG_JSON, ModelCatalogue, ModelEntry,
    ModelStatus, PresetId, StorageCleanupRequest,
    catalogue::{verify_downloaded_model_complete, verify_sharded_index_complete},
};
use flm_config::{ModelRef, ModelTierSlot};

const CONFIG_JSON_BODY: &[u8] = br#"{"model_type":"qwen3","num_hidden_layers":2,"hidden_size":64}"#;
const SENTINEL_PAYLOAD: &[u8] = b"external-checkpoint-sentinel-do-not-delete";
const FILE_MODEL_SAFETENSORS: &str = "model.safetensors";
const FILE_SAFETENSORS_INDEX: &str = "model.safetensors.index.json";
const PROVIDER_LOCAL: &str = "local";

#[derive(Debug, Clone)]
pub(crate) struct NamedMockLocalBackend {
    model_id: String,
    caps: BackendCaps,
}

impl NamedMockLocalBackend {
    pub(crate) fn new(model_id: &str) -> Self {
        Self {
            model_id: model_id.to_owned(),
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: false,
                max_context_length: TokenCount::new(4096),
                execution_path: ExecutionPath::CpuReference,
            },
        }
    }
}

#[derive(Debug)]
struct SingleTokenHandle {
    events: std::vec::IntoIter<TokenEvent>,
}

impl GenerationHandle for SingleTokenHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move { self.events.next() })
    }

    fn abort(&mut self) {}
}

impl InferenceBackend for NamedMockLocalBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(SingleTokenHandle {
                events: vec![TokenEvent::Content("ok".to_owned()), TokenEvent::Finish].into_iter(),
            });
            Ok(handle)
        })
    }
}

#[tokio::test]
async fn test_prune_model_preserves_external_directory_outside_base_dir()
-> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let base_dir = temp.path().join("managed_models");
    let external_dir = temp
        .path()
        .join("external_shared_models")
        .join("imported-m");
    tokio::fs::create_dir_all(&base_dir).await?;
    tokio::fs::create_dir_all(&external_dir).await?;

    let sentinel_file = external_dir.join(FILE_MODEL_SAFETENSORS);
    tokio::fs::write(external_dir.join(FILE_CONFIG_JSON), CONFIG_JSON_BODY).await?;
    tokio::fs::write(&sentinel_file, SENTINEL_PAYLOAD).await?;

    let mut catalogue = ModelCatalogue::new(&base_dir);
    catalogue.register_model(ModelEntry::new(
        "imported-m",
        external_dir.clone(),
        ModelStatus::Ready,
        u64::try_from(SENTINEL_PAYLOAD.len())?,
        None,
    ));

    let pruned = catalogue.prune_model("imported-m").await?;
    assert!(
        pruned.is_some(),
        "external checkpoint must be unregistered from in-memory catalogue"
    );
    assert!(
        catalogue.get_model("imported-m").is_none(),
        "external checkpoint must no longer appear in catalogue after prune_model"
    );
    assert!(
        external_dir.is_dir(),
        "external directory outside base_dir must NOT be deleted on disk"
    );
    assert_eq!(
        tokio::fs::read(&sentinel_file).await?,
        SENTINEL_PAYLOAD,
        "external sentinel weights must survive prune_model untouched"
    );
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
async fn test_prune_model_unlinks_managed_symlink_without_deleting_external_target()
-> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let base_dir = temp.path().join("managed_models");
    let external_target_dir = temp.path().join("external_storage").join("shared-pack");
    tokio::fs::create_dir_all(&base_dir).await?;
    tokio::fs::create_dir_all(&external_target_dir).await?;

    let target_sentinel = external_target_dir.join(FILE_MODEL_SAFETENSORS);
    tokio::fs::write(external_target_dir.join(FILE_CONFIG_JSON), CONFIG_JSON_BODY).await?;
    tokio::fs::write(&target_sentinel, SENTINEL_PAYLOAD).await?;

    let managed_link = base_dir.join("linked-pack");
    std::os::unix::fs::symlink(&external_target_dir, &managed_link)?;

    let mut catalogue = ModelCatalogue::new(&base_dir);
    catalogue.register_model(ModelEntry::new(
        "linked-pack",
        managed_link.clone(),
        ModelStatus::Ready,
        u64::try_from(SENTINEL_PAYLOAD.len())?,
        None,
    ));

    let pruned = catalogue.prune_model("linked-pack").await?;
    assert!(pruned.is_some());
    assert!(catalogue.get_model("linked-pack").is_none());
    let link_stat = tokio::fs::symlink_metadata(&managed_link).await;
    assert!(
        link_stat.is_err(),
        "managed symlink inside base_dir must be unlinked"
    );
    assert!(
        external_target_dir.is_dir(),
        "external symlink target directory must remain intact on disk"
    );
    assert_eq!(
        tokio::fs::read(&target_sentinel).await?,
        SENTINEL_PAYLOAD,
        "external symlink target files must remain intact on disk"
    );
    Ok(())
}

#[tokio::test]
async fn test_prune_model_deletes_managed_dir_gguf_sidecars_and_blocks_base_dir_and_traversal()
-> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let base_dir = temp.path().join("models");
    let managed_dir = base_dir.join("managed-safetensors");
    tokio::fs::create_dir_all(&managed_dir).await?;
    tokio::fs::write(managed_dir.join(FILE_CONFIG_JSON), CONFIG_JSON_BODY).await?;
    tokio::fs::write(managed_dir.join(FILE_MODEL_SAFETENSORS), b"weights").await?;

    let solo_gguf = base_dir.join("solo-q4.gguf");
    let solo_part = base_dir.join("solo-q4.gguf.part");
    let solo_part_meta = base_dir.join("solo-q4.gguf.part.meta");
    let solo_pad = base_dir.join("solo-q4.gguf.pad");
    let solo_verified = base_dir.join("solo-q4.gguf.flm_verified.json");
    let sibling_keep = base_dir.join("keep-q4.gguf");
    for file in [
        &solo_gguf,
        &solo_part,
        &solo_part_meta,
        &solo_pad,
        &solo_verified,
        &sibling_keep,
    ] {
        tokio::fs::write(file, b"GGUF\x03\x00\x00\x00payload").await?;
    }

    let mut catalogue = ModelCatalogue::new(&base_dir);
    let scanned = catalogue.scan().await?;
    assert!(scanned.iter().any(|e| e.id == "managed-safetensors"));
    assert!(scanned.iter().any(|e| e.id == "solo-q4"));

    // Managed directory strictly inside base_dir is deleted completely.
    let pruned_dir = catalogue.prune_model("managed-safetensors").await?;
    assert!(pruned_dir.is_some());
    assert!(!managed_dir.exists());

    // Single-file GGUF and all adjacent sidecars are removed while unrelated sibling survives.
    let pruned_gguf = catalogue.prune_model("solo-q4").await?;
    assert!(pruned_gguf.is_some());
    assert!(!solo_gguf.exists());
    assert!(!solo_part.exists());
    assert!(!solo_part_meta.exists());
    assert!(!solo_pad.exists());
    assert!(!solo_verified.exists());
    assert!(
        sibling_keep.is_file(),
        "unrelated sibling checkpoint must stay untouched"
    );

    // Base directory itself must NEVER be deleted.
    catalogue.register_model(ModelEntry::new(
        "base-self",
        base_dir.clone(),
        ModelStatus::Ready,
        128,
        None,
    ));
    let base_err = catalogue.prune_model("base-self").await;
    assert!(
        matches!(base_err, Err(ChatError::InvalidArgument { .. })),
        "pruning base_dir itself must fail loudly, got: {base_err:?}"
    );
    assert!(base_dir.is_dir(), "base_dir itself must survive");
    assert!(
        catalogue.get_model("base-self").is_some(),
        "failed disk prune must not desync in-memory catalogue"
    );

    // set_status must reject traversal IDs and '.' while preserving clean external absolute paths.
    catalogue.set_status("../escaped", ModelStatus::Ready, None);
    catalogue.set_status(".", ModelStatus::Ready, None);
    assert!(catalogue.get_model("../escaped").is_none());
    assert!(catalogue.get_model(".").is_none());

    let external_abs = temp.path().join("abs-external-model");
    let external_abs_str = external_abs.to_string_lossy().into_owned();
    catalogue.set_status(&external_abs_str, ModelStatus::Ready, None);
    let abs_entry = catalogue
        .get_model(&external_abs_str)
        .ok_or("clean absolute external path should remain registerable")?;
    assert_eq!(abs_entry.path, PathBuf::from(&external_abs_str));

    // Owner-qualified canonical alias lookup must map owner/repo <-> owner__repo without collapsing distinct owners.
    catalogue.register_model(ModelEntry::new(
        "ownerA__shared-name",
        base_dir.join("ownerA__shared-name"),
        ModelStatus::Ready,
        64,
        None,
    ));
    assert_eq!(
        catalogue
            .get_model("ownerA/shared-name")
            .map(|e| e.id.as_str()),
        Some("ownerA__shared-name")
    );
    assert!(
        catalogue.get_model("ownerB/shared-name").is_none(),
        "distinct owners must never collapse in get_model"
    );
    Ok(())
}

#[tokio::test]
async fn test_verify_sharded_index_complete_rejects_bare_config_json_and_accepts_weights()
-> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let bare_dir = temp.path().join("bare-config-only");
    tokio::fs::create_dir_all(&bare_dir).await?;
    tokio::fs::write(bare_dir.join(FILE_CONFIG_JSON), CONFIG_JSON_BODY).await?;

    let index_res = verify_sharded_index_complete(&bare_dir).await;
    assert!(
        index_res.is_err(),
        "bare config.json directory without weight files must fail verify_sharded_index_complete"
    );
    let full_res = verify_downloaded_model_complete(&bare_dir).await;
    assert!(
        full_res.is_err(),
        "bare config.json directory without weight files must fail verify_downloaded_model_complete"
    );

    let mut catalogue = ModelCatalogue::new(temp.path());
    let _scanned = catalogue.scan().await?;
    assert_eq!(
        catalogue.get_status("bare-config-only"),
        ModelStatus::Failed,
        "bare config.json directory must never be marked Ready"
    );

    // Adding an empty or populated model.safetensors makes the checkpoint complete.
    let weights_path = bare_dir.join(FILE_MODEL_SAFETENSORS);
    tokio::fs::write(&weights_path, b"").await?;
    assert!(
        verify_sharded_index_complete(&bare_dir).await.is_ok(),
        "config.json + model.safetensors must satisfy verify_sharded_index_complete"
    );

    // Empty weight_map in model.safetensors.index.json must fail loudly.
    let empty_index_dir = temp.path().join("empty-index-dir");
    tokio::fs::create_dir_all(&empty_index_dir).await?;
    tokio::fs::write(empty_index_dir.join(FILE_CONFIG_JSON), CONFIG_JSON_BODY).await?;
    tokio::fs::write(
        empty_index_dir.join(FILE_SAFETENSORS_INDEX),
        br#"{"weight_map":{}}"#,
    )
    .await?;
    assert!(
        verify_sharded_index_complete(&empty_index_dir)
            .await
            .is_err(),
        "empty weight_map must fail verify_sharded_index_complete"
    );
    Ok(())
}

#[tokio::test]
async fn test_apply_scanned_entries_prunes_vanished_ready_preserves_downloading_and_external()
-> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let base_dir = temp.path().join("models");
    let external_dir = temp.path().join("external").join("ext-ready");
    tokio::fs::create_dir_all(&base_dir).await?;
    tokio::fs::create_dir_all(&external_dir).await?;

    let mut catalogue = ModelCatalogue::new(&base_dir);
    catalogue.register_model(ModelEntry::new(
        "vanished-ready",
        base_dir.join("vanished-ready"),
        ModelStatus::Ready,
        2048,
        None,
    ));
    catalogue.register_model(ModelEntry::new(
        "active-downloading",
        base_dir.join("active-downloading"),
        ModelStatus::Downloading,
        512,
        None,
    ));
    catalogue.register_model(ModelEntry::new(
        "active-repacking",
        base_dir.join("active-repacking"),
        ModelStatus::Repacking,
        512,
        None,
    ));
    catalogue.register_model(ModelEntry::new(
        "ext-ready",
        external_dir,
        ModelStatus::Ready,
        4096,
        None,
    ));
    catalogue.set_status("synthetic-ready", ModelStatus::Ready, None);

    let expected_gen = catalogue.mutation_gen();
    let applied = catalogue.apply_scanned_entries_if_gen_matches(expected_gen, &[]);
    assert!(applied, "matching mutation_gen must apply scan results");

    assert!(
        catalogue.get_model("vanished-ready").is_none(),
        "vanished disk-backed managed Ready entry inside base_dir must be pruned"
    );
    assert_eq!(
        catalogue.get_status("active-downloading"),
        ModelStatus::Downloading,
        "active Downloading entry must be preserved"
    );
    assert_eq!(
        catalogue.get_status("active-repacking"),
        ModelStatus::Repacking,
        "active Repacking entry must be preserved"
    );
    assert_eq!(
        catalogue.get_status("ext-ready"),
        ModelStatus::Ready,
        "external Ready entry outside base_dir must be preserved"
    );
    assert_eq!(
        catalogue.get_status("synthetic-ready"),
        ModelStatus::Ready,
        "synthetic status-only entry must be preserved"
    );
    Ok(())
}

#[tokio::test]
async fn test_chat_app_delete_model_clears_tiers_presets_router_and_storage_guard()
-> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let store_dir = temp.path().join("store");
    let models_dir = temp.path().join("models");
    let demo_dir = models_dir.join("demo-local-model");
    let active_dir = models_dir.join("active-mounted-model");
    tokio::fs::create_dir_all(&demo_dir).await?;
    tokio::fs::create_dir_all(&active_dir).await?;
    for dir in [&demo_dir, &active_dir] {
        tokio::fs::write(dir.join(FILE_CONFIG_JSON), CONFIG_JSON_BODY).await?;
        tokio::fs::write(dir.join(FILE_MODEL_SAFETENSORS), b"weights-payload").await?;
    }

    let cfg = ChatConfig::new(&store_dir)
        .with_workdir(temp.path().join("ws"))
        .with_models_dir(&models_dir);
    let demo_backend: Arc<dyn InferenceBackend> =
        Arc::new(NamedMockLocalBackend::new("demo-local-model"));
    let active_backend: Arc<dyn InferenceBackend> =
        Arc::new(NamedMockLocalBackend::new("active-mounted-model"));
    let app = ChatApp::open(cfg, Arc::clone(&demo_backend)).await?;
    app.register_local_model_backend("demo-local-model", Arc::clone(&demo_backend));
    app.register_local_model_backend("active-mounted-model", Arc::clone(&active_backend));

    let _roster = app
        .assign_active_tier_model(ModelTierSlot::Small, Some("demo-local-model".to_owned()))
        .await?;
    {
        let mut presets = app.presets().write().await;
        if let Some(assistant) = presets.get_mut(&PresetId::assistant()) {
            assistant.model = Some("demo-local-model".to_owned());
            assistant.advisor_model = Some(ModelRef::new(PROVIDER_LOCAL, "demo-local-model"));
        }
    }

    assert_eq!(
        app.model_status("demo-local-model").await,
        ModelStatus::Ready
    );
    app.delete_model("demo-local-model").await?;

    assert!(
        !demo_dir.exists(),
        "deleted model directory must be removed"
    );
    assert_eq!(
        app.model_status("demo-local-model").await,
        ModelStatus::Failed,
        "deleted model must no longer report Ready"
    );
    assert!(
        app.config_snapshot()
            .model_tiers
            .active
            .get(ModelTierSlot::Small)
            .is_none(),
        "matching active tier slot must be cleared on delete_model"
    );
    assert!(
        app.inner()
            .backend_router
            .registered_backend_for_model("demo-local-model")
            .is_none(),
        "deleted model must be evicted from backend_router"
    );
    let assistant = app
        .presets()
        .read()
        .await
        .get(&PresetId::assistant())
        .cloned()
        .ok_or("assistant preset missing")?;
    assert!(assistant.model.is_none(), "preset.model must be cleared");
    assert!(
        assistant.advisor_model.is_none(),
        "preset.advisor_model must be cleared"
    );

    // Switch active backend to `active-mounted-model` and verify storage cleanup refuses to delete it.
    app.switch_backend(BackendTarget::Local(active_backend))?;
    let receipt = app
        .clean_storage_items(StorageCleanupRequest {
            item_ids: vec![
                "model:active-mounted-model/model.safetensors".to_owned(),
                "model:active-mounted-model".to_owned(),
            ],
            compress_trajectories_instead_of_delete: false,
            bulk_older_than_days: None,
            bulk_min_size_bytes: 0,
            bulk_categories: Vec::new(),
            prune_orphaned_blobs: false,
            compact_databases: false,
        })
        .await?;
    assert_eq!(
        receipt.deleted_models, 0,
        "storage cleanup must refuse to delete the currently active mounted model"
    );
    assert!(
        active_dir.join(FILE_MODEL_SAFETENSORS).is_file(),
        "active model weights must remain intact after refused storage cleanup"
    );
    Ok(())
}

#[tokio::test]
async fn test_delete_external_and_nested_owner_model_preserves_unrelated_base_partials_and_router()
-> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let store_dir = temp.path().join("store");
    let models_dir = temp.path().join("models");
    let external_dir = temp.path().join("external");
    let nested_dir = models_dir.join("orgA");
    tokio::fs::create_dir_all(&models_dir).await?;
    tokio::fs::create_dir_all(&external_dir).await?;
    tokio::fs::create_dir_all(&nested_dir).await?;

    let ext_gguf = external_dir.join("shared.gguf");
    let nested_gguf = nested_dir.join("shared.gguf");
    let unrelated_part = models_dir.join("shared.gguf.part");
    tokio::fs::write(&ext_gguf, b"ext").await?;
    tokio::fs::write(&nested_gguf, b"nested").await?;
    tokio::fs::write(&unrelated_part, b"keep-part").await?;

    let cfg = ChatConfig::new(&store_dir)
        .with_workdir(temp.path().join("ws"))
        .with_models_dir(&models_dir);
    let unrelated_backend: Arc<dyn InferenceBackend> =
        Arc::new(NamedMockLocalBackend::new("shared"));
    let app = ChatApp::open(cfg, Arc::clone(&unrelated_backend)).await?;
    app.register_local_model_backend("shared", Arc::clone(&unrelated_backend));
    {
        let mut cat = app.catalogue().write().await;
        cat.register_model(ModelEntry::new(
            "ext-shared",
            ext_gguf.clone(),
            ModelStatus::Ready,
            3,
            None,
        ));
        cat.register_model(ModelEntry::new(
            "orgA/shared",
            nested_gguf.clone(),
            ModelStatus::Ready,
            6,
            None,
        ));
    }

    app.delete_model("ext-shared").await?;
    assert!(ext_gguf.is_file(), "external gguf must stay untouched");
    assert!(
        unrelated_part.is_file(),
        "deleting external entry must not delete unrelated base_dir .part"
    );
    assert!(
        app.inner()
            .backend_router
            .registered_backend_for_model("shared")
            .is_some()
    );

    app.delete_model("orgA/shared").await?;
    assert!(
        !nested_gguf.exists(),
        "managed nested gguf should be deleted"
    );
    assert!(
        unrelated_part.is_file(),
        "deleting owner-qualified nested entry must not delete unrelated base_dir .part"
    );
    assert!(
        app.inner()
            .backend_router
            .registered_backend_for_model("shared")
            .is_some()
    );
    Ok(())
}
