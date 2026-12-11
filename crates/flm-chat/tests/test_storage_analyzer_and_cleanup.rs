// verification-level: V5
//! Integration tests for storage breakdown analyzer and selective cleanup.
#![cfg(test)]

use std::sync::Arc;

use flm_chat::{
    ChatApp, ChatConfig, MockBackend, StorageCleanupRequest, StorageQueryFilter,
    StorageResourceCategory, StorageSortField, types::PresetId,
};

#[tokio::test]
async fn test_storage_analyzer_breakdown_and_selective_cleanup()
-> Result<(), Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let store_dir = temp.path().join("store");
    let workspace_dir = temp.path().join("workspace");
    let models_dir = temp.path().join("models");
    std::fs::create_dir_all(&store_dir)?;
    std::fs::create_dir_all(&workspace_dir)?;
    std::fs::create_dir_all(&models_dir)?;

    // 1. Seed a large workspace file and a smaller workspace file
    let large_file_path = workspace_dir.join("dataset_dump.bin");
    std::fs::write(&large_file_path, vec![b'A'; 64 * 1024])?;
    let small_file_path = workspace_dir.join("notes.md");
    std::fs::write(&small_file_path, b"# Project Notes\nHello world\n")?;

    // 2. Seed a local model weight file and an incomplete .part + .part.meta download
    let model_file_path = models_dir.join("qwen2.5-0.5b.gguf");
    std::fs::write(&model_file_path, vec![b'M'; 128 * 1024])?;
    let partial_dir = models_dir.join("qwen3-4b");
    std::fs::create_dir_all(&partial_dir)?;
    let part_file_path = partial_dir.join("model.safetensors.part");
    let part_meta_path = partial_dir.join("model.safetensors.part.meta");
    std::fs::write(&part_file_path, vec![b'P'; 32 * 1024])?;
    std::fs::write(&part_meta_path, br#"{"committed_bytes":32768}"#)?;

    let cfg = ChatConfig::new(&store_dir)
        .with_workdir(&workspace_dir)
        .with_models_dir(&models_dir);

    let app = ChatApp::open(cfg, Arc::new(MockBackend::new(vec!["ok".to_owned()], 4096))).await?;

    // 3. Seed an orphaned media attachment in AttachmentStore
    let orphan_rec = app
        .attachments()
        .store(
            "orphan.png",
            b"orphan-image-payload-bytes-1234567890"
                .repeat(256)
                .as_slice(),
            Some("image/png"),
        )
        .await?;

    // 4. Seed a conversation trajectory
    let conv_id = app.create(PresetId::assistant()).await?;

    // 5. Inspect full storage breakdown
    let report = app
        .inspect_storage_breakdown(&StorageQueryFilter {
            category: None,
            min_size_bytes: 0,
            older_than_days: None,
            only_reclaimable_or_orphaned: false,
            search_query: String::new(),
            sort_by: StorageSortField::SizeDesc,
        })
        .await?;

    assert!(report.workspace_files_bytes >= 64 * 1024);
    assert!(report.models_bytes >= 128 * 1024);
    assert!(report.media_attachments_bytes >= orphan_rec.size_bytes);
    assert!(report.orphaned_attachments_bytes >= orphan_rec.size_bytes);
    assert!(
        report
            .items
            .iter()
            .any(|i| i.category == StorageResourceCategory::Trajectory)
    );
    assert!(
        report
            .items
            .iter()
            .any(|i| i.category == StorageResourceCategory::WorkspaceFile
                && i.title == "dataset_dump.bin")
    );
    assert!(
        report
            .items
            .iter()
            .any(|i| i.category == StorageResourceCategory::MediaAttachment && i.is_orphaned)
    );
    assert!(
        report
            .items
            .iter()
            .any(|i| i.category == StorageResourceCategory::ModelCache
                && i.title == "qwen2.5-0.5b.gguf"
                && !i.is_orphaned)
    );
    let part_entry = report
        .items
        .iter()
        .find(|i| i.title == "model.safetensors.part")
        .ok_or("missing model.safetensors.part in storage breakdown")?;
    assert_eq!(part_entry.category, StorageResourceCategory::ModelCache);
    assert!(
        part_entry.is_orphaned,
        ".part file must be flagged as orphaned"
    );
    assert!(part_entry.can_delete);
    assert_eq!(part_entry.size_bytes, 32 * 1024);
    assert_eq!(part_entry.reclaimable_bytes, 32 * 1024);
    assert!(
        part_entry
            .subtitle_or_path
            .contains("partial download (.part)")
    );

    // 6. Clean orphaned media blobs + orphaned .part files + delete the large workspace file + compact DB
    let large_item_id = report
        .items
        .iter()
        .find(|i| i.title == "dataset_dump.bin")
        .map(|i| i.id.clone())
        .ok_or("missing dataset_dump.bin item")?;

    let receipt = app
        .clean_storage_items(StorageCleanupRequest {
            item_ids: vec![large_item_id, format!("traj:{conv_id}")],
            compress_trajectories_instead_of_delete: true,
            bulk_older_than_days: None,
            bulk_min_size_bytes: 0,
            bulk_categories: Vec::new(),
            prune_orphaned_blobs: true,
            compact_databases: true,
        })
        .await?;

    assert!(receipt.deleted_files >= 1);
    assert!(receipt.deleted_blobs >= 1);
    assert!(receipt.deleted_models >= 1);
    assert!(
        !large_file_path.exists(),
        "Large workspace file should be removed"
    );
    assert!(
        !part_file_path.exists(),
        "Orphaned .part file should be removed when pruning orphans"
    );
    assert!(
        !part_meta_path.exists(),
        "Orphaned .part.meta sidecar should be removed alongside .part file"
    );
    assert!(
        model_file_path.exists(),
        "Verified non-orphan model weight file must remain untouched"
    );
    assert!(
        small_file_path.exists(),
        "Small workspace file should remain untouched"
    );

    Ok(())
}
