// verification-level: V5
//! Tests for OPFS reload survival
#![cfg(test)]
#![cfg(not(target_arch = "wasm32"))]

use flm_web::{
    download::{DownloadManager, DownloadOptions},
    manifest::{ModelArtefact, ModelManifest, VerifiedManifest, VerifiedManifestExt},
    opfs_handle::{clear_mock_files, open_opfs_file},
    probe::{CapabilityProbe, ProbeOptions, WebGpuCapabilityStatus},
    quota::StorageQuotaManager,
};
use futures::executor::block_on;
use sha2::{Digest, Sha256};

fn generate_shard(content: &[u8]) -> (Vec<u8>, String) {
    let mut hasher = Sha256::new();
    hasher.update(content);
    let sha256 = hex::encode(hasher.finalize());
    (content.to_vec(), sha256)
}

#[tokio::test]
async fn test_opfs_reload_survival() {
    clear_mock_files();

    // 1. Generate multi-shard safetensors checkpoint and configs (< 1 MB total)
    let (config_data, config_sha256) = generate_shard(b"{\"model_type\": \"test-model\"}");
    let (index_data, index_sha256) =
        generate_shard(b"{\"weight_map\": {\"embed\": \"shard-00001.safetensors\"}}");
    let (shard_data, shard_sha256) = generate_shard(b"safetensors_dummy_bytes___0001");

    let a1 = ModelArtefact::new(
        "config.json",
        config_data.len() as u64,
        config_sha256.clone(),
    );
    let a2 = ModelArtefact::new(
        "model.safetensors.index.json",
        index_data.len() as u64,
        index_sha256.clone(),
    );
    let a3 = ModelArtefact::new(
        "shard-00001.safetensors",
        shard_data.len() as u64,
        shard_sha256.clone(),
    );

    let manifest = ModelManifest::new(
        "test_model",
        "q4_k_s",
        vec![a1.clone(), a2.clone(), a3.clone()],
    );
    let base_url = "https://example.com/test_model";

    // Phase 1: Stream/write shards to OPFS storage backend
    let manager = DownloadManager::new();

    // Stream config
    let h1 = open_opfs_file("config.json", true).await.unwrap();
    manager
        .stream_chunks(
            "config.json",
            a1.size_bytes,
            &a1.sha256,
            &h1,
            &[&config_data],
            |prog| {
                drop(prog);
            },
        )
        .unwrap();

    // Stream index
    let h2 = open_opfs_file("model.safetensors.index.json", true)
        .await
        .unwrap();
    manager
        .stream_chunks(
            "model.safetensors.index.json",
            a2.size_bytes,
            &a2.sha256,
            &h2,
            &[&index_data],
            |prog| {
                drop(prog);
            },
        )
        .unwrap();

    // Stream shard
    let h3 = open_opfs_file("shard-00001.safetensors", true)
        .await
        .unwrap();
    manager
        .stream_chunks(
            "shard-00001.safetensors",
            a3.size_bytes,
            &a3.sha256,
            &h3,
            &[&shard_data],
            |prog| {
                drop(prog);
            },
        )
        .unwrap();

    // Write verification manifest
    let mut vm = VerifiedManifest::new();
    vm.add_verified(a1.clone());
    vm.add_verified(a2.clone());
    vm.add_verified(a3.clone());

    let vm_json = vm.to_json_string().unwrap();
    let hv = open_opfs_file(VerifiedManifest::FILE_NAME, true)
        .await
        .unwrap();
    hv.truncate(0).unwrap();
    hv.write_at(0, vm_json.as_bytes()).unwrap();

    // Verify Phase 1 mock files were written natively
    let probe = CapabilityProbe::with_quota_manager(StorageQuotaManager::new());

    // Phase 2: Simulated browser reload
    // Manager dropped, probe re-run on unchanged mock files
    let status = probe
        .run_probe(&ProbeOptions {
            model_name: Some("test_model".to_owned()),
            manifest: Some(manifest.clone()),
            required_bytes: manifest.total_bytes,
            ..Default::default()
        })
        .await;

    if status == WebGpuCapabilityStatus::Supported {
        // Ok
    } else {
        panic!("Capabilities not supported on reload, expected Supported: {status:?}");
    }

    // In native, download_manifest fails immediately because `direct HTTP fetch` is wasm32 only,
    // BUT since it detects it's verified AND size matches, it SKIPS network fetch and yields Ready!
    let mut ready_counts = 0;
    let options = DownloadOptions::new(base_url);

    manager
        .download_manifest_with_options(
            &options,
            &manifest,
            |path| Ok(block_on(open_opfs_file(path, true)).unwrap()),
            |prog| {
                if let flm_web::download::DownloadProgress::Ready { .. } = prog {
                    ready_counts += 1;
                }
                if let flm_web::download::DownloadProgress::Downloading { .. } = prog {
                    panic!("Should not download network bytes on reload");
                }
            },
        )
        .await
        .expect("Phase 2 fallback download_manifest check failed");

    assert_eq!(
        ready_counts, 3,
        "Expected exactly 3 ready files without networking"
    );
}

#[tokio::test]
async fn test_worker_host_config_snapshot_and_apply_key_values_survives_reload() {
    use std::sync::Arc;

    use flm_web::{OpfsConfigStore, WorkerHost, WorkerRequest, WorkerResponse};

    clear_mock_files();

    let store = OpfsConfigStore::new_mock(Some("schema_version = 1\n")).expect("mock store");
    let engine = Arc::new(
        flm_config::HotReloadConfigEngine::new(flm_config::ConfigLoader::with_store(Arc::new(
            store,
        )))
        .expect("hot reload engine"),
    );
    let mut host = WorkerHost::new().with_config_engine(engine);

    let mut responses = Vec::new();
    host.handle_request(
        WorkerRequest::ConfigApplyKeyValues {
            request_id: 101,
            entries: vec![
                (
                    "shell.use_internal_shell".to_owned(),
                    serde_json::json!(true),
                ),
                ("sampling.temperature".to_owned(), serde_json::json!(0.25)),
                (
                    "routing.allowed_models".to_owned(),
                    serde_json::json!(["gemma-4-9b", "qwen3-8b"]),
                ),
            ],
        },
        |resp| responses.push(resp),
    )
    .await
    .expect("ConfigApplyKeyValues must succeed");

    assert_eq!(responses.len(), 1);
    match &responses[0] {
        WorkerResponse::ConfigSnapshotReady {
            request_id,
            toml_text,
            persisted_path,
            config,
            ..
        } => {
            assert_eq!(*request_id, 101);
            assert_eq!(persisted_path, "opfs://config/agent.toml");
            assert!(config.shell.use_internal_shell);
            assert!((config.sampling.temperature.get() - 0.25).abs() < 1e-6);
            assert_eq!(
                config.routing.allowed_models,
                vec!["gemma-4-9b".to_owned(), "qwen3-8b".to_owned()]
            );
            assert!(toml_text.contains("use_internal_shell = true"));
            assert!(config.tools.enabled_tools.len() >= 24);
            assert!(config.tools.enabled_tools.contains_key("find_files"));
            assert!(config.tools.enabled_tools.contains_key("fs_stat"));
            assert!(config.tools.enabled_tools.contains_key("fs_copy"));
            assert!(config.tools.enabled_tools.contains_key("vcs_status"));
            assert!(config.tools.enabled_tools.contains_key("discover_tools"));
        }
        other => panic!("expected ConfigSnapshotReady, got {other:?}"),
    }

    // Simulate page reload by opening a fresh OpfsConfigStore reading the persisted OPFS handle
    let reloaded_store = OpfsConfigStore::open().await.expect("reopen OPFS store");
    let reloaded_engine = Arc::new(
        flm_config::HotReloadConfigEngine::new(flm_config::ConfigLoader::with_store(Arc::new(
            reloaded_store,
        )))
        .expect("reloaded hot reload engine"),
    );
    let mut reloaded_host = WorkerHost::new().with_config_engine(reloaded_engine);
    let mut reload_responses = Vec::new();
    reloaded_host
        .handle_request(WorkerRequest::ConfigSnapshot { request_id: 202 }, |resp| {
            reload_responses.push(resp);
        })
        .await
        .expect("ConfigSnapshot on reload must succeed");

    assert_eq!(reload_responses.len(), 1);
    match &reload_responses[0] {
        WorkerResponse::ConfigSnapshotReady {
            request_id, config, ..
        } => {
            assert_eq!(*request_id, 202);
            assert!(config.shell.use_internal_shell);
            assert!((config.sampling.temperature.get() - 0.25).abs() < 1e-6);
            assert_eq!(
                config.routing.allowed_models,
                vec!["gemma-4-9b".to_owned(), "qwen3-8b".to_owned()]
            );
        }
        other => panic!("expected ConfigSnapshotReady after reload, got {other:?}"),
    }
}
