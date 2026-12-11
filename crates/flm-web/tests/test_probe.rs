// verification-level: V5
//! Integration tests for [`CapabilityProbe`] and probe negatives.
#![cfg(test)]
#![cfg(not(target_arch = "wasm32"))]

use flm_web::{
    BrowserModelVerdict, CapabilityProbe, ModelArtefact, ModelManifest, PersistenceStatus,
    ProbeOptions, StorageQuotaInfo, StorageQuotaManager, VerifiedManifestExt,
    WebGpuCapabilityStatus, register_mock_file,
};

const fn dummy_sha256() -> &'static str {
    // FIXTURE-DIGEST: legitimate test vector
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
}

#[tokio::test]
async fn test_capability_probe_supported() {
    let quota_info = StorageQuotaInfo::new(10 * 1024 * 1024 * 1024, 1024 * 1024 * 1024);
    let manager = StorageQuotaManager::new()
        .with_mock_quota(quota_info)
        .with_mock_persistence(PersistenceStatus::Granted);

    let probe = CapabilityProbe::with_quota_manager(manager);
    let options = ProbeOptions::default();

    let status = probe.run_probe(&options).await;
    assert_eq!(status, WebGpuCapabilityStatus::Supported);
    assert!(status.is_supported());
    assert_eq!(status.as_str(), "supported");
    assert_eq!(status.fallback_backend(), "remote");
}

#[tokio::test]
async fn test_capability_probe_missing_webgpu() {
    let quota_info = StorageQuotaInfo::new(10 * 1024 * 1024 * 1024, 1024 * 1024 * 1024);
    let manager = StorageQuotaManager::new()
        .with_mock_quota(quota_info)
        .with_mock_persistence(PersistenceStatus::Granted);

    let probe = CapabilityProbe::with_quota_manager(manager).with_mock_missing_gpu();
    let options = ProbeOptions::default();

    let status = probe.run_probe(&options).await;
    assert_eq!(status, WebGpuCapabilityStatus::MissingWebGpu);
    assert!(!status.is_supported());
    assert_eq!(status.as_str(), "missing_webgpu");
    assert_eq!(status.fallback_backend(), "remote");
}

#[tokio::test]
async fn test_capability_probe_persistence_refused() {
    let quota_info = StorageQuotaInfo::new(10 * 1024 * 1024 * 1024, 1024 * 1024 * 1024);
    let manager = StorageQuotaManager::new()
        .with_mock_quota(quota_info)
        .with_mock_persistence(PersistenceStatus::Refused);

    let probe = CapabilityProbe::with_quota_manager(manager);
    let options = ProbeOptions::default();

    let status = probe.run_probe(&options).await;
    assert_eq!(status, WebGpuCapabilityStatus::PersistenceRefused);
    assert!(!status.is_supported());
    assert_eq!(status.as_str(), "persistence_refused");
    assert_eq!(status.fallback_backend(), "remote");
}

#[tokio::test]
async fn test_capability_probe_quota_refused() {
    // 512 MB available, but 1024 MB required
    let required_bytes = 1024 * 1024 * 1024;
    let quota_info = StorageQuotaInfo::new(1024 * 1024 * 1024, 512 * 1024 * 1024);
    let manager = StorageQuotaManager::new()
        .with_mock_quota(quota_info)
        .with_mock_persistence(PersistenceStatus::Granted);

    let probe = CapabilityProbe::with_quota_manager(manager);
    let options = ProbeOptions::with_required_bytes(required_bytes);

    let status = probe.run_probe(&options).await;
    assert_eq!(
        status,
        WebGpuCapabilityStatus::QuotaRefused {
            required_bytes,
            available_bytes: 512 * 1024 * 1024,
        }
    );
    assert!(!status.is_supported());
    assert_eq!(status.as_str(), "quota_refused");
    assert_eq!(status.fallback_backend(), "remote");
}

#[tokio::test]
async fn test_capability_probe_model_missing_when_absent_from_opfs() {
    let quota_info = StorageQuotaInfo::new(10 * 1024 * 1024 * 1024, 1024 * 1024 * 1024);
    let manager = StorageQuotaManager::new()
        .with_mock_quota(quota_info)
        .with_mock_persistence(PersistenceStatus::Granted);

    let probe = CapabilityProbe::with_quota_manager(manager);
    let artefact = ModelArtefact::new(
        "weights_probe_absent_uniq.safetensors",
        1000,
        dummy_sha256(),
    );
    let manifest = ModelManifest::new("flm-probe-absent-uniq", "q4_k_s", vec![artefact]);
    let options = ProbeOptions::from_manifest(manifest);

    let status = probe.run_probe(&options).await;
    assert_eq!(
        status,
        WebGpuCapabilityStatus::ModelMissing {
            model_name: "flm-probe-absent-uniq".to_owned()
        }
    );
    assert!(!status.is_supported());
    assert_eq!(status.as_str(), "model_missing");
    assert_eq!(status.fallback_backend(), "remote");
}

#[tokio::test]
async fn test_capability_probe_model_missing_when_size_mismatch() {
    // Register file with wrong size (50 bytes vs 100 bytes expected)
    register_mock_file("shards/part_size_mismatch_uniq.safetensors", vec![0u8; 50]);

    let quota_info = StorageQuotaInfo::new(10 * 1024 * 1024 * 1024, 1024 * 1024 * 1024);
    let manager = StorageQuotaManager::new()
        .with_mock_quota(quota_info)
        .with_mock_persistence(PersistenceStatus::Granted);

    let probe = CapabilityProbe::with_quota_manager(manager);
    let artefact = ModelArtefact::new(
        "shards/part_size_mismatch_uniq.safetensors",
        100,
        dummy_sha256(),
    );
    let manifest = ModelManifest::new("flm-probe-sharded-mismatch", "q4_k_s", vec![artefact]);
    let options = ProbeOptions::from_manifest(manifest);

    let status = probe.run_probe(&options).await;
    assert_eq!(
        status,
        WebGpuCapabilityStatus::ModelMissing {
            model_name: "flm-probe-sharded-mismatch".to_owned()
        }
    );
    assert!(!status.is_supported());
}

#[tokio::test]
async fn test_capability_probe_cached_model_requires_zero_missing_bytes() {
    // Register complete file on disk
    register_mock_file("model_cached_zero_bytes_uniq.safetensors", vec![0u8; 200]);

    // Zero available quota remaining
    let quota_info = StorageQuotaInfo::new(1000, 1000);
    let manager = StorageQuotaManager::new()
        .with_mock_quota(quota_info)
        .with_mock_persistence(PersistenceStatus::Granted);

    let probe = CapabilityProbe::with_quota_manager(manager);
    let artefact = ModelArtefact::new(
        "model_cached_zero_bytes_uniq.safetensors",
        200,
        dummy_sha256(),
    );
    let manifest = ModelManifest::new("flm-cached-uniq", "q4_k_s", vec![artefact.clone()]);

    // Register verified manifest too
    let mut vm = flm_web::manifest::VerifiedManifest::new();
    vm.add_verified(artefact);
    register_mock_file(
        flm_web::manifest::VerifiedManifest::FILE_NAME,
        vm.to_json_string().unwrap().into_bytes(),
    );

    let options = ProbeOptions::from_manifest(manifest);

    // Because the model is fully present in OPFS, missing_bytes is 0, so 0 quota is demanded
    let status = probe.run_probe(&options).await;
    assert_eq!(status, WebGpuCapabilityStatus::Supported);
    assert!(status.is_supported());
}

#[tokio::test]
async fn test_capability_probe_insufficient_storage_buffers() {
    let quota_info = StorageQuotaInfo::new(10 * 1024 * 1024 * 1024, 1024 * 1024 * 1024);
    let manager = StorageQuotaManager::new()
        .with_mock_quota(quota_info)
        .with_mock_persistence(PersistenceStatus::Granted);

    let mut limits = wgpu::Limits::downlevel_defaults();
    limits.max_storage_buffers_per_shader_stage = 8;
    limits.max_storage_buffer_binding_size = 128 * 1024 * 1024;
    limits.max_buffer_size = 128 * 1024 * 1024;
    limits.max_compute_invocations_per_workgroup = 256;
    limits.max_compute_workgroup_storage_size = 16_384;

    let probe = CapabilityProbe::with_quota_manager(manager).with_mock_limits(limits);
    let options = ProbeOptions {
        required_storage_buffers: 9, // WebGPU floor is 8
        ..ProbeOptions::default()
    };

    let status = probe.run_probe(&options).await;
    assert!(
        matches!(status, WebGpuCapabilityStatus::InsufficientLimits { ref reason } if reason.contains("max_storage_buffers_per_shader_stage")),
        "Expected InsufficientLimits, got {status:?}"
    );
}

#[tokio::test]
async fn test_capability_probe_insufficient_workgroup_invocations() {
    let quota_info = StorageQuotaInfo::new(10 * 1024 * 1024 * 1024, 1024 * 1024 * 1024);
    let manager = StorageQuotaManager::new()
        .with_mock_quota(quota_info)
        .with_mock_persistence(PersistenceStatus::Granted);

    let mut limits = wgpu::Limits::downlevel_defaults();
    limits.max_storage_buffers_per_shader_stage = 8;
    limits.max_storage_buffer_binding_size = 128 * 1024 * 1024;
    limits.max_buffer_size = 128 * 1024 * 1024;
    limits.max_compute_invocations_per_workgroup = 256;
    limits.max_compute_workgroup_storage_size = 16_384;

    let probe = CapabilityProbe::with_quota_manager(manager).with_mock_limits(limits);
    let options = ProbeOptions {
        required_workgroup_invocations: 512, // WebGPU floor is 256
        ..ProbeOptions::default()
    };

    let status = probe.run_probe(&options).await;
    assert!(
        matches!(status, WebGpuCapabilityStatus::InsufficientLimits { ref reason } if reason.contains("max_compute_invocations_per_workgroup")),
        "Expected InsufficientLimits, got {status:?}"
    );
}

#[tokio::test]
async fn test_capability_probe_adapter_limit_floor_check() {
    let quota_info = StorageQuotaInfo::new(10 * 1024 * 1024 * 1024, 1024 * 1024 * 1024);
    let manager = StorageQuotaManager::new()
        .with_mock_quota(quota_info)
        .with_mock_persistence(PersistenceStatus::Granted);

    // Provide mock limits below required floor (max_buffer_size = 1 MB, floor is 128 MB)
    let mut deficient_limits = wgpu::Limits::downlevel_defaults();
    deficient_limits.max_storage_buffers_per_shader_stage = 8;
    deficient_limits.max_storage_buffer_binding_size = 128 * 1024 * 1024;
    deficient_limits.max_buffer_size = 1024 * 1024;
    deficient_limits.max_compute_invocations_per_workgroup = 256;
    deficient_limits.max_compute_workgroup_storage_size = 16_384;

    let probe = CapabilityProbe::with_quota_manager(manager).with_mock_limits(deficient_limits);
    let options = ProbeOptions::default();

    let status = probe.run_probe(&options).await;
    assert!(
        matches!(status, WebGpuCapabilityStatus::InsufficientLimits { ref reason } if reason.contains("max_buffer_size")),
        "Expected InsufficientLimits for max_buffer_size deficit, got {status:?}"
    );
}

#[tokio::test]
async fn test_capability_probe_for_model_missing() {
    let quota_info = StorageQuotaInfo::new(10 * 1024 * 1024 * 1024, 1024 * 1024 * 1024);
    let manager = StorageQuotaManager::new()
        .with_mock_quota(quota_info)
        .with_mock_persistence(PersistenceStatus::Granted);

    let probe = CapabilityProbe::with_quota_manager(manager);
    let options = ProbeOptions::for_model("flm-probe-missing-model-uniq");

    let status = probe.run_probe(&options).await;
    assert_eq!(
        status,
        WebGpuCapabilityStatus::ModelMissing {
            model_name: "flm-probe-missing-model-uniq".to_owned()
        }
    );
    assert!(!status.is_supported());
    assert_eq!(status.as_str(), "model_missing");
    assert_eq!(status.fallback_backend(), "remote");
}

#[tokio::test]
async fn test_capability_probe_for_model_present() {
    register_mock_file("flm-probe-present-model-uniq", vec![1u8; 1024]);
    let quota_info = StorageQuotaInfo::new(10 * 1024 * 1024 * 1024, 1024 * 1024 * 1024);
    let manager = StorageQuotaManager::new()
        .with_mock_quota(quota_info)
        .with_mock_persistence(PersistenceStatus::Granted);

    let probe = CapabilityProbe::with_quota_manager(manager);
    let options = ProbeOptions::for_model("flm-probe-present-model-uniq");

    let status = probe.run_probe(&options).await;
    assert_eq!(status, WebGpuCapabilityStatus::Supported);
    assert!(status.is_supported());
}

#[tokio::test]
async fn test_evaluate_verdict_runnable() {
    let quota_info = StorageQuotaInfo::new(10 * 1024 * 1024 * 1024, 1024 * 1024 * 1024);
    let manager = StorageQuotaManager::new()
        .with_mock_quota(quota_info)
        .with_mock_persistence(PersistenceStatus::Granted);

    let mut limits = wgpu::Limits::downlevel_defaults();
    limits.max_storage_buffers_per_shader_stage = 8;
    limits.max_storage_buffer_binding_size = 128 * 1024 * 1024;
    limits.max_buffer_size = 256 * 1024 * 1024;
    limits.max_compute_invocations_per_workgroup = 256;
    limits.max_compute_workgroup_storage_size = 16_384;

    let probe = CapabilityProbe::with_quota_manager(manager).with_mock_limits(limits);
    let options = ProbeOptions::for_model("edge0-8b");

    let verdict = probe.evaluate_verdict(&options, None).await;
    assert_eq!(verdict, BrowserModelVerdict::Runnable);
    assert!(verdict.is_runnable());
}

#[tokio::test]
async fn test_evaluate_verdict_forcing_low_binding_limit_yields_exceeds_binding_limit() {
    let quota_info = StorageQuotaInfo::new(10 * 1024 * 1024 * 1024, 1024 * 1024 * 1024);
    let manager = StorageQuotaManager::new()
        .with_mock_quota(quota_info)
        .with_mock_persistence(PersistenceStatus::Granted);

    let mut deficient_limits = wgpu::Limits::downlevel_defaults();
    deficient_limits.max_storage_buffers_per_shader_stage = 8;
    deficient_limits.max_storage_buffer_binding_size = 64 * 1024 * 1024; // 64 MiB (below default 128 MiB required)
    deficient_limits.max_buffer_size = 256 * 1024 * 1024;
    deficient_limits.max_compute_invocations_per_workgroup = 256;
    deficient_limits.max_compute_workgroup_storage_size = 16_384;

    let probe = CapabilityProbe::with_quota_manager(manager).with_mock_limits(deficient_limits);
    let options = ProbeOptions::for_model("edge0-8b");

    let verdict = probe.evaluate_verdict(&options, None).await;
    assert_eq!(
        verdict,
        BrowserModelVerdict::ExceedsBindingLimit {
            required: 134_217_728,
            limit: 67_108_864,
        }
    );
    assert!(!verdict.is_runnable());
    assert!(verdict.reason().contains("134217728"));
    assert!(verdict.reason().contains("67108864"));
}

#[tokio::test]
async fn test_evaluate_verdict_forcing_low_buffer_limit_yields_exceeds_buffer_limit() {
    let quota_info = StorageQuotaInfo::new(10 * 1024 * 1024 * 1024, 1024 * 1024 * 1024);
    let manager = StorageQuotaManager::new()
        .with_mock_quota(quota_info)
        .with_mock_persistence(PersistenceStatus::Granted);

    let mut deficient_limits = wgpu::Limits::downlevel_defaults();
    deficient_limits.max_storage_buffers_per_shader_stage = 8;
    deficient_limits.max_storage_buffer_binding_size = 128 * 1024 * 1024;
    deficient_limits.max_buffer_size = 128 * 1024 * 1024; // 128 MiB (below default 256 MiB required)
    deficient_limits.max_compute_invocations_per_workgroup = 256;
    deficient_limits.max_compute_workgroup_storage_size = 16_384;

    let probe = CapabilityProbe::with_quota_manager(manager).with_mock_limits(deficient_limits);
    let options = ProbeOptions::for_model("edge0-8b");

    let verdict = probe.evaluate_verdict(&options, None).await;
    assert_eq!(
        verdict,
        BrowserModelVerdict::ExceedsBufferLimit {
            required: 268_435_456,
            limit: 134_217_728,
        }
    );
    assert!(!verdict.is_runnable());
}

#[tokio::test]
async fn test_evaluate_verdict_missing_webgpu_yields_no_webgpu_adapter() {
    let quota_info = StorageQuotaInfo::new(10 * 1024 * 1024 * 1024, 1024 * 1024 * 1024);
    let manager = StorageQuotaManager::new()
        .with_mock_quota(quota_info)
        .with_mock_persistence(PersistenceStatus::Granted);

    let probe = CapabilityProbe::with_quota_manager(manager).with_mock_missing_gpu();
    let options = ProbeOptions::for_model("edge0-8b");

    let verdict = probe.evaluate_verdict(&options, None).await;
    assert_eq!(verdict, BrowserModelVerdict::NoWebGpuAdapter);
    assert!(!verdict.is_runnable());
}

#[tokio::test]
async fn test_evaluate_verdict_insufficient_quota_yields_needs_more_storage() {
    // Only 1 GB available, but default 8B model requires ~4.97 GB
    let quota_info = StorageQuotaInfo::new(2 * 1024 * 1024 * 1024, 1024 * 1024 * 1024);
    let manager = StorageQuotaManager::new()
        .with_mock_quota(quota_info)
        .with_mock_persistence(PersistenceStatus::Granted);

    let mut limits = wgpu::Limits::downlevel_defaults();
    limits.max_storage_buffers_per_shader_stage = 8;
    limits.max_storage_buffer_binding_size = 128 * 1024 * 1024;
    limits.max_buffer_size = 256 * 1024 * 1024;
    limits.max_compute_invocations_per_workgroup = 256;
    limits.max_compute_workgroup_storage_size = 16_384;

    let probe = CapabilityProbe::with_quota_manager(manager).with_mock_limits(limits);
    let options = ProbeOptions::for_model("edge0-8b");

    let verdict = probe.evaluate_verdict(&options, None).await;
    assert_eq!(
        verdict,
        BrowserModelVerdict::NeedsMoreStorage {
            required: 4_972_000_000,
            available: 1024 * 1024 * 1024,
        }
    );
    assert!(!verdict.is_runnable());
}
