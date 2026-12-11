// verification-level: V5
//! Integration tests for [`DownloadManager`] and real streaming telemetry.
#![cfg(test)]
#![cfg(not(target_arch = "wasm32"))]

use flm_web::{
    DEFAULT_HF_HUB_BASE_URL, DownloadConfig, DownloadManager, DownloadOptions, DownloadProgress,
    ModelArtefact, ModelManifest, OpfsSyncHandle, WebError, download::DownloadTimer,
};
use sha2::{Digest, Sha256};

fn compute_sha256(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hex::encode(hasher.finalize())
}

#[test]
fn test_download_timer_metrics_real_measurements() {
    let timer = DownloadTimer::new(0);
    // At start, elapsed > 0 or small, compute_metrics produces real calculated numbers
    let (bytes_per_s, eta_secs) = timer.compute_metrics(1024, 2048);
    // bytes_per_s must not be the hardcoded 50 MB/s constant (52_428_800.0)
    let fake_constant = 50.0 * 1024.0 * 1024.0;
    assert!((bytes_per_s - fake_constant).abs() > 1.0);
    assert!(eta_secs.is_some() || bytes_per_s == 0.0);

    // When done >= total, eta is Some(0)
    let (_, eta_done) = timer.compute_metrics(2048, 2048);
    assert_eq!(eta_done, Some(0));

    // When done is 0 and total > 0, eta is None
    let (_, eta_zero) = timer.compute_metrics(0, 2048);
    assert_eq!(eta_zero, None);
}

#[test]
fn test_download_manager_stream_chunks_success() {
    let test_data = b"Flm in-browser WebGPU and OPFS streaming weights payload";
    let expected_sha256 = compute_sha256(test_data);
    let total_len = test_data.len() as u64;

    let handle = OpfsSyncHandle::new_mock(Vec::new());
    let manager = DownloadManager::with_config(DownloadConfig {
        max_retries: 2,
        chunk_size_bytes: 16,
        auth_token: None,
        ..Default::default()
    });

    let mut events = Vec::new();
    let chunk1 = &test_data[..20];
    let chunk2 = &test_data[20..40];
    let chunk3 = &test_data[40..];

    let result = manager.stream_chunks(
        "model.safetensors",
        total_len,
        &expected_sha256,
        &handle,
        &[chunk1, chunk2, chunk3],
        |p| events.push(p),
    );

    assert!(result.is_ok());
    assert_eq!(
        result.expect("stream_chunks"),
        DownloadProgress::Ready {
            path: "model.safetensors".to_owned(),
            bytes_on_disk: total_len,
        }
    );

    // Verify handle contents
    let mut read_buf = vec![0u8; test_data.len()];
    handle.read_at(0, &mut read_buf).expect("read_at");
    assert_eq!(read_buf, test_data);
    assert_ne!(events.len(), 0);

    // Verify that progress events emit real telemetry (not hardcoded 50MB/s)
    let downloading_events: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            DownloadProgress::Downloading {
                done_bytes,
                total_bytes,
                bytes_per_s,
                eta_secs: _,
            } => Some((*done_bytes, *total_bytes, *bytes_per_s)),
            _ => None,
        })
        .collect();

    assert_ne!(downloading_events.len(), 0);
    for (done, total, speed) in downloading_events {
        assert!(done <= total);
        assert_eq!(total, total_len);
        let fake_constant = 50.0 * 1024.0 * 1024.0;
        assert!((speed - fake_constant).abs() > 1.0);
    }
}

#[test]
fn test_download_manager_resume_from_partial() {
    let test_data = b"Streaming weight chunk with resume capability";
    let expected_sha256 = compute_sha256(test_data);
    let total_len = test_data.len() as u64;

    // Simulate first 10 bytes already written
    let initial_data = test_data[..10].to_vec();
    let handle = OpfsSyncHandle::new_mock(initial_data);
    let manager = DownloadManager::new();

    let remaining_chunk = &test_data[10..];
    let mut events = Vec::new();

    let result = manager.stream_chunks(
        "resumed.safetensors",
        total_len,
        &expected_sha256,
        &handle,
        &[remaining_chunk],
        |p| events.push(p),
    );

    assert!(result.is_ok());
    assert_eq!(handle.get_size().expect("get_size"), total_len);
    assert_ne!(events.len(), 0);
    assert!(matches!(
        events.last(),
        Some(DownloadProgress::Ready { .. })
    ));

    let mut read_buf = vec![0u8; test_data.len()];
    handle.read_at(0, &mut read_buf).expect("read_at");
    assert_eq!(read_buf, test_data);
}

#[test]
fn test_download_manager_digest_mismatch_failure() {
    let test_data = b"Corruptible tensor payload";
    let invalid_sha256 = "0000000000000000000000000000000000000000000000000000000000000000";
    let total_len = test_data.len() as u64;

    let handle = OpfsSyncHandle::new_mock(Vec::new());
    let manager = DownloadManager::with_config(DownloadConfig {
        max_retries: 1,
        chunk_size_bytes: 32,
        auth_token: None,
        ..Default::default()
    });

    let mut events = Vec::new();
    let err = manager
        .stream_chunks(
            "corrupt.safetensors",
            total_len,
            invalid_sha256,
            &handle,
            &[test_data],
            |p| events.push(p),
        )
        .expect_err("Checksum mismatch must fail");

    assert!(matches!(err, WebError::DigestMismatch { .. }));
    let last_event = events.last().expect("at least one event");
    assert!(matches!(last_event, DownloadProgress::Failed { .. }));
}

#[tokio::test]
async fn test_download_file_non_wasm_typed_error() {
    let manager = DownloadManager::new();
    let handle = OpfsSyncHandle::new_mock(Vec::new());

    let err = manager
        .download_file(
            "https://huggingface.co/weights.safetensors",
            100,
            &compute_sha256(b"dummy"),
            &handle,
            |_progress| {},
        )
        .await
        .expect_err("download_file off wasm32 must fail with typed error");

    assert!(matches!(err, WebError::Download(_)));
}

#[tokio::test]
async fn test_download_manifest_validation_failure() {
    let manager = DownloadManager::new();
    let invalid_manifest = ModelManifest::new("", "", Vec::new());

    let err = manager
        .download_manifest(
            "https://example.org",
            &invalid_manifest,
            |_artefact| Ok(OpfsSyncHandle::new_mock(Vec::new())),
            |_progress| {},
        )
        .await
        .expect_err("invalid manifest download must fail");

    assert!(matches!(err, WebError::Manifest(_)));
}

#[tokio::test]
async fn test_download_manifest_url_resolution_failure() {
    let manager = DownloadManager::new();
    let artefact = ModelArtefact::new("weights.bin", 100, compute_sha256(b"test"));
    let manifest = ModelManifest::new("m1", "q4", vec![artefact]);

    // Invalid base URL
    let err = manager
        .download_manifest(
            "invalid-base-without-protocol",
            &manifest,
            |_artefact| Ok(OpfsSyncHandle::new_mock(Vec::new())),
            |_progress| {},
        )
        .await
        .expect_err("invalid base URL must fail");

    assert!(matches!(err, WebError::Manifest(_)));
}

#[test]
fn test_download_options_builders_and_conversion() {
    let default_opts = DownloadOptions::default();
    assert_eq!(default_opts.base_url, DEFAULT_HF_HUB_BASE_URL);
    assert_eq!(default_opts.max_retries, flm_web::DEFAULT_MAX_RETRIES);
    assert_eq!(
        default_opts.chunk_size_bytes,
        flm_web::DEFAULT_CHUNK_SIZE_BYTES
    );

    let custom_opts = DownloadOptions::with_base_url("https://custom.huggingface.co")
        .with_max_retries(5)
        .with_chunk_size(32 * 1024);

    assert_eq!(custom_opts.base_url, "https://custom.huggingface.co");
    assert_eq!(custom_opts.max_retries, 5);
    assert_eq!(custom_opts.chunk_size_bytes, 32 * 1024);

    let config = custom_opts.to_config();
    assert_eq!(config.max_retries, 5);
    assert_eq!(config.chunk_size_bytes, 32 * 1024);

    let manager = DownloadManager::from_options(&custom_opts);
    let mock_handle = OpfsSyncHandle::new_mock(Vec::new());
    let mut events = Vec::new();
    let stream_res = manager.stream_chunks(
        "test.bin",
        4,
        &compute_sha256(b"test"),
        &mock_handle,
        &[b"test"],
        |p| events.push(p),
    );
    assert!(stream_res.is_ok());
    assert_ne!(events.len(), 0);
}

#[tokio::test]
async fn test_download_manifest_with_options_url_resolution_failure() {
    let options = DownloadOptions::with_base_url("invalid-base-without-protocol");
    let manager = DownloadManager::from_options(&options);
    let artefact = ModelArtefact::new("weights.bin", 100, compute_sha256(b"test"));
    let manifest = ModelManifest::new("m1", "q4", vec![artefact]);

    let err = manager
        .download_manifest_with_options(
            &options,
            &manifest,
            |_artefact| Ok(OpfsSyncHandle::new_mock(Vec::new())),
            |_progress| {},
        )
        .await
        .expect_err("invalid base URL in options must fail");

    assert!(matches!(err, WebError::Manifest(_)));
}
