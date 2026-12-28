//! Unit tests for `HuggingFace` Hub client and manifest resolution.

use std::collections::HashMap;

use super::*;
#[cfg(not(target_arch = "wasm32"))]
use crate::download::{DownloadConfig, DownloadProgress};
use crate::error::{Result, WebError};
#[cfg(not(target_arch = "wasm32"))]
use crate::opfs_handle::{
    clear_mock_files, lock_mock_test, query_opfs_file_size, register_mock_file,
};

#[test]
fn test_hf_model_api_info_deserialization_and_file_filtering() -> Result<()> {
    let sample_json = r#"{
            "id": "Edge0-AI/edge0-8b",
            "sha": "9f8e7d6c5b4a3f2e1d0c9b8a7f6e5d4c3b2a1f0e",
            "siblings": [
                { "rfilename": ".gitattributes" },
                { "rfilename": "README.md" },
                { "rfilename": "config.json", "size": 128 },
                { "rfilename": "tokenizer.json", "size": 512 },
                { "rfilename": "tokenizer_config.json", "size": 64 },
                { "rfilename": "generation_config.json", "size": 48 },
                { "rfilename": "chat_template.jinja", "size": 96 },
                { "rfilename": "pytorch_model.bin", "size": 4096 },
                { "rfilename": "optimizer.safetensors", "size": 2048 },
                {
                    "rfilename": "model.safetensors.index.json",
                    "size": 256
                },
                {
                    "rfilename": "model-00001-of-00002.safetensors",
                    "blobId": "abc1234",
                    "lfs": {
                        "oid": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
                        "size": 1048576,
                        "pointerSize": 134
                    }
                }
            ]
        }"#;

    let info: HfModelApiInfo = serde_json::from_str(sample_json)
        .map_err(|e| WebError::Manifest(format!("JSON parse failed: {e}")))?;
    assert_eq!(info.id, "Edge0-AI/edge0-8b");
    assert_eq!(info.siblings.len(), 11);

    assert!(is_required_model_file("config.json"));
    assert!(is_required_model_file("tokenizer.json"));
    assert!(is_required_model_file("tokenizer_config.json"));
    assert!(is_required_model_file("generation_config.json"));
    assert!(is_required_model_file("chat_template.jinja"));
    assert!(is_required_model_file("model.safetensors.index.json"));
    assert!(is_required_model_file("model-00001-of-00002.safetensors"));

    assert!(!is_required_model_file("README.md"));
    assert!(!is_required_model_file("pytorch_model.bin"));
    assert!(!is_required_model_file("optimizer.safetensors"));
    assert!(!is_required_model_file("../model.safetensors"));
    assert!(!is_required_model_file("/etc/passwd.safetensors"));

    let spec = HfRepoSpec::new("Edge0-AI/edge0-8b").with_revision("v1.0");
    assert_eq!(spec.sanitized_opfs_dir(), "Edge0-AI__edge0-8b");
    assert_eq!(
        spec.api_info_url(),
        "https://huggingface.co/api/models/Edge0-AI/edge0-8b/revision/v1.0?blobs=true"
    );
    assert_eq!(
        spec.resolve_base_url(),
        "https://huggingface.co/Edge0-AI/edge0-8b/resolve/v1.0"
    );

    let dummy_sha = "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789";
    let mut fallback = HashMap::new();
    fallback.insert("config.json".to_owned(), (128, dummy_sha.to_owned()));
    fallback.insert("tokenizer.json".to_owned(), (512, dummy_sha.to_owned()));
    fallback.insert(
        "tokenizer_config.json".to_owned(),
        (64, dummy_sha.to_owned()),
    );
    fallback.insert(
        "generation_config.json".to_owned(),
        (48, dummy_sha.to_owned()),
    );
    fallback.insert("chat_template.jinja".to_owned(), (96, dummy_sha.to_owned()));
    fallback.insert(
        "model.safetensors.index.json".to_owned(),
        (256, dummy_sha.to_owned()),
    );

    let manifest = HfHubBrowserClient::build_manifest_from_api_info(&spec, &info, &fallback)?;
    assert_eq!(manifest.artefacts.len(), 7);
    assert_eq!(
        manifest.total_bytes,
        128 + 512 + 64 + 48 + 96 + 256 + 1_048_576
    );
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
#[tokio::test]
async fn test_resumable_hf_download_to_opfs_and_cache_lifecycle() -> Result<()> {
    let _test_lock = lock_mock_test();
    clear_mock_files();

    let config_bytes = br#"{"architectures":["BailingForCausalLM"],"hidden_size":64}"#.to_vec();
    let tokenizer_bytes = br#"{"version":"1.0","model":{"type":"BPE"}}"#.to_vec();
    let weights_bytes: Vec<u8> = (0..4096u32)
        .map(|i| u8::try_from((i * 31 + 7) % 251).expect("fits in u8"))
        .collect();

    let weights_sha = compute_sha256_hex(&weights_bytes);
    let weights_len = u64::try_from(weights_bytes.len()).expect("len u64");

    let api_json = format!(
        r#"{{
                "id": "FerrisLM/tiny-test",
                "sha": "11223344",
                "siblings": [
                    {{ "rfilename": "config.json", "size": {} }},
                    {{ "rfilename": "tokenizer.json", "size": {} }},
                    {{
                        "rfilename": "model.safetensors",
                        "lfs": {{
                            "oid": "{weights_sha}",
                            "size": {weights_len}
                        }}
                    }}
                ]
            }}"#,
        config_bytes.len(),
        tokenizer_bytes.len()
    );

    let spec = HfRepoSpec::new("FerrisLM/tiny-test")
        .with_revision("main")
        .with_token("hf_test_token_123");

    // Pre-populate first 1500 bytes of model.safetensors in OPFS to verify HTTP Range resumption
    let partial_opfs_key = spec.opfs_file_key("model.safetensors");
    register_mock_file(&partial_opfs_key, weights_bytes[..1500].to_vec());

    let client = HfHubBrowserClient::new().with_download_config(DownloadConfig {
        max_retries: 2,
        chunk_size_bytes: 512,
        auth_token: None,
        ..Default::default()
    });
    client.register_mock_api_json("FerrisLM/tiny-test", api_json)?;
    client.register_mock_file_bytes("config.json", config_bytes.clone())?;
    client.register_mock_file_bytes("tokenizer.json", tokenizer_bytes.clone())?;
    client.register_mock_file_bytes("model.safetensors", weights_bytes.clone())?;

    let mut progress_events = Vec::new();
    let verified = client
        .download_repo_to_opfs(&spec, |prog| {
            progress_events.push(prog);
        })
        .await?;

    assert_eq!(verified.files.len(), 3);
    assert!(
        progress_events
            .iter()
            .any(|p| matches!(p, DownloadProgress::Downloading { .. }))
    );
    assert_eq!(
        query_opfs_file_size(&partial_opfs_key).await?,
        Some(weights_len)
    );

    // Second run should hit .flm_verified.json and skip downloading (zero Downloading events)
    let mut second_events = Vec::new();
    let verified_again = client
        .download_repo_to_opfs(&spec, |prog| {
            second_events.push(prog);
        })
        .await?;
    assert_eq!(verified_again.files.len(), 3);
    assert!(
        !second_events
            .iter()
            .any(|p| matches!(p, DownloadProgress::Downloading { .. }))
    );

    // Verify list_cached_models and delete_cached_model
    let cached = client.list_cached_models().await?;
    assert_eq!(cached.len(), 1);
    assert_eq!(cached[0].repo_id, "FerrisLM/tiny-test");
    assert_eq!(cached[0].verified_files, 3);

    client.delete_cached_model("FerrisLM/tiny-test").await?;
    let cached_after = client.list_cached_models().await?;
    assert_eq!(cached_after.len(), 0);

    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
#[tokio::test]
async fn test_non_lfs_artefacts_are_verified_not_dropped() -> Result<()> {
    let _test_lock = lock_mock_test();
    clear_mock_files();
    let cfg_bytes = br#"{"model_type":"bailing_moe_v3","vocab_size":64}"#.to_vec();
    let tok_bytes = br#"{"version":"1.0","model":{"type":"BPE"}}"#.to_vec();
    let st_bytes = vec![0x42u8; 256];

    let cfg_blob_sha1 = flm_get::verify::compute_git_blob_sha1_hex(&cfg_bytes);
    let tok_blob_sha1 = flm_get::verify::compute_git_blob_sha1_hex(&tok_bytes);
    let st_sha256 = compute_sha256_hex(&st_bytes);

    let api_json = format!(
        r#"{{
            "id": "flm-test/non-lfs-verified",
            "sha": "abc1234567890",
            "siblings": [
                {{ "rfilename": "config.json", "size": {}, "blobId": "{cfg_blob_sha1}" }},
                {{ "rfilename": "tokenizer.json", "size": {}, "blobId": "{tok_blob_sha1}" }},
                {{
                    "rfilename": "model.safetensors",
                    "size": {},
                    "lfs": {{ "oid": "{st_sha256}", "size": {}, "pointerSize": 130 }}
                }}
            ]
        }}"#,
        cfg_bytes.len(),
        tok_bytes.len(),
        st_bytes.len(),
        st_bytes.len()
    );

    let spec = HfRepoSpec::new("flm-test/non-lfs-verified");
    let client = HfHubBrowserClient::new();
    client.register_mock_api_json(&spec.repo_id, api_json)?;
    client.register_mock_file_bytes("config.json", cfg_bytes.clone())?;
    client.register_mock_file_bytes("tokenizer.json", tok_bytes.clone())?;
    client.register_mock_file_bytes("model.safetensors", st_bytes.clone())?;

    let verified = client.download_repo_to_opfs(&spec, |_p| {}).await?;
    assert_eq!(verified.schema_version, 1);
    assert_eq!(verified.files.len(), 3);
    Ok(())
}

#[test]
fn test_verified_manifest_schema_mismatch_fails_loudly() {
    let missing_schema = r#"{"files":{}}"#;
    let err1 = crate::manifest::VerifiedManifest::from_json_str(missing_schema)
        .expect_err("missing schema_version must fail loudly");
    assert!(matches!(
        err1,
        flm_get::HubError::VerifiedManifestSchema {
            found: 0,
            expected: 1
        }
    ));

    let wrong_schema = r#"{"schema_version":99,"files":{}}"#;
    let err2 = crate::manifest::VerifiedManifest::from_json_str(wrong_schema)
        .expect_err("schema_version != 1 must fail loudly");
    assert!(matches!(
        err2,
        flm_get::HubError::VerifiedManifestSchema {
            found: 99,
            expected: 1
        }
    ));

    let incompatible_schema = r#"{"schema_version":1,"artefacts":[]}"#;
    let err3 = crate::manifest::VerifiedManifest::from_json_str(incompatible_schema)
        .expect_err("incompatible schema missing files map must fail loudly");
    assert!(matches!(
        err3,
        flm_get::HubError::VerifiedManifestSchema {
            found: 0,
            expected: 1
        }
    ));
}

#[test]
fn test_browser_hub_token_debug_redaction() {
    let token = HubToken::new("hf_test_secret_key_12345");
    assert_eq!(
        format!("{token:?}"),
        "HubToken(***)",
        "HubToken Debug implementation must print HubToken(***)"
    );
    assert_eq!(
        format!("{token}"),
        "HubToken(***)",
        "HubToken Display implementation must print HubToken(***)"
    );
    assert_eq!(token.as_str(), "hf_test_secret_key_12345");
    assert_eq!(
        token.bearer_header_value(),
        "Bearer hf_test_secret_key_12345"
    );
}

#[tokio::test]
async fn test_gated_repo_returns_auth_required_in_browser_client() -> Result<()> {
    let spec = HfRepoSpec::new("gated-org/restricted-model");
    let client = HfHubBrowserClient::new();
    client.register_mock_api_json(&spec.repo_id, "AUTH_REQUIRED")?;

    let res = client.fetch_model_api_info(&spec).await;
    match res {
        Err(WebError::AuthRequired { ref repo }) => {
            assert_eq!(repo, "gated-org/restricted-model");
        }
        other => panic!("Expected WebError::AuthRequired, got: {other:?}"),
    }

    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
#[tokio::test]
async fn test_slow_chunked_opfs_download_mid_stream_drop_and_browser_reload_resumption()
-> Result<()> {
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    };

    let _test_lock = lock_mock_test();
    clear_mock_files();

    let config_bytes = br#"{"architectures":["BailingForCausalLM"],"hidden_size":64}"#.to_vec();
    let config_sha = compute_sha256_hex(&config_bytes);
    let config_len = u64::try_from(config_bytes.len()).expect("len u64");
    let weights_bytes: Vec<u8> = (0..4096u32)
        .map(|i| u8::try_from((i * 29 + 13) % 251).expect("fits in u8"))
        .collect();
    let weights_sha = compute_sha256_hex(&weights_bytes);
    let weights_len = u64::try_from(weights_bytes.len()).expect("len u64");

    let api_json = format!(
        r#"{{
            "id": "FerrisLM/slow-resumable-test",
            "sha": "aabbccdd",
            "siblings": [
                {{
                    "rfilename": "config.json",
                    "lfs": {{
                        "oid": "{config_sha}",
                        "size": {config_len}
                    }}
                }},
                {{
                    "rfilename": "model.safetensors",
                    "lfs": {{
                        "oid": "{weights_sha}",
                        "size": {weights_len}
                    }}
                }}
            ]
        }}"#
    );

    let spec = HfRepoSpec::new("FerrisLM/slow-resumable-test");
    let opfs_key = spec.opfs_file_key("model.safetensors");
    let part_key = flm_get::part_file_path(&opfs_key);

    let observed_offsets: Arc<Mutex<Vec<u64>>> = Arc::new(Mutex::new(Vec::new()));
    let call_count = Arc::new(AtomicUsize::new(0));
    let config_for_phase1 = config_bytes.clone();
    let weights_for_phase1 = weights_bytes.clone();
    let offsets_phase1 = Arc::clone(&observed_offsets);
    let calls_phase1 = Arc::clone(&call_count);

    // Phase 1: Download in 512-byte chunks, inject a transient TCP drop at offset 1024
    // (which auto-retries and resumes from 1024), then simulate a browser reload at offset 2048.
    let client_phase1 = HfHubBrowserClient::new()
        .with_download_config(
            DownloadConfig {
                max_retries: 2,
                chunk_size_bytes: 256,
                allow_unpersisted: true,
                ..Default::default()
            }
            .with_retry_backoff_ms(5)
            .with_range_slice_bytes(512),
        )
        .with_byte_fetcher(move |url, start_offset, _token| {
            if url.ends_with("/config.json") {
                let start = usize::try_from(start_offset).expect("usize");
                return Ok(config_for_phase1[start..].to_vec());
            }
            offsets_phase1
                .lock()
                .expect("offsets lock")
                .push(start_offset);
            let call_idx = calls_phase1.fetch_add(1, Ordering::SeqCst);
            if start_offset == 1024 && call_idx == 2 {
                // Transient mid-download stream drop after 1024 bytes are already flushed to .part
                return Err(WebError::Download(
                    "Simulated slow-internet connection drop at 1024 bytes".to_owned(),
                ));
            }
            if start_offset >= 2048 {
                // Simulate user reloading the browser tab at 50% (2048 / 4096 bytes)
                return Err(WebError::DownloadCancelled {
                    repo_id: "FerrisLM/slow-resumable-test".to_owned(),
                    persisted_bytes: start_offset,
                });
            }
            let start = usize::try_from(start_offset).expect("usize");
            let end = (start + 512).min(weights_for_phase1.len());
            Ok(weights_for_phase1[start..end].to_vec())
        });
    client_phase1.register_mock_api_json(&spec.repo_id, api_json.clone())?;

    let phase1_res = client_phase1.download_repo_to_opfs(&spec, |_p| {}).await;
    assert!(
        matches!(
            phase1_res,
            Err(WebError::DownloadCancelled {
                persisted_bytes: 2048,
                ..
            })
        ),
        "Expected cancellation at 2048 bytes, got: {phase1_res:?}"
    );

    // Verify OPFS .part file and .part.meta sidecar persisted the exact 2048-byte progress,
    // and final destination file does not exist yet.
    assert_eq!(query_opfs_file_size(&part_key).await?, Some(2048));
    assert_eq!(query_opfs_file_size(&opfs_key).await?, None);
    let meta = client_phase1
        .load_part_progress_meta(&spec, "model.safetensors")
        .await?
        .expect("part progress meta sidecar must exist");
    assert_eq!(meta.persisted_bytes, 2048);
    assert_eq!(meta.expected_total_bytes, 4096);

    // Phase 2: Simulate browser reload with a brand-new HfHubBrowserClient instance.
    // Must inspect OPFS .part and resume directly from offset 2048 (never re-requesting 0..2048).
    let reload_offsets: Arc<Mutex<Vec<u64>>> = Arc::new(Mutex::new(Vec::new()));
    let reload_offsets_cl = Arc::clone(&reload_offsets);
    let config_for_phase2 = config_bytes.clone();
    let weights_for_phase2 = weights_bytes.clone();

    let client_phase2 = HfHubBrowserClient::new()
        .with_download_config(
            DownloadConfig {
                max_retries: 2,
                chunk_size_bytes: 256,
                allow_unpersisted: true,
                ..Default::default()
            }
            .with_retry_backoff_ms(5)
            .with_range_slice_bytes(512),
        )
        .with_byte_fetcher(move |url, start_offset, _token| {
            if url.ends_with("/config.json") {
                let start = usize::try_from(start_offset).expect("usize");
                return Ok(config_for_phase2[start..].to_vec());
            }
            reload_offsets_cl
                .lock()
                .expect("reload offsets lock")
                .push(start_offset);
            let start = usize::try_from(start_offset).expect("usize");
            let end = (start + 512).min(weights_for_phase2.len());
            Ok(weights_for_phase2[start..end].to_vec())
        });
    client_phase2.register_mock_api_json(&spec.repo_id, api_json)?;

    let verified = client_phase2.download_repo_to_opfs(&spec, |_p| {}).await?;
    assert_eq!(verified.files.len(), 2);
    assert_eq!(query_opfs_file_size(&opfs_key).await?, Some(weights_len));
    assert_eq!(query_opfs_file_size(&part_key).await?, None);
    assert!(
        client_phase2
            .load_part_progress_meta(&spec, "model.safetensors")
            .await?
            .is_none()
    );

    let recorded_reload_offsets = reload_offsets.lock().expect("lock").clone();
    assert_eq!(
        recorded_reload_offsets,
        vec![2048, 2560, 3072, 3584],
        "Browser reload must resume from persisted OPFS .part offset 2048 without re-downloading 0..2048"
    );

    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
#[tokio::test]
async fn test_retry_with_backoff_and_retry_after_on_503_and_429() -> Result<()> {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    let _test_lock = lock_mock_test();
    clear_mock_files();

    assert_eq!(parse_retry_after_ms("2", 60_000), Some(2_000));
    assert_eq!(parse_retry_after_ms("120", 60_000), Some(60_000));
    assert_eq!(parse_retry_after_ms("0.015", 60_000), Some(15));
    assert!(is_retryable_http_status(429));
    assert!(is_retryable_http_status(502));
    assert!(is_retryable_http_status(503));
    assert!(is_retryable_http_status(504));
    assert!(is_retryable_http_status(529));
    assert!(!is_retryable_http_status(404));
    let retry_after_delay = compute_retry_backoff_ms(1, 100, 10_000, Some(25), 42);
    assert!(
        (25..=28).contains(&retry_after_delay),
        "Explicit Retry-After header (25ms + 0..15% jitter) must override 100ms exponential backoff, got {retry_after_delay}ms"
    );
    assert_eq!(
        format_range_header(1024, Some(512), Some(4096)).as_deref(),
        Some("bytes=1024-1535")
    );

    let config_bytes = br#"{"architectures":["BailingForCausalLM"],"hidden_size":64}"#.to_vec();
    let config_sha = compute_sha256_hex(&config_bytes);
    let config_len = u64::try_from(config_bytes.len()).expect("len u64");
    let payload = b"Resilient HuggingFace Hub weight shard over flaky 503/429 connection".to_vec();
    let payload_sha = compute_sha256_hex(&payload);
    let payload_len = u64::try_from(payload.len()).expect("len u64");

    let api_json = format!(
        r#"{{
            "id": "FerrisLM/retry-503-429-test",
            "sha": "12345678",
            "siblings": [
                {{
                    "rfilename": "config.json",
                    "lfs": {{
                        "oid": "{config_sha}",
                        "size": {config_len}
                    }}
                }},
                {{
                    "rfilename": "model.safetensors",
                    "lfs": {{
                        "oid": "{payload_sha}",
                        "size": {payload_len}
                    }}
                }}
            ]
        }}"#
    );

    let api_attempts = Arc::new(AtomicUsize::new(0));
    let api_attempts_cl = Arc::clone(&api_attempts);
    let byte_attempts = Arc::new(AtomicUsize::new(0));
    let byte_attempts_cl = Arc::clone(&byte_attempts);
    let config_cl = config_bytes.clone();
    let payload_cl = payload.clone();

    let client = HfHubBrowserClient::new()
        .with_download_config(
            DownloadConfig {
                max_retries: 3,
                chunk_size_bytes: 16,
                allow_unpersisted: true,
                ..Default::default()
            }
            .with_retry_backoff_ms(5)
            .with_max_retry_duration_ms(100),
        )
        .with_api_fetcher(move |spec| {
            let n = api_attempts_cl.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                return Err(WebError::HttpStatus {
                    url: spec.api_info_url(),
                    status: 429,
                    retry_after_ms: Some(5),
                    message: "HTTP 429 Too Many Requests".to_owned(),
                });
            }
            Ok(api_json.clone())
        })
        .with_byte_fetcher(move |url, start_offset, _token| {
            if url.ends_with("/config.json") {
                let start = usize::try_from(start_offset).expect("usize");
                return Ok(config_cl[start..].to_vec());
            }
            let n = byte_attempts_cl.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                // Return first 32 bytes then simulate premature EOF so next attempt resumes at 32
                return Ok(payload_cl[..32].to_vec());
            }
            if n == 1 {
                assert_eq!(start_offset, 32);
                return Err(WebError::HttpStatus {
                    url: url.to_owned(),
                    status: 503,
                    retry_after_ms: Some(5),
                    message: "HTTP 503 Service Unavailable".to_owned(),
                });
            }
            assert_eq!(start_offset, 32);
            Ok(payload_cl[32..].to_vec())
        });

    let spec = HfRepoSpec::new("FerrisLM/retry-503-429-test");
    let verified = client.download_repo_to_opfs(&spec, |_p| {}).await?;
    assert_eq!(verified.files.len(), 2);
    assert_eq!(api_attempts.load(Ordering::SeqCst), 2);
    assert_eq!(byte_attempts.load(Ordering::SeqCst), 3);

    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
#[tokio::test]
async fn test_pause_and_resume_web_download_preserving_part_bytes() -> Result<()> {
    let _test_lock = lock_mock_test();
    clear_mock_files();

    let config_bytes = br#"{"architectures":["BailingForCausalLM"],"hidden_size":64}"#.to_vec();
    let config_sha = compute_sha256_hex(&config_bytes);
    let weights_bytes: Vec<u8> = (0..1024u32)
        .map(|i| u8::try_from((i * 19 + 5) % 251).expect("fits in u8"))
        .collect();
    let weights_sha = compute_sha256_hex(&weights_bytes);
    let api_json = format!(
        r#"{{
            "id": "FerrisLM/pause-resume-test",
            "siblings": [
                {{
                    "rfilename": "config.json",
                    "lfs": {{
                        "oid": "{config_sha}",
                        "size": {}
                    }}
                }},
                {{
                    "rfilename": "model.safetensors",
                    "lfs": {{
                        "oid": "{weights_sha}",
                        "size": 1024
                    }}
                }}
            ]
        }}"#,
        config_bytes.len()
    );

    let spec = HfRepoSpec::new("FerrisLM/pause-resume-test");
    let client = HfHubBrowserClient::new().with_download_config(DownloadConfig {
        max_retries: 2,
        chunk_size_bytes: 256,
        allow_unpersisted: true,
        ..Default::default()
    });
    client.register_mock_api_json(&spec.repo_id, api_json)?;
    client.register_mock_file_bytes("config.json", config_bytes)?;
    client.register_mock_file_bytes("model.safetensors", weights_bytes)?;

    let client_for_cb = client.clone();
    let pause_res = client
        .download_repo_to_opfs(&spec, |prog| {
            if let DownloadProgress::Downloading { done_bytes, .. } = prog
                && done_bytes == 512
            {
                client_for_cb.pause_download("FerrisLM/pause-resume-test");
            }
        })
        .await;
    assert!(matches!(
        pause_res,
        Err(WebError::DownloadPaused {
            persisted_bytes: 512,
            ..
        })
    ));
    assert!(client.is_download_paused("FerrisLM/pause-resume-test"));
    assert_eq!(
        client
            .query_partial_download_bytes(&spec, "model.safetensors")
            .await?,
        512
    );

    client.resume_download("FerrisLM/pause-resume-test");
    assert!(!client.is_download_paused("FerrisLM/pause-resume-test"));
    let verified = client.download_repo_to_opfs(&spec, |_p| {}).await?;
    assert_eq!(verified.files.len(), 2);
    assert_eq!(
        query_opfs_file_size(&spec.opfs_file_key("model.safetensors")).await?,
        Some(1024)
    );

    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
#[tokio::test]
async fn test_cancel_and_delete_incomplete_download_removes_opfs_part_and_meta_files() -> Result<()>
{
    let _test_lock = lock_mock_test();
    clear_mock_files();

    let config_bytes = br#"{"architectures":["BailingForCausalLM"],"hidden_size":64}"#.to_vec();
    let weights_bytes: Vec<u8> = (0..1024u32)
        .map(|i| u8::try_from((i * 23 + 11) % 251).expect("fits in u8"))
        .collect();
    let config_sha = compute_sha256_hex(&config_bytes);
    let weights_sha = compute_sha256_hex(&weights_bytes);
    let api_json = format!(
        r#"{{
            "id": "FerrisLM/cancel-part-cleanup-test",
            "siblings": [
                {{
                    "rfilename": "config.json",
                    "lfs": {{
                        "oid": "{config_sha}",
                        "size": {}
                    }}
                }},
                {{
                    "rfilename": "model.safetensors",
                    "lfs": {{
                        "oid": "{weights_sha}",
                        "size": 1024
                    }}
                }}
            ]
        }}"#,
        config_bytes.len()
    );

    let spec = HfRepoSpec::new("FerrisLM/cancel-part-cleanup-test");
    let client = HfHubBrowserClient::new().with_download_config(DownloadConfig {
        max_retries: 2,
        chunk_size_bytes: 256,
        allow_unpersisted: true,
        ..Default::default()
    });
    client.register_mock_api_json(&spec.repo_id, api_json)?;
    client.register_mock_file_bytes("config.json", config_bytes)?;
    client.register_mock_file_bytes("model.safetensors", weights_bytes)?;

    let client_for_cb = client.clone();
    let cancel_res = client
        .download_repo_to_opfs(&spec, |prog| {
            if let DownloadProgress::Downloading { done_bytes, .. } = prog
                && done_bytes == 512
            {
                client_for_cb.pause_download("FerrisLM/cancel-part-cleanup-test");
            }
        })
        .await;
    assert!(matches!(
        cancel_res,
        Err(WebError::DownloadPaused {
            persisted_bytes: 512,
            ..
        })
    ));

    let opfs_key = spec.opfs_file_key("model.safetensors");
    let part_key = flm_get::part_file_path(&opfs_key);
    assert_eq!(query_opfs_file_size(&part_key).await?, Some(512));
    assert!(
        client
            .load_part_progress_meta(&spec, "model.safetensors")
            .await?
            .is_some()
    );

    // Partial download must be discoverable via list_partial_downloads()
    let partials = client.list_partial_downloads().await?;
    assert_eq!(partials.len(), 1);
    assert_eq!(partials[0].repo_id, "FerrisLM/cancel-part-cleanup-test");
    assert_eq!(partials[0].rfilename, "model.safetensors");
    assert_eq!(partials[0].persisted_bytes, 512);
    assert_eq!(partials[0].expected_total_bytes, 1024);

    // Explicitly deleting the incomplete model must purge .part, .part.meta, and any already-downloaded sibling files
    client
        .delete_cached_model("FerrisLM/cancel-part-cleanup-test")
        .await?;
    assert_eq!(query_opfs_file_size(&part_key).await?, None);
    assert_eq!(
        query_opfs_file_size(&spec.opfs_file_key("config.json")).await?,
        None
    );
    assert!(
        client
            .load_part_progress_meta(&spec, "model.safetensors")
            .await?
            .is_none()
    );
    assert_eq!(client.list_partial_downloads().await?.len(), 0);

    Ok(())
}

#[test]
fn test_is_strong_etag_rejects_weak_and_empty_validators() {
    assert!(transport::is_strong_etag("\"abc123\""));
    assert!(!transport::is_strong_etag("W/\"abc123\""));
    assert!(!transport::is_strong_etag("w/\"abc123\""));
    assert!(!transport::is_strong_etag(""));
    assert!(!transport::is_strong_etag("   "));
}

#[cfg(not(target_arch = "wasm32"))]
#[tokio::test]
async fn test_list_cached_models_uses_open_multiplexer_handle_and_ignores_corrupt_global_manifest()
-> Result<()> {
    use std::sync::Arc;

    use crate::{
        manifest::{ModelArtefact, VerifiedManifest, VerifiedManifestExt},
        opfs_handle::OpfsSyncHandle,
        storage::OpfsHandleMultiplexer,
    };

    let _lock = lock_mock_test();
    clear_mock_files();

    let mux = Arc::new(OpfsHandleMultiplexer::new());
    let client = HfHubBrowserClient::with_multiplexer(Arc::clone(&mux));
    let spec = HfRepoSpec::new("mlx-community/Qwen3.5-4B-MLX-4bit");
    let shard_key = spec.opfs_file_key("model.safetensors");
    let shard_bytes = vec![0x7Au8; 4096];
    let shard_sha = compute_sha256_hex(&shard_bytes);

    // Register an open sync handle directly in the multiplexer without putting the file into the
    // mock filesystem map, proving `list_cached_models` reads the open handle size instead of
    // calling `fileHandle.getFile()` (which throws NoModificationAllowedError in Chromium).
    mux.register_sync_handle(&shard_key, OpfsSyncHandle::new_mock(shard_bytes));
    client
        .record_cached_model(&spec.repo_id, vec![shard_key.clone()], 4096)
        .await?;

    let cached = client.list_cached_models().await?;
    assert_eq!(cached.len(), 1);
    assert_eq!(cached[0].repo_id, spec.repo_id);
    assert_eq!(cached[0].total_bytes, 4096);
    assert_eq!(cached[0].verified_files, 1);

    // Corrupt the global verified manifest while keeping the per-repo manifest intact;
    // `load_verified_manifest` must skip the unreadable global file and recover the repo entry.
    let mut repo_manifest = VerifiedManifest::new();
    repo_manifest.add_verified(ModelArtefact::new(shard_key.clone(), 4096, shard_sha));
    client.save_verified_manifest(&spec, &repo_manifest).await?;
    register_mock_file(VerifiedManifest::FILE_NAME, b"{not-json".to_vec());

    let recovered = client.load_verified_manifest(&spec).await?;
    assert!(recovered.files.contains_key(&shard_key));

    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
#[tokio::test]
async fn test_resume_emits_persisted_offset_before_fetching_remaining_bytes() -> Result<()> {
    let _lock = lock_mock_test();
    clear_mock_files();

    let payload = vec![0x33u8; 2048];
    let sha = compute_sha256_hex(&payload);
    let spec = HfRepoSpec::new("FerrisLM/resume-progress-test");
    let part_key = flm_get::part_file_path(&spec.opfs_file_key("model.safetensors"));
    register_mock_file(&part_key, payload[..1024].to_vec());

    let api_json = format!(
        r#"{{"id":"FerrisLM/resume-progress-test","siblings":[{{"rfilename":"model.safetensors","lfs":{{"sha256":"{sha}","size":2048}}}}]}}"#
    );
    let client = HfHubBrowserClient::new();
    client.register_mock_api_json(&spec.repo_id, api_json)?;
    client.register_mock_file_bytes("model.safetensors", payload)?;

    let mut events = Vec::new();
    client
        .download_repo_to_opfs(&spec, |ev| events.push(ev))
        .await?;

    let first_downloading = events.iter().find_map(|ev| match ev {
        DownloadProgress::Downloading {
            done_bytes,
            total_bytes,
            ..
        } => Some((*done_bytes, *total_bytes)),
        _ => None,
    });
    assert_eq!(first_downloading, Some((1024, 2048)));

    Ok(())
}
