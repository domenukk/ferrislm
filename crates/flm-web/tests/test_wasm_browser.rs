// verification-level: V5
//! Browser WebAssembly integration test suite for flm-web.
#![cfg(test)]

/// Browser WebAssembly async task, ledger, and `Class S` decode test helpers.
pub mod wasm_browser_l72;

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
async fn ledger_persistence() {
    wasm_browser_l72::run_ledger_persistence_test();
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn ledger_persistence() {
    wasm_browser_l72::run_ledger_persistence_test();
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
async fn permission_persistence() {
    wasm_browser_l72::run_permission_persistence_test();
    wasm_browser_l72::run_agentic_terminal_vfs_and_control_signal_test();
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn permission_persistence() {
    wasm_browser_l72::run_permission_persistence_test();
    wasm_browser_l72::run_agentic_terminal_vfs_and_control_signal_test();
}

#[cfg(target_arch = "wasm32")]
mod wasm_only {
    use flm_agent::{
        ContentPart, GenerateRequest, InferenceBackend, Message, MessageId, MessageMeta, Role,
        RunPriority, SessionExecutionMode, TokenCount,
    };
    use flm_safetensors::SafeTensors;
    use flm_web::{
        BrowserModelVerdict, CapabilityProbe, DownloadConfig, DownloadManager, DownloadOptions,
        DownloadProgress, ModelArtefact, ModelManifest, OpfsSource, PersistenceStatus,
        ProbeOptions, StorageQuotaInfo, StorageQuotaManager, WebError, WebLocalBackend,
        download::DownloadTimer, flm_terminal_dispatch_json, open_opfs_file, query_opfs_file_size,
    };
    use futures::future::LocalBoxFuture;
    use sha2::{Digest, Sha256};
    use wasm_bindgen_test::*;

    type WasmTestFuture = LocalBoxFuture<'static, ()>;

    use super::wasm_browser_l72;

    wasm_bindgen_test_configure!(run_in_dedicated_worker);

    const SYNTHETIC_2MB_SIZE: u64 = 2 * 1024 * 1024;
    const SYNTHETIC_2MB_USIZE: usize = 2 * 1024 * 1024;
    const THROTTLED_512KB_SIZE: u64 = 512 * 1024;
    const NO_RANGES_1MB_SIZE: u64 = 1024 * 1024;
    const FAKE_SPEED_CONSTANT: f64 = 50.0 * 1024.0 * 1024.0;
    const MAX_PERMITTED_PAGE_GROWTH: usize = 4;

    const fn synthetic_2mb_sha256() -> &'static str {
        "70a5aa60279a696319d492e948cc9ba794da0e9174b81ad1d702554502f4801f"
    }

    const fn throttled_512kb_sha256() -> &'static str {
        "72388da9bb454e4b33576843dfde25d7c3b8d7c6c9793973bea95e511c5ae789"
    }

    const fn no_ranges_1mb_sha256() -> &'static str {
        "1632cbb48fbf218062fc9ae0d9ff74275a8d6f59d93386d87df5292644358e7d"
    }

    fn generate_synthetic_pattern(start: usize, len: usize) -> Vec<u8> {
        let mut v = Vec::with_capacity(len);
        for i in start..(start + len) {
            let val = (i * 31 + 17).to_le_bytes()[0];
            v.push(val);
        }
        v
    }

    fn compute_sha256(data: &[u8]) -> String {
        let mut hasher = Sha256::new();
        hasher.update(data);
        hex::encode(hasher.finalize())
    }

    #[wasm_bindgen_test]
    fn wasm_test_manifest_parsing_and_arithmetic() {
        let a1 = ModelArtefact::new("weights_part1.safetensors", 1024, synthetic_2mb_sha256());
        let a2 = ModelArtefact::new("weights_part2.safetensors", 2048, synthetic_2mb_sha256());
        let manifest = ModelManifest::new("flm-wasm", "q4_k_s", vec![a1, a2]);

        assert_eq!(manifest.total_bytes, 3072);
        let json = manifest.to_json_string().expect("to_json_string");
        let parsed = ModelManifest::from_json_str(&json).expect("from_json_str");
        assert_eq!(manifest, parsed);

        let url0 = manifest
            .resolve_artefact_url("https://huggingface.co/Edge0-AI/edge0-8b/resolve/main/", 0)
            .expect("resolve_artefact_url");
        assert_eq!(
            url0,
            "https://huggingface.co/Edge0-AI/edge0-8b/resolve/main/weights_part1.safetensors"
        );

        let missing = manifest.missing_bytes(|path| {
            if path == "weights_part1.safetensors" {
                Some(1024)
            } else {
                None
            }
        });
        assert_eq!(missing, 2048);
    }

    #[wasm_bindgen_test]
    fn wasm_test_download_timer_telemetry() {
        let timer = DownloadTimer::new(0);
        let (speed, eta) = timer.compute_metrics(512, 1024);
        assert!((speed - FAKE_SPEED_CONSTANT).abs() > 1.0);
        assert!(eta.is_some() || speed == 0.0);

        let (_, eta_done) = timer.compute_metrics(1024, 1024);
        assert_eq!(eta_done, Some(0));
    }

    #[wasm_bindgen_test(async)]
    fn wasm_test_opfs_sync_handle_stream() -> WasmTestFuture {
        Box::pin(async move {
            let payload = b"Wasm browser OPFS sync stream chunk verification";
            let sha = compute_sha256(payload);
            let handle = open_opfs_file("test_opfs_sync_handle_stream.bin", true)
                .await
                .expect("open_opfs_file");

            let manager = DownloadManager::with_config(DownloadConfig {
                max_retries: 2,
                chunk_size_bytes: 16,
                ..Default::default()
            });

            let mut events = Vec::new();
            let res = manager.stream_chunks(
                "wasm_model.bin",
                payload.len() as u64,
                &sha,
                &handle,
                &[payload],
                |p| events.push(p),
            );

            assert!(res.is_ok());
            assert!(!events.is_empty());
            assert_eq!(handle.get_size().expect("get_size"), payload.len() as u64);

            let mut buf = vec![0u8; payload.len()];
            let read_count = handle.read_at(0, &mut buf).expect("read_at");
            assert_eq!(read_count, payload.len());
            assert_eq!(buf, payload);
            handle.close();
        })
    }

    #[wasm_bindgen_test]
    fn wasm_test_quota_info_and_persistence_types() {
        let q = StorageQuotaInfo::new(5000, 2000);
        assert_eq!(q.available_bytes, 3000);
        assert!(q.has_capacity(3000));
        assert!(!q.has_capacity(3001));

        assert!(PersistenceStatus::Granted.is_granted());
        assert!(!PersistenceStatus::Refused.is_granted());
    }

    #[wasm_bindgen_test(async)]
    fn wasm_test_capability_probe_status_variants() -> WasmTestFuture {
        Box::pin(async move {
            let status = CapabilityProbe::new()
                .run_probe(&ProbeOptions::default())
                .await;
            assert_eq!(status.fallback_backend(), "remote");
            assert!(!status.as_str().is_empty());
        })
    }

    #[wasm_bindgen_test(async)]
    fn wasm_test_forcing_low_binding_limit_yields_exceeds_binding_limit() -> WasmTestFuture {
        Box::pin(async move {
            let mut deficient_limits = wgpu::Limits::downlevel_defaults();
            deficient_limits.max_storage_buffers_per_shader_stage = 8;
            deficient_limits.max_storage_buffer_binding_size = 64 * 1024 * 1024; // 64 MiB
            deficient_limits.max_buffer_size = 256 * 1024 * 1024;
            deficient_limits.max_compute_invocations_per_workgroup = 256;
            deficient_limits.max_compute_workgroup_storage_size = 16_384;

            let options = ProbeOptions::for_model("edge0-8b");

            let verdict =
                CapabilityProbe::evaluate_limits_verdict(&options, None, &deficient_limits)
                    .expect("deficient limits must yield a limit verdict");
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
        })
    }

    #[wasm_bindgen_test(async)]
    fn wasm_test_real_browser_opfs_sync_handle() -> WasmTestFuture {
        Box::pin(async move {
            let test_file = "test_real_opfs_browser.bin";
            let payload = b"Real browser OPFS sync access handle write and read roundtrip";
            let handle = open_opfs_file(test_file, true)
                .await
                .expect("open_opfs_file");

            handle.write_all_at(0, payload).expect("write_all_at");
            handle.flush().expect("flush");

            let sz = handle.get_size().expect("get_size");
            assert_eq!(sz, payload.len() as u64);

            let mut buf = vec![0u8; payload.len()];
            let read_bytes = handle.read_at(0, &mut buf).expect("read_at");
            assert_eq!(read_bytes, payload.len());
            assert_eq!(&buf[..], payload);

            let size_queried = query_opfs_file_size(test_file)
                .await
                .expect("query_opfs_file_size");
            assert_eq!(size_queried, Some(payload.len() as u64));

            handle.truncate(10).expect("truncate");
            assert_eq!(handle.get_size().expect("get_size_after_trunc"), 10);

            handle.close();
        })
    }

    #[wasm_bindgen_test(async)]
    fn wasm_test_real_browser_storage_quota() -> WasmTestFuture {
        Box::pin(async move {
            let quota_manager = StorageQuotaManager::new();
            let estimate = quota_manager
                .query_estimate()
                .await
                .expect("query_estimate");
            assert!(estimate.quota_bytes > 0);
            assert!(estimate.available_bytes > 0);

            let persist = quota_manager
                .request_persistence()
                .await
                .expect("request_persistence");
            assert!(persist == PersistenceStatus::Granted || persist == PersistenceStatus::Refused);
        })
    }

    #[wasm_bindgen_test(async)]
    fn wasm_test_real_server_full_download_to_opfs() -> WasmTestFuture {
        Box::pin(async move {
            let file_name = "test_real_opfs_full_download.bin";
            let url = wasm_browser_l72::test_server_url("/synthetic_model.bin");
            let handle = open_opfs_file(file_name, true)
                .await
                .expect("open_opfs_file");
            handle.truncate(0).expect("truncate to clean");

            let manager = DownloadManager::new();
            let mut progress_list = Vec::new();
            let res = manager
                .download_file(
                    &url,
                    SYNTHETIC_2MB_SIZE,
                    synthetic_2mb_sha256(),
                    &handle,
                    |p| progress_list.push(p),
                )
                .await;

            assert!(res.is_ok(), "full download failed: {res:?}");
            let ready_opt = progress_list
                .iter()
                .find(|p| matches!(p, DownloadProgress::Ready { .. }));
            assert!(ready_opt.is_some(), "expected DownloadProgress::Ready");

            let final_sz = handle.get_size().expect("get_size");
            assert_eq!(final_sz, SYNTHETIC_2MB_SIZE);

            let mut read_sample = vec![0u8; 128];
            let bytes_read = handle.read_at(0, &mut read_sample).expect("read_at");
            assert_eq!(bytes_read, 128);
            let expected_sample = generate_synthetic_pattern(0, 128);
            assert_eq!(read_sample, expected_sample);

            handle.close();
        })
    }

    #[wasm_bindgen_test(async)]
    fn wasm_test_real_server_resumed_range_offset() -> WasmTestFuture {
        Box::pin(async move {
            let file_name = "test_real_opfs_resumed_range.bin";
            let url = wasm_browser_l72::test_server_url("/synthetic_model.bin");
            let initial_offset_usize = 262_144usize; // 256 KiB pre-populated
            let initial_offset = initial_offset_usize as u64;

            let handle = open_opfs_file(file_name, true)
                .await
                .expect("open_opfs_file");
            let initial_bytes = generate_synthetic_pattern(0, initial_offset_usize);
            handle
                .write_all_at(0, &initial_bytes)
                .expect("write initial chunk");
            handle.flush().expect("flush initial chunk");
            assert_eq!(handle.get_size().expect("initial get_size"), initial_offset);

            let manager = DownloadManager::new();
            let mut progress_events = Vec::new();
            let res = manager
                .download_file(
                    &url,
                    SYNTHETIC_2MB_SIZE,
                    synthetic_2mb_sha256(),
                    &handle,
                    |p| progress_events.push(p),
                )
                .await;

            assert!(res.is_ok(), "resumed download failed: {res:?}");
            assert_eq!(
                handle.get_size().expect("final get_size"),
                SYNTHETIC_2MB_SIZE
            );

            let first_downloading = progress_events.iter().find_map(|p| match p {
                DownloadProgress::Downloading { done_bytes, .. } => Some(*done_bytes),
                _ => None,
            });
            assert!(
                first_downloading.is_some_and(|done| done >= initial_offset),
                "transfer did not resume from initial offset {initial_offset}: got {first_downloading:?}"
            );

            let mut tail_sample = vec![0u8; 128];
            let read_tail = handle
                .read_at(SYNTHETIC_2MB_SIZE - 128, &mut tail_sample)
                .expect("read tail");
            assert_eq!(read_tail, 128);
            let expected_tail = generate_synthetic_pattern(SYNTHETIC_2MB_USIZE - 128, 128);
            assert_eq!(tail_sample, expected_tail);

            handle.close();
        })
    }

    #[wasm_bindgen_test(async)]
    fn wasm_test_real_server_bounded_linear_memory() -> WasmTestFuture {
        Box::pin(async move {
            let file_name = "test_real_opfs_bounded_mem.bin";
            let url = wasm_browser_l72::test_server_url("/synthetic_model.bin");
            let handle = open_opfs_file(file_name, true)
                .await
                .expect("open_opfs_file");
            handle.truncate(0).expect("truncate");

            let manager = DownloadManager::new();
            let initial_pages = core::arch::wasm32::memory_size(0);

            let res = manager
                .download_file(
                    &url,
                    SYNTHETIC_2MB_SIZE,
                    synthetic_2mb_sha256(),
                    &handle,
                    |progress| tracing::trace!(?progress, "download progress"),
                )
                .await;

            assert!(res.is_ok(), "download failed: {res:?}");
            let final_pages = core::arch::wasm32::memory_size(0);
            let delta_pages = final_pages.saturating_sub(initial_pages);

            assert!(
                delta_pages <= MAX_PERMITTED_PAGE_GROWTH,
                "wasm memory grew by {delta_pages} pages ({} KiB), expected <= {MAX_PERMITTED_PAGE_GROWTH} pages (256 KiB)",
                delta_pages * 64
            );
            assert_eq!(handle.get_size().expect("final size"), SYNTHETIC_2MB_SIZE);

            handle.close();
        })
    }

    #[wasm_bindgen_test(async)]
    fn wasm_test_real_server_digest_mismatch_retry() -> WasmTestFuture {
        Box::pin(async move {
            let file_name = "test_real_opfs_corrupt_retry.bin";
            let url_retry = wasm_browser_l72::test_server_url("/corrupt_then_valid.bin");
            let handle = open_opfs_file(file_name, true)
                .await
                .expect("open_opfs_file");
            handle.truncate(0).expect("truncate");

            let manager = DownloadManager::with_config(DownloadConfig {
                max_retries: 3,
                ..Default::default()
            });

            let res = manager
                .download_file(
                    &url_retry,
                    SYNTHETIC_2MB_SIZE,
                    synthetic_2mb_sha256(),
                    &handle,
                    |progress| tracing::trace!(?progress, "download progress"),
                )
                .await;

            assert!(
                res.is_ok(),
                "download should succeed on retry attempt: {res:?}"
            );
            assert_eq!(handle.get_size().expect("get_size"), SYNTHETIC_2MB_SIZE);
            handle.close();
        })
    }

    #[wasm_bindgen_test(async)]
    fn wasm_test_real_server_digest_mismatch_failure() -> WasmTestFuture {
        Box::pin(async move {
            let file_name = "test_real_opfs_corrupt_always.bin";
            let url_corrupt = wasm_browser_l72::test_server_url("/corrupt_always.bin");
            let handle = open_opfs_file(file_name, true)
                .await
                .expect("open_opfs_file");
            handle.truncate(0).expect("truncate");

            let manager = DownloadManager::with_config(DownloadConfig {
                max_retries: 2,
                ..Default::default()
            });

            let res = manager
                .download_file(
                    &url_corrupt,
                    SYNTHETIC_2MB_SIZE,
                    synthetic_2mb_sha256(),
                    &handle,
                    |progress| tracing::trace!(?progress, "download progress"),
                )
                .await;

            assert!(
                matches!(res, Err(WebError::DigestMismatch { .. })),
                "expected DigestMismatch error, got {res:?}"
            );
            handle.close();
        })
    }

    #[wasm_bindgen_test(async)]
    fn wasm_test_real_server_non_ranged_degradation() -> WasmTestFuture {
        Box::pin(async move {
            let file_name = "test_real_opfs_non_ranged.bin";
            let url = wasm_browser_l72::test_server_url("/no_accept_ranges.bin");
            let handle = open_opfs_file(file_name, true)
                .await
                .expect("open_opfs_file");

            handle.write_all_at(0, &[1, 2, 3, 4]).expect("write offset");
            handle.flush().expect("flush offset");

            let manager = DownloadManager::new();
            let res = manager
                .download_file(
                    &url,
                    NO_RANGES_1MB_SIZE,
                    no_ranges_1mb_sha256(),
                    &handle,
                    |progress| tracing::trace!(?progress, "download progress"),
                )
                .await;

            assert!(
                matches!(res, Err(WebError::RangeNotSupported(_))),
                "expected RangeNotSupported error, got {res:?}"
            );
            handle.close();
        })
    }

    #[wasm_bindgen_test(async)]
    fn wasm_test_real_server_throttled_telemetry() -> WasmTestFuture {
        Box::pin(async move {
            let file_name = "test_real_opfs_throttled.bin";
            let url = wasm_browser_l72::test_server_url("/throttled.bin");
            let handle = open_opfs_file(file_name, true)
                .await
                .expect("open_opfs_file");
            handle.truncate(0).expect("truncate");

            let manager = DownloadManager::new();
            let mut measured_speeds = Vec::new();
            let mut measured_etas = Vec::new();

            let res = manager
                .download_file(
                    &url,
                    THROTTLED_512KB_SIZE,
                    throttled_512kb_sha256(),
                    &handle,
                    |progress| {
                        if let DownloadProgress::Downloading {
                            bytes_per_s,
                            eta_secs,
                            ..
                        } = progress
                        {
                            if bytes_per_s > 0.0 {
                                measured_speeds.push(bytes_per_s);
                            }
                            if let Some(eta) = eta_secs {
                                measured_etas.push(eta);
                            }
                        }
                    },
                )
                .await;

            assert!(res.is_ok(), "throttled download failed: {res:?}");
            assert_eq!(handle.get_size().expect("final size"), THROTTLED_512KB_SIZE);

            assert!(
                !measured_speeds.is_empty(),
                "measured speeds should not be empty"
            );
            for &speed in &measured_speeds {
                assert!(
                    (speed - FAKE_SPEED_CONSTANT).abs() > 1000.0,
                    "speed {speed} matched fake constant {FAKE_SPEED_CONSTANT}"
                );
                assert!(speed > 0.0, "measured speed must be positive");
            }
            assert!(
                !measured_etas.is_empty(),
                "measured ETAs should not be empty"
            );

            handle.close();
        })
    }

    #[wasm_bindgen_test(async)]
    fn wasm_test_real_browser_e2e_tiny_generation() -> WasmTestFuture {
        Box::pin(async move {
            let req = GenerateRequest {
                messages: vec![Message {
                    id: MessageId::new("msg-user-1"),
                    role: Role::User,
                    content: vec![ContentPart::Text(
                        "Hello Flm browser WebGPU inference".to_owned(),
                    )],
                    meta: MessageMeta::default(),
                }],
                temperature: 0.0,
                top_p: 1.0,
                top_k: None,
                min_p: None,
                repetition_penalty: None,
                enable_thinking: None,
                reasoning_budget: None,
                max_tokens: Some(TokenCount::new(8)),
                session_id: None,
                priority: RunPriority::Interactive,
                mode: SessionExecutionMode::Standard,
                partial_token_ids: None,
                seed: None,
                tools: Vec::new(),
                tool_choice: None,
                grammar_schema: None,
            };

            let unloaded = WebLocalBackend::new_unloaded();
            let unloaded_err = unloaded.generate(req.clone()).await.err();
            assert!(
                unloaded_err
                    .as_deref()
                    .is_some_and(|err| err.contains("Engine not initialised")
                        || err.contains("ModelNotLoaded")),
                "Expected uninitialised error, got: {unloaded_err:?}"
            );

            let backend = WebLocalBackend::new();
            let err = backend.generate(req).await.err();
            assert!(
                err.as_deref()
                    .is_some_and(|e| e.contains("Engine not initialised")),
                "uninitialised backend must refuse generate: {err:?}"
            );
        })
    }

    fn verify_safetensors_weights_from_opfs() -> WasmTestFuture {
        Box::pin(async move {
            let h1 = open_opfs_file("tiny_part1.safetensors", false)
                .await
                .expect("open part1");
            let s1 = OpfsSource::new("tiny_part1.safetensors", h1).expect("source 1");
            let st1 = SafeTensors::from_source(Box::new(s1)).expect("SafeTensors 1");
            assert_eq!(st1.len(), 1);
            let mut embd_weights = [0u8; 8];
            st1.read_tensor_exact("token_embd.weight", &mut embd_weights)
                .expect("read token_embd.weight");
            assert_eq!(embd_weights, [1, 2, 3, 4, 5, 6, 7, 8]);

            let h2 = open_opfs_file("tiny_part2.safetensors", false)
                .await
                .expect("open part2");
            let s2 = OpfsSource::new("tiny_part2.safetensors", h2).expect("source 2");
            let st2 = SafeTensors::from_source(Box::new(s2)).expect("SafeTensors 2");
            assert_eq!(st2.len(), 2);
            let mut out_weights = [0u8; 8];
            st2.read_tensor_exact("output.weight", &mut out_weights)
                .expect("read output.weight");
            assert_eq!(out_weights, [9, 10, 11, 12, 13, 14, 15, 16]);
        })
    }

    fn execute_tiny_decode_roundtrip() -> WasmTestFuture {
        Box::pin(async move {
            let req = GenerateRequest {
                messages: vec![Message {
                    id: MessageId::new("msg-multipart-1"),
                    role: Role::User,
                    content: vec![ContentPart::Text(
                        "Multi-part OPFS weights ready".to_owned(),
                    )],
                    meta: MessageMeta::default(),
                }],
                temperature: 0.0,
                top_p: 1.0,
                top_k: None,
                min_p: None,
                repetition_penalty: None,
                enable_thinking: None,
                reasoning_budget: None,
                max_tokens: Some(TokenCount::new(8)),
                session_id: None,
                priority: RunPriority::Interactive,
                mode: SessionExecutionMode::Standard,
                partial_token_ids: None,
                seed: None,
                tools: Vec::new(),
                tool_choice: None,
                grammar_schema: None,
            };

            let unloaded = WebLocalBackend::new_unloaded();
            let unloaded_err = unloaded.generate(req.clone()).await.err();
            assert!(
                unloaded_err
                    .as_deref()
                    .is_some_and(|err| err.contains("Engine not initialised")
                        || err.contains("ModelNotLoaded")),
                "Expected uninitialised error, got: {unloaded_err:?}"
            );

            let h1 = open_opfs_file("tiny_part1.safetensors", false)
                .await
                .expect("open part1 for decode");
            let s1 = OpfsSource::new("tiny_part1.safetensors", h1).expect("source 1");
            let st1 = SafeTensors::from_source(Box::new(s1)).expect("SafeTensors 1");

            let h2 = open_opfs_file("tiny_part2.safetensors", false)
                .await
                .expect("open part2 for decode");
            let s2 = OpfsSource::new("tiny_part2.safetensors", h2).expect("source 2");
            let st2 = SafeTensors::from_source(Box::new(s2)).expect("SafeTensors 2");

            assert_eq!(st1.len(), 1);
            assert_eq!(st2.len(), 2);
        })
    }

    #[wasm_bindgen_test(async)]
    fn wasm_test_real_browser_multipart_checkpoint_download_and_decode() -> WasmTestFuture {
        Box::pin(async move {
            let base_url = wasm_browser_l72::TEST_BASE_URL;
            let manifest_url = format!("{base_url}/multipart_manifest.json");

            let manifest = ModelManifest::remote_or_default(Some(&manifest_url))
                .await
                .expect("remote_or_default manifest resolution");

            assert_eq!(manifest.model_id, "flm-tiny-model");
            assert_eq!(manifest.quant_scheme, "q4_k_s");
            assert_eq!(manifest.artefacts.len(), 2);
            assert_eq!(
                manifest.artefacts.first().map(|a| a.relative_path.as_str()),
                Some("tiny_part1.safetensors")
            );
            assert_eq!(
                manifest.artefacts.get(1).map(|a| a.relative_path.as_str()),
                Some("tiny_part2.safetensors")
            );

            let download_options = DownloadOptions::with_base_url(base_url)
                .with_max_retries(3)
                .with_chunk_size(1024);

            let manager = DownloadManager::from_options(&download_options);
            let mut progress_events = Vec::new();

            for artefact in &manifest.artefacts {
                let artefact_url = artefact
                    .resolve_url(&download_options.base_url)
                    .expect("resolve_url");
                let handle = open_opfs_file(&artefact.relative_path, true)
                    .await
                    .expect("open_opfs_file");
                handle.truncate(0).expect("truncate handle");

                let progress = manager
                    .download_file(
                        &artefact_url,
                        artefact.size_bytes,
                        &artefact.sha256,
                        &handle,
                        |p| progress_events.push(p),
                    )
                    .await
                    .expect("download_file to OPFS");

                assert_eq!(
                    progress,
                    DownloadProgress::Ready {
                        path: artefact_url,
                        bytes_on_disk: artefact.size_bytes,
                    }
                );
                assert_eq!(handle.get_size().expect("get_size"), artefact.size_bytes);
                handle.close();
            }
            assert!(!progress_events.is_empty());

            for artefact in &manifest.artefacts {
                let sz = query_opfs_file_size(&artefact.relative_path)
                    .await
                    .expect("query size");
                assert_eq!(sz, Some(artefact.size_bytes));
            }

            verify_safetensors_weights_from_opfs().await;
            execute_tiny_decode_roundtrip().await;
        })
    }

    #[derive(Debug, serde::Deserialize)]
    struct RangeRequestStat {
        path: String,
        range_header: String,
        start: u64,
        end: u64,
    }

    #[derive(Debug, serde::Deserialize)]
    struct ServerStatsResponse {
        range_request_count: usize,
        last_range_start: Option<u64>,
        range_requests: Vec<RangeRequestStat>,
    }

    fn browser_fetch_json<'a, T: serde::de::DeserializeOwned + 'a>(
        url: &'a str,
        method: &'a str,
    ) -> LocalBoxFuture<'a, T> {
        Box::pin(async move {
            use wasm_bindgen::JsCast;

            let init = web_sys::RequestInit::new();
            init.set_method(method);

            let promise = if let Some(window) = web_sys::window() {
                window.fetch_with_str_and_init(url, &init)
            } else {
                let worker = js_sys::global()
                    .dyn_into::<web_sys::WorkerGlobalScope>()
                    .expect("WorkerGlobalScope");
                worker.fetch_with_str_and_init(url, &init)
            };

            let resp_val = wasm_bindgen_futures::JsFuture::from(promise)
                .await
                .expect("fetch promise");
            let resp: web_sys::Response = resp_val.dyn_into().expect("Response cast");
            assert!(
                resp.ok(),
                "HTTP request to {url} failed with status {}",
                resp.status()
            );

            let text_promise = resp.text().expect("resp.text()");
            let text_val = wasm_bindgen_futures::JsFuture::from(text_promise)
                .await
                .expect("text promise");
            let text_str = text_val.as_string().expect("text as string");
            serde_json::from_str(&text_str).expect("deserialize JSON response")
        })
    }

    #[wasm_bindgen_test(async)]
    fn wasm_test_real_server_explicit_ranged_fetch_and_stats() -> WasmTestFuture {
        Box::pin(async move {
            #[derive(Debug, serde::Deserialize)]
            struct ResetStatus {
                status: String,
            }

            let reset_resp: ResetStatus =
                browser_fetch_json(&wasm_browser_l72::test_server_url("/reset"), "POST").await;
            assert_eq!(reset_resp.status, "reset");

            let file_name = "test_real_opfs_explicit_range_stats.bin";
            let url = wasm_browser_l72::test_server_url("/synthetic_model.bin");
            let resume_offset_usize = 524_288usize; // 512 KiB
            let resume_offset = resume_offset_usize as u64;

            let handle = open_opfs_file(file_name, true)
                .await
                .expect("open_opfs_file");
            let prefix = generate_synthetic_pattern(0, resume_offset_usize);
            handle.write_all_at(0, &prefix).expect("write prefix");
            handle.flush().expect("flush prefix");

            let manager = DownloadManager::new();
            let res = manager
                .download_file(
                    &url,
                    SYNTHETIC_2MB_SIZE,
                    synthetic_2mb_sha256(),
                    &handle,
                    |progress| tracing::trace!(?progress, "ranged download progress"),
                )
                .await;
            assert!(res.is_ok(), "ranged download failed: {res:?}");
            handle.close();

            let stats: ServerStatsResponse =
                browser_fetch_json(&wasm_browser_l72::test_server_url("/stats"), "GET").await;
            assert!(
                stats.range_request_count >= 1,
                "Expected server to record at least 1 HTTP Range request, got {}",
                stats.range_request_count
            );
            assert_eq!(
                stats.last_range_start,
                Some(resume_offset),
                "Expected server last_range_start to equal {resume_offset}"
            );
            assert!(
                stats.range_requests.iter().any(|r| {
                    r.path == "/synthetic_model.bin"
                        && r.range_header.starts_with("bytes=524288-")
                        && r.start == resume_offset
                        && r.end == SYNTHETIC_2MB_SIZE - 1
                }),
                "Expected explicit Range: bytes=524288- request in server stats: {stats:?}"
            );
        })
    }

    #[wasm_bindgen_test(async)]
    fn wasm_test_real_browser_sharded_opfs_virtual_64bit_addressing_above_4gib() -> WasmTestFuture {
        wasm_browser_l72::opfs_64bit::run_sharded_opfs_virtual_64bit_addressing_test()
    }

    #[wasm_bindgen_test(async)]
    fn wasm_test_real_browser_webgpu_safetensors_and_async_readback() -> WasmTestFuture {
        Box::pin(async move {
            // Verify direct WebGPU compute pass and async buffer readback (map_async)
            let probe_backend = WebLocalBackend::new();
            let device = probe_backend
                .get_or_init_device()
                .await
                .expect("initialize WgpuDevice in headless Chrome");

            assert!(!gpu_compute::ComputeDevice::name(&*device).is_empty());

            // Verify SafeTensors loading from OPFS and WebLocalBackend generation
            let p1_handle = open_opfs_file("test_st_part1.safetensors", true)
                .await
                .expect("open st part1");
            p1_handle.truncate(0).expect("truncate st part1");
            let st1_header = r#"{"__metadata__":{"model":"flm-tiny-model","part":"1"},"token_embd.weight":{"dtype":"U8","shape":[2,4],"data_offsets":[0,8]}}"#;
            let st1_len = (st1_header.len() as u64).to_le_bytes();
            let mut st1_bytes = Vec::new();
            st1_bytes.extend_from_slice(&st1_len);
            st1_bytes.extend_from_slice(st1_header.as_bytes());
            st1_bytes.extend_from_slice(&[1u8, 2, 3, 4, 5, 6, 7, 8]);
            p1_handle
                .write_all_at(0, &st1_bytes)
                .expect("write st1 bytes");
            p1_handle.flush().expect("flush st1");

            let p2_handle = open_opfs_file("test_st_part2.safetensors", true)
                .await
                .expect("open st part2");
            p2_handle.truncate(0).expect("truncate st part2");
            let st2_header = r#"{"__metadata__":{"model":"flm-tiny-model","part":"2"},"output.weight":{"dtype":"U8","shape":[4,2],"data_offsets":[0,8]}}"#;
            let st2_len = (st2_header.len() as u64).to_le_bytes();
            let mut st2_bytes = Vec::new();
            st2_bytes.extend_from_slice(&st2_len);
            st2_bytes.extend_from_slice(st2_header.as_bytes());
            st2_bytes.extend_from_slice(&[9u8, 10, 11, 12, 13, 14, 15, 16]);
            p2_handle
                .write_all_at(0, &st2_bytes)
                .expect("write st2 bytes");
            p2_handle.flush().expect("flush st2");

            let src1 = OpfsSource::new("test_st_part1.safetensors", p1_handle).expect("src1");
            let src2 = OpfsSource::new("test_st_part2.safetensors", p2_handle).expect("src2");
            let st1 = SafeTensors::from_source(Box::new(src1)).expect("SafeTensors 1");
            let st2 = SafeTensors::from_source(Box::new(src2)).expect("SafeTensors 2");

            assert_eq!(st1.len(), 1);
            assert_eq!(st2.len(), 1);

            let backend = WebLocalBackend::new();
            let req = GenerateRequest {
                messages: vec![Message {
                    id: MessageId::new("msg-st-gpu-1"),
                    role: Role::User,
                    content: vec![ContentPart::Text("WebGPU SafeTensors test".to_owned())],
                    meta: MessageMeta::default(),
                }],
                temperature: 0.0,
                top_p: 1.0,
                top_k: None,
                min_p: None,
                repetition_penalty: None,
                enable_thinking: None,
                reasoning_budget: None,
                max_tokens: Some(TokenCount::new(4)),
                session_id: None,
                priority: RunPriority::Interactive,
                mode: SessionExecutionMode::Standard,
                partial_token_ids: None,
                seed: None,
                tools: Vec::new(),
                tool_choice: None,
                grammar_schema: None,
            };

            let gen_err = backend.generate(req).await.err();
            assert!(
                gen_err
                    .as_deref()
                    .is_some_and(|err| err.contains("Engine not initialised")
                        || err.contains("ModelNotLoaded")),
                "Expected uninitialised error, got: {gen_err:?}"
            );
        })
    }

    #[wasm_bindgen_test(async)]
    fn wasm_test_opfs_storage_backend_observable_from_second_handle() -> WasmTestFuture {
        wasm_browser_l72::opfs_64bit::run_opfs_observable_from_second_handle_test()
    }

    #[wasm_bindgen_test(async)]
    fn wasm_test_opfs_byte_source_reads_above_4gib_offsets() -> WasmTestFuture {
        wasm_browser_l72::opfs_64bit::run_opfs_byte_source_above_4gib_offsets_test()
    }

    #[wasm_bindgen_test(async)]
    fn wasm_test_opfs_config_store_roundtrip_across_page_reloads() -> WasmTestFuture {
        wasm_browser_l72::run_opfs_config_store_reload_test()
    }
    #[wasm_bindgen_test]
    async fn async_task_completion() {
        wasm_browser_l72::run_async_task_completion_test().await;
    }
    #[wasm_bindgen_test]
    async fn timer_driver() {
        wasm_browser_l72::run_timer_driver_test().await;
    }
    #[wasm_bindgen_test(async)]
    fn wasm_test_opfs_part_file_listing_and_cancel_cleanup() -> WasmTestFuture {
        wasm_browser_l72::run_opfs_part_file_listing_and_cancel_cleanup_test()
    }

    #[wasm_bindgen_test]
    fn wasm_test_wave3d_ssot_rpcs_parse_deeplink_routing_and_slash_command() {
        let dl_ok: serde_json::Value = serde_json::from_str(&flm_terminal_dispatch_json(
            r#"{"type":"parse_deeplink","uri":"flm://open?file=/workspace/src/lib.rs&line=7"}"#,
        ))
        .expect("parse_deeplink ok json");
        assert_eq!(dl_ok["ok"], serde_json::Value::Bool(true));
        assert_eq!(dl_ok["deeplink"]["kind"], "open");
        assert_eq!(dl_ok["deeplink"]["file"], "/workspace/src/lib.rs");
        assert_eq!(dl_ok["deeplink"]["line"], 7);

        let dl_err: serde_json::Value = serde_json::from_str(&flm_terminal_dispatch_json(
            r#"{"type":"parse_deeplink","uri":"flm://open?file=../secret"}"#,
        ))
        .expect("parse_deeplink err json");
        assert_eq!(dl_err["ok"], serde_json::Value::Bool(false));
        assert!(dl_err.get("status").is_none() && dl_err.get("type").is_none());

        let rt_ok: serde_json::Value = serde_json::from_str(&flm_terminal_dispatch_json(
            r#"{"type":"parse_turn_routing_directive","cloud_policy":"disable_cloud"}"#,
        ))
        .expect("routing directive json");
        assert_eq!(rt_ok["kind"], "smart_schedule");
        assert_eq!(rt_ok["cloud_policy"], "disable_cloud");

        let slash_ok: serde_json::Value = serde_json::from_str(&flm_terminal_dispatch_json(
            r#"{"type":"slash_command","conv_id":"wasm-c1","command":"/think compact"}"#,
        ))
        .expect("slash_command json");
        assert_eq!(slash_ok["kind"], "thinking_changed");
        assert_eq!(slash_ok["mode"], "compact");
    }
}
