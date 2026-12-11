// verification-level: V5
#![forbid(unsafe_code)]
#![cfg(test)]
//! Behavioral V5 tests for Track `L177.B.2`:
//! Browser WASM `OpfsHandleMultiplexer::register_sync_handle`, deterministic `close_file` /
//! `close_all` / `Drop` cleanup, and `WorkerHost` OPFS handle release across model switches.

#[cfg(not(target_arch = "wasm32"))]
mod native_lifecycle_tests {
    use std::sync::{Arc, Mutex};

    use flm_web::{
        OPFS_READ_CHUNK_ALIGNMENT_BYTES, OPFS_WRITE_QUANTUM_BYTES, OpfsHandleMultiplexer,
        OpfsIoPriority, OpfsSyncHandle, StreamingBundleIngestor, WorkerHost, WorkerRequest,
        WorkerResponse, clear_mock_files, lock_mock_test, register_mock_file,
    };
    use gpu_compute::{BufferHandle, DeviceBuffer, DeviceError};

    const PRE_REGISTERED_FILE: &str = "pre_registered_not_in_mock_registry.safetensors";
    const SHARD_A: &str = "model-00001-of-00002.safetensors";
    const SHARD_B: &str = "model-00002-of-00002.safetensors";
    const MODEL_ALPHA_REPO: &str = "test-org/model-alpha";
    const MODEL_ALPHA_SHARD_KEY: &str = "test-org__model-alpha__model.safetensors";
    const MODEL_BETA_REPO: &str = "test-org/model-beta";
    const MODEL_BETA_SHARD_KEY: &str = "test-org__model-beta__model.safetensors";
    const TEST_RING_BYTES: usize = 64 * 1024;
    const TEST_BUNDLE_BYTES: usize = 16 * 1024;

    #[derive(Debug)]
    struct MemDeviceBuffer {
        handle: BufferHandle,
        data: Mutex<Vec<u8>>,
    }

    impl MemDeviceBuffer {
        fn new(id: u64, len: usize) -> Self {
            Self {
                handle: BufferHandle(id),
                data: Mutex::new(vec![0u8; len]),
            }
        }
    }

    impl DeviceBuffer for MemDeviceBuffer {
        fn as_any(&self) -> &dyn core::any::Any {
            self
        }

        fn handle(&self) -> BufferHandle {
            self.handle
        }

        fn size_bytes(&self) -> u64 {
            let guard = match self.data.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard.len() as u64
        }

        fn write_bytes(&self, offset: u64, src: &[u8]) -> Result<(), DeviceError> {
            let mut guard = match self.data.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let start = usize::try_from(offset).map_err(|e| DeviceError::Backend {
                message: e.to_string(),
            })?;
            let end = start.saturating_add(src.len());
            let cap = guard.len() as u64;
            let dst = guard.get_mut(start..end).ok_or(DeviceError::OutOfBounds {
                offset,
                size: src.len() as u64,
                buffer_size: cap,
            })?;
            dst.copy_from_slice(src);
            drop(guard);
            Ok(())
        }

        fn read_bytes(&self, offset: u64, out: &mut [u8]) -> Result<(), DeviceError> {
            let guard = match self.data.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let start = usize::try_from(offset).map_err(|e| DeviceError::Backend {
                message: e.to_string(),
            })?;
            let end = start.saturating_add(out.len());
            let cap = guard.len() as u64;
            let src = guard.get(start..end).ok_or(DeviceError::OutOfBounds {
                offset,
                size: out.len() as u64,
                buffer_size: cap,
            })?;
            out.copy_from_slice(src);
            drop(guard);
            Ok(())
        }
    }

    #[test]
    fn register_sync_handle_populates_multiplexer_without_open_opfs_file_sync()
    -> flm_web::Result<()> {
        let test_guard = lock_mock_test();
        clear_mock_files();

        // `PRE_REGISTERED_FILE` is intentionally NOT registered in `mock_registry`, proving
        // `register_sync_handle` populates both `cached_handles` and `WORKER_RC_HANDLES`
        // without invoking `open_opfs_file_sync` (which fails on `wasm32`).
        let mut initial = vec![0x3Cu8; TEST_BUNDLE_BYTES];
        initial.resize(TEST_BUNDLE_BYTES + OPFS_WRITE_QUANTUM_BYTES, 0x00);
        let handle = OpfsSyncHandle::new_mock(initial);
        assert!(!handle.is_closed());

        let mux = Arc::new(OpfsHandleMultiplexer::new());
        mux.register_sync_handle(PRE_REGISTERED_FILE, handle.clone());
        assert!(mux.has_cached_handle(PRE_REGISTERED_FILE));
        assert_eq!(mux.create_sync_access_handle_count(), 1);
        assert_eq!(
            mux.create_sync_access_handle_count_for_path(PRE_REGISTERED_FILE),
            1
        );

        let ingestor = StreamingBundleIngestor::new(PRE_REGISTERED_FILE, Arc::clone(&mux));
        let quantum_payload = vec![0xA5u8; OPFS_WRITE_QUANTUM_BYTES];
        let written = ingestor.flush_strip(TEST_BUNDLE_BYTES as u64, &quantum_payload)?;
        assert_eq!(written, OPFS_WRITE_QUANTUM_BYTES);

        let dst_buf = MemDeviceBuffer::new(1, TEST_BUNDLE_BYTES);
        let mut stage_buf = vec![0u8; TEST_RING_BYTES.min(TEST_BUNDLE_BYTES)];
        let read_n = mux.read_p0_repair_shared(PRE_REGISTERED_FILE, 0, &mut stage_buf)?;
        assert_eq!(read_n, TEST_BUNDLE_BYTES);
        dst_buf
            .write_bytes(0, &stage_buf)
            .expect("write P0 repair stream to VRAM buffer");

        let mut verify_vram = vec![0u8; TEST_BUNDLE_BYTES];
        dst_buf
            .read_bytes(0, &mut verify_vram)
            .expect("read back VRAM buffer");
        assert!(verify_vram.iter().all(|&b| b == 0x3C));
        assert_eq!(mux.create_sync_access_handle_count(), 1);

        mux.close_file(PRE_REGISTERED_FILE)?;
        assert!(!mux.has_cached_handle(PRE_REGISTERED_FILE));
        assert!(handle.is_closed());
        assert!(handle.read_at(0, &mut [0u8; 8]).is_err());

        drop(test_guard);
        Ok(())
    }

    #[test]
    fn close_file_close_all_and_drop_isolate_owned_handles_and_reject_active_locks()
    -> flm_web::Result<()> {
        let test_guard = lock_mock_test();
        clear_mock_files();

        let handle_a = OpfsSyncHandle::new_mock(vec![0x11u8; OPFS_READ_CHUNK_ALIGNMENT_BYTES]);
        let handle_b = OpfsSyncHandle::new_mock(vec![0x22u8; OPFS_READ_CHUNK_ALIGNMENT_BYTES]);
        let mux = OpfsHandleMultiplexer::new();
        mux.register_sync_handle(SHARD_A, handle_a.clone());
        mux.register_sync_handle(SHARD_B, handle_b.clone());

        {
            let active_guard = mux.acquire_handle(SHARD_A, OpfsIoPriority::CriticalRepair)?;
            assert!(mux.close_file(SHARD_A).is_err());
            assert!(mux.close_all().is_err());
            let mut probe = [0u8; 16];
            assert_eq!(active_guard.read_at(0, &mut probe)?, 16);
            assert_eq!(probe, [0x11u8; 16]);
        }

        // Closing SHARD_A leaves SHARD_B open and operational.
        mux.close_file(SHARD_A)?;
        assert!(handle_a.is_closed());
        assert!(!handle_b.is_closed());
        assert!(!mux.has_cached_handle(SHARD_A));
        assert!(mux.has_cached_handle(SHARD_B));

        let mut buf_b = [0u8; 16];
        assert_eq!(mux.read_p0_repair_shared(SHARD_B, 0, &mut buf_b)?, 16);
        assert_eq!(buf_b, [0x22u8; 16]);

        mux.close_all()?;
        assert!(handle_b.is_closed());
        assert!(!mux.has_cached_handle(SHARD_B));

        // Verify Drop on one multiplexer closes ONLY its owned handles without closing a sibling's.
        let kept_handle = OpfsSyncHandle::new_mock(vec![0x44u8; 64]);
        let dropped_handle = OpfsSyncHandle::new_mock(vec![0x55u8; 64]);
        let mux_kept = OpfsHandleMultiplexer::new();
        mux_kept.register_sync_handle("kept.safetensors", kept_handle.clone());
        {
            let mux_temp = OpfsHandleMultiplexer::new();
            mux_temp.register_sync_handle("temp.safetensors", dropped_handle.clone());
            assert!(!dropped_handle.is_closed());
        }
        assert!(
            dropped_handle.is_closed(),
            "Dropping OpfsHandleMultiplexer must close its owned handles"
        );
        assert!(
            !kept_handle.is_closed(),
            "Dropping a temporary multiplexer must not close another multiplexer's handles"
        );
        drop(mux_kept);
        assert!(kept_handle.is_closed());

        drop(test_guard);
        Ok(())
    }

    #[tokio::test]
    async fn worker_host_release_and_model_switch_deterministically_close_opfs_handles()
    -> flm_web::Result<()> {
        let test_guard = lock_mock_test();
        clear_mock_files();

        register_mock_file(MODEL_ALPHA_SHARD_KEY, vec![0xAAu8; 256]);
        register_mock_file(MODEL_BETA_SHARD_KEY, vec![0xBBu8; 256]);

        let alpha_handle = OpfsSyncHandle::new_mock(vec![0xAAu8; 256]);
        let mux = OpfsHandleMultiplexer::new();
        mux.register_sync_handle(MODEL_ALPHA_SHARD_KEY, alpha_handle.clone());
        assert!(!alpha_handle.is_closed());

        let mut host = WorkerHost::new();
        assert_ne!(MODEL_ALPHA_REPO, MODEL_BETA_REPO);
        // Attempting to initialize `MODEL_BETA_REPO` triggers `release_backend()` before
        // verifying the new model directory, which must close `alpha_handle` deterministically.
        let mut responses = Vec::new();
        let init_beta = host
            .handle_request(
                WorkerRequest::Initialize {
                    model_name: MODEL_BETA_REPO.to_owned(),
                    max_context_length: Some(256),
                },
                |resp| responses.push(resp),
            )
            .await;
        assert!(
            init_beta.is_err(),
            "unverified beta repo fails manifest check after releasing prior backend"
        );
        assert!(matches!(
            responses.as_slice(),
            [WorkerResponse::InitResult {
                success: false,
                error: Some(_),
            }]
        ));
        assert!(
            alpha_handle.is_closed(),
            "WorkerHost model switch / release_backend must close prior worker OPFS handles"
        );

        // Also verify DeleteOpfsModel closes any cached worker handles for that repo even when not mounted.
        let beta_handle = OpfsSyncHandle::new_mock(vec![0xBBu8; 256]);
        mux.register_sync_handle(MODEL_BETA_SHARD_KEY, beta_handle.clone());
        assert!(!beta_handle.is_closed());

        let mut del_responses = Vec::new();
        host.handle_request(
            WorkerRequest::DeleteOpfsModel {
                request_id: 77,
                repo_id: MODEL_BETA_REPO.to_owned(),
            },
            |resp| del_responses.push(resp),
        )
        .await?;
        assert!(matches!(
            del_responses.as_slice(),
            [WorkerResponse::ModelDeleted { request_id: 77, .. }]
        ));
        assert!(
            beta_handle.is_closed(),
            "DeleteOpfsModel must close cached worker OPFS handles before removing files"
        );

        drop(test_guard);
        Ok(())
    }
}

#[test]
fn multiplexer_close_all_on_empty_instance_succeeds_cross_target() -> flm_web::Result<()> {
    let mux = flm_web::OpfsHandleMultiplexer::new();
    assert!(!mux.has_cached_handle("missing.safetensors"));
    mux.close_file("missing.safetensors")?;
    mux.close_all()?;
    let call = flm_agent::ToolCallDelta {
        id: flm_agent::ToolCallId::new("call_1"),
        index: 0,
        name: Some("nonexistent_tool".to_owned()),
        arguments_delta: "{invalid_json".to_owned(),
        arguments_buffer: "{invalid_json".to_owned(),
        is_complete: true,
        parsed_arguments: None,
    };
    let rpc_out = flm_web::WorkerHost::execute_parsed_browser_tool_calls(42, &[call]);
    assert_eq!(rpc_out.len(), 1);
    Ok(())
}
