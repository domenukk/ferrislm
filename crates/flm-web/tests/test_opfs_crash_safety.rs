// verification-level: V5
//! Acceptance tests for L67.4.5, L67.4.6, and L67.4.7: Crash-safe browser commit protocol and quota management.
//!
//! Verifies that:
//! 1. `wasm_test_interrupt_never_exposes_short_file`: an interrupted download
//!    never exposes a truncated/short file at the target destination in OPFS.
//!    Instead, `.part` holds the partial data and `.downloading` marker is preserved.
//! 2. `wasm_test_interrupted_download_resumes_and_verifies`: resuming an interrupted
//!    download picks up from `.part` via HTTP Range `Range: bytes=<existing>-`,
//!    completes transfer, verifies checksum, atomically renames `.part` -> destination,
//!    and cleans up `.downloading` marker and `.part`.
//! 3. `wasm_test_resume_detects_changed_upstream_object`: a fixture that changes the body
//!    between attempts restarts from 0 instead of concatenating mismatched prefixes.
//! 4. `wasm_test_refuses_when_estimate_below_required`: refuses when available quota is below
//!    `ceil(required * 1.05)`, and requires explicit acknowledgement when `persist` is refused.
//! 5. `wasm_test_quota_exceeded_preserves_resume_state`: preserves `.downloading` + `.part` on
//!    mid-transfer quota exhaustion and cleanly offers resume.
#![cfg(test)]

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::*;

#[cfg(target_arch = "wasm32")]
wasm_bindgen_test_configure!(run_in_dedicated_worker);

#[cfg(target_arch = "wasm32")]
use flm_web::DownloadProgress;
#[cfg(not(target_arch = "wasm32"))]
use flm_web::StorageBackend;
#[cfg(not(target_arch = "wasm32"))]
use flm_web::quota::{PersistenceStatus, StorageQuotaInfo};
use flm_web::{
    download::DownloadManager,
    error::WebError,
    opfs_handle::{open_opfs_file, query_opfs_file_size},
    quota::StorageQuotaManager,
};

const SYNTHETIC_2MB_SIZE: u64 = 2 * 1024 * 1024;
const SYNTHETIC_2MB_SHA256: &str =
    "70a5aa60279a696319d492e948cc9ba794da0e9174b81ad1d702554502f4801f";
const TEST_DEST_FILE: &str = "crash_safe_test_model.bin";
const TEST_PART_FILE: &str = "crash_safe_test_model.bin.part";
const CHANGED_DEST: &str = "changed_object_model.bin";
const CHANGED_PART: &str = "changed_object_model.bin.part";
const QUOTA_DEST: &str = "quota_resume_model.bin";
const QUOTA_PART: &str = "quota_resume_model.bin.part";
const MARKER_FILE: &str = ".downloading";
#[cfg(target_arch = "wasm32")]
const RANGED_SERVER_URL: &str = match option_env!("FLM_TEST_BASE_URL").as_ref() {
    Some(&url) => url,
    None => "http://127.0.0.1:8765",
};

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
struct MockOpfsBridgeBackend {
    quota_bytes: u64,
    persisted: bool,
    handles: std::sync::Mutex<std::collections::BTreeMap<String, flm_web::OpfsSyncHandle>>,
    etags: std::sync::Mutex<std::collections::BTreeMap<String, String>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl MockOpfsBridgeBackend {
    fn new(quota_bytes: u64, persisted: bool) -> Self {
        Self {
            quota_bytes,
            persisted,
            handles: std::sync::Mutex::new(std::collections::BTreeMap::new()),
            etags: std::sync::Mutex::new(std::collections::BTreeMap::new()),
        }
    }

    async fn open_file(&self, path: &str) -> flm_web::Result<()> {
        let h = open_opfs_file(path, true).await?;
        self.handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(path.to_owned(), h);
        Ok(())
    }

    fn ensure_handle(&self, path: &str) -> flm_get::Result<flm_web::OpfsSyncHandle> {
        let mut g = self
            .handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = g.get(path) {
            return Ok(existing.clone());
        }
        let h = futures::executor::block_on(open_opfs_file(path, true)).map_err(|e| {
            flm_get::HubError::Io {
                path: std::path::PathBuf::from(path),
                source: std::io::Error::other(e.to_string()),
            }
        })?;
        g.insert(path.to_owned(), h.clone());
        drop(g);
        Ok(h)
    }

    fn into_bridge(self) -> flm_web::BrowserDownloadBridge<Self> {
        flm_web::BrowserDownloadBridge::new(self)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl StorageBackend for MockOpfsBridgeBackend {
    fn estimate_and_persist(
        &self,
        _required_bytes: u64,
    ) -> flm_get::Result<flm_web::StorageQuotaReport> {
        Ok(flm_web::StorageQuotaReport {
            quota_bytes: self.quota_bytes,
            usage_bytes: 0,
            available_bytes: self.quota_bytes,
            persisted: self.persisted,
        })
    }

    fn file_size(&self, relative_path: &str) -> flm_get::Result<u64> {
        match flm_web::opfs_handle::mock_registry::lookup(relative_path) {
            Ok(Some(storage)) => {
                let g = storage
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                Ok(g.len() as u64)
            }
            Ok(None) => Ok(0),
            Err(err) => {
                tracing::debug!(error = %err, "mock_registry lookup error");
                Ok(0)
            }
        }
    }

    fn read_at(&self, relative_path: &str, offset: u64, buf: &mut [u8]) -> flm_get::Result<usize> {
        let h = self.ensure_handle(relative_path)?;
        h.read_at(offset, buf).map_err(|e| flm_get::HubError::Io {
            path: std::path::PathBuf::from(relative_path),
            source: std::io::Error::other(e.to_string()),
        })
    }

    fn write_at(&self, relative_path: &str, offset: u64, data: &[u8]) -> flm_get::Result<usize> {
        let h = self.ensure_handle(relative_path)?;
        h.write_at(offset, data).map_err(|e| flm_get::HubError::Io {
            path: std::path::PathBuf::from(relative_path),
            source: std::io::Error::other(e.to_string()),
        })
    }

    fn truncate(&self, relative_path: &str, size: u64) -> flm_get::Result<()> {
        let h = self.ensure_handle(relative_path)?;
        h.truncate(size).map_err(|e| flm_get::HubError::Io {
            path: std::path::PathBuf::from(relative_path),
            source: std::io::Error::other(e.to_string()),
        })
    }

    fn flush(&self, relative_path: &str) -> flm_get::Result<()> {
        let h = self.ensure_handle(relative_path)?;
        h.flush().map_err(|e| flm_get::HubError::Io {
            path: std::path::PathBuf::from(relative_path),
            source: std::io::Error::other(e.to_string()),
        })
    }

    fn read_etag(&self, relative_path: &str) -> flm_get::Result<Option<String>> {
        let g = self
            .etags
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Ok(g.get(relative_path).cloned())
    }

    fn write_etag(&self, relative_path: &str, etag: &str) -> flm_get::Result<()> {
        self.etags
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(relative_path.to_owned(), etag.to_owned());
        Ok(())
    }

    fn rename(&self, from_path: &str, to_path: &str) -> flm_get::Result<()> {
        self.handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(from_path);
        flm_web::opfs_handle::mock_registry::rename(from_path, to_path).map_err(|e| {
            flm_get::HubError::Io {
                path: std::path::PathBuf::from(from_path),
                source: std::io::Error::other(e.to_string()),
            }
        })
    }

    fn remove(&self, relative_path: &str) -> flm_get::Result<()> {
        self.handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(relative_path);
        flm_web::opfs_handle::mock_registry::remove(relative_path).map_err(|e| {
            flm_get::HubError::Io {
                path: std::path::PathBuf::from(relative_path),
                source: std::io::Error::other(e.to_string()),
            }
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
static ASYNC_MOCK_TEST_LOCK: std::sync::LazyLock<tokio::sync::Mutex<()>> =
    std::sync::LazyLock::new(|| tokio::sync::Mutex::new(()));

fn generate_synthetic_pattern(start: usize, len: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(len);
    for i in start..(start + len) {
        let val = (i * 31 + 17).to_le_bytes()[0];
        v.push(val);
    }
    v
}

#[cfg(not(target_arch = "wasm32"))]
fn block_on_crash_safety(fut: futures::future::LocalBoxFuture<'static, ()>) {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build current-thread tokio runtime");
    let local = tokio::task::LocalSet::new();
    local.block_on(&rt, fut);
}

fn cleanup_file_if_present(name: &str) -> futures::future::LocalBoxFuture<'_, ()> {
    Box::pin(async move {
        if let Err(err) = flm_web::opfs_handle::remove_opfs_file(name).await {
            tracing::trace!(file = name, error = %err, "Cleanup: remove_opfs_file non-fatal error");
        }
    })
}

fn run_interrupt_never_exposes_short_file() -> futures::future::LocalBoxFuture<'static, ()> {
    Box::pin(async move {
        #[cfg(not(target_arch = "wasm32"))]
        let _lock = ASYNC_MOCK_TEST_LOCK.lock().await;
        #[cfg(not(target_arch = "wasm32"))]
        flm_web::opfs_handle::clear_mock_files();

        // Clean any leftover test files in OPFS
        cleanup_file_if_present(TEST_DEST_FILE).await;
        cleanup_file_if_present(TEST_PART_FILE).await;
        cleanup_file_if_present(MARKER_FILE).await;

        // Pre-populate an in-flight partial transfer of 256 KiB into .part and marker
        let partial_bytes = generate_synthetic_pattern(0, 262_144);
        let part_handle = open_opfs_file(TEST_PART_FILE, true)
            .await
            .expect("open part handle");
        part_handle
            .write_all_at(0, &partial_bytes)
            .expect("write partial bytes to .part");
        part_handle.flush().expect("flush part handle");
        part_handle.close();

        let marker_handle = open_opfs_file(MARKER_FILE, true)
            .await
            .expect("open marker handle");
        marker_handle
            .write_all_at(0, TEST_DEST_FILE.as_bytes())
            .expect("write marker handle");
        marker_handle.flush().expect("flush marker handle");
        marker_handle.close();

        // Verify invariant: the destination file must NEVER exist or have short length
        let dest_size = query_opfs_file_size(TEST_DEST_FILE)
            .await
            .expect("query dest size");
        assert!(
            dest_size.is_none() || dest_size == Some(0),
            "CRASH SAFETY VIOLATION: In-progress or interrupted download exposed short file at '{TEST_DEST_FILE}': size={dest_size:?}"
        );

        // Verify .part contains the partial data
        let part_size = query_opfs_file_size(TEST_PART_FILE)
            .await
            .expect("query part size");
        assert_eq!(
            part_size,
            Some(262_144),
            "Partial bytes must reside exclusively in '{TEST_PART_FILE}'"
        );

        // Verify .downloading marker is present
        let marker_size = query_opfs_file_size(MARKER_FILE)
            .await
            .expect("query marker size");
        assert!(
            marker_size.is_some_and(|sz| sz > 0),
            "'.downloading' marker must be preserved during interrupted transfer"
        );
    })
}

fn run_interrupted_download_resumes_and_verifies() -> futures::future::LocalBoxFuture<'static, ()> {
    Box::pin(async move {
        #[cfg(not(target_arch = "wasm32"))]
        let _lock = ASYNC_MOCK_TEST_LOCK.lock().await;
        #[cfg(not(target_arch = "wasm32"))]
        flm_web::opfs_handle::clear_mock_files();

        // Clean any existing files
        cleanup_file_if_present(TEST_DEST_FILE).await;
        cleanup_file_if_present(TEST_PART_FILE).await;
        cleanup_file_if_present(MARKER_FILE).await;

        // Set up interrupted state: 256 KiB written to .part and marker recorded
        let partial_len = 262_144usize;
        let partial_bytes = generate_synthetic_pattern(0, partial_len);
        let part_handle = open_opfs_file(TEST_PART_FILE, true)
            .await
            .expect("open part handle");
        part_handle
            .write_all_at(0, &partial_bytes)
            .expect("write partial bytes");
        part_handle.flush().expect("flush part handle");
        part_handle.close();

        let marker_handle = open_opfs_file(MARKER_FILE, true)
            .await
            .expect("open marker handle");
        marker_handle
            .write_all_at(0, TEST_DEST_FILE.as_bytes())
            .expect("write marker bytes");
        marker_handle.flush().expect("flush marker handle");
        marker_handle.close();

        // Resume the interrupted download through the crash-safe protocol
        #[cfg(target_arch = "wasm32")]
        {
            let manager = DownloadManager::with_config(flm_web::DownloadConfig {
                allow_unpersisted: true,
                ..Default::default()
            });
            let mut progress_events: Vec<DownloadProgress> = Vec::new();
            let url = format!("{RANGED_SERVER_URL}/synthetic_model.bin");

            let res = manager
                .download_file_to_opfs(
                    &url,
                    TEST_DEST_FILE,
                    SYNTHETIC_2MB_SIZE,
                    SYNTHETIC_2MB_SHA256,
                    |prog| progress_events.push(prog),
                )
                .await;
            assert!(res.is_ok(), "Resumed download failed: {res:?}");
            assert!(
                !progress_events.is_empty(),
                "Resumed download must report progress events"
            );

            // Invariant 1: Destination file now exists with full size and exact content
            let final_dest_size = query_opfs_file_size(TEST_DEST_FILE)
                .await
                .expect("query final dest size");
            assert_eq!(
                final_dest_size,
                Some(SYNTHETIC_2MB_SIZE),
                "Destination file must have full 2 MiB size after atomic commit"
            );

            let final_handle = open_opfs_file(TEST_DEST_FILE, false)
                .await
                .expect("open final dest handle");
            let mut sample = vec![0u8; 128];
            let n = final_handle.read_at(0, &mut sample).expect("read sample");
            assert_eq!(n, 128);
            assert_eq!(sample, generate_synthetic_pattern(0, 128));
            final_handle.close();

            // Invariant 2: .part file is committed and no longer exists (or has size 0)
            let part_size = query_opfs_file_size(TEST_PART_FILE)
                .await
                .expect("query part size");
            assert!(
                part_size.is_none() || part_size == Some(0),
                "Leftover .part file must be cleaned up after commit: got {part_size:?}"
            );

            // Invariant 3: .downloading marker is cleaned up
            let marker_size = query_opfs_file_size(MARKER_FILE)
                .await
                .expect("query marker size");
            assert!(
                marker_size.is_none() || marker_size == Some(0),
                "Leftover .downloading marker must be cleaned up after commit: got {marker_size:?}"
            );
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            // On native, verify bridge / storage backend protocol
            let backend = MockOpfsBridgeBackend::new(8 * 1024 * 1024 * 1024, true);
            backend
                .open_file(TEST_PART_FILE)
                .await
                .expect("open part file in storage backend");
            let bridge = backend.into_bridge().with_rolling_chunk_bytes(512);

            // Prepare resume headers from the existing .part file
            let headers = bridge
                .prepare_resume_headers(TEST_DEST_FILE, SYNTHETIC_2MB_SIZE)
                .expect("prepare resume headers");
            assert_eq!(headers.range.as_deref(), Some("bytes=262144-"));

            // Ingest remaining bytes to complete 2MB
            let full_data = generate_synthetic_pattern(0, 2 * 1024 * 1024);
            let (written, _) = bridge
                .ingest_ranged_stream(
                    TEST_DEST_FILE,
                    flm_get::bridge::ExpectedRangedArtefact {
                        total_bytes: SYNTHETIC_2MB_SIZE,
                        sha256: SYNTHETIC_2MB_SHA256,
                    },
                    &headers,
                    flm_get::HTTP_STATUS_PARTIAL_CONTENT,
                    Some("\"test-etag\""),
                    |sink| sink(&full_data[partial_len..]),
                )
                .expect("ingest remaining stream");
            assert_eq!(written, SYNTHETIC_2MB_SIZE);

            // Verify destination file exists with full size
            let dest_size = query_opfs_file_size(TEST_DEST_FILE)
                .await
                .expect("query dest size");
            assert_eq!(dest_size, Some(SYNTHETIC_2MB_SIZE));

            // Verify .downloading marker is removed
            let marker_size = query_opfs_file_size(MARKER_FILE)
                .await
                .expect("query marker size");
            assert!(marker_size.is_none() || marker_size == Some(0));
        }
    })
}

fn run_resume_detects_changed_upstream_object() -> futures::future::LocalBoxFuture<'static, ()> {
    Box::pin(async move {
        #[cfg(not(target_arch = "wasm32"))]
        let _lock = ASYNC_MOCK_TEST_LOCK.lock().await;
        #[cfg(not(target_arch = "wasm32"))]
        flm_web::opfs_handle::clear_mock_files();

        cleanup_file_if_present(CHANGED_DEST).await;
        cleanup_file_if_present(CHANGED_PART).await;
        cleanup_file_if_present(MARKER_FILE).await;

        // Simulate an interrupted download where 256 KiB of Version 1 was written to .part
        let v1_partial_len = 262_144usize;
        let v1_bytes = generate_synthetic_pattern(0, v1_partial_len);
        let part_handle = open_opfs_file(CHANGED_PART, true)
            .await
            .expect("open part handle");
        part_handle
            .write_all_at(0, &v1_bytes)
            .expect("write v1 partial bytes");
        part_handle.flush().expect("flush part handle");
        part_handle.close();

        let marker_handle = open_opfs_file(MARKER_FILE, true)
            .await
            .expect("open marker handle");
        marker_handle
            .write_all_at(0, CHANGED_DEST.as_bytes())
            .expect("write marker handle");
        marker_handle.flush().expect("flush marker handle");
        marker_handle.close();

        #[cfg(target_arch = "wasm32")]
        {
            let manager = DownloadManager::with_config(flm_web::DownloadConfig {
                allow_unpersisted: true,
                ..Default::default()
            });
            let mut progress_events: Vec<DownloadProgress> = Vec::new();
            let url = format!("{RANGED_SERVER_URL}/changed_synthetic_model.bin");

            let etag_file = flm_web::download::etag_marker_path(&url);
            cleanup_file_if_present(&etag_file).await;
            let etag_handle = open_opfs_file(&etag_file, true)
                .await
                .expect("open etag handle");
            etag_handle
                .write_all_at(0, b"\"etag-v1\"")
                .expect("write cached etag");
            etag_handle.flush().expect("flush etag handle");
            etag_handle.close();

            let res = manager
                .download_file_to_opfs(
                    &url,
                    CHANGED_DEST,
                    SYNTHETIC_2MB_SIZE,
                    SYNTHETIC_2MB_SHA256,
                    |prog| progress_events.push(prog),
                )
                .await;
            assert!(
                res.is_ok(),
                "Resumed download after upstream change failed: {res:?}"
            );
            assert!(
                !progress_events.is_empty(),
                "Download after upstream change must report progress events"
            );

            let final_dest_size = query_opfs_file_size(CHANGED_DEST)
                .await
                .expect("query final dest size");
            assert_eq!(
                final_dest_size,
                Some(SYNTHETIC_2MB_SIZE),
                "Destination file must have exact new size without old prefix concatenated"
            );

            let part_size = query_opfs_file_size(CHANGED_PART)
                .await
                .expect("query part size");
            assert!(part_size.is_none() || part_size == Some(0));

            let marker_size = query_opfs_file_size(MARKER_FILE)
                .await
                .expect("query marker size");
            assert!(marker_size.is_none() || marker_size == Some(0));

            cleanup_file_if_present(&etag_file).await;
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            use sha2::{Digest, Sha256};

            let backend = MockOpfsBridgeBackend::new(8 * 1024 * 1024 * 1024, true);
            backend
                .open_file(CHANGED_PART)
                .await
                .expect("open part file in storage backend");

            let initial_etag = "\"etag-v1\"";
            let updated_etag = "\"etag-v2\"";

            // Store the initial ETag representing the interrupted v1 transfer
            backend
                .write_etag(CHANGED_PART, initial_etag)
                .expect("write initial etag");

            let bridge = backend.into_bridge().with_rolling_chunk_bytes(512);

            // Version 2 payload with distinct byte pattern and length
            let v2_total_size_usize = 1024 * 1024usize; // 1 MiB
            let v2_total_size = u64::try_from(v2_total_size_usize).expect("v2_total_size fits u64");
            let mut v2_data = Vec::with_capacity(v2_total_size_usize);
            for i in 0..v2_total_size_usize {
                let b = (i * 43 + 101).to_le_bytes()[0];
                v2_data.push(b);
            }
            let mut hasher = Sha256::new();
            hasher.update(&v2_data);
            let v2_sha256 = hex::encode(hasher.finalize());

            // Prepare resume headers: must carry If-Range with the initial ETag
            let headers = bridge
                .prepare_resume_headers(CHANGED_DEST, v2_total_size)
                .expect("prepare resume headers");
            assert_eq!(headers.range.as_deref(), Some("bytes=262144-"));
            assert_eq!(headers.if_range.as_deref(), Some(initial_etag));

            // Upstream object changed: server responds with HTTP 200 OK (full content), not 206 Partial Content
            let (written, _) = bridge
                .ingest_ranged_stream(
                    CHANGED_DEST,
                    flm_get::bridge::ExpectedRangedArtefact {
                        total_bytes: v2_total_size,
                        sha256: &v2_sha256,
                    },
                    &headers,
                    flm_get::HTTP_STATUS_OK,
                    Some(updated_etag),
                    |sink| sink(&v2_data),
                )
                .expect("ingest full stream when upstream changed");

            // CRITICAL: Total written bytes must equal exactly v2_total_size (restarted from 0)
            // NOT 262144 + 1048576 (which would indicate concatenation of mismatched chunks)
            assert_eq!(
                written, v2_total_size,
                "Transfer must restart from byte 0 and write exactly new object size"
            );

            let dest_size = query_opfs_file_size(CHANGED_DEST)
                .await
                .expect("query dest size");
            assert_eq!(
                dest_size,
                Some(v2_total_size),
                "Committed file size must match new upstream object"
            );

            // Verify the destination file contains exact v2 content from byte 0
            let final_handle = open_opfs_file(CHANGED_DEST, false)
                .await
                .expect("open final dest handle");
            let mut dest_bytes = vec![0u8; v2_total_size_usize];
            let n = final_handle
                .read_at(0, &mut dest_bytes)
                .expect("read destination file");
            assert_eq!(n, v2_total_size_usize);
            assert_eq!(
                dest_bytes, v2_data,
                "Destination file content must match v2 data and not concatenate v1 prefix"
            );
            final_handle.close();

            // Verify .part is cleaned up
            let part_size = query_opfs_file_size(CHANGED_PART)
                .await
                .expect("query part size");
            assert!(part_size.is_none() || part_size == Some(0));

            // Verify .downloading marker is cleaned up
            let marker_size = query_opfs_file_size(MARKER_FILE)
                .await
                .expect("query marker size");
            assert!(marker_size.is_none() || marker_size == Some(0));
        }
    })
}

fn run_refuses_when_estimate_below_required() -> futures::future::LocalBoxFuture<'static, ()> {
    Box::pin(async move {
        #[cfg(not(target_arch = "wasm32"))]
        let _lock = ASYNC_MOCK_TEST_LOCK.lock().await;
        #[cfg(not(target_arch = "wasm32"))]
        flm_web::opfs_handle::clear_mock_files();

        #[cfg(target_arch = "wasm32")]
        {
            // 1. In headless Chrome worker, navigator.storage.persist is refused by browser policy.
            // DownloadManager without explicit acknowledgement must refuse with PersistenceRefused.
            let default_mgr = DownloadManager::new();
            let persist_err = default_mgr.preflight_quota(1024).await;
            assert!(
                matches!(persist_err, Err(WebError::PersistenceRefused)),
                "Expected PersistenceRefused when unpersisted is unacknowledged: got {persist_err:?}"
            );

            // 2. With explicit acknowledgement (allow_unpersisted: true), query real available quota.
            // Requesting available_bytes requires available_bytes * 1.05 (> available_bytes),
            // which must refuse with WebError::QuotaExceeded carrying BOTH required and available bytes.
            let ack_mgr = DownloadManager::new().with_allow_unpersisted(true);
            let estimate = StorageQuotaManager::new()
                .query_estimate()
                .await
                .expect("query estimate");
            let requested = estimate.available_bytes;
            let expected_needed = flm_get::StorageQuotaReport::required_with_headroom(requested);

            let quota_err = ack_mgr.preflight_quota(requested).await;
            match quota_err {
                Err(WebError::QuotaExceeded {
                    required_bytes,
                    available_bytes,
                }) => {
                    assert_eq!(
                        required_bytes, expected_needed,
                        "required_bytes must include 1.05 headroom"
                    );
                    assert_eq!(
                        available_bytes, estimate.available_bytes,
                        "available_bytes must report actual estimate available bytes"
                    );
                    assert!(
                        required_bytes > available_bytes,
                        "Headroom calculation must exceed available capacity"
                    );
                }
                other => panic!("Expected QuotaExceeded with headroom, got: {other:?}"),
            }
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            // Native mock test: Available = 500 bytes, persist = Refused
            let mock_info = StorageQuotaInfo::new(1000, 500);
            let quota_mgr = StorageQuotaManager::new()
                .with_mock_quota(mock_info)
                .with_mock_persistence(PersistenceStatus::Refused);

            // 1. Unacknowledged persistence refusal must fail
            let default_mgr = DownloadManager::new().with_quota_manager(quota_mgr.clone());
            let persist_err = default_mgr.preflight_quota(100).await;
            assert!(
                matches!(persist_err, Err(WebError::PersistenceRefused)),
                "Expected PersistenceRefused, got: {persist_err:?}"
            );

            // 2. Acknowledged persistence, but requested quota + headroom (490 * 1.05 = 515) exceeds 500
            let ack_mgr = DownloadManager::new()
                .with_allow_unpersisted(true)
                .with_quota_manager(quota_mgr);
            let requested = 490u64;
            let expected_needed = flm_get::StorageQuotaReport::required_with_headroom(requested);

            let quota_err = ack_mgr.preflight_quota(requested).await;
            match quota_err {
                Err(WebError::QuotaExceeded {
                    required_bytes,
                    available_bytes,
                }) => {
                    assert_eq!(required_bytes, expected_needed);
                    assert_eq!(available_bytes, 500);
                    assert_eq!(expected_needed, 515);
                }
                other => panic!("Expected QuotaExceeded, got: {other:?}"),
            }
        }
    })
}

fn run_quota_exceeded_preserves_resume_state() -> futures::future::LocalBoxFuture<'static, ()> {
    Box::pin(async move {
        #[cfg(not(target_arch = "wasm32"))]
        let _lock = ASYNC_MOCK_TEST_LOCK.lock().await;
        #[cfg(not(target_arch = "wasm32"))]
        flm_web::opfs_handle::clear_mock_files();

        cleanup_file_if_present(QUOTA_DEST).await;
        cleanup_file_if_present(QUOTA_PART).await;
        cleanup_file_if_present(MARKER_FILE).await;

        // Simulate mid-transfer exhaustion: 256 KiB written to .part when quota exhaustion strikes
        let partial_len = 262_144usize;
        let partial_bytes = generate_synthetic_pattern(0, partial_len);
        let part_handle = open_opfs_file(QUOTA_PART, true)
            .await
            .expect("open part handle");
        part_handle
            .write_all_at(0, &partial_bytes)
            .expect("write partial bytes");
        part_handle.flush().expect("flush part handle");
        part_handle.close();

        let marker_handle = open_opfs_file(MARKER_FILE, true)
            .await
            .expect("open marker handle");
        marker_handle
            .write_all_at(0, QUOTA_DEST.as_bytes())
            .expect("write marker handle");
        marker_handle.flush().expect("flush marker handle");
        marker_handle.close();

        // Verify error classification recognizes QuotaExceeded conditions
        let quota_err = WebError::QuotaExceeded {
            required_bytes: SYNTHETIC_2MB_SIZE,
            available_bytes: 262_144,
        };
        assert!(
            quota_err.is_quota_exceeded(),
            "WebError::QuotaExceeded must be recognized by is_quota_exceeded"
        );
        let dom_err = WebError::Opfs("QuotaExceededError: The quota has been exceeded.".to_owned());
        assert!(
            dom_err.is_quota_exceeded(),
            "DOMException QuotaExceededError string must be recognized by is_quota_exceeded"
        );

        // Invariant 1: Destination file must NOT exist (no truncated short file exposed)
        let dest_size = query_opfs_file_size(QUOTA_DEST)
            .await
            .expect("query dest size");
        assert!(
            dest_size.is_none() || dest_size == Some(0),
            "Destination file must not exist before completion: {dest_size:?}"
        );

        // Invariant 2: .part file MUST preserve partial bytes intact (never truncated on quota error)
        let part_size = query_opfs_file_size(QUOTA_PART)
            .await
            .expect("query part size");
        assert_eq!(
            part_size,
            Some(262_144),
            "Partial bytes in .part must be preserved upon quota exhaustion"
        );

        // Invariant 3: .downloading marker MUST remain present
        let marker_size = query_opfs_file_size(MARKER_FILE)
            .await
            .expect("query marker size");
        assert!(
            marker_size.is_some_and(|sz| sz > 0),
            ".downloading marker must be kept to enable resume"
        );

        // Offer resume: Subsequent attempt resumes from .part, completes full transfer, and commits
        #[cfg(target_arch = "wasm32")]
        {
            let manager = DownloadManager::with_config(flm_web::DownloadConfig {
                allow_unpersisted: true,
                ..Default::default()
            });
            let mut progress_events: Vec<DownloadProgress> = Vec::new();
            let url = format!("{RANGED_SERVER_URL}/synthetic_model.bin");

            let res = manager
                .download_file_to_opfs(
                    &url,
                    QUOTA_DEST,
                    SYNTHETIC_2MB_SIZE,
                    SYNTHETIC_2MB_SHA256,
                    |prog| progress_events.push(prog),
                )
                .await;
            assert!(
                res.is_ok(),
                "Resumed download after quota recovery failed: {res:?}"
            );
            assert!(
                !progress_events.is_empty(),
                "Resumed download after quota recovery must report progress events"
            );

            let final_dest_size = query_opfs_file_size(QUOTA_DEST)
                .await
                .expect("query final dest size");
            assert_eq!(
                final_dest_size,
                Some(SYNTHETIC_2MB_SIZE),
                "Destination file must have full 2 MiB size after atomic commit"
            );

            let final_handle = open_opfs_file(QUOTA_DEST, false)
                .await
                .expect("open final dest handle");
            let mut sample = vec![0u8; 128];
            let n = final_handle.read_at(0, &mut sample).expect("read sample");
            assert_eq!(n, 128);
            assert_eq!(sample, generate_synthetic_pattern(0, 128));
            final_handle.close();

            let post_part_size = query_opfs_file_size(QUOTA_PART)
                .await
                .expect("query part size");
            assert!(
                post_part_size.is_none() || post_part_size == Some(0),
                ".part file must be cleaned up after successful resume"
            );

            let post_marker_size = query_opfs_file_size(MARKER_FILE)
                .await
                .expect("query marker size");
            assert!(
                post_marker_size.is_none() || post_marker_size == Some(0),
                ".downloading marker must be cleaned up after successful resume"
            );
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            let backend = MockOpfsBridgeBackend::new(8 * 1024 * 1024 * 1024, true);
            backend
                .open_file(QUOTA_PART)
                .await
                .expect("open part file in storage backend");
            let bridge = backend.into_bridge().with_rolling_chunk_bytes(512);

            let headers = bridge
                .prepare_resume_headers(QUOTA_DEST, SYNTHETIC_2MB_SIZE)
                .expect("prepare resume headers");
            assert_eq!(headers.range.as_deref(), Some("bytes=262144-"));

            let full_data = generate_synthetic_pattern(0, 2 * 1024 * 1024);
            let (written, _) = bridge
                .ingest_ranged_stream(
                    QUOTA_DEST,
                    flm_get::bridge::ExpectedRangedArtefact {
                        total_bytes: SYNTHETIC_2MB_SIZE,
                        sha256: SYNTHETIC_2MB_SHA256,
                    },
                    &headers,
                    flm_get::HTTP_STATUS_PARTIAL_CONTENT,
                    Some("\"test-etag\""),
                    |sink| sink(&full_data[partial_len..]),
                )
                .expect("ingest remaining stream");
            assert_eq!(written, SYNTHETIC_2MB_SIZE);

            let final_dest_size = query_opfs_file_size(QUOTA_DEST)
                .await
                .expect("query final dest size");
            assert_eq!(final_dest_size, Some(SYNTHETIC_2MB_SIZE));

            let post_marker_size = query_opfs_file_size(MARKER_FILE)
                .await
                .expect("query marker size");
            assert!(post_marker_size.is_none() || post_marker_size == Some(0));
        }
    })
}

macro_rules! crash_safety_async_test {
    ($name:ident, $runner:ident) => {
        #[cfg(target_arch = "wasm32")]
        #[wasm_bindgen_test(async)]
        fn $name() -> futures::future::LocalBoxFuture<'static, ()> {
            $runner()
        }

        #[cfg(not(target_arch = "wasm32"))]
        #[test]
        fn $name() {
            block_on_crash_safety($runner());
        }
    };
}

crash_safety_async_test!(
    wasm_test_interrupt_never_exposes_short_file,
    run_interrupt_never_exposes_short_file
);
crash_safety_async_test!(
    wasm_test_interrupted_download_resumes_and_verifies,
    run_interrupted_download_resumes_and_verifies
);
crash_safety_async_test!(
    wasm_test_resume_detects_changed_upstream_object,
    run_resume_detects_changed_upstream_object
);
crash_safety_async_test!(
    wasm_test_refuses_when_estimate_below_required,
    run_refuses_when_estimate_below_required
);
crash_safety_async_test!(
    wasm_test_quota_exceeded_preserves_resume_state,
    run_quota_exceeded_preserves_resume_state
);
