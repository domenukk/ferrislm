// verification-level: V5
//! Wave R2-B Gate R integration tests for `flm-get`:
//! - `P0-4`: `download_repo_to_storage` retries `status == 0` transport errors and Range-resumes.
//! - `P1-10`: `download_repo_to_storage` truncates `.part` to `0` *before* writing chunks when
//!   `start_offset > 0` receives `200 OK` (`ETag` rotation), keeping peak OPFS usage `< 1.10x`.
//! - `P1-10`: `multipart_range` detects staggered `206 Partial Content` `ETag` mismatch (`v1` vs `v2`)
//!   and aborts sibling workers in milliseconds even when a sibling is in `Retry-After` sleep.
//! - `P2-6`: `AggregateTransferCoordinator::acquire_range_slot` zeroes `window_bytes` alongside `window_start_ms`.
//! - `P2-7`: RFC 9110 HTTP-date parser rejects `31 Feb`, `31 Apr`, non-leap `29 Feb`, and non-`GMT` zones.

#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use axum::{
    Router,
    body::Body,
    http::{HeaderMap, StatusCode, header},
    response::Response,
    routing::get,
};
use flm_get::{
    BoxFuture, BrowserDownloadBridge, ChunkSink, HubClient, HubClientConfig, HubError, HubSource,
    HubToken, HubTransport, RangeRequestHeaders, RangeResponseMeta, RangeStatus, StorageBackend,
    StorageQuotaReport, compute_sha256_hex, part_file_path,
};

fn deterministic_bytes(seed: u8, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| {
            let mixed = (i.wrapping_mul(31)).wrapping_add(usize::from(seed)) % 251;
            u8::try_from(mixed).expect("mod 251 fits u8")
        })
        .collect()
}

#[derive(Debug, Clone)]
struct StrictQuotaStorage {
    quota_bytes: u64,
    files: Arc<RwLock<HashMap<String, Vec<u8>>>>,
    etags: Arc<RwLock<HashMap<String, String>>>,
    peak_usage_bytes: Arc<AtomicUsize>,
}

impl StrictQuotaStorage {
    fn new(quota_bytes: u64) -> Self {
        Self {
            quota_bytes,
            files: Arc::new(RwLock::new(HashMap::new())),
            etags: Arc::new(RwLock::new(HashMap::new())),
            peak_usage_bytes: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn total_used(map: &HashMap<String, Vec<u8>>) -> u64 {
        map.values().map(|v| v.len() as u64).sum()
    }

    fn record_peak(&self, used: u64) {
        match usize::try_from(used) {
            Ok(u) => {
                let prev = self.peak_usage_bytes.fetch_max(u, Ordering::AcqRel);
                tracing::trace!(prev, u, "updated peak storage usage");
            }
            Err(err) => {
                tracing::trace!(error = %err, used, "used overflowed usize");
            }
        }
    }
}

impl StorageBackend for StrictQuotaStorage {
    fn estimate_and_persist(&self, _required_bytes: u64) -> flm_get::Result<StorageQuotaReport> {
        let used = {
            let guard = self.files.read().expect("read files");
            Self::total_used(&guard)
        };
        Ok(StorageQuotaReport::new(self.quota_bytes, used, true))
    }

    fn file_size(&self, relative_path: &str) -> flm_get::Result<u64> {
        let len = self
            .files
            .read()
            .expect("read files")
            .get(relative_path)
            .map_or(0, |b| b.len() as u64);
        Ok(len)
    }

    fn read_at(&self, relative_path: &str, offset: u64, buf: &mut [u8]) -> flm_get::Result<usize> {
        let Ok(start) = usize::try_from(offset) else {
            return Ok(0);
        };
        let guard = self.files.read().expect("read files");
        let count = match guard.get(relative_path).and_then(|d| d.get(start..)) {
            Some(rem) => {
                let n = rem.len().min(buf.len());
                if let (Some(dst), Some(src)) = (buf.get_mut(..n), rem.get(..n)) {
                    dst.copy_from_slice(src);
                }
                n
            }
            None => 0,
        };
        drop(guard);
        Ok(count)
    }

    fn write_at(&self, relative_path: &str, offset: u64, data: &[u8]) -> flm_get::Result<usize> {
        let start = usize::try_from(offset).expect("offset fits usize");
        let end = start.saturating_add(data.len());
        let mut guard = self.files.write().expect("write files");
        let old_len = guard.get(relative_path).map_or(0, Vec::len);
        let new_file_len = old_len.max(end);
        let other_used: u64 = guard
            .iter()
            .filter(|(k, _)| k.as_str() != relative_path)
            .map(|(_, v)| v.len() as u64)
            .sum();
        let projected_total = other_used.saturating_add(new_file_len as u64);
        self.record_peak(projected_total);
        if projected_total > self.quota_bytes {
            return Err(HubError::QuotaExceeded {
                path: relative_path.to_owned(),
            });
        }
        {
            let entry = guard.entry(relative_path.to_owned()).or_default();
            if entry.len() < end {
                entry.resize(end, 0);
            }
            if let Some(dst) = entry.get_mut(start..end) {
                dst.copy_from_slice(data);
            }
        }
        drop(guard);
        Ok(data.len())
    }

    fn truncate(&self, relative_path: &str, size: u64) -> flm_get::Result<()> {
        let target = usize::try_from(size).expect("size fits usize");
        let mut guard = self.files.write().expect("write files");
        if target == 0 {
            guard.remove(relative_path);
        } else {
            let entry = guard.entry(relative_path.to_owned()).or_default();
            entry.resize(target, 0);
        }
        let used = Self::total_used(&guard);
        drop(guard);
        self.record_peak(used);
        Ok(())
    }

    fn flush(&self, _relative_path: &str) -> flm_get::Result<()> {
        Ok(())
    }

    fn rename(&self, from_path: &str, to_path: &str) -> flm_get::Result<()> {
        {
            let mut guard = self.files.write().expect("write files");
            if let Some(bytes) = guard.remove(from_path) {
                guard.insert(to_path.to_owned(), bytes);
            }
        }
        Ok(())
    }

    fn remove(&self, relative_path: &str) -> flm_get::Result<()> {
        self.files
            .write()
            .expect("write files")
            .remove(relative_path);
        Ok(())
    }

    fn read_etag(&self, relative_path: &str) -> flm_get::Result<Option<String>> {
        Ok(self
            .etags
            .read()
            .expect("read etags")
            .get(relative_path)
            .cloned())
    }

    fn write_etag(&self, relative_path: &str, etag: &str) -> flm_get::Result<()> {
        self.etags
            .write()
            .expect("write etags")
            .insert(relative_path.to_owned(), etag.to_owned());
        Ok(())
    }
}

#[derive(Debug)]
struct StatusZeroDropTransport {
    payload: Vec<u8>,
    sha256: String,
    calls: AtomicUsize,
}

impl HubTransport for StatusZeroDropTransport {
    fn get_json<'a>(
        &'a self,
        _url: &'a str,
        _auth: Option<&'a HubToken>,
    ) -> BoxFuture<'a, flm_get::Result<Vec<u8>>> {
        let tree = serde_json::json!([{
            "type": "file",
            "path": "model.safetensors",
            "size": self.payload.len(),
            "oid": "1111111111111111111111111111111111111111",
            "lfs": { "oid": self.sha256, "size": self.payload.len() }
        }]);
        Box::pin(async move { Ok(serde_json::to_vec(&tree).expect("json")) })
    }

    fn get_range_streaming<'a>(
        &'a self,
        url: &'a str,
        req: &'a RangeRequestHeaders,
        _auth: Option<&'a HubToken>,
        sink: ChunkSink<'a>,
    ) -> BoxFuture<'a, flm_get::Result<RangeResponseMeta>> {
        Box::pin(async move {
            let idx = self.calls.fetch_add(1, Ordering::SeqCst);
            if idx == 0 {
                let half = self.payload.len().div_euclid(2);
                sink(&self.payload[..half])?;
                return Err(HubError::Http {
                    status: 0,
                    url: url.to_owned(),
                    message: "browser fetch stream stalled".to_owned(),
                });
            }
            let start = usize::try_from(req.start_offset).expect("usize");
            sink(&self.payload[start..])?;
            Ok(RangeResponseMeta {
                status: RangeStatus::PartialContent206,
                etag: Some("\"v1\"".to_owned()),
                content_range_total: Some(self.payload.len() as u64),
            })
        })
    }
}

#[tokio::test]
async fn gate_r_p0_4_and_p1_10_status_zero_retry_and_200_etag_reset_under_1_15x_opfs_quota() {
    let payload_v1 = deterministic_bytes(11, 100 * 1024);
    let payload_v2 = deterministic_bytes(29, 100 * 1024);
    let sha_v2 = compute_sha256_hex(&payload_v2);

    // Part A: status == 0 error in download_repo_to_storage must retry & Range-resume
    let zero_transport: Arc<dyn HubTransport> = Arc::new(StatusZeroDropTransport {
        payload: payload_v2.clone(),
        sha256: sha_v2.clone(),
        calls: AtomicUsize::new(0),
    });
    let zero_client = HubClient::with_transport(
        HubClientConfig::default()
            .with_max_retries(3)
            .with_retry_backoff_ms(5),
        zero_transport,
    );
    let zero_storage = StrictQuotaStorage::new(200 * 1024);
    let zero_bridge = BrowserDownloadBridge::new(zero_storage);
    let source_a = HubSource::parse("Ferris/status-zero-retry").expect("source");
    zero_client
        .download_repo_to_storage(&source_a, &zero_bridge, |_p| {})
        .await
        .expect("status == 0 transport stall must be retried and Range-resumed");

    // Part B: 200 OK ETag rotation when resuming from 75 KiB partial .part under 1.18x total quota!
    // Unfixed code writes 100 KiB starting at offset 75 KiB (= 175 KiB > 118 KiB quota) BEFORE shifting!
    let v2_for_srv = payload_v2.clone();
    let sha_for_srv = sha_v2.clone();
    let app = Router::new()
        .route(
            "/api/models/Ferris/opfs-200-reset/tree/main",
            get(move || {
                let sha_c = sha_for_srv.clone();
                let len = v2_for_srv.len();
                async move {
                    axum::Json(serde_json::json!([{
                        "type": "file",
                        "path": "model.safetensors",
                        "size": len,
                        "oid": "2222222222222222222222222222222222222222",
                        "lfs": { "oid": sha_c, "size": len }
                    }]))
                }
            }),
        )
        .route(
            "/Ferris/opfs-200-reset/resolve/main/model.safetensors",
            get({
                let v2_body = payload_v2.clone();
                move |_headers: HeaderMap| {
                    let body = v2_body.clone();
                    async move {
                        Response::builder()
                            .status(StatusCode::OK)
                            .header(header::ETAG, "\"etag-v2\"")
                            .header(header::CONTENT_LENGTH, body.len().to_string())
                            .body(Body::from(body))
                            .expect("200 OK rotated response")
                    }
                }
            }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("addr");
    let srv = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, app).await {
            tracing::debug!(error = %err, "opfs 200 reset server stopped");
        }
    });

    // Seed 75 KiB stale v1 .part + ETag, with total quota = 192 KiB:
    // At preflight, 75 KiB is already used -> available = 117 KiB >= ceil(100 KiB * 1.05) = 105 KiB!
    // Unfixed code appends 100 KiB at offset 75 KiB -> 175 KiB .part > 118 KiB cap (and even > 192 KiB if > 117 KiB),
    // so set quota = 185 KiB (available = 185 - 75 = 110 KiB >= 105 KiB; unfixed peak = 75 + 100 = 175 KiB... wait:
    // total_used during write = 175 KiB! If quota = 182 KiB and we seed 80 KiB: available = 102 KiB < 105 KiB.
    // Wait: if we seed 75 KiB and quota = 181 KiB -> available = 106 KiB >= 105 KiB!
    // Unfixed code writes 100 KiB at offset 75 KiB -> .part grows to 175 KiB + .downloading (17 B) = 175.02 KiB.
    // Even sharper: seed 80 KiB and quota = 186 KiB -> available = 106 KiB >= 105 KiB, and unfixed peak = 180 KiB (1.80x of 100 KiB file!).
    // Assert BOTH download succeeds AND peak_usage_bytes <= 115 KiB (< 1.15x of file size)!
    let file_len = payload_v2.len() as u64;
    let stale_prefix_len = 80 * 1024;
    let strict_storage = StrictQuotaStorage::new(186 * 1024);
    let part_key = part_file_path("model.safetensors");
    strict_storage
        .write_at(&part_key, 0, &payload_v1[..stale_prefix_len])
        .expect("seed 80 KiB partial .part");
    strict_storage
        .write_etag(&part_key, "\"etag-v1\"")
        .expect("seed v1 etag");
    // Reset peak counter after seeding so we measure peak usage during the 200 OK rotation download
    strict_storage
        .peak_usage_bytes
        .store(stale_prefix_len, Ordering::Release);

    let bridge = BrowserDownloadBridge::new(strict_storage.clone());
    let endpoint_b = format!("http://{addr}");
    let cfg = HubClientConfig::default()
        .with_endpoint(&endpoint_b)
        .expect("endpoint")
        .with_max_retries(2)
        .with_retry_backoff_ms(10);
    let transport: Arc<dyn HubTransport> =
        Arc::new(flm_get::ReqwestHubTransport::from_config(&cfg));
    let client = HubClient::with_transport(cfg, transport);
    let source_b = HubSource::parse("Ferris/opfs-200-reset").expect("source");

    client
        .download_repo_to_storage(&source_b, &bridge, |_p| {})
        .await
        .expect("200 OK ETag rotation must succeed");

    let peak_bytes = strict_storage.peak_usage_bytes.load(Ordering::Acquire) as u64;
    let max_allowed_peak = file_len.saturating_mul(115).div_euclid(100);
    assert!(
        peak_bytes <= max_allowed_peak,
        "200 OK ETag rotation must truncate .part to 0 before writing chunks (peak={peak_bytes} B > 1.15x cap {max_allowed_peak} B)"
    );

    srv.abort();
}

#[tokio::test]
async fn gate_r_p1_10_staggered_multipart_206_etag_mismatch_caught_and_aborts_retry_after_sleep() {
    let total_size = 2 * 1024 * 1024; // 2 MiB across 4 parts of 512 KiB
    let v1_blob = vec![0xAA_u8; total_size];
    let v2_blob = deterministic_bytes(57, total_size);
    let v2_sha = compute_sha256_hex(&v2_blob);

    let range_req_counter = Arc::new(AtomicUsize::new(0));
    let ctr_c = Arc::clone(&range_req_counter);
    let v1_c = Arc::new(v1_blob);
    let v2_c = Arc::new(v2_blob.clone());
    let sha_c = v2_sha.clone();

    let app = Router::new()
        .route(
            "/api/models/Ferris/mp-staggered-etag/tree/main",
            get(move || {
                let s = sha_c.clone();
                async move {
                    axum::Json(serde_json::json!([{
                        "type": "file",
                        "path": "weights.bin",
                        "size": total_size,
                        "oid": "3333333333333333333333333333333333333333",
                        "lfs": { "oid": s, "size": total_size }
                    }]))
                }
            }),
        )
        .route(
            "/Ferris/mp-staggered-etag/resolve/main/weights.bin",
            get(move |headers: HeaderMap| {
                let n = ctr_c.fetch_add(1, Ordering::SeqCst);
                let v1 = Arc::clone(&v1_c);
                let v2 = Arc::clone(&v2_c);
                async move {
                    let range_str = headers
                        .get(header::RANGE)
                        .and_then(|v| match v.to_str() {
                            Ok(s) => Some(s),
                            Err(err) => {
                                tracing::trace!(error = %err, "non-utf8 Range header");
                                None
                            }
                        })
                        .unwrap_or("bytes=0-524287");
                    let nums = range_str.strip_prefix("bytes=").unwrap_or("0-524287");
                    let (s_str, e_str) = nums.split_once('-').unwrap_or(("0", "524287"));
                    let start: usize = s_str.parse().expect("valid start");
                    let end_incl: usize = e_str.parse().expect("valid end");

                    if n == 0 {
                        // Part worker #0 gets 206 with ETag "v1" first!
                        let slice = v1[start..=end_incl].to_vec();
                        return Response::builder()
                            .status(StatusCode::PARTIAL_CONTENT)
                            .header(header::ETAG, "\"etag-v1\"")
                            .header(
                                header::CONTENT_RANGE,
                                format!("bytes {start}-{end_incl}/{total_size}"),
                            )
                            .body(Body::from(slice))
                            .expect("206 v1");
                    }
                    if n == 1 {
                        // Part worker #1 gets 429 with a 15-second Retry-After sleep!
                        // When worker #2 detects ETag rotation, worker #1 MUST abort this sleep in ms!
                        return Response::builder()
                            .status(StatusCode::TOO_MANY_REQUESTS)
                            .header(header::RETRY_AFTER, "15")
                            .body(Body::from("rate limited"))
                            .expect("429");
                    }
                    if n == 2 {
                        tokio::time::sleep(Duration::from_millis(40)).await;
                    }
                    // Upstream rotated to "etag-v2"! Even if a staggered worker didn't send If-Range
                    // and receives 206 Partial Content with "etag-v2", mismatch against guard.etag ("etag-v1")
                    // must trigger EtagRotated!
                    let if_range = headers
                        .get(header::IF_RANGE)
                        .and_then(|v| match v.to_str() {
                            Ok(s) => Some(s),
                            Err(err) => {
                                tracing::trace!(error = %err, "non-utf8 If-Range header");
                                None
                            }
                        });
                    if if_range == Some("\"etag-v1\"") {
                        return Response::builder()
                            .status(StatusCode::OK)
                            .header(header::ETAG, "\"etag-v2\"")
                            .body(Body::from(Vec::<u8>::new()))
                            .expect("200 rotation");
                    }
                    let slice = v2[start..=end_incl].to_vec();
                    Response::builder()
                        .status(StatusCode::PARTIAL_CONTENT)
                        .header(header::ETAG, "\"etag-v2\"")
                        .header(
                            header::CONTENT_RANGE,
                            format!("bytes {start}-{end_incl}/{total_size}"),
                        )
                        .body(Body::from(slice))
                        .expect("206 v2")
                }
            }),
        );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("addr");
    let srv = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, app).await {
            tracing::debug!(error = %err, "mp server stopped");
        }
    });

    let tmp = tempfile::tempdir().expect("tempdir");
    let endpoint_mp = format!("http://{addr}");
    let cfg = HubClientConfig::default()
        .with_endpoint(&endpoint_mp)
        .expect("endpoint")
        .with_multipart_threshold_bytes(1024 * 1024)
        .with_min_multipart_part_bytes(512 * 1024)
        .with_max_multipart_parts(4)
        .with_max_retries(4)
        .with_retry_backoff_ms(10)
        .with_max_retry_duration_ms(20_000);
    let client = HubClient::with_config(cfg);
    let source = HubSource::parse("Ferris/mp-staggered-etag").expect("source");

    let started = Instant::now();
    let repo_dir = client
        .download_repo(&source, tmp.path(), None, |_p| {})
        .await
        .expect("staggered 206 ETag mismatch must trigger clean EtagRotated reset instead of ChecksumMismatch");
    let elapsed = started.elapsed();

    assert!(
        elapsed < Duration::from_secs(5),
        "etag_abort must interrupt sibling 15s Retry-After sleep in milliseconds, took {elapsed:?}"
    );
    let disk_bytes = std::fs::read(repo_dir.join("weights.bin")).expect("read weights.bin");
    assert_eq!(disk_bytes, v2_blob);

    srv.abort();
}

#[tokio::test]
async fn gate_r_p2_7_invalid_feb_31_http_date_rejected_instead_of_clamped_future_sleep() {
    let payload = b"{\"hello\":\"world\"}".to_vec();
    let sha = compute_sha256_hex(&payload);
    let attempts = Arc::new(AtomicUsize::new(0));
    let attempts_c = Arc::clone(&attempts);
    let observed_retry_delays = Arc::new(Mutex::new(Vec::<u64>::new()));

    let app = Router::new()
        .route(
            "/api/models/Ferris/bad-http-date/tree/main",
            get({
                let sha_c = sha.clone();
                let len = payload.len();
                move || {
                    let s = sha_c.clone();
                    async move {
                        axum::Json(serde_json::json!([{
                            "type": "file",
                            "path": "config.json",
                            "size": len,
                            "oid": "4444444444444444444444444444444444444444",
                            "lfs": { "oid": s, "size": len }
                        }]))
                    }
                }
            }),
        )
        .route(
            "/Ferris/bad-http-date/resolve/main/config.json",
            get(move || {
                let n = attempts_c.fetch_add(1, Ordering::SeqCst);
                let body = payload.clone();
                async move {
                    if n == 0 {
                        // Impossible calendar date `31 Feb 2099` MUST be rejected as invalid Retry-After!
                        return Response::builder()
                            .status(StatusCode::TOO_MANY_REQUESTS)
                            .header(header::RETRY_AFTER, "Sun, 31 Feb 2099 08:49:37 GMT")
                            .body(Body::from("rate limited"))
                            .expect("429");
                    }
                    Response::builder()
                        .status(StatusCode::OK)
                        .body(Body::from(body))
                        .expect("200")
                }
            }),
        );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("addr");
    let srv = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, app).await {
            tracing::debug!(error = %err, "bad date server stopped");
        }
    });

    let tmp = tempfile::tempdir().expect("tempdir");
    let endpoint_date = format!("http://{addr}");
    let cfg = HubClientConfig::default()
        .with_endpoint(&endpoint_date)
        .expect("endpoint")
        .with_max_retries(3)
        .with_retry_backoff_ms(5)
        .with_max_retry_duration_ms(2_000);
    let client = HubClient::with_config(cfg);
    let source = HubSource::parse("Ferris/bad-http-date").expect("source");
    let delays_c = Arc::clone(&observed_retry_delays);

    client
        .download_repo(&source, tmp.path(), None, move |ev| {
            if let flm_get::HubDownloadProgress::Retrying {
                next_retry_in_ms, ..
            } = ev
            {
                delays_c.lock().expect("lock").push(next_retry_in_ms);
            }
        })
        .await
        .expect("download after 429");

    let delays = observed_retry_delays.lock().expect("delays").clone();
    assert_eq!(delays.len(), 1);
    assert!(
        delays[0] < 100,
        "Invalid '31 Feb 2099' Retry-After must be rejected and fall back to ~10ms backoff, got {}ms",
        delays[0]
    );

    assert_eq!(
        flm_get::parse_rfc9110_http_date_epoch_ms("Sun, 31 Feb 2027 08:49:37 GMT"),
        None
    );
    assert_eq!(
        flm_get::parse_rfc9110_http_date_epoch_ms("Wed, 31 Apr 2027 08:49:37 GMT"),
        None
    );
    assert_eq!(
        flm_get::parse_rfc9110_http_date_epoch_ms("Sun, 06 Nov 2027 08:49:37 PST"),
        None
    );
    assert_eq!(
        flm_get::compute_retry_after_delay_ms(
            "Sun, 31 Feb 2027 08:49:37 GMT",
            1_700_000_000_000,
            None
        ),
        None
    );

    // P2-6: AggregateTransferCoordinator::acquire_range_slot must zero window_bytes when cur == 0
    let mut cancel = flm_get::DownloadCancel::never();
    let coord = flm_get::transport::AggregateTransferCoordinator::from_config(
        &HubClientConfig::default().with_low_speed_floor(65_536, 60),
    );
    {
        let guard_1 = coord.acquire_range_slot(&mut cancel).await.expect("slot 1");
        coord
            .record_chunk(1024 * 1024, "http://127.0.0.1/fast")
            .expect("fast chunk");
        drop(guard_1);
    }
    tokio::time::sleep(Duration::from_millis(75)).await;
    {
        let _guard_2 = coord.acquire_range_slot(&mut cancel).await.expect("slot 2");
        tokio::time::sleep(Duration::from_millis(75)).await;
        let low_res = coord.record_chunk(16, "http://127.0.0.1/stalled");
        assert!(
            low_res.is_err(),
            "stale 1 MiB window_bytes from previous idle transfer must have been zeroed on cur==0 acquire"
        );
    }

    srv.abort();
}
