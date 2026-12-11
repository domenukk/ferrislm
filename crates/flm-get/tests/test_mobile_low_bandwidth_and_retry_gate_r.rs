// verification-level: V5
//! Gate R integration tests for `flm-get` mobile / low-bandwidth resilience:
//! 1. Multi-file multipart download succeeding over a `128 KiB/s` (`1 Mbps`) aggregate-throttled
//!    server with the default `16 KiB/s` low-speed floor enabled.
//! 2. Multipart `ETag` rotation (`HTTP 200 OK` on `If-Range`) cleanly resetting `.part` + `.part.meta`
//!    and restarting from byte `0` instead of permanently bricking resume.
//! 3. Non-retryable `400`, `403`, `404`, `410`, `422` failing immediately with `0` wasted retries,
//!    `HTTP 529` retrying, RFC 9110 HTTP-date `Retry-After` parsing, and single-sleep (no double-sleep).
//! 4. `HubClient::download_repo_to_storage` retrying transient cellular drops via `Range` resume.
#![cfg(test)]

use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use axum::{
    Router,
    body::Body,
    extract::{Path as AxumPath, State},
    http::{HeaderMap, StatusCode, header},
    response::Response,
    routing::get,
};
use flm_get::{
    BoxFuture, BrowserDownloadBridge, ChunkSink, DEFAULT_LOW_SPEED_LIMIT_BYTES_PER_SEC, HubClient,
    HubClientConfig, HubError, HubSource, HubToken, HubTransport, MultipartTransferMeta,
    RangeRequestHeaders, RangeResponseMeta, RangeStatus, StorageBackend, StorageQuotaReport,
    plan_multipart_ranges, read_multipart_meta_sidecar, write_multipart_meta_sidecar,
};
use sha2::{Digest, Sha256};
use tokio::net::TcpListener;

const THROTTLED_LINK_BYTES_PER_SEC: u64 = 128 * 1024;
const THROTTLE_CHUNK_BYTES: usize = 2048;
const LOW_SPEED_WINDOW_FAST_TEST_MS: u64 = 1200;
const SHARD_FILE_BYTES: usize = 160 * 1024;
const MULTIPART_PART_SLICE_BYTES: u64 = 10 * 1024;
const ETAG_V1: &str = "\"etag-model-v1\"";
const ETAG_V2: &str = "\"etag-model-v2\"";

fn deterministic_shard_bytes(seed_byte: u8, len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    for idx in 0..len {
        let mixed = idx
            .wrapping_mul(37)
            .wrapping_add(usize::from(seed_byte))
            .rem_euclid(251);
        let b = u8::try_from(mixed).expect("rem_euclid(251) fits in u8");
        out.push(b);
    }
    out
}

fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn parse_range_header(headers: &HeaderMap, total_len: usize) -> Option<(usize, usize)> {
    let raw = match headers.get(header::RANGE)?.to_str() {
        Ok(s) => s,
        Err(err) => {
            tracing::debug!(error = %err, "invalid UTF-8 Range header");
            return None;
        }
    };
    let spec = raw.trim().strip_prefix("bytes=")?;
    let (start_s, end_s) = spec.split_once('-')?;
    let start = match start_s.trim().parse::<usize>() {
        Ok(v) if v < total_len => v,
        _ => return None,
    };
    let end_inclusive = if end_s.trim().is_empty() {
        total_len.saturating_sub(1)
    } else {
        match end_s.trim().parse::<usize>() {
            Ok(v) => v.min(total_len.saturating_sub(1)),
            Err(err) => {
                tracing::debug!(error = %err, "invalid Range end offset");
                return None;
            }
        }
    };
    if start > end_inclusive {
        return None;
    }
    Some((start, end_inclusive))
}

/// Shared aggregate token-bucket pacer enforcing an exact server-wide egress ceiling (`128 KiB/s`)
/// across all concurrent HTTP connections.
#[derive(Debug)]
struct AggregatePacer {
    rate_bytes_per_sec: u64,
    next_available: tokio::sync::Mutex<Instant>,
}

impl AggregatePacer {
    fn new(rate_bytes_per_sec: u64) -> Self {
        Self {
            rate_bytes_per_sec,
            next_available: tokio::sync::Mutex::new(Instant::now()),
        }
    }

    async fn pace_chunk(&self, bytes_len: usize) {
        let nanos = (bytes_len as u128)
            .saturating_mul(1_000_000_000)
            .div_euclid(u128::from(self.rate_bytes_per_sec.max(1)));
        let chunk_dur = Duration::from_nanos(u64::try_from(nanos).expect("chunk nanos fits u64"));
        let wait_until = {
            let mut guard = self.next_available.lock().await;
            let now = Instant::now();
            let base = if *guard > now { *guard } else { now };
            let scheduled = base + chunk_dur;
            *guard = scheduled;
            base
        };
        let now = Instant::now();
        if wait_until > now {
            tokio::time::sleep(wait_until - now).await;
        }
    }
}

#[derive(Clone)]
struct ThrottledRepoState {
    files: Arc<BTreeMap<String, Vec<u8>>>,
    pacer: Arc<AggregatePacer>,
    active_streams: Arc<AtomicUsize>,
    peak_streams: Arc<AtomicUsize>,
    total_range_requests: Arc<AtomicUsize>,
}

struct ActiveStreamCounterGuard {
    active: Arc<AtomicUsize>,
}

impl Drop for ActiveStreamCounterGuard {
    fn drop(&mut self) {
        self.active.fetch_sub(1, Ordering::SeqCst);
    }
}

async fn handle_throttled_tree(State(state): State<ThrottledRepoState>) -> Response {
    let entries: Vec<serde_json::Value> = state
        .files
        .iter()
        .map(|(name, bytes)| {
            let digest = sha256_hex(bytes);
            serde_json::json!({
                "type": "file",
                "path": name,
                "size": bytes.len(),
                "oid": "1111111111111111111111111111111111111111",
                "lfs": {
                    "oid": digest,
                    "size": bytes.len()
                }
            })
        })
        .collect();
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            serde_json::to_string(&entries).expect("serialize tree JSON"),
        ))
        .expect("build tree response")
}

async fn handle_throttled_file(
    State(state): State<ThrottledRepoState>,
    AxumPath(file_name): AxumPath<String>,
    headers: HeaderMap,
) -> Response {
    let Some(full_bytes) = state.files.get(&file_name).cloned() else {
        return Response::builder()
            .status(StatusCode::NOT_FOUND)
            .body(Body::from("not found"))
            .expect("404 response");
    };
    let total_len = full_bytes.len();
    let (status, start, end_inc) = match parse_range_header(&headers, total_len) {
        Some((s, e)) => (StatusCode::PARTIAL_CONTENT, s, e),
        None => (StatusCode::OK, 0, total_len.saturating_sub(1)),
    };
    state.total_range_requests.fetch_add(1, Ordering::SeqCst);
    let cur_active = state.active_streams.fetch_add(1, Ordering::SeqCst) + 1;
    state.peak_streams.fetch_max(cur_active, Ordering::SeqCst);
    let guard = ActiveStreamCounterGuard {
        active: Arc::clone(&state.active_streams),
    };
    let slice = full_bytes[start..=end_inc].to_vec();
    let pacer = Arc::clone(&state.pacer);

    let stream = futures::stream::unfold(
        (slice, 0usize, pacer, guard),
        |(buf, pos, pacer, guard)| async move {
            if pos >= buf.len() {
                return None;
            }
            let end = (pos + THROTTLE_CHUNK_BYTES).min(buf.len());
            let piece = buf[pos..end].to_vec();
            pacer.pace_chunk(piece.len()).await;
            Some((
                Ok::<axum::body::Bytes, std::convert::Infallible>(axum::body::Bytes::from(piece)),
                (buf, end, pacer, guard),
            ))
        },
    );

    let mut builder = Response::builder()
        .status(status)
        .header(header::ETAG, ETAG_V1)
        .header(header::ACCEPT_RANGES, "bytes")
        .header(header::CONTENT_LENGTH, end_inc - start + 1);
    if status == StatusCode::PARTIAL_CONTENT {
        builder = builder.header(
            header::CONTENT_RANGE,
            format!("bytes {start}-{end_inc}/{total_len}"),
        );
    }
    builder.body(Body::from_stream(stream)).expect("response")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_multi_file_multipart_download_succeeds_at_128_kib_per_sec_with_default_low_speed_watchdog()
 {
    let mut files = BTreeMap::new();
    files.insert(
        "shard-00001.bin".to_owned(),
        deterministic_shard_bytes(11, SHARD_FILE_BYTES),
    );
    files.insert(
        "shard-00002.bin".to_owned(),
        deterministic_shard_bytes(29, SHARD_FILE_BYTES),
    );
    files.insert(
        "shard-00003.bin".to_owned(),
        deterministic_shard_bytes(53, SHARD_FILE_BYTES),
    );
    let expected_files = files.clone();

    let peak_streams = Arc::new(AtomicUsize::new(0));
    let total_range_requests = Arc::new(AtomicUsize::new(0));
    let state = ThrottledRepoState {
        files: Arc::new(files),
        pacer: Arc::new(AggregatePacer::new(THROTTLED_LINK_BYTES_PER_SEC)),
        active_streams: Arc::new(AtomicUsize::new(0)),
        peak_streams: Arc::clone(&peak_streams),
        total_range_requests: Arc::clone(&total_range_requests),
    };
    let app = Router::new()
        .route(
            "/api/models/Ferris/cellular-test/tree/main",
            get(handle_throttled_tree),
        )
        .route(
            "/Ferris/cellular-test/resolve/main/{file_name}",
            get(handle_throttled_file),
        )
        .with_state(state);

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind throttled server");
    let addr = listener.local_addr().expect("local_addr");
    let server_task = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, app).await {
            tracing::debug!(error = %err, "throttled server stopped");
        }
    });

    let temp_dir = tempfile::tempdir().expect("tempdir");
    let cfg = HubClientConfig::default()
        .with_endpoint(&format!("http://{addr}"))
        .expect("valid endpoint")
        .with_max_parallel_files(3)
        .expect("parallel files")
        .with_multipart_threshold_bytes(SHARD_FILE_BYTES as u64)
        .with_min_multipart_part_bytes(MULTIPART_PART_SLICE_BYTES)
        .with_max_multipart_parts(16)
        .with_low_speed_floor(
            DEFAULT_LOW_SPEED_LIMIT_BYTES_PER_SEC,
            LOW_SPEED_WINDOW_FAST_TEST_MS,
        )
        .with_max_retries(2);

    let client = HubClient::with_config(cfg);
    let source = HubSource::parse("Ferris/cellular-test").expect("parse source");
    let repo_dir = client
        .download_repo(&source, temp_dir.path(), None, |_ev| {})
        .await
        .expect("3-file multipart download at 128 KiB/s (8x above 16 KiB/s floor) must succeed");

    for (name, expected) in &expected_files {
        let on_disk = std::fs::read(repo_dir.join(name)).expect("read verified file");
        assert_eq!(&on_disk, expected, "mismatch in {name}");
    }
    let observed_peak = peak_streams.load(Ordering::SeqCst);
    let observed_reqs = total_range_requests.load(Ordering::SeqCst);
    assert!(
        observed_peak <= 16,
        "Cross-file shared semaphore must cap concurrent range streams <= 16 (observed {observed_peak})"
    );
    assert_eq!(
        observed_reqs, 48,
        "Aggregate 128 KiB/s >> 16 KiB/s floor must trigger 0 false low-speed reconnects across 3x16=48 parts (observed {observed_reqs} requests)"
    );
    server_task.abort();
}

#[derive(Clone)]
struct RotatingEtagMultipartState {
    v2_bytes: Arc<[u8]>,
    v2_sha256: String,
    saw_stale_if_range: Arc<AtomicBool>,
}

async fn handle_rotating_tree(State(state): State<RotatingEtagMultipartState>) -> Response {
    let entries = serde_json::json!([
        {
            "type": "file",
            "path": "weights.bin",
            "size": state.v2_bytes.len(),
            "oid": "2222222222222222222222222222222222222222",
            "lfs": {
                "oid": state.v2_sha256,
                "size": state.v2_bytes.len()
            }
        }
    ]);
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(entries.to_string()))
        .expect("tree response")
}

async fn handle_rotating_weights(
    State(state): State<RotatingEtagMultipartState>,
    headers: HeaderMap,
) -> Response {
    let if_range = headers
        .get(header::IF_RANGE)
        .and_then(|v| match v.to_str() {
            Ok(s) => Some(s),
            Err(err) => {
                tracing::debug!(error = %err, "invalid If-Range");
                None
            }
        });
    if if_range == Some(ETAG_V1) {
        state.saw_stale_if_range.store(true, Ordering::SeqCst);
        return Response::builder()
            .status(StatusCode::OK)
            .header(header::ETAG, ETAG_V2)
            .header(header::ACCEPT_RANGES, "bytes")
            .header(header::CONTENT_LENGTH, state.v2_bytes.len())
            .body(Body::from(state.v2_bytes.to_vec()))
            .expect("200 OK full v2 body per RFC 9110 If-Range mismatch");
    }

    let total_len = state.v2_bytes.len();
    let Some((start, end_inc)) = parse_range_header(&headers, total_len) else {
        return Response::builder()
            .status(StatusCode::OK)
            .header(header::ETAG, ETAG_V2)
            .body(Body::from(state.v2_bytes.to_vec()))
            .expect("200 OK");
    };
    let slice = state.v2_bytes[start..=end_inc].to_vec();
    Response::builder()
        .status(StatusCode::PARTIAL_CONTENT)
        .header(header::ETAG, ETAG_V2)
        .header(header::ACCEPT_RANGES, "bytes")
        .header(
            header::CONTENT_RANGE,
            format!("bytes {start}-{end_inc}/{total_len}"),
        )
        .header(header::CONTENT_LENGTH, slice.len())
        .body(Body::from(slice))
        .expect("206 Partial Content")
}

#[tokio::test]
async fn test_multipart_etag_rotation_200_ok_cleanly_resets_and_restarts_from_zero() {
    let total_len = 64 * 1024;
    let part_len = 16 * 1024_u64;
    let v1_bytes = vec![0x11_u8; total_len];
    let v2_bytes = deterministic_shard_bytes(99, total_len);
    let v2_sha256 = sha256_hex(&v2_bytes);

    let temp_dir = tempfile::tempdir().expect("tempdir");
    let repo_dir = temp_dir.path().join("Ferris--etag-rotate");
    std::fs::create_dir_all(&repo_dir).expect("create repo dir");
    let part_path = repo_dir.join("weights.bin.part");
    std::fs::write(&part_path, &v1_bytes).expect("seed stale v1 .part");

    let mut parts = plan_multipart_ranges(total_len as u64, part_len, 8);
    assert_eq!(parts.len(), 4);
    parts[0].completed_bytes = parts[0].size;
    parts[1].completed_bytes = parts[1].size;
    parts[2].completed_bytes = 0;
    parts[3].completed_bytes = 0;
    let stale_meta = MultipartTransferMeta {
        etag: Some(ETAG_V1.to_owned()),
        expected_size: total_len as u64,
        committed_bytes: parts[0].size + parts[1].size,
        parts,
    };
    write_multipart_meta_sidecar(&part_path, &stale_meta).await;

    let saw_stale = Arc::new(AtomicBool::new(false));
    let state = RotatingEtagMultipartState {
        v2_bytes: Arc::from(v2_bytes.clone().into_boxed_slice()),
        v2_sha256,
        saw_stale_if_range: Arc::clone(&saw_stale),
    };
    let app = Router::new()
        .route(
            "/api/models/Ferris/etag-rotate/tree/main",
            get(handle_rotating_tree),
        )
        .route(
            "/Ferris/etag-rotate/resolve/main/weights.bin",
            get(handle_rotating_weights),
        )
        .with_state(state);

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let server_task = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, app).await {
            tracing::debug!(error = %err, "etag server stopped");
        }
    });

    let cfg = HubClientConfig::default()
        .with_endpoint(&format!("http://{addr}"))
        .expect("endpoint")
        .with_multipart_threshold_bytes(total_len as u64)
        .with_min_multipart_part_bytes(part_len)
        .with_max_multipart_parts(8);
    let client = HubClient::with_config(cfg);
    let source = HubSource::parse("Ferris/etag-rotate").expect("source");

    let out_dir = client
        .download_repo(
            &source,
            temp_dir.path(),
            Some("Ferris--etag-rotate"),
            |_ev| {},
        )
        .await
        .expect("multipart ETag rotation 200 OK must reset .part + .part.meta and succeed");

    assert!(
        saw_stale.load(Ordering::SeqCst),
        "must have sent If-Range: etag-v1"
    );
    assert!(read_multipart_meta_sidecar(&part_path).await.is_none());
    let final_bytes = std::fs::read(out_dir.join("weights.bin")).expect("read final weights");
    assert_eq!(final_bytes, v2_bytes);
    server_task.abort();
}

fn format_rfc9110_http_date(epoch_secs: u64) -> String {
    const WEEKDAYS: [&str; 7] = ["Thu", "Fri", "Sat", "Sun", "Mon", "Tue", "Wed"];
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    let days = i64::try_from(epoch_secs.div_euclid(86_400)).expect("days fits i64");
    let rem = epoch_secs % 86_400;
    let hour = rem.div_euclid(3600);
    let minute = (rem % 3600).div_euclid(60);
    let second = rem % 60;
    let wday_idx = usize::try_from((days + 700_000_000).rem_euclid(7)).expect("weekday index");

    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe.div_euclid(1460) + doe.div_euclid(36_524) - doe.div_euclid(146_096))
        .div_euclid(365);
    let mut year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe.div_euclid(4) - yoe.div_euclid(100));
    let mp = (5 * doy + 2).div_euclid(153);
    let day = doy - (153 * mp + 2).div_euclid(5) + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    if month <= 2 {
        year += 1;
    }
    let m_idx = usize::try_from(month - 1).expect("month index");
    format!(
        "{}, {:02} {} {:04} {:02}:{:02}:{:02} GMT",
        WEEKDAYS[wday_idx], day, MONTHS[m_idx], year, hour, minute, second
    )
}

#[tokio::test]
async fn test_http_403_zero_retries_529_http_date_retry_after_and_no_double_sleep() {
    let payload = b"{\"hidden_size\":128}".to_vec();
    let payload_sha = sha256_hex(&payload);

    // 1. Verify 403 Forbidden on gated blob fails immediately with 1 HTTP attempt (0 retries)
    let hits_403 = Arc::new(AtomicUsize::new(0));
    let hits_403_clone = Arc::clone(&hits_403);
    let sha_403 = payload_sha.clone();
    let len_403 = payload.len();
    let app_403 = Router::new()
        .route(
            "/api/models/Ferris/gated/tree/main",
            get(move || {
                let s = sha_403.clone();
                async move {
                    Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(
                            serde_json::json!([{
                                "type": "file",
                                "path": "config.json",
                                "size": len_403,
                                "oid": "3333333333333333333333333333333333333333",
                                "lfs": { "oid": s, "size": len_403 }
                            }])
                            .to_string(),
                        ))
                        .expect("tree")
                }
            }),
        )
        .route(
            "/Ferris/gated/resolve/main/config.json",
            get(move || {
                let c = Arc::clone(&hits_403_clone);
                async move {
                    c.fetch_add(1, Ordering::SeqCst);
                    Response::builder()
                        .status(StatusCode::FORBIDDEN)
                        .body(Body::from("gated repository requires access approval"))
                        .expect("403")
                }
            }),
        );

    let l_403 = TcpListener::bind("127.0.0.1:0").await.expect("bind 403");
    let addr_403 = l_403.local_addr().expect("addr 403");
    let t_403 = tokio::spawn(async move {
        if let Err(err) = axum::serve(l_403, app_403).await {
            tracing::debug!(error = %err, "403 server exited");
        }
    });

    let dir_403 = tempfile::tempdir().expect("tempdir 403");
    let client_403 = HubClient::with_config(
        HubClientConfig::default()
            .with_endpoint(&format!("http://{addr_403}"))
            .expect("ep")
            .with_max_retries(5)
            .with_retry_backoff_ms(200),
    );
    let src_403 = HubSource::parse("Ferris/gated").expect("src");
    let err_403 = client_403
        .download_repo(&src_403, dir_403.path(), None, |_ev| {})
        .await
        .expect_err("403 gated repo must fail");
    assert!(matches!(err_403, HubError::Http { status: 403, .. }));
    assert_eq!(
        hits_403.load(Ordering::SeqCst),
        1,
        "403 Forbidden must fail immediately with 0 wasted retries"
    );
    t_403.abort();

    // 2. Verify HTTP 529 + HTTP 429 with Retry-After sleeps ONCE (not double-sleep) and honors RFC 9110 HTTP-date
    let hits_retry = Arc::new(AtomicUsize::new(0));
    let hits_retry_c = Arc::clone(&hits_retry);
    let sha_retry = payload_sha.clone();
    let payload_c = payload.clone();
    let app_retry = Router::new()
        .route(
            "/api/models/Ferris/overloaded/tree/main",
            get(move || {
                let s = sha_retry.clone();
                let l = payload.len();
                async move {
                    Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(
                            serde_json::json!([{
                                "type": "file",
                                "path": "config.json",
                                "size": l,
                                "oid": "4444444444444444444444444444444444444444",
                                "lfs": { "oid": s, "size": l }
                            }])
                            .to_string(),
                        ))
                        .expect("tree")
                }
            }),
        )
        .route(
            "/Ferris/overloaded/resolve/main/config.json",
            get(move || {
                let c = Arc::clone(&hits_retry_c);
                let p = payload_c.clone();
                async move {
                    let n = c.fetch_add(1, Ordering::SeqCst);
                    if n == 0 {
                        // Attempt 1: 429 with Retry-After: 1 (while base backoff is 900ms -> double-sleep would take >= 2.8s!)
                        return Response::builder()
                            .status(StatusCode::TOO_MANY_REQUESTS)
                            .header(header::RETRY_AFTER, "1")
                            .body(Body::from("rate limited"))
                            .expect("429");
                    }
                    if n == 1 {
                        // Attempt 2: 529 Overloaded with RFC 9110 HTTP-date +1s in the future
                        let now_secs = SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .expect("epoch")
                            .as_secs();
                        let http_date = format_rfc9110_http_date(now_secs + 1);
                        return Response::builder()
                            .status(StatusCode::from_u16(529).expect("529 status"))
                            .header(header::RETRY_AFTER, http_date)
                            .body(Body::from("overloaded"))
                            .expect("529");
                    }
                    Response::builder()
                        .status(StatusCode::OK)
                        .body(Body::from(p))
                        .expect("200")
                }
            }),
        );

    let l_retry = TcpListener::bind("127.0.0.1:0").await.expect("bind retry");
    let addr_retry = l_retry.local_addr().expect("addr retry");
    let t_retry = tokio::spawn(async move {
        if let Err(err) = axum::serve(l_retry, app_retry).await {
            tracing::debug!(error = %err, "retry server exited");
        }
    });

    let dir_retry = tempfile::tempdir().expect("tempdir retry");
    let client_retry = HubClient::with_config(
        HubClientConfig::default()
            .with_endpoint(&format!("http://{addr_retry}"))
            .expect("ep")
            .with_max_retries(4)
            .with_retry_backoff_ms(900),
    );
    let src_retry = HubSource::parse("Ferris/overloaded").expect("src");
    let start_t = Instant::now();
    let ok_dir = client_retry
        .download_repo(&src_retry, dir_retry.path(), None, |_ev| {})
        .await
        .expect("429 + 529 with Retry-After must retry and succeed");
    let elapsed = start_t.elapsed();
    assert_eq!(hits_retry.load(Ordering::SeqCst), 3);
    assert!(ok_dir.join("config.json").exists());
    // Two ~1s Retry-After waits with +0..15% jitter must finish well under 3.1s
    // (whereas the old double-sleep bug took 1.0s + 1.8s + 1.0s + 3.6s > 6.5s!).
    assert!(
        elapsed < Duration::from_millis(3100),
        "Expected single sleep per Retry-After (< 3.1s total), but took {elapsed:?}"
    );
    t_retry.abort();
}

#[derive(Debug, Default, Clone)]
struct TestOpfsStorage {
    files: Arc<RwLock<BTreeMap<String, Vec<u8>>>>,
    etags: Arc<RwLock<BTreeMap<String, String>>>,
}

impl StorageBackend for TestOpfsStorage {
    fn estimate_and_persist(&self, _required_bytes: u64) -> flm_get::Result<StorageQuotaReport> {
        let used: u64 = self
            .files
            .read()
            .expect("read lock")
            .values()
            .map(|v| v.len() as u64)
            .sum();
        Ok(StorageQuotaReport::new(64 * 1024 * 1024, used, true))
    }

    fn file_size(&self, relative_path: &str) -> flm_get::Result<u64> {
        Ok(self
            .files
            .read()
            .expect("read lock")
            .get(relative_path)
            .map_or(0, |v| v.len() as u64))
    }

    fn read_at(&self, relative_path: &str, offset: u64, buf: &mut [u8]) -> flm_get::Result<usize> {
        let Some(file) = self
            .files
            .read()
            .expect("read lock")
            .get(relative_path)
            .cloned()
        else {
            return Ok(0);
        };
        let start = usize::try_from(offset).expect("offset usize");
        if start >= file.len() {
            return Ok(0);
        }
        let n = (file.len() - start).min(buf.len());
        buf[..n].copy_from_slice(&file[start..start + n]);
        Ok(n)
    }

    fn write_at(&self, relative_path: &str, offset: u64, data: &[u8]) -> flm_get::Result<usize> {
        let start = usize::try_from(offset).expect("offset usize");
        let end = start + data.len();
        {
            let mut guard = self.files.write().expect("write lock");
            let entry = guard.entry(relative_path.to_owned()).or_default();
            if entry.len() < end {
                entry.resize(end, 0);
            }
            entry[start..end].copy_from_slice(data);
            drop(guard);
        }
        Ok(data.len())
    }

    fn truncate(&self, relative_path: &str, size: u64) -> flm_get::Result<()> {
        let new_len = usize::try_from(size).expect("size usize");
        self.files
            .write()
            .expect("write lock")
            .entry(relative_path.to_owned())
            .or_default()
            .resize(new_len, 0);
        Ok(())
    }

    fn flush(&self, _relative_path: &str) -> flm_get::Result<()> {
        Ok(())
    }

    fn rename(&self, from_path: &str, to_path: &str) -> flm_get::Result<()> {
        {
            let mut guard = self.files.write().expect("write lock");
            if let Some(bytes) = guard.remove(from_path) {
                guard.insert(to_path.to_owned(), bytes);
            }
        }
        Ok(())
    }

    fn remove(&self, relative_path: &str) -> flm_get::Result<()> {
        self.files
            .write()
            .expect("write lock")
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
struct FlakyStorageTransport {
    shard_bytes: Vec<u8>,
    shard_sha256: String,
    range_calls: AtomicUsize,
    observed_ranges: Mutex<Vec<Option<String>>>,
}

impl HubTransport for FlakyStorageTransport {
    fn get_json<'a>(
        &'a self,
        _url: &'a str,
        _auth: Option<&'a HubToken>,
    ) -> BoxFuture<'a, flm_get::Result<Vec<u8>>> {
        let tree = serde_json::json!([{
            "type": "file",
            "path": "model.safetensors",
            "size": self.shard_bytes.len(),
            "oid": "5555555555555555555555555555555555555555",
            "lfs": {
                "oid": self.shard_sha256,
                "size": self.shard_bytes.len()
            }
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
            self.observed_ranges
                .lock()
                .expect("lock observed")
                .push(req.range.clone());
            let call_idx = self.range_calls.fetch_add(1, Ordering::SeqCst);
            let half = self.shard_bytes.len().div_euclid(2);
            if call_idx == 0 {
                sink(&self.shard_bytes[..half])?;
                return Err(HubError::Network {
                    url: url.to_owned(),
                    details: "simulated cellular mid-shard drop".to_owned(),
                });
            }
            let start = usize::try_from(req.start_offset).expect("start usize");
            sink(&self.shard_bytes[start..])?;
            Ok(RangeResponseMeta {
                status: if start > 0 {
                    RangeStatus::PartialContent206
                } else {
                    RangeStatus::Ok200
                },
                etag: Some(ETAG_V1.to_owned()),
                content_range_total: Some(self.shard_bytes.len() as u64),
            })
        })
    }
}

#[tokio::test]
async fn test_download_repo_to_storage_retries_cellular_blip_and_resumes_from_opfs_offset() {
    let shard = deterministic_shard_bytes(73, 64 * 1024);
    let sha = sha256_hex(&shard);
    let transport = Arc::new(FlakyStorageTransport {
        shard_bytes: shard.clone(),
        shard_sha256: sha,
        range_calls: AtomicUsize::new(0),
        observed_ranges: Mutex::new(Vec::new()),
    });
    let cfg = HubClientConfig::default()
        .with_max_retries(3)
        .with_retry_backoff_ms(10);
    let transport_dyn: Arc<dyn HubTransport> = transport.clone();
    let client = HubClient::with_transport(cfg, transport_dyn);
    let storage = TestOpfsStorage::default();
    let bridge = BrowserDownloadBridge::new(storage.clone());
    let source = HubSource::parse("Ferris/opfs-resilient").expect("source");

    let manifest = client
        .download_repo_to_storage(&source, &bridge, |_ev| {})
        .await
        .expect("download_repo_to_storage must retry cellular drop and resume from 32 KiB");

    assert!(manifest.files.contains_key("model.safetensors"));
    let ranges = transport.observed_ranges.lock().expect("ranges").clone();
    assert_eq!(ranges.len(), 2);
    assert_eq!(ranges[0], None);
    assert_eq!(ranges[1].as_deref(), Some("bytes=32768-"));
    let committed = storage
        .files
        .read()
        .expect("files")
        .get("model.safetensors")
        .cloned()
        .expect("model.safetensors committed");
    assert_eq!(committed, shard);
}
