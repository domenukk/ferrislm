// verification-level: V5
//! Integration tests for `L106.H.1`:
//! 1. Multi-hundred-MiB (`200 MiB`) blob partitioned across `N = 8..16` concurrent `Range` requests,
//!    written via `FileExt::write_all_at` into a pre-truncated sparse `.part` file, passing full SHA-256 verification.
//! 2. `ChaosTcpProxy` / per-part stall injection: `8` consecutive stall timeouts on part `3`
//!    trigger `SlidingStallWatchdog` (`Err(PartStalled)`), persist partial sub-part progress (`part.completed_bytes`),
//!    and reconnect part `3` from `Range: bytes=<offset + completed>-<end>` without exhausting `max_retries = 6`
//!    or re-downloading parts `0..2, 4..N`.
//! 3. Daemon restart crash-safe resumption: resumes only incomplete parts recorded in `<file>.part.meta`.
#![cfg(test)]

use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use axum::{
    Router,
    body::Body,
    extract::State,
    http::{HeaderMap, StatusCode, header},
    response::Response,
    routing::get,
};
use flm_get::{
    DownloadCancel, DownloadSignal, HubClient, HubClientConfig, HubDownloadProgress, HubError,
    HubSource, MAX_MULTIPART_PARTS, MIN_MULTIPART_PART_BYTES, MULTIPART_THRESHOLD_BYTES,
    MultipartPartMeta, MultipartTransferMeta, plan_multipart_ranges, read_multipart_meta_sidecar,
    write_multipart_meta_sidecar,
};
use sha2::{Digest, Sha256};
use tokio::net::{TcpListener, TcpStream};

const ONE_MIB: usize = 1024 * 1024;
const TWO_HUNDRED_MIB_BLOCKS: usize = 200;
const TWO_HUNDRED_MIB_BYTES: u64 = (TWO_HUNDRED_MIB_BLOCKS * ONE_MIB) as u64;
const CONFIG_JSON_CONTENT: &[u8] = br#"{"model_type":"llama","hidden_size":64}"#;

type ObservedRangeMap = BTreeMap<usize, Vec<(u64, u64)>>;

fn deterministic_1mib_pattern() -> Arc<[u8]> {
    let mut block = Vec::with_capacity(ONE_MIB);
    for i in 0..ONE_MIB {
        let byte =
            u8::try_from((i.wrapping_mul(31).wrapping_add(17)) & 0xFF).unwrap_or_else(|err| {
                tracing::error!("{err}");
                0
            });
        block.push(byte);
    }
    Arc::from(block.into_boxed_slice())
}

fn compute_repeated_block_sha256(block: &[u8], repeat_count: usize) -> String {
    let mut hasher = Sha256::new();
    for _ in 0..repeat_count {
        hasher.update(block);
    }
    hex::encode(hasher.finalize())
}

fn slice_virtual_blob(block_1mib: &[u8], start: u64, end_inclusive: u64) -> Vec<u8> {
    let total_len = usize::try_from(end_inclusive.saturating_sub(start).saturating_add(1))
        .unwrap_or_else(|err| {
            tracing::error!("{err}");
            0
        });
    let mut out = Vec::with_capacity(total_len);
    let mut cur = start;
    while cur <= end_inclusive {
        let offset_in_block = usize::try_from(cur % (ONE_MIB as u64)).unwrap_or_else(|err| {
            tracing::error!("{err}");
            0
        });
        let max_in_block = ONE_MIB.saturating_sub(offset_in_block);
        let remaining = usize::try_from(end_inclusive.saturating_sub(cur).saturating_add(1))
            .unwrap_or_else(|err| {
                tracing::error!("{err}");
                0
            });
        let take = max_in_block.min(remaining);
        if let Some(sub) = block_1mib.get(offset_in_block..offset_in_block + take) {
            out.extend_from_slice(sub);
        }
        cur = cur.saturating_add(take as u64);
    }
    out
}

fn parse_http_byte_range(headers: &HeaderMap, total_size: u64) -> Option<(u64, u64)> {
    let raw = match headers.get(header::RANGE)?.to_str() {
        Ok(s) => s,
        Err(_err) => return None,
    };
    let spec = raw.trim().strip_prefix("bytes=")?;
    let (start_s, end_s) = spec.split_once('-')?;
    let start = match start_s.trim().parse::<u64>() {
        Ok(v) => v,
        Err(_err) => return None,
    };
    let end = if end_s.trim().is_empty() {
        total_size.saturating_sub(1)
    } else {
        match end_s.trim().parse::<u64>() {
            Ok(v) => v.min(total_size.saturating_sub(1)),
            Err(_err) => return None,
        }
    };
    Some((start, end))
}

/// TCP Chaos Proxy (`ChaosTcpProxy`) that forwards traffic between a local ephemeral port
/// and the upstream HTTP server so tests can run over a real proxy socket.
struct ChaosTcpProxy {
    listen_addr: std::net::SocketAddr,
    accepted_connections: Arc<AtomicUsize>,
    task: tokio::task::JoinHandle<()>,
}

impl ChaosTcpProxy {
    async fn spawn(upstream_addr: std::net::SocketAddr) -> std::io::Result<Self> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let listen_addr = listener.local_addr()?;
        let accepted_connections = Arc::new(AtomicUsize::new(0));
        let conn_counter = Arc::clone(&accepted_connections);

        let task = tokio::spawn(async move {
            while let Ok((mut inbound, _peer)) = listener.accept().await {
                conn_counter.fetch_add(1, Ordering::SeqCst);
                tokio::spawn(async move {
                    match TcpStream::connect(upstream_addr).await {
                        Ok(mut outbound) => {
                            if let Err(err) =
                                tokio::io::copy_bidirectional(&mut inbound, &mut outbound).await
                            {
                                tracing::trace!(error = %err, "ChaosTcpProxy connection closed");
                            }
                        }
                        Err(err) => {
                            tracing::trace!(error = %err, "ChaosTcpProxy upstream connect failed");
                        }
                    }
                });
            }
        });

        Ok(Self {
            listen_addr,
            accepted_connections,
            task,
        })
    }
}

impl Drop for ChaosTcpProxy {
    fn drop(&mut self) {
        self.task.abort();
    }
}

#[derive(Clone)]
struct MultipartServerState {
    block_1mib: Arc<[u8]>,
    blob_total_bytes: u64,
    blob_sha256: String,
    config_sha256: String,
    parts_geometry: Vec<MultipartPartMeta>,
    /// Per-part recorded `(start, end_inclusive)` Range headers.
    observed_part_ranges: Arc<Mutex<ObservedRangeMap>>,
    /// Number of consecutive stall timeouts to inject on `stalled_part_index`.
    stalls_to_inject_on_part_3: usize,
    /// Bytes delivered before stalling on each stalled attempt of part 3.
    bytes_before_stall: u64,
    /// Stall sleep duration (exceeds `chunk_idle_timeout_ms`).
    stall_sleep_duration: Duration,
}

impl MultipartServerState {
    fn identify_part_index(&self, start_offset: u64) -> usize {
        for part in &self.parts_geometry {
            let part_end = part.offset.saturating_add(part.size);
            if start_offset >= part.offset && start_offset < part_end {
                return part.part_index;
            }
        }
        0
    }
}

fn build_response_or_default(res: http::Result<Response>) -> Response {
    match res {
        Ok(r) => r,
        Err(_err) => Response::new(Body::empty()),
    }
}

async fn handle_tree_manifest(State(state): State<MultipartServerState>) -> Response {
    let manifest = serde_json::json!([
        {
            "type": "file",
            "path": "config.json",
            "size": CONFIG_JSON_CONTENT.len(),
            "oid": "1111111111111111111111111111111111111111",
            "lfs": {
                "oid": state.config_sha256,
                "size": CONFIG_JSON_CONTENT.len()
            }
        },
        {
            "type": "file",
            "path": "model.safetensors",
            "size": state.blob_total_bytes,
            "oid": "2222222222222222222222222222222222222222",
            "lfs": {
                "oid": state.blob_sha256,
                "size": state.blob_total_bytes
            }
        }
    ]);
    build_response_or_default(
        Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(manifest.to_string())),
    )
}

async fn handle_config_resolve() -> Response {
    build_response_or_default(
        Response::builder()
            .status(StatusCode::OK)
            .header(header::ETAG, "\"etag-config-v1\"")
            .body(Body::from(CONFIG_JSON_CONTENT.to_vec())),
    )
}

async fn handle_weights_resolve(
    State(state): State<MultipartServerState>,
    headers: HeaderMap,
) -> Response {
    let Some((start, end_inclusive)) = parse_http_byte_range(&headers, state.blob_total_bytes)
    else {
        return build_response_or_default(
            Response::builder()
                .status(StatusCode::BAD_REQUEST)
                .body(Body::from("Range header required for multipart test")),
        );
    };

    let part_idx = state.identify_part_index(start);
    let attempt_num_for_part = {
        let mut entries = state
            .observed_part_ranges
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let list = entries.entry(part_idx).or_default();
        list.push((start, end_inclusive));
        let len = list.len();
        drop(entries);
        len
    };

    if part_idx == 3 && attempt_num_for_part <= state.stalls_to_inject_on_part_3 {
        let slice_end = start
            .saturating_add(state.bytes_before_stall.saturating_sub(1))
            .min(end_inclusive);
        let partial_payload = slice_virtual_blob(&state.block_1mib, start, slice_end);
        let stall_dur = state.stall_sleep_duration;
        let content_len = end_inclusive.saturating_sub(start).saturating_add(1);

        let stream = futures::stream::unfold(
            (Some(partial_payload), stall_dur, false),
            |(opt_payload, dur, slept)| async move {
                if let Some(payload) = opt_payload {
                    Some((
                        Ok::<axum::body::Bytes, std::io::Error>(axum::body::Bytes::from(payload)),
                        (None, dur, false),
                    ))
                } else if !slept {
                    tokio::time::sleep(dur).await;
                    None
                } else {
                    None
                }
            },
        );

        return build_response_or_default(
            Response::builder()
                .status(StatusCode::PARTIAL_CONTENT)
                .header(header::ETAG, "\"etag-multipart-v1\"")
                .header(
                    header::CONTENT_RANGE,
                    format!("bytes {start}-{end_inclusive}/{}", state.blob_total_bytes),
                )
                .header(header::CONTENT_LENGTH, content_len.to_string())
                .body(Body::from_stream(stream)),
        );
    }

    let block_clone = Arc::clone(&state.block_1mib);
    let content_len = end_inclusive.saturating_sub(start).saturating_add(1);
    let stream = futures::stream::unfold(
        (start, end_inclusive, block_clone),
        |(cur, end_inc, block)| async move {
            if cur > end_inc {
                return None;
            }
            let chunk_end = cur
                .saturating_add((ONE_MIB as u64).saturating_sub(1))
                .min(end_inc);
            let chunk_vec = slice_virtual_blob(&block, cur, chunk_end);
            Some((
                Ok::<axum::body::Bytes, std::io::Error>(axum::body::Bytes::from(chunk_vec)),
                (chunk_end.saturating_add(1), end_inc, block),
            ))
        },
    );

    build_response_or_default(
        Response::builder()
            .status(StatusCode::PARTIAL_CONTENT)
            .header(header::ETAG, "\"etag-multipart-v1\"")
            .header(
                header::CONTENT_RANGE,
                format!("bytes {start}-{end_inclusive}/{}", state.blob_total_bytes),
            )
            .header(header::CONTENT_LENGTH, content_len.to_string())
            .body(Body::from_stream(stream)),
    )
}

async fn spawn_multipart_test_server(
    state: MultipartServerState,
) -> std::io::Result<std::net::SocketAddr> {
    let app = Router::new()
        .route(
            "/api/models/Ferris/multipart-test/tree/main",
            get(handle_tree_manifest),
        )
        .route(
            "/Ferris/multipart-test/resolve/main/config.json",
            get(handle_config_resolve),
        )
        .route(
            "/Ferris/multipart-test/resolve/main/model.safetensors",
            get(handle_weights_resolve),
        )
        .with_state(state);

    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, app).await {
            tracing::error!(error = %err, "multipart test server error");
        }
    });
    Ok(addr)
}

#[tokio::test]
async fn test_200mib_multipart_range_download_and_sha256_verification() {
    assert_eq!(MULTIPART_THRESHOLD_BYTES, 200 * 1024 * 1024);
    assert_eq!(MIN_MULTIPART_PART_BYTES, 100 * 1024 * 1024);
    assert_eq!(MAX_MULTIPART_PARTS, 16);

    // Verify default 1.6 GiB geometry produces 16 x 100 MiB non-overlapping ranges
    let sixteen_parts = plan_multipart_ranges(
        16 * MIN_MULTIPART_PART_BYTES,
        MIN_MULTIPART_PART_BYTES,
        MAX_MULTIPART_PARTS,
    );
    assert_eq!(sixteen_parts.len(), 16);
    for (idx, part) in sixteen_parts.iter().enumerate() {
        assert_eq!(part.part_index, idx);
        assert_eq!(part.offset, (idx as u64) * MIN_MULTIPART_PART_BYTES);
        assert_eq!(part.size, MIN_MULTIPART_PART_BYTES);
    }

    // Now download a full 200 MiB file partitioned across 8 concurrent 25 MiB Range requests
    // and verify its full on-disk SHA-256 checksum.
    let block_1mib = deterministic_1mib_pattern();
    let blob_sha256 = compute_repeated_block_sha256(&block_1mib, TWO_HUNDRED_MIB_BLOCKS);
    let config_sha256 = hex::encode(Sha256::digest(CONFIG_JSON_CONTENT));
    let part_size_25mib = 25 * 1024 * 1024_u64;
    let parts_geometry = plan_multipart_ranges(TWO_HUNDRED_MIB_BYTES, part_size_25mib, 16);
    assert_eq!(parts_geometry.len(), 8);

    let observed_ranges = Arc::new(Mutex::new(BTreeMap::new()));
    let server_state = MultipartServerState {
        block_1mib: Arc::clone(&block_1mib),
        blob_total_bytes: TWO_HUNDRED_MIB_BYTES,
        blob_sha256: blob_sha256.clone(),
        config_sha256,
        parts_geometry,
        observed_part_ranges: Arc::clone(&observed_ranges),
        stalls_to_inject_on_part_3: 0,
        bytes_before_stall: 0,
        stall_sleep_duration: Duration::from_millis(500),
    };
    let server_addr = spawn_multipart_test_server(server_state)
        .await
        .expect("spawn server");

    let temp_dir = tempfile::tempdir().expect("create tempdir");
    let cfg = HubClientConfig::default()
        .with_endpoint(&format!("http://{server_addr}"))
        .expect("set endpoint")
        .with_min_multipart_part_bytes(part_size_25mib)
        .with_max_multipart_parts(16);
    let client = HubClient::with_config(cfg);
    let source = HubSource::parse("Ferris/multipart-test").expect("parse source");

    let downloaded_dir = client
        .download_repo(&source, temp_dir.path(), None, |_p| {})
        .await
        .expect("200 MiB multipart download must succeed and pass SHA-256 verification");

    let final_weights = downloaded_dir.join("model.safetensors");
    let meta = std::fs::metadata(&final_weights).expect("stat final model.safetensors");
    assert_eq!(meta.len(), TWO_HUNDRED_MIB_BYTES);

    let observed = observed_ranges
        .lock()
        .expect("lock observed_ranges")
        .clone();
    assert_eq!(
        observed.len(),
        8,
        "200 MiB file must be downloaded across all 8 concurrent Range parts"
    );
    for part_idx in 0..8 {
        let reqs = observed
            .get(&part_idx)
            .expect("each part 0..8 must be requested");
        assert_eq!(reqs.len(), 1, "part {part_idx} should succeed in 1 request");
    }
}

#[tokio::test]
async fn test_eight_consecutive_stalls_on_part_3_via_chaos_proxy_succeeds_without_budget_exhaustion()
 {
    let block_1mib = deterministic_1mib_pattern();
    let total_blocks = 16usize; // 16 MiB across 8 x 2 MiB parts for fast stall testing
    let total_bytes = (total_blocks * ONE_MIB) as u64;
    let part_bytes = 2 * (ONE_MIB as u64);
    let blob_sha256 = compute_repeated_block_sha256(&block_1mib, total_blocks);
    let config_sha256 = hex::encode(Sha256::digest(CONFIG_JSON_CONTENT));
    let parts_geometry = plan_multipart_ranges(total_bytes, part_bytes, 16);
    assert_eq!(parts_geometry.len(), 8);

    let step_bytes = 128 * 1024_u64; // 128 KiB delivered before each of the 8 consecutive stalls
    let observed_ranges = Arc::new(Mutex::new(BTreeMap::new()));
    let server_state = MultipartServerState {
        block_1mib: Arc::clone(&block_1mib),
        blob_total_bytes: total_bytes,
        blob_sha256,
        config_sha256,
        parts_geometry: parts_geometry.clone(),
        observed_part_ranges: Arc::clone(&observed_ranges),
        stalls_to_inject_on_part_3: 8,
        bytes_before_stall: step_bytes,
        stall_sleep_duration: Duration::from_millis(300),
    };
    let upstream_addr = spawn_multipart_test_server(server_state)
        .await
        .expect("spawn upstream");
    let chaos_proxy = ChaosTcpProxy::spawn(upstream_addr)
        .await
        .expect("spawn chaos proxy");

    let temp_dir = tempfile::tempdir().expect("create tempdir");
    let cfg = HubClientConfig::default()
        .with_endpoint(&format!("http://{}", chaos_proxy.listen_addr))
        .expect("set proxy endpoint")
        .with_multipart_threshold_bytes(total_bytes)
        .with_min_multipart_part_bytes(part_bytes)
        .with_max_multipart_parts(16)
        .with_max_retries(6) // Hard-error retry budget is 6, while we inject 8 stalls!
        .with_chunk_idle_timeout_ms(60)
        .with_retry_backoff_ms(5);
    let client = HubClient::with_config(cfg);
    let source = HubSource::parse("Ferris/multipart-test").expect("parse source");

    let downloaded_dir = client
        .download_repo(&source, temp_dir.path(), None, |_p| {})
        .await
        .expect("8 consecutive stalls on part 3 must not exhaust max_retries = 6");

    assert!(downloaded_dir.join("model.safetensors").exists());
    assert!(chaos_proxy.accepted_connections.load(Ordering::SeqCst) >= 1);

    let observed = observed_ranges
        .lock()
        .expect("lock observed_ranges")
        .clone();
    for part_idx in 0..8 {
        let reqs = observed
            .get(&part_idx)
            .expect("part must have recorded Range requests");
        if part_idx == 3 {
            assert_eq!(
                reqs.len(),
                9,
                "part 3 must make 8 stalled attempts + 1 final completion attempt = 9 Range requests"
            );
            let part_3_base = parts_geometry[3].offset;
            let part_3_end = parts_geometry[3].end_byte_inclusive();
            for (attempt_idx, &(req_start, req_end)) in reqs.iter().enumerate() {
                let expected_start = part_3_base.saturating_add((attempt_idx as u64) * step_bytes);
                assert_eq!(
                    req_start, expected_start,
                    "part 3 reconnect #{attempt_idx} must resume at exact sub-part byte offset"
                );
                assert_eq!(req_end, part_3_end);
            }
        } else {
            assert_eq!(
                reqs.len(),
                1,
                "non-stalled part {part_idx} must NOT be re-downloaded when part 3 stalls"
            );
        }
    }
}

#[tokio::test]
async fn test_daemon_restart_resumes_only_incomplete_parts_from_part_meta() {
    let block_1mib = deterministic_1mib_pattern();
    let total_blocks = 8usize; // 8 MiB across 8 x 1 MiB parts
    let total_bytes = (total_blocks * ONE_MIB) as u64;
    let part_bytes = ONE_MIB as u64;
    let blob_sha256 = compute_repeated_block_sha256(&block_1mib, total_blocks);
    let config_sha256 = hex::encode(Sha256::digest(CONFIG_JSON_CONTENT));
    let mut parts_geometry = plan_multipart_ranges(total_bytes, part_bytes, 16);
    assert_eq!(parts_geometry.len(), 8);

    let temp_dir = tempfile::tempdir().expect("create tempdir");
    let repo_dir = temp_dir.path().join("Ferris--multipart-test");
    std::fs::create_dir_all(&repo_dir).expect("create repo_dir");
    let part_path = repo_dir.join("model.safetensors.part");

    // Pre-populate `.part` and `.part.meta` simulating a crash where:
    // - Parts 0, 1, 2, 4, 6, 7 are 100% complete
    // - Part 3 is 50% complete (512 KiB of 1 MiB written)
    // - Part 5 is 0% complete (0 B of 1 MiB written)
    let mut initial_disk_bytes = slice_virtual_blob(&block_1mib, 0, total_bytes - 1);
    let half_mib = (ONE_MIB >> 1) as u64;
    // Zero out the incomplete tail of Part 3 and all of Part 5 on disk so SHA-256 will FAIL
    // unless the resumed client actually downloads and writes those exact ranges!
    let p3_tail_start = usize::try_from(parts_geometry[3].offset + half_mib).expect("p3 tail");
    let p3_end = usize::try_from(parts_geometry[3].offset + part_bytes).expect("p3 end");
    initial_disk_bytes[p3_tail_start..p3_end].fill(0xAA);

    let p5_start = usize::try_from(parts_geometry[5].offset).expect("p5 start");
    let p5_end = usize::try_from(parts_geometry[5].offset + part_bytes).expect("p5 end");
    initial_disk_bytes[p5_start..p5_end].fill(0xBB);

    std::fs::write(&part_path, &initial_disk_bytes).expect("write pre-crash .part file");

    for part in &mut parts_geometry {
        part.completed_bytes = match part.part_index {
            3 => half_mib,
            5 => 0,
            _ => part.size,
        };
    }
    let committed_sum: u64 = parts_geometry.iter().map(|p| p.completed_bytes).sum();
    let pre_crash_meta = MultipartTransferMeta {
        etag: Some("\"etag-multipart-v1\"".to_owned()),
        expected_size: total_bytes,
        committed_bytes: committed_sum,
        parts: parts_geometry.clone(),
    };
    write_multipart_meta_sidecar(&part_path, &pre_crash_meta).await;

    let read_back = read_multipart_meta_sidecar(&part_path)
        .await
        .expect("read back multipart .part.meta");
    assert_eq!(read_back.parts[3].completed_bytes, half_mib);
    assert_eq!(read_back.parts[5].completed_bytes, 0);

    let observed_ranges = Arc::new(Mutex::new(BTreeMap::new()));
    let server_state = MultipartServerState {
        block_1mib: Arc::clone(&block_1mib),
        blob_total_bytes: total_bytes,
        blob_sha256,
        config_sha256,
        parts_geometry: parts_geometry.clone(),
        observed_part_ranges: Arc::clone(&observed_ranges),
        stalls_to_inject_on_part_3: 0,
        bytes_before_stall: 0,
        stall_sleep_duration: Duration::from_millis(500),
    };
    let server_addr = spawn_multipart_test_server(server_state)
        .await
        .expect("spawn server");

    let cfg = HubClientConfig::default()
        .with_endpoint(&format!("http://{server_addr}"))
        .expect("set endpoint")
        .with_multipart_threshold_bytes(total_bytes)
        .with_min_multipart_part_bytes(part_bytes)
        .with_max_multipart_parts(16);
    let client = HubClient::with_config(cfg);
    let source = HubSource::parse("Ferris/multipart-test").expect("parse source");

    let downloaded_dir = client
        .download_repo(
            &source,
            temp_dir.path(),
            Some("Ferris--multipart-test"),
            |_p| {},
        )
        .await
        .expect("daemon restart must resume only incomplete parts 3 and 5 and pass SHA-256");

    assert!(downloaded_dir.join("model.safetensors").exists());
    assert!(!part_path.exists(), ".part file must be promoted");
    assert!(
        read_multipart_meta_sidecar(&part_path).await.is_none(),
        ".part.meta sidecar must be removed after promotion"
    );

    let observed = observed_ranges
        .lock()
        .expect("lock observed_ranges")
        .clone();
    // Completed parts 0, 1, 2, 4, 6, 7 must make ZERO HTTP requests
    for completed_idx in [0usize, 1, 2, 4, 6, 7] {
        assert!(
            !observed.contains_key(&completed_idx),
            "completed part {completed_idx} must not be re-requested on resume"
        );
    }
    // Part 3 must request only [offset_3 + 512 KiB, end_3]
    let p3_reqs = observed.get(&3).expect("part 3 must be resumed");
    assert_eq!(
        p3_reqs,
        &vec![(
            parts_geometry[3].offset + half_mib,
            parts_geometry[3].end_byte_inclusive()
        )]
    );
    // Part 5 must request [offset_5, end_5]
    let p5_reqs = observed.get(&5).expect("part 5 must be resumed");
    assert_eq!(
        p5_reqs,
        &vec![(
            parts_geometry[5].offset,
            parts_geometry[5].end_byte_inclusive()
        )]
    );
}

#[tokio::test]
async fn test_multipart_cooperative_pause_persists_sub_stride_progress_and_resumes() {
    let block_1mib = deterministic_1mib_pattern();
    let total_blocks = 16usize; // 16 MiB across 8 x 2 MiB parts (each part < 4 MiB stride)
    let total_bytes = (total_blocks * ONE_MIB) as u64;
    let part_bytes = 2 * (ONE_MIB as u64);
    let blob_sha256 = compute_repeated_block_sha256(&block_1mib, total_blocks);
    let config_sha256 = hex::encode(Sha256::digest(CONFIG_JSON_CONTENT));
    let parts_geometry = plan_multipart_ranges(total_bytes, part_bytes, 16);
    assert_eq!(parts_geometry.len(), 8);

    let observed_ranges = Arc::new(Mutex::new(BTreeMap::new()));
    let server_state = MultipartServerState {
        block_1mib: Arc::clone(&block_1mib),
        blob_total_bytes: total_bytes,
        blob_sha256,
        config_sha256,
        parts_geometry,
        observed_part_ranges: Arc::clone(&observed_ranges),
        stalls_to_inject_on_part_3: 1,
        bytes_before_stall: 512 * 1024, // 512 KiB (< 4 MiB flush stride) before stall on part 3
        stall_sleep_duration: Duration::from_millis(500),
    };
    let server_addr = spawn_multipart_test_server(server_state)
        .await
        .expect("spawn server");

    let temp_dir = tempfile::tempdir().expect("create tempdir");
    let cfg = HubClientConfig::default()
        .with_endpoint(&format!("http://{server_addr}"))
        .expect("set endpoint")
        .with_multipart_threshold_bytes(total_bytes)
        .with_min_multipart_part_bytes(part_bytes)
        .with_max_multipart_parts(16);
    let client_first = HubClient::with_config(cfg.clone());
    let source = HubSource::parse("Ferris/multipart-test").expect("parse source");

    // Pause as soon as >= 4 MiB has been committed across the 8 parts (while part 3 is stalled at 512 KiB).
    let (signal_tx, signal_rx) = tokio::sync::watch::channel(DownloadSignal::Running);
    let first_res = client_first
        .download_repo_with_cancel(
            &source,
            temp_dir.path(),
            Some("Ferris--multipart-test"),
            DownloadCancel::from_signal_watch(signal_rx),
            |ev| {
                if let HubDownloadProgress::Downloading {
                    current_file,
                    done_bytes,
                    ..
                } = &ev
                    && current_file == "model.safetensors"
                    && *done_bytes >= 7 * (ONE_MIB as u64)
                {
                    let tx = signal_tx.clone();
                    tokio::spawn(async move {
                        tokio::time::sleep(Duration::from_millis(40)).await;
                        let _prev = tx.send_replace(DownloadSignal::Paused);
                    });
                }
            },
        )
        .await;

    assert!(
        matches!(first_res, Err(HubError::Cancelled { .. })),
        "Paused multipart download must return HubError::Cancelled: {first_res:?}"
    );

    let repo_dir = temp_dir.path().join("Ferris--multipart-test");
    let part_path = repo_dir.join("model.safetensors.part");
    assert!(
        part_path.exists(),
        ".part file must remain on disk on pause"
    );
    let saved_meta = read_multipart_meta_sidecar(&part_path)
        .await
        .expect(".part.meta must be flushed when try_join_all exits on pause");
    assert!(
        saved_meta.committed_bytes >= 4 * (ONE_MIB as u64),
        "expected >= 4 MiB committed in .part.meta on pause, got {}",
        saved_meta.committed_bytes
    );
    assert_eq!(
        saved_meta.parts[3].completed_bytes,
        512 * 1024,
        "sub-stride 512 KiB progress on part 3 must be persisted to .part.meta on pause"
    );

    // Resume with a fresh HubClient and verify it emits Resuming and completes SHA-256 verification.
    let client_second = HubClient::with_config(cfg);
    let mut saw_resuming = false;
    let downloaded_dir = client_second
        .download_repo(
            &source,
            temp_dir.path(),
            Some("Ferris--multipart-test"),
            |ev| {
                if let HubDownloadProgress::Resuming {
                    current_file,
                    resumed_file_bytes,
                    ..
                } = &ev
                    && current_file == "model.safetensors"
                    && *resumed_file_bytes == saved_meta.committed_bytes
                {
                    saw_resuming = true;
                }
            },
        )
        .await
        .expect("resumed multipart download must succeed and pass SHA-256");

    assert!(
        saw_resuming,
        "resumed multipart download must emit HubDownloadProgress::Resuming with saved committed_bytes"
    );
    assert!(downloaded_dir.join("model.safetensors").exists());
    assert!(!part_path.exists());
}
