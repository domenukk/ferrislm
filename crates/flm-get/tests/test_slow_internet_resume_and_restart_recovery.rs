// verification-level: V5
//! End-to-end integration tests for `flm-get` slow-internet resilience, per-chunk stall timeouts,
//! mid-stream TCP drop `Range: bytes=<offset>-` resumption, and process quit / pause restart recovery.
#![cfg(test)]
#![forbid(unsafe_code)]

mod common;

use std::{
    net::SocketAddr,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use axum::{
    Router,
    body::{Body, Bytes},
    extract::{Path as AxumPath, State},
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
    routing::get,
};
use flm_get::{
    DownloadCancel, DownloadSignal, HubClient, HubDownloadProgress, HubError, HubSource,
    VerifiedManifest,
    constants::{FILE_DOWNLOADING_MARKER, FILE_FAILED_MARKER, FILE_VERIFIED_MANIFEST, PART_SUFFIX},
    verify::{compute_git_blob_sha1_hex, compute_sha256_hex, read_part_meta_sidecar},
};
use tempfile::tempdir;
use tokio::sync::watch;

const SHARD_TOTAL_BYTES: usize = 64 * 1024;
const CHUNK_SIZE_BYTES: usize = 4 * 1024;
const HALF_SHARD_BYTES: usize = SHARD_TOTAL_BYTES >> 1;
const CHUNK_TRICKLE_DELAY: Duration = Duration::from_millis(25);
const CHUNK_IDLE_TIMEOUT_MS: u64 = 120;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FaultScenario {
    /// Trickle chunks slowly (total time > `chunk_idle_timeout_ms`), drop TCP halfway on attempt 0,
    /// and complete via `206 Partial Content` on attempt 1.
    SlowTrickleWithHalfwayDrop,
    /// Stream chunks slowly so caller can pause or quit at 50%, then resume in a second invocation.
    ProcessQuitAndRestartAtHalf,
    /// Inject a genuine stall (> `chunk_idle_timeout_ms`) on attempt 0, a `503 Retry-After` on
    /// attempt 1, and complete on attempt 2.
    StallThenRetryAfter503,
}

struct SlowMockServerState {
    scenario: FaultScenario,
    config_bytes: Vec<u8>,
    shard_bytes: Vec<u8>,
    shard_sha256: String,
    shard_attempts: AtomicUsize,
    recorded_ranges: Mutex<Vec<Option<String>>>,
    total_shard_bytes_sent: AtomicUsize,
}

fn build_test_safetensors_shard(total_bytes: usize) -> Vec<u8> {
    let base_header = br#"{"__metadata__":{"format":"pt"},"weight":{"dtype":"F32","shape":[1024],"data_offsets":[0,4096]}}"#;
    let rem = (8 + base_header.len()) % 4096;
    let pad = if rem != 0 { 4096 - rem } else { 0 };
    let mut header = base_header.to_vec();
    header.extend(std::iter::repeat_n(b' ', pad));
    let header_len_u64 = header.len() as u64;

    let mut out = Vec::with_capacity(total_bytes);
    out.extend_from_slice(&header_len_u64.to_le_bytes());
    out.extend_from_slice(&header);
    while out.len() < total_bytes {
        let idx = out.len();
        let byte = u8::try_from((idx.wrapping_mul(37).wrapping_add(13)) % 251).unwrap_or(1);
        out.push(byte);
    }
    out
}

fn parse_range_start_offset(headers: &HeaderMap) -> Option<(usize, String)> {
    let raw = match headers.get(header::RANGE)?.to_str() {
        Ok(s) => s,
        Err(_err) => return None,
    };
    let start_str = raw.trim().strip_prefix("bytes=")?.split('-').next()?;
    let start = match start_str.trim().parse::<usize>() {
        Ok(v) => v,
        Err(_err) => return None,
    };
    Some((start, raw.trim().to_owned()))
}

async fn handle_tree(State(state): State<Arc<SlowMockServerState>>) -> Response {
    let config_oid = compute_git_blob_sha1_hex(&state.config_bytes);
    let tree_json = serde_json::json!([
        {
            "type": "file",
            "oid": config_oid,
            "size": state.config_bytes.len(),
            "path": "config.json"
        },
        {
            "type": "file",
            "oid": "2222222222222222222222222222222222222222",
            "size": state.shard_bytes.len(),
            "lfs": {
                "oid": state.shard_sha256,
                "size": state.shard_bytes.len(),
                "pointerSize": 130
            },
            "path": "model.safetensors"
        }
    ]);
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "application/json")],
        Body::from(tree_json.to_string()),
    )
        .into_response()
}

async fn handle_resolve(
    AxumPath((_owner, _repo, _rev, file_path)): AxumPath<(String, String, String, String)>,
    headers: HeaderMap,
    State(state): State<Arc<SlowMockServerState>>,
) -> Response {
    if file_path == "config.json" {
        return (
            StatusCode::OK,
            [(header::ETAG, "\"etag-config-v1\"")],
            Body::from(state.config_bytes.clone()),
        )
            .into_response();
    }
    if file_path != "model.safetensors" {
        return (StatusCode::NOT_FOUND, Body::from("not found")).into_response();
    }

    let parsed_range = parse_range_start_offset(&headers);
    let start_offset = parsed_range.as_ref().map_or(0, |(off, _)| *off);
    state
        .recorded_ranges
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(parsed_range.map(|(_, raw)| raw));

    let attempt = state.shard_attempts.fetch_add(1, Ordering::SeqCst);
    let total_len = state.shard_bytes.len();
    if start_offset >= total_len {
        return Response::builder()
            .status(StatusCode::RANGE_NOT_SATISFIABLE)
            .header(header::CONTENT_RANGE, format!("bytes */{total_len}"))
            .body(Body::empty())
            .expect("valid HTTP response");
    }

    match state.scenario {
        FaultScenario::SlowTrickleWithHalfwayDrop => {
            let end_offset = if attempt == 0 {
                HALF_SHARD_BYTES
            } else {
                total_len
            };
            let slice = state
                .shard_bytes
                .get(start_offset..end_offset)
                .unwrap_or(&[])
                .to_vec();
            let drop_at_end = attempt == 0;
            let state_clone = Arc::clone(&state);
            let chunks: Vec<Vec<u8>> = slice
                .chunks(CHUNK_SIZE_BYTES)
                .map(ToOwned::to_owned)
                .collect();
            let stream = futures::stream::unfold((chunks, 0usize), move |(chunks, idx)| {
                let st = Arc::clone(&state_clone);
                async move {
                    if let Some(chunk) = chunks.get(idx).cloned() {
                        tokio::time::sleep(CHUNK_TRICKLE_DELAY).await;
                        st.total_shard_bytes_sent
                            .fetch_add(chunk.len(), Ordering::SeqCst);
                        return Some((
                            Ok::<Bytes, std::io::Error>(Bytes::from(chunk)),
                            (chunks, idx + 1),
                        ));
                    }
                    if drop_at_end && idx == chunks.len() {
                        tokio::time::sleep(CHUNK_TRICKLE_DELAY).await;
                        return Some((
                            Err(std::io::Error::new(
                                std::io::ErrorKind::ConnectionReset,
                                "simulated halfway TCP drop",
                            )),
                            (chunks, idx + 1),
                        ));
                    }
                    None
                }
            });

            let mut builder = Response::builder()
                .status(if start_offset > 0 {
                    StatusCode::PARTIAL_CONTENT
                } else {
                    StatusCode::OK
                })
                .header(header::ETAG, "\"etag-shard-v1\"");
            if start_offset > 0 {
                builder = builder.header(
                    header::CONTENT_RANGE,
                    format!("bytes {start_offset}-{}/{total_len}", total_len - 1),
                );
            }
            builder
                .body(Body::from_stream(stream))
                .expect("valid HTTP response")
        }
        FaultScenario::ProcessQuitAndRestartAtHalf => {
            let slice = state
                .shard_bytes
                .get(start_offset..total_len)
                .unwrap_or(&[])
                .to_vec();
            let state_clone = Arc::clone(&state);
            let chunks: Vec<Vec<u8>> = slice
                .chunks(CHUNK_SIZE_BYTES)
                .map(ToOwned::to_owned)
                .collect();
            let stream = futures::stream::unfold((chunks, 0usize), move |(chunks, idx)| {
                let st = Arc::clone(&state_clone);
                async move {
                    let chunk = chunks.get(idx)?.clone();
                    tokio::time::sleep(CHUNK_TRICKLE_DELAY).await;
                    st.total_shard_bytes_sent
                        .fetch_add(chunk.len(), Ordering::SeqCst);
                    Some((
                        Ok::<Bytes, std::io::Error>(Bytes::from(chunk)),
                        (chunks, idx + 1),
                    ))
                }
            });

            let mut builder = Response::builder()
                .status(if start_offset > 0 {
                    StatusCode::PARTIAL_CONTENT
                } else {
                    StatusCode::OK
                })
                .header(header::ETAG, "\"etag-shard-restart\"");
            if start_offset > 0 {
                builder = builder.header(
                    header::CONTENT_RANGE,
                    format!("bytes {start_offset}-{}/{total_len}", total_len - 1),
                );
            }
            builder
                .body(Body::from_stream(stream))
                .expect("valid HTTP response")
        }
        FaultScenario::StallThenRetryAfter503 => {
            if attempt == 0 {
                let first_quarter = (start_offset + 16 * 1024).min(total_len);
                let prefix = state
                    .shard_bytes
                    .get(start_offset..first_quarter)
                    .unwrap_or(&[])
                    .to_vec();
                state
                    .total_shard_bytes_sent
                    .fetch_add(prefix.len(), Ordering::SeqCst);
                let stream = futures::stream::unfold(0usize, move |step| {
                    let p = prefix.clone();
                    async move {
                        match step {
                            0 => Some((Ok::<Bytes, std::io::Error>(Bytes::from(p)), 1)),
                            1 => {
                                // Sleep longer than CHUNK_IDLE_TIMEOUT_MS (120ms)
                                tokio::time::sleep(Duration::from_millis(300)).await;
                                None
                            }
                            _ => None,
                        }
                    }
                });
                return Response::builder()
                    .status(StatusCode::OK)
                    .header(header::ETAG, "\"etag-stall-v1\"")
                    .body(Body::from_stream(stream))
                    .expect("valid HTTP response");
            }
            if attempt == 1 {
                return Response::builder()
                    .status(StatusCode::SERVICE_UNAVAILABLE)
                    .header(header::RETRY_AFTER, "0.1")
                    .body(Body::from("upstream overloaded"))
                    .expect("valid HTTP response");
            }
            let slice = state
                .shard_bytes
                .get(start_offset..total_len)
                .unwrap_or(&[])
                .to_vec();
            state
                .total_shard_bytes_sent
                .fetch_add(slice.len(), Ordering::SeqCst);
            Response::builder()
                .status(if start_offset > 0 {
                    StatusCode::PARTIAL_CONTENT
                } else {
                    StatusCode::OK
                })
                .header(header::ETAG, "\"etag-stall-v1\"")
                .header(
                    header::CONTENT_RANGE,
                    format!("bytes {start_offset}-{}/{total_len}", total_len - 1),
                )
                .body(Body::from(slice))
                .expect("valid HTTP response")
        }
    }
}

async fn spawn_slow_mock_server(
    scenario: FaultScenario,
) -> std::io::Result<(SocketAddr, Arc<SlowMockServerState>)> {
    let config_bytes = br#"{"architectures":["Qwen2ForCausalLM"],"hidden_size":64}"#.to_vec();
    let shard_bytes = build_test_safetensors_shard(SHARD_TOTAL_BYTES);
    let shard_sha256 = compute_sha256_hex(&shard_bytes);
    let state = Arc::new(SlowMockServerState {
        scenario,
        config_bytes,
        shard_bytes,
        shard_sha256,
        shard_attempts: AtomicUsize::new(0),
        recorded_ranges: Mutex::new(Vec::new()),
        total_shard_bytes_sent: AtomicUsize::new(0),
    });

    let app = Router::new()
        .route("/api/models/{owner}/{repo}/tree/{rev}", get(handle_tree))
        .route(
            "/{owner}/{repo}/resolve/{rev}/{*file_path}",
            get(handle_resolve),
        )
        .with_state(Arc::clone(&state));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, app).await {
            tracing::error!(error = %err, "slow mock server failed");
        }
    });
    Ok((addr, state))
}

/// 1. Verify that a slow-trickling download whose total wall-clock time (`~400ms` across 16 chunks)
///    exceeds `chunk_idle_timeout_ms` (`120ms`) never times out while chunks keep arriving,
///    automatically reconnects with `Range: bytes=32768-` (`206 Partial Content`) when the TCP
///    connection drops halfway through, and completes with a valid SHA-256 digest.
#[tokio::test]
async fn test_slow_trickle_exceeding_idle_timeout_and_halfway_tcp_drop_range_resume() {
    let (addr, state) = spawn_slow_mock_server(FaultScenario::SlowTrickleWithHalfwayDrop)
        .await
        .expect("spawn slow mock server");
    let source = HubSource::parse(&format!("http://{addr}/flm/slow-trickle/tree/main"))
        .expect("parse source");
    let temp = tempdir().expect("create tempdir");

    // 16 chunks * 25ms = 400ms total transfer time, which is >3x the 120ms per-chunk stall timeout!
    let config = common::hermetic_config()
        .with_chunk_idle_timeout_ms(CHUNK_IDLE_TIMEOUT_MS)
        .with_low_speed_floor(0, 0)
        .with_retry_backoff_ms(15)
        .with_max_retries(4)
        .with_max_parallel_files(1)
        .expect("set max_parallel_files=1");
    let client = HubClient::with_config(config);

    let mut events = Vec::new();
    let model_dir = client
        .download_repo(&source, temp.path(), None, |ev| events.push(ev))
        .await
        .expect("slow trickle download with halfway TCP drop must succeed");

    let ranges = state
        .recorded_ranges
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(
        ranges,
        vec![None, Some(format!("bytes={HALF_SHARD_BYTES}-"))],
        "client must reconnect at exact halfway byte offset via Range header"
    );
    assert_eq!(
        state.total_shard_bytes_sent.load(Ordering::SeqCst),
        SHARD_TOTAL_BYTES,
        "server must transmit each byte of the shard exactly once across the halfway drop"
    );

    let disk_shard =
        std::fs::read(model_dir.join("model.safetensors")).expect("read final model.safetensors");
    assert_eq!(disk_shard, state.shard_bytes);
    assert_eq!(compute_sha256_hex(&disk_shard), state.shard_sha256);

    assert!(
        events
            .iter()
            .any(|e| matches!(e, HubDownloadProgress::Retrying { resume_offset, .. } if *resume_offset == HALF_SHARD_BYTES as u64)),
        "expected Retrying event reporting resume_offset = {HALF_SHARD_BYTES}"
    );
    assert!(
        events.iter().any(|e| matches!(
            e,
            HubDownloadProgress::Resuming {
                resumed_file_bytes,
                ..
            } if *resumed_file_bytes == HALF_SHARD_BYTES as u64
        )),
        "expected Resuming event reporting resumed_file_bytes = {HALF_SHARD_BYTES}"
    );
    assert!(!model_dir.join(FILE_DOWNLOADING_MARKER).exists());
    assert!(!model_dir.join(FILE_FAILED_MARKER).exists());
}

/// 2. Simulate process pause/quit at 50% (`.part` file on disk), then invoke `flm-get` again in a
///    fresh `HubClient` call and verify it re-hashes the `.part` prefix, sends `Range: bytes=<offset>-`,
///    downloads only the remaining 50%, and passes SHA-256 verification.
#[tokio::test]
async fn test_process_pause_or_quit_at_50_percent_and_restart_recovery_rehashes_part_prefix() {
    let (addr, state) = spawn_slow_mock_server(FaultScenario::ProcessQuitAndRestartAtHalf)
        .await
        .expect("spawn slow mock server");
    let source = HubSource::parse(&format!("http://{addr}/flm/restart-recovery/tree/main"))
        .expect("parse source");
    let temp = tempdir().expect("create tempdir");

    let config = common::hermetic_config()
        .with_chunk_idle_timeout_ms(CHUNK_IDLE_TIMEOUT_MS)
        .with_low_speed_floor(0, 0)
        .with_retry_backoff_ms(10)
        .with_max_retries(3)
        .with_max_parallel_files(1)
        .expect("set max_parallel_files=1");
    let client_first = HubClient::with_config(config.clone());

    // Invocation 1: Trigger cooperative pause (`DownloadSignal::Paused`) as soon as model.safetensors reaches 50%
    let (signal_tx, signal_rx) = watch::channel(DownloadSignal::Running);
    let first_res = client_first
        .download_repo_with_cancel(
            &source,
            temp.path(),
            None,
            DownloadCancel::from_signal_watch(signal_rx),
            |ev| {
                if let HubDownloadProgress::Downloading {
                    current_file,
                    done_bytes,
                    ..
                } = &ev
                    && current_file == "model.safetensors"
                    && *done_bytes >= (state.config_bytes.len() + HALF_SHARD_BYTES) as u64
                {
                    let _prev = signal_tx.send_replace(DownloadSignal::Paused);
                }
            },
        )
        .await;

    assert!(
        matches!(first_res, Err(HubError::Cancelled { .. })),
        "Paused invocation must return HubError::Cancelled while preserving .part file: {first_res:?}"
    );

    let target_dir = temp.path().join("restart-recovery");
    let part_path = target_dir.join(format!("model.safetensors{PART_SUFFIX}"));
    assert!(
        part_path.exists(),
        ".part file must be preserved on disk when paused/interrupted at 50%"
    );
    let part_len_on_disk = std::fs::metadata(&part_path)
        .expect("stat .part file")
        .len();
    assert!(
        part_len_on_disk >= HALF_SHARD_BYTES as u64 && part_len_on_disk < SHARD_TOTAL_BYTES as u64,
        "expected .part file to hold ~50% of shard bytes, found {part_len_on_disk}"
    );
    let part_meta = read_part_meta_sidecar(&part_path)
        .await
        .expect(".part.meta sidecar must be persisted on pause");
    assert_eq!(part_meta.committed_bytes, part_len_on_disk);
    assert_eq!(part_meta.etag.as_deref(), Some("\"etag-shard-restart\""));

    // Invocation 2: Fresh HubClient instance resumes from the on-disk .part file
    let client_second = HubClient::with_config(config);
    let mut resume_events = Vec::new();
    let recovered_dir = client_second
        .download_repo(&source, temp.path(), None, |ev| resume_events.push(ev))
        .await
        .expect("second invocation must resume from .part, re-hash prefix, and pass SHA-256");

    assert_eq!(recovered_dir, target_dir);
    assert!(
        !resume_events.is_empty(),
        "resume must emit progress events"
    );
    assert!(!part_path.exists(), ".part file must be promoted");
    assert!(!target_dir.join(FILE_DOWNLOADING_MARKER).exists());
    assert!(!target_dir.join(FILE_FAILED_MARKER).exists());

    let ranges = state
        .recorded_ranges
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(
        ranges,
        vec![None, Some(format!("bytes={part_len_on_disk}-"))],
        "second invocation must send Range: bytes={part_len_on_disk}-"
    );

    let final_shard =
        std::fs::read(target_dir.join("model.safetensors")).expect("read final model.safetensors");
    assert_eq!(final_shard, state.shard_bytes);
    assert_eq!(compute_sha256_hex(&final_shard), state.shard_sha256);

    let manifest_bytes =
        std::fs::read(target_dir.join(FILE_VERIFIED_MANIFEST)).expect("read verified manifest");
    let manifest: VerifiedManifest =
        serde_json::from_slice(&manifest_bytes).expect("parse verified manifest");
    assert_eq!(
        manifest
            .files
            .get("model.safetensors")
            .and_then(|r| r.sha256.as_deref()),
        Some(state.shard_sha256.as_str())
    );
}

/// 3. Verify that a genuinely stalled socket times out after `chunk_idle_timeout_ms`, honors
///    `Retry-After` on HTTP 503, and resumes from the partial offset.
#[tokio::test]
async fn test_stalled_socket_timeout_and_503_retry_after_recovery() {
    let (addr, state) = spawn_slow_mock_server(FaultScenario::StallThenRetryAfter503)
        .await
        .expect("spawn slow mock server");
    let source = HubSource::parse(&format!("http://{addr}/flm/stall-retry/tree/main"))
        .expect("parse source");
    let temp = tempdir().expect("create tempdir");

    let config = common::hermetic_config()
        .with_chunk_idle_timeout_ms(CHUNK_IDLE_TIMEOUT_MS)
        .with_low_speed_floor(0, 0)
        .with_retry_backoff_ms(10)
        .with_max_retries(5)
        .with_max_parallel_files(1)
        .expect("set max_parallel_files=1");
    let client = HubClient::with_config(config);

    let model_dir = client
        .download_repo(&source, temp.path(), None, |_ev| {})
        .await
        .expect("download must recover from stall timeout + 503 Retry-After");

    let ranges = state
        .recorded_ranges
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(
        ranges,
        vec![
            None,
            Some("bytes=16384-".to_owned()),
            Some("bytes=16384-".to_owned()),
        ],
        "stall timeout at 16 KiB and subsequent 503 must both resume at bytes=16384-"
    );
    let final_shard =
        std::fs::read(model_dir.join("model.safetensors")).expect("read final model.safetensors");
    assert_eq!(compute_sha256_hex(&final_shard), state.shard_sha256);
}
