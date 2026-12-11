// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance tests for `L84.D.1`: cooperative cancellation through `flm-get` and bounded
//! parallel file transfers with monotonic progress, against an in-process fixture server that
//! streams bytes slowly and counts the requests it has in flight.
#![cfg(test)]

mod common;

use std::{
    net::SocketAddr,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use ::axum::{
    Router,
    body::Body,
    extract::{Path as AxumPath, State},
    http::{StatusCode, header},
    response::{IntoResponse, Response},
    routing::get,
};
use flm_get::{
    DownloadCancel, HubClient, HubDownloadProgress, HubError, HubSource, VerifiedManifest,
    constants::{FILE_DOWNLOADING_MARKER, FILE_FAILED_MARKER, FILE_VERIFIED_MANIFEST, PART_SUFFIX},
};
use sha2::{Digest, Sha256};
use tempfile::tempdir;
use tokio::sync::watch;

/// Size of every fixture file.
const FIXTURE_FILE_BYTES: usize = 64 * 1024;
/// Bytes the fixture server emits per body chunk.
const STREAM_CHUNK_BYTES: usize = 4 * 1024;
/// Pause before every chunk, so a transfer is observable mid-flight.
const STREAM_CHUNK_DELAY: Duration = Duration::from_millis(15);
/// Number of files in the parallel-transfer fixture.
const PARALLEL_FILE_COUNT: usize = 4;
/// Upper bound for waiting until the fixture server has released its connections.
const SERVER_SETTLE_TIMEOUT: Duration = Duration::from_secs(5);
/// Polling interval while waiting for the fixture server to settle.
const SERVER_SETTLE_POLL: Duration = Duration::from_millis(10);
/// Modulus giving each fixture byte a value below `u8::MAX`.
const BYTE_PATTERN_MODULUS: usize = 251;
/// Retry back-off used by the tests (milliseconds).
const TEST_RETRY_BACKOFF_MS: u64 = 10;
/// Retry budget used by the tests.
const TEST_MAX_RETRIES: usize = 2;

struct FixtureFile {
    path: String,
    bytes: Vec<u8>,
    sha256: String,
}

struct SlowServerState {
    files: Vec<FixtureFile>,
    tree_requests: AtomicUsize,
    active_transfers: AtomicUsize,
    peak_transfers: AtomicUsize,
}

/// Marks one file transfer as finished when dropped (last chunk yielded or client disconnected).
struct TransferGuard {
    state: Arc<SlowServerState>,
}

impl Drop for TransferGuard {
    fn drop(&mut self) {
        self.state.active_transfers.fetch_sub(1, Ordering::SeqCst);
    }
}

fn build_fixture_file(index: usize) -> Result<FixtureFile, std::num::TryFromIntError> {
    let bytes = (0..FIXTURE_FILE_BYTES)
        .map(|offset| u8::try_from((offset + index * 7) % BYTE_PATTERN_MODULUS))
        .collect::<Result<Vec<u8>, _>>()?;
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    let sha256 = hex::encode(hasher.finalize());
    Ok(FixtureFile {
        path: format!("shard-{index}.bin"),
        bytes,
        sha256,
    })
}

async fn handle_tree(State(state): State<Arc<SlowServerState>>) -> Response {
    state.tree_requests.fetch_add(1, Ordering::SeqCst);
    let entries: Vec<String> = state
        .files
        .iter()
        .enumerate()
        .map(|(index, file)| {
            format!(
                r#"{{"type":"file","oid":"{:040x}","size":{size},"lfs":{{"oid":"{sha}","size":{size},"pointerSize":130}},"path":"{path}"}}"#,
                index + 1,
                size = file.bytes.len(),
                sha = file.sha256,
                path = file.path,
            )
        })
        .collect();
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "application/json")],
        Body::from(format!("[{}]", entries.join(","))),
    )
        .into_response()
}

async fn handle_resolve(
    AxumPath((_owner, _repo, _rev, file_path)): AxumPath<(String, String, String, String)>,
    State(state): State<Arc<SlowServerState>>,
) -> Response {
    let Some(file) = state.files.iter().find(|file| file.path == file_path) else {
        return (StatusCode::NOT_FOUND, Body::from("not found")).into_response();
    };
    let active = state.active_transfers.fetch_add(1, Ordering::SeqCst) + 1;
    state.peak_transfers.fetch_max(active, Ordering::SeqCst);
    let guard = Some(TransferGuard {
        state: Arc::clone(&state),
    });
    let chunks: std::collections::VecDeque<Vec<u8>> = file
        .bytes
        .chunks(STREAM_CHUNK_BYTES)
        .map(<[u8]>::to_vec)
        .collect();
    let body_stream =
        futures::stream::unfold((chunks, guard), |(mut remaining, guard)| async move {
            let chunk = remaining.pop_front()?;
            tokio::time::sleep(STREAM_CHUNK_DELAY).await;
            // Release the transfer slot before the final chunk reaches the client so that a
            // client-side "next file" can never overlap with our own bookkeeping.
            let guard = if remaining.is_empty() { None } else { guard };
            Some((Ok::<Vec<u8>, std::io::Error>(chunk), (remaining, guard)))
        });
    (StatusCode::OK, Body::from_stream(body_stream)).into_response()
}

/// Error type of the fixture helpers (socket binding or fixture generation).
type FixtureError = Box<dyn std::error::Error + Send + Sync>;

async fn spawn_slow_server(
    file_count: usize,
) -> Result<(SocketAddr, Arc<SlowServerState>), FixtureError> {
    let files = (0..file_count)
        .map(build_fixture_file)
        .collect::<Result<Vec<_>, _>>()?;
    let state = Arc::new(SlowServerState {
        files,
        tree_requests: AtomicUsize::new(0),
        active_transfers: AtomicUsize::new(0),
        peak_transfers: AtomicUsize::new(0),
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
        if let Err(err) = ::axum::serve(listener, app).await {
            tracing::error!("slow fixture server error: {err}");
        }
    });
    Ok((addr, state))
}

const fn done_bytes_of(event: &HubDownloadProgress) -> Option<u64> {
    match event {
        HubDownloadProgress::Downloading { done_bytes, .. } => Some(*done_bytes),
        _ => None,
    }
}

/// Waits until the fixture server has released every transfer slot.
async fn wait_until_server_idle(
    state: &SlowServerState,
) -> Result<(), tokio::time::error::Elapsed> {
    tokio::time::timeout(SERVER_SETTLE_TIMEOUT, async {
        while state.active_transfers.load(Ordering::SeqCst) != 0 {
            tokio::time::sleep(SERVER_SETTLE_POLL).await;
        }
    })
    .await
}

fn test_client(max_parallel_files: usize) -> Result<HubClient, HubError> {
    let config = common::hermetic_config()
        .with_retry_backoff_ms(TEST_RETRY_BACKOFF_MS)
        .with_max_retries(TEST_MAX_RETRIES)
        .with_max_parallel_files(max_parallel_files)?;
    Ok(HubClient::with_config(config))
}

#[tokio::test]
async fn test_cancel_mid_transfer_returns_cancelled_and_removes_partial_files() {
    let (addr, state) = spawn_slow_server(2).await.expect("spawn fixture server");
    let source = HubSource::parse(&format!("http://{addr}/flm/test-cancel/tree/main"))
        .expect("parse source");
    let temp = tempdir().expect("create tempdir");
    let client = test_client(2).expect("test parallelism is at least 1");
    let (cancel_tx, cancel_rx) = watch::channel(false);

    let mut events = Vec::new();
    let result = client
        .download_repo_with_cancel(
            &source,
            temp.path(),
            None,
            DownloadCancel::from_watch(cancel_rx),
            |event| {
                if let HubDownloadProgress::Downloading { done_bytes, .. } = &event
                    && *done_bytes > 0
                {
                    let _prev = cancel_tx.send_replace(true);
                }
                events.push(event);
            },
        )
        .await;

    let Err(err) = result else {
        panic!("expected HubError::Cancelled, but the download succeeded");
    };
    assert!(err.is_cancelled(), "expected Cancelled, got {err:?}");
    assert!(
        matches!(&err, HubError::Cancelled { repo } if repo == "flm/test-cancel"),
        "cancelled error must name the repository: {err:?}"
    );

    let target_dir = temp.path().join("test-cancel");
    for file in &state.files {
        let final_path = target_dir.join(&file.path);
        assert!(
            !final_path.exists(),
            "{} must not be promoted after cancellation",
            file.path
        );
        let part_path = target_dir.join(format!("{}{PART_SUFFIX}", file.path));
        assert!(
            !part_path.exists(),
            "partial file {} must be removed on cancellation",
            part_path.display()
        );
    }
    assert!(
        !target_dir.join(FILE_DOWNLOADING_MARKER).exists(),
        ".downloading marker must be removed on cancellation"
    );
    let failed_text = std::fs::read_to_string(target_dir.join(FILE_FAILED_MARKER))
        .expect(".failed marker must be written on cancellation");
    assert!(
        failed_text.contains("cancelled"),
        ".failed marker must record the cancellation: {failed_text}"
    );

    assert!(
        matches!(events.last(), Some(HubDownloadProgress::Failed { .. })),
        "last progress event must be Failed, got {:?}",
        events.last()
    );
    let total_bytes = (state.files.len() * FIXTURE_FILE_BYTES) as u64;
    let max_done = events.iter().filter_map(done_bytes_of).max();
    assert!(
        matches!(max_done, Some(done) if done > 0 && done < total_bytes),
        "transfer must stop promptly after the cancel request: {max_done:?} of {total_bytes}"
    );
    wait_until_server_idle(&state)
        .await
        .expect("fixture server must release every transfer after the client stopped");
}

#[tokio::test]
async fn test_cancel_before_start_skips_every_network_request() {
    let (addr, state) = spawn_slow_server(1).await.expect("spawn fixture server");
    let source = HubSource::parse(&format!("http://{addr}/flm/test-precancel/tree/main"))
        .expect("parse source");
    let temp = tempdir().expect("create tempdir");
    let client = test_client(1).expect("test parallelism is at least 1");
    let (cancel_tx, cancel_rx) = watch::channel(false);
    let _prev = cancel_tx.send_replace(true);

    let mut events = Vec::new();
    let result = client
        .download_repo_with_cancel(
            &source,
            temp.path(),
            None,
            DownloadCancel::from_watch(cancel_rx),
            |event| events.push(event),
        )
        .await;

    assert!(
        matches!(result, Err(HubError::Cancelled { .. })),
        "expected Cancelled, got {result:?}"
    );
    assert_eq!(
        state.tree_requests.load(Ordering::SeqCst),
        0,
        "a pre-cancelled download must not query the repository tree"
    );
    assert_eq!(state.peak_transfers.load(Ordering::SeqCst), 0);
    let target_dir = temp.path().join("test-precancel");
    assert!(!target_dir.join(FILE_DOWNLOADING_MARKER).exists());
    assert!(target_dir.join(FILE_FAILED_MARKER).exists());
    assert!(matches!(
        events.last(),
        Some(HubDownloadProgress::Failed { .. })
    ));
}

#[tokio::test]
async fn test_parallel_files_are_in_flight_together_with_monotonic_progress() {
    let (addr, state) = spawn_slow_server(PARALLEL_FILE_COUNT)
        .await
        .expect("spawn fixture server");
    let source = HubSource::parse(&format!("http://{addr}/flm/test-parallel/tree/main"))
        .expect("parse source");
    let temp = tempdir().expect("create tempdir");
    let client = test_client(PARALLEL_FILE_COUNT).expect("test parallelism is at least 1");

    let mut events = Vec::new();
    let model_dir = client
        .download_repo(&source, temp.path(), None, |event| events.push(event))
        .await
        .expect("parallel download must succeed");

    // (b) at least two files were in flight at the same time, never more than the bound.
    let peak = state.peak_transfers.load(Ordering::SeqCst);
    assert!(
        peak >= 2,
        "expected at least two concurrent file transfers, peak was {peak}"
    );
    assert!(
        peak <= PARALLEL_FILE_COUNT,
        "peak {peak} exceeded the configured bound {PARALLEL_FILE_COUNT}"
    );

    // (c) aggregated done_bytes never decrease and end exactly at the repository size.
    let total_bytes = (PARALLEL_FILE_COUNT * FIXTURE_FILE_BYTES) as u64;
    let done: Vec<u64> = events.iter().filter_map(done_bytes_of).collect();
    assert!(
        done.len() > PARALLEL_FILE_COUNT,
        "expected per-chunk progress events, got {}",
        done.len()
    );
    assert!(
        done.is_sorted(),
        "done_bytes must be non-decreasing: {done:?}"
    );
    assert!(
        done.iter().all(|value| *value <= total_bytes),
        "done_bytes must never exceed total_bytes"
    );
    assert_eq!(done.last().copied(), Some(total_bytes));
    match events.last() {
        Some(HubDownloadProgress::Ready {
            bytes_on_disk,
            files_count,
            ..
        }) => {
            assert_eq!(*bytes_on_disk, total_bytes);
            assert_eq!(*files_count, PARALLEL_FILE_COUNT);
        }
        other => panic!("expected Ready as the final event, got {other:?}"),
    }

    for file in &state.files {
        let on_disk = std::fs::read(model_dir.join(&file.path)).expect("read downloaded file");
        assert_eq!(on_disk, file.bytes, "{} must match the fixture", file.path);
        assert!(
            !model_dir
                .join(format!("{}{PART_SUFFIX}", file.path))
                .exists()
        );
    }
    let manifest_bytes =
        std::fs::read(model_dir.join(FILE_VERIFIED_MANIFEST)).expect("read verified manifest");
    let manifest: VerifiedManifest =
        serde_json::from_slice(&manifest_bytes).expect("parse verified manifest");
    assert_eq!(manifest.files.len(), PARALLEL_FILE_COUNT);
    for file in &state.files {
        let record = manifest
            .files
            .get(&file.path)
            .expect("every file is recorded in the verified manifest");
        assert_eq!(record.sha256.as_deref(), Some(file.sha256.as_str()));
    }
    assert!(!model_dir.join(FILE_DOWNLOADING_MARKER).exists());
    assert!(!model_dir.join(FILE_FAILED_MARKER).exists());
    wait_until_server_idle(&state)
        .await
        .expect("fixture server must release every transfer after the client stopped");
}

#[tokio::test]
async fn test_parallelism_bound_of_one_serialises_transfers() {
    let (addr, state) = spawn_slow_server(3).await.expect("spawn fixture server");
    let source = HubSource::parse(&format!("http://{addr}/flm/test-serial/tree/main"))
        .expect("parse source");
    let temp = tempdir().expect("create tempdir");
    let client = test_client(1).expect("test parallelism is at least 1");

    let mut events = Vec::new();
    client
        .download_repo(&source, temp.path(), None, |event| events.push(event))
        .await
        .expect("serial download must succeed");

    assert_eq!(
        state.peak_transfers.load(Ordering::SeqCst),
        1,
        "max_parallel_files = 1 must never overlap two transfers"
    );
    let done: Vec<u64> = events.iter().filter_map(done_bytes_of).collect();
    assert!(
        done.is_sorted(),
        "done_bytes must be non-decreasing: {done:?}"
    );
    assert_eq!(done.last().copied(), Some((3 * FIXTURE_FILE_BYTES) as u64));
}
