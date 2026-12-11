// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test suite for `L40.7`: Resumable `Range` transfers, LFS SHA-256 verification,
//! and corrupted-digest fail-closed rejection.
#![cfg(test)]

mod common;

use std::{
    net::SocketAddr,
    sync::{Arc, Mutex},
};

use ::axum::{
    Router,
    body::Body,
    extract::{Path as AxumPath, State},
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
    routing::get,
};
use flm_get::{
    HubClient, HubDownloadProgress, HubError, HubSource, VerifiedManifest,
    constants::{FILE_DOWNLOADING_MARKER, FILE_FAILED_MARKER, FILE_VERIFIED_MANIFEST},
};
use sha2::{Digest, Sha256};
use tempfile::tempdir;

#[derive(Debug)]
struct AcceptanceServerState {
    config_bytes: Vec<u8>,
    shard_bytes: Vec<u8>,
    shard_sha256: String,
    interrupt_after_bytes: Option<usize>,
    corrupt_1bit_offset: Option<usize>,
    recorded_range_headers: Mutex<Vec<Option<String>>>,
    total_bytes_served: Mutex<usize>,
}

async fn handle_tree(State(state): State<Arc<AcceptanceServerState>>) -> Response {
    let config_oid = flm_get::verify::compute_git_blob_sha1_hex(&state.config_bytes);
    let tree_json = format!(
        r#"[
  {{
    "type": "file",
    "oid": "{}",
    "size": {},
    "path": "config.json"
  }},
  {{
    "type": "file",
    "oid": "2222222222222222222222222222222222222222",
    "size": {},
    "lfs": {{
      "oid": "{}",
      "size": {},
      "pointerSize": 130
    }},
    "path": "model.safetensors"
  }}
]"#,
        config_oid,
        state.config_bytes.len(),
        state.shard_bytes.len(),
        state.shard_sha256,
        state.shard_bytes.len()
    );
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "application/json")],
        Body::from(tree_json),
    )
        .into_response()
}

async fn handle_resolve(
    AxumPath((_owner, _repo, _rev, file_path)): AxumPath<(String, String, String, String)>,
    headers: HeaderMap,
    State(state): State<Arc<AcceptanceServerState>>,
) -> Response {
    if file_path == "config.json" {
        return (StatusCode::OK, Body::from(state.config_bytes.clone())).into_response();
    }
    if file_path != "model.safetensors" {
        return (StatusCode::NOT_FOUND, Body::from("not found")).into_response();
    }

    let range_header = headers.get(header::RANGE).and_then(|h| match h.to_str() {
        Ok(s) => Some(s.to_owned()),
        Err(err) => {
            tracing::debug!("invalid header utf8: {err}");
            None
        }
    });

    let request_index = {
        let mut lock = state
            .recorded_range_headers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let idx = lock.len();
        lock.push(range_header.clone());
        idx
    };

    let mut payload = state.shard_bytes.clone();
    if let Some(bit_offset) = state.corrupt_1bit_offset
        && let Some(byte_ref) = payload.get_mut(bit_offset)
    {
        // Flip exactly 1 bit
        *byte_ref ^= 0x01;
    }

    // Parse Range header if present
    let start_offset = if let Some(ref r) = range_header
        && let Some(prefix) = r.strip_prefix("bytes=")
        && let Some((start_str, _)) = prefix.split_once('-')
        && let Ok(start) = start_str.parse::<usize>()
    {
        start
    } else {
        0
    };

    if start_offset >= payload.len() {
        return (
            StatusCode::RANGE_NOT_SATISFIABLE,
            Body::from("range not satisfiable"),
        )
            .into_response();
    }

    // If this is the first request (request_index == 0) and interrupt_after_bytes is set,
    // stream only `interrupt_after_bytes` and then terminate the response stream early
    // so the client experiences a mid-stream interruption and must resume via Range.
    if request_index == 0
        && let Some(cutoff) = state.interrupt_after_bytes
        && start_offset == 0
    {
        let truncated_slice = payload.get(..cutoff).map_or_else(Vec::new, <[u8]>::to_vec);
        {
            let mut served = state
                .total_bytes_served
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *served = served.saturating_add(truncated_slice.len());
        }
        return (StatusCode::OK, Body::from(truncated_slice)).into_response();
    }

    let slice = payload
        .get(start_offset..)
        .map_or_else(Vec::new, <[u8]>::to_vec);
    {
        let mut served = state
            .total_bytes_served
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *served = served.saturating_add(slice.len());
    }

    if start_offset > 0 {
        let content_range = format!(
            "bytes {}-{}/{}",
            start_offset,
            payload.len() - 1,
            payload.len()
        );
        (
            StatusCode::PARTIAL_CONTENT,
            [(header::CONTENT_RANGE, content_range)],
            Body::from(slice),
        )
            .into_response()
    } else {
        (StatusCode::OK, Body::from(slice)).into_response()
    }
}

fn build_aligned_safetensors_shard(
    payload_len: usize,
) -> Result<(Vec<u8>, String), std::io::Error> {
    let base_header = br#"{"__metadata__":{"format":"pt"},"weight":{"dtype":"F32","shape":[1024],"data_offsets":[0,4096]}}"#;
    let rem = (8 + base_header.len()) % 4096;
    let pad = if rem != 0 { 4096 - rem } else { 0 };
    let mut header = base_header.to_vec();
    header.extend(std::iter::repeat_n(b' ', pad));
    let n = header.len() as u64;

    let mut shard = Vec::with_capacity(8 + header.len() + payload_len);
    shard.extend_from_slice(&n.to_le_bytes());
    shard.extend_from_slice(&header);
    for i in 0..payload_len {
        let byte = u8::try_from(i % 251).map_err(|err| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("byte conversion failed: {err}"),
            )
        })?;
        shard.push(byte);
    }

    let mut hasher = Sha256::new();
    hasher.update(&shard);
    let sha256 = hex::encode(hasher.finalize());
    Ok((shard, sha256))
}

async fn spawn_acceptance_server(
    interrupt_after_bytes: Option<usize>,
    corrupt_1bit_offset: Option<usize>,
) -> Result<(SocketAddr, Arc<AcceptanceServerState>), std::io::Error> {
    let config_bytes = br#"{"architectures":["Qwen2ForCausalLM"]}"#.to_vec();
    let (shard_bytes, shard_sha256) = build_aligned_safetensors_shard(12288)?;

    let state = Arc::new(AcceptanceServerState {
        config_bytes,
        shard_bytes,
        shard_sha256,
        interrupt_after_bytes,
        corrupt_1bit_offset,
        recorded_range_headers: Mutex::new(Vec::new()),
        total_bytes_served: Mutex::new(0),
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
            tracing::error!("acceptance axum server error: {err}");
        }
    });

    Ok((addr, state))
}

#[tokio::test]
async fn test_resumable_range_transfer_midstream_interruption_no_prefix_redownload() {
    // Interrupt after N = 6144 bytes (out of 16384 total bytes)
    let interrupt_n = 6144usize;
    let (addr, state) = spawn_acceptance_server(Some(interrupt_n), None)
        .await
        .expect("spawn acceptance server");

    let source = HubSource::parse(&format!("http://{addr}/flm/test-range-resume/tree/main"))
        .expect("parse source");
    let temp = tempdir().expect("create tempdir");

    // Fast retry backoff for test responsiveness
    let config = common::hermetic_config()
        .with_retry_backoff_ms(10)
        .with_max_retries(3);
    let client = HubClient::with_config(config);

    let mut progress_events = Vec::new();
    let model_dir = client
        .download_repo(&source, temp.path(), None, |ev| {
            progress_events.push(ev);
        })
        .await
        .expect("resumed download must succeed");

    // 1. Assert HTTP Range headers sent by client:
    // Request 0: initial request (None) -> interrupted at 6144 bytes
    // Request 1: resumed request with exact Range: bytes=6144-
    let recorded = state
        .recorded_range_headers
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(
        recorded.len(),
        2,
        "expected exactly 2 shard requests (initial + 1 Range resume)"
    );
    assert_eq!(recorded.first().cloned().flatten(), None);
    assert_eq!(
        recorded.get(1).cloned().flatten(),
        Some(format!("bytes={interrupt_n}-")),
        "second request must send exact Range: bytes={interrupt_n}- header"
    );

    // 2. Assert server transmitted exactly state.shard_bytes.len bytes total
    // (6144 prefix bytes + (16384 - 6144) suffix bytes = 16384 bytes; zero prefix re-download)
    let total_served = *state
        .total_bytes_served
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert_eq!(
        total_served,
        state.shard_bytes.len(),
        "server must not re-send the already downloaded N-byte prefix"
    );

    // 3. Assert exact reassembled byte stream on disk
    let disk_bytes =
        std::fs::read(model_dir.join("model.safetensors")).expect("read final model.safetensors");
    assert_eq!(
        disk_bytes, state.shard_bytes,
        "reassembled file must match original byte stream byte-for-byte"
    );

    // 4. Assert sidecar verification manifest and lifecycle markers
    assert!(!model_dir.join(FILE_DOWNLOADING_MARKER).exists());
    assert!(!model_dir.join(FILE_FAILED_MARKER).exists());
    assert!(!model_dir.join("model.safetensors.part").exists());

    assert!(
        progress_events
            .iter()
            .any(|ev| matches!(ev, HubDownloadProgress::Ready { .. })),
        "download progress events must include Ready"
    );

    let manifest_bytes =
        std::fs::read(model_dir.join(FILE_VERIFIED_MANIFEST)).expect("read verified manifest");
    let manifest: VerifiedManifest =
        serde_json::from_slice(&manifest_bytes).expect("parse verified manifest");
    let verified_rec = manifest
        .files
        .get("model.safetensors")
        .expect("model.safetensors record in verified manifest");
    assert_eq!(verified_rec.size, state.shard_bytes.len() as u64);
    assert_eq!(
        verified_rec.sha256.as_deref(),
        Some(state.shard_sha256.as_str())
    );
}

#[tokio::test]
async fn test_corrupted_digest_1bit_rejection_fails_closed() {
    // Flip 1 bit in the middle of the shard payload (at byte offset 8192)
    let (addr, state) = spawn_acceptance_server(None, Some(8192))
        .await
        .expect("spawn acceptance server");

    let source = HubSource::parse(&format!("http://{addr}/flm/test-corrupt-1bit/tree/main"))
        .expect("parse source");
    let temp = tempdir().expect("create tempdir");

    let client = HubClient::with_config(common::hermetic_config());
    let result = client
        .download_repo(&source, temp.path(), None, |_ev| {})
        .await;

    // 1. Must return typed DigestMismatch / CorruptShard (ChecksumMismatch) error
    let Err(err) = result else {
        panic!("expected ChecksumMismatch error for 1-bit corrupted shard, but download succeeded");
    };
    assert!(
        err.is_digest_mismatch(),
        "error must be identified as digest mismatch: {err:?}"
    );
    assert!(
        err.is_corrupt_shard(),
        "error must be identified as corrupt shard: {err:?}"
    );
    match &err {
        HubError::ChecksumMismatch {
            path,
            expected,
            actual,
        } => {
            assert_eq!(path, "model.safetensors");
            assert_eq!(expected, &state.shard_sha256);
            assert_ne!(
                actual, expected,
                "computed SHA-256 of 1-bit corrupted payload must differ from expected"
            );
        }
        other => panic!("expected HubError::ChecksumMismatch, got {other:?}"),
    }

    // 2. Verify FAIL-CLOSED invariants on disk:
    // - No valid-looking model.safetensors file on disk
    // - No leftover model.safetensors.part file on disk
    // - No .downloading marker on disk
    // - .failed marker IS present on disk
    let target_dir = temp.path().join("test-corrupt-1bit");
    assert!(
        !target_dir.join("model.safetensors").exists(),
        "corrupted shard MUST NOT be promoted to final model.safetensors path"
    );
    assert!(
        !target_dir.join("model.safetensors.part").exists(),
        "corrupted .part file MUST be deleted on digest mismatch"
    );
    assert!(
        !target_dir.join(FILE_DOWNLOADING_MARKER).exists(),
        ".downloading marker MUST be removed on failure"
    );
    assert!(
        target_dir.join(FILE_FAILED_MARKER).exists(),
        ".failed marker MUST be written when download fails closed"
    );
}
