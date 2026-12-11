// verification-level: V5
//! Integration tests for `L104.E.1` and `L103.A.1` (Mode 1):
//! - Per-chunk sliding-window stall watchdog (`chunk_idle_timeout_ms`) that aborts zombie sockets
//!   while allowing slow streaming transfers that exceed `chunk_idle_timeout_ms` in total duration
//! - `<file>.part.meta` (`{ etag, expected_size, committed_bytes }`) persistence and `If-Range: <etag>`
//! - `HTTP 200 OK` (`If-Range` `ETag` rotation) `.part` truncation to `0` and `StreamDigestVerifier::reset`
//! - `HTTP 429` with `Retry-After` honoured up to `max_retry_duration_ms`
//! - `HTTP 416 Range Not Satisfiable` immediate promotion when `logical_part_len == entry.size`
//! - `StreamingBundleIngestor` `1.00x`-disk `[9, E, slice_k] -> [E, BUNDLE_BYTES]` transpose with
//!   64-byte `.repack.cursor` mid-strip resumption and byte-identical parity with `repack_safetensors_in_place`
#![cfg(test)]

use std::{
    fs,
    net::SocketAddr,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use axum::{
    Router,
    body::{Body, Bytes},
    extract::State,
    http::{HeaderMap, StatusCode, header},
    response::Response,
    routing::get,
};
use flm_common::DType;
use flm_get::{
    HubClient, HubClientConfig, HubSource, PartTransferMeta, REPACK_CURSOR_BYTES,
    REPACK_CURSOR_MAGIC, RepackCursor, StreamingBundleIngestor, compute_sha256_hex,
    part_meta_sidecar_path, write_part_meta_sidecar,
};
use flm_safetensors::{
    COMPONENT_SUFFIXES_UP_FIRST, EXPERT_BUNDLE_ALIGNMENT, PackedBundleDirectReader,
    repack_safetensors_in_place,
};
use tempfile::tempdir;

const NUM_LAYERS: usize = 2;
const NUM_EXPERTS: usize = 4;
const COMP_SLICE_BYTES: [usize; 9] = [
    16_384, 2_048, 2_048, 16_384, 2_048, 2_048, 16_384, 4_096, 4_096,
];
const BUNDLE_BYTES_PER_EXPERT: usize = 65_536;

fn build_synthetic_separate_safetensors_bytes(seed_tag: u64) -> Vec<u8> {
    let mut root = serde_json::Map::new();
    let mut meta = serde_json::Map::new();
    meta.insert(
        "format".to_owned(),
        serde_json::Value::String("pt".to_owned()),
    );
    root.insert("__metadata__".to_owned(), serde_json::Value::Object(meta));

    let mut cursor = 0u64;
    let mut payload = Vec::new();
    for layer in 0..NUM_LAYERS {
        for (comp_idx, (&suffix, &slice_len)) in COMPONENT_SUFFIXES_UP_FIRST
            .iter()
            .zip(COMP_SLICE_BYTES.iter())
            .enumerate()
        {
            let tensor_len = (NUM_EXPERTS * slice_len) as u64;
            let begin = cursor;
            let end = begin + tensor_len;
            cursor = end;

            let name = format!("model.layers.{layer}.mlp.experts.{suffix}");
            let val = serde_json::json!({
                "dtype": DType::U8.as_safetensors_str(),
                "shape": [NUM_EXPERTS, slice_len],
                "data_offsets": [begin, end],
            });
            root.insert(name, val);

            for expert in 0..NUM_EXPERTS {
                let mut slice = vec![0u8; slice_len];
                let base_seed = seed_tag
                    .wrapping_add((layer as u64) * 101)
                    .wrapping_add((comp_idx as u64) * 37)
                    .wrapping_add((expert as u64) * 17);
                for (i, b) in slice.iter_mut().enumerate() {
                    let v = base_seed
                        .wrapping_add(i as u64)
                        .wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    *b = ((v >> 24) & 0xFF) as u8;
                }
                payload.extend_from_slice(&slice);
            }
        }
    }

    let mut json_bytes = serde_json::to_vec(&root).unwrap_or_else(|err| {
        tracing::error!("{err}");
        Vec::new()
    });
    let align_usize = usize::try_from(EXPERT_BUNDLE_ALIGNMENT).unwrap_or_else(|err| {
        tracing::error!("{err}");
        4096
    });
    let target_header_len = align_usize.saturating_sub(8);
    json_bytes.resize(target_header_len, b' ');

    let mut out = Vec::with_capacity(align_usize + payload.len());
    out.extend_from_slice(&(target_header_len as u64).to_le_bytes());
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&payload);
    out
}

fn parse_range_start(headers: &HeaderMap) -> Option<(u64, Option<u64>)> {
    let hdr = headers.get(header::RANGE)?;
    let raw = match hdr.to_str() {
        Ok(s) => s,
        Err(_err) => return None,
    };
    let range_spec = raw.trim().strip_prefix("bytes=")?;
    let (start_s, end_s) = range_spec.split_once('-')?;
    let start = match start_s.trim().parse::<u64>() {
        Ok(v) => v,
        Err(_err) => return None,
    };
    let end = if end_s.trim().is_empty() {
        None
    } else {
        match end_s.trim().parse::<u64>() {
            Ok(v) => Some(v),
            Err(_err) => return None,
        }
    };
    Some((start, end))
}

#[derive(Clone)]
struct ChaosServerState {
    v1_bytes: Arc<[u8]>,
    v2_bytes: Arc<[u8]>,
    config_bytes: Arc<[u8]>,
    weights_calls: Arc<AtomicUsize>,
    rotate_etag_on_second_call: bool,
}

async fn serve_chaos_tree(State(st): State<ChaosServerState>) -> Response {
    let active_weights: &[u8] = if st.rotate_etag_on_second_call {
        &st.v2_bytes
    } else {
        &st.v1_bytes
    };
    let w_sha = compute_sha256_hex(active_weights);
    let c_sha = compute_sha256_hex(&st.config_bytes);
    let body = serde_json::json!([
        {
            "type": "file",
            "path": "config.json",
            "size": st.config_bytes.len(),
            "oid": "1111111111111111111111111111111111111111",
            "lfs": { "oid": c_sha, "size": st.config_bytes.len() }
        },
        {
            "type": "file",
            "path": "model.safetensors",
            "size": active_weights.len(),
            "oid": "2222222222222222222222222222222222222222",
            "lfs": { "oid": w_sha, "size": active_weights.len() }
        }
    ]);
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap_or_else(|_err| Response::new(Body::empty()))
}

async fn serve_chaos_config(State(st): State<ChaosServerState>) -> Response {
    Response::builder()
        .status(StatusCode::OK)
        .header(header::ETAG, "\"cfg-etag\"")
        .body(Body::from(st.config_bytes.to_vec()))
        .unwrap_or_else(|_err| Response::new(Body::empty()))
}

async fn serve_chaos_weights(State(st): State<ChaosServerState>, headers: HeaderMap) -> Response {
    let call_idx = st.weights_calls.fetch_add(1, Ordering::SeqCst);
    let if_range = if let Some(hdr) = headers.get(header::IF_RANGE)
        && let Ok(s) = hdr.to_str()
    {
        Some(s.to_owned())
    } else {
        None
    };
    let range = parse_range_start(&headers);

    if st.rotate_etag_on_second_call {
        // Call 0: serve first 128 KiB of v1 with ETag `"etag-v1"`, then drop stream after TCP flush
        if call_idx == 0 {
            let cut = (128 * 1024).min(st.v1_bytes.len());
            let prefix = st.v1_bytes.get(..cut).unwrap_or(&[]).to_vec();
            let stream = async_stream_with_stall(prefix, Duration::from_millis(25));
            return Response::builder()
                .status(StatusCode::OK)
                .header(header::ETAG, "\"etag-v1\"")
                .body(Body::from_stream(stream))
                .unwrap_or_else(|_err| Response::new(Body::empty()));
        }
        // Call 1+: client sends Range + If-Range: "etag-v1", but server now has `"etag-v2"`!
        // Per RFC 9110 §13.1.5, mismatching `If-Range` MUST return `200 OK` with full new entity.
        assert_eq!(if_range.as_deref(), Some("\"etag-v1\""));
        return Response::builder()
            .status(StatusCode::OK)
            .header(header::ETAG, "\"etag-v2\"")
            .body(Body::from(st.v2_bytes.to_vec()))
            .unwrap_or_else(|_err| Response::new(Body::empty()));
    }

    let payload: &[u8] = &st.v1_bytes;
    let total_len = payload.len() as u64;

    // If Range starts at `total_len`, RFC 9110 returns `416 Range Not Satisfiable`
    if let Some((start, _)) = range
        && start >= total_len
    {
        return Response::builder()
            .status(StatusCode::RANGE_NOT_SATISFIABLE)
            .header(header::ETAG, "\"etag-v1\"")
            .header(header::CONTENT_RANGE, format!("bytes */{total_len}"))
            .body(Body::empty())
            .unwrap_or_else(|_err| Response::new(Body::empty()));
    }

    let last_idx = payload.len().saturating_sub(1);
    let to_idx = |v: u64| match usize::try_from(v) {
        Ok(idx) => idx,
        Err(_err) => last_idx,
    };
    let (start_off, end_inclusive, is_ranged) = match range {
        Some((s, Some(e))) => (to_idx(s), to_idx(e).min(last_idx), true),
        Some((s, None)) => (to_idx(s), last_idx, true),
        None => (0usize, last_idx, false),
    };

    // If this is a short header probe (`bytes=0-262143`), return the requested range immediately
    if is_ranged && start_off == 0 && end_inclusive < last_idx {
        let slice = payload
            .get(start_off..=end_inclusive)
            .unwrap_or(&[])
            .to_vec();
        return Response::builder()
            .status(StatusCode::PARTIAL_CONTENT)
            .header(header::ETAG, "\"etag-v1\"")
            .header(
                header::CONTENT_RANGE,
                format!("bytes {start_off}-{end_inclusive}/{total_len}"),
            )
            .body(Body::from(slice))
            .unwrap_or_else(|_err| Response::new(Body::empty()));
    }

    match call_idx {
        // Attempt 0: send 128 KiB then inject TCP reset after flushing over TCP
        0 => {
            let end = (start_off + 128 * 1024).min(payload.len());
            let chunk = payload.get(start_off..end).unwrap_or(&[]).to_vec();
            let stream = async_stream_with_stall(chunk, Duration::from_millis(25));
            Response::builder()
                .status(if is_ranged {
                    StatusCode::PARTIAL_CONTENT
                } else {
                    StatusCode::OK
                })
                .header(header::ETAG, "\"etag-v1\"")
                .body(Body::from_stream(stream))
                .unwrap_or_else(|_err| Response::new(Body::empty()))
        }
        // Attempt 1: return `HTTP 429 Too Many Requests` with `Retry-After: 1`
        1 => Response::builder()
            .status(StatusCode::TOO_MANY_REQUESTS)
            .header(header::RETRY_AFTER, "1")
            .body(Body::from("rate limited; retry after 1s"))
            .unwrap_or_else(|_err| Response::new(Body::empty())),
        // Attempt 2: send another 128 KiB then stall for 350ms (> chunk_idle_timeout_ms = 200ms)
        2 => {
            let end = (start_off + 128 * 1024).min(payload.len());
            let chunk = payload.get(start_off..end).unwrap_or(&[]).to_vec();
            let stream = async_stream_with_stall(chunk, Duration::from_millis(350));
            Response::builder()
                .status(StatusCode::PARTIAL_CONTENT)
                .header(header::ETAG, "\"etag-v1\"")
                .body(Body::from_stream(stream))
                .unwrap_or_else(|_err| Response::new(Body::empty()))
        }
        // Attempt 3+: stream the remaining bytes in 64 KiB chunks spaced 50ms apart
        // (Total stream time ~250ms > chunk_idle_timeout_ms = 200ms, proving sliding watchdog!)
        _ => {
            let remaining = payload.get(start_off..).unwrap_or(&[]);
            let stream = async_stream_paced(remaining, 64 * 1024, Duration::from_millis(50));
            Response::builder()
                .status(if is_ranged {
                    StatusCode::PARTIAL_CONTENT
                } else {
                    StatusCode::OK
                })
                .header(header::ETAG, "\"etag-v1\"")
                .body(Body::from_stream(stream))
                .unwrap_or_else(|_err| Response::new(Body::empty()))
        }
    }
}

fn async_stream_with_stall(
    first_chunk: Vec<u8>,
    stall_dur: Duration,
) -> impl futures::Stream<Item = Result<Bytes, std::io::Error>> + Send {
    futures::stream::unfold(0usize, move |step| {
        let chunk = first_chunk.clone();
        async move {
            match step {
                0 => Some((Ok(Bytes::from(chunk)), 1)),
                1 => {
                    tokio::time::sleep(stall_dur).await;
                    Some((
                        Err(std::io::Error::new(
                            std::io::ErrorKind::TimedOut,
                            "zombie socket hang",
                        )),
                        2,
                    ))
                }
                _ => None,
            }
        }
    })
}

fn async_stream_paced(
    data: &[u8],
    chunk_size: usize,
    delay: Duration,
) -> impl futures::Stream<Item = Result<Bytes, std::io::Error>> + Send + use<> {
    let chunks: Vec<Vec<u8>> = data.chunks(chunk_size).map(ToOwned::to_owned).collect();
    futures::stream::unfold((chunks, 0usize), move |(chunks, idx)| async move {
        let item = chunks.get(idx)?.clone();
        if idx > 0 {
            tokio::time::sleep(delay).await;
        }
        Some((Ok(Bytes::from(item)), (chunks, idx + 1)))
    })
}

async fn spawn_test_server(state: ChaosServerState) -> std::io::Result<SocketAddr> {
    let app = Router::new()
        .route(
            "/api/models/ferrislm/test-moe/tree/main",
            get(serve_chaos_tree),
        )
        .route(
            "/ferrislm/test-moe/resolve/main/config.json",
            get(serve_chaos_config),
        )
        .route(
            "/ferrislm/test-moe/resolve/main/model.safetensors",
            get(serve_chaos_weights),
        )
        .with_state(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, app).await {
            tracing::debug!(error = %err, "test server stopped");
        }
    });
    Ok(addr)
}

#[tokio::test]
async fn test_spotty_mobile_download_and_transpose_resume_all_scenarios() -> flm_get::Result<()> {
    let v1_bytes: Arc<[u8]> = Arc::from(build_synthetic_separate_safetensors_bytes(10));
    let v2_bytes: Arc<[u8]> = Arc::from(build_synthetic_separate_safetensors_bytes(99));
    let config_bytes: Arc<[u8]> = Arc::from(br#"{"model_type":"qwen3_moe"}"#.as_slice());

    // Scenario A: Standard `HubClient::download_repo` surviving:
    // 1. TCP RST after 128 KiB
    // 2. HTTP 429 with `Retry-After: 1`
    // 3. Zombie socket stall (> 200ms chunk_idle_timeout_ms)
    // 4. Slow link streaming chunks spaced 50ms apart (total duration > 200ms without timing out)
    let state_a = ChaosServerState {
        v1_bytes: Arc::clone(&v1_bytes),
        v2_bytes: Arc::clone(&v2_bytes),
        config_bytes: Arc::clone(&config_bytes),
        weights_calls: Arc::new(AtomicUsize::new(0)),
        rotate_etag_on_second_call: false,
    };
    let addr_a = spawn_test_server(state_a)
        .await
        .map_err(|source| flm_get::HubError::Io {
            path: std::path::PathBuf::from("bind"),
            source,
        })?;

    let temp_a = tempdir().map_err(|source| flm_get::HubError::Io {
        path: std::path::PathBuf::from("temp_a"),
        source,
    })?;
    let cfg = HubClientConfig::default()
        .with_chunk_idle_timeout_ms(200)
        .with_retry_backoff_ms(20)
        .with_max_retry_duration_ms(1_500)
        .with_max_retries(8);
    let client = HubClient::with_config(cfg.clone());
    let source_a = HubSource::parse(&format!("http://{addr_a}/ferrislm/test-moe/tree/main"))?;

    let start_instant = Instant::now();
    let model_dir_a = client
        .download_repo(&source_a, temp_a.path(), None, |_p| {})
        .await?;
    let elapsed_a = start_instant.elapsed();
    // `Retry-After: 1` must have been honoured (>= 900ms elapsed)
    assert!(
        elapsed_a >= Duration::from_millis(900),
        "expected Retry-After: 1 to be honoured, elapsed={elapsed_a:?}"
    );
    let downloaded_v1 = fs::read(model_dir_a.join("model.safetensors")).map_err(|source| {
        flm_get::HubError::Io {
            path: model_dir_a.clone(),
            source,
        }
    })?;
    assert_eq!(
        compute_sha256_hex(&downloaded_v1),
        compute_sha256_hex(&v1_bytes)
    );
    // Verify `.part.meta` sidecar was cleaned up on promotion
    assert!(!part_meta_sidecar_path(&model_dir_a.join("model.safetensors.part")).exists());

    // Scenario B: `HTTP 416 Range Not Satisfiable` when `logical_part_len == entry.size` with `.part.meta`
    // promotes immediately via `promote_complete_part`!
    let temp_416 = tempdir().map_err(|source| flm_get::HubError::Io {
        path: std::path::PathBuf::from("temp_416"),
        source,
    })?;
    let target_416 = temp_416.path().join("test-moe");
    fs::create_dir_all(&target_416).map_err(|source| flm_get::HubError::Io {
        path: target_416.clone(),
        source,
    })?;
    let part_416 = target_416.join("model.safetensors.part");
    fs::write(&part_416, &*v1_bytes).map_err(|source| flm_get::HubError::Io {
        path: part_416.clone(),
        source,
    })?;
    write_part_meta_sidecar(
        &part_416,
        &PartTransferMeta {
            etag: Some("\"etag-v1\"".to_owned()),
            expected_size: v1_bytes.len() as u64,
            committed_bytes: v1_bytes.len() as u64,
        },
    )
    .await;
    let promoted_dir = client
        .download_repo(&source_a, temp_416.path(), None, |_p| {})
        .await?;
    assert!(promoted_dir.join("model.safetensors").exists());
    assert!(!part_416.exists());

    // Scenario C: Mid-download `ETag` rotation (`"etag-v1"` -> `"etag-v2"`) triggering `If-Range`
    // `200 OK` `.part` truncation to `0` and `StreamDigestVerifier::reset`
    let state_c = ChaosServerState {
        v1_bytes: Arc::clone(&v1_bytes),
        v2_bytes: Arc::clone(&v2_bytes),
        config_bytes: Arc::clone(&config_bytes),
        weights_calls: Arc::new(AtomicUsize::new(0)),
        rotate_etag_on_second_call: true,
    };
    let addr_c = spawn_test_server(state_c)
        .await
        .map_err(|source| flm_get::HubError::Io {
            path: std::path::PathBuf::from("bind_c"),
            source,
        })?;
    let temp_c = tempdir().map_err(|source| flm_get::HubError::Io {
        path: std::path::PathBuf::from("temp_c"),
        source,
    })?;
    let source_c = HubSource::parse(&format!("http://{addr_c}/ferrislm/test-moe/tree/main"))?;
    let model_dir_c = client
        .download_repo(&source_c, temp_c.path(), None, |_p| {})
        .await?;
    let downloaded_v2 = fs::read(model_dir_c.join("model.safetensors")).map_err(|source| {
        flm_get::HubError::Io {
            path: model_dir_c.clone(),
            source,
        }
    })?;
    assert_eq!(
        compute_sha256_hex(&downloaded_v2),
        compute_sha256_hex(&v2_bytes)
    );

    // Scenario D: Mode 1 (`StreamingBundleIngestor`) stream transpose with 64-byte `.repack.cursor`
    // mid-strip resumption across TCP resets, 429 Retry-After, and 200ms stall watchdog,
    // plus byte-identical parity with Mode 2 (`repack_safetensors_in_place`)!
    let state_d = ChaosServerState {
        v1_bytes: Arc::clone(&v1_bytes),
        v2_bytes: Arc::clone(&v2_bytes),
        config_bytes: Arc::clone(&config_bytes),
        weights_calls: Arc::new(AtomicUsize::new(0)),
        rotate_etag_on_second_call: false,
    };
    let addr_d = spawn_test_server(state_d)
        .await
        .map_err(|source| flm_get::HubError::Io {
            path: std::path::PathBuf::from("bind_d"),
            source,
        })?;
    let temp_d = tempdir().map_err(|source| flm_get::HubError::Io {
        path: std::path::PathBuf::from("temp_d"),
        source,
    })?;
    let mode1_dest = temp_d.path().join("packed_mode1.safetensors");
    let v1_sha256 = compute_sha256_hex(&v1_bytes);

    // Verify 64-byte `RepackCursor` round-trip encoding invariant first
    let sample_cursor = RepackCursor::new(131_072, 0x1234_5678, [1, 2, 3, 4, 5, 6, 7, 8]);
    let encoded_cursor = sample_cursor.to_bytes();
    assert_eq!(encoded_cursor.len(), REPACK_CURSOR_BYTES);
    assert_eq!(
        encoded_cursor.get(0..8),
        Some(REPACK_CURSOR_MAGIC.as_slice())
    );
    let decoded_cursor = RepackCursor::from_bytes(&encoded_cursor)?;
    assert_eq!(decoded_cursor, sample_cursor);

    let mut ingestor = StreamingBundleIngestor::new(&mode1_dest, v1_bytes.len() as u64, &v1_sha256)
        .with_strip_window_bytes(64 * 1024);
    let weights_url_d = format!("http://{addr_d}/ferrislm/test-moe/resolve/main/model.safetensors");
    let ingest_receipt = ingestor
        .download_and_transpose_url(&client, &weights_url_d)
        .await?;

    assert_eq!(ingest_receipt.network_bytes_ingested, v1_bytes.len() as u64);
    assert!(
        ingest_receipt.peak_disk_overhead_ratio <= 1.003,
        "Mode 1 peak disk overhead {} exceeded 1.003x",
        ingest_receipt.peak_disk_overhead_ratio
    );
    assert!(
        ingest_receipt.cursor_checkpoints_written > 0,
        "must persist .repack.cursor checkpoints during strip ingestion"
    );
    assert!(
        ingest_receipt.resumes_from_cursor > 0,
        "must resume from .repack.cursor across Chaos interruptions"
    );
    assert!(!ingestor.cursor_path().exists());

    // Compare Mode 1 (`StreamingBundleIngestor`) output against Mode 2 (`repack_safetensors_in_place`)
    let mode2_path = temp_d.path().join("packed_mode2.safetensors");
    fs::write(&mode2_path, &*v1_bytes).map_err(|source| flm_get::HubError::Io {
        path: mode2_path.clone(),
        source,
    })?;
    let mode2_receipt =
        repack_safetensors_in_place(&mode2_path).map_err(|e| flm_get::HubError::Io {
            path: mode2_path.clone(),
            source: std::io::Error::other(e.to_string()),
        })?;
    assert_eq!(
        ingest_receipt.packed_file_sha256_hex, mode2_receipt.sha256_hex,
        "Mode 1 stream-transpose and Mode 2 in-place repack must produce 100% byte-identical EXPERT_BUNDLE_PACKED files"
    );

    // Verify `PackedBundleDirectReader` can read every expert bundle from `mode1_dest` in 1 aligned pread
    let direct_reader =
        PackedBundleDirectReader::open(&mode1_dest).map_err(|e| flm_get::HubError::Io {
            path: mode1_dest.clone(),
            source: std::io::Error::other(e.to_string()),
        })?;
    let mut bundle_buf = vec![0u8; BUNDLE_BYTES_PER_EXPERT];
    for l in 0..NUM_LAYERS {
        for e in 0..NUM_EXPERTS {
            let rep = direct_reader
                .read_expert_bundle(l, e, &mut bundle_buf)
                .map_err(|err| flm_get::HubError::Io {
                    path: Path::new("read_bundle").to_path_buf(),
                    source: std::io::Error::other(err.to_string()),
                })?;
            assert_eq!(rep.iovec_count, 1);
            assert!(rep.all_weight_slices_16k_aligned);
        }
    }

    Ok(())
}
