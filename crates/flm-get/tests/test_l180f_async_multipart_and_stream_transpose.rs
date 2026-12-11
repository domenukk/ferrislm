// verification-level: V5
//! Acceptance tests for `L180.F` Group 3 (`flm-get`):
//! 1. `multipart_range.rs` offloads all disk file `open/sparse/set_len`, `pwrite` (`write_all_at`),
//!    and `sync_all` operations onto `tokio::task::spawn_blocking` (`client.blocking_range_writes() > 0`),
//!    never blocking Tokio async worker threads even on a 1-worker runtime.
//! 2. `HubClientConfig::with_stream_transpose(StreamTransposePolicy::ExpertBundlePacked)` wires
//!    `StreamingBundleIngestor` directly into `HubClient::download_repo`, transposing `SEPARATE`
//!    MoE `.safetensors` checkpoints into 16 KiB-aligned `EXPERT_BUNDLE_PACKED` layout on the fly
//!    (`client.stream_transposed_files() == 1`, byte-identical to `repack_safetensors_in_place`).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    fs,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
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
use flm_common::DType;
use flm_get::{
    HubClient, HubClientConfig, HubSource, StreamTransposePolicy, VerifiedManifest,
    compute_sha256_hex, constants::FILE_VERIFIED_MANIFEST,
};
use flm_safetensors::{
    COMPONENT_SUFFIXES_UP_FIRST, EXPERT_BUNDLE_ALIGNMENT, PackedBundleDirectReader,
    repack_safetensors_in_place,
};
use sha2::{Digest, Sha256};
use tempfile::tempdir;
use tokio::net::TcpListener;

type TestResult = Result<(), Box<dyn std::error::Error + Send + Sync>>;

const ONE_MIB: usize = 1024 * 1024;
const MULTIPART_BLOB_BLOCKS: usize = 8;
const MULTIPART_BLOB_BYTES: u64 = (MULTIPART_BLOB_BLOCKS * ONE_MIB) as u64;
const TEST_MULTIPART_THRESHOLD_BYTES: u64 = 4 * 1024 * 1024;
const TEST_MIN_PART_BYTES: u64 = 2 * 1024 * 1024;
const CONFIG_JSON_BYTES: &[u8] = br#"{"model_type":"qwen3_moe","hidden_size":64}"#;

const NUM_LAYERS: usize = 2;
const NUM_EXPERTS: usize = 4;
const COMP_SLICE_BYTES: [usize; 9] = [
    16_384, 2_048, 2_048, 16_384, 2_048, 2_048, 16_384, 4_096, 4_096,
];
const BUNDLE_BYTES_PER_EXPERT: usize = 65_536;

fn low_u8_from_usize(val: usize) -> u8 {
    u8::try_from(val & 0xFF).unwrap_or_else(|err| {
        tracing::error!("{err}");
        0
    })
}

fn to_usize_clamped(val: u64) -> usize {
    usize::try_from(val).unwrap_or_else(|err| {
        tracing::error!("{err}");
        0
    })
}

fn deterministic_1mib_pattern() -> Arc<[u8]> {
    let mut block = Vec::with_capacity(ONE_MIB);
    for idx in 0..ONE_MIB {
        let byte = low_u8_from_usize(idx.wrapping_mul(37).wrapping_add(19));
        block.push(byte);
    }
    Arc::from(block.into_boxed_slice())
}

fn slice_virtual_blob(block_1mib: &[u8], start: u64, end_inclusive: u64) -> Vec<u8> {
    let total_len = to_usize_clamped(end_inclusive.saturating_sub(start).saturating_add(1));
    let mut out = Vec::with_capacity(total_len);
    let mut cur = start;
    while cur <= end_inclusive {
        let offset_in_block = to_usize_clamped(cur % (ONE_MIB as u64));
        let max_in_block = ONE_MIB.saturating_sub(offset_in_block);
        let remaining = to_usize_clamped(end_inclusive.saturating_sub(cur).saturating_add(1));
        let take = max_in_block.min(remaining);
        if let Some(sub) = block_1mib.get(offset_in_block..offset_in_block + take) {
            out.extend_from_slice(sub);
        }
        cur = cur.saturating_add(take as u64);
    }
    out
}

fn parse_byte_range(headers: &HeaderMap, total_size: u64) -> Option<(u64, u64)> {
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

fn build_synthetic_separate_moe_safetensors(seed_tag: u64) -> Vec<u8> {
    let mut root = serde_json::Map::new();
    let mut meta = serde_json::Map::new();
    meta.insert(
        "format".to_owned(),
        serde_json::Value::String("pt".to_owned()),
    );
    root.insert("__metadata__".to_owned(), serde_json::Value::Object(meta));

    let mut cursor = 0_u64;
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
            root.insert(
                name,
                serde_json::json!({
                    "dtype": DType::U8.as_safetensors_str(),
                    "shape": [NUM_EXPERTS, slice_len],
                    "data_offsets": [begin, end],
                }),
            );
            for expert in 0..NUM_EXPERTS {
                let mut slice = vec![0_u8; slice_len];
                let base_seed = seed_tag
                    .wrapping_add((layer as u64) * 101)
                    .wrapping_add((comp_idx as u64) * 37)
                    .wrapping_add((expert as u64) * 17);
                for (i, slot) in slice.iter_mut().enumerate() {
                    let mixed = base_seed
                        .wrapping_add(i as u64)
                        .wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    *slot = low_u8_from_usize(to_usize_clamped((mixed >> 24) & 0xFF));
                }
                payload.extend_from_slice(&slice);
            }
        }
    }

    let mut json_bytes = serde_json::to_vec(&root).unwrap_or_else(|err| {
        tracing::error!("{err}");
        Vec::new()
    });
    let align_usize = usize::try_from(EXPERT_BUNDLE_ALIGNMENT).unwrap_or(4096);
    let target_header_len = align_usize.saturating_sub(8);
    json_bytes.resize(target_header_len, b' ');

    let mut out = Vec::with_capacity(align_usize + payload.len());
    out.extend_from_slice(&(target_header_len as u64).to_le_bytes());
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&payload);
    out
}

#[derive(Clone)]
struct MultipartServerState {
    block_1mib: Arc<[u8]>,
    blob_sha256: String,
    config_sha256: String,
    range_requests: Arc<AtomicUsize>,
}

async fn serve_multipart_tree(State(st): State<MultipartServerState>) -> Response {
    let body = serde_json::json!([
        {
            "type": "file",
            "path": "config.json",
            "size": CONFIG_JSON_BYTES.len(),
            "oid": "1111111111111111111111111111111111111111",
            "lfs": { "oid": st.config_sha256, "size": CONFIG_JSON_BYTES.len() }
        },
        {
            "type": "file",
            "path": "weights.bin",
            "size": MULTIPART_BLOB_BYTES,
            "oid": "2222222222222222222222222222222222222222",
            "lfs": { "oid": st.blob_sha256, "size": MULTIPART_BLOB_BYTES }
        }
    ]);
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap_or_else(|_err| Response::new(Body::empty()))
}

async fn serve_multipart_config() -> Response {
    Response::builder()
        .status(StatusCode::OK)
        .header(header::ETAG, "\"cfg-v1\"")
        .body(Body::from(CONFIG_JSON_BYTES.to_vec()))
        .unwrap_or_else(|_err| Response::new(Body::empty()))
}

async fn serve_multipart_weights(
    State(st): State<MultipartServerState>,
    headers: HeaderMap,
) -> Response {
    if let Some((start, end)) = parse_byte_range(&headers, MULTIPART_BLOB_BYTES) {
        st.range_requests.fetch_add(1, Ordering::AcqRel);
        let bytes = slice_virtual_blob(&st.block_1mib, start, end);
        return Response::builder()
            .status(StatusCode::PARTIAL_CONTENT)
            .header(header::ETAG, "\"weights-36mib\"")
            .header(header::ACCEPT_RANGES, "bytes")
            .header(
                header::CONTENT_RANGE,
                format!("bytes {start}-{end}/{MULTIPART_BLOB_BYTES}"),
            )
            .body(Body::from(bytes))
            .unwrap_or_else(|_err| Response::new(Body::empty()));
    }
    let full = slice_virtual_blob(&st.block_1mib, 0, MULTIPART_BLOB_BYTES - 1);
    Response::builder()
        .status(StatusCode::OK)
        .header(header::ETAG, "\"weights-36mib\"")
        .header(header::ACCEPT_RANGES, "bytes")
        .body(Body::from(full))
        .unwrap_or_else(|_err| Response::new(Body::empty()))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn test_multipart_range_offloads_disk_io_to_spawn_blocking_on_single_worker() -> TestResult {
    const {
        assert!(MULTIPART_BLOB_BYTES > TEST_MULTIPART_THRESHOLD_BYTES);
    }
    let block_1mib = deterministic_1mib_pattern();
    let mut hasher = Sha256::new();
    for _ in 0..MULTIPART_BLOB_BLOCKS {
        hasher.update(block_1mib.as_ref());
    }
    let blob_sha256 = hex::encode(hasher.finalize());
    let config_sha256 = compute_sha256_hex(CONFIG_JSON_BYTES);
    let range_requests = Arc::new(AtomicUsize::new(0));

    let app = Router::new()
        .route(
            "/api/models/testorg/multipart-test/tree/main",
            get(serve_multipart_tree),
        )
        .route(
            "/testorg/multipart-test/resolve/main/config.json",
            get(serve_multipart_config),
        )
        .route(
            "/testorg/multipart-test/resolve/main/weights.bin",
            get(serve_multipart_weights),
        )
        .with_state(MultipartServerState {
            block_1mib,
            blob_sha256: blob_sha256.clone(),
            config_sha256,
            range_requests: Arc::clone(&range_requests),
        });

    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let srv_handle = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, app).await {
            tracing::debug!(error = %err, "multipart test server closed");
        }
    });

    // Run a 3ms async heartbeat ticker on the SAME 1-worker Tokio runtime to prove
    // multipart_range disk I/O runs on `spawn_blocking` and keeps the async worker responsive!
    let stop_ticker = Arc::new(AtomicBool::new(false));
    let ticks = Arc::new(AtomicUsize::new(0));
    let ticker_stop = Arc::clone(&stop_ticker);
    let ticker_ticks = Arc::clone(&ticks);
    let ticker_handle = tokio::spawn(async move {
        while !ticker_stop.load(Ordering::Acquire) {
            tokio::time::sleep(Duration::from_millis(3)).await;
            ticker_ticks.fetch_add(1, Ordering::AcqRel);
        }
    });

    let dir = tempdir()?;
    let cfg = HubClientConfig {
        endpoint_override: Some(format!("http://{addr}")),
        multipart_threshold_bytes: TEST_MULTIPART_THRESHOLD_BYTES,
        min_multipart_part_bytes: TEST_MIN_PART_BYTES,
        max_multipart_parts: 4,
        ..HubClientConfig::default()
    };
    let client = HubClient::with_config(cfg);
    let source = HubSource::parse("testorg/multipart-test")?;

    let downloaded_dir = client
        .download_repo(&source, dir.path(), None, |_prog| {})
        .await?;
    stop_ticker.store(true, Ordering::Release);
    ticker_handle.await?;
    srv_handle.abort();

    assert!(
        range_requests.load(Ordering::Acquire) >= 2,
        "Expected multipart Range requests on 36 MiB blob"
    );
    assert!(
        client.blocking_range_writes() > 0,
        "multipart_range must offload pwrite chunks via spawn_blocking (got 0)"
    );
    assert!(
        ticks.load(Ordering::Acquire) >= 1,
        "Single-worker Tokio async loop remained responsive during multipart Range download"
    );

    let on_disk_sha = compute_sha256_hex(&fs::read(downloaded_dir.join("weights.bin"))?);
    assert_eq!(on_disk_sha, blob_sha256);
    Ok(())
}

#[derive(Clone)]
struct TransposeServerState {
    moe_bytes: Arc<[u8]>,
    moe_sha256: String,
    config_sha256: String,
    total_calls: Arc<AtomicUsize>,
    range_calls: Arc<AtomicUsize>,
}

async fn serve_transpose_tree(State(st): State<TransposeServerState>) -> Response {
    let body = serde_json::json!([
        {
            "type": "file",
            "path": "config.json",
            "size": CONFIG_JSON_BYTES.len(),
            "oid": "1111111111111111111111111111111111111111",
            "lfs": { "oid": st.config_sha256, "size": CONFIG_JSON_BYTES.len() }
        },
        {
            "type": "file",
            "path": "model.safetensors",
            "size": st.moe_bytes.len(),
            "oid": "2222222222222222222222222222222222222222",
            "lfs": { "oid": st.moe_sha256, "size": st.moe_bytes.len() }
        }
    ]);
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap_or_else(|_err| Response::new(Body::empty()))
}

async fn serve_transpose_safetensors(
    State(st): State<TransposeServerState>,
    headers: HeaderMap,
) -> Response {
    let call_idx = st.total_calls.fetch_add(1, Ordering::AcqRel);
    let total = st.moe_bytes.len() as u64;
    if let Some((start, end)) = parse_byte_range(&headers, total) {
        st.range_calls.fetch_add(1, Ordering::AcqRel);
        let s = to_usize_clamped(start);
        let e = to_usize_clamped(end).min(st.moe_bytes.len().saturating_sub(1));
        let slice = st.moe_bytes.get(s..=e).unwrap_or(&[]).to_vec();
        return Response::builder()
            .status(StatusCode::PARTIAL_CONTENT)
            .header(header::ETAG, format!("\"{}\"", st.moe_sha256))
            .header(header::ACCEPT_RANGES, "bytes")
            .header(header::CONTENT_RANGE, format!("bytes {s}-{e}/{total}"))
            .body(Body::from(slice))
            .unwrap_or_else(|_err| Response::new(Body::empty()));
    }
    if call_idx == 0 {
        // Serve only the first half on attempt 0 so StreamingBundleIngestor checkpoints `.repack.cursor`
        // and resumes via `Range: bytes=<offset>-` on attempt 1!
        let half = st.moe_bytes.len().div_euclid(2).max(16_384);
        let prefix = st.moe_bytes.get(..half).unwrap_or(&[]).to_vec();
        return Response::builder()
            .status(StatusCode::OK)
            .header(header::ETAG, format!("\"{}\"", st.moe_sha256))
            .header(header::ACCEPT_RANGES, "bytes")
            .body(Body::from(prefix))
            .unwrap_or_else(|_err| Response::new(Body::empty()));
    }
    Response::builder()
        .status(StatusCode::OK)
        .header(header::ETAG, format!("\"{}\"", st.moe_sha256))
        .header(header::ACCEPT_RANGES, "bytes")
        .body(Body::from(st.moe_bytes.to_vec()))
        .unwrap_or_else(|_err| Response::new(Body::empty()))
}

#[tokio::test]
async fn test_hub_client_stream_transpose_policy_wires_streaming_bundle_ingestor() -> TestResult {
    let raw_moe = build_synthetic_separate_moe_safetensors(0x180F_CAFE);
    let moe_sha256 = compute_sha256_hex(&raw_moe);
    let config_sha256 = compute_sha256_hex(CONFIG_JSON_BYTES);
    let total_calls = Arc::new(AtomicUsize::new(0));
    let range_calls = Arc::new(AtomicUsize::new(0));

    let app = Router::new()
        .route(
            "/api/models/testorg/moe-stream/tree/main",
            get(serve_transpose_tree),
        )
        .route(
            "/testorg/moe-stream/resolve/main/config.json",
            get(serve_multipart_config),
        )
        .route(
            "/testorg/moe-stream/resolve/main/model.safetensors",
            get(serve_transpose_safetensors),
        )
        .with_state(TransposeServerState {
            moe_bytes: Arc::from(raw_moe.clone().into_boxed_slice()),
            moe_sha256,
            config_sha256,
            total_calls: Arc::clone(&total_calls),
            range_calls: Arc::clone(&range_calls),
        });

    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let srv_handle = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, app).await {
            tracing::debug!(error = %err, "transpose test server closed");
        }
    });

    let dir = tempdir()?;
    let mut cfg = HubClientConfig::default().with_stream_transpose(true);
    assert_eq!(
        cfg.stream_transpose,
        StreamTransposePolicy::ExpertBundlePacked
    );
    cfg.endpoint_override = Some(format!("http://{addr}"));
    cfg.retry_backoff_ms = 5;
    let client = HubClient::with_config(cfg);
    let source = HubSource::parse("testorg/moe-stream")?;

    let repo_entries = client.list_repo_files(&source).await?;
    let st_entry = repo_entries
        .iter()
        .find(|e| e.path == "model.safetensors")
        .ok_or("Expected model.safetensors in repo tree")?;

    let model_dir = client
        .download_repo(&source, dir.path(), None, |_prog| {})
        .await?;
    let range_calls_after_first = range_calls.load(Ordering::Acquire);
    // Second download_repo call must hit `is_verified_stream_transposed` fast skip without new Range requests!
    let _model_dir_cached = client
        .download_repo(&source, dir.path(), None, |_prog| {})
        .await?;
    assert_eq!(
        range_calls.load(Ordering::Acquire),
        range_calls_after_first,
        "Second download_repo must skip already-verified stream-transposed model.safetensors"
    );
    srv_handle.abort();

    assert_eq!(
        client.stream_transposed_files(),
        1,
        "HubClient with StreamTransposePolicy::ExpertBundlePacked must transpose model.safetensors via StreamingBundleIngestor"
    );
    assert!(
        range_calls_after_first >= 1,
        "StreamingBundleIngestor must fetch header + strided expert strips via HTTP Range"
    );

    let out_st = model_dir.join("model.safetensors");
    let out_st_len = fs::metadata(&out_st)?.len();
    let manifest_bytes = fs::read(model_dir.join(FILE_VERIFIED_MANIFEST))?;
    let manifest = VerifiedManifest::from_json_bytes(&manifest_bytes)?;
    assert!(
        manifest.is_verified_stream_transposed(st_entry, out_st_len),
        "VerifiedManifest must validate stream-transposed repo entry cleanly"
    );

    // Reference comparison against `repack_safetensors_in_place`
    let ref_dir = tempdir()?;
    let ref_st = ref_dir.path().join("ref.safetensors");
    fs::write(&ref_st, &raw_moe)?;
    repack_safetensors_in_place(&ref_st)?;

    let reader = PackedBundleDirectReader::open(&out_st)?;
    let mut bundle_buf = vec![0_u8; BUNDLE_BYTES_PER_EXPERT];
    for layer in 0..NUM_LAYERS {
        for expert in 0..NUM_EXPERTS {
            let rep = reader.read_expert_bundle(layer, expert, &mut bundle_buf)?;
            assert_eq!(rep.iovec_count, 1);
            assert!(rep.all_weight_slices_16k_aligned);
        }
    }
    assert_eq!(
        fs::read(&out_st)?,
        fs::read(&ref_st)?,
        "Stream-transposed model.safetensors must match repack_safetensors_in_place byte-for-byte"
    );
    Ok(())
}
