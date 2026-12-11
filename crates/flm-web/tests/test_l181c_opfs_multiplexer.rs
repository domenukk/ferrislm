// verification-level: V5
//! End-to-end host & real headless Chrome Dedicated Worker tests for `L181.C`
//! [`OpfsHandleMultiplexer`] lifecycle: bounded handle budget, deterministic LRU eviction,
//! non-tautological `pin_file`/`unpin_file`, [`OpfsSource`] priority `P0` read routing,
//! `DownloadManager` & `HfHubBrowserClient` `256 KiB` `P2` write quanta + `.part` pinning under
//! tight handle budgets, and multi-shard [`load_engine_from_opfs_with_multiplexer`] with
//! `active_shards.len() > budget`.
#![cfg(test)]

#[cfg(target_arch = "wasm32")]
use std::collections::BTreeMap;
use std::sync::Arc;

use flm_safetensors::ByteSource;
#[cfg(target_arch = "wasm32")]
use flm_web::VerifiedManifestExt;
use flm_web::{
    DEFAULT_HF_HUB_BASE_URL, DownloadConfig, DownloadManager, DownloadProgress,
    MIN_OPFS_HANDLE_BUDGET, OPFS_READ_CHUNK_ALIGNMENT_BYTES, OPFS_WRITE_QUANTUM_BYTES,
    OpfsHandleMultiplexer, OpfsIoPriority, OpfsSource, compute_sha256_hex, opfs_handle,
    query_opfs_file_size, shared_worker_opfs_multiplexer,
};
use futures::future::LocalBoxFuture;

#[cfg(target_arch = "wasm32")]
wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_dedicated_worker);

const TEST_HANDLE_BUDGET: usize = 2;
const SHARD_COUNT: usize = 4;
const SHARD_LEN_BYTES: usize = OPFS_READ_CHUNK_ALIGNMENT_BYTES * 3;
const BOUNDARY_MARGIN_BYTES: usize = 128;
const TOUCH_PROBE_BYTES: usize = 64;
const MODEL_REPO_ID: &str = "FerrisLM/l181c-mux-test";

#[cfg(target_arch = "wasm32")]
mod wasm_consts {
    pub(super) const DEFAULT_TEST_SERVER_BASE: &str = "http://127.0.0.1:8765";
    pub(super) const SYNTHETIC_2MB_BYTES: usize = 2 * 1024 * 1024;
    pub(super) const TINY_FLM_REPO_ID: &str = "test-org/tiny-flm";
    pub(super) const SHARDED_REPO_ID: &str = "l181c-org/tiny-flm-3shard";
    pub(super) const SHARDED_NO_INDEX_REPO_ID: &str = "l181c-org/tiny-flm-3shard-noindex";
    pub(super) const MULTISHARD_SPLIT_COUNT: usize = 3;
    pub(super) const SHARED_GOLDEN_JSON: &str =
        include_str!("../../../tests/fixtures/tiny_flm_greedy_golden.json");
}
#[cfg(target_arch = "wasm32")]
use wasm_consts::*;

#[cfg(not(target_arch = "wasm32"))]
fn block_on_local(fut: LocalBoxFuture<'static, ()>) {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build current-thread tokio runtime");
    let local = tokio::task::LocalSet::new();
    local.block_on(&rt, fut);
}

#[cfg(target_arch = "wasm32")]
fn test_server_base_url() -> &'static str {
    option_env!("FLM_TEST_BASE_URL")
        .unwrap_or(DEFAULT_TEST_SERVER_BASE)
        .trim_end_matches('/')
}

fn deterministic_shard_bytes(seed: u8, len: usize) -> Vec<u8> {
    (0..len)
        .map(|idx| {
            let low = (idx.wrapping_mul(29).wrapping_add(11)).to_le_bytes()[0];
            low ^ seed.wrapping_mul(53)
        })
        .collect()
}

fn shard_file_name(idx: usize) -> String {
    format!(
        "{}__model-0000{}-of-0000{SHARD_COUNT}.safetensors",
        MODEL_REPO_ID.replace('/', "__"),
        idx + 1,
    )
}

fn seed_and_scan_shards(
    mux: &Arc<OpfsHandleMultiplexer>,
) -> LocalBoxFuture<'_, (Vec<String>, Vec<Vec<u8>>)> {
    Box::pin(async move {
        assert!(shared_worker_opfs_multiplexer().handle_budget() >= MIN_OPFS_HANDLE_BUDGET);
        assert_eq!(mux.handle_budget(), TEST_HANDLE_BUDGET);

        let mut shard_names = Vec::with_capacity(SHARD_COUNT);
        let mut shard_payloads = Vec::with_capacity(SHARD_COUNT);
        for idx in 0..SHARD_COUNT {
            let name = shard_file_name(idx);
            let seed = u8::try_from(idx + 1).expect("small shard index fits u8");
            let payload = deterministic_shard_bytes(seed, SHARD_LEN_BYTES);
            mux.write_all_bytes_ephemeral(&name, &payload)
                .await
                .expect("write_all_bytes_ephemeral succeeds");
            assert_eq!(mux.stats().cached_handles_count, 0);
            assert!(!mux.is_file_locked(&name));
            shard_names.push(name);
            shard_payloads.push(payload);
        }
        assert!(mux.stats().p2_write_quanta_committed >= SHARD_COUNT as u64);

        let mut opened_sources = Vec::with_capacity(SHARD_COUNT);
        for (idx, name) in shard_names.iter().enumerate() {
            let source = OpfsSource::open_with_multiplexer(name, Arc::clone(mux))
                .await
                .expect("OpfsSource::open_with_multiplexer");
            assert_eq!(source.len(), SHARD_LEN_BYTES as u64);

            let stats = mux.stats();
            assert!(
                stats.cached_handles_count <= TEST_HANDLE_BUDGET,
                "cached_handles_count {} exceeded budget {TEST_HANDLE_BUDGET} at shard {idx}",
                stats.cached_handles_count,
            );
            assert_eq!(stats.active_locks_count, 0);

            let p0_before = mux.stats().p0_critical_reads;
            let slice_start = OPFS_READ_CHUNK_ALIGNMENT_BYTES - BOUNDARY_MARGIN_BYTES;
            let slice_end = OPFS_READ_CHUNK_ALIGNMENT_BYTES * 2 + BOUNDARY_MARGIN_BYTES;
            let mut read_back = vec![0u8; slice_end - slice_start];
            source
                .read_exact_at(slice_start as u64, &mut read_back)
                .expect("OpfsSource::read_exact_at through multiplexer");
            assert_eq!(
                read_back.as_slice(),
                &shard_payloads[idx][slice_start..slice_end],
            );
            assert!(
                mux.stats().p0_critical_reads > p0_before,
                "OpfsSource reads must route through OpfsHandleMultiplexer P0 channel",
            );
            opened_sources.push(source);
        }
        drop(opened_sources);

        let post_scan = mux.stats();
        assert_eq!(post_scan.cached_handles_count, TEST_HANDLE_BUDGET);
        assert!(post_scan.lru_evictions >= (SHARD_COUNT - TEST_HANDLE_BUDGET) as u64);
        assert!(!mux.has_cached_handle(&shard_names[0]));
        assert!(!mux.has_cached_handle(&shard_names[1]));
        assert!(mux.has_cached_handle(&shard_names[2]));
        assert!(mux.has_cached_handle(&shard_names[3]));

        (shard_names, shard_payloads)
    })
}

fn verify_pin_overrides_oldest_lru_tick<'a>(
    mux: &'a Arc<OpfsHandleMultiplexer>,
    shard_names: &'a [String],
    shard_payloads: &'a [Vec<u8>],
) -> LocalBoxFuture<'a, ()> {
    Box::pin(async move {
        // Pin shard_2, then read shard_3 AFTER pinning so shard_2 has the strictly OLDEST
        // `last_used_tick` while shard_3 has the NEWEST tick. Re-opening shard_0 under budget=2
        // must preserve shard_2 solely because of `pinned_files` and evict unpinned shard_3.
        mux.pin_file(&shard_names[2]);
        let mut touch_buf = [0u8; TOUCH_PROBE_BYTES];
        let touched = mux
            .read_expert_chunked(
                &shard_names[3],
                OpfsIoPriority::CriticalRepair,
                0,
                &mut touch_buf,
            )
            .expect("touch shard_3 after pin_file(shard_2)");
        assert_eq!(touched, TOUCH_PROBE_BYTES);
        assert_eq!(
            touch_buf.as_slice(),
            &shard_payloads[3][..TOUCH_PROBE_BYTES]
        );

        let reopened_s0 = OpfsSource::open_with_multiplexer(&shard_names[0], Arc::clone(mux))
            .await
            .expect("re-open previously evicted shard_0");
        let mut cold_buf = vec![0u8; SHARD_LEN_BYTES];
        reopened_s0
            .read_exact_at(0, &mut cold_buf)
            .expect("read re-opened shard_0");
        assert_eq!(cold_buf, shard_payloads[0]);
        assert!(
            mux.has_cached_handle(&shard_names[2]),
            "pinned shard_2 (strictly oldest last_used_tick) must survive LRU eviction",
        );
        assert!(mux.has_cached_handle(&shard_names[0]));
        assert!(
            !mux.has_cached_handle(&shard_names[3]),
            "more recent unpinned shard_3 must be evicted instead of pinned shard_2",
        );
        assert_eq!(mux.stats().cached_handles_count, TEST_HANDLE_BUDGET);
        drop(reopened_s0);
        mux.unpin_file(&shard_names[2]);

        let closed = mux
            .close_model_files(MODEL_REPO_ID)
            .expect("close_model_files succeeds");
        assert_eq!(closed, TEST_HANDLE_BUDGET);
        assert_eq!(mux.stats().cached_handles_count, 0);
        assert_eq!(mux.stats().active_locks_count, 0);
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn verify_host_download_quanta_and_tight_budget<'a>(
    mux: &'a Arc<OpfsHandleMultiplexer>,
    companion_shard: &'a str,
    companion_payload: &'a [u8],
) -> LocalBoxFuture<'a, ()> {
    Box::pin(async move {
        let dl_manager = DownloadManager::with_config(DownloadConfig {
            allow_unpersisted: true,
            ..DownloadConfig::default()
        })
        .with_opfs_multiplexer(Arc::clone(mux));
        assert!(Arc::ptr_eq(dl_manager.opfs_multiplexer(), mux));

        // Pin a companion shard, then stream 3 * 256 KiB through `DownloadManager::stream_chunks`.
        let companion = OpfsSource::open_with_multiplexer(companion_shard, Arc::clone(mux))
            .await
            .expect("open companion shard");
        mux.pin_file(companion_shard);

        let dl_target = "FerrisLM__l181c-mux-test__staged.bin";
        let dl_bytes = deterministic_shard_bytes(0x7A, OPFS_WRITE_QUANTUM_BYTES * 3);
        let dl_sha = compute_sha256_hex(&dl_bytes);
        let handle = mux
            .open_shared_handle(dl_target, true)
            .await
            .expect("open staged file");
        let quanta_before = mux.stats().p2_write_quanta_committed;
        let split = OPFS_WRITE_QUANTUM_BYTES * 2;
        dl_manager
            .stream_chunks(
                dl_target,
                dl_bytes.len() as u64,
                &dl_sha,
                &handle,
                &[&dl_bytes[..split], &dl_bytes[split..]],
                |prog| {
                    if let DownloadProgress::Downloading { total_bytes, .. } = prog {
                        assert_eq!(total_bytes, dl_bytes.len() as u64);
                    }
                },
            )
            .expect("stream_chunks succeeds via write_download_quanta");
        let quanta_delta = mux.stats().p2_write_quanta_committed - quanta_before;
        assert!(
            quanta_delta >= 3,
            "expected >= 3 256 KiB quanta committed, got {quanta_delta}",
        );
        drop(handle);
        mux.close_file(dl_target).expect("close staged file");
        assert!(mux.has_cached_handle(companion_shard));
        let mut probe = vec![0u8; TOUCH_PROBE_BYTES];
        companion
            .read_exact_at(0, &mut probe)
            .expect("companion remains readable");
        assert_eq!(probe.as_slice(), &companion_payload[..TOUCH_PROBE_BYTES]);
        drop(companion);
        mux.unpin_file(companion_shard);
        mux.close_file(companion_shard)
            .expect("close companion shard");
        assert_eq!(mux.stats().cached_handles_count, 0);
        opfs_handle::remove_opfs_file(dl_target)
            .await
            .expect("remove staged file");
    })
}

#[cfg(target_arch = "wasm32")]
fn verify_wasm_download_quanta_and_tight_budget<'a>(
    mux: &'a Arc<OpfsHandleMultiplexer>,
    shard_names: &'a [String],
    shard_payloads: &'a [Vec<u8>],
) -> LocalBoxFuture<'a, ()> {
    Box::pin(async move {
        let dl_manager = DownloadManager::with_config(DownloadConfig {
            allow_unpersisted: true,
            ..DownloadConfig::default()
        })
        .with_opfs_multiplexer(Arc::clone(mux));
        assert!(Arc::ptr_eq(dl_manager.opfs_multiplexer(), mux));

        // Fill the 2-handle budget with a pinned resident shard + an unpinned shard, and pre-seed
        // a cached ETag sidecar so both read + write `.part.etag` sidecars run mid-download.
        let companion_src = OpfsSource::open_with_multiplexer(&shard_names[0], Arc::clone(mux))
            .await
            .expect("open pinned companion shard");
        mux.pin_file(&shard_names[0]);
        let evictable_src = OpfsSource::open_with_multiplexer(&shard_names[1], Arc::clone(mux))
            .await
            .expect("fill second budget slot with unpinned shard");
        drop(evictable_src);
        assert_eq!(mux.stats().cached_handles_count, TEST_HANDLE_BUDGET);

        let expected_2mb: Vec<u8> = (0..SYNTHETIC_2MB_BYTES)
            .map(|i| (i.wrapping_mul(31).wrapping_add(17)).to_le_bytes()[0])
            .collect();
        let expected_sha = compute_sha256_hex(&expected_2mb);
        let url = format!("{}/synthetic_model.bin", test_server_base_url());
        let etag_key = flm_web::download::etag_marker_path(&url);
        mux.write_all_bytes_ephemeral(&etag_key, b"\"stale-etag-before-download\"")
            .await
            .expect("seed etag sidecar");

        let committed_name = "FerrisLM__l181c-mux-test__downloaded_2mb.bin";
        let part_name = format!("{committed_name}.part");
        let min_payload_quanta = SYNTHETIC_2MB_BYTES.div_euclid(OPFS_WRITE_QUANTUM_BYTES) as u64;
        let quanta_before = mux.stats().p2_write_quanta_committed;
        let mut observed_progress_events = 0usize;
        dl_manager
            .download_file_to_opfs(
                &url,
                committed_name,
                SYNTHETIC_2MB_BYTES as u64,
                &expected_sha,
                |prog| {
                    observed_progress_events += 1;
                    if let DownloadProgress::Downloading { done_bytes, .. } = prog {
                        assert!(done_bytes <= SYNTHETIC_2MB_BYTES as u64);
                    }
                },
            )
            .await
            .expect("download_file_to_opfs under full tight budget succeeds");
        assert!(observed_progress_events > 0);
        let quanta_delta = mux.stats().p2_write_quanta_committed - quanta_before;
        assert!(
            quanta_delta >= min_payload_quanta,
            "stream_wasm must commit >= {min_payload_quanta} P2 quanta for 2 MiB, observed {quanta_delta}",
        );

        // Staging & final handles are unpinned and closed; pinned companion shard stays intact.
        assert!(!mux.has_cached_handle(&part_name));
        assert!(!mux.has_cached_handle(committed_name));
        assert!(mux.has_cached_handle(&shard_names[0]));
        let mut companion_check = [0u8; TOUCH_PROBE_BYTES];
        companion_src
            .read_exact_at(0, &mut companion_check)
            .expect("pinned companion survives concurrent download + etag sidecar I/O");
        assert_eq!(
            companion_check.as_slice(),
            &shard_payloads[0][..TOUCH_PROBE_BYTES]
        );
        drop(companion_src);
        mux.unpin_file(&shard_names[0]);
        mux.close_file(&shard_names[0])
            .expect("close companion shard");
        assert_eq!(mux.stats().cached_handles_count, 0);

        verify_and_cleanup_wasm_download(mux, committed_name, &part_name, &etag_key, &expected_sha)
            .await;
    })
}

#[cfg(target_arch = "wasm32")]
fn verify_and_cleanup_wasm_download<'a>(
    mux: &'a Arc<OpfsHandleMultiplexer>,
    committed_name: &'a str,
    part_name: &'a str,
    etag_key: &'a str,
    expected_sha: &'a str,
) -> LocalBoxFuture<'a, ()> {
    Box::pin(async move {
        assert_eq!(query_opfs_file_size(part_name).await.expect("part"), None);
        let committed_sz = query_opfs_file_size(committed_name).await.expect("size");
        assert_eq!(committed_sz, Some(SYNTHETIC_2MB_BYTES as u64));
        let dl_source = OpfsSource::open_with_multiplexer(committed_name, Arc::clone(mux))
            .await
            .expect("open committed download via OpfsSource");
        let mut full_read = vec![0u8; SYNTHETIC_2MB_BYTES];
        dl_source
            .read_exact_at(0, &mut full_read)
            .expect("read committed 2 MiB via multiplexed OpfsSource");
        assert_eq!(compute_sha256_hex(&full_read), expected_sha);
        drop(dl_source);
        mux.close_file(committed_name).expect("close download");
        assert_eq!(mux.stats().cached_handles_count, 0);
        opfs_handle::remove_opfs_file(committed_name)
            .await
            .expect("cleanup committed download file");
        if query_opfs_file_size(etag_key)
            .await
            .expect("etag")
            .is_some()
        {
            opfs_handle::remove_opfs_file(etag_key)
                .await
                .expect("cleanup etag sidecar");
        }

        // Also test downloading with `handle_budget == 1` so `.part.etag` sidecar I/O runs with
        // strictly zero spare slots and cannot evict the pinned `.part` handle.
        let single_slot_mux = Arc::new(OpfsHandleMultiplexer::with_handle_budget(
            MIN_OPFS_HANDLE_BUDGET,
        ));
        assert_eq!(single_slot_mux.handle_budget(), MIN_OPFS_HANDLE_BUDGET);
        let single_dl = DownloadManager::with_config(DownloadConfig {
            allow_unpersisted: true,
            ..DownloadConfig::default()
        })
        .with_opfs_multiplexer(Arc::clone(&single_slot_mux));
        let url = format!("{}/synthetic_model.bin", test_server_base_url());
        let mut single_slot_ready_bytes = 0u64;
        single_dl
            .download_file_to_opfs(
                &url,
                committed_name,
                SYNTHETIC_2MB_BYTES as u64,
                expected_sha,
                |prog| {
                    if let DownloadProgress::Ready { bytes_on_disk, .. } = prog {
                        single_slot_ready_bytes = bytes_on_disk;
                    }
                },
            )
            .await
            .expect("download_file_to_opfs under handle_budget=1 succeeds without .part eviction");
        assert_eq!(single_slot_ready_bytes, SYNTHETIC_2MB_BYTES as u64);
        assert_eq!(single_slot_mux.stats().cached_handles_count, 0);
        assert_eq!(single_slot_mux.stats().active_locks_count, 0);
        assert!(
            single_slot_mux.stats().p2_write_quanta_committed
                >= SYNTHETIC_2MB_BYTES.div_euclid(OPFS_WRITE_QUANTUM_BYTES) as u64,
        );
        opfs_handle::remove_opfs_file(committed_name)
            .await
            .expect("cleanup single-slot download");
    })
}

fn run_opfs_mux_budget_eviction_and_source_test() -> LocalBoxFuture<'static, ()> {
    Box::pin(async move {
        #[cfg(not(target_arch = "wasm32"))]
        let _guard = flm_web::lock_mock_test();
        #[cfg(not(target_arch = "wasm32"))]
        flm_web::clear_mock_files();

        let mux = Arc::new(OpfsHandleMultiplexer::with_handle_budget(
            TEST_HANDLE_BUDGET,
        ));
        let (shard_names, shard_payloads) = seed_and_scan_shards(&mux).await;
        verify_pin_overrides_oldest_lru_tick(&mux, &shard_names, &shard_payloads).await;

        #[cfg(not(target_arch = "wasm32"))]
        verify_host_download_quanta_and_tight_budget(&mux, &shard_names[0], &shard_payloads[0])
            .await;

        #[cfg(target_arch = "wasm32")]
        verify_wasm_download_quanta_and_tight_budget(&mux, &shard_names, &shard_payloads).await;

        for name in &shard_names {
            opfs_handle::remove_opfs_file(name).await.expect("cleanup");
            assert_eq!(query_opfs_file_size(name).await.expect("removed"), None);
        }
        assert!(DEFAULT_HF_HUB_BASE_URL.starts_with("https://"));
    })
}

#[cfg(target_arch = "wasm32")]
#[derive(serde::Deserialize)]
struct SharedTinyFlmGreedyGolden {
    prompt: String,
    expected_token_ids: Vec<u32>,
}

#[cfg(target_arch = "wasm32")]
#[derive(Clone, Copy)]
struct RawTensorSlice<'a> {
    name: &'a str,
    dtype: &'a str,
    shape: &'a [usize],
    raw: &'a [u8],
}

#[cfg(target_arch = "wasm32")]
fn encode_safetensors_shard(tensors: &[RawTensorSlice<'_>]) -> Vec<u8> {
    const ALIGN: usize = 8;
    #[derive(serde::Serialize)]
    struct TensorHeaderEntry<'a> {
        dtype: &'a str,
        shape: &'a [usize],
        data_offsets: [usize; 2],
    }

    let mut header_map: BTreeMap<&str, TensorHeaderEntry<'_>> = BTreeMap::new();
    let mut data_section = Vec::new();
    for tensor in tensors {
        let start = data_section.len();
        data_section.extend_from_slice(tensor.raw);
        let end = data_section.len();
        header_map.insert(
            tensor.name,
            TensorHeaderEntry {
                dtype: tensor.dtype,
                shape: tensor.shape,
                data_offsets: [start, end],
            },
        );
        let pad = (ALIGN - (data_section.len() % ALIGN)) % ALIGN;
        data_section.resize(data_section.len() + pad, 0);
    }
    let mut header_bytes = serde_json::to_vec(&header_map).expect("serialize safetensors header");
    let header_pad = (ALIGN - (header_bytes.len() % ALIGN)) % ALIGN;
    header_bytes.resize(header_bytes.len() + header_pad, b' ');
    let header_len = header_bytes.len() as u64;
    let mut out = Vec::with_capacity(ALIGN + header_bytes.len() + data_section.len());
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&data_section);
    out
}

#[cfg(target_arch = "wasm32")]
fn split_safetensors_into_shards(mono: &[u8]) -> (Vec<(String, Vec<u8>)>, Vec<u8>) {
    #[derive(serde::Deserialize)]
    struct RawEntry {
        dtype: String,
        shape: Vec<usize>,
        data_offsets: [usize; 2],
    }
    #[derive(serde::Serialize)]
    struct IndexFile {
        metadata: BTreeMap<String, u64>,
        weight_map: BTreeMap<String, String>,
    }

    let hdr_len = usize::try_from(u64::from_le_bytes(
        mono[..8].try_into().expect("8-byte header length"),
    ))
    .expect("header len fits usize");
    let data_base = 8 + hdr_len;
    let raw_hdr: BTreeMap<String, serde_json::Value> =
        serde_json::from_slice(&mono[8..data_base]).expect("parse source safetensors header");

    let mut parsed: Vec<(String, RawEntry)> = Vec::new();
    for (key, val) in raw_hdr {
        if key == "__metadata__" {
            continue;
        }
        let entry: RawEntry = serde_json::from_value(val).expect("parse tensor header entry");
        parsed.push((key, entry));
    }
    assert!(
        parsed.len() >= MULTISHARD_SPLIT_COUNT,
        "fixture must contain >= {MULTISHARD_SPLIT_COUNT} tensors",
    );

    let mut buckets: Vec<Vec<RawTensorSlice<'_>>> = vec![Vec::new(); MULTISHARD_SPLIT_COUNT];
    let mut weight_map = BTreeMap::new();
    for (idx, (name, entry)) in parsed.iter().enumerate() {
        let bucket_idx = idx % MULTISHARD_SPLIT_COUNT;
        let shard_rel = format!(
            "model-0000{}-of-0000{MULTISHARD_SPLIT_COUNT}.safetensors",
            bucket_idx + 1,
        );
        buckets[bucket_idx].push(RawTensorSlice {
            name: name.as_str(),
            dtype: entry.dtype.as_str(),
            shape: entry.shape.as_slice(),
            raw: &mono[data_base + entry.data_offsets[0]..data_base + entry.data_offsets[1]],
        });
        weight_map.insert(name.clone(), shard_rel);
    }

    let mut shards = Vec::with_capacity(MULTISHARD_SPLIT_COUNT);
    let mut total_size = 0u64;
    for (idx, bucket) in buckets.iter().enumerate() {
        assert!(!bucket.is_empty(), "shard {idx} must be non-empty");
        let shard_rel = format!(
            "model-0000{}-of-0000{MULTISHARD_SPLIT_COUNT}.safetensors",
            idx + 1,
        );
        let encoded = encode_safetensors_shard(bucket);
        total_size += encoded.len() as u64;
        shards.push((shard_rel, encoded));
    }
    let mut metadata = BTreeMap::new();
    metadata.insert("total_size".to_owned(), total_size);
    let index_json = serde_json::to_vec(&IndexFile {
        metadata,
        weight_map,
    })
    .expect("serialize shard index");
    (shards, index_json)
}

#[cfg(target_arch = "wasm32")]
fn write_verified_sharded_repo<'a>(
    repo_id: &'a str,
    mux: &'a OpfsHandleMultiplexer,
    files: Vec<(String, Vec<u8>)>,
) -> LocalBoxFuture<'a, Vec<String>> {
    Box::pin(async move {
        let prefix = repo_id.replace('/', "__");
        let mut manifest = flm_web::VerifiedManifest::new();
        let mut written_keys = Vec::with_capacity(files.len() + 1);
        for (rel_path, bytes) in files {
            let key = format!("{prefix}__{rel_path}");
            let sha = compute_sha256_hex(&bytes);
            mux.write_all_bytes_ephemeral(&key, &bytes)
                .await
                .expect("write sharded repo artefact");
            manifest.add_verified(flm_web::ModelArtefact::new(
                rel_path,
                bytes.len() as u64,
                sha,
            ));
            written_keys.push(key);
        }
        let manifest_key = format!("{prefix}__{}", flm_web::VerifiedManifest::FILE_NAME);
        let manifest_json = manifest.to_json_string().expect("encode verified manifest");
        mux.write_all_bytes_ephemeral(&manifest_key, manifest_json.as_bytes())
            .await
            .expect("write verified manifest");
        written_keys.push(manifest_key);
        written_keys
    })
}

#[cfg(target_arch = "wasm32")]
fn run_multishard_load_and_hf_tight_budget_test() -> LocalBoxFuture<'static, ()> {
    Box::pin(async move {
        // 1. Download `test-org/tiny-flm` through `HfHubBrowserClient` with `handle_budget == 1`
        //    so `.part.meta` sidecar I/O runs while `.part` is open at 0 spare handle slots.
        let hf_mux = Arc::new(OpfsHandleMultiplexer::with_handle_budget(
            MIN_OPFS_HANDLE_BUDGET,
        ));
        let spec = flm_web::HfRepoSpec::new(TINY_FLM_REPO_ID).with_base_url(test_server_base_url());
        let client = flm_web::HfHubBrowserClient::new().with_opfs_multiplexer(Arc::clone(&hf_mux));
        let mut progress_count = 0usize;
        let verified = client
            .download_repo_to_opfs(&spec, |progress| {
                assert!(!matches!(progress, DownloadProgress::Failed { .. }));
                progress_count += 1;
            })
            .await
            .expect("HfHubBrowserClient download under handle_budget=1 succeeds");
        assert!(verified.files.len() >= 4 && progress_count > 0);
        assert_eq!(hf_mux.stats().cached_handles_count, 0);
        assert_eq!(hf_mux.stats().active_locks_count, 0);

        let src_prefix = TINY_FLM_REPO_ID.replace('/', "__");
        let read_src = |name: &str| {
            let key = format!("{src_prefix}__{name}");
            let mux_ref = Arc::clone(&hf_mux);
            async move { mux_ref.read_all_bytes_ephemeral(&key).await.expect("read") }
        };
        let config_bytes = read_src("config.json").await;
        let tok_bytes = read_src("tokenizer.json").await;
        let gen_cfg_bytes = read_src("generation_config.json").await;
        let mono_st = read_src("model.safetensors").await;
        let (shards, index_json) = split_safetensors_into_shards(&mono_st);
        assert!(shards.len() > TEST_HANDLE_BUDGET);

        let load_mux = Arc::new(OpfsHandleMultiplexer::with_handle_budget(
            TEST_HANDLE_BUDGET,
        ));
        let probe_backend = flm_web::WebLocalBackend::new();
        let device = probe_backend
            .get_or_init_device()
            .await
            .expect("WebGPU device init");
        let golden: SharedTinyFlmGreedyGolden =
            serde_json::from_str(SHARED_GOLDEN_JSON).expect("parse greedy golden");

        for (repo_id, with_index) in [(SHARDED_REPO_ID, true), (SHARDED_NO_INDEX_REPO_ID, false)] {
            let mut files = vec![
                ("config.json".to_owned(), config_bytes.clone()),
                ("tokenizer.json".to_owned(), tok_bytes.clone()),
                ("generation_config.json".to_owned(), gen_cfg_bytes.clone()),
            ];
            if with_index {
                files.push((
                    flm_common::hf_manifest::FILE_SAFETENSORS_INDEX_JSON.to_owned(),
                    index_json.clone(),
                ));
            }
            files.extend(shards.clone());
            let written_keys = write_verified_sharded_repo(repo_id, &load_mux, files).await;
            verify_sharded_repo_generates_golden(repo_id, &device, &load_mux, &golden).await;
            for key in written_keys {
                opfs_handle::remove_opfs_file(&key)
                    .await
                    .expect("cleanup sharded repo file");
            }
        }
    })
}

#[cfg(target_arch = "wasm32")]
fn verify_sharded_repo_generates_golden<'a>(
    repo_id: &'a str,
    device: &'a Arc<gpu_compute::wgpu::WgpuDevice>,
    load_mux: &'a Arc<OpfsHandleMultiplexer>,
    golden: &'a SharedTinyFlmGreedyGolden,
) -> LocalBoxFuture<'a, ()> {
    Box::pin(async move {
        let verified_dir =
            flm_web::VerifiedOpfsModelDir::verify_in_opfs_with_multiplexer(repo_id, load_mux)
                .await
                .expect("verify 3-shard OPFS directory");
        assert_eq!(
            verified_dir.safetensors_shard_paths().len(),
            MULTISHARD_SPLIT_COUNT,
        );
        let (engine, tokenizer) = flm_web::load_engine_from_opfs_with_multiplexer(
            &verified_dir,
            Arc::clone(device),
            load_mux,
        )
        .await
        .expect("3-shard model and generation_config.json load with handle_budget=2");

        // Interleave an ephemeral sidecar write+read under budget=2 before running generation to
        // verify any retained ZeroCopy shards survive sidecar I/O and fully resident shards closed.
        let scratch = "l181c_post_load_ephemeral_probe.json";
        load_mux
            .write_all_bytes_ephemeral(scratch, br#"{"ok":true}"#)
            .await
            .expect("ephemeral sidecar write while engine active");
        opfs_handle::remove_opfs_file(scratch)
            .await
            .expect("remove scratch probe");

        let prompt_ids = tokenizer
            .encode(&golden.prompt, true)
            .expect("encode prompt");
        let sampling = flm_engine::SamplingOptions {
            temperature: 0.0,
            top_p: Some(1.0),
            ..flm_engine::SamplingOptions::default()
        };
        let mut streamed_token_ids = Vec::with_capacity(golden.expected_token_ids.len());
        let generated = engine
            .generate_async(
                &prompt_ids,
                golden.expected_token_ids.len(),
                &sampling,
                |token_id| {
                    streamed_token_ids.push(token_id);
                    true
                },
            )
            .await
            .expect("greedy decode from 3-shard OPFS model under budget=2");
        assert_eq!(generated, golden.expected_token_ids);
        assert_eq!(streamed_token_ids, generated);

        drop(engine);
        drop(tokenizer);
        assert!(
            load_mux.stats().cached_handles_count <= TEST_HANDLE_BUDGET,
            "all temporary shard pins must release once engine drops",
        );
        assert_eq!(load_mux.stats().active_locks_count, 0);
        load_mux
            .close_model_files(repo_id)
            .expect("close remaining model files");
        assert_eq!(load_mux.stats().cached_handles_count, 0);
    })
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn l181c_opfs_multiplexer_budget_eviction_source_and_commit_release() {
    block_on_local(run_opfs_mux_budget_eviction_and_source_test());
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test(async)]
fn l181c_opfs_multiplexer_budget_eviction_source_and_commit_release() -> LocalBoxFuture<'static, ()>
{
    run_opfs_mux_budget_eviction_and_source_test()
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test(async)]
fn l181c_wasm_multishard_engine_load_and_hf_download_under_tight_budget()
-> LocalBoxFuture<'static, ()> {
    run_multishard_load_and_hf_tight_budget_test()
}
