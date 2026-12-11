// verification-level: V5
//! Real Headless Chrome Dedicated Worker OPFS + WebGPU verification for `L185.C`:
//! Tier-2 `PreadBundleCache` (`min(avail / 3, 1.5 GiB)` lazy LRU expert bundle cache with in-place
//! slot reuse), byte-exact WebGPU `SlotPool` transfers on warm hits with zero OPFS re-reads,
//! `ResidencyManager` -> `Engine` -> `WebLocalBackend` -> `WorkerHost` -> `BrowserWorkerRuntime`
//! typed `WebEngineDiagnostics` telemetry, and `wasm32` linear-memory ceiling stability across
//! multi-sweep LRU thrashing.
#![cfg(test)]

use std::sync::Arc;

use flm_common::{ExpertId, GenerationConfig, LayerIdx, SlotId};
use flm_engine::Engine;
use flm_model::{Model, ModelConfig};
use flm_safetensors::{ByteSource, SafeTensors};
use flm_stream::{
    ExpertStore, IoPool, PreadBundleCacheStats, Priority, ResidencyManager, SlotPool,
    SlotSizingPolicy, StreamMode, StreamOptions, VulkanSlotPool, bundle_bytes_for_dims,
};
#[cfg(target_arch = "wasm32")]
use flm_stream::{WASM32_MAX_BUNDLE_CACHE_BYTES, compute_bundle_cache_entries};
use flm_testkit::TinyModelSpec;
use flm_tokenizer::BpeTokenizer;
use flm_web::{
    BrowserWorkerRuntime, HfHubBrowserClient, OpfsByteSource, OpfsHandleMultiplexer,
    WebControlRequest, WebControlResponse, WebLocalBackend, WorkerHost, opfs_handle,
    query_opfs_file_size,
};
use futures::future::LocalBoxFuture;
use gpu_compute::{ComputeDevice, wgpu::WgpuDevice};

#[cfg(target_arch = "wasm32")]
wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_dedicated_worker);

const NUM_LAYERS: usize = 2;
const MOE_LAYER_IDX: usize = 1;
const TOTAL_ROUTED_EXPERTS: usize = 16;
const TOP_K_PER_TOKEN: usize = 2;
const GROUP_SIZE: usize = 64;

const TEST1_HIDDEN_SIZE: usize = 64;
const TEST1_INTERMEDIATE_SIZE: usize = 128;
const TEST1_VOCAB_SIZE: usize = 256;
const TEST1_GPU_SLOTS: usize = 4;
const TEST1_TURN1_STREAMED_EXPERTS: usize = 8;
const TEST1_ENGINE_GPU_SLOTS: usize = 2;
const TEST1_DECODE_TOKEN_TURN1: u32 = 3;
const TEST1_DECODE_TOKEN_TURN2: u32 = 3;
const TEST1_OPFS_FILE: &str = "FerrisLM__l185c-turn-warm__model.safetensors";
const TEST1_HANDLE_BUDGET: usize = 4;
const DIAG_REQ_INITIAL: u64 = 9101;
const DIAG_REQ_TURN1: u64 = 9102;
const DIAG_REQ_TURN2: u64 = 9103;

const TEST2_HIDDEN_SIZE: usize = 256;
const TEST2_INTERMEDIATE_SIZE: usize = 256;
const TEST2_VOCAB_SIZE: usize = 256;
const TEST2_GPU_SLOTS: usize = 2;
const TEST2_BOUNDED_CACHE_ENTRIES: usize = 4;
const TEST2_THRASH_SWEEPS: usize = 5;
const TEST2_OPFS_FILE: &str = "FerrisLM__l185c-lru-ceiling__model.safetensors";
const TEST2_HANDLE_BUDGET: usize = 4;

const SAFETENSORS_LEN_PREFIX_BYTES: usize = 8;
const SPLITMIX64_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX64_MUL1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX64_MUL2: u64 = 0x94D0_49BB_1331_11EB;
const SPLITMIX64_SHIFT1: u32 = 30;
const SPLITMIX64_SHIFT2: u32 = 27;
const SPLITMIX64_SHIFT3: u32 = 31;
const BF16_SAFE_HIGH_BYTE_MASK: u8 = 0x03;
const BF16_SAFE_HIGH_BYTE_BASE: u8 = 0x3A;
const WASM_PAGE_BYTES: u64 = 65_536;
const MAX_THRASH_LINEAR_MEMORY_GROWTH_PAGES: u64 = 2;
const MAX_THRASH_LINEAR_MEMORY_GROWTH_BYTES: u64 =
    MAX_THRASH_LINEAR_MEMORY_GROWTH_PAGES * WASM_PAGE_BYTES;
#[cfg(target_arch = "wasm32")]
const WASM32_ADDRESS_SPACE_CEILING_BYTES: u64 = 4 * 1024 * 1024 * 1024;

#[cfg(target_arch = "wasm32")]
fn log_browser_line(msg: &str) {
    wasm_bindgen_test::console_log!("{msg}");
}

#[cfg(not(target_arch = "wasm32"))]
fn log_browser_line(msg: &str) {
    tracing::info!("{msg}");
}

#[cfg(target_arch = "wasm32")]
#[must_use]
fn current_wasm_linear_memory_bytes() -> u64 {
    (core::arch::wasm32::memory_size(0) as u64).saturating_mul(WASM_PAGE_BYTES)
}

#[cfg(not(target_arch = "wasm32"))]
#[must_use]
const fn current_wasm_linear_memory_bytes() -> u64 {
    0
}

/// Generates a valid `TinyModelSpec` safetensors archive whose payload bytes are deterministically
/// non-zero, unique per file offset (so every expert bundle has a distinct byte fingerprint), and
/// guaranteed finite when interpreted as IEEE-754 `bf16` scales/biases (`[-0.0078, +0.03125]`).
fn build_populated_moe_safetensors(spec: &TinyModelSpec) -> Vec<u8> {
    let mut bytes = spec.generate_safetensors_bytes();
    let header_len_le: [u8; SAFETENSORS_LEN_PREFIX_BYTES] = bytes[..SAFETENSORS_LEN_PREFIX_BYTES]
        .try_into()
        .expect("8-byte safetensors header length prefix");
    let header_len =
        usize::try_from(u64::from_le_bytes(header_len_le)).expect("header length fits usize");
    let data_start = SAFETENSORS_LEN_PREFIX_BYTES + header_len;
    for (idx, cell) in bytes[data_start..].iter_mut().enumerate() {
        let mut z = (idx as u64).wrapping_add(SPLITMIX64_GAMMA);
        z = (z ^ (z >> SPLITMIX64_SHIFT1)).wrapping_mul(SPLITMIX64_MUL1);
        z = (z ^ (z >> SPLITMIX64_SHIFT2)).wrapping_mul(SPLITMIX64_MUL2);
        let h = z ^ (z >> SPLITMIX64_SHIFT3);
        if idx % 2 == 0 {
            *cell = h.to_le_bytes()[0] | 1;
        } else {
            let exp_jitter = h.to_le_bytes()[1] & BF16_SAFE_HIGH_BYTE_MASK;
            let sign_bit = (h.to_le_bytes()[2] & 1) << 7;
            *cell = sign_bit | (BF16_SAFE_HIGH_BYTE_BASE + exp_jitter);
        }
    }
    bytes
}

fn read_slot_bytes_exact<'a>(
    device: Option<&'a WgpuDevice>,
    pool: &'a VulkanSlotPool,
    slot: SlotId,
    slot_bytes: usize,
) -> LocalBoxFuture<'a, Vec<u8>> {
    Box::pin(async move {
        if let Some(wgpu_dev) = device
            && !pool.is_mapped()
        {
            let slice = pool.slot_slice(slot).expect("device slot_slice");
            let out = wgpu_dev
                .read_bytes_async(slice.as_buffer_ref())
                .await
                .expect("WebGPU read_bytes_async on SlotPool");
            assert_eq!(out.len(), slot_bytes);
            return out;
        }
        let mut host_out = vec![0u8; slot_bytes];
        pool.read_slot(slot, &mut host_out).expect("host read_slot");
        host_out
    })
}

fn query_runtime_diagnostics(
    runtime: &mut BrowserWorkerRuntime,
    request_id: u64,
) -> LocalBoxFuture<'_, flm_web::WebEngineDiagnostics> {
    Box::pin(async move {
        let req_json = serde_json::to_string(&WebControlRequest::EngineDiagnostics { request_id })
            .expect("serialize EngineDiagnostics request");
        let mut captured: Option<flm_web::WebEngineDiagnostics> = None;
        runtime
            .handle_message_str(&req_json, |resp_json| {
                let parsed: WebControlResponse =
                    serde_json::from_str(&resp_json).expect("deserialize WebControlResponse");
                if let WebControlResponse::EngineDiagnosticsReady {
                    request_id: got_id,
                    diagnostics,
                } = parsed
                {
                    assert_eq!(got_id, request_id);
                    captured = Some(diagnostics);
                }
            })
            .await
            .expect("BrowserWorkerRuntime EngineDiagnostics dispatch");
        captured.expect("EngineDiagnosticsReady emitted")
    })
}

fn build_slot_pool_for_target(
    device: Option<&Arc<WgpuDevice>>,
    num_slots: usize,
    slot_bytes: usize,
) -> Arc<VulkanSlotPool> {
    if let Some(dev) = device {
        Arc::new(
            VulkanSlotPool::new_device_arena(dev.as_ref(), num_slots, slot_bytes)
                .expect("allocate real WebGPU SlotPool arena"),
        )
    } else {
        Arc::new(VulkanSlotPool::new_host(num_slots, slot_bytes).expect("allocate host SlotPool"))
    }
}

fn make_load_ticket(id: u64, exp: usize, slot: usize) -> flm_stream::Ticket {
    flm_stream::Ticket::with_priority(
        id,
        LayerIdx::new(MOE_LAYER_IDX),
        ExpertId::new(exp),
        SlotId::new(slot),
        Priority::High,
    )
}

fn verify_test1_direct_iopool_turns<'a>(
    device: Option<&'a Arc<WgpuDevice>>,
    store: &'a Arc<ExpertStore>,
    mux: &'a Arc<OpfsHandleMultiplexer>,
    expected_bundles: &'a [Vec<u8>],
    slot_bytes: usize,
) -> LocalBoxFuture<'a, (u64, u64, u64, usize)> {
    Box::pin(async move {
        const {
            assert!(TEST1_GPU_SLOTS < TOTAL_ROUTED_EXPERTS);
        }
        let gpu_pool = build_slot_pool_for_target(device, TEST1_GPU_SLOTS, slot_bytes);
        let cloned_gpu_pool = Arc::clone(&gpu_pool);
        let dyn_pool: Arc<dyn SlotPool> = cloned_gpu_pool;

        #[cfg(target_arch = "wasm32")]
        let io_pool = IoPool::new(Arc::clone(store), Arc::clone(&dyn_pool), 0);
        #[cfg(not(target_arch = "wasm32"))]
        let io_pool = {
            let default_host_pool = IoPool::new(Arc::clone(store), Arc::clone(&dyn_pool), 0);
            assert_eq!(default_host_pool.pread_cache_stats(), None);
            IoPool::new_with_pread_cache_entries(
                Arc::clone(store),
                Arc::clone(&dyn_pool),
                0,
                Some(TOTAL_ROUTED_EXPERTS),
            )
        };

        assert_eq!(
            io_pool.pread_cache_stats(),
            Some((0, 0, 0)),
            "Tier-2 PreadBundleCache must start lazily with 0 allocated slots"
        );
        let max_entries = io_pool
            .pread_cache_max_entries()
            .expect("PreadBundleCache max_entries present");
        #[cfg(target_arch = "wasm32")]
        {
            let avail_bytes =
                flm_stream::read_mem_available_bytes().expect("browser memory reported on wasm32");
            let expected_entries = compute_bundle_cache_entries(avail_bytes, slot_bytes);
            assert_eq!(max_entries, expected_entries);
            assert!(
                (max_entries as u64).saturating_mul(slot_bytes as u64)
                    <= WASM32_MAX_BUNDLE_CACHE_BYTES
            );
        }
        assert!(max_entries >= TEST1_TURN1_STREAMED_EXPERTS);

        let mut residency =
            ResidencyManager::new_with_topology(TEST1_GPU_SLOTS, &[0, TOTAL_ROUTED_EXPERTS]);
        for exp_idx in 0..TEST1_TURN1_STREAMED_EXPERTS {
            let ticket = residency
                .request_single(
                    LayerIdx::new(MOE_LAYER_IDX),
                    ExpertId::new(exp_idx),
                    Priority::High,
                )
                .expect("request_single Turn 1")
                .expect("cold expert must issue load ticket");
            io_pool.submit(ticket).expect("submit Turn 1 ticket");
            io_pool
                .wait_tickets_async(core::slice::from_ref(&ticket))
                .await
                .expect("wait_tickets_async Turn 1");
            residency.complete_ticket(ticket);
        }
        residency.sync_pread_cache_stats(Some(&io_pool));

        let (cold_hits, cold_misses, cold_resident) = io_pool
            .pread_cache_stats()
            .expect("Turn 1 pread_cache_stats");
        assert_eq!(cold_hits, 0);
        assert_eq!(cold_misses, TEST1_TURN1_STREAMED_EXPERTS as u64);
        assert_eq!(cold_resident, TEST1_TURN1_STREAMED_EXPERTS);
        assert!(
            residency.metrics().evictions
                >= (TEST1_TURN1_STREAMED_EXPERTS - TEST1_GPU_SLOTS) as u64,
            "GPU SlotPool must evict slots during Turn 1"
        );
        for evicted_exp in 0..TEST1_GPU_SLOTS {
            assert_eq!(
                residency
                    .get_resident_slot(LayerIdx::new(MOE_LAYER_IDX), ExpertId::new(evicted_exp)),
                None,
                "expert {evicted_exp} must have been evicted from GPU SlotPool in Turn 1"
            );
        }

        let p0_reads_before_turn2 = mux.stats().p0_critical_reads;
        for (exp_idx, expected_bytes) in expected_bundles.iter().enumerate().take(TEST1_GPU_SLOTS) {
            let ticket = residency
                .request_single(
                    LayerIdx::new(MOE_LAYER_IDX),
                    ExpertId::new(exp_idx),
                    Priority::High,
                )
                .expect("request_single Turn 2")
                .expect("GPU-evicted expert must issue repair ticket");
            io_pool.submit(ticket).expect("submit Turn 2 ticket");
            io_pool
                .wait_tickets_async(core::slice::from_ref(&ticket))
                .await
                .expect("wait_tickets_async Turn 2");
            residency.complete_ticket(ticket);

            let gpu_bytes =
                read_slot_bytes_exact(device.map(Arc::as_ref), &gpu_pool, ticket.slot, slot_bytes)
                    .await;
            assert_eq!(
                &gpu_bytes,
                expected_bytes,
                "GPU slot {} must receive byte-exact bundle for warm-cached expert {exp_idx}",
                ticket.slot.get()
            );
        }
        residency.sync_pread_cache_stats(Some(&io_pool));

        let (warm_hits, warm_misses, warm_resident) = io_pool
            .pread_cache_stats()
            .expect("Turn 2 pread_cache_stats");
        assert!(
            warm_hits > cold_hits,
            "warm_hits ({warm_hits}) must exceed cold_hits ({cold_hits})"
        );
        assert_eq!(warm_hits, TEST1_GPU_SLOTS as u64);
        assert_eq!(
            warm_misses, cold_misses,
            "misses must not increment on Tier-2 cache hits"
        );
        assert_eq!(warm_resident, TEST1_TURN1_STREAMED_EXPERTS);
        assert_eq!(
            mux.stats().p0_critical_reads,
            p0_reads_before_turn2,
            "Tier-2 cache hits must perform zero OPFS FileSystemSyncAccessHandle reads"
        );
        assert_eq!(
            residency.pread_cache_stats(),
            Some(PreadBundleCacheStats {
                hits: warm_hits,
                misses: warm_misses,
                resident_entries: warm_resident,
                max_entries,
                slot_bytes,
            })
        );
        (cold_hits, warm_hits, warm_misses, max_entries)
    })
}

fn verify_test1_engine_worker_diagnostics<'a>(
    wgpu_dev: &'a Arc<WgpuDevice>,
    spec: &'a TinyModelSpec,
    store: &'a Arc<ExpertStore>,
    mux: &'a Arc<OpfsHandleMultiplexer>,
) -> LocalBoxFuture<'a, (u64, u64, u64, u64)> {
    Box::pin(async move {
        let cfg_json = spec.config_json_string();
        let mut config = ModelConfig::from_json_str(&cfg_json).expect("parse TinyModelSpec cfg");
        config.num_experts_per_tok = TOP_K_PER_TOKEN;
        let cloned_wgpu = Arc::clone(wgpu_dev);
        let comp_dev: Arc<dyn ComputeDevice> = cloned_wgpu;
        let model = Arc::new(Model::zeros(comp_dev, &config).with_expert_store(Arc::clone(store)));
        let tokenizer: Arc<dyn flm_tokenizer::Tokenizer> = Arc::new(BpeTokenizer::dummy());
        let stream_opts = StreamOptions {
            mode: StreamMode::Verify,
            slots: TEST1_ENGINE_GPU_SLOTS,
            slot_sizing: SlotSizingPolicy::Explicit,
            prefetch_depth: 0,
            warm_on_start: false,
            ..StreamOptions::default()
        };
        #[cfg(target_arch = "wasm32")]
        let engine = Arc::new(
            Engine::with_stream_options(
                model,
                Arc::clone(&tokenizer),
                GenerationConfig::default(),
                stream_opts,
            )
            .expect("build streaming Engine over OPFS store"),
        );
        #[cfg(not(target_arch = "wasm32"))]
        let engine = {
            let mut eng = Engine::with_stream_options(
                model,
                Arc::clone(&tokenizer),
                GenerationConfig::default(),
                stream_opts,
            )
            .expect("build streaming Engine on host");
            let eng_pool = eng.slot_pool().expect("slot_pool").clone();
            eng.io_pool = Some(Arc::new(IoPool::new_with_pread_cache_entries(
                Arc::clone(store),
                eng_pool,
                0,
                Some(TOTAL_ROUTED_EXPERTS),
            )));
            Arc::new(eng)
        };
        assert!(!engine.is_fully_resident());

        let backend = WebLocalBackend::with_engine_and_tokenizer(
            Arc::clone(wgpu_dev),
            Arc::clone(&engine),
            Arc::clone(&tokenizer),
        );
        let host = WorkerHost::with_backend(backend).with_opfs_multiplexer(Arc::clone(mux));
        let mut runtime = BrowserWorkerRuntime::with_clients(
            host,
            HfHubBrowserClient::new().with_opfs_multiplexer(Arc::clone(mux)),
        );

        let diag0 = query_runtime_diagnostics(&mut runtime, DIAG_REQ_INITIAL).await;
        assert!(diag0.engine_loaded);
        assert!(!diag0.is_fully_resident);
        assert_eq!(diag0.gpu_slot_capacity, TEST1_ENGINE_GPU_SLOTS);
        assert_eq!(
            diag0
                .pread_bundle_cache
                .map(|s| (s.hits, s.misses, s.resident_entries)),
            Some((0, 0, 0))
        );

        let mut sess1 = engine.create_session().expect("create_session Turn 1");
        if let Some(coord) = sess1.coordinator_mut() {
            let n_res = coord.residency().num_resident();
            let evicted = coord.residency_mut().evict_cold_experts(n_res, u32::MAX);
            assert_eq!(evicted, n_res);
            coord.set_mode(StreamMode::Verify);
        }
        let mut logits = vec![f32::NAN; config.vocab_size];
        engine
            .decode_step_async(TEST1_DECODE_TOKEN_TURN1, &mut sess1, &mut logits)
            .await
            .expect("Engine::decode_step_async Turn 1");
        assert!(logits.iter().all(|v| v.is_finite()));
        engine.update_live_residency(&sess1);

        let diag1 = query_runtime_diagnostics(&mut runtime, DIAG_REQ_TURN1).await;
        let cache1 = diag1.pread_bundle_cache.expect("Turn 1 cache diagnostics");
        assert!(
            cache1.misses >= TOP_K_PER_TOKEN as u64,
            "Turn 1 Engine decode must populate Tier-2 cache misses, got {cache1:?}"
        );

        let mut sess2 = engine.create_session().expect("create_session Turn 2");
        if let Some(coord) = sess2.coordinator_mut() {
            let n_res = coord.residency().num_resident();
            let evicted = coord.residency_mut().evict_cold_experts(n_res, u32::MAX);
            assert_eq!(evicted, n_res);
            coord.set_mode(StreamMode::Verify);
        }
        logits.fill(f32::NAN);
        engine
            .decode_step_async(TEST1_DECODE_TOKEN_TURN2, &mut sess2, &mut logits)
            .await
            .expect("Engine::decode_step_async Turn 2");
        assert!(logits.iter().all(|v| v.is_finite()));
        engine.update_live_residency(&sess2);

        let diag2 = query_runtime_diagnostics(&mut runtime, DIAG_REQ_TURN2).await;
        let cache2 = diag2.pread_bundle_cache.expect("Turn 2 cache diagnostics");
        assert!(
            cache2.hits > cache1.hits,
            "Engine Turn 2 warm hits ({}) must climb above Turn 1 hits ({})",
            cache2.hits,
            cache1.hits
        );
        assert_eq!(
            cache2.misses, cache1.misses,
            "Engine Turn 2 warm decode must incur zero new OPFS misses"
        );
        #[cfg(target_arch = "wasm32")]
        assert!(diag2.wasm_linear_memory_bytes > 0);

        (
            cache1.hits,
            cache2.hits,
            cache2.misses,
            diag2.wasm_linear_memory_bytes,
        )
    })
}

fn run_test1_default_activation_and_warm_hits_climb() -> LocalBoxFuture<'static, ()> {
    Box::pin(async move {
        #[cfg(not(target_arch = "wasm32"))]
        let _mock_guard = flm_web::lock_mock_test();
        #[cfg(not(target_arch = "wasm32"))]
        flm_web::clear_mock_files();

        let probe_backend = WebLocalBackend::new();
        #[cfg(target_arch = "wasm32")]
        let device = Some(
            probe_backend
                .get_or_init_device()
                .await
                .expect("real WebGPU device must initialize in headless Chrome"),
        );
        #[cfg(not(target_arch = "wasm32"))]
        let device = match probe_backend.get_or_init_device().await {
            Ok(dev) => Some(dev),
            Err(err) => {
                tracing::info!(error = %err, "host WebGPU unavailable; exercising host SlotPool");
                None
            }
        };

        let spec = TinyModelSpec {
            num_layers: NUM_LAYERS,
            num_experts: TOTAL_ROUTED_EXPERTS,
            hidden_size: TEST1_HIDDEN_SIZE,
            intermediate_size: TEST1_INTERMEDIATE_SIZE,
            group_size: GROUP_SIZE,
            vocab_size: TEST1_VOCAB_SIZE,
        };
        let slot_bytes =
            bundle_bytes_for_dims(spec.hidden_size, spec.intermediate_size, spec.group_size);
        let raw_checkpoint = build_populated_moe_safetensors(&spec);

        let mapped_ref = SafeTensors::from_bytes(&raw_checkpoint).expect("parse reference archive");
        let ref_store = ExpertStore::new(Arc::new(mapped_ref));
        let mut expected_bundles = Vec::with_capacity(TEST1_TURN1_STREAMED_EXPERTS);
        for exp_idx in 0..TEST1_TURN1_STREAMED_EXPERTS {
            let mut buf = vec![0u8; slot_bytes];
            let written = ref_store
                .read_bundle_dynamic(
                    LayerIdx::new(MOE_LAYER_IDX),
                    ExpertId::new(exp_idx),
                    &mut buf,
                )
                .expect("reference read_bundle_dynamic");
            assert_eq!(written, slot_bytes);
            assert!(buf.iter().any(|&b| b != 0));
            expected_bundles.push(buf);
        }
        assert_ne!(expected_bundles[0], expected_bundles[1]);

        let mux = Arc::new(OpfsHandleMultiplexer::with_handle_budget(
            TEST1_HANDLE_BUDGET,
        ));
        mux.write_all_bytes_ephemeral(TEST1_OPFS_FILE, &raw_checkpoint)
            .await
            .expect("write multi-expert safetensors checkpoint to OPFS");

        let opfs_src = OpfsByteSource::open_with_multiplexer(TEST1_OPFS_FILE, Arc::clone(&mux))
            .await
            .expect("open OpfsByteSource");
        assert!(opfs_src.as_slice().is_none());
        let opfs_st =
            SafeTensors::from_source(Box::new(opfs_src)).expect("parse SafeTensors over OPFS");
        assert!(opfs_st.source().as_slice().is_none());
        let store = Arc::new(ExpertStore::new(Arc::new(opfs_st)));
        assert!(
            store
                .bundle(LayerIdx::new(MOE_LAYER_IDX), ExpertId::new(0))
                .is_err()
        );

        let (cold_hits, warm_hits, warm_misses, max_entries) = verify_test1_direct_iopool_turns(
            device.as_ref(),
            &store,
            &mux,
            &expected_bundles,
            slot_bytes,
        )
        .await;

        if let Some(ref wgpu_dev) = device {
            let (turn1_hits, turn2_hits, turn2_misses, wasm_mem) =
                verify_test1_engine_worker_diagnostics(wgpu_dev, &spec, &store, &mux).await;
            log_browser_line(&format!(
                "[L185.C Test 1] io_pool=(cold_hits={cold_hits}, warm_hits={warm_hits}, misses={warm_misses}, max_entries={max_entries}) engine_diag=(turn1_hits={turn1_hits}, turn2_hits={turn2_hits}, misses={turn2_misses}, wasm_mem_bytes={wasm_mem})"
            ));
        }

        drop(store);
        mux.close_unlocked_files()
            .expect("close unlocked OPFS files");
        opfs_handle::remove_opfs_file(TEST1_OPFS_FILE)
            .await
            .expect("cleanup Test 1 OPFS file");
        assert_eq!(
            query_opfs_file_size(TEST1_OPFS_FILE)
                .await
                .expect("stat removed"),
            None
        );
    })
}

fn verify_test2_lru_victim_order<'a>(
    device: Option<&'a Arc<WgpuDevice>>,
    io_pool: &'a IoPool,
    gpu_pool: &'a VulkanSlotPool,
    mux: &'a OpfsHandleMultiplexer,
    expected_e0_and_e4: (&'a [u8], &'a [u8]),
    slot_bytes: usize,
) -> LocalBoxFuture<'a, u64> {
    Box::pin(async move {
        let (expected_e0, expected_e4) = expected_e0_and_e4;
        let mut next_ticket_id = 1u64;

        for exp_idx in 0..TEST2_BOUNDED_CACHE_ENTRIES {
            let t = make_load_ticket(next_ticket_id, exp_idx, exp_idx % TEST2_GPU_SLOTS);
            next_ticket_id += 1;
            io_pool.submit(t).expect("submit warm-up fill");
            io_pool
                .wait_tickets_async(core::slice::from_ref(&t))
                .await
                .expect("wait warm-up fill");
            let (_, _, resident) = io_pool.pread_cache_stats().expect("stats during fill");
            assert_eq!(resident, exp_idx + 1);
        }
        assert_eq!(
            io_pool.pread_cache_stats(),
            Some((
                0,
                TEST2_BOUNDED_CACHE_ENTRIES as u64,
                TEST2_BOUNDED_CACHE_ENTRIES
            ))
        );

        let t_touch0 = make_load_ticket(next_ticket_id, 0, 0);
        next_ticket_id += 1;
        io_pool.submit(t_touch0).expect("submit touch e0");
        io_pool
            .wait_tickets_async(core::slice::from_ref(&t_touch0))
            .await
            .expect("wait touch e0");
        assert_eq!(
            io_pool.pread_cache_stats(),
            Some((
                1,
                TEST2_BOUNDED_CACHE_ENTRIES as u64,
                TEST2_BOUNDED_CACHE_ENTRIES
            ))
        );

        let t_load4 = make_load_ticket(next_ticket_id, 4, 1);
        next_ticket_id += 1;
        io_pool.submit(t_load4).expect("submit load e4");
        io_pool
            .wait_tickets_async(core::slice::from_ref(&t_load4))
            .await
            .expect("wait load e4");
        assert_eq!(
            io_pool.pread_cache_stats(),
            Some((
                1,
                (TEST2_BOUNDED_CACHE_ENTRIES + 1) as u64,
                TEST2_BOUNDED_CACHE_ENTRIES
            ))
        );
        let gpu_e4 = read_slot_bytes_exact(
            device.map(Arc::as_ref),
            gpu_pool,
            SlotId::new(1),
            slot_bytes,
        )
        .await;
        assert_eq!(gpu_e4, expected_e4);

        let p0_before_recheck0 = mux.stats().p0_critical_reads;
        let t_recheck0 = make_load_ticket(next_ticket_id, 0, 0);
        next_ticket_id += 1;
        io_pool.submit(t_recheck0).expect("submit recheck e0");
        io_pool
            .wait_tickets_async(core::slice::from_ref(&t_recheck0))
            .await
            .expect("wait recheck e0");
        assert_eq!(mux.stats().p0_critical_reads, p0_before_recheck0);
        assert_eq!(
            io_pool.pread_cache_stats(),
            Some((
                2,
                (TEST2_BOUNDED_CACHE_ENTRIES + 1) as u64,
                TEST2_BOUNDED_CACHE_ENTRIES
            ))
        );
        let gpu_e0 = read_slot_bytes_exact(
            device.map(Arc::as_ref),
            gpu_pool,
            SlotId::new(0),
            slot_bytes,
        )
        .await;
        assert_eq!(gpu_e0, expected_e0);

        let t_evicted1 = make_load_ticket(next_ticket_id, 1, 1);
        next_ticket_id += 1;
        io_pool.submit(t_evicted1).expect("submit evicted e1");
        io_pool
            .wait_tickets_async(core::slice::from_ref(&t_evicted1))
            .await
            .expect("wait evicted e1");
        assert_eq!(
            io_pool.pread_cache_stats(),
            Some((
                2,
                (TEST2_BOUNDED_CACHE_ENTRIES + 2) as u64,
                TEST2_BOUNDED_CACHE_ENTRIES
            ))
        );
        next_ticket_id
    })
}

fn run_test2_bounded_lru_recycling_and_wasm_memory_ceiling() -> LocalBoxFuture<'static, ()> {
    Box::pin(async move {
        const {
            assert!(TEST2_BOUNDED_CACHE_ENTRIES < TOTAL_ROUTED_EXPERTS);
        }
        #[cfg(not(target_arch = "wasm32"))]
        let _mock_guard = flm_web::lock_mock_test();
        #[cfg(not(target_arch = "wasm32"))]
        flm_web::clear_mock_files();

        let probe_backend = WebLocalBackend::new();
        #[cfg(target_arch = "wasm32")]
        let device = Some(
            probe_backend
                .get_or_init_device()
                .await
                .expect("real WebGPU device must initialize in headless Chrome"),
        );
        #[cfg(not(target_arch = "wasm32"))]
        let device = match probe_backend.get_or_init_device().await {
            Ok(dev) => Some(dev),
            Err(err) => {
                tracing::info!(error = %err, "host WebGPU unavailable; exercising host SlotPool");
                None
            }
        };

        let spec = TinyModelSpec {
            num_layers: NUM_LAYERS,
            num_experts: TOTAL_ROUTED_EXPERTS,
            hidden_size: TEST2_HIDDEN_SIZE,
            intermediate_size: TEST2_INTERMEDIATE_SIZE,
            group_size: GROUP_SIZE,
            vocab_size: TEST2_VOCAB_SIZE,
        };
        let slot_bytes =
            bundle_bytes_for_dims(spec.hidden_size, spec.intermediate_size, spec.group_size);
        assert!(slot_bytes as u64 > WASM_PAGE_BYTES);
        let raw_checkpoint = build_populated_moe_safetensors(&spec);
        let mapped_ref = SafeTensors::from_bytes(&raw_checkpoint).expect("parse reference archive");
        let ref_store = ExpertStore::new(Arc::new(mapped_ref));
        let mut expected_e0 = vec![0u8; slot_bytes];
        ref_store
            .read_bundle_dynamic(
                LayerIdx::new(MOE_LAYER_IDX),
                ExpertId::new(0),
                &mut expected_e0,
            )
            .expect("read expected e0");
        let mut expected_e4 = vec![0u8; slot_bytes];
        ref_store
            .read_bundle_dynamic(
                LayerIdx::new(MOE_LAYER_IDX),
                ExpertId::new(4),
                &mut expected_e4,
            )
            .expect("read expected e4");
        assert_ne!(expected_e0, expected_e4);

        let mux = Arc::new(OpfsHandleMultiplexer::with_handle_budget(
            TEST2_HANDLE_BUDGET,
        ));
        mux.write_all_bytes_ephemeral(TEST2_OPFS_FILE, &raw_checkpoint)
            .await
            .expect("write Test 2 checkpoint to OPFS");
        drop(raw_checkpoint);

        let opfs_src = OpfsByteSource::open_with_multiplexer(TEST2_OPFS_FILE, Arc::clone(&mux))
            .await
            .expect("open OpfsByteSource Test 2");
        assert!(opfs_src.as_slice().is_none());
        let opfs_st = SafeTensors::from_source(Box::new(opfs_src)).expect("parse Test 2 OPFS st");
        let store = Arc::new(ExpertStore::new(Arc::new(opfs_st)));

        let gpu_pool = build_slot_pool_for_target(device.as_ref(), TEST2_GPU_SLOTS, slot_bytes);
        let cloned_gpu_pool = Arc::clone(&gpu_pool);
        let dyn_pool: Arc<dyn SlotPool> = cloned_gpu_pool;
        let io_pool = IoPool::new_with_pread_cache_entries(
            Arc::clone(&store),
            Arc::clone(&dyn_pool),
            0,
            Some(TEST2_BOUNDED_CACHE_ENTRIES),
        );
        assert_eq!(io_pool.pread_cache_stats(), Some((0, 0, 0)));
        assert_eq!(
            io_pool.pread_cache_max_entries(),
            Some(TEST2_BOUNDED_CACHE_ENTRIES)
        );

        let mut next_ticket_id = verify_test2_lru_victim_order(
            device.as_ref(),
            &io_pool,
            &gpu_pool,
            &mux,
            (&expected_e0, &expected_e4),
            slot_bytes,
        )
        .await;

        for exp_idx in 0..TOTAL_ROUTED_EXPERTS {
            let t = make_load_ticket(next_ticket_id, exp_idx, exp_idx % TEST2_GPU_SLOTS);
            next_ticket_id += 1;
            io_pool.submit(t).expect("submit baseline sweep");
            io_pool
                .wait_tickets_async(core::slice::from_ref(&t))
                .await
                .expect("wait baseline sweep");
            let (_, _, resident) = io_pool.pread_cache_stats().expect("stats baseline sweep");
            assert!(resident <= TEST2_BOUNDED_CACHE_ENTRIES);
        }

        let wasm_bytes_after_warmup = current_wasm_linear_memory_bytes();

        for _sweep in 0..TEST2_THRASH_SWEEPS {
            for exp_idx in 0..TOTAL_ROUTED_EXPERTS {
                let t = make_load_ticket(next_ticket_id, exp_idx, exp_idx % TEST2_GPU_SLOTS);
                next_ticket_id += 1;
                io_pool.submit(t).expect("submit thrash sweep");
                io_pool
                    .wait_tickets_async(core::slice::from_ref(&t))
                    .await
                    .expect("wait thrash sweep");
                let (_, _, resident) = io_pool.pread_cache_stats().expect("stats thrash sweep");
                assert_eq!(resident, TEST2_BOUNDED_CACHE_ENTRIES);
            }
        }

        let wasm_bytes_after_sweeps = current_wasm_linear_memory_bytes();
        let wasm_growth_bytes = wasm_bytes_after_sweeps.saturating_sub(wasm_bytes_after_warmup);
        let (final_hits, final_misses, final_resident) =
            io_pool.pread_cache_stats().expect("final Test 2 stats");
        assert_eq!(final_resident, TEST2_BOUNDED_CACHE_ENTRIES);
        assert!(
            wasm_growth_bytes <= MAX_THRASH_LINEAR_MEMORY_GROWTH_BYTES,
            "Wasm linear memory grew by {wasm_growth_bytes} B across {TEST2_THRASH_SWEEPS} full eviction sweeps (limit {MAX_THRASH_LINEAR_MEMORY_GROWTH_BYTES} B = {MAX_THRASH_LINEAR_MEMORY_GROWTH_PAGES} pages)"
        );
        #[cfg(target_arch = "wasm32")]
        {
            assert!(wasm_bytes_after_warmup > 0);
            assert!(wasm_bytes_after_sweeps < WASM32_MAX_BUNDLE_CACHE_BYTES);
            assert!(wasm_bytes_after_sweeps < WASM32_ADDRESS_SPACE_CEILING_BYTES);
        }

        log_browser_line(&format!(
            "[L185.C Test 2] sweeps={TEST2_THRASH_SWEEPS} stats=(hits={final_hits}, misses={final_misses}, resident={final_resident}/{TEST2_BOUNDED_CACHE_ENTRIES}) slot_bytes={slot_bytes} wasm_mem_warmup_bytes={wasm_bytes_after_warmup} wasm_mem_after_bytes={wasm_bytes_after_sweeps} wasm_growth_bytes={wasm_growth_bytes}"
        ));

        drop(io_pool);
        drop(store);
        mux.close_unlocked_files()
            .expect("close Test 2 unlocked OPFS files");
        opfs_handle::remove_opfs_file(TEST2_OPFS_FILE)
            .await
            .expect("cleanup Test 2 OPFS file");
    })
}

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
#[wasm_bindgen_test::wasm_bindgen_test(async)]
fn l185c_wasm_default_activation_and_multi_turn_warm_hits_climb() -> LocalBoxFuture<'static, ()> {
    run_test1_default_activation_and_warm_hits_climb()
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test(async)]
fn l185c_wasm_bounded_lru_slot_recycling_and_linear_memory_ceiling() -> LocalBoxFuture<'static, ()>
{
    run_test2_bounded_lru_recycling_and_wasm_memory_ceiling()
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn l185c_host_activation_warm_hits_and_bounded_lru_recycling() {
    block_on_local(Box::pin(async {
        run_test1_default_activation_and_warm_hits_climb().await;
        run_test2_bounded_lru_recycling_and_wasm_memory_ceiling().await;
    }));
}
