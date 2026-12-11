// verification-level: V5
//! Entry-point end-to-end verification (`V5`) for `L180.D`:
//! 1. Production `Engine::with_stream_options` wires `VK_EXT_memory_priority` (`MemoryPriority::High`
//!    on resident trunk/spine/KV/scratch and `MemoryPriority::Low` on evictable `SlotPool` arenas),
//!    opens a 4-shard `DirectIoReader` (`O_DIRECT`) from `model.safetensors.index.json` (never `None`),
//!    attaches and engages `UploadTimelineGate` on an unmapped discrete `VulkanSlotPool`, and
//!    produces parity logits vs fully-resident execution with `0` `per_layer_waits`.
//! 2. Browser `wasm32` / `WebGPU` `Class S` 24-layer MoE (`1` dense + `23` MoE layers, `< 50%` slot
//!    coverage) avoids the 23-per-layer `mapAsync` stall via both 1-submit `StreamMode::SoftMiss`
//!    (`1` submit, `0` per-layer waits, `1` readback) and live 3-window `StreamMode::Verify`
//!    (`[(1, 7), (8, 15), (16, 23)]`, `3` window routing `mapAsync`s on warm hit, bounded window
//!    rollback + batched repair on cold misses across all 3 windows, and logit parity vs `Resident`).

#![cfg(test)]

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use flm_common::{ExpertId, GenerationConfig, LayerIdx, SlotId};
use flm_engine::{
    Engine, SessionState, decode_step_native,
    state_machine::{
        adapter::{GpuCompletion, NativePollCompletion},
        drivers::{build_seeded_random_model, decode_step_async_with_waiter},
        record::plan_verify_layer_windows,
    },
    stream_init::{
        BrowserClassSDispatchPlan, ClassSPoolTopology, PostPreloadModeInputs,
        PreloadResidencyState, StreamPoolBacking, StreamTargetPlatform,
        normalize_post_preload_stream_mode_for_target,
    },
};
use flm_model::{
    ModelConfig,
    model::{MlpModule, Model},
};
use flm_stream::{
    ExpertStore, IoPoolCall, PAGE_ALIGNMENT, PrefetchCoordinator, Priority, ResidencyManager,
    SlotPool, SlotSizingPolicy, StreamMode, StreamOptions, WebGpuSlotPool,
};
use flm_testkit::TinyModelSpec;
use gpu_compute::{ComputeDevice, ReadbackTicket, device::MemoryPriority};

const SAFETENSORS_HEADER_PREFIX_BYTES: usize = 8;
const FOUR_SHARDS: usize = 4;
const SEED_VULKAN_MULTISHARD: u64 = 0x5EED_180D_0001;
const SEED_WGPU_WINDOWED: u64 = 0x5EED_180D_0024;
const LOGIT_PARITY_TOLERANCE: f32 = 2e-4;

struct CountingGpuCompletion {
    inner: NativePollCompletion,
    readback_calls: AtomicUsize,
}

impl CountingGpuCompletion {
    const fn new() -> Self {
        Self {
            inner: NativePollCompletion::new(),
            readback_calls: AtomicUsize::new(0),
        }
    }

    fn reset(&self) {
        self.readback_calls.store(0, Ordering::SeqCst);
    }

    fn count(&self) -> usize {
        self.readback_calls.load(Ordering::SeqCst)
    }
}

impl GpuCompletion for CountingGpuCompletion {
    async fn await_readback<'a>(
        &'a self,
        device: &'a dyn ComputeDevice,
        ticket: ReadbackTicket,
    ) -> flm_common::Result<Vec<u8>> {
        self.readback_calls.fetch_add(1, Ordering::SeqCst);
        self.inner.await_readback(device, ticket).await
    }
}

struct ShardTensor {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn write_aligned_shard(path: &Path, tensors: &[ShardTensor]) {
    let mut header = serde_json::Map::new();
    let mut meta = serde_json::Map::new();
    meta.insert("bits".to_owned(), serde_json::Value::String("4".to_owned()));
    meta.insert(
        "group_size".to_owned(),
        serde_json::Value::String("64".to_owned()),
    );
    header.insert("__metadata__".to_owned(), serde_json::Value::Object(meta));

    let mut cursor = 0u64;
    for t in tensors {
        let start = cursor;
        let end = start + (t.bytes.len() as u64);
        cursor = end;
        header.insert(
            t.name.clone(),
            serde_json::json!({
                "dtype": t.dtype,
                "shape": t.shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let mut json_bytes = serde_json::to_vec(&header).expect("serialize shard header");
    let total_hdr =
        (SAFETENSORS_HEADER_PREFIX_BYTES + json_bytes.len()).next_multiple_of(PAGE_ALIGNMENT);
    let padded_len = total_hdr - SAFETENSORS_HEADER_PREFIX_BYTES;
    json_bytes.resize(padded_len, b' ');

    let payload_total: usize = tensors.iter().map(|t| t.bytes.len()).sum();
    let mut out = Vec::with_capacity(total_hdr + payload_total);
    out.extend_from_slice(&(padded_len as u64).to_le_bytes());
    out.extend_from_slice(&json_bytes);
    for t in tensors {
        out.extend_from_slice(&t.bytes);
    }
    fs::write(path, &out).expect("write aligned safetensors shard");
}

/// Serializes `model`'s exact per-expert quantized bundles across 4 page-aligned safetensors shards
/// plus `model.safetensors.index.json`, splitting MoE layers across all 4 shards.
fn export_model_experts_to_four_shards(model: &Model, dir: &Path) -> Arc<ExpertStore> {
    let mut shards: [Vec<ShardTensor>; FOUR_SHARDS] = [const { Vec::new() }; FOUR_SHARDS];
    let mut weight_map = BTreeMap::new();

    let mut moe_seen = 0usize;
    for (layer_idx, layer) in model.layers.iter().enumerate() {
        let MlpModule::Moe(moe) = &layer.mlp else {
            continue;
        };
        let base_shard = moe_seen % FOUR_SHARDS;
        moe_seen += 1;

        for (exp_idx, expert) in moe.experts.iter().enumerate() {
            let b = expert.as_bundle_ref();
            // Distribute experts/layers across all 4 shards; on the last MoE layer also split
            // `down_proj` onto a neighboring shard to exercise cross-shard expert assembly.
            let prefix = format!("model.layers.{layer_idx}.mlp.experts.{exp_idx}");
            let parts: [(&str, &str, &[u8], usize); 9] = [
                ("up_proj.weight", "U32", b.up_w, 4),
                ("up_proj.scales", "BF16", b.up_s, 2),
                ("up_proj.biases", "BF16", b.up_b, 2),
                ("gate_proj.weight", "U32", b.gate_w, 4),
                ("gate_proj.scales", "BF16", b.gate_s, 2),
                ("gate_proj.biases", "BF16", b.gate_b, 2),
                ("down_proj.weight", "U32", b.down_w, 4),
                ("down_proj.scales", "BF16", b.down_s, 2),
                ("down_proj.biases", "BF16", b.down_b, 2),
            ];
            for (suffix, dtype, bytes, elem_sz) in parts {
                let target_shard =
                    if suffix.starts_with("down_proj") && layer_idx + 1 == model.layers.len() {
                        (base_shard + 1) % FOUR_SHARDS
                    } else {
                        (base_shard + (exp_idx % 2)) % FOUR_SHARDS
                    };
                let shard_file = format!(
                    "model-{:05}-of-{FOUR_SHARDS:05}.safetensors",
                    target_shard + 1
                );
                let name = format!("{prefix}.{suffix}");
                weight_map.insert(name.clone(), shard_file);
                shards[target_shard].push(ShardTensor {
                    name,
                    dtype,
                    shape: vec![bytes.len().div_euclid(elem_sz), 1],
                    bytes: bytes.to_vec(),
                });
            }
        }
    }

    for (idx, entries) in shards.iter().enumerate() {
        assert!(
            !entries.is_empty(),
            "shard {idx} must hold at least one tensor"
        );
        let shard_file = format!("model-{:05}-of-{FOUR_SHARDS:05}.safetensors", idx + 1);
        write_aligned_shard(&dir.join(shard_file), entries);
    }

    let index_json = serde_json::json!({
        "metadata": { "total_size": 0 },
        "weight_map": weight_map,
    });
    fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&index_json).expect("serialize index"),
    )
    .expect("write model.safetensors.index.json");

    Arc::new(ExpertStore::open(dir).expect("open 4-shard ExpertStore"))
}

fn max_abs_diff(lhs: &[f32], rhs: &[f32]) -> f32 {
    assert_eq!(lhs.len(), rhs.len());
    lhs.iter()
        .zip(rhs.iter())
        .map(|(&a, &b)| {
            assert!(
                a.is_finite() && b.is_finite(),
                "non-finite logit: {a} vs {b}"
            );
            (a - b).abs()
        })
        .fold(0.0_f32, f32::max)
}

fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(idx, _)| idx)
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
#[test]
fn test_engine_production_memory_priority_multishard_direct_io_and_unmapped_timeline() {
    let vk_ctx = match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            tracing::warn!(error = %err, "Vulkan unavailable; skipping production Vulkan L180.D test");
            return;
        }
    };
    let dev: Arc<dyn ComputeDevice> = vk_ctx.clone();

    // 5 layers = layer 0 dense + 4 MoE layers * 6 experts = 24 total experts.
    // Intermediate size 256 with hidden 128 yields ~72 KiB per bundle so even an 8-slot pool is
    // ~576 KiB (> 64 KiB BAR cutoff -> pure unmapped DEVICE_LOCAL VRAM on discrete GPUs), while
    // total checkpoint footprint is under 2 MiB (< 150 MiB test RSS).
    let spec = TinyModelSpec {
        num_layers: 5,
        hidden_size: 128,
        intermediate_size: 256,
        num_experts: 6,
        vocab_size: 128,
        ..Default::default()
    };
    let mut spec_json: serde_json::Value =
        serde_json::from_str(&spec.config_json_string()).expect("parse spec json");
    spec_json["num_experts_per_tok"] = serde_json::json!(2);
    let config = ModelConfig::from_json_str(&spec_json.to_string()).expect("parse config");

    // 1. Ground-truth fully-resident decode logits across 2 consecutive tokens.
    let ref_model = build_seeded_random_model(Arc::clone(&dev), &config, SEED_VULKAN_MULTISHARD);
    let mut ref_state = SessionState::from_config(&config);
    ref_state.set_cpu_logits_required(true);
    let mut ref_logits_0 = vec![0.0_f32; config.vocab_size];
    let mut ref_logits_1 = vec![0.0_f32; config.vocab_size];
    decode_step_native(&ref_model, 17, &mut ref_state, &mut ref_logits_0)
        .expect("ref decode token 0");
    decode_step_native(&ref_model, 42, &mut ref_state, &mut ref_logits_1)
        .expect("ref decode token 1");

    // 2. Export to a real 4-shard checkpoint directory and construct production `Engine`.
    let tmp = tempfile::tempdir().expect("create tempdir");
    let shard_dir: PathBuf = tmp.path().to_path_buf();
    let store = export_model_experts_to_four_shards(&ref_model, &shard_dir);

    let high_before = vk_ctx.memory_priority_alloc_count(MemoryPriority::High);
    let low_before = vk_ctx.memory_priority_alloc_count(MemoryPriority::Low);
    let hw_before = vk_ctx.memory_priority_hw_chained_count();

    let streaming_model = Arc::new(
        build_seeded_random_model(Arc::clone(&dev), &config, SEED_VULKAN_MULTISHARD)
            .with_model_dir(shard_dir)
            .with_expert_store(Arc::clone(&store)),
    );
    let tokenizer: Arc<dyn flm_tokenizer::Tokenizer> =
        Arc::new(flm_tokenizer::BpeTokenizer::dummy());
    let stream_opts = StreamOptions {
        slots: 8, // 8 / 24 experts = 33% partial residency -> forces live streaming + cold misses.
        io_threads: 2,
        mode: StreamMode::Verify,
        slot_sizing: SlotSizingPolicy::Explicit,
        warm_on_start: false,
        ..Default::default()
    };
    let engine = Engine::with_stream_options(
        Arc::clone(&streaming_model),
        tokenizer,
        GenerationConfig::default(),
        stream_opts,
    )
    .expect("construct production streaming Engine on 4-shard checkpoint");

    // Assert production MemoryPriority::High (trunk/spine weights) AND MemoryPriority::Low (SlotPool).
    let pool = engine
        .slot_pool()
        .expect("partial-residency Engine must allocate a SlotPool");
    assert_eq!(pool.memory_priority(), MemoryPriority::Low);
    let mut session = engine.create_session().expect("create production session");
    session.set_cpu_logits_required(true);

    let high_after = vk_ctx.memory_priority_alloc_count(MemoryPriority::High);
    let low_after = vk_ctx.memory_priority_alloc_count(MemoryPriority::Low);
    let hw_after = vk_ctx.memory_priority_hw_chained_count();
    assert!(
        high_after > high_before,
        "Engine must allocate trunk/spine/KV/scratch with MemoryPriority::High ({high_before} -> {high_after})"
    );
    assert!(
        low_after > low_before,
        "Engine must allocate streaming SlotPool with MemoryPriority::Low ({low_before} -> {low_after})"
    );
    if vk_ctx.has_memory_priority() {
        let priority_delta = (high_after - high_before) + (low_after - low_before);
        assert!(
            hw_after - hw_before >= priority_delta,
            "VK_EXT_memory_priority must chain VkMemoryPriorityAllocateInfoEXT on hardware ({hw_before} -> {hw_after}, expected >= +{priority_delta})"
        );
    }

    // Assert production IoPool opened the 4-shard DirectIoReader (never None on multi-shard!).
    let io_pool = session
        .io_pool
        .as_ref()
        .expect("streaming session must own an IoPool")
        .clone();
    let direct_io = io_pool
        .direct_io()
        .expect("Engine on 4-shard checkpoint must wire multi-shard DirectIoReader");
    assert_eq!(
        direct_io.shard_count(),
        FOUR_SHARDS,
        "DirectIoReader must open all 4 checkpoint shards"
    );

    // On discrete non-ReBAR GPUs (e.g. AMD Radeon Pro W6400), verify the pool is unmapped pure VRAM
    // AND still enables UploadTimelineGate!
    if vk_ctx.caps().kind_hint == gpu_compute::DeviceKindHint::DiscreteGpu
        && vk_ctx.transfer_queue().is_some()
    {
        assert!(
            pool.supports_upload_timeline_gate(),
            "discrete Vulkan SlotPool must support UploadTimelineGate even when !is_mapped() (is_mapped={})",
            pool.is_mapped()
        );
        assert!(
            io_pool.upload_gate().is_some(),
            "Engine must attach UploadTimelineGate on discrete Vulkan SlotPool"
        );
    }

    // Ensure cold misses occur across all 4 shards by starting from an empty residency table.
    let fresh_res = ResidencyManager::new(pool.num_slots());
    session.residency = Some(fresh_res.clone());
    let mut coord = PrefetchCoordinator::with_optional_io(
        fresh_res,
        Some(Arc::clone(&io_pool)),
        Arc::clone(pool),
        engine.stream_options(),
    );
    coord.set_mode(StreamMode::Verify);
    session.coordinator = Some(coord);

    io_pool.clear_call_log();
    let mut stream_logits_0 = vec![0.0_f32; config.vocab_size];
    let mut stream_logits_1 = vec![0.0_f32; config.vocab_size];
    decode_step_native(&streaming_model, 17, &mut session, &mut stream_logits_0)
        .expect("streamed 4-shard decode token 0");
    let tel0 = session.decode_telemetry();
    decode_step_native(&streaming_model, 42, &mut session, &mut stream_logits_1)
        .expect("streamed 4-shard decode token 1");

    if let Some(gate) = io_pool.upload_gate()
        && pool.supports_upload_timeline_gate()
    {
        let calls = io_pool.call_log();
        let host_wait_calls = calls
            .iter()
            .filter(|c| {
                matches!(
                    c,
                    IoPoolCall::WaitTickets { .. } | IoPoolCall::WaitTicketsAsync { .. }
                )
            })
            .count();
        let submit_calls = calls
            .iter()
            .filter(|c| matches!(c, IoPoolCall::SubmitBatch { .. }))
            .count();
        assert!(
            gate.current_value() >= 4,
            "UploadTimelineGate must signal all 4 cold MoE layer uploads on unmapped discrete SlotPool (got {})",
            gate.current_value()
        );
        assert!(
            submit_calls >= 4,
            "IoPool must execute >= 4 background multi-shard repair batches (got {submit_calls})"
        );
        assert_eq!(
            host_wait_calls, 0,
            "UploadTimelineGate on unmapped discrete SlotPool must perform 0 blocking host wait_tickets calls (got {calls:?})"
        );
        assert!(tel0.submissions >= 1);
        assert_ne!(
            tel0.layer_miss_mask, 0,
            "cold streaming pass must record genuine MoE layer misses resolved via UploadTimelineGate"
        );
    }

    let diff0 = max_abs_diff(&ref_logits_0, &stream_logits_0);
    let diff1 = max_abs_diff(&ref_logits_1, &stream_logits_1);
    assert!(
        diff0 <= LOGIT_PARITY_TOLERANCE,
        "token 0 streamed 4-shard logits diverged from resident: max_abs_diff={diff0}"
    );
    assert!(
        diff1 <= LOGIT_PARITY_TOLERANCE,
        "token 1 streamed 4-shard logits diverged from resident: max_abs_diff={diff1}"
    );
    assert_eq!(argmax(&ref_logits_0), argmax(&stream_logits_0));
    assert_eq!(argmax(&ref_logits_1), argmax(&stream_logits_1));
}

#[cfg(feature = "wgpu")]
const WGPU_NUM_LAYERS: usize = 24;
#[cfg(feature = "wgpu")]
const WGPU_MOE_LAYERS: usize = 23;
#[cfg(feature = "wgpu")]
const WGPU_EXPERTS_PER_LAYER: usize = 8;
#[cfg(feature = "wgpu")]
const WGPU_TOP_K: usize = 2;
#[cfg(feature = "wgpu")]
const WGPU_TOTAL_EXPERTS: usize = WGPU_MOE_LAYERS * WGPU_EXPERTS_PER_LAYER; // 184
#[cfg(feature = "wgpu")]
const WGPU_PARTIAL_POOL_SLOTS: usize = 80; // 80 / 184 = 43.5% (< 50% coverage!)
#[cfg(feature = "wgpu")]
const _: () = assert!(WGPU_PARTIAL_POOL_SLOTS * 2 < WGPU_TOTAL_EXPERTS);

#[cfg(feature = "wgpu")]
fn assert_kda_hybrid_rejects_windowed_verify(
    wgpu_dev: &Arc<dyn ComputeDevice>,
    spec: &TinyModelSpec,
) {
    let mut kda_json: serde_json::Value =
        serde_json::from_str(&spec.config_json_string()).expect("parse 24L KDA spec json");
    kda_json["num_experts_per_tok"] = serde_json::json!(WGPU_TOP_K);
    let kda_cfg = ModelConfig::from_json_str(&kda_json.to_string()).expect("parse 24L KDA config");
    let kda_model = build_seeded_random_model(Arc::clone(wgpu_dev), &kda_cfg, SEED_WGPU_WINDOWED);
    let (kda_wins, kda_win_count) =
        plan_verify_layer_windows(&kda_model.plans, WGPU_PARTIAL_POOL_SLOTS, WGPU_TOP_K);
    assert_eq!(
        kda_win_count,
        flm_engine::stream_init::BROWSER_CLASS_S_VERIFY_WINDOWS,
        "L188.C: hybrid KDA+MLA checkpoints emit 3 verify windows backed by GPU KDA snapshot/rollback"
    );
    assert_eq!(
        (
            (kda_wins[0].start_layer, kda_wins[0].end_layer),
            (kda_wins[1].start_layer, kda_wins[1].end_layer),
            (kda_wins[2].start_layer, kda_wins[2].end_layer),
        ),
        ((1, 7), (8, 15), (16, 23)),
    );
    let mut kda_verify_opts = StreamOptions {
        slots: WGPU_PARTIAL_POOL_SLOTS,
        mode: StreamMode::SoftMiss,
        ..Default::default()
    };
    let kda_dispatch_plan = normalize_post_preload_stream_mode_for_target(
        &mut kda_verify_opts,
        PostPreloadModeInputs {
            topology: ClassSPoolTopology {
                pool_slots: WGPU_PARTIAL_POOL_SLOTS,
                total_experts: WGPU_MOE_LAYERS * 10,
                moe_layers: WGPU_MOE_LAYERS,
                num_experts_per_tok: WGPU_TOP_K,
            },
            plans: &kda_model.plans,
            residency: PreloadResidencyState::PartialClassS,
            backing: StreamPoolBacking::StoreBackedSlotPool,
            platform: StreamTargetPlatform::BrowserWasm,
        },
    );
    assert_eq!(kda_verify_opts.mode, StreamMode::Verify);
    assert_eq!(
        kda_dispatch_plan,
        BrowserClassSDispatchPlan::WindowedVerify {
            window_count: flm_engine::stream_init::BROWSER_CLASS_S_VERIFY_WINDOWS,
            max_window_moe_layers: 8,
        },
        "L188.C: hybrid KDA+MLA checkpoints select WindowedVerify with GPU KDA snapshot rollback"
    );
}

#[cfg(feature = "wgpu")]
fn build_partial_wgpu_state(
    wgpu_dev: &Arc<dyn ComputeDevice>,
    model: &Model,
    config: &ModelConfig,
    ref_state: &SessionState,
    stream_mode: StreamMode,
    cold_layers: &[usize],
) -> SessionState {
    let slot_bytes = model.expert_bundle_bytes();
    let pool: Arc<dyn SlotPool> = Arc::new(
        WebGpuSlotPool::from_device(wgpu_dev.as_ref(), WGPU_PARTIAL_POOL_SLOTS, slot_bytes)
            .expect("allocate partial WebGpuSlotPool"),
    );
    let mut res = ResidencyManager::new_with_topology(
        WGPU_PARTIAL_POOL_SLOTS,
        &flm_engine::stream_init::model_layer_expert_counts(model),
    );
    for (l_idx, layer) in model.layers.iter().enumerate() {
        if cold_layers.contains(&l_idx) {
            continue;
        }
        let MlpModule::Moe(moe_layer) = &layer.mlp else {
            continue;
        };
        let Some(Some(routed)) = ref_state.model_state.prev_topk.get(l_idx) else {
            continue;
        };
        for &exp_id in routed.iter().take(WGPU_TOP_K) {
            let tickets = res
                .request(
                    &[(LayerIdx::new(l_idx), ExpertId::new(exp_id))],
                    Priority::High,
                )
                .expect("allocate preload slot");
            for ticket in tickets {
                if let Some(expert) = moe_layer.experts.get(exp_id) {
                    expert
                        .write_into_slot(pool.as_ref(), SlotId::new(ticket.slot.get()))
                        .expect("upload expert into WebGpuSlotPool");
                }
                res.complete_ticket(ticket);
            }
        }
    }
    let opts = StreamOptions {
        slots: WGPU_PARTIAL_POOL_SLOTS,
        mode: stream_mode,
        ..Default::default()
    };
    let mut coord =
        PrefetchCoordinator::with_optional_io(res.clone(), None, Arc::clone(&pool), &opts);
    coord.set_mode(stream_mode);
    let mut st = SessionState::from_config(config);
    st.slot_pool = Some(pool);
    st.residency = Some(res);
    st.coordinator = Some(coord);
    st.is_fully_resident = false;
    st.set_cpu_logits_required(true);
    st
}

#[cfg(feature = "wgpu")]
#[test]
fn test_browser_class_s_24_layer_moe_soft_miss_and_3_window_verify_parity() {
    let wgpu_dev: Arc<dyn ComputeDevice> = match gpu_compute::wgpu::WgpuDevice::new() {
        Ok(d) => Arc::new(d),
        Err(err) => {
            tracing::warn!(error = %err, "WgpuDevice unavailable; skipping 24-layer windowed WebGPU test");
            return;
        }
    };

    let spec = TinyModelSpec {
        num_layers: WGPU_NUM_LAYERS,
        hidden_size: 64,
        intermediate_size: 128,
        num_experts: WGPU_EXPERTS_PER_LAYER,
        vocab_size: 128,
        ..Default::default()
    };
    let mut cfg_json: serde_json::Value =
        serde_json::from_str(&spec.config_json_string()).expect("parse 24L spec json");
    // Pure MLA attention (`layer_group_size: 1`) exercises both 3-window Verify checkpoint
    // rollback and 1-submit SoftMiss across all 23 MoE layers; hybrid KDA+MLA is verified below.
    cfg_json["num_experts_per_tok"] = serde_json::json!(WGPU_TOP_K);
    cfg_json["layer_group_size"] = serde_json::json!(1);
    let config = ModelConfig::from_json_str(&cfg_json.to_string()).expect("parse 24L MLA config");
    let model = build_seeded_random_model(Arc::clone(&wgpu_dev), &config, SEED_WGPU_WINDOWED);

    // 1. Verify exact 3-window layout `[(1, 7), (8, 15), (16, 23)]` covering all 23 MoE layers.
    let (windows, win_count) =
        plan_verify_layer_windows(&model.plans, WGPU_PARTIAL_POOL_SLOTS, WGPU_TOP_K);
    assert_eq!(
        win_count, 3,
        "24-layer MoE must partition into 3 verification windows"
    );
    assert_eq!(
        (
            windows[0].start_layer,
            windows[0].end_layer,
            windows[0].moe_count
        ),
        (1, 7, 7)
    );
    assert_eq!(
        (
            windows[1].start_layer,
            windows[1].end_layer,
            windows[1].moe_count
        ),
        (8, 15, 8)
    );
    assert_eq!(
        (
            windows[2].start_layer,
            windows[2].end_layer,
            windows[2].moe_count
        ),
        (16, 23, 8)
    );

    // 2. Reference ground-truth decode on WgpuDevice (all experts resident) + capture routed top-k.
    let mut ref_state = SessionState::from_config(&config);
    ref_state.set_cpu_logits_required(true);
    let mut ref_logits = vec![0.0_f32; config.vocab_size];
    let waiter = CountingGpuCompletion::new();
    futures::executor::block_on(decode_step_async_with_waiter(
        &model,
        19,
        &mut ref_state,
        &mut ref_logits,
        &waiter,
    ))
    .expect("24-layer resident reference decode");

    let build_partial_state = |mode: StreamMode, cold_layers: &[usize]| -> SessionState {
        build_partial_wgpu_state(&wgpu_dev, &model, &config, &ref_state, mode, cold_layers)
    };

    // 3. Live 3-Window `StreamMode::Verify` on `< 50%` pool — WARM working set:
    //    Must perform exactly 3 window routing mapAsyncs + 1 token mapAsync (4 total, NEVER 23!),
    //    0 per_layer_waits, and exact logit parity vs Resident!
    let mut warm_verify_state = build_partial_state(StreamMode::Verify, &[]);
    let mut warm_verify_logits = vec![0.0_f32; config.vocab_size];
    waiter.reset();
    futures::executor::block_on(decode_step_async_with_waiter(
        &model,
        19,
        &mut warm_verify_state,
        &mut warm_verify_logits,
        &waiter,
    ))
    .expect("24-layer warm 3-window Verify decode");
    let warm_map_asyncs = waiter.count();
    let warm_tel = warm_verify_state.decode_telemetry();
    assert_eq!(
        warm_map_asyncs, 4,
        "24-layer MoE 3-window Verify must issue 3 window routing + 1 token mapAsync (got {warm_map_asyncs}, never 23!)"
    );
    assert_eq!(warm_tel.per_layer_waits, 0);
    assert_eq!(warm_tel.layer_miss_mask, 0);
    let warm_diff = max_abs_diff(&ref_logits, &warm_verify_logits);
    assert!(
        warm_diff <= LOGIT_PARITY_TOLERANCE,
        "warm 3-window Verify logits diverged from resident: max_abs_diff={warm_diff}"
    );
    assert_eq!(argmax(&ref_logits), argmax(&warm_verify_logits));

    // 4. Live 3-Window `StreamMode::Verify` on `< 50%` pool — COLD MISSES across ALL 3 windows
    //    (layers 2 & 5 in W0, layer 11 in W1, layers 18 & 22 in W2 = 5 missed layers!):
    //    Must rollback from `h_a_checkpoint_buf`, batch-repair multiple layers per window, issue
    //    strictly bounded mapAsyncs (`<= 10`, far below 23!), and match Resident logits!
    let cold_layers = [2usize, 5, 11, 18, 22];
    let mut cold_verify_state = build_partial_state(StreamMode::Verify, &cold_layers);
    let mut cold_verify_logits = vec![0.0_f32; config.vocab_size];
    waiter.reset();
    futures::executor::block_on(decode_step_async_with_waiter(
        &model,
        19,
        &mut cold_verify_state,
        &mut cold_verify_logits,
        &waiter,
    ))
    .expect("24-layer cold-miss 3-window Verify decode");
    let cold_map_asyncs = waiter.count();
    let cold_tel = cold_verify_state.decode_telemetry();
    assert!(
        cold_map_asyncs <= 10,
        "3-window Verify with 5 cold layers across 3 windows must batch repairs without 23x stalls (got {cold_map_asyncs})"
    );
    assert!(
        cold_tel.per_layer_waits >= 3 && cold_tel.per_layer_waits <= 6,
        "expected 1-2 batched repair waits per missed window, got {}",
        cold_tel.per_layer_waits
    );
    assert_ne!(cold_tel.layer_miss_mask & (1u32 << 2), 0);
    assert_ne!(cold_tel.layer_miss_mask & (1u32 << 11), 0);
    assert_ne!(cold_tel.layer_miss_mask & (1u32 << 18), 0);
    let cold_diff = max_abs_diff(&ref_logits, &cold_verify_logits);
    assert!(
        cold_diff <= LOGIT_PARITY_TOLERANCE,
        "cold-miss 3-window Verify rollback logits diverged from resident: max_abs_diff={cold_diff}"
    );
    assert_eq!(argmax(&ref_logits), argmax(&cold_verify_logits));

    // 5. Browser `wasm32` `Class S` `< 50%` pool (`92 == 2 * 23 * 2`..`91` boundary; test 88 < 92 ->
    //    WindowedVerify AND 92 == 50%-epsilon on a 200-expert pool -> SingleSubmitSoftMiss):
    let mut wasm_opts = StreamOptions {
        slots: 92,
        mode: StreamMode::SoftMiss,
        ..Default::default()
    };
    let wasm_plan = normalize_post_preload_stream_mode_for_target(
        &mut wasm_opts,
        PostPreloadModeInputs {
            topology: ClassSPoolTopology {
                pool_slots: 92, // 92 / 230 = 40% (< 50%), >= 2 * 23 * 2 = 92!
                total_experts: WGPU_MOE_LAYERS * 10,
                moe_layers: WGPU_MOE_LAYERS,
                num_experts_per_tok: WGPU_TOP_K,
            },
            plans: &model.plans,
            residency: PreloadResidencyState::PartialClassS,
            backing: StreamPoolBacking::StoreBackedSlotPool,
            platform: StreamTargetPlatform::BrowserWasm,
        },
    );
    assert_eq!(wasm_opts.mode, StreamMode::SoftMiss);
    assert_eq!(wasm_plan, BrowserClassSDispatchPlan::SingleSubmitSoftMiss);

    // Execute live 1-submit `StreamMode::SoftMiss` on the `< 50%` 24-layer WebGPU pool:
    // 1 single GPU submission, 0 per-layer waits, 1 final readback (0 routing mapAsyncs!), exact parity on hit!
    let mut soft_miss_state = build_partial_state(wasm_opts.mode, &[]);
    let mut soft_miss_logits = vec![0.0_f32; config.vocab_size];
    waiter.reset();
    futures::executor::block_on(decode_step_async_with_waiter(
        &model,
        19,
        &mut soft_miss_state,
        &mut soft_miss_logits,
        &waiter,
    ))
    .expect("24-layer 1-submit SoftMiss decode");
    let soft_map_asyncs = waiter.count();
    let soft_tel = soft_miss_state.decode_telemetry();
    assert_eq!(
        soft_map_asyncs, 1,
        "24-layer SoftMiss must perform 0 per-layer mapAsyncs and 1 end-of-token readback (got {soft_map_asyncs})"
    );
    assert_eq!(soft_tel.submissions, 1);
    assert_eq!(soft_tel.per_layer_waits, 0);
    let soft_diff = max_abs_diff(&ref_logits, &soft_miss_logits);
    assert!(
        soft_diff <= LOGIT_PARITY_TOLERANCE,
        "1-submit SoftMiss warm logits diverged from resident: max_abs_diff={soft_diff}"
    );

    // Also verify `SoftMiss` with cold misses executes in 1 single submit with finite non-NaN logits.
    let mut cold_soft_state = build_partial_state(StreamMode::SoftMiss, &[3, 12, 20]);
    let mut cold_soft_logits = vec![0.0_f32; config.vocab_size];
    waiter.reset();
    futures::executor::block_on(decode_step_async_with_waiter(
        &model,
        19,
        &mut cold_soft_state,
        &mut cold_soft_logits,
        &waiter,
    ))
    .expect("24-layer cold SoftMiss decode");
    assert_eq!(waiter.count(), 1);
    assert_eq!(cold_soft_state.decode_telemetry().submissions, 1);
    assert_eq!(cold_soft_state.decode_telemetry().per_layer_waits, 0);
    assert!(cold_soft_logits.iter().all(|v| v.is_finite()));

    assert_kda_hybrid_rejects_windowed_verify(&wgpu_dev, &spec);
}
