// verification-level: V5
//! V5 regression suite for `L184.B`:
//! 1. Native Vulkan (`AMD Radeon PRO W6400` + Mesa `Lavapipe`) `ModelGpuRuntimeCache` slot
//!    check-out/check-in, shared `GpuPrefillScratch`, memoized
//!    `compile_gather_qmm_small_m_slot_pool_packed_kernel`, `DecodeReplayCache`, and
//!    `UploadTimelineGate` under concurrent `RoundRobin { quantum_tokens: 4 }` interleaving with
//!    zero post-warmup pipeline compilations.
//! 2. 4 GiB discrete-VRAM (`AMD Radeon PRO W6400`, `3.98 GiB`) `MAX_STREAMING_PREFILL_CHUNK_TOKENS
//!    = 1024` streaming MoE prefill + greedy decode parity + zero OOM across real `models/edge0-8b`
//!    and `models/edge0-35b` (`FLM_TEST_REAL_WEIGHTS=1`).
//! 3. Linux ext4/NVMe `BulkLoadPageCacheBypass` + `DirectIoReader` (`O_DIRECT` vs `FallbackPread`
//!    + unpadded EOF tail) `pread_stats::record_weight_read` accounting.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    error::Error,
    io::Write,
    path::{Path, PathBuf},
    sync::Arc,
};

use flm_common::{
    DType, DeviceLimits, DeviceProfile, ExpertId, GenerationConfig, LayerIdx, MemoryArchitecture,
    MemoryPressure, MemoryProfile, Shape, SlotId,
    memory_budget::{FitPlan, FitStatus, FitTarget, PREFILL_CHUNK_MEDIUM_VRAM},
};
use flm_engine::{
    Engine, SamplingOptions, SessionState,
    decode::{
        decode_step,
        replay::{
            dispatches_recorded_last_step, reset_decode_replay_cache, set_decode_replay_enabled,
        },
    },
    prefill::{PrefillChunkSize, last_prefill_adaptive_chunk_sizes, prefill},
    warmup::warmup_engine,
};
use flm_model::{Model, ModelConfig, model::MlpModule};
use flm_safetensors::{
    BulkLoadPageCacheBypass, ByteSource, DeclaredTensor, FilePreadSource, SafeTensors,
    SafeTensorsWriter, pread_io_snapshot,
};
use flm_stream::{
    AlignedPageBuffer, DirectIoMode, DirectIoReader, ExpertStore, IoPool, IoPoolCall, NamingScheme,
    PAGE_ALIGNMENT, ResidencyManager, SlotPool, SlotSizingPolicy, StreamOptions,
    UploadTimelineGate, VulkanSlotPool,
};
use flm_testkit::TinyModelSpec;
use flm_tokenizer::BpeTokenizer;
use gpu_compute::{
    ComputeDevice, DeviceKindHint,
    device::{
        PipelineTrackingDevice, is_warmup_complete, pipeline_compiles_total,
        reset_pipeline_compiles_total, reset_warmup_complete,
    },
    vulkan::Context,
};

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

const KIB: u64 = 1024;
const MIB: u64 = 1024 * KIB;
const GIB: u64 = 1024 * MIB;

const SYNTH_LAYERS: usize = 4;
const SYNTH_EXPERTS: usize = 16;
const SYNTH_TOP_K: usize = 2;
const SYNTH_HIDDEN: usize = 64;
const SYNTH_INTER: usize = 128;
const SYNTH_GROUP_SIZE: usize = 64;
const SYNTH_VOCAB: usize = 256;
const SYNTH_SLOTS: usize = 36;
const SYNTH_PRELOAD_PER_LAYER: usize = 8;
const SYNTH_IO_THREADS: usize = 2;
const SYNTH_SEED: u64 = 0x5EED_184B_2026;
const QUANTUM_TOKENS: usize = 4;
const DECODE_QUANTA_COUNT: usize = 3;
const TOTAL_DECODE_TOKENS: usize = QUANTUM_TOKENS * DECODE_QUANTA_COUNT;
const PROMPT_AGENT_LEN: usize = 20;
const PROMPT_FAST_LANE_LEN: usize = 12;

const ALIGNED_TENSOR_BYTES: usize = 4 * PAGE_ALIGNMENT;
const UNPADDED_TAIL_BYTES: usize = 128;
const BULK_TEST_READ_BYTES: usize = 64 * 1024;

const ENV_TEST_REAL_WEIGHTS: &str = "FLM_TEST_REAL_WEIGHTS";
const ENV_EDGE0_8B_DIR: &str = "FLM_EDGE0_8B_DIR";
const ENV_EDGE0_35B_DIR: &str = "FLM_EDGE0_35B_DIR";
const ENV_VAL_ENABLED: &str = "1";
const MODELS_REL_ROOT: &str = "../../models";
const EDGE0_8B_SUBDIR: &str = "edge0-8b";
const EDGE0_35B_SUBDIR: &str = "edge0-35b";
const SAFETENSORS_SINGLE: &str = "model.safetensors";
const SAFETENSORS_INDEX: &str = "model.safetensors.index.json";
const W6400_VRAM_BUDGET_BYTES: u64 = 4_075 * MIB;
const RADV_BINDING_RANGE_BYTES: u64 = 2 * GIB;
const HOST_RAM_BYTES: u64 = 250 * GIB;
const STREAMING_CHUNK_TOKENS: usize = 1024;
const EXPECTED_ROOMY_CTX_FLOOR: usize = 8192;
const TARGET_STREAMING_PROMPT_TOKENS: usize = 1152;
const REAL_DECODE_STEPS: usize = 8;
const REAL_CONTEXT_PARAGRAPH: &str = "Mixture of Experts transformers route each token to a sparse subset of expert feed-forward networks while keeping shared attention and router projections resident in fast device memory. ";
const REAL_FINAL_QUESTION: &str =
    "\nQuestion: What is the capital of France? Answer in one short sentence.\nAnswer:";

fn ext4_temp_dir() -> Result<tempfile::TempDir, std::io::Error> {
    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/tmp");
    std::fs::create_dir_all(&base)?;
    tempfile::tempdir_in(base)
}

fn write_expert_store_file(model: &Model, path: &Path) -> TestResult<Arc<ExpertStore>> {
    struct TensorEntry<'a> {
        name: String,
        dtype: DType,
        rows: usize,
        bytes: &'a [u8],
    }

    let mut entries: Vec<TensorEntry<'_>> = Vec::new();
    for (layer_idx, layer) in model.layers.iter().enumerate() {
        let MlpModule::Moe(ref moe) = layer.mlp else {
            continue;
        };
        for (exp_idx, expert) in moe.experts.iter().enumerate() {
            let b = expert.as_bundle_ref();
            let pfx = format!("model.layers.{layer_idx}.mlp.experts.{exp_idx}");
            for (proj, w, s, bi) in [
                ("gate_proj", b.gate_w, b.gate_s, b.gate_b),
                ("up_proj", b.up_w, b.up_s, b.up_b),
                ("down_proj", b.down_w, b.down_s, b.down_b),
            ] {
                entries.push(TensorEntry {
                    name: format!("{pfx}.{proj}.weight"),
                    dtype: DType::U32,
                    rows: w.len().div_euclid(4),
                    bytes: w,
                });
                entries.push(TensorEntry {
                    name: format!("{pfx}.{proj}.scales"),
                    dtype: DType::BF16,
                    rows: s.len().div_euclid(2),
                    bytes: s,
                });
                entries.push(TensorEntry {
                    name: format!("{pfx}.{proj}.biases"),
                    dtype: DType::BF16,
                    rows: bi.len().div_euclid(2),
                    bytes: bi,
                });
            }
        }
    }

    let decls: Vec<DeclaredTensor> = entries
        .iter()
        .map(|entry| DeclaredTensor::new(&entry.name, entry.dtype, Shape::new(&[entry.rows, 1])?))
        .collect::<flm_common::Result<Vec<_>>>()?;

    let file = std::fs::File::create(path)?;
    let mut writer = SafeTensorsWriter::new(file, decls, BTreeMap::new())?;
    for entry in &entries {
        writer.write_tensor(&entry.name, entry.bytes)?;
    }
    let receipt = writer.finish()?;
    assert_eq!(receipt.tensor_offsets.len(), entries.len());

    let st = SafeTensors::open(path)?;
    Ok(Arc::new(ExpertStore::with_naming(
        Arc::new(st),
        NamingScheme::PerExpertLayers,
    )))
}

struct StreamingTestHarness {
    engine: Arc<Engine>,
    io_pool: Arc<IoPool>,
    gate: Arc<UploadTimelineGate>,
    tracking_ctx: Arc<dyn ComputeDevice>,
    _temp_dir: tempfile::TempDir,
}

fn build_streaming_moe_harness(preload_all_experts: bool) -> TestResult<StreamingTestHarness> {
    let temp_dir = ext4_temp_dir()?;
    let ckpt_path = temp_dir.path().join(SAFETENSORS_SINGLE);

    let vk_ctx = Arc::new(Context::new()?);
    let vk_for_dev: Arc<Context> = Arc::clone(&vk_ctx);
    let raw_ctx: Arc<dyn ComputeDevice> = vk_for_dev;
    let tracking_ctx: Arc<dyn ComputeDevice> = Arc::new(PipelineTrackingDevice::new(raw_ctx));

    let spec = TinyModelSpec {
        num_layers: SYNTH_LAYERS,
        num_experts: SYNTH_EXPERTS,
        hidden_size: SYNTH_HIDDEN,
        intermediate_size: SYNTH_INTER,
        group_size: SYNTH_GROUP_SIZE,
        vocab_size: SYNTH_VOCAB,
    };
    let mut config = ModelConfig::from_json_str(&spec.config_json_string())?;
    config.num_experts = SYNTH_EXPERTS;
    config.num_experts_per_tok = SYNTH_TOP_K;

    let mut model = flm_engine::state_machine::drivers::build_seeded_random_model(
        Arc::clone(&tracking_ctx),
        &config,
        SYNTH_SEED,
    );
    for layer in &mut model.layers {
        if let MlpModule::Moe(ref mut moe) = layer.mlp {
            moe.is_softmax_routing = true;
            moe.num_experts = SYNTH_EXPERTS;
            moe.top_k = SYNTH_TOP_K;
        }
    }
    let expert_store = write_expert_store_file(&model, &ckpt_path)?;
    model.expert_store = Some(Arc::clone(&expert_store));

    let total_slots = if preload_all_experts {
        SYNTH_LAYERS * SYNTH_EXPERTS
    } else {
        SYNTH_SLOTS
    };
    let stream_options = StreamOptions {
        slots: total_slots,
        slot_sizing: SlotSizingPolicy::Explicit,
        io_threads: SYNTH_IO_THREADS,
        warm_on_start: false,
        ..StreamOptions::default()
    };
    let mut engine = Engine::with_stream_options(
        Arc::new(model),
        Arc::new(BpeTokenizer::dummy()),
        GenerationConfig::default(),
        stream_options.clone(),
    )?;

    let slot_bytes = engine.model.expert_bundle_bytes();
    let pool: Arc<dyn SlotPool> = Arc::new(VulkanSlotPool::from_options_with_slot_size(
        tracking_ctx.as_ref(),
        &stream_options,
        slot_bytes,
    )?);
    let layer_counts = flm_engine::stream_init::model_layer_expert_counts(&engine.model);
    let mut residency = ResidencyManager::new_with_topology(pool.num_slots(), &layer_counts);
    residency.set_layer_partitions(pool.max_window_slots())?;
    let per_layer_preload = if preload_all_experts {
        SYNTH_EXPERTS
    } else {
        SYNTH_PRELOAD_PER_LAYER
    };
    for (layer_idx, layer) in engine.model.layers.iter().enumerate() {
        if let MlpModule::Moe(ref moe) = layer.mlp {
            let l_idx = LayerIdx::new(layer_idx);
            let base = residency
                .layer_partition(l_idx)
                .map_or(0, |p| p.base().get());
            for (exp_idx, expert) in moe.experts.iter().take(per_layer_preload).enumerate() {
                let slot = SlotId::new(base + exp_idx);
                let written = pool.write_slot_bundle(slot, &expert.as_bundle_ref())?;
                assert!(written > 0);
                residency.mark_resident(l_idx, ExpertId::new(exp_idx), slot);
            }
        }
    }

    let direct_reader = Arc::new(DirectIoReader::open(&ckpt_path)?);
    let timeline_sem = Arc::new(vk_ctx.timeline_semaphore(UploadTimelineGate::INITIAL_VALUE)?);
    let gate = Arc::new(UploadTimelineGate::new(timeline_sem));
    let io_pool = Arc::new(IoPool::with_direct_io(
        direct_reader,
        Arc::clone(&pool),
        SYNTH_IO_THREADS,
    ));
    io_pool.attach_upload_gate(Arc::clone(&gate));

    engine.slot_pool = Some(pool);
    engine.io_pool = Some(Arc::clone(&io_pool));
    engine.is_fully_resident = preload_all_experts;
    engine.shared_residency = Some(Arc::new(std::sync::RwLock::new(residency.clone())));
    engine.residency_template = Some(residency.clone());
    *engine.live_residency.lock().expect("live_residency") = Some(residency);

    Ok(StreamingTestHarness {
        engine: Arc::new(engine),
        io_pool,
        gate,
        tracking_ctx,
        _temp_dir: temp_dir,
    })
}

fn sample_greedy_token(session: &SessionState, logits: &mut [f32]) -> TestResult<u32> {
    let greedy = SamplingOptions::greedy();
    let tok = session.sample_token_step_with_workspace(
        logits,
        &session.token_history,
        &greedy,
        None,
        None,
    )?;
    Ok(tok)
}

fn run_isolated_trajectory(engine: &Engine, prompt: &[u32]) -> TestResult<Vec<u32>> {
    let mut session = engine.create_session()?;
    session.set_sampling_options(SamplingOptions::greedy());
    session.set_cpu_logits_required(false);
    let mut logits = vec![0.0_f32; engine.model.config.vocab_size];
    prefill(&engine.model, prompt, &mut session, None, &mut logits)?;
    let mut next_tok = sample_greedy_token(&session, &mut logits)?;
    session.token_history.push(next_tok);
    let mut out = Vec::with_capacity(TOTAL_DECODE_TOKENS);
    out.push(next_tok);
    for _ in 1..TOTAL_DECODE_TOKENS {
        decode_step(&engine.model, next_tok, &mut session, &mut logits)?;
        next_tok = sample_greedy_token(&session, &mut logits)?;
        session.token_history.push(next_tok);
        out.push(next_tok);
    }
    session.detach_device_state();
    Ok(out)
}

#[test]
fn test_l184b_vulkan_model_gpu_cache_shared_scratch_slot_pool_kernel_and_replay_zero_compiles()
-> TestResult {
    let _gpu_guard = flm_testkit::gpu::serial_guard();
    reset_warmup_complete();
    reset_pipeline_compiles_total();

    // Part A: Streamed cold-miss repair + ModelGpuRuntimeCache 2-slot check-out/check-in +
    // shared GpuPrefillScratch + memoized compile_gather_qmm_small_m_slot_pool_packed_kernel +
    // UploadTimelineGate under 4-token RoundRobin quanta with 0 post-warmup compiles.
    let streamed = build_streaming_moe_harness(false)?;
    warmup_engine(&streamed.engine)?;
    assert!(is_warmup_complete());
    let compiles_after_warmup = pipeline_compiles_total();
    assert!(compiles_after_warmup > 0);

    let prompt_agent: Vec<u32> = (0..PROMPT_AGENT_LEN)
        .map(|i| u32::try_from((i * 7 + 3) % SYNTH_VOCAB).expect("fits u32"))
        .collect();
    let prompt_fast: Vec<u32> = (0..PROMPT_FAST_LANE_LEN)
        .map(|i| u32::try_from((i * 11 + 5) % SYNTH_VOCAB).expect("fits u32"))
        .collect();

    let baseline_agent = run_isolated_trajectory(&streamed.engine, &prompt_agent)?;
    let baseline_fast = run_isolated_trajectory(&streamed.engine, &prompt_fast)?;

    let mut sess_agent = streamed.engine.create_session()?;
    sess_agent.set_sampling_options(SamplingOptions::greedy());
    sess_agent.set_cpu_logits_required(false);
    let gpu_slot_1 = Arc::clone(sess_agent.ensure_gpu_state(&streamed.engine.model)?);
    let slot_1_ptr = Arc::as_ptr(&gpu_slot_1) as usize;

    let mut logits_agent = vec![0.0_f32; SYNTH_VOCAB];
    prefill(
        &streamed.engine.model,
        &prompt_agent,
        &mut sess_agent,
        None,
        &mut logits_agent,
    )?;
    let mut tok_agent = sample_greedy_token(&sess_agent, &mut logits_agent)?;
    sess_agent.token_history.push(tok_agent);
    let mut interleaved_agent = vec![tok_agent];

    let mut sess_fast = streamed.engine.create_session()?;
    sess_fast.set_sampling_options(SamplingOptions::greedy());
    sess_fast.set_cpu_logits_required(false);
    let gpu_slot_2 = Arc::clone(sess_fast.ensure_gpu_state(&streamed.engine.model)?);
    let slot_2_ptr = Arc::as_ptr(&gpu_slot_2) as usize;
    assert_ne!(
        slot_1_ptr, slot_2_ptr,
        "concurrent hot sessions must check out distinct GpuDecodeState slots from ModelGpuRuntimeCache"
    );

    let alloc_before_fast_prefill = streamed
        .tracking_ctx
        .memory_usage()
        .ok_or("expected Vulkan memory_usage()")?
        .allocated_bytes;
    let mut logits_fast = vec![0.0_f32; SYNTH_VOCAB];
    prefill(
        &streamed.engine.model,
        &prompt_fast,
        &mut sess_fast,
        None,
        &mut logits_fast,
    )?;
    let alloc_after_fast_prefill = streamed
        .tracking_ctx
        .memory_usage()
        .ok_or("expected Vulkan memory_usage()")?
        .allocated_bytes;
    assert_eq!(
        alloc_after_fast_prefill, alloc_before_fast_prefill,
        "Session #2 prefill (12 tokens <= Session #1's 20-token scratch) must reuse shared GpuPrefillScratch from ModelGpuRuntimeCache with 0 new buffer allocations"
    );
    let mut tok_fast = sample_greedy_token(&sess_fast, &mut logits_fast)?;
    sess_fast.token_history.push(tok_fast);
    let mut interleaved_fast = vec![tok_fast];

    // Clear IoPool call log after prefill so decode-only UploadTimelineGate repairs assert 0 wait_tickets.
    streamed.io_pool.clear_call_log();
    let gate_before_decode = streamed.gate.current_value();

    for quantum_idx in 0..DECODE_QUANTA_COUNT {
        let steps_in_quantum = if quantum_idx == 0 {
            QUANTUM_TOKENS - 1
        } else {
            QUANTUM_TOKENS
        };
        for _ in 0..steps_in_quantum {
            decode_step(
                &streamed.engine.model,
                tok_agent,
                &mut sess_agent,
                &mut logits_agent,
            )?;
            tok_agent = sample_greedy_token(&sess_agent, &mut logits_agent)?;
            sess_agent.token_history.push(tok_agent);
            interleaved_agent.push(tok_agent);
        }
        for _ in 0..steps_in_quantum {
            decode_step(
                &streamed.engine.model,
                tok_fast,
                &mut sess_fast,
                &mut logits_fast,
            )?;
            tok_fast = sample_greedy_token(&sess_fast, &mut logits_fast)?;
            sess_fast.token_history.push(tok_fast);
            interleaved_fast.push(tok_fast);
        }
    }

    assert_eq!(interleaved_agent, baseline_agent);
    assert_eq!(interleaved_fast, baseline_fast);
    assert!(
        streamed.gate.current_value() > UploadTimelineGate::INITIAL_VALUE
            && streamed.gate.current_value() >= gate_before_decode,
        "UploadTimelineGate must signal streamed expert uploads during interleaved RoundRobin execution"
    );
    let wait_calls = streamed
        .io_pool
        .call_log()
        .into_iter()
        .filter(|c| {
            matches!(
                c,
                IoPoolCall::WaitTickets { .. } | IoPoolCall::WaitTicketsAsync { .. }
            )
        })
        .count();
    assert_eq!(wait_calls, 0);

    // Check-in Slot #1 via detach_device_state() and verify Session #3 reuses exact Slot #1 pointer.
    drop(gpu_slot_1);
    sess_agent.detach_device_state();
    let mut sess_reused = streamed.engine.create_session()?;
    let gpu_reused = Arc::clone(sess_reused.ensure_gpu_state(&streamed.engine.model)?);
    assert_eq!(
        Arc::as_ptr(&gpu_reused) as usize,
        slot_1_ptr,
        "detached Slot #1 must be checked back into ModelGpuRuntimeCache and reused by next session"
    );
    drop(gpu_reused);
    sess_reused.detach_device_state();
    drop(gpu_slot_2);
    sess_fast.detach_device_state();

    assert_eq!(
        pipeline_compiles_total(),
        compiles_after_warmup,
        "ModelGpuRuntimeCache check-out/check-in + GpuPrefillScratch + slot-pool kernel + UploadTimelineGate must incur 0 post-warmup compiles"
    );

    // Part B: DecodeReplayCache secondary command-buffer replay hit on SlotPool MoE with 0 compiles.
    reset_warmup_complete();
    reset_pipeline_compiles_total();
    let resident_pool_harness = build_streaming_moe_harness(true)?;
    warmup_engine(&resident_pool_harness.engine)?;
    let compiles_replay_base = pipeline_compiles_total();

    set_decode_replay_enabled(true);
    reset_decode_replay_cache();
    let mut replay_sess = resident_pool_harness.engine.create_session()?;
    replay_sess.set_sampling_options(SamplingOptions::greedy());
    replay_sess.set_cpu_logits_required(false);
    let mut replay_logits = vec![0.0_f32; SYNTH_VOCAB];
    decode_step(
        &resident_pool_harness.engine.model,
        7,
        &mut replay_sess,
        &mut replay_logits,
    )?;
    assert!(dispatches_recorded_last_step() > 0);
    decode_step(
        &resident_pool_harness.engine.model,
        11,
        &mut replay_sess,
        &mut replay_logits,
    )?;
    assert_eq!(
        dispatches_recorded_last_step(),
        0,
        "steady-state SlotPool decode must hit DecodeReplayCache with 0 host dispatches"
    );
    assert_eq!(
        pipeline_compiles_total(),
        compiles_replay_base,
        "DecodeReplayCache capture + replay must incur 0 post-warmup pipeline compiles"
    );
    replay_sess.detach_device_state();
    Ok(())
}

#[test]
fn test_l184b_linux_ext4_direct_io_vs_cached_pread_stats_and_eof_tail_split() -> TestResult {
    // Serialize with the sibling GPU/DirectIoReader test in this binary so process-wide
    // `pread_io_snapshot()` deltas are not raced by background `IoPool` workers under `--test-threads=2`.
    let _serial = flm_testkit::gpu::serial_guard();
    let temp_dir = ext4_temp_dir()?;
    let aligned_path = temp_dir.path().join("aligned_weights.safetensors");

    let payload: Vec<u8> = (0..ALIGNED_TENSOR_BYTES)
        .map(|i| u8::try_from((i * 13 + 5) % 251).expect("rem < 251"))
        .collect();
    let decl = DeclaredTensor::new(
        "model.layers.0.mlp.experts.0.gate_proj.weight",
        DType::U8,
        Shape::new(&[ALIGNED_TENSOR_BYTES, 1])?,
    )?;
    {
        let file = std::fs::File::create(&aligned_path)?;
        let mut writer = SafeTensorsWriter::new(file, vec![decl], BTreeMap::new())?;
        writer.write_tensor("model.layers.0.mlp.experts.0.gate_proj.weight", &payload)?;
        let _receipt = writer.finish()?;
    }

    // 1. BulkLoadPageCacheBypass on Linux is a strict no-op for FilePreadSource.
    {
        let mut bulk_tmp = tempfile::NamedTempFile::new_in(temp_dir.path())?;
        let raw_bulk = vec![0x5Au8; BULK_TEST_READ_BYTES * 2];
        bulk_tmp.write_all(&raw_bulk)?;
        bulk_tmp.flush()?;
        let pread_src = FilePreadSource::open_with_cache_budget(bulk_tmp.path(), u64::MAX)?;
        let _bypass = BulkLoadPageCacheBypass::begin();
        let snap_before = pread_io_snapshot();
        let mut dst = vec![0u8; BULK_TEST_READ_BYTES];
        pread_src.read_exact_at(0, &mut dst)?;
        let delta = pread_io_snapshot().delta_since(&snap_before);
        #[cfg(not(target_vendor = "apple"))]
        {
            assert_eq!(delta.nocache_bytes, 0);
            assert!(delta.cached_bytes >= BULK_TEST_READ_BYTES as u64);
        }
        #[cfg(target_vendor = "apple")]
        {
            assert!(delta.nocache_bytes >= BULK_TEST_READ_BYTES as u64);
        }
    }
    assert!(!BulkLoadPageCacheBypass::is_active());

    // 2. DirectIoReader on ext4/NVMe opens in DirectIoMode::Direct and accounts aligned O_DIRECT
    //    reads to `nocache_bytes`.
    let direct_reader = DirectIoReader::open(&aligned_path)?;
    assert_eq!(
        direct_reader.mode(),
        DirectIoMode::Direct,
        "4096-aligned safetensors on ext4/NVMe must open in DirectIoMode::Direct"
    );
    let tensor_info = direct_reader
        .tensor_info("model.layers.0.mlp.experts.0.gate_proj.weight")
        .ok_or("missing tensor_info")?;
    let data_offset = direct_reader
        .header()
        .payload_base_u64
        .saturating_add(tensor_info.data_offsets.0);

    let before_direct = pread_io_snapshot();
    let aligned_buf = direct_reader.read_into_aligned_buffer(data_offset, ALIGNED_TENSOR_BYTES)?;
    assert_eq!(aligned_buf.as_slice(), &payload[..]);
    let direct_delta = pread_io_snapshot().delta_since(&before_direct);
    assert!(
        direct_delta.nocache_bytes >= ALIGNED_TENSOR_BYTES as u64,
        "O_DIRECT read on ext4 must increment nocache_bytes: {direct_delta:?}"
    );
    assert_eq!(
        direct_delta.cached_bytes, 0,
        "aligned O_DIRECT read must not increment cached_bytes: {direct_delta:?}"
    );

    // 3. FallbackPread mode accounts the exact same read to `cached_bytes`.
    let fallback_reader =
        DirectIoReader::open_with_mode(&aligned_path, DirectIoMode::FallbackPread)?;
    assert_eq!(fallback_reader.mode(), DirectIoMode::FallbackPread);
    let before_fallback = pread_io_snapshot();
    let mut fallback_buf = AlignedPageBuffer::new(ALIGNED_TENSOR_BYTES)?;
    fallback_reader.read_exact_at(data_offset, fallback_buf.as_mut_slice())?;
    assert_eq!(fallback_buf.as_slice(), &payload[..]);
    let fallback_delta = pread_io_snapshot().delta_since(&before_fallback);
    assert_eq!(fallback_delta.nocache_bytes, 0, "{fallback_delta:?}");
    assert!(
        fallback_delta.cached_bytes >= ALIGNED_TENSOR_BYTES as u64,
        "{fallback_delta:?}"
    );

    // 4. Unpadded EOF tail after a 4096-aligned prefix: total bytes accounted (`nocache + cached`)
    //    matches the exact read size without losing or double-counting tail bytes.
    let unpadded_path = temp_dir.path().join("unpadded_eof_tail.safetensors");
    {
        // Write a 4096-aligned header whose tensor payload ends at `PAGE_ALIGNMENT + UNPADDED_TAIL_BYTES`.
        let header_str = format!(
            "{{\"t\":{{\"dtype\":\"U8\",\"shape\":[{},1],\"data_offsets\":[0,{}]}}}}",
            PAGE_ALIGNMENT + UNPADDED_TAIL_BYTES,
            PAGE_ALIGNMENT + UNPADDED_TAIL_BYTES
        );
        let pad_needed =
            (PAGE_ALIGNMENT - ((8 + header_str.len()) % PAGE_ALIGNMENT)) % PAGE_ALIGNMENT;
        let padded_header = format!("{header_str}{}", " ".repeat(pad_needed));
        let header_len = padded_header.len() as u64;
        let mut out = std::fs::File::create(&unpadded_path)?;
        out.write_all(&header_len.to_le_bytes())?;
        out.write_all(padded_header.as_bytes())?;
        out.write_all(&payload[..PAGE_ALIGNMENT + UNPADDED_TAIL_BYTES])?;
        out.flush()?;
    }
    let tail_reader = DirectIoReader::open(&unpadded_path)?;
    assert_eq!(tail_reader.mode(), DirectIoMode::Direct);
    let tail_base = tail_reader.header().payload_base_u64;
    let total_tail_read = PAGE_ALIGNMENT + UNPADDED_TAIL_BYTES;
    let mut tail_buf = AlignedPageBuffer::new(total_tail_read)?;
    let before_tail = pread_io_snapshot();
    tail_reader.read_exact_at(tail_base, tail_buf.as_mut_slice())?;
    assert_eq!(tail_buf.as_slice(), &payload[..total_tail_read]);
    let tail_delta = pread_io_snapshot().delta_since(&before_tail);
    assert!(
        tail_delta.nocache_bytes >= PAGE_ALIGNMENT as u64,
        "aligned prefix of EOF-tail read must account to nocache_bytes: {tail_delta:?}"
    );
    assert_eq!(
        tail_delta.nocache_bytes + tail_delta.cached_bytes,
        total_tail_read as u64,
        "combined nocache_bytes + cached_bytes must equal exact read bytes: {tail_delta:?}"
    );
    Ok(())
}

fn resolve_real_checkpoint(env_key: &str, subdir: &str) -> PathBuf {
    if let Some(val) = std::env::var_os(env_key) {
        let p = PathBuf::from(val);
        if p.exists() {
            return p;
        }
    }
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(MODELS_REL_ROOT)
        .join(subdir)
}

fn has_checkpoint(dir: &Path) -> bool {
    dir.is_dir()
        && (dir.join(SAFETENSORS_SINGLE).is_file() || dir.join(SAFETENSORS_INDEX).is_file())
}

fn build_long_streaming_prompt(engine: &Engine, target_tokens: usize) -> TestResult<Vec<u32>> {
    let mut text = String::new();
    while text.len() < target_tokens * 6 {
        text.push_str(REAL_CONTEXT_PARAGRAPH);
    }
    let mut ids = engine.tokenizer.encode(&text, true)?;
    let suffix_ids = engine.tokenizer.encode(REAL_FINAL_QUESTION, false)?;
    let prefix_keep = target_tokens.saturating_sub(suffix_ids.len()).max(1);
    ids.truncate(prefix_keep);
    ids.extend_from_slice(&suffix_ids);
    assert!(
        ids.len() > STREAMING_CHUNK_TOKENS,
        "streaming prompt length ({}) must exceed {STREAMING_CHUNK_TOKENS} tokens",
        ids.len()
    );
    Ok(ids)
}

fn verify_real_checkpoint_on_w6400(
    device: &Arc<dyn ComputeDevice>,
    dir: &Path,
    label: &str,
) -> TestResult {
    let engine = Engine::load(Arc::clone(device), dir)?;
    assert!(
        !engine.is_fully_resident(),
        "{label}: expected Class S streaming residency on 4 GiB discrete VRAM"
    );
    let pool = engine
        .slot_pool
        .as_ref()
        .ok_or_else(|| format!("{label}: expected allocated SlotPool"))?;
    let io_pool = engine
        .io_pool
        .as_ref()
        .ok_or_else(|| format!("{label}: expected Streaming IoPool"))?;
    let gate = io_pool
        .upload_gate()
        .ok_or_else(|| format!("{label}: expected UploadTimelineGate on Vulkan IoPool"))?;

    // Verify FitPlan::solve on tight 3.98 GiB discrete-VRAM profile with the live allocated SlotPool.
    let pool_bytes =
        u64::try_from(pool.total_slots())?.saturating_mul(u64::try_from(pool.stride_bytes())?);
    let tight_profile = DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: HOST_RAM_BYTES,
            available_budget_bytes: HOST_RAM_BYTES,
            device_local_budget_bytes: W6400_VRAM_BUDGET_BYTES,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Discrete,
            reclaimable_breakdown: None,
        },
        limits: DeviceLimits {
            max_storage_buffer_range: RADV_BINDING_RANGE_BYTES,
            max_buffer_size: RADV_BINDING_RANGE_BYTES,
            ..DeviceLimits::default()
        },
        ..DeviceProfile::default()
    };
    let fit_target = FitTarget {
        allocated_expert_cache_bytes: Some(pool_bytes),
        ..FitTarget::for_model(engine.model.spec())
    };
    let fit_plan = FitPlan::solve(&tight_profile, engine.model.spec(), &fit_target);
    assert!(
        matches!(
            fit_plan.status,
            FitStatus::Fits | FitStatus::FitsReduced { .. }
        ),
        "{label}: FitPlan must fit on 3.98 GiB discrete VRAM with live SlotPool ({pool_bytes} B): {fit_plan:?}"
    );
    assert_eq!(fit_plan.prefill_chunk, PREFILL_CHUNK_MEDIUM_VRAM);
    assert!(fit_plan.context_len >= EXPECTED_ROOMY_CTX_FLOOR);

    // Execute 1024-token streaming prefill chunk + greedy decode parity across 2 sessions!
    let prompt_ids = build_long_streaming_prompt(&engine, TARGET_STREAMING_PROMPT_TOKENS)?;
    let chunk_1024 = PrefillChunkSize::new(STREAMING_CHUNK_TOKENS)?;

    let before_io = pread_io_snapshot();
    let gate_before = gate.current_value();

    let run_once = |eng: &Engine| -> TestResult<Vec<u32>> {
        let mut session = eng.create_session()?;
        let mut logits = vec![0.0_f32; eng.model.config.vocab_size];
        eng.prefill(&prompt_ids, &mut session, Some(chunk_1024), &mut logits)?;
        assert!(
            logits.iter().all(|v| v.is_finite()),
            "{label}: all logits after 1024-chunk streaming prefill must be finite"
        );
        let observed_chunks = last_prefill_adaptive_chunk_sizes();
        assert_eq!(
            observed_chunks.first().copied(),
            Some(STREAMING_CHUNK_TOKENS),
            "{label}: first streaming prefill chunk must execute at 1024 tokens, got {observed_chunks:?}"
        );

        let mut next_tok = flm_engine::sample_greedy(&logits)?;
        let mut generated = Vec::with_capacity(REAL_DECODE_STEPS);
        generated.push(next_tok);
        for _ in 1..REAL_DECODE_STEPS {
            decode_step(&eng.model, next_tok, &mut session, &mut logits)?;
            next_tok = flm_engine::sample_greedy(&logits)?;
            generated.push(next_tok);
        }
        session.detach_device_state();
        Ok(generated)
    };

    let tokens_session_a = run_once(&engine)?;
    let tokens_session_b = run_once(&engine)?;
    assert_eq!(
        tokens_session_a, tokens_session_b,
        "{label}: greedy decode tokens after 1024-token streaming prefill must be deterministic across pooled ModelGpuRuntimeCache sessions"
    );
    let decoded = engine.tokenizer.decode(&tokens_session_a, true)?;
    assert!(
        !decoded.trim().is_empty(),
        "{label}: decoded text must be non-empty"
    );
    assert!(
        gate.current_value() > gate_before,
        "{label}: UploadTimelineGate counter must advance during streamed execution"
    );
    let io_delta = pread_io_snapshot().delta_since(&before_io);
    let used_direct_io = engine
        .io_pool
        .as_ref()
        .is_some_and(|io| io.direct_io().is_some());
    if used_direct_io {
        let expected_io_mode = DirectIoReader::open(dir)?.mode();
        assert!(
            io_delta.reads > 0,
            "{label}: DirectIoReader must record weight reads in pread_stats: {io_delta:?}"
        );
        match expected_io_mode {
            DirectIoMode::Direct => assert!(
                io_delta.nocache_bytes > 0,
                "{label}: DirectIoMode::Direct checkpoint must record O_DIRECT nocache_bytes: {io_delta:?}"
            ),
            DirectIoMode::FallbackPread => assert!(
                io_delta.cached_bytes > 0 && io_delta.nocache_bytes == 0,
                "{label}: unaligned DirectIoMode::FallbackPread checkpoint must record cached_bytes only: {io_delta:?}"
            ),
        }
    } else {
        assert!(
            engine.io_pool.as_ref().and_then(|io| io.store()).is_some(),
            "{label}: mmap+MADV_WILLNEED streaming engine must attach ExpertStore IoPool"
        );
    }
    eprintln!(
        "[{label}] slots={}, used_direct_io={used_direct_io}, prompt_tokens={}, chunks={:?}, gate_delta={}, cached_mib={}, nocache_mib={}, reads={}, output={decoded:?}",
        pool.num_slots(),
        prompt_ids.len(),
        last_prefill_adaptive_chunk_sizes(),
        gate.current_value().saturating_sub(gate_before),
        io_delta.cached_bytes >> 20,
        io_delta.nocache_bytes >> 20,
        io_delta.reads,
    );
    Ok(())
}

#[test]
fn test_l184b_real_weights_w6400_4gib_vram_1024_streaming_prefill_edge0_8b_and_35b() -> TestResult {
    if std::env::var_os(ENV_TEST_REAL_WEIGHTS).is_none_or(|v| v != ENV_VAL_ENABLED) {
        return Ok(());
    }
    let _gpu_guard = flm_testkit::gpu::serial_guard();
    let device: Arc<dyn ComputeDevice> = Arc::new(Context::new()?);
    if matches!(
        device.caps().kind_hint,
        DeviceKindHint::Cpu | DeviceKindHint::VirtualGpu
    ) {
        eprintln!(
            "Skipping real-weights 8B/35B discrete VRAM test on non-physical device ({:?})",
            device.caps().kind_hint
        );
        return Ok(());
    }

    for (env_key, subdir) in [
        (ENV_EDGE0_8B_DIR, EDGE0_8B_SUBDIR),
        (ENV_EDGE0_35B_DIR, EDGE0_35B_SUBDIR),
    ] {
        let dir = resolve_real_checkpoint(env_key, subdir);
        assert!(
            has_checkpoint(&dir),
            "FLM_TEST_REAL_WEIGHTS=1 requires checkpoint at {}",
            dir.display()
        );
        verify_real_checkpoint_on_w6400(&device, &dir, subdir)?;
        device.reclaim_transient_caches();
    }
    Ok(())
}
