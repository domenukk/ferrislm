// verification-level: V5
//! Local interactive interleaving (`RuntimeOptions::with_local_interactive_interleave`).
//!
//! Verifies on both CPU and real Vulkan GPU (`AMD Radeon PRO W6400` + Mesa `Lavapipe`) that a
//! short tool-free question arriving while a long agentic generation runs on the same mounted
//! engine is prefilled at the next decode-slice boundary and finishes before the running
//! generation, while a request carrying tools waits for the running turn, with zero post-warmup
//! pipeline compilations (`ModelGpuRuntimeCache` + `GpuPrefillScratch` + `UploadTimelineGate` +
//! `RoundRobin { quantum_tokens: 4 }` + `MIN_COALESCED_BATCH_M = 2`).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
    time::Instant,
};

use flm_agent::{ToolName, ToolSpec};
use flm_common::{DType, ExpertId, GenerationConfig, LayerIdx, Shape, SlotId};
use flm_engine::{Engine, create_cpu_device, warmup::warmup_engine};
use flm_model::{ModelConfig, model::MlpModule};
use flm_runtime::{
    GenerateRequest, GenerationHandle, InterleaveAdmission, LOCAL_INTERLEAVE_QUANTUM_TOKENS,
    LocalBackend, MIN_COALESCED_BATCH_M, RuntimeOptions, Scheduling, TokenEvent,
};
use flm_safetensors::{DeclaredTensor, SafeTensors, SafeTensorsWriter};
use flm_stream::{
    ExpertStore, IoPool, NamingScheme, ResidencyManager, SlotPool, SlotSizingPolicy, StreamOptions,
    UploadTimelineGate, VulkanSlotPool,
};
use flm_testkit::tiny_model::TinyModelSpec;
use flm_tokenizer::BpeTokenizer;
use gpu_compute::{
    ComputeDevice,
    device::{
        PipelineTrackingDevice, is_warmup_complete, pipeline_compiles_total,
        reset_pipeline_compiles_total, reset_warmup_complete,
    },
    vulkan::Context,
};

const AGENT_DECODE_TOKENS: usize = 400;
const GPU_AGENT_DECODE_TOKENS: usize = 64;
const QUESTION_DECODE_TOKENS: usize = 4;
const GPU_NUM_LAYERS: usize = 3;
const GPU_NUM_EXPERTS: usize = 24;
const GPU_TOP_K: usize = 2;
const GPU_HIDDEN_SIZE: usize = 64;
const GPU_INTERMEDIATE_SIZE: usize = 128;
const GPU_GROUP_SIZE: usize = 64;
const GPU_VOCAB_SIZE: usize = 256;
const GPU_SLOT_POOL_SLOTS: usize = 32;
const GPU_PRELOAD_PER_LAYER: usize = 10;
const GPU_IO_THREADS: usize = 2;
const GPU_MODEL_SEED: u64 = 0x5EED_184B_0001;
const EXPECTED_MIN_COALESCED_BATCH_M: usize = 2;

fn build_cpu_engine() -> Arc<Engine> {
    let spec = TinyModelSpec {
        num_layers: 2,
        num_experts: 8,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: 256,
    };
    let cfg = ModelConfig::from_json_str(&spec.config_json_string()).expect("tiny model config");
    let engine = Engine::with_dummy(create_cpu_device(), &cfg, Arc::new(BpeTokenizer::dummy()))
        .expect("dummy engine");
    Arc::new(engine)
}

fn build_expert_store(model: &flm_model::Model) -> Arc<ExpertStore> {
    struct Entry<'a> {
        name: String,
        dtype: DType,
        rows: usize,
        bytes: &'a [u8],
    }

    let mut entries: Vec<Entry<'_>> = Vec::new();
    for (layer_idx, layer) in model.layers.iter().enumerate() {
        let MlpModule::Moe(ref moe) = layer.mlp else {
            continue;
        };
        for (exp_idx, expert) in moe.experts.iter().enumerate() {
            let b = expert.as_bundle_ref();
            let prefix = format!("model.layers.{layer_idx}.mlp.experts.{exp_idx}");
            for (proj, w, s, bi) in [
                ("gate_proj", b.gate_w, b.gate_s, b.gate_b),
                ("up_proj", b.up_w, b.up_s, b.up_b),
                ("down_proj", b.down_w, b.down_s, b.down_b),
            ] {
                entries.push(Entry {
                    name: format!("{prefix}.{proj}.weight"),
                    dtype: DType::U32,
                    rows: w.len().div_euclid(4),
                    bytes: w,
                });
                entries.push(Entry {
                    name: format!("{prefix}.{proj}.scales"),
                    dtype: DType::BF16,
                    rows: s.len().div_euclid(2),
                    bytes: s,
                });
                entries.push(Entry {
                    name: format!("{prefix}.{proj}.biases"),
                    dtype: DType::BF16,
                    rows: bi.len().div_euclid(2),
                    bytes: bi,
                });
            }
        }
    }

    let decls: Vec<DeclaredTensor> = entries
        .iter()
        .map(|entry| {
            DeclaredTensor::new(
                &entry.name,
                entry.dtype,
                Shape::new(&[entry.rows, 1]).expect("shape"),
            )
            .expect("declared tensor")
        })
        .collect();
    let mut cursor = std::io::Cursor::new(Vec::new());
    let mut writer =
        SafeTensorsWriter::new(&mut cursor, decls, BTreeMap::new()).expect("safetensors writer");
    for entry in &entries {
        writer
            .write_tensor(&entry.name, entry.bytes)
            .expect("write tensor");
    }
    let _receipt = writer.finish().expect("finish writer");
    let st = SafeTensors::from_bytes(cursor.into_inner()).expect("SafeTensors::from_bytes");
    Arc::new(ExpertStore::with_naming(
        Arc::new(st),
        NamingScheme::PerExpertLayers,
    ))
}

fn build_streaming_vulkan_engine() -> (Arc<Engine>, Arc<IoPool>, Arc<UploadTimelineGate>) {
    let vk_ctx = Arc::new(Context::new().expect("Vulkan Context::new"));
    let vk_for_dev: Arc<Context> = Arc::clone(&vk_ctx);
    let raw_dev: Arc<dyn ComputeDevice> = vk_for_dev;
    let tracking_dev: Arc<dyn ComputeDevice> = Arc::new(PipelineTrackingDevice::new(raw_dev));

    let spec = TinyModelSpec {
        num_layers: GPU_NUM_LAYERS,
        num_experts: GPU_NUM_EXPERTS,
        hidden_size: GPU_HIDDEN_SIZE,
        intermediate_size: GPU_INTERMEDIATE_SIZE,
        group_size: GPU_GROUP_SIZE,
        vocab_size: GPU_VOCAB_SIZE,
    };
    let mut cfg =
        ModelConfig::from_json_str(&spec.config_json_string()).expect("tiny model config");
    cfg.num_experts = GPU_NUM_EXPERTS;
    cfg.num_experts_per_tok = GPU_TOP_K;

    let mut model = flm_engine::state_machine::drivers::build_seeded_random_model(
        Arc::clone(&tracking_dev),
        &cfg,
        GPU_MODEL_SEED,
    );
    for layer in &mut model.layers {
        if let MlpModule::Moe(ref mut moe) = layer.mlp {
            moe.is_softmax_routing = true;
            moe.num_experts = GPU_NUM_EXPERTS;
            moe.top_k = GPU_TOP_K;
        }
    }
    let expert_store = build_expert_store(&model);
    model.expert_store = Some(Arc::clone(&expert_store));

    let stream_options = StreamOptions {
        slots: GPU_SLOT_POOL_SLOTS,
        slot_sizing: SlotSizingPolicy::Explicit,
        io_threads: GPU_IO_THREADS,
        warm_on_start: false,
        ..StreamOptions::default()
    };
    let mut engine = Engine::with_stream_options(
        Arc::new(model),
        Arc::new(BpeTokenizer::dummy()),
        GenerationConfig::default(),
        stream_options.clone(),
    )
    .expect("streaming vulkan engine");

    let slot_bytes = engine.model.expert_bundle_bytes();
    let pool: Arc<dyn SlotPool> = Arc::new(
        VulkanSlotPool::from_options_with_slot_size(
            tracking_dev.as_ref(),
            &stream_options,
            slot_bytes,
        )
        .expect("VulkanSlotPool"),
    );
    let layer_counts = flm_engine::stream_init::model_layer_expert_counts(&engine.model);
    let mut residency = ResidencyManager::new_with_topology(pool.num_slots(), &layer_counts);
    residency
        .set_layer_partitions(pool.max_window_slots())
        .expect("set_layer_partitions");
    for (layer_idx, layer) in engine.model.layers.iter().enumerate() {
        if let MlpModule::Moe(ref moe) = layer.mlp {
            let l_idx = LayerIdx::new(layer_idx);
            let base = residency
                .layer_partition(l_idx)
                .map_or(0, |p| p.base().get());
            for (exp_idx, expert) in moe.experts.iter().take(GPU_PRELOAD_PER_LAYER).enumerate() {
                let slot = SlotId::new(base + exp_idx);
                let written = pool
                    .write_slot_bundle(slot, &expert.as_bundle_ref())
                    .expect("preload slot");
                assert!(written > 0);
                residency.mark_resident(l_idx, ExpertId::new(exp_idx), slot);
            }
        }
    }

    let timeline_sem = Arc::new(
        vk_ctx
            .timeline_semaphore(UploadTimelineGate::INITIAL_VALUE)
            .expect("timeline semaphore"),
    );
    let gate = Arc::new(UploadTimelineGate::new(timeline_sem));
    let io_pool = Arc::new(IoPool::new(
        Arc::clone(&expert_store),
        Arc::clone(&pool),
        GPU_IO_THREADS,
    ));
    io_pool.attach_upload_gate(Arc::clone(&gate));

    engine.slot_pool = Some(pool);
    engine.io_pool = Some(Arc::clone(&io_pool));
    engine.is_fully_resident = false;
    engine.shared_residency = Some(Arc::new(std::sync::RwLock::new(residency.clone())));
    engine.residency_template = Some(residency.clone());
    *engine.live_residency.lock().expect("live_residency") = Some(residency);

    (Arc::new(engine), io_pool, gate)
}

fn agent_tools() -> Vec<ToolSpec> {
    vec![ToolSpec::new(
        ToolName("file_write".to_owned()),
        "Write a file",
        serde_json::json!({"type": "object", "properties": {"path": {"type": "string"}}}),
    )]
}

fn submit(
    backend: &LocalBackend,
    prompt: &str,
    max_tokens: usize,
    tools: Vec<ToolSpec>,
) -> GenerationHandle {
    backend
        .submit(GenerateRequest {
            prompt: Some(prompt.to_owned()),
            max_tokens: Some(max_tokens),
            tools,
            greedy: true,
            ..GenerateRequest::default()
        })
        .expect("submit GenerateRequest")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mark {
    FirstDelta,
    Done,
}

type Timeline = Arc<Mutex<Vec<(&'static str, Mark, Instant)>>>;

async fn drain(label: &'static str, mut handle: GenerationHandle, timeline: Timeline) -> usize {
    let mut deltas = 0usize;
    while let Some(event) = handle.recv().await {
        match event {
            TokenEvent::Delta { .. } => {
                deltas += 1;
                if deltas == 1 {
                    timeline.lock().expect("timeline lock").push((
                        label,
                        Mark::FirstDelta,
                        Instant::now(),
                    ));
                }
            }
            TokenEvent::Done { .. } => {
                timeline
                    .lock()
                    .expect("timeline lock")
                    .push((label, Mark::Done, Instant::now()));
            }
            TokenEvent::Failed(err) => panic!("{label} failed unexpectedly: {err}"),
            _ => {}
        }
    }
    deltas
}

fn at(timeline: &[(&'static str, Mark, Instant)], label: &str, mark: Mark) -> Instant {
    timeline
        .iter()
        .find(|(l, m, _)| *l == label && *m == mark)
        .map_or_else(
            || panic!("{label} never reached {mark:?}: {timeline:?}"),
            |(_, _, t)| *t,
        )
}

#[test]
fn exclusive_plans_become_gated_round_robin_and_explicit_policies_are_kept() {
    assert_eq!(MIN_COALESCED_BATCH_M, EXPECTED_MIN_COALESCED_BATCH_M);
    let local = RuntimeOptions::default().with_local_interactive_interleave();
    assert_eq!(
        local.scheduling,
        Scheduling::RoundRobin {
            quantum_tokens: LOCAL_INTERLEAVE_QUANTUM_TOKENS
        }
    );
    assert!(matches!(
        local.interleave_admission,
        InterleaveAdmission::ShortToolFree { .. }
    ));
    assert!(local.state_tiering.max_hot_sessions >= 2);
    assert_eq!(local.effective_prefill_slots(), 1);
    assert!(local.effective_prefill_slots() < MIN_COALESCED_BATCH_M);

    let serving = RuntimeOptions::concurrent();
    let kept = serving.clone().with_local_interactive_interleave();
    assert_eq!(kept, serving);
}

#[tokio::test]
async fn short_tool_free_question_interleaves_while_tool_requests_wait_for_running_turn() {
    let spill = tempfile::tempdir().expect("spill tempdir");
    let mut options = RuntimeOptions::default().with_local_interactive_interleave();
    options.state_tiering.spill_dir = Some(spill.path().to_path_buf());
    let backend = LocalBackend::from_engine(build_cpu_engine(), options).expect("LocalBackend");
    let timeline: Timeline = Arc::new(Mutex::new(Vec::new()));

    let agent = submit(
        &backend,
        "agent: plan the refactor and write the files",
        AGENT_DECODE_TOKENS,
        agent_tools(),
    );
    let question = submit(
        &backend,
        "capital of japan?",
        QUESTION_DECODE_TOKENS,
        Vec::new(),
    );
    let tool_step = submit(&backend, "agent two: write a file", 4, agent_tools());

    let (agent_deltas, question_deltas, tool_deltas) = tokio::join!(
        drain("agent", agent, Arc::clone(&timeline)),
        drain("question", question, Arc::clone(&timeline)),
        drain("tool_step", tool_step, Arc::clone(&timeline)),
    );
    assert!(agent_deltas > 0 && question_deltas > 0 && tool_deltas > 0);

    let marks = timeline.lock().expect("timeline lock").clone();
    assert!(
        at(&marks, "question", Mark::Done) < at(&marks, "agent", Mark::Done),
        "tool-free question must finish while the agent turn is still decoding: {marks:?}"
    );
    assert!(
        at(&marks, "tool_step", Mark::FirstDelta) >= at(&marks, "agent", Mark::Done),
        "a request with tools must wait for the running generation: {marks:?}"
    );
}

#[test]
fn vulkan_gpu_streaming_moe_local_interactive_interleave_zero_post_warmup_compiles() {
    let _gpu_guard = flm_testkit::gpu::serial_guard();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("tokio current_thread runtime");
    rt.block_on(async {
        reset_warmup_complete();
        reset_pipeline_compiles_total();

        let (engine, io_pool, gate) = build_streaming_vulkan_engine();
        warmup_engine(&engine).expect("warmup_engine on streaming Vulkan MoE engine");
        assert!(is_warmup_complete());
        let compiles_after_warmup = pipeline_compiles_total();
        assert!(compiles_after_warmup > 0);

        io_pool.clear_call_log();
        let spill = tempfile::tempdir().expect("spill tempdir");
        let mut options = RuntimeOptions::default().with_local_interactive_interleave();
        options.state_tiering.spill_dir = Some(spill.path().to_path_buf());
        let backend =
            LocalBackend::from_engine(Arc::clone(&engine), options).expect("LocalBackend");
        let timeline: Timeline = Arc::new(Mutex::new(Vec::new()));

        let agent = submit(
            &backend,
            "agent: inspect the Vulkan runtime cache and write the report",
            GPU_AGENT_DECODE_TOKENS,
            agent_tools(),
        );
        let question = submit(
            &backend,
            "what is two plus two?",
            QUESTION_DECODE_TOKENS,
            Vec::new(),
        );
        let tool_step = submit(
            &backend,
            "agent two: write another file",
            QUESTION_DECODE_TOKENS,
            agent_tools(),
        );

        let (agent_deltas, question_deltas, tool_deltas) = tokio::join!(
            drain("agent", agent, Arc::clone(&timeline)),
            drain("question", question, Arc::clone(&timeline)),
            drain("tool_step", tool_step, Arc::clone(&timeline)),
        );
        assert!(agent_deltas > 0 && question_deltas > 0 && tool_deltas > 0);

        let marks = timeline.lock().expect("timeline lock").clone();
        assert!(
            at(&marks, "question", Mark::Done) < at(&marks, "agent", Mark::Done),
            "Vulkan fast-lane tool-free question must finish before the running agent turn: {marks:?}"
        );
        assert!(
            at(&marks, "tool_step", Mark::FirstDelta) >= at(&marks, "agent", Mark::Done),
            "Vulkan tool request must wait for the running agent turn: {marks:?}"
        );

        let compiles_after_interleave = pipeline_compiles_total();
        assert_eq!(
            compiles_after_interleave, compiles_after_warmup,
            "Vulkan streaming MoE fast-lane interleave must incur 0 post-warmup compiles (before={compiles_after_warmup}, after={compiles_after_interleave})"
        );
        assert!(
            !io_pool.call_log().is_empty(),
            "IoPool must service streamed Vulkan MoE expert uploads during interleave"
        );
        assert!(
            gate.current_value() > UploadTimelineGate::INITIAL_VALUE,
            "UploadTimelineGate counter must advance on streamed Vulkan MoE expert uploads"
        );
    });
}
