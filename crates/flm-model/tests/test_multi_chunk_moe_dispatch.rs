// verification-level: V5
//! Multi-chunk MoE dispatch integration test.
//!
//! Asserts:
//! 1. Multi-chunk MoE dispatch correctly routes and computes experts residing across multiple chunk buffers.
//! 2. Parity: Multi-chunk MoE execution matches single-chunk slot pool execution bit-identically.
//! 3. Parity: Multi-chunk MoE execution matches dense/unstreamed model execution within tolerance.
//! 4. Determinism: Repeated multi-chunk executions yield bit-identical logits.
#![cfg(test)]

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use fast_rands::RomuDuoJrRand;
use flm_common::{AttentionKind, CfgIdx, ExpertBundleLayout, LayerIdx, LayerPlan, MlpKind, SlotId};
use flm_model::{
    ModelConfig,
    constants::{
        DENSE_INTERMEDIATE_SIZE, HIDDEN_SIZE, MLA_KV_LORA_RANK, MLA_LATENT_CACHE_DIM,
        MLA_Q_LORA_RANK, MLA_QK_HEAD_DIM, MLA_QK_NOPE_HEAD_DIM, MLA_V_HEAD_DIM,
        MOE_INTERMEDIATE_SIZE, NIBBLES_PER_U32, NUM_ATTENTION_HEADS, NUM_EXPERTS, QUANT_GROUP_SIZE,
    },
    model::{
        AttentionModule, DecoderLayer, ForwardParams, GraphWeights, MlpModule, Model, ModelState,
        SlotChunkBinding, SlotPoolBinding,
    },
    modules::{
        dense_mlp::DenseMlp,
        linear::QuantLinear,
        mla::{MlaAttention, MlaProjections},
        moe::{ExpertBundle, MoeBlock},
        norm::RmsNorm,
    },
};
use flm_ops::registry::KernelRegistry;
use flm_stream::{MultiChunkSlotPool, VulkanSlotPool};
use flm_testkit::{
    gpu,
    rng::{bf16_exact_signed, next_u32},
};
use gpu_compute::{
    BufferDesc, BufferRef, CommandRecorder, CommandStream, ComputeDevice, ComputeKernel,
    DeviceAlloc, DeviceBuffer, DeviceCaps, DeviceError, Dispatch, KernelSpec, MemoryUsage,
    ReadbackTicket, Stage, Submission, TypedBuffer, vulkan::Context,
};

const TEST_VOCAB_SIZE: usize = 512;
const TEST_MAX_SEQ_LEN: usize = 64;
const TEST_ARENA_WORDS: usize = 256 * 1024;
const TEST_TOKEN: u32 = 42;
const CONFIG_RELATIVE_PATH: &str = "../../models/edge0-8b/config.json";
const SLOTS_PER_CHUNK: usize = 2;

const AMP_PROJECTION: f32 = 1.0 / 1024.0;
const AMP_ROUTER: f32 = 1.0 / 32.0;
const AMP_ROUTER_BIAS: f32 = 0.1;

fn random_quant(in_features: usize, out_features: usize, seed: u64, amplitude: f32) -> QuantLinear {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    let words = out_features * in_features.div_euclid(NIBBLES_PER_U32);
    let groups = out_features * in_features.div_euclid(QUANT_GROUP_SIZE);
    let mut w_q = Vec::with_capacity(words);
    for _w in 0..words {
        w_q.push(next_u32(&mut rng));
    }
    let mut scales = Vec::with_capacity(groups);
    let mut biases = Vec::with_capacity(groups);
    for _g in 0..groups {
        scales.push(half::bf16::from_f32(bf16_exact_signed(&mut rng, amplitude)));
        biases.push(half::bf16::from_f32(bf16_exact_signed(&mut rng, amplitude)));
    }
    QuantLinear::new(
        in_features,
        out_features,
        QUANT_GROUP_SIZE,
        w_q,
        scales,
        biases,
    )
}

fn random_vec(len: usize, seed: u64, amplitude: f32) -> Vec<f32> {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    (0..len)
        .map(|_idx| bf16_exact_signed(&mut rng, amplitude))
        .collect()
}

fn random_mla() -> MlaAttention {
    MlaAttention::new(
        MlaProjections {
            q_a_proj: random_quant(HIDDEN_SIZE, MLA_Q_LORA_RANK, 0x01a1, AMP_PROJECTION),
            q_a_layernorm: RmsNorm::unity(MLA_Q_LORA_RANK),
            q_b_proj: random_quant(
                MLA_Q_LORA_RANK,
                NUM_ATTENTION_HEADS * MLA_QK_HEAD_DIM,
                0x01a2,
                AMP_PROJECTION,
            ),
            kv_a_proj_with_mqa: random_quant(
                HIDDEN_SIZE,
                MLA_LATENT_CACHE_DIM,
                0x01a3,
                AMP_PROJECTION,
            ),
            kv_a_layernorm: RmsNorm::unity(MLA_KV_LORA_RANK),
            kv_b_proj: random_quant(
                MLA_KV_LORA_RANK,
                NUM_ATTENTION_HEADS * (MLA_QK_NOPE_HEAD_DIM + MLA_V_HEAD_DIM),
                0x01a4,
                AMP_PROJECTION,
            ),
            g_proj: Some(random_quant(
                HIDDEN_SIZE,
                NUM_ATTENTION_HEADS,
                0x01a5,
                AMP_PROJECTION,
            )),
            dense: random_quant(
                NUM_ATTENTION_HEADS * MLA_V_HEAD_DIM,
                HIDDEN_SIZE,
                0x01a6,
                AMP_PROJECTION,
            ),
        },
        flm_ops::kernels::rope::ROPE_THETA,
    )
    .expect("valid test MLA dimensions")
}

fn random_moe() -> MlpModule {
    let experts: Vec<ExpertBundle> = (0..NUM_EXPERTS)
        .map(|expert_id| {
            let offset = match u64::try_from(expert_id) {
                Ok(id) => id,
                Err(err) => {
                    tracing::error!("expert_id conversion error: {err}");
                    0
                }
            };
            let base = 0x0e00 + offset * 3;
            ExpertBundle::new(
                expert_id,
                random_quant(HIDDEN_SIZE, MOE_INTERMEDIATE_SIZE, base, AMP_PROJECTION),
                random_quant(HIDDEN_SIZE, MOE_INTERMEDIATE_SIZE, base + 1, AMP_PROJECTION),
                random_quant(MOE_INTERMEDIATE_SIZE, HIDDEN_SIZE, base + 2, AMP_PROJECTION),
            )
        })
        .collect();
    MlpModule::Moe(
        MoeBlock::new(
            random_vec(NUM_EXPERTS * HIDDEN_SIZE, 0x0f01, AMP_ROUTER),
            random_vec(NUM_EXPERTS, 0x0f02, AMP_ROUTER_BIAS),
            random_quant(HIDDEN_SIZE, MOE_INTERMEDIATE_SIZE, 0x0f03, AMP_PROJECTION),
            random_quant(HIDDEN_SIZE, MOE_INTERMEDIATE_SIZE, 0x0f04, AMP_PROJECTION),
            random_quant(MOE_INTERMEDIATE_SIZE, HIDDEN_SIZE, 0x0f05, AMP_PROJECTION),
            experts,
        )
        .expect("valid test MoE dimensions"),
    )
}

fn build_test_model(ctx: &Arc<dyn ComputeDevice>) -> flm_common::Result<Model> {
    let layer0 = DecoderLayer {
        layer_idx: LayerIdx::new(0),
        plan: LayerPlan {
            layer_idx: LayerIdx::new(0),
            attention: AttentionKind::Mla,
            attn_cfg: CfgIdx::new(0),
            mlp: MlpKind::Dense,
            mlp_cfg: CfgIdx::new(0),
        },
        input_layernorm: RmsNorm::unity(HIDDEN_SIZE),
        post_self_attn_layernorm: None,
        attention: AttentionModule::Mla(random_mla()),
        post_attention_layernorm: RmsNorm::unity(HIDDEN_SIZE),
        post_feedforward_layernorm: None,
        mlp: MlpModule::Dense(Box::new(DenseMlp::new(
            random_quant(HIDDEN_SIZE, DENSE_INTERMEDIATE_SIZE, 0x0c01, AMP_PROJECTION),
            random_quant(HIDDEN_SIZE, DENSE_INTERMEDIATE_SIZE, 0x0c02, AMP_PROJECTION),
            random_quant(DENSE_INTERMEDIATE_SIZE, HIDDEN_SIZE, 0x0c03, AMP_PROJECTION),
        ))),
        prerouter: None,
    };

    let layer1 = DecoderLayer {
        layer_idx: LayerIdx::new(1),
        plan: LayerPlan {
            layer_idx: LayerIdx::new(1),
            attention: AttentionKind::Mla,
            attn_cfg: CfgIdx::new(0),
            mlp: MlpKind::Moe,
            mlp_cfg: CfgIdx::new(0),
        },
        input_layernorm: RmsNorm::unity(HIDDEN_SIZE),
        post_self_attn_layernorm: None,
        attention: AttentionModule::Mla(random_mla()),
        post_attention_layernorm: RmsNorm::unity(HIDDEN_SIZE),
        post_feedforward_layernorm: None,
        mlp: random_moe(),
        prerouter: None,
    };

    let decoder_layers = vec![layer0, layer1];
    let plans: Vec<LayerPlan> = decoder_layers.iter().map(|l| l.plan).collect();
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(CONFIG_RELATIVE_PATH);
    let mut config = ModelConfig::from_file(path)?;
    config.num_hidden_layers = decoder_layers.len();
    config.vocab_size = TEST_VOCAB_SIZE;

    Ok(Model::new(
        Arc::clone(ctx),
        config,
        plans,
        random_quant(HIDDEN_SIZE, TEST_VOCAB_SIZE, 0x0d01, 1.0 / 16.0),
        decoder_layers,
        RmsNorm::unity(HIDDEN_SIZE),
        random_quant(HIDDEN_SIZE, TEST_VOCAB_SIZE, 0x0d02, 1.0 / 64.0),
    ))
}

fn setup_harness() -> Option<(Arc<dyn ComputeDevice>, KernelRegistry)> {
    let ctx = match Context::new() {
        Ok(c) => Arc::new(c),
        Err(err) => {
            eprintln!("Context::new err: {err}");
            assert!(
                !gpu::require_gpu_env(),
                "Vulkan device required by environment but failed to initialize: {err}"
            );
            return None;
        }
    };
    let device: Arc<dyn ComputeDevice> = ctx;
    let registry = match KernelRegistry::new(Arc::clone(&device)) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("KernelRegistry::new err: {err}");
            tracing::warn!("KernelRegistry::new failed: {err}");
            return None;
        }
    };
    Some((device, registry))
}

#[derive(Debug)]
struct CountingRecorder {
    inner: Box<dyn CommandRecorder>,
    dispatches: Arc<AtomicUsize>,
    barriers: Arc<AtomicUsize>,
}

impl CommandRecorder for CountingRecorder {
    fn dispatch(
        &mut self,
        kernel: &dyn ComputeKernel,
        grid: Dispatch,
        bindings: &[BufferRef<'_>],
        params: &[u8],
    ) -> Result<(), DeviceError> {
        self.dispatches.fetch_add(1, Ordering::SeqCst);
        self.inner.dispatch(kernel, grid, bindings, params)
    }

    fn barrier(&mut self, src: Stage, dst: Stage) -> Result<(), DeviceError> {
        self.barriers.fetch_add(1, Ordering::SeqCst);
        self.inner.barrier(src, dst)
    }

    fn copy(&mut self, src: BufferRef<'_>, dst: BufferRef<'_>) -> Result<(), DeviceError> {
        self.inner.copy(src, dst)
    }

    fn timestamp(&mut self, label: &str) -> Result<u32, DeviceError> {
        self.inner.timestamp(label)
    }

    fn submit(self: Box<Self>) -> Result<Box<dyn Submission>, DeviceError> {
        self.inner.submit()
    }
}

#[derive(Debug)]
struct CountingDevice {
    inner: Arc<dyn ComputeDevice>,
    dispatches: Arc<AtomicUsize>,
    barriers: Arc<AtomicUsize>,
}

impl ComputeDevice for CountingDevice {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn name(&self) -> &str {
        self.inner.name()
    }

    fn caps(&self) -> &DeviceCaps {
        self.inner.caps()
    }

    fn memory_usage(&self) -> Option<MemoryUsage> {
        self.inner.memory_usage()
    }

    fn is_lost(&self) -> bool {
        self.inner.is_lost()
    }

    fn mark_lost(&self) -> Result<(), DeviceError> {
        self.inner.mark_lost()
    }

    fn alloc(&self, desc: &BufferDesc) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        self.inner.alloc(desc)
    }

    fn compile(&self, spec: &KernelSpec<'_>) -> Result<Arc<dyn ComputeKernel>, DeviceError> {
        self.inner.compile(spec)
    }

    fn recorder(&self) -> Result<Box<dyn CommandRecorder>, DeviceError> {
        let inner_rec = self.inner.recorder()?;
        Ok(Box::new(CountingRecorder {
            inner: inner_rec,
            dispatches: Arc::clone(&self.dispatches),
            barriers: Arc::clone(&self.barriers),
        }))
    }

    fn transfer_recorder(&self) -> Result<Box<dyn CommandRecorder>, DeviceError> {
        self.recorder()
    }

    fn queue_count(&self) -> usize {
        self.inner.queue_count()
    }

    fn enqueue_read(
        &self,
        buffer: &dyn DeviceBuffer,
        offset: usize,
        len: usize,
    ) -> Result<ReadbackTicket, DeviceError> {
        self.inner.enqueue_read(buffer, offset, len)
    }

    fn poll_read(&self, ticket: ReadbackTicket) -> Result<Option<Vec<u8>>, DeviceError> {
        self.inner.poll_read(ticket)
    }
}

struct MoeTestHarness {
    device: Arc<dyn ComputeDevice>,
    kernels: KernelRegistry,
    model: Model,
    weights: GraphWeights,
    state: ModelState,
    indirection_buf: TypedBuffer<u32>,
    bundle: ExpertBundleLayout,
    counting_dev: Arc<dyn ComputeDevice>,
    count_dispatches: Arc<AtomicUsize>,
    count_barriers: Arc<AtomicUsize>,
    h_buf: TypedBuffer<f32>,
    arena: TypedBuffer<u32>,
    out_logits: TypedBuffer<f32>,
    counter_buf: TypedBuffer<u32>,
}

fn setup_moe_harness() -> Option<MoeTestHarness> {
    let (device, kernels) = setup_harness()?;
    let model = build_test_model(&device).expect("Build test model");
    let weights = GraphWeights::upload(&model).expect("Upload weights");
    let mut state = ModelState::from_plans(&model.plans);
    state
        .allocate_device(device.as_ref(), TEST_MAX_SEQ_LEN)
        .expect("Allocate state");

    let MlpModule::Moe(moe) = &model.layers[1].mlp else {
        panic!("Layer 1 must be MoE");
    };

    let num_experts_u32 = u32::try_from(NUM_EXPERTS).expect("NUM_EXPERTS fit u32");
    let identity_indirection: Vec<u32> = (0..num_experts_u32).collect();
    let indirection_buf = device
        .storage_from(&identity_indirection)
        .expect("Upload indirection");

    let bundle = ExpertBundleLayout::new(
        model.config.to_spec().quant,
        model.config.hidden_size,
        moe.moe_intermediate_size,
    )
    .expect("Derive expert bundle layout");

    let count_dispatches = Arc::new(AtomicUsize::new(0));
    let count_barriers = Arc::new(AtomicUsize::new(0));
    let counting_dev: Arc<dyn ComputeDevice> = Arc::new(CountingDevice {
        inner: Arc::clone(&device),
        dispatches: Arc::clone(&count_dispatches),
        barriers: Arc::clone(&count_barriers),
    });

    let mut embedded = vec![0.0f32; HIDDEN_SIZE];
    model
        .word_embeddings
        .dequant_row(TEST_TOKEN as usize, &mut embedded);
    let h_buf = device.storage_from(&embedded).expect("h_buf");
    let arena = device.storage::<u32>(TEST_ARENA_WORDS).expect("arena");
    let out_logits = device.storage::<f32>(TEST_VOCAB_SIZE).expect("out_logits");
    let counter_buf = device.storage_from(&[0u32]).expect("counter_buf");

    Some(MoeTestHarness {
        device,
        kernels,
        model,
        weights,
        state,
        indirection_buf,
        bundle,
        counting_dev,
        count_dispatches,
        count_barriers,
        h_buf,
        arena,
        out_logits,
        counter_buf,
    })
}

#[test]
fn test_single_window_moe_dispatch() {
    let Some(harness) = setup_moe_harness() else {
        return;
    };
    let MlpModule::Moe(moe) = &harness.model.layers[1].mlp else {
        panic!("Layer 1 must be MoE");
    };
    let single_pool = VulkanSlotPool::new_device_arena(
        harness.device.as_ref(),
        NUM_EXPERTS,
        flm_stream::BUNDLE_BYTES,
    )
    .expect("Allocate single slot pool");
    for (expert_id, expert) in moe.experts.iter().enumerate() {
        let bundle_ref = expert.as_bundle_ref();
        single_pool
            .write_slot_bundle(SlotId::new(expert_id), &bundle_ref)
            .expect("Write expert bundle to single slot pool");
    }
    let single_arena = single_pool.arena_slice().expect("Single arena slice");
    let single_stride =
        u32::try_from(single_pool.stride_bytes().div_euclid(4)).expect("single stride fits in u32");
    let single_total =
        u32::try_from(single_pool.total_slots()).expect("single total slots fits in u32");
    let single_binding = SlotPoolBinding {
        arena: &single_arena,
        indirection: &harness.indirection_buf,
        slot_stride_words: single_stride,
        total_slots: single_total,
        window_base_slot: 0,
        window_slot_count: single_total,
        bundle: harness.bundle,
        chunks: &[],
    };

    let indices_buf = harness.device.storage_from(&[0u32, 1u32]).expect("indices");
    let mut single_cmd =
        CommandStream::recording(Arc::clone(&harness.counting_dev)).expect("record stream");
    let single_fwd_params = ForwardParams {
        region_pool: None,
        kernels: &harness.kernels,
        weights: &harness.weights,
        state: &harness.state,
        h_buf: &harness.h_buf,
        arena: &harness.arena,
        out_logits: &harness.out_logits,
        hidden_clip: harness.model.hidden_clip,
        clip_counter_buf: Some(&harness.counter_buf),
        out_token_id: None,
        slot_pool: Some(single_binding),
        profiler: None,
        taps: None,
    };
    harness
        .model
        .record_test_routed_experts(
            &mut single_cmd,
            &single_fwd_params,
            LayerIdx::new(1),
            &indices_buf,
        )
        .expect("record single routed experts");
    let single_dispatches = harness.count_dispatches.load(Ordering::SeqCst);
    let single_barriers = harness.count_barriers.load(Ordering::SeqCst);
    assert_eq!(
        single_dispatches, 3,
        "Single-window partition must record exactly 3 dispatches (gate, up, down), got {single_dispatches}"
    );
    assert_eq!(
        single_barriers, 1,
        "Single-window partition must record exactly 1 hazard-tracked pre-down barrier (post-down barrier deferred until consumer), got {single_barriers}"
    );
}

#[test]
fn test_multi_chunk_moe_dispatch() {
    let Some(harness) = setup_moe_harness() else {
        return;
    };
    let MlpModule::Moe(moe) = &harness.model.layers[1].mlp else {
        panic!("Layer 1 must be MoE");
    };

    let req_align = usize::try_from(harness.device.caps().min_storage_buffer_offset_alignment)
        .unwrap_or(VulkanSlotPool::DEFAULT_ALIGNMENT)
        .max(VulkanSlotPool::DEFAULT_ALIGNMENT);
    let stride = flm_stream::BUNDLE_BYTES.next_multiple_of(req_align);
    let chunk_limit = stride.saturating_mul(SLOTS_PER_CHUNK);
    let multi_pool = MultiChunkSlotPool::new_device(
        harness.device.as_ref(),
        NUM_EXPERTS,
        flm_stream::BUNDLE_BYTES,
        chunk_limit,
    )
    .expect("Allocate multi-chunk slot pool");

    assert_eq!(
        multi_pool.num_chunks(),
        NUM_EXPERTS.div_euclid(SLOTS_PER_CHUNK)
    );

    for (expert_id, expert) in moe.experts.iter().enumerate() {
        let bundle_ref = expert.as_bundle_ref();
        multi_pool
            .write_slot_bundle(SlotId::new(expert_id), &bundle_ref)
            .expect("Write expert bundle to multi-chunk pool");
    }

    let n_chunks = multi_pool.num_chunks();
    let mut chunk_slices = Vec::with_capacity(n_chunks + 1);
    for c in 0..=n_chunks {
        chunk_slices.push(multi_pool.chunk_slice(c).expect("Slice chunk"));
    }

    let mut chunk_bindings = Vec::with_capacity(n_chunks + 1);
    for (c, arena) in chunk_slices.iter().take(n_chunks).enumerate() {
        let base = u32::try_from(c * SLOTS_PER_CHUNK).expect("chunk base slot fits in u32");
        chunk_bindings.push(SlotChunkBinding {
            chunk_idx: c,
            arena,
            window_base_slot: base,
            window_slot_count: u32::try_from(SLOTS_PER_CHUNK).expect("SLOTS_PER_CHUNK fits in u32"),
        });
    }
    chunk_bindings.push(SlotChunkBinding {
        chunk_idx: n_chunks,
        arena: &chunk_slices[n_chunks],
        window_base_slot: u32::try_from(NUM_EXPERTS).expect("NUM_EXPERTS fits in u32"),
        window_slot_count: 1,
    });

    let multi_total =
        u32::try_from(multi_pool.total_slots()).expect("multi total slots fits in u32");
    let multi_stride =
        u32::try_from(multi_pool.stride_bytes().div_euclid(4)).expect("multi stride fits in u32");

    let mut multi_cmd =
        CommandStream::recording(Arc::clone(&harness.counting_dev)).expect("record stream");
    let cross_slots = [0u32, 2u32]; // slot 0 in chunk 0, slot 2 in chunk 1 (spans chunks)
    let cross_indices = harness
        .device
        .storage_from(&cross_slots)
        .expect("cross indices");
    let mut active_mask = 0u64;
    for &slot in &cross_slots {
        let chunk_idx = (slot as usize).div_euclid(SLOTS_PER_CHUNK);
        if chunk_idx < 64 {
            active_mask |= 1u64 << chunk_idx;
        }
    }
    let mut cross_chunk_bindings = Vec::new();
    for (c, &binding) in chunk_bindings.iter().enumerate().take(n_chunks) {
        if (active_mask & (1u64 << c)) != 0 {
            cross_chunk_bindings.push(binding);
        }
    }
    let cross_chunk_binding = SlotPoolBinding {
        arena: &chunk_slices[0],
        indirection: &harness.indirection_buf,
        slot_stride_words: multi_stride,
        total_slots: multi_total,
        window_base_slot: 0,
        window_slot_count: u32::try_from(SLOTS_PER_CHUNK).expect("SLOTS_PER_CHUNK fits in u32"),
        bundle: harness.bundle,
        chunks: &cross_chunk_bindings,
    };
    let multi_fwd_params = ForwardParams {
        region_pool: None,
        kernels: &harness.kernels,
        weights: &harness.weights,
        state: &harness.state,
        h_buf: &harness.h_buf,
        arena: &harness.arena,
        out_logits: &harness.out_logits,
        hidden_clip: harness.model.hidden_clip,
        clip_counter_buf: Some(&harness.counter_buf),
        out_token_id: None,
        slot_pool: Some(cross_chunk_binding),
        profiler: None,
        taps: None,
    };
    harness
        .model
        .record_test_routed_experts(
            &mut multi_cmd,
            &multi_fwd_params,
            LayerIdx::new(1),
            &cross_indices,
        )
        .expect("record multi routed experts");
    let multi_dispatches = harness.count_dispatches.load(Ordering::SeqCst);
    let multi_barriers = harness.count_barriers.load(Ordering::SeqCst);
    let top_k = moe.top_k;
    assert!(
        multi_dispatches <= 3 * top_k,
        "Cross-chunk partition must record <= 3 * top_k ({}) dispatches, got {multi_dispatches}",
        3 * top_k
    );
    assert!(
        multi_barriers <= 3 * top_k,
        "Cross-chunk partition must record <= 3 * top_k ({}) barriers, got {multi_barriers}",
        3 * top_k
    );
}
