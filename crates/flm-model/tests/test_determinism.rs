// verification-level: V5
//! Determinism harness and Split `MoE` parity verification (`docs/design/conformance_and_benchmarks.md` §9.10, TODO L13.52, L13.60).
//!
//! Asserts:
//! 1. Bit-identical `to_bits` logit reproducibility across repeated iterations for fixed input tokens
//!    (configurable via `FLM_DETERMINISM_ITERATIONS`, default 5, clamped to 1..=100).
//! 2. Exact bit-identical parity between unified `record_forward` and split `record_layer_router` +
//!    `record_layer_moe_finish` execution paths.
//! 3. Scratch arena allocation offsets between router and `moe_finish` align identically via
//!    `arena.allocation_map`.
//! 4. Streaming `slot_pool: Some(..)` binding produces deterministic, bit-identical outputs.
#![cfg(test)]

use std::sync::Arc;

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
        ScratchArena, ScratchRegion, ScratchRegionPool, SlotPoolBinding,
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
use flm_stream::VulkanSlotPool;
use flm_testkit::{
    gpu,
    rng::{bf16_exact_signed, next_u32},
};
use gpu_compute::{
    CommandStream, ComputeDevice, DeviceAlloc,
    vulkan::{Context, MemoryPolicy},
};

const TEST_VOCAB_SIZE: usize = 512;
const TEST_MAX_SEQ_LEN: usize = 64;
const TEST_ARENA_WORDS: usize = 256 * 1024;
const TEST_TOKEN: u32 = 42;
const MOE_TEST_INTERMEDIATE: usize = MOE_INTERMEDIATE_SIZE;
const AMP_PROJECTION: f32 = 1.0 / 1024.0;
const AMP_ROUTER: f32 = 1.0 / 32.0;
const AMP_ROUTER_BIAS: f32 = 0.1;
const CONFIG_RELATIVE_PATH: &str = "../../models/edge0-8b/config.json";

fn determinism_iterations() -> usize {
    match std::env::var("FLM_DETERMINISM_ITERATIONS") {
        Ok(s) => match s.parse::<usize>() {
            Ok(n) => n.clamp(1, 100),
            Err(err) => {
                tracing::warn!("Failed to parse FLM_DETERMINISM_ITERATIONS: {err}");
                5
            }
        },
        Err(err) => {
            tracing::trace!("FLM_DETERMINISM_ITERATIONS not set or invalid: {err}");
            5
        }
    }
}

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
    let experts = (0..NUM_EXPERTS)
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
                random_quant(HIDDEN_SIZE, MOE_TEST_INTERMEDIATE, base, AMP_PROJECTION),
                random_quant(HIDDEN_SIZE, MOE_TEST_INTERMEDIATE, base + 1, AMP_PROJECTION),
                random_quant(MOE_TEST_INTERMEDIATE, HIDDEN_SIZE, base + 2, AMP_PROJECTION),
            )
        })
        .collect();
    MlpModule::Moe(
        MoeBlock::new(
            random_vec(NUM_EXPERTS * HIDDEN_SIZE, 0x0f01, AMP_ROUTER),
            random_vec(NUM_EXPERTS, 0x0f02, AMP_ROUTER_BIAS),
            random_quant(HIDDEN_SIZE, MOE_TEST_INTERMEDIATE, 0x0f03, AMP_PROJECTION),
            random_quant(HIDDEN_SIZE, MOE_TEST_INTERMEDIATE, 0x0f04, AMP_PROJECTION),
            random_quant(MOE_TEST_INTERMEDIATE, HIDDEN_SIZE, 0x0f05, AMP_PROJECTION),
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
            assert!(
                !gpu::require_gpu_env(),
                "Vulkan context creation failed while {} is set: {err}",
                gpu::ENV_REQUIRE_GPU
            );
            gpu::warn_no_gpu();
            return None;
        }
    };
    let device: Arc<dyn ComputeDevice> = ctx;
    let registry = match KernelRegistry::new(Arc::clone(&device)) {
        Ok(r) => r,
        Err(err) => {
            tracing::warn!("KernelRegistry::new failed: {err}");
            return None;
        }
    };
    Some((device, registry))
}

fn dispatch_forward_once(
    ctx: &Arc<dyn ComputeDevice>,
    kernels: &KernelRegistry,
    model: &Model,
    weights: &GraphWeights,
    state: &ModelState,
    slot_pool: Option<SlotPoolBinding<'_>>,
) -> flm_common::Result<Vec<f32>> {
    let mut embedded = vec![0.0f32; HIDDEN_SIZE];
    model
        .word_embeddings
        .dequant_row(TEST_TOKEN as usize, &mut embedded);

    let h_buf = ctx
        .storage_from(&embedded)
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    let arena = ctx
        .storage::<u32>(TEST_ARENA_WORDS)
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    let out_logits = ctx
        .storage::<f32>(TEST_VOCAB_SIZE)
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    let counter_buf = ctx
        .storage_from(&[0u32])
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;

    let params = ForwardParams {
        region_pool: None,
        kernels,
        weights,
        state,
        h_buf: &h_buf,
        arena: &arena,
        out_logits: &out_logits,
        hidden_clip: model.hidden_clip,
        clip_counter_buf: Some(&counter_buf),
        out_token_id: None,
        slot_pool,
        profiler: None,
        taps: None,
    };

    let mut cmd = CommandStream::recording(Arc::clone(ctx))
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    model.record_forward(&mut cmd, &params)?;
    cmd.submit_and_wait()
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;

    let mut logits = vec![0.0f32; TEST_VOCAB_SIZE];
    out_logits
        .read_into(&mut logits)
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    Ok(logits)
}

fn dispatch_split_forward_once(
    ctx: &Arc<dyn ComputeDevice>,
    kernels: &KernelRegistry,
    model: &Model,
    weights: &GraphWeights,
    state: &ModelState,
) -> flm_common::Result<Vec<f32>> {
    let mut embedded = vec![0.0f32; HIDDEN_SIZE];
    model
        .word_embeddings
        .dequant_row(TEST_TOKEN as usize, &mut embedded);

    let h_buf = ctx
        .storage_from(&embedded)
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    let arena = ctx
        .storage::<u32>(TEST_ARENA_WORDS)
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    let out_logits = ctx
        .storage::<f32>(TEST_VOCAB_SIZE)
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    let counter_buf = ctx
        .storage_from(&[0u32])
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;

    let indices_buf = ctx
        .storage::<u32>(8)
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    let router_weights_buf = ctx
        .storage::<f32>(8)
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;

    let params = ForwardParams {
        region_pool: None,
        kernels,
        weights,
        state,
        h_buf: &h_buf,
        arena: &arena,
        out_logits: &out_logits,
        hidden_clip: model.hidden_clip,
        clip_counter_buf: Some(&counter_buf),
        out_token_id: None,
        slot_pool: None,
        profiler: None,
        taps: None,
    };

    let mut cmd = CommandStream::recording(Arc::clone(ctx))
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;

    // Record layer 0 (dense)
    model.record_layer(&mut cmd, &params, LayerIdx::new(0))?;

    // Record layer 1 (split MoE: router followed by moe finish)
    model.record_layer_router(
        &mut cmd,
        &params,
        LayerIdx::new(1),
        &indices_buf,
        &router_weights_buf,
    )?;
    model.record_layer_moe_finish(
        &mut cmd,
        &params,
        LayerIdx::new(1),
        &indices_buf,
        &router_weights_buf,
    )?;

    // Record head norm and projection
    model.record_head(&mut cmd, &params)?;

    cmd.submit_and_wait()
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;

    let mut logits = vec![0.0f32; TEST_VOCAB_SIZE];
    out_logits
        .read_into(&mut logits)
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    Ok(logits)
}

#[test]
fn test_determinism_iterations_bit_identical() {
    let Some((ctx, kernels)) = setup_harness() else {
        return;
    };
    let model = build_test_model(&ctx).expect("Build test model");
    let weights = GraphWeights::upload(&model).expect("Upload weights");
    let mut state = ModelState::from_plans(&model.plans);
    state
        .allocate_device(ctx.as_ref(), TEST_MAX_SEQ_LEN)
        .expect("Allocate state");

    let iters = determinism_iterations();
    let mut baseline: Option<Vec<f32>> = None;

    for i in 0..iters {
        let logits = dispatch_forward_once(&ctx, &kernels, &model, &weights, &state, None)
            .expect("Forward dispatch");

        assert_eq!(logits.len(), TEST_VOCAB_SIZE);
        assert!(logits.iter().any(|&v| v != 0.0), "Logits must be non-zero");

        if let Some(base) = &baseline {
            for (idx, (&act, &exp)) in logits.iter().zip(base.iter()).enumerate() {
                assert_eq!(
                    act.to_bits(),
                    exp.to_bits(),
                    "Determinism failure on iteration {i} at logit {idx}: {act} ({:#010x}) != {exp} ({:#010x})",
                    act.to_bits(),
                    exp.to_bits()
                );
            }
        } else {
            baseline = Some(logits);
        }
    }
}

#[test]
fn test_split_moe_vs_fused_record_forward_parity() {
    let Some((ctx, kernels)) = setup_harness() else {
        return;
    };
    let model = build_test_model(&ctx).expect("Build test model");
    let weights = GraphWeights::upload(&model).expect("Upload weights");
    let mut state = ModelState::from_plans(&model.plans);
    state
        .allocate_device(ctx.as_ref(), TEST_MAX_SEQ_LEN)
        .expect("Allocate state");

    let unified_logits = dispatch_forward_once(&ctx, &kernels, &model, &weights, &state, None)
        .expect("Unified forward");
    let split_logits = dispatch_split_forward_once(&ctx, &kernels, &model, &weights, &state)
        .expect("Split forward");

    assert_eq!(unified_logits.len(), TEST_VOCAB_SIZE);
    assert_eq!(split_logits.len(), TEST_VOCAB_SIZE);

    for (idx, (&u, &s)) in unified_logits.iter().zip(split_logits.iter()).enumerate() {
        assert_eq!(
            u.to_bits(),
            s.to_bits(),
            "Split MoE disparity at logit {idx}: unified {u} ({:#010x}) != split {s} ({:#010x})",
            u.to_bits(),
            s.to_bits()
        );
    }
}

#[test]
fn test_scratch_arena_allocation_map_and_offsets() {
    let Some((ctx, _)) = setup_harness() else {
        return;
    };
    let arena_buf = ctx
        .storage::<u32>(TEST_ARENA_WORDS)
        .expect("Allocate arena");
    let vk_ctx = ctx
        .as_any()
        .downcast_ref::<Context>()
        .expect("Vulkan context");
    let align = vk_ctx.device_info().min_storage_buffer_offset_alignment;

    let region_pool = ScratchRegionPool::new();
    let mut arena =
        ScratchArena::new(&ctx, &arena_buf, Some(&region_pool), align).expect("scratch arena");

    // Simulate router phase allocations
    let normed_0 = arena
        .alloc(ScratchRegion::Normalized, HIDDEN_SIZE)
        .expect("alloc normed");
    let attn_out = arena
        .alloc(ScratchRegion::AttentionOut, HIDDEN_SIZE)
        .expect("alloc attn_out");
    let m_in_router = arena
        .alloc(ScratchRegion::Normalized, HIDDEN_SIZE)
        .expect("alloc m_in");

    let router_map = arena.allocation_map().to_vec();
    assert_eq!(router_map.len(), 3);
    assert_eq!(router_map[0].region, ScratchRegion::Normalized);
    assert_eq!(router_map[1].region, ScratchRegion::AttentionOut);
    assert_eq!(router_map[2].region, ScratchRegion::Normalized);

    // Simulate moe_finish phase: reset and reallocate identically
    arena.reset();
    assert_eq!(arena.allocation_map().len(), 0);

    let normed_replay = arena
        .alloc(ScratchRegion::Normalized, HIDDEN_SIZE)
        .expect("alloc replay normed");
    let attn_replay = arena
        .alloc(ScratchRegion::AttentionOut, HIDDEN_SIZE)
        .expect("alloc replay attn");
    let m_in_finish = arena
        .alloc(ScratchRegion::Normalized, HIDDEN_SIZE)
        .expect("alloc finish m_in");
    let mlp_out = arena
        .alloc(ScratchRegion::MlpOut, HIDDEN_SIZE)
        .expect("alloc mlp_out");

    assert_eq!(normed_0.offset_bytes(), normed_replay.offset_bytes());
    assert_eq!(attn_out.offset_bytes(), attn_replay.offset_bytes());
    assert_eq!(
        m_in_router.offset_bytes(),
        m_in_finish.offset_bytes(),
        "m_in must match exact byte offset between router and moe_finish"
    );
    assert!(mlp_out.offset_bytes() > m_in_finish.offset_bytes());
}

#[test]
fn test_slot_pool_streamed_determinism() {
    let Some((ctx, kernels)) = setup_harness() else {
        return;
    };
    let vk_ctx = ctx
        .as_any()
        .downcast_ref::<Context>()
        .expect("Vulkan context");
    let max_range = match usize::try_from(vk_ctx.device_info().max_storage_buffer_range).as_ref() {
        Ok(&v) => v,
        Err(_err) => usize::MAX,
    };
    let required_capacity = (NUM_EXPERTS + 1) * flm_stream::BUNDLE_BYTES;
    if required_capacity > max_range {
        assert!(
            !gpu::require_gpu_env(),
            "Device max_storage_buffer_range {max_range} is below required {required_capacity} while {} is set",
            gpu::ENV_REQUIRE_GPU
        );
        eprintln!(
            "Skipping test_slot_pool_streamed_determinism: device max_storage_buffer_range {max_range} < {required_capacity}"
        );
        return;
    }
    let model = build_test_model(&ctx).expect("Build test model");
    let weights = GraphWeights::upload(&model).expect("Upload weights");
    let mut state = ModelState::from_plans(&model.plans);
    state
        .allocate_device(ctx.as_ref(), TEST_MAX_SEQ_LEN)
        .expect("Allocate state");

    // Populate a resident SlotPool with the exact bundles from layer 1
    let MlpModule::Moe(moe) = &model.layers[1].mlp else {
        panic!("Layer 1 must be MoE");
    };

    let slot_bytes = moe.experts[0].as_bundle_ref().total_bytes();
    let pool = VulkanSlotPool::new_with_slot_size(
        ctx.as_ref(),
        NUM_EXPERTS,
        slot_bytes,
        MemoryPolicy::UnifiedDeviceLocal,
    )
    .expect("Allocate slot pool");
    for (expert_id, expert) in moe.experts.iter().enumerate() {
        let bundle_ref = expert.as_bundle_ref();
        pool.write_slot_bundle(SlotId::new(expert_id), &bundle_ref)
            .expect("Write expert bundle to slot pool");
    }

    let num_experts_u32 = match u32::try_from(NUM_EXPERTS) {
        Ok(v) => v,
        Err(err) => {
            tracing::warn!(error = %err, "Overflow converting NUM_EXPERTS to u32");
            0
        }
    };
    let identity_indirection: Vec<u32> = (0..num_experts_u32).collect();
    let indirection_buf = ctx
        .storage_from(&identity_indirection)
        .expect("Upload indirection");

    let arena_slice = pool.arena_slice().expect("Arena slice");
    let stride_words = pool.stride_bytes().div_euclid(4);
    let slot_stride_words = match u32::try_from(stride_words) {
        Ok(v) => v,
        Err(err) => {
            tracing::warn!(error = %err, "Overflow converting slot_stride_words to u32");
            0
        }
    };
    let total_slots = match u32::try_from(pool.total_slots()) {
        Ok(v) => v,
        Err(err) => {
            tracing::warn!(error = %err, "Overflow converting total_slots to u32");
            0
        }
    };

    let bundle = ExpertBundleLayout::new(
        model.config.to_spec().quant,
        model.config.hidden_size,
        moe.moe_intermediate_size,
    )
    .expect("Derive expert bundle layout");
    let binding = SlotPoolBinding {
        arena: &arena_slice,
        indirection: &indirection_buf,
        slot_stride_words,
        total_slots,
        window_base_slot: 0,
        window_slot_count: total_slots,
        bundle,
        chunks: &[],
    };

    let non_streamed_logits = dispatch_forward_once(&ctx, &kernels, &model, &weights, &state, None)
        .expect("Non-streamed forward");
    let streamed_logits =
        dispatch_forward_once(&ctx, &kernels, &model, &weights, &state, Some(binding))
            .expect("Streamed forward");

    let streamed_logits2 =
        dispatch_forward_once(&ctx, &kernels, &model, &weights, &state, Some(binding))
            .expect("Streamed forward 2");

    for (idx, (&s1, &s2)) in streamed_logits
        .iter()
        .zip(streamed_logits2.iter())
        .enumerate()
    {
        assert_eq!(
            s1.to_bits(),
            s2.to_bits(),
            "SlotPool streamed determinism failure at logit {idx}: {s1} ({:#010x}) != {s2} ({:#010x})",
            s1.to_bits(),
            s2.to_bits()
        );
    }

    let diff = flm_testkit::tolerance::rel_l2(&streamed_logits, &non_streamed_logits);
    assert!(
        diff < flm_testkit::tolerance::TOL_STREAMING_EQUIVALENCE,
        "SlotPool streamed equivalence disparity: rel_l2 {diff} >= {}",
        flm_testkit::tolerance::TOL_STREAMING_EQUIVALENCE
    );
}
