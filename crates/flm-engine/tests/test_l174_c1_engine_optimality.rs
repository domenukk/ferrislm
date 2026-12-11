// verification-level: V5
//! Integration and optimality verification suite for `Track L174.C.1`:
//! 1. Timeline-gated Vulkan lookahead prefetching (`try_complete_layer_prefetches` + `IoPool`
//!    deferred-ticket `SeqCst` Dekker rendezvous -> `0` `WaitTickets` calls during decode).
//! 2. Real-`ExpertStore` on-device `DeviceResidencyLut` (`lut_resolves_on_device`) and Two-Phase
//!    resident+shared GPU overlap without `UploadTimelineGate` (WGPU / non-timeline path).
//! 3. Zero-readback steady-state GPU lockstep decode (`decode_step_heterogeneous_lockstep`) with
//!    accurate branch rewind (`requested_pos < step`) and zero-alloc `extend_routed_experts_for_session_layer`.
//! 4. `PromptLookupDrafter` 4-way TLS LRU exact-prefix index + $O(\Delta)$ incremental tail
//!    ingestion in `NgramSessionCache` / `SpeculativeCascadeDrafter` across shared-prefix sessions.
#![cfg(test)]

use std::sync::Arc;

use flm_common::{
    AttentionKind, AttentionSpec, CfgIdx, ExpertCount, ExpertId, GqaSpec, HeadCount, LayerIdx,
    MlpSpec, SlotId,
};
use flm_engine::{
    SamplingOptions, SessionState,
    decode::{
        HeterogeneousBranchSlot, LockstepExecution, PositionVectorMode,
        decode_step_heterogeneous_lockstep, extend_routed_experts_for_session_layer,
        routed_experts_for_session_layer,
    },
    decode_step, decode_step_native, decode_step_with_stage_profile, prefill,
    speculative::{
        Drafter, NGRAM_SESSION_CACHE_BYTES, NgramSessionCache, PromptLookupDrafter,
        SpeculativeCascadeDrafter,
    },
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::{
    ModelConfig,
    model::{LayerState, MlpModule, Model},
    modules::{BatchedPrerouter, FeatureTopKMode, PrerouterHead, linear::Linear},
};
use flm_safetensors::SafeTensors;
use flm_stream::{
    ExpertBundleRef, ExpertStore, IoPool, IoPoolCall, NamingScheme, PrefetchCoordinator,
    ResidencyManager, SlotPool, StreamOptions, UploadTimelineGate, VulkanSlotPool,
};
use flm_testkit::{TinyModelSpec, tolerance::TOL_QMV_CPU_GPU_F32};
use gpu_compute::{ComputeDevice, vulkan::Context};
use serde_json::json;

const SEED_L174: u64 = 0x174C_1000_5EED;
const NUM_LAYERS: usize = 4;
const NUM_EXPERTS: usize = 4;
const TOP_K: usize = 2;
const HIDDEN_SIZE: usize = 64;
const INTERMEDIATE_SIZE: usize = 128;
const GROUP_SIZE: usize = 64;
const VOCAB_SIZE: usize = 256;
const TOTAL_SLOTS: usize = 20;
const IO_WORKERS_ASYNC: usize = 2;
const IO_WORKERS_INLINE: usize = 0;
const PREFETCH_DEPTH_TWO: usize = 2;
const TEST_TOKEN_0: u32 = 19;
const TEST_TOKEN_1: u32 = 37;
const LOGIT_TOLERANCE: f32 = 1e-4;
const SHARED_SYSTEM_PREFIX_LEN_U32: u32 = 32;
const SHARED_SYSTEM_PREFIX_LEN: usize = SHARED_SYSTEM_PREFIX_LEN_U32 as usize;
const SESSION_BODY_LEN: usize = 56;
const INTERLEAVED_STEPS: usize = 8;
const DRAFT_MAX_K: usize = 3;
const INITIAL_SEQ_LEN_U32: u32 = 256;
const INITIAL_SEQ_LEN: usize = INITIAL_SEQ_LEN_U32 as usize;
const EXPECTED_INITIAL_INSERTIONS: u64 = ((INITIAL_SEQ_LEN - 2) + (INITIAL_SEQ_LEN - 3)) as u64;
const EXPECTED_DELTA_INSERTIONS_PER_TOKEN: u64 = 2;
const LOCKSTEP_GQA_HEADS: usize = 2;
const LOCKSTEP_GQA_HEAD_DIM: usize = 32;
const PROMPT_LOCKSTEP_A: [u32; 6] = [4, 18, 41, 9, 102, 63];
const PROMPT_LOCKSTEP_B: [u32; 9] = [7, 81, 15, 190, 12, 33, 144, 3, 71];
const LOCKSTEP_STEP_1: [u32; 2] = [21, 54];
const LOCKSTEP_STEP_2: [u32; 2] = [39, 88];
const PREROUTER_HIDDEN_DIM_TEST: usize = 16;
const PREROUTER_WEIGHT_INIT: f32 = 0.01;
const PREROUTER_TARGET_BIAS: f32 = 10.0;
const BOUNDARY_NUM_EXPERTS: usize = 8;
const BOUNDARY_TOTAL_SLOTS: usize = 24;

fn build_expert_store_from_model(model: &Model) -> Arc<ExpertStore> {
    let mut header_map = serde_json::Map::new();
    let mut data_buf = Vec::new();
    for (layer_idx, layer) in model.layers.iter().enumerate() {
        let MlpModule::Moe(moe) = &layer.mlp else {
            continue;
        };
        for (exp_idx, expert) in moe.experts.iter().enumerate() {
            let b = expert.as_bundle_ref();
            let p = format!("model.layers.{layer_idx}.mlp.experts.{exp_idx}");
            for (suffix, dt, div, slice) in [
                ("gate_proj.weight", "U32", 4usize, b.gate_w),
                ("gate_proj.scales", "BF16", 2, b.gate_s),
                ("gate_proj.biases", "BF16", 2, b.gate_b),
                ("up_proj.weight", "U32", 4, b.up_w),
                ("up_proj.scales", "BF16", 2, b.up_s),
                ("up_proj.biases", "BF16", 2, b.up_b),
                ("down_proj.weight", "U32", 4, b.down_w),
                ("down_proj.scales", "BF16", 2, b.down_s),
                ("down_proj.biases", "BF16", 2, b.down_b),
            ] {
                let start = data_buf.len();
                data_buf.extend_from_slice(slice);
                let end = data_buf.len();
                assert!(
                    header_map
                        .insert(
                            format!("{p}.{suffix}"),
                            json!({
                                "dtype": dt,
                                "shape": [slice.len().div_euclid(div), 1],
                                "data_offsets": [start, end]
                            }),
                        )
                        .is_none()
                );
            }
        }
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map)).expect("header");
    let mut raw = Vec::with_capacity(8 + header_bytes.len() + data_buf.len());
    raw.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    raw.extend_from_slice(&header_bytes);
    raw.extend_from_slice(&data_buf);
    let st = SafeTensors::from_bytes(raw).expect("SafeTensors parse");
    Arc::new(ExpertStore::with_naming(
        Arc::new(st),
        NamingScheme::PerExpertLayers,
    ))
}

fn create_vulkan_moe_fixture_with_experts(
    num_experts: usize,
) -> (
    Arc<Context>,
    Arc<dyn ComputeDevice>,
    ModelConfig,
    Model,
    Arc<ExpertStore>,
) {
    let vk_ctx = Arc::new(Context::new().expect("Vulkan Context"));
    let ctx: Arc<dyn ComputeDevice> = Arc::<Context>::clone(&vk_ctx);
    let spec = TinyModelSpec {
        num_layers: NUM_LAYERS,
        num_experts,
        hidden_size: HIDDEN_SIZE,
        intermediate_size: INTERMEDIATE_SIZE,
        group_size: GROUP_SIZE,
        vocab_size: VOCAB_SIZE,
    };
    let mut spec = ModelConfig::from_json_str(&spec.config_json_string())
        .expect("config")
        .to_spec();
    for mlp_cfg in &mut spec.mlp_cfgs {
        if let MlpSpec::Moe(moe_spec) = mlp_cfg {
            moe_spec.top_k = ExpertCount::new(TOP_K);
        }
    }
    let mut config = ModelConfig::from_spec(&spec);
    config.num_experts = num_experts;
    config.num_experts_per_tok = TOP_K;
    let mut model = build_seeded_random_model(Arc::clone(&ctx), &config, SEED_L174);
    for layer in &mut model.layers {
        if let MlpModule::Moe(ref mut moe) = layer.mlp {
            moe.is_softmax_routing = true;
            moe.num_experts = num_experts;
            moe.top_k = TOP_K;
        }
    }
    let store = build_expert_store_from_model(&model);
    (vk_ctx, ctx, config, model, store)
}

fn create_vulkan_moe_fixture() -> (
    Arc<Context>,
    Arc<dyn ComputeDevice>,
    ModelConfig,
    Model,
    Arc<ExpertStore>,
) {
    create_vulkan_moe_fixture_with_experts(NUM_EXPERTS)
}

fn populate_all_slots(model: &Model, pool: &Arc<dyn SlotPool>) -> ResidencyManager {
    let counts = flm_engine::stream_init::model_layer_expert_counts(model);
    let mut residency = ResidencyManager::new_with_topology(pool.num_slots(), &counts);
    residency
        .set_layer_partitions(pool.max_window_slots())
        .expect("set_layer_partitions");
    for (layer_idx, layer) in model.layers.iter().enumerate() {
        if let MlpModule::Moe(moe) = &layer.mlp {
            let l_idx = LayerIdx::new(layer_idx);
            let base = residency
                .layer_partition(l_idx)
                .map_or(0, |p| p.base().get());
            for (exp_idx, expert) in moe.experts.iter().enumerate() {
                let slot_id = SlotId::new(base + exp_idx);
                let written = pool
                    .write_slot_bundle(slot_id, &expert.as_bundle_ref())
                    .expect("write_slot_bundle");
                assert!(written > 0);
                residency.mark_resident(l_idx, ExpertId::new(exp_idx), slot_id);
            }
        }
    }
    residency
}

fn zero_slot(model: &Model, pool: &Arc<dyn SlotPool>, slot_id: SlotId) {
    for layer in &model.layers {
        if let MlpModule::Moe(moe) = &layer.mlp
            && let Some(first) = moe.experts.first()
        {
            let t = first.as_bundle_ref();
            let zeros = vec![0u8; t.gate_w.len().max(t.down_w.len()).max(t.gate_s.len())];
            let zero_bundle = ExpertBundleRef {
                gate_w: &zeros[..t.gate_w.len()],
                gate_s: &zeros[..t.gate_s.len()],
                gate_b: &zeros[..t.gate_b.len()],
                up_w: &zeros[..t.up_w.len()],
                up_s: &zeros[..t.up_s.len()],
                up_b: &zeros[..t.up_b.len()],
                down_w: &zeros[..t.down_w.len()],
                down_s: &zeros[..t.down_s.len()],
                down_b: &zeros[..t.down_b.len()],
                bit_width: t.bit_width,
            };
            assert!(pool.write_slot_bundle(slot_id, &zero_bundle).expect("zero") > 0);
            return;
        }
    }
}

fn max_logit_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn wait_calls_in(pool: &IoPool) -> usize {
    pool.call_log()
        .iter()
        .filter(|c| {
            matches!(
                c,
                IoPoolCall::WaitTickets { .. } | IoPoolCall::WaitTicketsAsync { .. }
            )
        })
        .count()
}

fn build_test_batched_prerouter() -> BatchedPrerouter {
    let feat_dim = HIDDEN_SIZE + 2 * NUM_EXPERTS;
    let head = PrerouterHead::new(
        0,
        Linear::new(
            feat_dim,
            NUM_EXPERTS,
            vec![PREROUTER_WEIGHT_INIT; NUM_EXPERTS * feat_dim],
            None,
        ),
        Linear::new(
            feat_dim,
            PREROUTER_HIDDEN_DIM_TEST,
            vec![PREROUTER_WEIGHT_INIT; PREROUTER_HIDDEN_DIM_TEST * feat_dim],
            None,
        ),
        Linear::new(
            PREROUTER_HIDDEN_DIM_TEST,
            NUM_EXPERTS,
            vec![PREROUTER_WEIGHT_INIT; NUM_EXPERTS * PREROUTER_HIDDEN_DIM_TEST],
            None,
        ),
        FeatureTopKMode::Executed,
    );
    BatchedPrerouter::from_head_refs([(0usize, &head), (1usize, &head)])
}

#[test]
fn test_timeline_gated_lookahead_prefetch_and_deferred_hit_zero_wait_tickets()
-> Result<(), Box<dyn std::error::Error>> {
    let _guard = flm_testkit::gpu::serial_guard();
    let (vk_ctx, ctx, config, mut model, expert_store) = create_vulkan_moe_fixture();
    let stream_opts = StreamOptions {
        mode: flm_stream::StreamMode::Verify,
        slots: TOTAL_SLOTS,
        prefetch_depth: PREFETCH_DEPTH_TWO,
        ..Default::default()
    };
    let pool: Arc<dyn SlotPool> = Arc::new(VulkanSlotPool::from_options_with_slot_size(
        ctx.as_ref(),
        &stream_opts,
        model.expert_bundle_bytes(),
    )?);

    let ref_residency = populate_all_slots(&model, &pool);
    let mut ref_state = SessionState::from_config(&config)
        .with_slot_pool(Arc::clone(&pool))
        .with_residency(ref_residency);
    ref_state.ensure_gpu_state(&model)?;
    ref_state.set_sampling_options(SamplingOptions::greedy());
    let mut ref_logits = vec![0.0_f32; config.vocab_size];
    decode_step_native(&model, TEST_TOKEN_0, &mut ref_state, &mut ref_logits)?;
    model.expert_store = Some(Arc::clone(&expert_store));

    let l1_exp = ExpertId::new(ref_state.model_state.prev_topk[1].as_deref().expect("l1")[0]);
    let l2_exp = ExpertId::new(ref_state.model_state.prev_topk[2].as_deref().expect("l2")[0]);

    // Case A: Async lookahead prefetch harvested via `try_complete_layer_prefetches` + cold miss.
    let mut test_res = populate_all_slots(&model, &pool);
    for (l, exp) in [(1usize, l1_exp), (2, l2_exp)]
        .into_iter()
        .chain((0..NUM_EXPERTS).map(|e| (3usize, ExpertId::new(e))))
    {
        let l_idx = LayerIdx::new(l);
        let old_slot = test_res.get_resident_slot(l_idx, exp).expect("slot");
        assert!(test_res.evict_expert(l_idx, exp));
        zero_slot(&model, &pool, old_slot);
    }
    let sem = Arc::new(vk_ctx.timeline_semaphore(UploadTimelineGate::INITIAL_VALUE)?);
    let gate = Arc::new(UploadTimelineGate::new(Arc::clone(&sem)));
    let io_pool = Arc::new(IoPool::new(
        Arc::clone(&expert_store),
        Arc::clone(&pool),
        IO_WORKERS_ASYNC,
    ));
    io_pool.attach_upload_gate(Arc::clone(&gate));
    let mut coord = PrefetchCoordinator::new(
        test_res,
        Arc::clone(&io_pool),
        Arc::clone(&pool),
        &stream_opts,
    );
    coord.set_routing_top_k(1)?;
    assert_eq!(coord.issue_layer_prefetch(LayerIdx::new(1), &[l1_exp])?, 1);
    assert_eq!(coord.issue_layer_prefetch(LayerIdx::new(2), &[l2_exp])?, 1);
    io_pool.clear_call_log();

    let mut state = SessionState::from_config(&config)
        .with_slot_pool(Arc::clone(&pool))
        .with_io_pool(Arc::clone(&io_pool))
        .with_coordinator(coord);
    state.ensure_gpu_state(&model)?;
    state.set_sampling_options(SamplingOptions::greedy());
    let mut out_logits = vec![0.0_f32; config.vocab_size];
    let profile =
        decode_step_with_stage_profile(&model, TEST_TOKEN_0, &mut state, &mut out_logits)?;
    assert_eq!(wait_calls_in(&io_pool), 0);
    assert_eq!(profile.fences_per_token(), 1);
    assert!(gate.current_value() >= 1);
    assert!(max_logit_diff(&out_logits, &ref_logits) <= LOGIT_TOLERANCE);

    // Case B: Deterministic `deferred_prefetch_hits` rendezvous on a 0-worker inline pool.
    let mut def_res = populate_all_slots(&model, &pool);
    let def_slot = def_res
        .get_resident_slot(LayerIdx::new(1), l1_exp)
        .expect("slot");
    assert!(def_res.evict_expert(LayerIdx::new(1), l1_exp));
    zero_slot(&model, &pool, def_slot);
    let sem_def = Arc::new(vk_ctx.timeline_semaphore(UploadTimelineGate::INITIAL_VALUE)?);
    let gate_def = Arc::new(UploadTimelineGate::new(Arc::clone(&sem_def)));
    let inline_pool = Arc::new(IoPool::new(
        Arc::clone(&expert_store),
        Arc::clone(&pool),
        IO_WORKERS_INLINE,
    ));
    inline_pool.attach_upload_gate(Arc::clone(&gate_def));
    let mut def_coord = PrefetchCoordinator::new(
        def_res,
        Arc::clone(&inline_pool),
        Arc::clone(&pool),
        &stream_opts,
    );
    def_coord.set_routing_top_k(TOP_K)?;
    assert_eq!(
        def_coord.issue_layer_prefetch(LayerIdx::new(1), &[l1_exp])?,
        1
    );
    assert_eq!(gate_def.current_value(), 0);
    inline_pool.clear_call_log();
    let mut def_state = SessionState::from_config(&config)
        .with_slot_pool(Arc::clone(&pool))
        .with_io_pool(Arc::clone(&inline_pool))
        .with_coordinator(def_coord);
    def_state.ensure_gpu_state(&model)?;
    def_state.set_sampling_options(SamplingOptions::greedy());
    let mut def_logits = vec![0.0_f32; config.vocab_size];
    let def_prof =
        decode_step_with_stage_profile(&model, TEST_TOKEN_0, &mut def_state, &mut def_logits)?;
    assert_eq!(wait_calls_in(&inline_pool), 0);
    assert_eq!(def_prof.fences_per_token(), 1);
    assert_eq!(gate_def.current_value(), 1);
    assert!(max_logit_diff(&def_logits, &ref_logits) <= LOGIT_TOLERANCE);
    Ok(())
}

fn build_biased_test_batched_prerouter(
    num_experts: usize,
    target_expert: usize,
) -> BatchedPrerouter {
    let feat_dim = HIDDEN_SIZE + 2 * num_experts;
    let mut out_bias = vec![0.0_f32; num_experts];
    out_bias[target_expert] = PREROUTER_TARGET_BIAS;
    let head = PrerouterHead::new(
        0,
        Linear::new(
            feat_dim,
            num_experts,
            vec![PREROUTER_WEIGHT_INIT; num_experts * feat_dim],
            Some(out_bias),
        ),
        Linear::new(
            feat_dim,
            PREROUTER_HIDDEN_DIM_TEST,
            vec![PREROUTER_WEIGHT_INIT; PREROUTER_HIDDEN_DIM_TEST * feat_dim],
            None,
        ),
        Linear::new(
            PREROUTER_HIDDEN_DIM_TEST,
            num_experts,
            vec![PREROUTER_WEIGHT_INIT; num_experts * PREROUTER_HIDDEN_DIM_TEST],
            None,
        ),
        FeatureTopKMode::Executed,
    );
    BatchedPrerouter::from_head_refs([(0usize, &head), (1usize, &head)])
}

#[test]
fn test_timeline_gated_token_boundary_prerouter_prefetch() -> Result<(), Box<dyn std::error::Error>>
{
    let _guard = flm_testkit::gpu::serial_guard();
    let (vk_ctx, ctx, config, mut model, expert_store) =
        create_vulkan_moe_fixture_with_experts(BOUNDARY_NUM_EXPERTS);
    let stream_opts = StreamOptions {
        mode: flm_stream::StreamMode::Verify,
        slots: BOUNDARY_TOTAL_SLOTS,
        prefetch_depth: PREFETCH_DEPTH_TWO,
        ..Default::default()
    };
    let pool: Arc<dyn SlotPool> = Arc::new(VulkanSlotPool::from_options_with_slot_size(
        ctx.as_ref(),
        &stream_opts,
        model.expert_bundle_bytes(),
    )?);

    let ref_residency = populate_all_slots(&model, &pool);
    let mut ref_state = SessionState::from_config(&config)
        .with_slot_pool(Arc::clone(&pool))
        .with_residency(ref_residency);
    ref_state.ensure_gpu_state(&model)?;
    ref_state.set_sampling_options(SamplingOptions::greedy());
    let (mut ref_logits_0, mut ref_logits_1) = (
        vec![0.0_f32; config.vocab_size],
        vec![0.0_f32; config.vocab_size],
    );
    decode_step_native(&model, TEST_TOKEN_0, &mut ref_state, &mut ref_logits_0)?;
    let unrouted_l2 = (0..BOUNDARY_NUM_EXPERTS)
        .find(|e| {
            !ref_state.model_state.prev_topk[2]
                .as_deref()
                .unwrap_or(&[])
                .contains(e)
        })
        .expect("unrouted expert on layer 2");
    decode_step_native(&model, TEST_TOKEN_1, &mut ref_state, &mut ref_logits_1)?;

    model.batched_prerouter = Some(build_biased_test_batched_prerouter(
        BOUNDARY_NUM_EXPERTS,
        unrouted_l2,
    ));
    model.expert_store = Some(Arc::clone(&expert_store));
    let mut boundary_res = populate_all_slots(&model, &pool);
    for l in [1usize, 2] {
        for exp in 0..BOUNDARY_NUM_EXPERTS {
            let l_idx = LayerIdx::new(l);
            let e_id = ExpertId::new(exp);
            let old_slot = boundary_res.get_resident_slot(l_idx, e_id).expect("slot");
            assert!(boundary_res.evict_expert(l_idx, e_id));
            zero_slot(&model, &pool, old_slot);
        }
    }
    let sem = Arc::new(vk_ctx.timeline_semaphore(UploadTimelineGate::INITIAL_VALUE)?);
    let gate = Arc::new(UploadTimelineGate::new(Arc::clone(&sem)));
    let io_pool = Arc::new(IoPool::new(
        Arc::clone(&expert_store),
        Arc::clone(&pool),
        IO_WORKERS_ASYNC,
    ));
    io_pool.attach_upload_gate(Arc::clone(&gate));
    let mut coord = PrefetchCoordinator::new(
        boundary_res,
        Arc::clone(&io_pool),
        Arc::clone(&pool),
        &stream_opts,
    );
    coord.set_routing_top_k(TOP_K)?;

    let mut state = SessionState::from_config(&config)
        .with_slot_pool(Arc::clone(&pool))
        .with_io_pool(Arc::clone(&io_pool))
        .with_coordinator(coord);
    state.ensure_gpu_state(&model)?;
    state.set_sampling_options(SamplingOptions::greedy());
    let (mut out_0, mut out_1) = (
        vec![0.0_f32; config.vocab_size],
        vec![0.0_f32; config.vocab_size],
    );
    io_pool.clear_call_log();
    let prof_0 = decode_step_with_stage_profile(&model, TEST_TOKEN_0, &mut state, &mut out_0)?;
    let submits_step_0 = io_pool
        .call_log()
        .iter()
        .filter(|c| matches!(c, IoPoolCall::SubmitBatch { .. }))
        .count();
    assert!(
        submits_step_0 >= 3,
        "Token-boundary prerouter prefetch on UploadTimelineGate must submit cross-token lookahead after cold misses, got {submits_step_0}"
    );
    assert_eq!(wait_calls_in(&io_pool), 0);
    assert_eq!(prof_0.fences_per_token(), 1);
    assert!(max_logit_diff(&out_0, &ref_logits_0) <= LOGIT_TOLERANCE);

    let prof_1 = decode_step_with_stage_profile(&model, TEST_TOKEN_1, &mut state, &mut out_1)?;
    assert_eq!(wait_calls_in(&io_pool), 0);
    assert_eq!(prof_1.fences_per_token(), 1);
    assert!(max_logit_diff(&out_1, &ref_logits_1) <= LOGIT_TOLERANCE);
    Ok(())
}

#[test]
fn test_real_expert_store_device_lut_and_two_phase_overlap()
-> Result<(), Box<dyn std::error::Error>> {
    let _guard = flm_testkit::gpu::serial_guard();
    let (vk_ctx, ctx, config, mut model, expert_store) = create_vulkan_moe_fixture();
    assert_eq!(vk_ctx.backend_kind(), gpu_compute::BackendKind::Vulkan);
    let stream_opts = StreamOptions {
        mode: flm_stream::StreamMode::Verify,
        slots: TOTAL_SLOTS,
        prefetch_depth: PREFETCH_DEPTH_TWO,
        ..Default::default()
    };
    let pool: Arc<dyn SlotPool> = Arc::new(VulkanSlotPool::from_options_with_slot_size(
        ctx.as_ref(),
        &stream_opts,
        model.expert_bundle_bytes(),
    )?);

    let ref_res = populate_all_slots(&model, &pool);
    let mut ref_state = SessionState::from_config(&config)
        .with_slot_pool(Arc::clone(&pool))
        .with_residency(ref_res);
    ref_state.ensure_gpu_state(&model)?;
    ref_state.set_sampling_options(SamplingOptions::greedy());
    let mut ref_logits = vec![0.0_f32; config.vocab_size];
    decode_step_native(&model, TEST_TOKEN_0, &mut ref_state, &mut ref_logits)?;
    model.expert_store = Some(Arc::clone(&expert_store));

    let io_pool = Arc::new(IoPool::new(
        Arc::clone(&expert_store),
        Arc::clone(&pool),
        IO_WORKERS_ASYNC,
    ));
    assert!(io_pool.upload_gate().is_none());

    // 1. All routed experts resident, `expert_store.is_some()`, `upload_gate == None`:
    // `DeviceResidencyLut` (`mask0 == 0`) must resolve on-device (`per_layer_waits == 0`).
    let mut hit_res = populate_all_slots(&model, &pool);
    let unrouted_l1 = (0..NUM_EXPERTS)
        .find(|e| {
            !ref_state.model_state.prev_topk[1]
                .as_deref()
                .unwrap_or(&[])
                .contains(e)
        })
        .expect("unrouted expert");
    assert!(hit_res.evict_expert(LayerIdx::new(1), ExpertId::new(unrouted_l1)));
    let mut hit_coord = PrefetchCoordinator::new(
        hit_res,
        Arc::clone(&io_pool),
        Arc::clone(&pool),
        &stream_opts,
    );
    hit_coord.set_routing_top_k(TOP_K)?;
    let mut hit_state = SessionState::from_config(&config)
        .with_slot_pool(Arc::clone(&pool))
        .with_io_pool(Arc::clone(&io_pool))
        .with_coordinator(hit_coord);
    hit_state.ensure_gpu_state(&model)?;
    hit_state.set_sampling_options(SamplingOptions::greedy());
    let mut hit_logits = vec![0.0_f32; config.vocab_size];
    let hit_prof =
        decode_step_with_stage_profile(&model, TEST_TOKEN_0, &mut hit_state, &mut hit_logits)?;
    assert_eq!(hit_state.decode_telemetry().per_layer_waits, 0);
    assert_eq!(hit_prof.fences_per_token(), 1);
    assert!(max_logit_diff(&hit_logits, &ref_logits) <= LOGIT_TOLERANCE);

    // 2. Cold miss on 1 of `TOP_K = 2` routed experts with `expert_store.is_some()` & no timeline gate:
    // Two-Phase shared+resident GPU overlap must engage and match ground-truth logits.
    let l1_routed_0 = ExpertId::new(ref_state.model_state.prev_topk[1].as_deref().expect("l1")[0]);
    let mut miss_res = populate_all_slots(&model, &pool);
    let old_slot = miss_res
        .get_resident_slot(LayerIdx::new(1), l1_routed_0)
        .expect("slot");
    assert!(miss_res.evict_expert(LayerIdx::new(1), l1_routed_0));
    zero_slot(&model, &pool, old_slot);
    let mut miss_coord = PrefetchCoordinator::new(
        miss_res,
        Arc::clone(&io_pool),
        Arc::clone(&pool),
        &stream_opts,
    );
    miss_coord.set_routing_top_k(TOP_K)?;
    let mut miss_state = SessionState::from_config(&config)
        .with_slot_pool(Arc::clone(&pool))
        .with_io_pool(Arc::clone(&io_pool))
        .with_coordinator(miss_coord);
    miss_state.ensure_gpu_state(&model)?;
    miss_state.set_sampling_options(SamplingOptions::greedy());
    let mut miss_logits = vec![0.0_f32; config.vocab_size];
    decode_step_native(&model, TEST_TOKEN_0, &mut miss_state, &mut miss_logits)?;
    assert!(max_logit_diff(&miss_logits, &ref_logits) <= LOGIT_TOLERANCE);

    // 3. `stage_all_prerouter` zero-alloc inner `Vec` capacity reuse across consecutive steps.
    for exp_idx in 0..=TOP_K {
        assert!(
            miss_state
                .residency_mut()
                .expect("residency")
                .evict_expert(LayerIdx::new(3), ExpertId::new(exp_idx))
        );
    }
    let batched = build_test_batched_prerouter();
    miss_state.stage_all_prerouter(&model, &batched);
    let ptr_before = miss_state
        .predicted_logits
        .get(&1)
        .map_or(std::ptr::null(), Vec::as_ptr);
    assert!(!ptr_before.is_null());
    decode_step_native(&model, TEST_TOKEN_1, &mut miss_state, &mut miss_logits)?;
    miss_state.stage_all_prerouter(&model, &batched);
    let ptr_after = miss_state
        .predicted_logits
        .get(&1)
        .map_or(std::ptr::null(), Vec::as_ptr);
    assert_eq!(ptr_before, ptr_after);
    Ok(())
}

fn build_vulkan_gqa_moe_lockstep_model() -> Model {
    let vk_ctx: Arc<dyn ComputeDevice> = Arc::new(Context::new().expect("Vulkan Context"));
    let spec_json = TinyModelSpec {
        num_layers: NUM_LAYERS,
        num_experts: NUM_EXPERTS,
        hidden_size: HIDDEN_SIZE,
        intermediate_size: INTERMEDIATE_SIZE,
        group_size: GROUP_SIZE,
        vocab_size: VOCAB_SIZE,
    }
    .config_json_string();
    let mut spec = ModelConfig::from_json_str(&spec_json)
        .expect("config")
        .to_spec();
    spec.attn_cfgs = vec![AttentionSpec::Gqa(GqaSpec {
        q_heads: HeadCount::new(LOCKSTEP_GQA_HEADS),
        kv_heads: HeadCount::new(LOCKSTEP_GQA_HEADS),
        head_dim: LOCKSTEP_GQA_HEAD_DIM,
        qkv_bias: false,
        qk_norm: None,
        sliding_window: None,
        logit_softcap: None,
        attn_output_gate: false,
        rope_mode: flm_common::GqaRopeMode::Rotary,
    })];
    for mlp_cfg in &mut spec.mlp_cfgs {
        if let MlpSpec::Moe(moe_spec) = mlp_cfg {
            moe_spec.top_k = ExpertCount::new(TOP_K);
        }
    }
    for layer in &mut spec.layers {
        layer.attention = AttentionKind::Gqa;
        layer.attn_cfg = CfgIdx::new(0);
    }
    let mut cfg = ModelConfig::from_spec(&spec);
    cfg.num_experts = NUM_EXPERTS;
    cfg.num_experts_per_tok = TOP_K;
    build_seeded_random_model(vk_ctx, &cfg, SEED_L174)
}

fn mark_lockstep_sessions_device_resident(states: [&mut SessionState; 2]) {
    for s in states {
        s.mark_device_state_dirty();
        for ls in &mut s.model_state.layers {
            if let LayerState::Gqa(gqa) = ls {
                gqa.k.clear();
                gqa.v.clear();
            }
        }
    }
}

fn assert_zero_host_kv_readbacks(states: [&SessionState; 2]) {
    for s in states {
        assert!(s.is_device_state_dirty());
        for ls in &s.model_state.layers {
            if let LayerState::Gqa(gqa) = ls {
                assert!(
                    gqa.k.is_empty(),
                    "Steady-state GPU lockstep must perform 0 D2H KV readbacks"
                );
            }
        }
    }
}

#[test]
fn test_gpu_lockstep_steady_state_zero_readback_and_rewind_parity()
-> Result<(), Box<dyn std::error::Error>> {
    let _guard = flm_testkit::gpu::serial_guard();
    let model = build_vulkan_gqa_moe_lockstep_model();
    let vocab = model.config.vocab_size;

    let (mut first_state, mut second_state) = (
        SessionState::for_model(&model),
        SessionState::for_model(&model),
    );
    let mut scratch_logits = vec![0.0_f32; vocab];
    prefill(
        &model,
        &PROMPT_LOCKSTEP_A,
        &mut first_state,
        None,
        &mut scratch_logits,
    )?;
    prefill(
        &model,
        &PROMPT_LOCKSTEP_B,
        &mut second_state,
        None,
        &mut scratch_logits,
    )?;
    let (mut first_ref, mut second_ref) = (first_state.clone(), second_state.clone());
    mark_lockstep_sessions_device_resident([&mut first_state, &mut second_state]);

    let (mut first_logits, mut second_logits) = (vec![0.0_f32; vocab], vec![0.0_f32; vocab]);
    let (first_branch_pos, second_branch_pos) = (
        u32::try_from(first_state.step)?,
        u32::try_from(second_state.step)?,
    );
    let mut initial_slots = [
        HeterogeneousBranchSlot {
            branch_idx: 0,
            token: LOCKSTEP_STEP_1[0],
            pos_offset: first_branch_pos,
            seq_len: first_branch_pos,
            state: &mut first_state,
            out_logits: &mut first_logits,
        },
        HeterogeneousBranchSlot {
            branch_idx: 1,
            token: LOCKSTEP_STEP_1[1],
            pos_offset: second_branch_pos,
            seq_len: second_branch_pos,
            state: &mut second_state,
            out_logits: &mut second_logits,
        },
    ];
    let first_metrics = decode_step_heterogeneous_lockstep(
        &model,
        &mut initial_slots,
        PositionVectorMode::HeterogeneousVector,
    )?;
    assert_eq!(
        first_metrics.execution,
        LockstepExecution::BatchedGpuAllWeights
    );
    assert_zero_host_kv_readbacks([&first_state, &second_state]);

    let raw_logits_opts = SamplingOptions {
        min_p: Some(0.05),
        ..SamplingOptions::default()
    };
    first_ref.set_sampling_options(raw_logits_opts);
    second_ref.set_sampling_options(raw_logits_opts);
    let (mut first_ref_logits, mut second_ref_logits) =
        (vec![0.0_f32; vocab], vec![0.0_f32; vocab]);
    decode_step(
        &model,
        LOCKSTEP_STEP_1[0],
        &mut first_ref,
        &mut first_ref_logits,
    )?;
    decode_step(
        &model,
        LOCKSTEP_STEP_1[1],
        &mut second_ref,
        &mut second_ref_logits,
    )?;
    assert!(f64::from(max_logit_diff(&first_logits, &first_ref_logits)) <= TOL_QMV_CPU_GPU_F32);
    assert!(f64::from(max_logit_diff(&second_logits, &second_ref_logits)) <= TOL_QMV_CPU_GPU_F32);

    let mut reusable = Vec::with_capacity(16);
    let ptr_init = reusable.as_ptr();
    extend_routed_experts_for_session_layer(&model, &first_state, 1, &mut reusable);
    assert_eq!(
        reusable,
        routed_experts_for_session_layer(&model, &first_state, 1)
    );
    assert_eq!(reusable.as_ptr(), ptr_init);

    // Advance `second_state` then rewind `second_state` back to `second_branch_pos` during lockstep.
    decode_step(&model, TEST_TOKEN_0, &mut second_state, &mut second_logits)?;
    let first_next_pos = u32::try_from(first_state.step)?;
    let mut slots_rewind = [
        HeterogeneousBranchSlot {
            branch_idx: 0,
            token: LOCKSTEP_STEP_2[0],
            pos_offset: first_next_pos,
            seq_len: first_next_pos,
            state: &mut first_state,
            out_logits: &mut first_logits,
        },
        HeterogeneousBranchSlot {
            branch_idx: 1,
            token: LOCKSTEP_STEP_1[1],
            pos_offset: second_branch_pos,
            seq_len: second_branch_pos,
            state: &mut second_state,
            out_logits: &mut second_logits,
        },
    ];
    let rewind_metrics = decode_step_heterogeneous_lockstep(
        &model,
        &mut slots_rewind,
        PositionVectorMode::HeterogeneousVector,
    )?;
    assert_eq!(
        rewind_metrics.execution,
        LockstepExecution::BatchedGpuAllWeights
    );
    assert_eq!(second_state.step, (second_branch_pos as usize) + 1);
    decode_step(
        &model,
        LOCKSTEP_STEP_2[0],
        &mut first_ref,
        &mut first_ref_logits,
    )?;
    assert!(f64::from(max_logit_diff(&first_logits, &first_ref_logits)) <= TOL_QMV_CPU_GPU_F32);
    assert!(f64::from(max_logit_diff(&second_logits, &second_ref_logits)) <= TOL_QMV_CPU_GPU_F32);
    Ok(())
}

#[test]
fn test_prompt_lookup_4way_tls_and_ngram_session_cache_incremental_shared_prefix() {
    let mut drafter = PromptLookupDrafter::new(4, 3);
    drafter.reset();
    assert_eq!(PromptLookupDrafter::tls_index_rebuilds(), 0);

    let shared_prefix: Vec<u32> = (1000..1000 + SHARED_SYSTEM_PREFIX_LEN_U32).collect();
    let mut alpha_history = shared_prefix.clone();
    alpha_history.extend_from_slice(&[201, 202, 203, 204, 211, 212, 213]);
    alpha_history.extend_from_slice(&[221, 222, 223, 224, 231, 232, 233]);
    alpha_history.extend((0..SESSION_BODY_LEN).map(|i| 3000 + u32::try_from(i).expect("u32")));
    alpha_history.extend_from_slice(&[201, 202, 203, 204]);

    let mut beta_history = shared_prefix;
    beta_history.extend_from_slice(&[501, 502, 503, 504, 511, 512, 513]);
    beta_history.extend_from_slice(&[521, 522, 523, 524, 531, 532, 533]);
    beta_history.extend((0..(SESSION_BODY_LEN + 4)).map(|i| 6000 + u32::try_from(i).expect("u32")));
    beta_history.extend_from_slice(&[501, 502, 503, 504]);

    assert!(alpha_history.len() >= flm_engine::speculative::PROMPT_LOOKUP_INDEX_MIN_CONTEXT_LEN);
    assert!(beta_history.len() > alpha_history.len());
    assert_eq!(
        &alpha_history[..SHARED_SYSTEM_PREFIX_LEN],
        &beta_history[..SHARED_SYSTEM_PREFIX_LEN]
    );

    assert_eq!(
        drafter.draft(&alpha_history, DRAFT_MAX_K),
        vec![211, 212, 213]
    );
    assert_eq!(
        drafter.draft(&beta_history, DRAFT_MAX_K),
        vec![511, 512, 513]
    );
    assert_eq!(PromptLookupDrafter::tls_index_rebuilds(), 2);

    for step in 0..INTERLEAVED_STEPS {
        let step_u32 = u32::try_from(step).expect("u32");
        alpha_history.push(7000 + step_u32);
        beta_history.push(8000 + step_u32);
        let alpha_draft = drafter.draft(&alpha_history, DRAFT_MAX_K);
        let beta_draft = drafter.draft(&beta_history, DRAFT_MAX_K);
        assert!(alpha_draft.len() <= DRAFT_MAX_K);
        assert!(beta_draft.len() <= DRAFT_MAX_K);
    }
    alpha_history.extend_from_slice(&[201, 202, 203, 204]);
    beta_history.extend_from_slice(&[501, 502, 503, 504]);
    assert_eq!(
        drafter.draft(&alpha_history, DRAFT_MAX_K),
        vec![7000, 7001, 7002]
    );
    assert_eq!(
        drafter.draft(&beta_history, DRAFT_MAX_K),
        vec![8000, 8001, 8002]
    );
    alpha_history.extend_from_slice(&[221, 222, 223, 224]);
    beta_history.extend_from_slice(&[521, 522, 523, 524]);
    assert_eq!(
        drafter.draft(&alpha_history, DRAFT_MAX_K),
        vec![231, 232, 233]
    );
    assert_eq!(
        drafter.draft(&beta_history, DRAFT_MAX_K),
        vec![531, 532, 533]
    );
    assert_eq!(PromptLookupDrafter::tls_index_rebuilds(), 2);

    let mut cache = NgramSessionCache::new();
    assert_eq!(cache.byte_footprint(), NGRAM_SESSION_CACHE_BYTES);
    let mut seq: Vec<u32> = (1..=INITIAL_SEQ_LEN_U32).collect();
    cache.observe_sequence(&seq);
    assert_eq!(cache.total_insertions(), EXPECTED_INITIAL_INSERTIONS);

    seq.push(9999);
    cache.observe_sequence(&seq);
    assert_eq!(
        cache.total_insertions(),
        EXPECTED_INITIAL_INSERTIONS + EXPECTED_DELTA_INSERTIONS_PER_TOKEN
    );
    assert_eq!(cache.lookup_3gram(254, 255, 256), Some(9999));

    let mut distinct_seq: Vec<u32> = (1..=SHARED_SYSTEM_PREFIX_LEN_U32).collect();
    distinct_seq.extend_from_slice(&[4242, 4343, 4444, 4545]);
    while distinct_seq.len() <= seq.len() {
        distinct_seq.push(50_000 + u32::try_from(distinct_seq.len()).expect("u32"));
    }
    cache.observe_sequence(&distinct_seq);
    assert_eq!(cache.lookup_3gram(4242, 4343, 4444), Some(4545));

    let mut cascade = SpeculativeCascadeDrafter::new();
    let mut cascade_seq: Vec<u32> = (10..10 + INITIAL_SEQ_LEN_U32).collect();
    let initial_draft = cascade.draft(&cascade_seq, DRAFT_MAX_K);
    assert!(initial_draft.len() <= DRAFT_MAX_K);
    let before_ins = cascade.dynamic_ngram_cache().total_insertions();
    cascade_seq.push(77_777);
    let next_draft = cascade.draft(&cascade_seq, DRAFT_MAX_K);
    assert!(next_draft.len() <= DRAFT_MAX_K);
    assert_eq!(
        cascade.dynamic_ngram_cache().total_insertions() - before_ins,
        EXPECTED_DELTA_INSERTIONS_PER_TOKEN
    );
}
