// verification-level: V5
//! V5: End-to-end GPU verification for `L184.A` — shared immutable `SharedPrerouterWeights`
//! and `SharedResidualGateCascadeWeights` across `ModelGpuRuntimeCache` slots (`#1..#4`),
//! live device allocation deltas, per-session mutable buffer isolation, bit-identical greedy
//! token generation under concurrent token-by-token interleaving, and clean `EXPERT_HISTORY_EMPTY`
//! / cascade reset on pooled slot reuse.
#![forbid(unsafe_code)]
#![cfg(test)]

use std::{collections::BTreeSet, error::Error, sync::Arc};

use fast_rands::Rand;
use flm_engine::{
    SessionState, decode_step, gpu_decode_state::GpuDecodeState, prefill, sampling::SamplingOptions,
};
use flm_model::{
    ModelConfig,
    model::{MlpModule, Model, graph_weights::ExpertResidency},
    modules::{
        linear::Linear,
        prerouter::{FeatureTopKMode, PrerouterHead},
    },
};
use flm_ops::kernels::EXPERT_HISTORY_EMPTY;
use flm_stream::{
    MultiChunkSlotPool, PrefetchCoordinator, ResidencyManager, SlotPool, StreamOptions,
};
use flm_testkit::TinyModelSpec;
use gpu_compute::{BufferHandle, ComputeDevice, vulkan::Context};

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

const TEST_NUM_LAYERS: usize = 8;
const TEST_SEED: u64 = 0x5EED_184A_0001;
const TEST_PREROUTER_HIDDEN_DIM: usize = 512;
const FEATURE_HISTORY_SLOTS: usize = 2;
const CONSUMER_LAYER_OFFSET: usize = 1;
const PRNG_WORD_RANGE: f32 = 65_536.0;
const WEIGHT_CENTER: f32 = 0.5;
const WEIGHT_SCALE: f32 = 0.06;
const CONCURRENT_SLOT_COUNT: usize = 4;
const DECODE_STEPS: usize = 10;
const TEST_SLOT_POOL_SLOTS: usize = 16;
const TEST_SLOT_POOL_SLOT_BYTES: usize = 4096;
const PROMPT_A: [u32; 4] = [3, 11, 27, 45];
const PROMPT_B: [u32; 5] = [9, 62, 104, 189, 211];
const MUTATED_PROBE_SCALE: f32 = -0.37;
const LORA_RANK: usize = 4;
const LORA_SCALE: f32 = 1.25;
const LORA_EVEN_VAL: f32 = 0.2;
const LORA_ODD_VAL: f32 = -0.15;
const PREDICTION_ZERO: u32 = 0;
const SLOT_DELTA_TOLERANCE_DIVISOR: u64 = 4;

fn seeded_f32_vec(rng: &mut fast_rands::RomuDuoJrRand, len: usize) -> Vec<f32> {
    (0..len)
        .map(|_idx| {
            let [lo, hi, ..] = rng.next().to_le_bytes();
            let unit = f32::from(u16::from_le_bytes([lo, hi])) / PRNG_WORD_RANGE;
            (unit - WEIGHT_CENTER) * WEIGHT_SCALE
        })
        .collect()
}

fn build_seeded_head(
    owner_layer: usize,
    config: &ModelConfig,
    rng: &mut fast_rands::RomuDuoJrRand,
) -> PrerouterHead {
    let num_experts = config.num_experts;
    let feat_dim = config.hidden_size + FEATURE_HISTORY_SLOTS * num_experts;
    let linear_init = Linear::new(
        feat_dim,
        num_experts,
        seeded_f32_vec(rng, num_experts * feat_dim),
        None,
    );
    let fc1 = Linear::new(
        feat_dim,
        TEST_PREROUTER_HIDDEN_DIM,
        seeded_f32_vec(rng, TEST_PREROUTER_HIDDEN_DIM * feat_dim),
        None,
    );
    let fc2 = Linear::new(
        TEST_PREROUTER_HIDDEN_DIM,
        num_experts,
        seeded_f32_vec(rng, num_experts * TEST_PREROUTER_HIDDEN_DIM),
        None,
    );
    PrerouterHead::new(
        owner_layer,
        linear_init,
        fc1,
        fc2,
        FeatureTopKMode::Executed,
    )
}

fn build_moe_prerouter_cascade_model(
    ctx: Arc<dyn ComputeDevice>,
) -> TestResult<(ModelConfig, Model)> {
    let spec = TinyModelSpec {
        num_layers: TEST_NUM_LAYERS,
        ..TinyModelSpec::default()
    };
    let config = ModelConfig::from_json_str(&spec.config_json_string())?;
    let mut model =
        flm_engine::state_machine::drivers::build_seeded_random_model(ctx, &config, TEST_SEED);
    let mut rng = fast_rands::RomuDuoJrRand::with_seed(TEST_SEED ^ 0xA5A5_5A5A);
    let total_layers = model.layers.len();
    for (layer_idx, layer) in model.layers.iter_mut().enumerate() {
        let is_moe = matches!(layer.mlp, MlpModule::Moe(_));
        if is_moe && layer_idx + CONSUMER_LAYER_OFFSET < total_layers {
            layer.prerouter = Some(build_seeded_head(layer_idx, &config, &mut rng));
        }
    }
    Ok((config, model))
}

fn build_device_slot_pool(model: &Model) -> TestResult<Arc<dyn SlotPool>> {
    let slot_bytes = model.expert_bundle_bytes().max(TEST_SLOT_POOL_SLOT_BYTES);
    let pool =
        MultiChunkSlotPool::from_device(model.context.as_ref(), TEST_SLOT_POOL_SLOTS, slot_bytes)?;
    let arc_pool: Arc<dyn SlotPool> = Arc::new(pool);
    Ok(arc_pool)
}

fn init_gpu_session_with_verify_lookahead(
    config: &ModelConfig,
    model: &Model,
    slot_pool: &Arc<dyn SlotPool>,
) -> TestResult<(SessionState, Arc<GpuDecodeState>)> {
    let mut session = SessionState::from_config(config);
    session.set_sampling_options(SamplingOptions::greedy());
    session.set_cpu_logits_required(false);
    let gpu = Arc::clone(session.ensure_gpu_state(model)?);
    let options = StreamOptions::default();
    let coordinator = PrefetchCoordinator::with_optional_io(
        ResidencyManager::new(slot_pool.num_slots()),
        None,
        Arc::clone(slot_pool),
        &options,
    );
    session.coordinator = Some(coordinator);
    Ok((session, gpu))
}

#[derive(Debug, PartialEq, Eq)]
struct SessionTrajectory {
    tokens: Vec<u32>,
    per_step_predictions: Vec<Vec<(usize, Vec<usize>)>>,
    per_step_history: Vec<Vec<u32>>,
}

fn snapshot_sorted_predictions(state: &SessionState) -> Vec<(usize, Vec<usize>)> {
    let mut entries: Vec<(usize, Vec<usize>)> = state
        .predicted_experts
        .iter()
        .map(|(&layer, experts)| (layer, experts.clone()))
        .collect();
    entries.sort_by_key(|&(layer, _)| layer);
    entries
}

fn sample_greedy_step(state: &SessionState, logits: &mut [f32]) -> TestResult<u32> {
    let greedy = SamplingOptions::greedy();
    let tok = state.sample_token_step_with_workspace(
        logits,
        &state.token_history,
        &greedy,
        None,
        None,
    )?;
    Ok(tok)
}

fn run_single_session_baseline(
    config: &ModelConfig,
    model: &Model,
    slot_pool: &Arc<dyn SlotPool>,
    prompt: &[u32],
) -> TestResult<SessionTrajectory> {
    let (mut session, _gpu) = init_gpu_session_with_verify_lookahead(config, model, slot_pool)?;
    let mut logits = vec![0.0_f32; config.vocab_size];
    prefill(model, prompt, &mut session, None, &mut logits)?;
    let mut next_tok = sample_greedy_step(&session, &mut logits)?;
    session.token_history.push(next_tok);

    let mut tokens = Vec::with_capacity(DECODE_STEPS);
    let mut per_step_predictions = Vec::with_capacity(DECODE_STEPS);
    let mut per_step_history = Vec::with_capacity(DECODE_STEPS);
    tokens.push(next_tok);

    for _step_idx in 1..DECODE_STEPS {
        decode_step(model, next_tok, &mut session, &mut logits)?;
        next_tok = sample_greedy_step(&session, &mut logits)?;
        session.token_history.push(next_tok);
        tokens.push(next_tok);
        per_step_predictions.push(snapshot_sorted_predictions(&session));
        let gpu = session
            .gpu_state
            .as_ref()
            .ok_or("missing gpu_state during baseline decode")?;
        let prerouter = gpu
            .prerouter
            .as_ref()
            .ok_or("missing prerouter stage during baseline decode")?;
        per_step_history.push(prerouter.expert_history().read()?);
    }

    session.detach_device_state();
    Ok(SessionTrajectory {
        tokens,
        per_step_predictions,
        per_step_history,
    })
}

fn current_allocated_bytes(ctx: &dyn ComputeDevice) -> TestResult<u64> {
    let usage = ctx
        .memory_usage()
        .ok_or("expected ComputeDevice::memory_usage() on Vulkan context")?;
    Ok(usage.allocated_bytes)
}

fn verify_shared_weights_and_distinct_slot_handles(
    sessions: &[SessionState],
    first_gpu: &GpuDecodeState,
) -> TestResult<BTreeSet<BufferHandle>> {
    let first_prerouter = first_gpu
        .prerouter
        .as_ref()
        .ok_or("slot #1 missing DevicePrerouterStage")?;
    let first_cascade = first_gpu
        .residual_gate_cascade
        .as_ref()
        .ok_or("slot #1 missing DeviceResidualGateCascade")?;

    let mut gpu_ptrs = BTreeSet::new();
    let mut history_handles: BTreeSet<BufferHandle> = BTreeSet::new();
    let mut prediction_handles: BTreeSet<BufferHandle> = BTreeSet::new();
    let mut probe_buf_handles: BTreeSet<BufferHandle> = BTreeSet::new();
    let mut probability_buf_handles: BTreeSet<BufferHandle> = BTreeSet::new();
    let mut top_m_handles: BTreeSet<BufferHandle> = BTreeSet::new();

    for (idx, session) in sessions.iter().enumerate() {
        let gpu = session
            .gpu_state
            .as_ref()
            .ok_or("session missing gpu_state")?;
        let prerouter = gpu
            .prerouter
            .as_ref()
            .ok_or("session missing DevicePrerouterStage")?;
        let cascade = gpu
            .residual_gate_cascade
            .as_ref()
            .ok_or("session missing DeviceResidualGateCascade")?;

        assert!(
            Arc::ptr_eq(first_prerouter.shared_weights(), prerouter.shared_weights()),
            "slot #{} did not share Arc<SharedPrerouterWeights> with slot #1",
            idx + 1
        );
        assert!(
            Arc::ptr_eq(first_cascade.shared_weights(), cascade.shared_weights()),
            "slot #{} did not share Arc<SharedResidualGateCascadeWeights> with slot #1",
            idx + 1
        );
        assert_eq!(
            first_cascade.rms_norm_weights_buf.device_buffer().handle(),
            cascade.rms_norm_weights_buf.device_buffer().handle(),
            "slot #{} must share rms_norm_weights_buf handle",
            idx + 1
        );
        assert_eq!(
            first_cascade
                .cascade_gate_weights_buf
                .device_buffer()
                .handle(),
            cascade.cascade_gate_weights_buf.device_buffer().handle(),
            "slot #{} must share cascade_gate_weights_buf handle",
            idx + 1
        );

        gpu_ptrs.insert(Arc::as_ptr(gpu) as usize);
        history_handles.insert(prerouter.expert_history().device_buffer().handle());
        prediction_handles.insert(prerouter.predictions().device_buffer().handle());
        probe_buf_handles.insert(cascade.probe_h_buf.device_buffer().handle());
        probability_buf_handles.insert(cascade.out_probs_buf.device_buffer().handle());
        top_m_handles.insert(cascade.out_top_m_early_buf.device_buffer().handle());
    }

    assert_eq!(gpu_ptrs.len(), CONCURRENT_SLOT_COUNT);
    assert_eq!(history_handles.len(), CONCURRENT_SLOT_COUNT);
    assert_eq!(prediction_handles.len(), CONCURRENT_SLOT_COUNT);
    assert_eq!(probe_buf_handles.len(), CONCURRENT_SLOT_COUNT);
    assert_eq!(probability_buf_handles.len(), CONCURRENT_SLOT_COUNT);
    assert_eq!(top_m_handles.len(), CONCURRENT_SLOT_COUNT);
    Ok(history_handles)
}

fn verify_lora_rebind_isolation(
    config: &ModelConfig,
    model: &Model,
    slot0_mut: &mut SessionState,
) -> TestResult {
    let (slot0_hist_handle, slot0_probe_handle, shared_pre_arc, shared_cas_arc) = {
        let origin_gpu = slot0_mut
            .gpu_state
            .as_ref()
            .ok_or("slot #1 missing gpu_state")?;
        let origin_pre = origin_gpu
            .prerouter
            .as_ref()
            .ok_or("slot #1 missing DevicePrerouterStage")?;
        let origin_cas = origin_gpu
            .residual_gate_cascade
            .as_ref()
            .ok_or("slot #1 missing DeviceResidualGateCascade")?;
        (
            origin_pre.expert_history().device_buffer().handle(),
            origin_cas.probe_h_buf.device_buffer().handle(),
            Arc::clone(origin_pre.shared_weights()),
            Arc::clone(origin_cas.shared_weights()),
        )
    };

    let mut lora_bound = model.rebind_context(Arc::clone(&model.context));
    lora_bound.cached_kernels = Arc::clone(&model.cached_kernels);
    lora_bound.lora_base_graph_weights = Some(Arc::downgrade(&model.cached_graph_weights));
    let d = config.hidden_size;
    let v = config.vocab_size;
    let lora_a: Vec<f32> = (0..(LORA_RANK * d))
        .map(|i| {
            if i % 2 == 0 {
                LORA_EVEN_VAL
            } else {
                LORA_ODD_VAL
            }
        })
        .collect();
    let lora_b = vec![LORA_EVEN_VAL; v * LORA_RANK];
    lora_bound.lm_head_lora = Some(flm_model::modules::lora::LoraDelta::new_with_scale(
        "lm_head", d, v, LORA_SCALE, lora_a, lora_b,
    )?);

    let rebound_gpu = slot0_mut.ensure_gpu_state(&lora_bound)?;
    let rebound_pre = rebound_gpu
        .prerouter
        .as_ref()
        .ok_or("rebound_gpu missing prerouter")?;
    let rebound_cas = rebound_gpu
        .residual_gate_cascade
        .as_ref()
        .ok_or("rebound_gpu missing cascade")?;
    assert!(Arc::ptr_eq(&shared_pre_arc, rebound_pre.shared_weights()));
    assert!(Arc::ptr_eq(&shared_cas_arc, rebound_cas.shared_weights()));
    assert_ne!(
        slot0_hist_handle,
        rebound_pre.expert_history().device_buffer().handle(),
        "rebound GpuDecodeState must isolate mutable expert_history_buf from origin slot"
    );
    assert_ne!(
        slot0_probe_handle,
        rebound_cas.probe_h_buf.device_buffer().handle(),
        "rebound GpuDecodeState must isolate mutable probe_h_buf from origin slot"
    );
    Ok(())
}

#[test]
fn test_single_upload_across_four_concurrent_slots_and_rebind_isolation() -> TestResult {
    let ctx: Arc<dyn ComputeDevice> = Arc::new(Context::new()?);
    let (config, model) = build_moe_prerouter_cascade_model(Arc::clone(&ctx))?;

    // Pre-compile kernels and upload base GraphWeights so slot memory deltas isolate session/stage allocations.
    let kernels = model.ensure_kernels()?;
    let base_weights = model.ensure_graph_weights_with_residency(ExpertResidency::Static)?;

    let mut sessions: Vec<SessionState> = Vec::with_capacity(CONCURRENT_SLOT_COUNT);
    let mut alloc_deltas: Vec<u64> = Vec::with_capacity(CONCURRENT_SLOT_COUNT);
    let mut init_micros: Vec<u128> = Vec::with_capacity(CONCURRENT_SLOT_COUNT);

    for _slot_idx in 0..CONCURRENT_SLOT_COUNT {
        let mut session = SessionState::from_config(&config);
        let bytes_before = current_allocated_bytes(ctx.as_ref())?;
        let t0 = flm_common::Clock::now();
        let _gpu = session.ensure_gpu_state(&model)?;
        let elapsed_us = t0.elapsed().as_micros();
        let bytes_after = current_allocated_bytes(ctx.as_ref())?;
        alloc_deltas.push(bytes_after.saturating_sub(bytes_before));
        init_micros.push(elapsed_us);
        sessions.push(session);
    }

    let first_gpu = sessions
        .first()
        .and_then(|s| s.gpu_state.as_ref())
        .ok_or("slot #1 missing gpu_state")?;
    let first_prerouter = first_gpu
        .prerouter
        .as_ref()
        .ok_or("slot #1 missing DevicePrerouterStage")?;
    let first_cascade = first_gpu
        .residual_gate_cascade
        .as_ref()
        .ok_or("slot #1 missing DeviceResidualGateCascade")?;

    assert!(
        first_prerouter.heads().is_f16() && !first_prerouter.heads().is_q4(),
        "expected packed f16 BatchedPrerouter with zero Q4 precision loss or f32 dual copy (L188.B)"
    );
    let expected_headless_cascade_layers = (1..TEST_NUM_LAYERS)
        .filter(|&l| {
            model
                .layers
                .get(l - 1)
                .is_none_or(|owner| owner.prerouter.is_none())
        })
        .count();
    assert_eq!(
        first_cascade.cascade.layers.len(),
        expected_headless_cascade_layers,
        "expected ResidualGateCascade to include only headless early MoE layers (L188.B)"
    );

    let shared_prerouter_bytes = first_prerouter.shared_weights().immutable_buffer_bytes();
    let shared_cascade_bytes = first_cascade.shared_weights().immutable_buffer_bytes();
    let total_immutable_stage_bytes = shared_prerouter_bytes.saturating_add(shared_cascade_bytes);
    assert!(
        shared_prerouter_bytes > 0 && shared_cascade_bytes > 0,
        "expected non-zero immutable prerouter ({shared_prerouter_bytes}) and cascade ({shared_cascade_bytes}) bytes"
    );

    let slot1_delta = *alloc_deltas.first().ok_or("missing slot #1 alloc delta")?;
    let slot2_baseline = *alloc_deltas.get(1).ok_or("missing slot #2 alloc delta")?;
    let _slot1_us = *init_micros.first().ok_or("missing slot #1 latency")?;
    // L188.B: packed IEEE f16x2 weights hold exactly 2 bytes per parameter with zero dual f32 copy.
    let head_count = first_prerouter.owner_layers().len() as u64;
    let feat_dim_u64 = first_prerouter.heads().feat_dim as u64;
    let hidden_dim_u64 = first_prerouter.heads().hidden_dim as u64;
    let experts_u64 = first_prerouter.heads().num_experts as u64;
    let expected_f16_weight_bytes = head_count
        * (experts_u64 * feat_dim_u64
            + hidden_dim_u64 * feat_dim_u64
            + experts_u64 * hidden_dim_u64)
        * 2;
    assert_eq!(
        first_prerouter.total_weight_bytes(),
        expected_f16_weight_bytes,
        "packed f16 prerouter weights must occupy strictly 2 B/param with zero dual f32 shadow copy"
    );
    let slot_delta_tolerance = shared_prerouter_bytes.div_euclid(SLOT_DELTA_TOLERANCE_DIVISOR);
    for (offset, &slot_delta) in alloc_deltas.iter().skip(1).enumerate() {
        let slot_num = offset + 2;
        assert!(
            slot1_delta >= slot_delta.saturating_add(total_immutable_stage_bytes),
            "slot #1 delta ({slot1_delta} B) must exceed slot #{slot_num} delta ({slot_delta} B) by at least immutable stage bytes ({total_immutable_stage_bytes} B)"
        );
        // Slots #2..#4 allocate identical per-session KV + scratch only (never re-uploading shared weights).
        let diff = slot_delta.abs_diff(slot2_baseline);
        assert!(
            diff < slot_delta_tolerance,
            "slot #{slot_num} delta ({slot_delta} B) must match slot #2 per-session baseline ({slot2_baseline} B) without re-uploading shared weights ({shared_prerouter_bytes} B)"
        );
    }

    let history_handles = verify_shared_weights_and_distinct_slot_handles(&sessions, first_gpu)?;

    // Direct `GpuDecodeState::with_shared_resources` must also reuse ModelGpuRuntimeCache's shared weights.
    let direct_bytes_before = current_allocated_bytes(ctx.as_ref())?;
    let direct_gpu = GpuDecodeState::with_shared_resources(
        Arc::clone(&kernels),
        Arc::clone(&base_weights),
        &model,
    )?;
    let direct_delta = current_allocated_bytes(ctx.as_ref())?.saturating_sub(direct_bytes_before);
    assert!(
        slot1_delta >= direct_delta.saturating_add(total_immutable_stage_bytes),
        "GpuDecodeState::with_shared_resources delta ({direct_delta} B) must reuse cached shared weights ({total_immutable_stage_bytes} B) relative to slot #1 ({slot1_delta} B)"
    );
    let direct_prerouter = direct_gpu
        .prerouter
        .as_ref()
        .ok_or("direct_gpu missing prerouter")?;
    let direct_cascade = direct_gpu
        .residual_gate_cascade
        .as_ref()
        .ok_or("direct_gpu missing cascade")?;
    assert!(Arc::ptr_eq(
        first_prerouter.shared_weights(),
        direct_prerouter.shared_weights()
    ));
    assert!(Arc::ptr_eq(
        first_cascade.shared_weights(),
        direct_cascade.shared_weights()
    ));
    assert!(
        !history_handles.contains(&direct_prerouter.expert_history().device_buffer().handle()),
        "direct_gpu must own a distinct expert_history_buf"
    );

    let slot0_mut = sessions.first_mut().ok_or("missing slot #1")?;
    verify_lora_rebind_isolation(&config, &model, slot0_mut)
}

struct ActiveDecodeLane {
    session: SessionState,
    gpu: Arc<GpuDecodeState>,
    logits: Vec<f32>,
    last_token: u32,
    trajectory: SessionTrajectory,
}

impl ActiveDecodeLane {
    fn start(
        config: &ModelConfig,
        model: &Model,
        slot_pool: &Arc<dyn SlotPool>,
        prompt: &[u32],
    ) -> TestResult<Self> {
        let (mut session, gpu) = init_gpu_session_with_verify_lookahead(config, model, slot_pool)?;
        let mut logits = vec![0.0_f32; config.vocab_size];
        prefill(model, prompt, &mut session, None, &mut logits)?;
        let first_tok = sample_greedy_step(&session, &mut logits)?;
        session.token_history.push(first_tok);
        let trajectory = SessionTrajectory {
            tokens: vec![first_tok],
            per_step_predictions: Vec::with_capacity(DECODE_STEPS),
            per_step_history: Vec::with_capacity(DECODE_STEPS),
        };
        Ok(Self {
            session,
            gpu,
            logits,
            last_token: first_tok,
            trajectory,
        })
    }

    fn advance_one_token(&mut self, model: &Model) -> TestResult {
        decode_step(model, self.last_token, &mut self.session, &mut self.logits)?;
        let next_tok = sample_greedy_step(&self.session, &mut self.logits)?;
        self.session.token_history.push(next_tok);
        self.last_token = next_tok;
        Ok(())
    }

    fn record_step_observation(&mut self) -> TestResult {
        let prerouter = self
            .gpu
            .prerouter
            .as_ref()
            .ok_or("active lane missing prerouter")?;
        self.trajectory.tokens.push(self.last_token);
        self.trajectory
            .per_step_predictions
            .push(snapshot_sorted_predictions(&self.session));
        self.trajectory
            .per_step_history
            .push(prerouter.expert_history().read()?);
        Ok(())
    }
}

struct ExpectedCascadeDefaults {
    probe: Vec<f32>,
    probabilities: Vec<f32>,
    top_m: Vec<u32>,
}

fn verify_detached_slot_reuse(
    config: &ModelConfig,
    model: &Model,
    slot_pool: &Arc<dyn SlotPool>,
    mut finished_lane: ActiveDecodeLane,
    defaults: &ExpectedCascadeDefaults,
    expected_baseline: &SessionTrajectory,
) -> TestResult {
    let slot1_ptr = Arc::as_ptr(&finished_lane.gpu) as usize;
    {
        let pre_origin = finished_lane
            .gpu
            .prerouter
            .as_ref()
            .ok_or("origin lane missing prerouter")?;
        let cas_origin = finished_lane
            .gpu
            .residual_gate_cascade
            .as_ref()
            .ok_or("origin lane missing cascade")?;
        assert!(
            pre_origin
                .expert_history()
                .read()?
                .iter()
                .any(|&v| v != EXPERT_HISTORY_EMPTY),
            "expected origin expert_history_buf to hold live routed expert IDs before detach"
        );
        let dirty_preds = vec![1u32; pre_origin.predictions().len()];
        pre_origin.predictions().write(&dirty_preds)?;
        let dirty_probe = vec![MUTATED_PROBE_SCALE; config.hidden_size];
        let _dirty_cands = cas_origin.evaluate_slice_on_device(&dirty_probe)?;
        assert_ne!(cas_origin.probe_h_buf.read()?, defaults.probe);
    }

    drop(finished_lane.gpu);
    finished_lane.session.detach_device_state();

    let (mut fifth_session, fifth_gpu) =
        init_gpu_session_with_verify_lookahead(config, model, slot_pool)?;
    assert_eq!(
        Arc::as_ptr(&fifth_gpu) as usize,
        slot1_ptr,
        "5th session must reuse detached Slot #1 from ModelGpuRuntimeCache"
    );
    let fifth_pre = fifth_gpu
        .prerouter
        .as_ref()
        .ok_or("5th session missing prerouter")?;
    let fifth_cas = fifth_gpu
        .residual_gate_cascade
        .as_ref()
        .ok_or("5th session missing cascade")?;

    let reset_hist = fifth_pre.expert_history().read()?;
    assert!(
        reset_hist.iter().all(|&v| v == EXPERT_HISTORY_EMPTY),
        "reused Slot #1 must reset expert_history_buf to EXPERT_HISTORY_EMPTY"
    );
    let reset_preds = fifth_pre.predictions().read()?;
    assert!(
        reset_preds.iter().all(|&v| v == PREDICTION_ZERO),
        "reused Slot #1 must clear predictions_buf on session reuse"
    );
    assert_eq!(
        fifth_cas.probe_h_buf.read()?,
        defaults.probe,
        "reused Slot #1 must reset cascade probe_h_buf"
    );
    assert_eq!(
        fifth_cas.out_probs_buf.read()?,
        defaults.probabilities,
        "reused Slot #1 must reset cascade out_probs_buf"
    );
    assert_eq!(
        fifth_cas.out_top_m_early_buf.read()?,
        defaults.top_m,
        "reused Slot #1 must reset cascade out_top_m_early_buf"
    );

    let mut fifth_logits = vec![0.0_f32; config.vocab_size];
    prefill(
        model,
        &PROMPT_A,
        &mut fifth_session,
        None,
        &mut fifth_logits,
    )?;
    let mut fifth_tok = sample_greedy_step(&fifth_session, &mut fifth_logits)?;
    fifth_session.token_history.push(fifth_tok);
    let mut fifth_trajectory = SessionTrajectory {
        tokens: vec![fifth_tok],
        per_step_predictions: Vec::with_capacity(DECODE_STEPS),
        per_step_history: Vec::with_capacity(DECODE_STEPS),
    };
    for _step_idx in 1..DECODE_STEPS {
        decode_step(model, fifth_tok, &mut fifth_session, &mut fifth_logits)?;
        fifth_tok = sample_greedy_step(&fifth_session, &mut fifth_logits)?;
        fifth_session.token_history.push(fifth_tok);
        fifth_trajectory.tokens.push(fifth_tok);
        fifth_trajectory
            .per_step_predictions
            .push(snapshot_sorted_predictions(&fifth_session));
        fifth_trajectory
            .per_step_history
            .push(fifth_pre.expert_history().read()?);
    }
    assert_eq!(
        &fifth_trajectory, expected_baseline,
        "reused Slot #1 session must match isolated P_A baseline bit-for-bit"
    );
    Ok(())
}

#[test]
fn test_concurrent_interleaved_sessions_bit_identical_greedy_tokens_and_history_reset() -> TestResult
{
    let ctx: Arc<dyn ComputeDevice> = Arc::new(Context::new()?);
    let (config, model) = build_moe_prerouter_cascade_model(Arc::clone(&ctx))?;
    let slot_pool = build_device_slot_pool(&model)?;

    let baseline_alpha = run_single_session_baseline(&config, &model, &slot_pool, &PROMPT_A)?;
    let baseline_beta = run_single_session_baseline(&config, &model, &slot_pool, &PROMPT_B)?;
    assert_eq!(baseline_alpha.tokens.len(), DECODE_STEPS);
    assert_eq!(baseline_beta.tokens.len(), DECODE_STEPS);
    assert_ne!(
        baseline_alpha.tokens, baseline_beta.tokens,
        "distinct prompts P_A and P_B should exercise distinct decode trajectories"
    );

    let fresh_cascade =
        flm_engine::prerouter_device::DeviceResidualGateCascade::from_model(&ctx, &model)?
            .ok_or("expected DeviceResidualGateCascade")?;
    let cascade_defaults = ExpectedCascadeDefaults {
        probe: fresh_cascade.probe_h_buf.read()?,
        probabilities: fresh_cascade.out_probs_buf.read()?,
        top_m: fresh_cascade.out_top_m_early_buf.read()?,
    };

    let mut alpha_primary = ActiveDecodeLane::start(&config, &model, &slot_pool, &PROMPT_A)?;
    let mut beta_primary = ActiveDecodeLane::start(&config, &model, &slot_pool, &PROMPT_B)?;
    let mut alpha_replica = ActiveDecodeLane::start(&config, &model, &slot_pool, &PROMPT_A)?;
    let mut beta_replica = ActiveDecodeLane::start(&config, &model, &slot_pool, &PROMPT_B)?;

    let slot_ptrs: BTreeSet<usize> = [
        Arc::as_ptr(&alpha_primary.gpu) as usize,
        Arc::as_ptr(&beta_primary.gpu) as usize,
        Arc::as_ptr(&alpha_replica.gpu) as usize,
        Arc::as_ptr(&beta_replica.gpu) as usize,
    ]
    .into_iter()
    .collect();
    assert_eq!(
        slot_ptrs.len(),
        CONCURRENT_SLOT_COUNT,
        "all 4 concurrent sessions must hold distinct GpuDecodeState slots"
    );

    let alpha_shared = alpha_primary
        .gpu
        .prerouter
        .as_ref()
        .ok_or("alpha_primary missing prerouter")?
        .shared_weights();
    for peer_gpu in [&beta_primary.gpu, &alpha_replica.gpu, &beta_replica.gpu] {
        let peer_pre = peer_gpu
            .prerouter
            .as_ref()
            .ok_or("peer missing prerouter")?;
        assert!(Arc::ptr_eq(alpha_shared, peer_pre.shared_weights()));
    }

    for _step_idx in 1..DECODE_STEPS {
        alpha_primary.advance_one_token(&model)?;
        let alpha_pre = alpha_primary
            .gpu
            .prerouter
            .as_ref()
            .ok_or("alpha_primary missing prerouter")?;
        let alpha_cas = alpha_primary
            .gpu
            .residual_gate_cascade
            .as_ref()
            .ok_or("alpha_primary missing cascade")?;
        let alpha_hist_snapshot = alpha_pre.expert_history().read()?;
        let alpha_cas_snapshot = alpha_cas.out_top_m_early_buf.read()?;
        let alpha_preds_snapshot = snapshot_sorted_predictions(&alpha_primary.session);

        beta_primary.advance_one_token(&model)?;
        let beta_cas = beta_primary
            .gpu
            .residual_gate_cascade
            .as_ref()
            .ok_or("beta_primary missing cascade")?;
        let probe_vec = vec![MUTATED_PROBE_SCALE; config.hidden_size];
        let _beta_cands = beta_cas.evaluate_slice_on_device(&probe_vec)?;

        assert_eq!(
            alpha_pre.expert_history().read()?,
            alpha_hist_snapshot,
            "advancing beta_primary mutated alpha_primary's expert_history_buf"
        );
        assert_eq!(
            alpha_cas.out_top_m_early_buf.read()?,
            alpha_cas_snapshot,
            "advancing beta_primary mutated alpha_primary's cascade out_top_m_early_buf"
        );
        assert_eq!(
            snapshot_sorted_predictions(&alpha_primary.session),
            alpha_preds_snapshot
        );

        alpha_replica.advance_one_token(&model)?;
        beta_replica.advance_one_token(&model)?;

        alpha_primary
            .trajectory
            .tokens
            .push(alpha_primary.last_token);
        alpha_primary
            .trajectory
            .per_step_predictions
            .push(alpha_preds_snapshot);
        alpha_primary
            .trajectory
            .per_step_history
            .push(alpha_hist_snapshot);

        beta_primary.record_step_observation()?;
        alpha_replica.record_step_observation()?;
        beta_replica.record_step_observation()?;
    }

    assert_eq!(alpha_primary.trajectory, baseline_alpha);
    assert_eq!(alpha_replica.trajectory, baseline_alpha);
    assert_eq!(beta_primary.trajectory, baseline_beta);
    assert_eq!(beta_replica.trajectory, baseline_beta);

    let stats = flm_engine::model_gpu_cache_stats(&model);
    assert_eq!(stats.prerouter_weight_uploads, 1);
    assert_eq!(stats.cascade_weight_uploads, 1);
    assert!(stats.cached_decode_states <= CONCURRENT_SLOT_COUNT);

    verify_detached_slot_reuse(
        &config,
        &model,
        &slot_pool,
        alpha_primary,
        &cascade_defaults,
        &baseline_alpha,
    )
}
