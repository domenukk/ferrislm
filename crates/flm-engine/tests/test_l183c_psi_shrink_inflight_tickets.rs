// verification-level: V5
//! Regression tests for `Track L183.C` Blocker 1:
//! - In-flight token-boundary lookahead (`issue_full_partition_boundary_lookahead`) targeting high
//!   `SlotId`s immediately followed by PSI-triggered `PrefetchCoordinator::shrink_to` across
//!   multiple shrink/restore cycles.
//! - Post-preload `normal_since_ms` hysteresis preventing 1-token grow->shrink thrashing.
//! - Asserts `0` `"Out-of-bounds slot"` tracing errors, `0` leaked pins, `0` orphaned loading
//!   tickets, and bit-exact greedy parity vs unshrunk GPU & CPU reference on W6400 and Lavapipe.
#![cfg(test)]

use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use flm_common::{
    DType, ExpertCount, GenerationConfig, MlpSpec, Shape,
    policy::{MemoryPressure, PRESSURE_RECOVERY_MS},
    psi_monitor::{PressurePollSnapshot, PressureSource, ProcSelfStatusMetrics, PsiMemoryMetrics},
};
use flm_engine::{
    Engine, SamplingOptions, SessionState, decode_step_native,
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::{
    ModelConfig,
    model::{MlpModule, Model},
    modules::{BatchedPrerouter, FeatureTopKMode, PrerouterHead, linear::Linear},
};
use flm_safetensors::{AtomicFileSafeTensorsWriter, DeclaredTensor};
use flm_stream::{ExpertStore, MIN_SLOTS, StreamMode, StreamOptions};
use flm_testkit::{
    TinyModelSpec,
    gpu::{DEVICE_NAME_VULKAN, require_gpu_env, serial_guard, warn_gpu_skip},
    tolerance::TOL_STREAMING_EQUIVALENCE,
};
use flm_tokenizer::{BpeTokenizer, Tokenizer};
use gpu_compute::{ComputeDevice, vulkan::Context};
use tracing::{Event, Id, Metadata, Subscriber, field::Visit, span};

const SEED_PSI_SHRINK: u64 = 0x183C_0000_5EED;
const NUM_LAYERS: usize = 4;
const NUM_EXPERTS: usize = 8;
const TOP_K: usize = 2;
const HIDDEN_SIZE: usize = 64;
const INTERMEDIATE_SIZE: usize = 128;
const GROUP_SIZE: usize = 64;
const VOCAB_SIZE: usize = 256;
const NIBBLES_PER_U32: usize = 8;
const BASE_STREAMED_SLOTS: usize = 21;
const SHRUNK_TARGET_SLOTS: usize = MIN_SLOTS;
const PREROUTER_HIDDEN_DIM: usize = 16;
const PREROUTER_SMALL_WEIGHT: f32 = 0.0;
const PREROUTER_TRANSITION_WEIGHT: f32 = 12.0;
const DECODE_STEPS: usize = 10;
const CPU_EXACT_PREFIX_STEPS: usize = 4;
const PROMPT_TOKEN_START: u32 = 11;
const MAX_GRACE_PINS: usize = (NUM_LAYERS - 1) * TOP_K;
const MIN_CPU_GPU_COSINE_SIMILARITY: f64 = 0.99;
const ANON_BUDGET_BYTES: u64 = 1024 * 1024 * 1024;
const POST_PRELOAD_START_MS: u64 = PRESSURE_RECOVERY_MS + 3_500;
const TOKEN_STEP_MS: u64 = 20;
const SHRINK_RESTORE_CYCLES: usize = 4;

const ERR_NO_LOADER: &str = "could not load the Vulkan loader";
const ERR_NO_DEVICE: &str = "no Vulkan physical device is available";
const ERR_INCOMPATIBLE_DRIVER: &str = "ERROR_INCOMPATIBLE_DRIVER";
const OOB_ERROR_NEEDLE: &str = "Out-of-bounds slot";

struct OobErrorVisitor<'a> {
    found_oob: &'a mut bool,
}

impl Visit for OobErrorVisitor<'_> {
    fn record_str(&mut self, _field: &tracing::field::Field, value: &str) {
        if value.contains(OOB_ERROR_NEEDLE) {
            *self.found_oob = true;
        }
    }

    fn record_debug(&mut self, _field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        let formatted = format!("{value:?}");
        if formatted.contains(OOB_ERROR_NEEDLE) {
            *self.found_oob = true;
        }
    }
}

struct OobErrorCountingSubscriber {
    oob_error_count: Arc<AtomicUsize>,
    next_span_id: AtomicUsize,
}

impl OobErrorCountingSubscriber {
    fn new(oob_error_count: Arc<AtomicUsize>) -> Self {
        Self {
            oob_error_count,
            next_span_id: AtomicUsize::new(1),
        }
    }
}

impl Subscriber for OobErrorCountingSubscriber {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        *metadata.level() <= tracing::Level::ERROR
    }

    fn new_span(&self, _span: &span::Attributes<'_>) -> Id {
        let id = self.next_span_id.fetch_add(1, Ordering::Relaxed);
        Id::from_u64(u64::try_from(id.max(1)).unwrap_or(1))
    }

    fn record(&self, _span: &Id, _values: &span::Record<'_>) {}

    fn record_follows_from(&self, _span: &Id, _follows: &Id) {}

    fn event(&self, event: &Event<'_>) {
        if *event.metadata().level() != tracing::Level::ERROR {
            return;
        }
        let mut found_oob = false;
        let mut visitor = OobErrorVisitor {
            found_oob: &mut found_oob,
        };
        event.record(&mut visitor);
        if found_oob {
            self.oob_error_count.fetch_add(1, Ordering::AcqRel);
        }
    }

    fn enter(&self, _span: &Id) {}

    fn exit(&self, _span: &Id) {}
}

#[derive(Debug)]
struct ControllablePsiSource {
    spiking: Arc<AtomicBool>,
}

impl PressureSource for ControllablePsiSource {
    fn poll_pressure(&self, anon_budget_bytes: u64) -> PressurePollSnapshot {
        if self.spiking.load(Ordering::Acquire) {
            PressurePollSnapshot {
                psi: PsiMemoryMetrics {
                    some_avg10: 28.0,
                    some_avg60: 12.0,
                    some_avg300: 6.0,
                    some_total_us: 60_000,
                    full_avg10: 12.0,
                    full_avg60: 6.0,
                    full_avg300: 3.0,
                    full_total_us: 25_000,
                },
                status: ProcSelfStatusMetrics {
                    vm_rss_bytes: 960 * 1024 * 1024,
                    rss_anon_bytes: 960 * 1024 * 1024,
                    rss_file_bytes: 0,
                    vm_swap_bytes: 0,
                    vm_pin_bytes: 0,
                    has_rss_anon: true,
                },
                gpu_driver_allocated_bytes: 0,
                true_anon_footprint_bytes: 960 * 1024 * 1024,
                anon_budget_bytes,
                pressure_level: MemoryPressure::Critical,
            }
        } else {
            PressurePollSnapshot {
                psi: PsiMemoryMetrics::default(),
                status: ProcSelfStatusMetrics {
                    vm_rss_bytes: 128 * 1024 * 1024,
                    rss_anon_bytes: 128 * 1024 * 1024,
                    rss_file_bytes: 0,
                    vm_swap_bytes: 0,
                    vm_pin_bytes: 0,
                    has_rss_anon: true,
                },
                gpu_driver_allocated_bytes: 0,
                true_anon_footprint_bytes: 128 * 1024 * 1024,
                anon_budget_bytes,
                pressure_level: MemoryPressure::Normal,
            }
        }
    }
}

fn acquire_vulkan_device() -> Option<Arc<dyn ComputeDevice>> {
    match Context::new() {
        Ok(vk_ctx) => Some(Arc::new(vk_ctx)),
        Err(err) => {
            let reason = err.to_string();
            let absent = reason.contains(ERR_NO_LOADER)
                || reason.contains(ERR_NO_DEVICE)
                || reason.contains(ERR_INCOMPATIBLE_DRIVER);
            assert!(
                !require_gpu_env() && absent,
                "Vulkan compute device required (FLM_REQUIRE_GPU={}) failed: {reason}",
                require_gpu_env()
            );
            warn_gpu_skip(DEVICE_NAME_VULKAN, &reason);
            None
        }
    }
}

fn build_moe_config() -> ModelConfig {
    let tiny = TinyModelSpec {
        num_layers: NUM_LAYERS,
        num_experts: NUM_EXPERTS,
        hidden_size: HIDDEN_SIZE,
        intermediate_size: INTERMEDIATE_SIZE,
        group_size: GROUP_SIZE,
        vocab_size: VOCAB_SIZE,
    };
    let mut spec = ModelConfig::from_json_str(&tiny.config_json_string())
        .expect("tiny MoE config parses")
        .to_spec();
    for mlp_cfg in &mut spec.mlp_cfgs {
        if let MlpSpec::Moe(moe_spec) = mlp_cfg {
            moe_spec.top_k = ExpertCount::new(TOP_K);
        }
    }
    let mut config = ModelConfig::from_spec(&spec);
    config.num_experts = NUM_EXPERTS;
    config.num_experts_per_tok = TOP_K;
    config
}

fn write_expert_store_safetensors(
    dir: &std::path::Path,
    model: &Model,
    config: &ModelConfig,
) -> Result<Arc<ExpertStore>, Box<dyn std::error::Error>> {
    let path = dir.join("l183c_psi_shrink_experts.safetensors");
    let words_per_row = config.hidden_size.div_euclid(NIBBLES_PER_U32);
    let groups_per_row = config
        .hidden_size
        .div_euclid(model.lm_head.group_size.max(1));
    let down_words_per_row = config.moe_intermediate_size.div_euclid(NIBBLES_PER_U32);
    let down_groups_per_row = config
        .moe_intermediate_size
        .div_euclid(model.lm_head.group_size.max(1));

    let mut declared = Vec::new();
    for (layer_idx, layer) in model.layers.iter().enumerate() {
        if !matches!(layer.mlp, MlpModule::Moe(_)) {
            continue;
        }
        for (proj, rows, w_cols, g_cols) in [
            (
                "gate_proj",
                config.moe_intermediate_size,
                words_per_row,
                groups_per_row,
            ),
            (
                "up_proj",
                config.moe_intermediate_size,
                words_per_row,
                groups_per_row,
            ),
            (
                "down_proj",
                config.hidden_size,
                down_words_per_row,
                down_groups_per_row,
            ),
        ] {
            let stem = format!("model.layers.{layer_idx}.mlp.experts.{proj}");
            declared.push(DeclaredTensor::new(
                format!("{stem}.weight"),
                DType::U32,
                Shape::from([config.num_experts, rows, w_cols]),
            )?);
            declared.push(DeclaredTensor::new(
                format!("{stem}.scales"),
                DType::BF16,
                Shape::from([config.num_experts, rows, g_cols]),
            )?);
            declared.push(DeclaredTensor::new(
                format!("{stem}.biases"),
                DType::BF16,
                Shape::from([config.num_experts, rows, g_cols]),
            )?);
        }
    }

    let mut writer = AtomicFileSafeTensorsWriter::create(&path, declared, BTreeMap::new())?;
    for (layer_idx, layer) in model.layers.iter().enumerate() {
        let MlpModule::Moe(moe) = &layer.mlp else {
            continue;
        };
        for (proj_idx, proj_name) in ["gate_proj", "up_proj", "down_proj"]
            .into_iter()
            .enumerate()
        {
            let mut w_all = Vec::new();
            let mut s_all = Vec::new();
            let mut b_all = Vec::new();
            for expert in &moe.experts {
                let p = match proj_idx {
                    0 => &expert.gate_proj,
                    1 => &expert.up_proj,
                    _ => &expert.down_proj,
                };
                w_all.extend_from_slice(bytemuck::cast_slice(p.w_q.as_slice()));
                s_all.extend_from_slice(bytemuck::cast_slice(p.scales.as_slice()));
                b_all.extend_from_slice(bytemuck::cast_slice(p.biases.as_slice()));
            }
            let stem = format!("model.layers.{layer_idx}.mlp.experts.{proj_name}");
            writer.write_tensor(&format!("{stem}.weight"), &w_all)?;
            writer.write_tensor(&format!("{stem}.scales"), &s_all)?;
            writer.write_tensor(&format!("{stem}.biases"), &b_all)?;
        }
    }
    writer.finish()?;
    Ok(Arc::new(ExpertStore::open(&path)?))
}

fn build_transition_prerouter_head(
    owner_layer: usize,
    transitions: &[(usize, usize)],
) -> PrerouterHead {
    let feat_dim = HIDDEN_SIZE + 2 * NUM_EXPERTS;
    let mut w_init = vec![PREROUTER_SMALL_WEIGHT; NUM_EXPERTS * feat_dim];
    for &(owner_exp, consumer_exp) in transitions {
        let feat_col = HIDDEN_SIZE + owner_exp;
        if let Some(slot) = w_init.get_mut(consumer_exp * feat_dim + feat_col) {
            *slot += PREROUTER_TRANSITION_WEIGHT;
        }
    }
    PrerouterHead::new(
        owner_layer,
        Linear::new(feat_dim, NUM_EXPERTS, w_init, None),
        Linear::new(
            feat_dim,
            PREROUTER_HIDDEN_DIM,
            vec![PREROUTER_SMALL_WEIGHT; PREROUTER_HIDDEN_DIM * feat_dim],
            None,
        ),
        Linear::new(
            PREROUTER_HIDDEN_DIM,
            NUM_EXPERTS,
            vec![PREROUTER_SMALL_WEIGHT; NUM_EXPERTS * PREROUTER_HIDDEN_DIM],
            None,
        ),
        FeatureTopKMode::Executed,
    )
}

type LayerTransitionMap = BTreeMap<usize, Vec<(usize, usize)>>;

fn observe_reference_routing_transitions(
    config: &ModelConfig,
    ref_model: &Model,
    tokens: &[u32],
) -> Result<LayerTransitionMap, Box<dyn std::error::Error>> {
    let mut state = SessionState::from_config(config);
    state.force_cpu = true;
    state.set_sampling_options(SamplingOptions::greedy());
    let mut logits = vec![0.0_f32; config.vocab_size];
    let mut per_step_topk: Vec<Vec<Vec<usize>>> = Vec::with_capacity(tokens.len());
    for &tok in tokens {
        decode_step_native(ref_model, tok, &mut state, &mut logits)?;
        let snapshot: Vec<Vec<usize>> = state
            .model_state
            .prev_topk
            .iter()
            .map(|opt| opt.as_deref().map_or_else(Vec::new, <[usize]>::to_vec))
            .collect();
        per_step_topk.push(snapshot);
    }
    let mut transitions: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
    for step in 0..per_step_topk.len().saturating_sub(1) {
        for owner_layer in 1..(NUM_LAYERS - 1) {
            let consumer_layer = owner_layer + 1;
            let owner_exps = &per_step_topk[step][owner_layer];
            let next_consumer_exps = &per_step_topk[step + 1][consumer_layer];
            let entry = transitions.entry(owner_layer).or_default();
            for &oe in owner_exps {
                for &ce in next_consumer_exps {
                    entry.push((oe, ce));
                }
            }
        }
    }
    Ok(transitions)
}

fn build_seeded_moe_model(
    device: Arc<dyn ComputeDevice>,
    dir: &std::path::Path,
    attach_store: bool,
    transitions: Option<&LayerTransitionMap>,
) -> Result<(ModelConfig, Model), Box<dyn std::error::Error>> {
    let config = build_moe_config();
    let mut model = build_seeded_random_model(device, &config, SEED_PSI_SHRINK);
    for layer in &mut model.layers {
        if let MlpModule::Moe(ref mut moe) = layer.mlp {
            moe.is_softmax_routing = true;
            moe.num_experts = NUM_EXPERTS;
            moe.top_k = TOP_K;
        }
    }
    if let Some(trans) = transitions {
        let mut head_refs: Vec<(usize, PrerouterHead)> = Vec::new();
        for owner_layer in 1..(NUM_LAYERS - 1) {
            let pairs = trans.get(&owner_layer).map_or(&[][..], Vec::as_slice);
            head_refs.push((
                owner_layer,
                build_transition_prerouter_head(owner_layer, pairs),
            ));
        }
        let batched = BatchedPrerouter::from_head_refs(head_refs.iter().map(|(l, h)| (*l, h)));
        model.batched_prerouter = Some(batched);
        for (owner_layer, head) in head_refs {
            if let Some(layer) = model.layers.get_mut(owner_layer) {
                layer.prerouter = Some(head);
            }
        }
    }
    if attach_store {
        let store = write_expert_store_safetensors(dir, &model, &config)?;
        model.expert_store = Some(store);
    }
    Ok((config, model))
}

fn greedy_argmax(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    u32::try_from(best_idx).expect("vocab index fits u32")
}

fn cosine_similarity(lhs: &[f32], rhs: &[f32]) -> f64 {
    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;
    for (&a, &b) in lhs.iter().zip(rhs.iter()) {
        let af = f64::from(a);
        let bf = f64::from(b);
        dot += af * bf;
        norm_a += af * af;
        norm_b += bf * bf;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom == 0.0 { 0.0 } else { dot / denom }
}

fn install_psi_source(session: &mut SessionState, spiking: Arc<AtomicBool>) {
    let fp = session.memory_pressure.ensure_fast_path();
    let mut guard = fp.lock().expect("fast_path lock");
    guard.set_anon_budget_bytes(ANON_BUDGET_BYTES);
    guard.set_source(Box::new(ControllablePsiSource { spiking }));
}

fn stage_absent_high_slot_predictions(session: &mut SessionState) {
    let mut per_layer_absent: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    {
        let coord = session.coordinator().expect("coordinator attached");
        for layer_idx in 1..NUM_LAYERS {
            let layer = flm_common::LayerIdx::new(layer_idx);
            let mut absent = Vec::new();
            for exp_idx in 0..NUM_EXPERTS {
                if coord
                    .residency()
                    .get_resident_slot(layer, flm_common::ExpertId::new(exp_idx))
                    .is_none()
                {
                    absent.push(exp_idx);
                    if absent.len() > TOP_K {
                        break;
                    }
                }
            }
            if !absent.is_empty() {
                per_layer_absent.insert(layer_idx, absent);
            }
        }
    }
    for (layer_idx, absent) in per_layer_absent {
        session.predicted_experts.insert(layer_idx, absent);
    }
}

struct ReferenceRollout {
    config: ModelConfig,
    cpu_tokens: Vec<u32>,
    resident_tokens: Vec<u32>,
    resident_logits: Vec<Vec<f32>>,
    transitions: LayerTransitionMap,
}

fn collect_reference_rollouts(
    device: &Arc<dyn ComputeDevice>,
    dir: &std::path::Path,
) -> Result<ReferenceRollout, Box<dyn std::error::Error>> {
    let (config, ref_model) = build_seeded_moe_model(Arc::clone(device), dir, false, None)?;
    let policy = flm_engine::stream_init::derive_policy_for_model(
        &ref_model,
        MemoryPressure::Normal,
        &flm_common::policy::MemoryConfig::default(),
    )?;

    let mut cpu_state = SessionState::for_model_with_policy(&ref_model, &policy);
    cpu_state.force_cpu = true;
    cpu_state.set_sampling_options(SamplingOptions::greedy());
    let mut cpu_tokens = Vec::with_capacity(CPU_EXACT_PREFIX_STEPS);
    let mut cpu_logits_history = Vec::with_capacity(CPU_EXACT_PREFIX_STEPS);
    let mut tok = PROMPT_TOKEN_START;
    for _ in 0..CPU_EXACT_PREFIX_STEPS {
        let mut logits = vec![0.0_f32; config.vocab_size];
        decode_step_native(&ref_model, tok, &mut cpu_state, &mut logits)?;
        tok = greedy_argmax(&logits);
        cpu_tokens.push(tok);
        cpu_logits_history.push(logits);
    }

    let (_, resident_model) = build_seeded_moe_model(Arc::clone(device), dir, false, None)?;
    let mut resident_state = SessionState::for_model_with_policy(&resident_model, &policy);
    resident_state.set_sampling_options(SamplingOptions::greedy());
    resident_state.ensure_gpu_state(&resident_model)?;
    let mut resident_tokens = Vec::with_capacity(DECODE_STEPS);
    let mut resident_logits = Vec::with_capacity(DECODE_STEPS);
    let mut rollout_inputs = Vec::with_capacity(DECODE_STEPS);
    tok = PROMPT_TOKEN_START;
    for step in 0..DECODE_STEPS {
        rollout_inputs.push(tok);
        let mut logits = vec![0.0_f32; config.vocab_size];
        decode_step_native(&resident_model, tok, &mut resident_state, &mut logits)?;
        if let Some(cpu_l) = cpu_logits_history.get(step) {
            let cos = cosine_similarity(&logits, cpu_l);
            assert!(
                cos >= MIN_CPU_GPU_COSINE_SIMILARITY,
                "ResidentMoe step {step} vs CPU cosine {cos} below {MIN_CPU_GPU_COSINE_SIMILARITY}"
            );
        }
        tok = greedy_argmax(&logits);
        resident_tokens.push(tok);
        resident_logits.push(logits);
    }
    assert_eq!(
        &resident_tokens[..CPU_EXACT_PREFIX_STEPS],
        cpu_tokens.as_slice(),
        "ResidentMoe prefix must match CPU reference"
    );
    drop(resident_state);

    let transitions = observe_reference_routing_transitions(&config, &ref_model, &rollout_inputs)?;
    Ok(ReferenceRollout {
        config,
        cpu_tokens,
        resident_tokens,
        resident_logits,
        transitions,
    })
}

fn assert_psi_step_invariants(
    step: usize,
    pool: &Arc<dyn flm_stream::SlotPool>,
    session: &SessionState,
    shrunk_cap_cycle1: &mut usize,
    quiet_start_ms: u64,
    second_quiet_ms: u64,
) {
    match step {
        1 => {
            *shrunk_cap_cycle1 = pool.admitted();
            assert!(
                *shrunk_cap_cycle1 < BASE_STREAMED_SLOTS,
                "step 1 PSI spike must shrink pool below {BASE_STREAMED_SLOTS}, got {}",
                *shrunk_cap_cycle1
            );
            assert_eq!(
                session.memory_pressure.normal_since_ms(),
                None,
                "step 1 PSI shrink must reset normal_since_ms to None"
            );
        }
        2 => {
            assert!(
                pool.admitted() < BASE_STREAMED_SLOTS,
                "step 2 under continued PSI must remain shrunk (no 1-token thrash), got {}",
                pool.admitted()
            );
            assert_eq!(session.memory_pressure.normal_since_ms(), None);
        }
        3 => {
            assert!(pool.admitted() <= *shrunk_cap_cycle1);
            assert_eq!(
                session.memory_pressure.normal_since_ms(),
                Some(quiet_start_ms)
            );
        }
        4 => {
            assert!(
                pool.admitted() < BASE_STREAMED_SLOTS,
                "step 4 (before PRESSURE_RECOVERY_MS) must remain shrunk"
            );
        }
        5 => {
            assert_eq!(
                pool.admitted(),
                BASE_STREAMED_SLOTS,
                "step 5 (after PRESSURE_RECOVERY_MS) must restore to {BASE_STREAMED_SLOTS}"
            );
        }
        6 => {
            assert!(
                pool.admitted() < BASE_STREAMED_SLOTS,
                "step 6 second PSI spike must shrink again"
            );
            assert_eq!(session.memory_pressure.normal_since_ms(), None);
        }
        7 => {
            assert!(pool.admitted() < BASE_STREAMED_SLOTS);
            assert_eq!(
                session.memory_pressure.normal_since_ms(),
                Some(second_quiet_ms)
            );
        }
        8 => {
            assert_eq!(
                pool.admitted(),
                BASE_STREAMED_SLOTS,
                "step 8 must restore after second hysteresis window"
            );
        }
        _ => {}
    }
}

#[test]
fn test_l183c_psi_shrink_inflight_boundary_lookahead_zero_oob_and_greedy_parity()
-> Result<(), Box<dyn std::error::Error>> {
    let _guard = serial_guard();
    let Some(device) = acquire_vulkan_device() else {
        return Ok(());
    };
    let oob_errors = Arc::new(AtomicUsize::new(0));
    let subscriber = OobErrorCountingSubscriber::new(Arc::clone(&oob_errors));

    tracing::subscriber::with_default(subscriber, || -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let reference = collect_reference_rollouts(&device, tmp.path())?;
        let (_, streamed_model) = build_seeded_moe_model(
            Arc::clone(&device),
            tmp.path(),
            true,
            Some(&reference.transitions),
        )?;
        let streamed_model = Arc::new(streamed_model);
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());
        let mut opts = StreamOptions {
            mode: StreamMode::Resident,
            prefetch_depth: 0,
            ..StreamOptions::default()
        };
        opts.set_explicit_slots(BASE_STREAMED_SLOTS);
        let engine = Engine::with_stream_options(
            Arc::clone(&streamed_model),
            tokenizer,
            GenerationConfig::default(),
            opts,
        )?;
        let pool = engine
            .slot_pool()
            .expect("StreamedMoe engine must allocate a SlotPool");
        assert_eq!(pool.num_slots(), BASE_STREAMED_SLOTS);

        let mut session = engine.create_session()?;
        session.set_sampling_options(SamplingOptions::greedy());
        let psi_spiking = Arc::new(AtomicBool::new(false));
        install_psi_source(&mut session, Arc::clone(&psi_spiking));

        // Simulate preload taking > PRESSURE_RECOVERY_MS while initial `normal_since_ms` is Some(0).
        let mut now_ms = POST_PRELOAD_START_MS;
        session.advance_memory_pressure_clock(now_ms);

        let mut streamed_tokens = Vec::with_capacity(DECODE_STEPS);
        let mut quiet_start_ms = 0u64;
        let mut second_quiet_ms = 0u64;
        let mut shrunk_cap_cycle1 = BASE_STREAMED_SLOTS;
        let mut tok = PROMPT_TOKEN_START;

        for step in 0..DECODE_STEPS {
            match step {
                1 => {
                    let already_loading = session
                        .coordinator()
                        .expect("coordinator")
                        .residency()
                        .loading_count();
                    let extra_issued = if already_loading == 0 {
                        stage_absent_high_slot_predictions(&mut session);
                        session.trigger_prerouter_prefetch_all_with_model(&streamed_model)?
                    } else {
                        0
                    };
                    assert!(
                        already_loading > 0 || extra_issued > 0,
                        "boundary lookahead must have real in-flight tickets on high slots before PSI shrink"
                    );
                    psi_spiking.store(true, Ordering::Release);
                    now_ms += TOKEN_STEP_MS;
                }
                2 => {
                    psi_spiking.store(true, Ordering::Release);
                    now_ms += TOKEN_STEP_MS;
                }
                3 => {
                    psi_spiking.store(false, Ordering::Release);
                    now_ms += TOKEN_STEP_MS;
                    quiet_start_ms = now_ms;
                }
                4 => {
                    now_ms = quiet_start_ms + PRESSURE_RECOVERY_MS - 1;
                }
                5 => {
                    now_ms = quiet_start_ms + PRESSURE_RECOVERY_MS;
                }
                6 => {
                    stage_absent_high_slot_predictions(&mut session);
                    let _issued =
                        session.trigger_prerouter_prefetch_all_with_model(&streamed_model)?;
                    psi_spiking.store(true, Ordering::Release);
                    now_ms += TOKEN_STEP_MS;
                }
                7 => {
                    psi_spiking.store(false, Ordering::Release);
                    now_ms += TOKEN_STEP_MS;
                    second_quiet_ms = now_ms;
                }
                8 => {
                    now_ms = second_quiet_ms + PRESSURE_RECOVERY_MS;
                }
                _ => {
                    now_ms += TOKEN_STEP_MS;
                }
            }
            session.advance_memory_pressure_clock(now_ms);

            let mut logits = vec![0.0_f32; reference.config.vocab_size];
            decode_step_native(&streamed_model, tok, &mut session, &mut logits)?;
            assert_psi_step_invariants(
                step,
                pool,
                &session,
                &mut shrunk_cap_cycle1,
                quiet_start_ms,
                second_quiet_ms,
            );

            let res_l = reference
                .resident_logits
                .get(step)
                .expect("resident logits recorded");
            let max_diff = logits
                .iter()
                .zip(res_l.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                f64::from(max_diff) <= TOL_STREAMING_EQUIVALENCE,
                "PSI-shrunk StreamedMoe step {step} vs ResidentMoe diff {max_diff} exceeded {TOL_STREAMING_EQUIVALENCE}"
            );
            tok = greedy_argmax(&logits);
            streamed_tokens.push(tok);
        }

        assert_eq!(
            streamed_tokens, reference.resident_tokens,
            "PSI-shrunk StreamedMoe greedy tokens must match ResidentMoe bit-for-bit"
        );
        assert_eq!(
            &streamed_tokens[..CPU_EXACT_PREFIX_STEPS],
            reference.cpu_tokens.as_slice(),
            "PSI-shrunk StreamedMoe greedy prefix must match CPU reference bit-for-bit"
        );
        let pinned_after = session
            .coordinator()
            .expect("coordinator")
            .residency()
            .num_pinned();
        assert!(
            pinned_after <= MAX_GRACE_PINS,
            "must not leak pins beyond {MAX_GRACE_PINS} grace pins, got {pinned_after}"
        );
        session
            .coordinator_mut()
            .expect("coordinator")
            .clear_transient_pins();
        assert_eq!(
            session
                .coordinator()
                .expect("coordinator")
                .residency()
                .num_pinned(),
            0,
            "clearing transient grace pins must leave 0 leaked pins"
        );
        assert_eq!(
            session
                .coordinator()
                .expect("coordinator")
                .residency()
                .loading_count(),
            0,
            "no orphaned loading tickets may remain"
        );
        Ok(())
    })?;

    assert_eq!(
        oob_errors.load(Ordering::Acquire),
        0,
        "must record 0 'Out-of-bounds slot in complete_ticket' errors across PSI shrink cycles"
    );
    Ok(())
}

#[test]
fn test_l183c_direct_high_slot_lookahead_immediate_shrink_restore_cycles()
-> Result<(), Box<dyn std::error::Error>> {
    let _guard = serial_guard();
    let Some(device) = acquire_vulkan_device() else {
        return Ok(());
    };
    let oob_errors = Arc::new(AtomicUsize::new(0));
    let subscriber = OobErrorCountingSubscriber::new(Arc::clone(&oob_errors));

    tracing::subscriber::with_default(subscriber, || -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let (config, ref_model) =
            build_seeded_moe_model(Arc::clone(&device), tmp.path(), false, None)?;
        let policy = flm_engine::stream_init::derive_policy_for_model(
            &ref_model,
            MemoryPressure::Normal,
            &flm_common::policy::MemoryConfig::default(),
        )?;

        let mut resident_state = SessionState::for_model_with_policy(&ref_model, &policy);
        resident_state.set_sampling_options(SamplingOptions::greedy());
        resident_state.ensure_gpu_state(&ref_model)?;
        let mut expected_tokens = Vec::with_capacity(CPU_EXACT_PREFIX_STEPS);
        let mut expected_logits = Vec::with_capacity(CPU_EXACT_PREFIX_STEPS);
        let mut tok = PROMPT_TOKEN_START;
        for _ in 0..CPU_EXACT_PREFIX_STEPS {
            let mut logits = vec![0.0_f32; config.vocab_size];
            decode_step_native(&ref_model, tok, &mut resident_state, &mut logits)?;
            tok = greedy_argmax(&logits);
            expected_tokens.push(tok);
            expected_logits.push(logits);
        }
        drop(resident_state);

        let fallback_transitions = BTreeMap::from([
            (1usize, vec![(0, 5), (1, 6), (2, 7)]),
            (2usize, vec![(0, 6), (1, 7), (2, 5)]),
        ]);
        let (_, streamed_model) = build_seeded_moe_model(
            Arc::clone(&device),
            tmp.path(),
            true,
            Some(&fallback_transitions),
        )?;
        let streamed_model = Arc::new(streamed_model);
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());
        let mut opts = StreamOptions {
            mode: StreamMode::Resident,
            prefetch_depth: 0,
            ..StreamOptions::default()
        };
        opts.set_explicit_slots(BASE_STREAMED_SLOTS);
        let engine = Engine::with_stream_options(
            Arc::clone(&streamed_model),
            tokenizer,
            GenerationConfig::default(),
            opts,
        )?;
        let pool = engine.slot_pool().expect("SlotPool attached");
        let mut session = engine.create_session()?;
        session.set_sampling_options(SamplingOptions::greedy());
        install_psi_source(&mut session, Arc::new(AtomicBool::new(false)));

        // Stress SHRINK_RESTORE_CYCLES consecutive cycles of:
        //   submit real high-slot boundary lookahead -> immediately shrink_to(MIN_SLOTS) ->
        //   verify 0 loading & valid slot bounds -> restore_base_slot_pool_cap().
        for cycle in 0..SHRINK_RESTORE_CYCLES {
            stage_absent_high_slot_predictions(&mut session);
            let issued = session.trigger_prerouter_prefetch_all_with_model(&streamed_model)?;
            assert!(
                issued > 0,
                "cycle {cycle}: boundary lookahead must submit real in-flight tickets"
            );
            let shrunk = session
                .coordinator_mut()
                .expect("coordinator")
                .shrink_to(SHRUNK_TARGET_SLOTS)?;
            assert_eq!(
                shrunk, SHRUNK_TARGET_SLOTS,
                "cycle {cycle}: shrink_to must reach {SHRUNK_TARGET_SLOTS} after draining in-flight tickets"
            );
            assert_eq!(pool.admitted(), SHRUNK_TARGET_SLOTS);
            assert_eq!(
                session
                    .coordinator()
                    .expect("coordinator")
                    .residency()
                    .loading_count(),
                0,
                "cycle {cycle}: zero loading tickets may remain after shrink_to"
            );
            let restored = session
                .coordinator_mut()
                .expect("coordinator")
                .restore_base_slot_pool_cap()?;
            assert_eq!(restored, BASE_STREAMED_SLOTS);
            assert_eq!(pool.admitted(), BASE_STREAMED_SLOTS);
        }

        // Now run real GPU greedy decode after the shrink/restore storm and assert bit-exact parity.
        let mut actual_tokens = Vec::with_capacity(CPU_EXACT_PREFIX_STEPS);
        tok = PROMPT_TOKEN_START;
        for (step, expected_step_logits) in expected_logits
            .iter()
            .enumerate()
            .take(CPU_EXACT_PREFIX_STEPS)
        {
            let mut logits = vec![0.0_f32; config.vocab_size];
            decode_step_native(&streamed_model, tok, &mut session, &mut logits)?;
            let max_diff = logits
                .iter()
                .zip(expected_step_logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                f64::from(max_diff) <= TOL_STREAMING_EQUIVALENCE,
                "post-cycle step {step} diff {max_diff} exceeded {TOL_STREAMING_EQUIVALENCE}"
            );
            tok = greedy_argmax(&logits);
            actual_tokens.push(tok);
        }
        assert_eq!(actual_tokens, expected_tokens);

        session
            .coordinator_mut()
            .expect("coordinator")
            .clear_transient_pins();
        assert_eq!(
            session
                .coordinator()
                .expect("coordinator")
                .residency()
                .num_pinned(),
            0
        );
        Ok(())
    })?;

    assert_eq!(
        oob_errors.load(Ordering::Acquire),
        0,
        "must record 0 'Out-of-bounds slot in complete_ticket' errors"
    );
    Ok(())
}
