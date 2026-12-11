// verification-level: V5
//! End-to-end integration tests for `Track L183.C`:
//! 1. Deterministic `StreamedMoe` lookahead prefetch activation (`prefetch_depth >= 2` when
//!    prerouter heads exist and realized `SlotPool` capacity `< total_routed_experts`), even when
//!    the pre-load `ExecutionPlan` started in `ResidentMoe` (`prefetch_depth == 0`) or
//!    `DEFAULT_PREFETCH_DEPTH` (`1`), while preserving explicit `prefetch_depth == 0` ablations.
//! 2. Full-partition token-boundary prerouter lookahead under `UploadTimelineGate`, proving
//!    `prerouter_hit_rate > 0%` (with zero leaked slot pins) vs `0%` when `prefetch_depth == 0`.
//! 3. Live-memory transient startup dip resilience (`resolve_dip_resilient_live_avail_bytes` and
//!    `/proc/meminfo` + `/proc/self/status` parsers), preventing the Android `307`-slot collapse
//!    while strictly respecting hard physical RAM ceilings and `VmSwap == 0`.
//! 4. Bit-exact greedy token-ID parity across `StreamedMoe` (with prerouter lookahead +
//!    `UploadTimelineGate` + `ModelGpuRuntimeCache` session reuse), `ResidentMoe`, and CPU reference.
#![cfg(test)]

use std::{collections::BTreeMap, sync::Arc};

use flm_common::{
    DType, ExpertCount, GenerationConfig, MlpSpec, Shape,
    memory_budget::{
        LiveMemoryDipInput, MIN_RECLAIMABLE_CACHE_FOR_DIP_CREDIT_BYTES,
        RECLAIMABLE_CACHE_DIP_CREDIT_DEN, RECLAIMABLE_CACHE_DIP_CREDIT_NUM,
        android_live_headroom_bytes, is_live_avail_dipped, resolve_dip_resilient_live_avail_bytes,
    },
};
use flm_engine::{
    Engine, SamplingOptions, SessionState, decode_step_native,
    state_machine::drivers::build_seeded_random_model,
    stream_init::{
        InitialStreamResidencyMode, PrerouterPresence, STREAMED_MOE_FALLBACK_MIN_PREFETCH_DEPTH,
        STREAMED_MOE_PREROUTER_MIN_PREFETCH_DEPTH, SlotBudgetPolicy,
        parse_proc_meminfo_reclaimable_file_cache_bytes, parse_proc_status_vm_swap_bytes,
        resolve_post_preload_prefetch_depth,
    },
};
use flm_model::{
    ModelConfig,
    model::{MlpModule, Model},
    modules::{BatchedPrerouter, FeatureTopKMode, PrerouterHead, linear::Linear},
};
use flm_safetensors::{AtomicFileSafeTensorsWriter, DeclaredTensor};
use flm_stream::{ExpertStore, StreamMode, StreamOptions};
use flm_testkit::{
    TinyModelSpec,
    gpu::{DEVICE_NAME_VULKAN, require_gpu_env, serial_guard, warn_gpu_skip},
    tolerance::TOL_STREAMING_EQUIVALENCE,
};
use flm_tokenizer::{BpeTokenizer, Tokenizer};
use gpu_compute::{ComputeDevice, vulkan::Context};

const SEED_L183C: u64 = 0x183C_0000_5EED;
const NUM_LAYERS: usize = 4;
const NUM_EXPERTS: usize = 8;
const TOTAL_ROUTED_EXPERTS: usize = (NUM_LAYERS - 1) * NUM_EXPERTS;
const TOP_K: usize = 2;
const HIDDEN_SIZE: usize = 64;
const INTERMEDIATE_SIZE: usize = 128;
const GROUP_SIZE: usize = 64;
const VOCAB_SIZE: usize = 256;
const NIBBLES_PER_U32: usize = 8;
const STREAMED_SLOTS_HALF: usize = 12;
const PREROUTER_HIDDEN_DIM: usize = 16;
const PREROUTER_SMALL_WEIGHT: f32 = 0.0;
const PREROUTER_TRANSITION_WEIGHT: f32 = 12.0;
const DECODE_STEPS: usize = 8;
const PARITY_DECODE_STEPS: usize = 8;
const CPU_EXACT_PREFIX_STEPS: usize = 4;
const PROMPT_TOKEN_START: u32 = 11;
const PROMPT_TOKEN_STRIDE: u32 = 17;

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;
const EDGE0_8B_SLOT_BYTES: u64 = 1_327_104;
const ANDROID_12G_RAM: u64 = 12 * GIB;
const ANDROID_4G_RAM: u64 = 4 * GIB;
const ANDROID_COMMITTED_TRUNK: u64 = 1_400 * MIB;
const ANDROID_PLANNED_USABLE: u64 = 4_500 * MIB;
const ANDROID_DIP_AVAIL: u64 = 1_240 * MIB;
const ANDROID_RESAMPLED_AVAIL: u64 = 2_300 * MIB;
const ANDROID_RECLAIMABLE_CACHE: u64 = 3_200 * MIB;
const ANDROID_RESERVE_BYTES: u64 = (32 + 56 + 256) * MIB;
const COLLAPSED_SLOT_CEILING: usize = 350;
const RECOVERED_SLOT_FLOOR: usize = 900;

const ERR_NO_LOADER: &str = "could not load the Vulkan loader";
const ERR_NO_DEVICE: &str = "no Vulkan physical device is available";
const ERR_INCOMPATIBLE_DRIVER: &str = "ERROR_INCOMPATIBLE_DRIVER";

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
        .expect("tiny model config parses")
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
    let path = dir.join("l183c_experts.safetensors");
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

/// Build a bias-free [`PrerouterHead`] encoding next-token expert transitions (`L183.C`).
///
/// Maps `(owner_expert_at_t -> consumer_expert_at_t_plus_1)` through the `cur_topk` one-hot slice.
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

fn attach_prerouter_transitions(model: &mut Model, transitions: &LayerTransitionMap) {
    let mut head_refs: Vec<(usize, PrerouterHead)> = Vec::new();
    for owner_layer in 1..(NUM_LAYERS - 1) {
        let pairs = transitions.get(&owner_layer).map_or(&[][..], Vec::as_slice);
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

fn build_seeded_moe_model_with_prerouter(
    device: Arc<dyn ComputeDevice>,
    dir: &std::path::Path,
    attach_store: bool,
    attach_prerouter: bool,
    transitions: Option<&LayerTransitionMap>,
) -> Result<(ModelConfig, Model), Box<dyn std::error::Error>> {
    let config = build_moe_config();
    let mut model = build_seeded_random_model(device, &config, SEED_L183C);
    for layer in &mut model.layers {
        if let MlpModule::Moe(ref mut moe) = layer.mlp {
            moe.is_softmax_routing = true;
            moe.num_experts = NUM_EXPERTS;
            moe.top_k = TOP_K;
        }
    }
    if attach_prerouter {
        let fallback_map = BTreeMap::from([
            (1usize, vec![(0, 4), (1, 5), (2, 6), (3, 7)]),
            (2usize, vec![(0, 5), (1, 6), (2, 7), (3, 4)]),
        ]);
        attach_prerouter_transitions(&mut model, transitions.unwrap_or(&fallback_map));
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

const MAX_GRACE_PINS: usize = (NUM_LAYERS - 1) * TOP_K;
const MIN_CPU_GPU_COSINE_SIMILARITY: f64 = 0.99;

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

#[test]
fn test_l183c_stream_init_activates_streamed_moe_lookahead_from_resident_downgrade()
-> Result<(), Box<dyn std::error::Error>> {
    let _guard = serial_guard();
    let Some(device) = acquire_vulkan_device() else {
        return Ok(());
    };

    // 1. Pure resolution matrix across all transitions.
    let from_resident_with_prerouter = resolve_post_preload_prefetch_depth(
        0,
        InitialStreamResidencyMode::Resident,
        SlotBudgetPolicy::Auto,
        STREAMED_SLOTS_HALF,
        TOTAL_ROUTED_EXPERTS,
        false,
        PrerouterPresence::Present,
    );
    assert_eq!(
        from_resident_with_prerouter.effective_depth,
        STREAMED_MOE_PREROUTER_MIN_PREFETCH_DEPTH
    );
    assert!(from_resident_with_prerouter.activated_from_resident_downgrade);
    assert!(from_resident_with_prerouter.promoted_for_prerouter);

    let from_default_depth_one = resolve_post_preload_prefetch_depth(
        STREAMED_MOE_FALLBACK_MIN_PREFETCH_DEPTH,
        InitialStreamResidencyMode::Streaming,
        SlotBudgetPolicy::Auto,
        STREAMED_SLOTS_HALF,
        TOTAL_ROUTED_EXPERTS,
        false,
        PrerouterPresence::Present,
    );
    assert_eq!(
        from_default_depth_one.effective_depth,
        STREAMED_MOE_PREROUTER_MIN_PREFETCH_DEPTH
    );
    assert!(!from_default_depth_one.activated_from_resident_downgrade);
    assert!(from_default_depth_one.promoted_for_prerouter);

    let without_prerouter = resolve_post_preload_prefetch_depth(
        0,
        InitialStreamResidencyMode::Resident,
        SlotBudgetPolicy::Auto,
        STREAMED_SLOTS_HALF,
        TOTAL_ROUTED_EXPERTS,
        false,
        PrerouterPresence::Absent,
    );
    assert_eq!(
        without_prerouter.effective_depth,
        STREAMED_MOE_FALLBACK_MIN_PREFETCH_DEPTH
    );
    assert!(without_prerouter.activated_from_resident_downgrade);
    assert!(!without_prerouter.promoted_for_prerouter);

    let explicit_zero_ablation = resolve_post_preload_prefetch_depth(
        0,
        InitialStreamResidencyMode::Streaming,
        SlotBudgetPolicy::Explicit,
        STREAMED_SLOTS_HALF,
        TOTAL_ROUTED_EXPERTS,
        false,
        PrerouterPresence::Present,
    );
    assert_eq!(explicit_zero_ablation.effective_depth, 0);

    let fully_resident = resolve_post_preload_prefetch_depth(
        2,
        InitialStreamResidencyMode::Streaming,
        SlotBudgetPolicy::Auto,
        TOTAL_ROUTED_EXPERTS,
        TOTAL_ROUTED_EXPERTS,
        true,
        PrerouterPresence::Present,
    );
    assert_eq!(fully_resident.effective_depth, 0);

    // 2. End-to-end Engine::with_stream_options starting in Resident (prefetch_depth = 0)
    //    while realizing SlotPool capacity < total_routed_experts.
    let tmp = tempfile::tempdir()?;
    let (_cfg, model) =
        build_seeded_moe_model_with_prerouter(Arc::clone(&device), tmp.path(), true, true, None)?;
    let model = Arc::new(model);
    assert!(model.has_prerouter());
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());

    let mut resident_downgrade_opts = StreamOptions {
        mode: StreamMode::Resident,
        prefetch_depth: 0,
        ..StreamOptions::default()
    };
    resident_downgrade_opts.set_explicit_slots(STREAMED_SLOTS_HALF);

    let engine = Engine::with_stream_options(
        Arc::clone(&model),
        Arc::clone(&tokenizer),
        GenerationConfig::default(),
        resident_downgrade_opts,
    )?;
    let pool = engine
        .slot_pool()
        .expect("partial streamed MoE must allocate a SlotPool");
    assert!(
        pool.num_slots() < TOTAL_ROUTED_EXPERTS,
        "realized slot pool {} must be < total routed experts {TOTAL_ROUTED_EXPERTS}",
        pool.num_slots()
    );
    assert!(!engine.is_fully_resident());
    assert_eq!(engine.stream_options().mode, StreamMode::Verify);
    assert!(
        engine.stream_options().prefetch_depth >= STREAMED_MOE_PREROUTER_MIN_PREFETCH_DEPTH,
        "Resident downgrade on prerouter MoE must activate prefetch_depth >= 2, got {}",
        engine.stream_options().prefetch_depth
    );

    let session = engine.create_session()?;
    let coord = session
        .coordinator()
        .expect("streamed session must attach PrefetchCoordinator");
    assert_eq!(coord.mode(), StreamMode::Verify);
    assert!(
        coord.prefetch_depth() >= STREAMED_MOE_PREROUTER_MIN_PREFETCH_DEPTH,
        "coordinator must receive prefetch_depth >= 2, got {}",
        coord.prefetch_depth()
    );

    // 3. Explicit Verify + Explicit slot sizing + prefetch_depth == 0 preserves ablation 0.
    let mut ablation_opts = StreamOptions {
        mode: StreamMode::Verify,
        prefetch_depth: 0,
        ..StreamOptions::default()
    };
    ablation_opts.set_explicit_slots(STREAMED_SLOTS_HALF);
    let ablation_engine =
        Engine::with_stream_options(model, tokenizer, GenerationConfig::default(), ablation_opts)?;
    assert_eq!(ablation_engine.stream_options().prefetch_depth, 0);
    Ok(())
}

#[test]
fn test_l183c_full_partition_boundary_lookahead_delivers_nonzero_prerouter_hit_rate_on_timeline_gate()
-> Result<(), Box<dyn std::error::Error>> {
    let _guard = serial_guard();
    let Some(device) = acquire_vulkan_device() else {
        return Ok(());
    };
    let tmp = tempfile::tempdir()?;
    let decode_tokens: Vec<u32> = (0..DECODE_STEPS)
        .map(|step| {
            let step_u32 = u32::try_from(step).expect("step fits u32");
            let vocab_u32 = u32::try_from(VOCAB_SIZE).expect("vocab fits u32");
            (PROMPT_TOKEN_START + step_u32 * PROMPT_TOKEN_STRIDE) % vocab_u32
        })
        .collect();
    let (config, ref_model) =
        build_seeded_moe_model_with_prerouter(Arc::clone(&device), tmp.path(), false, false, None)?;
    let transitions = observe_reference_routing_transitions(&config, &ref_model, &decode_tokens)?;
    let (_cfg, model) = build_seeded_moe_model_with_prerouter(
        Arc::clone(&device),
        tmp.path(),
        true,
        true,
        Some(&transitions),
    )?;
    let model = Arc::new(model);
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());

    // A: Active lookahead (Resident downgrade -> Verify + prefetch_depth >= 2 + UploadTimelineGate)
    let mut active_opts = StreamOptions {
        mode: StreamMode::Resident,
        prefetch_depth: 0,
        ..StreamOptions::default()
    };
    active_opts.set_explicit_slots(STREAMED_SLOTS_HALF);
    let engine_active = Engine::with_stream_options(
        Arc::clone(&model),
        Arc::clone(&tokenizer),
        GenerationConfig::default(),
        active_opts,
    )?;
    let mut session_active = engine_active.create_session()?;
    session_active.set_sampling_options(SamplingOptions::greedy());
    assert!(
        session_active
            .io_pool
            .as_ref()
            .and_then(|io| io.upload_gate())
            .is_some(),
        "Vulkan streaming engine must attach UploadTimelineGate"
    );

    // Verify preload filled every per-layer partition (the exact trigger of free_in_layer_region == 0).
    let coord_before = session_active.coordinator().expect("coordinator");
    for layer_idx in 1..NUM_LAYERS {
        let part_len = coord_before
            .residency()
            .layer_partition(flm_common::LayerIdx::new(layer_idx))
            .map_or(0, flm_stream::LayerSlotPartition::len);
        assert!(part_len > 0, "layer {layer_idx} must have a slot partition");
        assert_eq!(
            coord_before.residency().layer_resident_count(layer_idx),
            part_len,
            "layer {layer_idx} partition must start 100% preloaded full"
        );
    }

    let mut logits = vec![0.0_f32; config.vocab_size];
    for step in 0..DECODE_STEPS {
        let tok = (PROMPT_TOKEN_START + u32::try_from(step)? * PROMPT_TOKEN_STRIDE)
            % u32::try_from(VOCAB_SIZE)?;
        decode_step_native(&model, tok, &mut session_active, &mut logits)?;
    }
    let active_metrics = session_active
        .coordinator()
        .expect("active coordinator")
        .residency()
        .metrics()
        .clone();
    let active_hit_rate = active_metrics.prefetch_hit_rate();
    assert!(
        active_metrics.prefetch_hits > 0,
        "full-partition boundary lookahead under UploadTimelineGate must record prefetch_hits > 0, got {active_metrics:?}"
    );
    assert!(
        active_hit_rate > 0.0,
        "prerouter_hit_rate must be > 0% with active lookahead, got {active_hit_rate}"
    );
    let pinned_after = session_active
        .coordinator()
        .expect("active coordinator")
        .residency()
        .num_pinned();
    assert!(
        pinned_after <= MAX_GRACE_PINS,
        "boundary lookahead fallback must not leak pins beyond {MAX_GRACE_PINS} grace pins, got {pinned_after}"
    );
    session_active
        .coordinator_mut()
        .expect("active coordinator")
        .clear_transient_pins();
    assert_eq!(
        session_active
            .coordinator()
            .expect("active coordinator")
            .residency()
            .num_pinned(),
        0,
        "clearing transient grace pins must leave 0 leaked pins"
    );

    // B: Explicit prefetch_depth == 0 ablation must record 0 prefetch_hits and 0% prerouter_hit_rate.
    let mut disabled_opts = StreamOptions {
        mode: StreamMode::Verify,
        prefetch_depth: 0,
        ..StreamOptions::default()
    };
    disabled_opts.set_explicit_slots(STREAMED_SLOTS_HALF);
    let engine_disabled = Engine::with_stream_options(
        Arc::clone(&model),
        tokenizer,
        GenerationConfig::default(),
        disabled_opts,
    )?;
    let mut session_disabled = engine_disabled.create_session()?;
    session_disabled.set_sampling_options(SamplingOptions::greedy());
    assert_eq!(
        session_disabled
            .coordinator()
            .expect("disabled coordinator")
            .prefetch_depth(),
        0
    );
    for step in 0..DECODE_STEPS {
        let tok = (PROMPT_TOKEN_START + u32::try_from(step)? * PROMPT_TOKEN_STRIDE)
            % u32::try_from(VOCAB_SIZE)?;
        decode_step_native(&model, tok, &mut session_disabled, &mut logits)?;
    }
    let disabled_metrics = session_disabled
        .coordinator()
        .expect("disabled coordinator")
        .residency()
        .metrics()
        .clone();
    assert_eq!(
        disabled_metrics.prefetch_hits, 0,
        "prefetch_depth == 0 must yield 0 prefetch_hits, got {disabled_metrics:?}"
    );
    assert!(
        disabled_metrics.prefetch_hit_rate().abs() < f64::EPSILON,
        "prefetch_depth == 0 must yield 0.0% prerouter_hit_rate"
    );
    Ok(())
}

#[test]
fn test_l183c_live_memory_dip_resilience_prevents_307_slot_collapse_within_ceiling() {
    // 1. Parse realistic Android /proc/meminfo & /proc/self/status snippets.
    let meminfo_sample = "\
MemTotal:       12582912 kB
MemFree:          412000 kB
MemAvailable:    1269760 kB
Buffers:            4096 kB
Cached:          3481600 kB
Shmem:            204800 kB
SReclaimable:     327680 kB
";
    let expected_reclaimable = (3_481_600 - 204_800 + 327_680) * 1024;
    assert_eq!(
        parse_proc_meminfo_reclaimable_file_cache_bytes(meminfo_sample),
        expected_reclaimable
    );
    assert_eq!(
        parse_proc_status_vm_swap_bytes("VmRSS:\t  512000 kB\nVmSwap:\t       0 kB\n"),
        0
    );
    assert_eq!(
        parse_proc_status_vm_swap_bytes("VmRSS:\t  512000 kB\nVmSwap:\t   16384 kB\n"),
        16_384 * 1024
    );

    // 2. Reproduce the raw 307-slot collapse when MemAvailable dips transiently to 1,240 MiB.
    assert!(is_live_avail_dipped(
        ANDROID_DIP_AVAIL,
        ANDROID_PLANNED_USABLE
    ));
    let raw_plannable = ANDROID_DIP_AVAIL.saturating_sub(android_live_headroom_bytes(
        ANDROID_DIP_AVAIL,
        ANDROID_12G_RAM,
    ));
    let raw_slots = usize::try_from(
        raw_plannable
            .saturating_sub(ANDROID_RESERVE_BYTES)
            .div_euclid(EDGE0_8B_SLOT_BYTES),
    )
    .expect("slot count fits usize");
    assert!(
        raw_slots <= COLLAPSED_SLOT_CEILING,
        "baseline dip fixture must reproduce <= {COLLAPSED_SLOT_CEILING}-slot collapse, got {raw_slots}"
    );

    // 3. Transient dip with VmSwap == 0 and high clean file page cache recovers healthy slot count
    //    strictly within hard RAM ceiling and planned budget.
    let recovered = resolve_dip_resilient_live_avail_bytes(&LiveMemoryDipInput {
        instant_avail_bytes: ANDROID_DIP_AVAIL,
        resampled_peak_avail_bytes: ANDROID_RESAMPLED_AVAIL,
        reclaimable_file_cache_bytes: ANDROID_RECLAIMABLE_CACHE,
        total_ram_bytes: ANDROID_12G_RAM,
        committed_process_bytes: ANDROID_COMMITTED_TRUNK,
        process_vm_swap_bytes: 0,
        planned_usable_bytes: ANDROID_PLANNED_USABLE,
    });
    let expected_credit = ANDROID_RECLAIMABLE_CACHE
        .saturating_mul(RECLAIMABLE_CACHE_DIP_CREDIT_NUM)
        .div_euclid(RECLAIMABLE_CACHE_DIP_CREDIT_DEN);
    assert_eq!(
        recovered.recovered_by_resample_bytes,
        ANDROID_RESAMPLED_AVAIL - ANDROID_DIP_AVAIL
    );
    assert_eq!(recovered.reclaimable_cache_credit_bytes, expected_credit);
    assert!(recovered.effective_avail_bytes <= recovered.hard_ceiling_bytes);
    assert!(recovered.effective_avail_bytes <= ANDROID_PLANNED_USABLE);

    let recovered_plannable =
        recovered
            .effective_avail_bytes
            .saturating_sub(android_live_headroom_bytes(
                recovered.effective_avail_bytes,
                ANDROID_12G_RAM,
            ));
    let recovered_slots = usize::try_from(
        recovered_plannable
            .saturating_sub(ANDROID_RESERVE_BYTES)
            .div_euclid(EDGE0_8B_SLOT_BYTES),
    )
    .expect("recovered slots fit usize");
    assert!(
        recovered_slots >= RECOVERED_SLOT_FLOOR,
        "dip-resilient sizing must prevent 307-slot collapse (>= {RECOVERED_SLOT_FLOOR} slots), got {recovered_slots}"
    );

    // 4. Even with zero resample recovery, clean page cache alone lifts out of pathological collapse.
    let cache_only = resolve_dip_resilient_live_avail_bytes(&LiveMemoryDipInput {
        instant_avail_bytes: ANDROID_DIP_AVAIL,
        resampled_peak_avail_bytes: ANDROID_DIP_AVAIL,
        reclaimable_file_cache_bytes: ANDROID_RECLAIMABLE_CACHE,
        total_ram_bytes: ANDROID_12G_RAM,
        committed_process_bytes: ANDROID_COMMITTED_TRUNK,
        process_vm_swap_bytes: 0,
        planned_usable_bytes: ANDROID_PLANNED_USABLE,
    });
    assert_eq!(cache_only.reclaimable_cache_credit_bytes, expected_credit);
    assert!(cache_only.effective_avail_bytes > ANDROID_DIP_AVAIL);
    assert!(cache_only.effective_avail_bytes <= cache_only.hard_ceiling_bytes);

    // 5. Safety guard A: non-zero VmSwap strictly disables all dip credit & optimistic resampling.
    let swap_active = resolve_dip_resilient_live_avail_bytes(&LiveMemoryDipInput {
        instant_avail_bytes: ANDROID_DIP_AVAIL,
        resampled_peak_avail_bytes: ANDROID_RESAMPLED_AVAIL,
        reclaimable_file_cache_bytes: ANDROID_RECLAIMABLE_CACHE,
        total_ram_bytes: ANDROID_12G_RAM,
        committed_process_bytes: ANDROID_COMMITTED_TRUNK,
        process_vm_swap_bytes: 64 * MIB,
        planned_usable_bytes: ANDROID_PLANNED_USABLE,
    });
    assert_eq!(swap_active.effective_avail_bytes, ANDROID_DIP_AVAIL);
    assert_eq!(swap_active.reclaimable_cache_credit_bytes, 0);
    assert_eq!(swap_active.recovered_by_resample_bytes, 0);

    // 6. Safety guard B: low reclaimable cache (< 256 MiB) grants 0 credit (genuine anon pressure).
    let no_cache = resolve_dip_resilient_live_avail_bytes(&LiveMemoryDipInput {
        instant_avail_bytes: ANDROID_DIP_AVAIL,
        resampled_peak_avail_bytes: ANDROID_DIP_AVAIL,
        reclaimable_file_cache_bytes: MIN_RECLAIMABLE_CACHE_FOR_DIP_CREDIT_BYTES - 1,
        total_ram_bytes: ANDROID_12G_RAM,
        committed_process_bytes: ANDROID_COMMITTED_TRUNK,
        process_vm_swap_bytes: 0,
        planned_usable_bytes: ANDROID_PLANNED_USABLE,
    });
    assert_eq!(no_cache.effective_avail_bytes, ANDROID_DIP_AVAIL);
    assert_eq!(no_cache.reclaimable_cache_credit_bytes, 0);

    // 7. Safety guard C: tight physical RAM ceiling strictly clamps credited budget.
    let tight_4g = resolve_dip_resilient_live_avail_bytes(&LiveMemoryDipInput {
        instant_avail_bytes: 1_100 * MIB,
        resampled_peak_avail_bytes: 1_100 * MIB,
        reclaimable_file_cache_bytes: ANDROID_RECLAIMABLE_CACHE,
        total_ram_bytes: ANDROID_4G_RAM,
        committed_process_bytes: 2_000 * MIB,
        process_vm_swap_bytes: 0,
        planned_usable_bytes: ANDROID_PLANNED_USABLE,
    });
    assert!(
        tight_4g.effective_avail_bytes <= tight_4g.hard_ceiling_bytes,
        "effective_avail {} must never exceed hard_ceiling {}",
        tight_4g.effective_avail_bytes,
        tight_4g.hard_ceiling_bytes
    );
}

#[test]
fn test_l183c_streamed_moe_lookahead_vs_resident_and_cpu_greedy_bit_parity()
-> Result<(), Box<dyn std::error::Error>> {
    let _guard = serial_guard();
    let Some(device) = acquire_vulkan_device() else {
        return Ok(());
    };
    let tmp = tempfile::tempdir()?;
    let (config, cpu_model) =
        build_seeded_moe_model_with_prerouter(Arc::clone(&device), tmp.path(), false, false, None)?;
    let policy = flm_engine::stream_init::derive_policy_for_model(
        &cpu_model,
        flm_common::policy::MemoryPressure::Normal,
        &flm_common::policy::MemoryConfig::default(),
    )?;

    // 1. CPU reference greedy rollout over `CPU_EXACT_PREFIX_STEPS` under the identical policy.
    let mut cpu_state = SessionState::for_model_with_policy(&cpu_model, &policy);
    cpu_state.force_cpu = true;
    cpu_state.set_sampling_options(SamplingOptions::greedy());
    let mut cpu_tokens = Vec::with_capacity(CPU_EXACT_PREFIX_STEPS);
    let mut cpu_logits_history = Vec::with_capacity(CPU_EXACT_PREFIX_STEPS);
    let mut next_tok = PROMPT_TOKEN_START;
    for _ in 0..CPU_EXACT_PREFIX_STEPS {
        let mut logits = vec![0.0_f32; config.vocab_size];
        decode_step_native(&cpu_model, next_tok, &mut cpu_state, &mut logits)?;
        next_tok = greedy_argmax(&logits);
        cpu_tokens.push(next_tok);
        cpu_logits_history.push(logits);
    }

    // 2. ResidentMoe GPU greedy rollout over `PARITY_DECODE_STEPS` (also provides exact next-token
    //    routing transitions for the synthetic prerouter).
    let mut resident_model_probe =
        build_seeded_moe_model_with_prerouter(Arc::clone(&device), tmp.path(), false, false, None)?
            .1;
    let mut resident_probe_state =
        SessionState::for_model_with_policy(&resident_model_probe, &policy);
    resident_probe_state.set_sampling_options(SamplingOptions::greedy());
    resident_probe_state.ensure_gpu_state(&resident_model_probe)?;
    let mut resident_tokens = Vec::with_capacity(PARITY_DECODE_STEPS);
    let mut resident_logits_history = Vec::with_capacity(PARITY_DECODE_STEPS);
    let mut rollout_inputs = Vec::with_capacity(PARITY_DECODE_STEPS);
    next_tok = PROMPT_TOKEN_START;
    for step in 0..PARITY_DECODE_STEPS {
        rollout_inputs.push(next_tok);
        let mut logits = vec![0.0_f32; config.vocab_size];
        decode_step_native(
            &resident_model_probe,
            next_tok,
            &mut resident_probe_state,
            &mut logits,
        )?;
        if let Some(cpu_logits) = cpu_logits_history.get(step) {
            let cos = cosine_similarity(&logits, cpu_logits);
            assert!(
                cos >= MIN_CPU_GPU_COSINE_SIMILARITY,
                "ResidentMoe step {step} vs CPU cosine {cos} below {MIN_CPU_GPU_COSINE_SIMILARITY}"
            );
        }
        next_tok = greedy_argmax(&logits);
        resident_tokens.push(next_tok);
        resident_logits_history.push(logits);
    }
    assert_eq!(
        &resident_tokens[..CPU_EXACT_PREFIX_STEPS],
        cpu_tokens.as_slice(),
        "ResidentMoe greedy prefix must match CPU reference bit-for-bit"
    );
    drop(resident_probe_state);
    resident_model_probe.expert_store = None;
    let transitions = observe_reference_routing_transitions(&config, &cpu_model, &rollout_inputs)?;
    let (_, streamed_model) = build_seeded_moe_model_with_prerouter(
        Arc::clone(&device),
        tmp.path(),
        true,
        true,
        Some(&transitions),
    )?;

    let streamed_model = Arc::new(streamed_model);
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());
    let mut streamed_opts = StreamOptions {
        mode: StreamMode::Resident,
        prefetch_depth: 0,
        ..StreamOptions::default()
    };
    streamed_opts.set_explicit_slots(STREAMED_SLOTS_HALF);
    let streamed_engine = Engine::with_stream_options(
        Arc::clone(&streamed_model),
        tokenizer,
        GenerationConfig::default(),
        streamed_opts,
    )?;
    assert_eq!(streamed_engine.stream_options().mode, StreamMode::Verify);
    assert!(
        streamed_engine.stream_options().prefetch_depth
            >= STREAMED_MOE_PREROUTER_MIN_PREFETCH_DEPTH
    );

    // 3. StreamedMoe (lookahead + UploadTimelineGate) greedy rollout across TWO sequential
    //    sessions to exercise ModelGpuRuntimeCache reuse as well.
    for reuse_round in 0..2usize {
        let mut streamed_state = streamed_engine.create_session()?;
        streamed_state.set_sampling_options(SamplingOptions::greedy());
        let mut streamed_tokens = Vec::with_capacity(PARITY_DECODE_STEPS);
        next_tok = PROMPT_TOKEN_START;
        for step in 0..PARITY_DECODE_STEPS {
            let mut logits = vec![0.0_f32; config.vocab_size];
            decode_step_native(&streamed_model, next_tok, &mut streamed_state, &mut logits)?;
            let res_logits = resident_logits_history
                .get(step)
                .expect("resident logits recorded for every step");
            let gpu_diff = logits
                .iter()
                .zip(res_logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                f64::from(gpu_diff) <= TOL_STREAMING_EQUIVALENCE,
                "StreamedMoe round {reuse_round} step {step} vs ResidentMoe diff {gpu_diff} exceeded {TOL_STREAMING_EQUIVALENCE}"
            );
            if let Some(cpu_logits) = cpu_logits_history.get(step) {
                let cpu_cos = cosine_similarity(&logits, cpu_logits);
                assert!(
                    cpu_cos >= MIN_CPU_GPU_COSINE_SIMILARITY,
                    "StreamedMoe round {reuse_round} step {step} vs CPU cosine {cpu_cos} below {MIN_CPU_GPU_COSINE_SIMILARITY}"
                );
            }
            next_tok = greedy_argmax(&logits);
            streamed_tokens.push(next_tok);
        }
        assert_eq!(
            &streamed_tokens[..CPU_EXACT_PREFIX_STEPS],
            cpu_tokens.as_slice(),
            "StreamedMoe round {reuse_round} greedy prefix must match CPU reference bit-for-bit"
        );
        assert_eq!(
            streamed_tokens, resident_tokens,
            "StreamedMoe round {reuse_round} greedy tokens must match ResidentMoe bit-for-bit"
        );
        let metrics = streamed_state
            .coordinator()
            .expect("streamed coordinator")
            .residency()
            .metrics()
            .clone();
        if reuse_round == 0 {
            assert!(
                metrics.prefetch_hits > 0 && metrics.prefetch_hit_rate() > 0.0,
                "StreamedMoe round 0 must record nonzero prerouter hits, got {metrics:?}"
            );
        } else {
            assert!(
                metrics.cache_hits > 0,
                "StreamedMoe reused session round {reuse_round} must record warm residency hits, got {metrics:?}"
            );
        }
        let pinned = streamed_state
            .coordinator()
            .expect("streamed coordinator")
            .residency()
            .num_pinned();
        assert!(
            pinned <= MAX_GRACE_PINS,
            "StreamedMoe round {reuse_round} must not leak pins beyond {MAX_GRACE_PINS} grace pins, got {pinned}"
        );
        streamed_state.detach_device_state();
    }
    Ok(())
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn mapped_file_rss_kib(target_path: &std::path::Path) -> Result<u64, std::io::Error> {
    let smaps = std::fs::read_to_string("/proc/self/smaps")?;
    let suffix = target_path.to_string_lossy();
    let mut in_target_vma = false;
    let mut rss_kib = 0u64;
    for line in smaps.lines() {
        let is_header =
            line.as_bytes().first().is_some_and(u8::is_ascii_hexdigit) && line.contains('-');
        if is_header {
            in_target_vma = line.ends_with(suffix.as_ref());
            continue;
        }
        if in_target_vma
            && let Some(rest) = line.trim_start().strip_prefix("Rss:")
            && let Some(tok) = rest.split_whitespace().next()
            && let Ok(val) = tok.parse::<u64>()
        {
            rss_kib = rss_kib.saturating_add(val);
        }
    }
    Ok(rss_kib)
}

#[cfg(any(target_os = "linux", target_os = "android"))]
#[test]
fn test_l183c_stream_init_partial_preload_evicts_duplicate_rss_file_and_reserves_12gb_uma_headroom()
-> Result<(), Box<dyn std::error::Error>> {
    let _guard = serial_guard();
    let runtime_reserve = 236 * MIB;
    let post_reserve = flm_engine::stream_init::compute_android_tier1_targets_post_reserve(
        flm_stream::adaptive::UmaAllocationAccounting::GraphicsOrDmaBuf,
        4_040_000_000,
        flm_stream::android_mem_not_visible_bytes(12 * 1024 * MIB),
        320 * MIB,
        runtime_reserve,
    );
    let expected_net = 4_040_000_000_u64.saturating_sub(runtime_reserve.saturating_add(
        flm_engine::stream_init::android_post_pool_transient_reserve_bytes(4_040_000_000),
    ));
    assert_eq!(post_reserve.headroom_bytes, expected_net);
    assert_eq!(post_reserve.rss_file_bytes, 0);

    let Some(device) = acquire_vulkan_device() else {
        return Ok(());
    };
    let tmp = tempfile::tempdir()?;
    let (_, streamed_model) =
        build_seeded_moe_model_with_prerouter(device, tmp.path(), true, false, None)?;
    let store = streamed_model
        .expert_store
        .as_ref()
        .expect("seeded expert store");
    let st_len = usize::try_from(store.safetensors().source().len())?;
    store.safetensors().warm(0..st_len);
    let st_path = tmp.path().join("l183c_experts.safetensors");
    let rss_before_kib = mapped_file_rss_kib(&st_path)?;
    let page_bytes = flm_safetensors::advise::system_page_size();
    let page_kib = (page_bytes.div_euclid(1024).max(1)) as u64;
    let expected_post_evict_tail_kib = if st_len.rem_euclid(page_bytes) == 0 {
        0
    } else {
        page_kib
    };
    assert!(
        rss_before_kib > expected_post_evict_tail_kib.saturating_add(page_kib.saturating_mul(4)),
        "warming l183c_experts.safetensors must fault interior RssFile PTEs before Engine init (got {rss_before_kib} KiB)"
    );

    let streamed_model = Arc::new(streamed_model);
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());
    let mut streamed_opts = StreamOptions {
        mode: StreamMode::Verify,
        warm_on_start: false,
        ..StreamOptions::default()
    };
    streamed_opts.set_explicit_slots(STREAMED_SLOTS_HALF);
    let engine = Engine::with_stream_options(
        Arc::clone(&streamed_model),
        tokenizer,
        GenerationConfig::default(),
        streamed_opts,
    )?;
    assert!(!engine.is_fully_resident());
    let rss_after_kib = mapped_file_rss_kib(&st_path)?;
    assert_eq!(
        rss_after_kib, expected_post_evict_tail_kib,
        "partial SlotPool preload (current_slot > 0) must evict all interior RssFile PTEs (before={rss_before_kib} KiB, after={rss_after_kib} KiB)"
    );
    Ok(())
}
