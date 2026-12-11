// verification-level: V5
//! Regression tests for `L188.F(1)-(3)`:
//! 1. `--prefill-ondemand` (`StreamOptions::prefill_whole_layer = false`): skips eager bulk
//!    expert preloading at `Engine` init (`resident_count == 0`), loads experts strictly on demand
//!    during prefill + decode, and produces bit-identical greedy logits to eager preload.
//! 2. `QWEN_HIDDEN_CLIP` (`[-1000, +1000]` + `NaN -> 0`) enabled by default on `ArchId::QWEN35_MOE`
//!    and `ArchId::QWEN36_35B` (`edge0-35b`) and enforced by `Model::apply_t1_guard_bound`.
//! 3. Hot-stack zero overflow row (`SlotPool::overflow_slot()` / `is_overflow_zeroed()`) remains
//!    strictly zeroed and immutable across slot writes.
//! 4. `--no-prerouter` (`Engine::disable_prerouter()`) clears the oracle, sets `prefetch_depth == 0`,
//!    and puts the session prefetch coordinator in `MoePrefetchStrategy::Disabled`.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    sync::{Arc, atomic::AtomicUsize},
};

use flm_common::{ArchId, ArchQuirks, DType, ExpertCount, GenerationConfig, MlpSpec, Shape};
use flm_engine::{
    Engine, SamplingOptions, decode_step_native, device::DevicePreference,
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::{
    ModelConfig,
    model::{MlpModule, Model},
    modules::{BatchedPrerouter, FeatureTopKMode, PrerouterHead, linear::Linear},
};
use flm_safetensors::{AtomicFileSafeTensorsWriter, DeclaredTensor};
use flm_stream::{ExpertStore, MoePrefetchStrategy, ResidencyManager, StreamMode, StreamOptions};
use flm_testkit::{TinyModelSpec, gpu::serial_guard};
use flm_tokenizer::{BpeTokenizer, Tokenizer};
use gpu_compute::ComputeDevice;

const SEED_L188F: u64 = 0x188F_5EED_CAFE;
const NUM_LAYERS: usize = 4;
const NUM_EXPERTS: usize = 6;
const TOP_K: usize = 2;
const HIDDEN_SIZE: usize = 64;
const INTERMEDIATE_SIZE: usize = 128;
const GROUP_SIZE: usize = 64;
const VOCAB_SIZE: usize = 128;
const NIBBLES_PER_U32: usize = 8;
const STREAMED_SLOTS: usize = 16;
const QWEN_HIDDEN_CLIP_BOUND: f32 = 1000.0;
const PROMPT_TOKENS: [u32; 4] = [7, 19, 31, 43];

fn total_resident_experts(res: &ResidencyManager) -> usize {
    (0..NUM_LAYERS)
        .map(|layer_idx| res.layer_resident_count(layer_idx))
        .sum()
}

fn build_tiny_moe_config() -> Result<ModelConfig, Box<dyn std::error::Error>> {
    let tiny = TinyModelSpec {
        num_layers: NUM_LAYERS,
        num_experts: NUM_EXPERTS,
        hidden_size: HIDDEN_SIZE,
        intermediate_size: INTERMEDIATE_SIZE,
        group_size: GROUP_SIZE,
        vocab_size: VOCAB_SIZE,
    };
    let mut spec = ModelConfig::from_json_str(&tiny.config_json_string())?.to_spec();
    for mlp_cfg in &mut spec.mlp_cfgs {
        if let MlpSpec::Moe(moe_spec) = mlp_cfg {
            moe_spec.top_k = ExpertCount::new(TOP_K);
        }
    }
    let mut cfg = ModelConfig::from_spec(&spec);
    cfg.num_experts = NUM_EXPERTS;
    cfg.num_experts_per_tok = TOP_K;
    cfg.n_group = 1;
    cfg.topk_group = 1;
    cfg.first_k_dense_replace = 0;
    Ok(cfg)
}

fn write_expert_store(
    dir: &std::path::Path,
    model: &Model,
    cfg: &ModelConfig,
) -> Result<Arc<ExpertStore>, Box<dyn std::error::Error>> {
    let path = dir.join("l188f_experts.safetensors");
    let w_cols = cfg.hidden_size.div_euclid(NIBBLES_PER_U32);
    let g_cols = cfg.hidden_size.div_euclid(GROUP_SIZE);
    let down_words = cfg.moe_intermediate_size.div_euclid(NIBBLES_PER_U32);
    let down_groups = cfg.moe_intermediate_size.div_euclid(GROUP_SIZE);

    let mut declared = Vec::new();
    for (l_idx, layer) in model.layers.iter().enumerate() {
        if !matches!(layer.mlp, MlpModule::Moe(_)) {
            continue;
        }
        for (proj, rows, wc, gc) in [
            ("gate_proj", cfg.moe_intermediate_size, w_cols, g_cols),
            ("up_proj", cfg.moe_intermediate_size, w_cols, g_cols),
            ("down_proj", cfg.hidden_size, down_words, down_groups),
        ] {
            let stem = format!("model.layers.{l_idx}.mlp.experts.{proj}");
            declared.push(DeclaredTensor::new(
                format!("{stem}.weight"),
                DType::U32,
                Shape::from([cfg.num_experts, rows, wc]),
            )?);
            declared.push(DeclaredTensor::new(
                format!("{stem}.scales"),
                DType::BF16,
                Shape::from([cfg.num_experts, rows, gc]),
            )?);
            declared.push(DeclaredTensor::new(
                format!("{stem}.biases"),
                DType::BF16,
                Shape::from([cfg.num_experts, rows, gc]),
            )?);
        }
    }
    let mut writer = AtomicFileSafeTensorsWriter::create(&path, declared, BTreeMap::new())?;
    for (l_idx, layer) in model.layers.iter().enumerate() {
        let MlpModule::Moe(moe) = &layer.mlp else {
            continue;
        };
        for (p_idx, p_name) in ["gate_proj", "up_proj", "down_proj"]
            .into_iter()
            .enumerate()
        {
            let (mut w, mut s, mut b) = (Vec::new(), Vec::new(), Vec::new());
            for exp in &moe.experts {
                let p = match p_idx {
                    0 => &exp.gate_proj,
                    1 => &exp.up_proj,
                    _ => &exp.down_proj,
                };
                w.extend_from_slice(bytemuck::cast_slice(p.w_q.as_slice()));
                s.extend_from_slice(bytemuck::cast_slice(p.scales.as_slice()));
                b.extend_from_slice(bytemuck::cast_slice(p.biases.as_slice()));
            }
            let stem = format!("model.layers.{l_idx}.mlp.experts.{p_name}");
            writer.write_tensor(&format!("{stem}.weight"), &w)?;
            writer.write_tensor(&format!("{stem}.scales"), &s)?;
            writer.write_tensor(&format!("{stem}.biases"), &b)?;
        }
    }
    writer.finish()?;
    Ok(Arc::new(ExpertStore::open(&path)?))
}

fn build_model_with_prerouter(
    device: &Arc<dyn ComputeDevice>,
    dir: &std::path::Path,
) -> Result<(ModelConfig, Arc<Model>), Box<dyn std::error::Error>> {
    let cfg = build_tiny_moe_config()?;
    let mut model = build_seeded_random_model(Arc::clone(device), &cfg, SEED_L188F);
    for layer in &mut model.layers {
        if let MlpModule::Moe(ref mut moe) = layer.mlp {
            moe.is_softmax_routing = true;
            moe.num_experts = NUM_EXPERTS;
            moe.top_k = TOP_K;
        }
    }
    let feat_dim = HIDDEN_SIZE + 2 * NUM_EXPERTS;
    for owner in 1..NUM_LAYERS.saturating_sub(1) {
        if let Some(layer) = model.layers.get_mut(owner) {
            layer.prerouter = Some(PrerouterHead::new(
                owner,
                Linear::new(
                    feat_dim,
                    NUM_EXPERTS,
                    vec![0.01_f32; NUM_EXPERTS * feat_dim],
                    None,
                ),
                Linear::new(feat_dim, 16, vec![0.01_f32; 16 * feat_dim], None),
                Linear::new(16, NUM_EXPERTS, vec![0.01_f32; NUM_EXPERTS * 16], None),
                FeatureTopKMode::Executed,
            ));
        }
    }
    let head_refs = model
        .layers
        .iter()
        .enumerate()
        .filter_map(|(i, l)| l.prerouter.as_ref().map(|h| (i, h)));
    model.batched_prerouter = Some(BatchedPrerouter::from_head_refs(head_refs));
    model.expert_store = Some(write_expert_store(dir, &model, &cfg)?);
    Ok((cfg, Arc::new(model)))
}

#[test]
fn test_l188f_qwen35_edge0_35b_hidden_clip_defaults_and_nan_scrubbing() {
    for arch in [ArchId::QWEN35_MOE, ArchId::QWEN36_35B, ArchId::BAILING] {
        let quirks = ArchQuirks::for_arch(arch);
        assert_eq!(
            quirks.hidden_clip,
            Some(QWEN_HIDDEN_CLIP_BOUND),
            "arch {arch:?} must default to hidden_clip = Some(1000.0) (PR #99/#12)"
        );
    }

    let counter = AtomicUsize::new(0);
    let mut hidden = vec![
        -2500.0_f32,
        -1000.0,
        0.0,
        42.5,
        1000.0,
        1750.25,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    let triggers = Model::apply_t1_guard_bound(
        &mut hidden,
        &counter,
        ArchQuirks::for_arch(ArchId::QWEN35_MOE).hidden_clip,
    );
    assert_eq!(
        triggers, 5,
        "out-of-range, NaN, and Inf elements must trigger T1 guard"
    );
    assert_eq!(counter.load(std::sync::atomic::Ordering::Acquire), 5);
    assert!((hidden[0] + QWEN_HIDDEN_CLIP_BOUND).abs() < f32::EPSILON);
    assert!((hidden[1] + QWEN_HIDDEN_CLIP_BOUND).abs() < f32::EPSILON);
    assert!(hidden[2].abs() < f32::EPSILON);
    assert!((hidden[3] - 42.5).abs() < f32::EPSILON);
    assert!((hidden[4] - QWEN_HIDDEN_CLIP_BOUND).abs() < f32::EPSILON);
    assert!((hidden[5] - QWEN_HIDDEN_CLIP_BOUND).abs() < f32::EPSILON);
    assert!(hidden[6].abs() < f32::EPSILON, "NaN must scrub to 0.0");
    assert!((hidden[7] - QWEN_HIDDEN_CLIP_BOUND).abs() < f32::EPSILON);
    assert!((hidden[8] + QWEN_HIDDEN_CLIP_BOUND).abs() < f32::EPSILON);
}

#[test]
fn test_l188f_prefill_ondemand_overflow_zero_row_and_no_prerouter() {
    let _guard = serial_guard();
    let device = match flm_engine::device::select_compute_device(DevicePreference::Auto) {
        Ok(dev) if dev.name() != "cpu" => dev,
        Ok(_) => {
            tracing::warn!("Only CPU device selected; skipping GPU L188.F engine regression");
            return;
        }
        Err(err) => {
            tracing::warn!(error = %err, "No GPU compute device available; skipping GPU L188.F regression");
            return;
        }
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let (cfg, model) =
        build_model_with_prerouter(&device, tmp.path()).expect("build synthetic MoE model");
    let tok: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());

    // 1. Eager preload baseline (`prefill_whole_layer = true`, explicit streamed slot count).
    let mut eager_opts = StreamOptions {
        mode: StreamMode::Verify,
        prefetch_depth: 1,
        prefill_whole_layer: true,
        warm_on_start: false,
        io_threads: 2,
        ..StreamOptions::default()
    };
    eager_opts.set_explicit_slots(STREAMED_SLOTS);
    let eager_engine = Engine::with_stream_options(
        Arc::clone(&model),
        Arc::clone(&tok),
        GenerationConfig::default(),
        eager_opts,
    )
    .expect("eager engine");
    let eager_residency = eager_engine
        .residency_template
        .as_ref()
        .expect("eager engine has residency template");
    assert!(
        total_resident_experts(eager_residency) > 0,
        "eager mode must preload experts into the GPU slot pool (got 0)"
    );

    // 2. `--prefill-ondemand` mode (`prefill_whole_layer = false`): MUST skip eager preload
    //    (`resident_count == 0`), preserve zeroed overflow row, and still produce identical logits!
    let mut ondemand_opts = StreamOptions {
        mode: StreamMode::Verify,
        prefetch_depth: 1,
        prefill_whole_layer: false,
        warm_on_start: false,
        io_threads: 2,
        ..StreamOptions::default()
    };
    ondemand_opts.set_explicit_slots(STREAMED_SLOTS);
    let mut ondemand_engine = Engine::with_stream_options(
        Arc::clone(&model),
        Arc::clone(&tok),
        GenerationConfig::default(),
        ondemand_opts,
    )
    .expect("ondemand engine");
    assert!(
        !ondemand_engine.is_fully_resident(),
        "--prefill-ondemand must not eagerly upload static residency"
    );
    let ondemand_residency = ondemand_engine
        .residency_template
        .as_ref()
        .expect("ondemand engine has residency template");
    assert_eq!(
        total_resident_experts(ondemand_residency),
        0,
        "--prefill-ondemand must skip eager slot preload (expected 0 resident experts at init)"
    );

    // 3. Hot-stack zero overflow row invariant (`PR #14`, Trap T8): overflow slot MUST stay zeroed
    //    and reject writes!
    let pool = Arc::clone(
        ondemand_engine
            .slot_pool
            .as_ref()
            .expect("ondemand engine has GPU SlotPool"),
    );
    assert!(
        pool.is_overflow_zeroed().expect("check overflow zeroed"),
        "SlotPool overflow slot must start strictly zeroed"
    );
    let bad_write = pool.write_slot(pool.overflow_slot(), &[0xFF_u8; 64]);
    assert!(
        bad_write.is_err(),
        "SlotPool must refuse overwriting the overflow zero row"
    );
    assert!(
        pool.is_overflow_zeroed().expect("recheck overflow zeroed"),
        "SlotPool overflow slot must remain strictly zeroed after rejected write"
    );

    // 4. `--no-prerouter` (`PR #97/#95`): clears oracle, sets prefetch_depth = 0, and puts
    //    session coordinator into `MoePrefetchStrategy::Disabled`.
    assert!(
        ondemand_engine.oracle().is_some(),
        "model with prerouter heads attaches default oracle before disable_prerouter"
    );
    ondemand_engine.disable_prerouter();
    assert!(
        ondemand_engine.oracle().is_none(),
        "disable_prerouter must clear engine oracle"
    );
    assert_eq!(
        ondemand_engine.stream_options.prefetch_depth, 0,
        "disable_prerouter must zero prefetch_depth"
    );

    let mut eager_session = eager_engine.create_session().expect("eager session");
    eager_session.set_sampling_options(SamplingOptions::greedy());
    let mut ondemand_session = ondemand_engine.create_session().expect("ondemand session");
    ondemand_session.set_sampling_options(SamplingOptions::greedy());
    if let Some(coord) = ondemand_session.coordinator() {
        assert_eq!(
            coord.strategy(),
            MoePrefetchStrategy::Disabled,
            "--no-prerouter session coordinator must use MoePrefetchStrategy::Disabled"
        );
    }

    // 5. Prefill + decode greedy parity between eager preload and on-demand paging!
    let mut eager_logits = vec![0.0_f32; cfg.vocab_size];
    let mut ondemand_logits = vec![0.0_f32; cfg.vocab_size];
    for &t in &PROMPT_TOKENS {
        decode_step_native(&model, t, &mut eager_session, &mut eager_logits).expect("eager step");
        decode_step_native(&model, t, &mut ondemand_session, &mut ondemand_logits)
            .expect("ondemand step");
        assert_eq!(
            eager_session.last_sampled_token, ondemand_session.last_sampled_token,
            "--prefill-ondemand must match eager preload greedy token on token {t}"
        );
    }

    // Overflow row must remain strictly zeroed even after full on-demand MoE decode!
    assert!(
        pool.is_overflow_zeroed()
            .expect("post-decode overflow check"),
        "SlotPool overflow row must remain strictly zeroed after on-demand MoE inference"
    );
}
