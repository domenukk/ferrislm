// verification-level: V5
//! V5 hardware-GPU parity verification for `L185.A`:
//! - Single-step `GraphRecorder::record_head` (`pending_residual: None`), pipelined
//!   `GraphRecorder::record_head_with_pending_residual` (`pending_residual: Some(...)`), and
//!   [`flm_engine::DecodeStateMachine`] GPU execution with **both** an active `lm_head_lora`
//!   (`GraphWeights::upload_lora_overlay`) **and** non-vacuous Gemma-4
//!   `final_logit_softcap: Some(softcap)` against CPU [`flm_model::Model::project_final_head`].
//! - Hot-swapping / rebinding a live [`flm_engine::SessionState`] to a second `lm_head_lora`
//!   overlay via `SessionState::rebind_gpu_weights_if_needed`, updating GPU softcapped logits
//!   and cleanly invalidating `DecodeReplayCache`.
#![forbid(unsafe_code)]
#![cfg(test)]

use std::{
    error::Error,
    sync::{Arc, OnceLock},
};

use flm_engine::{
    DecodeStateMachine, DecodeStep, SessionState,
    decode::replay::{
        decode_replay_invalidations_total, dispatches_recorded_last_step,
        reset_decode_replay_cache, reset_decode_replay_invalidations_total,
        set_decode_replay_enabled,
    },
    decode_step, prefill,
    sampling::SamplingOptions,
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::{
    ModelConfig,
    model::{
        AttentionModule, ForwardParams, Gemma4LayerExt, Gemma4ModelExt, GraphWeights, Model,
        ScratchRegionPool,
    },
    modules::{lora::LoraDelta, norm::RmsNorm},
};
use flm_ops::{CpuDevice, registry::KernelRegistry};
use flm_testkit::{
    gpu::{DEVICE_NAME_VULKAN, require_gpu_env, serial_guard, warn_gpu_skip},
    tolerance::assert_rel_l2,
};
use gpu_compute::{BackendKind, CommandStream, ComputeDevice, TypedBuffer};

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

const SYNTHETIC_CONFIG_JSON: &str = r#"{
  "architectures": ["Qwen2ForCausalLM"],
  "bos_token_id": 253,
  "eos_token_id": 255,
  "head_dim": 64,
  "hidden_act": "silu",
  "hidden_size": 64,
  "intermediate_size": 128,
  "max_position_embeddings": 128,
  "model_type": "qwen2",
  "num_attention_heads": 1,
  "num_hidden_layers": 2,
  "num_key_value_heads": 1,
  "pad_token_id": 254,
  "quantization": { "bits": 4, "group_size": 64, "mode": "affine" },
  "rms_norm_eps": 1e-5,
  "rope_theta": 10000.0,
  "tie_word_embeddings": false,
  "use_qkv_bias": false,
  "vocab_size": 256
}"#;

const MODEL_SEED: u64 = 0x185A_C0DE_50F7_CA91;
const TEST_SOFTCAP: f32 = 12.0;
const GEMMA4_EMBED_SCALE: f32 = 8.0;
const LORA_RANK: usize = 4;
const Q_LORA_SCALE: f32 = 1.25;
const HEAD_LORA_SCALE_1: f32 = 4.0;
const HEAD_LORA_SCALE_2: f32 = 4.25;
const TARGET_Q_PROJ: &str = "model.layers.0.self_attn.q_proj";
const TARGET_LM_HEAD: &str = "lm_head";

const BOOST_TOK_LORA1: usize = 42;
const SUPPRESS_TOK_LORA1: usize = 43;
const MID_POS_TOK_LORA1: usize = 96;
const MID_NEG_TOK_LORA1: usize = 97;
const BOOST_TOK_LORA2: usize = 173;
const SUPPRESS_TOK_LORA2: usize = 174;
const MID_POS_TOK_LORA2: usize = 205;
const MID_NEG_TOK_LORA2: usize = 206;

const PROMPT_TOKENS: [u32; 3] = [11, 29, 57];
const DECODE_TOKEN_1: u32 = 73;
const DECODE_TOKEN_2: u32 = 89;
const DECODE_TOKEN_3: u32 = 104;
const DECODE_TOKEN_4: u32 = 118;
const STANDALONE_TOKEN: u32 = 37;
const TEST_MAX_SEQ_LEN: usize = 32;
const MIN_ARENA_WORDS: usize = 4096;

const REL_L2_TOL: f64 = 2e-3;
const MAX_ABS_DIFF_TOL: f32 = 5e-3;
const SOFTCAP_BOUND_EPS: f32 = 1e-5;
const MIN_PRESOFTCAP_EXCEED_FACTOR: f32 = 2.0;
const MIN_SOFTCAP_EFFECT_DELTA: f32 = 18.0;
const MIN_LORA_EFFECT_DELTA: f32 = 8.0;

const Q_A_EVEN: f32 = 0.25;
const Q_A_ODD: f32 = -0.20;
const Q_B_MOD3_POS: f32 = 0.30;
const Q_B_MOD3_NEG: f32 = -0.15;
const HEAD_A_BASE: f32 = 3.0;
const HEAD_B_STRONG_MAG: f32 = 4.5;
const SECONDARY_LANE_GAIN: f32 = 0.75;
const HEAD_B_MID_MAG: f32 = 0.12;
const HEAD_B_SUBTLE_MAG: f32 = 0.05;
const UNIFORM_H_IN_VAL: f32 = 1.5;

const ERR_NO_LOADER: &str = "could not load the Vulkan loader";
const ERR_NO_DEVICE: &str = "no Vulkan physical device is available";
const ERR_INCOMPATIBLE_DRIVER: &str = "ERROR_INCOMPATIBLE_DRIVER";
const ERR_FEATURE_DISABLED: &str = "Vulkan feature is not enabled";

#[derive(Clone, Copy)]
struct AdapterOverlaySpec {
    head_scale: f32,
    phase: usize,
    boost_tok: usize,
    suppress_tok: usize,
    mid_pos_tok: usize,
    mid_neg_tok: usize,
}

const OVERLAY_SPEC_1: AdapterOverlaySpec = AdapterOverlaySpec {
    head_scale: HEAD_LORA_SCALE_1,
    phase: 0,
    boost_tok: BOOST_TOK_LORA1,
    suppress_tok: SUPPRESS_TOK_LORA1,
    mid_pos_tok: MID_POS_TOK_LORA1,
    mid_neg_tok: MID_NEG_TOK_LORA1,
};

const OVERLAY_SPEC_2: AdapterOverlaySpec = AdapterOverlaySpec {
    head_scale: HEAD_LORA_SCALE_2,
    phase: 1,
    boost_tok: BOOST_TOK_LORA2,
    suppress_tok: SUPPRESS_TOK_LORA2,
    mid_pos_tok: MID_POS_TOK_LORA2,
    mid_neg_tok: MID_NEG_TOK_LORA2,
};

fn is_vulkan_loader_or_icd_absent(reason: &str) -> bool {
    reason.contains(ERR_NO_LOADER)
        || reason.contains(ERR_NO_DEVICE)
        || reason.contains(ERR_INCOMPATIBLE_DRIVER)
        || reason.contains(ERR_FEATURE_DISABLED)
}

fn acquire_vulkan_device() -> Option<Arc<dyn ComputeDevice>> {
    match flm_engine::device::select_compute_device(flm_engine::device::DevicePreference::Vulkan) {
        Ok(dev) => {
            assert_eq!(
                dev.backend_kind(),
                BackendKind::Vulkan,
                "expected Vulkan compute backend, got {:?}",
                dev.backend_kind()
            );
            assert!(
                !dev.as_any().is::<CpuDevice>(),
                "Vulkan selection must not fall back to CpuDevice"
            );
            Some(dev)
        }
        Err(err) => {
            let reason = err.to_string();
            assert!(
                !require_gpu_env() && is_vulkan_loader_or_icd_absent(&reason),
                "Vulkan compute device required (FLM_REQUIRE_GPU={}) failed: {reason}",
                require_gpu_env()
            );
            warn_gpu_skip(DEVICE_NAME_VULKAN, &reason);
            None
        }
    }
}

fn build_gemma4_ext(hidden_size: usize, num_layers: usize, softcap: Option<f32>) -> Gemma4ModelExt {
    let layers = (0..num_layers)
        .map(|_idx| Gemma4LayerExt {
            pre_feedforward_layernorm: RmsNorm::unity(hidden_size),
            post_feedforward_layernorm: RmsNorm::unity(hidden_size),
            kv_shared_from: None,
            per_layer_input_gate: None,
            per_layer_projection: None,
            post_per_layer_input_norm: None,
            layer_scalar: None,
        })
        .collect();
    Gemma4ModelExt {
        embed_scale: GEMMA4_EMBED_SCALE,
        final_logit_softcap: softcap,
        per_layer_embed: None,
        layers,
    }
}

fn apply_adapter_overlay(model: &mut Model, spec: AdapterOverlaySpec) -> flm_common::Result<()> {
    let d = model.config.hidden_size;
    let v = model.config.vocab_size;

    let q_a: Vec<f32> = (0..(LORA_RANK * d))
        .map(|i| {
            if (i + spec.phase).is_multiple_of(2) {
                Q_A_EVEN
            } else {
                Q_A_ODD
            }
        })
        .collect();
    let q_b: Vec<f32> = (0..(d * LORA_RANK))
        .map(|i| {
            if (i + spec.phase).is_multiple_of(3) {
                Q_B_MOD3_POS
            } else {
                Q_B_MOD3_NEG
            }
        })
        .collect();
    if let AttentionModule::Gqa(ref mut gqa) = model.layers[0].attention {
        gqa.q_lora = Some(LoraDelta::new_with_scale(
            TARGET_Q_PROJ,
            d,
            d,
            Q_LORA_SCALE,
            q_a,
            q_b,
        )?);
    }

    let mut head_a = Vec::with_capacity(LORA_RANK * d);
    for r in 0..LORA_RANK {
        let block = (d >> r).max(1);
        for col in 0..d {
            let sign = if (col.div_euclid(block) + spec.phase).is_multiple_of(2) {
                1.0_f32
            } else {
                -1.0_f32
            };
            head_a.push(sign * HEAD_A_BASE);
        }
    }

    let mut head_b = vec![0.0_f32; v * LORA_RANK];
    for tok in 0..v {
        if tok == spec.boost_tok {
            head_b[tok * LORA_RANK] = HEAD_B_STRONG_MAG;
        } else if tok == spec.suppress_tok {
            head_b[tok * LORA_RANK] = -HEAD_B_STRONG_MAG;
        } else if tok >= spec.boost_tok + 2 && tok < spec.boost_tok + 2 * LORA_RANK {
            let lane = (tok - spec.boost_tok).div_euclid(2);
            let sign = if (tok - spec.boost_tok).is_multiple_of(2) {
                1.0_f32
            } else {
                -1.0_f32
            };
            head_b[tok * LORA_RANK + lane] = sign * (HEAD_B_STRONG_MAG * SECONDARY_LANE_GAIN);
        } else if tok == spec.mid_pos_tok {
            head_b[tok * LORA_RANK] = HEAD_B_MID_MAG;
        } else if tok == spec.mid_neg_tok {
            head_b[tok * LORA_RANK] = -HEAD_B_MID_MAG;
        } else {
            let lane = (tok + spec.phase) % LORA_RANK;
            let sign = if (tok + spec.phase).is_multiple_of(2) {
                1.0_f32
            } else {
                -1.0_f32
            };
            head_b[tok * LORA_RANK + lane] = sign * HEAD_B_SUBTLE_MAG;
        }
    }
    model.lm_head_lora = Some(LoraDelta::new_with_scale(
        TARGET_LM_HEAD,
        d,
        v,
        spec.head_scale,
        head_a,
        head_b,
    )?);
    Ok(())
}

fn clone_with_lora_overlay(
    base: &Model,
    base_gw: &Arc<GraphWeights>,
    spec: AdapterOverlaySpec,
) -> flm_common::Result<(Model, Arc<GraphWeights>)> {
    let mut overlay_model = base.rebind_context(Arc::clone(&base.context));
    overlay_model.cached_kernels = Arc::clone(&base.cached_kernels);
    overlay_model.lora_base_graph_weights = Some(Arc::downgrade(&base.cached_graph_weights));
    apply_adapter_overlay(&mut overlay_model, spec)?;
    let overlay_gw = Arc::new(GraphWeights::upload_lora_overlay(base_gw, &overlay_model)?);
    overlay_model.cached_graph_weights = Arc::new(OnceLock::from(Arc::clone(&overlay_gw)));
    Ok((overlay_model, overlay_gw))
}

fn max_abs_diff(lhs: &[f32], rhs: &[f32]) -> f32 {
    lhs.iter()
        .zip(rhs.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max)
}

fn argmax_token(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(idx, _)| match u32::try_from(idx).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        })
}

fn assert_softcapped_parity(label: &str, gpu_logits: &[f32], cpu_logits: &[f32], softcap: f32) {
    assert_eq!(gpu_logits.len(), cpu_logits.len());
    for (idx, &val) in gpu_logits.iter().enumerate() {
        assert!(val.is_finite(), "{label}: non-finite GPU logit at {idx}");
        assert!(
            val >= -(softcap + SOFTCAP_BOUND_EPS) && val <= softcap + SOFTCAP_BOUND_EPS,
            "{label}: GPU logit[{idx}]={val} violated [-{softcap}, +{softcap}]"
        );
    }
    assert_rel_l2(gpu_logits, cpu_logits, REL_L2_TOL);
    let diff = max_abs_diff(gpu_logits, cpu_logits);
    assert!(
        diff <= MAX_ABS_DIFF_TOL,
        "{label}: GPU vs CPU project_final_head max_abs_diff={diff} > {MAX_ABS_DIFF_TOL}"
    );
}

fn drive_state_machine_gpu_step(
    model: &Model,
    token: u32,
    session: &mut SessionState,
    out_logits: &mut [f32],
) -> flm_common::Result<()> {
    session.model_state.decode_input_token = Some(token);
    let mut sm = DecodeStateMachine::new(model, token, session, out_logits)?;
    assert!(
        !sm.is_cpu_fallback,
        "DecodeStateMachine must execute on Vulkan GPU without CPU fallback"
    );
    while !sm.is_done() {
        match sm.step() {
            DecodeStep::Record(_) => sm.advance_record()?,
            DecodeStep::AwaitRouting(layer) => sm.wait_routing_sync(layer)?,
            DecodeStep::AwaitToken => sm.wait_token_sync()?,
            DecodeStep::Done(_) => break,
        }
    }
    Ok(())
}

#[test]
fn test_l185a_gemma4_record_head_and_state_machine_lora_softcap_parity_and_hotswap() -> TestResult {
    let _serial = serial_guard();
    let Some(gpu_dev) = acquire_vulkan_device() else {
        return Ok(());
    };
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let cfg = ModelConfig::from_json_str(SYNTHETIC_CONFIG_JSON)?;
    let d = cfg.hidden_size;
    let v = cfg.vocab_size;

    let gpu_base =
        build_seeded_random_model(Arc::clone(&gpu_dev), &cfg, MODEL_SEED).with_gemma4_ext(
            build_gemma4_ext(d, cfg.num_hidden_layers, Some(TEST_SOFTCAP)),
        );
    let base_gw = gpu_base.ensure_graph_weights()?;
    let (gpu_lora1, lora1_gw) = clone_with_lora_overlay(&gpu_base, &base_gw, OVERLAY_SPEC_1)?;
    let (gpu_lora2, lora2_gw) = clone_with_lora_overlay(&gpu_base, &base_gw, OVERLAY_SPEC_2)?;

    assert!(Arc::ptr_eq(&base_gw.lm_head().w_q, &lora1_gw.lm_head().w_q));
    assert!(Arc::ptr_eq(&base_gw.lm_head().w_q, &lora2_gw.lm_head().w_q));
    assert_eq!(
        lora1_gw.gemma4().and_then(|g| g.final_logit_softcap),
        Some(TEST_SOFTCAP)
    );

    let cpu_base =
        build_seeded_random_model(Arc::clone(&cpu_dev), &cfg, MODEL_SEED).with_gemma4_ext(
            build_gemma4_ext(d, cfg.num_hidden_layers, Some(TEST_SOFTCAP)),
        );
    let mut cpu_lora1 = cpu_base.rebind_context(Arc::clone(&cpu_dev));
    apply_adapter_overlay(&mut cpu_lora1, OVERLAY_SPEC_1)?;
    let mut cpu_lora2 = cpu_base.rebind_context(Arc::clone(&cpu_dev));
    apply_adapter_overlay(&mut cpu_lora2, OVERLAY_SPEC_2)?;

    let mut cpu_lora1_uncapped = cpu_lora1.rebind_context(Arc::clone(&cpu_dev));
    cpu_lora1_uncapped.gemma4_ext =
        Some(Arc::new(build_gemma4_ext(d, cfg.num_hidden_layers, None)));

    // 1. Standalone `GraphRecorder::record_head` (`pending_residual: None`) + Gate R non-vacuousness.
    let h_in = vec![UNIFORM_H_IN_VAL; d];
    let mut cpu_final_normed = vec![0.0_f32; d];
    cpu_lora1.norm.forward(&h_in, &mut cpu_final_normed);

    let mut cpu_head_logits = vec![0.0_f32; v];
    let mut cpu_uncapped_logits = vec![0.0_f32; v];
    let mut cpu_base_head_logits = vec![0.0_f32; v];
    cpu_lora1.project_final_head(&cpu_final_normed, &mut cpu_head_logits);
    cpu_lora1_uncapped.project_final_head(&cpu_final_normed, &mut cpu_uncapped_logits);
    cpu_base.project_final_head(&cpu_final_normed, &mut cpu_base_head_logits);

    let max_raw = cpu_uncapped_logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let min_raw = cpu_uncapped_logits
        .iter()
        .copied()
        .fold(f32::INFINITY, f32::min);
    assert!(
        max_raw > MIN_PRESOFTCAP_EXCEED_FACTOR * TEST_SOFTCAP
            && min_raw < -MIN_PRESOFTCAP_EXCEED_FACTOR * TEST_SOFTCAP,
        "pre-softcap logits must exceed +-{0}, got [{min_raw}, {max_raw}]",
        MIN_PRESOFTCAP_EXCEED_FACTOR * TEST_SOFTCAP
    );
    assert!(
        max_abs_diff(&cpu_head_logits, &cpu_uncapped_logits) > MIN_SOFTCAP_EFFECT_DELTA,
        "Gate R sensitivity: omitting final_logit_softcap must diverge by > {MIN_SOFTCAP_EFFECT_DELTA}"
    );
    assert!(
        max_abs_diff(&cpu_head_logits, &cpu_base_head_logits) > MIN_LORA_EFFECT_DELTA,
        "Gate R sensitivity: omitting lm_head_lora must diverge by > {MIN_LORA_EFFECT_DELTA}"
    );

    let kernels = KernelRegistry::new(Arc::clone(&gpu_dev))?;
    let h_buf = TypedBuffer::<f32>::storage_from(gpu_dev.as_ref(), &h_in)?;
    let arena = TypedBuffer::<u32>::storage(gpu_dev.as_ref(), MIN_ARENA_WORDS)?;
    let region_pool = ScratchRegionPool::new();
    let out_logits_buf = TypedBuffer::<f32>::storage(gpu_dev.as_ref(), v)?;
    let mut dummy_state = gpu_lora1.create_state();
    dummy_state.allocate_device(gpu_dev.as_ref(), TEST_MAX_SEQ_LEN)?;
    dummy_state.decode_input_token = Some(STANDALONE_TOKEN);

    let head_params = ForwardParams {
        region_pool: Some(&region_pool),
        kernels: &kernels,
        weights: &lora1_gw,
        state: &dummy_state,
        h_buf: &h_buf,
        arena: &arena,
        out_logits: &out_logits_buf,
        hidden_clip: None,
        clip_counter_buf: None,
        out_token_id: None,
        slot_pool: None,
        profiler: None,
        taps: None,
    };
    let mut head_cmd = CommandStream::recording(Arc::clone(&gpu_dev))?;
    gpu_lora1.record_head(&mut head_cmd, &head_params)?;
    head_cmd.submit_and_wait()?;
    let mut gpu_head_logits = vec![0.0_f32; v];
    out_logits_buf.read_into(&mut gpu_head_logits)?;
    assert_softcapped_parity(
        &format!("standalone record_head on {}", gpu_dev.name()),
        &gpu_head_logits,
        &cpu_head_logits,
        TEST_SOFTCAP,
    );
    assert_eq!(
        argmax_token(&gpu_head_logits),
        u32::try_from(BOOST_TOK_LORA1)?
    );

    // 2. `DecodeStateMachine` single-step GPU parity + `rebind_gpu_weights_if_needed` hot-swap to `lora2`.
    let mut gpu_sess = SessionState::for_model(&gpu_base);
    gpu_sess.set_cpu_logits_required(true);
    let init_gw = Arc::clone(&gpu_sess.ensure_gpu_state(&gpu_base)?.weights);
    assert!(Arc::ptr_eq(&init_gw, &base_gw));

    let mut gpu_prefill_logits = vec![0.0_f32; v];
    prefill(
        &gpu_base,
        &PROMPT_TOKENS,
        &mut gpu_sess,
        None,
        &mut gpu_prefill_logits,
    )?;

    let mut gpu_sm_logits_1 = vec![0.0_f32; v];
    drive_state_machine_gpu_step(
        &gpu_lora1,
        DECODE_TOKEN_1,
        &mut gpu_sess,
        &mut gpu_sm_logits_1,
    )?;
    let active_gw_1 = Arc::clone(&gpu_sess.gpu_state.as_ref().expect("gpu_state").weights);
    assert!(
        Arc::ptr_eq(&active_gw_1, &lora1_gw) && !Arc::ptr_eq(&active_gw_1, &base_gw),
        "DecodeStateMachine must rebind base -> lora1 overlay"
    );

    let mut gpu_sm_logits_2 = vec![0.0_f32; v];
    drive_state_machine_gpu_step(
        &gpu_lora2,
        DECODE_TOKEN_2,
        &mut gpu_sess,
        &mut gpu_sm_logits_2,
    )?;
    let active_gw_2 = Arc::clone(&gpu_sess.gpu_state.as_ref().expect("gpu_state").weights);
    assert!(
        Arc::ptr_eq(&active_gw_2, &lora2_gw) && !Arc::ptr_eq(&active_gw_1, &active_gw_2),
        "SessionState::rebind_gpu_weights_if_needed must rebind to second LoRA overlay"
    );

    let mut cpu_sess = SessionState::for_model(&cpu_base);
    let mut cpu_prefill_logits = vec![0.0_f32; v];
    let mut cpu_sm_logits_1 = vec![0.0_f32; v];
    let mut cpu_sm_logits_2 = vec![0.0_f32; v];
    flm_quant::q8_act::with_exact_f32_activations(|| -> flm_common::Result<()> {
        prefill(
            &cpu_base,
            &PROMPT_TOKENS,
            &mut cpu_sess,
            None,
            &mut cpu_prefill_logits,
        )?;
        decode_step(
            &cpu_lora1,
            DECODE_TOKEN_1,
            &mut cpu_sess,
            &mut cpu_sm_logits_1,
        )?;
        decode_step(
            &cpu_lora2,
            DECODE_TOKEN_2,
            &mut cpu_sess,
            &mut cpu_sm_logits_2,
        )?;
        Ok(())
    })?;

    assert_softcapped_parity(
        &format!("Gemma4 prefill base on {}", gpu_dev.name()),
        &gpu_prefill_logits,
        &cpu_prefill_logits,
        TEST_SOFTCAP,
    );
    assert_softcapped_parity(
        &format!("DecodeStateMachine lora1 on {}", gpu_dev.name()),
        &gpu_sm_logits_1,
        &cpu_sm_logits_1,
        TEST_SOFTCAP,
    );
    assert_softcapped_parity(
        &format!("DecodeStateMachine hot-swapped lora2 on {}", gpu_dev.name()),
        &gpu_sm_logits_2,
        &cpu_sm_logits_2,
        TEST_SOFTCAP,
    );
    assert!(
        max_abs_diff(&gpu_sm_logits_1, &gpu_sm_logits_2) > MIN_LORA_EFFECT_DELTA,
        "hot-swapping lora1 -> lora2 must measurably shift softcapped GPU logits"
    );
    Ok(())
}

#[test]
fn test_l185a_pending_residual_head_lora_softcap_and_decode_replay_invalidation() -> TestResult {
    let _serial = serial_guard();
    let Some(gpu_dev) = acquire_vulkan_device() else {
        return Ok(());
    };
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let cfg = ModelConfig::from_json_str(SYNTHETIC_CONFIG_JSON)?;
    let d = cfg.hidden_size;
    let v = cfg.vocab_size;

    // Upload base GraphWeights with `gemma4.final_logit_softcap = Some(TEST_SOFTCAP)`, then bind
    // onto pipelined dense models (`gemma4_ext = None`) so `record_forward` / `DecodeReplayCache`
    // fuse `pending_residual: Some(&prev_delta)` directly into `record_head_with_pending_residual`
    // together with `lm_head_lora` and `final_logit_softcap`.
    let gpu_softcap_carrier =
        build_seeded_random_model(Arc::clone(&gpu_dev), &cfg, MODEL_SEED).with_gemma4_ext(
            build_gemma4_ext(d, cfg.num_hidden_layers, Some(TEST_SOFTCAP)),
        );
    let base_gw = gpu_softcap_carrier.ensure_graph_weights()?;

    let mut gpu_pipe_base = gpu_softcap_carrier.rebind_context(Arc::clone(&gpu_dev));
    gpu_pipe_base.gemma4_ext = None;
    gpu_pipe_base.cached_graph_weights = Arc::new(OnceLock::from(Arc::clone(&base_gw)));

    let (gpu_pipe_lora1, pipe_gw1) =
        clone_with_lora_overlay(&gpu_pipe_base, &base_gw, OVERLAY_SPEC_1)?;
    let (gpu_pipe_lora2, pipe_gw2) =
        clone_with_lora_overlay(&gpu_pipe_base, &base_gw, OVERLAY_SPEC_2)?;

    let cpu_pipe_base = build_seeded_random_model(Arc::clone(&cpu_dev), &cfg, MODEL_SEED);
    let mut cpu_pipe_lora1 = cpu_pipe_base.rebind_context(Arc::clone(&cpu_dev));
    apply_adapter_overlay(&mut cpu_pipe_lora1, OVERLAY_SPEC_1)?;
    let mut cpu_pipe_lora2 = cpu_pipe_base.rebind_context(Arc::clone(&cpu_dev));
    apply_adapter_overlay(&mut cpu_pipe_lora2, OVERLAY_SPEC_2)?;

    let mut cpu_head_softcap_1 = cpu_pipe_lora1.rebind_context(Arc::clone(&cpu_dev));
    cpu_head_softcap_1.gemma4_ext = Some(Arc::new(build_gemma4_ext(
        d,
        cfg.num_hidden_layers,
        Some(TEST_SOFTCAP),
    )));
    let mut cpu_head_softcap_2 = cpu_pipe_lora2.rebind_context(Arc::clone(&cpu_dev));
    cpu_head_softcap_2.gemma4_ext = Some(Arc::new(build_gemma4_ext(
        d,
        cfg.num_hidden_layers,
        Some(TEST_SOFTCAP),
    )));

    // 1. Direct `record_forward` (`hidden_clip: None, taps: None`) exercises
    //    `record_head_with_pending_residual(self, Some(&prev_delta))` + `lm_head_lora` + softcap.
    let kernels = KernelRegistry::new(Arc::clone(&gpu_dev))?;
    let mut embed_tok = vec![0.0_f32; d];
    gpu_pipe_lora1
        .word_embeddings
        .dequant_row(STANDALONE_TOKEN as usize, &mut embed_tok);
    let h_buf = TypedBuffer::<f32>::storage_from(gpu_dev.as_ref(), &embed_tok)?;
    let arena = TypedBuffer::<u32>::storage(gpu_dev.as_ref(), MIN_ARENA_WORDS)?;
    let region_pool = ScratchRegionPool::new();
    let out_logits_buf = TypedBuffer::<f32>::storage(gpu_dev.as_ref(), v)?;
    let mut fwd_state = gpu_pipe_lora1.create_state();
    fwd_state.allocate_device(gpu_dev.as_ref(), TEST_MAX_SEQ_LEN)?;

    let fwd_params = ForwardParams {
        region_pool: Some(&region_pool),
        kernels: &kernels,
        weights: &pipe_gw1,
        state: &fwd_state,
        h_buf: &h_buf,
        arena: &arena,
        out_logits: &out_logits_buf,
        hidden_clip: None,
        clip_counter_buf: None,
        out_token_id: None,
        slot_pool: None,
        profiler: None,
        taps: None,
    };
    let mut fwd_cmd = CommandStream::recording(Arc::clone(&gpu_dev))?;
    gpu_pipe_lora1.record_forward(&mut fwd_cmd, &fwd_params)?;
    fwd_cmd.submit_and_wait()?;
    let mut gpu_pending_logits = vec![0.0_f32; v];
    out_logits_buf.read_into(&mut gpu_pending_logits)?;

    let mut cpu_uncapped_fwd = vec![0.0_f32; v];
    let mut cpu_softcapped_fwd = vec![0.0_f32; v];
    flm_quant::q8_act::with_exact_f32_activations(|| -> flm_common::Result<()> {
        let mut st = cpu_pipe_lora1.create_state();
        cpu_pipe_lora1.forward(&[STANDALONE_TOKEN], &mut st, &mut cpu_uncapped_fwd)?;
        let mut final_normed = vec![0.0_f32; d];
        cpu_pipe_lora1
            .norm
            .forward(&st.last_hidden[..d], &mut final_normed);
        cpu_head_softcap_1.project_final_head(&final_normed, &mut cpu_softcapped_fwd);
        Ok(())
    })?;
    assert!(
        max_abs_diff(&cpu_uncapped_fwd, &cpu_softcapped_fwd) > MIN_SOFTCAP_EFFECT_DELTA,
        "pending-residual forward must produce pre-softcap logits well beyond softcap"
    );
    assert_softcapped_parity(
        &format!(
            "pending-residual record_head_with_pending_residual on {}",
            gpu_dev.name()
        ),
        &gpu_pending_logits,
        &cpu_softcapped_fwd,
        TEST_SOFTCAP,
    );

    // 2. Vulkan `DecodeReplayCache` capture -> 0-dispatch replay -> hot-swap invalidation -> softcap+LoRA rebind parity.
    let gpu_replay_base = build_seeded_random_model(Arc::clone(&gpu_dev), &cfg, MODEL_SEED);
    let replay_base_gw = gpu_replay_base.ensure_graph_weights()?;
    let (gpu_replay_lora1, replay_gw1) =
        clone_with_lora_overlay(&gpu_replay_base, &replay_base_gw, OVERLAY_SPEC_1)?;

    set_decode_replay_enabled(true);
    reset_decode_replay_cache();
    reset_decode_replay_invalidations_total();

    let mut gpu_sess = SessionState::for_model(&gpu_replay_base);
    let _init_gw = gpu_sess.ensure_gpu_state(&gpu_replay_base)?;
    let mut gpu_logits = vec![0.0_f32; v];
    prefill(
        &gpu_replay_lora1,
        &PROMPT_TOKENS,
        &mut gpu_sess,
        None,
        &mut gpu_logits,
    )?;
    assert!(Arc::ptr_eq(
        &gpu_sess.gpu_state.as_ref().expect("gpu").weights,
        &replay_gw1
    ));

    gpu_sess.set_cpu_logits_required(false);
    gpu_sess.set_sampling_options(SamplingOptions::greedy());
    decode_step(
        &gpu_replay_lora1,
        DECODE_TOKEN_1,
        &mut gpu_sess,
        &mut gpu_logits,
    )?;
    assert!(
        dispatches_recorded_last_step() > 0,
        "first LoRA decode step must record and cache Vulkan replay command buffer"
    );
    decode_step(
        &gpu_replay_lora1,
        DECODE_TOKEN_2,
        &mut gpu_sess,
        &mut gpu_logits,
    )?;
    assert_eq!(
        dispatches_recorded_last_step(),
        0,
        "second LoRA decode step must replay with 0 host dispatches"
    );

    let inv_before = decode_replay_invalidations_total();
    decode_step(
        &gpu_pipe_lora2,
        DECODE_TOKEN_3,
        &mut gpu_sess,
        &mut gpu_logits,
    )?;
    assert_eq!(
        decode_replay_invalidations_total(),
        inv_before + 1,
        "hot-swapping replay_lora1 -> softcap+lora2 via rebind_gpu_weights_if_needed must invalidate DecodeReplayCache once"
    );
    assert!(Arc::ptr_eq(
        &gpu_sess.gpu_state.as_ref().expect("gpu").weights,
        &pipe_gw2
    ));

    gpu_sess.set_cpu_logits_required(true);
    let mut gpu_rebound_logits = vec![0.0_f32; v];
    decode_step(
        &gpu_pipe_lora2,
        DECODE_TOKEN_4,
        &mut gpu_sess,
        &mut gpu_rebound_logits,
    )?;

    let mut cpu_rebound_logits = vec![0.0_f32; v];
    flm_quant::q8_act::with_exact_f32_activations(|| -> flm_common::Result<()> {
        let mut cpu_sess = SessionState::for_model(&cpu_pipe_base);
        let mut scratch = vec![0.0_f32; v];
        prefill(
            &cpu_pipe_lora1,
            &PROMPT_TOKENS,
            &mut cpu_sess,
            None,
            &mut scratch,
        )?;
        decode_step(&cpu_pipe_lora1, DECODE_TOKEN_1, &mut cpu_sess, &mut scratch)?;
        decode_step(&cpu_pipe_lora1, DECODE_TOKEN_2, &mut cpu_sess, &mut scratch)?;
        decode_step(&cpu_pipe_lora2, DECODE_TOKEN_3, &mut cpu_sess, &mut scratch)?;
        decode_step(&cpu_pipe_lora2, DECODE_TOKEN_4, &mut cpu_sess, &mut scratch)?;
        let mut final_normed = vec![0.0_f32; d];
        cpu_pipe_lora2
            .norm
            .forward(&cpu_sess.model_state.last_hidden[..d], &mut final_normed);
        cpu_head_softcap_2.project_final_head(&final_normed, &mut cpu_rebound_logits);
        Ok(())
    })?;

    assert_softcapped_parity(
        &format!(
            "rebound lora2 post-replay-invalidation on {}",
            gpu_dev.name()
        ),
        &gpu_rebound_logits,
        &cpu_rebound_logits,
        TEST_SOFTCAP,
    );
    Ok(())
}
