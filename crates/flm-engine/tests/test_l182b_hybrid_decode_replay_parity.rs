// verification-level: V5
//! Hybrid `KDA + MLA-Q4 + MoE` `DecodeReplayCache` end-to-end GPU & CPU parity test (`L182.B`).
//!
//! Exercises a compact 2-layer `BailingMoeV3` hybrid topology:
//! - Layer 0: `KDA` recurrent linear attention + routed `MoE` (`4` experts + shared expert)
//! - Layer 1: `MLA-Q4` (`is_standard_dims()`, 4-bit quantized `kv_b_proj`) + routed `MoE`
//!
//! Runs across `seq_len = 1..=260` (crossing `64`/`128`/`256` KV page, capacity growth, and dynamic
//! Split-K MLA boundaries), asserting:
//! 1. `DecodeReplayCache` activates (`replay_hits > 0`, including `0` host dispatches both below
//!    and above the `seq_len = 256` Split-K crossover),
//! 2. Tight logit & greedy-token parity against non-replay GPU decode (`DecodeReplayCache` disabled)
//!    across every step `1..=260`,
//! 3. Exact `f32`-activation CPU reference step parity (`execute_cpu_decode`) across initial steps
//!    (`1..=4`) and every boundary window (`64..=65`, `128..=129`, `255..=260`).
#![cfg(all(test, feature = "vulkan", not(target_arch = "wasm32")))]
#![forbid(unsafe_code)]

use std::{
    collections::BTreeSet,
    fmt::Display,
    sync::{Arc, Mutex, PoisonError},
};

use flm_common::{Error, Result};
use flm_engine::{
    SessionState,
    decode::{
        cpu::execute_cpu_decode,
        decode_step, dispatches_recorded_last_step,
        replay::{
            DecodeReplayCache, reset_decode_replay_cache, reset_decode_replay_invalidations_total,
            set_decode_replay_enabled, set_session_active_adapter,
        },
        submissions_last_step,
    },
    sample_greedy,
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::{
    ModelConfig, QUANT_GROUP_SIZE,
    model::{AttentionModule, MlpModule, Model},
};
use flm_testkit::{
    gpu::require_gpu_env,
    tolerance::{TOL_MLX_FORWARD_LOGITS, max_abs_diff, rel_l2},
};
use gpu_compute::{ComputeDevice, vulkan::Context};

static HYBRID_REPLAY_LOCK: Mutex<()> = Mutex::new(());

const SEED_HYBRID_REPLAY_MODEL: u64 = 0x182B_4DA0_4EAE;
const TOTAL_SEQ_STEPS: usize = 260;
const VOCAB_SIZE: u32 = 128;
const TOKEN_STRIDE_PRIME: u32 = 37;
const TOKEN_OFFSET_PRIME: u32 = 11;

const MIN_REQUIRED_REPLAY_HITS: usize = 240;
const SPLITK_CROSSOVER_SEQ_LEN: usize = 256;
const REPLAY_VS_EAGER_MAX_DIFF_TOL: f32 = 1.0e-5;
const NEAR_TIE_LOGIT_DIFF: f32 = 0.05;
const MIN_DISTINCT_GREEDY_TOKENS: usize = 2;

const HYBRID_KDA_MLA_Q4_MOE_CONFIG_JSON: &str = r#"{
  "architectures": ["BailingMoeV3ForCausalLM"],
  "attention_dropout": 0.0,
  "embedding_dropout": 0.0,
  "eos_token_id": 999999,
  "first_k_dense_replace": 0,
  "gated_attention_proj_granularity_type": "head_wise",
  "group_norm_size": 1,
  "head_dim": 64,
  "hidden_act": "silu",
  "hidden_size": 128,
  "intermediate_size": 128,
  "kda_lower_bound": -5.0,
  "kda_safe_gate": true,
  "kv_lora_rank": 512,
  "layer_group_size": 2,
  "linear_silu": true,
  "max_position_embeddings": 320,
  "max_window_layers": 2,
  "moe_intermediate_size": 64,
  "moe_router_enable_expert_bias": true,
  "moe_shared_expert_intermediate_size": 64,
  "mtp_loss_scaling_factor": 0.0,
  "mtp_use_kda": false,
  "n_group": 2,
  "no_kda_lora": true,
  "norm_topk_prob": true,
  "num_attention_heads": 16,
  "num_experts": 4,
  "num_experts_per_tok": 2,
  "num_hidden_layers": 2,
  "num_key_value_heads": 16,
  "num_kv_heads_for_linear_attn": 0,
  "num_nextn_predict_layers": 0,
  "num_shared_experts": 1,
  "output_dropout": 0.0,
  "output_router_logits": false,
  "pad_token_id": 0,
  "partial_rotary_factor": 0.5,
  "q_lora_rank": 64,
  "qk_head_dim": 192,
  "qk_nope_head_dim": 128,
  "qk_rope_head_dim": 64,
  "rms_norm_eps": 1e-6,
  "rope_interleave": true,
  "rope_theta": 10000.0,
  "rotary_dim": 64,
  "routed_scaling_factor": 2.0,
  "router_dtype": "fp32",
  "scale_router_input": false,
  "score_function": "sigmoid",
  "scoring_func": "sigmoid",
  "seq_aux": true,
  "short_conv_kernel_size": 4,
  "tie_word_embeddings": false,
  "topk_group": 1,
  "topk_method": "noaux_tc",
  "up_proj_norm": false,
  "use_bias": false,
  "use_cache": false,
  "use_kda_lora": false,
  "use_mla_nope": false,
  "use_nGPT": false,
  "use_qk_norm": true,
  "use_qkv_bias": false,
  "v_head_dim": 128,
  "value_norm": false,
  "vocab_size": 128,
  "pregate_enabled": false,
  "quantization": {
    "group_size": 64,
    "bits": 4,
    "mode": "affine"
  }
}"#;

fn compute_err(err: impl Display) -> Error {
    Error::Compute(err.to_string())
}

fn acquire_vulkan_context() -> Result<Arc<dyn ComputeDevice>> {
    match Context::new() {
        Ok(vk) => Ok(Arc::new(vk)),
        Err(err) => {
            if require_gpu_env() {
                return Err(Error::Compute(format!(
                    "FLM_REQUIRE_GPU is set and Vulkan Context::new failed: {err}"
                )));
            }
            Err(compute_err(err))
        }
    }
}

fn deterministic_input_token(step_idx: usize) -> Result<u32> {
    let idx_u32 = u32::try_from(step_idx).map_err(compute_err)?;
    Ok(idx_u32
        .wrapping_mul(TOKEN_STRIDE_PRIME)
        .wrapping_add(TOKEN_OFFSET_PRIME)
        .rem_euclid(VOCAB_SIZE))
}

const fn should_verify_cpu_step(seq_len: usize) -> bool {
    seq_len <= 4
        || (seq_len >= 64 && seq_len <= 65)
        || (seq_len >= 128 && seq_len <= 129)
        || (seq_len >= 255 && seq_len <= 260)
}

fn assert_hybrid_kda_mla_q4_moe_topology(model: &Model, ctx: &dyn ComputeDevice) -> Result<()> {
    let [layer0, layer1] = model.layers.as_slice() else {
        return Err(compute_err("expected 2-layer hybrid model"));
    };

    if !matches!(layer0.attention, AttentionModule::Kda(_)) {
        return Err(compute_err("Layer 0 must be AttentionModule::Kda"));
    }
    match &layer0.mlp {
        MlpModule::Moe(moe) => {
            if moe.num_experts != 4 || moe.top_k != 2 {
                return Err(compute_err("Layer 0 MoE must have 4 experts and top_k=2"));
            }
        }
        MlpModule::Dense(_) => return Err(compute_err("Layer 0 must be routed MlpModule::Moe")),
    }

    match &layer1.attention {
        AttentionModule::Mla(mla) => {
            if !mla.is_standard_dims() {
                return Err(compute_err(
                    "Layer 1 MLA must satisfy is_standard_dims() for GPU MLA-Q4",
                ));
            }
            if mla.kv_b_proj.group_size != QUANT_GROUP_SIZE || mla.kv_b_proj.is_non_affine4() {
                return Err(compute_err("Layer 1 MLA kv_b_proj must be 4-bit group-64"));
            }
            let sg_size = ctx.caps().subgroup.subgroup_size;
            if (sg_size == 16 || sg_size == 32 || sg_size == 64)
                && !flm_ops::kernels::mla::device_supports_mla_q4(ctx.caps())
            {
                return Err(compute_err(
                    "Hardware subgroup-16/32/64 Vulkan device must activate MLA-Q4 shaders",
                ));
            }
        }
        _ => return Err(compute_err("Layer 1 must be AttentionModule::Mla")),
    }
    match &layer1.mlp {
        MlpModule::Moe(moe) => {
            if moe.num_experts != 4 || moe.top_k != 2 {
                return Err(compute_err("Layer 1 MoE must have 4 experts and top_k=2"));
            }
        }
        MlpModule::Dense(_) => return Err(compute_err("Layer 1 must be routed MlpModule::Moe")),
    }
    Ok(())
}

#[test]
fn test_l182b_hybrid_kda_mla_q4_moe_decode_replay_1_to_260_parity() -> Result<()> {
    let guard = HYBRID_REPLAY_LOCK
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    set_session_active_adapter(None);
    reset_decode_replay_cache();
    reset_decode_replay_invalidations_total();

    let ctx = acquire_vulkan_context()?;
    let config = ModelConfig::from_json_str(HYBRID_KDA_MLA_Q4_MOE_CONFIG_JSON)?;
    let model = build_seeded_random_model(Arc::clone(&ctx), &config, SEED_HYBRID_REPLAY_MODEL);
    assert_hybrid_kda_mla_q4_moe_topology(&model, ctx.as_ref())?;

    let mut input_tokens = Vec::with_capacity(TOTAL_SEQ_STEPS);
    for step_idx in 0..TOTAL_SEQ_STEPS {
        input_tokens.push(deterministic_input_token(step_idx)?);
    }

    // 1. Run non-replay GPU decode (`DecodeReplayCache` disabled) across seq_len = 1..=260,
    //    capturing exact CPU reference step outputs at start and 64/128/256/260 boundaries.
    DecodeReplayCache::set_enabled(false);
    assert!(!DecodeReplayCache::is_enabled());
    let mut state_eager = SessionState::for_model(&model);
    let mut eager_logits = Vec::with_capacity(TOTAL_SEQ_STEPS);
    let mut cpu_boundary_logits: Vec<(usize, Vec<f32>)> = Vec::with_capacity(14);

    for (step_idx, &tok) in input_tokens.iter().enumerate() {
        let seq_len = step_idx + 1;
        if should_verify_cpu_step(seq_len) {
            let mut cpu_snap = state_eager.try_snapshot_mut()?;
            let mut cpu_out = vec![0.0_f32; model.config.vocab_size];
            flm_quant::q8_act::with_exact_f32_activations(|| {
                execute_cpu_decode(&model, tok, &mut cpu_snap, &mut cpu_out)
            })?;
            cpu_boundary_logits.push((step_idx, cpu_out));
        }

        let mut logits = vec![0.0_f32; model.config.vocab_size];
        decode_step(&model, tok, &mut state_eager, &mut logits)?;
        assert!(logits.iter().all(|v| v.is_finite()));
        eager_logits.push(logits);
    }

    // 2. Run uninterrupted replay-enabled GPU decode (`DecodeReplayCache` active) across
    //    seq_len = 1..=260, crossing 64, 128, and 256 KV page / capacity / Split-K boundaries.
    DecodeReplayCache::set_enabled(true);
    assert!(DecodeReplayCache::is_enabled());
    reset_decode_replay_cache();
    reset_decode_replay_invalidations_total();

    let mut state_replay = SessionState::for_model(&model);
    let mut replay_logits = Vec::with_capacity(TOTAL_SEQ_STEPS);
    let mut recorded_dispatches_per_step = Vec::with_capacity(TOTAL_SEQ_STEPS);
    let mut replay_hits = 0_usize;
    let mut distinct_greedy = BTreeSet::new();

    for &tok in &input_tokens {
        let mut logits = vec![0.0_f32; model.config.vocab_size];
        decode_step(&model, tok, &mut state_replay, &mut logits)?;
        assert!(logits.iter().all(|v| v.is_finite()));
        assert_eq!(
            submissions_last_step(),
            1,
            "Hybrid KDA + MLA-Q4 + MoE decode must execute in a single GPU submission per token"
        );
        let rec = dispatches_recorded_last_step();
        if rec == 0 {
            replay_hits += 1;
        }
        recorded_dispatches_per_step.push(rec);
        distinct_greedy.insert(sample_greedy(&logits)?);
        replay_logits.push(logits);
    }

    assert!(
        recorded_dispatches_per_step[0] > 0,
        "Initial step (seq_len=1) must record secondary command buffer"
    );
    assert!(
        replay_hits >= MIN_REQUIRED_REPLAY_HITS,
        "DecodeReplayCache must achieve >= {MIN_REQUIRED_REPLAY_HITS} zero-dispatch replay hits across 1..=260, got {replay_hits} (trace: {recorded_dispatches_per_step:?})"
    );
    assert!(
        recorded_dispatches_per_step[SPLITK_CROSSOVER_SEQ_LEN + 1..TOTAL_SEQ_STEPS]
            .iter()
            .all(|&c| c == 0),
        "Steps after Split-K crossover (seq_len = 258..=260) must replay with 0 host dispatches, got {:?}",
        &recorded_dispatches_per_step[SPLITK_CROSSOVER_SEQ_LEN - 1..TOTAL_SEQ_STEPS]
    );
    assert!(
        distinct_greedy.len() >= MIN_DISTINCT_GREEDY_TOKENS,
        "260-step rollout must emit >= {MIN_DISTINCT_GREEDY_TOKENS} distinct greedy tokens, got {distinct_greedy:?}"
    );

    // 3. Assert GPU Replay vs GPU Eager parity across ALL 260 steps.
    for step_idx in 0..TOTAL_SEQ_STEPS {
        let seq_len = step_idx + 1;
        let got_replay = &replay_logits[step_idx];
        let got_eager = &eager_logits[step_idx];
        let gpu_diff = max_abs_diff(got_replay, got_eager);
        assert!(
            gpu_diff <= REPLAY_VS_EAGER_MAX_DIFF_TOL,
            "Replay vs non-replay GPU logits diverged at seq_len={seq_len}: max_abs_diff={gpu_diff:.3e}"
        );
        let replay_top = sample_greedy(got_replay)?;
        let eager_top = sample_greedy(got_eager)?;
        let replay_idx = usize::try_from(replay_top).expect("replay_top fits usize");
        let eager_idx = usize::try_from(eager_top).expect("eager_top fits usize");
        let top_gap = (got_eager[replay_idx] - got_eager[eager_idx]).abs();
        assert!(
            replay_top == eager_top || top_gap <= REPLAY_VS_EAGER_MAX_DIFF_TOL,
            "Replay vs non-replay greedy token mismatch at seq_len={seq_len}: replay={replay_top}, eager={eager_top}, gap={top_gap:.3e}"
        );
    }

    // 4. Assert GPU Replay vs exact f32 CPU reference parity across all 14 boundary checkpoints!
    assert_eq!(cpu_boundary_logits.len(), 14);
    for (step_idx, cpu_logits) in &cpu_boundary_logits {
        let seq_len = step_idx + 1;
        let got_replay = &replay_logits[*step_idx];
        let cpu_l2 = rel_l2(got_replay, cpu_logits);
        assert!(
            cpu_l2 <= TOL_MLX_FORWARD_LOGITS,
            "Hybrid GPU replay vs CPU reference rel_l2={cpu_l2:.4e} exceeded {TOL_MLX_FORWARD_LOGITS:.4e} at seq_len={seq_len}"
        );
        let replay_top = sample_greedy(got_replay)?;
        let cpu_top = sample_greedy(cpu_logits)?;
        let replay_idx = usize::try_from(replay_top).expect("replay_top fits usize");
        let cpu_idx = usize::try_from(cpu_top).expect("cpu_top fits usize");
        let margin = (cpu_logits[replay_idx] - cpu_logits[cpu_idx]).abs();
        assert!(
            replay_top == cpu_top || margin <= NEAR_TIE_LOGIT_DIFF,
            "Hybrid GPU replay vs CPU reference greedy mismatch at seq_len={seq_len}: gpu={replay_top}, cpu={cpu_top}, margin={margin:.4}"
        );
    }

    set_decode_replay_enabled(true);
    reset_decode_replay_cache();
    drop(guard);
    Ok(())
}
