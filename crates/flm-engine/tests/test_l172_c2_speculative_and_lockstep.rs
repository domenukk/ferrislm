// verification-level: V5
#![forbid(unsafe_code)]
//! `L172.C.2` integration & parity suite:
//! 1. Single-submission batched GPU speculative verification (`forward_batch_all_logits_gpu` +
//!    `SessionState::truncate_to` rolling back device `MLA`/`GQA` KV cursors and `KDA` `conv`/`ssm`
//!    recurrent buffers on partial draft rejection).
//! 2. True batched GPU multi-session lockstep decode (`LockstepExecution::BatchedGpuAllWeights`)
//!    sharing embeddings, attention/MLP projections, deduplicated `MoE` `gather_qmm_small_m` expert
//!    unions, and `lm_head` across heterogeneous per-slot positions.
#![cfg(test)]

use std::sync::Arc;

use flm_common::{
    AttentionKind, AttentionSpec, CfgIdx, GenerationConfig, GqaSpec, HeadCount, Result,
};
use flm_engine::{
    Engine, SamplingOptions, SessionState,
    decode::{
        HeterogeneousBranchSlot, LockstepExecution, PositionVectorMode,
        decode_step_heterogeneous_lockstep,
        replay::{set_decode_replay_enabled, submissions_last_step},
    },
    decode_step, prefill,
    speculative::{
        ModelGpuSpeculativeExt as _, SpeculativeMetrics, execute_speculative_round_with_probs,
        reset_speculative_batched_verify_calls, speculative_batched_verify_calls,
    },
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::{Model, ModelConfig};
use flm_testkit::{TinyModelSpec, tolerance::TOL_QMV_CPU_GPU_F32};
use flm_tokenizer::{BpeTokenizer, Tokenizer};
use gpu_compute::{ComputeDevice, vulkan::Context};

const SEED_HYBRID: u64 = 0x172C_2001_5EED;
const SEED_GQA: u64 = 0x172C_2002_5EED;
const NUM_HYBRID_LAYERS: usize = 4;
const NUM_GQA_LAYERS: usize = 2;
const GQA_HEADS: usize = 2;
const GQA_HEAD_DIM: usize = 32;
const PROMPT_SPEC: [u32; 6] = [3, 11, 19, 27, 5, 13];
const PROMPT_SLOT_0: [u32; 4] = [3, 14, 29, 7];
const PROMPT_SLOT_1: [u32; 7] = [5, 22, 11, 41, 9, 18, 33];
const PROMPT_SLOT_2: [u32; 10] = [2, 17, 8, 39, 12, 25, 4, 31, 19, 6];
const LOCKSTEP_STEPS: [[u32; 3]; 3] = [[15, 21, 37], [8, 44, 13], [29, 6, 52]];

fn vulkan_device() -> Arc<dyn ComputeDevice> {
    Arc::new(Context::new().expect("Vulkan Context::new must succeed on Lavapipe"))
}

fn build_seeded_hybrid_gpu_engine() -> Engine {
    let spec = TinyModelSpec {
        num_layers: NUM_HYBRID_LAYERS,
        ..TinyModelSpec::default()
    };
    let mut config =
        ModelConfig::from_json_str(&spec.config_json_string()).expect("parse TinyModelSpec");
    config.eos_token_id = flm_common::types::TokenId::new(999_999);
    let model = Arc::new(build_seeded_random_model(
        vulkan_device(),
        &config,
        SEED_HYBRID,
    ));
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());
    Engine::new(model, tokenizer, GenerationConfig::default()).expect("construct GPU engine")
}

fn build_seeded_gqa_dense_gpu_model() -> Model {
    let raw = TinyModelSpec::default().config_json_string();
    let base = ModelConfig::from_json_str(&raw).expect("parse tiny config");
    let mut spec = base.to_spec();
    spec.layers.truncate(NUM_GQA_LAYERS);
    spec.attn_cfgs = vec![AttentionSpec::Gqa(GqaSpec {
        q_heads: HeadCount::new(GQA_HEADS),
        kv_heads: HeadCount::new(GQA_HEADS),
        head_dim: GQA_HEAD_DIM,
        qkv_bias: false,
        qk_norm: None,
        sliding_window: None,
        logit_softcap: None,
        attn_output_gate: false,
        rope_mode: flm_common::GqaRopeMode::Rotary,
    })];
    for layer in &mut spec.layers {
        layer.attention = AttentionKind::Gqa;
        layer.attn_cfg = CfgIdx::new(0);
        layer.mlp = flm_common::MlpKind::Dense;
        layer.mlp_cfg = CfgIdx::new(0);
    }
    let config = ModelConfig::from_spec(&spec);
    build_seeded_random_model(vulkan_device(), &config, SEED_GQA)
}

fn argmax_token(logits: &[f32]) -> u32 {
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

fn max_abs_diff(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| f64::from((x - y).abs()))
        .fold(0.0, f64::max)
}

#[test]
fn test_l172_c2_single_submission_gpu_speculative_verify_and_kda_kv_rollback() -> Result<()> {
    let _guard = flm_testkit::gpu::serial_guard();
    set_decode_replay_enabled(false);
    let engine = build_seeded_hybrid_gpu_engine();
    let model = &engine.model;
    let vocab_size = model.config.vocab_size;
    let greedy = SamplingOptions {
        greedy: true,
        temperature: 0.0,
        ..SamplingOptions::default()
    };

    // 1. Verify `forward_batch_all_logits_gpu` executes K = 4 draft tokens in a SINGLE GPU submission.
    let mut probe_state = SessionState::for_model(model);
    let mut probe_logits = vec![0.0_f32; vocab_size];
    prefill(
        model,
        &PROMPT_SPEC,
        &mut probe_state,
        None,
        &mut probe_logits,
    )?;
    let start_pos = probe_state.step;
    let (batch_logits, snap_guard) =
        model.forward_batch_all_logits_gpu(&[4, 9, 15, 22], start_pos, &mut probe_state)?;
    assert_eq!(batch_logits.len(), 4 * vocab_size);
    assert_eq!(
        submissions_last_step(),
        1,
        "forward_batch_all_logits_gpu must submit all 4 draft tokens in a single GPU submission"
    );
    probe_state.truncate_to(start_pos + 2)?;
    snap_guard.finish();
    assert_eq!(probe_state.step, start_pos + 2);
    assert_eq!(probe_state.token_history.len(), start_pos + 2);

    // 2. Discover 2 genuinely accepted greedy tokens [d0, d1] from a clean session, then inject 2
    //    deliberately wrong tail drafts [wrong2, wrong3] so verification rejects at index 2.
    let mut ref_session = SessionState::for_model(model);
    let mut ref_logits = vec![0.0_f32; vocab_size];
    prefill(model, &PROMPT_SPEC, &mut ref_session, None, &mut ref_logits)?;
    let d0 = argmax_token(&ref_logits);

    let mut discover_state = ref_session.clone();
    let mut discover_logits = ref_logits.clone();
    decode_step(model, d0, &mut discover_state, &mut discover_logits)?;
    let d1 = argmax_token(&discover_logits);
    decode_step(model, d1, &mut discover_state, &mut discover_logits)?;
    let true_d2 = argmax_token(&discover_logits);
    let wrong2 = if true_d2 == 1 { 2 } else { 1 };
    let wrong3 = if true_d2 == 3 { 4 } else { 3 };

    // Run speculative round with clean accepted prefix `[d0, d1]` (0 rejections) vs polluted
    // `[d0, d1, wrong2, wrong3]` (2 rejections -> `truncate_to(prompt_len + 2)`).
    let mut clean_prefix_state = SessionState::for_model(model);
    let mut clean_prefix_logits = vec![0.0_f32; vocab_size];
    prefill(
        model,
        &PROMPT_SPEC,
        &mut clean_prefix_state,
        None,
        &mut clean_prefix_logits,
    )?;
    let mut clean_metrics = SpeculativeMetrics::default();
    let clean_round = execute_speculative_round_with_probs(
        model,
        &[d0, d1],
        &[Some(1.0), Some(1.0)],
        &mut clean_prefix_state,
        &mut clean_prefix_logits,
        &greedy,
        &mut clean_metrics,
    )?;
    assert_eq!(clean_round.drafts_accepted, 2);

    reset_speculative_batched_verify_calls();
    let mut rejected_state = SessionState::for_model(model);
    let mut rejected_logits = vec![0.0_f32; vocab_size];
    prefill(
        model,
        &PROMPT_SPEC,
        &mut rejected_state,
        None,
        &mut rejected_logits,
    )?;
    let mut rejected_metrics = SpeculativeMetrics::default();
    let rejected_round = execute_speculative_round_with_probs(
        model,
        &[d0, d1, wrong2, wrong3],
        &[Some(1.0), Some(1.0), Some(1.0), Some(1.0)],
        &mut rejected_state,
        &mut rejected_logits,
        &greedy,
        &mut rejected_metrics,
    )?;

    assert_eq!(speculative_batched_verify_calls(), 1);
    assert_eq!(rejected_round.drafts_accepted, 2);
    assert_eq!(rejected_round.tokens, clean_round.tokens);
    assert_eq!(rejected_state.step, PROMPT_SPEC.len() + 3);
    assert_eq!(
        rejected_state.token_history,
        clean_prefix_state.token_history
    );

    // Post-rollback logits after stepping `correction_or_bonus_tok` MUST be 0-ULP bit-identical to
    // stepping only the accepted prefix `[d0, d1]` + `correction_or_bonus_tok` (proving zero KV or KDA
    // state pollution from rejected `wrong2`, `wrong3`)!
    assert_eq!(
        rejected_logits, clean_prefix_logits,
        "Post-rejection GPU speculative logits must be bit-identical to clean accepted-prefix execution"
    );

    // Step one more token on both sessions to verify KDA recurrent + MLA KV state parity holds for
    // subsequent tokens too!
    let next_tok = argmax_token(&rejected_logits);
    decode_step(model, next_tok, &mut rejected_state, &mut rejected_logits)?;
    decode_step(
        model,
        next_tok,
        &mut clean_prefix_state,
        &mut clean_prefix_logits,
    )?;
    assert_eq!(
        rejected_logits, clean_prefix_logits,
        "Subsequent decode_step logits must remain bit-identical after KDA + MLA rollback"
    );

    set_decode_replay_enabled(true);
    Ok(())
}

fn verify_gpu_lockstep_parity_on_model(model: &Model) -> Result<()> {
    let vocab_size = model.config.vocab_size;
    let prompts: [&[u32]; 3] = [&PROMPT_SLOT_0, &PROMPT_SLOT_1, &PROMPT_SLOT_2];
    let mut lockstep_states = Vec::with_capacity(3);
    let mut serial_states = Vec::with_capacity(3);

    for p in prompts {
        let mut s_lock = SessionState::for_model(model);
        let mut s_ser = SessionState::for_model(model);
        let mut l_lock = vec![0.0_f32; vocab_size];
        let mut l_ser = vec![0.0_f32; vocab_size];
        prefill(model, p, &mut s_lock, None, &mut l_lock)?;
        prefill(model, p, &mut s_ser, None, &mut l_ser)?;
        assert!(!s_lock.force_cpu);
        lockstep_states.push(s_lock);
        serial_states.push(s_ser);
    }

    for step_tokens in LOCKSTEP_STEPS {
        let mut lockstep_logits = [
            vec![0.0_f32; vocab_size],
            vec![0.0_f32; vocab_size],
            vec![0.0_f32; vocab_size],
        ];
        let expected_positions: Vec<u32> = lockstep_states
            .iter()
            .map(|s| u32::try_from(s.step).expect("step fits u32"))
            .collect();

        let metrics = {
            let mut slots: Vec<HeterogeneousBranchSlot<'_>> = lockstep_states
                .iter_mut()
                .zip(lockstep_logits.iter_mut())
                .zip(step_tokens)
                .enumerate()
                .map(|(branch_idx, ((state, out_logits), token))| {
                    let pos = u32::try_from(state.step).expect("step fits u32");
                    HeterogeneousBranchSlot {
                        branch_idx,
                        token,
                        pos_offset: pos,
                        seq_len: pos,
                        state,
                        out_logits,
                    }
                })
                .collect();
            decode_step_heterogeneous_lockstep(
                model,
                &mut slots,
                PositionVectorMode::HeterogeneousVector,
            )?
        };

        assert_eq!(
            metrics.execution,
            LockstepExecution::BatchedGpuAllWeights,
            "GPU multi-session lockstep must dispatch LockstepExecution::BatchedGpuAllWeights"
        );
        assert_eq!(metrics.pos_offsets, expected_positions);
        assert_eq!(metrics.dense_weight_reads_per_layer, 1);
        assert_eq!(metrics.lm_head_weight_reads, 1);
        assert!(
            metrics.throughput_speedup_factor > 1.5,
            "Batched M=3 GPU lockstep weight-traffic speedup must exceed 1.5x, got {}",
            metrics.throughput_speedup_factor
        );

        for (slot_i, ((s_ser, got_logits), tok)) in serial_states
            .iter_mut()
            .zip(lockstep_logits.iter())
            .zip(step_tokens)
            .enumerate()
        {
            let mut want_logits = vec![0.0_f32; vocab_size];
            decode_step(model, tok, s_ser, &mut want_logits)?;
            let diff = max_abs_diff(got_logits, &want_logits);
            assert!(
                diff <= TOL_QMV_CPU_GPU_F32,
                "GPU lockstep slot {slot_i} logits drifted by {diff} from serial M=1 GPU decode"
            );
        }
    }
    Ok(())
}

#[test]
fn test_l172_c2_batched_gpu_lockstep_parity_hybrid_and_gqa() -> Result<()> {
    let _guard = flm_testkit::gpu::serial_guard();
    set_decode_replay_enabled(false);
    let hybrid_engine = build_seeded_hybrid_gpu_engine();
    verify_gpu_lockstep_parity_on_model(&hybrid_engine.model)?;

    let gqa_model = build_seeded_gqa_dense_gpu_model();
    verify_gpu_lockstep_parity_on_model(&gqa_model)?;
    set_decode_replay_enabled(true);
    Ok(())
}
