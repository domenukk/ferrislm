// verification-level: V5
#![forbid(unsafe_code)]
//! `L164.E.1` + `L164.E.2`: lockstep decode runs the real model with honest weight-traffic
//! metrics, and the automatic context shift at `max_position_embeddings` is surfaced as a
//! per-session event.
//!
//! Every fixture is a seeded random model (`build_seeded_random_model`): no zero weights.
#![cfg(test)]

use std::sync::Arc;

use flm_common::{AttentionKind, AttentionSpec, CfgIdx, GqaSpec, HeadCount};
use flm_engine::{
    SessionState,
    decode::{
        ContextShiftTrigger, HeterogeneousBranchSlot, LockstepDecodeMetrics, LockstepExecution,
        PositionVectorMode, decode_step_heterogeneous_lockstep, routed_experts_for_session_layer,
    },
    decode_step, prefill,
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::{Model, ModelConfig, modules::linear::QuantLinear};
use flm_ops::device::cpu::CpuDevice;
use flm_testkit::{TinyModelSpec, tolerance::TOL_QMV_CPU_GPU_F32};
use gpu_compute::ComputeDevice;

const SEED: u64 = 0x4C31_3634_4531;
const PROMPT_A: [u32; 6] = [3, 17, 42, 9, 101, 66];
const PROMPT_B: [u32; 9] = [5, 88, 13, 200, 7, 31, 150, 2, 77];
const NEXT_TOKENS: [[u32; 2]; 2] = [[11, 23], [97, 45]];
const BRANCHES: usize = 2;
/// Tokens dropped from a branch's history to make it disagree with its KV cache.
const HISTORY_DEFICIT: usize = 2;

const SHIFT_MAX_POSITIONS: usize = 32;
const SHIFT_LAYERS: usize = 2;
const SHIFT_GQA_HEADS: usize = 2;
const SHIFT_GQA_HEAD_DIM: usize = 32;
const SHIFT_PROMPT_TOKENS: usize = 24;
/// `max_position_embeddings / 8`, the attention sinks an automatic shift keeps.
const SHIFT_EXPECTED_KEEP: usize = SHIFT_MAX_POSITIONS.div_euclid(8);
/// Half of the tokens after the sinks, the span an automatic shift discards.
const SHIFT_EXPECTED_DISCARD: usize = (SHIFT_MAX_POSITIONS - SHIFT_EXPECTED_KEEP).div_euclid(2);
const SHIFT_PREFILL_CHUNK: usize = 12;

fn cpu_device() -> Arc<dyn ComputeDevice> {
    Arc::new(CpuDevice::new())
}

fn moe_model() -> Model {
    let config = ModelConfig::from_json_str(&TinyModelSpec::default().config_json_string())
        .expect("tiny MoE config");
    build_seeded_random_model(cpu_device(), &config, SEED)
}

fn prefilled(model: &Model, prompt: &[u32]) -> SessionState {
    let mut state = SessionState::for_model(model);
    state.force_cpu = true;
    let mut logits = vec![0.0_f32; model.config.vocab_size];
    prefill(model, prompt, &mut state, None, &mut logits).expect("CPU prefill");
    state
}

fn position(state: &SessionState) -> u32 {
    u32::try_from(state.step).expect("small position")
}

/// Run one lockstep step over `states` with `tokens`, writing each branch's logits.
fn lockstep(
    model: &Model,
    states: &mut [SessionState; BRANCHES],
    tokens: [u32; BRANCHES],
    logits: &mut [Vec<f32>; BRANCHES],
) -> flm_common::Result<LockstepDecodeMetrics> {
    let mut slots: Vec<HeterogeneousBranchSlot<'_>> = states
        .iter_mut()
        .zip(logits.iter_mut())
        .zip(tokens)
        .enumerate()
        .map(
            |(branch_idx, ((state, out_logits), token))| HeterogeneousBranchSlot {
                branch_idx,
                token,
                pos_offset: position(state),
                seq_len: position(state),
                state,
                out_logits,
            },
        )
        .collect();
    decode_step_heterogeneous_lockstep(model, &mut slots, PositionVectorMode::HeterogeneousVector)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| f64::from((x - y).abs()))
        .fold(0.0, f64::max)
}

/// Lockstep logits must match independent `decode_step`s on identical session copies.
fn assert_lockstep_matches_independent_decode(model: &Model) {
    let mut states = [prefilled(model, &PROMPT_A), prefilled(model, &PROMPT_B)];
    let mut reference = states.clone();
    let mut logits = [
        vec![0.0_f32; model.config.vocab_size],
        vec![0.0_f32; model.config.vocab_size],
    ];
    let mut reference_logits = logits.clone();
    for step_tokens in NEXT_TOKENS {
        lockstep(model, &mut states, step_tokens, &mut logits).expect("lockstep step");
        for ((state, out), token) in reference
            .iter_mut()
            .zip(reference_logits.iter_mut())
            .zip(step_tokens)
        {
            decode_step(model, token, state, out).expect("independent decode step");
        }
        for (branch, (got, want)) in logits.iter().zip(&reference_logits).enumerate() {
            assert!(
                want.iter().any(|&v| v != 0.0),
                "branch {branch}: reference logits must be non-trivial"
            );
            let diff = max_abs_diff(got, want);
            assert!(
                diff <= TOL_QMV_CPU_GPU_F32,
                "branch {branch}: lockstep logits drift {diff} from independent decode"
            );
        }
    }
}

#[test]
fn lockstep_logits_match_independent_decode_steps() {
    assert_lockstep_matches_independent_decode(&moe_model());
}

/// An all-zero packed embedding table used to trigger fabricated "context drive" logits and a
/// KDA-state perturbation (`L164.E.1`). Embeddings stay non-zero through the seeded biases.
#[test]
fn lockstep_zero_packed_embeddings_run_the_real_model() {
    let mut model = moe_model();
    let emb = &model.word_embeddings;
    model.word_embeddings = QuantLinear::new(
        emb.in_features,
        emb.out_features,
        emb.group_size,
        vec![0_u32; emb.w_q.as_slice().len()],
        emb.scales.as_slice().to_vec(),
        emb.biases.as_slice().to_vec(),
    );
    assert_lockstep_matches_independent_decode(&model);
}

#[test]
fn lockstep_metrics_account_real_weight_traffic() {
    let model = moe_model();
    let mut states = [prefilled(&model, &PROMPT_A), prefilled(&model, &PROMPT_B)];
    let positions = [position(&states[0]), position(&states[1])];
    let mut logits = [
        vec![0.0_f32; model.config.vocab_size],
        vec![0.0_f32; model.config.vocab_size],
    ];
    let metrics =
        lockstep(&model, &mut states, NEXT_TOKENS[0], &mut logits).expect("lockstep step");

    assert_eq!(metrics.active_branches_m, BRANCHES);
    assert_eq!(metrics.execution, LockstepExecution::SharedEmbeddingAndHead);
    assert_eq!(metrics.pos_offsets, positions.to_vec());
    assert_eq!(metrics.seq_lens, positions.to_vec());
    assert_eq!(metrics.dense_weight_reads_per_layer, BRANCHES);
    assert_eq!(metrics.lm_head_weight_reads, 1);

    let mut naive = Vec::new();
    let mut unique = Vec::new();
    for layer_idx in 0..model.layers.len() {
        let mut experts: Vec<u32> = states
            .iter()
            .flat_map(|state| routed_experts_for_session_layer(&model, state, layer_idx))
            .collect();
        naive.push(experts.len());
        experts.sort_unstable();
        experts.dedup();
        unique.push(experts.len());
    }
    assert_eq!(metrics.naive_routed_expert_slots_per_layer, naive);
    assert_eq!(metrics.unique_routed_experts_per_layer, unique);
    let selections: usize = naive.iter().sum();
    assert!(selections > 0, "the MoE layer must record real routing");

    let as_u64 = |v: usize| u64::try_from(v).expect("byte count fits u64");
    let non_routed: u64 = model
        .layers
        .iter()
        .map(|layer| as_u64(layer.non_routed_weight_bytes()))
        .sum();
    let lm_head = as_u64(model.lm_head.resident_weight_bytes());
    let bundle = as_u64(model.expert_bundle_bytes());
    assert_eq!(bundle, as_u64(model.spec().expert_bundle_bytes()));
    let routed = as_u64(selections) * bundle;
    let m = as_u64(BRANCHES);
    let expected_total = m * non_routed + lm_head + routed;
    let expected_separate = m * (non_routed + lm_head) + routed;
    assert_eq!(metrics.total_weight_bytes_read, expected_total);
    assert_eq!(metrics.separate_m1_total_weight_bytes, expected_separate);
    let top_k_bytes: u64 = model
        .layers
        .iter()
        .filter_map(|layer| match &layer.mlp {
            flm_model::MlpModule::Moe(moe) => Some(as_u64(moe.top_k) * bundle),
            flm_model::MlpModule::Dense(_) => None,
        })
        .sum();
    assert_eq!(
        metrics.single_branch_weight_bytes,
        non_routed + lm_head + top_k_bytes
    );
    let total_f = f64::from(u32::try_from(expected_total).expect("tiny model bytes fit u32"));
    let separate_f = f64::from(u32::try_from(expected_separate).expect("tiny model bytes fit u32"));
    assert!((metrics.throughput_speedup_factor - separate_f / total_f).abs() < f64::EPSILON);
}

/// A branch whose token history is shorter than its position is rejected, never padded with
/// copies of the next token (`L164.E.1`).
#[test]
fn lockstep_rejects_history_shorter_than_position() {
    let model = moe_model();
    let mut states = [prefilled(&model, &PROMPT_A), prefilled(&model, &PROMPT_B)];
    let short_len = states[1].token_history.len() - HISTORY_DEFICIT;
    states[1].token_history.truncate(short_len);
    let mut logits = [
        vec![0.0_f32; model.config.vocab_size],
        vec![0.0_f32; model.config.vocab_size],
    ];
    let result = lockstep(&model, &mut states, NEXT_TOKENS[0], &mut logits);
    assert!(
        matches!(&result, Err(flm_common::Error::InvalidShape(msg)) if msg.contains("token history")),
        "short token history must be rejected, got {result:?}"
    );
    assert_eq!(states[1].token_history.len(), short_len);
}

/// GQA-only model (shiftable KV) with a small position limit.
fn shiftable_model() -> Model {
    let raw = TinyModelSpec::default().config_json_string();
    let mut val: serde_json::Value = serde_json::from_str(&raw).expect("tiny config json");
    val["num_hidden_layers"] = serde_json::json!(SHIFT_LAYERS);
    val["num_experts"] = serde_json::json!(0);
    val["num_experts_per_tok"] = serde_json::json!(0);
    val["first_k_dense_replace"] = serde_json::json!(SHIFT_LAYERS);
    val["layer_group_size"] = serde_json::json!(1);
    val["max_position_embeddings"] = serde_json::json!(SHIFT_MAX_POSITIONS);
    let base = ModelConfig::from_json_str(&serde_json::to_string(&val).expect("serialize config"))
        .expect("parse tiny config");
    let mut spec = base.to_spec();
    spec.attn_cfgs = vec![AttentionSpec::Gqa(GqaSpec {
        q_heads: HeadCount::new(SHIFT_GQA_HEADS),
        kv_heads: HeadCount::new(SHIFT_GQA_HEADS),
        head_dim: SHIFT_GQA_HEAD_DIM,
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
    }
    let config = ModelConfig::from_spec(&spec);
    assert_eq!(config.max_position_embeddings, SHIFT_MAX_POSITIONS);
    build_seeded_random_model(cpu_device(), &config, SEED)
}

fn shift_prompt(len: usize) -> Vec<u32> {
    (1..=len)
        .map(|t| u32::try_from(t).expect("small token id"))
        .collect()
}

#[test]
fn decode_at_position_limit_records_a_context_shift_event() {
    let model = shiftable_model();
    let mut state = prefilled(&model, &shift_prompt(SHIFT_PROMPT_TOKENS));
    let mut logits = vec![0.0_f32; model.config.vocab_size];
    let mut token = 1_u32;
    while state.step < SHIFT_MAX_POSITIONS {
        decode_step(&model, token, &mut state, &mut logits).expect("decode below the limit");
        token += 1;
    }
    assert_eq!(state.context_shifts.pending().len(), 0);
    assert_eq!(state.context_shifts.total(), 0);

    decode_step(&model, token, &mut state, &mut logits).expect("decode at the limit");
    assert_eq!(state.model_state.decode_input_token, Some(token));
    assert_eq!(state.context_shifts.total(), 1);
    let events = state.take_context_shift_events();
    let [event] = events.as_slice() else {
        panic!("expected exactly one shift event, got {events:?}");
    };
    assert_eq!(event.trigger, ContextShiftTrigger::Decode);
    assert_eq!(event.step_before, SHIFT_MAX_POSITIONS);
    assert_eq!(event.max_position_embeddings, SHIFT_MAX_POSITIONS);
    assert_eq!(event.report.n_keep, SHIFT_EXPECTED_KEEP);
    assert_eq!(event.report.actual_discard, SHIFT_EXPECTED_DISCARD);
    let new_len = SHIFT_MAX_POSITIONS - SHIFT_EXPECTED_DISCARD;
    assert_eq!(event.report.new_seq_len, new_len);
    assert_eq!(state.step, new_len + 1);
    assert_eq!(state.take_context_shift_events().len(), 0);
    assert_eq!(state.context_shifts.total(), 1);
}

#[test]
fn prefill_past_position_limit_records_a_prefill_shift_event() {
    let model = shiftable_model();
    let mut state = prefilled(&model, &shift_prompt(SHIFT_PROMPT_TOKENS));
    let mut logits = vec![0.0_f32; model.config.vocab_size];
    prefill(
        &model,
        &shift_prompt(SHIFT_PREFILL_CHUNK),
        &mut state,
        None,
        &mut logits,
    )
    .expect("prefill past the limit");
    let events = state.take_context_shift_events();
    let [event] = events.as_slice() else {
        panic!("expected exactly one shift event, got {events:?}");
    };
    assert_eq!(event.trigger, ContextShiftTrigger::Prefill);
    assert_eq!(event.step_before, SHIFT_PROMPT_TOKENS);
    assert_eq!(event.report.n_keep, SHIFT_EXPECTED_KEEP);
}

/// The decode input token lives on each session, so interleaved sessions never observe each
/// other's token (`L164.E.2`).
#[test]
fn decode_input_token_is_per_session() {
    let model = moe_model();
    let mut a = prefilled(&model, &PROMPT_A);
    let mut b = prefilled(&model, &PROMPT_B);
    let mut logits = vec![0.0_f32; model.config.vocab_size];
    let [[token_a, token_b], _] = NEXT_TOKENS;
    decode_step(&model, token_a, &mut a, &mut logits).expect("decode session a");
    decode_step(&model, token_b, &mut b, &mut logits).expect("decode session b");
    assert_eq!(a.model_state.decode_input_token, Some(token_a));
    assert_eq!(b.model_state.decode_input_token, Some(token_b));
}
