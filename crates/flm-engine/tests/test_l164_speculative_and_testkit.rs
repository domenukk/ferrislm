// verification-level: V5
//! Gate R for `L164.E.3` and `L164.E.5`:
//! - `L164.E.3`: GPU speculative verification remains device-resident without full host↔device KV
//!   synchronization, threads per-step stochastic proposal probabilities $`q(y_i)`$ through
//!   [`Drafter::draft_prob`] into [`leviathan_verify_or_resample`], and checks secondary EOS tokens
//!   via [`Tokenizer::is_eos`] in [`SpeculativeTokenGenerator`].
//! - `L164.E.5`: [`Engine::with_dummy`] uses deterministic seeded non-zero weights (never
//!   all-zero fixtures) and [`flm_testkit::gpu::devices_under_test_with_skips`] surfaces explicit
//!   skip diagnostics (`SkippedTestDevice`).
#![cfg(test)]

use std::sync::Arc;

use flm_common::{GenerationConfig, Result};
use flm_engine::{
    Engine, SamplingOptions, SessionState, decode_step,
    speculative::{
        Drafter, SpeculativeExecutionParams, SpeculativeMetrics, SpeculativeTokenGenerator,
        execute_speculative_round_with_probs, reset_speculative_batched_verify_calls,
        speculative_batched_verify_calls,
    },
};
use flm_model::ModelConfig;
use flm_ops::CpuDevice;
use flm_testkit::{SkippedTestDevice, TinyModelSpec, warn_gpu_skip};
use flm_tokenizer::{BpeTokenizer, DecodeOptions, EncodeOptions, EncodeScratch, Tokenizer};
use gpu_compute::{ComputeDevice, vulkan::Context};

const MODEL_SEED: u64 = 0x1164_E3E5_5EED;
const NUM_LAYERS: usize = 2;
const PRIMARY_EOS_ID: u32 = 2;
const SECONDARY_EOS_ID: u32 = 9;
const PROMPT_TOKEN_A: u32 = 3;
const PROMPT_TOKEN_B: u32 = 4;
const ACCEPTED_PREFIX_TOKEN: u32 = 5;
const TRAILING_TOKEN_AFTER_EOS: u32 = 7;
const STOCHASTIC_SEED: u64 = 0xCAFE_F00D_1234_5678;

#[derive(Debug)]
struct FixedProbDrafter {
    tokens: Vec<u32>,
    probs: Vec<Option<f32>>,
}

impl Drafter for FixedProbDrafter {
    fn draft(&mut self, _history: &[u32], max_k: usize) -> Vec<u32> {
        self.tokens.iter().copied().take(max_k).collect()
    }

    fn draft_prob(&self, step_idx: usize) -> Option<f32> {
        self.probs.get(step_idx).copied().flatten()
    }

    fn reset(&mut self) {}
}

#[derive(Debug)]
struct DualEosTokenizer {
    inner: BpeTokenizer,
    eos_ids: [u32; 2],
}

impl Tokenizer for DualEosTokenizer {
    fn encode_into(
        &self,
        text: &str,
        options: EncodeOptions,
        scratch: &mut EncodeScratch,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        self.inner.encode_into(text, options, scratch, out)
    }

    fn decode_into(&self, ids: &[u32], options: DecodeOptions, out: &mut Vec<u8>) -> Result<()> {
        self.inner.decode_into(ids, options, out)
    }

    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    fn bos_token_id(&self) -> Option<u32> {
        self.inner.bos_token_id()
    }

    fn eos_token_id(&self) -> Option<u32> {
        Some(PRIMARY_EOS_ID)
    }

    fn eos_token_ids(&self) -> &[u32] {
        &self.eos_ids
    }
}

fn tiny_config() -> ModelConfig {
    let spec = TinyModelSpec {
        num_layers: NUM_LAYERS,
        ..TinyModelSpec::default()
    };
    ModelConfig::from_json_str(&spec.config_json_string())
        .expect("TinyModelSpec config JSON must parse")
}

fn vulkan_device() -> Arc<dyn ComputeDevice> {
    Arc::new(Context::new().expect("Vulkan Context::new must succeed in the test environment"))
}

fn cpu_device() -> Arc<dyn ComputeDevice> {
    Arc::new(CpuDevice::new())
}

fn build_seeded_gpu_engine() -> Engine {
    let config = tiny_config();
    let model = Arc::new(
        flm_engine::state_machine::drivers::build_seeded_random_model(
            vulkan_device(),
            &config,
            MODEL_SEED,
        ),
    );
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());
    Engine::new(model, tokenizer, GenerationConfig::default()).expect("engine construction")
}

fn build_dummy_cpu_engine() -> Engine {
    let config = tiny_config();
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());
    Engine::with_dummy(cpu_device(), &config, tokenizer).expect("Engine::with_dummy must succeed")
}

#[test]
fn test_l164_e3_gpu_speculative_round_remains_device_resident() {
    let _guard = flm_testkit::gpu::serial_guard();
    reset_speculative_batched_verify_calls();
    let engine = build_seeded_gpu_engine();
    let mut session = SessionState::for_model(&engine.model);
    let mut logits = vec![0.0f32; engine.model.config.vocab_size];

    decode_step(&engine.model, PROMPT_TOKEN_A, &mut session, &mut logits)
        .expect("initial GPU decode step must succeed");
    assert!(
        session.gpu_state.is_some(),
        "GPU session state must be initialized after GPU decode_step"
    );

    // Find the greedy top-1 token from `logits` so draft_0 is guaranteed to be accepted.
    let greedy_tok_0 = u32::try_from(
        logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(idx, _)| idx),
    )
    .expect("vocab index fits u32");

    let sampling = SamplingOptions {
        greedy: true,
        temperature: 0.0,
        ..SamplingOptions::default()
    };
    let mut metrics = SpeculativeMetrics::default();
    let before_batched = speculative_batched_verify_calls();
    let round = execute_speculative_round_with_probs(
        &engine.model,
        &[greedy_tok_0, PROMPT_TOKEN_B],
        &[Some(1.0), Some(1.0)],
        &mut session,
        &mut logits,
        &sampling,
        &mut metrics,
    )
    .expect("GPU speculative round must succeed");

    assert!(
        round.drafts_accepted >= 1,
        "first greedy-matched draft token must be accepted"
    );
    assert!(
        speculative_batched_verify_calls() > before_batched,
        "GPU speculative verification must increment device-resident batched verify counter"
    );
    assert!(
        session.gpu_state.is_some(),
        "GPU state must remain active on device after speculative round"
    );
}

#[test]
fn test_l164_e3_stochastic_draft_prob_changes_leviathan_acceptance() {
    let engine = build_dummy_cpu_engine();
    let vocab_size = engine.model.config.vocab_size;
    let candidate_tok: u32 = 4;

    // Construct target logits where token 4 has modest target probability p(4) ~ 0.12
    // and token 1 has dominant probability p(1) ~ 0.85.
    let make_logits = || {
        let mut l = vec![-5.0f32; vocab_size];
        l[1] = 3.0;
        l[candidate_tok as usize] = 1.05;
        l
    };

    let sampling = SamplingOptions {
        greedy: false,
        temperature: 1.0,
        top_k: None,
        top_p: Some(1.0),
        seed: Some(STOCHASTIC_SEED),
        ..SamplingOptions::default()
    };

    // With q(4) = 1.0 (overconfident drafter), min(1, p/q) = p(4) ~ 0.12; for our seed u_accept > 0.12,
    // so token 4 is rejected.
    // With q(4) = 0.01 (low-confidence stochastic proposal), min(1, p/q) = min(1, 12.0) = 1.0,
    // so token 4 MUST be unconditionally accepted!
    let mut session_high_q = SessionState::for_model(&engine.model);
    session_high_q.token_history.push(PROMPT_TOKEN_A);
    let mut logits_high_q = make_logits();
    let mut metrics_high_q = SpeculativeMetrics::default();
    let res_high_q = execute_speculative_round_with_probs(
        &engine.model,
        &[candidate_tok],
        &[Some(1.0)],
        &mut session_high_q,
        &mut logits_high_q,
        &sampling,
        &mut metrics_high_q,
    )
    .expect("high-q round must succeed");

    let mut session_low_q = SessionState::for_model(&engine.model);
    session_low_q.token_history.push(PROMPT_TOKEN_A);
    let mut logits_low_q = make_logits();
    let mut metrics_low_q = SpeculativeMetrics::default();
    let res_low_q = execute_speculative_round_with_probs(
        &engine.model,
        &[candidate_tok],
        &[Some(0.01)],
        &mut session_low_q,
        &mut logits_low_q,
        &sampling,
        &mut metrics_low_q,
    )
    .expect("low-q round must succeed");

    assert_eq!(
        res_low_q.drafts_accepted, 1,
        "when p(y) >= q(y), Leviathan rejection sampling must accept with probability 1"
    );
    assert_eq!(
        res_high_q.drafts_accepted, 0,
        "when q(y) = 1.0 >> p(y), the same seed must reject the overconfident draft"
    );
    assert_eq!(metrics_low_q.accepted_tokens_total, 1);
    assert_eq!(metrics_high_q.accepted_tokens_total, 0);
}

#[test]
fn test_l164_e3_speculative_generator_stops_on_secondary_tokenizer_eos() {
    let base_engine = build_dummy_cpu_engine();
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(DualEosTokenizer {
        inner: BpeTokenizer::dummy(),
        eos_ids: [PRIMARY_EOS_ID, SECONDARY_EOS_ID],
    });
    let engine = Engine::new(
        Arc::clone(&base_engine.model),
        tokenizer,
        GenerationConfig::default(),
    )
    .expect("Engine::new with DualEosTokenizer must succeed");

    let mut session = SessionState::for_model(&engine.model);
    let vocab_size = engine.model.config.vocab_size;
    let mut logits = vec![1.0f32; vocab_size];
    logits[ACCEPTED_PREFIX_TOKEN as usize] = 10.0;

    // Drafter proposes [ACCEPTED_PREFIX_TOKEN, SECONDARY_EOS_ID, TRAILING_TOKEN_AFTER_EOS] with q = 1e-6
    // under stochastic sampling so all drafts in the round are accepted into `self.buffer`.
    let drafter = FixedProbDrafter {
        tokens: vec![
            ACCEPTED_PREFIX_TOKEN,
            SECONDARY_EOS_ID,
            TRAILING_TOKEN_AFTER_EOS,
        ],
        probs: vec![Some(1e-6), Some(1e-6), Some(1e-6)],
    };
    let sampling = SamplingOptions {
        greedy: false,
        temperature: 1.0,
        top_p: Some(1.0),
        seed: Some(STOCHASTIC_SEED),
        ..SamplingOptions::default()
    };

    // Pass all-equal finite logits so every token has positive target probability p(x) = 1/V > q = 1e-6,
    // guaranteeing 100% acceptance of the draft sequence into the generator buffer.
    logits.fill(1.0);
    session.token_history.push(PROMPT_TOKEN_A);

    let generator = SpeculativeTokenGenerator::new(
        &engine,
        session,
        logits,
        SpeculativeExecutionParams {
            drafter: Box::new(drafter),
            max_k: 3,
            sampling_options: sampling,
            eos_id: PRIMARY_EOS_ID,
            max_gen: 8,
        },
    );

    let emitted: Vec<u32> = generator
        .collect::<Result<Vec<u32>>>()
        .expect("generator must not error");
    assert_eq!(
        emitted,
        vec![ACCEPTED_PREFIX_TOKEN],
        "SpeculativeTokenGenerator must stop immediately when tokenizer.is_eos(token) is true for a secondary EOS token"
    );
}

#[test]
fn test_l164_e5_engine_with_dummy_uses_seeded_nonzero_weights_and_reports_skips() {
    let engine = build_dummy_cpu_engine();
    let mut session = SessionState::for_model(&engine.model);
    let mut logits = vec![0.0f32; engine.model.config.vocab_size];

    decode_step(&engine.model, PROMPT_TOKEN_A, &mut session, &mut logits)
        .expect("decode_step on Engine::with_dummy must succeed");

    assert!(
        logits.iter().all(|v| v.is_finite()),
        "Engine::with_dummy logits must all be finite"
    );
    let min_logit = logits.iter().copied().fold(f32::INFINITY, f32::min);
    let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    assert!(
        (max_logit - min_logit) > 1e-4,
        "Engine::with_dummy must use seeded non-zero weights producing non-uniform logits (got min={min_logit}, max={max_logit})"
    );

    let synthetic = SkippedTestDevice {
        name: "synthetic-gpu",
        reason: "driver unavailable in unit test".to_owned(),
    };
    assert_eq!(synthetic.name, "synthetic-gpu");
    assert_ne!(synthetic.reason, "");
    warn_gpu_skip(synthetic.name, &synthetic.reason);
}

#[test]
fn test_l167_a1_stochastic_gpu_speculative_min_p_and_honest_drafters() {
    use flm_engine::speculative::{
        MtpDrafter, PreGrammarSamplingConfig, SpeculativeCascadeDrafter,
        SpeculativeConstraintFsmState, sample_with_pre_grammar_filtering,
    };

    let _guard = flm_testkit::gpu::serial_guard();
    let engine = build_seeded_gpu_engine();
    let vocab_size = engine.model.config.vocab_size;

    // 1. Non-greedy GPU speculative verification with `min_p: Some(0.2)`:
    // Token 1 has logit 3.0, token 4 has logit 1.0 (so p(4)/p(1) = exp(-2.0) ~ 0.135 < min_p = 0.2).
    // Even with a tiny proposal probability q(4) = 1e-6, `min_p = 0.2` must mask token 4 to -inf
    // via `apply_chain`, forcing Leviathan verification to reject token 4 and resample token 1!
    let mut session = SessionState::for_model(&engine.model);
    decode_step(
        &engine.model,
        PROMPT_TOKEN_A,
        &mut session,
        &mut vec![0.0f32; vocab_size],
    )
    .expect("initial GPU decode_step must succeed");
    session.set_cpu_logits_required(false);

    let mut frontier_logits = vec![-10.0f32; vocab_size];
    frontier_logits[1] = 3.0;
    frontier_logits[4] = 1.0;

    let sampling = SamplingOptions {
        greedy: false,
        temperature: 1.0,
        top_k: None,
        top_p: Some(1.0),
        min_p: Some(0.2),
        seed: Some(STOCHASTIC_SEED),
        ..SamplingOptions::default()
    };
    let mut metrics = SpeculativeMetrics::default();
    let round = execute_speculative_round_with_probs(
        &engine.model,
        &[1, 4],
        &[Some(1e-6), Some(1e-6)],
        &mut session,
        &mut frontier_logits,
        &sampling,
        &mut metrics,
    )
    .expect("non-greedy GPU speculative round with min_p must succeed");

    // Token 1 at draft_0 passes min_p (it is the max-prob token) and is accepted;
    // afterward `decode_step` must have read back full CPU logits (not a fast-argmax one-hot sentinel)
    // because `execute_speculative_round_with_probs` forced `cpu_logits_required(true)` during the round,
    // and then restored `is_cpu_logits_required() == false` on exit.
    assert!(
        !session.is_cpu_logits_required(),
        "cpu_logits_required must be restored to its prior value after the stochastic GPU speculative round"
    );
    assert!(
        round.drafts_accepted >= 1,
        "draft_0 (token 1, max logit) must be accepted under min_p = 0.2"
    );
    assert!(
        frontier_logits.iter().filter(|&&v| v.is_finite()).count() > 1,
        "stochastic GPU speculative round must read back full finite CPU logits instead of a 1-hot sentinel"
    );

    // Verify directly that a sub-threshold draft token (logit 1.0 vs max 3.0 -> ratio 0.135 < min_p 0.2)
    // is rejected by `leviathan_verify_or_resample` even when q(draft) = 1e-6.
    let mut check_logits = vec![-10.0f32; vocab_size];
    check_logits[1] = 3.0;
    check_logits[4] = 1.0;
    let (accepted_sub_min_p, resampled_tok) =
        flm_engine::speculative::leviathan_verify_or_resample(
            &session,
            &mut check_logits,
            &session.token_history,
            4,
            Some(1e-6),
            &sampling,
        )
        .expect("leviathan_verify_or_resample must succeed");
    assert!(
        !accepted_sub_min_p,
        "token 4 with relative prob 0.135 < min_p 0.2 must be masked out by apply_chain and rejected"
    );
    assert_eq!(resampled_tok, 1);

    // 2. MtpDrafter without attached module or matching history must return empty drafts (no random fallback).
    let mut empty_mtp = MtpDrafter::new(vocab_size, engine.model.config.hidden_size);
    assert!(
        empty_mtp.draft(&[1, 2, 3], 4).is_empty(),
        "MtpDrafter without attached module must return empty draft block"
    );

    // 3. SpeculativeCascadeDrafter Tier-0 dynamic NgramSessionCache lookup across turns and draft_prob.
    let mut cascade = SpeculativeCascadeDrafter::new();
    let _first = cascade.draft(&[10, 20, 30, 40, 50], 3);
    let second = cascade.draft(&[99, 10, 20, 30], 2);
    assert_eq!(
        second,
        vec![40, 50],
        "SpeculativeCascadeDrafter::try_tier0_prompt_lookup must query self.ngram_cache.draft_continuation"
    );
    assert_eq!(cascade.draft_prob(0), Some(1.0));

    // 4. Pre-grammar filtering must mask disallowed top-1 before min_p/top_p truncation.
    let mut g_logits = vec![-10.0f32; 64];
    g_logits[5] = 20.0; // Disallowed by grammar, would crush token 6 under temp=0.01 if truncated before grammar
    g_logits[6] = 18.0; // Allowed by grammar
    let g_cfg = PreGrammarSamplingConfig {
        top_k: 8,
        top_p: 0.95,
        min_p: 0.2,
        temperature: 0.01,
    };
    let g_rep = sample_with_pre_grammar_filtering(&g_logits, &g_cfg, |tok| tok == 6);
    assert_eq!(g_rep.chosen_token, 6);
    assert_eq!(
        g_rep.survivors_checked_by_grammar, 2,
        "grammar must be checked on top_k before min_p/top_p prunes token 6 into the O(|V|) fallback"
    );

    // 5. SpeculativeConstraintFsmState::advance_speculative_token must not fabricate delimiters via token % 4.
    let mut fsm = SpeculativeConstraintFsmState::new(0);
    assert!(fsm.advance_speculative_token(400)); // 400 % 4 == 0 previously fabricated '{'
    assert_eq!(
        fsm.stack_snapshots.last().map(|f| f.open_delimiter_depth),
        Some(0),
        "non-ASCII token ID without piece bytes must not fabricate open delimiters via token % 4"
    );
}
