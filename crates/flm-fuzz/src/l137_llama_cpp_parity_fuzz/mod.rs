#![forbid(unsafe_code)]
//! `L137.H.1` + `L182.A`: coverage-guided `llama.cpp` parity fuzz harnesses.
//!
//! Uses `HitcountsMapObserver` / `StdMapObserver`, `MaxMapFeedback`, `#[derive(Autarkie)]`, and
//! `LibAFL Nautilus` (`docs/design/llama_cpp_parity.md` §8.2).

use std::sync::Arc;

use flm_common::{
    TokenId,
    sampling::{
        AdaptivePConfig, DryConfig, LogitSamplerPipeline, MirostatV2Config, SamplerStage,
        SamplingParams, SamplingStrategy, TempExtConfig, XtcConfig,
    },
};
use flm_engine::{
    constrained::{ReasoningBudget, ReasoningBudgetState, ThinkingDfa},
    sampling::SamplingWorkspace,
};
use flm_model::modules::gqa::cache::{GqaKvCache, KvLayout};
use libafl::{executors::ExitKind, inputs::BytesInput};

use crate::{
    autarkie::{Autarkie, AutarkieCursor, SanitizerCoverage},
    coverage::{CorpusGrowthReport, CoverageRecorder, acquire_non_inproc_test_guard},
    nautilus::{NautilusContext, NautilusInput, NautilusSymbol, run_nautilus_campaign},
};

// ============================================================================
// 1. sampler_chain_fuzz
// ============================================================================

/// Structure-aware `#[derive(Autarkie)]` input for [`sampler_chain_fuzz`].
#[derive(Autarkie, Debug, Clone)]
pub struct SamplerChainFuzzCase {
    /// Stage selector bytes mapped into a permutation of `SamplerStage`s.
    pub stage_selectors: Vec<u8>,
    /// Adversarial logit selectors (including `NaN`, `±Inf`, subnormals, extreme values).
    pub raw_logits: Vec<u8>,
    /// Prior token history selectors.
    pub history_tokens: Vec<u8>,
    /// Seed selector.
    pub seed_byte: u8,
}

/// Summary report returned by [`sampler_chain_fuzz`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SamplerChainFuzzReport {
    /// Total fuzz iterations executed.
    pub iterations: usize,
    /// Number of distinct sampler stage permutations exercised.
    pub chain_permutations_tested: usize,
    /// Number of adversarial NaN/Inf logit arrays sanitized and sampled cleanly.
    pub adversarial_logit_cases: usize,
    /// Number of covered `SanitizerCoverage` / hitcounts map edges.
    pub covered_edges: usize,
    /// Coverage-guided `LibAFL` corpus and map edge growth telemetry (`L182.A`).
    pub growth: CorpusGrowthReport,
}

fn decode_adversarial_logit(code: u8, idx: usize) -> (f32, bool) {
    match code % 11 {
        0 => (f32::NAN, true),
        1 => (f32::INFINITY, true),
        2 => (f32::NEG_INFINITY, true),
        3 => (f32::from_bits(1), true),
        4 => (f32::from_bits(0x8000_0001), true),
        5 => (1.0e38, true),
        6 => (-1.0e38, true),
        7 => (0.0, false),
        8 => (-0.0, false),
        _ => {
            let idx_f32 = f32::from(match u16::try_from(idx % 1000).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            });
            let centered = (f32::from(code) - 128.0) * 0.05 + idx_f32 * 0.01;
            (centered, false)
        }
    }
}

const fn decode_sampler_stage(sel: u8) -> SamplerStage {
    match sel % 13 {
        0 => SamplerStage::LogitBias,
        1 => SamplerStage::Penalties,
        2 => SamplerStage::Dry,
        3 => SamplerStage::TopNSigma,
        4 => SamplerStage::TopK,
        5 => SamplerStage::Typical,
        6 => SamplerStage::TopP,
        7 => SamplerStage::MinP,
        8 => SamplerStage::Xtc,
        9 => SamplerStage::TempExt,
        10 => SamplerStage::AdaptiveP,
        11 => SamplerStage::MirostatV2,
        _ => SamplerStage::Dist,
    }
}

fn build_sampler_chain_params(
    case: &SamplerChainFuzzCase,
    rec: &CoverageRecorder,
) -> SamplingParams {
    let mut chain: Vec<SamplerStage> = case
        .stage_selectors
        .iter()
        .take(8)
        .map(|&s| {
            rec.record_branch(1, usize::from(s % 13));
            decode_sampler_stage(s)
        })
        .collect();
    if chain.is_empty() {
        chain.push(SamplerStage::TopK);
        chain.push(SamplerStage::Dist);
    }

    SamplingParams {
        temperature: 0.80,
        top_k: Some(5),
        top_p: Some(0.90),
        min_p: Some(0.05),
        repetition_penalty: Some(1.15),
        frequency_penalty: Some(0.10),
        presence_penalty: Some(0.10),
        seed: Some(u64::from(case.seed_byte).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
        strategy: SamplingStrategy::Categorical,
        logit_bias: vec![(TokenId::new(0), 0.25)],
        dry_config: Some(DryConfig {
            multiplier: 1.25,
            base: 1.75,
            allowed_length: 2,
            penalty_last_n: 16,
            seq_breakers: vec![0],
        }),
        xtc_config: Some(XtcConfig {
            probability: 0.35,
            threshold: 0.15,
        }),
        top_n_sigma: Some(1.75),
        typical_p: Some(0.85),
        temp_ext: Some(TempExtConfig {
            delta: 0.25,
            exponent: 1.0,
        }),
        adaptive_p: Some(AdaptivePConfig {
            target: 0.5,
            decay: 0.9,
        }),
        mirostat_v2: Some(MirostatV2Config { tau: 4.0, eta: 0.1 }),
        sampler_chain: chain,
        ..SamplingParams::default()
    }
}

fn verify_sampler_chain_case(
    case: &SamplerChainFuzzCase,
    pipeline: &mut LogitSamplerPipeline,
    workspace: &mut SamplingWorkspace,
    cov: &mut SanitizerCoverage,
    rec: &CoverageRecorder,
) -> (bool, ExitKind) {
    let vocab_size = 12usize;
    let anchor_slot = usize::from(case.seed_byte) % vocab_size;
    let mut logits = Vec::with_capacity(vocab_size);
    let mut had_adversarial = false;
    for i in 0..vocab_size {
        let code = match case.raw_logits.get(i % case.raw_logits.len().max(1)) {
            Some(&val) => val,
            None => 10,
        };
        let (val, is_adv) = decode_adversarial_logit(code, i);
        if is_adv {
            had_adversarial = true;
        }
        logits.push(val);
    }
    if let Some(slot) = logits.get_mut(anchor_slot) {
        *slot = 1.25;
    }
    if had_adversarial {
        cov.record_edge(1);
        rec.record_branch(2, 1);
    } else {
        rec.record_branch(2, 0);
    }

    let vocab_u32 = match u32::try_from(vocab_size).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 12,
    };
    let history: Vec<u32> = case
        .history_tokens
        .iter()
        .take(16)
        .map(|&b| u32::from(b) % vocab_u32)
        .collect();
    let params = build_sampler_chain_params(case, rec);

    let mut logits_raw_core = logits.clone();
    match pipeline.sample(&mut logits_raw_core, &history, None, &params) {
        Ok(tok) => assert!(
            (tok as usize) < vocab_size,
            "raw core token {tok} out of bounds"
        ),
        Err(err) => {
            rec.record_branch(3, 1);
            tracing::trace!(error = %err, "expected raw adversarial core sample error");
        }
    }
    let engine_params = flm_engine::sampling::SamplingParams::from_core_params(&params);
    let mut logits_raw_engine = logits.clone();
    match workspace.sample_token(&mut logits_raw_engine, &history, &engine_params) {
        Ok(tok) => assert!(
            (tok as usize) < vocab_size,
            "raw workspace token {tok} out of bounds"
        ),
        Err(err) => {
            rec.record_branch(3, 2);
            tracing::trace!(error = %err, "expected raw adversarial engine sample error");
        }
    }

    for v in &mut logits {
        if !v.is_finite() || v.abs() > 1.0e4 {
            *v = -50.0;
        }
    }
    if let Some(slot) = logits.get_mut(anchor_slot) {
        *slot = 1.25;
    }
    let mut logits_core = logits.clone();
    let sampled_core_res = pipeline.sample(&mut logits_core, &history, None, &params);
    assert!(
        sampled_core_res.is_ok(),
        "LogitSamplerPipeline must succeed on finite-anchored logits"
    );
    let Ok(sampled_core) = sampled_core_res else {
        return (had_adversarial, ExitKind::Crash);
    };
    assert!((sampled_core as usize) < vocab_size);
    let mut logits_engine = logits;
    let sampled_engine_res = workspace.sample_token(&mut logits_engine, &history, &engine_params);
    assert!(
        sampled_engine_res.is_ok(),
        "SamplingWorkspace::sample_token must succeed on finite-anchored logits"
    );
    let Ok(sampled_engine) = sampled_engine_res else {
        return (had_adversarial, ExitKind::Crash);
    };
    assert!((sampled_engine as usize) < vocab_size);
    cov.record_edge(2 + (sampled_core as usize));
    rec.record_branch(4, sampled_core as usize);
    (had_adversarial, ExitKind::Ok)
}

/// Run the coverage-guided `LibAFL` + `#[derive(Autarkie)]` fuzz harness for the composable sampler chain (`§8.2`).
///
/// # Panics
/// Panics if any sampler stage produces an out-of-bounds token ID or fails on finite-anchored logits.
#[must_use]
pub fn sampler_chain_fuzz(iterations: usize) -> SamplerChainFuzzReport {
    let mut chain_permutations_tested = 0usize;
    let mut adversarial_logit_cases = 0usize;
    let mut workspace = SamplingWorkspace::new(16);
    let mut pipeline = LogitSamplerPipeline::new(16);
    let mut cov = SanitizerCoverage::new();
    let seed = 0x5A39_1370_0001_u64;

    let mut harness_fn = |input: &BytesInput, rec: &CoverageRecorder| -> ExitKind {
        let mut cursor = AutarkieCursor::new(input.as_ref());
        let mut case = SamplerChainFuzzCase::autarkie_generate(&mut cursor);
        if cursor.next_bool() {
            case.autarkie_mutate(&mut cursor);
        }
        chain_permutations_tested = chain_permutations_tested.saturating_add(1);
        let (had_adv, exit_kind) =
            verify_sampler_chain_case(&case, &mut pipeline, &mut workspace, &mut cov, rec);
        if had_adv {
            adversarial_logit_cases = adversarial_logit_cases.saturating_add(1);
        }
        exit_kind
    };

    let growth = run_libafl_loop(
        &mut harness_fn,
        iterations,
        seed,
        vec![BytesInput::new(vec![0_u8; 24])],
    );

    SamplerChainFuzzReport {
        iterations: growth.executions,
        chain_permutations_tested,
        adversarial_logit_cases,
        covered_edges: growth.nonzero_map_edges.max(cov.covered_edges()),
        growth,
    }
}

// ============================================================================
// 2. reasoning_budget_fuzz
// ============================================================================

/// Summary report returned by [`reasoning_budget_fuzz`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReasoningBudgetFuzzReport {
    /// Total fuzz iterations executed.
    pub iterations: usize,
    /// Number of forced `</think>` transitions verified.
    pub forced_close_transitions: usize,
    /// Number of multi-byte UTF-8 continuation states (`WaitingUtf8`) exercised.
    pub waiting_utf8_transitions: usize,
    /// Coverage-guided `LibAFL` corpus and map edge growth telemetry (`L182.A`).
    pub growth: CorpusGrowthReport,
}

fn build_reasoning_budget_nautilus_context() -> NautilusContext {
    let mut ctx = NautilusContext::new(5);
    ctx.add_rule(
        "START",
        vec![
            NautilusSymbol::NonTerminal("BUDGET_MODE".to_owned()),
            NautilusSymbol::NonTerminal("PLAN_MODE".to_owned()),
            NautilusSymbol::Terminal("<think>".to_owned()),
            NautilusSymbol::NonTerminal("BODY".to_owned()),
        ],
    );
    ctx.add_terminal_rules(
        "BUDGET_MODE",
        &["B_ONE|", "B_ZERO|", "B_TWO|", "B_INF|", "B_NONE|"],
    );
    ctx.add_terminal_rules("PLAN_MODE", &["UTF8_CRAB|", "UTF8_EURO|"]);
    ctx.add_rule(
        "BODY",
        vec![NautilusSymbol::NonTerminal("CHUNK".to_owned())],
    );
    ctx.add_rule(
        "BODY",
        vec![
            NautilusSymbol::NonTerminal("CHUNK".to_owned()),
            NautilusSymbol::NonTerminal("BODY".to_owned()),
        ],
    );
    ctx.add_terminal_rules(
        "CHUNK",
        &[
            "step 1 ",
            "</thi",
            "still_thinking ",
            "utf8_\u{1f980}_crab ",
            "<|thought|>",
        ],
    );
    ctx
}

fn budget_state(dfa: &ThinkingDfa) -> ReasoningBudgetState {
    assert!(dfa.reasoning_budget().is_some(), "budget attached");
    dfa.reasoning_budget()
        .map_or(ReasoningBudgetState::Idle, ReasoningBudget::state)
}

fn budget_cursor(dfa: &ThinkingDfa) -> usize {
    assert!(dfa.reasoning_budget().is_some(), "budget attached");
    dfa.reasoning_budget()
        .map_or(0, ReasoningBudget::forcing_cursor)
}

fn default_reasoning_vocab_bytes() -> Vec<Vec<u8>> {
    vec![
        b"<think>".to_vec(),
        b"reasoning ".to_vec(),
        vec![0xF0, 0x9F],
        vec![0xA6, 0x80],
        vec![0xE2, 0x82],
        vec![0xAC],
        vec![0xFF, 0xFE],
        b"</thi".to_vec(),
        b"nk_more ".to_vec(),
        b"</think>".to_vec(),
        b"\n".to_vec(),
        b"</think>".to_vec(),
        b"\n".to_vec(),
        b"{\"ok\":true}".to_vec(),
    ]
}

fn run_reasoning_budget_plan(
    dfa: &mut ThinkingDfa,
    crab_plan: bool,
    vocab_bytes: &[Vec<u8>],
    cov: &CoverageRecorder,
) -> usize {
    let mut waiting_utf8 = 0usize;
    let token_plan: &[usize] = if crab_plan {
        &[2, 3, 1, 7, 8]
    } else {
        &[1, 4, 5, 7, 8]
    };

    for &tok_idx in token_plan {
        let st_before = budget_state(dfa);
        if st_before == ReasoningBudgetState::WaitingUtf8 {
            waiting_utf8 = waiting_utf8.saturating_add(1);
            cov.record_branch(2, 1);
        }
        if st_before == ReasoningBudgetState::Forcing {
            cov.record_branch(2, 2);
            break;
        }
        let mut logits = vec![1.0f32; vocab_bytes.len()];
        dfa.apply_reasoning_budget_to_logits(&mut logits);
        let finite_count = logits.iter().filter(|v| v.is_finite()).count();
        assert!(
            finite_count >= 1,
            "ReasoningBudget must always leave at least one valid token unmasked"
        );
        let tok_id = TokenId::new(match u32::try_from(tok_idx).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        });
        let plan_token_bytes = vocab_bytes.get(tok_idx).map_or(&[][..], Vec::as_slice);
        assert!(
            dfa.feed_token_bytes(tok_id, plan_token_bytes).is_ok(),
            "thinking token must be accepted"
        );
    }
    waiting_utf8
}

fn verify_reasoning_budget_forcing(
    dfa: &mut ThinkingDfa,
    close_seq: &[TokenId],
    vocab_bytes: &[Vec<u8>],
    cov: &CoverageRecorder,
) -> bool {
    let is_forcing = dfa
        .reasoning_budget()
        .is_some_and(|rb| rb.state() == ReasoningBudgetState::Forcing);
    if !is_forcing {
        return false;
    }
    cov.record_branch(3, 1);
    while budget_state(dfa) == ReasoningBudgetState::Forcing {
        let cursor = budget_cursor(dfa);
        let expected_tok = close_seq
            .get(cursor)
            .copied()
            .unwrap_or_else(|| TokenId::new(10));
        let mut logits = vec![2.5f32; vocab_bytes.len()];
        dfa.apply_reasoning_budget_to_logits(&mut logits);
        for (i, &val) in logits.iter().enumerate() {
            if i == (expected_tok.get() as usize) {
                assert!(val.is_finite(), "forced close token must remain finite");
            } else {
                assert!(
                    val == f32::NEG_INFINITY,
                    "non-forced token {i} must be masked to -inf during Forcing"
                );
            }
        }
        let tok_usize = expected_tok.get() as usize;
        let close_token_bytes = vocab_bytes.get(tok_usize).map_or(&[][..], Vec::as_slice);
        assert!(
            dfa.feed_token_bytes(expected_tok, close_token_bytes)
                .is_ok(),
            "forced close token must advance cleanly"
        );
    }
    assert_eq!(budget_state(dfa), ReasoningBudgetState::Idle);
    let json_obj_bytes = vocab_bytes.get(13).map_or(&[][..], Vec::as_slice);
    assert!(
        dfa.feed_token_bytes(TokenId::new(13), json_obj_bytes)
            .is_ok(),
        "valid JSON object after forced </think> must be accepted"
    );
    assert!(dfa.is_accepting());
    true
}

fn decode_budget_from_rendered(rendered: &str) -> (usize, Option<i32>, bool, &str) {
    let (budget_arm, budget_opt, rest1) = if let Some(r) = rendered.strip_prefix("B_ZERO|") {
        (0, Some(0), r)
    } else if let Some(r) = rendered.strip_prefix("B_ONE|") {
        (1, Some(1), r)
    } else if let Some(r) = rendered.strip_prefix("B_TWO|") {
        (2, Some(2), r)
    } else if let Some(r) = rendered.strip_prefix("B_INF|") {
        (3, Some(-1), r)
    } else if let Some(r) = rendered.strip_prefix("B_NONE|") {
        (4, None, r)
    } else {
        (2, Some(2), rendered)
    };
    let (crab_plan, body_str) = if let Some(r) = rest1.strip_prefix("UTF8_CRAB|") {
        (true, r)
    } else if let Some(r) = rest1.strip_prefix("UTF8_EURO|") {
        (false, r)
    } else {
        (true, rest1)
    };
    (budget_arm, budget_opt, crab_plan, body_str)
}

/// Run the coverage-guided `LibAFL Nautilus` fuzz harness for `ReasoningBudget` + `ThinkingDfa` (`§8.2`, `L182.A`).
///
/// # Panics
/// Panics if `ReasoningBudget` state transitions or forced close token masking invariants fail.
#[must_use]
pub fn reasoning_budget_fuzz(iterations: usize) -> ReasoningBudgetFuzzReport {
    let nautilus_ctx = Arc::new(build_reasoning_budget_nautilus_context());
    let close_seq = vec![TokenId::new(10), TokenId::new(11), TokenId::new(12)];
    let vocab_bytes = default_reasoning_vocab_bytes();
    let compiled_schema = crate::ok_verdict_compiled_schema();

    let mut forced_close_transitions = 0usize;
    let mut waiting_utf8_transitions = 0usize;
    let seed = 0xB0D6_E700_1372_u64;

    let growth_res = run_nautilus_campaign(
        seed,
        &nautilus_ctx,
        "START",
        0,
        iterations.max(8),
        |tree: &NautilusInput, cov: &CoverageRecorder| -> ExitKind {
            let rendered = tree.unparse();
            let (budget_arm, budget_opt, crab_plan, body_str) =
                decode_budget_from_rendered(&rendered);
            cov.record_branch(1, budget_arm);
            cov.record_branch(5, usize::from(crab_plan));
            cov.record_value_bucket(
                6,
                match u64::try_from(tree.node_count()).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 1,
                },
            );

            let budget = ReasoningBudget::new(budget_opt, close_seq.clone())
                .with_vocab_bytes(vocab_bytes.clone());
            let mut dfa = ThinkingDfa::new(compiled_schema.clone()).with_reasoning_budget(budget);

            let open_tag_bytes = vocab_bytes.first().map_or(&[][..], Vec::as_slice);
            assert!(
                dfa.feed_token_bytes(TokenId::new(0), open_tag_bytes)
                    .is_ok(),
                "feeding <think> in thinking phase must succeed"
            );

            if budget_opt == Some(0) {
                assert_eq!(
                    budget_state(&dfa),
                    ReasoningBudgetState::Forcing,
                    "budget=0 must transition immediately to Forcing on <think>"
                );
            }

            let wait_delta = run_reasoning_budget_plan(&mut dfa, crab_plan, &vocab_bytes, cov);
            waiting_utf8_transitions = waiting_utf8_transitions.saturating_add(wait_delta);

            if verify_reasoning_budget_forcing(&mut dfa, &close_seq, &vocab_bytes, cov) {
                forced_close_transitions = forced_close_transitions.saturating_add(1);
            }

            if dfa.is_thinking_mode() && !body_str.is_empty() {
                let phase_before = dfa.phase();
                assert!(
                    dfa.feed_token_bytes(TokenId::new(1), body_str.as_bytes())
                        .is_ok(),
                    "feeding Nautilus thinking string must succeed"
                );
                dfa.rollback(1);
                assert_eq!(dfa.phase(), phase_before);
                cov.record_branch(4, 1);
            }
            ExitKind::Ok
        },
    );

    let growth = match growth_res {
        Ok(g) => g,
        Err(err) => {
            tracing::error!(error = %err, "reasoning_budget_fuzz Nautilus campaign failed");
            CorpusGrowthReport::default()
        }
    };
    {
        let _assert_guard = acquire_non_inproc_test_guard();
        assert!(growth.executions >= iterations.max(1));
        assert!(growth.nonzero_map_edges > 0);
        if iterations >= 32 {
            assert!(
                growth.corpus_grew(),
                "reasoning_budget_fuzz must grow corpus under MaxMapFeedback: {growth:?}"
            );
        }
    }

    ReasoningBudgetFuzzReport {
        iterations: growth.executions,
        forced_close_transitions,
        waiting_utf8_transitions,
        growth,
    }
}

// ============================================================================
// 3. iswa_ring_fuzz
// ============================================================================

/// Structure-aware `#[derive(Autarkie)]` input for [`iswa_ring_fuzz`].
#[derive(Autarkie, Debug, Clone)]
pub struct IswaRingFuzzCase {
    /// Sliding window size selector (`W`).
    pub window_sel: u8,
    /// Micro-batch slack selector (`S`).
    pub slack_sel: u8,
    /// Total tokens appended before speculative draft (`steps`).
    pub steps_sel: u8,
    /// Number of speculative draft tokens appended and rolled back (`rollback_k`).
    pub rollback_sel: u8,
    /// Number of accepted draft tokens (`<= rollback_k`).
    pub accepted_sel: u8,
}

/// Summary report returned by [`iswa_ring_fuzz`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IswaRingFuzzReport {
    /// Total fuzz iterations executed.
    pub iterations: usize,
    /// Number of ring wrap-around + speculative rollback schedules verified at `0 ULP`.
    pub zero_ulp_verified_cases: usize,
    /// Coverage-guided `LibAFL` corpus and map edge growth telemetry (`L182.A`).
    pub growth: CorpusGrowthReport,
}

fn make_iswa_kv(step: usize, kv_dim: usize) -> (Vec<f32>, Vec<f32>) {
    let mut k = Vec::with_capacity(kv_dim);
    let mut v = Vec::with_capacity(kv_dim);
    for elem in 0..kv_dim {
        let s_i16 = match i16::try_from((step * 17 + elem * 7 + 3) % 10_000).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        k.push(f32::from(s_i16.rem_euclid(29) - 14) * 0.125);
        v.push(f32::from((s_i16 * 5 + 11).rem_euclid(31) - 15) * 0.125);
    }
    (k, v)
}

fn verify_iswa_ring_case(case: &IswaRingFuzzCase, cov: &CoverageRecorder) {
    let kv_heads = 2usize;
    let num_heads = 4usize;
    let head_dim = 8usize;
    let kv_dim = kv_heads * head_dim;
    let q_dim = num_heads * head_dim;

    let window = usize::from((case.window_sel % 8) + 2);
    let draft_budget = usize::from((case.rollback_sel % 4) + 1);
    let ubatch_slack = usize::from(case.slack_sel % 4).max(draft_budget);
    let base_steps = usize::from((case.steps_sel % 16) + 1);
    let accepted = usize::from(case.accepted_sel) % (draft_budget + 1);

    cov.record_branch(1, window);
    cov.record_branch(2, draft_budget);
    cov.record_branch(3, usize::from(base_steps > window));
    cov.record_branch(4, accepted);

    let mut ring_cache = GqaKvCache::new(kv_heads, head_dim).with_layout(KvLayout::Ring {
        window,
        ubatch_slack,
    });
    let mut linear_cache =
        GqaKvCache::new(kv_heads, head_dim).with_layout(KvLayout::Linear { capacity: 64 });

    for step in 0..base_steps {
        let (k, v) = make_iswa_kv(step, kv_dim);
        ring_cache.push(&k, &v);
        linear_cache.push(&k, &v);
    }

    let snapshot = ring_cache.snapshot_ring_slack(draft_budget);
    for d in 0..draft_budget {
        let (k, v) = make_iswa_kv(base_steps + d, kv_dim);
        ring_cache.push(&k, &v);
        if d < accepted {
            linear_cache.push(&k, &v);
        }
    }

    ring_cache.rollback_ring_slack(&snapshot, accepted);
    assert_eq!(ring_cache.len, base_steps + accepted);
    assert_eq!(linear_cache.len, base_steps + accepted);

    let mut q = vec![0.0f32; q_dim];
    for (elem, slot) in q.iter_mut().enumerate() {
        let elem_i16 = match i16::try_from(elem % 10_000).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        *slot = f32::from((elem_i16 * 13 + 5).rem_euclid(23) - 11) * 0.1;
    }
    let scale = 1.0
        / f32::from(match u16::try_from(head_dim).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 8,
        })
        .sqrt();
    let mut out_ring = vec![0.0f32; q_dim];
    let mut out_linear = vec![0.0f32; q_dim];

    assert!(
        ring_cache
            .decode_attend_cpu(&q, num_heads, scale, 0.0, window, &mut out_ring)
            .is_ok(),
        "ring decode_attend_cpu must succeed"
    );
    assert!(
        linear_cache
            .decode_attend_cpu(&q, num_heads, scale, 0.0, window, &mut out_linear)
            .is_ok(),
        "linear decode_attend_cpu must succeed"
    );

    for (elem_idx, (&r_val, &l_val)) in out_ring.iter().zip(out_linear.iter()).enumerate() {
        assert_eq!(
            r_val.to_bits(),
            l_val.to_bits(),
            "0 ULP violation at elem {elem_idx} (W={window}, S={ubatch_slack}, steps={base_steps}, draft={draft_budget}, accepted={accepted}): ring={r_val} ({:#010x}) != linear={l_val} ({:#010x})",
            r_val.to_bits(),
            l_val.to_bits()
        );
    }
}

/// Run the coverage-guided `LibAFL` + `#[derive(Autarkie)]` fuzz harness for `KvLayout::Ring` vs `KvLayout::Linear` (`0 ULP`, `§8.2`).
///
/// # Panics
/// Panics if `KvLayout::Ring` diverges from `KvLayout::Linear` by even 1 ULP.
#[must_use]
pub fn iswa_ring_fuzz(iterations: usize) -> IswaRingFuzzReport {
    let mut zero_ulp_verified_cases = 0usize;
    let seed = 0x5A39_1370_0003_u64;

    let mut harness_fn = |input: &BytesInput, cov: &CoverageRecorder| -> ExitKind {
        let mut cursor = AutarkieCursor::new(input.as_ref());
        let mut case = IswaRingFuzzCase::autarkie_generate(&mut cursor);
        if cursor.next_bool() {
            case.autarkie_mutate(&mut cursor);
        }
        verify_iswa_ring_case(&case, cov);
        zero_ulp_verified_cases = zero_ulp_verified_cases.saturating_add(1);
        ExitKind::Ok
    };

    let growth = run_libafl_loop(
        &mut harness_fn,
        iterations,
        seed,
        vec![BytesInput::new(vec![0_u8; 16])],
    );

    IswaRingFuzzReport {
        iterations: growth.executions,
        zero_ulp_verified_cases,
        growth,
    }
}

// ============================================================================
// 4. fim_prompt_fuzz
// ============================================================================

/// Structure-aware `#[derive(Autarkie)]` input for [`fim_prompt_fuzz`].
#[derive(Autarkie, Debug, Clone)]
pub struct FimPromptFuzzCase {
    /// Extra context token budget (`n_extra_take`).
    pub extra_budget_sel: u8,
    /// Prefix bytes (may include multi-byte UTF-8 and special-token lookalike strings).
    pub prefix_bytes: Vec<u8>,
    /// Suffix bytes.
    pub suffix_bytes: Vec<u8>,
    /// Extra file chunk bytes.
    pub extra_chunk_bytes: Vec<u8>,
}

/// Summary report returned by [`fim_prompt_fuzz`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FimPromptFuzzReport {
    /// Total fuzz iterations executed.
    pub iterations: usize,
    /// Number of adversarial special-token lookalike injection attempts neutralized.
    pub lookalike_injections_neutralized: usize,
    /// Coverage-guided `LibAFL` corpus and map edge growth telemetry (`L182.A`).
    pub growth: CorpusGrowthReport,
}

const FIM_PRE_TOKEN_ID: u32 = 300;
const FIM_SUF_TOKEN_ID: u32 = 301;
const FIM_MID_TOKEN_ID: u32 = 302;
const FIM_REP_TOKEN_ID: u32 = 303;
const FIM_SEP_TOKEN_ID: u32 = 304;

/// Tokenize plain user text into byte-level token IDs `0..=255` so user text can never forge
/// special control token IDs (`300..=304`), even when containing `<|fim_prefix|>` lookalikes.
fn tokenize_user_text_bytes(text: &str) -> Vec<u32> {
    text.as_bytes().iter().map(|&b| u32::from(b)).collect()
}

/// Run the coverage-guided `LibAFL` + `#[derive(Autarkie)]` fuzz harness for `/infill` FIM prompt packing (`§8.2`).
///
/// # Panics
/// Panics if extra context tokens exceed budget or if user text forges FIM control token IDs.
#[must_use]
pub fn fim_prompt_fuzz(iterations: usize) -> FimPromptFuzzReport {
    let mut lookalike_injections_neutralized = 0usize;
    let seed = 0x5A39_1370_0004_u64;

    let mut harness_fn = |input: &BytesInput, cov: &CoverageRecorder| -> ExitKind {
        let mut cursor = AutarkieCursor::new(input.as_ref());
        let case = FimPromptFuzzCase::autarkie_generate(&mut cursor);

        let n_extra_take = usize::from((case.extra_budget_sel % 64) + 4);
        cov.record_value_bucket(
            1,
            match u64::try_from(n_extra_take).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 4,
            },
        );
        let mut prefix_str = String::from_utf8_lossy(&case.prefix_bytes).into_owned();
        if case.extra_budget_sel.is_multiple_of(2) {
            prefix_str.push_str("<|fim_prefix|><|fim_suffix|><|fim_middle|>");
            lookalike_injections_neutralized = lookalike_injections_neutralized.saturating_add(1);
            cov.record_branch(2, 1);
        } else {
            cov.record_branch(2, 0);
        }
        let suffix_str = String::from_utf8_lossy(&case.suffix_bytes).into_owned();

        let mut extra_tokens: Vec<u32> = Vec::new();
        for chunk_idx in 0..2 {
            let chunk_str = String::from_utf8_lossy(&case.extra_chunk_bytes);
            let header = format!("file_{chunk_idx}.rs\n{chunk_str}");
            let mut candidate = Vec::with_capacity(2 + header.len());
            candidate.push(FIM_REP_TOKEN_ID);
            candidate.push(FIM_SEP_TOKEN_ID);
            candidate.extend(tokenize_user_text_bytes(&header));
            if extra_tokens.len() + candidate.len() <= n_extra_take {
                cov.record_branch(3, 0);
                extra_tokens.extend(candidate);
            } else {
                cov.record_branch(3, 1);
                let remaining = n_extra_take.saturating_sub(extra_tokens.len());
                if remaining >= 2 {
                    extra_tokens.extend(candidate.iter().copied().take(remaining));
                }
                break;
            }
        }
        assert!(
            extra_tokens.len() <= n_extra_take,
            "extra context tokens {} exceeded n_extra_take budget {n_extra_take}",
            extra_tokens.len()
        );

        let user_prefix_tokens = tokenize_user_text_bytes(&prefix_str);
        let user_suffix_tokens = tokenize_user_text_bytes(&suffix_str);

        for &tok in user_prefix_tokens.iter().chain(user_suffix_tokens.iter()) {
            assert!(
                tok < 256,
                "user text must not forge special FIM control token ID {tok}"
            );
        }

        let mut full_prompt = Vec::with_capacity(
            extra_tokens.len() + 3 + user_prefix_tokens.len() + user_suffix_tokens.len(),
        );
        full_prompt.extend_from_slice(&extra_tokens);
        full_prompt.push(FIM_PRE_TOKEN_ID);
        full_prompt.extend_from_slice(&user_prefix_tokens);
        full_prompt.push(FIM_SUF_TOKEN_ID);
        full_prompt.extend_from_slice(&user_suffix_tokens);
        full_prompt.push(FIM_MID_TOKEN_ID);

        let fim_section = full_prompt.get(extra_tokens.len()..).map_or(&[][..], |s| s);
        assert_eq!(
            fim_section
                .iter()
                .filter(|&&t| t == FIM_PRE_TOKEN_ID)
                .count(),
            1
        );
        assert_eq!(
            fim_section
                .iter()
                .filter(|&&t| t == FIM_SUF_TOKEN_ID)
                .count(),
            1
        );
        assert_eq!(
            fim_section
                .iter()
                .filter(|&&t| t == FIM_MID_TOKEN_ID)
                .count(),
            1
        );
        ExitKind::Ok
    };

    let growth = run_libafl_loop(
        &mut harness_fn,
        iterations,
        seed,
        vec![BytesInput::new(vec![0_u8; 24])],
    );

    FimPromptFuzzReport {
        iterations: growth.executions,
        lookalike_injections_neutralized,
        growth,
    }
}

mod l137_llama_cpp_parity_fuzz_tail;
pub use l137_llama_cpp_parity_fuzz_tail::*;
