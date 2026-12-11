// verification-level: V2
#![forbid(unsafe_code)]
//! `L164.C.1` / `L164.C.3` Gate R tests for the single host sampler chain.
//!
//! * `min_p`, `typical_p` and `mirostat_v2` must shape the options-driven decode path
//!   (`SamplingWorkspace::sample_token_step`), which previously ignored all three.
//! * A schema constraint must never be intersected with an already-truncated candidate set: the
//!   draw follows sample-check-resample, so a grammar-valid token outside the unconstrained
//!   top-k is still reachable with its renormalised probability.
//! * The inline GPU route accepts only device-expressible options.
#![cfg(test)]

use std::sync::Arc;

use fast_rands::{Rand, RomuDuoJrRand};
use flm_engine::{
    CompiledSchema, SchemaConstraint, VocabTokens,
    sampling::{
        HostChainReason, InlineSampler, InlineSamplingPlan, MirostatV2Config, SamplingOptions,
        SamplingParams, SamplingWorkspace,
    },
};

/// Vocabulary of the seeded random-logit fixtures.
const RANDOM_VOCAB: usize = 96;
/// Seed of the random-logit fixture.
const LOGIT_FIXTURE_SEED: u64 = 0x5EED_C164_0001;
/// Half-width of the uniform logit fixture range.
const LOGIT_HALF_RANGE: f32 = 4.0;
/// Denominator mapping a raw 24-bit draw onto `[0, 1)`.
const UNIT_GRID: f32 = 16_777_216.0;
/// Bits dropped from a 64-bit draw to keep 24 mantissa-exact bits.
const UNIT_DISCARD_BITS: u32 = 40;
/// Independent seeded draws per distribution check.
const DRAWS: u32 = 4_000;
/// Base request seed; draw `i` uses `DRAW_SEED_BASE + u64::from(i)`.
const DRAW_SEED_BASE: u64 = 0xC164_0000;
/// Temperature of the stochastic fixtures.
const UNIT_TEMPERATURE: f32 = 1.0;
/// `min_p` threshold of the min-p test.
const MIN_P: f32 = 0.3;
/// `typical_p` mass of the typical test.
const TYPICAL_P: f32 = 0.35;
/// Tiny Mirostat target surprise: `mu = 2 * tau` admits only the top token.
const MIROSTAT_TAU: f32 = 0.01;
/// Mirostat learning rate.
const MIROSTAT_ETA: f32 = 0.1;
/// Minimum fixture mass a truncation must exclude, so an ignored stage is caught by [`DRAWS`] draws.
const MIN_EXCLUDED_MASS: f64 = 0.25;
/// Four-sigma band for a Bernoulli frequency estimated from [`DRAWS`] samples.
const FREQUENCY_SIGMAS: f64 = 4.0;

/// Token ids of the grammar fixture vocabulary.
const TOK_PROSE: u32 = 0;
const TOK_OPEN_BRACE: u32 = 1;
const TOK_NEWLINES_OPEN_BRACE: u32 = 2;
const TOK_CLOSE_BRACE: u32 = 3;
const TOK_EOS: u32 = 4;

/// Logits of the grammar fixture: the refused prose token leads, two valid openers follow.
const PROSE_LOGIT: f32 = 5.0;
const OPEN_BRACE_LOGIT: f32 = 4.0;
const NEWLINES_OPEN_BRACE_LOGIT: f32 = 3.9;
const BACKGROUND_LOGIT: f32 = -2.0;
/// The grammar fixture keeps two tokens per truncation.
const GRAMMAR_TOP_K: usize = 2;

fn seeded_logits(seed: u64, vocab: usize) -> Vec<f32> {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    std::iter::repeat_with(|| {
        let bits = u32::try_from(rng.next() >> UNIT_DISCARD_BITS).expect("24-bit draw");
        let unit = f32::from(u16::try_from(bits >> 8).expect("16-bit high part")).mul_add(
            256.0,
            f32::from(u8::try_from(bits & 0xFF).expect("low byte")),
        ) / UNIT_GRID;
        (2.0 * unit - 1.0) * LOGIT_HALF_RANGE
    })
    .take(vocab)
    .collect()
}

fn softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f64> = logits.iter().map(|&v| f64::from(v - max).exp()).collect();
    let total: f64 = exps.iter().sum();
    exps.iter().map(|e| e / total).collect()
}

fn stochastic_options(seed: u64) -> SamplingOptions {
    SamplingOptions {
        temperature: UNIT_TEMPERATURE,
        seed: Some(seed),
        greedy: false,
        ..SamplingOptions::greedy()
    }
}

fn draw_tokens(base: &[f32], options_for: impl Fn(u64) -> SamplingOptions) -> Vec<u32> {
    let mut ws = SamplingWorkspace::new(base.len());
    (0..DRAWS)
        .map(|i| {
            let mut logits = base.to_vec();
            ws.sample_token_step(
                &mut logits,
                &[],
                &options_for(DRAW_SEED_BASE + u64::from(i)),
                None,
                None,
            )
            .expect("sampling succeeds")
        })
        .collect()
}

fn idx(token: u32) -> usize {
    usize::try_from(token).expect("token id fits usize")
}

#[test]
fn min_p_truncates_the_options_decode_path() {
    let base = seeded_logits(LOGIT_FIXTURE_SEED, RANDOM_VOCAB);
    assert!(base.iter().any(|&v| v != 0.0), "fixture must be non-zero");
    let probs = softmax(&base);
    let max_prob = probs.iter().copied().fold(0.0, f64::max);
    let floor = f64::from(MIN_P) * max_prob;
    let below: f64 = probs.iter().filter(|&&p| p < floor).sum();
    assert!(
        below > MIN_EXCLUDED_MASS,
        "fixture must put mass below min_p, got {below}"
    );

    let tokens = draw_tokens(&base, |seed| SamplingOptions {
        min_p: Some(MIN_P),
        ..stochastic_options(seed)
    });
    for token in tokens {
        assert!(
            probs[idx(token)] >= floor,
            "token {token} (p={}) sampled below min_p floor {floor}",
            probs[idx(token)]
        );
    }
}

/// Independent locally-typical reference: keep the tokens closest to the entropy until `p` mass.
fn typical_survivors(logits: &[f32], p: f32) -> Vec<bool> {
    let probs = softmax(logits);
    let entropy: f64 = probs
        .iter()
        .filter(|&&q| q > 0.0)
        .map(|&q| -q * q.ln())
        .sum();
    let mut order: Vec<usize> = (0..probs.len()).collect();
    order.sort_by(|&a, &b| {
        let da = (-probs[a].ln() - entropy).abs();
        let db = (-probs[b].ln() - entropy).abs();
        da.total_cmp(&db)
            .then_with(|| probs[b].total_cmp(&probs[a]))
    });
    let mut keep = vec![false; probs.len()];
    let mut cumulative = 0.0;
    for token in order {
        keep[token] = true;
        cumulative += probs[token];
        if cumulative >= f64::from(p) {
            break;
        }
    }
    keep
}

#[test]
fn typical_p_truncates_the_options_decode_path() {
    let base = seeded_logits(LOGIT_FIXTURE_SEED ^ 1, RANDOM_VOCAB);
    let keep = typical_survivors(&base, TYPICAL_P);
    let probs = softmax(&base);
    let excluded_mass: f64 = probs
        .iter()
        .zip(&keep)
        .filter(|(_, k)| !**k)
        .map(|(p, _)| p)
        .sum();
    assert!(
        excluded_mass > MIN_EXCLUDED_MASS,
        "fixture must exclude mass, got {excluded_mass}"
    );

    let tokens = draw_tokens(&base, |seed| SamplingOptions {
        typical_p: Some(TYPICAL_P),
        ..stochastic_options(seed)
    });
    for token in tokens {
        assert!(
            keep[idx(token)],
            "token {token} lies outside the typical set"
        );
    }
}

#[test]
fn mirostat_v2_truncates_the_options_decode_path() {
    let base = seeded_logits(LOGIT_FIXTURE_SEED ^ 2, RANDOM_VOCAB);
    let argmax = base
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .expect("non-empty");
    let mut ws = SamplingWorkspace::new(base.len());
    for i in 0..DRAWS {
        let mut logits = base.clone();
        let options = SamplingOptions {
            mirostat_v2: Some(MirostatV2Config {
                tau: MIROSTAT_TAU,
                eta: MIROSTAT_ETA,
            }),
            ..stochastic_options(DRAW_SEED_BASE + u64::from(i))
        };
        let token = ws
            .sample_token_step(&mut logits, &[], &options, None, None)
            .expect("sampling succeeds");
        assert_eq!(
            idx(token),
            argmax,
            "mirostat with tiny tau keeps only the top token"
        );
    }
    assert!(
        ws.pipeline.mirostat_mu.is_finite(),
        "mirostat state must be initialised and updated by the decode path"
    );
}

fn grammar_vocab() -> Arc<VocabTokens> {
    Arc::new(VocabTokens::from_strings(
        vec![
            " prose".to_owned(),
            "{".to_owned(),
            "\n\n{".to_owned(),
            "}".to_owned(),
            "<|endoftext|>".to_owned(),
        ],
        TOK_EOS,
    ))
}

fn root_json_constraint() -> SchemaConstraint {
    let constraint =
        SchemaConstraint::with_vocab_tokens(CompiledSchema::json_object(), grammar_vocab());
    constraint.sync_history(&[]).expect("initialise constraint");
    assert!(!constraint.is_token_allowed(TOK_PROSE));
    assert!(constraint.is_token_allowed(TOK_OPEN_BRACE));
    assert!(constraint.is_token_allowed(TOK_NEWLINES_OPEN_BRACE));
    assert!(!constraint.is_token_allowed(TOK_CLOSE_BRACE));
    constraint
}

fn grammar_logits() -> Vec<f32> {
    let mut logits = vec![BACKGROUND_LOGIT; grammar_vocab().vocab_size()];
    logits[idx(TOK_PROSE)] = PROSE_LOGIT;
    logits[idx(TOK_OPEN_BRACE)] = OPEN_BRACE_LOGIT;
    logits[idx(TOK_NEWLINES_OPEN_BRACE)] = NEWLINES_OPEN_BRACE_LOGIT;
    logits
}

fn two_way(a: f32, b: f32) -> f64 {
    let ea = f64::from(a).exp();
    ea / (ea + f64::from(b).exp())
}

/// Sample-check-resample: P(newline-brace) = P(prose leads the top-2 draw) * P(newline-brace among
/// the grammar-masked top-2). Intersecting the grammar with the truncated top-2 gives 0.
#[test]
fn grammar_resample_reaches_valid_tokens_outside_the_truncated_set() {
    let constraint = root_json_constraint();
    let base = grammar_logits();
    let mut ws = SamplingWorkspace::new(base.len());
    let mut newline_brace = 0u32;
    for i in 0..DRAWS {
        let mut logits = base.clone();
        let options = SamplingOptions {
            top_k: Some(GRAMMAR_TOP_K),
            ..stochastic_options(DRAW_SEED_BASE + u64::from(i))
        };
        let token = ws
            .sample_token_step(&mut logits, &[], &options, Some(&constraint), None)
            .expect("constrained sampling succeeds");
        assert!(
            constraint.is_token_allowed(token),
            "token {token} violates the grammar"
        );
        if token == TOK_NEWLINES_OPEN_BRACE {
            newline_brace += 1;
        }
    }
    let expected = two_way(PROSE_LOGIT, OPEN_BRACE_LOGIT)
        * two_way(NEWLINES_OPEN_BRACE_LOGIT, OPEN_BRACE_LOGIT);
    let observed = f64::from(newline_brace) / f64::from(DRAWS);
    let sigma = (expected * (1.0 - expected) / f64::from(DRAWS)).sqrt();
    assert!(
        (observed - expected).abs() <= FREQUENCY_SIGMAS * sigma,
        "P(newline brace) observed {observed}, expected {expected} ± {}",
        FREQUENCY_SIGMAS * sigma
    );
}

#[test]
fn grammar_admitting_no_finite_candidate_is_a_typed_error() {
    let constraint = root_json_constraint();
    let mut logits = vec![f32::NEG_INFINITY; grammar_vocab().vocab_size()];
    logits[idx(TOK_PROSE)] = PROSE_LOGIT;
    logits[idx(TOK_CLOSE_BRACE)] = OPEN_BRACE_LOGIT;
    let mut ws = SamplingWorkspace::new(logits.len());
    let result = ws.sample_token_step(
        &mut logits,
        &[],
        &stochastic_options(DRAW_SEED_BASE),
        Some(&constraint),
        None,
    );
    assert!(
        matches!(result, Err(flm_common::Error::Config(_))),
        "dead-end grammar must fail with a typed Config error, got {result:?}"
    );
}

/// The extended chain used to mask the grammar after top-k, leaving no candidate.
#[test]
fn extended_chain_applies_grammar_before_truncation() {
    let constraint = root_json_constraint();
    let mut ws = SamplingWorkspace::new(grammar_vocab().vocab_size());
    let params = SamplingParams {
        temperature: UNIT_TEMPERATURE,
        top_k: Some(1),
        min_p: Some(MIN_P),
        seed: Some(DRAW_SEED_BASE),
        ..SamplingParams::default()
    }
    .with_schema_constraint(constraint);
    let mut logits = grammar_logits();
    let out = ws
        .sample_token_with_output(&mut logits, &[], &params)
        .expect("extended constrained sampling succeeds");
    assert_eq!(out.token_id.get(), TOK_OPEN_BRACE);
}

#[test]
fn inline_gpu_route_accepts_only_device_expressible_options() {
    let stochastic = SamplingOptions {
        temperature: 0.8,
        top_k: Some(16),
        top_p: Some(0.9),
        repetition_penalty: Some(1.2),
        seed: Some(7),
        greedy: false,
        ..SamplingOptions::greedy()
    };
    let plan = InlineSamplingPlan::from_options(&stochastic, false).expect("plan");
    assert!(matches!(plan.sampler, InlineSampler::DeviceStochastic(p) if p.top_k == 16));
    assert_eq!(plan.repetition_penalty, Some(1.2));
    assert!(plan.fast_token_readback(true));

    for (options, reason) in [
        (
            SamplingOptions {
                min_p: Some(MIN_P),
                ..stochastic
            },
            HostChainReason::MinP,
        ),
        (
            SamplingOptions {
                typical_p: Some(TYPICAL_P),
                ..stochastic
            },
            HostChainReason::TypicalP,
        ),
        (
            SamplingOptions {
                mirostat_v2: Some(MirostatV2Config::default()),
                ..stochastic
            },
            HostChainReason::MirostatV2,
        ),
    ] {
        let plan = InlineSamplingPlan::from_options(&options, false).expect("plan");
        assert_eq!(plan.sampler, InlineSampler::HostChain(reason));
        assert_eq!(
            plan.repetition_penalty, None,
            "host chain applies its own penalties"
        );
        assert!(!plan.samples_on_device());
        assert!(!plan.fast_token_readback(false));
    }

    let greedy_min_p = SamplingOptions {
        min_p: Some(MIN_P),
        ..SamplingOptions::greedy()
    };
    let plan = InlineSamplingPlan::from_options(&greedy_min_p, false).expect("plan");
    assert_eq!(
        plan.sampler,
        InlineSampler::DeviceArgmax,
        "argmax ignores truncation"
    );

    let plan = InlineSamplingPlan::from_options(&stochastic, true).expect("plan");
    assert_eq!(
        plan.sampler,
        InlineSampler::HostChain(HostChainReason::RawLogitsRequired)
    );
}
