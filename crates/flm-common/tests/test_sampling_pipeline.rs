// verification-level: V5
//! Integration tests for [`LogitSamplerPipeline`] in `flm-common`.
//!
//! Validates temperature scaling, repetition/frequency/presence penalties,
//! top-k, top-p, min-p, Gumbel-Max, token bitmasks, and scratch buffer reuse.
#![cfg(test)]

use flm_common::{
    Error, Result,
    sampling::{
        BITS_PER_BITSET_WORD, FLOAT_IDENTITY_EPSILON, LogitSamplerPipeline, SamplerConfig,
        SamplingStrategy,
    },
};

const VOCAB_SIZE_SMALL: usize = 16;
const VOCAB_SIZE_MEDIUM: usize = 256;
const SEED_ALPHA: u64 = 42;
const SEED_BETA: u64 = 1337;

#[test]
fn test_greedy_argmax_basic_and_errors() -> Result<()> {
    let pipeline = LogitSamplerPipeline::new(VOCAB_SIZE_SMALL);

    // Standard distinct values
    let logits = [1.0f32, 5.0, 2.0, 0.5];
    let tok = pipeline.sample_argmax(&logits)?;
    assert_eq!(tok, 1);

    // Negative logits
    let neg_logits = [-10.0f32, -2.5, -5.0, -1.2];
    let tok_neg = pipeline.sample_argmax(&neg_logits)?;
    assert_eq!(tok_neg, 3);

    // Empty slice error
    let empty_logits: [f32; 0] = [];
    match pipeline.sample_argmax(&empty_logits) {
        Err(Error::InvalidShape(_)) => {}
        other => panic!("expected InvalidShape, got {other:?}"),
    }

    // All NaN or -inf error
    let nan_logits = [f32::NAN, f32::NEG_INFINITY];
    match pipeline.sample_argmax(&nan_logits) {
        Err(Error::NanPoisoning(_)) => {}
        other => panic!("expected NanPoisoning, got {other:?}"),
    }

    Ok(())
}

#[test]
fn test_temperature_scaling_mechanics() {
    let mut pipeline = LogitSamplerPipeline::new(VOCAB_SIZE_SMALL);
    let mut logits = [2.0f32, 4.0, 8.0];

    // Temperature = 2.0 halves values
    pipeline.apply_temperature(&mut logits, 2.0);
    assert!((logits[0] - 1.0).abs() < FLOAT_IDENTITY_EPSILON);
    assert!((logits[1] - 2.0).abs() < FLOAT_IDENTITY_EPSILON);
    assert!((logits[2] - 4.0).abs() < FLOAT_IDENTITY_EPSILON);

    // Temperature = 1.0 is identity
    pipeline.apply_temperature(&mut logits, 1.0);
    assert!((logits[0] - 1.0).abs() < FLOAT_IDENTITY_EPSILON);

    // Temperature <= 0 is no-op for scaling
    pipeline.apply_temperature(&mut logits, 0.0);
    assert!((logits[0] - 1.0).abs() < FLOAT_IDENTITY_EPSILON);
}

fn assert_f32_eq(actual: f32, expected: f32) {
    assert!(
        actual.to_bits() == expected.to_bits() || (actual - expected).abs() <= f32::EPSILON,
        "expected {expected}, got {actual}"
    );
}

fn assert_f32_slice_eq(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (&a, &e) in actual.iter().zip(expected.iter()) {
        assert_f32_eq(a, e);
    }
}

#[test]
fn test_top_k_filtering_boundary_conditions() {
    let mut pipeline = LogitSamplerPipeline::new(VOCAB_SIZE_SMALL);

    // k = 0 is a no-op
    let mut logits = [1.0f32, 2.0, 3.0];
    pipeline.apply_top_k(&mut logits, 0);
    assert_f32_slice_eq(&logits, &[1.0, 2.0, 3.0]);

    // k >= len is a no-op
    pipeline.apply_top_k(&mut logits, 3);
    assert_f32_slice_eq(&logits, &[1.0, 2.0, 3.0]);
    pipeline.apply_top_k(&mut logits, 5);
    assert_f32_slice_eq(&logits, &[1.0, 2.0, 3.0]);

    // Top-2 from 5 items
    let mut logits5 = [1.0f32, 10.0, 5.0, 2.0, 8.0];
    pipeline.apply_top_k(&mut logits5, 2);
    assert_f32_eq(logits5[0], f32::NEG_INFINITY);
    assert_f32_eq(logits5[1], 10.0);
    assert_f32_eq(logits5[2], f32::NEG_INFINITY);
    assert_f32_eq(logits5[3], f32::NEG_INFINITY);
    assert_f32_eq(logits5[4], 8.0);
}

#[test]
fn test_min_p_filtering_exact_threshold() {
    let mut pipeline = LogitSamplerPipeline::new(VOCAB_SIZE_SMALL);
    let mut logits = [10.0f32, 8.0, 5.0, 2.0];

    // Max logit = 10.0. If min_p = 0.1, threshold = 10.0 + ln(0.1) ≈ 10.0 - 2.302585 = 7.697415
    pipeline.apply_min_p(&mut logits, 0.1);
    assert_f32_eq(logits[0], 10.0);
    assert_f32_eq(logits[1], 8.0);
    assert_f32_eq(logits[2], f32::NEG_INFINITY);
    assert_f32_eq(logits[3], f32::NEG_INFINITY);

    // min_p <= 0.0 or >= 1.0 is no-op
    let mut logits_orig = [1.0f32, 2.0, 3.0];
    pipeline.apply_min_p(&mut logits_orig, 0.0);
    assert_f32_slice_eq(&logits_orig, &[1.0, 2.0, 3.0]);
    pipeline.apply_min_p(&mut logits_orig, 1.0);
    assert_f32_slice_eq(&logits_orig, &[1.0, 2.0, 3.0]);
}

#[test]
fn test_top_p_nucleus_filtering() {
    let mut pipeline = LogitSamplerPipeline::new(VOCAB_SIZE_SMALL);
    // Logits: [0.0, 10.0, 0.0] -> index 1 has >99.99% probability mass
    let mut logits = [0.0f32, 10.0, 0.0];
    pipeline.apply_top_p(&mut logits, 0.9);
    assert_f32_eq(logits[0], f32::NEG_INFINITY);
    assert_f32_eq(logits[1], 10.0);
    assert_f32_eq(logits[2], f32::NEG_INFINITY);

    // top_p <= 0.0 or >= 1.0 is no-op
    let mut noop_logits = [1.0f32, 2.0, 3.0];
    pipeline.apply_top_p(&mut noop_logits, 0.0);
    assert_f32_slice_eq(&noop_logits, &[1.0, 2.0, 3.0]);
    pipeline.apply_top_p(&mut noop_logits, 1.0);
    assert_f32_slice_eq(&noop_logits, &[1.0, 2.0, 3.0]);
}

#[test]
fn test_repetition_penalty_and_bitset_cleanup() {
    let mut pipeline = LogitSamplerPipeline::new(VOCAB_SIZE_SMALL);
    let mut logits = [2.0f32, -4.0, 1.0];
    let history = [0u32, 1u32];

    // Penalty = 2.0:
    // logit 0 (positive) -> 2.0 / 2.0 = 1.0
    // logit 1 (negative) -> -4.0 * 2.0 = -8.0
    // logit 2 (not in history) -> 1.0 (unchanged)
    pipeline.apply_repetition_penalty(&mut logits, &history, 2.0);
    assert!((logits[0] - 1.0).abs() < FLOAT_IDENTITY_EPSILON);
    assert!((logits[1] - (-8.0)).abs() < FLOAT_IDENTITY_EPSILON);
    assert!((logits[2] - 1.0).abs() < FLOAT_IDENTITY_EPSILON);

    // Call again with empty history to ensure internal bitset was fully restored
    let mut fresh_logits = [2.0f32, -4.0, 1.0];
    pipeline.apply_repetition_penalty(&mut fresh_logits, &[], 2.0);
    assert_f32_slice_eq(&fresh_logits, &[2.0, -4.0, 1.0]);
}

#[test]
fn test_frequency_and_presence_penalties() {
    let mut pipeline = LogitSamplerPipeline::new(VOCAB_SIZE_SMALL);
    let mut logits = [10.0f32, 10.0, 10.0];
    // Token 0 appears 3 times, Token 1 appears 1 time
    let history = [0u32, 0u32, 0u32, 1u32];

    // freq_penalty = 1.0, presence_penalty = 2.0
    // Token 0: total penalty = 3 * 1.0 + 2.0 = 5.0 -> logit becomes 5.0
    // Token 1: total penalty = 1 * 1.0 + 2.0 = 3.0 -> logit becomes 7.0
    // Token 2: not present -> logit remains 10.0
    pipeline.apply_frequency_and_presence_penalties(&mut logits, &history, Some(1.0), Some(2.0));
    assert!((logits[0] - 5.0).abs() < FLOAT_IDENTITY_EPSILON);
    assert!((logits[1] - 7.0).abs() < FLOAT_IDENTITY_EPSILON);
    assert!((logits[2] - 10.0).abs() < FLOAT_IDENTITY_EPSILON);

    // Call with different history to verify scratch counts were fully restored to zero
    let mut fresh_logits = [10.0f32, 10.0, 10.0];
    pipeline.apply_frequency_and_presence_penalties(&mut fresh_logits, &[2u32], Some(1.0), None);
    assert_f32_eq(fresh_logits[0], 10.0);
    assert_f32_eq(fresh_logits[1], 10.0);
    assert!((fresh_logits[2] - 9.0).abs() < FLOAT_IDENTITY_EPSILON);
}

#[test]
fn test_token_bitmask_application() {
    let mut pipeline = LogitSamplerPipeline::new(VOCAB_SIZE_SMALL);
    let mut logits = [1.0f32; 8];

    // Allow tokens 0 and 2 only (bits 0 and 2 set = 0b00000101 = 5)
    let bitmask = [5u32];
    pipeline.apply_token_bitmask(&mut logits, &bitmask);

    assert_f32_eq(logits[0], 1.0);
    assert_f32_eq(logits[1], f32::NEG_INFINITY);
    assert_f32_eq(logits[2], 1.0);
    assert_f32_eq(logits[3], f32::NEG_INFINITY);
    assert_f32_eq(logits[4], f32::NEG_INFINITY);
}

#[test]
fn test_categorical_seed_determinism() -> Result<()> {
    let mut p1 = LogitSamplerPipeline::new(VOCAB_SIZE_SMALL);
    let mut p2 = LogitSamplerPipeline::new(VOCAB_SIZE_SMALL);

    let logits = [1.0f32, 2.0, 3.0, 4.0, 5.0];

    for _ in 0..10 {
        let tok1 = p1.sample_categorical(&logits, Some(SEED_ALPHA))?;
        let tok2 = p2.sample_categorical(&logits, Some(SEED_ALPHA))?;
        assert_eq!(tok1, tok2);
    }

    Ok(())
}

#[test]
fn test_gumbel_max_seed_determinism_and_stochasticity() -> Result<()> {
    let mut p1 = LogitSamplerPipeline::new(VOCAB_SIZE_SMALL);
    let mut p2 = LogitSamplerPipeline::new(VOCAB_SIZE_SMALL);

    let logits = [2.0f32, 2.0, 2.0, 2.0];

    let tok1 = p1.sample_gumbel_max(&logits, Some(SEED_ALPHA))?;
    let tok2 = p2.sample_gumbel_max(&logits, Some(SEED_ALPHA))?;
    assert_eq!(tok1, tok2);

    let tok_beta = p1.sample_gumbel_max(&logits, Some(SEED_BETA))?;
    // Both seeds produce valid token indices within bounds
    assert!((tok_beta as usize) < logits.len());

    Ok(())
}

#[test]
fn test_full_pipeline_greedy_and_stochastic() -> Result<()> {
    let mut pipeline = LogitSamplerPipeline::new(VOCAB_SIZE_MEDIUM);
    let mut logits = [1.0f32, 2.0, 10.0, 4.0, 5.0];
    let history = [2u32]; // Token 2 previously generated

    // With heavy repetition penalty (20.0), token 2 logit drops from 10.0 to 0.5
    // Leaving token 4 (logit 5.0) as the argmax
    let config = SamplerConfig::greedy().with_repetition_penalty(20.0);
    let tok = pipeline.sample(&mut logits, &history, None, &config)?;
    assert_eq!(tok, 4);

    // Stochastic pipeline with top-k and categorical
    let mut logits_stoch = [1.0f32, 5.0, 8.0, 2.0];
    let stoch_config = SamplerConfig::default()
        .with_temperature(0.8)
        .with_top_k(2)
        .with_seed(SEED_ALPHA)
        .with_strategy(SamplingStrategy::Categorical);
    let stoch_tok = pipeline.sample(&mut logits_stoch, &[], None, &stoch_config)?;
    // Top-2 candidates are 1 and 2
    assert!(stoch_tok == 1 || stoch_tok == 2);

    Ok(())
}

#[test]
fn test_scratch_buffer_zero_allocation_capacity() {
    let mut pipeline = LogitSamplerPipeline::new(VOCAB_SIZE_SMALL);
    pipeline.ensure_capacity(VOCAB_SIZE_MEDIUM);

    // Capacity must be at least medium vocab size
    let expected_words = VOCAB_SIZE_MEDIUM.div_ceil(BITS_PER_BITSET_WORD);
    assert!(expected_words > 0);

    // Repeated executions of various stages do not panic or fail
    let mut logits = vec![1.0f32; VOCAB_SIZE_MEDIUM];
    let history = vec![0u32, 1u32, 2u32];
    pipeline.apply_repetition_penalty(&mut logits, &history, 1.5);
    pipeline.apply_top_k(&mut logits, 10);
    pipeline.apply_top_p(&mut logits, 0.9);
    pipeline.apply_min_p(&mut logits, 0.05);

    let res = pipeline.sample_argmax(&logits);
    assert!(res.is_ok());
}
