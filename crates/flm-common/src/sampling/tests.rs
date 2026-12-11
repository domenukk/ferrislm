use fast_rands::{Rand, RomuDuoJrRand};

use super::{
    AdaptivePConfig, BITS_PER_BITSET_WORD, ChainExecutionMode, ChainStepContext, DryConfig,
    LogitSamplerPipeline, MAX_TOP_LOGPROBS, MirostatV2Config, SampleOutput, SamplerStage,
    SamplingParams, SamplingStrategy, TempExtConfig, XtcConfig, compute_dry_penalties,
    compute_logprobs, f64_to_f32_lossy, mask_below, uniform_open01_from_u64,
};
use crate::{Error, Result, TokenId};

const TINY_LOGIT_DRAWS: usize = 100_000;
const GUMBEL_DRAWS: usize = 10_000;
const LARGE_VOCAB_LEN: usize = 131_072;
const HIGH_GROUP_LEN: usize = 2_048;

#[test]
fn sample_categorical_tiny_prob_token0_never_spuriously_sampled() {
    for raw in [
        0_u64,
        1,
        0x7FFF_FFFF_FFFF_FFFF,
        0xFFFF_FE00_0000_0000,
        u64::MAX,
    ] {
        let u = uniform_open01_from_u64(raw);
        assert!(
            u > 0.0_f32 && u < 1.0_f32,
            "uniform_open01_from_u64({raw:#x}) must lie strictly in (0, 1), got {u}"
        );
    }

    let logits = [-80.0_f32, 0.0_f32];
    let mut pipeline = LogitSamplerPipeline::new(logits.len());
    pipeline.set_seed(0x5EED_CAFE_1234_5678);
    let mut token_zero_hits = 0_usize;
    for _ in 0..TINY_LOGIT_DRAWS {
        let tok = pipeline
            .sample_categorical(&logits, None)
            .expect("valid categorical logits");
        if tok == 0 {
            token_zero_hits += 1;
        }
    }
    assert_eq!(
        token_zero_hits, 0,
        "token 0 (logit -80.0, p ~ 1.8e-35) must never be sampled in {TINY_LOGIT_DRAWS} draws"
    );

    let mut gumbel_zero_hits = 0_usize;
    for _ in 0..GUMBEL_DRAWS {
        let tok = pipeline
            .sample_gumbel_max(&logits, None)
            .expect("valid gumbel-max logits");
        if tok == 0 {
            gumbel_zero_hits += 1;
        }
    }
    assert_eq!(
        gumbel_zero_hits, 0,
        "token 0 (logit -80.0) must never be selected by Gumbel-Max in {GUMBEL_DRAWS} draws"
    );
}

#[test]
fn apply_temp_ext_uses_unclamped_131072_vocab_entropy_denominator() {
    let mut logits = vec![2.0_f32; LARGE_VOCAB_LEN];
    for slot in logits.iter_mut().take(HIGH_GROUP_LEN) {
        *slot = 4.0_f32;
    }

    let low_count = LARGE_VOCAB_LEN - HIGH_GROUP_LEN;
    let e_low = f64::from((-2.0_f32).exp());
    let high_f64 = f64::from(u32::try_from(HIGH_GROUP_LEN).expect("fits u32"));
    let low_f64 = f64::from(u32::try_from(low_count).expect("fits u32"));
    let vocab_f64 = f64::from(u32::try_from(LARGE_VOCAB_LEN).expect("fits u32"));
    let sum_exp = high_f64 + low_f64 * e_low;
    let p_high = 1.0_f64 / sum_exp;
    let p_low = e_low / sum_exp;
    let entropy = -(high_f64 * p_high * p_high.ln() + low_f64 * p_low * p_low.ln());
    let norm_h = entropy / vocab_f64.ln();
    let expected_temp = f64_to_f32_lossy(0.5_f64 + norm_h, 1.0_f32);
    let expected_high_logit = 4.0_f32 / expected_temp;

    let mut pipeline = LogitSamplerPipeline::new(LARGE_VOCAB_LEN);
    pipeline.apply_temp_ext(
        &mut logits,
        1.0_f32,
        Some(TempExtConfig {
            delta: 0.5_f32,
            exponent: 1.0_f32,
        }),
    );

    assert!(
        (logits[0] - expected_high_logit).abs() < 1.0e-4,
        "expected logits[0] ~ {expected_high_logit} with ln(131_072) denominator, got {}",
        logits[0]
    );
}

#[test]
fn f64_to_f32_lossy_handles_non_finite_overflow_and_ties_to_even() {
    assert_eq!(
        f64_to_f32_lossy(f64::NAN, 0.7_f32).to_bits(),
        0.7_f32.to_bits()
    );
    assert_eq!(
        f64_to_f32_lossy(f64::INFINITY, 0.7_f32).to_bits(),
        0.7_f32.to_bits()
    );
    assert_eq!(
        f64_to_f32_lossy(f64::NEG_INFINITY, 0.7_f32).to_bits(),
        0.7_f32.to_bits()
    );
    assert_eq!(
        f64_to_f32_lossy(f64::MAX, 0.9_f32).to_bits(),
        0.9_f32.to_bits()
    );
    assert_eq!(
        f64_to_f32_lossy(-0.0_f64, 1.0_f32).to_bits(),
        (-0.0_f32).to_bits()
    );

    let tie_even = 1.0_f64 + f64::from_bits(0x3E70_0000_0000_0000);
    assert_eq!(
        f64_to_f32_lossy(tie_even, 0.0_f32).to_bits(),
        1.0_f32.to_bits()
    );

    let odd_base = f64::from(f32::from_bits(0x3F80_0001));
    let tie_odd = odd_base + f64::from_bits(0x3E70_0000_0000_0000);
    assert_eq!(
        f64_to_f32_lossy(tie_odd, 0.0_f32).to_bits(),
        f32::from_bits(0x3F80_0002).to_bits()
    );

    let subnormal_min = f64::from(f32::from_bits(1));
    assert_eq!(f64_to_f32_lossy(subnormal_min, 0.0_f32).to_bits(), 1_u32);
}

#[test]
fn apply_dry_in_place_matches_compute_dry_penalties_and_reuses_scratch() {
    let cfg = DryConfig {
        multiplier: 1.25_f32,
        base: 1.75_f32,
        allowed_length: 2,
        penalty_last_n: 48,
        seq_breakers: vec![99, 100],
    };
    let cases: [&[u32]; 5] = [
        // 1. last_tok is in seq_breakers -> O(B) early return, zero penalties.
        &[10, 20, 99, 30, 10, 20, 99],
        // 2. Repetitive n-grams with distinct continuations and varying match lengths.
        &[
            10, 20, 30, 40, 5, 10, 20, 30, 50, 10, 20, 30, 40, 10, 20, 30,
        ],
        // 3. Breaker inside earlier suffix stops match growth across breaker.
        &[7, 99, 8, 9, 12, 7, 99, 8, 9],
        // 4. Long run of identical tokens + out-of-vocab token ID (9999).
        &[7, 7, 7, 7, 7, 7, 7, 9999, 7, 7, 7, 7, 7],
        // 5. Window shorter than allowed_length + 1.
        &[10, 20],
    ];

    let mut pipeline = LogitSamplerPipeline::new(128);
    let mut base_logits: Vec<f32> = (0..128_u16).map(|i| f32::from(i) * 0.125 - 4.0).collect();
    base_logits[3] = f32::NEG_INFINITY;
    base_logits[4] = f32::NAN;

    let cap_counts_before = pipeline.token_counts.capacity();
    let cap_touched_before = pipeline.touched_indices.capacity();

    for history in cases {
        let mut expected = base_logits.clone();
        for (tok, delta) in compute_dry_penalties(history, &cfg) {
            let idx = usize::try_from(tok.get()).expect("token id fits usize");
            if let Some(slot) = expected.get_mut(idx)
                && slot.is_finite()
            {
                *slot -= delta;
            }
        }

        let mut actual = base_logits.clone();
        pipeline.apply_dry_in_place(&mut actual, history, &cfg);

        for (i, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "apply_dry_in_place mismatch at token {i} for history {history:?}: got {got}, want {want}"
            );
        }
        assert!(
            pipeline.token_counts.iter().all(|&c| c == 0),
            "token_counts scratch must be fully zeroed after apply_dry_in_place"
        );
        assert!(
            pipeline.touched_indices.is_empty(),
            "touched_indices scratch must be empty after apply_dry_in_place"
        );
    }

    assert_eq!(pipeline.token_counts.capacity(), cap_counts_before);
    assert_eq!(pipeline.touched_indices.capacity(), cap_touched_before);
}

#[test]
fn apply_penalties_fused_matches_separate_repetition_frequency_and_presence_bit_identically() {
    struct PenaltyCase {
        rep: Option<f32>,
        freq: Option<f32>,
        pres: Option<f32>,
    }

    let base = vec![
        3.5_f32,
        -2.25,
        0.0,
        5e-7,
        -5e-7,
        1.25,
        -0.5,
        f32::NEG_INFINITY,
        f32::NAN,
        4.0,
    ];
    let history = [0_u32, 1, 2, 0, 0, 3, 4, 5, 5, 7, 8, 999];
    let configs = [
        PenaltyCase {
            rep: Some(1.15_f32),
            freq: Some(0.25_f32),
            pres: Some(0.4_f32),
        },
        PenaltyCase {
            rep: Some(1.2),
            freq: None,
            pres: Some(0.3),
        },
        PenaltyCase {
            rep: Some(1.2),
            freq: Some(0.1),
            pres: None,
        },
        PenaltyCase {
            rep: Some(1.0),
            freq: Some(0.2),
            pres: Some(0.5),
        },
        PenaltyCase {
            rep: None,
            freq: Some(0.15),
            pres: Some(0.25),
        },
        PenaltyCase {
            rep: Some(1.3),
            freq: None,
            pres: None,
        },
        PenaltyCase {
            rep: Some(1.0),
            freq: Some(0.0),
            pres: Some(0.0),
        },
    ];

    let mut fused_pipe = LogitSamplerPipeline::new(base.len());
    let mut seq_pipe = LogitSamplerPipeline::new(base.len());

    for PenaltyCase { rep, freq, pres } in configs {
        let mut fused = base.clone();
        let mut sequential = base.clone();

        fused_pipe.apply_penalties(&mut fused, &history, rep, freq, pres);
        if let Some(r) = rep {
            seq_pipe.apply_repetition_penalty(&mut sequential, &history, r);
        }
        seq_pipe.apply_frequency_and_presence_penalties(&mut sequential, &history, freq, pres);

        for (i, (&got, &want)) in fused.iter().zip(&sequential).enumerate() {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "fused apply_penalties mismatch at idx {i} for ({rep:?}, {freq:?}, {pres:?}): got {got}, want {want}"
            );
        }
        assert!(
            fused_pipe.token_counts.iter().all(|&c| c == 0),
            "token_counts must be zeroed after fused apply_penalties"
        );
        assert!(
            fused_pipe.touched_indices.is_empty(),
            "touched_indices must be cleared after fused apply_penalties"
        );
    }
}

const COMPACT_PARITY_VOCAB: usize = 2_048;
const COMPACT_LARGE_VOCAB: usize = 152_064;
const COMPACT_LOGIT_SEED: u64 = 0xC04B_AC70_0001;
const COMPACT_SEED_STRIDE: u64 = 0x0001_0003;
const COMPACT_GOLDEN_STEP: u64 = 0x9E37_79B9_7F4A_7C15;

fn seeded_test_logits(seed: u64, len: usize) -> Vec<f32> {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    let mut out = Vec::with_capacity(len);
    for idx in 0..len {
        let raw = u16::try_from(rng.next() & 0x3FFF).expect("14-bit value fits u16");
        let base = f32::from(raw) * (1.0_f32 / 1_024.0_f32) - 8.0_f32;
        let spiked = if idx % 97 == 0 { base + 4.5_f32 } else { base };
        out.push(spiked);
    }
    out
}

fn reference_apply_top_k_select_nth(logits: &mut [f32], k: usize) {
    if k == 0 || k >= logits.len() {
        return;
    }
    let mut vals: Vec<f32> = logits
        .iter()
        .copied()
        .filter(|&val| !val.is_nan() && val > f32::NEG_INFINITY)
        .collect();
    if vals.len() <= k {
        return;
    }
    let target_idx = vals.len() - k;
    vals.select_nth_unstable_by(target_idx, |a, b| {
        a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
    });
    mask_below(logits, vals[target_idx]);
}

fn run_full_vocab_reference_sample(
    pipeline: &mut LogitSamplerPipeline,
    logits: &mut [f32],
    history: &[u32],
    bitmask: Option<&[u32]>,
    config: &SamplingParams,
) -> Result<SampleOutput> {
    if logits.is_empty() {
        return Err(Error::InvalidShape("Logits slice is empty".to_owned()));
    }
    if let Some(seed) = config.seed {
        let hist_len = u64::try_from(history.len()).expect("history len fits u64");
        let step_seed = if history.is_empty() {
            seed
        } else {
            seed.wrapping_add(hist_len)
                .wrapping_mul(COMPACT_GOLDEN_STEP)
        };
        pipeline.set_seed(step_seed);
    }
    let is_greedy = config.is_greedy();
    let want_logprobs = config.logprobs || config.top_logprobs.is_some_and(|n| n > 0);
    let top_n = config.top_logprobs.map_or(0, |n| n.min(MAX_TOP_LOGPROBS));
    let mut pre_filter_logits: Option<Vec<f32>> = None;
    let mut executed_stages = Vec::with_capacity(SamplerStage::DEFAULT_CHAIN.len());
    let ctx = ChainStepContext {
        history,
        bitmask,
        config,
        is_greedy,
    };

    for &stage in config.effective_chain() {
        if want_logprobs && pre_filter_logits.is_none() && stage.is_truncation() {
            pre_filter_logits = Some(logits.to_vec());
        }
        let ran = if stage == SamplerStage::TopK && !is_greedy {
            if let Some(k) = config.top_k {
                reference_apply_top_k_select_nth(logits, k);
                true
            } else {
                false
            }
        } else {
            pipeline.run_stage(stage, logits, ctx)
        };
        if ran {
            if stage == SamplerStage::TempExt
                && let Some(saved) = &mut pre_filter_logits
            {
                pipeline.apply_temp_ext(saved, config.temperature, config.temp_ext);
            }
            executed_stages.push(stage);
        }
    }

    let raw_tok = if is_greedy {
        pipeline.sample_argmax(logits)?
    } else {
        match config.strategy {
            SamplingStrategy::Greedy => pipeline.sample_argmax(logits)?,
            SamplingStrategy::Categorical => pipeline.sample_categorical(logits, None)?,
            SamplingStrategy::GumbelMax => pipeline.sample_gumbel_max(logits, None)?,
        }
    };
    let token_id = TokenId::new(raw_tok);
    let (logprob, top_logprobs) = if want_logprobs {
        let src = if logits.iter().filter(|val| val.is_finite()).count() < top_n.max(1) {
            pre_filter_logits.as_deref().unwrap_or(logits)
        } else {
            logits
        };
        let (lp, top) = compute_logprobs(src, token_id, top_n);
        (Some(lp), top)
    } else {
        (None, Vec::new())
    };
    Ok(SampleOutput {
        token_id,
        logprob,
        top_logprobs,
        executed_stages,
    })
}

fn assert_sample_outputs_bit_identical(actual: &SampleOutput, expected: &SampleOutput, ctx: &str) {
    assert_eq!(
        actual.token_id, expected.token_id,
        "token_id mismatch: {ctx}"
    );
    assert_eq!(
        actual.executed_stages, expected.executed_stages,
        "executed_stages mismatch: {ctx}"
    );
    assert_eq!(
        actual.logprob.map(f32::to_bits),
        expected.logprob.map(f32::to_bits),
        "logprob mismatch: {ctx}"
    );
    assert_eq!(
        actual.top_logprobs.len(),
        expected.top_logprobs.len(),
        "top_logprobs len mismatch: {ctx}"
    );
    for (got, want) in actual.top_logprobs.iter().zip(&expected.top_logprobs) {
        assert_eq!(got.0, want.0, "top_logprobs token mismatch: {ctx}");
        assert_eq!(
            got.1.to_bits(),
            want.1.to_bits(),
            "top_logprobs value mismatch: {ctx}"
        );
    }
}

#[test]
fn compact_top_k_matches_full_vocab_reference_across_stages_and_seeds() {
    let base_logits = seeded_test_logits(COMPACT_LOGIT_SEED, COMPACT_PARITY_VOCAB);
    let history = [0_u32, 97, 194, 97, 388, 512];
    let mut bitmask = vec![u32::MAX; COMPACT_PARITY_VOCAB.div_ceil(BITS_PER_BITSET_WORD)];
    bitmask[0] = 0xAAAA_AAAA_u32;

    let cases = [
        // 1. Standard top_k + top_p + temperature (Categorical)
        SamplingParams {
            temperature: 0.75,
            top_k: Some(40),
            top_p: Some(0.9),
            repetition_penalty: Some(1.15),
            strategy: SamplingStrategy::Categorical,
            logprobs: true,
            top_logprobs: Some(5),
            ..SamplingParams::default()
        },
        // 2. top_k + min_p + typical_p + temperature (Categorical)
        SamplingParams {
            temperature: 0.85,
            top_k: Some(64),
            typical_p: Some(0.85),
            min_p: Some(0.05),
            strategy: SamplingStrategy::Categorical,
            logprobs: true,
            top_logprobs: Some(8),
            ..SamplingParams::default()
        },
        // 3. Full extended chain: top_k + typical + top_p + min_p + xtc + temp_ext + adaptive_p + mirostat_v2 + grammar + infill
        SamplingParams {
            temperature: 0.9,
            top_k: Some(128),
            typical_p: Some(0.92),
            top_p: Some(0.95),
            min_p: Some(0.02),
            repetition_penalty: Some(1.1),
            frequency_penalty: Some(0.08),
            presence_penalty: Some(0.04),
            xtc_config: Some(XtcConfig {
                probability: 0.65,
                threshold: 0.15,
            }),
            temp_ext: Some(TempExtConfig {
                delta: 0.25,
                exponent: 1.0,
            }),
            adaptive_p: Some(AdaptivePConfig {
                target: 0.55,
                decay: 0.9,
            }),
            mirostat_v2: Some(MirostatV2Config { tau: 4.0, eta: 0.1 }),
            infill_eog_tokens: vec![97, 194],
            logprobs: true,
            top_logprobs: Some(6),
            strategy: SamplingStrategy::Categorical,
            ..SamplingParams::default()
        },
        // 4. Gumbel-Max with top_k = 16 and top_p + min_p
        SamplingParams {
            temperature: 0.6,
            top_k: Some(16),
            top_p: Some(0.85),
            min_p: Some(0.03),
            strategy: SamplingStrategy::GumbelMax,
            logprobs: true,
            top_logprobs: Some(20),
            ..SamplingParams::default()
        },
        // 5. top_k = 1 triggers logprob fallback to pre_filter_logits when top_logprobs > 1
        SamplingParams {
            temperature: 0.7,
            top_k: Some(1),
            top_p: Some(0.9),
            min_p: Some(0.1),
            logprobs: true,
            top_logprobs: Some(5),
            strategy: SamplingStrategy::Categorical,
            ..SamplingParams::default()
        },
        // 6. Custom chain placing Penalties after TopK (must materialize cleanly) + double TopK
        SamplingParams {
            temperature: 0.8,
            top_k: Some(32),
            top_p: Some(0.9),
            repetition_penalty: Some(1.2),
            sampler_chain: vec![
                SamplerStage::TopK,
                SamplerStage::TopK,
                SamplerStage::TopP,
                SamplerStage::Penalties,
                SamplerStage::TempExt,
                SamplerStage::Dist,
            ],
            strategy: SamplingStrategy::Categorical,
            ..SamplingParams::default()
        },
    ];

    for (case_idx, base_cfg) in cases.iter().enumerate() {
        let mut compact_pipe = LogitSamplerPipeline::new(COMPACT_PARITY_VOCAB);
        let mut ref_pipe = LogitSamplerPipeline::new(COMPACT_PARITY_VOCAB);

        for step in 0..8_u64 {
            let mut cfg = base_cfg.clone();
            cfg.seed = Some(0xABCD_0000 + step.wrapping_mul(COMPACT_SEED_STRIDE));

            let mut compact_logits = base_logits.clone();
            let mut ref_logits = base_logits.clone();
            let mask_arg = if case_idx == 2 {
                Some(bitmask.as_slice())
            } else {
                None
            };

            let compact_out = compact_pipe
                .sample_with_output(&mut compact_logits, &history, mask_arg, &cfg)
                .expect("compact sample_with_output must succeed");
            let ref_out = run_full_vocab_reference_sample(
                &mut ref_pipe,
                &mut ref_logits,
                &history,
                mask_arg,
                &cfg,
            )
            .expect("reference sample_with_output must succeed");

            let label = format!("case={case_idx} step={step}");
            assert_sample_outputs_bit_identical(&compact_out, &ref_out, &label);
            assert_eq!(
                compact_pipe.mirostat_mu.to_bits(),
                ref_pipe.mirostat_mu.to_bits(),
                "mirostat_mu diverged: {label}"
            );
            assert_eq!(
                compact_pipe.adaptive_p_ema.to_bits(),
                ref_pipe.adaptive_p_ema.to_bits(),
                "adaptive_p_ema diverged: {label}"
            );
        }
    }
}

#[test]
fn compact_top_k_edge_cases_ties_and_special_floats() {
    struct EdgeCaseFixture {
        name: &'static str,
        logits: Vec<f32>,
        top_k: usize,
        temperature: f32,
    }

    let edge_vectors = [
        EdgeCaseFixture {
            name: "ties_at_threshold",
            logits: vec![1.0, 5.0, 2.0, 2.0, 2.0, 0.5],
            top_k: 2,
            temperature: 0.8,
        },
        EdgeCaseFixture {
            name: "all_equal",
            logits: vec![1.5, 1.5, 1.5, 1.5, 1.5, 1.5],
            top_k: 3,
            temperature: 0.8,
        },
        EdgeCaseFixture {
            name: "signed_zeros",
            logits: vec![-0.0, 0.0, -0.0, -1.0, -2.0],
            top_k: 2,
            temperature: 0.8,
        },
        EdgeCaseFixture {
            name: "pos_inf_and_finite",
            logits: vec![f32::INFINITY, 2.0, 1.0, 0.5, f32::NAN],
            top_k: 2,
            temperature: 0.8,
        },
        EdgeCaseFixture {
            name: "fewer_than_k_finite",
            logits: vec![f32::NEG_INFINITY, 3.0, f32::NAN, 1.0, f32::NEG_INFINITY],
            top_k: 4,
            temperature: 0.8,
        },
        EdgeCaseFixture {
            name: "exact_k_finite_with_tail_neginf",
            logits: vec![f32::NEG_INFINITY, 4.0, 2.0, f32::NEG_INFINITY, f32::NAN],
            top_k: 2,
            temperature: 0.8,
        },
        EdgeCaseFixture {
            name: "large_negative_finite",
            logits: vec![-1.0e30_f32, -1.0e30, -1.0e30, f32::NEG_INFINITY],
            top_k: 1,
            temperature: 0.8,
        },
        EdgeCaseFixture {
            name: "f32_min_unit_temp",
            logits: vec![f32::MIN, f32::MIN, f32::MIN, f32::NEG_INFINITY],
            top_k: 1,
            temperature: 1.0,
        },
    ];

    for fixture in &edge_vectors {
        let mut pipe_heap = LogitSamplerPipeline::new(fixture.logits.len());
        let mut got_topk = fixture.logits.clone();
        let mut want_topk = fixture.logits.clone();
        pipe_heap.apply_top_k(&mut got_topk, fixture.top_k);
        reference_apply_top_k_select_nth(&mut want_topk, fixture.top_k);
        for (idx, (&got, &want)) in got_topk.iter().zip(&want_topk).enumerate() {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "apply_top_k mismatch on {} idx={idx}: got {got}, want {want}",
                fixture.name
            );
        }

        let cfg = SamplingParams {
            temperature: fixture.temperature,
            top_k: Some(fixture.top_k),
            top_p: Some(0.9),
            min_p: Some(0.05),
            seed: Some(0x5EED_E001),
            strategy: SamplingStrategy::Categorical,
            ..SamplingParams::default()
        };
        let mut compact_pipe = LogitSamplerPipeline::new(fixture.logits.len());
        let mut ref_pipe = LogitSamplerPipeline::new(fixture.logits.len());
        let mut compact_logits = fixture.logits.clone();
        let mut ref_logits = fixture.logits.clone();
        let compact_out = compact_pipe
            .sample_with_output(&mut compact_logits, &[], None, &cfg)
            .expect("compact edge case must succeed");
        let ref_out =
            run_full_vocab_reference_sample(&mut ref_pipe, &mut ref_logits, &[], None, &cfg)
                .expect("reference edge case must succeed");
        assert_sample_outputs_bit_identical(&compact_out, &ref_out, fixture.name);
    }
}

#[test]
fn compact_top_k_modes_nan_and_large_vocab_zero_alloc() {
    // 1. Greedy (temperature == 0.0), top_k == 0, top_k == None, top_k >= vocab stay FullVocab
    let base = seeded_test_logits(COMPACT_LOGIT_SEED ^ 0x55, 64);
    let mut pipe = LogitSamplerPipeline::new(base.len());
    let full_vocab_cases = [
        SamplingParams::greedy().with_top_k(8),
        SamplingParams {
            temperature: 0.7,
            top_k: None,
            top_p: Some(0.9),
            ..SamplingParams::default()
        },
        SamplingParams {
            temperature: 0.7,
            top_k: Some(0),
            top_p: Some(0.9),
            ..SamplingParams::default()
        },
        SamplingParams {
            temperature: 0.7,
            top_k: Some(base.len()),
            top_p: Some(0.9),
            ..SamplingParams::default()
        },
        SamplingParams {
            temperature: 0.7,
            top_k: Some(base.len() + 10),
            top_p: Some(0.9),
            ..SamplingParams::default()
        },
    ];
    for cfg in &full_vocab_cases {
        let mut work = base.clone();
        let summary = pipe.apply_chain_compact(&mut work, &[], None, cfg);
        assert_eq!(summary.mode, ChainExecutionMode::FullVocab);
        assert_eq!(pipe.compact_candidates().len(), 0);
    }

    // 2. All -inf / NaN returns NanPoisoning even when compact top-K activates
    let mut nan_logits = vec![f32::NEG_INFINITY, f32::NAN, f32::NEG_INFINITY, f32::NAN];
    let nan_cfg = SamplingParams {
        temperature: 0.8,
        top_k: Some(2),
        seed: Some(7),
        strategy: SamplingStrategy::Categorical,
        ..SamplingParams::default()
    };
    let nan_res = pipe.sample_with_output(&mut nan_logits, &[], None, &nan_cfg);
    assert!(
        matches!(nan_res, Err(Error::NanPoisoning(_))),
        "expected NanPoisoning on all-NaN/-inf logits, got {nan_res:?}"
    );

    // 3. Verify compact activation, ascending token_id invariant, and zero steady-state allocations
    let mut large_pipe = LogitSamplerPipeline::new(COMPACT_LARGE_VOCAB);
    let large_base = seeded_test_logits(COMPACT_LOGIT_SEED ^ 0x99, COMPACT_LARGE_VOCAB);
    let large_cfg = SamplingParams {
        temperature: 0.7,
        top_k: Some(50),
        top_p: Some(0.9),
        min_p: Some(0.05),
        seed: Some(42),
        strategy: SamplingStrategy::Categorical,
        ..SamplingParams::default()
    };
    let mut warmup_logits = large_base.clone();
    let warm_summary = large_pipe.apply_chain_compact(&mut warmup_logits, &[], None, &large_cfg);
    assert_eq!(warm_summary.mode, ChainExecutionMode::CompactCandidates);
    assert_ne!(large_pipe.compact_candidates().len(), 0);
    assert!(large_pipe.compact_candidates().len() <= 50);
    assert!(
        large_pipe
            .compact_candidates()
            .windows(2)
            .all(|pair| pair[0].token_id < pair[1].token_id),
        "compact_candidates must stay strictly sorted by ascending token_id"
    );

    let cap_compact = large_pipe.compact_candidates.capacity();
    let cap_heap = large_pipe.top_k_heap_buf.capacity();
    let cap_indexed = large_pipe.indexed_vals.capacity();

    let mut ref_pipe = LogitSamplerPipeline::new(COMPACT_LARGE_VOCAB);
    for step in 0..4_u64 {
        let mut step_cfg = large_cfg.clone();
        step_cfg.seed = Some(1_000 + step);
        let mut compact_logits = large_base.clone();
        let mut ref_logits = large_base.clone();
        let compact_out = large_pipe
            .sample_with_output(&mut compact_logits, &[], None, &step_cfg)
            .expect("large compact sample");
        let ref_out =
            run_full_vocab_reference_sample(&mut ref_pipe, &mut ref_logits, &[], None, &step_cfg)
                .expect("large ref sample");
        assert_sample_outputs_bit_identical(&compact_out, &ref_out, "large_152k");
        assert_eq!(large_pipe.compact_candidates.capacity(), cap_compact);
        assert_eq!(large_pipe.top_k_heap_buf.capacity(), cap_heap);
        assert_eq!(large_pipe.indexed_vals.capacity(), cap_indexed);
    }
}
