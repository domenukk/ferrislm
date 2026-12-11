// verification-level: V4
//! Integration tests for the `llama.cpp` parity and regression oracle (`L137.H.1`).
#![cfg(test)]

use flm_testkit::{
    CONSECUTIVE_DIGEST_RUNS, DEFAULT_CHI_SQUARED_DRAWS, LlamaCppOracleConfig,
    MAX_FOUR_GRAM_REPETITION_RATIO, MIN_CHI_SQUARED_P_VALUE, MIN_COSINE_SIM_4BIT,
    MIN_COSINE_SIM_F16_BF16, MIN_COSINE_SIM_Q8_Q6K, MIN_DISTINCT_UNIGRAM_RATIO,
    MIN_QUANT_TOP5_OVERLAP, TOP_K_LOGIT_SET_LEN, compute_token_stream_fnv1a_digest,
    run_all_llama_cpp_oracle_checks, verify_first_token_logits_and_greedy_decode,
    verify_quant_block_dequant_and_dot_parity, verify_run_to_run_digest_and_text_coherence,
    verify_sampler_chi_squared, verify_tokenizer_parity,
};

#[test]
fn test_run_to_run_digest_and_text_coherence() {
    let config = LlamaCppOracleConfig::from_env();
    let report = verify_run_to_run_digest_and_text_coherence(&config)
        .expect("run-to-run digest and text coherence verification must succeed");

    // 1. All 3 consecutive seeded runs must produce identical 64-bit FNV-1a digests.
    assert_eq!(report.run_digests.len(), CONSECUTIVE_DIGEST_RUNS);
    assert_eq!(report.run_digests[0], report.run_digests[1]);
    assert_eq!(report.run_digests[1], report.run_digests[2]);

    // Independent FNV-1a verification against raw little-endian bytes of `report.tokens`.
    let mut independent_fnv: u64 = 0xcbf2_9ce4_8422_2325;
    for &tok in &report.tokens {
        for byte in tok.to_le_bytes() {
            independent_fnv ^= u64::from(byte);
            independent_fnv = independent_fnv.wrapping_mul(0x0100_0000_01b3);
        }
    }
    assert_eq!(report.run_digests[0], independent_fnv);
    assert_eq!(
        compute_token_stream_fnv1a_digest(&report.tokens),
        independent_fnv
    );

    // 2. Changing seed must produce a distinct token digest (non-vacuity check).
    let mut alt_config = config.clone();
    alt_config.seed = config.seed ^ 0x5555_AAAA_5555_AAAA;
    let alt_report = verify_run_to_run_digest_and_text_coherence(&alt_config)
        .expect("alternate seed coherence verification must succeed");
    assert_ne!(
        report.run_digests[0], alt_report.run_digests[0],
        "distinct RNG seeds must not collapse to a constant token stream digest"
    );

    // 3. Valid non-empty printable UTF-8 and n-gram coherence thresholds (§8.1).
    assert_ne!(report.decoded_text.trim(), "");
    assert!(
        report
            .decoded_text
            .chars()
            .all(|c| !c.is_control() || c == '\n' || c == '\t')
    );
    assert!(
        report.four_gram_repetition_ratio < MAX_FOUR_GRAM_REPETITION_RATIO,
        "expected 4-gram repetition ratio < {MAX_FOUR_GRAM_REPETITION_RATIO}, got {}",
        report.four_gram_repetition_ratio
    );
    assert!(
        report.distinct_unigram_ratio >= MIN_DISTINCT_UNIGRAM_RATIO,
        "expected distinct unigram ratio >= {MIN_DISTINCT_UNIGRAM_RATIO}, got {}",
        report.distinct_unigram_ratio
    );
}

#[test]
fn test_llama_cpp_tokenizer_and_logit_oracle() {
    let config = LlamaCppOracleConfig::from_env();
    if !config.uses_live_llama_cpp() {
        assert!(
            config.fallback_reason.is_some(),
            "fallback_reason must be recorded when FLM_LLAMA_CPP_DIR is absent"
        );
    }

    let tok_report =
        verify_tokenizer_parity(&config).expect("tokenizer parity across all 5 families must pass");
    assert_eq!(
        tok_report.families_verified,
        vec!["BPE", "SPM", "WPM", "RWKV", "PLaMo-2"]
    );
    assert!(tok_report.total_cases_verified >= 6);

    let logit_report = verify_first_token_logits_and_greedy_decode(&config)
        .expect("logit parity across schemes must pass");
    assert_eq!(logit_report.schemes.len(), 7);

    for metric in &logit_report.schemes {
        match metric.scheme {
            "F16" | "BF16" => {
                assert!(
                    metric.cosine_similarity >= MIN_COSINE_SIM_F16_BF16,
                    "{} cosine_similarity {} < {}",
                    metric.scheme,
                    metric.cosine_similarity,
                    MIN_COSINE_SIM_F16_BF16
                );
                assert_eq!(metric.top5_overlap, TOP_K_LOGIT_SET_LEN);
            }
            "Q8_0" | "Q6_K" => {
                assert!(
                    metric.cosine_similarity >= MIN_COSINE_SIM_Q8_Q6K,
                    "{} cosine_similarity {} < {}",
                    metric.scheme,
                    metric.cosine_similarity,
                    MIN_COSINE_SIM_Q8_Q6K
                );
                assert!(metric.top5_overlap >= MIN_QUANT_TOP5_OVERLAP);
            }
            "Q4_K" | "IQ4_NL" | "IQ4_XS" => {
                assert!(
                    metric.cosine_similarity >= MIN_COSINE_SIM_4BIT,
                    "{} cosine_similarity {} < {}",
                    metric.scheme,
                    metric.cosine_similarity,
                    MIN_COSINE_SIM_4BIT
                );
                assert!(metric.top5_overlap >= MIN_QUANT_TOP5_OVERLAP);
            }
            other => panic!("unexpected scheme in logit parity report: {other}"),
        }
    }
}

#[test]
fn test_llama_cpp_quant_block_oracle() {
    let config = LlamaCppOracleConfig::from_env();
    let quant_report = verify_quant_block_dequant_and_dot_parity(&config)
        .expect("quant block oracle across 9 formats must pass");

    let expected_kinds = [
        "BlockQ2_K",
        "BlockQ3_K",
        "BlockQ4_K",
        "BlockQ5_K",
        "BlockQ6_K",
        "BlockIQ4_NL",
        "BlockIQ4_XS",
        "BlockTQ1_0",
        "BlockTQ2_0",
    ];
    let actual_kinds: Vec<&str> = quant_report.blocks.iter().map(|b| b.block_kind).collect();
    assert_eq!(actual_kinds, expected_kinds);

    for blk in &quant_report.blocks {
        assert!(blk.reconstruction_mse.is_finite() && blk.reconstruction_mse > 0.0);
        assert!(
            blk.dot_rel_err <= 0.01,
            "{} dot_rel_err {} > 0.01",
            blk.block_kind,
            blk.dot_rel_err
        );
    }

    // Verify monotonic MSE progression across K-quant bit-widths:
    // Q6_K < Q5_K < Q4_K < Q3_K < Q2_K
    let mse_of = |name: &str| -> f32 {
        quant_report
            .blocks
            .iter()
            .find(|b| b.block_kind == name)
            .expect("block must exist")
            .reconstruction_mse
    };
    assert!(mse_of("BlockQ6_K") < mse_of("BlockQ5_K"));
    assert!(mse_of("BlockQ5_K") < mse_of("BlockQ4_K"));
    assert!(mse_of("BlockQ4_K") < mse_of("BlockQ3_K"));
    assert!(mse_of("BlockQ3_K") < mse_of("BlockQ2_K"));
}

#[test]
fn test_llama_cpp_sampler_chi_squared_oracle() {
    let config = LlamaCppOracleConfig::from_env();
    let report = verify_sampler_chi_squared(&config)
        .expect("10,000-draw chi-squared sampler goodness-of-fit must pass");

    assert_eq!(report.draws, DEFAULT_CHI_SQUARED_DRAWS);
    assert!(report.degrees_of_freedom >= 3);
    assert!(
        report.p_value > MIN_CHI_SQUARED_P_VALUE,
        "expected chi-squared p_value > {MIN_CHI_SQUARED_P_VALUE}, got {} (chi_sq={})",
        report.p_value,
        report.chi_squared
    );

    // Pre-computed analytical top-1 probability for BASE_LOGITS=[2.40, 1.95, 1.50, 1.15, 0.70, 0.25, -0.40, -1.20]
    // after TopK(6) -> TopP(0.92) -> MinP(0.05) -> Temperature(0.85) is ~0.4346.
    assert!(
        (report.target_probs[0] - 0.4346).abs() < 0.01,
        "analytical target_probs[0]={} diverged from pre-computed ~0.4346",
        report.target_probs[0]
    );
    assert!(
        (report.empirical_probs[0] - report.target_probs[0]).abs() < 0.025,
        "empirical top-1 frequency {} diverged from target {}",
        report.empirical_probs[0],
        report.target_probs[0]
    );

    let full = run_all_llama_cpp_oracle_checks(&config)
        .expect("run_all_llama_cpp_oracle_checks must succeed");
    assert_eq!(full.tokenizer.families_verified.len(), 5);
    assert_eq!(full.logits.schemes.len(), 7);
    assert_eq!(full.quant_blocks.blocks.len(), 9);
    assert_eq!(full.coherence.run_digests[0], full.coherence.run_digests[2]);
}
