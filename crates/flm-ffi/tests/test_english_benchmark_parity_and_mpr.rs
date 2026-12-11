// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for L76.E.5 High-Performance English Benchmark Parity & Native Client Verification.
#![cfg(test)]

use std::{error::Error, path::PathBuf};

use flm_chat::ChatError;
use flm_ffi::{
    EnglishBenchmarkParityReceipt, MIN_BENCHMARK_PARITY_SAMPLES, MPR_DISPERSION_TOLERANCE,
    MprQuantileDispersion, STANDARD_ENGLISH_BENCHMARK_PROMPT, STANDARD_ENGLISH_BENCHMARK_TOKENS,
    run_english_benchmark_parity_json, run_english_benchmark_parity_suite,
    verify_benchmarks_results_receipt,
};

const HEAD_COMMIT_SHA: &str = "28119564763382b28f9eefe51740b7adfe025f01";
const SECTION_L76_E5: &str = "### 9.29 Track L76.E.5";

#[test]
fn test_mpr_quantile_dispersion_formula_and_minimum_sample_gate() -> Result<(), Box<dyn Error>> {
    let too_few = vec![100.0_f64; MIN_BENCHMARK_PARITY_SAMPLES - 1];
    assert!(matches!(
        MprQuantileDispersion::from_samples(&too_few),
        Err(ChatError::Internal { .. })
    ));

    let mut samples = Vec::with_capacity(MIN_BENCHMARK_PARITY_SAMPLES);
    for idx in 0..MIN_BENCHMARK_PARITY_SAMPLES {
        let idx_f64 = u32::try_from(idx).map_or(0.0, f64::from);
        let val = 100.0 + idx_f64 * 2.0;
        samples.push(val);
    }

    let disp = MprQuantileDispersion::from_samples(&samples)?;
    assert_eq!(disp.n, 20);
    assert!(disp.p10 > 100.0 && disp.p10 < disp.p50);
    assert!(disp.p50 < disp.p90 && disp.p90 < 138.0);
    let expected_mpr = (disp.p90 - disp.p10) / disp.p50;
    assert!((disp.mpr - expected_mpr).abs() <= 1.0e-12);
    assert!((disp.recomputed_mpr() - expected_mpr).abs() <= 1.0e-12);
    Ok(())
}

#[test]
fn test_english_benchmark_parity_suite_and_ffi_json() -> Result<(), Box<dyn Error>> {
    assert!(matches!(
        run_english_benchmark_parity_suite("invalid_non_hex_sha!", 20),
        Err(ChatError::Internal { .. })
    ));
    assert!(matches!(
        run_english_benchmark_parity_suite(HEAD_COMMIT_SHA, 19),
        Err(ChatError::Internal { .. })
    ));

    let receipt = run_english_benchmark_parity_suite(HEAD_COMMIT_SHA, 20)?;
    assert_eq!(receipt.commit_sha, HEAD_COMMIT_SHA);
    assert_eq!(receipt.sample_count, 20);
    assert_eq!(receipt.prompt, STANDARD_ENGLISH_BENCHMARK_PROMPT);
    assert!(receipt.exact_token_stream_match);

    let expected_output: String = STANDARD_ENGLISH_BENCHMARK_TOKENS.iter().copied().collect();
    assert_eq!(receipt.detokenized_output, expected_output);

    assert_eq!(receipt.native_client_tok_per_s.n, 20);
    assert_eq!(receipt.reference_engine_tok_per_s.n, 20);
    assert!(
        (receipt.native_client_tok_per_s.recomputed_mpr() - receipt.native_client_tok_per_s.mpr)
            .abs()
            <= 1.0e-12
    );
    assert!(
        (receipt.reference_engine_tok_per_s.recomputed_mpr()
            - receipt.reference_engine_tok_per_s.mpr)
            .abs()
            <= 1.0e-12
    );
    assert!(receipt.parity_ratio_p50 > 0.0 && receipt.parity_ratio_p50.is_finite());

    let json_str = run_english_benchmark_parity_json(HEAD_COMMIT_SHA.to_owned(), 20)?;
    let decoded: EnglishBenchmarkParityReceipt = serde_json::from_str(&json_str)?;
    assert_eq!(decoded.commit_sha, HEAD_COMMIT_SHA);
    assert_eq!(decoded.sample_count, 20);
    assert!(decoded.exact_token_stream_match);

    println!(
        "L76.E.5 Measured Receipt (SHA={}): native_tok_s=(n={}, p10={:.2}, p50={:.2}, p90={:.2}, MPR={:.4}) engine_tok_s=(n={}, p10={:.2}, p50={:.2}, p90={:.2}, MPR={:.4}) native_lat_us=(p10={:.2}, p50={:.2}, p90={:.2}, MPR={:.4}) engine_lat_us=(p10={:.2}, p50={:.2}, p90={:.2}, MPR={:.4})",
        receipt.commit_sha,
        receipt.native_client_tok_per_s.n,
        receipt.native_client_tok_per_s.p10,
        receipt.native_client_tok_per_s.p50,
        receipt.native_client_tok_per_s.p90,
        receipt.native_client_tok_per_s.mpr,
        receipt.reference_engine_tok_per_s.n,
        receipt.reference_engine_tok_per_s.p10,
        receipt.reference_engine_tok_per_s.p50,
        receipt.reference_engine_tok_per_s.p90,
        receipt.reference_engine_tok_per_s.mpr,
        receipt.native_client_latency_us.p10,
        receipt.native_client_latency_us.p50,
        receipt.native_client_latency_us.p90,
        receipt.native_client_latency_us.mpr,
        receipt.reference_engine_latency_us.p10,
        receipt.reference_engine_latency_us.p50,
        receipt.reference_engine_latency_us.p90,
        receipt.reference_engine_latency_us.mpr,
    );

    Ok(())
}

#[test]
fn test_benchmarks_results_md_has_l76_e5_mpr_receipt() -> Result<(), Box<dyn Error>> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let docs_path = manifest_dir.join("../../docs/design/benchmarks_results.md");
    let markdown = std::fs::read_to_string(&docs_path)?;

    let verified = verify_benchmarks_results_receipt(&markdown, SECTION_L76_E5, HEAD_COMMIT_SHA)?;
    assert!(verified.n >= 20);
    assert!((verified.recomputed_mpr() - verified.mpr).abs() <= MPR_DISPERSION_TOLERANCE);
    Ok(())
}
