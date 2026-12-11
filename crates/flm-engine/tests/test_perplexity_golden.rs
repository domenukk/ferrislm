// verification-level: V7
//! Acceptance and Golden Perplexity Test for `L111.A.4` (`crates/flm-engine/src/eval/perplexity.rs`).
//!
//! Verifies:
//! 1. `perplexity(engine, token_ids, ctx, stride)` evaluates teacher-forced logits with `f64`
//!    negative log-likelihood accumulation, no sampling, and includes the final partial chunk.
//! 2. On `tests/fixtures/eval/tiny_corpus.txt` (`22` tokens, `ctx = 8`, `stride = 6`), `perplexity`
//!    scores `21` target tokens across `4` chunks (`3` full chunks of `8` tokens + `1` final partial
//!    chunk of `4` tokens) and reproduces `GOLDEN_TINY_CORPUS_NLL_SUM` within sub-1-`f32`-ULP
//!    (`1e-7 < f32::EPSILON`) across `aarch64` NEON and `x86_64` AVX2/AVX-512 FMA lane reductions.
#![cfg(test)]

use std::path::PathBuf;

use flm_common::Result;
use flm_engine::eval::{
    GOLDEN_SEEDED_MODEL_SEED, GOLDEN_TINY_CORPUS_CTX, GOLDEN_TINY_CORPUS_NLL_SUM,
    GOLDEN_TINY_CORPUS_STRIDE, PplReport, build_seeded_test_engine, parse_corpus_token_ids,
    perplexity,
};

/// Sub-1-`f32`-ULP (`1e-7 < f64::from(f32::EPSILON)`) bound across 21 scored tokens (`aarch64` NEON 4-lane vs `x86_64` AVX2/AVX-512 8/16-lane FMA `diff = 5.23e-8`).
const GOLDEN_NLL_TOLERANCE: f64 = 1e-7;
/// Corresponding bound on `ppl = exp(nll_sum / 21) ≈ 516.06` (`ppl * nll_diff / 21 ≈ 1.29e-6`, `2.5e-9` relative).
const GOLDEN_PPL_TOLERANCE: f64 = 2e-6;
const EXPECTED_CORPUS_LEN: usize = 22;
const EXPECTED_SCORED_TOKENS: u64 = 21;
const EXPECTED_CHUNKS: u32 = 4;

#[test]
fn test_perplexity_golden_tiny_corpus_and_final_partial_chunk() -> Result<()> {
    let mut engine = build_seeded_test_engine(GOLDEN_SEEDED_MODEL_SEED)?;
    let corpus_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/eval/tiny_corpus.txt");
    let token_ids = parse_corpus_token_ids(&engine, &corpus_path)?;
    assert_eq!(token_ids.len(), EXPECTED_CORPUS_LEN);

    let report = perplexity(
        &mut engine,
        &token_ids,
        GOLDEN_TINY_CORPUS_CTX,
        GOLDEN_TINY_CORPUS_STRIDE,
    )?;

    assert_eq!(
        report.tokens, EXPECTED_SCORED_TOKENS,
        "all 21 target tokens (including final partial chunk 18..22) must be scored; got report={report:?}"
    );
    assert_eq!(
        report.chunks, EXPECTED_CHUNKS,
        "must evaluate 4 chunks (3 full + 1 final partial); got report={report:?}"
    );

    let nll_diff = (report.nll_sum - GOLDEN_TINY_CORPUS_NLL_SUM).abs();
    assert!(
        nll_diff < GOLDEN_NLL_TOLERANCE,
        "golden nll_sum mismatch: actual={:.15} expected={:.15} diff={:.3e}",
        report.nll_sum,
        GOLDEN_TINY_CORPUS_NLL_SUM,
        nll_diff
    );

    let expected_scored_f64 = f64::from(match u32::try_from(EXPECTED_SCORED_TOKENS).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    });
    let expected_ppl = (GOLDEN_TINY_CORPUS_NLL_SUM / expected_scored_f64).exp();
    let ppl_diff = (report.ppl - expected_ppl).abs();
    assert!(
        ppl_diff < GOLDEN_PPL_TOLERANCE,
        "golden ppl mismatch: actual={:.15} expected={:.15} diff={:.3e}",
        report.ppl,
        expected_ppl,
        ppl_diff
    );

    let json_text = serde_json::to_string(&report)
        .map_err(|e| flm_common::Error::Config(format!("serialize PplReport failed: {e}")))?;
    let roundtrip: PplReport = serde_json::from_str(&json_text)
        .map_err(|e| flm_common::Error::Config(format!("deserialize PplReport failed: {e}")))?;
    assert_eq!(roundtrip.tokens, report.tokens);
    assert_eq!(roundtrip.chunks, report.chunks);
    assert!((roundtrip.nll_sum - report.nll_sum).abs() < 1e-12);
    assert!((roundtrip.ppl - report.ppl).abs() < 1e-12);

    Ok(())
}
