// verification-level: V5
//! Acceptance and Gate R test suite for `L146.A.1`:
//! `flm eval --kld-base-out FILE` and `flm eval --kld-base FILE`.
//!
//! Verifies:
//! 1. Synthetic asymmetric distributions match analytic forward $\mathrm{KL}(P_{\text{base}} \parallel Q_{\text{candidate}})$,
//!    percentiles (`mean`, `median`, `p1`, `p5`, `p95`, `p99`, `max`), top-1 agreement, RMS $\Delta p$ with percentiles,
//!    and $\ln(\mathrm{PPL}(Q)/\mathrm{PPL}(\text{base}))$ with standard errors.
//! 2. `KldBaseFile` (`u16`-quantized log-probabilities with per-token `(min, scale)`) round-trips through
//!    `flm eval --kld-base-out` -> `flm eval --kld-base`.
//! 3. Version, magic, and shape mismatches fail loudly with descriptive errors.
//! 4. Gate R: computing reverse $\mathrm{KL}(Q \parallel P_{\text{base}})$ fails the asymmetric test case.
#![cfg(test)]

use flm_cli::{
    BackendKind,
    cmd::eval::{
        DistributionPercentiles, EvalPplCliArgs, GOLDEN_SEEDED_MODEL_SEED, KLD_BASE_VERSION,
        KldBaseFile, TokenQuantizedLogProbs, build_seeded_test_engine,
        compute_kld_stats_from_distributions, compute_kld_stats_from_log_probs,
        dispatch_eval_entry, evaluate_kld_against_base, run_eval_kld_base_cli,
        run_eval_kld_base_out_cli,
    },
};
use flm_common::Result;
use tempfile::tempdir;

const ANALYTIC_TOL: f64 = 1e-12;
const QUANT_ROUNDTRIP_TOL: f64 = 2e-4;
const PERTURBED_MODEL_SEED: u64 = 0x146A_1001_CAFE_BEEF;

fn analytic_forward_kl(p: &[f64], q: &[f64]) -> f64 {
    p.iter()
        .zip(q.iter())
        .map(|(&pi, &qi)| if pi > 0.0 { pi * (pi / qi).ln() } else { 0.0 })
        .sum()
}

fn analytic_reverse_kl(p: &[f64], q: &[f64]) -> f64 {
    q.iter()
        .zip(p.iter())
        .map(|(&qi, &pi)| if qi > 0.0 { qi * (qi / pi).ln() } else { 0.0 })
        .sum()
}

fn analytic_rms_delta_p(p: &[f64], q: &[f64]) -> f64 {
    let sq_sum: f64 = p
        .iter()
        .zip(q.iter())
        .map(|(&pi, &qi)| {
            let d = pi - qi;
            d * d
        })
        .sum();
    (sq_sum / 4.0).sqrt()
}

#[test]
fn test_l146_kld_stats_synthetic_distributions_match_analytic_forward_kl() -> Result<()> {
    let base_probs: Vec<Vec<f64>> = vec![
        vec![0.45, 0.25, 0.15, 0.15],
        vec![0.40, 0.30, 0.15, 0.15],
        vec![0.20, 0.45, 0.20, 0.15],
        vec![0.15, 0.20, 0.45, 0.20],
        vec![0.20, 0.15, 0.25, 0.40],
    ];
    let cand_probs: Vec<Vec<f64>> = vec![
        vec![0.88, 0.08, 0.03, 0.01],
        vec![0.05, 0.90, 0.04, 0.01],
        vec![0.03, 0.92, 0.04, 0.01],
        vec![0.02, 0.03, 0.94, 0.01],
        vec![0.91, 0.05, 0.03, 0.01],
    ];
    let target_tokens: Vec<u32> = vec![0, 0, 1, 2, 3];

    let mut forward_kl_samples = Vec::with_capacity(base_probs.len());
    let mut backward_kl_samples = Vec::with_capacity(base_probs.len());
    let mut rms_dps = Vec::with_capacity(base_probs.len());
    let mut delta_nlls = Vec::with_capacity(base_probs.len());
    let mut global_sq_dp = 0.0_f64;

    for ((p, q), &t) in base_probs
        .iter()
        .zip(cand_probs.iter())
        .zip(target_tokens.iter())
    {
        forward_kl_samples.push(analytic_forward_kl(p, q));
        backward_kl_samples.push(analytic_reverse_kl(p, q));
        let r = analytic_rms_delta_p(p, q);
        rms_dps.push(r);
        global_sq_dp += r * r * 4.0;
        let p_t = *p
            .get(t as usize)
            .ok_or_else(|| flm_common::Error::InvalidShape("p target index".to_owned()))?;
        let q_t = *q
            .get(t as usize)
            .ok_or_else(|| flm_common::Error::InvalidShape("q target index".to_owned()))?;
        delta_nlls.push(p_t.ln() - q_t.ln());
    }

    let expected_kld = DistributionPercentiles::from_samples(&forward_kl_samples)?;
    let reverse_kld = DistributionPercentiles::from_samples(&backward_kl_samples)?;
    assert!(
        (expected_kld.mean - reverse_kld.mean).abs() > 0.15,
        "synthetic distributions must be strongly asymmetric so forward KL ({}) != reverse KL ({})",
        expected_kld.mean,
        reverse_kld.mean
    );

    let expected_dp = DistributionPercentiles::from_samples(&rms_dps)?;
    let expected_global_rms_dp = (global_sq_dp / 20.0).sqrt();
    let expected_dnll = DistributionPercentiles::from_samples(&delta_nlls)?;
    let expected_top1_agreement = 3.0 / 5.0;

    let report = compute_kld_stats_from_distributions(&base_probs, &cand_probs, &target_tokens)?;

    assert_eq!(report.tokens, 5);
    assert_eq!(report.vocab_size, 4);
    assert!(
        (report.kld.mean - expected_kld.mean).abs() < ANALYTIC_TOL,
        "KLD mean mismatch: got {} vs analytic forward KL {} (reverse KL would be {})",
        report.kld.mean,
        expected_kld.mean,
        reverse_kld.mean
    );
    assert!((report.kld.median - expected_kld.median).abs() < ANALYTIC_TOL);
    assert!((report.kld.p1 - expected_kld.p1).abs() < ANALYTIC_TOL);
    assert!((report.kld.p5 - expected_kld.p5).abs() < ANALYTIC_TOL);
    assert!((report.kld.p95 - expected_kld.p95).abs() < ANALYTIC_TOL);
    assert!((report.kld.p99 - expected_kld.p99).abs() < ANALYTIC_TOL);
    assert!((report.kld.max - expected_kld.max).abs() < ANALYTIC_TOL);
    assert!((report.kld.min - expected_kld.min).abs() < ANALYTIC_TOL);
    assert!((report.kld.std_err - expected_kld.std_err).abs() < ANALYTIC_TOL);

    assert!((report.top1_agreement - expected_top1_agreement).abs() < ANALYTIC_TOL);
    assert!((report.rms_delta_p - expected_global_rms_dp).abs() < ANALYTIC_TOL);
    assert!((report.delta_p.mean - expected_dp.mean).abs() < ANALYTIC_TOL);
    assert!((report.delta_p.median - expected_dp.median).abs() < ANALYTIC_TOL);
    assert!((report.delta_p.p1 - expected_dp.p1).abs() < ANALYTIC_TOL);
    assert!((report.delta_p.p5 - expected_dp.p5).abs() < ANALYTIC_TOL);
    assert!((report.delta_p.p95 - expected_dp.p95).abs() < ANALYTIC_TOL);
    assert!((report.delta_p.p99 - expected_dp.p99).abs() < ANALYTIC_TOL);
    assert!((report.delta_p.max - expected_dp.max).abs() < ANALYTIC_TOL);

    assert!((report.ln_ppl_ratio - expected_dnll.mean).abs() < ANALYTIC_TOL);
    assert!((report.ln_ppl_ratio_std_err - expected_dnll.std_err).abs() < ANALYTIC_TOL);
    assert!((report.ppl_candidate / report.ppl_base).ln() - report.ln_ppl_ratio < ANALYTIC_TOL);

    // Also verify u16-quantized KldBaseFile roundtrip on the same synthetic distributions
    let dir = tempdir().map_err(flm_common::Error::Io)?;
    let base_path = dir.path().join("synthetic_base.kld");
    let mut records = Vec::with_capacity(base_probs.len());
    for (p, &t) in base_probs.iter().zip(target_tokens.iter()) {
        records.push(TokenQuantizedLogProbs::from_probabilities(p, t)?);
    }
    let base_file = KldBaseFile {
        version: KLD_BASE_VERSION,
        vocab_size: 4,
        ctx: 8,
        stride: 4,
        corpus_tokens: vec![1, 0, 0, 1, 2, 3],
        base_nll_sum: 1.0,
        tokens: records,
    };
    base_file.write_to_file(&base_path)?;
    let loaded = KldBaseFile::read_from_file(&base_path)?;
    assert_eq!(loaded, base_file);

    let mut dequant_base_lps = Vec::with_capacity(loaded.tokens.len());
    for rec in &loaded.tokens {
        dequant_base_lps.push(rec.dequantize_log_probs_f64()?);
    }
    let mut cand_lps = Vec::with_capacity(cand_probs.len());
    for q in &cand_probs {
        let rec = TokenQuantizedLogProbs::from_probabilities(q, 0)?;
        cand_lps.push(rec.dequantize_log_probs_f64()?);
    }
    let roundtrip_report =
        compute_kld_stats_from_log_probs(&dequant_base_lps, &cand_lps, &target_tokens, 1)?;
    assert!(
        (roundtrip_report.kld.mean - expected_kld.mean).abs() < QUANT_ROUNDTRIP_TOL,
        "u16 roundtrip KLD mean {} drifted from analytic {}",
        roundtrip_report.kld.mean,
        expected_kld.mean
    );
    assert!(
        (roundtrip_report.kld.p99 - expected_kld.p99).abs() < QUANT_ROUNDTRIP_TOL,
        "u16 roundtrip KLD p99 {} drifted from analytic {}",
        roundtrip_report.kld.p99,
        expected_kld.p99
    );

    Ok(())
}

#[test]
fn test_l146_kld_base_cli_roundtrip_and_self_vs_perturbed() -> Result<()> {
    let dir = tempdir().map_err(flm_common::Error::Io)?;
    let corpus_path = dir.path().join("corpus.txt");
    let base_kld_path = dir.path().join("base_logits.kld");
    std::fs::write(&corpus_path, "1 5 9 13 2 6 10 14 3 7 11 15\n")
        .map_err(flm_common::Error::Io)?;

    // 1. Write base file via `flm eval --ppl <corpus> --kld-base-out <file>`
    let out_args = EvalPplCliArgs {
        ppl: Some(corpus_path.clone()),
        ctx: 6,
        stride: 3,
        kld_base_out: Some(base_kld_path.clone()),
        seed: Some(GOLDEN_SEEDED_MODEL_SEED),
        ..Default::default()
    };
    let (ppl_report, written_base) =
        run_eval_kld_base_out_cli(&out_args, BackendKind::Cpu, true, true)?;
    assert!(base_kld_path.exists());
    assert_eq!(written_base.version, KLD_BASE_VERSION);
    assert_eq!(written_base.tokens.len() as u64, ppl_report.tokens);

    // 2. Evaluate identical base model against saved base file (`--kld-base`)
    let self_args = EvalPplCliArgs {
        ppl: Some(corpus_path.clone()),
        ctx: 6,
        stride: 3,
        kld_base: Some(base_kld_path.clone()),
        seed: Some(GOLDEN_SEEDED_MODEL_SEED),
        ..Default::default()
    };
    let self_stats = run_eval_kld_base_cli(&self_args, BackendKind::Cpu, true, false)?;
    assert_eq!(self_stats.tokens, ppl_report.tokens);
    assert!(
        self_stats.kld.mean < 1e-6,
        "self KLD mean must be ~0, got {}",
        self_stats.kld.mean
    );
    assert!(
        self_stats.kld.max < 1e-5,
        "self KLD max must be ~0, got {}",
        self_stats.kld.max
    );
    assert!((self_stats.top1_agreement - 1.0).abs() < ANALYTIC_TOL);
    assert!(self_stats.rms_delta_p < 1e-4);
    assert!(self_stats.ln_ppl_ratio.abs() < 1e-4);

    // 3. Evaluate perturbed candidate model against saved base file via `dispatch_eval_entry` and `run_eval_kld_base_cli`
    let cand_args = EvalPplCliArgs {
        ppl: Some(corpus_path),
        ctx: 6,
        stride: 3,
        kld_base: Some(base_kld_path),
        seed: Some(PERTURBED_MODEL_SEED),
        ..Default::default()
    };
    let handled = dispatch_eval_entry(&cand_args, BackendKind::Cpu, true, true)?;
    assert!(handled);
    let cand_stats = run_eval_kld_base_cli(&cand_args, BackendKind::Cpu, true, false)?;
    assert!(
        cand_stats.kld.mean > 0.001,
        "perturbed model must have strictly positive KLD, got {}",
        cand_stats.kld.mean
    );
    assert!(cand_stats.kld.min <= cand_stats.kld.p1);
    assert!(cand_stats.kld.p1 <= cand_stats.kld.p5);
    assert!(cand_stats.kld.p5 <= cand_stats.kld.median);
    assert!(cand_stats.kld.median <= cand_stats.kld.p95);
    assert!(cand_stats.kld.p95 <= cand_stats.kld.p99);
    assert!(cand_stats.kld.p99 <= cand_stats.kld.max);
    assert!(cand_stats.rms_delta_p > 0.0);
    assert!(cand_stats.delta_p.p1 <= cand_stats.delta_p.median);
    assert!(cand_stats.delta_p.median <= cand_stats.delta_p.p99);
    assert!(cand_stats.ln_ppl_ratio.is_finite());
    assert!(cand_stats.ln_ppl_ratio_std_err >= 0.0);

    Ok(())
}

#[test]
fn test_l146_kld_base_version_magic_and_shape_mismatch_errors() -> Result<()> {
    let dir = tempdir().map_err(flm_common::Error::Io)?;
    let valid_path = dir.path().join("valid.kld");
    let bad_ver_path = dir.path().join("bad_version.kld");
    let bad_magic_path = dir.path().join("bad_magic.kld");

    let base_file = KldBaseFile {
        version: KLD_BASE_VERSION,
        vocab_size: 4,
        ctx: 4,
        stride: 2,
        corpus_tokens: vec![1, 2, 3],
        base_nll_sum: 2.5,
        tokens: vec![
            TokenQuantizedLogProbs::from_probabilities(&[0.4, 0.3, 0.2, 0.1], 2)?,
            TokenQuantizedLogProbs::from_probabilities(&[0.1, 0.2, 0.3, 0.4], 3)?,
        ],
    };
    base_file.write_to_file(&valid_path)?;
    let raw_bytes = std::fs::read(&valid_path).map_err(flm_common::Error::Io)?;

    // 1. Corrupt version to 99
    let mut bad_ver_bytes = raw_bytes.clone();
    let ver_slice = bad_ver_bytes
        .get_mut(8..12)
        .ok_or_else(|| flm_common::Error::InvalidShape("version slice".to_owned()))?;
    ver_slice.copy_from_slice(&99_u32.to_le_bytes());
    std::fs::write(&bad_ver_path, &bad_ver_bytes).map_err(flm_common::Error::Io)?;

    let ver_err = match run_eval_kld_base_cli(
        &EvalPplCliArgs {
            kld_base: Some(bad_ver_path),
            ..Default::default()
        },
        BackendKind::Cpu,
        true,
        false,
    ) {
        Ok(unexpected) => {
            panic!("expected version mismatch error, got Ok({unexpected:?})");
        }
        Err(err) => err.to_string(),
    };
    assert!(
        ver_err.contains("version mismatch"),
        "expected 'version mismatch' in error message, got: {ver_err}"
    );

    // 2. Corrupt magic header
    let mut bad_magic_bytes = raw_bytes.clone();
    let magic_slice = bad_magic_bytes
        .get_mut(0..8)
        .ok_or_else(|| flm_common::Error::InvalidShape("magic slice".to_owned()))?;
    magic_slice.copy_from_slice(b"BADMAGIC");
    std::fs::write(&bad_magic_path, &bad_magic_bytes).map_err(flm_common::Error::Io)?;

    let magic_err = match KldBaseFile::read_from_file(&bad_magic_path) {
        Ok(unexpected) => {
            panic!("expected magic mismatch error, got Ok({unexpected:?})");
        }
        Err(err) => err.to_string(),
    };
    assert!(
        magic_err.contains("magic mismatch"),
        "expected 'magic mismatch' in error message, got: {magic_err}"
    );

    // 3. Truncated payload size mismatch
    let truncated = raw_bytes
        .get(0..raw_bytes.len().saturating_sub(2))
        .ok_or_else(|| flm_common::Error::InvalidShape("truncated slice".to_owned()))?;
    let size_err = match KldBaseFile::from_bytes(truncated) {
        Ok(unexpected) => {
            panic!("expected size mismatch error, got Ok({unexpected:?})");
        }
        Err(err) => err.to_string(),
    };
    assert!(
        size_err.contains("mismatch"),
        "expected 'mismatch' in error message, got: {size_err}"
    );

    // 4. Vocab shape mismatch against 256-vocab seeded engine
    let mut engine = build_seeded_test_engine(GOLDEN_SEEDED_MODEL_SEED)?;
    let vocab_err = match evaluate_kld_against_base(&mut engine, &base_file, None, None, None) {
        Ok(unexpected) => {
            panic!("expected vocab_size mismatch error, got Ok({unexpected:?})");
        }
        Err(err) => err.to_string(),
    };
    assert!(
        vocab_err.contains("vocab_size mismatch"),
        "expected 'vocab_size mismatch' in error message, got: {vocab_err}"
    );

    Ok(())
}
