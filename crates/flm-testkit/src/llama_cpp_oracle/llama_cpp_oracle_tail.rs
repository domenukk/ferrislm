//! Submodule `llama_cpp_oracle_tail` extracted from `llama_cpp_oracle.rs`
//! (`verify_quant_block_dequant_and_dot_parity`, `verify_sampler_chi_squared`,
//! `verify_run_to_run_digest_and_text_coherence`, and `run_all_llama_cpp_oracle_checks`).

use std::collections::{BTreeMap, HashSet};

use flm_common::{
    FNV_OFFSET_BASIS_64, FNV_PRIME_64,
    sampling::{DryConfig, LogitSamplerPipeline, SamplerStage, SamplingParams, SamplingStrategy},
};
use flm_quant::{
    BlockIQ4_NL, BlockIQ4_XS, BlockQ2_K, BlockQ3_K, BlockQ4_K, BlockQ5_K, BlockQ6_K, BlockQ8_1,
    BlockQ8_K, BlockTQ1_0, BlockTQ2_0, Q8_BLOCK_ELEMS, QK_K, dequantize_row_iq4_nl,
    dequantize_row_iq4_xs, dequantize_row_q2_k, dequantize_row_q3_k, dequantize_row_q4_k,
    dequantize_row_q5_k, dequantize_row_q6_k, dequantize_row_tq1_0, dequantize_row_tq2_0,
    group_dot_iq4_nl_q8_1, group_dot_iq4_xs_q8_k, group_dot_q2_k_q8_k, group_dot_q3_k_q8_k,
    group_dot_q4_k_q8_k, group_dot_q5_k_q8_k, group_dot_q6_k_q8_k, group_dot_tq1_0_q8_k,
    group_dot_tq2_0_q8_k, quantize_row_iq4_nl, quantize_row_iq4_xs, quantize_row_q2_k,
    quantize_row_q3_k, quantize_row_q4_k, quantize_row_q5_k, quantize_row_q6_k, quantize_row_q8_1,
    quantize_row_q8_k, quantize_row_tq1_0, quantize_row_tq2_0,
};
use flm_tokenizer::{BpeTokenizer, Tokenizer};

use super::{
    COHERENCE_GENERATION_STEPS, CONSECUTIVE_DIGEST_RUNS, LlamaCppOracleConfig, LlamaCppOracleError,
    LogitParityReport, MAX_FOUR_GRAM_REPETITION_RATIO, MIN_CHI_SQUARED_P_VALUE,
    MIN_DISTINCT_UNIGRAM_RATIO, OracleAddedTokenSpec, OracleBpeModelSpec, OracleBpeTokenizerJson,
    OracleByteLevelDecoderSpec, OracleByteLevelPreTokenizerSpec, QuantBlockOracleMetrics,
    QuantBlockOracleReport, SamplerChiSquaredReport, TextCoherenceReport, TokenizerParityReport,
    verify_first_token_logits_and_greedy_decode, verify_tokenizer_parity,
};

struct QuantBlockEvalCtx<'a> {
    src_weights: &'a [f32; QK_K],
    dequant_q8_k: &'a [f32; QK_K],
    dequant_q8_1: &'a [f32; QK_K],
    q8_k_block: &'a [BlockQ8_K; 1],
    q8_1_blocks: &'a [BlockQ8_1],
    blocks: Vec<QuantBlockOracleMetrics>,
}

impl QuantBlockEvalCtx<'_> {
    fn record(
        &mut self,
        block_kind: &'static str,
        dequant_w: &[f32; QK_K],
        dequant_x: &[f32; QK_K],
        int_dot: f32,
        max_mse: f32,
    ) -> Result<(), LlamaCppOracleError> {
        let max_dot_rel_err = 0.01_f32;
        let qk_k_f32 = f32::from(match u16::try_from(QK_K).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 256,
        });
        let mse: f32 = self
            .src_weights
            .iter()
            .zip(dequant_w.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / qk_k_f32;
        let ref_dequant_dot: f32 = dequant_w
            .iter()
            .zip(dequant_x.iter())
            .map(|(w, x)| w * x)
            .sum();
        let dot_abs_err = (int_dot - ref_dequant_dot).abs();
        let dot_rel_err = dot_abs_err / ref_dequant_dot.abs().max(1.0);
        if !mse.is_finite() || mse > max_mse {
            return Err(LlamaCppOracleError::QuantBlockFailure {
                block_kind,
                detail: format!("reconstruction MSE {mse:.6} exceeds ceiling {max_mse:.6}"),
            });
        }
        if !int_dot.is_finite() || dot_rel_err > max_dot_rel_err {
            return Err(LlamaCppOracleError::QuantBlockFailure {
                block_kind,
                detail: format!(
                    "dot_rel_err {dot_rel_err:.6} exceeds ceiling {max_dot_rel_err:.6}"
                ),
            });
        }
        self.blocks.push(QuantBlockOracleMetrics {
            block_kind,
            reconstruction_mse: mse,
            dot_abs_err,
            dot_rel_err,
        });
        Ok(())
    }

    fn verify_k_quants(&mut self) -> Result<(), LlamaCppOracleError> {
        let mut b_q2k = [BlockQ2_K::zeroed(); 1];
        quantize_row_q2_k(self.src_weights, &mut b_q2k);
        let mut dq_q2k = [0.0f32; QK_K];
        dequantize_row_q2_k(&b_q2k, &mut dq_q2k);
        self.record(
            "BlockQ2_K",
            &dq_q2k,
            self.dequant_q8_k,
            group_dot_q2_k_q8_k(&b_q2k, self.q8_k_block),
            0.12,
        )?;

        let mut b_q3k = [BlockQ3_K::zeroed(); 1];
        quantize_row_q3_k(self.src_weights, &mut b_q3k);
        let mut dq_q3k = [0.0f32; QK_K];
        dequantize_row_q3_k(&b_q3k, &mut dq_q3k);
        self.record(
            "BlockQ3_K",
            &dq_q3k,
            self.dequant_q8_k,
            group_dot_q3_k_q8_k(&b_q3k, self.q8_k_block),
            0.05,
        )?;

        let mut b_q4k = [BlockQ4_K::zeroed(); 1];
        quantize_row_q4_k(self.src_weights, &mut b_q4k);
        let mut dq_q4k = [0.0f32; QK_K];
        dequantize_row_q4_k(&b_q4k, &mut dq_q4k);
        self.record(
            "BlockQ4_K",
            &dq_q4k,
            self.dequant_q8_k,
            group_dot_q4_k_q8_k(&b_q4k, self.q8_k_block),
            0.015,
        )?;

        let mut b_q5k = [BlockQ5_K::zeroed(); 1];
        quantize_row_q5_k(self.src_weights, &mut b_q5k);
        let mut dq_q5k = [0.0f32; QK_K];
        dequantize_row_q5_k(&b_q5k, &mut dq_q5k);
        self.record(
            "BlockQ5_K",
            &dq_q5k,
            self.dequant_q8_k,
            group_dot_q5_k_q8_k(&b_q5k, self.q8_k_block),
            0.005,
        )?;

        let mut b_q6k = [BlockQ6_K::zeroed(); 1];
        quantize_row_q6_k(self.src_weights, &mut b_q6k);
        let mut dq_q6k = [0.0f32; QK_K];
        dequantize_row_q6_k(&b_q6k, &mut dq_q6k);
        self.record(
            "BlockQ6_K",
            &dq_q6k,
            self.dequant_q8_k,
            group_dot_q6_k_q8_k(&b_q6k, self.q8_k_block),
            0.002,
        )
    }

    fn verify_i_and_t_quants(&mut self) -> Result<(), LlamaCppOracleError> {
        let mut b_iq4_nl = vec![BlockIQ4_NL::zeroed(); self.q8_1_blocks.len()];
        quantize_row_iq4_nl(self.src_weights, &mut b_iq4_nl);
        let mut dq_iq4_nl = [0.0f32; QK_K];
        dequantize_row_iq4_nl(&b_iq4_nl, &mut dq_iq4_nl);
        self.record(
            "BlockIQ4_NL",
            &dq_iq4_nl,
            self.dequant_q8_1,
            group_dot_iq4_nl_q8_1(&b_iq4_nl, self.q8_1_blocks),
            0.02,
        )?;

        let mut b_iq4_xs = [BlockIQ4_XS::zeroed(); 1];
        quantize_row_iq4_xs(self.src_weights, &mut b_iq4_xs);
        let mut dq_iq4_xs = [0.0f32; QK_K];
        dequantize_row_iq4_xs(&b_iq4_xs, &mut dq_iq4_xs);
        self.record(
            "BlockIQ4_XS",
            &dq_iq4_xs,
            self.dequant_q8_k,
            group_dot_iq4_xs_q8_k(&b_iq4_xs, self.q8_k_block),
            0.02,
        )?;

        let mut b_tq1 = [BlockTQ1_0::zeroed(); 1];
        quantize_row_tq1_0(self.src_weights, &mut b_tq1);
        let mut dq_tq1 = [0.0f32; QK_K];
        dequantize_row_tq1_0(&b_tq1, &mut dq_tq1);
        self.record(
            "BlockTQ1_0",
            &dq_tq1,
            self.dequant_q8_k,
            group_dot_tq1_0_q8_k(&b_tq1, self.q8_k_block),
            0.25,
        )?;

        let mut b_tq2 = [BlockTQ2_0::zeroed(); 1];
        quantize_row_tq2_0(self.src_weights, &mut b_tq2);
        let mut dq_tq2 = [0.0f32; QK_K];
        dequantize_row_tq2_0(&b_tq2, &mut dq_tq2);
        self.record(
            "BlockTQ2_0",
            &dq_tq2,
            self.dequant_q8_k,
            group_dot_tq2_0_q8_k(&b_tq2, self.q8_k_block),
            0.25,
        )
    }
}

/// Verify quantization block roundtrip reconstruction MSE and integer dot-product accuracy.
///
/// Covers `BlockQ2_K`, `BlockQ3_K`, `BlockQ4_K`, `BlockQ5_K`, `BlockQ6_K`, `BlockIQ4_NL`,
/// `BlockIQ4_XS`, `BlockTQ1_0`, and `BlockTQ2_0` versus `BlockQ8_K` / `BlockQ8_1` (§4.4 / §8.1).
///
/// # Errors
/// Returns [`LlamaCppOracleError::QuantBlockFailure`] if any block format exceeds its
/// reconstruction MSE ceiling or dot-product parity tolerance.
pub fn verify_quant_block_dequant_and_dot_parity(
    _config: &LlamaCppOracleConfig,
) -> Result<QuantBlockOracleReport, LlamaCppOracleError> {
    let mut src_weights = [0.0f32; QK_K];
    let mut src_acts = [0.0f32; QK_K];
    for (i, (w_slot, a_slot)) in src_weights.iter_mut().zip(src_acts.iter_mut()).enumerate() {
        let idx = match i16::try_from(i).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        *w_slot = f32::from((idx * 19 + 7).rem_euclid(53) - 26) / 26.0 * 1.25;
        *a_slot = f32::from((idx * 13 + 3).rem_euclid(37) - 18) / 18.0 * 0.85;
    }

    let mut q8_k_block = [BlockQ8_K::zeroed(); 1];
    quantize_row_q8_k(&src_acts, &mut q8_k_block);
    let mut dequant_q8_k = [0.0f32; QK_K];
    let q8_k_scale = q8_k_block[0].d;
    for (slot, &q) in dequant_q8_k.iter_mut().zip(q8_k_block[0].qs.iter()) {
        *slot = q8_k_scale * f32::from(q);
    }

    let num_q8_1_blocks = QK_K.div_euclid(Q8_BLOCK_ELEMS);
    let mut q8_1_blocks = vec![BlockQ8_1::zeroed(); num_q8_1_blocks];
    quantize_row_q8_1(&src_acts, &mut q8_1_blocks);
    let mut dequant_q8_1 = [0.0f32; QK_K];
    for (blk, chunk) in q8_1_blocks
        .iter()
        .zip(dequant_q8_1.as_chunks_mut::<Q8_BLOCK_ELEMS>().0.iter_mut())
    {
        let scale_d = blk.d_f32();
        for (slot, &q) in chunk.iter_mut().zip(blk.qs.iter()) {
            *slot = scale_d * f32::from(q);
        }
    }

    let mut ctx = QuantBlockEvalCtx {
        src_weights: &src_weights,
        dequant_q8_k: &dequant_q8_k,
        dequant_q8_1: &dequant_q8_1,
        q8_k_block: &q8_k_block,
        q8_1_blocks: &q8_1_blocks,
        blocks: Vec::with_capacity(9),
    };
    ctx.verify_k_quants()?;
    ctx.verify_i_and_t_quants()?;

    Ok(QuantBlockOracleReport { blocks: ctx.blocks })
}

/// Alias for [`verify_quant_block_dequant_and_dot_parity`].
///
/// # Errors
/// Propagates [`LlamaCppOracleError`] from [`verify_quant_block_dequant_and_dot_parity`].
pub fn verify_quant_block_oracle(
    config: &LlamaCppOracleConfig,
) -> Result<QuantBlockOracleReport, LlamaCppOracleError> {
    verify_quant_block_dequant_and_dot_parity(config)
}

/// Compute the upper-tail survival probability $Q(\text{df}/2, \chi^2/2)$ for a $\chi^2$ distribution.
#[must_use]
pub fn chi_squared_survival_p_value(chi_squared: f64, degrees_of_freedom: usize) -> f64 {
    if degrees_of_freedom == 0 {
        return 0.0;
    }
    if chi_squared <= 0.0 {
        return 1.0;
    }
    let df_f64 = u32::try_from(degrees_of_freedom).map_or(0.0, f64::from);
    regularized_gamma_q(df_f64 * 0.5, chi_squared * 0.5)
}

fn regularized_gamma_q(shape_a: f64, val_x: f64) -> f64 {
    let ln_gamma_a = ln_gamma_lanczos(shape_a);
    if val_x < shape_a + 1.0 {
        let (mut ap, mut sum) = (shape_a, 1.0 / shape_a);
        let mut del = sum;
        for _ in 0..200 {
            ap += 1.0;
            del *= val_x / ap;
            sum += del;
            if del.abs() < sum.abs() * 1e-14 {
                break;
            }
        }
        1.0 - (sum * (-val_x + shape_a * val_x.ln() - ln_gamma_a).exp()).clamp(0.0, 1.0)
    } else {
        let tiny = 1e-30;
        let mut term_b = val_x + 1.0 - shape_a;
        let (mut term_c, mut term_d) = (1.0 / tiny, 1.0 / term_b);
        let mut acc_h = term_d;
        for i in 1..=200 {
            let i_f = f64::from(i);
            let an = -i_f * (i_f - shape_a);
            term_b += 2.0;
            term_d = (an * term_d + term_b)
                .abs()
                .max(tiny)
                .copysign(an * term_d + term_b);
            term_c = (term_b + an / term_c)
                .abs()
                .max(tiny)
                .copysign(term_b + an / term_c);
            term_d = 1.0 / term_d;
            let del = term_d * term_c;
            acc_h *= del;
            if (del - 1.0).abs() < 1e-14 {
                break;
            }
        }
        (acc_h * (-val_x + shape_a * val_x.ln() - ln_gamma_a).exp()).clamp(0.0, 1.0)
    }
}

fn ln_gamma_lanczos(arg_z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z_minus_1 = arg_z - 1.0;
    let mut series_sum = COEFFS[0];
    for (idx, &coeff) in COEFFS.iter().enumerate().skip(1) {
        let idx_f64 = u32::try_from(idx).map_or(0.0, f64::from);
        series_sum += coeff / (z_minus_1 + idx_f64);
    }
    let shift_t = z_minus_1 + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z_minus_1 + 0.5) * shift_t.ln() - shift_t
        + series_sum.ln()
}

fn compute_sampler_target_probs(
    base_logits: &[f32],
    top_k: usize,
    top_p: f32,
    min_p: f32,
    temperature: f32,
) -> Vec<f64> {
    let mut active: Vec<(usize, f64)> = base_logits
        .iter()
        .copied()
        .enumerate()
        .map(|(i, l)| (i, f64::from(l)))
        .collect();
    active.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    active.truncate(top_k);
    let max_l = active
        .iter()
        .map(|&(_, l)| l)
        .fold(f64::NEG_INFINITY, f64::max);
    let exp_sum: f64 = active.iter().map(|&(_, l)| (l - max_l).exp()).sum();

    let mut cum_p = 0.0f64;
    let mut top_p_kept = Vec::with_capacity(active.len());
    for (idx, l) in active {
        let p = (l - max_l).exp() / exp_sum;
        top_p_kept.push((idx, l));
        cum_p += p;
        if cum_p >= f64::from(top_p) {
            break;
        }
    }

    let post_max_l = top_p_kept
        .iter()
        .map(|&(_, l)| l)
        .fold(f64::NEG_INFINITY, f64::max);
    let post_exp_sum: f64 = top_p_kept
        .iter()
        .map(|&(_, l)| (l - post_max_l).exp())
        .sum();
    let max_prob = if post_exp_sum > 0.0 {
        1.0 / post_exp_sum
    } else {
        0.0
    };
    let min_p_bound = max_prob * f64::from(min_p);

    let mut kept = Vec::with_capacity(top_p_kept.len());
    for (idx, l) in top_p_kept {
        let p = (l - post_max_l).exp() / post_exp_sum;
        if p < min_p_bound && !kept.is_empty() {
            continue;
        }
        kept.push((idx, l));
    }

    let temp = f64::from(temperature);
    let max_scaled = kept
        .iter()
        .map(|&(_, l)| l / temp)
        .fold(f64::NEG_INFINITY, f64::max);
    let scaled_sum: f64 = kept
        .iter()
        .map(|&(_, l)| ((l / temp) - max_scaled).exp())
        .sum();
    let mut target_probs = vec![0.0f64; base_logits.len()];
    for &(idx, l) in &kept {
        if let Some(slot) = target_probs.get_mut(idx) {
            *slot = ((l / temp) - max_scaled).exp() / scaled_sum;
        }
    }
    target_probs
}

/// Run seeded draws from [`LogitSamplerPipeline`] and verify Pearson's $\chi^2$ goodness-of-fit.
///
/// Executes `config.chi_squared_draws` (default 10,000) draws and asserts $p > 0.001$ against the
/// independently derived post-chain probability distribution (§4.4 / §8.2).
///
/// # Errors
/// Returns [`LlamaCppOracleError::SamplerChiSquaredFailure`] if $p \le 0.001$.
pub fn verify_sampler_chi_squared(
    config: &LlamaCppOracleConfig,
) -> Result<SamplerChiSquaredReport, LlamaCppOracleError> {
    const BASE_LOGITS: [f32; 8] = [2.40, 1.95, 1.50, 1.15, 0.70, 0.25, -0.40, -1.20];
    const TOP_K: usize = 6;
    const TOP_P: f32 = 0.92;
    const MIN_P: f32 = 0.05;
    const TEMPERATURE: f32 = 0.85;

    let target_probs = compute_sampler_target_probs(&BASE_LOGITS, TOP_K, TOP_P, MIN_P, TEMPERATURE);

    let draws = config.chi_squared_draws.max(1_000);
    let mut counts = vec![0usize; BASE_LOGITS.len()];
    let mut pipeline = LogitSamplerPipeline::new(BASE_LOGITS.len());
    for draw_idx in 0..draws {
        let draw_seed = config
            .seed
            .wrapping_add((draw_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let params = SamplingParams {
            temperature: TEMPERATURE,
            top_k: Some(TOP_K),
            top_p: Some(TOP_P),
            min_p: Some(MIN_P),
            seed: Some(draw_seed),
            strategy: SamplingStrategy::Categorical,
            sampler_chain: vec![
                SamplerStage::TopK,
                SamplerStage::TopP,
                SamplerStage::MinP,
                SamplerStage::TempExt,
                SamplerStage::Dist,
            ],
            ..SamplingParams::default()
        };
        let mut logits = BASE_LOGITS;
        let tok = pipeline.sample(&mut logits, &[], None, &params)?;
        let tok_usize = match usize::try_from(tok).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        if let Some(count_slot) = counts.get_mut(tok_usize) {
            *count_slot += 1;
        }
    }

    let n_f64 = u32::try_from(draws).map_or(0.0, f64::from);
    let (mut chi_sq, mut support_bins) = (0.0f64, 0usize);
    let mut empirical_probs = vec![0.0f64; BASE_LOGITS.len()];
    for ((&cnt, &target_p), emp_slot) in counts
        .iter()
        .zip(target_probs.iter())
        .zip(empirical_probs.iter_mut())
    {
        let cnt_f64 = u32::try_from(cnt).map_or(0.0, f64::from);
        *emp_slot = cnt_f64 / n_f64;
        let expected = n_f64 * target_p;
        if cnt > 0 && expected <= 0.0 {
            return Err(LlamaCppOracleError::SamplerChiSquaredFailure {
                chi_squared: f64::INFINITY,
                degrees_of_freedom: 1,
                p_value: 0.0,
                min_p_value: MIN_CHI_SQUARED_P_VALUE,
            });
        }
        if expected >= 5.0 {
            let diff = cnt_f64 - expected;
            chi_sq += (diff * diff) / expected;
            support_bins += 1;
        }
    }
    let degrees_of_freedom = support_bins.saturating_sub(1).max(1);
    let p_value = chi_squared_survival_p_value(chi_sq, degrees_of_freedom);
    if !p_value.is_finite() || p_value <= MIN_CHI_SQUARED_P_VALUE {
        return Err(LlamaCppOracleError::SamplerChiSquaredFailure {
            chi_squared: chi_sq,
            degrees_of_freedom,
            p_value,
            min_p_value: MIN_CHI_SQUARED_P_VALUE,
        });
    }

    Ok(SamplerChiSquaredReport {
        draws,
        degrees_of_freedom,
        chi_squared: chi_sq,
        p_value,
        target_probs,
        empirical_probs,
    })
}

/// Compute the 64-bit FNV-1a digest of a token-ID stream (`&[u32]`).
#[must_use]
pub fn compute_token_stream_fnv1a_digest(tokens: &[u32]) -> u64 {
    let mut hash = FNV_OFFSET_BASIS_64;
    for &tok in tokens {
        for b in tok.to_le_bytes() {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(FNV_PRIME_64);
        }
    }
    hash
}

/// Compute 4-gram repetition ratio and distinct unigram ratio over a token slice.
#[must_use]
pub fn compute_ngram_coherence_ratios(tokens: &[u32]) -> (f64, f64) {
    if tokens.is_empty() {
        return (1.0, 0.0);
    }
    let unique_unigrams: HashSet<u32> = tokens.iter().copied().collect();
    let unique_unigrams_f64 = u32::try_from(unique_unigrams.len()).map_or(0.0, f64::from);
    let tok_len_f64 = u32::try_from(tokens.len()).map_or(1.0, f64::from);
    let distinct_unigram_ratio = unique_unigrams_f64 / tok_len_f64;
    if tokens.len() < 4 {
        return (0.0, distinct_unigram_ratio);
    }
    let total_4grams = tokens.len() - 3;
    let mut unique_4grams: HashSet<[u32; 4]> = HashSet::with_capacity(total_4grams);
    for w in tokens.windows(4) {
        if let &[w0, w1, w2, w3] = w {
            unique_4grams.insert([w0, w1, w2, w3]);
        }
    }
    let unique_quadgrams_f64 = u32::try_from(unique_4grams.len()).map_or(0.0, f64::from);
    let tot_4_f64 = u32::try_from(total_4grams).map_or(1.0, f64::from);
    let four_gram_repetition_ratio = 1.0 - (unique_quadgrams_f64 / tot_4_f64);
    (four_gram_repetition_ratio, distinct_unigram_ratio)
}

fn build_coherence_tokenizer() -> Result<(BpeTokenizer, usize), LlamaCppOracleError> {
    let pieces: [&str; 32] = [
        "The",
        "Ġrust",
        "Ġengine",
        "Ġexecutes",
        "Ġquantized",
        "Ġtensors",
        "Ġwith",
        "Ġstrict",
        "Ġnumerical",
        "Ġparity",
        "Ġacross",
        "Ġevery",
        "Ġlayer",
        "Ġand",
        "Ġverifies",
        "Ġeach",
        "Ġattention",
        "Ġwindow",
        "Ġduring",
        "Ġautoregressive",
        "Ġdecoding",
        "Ġwhile",
        "Ġpreserving",
        "Ġdeterministic",
        "Ġtoken",
        "Ġstreams",
        "Ġunder",
        "Ġbounded",
        "Ġmemory",
        "Ġbudgets",
        "Ġtoday",
        ".",
    ];
    let mut vocab_map = BTreeMap::new();
    for (idx, &piece) in pieces.iter().enumerate() {
        vocab_map.insert(
            piece.to_owned(),
            match u32::try_from(idx).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            },
        );
    }
    vocab_map.insert("<|end_of_text|>".to_owned(), 32);
    let tok_spec = OracleBpeTokenizerJson {
        model: OracleBpeModelSpec {
            model_type: "BPE",
            vocab: vocab_map,
            merges: Vec::new(),
        },
        added_tokens: vec![OracleAddedTokenSpec {
            id: 32,
            content: "<|end_of_text|>",
            special: true,
        }],
        pre_tokenizer: OracleByteLevelPreTokenizerSpec {
            kind: "ByteLevel",
            add_prefix_space: false,
        },
        decoder: OracleByteLevelDecoderSpec { kind: "ByteLevel" },
    };
    let tok_json =
        serde_json::to_value(&tok_spec).map_err(|err| LlamaCppOracleError::TokenizerMismatch {
            family: "BPE",
            detail: format!("failed serializing coherence BPE fixture: {err}"),
        })?;
    let tokenizer = BpeTokenizer::from_json(&tok_json)?;
    Ok((tokenizer, pieces.len()))
}

fn run_single_coherence_pass(seed: u64, vocab_len: usize) -> Result<Vec<u32>, LlamaCppOracleError> {
    let params = SamplingParams {
        temperature: 0.75,
        top_k: Some(8),
        top_p: Some(0.90),
        min_p: Some(0.05),
        repetition_penalty: Some(1.15),
        seed: Some(seed),
        strategy: SamplingStrategy::Categorical,
        dry_config: Some(DryConfig {
            multiplier: 1.25,
            base: 1.75,
            allowed_length: 2,
            penalty_last_n: 64,
            seq_breakers: Vec::new(),
        }),
        sampler_chain: vec![
            SamplerStage::Penalties,
            SamplerStage::Dry,
            SamplerStage::TopK,
            SamplerStage::TopP,
            SamplerStage::MinP,
            SamplerStage::TempExt,
            SamplerStage::Dist,
        ],
        ..SamplingParams::default()
    };
    let mut sampler = LogitSamplerPipeline::new(vocab_len);
    let mut history: Vec<u32> = Vec::with_capacity(COHERENCE_GENERATION_STEPS);
    let mut logits = vec![0.0f32; vocab_len];

    for step in 0..COHERENCE_GENERATION_STEPS {
        let prev_tok = match history.last() {
            Some(&id) => id as usize,
            None => 0,
        };
        for (tok_id, slot) in logits.iter_mut().enumerate() {
            let dist = (tok_id + vocab_len - ((prev_tok + 1 + step.div_euclid(16)) % vocab_len))
                % vocab_len;
            *slot = match dist {
                0 => 3.4,
                1 => 2.6,
                2 => 2.1,
                3 => 1.6,
                4 => 1.1,
                _ => {
                    let dist_f32 =
                        u16::try_from(dist).map_or_else(|_err| f32::from(u16::MAX), f32::from);
                    -0.5 - dist_f32 * 0.08
                }
            };
        }
        let next_id = sampler.sample(&mut logits, &history, None, &params)?;
        history.push(next_id);
    }
    Ok(history)
}

/// Verify run-to-run 64-bit FNV-1a token-ID stream digest reproducibility across 3 consecutive
/// seeded runs and assert text coherence invariants (§8.1).
///
/// # Errors
/// Returns [`LlamaCppOracleError::CoherenceFailure`] or [`LlamaCppOracleError::Core`] if any
/// invariant fails.
pub fn verify_run_to_run_digest_and_text_coherence(
    config: &LlamaCppOracleConfig,
) -> Result<TextCoherenceReport, LlamaCppOracleError> {
    let (tokenizer, vocab_len) = build_coherence_tokenizer()?;
    let mut run_digests = [0u64; CONSECUTIVE_DIGEST_RUNS];
    let mut reference_tokens: Vec<u32> = Vec::new();
    let mut reference_text = String::new();

    for (run_idx, digest_slot) in run_digests.iter_mut().enumerate() {
        let history = run_single_coherence_pass(config.seed, vocab_len)?;
        let digest = compute_token_stream_fnv1a_digest(&history);
        *digest_slot = digest;
        let decoded = tokenizer.decode(&history, false)?;
        if run_idx == 0 {
            reference_tokens = history;
            reference_text = decoded;
        } else {
            let ref_digest = compute_token_stream_fnv1a_digest(&reference_tokens);
            if history != reference_tokens || digest != ref_digest {
                return Err(LlamaCppOracleError::CoherenceFailure {
                    detail: format!("run {run_idx} digest {digest:#018x} != {ref_digest:#018x}"),
                });
            }
        }
    }

    if reference_text.trim().is_empty()
        || !reference_text
            .chars()
            .all(|c| !c.is_control() || c == '\n' || c == '\t')
    {
        return Err(LlamaCppOracleError::CoherenceFailure {
            detail: "decoded text is empty or contains control characters".to_owned(),
        });
    }

    let (four_gram_rep, distinct_unigram) = compute_ngram_coherence_ratios(&reference_tokens);
    if four_gram_rep >= MAX_FOUR_GRAM_REPETITION_RATIO {
        return Err(LlamaCppOracleError::CoherenceFailure {
            detail: format!(
                "4-gram repetition ratio {four_gram_rep:.4} >= {MAX_FOUR_GRAM_REPETITION_RATIO:.4}"
            ),
        });
    }
    if distinct_unigram < MIN_DISTINCT_UNIGRAM_RATIO {
        return Err(LlamaCppOracleError::CoherenceFailure {
            detail: format!(
                "distinct unigram ratio {distinct_unigram:.4} < {MIN_DISTINCT_UNIGRAM_RATIO:.4}"
            ),
        });
    }

    Ok(TextCoherenceReport {
        run_digests,
        tokens: reference_tokens,
        decoded_text: reference_text,
        four_gram_repetition_ratio: four_gram_rep,
        distinct_unigram_ratio: distinct_unigram,
    })
}

/// Aggregate report returned by [`run_all_llama_cpp_oracle_checks`].
#[derive(Debug, Clone)]
pub struct LlamaCppFullOracleReport {
    /// Tokenizer parity report.
    pub tokenizer: TokenizerParityReport,
    /// Logit parity report.
    pub logits: LogitParityReport,
    /// Quant block oracle report.
    pub quant_blocks: QuantBlockOracleReport,
    /// Sampler chi-squared report.
    pub sampler_chi_squared: SamplerChiSquaredReport,
    /// Run-to-run digest and text coherence report.
    pub coherence: TextCoherenceReport,
}

/// Execute all 5 `llama.cpp` parity and regression oracle checks (`§8.1`).
///
/// # Errors
/// Propagates the first [`LlamaCppOracleError`] encountered across any of the 5 checks.
pub fn run_all_llama_cpp_oracle_checks(
    config: &LlamaCppOracleConfig,
) -> Result<LlamaCppFullOracleReport, LlamaCppOracleError> {
    Ok(LlamaCppFullOracleReport {
        tokenizer: verify_tokenizer_parity(config)?,
        logits: verify_first_token_logits_and_greedy_decode(config)?,
        quant_blocks: verify_quant_block_dequant_and_dot_parity(config)?,
        sampler_chi_squared: verify_sampler_chi_squared(config)?,
        coherence: verify_run_to_run_digest_and_text_coherence(config)?,
    })
}
