//! KLD statistics against a saved base-logits file (`flm eval --kld-base-out` / `--kld-base`, `L146.A.1`).
//!
//! Implements:
//! 1. Versioned base-logits file (`KldBaseFile`) storing `u16`-quantized log-probabilities
//!    with a per-token `(min, scale)` pair (`llama.cpp` layout) and loud version/shape errors.
//! 2. Forward KL divergence (`KL(P_base || Q_candidate) = sum_i P_base(i) * (ln P_base(i) - ln Q(i))`)
//!    with `mean`, `median`, `p1`, `p5`, `p95`, `p99`, `max`, `min`, `std_dev`, and `std_err`.
//! 3. Top-1 agreement, RMS $\Delta p$ with percentiles, and $\ln(\mathrm{PPL}(Q)/\mathrm{PPL}(\text{base}))$
//!    with standard errors.

use std::path::Path;

use flm_common::{Error, Result};
use serde::{Deserialize, Serialize};

use crate::{
    Engine,
    decode::decode_step,
    eval::perplexity::{PplReport, negative_log_likelihood_f64},
};

/// 8-byte magic header identifying a `ferrisLM` KLD base-logits archive (`L146.A.1`).
pub const KLD_BASE_MAGIC: [u8; 8] = *b"FLMKLDB\0";

/// Current binary format version for `KldBaseFile` (`L146.A.1`).
pub const KLD_BASE_VERSION: u32 = 1;

const HEADER_FIXED_BYTES: usize = 40;
const TOKEN_RECORD_HEADER_BYTES: usize = 12;
const MIN_CORPUS_TOKENS: usize = 2;
const PROB_FLOOR_F64: f64 = 1e-30;
const PERCENT_DENOM: usize = 100;
const PERCENT_DENOM_F64: f64 = 100.0;
const P1_NUMER: usize = 1;
const P5_NUMER: usize = 5;
const P50_NUMER: usize = 50;
const P95_NUMER: usize = 95;
const P99_NUMER: usize = 99;

/// Per-token `u16`-quantized log-probability vector with `(min, scale)` pair (`llama.cpp` layout, `L146.A.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenQuantizedLogProbs {
    /// Ground-truth target token ID at this scored position.
    pub target_token: u32,
    /// Minimum log-probability (`min_i ln P(i)`) across the vocabulary at this position.
    pub min: f32,
    /// Affine quantization scale (`(max_i ln P(i) - min_i ln P(i)) / 65535.0`).
    pub scale: f32,
    /// Quantized `u16` log-probabilities for each vocabulary entry `0..vocab_size`.
    pub quants: Vec<u16>,
}

/// Versioned base-logits archive produced by `flm eval --kld-base-out` and read by `flm eval --kld-base` (`L146.A.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KldBaseFile {
    /// Binary format version (`KLD_BASE_VERSION`).
    pub version: u32,
    /// Vocabulary size $V$.
    pub vocab_size: u32,
    /// Context window length used when evaluating the base model.
    pub ctx: u32,
    /// Sliding-window stride used when evaluating the base model.
    pub stride: u32,
    /// Full sequence of corpus token IDs evaluated to produce this base file.
    pub corpus_tokens: Vec<u32>,
    /// Exact `f64` sum of negative log-likelihoods on the base model.
    pub base_nll_sum: f64,
    /// Per-token quantized log-probability records across all scored positions.
    pub tokens: Vec<TokenQuantizedLogProbs>,
}

/// Order statistics and sample uncertainty over per-token evaluation metrics (`L146.A.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DistributionPercentiles {
    /// Sample mean across evaluated token positions.
    pub mean: f64,
    /// Standard error of the sample mean (`std_dev / sqrt(n)`).
    pub std_err: f64,
    /// Sample standard deviation across evaluated token positions.
    pub std_dev: f64,
    /// Minimum observed value.
    pub min: f64,
    /// 1st percentile (`p1`).
    pub p1: f64,
    /// 5th percentile (`p5`).
    pub p5: f64,
    /// 50th percentile / median (`p50`).
    pub median: f64,
    /// 95th percentile (`p95`).
    pub p95: f64,
    /// 99th percentile (`p99`).
    pub p99: f64,
    /// Maximum observed value.
    pub max: f64,
}

/// Full KLD, top-1 agreement, RMS $\Delta p$, and $\ln(\mathrm{PPL}(Q)/\mathrm{PPL}(\text{base}))$ statistics (`L146.A.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KldStatsReport {
    /// Total number of scored token positions $T$.
    pub tokens: u64,
    /// Vocabulary size $V$.
    pub vocab_size: usize,
    /// Number of context chunks evaluated.
    pub chunks: u32,
    /// Base model perplexity $\mathrm{PPL}(\text{base})$.
    pub ppl_base: f64,
    /// Standard error of $\mathrm{PPL}(\text{base})$.
    pub ppl_base_std_err: f64,
    /// Candidate model perplexity $\mathrm{PPL}(Q)$.
    pub ppl_candidate: f64,
    /// Standard error of $\mathrm{PPL}(Q)$.
    pub ppl_candidate_std_err: f64,
    /// Forward KL divergence $\mathrm{KL}(P_{\text{base}} \parallel Q_{\text{candidate}})$ percentiles and mean/SE.
    pub kld: DistributionPercentiles,
    /// Top-1 agreement rate in `[0.0, 1.0]` ("same top p").
    pub top1_agreement: f64,
    /// Standard error of `top1_agreement`.
    pub top1_agreement_std_err: f64,
    /// Overall root-mean-square probability difference $\mathrm{RMS}\,\Delta p$.
    pub rms_delta_p: f64,
    /// Standard error of `rms_delta_p`.
    pub rms_delta_p_std_err: f64,
    /// Per-token $\mathrm{RMS}\,\Delta p$ percentiles (`mean`, `median`, `p1`, `p5`, `p95`, `p99`, `max`).
    pub delta_p: DistributionPercentiles,
    /// Log-perplexity ratio $\ln(\mathrm{PPL}(Q) / \mathrm{PPL}(\text{base}))$.
    pub ln_ppl_ratio: f64,
    /// Standard error of $\ln(\mathrm{PPL}(Q) / \mathrm{PPL}(\text{base}))$.
    pub ln_ppl_ratio_std_err: f64,
}

fn usize_to_f64(n: usize) -> Result<f64> {
    let n_u32 = u32::try_from(n).map_err(|err| {
        Error::InvalidShape(format!("token/sample count {n} exceeds u32::MAX: {err}"))
    })?;
    Ok(f64::from(n_u32))
}

fn f32_to_u16_clamped(val: f32) -> u16 {
    if !val.is_finite() || val <= 0.0 {
        return 0;
    }
    if val >= f32::from(u16::MAX) {
        return u16::MAX;
    }
    let rounded = val.round();
    let mut lo: u16 = 0;
    let mut hi: u16 = u16::MAX;
    while lo < hi {
        let mid = lo.saturating_add((hi - lo).div_ceil(2));
        if f32::from(mid) <= rounded {
            lo = mid;
        } else {
            hi = mid.saturating_sub(1);
        }
    }
    lo
}

/// Convert raw `f32` logits into normalized `f64` log-probabilities (`ln P(i) = z_i - ln sum_j exp(z_j)`).
///
/// # Errors
/// Returns [`Error`] if `logits` is empty or contains non-finite values.
pub fn logits_to_log_probs_f64(logits: &[f32]) -> Result<Vec<f64>> {
    let raw: Vec<f64> = logits.iter().map(|&v| f64::from(v)).collect();
    normalize_log_probs_f64(&raw)
}

fn normalize_log_probs_f64(raw_log_probs: &[f64]) -> Result<Vec<f64>> {
    if raw_log_probs.is_empty() {
        return Err(Error::InvalidShape(
            "cannot normalize empty log-probability vector".to_owned(),
        ));
    }
    let mut max_lp = f64::NEG_INFINITY;
    for &lp in raw_log_probs {
        if !lp.is_finite() {
            return Err(Error::Compute(
                "non-finite log-probability encountered during normalization".to_owned(),
            ));
        }
        if lp > max_lp {
            max_lp = lp;
        }
    }
    let sum_exp: f64 = raw_log_probs.iter().map(|&lp| (lp - max_lp).exp()).sum();
    let lse = max_lp + sum_exp.ln();
    Ok(raw_log_probs.iter().map(|&lp| lp - lse).collect())
}

impl TokenQuantizedLogProbs {
    /// Quantize raw `f32` logits into a `u16` log-probability record with `(min, scale)`.
    ///
    /// # Errors
    /// Returns [`Error`] if `logits` is empty, contains non-finite values, or `target_token` is out of bounds.
    pub fn from_logits(logits: &[f32], target_token: u32) -> Result<Self> {
        let log_probs_f64 = logits_to_log_probs_f64(logits)?;
        Self::from_log_probs_f64(&log_probs_f64, target_token)
    }

    /// Quantize normalized `f64` log-probabilities into a `u16` record with `(min, scale)`.
    ///
    /// # Errors
    /// Returns [`Error`] if `log_probs` is empty, non-finite, or `target_token` is out of bounds.
    pub fn from_log_probs_f64(log_probs: &[f64], target_token: u32) -> Result<Self> {
        let normalized = normalize_log_probs_f64(log_probs)?;
        if (target_token as usize) >= normalized.len() {
            return Err(Error::InvalidShape(format!(
                "target_token {target_token} out of bounds for vocab_size {}",
                normalized.len()
            )));
        }
        let mut min_lp = f32::INFINITY;
        let mut max_lp = f32::NEG_INFINITY;
        let mut lp_f32 = Vec::with_capacity(normalized.len());
        for &val in &normalized {
            let clamped = val.clamp(f64::from(f32::MIN), f64::from(f32::MAX));
            let v32 = clamped.to_string().parse::<f32>().map_err(|err| {
                Error::Compute(format!("failed converting log-prob to f32: {err}"))
            })?;
            min_lp = min_lp.min(v32);
            max_lp = max_lp.max(v32);
            lp_f32.push(v32);
        }
        let span = max_lp - min_lp;
        let scale = if span > 0.0 {
            span / f32::from(u16::MAX)
        } else {
            0.0
        };
        let quants: Vec<u16> = lp_f32
            .iter()
            .map(|&v| {
                if scale > 0.0 {
                    f32_to_u16_clamped((v - min_lp) / scale)
                } else {
                    0
                }
            })
            .collect();
        Ok(Self {
            target_token,
            min: min_lp,
            scale,
            quants,
        })
    }

    /// Construct a quantized log-probability record from a probability distribution $P(i) > 0$.
    ///
    /// # Errors
    /// Returns [`Error`] if `probs` is empty, has negative or non-finite entries, or does not have positive mass.
    pub fn from_probabilities(probs: &[f64], target_token: u32) -> Result<Self> {
        let log_probs = probabilities_to_log_probs_f64(probs)?;
        Self::from_log_probs_f64(&log_probs, target_token)
    }

    /// Dequantize this `u16` record back into normalized `f64` log-probabilities $\ln P_{\text{base}}(i)$.
    ///
    /// # Errors
    /// Returns [`Error`] if the record is empty or contains non-finite scale/min values.
    pub fn dequantize_log_probs_f64(&self) -> Result<Vec<f64>> {
        let min_f64 = f64::from(self.min);
        let scale_f64 = f64::from(self.scale);
        let raw: Vec<f64> = self
            .quants
            .iter()
            .map(|&q| min_f64 + f64::from(q) * scale_f64)
            .collect();
        normalize_log_probs_f64(&raw)
    }
}

/// Convert a probability distribution $P(i)$ into normalized `f64` log-probabilities $\ln P(i)$.
///
/// # Errors
/// Returns [`Error`] if `probs` is empty, contains negative/non-finite entries, or sums to zero.
pub fn probabilities_to_log_probs_f64(probs: &[f64]) -> Result<Vec<f64>> {
    if probs.is_empty() {
        return Err(Error::InvalidShape(
            "probability distribution cannot be empty".to_owned(),
        ));
    }
    let mut sum = 0.0_f64;
    for &p in probs {
        if !p.is_finite() || p < 0.0 {
            return Err(Error::InvalidShape(format!(
                "probability entry must be finite and non-negative, got {p}"
            )));
        }
        sum += p;
    }
    if sum <= 0.0 {
        return Err(Error::InvalidShape(
            "probability distribution sum must be strictly positive".to_owned(),
        ));
    }
    let raw_lp: Vec<f64> = probs
        .iter()
        .map(|&p| ((p / sum).max(PROB_FLOOR_F64)).ln())
        .collect();
    normalize_log_probs_f64(&raw_lp)
}

impl KldBaseFile {
    /// Serialize this `KldBaseFile` into its versioned binary representation.
    ///
    /// # Errors
    /// Returns [`Error`] if dimensions or token counts overflow `u32` or do not match `vocab_size`.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        if self.vocab_size == 0 {
            return Err(Error::InvalidShape(
                "KldBaseFile vocab_size must be > 0".to_owned(),
            ));
        }
        if self.tokens.is_empty() {
            return Err(Error::InvalidShape(
                "KldBaseFile must contain at least 1 token record".to_owned(),
            ));
        }
        let num_tokens_u32 = u32::try_from(self.tokens.len()).map_err(|err| {
            Error::InvalidShape(format!("KldBaseFile token count overflow: {err}"))
        })?;
        let corpus_len_u32 = u32::try_from(self.corpus_tokens.len()).map_err(|err| {
            Error::InvalidShape(format!("KldBaseFile corpus_tokens length overflow: {err}"))
        })?;
        let vocab_usize = self.vocab_size as usize;
        let record_bytes = TOKEN_RECORD_HEADER_BYTES.saturating_add(vocab_usize.saturating_mul(2));
        let total_bytes = HEADER_FIXED_BYTES
            .saturating_add(self.corpus_tokens.len().saturating_mul(4))
            .saturating_add(self.tokens.len().saturating_mul(record_bytes));

        let mut buf = Vec::with_capacity(total_bytes);
        buf.extend_from_slice(&KLD_BASE_MAGIC);
        buf.extend_from_slice(&self.version.to_le_bytes());
        buf.extend_from_slice(&self.vocab_size.to_le_bytes());
        buf.extend_from_slice(&num_tokens_u32.to_le_bytes());
        buf.extend_from_slice(&self.ctx.to_le_bytes());
        buf.extend_from_slice(&self.stride.to_le_bytes());
        buf.extend_from_slice(&corpus_len_u32.to_le_bytes());
        buf.extend_from_slice(&self.base_nll_sum.to_le_bytes());

        for &tok in &self.corpus_tokens {
            buf.extend_from_slice(&tok.to_le_bytes());
        }

        for (idx, rec) in self.tokens.iter().enumerate() {
            if rec.quants.len() != vocab_usize {
                return Err(Error::InvalidShape(format!(
                    "KldBaseFile token {idx} quant length {} != vocab_size {vocab_usize}",
                    rec.quants.len()
                )));
            }
            buf.extend_from_slice(&rec.target_token.to_le_bytes());
            buf.extend_from_slice(&rec.min.to_le_bytes());
            buf.extend_from_slice(&rec.scale.to_le_bytes());
            for &q in &rec.quants {
                buf.extend_from_slice(&q.to_le_bytes());
            }
        }
        Ok(buf)
    }

    /// Deserialize and validate a `KldBaseFile` from raw bytes, failing loudly on magic, version, or shape mismatch.
    ///
    /// # Errors
    /// Returns [`Error`] if the magic header, version, or payload size is invalid.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < HEADER_FIXED_BYTES {
            return Err(Error::Config(format!(
                "KLD base file truncated: expected at least {HEADER_FIXED_BYTES} header bytes, got {}",
                bytes.len()
            )));
        }
        let magic = bytes
            .get(0..8)
            .ok_or_else(|| Error::Config("missing KLD base magic header".to_owned()))?;
        if magic != KLD_BASE_MAGIC {
            return Err(Error::Config(format!(
                "KLD base file magic mismatch: expected {KLD_BASE_MAGIC:?}, got {magic:?}"
            )));
        }
        let version = read_u32_le(bytes, 8)?;
        if version != KLD_BASE_VERSION {
            return Err(Error::Config(format!(
                "KLD base file version mismatch: expected version {KLD_BASE_VERSION}, got version {version}"
            )));
        }
        let vocab_size = read_u32_le(bytes, 12)?;
        let num_tokens = read_u32_le(bytes, 16)?;
        let ctx = read_u32_le(bytes, 20)?;
        let stride = read_u32_le(bytes, 24)?;
        let corpus_len = read_u32_le(bytes, 28)?;
        let base_nll_sum = read_f64_le(bytes, 32)?;

        if vocab_size == 0 || num_tokens == 0 {
            return Err(Error::InvalidShape(format!(
                "KLD base file has invalid header dimensions: vocab_size={vocab_size}, num_tokens={num_tokens}"
            )));
        }

        let (vocab_len, token_count, corpus_count) = (
            vocab_size as usize,
            num_tokens as usize,
            corpus_len as usize,
        );
        let record_bytes = TOKEN_RECORD_HEADER_BYTES.saturating_add(vocab_len.saturating_mul(2));
        let expected_bytes = HEADER_FIXED_BYTES
            .saturating_add(corpus_count.saturating_mul(4))
            .saturating_add(token_count.saturating_mul(record_bytes));
        if bytes.len() != expected_bytes {
            return Err(Error::InvalidShape(format!(
                "KLD base file shape/size mismatch: expected {expected_bytes} bytes for vocab_size={vocab_size} and num_tokens={num_tokens}, got {} bytes",
                bytes.len()
            )));
        }

        let mut cursor = HEADER_FIXED_BYTES;
        let mut corpus_tokens = Vec::with_capacity(corpus_count);
        for _ in 0..corpus_count {
            corpus_tokens.push(read_u32_le(bytes, cursor)?);
            cursor = cursor.saturating_add(4);
        }
        let mut tokens = Vec::with_capacity(token_count);
        for _ in 0..token_count {
            let target_token = read_u32_le(bytes, cursor)?;
            let min = read_f32_le(bytes, cursor.saturating_add(4))?;
            let scale = read_f32_le(bytes, cursor.saturating_add(8))?;
            cursor = cursor.saturating_add(TOKEN_RECORD_HEADER_BYTES);
            let mut quants = Vec::with_capacity(vocab_len);
            for _ in 0..vocab_len {
                quants.push(read_u16_le(bytes, cursor)?);
                cursor = cursor.saturating_add(2);
            }
            tokens.push(TokenQuantizedLogProbs {
                target_token,
                min,
                scale,
                quants,
            });
        }
        Ok(Self {
            version,
            vocab_size,
            ctx,
            stride,
            corpus_tokens,
            base_nll_sum,
            tokens,
        })
    }

    /// Write this `KldBaseFile` to `path`.
    ///
    /// # Errors
    /// Returns [`Error`] if serialization or file I/O fails.
    pub fn write_to_file(&self, path: &Path) -> Result<()> {
        std::fs::write(path, self.to_bytes()?).map_err(Error::Io)
    }

    /// Read and validate a `KldBaseFile` from `path`.
    ///
    /// # Errors
    /// Returns [`Error`] if reading fails or if magic/version/shape validation fails.
    pub fn read_from_file(path: &Path) -> Result<Self> {
        Self::from_bytes(&std::fs::read(path).map_err(Error::Io)?)
    }
}

fn read_le_array<const N: usize>(bytes: &[u8], offset: usize) -> Result<[u8; N]> {
    let slice = bytes
        .get(offset..offset.saturating_add(N))
        .ok_or_else(|| Error::Config("unexpected EOF reading KLD base file".to_owned()))?;
    slice
        .try_into()
        .map_err(|err| Error::Config(format!("KLD slice conversion failed: {err}")))
}

fn read_u16_le(bytes: &[u8], offset: usize) -> Result<u16> {
    Ok(u16::from_le_bytes(read_le_array::<2>(bytes, offset)?))
}
fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(read_le_array::<4>(bytes, offset)?))
}
fn read_f32_le(bytes: &[u8], offset: usize) -> Result<f32> {
    Ok(f32::from_le_bytes(read_le_array::<4>(bytes, offset)?))
}
fn read_f64_le(bytes: &[u8], offset: usize) -> Result<f64> {
    Ok(f64::from_le_bytes(read_le_array::<8>(bytes, offset)?))
}

impl DistributionPercentiles {
    /// Compute `mean`, `std_err`, `std_dev`, `min`, `p1`, `p5`, `median`, `p95`, `p99`, and `max` from `samples`.
    ///
    /// # Errors
    /// Returns [`Error`] if `samples` is empty or contains non-finite values.
    pub fn from_samples(samples: &[f64]) -> Result<Self> {
        if samples.is_empty() {
            return Err(Error::InvalidShape(
                "cannot compute DistributionPercentiles from empty sample slice".to_owned(),
            ));
        }
        if samples.iter().any(|v| !v.is_finite()) {
            return Err(Error::Compute(
                "non-finite sample value in DistributionPercentiles".to_owned(),
            ));
        }
        let n_f64 = usize_to_f64(samples.len())?;
        let mean = samples.iter().sum::<f64>() / n_f64;
        let (std_dev, std_err) = if samples.len() > 1 {
            let n_minus_1 = usize_to_f64(samples.len().saturating_sub(1))?;
            let var = samples.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / n_minus_1;
            let sd = var.max(0.0).sqrt();
            (sd, sd / n_f64.sqrt())
        } else {
            (0.0, 0.0)
        };
        let mut sorted = samples.to_vec();
        sorted.sort_by(f64::total_cmp);
        let min = *sorted
            .first()
            .ok_or_else(|| Error::InvalidShape("empty sorted samples".to_owned()))?;
        let max = *sorted
            .last()
            .ok_or_else(|| Error::InvalidShape("empty sorted samples".to_owned()))?;
        Ok(Self {
            mean,
            std_err,
            std_dev,
            min,
            p1: interpolate_percentile(&sorted, P1_NUMER)?,
            p5: interpolate_percentile(&sorted, P5_NUMER)?,
            median: interpolate_percentile(&sorted, P50_NUMER)?,
            p95: interpolate_percentile(&sorted, P95_NUMER)?,
            p99: interpolate_percentile(&sorted, P99_NUMER)?,
            max,
        })
    }
}

fn interpolate_percentile(sorted: &[f64], pct_numer: usize) -> Result<f64> {
    let last = sorted.len().saturating_sub(1);
    let scaled = pct_numer.saturating_mul(last);
    let lo = scaled.div_euclid(PERCENT_DENOM);
    let rem = scaled % PERCENT_DENOM;
    let hi = if rem == 0 {
        lo
    } else {
        lo.saturating_add(1).min(last)
    };
    let v_lo = *sorted
        .get(lo)
        .ok_or_else(|| Error::InvalidShape("percentile lower index out of bounds".to_owned()))?;
    let v_hi = *sorted
        .get(hi)
        .ok_or_else(|| Error::InvalidShape("percentile upper index out of bounds".to_owned()))?;
    let frac = usize_to_f64(rem)? / PERCENT_DENOM_F64;
    Ok(v_lo * (1.0 - frac) + v_hi * frac)
}

/// Compute forward KL divergence (`KL(P_base || Q_candidate) = sum_i P_base(i) * (ln P_base(i) - ln Q(i))`).
///
/// # Errors
/// Returns [`Error`] if `base_log_probs` and `candidate_log_probs` are empty or have different lengths.
pub fn kl_divergence_log_probs(base_log_probs: &[f64], candidate_log_probs: &[f64]) -> Result<f64> {
    if base_log_probs.is_empty() || base_log_probs.len() != candidate_log_probs.len() {
        return Err(Error::InvalidShape(format!(
            "KL divergence log-prob length mismatch: base={} vs candidate={}",
            base_log_probs.len(),
            candidate_log_probs.len()
        )));
    }
    let mut kld = 0.0_f64;
    for (&lp_base, &lp_cand) in base_log_probs.iter().zip(candidate_log_probs.iter()) {
        let p_base = lp_base.exp();
        if p_base > 0.0 {
            kld += p_base * (lp_base - lp_cand);
        }
    }
    Ok(kld.max(0.0))
}

fn argmax_f64(values: &[f64]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(idx, _)| idx)
}

/// Compute full KLD, top-1 agreement, RMS $\Delta p$, and $\ln(\mathrm{PPL}(Q)/\mathrm{PPL}(\text{base}))$ statistics
/// from normalized per-token log-probability vectors (`L146.A.1`).
///
/// # Errors
/// Returns [`Error`] if dimensions mismatch or inputs are empty.
pub fn compute_kld_stats_from_log_probs(
    base_log_probs: &[Vec<f64>],
    candidate_log_probs: &[Vec<f64>],
    target_tokens: &[u32],
    chunks: u32,
) -> Result<KldStatsReport> {
    if base_log_probs.is_empty()
        || base_log_probs.len() != candidate_log_probs.len()
        || base_log_probs.len() != target_tokens.len()
    {
        return Err(Error::InvalidShape(format!(
            "KLD evaluation token count mismatch: base={}, candidate={}, targets={}",
            base_log_probs.len(),
            candidate_log_probs.len(),
            target_tokens.len()
        )));
    }
    let vocab_size = base_log_probs.first().map_or(0, Vec::len);
    if vocab_size == 0 {
        return Err(Error::InvalidShape(
            "KLD evaluation vocab_size must be > 0".to_owned(),
        ));
    }
    let vocab_f64 = usize_to_f64(vocab_size)?;

    let num_tokens = base_log_probs.len();
    let mut kld_samples = Vec::with_capacity(num_tokens);
    let mut rms_dp_samples = Vec::with_capacity(num_tokens);
    let mut top1_matches = Vec::with_capacity(num_tokens);
    let mut base_nlls = Vec::with_capacity(num_tokens);
    let mut cand_nlls = Vec::with_capacity(num_tokens);
    let mut delta_nlls = Vec::with_capacity(num_tokens);
    let mut global_sq_dp_sum = 0.0_f64;

    for (pos, ((lp_base_raw, lp_cand_raw), &target_tok)) in base_log_probs
        .iter()
        .zip(candidate_log_probs.iter())
        .zip(target_tokens.iter())
        .enumerate()
    {
        if lp_base_raw.len() != vocab_size || lp_cand_raw.len() != vocab_size {
            return Err(Error::InvalidShape(format!(
                "KLD vocab_size mismatch at position {pos}: expected {vocab_size}, got base={} candidate={}",
                lp_base_raw.len(),
                lp_cand_raw.len()
            )));
        }
        let lp_base = normalize_log_probs_f64(lp_base_raw)?;
        let lp_cand = normalize_log_probs_f64(lp_cand_raw)?;
        kld_samples.push(kl_divergence_log_probs(&lp_base, &lp_cand)?);
        let same_top = argmax_f64(&lp_base) == argmax_f64(&lp_cand);
        top1_matches.push(if same_top { 1.0_f64 } else { 0.0_f64 });

        let sq_dp_sum: f64 = lp_base
            .iter()
            .zip(lp_cand.iter())
            .map(|(&b, &c)| (b.exp() - c.exp()).powi(2))
            .sum();
        global_sq_dp_sum += sq_dp_sum;
        rms_dp_samples.push((sq_dp_sum / vocab_f64).sqrt());

        let target_idx = target_tok as usize;
        let nll_b = -*lp_base.get(target_idx).ok_or_else(|| {
            Error::InvalidShape(format!(
                "target token {target_tok} at position {pos} out of bounds for vocab_size {vocab_size}"
            ))
        })?;
        let nll_c = -*lp_cand.get(target_idx).ok_or_else(|| {
            Error::InvalidShape(format!(
                "target token {target_tok} at position {pos} out of bounds for vocab_size {vocab_size}"
            ))
        })?;
        base_nlls.push(nll_b);
        cand_nlls.push(nll_c);
        delta_nlls.push(nll_c - nll_b);
    }

    let kld = DistributionPercentiles::from_samples(&kld_samples)?;
    let delta_p = DistributionPercentiles::from_samples(&rms_dp_samples)?;
    let top1_stats = DistributionPercentiles::from_samples(&top1_matches)?;
    let base_nll_stats = DistributionPercentiles::from_samples(&base_nlls)?;
    let cand_nll_stats = DistributionPercentiles::from_samples(&cand_nlls)?;
    let delta_nll_stats = DistributionPercentiles::from_samples(&delta_nlls)?;

    let total_elements_f64 = usize_to_f64(num_tokens.saturating_mul(vocab_size))?;
    let rms_delta_p = (global_sq_dp_sum / total_elements_f64).sqrt();
    let ppl_base = base_nll_stats.mean.exp();
    let ppl_candidate = cand_nll_stats.mean.exp();

    Ok(KldStatsReport {
        tokens: num_tokens as u64,
        vocab_size,
        chunks: chunks.max(1),
        ppl_base,
        ppl_base_std_err: ppl_base * base_nll_stats.std_err,
        ppl_candidate,
        ppl_candidate_std_err: ppl_candidate * cand_nll_stats.std_err,
        kld,
        top1_agreement: top1_stats.mean,
        top1_agreement_std_err: top1_stats.std_err,
        rms_delta_p,
        rms_delta_p_std_err: delta_p.std_err,
        delta_p,
        ln_ppl_ratio: delta_nll_stats.mean,
        ln_ppl_ratio_std_err: delta_nll_stats.std_err,
    })
}

/// Compute full KLD statistics directly from per-token probability distributions $P_{\text{base}}$ and $Q_{\text{candidate}}$ (`L146.A.1`).
///
/// # Errors
/// Returns [`Error`] if distributions are empty, have mismatched dimensions, or contain invalid probabilities.
pub fn compute_kld_stats_from_distributions(
    base_probs: &[Vec<f64>],
    candidate_probs: &[Vec<f64>],
    target_tokens: &[u32],
) -> Result<KldStatsReport> {
    let base_lps = base_probs
        .iter()
        .map(|d| probabilities_to_log_probs_f64(d))
        .collect::<Result<Vec<_>>>()?;
    let cand_lps = candidate_probs
        .iter()
        .map(|d| probabilities_to_log_probs_f64(d))
        .collect::<Result<Vec<_>>>()?;
    compute_kld_stats_from_log_probs(&base_lps, &cand_lps, target_tokens, 1)
}

/// Collect a versioned `KldBaseFile` and `PplReport` by running teacher-forced sliding-window evaluation (`L146.A.1`).
///
/// # Errors
/// Returns [`Error`] if `token_ids.len() < 2`, `ctx < 2`, `stride == 0 || stride > ctx`, or model execution fails.
pub fn collect_kld_base(
    engine: &mut Engine,
    token_ids: &[u32],
    ctx: usize,
    stride: usize,
) -> Result<(PplReport, KldBaseFile)> {
    let (ppl_report, tokens) = collect_teacher_forced_log_probs(engine, token_ids, ctx, stride)?;
    let vocab_size = u32::try_from(engine.model.config.vocab_size)
        .map_err(|e| Error::InvalidShape(format!("vocab_size overflow: {e}")))?;
    let ctx_u32 =
        u32::try_from(ctx).map_err(|e| Error::InvalidShape(format!("ctx overflow: {e}")))?;
    let stride_u32 =
        u32::try_from(stride).map_err(|e| Error::InvalidShape(format!("stride overflow: {e}")))?;
    Ok((
        ppl_report.clone(),
        KldBaseFile {
            version: KLD_BASE_VERSION,
            vocab_size,
            ctx: ctx_u32,
            stride: stride_u32,
            corpus_tokens: token_ids.to_vec(),
            base_nll_sum: ppl_report.nll_sum,
            tokens,
        },
    ))
}

/// Evaluate `engine` against a saved `KldBaseFile` and compute the full [`KldStatsReport`] (`L146.A.1`).
///
/// # Errors
/// Returns [`Error`] if `vocab_size`, corpus tokens, or scored position counts do not match `base`.
pub fn evaluate_kld_against_base(
    engine: &mut Engine,
    base: &KldBaseFile,
    override_tokens: Option<&[u32]>,
    override_ctx: Option<usize>,
    override_stride: Option<usize>,
) -> Result<KldStatsReport> {
    let model_vocab = engine.model.config.vocab_size;
    if (base.vocab_size as usize) != model_vocab {
        return Err(Error::InvalidShape(format!(
            "KLD base vocab_size mismatch: base file has vocab_size={}, candidate model has vocab_size={model_vocab}",
            base.vocab_size
        )));
    }
    let corpus = match override_tokens {
        Some(tokens)
            if !base.corpus_tokens.is_empty() && tokens != base.corpus_tokens.as_slice() =>
        {
            return Err(Error::InvalidShape(format!(
                "KLD base corpus mismatch: base file has {} corpus tokens, candidate provided {} differing tokens",
                base.corpus_tokens.len(),
                tokens.len()
            )));
        }
        Some(tokens) => tokens,
        None if base.corpus_tokens.len() < MIN_CORPUS_TOKENS => {
            return Err(Error::Config(
                "KLD base file has no stored corpus tokens and no `--ppl`/`--corpus` was provided"
                    .to_owned(),
            ));
        }
        None => base.corpus_tokens.as_slice(),
    };
    let ctx = override_ctx.unwrap_or(base.ctx as usize);
    let stride = override_stride.unwrap_or(base.stride as usize);

    let (cand_ppl, cand_records) = collect_teacher_forced_log_probs(engine, corpus, ctx, stride)?;
    if cand_records.len() != base.tokens.len() {
        return Err(Error::InvalidShape(format!(
            "KLD base scored token count mismatch: base file has {} positions, candidate produced {} positions",
            base.tokens.len(),
            cand_records.len()
        )));
    }

    let mut base_lps = Vec::with_capacity(base.tokens.len());
    let mut cand_lps = Vec::with_capacity(cand_records.len());
    let mut target_tokens = Vec::with_capacity(base.tokens.len());
    for (idx, (b_rec, c_rec)) in base.tokens.iter().zip(cand_records.iter()).enumerate() {
        if b_rec.target_token != c_rec.target_token {
            return Err(Error::InvalidShape(format!(
                "KLD target token mismatch at scored position {idx}: base={} vs candidate={}",
                b_rec.target_token, c_rec.target_token
            )));
        }
        base_lps.push(b_rec.dequantize_log_probs_f64()?);
        cand_lps.push(c_rec.dequantize_log_probs_f64()?);
        target_tokens.push(b_rec.target_token);
    }
    compute_kld_stats_from_log_probs(&base_lps, &cand_lps, &target_tokens, cand_ppl.chunks)
}

fn collect_teacher_forced_log_probs(
    engine: &Engine,
    token_ids: &[u32],
    ctx: usize,
    stride: usize,
) -> Result<(PplReport, Vec<TokenQuantizedLogProbs>)> {
    if token_ids.len() < MIN_CORPUS_TOKENS {
        return Err(Error::Config(
            "KLD/perplexity evaluation requires at least 2 corpus tokens".to_owned(),
        ));
    }
    if ctx < MIN_CORPUS_TOKENS {
        return Err(Error::Config(
            "evaluation context window `ctx` must be at least 2".to_owned(),
        ));
    }
    if stride == 0 || stride > ctx {
        return Err(Error::Config(
            "evaluation `stride` must be in `1..=ctx`".to_owned(),
        ));
    }

    let mut logits = vec![0.0_f32; engine.model.config.vocab_size];
    let seq_len = token_ids.len();
    let (mut begin_loc, mut prev_end_loc) = (0usize, 0usize);
    let (mut nll_sum, mut scored_tokens, mut chunks) = (0.0_f64, 0_u64, 0_u32);
    let mut records = Vec::with_capacity(seq_len.saturating_sub(1));

    while begin_loc < seq_len {
        let end_loc = begin_loc.saturating_add(ctx).min(seq_len);
        if end_loc <= prev_end_loc || end_loc.saturating_sub(begin_loc) < MIN_CORPUS_TOKENS {
            break;
        }
        let chunk = token_ids.get(begin_loc..end_loc).ok_or_else(|| {
            Error::InvalidShape("evaluation chunk slice out of bounds".to_owned())
        })?;
        let first_target_offset = if begin_loc == 0 {
            1usize
        } else {
            prev_end_loc.saturating_sub(begin_loc).max(1)
        };

        let mut session = engine.create_session()?;
        for step_idx in 0..chunk.len().saturating_sub(1) {
            let input_tok = *chunk.get(step_idx).ok_or_else(|| {
                Error::InvalidShape("evaluation input token out of bounds".to_owned())
            })?;
            let target_offset = step_idx.saturating_add(1);
            decode_step(&engine.model, input_tok, &mut session, &mut logits)?;
            if target_offset >= first_target_offset {
                let target_tok = *chunk.get(target_offset).ok_or_else(|| {
                    Error::InvalidShape("evaluation target token out of bounds".to_owned())
                })?;
                nll_sum += negative_log_likelihood_f64(&logits, target_tok as usize)?;
                scored_tokens = scored_tokens.saturating_add(1);
                records.push(TokenQuantizedLogProbs::from_logits(&logits, target_tok)?);
            }
        }

        chunks = chunks.saturating_add(1);
        prev_end_loc = end_loc;
        if end_loc == seq_len {
            break;
        }
        begin_loc = begin_loc.saturating_add(stride);
    }

    if scored_tokens == 0 {
        return Err(Error::Config(
            "evaluation scored 0 target tokens".to_owned(),
        ));
    }
    let nll_mean = nll_sum / usize_to_f64(records.len())?;
    Ok((
        PplReport {
            tokens: scored_tokens,
            num_tokens: scored_tokens,
            nll_sum,
            nll_mean,
            ppl: nll_mean.exp(),
            chunks,
        },
        records,
    ))
}
