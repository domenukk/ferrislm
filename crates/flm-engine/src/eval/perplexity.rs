//! Teacher-forced sliding-window perplexity harness (`L111.A.4`).
//!
//! Computes exact `f64`-accumulated negative log-likelihood (`nll_sum`) and perplexity (`ppl`)
//! over a fixed token corpus without sampling, including the final partial context chunk.

use std::{path::Path, sync::Arc};

use flm_common::{Error, GenerationConfig, Result};
use flm_model::{
    ModelConfig,
    model::{MlpModule, Model},
    modules::linear::{QuantBuffer, QuantLinear},
};
use flm_tokenizer::BpeTokenizer;
use serde::{Deserialize, Serialize};

pub use super::{
    kld::{self, *},
    tasks::{self, *},
};
use crate::{Engine, decode::decode_step};

/// Default context window size (`2048` tokens) for `flm eval --ppl`.
pub const DEFAULT_PPL_CTX: usize = 2048;

/// Default sliding-window stride (`512` tokens) for `flm eval --ppl`.
pub const DEFAULT_PPL_STRIDE: usize = 512;

/// Default PRNG seed for the deterministic seeded test model (`L111.A.4`).
pub const GOLDEN_SEEDED_MODEL_SEED: u64 = 0x517C_C1B7_2722_0A95;

/// Context window used by `test_perplexity_golden` on `tests/fixtures/eval/tiny_corpus.txt`.
pub const GOLDEN_TINY_CORPUS_CTX: usize = 8;

/// Stride used by `test_perplexity_golden` on `tests/fixtures/eval/tiny_corpus.txt`.
pub const GOLDEN_TINY_CORPUS_STRIDE: usize = 6;

/// Golden `nll_sum` on `tests/fixtures/eval/tiny_corpus.txt` (`22` tokens, `ctx = 8`, `stride = 6`, `4` chunks including final partial chunk).
pub const GOLDEN_TINY_CORPUS_NLL_SUM: f64 = 131.170_639_176_065_32;

const MIN_CORPUS_TOKENS: usize = 2;
const SEEDED_VOCAB_SIZE: usize = 256;
const SEEDED_HIDDEN_SIZE: usize = 64;
const SEEDED_INTERMEDIATE_SIZE: usize = 128;
const SEEDED_MOE_INTERMEDIATE_SIZE: usize = 64;
const SEEDED_NUM_LAYERS: usize = 2;
const SEEDED_NUM_EXPERTS: usize = 4;
const SEEDED_TOP_K: usize = 2;
const SEEDED_NUM_HEADS: usize = 4;
const SEEDED_HEAD_DIM: usize = 16;
const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_MUL_A: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_MUL_B: u64 = 0x94D0_49BB_1331_11EB;

/// Typed perplexity evaluation report over a fixed token corpus (`L111.A.4`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PplReport {
    /// Total number of target tokens scored across all chunks.
    pub tokens: u64,
    /// Total number of target tokens scored across all chunks (`num_tokens` alias).
    #[serde(default)]
    pub num_tokens: u64,
    /// Exact `f64` sum of negative log-likelihoods (`-sum_t ln P(x_t | x_<t)`).
    pub nll_sum: f64,
    /// Mean negative log-likelihood (`nll_sum / tokens`).
    #[serde(default)]
    pub nll_mean: f64,
    /// Perplexity `exp(nll_sum / tokens)`.
    pub ppl: f64,
    /// Number of context chunks evaluated (including the final partial chunk).
    pub chunks: u32,
}

/// Compute numerically stable `f64` negative log-likelihood for `target_idx` given `logits`.
///
/// # Errors
/// Returns [`Error`] if `target_idx >= logits.len()` or any logit is non-finite.
pub fn negative_log_likelihood_f64(logits: &[f32], target_idx: usize) -> Result<f64> {
    let target_logit = f64::from(*logits.get(target_idx).ok_or_else(|| {
        Error::InvalidShape(format!(
            "target token index {target_idx} out of bounds for vocab_size {}",
            logits.len()
        ))
    })?);
    let max_logit = logits
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, |acc, v| acc.max(f64::from(v)));
    if !max_logit.is_finite() {
        return Err(Error::Compute(
            "non-finite logit encountered during perplexity evaluation".to_owned(),
        ));
    }
    let sum_exp: f64 = logits
        .iter()
        .map(|&v| (f64::from(v) - max_logit).exp())
        .sum();
    let log_sum_exp = max_logit + sum_exp.ln();
    Ok(log_sum_exp - target_logit)
}

/// Evaluate teacher-forced sliding-window perplexity over `token_ids` (`L111.A.4`).
///
/// Uses `f64` accumulation for negative log-likelihoods, performs zero sampling, and includes
/// the final partial chunk when `(token_ids.len() - ctx)` is not a multiple of `stride`.
///
/// # Errors
/// Returns [`Error`] if `token_ids.len() < 2`, `ctx < 2`, `stride == 0 || stride > ctx`,
/// or if model execution fails.
pub fn perplexity(
    engine: &mut Engine,
    token_ids: &[u32],
    ctx: usize,
    stride: usize,
) -> Result<PplReport> {
    if token_ids.len() < MIN_CORPUS_TOKENS {
        return Err(Error::Config(
            "perplexity requires at least 2 corpus tokens".to_owned(),
        ));
    }
    if ctx < MIN_CORPUS_TOKENS {
        return Err(Error::Config(
            "perplexity context window `ctx` must be at least 2".to_owned(),
        ));
    }
    if stride == 0 || stride > ctx {
        return Err(Error::Config(
            "perplexity `stride` must be in `1..=ctx`".to_owned(),
        ));
    }

    let vocab_size = engine.model.config.vocab_size;
    let mut logits = vec![0.0_f32; vocab_size];
    let seq_len = token_ids.len();
    let mut begin_loc = 0usize;
    let mut prev_end_loc = 0usize;
    let mut nll_sum = 0.0_f64;
    let mut scored_tokens = 0_u64;
    let mut chunks = 0_u32;

    while begin_loc < seq_len {
        let is_final_partial_chunk = begin_loc.saturating_add(ctx) > seq_len;
        let end_loc = if is_final_partial_chunk {
            seq_len
        } else {
            begin_loc.saturating_add(ctx)
        };
        if end_loc <= prev_end_loc || end_loc.saturating_sub(begin_loc) < MIN_CORPUS_TOKENS {
            break;
        }
        let chunk = token_ids.get(begin_loc..end_loc).ok_or_else(|| {
            Error::InvalidShape("perplexity chunk slice out of bounds".to_owned())
        })?;
        let first_target_offset = if begin_loc == 0 {
            1usize
        } else {
            prev_end_loc.saturating_sub(begin_loc).max(1)
        };

        let mut session = engine.create_session()?;
        for step_idx in 0..chunk.len().saturating_sub(1) {
            let input_tok = *chunk.get(step_idx).ok_or_else(|| {
                Error::InvalidShape("perplexity input token out of bounds".to_owned())
            })?;
            let target_offset = step_idx.saturating_add(1);
            decode_step(&engine.model, input_tok, &mut session, &mut logits)?;
            if target_offset >= first_target_offset {
                let target_tok = *chunk.get(target_offset).ok_or_else(|| {
                    Error::InvalidShape("perplexity target token out of bounds".to_owned())
                })?;
                let token_nll = negative_log_likelihood_f64(&logits, target_tok as usize)?;
                nll_sum += token_nll;
                scored_tokens = scored_tokens.saturating_add(1);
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
            "perplexity evaluation scored 0 target tokens".to_owned(),
        ));
    }

    let u64_to_f64 = |val: u64| -> f64 {
        let [b0, b1, b2, b3, b4, b5, b6, b7] = val.to_le_bytes();
        f64::from(u32::from_le_bytes([b4, b5, b6, b7])) * 4_294_967_296.0
            + f64::from(u32::from_le_bytes([b0, b1, b2, b3]))
    };
    let mean_nll = nll_sum / u64_to_f64(scored_tokens);
    let ppl = mean_nll.exp();

    Ok(PplReport {
        tokens: scored_tokens,
        num_tokens: scored_tokens,
        nll_sum,
        nll_mean: mean_nll,
        ppl,
        chunks,
    })
}

/// Parse a corpus file into token IDs (`u32`), using whitespace-separated integer IDs when present
/// and falling back to the engine's BPE tokenizer for raw text corpora.
///
/// # Errors
/// Returns [`Error`] if reading the file fails or the resulting token list has fewer than 2 tokens.
pub fn parse_corpus_token_ids(engine: &Engine, corpus_path: &Path) -> Result<Vec<u32>> {
    let raw = std::fs::read_to_string(corpus_path).map_err(Error::Io)?;
    parse_corpus_str_token_ids(engine, &raw)
}

/// Parse a corpus string into token IDs (`u32`).
///
/// # Errors
/// Returns [`Error`] if the corpus produces fewer than 2 tokens.
pub fn parse_corpus_str_token_ids(engine: &Engine, raw: &str) -> Result<Vec<u32>> {
    let vocab_limit = u32::try_from(engine.model.config.vocab_size.max(1)).map_err(|err| {
        Error::InvalidShape(format!(
            "vocabulary size overflow in perplexity eval: {err}"
        ))
    })?;
    let words: Vec<&str> = raw.split_whitespace().collect();
    if words.len() >= MIN_CORPUS_TOKENS {
        let mut parsed_ids = Vec::with_capacity(words.len());
        let mut all_numeric = true;
        for w in &words {
            match w.parse::<u32>() {
                Ok(id) => parsed_ids.push(id % vocab_limit),
                Err(_parse_err) => {
                    all_numeric = false;
                    break;
                }
            }
        }
        if all_numeric {
            return Ok(parsed_ids);
        }
    }
    let encoded: Vec<u32> = engine
        .tokenizer
        .encode(raw.trim(), false)?
        .into_iter()
        .map(|t| t % vocab_limit)
        .collect();
    if encoded.len() < MIN_CORPUS_TOKENS {
        return Err(Error::Config(
            "corpus produced fewer than 2 tokens".to_owned(),
        ));
    }
    Ok(encoded)
}

const fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(SPLITMIX_GAMMA);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(SPLITMIX_MUL_A);
    z = (z ^ (z >> 27)).wrapping_mul(SPLITMIX_MUL_B);
    z ^ (z >> 31)
}

fn seed_quant_linear(ql: &mut QuantLinear, rng_state: &mut u64) {
    let w_len = ql.w_q.len();
    let s_len = ql.scales.len();
    let b_len = ql.biases.len();

    let mut w_vec = Vec::with_capacity(w_len);
    for _ in 0..w_len {
        let word = (splitmix64_next(rng_state) & 0xFFFF_FFFF) as u32;
        w_vec.push(word);
    }

    let mut s_vec = Vec::with_capacity(s_len);
    for _ in 0..s_len {
        let bucket = f32::from((splitmix64_next(rng_state) & 0x0F) as u8);
        let scale = 0.002_f32 + bucket * 0.0005_f32;
        s_vec.push(half::bf16::from_f32(scale));
    }

    let mut b_vec = Vec::with_capacity(b_len);
    for _ in 0..b_len {
        let bucket = f32::from((splitmix64_next(rng_state) & 0x0F) as u8);
        let bias = -0.004_f32 + bucket * 0.0005_f32;
        b_vec.push(half::bf16::from_f32(bias));
    }

    ql.w_q = QuantBuffer::Owned(Arc::from(w_vec));
    ql.scales = QuantBuffer::Owned(Arc::from(s_vec));
    ql.biases = QuantBuffer::Owned(Arc::from(b_vec));
}

const SEEDED_MODEL_CONFIG_JSON: &str = include_str!("seeded_model_config.json");

/// Build the deterministic seeded test [`Engine`] for fast golden perplexity evaluation (`L111.A.4`).
///
/// # Errors
/// Returns [`Error`] if engine initialization fails.
pub fn build_seeded_test_engine(seed: u64) -> Result<Engine> {
    let mut config = ModelConfig::from_json_str(SEEDED_MODEL_CONFIG_JSON)?;
    config.vocab_size = SEEDED_VOCAB_SIZE;
    config.hidden_size = SEEDED_HIDDEN_SIZE;
    config.intermediate_size = SEEDED_INTERMEDIATE_SIZE;
    config.moe_intermediate_size = SEEDED_MOE_INTERMEDIATE_SIZE;
    config.num_hidden_layers = SEEDED_NUM_LAYERS;
    config.num_experts = SEEDED_NUM_EXPERTS;
    config.num_experts_per_tok = SEEDED_TOP_K;
    config.num_attention_heads = SEEDED_NUM_HEADS;
    config.num_key_value_heads = SEEDED_NUM_HEADS;
    config.head_dim = SEEDED_HEAD_DIM;
    config.first_k_dense_replace = 1;

    let context: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let mut model = Model::zeros(context, &config);
    let mut rng_state = seed;
    seed_quant_linear(&mut model.word_embeddings, &mut rng_state);
    seed_quant_linear(&mut model.lm_head, &mut rng_state);
    if let Some(layer0) = model.layers.first_mut()
        && let MlpModule::Dense(ref mut dense) = layer0.mlp
    {
        seed_quant_linear(&mut dense.gate_proj, &mut rng_state);
        seed_quant_linear(&mut dense.up_proj, &mut rng_state);
        seed_quant_linear(&mut dense.down_proj, &mut rng_state);
    }

    let tokenizer = Arc::new(BpeTokenizer::dummy());
    let mut engine =
        Engine::new(Arc::new(model), tokenizer, GenerationConfig::default())?.with_force_cpu(true);
    engine.policy.quant.kv = flm_common::KvPrecision::F32;
    Ok(engine)
}
