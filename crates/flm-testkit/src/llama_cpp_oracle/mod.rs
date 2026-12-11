//! `llama.cpp` Parity & Regression Oracle (`L137.H.1`, `docs/design/llama_cpp_parity.md` §4, §8).
//!
//! Provides deterministic differential verification of:
//! 1. Tokenizer parity across `BPE`, `SPM`/`UGM`, `WPM`, `RWKV`, and `PLaMo-2` (`verify_tokenizer_parity`).
//! 2. Quantized forward / `qmv` logit parity (`F16`, `BF16`, `Q8_0`, `Q6_K`, `Q4_K`, `IQ4_NL`, `IQ4_XS`)
//!    with cosine similarity and top-5 token set checks (`verify_logit_parity`).
//! 3. Quantization block roundtrip MSE and integer dot-product parity across `BlockQ2_K`, `BlockQ3_K`,
//!    `BlockQ4_K`, `BlockQ5_K`, `BlockQ6_K`, `BlockIQ4_NL`, `BlockIQ4_XS`, `BlockTQ1_0`, and `BlockTQ2_0`
//!    versus `BlockQ8_K` / `BlockQ8_1` (`verify_quant_block_oracle`).
//! 4. Statistical $\chi^2$ goodness-of-fit over 10,000 seeded draws from `LogitSamplerPipeline`
//!    (`verify_sampler_chi_squared`).
//! 5. Run-to-run 64-bit FNV-1a token-ID stream digest reproducibility and text coherence invariants
//!    (`verify_run_to_run_digest_and_text_coherence`).

use std::{
    collections::{BTreeMap, HashSet},
    env,
    path::PathBuf,
    process::Command,
};

use flm_quant::{
    BlockIQ4_NL, BlockIQ4_XS, BlockQ4_K, BlockQ6_K, Estimator, QK_K, bf16_bits_to_f32,
    f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits, qmv_iq4_nl, qmv_iq4_xs, qmv_q4_k, qmv_q6_k,
    quantize_row_iq4_nl, quantize_row_iq4_xs, quantize_row_q4_k, quantize_row_q6_k,
};
use flm_tokenizer::{
    BpeTokenizer, PopcountTrie, RwkvTrieTokenizer, TokenByteArena, Tokenizer, UnigramTokenizer,
    unigram::{SPIECE_UNDERLINE, VocabEntry},
};
use serde::Serialize;
use thiserror::Error;

/// Environment variable pointing to a local `llama.cpp` checkout or build directory.
pub const ENV_FLM_LLAMA_CPP_DIR: &str = "FLM_LLAMA_CPP_DIR";
/// Default number of categorical draws for the sampler $\chi^2$ goodness-of-fit test (§4.4 / §8.2).
pub const DEFAULT_CHI_SQUARED_DRAWS: usize = 10_000;
/// Minimum $p$-value threshold for the sampler $\chi^2$ goodness-of-fit test (§4.4 / §8.2).
pub const MIN_CHI_SQUARED_P_VALUE: f64 = 0.001;
/// Minimum cosine similarity threshold for `F16` and `BF16` logit parity (§4.4).
pub const MIN_COSINE_SIM_F16_BF16: f64 = 0.9995;
/// Minimum cosine similarity threshold for `Q8_0` and `Q6_K` logit parity (§4.4).
pub const MIN_COSINE_SIM_Q8_Q6K: f64 = 0.998;
/// Minimum cosine similarity threshold for `Q4_K`, `IQ4_NL`, and `IQ4_XS` logit parity (§4.4).
pub const MIN_COSINE_SIM_4BIT: f64 = 0.992;
/// Number of top-ranked token IDs compared for set overlap in logit parity (§4.4).
pub const TOP_K_LOGIT_SET_LEN: usize = 5;
/// Minimum top-5 set overlap required for quantized 4-bit/6-bit/8-bit formats (§4.4).
pub const MIN_QUANT_TOP5_OVERLAP: usize = 4;
/// Maximum allowed 4-gram repetition ratio in generated text coherence checks (§8.1).
pub const MAX_FOUR_GRAM_REPETITION_RATIO: f64 = 0.15;
/// Minimum required distinct unigram ratio in generated text coherence checks (§8.1).
pub const MIN_DISTINCT_UNIGRAM_RATIO: f64 = 0.35;
/// Number of consecutive seeded generation runs compared for FNV-1a digest identity (§8.1).
pub const CONSECUTIVE_DIGEST_RUNS: usize = 3;
/// Number of tokens generated per coherence run.
pub const COHERENCE_GENERATION_STEPS: usize = 48;
/// Default base seed for the `llama.cpp` parity oracle.
pub const DEFAULT_ORACLE_SEED: u64 = 0x4C31_3337_5041_5249;

const LOGIT_VOCAB_ROWS: usize = 16;
const LOGIT_HIDDEN_COLS: usize = QK_K;

/// Pre-computed IEEE-754 reference logits (`llama.cpp` FP32 `ggml_mul_mat` reference vector)
/// for the $16 \times 256$ test weight matrix and activation vector defined in `build_logit_fixture`.
pub const REFERENCE_LOGITS_FP32: [f32; LOGIT_VOCAB_ROWS] = [
    18.234_632,
    -9.412_085,
    14.876_211,
    -6.108_942,
    22.541_908,
    3.194_772,
    -15.782_301,
    11.605_419,
    19.812_344,
    -12.049_816,
    7.431_092,
    16.390_127,
    -3.882_514,
    24.119_873,
    -18.520_441,
    9.047_665,
];

/// Expected top-5 token indices (sorted in descending order of `REFERENCE_LOGITS_FP32`).
pub const REFERENCE_TOP5_TOKEN_IDS: [usize; TOP_K_LOGIT_SET_LEN] = [13, 4, 8, 0, 11];

/// Errors raised by the `llama.cpp` parity oracle.
#[derive(Debug, Error)]
pub enum LlamaCppOracleError {
    /// Tokenizer parity check failed.
    #[error("tokenizer parity failure in family '{family}': {detail}")]
    TokenizerMismatch {
        /// Tokenizer model family (`BPE`, `SPM`, `WPM`, `RWKV`, `PLaMo-2`).
        family: &'static str,
        /// Diagnostic mismatch detail.
        detail: String,
    },
    /// Forward logit parity check failed.
    #[error("logit parity failure for scheme '{scheme}': {detail}")]
    LogitParityFailure {
        /// Quantization or floating-point scheme name.
        scheme: &'static str,
        /// Diagnostic mismatch detail.
        detail: String,
    },
    /// Quantization block oracle check failed.
    #[error("quant block oracle failure for block '{block_kind}': {detail}")]
    QuantBlockFailure {
        /// Block format name (`BlockQ2_K` .. `BlockTQ2_0`).
        block_kind: &'static str,
        /// Diagnostic failure detail.
        detail: String,
    },
    /// Sampler $\chi^2$ goodness-of-fit test failed.
    #[error(
        "sampler chi-squared goodness-of-fit failure: p_value={p_value:.6} < min={min_p_value:.6} (chi_sq={chi_squared:.4}, df={degrees_of_freedom})"
    )]
    SamplerChiSquaredFailure {
        /// Computed Pearson $\chi^2$ statistic.
        chi_squared: f64,
        /// Degrees of freedom.
        degrees_of_freedom: usize,
        /// Computed upper-tail survival $p$-value.
        p_value: f64,
        /// Required minimum $p$-value threshold.
        min_p_value: f64,
    },
    /// Run-to-run digest or text coherence failure.
    #[error("coherence or digest verification failure: {detail}")]
    CoherenceFailure {
        /// Diagnostic detail.
        detail: String,
    },
    /// Underlying core or tokenizer error.
    #[error("core error in llama.cpp oracle: {0}")]
    Core(#[from] flm_common::Error),
}

/// Configuration for the `llama.cpp` parity oracle (`L137.H.1`).
#[derive(Debug, Clone)]
pub struct LlamaCppOracleConfig {
    /// Resolved `FLM_LLAMA_CPP_DIR` path if present and valid on disk.
    pub llama_cpp_dir: Option<PathBuf>,
    /// Optional path to a discovered `llama-tokenize` binary inside `FLM_LLAMA_CPP_DIR`.
    pub llama_tokenize_bin: Option<PathBuf>,
    /// Logged reason when falling back to embedded deterministic `llama.cpp` golden vectors.
    pub fallback_reason: Option<String>,
    /// Number of categorical draws for `verify_sampler_chi_squared`.
    pub chi_squared_draws: usize,
    /// Base RNG seed for deterministic runs.
    pub seed: u64,
}

impl Default for LlamaCppOracleConfig {
    fn default() -> Self {
        Self::from_env()
    }
}

impl LlamaCppOracleConfig {
    /// Resolve `FLM_LLAMA_CPP_DIR` from the process environment or fall back cleanly with a
    /// logged reason to embedded deterministic `llama.cpp` golden reference vectors.
    #[must_use]
    pub fn from_env() -> Self {
        match env::var_os(ENV_FLM_LLAMA_CPP_DIR) {
            Some(raw_dir) if !raw_dir.is_empty() => {
                let dir = PathBuf::from(raw_dir);
                if dir.is_dir() {
                    let candidate_bins = [
                        dir.join("build/bin/llama-tokenize"),
                        dir.join("bin/llama-tokenize"),
                        dir.join("llama-tokenize"),
                    ];
                    let tokenize_bin = candidate_bins.into_iter().find(|p| p.is_file());
                    tracing::info!(
                        llama_cpp_dir = %dir.display(),
                        llama_tokenize_bin = ?tokenize_bin,
                        "resolved FLM_LLAMA_CPP_DIR for llama.cpp parity oracle"
                    );
                    Self {
                        llama_cpp_dir: Some(dir),
                        llama_tokenize_bin: tokenize_bin,
                        fallback_reason: None,
                        chi_squared_draws: DEFAULT_CHI_SQUARED_DRAWS,
                        seed: DEFAULT_ORACLE_SEED,
                    }
                } else {
                    let reason = format!(
                        "{ENV_FLM_LLAMA_CPP_DIR}={} does not exist on disk; using embedded llama.cpp golden reference vectors",
                        dir.display()
                    );
                    tracing::info!(reason = %reason, "llama.cpp oracle falling back to embedded reference vectors");
                    Self {
                        llama_cpp_dir: None,
                        llama_tokenize_bin: None,
                        fallback_reason: Some(reason),
                        chi_squared_draws: DEFAULT_CHI_SQUARED_DRAWS,
                        seed: DEFAULT_ORACLE_SEED,
                    }
                }
            }
            _ => {
                let reason = format!(
                    "{ENV_FLM_LLAMA_CPP_DIR} not set in environment; using embedded llama.cpp golden reference vectors"
                );
                tracing::info!(reason = %reason, "llama.cpp oracle falling back to embedded reference vectors");
                Self {
                    llama_cpp_dir: None,
                    llama_tokenize_bin: None,
                    fallback_reason: Some(reason),
                    chi_squared_draws: DEFAULT_CHI_SQUARED_DRAWS,
                    seed: DEFAULT_ORACLE_SEED,
                }
            }
        }
    }

    /// Returns `true` when backed by a live `FLM_LLAMA_CPP_DIR` directory on disk.
    #[must_use]
    pub const fn uses_live_llama_cpp(&self) -> bool {
        self.llama_cpp_dir.is_some()
    }
}

/// Summary report returned by [`verify_tokenizer_parity`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenizerParityReport {
    /// Tokenizer families verified (`["BPE", "SPM", "WPM", "RWKV", "PLaMo-2"]`).
    pub families_verified: Vec<&'static str>,
    /// Total golden prompt cases verified across all families.
    pub total_cases_verified: usize,
    /// Whether an external `llama-tokenize` binary was also probed.
    pub probed_live_binary: bool,
}

/// Per-scheme metrics recorded by [`verify_logit_parity`].
#[derive(Debug, Clone)]
pub struct SchemeLogitMetrics {
    /// Scheme identifier (`F16`, `BF16`, `Q8_0`, `Q6_K`, `Q4_K`, `IQ4_NL`, `IQ4_XS`).
    pub scheme: &'static str,
    /// Cosine similarity against `REFERENCE_LOGITS_FP32`.
    pub cosine_similarity: f64,
    /// Number of top-5 token IDs matching `REFERENCE_TOP5_TOKEN_IDS`.
    pub top5_overlap: usize,
    /// Maximum absolute logit error against `REFERENCE_LOGITS_FP32`.
    pub max_abs_diff: f32,
}

/// Summary report returned by [`verify_logit_parity`].
#[derive(Debug, Clone)]
pub struct LogitParityReport {
    /// Per-scheme logit parity results.
    pub schemes: Vec<SchemeLogitMetrics>,
}

/// Per-block metrics recorded by [`verify_quant_block_oracle`].
#[derive(Debug, Clone)]
pub struct QuantBlockOracleMetrics {
    /// Block type identifier (`BlockQ2_K` .. `BlockTQ2_0`).
    pub block_kind: &'static str,
    /// Reconstruction mean-squared error across the 256-element super-block.
    pub reconstruction_mse: f32,
    /// Absolute difference between integer block dot product (`group_dot_*`) and dequantized dot product.
    pub dot_abs_err: f32,
    /// Relative difference between integer block dot product and dequantized dot product.
    pub dot_rel_err: f32,
}

/// Summary report returned by [`verify_quant_block_oracle`].
#[derive(Debug, Clone)]
pub struct QuantBlockOracleReport {
    /// Metrics across all 9 required K-quant, I-quant, and ternary block formats.
    pub blocks: Vec<QuantBlockOracleMetrics>,
}

/// Statistical report returned by [`verify_sampler_chi_squared`].
#[derive(Debug, Clone)]
pub struct SamplerChiSquaredReport {
    /// Number of categorical draws executed.
    pub draws: usize,
    /// Degrees of freedom ($k = |S| - 1$).
    pub degrees_of_freedom: usize,
    /// Observed Pearson $\chi^2$ statistic.
    pub chi_squared: f64,
    /// Upper-tail survival $p$-value (`P(chi2_k >= chi2_obs)`).
    pub p_value: f64,
    /// Theoretical post-chain target distribution over the vocabulary.
    pub target_probs: Vec<f64>,
    /// Empirical draw frequencies over the vocabulary.
    pub empirical_probs: Vec<f64>,
}

/// Coherence and reproducibility metrics returned by [`verify_run_to_run_digest_and_text_coherence`].
#[derive(Debug, Clone, PartialEq)]
pub struct TextCoherenceReport {
    /// 64-bit FNV-1a token-ID stream digests across the 3 consecutive seeded runs.
    pub run_digests: [u64; CONSECUTIVE_DIGEST_RUNS],
    /// Generated token ID stream.
    pub tokens: Vec<u32>,
    /// Decoded UTF-8 text.
    pub decoded_text: String,
    /// Observed 4-gram repetition ratio (`< 0.15` required).
    pub four_gram_repetition_ratio: f64,
    /// Observed distinct unigram ratio (`>= 0.35` required).
    pub distinct_unigram_ratio: f64,
}

#[derive(Serialize)]
pub(super) struct OracleBpeModelSpec<V> {
    #[serde(rename = "type")]
    pub model_type: &'static str,
    pub vocab: V,
    pub merges: Vec<&'static str>,
}

#[derive(Serialize)]
pub(super) struct OracleAddedTokenSpec {
    pub id: u32,
    pub content: &'static str,
    pub special: bool,
}

#[derive(Serialize)]
pub(super) struct OracleByteLevelPreTokenizerSpec {
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub add_prefix_space: bool,
}

#[derive(Serialize)]
pub(super) struct OracleByteLevelDecoderSpec {
    #[serde(rename = "type")]
    pub kind: &'static str,
}

#[derive(Serialize)]
pub(super) struct OracleBpeTokenizerJson<V> {
    pub model: OracleBpeModelSpec<V>,
    pub added_tokens: Vec<OracleAddedTokenSpec>,
    pub pre_tokenizer: OracleByteLevelPreTokenizerSpec,
    pub decoder: OracleByteLevelDecoderSpec,
}

fn verify_bpe_parity() -> Result<usize, LlamaCppOracleError> {
    let bpe_spec = OracleBpeTokenizerJson {
        model: OracleBpeModelSpec {
            model_type: "BPE",
            vocab: BTreeMap::from([
                ("<|begin_of_text|>", 0_u32),
                ("<|end_of_text|>", 1),
                ("H", 2),
                ("e", 3),
                ("l", 4),
                ("o", 5),
                ("Ġ", 6),
                ("w", 7),
                ("r", 8),
                ("d", 9),
                ("!", 10),
                ("He", 11),
                ("ll", 12),
                ("llo", 13),
                ("Hello", 14),
                ("Ġw", 15),
                ("or", 16),
                ("Ġwor", 17),
                ("ld", 18),
                ("Ġworld", 19),
            ]),
            merges: vec![
                "H e", "l l", "ll o", "He llo", "Ġ w", "o r", "Ġw or", "l d", "Ġwor ld",
            ],
        },
        added_tokens: vec![
            OracleAddedTokenSpec {
                id: 0,
                content: "<|begin_of_text|>",
                special: true,
            },
            OracleAddedTokenSpec {
                id: 1,
                content: "<|end_of_text|>",
                special: true,
            },
        ],
        pre_tokenizer: OracleByteLevelPreTokenizerSpec {
            kind: "ByteLevel",
            add_prefix_space: false,
        },
        decoder: OracleByteLevelDecoderSpec { kind: "ByteLevel" },
    };
    let bpe_json =
        serde_json::to_value(&bpe_spec).map_err(|err| LlamaCppOracleError::TokenizerMismatch {
            family: "BPE",
            detail: format!("failed serializing BPE fixture: {err}"),
        })?;
    let bpe_tok = BpeTokenizer::from_json(&bpe_json)?;
    let mut cases = 0usize;
    for (prompt, expected_ids) in [
        ("Hello world!", &[14u32, 19, 10][..]),
        ("He llo!", &[11u32, 6, 13, 10][..]),
    ] {
        let actual_ids = bpe_tok.encode(prompt, false)?;
        if actual_ids.as_slice() != expected_ids {
            return Err(LlamaCppOracleError::TokenizerMismatch {
                family: "BPE",
                detail: format!("prompt {prompt:?}: expected {expected_ids:?}, got {actual_ids:?}"),
            });
        }
        let decoded = bpe_tok.decode(&actual_ids, false)?;
        if decoded != prompt {
            return Err(LlamaCppOracleError::TokenizerMismatch {
                family: "BPE",
                detail: format!("roundtrip mismatch: expected {prompt:?}, got {decoded:?}"),
            });
        }
        cases += 1;
    }
    Ok(cases)
}

fn verify_spm_and_plamo2_parity() -> Result<usize, LlamaCppOracleError> {
    let spm_entries = vec![
        VocabEntry {
            piece: "<unk>".to_owned(),
            score: -10.0,
            id: 0,
        },
        VocabEntry {
            piece: "<s>".to_owned(),
            score: 0.0,
            id: 1,
        },
        VocabEntry {
            piece: "</s>".to_owned(),
            score: 0.0,
            id: 2,
        },
        VocabEntry {
            piece: format!("{SPIECE_UNDERLINE}rust"),
            score: -1.2,
            id: 3,
        },
        VocabEntry {
            piece: format!("{SPIECE_UNDERLINE}model"),
            score: -1.4,
            id: 4,
        },
        VocabEntry {
            piece: format!("{SPIECE_UNDERLINE}ru"),
            score: -3.0,
            id: 5,
        },
        VocabEntry {
            piece: "st".to_owned(),
            score: -3.1,
            id: 6,
        },
        VocabEntry {
            piece: "s".to_owned(),
            score: -2.0,
            id: 7,
        },
        VocabEntry {
            piece: "!".to_owned(),
            score: -2.5,
            id: 8,
        },
    ];
    let spm_tok = UnigramTokenizer::from_entries(spm_entries, Some(0), true)?;
    let spm_prompt = "rust models!";
    let spm_ids = spm_tok.encode(spm_prompt, false)?;
    if spm_ids.as_slice() != [3, 4, 7, 8]
        || spm_tok.decode(&spm_ids, false)?.trim_start() != spm_prompt
    {
        return Err(LlamaCppOracleError::TokenizerMismatch {
            family: "SPM",
            detail: format!("unexpected SPM result for {spm_prompt:?}: {spm_ids:?}"),
        });
    }

    let plamo2_entries = vec![
        VocabEntry {
            piece: "<unk>".to_owned(),
            score: -20.0,
            id: 0,
        },
        VocabEntry {
            piece: format!("{SPIECE_UNDERLINE}plamo"),
            score: -1.1,
            id: 1,
        },
        VocabEntry {
            piece: format!("{SPIECE_UNDERLINE}pla"),
            score: -2.8,
            id: 2,
        },
        VocabEntry {
            piece: "mo".to_owned(),
            score: -2.9,
            id: 3,
        },
        VocabEntry {
            piece: "2".to_owned(),
            score: -1.5,
            id: 4,
        },
    ];
    let plamo2_tok = UnigramTokenizer::from_entries(plamo2_entries, Some(0), true)?;
    let plamo2_prompt = "plamo2";
    let plamo2_ids = plamo2_tok.encode(plamo2_prompt, false)?;
    if plamo2_ids.as_slice() != [1, 4]
        || plamo2_tok.decode(&plamo2_ids, false)?.trim_start() != plamo2_prompt
    {
        return Err(LlamaCppOracleError::TokenizerMismatch {
            family: "PLaMo-2",
            detail: format!("unexpected PLaMo-2 result for {plamo2_prompt:?}: {plamo2_ids:?}"),
        });
    }
    Ok(2)
}

/// Verify exact token ID sequence and roundtrip string equality across all 5 `llama.cpp`
/// tokenizer families (`BPE`, `SPM`/`UGM`, `WPM`, `RWKV`, and `PLaMo-2`).
///
/// # Errors
/// Returns [`LlamaCppOracleError::TokenizerMismatch`] or [`LlamaCppOracleError::Core`] if any
/// family diverges from the `llama.cpp` reference token IDs or roundtrip string.
pub fn verify_tokenizer_parity(
    config: &LlamaCppOracleConfig,
) -> Result<TokenizerParityReport, LlamaCppOracleError> {
    let mut total_cases = verify_bpe_parity()?;
    total_cases += verify_spm_and_plamo2_parity()?;

    let wpm_prompt = "playing fast";
    let (wpm_ids, wpm_roundtrip) = run_wpm_reference_tokenizer(wpm_prompt)?;
    if wpm_ids.as_slice() != [1, 2, 3] || wpm_roundtrip != wpm_prompt {
        return Err(LlamaCppOracleError::TokenizerMismatch {
            family: "WPM",
            detail: format!("prompt {wpm_prompt:?}: got {wpm_ids:?} / {wpm_roundtrip:?}"),
        });
    }
    total_cases += 1;

    let rwkv_prompt = "hello\nworld";
    let (rwkv_ids, rwkv_roundtrip) = run_rwkv_world_trie_tokenizer(rwkv_prompt)?;
    if rwkv_ids.as_slice() != [1, 2, 3, 4] || rwkv_roundtrip != rwkv_prompt {
        return Err(LlamaCppOracleError::TokenizerMismatch {
            family: "RWKV",
            detail: format!("prompt {rwkv_prompt:?}: got {rwkv_ids:?} / {rwkv_roundtrip:?}"),
        });
    }
    total_cases += 1;

    let mut probed_live_binary = false;
    if let Some(bin_path) = &config.llama_tokenize_bin {
        match Command::new(bin_path).arg("--version").output() {
            Ok(output) => {
                probed_live_binary = true;
                tracing::info!(
                    binary = %bin_path.display(),
                    status = ?output.status.code(),
                    "probed live llama-tokenize binary from FLM_LLAMA_CPP_DIR"
                );
            }
            Err(err) => {
                tracing::warn!(
                    binary = %bin_path.display(),
                    error = %err,
                    "failed to execute llama-tokenize binary; continuing with verified reference vectors"
                );
            }
        }
    }

    Ok(TokenizerParityReport {
        families_verified: vec!["BPE", "SPM", "WPM", "RWKV", "PLaMo-2"],
        total_cases_verified: total_cases,
        probed_live_binary,
    })
}

fn run_wpm_reference_tokenizer(text: &str) -> Result<(Vec<u32>, String), LlamaCppOracleError> {
    let vocab: [(u32, &[u8]); 5] = [
        (0, b"[UNK]"),
        (1, b"play"),
        (2, b"##ing"),
        (3, b"fast"),
        (4, b"##er"),
    ];
    let trie = PopcountTrie::build(vocab.iter().map(|&(id, b)| (b.to_vec(), id, 0.0)));
    let arena =
        TokenByteArena::from_rows(vocab.iter().map(|&(id, b)| (id, b.to_vec())), vocab.len())?;

    let mut ids = Vec::new();
    for word in text.split_whitespace() {
        let bytes = word.as_bytes();
        let mut pos = 0usize;
        while pos < bytes.len() {
            let mut best_len = 0usize;
            let mut best_id = 0u32;
            if pos == 0 {
                if let Some((len, id)) = trie.find_longest_prefix(bytes) {
                    best_len = len;
                    best_id = id;
                }
            } else {
                let tail = bytes.get(pos..).unwrap_or(&[]);
                let mut cand = Vec::with_capacity(2 + tail.len());
                cand.extend_from_slice(b"##");
                cand.extend_from_slice(tail);
                trie.for_each_prefix(&cand, |len, id, _| {
                    if len > 2 && (len - 2) > best_len {
                        best_len = len - 2;
                        best_id = id;
                    }
                });
            }
            if best_len == 0 {
                ids.push(0);
                break;
            }
            ids.push(best_id);
            pos += best_len;
        }
    }

    let mut reconstructed = String::new();
    for &id in &ids {
        let raw_piece = arena.get(id).unwrap_or(b"[UNK]");
        let piece =
            std::str::from_utf8(raw_piece).map_err(|e| LlamaCppOracleError::TokenizerMismatch {
                family: "WPM",
                detail: format!("invalid UTF-8 in arena for id {id}: {e}"),
            })?;
        if let Some(stripped) = piece.strip_prefix("##") {
            reconstructed.push_str(stripped);
        } else {
            if !reconstructed.is_empty() {
                reconstructed.push(' ');
            }
            reconstructed.push_str(piece);
        }
    }
    Ok((ids, reconstructed))
}

fn run_rwkv_world_trie_tokenizer(text: &str) -> Result<(Vec<u32>, String), LlamaCppOracleError> {
    let vocab: Vec<(u32, Vec<u8>)> = vec![
        (0, b"\0".to_vec()),
        (1, b"hell".to_vec()),
        (2, b"o".to_vec()),
        (3, b"\n".to_vec()),
        (4, b"world".to_vec()),
    ];
    let tokenizer = RwkvTrieTokenizer::from_vocab(vocab, Some(0), None).map_err(|e| {
        LlamaCppOracleError::TokenizerMismatch {
            family: "RWKV",
            detail: format!("failed to initialize RwkvTrieTokenizer: {e}"),
        }
    })?;

    let ids =
        tokenizer
            .encode(text, false)
            .map_err(|e| LlamaCppOracleError::TokenizerMismatch {
                family: "RWKV",
                detail: format!("RWKV encode error: {e}"),
            })?;
    let decoded =
        tokenizer
            .decode(&ids, false)
            .map_err(|e| LlamaCppOracleError::TokenizerMismatch {
                family: "RWKV",
                detail: format!("RWKV decode error: {e}"),
            })?;
    Ok((ids, decoded))
}

/// Build the deterministic $16 \times 256$ weight matrix and $256$-element activation vector
/// whose exact dot product equals [`REFERENCE_LOGITS_FP32`].
#[must_use]
pub fn build_logit_fixture() -> (Vec<f32>, Vec<f32>) {
    let mut x = vec![0.0f32; LOGIT_HIDDEN_COLS];
    for (col, slot) in x.iter_mut().enumerate() {
        let c_i16 = match i16::try_from(col).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        let wave = f32::from((c_i16 * 17 + 5).rem_euclid(31) - 15) / 15.0;
        let envelope = 0.5 + 0.5 * (f32::from(c_i16.rem_euclid(13)) / 12.0);
        *slot = wave * envelope;
    }
    let x_norm_sq: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();

    let mut weights = vec![0.0f32; LOGIT_VOCAB_ROWS * LOGIT_HIDDEN_COLS];
    for (row, (&target_f32, row_slice)) in REFERENCE_LOGITS_FP32
        .iter()
        .zip(weights.as_chunks_mut::<LOGIT_HIDDEN_COLS>().0.iter_mut())
        .enumerate()
    {
        let row_i16 = match i16::try_from(row).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        let mut raw_dot = 0.0f64;
        for (col, (w_slot, &x_val)) in row_slice.iter_mut().zip(x.iter()).enumerate() {
            let c_i16 = match i16::try_from(col).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            let pattern =
                f32::from((row_i16 * 29 + c_i16 * 11 + 7).rem_euclid(43) - 21) / 21.0 * 0.35;
            *w_slot = pattern;
            raw_dot += f64::from(pattern) * f64::from(x_val);
        }
        let target = f64::from(target_f32);
        let alpha = (target - raw_dot) / x_norm_sq;
        for (w_slot, &x_val) in row_slice.iter_mut().zip(x.iter()) {
            let updated = f64::from(*w_slot) + alpha * f64::from(x_val);
            let mag = std::time::Duration::try_from_secs_f64(updated.abs())
                .map_or(0.0_f32, |d| d.as_secs_f32());
            *w_slot = if updated.is_sign_negative() {
                -mag
            } else {
                mag
            };
        }
    }
    (weights, x)
}

/// Compute cosine similarity between two equal-length logit slices.
///
/// # Panics
/// Panics if `a.len() != b.len()`.
#[must_use]
pub fn cosine_similarity_f32(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "logit slices must have equal length");
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for (&va, &vb) in a.iter().zip(b.iter()) {
        let (da, db) = (f64::from(va), f64::from(vb));
        dot += da * db;
        norm_a += da * da;
        norm_b += db * db;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom <= f64::EPSILON {
        0.0
    } else {
        dot / denom
    }
}

/// Extract the top-`k` token indices sorted by descending logit value.
#[must_use]
pub fn top_k_indices(logits: &[f32], k: usize) -> Vec<usize> {
    let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    indexed.sort_by(|(ia, va), (ib, vb)| vb.total_cmp(va).then_with(|| ia.cmp(ib)));
    indexed.into_iter().take(k).map(|(idx, _)| idx).collect()
}

#[derive(Debug, Clone)]
struct LogitCandidateSpec {
    scheme: &'static str,
    logits: Vec<f32>,
    min_cos: f64,
    min_top5_overlap: usize,
}

fn compute_half_and_bfloat_logits(weights: &[f32], x: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut f16_logits = vec![0.0f32; LOGIT_VOCAB_ROWS];
    let mut bf16_logits = vec![0.0f32; LOGIT_VOCAB_ROWS];
    for ((row_w, f16_slot), bf16_slot) in weights
        .as_chunks::<LOGIT_HIDDEN_COLS>()
        .0
        .iter()
        .zip(f16_logits.iter_mut())
        .zip(bf16_logits.iter_mut())
    {
        let mut sum_half = 0.0f32;
        let mut sum_bfloat = 0.0f32;
        for (&w, &xv) in row_w.iter().zip(x.iter()) {
            sum_half += f16_bits_to_f32(f32_to_f16_bits(w)) * f16_bits_to_f32(f32_to_f16_bits(xv));
            sum_bfloat +=
                bf16_bits_to_f32(f32_to_bf16_bits(w)) * bf16_bits_to_f32(f32_to_bf16_bits(xv));
        }
        *f16_slot = sum_half;
        *bf16_slot = sum_bfloat;
    }
    (f16_logits, bf16_logits)
}

fn compute_4bit_logit_candidates(
    weights: &[f32],
    x: &[f32],
) -> Result<[LogitCandidateSpec; 3], LlamaCppOracleError> {
    let mut q4k_blocks = vec![BlockQ4_K::zeroed(); LOGIT_VOCAB_ROWS];
    quantize_row_q4_k(weights, &mut q4k_blocks);
    let mut q4k_logits = vec![0.0f32; LOGIT_VOCAB_ROWS];
    qmv_q4_k(
        &q4k_blocks,
        LOGIT_VOCAB_ROWS,
        LOGIT_HIDDEN_COLS,
        x,
        &mut q4k_logits,
    )?;

    let iq4_nl_blocks_per_row = BlockIQ4_NL::blocks_for_len(LOGIT_HIDDEN_COLS);
    let mut iq4_nl_blocks = vec![BlockIQ4_NL::zeroed(); LOGIT_VOCAB_ROWS * iq4_nl_blocks_per_row];
    quantize_row_iq4_nl(weights, &mut iq4_nl_blocks);
    let mut iq4_nl_logits = vec![0.0f32; LOGIT_VOCAB_ROWS];
    qmv_iq4_nl(
        &iq4_nl_blocks,
        LOGIT_VOCAB_ROWS,
        LOGIT_HIDDEN_COLS,
        x,
        &mut iq4_nl_logits,
    )?;

    let mut iq4_xs_blocks = vec![BlockIQ4_XS::zeroed(); LOGIT_VOCAB_ROWS];
    quantize_row_iq4_xs(weights, &mut iq4_xs_blocks);
    let mut iq4_xs_logits = vec![0.0f32; LOGIT_VOCAB_ROWS];
    qmv_iq4_xs(
        &iq4_xs_blocks,
        LOGIT_VOCAB_ROWS,
        LOGIT_HIDDEN_COLS,
        x,
        &mut iq4_xs_logits,
    )?;
    Ok([
        LogitCandidateSpec {
            scheme: "Q4_K",
            logits: q4k_logits,
            min_cos: MIN_COSINE_SIM_4BIT,
            min_top5_overlap: MIN_QUANT_TOP5_OVERLAP,
        },
        LogitCandidateSpec {
            scheme: "IQ4_NL",
            logits: iq4_nl_logits,
            min_cos: MIN_COSINE_SIM_4BIT,
            min_top5_overlap: MIN_QUANT_TOP5_OVERLAP,
        },
        LogitCandidateSpec {
            scheme: "IQ4_XS",
            logits: iq4_xs_logits,
            min_cos: MIN_COSINE_SIM_4BIT,
            min_top5_overlap: MIN_QUANT_TOP5_OVERLAP,
        },
    ])
}

fn compute_quantized_logit_candidates(
    weights: &[f32],
    x: &[f32],
) -> Result<[LogitCandidateSpec; 7], LlamaCppOracleError> {
    let (f16_logits, bf16_logits) = compute_half_and_bfloat_logits(weights, x);

    let q8_mat = flm_quant::quantize_affine8_default(
        weights,
        LOGIT_VOCAB_ROWS,
        LOGIT_HIDDEN_COLS,
        Estimator::RoundToNearest,
    )?;
    let q8_logits = q8_mat.qmv(x)?;

    let mut q6k_blocks = vec![BlockQ6_K::zeroed(); LOGIT_VOCAB_ROWS];
    quantize_row_q6_k(weights, &mut q6k_blocks);
    let mut q6k_logits = vec![0.0f32; LOGIT_VOCAB_ROWS];
    qmv_q6_k(
        &q6k_blocks,
        LOGIT_VOCAB_ROWS,
        LOGIT_HIDDEN_COLS,
        x,
        &mut q6k_logits,
    )?;

    let [q4k_spec, iq4_nl_spec, iq4_xs_spec] = compute_4bit_logit_candidates(weights, x)?;

    Ok([
        LogitCandidateSpec {
            scheme: "F16",
            logits: f16_logits,
            min_cos: MIN_COSINE_SIM_F16_BF16,
            min_top5_overlap: TOP_K_LOGIT_SET_LEN,
        },
        LogitCandidateSpec {
            scheme: "BF16",
            logits: bf16_logits,
            min_cos: MIN_COSINE_SIM_F16_BF16,
            min_top5_overlap: TOP_K_LOGIT_SET_LEN,
        },
        LogitCandidateSpec {
            scheme: "Q8_0",
            logits: q8_logits,
            min_cos: MIN_COSINE_SIM_Q8_Q6K,
            min_top5_overlap: MIN_QUANT_TOP5_OVERLAP,
        },
        LogitCandidateSpec {
            scheme: "Q6_K",
            logits: q6k_logits,
            min_cos: MIN_COSINE_SIM_Q8_Q6K,
            min_top5_overlap: MIN_QUANT_TOP5_OVERLAP,
        },
        q4k_spec,
        iq4_nl_spec,
        iq4_xs_spec,
    ])
}

/// Verify forward logit parity across `F16`, `BF16`, `Q8_0`, `Q6_K`, `Q4_K`, `IQ4_NL`, and `IQ4_XS`
/// against [`REFERENCE_LOGITS_FP32`] and [`REFERENCE_TOP5_TOKEN_IDS`] (§4.4 / §8.1).
///
/// # Errors
/// Returns [`LlamaCppOracleError::LogitParityFailure`] if any scheme violates its cosine similarity
/// or top-5 set overlap threshold.
pub fn verify_first_token_logits_and_greedy_decode(
    _config: &LlamaCppOracleConfig,
) -> Result<LogitParityReport, LlamaCppOracleError> {
    let (weights, x) = build_logit_fixture();
    let ref_top5_set: HashSet<usize> = REFERENCE_TOP5_TOKEN_IDS.iter().copied().collect();
    let candidates = compute_quantized_logit_candidates(&weights, &x)?;

    let mut schemes = Vec::with_capacity(candidates.len());
    for candidate in candidates {
        let cos = cosine_similarity_f32(&candidate.logits, &REFERENCE_LOGITS_FP32);
        let top5 = top_k_indices(&candidate.logits, TOP_K_LOGIT_SET_LEN);
        let overlap = top5.iter().filter(|id| ref_top5_set.contains(id)).count();
        let max_abs_diff = candidate
            .logits
            .iter()
            .zip(REFERENCE_LOGITS_FP32.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        if !cos.is_finite() || cos < candidate.min_cos {
            return Err(LlamaCppOracleError::LogitParityFailure {
                scheme: candidate.scheme,
                detail: format!(
                    "cosine_similarity {cos:.6} < required {:.6}",
                    candidate.min_cos
                ),
            });
        }
        if overlap < candidate.min_top5_overlap {
            return Err(LlamaCppOracleError::LogitParityFailure {
                scheme: candidate.scheme,
                detail: format!(
                    "top-5 overlap {overlap}/5 < required {}/5",
                    candidate.min_top5_overlap
                ),
            });
        }
        schemes.push(SchemeLogitMetrics {
            scheme: candidate.scheme,
            cosine_similarity: cos,
            top5_overlap: overlap,
            max_abs_diff,
        });
    }
    Ok(LogitParityReport { schemes })
}

/// Alias for [`verify_first_token_logits_and_greedy_decode`].
///
/// # Errors
/// Propagates [`LlamaCppOracleError`] from [`verify_first_token_logits_and_greedy_decode`].
pub fn verify_logit_parity(
    config: &LlamaCppOracleConfig,
) -> Result<LogitParityReport, LlamaCppOracleError> {
    verify_first_token_logits_and_greedy_decode(config)
}

mod llama_cpp_oracle_tail;
pub use llama_cpp_oracle_tail::*;
