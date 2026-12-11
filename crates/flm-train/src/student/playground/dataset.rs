use serde::{Deserialize, Serialize};

use crate::{finetune::JobError, optim::JobSeededRng};

fn usize_to_f32_bounded(n: usize) -> f32 {
    let [b0, b1, b2, b3] = crate::usize_clamped_u32_le_bytes(n);
    f32::from(u16::from_le_bytes([b2, b3])) * 65_536.0_f32 + f32::from(u16::from_le_bytes([b0, b1]))
}

const DEFAULT_BPE_SUBWORD_MERGES: &[(&str, &str)] = &[
    ("t", "h"),
    ("th", "e"),
    ("i", "n"),
    ("in", "g"),
    ("a", "n"),
    ("e", "r"),
    ("o", "n"),
    ("r", "e"),
    ("e", "d"),
    ("s", "t"),
    ("e", "n"),
    ("a", "t"),
    ("o", "r"),
    ("t", "i"),
    ("ti", "on"),
    ("o", "u"),
];

const NON_CORPUS_DIR_FILENAMES: &[&str] = &[
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "adapter_config.json",
    "model.safetensors.index.json",
];

const NON_CORPUS_BINARY_EXTENSIONS: &[&str] = &[
    "safetensors",
    "flmtok",
    "model",
    "bin",
    "gguf",
    "npz",
    "pt",
    "pth",
    "onnx",
];

fn is_skipped_non_corpus_dir_file(path: &std::path::Path) -> bool {
    let Some(file_name) = path.file_name().and_then(|s| s.to_str()) else {
        return true;
    };
    if file_name.starts_with('.') {
        return true;
    }
    let lower_name = file_name.to_ascii_lowercase();
    if NON_CORPUS_DIR_FILENAMES
        .iter()
        .any(|&skip| lower_name == skip)
    {
        return true;
    }
    if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
        let lower_ext = ext.to_ascii_lowercase();
        if NON_CORPUS_BINARY_EXTENSIONS
            .iter()
            .any(|&skip_ext| lower_ext == skip_ext)
        {
            return true;
        }
    }
    false
}

/// Build a byte-level and subword BPE tokenizer bounded strictly to `vocab_size` (`0..vocab_size`).
///
/// Includes subword merges only when `256 + rank_idx < vocab_size` so `vocab_size == 256` remains
/// pure byte-level `0..256` without modulo wrapping (`L139.C.1`).
#[must_use]
pub fn default_bpe_tokenizer_for_vocab(vocab_size: usize) -> flm_tokenizer::BpeTokenizer {
    let b2u = flm_tokenizer::bpe::bytes_to_unicode();
    let byte_cap = vocab_size.min(b2u.len());
    let merge_cap = vocab_size
        .saturating_sub(b2u.len())
        .min(DEFAULT_BPE_SUBWORD_MERGES.len());
    let mut vocab = std::collections::HashMap::with_capacity(byte_cap + merge_cap);
    for (byte_idx, &ch) in b2u.iter().enumerate().take(byte_cap) {
        let Ok(id) = u32::try_from(byte_idx) else {
            continue;
        };
        vocab.insert(ch.to_string(), id);
    }
    let mut merges = Vec::with_capacity(merge_cap);
    for (rank_idx, &(left, right)) in DEFAULT_BPE_SUBWORD_MERGES
        .iter()
        .enumerate()
        .take(merge_cap)
    {
        let Ok(next_id) = u32::try_from(256 + rank_idx) else {
            continue;
        };
        let Ok(rank) = u32::try_from(rank_idx) else {
            continue;
        };
        if let (Some(&id_a), Some(&id_b)) = (vocab.get(left), vocab.get(right)) {
            let combined_token = format!("{left}{right}");
            let combined_id = *vocab.entry(combined_token).or_insert(next_id);
            merges.push(((id_a, id_b), (combined_id, rank)));
        }
    }
    flm_tokenizer::BpeTokenizer::from_vocab_and_merges(vocab, merges, None, None, None)
}

/// Build the default byte-level + subword BPE tokenizer via [`flm_tokenizer::BpeTokenizer`] (`L139.C.1`).
#[must_use]
pub fn default_bpe_tokenizer() -> flm_tokenizer::BpeTokenizer {
    default_bpe_tokenizer_for_vocab(256 + DEFAULT_BPE_SUBWORD_MERGES.len())
}

/// Sliding-window dataset configuration (`OptDatasetConfig`, `L119.B.4`, `docs/design/training_and_quant.md` §9.1).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OptDatasetConfig {
    #[doc = "Sequence length per training window."]
    pub seq_len: usize,
    #[doc = "Sliding window stride in tokens."]
    pub stride: usize,
    #[doc = "Fraction of windows held out for validation perplexity."]
    pub val_split: f32,
    #[doc = "Deterministic permutation seed."]
    pub seed: u64,
}

impl Default for OptDatasetConfig {
    fn default() -> Self {
        Self {
            seq_len: 8,
            stride: 4,
            val_split: 0.2,
            seed: 42,
        }
    }
}

/// Sliding-window sharded dataset (`OptDataset` / [`PretrainCorpus`], `L119.B.4`, `L139.C.1`, `docs/design/training_and_quant.md` §9.1).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptDataset {
    #[doc = "Dataset sliding-window configuration."]
    pub config: OptDatasetConfig,
    #[doc = "Total token count in raw source stream."]
    pub total_tokens: usize,
    #[doc = "Permuted training token windows of length `seq_len` + 1."]
    pub train_windows: Vec<Vec<u32>>,
    #[doc = "Held-out validation token windows of length `seq_len` + 1."]
    pub val_windows: Vec<Vec<u32>>,
}

/// Type alias for [`OptDataset`] used by pretraining corpus pipelines (`L139.C.1`).
pub type PretrainCorpus = OptDataset;

impl OptDataset {
    /// Tokenize a raw text string into subword token IDs via [`flm_tokenizer::BpeTokenizer`] (`L139.C.1`).
    ///
    /// # Errors
    /// Returns [`JobError::Dataset`] if `vocab_size` is zero/overflows `u32`, BPE encoding fails,
    /// or any encoded token ID is `>= vocab_size`.
    pub fn tokenize_text_bpe(text: &str, vocab_size: usize) -> Result<Vec<u32>, JobError> {
        if vocab_size == 0 {
            return Err(JobError::Dataset(
                "vocab_size must be at least 1 for OptDataset::tokenize_text_bpe".to_owned(),
            ));
        }
        let v_u32 = u32::try_from(vocab_size).map_err(|err| {
            JobError::Dataset(format!("vocab_size {vocab_size} exceeds u32: {err}"))
        })?;
        let tok = default_bpe_tokenizer_for_vocab(vocab_size);
        let encoded = flm_tokenizer::Tokenizer::encode(&tok, text, false)
            .map_err(|err| JobError::Dataset(format!("BPE encode failed: {err}")))?;
        for (pos, &id) in encoded.iter().enumerate() {
            if id >= v_u32 {
                return Err(JobError::Dataset(format!(
                    "encoded BPE token_id {id} at pos {pos} >= vocab_size {vocab_size}"
                )));
            }
        }
        Ok(encoded)
    }

    /// Construct an [`OptDataset`] (`PretrainCorpus`) directly from raw text using [`flm_tokenizer`] BPE encoding (`L139.C.1`).
    ///
    /// # Errors
    /// Returns [`JobError`] if BPE encoding produces fewer than 2 tokens.
    pub fn from_text(
        text: &str,
        vocab_size: usize,
        config: OptDatasetConfig,
    ) -> Result<Self, JobError> {
        let tokens = Self::tokenize_text_bpe(text, vocab_size)?;
        Self::from_tokens(&tokens, config)
    }

    /// Construct an [`OptDataset`] from a token stream by slicing overlapping windows of `seq_len + 1` with `stride`.
    ///
    /// # Errors
    /// Returns [`JobError::Checkpoint`] if `tokens` contains fewer than 2 tokens.
    pub fn from_tokens(tokens: &[u32], config: OptDatasetConfig) -> Result<Self, JobError> {
        if tokens.len() < 2 {
            return Err(JobError::Checkpoint(
                "OptDataset requires at least 2 tokens".to_owned(),
            ));
        }
        let seq_len = config.seq_len.max(1).min(tokens.len() - 1);
        let (win_len, stride) = (seq_len + 1, config.stride.max(1));
        let mut windows: Vec<Vec<u32>> = Vec::new();
        let mut start = 0_usize;
        while start + win_len <= tokens.len() {
            if let Some(slice) = tokens.get(start..start + win_len) {
                windows.push(slice.to_vec());
            }
            start += stride;
        }
        if windows.is_empty()
            && let Some(slice) = tokens.get(..win_len)
        {
            windows.push(slice.to_vec());
        }
        let mut rng = JobSeededRng::new(config.seed);
        for i in (1..windows.len()).rev() {
            let j = usize::try_from(rng.next_u64() % ((i + 1) as u64)).unwrap_or(i);
            windows.swap(i, j);
        }
        let clamped_split = config.val_split.clamp(0.05, 0.5);
        let val_percent = (5_usize..=50)
            .min_by(|&a, &b| {
                let da = (usize_to_f32_bounded(a) * 0.01 - clamped_split).abs();
                let db = (usize_to_f32_bounded(b) * 0.01 - clamped_split).abs();
                da.total_cmp(&db)
            })
            .unwrap_or(20);
        let val_count = if windows.len() >= 2 {
            let scaled = windows
                .len()
                .saturating_mul(val_percent)
                .saturating_add(50)
                .div_euclid(100);
            scaled.max(1)
        } else {
            0
        };
        let split_idx = windows.len().saturating_sub(val_count).max(1);
        let train_windows = windows
            .get(..split_idx)
            .map_or_else(Vec::new, <[Vec<u32>]>::to_vec);
        let val_windows = match windows.get(split_idx..) {
            Some(tail) if !tail.is_empty() => tail.to_vec(),
            _ => train_windows.clone(),
        };
        Ok(Self {
            config: OptDatasetConfig {
                seq_len,
                stride,
                ..config
            },
            total_tokens: tokens.len(),
            train_windows,
            val_windows,
        })
    }

    /// Load an [`OptDataset`] from a `TokenBinDataset`, text file, or directory of text files.
    ///
    /// # Errors
    /// Returns [`JobError`] if reading, tokenizing, or token vocabulary bounds validation fails.
    pub fn from_path(
        path: &std::path::Path,
        vocab_size: usize,
        config: OptDatasetConfig,
    ) -> Result<Self, JobError> {
        if vocab_size == 0 {
            return Err(JobError::Dataset(
                "vocab_size must be at least 1 for OptDataset::from_path".to_owned(),
            ));
        }
        let v_u32 = u32::try_from(vocab_size).map_err(|err| {
            JobError::Dataset(format!("vocab_size {vocab_size} exceeds u32: {err}"))
        })?;
        match crate::dataset::TokenBinDataset::open(path) {
            Ok(token_bin) => {
                let mut tokens = Vec::new();
                for idx in 0..token_bin.header().num_records {
                    let rec = token_bin.read_record(idx).map_err(JobError::Io)?;
                    for (pos, &tok) in rec.token_ids.iter().enumerate() {
                        if tok >= v_u32 {
                            return Err(JobError::Dataset(format!(
                                "TokenBinDataset record {idx} pos {pos}: token_id {tok} >= vocab_size {vocab_size}"
                            )));
                        }
                    }
                    tokens.extend(rec.token_ids);
                }
                if tokens.len() >= 2 {
                    return Self::from_tokens(&tokens, config);
                }
            }
            Err(bin_err) => {
                if bin_err.is_empty() {
                    return Err(JobError::Io("empty TokenBinDataset error".to_owned()));
                }
            }
        }
        let raw_text = if path.is_dir() {
            let mut candidate_files = Vec::new();
            for entry_res in std::fs::read_dir(path).map_err(|e| JobError::Io(e.to_string()))? {
                let entry = entry_res.map_err(|e| JobError::Io(e.to_string()))?;
                let entry_path = entry.path();
                if entry_path.is_file() && !is_skipped_non_corpus_dir_file(&entry_path) {
                    candidate_files.push(entry_path);
                }
            }
            candidate_files.sort();
            let mut combined = String::new();
            for file_path in candidate_files {
                match std::fs::read_to_string(&file_path) {
                    Ok(contents) => {
                        combined.push_str(&contents);
                        combined.push('\n');
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::InvalidData => {
                        tracing::debug!(
                            path = %file_path.display(),
                            error = %err,
                            "skipping non-UTF-8 binary file while scanning corpus directory"
                        );
                    }
                    Err(err) => return Err(JobError::Io(err.to_string())),
                }
            }
            combined
        } else {
            std::fs::read_to_string(path).map_err(|e| JobError::Io(e.to_string()))?
        };
        let tokenizer_dir = if path.is_dir() {
            Some(path)
        } else {
            path.parent()
        };
        let tokens: Vec<u32> = if let Some(dir) = tokenizer_dir
            && let Ok(tok) = flm_tokenizer::load_tokenizer_from_dir(dir)
        {
            let encoded = tok.encode(&raw_text, false).map_err(|e| {
                JobError::Dataset(format!("checkpoint tokenizer encode failed: {e}"))
            })?;
            for (pos, &id) in encoded.iter().enumerate() {
                if id >= v_u32 {
                    return Err(JobError::Dataset(format!(
                        "checkpoint tokenizer token_id {id} at pos {pos} >= vocab_size {vocab_size}"
                    )));
                }
            }
            encoded
        } else {
            Self::tokenize_text_bpe(&raw_text, vocab_size)?
        };
        Self::from_tokens(&tokens, config)
    }
}
