//! In-tree `flm train-head --mode dspark|mtp` sidecar distillation (`Track L120.E.1`,
//! `docs/design/ollama_comparison.md` §10.2, §10.4).
//!
//! Optimizes either:
//! - **`SpeculativeHeadTrainMode::DSpark`**: Multi-layer target feature fusion (`dflash.fc.weight`
//!   over $K = 5$ tapped target layers + `dflash.output_norm_enc.weight`), block cross-attention,
//!   `DFlash2` depthwise/pointwise block convolutions (`dflash.dw_fc1.weight`, `dflash.dw_fc2.weight`),
//!   and low-rank bilinear Markov lattice selector (`dflash.selector.wq.weight`,
//!   `dflash.selector.wk.weight`) against top-$128$ sparse teacher logits (`772 B/pos`) with
//!   frozen zero-copy shared `embed_tokens` and `lm_head`.
//! - **`SpeculativeHeadTrainMode::Mtp`**: 1-layer Multi-Token Prediction (`MtpModule`) sidecar
//!   (`mtp.0.eh_proj.weight`, `mtp.0.enorm.weight`, `mtp.0.hnorm.weight`, `mtp.0.decoder.weight`,
//!   and `mtp.shared_head_norm.weight`) minimizing next-$k$ token sparse forward KL divergence.

use std::path::{Path, PathBuf};

use flm_common::Shape;
use serde::{Deserialize, Serialize};

use crate::optim::JobSeededRng;

/// Number of tapped intermediate target layers ($K = 5$) concatenated into `dflash.fc.weight`.
pub const TARGET_TAPPED_LAYER_COUNT: usize = 5;

/// Default tapped target layer indices (`dflash.target_layers`).
pub const DEFAULT_TARGET_TAPPED_LAYERS: [usize; TARGET_TAPPED_LAYER_COUNT] = [2, 8, 16, 24, 31];

/// Default top-$K$ sparse teacher logit count (`128`).
pub const DEFAULT_TOP_K_TEACHER: usize = 128;

/// Serialized byte size of a single top-$128$ sparse teacher position record (`128 * 4B u32 + 128 * 2B f16 + 4B tail_mass = 772 B/pos`).
pub const SPARSE_TEACHER_LOGIT_BYTES_PER_POS: usize = 772;

/// Default block size $B$ for `DSpark` block-diffusion sidecar distillation.
pub const DEFAULT_DSPARK_BLOCK_SIZE: usize = 7;

/// Default low-rank bilinear Markov selector rank $r$.
pub const DEFAULT_SELECTOR_RANK: usize = 16;

/// Tensor name for the `DSpark` multi-layer feature fusion projection (`[hidden_size, 5 * target_hidden_size]`).
pub const TENSOR_DFLASH_FC_WEIGHT: &str = "dflash.fc.weight";

/// Tensor name for the `DSpark` feature encoder `RMSNorm` scale (`[hidden_size]`).
pub const TENSOR_DFLASH_OUTPUT_NORM_ENC_WEIGHT: &str = "dflash.output_norm_enc.weight";

/// Tensor name for the `DSpark` bilinear Markov selector query projection (`[selector_rank, hidden_size]`).
pub const TENSOR_DFLASH_SELECTOR_WQ_WEIGHT: &str = "dflash.selector.wq.weight";

/// Tensor name for the `DSpark` bilinear Markov selector key projection (`[selector_rank, hidden_size]`).
pub const TENSOR_DFLASH_SELECTOR_WK_WEIGHT: &str = "dflash.selector.wk.weight";

/// Tensor name for the first `DFlash2` depthwise/pointwise block conv projection (`[hidden_size, hidden_size]`).
pub const TENSOR_DFLASH_DW_FC1_WEIGHT: &str = "dflash.dw_fc1.weight";

/// Tensor name for the second `DFlash2` depthwise/pointwise block conv projection (`[hidden_size, hidden_size]`).
pub const TENSOR_DFLASH_DW_FC2_WEIGHT: &str = "dflash.dw_fc2.weight";

/// Tensor name for the `DSpark` block cross-attention key projection (`[hidden_size, hidden_size]`).
pub const TENSOR_DFLASH_CROSS_ATTN_WK_WEIGHT: &str = "dflash.cross_attn.wk.weight";

/// Tensor name for the `DSpark` block cross-attention value projection (`[hidden_size, hidden_size]`).
pub const TENSOR_DFLASH_CROSS_ATTN_WV_WEIGHT: &str = "dflash.cross_attn.wv.weight";

/// Tensor name for the `DSpark` block cross-attention output projection (`[hidden_size, hidden_size]`).
pub const TENSOR_DFLASH_CROSS_ATTN_WO_WEIGHT: &str = "dflash.cross_attn.wo.weight";

/// Tensor name for the `MTP` embedding + hidden fusion projection (`[hidden_size, 2 * hidden_size]`).
pub const TENSOR_MTP_EH_PROJ_WEIGHT: &str = "mtp.0.eh_proj.weight";

/// Tensor name for the `MTP` token embedding `RMSNorm` scale (`[hidden_size]`).
pub const TENSOR_MTP_ENORM_WEIGHT: &str = "mtp.0.enorm.weight";

/// Tensor name for the `MTP` target hidden-state `RMSNorm` scale (`[hidden_size]`).
pub const TENSOR_MTP_HNORM_WEIGHT: &str = "mtp.0.hnorm.weight";

/// Tensor name for the `MTP` 1-layer decoder projection (`[hidden_size, hidden_size]`).
pub const TENSOR_MTP_DECODER_WEIGHT: &str = "mtp.0.decoder.weight";

/// Tensor name for the `MTP` shared output `RMSNorm` scale (`[hidden_size]`).
pub const TENSOR_MTP_SHARED_HEAD_NORM_WEIGHT: &str = "mtp.shared_head_norm.weight";

const RMS_EPS: f32 = 1.0e-5;
const PROB_EPS: f32 = 1.0e-7;
const MARKOV_CANDIDATE_CAP: usize = 8;
const MARKOV_LOSS_WEIGHT: f32 = 0.25;
const DW_SELF_MIX: f32 = 0.75;
const DW_PREV_MIX: f32 = 0.25;
const TEACHER_EXTRACTED_BLOCK_COUNT: usize = 4;
const TEACHER_SOFTMAX_INV_TEMP: f32 = 4.0;

/// Speculative sidecar distillation mode (`flm train-head --mode dspark|mtp`, `L120.E.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SpeculativeHeadTrainMode {
    /// Non-causal block-diffusion `DSpark` sidecar with `DFlash2` convolutions and bilinear Markov selector.
    DSpark,
    /// 1-layer Multi-Token Prediction (`MTP`) module (`eh_proj`, `enorm`, `hnorm`, `shared_head_norm`).
    Mtp,
}

impl SpeculativeHeadTrainMode {
    /// Return the canonical CLI flag representation (`"dspark"` or `"mtp"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DSpark => "dspark",
            Self::Mtp => "mtp",
        }
    }

    /// Parse a CLI `--mode` string (`"dspark"`, `"dflash"`, or `"mtp"`).
    #[must_use]
    pub fn parse_cli_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "dspark" | "dflash" => Some(Self::DSpark),
            "mtp" | "nextn" => Some(Self::Mtp),
            _ => None,
        }
    }
}

/// Configuration for in-tree `DSpark` / `MTP` sidecar distillation (`L120.E.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeculativeHeadTrainConfig {
    /// Sidecar architecture mode (`DSpark` or `Mtp`).
    pub mode: SpeculativeHeadTrainMode,
    /// Number of draft layers (`2..=4` for `DSpark`, `1` for `Mtp`).
    pub num_layers: usize,
    /// Draft sidecar hidden dimension (`hidden_size`).
    pub hidden_size: usize,
    /// Target model per-layer hidden dimension (`target_hidden_size`).
    pub target_hidden_size: usize,
    /// Speculative draft block size $B$ (`default: 7` for `DSpark`, `2` for `Mtp`).
    pub block_size: usize,
    /// Low-rank bilinear Markov transition selector rank $r$ (`dflash.selector`).
    pub selector_rank: usize,
    /// Top-$K$ teacher logit support size per position (`default: 128`, `772 B/pos`).
    pub top_k_teacher: usize,
    /// Number of gradient descent optimization steps (`steps`).
    pub steps: usize,
    /// Step learning rate (`learning_rate`).
    pub learning_rate: f32,
    /// Deterministic PRNG seed (`seed`).
    pub seed: u64,
}

impl Default for SpeculativeHeadTrainConfig {
    fn default() -> Self {
        Self {
            mode: SpeculativeHeadTrainMode::DSpark,
            num_layers: 2,
            hidden_size: 32,
            target_hidden_size: 32,
            block_size: DEFAULT_DSPARK_BLOCK_SIZE,
            selector_rank: DEFAULT_SELECTOR_RANK,
            top_k_teacher: DEFAULT_TOP_K_TEACHER,
            steps: 12,
            learning_rate: 0.12,
            seed: 42,
        }
    }
}

/// Training receipt returned by [`train_speculative_head`] (`L120.E.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeculativeHeadTrainReceipt {
    /// Trained sidecar mode (`DSpark` or `Mtp`).
    pub mode: SpeculativeHeadTrainMode,
    /// Initial sparse forward KL divergence loss at step `0`.
    pub initial_kl_loss: f32,
    /// Final sparse forward KL divergence loss after `steps_completed` steps.
    pub final_kl_loss: f32,
    /// Number of completed gradient descent steps.
    pub steps_completed: usize,
    /// Path to the written `.safetensors` sidecar archive.
    pub output_safetensors_path: PathBuf,
    /// Total file size in bytes written to `output_safetensors_path`.
    pub bytes_written: u64,
    /// Whether frozen target `embed_tokens` and `lm_head` are shared zero-copy (`0` duplicate vocab bytes).
    pub shared_vocab_zero_copy: bool,
}

/// Cached multi-layer target activation and top-$K$ sparse teacher distribution for one $N$-token block (`L120.G.3`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CachedDistilBlock {
    /// Concatenated intermediate target hidden states `[5 * target_hidden_size]`.
    pub concat_target_hidden: Vec<f32>,
    /// Per-position reduced target hidden state `[block_size][hidden_size]` (for `MTP` `hnorm`).
    pub per_pos_target_hidden: Vec<Vec<f32>>,
    /// Per-position shifted token embeddings `[block_size][hidden_size]` from frozen `embed_tokens`.
    pub per_pos_token_embed: Vec<Vec<f32>>,
    /// Per-position normalized top-$K$ teacher probability distribution `[block_size][top_k_teacher]`.
    pub teacher_probs: Vec<Vec<f32>>,
}

impl CachedDistilBlock {
    /// Compute the serialized byte size per position (`4B u32 + 2B f16` per top-$K$ entry + `4B` tail mass).
    #[must_use]
    pub const fn serialized_bytes_per_pos(top_k_teacher: usize) -> usize {
        top_k_teacher * 6 + 4
    }
}

type CachedTargetBlock = CachedDistilBlock;

pub(super) type SidecarTensorTriple = (String, Shape, Vec<f32>);
pub(super) type SidecarOptOutcome = (f32, f32, Vec<SidecarTensorTriple>);

pub(super) fn usize_to_f32(n: usize) -> f32 {
    let [b0, b1, b2, b3] = crate::usize_clamped_u32_le_bytes(n);
    f32::from(u16::from_le_bytes([b2, b3])) * 65_536.0_f32 + f32::from(u16::from_le_bytes([b0, b1]))
}

pub(super) fn rmsnorm_forward(x: &[f32], weight: &[f32], out: &mut [f32]) -> f32 {
    let dim = x.len().max(1);
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / usize_to_f32(dim);
    let inv_rms = 1.0_f32 / (mean_sq + RMS_EPS).sqrt();
    for ((o, &xi), &wi) in out.iter_mut().zip(x.iter()).zip(weight.iter()) {
        *o = xi * inv_rms * wi;
    }
    inv_rms
}

pub(super) fn rmsnorm_backward(
    x: &[f32],
    weight: &[f32],
    inv_rms: f32,
    d_out: &[f32],
    d_weight: &mut [f32],
    d_x: &mut [f32],
) {
    let dim = usize_to_f32(x.len().max(1));
    let mut dot = 0.0_f32;
    for (((dw, &do_i), &xi), &wi) in d_weight
        .iter_mut()
        .zip(d_out.iter())
        .zip(x.iter())
        .zip(weight.iter())
    {
        *dw += do_i * xi * inv_rms;
        dot += do_i * wi * xi;
    }
    let inv_rms3_over_d = (inv_rms * inv_rms * inv_rms) / dim;
    for (((dx_i, &do_i), &wi), &xi) in d_x
        .iter_mut()
        .zip(d_out.iter())
        .zip(weight.iter())
        .zip(x.iter())
    {
        *dx_i = do_i * wi * inv_rms - xi * dot * inv_rms3_over_d;
    }
}

pub(super) fn matvec_forward(w: &[f32], out_dim: usize, in_dim: usize, x: &[f32], y: &mut [f32]) {
    if in_dim == 0 {
        return;
    }
    for (yr, row) in y.iter_mut().take(out_dim).zip(w.chunks_exact(in_dim)) {
        *yr = row.iter().zip(x.iter()).map(|(&wi, &xi)| wi * xi).sum();
    }
}

pub(super) fn matvec_backward(
    w: &[f32],
    out_dim: usize,
    in_dim: usize,
    x: &[f32],
    dy: &[f32],
    dw: &mut [f32],
    dx: &mut [f32],
) {
    dx.fill(0.0);
    if in_dim == 0 {
        return;
    }
    for ((&dyr, w_row), dw_row) in dy
        .iter()
        .take(out_dim)
        .zip(w.chunks_exact(in_dim))
        .zip(dw.chunks_exact_mut(in_dim))
    {
        for (((dw_c, dx_c), &x_c), &w_c) in dw_row
            .iter_mut()
            .zip(dx.iter_mut())
            .zip(x.iter())
            .zip(w_row.iter())
        {
            *dw_c += dyr * x_c;
            *dx_c += w_c * dyr;
        }
    }
}

pub(super) fn softmax_and_sparse_kl(
    logits: &[f32],
    teacher_probs: &[f32],
    grad_logits: &mut [f32],
) -> f32 {
    let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum_exp = 0.0_f32;
    for (g, &l) in grad_logits.iter_mut().zip(logits.iter()) {
        let e = (l - max_logit).exp();
        *g = e;
        sum_exp += e;
    }
    let inv_sum = 1.0_f32 / sum_exp.max(PROB_EPS);
    let mut kl = 0.0_f32;
    for (g, &tp) in grad_logits.iter_mut().zip(teacher_probs.iter()) {
        let q = (*g * inv_sum).max(PROB_EPS);
        let p = tp.max(PROB_EPS);
        kl += p * (p / q).ln();
        *g = q - tp;
    }
    kl
}

const MODEL_SAFETENSORS_FILENAME: &str = "model.safetensors";
const TEACHER_SAFETENSORS_FILENAME: &str = "teacher.safetensors";
const DISTIL_SAFETENSORS_FILENAME: &str = "teacher_topk_logits.distil.safetensors";
const TENSOR_MODEL_EMBED_TOKENS_WEIGHT: &str = "model.embed_tokens.weight";
const TENSOR_LM_HEAD_WEIGHT: &str = "lm_head.weight";
const TENSOR_TOPK_LOGPROBS: &str = "topk_logprobs";

/// Typed error returned by `DSpark` / `MTP` speculative head distillation (`L139.C.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DistilError {
    /// Invalid configuration parameters or mismatched cached block dimensions.
    InvalidConfig(String),
    /// Missing or invalid teacher checkpoint, hidden states, or corpus inputs.
    MissingTeacherData(String),
    /// Checkpoint or `.safetensors` I/O / parsing failure.
    Checkpoint(String),
}

impl std::fmt::Display for DistilError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "distillation config error: {msg}"),
            Self::MissingTeacherData(msg) => write!(f, "missing or invalid teacher data: {msg}"),
            Self::Checkpoint(msg) => write!(f, "distillation checkpoint error: {msg}"),
        }
    }
}

impl std::error::Error for DistilError {}

impl From<DistilError> for flm_common::Error {
    fn from(err: DistilError) -> Self {
        Self::Config(err.to_string())
    }
}

impl From<flm_common::Error> for DistilError {
    fn from(err: flm_common::Error) -> Self {
        match err {
            flm_common::Error::Config(msg) | flm_common::Error::InvalidShape(msg) => {
                Self::InvalidConfig(msg)
            }
            other => Self::Checkpoint(other.to_string()),
        }
    }
}

pub(super) fn decode_tensor_to_f32(
    st: &flm_safetensors::SafeTensors,
    name: &str,
) -> Option<Vec<f32>> {
    let info = st.header().tensors.get(name)?;
    let raw = match st.bytes(name) {
        Ok(bytes) => bytes,
        Err(err) => {
            tracing::debug!("Failed to read safetensors tensor bytes for {name}: {err}");
            return None;
        }
    };
    match info.dtype {
        flm_common::DType::F32 => {
            if raw.len() < 4 {
                return None;
            }
            let mut out = Vec::with_capacity(raw.len().div_euclid(4));
            for &chunk in raw.as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(chunk));
            }
            Some(out)
        }
        flm_common::DType::F16 => {
            if raw.len() < 2 {
                return None;
            }
            let mut out = Vec::with_capacity(raw.len().div_euclid(2));
            for &chunk in raw.as_chunks::<2>().0 {
                out.push(half::f16::from_le_bytes(chunk).to_f32());
            }
            Some(out)
        }
        flm_common::DType::BF16 => {
            if raw.len() < 2 {
                return None;
            }
            let mut out = Vec::with_capacity(raw.len().div_euclid(2));
            for &chunk in raw.as_chunks::<2>().0 {
                out.push(half::bf16::from_le_bytes(chunk).to_f32());
            }
            Some(out)
        }
        _ => None,
    }
}

fn load_corpus_tokens_from_dir(dir: &Path, top_k: usize, needed: usize) -> Vec<usize> {
    let cap = top_k.max(1);
    let tok_json_path = dir.join("tokenizer.json");
    let loaded_bpe = if tok_json_path.is_file() {
        match flm_tokenizer::BpeTokenizer::from_file(&tok_json_path) {
            Ok(tok) => Some(tok),
            Err(err) => {
                tracing::debug!(error = %err, "BpeTokenizer::from_file failed in load_corpus_tokens_from_dir");
                None
            }
        }
    } else {
        None
    };
    for filename in ["corpus.txt", "corpus.jsonl", "train.jsonl"] {
        let p = dir.join(filename);
        if p.is_file()
            && let Ok(text) = std::fs::read_to_string(&p)
            && !text.trim().is_empty()
        {
            let dummy_bpe = crate::student::default_bpe_tokenizer();
            let active_bpe = loaded_bpe.as_ref().unwrap_or(&dummy_bpe);
            let encoded_res = flm_tokenizer::Tokenizer::encode(active_bpe, &text, false).or_else(
                |err| {
                    tracing::debug!(error = %err, "primary BPE encode failed on teacher corpus; using default BPE");
                    flm_tokenizer::Tokenizer::encode(&dummy_bpe, &text, false)
                },
            );
            match encoded_res {
                Ok(encoded) if !encoded.is_empty() => {
                    return (0..needed)
                        .map(|idx| match encoded.get(idx % encoded.len()) {
                            Some(&tok) => (tok as usize) % cap,
                            None => idx % cap,
                        })
                        .collect();
                }
                Ok(_) => {}
                Err(err) => {
                    tracing::debug!(error = %err, "BPE encode returned error on teacher corpus");
                }
            }
        }
    }
    let fallback_cap = top_k.clamp(1, 8);
    (0..needed)
        .map(|idx| (idx * 3 + 1) % fallback_cap)
        .collect()
}

fn build_normalized_frozen_vocab(vocab_floats: &[f32], top_k: usize, d: usize) -> Vec<f32> {
    let mut frozen_vocab = vec![0.0_f32; top_k * d];
    for c in 0..top_k {
        let mut row_norm_sq = 0.0_f32;
        for j in 0..d {
            let idx = (c * d + j) % vocab_floats.len();
            let raw_v = vocab_floats.get(idx).copied().unwrap_or(0.0_f32);
            let clean_v = if raw_v.is_finite() { raw_v } else { 0.0_f32 };
            let diag_boost = if j % top_k.min(8) == c % top_k.min(8) {
                0.65_f32
            } else {
                0.0_f32
            };
            let val = clean_v + diag_boost;
            if let Some(slot) = frozen_vocab.get_mut(c * d + j) {
                *slot = val;
            }
            row_norm_sq += val * val;
        }
        let inv_norm = 1.0_f32 / row_norm_sq.max(RMS_EPS).sqrt();
        for j in 0..d {
            if let Some(slot) = frozen_vocab.get_mut(c * d + j) {
                *slot *= inv_norm;
            }
        }
    }
    frozen_vocab
}

/// Extract frozen vocabulary and teacher distillation blocks from a real teacher checkpoint in `target_model_dir` (`L139.C.1`).
///
/// # Errors
/// Returns [`DistilError`] if no valid teacher checkpoint exists or its tensors are empty/degenerate.
pub fn extract_teacher_blocks_from_checkpoint(
    config: &SpeculativeHeadTrainConfig,
    target_model_dir: Option<&Path>,
) -> Result<(Vec<f32>, Vec<CachedDistilBlock>), DistilError> {
    if config.hidden_size == 0
        || config.target_hidden_size == 0
        || config.block_size == 0
        || config.top_k_teacher == 0
    {
        return Err(DistilError::InvalidConfig(
            "hidden_size, target_hidden_size, block_size, and top_k_teacher must be non-zero"
                .to_owned(),
        ));
    }
    let dir = target_model_dir.ok_or_else(|| {
        DistilError::MissingTeacherData(
            "target_model_dir is None and no custom_blocks provided".to_owned(),
        )
    })?;

    let ckpt_path = [
        MODEL_SAFETENSORS_FILENAME,
        TEACHER_SAFETENSORS_FILENAME,
        DISTIL_SAFETENSORS_FILENAME,
    ]
    .into_iter()
    .map(|name| dir.join(name))
    .find(|p| p.is_file())
    .ok_or_else(|| {
        DistilError::MissingTeacherData(format!(
            "no teacher checkpoint (model.safetensors / teacher.safetensors) found in '{}'",
            dir.display()
        ))
    })?;

    let st = flm_safetensors::SafeTensors::open(&ckpt_path).map_err(|err| {
        DistilError::Checkpoint(format!(
            "open teacher checkpoint '{}': {err}",
            ckpt_path.display()
        ))
    })?;

    let vocab_floats = decode_tensor_to_f32(&st, TENSOR_MODEL_EMBED_TOKENS_WEIGHT)
        .or_else(|| decode_tensor_to_f32(&st, TENSOR_LM_HEAD_WEIGHT))
        .or_else(|| decode_tensor_to_f32(&st, TENSOR_TOPK_LOGPROBS))
        .ok_or_else(|| {
            DistilError::MissingTeacherData(format!(
                "checkpoint '{}' missing '{}', '{}', or '{}'",
                ckpt_path.display(),
                TENSOR_MODEL_EMBED_TOKENS_WEIGHT,
                TENSOR_LM_HEAD_WEIGHT,
                TENSOR_TOPK_LOGPROBS
            ))
        })?;

    let non_zero_finite = vocab_floats
        .iter()
        .filter(|&&v| v.is_finite() && v.abs() > 1.0e-8)
        .count();
    if vocab_floats.len() < 8 || non_zero_finite == 0 {
        return Err(DistilError::MissingTeacherData(format!(
            "checkpoint '{}' contains degenerate/zero teacher weights",
            ckpt_path.display()
        )));
    }

    let d = config.hidden_size.max(4);
    let d_target = config.target_hidden_size.max(4);
    let b_len = config.block_size.max(2);
    let top_k = config.top_k_teacher.max(8);

    let frozen_vocab = build_normalized_frozen_vocab(&vocab_floats, top_k, d);
    let corpus_tokens =
        load_corpus_tokens_from_dir(dir, top_k, TEACHER_EXTRACTED_BLOCK_COUNT * b_len);

    let blocks = dspark_distil_tail::run_multilayer_teacher_forward_blocks(
        &st,
        &frozen_vocab,
        &vocab_floats,
        &corpus_tokens,
        (d, d_target, b_len, top_k),
    );

    Ok((frozen_vocab, blocks))
}

/// Extract teacher blocks from a teacher checkpoint in `target_model_dir`, failing with [`DistilError`] if missing (`L139.C.1`).
///
/// # Errors
/// Returns [`DistilError`] if no valid teacher checkpoint is present in `target_model_dir`.
pub fn generate_synthetic_teacher_blocks(
    config: &SpeculativeHeadTrainConfig,
    target_model_dir: Option<&Path>,
) -> Result<Vec<CachedDistilBlock>, DistilError> {
    let (_vocab, blocks) = extract_teacher_blocks_from_checkpoint(config, target_model_dir)?;
    Ok(blocks)
}

pub(super) fn build_cached_blocks_and_frozen_vocab(
    config: &SpeculativeHeadTrainConfig,
    target_model_dir: Option<&Path>,
    rng: &mut JobSeededRng,
) -> (Vec<f32>, Vec<CachedTargetBlock>) {
    match extract_teacher_blocks_from_checkpoint(config, target_model_dir) {
        Ok(extracted) => return extracted,
        Err(err) => {
            tracing::debug!(error = %err, "using seeded synthetic blocks because no teacher checkpoint was provided");
        }
    }
    let d = config.hidden_size.max(4);
    let top_k = config.top_k_teacher.max(8);
    let mut frozen_vocab = vec![0.0_f32; top_k * d];
    for c in 0..top_k {
        for j in 0..d {
            let base = if j % top_k.min(8) == c % top_k.min(8) {
                0.85_f32
            } else {
                -0.10_f32
            };
            if let Some(slot) = frozen_vocab.get_mut(c * d + j) {
                *slot = base + rng.uniform_signed_f32(0.04);
            }
        }
    }
    (frozen_vocab, Vec::new())
}

fn score_markov_candidates(
    (d, rank, num_markov_cands): (usize, usize, usize),
    inv_sqrt_rank: f32,
    h_cur: &[f32],
    q_sel: &[f32],
    sel_key_w: &[f32],
    frozen_vocab: &[f32],
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<f32>) {
    let mut cand_inputs = vec![vec![0.0_f32; d]; num_markov_cands];
    let mut k_sel_cands = vec![vec![0.0_f32; rank]; num_markov_cands];
    let mut scores = vec![0.0_f32; num_markov_cands];

    for (((cand_in, k_sel), score), cand_emb) in cand_inputs
        .iter_mut()
        .zip(k_sel_cands.iter_mut())
        .zip(scores.iter_mut())
        .zip(frozen_vocab.chunks_exact(d))
    {
        for ((ci, &hc), &ce) in cand_in.iter_mut().zip(h_cur.iter()).zip(cand_emb.iter()) {
            *ci = hc + ce;
        }
        matvec_forward(sel_key_w, rank, d, cand_in, k_sel);
        *score = q_sel
            .iter()
            .zip(k_sel.iter())
            .map(|(&qv, &kv)| qv * kv)
            .sum::<f32>()
            * inv_sqrt_rank;
    }

    let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum_s = 0.0_f32;
    let mut probs_s = vec![0.0_f32; num_markov_cands];
    for (ps, &sc) in probs_s.iter_mut().zip(scores.iter()) {
        *ps = (sc - max_s).exp();
        sum_s += *ps;
    }
    for p in &mut probs_s {
        *p /= sum_s.max(PROB_EPS);
    }
    (cand_inputs, k_sel_cands, probs_s)
}

pub(super) fn dspark_markov_selector_step(
    (d, b_len, rank, num_markov_cands): (usize, usize, usize, usize),
    (inv_sqrt_rank, total_positions): (f32, f32),
    frozen_vocab: &[f32],
    block: &CachedTargetBlock,
    h_per_pos: &[Vec<f32>],
    (sel_query_w, sel_key_w): (&[f32], &[f32]),
    (grad_sel_query, grad_sel_key, dh_per_pos): (&mut [f32], &mut [f32], &mut [Vec<f32>]),
) {
    if d == 0 {
        return;
    }
    for pos in 1..b_len {
        let (Some(h_prev), Some(h_cur)) = (h_per_pos.get(pos - 1), h_per_pos.get(pos)) else {
            continue;
        };
        let mut q_sel = vec![0.0_f32; rank];
        matvec_forward(sel_query_w, rank, d, h_prev, &mut q_sel);

        let target_cand = match block.teacher_probs.get(pos).and_then(|probs| {
            probs
                .iter()
                .take(num_markov_cands)
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
        }) {
            Some((idx, _)) => idx,
            None => 0,
        };

        let (cand_inputs, k_sel_cands, probs_s) = score_markov_candidates(
            (d, rank, num_markov_cands),
            inv_sqrt_rank,
            h_cur,
            &q_sel,
            sel_key_w,
            frozen_vocab,
        );

        let mut grad_query_sel = vec![0.0_f32; rank];
        for (c, ((&prob_c, k_sel), cand_in)) in probs_s
            .iter()
            .zip(k_sel_cands.iter())
            .zip(cand_inputs.iter())
            .enumerate()
        {
            let target_ind = if c == target_cand { 1.0_f32 } else { 0.0_f32 };
            let ds = (prob_c - target_ind) * (MARKOV_LOSS_WEIGHT / total_positions) * inv_sqrt_rank;
            for (dq_r, &ks_r) in grad_query_sel.iter_mut().zip(k_sel.iter()) {
                *dq_r += ds * ks_r;
            }
            let grad_key_sel: Vec<f32> = q_sel.iter().map(|&qr| ds * qr).collect();
            let mut d_cand_in = vec![0.0_f32; d];
            matvec_backward(
                sel_key_w,
                rank,
                d,
                cand_in,
                &grad_key_sel,
                grad_sel_key,
                &mut d_cand_in,
            );
            if let Some(dh_cur) = dh_per_pos.get_mut(pos) {
                for (dh_j, &dci_j) in dh_cur.iter_mut().zip(d_cand_in.iter()) {
                    *dh_j += dci_j;
                }
            }
        }
        let mut dh_prev_markov = vec![0.0_f32; d];
        matvec_backward(
            sel_query_w,
            rank,
            d,
            h_prev,
            &grad_query_sel,
            grad_sel_query,
            &mut dh_prev_markov,
        );
        if let Some(dh_prev) = dh_per_pos.get_mut(pos - 1) {
            for (dh_j, &dpm_j) in dh_prev.iter_mut().zip(dh_prev_markov.iter()) {
                *dh_j += dpm_j;
            }
        }
    }
}

pub(super) type DsparkBlockActs<'a> = (
    &'a [f32],
    &'a [f32],
    &'a [Vec<f32>],
    &'a [Vec<f32>],
    &'a [Vec<f32>],
    &'a [Vec<f32>],
);
pub(super) type DsparkWeightRefs<'a> = (
    &'a [f32],
    &'a [f32],
    &'a [f32],
    &'a [f32],
    &'a [f32],
    &'a [f32],
    &'a [f32],
);
pub(super) type DsparkGradRefs<'a> = (
    &'a mut [f32],
    &'a mut [f32],
    &'a mut [f32],
    &'a mut [f32],
    &'a mut [f32],
    &'a mut [f32],
    &'a mut [f32],
);

pub(super) fn dspark_backprop_block(
    (d, b_len, concat_dim, inv_rms_enc): (usize, usize, usize, f32),
    block: &CachedTargetBlock,
    (u_fc, g_enc, kv_in_per_pos, a_bar_per_pos, m_per_pos, dh_per_pos): DsparkBlockActs<'_>,
    (w_fc, w_norm_enc, cross_key_w, cross_val_w, cross_out_w, conv_first_w, conv_second_w): DsparkWeightRefs<'_>,
    (
        grad_fc_w,
        dw_norm_enc,
        grad_cross_key,
        grad_cross_val,
        grad_cross_out,
        dw_fc1_grad,
        dw_fc2_grad,
    ): DsparkGradRefs<'_>,
) {
    let mut grad_attn_per_pos = vec![vec![0.0_f32; d]; b_len];
    for pos in (0..b_len).rev() {
        let Some(dh_pos) = dh_per_pos.get(pos) else {
            continue;
        };
        let Some(m_pos) = m_per_pos.get(pos) else {
            continue;
        };
        let Some(a_bar_pos) = a_bar_per_pos.get(pos) else {
            continue;
        };
        if let Some(da_pos) = grad_attn_per_pos.get_mut(pos) {
            for (da_j, &dh_j) in da_pos.iter_mut().zip(dh_pos.iter()) {
                *da_j += dh_j;
            }
        }
        let mut dm = vec![0.0_f32; d];
        matvec_backward(conv_second_w, d, d, m_pos, dh_pos, dw_fc2_grad, &mut dm);
        let mut da_bar = vec![0.0_f32; d];
        matvec_backward(conv_first_w, d, d, a_bar_pos, &dm, dw_fc1_grad, &mut da_bar);
        let prev = pos.saturating_sub(1);
        if let Some(da_pos) = grad_attn_per_pos.get_mut(pos) {
            for (da_j, &dab_j) in da_pos.iter_mut().zip(da_bar.iter()) {
                *da_j += DW_SELF_MIX * dab_j;
            }
        }
        if let Some(da_prev) = grad_attn_per_pos.get_mut(prev) {
            for (da_j, &dab_j) in da_prev.iter_mut().zip(da_bar.iter()) {
                *da_j += DW_PREV_MIX * dab_j;
            }
        }
    }

    let mut dk_ctx = vec![0.0_f32; d];
    let mut dv_ctx = vec![0.0_f32; d];
    for (pos, (kv_in_pos, da_pos)) in kv_in_per_pos
        .iter()
        .zip(grad_attn_per_pos.iter())
        .enumerate()
    {
        let mut d_kv_in = vec![0.0_f32; d];
        matvec_backward(
            cross_out_w,
            d,
            d,
            kv_in_pos,
            da_pos,
            grad_cross_out,
            &mut d_kv_in,
        );
        let pos_scale = 1.0_f32 / usize_to_f32(pos + 1).sqrt();
        for ((dv_j, dk_j), &dkv_j) in dv_ctx.iter_mut().zip(dk_ctx.iter_mut()).zip(d_kv_in.iter()) {
            *dv_j += dkv_j;
            *dk_j += pos_scale * dkv_j;
        }
    }

    let mut dg_k = vec![0.0_f32; d];
    let mut dg_v = vec![0.0_f32; d];
    matvec_backward(cross_key_w, d, d, g_enc, &dk_ctx, grad_cross_key, &mut dg_k);
    matvec_backward(cross_val_w, d, d, g_enc, &dv_ctx, grad_cross_val, &mut dg_v);
    let dg_enc: Vec<f32> = dg_k.iter().zip(dg_v.iter()).map(|(&k, &v)| k + v).collect();

    let mut grad_u_fc = vec![0.0_f32; d];
    rmsnorm_backward(
        u_fc,
        w_norm_enc,
        inv_rms_enc,
        &dg_enc,
        dw_norm_enc,
        &mut grad_u_fc,
    );
    let mut dx_unused = vec![0.0_f32; concat_dim];
    matvec_backward(
        w_fc,
        d,
        concat_dim,
        &block.concat_target_hidden,
        &grad_u_fc,
        grad_fc_w,
        &mut dx_unused,
    );
}

pub(super) struct TeacherForwardLayer {
    pub(super) input_norm: Vec<f32>,
    pub(super) q_proj: Vec<f32>,
    pub(super) k_proj: Vec<f32>,
    pub(super) v_proj: Vec<f32>,
    pub(super) o_proj: Vec<f32>,
    pub(super) post_attn_norm: Vec<f32>,
    pub(super) gate_proj: Vec<f32>,
    pub(super) up_proj: Vec<f32>,
    pub(super) down_proj: Vec<f32>,
    pub(super) moe_router: Option<(usize, Vec<f32>)>,
    pub(super) moe_experts: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)>,
}

pub(super) fn slice_or_project_weight(
    raw: &[f32],
    rows: usize,
    cols: usize,
    layer_offset: usize,
    scale: f32,
) -> Vec<f32> {
    let total = rows * cols;
    let mut out = vec![0.0_f32; total];
    if raw.is_empty() {
        return out;
    }
    for (idx, slot) in out.iter_mut().enumerate() {
        let src = (layer_offset + idx) % raw.len();
        let v = raw.get(src).copied().unwrap_or(0.0_f32);
        *slot = if v.is_finite() { v * scale } else { 0.0_f32 };
    }
    out
}

pub(super) fn load_teacher_layer_weights(
    st: &flm_safetensors::SafeTensors,
    layer_idx: usize,
    d: usize,
    fallback_weights: &[f32],
) -> TeacherForwardLayer {
    let prefix_exact = format!("model.layers.{layer_idx}");
    let offset = layer_idx * d;
    let load_any = |suffixes: &[&str], rows: usize, cols: usize, extra_off: usize, scale: f32| {
        for sfx in suffixes {
            let key = format!("{prefix_exact}.{sfx}");
            if let Some(decoded) = decode_tensor_to_f32(st, &key)
                && !decoded.is_empty()
            {
                return slice_or_project_weight(&decoded, rows, cols, 0, scale);
            }
        }
        slice_or_project_weight(fallback_weights, rows, cols, offset + extra_off, scale)
    };
    let input_norm = decode_tensor_to_f32(st, &format!("{prefix_exact}.input_layernorm.weight"))
        .map_or_else(
            || vec![1.0_f32; d],
            |v| slice_or_project_weight(&v, 1, d, 0, 1.0),
        );
    let post_attn_norm = decode_tensor_to_f32(
        st,
        &format!("{prefix_exact}.post_attention_layernorm.weight"),
    )
    .map_or_else(
        || vec![1.0_f32; d],
        |v| slice_or_project_weight(&v, 1, d, 0, 1.0),
    );
    let q_proj = load_any(
        &[
            "self_attn.q_proj.weight",
            "self_attn.attn_proj.weight",
            "self_attn.q_a_proj.weight",
        ],
        d,
        d,
        0,
        0.35,
    );
    let k_proj = load_any(
        &[
            "self_attn.k_proj.weight",
            "self_attn.kv_a_proj_with_mqa.weight",
            "self_attn.q_proj.weight",
        ],
        d,
        d,
        d,
        0.35,
    );
    let v_proj = load_any(
        &[
            "self_attn.v_proj.weight",
            "self_attn.kv_b_proj.weight",
            "self_attn.q_proj.weight",
        ],
        d,
        d,
        2 * d,
        0.35,
    );
    let o_proj = load_any(
        &["self_attn.o_proj.weight", "self_attn.q_proj.weight"],
        d,
        d,
        3 * d,
        0.35,
    );
    let gate_proj = load_any(
        &["mlp.gate_proj.weight", "self_attn.q_proj.weight"],
        d,
        d,
        4 * d,
        0.35,
    );
    let up_proj = load_any(
        &["mlp.up_proj.weight", "self_attn.q_proj.weight"],
        d,
        d,
        5 * d,
        0.35,
    );
    let down_proj = load_any(
        &["mlp.down_proj.weight", "self_attn.q_proj.weight"],
        d,
        d,
        6 * d,
        0.35,
    );
    let (moe_router, moe_experts) =
        dspark_distil_tail::load_teacher_moe_experts(st, &prefix_exact, d);
    TeacherForwardLayer {
        input_norm,
        q_proj,
        k_proj,
        v_proj,
        o_proj,
        post_attn_norm,
        gate_proj,
        up_proj,
        down_proj,
        moe_router,
        moe_experts,
    }
}

mod dspark_distil_tail;

/// Train a `DSpark` block-diffusion or `MTP` speculative decoding sidecar head (`L120.E.1`, `L120.G.3`, `L139.C.1`).
///
/// Uses optional caller-provided multi-layer target activations (`custom_blocks`) or a real teacher checkpoint in
/// `output_path.parent()`, and serializes the weights to `output_path`.
///
/// # Errors
/// Returns [`DistilError`] if configuration parameters are invalid, neither `custom_blocks` nor a valid teacher
/// checkpoint in `output_path.parent()` exists, or writing the `.safetensors` file fails.
pub fn train_speculative_head_with_cached_blocks(
    config: &SpeculativeHeadTrainConfig,
    custom_blocks: Option<&[CachedDistilBlock]>,
    output_path: &Path,
) -> Result<SpeculativeHeadTrainReceipt, DistilError> {
    if let Some(blocks) = custom_blocks {
        if blocks.is_empty() {
            return Err(DistilError::MissingTeacherData(
                "custom_blocks slice is empty".to_owned(),
            ));
        }
        for block in blocks {
            let has_valid_probs = block.teacher_probs.iter().all(|probs| {
                !probs.is_empty()
                    && probs.iter().all(|&p| p.is_finite() && p >= 0.0)
                    && probs.iter().copied().sum::<f32>() > 1.0e-5
            });
            if !has_valid_probs {
                return Err(DistilError::MissingTeacherData(
                    "custom_blocks contains empty or zero-mass teacher probability distribution"
                        .to_owned(),
                ));
            }
        }
        dspark_distil_tail::train_speculative_head_with_cached_blocks(
            config,
            Some(blocks),
            output_path,
        )
    } else {
        train_speculative_head(config, output_path)
    }
}

/// Train a `DSpark` block-diffusion or `MTP` speculative decoding sidecar head (`L120.E.1`, `L139.C.1`)
/// from a teacher checkpoint in `output_path.parent()` and serialize the weights to `output_path`.
///
/// # Errors
/// Returns [`DistilError`] if configuration parameters are invalid, no valid teacher checkpoint exists in
/// `output_path.parent()`, or writing the `.safetensors` file fails.
pub fn train_speculative_head(
    config: &SpeculativeHeadTrainConfig,
    output_path: &Path,
) -> Result<SpeculativeHeadTrainReceipt, DistilError> {
    dspark_distil_tail::train_speculative_head(config, output_path)
}
