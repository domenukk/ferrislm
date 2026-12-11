//! Tiny checkpoint model and matrix abstractions (`L74.B.1`, `L74.B.2`, `L74.I.2`, `L74.D.3`).

use std::path::{Path, PathBuf};

use flm_common::{DType, Shape};
use flm_safetensors::{
    AtomicFileSafeTensorsWriter, DeclaredTensor, FILE_MODEL_SAFETENSORS, FILE_SAFETENSORS_INDEX,
    SafeTensors, WriterProvenance,
};

use crate::{
    affine8::{dequant_affine8_row, qmv_affine8},
    calibration::CalibrationTapTable,
    convert::f32_to_bf16_bits,
    dequant::dequant_affine_row,
    error::QuantError,
    format::{
        BYTES_PER_U32, GROUP_SIZE, NIBBLES_PER_U32, num_groups, packed_affine8_row_words,
        packed_row_words, unpack_u32_nibbles,
    },
    iq4_nl::{BLOCK_IQ4_NL_BYTES, BlockIQ4_NL, dequantize_row_iq4_nl},
    k_quants::{BLOCK_Q4_K_BYTES, BlockQ4_K, QK_K, dequantize_row_q4_k},
    matmul::{QuantizedMatrix, QuantizedShape, qmv_generic},
    pipeline::{
        META_TENSOR_IN_FEATURES_PREFIX, META_TENSOR_SCHEME_PREFIX,
        couplings::{PrerouterSpeculationPolicy, inspect_prerouter_speculation_policy},
        decode_row_block_to_f32, strip_weight_suffix,
    },
    q8_act::{
        CpuQuantWeights, Q8_BLOCK_ELEMS, decode_iq4_nl_blocks_from_bytes,
        decode_q4_k_blocks_from_bytes, qmv_cpu,
    },
};

/// `RMSNorm` epsilon used by the tiny checkpoint CPU reference forward pass.
const RMSNORM_EPS: f32 = 1e-5;

/// Vocabulary row threshold above which `load_2d` caps `out_features` to [`MAX_TEACHER_VOCAB_ROWS`].
const TEACHER_VOCAB_CAP_THRESHOLD: usize = 4096;

/// Maximum vocabulary rows decoded when `out_features > TEACHER_VOCAB_CAP_THRESHOLD`.
const MAX_TEACHER_VOCAB_ROWS: usize = 1024;

/// Candidate tensor names for the embedding lookup matrix across model architectures.
const EMBED_TOKENS_NAMES: &[&str] = &[
    "model.embed_tokens.weight",
    "model.word_embeddings.weight",
    "language_model.model.embed_tokens.weight",
];

/// Candidate tensor names for Layer 0 input `RMSNorm`.
const INPUT_LAYERNORM_NAMES: &[&str] = &[
    "model.layers.0.input_layernorm.weight",
    "language_model.model.layers.0.input_layernorm.weight",
];

/// Candidate tensor names for Layer 0 attention projection.
const ATTN_PROJ_NAMES: &[&str] = &[
    "model.layers.0.self_attn.q_proj.weight",
    "model.layers.0.attention.q_proj.weight",
    "language_model.model.layers.0.self_attn.q_proj.weight",
    "language_model.model.layers.0.linear_attn.out_proj.weight",
    "language_model.model.layers.0.linear_attn.in_proj_z.weight",
];

/// Candidate tensor names for Layer 0 post-attention `RMSNorm`.
const POST_ATTN_LAYERNORM_NAMES: &[&str] = &[
    "model.layers.0.post_attention_layernorm.weight",
    "language_model.model.layers.0.post_attention_layernorm.weight",
];

/// Candidate tensor names for Layer 0 MLP gate projection.
const GATE_PROJ_NAMES: &[&str] = &[
    "model.layers.0.mlp.gate_proj.weight",
    "language_model.model.layers.0.mlp.gate_proj.weight",
    "language_model.model.layers.0.mlp.shared_expert.gate_proj.weight",
    "model.layers.0.mlp.shared_experts.gate_proj.weight",
];

/// Candidate tensor names for Layer 0 MLP up projection.
const UP_PROJ_NAMES: &[&str] = &[
    "model.layers.0.mlp.up_proj.weight",
    "language_model.model.layers.0.mlp.up_proj.weight",
    "language_model.model.layers.0.mlp.shared_expert.up_proj.weight",
    "model.layers.0.mlp.shared_experts.up_proj.weight",
];

/// Candidate tensor names for Layer 0 MLP down projection.
const DOWN_PROJ_NAMES: &[&str] = &[
    "model.layers.0.mlp.down_proj.weight",
    "language_model.model.layers.0.mlp.down_proj.weight",
    "language_model.model.layers.0.mlp.shared_expert.down_proj.weight",
    "model.layers.0.mlp.shared_experts.down_proj.weight",
];

/// Candidate tensor names for the final output `RMSNorm`.
const FINAL_NORM_NAMES: &[&str] = &["model.norm.weight", "language_model.model.norm.weight"];

/// Candidate tensor names for the output vocabulary projection (`lm_head`).
const LM_HEAD_NAMES: &[&str] = &["lm_head.weight", "language_model.lm_head.weight"];

/// Packed words, scales, and biases of one grouped-affine row.
type GroupedRowParts<'a> = (&'a [u32], &'a [f32], &'a [f32]);

/// Loaded tensor representation for [`TinyCheckpointModel`] (`L74.B.1`, `L74.B.2`, `L137.B.1`).
///
/// Supports `Plain`, `Affine4`, `Gptq4`, `Awq4`, `Affine8`, `Q4K`, and `Iq4Nl` tensors.
#[derive(Debug, Clone)]
pub enum LoadedMatrix {
    /// Dense `f32` matrix `[out_features, in_features]`.
    Plain {
        /// Row-major `f32` weights.
        weights: Vec<f32>,
        /// Output rows.
        out_features: usize,
        /// Input columns.
        in_features: usize,
    },
    /// 4-bit affine quantized matrix (`WeightScheme::Affine4` / `Awq4` / `Gptq4`).
    Affine4 {
        /// Packed 4-bit words.
        w_q: Vec<u32>,
        /// Group scales.
        scales: Vec<f32>,
        /// Group biases.
        biases: Vec<f32>,
        /// Output rows.
        out_features: usize,
        /// Input columns.
        in_features: usize,
    },
    /// 4-bit GPTQ matrix with explicit `g_idx` permutation (`QuantScheme::Gptq4 { act_order: true }`).
    Gptq4 {
        /// Packed 4-bit words.
        w_q: Vec<u32>,
        /// Group scales.
        scales: Vec<f32>,
        /// Group biases.
        biases: Vec<f32>,
        /// Group index per input column (`[in_features]`).
        g_idx: Vec<u32>,
        /// Output rows.
        out_features: usize,
        /// Input columns.
        in_features: usize,
    },
    /// 8-bit affine quantized matrix (`WeightScheme::Affine8`).
    Affine8 {
        /// Packed 8-bit words.
        w_q: Vec<u32>,
        /// Group scales.
        scales: Vec<f32>,
        /// Group biases.
        biases: Vec<f32>,
        /// Output rows.
        out_features: usize,
        /// Input columns.
        in_features: usize,
    },
    /// 4-bit K-quant hierarchical super-block matrix (`WeightScheme::Q4K`, `L137.B.1`).
    Q4K {
        /// Packed 256-element `Q4_K` super-blocks (`out_features * padded_in_features / 256`).
        blocks: Vec<BlockQ4_K>,
        /// Output rows.
        out_features: usize,
        /// Logical input columns (`<= padded_in_features`).
        in_features: usize,
    },
    /// 4-bit non-linear codebook matrix (`WeightScheme::Iq4Nl`, `L137.B.1`).
    Iq4Nl {
        /// Packed 32-element `IQ4_NL` blocks (`out_features * padded_in_features / 32`).
        blocks: Vec<BlockIQ4_NL>,
        /// Output rows.
        out_features: usize,
        /// Logical input columns (`<= padded_in_features`).
        in_features: usize,
    },
}

impl LoadedMatrix {
    /// Return `(out_features, in_features)`.
    #[must_use]
    pub const fn dimensions(&self) -> (usize, usize) {
        match self {
            Self::Plain {
                out_features,
                in_features,
                ..
            }
            | Self::Affine4 {
                out_features,
                in_features,
                ..
            }
            | Self::Gptq4 {
                out_features,
                in_features,
                ..
            }
            | Self::Affine8 {
                out_features,
                in_features,
                ..
            }
            | Self::Q4K {
                out_features,
                in_features,
                ..
            }
            | Self::Iq4Nl {
                out_features,
                in_features,
                ..
            } => (*out_features, *in_features),
        }
    }

    /// Execute matrix-vector product `out = M * x` using the canonical `Plain`, `Affine4`, `Affine8`, `Q4K`, or `Iq4Nl` CPU reference kernel.
    ///
    /// # Errors
    /// Returns [`QuantError`] if dimensions mismatch.
    pub fn forward_vec(&self, x: &[f32], out: &mut [f32]) -> Result<(), QuantError> {
        match self {
            Self::Plain {
                weights,
                out_features,
                in_features,
            } => {
                let rows = weights.chunks_exact(*in_features).take(*out_features);
                for (row, out_val) in rows.zip(out.iter_mut()) {
                    *out_val = row.iter().zip(x).map(|(&w, &xv)| w * xv).sum();
                }
                Ok(())
            }
            Self::Affine4 {
                w_q,
                scales,
                biases,
                out_features,
                in_features,
            } => {
                let mat = QuantizedMatrix {
                    w_q,
                    scales,
                    biases,
                    shape: QuantizedShape {
                        out_features: *out_features,
                        in_features: *in_features,
                        group_size: GROUP_SIZE,
                    },
                };
                qmv_generic(x, &mat, None, out).map_err(QuantError::from)
            }
            Self::Gptq4 {
                w_q,
                scales,
                biases,
                g_idx,
                out_features,
                in_features,
            } => {
                let layout = GroupedRowLayout::gptq4(*in_features)?;
                let mut deq_row = vec![0.0_f32; *in_features];
                for (r, out_val) in out.iter_mut().enumerate().take(*out_features) {
                    let (w_row, s_row, b_row) = layout.row_parts(w_q, scales, biases, r)?;
                    dequant_gptq4_row(w_row, s_row, b_row, g_idx, &mut deq_row)?;
                    *out_val = deq_row.iter().zip(x).map(|(&w, &xv)| w * xv).sum();
                }
                Ok(())
            }
            Self::Affine8 {
                w_q,
                scales,
                biases,
                out_features,
                in_features,
            } => qmv_affine8(
                w_q,
                scales,
                biases,
                x,
                QuantizedShape::new(*out_features, *in_features, GROUP_SIZE),
                out,
            )
            .map_err(QuantError::from),
            Self::Q4K {
                blocks,
                out_features,
                in_features,
            } => {
                let padded_in = in_features.next_multiple_of(QK_K);
                let view = CpuQuantWeights::Q4K {
                    blocks,
                    out_features: *out_features,
                    in_features: padded_in,
                };
                forward_vec_cpu_quant(&view, x, *in_features, padded_in, out)
            }
            Self::Iq4Nl {
                blocks,
                out_features,
                in_features,
            } => {
                let padded_in = in_features.next_multiple_of(Q8_BLOCK_ELEMS);
                let view = CpuQuantWeights::Iq4Nl {
                    blocks,
                    out_features: *out_features,
                    in_features: padded_in,
                };
                forward_vec_cpu_quant(&view, x, *in_features, padded_in, out)
            }
        }
    }

    /// Extract or dequantize a single row `row_idx` into `out_row` (used for token embedding lookup and row-wise adapter merge).
    ///
    /// # Errors
    /// Returns [`QuantError`] if `row_idx` is out of bounds.
    pub fn lookup_row(&self, row_idx: usize, out_row: &mut [f32]) -> Result<(), QuantError> {
        match self {
            Self::Plain {
                weights,
                in_features,
                ..
            } => {
                let row = row_slice(weights, row_idx, *in_features, "Plain weights")?;
                out_row.copy_from_slice(row);
                Ok(())
            }
            Self::Affine4 {
                w_q,
                scales,
                biases,
                in_features,
                ..
            } => {
                let layout = GroupedRowLayout::affine4(*in_features)?;
                let (w_row, s_row, b_row) = layout.row_parts(w_q, scales, biases, row_idx)?;
                dequant_affine_row(w_row, s_row, b_row, *in_features, GROUP_SIZE, out_row);
                Ok(())
            }
            Self::Gptq4 {
                w_q,
                scales,
                biases,
                g_idx,
                in_features,
                ..
            } => {
                let layout = GroupedRowLayout::gptq4(*in_features)?;
                let (w_row, s_row, b_row) = layout.row_parts(w_q, scales, biases, row_idx)?;
                dequant_gptq4_row(w_row, s_row, b_row, g_idx, out_row)
            }
            Self::Affine8 {
                w_q,
                scales,
                biases,
                in_features,
                ..
            } => {
                let layout = GroupedRowLayout::affine8(*in_features)?;
                let (w_row, s_row, b_row) = layout.row_parts(w_q, scales, biases, row_idx)?;
                dequant_affine8_row(w_row, s_row, b_row, GROUP_SIZE, out_row)
                    .map_err(QuantError::from)
            }
            Self::Q4K {
                blocks,
                in_features,
                ..
            } => {
                let blocks_per_row = in_features.div_ceil(QK_K);
                let row_blocks = row_slice(blocks, row_idx, blocks_per_row, "Q4_K blocks")?;
                let mut deq_padded = vec![0.0_f32; blocks_per_row * QK_K];
                dequantize_row_q4_k(row_blocks, &mut deq_padded);
                if let Some(src) = deq_padded.get(..*in_features) {
                    out_row.copy_from_slice(src);
                }
                Ok(())
            }
            Self::Iq4Nl {
                blocks,
                in_features,
                ..
            } => {
                let blocks_per_row = in_features.div_ceil(Q8_BLOCK_ELEMS);
                let row_blocks = row_slice(blocks, row_idx, blocks_per_row, "IQ4_NL blocks")?;
                let mut deq_padded = vec![0.0_f32; blocks_per_row * Q8_BLOCK_ELEMS];
                dequantize_row_iq4_nl(row_blocks, &mut deq_padded);
                if let Some(src) = deq_padded.get(..*in_features) {
                    out_row.copy_from_slice(src);
                }
                Ok(())
            }
        }
    }

    /// Dequantize the entire matrix `[out_features, in_features]` to row-major `f32`.
    ///
    /// # Errors
    /// Returns [`QuantError`] if dequantization fails.
    pub fn dequantize_to_f32_vec(&self) -> Result<Vec<f32>, QuantError> {
        let (out_f, in_f) = self.dimensions();
        let mut out = vec![0.0_f32; out_f * in_f];
        for (r, out_row) in out.chunks_exact_mut(in_f).enumerate() {
            self.lookup_row(r, out_row)?;
        }
        Ok(out)
    }
}

fn forward_vec_cpu_quant(
    view: &CpuQuantWeights<'_>,
    x: &[f32],
    in_features: usize,
    padded_in: usize,
    out: &mut [f32],
) -> Result<(), QuantError> {
    if x.len() == padded_in {
        qmv_cpu(view, x, out).map_err(QuantError::from)
    } else {
        let mut padded_x = vec![0.0_f32; padded_in];
        let copy_len = x.len().min(in_features);
        if let (Some(dst), Some(src)) = (padded_x.get_mut(..copy_len), x.get(..copy_len)) {
            dst.copy_from_slice(src);
        }
        qmv_cpu(view, &padded_x, out).map_err(QuantError::from)
    }
}

/// Canonical tiny HF-style model loaded from a safetensors checkpoint (`L74.B.1`, `L74.B.2`, `L74.I.2`).
///
/// Supports both `Plain` (`BF16`/`F32`) and quantized (`Affine4`/`Affine8`) checkpoints.
#[derive(Debug, Clone)]
pub struct TinyCheckpointModel {
    /// Vocabulary size (`out_features` of `lm_head`).
    pub vocab_size: usize,
    /// Hidden size (`in_features` of projections).
    pub hidden_size: usize,
    /// MLP intermediate size.
    pub intermediate_size: usize,
    /// Token embeddings (`model.embed_tokens.weight`).
    pub embed_tokens: LoadedMatrix,
    /// Layer 0 input norm (`model.layers.0.input_layernorm.weight`).
    pub input_layernorm: Vec<f32>,
    /// Layer 0 attention projection (`model.layers.0.self_attn.q_proj.weight`).
    pub attn_proj: LoadedMatrix,
    /// Layer 0 post-attention norm (`model.layers.0.post_attention_layernorm.weight`).
    pub post_attention_layernorm: Vec<f32>,
    /// Layer 0 MLP gate projection (`model.layers.0.mlp.gate_proj.weight`).
    pub gate_proj: LoadedMatrix,
    /// Layer 0 MLP up projection (`model.layers.0.mlp.up_proj.weight`).
    pub up_proj: LoadedMatrix,
    /// Layer 0 MLP down projection (`model.layers.0.mlp.down_proj.weight`).
    pub down_proj: LoadedMatrix,
    /// Final norm (`model.norm.weight`).
    pub final_norm: Vec<f32>,
    /// Output vocabulary projection (`lm_head.weight`).
    pub lm_head: LoadedMatrix,
    /// Speculative prerouter policy resolved from checkpoint metadata (`L74.I.2`).
    pub prerouter_policy: PrerouterSpeculationPolicy,
}

/// Per-row word and group counts of a grouped 4-bit / 8-bit matrix with `GROUP_SIZE` groups.
#[derive(Debug, Clone, Copy)]
struct GroupedRowLayout {
    words_per_row: usize,
    groups_per_row: usize,
}

impl GroupedRowLayout {
    fn affine4(in_features: usize) -> Result<Self, QuantError> {
        Ok(Self {
            words_per_row: packed_row_words(in_features),
            groups_per_row: num_groups(in_features, GROUP_SIZE)?,
        })
    }

    fn gptq4(in_features: usize) -> Result<Self, QuantError> {
        Self::affine4(in_features)
    }

    fn affine8(in_features: usize) -> Result<Self, QuantError> {
        Ok(Self {
            words_per_row: packed_affine8_row_words(in_features),
            groups_per_row: num_groups(in_features, GROUP_SIZE)?,
        })
    }

    /// Borrow the packed words, scales, and biases of row `row_idx`.
    fn row_parts<'a>(
        self,
        w_q: &'a [u32],
        scales: &'a [f32],
        biases: &'a [f32],
        row_idx: usize,
    ) -> Result<GroupedRowParts<'a>, QuantError> {
        Ok((
            row_slice(w_q, row_idx, self.words_per_row, "packed weights")?,
            row_slice(scales, row_idx, self.groups_per_row, "scales")?,
            row_slice(biases, row_idx, self.groups_per_row, "biases")?,
        ))
    }
}

/// Borrow row `row_idx` of a row-major slice with `row_len` elements per row.
fn row_slice<'a, T>(
    data: &'a [T],
    row_idx: usize,
    row_len: usize,
    what: &str,
) -> Result<&'a [T], QuantError> {
    let start = row_idx.saturating_mul(row_len);
    data.get(start..start.saturating_add(row_len))
        .ok_or_else(|| {
            QuantError::SliceBounds(format!(
                "{what}: row {row_idx} (len {row_len}) exceeds slice length {}",
                data.len()
            ))
        })
}

/// Dequantize one GPTQ (`act_order`) row: column `c` uses group `g_idx[c]` (clamped to the last group).
fn dequant_gptq4_row(
    w_row: &[u32],
    s_row: &[f32],
    b_row: &[f32],
    g_idx: &[u32],
    out_row: &mut [f32],
) -> Result<(), QuantError> {
    let last_group = s_row.len().saturating_sub(1);
    let words = w_row
        .iter()
        .zip(out_row.chunks_mut(NIBBLES_PER_U32))
        .zip(g_idx.chunks(NIBBLES_PER_U32));
    for ((&word, out_chunk), g_chunk) in words {
        let nibbles = unpack_u32_nibbles(word);
        for ((out_val, &nib), &g_raw) in out_chunk.iter_mut().zip(&nibbles).zip(g_chunk) {
            let g = usize::try_from(g_raw)
                .map_err(|err| QuantError::CastError(format!("g_idx {g_raw}: {err}")))?
                .min(last_group);
            let (scale, bias) = s_row.get(g).zip(b_row.get(g)).ok_or_else(|| {
                QuantError::SliceBounds(format!(
                    "GPTQ group {g} exceeds {} scale/bias groups",
                    s_row.len()
                ))
            })?;
            *out_val = scale * f32::from(nib) + bias;
        }
    }
    Ok(())
}

/// Reinterpret little-endian bytes as `u32` words (a trailing partial word is reported as an error).
fn bytes_to_u32_vec(bytes: &[u8]) -> Result<Vec<u32>, QuantError> {
    let (words, rem) = bytes.as_chunks::<BYTES_PER_U32>();
    if !rem.is_empty() {
        return Err(QuantError::CastError(format!(
            "u32 tensor byte length {} is not a multiple of {BYTES_PER_U32}",
            bytes.len()
        )));
    }
    Ok(words.iter().map(|word| u32::from_le_bytes(*word)).collect())
}

/// RMS-normalise `x` by `weight` into `out` (`x`, `weight`, and `out` share the hidden size).
fn rmsnorm_vec(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) -> Result<(), QuantError> {
    let len = u16::try_from(x.len()).map_err(|err| {
        QuantError::CastError(format!(
            "rmsnorm hidden size {} exceeds u16::MAX: {err}",
            x.len()
        ))
    })?;
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / f32::from(len);
    let inv_rms = 1.0 / (mean_sq + eps).sqrt();
    for ((dst, &v), &w) in out.iter_mut().zip(x).zip(weight) {
        *dst = v * inv_rms * w;
    }
    Ok(())
}

/// Deterministic 1-D (norm) fixture element `i` of [`TinyCheckpointModel::write_tiny_bf16_fixture`].
// NOLINT: the fixture element index is a bounded position (< hidden size) inside a frozen deterministic formula
#[expect(
    clippy::cast_precision_loss,
    reason = "fixture element index is bounded by the hidden size and the formula's bytes are a frozen test contract"
)]
fn fixture_norm_value(i: usize) -> f32 {
    1.0 + (((i as f32) * 0.11).sin() * 0.05)
}

/// Deterministic 2-D (matrix) fixture element of [`TinyCheckpointModel::write_tiny_bf16_fixture`].
///
/// The `u64 -> f32` phase rounding is part of the fixture definition: five test suites across
/// four crates consume these exact bytes, so the formula must stay bit-identical.
// NOLINT: the u64 -> f32 phase rounding is the frozen fixture definition consumed bit-for-bit by cross-crate tests
#[expect(
    clippy::cast_precision_loss,
    reason = "u64 -> f32 phase rounding is the frozen fixture definition consumed bit-for-bit by cross-crate tests"
)]
fn fixture_matrix_value(seed: u64, tensor_idx: usize, i: usize, scale: f32) -> f32 {
    let offset = (tensor_idx * 997 + i * 31) as u64;
    let phase = (seed.wrapping_add(offset)) as f32;
    (phase * 0.0173).sin() * scale
}

/// Resolve a safetensors checkpoint file or sharded directory to a concrete entry path.
fn resolve_safetensors_checkpoint_path(path: &Path) -> PathBuf {
    if path.is_dir() {
        let single = path.join(FILE_MODEL_SAFETENSORS);
        let index = path.join(FILE_SAFETENSORS_INDEX);
        if !single.exists() && index.exists() {
            index
        } else {
            single
        }
    } else {
        path.to_path_buf()
    }
}

/// Load a 1-D tensor by name and decode it to `f32`.
fn load_1d_tensor(st: &SafeTensors, name: &str) -> Result<Vec<f32>, QuantError> {
    let desc = st
        .header()
        .tensors
        .get(name)
        .ok_or_else(|| QuantError::MissingPart(name.to_owned()))?;
    let raw = st
        .tensor_bytes(name)
        .map_err(|e| QuantError::Io(e.to_string()))?;
    let numel = desc
        .shape
        .numel()
        .map_err(|e| QuantError::Io(e.to_string()))?;
    decode_row_block_to_f32(&raw, desc.dtype, 0, 1, numel)
}

/// Load the first matching 1-D tensor from `names`.
fn load_1d_any_tensor(st: &SafeTensors, names: &[&str]) -> Result<Vec<f32>, QuantError> {
    for &name in names {
        if st.header().tensors.contains_key(name) {
            return load_1d_tensor(st, name);
        }
    }
    Err(QuantError::MissingPart(names.join(" | ")))
}

/// Load a 2-D matrix tensor (`Plain`, `Affine4`, `Gptq4`, or `Affine8`), optionally capping
/// vocabulary matrices with `out_f > TEACHER_VOCAB_CAP_THRESHOLD` to `MAX_TEACHER_VOCAB_ROWS` rows
/// at the byte-slice level prior to decoding.
fn load_2d_tensor(
    st: &SafeTensors,
    name: &str,
    cap_vocab_rows: bool,
) -> Result<(LoadedMatrix, usize, usize), QuantError> {
    let desc = st
        .header()
        .tensors
        .get(name)
        .ok_or_else(|| QuantError::MissingPart(name.to_owned()))?;
    let raw = st
        .tensor_bytes(name)
        .map_err(|e| QuantError::Io(e.to_string()))?;
    let &[out_f, packed_cols, ..] = desc.shape.as_slice() else {
        return Err(QuantError::DimensionMismatch(format!(
            "{name}: expected a 2-D matrix, got shape {:?}",
            desc.shape.as_slice()
        )));
    };
    let effective_out_f = if cap_vocab_rows && out_f > TEACHER_VOCAB_CAP_THRESHOLD {
        out_f.min(MAX_TEACHER_VOCAB_ROWS)
    } else {
        out_f
    };
    let elem_bytes = desc.dtype.size_bytes();
    let raw_prefix_bytes = effective_out_f
        .saturating_mul(packed_cols)
        .saturating_mul(elem_bytes);
    let raw_slice = raw.get(..raw_prefix_bytes).ok_or_else(|| {
        QuantError::SliceBounds(format!(
            "{name}: prefix bytes {raw_prefix_bytes} exceed payload length {}",
            raw.len()
        ))
    })?;

    if desc.dtype == DType::U32
        && let Some(loaded) =
            load_u32_grouped_2d_tensor(st, name, raw_slice, effective_out_f, packed_cols)?
    {
        return Ok(loaded);
    }
    if desc.dtype == DType::U8 {
        return load_u8_block_2d_tensor(st, name, raw_slice, effective_out_f, packed_cols);
    }
    let in_f = packed_cols;
    let weights = decode_row_block_to_f32(raw_slice, desc.dtype, 0, effective_out_f, in_f)?;
    Ok((
        LoadedMatrix::Plain {
            weights,
            out_features: effective_out_f,
            in_features: in_f,
        },
        effective_out_f,
        in_f,
    ))
}

fn load_u32_grouped_2d_tensor(
    st: &SafeTensors,
    name: &str,
    raw_slice: &[u8],
    effective_out_f: usize,
    packed_cols: usize,
) -> Result<Option<(LoadedMatrix, usize, usize)>, QuantError> {
    let stem = strip_weight_suffix(name);
    let scales_name = format!("{stem}.scales");
    let biases_name = format!("{stem}.biases");
    let g_idx_name = format!("{stem}.g_idx");
    let Some(s_desc) = st.header().tensors.get(&scales_name) else {
        return Ok(None);
    };
    let &[_, groups_per_row, ..] = s_desc.shape.as_slice() else {
        return Err(QuantError::DimensionMismatch(format!(
            "{scales_name}: expected a 2-D scales matrix, got shape {:?}",
            s_desc.shape.as_slice()
        )));
    };
    let s_elem_bytes = s_desc.dtype.size_bytes();
    let sb_prefix_numel = effective_out_f.saturating_mul(groups_per_row);
    let sb_prefix_bytes = sb_prefix_numel.saturating_mul(s_elem_bytes);
    let s_raw = st
        .tensor_bytes(&scales_name)
        .map_err(|e| QuantError::Io(e.to_string()))?;
    let b_raw = st
        .tensor_bytes(&biases_name)
        .map_err(|e| QuantError::Io(e.to_string()))?;
    let s_slice = s_raw.get(..sb_prefix_bytes).ok_or_else(|| {
        QuantError::SliceBounds(format!(
            "{scales_name}: prefix bytes {sb_prefix_bytes} exceed payload length {}",
            s_raw.len()
        ))
    })?;
    let b_slice = b_raw.get(..sb_prefix_bytes).ok_or_else(|| {
        QuantError::SliceBounds(format!(
            "{biases_name}: prefix bytes {sb_prefix_bytes} exceed payload length {}",
            b_raw.len()
        ))
    })?;
    let scales = decode_row_block_to_f32(s_slice, s_desc.dtype, 0, 1, sb_prefix_numel)?;
    let biases = decode_row_block_to_f32(b_slice, s_desc.dtype, 0, 1, sb_prefix_numel)?;
    let w_q = bytes_to_u32_vec(raw_slice)?;
    let in_f = groups_per_row * GROUP_SIZE;
    let matrix = if packed_cols * BYTES_PER_U32 == in_f {
        LoadedMatrix::Affine8 {
            w_q,
            scales,
            biases,
            out_features: effective_out_f,
            in_features: in_f,
        }
    } else if st.header().tensors.contains_key(&g_idx_name) {
        let g_raw = st
            .tensor_bytes(&g_idx_name)
            .map_err(|e| QuantError::Io(e.to_string()))?;
        let g_idx = bytes_to_u32_vec(&g_raw)?;
        LoadedMatrix::Gptq4 {
            w_q,
            scales,
            biases,
            g_idx,
            out_features: effective_out_f,
            in_features: in_f,
        }
    } else {
        LoadedMatrix::Affine4 {
            w_q,
            scales,
            biases,
            out_features: effective_out_f,
            in_features: in_f,
        }
    };
    Ok(Some((matrix, effective_out_f, in_f)))
}

fn load_u8_block_2d_tensor(
    st: &SafeTensors,
    name: &str,
    raw_slice: &[u8],
    effective_out_f: usize,
    packed_cols: usize,
) -> Result<(LoadedMatrix, usize, usize), QuantError> {
    let meta = st.metadata();
    let scheme_str = match meta.get(&format!("{META_TENSOR_SCHEME_PREFIX}{name}")) {
        Some(s) => s.as_str(),
        None => "",
    };
    let meta_in_f = match meta.get(&format!("{META_TENSOR_IN_FEATURES_PREFIX}{name}")) {
        Some(s) => match s.parse::<usize>() {
            Ok(val) => Some(val),
            Err(err) => {
                tracing::warn!(error = %err, tensor = name, "Invalid flm.in_features metadata");
                None
            }
        },
        None => None,
    };
    if scheme_str.eq_ignore_ascii_case("Iq4Nl")
        || (scheme_str.is_empty() && packed_cols.is_multiple_of(BLOCK_IQ4_NL_BYTES))
    {
        let blocks = decode_iq4_nl_blocks_from_bytes(raw_slice)?;
        let in_f = match meta_in_f {
            Some(v) => v,
            None => packed_cols.wrapping_div(BLOCK_IQ4_NL_BYTES) * Q8_BLOCK_ELEMS,
        };
        Ok((
            LoadedMatrix::Iq4Nl {
                blocks,
                out_features: effective_out_f,
                in_features: in_f,
            },
            effective_out_f,
            in_f,
        ))
    } else {
        let blocks = decode_q4_k_blocks_from_bytes(raw_slice)?;
        let in_f = match meta_in_f {
            Some(v) => v,
            None => packed_cols.wrapping_div(BLOCK_Q4_K_BYTES) * QK_K,
        };
        Ok((
            LoadedMatrix::Q4K {
                blocks,
                out_features: effective_out_f,
                in_features: in_f,
            },
            effective_out_f,
            in_f,
        ))
    }
}

/// Load the first matching 2-D matrix tensor from `names`.
fn load_2d_any_tensor(
    st: &SafeTensors,
    names: &[&str],
    cap_vocab_rows: bool,
) -> Result<(LoadedMatrix, usize, usize), QuantError> {
    for &name in names {
        if st.header().tensors.contains_key(name) {
            return load_2d_tensor(st, name, cap_vocab_rows);
        }
    }
    Err(QuantError::MissingPart(names.join(" | ")))
}

impl TinyCheckpointModel {
    /// Returns `true` if speculative prerouting is permitted for this checkpoint (`false` if stale or absent, `L74.I.2`).
    #[must_use]
    pub const fn is_prerouter_speculation_enabled(&self) -> bool {
        self.prerouter_policy.speculation_enabled
    }

    /// Write a deterministic `BF16` HF-style safetensors fixture to `path` for testing `flm quantize` and `flm eval` (`L74.B.1` & `L74.B.2`).
    ///
    /// # Errors
    /// Returns [`QuantError`] if writing the safetensors fixture fails.
    pub fn write_tiny_bf16_fixture(
        path: &Path,
        vocab_size: usize,
        hidden_size: usize,
        intermediate_size: usize,
        seed: u64,
    ) -> Result<(), QuantError> {
        let specs: [(&str, Vec<usize>, f32); 9] = [
            (
                "model.embed_tokens.weight",
                vec![vocab_size, hidden_size],
                0.25,
            ),
            (
                "model.layers.0.input_layernorm.weight",
                vec![hidden_size],
                1.0,
            ),
            (
                "model.layers.0.self_attn.q_proj.weight",
                vec![hidden_size, hidden_size],
                0.2,
            ),
            (
                "model.layers.0.post_attention_layernorm.weight",
                vec![hidden_size],
                1.0,
            ),
            (
                "model.layers.0.mlp.gate_proj.weight",
                vec![intermediate_size, hidden_size],
                0.2,
            ),
            (
                "model.layers.0.mlp.up_proj.weight",
                vec![intermediate_size, hidden_size],
                0.2,
            ),
            (
                "model.layers.0.mlp.down_proj.weight",
                vec![hidden_size, intermediate_size],
                0.2,
            ),
            ("model.norm.weight", vec![hidden_size], 1.0),
            ("lm_head.weight", vec![vocab_size, hidden_size], 0.35),
        ];

        let mut declared = Vec::with_capacity(specs.len());
        for (name, shape, _) in &specs {
            let s = Shape::new(shape).map_err(|e| QuantError::Io(e.to_string()))?;
            declared.push(
                DeclaredTensor::new((*name).to_owned(), DType::BF16, s)
                    .map_err(|e| QuantError::Io(e.to_string()))?,
            );
        }
        let prov = WriterProvenance {
            source_digests: vec!["synthetic_fixture".to_owned()],
            source_scheme: "Plain(BF16)".to_owned(),
            target_scheme: "Plain(BF16)".to_owned(),
            group_size: 64,
            estimator: "RoundToNearest".to_owned(),
            calibration_digest: None,
            writer_version: env!("CARGO_PKG_VERSION").to_owned(),
            command_line: "write_tiny_bf16_fixture".to_owned(),
        };
        let mut writer =
            AtomicFileSafeTensorsWriter::create(path, declared, prov.to_metadata_map())
                .map_err(|e| QuantError::Io(e.to_string()))?;

        let mut bf16_words = Vec::new();
        let mut bf16_bytes = Vec::new();
        for (tensor_idx, (name, shape, scale)) in specs.iter().enumerate() {
            let numel: usize = shape.iter().product();
            bf16_words.clear();
            bf16_words.reserve(numel);
            for i in 0..numel {
                let val = if shape.len() == 1 {
                    fixture_norm_value(i)
                } else {
                    fixture_matrix_value(seed, tensor_idx, i, *scale)
                };
                bf16_words.push(f32_to_bf16_bits(val).to_le());
            }
            bf16_bytes.clear();
            bf16_bytes.extend_from_slice(bytemuck::cast_slice::<u16, u8>(&bf16_words));
            writer
                .write_tensor(name, &bf16_bytes)
                .map_err(|e| QuantError::Io(e.to_string()))?;
        }
        writer.finish().map_err(|e| QuantError::Io(e.to_string()))?;
        Ok(())
    }

    /// Load a [`TinyCheckpointModel`] from either a `Plain` (`BF16`/`F32`) or quantized (`Affine4`/`Affine8`) safetensors file.
    ///
    /// # Errors
    /// Returns [`QuantError`] if any required tensor is missing or invalid.
    pub fn load_from_safetensors(path: &Path) -> Result<Self, QuantError> {
        let resolved_path = resolve_safetensors_checkpoint_path(path);
        let st = SafeTensors::open(&resolved_path).map_err(|e| QuantError::Io(e.to_string()))?;
        let prerouter_policy = inspect_prerouter_speculation_policy(&resolved_path)?;

        let (embed_tokens, vocab_size, hidden_size) =
            load_2d_any_tensor(&st, EMBED_TOKENS_NAMES, true)?;
        let input_layernorm = load_1d_any_tensor(&st, INPUT_LAYERNORM_NAMES)?;
        let (attn_proj, _, _) = load_2d_any_tensor(&st, ATTN_PROJ_NAMES, false)?;
        let post_attention_layernorm = load_1d_any_tensor(&st, POST_ATTN_LAYERNORM_NAMES)?;
        let (gate_proj, intermediate_size, _) = load_2d_any_tensor(&st, GATE_PROJ_NAMES, false)?;
        let (up_proj, _, _) = load_2d_any_tensor(&st, UP_PROJ_NAMES, false)?;
        let (down_proj, _, _) = load_2d_any_tensor(&st, DOWN_PROJ_NAMES, false)?;
        let final_norm = load_1d_any_tensor(&st, FINAL_NORM_NAMES)?;
        let (lm_head, _, _) = match load_2d_any_tensor(&st, LM_HEAD_NAMES, true) {
            Ok(loaded) => loaded,
            Err(QuantError::MissingPart(_missing)) => {
                (embed_tokens.clone(), vocab_size, hidden_size)
            }
            Err(other) => return Err(other),
        };

        Ok(Self {
            vocab_size,
            hidden_size,
            intermediate_size,
            embed_tokens,
            input_layernorm,
            attn_proj,
            post_attention_layernorm,
            gate_proj,
            up_proj,
            down_proj,
            final_norm,
            lm_head,
            prerouter_policy,
        })
    }

    /// Execute a single-token forward pass while optionally firing installed [`CalibrationTapTable`] taps (`L74.B.3`).
    ///
    /// Returns the total number of kernel dispatches executed (`12` when `taps` is `None` or empty,
    /// proving `0` extra dispatches on the decode path without calibration taps).
    ///
    /// # Errors
    /// Returns [`QuantError`] if matrix dimensions or tap shapes mismatch.
    pub fn forward_token_with_taps(
        &self,
        token_id: u32,
        mut taps: Option<&mut CalibrationTapTable>,
        out_logits: &mut [f32],
    ) -> Result<usize, QuantError> {
        let h = self.hidden_size;
        let inter = self.intermediate_size;
        let tok = (token_id as usize) % self.vocab_size;
        let mut dispatches = 0_usize;

        let mut x = vec![0.0_f32; h];
        self.embed_tokens.lookup_row(tok, &mut x)?;
        dispatches += 1;

        let mut x_norm1 = vec![0.0_f32; h];
        rmsnorm_vec(&x, &self.input_layernorm, RMSNORM_EPS, &mut x_norm1)?;
        dispatches += 1;

        if let Some(ref mut tap_table) = taps {
            dispatches += tap_table.record_stage_activation("input_norm", &x_norm1)?;
        }

        let (attn_out_f, attn_in_f) = self.attn_proj.dimensions();
        let mut attn_raw = vec![0.0_f32; attn_out_f];
        if attn_in_f == h {
            self.attn_proj.forward_vec(&x_norm1, &mut attn_raw)?;
        } else {
            let attn_in: Vec<f32> = x_norm1.iter().copied().cycle().take(attn_in_f).collect();
            self.attn_proj.forward_vec(&attn_in, &mut attn_raw)?;
        }
        let mut attn_out = vec![0.0_f32; h];
        if attn_out_f == h {
            attn_out.copy_from_slice(&attn_raw);
        } else {
            for chunk in attn_raw.chunks(h) {
                for (dst, &val) in attn_out.iter_mut().zip(chunk) {
                    *dst += val;
                }
            }
        }
        dispatches += 1;

        let h_mid: Vec<f32> = x.iter().zip(&attn_out).map(|(&a, &b)| a + b).collect();
        dispatches += 1;

        let mut x_norm2 = vec![0.0_f32; h];
        rmsnorm_vec(
            &h_mid,
            &self.post_attention_layernorm,
            RMSNORM_EPS,
            &mut x_norm2,
        )?;
        dispatches += 1;

        if let Some(ref mut tap_table) = taps {
            dispatches += tap_table.record_stage_activation("post_attn_norm", &x_norm2)?;
        }

        let mut gate = vec![0.0_f32; inter];
        let mut up = vec![0.0_f32; inter];
        self.gate_proj.forward_vec(&x_norm2, &mut gate)?;
        dispatches += 1;
        self.up_proj.forward_vec(&x_norm2, &mut up)?;
        dispatches += 1;

        let swiglu: Vec<f32> = gate
            .iter()
            .zip(&up)
            .map(|(&g, &u)| {
                let silu = g / (1.0 + (-g).exp());
                silu * u
            })
            .collect();
        dispatches += 1;

        if let Some(ref mut tap_table) = taps {
            dispatches += tap_table.record_stage_activation("mlp_swiglu", &swiglu)?;
        }

        let mut mlp_out = vec![0.0_f32; h];
        self.down_proj.forward_vec(&swiglu, &mut mlp_out)?;
        dispatches += 1;

        let h_final_in: Vec<f32> = h_mid.iter().zip(&mlp_out).map(|(&a, &b)| a + b).collect();
        dispatches += 1;

        let mut h_final = vec![0.0_f32; h];
        rmsnorm_vec(&h_final_in, &self.final_norm, RMSNORM_EPS, &mut h_final)?;
        dispatches += 1;

        if let Some(ref mut tap_table) = taps {
            dispatches += tap_table.record_stage_activation("final_norm", &h_final)?;
        }

        self.lm_head.forward_vec(&h_final, out_logits)?;
        dispatches += 1;
        Ok(dispatches)
    }

    /// Compute next-token logits (`[vocab_size]`) for `token_id`.
    ///
    /// # Errors
    /// Returns [`QuantError`] if matrix dimensions fail validation.
    pub fn forward_token_logits(
        &self,
        token_id: u32,
        out_logits: &mut [f32],
    ) -> Result<(), QuantError> {
        let _dispatches = self.forward_token_with_taps(token_id, None, out_logits)?;
        Ok(())
    }

    /// Generate `num_tokens` greedy argmax token IDs starting from `prompt_token`.
    ///
    /// # Errors
    /// Propagates any error from [`Self::forward_token_logits`] or a token id that does not fit in `u32`.
    pub fn greedy_generate(
        &self,
        prompt_token: u32,
        num_tokens: usize,
    ) -> Result<Vec<u32>, QuantError> {
        let mut generated = Vec::with_capacity(num_tokens);
        let mut current = prompt_token;
        let mut logits = vec![0.0_f32; self.vocab_size];
        for _ in 0..num_tokens {
            self.forward_token_logits(current, &mut logits)?;
            let mut best_idx = 0_usize;
            let mut best_val = f32::NEG_INFINITY;
            for (idx, &val) in logits.iter().enumerate() {
                if val > best_val {
                    best_val = val;
                    best_idx = idx;
                }
            }
            current = u32::try_from(best_idx).map_err(|err| {
                QuantError::CastError(format!("greedy token index {best_idx}: {err}"))
            })?;
            generated.push(current);
        }
        Ok(generated)
    }
}
