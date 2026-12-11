//! Dynamic checkpoint topology probing, strict multi-layer `SafeTensors` loading (zero modulo
//! wrapping), and `HuggingFace` multi-layer student export for `flm distil` (`L179.D`).

use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

use flm_common::{DType, Shape, resource_plan::ArchiveHeaderSummary};
use flm_safetensors::{AtomicFileSafeTensorsWriter, DeclaredTensor, SafeTensors, WriterProvenance};
use serde::Deserialize;

use crate::{
    distil::TrainableLinear,
    finetune::JobError,
    optim::{
        AdamWConfig, AdamWOptimizer, DEFAULT_MAX_GRAD_NORM, JobSeededRng,
        clip_gradients_by_global_norm,
    },
    pretrain::model::resolve_pretrain_heads,
    student::{
        HF_CONFIG_JSON_FILENAME, STUDENT_SAFETENSORS_FILENAME, StudentHfConfig, StudentInitScheme,
    },
};

pub(super) const DISTIL_RMS_EPS: f32 = 1.0e-5;
pub(super) const DEFAULT_SCRATCH_STUDENT_LAYERS: usize = 2;
const FALLBACK_PLAN_VOCAB: usize = 64;
const FALLBACK_PLAN_HIDDEN: usize = 64;
const DEFAULT_HEADER_ALIGN_BYTES: u64 = 4096;
const BYTES_PER_F32_U64: u64 = 4;
const F32_BYTE_WIDTH: usize = 4;
const HALF_BYTE_WIDTH: usize = 2;
const PROVENANCE_GROUP_SIZE: u32 = 64;
const LAYER_KEY_PREFIX: &str = "model.layers.";
const KEY_EMBED_TOKENS: &str = "model.embed_tokens.weight";
const KEY_FINAL_NORM: &str = "model.norm.weight";
const KEY_LM_HEAD: &str = "lm_head.weight";
const EXPERT_SUBSTR: &str = ".experts.";

#[derive(Deserialize)]
struct PartialHfConfigJson {
    num_attention_heads: Option<usize>,
}

/// Probed dynamic model geometry and archive byte summary from a checkpoint directory or `.safetensors` file.
#[derive(Debug, Clone)]
pub(super) struct ProbedCheckpointDims {
    pub summary: ArchiveHeaderSummary,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
}

fn resolve_safetensors_file(path: &Path) -> PathBuf {
    if path.is_dir() {
        path.join(STUDENT_SAFETENSORS_FILENAME)
    } else {
        path.to_path_buf()
    }
}

fn read_optional_num_heads(st_file: &Path) -> Option<usize> {
    let cfg_path = st_file.parent()?.join(HF_CONFIG_JSON_FILENAME);
    let raw = match std::fs::read_to_string(&cfg_path) {
        Ok(s) => s,
        Err(err) => {
            tracing::trace!(path = %cfg_path.display(), error = %err, "no config.json alongside checkpoint");
            return None;
        }
    };
    match serde_json::from_str::<PartialHfConfigJson>(&raw) {
        Ok(parsed) => parsed.num_attention_heads.filter(|&n| n > 0),
        Err(err) => {
            tracing::debug!(path = %cfg_path.display(), error = %err, "failed parsing num_attention_heads from config.json");
            None
        }
    }
}

fn parse_layer_index(tensor_name: &str) -> Option<usize> {
    let rest = tensor_name.strip_prefix(LAYER_KEY_PREFIX)?;
    let (digits, _) = rest.split_once('.')?;
    match digits.parse::<usize>() {
        Ok(idx) => Some(idx),
        Err(err) => {
            tracing::trace!(tensor = %tensor_name, error = %err, "non-integer layer prefix");
            None
        }
    }
}

/// Probe a teacher or student checkpoint on disk without hardcoding vocabulary or layer counts.
pub(super) fn probe_checkpoint_dims(ckpt_path: &Path) -> Result<ProbedCheckpointDims, JobError> {
    let resolved = resolve_safetensors_file(ckpt_path);
    let st = SafeTensors::open(&resolved).map_err(|e| {
        JobError::Checkpoint(format!("open checkpoint '{}': {e}", resolved.display()))
    })?;
    let emb_desc = st.header().tensors.get(KEY_EMBED_TOKENS).ok_or_else(|| {
        JobError::Checkpoint(format!(
            "checkpoint '{}' missing required '{KEY_EMBED_TOKENS}'",
            resolved.display()
        ))
    })?;
    let &[vocab_size, hidden_size] = emb_desc.shape.as_slice() else {
        return Err(JobError::Checkpoint(format!(
            "checkpoint '{}' '{KEY_EMBED_TOKENS}' must be 2D, got {:?}",
            resolved.display(),
            emb_desc.shape.as_slice()
        )));
    };
    if vocab_size == 0 || hidden_size == 0 {
        return Err(JobError::Checkpoint(format!(
            "checkpoint '{}' has zero vocab/hidden dimension ({vocab_size}, {hidden_size})",
            resolved.display()
        )));
    }
    let mut layer_indices = BTreeSet::new();
    let mut total_tensor_bytes = 0_u64;
    let mut expert_tensor_bytes = 0_u64;
    let mut largest_tensor_bytes = 0_u64;
    for (name, desc) in &st.header().tensors {
        if let Some(l_idx) = parse_layer_index(name) {
            layer_indices.insert(l_idx);
        }
        let byte_len = (desc.data_offsets.1.saturating_sub(desc.data_offsets.0)) as u64;
        total_tensor_bytes = total_tensor_bytes.saturating_add(byte_len);
        if name.contains(EXPERT_SUBSTR) {
            expert_tensor_bytes = expert_tensor_bytes.saturating_add(byte_len);
        }
        largest_tensor_bytes = largest_tensor_bytes.max(byte_len);
    }
    if layer_indices.is_empty() {
        return Err(JobError::Checkpoint(format!(
            "checkpoint '{}' contains zero 'model.layers.*' transformer layers",
            resolved.display()
        )));
    }
    let num_layers = layer_indices.len();
    for expected in 0..num_layers {
        if !layer_indices.contains(&expected) {
            return Err(JobError::Checkpoint(format!(
                "checkpoint '{}' has non-contiguous layer indices (missing layer {expected} of {num_layers})",
                resolved.display()
            )));
        }
    }
    let gate0_key = "model.layers.0.mlp.gate_proj.weight";
    let intermediate_size = match st.header().tensors.get(gate0_key) {
        Some(desc) => match desc.shape.as_slice() {
            &[inter, in_h] if in_h == hidden_size && inter > 0 => inter,
            other => {
                return Err(JobError::Checkpoint(format!(
                    "checkpoint '{}' '{gate0_key}' shape {other:?} incompatible with hidden_size {hidden_size}",
                    resolved.display()
                )));
            }
        },
        None => hidden_size,
    };
    let default_heads = resolve_pretrain_heads(hidden_size)?;
    let num_heads = read_optional_num_heads(&resolved)
        .filter(|&nh| hidden_size.is_multiple_of(nh) && hidden_size.div_euclid(nh) >= 2)
        .unwrap_or(default_heads);
    let summary = ArchiveHeaderSummary {
        header_bytes: DEFAULT_HEADER_ALIGN_BYTES,
        tensor_count: st.header().tensors.len(),
        total_tensor_bytes,
        non_expert_tensor_bytes: total_tensor_bytes.saturating_sub(expert_tensor_bytes),
        expert_tensor_bytes,
        largest_tensor_bytes,
        largest_row_block_bytes: DEFAULT_HEADER_ALIGN_BYTES,
        inferred_vocab_size: vocab_size,
        inferred_hidden_size: hidden_size,
        inferred_num_layers: num_layers,
    };
    Ok(ProbedCheckpointDims {
        summary,
        vocab_size,
        hidden_size,
        intermediate_size,
        num_layers,
        num_heads,
    })
}

pub(super) fn synthetic_plan_summary(
    corpus_tokens: &[u32],
    requested_hidden: usize,
) -> (ArchiveHeaderSummary, usize, usize, usize) {
    let min_corpus_vocab = corpus_tokens
        .iter()
        .copied()
        .max()
        .map_or(FALLBACK_PLAN_VOCAB, |m| (m as usize).saturating_add(1))
        .max(FALLBACK_PLAN_VOCAB);
    let h = if requested_hidden == 0 {
        FALLBACK_PLAN_HIDDEN
    } else {
        requested_hidden
    };
    let layers = DEFAULT_SCRATCH_STUDENT_LAYERS;
    let params = student_total_param_count(min_corpus_vocab, h, h, layers);
    let summary = ArchiveHeaderSummary {
        header_bytes: DEFAULT_HEADER_ALIGN_BYTES,
        tensor_count: 3 + layers * 9,
        total_tensor_bytes: params * BYTES_PER_F32_U64,
        non_expert_tensor_bytes: params * BYTES_PER_F32_U64,
        expert_tensor_bytes: 0,
        largest_tensor_bytes: ((min_corpus_vocab * h) as u64) * BYTES_PER_F32_U64,
        largest_row_block_bytes: DEFAULT_HEADER_ALIGN_BYTES,
        inferred_vocab_size: min_corpus_vocab,
        inferred_hidden_size: h,
        inferred_num_layers: layers,
    };
    (summary, min_corpus_vocab, h, layers)
}

pub(super) const fn student_total_param_count(
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_layers: usize,
) -> u64 {
    let per_layer =
        2 * hidden_size + 4 * hidden_size * hidden_size + 3 * hidden_size * intermediate_size;
    (2 * vocab_size * hidden_size + hidden_size + num_layers * per_layer) as u64
}

/// Trainable causal transformer layer for multi-layer student distillation (`L179.D`).
#[derive(Debug, Clone)]
pub struct DistilStudentLayer {
    /// Pre-attention `RMSNorm` weight (`[hidden_size]`).
    pub input_layernorm: Vec<f32>,
    /// Gradient buffer for `input_layernorm` (`[hidden_size]`).
    pub grad_input_layernorm: Vec<f32>,
    /// Query projection (`[hidden_size, hidden_size]`).
    pub q_proj: TrainableLinear,
    /// Key projection (`[hidden_size, hidden_size]`).
    pub k_proj: TrainableLinear,
    /// Value projection (`[hidden_size, hidden_size]`).
    pub v_proj: TrainableLinear,
    /// Output projection (`[hidden_size, hidden_size]`).
    pub o_proj: TrainableLinear,
    /// Post-attention `RMSNorm` weight (`[hidden_size]`).
    pub post_attention_layernorm: Vec<f32>,
    /// Gradient buffer for `post_attention_layernorm` (`[hidden_size]`).
    pub grad_post_attention_layernorm: Vec<f32>,
    /// `SwiGLU` gate projection (`[intermediate_size, hidden_size]`).
    pub gate_proj: TrainableLinear,
    /// `SwiGLU` up projection (`[intermediate_size, hidden_size]`).
    pub up_proj: TrainableLinear,
    /// `SwiGLU` down projection (`[hidden_size, intermediate_size]`).
    pub down_proj: TrainableLinear,
}

impl DistilStudentLayer {
    /// Zero all accumulated parameter gradients on this layer.
    pub fn zero_grad(&mut self) {
        self.grad_input_layernorm.fill(0.0);
        self.q_proj.zero_grad();
        self.k_proj.zero_grad();
        self.v_proj.zero_grad();
        self.o_proj.zero_grad();
        self.grad_post_attention_layernorm.fill(0.0);
        self.gate_proj.zero_grad();
        self.up_proj.zero_grad();
        self.down_proj.zero_grad();
    }
}

/// Multi-layer dynamic-vocab causal transformer student model for two-phase distillation (`L179.D`).
#[derive(Debug, Clone)]
pub struct DistilStudentModel {
    /// Vocabulary size (`vocab_size`).
    pub vocab_size: usize,
    /// Hidden state dimension (`hidden_size`).
    pub hidden_size: usize,
    /// `SwiGLU` intermediate dimension (`intermediate_size`).
    pub intermediate_size: usize,
    /// Number of causal attention heads (`num_heads`).
    pub num_heads: usize,
    /// Token embedding table (`[vocab_size, hidden_size]`).
    pub embed_tokens: Vec<f32>,
    /// Accumulated gradient buffer for `embed_tokens`.
    pub grad_embed_tokens: Vec<f32>,
    /// Multi-layer causal transformer stack (`len == num_layers`).
    pub layers: Vec<DistilStudentLayer>,
    /// Final `RMSNorm` weight (`[hidden_size]`).
    pub final_norm: Vec<f32>,
    /// Gradient buffer for `final_norm` (`[hidden_size]`).
    pub grad_final_norm: Vec<f32>,
    /// Output `lm_head` projection (`[vocab_size, hidden_size]`).
    pub lm_head: TrainableLinear,
    /// Stateful `AdamW` optimizer over all student parameters.
    pub opt: AdamWOptimizer,
}

fn decode_tensor_strict(
    st: &SafeTensors,
    ckpt_label: &Path,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<f32>, JobError> {
    let info = st.header().tensors.get(name).ok_or_else(|| {
        JobError::Checkpoint(format!(
            "student checkpoint '{}' missing required tensor '{name}'",
            ckpt_label.display()
        ))
    })?;
    if info.shape.as_slice() != expected_shape {
        return Err(JobError::Checkpoint(format!(
            "student checkpoint '{}' tensor '{name}' shape {:?} != expected {expected_shape:?}",
            ckpt_label.display(),
            info.shape.as_slice()
        )));
    }
    let expected_elems: usize = expected_shape.iter().copied().product();
    let raw = st.bytes(name).map_err(|e| {
        JobError::Checkpoint(format!(
            "student checkpoint '{}' tensor '{name}' read failed: {e}",
            ckpt_label.display()
        ))
    })?;
    let vals: Vec<f32> = match info.dtype {
        DType::F32 => {
            if raw.len() != expected_elems * F32_BYTE_WIDTH {
                return Err(JobError::Checkpoint(format!(
                    "student checkpoint '{}' tensor '{name}' byte length {} != {}",
                    ckpt_label.display(),
                    raw.len(),
                    expected_elems * F32_BYTE_WIDTH
                )));
            }
            raw.as_chunks::<F32_BYTE_WIDTH>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect()
        }
        DType::F16 => {
            if raw.len() != expected_elems * HALF_BYTE_WIDTH {
                return Err(JobError::Checkpoint(format!(
                    "student checkpoint '{}' tensor '{name}' byte length {} != {}",
                    ckpt_label.display(),
                    raw.len(),
                    expected_elems * HALF_BYTE_WIDTH
                )));
            }
            raw.as_chunks::<HALF_BYTE_WIDTH>()
                .0
                .iter()
                .map(|c| bytemuck::pod_read_unaligned::<half::f16>(c).to_f32())
                .collect()
        }
        DType::BF16 => {
            if raw.len() != expected_elems * HALF_BYTE_WIDTH {
                return Err(JobError::Checkpoint(format!(
                    "student checkpoint '{}' tensor '{name}' byte length {} != {}",
                    ckpt_label.display(),
                    raw.len(),
                    expected_elems * HALF_BYTE_WIDTH
                )));
            }
            raw.as_chunks::<HALF_BYTE_WIDTH>()
                .0
                .iter()
                .map(|c| bytemuck::pod_read_unaligned::<half::bf16>(c).to_f32())
                .collect()
        }
        other => {
            return Err(JobError::Checkpoint(format!(
                "student checkpoint '{}' tensor '{name}' has unsupported dtype {other:?}",
                ckpt_label.display()
            )));
        }
    };
    if vals.len() != expected_elems || vals.iter().any(|v| !v.is_finite()) {
        return Err(JobError::Checkpoint(format!(
            "student checkpoint '{}' tensor '{name}' contains non-finite or truncated values",
            ckpt_label.display()
        )));
    }
    Ok(vals)
}

fn decode_optional_or_default(
    st: &SafeTensors,
    ckpt_label: &Path,
    name: &str,
    expected_shape: &[usize],
    fallback: impl FnOnce() -> Vec<f32>,
) -> Result<Vec<f32>, JobError> {
    if st.header().tensors.contains_key(name) {
        decode_tensor_strict(st, ckpt_label, name, expected_shape)
    } else {
        Ok(fallback())
    }
}

impl DistilStudentModel {
    /// Deterministically initialize a multi-layer causal [`DistilStudentModel`].
    ///
    /// # Errors
    /// Returns [`JobError::Checkpoint`] if dimensions are zero or `hidden_size` is odd / `< 2`.
    pub fn init_seeded(
        (vocab_size, hidden_size, intermediate_size, num_layers): (usize, usize, usize, usize),
        seed: u64,
    ) -> Result<Self, JobError> {
        if vocab_size == 0 || hidden_size == 0 || intermediate_size == 0 || num_layers == 0 {
            return Err(JobError::Checkpoint(format!(
                "distil student dimensions must be non-zero (v={vocab_size}, h={hidden_size}, inter={intermediate_size}, layers={num_layers})"
            )));
        }
        let num_heads = resolve_pretrain_heads(hidden_size)?;
        let mut rng = JobSeededRng::new(seed);
        let embed_tokens = StudentInitScheme::ScaledResidual.sample_matrix(
            vocab_size,
            hidden_size,
            num_layers,
            false,
            &mut rng,
        );
        let lm_head = TrainableLinear {
            in_features: hidden_size,
            out_features: vocab_size,
            master_weights: StudentInitScheme::XavierNormal.sample_matrix(
                vocab_size,
                hidden_size,
                num_layers,
                false,
                &mut rng,
            ),
            grad_weights: vec![0.0_f32; vocab_size * hidden_size],
        };
        let mut opt_sizes = vec![
            embed_tokens.len(),
            hidden_size,
            lm_head.master_weights.len(),
        ];
        let mut layers = Vec::with_capacity(num_layers);
        for _l in 0..num_layers {
            let mk_lin =
                |out_f: usize, in_f: usize, is_res: bool, r: &mut JobSeededRng| TrainableLinear {
                    in_features: in_f,
                    out_features: out_f,
                    master_weights: StudentInitScheme::ScaledResidual
                        .sample_matrix(out_f, in_f, num_layers, is_res, r),
                    grad_weights: vec![0.0_f32; out_f * in_f],
                };
            layers.push(DistilStudentLayer {
                input_layernorm: vec![1.0_f32; hidden_size],
                grad_input_layernorm: vec![0.0_f32; hidden_size],
                q_proj: mk_lin(hidden_size, hidden_size, false, &mut rng),
                k_proj: mk_lin(hidden_size, hidden_size, false, &mut rng),
                v_proj: mk_lin(hidden_size, hidden_size, false, &mut rng),
                o_proj: mk_lin(hidden_size, hidden_size, true, &mut rng),
                post_attention_layernorm: vec![1.0_f32; hidden_size],
                grad_post_attention_layernorm: vec![0.0_f32; hidden_size],
                gate_proj: mk_lin(intermediate_size, hidden_size, false, &mut rng),
                up_proj: mk_lin(intermediate_size, hidden_size, false, &mut rng),
                down_proj: mk_lin(hidden_size, intermediate_size, true, &mut rng),
            });
            opt_sizes.push(hidden_size);
            opt_sizes.extend([hidden_size * hidden_size; 4]);
            opt_sizes.push(hidden_size);
            opt_sizes.extend([hidden_size * intermediate_size; 3]);
        }
        let opt = AdamWOptimizer::new(AdamWConfig::default(), &opt_sizes);
        Ok(Self {
            vocab_size,
            hidden_size,
            intermediate_size,
            num_heads,
            embed_tokens,
            grad_embed_tokens: vec![0.0_f32; vocab_size * hidden_size],
            layers,
            final_norm: vec![1.0_f32; hidden_size],
            grad_final_norm: vec![0.0_f32; hidden_size],
            lm_head,
            opt,
        })
    }

    /// Load a multi-layer [`DistilStudentModel`] from `ckpt_path`, validating all tensor shapes
    /// strictly against `expected_vocab_size` and optional `requested_hidden_size` (zero modulo wrapping).
    ///
    /// # Errors
    /// Returns [`JobError::Checkpoint`] on missing files, mismatched shapes, or corrupt tensors.
    pub fn from_safetensors_strict(
        ckpt_path: &Path,
        expected_vocab_size: usize,
        requested_hidden_size: usize,
        seed: u64,
    ) -> Result<Self, JobError> {
        let probed = probe_checkpoint_dims(ckpt_path)?;
        let resolved = resolve_safetensors_file(ckpt_path);
        if probed.vocab_size != expected_vocab_size {
            return Err(JobError::Checkpoint(format!(
                "student checkpoint '{}' vocab_size ({}) != teacher vocab_size ({expected_vocab_size})",
                resolved.display(),
                probed.vocab_size
            )));
        }
        if requested_hidden_size > 0 && probed.hidden_size != requested_hidden_size {
            return Err(JobError::Checkpoint(format!(
                "student checkpoint '{}' hidden_size ({}) != requested student_hidden_size ({requested_hidden_size})",
                resolved.display(),
                probed.hidden_size
            )));
        }
        let st = SafeTensors::open(&resolved).map_err(|e| {
            JobError::Checkpoint(format!(
                "open student checkpoint '{}': {e}",
                resolved.display()
            ))
        })?;
        let (v, h, inter, nl) = (
            probed.vocab_size,
            probed.hidden_size,
            probed.intermediate_size,
            probed.num_layers,
        );
        let mut model = Self::init_seeded((v, h, inter, nl), seed)?;
        model.num_heads = probed.num_heads;
        model.embed_tokens = decode_tensor_strict(&st, &resolved, KEY_EMBED_TOKENS, &[v, h])?;
        model.final_norm =
            decode_optional_or_default(&st, &resolved, KEY_FINAL_NORM, &[h], || vec![1.0_f32; h])?;
        model.lm_head.master_weights = if st.header().tensors.contains_key(KEY_LM_HEAD) {
            decode_tensor_strict(&st, &resolved, KEY_LM_HEAD, &[v, h])?
        } else {
            model.embed_tokens.clone()
        };

        for (l_idx, layer) in model.layers.iter_mut().enumerate() {
            let in_ln = format!("model.layers.{l_idx}.input_layernorm.weight");
            let post_ln = format!("model.layers.{l_idx}.post_attention_layernorm.weight");
            layer.input_layernorm =
                decode_optional_or_default(&st, &resolved, &in_ln, &[h], || vec![1.0_f32; h])?;
            layer.post_attention_layernorm =
                decode_optional_or_default(&st, &resolved, &post_ln, &[h], || vec![1.0_f32; h])?;

            let q_key = format!("model.layers.{l_idx}.self_attn.q_proj.weight");
            let leg_q = format!("model.layers.{l_idx}.self_attn.attn_proj.weight");
            layer.q_proj.master_weights = if st.header().tensors.contains_key(&q_key) {
                decode_tensor_strict(&st, &resolved, &q_key, &[h, h])?
            } else {
                decode_tensor_strict(&st, &resolved, &leg_q, &[h, h])?
            };
            for (sfx, dst) in [
                ("k_proj", &mut layer.k_proj.master_weights),
                ("v_proj", &mut layer.v_proj.master_weights),
                ("o_proj", &mut layer.o_proj.master_weights),
            ] {
                let key = format!("model.layers.{l_idx}.self_attn.{sfx}.weight");
                if st.header().tensors.contains_key(&key) {
                    *dst = decode_tensor_strict(&st, &resolved, &key, &[h, h])?;
                }
            }
            let g_key = format!("model.layers.{l_idx}.mlp.gate_proj.weight");
            let u_key = format!("model.layers.{l_idx}.mlp.up_proj.weight");
            let d_key = format!("model.layers.{l_idx}.mlp.down_proj.weight");
            layer.gate_proj.master_weights =
                decode_tensor_strict(&st, &resolved, &g_key, &[inter, h])?;
            layer.up_proj.master_weights =
                decode_tensor_strict(&st, &resolved, &u_key, &[inter, h])?;
            layer.down_proj.master_weights =
                decode_tensor_strict(&st, &resolved, &d_key, &[h, inter])?;
        }
        Ok(model)
    }

    /// Zero all accumulated gradients across the student model.
    pub fn zero_grad(&mut self) {
        self.grad_embed_tokens.fill(0.0);
        self.grad_final_norm.fill(0.0);
        self.lm_head.zero_grad();
        for layer in &mut self.layers {
            layer.zero_grad();
        }
    }

    /// Clip gradients by global `L2` norm and apply one `AdamW` update step.
    ///
    /// # Errors
    /// Returns [`JobError::Checkpoint`] if optimizer step fails.
    pub fn step_adamw(&mut self, learning_rate: f32) -> Result<f32, JobError> {
        let gnorm = {
            let mut mut_grads: Vec<&mut [f32]> = vec![
                &mut self.grad_embed_tokens,
                &mut self.grad_final_norm,
                &mut self.lm_head.grad_weights,
            ];
            for l in &mut self.layers {
                mut_grads.push(&mut l.grad_input_layernorm);
                for lin in [&mut l.q_proj, &mut l.k_proj, &mut l.v_proj, &mut l.o_proj] {
                    mut_grads.push(&mut lin.grad_weights);
                }
                mut_grads.push(&mut l.grad_post_attention_layernorm);
                for lin in [&mut l.gate_proj, &mut l.up_proj, &mut l.down_proj] {
                    mut_grads.push(&mut lin.grad_weights);
                }
            }
            clip_gradients_by_global_norm(&mut mut_grads, DEFAULT_MAX_GRAD_NORM).0
        };
        let mut params: Vec<&mut [f32]> = vec![
            &mut self.embed_tokens,
            &mut self.final_norm,
            &mut self.lm_head.master_weights,
        ];
        let mut grads: Vec<&[f32]> = vec![
            &self.grad_embed_tokens,
            &self.grad_final_norm,
            &self.lm_head.grad_weights,
        ];
        for l in &mut self.layers {
            params.push(&mut l.input_layernorm);
            grads.push(&l.grad_input_layernorm);
            for lin in [&mut l.q_proj, &mut l.k_proj, &mut l.v_proj, &mut l.o_proj] {
                params.push(&mut lin.master_weights);
                grads.push(&lin.grad_weights);
            }
            params.push(&mut l.post_attention_layernorm);
            grads.push(&l.grad_post_attention_layernorm);
            for lin in [&mut l.gate_proj, &mut l.up_proj, &mut l.down_proj] {
                params.push(&mut lin.master_weights);
                grads.push(&lin.grad_weights);
            }
        }
        let mup_lr = learning_rate
            / crate::trainer::usize_to_f32_bounded(self.hidden_size)
                .max(1.0)
                .sqrt();
        self.opt
            .step(&mut params, &grads, mup_lr)
            .map_err(|e| JobError::Checkpoint(e.to_owned()))?;
        Ok(gnorm)
    }

    /// Export all `num_layers` of the distilled student to `config.json` + `student_safetensors_path`.
    pub(super) fn export_checkpoint(
        &self,
        out_dir: &Path,
        student_safetensors_path: &Path,
        seed: u64,
    ) -> Result<(), JobError> {
        let (v, h, inter, nl) = (
            self.vocab_size,
            self.hidden_size,
            self.intermediate_size,
            self.layers.len(),
        );
        let hf_cfg = StudentHfConfig {
            architectures: vec!["Qwen2ForCausalLM".to_owned()],
            model_type: "qwen2".to_owned(),
            vocab_size: v,
            hidden_size: h,
            intermediate_size: inter,
            num_hidden_layers: nl,
            num_attention_heads: self.num_heads,
            num_key_value_heads: self.num_heads,
            rms_norm_eps: DISTIL_RMS_EPS,
            tie_word_embeddings: false,
            torch_dtype: "float32".to_owned(),
        };
        let cfg_str = serde_json::to_string_pretty(&hf_cfg)
            .map_err(|e| JobError::Checkpoint(e.to_string()))?;
        std::fs::write(out_dir.join(HF_CONFIG_JSON_FILENAME), cfg_str)
            .map_err(|e| JobError::Io(e.to_string()))?;

        let mut entries: Vec<(String, Vec<usize>, &[f32])> =
            vec![(KEY_EMBED_TOKENS.to_owned(), vec![v, h], &self.embed_tokens)];
        for (l_idx, l) in self.layers.iter().enumerate() {
            entries.push((
                format!("model.layers.{l_idx}.input_layernorm.weight"),
                vec![h],
                &l.input_layernorm,
            ));
            for (sfx, lin) in [
                ("q_proj", &l.q_proj),
                ("k_proj", &l.k_proj),
                ("v_proj", &l.v_proj),
                ("o_proj", &l.o_proj),
            ] {
                entries.push((
                    format!("model.layers.{l_idx}.self_attn.{sfx}.weight"),
                    vec![h, h],
                    &lin.master_weights,
                ));
            }
            entries.push((
                format!("model.layers.{l_idx}.post_attention_layernorm.weight"),
                vec![h],
                &l.post_attention_layernorm,
            ));
            entries.push((
                format!("model.layers.{l_idx}.mlp.gate_proj.weight"),
                vec![inter, h],
                &l.gate_proj.master_weights,
            ));
            entries.push((
                format!("model.layers.{l_idx}.mlp.up_proj.weight"),
                vec![inter, h],
                &l.up_proj.master_weights,
            ));
            entries.push((
                format!("model.layers.{l_idx}.mlp.down_proj.weight"),
                vec![h, inter],
                &l.down_proj.master_weights,
            ));
        }
        entries.push((KEY_FINAL_NORM.to_owned(), vec![h], &self.final_norm));
        entries.push((
            KEY_LM_HEAD.to_owned(),
            vec![v, h],
            &self.lm_head.master_weights,
        ));

        let mut declared = Vec::with_capacity(entries.len());
        for (name, shape, _) in &entries {
            let s = Shape::try_from(shape.as_slice())
                .map_err(|e| JobError::Checkpoint(e.to_string()))?;
            declared.push(
                DeclaredTensor::new(name.clone(), DType::F32, s)
                    .map_err(|e| JobError::Checkpoint(e.to_string()))?,
            );
        }
        let provenance = WriterProvenance {
            source_digests: vec![format!("distil_student_seed_{seed}")],
            source_scheme: "Plain(F32)".to_owned(),
            target_scheme: "Plain(F32)".to_owned(),
            group_size: PROVENANCE_GROUP_SIZE,
            estimator: "TwoPhaseDistilAdamW".to_owned(),
            calibration_digest: None,
            writer_version: env!("CARGO_PKG_VERSION").to_owned(),
            command_line: "flm distil".to_owned(),
        };
        let mut meta = BTreeMap::new();
        provenance.insert_into(&mut meta);
        let mut writer =
            AtomicFileSafeTensorsWriter::create(student_safetensors_path, declared, meta)
                .map_err(|e| JobError::Io(e.to_string()))?;
        for (name, _, vals) in &entries {
            writer
                .write_tensor(name, bytemuck::cast_slice::<f32, u8>(vals))
                .map_err(|e| JobError::Io(e.to_string()))?;
        }
        writer.finish().map_err(|e| JobError::Io(e.to_string()))?;
        let default_st = out_dir.join(STUDENT_SAFETENSORS_FILENAME);
        if default_st != student_safetensors_path {
            std::fs::copy(student_safetensors_path, &default_st)
                .map_err(|e| JobError::Io(e.to_string()))?;
        }
        Ok(())
    }
}
