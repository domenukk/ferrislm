//! Small dense student admission planning, initialization schemes, and Hugging Face export (`L74.E.3`, `docs/design/training_and_quant.md` §5.3).

use std::path::PathBuf;

use flm_common::{
    policy::DeviceProfile,
    resource_plan::{
        Admission, ArchiveHeaderSummary, ByteShortfall, DEFAULT_JOB_HEADROOM_BYTES,
        DistilJobParams, DistilPhase, JobSpec, RefusalReason, plan_and_admit_job,
    },
};
use serde::{Deserialize, Serialize};

use crate::{optim::JobSeededRng, trainer::usize_to_f32_bounded};

/// Minimum host budget required for desktop-class from-scratch student training (`8 GiB`, `L74.E.3`, §5.3).
pub const DESKTOP_MIN_STUDENT_HOST_BUDGET_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// Filename of the exported Hugging Face model configuration (`config.json`).
pub const HF_CONFIG_JSON_FILENAME: &str = "config.json";

/// Filename of the exported student weights (`model.safetensors`).
pub const STUDENT_SAFETENSORS_FILENAME: &str = "model.safetensors";

/// Closed initialization scheme enum for a from-scratch dense student (`L74.E.3`, §5.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StudentInitScheme {
    /// Glorot / Xavier normal initialization ($\sigma = \sqrt{2 / (\text{fan\_in} + \text{fan\_out})}$).
    XavierNormal,
    /// He / Kaiming normal initialization ($\sigma = \sqrt{2 / \text{fan\_in}}$).
    KaimingNormal,
    /// Kaiming normal with residual-projection scaling ($\sigma / \sqrt{2 \cdot L}$).
    ScaledResidual,
}

impl StudentInitScheme {
    /// Sample an initial weight matrix `[out_features, in_features]` deterministically from `rng`.
    #[must_use]
    pub fn sample_matrix(
        self,
        out_features: usize,
        in_features: usize,
        num_layers: usize,
        is_residual_proj: bool,
        rng: &mut JobSeededRng,
    ) -> Vec<f32> {
        let fan_in = usize_to_f32_bounded(in_features.max(1));
        let fan_out = usize_to_f32_bounded(out_features.max(1));
        let base_std = match self {
            Self::XavierNormal => (2.0_f32 / (fan_in + fan_out)).sqrt(),
            Self::KaimingNormal | Self::ScaledResidual => (2.0_f32 / fan_in).sqrt(),
        };
        let std = if self == Self::ScaledResidual && is_residual_proj {
            base_std / usize_to_f32_bounded(2 * num_layers.max(1)).sqrt()
        } else {
            base_std
        };
        let mut weights = vec![0.0_f32; out_features * in_features];
        for w in &mut weights {
            let u1 = rng.next_f32_unit().clamp(1.0e-6, 0.999_999);
            let u2 = rng.next_f32_unit();
            let z = (-2.0_f32 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
            *w = z * std;
        }
        weights
    }
}

/// Hugging Face-compatible `config.json` exported alongside `model.safetensors` (`L74.E.3`, §5.3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StudentHfConfig {
    /// Model architecture list (e.g. `["Qwen2ForCausalLM"]`).
    pub architectures: Vec<String>,
    /// Model type string (`"qwen2"`).
    pub model_type: String,
    /// Vocabulary size (`vocab_size`).
    pub vocab_size: usize,
    /// Hidden size (`hidden_size`).
    pub hidden_size: usize,
    /// SwiGLU intermediate dimension (`intermediate_size`).
    pub intermediate_size: usize,
    /// Number of transformer layers (`num_hidden_layers`).
    pub num_hidden_layers: usize,
    /// Number of query attention heads (`num_attention_heads`).
    pub num_attention_heads: usize,
    /// Number of KV attention heads (`num_key_value_heads`).
    pub num_key_value_heads: usize,
    /// `RMSNorm` epsilon (`rms_norm_eps`).
    pub rms_norm_eps: f32,
    /// Whether `lm_head` shares `embed_tokens` (`tie_word_embeddings`).
    pub tie_word_embeddings: bool,
    /// Torch dtype string (`"float32"`).
    pub torch_dtype: String,
}

/// Request descriptor for planning and exporting a small dense student (`L74.E.3`).
#[derive(Debug, Clone, PartialEq)]
pub struct StudentScratchRequest {
    /// Output directory where `config.json` and `model.safetensors` are written.
    pub output_dir: PathBuf,
    /// Weight initialization scheme (`XavierNormal`, `KaimingNormal`, or `ScaledResidual`).
    pub init_scheme: StudentInitScheme,
    /// Vocabulary size (`vocab_size`).
    pub vocab_size: usize,
    /// Hidden dimension (`hidden_size`, multiple of `64` for `L74.B.1` quantization compatibility).
    pub hidden_size: usize,
    /// Intermediate MLP dimension (`intermediate_size`, multiple of `64`).
    pub intermediate_size: usize,
    /// Whether to tie `lm_head` and `embed_tokens`.
    pub tie_word_embeddings: bool,
    /// Token corpus (`>= 2` tokens).
    pub corpus_tokens: Vec<u32>,
    /// Number of training steps.
    pub steps: usize,
    /// Learning rate for `AdamW`.
    pub learning_rate: f32,
    /// Deterministic job seed.
    pub seed: u64,
    /// Optional path to a prior checkpoint to resume from.
    pub resume_from: Option<PathBuf>,
    /// Whether this job is requested from `RamBudgetClass::BackgroundService`.
    pub is_background_service: bool,
    /// Target device profile (must have `>= 8 GiB` host budget).
    pub device_profile: DeviceProfile,
    /// Available scratch disk bytes.
    pub available_scratch_disk_bytes: u64,
}

/// Pre-flight resource admission for from-scratch dense student training (`L74.E.3`, `docs/design/training_and_quant.md` §5.3).
///
/// Enforces desktop-class hardware (`>= 8 GiB` available RAM budget) and refuses `BackgroundService`.
#[must_use]
pub fn plan_student_from_scratch(req: &StudentScratchRequest) -> Admission {
    let v = req.vocab_size.max(64);
    let h = req.hidden_size.max(64);
    let inter = req.intermediate_size.max(64);
    let emb_params = if req.tie_word_embeddings {
        v * h
    } else {
        2 * v * h
    };
    let layer_params = h * h + 3 * h * inter + 2 * h;
    let student_param_count = (emb_params + layer_params + h) as u64;

    let header = ArchiveHeaderSummary {
        header_bytes: 4096,
        tensor_count: 9,
        total_tensor_bytes: student_param_count * 4,
        non_expert_tensor_bytes: 0,
        expert_tensor_bytes: 0,
        largest_tensor_bytes: ((v * h).max(h * inter) as u64) * 4,
        largest_row_block_bytes: (h.max(inter) as u64) * 256,
        inferred_vocab_size: v,
        inferred_hidden_size: h,
        inferred_num_layers: 1,
    };

    let spec = JobSpec::Distil(DistilJobParams {
        phase: DistilPhase::StudentTrain,
        student_param_count,
        student_layers: 1,
        student_hidden_size: h,
        max_seq_len: req.corpus_tokens.len().max(2),
        top_k: 0,
        corpus_tokens: req.corpus_tokens.len() as u64,
    });

    if req.is_background_service {
        let base_plan = *plan_and_admit_job(
            &header,
            None,
            false,
            &spec,
            &req.device_profile,
            req.available_scratch_disk_bytes,
            DEFAULT_JOB_HEADROOM_BYTES,
        )
        .plan();
        return Admission::Refused {
            reason: RefusalReason::BackgroundServiceForbidden,
            shortfall: ByteShortfall {
                host_shortfall_bytes: base_plan.host_bytes_peak,
                device_shortfall_bytes: 0,
                scratch_disk_shortfall_bytes: 0,
                effective_host_cap_bytes: 0,
                effective_device_cap_bytes: 0,
                available_scratch_disk_bytes: req.available_scratch_disk_bytes,
            },
            breakdown: base_plan.breakdown,
            plan: base_plan,
        };
    }

    if req.device_profile.memory.available_budget_bytes < DESKTOP_MIN_STUDENT_HOST_BUDGET_BYTES {
        let base_plan = *plan_and_admit_job(
            &header,
            None,
            false,
            &spec,
            &req.device_profile,
            req.available_scratch_disk_bytes,
            DEFAULT_JOB_HEADROOM_BYTES,
        )
        .plan();
        let shortfall_bytes = DESKTOP_MIN_STUDENT_HOST_BUDGET_BYTES
            .saturating_sub(req.device_profile.memory.available_budget_bytes);
        return Admission::Refused {
            reason: RefusalReason::HostMemoryExceeded,
            shortfall: ByteShortfall {
                host_shortfall_bytes: shortfall_bytes,
                device_shortfall_bytes: 0,
                scratch_disk_shortfall_bytes: 0,
                effective_host_cap_bytes: req.device_profile.memory.available_budget_bytes,
                effective_device_cap_bytes: req.device_profile.memory.device_local_budget_bytes,
                available_scratch_disk_bytes: req.available_scratch_disk_bytes,
            },
            breakdown: base_plan.breakdown,
            plan: base_plan,
        };
    }

    plan_and_admit_job(
        &header,
        None,
        false,
        &spec,
        &req.device_profile,
        req.available_scratch_disk_bytes,
        DEFAULT_JOB_HEADROOM_BYTES,
    )
}

#[cfg(test)]
pub(crate) struct StudentTrainableState {
    pub(crate) embed_tokens: Vec<f32>,
    pub(crate) attn_proj: crate::distil::TrainableLinear,
    pub(crate) gate_proj: crate::distil::TrainableLinear,
    pub(crate) up_proj: crate::distil::TrainableLinear,
    pub(crate) down_proj: crate::distil::TrainableLinear,
    pub(crate) lm_head: crate::distil::TrainableLinear,
}

#[cfg(test)]
pub(crate) fn export_student_checkpoint_and_safetensors(
    req: &StudentScratchRequest,
    state: &StudentTrainableState,
) -> Result<(PathBuf, PathBuf, flm_safetensors::WriterReceipt), crate::finetune::JobError> {
    use std::collections::BTreeMap;

    use flm_common::{DType, Shape};
    use flm_safetensors::{AtomicFileSafeTensorsWriter, DeclaredTensor, WriterProvenance};

    use crate::finetune::JobError;
    let v = req.vocab_size;
    let h = req.hidden_size;
    let inter = req.intermediate_size;

    let hf_cfg = StudentHfConfig {
        architectures: vec!["Qwen2ForCausalLM".to_owned()],
        model_type: "qwen2".to_owned(),
        vocab_size: v,
        hidden_size: h,
        intermediate_size: inter,
        num_hidden_layers: 1,
        num_attention_heads: 4,
        num_key_value_heads: 4,
        rms_norm_eps: 1e-5,
        tie_word_embeddings: req.tie_word_embeddings,
        torch_dtype: "float32".to_owned(),
    };
    let config_json_path = req.output_dir.join(HF_CONFIG_JSON_FILENAME);
    let cfg_str =
        serde_json::to_string_pretty(&hf_cfg).map_err(|e| JobError::Checkpoint(e.to_string()))?;
    std::fs::write(&config_json_path, cfg_str).map_err(|e| JobError::Io(e.to_string()))?;

    let unit_norm = vec![1.0_f32; h];
    let tensors: [(&str, Vec<usize>, &[f32]); 9] = [
        ("model.embed_tokens.weight", vec![v, h], &state.embed_tokens),
        ("model.layers.0.input_layernorm.weight", vec![h], &unit_norm),
        (
            "model.layers.0.self_attn.q_proj.weight",
            vec![h, h],
            &state.attn_proj.master_weights,
        ),
        (
            "model.layers.0.post_attention_layernorm.weight",
            vec![h],
            &unit_norm,
        ),
        (
            "model.layers.0.mlp.gate_proj.weight",
            vec![inter, h],
            &state.gate_proj.master_weights,
        ),
        (
            "model.layers.0.mlp.up_proj.weight",
            vec![inter, h],
            &state.up_proj.master_weights,
        ),
        (
            "model.layers.0.mlp.down_proj.weight",
            vec![h, inter],
            &state.down_proj.master_weights,
        ),
        ("model.norm.weight", vec![h], &unit_norm),
        ("lm_head.weight", vec![v, h], &state.lm_head.master_weights),
    ];

    let mut declared = Vec::with_capacity(tensors.len());
    for (name, shape, _) in &tensors {
        let tensor_shape =
            Shape::try_from(shape.as_slice()).map_err(|e| JobError::Checkpoint(e.to_string()))?;
        declared.push(
            DeclaredTensor::new((*name).to_owned(), DType::F32, tensor_shape)
                .map_err(|e| JobError::Checkpoint(e.to_string()))?,
        );
    }
    let provenance = WriterProvenance {
        source_digests: vec![format!("student_seed_{}", req.seed)],
        source_scheme: "Plain(F32)".to_owned(),
        target_scheme: "Plain(F32)".to_owned(),
        group_size: 64,
        estimator: "FromScratchAdamW".to_owned(),
        calibration_digest: None,
        writer_version: env!("CARGO_PKG_VERSION").to_owned(),
        command_line: "flm train-student".to_owned(),
    };
    let mut meta = BTreeMap::new();
    provenance.insert_into(&mut meta);
    let model_safetensors_path = req.output_dir.join(STUDENT_SAFETENSORS_FILENAME);
    let mut writer = AtomicFileSafeTensorsWriter::create(&model_safetensors_path, declared, meta)
        .map_err(|e| JobError::Io(e.to_string()))?;
    for (name, _, vals) in &tensors {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &val in *vals {
            bytes.extend_from_slice(&val.to_le_bytes());
        }
        writer
            .write_tensor(name, &bytes)
            .map_err(|e| JobError::Io(e.to_string()))?;
    }
    let writer_receipt = writer.finish().map_err(|e| JobError::Io(e.to_string()))?;
    Ok((config_json_path, model_safetensors_path, writer_receipt))
}
