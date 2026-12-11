//! `HuggingFace` `config.json` and atomic `.safetensors` checkpoint export + causal greedy
//! continuation sampling for `pretrain` (`L119.B.4`, `L179.D`).

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use flm_common::{DType, Shape};
use flm_safetensors::{AtomicFileSafeTensorsWriter, DeclaredTensor, WriterProvenance};
use serde::Serialize;

use super::{
    PretrainArchPreset, PretrainJobRequest, causal_step::PRETRAIN_RMS_EPS,
    model::PretrainModelState,
};
use crate::{
    finetune::JobError,
    student::{HF_CONFIG_JSON_FILENAME, STUDENT_SAFETENSORS_FILENAME},
};

const ARCH_QWEN2_MOE: &str = "Qwen2MoeForCausalLM";
const ARCH_QWEN2_DENSE: &str = "Qwen2ForCausalLM";
const MODEL_TYPE_QWEN2_MOE: &str = "qwen2_moe";
const MODEL_TYPE_QWEN2_DENSE: &str = "qwen2";
const TORCH_DTYPE_F32: &str = "float32";
const DEFAULT_GROUP_SIZE_PROVENANCE: u32 = 64;
const GREEDY_SAMPLE_STEPS: usize = 4;

#[derive(Serialize)]
struct PretrainHfConfigJson {
    architectures: [&'static str; 1],
    model_type: &'static str,
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    rms_norm_eps: f64,
    tie_word_embeddings: bool,
    torch_dtype: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    moe_intermediate_size: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    num_experts: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    num_local_experts: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    num_experts_per_tok: Option<usize>,
}

fn build_pretrain_hf_config_json(state: &PretrainModelState) -> PretrainHfConfigJson {
    let is_moe = state.arch.is_moe();
    let num_experts = is_moe.then(|| state.arch.num_experts());
    let (v, h, num_layers) = (state.vocab_size, state.hidden_size, state.layers.len());
    PretrainHfConfigJson {
        architectures: [if is_moe {
            ARCH_QWEN2_MOE
        } else {
            ARCH_QWEN2_DENSE
        }],
        model_type: if is_moe {
            MODEL_TYPE_QWEN2_MOE
        } else {
            MODEL_TYPE_QWEN2_DENSE
        },
        vocab_size: v,
        hidden_size: h,
        intermediate_size: h,
        num_hidden_layers: num_layers,
        num_attention_heads: state.num_heads,
        num_key_value_heads: state.num_heads,
        rms_norm_eps: f64::from(PRETRAIN_RMS_EPS),
        tie_word_embeddings: true,
        torch_dtype: TORCH_DTYPE_F32,
        moe_intermediate_size: is_moe.then_some(h),
        num_experts,
        num_local_experts: num_experts,
        num_experts_per_tok: is_moe.then(|| state.arch.top_k_experts()),
    }
}

fn collect_pretrain_tensor_entries(
    state: &PretrainModelState,
) -> Vec<(String, Vec<usize>, Vec<f32>)> {
    let arch: PretrainArchPreset = state.arch;
    let num_experts = arch.num_experts();
    let (v, h) = (state.vocab_size, state.hidden_size);
    let mut entries = vec![(
        "model.embed_tokens.weight".to_owned(),
        vec![v, h],
        state.embed_tokens.clone(),
    )];

    for (l_idx, layer) in state.layers.iter().enumerate() {
        entries.push((
            format!("model.layers.{l_idx}.input_layernorm.weight"),
            vec![h],
            layer.input_layernorm.clone(),
        ));
        entries.push((
            format!("model.layers.{l_idx}.post_attention_layernorm.weight"),
            vec![h],
            layer.post_attention_layernorm.clone(),
        ));
        for (proj_sfx, lin) in [
            ("self_attn.q_proj", &layer.q_proj),
            ("self_attn.k_proj", &layer.k_proj),
            ("self_attn.v_proj", &layer.v_proj),
            ("self_attn.o_proj", &layer.o_proj),
            ("mlp.gate_proj", &layer.gate_proj),
            ("mlp.up_proj", &layer.up_proj),
            ("mlp.down_proj", &layer.down_proj),
        ] {
            entries.push((
                format!("model.layers.{l_idx}.{proj_sfx}.weight"),
                vec![h, h],
                lin.master_weights.clone(),
            ));
        }

        if arch.is_moe() {
            entries.push((
                format!("model.layers.{l_idx}.mlp.gate.weight"),
                vec![num_experts, h],
                layer.router_gate.master_weights.clone(),
            ));
            for (e_idx, exp) in layer.experts.iter().enumerate() {
                for (exp_sfx, lin) in [
                    ("gate_proj", &exp.gate),
                    ("up_proj", &exp.up),
                    ("down_proj", &exp.down),
                ] {
                    entries.push((
                        format!("model.layers.{l_idx}.mlp.experts.{e_idx}.{exp_sfx}.weight"),
                        vec![h, h],
                        lin.master_weights.clone(),
                    ));
                }
            }
        }
    }

    entries.push((
        "model.norm.weight".to_owned(),
        vec![h],
        state.final_norm.clone(),
    ));
    entries.push((
        "lm_head.weight".to_owned(),
        vec![v, h],
        state.lm_head.master_weights.clone(),
    ));
    entries
}

pub(crate) fn export_pretrain_checkpoint(
    req: &PretrainJobRequest,
    out_dir: &Path,
    model_safetensors_path: &Path,
    state: &PretrainModelState,
) -> Result<PathBuf, JobError> {
    let cfg_json = build_pretrain_hf_config_json(state);
    let config_json_path = out_dir.join(HF_CONFIG_JSON_FILENAME);
    let cfg_str =
        serde_json::to_string_pretty(&cfg_json).map_err(|e| JobError::Checkpoint(e.to_string()))?;
    std::fs::write(&config_json_path, cfg_str).map_err(|e| JobError::Io(e.to_string()))?;

    let tensor_entries = collect_pretrain_tensor_entries(state);
    let mut declared = Vec::with_capacity(tensor_entries.len());
    for (name, shape, _) in &tensor_entries {
        let tensor_shape =
            Shape::try_from(shape.as_slice()).map_err(|e| JobError::Checkpoint(e.to_string()))?;
        declared.push(
            DeclaredTensor::new(name.clone(), DType::F32, tensor_shape)
                .map_err(|e| JobError::Checkpoint(e.to_string()))?,
        );
    }
    let provenance = WriterProvenance {
        source_digests: vec![format!("pretrain_{}_seed_{}", req.arch.as_str(), req.seed)],
        source_scheme: "Plain(F32)".to_owned(),
        target_scheme: "Plain(F32)".to_owned(),
        group_size: DEFAULT_GROUP_SIZE_PROVENANCE,
        estimator: "FromScratchAdamW".to_owned(),
        calibration_digest: None,
        writer_version: env!("CARGO_PKG_VERSION").to_owned(),
        command_line: format!("flm pretrain --arch {}", req.arch.as_str()),
    };
    let mut meta = BTreeMap::new();
    provenance.insert_into(&mut meta);
    let mut writer = AtomicFileSafeTensorsWriter::create(model_safetensors_path, declared, meta)
        .map_err(|e| JobError::Io(e.to_string()))?;
    for (name, _, vals) in &tensor_entries {
        let bytes = bytemuck::cast_slice::<f32, u8>(vals);
        writer
            .write_tensor(name, bytes)
            .map_err(|e| JobError::Io(e.to_string()))?;
    }
    writer.finish().map_err(|e| JobError::Io(e.to_string()))?;
    let default_st_path = out_dir.join(STUDENT_SAFETENSORS_FILENAME);
    if default_st_path != model_safetensors_path {
        std::fs::copy(model_safetensors_path, &default_st_path)
            .map_err(|e| JobError::Io(e.to_string()))?;
    }
    Ok(config_json_path)
}

/// Sample `GREEDY_SAMPLE_STEPS` causal continuation tokens autoregressively over the growing prefix.
pub(crate) fn sample_greedy_causal_tokens(
    seed_prefix: &[u32],
    state: &PretrainModelState,
) -> Result<Vec<u32>, JobError> {
    let first_tok = match seed_prefix.first() {
        Some(&tok) => tok,
        None => 0,
    };
    if (first_tok as usize) >= state.vocab_size {
        return Err(JobError::Dataset(format!(
            "pretrain greedy seed token {first_tok} >= vocab_size {}",
            state.vocab_size
        )));
    }
    let mut context = vec![first_tok];
    let mut generated = Vec::with_capacity(GREEDY_SAMPLE_STEPS);
    for _ in 0..GREEDY_SAMPLE_STEPS {
        let logits = state.forward_window_logits(&context)?;
        let last_start = (context.len() - 1) * state.vocab_size;
        let last_logits = logits
            .get(last_start..last_start + state.vocab_size)
            .ok_or_else(|| JobError::Checkpoint("missing last-token greedy logits".to_owned()))?;
        let best_idx = last_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(idx, _)| idx);
        let next_tok = u32::try_from(best_idx)
            .map_err(|e| JobError::Checkpoint(format!("sampled token overflow: {e}")))?;
        generated.push(next_tok);
        context.push(next_tok);
    }
    Ok(generated)
}
