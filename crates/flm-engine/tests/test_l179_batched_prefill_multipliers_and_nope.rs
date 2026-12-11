// verification-level: V5
//! End-to-end `flm-engine` batched GPU prefill (`ChunkedPrefill::run_gpu_batched`) + `decode_step`
//! vs CPU (`force_cpu = true`) parity and speculative checkpoint MTP dispatch suite (`L179.C`):
//! 1. Non-vacuous isolated `residual_multiplier = 0.25` (`embedding_multiplier = 1.0`,
//!    `logit_scale = 1.0`) vs unit baseline `1.0` (`delta > 0.20` vs `tol <= 5e-3`).
//! 2. Combined `Granite`, `Cohere-2`, and `MiniCPM` scaling multipliers.
//! 3. Non-vacuous multi-position `SmolLM3` `NoPE`, un-gated `Llama-4` `NoPE` (without
//!    `sliding_window`), and `partial_rotary_factor = 0.5` vs `Rotary` (`delta > 0.20`).
//! 4. Production `resolve_checkpoint_mtp_drafter` wiring through `extract_qwen_mtp_module`
//!    and `BailingConfig::build_mtp_module` (with fail-loud missing-tensor rejection).
#![forbid(unsafe_code)]
#![cfg(test)]

use std::{collections::BTreeMap, path::Path, sync::Arc};

use flm_common::{DType, Error, QuantScheme};
use flm_engine::{
    DecodeStateMachine, SessionState, decode_step, prefill,
    speculative::{dispatch::resolve_checkpoint_mtp_drafter, load_checkpoint_mtp_drafter},
};
use flm_model::{
    load_model_from_dir,
    modules::mtp::{MtpConfig, MtpModule, MtpTensorNames},
};
use flm_testkit::{
    LlamaVariant, SmokeArchFamily, SmokeCheckpointSpec, SyntheticTensor, TinyLlamaSpec,
    max_abs_diff, write_synthetic_checkpoint,
};
use gpu_compute::{ComputeDevice, vulkan::Context};
use half::bf16;
use serde::Serialize;
use serde_json::json;
use tempfile::TempDir;

const TEST_HIDDEN: usize = 64;
const TEST_INTER: usize = 128;
const TEST_VOCAB: usize = 256;
const TEST_HEADS: usize = 2;
const TEST_KV_HEADS: usize = 2;
const TEST_HEAD_DIM: usize = 32;
const TEST_GROUP_SIZE: usize = 64;
const TEST_SEED: u64 = 0x179C_E61E_51A1;
const MTP_SEED: u64 = 0x179C_A1B2;
const BALANCED_Q4_SCALE: f32 = 0.046_875;
const BALANCED_Q4_BIAS: f32 = -7.5 * BALANCED_Q4_SCALE;
const BALANCED_HEAD_SCALE: f32 = 0.0625;
const BALANCED_HEAD_BIAS: f32 = -7.5 * BALANCED_HEAD_SCALE;
const ISOLATED_RESIDUAL_MULT: f32 = 0.25;
const FAST_ROPE_THETA: f64 = 16.0;
const PARTIAL_ROTARY_HALF: f64 = 0.5;
const TOL_ENGINE_GPU_PARITY: f32 = 5e-3;
const TOL_F32_ENGINE_GPU_PARITY: f32 = 1e-4;
const MIN_ISOLATED_SENSITIVITY_DELTA: f32 = 0.05;
const MIN_NON_VACUOUS_LOGIT_DELTA: f32 = 0.20;
const PROMPT_TOKENS: [u32; 12] = [3, 9, 14, 21, 33, 47, 62, 79, 98, 124, 159, 203];
const FOLLOWUP_TOKEN: u32 = 58;
const LCG_MULT: u64 = 6_364_136_223_846_793_005;
const LCG_INC: u64 = 1_442_695_040_888_963_407;
const LCG_XOR: u64 = 0x9E37_79B9_7F4A_7C15;

#[derive(Serialize)]
struct StMeta {
    format: &'static str,
}

#[derive(Serialize)]
struct StEntry<'a> {
    dtype: &'static str,
    shape: &'a [usize],
    data_offsets: [usize; 2],
}

#[derive(Serialize)]
#[serde(untagged)]
enum HeaderItem<'a> {
    Meta(StMeta),
    Tensor(StEntry<'a>),
}

fn write_balanced_checkpoint(
    dir: &Path,
    cfg_json: &serde_json::Value,
    tensors: &[SyntheticTensor],
    seed: u64,
) -> flm_common::Result<()> {
    std::fs::create_dir_all(dir).map_err(Error::Io)?;
    let cfg_str = serde_json::to_string_pretty(cfg_json).map_err(Error::Json)?;
    std::fs::write(dir.join("config.json"), cfg_str.as_bytes()).map_err(Error::Io)?;

    let mut header: BTreeMap<String, HeaderItem<'_>> = BTreeMap::new();
    header.insert(
        "__metadata__".to_owned(),
        HeaderItem::Meta(StMeta { format: "pt" }),
    );
    let mut offset = 0usize;
    for t in tensors {
        let bytes = t.shape.iter().product::<usize>() * t.dtype.size_bytes();
        let next = offset + bytes;
        header.insert(
            t.name.clone(),
            HeaderItem::Tensor(StEntry {
                dtype: t.dtype.as_safetensors_str(),
                shape: &t.shape,
                data_offsets: [offset, next],
            }),
        );
        offset = next;
    }
    let header_bytes = serde_json::to_vec(&header).map_err(Error::Json)?;
    let header_len = u64::try_from(header_bytes.len()).map_err(|e| Error::Config(e.to_string()))?;

    let mut out = Vec::with_capacity(size_of::<u64>() + header_bytes.len() + offset);
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(&header_bytes);

    let mut state = seed ^ LCG_XOR;
    let scale_le = bf16::from_f32(BALANCED_Q4_SCALE).to_le_bytes();
    let bias_le = bf16::from_f32(BALANCED_Q4_BIAS).to_le_bytes();
    let head_scale_le = bf16::from_f32(BALANCED_HEAD_SCALE).to_le_bytes();
    let head_bias_le = bf16::from_f32(BALANCED_HEAD_BIAS).to_le_bytes();
    let norm_bytes = bf16::from_f32(1.0).to_le_bytes();

    for t in tensors {
        let numel: usize = t.shape.iter().product();
        let is_head = t.name.contains("lm_head");
        match t.dtype {
            DType::U32 => {
                for _ in 0..numel {
                    state = state.wrapping_mul(LCG_MULT).wrapping_add(LCG_INC);
                    out.extend_from_slice(&((state >> 32) as u32).to_le_bytes());
                }
            }
            DType::BF16 => {
                let pat = if t.name.contains("norm") {
                    norm_bytes
                } else if t.name.ends_with(".scales") {
                    if is_head { head_scale_le } else { scale_le }
                } else if t.name.ends_with(".biases") {
                    if is_head { head_bias_le } else { bias_le }
                } else {
                    bf16::from_f32(0.0).to_le_bytes()
                };
                for _ in 0..numel {
                    out.extend_from_slice(&pat);
                }
            }
            DType::F32 => {
                let val: f32 = if t.name.contains("norm") { 1.0 } else { 0.0 };
                for _ in 0..numel {
                    out.extend_from_slice(&val.to_le_bytes());
                }
            }
            other => {
                return Err(Error::Config(format!("unexpected dtype {other:?}")));
            }
        }
    }
    std::fs::write(dir.join("model.safetensors"), &out).map_err(Error::Io)
}

fn write_f32_safetensors(
    path: &Path,
    entries: &[(String, Vec<usize>, Vec<f32>)],
) -> flm_common::Result<()> {
    let mut header: BTreeMap<String, HeaderItem<'_>> = BTreeMap::new();
    header.insert(
        "__metadata__".to_owned(),
        HeaderItem::Meta(StMeta { format: "pt" }),
    );
    let mut offset = 0usize;
    for (name, shape, data) in entries {
        let bytes = data.len() * size_of::<f32>();
        let next = offset + bytes;
        header.insert(
            name.clone(),
            HeaderItem::Tensor(StEntry {
                dtype: "F32",
                shape,
                data_offsets: [offset, next],
            }),
        );
        offset = next;
    }
    let header_bytes = serde_json::to_vec(&header).map_err(Error::Json)?;
    let header_len = u64::try_from(header_bytes.len()).map_err(|e| Error::Config(e.to_string()))?;
    let mut out = Vec::with_capacity(size_of::<u64>() + header_bytes.len() + offset);
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(&header_bytes);
    for (_, _, data) in entries {
        out.extend_from_slice(bytemuck::cast_slice::<f32, u8>(data));
    }
    std::fs::write(path, &out).map_err(Error::Io)
}

fn mtp_module_to_entries(
    mtp: &MtpModule,
    names: &MtpTensorNames,
) -> Vec<(String, Vec<usize>, Vec<f32>)> {
    let d = mtp.config.d_model;
    let v = mtp.config.vocab_size;
    let inter = mtp.config.intermediate_size;
    vec![
        (names.enorm.clone(), vec![d], mtp.enorm.weight.clone()),
        (names.hnorm.clone(), vec![d], mtp.hnorm.weight.clone()),
        (
            names.eh_proj.clone(),
            vec![d, 2 * d],
            mtp.eh_proj.weight.clone(),
        ),
        (
            names.input_layernorm.clone(),
            vec![d],
            mtp.input_layernorm.weight.clone(),
        ),
        (names.q_proj.clone(), vec![d, d], mtp.q_proj.weight.clone()),
        (names.k_proj.clone(), vec![d, d], mtp.k_proj.weight.clone()),
        (names.v_proj.clone(), vec![d, d], mtp.v_proj.weight.clone()),
        (names.o_proj.clone(), vec![d, d], mtp.o_proj.weight.clone()),
        (
            names.post_attention_layernorm.clone(),
            vec![d],
            mtp.post_attention_layernorm.weight.clone(),
        ),
        (
            names.gate_proj.clone(),
            vec![inter, d],
            mtp.gate_proj.weight.clone(),
        ),
        (
            names.up_proj.clone(),
            vec![inter, d],
            mtp.up_proj.weight.clone(),
        ),
        (
            names.down_proj.clone(),
            vec![d, inter],
            mtp.down_proj.weight.clone(),
        ),
        (
            names.shared_head_norm.clone(),
            vec![d],
            mtp.shared_head_norm.weight.clone(),
        ),
        (
            names.embed_tokens.clone(),
            vec![v, d],
            mtp.embed_tokens.clone(),
        ),
        (
            names.lm_head.clone(),
            vec![v, d],
            mtp.lm_head.weight.clone(),
        ),
    ]
}

fn eval_engine_prefill_and_decode_parity(
    dev: &Arc<dyn ComputeDevice>,
    label: &str,
    tensors: &[SyntheticTensor],
    cfg_json: &serde_json::Value,
) -> flm_common::Result<(Vec<f32>, Vec<f32>)> {
    let dir = TempDir::new().map_err(Error::Io)?;
    write_balanced_checkpoint(dir.path(), cfg_json, tensors, TEST_SEED)?;
    let model = load_model_from_dir(Arc::clone(dev), dir.path())?;

    let mut cpu_state = SessionState::for_model(&model);
    cpu_state.force_cpu = true;
    let mut cpu_prefill = vec![0.0_f32; TEST_VOCAB];
    flm_quant::q8_act::with_exact_f32_activations(|| {
        prefill(
            &model,
            &PROMPT_TOKENS,
            &mut cpu_state,
            None,
            &mut cpu_prefill,
        )
    })?;

    let mut gpu_state = SessionState::for_model(&model);
    gpu_state.force_cpu = false;
    let mut gpu_prefill = vec![0.0_f32; TEST_VOCAB];
    prefill(
        &model,
        &PROMPT_TOKENS,
        &mut gpu_state,
        None,
        &mut gpu_prefill,
    )?;

    let prefill_diff = max_abs_diff(&cpu_prefill, &gpu_prefill);
    assert!(
        prefill_diff < TOL_ENGINE_GPU_PARITY,
        "{label}: batched GPU prefill vs CPU prefill diverged: max_abs_diff={prefill_diff}"
    );

    let mut cpu_decode = vec![0.0_f32; TEST_VOCAB];
    let mut gpu_decode = vec![0.0_f32; TEST_VOCAB];
    flm_quant::q8_act::with_exact_f32_activations(|| {
        decode_step(&model, FOLLOWUP_TOKEN, &mut cpu_state, &mut cpu_decode)
    })?;
    decode_step(&model, FOLLOWUP_TOKEN, &mut gpu_state, &mut gpu_decode)?;

    let decode_diff = max_abs_diff(&cpu_decode, &gpu_decode);
    assert!(
        decode_diff < TOL_ENGINE_GPU_PARITY,
        "{label}: GPU decode_step vs CPU decode_step diverged: max_abs_diff={decode_diff}"
    );

    Ok((gpu_prefill, gpu_decode))
}

#[test]
fn test_engine_batched_gpu_prefill_and_decode_parity_for_multipliers_and_nope()
-> flm_common::Result<()> {
    let _guard = flm_testkit::gpu::serial_guard();
    let vk =
        Arc::new(Context::new().expect("physical Vulkan GPU required for L179.C engine parity"));
    println!(
        "[L179.C Engine] Active Vulkan compute device: {}",
        vk.device_info().name
    );
    let dev: Arc<dyn ComputeDevice> = vk;

    let mut four_layer = TinyLlamaSpec::new(LlamaVariant::Llama);
    four_layer.num_layers = 4;
    four_layer.hidden_size = TEST_HIDDEN;
    four_layer.intermediate_size = TEST_INTER;
    four_layer.vocab_size = TEST_VOCAB;
    four_layer.quant = QuantScheme::Affine4Bit {
        group_size: TEST_GROUP_SIZE,
    };
    let tensors = four_layer.build_tensors();

    // 1. Isolated `residual_multiplier = 0.25` vs `1.0` (`embedding_multiplier = 1.0`, `logit_scale = 1.0`).
    let granite_unit_cfg = json!({
        "architectures": ["GraniteForCausalLM"], "model_type": "granite",
        "hidden_size": TEST_HIDDEN, "intermediate_size": TEST_INTER,
        "num_attention_heads": TEST_HEADS, "num_key_value_heads": TEST_KV_HEADS,
        "head_dim": TEST_HEAD_DIM, "num_hidden_layers": 4, "vocab_size": TEST_VOCAB,
        "max_position_embeddings": 512, "rms_norm_eps": 1e-5, "rope_theta": 10_000.0,
        "tie_word_embeddings": false,
        "embedding_multiplier": 1.0, "residual_multiplier": 1.0, "logits_scaling": 1.0,
        "quantization_config": { "quant_method": "affine", "bits": 4, "group_size": TEST_GROUP_SIZE }
    });
    let granite_isolated_res_cfg = json!({
        "architectures": ["GraniteForCausalLM"], "model_type": "granite",
        "hidden_size": TEST_HIDDEN, "intermediate_size": TEST_INTER,
        "num_attention_heads": TEST_HEADS, "num_key_value_heads": TEST_KV_HEADS,
        "head_dim": TEST_HEAD_DIM, "num_hidden_layers": 4, "vocab_size": TEST_VOCAB,
        "max_position_embeddings": 512, "rms_norm_eps": 1e-5, "rope_theta": 10_000.0,
        "tie_word_embeddings": false,
        "embedding_multiplier": 1.0, "residual_multiplier": ISOLATED_RESIDUAL_MULT, "logits_scaling": 1.0,
        "quantization_config": { "quant_method": "affine", "bits": 4, "group_size": TEST_GROUP_SIZE }
    });

    let (unit_pre, unit_dec) = eval_engine_prefill_and_decode_parity(
        &dev,
        "granite_unit_baseline",
        &tensors,
        &granite_unit_cfg,
    )?;
    let (iso_res_pre, iso_res_dec) = eval_engine_prefill_and_decode_parity(
        &dev,
        "granite_isolated_residual_025",
        &tensors,
        &granite_isolated_res_cfg,
    )?;
    assert!(
        max_abs_diff(&iso_res_pre, &unit_pre) > MIN_NON_VACUOUS_LOGIT_DELTA,
        "isolated residual_multiplier prefill delta must exceed {MIN_NON_VACUOUS_LOGIT_DELTA}"
    );
    assert!(
        max_abs_diff(&iso_res_dec, &unit_dec) > MIN_NON_VACUOUS_LOGIT_DELTA,
        "isolated residual_multiplier decode_step delta must exceed {MIN_NON_VACUOUS_LOGIT_DELTA}"
    );

    // 2. Combined Granite, Cohere-2, and MiniCPM multipliers.
    for (label, cfg) in [
        (
            "granite_batched",
            json!({
                "architectures": ["GraniteForCausalLM"], "model_type": "granite",
                "hidden_size": TEST_HIDDEN, "intermediate_size": TEST_INTER,
                "num_attention_heads": TEST_HEADS, "num_key_value_heads": TEST_KV_HEADS,
                "head_dim": TEST_HEAD_DIM, "num_hidden_layers": 4, "vocab_size": TEST_VOCAB,
                "max_position_embeddings": 512, "rms_norm_eps": 1e-5, "rope_theta": 10_000.0,
                "tie_word_embeddings": false,
                "embedding_multiplier": 12.0, "residual_multiplier": 0.22,
                "attention_multiplier": 0.031_25, "logits_scaling": 8.0,
                "quantization_config": { "quant_method": "affine", "bits": 4, "group_size": TEST_GROUP_SIZE }
            }),
        ),
        (
            "cohere2_batched",
            json!({
                "architectures": ["Cohere2ForCausalLM"], "model_type": "cohere2",
                "hidden_size": TEST_HIDDEN, "intermediate_size": TEST_INTER,
                "num_attention_heads": TEST_HEADS, "num_key_value_heads": TEST_KV_HEADS,
                "head_dim": TEST_HEAD_DIM, "num_hidden_layers": 4, "vocab_size": TEST_VOCAB,
                "max_position_embeddings": 512, "rms_norm_eps": 1e-5, "rope_theta": 10_000.0,
                "tie_word_embeddings": false, "logit_scale": 0.125,
                "quantization_config": { "quant_method": "affine", "bits": 4, "group_size": TEST_GROUP_SIZE }
            }),
        ),
        (
            "minicpm_batched",
            json!({
                "architectures": ["MiniCPMForCausalLM"], "model_type": "minicpm",
                "hidden_size": TEST_HIDDEN, "intermediate_size": TEST_INTER,
                "num_attention_heads": TEST_HEADS, "num_key_value_heads": TEST_KV_HEADS,
                "head_dim": TEST_HEAD_DIM, "num_hidden_layers": 4, "vocab_size": TEST_VOCAB,
                "max_position_embeddings": 512, "rms_norm_eps": 1e-5, "rope_theta": 10_000.0,
                "tie_word_embeddings": false,
                "scale_emb": 12.0, "scale_depth": 0.5, "dim_model_base": 32,
                "quantization_config": { "quant_method": "affine", "bits": 4, "group_size": TEST_GROUP_SIZE }
            }),
        ),
    ] {
        let (pre_l, dec_l) = eval_engine_prefill_and_decode_parity(&dev, label, &tensors, &cfg)?;
        assert!(max_abs_diff(&pre_l, &unit_pre) > MIN_NON_VACUOUS_LOGIT_DELTA);
        assert!(max_abs_diff(&dec_l, &unit_dec) > MIN_NON_VACUOUS_LOGIT_DELTA);
    }

    // 3. Multi-position `NoPE` (SmolLM3 periodic, SmolLM3 all-NoPE, Llama-4 without SWA) and
    //    `partial_rotary_factor = 0.5` vs full `Rotary` on identical weights (`rope_theta = 16.0`).
    let (rot_pre, rot_dec) = eval_engine_prefill_and_decode_parity(
        &dev,
        "smollm3_rotary_baseline",
        &tensors,
        &json!({
            "architectures": ["SmolLM3ForCausalLM"], "model_type": "smollm3",
            "hidden_size": TEST_HIDDEN, "intermediate_size": TEST_INTER,
            "num_attention_heads": TEST_HEADS, "num_key_value_heads": TEST_KV_HEADS,
            "head_dim": TEST_HEAD_DIM, "num_hidden_layers": 4, "vocab_size": TEST_VOCAB,
            "max_position_embeddings": 512, "rms_norm_eps": 1e-5, "rope_theta": FAST_ROPE_THETA,
            "no_rope_layer_interval": 0, "tie_word_embeddings": false,
            "quantization_config": { "quant_method": "affine", "bits": 4, "group_size": TEST_GROUP_SIZE }
        }),
    )?;
    let (per_pre, per_dec) = eval_engine_prefill_and_decode_parity(
        &dev,
        "smollm3_periodic_nope_batched",
        &tensors,
        &json!({
            "architectures": ["SmolLM3ForCausalLM"], "model_type": "smollm3",
            "hidden_size": TEST_HIDDEN, "intermediate_size": TEST_INTER,
            "num_attention_heads": TEST_HEADS, "num_key_value_heads": TEST_KV_HEADS,
            "head_dim": TEST_HEAD_DIM, "num_hidden_layers": 4, "vocab_size": TEST_VOCAB,
            "max_position_embeddings": 512, "rms_norm_eps": 1e-5, "rope_theta": FAST_ROPE_THETA,
            "no_rope_layer_interval": 2, "tie_word_embeddings": false,
            "quantization_config": { "quant_method": "affine", "bits": 4, "group_size": TEST_GROUP_SIZE }
        }),
    )?;
    let (all_pre, all_dec) = eval_engine_prefill_and_decode_parity(
        &dev,
        "smollm3_all_nope_batched",
        &tensors,
        &json!({
            "architectures": ["SmolLM3ForCausalLM"], "model_type": "smollm3",
            "hidden_size": TEST_HIDDEN, "intermediate_size": TEST_INTER,
            "num_attention_heads": TEST_HEADS, "num_key_value_heads": TEST_KV_HEADS,
            "head_dim": TEST_HEAD_DIM, "num_hidden_layers": 4, "vocab_size": TEST_VOCAB,
            "max_position_embeddings": 512, "rms_norm_eps": 1e-5, "rope_theta": FAST_ROPE_THETA,
            "no_rope_layer_interval": 1, "tie_word_embeddings": false,
            "quantization_config": { "quant_method": "affine", "bits": 4, "group_size": TEST_GROUP_SIZE }
        }),
    )?;
    let (l4_pre, l4_dec) = eval_engine_prefill_and_decode_parity(
        &dev,
        "llama4_nope_no_swa_batched",
        &tensors,
        &json!({
            "architectures": ["Llama4ForCausalLM"], "model_type": "llama4",
            "hidden_size": TEST_HIDDEN, "intermediate_size": TEST_INTER,
            "num_attention_heads": TEST_HEADS, "num_key_value_heads": TEST_KV_HEADS,
            "head_dim": TEST_HEAD_DIM, "num_hidden_layers": 4, "vocab_size": TEST_VOCAB,
            "max_position_embeddings": 512, "rms_norm_eps": 1e-5, "rope_theta": FAST_ROPE_THETA,
            "no_rope_layer_interval": 2, "tie_word_embeddings": false,
            "quantization_config": { "quant_method": "affine", "bits": 4, "group_size": TEST_GROUP_SIZE }
        }),
    )?;
    let (half_pre, half_dec) = eval_engine_prefill_and_decode_parity(
        &dev,
        "qwen2_partial_rotary_half_batched",
        &tensors,
        &json!({
            "architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2",
            "hidden_size": TEST_HIDDEN, "intermediate_size": TEST_INTER,
            "num_attention_heads": TEST_HEADS, "num_key_value_heads": TEST_KV_HEADS,
            "head_dim": TEST_HEAD_DIM, "num_hidden_layers": 4, "vocab_size": TEST_VOCAB,
            "max_position_embeddings": 512, "rms_norm_eps": 1e-5,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": FAST_ROPE_THETA,
                "partial_rotary_factor": PARTIAL_ROTARY_HALF
            },
            "tie_word_embeddings": false,
            "quantization_config": { "quant_method": "affine", "bits": 4, "group_size": TEST_GROUP_SIZE }
        }),
    )?;

    for (label, a, b) in [
        ("smollm3_periodic prefill vs rotary", &per_pre, &rot_pre),
        ("smollm3_periodic decode vs rotary", &per_dec, &rot_dec),
        ("smollm3_all_nope prefill vs rotary", &all_pre, &rot_pre),
        ("smollm3_all_nope decode vs rotary", &all_dec, &rot_dec),
        ("llama4_no_swa prefill vs rotary", &l4_pre, &rot_pre),
        ("llama4_no_swa decode vs rotary", &l4_dec, &rot_dec),
        ("partial_rotary prefill vs rotary", &half_pre, &rot_pre),
        ("partial_rotary decode vs rotary", &half_dec, &rot_dec),
        ("partial_rotary prefill vs all_nope", &half_pre, &all_pre),
        ("partial_rotary decode vs all_nope", &half_dec, &all_dec),
    ] {
        let delta = max_abs_diff(a, b);
        assert!(
            delta > MIN_NON_VACUOUS_LOGIT_DELTA,
            "{label}: expected GPU logit divergence > {MIN_NON_VACUOUS_LOGIT_DELTA}, got {delta}"
        );
    }

    Ok(())
}

#[test]
fn test_speculative_dispatch_resolves_qwen_and_bailing_checkpoint_mtp() -> flm_common::Result<()> {
    let dev: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());

    let mut two_layer = TinyLlamaSpec::new(LlamaVariant::Llama);
    two_layer.num_layers = 2;
    two_layer.hidden_size = TEST_HIDDEN;
    two_layer.intermediate_size = TEST_INTER;
    two_layer.vocab_size = TEST_VOCAB;
    two_layer.quant = QuantScheme::Affine4Bit {
        group_size: TEST_GROUP_SIZE,
    };
    let tensors = two_layer.build_tensors();

    let mtp_cfg = MtpConfig {
        d_model: TEST_HIDDEN,
        vocab_size: TEST_VOCAB,
        num_heads: TEST_HEADS,
        intermediate_size: TEST_INTER,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
    };
    let seeded_mtp = MtpModule::seeded_with_config(mtp_cfg, MTP_SEED);

    // 1. Qwen3 MTP resolution via `extract_qwen_mtp_module`.
    let qwen_dir = TempDir::new().expect("tempdir");
    let qwen_cfg = json!({
        "architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2",
        "hidden_size": TEST_HIDDEN, "intermediate_size": TEST_INTER,
        "num_attention_heads": TEST_HEADS, "num_key_value_heads": TEST_KV_HEADS,
        "head_dim": TEST_HEAD_DIM, "num_hidden_layers": 2, "vocab_size": TEST_VOCAB,
        "max_position_embeddings": 512, "rms_norm_eps": 1e-6, "rope_theta": 10_000.0,
        "mtp_num_hidden_layers": 1, "tie_word_embeddings": false,
        "quantization_config": { "quant_method": "affine", "bits": 4, "group_size": TEST_GROUP_SIZE }
    });
    write_balanced_checkpoint(qwen_dir.path(), &qwen_cfg, &tensors, TEST_SEED)?;
    let qwen_model = load_model_from_dir(Arc::clone(&dev), qwen_dir.path())?;

    // Missing `mtp.*` tensors must fail loudly with `Error::MissingTensor`.
    assert!(matches!(
        resolve_checkpoint_mtp_drafter(&qwen_model),
        Err(Error::MissingTensor(_))
    ));

    let qwen_mtp_entries = mtp_module_to_entries(&seeded_mtp, &MtpTensorNames::for_qwen_mtp());
    write_f32_safetensors(&qwen_dir.path().join("mtp.safetensors"), &qwen_mtp_entries)?;
    assert!(load_checkpoint_mtp_drafter(&qwen_model)?.has_attached_mtp());
    let mut qwen_drafter = resolve_checkpoint_mtp_drafter(&qwen_model)?;
    assert!(qwen_drafter.has_attached_mtp());
    let drafted_q = qwen_drafter.draft_chained_mtp(&vec![0.25_f32; TEST_HIDDEN], 7, 2);
    assert_eq!(drafted_q.len(), 2);

    // 2. NextN MTP resolution via `BailingConfig::build_mtp_module`.
    let nextn_dir = TempDir::new().expect("tempdir");
    let nextn_cfg = json!({
        "architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2",
        "hidden_size": TEST_HIDDEN, "intermediate_size": TEST_INTER,
        "num_attention_heads": TEST_HEADS, "num_key_value_heads": TEST_KV_HEADS,
        "head_dim": TEST_HEAD_DIM, "num_hidden_layers": 2, "vocab_size": TEST_VOCAB,
        "max_position_embeddings": 512, "rms_norm_eps": 1e-6, "rope_theta": 10_000.0,
        "num_nextn_predict_layers": 1, "tie_word_embeddings": false,
        "quantization_config": { "quant_method": "affine", "bits": 4, "group_size": TEST_GROUP_SIZE }
    });
    write_balanced_checkpoint(nextn_dir.path(), &nextn_cfg, &tensors, TEST_SEED)?;
    let nextn_model = load_model_from_dir(dev, nextn_dir.path())?;
    assert!(matches!(
        resolve_checkpoint_mtp_drafter(&nextn_model),
        Err(Error::MissingTensor(_))
    ));

    let nextn_entries = mtp_module_to_entries(&seeded_mtp, &MtpTensorNames::for_nextn_layer(2));
    write_f32_safetensors(&nextn_dir.path().join("mtp.safetensors"), &nextn_entries)?;
    let mut nextn_drafter = resolve_checkpoint_mtp_drafter(&nextn_model)?;
    assert!(nextn_drafter.has_attached_mtp());
    let drafted_n = nextn_drafter.draft_chained_mtp(&vec![0.25_f32; TEST_HIDDEN], 7, 2);
    assert_eq!(drafted_n, drafted_q);

    Ok(())
}

fn write_high_contrast_f32_checkpoint(
    dir: &Path,
    config_json: &str,
    tensors: &[SyntheticTensor],
    seed: u64,
) {
    write_synthetic_checkpoint(dir, config_json, tensors).expect("write base f32 checkpoint");
    let st_path = dir.join("model.safetensors");
    let raw = std::fs::read(&st_path).expect("read base safetensors");
    let header_len = usize::try_from(u64::from_le_bytes(
        raw[..8].try_into().expect("8-byte header length"),
    ))
    .expect("header_len fits usize");
    let header: serde_json::Value =
        serde_json::from_slice(&raw[8..8 + header_len]).expect("parse safetensors header");
    let mut patched = raw;
    let payload_base = 8 + header_len;
    for tensor in tensors {
        assert_eq!(tensor.dtype, DType::F32, "expected F32 tensor");
        let offsets = header[&tensor.name]["data_offsets"]
            .as_array()
            .expect("data_offsets array");
        let start = payload_base + usize::try_from(offsets[0].as_u64().expect("start")).expect("s");
        let end = payload_base + usize::try_from(offsets[1].as_u64().expect("end")).expect("e");
        let is_norm = tensor.name.contains("norm");
        let mut state = seed
            ^ tensor
                .name
                .bytes()
                .fold(0xCBF2_9CE4_8422_2325_u64, |acc, b| {
                    (acc ^ u64::from(b)).wrapping_mul(0x0100_0000_01B3)
                });
        for chunk in patched[start..end].as_chunks_mut::<4>().0 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let [_, _, _, _, _, b5, b6, b7] = state.to_le_bytes();
            let raw24 = f32::from(u16::from_le_bytes([b6, b7])) * 256.0_f32 + f32::from(b5);
            let unit = (raw24 - 8_388_608.0_f32) / 8_388_608.0_f32;
            let val = if is_norm {
                1.0_f32 + 0.15_f32 * unit
            } else {
                0.42_f32 * unit
            };
            chunk.copy_from_slice(&val.to_le_bytes());
        }
    }
    std::fs::write(&st_path, patched).expect("overwrite high-contrast f32 safetensors");
}

fn shared_vulkan_device() -> Arc<dyn ComputeDevice> {
    static SHARED_VK: std::sync::OnceLock<Arc<dyn ComputeDevice>> = std::sync::OnceLock::new();
    let dev = SHARED_VK.get_or_init(|| {
        drop(flm_common::parallelism::reconfigure_global_cpu_thread_pool(
            4,
        ));
        let ctx = Arc::new(
            Context::new().expect("physical Vulkan GPU required for L179.C engine parity"),
        );
        println!(
            "[L179.C Engine] Active Vulkan compute device: {}",
            ctx.device_info().name
        );
        ctx
    });
    Arc::clone(dev)
}

#[test]
fn test_engine_state_machine_mamba2_and_rwkv7_vulkan_gpu_vs_cpu_parity() -> flm_common::Result<()> {
    let _guard = flm_testkit::gpu::serial_guard();
    let dev = shared_vulkan_device();

    let prompt = [2_u32, 7, 13, 29];
    let decode_tokens = [41_u32, 53, 67];

    for family in [SmokeArchFamily::Mamba2, SmokeArchFamily::Rwkv] {
        let smoke = SmokeCheckpointSpec::new(family).with_seed(TEST_SEED);
        let dir = TempDir::new().expect("tempdir recurrent engine");
        let f32_smoke_tensors: Vec<SyntheticTensor> = smoke
            .build_tensors()
            .into_iter()
            .map(|mut t| {
                t.dtype = DType::F32;
                t
            })
            .collect();
        write_high_contrast_f32_checkpoint(
            dir.path(),
            &smoke.config_json_string(),
            &f32_smoke_tensors,
            TEST_SEED,
        );
        let model = load_model_from_dir(Arc::clone(&dev), dir.path())?;
        assert!(
            model.has_pure_recurrent_layers(),
            "{family:?}: model must report has_pure_recurrent_layers() == true"
        );

        let vocab = model.config.vocab_size;
        let mut cpu_state = SessionState::for_model(&model);
        cpu_state.force_cpu = true;
        let mut gpu_state = SessionState::for_model(&model);
        gpu_state.force_cpu = false;

        let mut cpu_logits = vec![0.0_f32; vocab];
        let mut gpu_logits = vec![0.0_f32; vocab];

        DecodeStateMachine::prefill(&model, &prompt, &mut cpu_state, &mut cpu_logits)?;
        DecodeStateMachine::prefill(&model, &prompt, &mut gpu_state, &mut gpu_logits)?;

        assert!(
            gpu_state.model_state.has_device_allocation(),
            "{family:?}: StateMachine GPU prefill must allocate persistent Vulkan recurrent state"
        );
        assert_eq!(cpu_state.step, prompt.len());
        assert_eq!(gpu_state.step, prompt.len());
        let prefill_diff = max_abs_diff(&cpu_logits, &gpu_logits);
        assert!(
            prefill_diff < TOL_F32_ENGINE_GPU_PARITY,
            "{family:?}: StateMachine GPU vs CPU prefill diverged: max_abs_diff={prefill_diff}"
        );

        // Prove recurrent state persisted across prefill -> first decode step (differs from fresh un-prefilled state).
        let mut fresh_state = SessionState::for_model(&model);
        fresh_state.force_cpu = true;
        let mut fresh_step0_logits = vec![0.0_f32; vocab];
        decode_step(
            &model,
            decode_tokens[0],
            &mut fresh_state,
            &mut fresh_step0_logits,
        )?;

        for (step_idx, &tok) in decode_tokens.iter().enumerate() {
            decode_step(&model, tok, &mut cpu_state, &mut cpu_logits)?;
            let sm = DecodeStateMachine::new(&model, tok, &mut gpu_state, &mut gpu_logits)?;
            assert!(
                !sm.is_cpu_fallback,
                "{family:?}: DecodeStateMachine must execute on Vulkan GPU, not CPU fallback"
            );
            assert!(sm.is_done());
            drop(sm);
            let step_diff = max_abs_diff(&cpu_logits, &gpu_logits);
            assert!(
                step_diff < TOL_F32_ENGINE_GPU_PARITY,
                "{family:?} decode step {step_idx}: GPU vs CPU diverged: max_abs_diff={step_diff}"
            );
            if step_idx == 0 {
                let persist_delta = max_abs_diff(&gpu_logits, &fresh_step0_logits);
                assert!(
                    persist_delta > MIN_ISOLATED_SENSITIVITY_DELTA,
                    "{family:?}: prefill state must persist into step-0 decode (delta={persist_delta})"
                );
            }
        }
    }

    Ok(())
}
