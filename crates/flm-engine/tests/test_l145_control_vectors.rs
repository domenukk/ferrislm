// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L145.D.1`: Control vectors (Representation Engineering / Activation Steering,
//! `docs/design/llama_cpp_parity_ecosystem.md` §6.1, §6.3).
//!
//! Verifies:
//! 1. Loading GGUF (`direction.<l>`) and `SafeTensors` (`direction.<l>`) control-vector files,
//!    scaling and summing multiple vectors into `[num_layers, hidden_size]`, uploading once to
//!    device memory, and failing with `Error::InvalidShape` on `hidden_size` mismatch.
//! 2. Zero-scaled control vectors leave prefill and decode logits bit-identical to no control vector.
//! 3. Small scales act linearly on per-layer residuals and output logits.
//! 4. Layers outside `control_vector_layers = [start, end]` are untouched.
//! 5. Gate R: applying `direction.<l>` one layer late fails the per-layer activation assertion.
#![cfg(test)]

use std::{collections::BTreeMap, path::Path, sync::Arc};

use flm_common::{DType, Error, GenerationConfig, Result, Shape};
use flm_config::{AdaptersConfig, ControlVectorEntryConfig, FlmConfig};
use flm_engine::{
    ControlVectorBuffer, ControlVectorLayerRange, ControlVectorSpec, Engine, ModelConfig,
    SessionState,
    control_vector::{
        apply_layer_epilogue_add_rmsnorm, forward_with_control_vectors,
        forward_with_control_vectors_and_layer_residuals,
    },
    decode_step,
};
use flm_model::{
    MlpModule,
    model::{Model, ModelState},
    modules::{dense_mlp::DenseMlp, linear::QuantLinear, norm::RmsNorm},
};
use flm_ops::{
    CpuDevice,
    kernels::norm::{add_rmsnorm, add_rmsnorm_cpu},
};
use flm_safetensors::{
    DeclaredTensor, GGUF_DEFAULT_ALIGNMENT, GgufTensorType, SafeTensorsWriter, build_gguf_v3_bytes,
};
use flm_tokenizer::{BpeTokenizer, Tokenizer};
use gpu_compute::ComputeDevice;

const TEST_HIDDEN_SIZE: usize = 64;
const TEST_INTERMEDIATE_SIZE: usize = 128;
const TEST_VOCAB_SIZE: usize = 64;
const TEST_NUM_LAYERS: usize = 4;
const TEST_QUANT_GROUP_SIZE: usize = 16;

fn usize_to_u32(val: usize) -> Result<u32> {
    u32::try_from(val).map_err(|e| Error::InvalidShape(format!("u32 conversion failed: {e}")))
}

fn usize_to_u16(val: usize) -> Result<u16> {
    u16::try_from(val).map_err(|e| Error::InvalidShape(format!("u16 conversion failed: {e}")))
}

fn usize_to_u64(val: usize) -> Result<u64> {
    u64::try_from(val).map_err(|e| Error::InvalidShape(format!("u64 conversion failed: {e}")))
}

fn test_dense_model_config(
    num_layers: usize,
    hidden_size: usize,
    vocab_size: usize,
) -> Result<ModelConfig> {
    let json = format!(
        r#"{{
            "eos_token_id": {},
            "first_k_dense_replace": {},
            "head_dim": 64,
            "hidden_act": "silu",
            "hidden_size": {},
            "intermediate_size": {},
            "layer_group_size": 1,
            "max_position_embeddings": 128,
            "moe_intermediate_size": 64,
            "moe_shared_expert_intermediate_size": 64,
            "n_group": 1,
            "num_attention_heads": 1,
            "num_experts": 2,
            "num_experts_per_tok": 1,
            "num_hidden_layers": {},
            "num_key_value_heads": 1,
            "qk_head_dim": 64,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "rotary_dim": 64,
            "routed_scaling_factor": 1.0,
            "score_function": "sigmoid",
            "topk_group": 1,
            "topk_method": "greedy",
            "v_head_dim": 64,
            "vocab_size": {}
        }}"#,
        vocab_size.saturating_sub(1),
        num_layers,
        hidden_size,
        TEST_INTERMEDIATE_SIZE,
        num_layers,
        vocab_size
    );
    ModelConfig::from_json_str(&json)
}

/// Build a deterministic 4-bit affine `QuantLinear` with non-uniform zero-centered weights so
/// embeddings, dense MLP layers, and `lm_head` are sensitive to every hidden dimension.
fn make_patterned_quant_linear(
    in_features: usize,
    out_features: usize,
    group_size: usize,
    seed: u32,
    scale_val: f32,
) -> Result<QuantLinear> {
    let words_per_row = in_features.div_euclid(8);
    let groups_per_row = in_features.div_euclid(group_size);
    let mut w_q = vec![0u32; out_features * words_per_row];
    for r in 0..out_features {
        let r_u32 = usize_to_u32(r)?;
        for w in 0..words_per_row {
            let w_u32 = usize_to_u32(w)?;
            let mut packed = 0u32;
            for k in 0..8u32 {
                let col = w_u32 * 8 + k;
                let mix = r_u32
                    .wrapping_mul(31)
                    .wrapping_add(col.wrapping_mul(17))
                    .wrapping_add(seed.wrapping_mul(13));
                let nibble = (mix ^ (mix >> 3)) & 0x0F;
                packed |= nibble << (k * 4);
            }
            w_q[r * words_per_row + w] = packed;
        }
    }
    let scale_bf16 = half::bf16::from_f32(scale_val);
    let bias_bf16 = half::bf16::from_f32(-7.5 * scale_val);
    let scales = vec![scale_bf16; out_features * groups_per_row];
    let biases = vec![bias_bf16; out_features * groups_per_row];
    Ok(QuantLinear::new(
        in_features,
        out_features,
        group_size,
        w_q,
        scales,
        biases,
    ))
}

/// Construct a deterministic test `Engine` whose embeddings, per-layer MLPs, norms, and `lm_head`
/// have distinct, non-degenerate weights.
fn build_patterned_engine(config: &ModelConfig) -> Result<Engine> {
    let device: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let mut model = Model::zeros(Arc::clone(&device), config);
    let hidden = config.hidden_size;
    let inter = config.intermediate_size;
    let vocab = config.vocab_size;

    model.word_embeddings =
        make_patterned_quant_linear(hidden, vocab, TEST_QUANT_GROUP_SIZE, 101, 0.05)?;
    model.lm_head = make_patterned_quant_linear(hidden, vocab, TEST_QUANT_GROUP_SIZE, 202, 0.08)?;

    let mut norm_weights = Vec::with_capacity(hidden);
    for i in 0..hidden {
        let i_f32 = f32::from(usize_to_u16(i)?);
        norm_weights.push(0.85 + 0.005 * i_f32);
    }
    model.norm = RmsNorm::new(hidden, 1e-5, norm_weights);

    for (idx, layer) in model.layers.iter_mut().enumerate() {
        let seed_base = usize_to_u32((idx + 1) * 100)?;
        let gate =
            make_patterned_quant_linear(hidden, inter, TEST_QUANT_GROUP_SIZE, seed_base + 1, 0.02)?;
        let up =
            make_patterned_quant_linear(hidden, inter, TEST_QUANT_GROUP_SIZE, seed_base + 2, 0.02)?;
        let down =
            make_patterned_quant_linear(inter, hidden, TEST_QUANT_GROUP_SIZE, seed_base + 3, 0.02)?;
        layer.mlp = MlpModule::Dense(Box::new(DenseMlp::new(gate, up, down)));
    }

    let tokenizer: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());
    Engine::new(Arc::new(model), tokenizer, GenerationConfig::default())
}

fn write_gguf_control_vector_file(path: &Path, directions: &[(usize, Vec<f32>)]) -> Result<()> {
    let mut names = Vec::with_capacity(directions.len());
    let mut shapes = Vec::with_capacity(directions.len());
    let mut payloads = Vec::with_capacity(directions.len());

    for (layer_idx, values) in directions {
        names.push(format!("direction.{layer_idx}"));
        shapes.push([usize_to_u64(values.len())?]);
        payloads.push(bytemuck::cast_slice::<f32, u8>(values).to_vec());
    }

    let mut entries = Vec::with_capacity(directions.len());
    for i in 0..directions.len() {
        entries.push((
            names[i].as_str(),
            shapes[i].as_slice(),
            GgufTensorType::F32,
            payloads[i].as_slice(),
        ));
    }

    let gguf_bytes = build_gguf_v3_bytes(&[], &entries, GGUF_DEFAULT_ALIGNMENT)?;
    std::fs::write(path, gguf_bytes)?;
    Ok(())
}

fn write_safetensors_control_vector_file(
    path: &Path,
    directions: &[(usize, Vec<f32>)],
) -> Result<()> {
    let mut declarations = Vec::with_capacity(directions.len());
    let mut payloads = Vec::with_capacity(directions.len());

    for (layer_idx, values) in directions {
        let name = format!("direction.{layer_idx}");
        let decl = DeclaredTensor::new(name.clone(), DType::F32, Shape::from([values.len()]))?;
        declarations.push(decl);
        payloads.push((name, bytemuck::cast_slice::<f32, u8>(values).to_vec()));
    }

    let mut writer = SafeTensorsWriter::new(Vec::new(), declarations, BTreeMap::new())?;
    for (name, data) in &payloads {
        writer.write_tensor(name, data)?;
    }
    let (bytes, _receipt) = writer.finish_into_inner()?;
    std::fs::write(path, bytes)?;
    Ok(())
}

fn make_direction_vector(hidden_size: usize, layer_idx: usize, freq: f32) -> Result<Vec<f32>> {
    let l_f = f32::from(usize_to_u16(layer_idx + 1)?);
    let mut out = Vec::with_capacity(hidden_size);
    for i in 0..hidden_size {
        let i_f = f32::from(usize_to_u16(i)?);
        out.push(((i_f * freq + l_f * 0.37).sin()) * 0.5);
    }
    Ok(out)
}

#[test]
fn test_gguf_and_safetensors_loading_summation_device_upload_and_shape_mismatch() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let gguf_path = tmp.path().join("honesty.gguf");
    let st_path = tmp.path().join("conciseness.safetensors");
    let bad_gguf_path = tmp.path().join("bad_dim.gguf");
    let bad_st_path = tmp.path().join("bad_dim.safetensors");

    let v_gguf_l1 = make_direction_vector(TEST_HIDDEN_SIZE, 1, 0.13)?;
    let v_gguf_l2 = make_direction_vector(TEST_HIDDEN_SIZE, 2, 0.29)?;
    write_gguf_control_vector_file(
        &gguf_path,
        &[(1, v_gguf_l1.clone()), (2, v_gguf_l2.clone())],
    )?;

    let v_st_l1 = make_direction_vector(TEST_HIDDEN_SIZE, 1, 0.41)?;
    let v_st_l3 = make_direction_vector(TEST_HIDDEN_SIZE, 3, 0.53)?;
    write_safetensors_control_vector_file(&st_path, &[(1, v_st_l1.clone()), (3, v_st_l3.clone())])?;

    let scale_gguf = 0.75f32;
    let scale_st = -0.40f32;
    let specs = vec![
        ControlVectorSpec::new(&gguf_path, scale_gguf),
        ControlVectorSpec::new(&st_path, scale_st),
    ];

    let cpu_device = CpuDevice::new();
    let buffer = ControlVectorBuffer::load_with_device(
        &cpu_device,
        &specs,
        TEST_NUM_LAYERS,
        TEST_HIDDEN_SIZE,
        None,
    )?;

    assert_eq!(buffer.num_layers(), TEST_NUM_LAYERS);
    assert_eq!(buffer.hidden_size(), TEST_HIDDEN_SIZE);
    assert!(!buffer.is_layer_active(0));
    assert!(buffer.is_layer_active(1));
    assert!(buffer.is_layer_active(2));
    assert!(buffer.is_layer_active(3));

    // Layer 0 was not present in either file -> zero-filled.
    let slice_0 = buffer
        .layer_slice(0)
        .ok_or_else(|| Error::Tensor("missing layer 0 slice".to_owned()))?;
    assert!(slice_0.iter().all(|&x| x.to_bits() == 0.0f32.to_bits()));

    // Layer 1 has contributions from both GGUF and SafeTensors: scale_gguf * v_gguf_l1 + scale_st * v_st_l1.
    let slice_1 = buffer
        .layer_vector(1)
        .ok_or_else(|| Error::Tensor("missing effective layer 1 slice".to_owned()))?;
    for i in 0..TEST_HIDDEN_SIZE {
        let expected = scale_gguf * v_gguf_l1[i] + scale_st * v_st_l1[i];
        assert!(
            (slice_1[i] - expected).abs() < 1e-6,
            "layer 1 dim {i}: got {}, expected {expected}",
            slice_1[i]
        );
    }

    // Layer 2 has only GGUF contribution.
    let slice_2 = buffer
        .layer_vector(2)
        .ok_or_else(|| Error::Tensor("missing effective layer 2 slice".to_owned()))?;
    for i in 0..TEST_HIDDEN_SIZE {
        let expected = scale_gguf * v_gguf_l2[i];
        assert!((slice_2[i] - expected).abs() < 1e-6);
    }

    // Layer 3 has only SafeTensors contribution.
    let slice_3 = buffer
        .layer_vector(3)
        .ok_or_else(|| Error::Tensor("missing effective layer 3 slice".to_owned()))?;
    for i in 0..TEST_HIDDEN_SIZE {
        let expected = scale_st * v_st_l3[i];
        assert!((slice_3[i] - expected).abs() < 1e-6);
    }

    // Device buffer was uploaded once and matches the host buffer byte-for-byte.
    let dev_buf = buffer
        .device_buffer()
        .ok_or_else(|| Error::Compute("expected uploaded device buffer".to_owned()))?;
    let mut readback = vec![0.0f32; TEST_NUM_LAYERS * TEST_HIDDEN_SIZE];
    dev_buf
        .read_into(&mut readback)
        .map_err(|e| Error::Compute(format!("device buffer readback failed: {e}")))?;
    assert_eq!(readback, buffer.as_slice());

    // Hidden-size mismatch in GGUF must fail with Error::InvalidShape.
    write_gguf_control_vector_file(&bad_gguf_path, &[(1, vec![1.0f32; TEST_HIDDEN_SIZE + 8])])?;
    let gguf_mismatch = ControlVectorBuffer::load(
        &[ControlVectorSpec::unscaled(&bad_gguf_path)],
        TEST_NUM_LAYERS,
        TEST_HIDDEN_SIZE,
        None,
    );
    assert!(
        matches!(gguf_mismatch, Err(Error::InvalidShape(_))),
        "expected Error::InvalidShape for GGUF hidden_size mismatch, got {gguf_mismatch:?}"
    );

    // Hidden-size mismatch in SafeTensors must fail with Error::InvalidShape.
    write_safetensors_control_vector_file(
        &bad_st_path,
        &[(1, vec![1.0f32; TEST_HIDDEN_SIZE - 4])],
    )?;
    let st_mismatch = ControlVectorBuffer::load(
        &[ControlVectorSpec::unscaled(&bad_st_path)],
        TEST_NUM_LAYERS,
        TEST_HIDDEN_SIZE,
        None,
    );
    assert!(
        matches!(st_mismatch, Err(Error::InvalidShape(_))),
        "expected Error::InvalidShape for SafeTensors hidden_size mismatch, got {st_mismatch:?}"
    );

    Ok(())
}

#[test]
fn test_zero_scaled_control_vector_is_bit_identical_to_none() -> Result<()> {
    let config = test_dense_model_config(TEST_NUM_LAYERS, TEST_HIDDEN_SIZE, TEST_VOCAB_SIZE)?;
    let mut engine = build_patterned_engine(&config)?;

    let tmp = tempfile::tempdir()?;
    let cv_path = tmp.path().join("nonzero_directions.gguf");
    let mut directions = Vec::with_capacity(TEST_NUM_LAYERS);
    for l in 0..TEST_NUM_LAYERS {
        directions.push((l, make_direction_vector(TEST_HIDDEN_SIZE, l, 0.23)?));
    }
    write_gguf_control_vector_file(&cv_path, &directions)?;

    let prompt_tokens = [2u32, 5u32, 9u32];
    let decode_token = 11u32;

    // 1. Baseline: no control vector attached.
    engine.set_control_vectors(None);
    let mut session_none = engine.create_session()?;
    let mut prefill_logits_none = vec![0.0f32; TEST_VOCAB_SIZE];
    let mut decode_logits_none = vec![0.0f32; TEST_VOCAB_SIZE];
    engine.prefill(
        &prompt_tokens,
        &mut session_none,
        None,
        &mut prefill_logits_none,
    )?;
    decode_step(
        &engine.model,
        decode_token,
        &mut session_none,
        &mut decode_logits_none,
    )?;

    // 2. Control vector loaded with scale = 0.0.
    let _loaded_zero =
        engine.load_control_vectors(&[ControlVectorSpec::new(&cv_path, 0.0)], None)?;
    let mut session_zero_scale = engine.create_session()?;
    let mut prefill_logits_zero = vec![0.0f32; TEST_VOCAB_SIZE];
    let mut decode_logits_zero = vec![0.0f32; TEST_VOCAB_SIZE];
    engine.prefill(
        &prompt_tokens,
        &mut session_zero_scale,
        None,
        &mut prefill_logits_zero,
    )?;
    decode_step(
        &engine.model,
        decode_token,
        &mut session_zero_scale,
        &mut decode_logits_zero,
    )?;

    assert_eq!(prefill_logits_none.len(), prefill_logits_zero.len());
    for (idx, (&a, &b)) in prefill_logits_none
        .iter()
        .zip(prefill_logits_zero.iter())
        .enumerate()
    {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "prefill logit[{idx}] not bit-identical for scale=0.0: {a} vs {b}"
        );
    }

    assert_eq!(decode_logits_none.len(), decode_logits_zero.len());
    for (idx, (&a, &b)) in decode_logits_none
        .iter()
        .zip(decode_logits_zero.iter())
        .enumerate()
    {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "decode logit[{idx}] not bit-identical for scale=0.0: {a} vs {b}"
        );
    }

    // 3. Also verify per-layer residuals are bit-identical for scale = 0.0.
    let zero_cv_buf = ControlVectorBuffer::load(
        &[ControlVectorSpec::new(&cv_path, 0.0)],
        TEST_NUM_LAYERS,
        TEST_HIDDEN_SIZE,
        None,
    )?;
    let mut state_none = ModelState::from_config(&config);
    let mut state_zero = ModelState::from_config(&config);
    let mut logits_direct_none = vec![0.0f32; TEST_VOCAB_SIZE];
    let mut logits_direct_zero = vec![0.0f32; TEST_VOCAB_SIZE];

    let res_none = forward_with_control_vectors_and_layer_residuals(
        &engine.model,
        &prompt_tokens,
        &mut state_none,
        Some(&mut logits_direct_none),
        None,
    )?;
    let res_zero = forward_with_control_vectors_and_layer_residuals(
        &engine.model,
        &prompt_tokens,
        &mut state_zero,
        Some(&mut logits_direct_zero),
        Some(&zero_cv_buf),
    )?;

    assert_eq!(res_none.len(), res_zero.len());
    for (layer_idx, (r_a, r_b)) in res_none.iter().zip(res_zero.iter()).enumerate() {
        for (dim, (&a, &b)) in r_a.iter().zip(r_b.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "layer {layer_idx} residual[{dim}] not bit-identical for scale=0.0"
            );
        }
    }

    Ok(())
}

#[test]
fn test_small_scales_act_linearly_on_residuals_and_logits() -> Result<()> {
    let config = test_dense_model_config(TEST_NUM_LAYERS, TEST_HIDDEN_SIZE, TEST_VOCAB_SIZE)?;
    let engine = build_patterned_engine(&config)?;

    let tmp = tempfile::tempdir()?;
    let cv_path = tmp.path().join("steering_last_layer.safetensors");
    let target_layer = TEST_NUM_LAYERS - 1;
    let v_dir = make_direction_vector(TEST_HIDDEN_SIZE, target_layer, 0.31)?;
    write_safetensors_control_vector_file(&cv_path, &[(target_layer, v_dir.clone())])?;

    let eval_at_scale = |scale: f32| -> Result<(Vec<Vec<f32>>, Vec<f32>)> {
        let cv = if scale == 0.0 {
            None
        } else {
            Some(ControlVectorBuffer::load(
                &[ControlVectorSpec::new(&cv_path, scale)],
                TEST_NUM_LAYERS,
                TEST_HIDDEN_SIZE,
                None,
            )?)
        };
        let mut state = ModelState::from_config(&config);
        let mut logits = vec![0.0f32; TEST_VOCAB_SIZE];
        let residuals = forward_with_control_vectors_and_layer_residuals(
            &engine.model,
            &[3u32],
            &mut state,
            Some(&mut logits),
            cv.as_ref(),
        )?;
        Ok((residuals, logits))
    };

    let s = 1.0e-3f32;
    let (res_base, logits_base) = eval_at_scale(0.0)?;
    let (res_scaled, logits_scaled) = eval_at_scale(s)?;
    let (res_doubled, logits_doubled) = eval_at_scale(2.0 * s)?;
    let (res_inverted, logits_inverted) = eval_at_scale(-s)?;

    // 1. Exact linear perturbation on target layer residual: h(s) - h(0) == s * v_dir.
    for i in 0..TEST_HIDDEN_SIZE {
        let diff_scaled = res_scaled[target_layer][i] - res_base[target_layer][i];
        let diff_doubled = res_doubled[target_layer][i] - res_base[target_layer][i];
        let diff_inverted = res_inverted[target_layer][i] - res_base[target_layer][i];
        let expected_s = s * v_dir[i];
        assert!(
            (diff_scaled - expected_s).abs() < 1e-6,
            "residual delta at s={s} dim {i}: got {diff_scaled}, expected {expected_s}"
        );
        assert!(
            (diff_doubled - 2.0 * expected_s).abs() < 1e-6,
            "residual delta at 2s dim {i}: got {diff_doubled}, expected {}",
            2.0 * expected_s
        );
        assert!(
            (diff_inverted + expected_s).abs() < 1e-6,
            "residual delta at -s dim {i}: got {diff_inverted}, expected {}",
            -expected_s
        );
    }

    // 2. First-order linearity on output logits for small s:
    //    logits(2s) - logits(0) ~= 2 * (logits(s) - logits(0))
    //    logits(-s) - logits(0) ~= -(logits(s) - logits(0))
    let pert_scaled: Vec<f32> = logits_scaled
        .iter()
        .zip(logits_base.iter())
        .map(|(&a, &b)| a - b)
        .collect();
    let pert_doubled: Vec<f32> = logits_doubled
        .iter()
        .zip(logits_base.iter())
        .map(|(&a, &b)| a - b)
        .collect();
    let pert_inverted: Vec<f32> = logits_inverted
        .iter()
        .zip(logits_base.iter())
        .map(|(&a, &b)| a - b)
        .collect();

    let mag_scaled: f32 = pert_scaled.iter().map(|&x| x * x).sum::<f32>().sqrt();
    let mag_doubled: f32 = pert_doubled.iter().map(|&x| x * x).sum::<f32>().sqrt();
    let mag_inverted: f32 = pert_inverted.iter().map(|&x| x * x).sum::<f32>().sqrt();

    assert!(
        mag_scaled > 1e-5,
        "expected non-zero logit perturbation norm for scale {s}, got {mag_scaled}"
    );
    let ratio_doubled = mag_doubled / mag_scaled;
    let ratio_inverted = mag_inverted / mag_scaled;
    assert!(
        (ratio_doubled - 2.0).abs() < 1e-2,
        "expected ||L(2s) - L(0)|| / ||L(s) - L(0)|| ~= 2.0, got {ratio_doubled}"
    );
    assert!(
        (ratio_inverted - 1.0).abs() < 1e-2,
        "expected ||L(-s) - L(0)|| / ||L(s) - L(0)|| ~= 1.0, got {ratio_inverted}"
    );

    let dot_doubled: f32 = pert_scaled
        .iter()
        .zip(pert_doubled.iter())
        .map(|(&a, &b)| a * b)
        .sum();
    let cos_doubled = dot_doubled / (mag_scaled * mag_doubled);
    assert!(
        cos_doubled > 0.9999,
        "expected collinearity between L(s)-L(0) and L(2s)-L(0), got cos={cos_doubled}"
    );

    let dot_inverted: f32 = pert_scaled
        .iter()
        .zip(pert_inverted.iter())
        .map(|(&a, &b)| a * b)
        .sum();
    let cos_inverted = dot_inverted / (mag_scaled * mag_inverted);
    assert!(
        cos_inverted < -0.9999,
        "expected opposite direction between L(s)-L(0) and L(-s)-L(0), got cos={cos_inverted}"
    );

    Ok(())
}

#[test]
fn test_control_vector_layer_range_leaves_outside_layers_untouched() -> Result<()> {
    let config = test_dense_model_config(TEST_NUM_LAYERS, TEST_HIDDEN_SIZE, TEST_VOCAB_SIZE)?;
    let engine = build_patterned_engine(&config)?;

    let tmp = tempfile::tempdir()?;
    let all_layers_path = tmp.path().join("all_layers.gguf");
    let subset_layers_path = tmp.path().join("subset_layers_1_2.gguf");

    let v0 = make_direction_vector(TEST_HIDDEN_SIZE, 0, 0.17)?;
    let v1 = make_direction_vector(TEST_HIDDEN_SIZE, 1, 0.23)?;
    let v2 = make_direction_vector(TEST_HIDDEN_SIZE, 2, 0.37)?;
    let v3 = make_direction_vector(TEST_HIDDEN_SIZE, 3, 0.47)?;

    write_gguf_control_vector_file(
        &all_layers_path,
        &[(0, v0), (1, v1.clone()), (2, v2.clone()), (3, v3)],
    )?;
    write_gguf_control_vector_file(&subset_layers_path, &[(1, v1), (2, v2)])?;

    let scale = 0.65f32;
    let range = ControlVectorLayerRange::new(1, 2)?;

    let buf_ranged = ControlVectorBuffer::load(
        &[ControlVectorSpec::new(&all_layers_path, scale)],
        TEST_NUM_LAYERS,
        TEST_HIDDEN_SIZE,
        Some(range),
    )?;

    // Layers 0 and 3 are outside [1, 2] -> must be inactive and zero-filled.
    assert!(!buf_ranged.is_layer_active(0));
    assert!(buf_ranged.is_layer_active(1));
    assert!(buf_ranged.is_layer_active(2));
    assert!(!buf_ranged.is_layer_active(3));
    assert!(buf_ranged.layer_vector(0).is_none());
    assert!(buf_ranged.layer_vector(3).is_none());
    assert!(
        buf_ranged
            .layer_slice(0)
            .ok_or_else(|| Error::Tensor("missing layer 0".to_owned()))?
            .iter()
            .all(|&x| x.to_bits() == 0.0f32.to_bits())
    );
    assert!(
        buf_ranged
            .layer_slice(3)
            .ok_or_else(|| Error::Tensor("missing layer 3".to_owned()))?
            .iter()
            .all(|&x| x.to_bits() == 0.0f32.to_bits())
    );

    let buf_subset = ControlVectorBuffer::load(
        &[ControlVectorSpec::new(&subset_layers_path, scale)],
        TEST_NUM_LAYERS,
        TEST_HIDDEN_SIZE,
        None,
    )?;

    // Run baseline (no control vectors), ranged [1, 2] over all_layers, and unranged over subset [1, 2].
    let tokens = [4u32, 7u32];
    let mut state_base = ModelState::from_config(&config);
    let mut state_ranged = ModelState::from_config(&config);
    let mut state_subset = ModelState::from_config(&config);
    let mut logits_base = vec![0.0f32; TEST_VOCAB_SIZE];
    let mut logits_ranged = vec![0.0f32; TEST_VOCAB_SIZE];
    let mut logits_subset = vec![0.0f32; TEST_VOCAB_SIZE];

    let res_base = forward_with_control_vectors_and_layer_residuals(
        &engine.model,
        &tokens,
        &mut state_base,
        Some(&mut logits_base),
        None,
    )?;
    let res_ranged = forward_with_control_vectors_and_layer_residuals(
        &engine.model,
        &tokens,
        &mut state_ranged,
        Some(&mut logits_ranged),
        Some(&buf_ranged),
    )?;
    let res_subset = forward_with_control_vectors_and_layer_residuals(
        &engine.model,
        &tokens,
        &mut state_subset,
        Some(&mut logits_subset),
        Some(&buf_subset),
    )?;

    // Layer 0 (< start) must be bit-identical to unsteered baseline.
    for (dim, (&a, &b)) in res_base[0].iter().zip(res_ranged[0].iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "layer 0 (< start) residual[{dim}] was modified despite control_vector_layers = [1, 2]"
        );
    }

    // Layers 1 and 2 must differ from baseline.
    assert_ne!(res_base[1], res_ranged[1]);
    assert_ne!(res_base[2], res_ranged[2]);

    // Every layer residual [0..4] and every output logit with `control_vector_layers = [1, 2]` on the
    // 4-layer file must be bit-identical to loading a file that only has `direction.1` and `direction.2`
    // (proving `direction.0` and `direction.3` outside `[1, 2]` are completely ignored).
    for layer_idx in 0..TEST_NUM_LAYERS {
        for (dim, (&a, &b)) in res_ranged[layer_idx]
            .iter()
            .zip(res_subset[layer_idx].iter())
            .enumerate()
        {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "layer {layer_idx} residual[{dim}] mismatch between ranged [1, 2] and subset file"
            );
        }
    }
    for (idx, (&a, &b)) in logits_ranged.iter().zip(logits_subset.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "logit[{idx}] mismatch between ranged [1, 2] and subset file"
        );
    }

    Ok(())
}

#[test]
fn test_per_layer_epilogue_activation_exact_layer_index_and_adapters_config() -> Result<()> {
    let config = test_dense_model_config(TEST_NUM_LAYERS, TEST_HIDDEN_SIZE, TEST_VOCAB_SIZE)?;
    let mut engine = build_patterned_engine(&config)?;

    let tmp = tempfile::tempdir()?;
    let layer0_cv_path = tmp.path().join("layer0_only.gguf");
    let v0 = make_direction_vector(TEST_HIDDEN_SIZE, 0, 0.19)?;
    write_gguf_control_vector_file(&layer0_cv_path, &[(0, v0.clone())])?;

    let scale = 0.5f32;
    let toml_str = format!(
        "
[adapters]
control_vectors = [{{ path = '{}', scale = {scale} }}]
control_vector_layers = [0, 2]
",
        layer0_cv_path.display()
    );
    let flm_cfg: FlmConfig = toml::from_str(&toml_str)
        .map_err(|e| Error::Config(format!("failed to parse FlmConfig TOML: {e}")))?;
    assert_eq!(
        flm_cfg.adapters,
        AdaptersConfig {
            control_vectors: vec![ControlVectorEntryConfig {
                path: layer0_cv_path.display().to_string(),
                scale,
            }],
            control_vector_layers: Some([0, 2]),
        }
    );

    let loaded_arc = engine
        .apply_adapters_config(&flm_cfg.adapters)?
        .ok_or_else(|| Error::Config("expected Some(Arc<ControlVectorBuffer>)".to_owned()))?;

    let mut state_base = ModelState::from_config(&config);
    let mut state_steered = ModelState::from_config(&config);
    let mut logits_base = vec![0.0f32; TEST_VOCAB_SIZE];
    let mut logits_steered = vec![0.0f32; TEST_VOCAB_SIZE];

    let res_base = forward_with_control_vectors_and_layer_residuals(
        &engine.model,
        &[6u32],
        &mut state_base,
        Some(&mut logits_base),
        None,
    )?;
    let res_steered = forward_with_control_vectors_and_layer_residuals(
        &engine.model,
        &[6u32],
        &mut state_steered,
        Some(&mut logits_steered),
        Some(loaded_arc.as_ref()),
    )?;

    // Gate R per-layer activation assertion:
    // `direction.0` MUST be applied immediately in the epilogue after layer 0 (`res_steered[0] == res_base[0] + scale * v0`).
    // If applied one layer late (at layer 1 instead of layer 0), `res_steered[0] - res_base[0]` will be 0.0 and fail here!
    for i in 0..TEST_HIDDEN_SIZE {
        let actual_delta_l0 = res_steered[0][i] - res_base[0][i];
        let expected_delta_l0 = scale * v0[i];
        assert!(
            (actual_delta_l0 - expected_delta_l0).abs() < 1e-6,
            "Gate R failure: layer 0 post-epilogue residual delta at dim {i} is {actual_delta_l0}, expected {expected_delta_l0} (direction.0 must be applied immediately after layer 0, not one layer late)"
        );
    }

    // Also verify Engine::prefill and decode_step use the attached control vector and match
    // `forward_with_control_vectors`.
    let mut session = engine.create_session()?;
    let mut engine_logits = vec![0.0f32; TEST_VOCAB_SIZE];
    engine.prefill(&[6u32], &mut session, None, &mut engine_logits)?;
    for (idx, (&a, &b)) in engine_logits.iter().zip(logits_steered.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "Engine::prefill logit[{idx}] mismatch vs forward_with_control_vectors"
        );
    }

    let mut state_step2 = state_steered;
    let mut expected_decode_logits = vec![0.0f32; TEST_VOCAB_SIZE];
    forward_with_control_vectors(
        &engine.model,
        &[8u32],
        &mut state_step2,
        Some(&mut expected_decode_logits),
        Some(loaded_arc.as_ref()),
    )?;
    let mut actual_decode_logits = vec![0.0f32; TEST_VOCAB_SIZE];
    decode_step(&engine.model, 8u32, &mut session, &mut actual_decode_logits)?;
    for (idx, (&a, &b)) in actual_decode_logits
        .iter()
        .zip(expected_decode_logits.iter())
        .enumerate()
    {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "decode_step logit[{idx}] mismatch vs forward_with_control_vectors"
        );
    }

    // Verify fused `flm_ops::kernels::norm::add_rmsnorm` directly.
    let norm = RmsNorm::unity(TEST_HIDDEN_SIZE);
    let mut h_fused = vec![0.5f32; TEST_HIDDEN_SIZE];
    let mut h_manual = h_fused.clone();
    let delta = vec![0.25f32; TEST_HIDDEN_SIZE];
    let cv_bias = loaded_arc
        .layer_vector(0)
        .ok_or_else(|| Error::Tensor("missing effective slice for layer 0".to_owned()))?;
    let mut norm_out_fused = vec![0.0f32; TEST_HIDDEN_SIZE];
    let mut norm_out_manual = vec![0.0f32; TEST_HIDDEN_SIZE];

    add_rmsnorm(
        &mut h_fused,
        &delta,
        Some(cv_bias),
        &norm.weight,
        norm.eps,
        &mut norm_out_fused,
    );
    for i in 0..TEST_HIDDEN_SIZE {
        h_manual[i] += delta[i] + cv_bias[i];
    }
    norm.forward(&h_manual, &mut norm_out_manual);
    assert_eq!(h_fused, h_manual);
    assert_eq!(norm_out_fused, norm_out_manual);

    // Also verify `apply_layer_epilogue_add_rmsnorm` and `add_rmsnorm_cpu` parity.
    let mut h_epilogue = vec![0.5f32; TEST_HIDDEN_SIZE];
    let mut norm_out_epilogue = vec![0.0f32; TEST_HIDDEN_SIZE];
    apply_layer_epilogue_add_rmsnorm(
        &mut h_epilogue,
        &delta,
        Some(cv_bias),
        &norm,
        &mut norm_out_epilogue,
    );
    assert_eq!(h_epilogue, h_fused);
    assert_eq!(norm_out_epilogue, norm_out_fused);

    let mut h_cpu_direct = vec![0.5f32; TEST_HIDDEN_SIZE];
    let mut norm_out_cpu_direct = vec![0.0f32; TEST_HIDDEN_SIZE];
    add_rmsnorm_cpu(
        &mut h_cpu_direct,
        &delta,
        Some(cv_bias),
        &norm.weight,
        norm.eps,
        &mut norm_out_cpu_direct,
    );
    assert_eq!(h_cpu_direct, h_fused);
    assert_eq!(norm_out_cpu_direct, norm_out_fused);

    // Also verify SessionState per-session control vector attachment.
    let mut custom_session =
        SessionState::from_config(&config).with_control_vectors(Arc::clone(&loaded_arc));
    assert!(custom_session.control_vectors().is_some());
    custom_session.set_control_vectors(None);
    assert!(custom_session.control_vectors().is_none());

    Ok(())
}
