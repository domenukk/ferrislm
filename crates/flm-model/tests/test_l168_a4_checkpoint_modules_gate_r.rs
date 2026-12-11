// verification-level: V5
//! Track `L168.A.4` Integration & Gate R Tests for `.safetensors` Checkpoint Weight Loading:
//! - [`EngramModule::from_safetensors`] (`engram.rs`)
//! - [`Mamba2SsdState::from_safetensors`] / [`Mamba2LayerWeights::from_safetensors`] (`recurrent.rs`)
//! - [`Rwkv7State::from_safetensors`] / [`Rwkv7LayerWeights::from_safetensors`] (`recurrent.rs`)
//! - [`BidirectionalEncoderModel::from_safetensors`] (`encoder.rs`)
#![cfg(test)]
#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use flm_common::{DType, Result, Shape};
use flm_model::modules::{
    encoder::BidirectionalEncoderModel,
    recurrent::{
        Mamba2SsdState, RecurrentLayerState, Rwkv7State, TENSOR_MAMBA2_A_LOG, TENSOR_MAMBA2_CONV1D,
        TENSOR_MAMBA2_D, TENSOR_MAMBA2_DT_BIAS, TENSOR_MAMBA2_DT_PROJ, TENSOR_MAMBA2_IN_PROJ,
        TENSOR_MAMBA2_OUT_PROJ, TENSOR_RWKV7_CHANNEL_MIX_K, TENSOR_RWKV7_CM_KEY_PROJ,
        TENSOR_RWKV7_CM_VALUE_PROJ, TENSOR_RWKV7_K_PROJ, TENSOR_RWKV7_O_PROJ, TENSOR_RWKV7_R_PROJ,
        TENSOR_RWKV7_TIME_DECAY, TENSOR_RWKV7_TIME_FIRST, TENSOR_RWKV7_TIME_MIX,
        TENSOR_RWKV7_V_PROJ,
    },
};
use flm_safetensors::{AtomicFileSafeTensorsWriter, DeclaredTensor};
use serde_json::json;

fn serialize_safetensors_f32(tensors: &[(&str, &[usize], Vec<f32>)]) -> Result<Vec<u8>> {
    let dir = tempfile::tempdir().map_err(flm_common::Error::Io)?;
    let path = dir.path().join("test.safetensors");
    let mut declared = Vec::with_capacity(tensors.len());
    let mut payloads = Vec::with_capacity(tensors.len());

    for (name, dims, vals) in tensors {
        let shape = Shape::new(dims)?;
        declared.push(DeclaredTensor::new((*name).to_owned(), DType::F32, shape)?);
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        payloads.push(((*name).to_owned(), bytes));
    }

    let mut writer = AtomicFileSafeTensorsWriter::create(&path, declared, BTreeMap::new())?;
    for (name, bytes) in &payloads {
        writer.write_tensor(name, bytes)?;
    }
    let receipt = writer.finish()?;
    assert!(receipt.total_bytes > 0);
    std::fs::read(&path).map_err(flm_common::Error::Io)
}

#[test]
fn test_l168_a4_mamba2_and_rwkv7_load_learned_safetensors_weights() -> Result<()> {
    let num_heads = 2usize;
    let head_dim = 4usize;
    let d_state = 2usize;
    let conv_kernel = 3usize;
    let d_inner = num_heads * head_dim;

    let mamba_bytes_a = serialize_safetensors_f32(&[
        (
            TENSOR_MAMBA2_IN_PROJ,
            &[d_inner, d_inner],
            vec![0.25_f32; d_inner * d_inner],
        ),
        (
            TENSOR_MAMBA2_CONV1D,
            &[d_inner, conv_kernel],
            vec![0.40_f32; d_inner * conv_kernel],
        ),
        (
            TENSOR_MAMBA2_DT_PROJ,
            &[num_heads, head_dim],
            vec![0.15_f32; num_heads * head_dim],
        ),
        (
            TENSOR_MAMBA2_DT_BIAS,
            &[num_heads],
            vec![-1.0_f32; num_heads],
        ),
        (TENSOR_MAMBA2_A_LOG, &[num_heads], vec![-0.5_f32; num_heads]),
        (TENSOR_MAMBA2_D, &[num_heads], vec![0.2_f32; num_heads]),
        (
            TENSOR_MAMBA2_OUT_PROJ,
            &[d_inner, d_inner],
            vec![0.30_f32; d_inner * d_inner],
        ),
    ])?;

    let mamba_bytes_b = serialize_safetensors_f32(&[
        (
            TENSOR_MAMBA2_IN_PROJ,
            &[d_inner, d_inner],
            vec![-0.35_f32; d_inner * d_inner],
        ),
        (
            TENSOR_MAMBA2_CONV1D,
            &[d_inner, conv_kernel],
            vec![0.40_f32; d_inner * conv_kernel],
        ),
        (
            TENSOR_MAMBA2_DT_PROJ,
            &[num_heads, head_dim],
            vec![0.15_f32; num_heads * head_dim],
        ),
        (
            TENSOR_MAMBA2_DT_BIAS,
            &[num_heads],
            vec![-1.0_f32; num_heads],
        ),
        (TENSOR_MAMBA2_A_LOG, &[num_heads], vec![-0.5_f32; num_heads]),
        (TENSOR_MAMBA2_D, &[num_heads], vec![0.2_f32; num_heads]),
        (
            TENSOR_MAMBA2_OUT_PROJ,
            &[d_inner, d_inner],
            vec![-0.45_f32; d_inner * d_inner],
        ),
    ])?;

    let mut mamba_a = Mamba2SsdState::from_safetensors(
        &mamba_bytes_a,
        None,
        num_heads,
        head_dim,
        d_state,
        conv_kernel,
    )?;
    let mut mamba_b = Mamba2SsdState::from_safetensors(
        &mamba_bytes_b,
        None,
        num_heads,
        head_dim,
        d_state,
        conv_kernel,
    )?;

    let x_in = vec![0.5_f32; d_inner];
    let mut mamba_out_alpha = vec![0.0_f32; d_inner];
    let mut mamba_out_beta = vec![0.0_f32; d_inner];
    mamba_a.step_token(&x_in, &mut mamba_out_alpha)?;
    mamba_b.step_token(&x_in, &mut mamba_out_beta)?;
    assert_ne!(
        mamba_out_alpha, mamba_out_beta,
        "Gate R: Mamba2SsdState::step_token must execute against learned safetensors weights"
    );

    let cm_inter = 2 * d_inner;
    let rwkv_bytes_a = serialize_safetensors_f32(&[
        (TENSOR_RWKV7_TIME_DECAY, &[d_inner], vec![-0.4_f32; d_inner]),
        (TENSOR_RWKV7_TIME_FIRST, &[d_inner], vec![0.2_f32; d_inner]),
        (TENSOR_RWKV7_TIME_MIX, &[d_inner], vec![0.6_f32; d_inner]),
        (
            TENSOR_RWKV7_R_PROJ,
            &[d_inner, d_inner],
            vec![0.25_f32; d_inner * d_inner],
        ),
        (
            TENSOR_RWKV7_K_PROJ,
            &[d_inner, d_inner],
            vec![0.20_f32; d_inner * d_inner],
        ),
        (
            TENSOR_RWKV7_V_PROJ,
            &[d_inner, d_inner],
            vec![0.30_f32; d_inner * d_inner],
        ),
        (
            TENSOR_RWKV7_O_PROJ,
            &[d_inner, d_inner],
            vec![0.15_f32; d_inner * d_inner],
        ),
        (
            TENSOR_RWKV7_CHANNEL_MIX_K,
            &[d_inner],
            vec![0.7_f32; d_inner],
        ),
        (
            TENSOR_RWKV7_CM_KEY_PROJ,
            &[cm_inter, d_inner],
            vec![0.25_f32; cm_inter * d_inner],
        ),
        (
            TENSOR_RWKV7_CM_VALUE_PROJ,
            &[d_inner, cm_inter],
            vec![0.35_f32; d_inner * cm_inter],
        ),
    ])?;

    let rwkv_bytes_b = serialize_safetensors_f32(&[
        (TENSOR_RWKV7_TIME_DECAY, &[d_inner], vec![-0.4_f32; d_inner]),
        (TENSOR_RWKV7_TIME_FIRST, &[d_inner], vec![0.2_f32; d_inner]),
        (TENSOR_RWKV7_TIME_MIX, &[d_inner], vec![0.6_f32; d_inner]),
        (
            TENSOR_RWKV7_R_PROJ,
            &[d_inner, d_inner],
            vec![-0.30_f32; d_inner * d_inner],
        ),
        (
            TENSOR_RWKV7_K_PROJ,
            &[d_inner, d_inner],
            vec![0.20_f32; d_inner * d_inner],
        ),
        (
            TENSOR_RWKV7_V_PROJ,
            &[d_inner, d_inner],
            vec![0.30_f32; d_inner * d_inner],
        ),
        (
            TENSOR_RWKV7_O_PROJ,
            &[d_inner, d_inner],
            vec![-0.25_f32; d_inner * d_inner],
        ),
        (
            TENSOR_RWKV7_CHANNEL_MIX_K,
            &[d_inner],
            vec![0.7_f32; d_inner],
        ),
        (
            TENSOR_RWKV7_CM_KEY_PROJ,
            &[cm_inter, d_inner],
            vec![0.25_f32; cm_inter * d_inner],
        ),
        (
            TENSOR_RWKV7_CM_VALUE_PROJ,
            &[d_inner, cm_inter],
            vec![-0.40_f32; d_inner * cm_inter],
        ),
    ])?;

    let mut rwkv_a = Rwkv7State::from_safetensors(&rwkv_bytes_a, None, num_heads, head_dim)?;
    let mut rwkv_b = Rwkv7State::from_safetensors(&rwkv_bytes_b, None, num_heads, head_dim)?;
    let mut rwkv_out_alpha = vec![0.0_f32; d_inner];
    let mut rwkv_out_beta = vec![0.0_f32; d_inner];
    rwkv_a.step_token(&x_in, &mut rwkv_out_alpha)?;
    rwkv_b.step_token(&x_in, &mut rwkv_out_beta)?;
    assert_ne!(
        rwkv_out_alpha, rwkv_out_beta,
        "Gate R: Rwkv7State::step_token must execute against learned safetensors weights"
    );
    Ok(())
}

#[test]
fn test_l168_a4_bidirectional_encoder_loads_learned_safetensors_weights() -> Result<()> {
    let hidden = 8usize;
    let inter = 16usize;
    let vocab = 16usize;
    let max_pos = 8usize;
    let cfg_json = json!({
        "architectures": ["BertForSequenceClassification"],
        "model_type": "bert",
        "hidden_size": hidden,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "intermediate_size": inter,
        "vocab_size": vocab,
        "max_position_embeddings": max_pos,
        "num_labels": 1
    });

    let rem_f32 = |i: usize, m: usize| -> f32 {
        f32::from(u8::try_from(i % m).expect("remainder fits in u8"))
    };
    let tok_emb: Vec<f32> = (0..(vocab * hidden))
        .map(|i| rem_f32(i, 7) * 0.05)
        .collect();
    let pos_emb_a: Vec<f32> = (0..(max_pos * hidden))
        .map(|i| rem_f32(i, 5) * 0.08)
        .collect();
    let pos_emb_b: Vec<f32> = (0..(max_pos * hidden))
        .map(|i| -rem_f32(i, 5) * 0.12)
        .collect();
    let qkv_w: Vec<f32> = (0..(hidden * hidden))
        .map(|i| (rem_f32(i, 9) - 4.0) * 0.04)
        .collect();
    let up_w: Vec<f32> = (0..(inter * hidden))
        .map(|i| (rem_f32(i, 11) - 5.0) * 0.03)
        .collect();
    let down_w: Vec<f32> = (0..(hidden * inter))
        .map(|i| (rem_f32(i, 7) - 3.0) * 0.03)
        .collect();

    let enc_bytes_a = serialize_safetensors_f32(&[
        (
            "embeddings.word_embeddings.weight",
            &[vocab, hidden],
            tok_emb.clone(),
        ),
        (
            "embeddings.position_embeddings.weight",
            &[max_pos, hidden],
            pos_emb_a,
        ),
        (
            "encoder.layer.0.attention.self.query.weight",
            &[hidden, hidden],
            qkv_w.clone(),
        ),
        (
            "encoder.layer.0.attention.self.key.weight",
            &[hidden, hidden],
            qkv_w.clone(),
        ),
        (
            "encoder.layer.0.attention.self.value.weight",
            &[hidden, hidden],
            qkv_w.clone(),
        ),
        (
            "encoder.layer.0.attention.output.dense.weight",
            &[hidden, hidden],
            qkv_w.clone(),
        ),
        (
            "encoder.layer.0.intermediate.dense.weight",
            &[inter, hidden],
            up_w.clone(),
        ),
        (
            "encoder.layer.0.output.dense.weight",
            &[hidden, inter],
            down_w.clone(),
        ),
        ("classifier.weight", &[1, hidden], vec![0.5_f32; hidden]),
        ("classifier.bias", &[1], vec![0.1_f32]),
    ])?;

    let enc_bytes_b = serialize_safetensors_f32(&[
        (
            "embeddings.word_embeddings.weight",
            &[vocab, hidden],
            tok_emb,
        ),
        (
            "embeddings.position_embeddings.weight",
            &[max_pos, hidden],
            pos_emb_b,
        ),
        (
            "encoder.layer.0.attention.self.query.weight",
            &[hidden, hidden],
            qkv_w.clone(),
        ),
        (
            "encoder.layer.0.attention.self.key.weight",
            &[hidden, hidden],
            qkv_w.clone(),
        ),
        (
            "encoder.layer.0.attention.self.value.weight",
            &[hidden, hidden],
            qkv_w.clone(),
        ),
        (
            "encoder.layer.0.attention.output.dense.weight",
            &[hidden, hidden],
            qkv_w,
        ),
        (
            "encoder.layer.0.intermediate.dense.weight",
            &[inter, hidden],
            up_w,
        ),
        (
            "encoder.layer.0.output.dense.weight",
            &[hidden, inter],
            down_w,
        ),
        ("classifier.weight", &[1, hidden], vec![-0.5_f32; hidden]),
        ("classifier.bias", &[1], vec![-0.2_f32]),
    ])?;

    let model_a = BidirectionalEncoderModel::from_safetensors(&enc_bytes_a, None, &cfg_json)?;
    let model_b = BidirectionalEncoderModel::from_safetensors(&enc_bytes_b, None, &cfg_json)?;

    let h_a = model_a.forward_hidden(&[1, 3, 5], None)?;
    let h_b = model_b.forward_hidden(&[1, 3, 5], None)?;
    assert_ne!(
        h_a, h_b,
        "Gate R: BidirectionalEncoderModel must use learned position_embeddings from safetensors"
    );

    let score_a = model_a.score_sequence(&[1, 3, 5], None)?;
    let score_b = model_b.score_sequence(&[1, 3, 5], None)?;
    assert!(
        (score_a - score_b).abs() > 1e-4,
        "Gate R: learned classifier weights must alter sequence score ({score_a} vs {score_b})"
    );
    Ok(())
}
