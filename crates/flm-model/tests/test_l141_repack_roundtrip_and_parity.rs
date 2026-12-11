// verification-level: V5
//! `L141.C.1` — Load-time 4x8 tile repack roundtrip, resident byte parity, and greedy token parity.
#![cfg(test)]

use std::{collections::BTreeMap, sync::Arc};

use flm_common::{DType, Result, Shape};
use flm_model::{
    Model,
    loader::layers::try_repack_resident_quant_linear_4x8,
    model::{AttentionModule, MlpModule},
    modules::linear::{QuantBuffer, QuantLinear},
};
use flm_ops::CpuDevice;
use flm_quant::{
    BlockIQ4_NL, BlockQ4_K, BlockQ6_K, BlockQ8_0, Estimator, QuantizedMatrix,
    compute_qmv_repacked_4x8, compute_qmv_repacked_iq4_nl, compute_qmv_repacked_q4_k,
    compute_qmv_repacked_q6_k, compute_qmv_repacked_q8_0,
    compute_qmv_rows_with_optional_repacked_4x8, cpu_repack_enabled,
    decode_iq4_nl_blocks_from_bytes, decode_q4_k_blocks_from_bytes, encode_iq4_nl_blocks_to_bytes,
    encode_q4_k_blocks_to_bytes, qmv_iq4_nl, qmv_q4_k, qmv_q6_k, qmv_q8_0, qmv_q8_1,
    quantize_affine4, quantize_row_iq4_nl, quantize_row_q4_k, quantize_row_q6_k, quantize_row_q8_0,
    repack_gguf_bytes_tile_4x8, repack_iq4_nl_tile_4x8, repack_q4_k_tile_4x8, repack_q4_tile_4x8,
    repack_q6_k_tile_4x8, repack_q8_0_tile_4x8, repacked_layout_count, repacked_qmv_invocations,
    reset_repacked_layout_count, reset_repacked_qmv_invocations, set_cpu_repack_enabled,
    unpack_gguf_bytes_tile_4x8, unpack_iq4_nl_tile_4x8, unpack_q4_k_tile_4x8, unpack_q4_tile_4x8,
    unpack_q6_k_tile_4x8, unpack_q8_0_tile_4x8,
};
use flm_safetensors::{DeclaredTensor, GgufTensorType, SafeTensors, SafeTensorsWriter};

fn sample_weights(rows: usize, cols: usize, seed: usize) -> Vec<f32> {
    (0..rows * cols)
        .map(|idx| {
            let mixed =
                match u8::try_from((idx.wrapping_mul(37).wrapping_add(seed.wrapping_mul(13))) % 97)
                    .as_ref()
                {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                };
            (f32::from(mixed) - 48.0) * 0.03125
        })
        .collect()
}

fn sample_activations(cols: usize, seed: usize) -> Vec<f32> {
    (0..cols)
        .map(|idx| {
            let mixed =
                match u8::try_from((idx.wrapping_mul(23).wrapping_add(seed.wrapping_mul(7))) % 89)
                    .as_ref()
                {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                };
            (f32::from(mixed) - 44.0) * 0.025
        })
        .collect()
}

#[test]
fn test_cpu_config_repack_default_and_toggle() -> Result<()> {
    let schema_src = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../flm-config/src/schema/schema_grants.rs"),
    )?;
    assert!(
        schema_src.contains("pub repack: bool"),
        "CpuConfig in schema/schema_grants.rs must declare `pub repack: bool`"
    );
    assert!(
        schema_src.contains("repack: true"),
        "CpuConfig::default() in schema/schema_grants.rs must default `repack` to `true`"
    );
    Ok(())
}

fn verify_affine4_roundtrip(
    w_f32: &[f32],
    x_f32: &[f32],
    rows: usize,
    cols: usize,
    group_size: usize,
) -> Result<()> {
    let quant = quantize_affine4(w_f32, rows, cols, group_size, Estimator::RoundToNearest)?;
    let scales_bf16: Vec<half::bf16> = quant
        .scales
        .iter()
        .map(|&s| half::bf16::from_f32(s))
        .collect();
    let biases_bf16: Vec<half::bf16> = quant
        .biases
        .iter()
        .map(|&b| half::bf16::from_f32(b))
        .collect();
    let mat_bf16 = QuantizedMatrix::from_dims(
        &quant.w_q,
        &scales_bf16,
        &biases_bf16,
        rows,
        cols,
        group_size,
    );
    let tile_affine4 = repack_q4_tile_4x8(&mat_bf16)?;
    let unpacked_affine4 = unpack_q4_tile_4x8(&tile_affine4);
    assert_eq!(
        unpacked_affine4.w_q, quant.w_q,
        "Affine4 w_q roundtrip must be lossless"
    );
    assert_eq!(
        unpacked_affine4.scales, scales_bf16,
        "Affine4 scales roundtrip must be lossless"
    );
    assert_eq!(
        unpacked_affine4.biases, biases_bf16,
        "Affine4 biases roundtrip must be lossless"
    );

    let mut y_ref_affine4 = vec![0.0f32; rows];
    let mut y_tile_affine4 = vec![0.0f32; rows];
    qmv_q8_1(&mat_bf16, x_f32, &mut y_ref_affine4)?;
    compute_qmv_repacked_4x8(&tile_affine4, x_f32, &mut y_tile_affine4)?;
    for (r, (&a, &b)) in y_ref_affine4.iter().zip(y_tile_affine4.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "Affine4 repacked GEMV row {r} diverged: {a} vs {b}"
        );
    }
    let mut y_opt_affine4 = vec![0.0f32; rows];
    compute_qmv_rows_with_optional_repacked_4x8(
        x_f32,
        &mat_bf16,
        Some(&tile_affine4),
        &[],
        &mut y_opt_affine4,
    )?;
    assert_eq!(y_opt_affine4, y_tile_affine4);
    Ok(())
}

fn verify_q4_k_roundtrip(w_f32: &[f32], x_f32: &[f32], rows: usize, cols: usize) -> Result<()> {
    let blocks_per_row_q4k = cols.div_euclid(256);
    let mut q4k_blocks = vec![BlockQ4_K::default(); rows * blocks_per_row_q4k];
    for r in 0..rows {
        quantize_row_q4_k(
            &w_f32[r * cols..(r + 1) * cols],
            &mut q4k_blocks[r * blocks_per_row_q4k..(r + 1) * blocks_per_row_q4k],
        );
    }
    let tile_q4k = repack_q4_k_tile_4x8(&q4k_blocks, rows, cols)?;
    let unpacked_q4k = unpack_q4_k_tile_4x8(&tile_q4k);
    assert_eq!(
        unpacked_q4k, q4k_blocks,
        "Q4_K block roundtrip must be lossless"
    );

    let q4k_bytes = encode_q4_k_blocks_to_bytes(&q4k_blocks);
    let gguf_tile_q4k = repack_gguf_bytes_tile_4x8(GgufTensorType::Q4K, &q4k_bytes, rows, cols)?
        .ok_or_else(|| {
            flm_common::Error::Quant("Expected Some(GgufTile4x8Matrix::Q4K)".to_owned())
        })?;
    let gguf_unpacked_q4k = unpack_gguf_bytes_tile_4x8(&gguf_tile_q4k);
    assert_eq!(
        gguf_unpacked_q4k, q4k_bytes,
        "Q4_K raw byte roundtrip must be lossless"
    );
    assert_eq!(
        decode_q4_k_blocks_from_bytes(&gguf_unpacked_q4k)?,
        q4k_blocks
    );

    let mut y_ref_q4k = vec![0.0f32; rows];
    let mut y_tile_q4k = vec![0.0f32; rows];
    qmv_q4_k(&q4k_blocks, rows, cols, x_f32, &mut y_ref_q4k)?;
    compute_qmv_repacked_q4_k(&tile_q4k, x_f32, &mut y_tile_q4k)?;
    for (r, (&a, &b)) in y_ref_q4k.iter().zip(y_tile_q4k.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "Q4_K repacked GEMV row {r} diverged: {a} vs {b}"
        );
    }
    Ok(())
}

fn verify_iq4_nl_roundtrip(w_f32: &[f32], x_f32: &[f32], rows: usize, cols: usize) -> Result<()> {
    let blocks_per_row_iq4 = cols.div_euclid(32);
    let mut iq4_blocks = vec![BlockIQ4_NL::default(); rows * blocks_per_row_iq4];
    for r in 0..rows {
        quantize_row_iq4_nl(
            &w_f32[r * cols..(r + 1) * cols],
            &mut iq4_blocks[r * blocks_per_row_iq4..(r + 1) * blocks_per_row_iq4],
        );
    }
    let tile_iq4 = repack_iq4_nl_tile_4x8(&iq4_blocks, rows, cols)?;
    let unpacked_iq4 = unpack_iq4_nl_tile_4x8(&tile_iq4);
    assert_eq!(
        unpacked_iq4, iq4_blocks,
        "IQ4_NL block roundtrip must be lossless"
    );

    let iq4_bytes = encode_iq4_nl_blocks_to_bytes(&iq4_blocks);
    let gguf_tile_iq4 = repack_gguf_bytes_tile_4x8(GgufTensorType::Iq4Nl, &iq4_bytes, rows, cols)?
        .ok_or_else(|| {
            flm_common::Error::Quant("Expected Some(GgufTile4x8Matrix::Iq4Nl)".to_owned())
        })?;
    let gguf_unpacked_iq4 = unpack_gguf_bytes_tile_4x8(&gguf_tile_iq4);
    assert_eq!(
        gguf_unpacked_iq4, iq4_bytes,
        "IQ4_NL raw byte roundtrip must be lossless"
    );
    assert_eq!(
        decode_iq4_nl_blocks_from_bytes(&gguf_unpacked_iq4)?,
        iq4_blocks
    );

    let mut y_ref_iq4 = vec![0.0f32; rows];
    let mut y_tile_iq4 = vec![0.0f32; rows];
    qmv_iq4_nl(&iq4_blocks, rows, cols, x_f32, &mut y_ref_iq4)?;
    compute_qmv_repacked_iq4_nl(&tile_iq4, x_f32, &mut y_tile_iq4)?;
    for (r, (&a, &b)) in y_ref_iq4.iter().zip(y_tile_iq4.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "IQ4_NL repacked GEMV row {r} diverged: {a} vs {b}"
        );
    }
    Ok(())
}

fn verify_q8_0_and_q6_k_roundtrip(
    w_f32: &[f32],
    x_f32: &[f32],
    rows: usize,
    cols: usize,
) -> Result<()> {
    // 4. Q8_0 (32-element symmetric 8-bit blocks)
    let blocks_per_row_q8 = cols.div_euclid(32);
    let zero_q8 = BlockQ8_0 {
        d: 0,
        qs: [0i8; 32],
    };
    let mut q8_blocks = vec![zero_q8; rows * blocks_per_row_q8];
    for r in 0..rows {
        quantize_row_q8_0(
            &w_f32[r * cols..(r + 1) * cols],
            &mut q8_blocks[r * blocks_per_row_q8..(r + 1) * blocks_per_row_q8],
        );
    }
    let tile_q8 = repack_q8_0_tile_4x8(&q8_blocks, rows, cols)?;
    let unpacked_q8 = unpack_q8_0_tile_4x8(&tile_q8);
    assert_eq!(
        unpacked_q8, q8_blocks,
        "Q8_0 block roundtrip must be lossless"
    );

    let q8_bytes = unpack_gguf_bytes_tile_4x8(&flm_quant::GgufTile4x8Matrix::Q8_0(tile_q8.clone()));
    let gguf_tile_q8 = repack_gguf_bytes_tile_4x8(GgufTensorType::Q8_0, &q8_bytes, rows, cols)?
        .ok_or_else(|| {
            flm_common::Error::Quant("Expected Some(GgufTile4x8Matrix::Q8_0)".to_owned())
        })?;
    let gguf_unpacked_q8 = unpack_gguf_bytes_tile_4x8(&gguf_tile_q8);
    assert_eq!(
        gguf_unpacked_q8, q8_bytes,
        "Q8_0 raw byte roundtrip must be lossless"
    );

    let mut y_ref_q8 = vec![0.0f32; rows];
    let mut y_tile_q8 = vec![0.0f32; rows];
    qmv_q8_0(&q8_blocks, rows, cols, x_f32, &mut y_ref_q8)?;
    compute_qmv_repacked_q8_0(&tile_q8, x_f32, &mut y_tile_q8)?;
    for (r, (&a, &b)) in y_ref_q8.iter().zip(y_tile_q8.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "Q8_0 repacked GEMV row {r} diverged: {a} vs {b}"
        );
    }

    // 5. Q6_K (256-element 6-bit super-blocks)
    let blocks_per_row_q6k = cols.div_euclid(256);
    let mut q6k_blocks = vec![BlockQ6_K::zeroed(); rows * blocks_per_row_q6k];
    for r in 0..rows {
        quantize_row_q6_k(
            &w_f32[r * cols..(r + 1) * cols],
            &mut q6k_blocks[r * blocks_per_row_q6k..(r + 1) * blocks_per_row_q6k],
        );
    }
    let tile_q6k = repack_q6_k_tile_4x8(&q6k_blocks, rows, cols)?;
    let unpacked_q6k = unpack_q6_k_tile_4x8(&tile_q6k);
    assert_eq!(
        unpacked_q6k, q6k_blocks,
        "Q6_K block roundtrip must be lossless"
    );

    let q6k_bytes =
        unpack_gguf_bytes_tile_4x8(&flm_quant::GgufTile4x8Matrix::Q6K(tile_q6k.clone()));
    let gguf_tile_q6k = repack_gguf_bytes_tile_4x8(GgufTensorType::Q6K, &q6k_bytes, rows, cols)?
        .ok_or_else(|| {
            flm_common::Error::Quant("Expected Some(GgufTile4x8Matrix::Q6K)".to_owned())
        })?;
    let gguf_unpacked_q6k = unpack_gguf_bytes_tile_4x8(&gguf_tile_q6k);
    assert_eq!(
        gguf_unpacked_q6k, q6k_bytes,
        "Q6_K raw byte roundtrip must be lossless"
    );

    let mut y_ref_q6k = vec![0.0f32; rows];
    let mut y_tile_q6k = vec![0.0f32; rows];
    qmv_q6_k(&q6k_blocks, rows, cols, x_f32, &mut y_ref_q6k)?;
    compute_qmv_repacked_q6_k(&tile_q6k, x_f32, &mut y_tile_q6k)?;
    for (r, (&a, &b)) in y_ref_q6k.iter().zip(y_tile_q6k.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "Q6_K repacked GEMV row {r} diverged: {a} vs {b}"
        );
    }
    Ok(())
}

#[test]
fn test_lossless_repack_unpack_and_qmv_parity_all_layouts() -> Result<()> {
    let rows = 12usize;
    let cols = 256usize;
    let group_size = 64usize;
    let w_f32 = sample_weights(rows, cols, 1);
    let x_f32 = sample_activations(cols, 2);

    verify_affine4_roundtrip(&w_f32, &x_f32, rows, cols, group_size)?;
    verify_q4_k_roundtrip(&w_f32, &x_f32, rows, cols)?;
    verify_iq4_nl_roundtrip(&w_f32, &x_f32, rows, cols)?;
    verify_q8_0_and_q6_k_roundtrip(&w_f32, &x_f32, rows, cols)?;

    Ok(())
}

#[test]
fn test_try_repack_resident_quant_linear_propagates_error_on_corrupt_supported_shape() {
    let corrupted = QuantLinear::from_buffers(
        64,
        16,
        64,
        QuantBuffer::Owned(vec![0u32; 4].into()),
        QuantBuffer::Owned(vec![half::bf16::ZERO; 16].into()),
        QuantBuffer::Owned(vec![half::bf16::ZERO; 16].into()),
        None,
    );
    let res = try_repack_resident_quant_linear_4x8(&corrupted);
    assert!(
        res.is_err(),
        "try_repack_resident_quant_linear_4x8 must propagate an error on corrupted supported shape"
    );
}

struct PackedTensorPayload {
    prefix: String,
    out_features: usize,
    in_features: usize,
    group_size: usize,
    w_q: Vec<u32>,
    scales: Vec<half::bf16>,
    biases: Vec<half::bf16>,
}

impl PackedTensorPayload {
    fn build(
        prefix: &str,
        out_features: usize,
        in_features: usize,
        group_size: usize,
        seed: usize,
    ) -> Result<Self> {
        let floats = sample_weights(out_features, in_features, seed);
        let q = quantize_affine4(
            &floats,
            out_features,
            in_features,
            group_size,
            Estimator::RoundToNearest,
        )?;
        let scales = q.scales.iter().map(|&s| half::bf16::from_f32(s)).collect();
        let biases = q.biases.iter().map(|&b| half::bf16::from_f32(b)).collect();
        Ok(Self {
            prefix: prefix.to_owned(),
            out_features,
            in_features,
            group_size,
            w_q: q.w_q,
            scales,
            biases,
        })
    }

    fn declarations(&self) -> Result<Vec<DeclaredTensor>> {
        let words_per_row = self.in_features.div_euclid(8);
        let groups_per_row = self.in_features.div_euclid(self.group_size);
        Ok(vec![
            DeclaredTensor::new(
                format!("{}.weight", self.prefix),
                DType::U32,
                Shape::new(&[self.out_features, words_per_row])?,
            )?,
            DeclaredTensor::new(
                format!("{}.scales", self.prefix),
                DType::BF16,
                Shape::new(&[self.out_features, groups_per_row])?,
            )?,
            DeclaredTensor::new(
                format!("{}.biases", self.prefix),
                DType::BF16,
                Shape::new(&[self.out_features, groups_per_row])?,
            )?,
        ])
    }

    fn write_into<W: std::io::Write>(&self, writer: &mut SafeTensorsWriter<W>) -> Result<()> {
        writer.write_tensor(
            &format!("{}.weight", self.prefix),
            bytemuck::cast_slice(&self.w_q),
        )?;
        writer.write_tensor(
            &format!("{}.scales", self.prefix),
            bytemuck::cast_slice(&self.scales),
        )?;
        writer.write_tensor(
            &format!("{}.biases", self.prefix),
            bytemuck::cast_slice(&self.biases),
        )?;
        Ok(())
    }
}

fn write_fixture_checkpoint(path: &std::path::Path) -> Result<Vec<u8>> {
    let hidden = 256usize;
    let inter = 512usize;
    let vocab = 64usize;
    let group_size = 64usize;

    let payloads = vec![
        PackedTensorPayload::build("model.embed_tokens", vocab, hidden, group_size, 10)?,
        PackedTensorPayload::build(
            "model.layers.0.self_attn.q_proj",
            hidden,
            hidden,
            group_size,
            11,
        )?,
        PackedTensorPayload::build(
            "model.layers.0.self_attn.k_proj",
            hidden,
            hidden,
            group_size,
            12,
        )?,
        PackedTensorPayload::build(
            "model.layers.0.self_attn.v_proj",
            hidden,
            hidden,
            group_size,
            13,
        )?,
        PackedTensorPayload::build(
            "model.layers.0.self_attn.o_proj",
            hidden,
            hidden,
            group_size,
            14,
        )?,
        PackedTensorPayload::build(
            "model.layers.0.mlp.gate_proj",
            inter,
            hidden,
            group_size,
            15,
        )?,
        PackedTensorPayload::build("model.layers.0.mlp.up_proj", inter, hidden, group_size, 16)?,
        PackedTensorPayload::build(
            "model.layers.0.mlp.down_proj",
            hidden,
            inter,
            group_size,
            17,
        )?,
        PackedTensorPayload::build("lm_head", vocab, hidden, group_size, 18)?,
    ];

    let norm_bf16: Vec<half::bf16> = (0..hidden)
        .map(|i| {
            let rem = match u8::try_from(i % 17).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            let v = 0.9f32 + f32::from(rem) * 0.01;
            half::bf16::from_f32(v)
        })
        .collect();
    let norm_names = [
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.post_attention_layernorm.weight",
        "model.norm.weight",
    ];

    let mut decls = Vec::new();
    for p in &payloads {
        decls.extend(p.declarations()?);
    }
    for name in &norm_names {
        decls.push(DeclaredTensor::new(
            *name,
            DType::BF16,
            Shape::new(&[hidden])?,
        )?);
    }

    let file = std::fs::File::create(path)?;
    let mut writer = SafeTensorsWriter::new(file, decls, BTreeMap::new())?;
    for p in &payloads {
        p.write_into(&mut writer)?;
    }
    for name in &norm_names {
        writer.write_tensor(name, bytemuck::cast_slice(&norm_bf16))?;
    }
    writer.finish()?;

    let config_json = serde_json::json!({
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": 64,
        "vocab_size": vocab,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": false,
        "quantization_config": {
            "bits": 4,
            "group_size": group_size,
            "quant_method": "affine"
        }
    });
    serde_json::to_vec(&config_json).map_err(flm_common::Error::from)
}

fn collect_model_resident_weight_bytes(model: &Model) -> (usize, usize) {
    let mut total_bytes =
        model.word_embeddings.resident_weight_bytes() + model.lm_head.resident_weight_bytes();
    let mut repacked_projections = 0usize;
    if let Some(tile) = model.lm_head.repacked_tile_4x8() {
        repacked_projections += 1;
        assert_eq!(tile.storage_bytes(), model.lm_head.resident_weight_bytes());
        assert!(
            !model.lm_head.w_q.has_fallback()
                && !model.lm_head.scales.has_fallback()
                && !model.lm_head.biases.has_fallback(),
            "Repacked lm_head must not retain or materialize unpacked fallback copy"
        );
    }
    for layer in &model.layers {
        match &layer.attention {
            AttentionModule::Gqa(gqa) => {
                for proj in [&gqa.q_proj, &gqa.k_proj, &gqa.v_proj, &gqa.o_proj] {
                    total_bytes += proj.resident_weight_bytes();
                    if let Some(tile) = proj.repacked_tile_4x8() {
                        repacked_projections += 1;
                        assert_eq!(tile.storage_bytes(), proj.resident_weight_bytes());
                        assert!(
                            !proj.w_q.has_fallback()
                                && !proj.scales.has_fallback()
                                && !proj.biases.has_fallback(),
                            "Repacked projection must not retain or materialize unpacked fallback copy"
                        );
                    }
                }
            }
            AttentionModule::Mla(_)
            | AttentionModule::Kda(_)
            | AttentionModule::Mamba2(_)
            | AttentionModule::Rwkv7(_) => {}
        }
        match &layer.mlp {
            MlpModule::Dense(dense) => {
                for proj in [&dense.gate_proj, &dense.up_proj, &dense.down_proj] {
                    total_bytes += proj.resident_weight_bytes();
                    if let Some(tile) = proj.repacked_tile_4x8() {
                        repacked_projections += 1;
                        assert_eq!(tile.storage_bytes(), proj.resident_weight_bytes());
                        assert!(
                            !proj.w_q.has_fallback()
                                && !proj.scales.has_fallback()
                                && !proj.biases.has_fallback(),
                            "Repacked MLP projection must not retain or materialize unpacked fallback copy"
                        );
                    }
                }
            }
            MlpModule::Moe(_) => {}
        }
    }
    (total_bytes, repacked_projections)
}

fn greedy_argmax(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    match u32::try_from(best_idx).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    }
}

fn generate_greedy_tokens(
    model: &Model,
    prompt: &[u32],
    steps: usize,
) -> Result<(Vec<u32>, Vec<f32>)> {
    let mut state = model.create_state();
    let mut logits = vec![0.0f32; model.config.vocab_size];
    model.forward(prompt, &mut state, &mut logits)?;
    let mut generated = Vec::with_capacity(steps);
    let mut all_step_logits = Vec::with_capacity(steps * model.config.vocab_size);
    let mut next_tok = greedy_argmax(&logits);
    generated.push(next_tok);
    all_step_logits.extend_from_slice(&logits);

    for _ in 1..steps {
        model.forward(&[next_tok], &mut state, &mut logits)?;
        next_tok = greedy_argmax(&logits);
        generated.push(next_tok);
        all_step_logits.extend_from_slice(&logits);
    }
    Ok((generated, all_step_logits))
}

#[test]
fn test_fixture_model_repack_true_vs_false_greedy_parity_and_resident_bytes() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("flm_l141_repack_fixture_{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let st_path = dir.join("model.safetensors");
    let config_bytes = write_fixture_checkpoint(&st_path)?;
    let st = Arc::new(SafeTensors::open(&st_path)?);
    let dev: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(CpuDevice::new());

    // 1. Load with repack = true (default)
    assert!(
        cpu_repack_enabled(),
        "cpu_repack_enabled() must default to true"
    );
    set_cpu_repack_enabled(true);
    assert!(cpu_repack_enabled());
    reset_repacked_layout_count();
    reset_repacked_qmv_invocations();

    let model_repacked = Model::from_safetensors_bytes(&config_bytes, &st, Arc::clone(&dev))?;
    let layout_count_repacked = repacked_layout_count();
    assert!(
        layout_count_repacked > 0,
        "Gate R: repacked_layout_count() must be non-zero when repack = true (got {layout_count_repacked})"
    );
    assert_eq!(
        layout_count_repacked, 8,
        "Expected all 7 resident layer projections plus lm_head (8 total) to be repacked"
    );

    // 2. Load with repack = false
    set_cpu_repack_enabled(false);
    assert!(!cpu_repack_enabled());
    reset_repacked_layout_count();
    let model_unrepacked = Model::from_safetensors_bytes(&config_bytes, &st, Arc::clone(&dev))?;
    let layout_count_unrepacked = repacked_layout_count();
    set_cpu_repack_enabled(true);
    assert_eq!(
        layout_count_unrepacked, 0,
        "repacked_layout_count() must be 0 when repack = false"
    );

    // 3. Resident weight bytes parity
    let (bytes_repacked, proj_repacked_count) =
        collect_model_resident_weight_bytes(&model_repacked);
    let (bytes_unrepacked, proj_unrepacked_count) =
        collect_model_resident_weight_bytes(&model_unrepacked);
    assert_eq!(proj_repacked_count, 8);
    assert_eq!(proj_unrepacked_count, 0);
    assert_eq!(
        bytes_repacked, bytes_unrepacked,
        "Resident weight bytes must be identical between repack = true and repack = false"
    );

    // 4. Greedy token generation parity (prefill M=3 + decode M=1 steps)
    reset_repacked_qmv_invocations();
    let prompt = [1u32, 7, 19];
    let (tokens_repacked, logits_repacked) = generate_greedy_tokens(&model_repacked, &prompt, 6)?;
    let qmv_repacked_calls = repacked_qmv_invocations();
    assert!(
        qmv_repacked_calls > 0,
        "Forward pass on repacked model must execute repacked 4x8 GEMV/GEMM kernels"
    );

    // Verify that running prefill + decode did NOT materialize any unpacked fallback slices
    let (bytes_after_forward, _) = collect_model_resident_weight_bytes(&model_repacked);
    assert_eq!(bytes_after_forward, bytes_repacked);

    let (tokens_unrepacked, logits_unrepacked) =
        generate_greedy_tokens(&model_unrepacked, &prompt, 6)?;
    assert_eq!(
        tokens_repacked, tokens_unrepacked,
        "Greedy token sequences must be identical between repack = true and repack = false"
    );
    for (idx, (&lr, &lu)) in logits_repacked
        .iter()
        .zip(logits_unrepacked.iter())
        .enumerate()
    {
        assert_eq!(
            lr.to_bits(),
            lu.to_bits(),
            "Logit at index {idx} diverged between repack = true ({lr}) and repack = false ({lu})"
        );
    }

    std::fs::remove_dir_all(&dir)?;
    Ok(())
}

#[test]
fn test_gguf_repacked_forward_group_and_dense_mlp_fused_glu_parity() -> Result<()> {
    use flm_model::modules::{dense_mlp::DenseMlp, linear::RepackedTiles};
    use flm_quant::GgufTile4x8Matrix;

    let hidden = 256usize;
    let inter = 32usize;
    let num_tokens = 5usize;
    let w_q = sample_weights(inter, hidden, 31);
    let mut q4k_blocks = vec![BlockQ4_K::default(); inter];
    for (row, blk) in w_q
        .chunks_exact(hidden)
        .zip(q4k_blocks.as_chunks_mut::<1>().0.iter_mut())
    {
        quantize_row_q4_k(row, blk);
    }
    let tile_q = GgufTile4x8Matrix::Q4K(repack_q4_k_tile_4x8(&q4k_blocks, inter, hidden)?);
    let proj_q = QuantLinear::from_repacked_tiles(RepackedTiles::Gguf(tile_q));

    let w_k = sample_weights(inter, hidden, 32);
    let mut q6k_blocks = vec![BlockQ6_K::zeroed(); inter];
    for (row, blk) in w_k
        .chunks_exact(hidden)
        .zip(q6k_blocks.as_chunks_mut::<1>().0.iter_mut())
    {
        quantize_row_q6_k(row, blk);
    }
    let tile_k = GgufTile4x8Matrix::Q6K(repack_q6_k_tile_4x8(&q6k_blocks, inter, hidden)?);
    let proj_k = QuantLinear::from_repacked_tiles(RepackedTiles::Gguf(tile_k));

    let w_v = sample_weights(inter, hidden, 33);
    let mut q8_blocks = vec![
        BlockQ8_0 {
            d: 0,
            qs: [0i8; 32],
        };
        inter * 8
    ];
    for (row, blk) in w_v
        .chunks_exact(hidden)
        .zip(q8_blocks.as_chunks_mut::<8>().0.iter_mut())
    {
        quantize_row_q8_0(row, blk);
    }
    let tile_v = GgufTile4x8Matrix::Q8_0(repack_q8_0_tile_4x8(&q8_blocks, inter, hidden)?);
    let proj_v = QuantLinear::from_repacked_tiles(RepackedTiles::Gguf(tile_v));

    let x_batch = sample_activations(num_tokens * hidden, 40);

    // 1. Verify QuantLinear::forward_group with RepackedTiles::Gguf matches per-projection forward_batch
    let mut grp_q = vec![0.0f32; num_tokens * inter];
    let mut grp_k = vec![0.0f32; num_tokens * inter];
    let mut grp_v = vec![0.0f32; num_tokens * inter];
    QuantLinear::forward_group(
        [&proj_q, &proj_k, &proj_v],
        &x_batch,
        num_tokens,
        [&mut grp_q, &mut grp_k, &mut grp_v],
    );

    let mut ref_q = vec![0.0f32; num_tokens * inter];
    let mut ref_k = vec![0.0f32; num_tokens * inter];
    let mut ref_v = vec![0.0f32; num_tokens * inter];
    proj_q.forward_batch(&x_batch, num_tokens, &mut ref_q);
    proj_k.forward_batch(&x_batch, num_tokens, &mut ref_k);
    proj_v.forward_batch(&x_batch, num_tokens, &mut ref_v);
    assert_eq!(grp_q, ref_q);
    assert_eq!(grp_k, ref_k);
    assert_eq!(grp_v, ref_v);

    // 2. Verify DenseMlp::forward (M=1) and DenseMlp::forward_batch (M=5) with RepackedTiles::Gguf
    let w_down = sample_weights(hidden, inter, 34);
    let mut down_q8_blocks = vec![
        BlockQ8_0 {
            d: 0,
            qs: [0i8; 32],
        };
        hidden
    ];
    for (row, blk) in w_down
        .chunks_exact(inter)
        .zip(down_q8_blocks.as_chunks_mut::<1>().0.iter_mut())
    {
        quantize_row_q8_0(row, blk);
    }
    let tile_down = GgufTile4x8Matrix::Q8_0(repack_q8_0_tile_4x8(&down_q8_blocks, hidden, inter)?);
    let proj_down = QuantLinear::from_repacked_tiles(RepackedTiles::Gguf(tile_down));

    for use_geglu in [false, true] {
        let mlp =
            DenseMlp::new(proj_q.clone(), proj_v.clone(), proj_down.clone()).with_geglu(use_geglu);
        let mut out_batch = vec![0.0f32; num_tokens * hidden];
        mlp.forward_batch(&x_batch, num_tokens, &mut out_batch);

        for (t, x_tok) in x_batch.chunks_exact(hidden).enumerate() {
            let mut out_single = vec![0.0f32; hidden];
            mlp.forward(x_tok, &mut out_single);
            for (c, (&got_b, &got_s)) in out_batch[t * hidden..(t + 1) * hidden]
                .iter()
                .zip(out_single.iter())
                .enumerate()
            {
                assert_eq!(
                    got_b.to_bits(),
                    got_s.to_bits(),
                    "DenseMlp (geglu={use_geglu}) GGUF fused batch vs single mismatch at ({t}, {c})"
                );
            }
        }
    }

    Ok(())
}
