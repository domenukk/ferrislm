// verification-level: V5
//! End-to-end native MLX `2`/`3`/`5`/`6`-bit (`AffineSubByteBits`, `Track L201`) model loading,
//! `WeightMap` validation, CPU forward, and live Vulkan GPU decode parity tests:
//! 1. `Qwen3.6-35B-A3B-MLX-6bit`-style hybrid `KDA` (`in_proj_qkv` + `in_proj_a` row slicing)
//!    + `GQA` (with `attn_output_gate` deinterleaving) + `switch_mlp` `MoE` + `shared_expert`
//!    + quantized `embed_tokens` + `lm_head` at `6`-bit (`group_size = 64`, `BF16` scales/biases).
//! 2. Dense `2`-bit, `3`-bit, and `5`-bit models across both `BF16` and `F16` scales/biases,
//!    verifying `load_model`, CPU forward, and live Vulkan GPU decode (`max_diff < 1e-2`, exact argmax).
//! 3. `Qwen3.6` exact `in_proj_qkv` geometry `[8192, 384]` (`in_f = 2048, bits = 6`) `WeightMap`
//!    validation and lossless row slicing verification.
//! 4. Sub-`F16` `BF16` scale preservation (`1e-9`) on CPU + Vulkan `QuantLinear::forward_gpu` (`M=3`)
//!    and `WeightMap::validate_spec` rejection of corrupt `U32` trailing dimensions.
#![cfg(test)]

use std::{collections::BTreeMap, fs, path::Path, sync::Arc};

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::{DType, Result, Shape};
use flm_model::{
    arch::ArchRegistry,
    loader::{ActiveLayerMask, load_model_from_dir_with_arch_and_layer_mask},
    model::{
        AttentionModule, ForwardParams, GraphWeights, LayerState, MlpModule, Model, ModelState,
    },
    modules::linear::{QuantLinear, RepackedTiles},
    weights::WeightMap,
};
use flm_ops::{CpuDevice, registry::KernelRegistry};
use flm_quant::{
    AffineSubByteBits, packed_affine_bits_row_words, quantize_affine_bits_with_scale_dtype,
};
use flm_safetensors::{DeclaredTensor, SafeTensors, SafeTensorsWriter};
use flm_testkit::{gpu, tolerance};
use gpu_compute::{CommandStream, ComputeDevice, DeviceAlloc, vulkan::Context};

const QUANT_GS: usize = 64;
const TEST_MAX_SEQ_LEN: usize = 32;
const TEST_ARENA_WORDS: usize = 512 * 1024;
const MAX_CPU_GPU_DIFF: f32 = 1e-2;

const HYBRID_HIDDEN: usize = 128;
const HYBRID_VOCAB: usize = 64;
const HYBRID_NUM_LAYERS: usize = 2;
const HYBRID_Q_HEADS: usize = 4;
const HYBRID_KV_HEADS: usize = 2;
const HYBRID_GQA_HEAD_DIM: usize = 32;
const HYBRID_KDA_KEY_HEADS: usize = 2;
const HYBRID_KDA_VAL_HEADS: usize = 4;
const HYBRID_KDA_HEAD_DIM: usize = 128;
const HYBRID_CONV_K: usize = 4;
const HYBRID_N_EXPERTS: usize = 4;
const HYBRID_TOP_K: usize = 2;
const HYBRID_MOE_INTER: usize = 128;

const DENSE_HIDDEN: usize = 128;
const DENSE_VOCAB: usize = 64;
const DENSE_NUM_LAYERS: usize = 2;
const DENSE_INTER: usize = 192;
const DENSE_Q_HEADS: usize = 4;
const DENSE_KV_HEADS: usize = 2;
const DENSE_HEAD_DIM: usize = 32;

const QWEN36_HIDDEN: usize = 2048;
const QWEN36_VOCAB: usize = 64;
const QWEN36_KDA_KEY_HEADS: usize = 16;
const QWEN36_KDA_VAL_HEADS: usize = 32;
const QWEN36_KDA_HEAD_DIM: usize = 128;
const QWEN36_FUSED_QKV_ROWS: usize = 8192;
const QWEN36_FUSED_QKV_WORDS_6BIT: usize = 384;
const QWEN36_EXPANDED_ROWS: usize = 4096;

fn compute_err(err: impl std::fmt::Display) -> flm_common::Error {
    flm_common::Error::Compute(err.to_string())
}

fn seeded_f32(len: usize, seed: u64, amp: f32) -> Vec<f32> {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let [b0, b1, ..] = (rng.next() >> 48).to_le_bytes();
        let unit = f32::from(u16::from_le_bytes([b0, b1])) / 65_536.0_f32 * 2.0 - 1.0;
        out.push(half::bf16::from_f32(unit * amp).to_f32());
    }
    out
}

fn mod_f32(idx: usize, modulus: usize) -> f32 {
    let [lo, ..] = idx.rem_euclid(modulus).to_le_bytes();
    f32::from(lo)
}

fn norm_weights(dim: usize, seed: u64) -> Vec<f32> {
    let mut w = seeded_f32(dim, seed, 0.2);
    for v in &mut w {
        *v += 1.0;
    }
    w
}

fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&half::bf16::from_f32(v).to_bits().to_le_bytes());
    }
    out
}

fn u16_to_le_bytes(vals: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn u32_to_le_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

struct TensorBuilder {
    decls: Vec<DeclaredTensor>,
    payloads: Vec<(String, Vec<u8>)>,
}

impl TensorBuilder {
    fn new() -> Self {
        Self {
            decls: Vec::new(),
            payloads: Vec::new(),
        }
    }

    fn push_bf16(&mut self, name: impl Into<String>, dims: &[usize], vals: &[f32]) -> Result<()> {
        let name = name.into();
        let numel: usize = dims.iter().product();
        assert_eq!(vals.len(), numel, "bf16 tensor {name} length mismatch");
        self.decls.push(DeclaredTensor::new(
            name.clone(),
            DType::BF16,
            Shape::new(dims)?,
        )?);
        self.payloads.push((name, f32_to_bf16_bytes(vals)));
        Ok(())
    }

    fn push_raw_u16(
        &mut self,
        name: impl Into<String>,
        dtype: DType,
        dims: &[usize],
        vals: &[u16],
    ) -> Result<()> {
        let name = name.into();
        let numel: usize = dims.iter().product();
        assert_eq!(vals.len(), numel, "u16 tensor {name} length mismatch");
        self.decls
            .push(DeclaredTensor::new(name.clone(), dtype, Shape::new(dims)?)?);
        self.payloads.push((name, u16_to_le_bytes(vals)));
        Ok(())
    }

    fn push_affine_bits_2d(
        &mut self,
        base: &str,
        (out_f, in_f): (usize, usize),
        (bits, scales_bf16): (AffineSubByteBits, bool),
        (seed, amp): (u64, f32),
    ) -> Result<()> {
        let raw = seeded_f32(out_f * in_f, seed, amp);
        let mat =
            quantize_affine_bits_with_scale_dtype(&raw, out_f, in_f, QUANT_GS, bits, scales_bf16)?;
        let w_cols = packed_affine_bits_row_words(in_f, bits).ok_or_else(|| {
            flm_common::Error::InvalidShape(format!("invalid row words for {in_f} at {bits:?}"))
        })?;
        let g_cols = in_f.div_euclid(QUANT_GS);
        let sb_dtype = if scales_bf16 { DType::BF16 } else { DType::F16 };
        self.decls.push(DeclaredTensor::new(
            format!("{base}.weight"),
            DType::U32,
            Shape::new(&[out_f, w_cols])?,
        )?);
        self.payloads
            .push((format!("{base}.weight"), u32_to_le_bytes(&mat.w_q)));
        self.push_raw_u16(
            format!("{base}.scales"),
            sb_dtype,
            &[out_f, g_cols],
            &mat.scales_f16,
        )?;
        self.push_raw_u16(
            format!("{base}.biases"),
            sb_dtype,
            &[out_f, g_cols],
            &mat.biases_f16,
        )
    }

    fn push_affine_bits_3d(
        &mut self,
        base: &str,
        (n_exp, out_f, in_f): (usize, usize, usize),
        (bits, scales_bf16): (AffineSubByteBits, bool),
        (seed, amp): (u64, f32),
    ) -> Result<()> {
        let rows = n_exp * out_f;
        let raw = seeded_f32(rows * in_f, seed, amp);
        let mat =
            quantize_affine_bits_with_scale_dtype(&raw, rows, in_f, QUANT_GS, bits, scales_bf16)?;
        let w_cols = packed_affine_bits_row_words(in_f, bits).ok_or_else(|| {
            flm_common::Error::InvalidShape(format!("invalid row words for {in_f} at {bits:?}"))
        })?;
        let g_cols = in_f.div_euclid(QUANT_GS);
        let sb_dtype = if scales_bf16 { DType::BF16 } else { DType::F16 };
        self.decls.push(DeclaredTensor::new(
            format!("{base}.weight"),
            DType::U32,
            Shape::new(&[n_exp, out_f, w_cols])?,
        )?);
        self.payloads
            .push((format!("{base}.weight"), u32_to_le_bytes(&mat.w_q)));
        self.push_raw_u16(
            format!("{base}.scales"),
            sb_dtype,
            &[n_exp, out_f, g_cols],
            &mat.scales_f16,
        )?;
        self.push_raw_u16(
            format!("{base}.biases"),
            sb_dtype,
            &[n_exp, out_f, g_cols],
            &mat.biases_f16,
        )
    }

    fn write_to(self, path: &Path) -> Result<()> {
        let mut buf = Vec::new();
        let mut writer = SafeTensorsWriter::new(&mut buf, self.decls, BTreeMap::new())?;
        for (name, bytes) in &self.payloads {
            writer.write_tensor(name, bytes)?;
        }
        let receipt = writer.finish()?;
        assert!(receipt.total_bytes > 0);
        fs::write(path, buf)?;
        Ok(())
    }
}

fn push_hybrid_kda_layer(
    tb: &mut TensorBuilder,
    layer: usize,
    qspec: (AffineSubByteBits, bool),
    base_seed: u64,
) -> Result<()> {
    let fused_qkv_rows =
        HYBRID_KDA_KEY_HEADS * HYBRID_KDA_HEAD_DIM * 2 + HYBRID_KDA_VAL_HEADS * HYBRID_KDA_HEAD_DIM;
    let expanded_rows = HYBRID_KDA_VAL_HEADS * HYBRID_KDA_HEAD_DIM;
    let p = format!("model.layers.{layer}.linear_attn");
    for (suffix, dims, seed_off, amp) in [
        (
            "in_proj_qkv",
            (fused_qkv_rows, HYBRID_HIDDEN),
            10u64,
            0.25f32,
        ),
        ("in_proj_z", (expanded_rows, HYBRID_HIDDEN), 11, 0.25),
        ("in_proj_a", (HYBRID_KDA_VAL_HEADS, HYBRID_HIDDEN), 12, 0.25),
        ("in_proj_b", (HYBRID_KDA_VAL_HEADS, HYBRID_HIDDEN), 13, 0.25),
        ("out_proj", (HYBRID_HIDDEN, expanded_rows), 14, 0.12),
    ] {
        tb.push_affine_bits_2d(
            &format!("{p}.{suffix}"),
            dims,
            qspec,
            (base_seed + seed_off, amp),
        )?;
    }
    tb.push_bf16(
        format!("{p}.conv1d.weight"),
        &[fused_qkv_rows, HYBRID_CONV_K, 1],
        &seeded_f32(fused_qkv_rows * HYBRID_CONV_K, base_seed + 15, 0.2),
    )?;
    let a_log: Vec<f32> = seeded_f32(HYBRID_KDA_VAL_HEADS, base_seed + 16, 0.4)
        .into_iter()
        .map(|v| v - 1.0)
        .collect();
    tb.push_bf16(format!("{p}.A_log"), &[HYBRID_KDA_VAL_HEADS], &a_log)?;
    tb.push_bf16(
        format!("{p}.dt_bias"),
        &[HYBRID_KDA_VAL_HEADS],
        &seeded_f32(HYBRID_KDA_VAL_HEADS, base_seed + 17, 0.3),
    )?;
    tb.push_bf16(
        format!("{p}.norm.weight"),
        &[HYBRID_KDA_HEAD_DIM],
        &norm_weights(HYBRID_KDA_HEAD_DIM, base_seed + 18),
    )
}

fn push_hybrid_gqa_layer(
    tb: &mut TensorBuilder,
    layer: usize,
    qspec: (AffineSubByteBits, bool),
    base_seed: u64,
) -> Result<()> {
    let q_gate_rows = HYBRID_Q_HEADS * HYBRID_GQA_HEAD_DIM * 2;
    let kv_rows = HYBRID_KV_HEADS * HYBRID_GQA_HEAD_DIM;
    let p = format!("model.layers.{layer}.self_attn");
    for (suffix, dims, seed_off, amp) in [
        ("q_proj", (q_gate_rows, HYBRID_HIDDEN), 20u64, 0.25f32),
        ("k_proj", (kv_rows, HYBRID_HIDDEN), 21, 0.25),
        ("v_proj", (kv_rows, HYBRID_HIDDEN), 22, 0.25),
        (
            "o_proj",
            (HYBRID_HIDDEN, HYBRID_Q_HEADS * HYBRID_GQA_HEAD_DIM),
            23,
            0.15,
        ),
    ] {
        tb.push_affine_bits_2d(
            &format!("{p}.{suffix}"),
            dims,
            qspec,
            (base_seed + seed_off, amp),
        )?;
    }
    tb.push_bf16(
        format!("{p}.q_norm.weight"),
        &[HYBRID_GQA_HEAD_DIM],
        &norm_weights(HYBRID_GQA_HEAD_DIM, base_seed + 24),
    )?;
    tb.push_bf16(
        format!("{p}.k_norm.weight"),
        &[HYBRID_GQA_HEAD_DIM],
        &norm_weights(HYBRID_GQA_HEAD_DIM, base_seed + 25),
    )
}

fn push_hybrid_moe_layer(
    tb: &mut TensorBuilder,
    layer: usize,
    qspec: (AffineSubByteBits, bool),
    base_seed: u64,
) -> Result<()> {
    let mlp = format!("model.layers.{layer}.mlp");
    tb.push_bf16(
        format!("{mlp}.gate.weight"),
        &[HYBRID_N_EXPERTS, HYBRID_HIDDEN],
        &seeded_f32(HYBRID_N_EXPERTS * HYBRID_HIDDEN, base_seed + 40, 0.35),
    )?;
    tb.push_bf16(
        format!("{mlp}.shared_expert_gate.weight"),
        &[1, HYBRID_HIDDEN],
        &seeded_f32(HYBRID_HIDDEN, base_seed + 41, 0.25),
    )?;
    for (suffix, dims, seed_off, amp) in [
        (
            "shared_expert.gate_proj",
            (HYBRID_MOE_INTER, HYBRID_HIDDEN),
            42u64,
            0.3f32,
        ),
        (
            "shared_expert.up_proj",
            (HYBRID_MOE_INTER, HYBRID_HIDDEN),
            43,
            0.3,
        ),
        (
            "shared_expert.down_proj",
            (HYBRID_HIDDEN, HYBRID_MOE_INTER),
            44,
            0.15,
        ),
    ] {
        tb.push_affine_bits_2d(
            &format!("{mlp}.{suffix}"),
            dims,
            qspec,
            (base_seed + seed_off, amp),
        )?;
    }
    for (suffix, dims, seed_off, amp) in [
        (
            "switch_mlp.gate_proj",
            (HYBRID_N_EXPERTS, HYBRID_MOE_INTER, HYBRID_HIDDEN),
            50u64,
            0.3f32,
        ),
        (
            "switch_mlp.up_proj",
            (HYBRID_N_EXPERTS, HYBRID_MOE_INTER, HYBRID_HIDDEN),
            51,
            0.3,
        ),
        (
            "switch_mlp.down_proj",
            (HYBRID_N_EXPERTS, HYBRID_HIDDEN, HYBRID_MOE_INTER),
            52,
            0.15,
        ),
    ] {
        tb.push_affine_bits_3d(
            &format!("{mlp}.{suffix}"),
            dims,
            qspec,
            (base_seed + seed_off, amp),
        )?;
    }
    Ok(())
}

fn write_qwen36_style_6bit_checkpoint(dir: &Path) -> Result<()> {
    let config = format!(
        r#"{{
  "architectures": ["Qwen3_6_35BForConditionalGeneration"],
  "model_type": "qwen3_5_moe",
  "quantization": {{ "group_size": {QUANT_GS}, "bits": 6 }},
  "text_config": {{
    "hidden_size": {HYBRID_HIDDEN},
    "num_hidden_layers": {HYBRID_NUM_LAYERS},
    "vocab_size": {HYBRID_VOCAB},
    "max_position_embeddings": 256,
    "num_attention_heads": {HYBRID_Q_HEADS},
    "num_key_value_heads": {HYBRID_KV_HEADS},
    "head_dim": {HYBRID_GQA_HEAD_DIM},
    "attn_output_gate": true,
    "full_attention_interval": 2,
    "linear_conv_kernel_dim": {HYBRID_CONV_K},
    "linear_key_head_dim": {HYBRID_KDA_HEAD_DIM},
    "linear_num_key_heads": {HYBRID_KDA_KEY_HEADS},
    "linear_num_value_heads": {HYBRID_KDA_VAL_HEADS},
    "linear_value_head_dim": {HYBRID_KDA_HEAD_DIM},
    "num_experts": {HYBRID_N_EXPERTS},
    "num_experts_per_tok": {HYBRID_TOP_K},
    "moe_intermediate_size": {HYBRID_MOE_INTER},
    "shared_expert_intermediate_size": {HYBRID_MOE_INTER},
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": false,
    "rope_parameters": {{
      "rope_type": "default",
      "rope_theta": 10000000.0,
      "partial_rotary_factor": 0.25
    }}
  }}
}}"#
    );
    fs::write(dir.join("config.json"), config)?;

    let qspec = (AffineSubByteBits::Six, true);
    let mut tb = TensorBuilder::new();
    tb.push_affine_bits_2d(
        "model.embed_tokens",
        (HYBRID_VOCAB, HYBRID_HIDDEN),
        qspec,
        (11, 0.45),
    )?;
    tb.push_bf16(
        "model.norm.weight",
        &[HYBRID_HIDDEN],
        &norm_weights(HYBRID_HIDDEN, 13),
    )?;
    tb.push_affine_bits_2d("lm_head", (HYBRID_VOCAB, HYBRID_HIDDEN), qspec, (17, 0.35))?;

    for l in 0..HYBRID_NUM_LAYERS {
        let base_seed = 1000 + (l as u64) * 100;
        tb.push_bf16(
            format!("model.layers.{l}.input_layernorm.weight"),
            &[HYBRID_HIDDEN],
            &norm_weights(HYBRID_HIDDEN, base_seed + 1),
        )?;
        tb.push_bf16(
            format!("model.layers.{l}.post_attention_layernorm.weight"),
            &[HYBRID_HIDDEN],
            &norm_weights(HYBRID_HIDDEN, base_seed + 2),
        )?;
        if l == 0 {
            push_hybrid_kda_layer(&mut tb, l, qspec, base_seed)?;
        } else {
            push_hybrid_gqa_layer(&mut tb, l, qspec, base_seed)?;
        }
        push_hybrid_moe_layer(&mut tb, l, qspec, base_seed)?;
    }
    tb.write_to(&dir.join("model.safetensors"))
}

fn write_dense_affine_bits_checkpoint(
    dir: &Path,
    bits: AffineSubByteBits,
    scales_bf16: bool,
    seed_offset: u64,
) -> Result<()> {
    let bits_num = bits.bits();
    let config = format!(
        r#"{{
  "architectures": ["Qwen3ForCausalLM"],
  "model_type": "qwen3",
  "quantization": {{ "group_size": {QUANT_GS}, "bits": {bits_num} }},
  "hidden_size": {DENSE_HIDDEN},
  "num_hidden_layers": {DENSE_NUM_LAYERS},
  "vocab_size": {DENSE_VOCAB},
  "max_position_embeddings": 256,
  "intermediate_size": {DENSE_INTER},
  "num_attention_heads": {DENSE_Q_HEADS},
  "num_key_value_heads": {DENSE_KV_HEADS},
  "head_dim": {DENSE_HEAD_DIM},
  "rms_norm_eps": 1e-6,
  "tie_word_embeddings": false,
  "rope_theta": 1000000.0
}}"#
    );
    fs::write(dir.join("config.json"), config)?;

    let qspec = (bits, scales_bf16);
    let mut tb = TensorBuilder::new();
    tb.push_affine_bits_2d(
        "model.embed_tokens",
        (DENSE_VOCAB, DENSE_HIDDEN),
        qspec,
        (seed_offset + 1, 0.5),
    )?;
    tb.push_bf16(
        "model.norm.weight",
        &[DENSE_HIDDEN],
        &norm_weights(DENSE_HIDDEN, seed_offset + 2),
    )?;
    tb.push_affine_bits_2d(
        "lm_head",
        (DENSE_VOCAB, DENSE_HIDDEN),
        qspec,
        (seed_offset + 3, 0.35),
    )?;

    let q_rows = DENSE_Q_HEADS * DENSE_HEAD_DIM;
    let kv_rows = DENSE_KV_HEADS * DENSE_HEAD_DIM;
    for l in 0..DENSE_NUM_LAYERS {
        let base_seed = seed_offset + 100 + (l as u64) * 50;
        tb.push_bf16(
            format!("model.layers.{l}.input_layernorm.weight"),
            &[DENSE_HIDDEN],
            &norm_weights(DENSE_HIDDEN, base_seed + 1),
        )?;
        tb.push_bf16(
            format!("model.layers.{l}.post_attention_layernorm.weight"),
            &[DENSE_HIDDEN],
            &norm_weights(DENSE_HIDDEN, base_seed + 2),
        )?;
        for (path, dims, seed_off, amp) in [
            ("self_attn.q_proj", (q_rows, DENSE_HIDDEN), 10u64, 0.3f32),
            ("self_attn.k_proj", (kv_rows, DENSE_HIDDEN), 11, 0.3),
            ("self_attn.v_proj", (kv_rows, DENSE_HIDDEN), 12, 0.3),
            ("self_attn.o_proj", (DENSE_HIDDEN, q_rows), 13, 0.18),
            ("mlp.gate_proj", (DENSE_INTER, DENSE_HIDDEN), 20, 0.3),
            ("mlp.up_proj", (DENSE_INTER, DENSE_HIDDEN), 21, 0.3),
            ("mlp.down_proj", (DENSE_HIDDEN, DENSE_INTER), 22, 0.15),
        ] {
            tb.push_affine_bits_2d(
                &format!("model.layers.{l}.{path}"),
                dims,
                qspec,
                (base_seed + seed_off, amp),
            )?;
        }
        tb.push_bf16(
            format!("model.layers.{l}.self_attn.q_norm.weight"),
            &[DENSE_HEAD_DIM],
            &norm_weights(DENSE_HEAD_DIM, base_seed + 14),
        )?;
        tb.push_bf16(
            format!("model.layers.{l}.self_attn.k_norm.weight"),
            &[DENSE_HEAD_DIM],
            &norm_weights(DENSE_HEAD_DIM, base_seed + 15),
        )?;
    }
    tb.write_to(&dir.join("model.safetensors"))
}

fn try_vulkan_device() -> Result<Option<(Arc<dyn ComputeDevice>, KernelRegistry)>> {
    let ctx = match Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            if gpu::require_gpu_env() {
                return Err(compute_err(format!(
                    "{} set but Vulkan init failed: {err}",
                    gpu::ENV_REQUIRE_GPU
                )));
            }
            gpu::warn_no_gpu();
            return Ok(None);
        }
    };
    let dev: Arc<dyn ComputeDevice> = ctx;
    let reg = KernelRegistry::new(Arc::clone(&dev)).map_err(compute_err)?;
    Ok(Some((dev, reg)))
}

fn advance_device_seq(state: &mut ModelState) {
    for ls in &mut state.layers {
        if let LayerState::Gqa(cache) = ls {
            cache.len = cache.len.saturating_add(1);
        }
    }
}

fn run_gpu_decode_sequence(
    dev: &Arc<dyn ComputeDevice>,
    reg: &KernelRegistry,
    model: &Model,
    tokens: &[u32],
) -> Result<Vec<Vec<f32>>> {
    let hidden = model.config.hidden_size;
    let vocab = model.config.vocab_size;
    let weights = GraphWeights::upload(model)?;
    let mut state = model.create_state();
    state.allocate_device(dev.as_ref(), TEST_MAX_SEQ_LEN)?;
    let h_buf = dev.storage::<f32>(hidden).map_err(compute_err)?;
    let arena = dev.storage::<u32>(TEST_ARENA_WORDS).map_err(compute_err)?;
    let out_logits = dev.storage::<f32>(vocab).map_err(compute_err)?;
    let counter_buf = dev.storage_from(&[0u32]).map_err(compute_err)?;

    let mut embedded = vec![0.0_f32; hidden];
    let mut all_logits = Vec::with_capacity(tokens.len());
    for &tok in tokens {
        model
            .word_embeddings
            .dequant_row(tok as usize, &mut embedded);
        h_buf.write(&embedded).map_err(compute_err)?;
        let params = ForwardParams {
            region_pool: None,
            kernels: reg,
            weights: &weights,
            state: &state,
            h_buf: &h_buf,
            arena: &arena,
            out_logits: &out_logits,
            hidden_clip: model.hidden_clip,
            clip_counter_buf: Some(&counter_buf),
            out_token_id: None,
            slot_pool: None,
            profiler: None,
            taps: None,
        };
        let mut cmd = CommandStream::recording(Arc::clone(dev)).map_err(compute_err)?;
        model.record_forward(&mut cmd, &params)?;
        cmd.submit_and_wait().map_err(compute_err)?;
        advance_device_seq(&mut state);
        let mut logits = vec![0.0_f32; vocab];
        out_logits.read_into(&mut logits).map_err(compute_err)?;
        all_logits.push(logits);
    }
    Ok(all_logits)
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(idx, _)| idx)
}

fn verify_dir_cpu_gpu_parity(
    dir: &Path,
    expected_bits: AffineSubByteBits,
    expected_bf16: bool,
    label: &str,
) -> Result<()> {
    let cfg_bytes = fs::read(dir.join("config.json"))?;
    let cfg_val: serde_json::Value = serde_json::from_slice(&cfg_bytes)?;
    let adapter = ArchRegistry::resolve(None, &cfg_val)
        .map_err(|err| flm_common::Error::Config(err.to_string()))?;
    let spec = adapter
        .spec(&cfg_val)
        .map_err(|err| flm_common::Error::Config(err.to_string()))?;
    let st = SafeTensors::open(dir.join("model.safetensors"))?;
    let wmap = WeightMap::validate_spec(&st, &spec)
        .map_err(|err| flm_common::Error::Tensor(err.to_string()))?;
    assert!(
        !wmap.canonical_keys.is_empty(),
        "{label}: expected validated keys"
    );

    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let cpu_model = load_model_from_dir_with_arch_and_layer_mask(
        Arc::clone(&cpu_dev),
        dir,
        None,
        ActiveLayerMask::All,
    )?;
    assert!(cpu_model.requires_per_token_gpu_prefill());

    for (proj_name, lin) in [
        ("word_embeddings", &cpu_model.word_embeddings),
        ("lm_head", &cpu_model.lm_head),
    ] {
        match lin.repacked_tile_4x8() {
            Some(RepackedTiles::AffineBits(mat)) => {
                assert_eq!(mat.bits, expected_bits, "{label}.{proj_name} bits");
                assert_eq!(
                    mat.scales_are_bf16, expected_bf16,
                    "{label}.{proj_name} bf16"
                );
                assert_eq!(mat.group_size, QUANT_GS, "{label}.{proj_name} group_size");
            }
            other => {
                return Err(flm_common::Error::Tensor(format!(
                    "{label}.{proj_name}: expected RepackedTiles::AffineBits, got {other:?}"
                )));
            }
        }
    }

    let tokens = [3u32, 11, 19, 7];
    let vocab = cpu_model.config.vocab_size;
    let mut cpu_state = cpu_model.create_state();
    let mut cpu_logits = Vec::with_capacity(tokens.len());
    for &tok in &tokens {
        let mut out = vec![0.0_f32; vocab];
        cpu_model.forward(&[tok], &mut cpu_state, &mut out)?;
        assert!(
            out.iter().all(|v| v.is_finite()),
            "{label}: CPU logits finite"
        );
        cpu_logits.push(out);
    }

    let mut cpu_batch_state = cpu_model.create_state();
    let mut batch_last = vec![0.0_f32; vocab];
    cpu_model.forward(&tokens, &mut cpu_batch_state, &mut batch_last)?;
    let last_cpu = cpu_logits
        .last()
        .ok_or_else(|| flm_common::Error::Compute("missing last CPU logits".to_owned()))?;
    let batch_diff = tolerance::max_abs_diff(last_cpu, &batch_last);
    assert!(
        batch_diff < 1e-4,
        "{label}: CPU batch vs step max_diff={batch_diff}"
    );

    // Verify `CpuDevice` graph-recorded execution (`QmvAffineBits`, `GatherQmvAffineBits`, `SwigluDownAffineBits`).
    let cpu_reg = KernelRegistry::new(Arc::clone(&cpu_dev))?;
    let cpu_graph_logits = run_gpu_decode_sequence(&cpu_dev, &cpu_reg, &cpu_model, &tokens)?;
    for (step, (c_out, cg_out)) in cpu_logits.iter().zip(cpu_graph_logits.iter()).enumerate() {
        let diff = tolerance::max_abs_diff(c_out, cg_out);
        assert!(
            diff < MAX_CPU_GPU_DIFF,
            "{label} step {step}: CPU vs CpuDevice graph max_diff={diff:.6} >= {MAX_CPU_GPU_DIFF}"
        );
        assert_eq!(
            argmax(c_out),
            argmax(cg_out),
            "{label} step {step}: CpuDevice argmax mismatch"
        );
    }

    let Some((vk_dev, vk_reg)) = try_vulkan_device()? else {
        return Ok(());
    };
    let gpu_model = load_model_from_dir_with_arch_and_layer_mask(
        Arc::clone(&vk_dev),
        dir,
        None,
        ActiveLayerMask::All,
    )?;
    let gpu_logits = run_gpu_decode_sequence(&vk_dev, &vk_reg, &gpu_model, &tokens)?;

    for (step, (c_out, g_out)) in cpu_logits.iter().zip(gpu_logits.iter()).enumerate() {
        assert!(
            g_out.iter().all(|v| v.is_finite()),
            "{label} step {step}: GPU finite"
        );
        let diff = tolerance::max_abs_diff(c_out, g_out);
        let c_top = argmax(c_out);
        let g_top = argmax(g_out);
        assert!(
            diff < MAX_CPU_GPU_DIFF,
            "{label} step {step}: CPU vs Vulkan max_diff={diff:.6} >= {MAX_CPU_GPU_DIFF} (cpu_top={c_top}, gpu_top={g_top})"
        );
        assert_eq!(c_top, g_top, "{label} step {step}: argmax mismatch");
    }
    Ok(())
}

#[test]
fn qwen36_style_6bit_hybrid_kda_gqa_switch_mlp_cpu_gpu_parity() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    write_qwen36_style_6bit_checkpoint(tmp.path())?;
    verify_dir_cpu_gpu_parity(
        tmp.path(),
        AffineSubByteBits::Six,
        true,
        "qwen36_6bit_hybrid_bf16",
    )?;

    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let model = load_model_from_dir_with_arch_and_layer_mask(
        cpu_dev,
        tmp.path(),
        None,
        ActiveLayerMask::All,
    )?;
    let assert_six_bf16 = |lin: &QuantLinear, tag: &str| {
        assert!(
            matches!(
                lin.repacked_tile_4x8(),
                Some(RepackedTiles::AffineBits(m)) if m.bits == AffineSubByteBits::Six && m.scales_are_bf16
            ),
            "{tag} must remain native 6-bit BF16 AffineBits"
        );
    };
    if let AttentionModule::Kda(kda) = &model.layers[0].attention {
        for lin in [
            &kda.q_proj,
            &kda.k_proj,
            &kda.v_proj,
            &kda.f_proj,
            &kda.b_proj,
            &kda.g_proj,
            &kda.o_proj,
        ] {
            assert_six_bf16(lin, "KDA");
        }
    } else {
        return Err(flm_common::Error::Config("expected layer 0 KDA".to_owned()));
    }
    if let AttentionModule::Gqa(gqa) = &model.layers[1].attention {
        for lin in [&gqa.q_proj, &gqa.k_proj, &gqa.v_proj, &gqa.o_proj] {
            assert_six_bf16(lin, "GQA");
        }
    } else {
        return Err(flm_common::Error::Config("expected layer 1 GQA".to_owned()));
    }
    if let MlpModule::Moe(moe) = &model.layers[0].mlp {
        for exp in &moe.experts {
            for lin in [&exp.gate_proj, &exp.up_proj, &exp.down_proj] {
                assert_six_bf16(lin, "switch_mlp MoE expert");
            }
        }
    } else {
        return Err(flm_common::Error::Config("expected layer 0 MoE".to_owned()));
    }
    Ok(())
}

#[test]
fn dense_affine_bits_2_3_5_bit_bf16_and_f16_cpu_gpu_parity() -> Result<()> {
    let cases = [
        (AffineSubByteBits::Two, true, 2100, "dense_2bit_bf16"),
        (AffineSubByteBits::Two, false, 2200, "dense_2bit_f16"),
        (AffineSubByteBits::Three, true, 3100, "dense_3bit_bf16"),
        (AffineSubByteBits::Three, false, 3200, "dense_3bit_f16"),
        (AffineSubByteBits::Five, true, 5100, "dense_5bit_bf16"),
        (AffineSubByteBits::Five, false, 5200, "dense_5bit_f16"),
    ];
    for (bits, scales_bf16, seed_offset, label) in cases {
        let tmp = tempfile::tempdir()?;
        write_dense_affine_bits_checkpoint(tmp.path(), bits, scales_bf16, seed_offset)?;
        verify_dir_cpu_gpu_parity(tmp.path(), bits, scales_bf16, label)?;
    }
    Ok(())
}

fn write_qwen36_8192x384_checkpoint(dir: &Path) -> Result<Vec<u32>> {
    let config = format!(
        r#"{{
  "architectures": ["Qwen3_5ForConditionalGeneration"],
  "model_type": "qwen3_5",
  "quantization": {{ "group_size": {QUANT_GS}, "bits": 6 }},
  "text_config": {{
    "hidden_size": {QWEN36_HIDDEN},
    "num_hidden_layers": 1,
    "vocab_size": {QWEN36_VOCAB},
    "max_position_embeddings": 256,
    "intermediate_size": 128,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "full_attention_interval": 4,
    "linear_conv_kernel_dim": {HYBRID_CONV_K},
    "linear_key_head_dim": {QWEN36_KDA_HEAD_DIM},
    "linear_num_key_heads": {QWEN36_KDA_KEY_HEADS},
    "linear_num_value_heads": {QWEN36_KDA_VAL_HEADS},
    "linear_value_head_dim": {QWEN36_KDA_HEAD_DIM},
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": false,
    "rope_parameters": {{
      "rope_type": "default",
      "rope_theta": 10000000.0,
      "partial_rotary_factor": 0.25
    }}
  }}
}}"#
    );
    fs::write(dir.join("config.json"), config)?;

    let qspec = (AffineSubByteBits::Six, true);
    let mut tb = TensorBuilder::new();
    let w_cols = packed_affine_bits_row_words(QWEN36_HIDDEN, AffineSubByteBits::Six)
        .ok_or_else(|| flm_common::Error::InvalidShape("hidden row words".to_owned()))?;
    assert_eq!(w_cols, QWEN36_FUSED_QKV_WORDS_6BIT);

    let g_cols = QWEN36_HIDDEN.div_euclid(QUANT_GS);
    let total_qkv_words = u32::try_from(QWEN36_FUSED_QKV_ROWS * w_cols)
        .map_err(|err| flm_common::Error::InvalidShape(err.to_string()))?;
    let qkv_words: Vec<u32> = (0u32..total_qkv_words)
        .map(|idx| idx.wrapping_mul(0x9E37_79B1))
        .collect();
    let qkv_s: Vec<u16> = (0..(QWEN36_FUSED_QKV_ROWS * g_cols))
        .map(|idx| half::bf16::from_f32(0.01 + mod_f32(idx, 17) * 0.002).to_bits())
        .collect();
    let qkv_b: Vec<u16> = (0..(QWEN36_FUSED_QKV_ROWS * g_cols))
        .map(|idx| half::bf16::from_f32(-0.05 + mod_f32(idx, 13) * 0.005).to_bits())
        .collect();

    let p = "model.layers.0.linear_attn";
    tb.decls.push(DeclaredTensor::new(
        format!("{p}.in_proj_qkv.weight"),
        DType::U32,
        Shape::new(&[QWEN36_FUSED_QKV_ROWS, QWEN36_FUSED_QKV_WORDS_6BIT])?,
    )?);
    tb.payloads.push((
        format!("{p}.in_proj_qkv.weight"),
        u32_to_le_bytes(&qkv_words),
    ));
    tb.push_raw_u16(
        format!("{p}.in_proj_qkv.scales"),
        DType::BF16,
        &[QWEN36_FUSED_QKV_ROWS, g_cols],
        &qkv_s,
    )?;
    tb.push_raw_u16(
        format!("{p}.in_proj_qkv.biases"),
        DType::BF16,
        &[QWEN36_FUSED_QKV_ROWS, g_cols],
        &qkv_b,
    )?;

    for (name, dims, seed, amp) in [
        (
            "model.embed_tokens",
            (QWEN36_VOCAB, QWEN36_HIDDEN),
            701u64,
            0.2f32,
        ),
        ("lm_head", (QWEN36_VOCAB, QWEN36_HIDDEN), 703, 0.2),
        (
            "model.layers.0.linear_attn.in_proj_z",
            (QWEN36_EXPANDED_ROWS, QWEN36_HIDDEN),
            706,
            0.1,
        ),
        (
            "model.layers.0.linear_attn.in_proj_a",
            (QWEN36_KDA_VAL_HEADS, QWEN36_HIDDEN),
            707,
            0.1,
        ),
        (
            "model.layers.0.linear_attn.in_proj_b",
            (QWEN36_KDA_VAL_HEADS, QWEN36_HIDDEN),
            708,
            0.1,
        ),
        (
            "model.layers.0.linear_attn.out_proj",
            (QWEN36_HIDDEN, QWEN36_EXPANDED_ROWS),
            709,
            0.05,
        ),
        (
            "model.layers.0.mlp.gate_proj",
            (128, QWEN36_HIDDEN),
            714,
            0.1,
        ),
        ("model.layers.0.mlp.up_proj", (128, QWEN36_HIDDEN), 715, 0.1),
        (
            "model.layers.0.mlp.down_proj",
            (QWEN36_HIDDEN, 128),
            716,
            0.1,
        ),
    ] {
        tb.push_affine_bits_2d(name, dims, qspec, (seed, amp))?;
    }
    for (name, dim, seed) in [
        ("model.norm.weight", QWEN36_HIDDEN, 702u64),
        ("model.layers.0.input_layernorm.weight", QWEN36_HIDDEN, 704),
        (
            "model.layers.0.post_attention_layernorm.weight",
            QWEN36_HIDDEN,
            705,
        ),
        (
            "model.layers.0.linear_attn.norm.weight",
            QWEN36_KDA_HEAD_DIM,
            713,
        ),
    ] {
        tb.push_bf16(name, &[dim], &norm_weights(dim, seed))?;
    }
    tb.push_bf16(
        format!("{p}.conv1d.weight"),
        &[QWEN36_FUSED_QKV_ROWS, HYBRID_CONV_K, 1],
        &seeded_f32(QWEN36_FUSED_QKV_ROWS * HYBRID_CONV_K, 710, 0.1),
    )?;
    tb.push_bf16(
        format!("{p}.A_log"),
        &[QWEN36_KDA_VAL_HEADS],
        &seeded_f32(QWEN36_KDA_VAL_HEADS, 711, 0.2),
    )?;
    tb.push_bf16(
        format!("{p}.dt_bias"),
        &[QWEN36_KDA_VAL_HEADS],
        &seeded_f32(QWEN36_KDA_VAL_HEADS, 712, 0.2),
    )?;
    tb.write_to(&dir.join("model.safetensors"))?;
    Ok(qkv_words)
}

#[test]
fn qwen36_exact_in_proj_qkv_8192x384_validates_and_slices_losslessly() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let qkv_words = write_qwen36_8192x384_checkpoint(tmp.path())?;

    let cfg_val: serde_json::Value =
        serde_json::from_slice(&fs::read(tmp.path().join("config.json"))?)?;
    let adapter = ArchRegistry::resolve(None, &cfg_val)
        .map_err(|err| flm_common::Error::Config(err.to_string()))?;
    let spec = adapter
        .spec(&cfg_val)
        .map_err(|err| flm_common::Error::Config(err.to_string()))?;
    let st = SafeTensors::open(tmp.path().join("model.safetensors"))?;
    let wmap = WeightMap::validate_spec(&st, &spec)
        .map_err(|err| flm_common::Error::Tensor(err.to_string()))?;
    assert!(
        wmap.canonical_keys
            .iter()
            .any(|k| k == "model.layers.0.linear_attn.in_proj_qkv.weight")
    );

    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let model = load_model_from_dir_with_arch_and_layer_mask(
        cpu_dev,
        tmp.path(),
        None,
        ActiveLayerMask::All,
    )?;
    let AttentionModule::Kda(kda) = &model.layers[0].attention else {
        return Err(flm_common::Error::Config("expected KDA layer 0".to_owned()));
    };
    let (
        Some(RepackedTiles::AffineBits(q_mat)),
        Some(RepackedTiles::AffineBits(k_mat)),
        Some(RepackedTiles::AffineBits(v_mat)),
    ) = (
        kda.q_proj.repacked_tile_4x8(),
        kda.k_proj.repacked_tile_4x8(),
        kda.v_proj.repacked_tile_4x8(),
    )
    else {
        return Err(flm_common::Error::Tensor(
            "expected AffineBits Q/K/V".to_owned(),
        ));
    };
    assert_eq!(q_mat.bits, AffineSubByteBits::Six);
    assert_eq!(q_mat.out_features, QWEN36_EXPANDED_ROWS);
    assert_eq!(q_mat.in_features, QWEN36_HIDDEN);
    assert_eq!(
        q_mat.w_q.len(),
        QWEN36_EXPANDED_ROWS * QWEN36_FUSED_QKV_WORDS_6BIT
    );
    let head0_words = QWEN36_KDA_HEAD_DIM * QWEN36_FUSED_QKV_WORDS_6BIT;
    assert_eq!(&q_mat.w_q[..head0_words], &qkv_words[..head0_words]);
    assert_eq!(
        &q_mat.w_q[head0_words..head0_words * 2],
        &qkv_words[..head0_words]
    );
    let k_src_off = (QWEN36_KDA_KEY_HEADS * QWEN36_KDA_HEAD_DIM) * QWEN36_FUSED_QKV_WORDS_6BIT;
    assert_eq!(
        &k_mat.w_q[..head0_words],
        &qkv_words[k_src_off..k_src_off + head0_words]
    );
    let v_src_off = (QWEN36_KDA_KEY_HEADS * QWEN36_KDA_HEAD_DIM * 2) * QWEN36_FUSED_QKV_WORDS_6BIT;
    assert_eq!(&v_mat.w_q[..], &qkv_words[v_src_off..]);
    Ok(())
}

#[test]
fn affine_bits_preserves_bf16_sub_f16_scales_on_cpu_and_gpu_and_rejects_bad_shape() -> Result<()> {
    const OUT_F: usize = 32;
    const IN_F: usize = 128;
    const BF16_TINY_SCALE: f32 = 1e-9_f32;
    let raw: Vec<f32> = (0..(OUT_F * IN_F))
        .map(|i| (mod_f32(i, 37) - 18.0) * BF16_TINY_SCALE)
        .collect();
    let mat = quantize_affine_bits_with_scale_dtype(
        &raw,
        OUT_F,
        IN_F,
        QUANT_GS,
        AffineSubByteBits::Six,
        true,
    )?;
    assert!(mat.scales_are_bf16);
    assert!(mat.scales_f32().iter().all(|&s| s > 0.0));
    let lin = QuantLinear::from_repacked_tiles(RepackedTiles::AffineBits(mat));
    let x_batch: Vec<f32> = (0..(3 * IN_F))
        .map(|i| (mod_f32(i, 19) - 9.0) * 1e6_f32)
        .collect();
    let mut cpu_out = vec![0.0_f32; 3 * OUT_F];
    lin.forward_batch(&x_batch, 3, &mut cpu_out);
    assert!(cpu_out.iter().any(|v| v.abs() > 1e-4));
    if let Some((_vk_dev, vk_reg)) = try_vulkan_device()? {
        let mut gpu_out = vec![0.0_f32; 3 * OUT_F];
        let plan = lin.forward_gpu(&vk_reg, &x_batch, 3, &mut gpu_out)?;
        tracing::debug!(
            ?plan,
            "executed batched QuantLinear::forward_gpu on AffineBits"
        );
        let diff = tolerance::max_abs_diff(&cpu_out, &gpu_out);
        assert!(
            diff < 1e-3,
            "BF16 tiny-scale QuantLinear::forward_gpu M=3 max_diff={diff:.6}"
        );
    }

    let tmp = tempfile::tempdir()?;
    write_dense_affine_bits_checkpoint(tmp.path(), AffineSubByteBits::Six, true, 9100)?;
    let cfg_val: serde_json::Value =
        serde_json::from_slice(&fs::read(tmp.path().join("config.json"))?)?;
    let adapter = ArchRegistry::resolve(None, &cfg_val)
        .map_err(|err| flm_common::Error::Config(err.to_string()))?;
    let spec = adapter
        .spec(&cfg_val)
        .map_err(|err| flm_common::Error::Config(err.to_string()))?;
    let good_st = SafeTensors::open(tmp.path().join("model.safetensors"))?;
    let mut bad_tb = TensorBuilder::new();
    for name in good_st.tensor_names() {
        let desc = good_st
            .desc(name)
            .ok_or_else(|| flm_common::Error::Tensor(format!("missing tensor {name}")))?;
        if name == "lm_head.weight" {
            let bad_words = vec![0u32; DENSE_VOCAB * 21];
            bad_tb.decls.push(DeclaredTensor::new(
                name.to_owned(),
                DType::U32,
                Shape::new(&[DENSE_VOCAB, 21])?,
            )?);
            bad_tb
                .payloads
                .push((name.to_owned(), u32_to_le_bytes(&bad_words)));
        } else {
            let bytes = good_st.tensor_bytes(name)?.to_vec();
            bad_tb.decls.push(DeclaredTensor::new(
                name.to_owned(),
                desc.dtype,
                desc.shape,
            )?);
            bad_tb.payloads.push((name.to_owned(), bytes));
        }
    }
    let bad_path = tmp.path().join("bad.safetensors");
    bad_tb.write_to(&bad_path)?;
    let bad_st = SafeTensors::open(&bad_path)?;
    let Err(err) = WeightMap::validate_spec(&bad_st, &spec) else {
        return Err(flm_common::Error::Tensor(
            "WeightMap must reject corrupt U32 trailing dim 21".to_owned(),
        ));
    };
    assert!(err.to_string().contains("lm_head.weight"), "got: {err}");
    Ok(())
}
