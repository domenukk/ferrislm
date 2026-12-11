// verification-level: V5
//! End-to-end `GigaChat4` (`gigachat4`, `Track L201`) CPU vs Vulkan GPU parity tests:
//! - Mixed `Affine8` spine (`embed_tokens`, `lm_head`, Dense MLP, shared experts, `GDN`, `MLA`, `DSA`)
//!   + `Affine4` routed experts (`switch_mlp`),
//! - Low-rank `GatedNorm` (`pre_post` sandwich norms, `q_a_layernorm` w/ `alpha_q`, `kv_a_layernorm`
//!   w/ `alpha_kv`, `model.norm`),
//! - `GatedDeltaNet` (`in_proj_qkvz`, `in_proj_ba`, `conv1d`, `A_log`, `dt_bias`, `sigmoid` out norm
//!   with `linear_sigmoid_gate_scale = 2.0`),
//! - Absorbed `MLA` (`embed_q` + `unembed_out`, elementwise `gate_proj`, `YaRN` interleaved `RoPE`,
//!   `m^2` scale, `DSA` Lightning Indexer with `seq_len > index_topk`),
//! - `ClampedSwiGLU` (`swiglu_limit = 2.5`) and `final_logit_softcapping = 10.0`,
//! - `F32`/`Bf16` AND `WhtKv4` KV cache parity, multi-token prefill + decode, 2-stage layer-range
//!   split parity, `is_shard_tensor_required_under_mask`, and real 37B checkpoint `WeightMap` smoke.
#![cfg(test)]

use std::{collections::BTreeMap, fs, path::Path, sync::Arc};

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::{DType, KvPrecision, Result, Shape};
use flm_model::{
    arch::{
        ArchRegistry,
        gigachat4::{
            ARCH_ID_GIGACHAT4, GIGACHAT4_NAMER, GigaChat4NormSite, parse_gigachat4_config,
        },
        namer::WeightPart,
    },
    loader::{
        ActiveLayerMask, is_shard_tensor_required_under_mask,
        load_model_from_dir_with_arch_and_layer_mask,
    },
    model::{ForwardParams, GraphWeights, LayerState, Model, ModelState},
    modules::mla::MlaKvEntry,
    weights::WeightMap,
};
use flm_ops::{CpuDevice, registry::KernelRegistry};
use flm_quant::{Estimator, quantize_affine4, quantize_affine8};
use flm_safetensors::{DeclaredTensor, SafeTensors, SafeTensorsWriter};
use flm_testkit::{gpu, tolerance};
use gpu_compute::{CommandStream, ComputeDevice, DeviceAlloc, vulkan::Context};

const HIDDEN: usize = 128;
const VOCAB: usize = 64;
const NUM_LAYERS: usize = 4;
const DENSE_INTER: usize = 192;
const MOE_INTER: usize = 128;
const N_ROUTED: usize = 6;
const TOP_K: usize = 2;
const QUANT_GS: usize = 64;
const NORM_RANK: usize = 4;

const GDN_NK: usize = 2;
const GDN_NV: usize = 4;
const GDN_DK: usize = 128;
const GDN_DV: usize = 128;
const GDN_CONV_K: usize = 4;

const MLA_HEADS: usize = 4;
const MLA_Q_RANK: usize = 64;
const MLA_KV_RANK: usize = 64;
const MLA_NOPE: usize = 64;
const MLA_ROPE: usize = 32;
const MLA_V_DIM: usize = 64;

const DSA_HEADS: usize = 4;
const DSA_HEAD_DIM: usize = 64;
const DSA_TOPK: usize = 3;

const SWIGLU_LIMIT: f32 = 2.5;
const LOGIT_SOFTCAP: f32 = 10.0;
const TEST_MAX_SEQ_LEN: usize = 32;
const TEST_ARENA_WORDS: usize = 512 * 1024;
const MAX_CPU_GPU_DIFF: f32 = 1e-2;
const MAX_SPLIT_DIFF: f32 = 1e-4;
const MAX_CPU_BATCH_DIFF: f32 = 1e-4;
const U16_SCALE_F32: f32 = 65_536.0;
const U24_SCALE_F32: f32 = 16_777_216.0;

fn compute_err(err: impl std::fmt::Display) -> flm_common::Error {
    flm_common::Error::Compute(err.to_string())
}

fn seeded_f32(len: usize, seed: u64, amp: f32) -> Vec<f32> {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let [.., b5, b6, b7] = rng.next().to_le_bytes();
        let lo_u16 = u16::from_le_bytes([b5, b6]);
        let bits_f32 = f32::from(b7).mul_add(U16_SCALE_F32, f32::from(lo_u16));
        let unit = bits_f32 / U24_SCALE_F32 * 2.0 - 1.0;
        out.push(half::bf16::from_f32(unit * amp).to_f32());
    }
    out
}

fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&half::bf16::from_f32(v).to_bits().to_le_bytes());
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

    fn push_affine8_2d(
        &mut self,
        base: &str,
        out_f: usize,
        in_f: usize,
        seed: u64,
        amp: f32,
    ) -> Result<()> {
        let raw = seeded_f32(out_f * in_f, seed, amp);
        let mat = quantize_affine8(&raw, out_f, in_f, QUANT_GS, Estimator::RoundToNearest)?;
        let w_cols = in_f.div_euclid(4);
        let g_cols = in_f.div_euclid(QUANT_GS);
        self.decls.push(DeclaredTensor::new(
            format!("{base}.weight"),
            DType::U32,
            Shape::new(&[out_f, w_cols])?,
        )?);
        self.payloads
            .push((format!("{base}.weight"), u32_to_le_bytes(&mat.w_q)));
        self.push_bf16(format!("{base}.scales"), &[out_f, g_cols], &mat.scales)?;
        self.push_bf16(format!("{base}.biases"), &[out_f, g_cols], &mat.biases)?;
        Ok(())
    }

    fn push_affine8_3d(
        &mut self,
        base: &str,
        d0: usize,
        d1: usize,
        d2: usize,
        seed: u64,
        amp: f32,
    ) -> Result<()> {
        let rows = d0 * d1;
        let raw = seeded_f32(rows * d2, seed, amp);
        let mat = quantize_affine8(&raw, rows, d2, QUANT_GS, Estimator::RoundToNearest)?;
        let w_cols = d2.div_euclid(4);
        let g_cols = d2.div_euclid(QUANT_GS);
        self.decls.push(DeclaredTensor::new(
            format!("{base}.weight"),
            DType::U32,
            Shape::new(&[d0, d1, w_cols])?,
        )?);
        self.payloads
            .push((format!("{base}.weight"), u32_to_le_bytes(&mat.w_q)));
        self.push_bf16(format!("{base}.scales"), &[d0, d1, g_cols], &mat.scales)?;
        self.push_bf16(format!("{base}.biases"), &[d0, d1, g_cols], &mat.biases)?;
        Ok(())
    }

    fn push_affine4_3d(
        &mut self,
        base: &str,
        n_exp: usize,
        out_f: usize,
        in_f: usize,
        seed: u64,
        amp: f32,
    ) -> Result<()> {
        let rows = n_exp * out_f;
        let raw = seeded_f32(rows * in_f, seed, amp);
        let mat = quantize_affine4(&raw, rows, in_f, QUANT_GS, Estimator::RoundToNearest)?;
        let w_cols = in_f.div_euclid(8);
        let g_cols = in_f.div_euclid(QUANT_GS);
        self.decls.push(DeclaredTensor::new(
            format!("{base}.weight"),
            DType::U32,
            Shape::new(&[n_exp, out_f, w_cols])?,
        )?);
        self.payloads
            .push((format!("{base}.weight"), u32_to_le_bytes(&mat.w_q)));
        self.push_bf16(
            format!("{base}.scales"),
            &[n_exp, out_f, g_cols],
            &mat.scales,
        )?;
        self.push_bf16(
            format!("{base}.biases"),
            &[n_exp, out_f, g_cols],
            &mat.biases,
        )?;
        Ok(())
    }

    fn push_gated_norm(&mut self, site: GigaChat4NormSite, dim: usize, seed: u64) -> Result<()> {
        let [w_name, up_name, down_name] = GIGACHAT4_NAMER.gated_norm_names(site);
        let mut w = seeded_f32(dim, seed, 0.25);
        for v in &mut w {
            *v += 1.0;
        }
        let up = seeded_f32(NORM_RANK * dim, seed + 1, 0.2);
        let down = seeded_f32(dim * NORM_RANK, seed + 2, 0.2);
        self.push_bf16(w_name.0, &[dim], &w)?;
        self.push_bf16(up_name.0, &[NORM_RANK, dim], &up)?;
        self.push_bf16(down_name.0, &[dim, NORM_RANK], &down)?;
        Ok(())
    }

    fn write_to(self, path: &Path) -> Result<()> {
        let mut buf = Vec::new();
        let mut writer = SafeTensorsWriter::new(&mut buf, self.decls, BTreeMap::new())?;
        for (name, bytes) in &self.payloads {
            writer.write_tensor(name, bytes)?;
        }
        let _receipt = writer.finish()?;
        fs::write(path, buf)?;
        Ok(())
    }
}

fn build_synthetic_gigachat4_config_json(
    swiglu_limit: f32,
    final_logit_softcapping: Option<f32>,
) -> String {
    let softcap_field = match final_logit_softcapping {
        Some(cap) => format!("{cap}"),
        None => "null".to_owned(),
    };
    format!(
        r#"{{
  "architectures": ["GigaChat4ForCausalLM"],
  "model_type": "gigachat4",
  "hidden_size": {HIDDEN},
  "vocab_size": {VOCAB},
  "num_hidden_layers": {NUM_LAYERS},
  "intermediate_size": {DENSE_INTER},
  "moe_intermediate_size": {MOE_INTER},
  "first_k_dense_replace": 1,
  "n_routed_experts": {N_ROUTED},
  "n_shared_experts": 1,
  "num_experts_per_tok": {TOP_K},
  "routed_scaling_factor": 2.5,
  "norm_topk_prob": true,
  "n_group": 1,
  "topk_group": 1,
  "num_attention_heads": {MLA_HEADS},
  "q_lora_rank": {MLA_Q_RANK},
  "kv_lora_rank": {MLA_KV_RANK},
  "qk_nope_head_dim": {MLA_NOPE},
  "qk_rope_head_dim": {MLA_ROPE},
  "v_head_dim": {MLA_V_DIM},
  "max_position_embeddings": 131072,
  "rope_theta": 100000.0,
  "rope_interleave": true,
  "rope_scaling": {{
    "rope_type": "yarn",
    "factor": 32.0,
    "beta_fast": 32,
    "beta_slow": 1,
    "mscale": 1.0,
    "mscale_all_dim": 1.0,
    "original_max_position_embeddings": 32768
  }},
  "use_mla_scaling_factor": true,
  "gated_attention": true,
  "use_shared_expert_sigmoid": false,
  "full_attention_layers": [3],
  "dense_attention_layers": [],
  "linear_attention_type": "GigaChat4GatedDeltaNet",
  "linear_num_key_heads": {GDN_NK},
  "linear_num_value_heads": {GDN_NV},
  "linear_key_head_dim": {GDN_DK},
  "linear_value_head_dim": {GDN_DV},
  "linear_conv_kernel_dim": {GDN_CONV_K},
  "linear_use_short_conv": true,
  "linear_gating_type": "gated_rmsnorm_sigmoid",
  "linear_sigmoid_gate_scale": 2.0,
  "linear_attn_o_norm_eps": 1e-6,
  "norm_type": "GatedNorm",
  "layernorm_type": "pre_post",
  "layernorm_gating_weight": 2.0,
  "rms_norm_eps": 1e-6,
  "hidden_act": "silu",
  "swiglu_limit": {swiglu_limit},
  "final_logit_softcapping": {softcap_field},
  "index_n_heads": {DSA_HEADS},
  "index_head_dim": {DSA_HEAD_DIM},
  "index_topk": {DSA_TOPK},
  "tie_word_embeddings": false,
  "quantization": {{
    "group_size": {QUANT_GS},
    "bits": 4,
    "mode": "affine"
  }}
}}"#
    )
}

fn push_synthetic_mla_dsa_layer(
    tb: &mut TensorBuilder,
    layer: usize,
    attn: &str,
    base_seed: u64,
) -> Result<()> {
    tb.push_affine8_2d(
        &format!("{attn}.q_a_proj"),
        MLA_Q_RANK,
        HIDDEN,
        base_seed + 20,
        0.12,
    )?;
    tb.push_gated_norm(
        GigaChat4NormSite::MlaQaLayernorm(layer),
        MLA_Q_RANK,
        base_seed + 21,
    )?;
    tb.push_affine8_2d(
        &format!("{attn}.q_b_proj"),
        MLA_HEADS * (MLA_NOPE + MLA_ROPE),
        MLA_Q_RANK,
        base_seed + 24,
        0.12,
    )?;
    tb.push_affine8_2d(
        &format!("{attn}.kv_a_proj_with_mqa"),
        MLA_KV_RANK + MLA_ROPE,
        HIDDEN,
        base_seed + 25,
        0.12,
    )?;
    tb.push_gated_norm(
        GigaChat4NormSite::MlaKvALayernorm(layer),
        MLA_KV_RANK,
        base_seed + 26,
    )?;
    tb.push_affine8_3d(
        &format!("{attn}.embed_q"),
        MLA_HEADS,
        MLA_KV_RANK,
        MLA_NOPE,
        base_seed + 29,
        0.10,
    )?;
    tb.push_affine8_3d(
        &format!("{attn}.unembed_out"),
        MLA_HEADS,
        MLA_V_DIM,
        MLA_KV_RANK,
        base_seed + 30,
        0.10,
    )?;
    tb.push_affine8_2d(
        &format!("{attn}.gate_proj"),
        MLA_HEADS * MLA_V_DIM,
        HIDDEN,
        base_seed + 31,
        0.20,
    )?;
    tb.push_affine8_2d(
        &format!("{attn}.o_proj"),
        HIDDEN,
        MLA_HEADS * MLA_V_DIM,
        base_seed + 32,
        0.10,
    )?;
    // DSA Lightning Indexer
    let [wq_b, wk, wp] = GIGACHAT4_NAMER.dsa_indexer_names(layer, WeightPart::Weight);
    tb.push_affine8_2d(
        wq_b.as_str().trim_end_matches(".weight"),
        DSA_HEADS * DSA_HEAD_DIM,
        MLA_Q_RANK,
        base_seed + 35,
        0.15,
    )?;
    tb.push_affine8_2d(
        wk.as_str().trim_end_matches(".weight"),
        DSA_HEAD_DIM,
        HIDDEN,
        base_seed + 36,
        0.15,
    )?;
    tb.push_affine8_2d(
        wp.as_str().trim_end_matches(".weight"),
        DSA_HEADS,
        HIDDEN,
        base_seed + 37,
        0.20,
    )?;
    let mut k_norm_w = seeded_f32(DSA_HEAD_DIM, base_seed + 38, 0.2);
    for v in &mut k_norm_w {
        *v += 1.0;
    }
    tb.push_bf16(
        GIGACHAT4_NAMER.dsa_indexer_k_norm_name(layer).0,
        &[DSA_HEAD_DIM],
        &k_norm_w,
    )
}

fn push_synthetic_gdn_layer(tb: &mut TensorBuilder, attn: &str, base_seed: u64) -> Result<()> {
    let gdn_conv_dim = 2 * GDN_NK * GDN_DK + GDN_NV * GDN_DV;
    let gdn_qkvz_rows = gdn_conv_dim + GDN_NV * GDN_DV;
    let gdn_ba_rows = 2 * GDN_NV;

    tb.push_affine8_2d(
        &format!("{attn}.in_proj_qkvz"),
        gdn_qkvz_rows,
        HIDDEN,
        base_seed + 20,
        0.10,
    )?;
    tb.push_affine8_2d(
        &format!("{attn}.in_proj_ba"),
        gdn_ba_rows,
        HIDDEN,
        base_seed + 21,
        0.15,
    )?;
    tb.push_affine8_2d(
        &format!("{attn}.out_proj"),
        HIDDEN,
        GDN_NV * GDN_DV,
        base_seed + 22,
        0.08,
    )?;
    tb.push_bf16(
        format!("{attn}.conv1d.weight"),
        &[gdn_conv_dim, GDN_CONV_K, 1],
        &seeded_f32(gdn_conv_dim * GDN_CONV_K, base_seed + 23, 0.2),
    )?;
    let a_log: Vec<f32> = seeded_f32(GDN_NV, base_seed + 24, 0.5)
        .into_iter()
        .map(|v| v - 1.0)
        .collect();
    tb.push_bf16(format!("{attn}.A_log"), &[GDN_NV], &a_log)?;
    tb.push_bf16(
        format!("{attn}.dt_bias"),
        &[GDN_NV],
        &seeded_f32(GDN_NV, base_seed + 25, 0.3),
    )?;
    let mut o_w = seeded_f32(GDN_DV, base_seed + 26, 0.2);
    for v in &mut o_w {
        *v += 1.0;
    }
    tb.push_bf16(format!("{attn}.norm.weight"), &[GDN_DV], &o_w)
}

fn push_synthetic_layer_mlp(tb: &mut TensorBuilder, layer: usize, base_seed: u64) -> Result<()> {
    let mlp = format!("model.layers.{layer}.mlp");
    if layer == 0 {
        // Dense MLP with amplified gate/up so ClampedSwiGLU (limit=2.5) actively clamps!
        tb.push_affine8_2d(
            &format!("{mlp}.gate_proj"),
            DENSE_INTER,
            HIDDEN,
            base_seed + 50,
            0.9,
        )?;
        tb.push_affine8_2d(
            &format!("{mlp}.up_proj"),
            DENSE_INTER,
            HIDDEN,
            base_seed + 51,
            0.9,
        )?;
        tb.push_affine8_2d(
            &format!("{mlp}.down_proj"),
            HIDDEN,
            DENSE_INTER,
            base_seed + 52,
            0.08,
        )
    } else {
        // MoE layer: BF16 router + e_score_correction_bias + Affine8 shared + Affine4 switch_mlp
        tb.push_bf16(
            format!("{mlp}.gate.weight"),
            &[N_ROUTED, HIDDEN],
            &seeded_f32(N_ROUTED * HIDDEN, base_seed + 50, 0.35),
        )?;
        tb.push_bf16(
            format!("{mlp}.gate.e_score_correction_bias"),
            &[N_ROUTED],
            &seeded_f32(N_ROUTED, base_seed + 51, 0.25),
        )?;
        tb.push_affine8_2d(
            &format!("{mlp}.shared_experts.gate_proj"),
            MOE_INTER,
            HIDDEN,
            base_seed + 52,
            0.9,
        )?;
        tb.push_affine8_2d(
            &format!("{mlp}.shared_experts.up_proj"),
            MOE_INTER,
            HIDDEN,
            base_seed + 53,
            0.9,
        )?;
        tb.push_affine8_2d(
            &format!("{mlp}.shared_experts.down_proj"),
            HIDDEN,
            MOE_INTER,
            base_seed + 54,
            0.08,
        )?;
        tb.push_affine4_3d(
            &format!("{mlp}.switch_mlp.gate_proj"),
            N_ROUTED,
            MOE_INTER,
            HIDDEN,
            base_seed + 55,
            0.9,
        )?;
        tb.push_affine4_3d(
            &format!("{mlp}.switch_mlp.up_proj"),
            N_ROUTED,
            MOE_INTER,
            HIDDEN,
            base_seed + 56,
            0.9,
        )?;
        tb.push_affine4_3d(
            &format!("{mlp}.switch_mlp.down_proj"),
            N_ROUTED,
            HIDDEN,
            MOE_INTER,
            base_seed + 57,
            0.08,
        )
    }
}

fn write_synthetic_gigachat4_checkpoint(
    dir: &Path,
    swiglu_limit: f32,
    final_logit_softcapping: Option<f32>,
) -> Result<()> {
    let config_json = build_synthetic_gigachat4_config_json(swiglu_limit, final_logit_softcapping);
    fs::write(dir.join("config.json"), config_json)?;

    let mut tb = TensorBuilder::new();
    tb.push_affine8_2d("model.embed_tokens", VOCAB, HIDDEN, 0x1001, 0.8)?;
    tb.push_gated_norm(GigaChat4NormSite::FinalNorm, HIDDEN, 0x1010)?;
    // Scaled lm_head so raw logits exceed LOGIT_SOFTCAP=10.0 and visibly engage tanh softcapping.
    tb.push_affine8_2d("lm_head", VOCAB, HIDDEN, 0x1020, 2.2)?;

    for l in 0..NUM_LAYERS {
        let base_seed = 0x2000 + (l as u64) * 0x100;
        tb.push_gated_norm(GigaChat4NormSite::InputLayernorm(l), HIDDEN, base_seed + 1)?;
        tb.push_gated_norm(
            GigaChat4NormSite::PostSelfAttnLayernorm(l),
            HIDDEN,
            base_seed + 4,
        )?;
        tb.push_gated_norm(
            GigaChat4NormSite::PostAttentionLayernorm(l),
            HIDDEN,
            base_seed + 7,
        )?;
        tb.push_gated_norm(
            GigaChat4NormSite::PostFeedforwardLayernorm(l),
            HIDDEN,
            base_seed + 10,
        )?;

        let attn = format!("model.layers.{l}.self_attn");
        if l == 3 {
            push_synthetic_mla_dsa_layer(&mut tb, l, &attn, base_seed)?;
        } else {
            push_synthetic_gdn_layer(&mut tb, &attn, base_seed)?;
        }
        push_synthetic_layer_mlp(&mut tb, l, base_seed)?;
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

fn advance_mla_device_seq(state: &mut ModelState) {
    for ls in &mut state.layers {
        if let LayerState::Mla(cache) = ls {
            cache.entries.push(MlaKvEntry::default());
        }
    }
}

fn set_mla_precision(state: &mut ModelState, precision: KvPrecision) {
    for ls in &mut state.layers {
        if let LayerState::Mla(cache) = ls {
            cache.precision = precision;
        }
    }
}

fn run_gpu_sequence_with_weights(
    dev: &Arc<dyn ComputeDevice>,
    reg: &KernelRegistry,
    model: &Model,
    weights: &GraphWeights,
    tokens: &[u32],
    precision: KvPrecision,
) -> Result<Vec<Vec<f32>>> {
    let mut state = model.create_state();
    set_mla_precision(&mut state, precision);
    state.allocate_device(dev.as_ref(), TEST_MAX_SEQ_LEN)?;
    let h_buf = dev.storage::<f32>(HIDDEN).map_err(compute_err)?;
    let arena = dev.storage::<u32>(TEST_ARENA_WORDS).map_err(compute_err)?;
    let out_logits = dev.storage::<f32>(VOCAB).map_err(compute_err)?;
    let counter_buf = dev.storage_from(&[0u32]).map_err(compute_err)?;

    let mut embedded = vec![0.0_f32; HIDDEN];
    let mut all_logits = Vec::with_capacity(tokens.len());
    for &tok in tokens {
        model
            .word_embeddings
            .dequant_row(tok as usize, &mut embedded);
        h_buf.write(&embedded).map_err(compute_err)?;
        let params = ForwardParams {
            region_pool: None,
            kernels: reg,
            weights,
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
        advance_mla_device_seq(&mut state);
        let mut logits = vec![0.0_f32; VOCAB];
        out_logits.read_into(&mut logits).map_err(compute_err)?;
        all_logits.push(logits);
    }
    Ok(all_logits)
}

fn run_gpu_sequence(
    dev: &Arc<dyn ComputeDevice>,
    reg: &KernelRegistry,
    model: &Model,
    tokens: &[u32],
    precision: KvPrecision,
) -> Result<Vec<Vec<f32>>> {
    let weights = GraphWeights::upload(model)?;
    run_gpu_sequence_with_weights(dev, reg, model, &weights, tokens, precision)
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(idx, _)| idx)
}

#[test]
fn gigachat4_cpu_gpu_f32_prefill_and_decode_parity() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    write_synthetic_gigachat4_checkpoint(tmp.path(), SWIGLU_LIMIT, Some(LOGIT_SOFTCAP))?;

    // Validate WeightMap::validate_spec on the full synthetic checkpoint.
    let cfg_bytes = fs::read(tmp.path().join("config.json"))?;
    let cfg_val: serde_json::Value = serde_json::from_slice(&cfg_bytes)?;
    let adapter = ArchRegistry::resolve(None, &cfg_val)
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    assert_eq!(adapter.id(), ARCH_ID_GIGACHAT4);
    let spec = adapter
        .spec(&cfg_val)
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    let st = SafeTensors::open(tmp.path().join("model.safetensors"))?;
    let wmap = WeightMap::validate_spec(&st, &spec)
        .map_err(|e| flm_common::Error::Tensor(e.to_string()))?;
    assert_ne!(wmap.canonical_keys.len(), 0);

    // Load CPU model and run single-token + batched prefill + decode across 5 tokens (> DSA_TOPK=3).
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let cpu_model = load_model_from_dir_with_arch_and_layer_mask(
        Arc::clone(&cpu_dev),
        tmp.path(),
        None,
        ActiveLayerMask::All,
    )?;
    assert!(cpu_model.requires_per_token_gpu_prefill());
    assert_eq!(cpu_model.final_logit_softcapping, Some(LOGIT_SOFTCAP));

    let tokens = [1u32, 7, 13, 21, 5];
    let mut cpu_state_step = cpu_model.create_state();
    let mut cpu_step_logits = Vec::with_capacity(tokens.len());
    for &tok in &tokens {
        let mut out = vec![0.0_f32; VOCAB];
        cpu_model.forward(&[tok], &mut cpu_state_step, &mut out)?;
        assert!(
            out.iter().all(|v| v.is_finite()),
            "CPU logits must be finite"
        );
        assert!(
            out.iter().all(|v| v.abs() <= LOGIT_SOFTCAP + 1e-4),
            "CPU logits must respect final_logit_softcapping={LOGIT_SOFTCAP}"
        );
        cpu_step_logits.push(out);
    }

    // Batched prefill [1, 7, 13] + decode [21, 5] must match CPU single-token step-by-step.
    let mut cpu_state_batch = cpu_model.create_state();
    let mut batch_prefill_out = vec![0.0_f32; VOCAB];
    cpu_model.forward_batch(
        &tokens[..3],
        &mut cpu_state_batch,
        Some(&mut batch_prefill_out),
    )?;
    let prefill_diff = tolerance::max_abs_diff(&batch_prefill_out, &cpu_step_logits[2]);
    assert!(
        prefill_diff < MAX_CPU_BATCH_DIFF,
        "CPU batched prefill diverged from single-token forward: max_abs={prefill_diff:e}"
    );
    for step in 3..tokens.len() {
        let mut out = vec![0.0_f32; VOCAB];
        cpu_model.forward(&[tokens[step]], &mut cpu_state_batch, &mut out)?;
        let diff = tolerance::max_abs_diff(&out, &cpu_step_logits[step]);
        assert!(
            diff < MAX_CPU_BATCH_DIFF,
            "CPU decode step {step} after batched prefill diverged: max_abs={diff:e}"
        );
    }

    // Gate R non-vacuity: unclamped SwiGLU and uncapped logits MUST measurably change outputs!
    let tmp_unclamped = tempfile::tempdir()?;
    write_synthetic_gigachat4_checkpoint(tmp_unclamped.path(), 0.0, None)?;
    let unclamped_model = load_model_from_dir_with_arch_and_layer_mask(
        Arc::clone(&cpu_dev),
        tmp_unclamped.path(),
        None,
        ActiveLayerMask::All,
    )?;
    let mut unclamped_state = unclamped_model.create_state();
    let mut unclamped_logits = vec![0.0_f32; VOCAB];
    unclamped_model.forward(&[tokens[0]], &mut unclamped_state, &mut unclamped_logits)?;
    let clamp_effect = tolerance::max_abs_diff(&unclamped_logits, &cpu_step_logits[0]);
    assert!(
        clamp_effect > 1e-2,
        "ClampedSwiGLU + final_logit_softcapping produced negligible change ({clamp_effect:e})"
    );

    // Live Vulkan GPU parity across all 5 steps (including DSA sparse eviction at steps 3..4).
    let Some((gpu_dev, reg)) = try_vulkan_device()? else {
        return Ok(());
    };
    let mut gpu_model = load_model_from_dir_with_arch_and_layer_mask(
        Arc::clone(&gpu_dev),
        tmp.path(),
        None,
        ActiveLayerMask::All,
    )?;
    let gpu_logits = run_gpu_sequence(&gpu_dev, &reg, &gpu_model, &tokens, KvPrecision::F32)?;
    for (step, (g, c)) in gpu_logits.iter().zip(cpu_step_logits.iter()).enumerate() {
        assert!(
            g.iter().all(|v| v.is_finite()),
            "GPU step {step} non-finite"
        );
        let max_diff = tolerance::max_abs_diff(g, c);
        assert!(
            max_diff < MAX_CPU_GPU_DIFF,
            "GigaChat4 F32 CPU/GPU parity failed at step {step}: max_diff={max_diff:e} >= {MAX_CPU_GPU_DIFF:e}"
        );
        assert_eq!(
            argmax(g),
            argmax(c),
            "GigaChat4 F32 argmax mismatch at step {step} (max_diff={max_diff:e})"
        );
    }

    // Verify `[OPT-1]` post-upload host-RAM trim preserves `word_embeddings` and bit-exact GPU decode.
    let cached_gw = gpu_model.ensure_graph_weights()?;
    let freed_bytes = gpu_model.trim_gpu_uploaded_repacked_host_copies();
    assert!(
        freed_bytes > 0,
        "expected trim_gpu_uploaded_repacked_host_copies to free uploaded Affine8 + kv_b_proj host bytes"
    );
    let post_trim_logits = run_gpu_sequence_with_weights(
        &gpu_dev,
        &reg,
        &gpu_model,
        &cached_gw,
        &tokens,
        KvPrecision::F32,
    )?;
    for (step, (pt, orig)) in post_trim_logits.iter().zip(gpu_logits.iter()).enumerate() {
        let diff = tolerance::max_abs_diff(pt, orig);
        assert!(
            diff <= 1e-6,
            "post-trim GPU logits diverged at step {step}: max_diff={diff:e}"
        );
    }
    Ok(())
}

#[test]
fn gigachat4_cpu_gpu_wht_kv4_parity() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    write_synthetic_gigachat4_checkpoint(tmp.path(), SWIGLU_LIMIT, Some(LOGIT_SOFTCAP))?;

    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let cpu_model = load_model_from_dir_with_arch_and_layer_mask(
        Arc::clone(&cpu_dev),
        tmp.path(),
        None,
        ActiveLayerMask::All,
    )?;
    // 5 tokens (> DSA_TOPK = 3) exercises sparse DSA Lightning Indexer selection over WHT-KV4 too!
    let tokens = [1u32, 7, 13, 21, 5];
    let mut cpu_state = cpu_model.create_state();
    set_mla_precision(&mut cpu_state, KvPrecision::WhtKv4);
    let mut cpu_logits = Vec::with_capacity(tokens.len());
    for &tok in &tokens {
        let mut out = vec![0.0_f32; VOCAB];
        cpu_model.forward(&[tok], &mut cpu_state, &mut out)?;
        cpu_logits.push(out);
    }

    let Some((gpu_dev, reg)) = try_vulkan_device()? else {
        return Ok(());
    };
    let gpu_model = load_model_from_dir_with_arch_and_layer_mask(
        Arc::clone(&gpu_dev),
        tmp.path(),
        None,
        ActiveLayerMask::All,
    )?;
    let gpu_logits = run_gpu_sequence(&gpu_dev, &reg, &gpu_model, &tokens, KvPrecision::WhtKv4)?;
    for (step, (g, c)) in gpu_logits.iter().zip(cpu_logits.iter()).enumerate() {
        assert!(
            g.iter().all(|v| v.is_finite()),
            "GPU WhtKv4 step {step} non-finite"
        );
        let max_diff = tolerance::max_abs_diff(g, c);
        assert!(
            max_diff < MAX_CPU_GPU_DIFF,
            "GigaChat4 WhtKv4 CPU/GPU parity failed at step {step}: max_diff={max_diff:e} >= {MAX_CPU_GPU_DIFF:e}"
        );
        assert_eq!(
            argmax(g),
            argmax(c),
            "GigaChat4 WhtKv4 argmax mismatch at step {step}"
        );
    }
    Ok(())
}

#[test]
fn gigachat4_two_stage_layer_range_split_and_shard_mask_parity() -> Result<()> {
    // Verify shard-mask classification for every GigaChat4 tensor pattern.
    let stage0_mask = ActiveLayerMask::Range {
        start: 0,
        end: 2,
        include_embed: true,
        include_head: false,
        include_mtp: false,
    };
    let stage1_mask = ActiveLayerMask::Range {
        start: 2,
        end: 4,
        include_embed: false,
        include_head: true,
        include_mtp: false,
    };
    for s0_tensor in [
        "model.embed_tokens.weight",
        "model.layers.0.post_self_attn_layernorm.gate_up_projection.weight",
        "model.layers.0.post_feedforward_layernorm.gate_down_projection.weight",
        "model.layers.1.self_attn.in_proj_qkvz.weight",
        "model.layers.1.self_attn.in_proj_ba.weight",
        "model.layers.1.mlp.switch_mlp.gate_proj.weight",
    ] {
        assert!(is_shard_tensor_required_under_mask(s0_tensor, stage0_mask));
    }
    for s1_tensor in [
        "model.layers.2.self_attn.in_proj_qkvz.weight",
        "model.layers.3.self_attn.embed_q.weight",
        "model.layers.3.self_attn.unembed_out.weight",
        "model.layers.3.self_attn.gate_proj.weight",
        "model.layers.3.self_attn.indexer.wq_b.weight",
        "model.norm.weight",
        "model.norm.gate_up_projection.weight",
        "model.norm.gate_down_projection.weight",
        "lm_head.weight",
    ] {
        assert!(is_shard_tensor_required_under_mask(s1_tensor, stage1_mask));
        assert!(!is_shard_tensor_required_under_mask(s1_tensor, stage0_mask));
    }

    let Some((gpu_dev, reg)) = try_vulkan_device()? else {
        return Ok(());
    };
    let tmp = tempfile::tempdir()?;
    write_synthetic_gigachat4_checkpoint(tmp.path(), SWIGLU_LIMIT, Some(LOGIT_SOFTCAP))?;

    // 5 tokens (> DSA_TOPK = 3) exercises sparse DSA Lightning Indexer selection over WHT-KV4 too!
    let tokens = [1u32, 7, 13, 21, 5];
    let mono_model = load_model_from_dir_with_arch_and_layer_mask(
        Arc::clone(&gpu_dev),
        tmp.path(),
        None,
        ActiveLayerMask::All,
    )?;
    let mono_logits = run_gpu_sequence(&gpu_dev, &reg, &mono_model, &tokens, KvPrecision::F32)?;

    let stage0 = load_model_from_dir_with_arch_and_layer_mask(
        Arc::clone(&gpu_dev),
        tmp.path(),
        None,
        stage0_mask,
    )?;
    let stage1 = load_model_from_dir_with_arch_and_layer_mask(
        Arc::clone(&gpu_dev),
        tmp.path(),
        None,
        stage1_mask,
    )?;
    assert!(stage0.layers[0].is_active() && stage0.layers[1].is_active());
    assert!(!stage0.layers[2].is_active() && !stage0.layers[3].is_active());
    assert!(!stage1.layers[0].is_active() && !stage1.layers[1].is_active());
    assert!(stage1.layers[2].is_active() && stage1.layers[3].is_active());

    let w0 = GraphWeights::upload(&stage0)?;
    let w1 = GraphWeights::upload(&stage1)?;
    let mut st0 = stage0.create_state();
    let mut st1 = stage1.create_state();
    set_mla_precision(&mut st1, KvPrecision::F32);
    st0.allocate_device(gpu_dev.as_ref(), TEST_MAX_SEQ_LEN)?;
    st1.allocate_device(gpu_dev.as_ref(), TEST_MAX_SEQ_LEN)?;

    let h0 = gpu_dev.storage::<f32>(HIDDEN).map_err(compute_err)?;
    let h1 = gpu_dev.storage::<f32>(HIDDEN).map_err(compute_err)?;
    let arena = gpu_dev
        .storage::<u32>(TEST_ARENA_WORDS)
        .map_err(compute_err)?;
    let out_logits = gpu_dev.storage::<f32>(VOCAB).map_err(compute_err)?;
    let counter_buf = gpu_dev.storage_from(&[0u32]).map_err(compute_err)?;
    let mut embedded = vec![0.0_f32; HIDDEN];
    let mut bridge = vec![0.0_f32; HIDDEN];

    for (step, &tok) in tokens.iter().enumerate() {
        stage0
            .word_embeddings
            .dequant_row(tok as usize, &mut embedded);
        h0.write(&embedded).map_err(compute_err)?;
        let p0 = ForwardParams {
            region_pool: None,
            kernels: &reg,
            weights: &w0,
            state: &st0,
            h_buf: &h0,
            arena: &arena,
            out_logits: &out_logits,
            hidden_clip: stage0.hidden_clip,
            clip_counter_buf: Some(&counter_buf),
            out_token_id: None,
            slot_pool: None,
            profiler: None,
            taps: None,
        };
        let mut cmd0 = CommandStream::recording(Arc::clone(&gpu_dev)).map_err(compute_err)?;
        stage0.record_layer_range(&mut cmd0, &p0, 0, 2)?;
        cmd0.submit_and_wait().map_err(compute_err)?;
        advance_mla_device_seq(&mut st0);

        h0.read_into(&mut bridge).map_err(compute_err)?;
        h1.write(&bridge).map_err(compute_err)?;
        let p1 = ForwardParams {
            region_pool: None,
            kernels: &reg,
            weights: &w1,
            state: &st1,
            h_buf: &h1,
            arena: &arena,
            out_logits: &out_logits,
            hidden_clip: stage1.hidden_clip,
            clip_counter_buf: Some(&counter_buf),
            out_token_id: None,
            slot_pool: None,
            profiler: None,
            taps: None,
        };
        let mut cmd1 = CommandStream::recording(Arc::clone(&gpu_dev)).map_err(compute_err)?;
        stage1.record_layer_range(&mut cmd1, &p1, 2, 4)?;
        stage1.record_head(&mut cmd1, &p1)?;
        cmd1.submit_and_wait().map_err(compute_err)?;
        advance_mla_device_seq(&mut st1);

        let mut split_logits = vec![0.0_f32; VOCAB];
        out_logits
            .read_into(&mut split_logits)
            .map_err(compute_err)?;
        let diff = tolerance::max_abs_diff(&split_logits, &mono_logits[step]);
        assert!(
            diff < MAX_SPLIT_DIFF,
            "GigaChat4 2-stage split diverged from monolithic GPU at step {step}: max_diff={diff:e}"
        );
    }
    Ok(())
}

#[test]
fn gigachat4_real_checkpoint_weight_map_and_config_smoke() -> Result<()> {
    let ckpt_dir =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/gigachat4-37b-a4b-4bit");
    let cfg_path = ckpt_dir.join("config.json");
    if !cfg_path.exists() {
        return Ok(());
    }
    let cfg_bytes = fs::read(&cfg_path)?;
    let cfg_val: serde_json::Value = serde_json::from_slice(&cfg_bytes)?;
    let adapter = ArchRegistry::resolve(None, &cfg_val)
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    assert_eq!(adapter.id(), ARCH_ID_GIGACHAT4);
    let gcfg =
        parse_gigachat4_config(&cfg_val).map_err(|e| flm_common::Error::Config(e.to_string()))?;
    assert_eq!(gcfg.hidden_size, 2560);
    assert_eq!(gcfg.num_hidden_layers, 32);
    assert_eq!(
        gcfg.full_attention_layers,
        vec![3, 7, 11, 15, 19, 23, 27, 31]
    );
    let spec = adapter
        .spec(&cfg_val)
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    let st = SafeTensors::open_sharded(ckpt_dir.join("model.safetensors.index.json"))?;
    let wmap = WeightMap::validate_spec(&st, &spec)
        .map_err(|e| flm_common::Error::Tensor(e.to_string()))?;
    assert!(wmap.canonical_keys.len() > 200);
    Ok(())
}
