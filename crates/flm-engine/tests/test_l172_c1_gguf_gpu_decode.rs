// verification-level: V5
//! End-to-end Vulkan Lavapipe GPU `Engine` prefill + decode parity and Gate R verification
//! for quantized (`Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_NL`) hybrid `MoE` + `MLA` + `KDA`
//! GGUF models (`L172.C.1`).
#![cfg(test)]

use std::sync::Arc;

use flm_common::{Error, GenerationConfig, LayerIdx, Result, WeightScheme};
use flm_engine::{Engine, decode_step, prefill};
use flm_model::{
    AttentionModule, MlpModule,
    loader::load_model_from_gguf_store,
    model::graph_weights::MlpWeights,
    modules::linear::{lossy_affine4_requant_call_count, reset_lossy_affine4_requant_call_count},
};
use flm_ops::{
    CpuDevice,
    kernels::{encode_q4_k_blocks, encode_q5_k_blocks, encode_q6_k_blocks},
};
use flm_quant::{BlockIQ4_NL, BlockQ4_K, BlockQ5_K, BlockQ6_K, QK_K};
use flm_safetensors::{
    GgufMappedStore, GgufMetadataValue as MV, GgufTensorType as GT, build_gguf_v3_bytes,
};
use flm_stream::ResidencyManager;
use flm_tokenizer::{DecodeOptions, EncodeOptions, EncodeScratch, Tokenizer};
use gpu_compute::ComputeDevice;

const ARCH_BAILING: &str = "bailing";
const META_ARCH: &str = "general.architecture";
const BLK_DOT: &str = "blk.";
const EMPTY: &str = "";
const ERR_SHAPE: &str = "invalid test tensor spec";
const ERR_LAYERS: &str = "expected 3 hybrid decoder layers";
const ERR_DEV_WEIGHTS: &str = "expected pre-uploaded device_weights";
const ERR_DENSE_WEIGHTS: &str = "expected DenseWeights on layer 0";
const ERR_CONCAT_GATE_UP: &str = "expected upload_concat_affine8 gate_up view";
const ERR_MOE_WEIGHTS: &str = "expected MoeWeights on layer 2";
const ERR_MOE_LAYER1_WEIGHTS: &str = "expected MoeWeights on layer 1";
const ERR_CONCAT_SHARED_GATE_UP: &str = "expected upload_concat_affine8 shared_gate_up view";

const TEST_VOCAB_SIZE: usize = 32;
const RESIDENCY_WINDOW_SLOTS: usize = 1;
const GGUF_ALIGNMENT: usize = 32;
const Q4_0_BLOCK_ELEMS: usize = 32;
const Q4_0_HALF_BLOCK: usize = 16;
const Q4_0_BLOCK_BYTES: usize = 18;
const Q8_0_BLOCK_BYTES: usize = 34;
/// Max absolute logit drift between GPU `Affine8` (exact `f32` activations, `~2e-8` vs exact `f32`
/// GGUF) and CPU `RepackedTiles::Gguf` (`Q8_1`/`Q8_K` dynamic 8-bit integer activation dot,
/// `~1.198e-3` on `Q6_K × Q8_K` 256-wide superblocks; lossy `Affine4` degradation is `>> 1e-2`).
const CPU_Q8_ACT_PREFILL_DECODE_TOL: f32 = 1.5e-3;
/// Max absolute logit drift vs `CpuDevice` (`Q8_1`/`Q8_K` integer activation dot) on the mixed
/// `Kquant + Affine8 + Affine4` MoE model (`host_vs_exact ~ 1.95e-3`, while GPU vs exact `f32`
/// reference is `~2.2e-4`, and silent 4-bit dispatch corruption is `~2.8e-2`).
const CPU_Q8_ACT_MIXED_MOE_TOL: f32 = 2.5e-3;
const EXACT_F32_AFFINE8_TOL: f32 = 5.0e-5;
const PROMPT_TOKENS: [u32; 4] = [3, 7, 11, 15];
const DECODE_FOLLOWUP_TOKENS: [u32; 2] = [5, 9];

const REGIME_TINY: f32 = 0.00016;
const REGIME_MED: f32 = 0.005;
const REGIME_HIGH: f32 = 0.028;
const REGIME_LOW: f32 = 0.0008;
const BIAS_SHIFT: f32 = 0.0003;

const SPECS_HIDDEN_32: (&str, &str) = (
    "token_embd.weight:32x32:q4_0 output_norm.weight:32:f32 output.weight:32x32:q8_0 \
    0.attn_norm.weight:32:f32 0.ffn_norm.weight:32:f32 0.ssm_qkv.weight:32x96:q4_0 \
    0.ssm_alpha.weight:32x2:iq4_nl 0.ssm_beta.weight:32x2:q8_0 0.ssm_z.weight:32x32:q4_0 \
    0.ssm_out.weight:32x32:iq4_nl 0.ssm_conv1d.weight:384:f32 0.ssm_a:2:f32 \
    0.ssm_dt.bias:2:f32 0.ssm_norm.weight:16:f32 0.ffn_gate.weight:32x64:q4_0 \
    0.ffn_up.weight:32x64:q8_0 0.ffn_down.weight:64x32:iq4_nl \
    1.attn_norm.weight:32:f32 1.ffn_norm.weight:32:f32 1.kda_q.weight:32x32:q4_0 \
    1.kda_k.weight:32x32:q8_0 1.kda_v.weight:32x32:iq4_nl 1.kda_f.weight:32x32:q4_0 \
    1.kda_b.weight:32x2:q8_0 1.kda_g.weight:32x32:iq4_nl 1.kda_o.weight:32x32:q4_0 \
    1.kda_q_conv1d.weight:128:f32 1.kda_k_conv1d.weight:128:f32 1.kda_v_conv1d.weight:128:f32 \
    1.kda_a_log:2:f32 1.kda_dt_bias:32:f32 1.kda_o_norm.weight:16:f32 \
    1.ffn_gate_inp.weight:32x2:f32 1.ffn_gate.0.weight:32x32:q4_0 1.ffn_up.0.weight:32x32:q8_0 \
    1.ffn_down.0.weight:32x32:iq4_nl 1.ffn_gate.1.weight:32x32:iq4_nl \
    1.ffn_up.1.weight:32x32:q4_0 1.ffn_down.1.weight:32x32:q8_0 \
    2.attn_norm.weight:32:f32 2.ffn_norm.weight:32:f32 2.attn_q_a.weight:32x32:q4_0 \
    2.attn_q_a_norm.weight:32:f32 2.attn_q_b.weight:32x32:q8_0 2.attn_kv_a_mqa.weight:32x40:iq4_nl \
    2.attn_kv_a_norm.weight:32:f32 2.attn_kv_b.weight:32x48:q4_0 2.attn_output.weight:32x32:q8_0 \
    2.ffn_gate_inp.weight:32x2:f32 2.exp_probs_b.bias:2:f32 2.ffn_gate_exps.weight:32x32x2:q4_0 \
    2.ffn_up_exps.weight:32x32x2:q8_0 2.ffn_down_exps.weight:32x32x2:iq4_nl \
    2.ffn_gate_shexp.weight:32x64:q4_0 2.ffn_up_shexp.weight:32x64:q8_0 \
    2.ffn_down_shexp.weight:64x32:iq4_nl",
    "block_count:3 embedding_length:32 context_length:128 vocab_size:32 feed_forward_length:64 \
    attention.head_count:2 attention.head_count_kv:2 attention.key_length:16 attention.q_lora_rank:32 \
    attention.kv_lora_rank:32 attention.qk_nope_head_dim:8 attention.qk_rope_head_dim:8 \
    attention.v_head_dim:16 expert_count:2 expert_used_count:1 expert_feed_forward_length:32 \
    expert_shared_feed_forward_length:64 leading_dense_block_count:1 full_attention_interval:3 ssm.conv_kernel:4",
);

const SPECS_HIDDEN_256: (&str, &str) = (
    "token_embd.weight:256x32:q4_k output_norm.weight:256:f32 output.weight:256x32:q6_k \
    0.attn_norm.weight:256:f32 0.ffn_norm.weight:256:f32 0.ssm_qkv.weight:256x768:q4_k \
    0.ssm_alpha.weight:256x4:q5_k 0.ssm_beta.weight:256x4:q6_k 0.ssm_z.weight:256x256:q4_0 \
    0.ssm_out.weight:256x256:q8_0 0.ssm_conv1d.weight:3072:f32 0.ssm_a:4:f32 \
    0.ssm_dt.bias:4:f32 0.ssm_norm.weight:64:f32 0.ffn_gate.weight:256x256:q4_k \
    0.ffn_up.weight:256x256:q5_k 0.ffn_down.weight:256x256:q6_k \
    1.attn_norm.weight:256:f32 1.ffn_norm.weight:256:f32 1.kda_q.weight:256x256:q4_k \
    1.kda_k.weight:256x256:q5_k 1.kda_v.weight:256x256:q6_k 1.kda_f.weight:256x256:q4_0 \
    1.kda_b.weight:256x4:q8_0 1.kda_g.weight:256x256:iq4_nl 1.kda_o.weight:256x256:q6_k \
    1.kda_q_conv1d.weight:1024:f32 1.kda_k_conv1d.weight:1024:f32 1.kda_v_conv1d.weight:1024:f32 \
    1.kda_a_log:4:f32 1.kda_dt_bias:256:f32 1.kda_o_norm.weight:64:f32 \
    1.ffn_gate_inp.weight:256x2:f32 1.ffn_gate.0.weight:256x256:q4_k 1.ffn_up.0.weight:256x256:q5_k \
    1.ffn_down.0.weight:256x256:q6_k 1.ffn_gate.1.weight:256x256:q8_0 \
    1.ffn_up.1.weight:256x256:iq4_nl 1.ffn_down.1.weight:256x256:q6_k \
    2.attn_norm.weight:256:f32 2.ffn_norm.weight:256:f32 2.attn_q_a.weight:256x256:q4_k \
    2.attn_q_a_norm.weight:256:f32 2.attn_q_b.weight:256x256:q5_k 2.attn_kv_a_mqa.weight:256x288:q6_k \
    2.attn_kv_a_norm.weight:256:f32 2.attn_kv_b.weight:256x384:q8_0 2.attn_output.weight:256x256:iq4_nl \
    2.ffn_gate_inp.weight:256x2:f32 2.exp_probs_b.bias:2:f32 2.ffn_gate_exps.weight:256x256x2:q4_k \
    2.ffn_up_exps.weight:256x256x2:q5_k 2.ffn_down_exps.weight:256x256x2:q6_k \
    2.ffn_gate_shexp.weight:256x256:q4_0 2.ffn_up_shexp.weight:256x256:q8_0 \
    2.ffn_down_shexp.weight:256x256:iq4_nl",
    "block_count:3 embedding_length:256 context_length:128 vocab_size:32 feed_forward_length:256 \
    attention.head_count:4 attention.head_count_kv:4 attention.key_length:64 attention.q_lora_rank:256 \
    attention.kv_lora_rank:256 attention.qk_nope_head_dim:32 attention.qk_rope_head_dim:32 \
    attention.v_head_dim:64 expert_count:2 expert_used_count:1 expert_feed_forward_length:256 \
    expert_shared_feed_forward_length:256 leading_dense_block_count:1 full_attention_interval:3 ssm.conv_kernel:4",
);

/// `hidden_size = 256` hybrid GGUF spec exercising mixed routed MoE `gate`/`up` weight schemes:
/// - Layer 1: `experts_gate` = native `Kquant(Q4K)` (uniform), `experts_up` = `Affine8` (mixed `q5_k` + `iq4_nl`), `experts_down` = `Kquant(Q6K)`
/// - Layer 2: `experts_gate` = `Affine8` (mixed `q4_k` + `q8_0`), `experts_up` = `Affine4` (`f32` -> `Affine4`), `experts_down` = `Kquant(Q6K)`, plus native `Kquant` shared experts.
const SPECS_HIDDEN_256_MIXED_MOE_GATE_UP: &str = "\
    token_embd.weight:256x32:q4_k output_norm.weight:256:f32 output.weight:256x32:q6_k \
    0.attn_norm.weight:256:f32 0.ffn_norm.weight:256:f32 0.ssm_qkv.weight:256x768:q4_k \
    0.ssm_alpha.weight:256x4:q5_k 0.ssm_beta.weight:256x4:q6_k 0.ssm_z.weight:256x256:q4_0 \
    0.ssm_out.weight:256x256:q8_0 0.ssm_conv1d.weight:3072:f32 0.ssm_a:4:f32 \
    0.ssm_dt.bias:4:f32 0.ssm_norm.weight:64:f32 0.ffn_gate.weight:256x256:q4_k \
    0.ffn_up.weight:256x256:q5_k 0.ffn_down.weight:256x256:q6_k \
    1.attn_norm.weight:256:f32 1.ffn_norm.weight:256:f32 1.kda_q.weight:256x256:q4_k \
    1.kda_k.weight:256x256:q5_k 1.kda_v.weight:256x256:q6_k 1.kda_f.weight:256x256:q4_0 \
    1.kda_b.weight:256x4:q8_0 1.kda_g.weight:256x256:iq4_nl 1.kda_o.weight:256x256:q6_k \
    1.kda_q_conv1d.weight:1024:f32 1.kda_k_conv1d.weight:1024:f32 1.kda_v_conv1d.weight:1024:f32 \
    1.kda_a_log:4:f32 1.kda_dt_bias:256:f32 1.kda_o_norm.weight:64:f32 \
    1.ffn_gate_inp.weight:256x2:f32 1.ffn_gate.0.weight:256x256:q4_k 1.ffn_up.0.weight:256x256:q5_k \
    1.ffn_down.0.weight:256x256:q6_k 1.ffn_gate.1.weight:256x256:q4_k \
    1.ffn_up.1.weight:256x256:iq4_nl 1.ffn_down.1.weight:256x256:q6_k \
    2.attn_norm.weight:256:f32 2.ffn_norm.weight:256:f32 2.attn_q_a.weight:256x256:q4_k \
    2.attn_q_a_norm.weight:256:f32 2.attn_q_b.weight:256x256:q5_k 2.attn_kv_a_mqa.weight:256x288:q6_k \
    2.attn_kv_a_norm.weight:256:f32 2.attn_kv_b.weight:256x384:q8_0 2.attn_output.weight:256x256:iq4_nl \
    2.ffn_gate_inp.weight:256x2:f32 2.exp_probs_b.bias:2:f32 \
    2.ffn_gate.0.weight:256x256:q4_k 2.ffn_gate.1.weight:256x256:q8_0 \
    2.ffn_up_exps.weight:256x256x2:f32 2.ffn_down_exps.weight:256x256x2:q6_k \
    2.ffn_gate_shexp.weight:256x256:q4_0 2.ffn_up_shexp.weight:256x256:q8_0 \
    2.ffn_down_shexp.weight:256x256:iq4_nl";

#[derive(Debug)]
struct TinyTestTokenizer {
    vocab_size: usize,
}

impl Tokenizer for TinyTestTokenizer {
    fn encode_into(
        &self,
        _text: &str,
        _options: EncodeOptions,
        _scratch: &mut EncodeScratch,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        out.extend_from_slice(&PROMPT_TOKENS);
        Ok(())
    }

    fn decode_into(&self, ids: &[u32], _options: DecodeOptions, out: &mut Vec<u8>) -> Result<()> {
        for &id in ids {
            let letter_idx = u8::try_from(id % 26).map_err(terr)?;
            out.push(letter_idx + b'a');
        }
        Ok(())
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn eos_token_id(&self) -> Option<u32> {
        Some(2)
    }

    fn bos_token_id(&self) -> Option<u32> {
        Some(1)
    }
}

fn terr(err: impl std::fmt::Display) -> Error {
    Error::Tensor(err.to_string())
}

fn gerr(err: impl std::fmt::Display) -> Error {
    Error::Compute(err.to_string())
}

fn make_tiny_tokenizer(vocab_size: usize) -> Arc<dyn Tokenizer> {
    Arc::new(TinyTestTokenizer { vocab_size })
}

fn quantize_q4_0_nibble(val: f32, scale: f32) -> u8 {
    if scale <= 0.0 {
        return 8;
    }
    let target = ((val / scale).round() + 8.0_f32).clamp(0.0_f32, 15.0_f32);
    let mut best = 0_u8;
    for candidate in 0_u8..=15_u8 {
        if f32::from(candidate) <= target {
            best = candidate;
        }
    }
    best
}

fn quantize_q8_0_lane(val: f32, scale: f32) -> i8 {
    if scale <= 0.0 {
        return 0;
    }
    let target = (val / scale).round().clamp(-127.0_f32, 127.0_f32);
    let mut best = -127_i8;
    for candidate in -127_i8..=127_i8 {
        if f32::from(candidate) <= target {
            best = candidate;
        }
    }
    best
}

fn quantize_test_gguf(gt: GT, src: &[f32]) -> Result<Vec<u8>> {
    match gt {
        GT::F32 => Ok(src.iter().flat_map(|v| v.to_le_bytes()).collect()),
        GT::Q4_0 => {
            let mut out =
                Vec::with_capacity(src.len().div_euclid(Q4_0_BLOCK_ELEMS) * Q4_0_BLOCK_BYTES);
            for blk in src.as_chunks::<Q4_0_BLOCK_ELEMS>().0 {
                let max_abs = blk.iter().copied().fold(0.0_f32, |acc, v| acc.max(v.abs()));
                let d_f32 = if max_abs <= 0.0 { 0.0 } else { max_abs / 7.0 };
                let d_bits = flm_quant::f32_to_f16_bits(d_f32);
                let scale = flm_quant::f16_bits_to_f32(d_bits);
                out.extend_from_slice(&d_bits.to_le_bytes());
                let (lo_half, hi_half) = blk.split_at(Q4_0_HALF_BLOCK);
                for (&lo_val, &hi_val) in lo_half.iter().zip(hi_half.iter()) {
                    let lo_nib = quantize_q4_0_nibble(lo_val, scale);
                    let hi_nib = quantize_q4_0_nibble(hi_val, scale);
                    out.push(lo_nib | (hi_nib << 4));
                }
            }
            Ok(out)
        }
        GT::Q8_0 => {
            let mut out =
                Vec::with_capacity(src.len().div_euclid(Q4_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES);
            for blk in src.as_chunks::<Q4_0_BLOCK_ELEMS>().0 {
                let max_abs = blk.iter().copied().fold(0.0_f32, |acc, v| acc.max(v.abs()));
                let d_f32 = if max_abs <= 0.0 { 0.0 } else { max_abs / 127.0 };
                let d_bits = flm_quant::f32_to_f16_bits(d_f32);
                let scale = flm_quant::f16_bits_to_f32(d_bits);
                out.extend_from_slice(&d_bits.to_le_bytes());
                for &val in blk {
                    let qi8 = quantize_q8_0_lane(val, scale);
                    out.extend_from_slice(&qi8.to_le_bytes());
                }
            }
            Ok(out)
        }
        GT::Iq4Nl => {
            let mut out =
                Vec::with_capacity(src.len().div_euclid(Q4_0_BLOCK_ELEMS) * Q4_0_BLOCK_BYTES);
            for blk in src.as_chunks::<Q4_0_BLOCK_ELEMS>().0 {
                let iq = BlockIQ4_NL::quantize_block(blk);
                out.extend_from_slice(&iq.d.to_le_bytes());
                out.extend_from_slice(&iq.qs);
            }
            Ok(out)
        }
        GT::Q4K => {
            let sbs: Vec<_> = src
                .as_chunks::<QK_K>()
                .0
                .iter()
                .map(BlockQ4_K::quantize_superblock)
                .collect();
            Ok(encode_q4_k_blocks(&sbs))
        }
        GT::Q5K => {
            let sbs: Vec<_> = src
                .as_chunks::<QK_K>()
                .0
                .iter()
                .map(BlockQ5_K::quantize_superblock)
                .collect();
            Ok(encode_q5_k_blocks(&sbs))
        }
        GT::Q6K => {
            let sbs: Vec<_> = src
                .as_chunks::<QK_K>()
                .0
                .iter()
                .map(BlockQ6_K::quantize_superblock)
                .collect();
            Ok(encode_q6_k_blocks(&sbs))
        }
        other => Err(Error::Tensor(format!("unsupported test dtype {other:?}"))),
    }
}

fn build_gguf_store_from_specs(
    specs: &str,
    u32_meta: &str,
    dominant_kquant: Option<GT>,
) -> Result<Arc<GgufMappedStore>> {
    let mut entries = Vec::new();
    for (spec_idx, item) in specs.split_whitespace().enumerate() {
        let mut parts = item.split(':');
        let tensor_name = parts.next().ok_or_else(|| terr(ERR_SHAPE))?;
        let shape_spec = parts.next().ok_or_else(|| terr(ERR_SHAPE))?;
        let tag = parts.next().ok_or_else(|| terr(ERR_SHAPE))?;
        let base_gt = match tag {
            "f32" => GT::F32,
            "q4_0" => GT::Q4_0,
            "q4_k" => GT::Q4K,
            "q5_k" => GT::Q5K,
            "q6_k" => GT::Q6K,
            "q8_0" => GT::Q8_0,
            "iq4_nl" => GT::Iq4Nl,
            _ => return Err(terr(ERR_SHAPE)),
        };
        let gt = match (base_gt, dominant_kquant) {
            (GT::F32, _) => GT::F32,
            (_, Some(override_gt)) => override_gt,
            (other, None) => other,
        };
        let dims: Vec<u64> = shape_spec
            .split('x')
            .map(|v| v.parse().map_err(terr))
            .collect::<Result<_>>()?;
        let elem_count = usize::try_from(dims.iter().product::<u64>()).map_err(terr)?;
        let mut vals = Vec::with_capacity(elem_count);
        for elem_idx in 0..elem_count {
            let sub = (elem_idx % 256).div_euclid(16);
            let scale_regime = match (spec_idx + sub) % 4 {
                0 => REGIME_TINY,
                1 => REGIME_MED,
                2 => REGIME_HIGH,
                _ => REGIME_LOW,
            };
            let rem = u8::try_from((elem_idx * 11 + spec_idx * 5 + sub * 3) % 23).map_err(terr)?;
            let raw = (f32::from(rem) - 11.0) * scale_regime + BIAS_SHIFT;
            let val = if tensor_name.ends_with(".ssm_a") || tensor_name.ends_with(".ssm_a.weight") {
                -raw.abs().max(0.01_f32)
            } else {
                raw
            };
            vals.push(val);
        }
        let encoded = quantize_test_gguf(gt, &vals)?;
        let pfx = if tensor_name
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_digit)
        {
            BLK_DOT
        } else {
            EMPTY
        };
        entries.push((format!("{pfx}{tensor_name}"), dims, gt, encoded));
    }
    let mut meta_owned = vec![(META_ARCH.to_owned(), MV::String(ARCH_BAILING.to_owned()))];
    for item in u32_meta.split_whitespace() {
        if let Some((key, val)) = item.split_once(':') {
            meta_owned.push((
                format!("{ARCH_BAILING}.{key}"),
                MV::U32(val.parse().map_err(terr)?),
            ));
        }
    }
    let meta: Vec<_> = meta_owned
        .iter()
        .map(|(key, val)| (key.as_str(), val.clone()))
        .collect();
    let refs: Vec<_> = entries
        .iter()
        .map(|entry| {
            (
                entry.0.as_str(),
                entry.1.as_slice(),
                entry.2,
                entry.3.as_slice(),
            )
        })
        .collect();
    let bytes = build_gguf_v3_bytes(&meta, &refs, GGUF_ALIGNMENT)?;
    Ok(Arc::new(GgufMappedStore::from_vec(bytes)?))
}

fn build_hybrid_quantized_store(
    hidden_32: bool,
    dominant_kquant: Option<GT>,
) -> Result<Arc<GgufMappedStore>> {
    let (specs, u32_meta) = if hidden_32 {
        SPECS_HIDDEN_32
    } else {
        SPECS_HIDDEN_256
    };
    build_gguf_store_from_specs(specs, u32_meta, dominant_kquant)
}

fn max_abs_diff(lhs: &[f32], rhs: &[f32]) -> f32 {
    lhs.iter()
        .zip(rhs)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn verify_device_model_zero_leak_and_concat_affine8(
    device_model: &flm_model::Model,
    hidden_32: bool,
) -> Result<()> {
    for layer in &device_model.layers {
        match &layer.mlp {
            MlpModule::Dense(dense) => {
                assert!(dense.gate_proj.device_weights.is_none());
                assert!(dense.up_proj.device_weights.is_none());
            }
            MlpModule::Moe(moe) => {
                assert!(moe.shared_gate_proj.device_weights.is_none());
                assert!(moe.shared_up_proj.device_weights.is_none());
                for expert in &moe.experts {
                    assert!(expert.up_proj.device_weights.is_none());
                    assert!(expert.gate_proj.device_weights.is_none());
                    assert!(expert.down_proj.device_weights.is_none());
                }
            }
        }
    }

    let graph_weights = device_model.ensure_graph_weights()?;
    assert!(graph_weights.lm_head().is_non_affine4());
    if hidden_32 {
        assert!(graph_weights.lm_head().is_affine8());
    } else {
        assert_eq!(
            graph_weights.lm_head().kquant_scheme(),
            Some(WeightScheme::Q6K)
        );
    }
    let pre_uploaded = device_model
        .lm_head
        .device_weights
        .as_ref()
        .ok_or_else(|| terr(ERR_DEV_WEIGHTS))?;
    assert!(
        Arc::ptr_eq(&graph_weights.lm_head().w_q, pre_uploaded),
        "DeviceQuantWeights::upload must reuse linear.device_weights without leaking VRAM"
    );

    let MlpWeights::Dense(dense_weights) = &graph_weights.layer(LayerIdx::new(0))?.mlp else {
        return Err(terr(ERR_DENSE_WEIGHTS));
    };
    if hidden_32 {
        let gate_up = dense_weights
            .gate_up
            .as_ref()
            .ok_or_else(|| terr(ERR_CONCAT_GATE_UP))?;
        assert!(
            dense_weights.gate.is_affine8()
                && dense_weights.up.is_affine8()
                && gate_up.is_affine8()
        );
        assert!(
            Arc::ptr_eq(
                dense_weights.gate.w_q.device_buffer(),
                dense_weights.up.w_q.device_buffer()
            ) && Arc::ptr_eq(
                dense_weights.gate.w_q.device_buffer(),
                gate_up.w_q.device_buffer()
            ),
            "upload_concat_affine8 must concatenate Dense gate+up into a single shared VkBuffer"
        );
        assert_eq!(dense_weights.gate.w_q.offset_bytes(), 0);
        assert_eq!(
            dense_weights.up.w_q.offset_bytes(),
            dense_weights.gate.w_q.size_bytes()
        );
    } else {
        assert_eq!(dense_weights.gate.kquant_scheme(), Some(WeightScheme::Q4K));
        assert_eq!(dense_weights.up.kquant_scheme(), Some(WeightScheme::Q5K));
    }

    let MlpWeights::Moe(moe_weights) = &graph_weights.layer(LayerIdx::new(2))?.mlp else {
        return Err(terr(ERR_MOE_WEIGHTS));
    };
    if hidden_32 {
        let shared_gate_up = moe_weights
            .shared_gate_up
            .as_ref()
            .ok_or_else(|| terr(ERR_CONCAT_SHARED_GATE_UP))?;
        assert!(shared_gate_up.is_affine8());
        assert!(Arc::ptr_eq(
            moe_weights.shared_gate.w_q.device_buffer(),
            moe_weights.shared_up.w_q.device_buffer()
        ));
    } else {
        assert!(
            moe_weights.shared_gate_up.is_none(),
            "native K-quant shared_gate/shared_up must not concatenate into Affine8"
        );
        assert_eq!(
            moe_weights.experts_gate.kquant_scheme(),
            Some(WeightScheme::Q4K)
        );
        assert_eq!(
            moe_weights.experts_up.kquant_scheme(),
            Some(WeightScheme::Q5K)
        );
        assert_eq!(
            moe_weights.experts_down.kquant_scheme(),
            Some(WeightScheme::Q6K)
        );
        assert_eq!(
            moe_weights.shared_gate.kquant_scheme(),
            Some(WeightScheme::Affine4 {
                group: Q4_0_BLOCK_ELEMS,
            })
        );
        assert_eq!(
            moe_weights.shared_up.kquant_scheme(),
            Some(WeightScheme::Affine8 {
                group: Q4_0_BLOCK_ELEMS,
            })
        );
        assert_eq!(
            moe_weights.shared_down.kquant_scheme(),
            Some(WeightScheme::Iq4Nl)
        );
        assert!(
            !moe_weights.experts_gate.is_affine8()
                && !moe_weights.experts_up.is_affine8()
                && !moe_weights.experts_down.is_affine8()
                && !moe_weights.shared_gate.is_affine8()
                && !moe_weights.shared_up.is_affine8()
                && !moe_weights.shared_down.is_affine8()
        );
    }
    Ok(())
}

fn verify_hybrid_engine_prefill_and_decode(
    vk: &Arc<dyn ComputeDevice>,
    host_ctx: &Arc<dyn ComputeDevice>,
    tok: &Arc<dyn Tokenizer>,
    hidden_32: bool,
) -> Result<()> {
    let store = build_hybrid_quantized_store(hidden_32, None)?;
    let host_model = load_model_from_gguf_store(Arc::clone(host_ctx), &store, None, None)?;
    let [layer_zero, layer_one, layer_two] = host_model.layers.as_slice() else {
        return Err(terr(ERR_LAYERS));
    };
    assert!(matches!(layer_zero.attention, AttentionModule::Kda(_)));
    assert!(matches!(layer_zero.mlp, MlpModule::Dense(_)));
    assert!(matches!(layer_one.attention, AttentionModule::Kda(_)));
    assert!(matches!(layer_one.mlp, MlpModule::Moe(_)));
    assert!(matches!(layer_two.attention, AttentionModule::Mla(_)));
    assert!(matches!(layer_two.mlp, MlpModule::Moe(_)));

    let device_model = load_model_from_gguf_store(Arc::clone(vk), &store, None, None)?;
    verify_device_model_zero_leak_and_concat_affine8(&device_model, hidden_32)?;

    let host_engine = Engine::new(
        Arc::new(host_model),
        Arc::clone(tok),
        GenerationConfig::default(),
    )?;
    let device_engine = Engine::new(
        Arc::new(device_model),
        Arc::clone(tok),
        GenerationConfig::default(),
    )?;

    let mut exact_ref_state = device_engine.model.create_state();
    let mut exact_ref_logits = vec![0.0_f32; TEST_VOCAB_SIZE];
    device_engine
        .model
        .forward(&PROMPT_TOKENS, &mut exact_ref_state, &mut exact_ref_logits)?;

    let mut host_session = host_engine.create_session()?;
    let mut device_session = device_engine.create_session()?;
    let mut host_prefill_logits = vec![0.0_f32; TEST_VOCAB_SIZE];
    let mut device_prefill_logits = vec![0.0_f32; TEST_VOCAB_SIZE];

    prefill(
        &host_engine.model,
        &PROMPT_TOKENS,
        &mut host_session,
        None,
        &mut host_prefill_logits,
    )?;
    prefill(
        &device_engine.model,
        &PROMPT_TOKENS,
        &mut device_session,
        None,
        &mut device_prefill_logits,
    )?;

    let exact_tol = if hidden_32 {
        EXACT_F32_AFFINE8_TOL
    } else {
        CPU_Q8_ACT_PREFILL_DECODE_TOL
    };
    let exact_prefill_err = max_abs_diff(&exact_ref_logits, &device_prefill_logits);
    assert!(
        exact_prefill_err < exact_tol,
        "hidden_32={hidden_32}: GPU Engine batched prefill (M=4) vs device-model CPU forward max_abs_diff={exact_prefill_err} >= {exact_tol}"
    );
    let prefill_err = max_abs_diff(&host_prefill_logits, &device_prefill_logits);
    assert!(
        prefill_err < CPU_Q8_ACT_PREFILL_DECODE_TOL,
        "hidden_32={hidden_32}: GPU Engine batched prefill (M=4) max_abs_diff={prefill_err} >= {CPU_Q8_ACT_PREFILL_DECODE_TOL}"
    );

    for &next_tok in &DECODE_FOLLOWUP_TOKENS {
        let mut exact_dec_logits = vec![0.0_f32; TEST_VOCAB_SIZE];
        device_engine
            .model
            .forward(&[next_tok], &mut exact_ref_state, &mut exact_dec_logits)?;
        let mut host_decode_logits = vec![0.0_f32; TEST_VOCAB_SIZE];
        let mut device_decode_logits = vec![0.0_f32; TEST_VOCAB_SIZE];
        device_session.set_cpu_logits_required(true);
        decode_step(
            &host_engine.model,
            next_tok,
            &mut host_session,
            &mut host_decode_logits,
        )?;
        decode_step(
            &device_engine.model,
            next_tok,
            &mut device_session,
            &mut device_decode_logits,
        )?;
        let exact_dec_err = max_abs_diff(&exact_dec_logits, &device_decode_logits);
        assert!(
            exact_dec_err < exact_tol,
            "hidden_32={hidden_32}, tok={next_tok}: GPU Engine decode vs device-model CPU forward max_abs_diff={exact_dec_err} >= {exact_tol}"
        );
        let dec_err = max_abs_diff(&host_decode_logits, &device_decode_logits);
        assert!(
            dec_err < CPU_Q8_ACT_PREFILL_DECODE_TOL,
            "hidden_32={hidden_32}, tok={next_tok}: GPU Engine decode max_abs_diff={dec_err} >= {CPU_Q8_ACT_PREFILL_DECODE_TOL}"
        );
    }
    Ok(())
}

#[test]
fn test_l172_c1_gguf_vulkan_engine_prefill_and_decode_lossless_parity() -> Result<()> {
    reset_lossy_affine4_requant_call_count();

    let vk: Arc<dyn ComputeDevice> = Arc::new(gpu_compute::vulkan::Context::new().map_err(gerr)?);
    let host_ctx: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let tok = make_tiny_tokenizer(TEST_VOCAB_SIZE);

    // Verify full-model Engine multi-token GPU prefill (M = 4) + 2 decode steps on BOTH:
    // - hidden_size = 32 (in_features % 64 != 0, Q4_0 + Q8_0 + IQ4_NL)
    // - hidden_size = 256 (all 6 formats: Q4_0 + Q4_K + Q5_K + Q6_K + Q8_0 + IQ4_NL)
    for hidden_32 in [true, false] {
        verify_hybrid_engine_prefill_and_decode(&vk, &host_ctx, &tok, hidden_32)?;
    }

    assert_eq!(
        lossy_affine4_requant_call_count(),
        0,
        "GPU Engine prefill + decode must execute zero lossy Affine4 re-quantizations"
    );
    Ok(())
}

fn verify_mixed_moe_engine_parity_for_mode(
    host_engine: &Engine,
    device_engine: &Engine,
    use_routed_window_residency: bool,
) -> Result<()> {
    let mut exact_ref_state = device_engine.model.create_state();
    let mut exact_ref_logits = vec![0.0_f32; TEST_VOCAB_SIZE];
    device_engine
        .model
        .forward(&PROMPT_TOKENS, &mut exact_ref_state, &mut exact_ref_logits)?;

    let mut host_session = host_engine.create_session()?;
    let mut device_session = device_engine.create_session()?;
    if use_routed_window_residency {
        // Attach a non-fully-resident ResidencyManager with no SlotPool so Engine M=4 prefill
        // executes the windowed routed_wave_batch -> routed_window::non_affine4 dispatch path.
        device_session.set_residency(ResidencyManager::new(RESIDENCY_WINDOW_SLOTS));
    }
    let mut host_prefill_logits = vec![0.0_f32; TEST_VOCAB_SIZE];
    let mut device_prefill_logits = vec![0.0_f32; TEST_VOCAB_SIZE];

    prefill(
        &host_engine.model,
        &PROMPT_TOKENS,
        &mut host_session,
        None,
        &mut host_prefill_logits,
    )?;
    prefill(
        &device_engine.model,
        &PROMPT_TOKENS,
        &mut device_session,
        None,
        &mut device_prefill_logits,
    )?;

    let exact_prefill_err = max_abs_diff(&exact_ref_logits, &device_prefill_logits);
    assert!(
        exact_prefill_err < CPU_Q8_ACT_PREFILL_DECODE_TOL,
        "routed_window={use_routed_window_residency}: mixed Kquant+Affine8/Affine8+Affine4 GPU M=4 prefill vs device-model CPU forward max_abs_diff={exact_prefill_err} >= {CPU_Q8_ACT_PREFILL_DECODE_TOL}"
    );
    let prefill_err = max_abs_diff(&host_prefill_logits, &device_prefill_logits);
    assert!(
        prefill_err < CPU_Q8_ACT_MIXED_MOE_TOL,
        "routed_window={use_routed_window_residency}: mixed Kquant+Affine8/Affine8+Affine4 GPU M=4 prefill vs CpuDevice host max_abs_diff={prefill_err} >= {CPU_Q8_ACT_MIXED_MOE_TOL}"
    );

    for &next_tok in &DECODE_FOLLOWUP_TOKENS {
        let mut exact_dec_logits = vec![0.0_f32; TEST_VOCAB_SIZE];
        device_engine
            .model
            .forward(&[next_tok], &mut exact_ref_state, &mut exact_dec_logits)?;
        let mut host_decode_logits = vec![0.0_f32; TEST_VOCAB_SIZE];
        let mut device_decode_logits = vec![0.0_f32; TEST_VOCAB_SIZE];
        device_session.set_cpu_logits_required(true);
        decode_step(
            &host_engine.model,
            next_tok,
            &mut host_session,
            &mut host_decode_logits,
        )?;
        decode_step(
            &device_engine.model,
            next_tok,
            &mut device_session,
            &mut device_decode_logits,
        )?;
        let exact_dec_err = max_abs_diff(&exact_dec_logits, &device_decode_logits);
        assert!(
            exact_dec_err < CPU_Q8_ACT_PREFILL_DECODE_TOL,
            "routed_window={use_routed_window_residency}, tok={next_tok}: mixed MoE GPU decode vs device-model CPU forward max_abs_diff={exact_dec_err} >= {CPU_Q8_ACT_PREFILL_DECODE_TOL}"
        );
        let dec_err = max_abs_diff(&host_decode_logits, &device_decode_logits);
        assert!(
            dec_err < CPU_Q8_ACT_MIXED_MOE_TOL,
            "routed_window={use_routed_window_residency}, tok={next_tok}: mixed MoE GPU decode vs CpuDevice host max_abs_diff={dec_err} >= {CPU_Q8_ACT_MIXED_MOE_TOL}"
        );
    }
    Ok(())
}

#[test]
fn test_l190c_mixed_kquant_affine8_moe_batched_prefill_and_decode_parity() -> Result<()> {
    reset_lossy_affine4_requant_call_count();

    let vk: Arc<dyn ComputeDevice> = Arc::new(gpu_compute::vulkan::Context::new().map_err(gerr)?);
    let host_ctx: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let tok = make_tiny_tokenizer(TEST_VOCAB_SIZE);

    let store =
        build_gguf_store_from_specs(SPECS_HIDDEN_256_MIXED_MOE_GATE_UP, SPECS_HIDDEN_256.1, None)?;
    let host_model = load_model_from_gguf_store(Arc::clone(&host_ctx), &store, None, None)?;
    let device_model = load_model_from_gguf_store(Arc::clone(&vk), &store, None, None)?;

    let graph_weights = device_model.ensure_graph_weights()?;
    let MlpWeights::Moe(moe1_weights) = &graph_weights.layer(LayerIdx::new(1))?.mlp else {
        return Err(terr(ERR_MOE_LAYER1_WEIGHTS));
    };
    assert_eq!(
        moe1_weights.experts_gate.kquant_scheme(),
        Some(WeightScheme::Q4K)
    );
    assert!(moe1_weights.experts_up.affine8_group_size().is_some());
    assert!(moe1_weights.experts_up.kquant_scheme().is_none());
    assert_eq!(
        moe1_weights.experts_down.kquant_scheme(),
        Some(WeightScheme::Q6K)
    );

    let MlpWeights::Moe(moe2_weights) = &graph_weights.layer(LayerIdx::new(2))?.mlp else {
        return Err(terr(ERR_MOE_WEIGHTS));
    };
    assert!(moe2_weights.experts_gate.affine8_group_size().is_some());
    assert!(moe2_weights.experts_gate.kquant_scheme().is_none());
    assert!(!moe2_weights.experts_up.is_non_affine4());
    assert_eq!(
        moe2_weights.experts_down.kquant_scheme(),
        Some(WeightScheme::Q6K)
    );
    assert!(moe2_weights.shared_gate.kquant_scheme().is_some());
    assert!(moe2_weights.shared_up.kquant_scheme().is_some());
    assert!(moe2_weights.shared_down.kquant_scheme().is_some());

    let host_engine = Engine::new(
        Arc::new(host_model),
        Arc::clone(&tok),
        GenerationConfig::default(),
    )?;
    let device_engine = Engine::new(
        Arc::new(device_model),
        Arc::clone(&tok),
        GenerationConfig::default(),
    )?;

    // Verify BOTH windowed routed_wave_batch (non_affine4.rs) prefill and default resident prefill.
    for use_routed_window_residency in [true, false] {
        verify_mixed_moe_engine_parity_for_mode(
            &host_engine,
            &device_engine,
            use_routed_window_residency,
        )?;
    }

    assert_eq!(
        lossy_affine4_requant_call_count(),
        0,
        "mixed Kquant+Affine8 MoE GPU prefill + decode must execute zero lossy Affine4 re-quantizations"
    );
    Ok(())
}
