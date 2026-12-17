use flm_common::Dims;
#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
use flm_ops::kernels::{encode_q4_k_blocks, encode_q5_k_blocks, encode_q6_k_blocks};
#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
use flm_quant::{BlockIQ4_NL, BlockQ4_K, BlockQ5_K, BlockQ6_K, Estimator, QK_K};
#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
use gpu_compute::{CommandStream, TypedBuffer};

use super::{
    config::{build_gguf_model_spec, canonical_gguf_arch},
    *,
};
#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
use crate::{
    model::record::{ForwardParams, ScratchRegionPool},
    modules::linear::{lossy_affine4_requant_call_count, reset_lossy_affine4_requant_call_count},
};

const TEST_NORM_NAME: &str = "output_norm.weight";
const TEST_ARCH_QWEN3MOE: &str = "qwen3moe";
#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
const TEST_ARCH_BAILING: &str = "bailing";
#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
const TEST_BLK_DOT: &str = "blk.";
const TEST_META_ARCH: &str = "general.architecture";
#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
const ERR_EXPECTED_AFFINE8: &str = "expected RepackedTiles::Affine8";
#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
const ERR_EXPECTED_3_LAYERS: &str = "expected 3 hybrid decoder layers";
#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
const ERR_MISSING_DEV_WEIGHTS: &str = "expected pre-uploaded device_weights";

#[test]
fn test_load_gguf_rmsnorm_respects_gemma_rmsnorm_offset() -> Result<()> {
    let raw_w = [0.25_f32, -0.5_f32, 0.0_f32, 1.25_f32];
    let payload: Vec<u8> = raw_w.iter().flat_map(|w| w.to_le_bytes()).collect();
    let dims = [4_u64];
    let descs = [(TEST_NORM_NAME, dims.as_slice(), GT::F32, payload.as_slice())];
    let store = Arc::new(Store::from_vec(flm_safetensors::build_gguf_v3_bytes(
        &[],
        &descs,
        32,
    )?)?);
    let r0 = load_rmsnorm(&store, TEST_NORM_NAME, 4, 1e-6, NormKind::RmsNorm)?;
    let r1 = load_rmsnorm(&store, TEST_NORM_NAME, 4, 1e-6, NormKind::GemmaRmsNorm)?;
    assert!(r0.weight == raw_w && r1.weight == raw_w.map(|w| w + 1.0));
    Ok(())
}

#[test]
fn test_build_gguf_model_spec_uses_direct_typed_construction() -> Result<()> {
    let dims = Dims {
        hidden_size: 256,
        vocab_size: 1024,
        num_hidden_layers: 4,
        max_position_embeddings: 2048,
        tie_word_embeddings: true,
    };
    let mut meta = std::collections::BTreeMap::new();
    let kv = "attention.head_count:8 attention.head_count_kv:4 expert_count:8 \
        expert_used_count:2 expert_feed_forward_length:128 expert_shared_feed_forward_length:128";
    for item in kv.split_whitespace() {
        if let Some((k, v)) = item.split_once(':') {
            meta.insert(
                format!("{TEST_ARCH_QWEN3MOE}.{k}"),
                MV::U32(v.parse().map_err(terr)?),
            );
        }
    }
    let ad = ArchRegistry::resolve_gguf(canonical_gguf_arch(TEST_ARCH_QWEN3MOE)).map_err(cerr)?;
    let spec = build_gguf_model_spec(ad, TEST_ARCH_QWEN3MOE, &dims, &meta)?;
    assert!(spec.dims == dims && matches!(spec.mlp_cfgs.get(1), Some(MlpSpec::Moe(_))));
    Ok(())
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
fn quantize_f32_to_gguf(gt: GT, src: &[f32]) -> Result<Vec<u8>> {
    match gt {
        GT::F32 => Ok(src.iter().flat_map(|v| v.to_le_bytes()).collect()),
        GT::Q4_0 => {
            let mut out = Vec::with_capacity(src.len().div_euclid(32) * 18);
            for blk in src.as_chunks::<32>().0 {
                let max_abs = blk.iter().copied().fold(0.0_f32, |a, v| a.max(v.abs()));
                let d_f32 = if max_abs == 0.0 { 0.0 } else { max_abs / 7.0 };
                let d_bits = flm_quant::f32_to_f16_bits(d_f32);
                let d = flm_quant::f16_bits_to_f32(d_bits);
                out.extend_from_slice(&d_bits.to_le_bytes());
                let to_nib = |v: f32| -> u8 {
                    if d == 0.0 {
                        return 8;
                    }
                    let target = (v / d).round().clamp(-8.0, 7.0) + 8.0;
                    let mut best = 8_u8;
                    for cand in 0_u8..=15_u8 {
                        if (f32::from(cand) - target).abs() < 0.5 {
                            best = cand;
                            break;
                        }
                    }
                    best
                };
                for j in 0..16 {
                    out.push(to_nib(blk[j]) | (to_nib(blk[j + 16]) << 4));
                }
            }
            Ok(out)
        }
        GT::Q8_0 => {
            let mut out = Vec::with_capacity(src.len().div_euclid(32) * 34);
            for blk in src.as_chunks::<32>().0 {
                let max_abs = blk.iter().copied().fold(0.0_f32, |a, v| a.max(v.abs()));
                let d_f32 = if max_abs == 0.0 { 0.0 } else { max_abs / 127.0 };
                let d_bits = flm_quant::f32_to_f16_bits(d_f32);
                let d = flm_quant::f16_bits_to_f32(d_bits);
                out.extend_from_slice(&d_bits.to_le_bytes());
                for &v in blk {
                    let qi8 = if d == 0.0 {
                        0_i8
                    } else {
                        let target = (v / d).round().clamp(-127.0, 127.0);
                        let mut best = 0_i8;
                        for cand in -127_i8..=127_i8 {
                            if (f32::from(cand) - target).abs() < 0.5 {
                                best = cand;
                                break;
                            }
                        }
                        best
                    };
                    out.extend_from_slice(&qi8.to_le_bytes());
                }
            }
            Ok(out)
        }
        GT::Iq4Nl => {
            let mut out = Vec::with_capacity(src.len().div_euclid(32) * 18);
            for blk in src.as_chunks::<32>().0 {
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

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
fn build_six_format_payloads() -> Result<Vec<(&'static str, GT, Vec<u8>)>> {
    let qerr = |e: std::num::TryFromIntError| Error::Quant(e.to_string());
    let mut dense = [0.0_f32; 1024];
    for (idx, slot) in dense.iter_mut().enumerate() {
        let (r, sb, j) = (idx.div_euclid(256), (idx % 256).div_euclid(16), idx % 16);
        let amp = [0.015_f32, 0.28, 1.15, 0.07][(r + sb) % 4];
        let sh = (f32::from(u8::try_from((r * 5 + sb * 3) % 7).map_err(qerr)?) - 3.0) * 0.09;
        let w = f32::from(u8::try_from((r * 11 + sb * 7 + j * 5) % 17).map_err(qerr)?) - 8.0;
        *slot = w * amp + sh;
    }
    Ok(vec![
        ("q4_0.w", GT::Q4_0, quantize_f32_to_gguf(GT::Q4_0, &dense)?),
        ("q4_k.w", GT::Q4K, quantize_f32_to_gguf(GT::Q4K, &dense)?),
        ("q5_k.w", GT::Q5K, quantize_f32_to_gguf(GT::Q5K, &dense)?),
        ("q6_k.w", GT::Q6K, quantize_f32_to_gguf(GT::Q6K, &dense)?),
        ("q8_0.w", GT::Q8_0, quantize_f32_to_gguf(GT::Q8_0, &dense)?),
        (
            "iq4_nl.w",
            GT::Iq4Nl,
            quantize_f32_to_gguf(GT::Iq4Nl, &dense)?,
        ),
    ])
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
#[test]
fn test_gpu_gguf_quant_linear_preserves_block_accuracy_without_requant() -> Result<()> {
    let vk = gpu_compute::vulkan::Context::new().map_err(gerr)?;
    let gpu_ctx: Arc<dyn ComputeDevice> = Arc::new(vk);
    let cpu_ctx: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let payloads = build_six_format_payloads()?;
    let dims = [256_u64, 4_u64];
    let descs: Vec<_> = payloads
        .iter()
        .map(|(n, g, b)| (*n, &dims[..], *g, &b[..]))
        .collect();
    let store = Arc::new(Store::from_vec(flm_safetensors::build_gguf_v3_bytes(
        &[],
        &descs,
        32,
    )?)?);
    let reg = flm_ops::KernelRegistry::new(Arc::clone(&gpu_ctx))?;
    let x: Vec<f32> = (0_u16..256)
        .map(|i| f32::from(i % 19) * 0.1 - 0.9)
        .collect();
    let diff = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(u, v)| (u - v).abs())
            .fold(0.0_f32, f32::max)
    };

    for &(nm, _, gt, raw) in &descs {
        let lin = load_quant_lin(&store, nm, (256, 4), Some(&gpu_ctx), None)?;
        assert!(lin.device_weights().is_some());
        let Some(repacked) = lin.repacked_tile_4x8() else {
            return Err(Error::Tensor(format!("{nm}: {ERR_EXPECTED_AFFINE8}")));
        };
        let mut exact_w = vec![0.0_f32; 1024];
        flm_quant::dequant_gguf_tensor(gt, raw, &mut exact_w)?;
        let mut deq_rows = vec![0.0_f32; 1024];
        for (r, dst_r) in deq_rows.as_chunks_mut::<256>().0.iter_mut().enumerate() {
            repacked.dequant_row(r, dst_r)?;
        }
        assert!(diff(&deq_rows, &exact_w) < 1e-6);
        let mut ref_out = [0.0_f32; 4];
        for (dst, rw) in ref_out.iter_mut().zip(exact_w.as_chunks::<256>().0.iter()) {
            *dst = rw.iter().zip(&x).map(|(&w, &xv)| w * xv).sum();
        }
        let q4 = flm_quant::quantize_affine4(&exact_w, 4, 256, 64, Estimator::RoundToNearest)?;
        let sb = |v: &[f32]| v.iter().map(|&sv| half::bf16::from_f32(sv)).collect();
        let legacy = QuantLinear::new(256, 4, 64, q4.w_q, sb(&q4.scales), sb(&q4.biases));
        let (mut leg_out, mut gpu_out) = ([0.0_f32; 4], [0.0_f32; 4]);
        legacy.forward(&x, &mut leg_out);
        let _plan = lin.forward_gpu(&reg, &x, 1, &mut gpu_out)?;
        let g_err = diff(&gpu_out, &ref_out);
        assert!(g_err < 1e-4 && g_err < diff(&leg_out, &ref_out) * 0.05);

        let cpu_lin = load_quant_lin(&store, nm, (256, 4), Some(&cpu_ctx), None)?;
        let mut cpu_orig_out = [0.0_f32; 4];
        cpu_lin.forward(&x, &mut cpu_orig_out);
        let cpu_perm = [
            cpu_orig_out[0],
            cpu_orig_out[2],
            cpu_orig_out[1],
            cpu_orig_out[3],
        ];
        let (mut vulkan_deint_out, mut host_deint_out) = ([0.0_f32; 4], [0.0_f32; 4]);
        let d_gpu = lin.deinterleave_heads_2(2, 1)?;
        assert!(d_gpu.device_weights().is_some());
        let _dp = d_gpu.forward_gpu(&reg, &x, 1, &mut vulkan_deint_out)?;
        cpu_lin
            .deinterleave_heads_2(2, 1)?
            .forward(&x, &mut host_deint_out);
        let perm = [ref_out[0], ref_out[2], ref_out[1], ref_out[3]];
        assert!(diff(&vulkan_deint_out, &perm) < 1e-4 && diff(&host_deint_out, &cpu_perm) < 1e-6);
    }
    Ok(())
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
fn build_quantized_hybrid_gguf_store(hidden_32: bool) -> Result<Arc<Store>> {
    let (specs, u32_meta) = if hidden_32 {
        (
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
            2.ffn_gate_shexp.weight:32x32:q4_0 2.ffn_up_shexp.weight:32x32:q8_0 \
            2.ffn_down_shexp.weight:32x32:iq4_nl",
            "block_count:3 embedding_length:32 context_length:128 vocab_size:32 feed_forward_length:64 \
            attention.head_count:2 attention.head_count_kv:2 attention.key_length:16 attention.q_lora_rank:32 \
            attention.kv_lora_rank:32 attention.qk_nope_head_dim:8 attention.qk_rope_head_dim:8 \
            attention.v_head_dim:16 expert_count:2 expert_used_count:1 expert_feed_forward_length:32 \
            expert_shared_feed_forward_length:32 leading_dense_block_count:1 full_attention_interval:3 ssm.conv_kernel:4",
        )
    } else {
        (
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
        )
    };
    let mut entries = Vec::new();
    for (s, item) in specs.split_whitespace().enumerate() {
        let mut parts = item.split(':');
        let lhs = parts.next().ok_or_else(|| terr(ERR_BAD_SHAPE))?;
        let rhs = parts.next().ok_or_else(|| terr(ERR_BAD_SHAPE))?;
        let tag = parts.next().ok_or_else(|| terr(ERR_BAD_SHAPE))?;
        let gt = match tag {
            "f32" => GT::F32,
            "q4_0" => GT::Q4_0,
            "q4_k" => GT::Q4K,
            "q5_k" => GT::Q5K,
            "q6_k" => GT::Q6K,
            "q8_0" => GT::Q8_0,
            "iq4_nl" => GT::Iq4Nl,
            _ => return Err(terr(ERR_BAD_SHAPE)),
        };
        let d: Vec<u64> = rhs
            .split('x')
            .map(|v| v.parse().map_err(terr))
            .collect::<Result<_>>()?;
        let n = usize::try_from(d.iter().product::<u64>()).map_err(terr)?;
        let mut vals = Vec::with_capacity(n);
        for i in 0..n {
            let sub = (i % 256).div_euclid(16);
            let scale_regime = match (s + sub) % 4 {
                0 => 0.00016_f32,
                1 => 0.005_f32,
                2 => 0.028_f32,
                _ => 0.0008_f32,
            };
            let rem = u8::try_from((i * 11 + s * 5 + sub * 3) % 23).map_err(terr)?;
            let raw = (f32::from(rem) - 11.0) * scale_regime + 0.0003;
            let val = if lhs.ends_with(SFX_SSM_A) || lhs.ends_with(SFX_SSM_A_WEIGHT) {
                -raw.abs().max(0.01_f32)
            } else {
                raw
            };
            vals.push(val);
        }
        let encoded = quantize_f32_to_gguf(gt, &vals)?;
        let pfx = if lhs.as_bytes().first().is_some_and(u8::is_ascii_digit) {
            TEST_BLK_DOT
        } else {
            EMPTY_STR
        };
        entries.push((format!("{pfx}{lhs}"), d, gt, encoded));
    }
    let mut meta_owned = vec![(
        TEST_META_ARCH.to_owned(),
        MV::String(TEST_ARCH_BAILING.to_owned()),
    )];
    for item in u32_meta.split_whitespace() {
        if let Some((k, v)) = item.split_once(':') {
            meta_owned.push((
                format!("{TEST_ARCH_BAILING}.{k}"),
                MV::U32(v.parse().map_err(terr)?),
            ));
        }
    }
    let meta: Vec<_> = meta_owned
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    let refs: Vec<_> = entries
        .iter()
        .map(|e| (e.0.as_str(), &e.1[..], e.2, &e.3[..]))
        .collect();
    let bytes = flm_safetensors::build_gguf_v3_bytes(&meta, &refs, 32)?;
    Ok(Arc::new(Store::from_vec(bytes)?))
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
fn run_single_token_gpu_forward(model: &Model, token: u32) -> Result<Vec<f32>> {
    let gw = model.ensure_graph_weights()?;
    let kernels = flm_ops::KernelRegistry::new(Arc::clone(&model.context))?;
    let mut state = model.create_state();
    state
        .ensure_device_capacity(model.context.as_ref(), 16, 0, 128)
        .map_err(gerr)?;
    let hidden = model.config.hidden_size;
    let vocab = model.config.vocab_size;
    let mut h_init = vec![0.0_f32; hidden];
    model
        .word_embeddings
        .embed_gather(&[token], None, &mut h_init)?;
    let h_buf = TypedBuffer::<f32>::storage_from(model.context.as_ref(), &h_init).map_err(gerr)?;
    let out_logits = TypedBuffer::<f32>::storage(model.context.as_ref(), vocab).map_err(gerr)?;
    let arena = TypedBuffer::<u32>::storage(model.context.as_ref(), 64 * 1024).map_err(gerr)?;
    let pool = ScratchRegionPool::new();
    let mut cmd = CommandStream::recording(Arc::clone(&model.context)).map_err(gerr)?;
    let params = ForwardParams {
        weights: &gw,
        kernels: &kernels,
        state: &state,
        arena: &arena,
        region_pool: Some(&pool),
        h_buf: &h_buf,
        out_logits: &out_logits,
        out_token_id: None,
        hidden_clip: model.hidden_clip,
        clip_counter_buf: None,
        slot_pool: None,
        taps: None,
        profiler: None,
    };
    model.record_forward(&mut cmd, &params)?;
    cmd.submit_and_wait().map_err(gerr)?;
    out_logits.read().map_err(gerr)
}

/// Max absolute logit drift between GPU `Affine8` forward and exact `f32` GGUF host reference.
#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
const EXACT_F32_AFFINE8_TOL: f32 = 5.0e-5;
/// Max absolute logit drift between exact-`f32` GPU `Affine8` forward and CPU `RepackedTiles::Gguf`
/// dynamic `Q8_1`/`Q8_K` integer-activation SIMD dot (`~2.35e-3` across 256-wide `Q4_K`/`Q5_K`/`Q6_K`
/// superblocks; lossy RTN `Affine4` Gate R re-quantization degrades logits by `>> 1e-2`).
#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
const CPU_Q8_ACT_FORWARD_TOL: f32 = 3.0e-3;
#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
const ERR_EXPECTED_DENSE_WEIGHTS: &str = "expected DenseWeights on layer 0";
#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
const ERR_EXPECTED_CONCAT_GATE_UP: &str = "expected upload_concat_affine8 gate_up view";

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
#[test]
fn test_load_gguf_decoder_layer_moe_mla_kda_forward() -> Result<()> {
    reset_lossy_affine4_requant_call_count();
    let vk = Arc::new(gpu_compute::vulkan::Context::new().map_err(gerr)?);
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());

    for hidden_32 in [true, false] {
        let store = build_quantized_hybrid_gguf_store(hidden_32)?;
        let cpu_model = load_model_from_gguf_store(Arc::clone(&cpu_dev), &store, None, None)?;
        let [l0, l1, l2] = cpu_model.layers.as_slice() else {
            return Err(Error::Tensor(ERR_EXPECTED_3_LAYERS.to_owned()));
        };
        assert!(matches!(l0.attention, AttentionModule::Kda(_)));
        assert!(matches!(l0.mlp, MlpModule::Dense(_)));
        assert!(matches!(l1.attention, AttentionModule::Kda(_)));
        assert!(matches!(l1.mlp, MlpModule::Moe(_)));
        assert!(matches!(l2.attention, AttentionModule::Mla(_)));
        assert!(matches!(l2.mlp, MlpModule::Moe(_)));

        let (mut cpu_state, mut cpu_logits) = (cpu_model.create_state(), vec![0.0_f32; 32]);
        cpu_model.forward(&[3], &mut cpu_state, &mut cpu_logits)?;
        assert!(
            cpu_logits.iter().all(|v| v.is_finite()) && cpu_logits.iter().any(|&v| v.abs() > 1e-4)
        );

        let gpu_ctx: Arc<dyn ComputeDevice> = vk.clone();
        let gpu_model = load_model_from_gguf_store(gpu_ctx, &store, None, None)?;
        for layer in &gpu_model.layers {
            if let MlpModule::Moe(moe) = &layer.mlp {
                for expert in &moe.experts {
                    assert!(expert.up_proj.device_weights.is_none());
                    assert!(expert.gate_proj.device_weights.is_none());
                    assert!(expert.down_proj.device_weights.is_none());
                }
            }
        }
        let gw = gpu_model.ensure_graph_weights()?;
        assert!(gw.lm_head().is_non_affine4());
        if hidden_32 {
            assert!(gw.lm_head().is_affine8());
        } else {
            assert_eq!(
                gw.lm_head().kquant_scheme(),
                Some(flm_common::WeightScheme::Q6K)
            );
        }
        let pre_uploaded = gpu_model
            .lm_head
            .device_weights
            .as_ref()
            .ok_or_else(|| Error::Tensor(ERR_MISSING_DEV_WEIGHTS.to_owned()))?;
        assert!(
            Arc::ptr_eq(&gw.lm_head().w_q, pre_uploaded),
            "DeviceQuantWeights::upload must adopt linear.device_weights without leaking VRAM"
        );
        let crate::model::graph_weights::MlpWeights::Dense(dense_w) =
            &gw.layer(LayerIdx::new(0))?.mlp
        else {
            return Err(Error::Tensor(ERR_EXPECTED_DENSE_WEIGHTS.to_owned()));
        };
        if hidden_32 {
            let gate_up = dense_w
                .gate_up
                .as_ref()
                .ok_or_else(|| Error::Tensor(ERR_EXPECTED_CONCAT_GATE_UP.to_owned()))?;
            assert!(dense_w.gate.is_affine8() && dense_w.up.is_affine8() && gate_up.is_affine8());
            assert!(Arc::ptr_eq(
                dense_w.gate.w_q.device_buffer(),
                dense_w.up.w_q.device_buffer()
            ));
        } else {
            assert_eq!(
                dense_w.gate.kquant_scheme(),
                Some(flm_common::WeightScheme::Q4K)
            );
            assert_eq!(
                dense_w.up.kquant_scheme(),
                Some(flm_common::WeightScheme::Q5K)
            );
            let crate::model::graph_weights::MlpWeights::Moe(moe2_w) =
                &gw.layer(LayerIdx::new(2))?.mlp
            else {
                return Err(Error::Tensor("expected MoeWeights on layer 2".to_owned()));
            };
            assert_eq!(
                moe2_w.experts_gate.kquant_scheme(),
                Some(flm_common::WeightScheme::Q4K)
            );
            assert_eq!(
                moe2_w.experts_up.kquant_scheme(),
                Some(flm_common::WeightScheme::Q5K)
            );
            assert_eq!(
                moe2_w.experts_down.kquant_scheme(),
                Some(flm_common::WeightScheme::Q6K)
            );
            assert!(!moe2_w.experts_gate.is_affine8());
            assert_eq!(
                moe2_w.shared_down.kquant_scheme(),
                Some(flm_common::WeightScheme::Iq4Nl)
            );
        }
        let (mut exact_ref_state, mut exact_ref_logits) =
            (gpu_model.create_state(), vec![0.0_f32; 32]);
        gpu_model.forward(&[3], &mut exact_ref_state, &mut exact_ref_logits)?;
        let gpu_logits = run_single_token_gpu_forward(&gpu_model, 3)?;
        let exact_diff = exact_ref_logits
            .iter()
            .zip(&gpu_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let exact_tol = if hidden_32 {
            EXACT_F32_AFFINE8_TOL
        } else {
            CPU_Q8_ACT_FORWARD_TOL
        };
        assert!(
            exact_diff < exact_tol,
            "hidden_32={hidden_32}: GPU vs device-model CPU forward max_abs_diff={exact_diff} >= {exact_tol}"
        );
        if hidden_32 {
            flm_testkit::tolerance::assert_rel_l2(
                &gpu_logits,
                &exact_ref_logits,
                flm_testkit::tolerance::TOL_CPU_GPU_F32,
            );
        }
        let max_diff = cpu_logits
            .iter()
            .zip(&gpu_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < CPU_Q8_ACT_FORWARD_TOL,
            "hidden_32={hidden_32}: GPU vs CPU Q8_1/Q8_K forward max_abs_diff={max_diff} >= {CPU_Q8_ACT_FORWARD_TOL}"
        );
    }
    assert_eq!(
        lossy_affine4_requant_call_count(),
        0,
        "ensure_graph_weights and GPU forward must execute zero lossy Affine4 re-quantizations"
    );
    Ok(())
}

#[test]
fn test_convert_gguf_kda_a_log_inverts_neg_exp_and_rejects_non_negative() -> Result<()> {
    let raw_neg_exp = vec![-(-3.203_125_f32).exp(), -4.5_f32.exp()];
    let converted = convert_gguf_kda_a_log("blk.0.ssm_a", raw_neg_exp)?;
    let expected = [-3.203_125_f32, 4.5_f32];
    for (&got, &want) in converted.iter().zip(&expected) {
        assert!((got - want).abs() < 1e-5_f32, "got={got} want={want}");
    }

    let passthrough = convert_gguf_kda_a_log("blk.1.kda_a_log", vec![-2.0_f32, 1.5_f32])?;
    assert_eq!(passthrough, vec![-2.0_f32, 1.5_f32]);

    for bad in [0.0_f32, 0.25_f32, f32::NAN, f32::NEG_INFINITY] {
        let res = convert_gguf_kda_a_log("blk.0.ssm_a", vec![-0.5_f32, bad]);
        assert!(
            matches!(res, Err(Error::Tensor(_))),
            "expected Error::Tensor for non-negative/non-finite ssm_a element {bad}"
        );
    }
    Ok(())
}

#[test]
fn test_count_trailing_gguf_nextn_blocks_separates_mtp() -> Result<()> {
    let f32_one = 1.0_f32.to_le_bytes();
    let dims = [1_u64];
    let bytes = flm_safetensors::build_gguf_v3_bytes(
        &[
            (TEST_META_ARCH, MV::String("qwen35".to_owned())),
            ("qwen35.block_count", MV::U32(3)),
        ],
        &[
            ("blk.0.attn_norm.weight", &dims, GT::F32, &f32_one),
            ("blk.1.attn_norm.weight", &dims, GT::F32, &f32_one),
            ("blk.2.attn_norm.weight", &dims, GT::F32, &f32_one),
            ("blk.2.nextn.enorm.weight", &dims, GT::F32, &f32_one),
        ],
        32,
    )?;
    let store = Store::from_vec(bytes)?;
    assert_eq!(count_trailing_gguf_nextn_blocks(&store, 3), 1);
    assert_eq!(count_trailing_gguf_nextn_blocks(&store, 2), 0);
    Ok(())
}

#[test]
fn test_l203f3_split_qkv_tiles_qk_heads_for_gguf_reordered_v_heads() -> Result<()> {
    // Case 1: kh=2, nh=4, rep=2, hd=2 (matches qwen3.5-9b-q4km rep=2 V-head tiling)
    // Layout: [q0(2), q1(2), k0(2), k1(2), v0(2), v1(2), v2(2), v3(2)] -> rows = 16
    let src_rep2: Vec<u16> = vec![
        10, 11, // q0
        20, 21, // q1
        30, 31, // k0
        40, 41, // k1
        100, 101, // v0
        110, 111, // v1
        120, 121, // v2
        130, 131, // v3
    ];
    let (q2, k2, v2) = split_qkv("blk.0.attn_qkv.weight", &src_rep2, 16, (4, 2))?;
    assert_eq!(
        q2,
        vec![10, 11, 20, 21, 10, 11, 20, 21],
        "rep=2 Q must be tiled [q0, q1, q0, q1], not interleaved [q0, q0, q1, q1]"
    );
    assert_eq!(
        k2,
        vec![30, 31, 40, 41, 30, 31, 40, 41],
        "rep=2 K must be tiled [k0, k1, k0, k1]"
    );
    assert_eq!(v2, vec![100, 101, 110, 111, 120, 121, 130, 131]);

    // Case 2: kh=2, nh=6, rep=3, hd=2 (matches qwen3.8-27b-q6k rep=3 V-head tiling)
    // Layout: [q0(2), q1(2), k0(2), k1(2), v0..v5(12)] -> rows = 20
    let src_rep3: Vec<u16> = vec![
        10, 11, // q0
        20, 21, // q1
        30, 31, // k0
        40, 41, // k1
        100, 101, 110, 111, 120, 121, 130, 131, 140, 141, 150, 151,
    ];
    let (q3, k3, v3) = split_qkv("blk.0.attn_qkv.weight", &src_rep3, 20, (6, 2))?;
    assert_eq!(
        q3,
        vec![10, 11, 20, 21, 10, 11, 20, 21, 10, 11, 20, 21],
        "rep=3 Q must be tiled [q0, q1, q0, q1, q0, q1]"
    );
    assert_eq!(
        k3,
        vec![30, 31, 40, 41, 30, 31, 40, 41, 30, 31, 40, 41],
        "rep=3 K must be tiled [k0, k1, k0, k1, k0, k1]"
    );
    assert_eq!(
        v3,
        vec![100, 101, 110, 111, 120, 121, 130, 131, 140, 141, 150, 151]
    );

    // Ensure rep_blocks remains interleaved for per-head scalar broadcasts (ssm_alpha / ssm_dt.bias).
    let per_head_scalars = [1_u16, 2, 3, 4];
    let broadcast = rep_blocks(&per_head_scalars, 1, (0, 4, 2))?;
    assert_eq!(broadcast, vec![1, 1, 2, 2, 3, 3, 4, 4]);
    Ok(())
}

#[test]
fn test_refine_dense_gguf_quant_scheme_recognizes_bonsai_ternary_types() -> Result<()> {
    let dims = Dims {
        hidden_size: 128,
        vocab_size: 256,
        num_hidden_layers: 1,
        max_position_embeddings: 512,
        tie_word_embeddings: true,
    };
    let mut meta = std::collections::BTreeMap::new();
    meta.insert("qwen3.attention.head_count".to_owned(), MV::U32(2));
    meta.insert("qwen3.attention.head_count_kv".to_owned(), MV::U32(2));
    meta.insert("qwen3.feed_forward_length".to_owned(), MV::U32(256));
    let ad = ArchRegistry::resolve_gguf(canonical_gguf_arch("qwen3")).map_err(cerr)?;
    let shape = [128_u64, 2_u64];
    for gt in [GT::Q1_0, GT::Q2_0, GT::Pq2_0, GT::Ptq1_0] {
        let mut spec = build_gguf_model_spec(ad, "qwen3", &dims, &meta)?;
        assert!(spec.is_dense());
        spec.quant = flm_common::QuantScheme::Affine8Bit { group_size: 64 };
        let payload = vec![0_u8; gt.byte_len_for_numel(256)?];
        let store = Store::from_vec(flm_safetensors::build_gguf_v3_bytes(
            &[],
            &[("blk.0.attn_q.weight", &shape, gt, &payload)],
            32,
        )?)?;
        config::refine_dense_gguf_quant_scheme(&store, &mut spec);
        assert!(
            matches!(spec.quant, flm_common::QuantScheme::Affine4Bit { .. }),
            "expected Affine4Bit for dense {gt:?}, got {:?}",
            spec.quant
        );
    }
    Ok(())
}
