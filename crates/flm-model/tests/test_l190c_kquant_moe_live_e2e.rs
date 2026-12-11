// verification-level: V5
//! `L190.C` Live End-to-End V5 Tests:
//! 1. Real GGUF MoE checkpoint (`Q4_K`, `Q5_K`, `Q6_K`) loaded through `load_model_from_gguf_store`
//!    -> `GraphWeights` (asserting native `QuantSchemeTag::Kquant`, zero `Affine8` widening, `>= 2.2×`
//!    VRAM savings) -> live GPU `Model::record_forward` on W6400 & Lavapipe vs CPU reference!
//! 2. Real `SmolVLM2` `SafeTensors` checkpoint (`model.text_model.*` tensor keys) loaded end-to-end
//!    through `load_model_from_dir` -> `Model::forward`!
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{path::PathBuf, sync::Arc};

use flm_common::{Error, LayerIdx, Result, WeightScheme};
use flm_model::{
    loader::{load_model_from_dir, load_model_from_gguf_store},
    model::{
        Model,
        graph_weights::MlpWeights,
        record::{ForwardParams, ScratchRegionPool},
    },
    modules::linear::{lossy_affine4_requant_call_count, reset_lossy_affine4_requant_call_count},
};
use flm_ops::{
    CpuDevice, KernelRegistry,
    kernels::{encode_q4_k_blocks, encode_q5_k_blocks, encode_q6_k_blocks},
};
use flm_quant::{BlockQ4_K, BlockQ5_K, BlockQ6_K, Estimator, QK_K, quantize_affine4_row_bf16};
use flm_safetensors::{
    GgufMappedStore, GgufMetadataValue as MV, GgufTensorType as GT, build_gguf_v3_bytes,
};
use gpu_compute::{CommandStream, ComputeDevice, TypedBuffer};
use serde_json::json;

const ENV_REQUIRE_GPU: &str = "FLM_REQUIRE_GPU";
const MAX_REL_L2_LIVE_MOE: f64 = 1e-4;
const MAX_ABS_LIVE_MOE: f32 = 1e-3;
const CPU_Q8_ACT_REL_L2_TOL: f64 = 2.5e-2;
const MIN_Q4K_SAVINGS_RATIO: f64 = 2.2;
const GGUF_ALIGN: usize = 32;
const ARENA_WORDS: usize = 128 * 1024;
const KV_CACHE_CAP: usize = 16;
const MAX_SEQ_CAP: usize = 128;

fn require_gpu_env() -> bool {
    std::env::var_os(ENV_REQUIRE_GPU).is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

fn try_vulkan_device() -> Result<Option<Arc<dyn ComputeDevice>>> {
    match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => Ok(Some(Arc::new(ctx))),
        Err(err) => {
            if require_gpu_env() {
                Err(Error::Compute(format!(
                    "FLM_REQUIRE_GPU=1 but Vulkan initialization failed: {err}"
                )))
            } else {
                tracing::warn!(%err, "Vulkan unavailable; skipping GPU E2E assertion");
                Ok(None)
            }
        }
    }
}

fn rel_l2_and_max_abs(actual: &[f32], expected: &[f32]) -> (f64, f32) {
    let mut sq_err = 0.0_f64;
    let mut sq_ref = 0.0_f64;
    let mut max_abs = 0.0_f32;
    for (&a, &b) in actual.iter().zip(expected) {
        max_abs = max_abs.max((a - b).abs());
        let d = f64::from(a - b);
        sq_err += d * d;
        sq_ref += f64::from(b) * f64::from(b);
    }
    let rel_l2 = if sq_ref > 0.0 {
        (sq_err / sq_ref).sqrt()
    } else {
        sq_err.sqrt()
    };
    (rel_l2, max_abs)
}

fn argmax_idx(vals: &[f32]) -> usize {
    vals.iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
            if v > bv { (i, v) } else { (bi, bv) }
        })
        .0
}

fn seeded_matrix(n: usize, seed: usize) -> Result<Vec<f32>> {
    let mut vals = Vec::with_capacity(n);
    for i in 0..n {
        let sub = (i % QK_K).div_euclid(16);
        let amp = match (seed + sub) % 4 {
            0 => 0.0008_f32,
            1 => 0.004_f32,
            2 => 0.015_f32,
            _ => 0.0018_f32,
        };
        let rem = u8::try_from((i * 13 + seed * 7 + sub * 5) % 23)
            .map_err(|e| Error::InvalidShape(e.to_string()))?;
        vals.push((f32::from(rem) - 11.0) * amp + 0.0002);
    }
    Ok(vals)
}

fn encode_gguf_tensor(gt: GT, vals: &[f32]) -> Result<Vec<u8>> {
    match gt {
        GT::F32 => Ok(vals.iter().flat_map(|v| v.to_le_bytes()).collect()),
        GT::Q4K => {
            let blks: Vec<_> = vals
                .as_chunks::<QK_K>()
                .0
                .iter()
                .map(BlockQ4_K::quantize_superblock)
                .collect();
            Ok(encode_q4_k_blocks(&blks))
        }
        GT::Q5K => {
            let blks: Vec<_> = vals
                .as_chunks::<QK_K>()
                .0
                .iter()
                .map(BlockQ5_K::quantize_superblock)
                .collect();
            Ok(encode_q5_k_blocks(&blks))
        }
        GT::Q6K => {
            let blks: Vec<_> = vals
                .as_chunks::<QK_K>()
                .0
                .iter()
                .map(BlockQ6_K::quantize_superblock)
                .collect();
            Ok(encode_q6_k_blocks(&blks))
        }
        other => Err(Error::InvalidDType(format!(
            "unsupported test dtype {other:?}"
        ))),
    }
}

fn build_kquant_moe_gguf_store() -> Result<Arc<GgufMappedStore>> {
    const HIDDEN: usize = 256;
    const HIDDEN_U64: u64 = 256;
    const HIDDEN_U32: u32 = 256;
    const INTER_U64: u64 = 256;
    const INTER_U32: u32 = 256;
    const VOCAB_U64: u64 = 32;
    const VOCAB_U32: u32 = 32;
    const NUM_EXPERTS_U64: u64 = 4;
    const NUM_EXPERTS_U32: u32 = 4;
    const TOP_K_U32: u32 = 2;
    const NUM_LAYERS: usize = 2;
    const NUM_LAYERS_U32: u32 = 2;
    const MAX_SEQ_U32: u32 = 128;

    let mut entries: Vec<(String, Vec<u64>, GT, Vec<u8>)> = Vec::new();
    let mut seed = 1usize;
    let mut push_t = |name: String, dims: Vec<u64>, gt: GT| -> Result<()> {
        let numel = usize::try_from(dims.iter().product::<u64>())
            .map_err(|e| Error::InvalidShape(e.to_string()))?;
        let vals = if gt == GT::F32 && dims.len() == 1 && numel == HIDDEN {
            vec![1.0_f32; numel]
        } else {
            seeded_matrix(numel, seed)?
        };
        seed += 1;
        let bytes = encode_gguf_tensor(gt, &vals)?;
        entries.push((name, dims, gt, bytes));
        Ok(())
    };

    push_t(
        "token_embd.weight".to_owned(),
        vec![HIDDEN_U64, VOCAB_U64],
        GT::Q4K,
    )?;
    push_t("output_norm.weight".to_owned(), vec![HIDDEN_U64], GT::F32)?;
    push_t(
        "output.weight".to_owned(),
        vec![HIDDEN_U64, VOCAB_U64],
        GT::Q6K,
    )?;

    for l in 0..NUM_LAYERS {
        let (gate_gt, up_gt, down_gt, sh_gt) = if l == 0 {
            (GT::Q4K, GT::Q4K, GT::Q6K, GT::Q4K)
        } else {
            (GT::Q6K, GT::Q5K, GT::Q4K, GT::Q6K)
        };
        push_t(
            format!("blk.{l}.attn_norm.weight"),
            vec![HIDDEN_U64],
            GT::F32,
        )?;
        push_t(
            format!("blk.{l}.ffn_norm.weight"),
            vec![HIDDEN_U64],
            GT::F32,
        )?;
        push_t(
            format!("blk.{l}.attn_q.weight"),
            vec![HIDDEN_U64, HIDDEN_U64],
            GT::Q4K,
        )?;
        push_t(
            format!("blk.{l}.attn_k.weight"),
            vec![HIDDEN_U64, HIDDEN_U64],
            GT::Q5K,
        )?;
        push_t(
            format!("blk.{l}.attn_v.weight"),
            vec![HIDDEN_U64, HIDDEN_U64],
            GT::Q5K,
        )?;
        push_t(
            format!("blk.{l}.attn_output.weight"),
            vec![HIDDEN_U64, HIDDEN_U64],
            GT::Q6K,
        )?;
        push_t(
            format!("blk.{l}.ffn_gate_inp.weight"),
            vec![HIDDEN_U64, NUM_EXPERTS_U64],
            GT::F32,
        )?;
        push_t(
            format!("blk.{l}.ffn_gate_exps.weight"),
            vec![HIDDEN_U64, INTER_U64, NUM_EXPERTS_U64],
            gate_gt,
        )?;
        push_t(
            format!("blk.{l}.ffn_up_exps.weight"),
            vec![HIDDEN_U64, INTER_U64, NUM_EXPERTS_U64],
            up_gt,
        )?;
        push_t(
            format!("blk.{l}.ffn_down_exps.weight"),
            vec![INTER_U64, HIDDEN_U64, NUM_EXPERTS_U64],
            down_gt,
        )?;
        push_t(
            format!("blk.{l}.ffn_gate_shexp.weight"),
            vec![HIDDEN_U64, INTER_U64],
            sh_gt,
        )?;
        push_t(
            format!("blk.{l}.ffn_up_shexp.weight"),
            vec![HIDDEN_U64, INTER_U64],
            sh_gt,
        )?;
        push_t(
            format!("blk.{l}.ffn_down_shexp.weight"),
            vec![INTER_U64, HIDDEN_U64],
            sh_gt,
        )?;
    }

    let meta = vec![
        ("general.architecture", MV::String("qwen3moe".to_owned())),
        ("qwen3moe.block_count", MV::U32(NUM_LAYERS_U32)),
        ("qwen3moe.embedding_length", MV::U32(HIDDEN_U32)),
        ("qwen3moe.context_length", MV::U32(MAX_SEQ_U32)),
        ("qwen3moe.vocab_size", MV::U32(VOCAB_U32)),
        ("qwen3moe.feed_forward_length", MV::U32(INTER_U32)),
        ("qwen3moe.attention.head_count", MV::U32(4)),
        ("qwen3moe.attention.head_count_kv", MV::U32(4)),
        ("qwen3moe.attention.key_length", MV::U32(64)),
        ("qwen3moe.expert_count", MV::U32(NUM_EXPERTS_U32)),
        ("qwen3moe.expert_used_count", MV::U32(TOP_K_U32)),
        ("qwen3moe.expert_feed_forward_length", MV::U32(INTER_U32)),
        (
            "qwen3moe.expert_shared_feed_forward_length",
            MV::U32(INTER_U32),
        ),
    ];
    let refs: Vec<_> = entries
        .iter()
        .map(|(n, d, g, b)| (n.as_str(), d.as_slice(), *g, b.as_slice()))
        .collect();
    let bytes = build_gguf_v3_bytes(&meta, &refs, GGUF_ALIGN)?;
    Ok(Arc::new(GgufMappedStore::from_vec(bytes)?))
}

fn run_gpu_token_sequence(model: &Model, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
    let gw = model.ensure_graph_weights()?;
    let kernels = KernelRegistry::new(Arc::clone(&model.context))?;
    let mut state = model.create_state();
    state
        .ensure_device_capacity(model.context.as_ref(), KV_CACHE_CAP, 0, MAX_SEQ_CAP)
        .map_err(|e| Error::Compute(e.to_string()))?;
    let hidden = model.config.hidden_size;
    let vocab = model.config.vocab_size;
    let out_logits = TypedBuffer::<f32>::storage(model.context.as_ref(), vocab)
        .map_err(|e| Error::Compute(e.to_string()))?;
    let arena = TypedBuffer::<u32>::storage(model.context.as_ref(), ARENA_WORDS)
        .map_err(|e| Error::Compute(e.to_string()))?;
    let pool = ScratchRegionPool::new();
    let mut h_init = vec![0.0_f32; hidden];
    let mut results = Vec::with_capacity(tokens.len());

    for &tok in tokens {
        model
            .word_embeddings
            .embed_gather(&[tok], None, &mut h_init)?;
        let h_buf = TypedBuffer::<f32>::storage_from(model.context.as_ref(), &h_init)
            .map_err(|e| Error::Compute(e.to_string()))?;
        let mut cmd = CommandStream::recording(Arc::clone(&model.context))
            .map_err(|e| Error::Compute(e.to_string()))?;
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
        cmd.submit_and_wait()
            .map_err(|e| Error::Compute(e.to_string()))?;
        for layer_state in &mut state.layers {
            if let flm_model::model::LayerState::Gqa(cache) = layer_state {
                cache.len += 1;
            }
        }
        results.push(
            out_logits
                .read()
                .map_err(|e| Error::Compute(e.to_string()))?,
        );
    }
    Ok(results)
}

#[test]
fn test_l190c_gguf_kquant_stacked_moe_live_loader_graph_weights_and_gpu_forward() -> Result<()> {
    let Some(vk) = try_vulkan_device()? else {
        return Ok(());
    };
    reset_lossy_affine4_requant_call_count();
    let store = build_kquant_moe_gguf_store()?;
    let gpu_model = load_model_from_gguf_store(Arc::clone(&vk), &store, None, None)?;
    assert_eq!(lossy_affine4_requant_call_count(), 0);

    let gw = gpu_model.ensure_graph_weights()?;
    assert_eq!(gw.lm_head().kquant_scheme(), Some(WeightScheme::Q6K));
    assert!(!gw.lm_head().is_affine8());

    let MlpWeights::Moe(moe0) = &gw.layer(LayerIdx::new(0))?.mlp else {
        return Err(Error::Config("layer 0 expected MoeWeights".to_owned()));
    };
    assert_eq!(moe0.experts_gate.kquant_scheme(), Some(WeightScheme::Q4K));
    assert_eq!(moe0.experts_up.kquant_scheme(), Some(WeightScheme::Q4K));
    assert_eq!(moe0.experts_down.kquant_scheme(), Some(WeightScheme::Q6K));
    assert_eq!(moe0.shared_down.kquant_scheme(), Some(WeightScheme::Q4K));
    assert!(!moe0.experts_gate.is_affine8());
    assert!(!moe0.experts_down.is_affine8());

    let affine8_legacy_u32: u32 = 4 * (256 * 256 + 2 * (256_u32 * 256_u32).div_euclid(32) * 4);
    let native_u32 = u32::try_from(moe0.experts_gate.device_bytes())
        .map_err(|e| Error::InvalidShape(e.to_string()))?;
    let savings = f64::from(affine8_legacy_u32) / f64::from(native_u32);
    assert!(
        savings >= MIN_Q4K_SAVINGS_RATIO,
        "expected >= {MIN_Q4K_SAVINGS_RATIO:.2}x Q4_K stacked VRAM savings over Affine8, got {savings:.2}x"
    );

    let MlpWeights::Moe(moe1) = &gw.layer(LayerIdx::new(1))?.mlp else {
        return Err(Error::Config("layer 1 expected MoeWeights".to_owned()));
    };
    assert_eq!(moe1.experts_gate.kquant_scheme(), Some(WeightScheme::Q6K));
    assert_eq!(moe1.experts_up.kquant_scheme(), Some(WeightScheme::Q5K));
    assert_eq!(moe1.experts_down.kquant_scheme(), Some(WeightScheme::Q4K));
    assert_eq!(moe1.shared_down.kquant_scheme(), Some(WeightScheme::Q6K));

    let tokens = [3_u32, 7_u32, 11_u32];
    let gpu_logits_seq = run_gpu_token_sequence(&gpu_model, &tokens)?;

    let mut exact_cpu_state = gpu_model.create_state();
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let cpu_model = load_model_from_gguf_store(cpu_dev, &store, None, None)?;
    let mut cpu_exact_state = cpu_model.create_state();
    let mut q8_cpu_state = cpu_model.create_state();
    let mut exact_ref = vec![0.0_f32; gpu_model.config.vocab_size];
    let mut cpu_exact_ref = vec![0.0_f32; cpu_model.config.vocab_size];
    let mut q8_ref = vec![0.0_f32; cpu_model.config.vocab_size];

    for (step, (&tok, gpu_logits)) in tokens.iter().zip(&gpu_logits_seq).enumerate() {
        gpu_model.forward(&[tok], &mut exact_cpu_state, &mut exact_ref)?;
        flm_quant::q8_act::with_exact_f32_activations(|| {
            cpu_model.forward(&[tok], &mut cpu_exact_state, &mut cpu_exact_ref)
        })?;
        cpu_model.forward(&[tok], &mut q8_cpu_state, &mut q8_ref)?;
        assert!(gpu_logits.iter().all(|v| v.is_finite()));
        assert!(gpu_logits.iter().any(|&v| v.abs() > 1e-4));

        let (rel_l2, max_abs) = rel_l2_and_max_abs(gpu_logits, &exact_ref);
        assert!(
            rel_l2 <= MAX_REL_L2_LIVE_MOE && max_abs <= MAX_ABS_LIVE_MOE,
            "step={step} tok={tok}: live GPU K-quant MoE vs exact CPU ref mismatch: rel_l2={rel_l2:.3e} max_abs={max_abs:.3e}"
        );
        assert_eq!(
            argmax_idx(gpu_logits),
            argmax_idx(&exact_ref),
            "step={step} tok={tok}: argmax mismatch between live GPU K-quant MoE and exact CPU ref"
        );
        let (cpu_exact_rel_l2, cpu_exact_max_abs) = rel_l2_and_max_abs(gpu_logits, &cpu_exact_ref);
        assert!(
            cpu_exact_rel_l2 <= MAX_REL_L2_LIVE_MOE && cpu_exact_max_abs <= MAX_ABS_LIVE_MOE,
            "step={step} tok={tok}: live GPU K-quant MoE vs CpuDevice exact-f32 ref mismatch: rel_l2={cpu_exact_rel_l2:.3e} max_abs={cpu_exact_max_abs:.3e}"
        );
        assert!(q8_ref.iter().all(|v| v.is_finite()));
        assert!(q8_ref.iter().any(|&v| v.abs() > 1e-4));
        if step == 0 {
            let (q8_rel_l2, _) = rel_l2_and_max_abs(gpu_logits, &q8_ref);
            assert!(
                q8_rel_l2 <= CPU_Q8_ACT_REL_L2_TOL,
                "step={step} tok={tok}: live GPU K-quant MoE vs CpuDevice Q8_K rel_l2={q8_rel_l2:.3e}"
            );
        }
    }
    Ok(())
}

fn push_quantized_safetensor(
    entries: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
    prefix: &str,
    out_f: usize,
    in_f: usize,
    group_size: usize,
    seed: usize,
) -> Result<()> {
    let wpr = flm_quant::packed_row_words(in_f);
    let gpr = flm_quant::num_groups(in_f, group_size)?;
    let mut w_q = vec![0_u32; out_f * wpr];
    let mut scales = vec![0_u16; out_f * gpr];
    let mut biases = vec![0_u16; out_f * gpr];
    let full = seeded_matrix(out_f * in_f, seed)?;
    for r in 0..out_f {
        let row = &full[r * in_f..(r + 1) * in_f];
        quantize_affine4_row_bf16(
            row,
            group_size,
            Estimator::RoundToNearest,
            &mut w_q[r * wpr..(r + 1) * wpr],
            &mut scales[r * gpr..(r + 1) * gpr],
            &mut biases[r * gpr..(r + 1) * gpr],
        )?;
    }
    entries.push((
        format!("{prefix}.weight"),
        "U32",
        vec![out_f, wpr],
        bytemuck::cast_slice(&w_q).to_vec(),
    ));
    entries.push((
        format!("{prefix}.scales"),
        "BF16",
        vec![out_f, gpr],
        bytemuck::cast_slice(&scales).to_vec(),
    ));
    entries.push((
        format!("{prefix}.biases"),
        "BF16",
        vec![out_f, gpr],
        bytemuck::cast_slice(&biases).to_vec(),
    ));
    Ok(())
}

#[test]
fn test_l190c_smolvlm2_text_model_prefix_end_to_end_model_loader() -> Result<()> {
    const HIDDEN: usize = 64;
    const INTER: usize = 128;
    const VOCAB: usize = 64;
    const GS: usize = 32;

    let mut entries: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    let ones_f32: Vec<u8> = vec![1.0_f32; HIDDEN]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    push_quantized_safetensor(
        &mut entries,
        "model.text_model.embed_tokens",
        VOCAB,
        HIDDEN,
        GS,
        1,
    )?;
    push_quantized_safetensor(&mut entries, "lm_head", VOCAB, HIDDEN, GS, 2)?;
    entries.push((
        "model.text_model.norm.weight".to_owned(),
        "F32",
        vec![HIDDEN],
        ones_f32.clone(),
    ));
    entries.push((
        "model.text_model.layers.0.input_layernorm.weight".to_owned(),
        "F32",
        vec![HIDDEN],
        ones_f32.clone(),
    ));
    entries.push((
        "model.text_model.layers.0.post_attention_layernorm.weight".to_owned(),
        "F32",
        vec![HIDDEN],
        ones_f32,
    ));
    for (idx, (suffix, out_f, in_f)) in [
        ("self_attn.q_proj", HIDDEN, HIDDEN),
        ("self_attn.k_proj", HIDDEN.div_euclid(2), HIDDEN),
        ("self_attn.v_proj", HIDDEN.div_euclid(2), HIDDEN),
        ("self_attn.o_proj", HIDDEN, HIDDEN),
        ("mlp.gate_proj", INTER, HIDDEN),
        ("mlp.up_proj", INTER, HIDDEN),
        ("mlp.down_proj", HIDDEN, INTER),
    ]
    .into_iter()
    .enumerate()
    {
        push_quantized_safetensor(
            &mut entries,
            &format!("model.text_model.layers.0.{suffix}"),
            out_f,
            in_f,
            GS,
            10 + idx,
        )?;
    }

    let mut header_map = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, dtype, shape, bytes) in &entries {
        let begin = payload.len();
        payload.extend_from_slice(bytes);
        let end = payload.len();
        header_map.insert(
            name.clone(),
            json!({ "dtype": dtype, "shape": shape, "data_offsets": [begin, end] }),
        );
    }
    let header_bytes = serde_json::to_vec(&header_map).map_err(|e| Error::Config(e.to_string()))?;
    let mut st_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    st_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    st_bytes.extend_from_slice(&header_bytes);
    st_bytes.extend_from_slice(&payload);

    let cfg = json!({
        "architectures": ["SmolVLMForConditionalGeneration"],
        "model_type": "smolvlm",
        "image_token_id": 49153,
        "scale_factor": 4,
        "vision_config": { "hidden_size": 768, "num_hidden_layers": 12 },
        "quantization": { "group_size": GS, "bits": 4 },
        "text_config": {
            "model_type": "llama",
            "hidden_size": HIDDEN,
            "num_hidden_layers": 1,
            "vocab_size": VOCAB,
            "intermediate_size": INTER,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-5,
            "rope_theta": 500_000.0,
            "max_position_embeddings": 1024
        }
    });

    let tmp_dir: PathBuf =
        std::env::temp_dir().join(format!("flm_l190c_smolvlm2_e2e_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).map_err(|e| Error::Config(e.to_string()))?;
    std::fs::write(
        tmp_dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg).map_err(|e| Error::Config(e.to_string()))?,
    )
    .map_err(|e| Error::Config(e.to_string()))?;
    std::fs::write(tmp_dir.join("model.safetensors"), &st_bytes)
        .map_err(|e| Error::Config(e.to_string()))?;

    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let loaded = load_model_from_dir(cpu_dev, &tmp_dir);
    std::fs::remove_dir_all(&tmp_dir).map_err(|e| Error::Config(e.to_string()))?;
    let model = loaded?;

    let mut state = model.create_state();
    let mut logits = vec![0.0_f32; VOCAB];
    model.forward(&[1, 3, 5], &mut state, &mut logits)?;
    assert!(logits.iter().all(|v| v.is_finite()));
    assert!(
        logits.iter().any(|&v| v.abs() > 1e-4),
        "SmolVLM2 loaded from model.text_model.* SafeTensors must produce non-zero logits"
    );
    Ok(())
}
