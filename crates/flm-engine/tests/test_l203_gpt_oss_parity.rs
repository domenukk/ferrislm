// verification-level: V5
//! Gate R end-to-end parity & mutation suite for `OpenAI` `gpt-oss` (`L203`).
//!
//! Verifies across CPU, Vulkan GPU (`AllResident` + `DecodeReplayCache` + `StreamedMoe` `SlotPool`
//! + `KvPrecision::{F32, Bf16, WhtKv4}`), `wgpu` GPU, and multi-shard `LayerRangePipeline`:
//! 1. `post_attention_norm.weight` wired as pre-MoE `post_attention_layernorm` (`post_self_attn_layernorm == None`).
//! 2. Alternating SWA (`128` on even layers, full causal on odd layers) + `YaRN` `truncate = false` default.
//! 3. Per-head learned `attn_sinks` (`blk.{l}.attn_sinks.weight`) + `attn_{q,k,v,output}.bias`
//!    (with mutation proofs proving zeroing sinks or `o_bias` shifts logits materially even at `pos = 0`).
//! 4. `router_bias` (`blk.{l}.ffn_gate_inp.bias`, distinct from `DeepSeek` `e_score_correction_bias`),
//!    per-expert `ffn_{gate,up,down}_exps.bias`, and `SwigluVariant::OaiSwiglu { alpha: 1.702, limit: 7.0 }`.
//! 5. Native compact `4.25 bpw` OCP `MXFP4` (`QuantSchemeTag::Mxfp4`) GPU MoE weights & `SlotPool`
//!    streaming without `Affine8` widening.

#![forbid(unsafe_code)]

use std::{
    path::Path,
    sync::{Arc, OnceLock},
};

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::{
    AttentionSpec, Error, GenerationConfig, KvPrecision, LayerIdx, QuantScheme, Result,
    RopeScaling, WindowSize,
    spec::{GPT_OSS_SWIGLU_ALPHA, GPT_OSS_SWIGLU_LIMIT, SwigluVariant},
};
use flm_engine::{
    Engine, SamplingOptions, SessionState,
    decode::{
        DecodeReplayCache, decode_step, dispatches_recorded_last_step, reset_decode_replay_cache,
    },
    device::{
        DevicePlacementPlan, LayerRange, LayerRangeExecutor, LayerRangePipeline,
        LocalLayerRangeExecutor, SplitMode,
    },
    gpu_decode_state::GpuDecodeState,
    prefill,
    sampling::sample_greedy,
};
use flm_model::{
    loader::{
        ActiveLayerMask, load_model_from_gguf_file, load_model_from_gguf_store,
        load_model_from_gguf_store_with_mask,
    },
    model::{
        AttentionModule, MlpModule, Model,
        graph_weights::{AttentionWeights, MlpWeights, QuantSchemeTag},
    },
    modules::gqa::cache::GqaKvPrecision,
};
use flm_ops::{
    CpuDevice,
    kernels::norm_lowrank_gated::{oai_swiglu_cpu, oai_swiglu_scalar},
};
use flm_quant::{
    GGUF_MXFP4_BLOCK_BYTES, MXFP4_GROUP_SIZE, quantize_gguf_mxfp4_block,
    strata::quantize_q8_0_row_raw,
};
use flm_safetensors::{
    GGUF_DEFAULT_ALIGNMENT, GgufMappedStore, GgufMetadataValue as MV, GgufTensorType as GT,
    build_gguf_v3_bytes,
};
use flm_stream::{StreamMode, StreamOptions};
use flm_testkit::gpu::serial_guard;
use flm_tokenizer::{BpeTokenizer, Tokenizer};
use gpu_compute::ComputeDevice;

const HIDDEN_DIM: usize = 256;
const INTER_DIM: usize = 256;
const VOCAB_SIZE: usize = 32;
const NUM_EXPERTS: usize = 4;
const TOP_K: usize = 2;
const NUM_LAYERS: usize = 2;
const NUM_HEADS: usize = 4;
const NUM_KV_HEADS: usize = 2;
const HEAD_DIM: usize = 64;
const Q_DIM: usize = NUM_HEADS * HEAD_DIM;
const KV_DIM: usize = NUM_KV_HEADS * HEAD_DIM;
const SWA_WINDOW: u32 = 128;
const YARN_FACTOR: f32 = 32.0;
const YARN_ORIG_CTX: usize = 4096;
const RAND_SCALE_DIV: f32 = 32_768.0;
const SEED_GPT_OSS: u64 = 0x2030_6974_0550_0001;
const PROMPT_TOKENS: [u32; 6] = [1, 5, 11, 7, 19, 3];
const DECODE_STEPS: usize = 4;
const CPU_BATCH_PARITY_TOL: f32 = 1e-4;
const GPU_LOGIT_PARITY_TOL: f32 = 1e-3;
const GPU_WHT_CPU_PARITY_TOL: f32 = 5e-3;
const BF16_VS_F32_LOGIT_TOL: f32 = 0.15;
const WHT_KV4_ATTN_TOL: f32 = 0.08;
const MUTATION_MIN_DELTA: f32 = 1e-2;
const BOUNDED_STREAM_SLOTS: usize = 4;
const SINK_TEMPLATE: [f32; NUM_HEADS] = [6.5, -1.25, 3.75, 7.875];
const EXPECTED_MXFP4_STACK_BYTES: u64 =
    (NUM_EXPERTS * INTER_DIM * HIDDEN_DIM * GGUF_MXFP4_BLOCK_BYTES).div_euclid(MXFP4_GROUP_SIZE)
        as u64;

type TensorEntry = (String, Vec<u64>, GT, Vec<u8>);
type RunLogits = (Vec<f32>, Vec<(u32, Vec<f32>)>);

#[derive(Debug, Clone, Copy)]
struct SyntheticGptOssOptions {
    include_sinks: bool,
    include_o_bias: bool,
    include_router_bias: bool,
    include_expert_biases: bool,
    boost_router_expert3: bool,
}

impl Default for SyntheticGptOssOptions {
    fn default() -> Self {
        Self {
            include_sinks: true,
            include_o_bias: true,
            include_router_bias: true,
            include_expert_biases: true,
            boost_router_expert3: false,
        }
    }
}

fn u64_dim(v: usize) -> Result<u64> {
    u64::try_from(v).map_err(|err| Error::InvalidShape(format!("usize->u64 overflow ({v}): {err}")))
}

fn u32_dim(v: usize) -> Result<u32> {
    u32::try_from(v).map_err(|err| Error::InvalidShape(format!("usize->u32 overflow ({v}): {err}")))
}

fn gen_f32(rng: &mut RomuDuoJrRand, len: usize, scale: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let [lo, hi, ..] = rng.next().to_le_bytes();
        let bits = u16::from_le_bytes([lo, hi]);
        out.push(((f32::from(bits) / RAND_SCALE_DIV) - 1.0_f32) * scale);
    }
    out
}

fn encode_f32(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn encode_mxfp4(vals: &[f32]) -> Vec<u8> {
    let mut out =
        Vec::with_capacity(vals.len().div_euclid(MXFP4_GROUP_SIZE) * GGUF_MXFP4_BLOCK_BYTES);
    for chunk in vals.as_chunks::<MXFP4_GROUP_SIZE>().0 {
        out.extend_from_slice(&quantize_gguf_mxfp4_block(chunk));
    }
    out
}

fn push_seeded_tensor(
    entries: &mut Vec<TensorEntry>,
    rng: &mut RomuDuoJrRand,
    name: String,
    dims: Vec<u64>,
    gt: GT,
    scale: f32,
) -> Result<()> {
    let numel = usize::try_from(dims.iter().product::<u64>())
        .map_err(|err| Error::InvalidShape(err.to_string()))?;
    let vals = if gt == GT::F32 && dims.len() == 1 && name.contains("norm") {
        vec![1.0_f32; numel]
    } else {
        gen_f32(rng, numel, scale)
    };
    let bytes = match gt {
        GT::F32 => encode_f32(&vals),
        GT::Q8_0 => quantize_q8_0_row_raw(&vals),
        GT::Mxfp4 => encode_mxfp4(&vals),
        other => {
            return Err(Error::InvalidDType(format!(
                "unexpected test tensor type {other:?}"
            )));
        }
    };
    entries.push((name, dims, gt, bytes));
    Ok(())
}

fn push_gpt_oss_layer_tensors(
    entries: &mut Vec<TensorEntry>,
    rng: &mut RomuDuoJrRand,
    layer_idx: usize,
    opts: SyntheticGptOssOptions,
) -> Result<()> {
    let h64 = u64_dim(HIDDEN_DIM)?;
    let inter64 = u64_dim(INTER_DIM)?;
    let e64 = u64_dim(NUM_EXPERTS)?;
    let q64 = u64_dim(Q_DIM)?;
    let kv64 = u64_dim(KV_DIM)?;
    let heads64 = u64_dim(NUM_HEADS)?;
    let l = layer_idx;
    let l_f = f32::from(
        u16::try_from(l)
            .map_err(|err| Error::InvalidShape(format!("layer_idx overflow: {err}")))?,
    );

    for (suffix, dims, gt, scale) in [
        ("attn_norm.weight", vec![h64], GT::F32, 1.0_f32),
        ("post_attention_norm.weight", vec![h64], GT::F32, 1.0),
        ("attn_q.weight", vec![h64, q64], GT::Q8_0, 0.12),
        ("attn_q.bias", vec![q64], GT::F32, 0.15),
        ("attn_k.weight", vec![h64, kv64], GT::Q8_0, 0.12),
        ("attn_k.bias", vec![kv64], GT::F32, 0.15),
        ("attn_v.weight", vec![h64, kv64], GT::Q8_0, 0.12),
        ("attn_v.bias", vec![kv64], GT::F32, 0.15),
        ("attn_output.weight", vec![q64, h64], GT::Q8_0, 0.12),
    ] {
        push_seeded_tensor(entries, rng, format!("blk.{l}.{suffix}"), dims, gt, scale)?;
    }

    let o_bias_vals = gen_f32(rng, HIDDEN_DIM, 0.35);
    if opts.include_o_bias {
        entries.push((
            format!("blk.{l}.attn_output.bias"),
            vec![h64],
            GT::F32,
            encode_f32(&o_bias_vals),
        ));
    }
    let mut sink_vals = Vec::with_capacity(NUM_HEADS);
    for (h, &v) in SINK_TEMPLATE.iter().enumerate() {
        let h_f = f32::from(
            u16::try_from(h).map_err(|err| Error::InvalidShape(format!("head overflow: {err}")))?,
        );
        sink_vals.push(v + l_f * 0.25 - h_f * 0.1);
    }
    if opts.include_sinks {
        entries.push((
            format!("blk.{l}.attn_sinks.weight"),
            vec![heads64],
            GT::F32,
            encode_f32(&sink_vals),
        ));
    }

    push_seeded_tensor(
        entries,
        rng,
        format!("blk.{l}.ffn_gate_inp.weight"),
        vec![h64, e64],
        GT::F32,
        0.25,
    )?;
    let mut r_bias = gen_f32(rng, NUM_EXPERTS, 0.4);
    if opts.boost_router_expert3
        && let Some(last) = r_bias.last_mut()
    {
        *last += 20.0;
    }
    if opts.include_router_bias {
        entries.push((
            format!("blk.{l}.ffn_gate_inp.bias"),
            vec![e64],
            GT::F32,
            encode_f32(&r_bias),
        ));
    }
    for (suffix, dims) in [
        ("ffn_gate_exps.weight", vec![h64, inter64, e64]),
        ("ffn_up_exps.weight", vec![h64, inter64, e64]),
        ("ffn_down_exps.weight", vec![inter64, h64, e64]),
    ] {
        push_seeded_tensor(
            entries,
            rng,
            format!("blk.{l}.{suffix}"),
            dims,
            GT::Mxfp4,
            0.12,
        )?;
    }

    let gate_b = gen_f32(rng, INTER_DIM * NUM_EXPERTS, 0.3);
    let up_b = gen_f32(rng, INTER_DIM * NUM_EXPERTS, 0.3);
    let down_b = gen_f32(rng, HIDDEN_DIM * NUM_EXPERTS, 0.3);
    if opts.include_expert_biases {
        entries.push((
            format!("blk.{l}.ffn_gate_exps.bias"),
            vec![inter64, e64],
            GT::F32,
            encode_f32(&gate_b),
        ));
        entries.push((
            format!("blk.{l}.ffn_up_exps.bias"),
            vec![inter64, e64],
            GT::F32,
            encode_f32(&up_b),
        ));
        entries.push((
            format!("blk.{l}.ffn_down_exps.bias"),
            vec![h64, e64],
            GT::F32,
            encode_f32(&down_b),
        ));
    }
    Ok(())
}

fn build_synthetic_gpt_oss_gguf(opts: SyntheticGptOssOptions) -> Result<Arc<GgufMappedStore>> {
    let h64 = u64_dim(HIDDEN_DIM)?;
    let v64 = u64_dim(VOCAB_SIZE)?;

    let mut rng = RomuDuoJrRand::with_seed(SEED_GPT_OSS);
    let mut entries: Vec<TensorEntry> = Vec::new();
    push_seeded_tensor(
        &mut entries,
        &mut rng,
        "token_embd.weight".to_owned(),
        vec![h64, v64],
        GT::Q8_0,
        0.25,
    )?;
    push_seeded_tensor(
        &mut entries,
        &mut rng,
        "output_norm.weight".to_owned(),
        vec![h64],
        GT::F32,
        1.0,
    )?;
    push_seeded_tensor(
        &mut entries,
        &mut rng,
        "output.weight".to_owned(),
        vec![h64, v64],
        GT::Q8_0,
        0.25,
    )?;

    for l in 0..NUM_LAYERS {
        push_gpt_oss_layer_tensors(&mut entries, &mut rng, l, opts)?;
    }

    let meta = vec![
        ("general.architecture", MV::String("gpt-oss".to_owned())),
        ("gpt-oss.block_count", MV::U32(u32_dim(NUM_LAYERS)?)),
        ("gpt-oss.embedding_length", MV::U32(u32_dim(HIDDEN_DIM)?)),
        ("gpt-oss.context_length", MV::U32(131_072)),
        ("gpt-oss.vocab_size", MV::U32(u32_dim(VOCAB_SIZE)?)),
        ("gpt-oss.feed_forward_length", MV::U32(u32_dim(INTER_DIM)?)),
        ("gpt-oss.attention.head_count", MV::U32(u32_dim(NUM_HEADS)?)),
        (
            "gpt-oss.attention.head_count_kv",
            MV::U32(u32_dim(NUM_KV_HEADS)?),
        ),
        ("gpt-oss.attention.key_length", MV::U32(u32_dim(HEAD_DIM)?)),
        (
            "gpt-oss.attention.value_length",
            MV::U32(u32_dim(HEAD_DIM)?),
        ),
        ("gpt-oss.attention.sliding_window", MV::U32(SWA_WINDOW)),
        ("gpt-oss.rope.freq_base", MV::F32(150_000.0)),
        ("gpt-oss.rope.scaling.type", MV::String("yarn".to_owned())),
        ("gpt-oss.rope.scaling.factor", MV::F32(YARN_FACTOR)),
        (
            "gpt-oss.rope.scaling.original_context_length",
            MV::U32(u32_dim(YARN_ORIG_CTX)?),
        ),
        ("gpt-oss.expert_count", MV::U32(u32_dim(NUM_EXPERTS)?)),
        ("gpt-oss.expert_used_count", MV::U32(u32_dim(TOP_K)?)),
        (
            "gpt-oss.expert_feed_forward_length",
            MV::U32(u32_dim(INTER_DIM)?),
        ),
    ];

    let refs: Vec<_> = entries
        .iter()
        .map(|(n, d, g, b)| (n.as_str(), d.as_slice(), *g, b.as_slice()))
        .collect();
    let bytes = build_gguf_v3_bytes(&meta, &refs, GGUF_DEFAULT_ALIGNMENT)?;
    Ok(Arc::new(GgufMappedStore::from_vec(bytes)?))
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "slice length mismatch in max_abs_diff");
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn argmax_token(logits: &[f32]) -> Result<u32> {
    sample_greedy(logits)
}

fn build_dummy_tokenizer() -> Arc<dyn Tokenizer> {
    Arc::new(BpeTokenizer::dummy())
}

fn acquire_vulkan_device() -> Option<Arc<dyn ComputeDevice>> {
    static DEV: OnceLock<Option<Arc<dyn ComputeDevice>>> = OnceLock::new();
    DEV.get_or_init(|| match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => {
            let dev: Arc<dyn ComputeDevice> = Arc::new(ctx);
            Some(dev)
        }
        Err(err) => {
            tracing::warn!(%err, "Vulkan unavailable for test_l203_gpt_oss_parity");
            None
        }
    })
    .as_ref()
    .map(Arc::clone)
}

fn run_cpu_reference(model: &Model, prompt: &[u32], decode_steps: usize) -> Result<RunLogits> {
    let mut state = model.create_state();
    let mut prefill_logits = vec![0.0_f32; model.config.vocab_size];
    model.forward(prompt, &mut state, &mut prefill_logits)?;
    let mut next_tok = argmax_token(&prefill_logits)?;
    let mut steps = Vec::with_capacity(decode_steps);
    for _ in 0..decode_steps {
        let mut step_logits = vec![0.0_f32; model.config.vocab_size];
        model.forward(&[next_tok], &mut state, &mut step_logits)?;
        next_tok = argmax_token(&step_logits)?;
        steps.push((next_tok, step_logits));
    }
    Ok((prefill_logits, steps))
}

fn run_gpu_prefill_and_decode(
    model: &Model,
    state: &mut SessionState,
    prompt: &[u32],
    decode_steps: usize,
    expect_replay_hit: bool,
) -> Result<RunLogits> {
    let mut prefill_logits = vec![0.0_f32; model.config.vocab_size];
    state.set_sampling_options(SamplingOptions::greedy());
    prefill(model, prompt, state, None, &mut prefill_logits)?;
    let mut next_tok = argmax_token(&prefill_logits)?;
    let mut steps = Vec::with_capacity(decode_steps);
    let mut replay_hit_seen = false;
    for step_idx in 0..decode_steps {
        let mut step_logits = vec![0.0_f32; model.config.vocab_size];
        state.set_cpu_logits_required(true);
        decode_step(model, next_tok, state, &mut step_logits)?;
        if step_idx >= 1 && dispatches_recorded_last_step() == 0 {
            replay_hit_seen = true;
        }
        next_tok = argmax_token(&step_logits)?;
        steps.push((next_tok, step_logits));
    }
    if expect_replay_hit && decode_steps >= 2 {
        assert!(
            replay_hit_seen,
            "expected DecodeReplayCache hit (dispatches_recorded_last_step() == 0) on gpt-oss decode"
        );
    }
    Ok((prefill_logits, steps))
}

#[test]
fn test_gpt_oss_oai_swiglu_exact_math_and_nan_preservation() -> Result<()> {
    let alpha = GPT_OSS_SWIGLU_ALPHA;
    let limit = GPT_OSS_SWIGLU_LIMIT;
    let gates = [0.0_f32, 2.0, 25.0, -3.0, -500.0, f32::NAN, 1.5];
    let ups = [0.0_f32, 3.0, 25.0, -25.0, 4.0, 1.0, f32::NAN];
    let mut out = vec![0.0_f32; gates.len()];
    oai_swiglu_cpu(&gates, &ups, alpha, limit, &mut out)?;

    // gate = 0 -> 0 * sigmoid(0) * (0 + 1) = 0
    assert!((out[0] - 0.0).abs() < 1e-6);
    // gate = 2, up = 3 -> 2 / (1 + exp(-3.404)) * 4
    let expected_1 = (2.0_f32 / (1.0_f32 + (-alpha * 2.0_f32).exp())) * 4.0_f32;
    assert!((out[1] - expected_1).abs() < 1e-6);
    // gate = 25 clamped to +7, up = 25 clamped to +7 -> 7 * sigmoid(1.702*7) * 8
    let expected_2 = (limit / (1.0_f32 + (-alpha * limit).exp())) * (limit + 1.0_f32);
    assert!((out[2] - expected_2).abs() < 1e-5);
    // gate = -3 (NOT clamped below -7), up = -25 clamped to -7 -> (-3*sigmoid(-5.106)) * (-6)
    let expected_3 = (-3.0_f32 / (1.0_f32 + (alpha * 3.0_f32).exp())) * (-limit + 1.0_f32);
    assert!((out[3] - expected_3).abs() < 1e-6);
    // Large negative gate must saturate cleanly to 0.0 (not NaN/Inf)
    assert!(out[4].is_finite() && out[4].abs() < 1e-6);
    // NaN preservation on either gate or up
    assert!(out[5].is_nan());
    assert!(out[6].is_nan());
    assert!(oai_swiglu_scalar(f32::NAN, 1.0, alpha, limit).is_nan());
    Ok(())
}

#[test]
fn test_gpt_oss_spec_norms_yarn_and_cpu_mutation_proofs() -> Result<()> {
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let full_store = build_synthetic_gpt_oss_gguf(SyntheticGptOssOptions::default())?;
    let model = load_model_from_gguf_store(Arc::clone(&cpu_dev), &full_store, None, None)?;

    // 1. Spec & architecture invariants
    assert_eq!(model.spec().quant, QuantScheme::Mxfp4);
    assert!(matches!(
        model.spec().rope.scaling,
        RopeScaling::Yarn {
            factor,
            original_max_position_embeddings: YARN_ORIG_CTX,
            truncate: false,
            ..
        } if (factor - f64::from(YARN_FACTOR)).abs() < 1e-6
    ));
    let [cfg0, cfg1] = model.spec().attn_cfgs.as_slice() else {
        return Err(Error::Config("expected 2 attn_cfgs for gpt-oss".to_owned()));
    };
    assert!(matches!(
        cfg0,
        AttentionSpec::Gqa(g) if g.sliding_window == Some(WindowSize::new(SWA_WINDOW as usize))
    ));
    assert!(matches!(
        cfg1,
        AttentionSpec::Gqa(g) if g.sliding_window.is_none()
    ));

    let layer0 = model
        .layers
        .first()
        .ok_or_else(|| Error::Config("missing layer 0".to_owned()))?;
    assert!(
        layer0.post_self_attn_layernorm.is_none(),
        "gpt-oss post_attention_norm.weight must NOT be wired as a Gemma sandwich norm"
    );
    let AttentionModule::Gqa(ref gqa0) = layer0.attention else {
        return Err(Error::Config("expected GQA on layer 0".to_owned()));
    };
    assert_eq!(gqa0.sliding_window, SWA_WINDOW as usize);
    assert!(gqa0.q_bias.is_some() && gqa0.k_bias.is_some() && gqa0.v_bias.is_some());
    assert!(gqa0.o_bias.is_some());
    assert_eq!(gqa0.attn_sinks.as_ref().map(Vec::len), Some(NUM_HEADS));

    let MlpModule::Moe(ref moe0) = layer0.mlp else {
        return Err(Error::Config("expected MoE on layer 0".to_owned()));
    };
    assert!(moe0.is_softmax_routing);
    assert_eq!(moe0.router_bias.as_ref().map(Vec::len), Some(NUM_EXPERTS));
    assert!(moe0.expert_bias.iter().all(|&v| v == 0.0));
    assert!(moe0.has_expert_biases());
    assert!(moe0.is_mxfp4_experts());
    assert_eq!(
        moe0.effective_swiglu_variant(),
        SwigluVariant::OaiSwiglu {
            alpha: GPT_OSS_SWIGLU_ALPHA,
            limit: GPT_OSS_SWIGLU_LIMIT,
        }
    );

    // 2. Single-token vs batched CPU forward parity
    let (batch_logits, _) = run_cpu_reference(&model, &PROMPT_TOKENS, 0)?;
    let mut seq_state = model.create_state();
    let mut seq_logits = vec![0.0_f32; VOCAB_SIZE];
    for &tok in &PROMPT_TOKENS {
        model.forward(&[tok], &mut seq_state, &mut seq_logits)?;
    }
    let batch_vs_seq = max_abs_diff(&batch_logits, &seq_logits);
    assert!(
        batch_vs_seq < CPU_BATCH_PARITY_TOL,
        "CPU batched vs per-token forward mismatch: {batch_vs_seq}"
    );

    // 3. CPU pos=0 single-token mutation proof for attn_sinks
    let mut base_pos0_state = model.create_state();
    let mut base_pos0_logits = vec![0.0_f32; VOCAB_SIZE];
    model.forward(
        &[PROMPT_TOKENS[0]],
        &mut base_pos0_state,
        &mut base_pos0_logits,
    )?;

    let no_sink_store = build_synthetic_gpt_oss_gguf(SyntheticGptOssOptions {
        include_sinks: false,
        ..SyntheticGptOssOptions::default()
    })?;
    let no_sink_model =
        load_model_from_gguf_store(Arc::clone(&cpu_dev), &no_sink_store, None, None)?;
    let mut ns_pos0_state = no_sink_model.create_state();
    let mut ns_pos0_logits = vec![0.0_f32; VOCAB_SIZE];
    no_sink_model.forward(&[PROMPT_TOKENS[0]], &mut ns_pos0_state, &mut ns_pos0_logits)?;
    let sink_pos0_delta = max_abs_diff(&base_pos0_logits, &ns_pos0_logits);
    assert!(
        sink_pos0_delta > MUTATION_MIN_DELTA,
        "omitting attn_sinks must change pos=0 logits materially (delta={sink_pos0_delta})"
    );

    // 4. Mutation proofs for o_bias, router_bias (selection + weights), and expert biases
    let mutations = [
        (
            "o_bias",
            SyntheticGptOssOptions {
                include_o_bias: false,
                ..SyntheticGptOssOptions::default()
            },
        ),
        (
            "router_bias_boost",
            SyntheticGptOssOptions {
                boost_router_expert3: true,
                ..SyntheticGptOssOptions::default()
            },
        ),
        (
            "expert_biases",
            SyntheticGptOssOptions {
                include_expert_biases: false,
                ..SyntheticGptOssOptions::default()
            },
        ),
    ];
    for (label, mut_opts) in mutations {
        let m_store = build_synthetic_gpt_oss_gguf(mut_opts)?;
        let m_model = load_model_from_gguf_store(Arc::clone(&cpu_dev), &m_store, None, None)?;
        let (m_logits, _) = run_cpu_reference(&m_model, &PROMPT_TOKENS, 0)?;
        let delta = max_abs_diff(&batch_logits, &m_logits);
        assert!(
            delta > MUTATION_MIN_DELTA,
            "mutation '{label}' failed to alter logits (delta={delta})"
        );
    }

    // 5. CPU GqaKvPrecision::{Bf16, WhtKv4} with attn_sinks stay finite and match F32 on attention
    {
        let mut p_state = model.create_state();
        p_state.set_kv_precision(KvPrecision::Bf16);
        let mut p_logits = vec![0.0_f32; VOCAB_SIZE];
        model.forward(&PROMPT_TOKENS, &mut p_state, &mut p_logits)?;
        assert!(p_logits.iter().all(|v| v.is_finite()));
        let diff = max_abs_diff(&batch_logits, &p_logits);
        assert!(
            diff < BF16_VS_F32_LOGIT_TOL,
            "CPU KV precision Bf16 with attn_sinks diverged from F32 (diff={diff}, tol={BF16_VS_F32_LOGIT_TOL})"
        );
    }
    // Check WhtKv4 directly on layer-0 GQA attention (isolated from MoE top-k boundary flips).
    {
        let x_in = vec![0.25_f32; HIDDEN_DIM];
        let mut f32_cache = flm_model::modules::gqa::GqaKvCache::new(NUM_KV_HEADS, HEAD_DIM);
        let mut wht_cache = flm_model::modules::gqa::GqaKvCache::with_precision(
            NUM_KV_HEADS,
            HEAD_DIM,
            GqaKvPrecision::WhtKv4,
        );
        let (mut out_f32, mut out_wht) = (vec![0.0_f32; HIDDEN_DIM], vec![0.0_f32; HIDDEN_DIM]);
        for pos in 0..4 {
            gqa0.try_forward(&x_in, pos, &mut f32_cache, &mut out_f32)?;
            gqa0.try_forward(&x_in, pos, &mut wht_cache, &mut out_wht)?;
        }
        let attn_wht_diff = max_abs_diff(&out_f32, &out_wht);
        assert!(
            attn_wht_diff < WHT_KV4_ATTN_TOL,
            "Layer-0 GQA WhtKv4 with attn_sinks diverged from F32 (diff={attn_wht_diff})"
        );
    }
    Ok(())
}

fn verify_two_shard_pipeline_parity(
    vk_dev: &Arc<dyn ComputeDevice>,
    store: &Arc<GgufMappedStore>,
    gpu_model: &Arc<Model>,
    cpu_prefill: &[f32],
) -> Result<()> {
    let shard0_model = Arc::new(load_model_from_gguf_store_with_mask(
        Arc::clone(vk_dev),
        store,
        None,
        None,
        ActiveLayerMask::Range {
            start: 0,
            end: 1,
            include_embed: true,
            include_head: false,
            include_mtp: false,
        },
    )?);
    let shard1_model = Arc::new(load_model_from_gguf_store_with_mask(
        Arc::clone(vk_dev),
        store,
        None,
        None,
        ActiveLayerMask::Range {
            start: 1,
            end: 2,
            include_embed: false,
            include_head: true,
            include_mtp: false,
        },
    )?);
    let r0 = LayerRange {
        start: 0,
        end: 1,
        device: 0,
    };
    let r1 = LayerRange {
        start: 1,
        end: 2,
        device: 1,
    };
    let mut policy = Engine::new(
        Arc::clone(gpu_model),
        build_dummy_tokenizer(),
        GenerationConfig::default(),
    )?
    .policy;
    policy.quant.kv = KvPrecision::F32;
    let e0: Arc<dyn LayerRangeExecutor> = Arc::new(LocalLayerRangeExecutor::new(
        shard0_model,
        r0,
        policy.clone(),
    )?);
    let e1: Arc<dyn LayerRangeExecutor> =
        Arc::new(LocalLayerRangeExecutor::new(shard1_model, r1, policy)?);
    let plan = DevicePlacementPlan {
        split_mode: SplitMode::Layer,
        ranges: vec![r0, r1],
        embed_device: 0,
        head_device: 0,
    };
    let mut pipeline = LayerRangePipeline::new(Arc::clone(gpu_model), plan, vec![e0, e1])?;
    let mut pipe_prefill = vec![0.0_f32; VOCAB_SIZE];
    pipeline.forward(&PROMPT_TOKENS, &mut pipe_prefill)?;
    let pipe_diff = max_abs_diff(cpu_prefill, &pipe_prefill);
    assert!(
        pipe_diff < GPU_LOGIT_PARITY_TOL,
        "2-shard LayerRangePipeline prefill diff {pipe_diff} >= {GPU_LOGIT_PARITY_TOL}"
    );
    assert_eq!(argmax_token(cpu_prefill)?, argmax_token(&pipe_prefill)?);
    Ok(())
}

#[test]
fn test_gpt_oss_gpu_all_resident_streamed_moe_replay_kv_precisions_and_shards() -> Result<()> {
    let Some(vk_dev) = acquire_vulkan_device() else {
        return Ok(());
    };
    let _gpu_guard = serial_guard();
    let prev_replay = DecodeReplayCache::is_enabled();
    DecodeReplayCache::set_enabled(true);
    reset_decode_replay_cache();

    let store = build_synthetic_gpt_oss_gguf(SyntheticGptOssOptions::default())?;

    // 1. AllResident Vulkan GPU prefill + 4-step decode (activates DecodeReplayCache)
    let gpu_model_raw = load_model_from_gguf_store(Arc::clone(&vk_dev), &store, None, None)?;
    let gw = gpu_model_raw.ensure_graph_weights()?;
    let lw0 = gw.layer(LayerIdx::new(0))?;
    let AttentionWeights::Gqa(ref gw_gqa0) = lw0.attention else {
        return Err(Error::Config(
            "expected GPU GqaWeights on layer 0".to_owned(),
        ));
    };
    assert!(gw_gqa0.attn_sinks.is_some());
    assert!(gw_gqa0.o_bias.is_some());
    let MlpWeights::Moe(ref gw_moe0) = lw0.mlp else {
        return Err(Error::Config(
            "expected GPU MoeWeights on layer 0".to_owned(),
        ));
    };
    assert_eq!(gw_moe0.experts_gate.scheme, QuantSchemeTag::Mxfp4);
    assert_eq!(
        gw_moe0.experts_gate.device_bytes(),
        EXPECTED_MXFP4_STACK_BYTES
    );
    assert!(gw_moe0.router_bias.is_some());
    assert!(gw_moe0.experts_gate_bias.is_some());
    assert!(gw_moe0.experts_up_bias.is_some());
    assert!(gw_moe0.experts_down_bias.is_some());

    let gpu_model = Arc::new(gpu_model_raw);
    let (cpu_prefill, cpu_steps) = run_cpu_reference(&gpu_model, &PROMPT_TOKENS, DECODE_STEPS)?;
    let mut gpu_state = SessionState::for_model(&gpu_model);
    let (gpu_prefill, gpu_steps) = run_gpu_prefill_and_decode(
        &gpu_model,
        &mut gpu_state,
        &PROMPT_TOKENS,
        DECODE_STEPS,
        true,
    )?;
    let prefill_diff = max_abs_diff(&cpu_prefill, &gpu_prefill);
    assert!(
        prefill_diff < GPU_LOGIT_PARITY_TOL,
        "GPU AllResident prefill logit diff {prefill_diff} >= {GPU_LOGIT_PARITY_TOL}"
    );
    assert_eq!(argmax_token(&cpu_prefill)?, argmax_token(&gpu_prefill)?);
    for (step_idx, ((cpu_tok, cpu_l), (gpu_tok, gpu_l))) in
        cpu_steps.iter().zip(gpu_steps.iter()).enumerate()
    {
        let diff = max_abs_diff(cpu_l, gpu_l);
        assert!(
            diff < GPU_LOGIT_PARITY_TOL,
            "GPU AllResident decode step {step_idx} logit diff {diff} >= {GPU_LOGIT_PARITY_TOL}"
        );
        assert_eq!(
            cpu_tok, gpu_tok,
            "GPU AllResident decode step {step_idx} argmax mismatch"
        );
    }

    // 2. GPU KV precisions (Bf16 and WhtKv4) with attn_sinks vs matching-precision CPU reference
    for (prec, gqa_prec, tol) in [
        (
            KvPrecision::Bf16,
            GqaKvPrecision::Bf16,
            GPU_LOGIT_PARITY_TOL,
        ),
        (
            KvPrecision::WhtKv4,
            GqaKvPrecision::WhtKv4,
            GPU_WHT_CPU_PARITY_TOL,
        ),
    ] {
        let mut cpu_p_state = gpu_model.create_state();
        cpu_p_state.set_kv_precision(prec);
        let mut cpu_p_prefill = vec![0.0_f32; VOCAB_SIZE];
        gpu_model.forward(&PROMPT_TOKENS, &mut cpu_p_state, &mut cpu_p_prefill)?;
        let mut cpu_p_tok = argmax_token(&cpu_p_prefill)?;
        let mut cpu_p_steps = Vec::with_capacity(2);
        for _ in 0..2 {
            let mut sl = vec![0.0_f32; VOCAB_SIZE];
            gpu_model.forward(&[cpu_p_tok], &mut cpu_p_state, &mut sl)?;
            cpu_p_tok = argmax_token(&sl)?;
            cpu_p_steps.push((cpu_p_tok, sl));
        }

        let mut p_state = SessionState::for_model(&gpu_model);
        p_state.set_kv_precision(prec);
        assert!(p_state.model_state.layers.iter().all(|ls| match ls {
            flm_model::model::LayerState::Gqa(gc) => gc.gqa_precision() == gqa_prec,
            _ => true,
        }));
        let (p_prefill, p_steps) =
            run_gpu_prefill_and_decode(&gpu_model, &mut p_state, &PROMPT_TOKENS, 2, true)?;
        assert!(p_prefill.iter().all(|v| v.is_finite()));
        let pdiff = max_abs_diff(&cpu_p_prefill, &p_prefill);
        assert!(
            pdiff < tol,
            "GPU vs CPU KV precision {prec:?} with attn_sinks prefill diff {pdiff} >= {tol}"
        );
        for (idx, ((_, cl), (_, pl))) in cpu_p_steps.iter().zip(p_steps.iter()).enumerate() {
            assert!(pl.iter().all(|v| v.is_finite()));
            let d = max_abs_diff(cl, pl);
            assert!(
                d < tol,
                "GPU vs CPU KV precision {prec:?} decode step {idx} diff {d} >= {tol}"
            );
        }
    }

    // 3. StreamedMoe SlotPool (4 slots for 8 total experts across 2 layers -> live eviction & paging)
    let stream_model = Arc::new(load_model_from_gguf_store(
        Arc::clone(&vk_dev),
        &store,
        None,
        None,
    )?);
    let mut stream_opts = StreamOptions {
        mode: StreamMode::Verify,
        prefetch_depth: 1,
        io_threads: 2,
        prefill_whole_layer: false,
        ..StreamOptions::default()
    };
    stream_opts.set_explicit_slots(BOUNDED_STREAM_SLOTS);
    let engine = Engine::with_stream_options(
        Arc::clone(&stream_model),
        build_dummy_tokenizer(),
        GenerationConfig::default(),
        stream_opts,
    )?;
    let mut stream_state = engine.create_session()?;
    stream_state.set_kv_precision(KvPrecision::F32);
    assert!(
        stream_state.slot_pool.is_some(),
        "StreamedMoe must attach a bounded SlotPool for MXFP4 gpt-oss"
    );
    let gds = GpuDecodeState::new(&stream_model)?;
    assert!(
        gds.expert_bundle.is_some(),
        "GpuDecodeState::resolve_expert_bundle_layout must resolve MXFP4 ExpertBundleLayout"
    );
    let (s_prefill, s_steps) = run_gpu_prefill_and_decode(
        &stream_model,
        &mut stream_state,
        &PROMPT_TOKENS,
        DECODE_STEPS,
        false,
    )?;
    let s_prefill_diff = max_abs_diff(&cpu_prefill, &s_prefill);
    assert!(
        s_prefill_diff < GPU_LOGIT_PARITY_TOL,
        "StreamedMoe prefill logit diff {s_prefill_diff} >= {GPU_LOGIT_PARITY_TOL}"
    );
    assert_eq!(argmax_token(&cpu_prefill)?, argmax_token(&s_prefill)?);
    for (step_idx, ((cpu_tok, cpu_l), (s_tok, s_l))) in
        cpu_steps.iter().zip(s_steps.iter()).enumerate()
    {
        let diff = max_abs_diff(cpu_l, s_l);
        assert!(
            diff < GPU_LOGIT_PARITY_TOL,
            "StreamedMoe decode step {step_idx} logit diff {diff} >= {GPU_LOGIT_PARITY_TOL}"
        );
        assert_eq!(
            cpu_tok, s_tok,
            "StreamedMoe decode step {step_idx} argmax mismatch"
        );
    }

    // 4. Multi-shard LayerRangePipeline ([0..1) + [1..2)) GPU parity
    verify_two_shard_pipeline_parity(&vk_dev, &store, &gpu_model, &cpu_prefill)?;
    DecodeReplayCache::set_enabled(prev_replay);
    Ok(())
}

#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
#[test]
fn test_gpt_oss_wgpu_all_resident_streamed_and_replay_parity() -> Result<()> {
    let _gpu_guard = serial_guard();
    let wgpu_dev: Arc<dyn ComputeDevice> = match gpu_compute::wgpu::WgpuDevice::new() {
        Ok(dev) => Arc::new(dev),
        Err(err) => {
            tracing::warn!(%err, "wgpu unavailable for test_gpt_oss_wgpu_all_resident_streamed_and_replay_parity");
            return Ok(());
        }
    };
    let prev_replay = DecodeReplayCache::is_enabled();
    DecodeReplayCache::set_enabled(true);
    reset_decode_replay_cache();

    let store = build_synthetic_gpt_oss_gguf(SyntheticGptOssOptions::default())?;
    let wgpu_model = Arc::new(load_model_from_gguf_store(
        Arc::clone(&wgpu_dev),
        &store,
        None,
        None,
    )?);
    let (cpu_prefill, cpu_steps) = run_cpu_reference(&wgpu_model, &PROMPT_TOKENS, DECODE_STEPS)?;
    let mut state = SessionState::for_model(&wgpu_model);
    let (w_prefill, w_steps) =
        run_gpu_prefill_and_decode(&wgpu_model, &mut state, &PROMPT_TOKENS, DECODE_STEPS, true)?;
    let p_diff = max_abs_diff(&cpu_prefill, &w_prefill);
    assert!(
        p_diff < GPU_LOGIT_PARITY_TOL,
        "wgpu AllResident prefill diff {p_diff} >= {GPU_LOGIT_PARITY_TOL}"
    );
    assert_eq!(argmax_token(&cpu_prefill)?, argmax_token(&w_prefill)?);
    for (idx, ((ct, cl), (wt, wl))) in cpu_steps.iter().zip(w_steps.iter()).enumerate() {
        let d = max_abs_diff(cl, wl);
        assert!(
            d < GPU_LOGIT_PARITY_TOL,
            "wgpu AllResident decode step {idx} diff {d} >= {GPU_LOGIT_PARITY_TOL}"
        );
        assert_eq!(ct, wt, "wgpu AllResident decode step {idx} argmax mismatch");
    }

    // StreamedMoe SlotPool on wgpu
    let stream_model = Arc::new(load_model_from_gguf_store(wgpu_dev, &store, None, None)?);
    let mut stream_opts = StreamOptions {
        mode: StreamMode::Verify,
        prefetch_depth: 1,
        io_threads: 2,
        prefill_whole_layer: false,
        ..StreamOptions::default()
    };
    stream_opts.set_explicit_slots(BOUNDED_STREAM_SLOTS);
    let engine = Engine::with_stream_options(
        Arc::clone(&stream_model),
        build_dummy_tokenizer(),
        GenerationConfig::default(),
        stream_opts,
    )?;
    let mut stream_state = engine.create_session()?;
    stream_state.set_kv_precision(KvPrecision::F32);
    assert!(stream_state.slot_pool.is_some());
    let (sp_prefill, sp_steps) = run_gpu_prefill_and_decode(
        &stream_model,
        &mut stream_state,
        &PROMPT_TOKENS,
        DECODE_STEPS,
        false,
    )?;
    let sp_diff = max_abs_diff(&cpu_prefill, &sp_prefill);
    assert!(
        sp_diff < GPU_LOGIT_PARITY_TOL,
        "wgpu StreamedMoe prefill diff {sp_diff} >= {GPU_LOGIT_PARITY_TOL}"
    );
    for (idx, ((ct, cl), (st, sl))) in cpu_steps.iter().zip(sp_steps.iter()).enumerate() {
        let d = max_abs_diff(cl, sl);
        assert!(
            d < GPU_LOGIT_PARITY_TOL,
            "wgpu StreamedMoe decode step {idx} diff {d} >= {GPU_LOGIT_PARITY_TOL}"
        );
        assert_eq!(ct, st, "wgpu StreamedMoe decode step {idx} argmax mismatch");
    }
    DecodeReplayCache::set_enabled(prev_replay);
    Ok(())
}

#[ignore = "loads 11 GB real models/gpt-oss-20b-q4km/gpt-oss-20b-Q4_K_M.gguf checkpoint on disk"]
#[test]
fn test_real_gpt_oss_20b_coherent_cpu_vulkan_and_streamed_moe() -> Result<()> {
    const REAL_GGUF_REL: &str = "models/gpt-oss-20b-q4km/gpt-oss-20b-Q4_K_M.gguf";
    const EXPECTED_MXFP4_BUNDLE_BYTES: usize = 13_219_200;
    const REAL_STREAM_SLOTS: usize = 96;
    const GEN_TOKENS: usize = 16;
    const PROMPT_TEXT: &str = "The capital of France is";

    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = match manifest_dir.parent().and_then(Path::parent) {
        Some(root) => root,
        None => manifest_dir,
    };
    let gguf_path = workspace_root.join(REAL_GGUF_REL);
    assert!(
        gguf_path.is_file(),
        "real checkpoint missing at {}",
        gguf_path.display()
    );

    let tok: Arc<dyn Tokenizer> = Arc::new(
        BpeTokenizer::from_gguf_file(&gguf_path)
            .map_err(|err| Error::Config(format!("load gpt-oss tokenizer failed: {err}")))?,
    );
    let prompt_ids = tok
        .encode(PROMPT_TEXT, false)
        .map_err(|err| Error::Config(format!("encode failed: {err}")))?;
    assert!(!prompt_ids.is_empty(), "prompt encoding must be non-empty");
    eprintln!("REAL gpt-oss-20b prompt={PROMPT_TEXT:?} -> tokens={prompt_ids:?}");

    let _gpu_guard = serial_guard();
    let vk_dev = acquire_vulkan_device().ok_or_else(|| {
        Error::Compute("Vulkan GPU required for real gpt-oss-20b test".to_owned())
    })?;
    let model = Arc::new(load_model_from_gguf_file(
        Arc::clone(&vk_dev),
        &gguf_path,
        None,
    )?);

    assert_eq!(model.spec().quant, QuantScheme::Mxfp4);
    assert_eq!(model.expert_bundle_bytes(), EXPECTED_MXFP4_BUNDLE_BYTES);
    let l0 = model
        .layers
        .first()
        .ok_or_else(|| Error::Config("missing layer 0".to_owned()))?;
    assert!(l0.post_self_attn_layernorm.is_none());
    let AttentionModule::Gqa(ref gqa0) = l0.attention else {
        return Err(Error::Config("expected GQA on layer 0".to_owned()));
    };
    assert_eq!(gqa0.sliding_window, 128);
    assert_eq!(gqa0.attn_sinks.as_ref().map(Vec::len), Some(64));
    assert_eq!(gqa0.o_bias.as_ref().map(Vec::len), Some(2880));
    let MlpModule::Moe(ref moe0) = l0.mlp else {
        return Err(Error::Config("expected MoE on layer 0".to_owned()));
    };
    assert!(moe0.is_softmax_routing);
    assert_eq!(moe0.router_bias.as_ref().map(Vec::len), Some(32));
    assert!(moe0.has_expert_biases());
    assert!(moe0.is_mxfp4_experts());
    assert_eq!(
        moe0.effective_swiglu_variant(),
        SwigluVariant::OaiSwiglu {
            alpha: GPT_OSS_SWIGLU_ALPHA,
            limit: GPT_OSS_SWIGLU_LIMIT,
        }
    );

    // 1. CPU reference prefill logits on the real 20B checkpoint
    let mut cpu_state = model.create_state();
    let mut cpu_logits = vec![0.0_f32; model.config.vocab_size];
    model.forward(&prompt_ids, &mut cpu_state, &mut cpu_logits)?;
    assert!(cpu_logits.iter().all(|v| v.is_finite()));
    let cpu_next = argmax_token(&cpu_logits)?;
    let cpu_next_str = tok
        .decode(&[cpu_next], false)
        .map_err(|err| Error::Config(format!("decode failed: {err}")))?;
    eprintln!("REAL gpt-oss-20b CPU next_tok={cpu_next} ({cpu_next_str:?})");

    // 2. Vulkan GPU StreamedMoe (96 slots ~= 1.2 GiB slot pool, fits comfortably in 4 GiB VRAM)
    let mut stream_opts = StreamOptions {
        mode: StreamMode::Verify,
        prefetch_depth: 1,
        io_threads: 4,
        prefill_whole_layer: false,
        ..StreamOptions::default()
    };
    stream_opts.set_explicit_slots(REAL_STREAM_SLOTS);
    let engine = Engine::with_stream_options(
        Arc::clone(&model),
        Arc::clone(&tok),
        GenerationConfig::default(),
        stream_opts,
    )?;
    let mut gpu_state = engine.create_session()?;
    gpu_state.set_kv_precision(KvPrecision::F32);
    gpu_state.set_sampling_options(SamplingOptions::greedy());
    assert!(
        gpu_state.slot_pool.is_some(),
        "real gpt-oss-20b StreamedMoe must attach SlotPool"
    );

    let mut gpu_logits = vec![0.0_f32; model.config.vocab_size];
    prefill(&model, &prompt_ids, &mut gpu_state, None, &mut gpu_logits)?;
    assert!(gpu_logits.iter().all(|v| v.is_finite()));
    let prefill_diff = max_abs_diff(&cpu_logits, &gpu_logits);
    let gpu_next = argmax_token(&gpu_logits)?;
    let gpu_next_str = tok
        .decode(&[gpu_next], false)
        .map_err(|err| Error::Config(format!("decode failed: {err}")))?;
    eprintln!(
        "REAL gpt-oss-20b GPU StreamedMoe prefill_diff={prefill_diff:.6}, gpu_next={gpu_next} ({gpu_next_str:?})"
    );
    assert!(
        prefill_diff < 5e-2,
        "real gpt-oss-20b CPU vs GPU StreamedMoe prefill diff {prefill_diff} too high"
    );
    assert_eq!(
        cpu_next, gpu_next,
        "real gpt-oss-20b CPU vs GPU top-1 mismatch"
    );

    let mut generated = vec![gpu_next];
    let mut cur = gpu_next;
    for _ in 1..GEN_TOKENS {
        gpu_state.set_cpu_logits_required(true);
        decode_step(&model, cur, &mut gpu_state, &mut gpu_logits)?;
        assert!(gpu_logits.iter().all(|v| v.is_finite()));
        cur = argmax_token(&gpu_logits)?;
        generated.push(cur);
    }
    let text = tok
        .decode(&generated, false)
        .map_err(|err| Error::Config(format!("decode failed: {err}")))?;
    eprintln!("REAL gpt-oss-20b completion: {PROMPT_TEXT}{text}");
    assert!(
        text.contains("Paris"),
        "real gpt-oss-20b completion must be coherent and contain 'Paris', got: {text:?}"
    );
    Ok(())
}
