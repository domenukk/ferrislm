// verification-level: V5
//! Gate-R behavioral parity and host performance verification tests for `Track L207.A`:
//! 1. Gemma-4 sharded GPU (`L203.G`) `WhtKv4` (and `Q4_0`) single-submit multi-token (`M = 22`)
//!    prefill + single-submit `M = 1` decode (zero mid-step flushes & zero scratch reallocs) on
//!    both single-shard and 2-shard cross-shard donor KV topologies, plus W6400 timing printout
//!    comparing batched `WhtKv4` against the legacy sequential `M = 1` loop.
//! 2. Strata flat-CSR zero-allocation `MoeBatchScratch` speculative verify parity (`0-ULP` vs
//!    `forward_layer_range_batch`, tight tolerance vs sequential decode, rollback, and reset)
//!    across both `Q3kIq4Nl` and `Nvfp4` expert formats plus steady-state timing printout.

#![forbid(unsafe_code)]

use std::{sync::Arc, time::Instant};

use fast_rands::{Rand as _, RomuDuoJrRand};
use flm_common::{
    AttentionKind, CfgIdx, KvPrecision, LayerIdx, LayerPlan, MlpKind, Result,
    memory_budget::{MIB_BYTES, StrataDuChoice, StrataResidencyMode},
    policy::{DeviceProfile, MemoryArchitecture, MemoryConfig, MemoryPressure, MemoryProfile},
    spec::{FULL_ROTARY_FACTOR, RopeStyle},
};
use flm_engine::{
    ModelConfig, SessionState,
    device::{
        DevicePlacementPlan, DevicePreference, GpuLayerRangeResources, LayerRange,
        LayerRangeExecutor, LayerRangePipeline, LocalLayerRangeExecutor, RemoteLayerRangeRequest,
        SplitMode,
        layer_range::{Gemma4PleSlice, LayerRangeAuxiliaryState},
        select_compute_device,
    },
    speculative::tree_verifier::argmax_logits,
    stream_init::derive_policy_for_model,
};
use flm_model::{
    arch::ArchRegistry,
    model::{
        AttentionModule, DecoderLayer, Gemma4LayerExt, Gemma4ModelExt, Gemma4PerLayerInput,
        MlpModule, Model,
    },
    modules::{
        DenseMlp, GqaAttention, GqaConfig, GqaProjections, QuantLinear, RepackedTiles, RmsNorm,
    },
    strata::{
        StrataExpertFormat, StrataGpuPolicy, StrataModel, StrataModelOpenOptions,
        SyntheticStrataOptions, build_synthetic_strata_byte_sources,
    },
};
use flm_quant::{Estimator, quantize_affine8};
use flm_testkit::gpu;
use gpu_compute::ComputeDevice;

const NUM_LAYERS: usize = 4;
const PARITY_HIDDEN_DIM: usize = 64;
const PARITY_INTERMEDIATE_DIM: usize = 64;
const PARITY_PLE_DIM: usize = 64;
const BENCH_HIDDEN_DIM: usize = 512;
const BENCH_INTERMEDIATE_DIM: usize = 1024;
const BENCH_PLE_DIM: usize = 128;
const VOCAB_SIZE: usize = 64;
const QUANT_GROUP_SIZE: usize = 64;
const NUM_HEADS: usize = 4;
const NUM_KV_HEADS: usize = 1;
const SLIDING_HEAD_DIM: usize = 64;
const FULL_HEAD_DIM: usize = 128;
const SLIDING_WINDOW: usize = 16;
const MAX_POS_EMBEDDINGS: usize = 128;
const RMS_EPS: f32 = 1.0e-5;
const FINAL_SOFTCAP: f32 = 30.0;
const LAYER_SCALARS: [f32; NUM_LAYERS] = [0.95, 1.05, 0.90, 1.10];
const GPU_WHT_KV4_PARITY_TOL: f32 = 0.05;
/// Two-shard cross-shard donor KV (`range_state.rs`) currently unpacks `WhtKv4` to `f32` over the
/// wire and re-packs on the downstream shard, adding one extra 4-bit quantization pass (~0.06 vs
/// single-quant CPU while staying exact `~1e-5` vs sequential `M=1` two-shard `WhtKv4`).
const GPU_WHT_KV4_CROSS_SHARD_REPACK_TOL: f32 = 0.10;
const PREFILL_TOKENS_M22: [u32; 22] = [
    3, 17, 42, 9, 25, 61, 12, 7, 33, 50, 19, 4, 28, 55, 11, 38, 22, 6, 47, 14, 30, 58,
];
const DECODE_STEPS: usize = 3;
const STRATA_BENCH_WARMUP_ROUNDS: usize = 2;
const STRATA_BENCH_MEASURE_ROUNDS: usize = 12;
const STRATA_BENCH_MEASURE_ROUNDS_F64: f64 = 12.0;
const PREFILL_TOKENS_M22_COUNT_U64: u64 = 22;
const MIXED_A4_A8_BATCH_M: usize = 8;
const DECODE_STEPS_U64: u64 = 3;
const STRATA_SEQ_VS_BATCH_TOL: f32 = 1.0e-3;
const STRATA_TEST_TOTAL_MIB: u64 = 4_096;
const STRATA_TEST_AVAIL_MIB: u64 = 2_048;
const STRATA_TEST_CONTEXT_LEN: usize = 96;

#[derive(Clone, Copy)]
enum WeightMix {
    AllAffine8,
    MixedAffine4And8,
}

#[derive(Clone, Copy)]
struct Gemma4TestDims {
    hidden: usize,
    intermediate: usize,
    ple: usize,
    weights: WeightMix,
}

const PARITY_DIMS: Gemma4TestDims = Gemma4TestDims {
    hidden: PARITY_HIDDEN_DIM,
    intermediate: PARITY_INTERMEDIATE_DIM,
    ple: PARITY_PLE_DIM,
    weights: WeightMix::AllAffine8,
};

const PARITY_MIXED_DIMS: Gemma4TestDims = Gemma4TestDims {
    weights: WeightMix::MixedAffine4And8,
    ..PARITY_DIMS
};

const BENCH_DIMS: Gemma4TestDims = Gemma4TestDims {
    hidden: BENCH_HIDDEN_DIM,
    intermediate: BENCH_INTERMEDIATE_DIM,
    ple: BENCH_PLE_DIM,
    weights: WeightMix::AllAffine8,
};

fn try_gpu_context() -> Result<Option<Arc<dyn ComputeDevice>>> {
    let dev = match select_compute_device(DevicePreference::Vulkan) {
        Ok(dev) => dev,
        Err(vk_err) => match select_compute_device(DevicePreference::Wgpu) {
            Ok(dev) => dev,
            Err(wgpu_err) => {
                if gpu::require_gpu_env() {
                    return Err(flm_common::Error::Compute(format!(
                        "{} set but neither Vulkan ({vk_err}) nor Wgpu ({wgpu_err}) succeeded",
                        gpu::ENV_REQUIRE_GPU
                    )));
                }
                gpu::warn_no_gpu();
                return Ok(None);
            }
        },
    };
    if dev.as_any().is::<flm_ops::CpuDevice>() {
        if gpu::require_gpu_env() {
            return Err(flm_common::Error::Compute(
                "expected non-CPU GPU device".to_owned(),
            ));
        }
        return Ok(None);
    }
    Ok(Some(dev))
}

fn make_seeded_qlin_a4(out_f: usize, in_f: usize, seed: u64, scale_boost: f32) -> QuantLinear {
    let words_per_row = in_f.div_euclid(8);
    let groups_per_row = in_f.div_euclid(QUANT_GROUP_SIZE);
    let mut rng = RomuDuoJrRand::with_seed(seed);
    let mut w_q = Vec::with_capacity(out_f.saturating_mul(words_per_row));
    for _ in 0..out_f.saturating_mul(words_per_row) {
        let [b0, b1, b2, b3, ..] = rng.next().to_le_bytes();
        w_q.push(u32::from_le_bytes([b0, b1, b2, b3]));
    }
    let [lo, hi, ..] = in_f.max(1).min(usize::from(u16::MAX)).to_le_bytes();
    let in_f_f32 = f32::from(u16::from_le_bytes([lo, hi]));
    let base_scale = (scale_boost / in_f_f32.sqrt()).max(1.0e-4);
    let mut scales = Vec::with_capacity(out_f.saturating_mul(groups_per_row));
    let mut biases = Vec::with_capacity(out_f.saturating_mul(groups_per_row));
    for _ in 0..out_f.saturating_mul(groups_per_row) {
        let [b0, ..] = rng.next().to_le_bytes();
        let u = f32::from(b0) / 255.0;
        let s = base_scale * (0.75 + 0.50 * u);
        scales.push(half::bf16::from_f32(s));
        biases.push(half::bf16::from_f32(-7.5 * s));
    }
    QuantLinear::new(in_f, out_f, QUANT_GROUP_SIZE, w_q, scales, biases)
}

fn make_seeded_qlin_a8(
    out_f: usize,
    in_f: usize,
    seed: u64,
    scale_boost: f32,
) -> Result<QuantLinear> {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    let [lo, hi, ..] = in_f.max(1).min(usize::from(u16::MAX)).to_le_bytes();
    let in_f_f32 = f32::from(u16::from_le_bytes([lo, hi]));
    let amp = (scale_boost / in_f_f32.sqrt()).max(1.0e-4);
    let total = out_f.saturating_mul(in_f);
    let mut weights = Vec::with_capacity(total);
    for _ in 0..total {
        let [b0, b1, ..] = rng.next().to_le_bytes();
        let u = (f32::from(u16::from_le_bytes([b0, b1])) / 65_535.0) * 2.0 - 1.0;
        weights.push(u * amp);
    }
    let mat = quantize_affine8(
        &weights,
        out_f,
        in_f,
        QUANT_GROUP_SIZE,
        Estimator::RoundToNearest,
    )?;
    Ok(QuantLinear::from_repacked_tiles(RepackedTiles::Affine8(
        mat,
    )))
}

fn make_seeded_norm(dim: usize, seed: u64) -> RmsNorm {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    let mut weight = Vec::with_capacity(dim);
    for _ in 0..dim {
        let [b0, b1, ..] = rng.next().to_le_bytes();
        let u = f32::from(u16::from_le_bytes([b0, b1])) / 65_535.0;
        weight.push(0.75 + u * 0.5);
    }
    RmsNorm::new(dim, RMS_EPS, weight)
}

fn make_seeded_proj(
    mix: WeightMix,
    a4_if_mixed: bool,
    (out_f, in_f): (usize, usize),
    seed: u64,
    scale_boost: f32,
) -> Result<QuantLinear> {
    if a4_if_mixed && matches!(mix, WeightMix::MixedAffine4And8) {
        return Ok(make_seeded_qlin_a4(out_f, in_f, seed, scale_boost));
    }
    make_seeded_qlin_a8(out_f, in_f, seed, scale_boost)
}

fn build_gemma4_layer(
    dims: Gemma4TestDims,
    layer_idx: usize,
    scalar: f32,
    plan: LayerPlan,
) -> Result<(DecoderLayer, Gemma4LayerExt)> {
    let Gemma4TestDims {
        hidden: hidden_dim,
        intermediate: intermediate_dim,
        ple: ple_dim,
        weights: mix,
    } = dims;
    let seed_base = 0x207A_1000_u64 + (layer_idx as u64) * 0x100;
    let is_full = layer_idx % 2 == 1;
    let head_dim = if is_full {
        FULL_HEAD_DIM
    } else {
        SLIDING_HEAD_DIM
    };
    let kv_shared_from = match layer_idx {
        2 => Some(0),
        3 => Some(1),
        _ => None,
    };
    let (k_proj, v_proj, k_norm) = if kv_shared_from.is_none() {
        let kv_shape = (NUM_KV_HEADS * head_dim, hidden_dim);
        (
            make_seeded_proj(mix, true, kv_shape, seed_base + 2, 0.35)?,
            make_seeded_proj(mix, false, kv_shape, seed_base + 3, 0.35)?,
            Some(make_seeded_norm(head_dim, seed_base + 12)),
        )
    } else {
        let zero_kv = || {
            QuantLinear::zeros_with_group_size(
                hidden_dim,
                NUM_KV_HEADS * head_dim,
                QUANT_GROUP_SIZE,
            )
        };
        (zero_kv(), zero_kv(), None)
    };
    let q_dim = NUM_HEADS * head_dim;
    let gqa = GqaAttention::new(
        GqaConfig {
            num_heads: NUM_HEADS,
            num_kv_heads: NUM_KV_HEADS,
            head_dim,
            softcap: 0.0,
            sliding_window: if is_full { 0 } else { SLIDING_WINDOW },
            rope_theta: if is_full { 1_000_000.0 } else { 10_000.0 },
            rope_style: RopeStyle::Neox,
            attn_output_gate: false,
            partial_rotary_factor: FULL_ROTARY_FACTOR,
        },
        GqaProjections {
            q_proj: make_seeded_proj(mix, false, (q_dim, hidden_dim), seed_base + 1, 0.35)?,
            k_proj,
            v_proj,
            o_proj: make_seeded_proj(mix, true, (hidden_dim, q_dim), seed_base + 4, 0.35)?,
            q_norm: Some(make_seeded_norm(head_dim, seed_base + 11)),
            k_norm,
        },
    )
    .with_gemma4_options(RMS_EPS, is_full.then_some(0.25));
    let mlp = DenseMlp::new(
        make_seeded_proj(
            mix,
            false,
            (intermediate_dim, hidden_dim),
            seed_base + 5,
            0.35,
        )?,
        make_seeded_proj(
            mix,
            true,
            (intermediate_dim, hidden_dim),
            seed_base + 6,
            0.35,
        )?,
        make_seeded_proj(
            mix,
            true,
            (hidden_dim, intermediate_dim),
            seed_base + 7,
            0.35,
        )?,
    )
    .with_geglu(true);
    let layer = DecoderLayer {
        layer_idx: LayerIdx::new(layer_idx),
        plan,
        input_layernorm: make_seeded_norm(hidden_dim, seed_base + 13),
        post_self_attn_layernorm: None,
        attention: AttentionModule::Gqa(gqa),
        post_attention_layernorm: make_seeded_norm(hidden_dim, seed_base + 14),
        post_feedforward_layernorm: None,
        mlp: MlpModule::Dense(Box::new(mlp)),
        prerouter: None,
    };
    let ext = Gemma4LayerExt {
        pre_feedforward_layernorm: make_seeded_norm(hidden_dim, seed_base + 15),
        post_feedforward_layernorm: make_seeded_norm(hidden_dim, seed_base + 16),
        kv_shared_from,
        per_layer_input_gate: Some(make_seeded_proj(
            mix,
            false,
            (ple_dim, hidden_dim),
            seed_base + 8,
            0.45,
        )?),
        per_layer_projection: Some(make_seeded_proj(
            mix,
            true,
            (hidden_dim, ple_dim),
            seed_base + 9,
            0.45,
        )?),
        post_per_layer_input_norm: Some(make_seeded_norm(hidden_dim, seed_base + 17)),
        layer_scalar: Some(scalar),
    };
    Ok((layer, ext))
}

fn build_seeded_gemma4_model(dev: Arc<dyn ComputeDevice>, dims: Gemma4TestDims) -> Result<Model> {
    let Gemma4TestDims {
        hidden: hidden_dim,
        intermediate: intermediate_dim,
        ple: ple_dim,
        weights: _,
    } = dims;
    let cfg_json = format!(
        r#"{{
            "architectures": ["Gemma4ForCausalLM"],
            "model_type": "gemma4_text",
            "hidden_size": {hidden_dim},
            "num_hidden_layers": {NUM_LAYERS},
            "vocab_size": {VOCAB_SIZE},
            "intermediate_size": {intermediate_dim},
            "num_attention_heads": {NUM_HEADS},
            "num_key_value_heads": {NUM_KV_HEADS},
            "head_dim": {SLIDING_HEAD_DIM},
            "global_head_dim": {FULL_HEAD_DIM},
            "sliding_window": {SLIDING_WINDOW},
            "num_kv_shared_layers": 2,
            "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
            "max_position_embeddings": {MAX_POS_EMBEDDINGS},
            "rms_norm_eps": {RMS_EPS},
            "final_logit_softcapping": {FINAL_SOFTCAP},
            "tie_word_embeddings": true
        }}"#
    );
    let mut cfg = ModelConfig::from_json_str(
        &flm_testkit::TinyModelSpec {
            num_layers: NUM_LAYERS,
            num_experts: 2,
            hidden_size: hidden_dim,
            intermediate_size: intermediate_dim,
            group_size: QUANT_GROUP_SIZE,
            vocab_size: VOCAB_SIZE,
        }
        .config_json_string(),
    )?;
    cfg.num_attention_heads = NUM_HEADS;
    cfg.num_key_value_heads = NUM_KV_HEADS;
    cfg.head_dim = SLIDING_HEAD_DIM;
    cfg.max_position_embeddings = MAX_POS_EMBEDDINGS;
    cfg.tie_word_embeddings = true;

    let raw_json: serde_json::Value = serde_json::from_str(&cfg_json)
        .map_err(|err| flm_common::Error::Config(format!("invalid test json: {err}")))?;
    let spec = ArchRegistry::resolve(None, &raw_json)
        .map_err(|err| flm_common::Error::Config(err.to_string()))?
        .spec(&raw_json)
        .map_err(|err| flm_common::Error::Config(err.to_string()))?;

    let mut plans = Vec::with_capacity(NUM_LAYERS);
    let mut layers = Vec::with_capacity(NUM_LAYERS);
    let mut ext_layers = Vec::with_capacity(NUM_LAYERS);

    for (l, &scalar) in LAYER_SCALARS.iter().enumerate() {
        let is_full = l % 2 == 1;
        let plan = spec.layers.get(l).copied().unwrap_or_else(|| LayerPlan {
            layer_idx: LayerIdx::new(l),
            attention: AttentionKind::Gqa,
            attn_cfg: CfgIdx::new(u16::from(is_full)),
            mlp: MlpKind::Dense,
            mlp_cfg: CfgIdx::new(0),
        });
        plans.push(plan);
        let (layer, ext) = build_gemma4_layer(dims, l, scalar, plan)?;
        layers.push(layer);
        ext_layers.push(ext);
    }

    let embed_head = make_seeded_qlin_a4(VOCAB_SIZE, hidden_dim, 0x207A_9001, 0.40);
    let embed_scale = f32::from(
        u16::try_from(hidden_dim)
            .map_err(|err| flm_common::Error::Config(format!("hidden overflow: {err}")))?,
    )
    .sqrt();
    let per_layer_embed = Some(Gemma4PerLayerInput {
        ple_dim,
        num_layers: NUM_LAYERS,
        embed_tokens_per_layer: make_seeded_qlin_a4(
            VOCAB_SIZE,
            NUM_LAYERS * ple_dim,
            0x207A_9003,
            0.45,
        ),
        per_layer_model_projection: make_seeded_qlin_a8(
            NUM_LAYERS * ple_dim,
            hidden_dim,
            0x207A_9004,
            0.45,
        )?,
        per_layer_projection_norm: make_seeded_norm(ple_dim, 0x207A_9005),
    });

    Ok(Model::new(
        dev,
        cfg,
        plans,
        embed_head.clone(),
        layers,
        make_seeded_norm(hidden_dim, 0x207A_9002),
        embed_head,
    )
    .with_spec(spec)
    .with_gemma4_ext(Gemma4ModelExt {
        embed_scale,
        final_logit_softcap: Some(FINAL_SOFTCAP),
        per_layer_embed,
        layers: ext_layers,
    }))
}

fn build_sparse_worker_model(
    dev: Arc<dyn ComputeDevice>,
    full: &Model,
    dims: Gemma4TestDims,
    start: usize,
    end: usize,
    keep_head_and_ple: bool,
) -> Result<Model> {
    let mut worker = build_seeded_gemma4_model(dev, dims)?;
    for (idx, (layer, plan)) in worker.layers.iter_mut().zip(full.plans.iter()).enumerate() {
        if idx < start || idx >= end {
            *layer = DecoderLayer::inactive_placeholder(plan, &full.config);
        }
    }
    if !keep_head_and_ple {
        worker.word_embeddings = QuantLinear::zeros_with_group_size(0, 0, QUANT_GROUP_SIZE);
        worker.lm_head = QuantLinear::zeros_with_group_size(0, 0, QUANT_GROUP_SIZE);
        worker.norm = RmsNorm::empty_placeholder(RMS_EPS);
    }
    if let Some(ref ext_arc) = worker.gemma4_ext {
        let mut stripped = (**ext_arc).clone();
        if !keep_head_and_ple {
            stripped.per_layer_embed = None;
        }
        for (idx, layer_ext) in stripped.layers.iter_mut().enumerate() {
            if idx < start || idx >= end {
                layer_ext.per_layer_input_gate = None;
                layer_ext.per_layer_projection = None;
                layer_ext.post_per_layer_input_norm = None;
                layer_ext.layer_scalar = None;
            }
        }
        worker.gemma4_ext = Some(Arc::new(stripped));
    }
    Ok(worker)
}

fn gather_scaled_embed(model: &Model, tokens: &[u32]) -> Result<Vec<f32>> {
    let hidden_dim = model.config.hidden_size;
    let mut hidden = vec![0.0_f32; tokens.len().saturating_mul(hidden_dim)];
    model
        .word_embeddings
        .embed_gather(tokens, None, &mut hidden)?;
    let scale = model
        .gemma4_ext
        .as_deref()
        .map_or(1.0, |ext| ext.embed_scale);
    for val in &mut hidden {
        *val *= scale;
    }
    Ok(hidden)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "slice length mismatch");
    let mut max_d = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(x.is_finite() && y.is_finite(), "non-finite output value");
        max_d = max_d.max((x - y).abs());
    }
    max_d
}

fn eval_head_f32(model: &Model, last_hidden: &[f32]) -> Vec<f32> {
    let mut normed = vec![0.0_f32; model.config.hidden_size];
    model.norm.forward(last_hidden, &mut normed);
    let mut logits = vec![0.0_f32; VOCAB_SIZE];
    flm_quant::q8_act::with_exact_f32_activations(|| model.lm_head.forward(&normed, &mut logits));
    if let Some(cap) = model
        .gemma4_ext
        .as_deref()
        .and_then(|ext| ext.final_logit_softcap)
        && cap > 0.0
    {
        for val in &mut logits {
            *val = cap * (*val / cap).tanh();
        }
    }
    logits
}

const FULL_RANGE: LayerRange = LayerRange {
    start: 0,
    end: NUM_LAYERS,
    device: 0,
};

struct WhtKv4BenchStats {
    batched_ms: f64,
    seq_ms: f64,
    batched_submits: u64,
    seq_submits: u64,
    max_diff: f32,
}

fn make_range_req(
    session: &str,
    seq_pos: usize,
    hidden_size: usize,
    hidden_state: Vec<f32>,
    tokens: &[u32],
) -> RemoteLayerRangeRequest {
    RemoteLayerRangeRequest {
        session_id: Some(session.to_owned()),
        start_layer: 0,
        end_layer: NUM_LAYERS,
        seq_pos,
        batch_tokens: tokens.len(),
        hidden_size,
        hidden_state,
        capture_speculative_snapshots: false,
        tokens: Some(tokens.to_vec()),
    }
}

fn run_seq_m1_range(
    exec: &LocalLayerRangeExecutor,
    session: &str,
    hidden_size: usize,
    hidden_all: &[f32],
    tokens: &[u32],
    aux: &LayerRangeAuxiliaryState,
) -> Result<Vec<f32>> {
    let mut seq_hidden = Vec::with_capacity(hidden_all.len());
    for (tok_idx, &tok) in tokens.iter().enumerate() {
        let start = tok_idx.saturating_mul(hidden_size);
        let row = hidden_all
            .get(start..start + hidden_size)
            .ok_or_else(|| flm_common::Error::InvalidShape("hidden row OOB".to_owned()))?;
        let req = make_range_req(session, tok_idx, hidden_size, row.to_vec(), &[tok]);
        let (resp, _) = exec.forward_layer_range_with_aux(&req, aux)?;
        seq_hidden.extend_from_slice(&resp.hidden_state);
    }
    Ok(seq_hidden)
}

fn verify_single_shard_wht_kv4_parity(
    gpu_full: &Arc<Model>,
    cpu_full: &Arc<Model>,
    policy: &flm_common::policy::ExecutionPolicy,
    ref_prefill_logits: &[f32],
    decode_tokens: &[u32],
    ref_decode_logits: &[Vec<f32>],
) -> Result<()> {
    let exec_batched =
        LocalLayerRangeExecutor::new(Arc::clone(gpu_full), FULL_RANGE, policy.clone())?;
    let exec_seq = LocalLayerRangeExecutor::new(Arc::clone(gpu_full), FULL_RANGE, policy.clone())?;
    assert!(exec_batched.is_gpu_enabled());

    let hidden_m22 = gather_scaled_embed(cpu_full, &PREFILL_TOKENS_M22)?;
    let empty_aux = LayerRangeAuxiliaryState::default();
    GpuLayerRangeResources::reset_gemma4_gpu_submits_total();
    let req_m22 = make_range_req(
        "l207-single-batched-wht",
        0,
        PARITY_HIDDEN_DIM,
        hidden_m22.clone(),
        &PREFILL_TOKENS_M22,
    );
    let (resp_batched, _) = exec_batched.forward_layer_range_with_aux(&req_m22, &empty_aux)?;
    let batched_submits = GpuLayerRangeResources::gemma4_gpu_submits_total();
    assert_eq!(
        batched_submits, 1,
        "M=22 WhtKv4 single-shard prefill must execute in 1 GPU submit, got {batched_submits}"
    );
    assert_eq!(exec_batched.gpu_forwards_total(), 1);

    GpuLayerRangeResources::reset_gemma4_gpu_submits_total();
    let seq_hidden_all = run_seq_m1_range(
        &exec_seq,
        "l207-single-seq-wht",
        PARITY_HIDDEN_DIM,
        &hidden_m22,
        &PREFILL_TOKENS_M22,
        &empty_aux,
    )?;
    assert_eq!(
        GpuLayerRangeResources::gemma4_gpu_submits_total(),
        PREFILL_TOKENS_M22_COUNT_U64
    );

    let hidden_diff = max_abs_diff(&resp_batched.hidden_state, &seq_hidden_all);
    let last_start = (PREFILL_TOKENS_M22.len() - 1).saturating_mul(PARITY_HIDDEN_DIM);
    let batched_last = resp_batched
        .hidden_state
        .get(last_start..)
        .ok_or_else(|| flm_common::Error::InvalidShape("batched last hidden OOB".to_owned()))?;
    let seq_last = seq_hidden_all
        .get(last_start..)
        .ok_or_else(|| flm_common::Error::InvalidShape("seq last hidden OOB".to_owned()))?;
    let batched_logits = eval_head_f32(cpu_full, batched_last);
    let seq_logits = eval_head_f32(cpu_full, seq_last);
    let b_vs_cpu = max_abs_diff(&batched_logits, ref_prefill_logits);
    let s_vs_cpu = max_abs_diff(&seq_logits, ref_prefill_logits);
    assert!(
        hidden_diff <= GPU_WHT_KV4_PARITY_TOL,
        "M=22 WhtKv4 batched vs seq hidden max_diff={hidden_diff:.6} > {GPU_WHT_KV4_PARITY_TOL}"
    );
    assert!(
        b_vs_cpu <= GPU_WHT_KV4_PARITY_TOL,
        "M=22 WhtKv4 batched logits vs CPU max_diff={b_vs_cpu:.6} > {GPU_WHT_KV4_PARITY_TOL}"
    );
    assert!(
        s_vs_cpu <= GPU_WHT_KV4_PARITY_TOL,
        "M=22 WhtKv4 seq logits vs CPU max_diff={s_vs_cpu:.6} > {GPU_WHT_KV4_PARITY_TOL}"
    );
    assert!(max_abs_diff(&batched_logits, &seq_logits) <= GPU_WHT_KV4_PARITY_TOL);
    assert_eq!(
        argmax_logits(&batched_logits),
        argmax_logits(ref_prefill_logits)
    );
    assert_eq!(argmax_logits(&batched_logits), argmax_logits(&seq_logits));

    // M = 1 decode steps after M = 22 prefill: 1 submit/token, ZERO scratch reallocations.
    GpuLayerRangeResources::reset_gemma4_gpu_submits_total();
    GpuLayerRangeResources::reset_gemma4_range_scratch_allocs_total();
    for (step, (&tok, ref_logits)) in decode_tokens
        .iter()
        .zip(ref_decode_logits.iter())
        .enumerate()
    {
        let h_step = gather_scaled_embed(cpu_full, &[tok])?;
        let req_step = make_range_req(
            "l207-single-batched-wht",
            PREFILL_TOKENS_M22.len() + step,
            PARITY_HIDDEN_DIM,
            h_step,
            &[tok],
        );
        let (resp_step, _) = exec_batched.forward_layer_range_with_aux(&req_step, &empty_aux)?;
        let step_logits = eval_head_f32(cpu_full, &resp_step.hidden_state);
        assert!(max_abs_diff(&step_logits, ref_logits) <= GPU_WHT_KV4_PARITY_TOL);
        assert_eq!(argmax_logits(&step_logits), argmax_logits(ref_logits));
    }
    assert_eq!(
        GpuLayerRangeResources::gemma4_gpu_submits_total(),
        DECODE_STEPS_U64
    );
    assert_eq!(
        GpuLayerRangeResources::gemma4_range_scratch_allocs_total(),
        0
    );
    Ok(())
}

fn build_two_shard_pipeline(
    gpu_dev: &Arc<dyn ComputeDevice>,
    cpu_full: &Arc<Model>,
    policy: &flm_common::policy::ExecutionPolicy,
) -> Result<(
    LayerRangePipeline,
    Arc<LocalLayerRangeExecutor>,
    Arc<LocalLayerRangeExecutor>,
)> {
    let shard0 = Arc::new(build_sparse_worker_model(
        Arc::clone(gpu_dev),
        cpu_full,
        PARITY_DIMS,
        0,
        2,
        true,
    )?);
    let shard1 = Arc::new(build_sparse_worker_model(
        Arc::clone(gpu_dev),
        cpu_full,
        PARITY_DIMS,
        2,
        NUM_LAYERS,
        false,
    )?);
    let (r0, r1) = (
        LayerRange {
            start: 0,
            end: 2,
            device: 0,
        },
        LayerRange {
            start: 2,
            end: NUM_LAYERS,
            device: 1,
        },
    );
    let exec0 = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(&shard0),
        r0,
        policy.clone(),
    )?);
    let exec1 = Arc::new(LocalLayerRangeExecutor::new(shard1, r1, policy.clone())?);
    let plan = DevicePlacementPlan {
        split_mode: SplitMode::Layer,
        ranges: vec![r0, r1],
        embed_device: 0,
        head_device: 0,
    };
    let e0: Arc<dyn LayerRangeExecutor> = Arc::<LocalLayerRangeExecutor>::clone(&exec0);
    let e1: Arc<dyn LayerRangeExecutor> = Arc::<LocalLayerRangeExecutor>::clone(&exec1);
    let pipe = LayerRangePipeline::new(shard0, plan, vec![e0, e1])?;
    Ok((pipe, exec0, exec1))
}

fn verify_two_shard_wht_kv4_donor_parity(
    gpu_dev: &Arc<dyn ComputeDevice>,
    cpu_full: &Arc<Model>,
    policy: &flm_common::policy::ExecutionPolicy,
    ref_prefill_logits: &[f32],
    decode_tokens: &[u32],
    ref_decode_logits: &[Vec<f32>],
) -> Result<()> {
    let (mut pipe, exec0, exec1) = build_two_shard_pipeline(gpu_dev, cpu_full, policy)?;
    let (mut pipe_seq, _, _) = build_two_shard_pipeline(gpu_dev, cpu_full, policy)?;

    GpuLayerRangeResources::reset_gemma4_gpu_submits_total();
    let mut pipe_logits = vec![0.0_f32; VOCAB_SIZE];
    flm_quant::q8_act::with_exact_f32_activations(|| {
        pipe.forward_prefill_pipelined(
            &PREFILL_TOKENS_M22,
            PREFILL_TOKENS_M22.len(),
            &mut pipe_logits,
        )
    })?;
    assert_eq!(GpuLayerRangeResources::gemma4_gpu_submits_total(), 2);
    assert_eq!(exec0.gpu_forwards_total(), 1);
    assert_eq!(exec1.gpu_forwards_total(), 1);

    let mut seq_logits = vec![0.0_f32; VOCAB_SIZE];
    for &tok in &PREFILL_TOKENS_M22 {
        flm_quant::q8_act::with_exact_f32_activations(|| {
            pipe_seq.forward_step(tok, &mut seq_logits)
        })?;
    }
    assert!(max_abs_diff(&pipe_logits, &seq_logits) <= GPU_WHT_KV4_PARITY_TOL);
    assert!(max_abs_diff(&pipe_logits, ref_prefill_logits) <= GPU_WHT_KV4_PARITY_TOL);
    assert_eq!(
        argmax_logits(&pipe_logits),
        argmax_logits(ref_prefill_logits)
    );
    assert_eq!(argmax_logits(&pipe_logits), argmax_logits(&seq_logits));

    GpuLayerRangeResources::reset_gemma4_gpu_submits_total();
    GpuLayerRangeResources::reset_gemma4_range_scratch_allocs_total();
    for (&tok, ref_logits) in decode_tokens.iter().zip(ref_decode_logits.iter()) {
        flm_quant::q8_act::with_exact_f32_activations(|| pipe.forward_step(tok, &mut pipe_logits))?;
        flm_quant::q8_act::with_exact_f32_activations(|| {
            pipe_seq.forward_step(tok, &mut seq_logits)
        })?;
        assert!(max_abs_diff(&pipe_logits, &seq_logits) <= GPU_WHT_KV4_PARITY_TOL);
        assert!(max_abs_diff(&pipe_logits, ref_logits) <= GPU_WHT_KV4_CROSS_SHARD_REPACK_TOL);
        assert_eq!(argmax_logits(&pipe_logits), argmax_logits(ref_logits));
        assert_eq!(argmax_logits(&pipe_logits), argmax_logits(&seq_logits));
    }
    assert_eq!(
        GpuLayerRangeResources::gemma4_gpu_submits_total(),
        DECODE_STEPS_U64 * 4
    );
    assert_eq!(
        GpuLayerRangeResources::gemma4_range_scratch_allocs_total(),
        0
    );
    Ok(())
}

fn verify_mixed_a4_a8_wht_kv4_parity(
    gpu_dev: &Arc<dyn ComputeDevice>,
    base_policy: &flm_common::policy::ExecutionPolicy,
) -> Result<()> {
    let empty_aux = LayerRangeAuxiliaryState::default();
    // Mixed Affine4 + Affine8 WhtKv4 at M = 8 (exact f32 GEMM path, single GPU submit vs 8x M=1).
    let mixed_gpu = Arc::new(build_seeded_gemma4_model(
        Arc::clone(gpu_dev),
        PARITY_MIXED_DIMS,
    )?);
    let m8_tokens = PREFILL_TOKENS_M22
        .get(..MIXED_A4_A8_BATCH_M)
        .ok_or_else(|| flm_common::Error::InvalidShape("m8 slice OOB".to_owned()))?;
    let m8_hidden = gather_scaled_embed(&mixed_gpu, m8_tokens)?;
    let exec_batched =
        LocalLayerRangeExecutor::new(Arc::clone(&mixed_gpu), FULL_RANGE, base_policy.clone())?;
    let exec_seq =
        LocalLayerRangeExecutor::new(Arc::clone(&mixed_gpu), FULL_RANGE, base_policy.clone())?;
    GpuLayerRangeResources::reset_gemma4_gpu_submits_total();
    let req_batched = make_range_req(
        "l207-mixed-m8-batched",
        0,
        PARITY_HIDDEN_DIM,
        m8_hidden.clone(),
        m8_tokens,
    );
    let (resp_batched, _) = exec_batched.forward_layer_range_with_aux(&req_batched, &empty_aux)?;
    assert_eq!(GpuLayerRangeResources::gemma4_gpu_submits_total(), 1);
    let mixed_seq_hidden = run_seq_m1_range(
        &exec_seq,
        "l207-mixed-m8-seq",
        PARITY_HIDDEN_DIM,
        &m8_hidden,
        m8_tokens,
        &empty_aux,
    )?;
    let mixed_diff = max_abs_diff(&resp_batched.hidden_state, &mixed_seq_hidden);
    assert!(
        mixed_diff <= GPU_WHT_KV4_PARITY_TOL,
        "Mixed A4+A8 M=8 WhtKv4 max_diff={mixed_diff:.6} > {GPU_WHT_KV4_PARITY_TOL}"
    );
    Ok(())
}

fn benchmark_host_gpu_wht_kv4_batched_vs_seq(
    gpu_dev: &Arc<dyn ComputeDevice>,
) -> Result<WhtKv4BenchStats> {
    let bench_gpu = Arc::new(build_seeded_gemma4_model(Arc::clone(gpu_dev), BENCH_DIMS)?);
    let mut bench_policy =
        derive_policy_for_model(&bench_gpu, MemoryPressure::Normal, &MemoryConfig::default())?;
    bench_policy.quant.kv = KvPrecision::WhtKv4;
    let bench_exec_batched =
        LocalLayerRangeExecutor::new(Arc::clone(&bench_gpu), FULL_RANGE, bench_policy.clone())?;
    let bench_exec_seq =
        LocalLayerRangeExecutor::new(Arc::clone(&bench_gpu), FULL_RANGE, bench_policy)?;
    let bench_hidden = gather_scaled_embed(&bench_gpu, &PREFILL_TOKENS_M22)?;
    let bench_aux = LayerRangeAuxiliaryState {
        ple_slice: Some(Gemma4PleSlice {
            start_layer: 0,
            end_layer: NUM_LAYERS,
            batch_tokens: PREFILL_TOKENS_M22.len(),
            ple_dim: BENCH_PLE_DIM,
            data: vec![0.125_f32; PREFILL_TOKENS_M22.len() * NUM_LAYERS * BENCH_PLE_DIM],
        }),
        donor_kv: Vec::new(),
    };
    let single_ple_aux = LayerRangeAuxiliaryState {
        ple_slice: Some(Gemma4PleSlice {
            start_layer: 0,
            end_layer: NUM_LAYERS,
            batch_tokens: 1,
            ple_dim: BENCH_PLE_DIM,
            data: vec![0.125_f32; NUM_LAYERS * BENCH_PLE_DIM],
        }),
        donor_kv: Vec::new(),
    };
    let first_hidden = bench_hidden
        .get(..BENCH_HIDDEN_DIM)
        .ok_or_else(|| flm_common::Error::InvalidShape("bench_hidden too short".to_owned()))?;
    let first_tok = PREFILL_TOKENS_M22
        .first()
        .copied()
        .ok_or_else(|| flm_common::Error::InvalidShape("empty prompt".to_owned()))?;

    let req_warm_b = make_range_req(
        "l207-bench-warmup",
        0,
        BENCH_HIDDEN_DIM,
        bench_hidden.clone(),
        &PREFILL_TOKENS_M22,
    );
    let (w_batched, _) =
        bench_exec_batched.forward_layer_range_with_aux(&req_warm_b, &bench_aux)?;
    assert_eq!(w_batched.hidden_state.len(), bench_hidden.len());
    let req_warm_s = make_range_req(
        "l207-bench-warmup-seq",
        0,
        BENCH_HIDDEN_DIM,
        first_hidden.to_vec(),
        &[first_tok],
    );
    let (w_seq, _) = bench_exec_seq.forward_layer_range_with_aux(&req_warm_s, &single_ple_aux)?;
    assert_eq!(w_seq.hidden_state.len(), BENCH_HIDDEN_DIM);

    GpuLayerRangeResources::reset_gemma4_gpu_submits_total();
    let t_batched = Instant::now();
    let req_b = make_range_req(
        "l207-bench-batched",
        0,
        BENCH_HIDDEN_DIM,
        bench_hidden.clone(),
        &PREFILL_TOKENS_M22,
    );
    let (batched_resp, _) = bench_exec_batched.forward_layer_range_with_aux(&req_b, &bench_aux)?;
    let batched_ms = t_batched.elapsed().as_secs_f64() * 1_000.0;
    let batched_submits = GpuLayerRangeResources::gemma4_gpu_submits_total();
    assert_eq!(batched_submits, 1);

    GpuLayerRangeResources::reset_gemma4_gpu_submits_total();
    let t_seq = Instant::now();
    let seq_hidden = run_seq_m1_range(
        &bench_exec_seq,
        "l207-bench-seq",
        BENCH_HIDDEN_DIM,
        &bench_hidden,
        &PREFILL_TOKENS_M22,
        &single_ple_aux,
    )?;
    let seq_ms = t_seq.elapsed().as_secs_f64() * 1_000.0;
    let seq_submits = GpuLayerRangeResources::gemma4_gpu_submits_total();
    assert_eq!(seq_submits, PREFILL_TOKENS_M22_COUNT_U64);

    let max_diff = max_abs_diff(&batched_resp.hidden_state, &seq_hidden);
    assert!(
        max_diff <= GPU_WHT_KV4_PARITY_TOL,
        "Bench 512d M=22 WhtKv4 batched vs seq max_diff={max_diff:.6} > {GPU_WHT_KV4_PARITY_TOL}"
    );
    Ok(WhtKv4BenchStats {
        batched_ms,
        seq_ms,
        batched_submits,
        seq_submits,
        max_diff,
    })
}

#[test]
fn gemma4_sharded_wht_kv4_single_submit_prefill_decode_parity_and_timing() -> Result<()> {
    let Some(gpu_dev) = try_gpu_context()? else {
        return Ok(());
    };
    let cpu_dev = select_compute_device(DevicePreference::Cpu)?;
    let cpu_full = Arc::new(build_seeded_gemma4_model(cpu_dev, PARITY_DIMS)?);
    let mut policy =
        derive_policy_for_model(&cpu_full, MemoryPressure::Normal, &MemoryConfig::default())?;
    policy.quant.kv = KvPrecision::WhtKv4;

    let mut ref_sess = SessionState::for_model_with_policy(&cpu_full, &policy);
    ref_sess.configure_iswa_ring_layouts(&cpu_full, 0, false);
    let mut ref_prefill_logits = vec![0.0_f32; VOCAB_SIZE];
    flm_quant::q8_act::with_exact_f32_activations(|| {
        cpu_full.forward(
            &PREFILL_TOKENS_M22,
            &mut ref_sess.model_state,
            &mut ref_prefill_logits,
        )
    })?;
    let mut decode_tokens = Vec::with_capacity(DECODE_STEPS);
    let mut ref_decode_logits = Vec::with_capacity(DECODE_STEPS);
    let mut next_tok = argmax_logits(&ref_prefill_logits);
    for _ in 0..DECODE_STEPS {
        decode_tokens.push(next_tok);
        let mut step_logits = vec![0.0_f32; VOCAB_SIZE];
        flm_quant::q8_act::with_exact_f32_activations(|| {
            cpu_full.forward(&[next_tok], &mut ref_sess.model_state, &mut step_logits)
        })?;
        next_tok = argmax_logits(&step_logits);
        ref_decode_logits.push(step_logits);
    }

    let gpu_full = Arc::new(build_seeded_gemma4_model(
        Arc::clone(&gpu_dev),
        PARITY_DIMS,
    )?);
    verify_single_shard_wht_kv4_parity(
        &gpu_full,
        &cpu_full,
        &policy,
        &ref_prefill_logits,
        &decode_tokens,
        &ref_decode_logits,
    )?;
    verify_two_shard_wht_kv4_donor_parity(
        &gpu_dev,
        &cpu_full,
        &policy,
        &ref_prefill_logits,
        &decode_tokens,
        &ref_decode_logits,
    )?;

    let mut full_gpu_sess = SessionState::for_model_with_policy(&gpu_full, &policy);
    full_gpu_sess.configure_iswa_ring_layouts(&gpu_full, 0, false);
    let mut full_gpu_logits = vec![0.0_f32; VOCAB_SIZE];
    flm_engine::prefill::prefill(
        &gpu_full,
        &PREFILL_TOKENS_M22,
        &mut full_gpu_sess,
        None,
        &mut full_gpu_logits,
    )?;
    assert!(max_abs_diff(&full_gpu_logits, &ref_prefill_logits) <= GPU_WHT_KV4_PARITY_TOL);
    assert_eq!(
        argmax_logits(&full_gpu_logits),
        argmax_logits(&ref_prefill_logits)
    );

    // Also verify mixed Affine4 + Affine8 at M = 8 (exact f32 GEMM path).
    verify_mixed_a4_a8_wht_kv4_parity(&gpu_dev, &policy)?;

    let stats = benchmark_host_gpu_wht_kv4_batched_vs_seq(&gpu_dev)?;
    let speedup = stats.seq_ms / stats.batched_ms.max(1.0e-6);
    eprintln!(
        "[L207.A Gemma-4 WhtKv4 M=22 Host GPU] device={} batched={:.2}ms ({} submit) vs seq_m1={:.2}ms ({} submits) => speedup={speedup:.2}x max_diff={:.6}",
        gpu_dev.name(),
        stats.batched_ms,
        stats.batched_submits,
        stats.seq_ms,
        stats.seq_submits,
        stats.max_diff,
    );
    Ok(())
}

fn open_synthetic_strata(format: StrataExpertFormat) -> Result<StrataModel> {
    let sources = build_synthetic_strata_byte_sources(SyntheticStrataOptions {
        expert_format: format,
        seed: 0x207A_57AA,
        nvfp4_ple: matches!(format, StrataExpertFormat::Nvfp4),
    })?;
    let opts = StrataModelOpenOptions {
        device_profile: DeviceProfile {
            memory: MemoryProfile {
                total_ram_bytes: STRATA_TEST_TOTAL_MIB * MIB_BYTES,
                available_budget_bytes: STRATA_TEST_AVAIL_MIB * MIB_BYTES,
                device_local_budget_bytes: STRATA_TEST_AVAIL_MIB * MIB_BYTES,
                pressure: MemoryPressure::Normal,
                architecture: MemoryArchitecture::Unified,
                reclaimable_breakdown: None,
            },
            ..DeviceProfile::default()
        },
        residency_mode: StrataResidencyMode::ResidentFast,
        du_choice: StrataDuChoice::Q4,
        requested_context_len: STRATA_TEST_CONTEXT_LEN,
        explicit_memory_budget_bytes: None,
        gpu_device: None,
        gpu_policy: StrataGpuPolicy::Disabled,
    };
    StrataModel::from_byte_sources(sources, opts)
}

#[test]
fn strata_moe_batch_scratch_bit_exact_parity_reset_and_timing() -> Result<()> {
    let prompt = [3_u32, 7, 11, 19, 23];
    let spec_tokens = [5_u32, 13, 17, 29];
    let spec_tokens_r2 = [31_u32, 37, 41, 43];

    for format in [StrataExpertFormat::Q3kIq4Nl, StrataExpertFormat::Nvfp4] {
        let model = open_synthetic_strata(format)?;
        let n_layers = model.geometry().n_layers;

        // 1. Compare `forward_layer_range_speculative_batch` vs `forward_layer_range_batch` (0-ULP)
        //    and vs sequential single-token `forward_layer_range_step`.
        let mut st_spec = model.new_session_state()?;
        let mut st_batch = model.new_session_state()?;
        let mut st_seq = model.new_session_state()?;

        let mut pf_spec = model.begin_shard_batch(&mut st_spec, &prompt, None)?;
        let mut pf_batch = model.begin_shard_batch(&mut st_batch, &prompt, None)?;
        model.forward_layer_range_batch(&mut st_spec, 0..n_layers, &mut pf_spec, None)?;
        model.forward_layer_range_batch(&mut st_batch, 0..n_layers, &mut pf_batch, None)?;
        for &tok in &prompt {
            let mut step_pkt = model.begin_shard_step(&mut st_seq, tok, None)?;
            model.forward_layer_range_step(&mut st_seq, 0..n_layers, &mut step_pkt, None)?;
        }

        let mut prev_steps = Vec::new();
        let mut pkt_spec =
            model.begin_shard_speculative_batch(&mut st_spec, &spec_tokens, &mut prev_steps)?;
        let mut pkt_batch = model.begin_shard_batch(&mut st_batch, &spec_tokens, None)?;
        let mut snaps = Vec::new();
        model.forward_layer_range_speculative_batch(
            &mut st_spec,
            0..n_layers,
            &mut pkt_spec,
            &mut snaps,
        )?;
        model.forward_layer_range_batch(&mut st_batch, 0..n_layers, &mut pkt_batch, None)?;

        let mut seq_residuals = Vec::with_capacity(pkt_spec.residual_hc.len());
        for &tok in &spec_tokens {
            let mut step_pkt = model.begin_shard_step(&mut st_seq, tok, None)?;
            model.forward_layer_range_step(&mut st_seq, 0..n_layers, &mut step_pkt, None)?;
            seq_residuals.extend_from_slice(&step_pkt.residual_hc);
        }

        let spec_bits: Vec<u32> = pkt_spec.residual_hc.iter().map(|v| v.to_bits()).collect();
        let batch_bits: Vec<u32> = pkt_batch.residual_hc.iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            spec_bits, batch_bits,
            "{format:?}: spec_batch must be 0-ULP bit-exact with run_layer_batch"
        );
        let seq_diff = max_abs_diff(&pkt_spec.residual_hc, &seq_residuals);
        assert!(
            seq_diff <= STRATA_SEQ_VS_BATCH_TOL,
            "{format:?}: spec_batch vs sequential step max_diff={seq_diff:.6} > {STRATA_SEQ_VS_BATCH_TOL}"
        );

        // 2. Verify `st_spec.reset()` cleans transient MoeBatchScratch state and reproduces 0-ULP!
        st_spec.reset();
        let mut pf_reset = model.begin_shard_batch(&mut st_spec, &prompt, None)?;
        model.forward_layer_range_batch(&mut st_spec, 0..n_layers, &mut pf_reset, None)?;
        let (mut prev_reset, mut snaps_reset) = (Vec::new(), Vec::new());
        let mut pkt_reset =
            model.begin_shard_speculative_batch(&mut st_spec, &spec_tokens, &mut prev_reset)?;
        model.forward_layer_range_speculative_batch(
            &mut st_spec,
            0..n_layers,
            &mut pkt_reset,
            &mut snaps_reset,
        )?;
        let reset_bits: Vec<u32> = pkt_reset.residual_hc.iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            reset_bits, spec_bits,
            "{format:?}: post-reset spec_batch must reproduce 0-ULP identical residuals"
        );

        // 3. Steady-state speculative verify timing (reusing flat-CSR MoeBatchScratch).
        let anchor_snap = snaps_reset
            .last()
            .cloned()
            .ok_or_else(|| flm_common::Error::Compute("missing anchor snapshot".to_owned()))?;
        let anchor_prev = prev_reset
            .last()
            .cloned()
            .ok_or_else(|| flm_common::Error::Compute("missing anchor prev".to_owned()))?;
        let mut run_round = || -> Result<()> {
            model.restore_range_snapshot(&mut st_spec, &anchor_snap);
            model.restore_head_ple_prev_tokens(&mut st_spec, &anchor_prev);
            let (mut p, mut s) = (Vec::new(), Vec::new());
            let mut pkt =
                model.begin_shard_speculative_batch(&mut st_spec, &spec_tokens_r2, &mut p)?;
            model.forward_layer_range_speculative_batch(&mut st_spec, 0..n_layers, &mut pkt, &mut s)
        };
        for _ in 0..STRATA_BENCH_WARMUP_ROUNDS {
            run_round()?;
        }
        let t0 = Instant::now();
        for _ in 0..STRATA_BENCH_MEASURE_ROUNDS {
            run_round()?;
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        let per_round_ms = elapsed_ms / STRATA_BENCH_MEASURE_ROUNDS_F64;
        eprintln!(
            "[L207.A Strata {format:?} B=4 Zero-Alloc MoeBatchScratch] {STRATA_BENCH_MEASURE_ROUNDS} rounds={elapsed_ms:.2}ms ({per_round_ms:.3} ms/round) seq_diff={seq_diff:.6}"
        );
    }
    Ok(())
}
