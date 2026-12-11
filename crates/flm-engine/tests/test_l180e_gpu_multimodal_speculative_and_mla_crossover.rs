// verification-level: V5
//! V5 integration and physical GPU parity/telemetry suite for `L180.E` Deliverables 1, 3, and 4.
//!
//! Covers GPU-resident `prefill_plan_with_media` / `prefill_plan_with_gpu_media`, persistent
//! `LockstepGpuScratch` + `GpuBatchVerifyBuffers`, single-pass `M = k + 1` speculative verify,
//! `T >= 170` MLA `ExpandedDense` + wave-batched `DSA`, and batched GPU `MoE` routers.
#![forbid(unsafe_code)]
#![cfg(test)]

use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Instant,
};

use flm_common::{
    AttentionKind, AttentionSpec, CfgIdx, Error, GenerationConfig, GqaRopeMode, GqaSpec, HeadCount,
    LayerIdx, LayerPlan, MLA_CROSSOVER_QUERY_COUNT, MlaSpec, MlpKind, Result,
};
use flm_engine::{
    Engine, PrefillChunkSize, SamplingOptions, SessionState,
    decode::{
        HeterogeneousBranchSlot, LockstepExecution, PositionVectorMode,
        decode_step_heterogeneous_lockstep,
        lockstep_gpu::{
            lockstep_scratch_allocations_total, reset_lockstep_scratch_allocations_total,
        },
        replay::{set_decode_replay_enabled, submissions_last_step},
    },
    decode_step, device_readbacks_total,
    prefill::{
        PrefillAttentionMode, batched_dsa_sparse_waves_total, batched_gqa_blocks_total,
        batched_mla_blocks_total, batched_mla_expanded_blocks_total, batched_router_chunks_total,
        gpu_multimodal_prefill_call_count, prefill, prefill_plan_with_gpu_media,
        prefill_plan_with_gpu_media_mrope, prefill_plan_with_media,
        reset_batched_dsa_sparse_waves_total, reset_batched_gqa_blocks_total,
        reset_batched_mla_blocks_total, reset_batched_mla_expanded_blocks_total,
        reset_batched_router_chunks_total, reset_gpu_multimodal_prefill_call_count,
    },
    reset_device_readbacks_total,
    speculative::{
        Drafter, SpeculativeExecutionParams, SpeculativeMetrics, SpeculativeTokenGenerator,
        execute_speculative_round_m_plus_1_with_probs,
        gpu_speculative_verify_scratch_allocations_total,
        reset_gpu_speculative_verify_scratch_allocations_total,
    },
    state::DeviceSyncState,
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::{
    DecoderLayer, DenseMlp, ModelConfig, QuantLinear, RmsNorm,
    model::{AttentionModule, LayerState, MlpModule, Model},
    modules::{
        mla::{DsaLightningIndexer, DsaSpec, MlaAttention, MlaProjections},
        vision::VisionPatchProjector,
    },
};
use flm_ops::{
    kernels::mla::{
        MLA_KV_LORA_RANK, MLA_LATENT_CACHE_DIM, MLA_NUM_HEADS, MLA_QK_HEAD_DIM, MLA_QK_NOPE_DIM,
        MLA_QK_ROPE_DIM, MLA_V_HEAD_DIM,
    },
    tensor::GpuTensor,
};
use flm_quant::{Estimator, q8_act::with_exact_f32_activations, quantize_affine4_row_bf16};
use flm_testkit::{
    TinyModelSpec,
    gpu::{DEVICE_NAME_VULKAN, require_gpu_env, warn_gpu_skip},
    tolerance::TOL_QMV_CPU_GPU_F32,
};
use flm_tokenizer::{
    BpeTokenizer, MediaGrid, MediaKind, MediaSlot, MediaSlotId, MediaSource, PlanSegment,
    PositionPlan, PromptPlan, Tokenizer,
};
use gpu_compute::{
    ComputeDevice, DeviceError,
    buffer::{BufferHandle, DeviceBuffer},
    vulkan::Context,
};
use half::bf16;

const SEED_HYBRID_MM: u64 = 0x180E_1001_CAFE_BEEF;
const SEED_GQA_MM: u64 = 0x180E_1002_CAFE_BEEF;
const SEED_SPEC_HYBRID: u64 = 0x180E_3001_5EED_BEEF;
const SEED_MOE_ROUTER: u64 = 0x180E_4001_CAFE_0001;
const PATCH_SIZE: usize = 14;
const RGB_CHANNELS: usize = 3;
const GRID_SIDE_2X2: u16 = 2;
const DECODE_FOLLOWUP_STEPS: usize = 4;
const TEST_DIGEST_IMAGE_A: [u8; 32] = [0x61_u8; 32];
const TEST_DIGEST_IMAGE_B: [u8; 32] = [0x62_u8; 32];
const MM_TEXT_TOKENS: [u32; 6] = [5, 11, 17, 23, 29, 37];
const MROPE_TEST_SECTIONS: [u32; 3] = [4, 6, 6];
const MROPE_MLA_SECTIONS: [u32; 3] = [12, 10, 10];
const MROPE_LONG_TOTAL_TOKENS: usize = 161;
const MROPE_LONG_TEXT_TOKENS: usize = 153;
const MROPE_CHUNK_256: usize = 256;
const MROPE_CHUNK_160: usize = 160;
const MROPE_CHUNK_64: usize = 64;
const MROPE_MAX_ABS_DIFF_TOL: f32 = 1e-3;
const MROPE_MIN_COSINE_SIM: f64 = 0.9999;
const MROPE_MIN_SENSITIVITY_DELTA: f32 = 1e-3;
const EXPECTED_BLOCKS_160_PLUS_1_PER_LAYER: u64 = 3;
const GQA_LAYERS: usize = 2;
const GQA_HEADS: usize = 2;
const GQA_HEAD_DIM: usize = 32;
const HYBRID_LAYERS: usize = 4;
const NON_EOS_SENTINEL: u32 = 999_999;
const LOCKSTEP_WARM_STEPS: usize = 4;
const LOCKSTEP_M3: usize = 3;
const LOCKSTEP_M4: usize = 4;
const SPEC_PROMPT: [u32; 8] = [3, 9, 14, 21, 28, 7, 16, 25];
const SPEC_DRAFT_K: usize = 3;
const SPEC_STREAM_TOKENS: usize = 12;
const MLA_GROUP_SIZE: usize = 64;
const MLA_HIDDEN_SIZE: usize = 64;
const MLA_DENSE_INTERMEDIATE_SIZE: usize = 128;
const MLA_VOCAB_SIZE: usize = 128;
const MLA_Q_LORA_RANK: usize = 64;
const MLA_ROPE_THETA: f64 = 10_000.0;
const MLA_MAX_SEQ_LEN: usize = 512;
const MLA_DSA_N_HEADS: u32 = 4;
const MLA_DSA_HEAD_DIM: u32 = 64;
const MLA_DSA_DENSE_TOPK: u32 = 256;
const MLA_DSA_HYBRID_TOPK: u32 = 176;
const MLA_T_CROSSOVER_DENSE: usize = 180;
const MLA_T_CROSSOVER_HYBRID: usize = 200;
const MLA_PREFILL_CHUNK: usize = 256;
const MOE_ROUTER_PROMPT_LEN: usize = 48;
const MOE_PREFILL_CHUNK: usize = 64;

const PARITY_TOL_MM: f32 = 2e-4;
const PARITY_TOL_MLA_REL: f32 = 5e-4;
const PARITY_ABS_FLOOR: f32 = 2e-4;
const SINGLE_SUBMISSION: usize = 1;
const EXPECTED_EXPANDED_BLOCKS_180: u64 = 2;
const EXPECTED_SPARSE_WAVES_24_ROWS: u64 = 2;

const MLA_TEST_CONFIG_JSON: &str = r#"{"architectures":["BailingMoeForCausalLM"],"model_type":"bailing_moe","eos_token_id":2,"hidden_act":"silu","hidden_size":64,"intermediate_size":128,"moe_intermediate_size":128,"moe_shared_expert_intermediate_size":128,"num_hidden_layers":1,"num_attention_heads":16,"num_key_value_heads":16,"head_dim":128,"vocab_size":128,"max_position_embeddings":512,"num_experts":0,"num_experts_per_tok":0,"n_group":1,"topk_group":1,"topk_method":"noaux_tc","score_function":"sigmoid","routed_scaling_factor":1.0,"first_k_dense_replace":1,"layer_group_size":1,"q_lora_rank":64,"kv_lora_rank":512,"qk_head_dim":192,"qk_nope_head_dim":128,"qk_rope_head_dim":64,"rotary_dim":64,"v_head_dim":128,"rms_norm_eps":1e-6,"rope_theta":10000.0}"#;

#[derive(Debug)]
struct ReadbackCountingBuffer {
    inner: Arc<dyn DeviceBuffer>,
    readbacks: Arc<AtomicUsize>,
}

impl DeviceBuffer for ReadbackCountingBuffer {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
    fn handle(&self) -> BufferHandle {
        self.inner.handle()
    }
    fn size_bytes(&self) -> u64 {
        self.inner.size_bytes()
    }
    fn write_bytes(&self, offset: u64, data: &[u8]) -> std::result::Result<(), DeviceError> {
        self.inner.write_bytes(offset, data)
    }
    fn read_bytes(&self, offset: u64, out: &mut [u8]) -> std::result::Result<(), DeviceError> {
        self.readbacks.fetch_add(1, Ordering::SeqCst);
        self.inner.read_bytes(offset, out)
    }
}

struct PrefillModeResetGuard;

impl Drop for PrefillModeResetGuard {
    fn drop(&mut self) {
        flm_engine::prefill::set_prefill_attention_mode(PrefillAttentionMode::BatchedAttention);
    }
}

#[derive(Debug)]
struct ScriptedMixedDrafter {
    oracle_tokens: Vec<u32>,
    prompt_len: usize,
    round_counter: usize,
}

impl Drafter for ScriptedMixedDrafter {
    fn draft(&mut self, history: &[u32], k: usize) -> Vec<u32> {
        let round_idx = self.round_counter;
        self.round_counter += 1;
        let gen_offset = history.len().saturating_sub(self.prompt_len);
        let mut out = Vec::with_capacity(k);
        for step in 0..k {
            let oracle_tok = self
                .oracle_tokens
                .get(gen_offset + step)
                .copied()
                .unwrap_or(1);
            // Alternate full-accept rounds with partial-rejection at draft index 1!
            let candidate = if round_idx % 2 == 1 && step >= 1 {
                if oracle_tok == 1 { 2 } else { 1 }
            } else {
                oracle_tok
            };
            out.push(candidate);
        }
        out
    }

    fn reset(&mut self) {
        self.round_counter = 0;
    }
}

fn acquire_vulkan_device() -> Option<Arc<dyn ComputeDevice>> {
    match Context::new() {
        Ok(ctx) => Some(Arc::new(ctx)),
        Err(err) => {
            assert!(
                !require_gpu_env(),
                "Vulkan compute context required by FLM_REQUIRE_GPU=1 but unavailable: {err}"
            );
            warn_gpu_skip(DEVICE_NAME_VULKAN, &err.to_string());
            None
        }
    }
}

fn argmax_token(logits: &[f32]) -> u32 {
    let best = logits
        .iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
            if v > bv { (i, v) } else { (bi, bv) }
        })
        .0;
    u32::try_from(best).expect("u32")
}

fn max_abs_diff_and_cosine(a: &[f32], b: &[f32]) -> (f32, f64) {
    assert_eq!(a.len(), b.len());
    let (mut max_d, mut dot, mut na, mut nb) = (0.0_f32, 0.0_f64, 0.0_f64, 0.0_f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(x.is_finite() && y.is_finite());
        max_d = max_d.max((x - y).abs());
        let (xf, yf) = (f64::from(x), f64::from(y));
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = (na * nb).sqrt().max(1e-30);
    (max_d, dot / denom)
}

fn assert_mrope_parity(actual: &[f32], expected: &[f32], label: &str) {
    let (max_d, cos) = max_abs_diff_and_cosine(actual, expected);
    assert!(
        max_d < MROPE_MAX_ABS_DIFF_TOL && cos > MROPE_MIN_COSINE_SIM,
        "{label}: max_abs_diff={max_d} (limit {MROPE_MAX_ABS_DIFF_TOL}), cosine={cos} (min {MROPE_MIN_COSINE_SIM})"
    );
}

fn assert_logits_close(actual: &[f32], expected: &[f32], rel_tol: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    let max_ref = expected.iter().fold(0.0_f32, |m, &b| m.max(b.abs()));
    let bound = PARITY_ABS_FLOOR.max(max_ref * rel_tol);
    for (idx, (&a, &b)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(a.is_finite() && b.is_finite(), "{label}: non-finite");
        assert!(
            (a - b).abs() <= bound,
            "{label}: logit[{idx}] actual={a} expected={b} bound={bound}"
        );
    }
}

fn attach_seeded_vision_projector(model: Model) -> Model {
    let hidden = model.config.hidden_size;
    let patch_dim = PATCH_SIZE * PATCH_SIZE * RGB_CHANNELS;
    let weights: Vec<f32> = (0..(hidden * patch_dim))
        .map(|i| {
            let rem = f32::from(u16::try_from((i * 19 + 7) % 97).expect("fits u16"));
            (rem - 48.0) * 0.01
        })
        .collect();
    let bias: Vec<f32> = (0..hidden)
        .map(|i| f32::from(u16::try_from(i % 251).expect("fits u16")) * 0.005)
        .collect();
    let projector = VisionPatchProjector::new(PATCH_SIZE, hidden, weights, Some(bias))
        .expect("construct VisionPatchProjector");
    model.with_vision_projector(projector)
}

fn build_hybrid_multimodal_gpu_model(device: Arc<dyn ComputeDevice>) -> Model {
    let cfg = ModelConfig::from_json_str(&TinyModelSpec::default().config_json_string())
        .expect("parse TinyModelSpec");
    let mut model = build_seeded_random_model(device, &cfg, SEED_HYBRID_MM);
    let zero_like = |q: &QuantLinear| {
        QuantLinear::zeros_with_group_size(q.in_features, q.out_features, q.group_size)
    };
    for layer in &mut model.layers {
        if let MlpModule::Moe(moe) = &mut layer.mlp {
            for e in &mut moe.experts {
                e.up_proj = zero_like(&e.up_proj);
                e.gate_proj = zero_like(&e.gate_proj);
                e.down_proj = zero_like(&e.down_proj);
            }
        }
    }
    attach_seeded_vision_projector(model)
}

fn build_gqa_multimodal_gpu_model(device: Arc<dyn ComputeDevice>) -> Model {
    let base = ModelConfig::from_json_str(&TinyModelSpec::default().config_json_string())
        .expect("parse TinyModelSpec");
    let mut spec = base.to_spec();
    spec.layers.truncate(GQA_LAYERS);
    spec.attn_cfgs = vec![AttentionSpec::Gqa(GqaSpec {
        q_heads: HeadCount::new(GQA_HEADS),
        kv_heads: HeadCount::new(GQA_HEADS),
        head_dim: GQA_HEAD_DIM,
        qkv_bias: false,
        qk_norm: None,
        sliding_window: None,
        logit_softcap: None,
        attn_output_gate: false,
        rope_mode: GqaRopeMode::Rotary,
    })];
    for layer in &mut spec.layers {
        layer.attention = AttentionKind::Gqa;
        layer.attn_cfg = CfgIdx::new(0);
        layer.mlp = MlpKind::Dense;
        layer.mlp_cfg = CfgIdx::new(0);
    }
    let mut cfg = ModelConfig::from_spec(&spec);
    cfg.max_position_embeddings = MLA_MAX_SEQ_LEN;
    let model = build_seeded_random_model(device, &cfg, SEED_GQA_MM);
    attach_seeded_vision_projector(model)
}

fn build_two_image_plan_with_text(
    ids: Vec<u32>,
    cuts: [u32; 4],
    coords: Option<Vec<[u32; 3]>>,
) -> PromptPlan {
    let grid = MediaGrid::new(1, GRID_SIDE_2X2, GRID_SIDE_2X2);
    let slot = |d| MediaSlot::new(d, MediaKind::Image, grid, MediaSource::StoreRef(d));
    let mseg = |s| PlanSegment::Media {
        slot: MediaSlotId::new(s),
        kind: MediaKind::Image,
        grid,
    };
    let segments = vec![
        PlanSegment::Text { ids: 0..cuts[0] },
        mseg(0),
        PlanSegment::Text {
            ids: cuts[0]..cuts[1],
        },
        mseg(1),
        PlanSegment::Text {
            ids: cuts[2]..cuts[3],
        },
    ];
    let positions = coords.map_or_else(
        || PositionPlan::compute_mrope(&segments),
        PositionPlan::MRope,
    );
    PromptPlan::new(
        ids,
        segments,
        vec![slot(TEST_DIGEST_IMAGE_A), slot(TEST_DIGEST_IMAGE_B)],
        positions,
    )
}

fn build_two_image_mrope_plan() -> PromptPlan {
    build_two_image_plan_with_text(MM_TEXT_TOKENS.to_vec(), [2, 4, 4, 6], None)
}

fn build_seeded_quant_linear(
    in_features: usize,
    out_features: usize,
    group_size: usize,
    seed: u64,
) -> Result<QuantLinear> {
    let mut dense = vec![0.0_f32; out_features * in_features];
    for (idx, val) in dense.iter_mut().enumerate() {
        let mix = seed
            .wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .rotate_left(17);
        let centered = f32::from((mix & 0xFF) as u8) - 127.5;
        *val = centered * 0.002;
    }
    let words_per_row = flm_quant::packed_row_words(in_features);
    let groups_per_row =
        flm_quant::num_groups(in_features, group_size).map_err(|e| Error::Quant(e.to_string()))?;
    let mut w_q = vec![0_u32; out_features * words_per_row];
    let mut scales = vec![bf16::ZERO; out_features * groups_per_row];
    let mut biases = vec![bf16::ZERO; out_features * groups_per_row];
    for (((row_f32, w_row), s_row), b_row) in dense
        .chunks_exact(in_features)
        .zip(w_q.chunks_exact_mut(words_per_row))
        .zip(scales.chunks_exact_mut(groups_per_row))
        .zip(biases.chunks_exact_mut(groups_per_row))
    {
        quantize_affine4_row_bf16(
            row_f32,
            group_size,
            Estimator::RoundToNearest,
            w_row,
            bytemuck::cast_slice_mut(s_row),
            bytemuck::cast_slice_mut(b_row),
        )?;
    }
    Ok(QuantLinear::new(
        in_features,
        out_features,
        group_size,
        w_q,
        scales,
        biases,
    ))
}

fn build_standard_mla_crossover_model(
    ctx: &Arc<dyn ComputeDevice>,
    dsa_topk: Option<u32>,
) -> Result<Model> {
    build_standard_mla_model_with_layers(ctx, dsa_topk, 1)
}

fn build_standard_mla_model_with_layers(
    ctx: &Arc<dyn ComputeDevice>,
    dsa_topk: Option<u32>,
    num_layers: usize,
) -> Result<Model> {
    let mla_spec = MlaSpec {
        q_lora_rank: MLA_Q_LORA_RANK,
        kv_lora_rank: MLA_KV_LORA_RANK,
        qk_nope_head_dim: MLA_QK_NOPE_DIM,
        qk_rope_head_dim: MLA_QK_ROPE_DIM,
        v_head_dim: MLA_V_HEAD_DIM,
        num_heads: HeadCount(MLA_NUM_HEADS),
    };
    let qlin = |inf: usize, outf: usize, seed: u64| {
        build_seeded_quant_linear(inf, outf, MLA_GROUP_SIZE, seed)
    };
    let mut plans = Vec::with_capacity(num_layers);
    let mut layers = Vec::with_capacity(num_layers);
    let q_dim = MLA_NUM_HEADS * MLA_QK_HEAD_DIM;
    let kv_b_dim = MLA_NUM_HEADS * (MLA_QK_NOPE_DIM + MLA_V_HEAD_DIM);
    let v_dim = MLA_NUM_HEADS * MLA_V_HEAD_DIM;
    for l in 0..num_layers {
        let s = (l as u64) * 0x1000;
        let mut mla = MlaAttention::from_spec(
            MlaProjections {
                q_a_proj: qlin(MLA_HIDDEN_SIZE, MLA_Q_LORA_RANK, 0xA101 + s)?,
                q_a_layernorm: RmsNorm::unity(MLA_Q_LORA_RANK),
                q_b_proj: qlin(MLA_Q_LORA_RANK, q_dim, 0xA102 + s)?,
                kv_a_proj_with_mqa: qlin(MLA_HIDDEN_SIZE, MLA_LATENT_CACHE_DIM, 0xA103 + s)?,
                kv_a_layernorm: RmsNorm::unity(MLA_KV_LORA_RANK),
                kv_b_proj: qlin(MLA_KV_LORA_RANK, kv_b_dim, 0xA104 + s)?,
                g_proj: Some(qlin(MLA_HIDDEN_SIZE, MLA_NUM_HEADS, 0xA105 + s)?),
                dense: qlin(v_dim, MLA_HIDDEN_SIZE, 0xA106 + s)?,
            },
            &mla_spec,
            MLA_ROPE_THETA,
        );
        assert!(mla.is_standard_dims());
        if let Some(index_topk) = dsa_topk {
            let ds = DsaSpec {
                index_n_heads: MLA_DSA_N_HEADS,
                index_head_dim: MLA_DSA_HEAD_DIM,
                index_topk,
            };
            mla.dsa_indexer = Some(DsaLightningIndexer::new(
                ds,
                qlin(MLA_Q_LORA_RANK, ds.query_total_dim(), 0xD5A1 + s)?,
                qlin(MLA_HIDDEN_SIZE, ds.key_dim(), 0xD5A2 + s)?,
                RmsNorm::unity(ds.key_dim()),
                qlin(MLA_HIDDEN_SIZE, MLA_DSA_N_HEADS as usize, 0xD5A3 + s)?,
                MLA_ROPE_THETA,
            ));
        }
        let mlp = DenseMlp::new(
            qlin(MLA_HIDDEN_SIZE, MLA_DENSE_INTERMEDIATE_SIZE, 0xB201 + s)?,
            qlin(MLA_HIDDEN_SIZE, MLA_DENSE_INTERMEDIATE_SIZE, 0xB202 + s)?,
            qlin(MLA_DENSE_INTERMEDIATE_SIZE, MLA_HIDDEN_SIZE, 0xB203 + s)?,
        );
        let plan = LayerPlan {
            layer_idx: LayerIdx::new(l),
            attention: AttentionKind::Mla,
            attn_cfg: CfgIdx::new(0),
            mlp: MlpKind::Dense,
            mlp_cfg: CfgIdx::new(0),
        };
        plans.push(plan);
        layers.push(DecoderLayer {
            layer_idx: LayerIdx::new(l),
            plan,
            input_layernorm: RmsNorm::unity(MLA_HIDDEN_SIZE),
            post_self_attn_layernorm: None,
            attention: AttentionModule::Mla(mla),
            post_attention_layernorm: RmsNorm::unity(MLA_HIDDEN_SIZE),
            post_feedforward_layernorm: None,
            mlp: MlpModule::Dense(Box::new(mlp)),
            prerouter: None,
        });
    }
    let cfg = ModelConfig {
        hidden_size: MLA_HIDDEN_SIZE,
        num_hidden_layers: num_layers,
        vocab_size: MLA_VOCAB_SIZE,
        max_position_embeddings: MLA_MAX_SEQ_LEN,
        num_attention_heads: MLA_NUM_HEADS,
        qk_head_dim: MLA_QK_HEAD_DIM,
        qk_nope_head_dim: MLA_QK_NOPE_DIM,
        qk_rope_head_dim: MLA_QK_ROPE_DIM,
        rotary_dim: MLA_QK_ROPE_DIM,
        v_head_dim: MLA_V_HEAD_DIM,
        kv_lora_rank: MLA_KV_LORA_RANK,
        q_lora_rank: MLA_Q_LORA_RANK,
        rope_theta: MLA_ROPE_THETA,
        ..ModelConfig::from_json_str(MLA_TEST_CONFIG_JSON)?
    };
    let embed = build_seeded_quant_linear(MLA_HIDDEN_SIZE, MLA_VOCAB_SIZE, MLA_GROUP_SIZE, 0xC301)?;
    let lm_head =
        build_seeded_quant_linear(MLA_HIDDEN_SIZE, MLA_VOCAB_SIZE, MLA_GROUP_SIZE, 0xC302)?;
    Ok(Model::new(
        Arc::clone(ctx),
        cfg,
        plans,
        embed,
        layers,
        RmsNorm::unity(MLA_HIDDEN_SIZE),
        lm_head,
    ))
}

fn prefill_fresh(
    model: &Model,
    tokens: &[u32],
    chunk: Option<PrefillChunkSize>,
) -> Result<(SessionState, Vec<f32>)> {
    let mut state = SessionState::for_model(model);
    let mut logits = vec![0.0_f32; model.config.vocab_size];
    prefill(model, tokens, &mut state, chunk, &mut logits)?;
    Ok((state, logits))
}

fn verify_gpu_resident_multimodal_on_model(model: &Arc<Model>, label: &str) -> Result<()> {
    let plan = build_two_image_mrope_plan();
    let img_side = usize::from(GRID_SIDE_2X2) * PATCH_SIZE;
    let n_pix = img_side * img_side * RGB_CHANNELS;
    let rgb_a: Vec<f32> = (0..n_pix)
        .map(|i| (f32::from(u16::try_from(i % 257).expect("u16")) * 0.09).sin() * 0.4)
        .collect();
    let rgb_b: Vec<f32> = (0..n_pix)
        .map(|i| (f32::from(u16::try_from(i % 263).expect("u16")) * 0.13).cos() * 0.4)
        .collect();
    let projector = model.vision_projector.as_ref().expect("projector");
    let emb_a = projector
        .project(&rgb_a, img_side, img_side)
        .expect("proj A");
    let emb_b = projector
        .project(&rgb_b, img_side, img_side)
        .expect("proj B");
    let media_embeddings: [&[f32]; 2] = [emb_a.as_slice(), emb_b.as_slice()];

    let mut cpu_state = SessionState::for_model(model);
    cpu_state.force_cpu = true;
    let mut cpu_logits = vec![0.0_f32; model.config.vocab_size];
    with_exact_f32_activations(|| {
        prefill_plan_with_media(
            model,
            &plan,
            &media_embeddings,
            &mut cpu_state,
            None,
            &mut cpu_logits,
        )
    })?;
    let expected_step = (plan.max_position() as usize) + 1;
    assert_eq!(cpu_state.step, expected_step);

    reset_gpu_multimodal_prefill_call_count();
    reset_device_readbacks_total();
    let mut gpu_state = SessionState::for_model(model);
    let mut gpu_logits = vec![0.0_f32; model.config.vocab_size];
    prefill_plan_with_media(
        model,
        &plan,
        &media_embeddings,
        &mut gpu_state,
        None,
        &mut gpu_logits,
    )?;
    assert_eq!(gpu_multimodal_prefill_call_count(), 1);
    assert_eq!(device_readbacks_total(), 0);
    assert_eq!(gpu_state.device_state_dirty, DeviceSyncState::Dirty);
    assert_eq!(gpu_state.step, expected_step);
    for layer_state in &gpu_state.model_state.layers {
        match layer_state {
            LayerState::Mla(kv) => {
                assert!(
                    kv.entries
                        .iter()
                        .all(|e| e.latent.is_empty() && e.k_pe.is_empty())
                );
                assert_eq!(kv.len(), plan.len());
            }
            LayerState::Gqa(kv) => {
                assert!(kv.k.is_empty() && kv.v.is_empty());
                assert_eq!(kv.len(), plan.len());
            }
            LayerState::Kda { .. } | LayerState::Mamba2(_) | LayerState::Rwkv7(_) => {}
        }
    }
    assert_logits_close(&gpu_logits, &cpu_logits, PARITY_TOL_MM, label);

    let mut temp_state = SessionState::for_model(model);
    let gpu_handle = temp_state.ensure_gpu_state(model)?;
    let readback_counter = Arc::new(AtomicUsize::new(0));
    let mut wrapped_tensors = Vec::with_capacity(2);
    for raw_rgb in [&rgb_a, &rgb_b] {
        let raw_t = projector
            .project_tensor_gpu(&gpu_handle.kernels, raw_rgb, img_side, img_side)
            .expect("GPU proj");
        let storage = Arc::new(ReadbackCountingBuffer {
            inner: Arc::clone(&raw_t.storage),
            readbacks: Arc::clone(&readback_counter),
        });
        wrapped_tensors.push(GpuTensor { storage, ..raw_t });
    }
    let tensor_refs: Vec<&GpuTensor> = wrapped_tensors.iter().collect();
    let mut direct_gpu_state = SessionState::for_model(model);
    let mut direct_gpu_logits = vec![0.0_f32; model.config.vocab_size];
    prefill_plan_with_gpu_media(
        model,
        &plan,
        &tensor_refs,
        &mut direct_gpu_state,
        None,
        &mut direct_gpu_logits,
    )?;
    assert_eq!(readback_counter.load(Ordering::SeqCst), 0);
    assert_eq!(direct_gpu_state.step, expected_step);
    assert_logits_close(&direct_gpu_logits, &gpu_logits, 1e-6, label);

    let mrope_gpu_logits =
        eval_mrope(model, &plan, &tensor_refs, MROPE_TEST_SECTIONS, None, false)?;
    assert_eq!(readback_counter.load(Ordering::SeqCst), 0);
    assert!(mrope_gpu_logits.iter().all(|v| v.is_finite()));

    let tok: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());
    let mm_engine = Engine::new(Arc::clone(model), tok, GenerationConfig::default())?;
    let mut eng_state = SessionState::for_model(model);
    let mut eng_logits = vec![0.0_f32; model.config.vocab_size];
    mm_engine.prefill_plan_with_media(
        &plan,
        &media_embeddings,
        &mut eng_state,
        None,
        &mut eng_logits,
    )?;
    assert_logits_close(&eng_logits, &gpu_logits, 1e-6, label);

    for _ in 0..DECODE_FOLLOWUP_STEPS {
        let next_tok = argmax_token(&cpu_logits);
        with_exact_f32_activations(|| {
            decode_step(model, next_tok, &mut cpu_state, &mut cpu_logits)
        })?;
        decode_step(model, next_tok, &mut gpu_state, &mut gpu_logits)?;
        decode_step(
            model,
            next_tok,
            &mut direct_gpu_state,
            &mut direct_gpu_logits,
        )?;
        assert_logits_close(&gpu_logits, &cpu_logits, PARITY_TOL_MM, label);
        assert_logits_close(&direct_gpu_logits, &cpu_logits, PARITY_TOL_MM, label);
    }
    Ok(())
}

fn build_161_token_mrope_plan(vocab_size: usize, coords: Vec<[u32; 3]>) -> PromptPlan {
    assert_eq!(coords.len(), MROPE_LONG_TOTAL_TOKENS);
    let ids: Vec<u32> = (0..MROPE_LONG_TEXT_TOKENS)
        .map(|i| u32::try_from((i * 13 + 5) % vocab_size.max(2)).expect("u32"))
        .collect();
    let end = u32::try_from(MROPE_LONG_TEXT_TOKENS).expect("u32");
    build_two_image_plan_with_text(ids, [60, 130, 130, end], Some(coords))
}

fn base_non_collinear_161_coords() -> Vec<[u32; 3]> {
    (0..MROPE_LONG_TOTAL_TOKENS)
        .map(|idx| {
            let i = u32::try_from(idx).expect("u32");
            if idx < 128 {
                [i * 2 + 1, (i * 5 + 3) % 29, (i * 7 + 11) % 31]
            } else if idx < 160 {
                [i * 2 + 10, (i * 11 + 17) % 37 + 40, (i * 13 + 19) % 41 + 50]
            } else {
                [350, 93, 107]
            }
        })
        .collect()
}

fn eval_mrope(
    model: &Model,
    plan: &PromptPlan,
    media: &[&GpuTensor],
    sections: [u32; 3],
    chunk: Option<usize>,
    force_cpu: bool,
) -> Result<Vec<f32>> {
    let mut st = SessionState::for_model(model);
    st.force_cpu = force_cpu;
    let mut out = vec![0.0_f32; model.config.vocab_size];
    let cs = chunk.map(PrefillChunkSize::new).transpose()?;
    if force_cpu {
        with_exact_f32_activations(|| {
            prefill_plan_with_gpu_media_mrope(
                model,
                plan,
                media,
                Some(sections),
                &mut st,
                cs,
                &mut out,
            )
        })?;
    } else {
        prefill_plan_with_gpu_media_mrope(
            model,
            plan,
            media,
            Some(sections),
            &mut st,
            cs,
            &mut out,
        )?;
    }
    Ok(out)
}

fn verify_long_mrope(model: &Model, sections: [u32; 3], is_mla: bool, label: &str) -> Result<()> {
    let img_side = usize::from(GRID_SIDE_2X2) * PATCH_SIZE;
    let projector = model.vision_projector.as_ref().expect("projector");
    let mut temp_state = SessionState::for_model(model);
    let gpu_h = temp_state.ensure_gpu_state(model)?;
    let n_pix = img_side * img_side * RGB_CHANNELS;
    let rgb_a: Vec<f32> = (0..n_pix)
        .map(|i| (f32::from(u16::try_from(i % 251).expect("u16")) * 0.11).sin() * 0.35)
        .collect();
    let rgb_b: Vec<f32> = (0..n_pix)
        .map(|i| (f32::from(u16::try_from(i % 241).expect("u16")) * 0.17).cos() * 0.35)
        .collect();
    let t_a = projector
        .project_tensor_gpu(&gpu_h.kernels, &rgb_a, img_side, img_side)
        .expect("proj A");
    let t_b = projector
        .project_tensor_gpu(&gpu_h.kernels, &rgb_b, img_side, img_side)
        .expect("proj B");
    let media_refs: [&GpuTensor; 2] = [&t_a, &t_b];

    let coords = base_non_collinear_161_coords();
    let plan = build_161_token_mrope_plan(model.config.vocab_size, coords.clone());
    let run = |p: &PromptPlan, c: Option<usize>, cpu: bool| {
        eval_mrope(model, p, &media_refs, sections, c, cpu)
    };
    let cpu_ref = run(&plan, None, true)?;
    let gpu_256 = run(&plan, Some(MROPE_CHUNK_256), false)?;
    reset_batched_gqa_blocks_total();
    reset_batched_mla_blocks_total();
    let gpu_160 = run(&plan, Some(MROPE_CHUNK_160), false)?;
    let blocks = if is_mla {
        batched_mla_blocks_total()
    } else {
        batched_gqa_blocks_total()
    };
    assert_eq!(
        blocks,
        (model.layers.len() as u64) * EXPECTED_BLOCKS_160_PLUS_1_PER_LAYER
    );
    let gpu_64 = run(&plan, Some(MROPE_CHUNK_64), false)?;

    assert_mrope_parity(&gpu_256, &cpu_ref, label);
    assert_mrope_parity(&gpu_160, &cpu_ref, label);
    assert_mrope_parity(&gpu_160, &gpu_256, label);
    assert_mrope_parity(&gpu_64, &cpu_ref, label);

    let mut sub0_coords = coords.clone();
    for c in sub0_coords.iter_mut().take(32) {
        c[1] += 9;
        c[2] += 13;
    }
    let sub0_plan = build_161_token_mrope_plan(model.config.vocab_size, sub0_coords);
    let gpu_sub0 = run(&sub0_plan, Some(MROPE_CHUNK_256), false)?;
    assert!(max_abs_diff_and_cosine(&gpu_sub0, &gpu_256).0 > MROPE_MIN_SENSITIVITY_DELTA);

    let mut tail_coords = coords;
    tail_coords[MROPE_LONG_TOTAL_TOKENS - 1][1] += 7;
    tail_coords[MROPE_LONG_TOTAL_TOKENS - 1][2] += 11;
    let tail_plan = build_161_token_mrope_plan(model.config.vocab_size, tail_coords);
    let gpu_tail = run(&tail_plan, Some(MROPE_CHUNK_160), false)?;
    assert!(max_abs_diff_and_cosine(&gpu_tail, &gpu_160).0 > MROPE_MIN_SENSITIVITY_DELTA);

    let text_coords: Vec<[u32; 3]> = (0..8u32).map(|i| [i, i * 3 + 2, i * 5 + 4]).collect();
    let txt_plan = PromptPlan::new(
        vec![3, 7, 11, 15, 19, 23, 27, 31],
        vec![PlanSegment::Text { ids: 0..8 }],
        vec![],
        PositionPlan::MRope(text_coords),
    );
    let txt_cpu = eval_mrope(model, &txt_plan, &[], sections, Some(4), true)?;
    let txt_gpu = eval_mrope(model, &txt_plan, &[], sections, Some(4), false)?;
    assert_mrope_parity(&txt_gpu, &txt_cpu, label);
    let bad_linear = PromptPlan::from_tokens(vec![3, 7, 11, 15]);
    assert!(eval_mrope(model, &bad_linear, &[], sections, None, true).is_err());
    assert!(eval_mrope(model, &bad_linear, &[], sections, None, false).is_err());
    Ok(())
}

#[test]
fn test_deliverable_1_gpu_resident_multimodal_prefill_zero_host_bounce_and_mrope_parity()
-> Result<()> {
    let _guard = flm_testkit::gpu::serial_guard();
    let Some(device) = acquire_vulkan_device() else {
        return Ok(());
    };
    set_decode_replay_enabled(false);

    let hybrid_model = Arc::new(build_hybrid_multimodal_gpu_model(Arc::clone(&device)));
    verify_gpu_resident_multimodal_on_model(&hybrid_model, "Hybrid KDA+MLA GPU Multimodal")?;

    let gqa_model = Arc::new(build_gqa_multimodal_gpu_model(Arc::clone(&device)));
    verify_gpu_resident_multimodal_on_model(&gqa_model, "GQA 3D M-RoPE GPU Multimodal")?;
    verify_long_mrope(&gqa_model, MROPE_TEST_SECTIONS, false, "GQA 161-tok M-RoPE")?;

    let mla_mm =
        attach_seeded_vision_projector(build_standard_mla_model_with_layers(&device, None, 2)?);
    verify_long_mrope(&mla_mm, MROPE_MLA_SECTIONS, true, "MLA 161-tok M-RoPE")?;

    set_decode_replay_enabled(true);
    Ok(())
}

fn verify_persistent_lockstep_scratch(model: &Model) -> Result<()> {
    let vocab_size = model.config.vocab_size;
    let lock_prompts: [&[u32]; LOCKSTEP_M4] = [
        &[3, 11, 19, 7],
        &[5, 13, 23, 9, 17, 29],
        &[2, 7, 15, 31, 4, 12, 21, 8],
        &[6, 14, 22, 30, 18],
    ];
    let mut lock_states = Vec::with_capacity(LOCKSTEP_M4);
    let mut ser_states = Vec::with_capacity(LOCKSTEP_M4);
    for prompt in lock_prompts {
        lock_states.push(prefill_fresh(model, prompt, None)?.0);
        ser_states.push(prefill_fresh(model, prompt, None)?.0);
    }

    reset_lockstep_scratch_allocations_total();
    let run_lockstep_wave =
        |states: &mut [SessionState], active_m: usize, tok_base: u32| -> Result<Vec<Vec<f32>>> {
            let mut out_bufs = vec![vec![0.0_f32; vocab_size]; active_m];
            let mut slots: Vec<HeterogeneousBranchSlot<'_>> = states
                .iter_mut()
                .take(active_m)
                .zip(out_bufs.iter_mut())
                .enumerate()
                .map(|(branch_idx, (st, out_logits))| {
                    let pos = u32::try_from(st.step).expect("step fits u32");
                    let token = tok_base + u32::try_from(branch_idx).expect("branch fits u32");
                    HeterogeneousBranchSlot {
                        branch_idx,
                        token,
                        pos_offset: pos,
                        seq_len: pos,
                        state: st,
                        out_logits,
                    }
                })
                .collect();
            let metrics = decode_step_heterogeneous_lockstep(
                model,
                &mut slots,
                PositionVectorMode::HeterogeneousVector,
            )?;
            assert_eq!(metrics.execution, LockstepExecution::BatchedGpuAllWeights);
            Ok(out_bufs)
        };

    for step_idx in 0..LOCKSTEP_WARM_STEPS {
        let tok_base = u32::try_from(10 + step_idx * 3).expect("u32");
        let out_bufs = run_lockstep_wave(&mut lock_states, LOCKSTEP_M3, tok_base)?;
        assert_eq!(lockstep_scratch_allocations_total(), 1);
        for (slot_i, (s_ser, got)) in ser_states
            .iter_mut()
            .take(LOCKSTEP_M3)
            .zip(&out_bufs)
            .enumerate()
        {
            let mut want = vec![0.0_f32; vocab_size];
            decode_step(
                model,
                tok_base + u32::try_from(slot_i).expect("u32"),
                s_ser,
                &mut want,
            )?;
            let max_d = f64::from(max_abs_diff_and_cosine(got, &want).0);
            assert!(max_d <= TOL_QMV_CPU_GPU_F32);
        }
    }

    for warm_m4 in 0..2usize {
        let tok_base = u32::try_from(30 + warm_m4 * 4).expect("tok_base fits u32");
        let out_m4 = run_lockstep_wave(&mut lock_states, LOCKSTEP_M4, tok_base)?;
        assert_eq!(out_m4.len(), LOCKSTEP_M4);
        assert_eq!(lockstep_scratch_allocations_total(), 2);
    }
    Ok(())
}

#[test]
fn test_deliverable_3_persistent_scratch_and_single_pass_m_plus_1_speculative_verify() -> Result<()>
{
    let _guard = flm_testkit::gpu::serial_guard();
    let Some(device) = acquire_vulkan_device() else {
        return Ok(());
    };
    set_decode_replay_enabled(false);

    let spec = TinyModelSpec {
        num_layers: HYBRID_LAYERS,
        ..TinyModelSpec::default()
    };
    let mut cfg = ModelConfig::from_json_str(&spec.config_json_string())?;
    cfg.eos_token_id = flm_common::types::TokenId::new(NON_EOS_SENTINEL);
    let model = Arc::new(build_seeded_random_model(device, &cfg, SEED_SPEC_HYBRID));
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());
    let engine = Engine::new(Arc::clone(&model), tokenizer, GenerationConfig::default())?;

    verify_persistent_lockstep_scratch(&model)?;

    // Part B: Single-pass `M = k + 1` deferred-frontier GPU verify (`1` submission/round, `0` trailing decode_step)
    let (mut serial_state, mut serial_logits) = prefill_fresh(&model, &SPEC_PROMPT, None)?;
    let mut oracle_tokens = Vec::with_capacity(SPEC_STREAM_TOKENS + 4);
    let mut cur_tok = argmax_token(&serial_logits);
    oracle_tokens.push(cur_tok);
    for _ in 0..(SPEC_STREAM_TOKENS + 2) {
        decode_step(&model, cur_tok, &mut serial_state, &mut serial_logits)?;
        cur_tok = argmax_token(&serial_logits);
        oracle_tokens.push(cur_tok);
    }

    let greedy = SamplingOptions {
        greedy: true,
        temperature: 0.0,
        ..SamplingOptions::default()
    };
    let (mut m_plus_1_state, mut m_plus_1_logits) = prefill_fresh(&model, &SPEC_PROMPT, None)?;
    let mut frontier_tok = argmax_token(&m_plus_1_logits);
    let mut emitted_seq = vec![frontier_tok];
    let mut metrics = SpeculativeMetrics::default();

    reset_gpu_speculative_verify_scratch_allocations_total();
    let o = &oracle_tokens;
    let wrong_a = if o[6] == 1 { 2 } else { 1 };
    let wrong_b = if o[7] == 3 { 4 } else { 3 };
    let rounds = [
        ([o[1], o[2], o[3]], SPEC_DRAFT_K),
        ([o[5], wrong_a, wrong_b], 1),
        ([o[7], o[8], o[9]], SPEC_DRAFT_K),
    ];
    let t_spec_start = Instant::now();
    for (drafts, want_accepted) in rounds {
        let out = execute_speculative_round_m_plus_1_with_probs(
            &model,
            (frontier_tok, &drafts, &[Some(1.0); SPEC_DRAFT_K]),
            &mut m_plus_1_state,
            &mut m_plus_1_logits,
            &greedy,
            &mut metrics,
        )?;
        assert_eq!(submissions_last_step(), SINGLE_SUBMISSION);
        assert_eq!(out.round.drafts_accepted, want_accepted);
        assert_eq!(gpu_speculative_verify_scratch_allocations_total(), 1);
        emitted_seq.extend_from_slice(&out.round.tokens);
        frontier_tok = out.next_frontier_tok;
    }
    eprintln!(
        "[L180.E Speculative M=k+1 Telemetry] rounds=3 k={SPEC_DRAFT_K} total_us={} submissions_per_round=1 scratch_allocs=1",
        t_spec_start.elapsed().as_micros()
    );
    assert_eq!(emitted_seq, &oracle_tokens[..emitted_seq.len()]);

    let (gen_session, gen_init_logits) = prefill_fresh(&model, &SPEC_PROMPT, None)?;
    reset_gpu_speculative_verify_scratch_allocations_total();
    let drafter = Box::new(ScriptedMixedDrafter {
        oracle_tokens: oracle_tokens.clone(),
        prompt_len: SPEC_PROMPT.len(),
        round_counter: 0,
    });
    let mut spec_gen = SpeculativeTokenGenerator::new(
        &engine,
        gen_session,
        gen_init_logits,
        SpeculativeExecutionParams {
            drafter,
            max_k: SPEC_DRAFT_K,
            sampling_options: greedy,
            eos_id: NON_EOS_SENTINEL,
            max_gen: SPEC_STREAM_TOKENS,
        },
    );
    let first_tok = spec_gen.next().expect("first token present")?;
    assert_eq!(first_tok, oracle_tokens[0]);
    assert!(spec_gen.pending_frontier_token().is_some());
    let rest_tokens: Vec<u32> = spec_gen.by_ref().collect::<Result<Vec<u32>>>()?;
    let mut all_streamed = vec![first_tok];
    all_streamed.extend(rest_tokens);
    assert_eq!(all_streamed, &oracle_tokens[..SPEC_STREAM_TOKENS]);
    assert_eq!(spec_gen.pending_frontier_token(), None);
    assert_eq!(
        spec_gen.session().step,
        SPEC_PROMPT.len() + SPEC_STREAM_TOKENS
    );
    assert_eq!(gpu_speculative_verify_scratch_allocations_total(), 1);

    set_decode_replay_enabled(true);
    Ok(())
}

fn verify_mla_crossover_case(
    device: &Arc<dyn ComputeDevice>,
    dsa_topk: Option<u32>,
    prompt_len: usize,
    expect_expanded_blocks: u64,
    expect_sparse_waves: u64,
    label: &str,
) -> Result<()> {
    let _mode_guard = PrefillModeResetGuard;
    assert!(prompt_len >= MLA_CROSSOVER_QUERY_COUNT);
    let model = build_standard_mla_crossover_model(device, dsa_topk)?;
    let prompt: Vec<u32> = (0..prompt_len)
        .map(|i| u32::try_from((i * 7 + 3) % MLA_VOCAB_SIZE).unwrap_or(1))
        .collect();
    let chunk_size = PrefillChunkSize::new(MLA_PREFILL_CHUNK)?;

    // Reference: PerTokenReference
    flm_engine::prefill::set_prefill_attention_mode(PrefillAttentionMode::PerTokenReference);
    let t_ref = Instant::now();
    let (mut ref_state, mut ref_logits) = prefill_fresh(&model, &prompt, Some(chunk_size))?;
    let ref_us = t_ref.elapsed().as_micros();

    // Batched: BatchedAttention (triggers ExpandedDense crossover + wave-batched DSA)
    flm_engine::prefill::set_prefill_attention_mode(PrefillAttentionMode::BatchedAttention);
    reset_batched_mla_expanded_blocks_total();
    reset_batched_dsa_sparse_waves_total();
    let t_bat = Instant::now();
    let (mut bat_state, mut bat_logits) = prefill_fresh(&model, &prompt, Some(chunk_size))?;
    let bat_us = t_bat.elapsed().as_micros();
    eprintln!(
        "[L180.E MLA Crossover Telemetry] case=\"{label}\" T={prompt_len} expanded_blocks={} sparse_waves={} per_token_us={ref_us} batched_expanded_us={bat_us}",
        batched_mla_expanded_blocks_total(),
        batched_dsa_sparse_waves_total()
    );

    assert!(
        batched_mla_expanded_blocks_total() >= expect_expanded_blocks,
        "{label}"
    );
    if expect_sparse_waves == 0 {
        assert_eq!(batched_dsa_sparse_waves_total(), 0, "{label}");
    } else {
        assert!(
            batched_dsa_sparse_waves_total() >= expect_sparse_waves,
            "{label}"
        );
    }
    assert_logits_close(&bat_logits, &ref_logits, PARITY_TOL_MLA_REL, label);

    let next_tok = argmax_token(&ref_logits);
    decode_step(&model, next_tok, &mut ref_state, &mut ref_logits)?;
    decode_step(&model, next_tok, &mut bat_state, &mut bat_logits)?;
    assert_logits_close(&bat_logits, &ref_logits, PARITY_TOL_MLA_REL, label);
    Ok(())
}

#[test]
fn test_deliverable_4_mla_t170_expanded_crossover_with_and_without_dsa_plus_batched_moe_router()
-> Result<()> {
    let _guard = flm_testkit::gpu::serial_guard();
    let Some(device) = acquire_vulkan_device() else {
        return Ok(());
    };
    set_decode_replay_enabled(false);

    let b_exp = EXPECTED_EXPANDED_BLOCKS_180;
    let w_hyb = EXPECTED_SPARSE_WAVES_24_ROWS;
    verify_mla_crossover_case(&device, None, MLA_T_CROSSOVER_DENSE, b_exp, 0, "MLA T=180")?;
    verify_mla_crossover_case(
        &device,
        Some(MLA_DSA_DENSE_TOPK),
        MLA_T_CROSSOVER_DENSE,
        b_exp,
        0,
        "MLA DSA256",
    )?;
    verify_mla_crossover_case(
        &device,
        Some(MLA_DSA_HYBRID_TOPK),
        MLA_T_CROSSOVER_HYBRID,
        b_exp,
        w_hyb,
        "MLA DSA176",
    )?;

    // 4. Batched GPU MoE router (`gemm_f32` + concurrent `router_topk_group_select` wave across all M rows)
    let _mode_guard = PrefillModeResetGuard;
    let moe_cfg = ModelConfig::from_json_str(&TinyModelSpec::default().config_json_string())?;
    let moe_model = build_seeded_random_model(device, &moe_cfg, SEED_MOE_ROUTER);
    let moe_prompt: Vec<u32> = (0..MOE_ROUTER_PROMPT_LEN)
        .map(|i| u32::try_from((i * 11 + 5) % moe_cfg.vocab_size).unwrap_or(1))
        .collect();
    let moe_chunk = PrefillChunkSize::new(MOE_PREFILL_CHUNK)?;

    flm_engine::prefill::set_prefill_attention_mode(PrefillAttentionMode::PerTokenReference);
    let (_, ref_moe_logits) = prefill_fresh(&moe_model, &moe_prompt, Some(moe_chunk))?;
    flm_engine::prefill::set_prefill_attention_mode(PrefillAttentionMode::BatchedAttention);
    reset_batched_router_chunks_total();
    let (_, bat_moe_logits) = prefill_fresh(&moe_model, &moe_prompt, Some(moe_chunk))?;
    assert!(batched_router_chunks_total() > 0);
    assert_logits_close(
        &bat_moe_logits,
        &ref_moe_logits,
        PARITY_TOL_MM,
        "Batched MoE Router",
    );

    set_decode_replay_enabled(true);
    Ok(())
}
