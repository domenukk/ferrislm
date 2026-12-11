// verification-level: V5
//! Gate-R behavioral parity tests for Track `L203.G` (native Vulkan/`wgpu` GPU execution of
//! sharded Gemma-4 `layer_range` stages with `PLE`, intra-/cross-shard `kv_shared_from` donor KV
//! propagation, mixed `Affine8` + `Affine4` weights, checkpoint restore, and post-upload host
//! `Affine8` `RepackedTiles` trimming).

#![forbid(unsafe_code)]

use std::sync::Arc;

use fast_rands::{Rand as _, RomuDuoJrRand};
use flm_common::{
    AttentionKind, CfgIdx, KvPrecision, LayerIdx, LayerPlan, MlpKind, Result,
    policy::{MemoryConfig, MemoryPressure},
    spec::{FULL_ROTARY_FACTOR, RopeStyle},
};
use flm_engine::{
    ModelConfig, SessionState,
    device::{
        DevicePlacementPlan, DevicePreference, LayerRange, LayerRangeExecutor, LayerRangePipeline,
        LocalLayerRangeExecutor, RemoteLayerRangeRequest, SplitMode,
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
};
use flm_quant::{Estimator, quantize_affine8};
use flm_testkit::gpu;
use gpu_compute::ComputeDevice;

const NUM_LAYERS: usize = 4;
const HIDDEN_DIM: usize = 64;
const INTERMEDIATE_DIM: usize = 64;
const VOCAB_SIZE: usize = 64;
const QUANT_GROUP_SIZE: usize = 64;
const PLE_DIM: usize = 64;
const NUM_HEADS: usize = 2;
const NUM_KV_HEADS: usize = 1;
const SLIDING_HEAD_DIM: usize = 64;
const FULL_HEAD_DIM: usize = 128;
const SLIDING_WINDOW: usize = 16;
const MAX_POS_EMBEDDINGS: usize = 128;
const RMS_EPS: f32 = 1.0e-5;
const FINAL_SOFTCAP: f32 = 30.0;
const LAYER_SCALARS: [f32; NUM_LAYERS] = [0.95, 1.05, 0.90, 1.10];
const GPU_PARITY_TOL: f32 = 1.0e-2;
const SHARD_VS_SINGLE_GPU_TOL: f32 = 1.0e-4;
const NON_VACUOUS_PLE_MIN_DIFF: f32 = 0.05;
const CHECKPOINT_SLOT_ID: u16 = 1;

fn cpu_forward_exact_f32(
    model: &Model,
    tokens: &[u32],
    state: &mut flm_model::model::ModelState,
    out_logits: &mut [f32],
) -> Result<()> {
    flm_quant::q8_act::with_exact_f32_activations(|| model.forward(tokens, state, out_logits))
}

fn try_context() -> Result<Option<Arc<dyn ComputeDevice>>> {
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

/// Builds a synthetic 4-layer mixed `Affine8` + `Affine4` Gemma-4 model on `dev`:
/// - Layer 0: sliding (`head_dim = 64`), owns KV (donor for layer 2)
/// - Layer 1: full (`head_dim = 128`, proportional RoPE `0.25`), owns KV (donor for layer 3)
/// - Layer 2: sliding (`head_dim = 64`), `kv_shared_from = Some(0)` with dead zero `k_proj`/`v_proj`
/// - Layer 3: full (`head_dim = 128`), `kv_shared_from = Some(1)` with dead zero `k_proj`/`v_proj`
/// - Non-zero PLE (`embed_tokens_per_layer`, `per_layer_model_projection`, per-layer `Affine8` gate & `Affine4` proj)
fn build_seeded_gemma4_model(dev: Arc<dyn ComputeDevice>, include_ple: bool) -> Result<Model> {
    let cfg_json = format!(
        r#"{{
            "architectures": ["Gemma4ForCausalLM"],
            "model_type": "gemma4_text",
            "hidden_size": {HIDDEN_DIM},
            "num_hidden_layers": {NUM_LAYERS},
            "vocab_size": {VOCAB_SIZE},
            "intermediate_size": {INTERMEDIATE_DIM},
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
            hidden_size: HIDDEN_DIM,
            intermediate_size: INTERMEDIATE_DIM,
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
        let seed_base = 0x2037_1000_u64 + (l as u64) * 0x100;
        let is_full = l % 2 == 1;
        let head_dim = if is_full {
            FULL_HEAD_DIM
        } else {
            SLIDING_HEAD_DIM
        };
        let kv_shared_from = match l {
            2 => Some(0),
            3 => Some(1),
            _ => None,
        };
        let plan = spec.layers.get(l).copied().unwrap_or_else(|| LayerPlan {
            layer_idx: LayerIdx::new(l),
            attention: AttentionKind::Gqa,
            attn_cfg: CfgIdx::new(u16::from(is_full)),
            mlp: MlpKind::Dense,
            mlp_cfg: CfgIdx::new(0),
        });
        plans.push(plan);

        let (k_proj, v_proj, k_norm) = if kv_shared_from.is_none() {
            (
                make_seeded_qlin_a4(NUM_KV_HEADS * head_dim, HIDDEN_DIM, seed_base + 2, 0.35),
                make_seeded_qlin_a8(NUM_KV_HEADS * head_dim, HIDDEN_DIM, seed_base + 3, 0.35)?,
                Some(make_seeded_norm(head_dim, seed_base + 12)),
            )
        } else {
            (
                QuantLinear::zeros_with_group_size(
                    HIDDEN_DIM,
                    NUM_KV_HEADS * head_dim,
                    QUANT_GROUP_SIZE,
                ),
                QuantLinear::zeros_with_group_size(
                    HIDDEN_DIM,
                    NUM_KV_HEADS * head_dim,
                    QUANT_GROUP_SIZE,
                ),
                None,
            )
        };
        let prop_factor = is_full.then_some(0.25);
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
                q_proj: make_seeded_qlin_a8(NUM_HEADS * head_dim, HIDDEN_DIM, seed_base + 1, 0.35)?,
                k_proj,
                v_proj,
                o_proj: make_seeded_qlin_a4(HIDDEN_DIM, NUM_HEADS * head_dim, seed_base + 4, 0.35),
                q_norm: Some(make_seeded_norm(head_dim, seed_base + 11)),
                k_norm,
            },
        )
        .with_gemma4_options(RMS_EPS, prop_factor);

        let mlp = DenseMlp::new(
            make_seeded_qlin_a8(INTERMEDIATE_DIM, HIDDEN_DIM, seed_base + 5, 0.35)?,
            make_seeded_qlin_a4(INTERMEDIATE_DIM, HIDDEN_DIM, seed_base + 6, 0.35),
            make_seeded_qlin_a4(HIDDEN_DIM, INTERMEDIATE_DIM, seed_base + 7, 0.35),
        )
        .with_geglu(true);

        layers.push(DecoderLayer {
            layer_idx: LayerIdx::new(l),
            plan,
            input_layernorm: make_seeded_norm(HIDDEN_DIM, seed_base + 13),
            post_self_attn_layernorm: None,
            attention: AttentionModule::Gqa(gqa),
            post_attention_layernorm: make_seeded_norm(HIDDEN_DIM, seed_base + 14),
            post_feedforward_layernorm: None,
            mlp: MlpModule::Dense(Box::new(mlp)),
            prerouter: None,
        });
        ext_layers.push(Gemma4LayerExt {
            pre_feedforward_layernorm: make_seeded_norm(HIDDEN_DIM, seed_base + 15),
            post_feedforward_layernorm: make_seeded_norm(HIDDEN_DIM, seed_base + 16),
            kv_shared_from,
            per_layer_input_gate: if include_ple {
                Some(make_seeded_qlin_a8(
                    PLE_DIM,
                    HIDDEN_DIM,
                    seed_base + 8,
                    0.45,
                )?)
            } else {
                None
            },
            per_layer_projection: include_ple
                .then(|| make_seeded_qlin_a4(HIDDEN_DIM, PLE_DIM, seed_base + 9, 0.45)),
            post_per_layer_input_norm: include_ple
                .then(|| make_seeded_norm(HIDDEN_DIM, seed_base + 17)),
            layer_scalar: Some(scalar),
        });
    }

    let embed_head = make_seeded_qlin_a4(VOCAB_SIZE, HIDDEN_DIM, 0x2037_9001, 0.40);
    let embed_scale = f32::from(
        u16::try_from(HIDDEN_DIM)
            .map_err(|err| flm_common::Error::Config(format!("hidden overflow: {err}")))?,
    )
    .sqrt();
    let per_layer_embed = if include_ple {
        Some(Gemma4PerLayerInput {
            ple_dim: PLE_DIM,
            num_layers: NUM_LAYERS,
            embed_tokens_per_layer: make_seeded_qlin_a4(
                VOCAB_SIZE,
                NUM_LAYERS * PLE_DIM,
                0x2037_9003,
                0.45,
            ),
            per_layer_model_projection: make_seeded_qlin_a8(
                NUM_LAYERS * PLE_DIM,
                HIDDEN_DIM,
                0x2037_9004,
                0.45,
            )?,
            per_layer_projection_norm: make_seeded_norm(PLE_DIM, 0x2037_9005),
        })
    } else {
        None
    };

    Ok(Model::new(
        dev,
        cfg,
        plans,
        embed_head.clone(),
        layers,
        make_seeded_norm(HIDDEN_DIM, 0x2037_9002),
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

/// Builds a sparse GPU worker shard serving only `[start..end)` with inactive placeholders
/// outside `[start..end)`, empty `word_embeddings`/`lm_head`, and `per_layer_embed = None`.
fn build_sparse_worker_model(
    dev: Arc<dyn ComputeDevice>,
    full: &Model,
    start: usize,
    end: usize,
    keep_head_and_ple: bool,
) -> Result<Model> {
    let mut worker = build_seeded_gemma4_model(dev, true)?;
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

/// Tolerance for 4-bit Gaussian `WhtKv4` sharded GPU logits vs unquantized `f32` CPU oracle.
const GPU_WHT_KV4_PARITY_TOL: f32 = 0.05;

fn assert_logits_match_tol(label: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    let mut max_diff = 0.0_f32;
    for (&g, &w) in got.iter().zip(want.iter()) {
        assert!(g.is_finite() && w.is_finite(), "{label}: non-finite logit");
        max_diff = max_diff.max((g - w).abs());
    }
    assert!(
        max_diff <= tol,
        "{label}: max_abs_diff {max_diff} exceeds {tol}"
    );
    assert_eq!(
        argmax_logits(got),
        argmax_logits(want),
        "{label}: greedy argmax diverged (got={}, want={})",
        argmax_logits(got),
        argmax_logits(want)
    );
}

fn assert_logits_match(label: &str, got: &[f32], want: &[f32]) {
    assert_logits_match_tol(label, got, want, GPU_PARITY_TOL);
}

fn verify_checkpoint_rollback_and_reset(
    cpu_full: &Model,
    policy: &flm_common::policy::ExecutionPolicy,
    ref_sess: &mut SessionState,
    ref_logits: &mut [f32],
    pipe: &mut LayerRangePipeline,
    pipe_logits: &mut [f32],
) -> Result<()> {
    // 3. Checkpoint save + divergent decode + checkpoint restore + resumed decode
    pipe.save_checkpoint_slot(CHECKPOINT_SLOT_ID)?;
    let saved_ref_state = ref_sess.model_state.clone();
    let saved_ref_logits = ref_logits.to_vec();
    let mut scratch_logits = vec![0.0_f32; VOCAB_SIZE];
    flm_quant::q8_act::with_exact_f32_activations(|| pipe.forward_step(57, &mut scratch_logits))?;
    assert!(
        pipe.load_checkpoint_slot(CHECKPOINT_SLOT_ID)?,
        "GPU Gemma-4 checkpoint slot restore must hit"
    );
    ref_sess.model_state = saved_ref_state;
    ref_logits.copy_from_slice(&saved_ref_logits);
    let post_ckpt_tok = argmax_logits(ref_logits);
    cpu_forward_exact_f32(
        cpu_full,
        &[post_ckpt_tok],
        &mut ref_sess.model_state,
        ref_logits,
    )?;
    flm_quant::q8_act::with_exact_f32_activations(|| {
        pipe.forward_step(post_ckpt_tok, pipe_logits)
    })?;
    let tol = if policy.quant.kv == KvPrecision::WhtKv4 {
        GPU_WHT_KV4_PARITY_TOL
    } else {
        GPU_PARITY_TOL
    };
    assert_logits_match_tol(
        "GPU 2-shard post-checkpoint decode",
        pipe_logits,
        ref_logits,
        tol,
    );

    // 4. Mid-sequence rollback to seq_pos = 3 + branched multi-token + decode continuation
    let rollback_pos = 3_usize;
    for (l_idx, ls) in ref_sess.model_state.layers.iter_mut().enumerate() {
        let is_shared = cpu_full
            .gemma4_ext
            .as_deref()
            .and_then(|ext| ext.layers.get(l_idx))
            .is_some_and(|le| le.kv_shared_from.is_some());
        if !is_shared {
            ls.truncate_to(rollback_pos)?;
        }
    }
    pipe.rollback_to(rollback_pos)?;
    let branch = [19_u32, 31];
    cpu_forward_exact_f32(cpu_full, &branch, &mut ref_sess.model_state, ref_logits)?;
    flm_quant::q8_act::with_exact_f32_activations(|| pipe.forward(&branch, pipe_logits))?;
    assert_logits_match_tol(
        "GPU 2-shard post-rollback branch",
        pipe_logits,
        ref_logits,
        tol,
    );

    let after_branch_tok = argmax_logits(ref_logits);
    cpu_forward_exact_f32(
        cpu_full,
        &[after_branch_tok],
        &mut ref_sess.model_state,
        ref_logits,
    )?;
    flm_quant::q8_act::with_exact_f32_activations(|| {
        pipe.forward_step(after_branch_tok, pipe_logits)
    })?;
    assert_logits_match_tol(
        "GPU 2-shard post-rollback decode",
        pipe_logits,
        ref_logits,
        tol,
    );

    // 5. Full reset at seq_pos == 0 + fresh prompt
    let mut fresh_sess = SessionState::for_model_with_policy(cpu_full, policy);
    fresh_sess.configure_iswa_ring_layouts(cpu_full, 0, false);
    let fresh_prompt = [9_u32, 14, 51, 2];
    cpu_forward_exact_f32(
        cpu_full,
        &fresh_prompt,
        &mut fresh_sess.model_state,
        ref_logits,
    )?;
    pipe.begin_sequence();
    flm_quant::q8_act::with_exact_f32_activations(|| pipe.forward(&fresh_prompt, pipe_logits))?;
    assert_logits_match_tol(
        "GPU 2-shard post-reset prefill",
        pipe_logits,
        ref_logits,
        tol,
    );

    let fresh_next = argmax_logits(ref_logits);
    cpu_forward_exact_f32(
        cpu_full,
        &[fresh_next],
        &mut fresh_sess.model_state,
        ref_logits,
    )?;
    flm_quant::q8_act::with_exact_f32_activations(|| pipe.forward_step(fresh_next, pipe_logits))?;
    assert_logits_match_tol(
        "GPU 2-shard post-reset decode",
        pipe_logits,
        ref_logits,
        tol,
    );
    Ok(())
}

#[test]
fn gate_r_gemma4_gpu_two_shard_ple_donor_kv_and_host_trim_parity() -> Result<()> {
    let Some(gpu_dev) = try_context()? else {
        return Ok(());
    };
    let cpu_dev = select_compute_device(DevicePreference::Cpu)?;
    let cpu_full = Arc::new(build_seeded_gemma4_model(Arc::clone(&cpu_dev), true)?);
    let cpu_no_ple = Arc::new(build_seeded_gemma4_model(cpu_dev, false)?);
    let policy =
        derive_policy_for_model(&cpu_full, MemoryPressure::Normal, &MemoryConfig::default())?;

    // Non-vacuity check: PLE must materially shift logits vs no-PLE.
    let prompt = [3_u32, 11, 27, 5, 42];
    let mut ref_sess = SessionState::for_model_with_policy(&cpu_full, &policy);
    ref_sess.configure_iswa_ring_layouts(&cpu_full, 0, false);
    let mut ref_logits = vec![0.0_f32; VOCAB_SIZE];
    cpu_forward_exact_f32(
        &cpu_full,
        &prompt,
        &mut ref_sess.model_state,
        &mut ref_logits,
    )?;

    let mut no_ple_sess = SessionState::for_model_with_policy(&cpu_no_ple, &policy);
    no_ple_sess.configure_iswa_ring_layouts(&cpu_no_ple, 0, false);
    let mut no_ple_logits = vec![0.0_f32; VOCAB_SIZE];
    cpu_forward_exact_f32(
        &cpu_no_ple,
        &prompt,
        &mut no_ple_sess.model_state,
        &mut no_ple_logits,
    )?;
    let ple_effect = ref_logits
        .iter()
        .zip(&no_ple_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        ple_effect > NON_VACUOUS_PLE_MIN_DIFF,
        "PLE fixture must be non-vacuous (got max diff {ple_effect})"
    );

    // Build sharded GPU models:
    // - Shard 0 (head, active layers 0..2, owns donors 0 & 1 + embeddings/PLE/lm_head)
    // - Shard 1 (sparse worker, active layers 2..4, no embeddings/PLE/lm_head, consumes donors 0 & 1)
    let mut gpu_shard0 = build_sparse_worker_model(Arc::clone(&gpu_dev), &cpu_full, 0, 2, true)?;
    let mut gpu_shard1 = build_sparse_worker_model(gpu_dev, &cpu_full, 2, 4, false)?;

    // Upload GraphWeights and reclaim duplicate host Affine8 RepackedTiles on BOTH shards!
    let _gw0 = gpu_shard0.ensure_graph_weights()?;
    let _gw1 = gpu_shard1.ensure_graph_weights()?;
    let freed_shard0 = gpu_shard0.trim_gpu_uploaded_repacked_host_copies();
    let freed_shard1 = gpu_shard1.trim_gpu_uploaded_repacked_host_copies();
    assert!(
        freed_shard0 > 0,
        "head sharded Gemma-4 must trim uploaded Affine8 host copies (freed={freed_shard0})"
    );
    assert!(
        freed_shard1 > 0,
        "sparse worker Gemma-4 must trim uploaded Affine8 host copies (freed={freed_shard1})"
    );

    let gpu_shard0 = Arc::new(gpu_shard0);
    let gpu_shard1 = Arc::new(gpu_shard1);
    let r0 = LayerRange {
        start: 0,
        end: 2,
        device: 0,
    };
    let r1 = LayerRange {
        start: 2,
        end: 4,
        device: 1,
    };
    let local_exec0 = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(&gpu_shard0),
        r0,
        policy.clone(),
    )?);
    let local_exec1 = Arc::new(LocalLayerRangeExecutor::new(
        gpu_shard1,
        r1,
        policy.clone(),
    )?);
    assert!(
        local_exec0.is_gpu_enabled(),
        "Gemma-4 GPU shard 0 must enable native GPU execution"
    );
    assert!(
        local_exec1.is_gpu_enabled(),
        "Gemma-4 sparse GPU shard 1 must enable native GPU execution"
    );

    let exec0_arc = Arc::clone(&local_exec0);
    let exec1_arc = Arc::clone(&local_exec1);
    let exec0: Arc<dyn LayerRangeExecutor> = exec0_arc;
    let exec1: Arc<dyn LayerRangeExecutor> = exec1_arc;
    let plan = DevicePlacementPlan {
        split_mode: SplitMode::Layer,
        ranges: vec![r0, r1],
        embed_device: 0,
        head_device: 0,
    };
    let mut pipe = LayerRangePipeline::new(Arc::clone(&gpu_shard0), plan, vec![exec0, exec1])?;

    // 1. Multi-token prefill (`M = 5`) via wavefront pipelining (`microbatch = 2`),
    // cross-checked against BOTH the exact-f32 CPU oracle AND single-shard GPU `0..4`.
    let gpu_1shard_model = build_seeded_gemma4_model(Arc::clone(&gpu_shard0.context), true)?;
    let _gw_full = gpu_1shard_model.ensure_graph_weights()?;
    let gpu_1shard_arc = Arc::new(gpu_1shard_model);
    let r_full = LayerRange {
        start: 0,
        end: NUM_LAYERS,
        device: 0,
    };
    let exec_full: Arc<dyn LayerRangeExecutor> = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(&gpu_1shard_arc),
        r_full,
        policy.clone(),
    )?);
    let mut pipe_1shard = LayerRangePipeline::new(
        gpu_1shard_arc,
        DevicePlacementPlan {
            split_mode: SplitMode::Layer,
            ranges: vec![r_full],
            embed_device: 0,
            head_device: 0,
        },
        vec![exec_full],
    )?;
    let mut gpu_1shard_logits = vec![0.0_f32; VOCAB_SIZE];
    flm_quant::q8_act::with_exact_f32_activations(|| {
        pipe_1shard.forward(&prompt, &mut gpu_1shard_logits)
    })?;

    let mut pipe_logits = vec![0.0_f32; VOCAB_SIZE];
    flm_quant::q8_act::with_exact_f32_activations(|| {
        pipe.forward_prefill_pipelined(&prompt, 2, &mut pipe_logits)
    })?;
    let diff_2s_1s = pipe_logits
        .iter()
        .zip(&gpu_1shard_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        diff_2s_1s <= SHARD_VS_SINGLE_GPU_TOL,
        "GPU 2-shard vs GPU 1-shard drift {diff_2s_1s} exceeds {SHARD_VS_SINGLE_GPU_TOL}"
    );
    assert_logits_match("GPU 2-shard wavefront prefill", &pipe_logits, &ref_logits);
    assert!(
        local_exec0.gpu_forwards_total() > 0 && local_exec1.gpu_forwards_total() > 0,
        "both Gemma-4 shards must execute on GPU (got shard0={}, shard1={})",
        local_exec0.gpu_forwards_total(),
        local_exec1.gpu_forwards_total()
    );

    // 2. Three sequential single-token decode steps (`M = 1`)
    for step in 0..3_usize {
        let next_tok = argmax_logits(&ref_logits);
        cpu_forward_exact_f32(
            &cpu_full,
            &[next_tok],
            &mut ref_sess.model_state,
            &mut ref_logits,
        )?;
        flm_quant::q8_act::with_exact_f32_activations(|| {
            pipe.forward_step(next_tok, &mut pipe_logits)
        })?;
        assert_logits_match(
            &format!("GPU 2-shard decode step {step}"),
            &pipe_logits,
            &ref_logits,
        );
    }

    verify_checkpoint_rollback_and_reset(
        &cpu_full,
        &policy,
        &mut ref_sess,
        &mut ref_logits,
        &mut pipe,
        &mut pipe_logits,
    )?;

    assert!(
        local_exec0.gpu_forwards_total() >= 10 && local_exec1.gpu_forwards_total() >= 10,
        "expected >= 10 GPU forwards per shard across prefill/decode/ckpt/rollback/reset, got ({}, {})",
        local_exec0.gpu_forwards_total(),
        local_exec1.gpu_forwards_total()
    );
    Ok(())
}

#[test]
fn gate_r_gemma4_gpu_four_shard_relay_local_gpu_ple_and_fail_loud() -> Result<()> {
    let Some(gpu_dev) = try_context()? else {
        return Ok(());
    };
    let cpu_dev = select_compute_device(DevicePreference::Cpu)?;
    let cpu_full = Arc::new(build_seeded_gemma4_model(cpu_dev, true)?);
    let policy =
        derive_policy_for_model(&cpu_full, MemoryPressure::Normal, &MemoryConfig::default())?;
    let prompt = [7_u32, 18, 33, 49];

    let mut ref_sess = SessionState::for_model_with_policy(&cpu_full, &policy);
    ref_sess.configure_iswa_ring_layouts(&cpu_full, 0, false);
    let mut ref_logits = vec![0.0_f32; VOCAB_SIZE];
    cpu_forward_exact_f32(
        &cpu_full,
        &prompt,
        &mut ref_sess.model_state,
        &mut ref_logits,
    )?;

    // 4-shard GPU pipeline:
    // 0..1 (produces donor 0), 1..2 (relays donor 0 + produces donor 1),
    // 2..3 (consumes donor 0 + relays donor 1), 3..4 (consumes donor 1).
    let mut ranges = Vec::with_capacity(NUM_LAYERS);
    let mut local_execs = Vec::with_capacity(NUM_LAYERS);
    let mut executors: Vec<Arc<dyn LayerRangeExecutor>> = Vec::with_capacity(NUM_LAYERS);
    let mut head_model_opt: Option<Arc<Model>> = None;
    for l in 0..NUM_LAYERS {
        let range = LayerRange {
            start: l,
            end: l + 1,
            device: l,
        };
        let mut shard_model =
            build_sparse_worker_model(Arc::clone(&gpu_dev), &cpu_full, l, l + 1, l == 0)?;
        let _gw = shard_model.ensure_graph_weights()?;
        let freed = shard_model.trim_gpu_uploaded_repacked_host_copies();
        assert!(
            freed > 0,
            "4-shard GPU model layer {l} must trim host Affine8 copies"
        );
        let shard_arc = Arc::new(shard_model);
        if l == 0 {
            head_model_opt = Some(Arc::clone(&shard_arc));
        }
        let local_exec = Arc::new(LocalLayerRangeExecutor::new(
            shard_arc,
            range,
            policy.clone(),
        )?);
        assert!(
            local_exec.is_gpu_enabled(),
            "4-shard Gemma-4 executor {l} must run on GPU"
        );
        ranges.push(range);
        let exec_arc = Arc::clone(&local_exec);
        let dyn_exec: Arc<dyn LayerRangeExecutor> = exec_arc;
        executors.push(dyn_exec);
        local_execs.push(local_exec);
    }
    let head_model = head_model_opt.ok_or_else(|| {
        flm_common::Error::Config("expected head shard model at layer 0".to_owned())
    })?;
    let plan = DevicePlacementPlan {
        split_mode: SplitMode::Layer,
        ranges,
        embed_device: 0,
        head_device: 0,
    };
    let mut pipe = LayerRangePipeline::new(head_model, plan, executors)?;
    let mut pipe_logits = vec![0.0_f32; VOCAB_SIZE];
    flm_quant::q8_act::with_exact_f32_activations(|| {
        pipe.forward_prefill_pipelined(&prompt, 2, &mut pipe_logits)
    })?;
    assert_logits_match("GPU 4-shard wavefront prefill", &pipe_logits, &ref_logits);

    let tok1 = argmax_logits(&ref_logits);
    cpu_forward_exact_f32(
        &cpu_full,
        &[tok1],
        &mut ref_sess.model_state,
        &mut ref_logits,
    )?;
    flm_quant::q8_act::with_exact_f32_activations(|| pipe.forward_step(tok1, &mut pipe_logits))?;
    assert_logits_match("GPU 4-shard decode step 0", &pipe_logits, &ref_logits);
    for (idx, exec) in local_execs.iter().enumerate() {
        assert!(
            exec.gpu_forwards_total() > 0,
            "4-shard Gemma-4 GPU executor {idx} recorded 0 GPU forwards"
        );
    }

    // Direct local GPU PLE computation via `req.tokens` when `aux.ple_slice == None`,
    // plus loud failures when PLE or cross-shard donor KV are missing on GPU.
    let gpu_full = Arc::new(build_seeded_gemma4_model(Arc::clone(&gpu_dev), true)?);
    let direct_exec = LocalLayerRangeExecutor::new(
        Arc::clone(&gpu_full),
        LayerRange {
            start: 0,
            end: 2,
            device: 0,
        },
        policy.clone(),
    )?;
    assert!(direct_exec.is_gpu_enabled());
    let embed_h = gather_scaled_embed(&gpu_full, &prompt)?;
    let direct_req = make_range_req((0, 2, 0), embed_h, &prompt, "gpu-direct-ple");
    let (direct_resp, out_aux) = direct_exec
        .forward_layer_range_with_aux(&direct_req, &LayerRangeAuxiliaryState::default())?;
    assert_eq!(direct_exec.gpu_forwards_total(), 1);
    assert!(direct_resp.hidden_state.iter().all(|v| v.is_finite()));
    assert_eq!(out_aux.donor_kv.len(), 2, "0..2 must emit donors 0 and 1");
    assert_eq!(out_aux.donor_kv[0].donor_layer_idx, 0);
    assert_eq!(out_aux.donor_kv[0].head_dim, SLIDING_HEAD_DIM);
    assert_eq!(out_aux.donor_kv[1].donor_layer_idx, 1);
    assert_eq!(out_aux.donor_kv[1].head_dim, FULL_HEAD_DIM);

    // Missing PLE on GPU must fail loudly.
    let mut req_no_ple = make_range_req(
        (0, 2, 0),
        vec![0.1_f32; 2 * HIDDEN_DIM],
        &[1, 2],
        "gpu-missing-ple",
    );
    req_no_ple.tokens = None;
    let ple_err = direct_exec
        .forward_layer_range_with_aux(&req_no_ple, &LayerRangeAuxiliaryState::default())
        .expect_err(
            "GPU PLE-gated shard must fail loudly when tokens and ple_slice are both absent",
        );
    assert!(
        ple_err.to_string().contains("PLE"),
        "expected PLE diagnostic, got: {ple_err}"
    );

    // Missing cross-shard donor KV slice on sparse GPU consumer shard `2..4` must fail loudly.
    let consumer_exec = build_sparse_gpu_executor(&gpu_dev, &cpu_full, (2, 4, 1), false, &policy)?;
    let req_no_donor = make_range_req(
        (2, 4, 0),
        vec![0.1_f32; 2 * HIDDEN_DIM],
        &[1, 2],
        "gpu-missing-donor",
    );
    let aux_ple_only = LayerRangeAuxiliaryState {
        donor_kv: Vec::new(),
        ple_slice: Some(Gemma4PleSlice {
            ple_dim: PLE_DIM,
            batch_tokens: 2,
            start_layer: 2,
            end_layer: 4,
            data: vec![0.1_f32; 2 * 2 * PLE_DIM],
        }),
    };
    let donor_err = consumer_exec
        .forward_layer_range_with_aux(&req_no_donor, &aux_ple_only)
        .expect_err("GPU cross-shard kv_shared_from consumer must fail loudly without donor KV");
    assert!(
        donor_err.to_string().contains("donor layer 0"),
        "expected donor layer 0 diagnostic, got: {donor_err}"
    );
    Ok(())
}

fn build_sparse_gpu_executor(
    gpu_dev: &Arc<dyn ComputeDevice>,
    cpu_full: &Model,
    (start, end, device): (usize, usize, usize),
    keep_head_and_ple: bool,
    policy: &flm_common::policy::ExecutionPolicy,
) -> Result<LocalLayerRangeExecutor> {
    let model = Arc::new(build_sparse_worker_model(
        Arc::clone(gpu_dev),
        cpu_full,
        start,
        end,
        keep_head_and_ple,
    )?);
    let exec =
        LocalLayerRangeExecutor::new(model, LayerRange { start, end, device }, policy.clone())?;
    assert!(
        exec.is_gpu_enabled(),
        "sparse Gemma-4 GPU shard {start}..{end} must enable native GPU execution"
    );
    Ok(exec)
}

#[test]
fn gate_r_gemma4_gpu_wht_kv4_sharded_prefill_and_decode_parity() -> Result<()> {
    let Some(gpu_dev) = try_context()? else {
        return Ok(());
    };
    let cpu_dev = select_compute_device(DevicePreference::Cpu)?;
    let cpu_full = Arc::new(build_seeded_gemma4_model(cpu_dev, true)?);
    let mut policy =
        derive_policy_for_model(&cpu_full, MemoryPressure::Normal, &MemoryConfig::default())?;
    policy.quant.kv = KvPrecision::WhtKv4;

    let prompt = [4_u32, 19, 31, 8, 53];
    let mut ref_sess = SessionState::for_model_with_policy(&cpu_full, &policy);
    ref_sess.configure_iswa_ring_layouts(&cpu_full, 0, false);
    let mut ref_logits = vec![0.0_f32; VOCAB_SIZE];
    cpu_forward_exact_f32(
        &cpu_full,
        &prompt,
        &mut ref_sess.model_state,
        &mut ref_logits,
    )?;

    let gpu_shard0 = Arc::new(build_sparse_worker_model(
        Arc::clone(&gpu_dev),
        &cpu_full,
        0,
        2,
        true,
    )?);
    let r0 = LayerRange {
        start: 0,
        end: 2,
        device: 0,
    };
    let r1 = LayerRange {
        start: 2,
        end: 4,
        device: 1,
    };
    let local_exec0 = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(&gpu_shard0),
        r0,
        policy.clone(),
    )?);
    let local_exec1 = Arc::new(build_sparse_gpu_executor(
        &gpu_dev,
        &cpu_full,
        (2, 4, 1),
        false,
        &policy,
    )?);
    assert!(local_exec0.is_gpu_enabled());

    let exec0: Arc<dyn LayerRangeExecutor> = Arc::<LocalLayerRangeExecutor>::clone(&local_exec0);
    let exec1: Arc<dyn LayerRangeExecutor> = Arc::<LocalLayerRangeExecutor>::clone(&local_exec1);
    let plan = DevicePlacementPlan {
        split_mode: SplitMode::Layer,
        ranges: vec![r0, r1],
        embed_device: 0,
        head_device: 0,
    };
    let mut pipe = LayerRangePipeline::new(gpu_shard0, plan, vec![exec0, exec1])?;
    let mut pipe_logits = vec![0.0_f32; VOCAB_SIZE];
    flm_quant::q8_act::with_exact_f32_activations(|| {
        pipe.forward_prefill_pipelined(&prompt, 2, &mut pipe_logits)
    })?;
    assert_logits_match(
        "GPU WhtKv4 2-shard wavefront prefill",
        &pipe_logits,
        &ref_logits,
    );

    for step in 0..3_usize {
        let next_tok = argmax_logits(&ref_logits);
        cpu_forward_exact_f32(
            &cpu_full,
            &[next_tok],
            &mut ref_sess.model_state,
            &mut ref_logits,
        )?;
        flm_quant::q8_act::with_exact_f32_activations(|| {
            pipe.forward_step(next_tok, &mut pipe_logits)
        })?;
        assert_logits_match(
            &format!("GPU WhtKv4 2-shard decode step {step}"),
            &pipe_logits,
            &ref_logits,
        );
    }

    verify_checkpoint_rollback_and_reset(
        &cpu_full,
        &policy,
        &mut ref_sess,
        &mut ref_logits,
        &mut pipe,
        &mut pipe_logits,
    )?;
    assert!(
        local_exec0.gpu_forwards_total() >= 10 && local_exec1.gpu_forwards_total() >= 10,
        "expected >= 10 GPU WhtKv4 forwards per shard, got ({}, {})",
        local_exec0.gpu_forwards_total(),
        local_exec1.gpu_forwards_total()
    );
    Ok(())
}

fn gather_scaled_embed(model: &Model, tokens: &[u32]) -> Result<Vec<f32>> {
    let mut hidden = vec![0.0_f32; tokens.len() * HIDDEN_DIM];
    model
        .word_embeddings
        .embed_gather(tokens, None, &mut hidden)?;
    let scale = model
        .gemma4_ext
        .as_deref()
        .map_or(1.0, |ext| ext.embed_scale);
    for v in &mut hidden {
        *v *= scale;
    }
    Ok(hidden)
}

fn build_ple_slice_for(
    model: &Model,
    tokens: &[u32],
    start: usize,
    end: usize,
) -> Result<Gemma4PleSlice> {
    let embed = gather_scaled_embed(model, tokens)?;
    let (mut tok_buf, mut proj_buf) = (Vec::new(), Vec::new());
    let ple_dim = model
        .prepare_gemma4_ple_batch(tokens, tokens.len(), &embed, &mut tok_buf, &mut proj_buf)?
        .ok_or_else(|| {
            flm_common::Error::Config("expected PLE dim for rollback fixture".to_owned())
        })?;
    Gemma4PleSlice {
        ple_dim,
        batch_tokens: tokens.len(),
        start_layer: 0,
        end_layer: NUM_LAYERS,
        data: proj_buf,
    }
    .slice_for_range(start, end)?
    .ok_or_else(|| flm_common::Error::Config("expected non-empty PLE slice".to_owned()))
}

fn make_range_req(
    (start, end, seq_pos): (usize, usize, usize),
    hidden: Vec<f32>,
    toks: &[u32],
    sid: &str,
) -> RemoteLayerRangeRequest {
    RemoteLayerRangeRequest {
        start_layer: start,
        end_layer: end,
        seq_pos,
        batch_tokens: toks.len(),
        hidden_size: HIDDEN_DIM,
        hidden_state: hidden,
        session_id: Some(sid.to_owned()),
        tokens: Some(toks.to_vec()),
        capture_speculative_snapshots: false,
    }
}

fn verify_mid_request_rollback_case(
    label: &str,
    gpu_dev: &Arc<dyn ComputeDevice>,
    cpu_full: &Model,
    policy: &flm_common::policy::ExecutionPolicy,
    (prod_end, target_end): (usize, usize),
    drop_donor_idx: usize,
) -> Result<()> {
    let (p0, p1) = ([5_u32, 12], [23_u32, 37]);
    let (h0, h1) = (
        gather_scaled_embed(cpu_full, &p0)?,
        gather_scaled_embed(cpu_full, &p1)?,
    );
    let prod = build_sparse_gpu_executor(gpu_dev, cpu_full, (0, prod_end, 0), true, policy)?;
    let retry =
        build_sparse_gpu_executor(gpu_dev, cpu_full, (prod_end, target_end, 1), false, policy)?;
    let clean =
        build_sparse_gpu_executor(gpu_dev, cpu_full, (prod_end, target_end, 1), false, policy)?;
    let aux_for = |toks: &[u32]| -> Result<LayerRangeAuxiliaryState> {
        Ok(LayerRangeAuxiliaryState {
            donor_kv: Vec::new(),
            ple_slice: Some(build_ple_slice_for(cpu_full, toks, 0, NUM_LAYERS)?),
        })
    };
    let (r_p0, aux_p0) = prod.forward_layer_range_with_aux(
        &make_range_req((0, prod_end, 0), h0, &p0, "p"),
        &aux_for(&p0)?,
    )?;
    let (r_p1, aux_p1) = prod.forward_layer_range_with_aux(
        &make_range_req((0, prod_end, 2), h1, &p1, "p"),
        &aux_for(&p1)?,
    )?;
    let t0_req = make_range_req((prod_end, target_end, 0), r_p0.hidden_state, &p0, "t");
    let (init_retry, _) = retry.forward_layer_range_with_aux(&t0_req, &aux_p0)?;
    let (init_clean, _) = clean.forward_layer_range_with_aux(&t0_req, &aux_p0)?;
    assert_logits_match(
        &format!("{label} prefill"),
        &init_retry.hidden_state,
        &init_clean.hidden_state,
    );

    let t1_req = make_range_req((prod_end, target_end, 2), r_p1.hidden_state, &p1, "t");
    let poisoned_aux = LayerRangeAuxiliaryState {
        donor_kv: aux_p1
            .donor_kv
            .iter()
            .filter(|d| d.donor_layer_idx != drop_donor_idx)
            .cloned()
            .collect(),
        ple_slice: aux_p1.ple_slice.clone(),
    };
    let Err(err) = retry.forward_layer_range_with_aux(&t1_req, &poisoned_aux) else {
        let msg = format!("{label}: poisoned aux must fail");
        return Err(flm_common::Error::Config(msg));
    };
    let expected_msg = format!("donor layer {drop_donor_idx}");
    assert!(
        err.to_string().contains(&expected_msg),
        "{label}: expected `{expected_msg}`, got: {err}"
    );
    let (retry_resp, _) = retry.forward_layer_range_with_aux(&t1_req, &aux_p1)?;
    let (clean_resp, _) = clean.forward_layer_range_with_aux(&t1_req, &aux_p1)?;
    assert_logits_match(
        &format!("{label} retry"),
        &retry_resp.hidden_state,
        &clean_resp.hidden_state,
    );
    Ok(())
}

#[test]
fn gate_r_gemma4_gpu_mid_request_error_rolls_back_partial_kv_and_donor_state() -> Result<()> {
    let Some(gpu_dev) = try_context()? else {
        return Ok(());
    };
    let cpu_dev = select_compute_device(DevicePreference::Cpu)?;
    let cpu_full = Arc::new(build_seeded_gemma4_model(cpu_dev, true)?);
    let policy =
        derive_policy_for_model(&cpu_full, MemoryPressure::Normal, &MemoryConfig::default())?;
    // Case A: partial donor advance rollback on sparse consumer `2..4` (donor 0 advances, donor 1 missing).
    verify_mid_request_rollback_case(
        "Case A donor rollback",
        &gpu_dev,
        &cpu_full,
        &policy,
        (2, 4),
        1,
    )?;
    // Case B: partial owned-layer KV advance rollback on relay shard `1..2` (layer 1 advances, donor 0 missing).
    verify_mid_request_rollback_case(
        "Case B owned-layer rollback",
        &gpu_dev,
        &cpu_full,
        &policy,
        (1, 2),
        0,
    )?;
    Ok(())
}
