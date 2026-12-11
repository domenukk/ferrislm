// verification-level: V5
//! Gate-R behavioral parity tests for Track `L203.F(2)` (Gemma-4 `PLE` + cross-shard
//! `kv_shared_from` donor KV propagation across `layer_range` shards) and Track `L203.F(5)`
//! (proportional `(stages, total_layers, batch_tokens)` prefill timeout scaling covering `64L`
//! `13p` dense prefill).

#![forbid(unsafe_code)]

use std::{sync::Arc, time::Duration};

use fast_rands::{Rand as _, RomuDuoJrRand};
use flm_common::{
    AttentionKind, CfgIdx, LayerIdx, LayerPlan, MlpKind, Result,
    policy::{MemoryConfig, MemoryPressure},
    spec::{FULL_ROTARY_FACTOR, RopeStyle},
};
use flm_engine::{
    ModelConfig, SessionState,
    device::{
        ActivationDType, DevicePlacementPlan, DevicePreference, LayerRange, LayerRangeExecutor,
        LayerRangePipeline, LocalLayerRangeExecutor, RemoteLayerRangeRequest, RingHopSpec,
        SplitMode,
        layer_range::{
            LayerRangeAuxiliaryState, compute_layer_range_request_timeout, total_chain_layers,
        },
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
    modules::{DenseMlp, GqaAttention, GqaConfig, GqaProjections, QuantLinear, RmsNorm},
};

const NUM_LAYERS: usize = 4;
const HIDDEN_DIM: usize = 64;
const INTERMEDIATE_DIM: usize = 64;
const VOCAB_SIZE: usize = 64;
const QUANT_GROUP_SIZE: usize = 32;
const PLE_DIM: usize = 32;
const NUM_HEADS: usize = 2;
const NUM_KV_HEADS: usize = 1;
const SLIDING_HEAD_DIM: usize = 32;
const FULL_HEAD_DIM: usize = 64;
const SLIDING_WINDOW: usize = 16;
const RMS_EPS: f32 = 1.0e-5;
const FINAL_SOFTCAP: f32 = 30.0;
const LAYER_SCALARS: [f32; NUM_LAYERS] = [0.95, 1.05, 0.90, 1.10];
const PARITY_TOL: f32 = 1.0e-4;

fn make_seeded_qlin(out_f: usize, in_f: usize, seed: u64, scale_boost: f32) -> QuantLinear {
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

/// Builds a synthetic 4-layer Gemma-4 model mirroring `gemma-4-e4b`:
/// - Layer 0: sliding (`head_dim = 32`), owns KV (donor for layer 2)
/// - Layer 1: full (`head_dim = 64`), owns KV (donor for layer 3)
/// - Layer 2: sliding (`head_dim = 32`), `kv_shared_from = Some(0)` with dead zero `k_proj`/`v_proj`
/// - Layer 3: full (`head_dim = 64`), `kv_shared_from = Some(1)` with dead zero `k_proj`/`v_proj`
/// - Non-zero PLE (`embed_tokens_per_layer`, `per_layer_model_projection`, per-layer gates/projs)
fn build_seeded_gemma4_model(include_ple: bool) -> Result<Model> {
    let dev = select_compute_device(DevicePreference::Cpu)?;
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
            "max_position_embeddings": 128,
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
    cfg.max_position_embeddings = 128;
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
        let seed_base = 0x203F_1000_u64 + (l as u64) * 0x100;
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

        // Mirror real Gemma-4-E4B: KV-shared follower layers have dead/zero k_proj and v_proj.
        let (k_proj, v_proj, k_norm) = if kv_shared_from.is_none() {
            (
                make_seeded_qlin(NUM_KV_HEADS * head_dim, HIDDEN_DIM, seed_base + 2, 0.35),
                make_seeded_qlin(NUM_KV_HEADS * head_dim, HIDDEN_DIM, seed_base + 3, 0.35),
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
                q_proj: make_seeded_qlin(NUM_HEADS * head_dim, HIDDEN_DIM, seed_base + 1, 0.35),
                k_proj,
                v_proj,
                o_proj: make_seeded_qlin(HIDDEN_DIM, NUM_HEADS * head_dim, seed_base + 4, 0.35),
                q_norm: Some(make_seeded_norm(head_dim, seed_base + 11)),
                k_norm,
            },
        )
        .with_gemma4_options(RMS_EPS, prop_factor);

        let mlp = DenseMlp::new(
            make_seeded_qlin(INTERMEDIATE_DIM, HIDDEN_DIM, seed_base + 5, 0.35),
            make_seeded_qlin(INTERMEDIATE_DIM, HIDDEN_DIM, seed_base + 6, 0.35),
            make_seeded_qlin(HIDDEN_DIM, INTERMEDIATE_DIM, seed_base + 7, 0.35),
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
            per_layer_input_gate: include_ple
                .then(|| make_seeded_qlin(PLE_DIM, HIDDEN_DIM, seed_base + 8, 0.45)),
            per_layer_projection: include_ple
                .then(|| make_seeded_qlin(HIDDEN_DIM, PLE_DIM, seed_base + 9, 0.45)),
            post_per_layer_input_norm: include_ple
                .then(|| make_seeded_norm(HIDDEN_DIM, seed_base + 17)),
            layer_scalar: Some(scalar),
        });
    }

    let embed_head = make_seeded_qlin(VOCAB_SIZE, HIDDEN_DIM, 0x203F_9001, 0.40);
    let embed_scale = f32::from(
        u16::try_from(HIDDEN_DIM)
            .map_err(|err| flm_common::Error::Config(format!("hidden overflow: {err}")))?,
    )
    .sqrt();
    let per_layer_embed = include_ple.then(|| Gemma4PerLayerInput {
        ple_dim: PLE_DIM,
        num_layers: NUM_LAYERS,
        embed_tokens_per_layer: make_seeded_qlin(
            VOCAB_SIZE,
            NUM_LAYERS * PLE_DIM,
            0x203F_9003,
            0.45,
        ),
        per_layer_model_projection: make_seeded_qlin(
            NUM_LAYERS * PLE_DIM,
            HIDDEN_DIM,
            0x203F_9004,
            0.45,
        ),
        per_layer_projection_norm: make_seeded_norm(PLE_DIM, 0x203F_9005),
    });

    Ok(Model::new(
        dev,
        cfg,
        plans,
        embed_head.clone(),
        layers,
        make_seeded_norm(HIDDEN_DIM, 0x203F_9002),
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

/// Builds a sparse worker view of `full` serving only `[start..end)` with inactive placeholders
/// outside `[start..end)`, empty `word_embeddings`/`lm_head`, and `per_layer_embed = None`
/// (exact mirror of multi-shard `gemma-4-e4b-it-4bit` loaded under `ActiveLayerMask::for_worker_range`).
fn build_sparse_worker_model(full: &Model, start: usize, end: usize) -> Result<Model> {
    let mut worker = build_seeded_gemma4_model(true)?;
    for (idx, (layer, plan)) in worker.layers.iter_mut().zip(full.plans.iter()).enumerate() {
        if idx < start || idx >= end {
            *layer = DecoderLayer::inactive_placeholder(plan, &full.config);
        }
    }
    worker.word_embeddings = QuantLinear::zeros_with_group_size(0, 0, QUANT_GROUP_SIZE);
    worker.lm_head = QuantLinear::zeros_with_group_size(0, 0, QUANT_GROUP_SIZE);
    worker.norm = RmsNorm::empty_placeholder(RMS_EPS);
    if let Some(ref ext_arc) = worker.gemma4_ext {
        let mut stripped = (**ext_arc).clone();
        stripped.per_layer_embed = None;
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

fn assert_logits_match(label: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    let mut max_diff = 0.0_f32;
    for (&g, &w) in got.iter().zip(want.iter()) {
        assert!(g.is_finite() && w.is_finite(), "{label}: non-finite logit");
        max_diff = max_diff.max((g - w).abs());
    }
    assert!(
        max_diff <= PARITY_TOL,
        "{label}: max_abs_diff {max_diff} exceeds {PARITY_TOL}"
    );
    assert_eq!(
        argmax_logits(got),
        argmax_logits(want),
        "{label}: greedy argmax diverged"
    );
}

#[test]
fn gate_r_gemma4_two_shard_sparse_ple_and_cross_shard_donor_kv_parity() -> Result<()> {
    let full = Arc::new(build_seeded_gemma4_model(true)?);
    let no_ple = Arc::new(build_seeded_gemma4_model(false)?);
    let policy = derive_policy_for_model(&full, MemoryPressure::Normal, &MemoryConfig::default())?;

    // Non-vacuity check: PLE must materially change logits vs no-PLE.
    let prompt = [3_u32, 11, 27, 5, 42];
    let mut ref_sess = SessionState::for_model_with_policy(&full, &policy);
    ref_sess.configure_iswa_ring_layouts(&full, 0, false);
    let mut ref_logits = vec![0.0_f32; VOCAB_SIZE];
    full.forward(&prompt, &mut ref_sess.model_state, &mut ref_logits)?;

    let mut no_ple_sess = SessionState::for_model_with_policy(&no_ple, &policy);
    no_ple_sess.configure_iswa_ring_layouts(&no_ple, 0, false);
    let mut no_ple_logits = vec![0.0_f32; VOCAB_SIZE];
    no_ple.forward(&prompt, &mut no_ple_sess.model_state, &mut no_ple_logits)?;
    let ple_effect = ref_logits
        .iter()
        .zip(&no_ple_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        ple_effect > 0.05,
        "PLE fixture must be non-vacuous (got max diff {ple_effect})"
    );

    // 2-shard split: Shard 0 owns donors 0 & 1 (`0..2`); sparse Shard 1 runs shared-KV consumers `2..4`
    // with inactive placeholders for `0..2`, empty `word_embeddings`, and `per_layer_embed = None`.
    let worker1_model = Arc::new(build_sparse_worker_model(&full, 2, 4)?);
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
    let exec0: Arc<dyn LayerRangeExecutor> = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(&full),
        r0,
        policy.clone(),
    )?);
    let exec1: Arc<dyn LayerRangeExecutor> = Arc::new(LocalLayerRangeExecutor::new(
        worker1_model,
        r1,
        policy.clone(),
    )?);
    let plan = DevicePlacementPlan {
        split_mode: SplitMode::Layer,
        ranges: vec![r0, r1],
        embed_device: 0,
        head_device: 0,
    };
    let mut pipe = LayerRangePipeline::new(Arc::clone(&full), plan, vec![exec0, exec1])?;

    // 1. Multi-token prefill (`M = 5`) via wavefront pipelining (`microbatch = 2`)
    let mut pipe_logits = vec![0.0_f32; VOCAB_SIZE];
    pipe.forward_prefill_pipelined(&prompt, 2, &mut pipe_logits)?;
    assert_logits_match("2-shard wavefront prefill", &pipe_logits, &ref_logits);

    // 2. Three sequential single-token decode steps (`M = 1`)
    for step in 0..3_usize {
        let next_tok = argmax_logits(&ref_logits);
        full.forward(&[next_tok], &mut ref_sess.model_state, &mut ref_logits)?;
        pipe.forward_step(next_tok, &mut pipe_logits)?;
        assert_logits_match(
            &format!("2-shard decode step {step}"),
            &pipe_logits,
            &ref_logits,
        );
    }

    // 3. Mid-sequence rollback to seq_pos = 3 + branched continuation
    let rollback_pos = 3_usize;
    for (l_idx, ls) in ref_sess.model_state.layers.iter_mut().enumerate() {
        let is_shared = full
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
    full.forward(&branch, &mut ref_sess.model_state, &mut ref_logits)?;
    pipe.forward(&branch, &mut pipe_logits)?;
    assert_logits_match("2-shard post-rollback branch", &pipe_logits, &ref_logits);

    let after_branch_tok = argmax_logits(&ref_logits);
    full.forward(
        &[after_branch_tok],
        &mut ref_sess.model_state,
        &mut ref_logits,
    )?;
    pipe.forward_step(after_branch_tok, &mut pipe_logits)?;
    assert_logits_match("2-shard post-rollback decode", &pipe_logits, &ref_logits);

    // 4. Full reset at seq_pos == 0 + fresh prompt
    let mut fresh_sess = SessionState::for_model_with_policy(&full, &policy);
    fresh_sess.configure_iswa_ring_layouts(&full, 0, false);
    let fresh_prompt = [9_u32, 14, 51, 2];
    full.forward(&fresh_prompt, &mut fresh_sess.model_state, &mut ref_logits)?;
    pipe.begin_sequence();
    pipe.forward(&fresh_prompt, &mut pipe_logits)?;
    assert_logits_match("2-shard post-reset prefill", &pipe_logits, &ref_logits);

    let fresh_next = argmax_logits(&ref_logits);
    full.forward(&[fresh_next], &mut fresh_sess.model_state, &mut ref_logits)?;
    pipe.forward_step(fresh_next, &mut pipe_logits)?;
    assert_logits_match("2-shard post-reset decode", &pipe_logits, &ref_logits);
    Ok(())
}

#[test]
fn gate_r_gemma4_four_shard_relay_and_direct_token_ids_local_ple() -> Result<()> {
    let full = Arc::new(build_seeded_gemma4_model(true)?);
    let policy = derive_policy_for_model(&full, MemoryPressure::Normal, &MemoryConfig::default())?;
    let prompt = [7_u32, 18, 33, 49];

    let mut ref_sess = SessionState::for_model_with_policy(&full, &policy);
    ref_sess.configure_iswa_ring_layouts(&full, 0, false);
    let mut ref_logits = vec![0.0_f32; VOCAB_SIZE];
    full.forward(&prompt, &mut ref_sess.model_state, &mut ref_logits)?;

    // 4-shard split: 0..1 (produces donor 0), 1..2 (relays donor 0 + produces donor 1),
    // 2..3 (consumes donor 0 + relays donor 1), 3..4 (consumes donor 1).
    let mut ranges = Vec::with_capacity(NUM_LAYERS);
    let mut executors: Vec<Arc<dyn LayerRangeExecutor>> = Vec::with_capacity(NUM_LAYERS);
    for l in 0..NUM_LAYERS {
        let range = LayerRange {
            start: l,
            end: l + 1,
            device: l,
        };
        let shard_model = if l == 0 {
            Arc::clone(&full)
        } else {
            Arc::new(build_sparse_worker_model(&full, l, l + 1)?)
        };
        let exec: Arc<dyn LayerRangeExecutor> = Arc::new(LocalLayerRangeExecutor::new(
            shard_model,
            range,
            policy.clone(),
        )?);
        ranges.push(range);
        executors.push(exec);
    }
    let plan = DevicePlacementPlan {
        split_mode: SplitMode::Layer,
        ranges,
        embed_device: 0,
        head_device: 0,
    };
    let mut pipe = LayerRangePipeline::new(Arc::clone(&full), plan, executors)?;
    let mut pipe_logits = vec![0.0_f32; VOCAB_SIZE];
    pipe.forward_prefill_pipelined(&prompt, 2, &mut pipe_logits)?;
    assert_logits_match("4-shard wavefront prefill", &pipe_logits, &ref_logits);

    let tok1 = argmax_logits(&ref_logits);
    full.forward(&[tok1], &mut ref_sess.model_state, &mut ref_logits)?;
    pipe.forward_step(tok1, &mut pipe_logits)?;
    assert_logits_match("4-shard decode step 0", &pipe_logits, &ref_logits);

    // Direct local PLE fallback via `req.tokens` when worker holds resident `per_layer_embed`
    // and caller sends `aux.ple_slice = None` (backwards-compatible direct-worker call).
    let direct_exec = LocalLayerRangeExecutor::new(
        Arc::clone(&full),
        LayerRange {
            start: 0,
            end: 2,
            device: 0,
        },
        policy,
    )?;
    let mut embed_h = vec![0.0_f32; prompt.len() * HIDDEN_DIM];
    full.word_embeddings
        .embed_gather(&prompt, None, &mut embed_h)?;
    let scale = full
        .gemma4_ext
        .as_deref()
        .map_or(1.0, |ext| ext.embed_scale);
    for v in &mut embed_h {
        *v *= scale;
    }
    let req = RemoteLayerRangeRequest {
        start_layer: 0,
        end_layer: 2,
        seq_pos: 0,
        batch_tokens: prompt.len(),
        hidden_size: HIDDEN_DIM,
        hidden_state: embed_h,
        session_id: Some("direct-ple-check".to_owned()),
        tokens: Some(prompt.to_vec()),
        capture_speculative_snapshots: false,
    };
    let (_resp, out_aux) =
        direct_exec.forward_layer_range_with_aux(&req, &LayerRangeAuxiliaryState::default())?;
    assert_eq!(out_aux.donor_kv.len(), 2, "0..2 must emit donors 0 and 1");
    assert_eq!(out_aux.donor_kv[0].donor_layer_idx, 0);
    assert_eq!(out_aux.donor_kv[0].head_dim, SLIDING_HEAD_DIM);
    assert_eq!(out_aux.donor_kv[1].donor_layer_idx, 1);
    assert_eq!(out_aux.donor_kv[1].head_dim, FULL_HEAD_DIM);
    Ok(())
}

#[test]
fn gate_r_gemma4_missing_donor_kv_and_missing_ple_fail_loudly() -> Result<()> {
    let full = Arc::new(build_seeded_gemma4_model(true)?);
    let policy = derive_policy_for_model(&full, MemoryPressure::Normal, &MemoryConfig::default())?;

    // 1. Missing PLE (both `tokens: None` and `aux.ple_slice: None`) must fail loudly, not silently skip PLE.
    let exec0 = LocalLayerRangeExecutor::new(
        Arc::clone(&full),
        LayerRange {
            start: 0,
            end: 2,
            device: 0,
        },
        policy.clone(),
    )?;
    let req_no_tokens = RemoteLayerRangeRequest {
        start_layer: 0,
        end_layer: 2,
        seq_pos: 0,
        batch_tokens: 2,
        hidden_size: HIDDEN_DIM,
        hidden_state: vec![0.1_f32; 2 * HIDDEN_DIM],
        session_id: Some("missing-ple".to_owned()),
        tokens: None,
        capture_speculative_snapshots: false,
    };
    let ple_err = exec0
        .forward_layer_range_with_aux(&req_no_tokens, &LayerRangeAuxiliaryState::default())
        .expect_err(
            "PLE-gated Gemma-4 shard must fail loudly when tokens and ple_slice are both absent",
        );
    assert!(
        ple_err.to_string().contains("PLE"),
        "expected PLE diagnostic, got: {ple_err}"
    );

    // 2. Missing cross-shard donor KV slice on consumer shard `2..4` must fail loudly.
    let worker1 = Arc::new(build_sparse_worker_model(&full, 2, 4)?);
    let exec1 = LocalLayerRangeExecutor::new(
        worker1,
        LayerRange {
            start: 2,
            end: 4,
            device: 1,
        },
        policy,
    )?;
    let req_no_donor = RemoteLayerRangeRequest {
        start_layer: 2,
        end_layer: 4,
        seq_pos: 0,
        batch_tokens: 2,
        hidden_size: HIDDEN_DIM,
        hidden_state: vec![0.1_f32; 2 * HIDDEN_DIM],
        session_id: Some("missing-donor".to_owned()),
        tokens: Some(vec![1, 2]),
        capture_speculative_snapshots: false,
    };
    let aux_ple_only = LayerRangeAuxiliaryState {
        donor_kv: Vec::new(),
        ple_slice: Some(flm_engine::device::layer_range::Gemma4PleSlice {
            ple_dim: PLE_DIM,
            batch_tokens: 2,
            start_layer: 2,
            end_layer: 4,
            data: vec![0.1_f32; 2 * 2 * PLE_DIM],
        }),
    };
    let donor_err = exec1
        .forward_layer_range_with_aux(&req_no_donor, &aux_ple_only)
        .expect_err(
            "cross-shard kv_shared_from consumer must fail loudly when donor KV slice is absent",
        );
    assert!(
        donor_err.to_string().contains("donor layer 0"),
        "expected donor layer 0 diagnostic, got: {donor_err}"
    );
    Ok(())
}

#[test]
fn gate_r_layer_range_prefill_timeout_scaling_and_64l_13p_coverage() {
    // 13-phone `64L` dense `qwen3.8-27b-q6k` ring: Phone 0 runs 4L locally, 12 remote phones run 60L
    // (`downstream_hops = 11`, `total_layers = 60`).
    let prefill_16 = compute_layer_range_request_timeout(11, 60, 16, None, true);
    let prefill_64 = compute_layer_range_request_timeout(11, 60, 64, None, true);
    assert!(
        prefill_16 >= Duration::from_mins(10),
        "64L 13p prefill (M=16) timeout must be >= 600s, got {prefill_16:?}"
    );
    assert!(
        prefill_64 >= prefill_16 && prefill_64 <= Duration::from_mins(20),
        "64L 13p prefill (M=64) timeout must scale monotonically within auto cap, got {prefill_64:?}"
    );

    // Strictly monotonic reduction from upstream to downstream hops along the ring chain.
    let hop0 = compute_layer_range_request_timeout(11, 60, 32, None, true);
    let hop1 = compute_layer_range_request_timeout(10, 55, 32, None, false);
    let hop2 = compute_layer_range_request_timeout(9, 50, 32, None, false);
    let tail = compute_layer_range_request_timeout(0, 5, 32, None, false);
    assert!(hop0 > hop1 && hop1 > hop2 && hop2 > tail);

    // Small 4L 2-phone decode stays at the 120s head floor.
    let small_decode = compute_layer_range_request_timeout(0, 2, 1, None, true);
    assert_eq!(small_decode, Duration::from_mins(2));

    // Explicit canonical `[placement].worker_request_timeout_secs` override wins directly.
    assert_eq!(
        compute_layer_range_request_timeout(11, 60, 64, Some(900), true),
        Duration::from_mins(15)
    );

    // `total_chain_layers` sums entry stage + all downstream hops.
    let ring_chain = vec![
        RingHopSpec {
            endpoint: "http://127.0.0.1:8081".to_owned(),
            start_layer: 20,
            end_layer: 42,
            dtype: ActivationDType::Bf16,
            bearer_token: None,
        },
        RingHopSpec {
            endpoint: "http://127.0.0.1:8082".to_owned(),
            start_layer: 42,
            end_layer: 64,
            dtype: ActivationDType::Bf16,
            bearer_token: None,
        },
    ];
    assert_eq!(total_chain_layers(4, 20, &ring_chain), 60);

    // Gate-R W-F3: FLMA v1 wire size estimator matches exact encode_wire output across F32 & Bf16,
    // returns 0 for non-Gemma-4 models, and caps Gemma-4 prefill batches inside DefaultBodyLimit.
    let mut sample_aux = LayerRangeAuxiliaryState::default();
    sample_aux.upsert_donor(flm_engine::device::layer_range::SharedKvDonorSlice {
        donor_layer_idx: 22,
        kv_heads: 2,
        head_dim: 8,
        seq_pos: 0,
        batch_tokens: 4,
        k_data: vec![0.1_f32; 4 * 2 * 8],
        v_data: vec![0.2_f32; 4 * 2 * 8],
    });
    sample_aux.ple_slice = Some(flm_engine::device::layer_range::Gemma4PleSlice {
        ple_dim: 16,
        batch_tokens: 4,
        start_layer: 0,
        end_layer: 6,
        data: vec![0.3_f32; 4 * 6 * 16],
    });
    for dtype in [
        ActivationDType::F32,
        ActivationDType::Bf16,
        ActivationDType::Q8_0,
    ] {
        let encoded = sample_aux.encode_wire(dtype).expect("encode_wire");
        let est = flm_engine::device::layer_range::estimate_gemma4_aux_wire_bytes(
            dtype,
            4,
            6,
            16,
            &[2 * 8],
        );
        assert_eq!(est, encoded.len(), "FLMA estimator mismatch for {dtype:?}");
    }
    assert_eq!(
        flm_engine::device::layer_range::estimate_gemma4_aux_wire_bytes(
            ActivationDType::F32,
            16,
            0,
            0,
            &[],
        ),
        0
    );
    let e4b_aux_f32 = flm_engine::device::layer_range::estimate_gemma4_aux_wire_bytes(
        ActivationDType::F32,
        40,
        42,
        256,
        &[2 * 256, 2 * 512],
    );
    assert!(
        e4b_aux_f32 > 2 * 1024 * 1024,
        "40-token Gemma-4 E4B F32 aux trailer ({e4b_aux_f32} B) must exceed 2 MiB default limit"
    );
}
