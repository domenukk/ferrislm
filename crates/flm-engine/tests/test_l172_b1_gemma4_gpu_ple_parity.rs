// verification-level: V5
//! Acceptance suite for `L172.B.1`: Pure-GPU Gemma-4 (`gemma4_ext`) Per-Layer Embeddings (`PLE`),
//! Shared-KV GQA (`kv_shared_from`), `pre/post_feedforward_layernorm`, `layer_scalar`, and
//! `final_logit_softcap` across both batched prefill (`M = 4`) and multi-step `DecodeStateMachine`.
#![cfg(test)]

use std::sync::{Arc, OnceLock};

use flm_common::{
    AttentionKind, CfgIdx, GenerationConfig, LayerIdx, LayerPlan, MlpKind, RopeStyle,
};
use flm_engine::{
    DecodeStateMachine, Engine, SessionState, prefill,
    prefill::{
        prefill_attention_dispatch_groups_total, prefill_host_syncs_total,
        reset_prefill_attention_dispatch_groups_total, reset_prefill_host_syncs_total,
    },
    state_machine::{DecodeStep, record::DecodeExecTier},
};
use flm_model::{
    ModelConfig,
    arch::ArchRegistry,
    model::{
        AttentionModule, DecoderLayer, Gemma4LayerExt, Gemma4ModelExt, Gemma4PerLayerInput,
        GraphWeights, MlpModule, Model,
    },
    modules::{DenseMlp, GqaAttention, GqaConfig, GqaProjections, QuantLinear, RmsNorm},
};
use flm_testkit::TinyModelSpec;
use flm_tokenizer::{BpeTokenizer, Tokenizer};
use gpu_compute::{ComputeDevice, vulkan::Context};

const HIDDEN_DIM: usize = 64;
const INTERMEDIATE_DIM: usize = 128;
const VOCAB_SIZE: usize = 128;
const PLE_DIM: usize = 64;
const NUM_LAYERS: usize = 4;
const NUM_HEADS: usize = 2;
const NUM_KV_HEADS: usize = 1;
const HEAD_DIM: usize = 32;
const QUANT_GROUP_SIZE: usize = 64;
const RMS_EPS: f32 = 1e-6;
const FINAL_LOGIT_SOFTCAP: f32 = 0.75;
const MAX_ABS_DIFF_TOL: f32 = 5e-3;
const MIN_COSINE_SIM: f64 = 0.9999;
const LAYER_SCALARS: [f32; NUM_LAYERS] = [0.88, 1.12, 0.93, 1.07];

fn shared_vulkan_device() -> Arc<dyn ComputeDevice> {
    static DEVICE: OnceLock<Arc<dyn ComputeDevice>> = OnceLock::new();
    Arc::clone(DEVICE.get_or_init(|| {
        Arc::new(Context::new().expect("Mesa Lavapipe / Vulkan ComputeDevice must initialize"))
    }))
}

fn make_seeded_qlin(out_f: usize, in_f: usize, seed: u64, scale_boost: f32) -> QuantLinear {
    let words_per_row = in_f.div_euclid(8);
    let groups_per_row = in_f.div_euclid(QUANT_GROUP_SIZE);
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let w_q: Vec<u32> = (0..(out_f * words_per_row))
        .map(|idx| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1 + (idx as u64));
            (state >> 32) as u32
        })
        .collect();
    let in_u16 = u16::try_from(in_f.max(1)).expect("in_f fits u16");
    let base_scale = (scale_boost / f32::from(in_u16).sqrt()).max(1e-4);
    let mut scales = Vec::with_capacity(out_f * groups_per_row);
    let mut biases = Vec::with_capacity(out_f * groups_per_row);
    for g in 0..(out_f * groups_per_row) {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(0x1357_9BDF + (g as u64));
        let jitter = 0.75 + 0.50 * (f32::from(((state >> 40) & 0xFF) as u8) / 255.0);
        let s = base_scale * jitter;
        scales.push(half::bf16::from_f32(s));
        biases.push(half::bf16::from_f32(-7.5 * s));
    }
    QuantLinear::new(in_f, out_f, QUANT_GROUP_SIZE, w_q, scales, biases)
}

fn make_seeded_norm(dim: usize, seed: u64) -> RmsNorm {
    let mut state = seed ^ 0xD1B5_4A32_D192_ED03;
    let weights: Vec<f32> = (0..dim)
        .map(|i| {
            state = state
                .wrapping_mul(2_862_933_555_777_941_757)
                .wrapping_add(3 + (i as u64));
            0.80 + 0.40 * (f32::from(((state >> 40) & 0xFF) as u8) / 255.0)
        })
        .collect();
    RmsNorm::new(dim, RMS_EPS, weights)
}

fn build_seeded_gemma4_model(
    device: Arc<dyn ComputeDevice>,
    final_logit_softcap: Option<f32>,
) -> Model {
    let mut config = ModelConfig::from_json_str(
        &TinyModelSpec {
            num_layers: NUM_LAYERS,
            num_experts: 2,
            hidden_size: HIDDEN_DIM,
            intermediate_size: INTERMEDIATE_DIM,
            group_size: QUANT_GROUP_SIZE,
            vocab_size: VOCAB_SIZE,
        }
        .config_json_string(),
    )
    .expect("valid TinyModelSpec config");
    config.num_attention_heads = NUM_HEADS;
    config.num_key_value_heads = NUM_KV_HEADS;
    config.head_dim = HEAD_DIM;
    config.max_position_embeddings = 512;
    config.tie_word_embeddings = true;

    let mut plans = Vec::with_capacity(NUM_LAYERS);
    let mut layers = Vec::with_capacity(NUM_LAYERS);
    let mut gemma4_layers = Vec::with_capacity(NUM_LAYERS);

    for (l, &scalar) in LAYER_SCALARS.iter().enumerate() {
        let seed_base = 0x517C_C1B7_0000_u64 + (l as u64) * 0x100;
        let plan = LayerPlan {
            layer_idx: LayerIdx::new(l),
            attention: AttentionKind::Gqa,
            attn_cfg: CfgIdx::new(0),
            mlp: MlpKind::Dense,
            mlp_cfg: CfgIdx::new(0),
        };
        plans.push(plan);

        let kv_shared_from = match l {
            2 => Some(0),
            3 => Some(1),
            _ => None,
        };
        let prop_factor = if l % 2 == 1 { Some(0.5) } else { None };
        let gqa = GqaAttention::new(
            GqaConfig {
                num_heads: NUM_HEADS,
                num_kv_heads: NUM_KV_HEADS,
                head_dim: HEAD_DIM,
                softcap: 0.0,
                sliding_window: 0,
                rope_theta: 10_000.0,
                rope_style: RopeStyle::Neox,
                attn_output_gate: false,
                partial_rotary_factor: 1.0,
            },
            GqaProjections {
                q_proj: make_seeded_qlin(NUM_HEADS * HEAD_DIM, HIDDEN_DIM, seed_base + 1, 0.35),
                k_proj: make_seeded_qlin(NUM_KV_HEADS * HEAD_DIM, HIDDEN_DIM, seed_base + 2, 0.35),
                v_proj: make_seeded_qlin(NUM_KV_HEADS * HEAD_DIM, HIDDEN_DIM, seed_base + 3, 0.35),
                o_proj: make_seeded_qlin(HIDDEN_DIM, NUM_HEADS * HEAD_DIM, seed_base + 4, 0.35),
                q_norm: Some(make_seeded_norm(HEAD_DIM, seed_base + 11)),
                k_norm: if kv_shared_from.is_none() {
                    Some(make_seeded_norm(HEAD_DIM, seed_base + 12))
                } else {
                    None
                },
            },
        )
        .with_gemma4_options(RMS_EPS, prop_factor);

        let dense_mlp = DenseMlp::new(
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
            mlp: MlpModule::Dense(Box::new(dense_mlp)),
            prerouter: None,
        });

        gemma4_layers.push(Gemma4LayerExt {
            pre_feedforward_layernorm: make_seeded_norm(HIDDEN_DIM, seed_base + 15),
            post_feedforward_layernorm: make_seeded_norm(HIDDEN_DIM, seed_base + 16),
            kv_shared_from,
            per_layer_input_gate: Some(make_seeded_qlin(PLE_DIM, HIDDEN_DIM, seed_base + 8, 0.35)),
            per_layer_projection: Some(make_seeded_qlin(HIDDEN_DIM, PLE_DIM, seed_base + 9, 0.35)),
            post_per_layer_input_norm: Some(make_seeded_norm(HIDDEN_DIM, seed_base + 17)),
            layer_scalar: Some(scalar),
        });
    }

    let gemma4_cfg_json = serde_json::json!({
        "architectures": ["Gemma4ForCausalLM"],
        "model_type": "gemma4_text",
        "hidden_size": HIDDEN_DIM,
        "num_hidden_layers": NUM_LAYERS,
        "vocab_size": VOCAB_SIZE,
        "intermediate_size": INTERMEDIATE_DIM,
        "num_attention_heads": NUM_HEADS,
        "num_key_value_heads": NUM_KV_HEADS,
        "head_dim": HEAD_DIM,
        "max_position_embeddings": 512
    });
    let spec = ArchRegistry::resolve(None, &gemma4_cfg_json)
        .expect("resolve Gemma4 arch")
        .spec(&gemma4_cfg_json)
        .expect("build Gemma4 spec");

    // Scale `lm_head` (`0.45`) so un-softcapped raw logits exceed `1.5 * FINAL_LOGIT_SOFTCAP`,
    // ensuring `final_logit_softcap` is exercised non-vacuously on GPU while keeping `BlockQ8_1`
    // CPU activation-quantization noise within `< 5e-3`.
    let shared_embed_head = make_seeded_qlin(VOCAB_SIZE, HIDDEN_DIM, 0xCAFE_0001, 0.45);
    let embed_scale = f32::from(u16::try_from(HIDDEN_DIM).expect("hidden fits u16")).sqrt();

    Model::new(
        device,
        config,
        plans,
        shared_embed_head.clone(),
        layers,
        make_seeded_norm(HIDDEN_DIM, 0xCAFE_0002),
        shared_embed_head,
    )
    .with_spec(spec)
    .with_gemma4_ext(Gemma4ModelExt {
        embed_scale,
        final_logit_softcap,
        per_layer_embed: Some(Gemma4PerLayerInput {
            ple_dim: PLE_DIM,
            num_layers: NUM_LAYERS,
            embed_tokens_per_layer: make_seeded_qlin(
                VOCAB_SIZE,
                NUM_LAYERS * PLE_DIM,
                0xCAFE_0003,
                0.35,
            ),
            per_layer_model_projection: make_seeded_qlin(
                NUM_LAYERS * PLE_DIM,
                HIDDEN_DIM,
                0xCAFE_0004,
                0.35,
            ),
            per_layer_projection_norm: make_seeded_norm(PLE_DIM, 0xCAFE_0005),
        }),
        layers: gemma4_layers,
    })
}

fn compare_logits(label: &str, gpu: &[f32], cpu: &[f32], softcap: f32) {
    assert_eq!(gpu.len(), cpu.len(), "{label}: logit length mismatch");
    let mut max_abs_diff = 0.0_f32;
    let mut dot = 0.0_f64;
    let mut norm_g = 0.0_f64;
    let mut norm_c = 0.0_f64;
    for (&g, &c) in gpu.iter().zip(cpu.iter()) {
        assert!(g.is_finite(), "{label}: GPU logit is non-finite ({g})");
        assert!(c.is_finite(), "{label}: CPU logit is non-finite ({c})");
        assert!(
            g >= -softcap && g <= softcap,
            "{label}: GPU logit {g} violated final_logit_softcap [-{softcap}, +{softcap}]"
        );
        max_abs_diff = max_abs_diff.max((g - c).abs());
        dot += f64::from(g) * f64::from(c);
        norm_g += f64::from(g) * f64::from(g);
        norm_c += f64::from(c) * f64::from(c);
    }
    let denom = (norm_g.sqrt() * norm_c.sqrt()).max(1e-12);
    let cos_sim = dot / denom;
    eprintln!("{label}: max_abs_diff={max_abs_diff:.6}, cos_sim={cos_sim:.8}");
    assert!(
        max_abs_diff < MAX_ABS_DIFF_TOL,
        "{label}: max_abs_diff {max_abs_diff:.6} >= {MAX_ABS_DIFF_TOL} (cos_sim={cos_sim:.8})"
    );
    assert!(
        cos_sim > MIN_COSINE_SIM,
        "{label}: cosine similarity {cos_sim:.8} <= {MIN_COSINE_SIM} (max_abs_diff={max_abs_diff:.6})"
    );
}

fn drive_sm_sync(sm: &mut DecodeStateMachine<'_>) -> flm_common::Result<()> {
    while !sm.is_done() {
        match sm.step() {
            DecodeStep::Record(_) => sm.advance_record()?,
            DecodeStep::AwaitRouting(layer) => sm.wait_routing_sync(layer)?,
            DecodeStep::AwaitToken => sm.wait_token_sync()?,
            DecodeStep::Done(_) => break,
        }
    }
    Ok(())
}

fn shared_gemma4_gpu_model() -> Arc<Model> {
    static MODEL: OnceLock<Arc<Model>> = OnceLock::new();
    Arc::clone(MODEL.get_or_init(|| {
        let model = build_seeded_gemma4_model(shared_vulkan_device(), Some(FINAL_LOGIT_SOFTCAP));
        model
            .ensure_kernels()
            .expect("compile shared KernelRegistry once");
        model
            .ensure_graph_weights()
            .expect("upload shared GraphWeights once");
        Arc::new(model)
    }))
}

#[test]
fn test_l172_b1_decode_state_machine_runs_pure_gpu_with_zero_shared_kv_alloc() {
    let model = shared_gemma4_gpu_model();
    let unsoftcapped_cpu_model =
        build_seeded_gemma4_model(Arc::new(flm_ops::CpuDevice::new()), None);
    assert!(model.gemma4_ext.is_some());

    let token = 37_u32;

    // Verify raw pre-softcap logits exceed `FINAL_LOGIT_SOFTCAP` so softcap check is non-vacuous.
    let mut raw_cpu_state = unsoftcapped_cpu_model.create_state();
    let mut raw_logits = vec![0.0_f32; VOCAB_SIZE];
    unsoftcapped_cpu_model
        .forward(&[token], &mut raw_cpu_state, &mut raw_logits)
        .expect("CPU unsoftcapped forward");
    let raw_max_abs = raw_logits.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
    assert!(
        raw_max_abs > FINAL_LOGIT_SOFTCAP * 1.5,
        "fixture must produce raw logits > 1.5 * softcap ({FINAL_LOGIT_SOFTCAP}), got {raw_max_abs}"
    );

    // CPU reference single-token forward
    let mut cpu_model_state = model.create_state();
    let mut cpu_logits = vec![0.0_f32; VOCAB_SIZE];
    model
        .forward(&[token], &mut cpu_model_state, &mut cpu_logits)
        .expect("CPU reference forward");

    // GPU DecodeStateMachine single-token forward
    let mut gpu_session = SessionState::for_model(&model);
    gpu_session.set_cpu_logits_required(true);
    let mut gpu_logits = vec![0.0_f32; VOCAB_SIZE];
    {
        let mut sm = DecodeStateMachine::new(&model, token, &mut gpu_session, &mut gpu_logits)
            .expect("DecodeStateMachine::new on Gemma-4");
        assert!(
            sm.gpu.is_some(),
            "DecodeStateMachine must keep GPU state active on Gemma-4"
        );
        assert!(
            !sm.is_cpu_fallback,
            "DecodeStateMachine must not fall back to CPU on Gemma-4"
        );
        drive_sm_sync(&mut sm).expect("drive_sm_sync");
        assert_eq!(sm.exec_tier(), DecodeExecTier::FullGpu);
        assert_eq!(
            sm.per_layer_waits, 0,
            "Pure-GPU Gemma-4 decode must incur zero per-layer CPU waits/readbacks"
        );
        assert_eq!(
            sm.queue_submissions_per_token(),
            1,
            "Pure-GPU Gemma-4 decode must submit in a single CommandStream"
        );
    }

    assert!(gpu_session.gpu_state.is_some());
    assert!(gpu_session.model_state.layers[0].has_device_allocation());
    assert!(gpu_session.model_state.layers[1].has_device_allocation());
    assert!(
        !gpu_session.model_state.layers[2].has_device_allocation(),
        "kv_shared_from layer 2 must hold 0 B of duplicate GPU KV allocation"
    );
    assert!(
        !gpu_session.model_state.layers[3].has_device_allocation(),
        "kv_shared_from layer 3 must hold 0 B of duplicate GPU KV allocation"
    );

    compare_logits(
        "single-token GPU DecodeStateMachine",
        &gpu_logits,
        &cpu_logits,
        FINAL_LOGIT_SOFTCAP,
    );
}

#[test]
fn test_l172_b1_batched_gpu_prefill_and_multistep_decode_parity() {
    let model = shared_gemma4_gpu_model();

    let prompt = [7_u32, 42, 99, 113];
    let decode_tokens = [19_u32, 64, 121];

    // 1. CPU reference batched prefill (M = 4)
    let mut cpu_model_state = model.create_state();
    let mut cpu_prefill_logits = vec![0.0_f32; VOCAB_SIZE];
    model
        .forward_batch(&prompt, &mut cpu_model_state, Some(&mut cpu_prefill_logits))
        .expect("CPU forward_batch prefill");

    // 2. Pure-GPU batched prefill (M = 4)
    let mut gpu_session = SessionState::for_model(&model);
    gpu_session.set_cpu_logits_required(true);
    let mut gpu_prefill_logits = vec![0.0_f32; VOCAB_SIZE];
    reset_prefill_host_syncs_total();
    reset_prefill_attention_dispatch_groups_total();

    prefill(
        &model,
        &prompt,
        &mut gpu_session,
        None,
        &mut gpu_prefill_logits,
    )
    .expect("GPU batched prefill on Gemma-4");

    assert!(
        gpu_session.gpu_state.is_some(),
        "GPU batched prefill must populate SessionState::gpu_state"
    );
    assert!(
        prefill_attention_dispatch_groups_total() >= NUM_LAYERS as u64,
        "GPU batched prefill must record GPU attention across all {NUM_LAYERS} layers"
    );
    assert_eq!(
        prefill_host_syncs_total(),
        1,
        "GPU batched prefill must finish in 1 chunk fence without mid-layer CPU bounce"
    );
    assert!(
        !gpu_session.model_state.layers[2].has_device_allocation()
            && !gpu_session.model_state.layers[3].has_device_allocation(),
        "kv_shared_from layers must keep 0 B of duplicate GPU KV allocation after prefill"
    );

    compare_logits(
        "batched GPU prefill (M = 4)",
        &gpu_prefill_logits,
        &cpu_prefill_logits,
        FINAL_LOGIT_SOFTCAP,
    );

    // 3. Multi-step pure-GPU decode after prefill vs CPU Model::forward step-by-step
    for (step_idx, &tok) in decode_tokens.iter().enumerate() {
        let mut cpu_step_logits = vec![0.0_f32; VOCAB_SIZE];
        model
            .forward(&[tok], &mut cpu_model_state, &mut cpu_step_logits)
            .expect("CPU step forward");

        let mut gpu_step_logits = vec![0.0_f32; VOCAB_SIZE];
        {
            let mut sm =
                DecodeStateMachine::new(&model, tok, &mut gpu_session, &mut gpu_step_logits)
                    .expect("DecodeStateMachine::new post-prefill");
            assert!(sm.gpu.is_some() && !sm.is_cpu_fallback);
            drive_sm_sync(&mut sm).expect("drive_sm_sync");
            assert_eq!(sm.per_layer_waits, 0);
            assert_eq!(sm.queue_submissions_per_token(), 1);
        }

        compare_logits(
            &format!("post-prefill GPU decode step {step_idx} (tok={tok})"),
            &gpu_step_logits,
            &cpu_step_logits,
            FINAL_LOGIT_SOFTCAP,
        );
    }
}

#[test]
fn test_l172_b1_shared_kv_zero_heads_and_qkv_bias_device_bytes() {
    let model = shared_gemma4_gpu_model();

    // 1. Model::create_state() initializes kv_shared_from follower layers (2, 3) with num_kv_heads() == 0.
    let model_state = model.create_state();
    assert_eq!(model_state.layers[0].num_kv_heads(), NUM_KV_HEADS);
    assert_eq!(model_state.layers[1].num_kv_heads(), NUM_KV_HEADS);
    assert_eq!(model_state.layers[2].num_kv_heads(), 0);
    assert_eq!(model_state.layers[3].num_kv_heads(), 0);

    // 2. Engine::create_session() passes assert_kv_budget_parity and keeps zero VkBuffer allocation
    //    on kv_shared_from follower layers BEFORE, DURING, and AFTER ensure_gpu_state.
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());
    let engine = Engine::new(Arc::clone(&model), tokenizer, GenerationConfig::default())
        .expect("Engine::new on Gemma-4 with kv_shared_from");
    let mut session = engine
        .create_session()
        .expect("Engine::create_session on Gemma-4");

    assert_eq!(session.model_state.layers[0].num_kv_heads(), NUM_KV_HEADS);
    assert_eq!(session.model_state.layers[1].num_kv_heads(), NUM_KV_HEADS);
    assert_eq!(session.model_state.layers[2].num_kv_heads(), 0);
    assert_eq!(session.model_state.layers[3].num_kv_heads(), 0);
    assert!(!session.model_state.layers[2].has_device_allocation());
    assert!(!session.model_state.layers[3].has_device_allocation());

    let before_follower_ensure = model
        .context
        .memory_usage()
        .expect("Vulkan Context tracks memory_usage")
        .allocated_bytes;
    session.model_state.layers[2]
        .ensure_device_capacity(model.context.as_ref(), 64, 0, 512)
        .expect("ensure_device_capacity on follower layer 2");
    session.model_state.layers[3]
        .ensure_device_capacity(model.context.as_ref(), 64, 0, 512)
        .expect("ensure_device_capacity on follower layer 3");
    let after_follower_ensure = model
        .context
        .memory_usage()
        .expect("Vulkan Context tracks memory_usage")
        .allocated_bytes;
    assert_eq!(
        after_follower_ensure, before_follower_ensure,
        "ensure_device_capacity on kv_shared_from follower layers must allocate 0 device bytes"
    );
    assert!(!session.model_state.layers[2].has_device_allocation());
    assert!(!session.model_state.layers[3].has_device_allocation());

    session
        .ensure_gpu_state(&model)
        .expect("SessionState::ensure_gpu_state on Gemma-4");
    assert!(session.model_state.layers[0].has_device_allocation());
    assert!(session.model_state.layers[1].has_device_allocation());
    assert!(
        !session.model_state.layers[2].has_device_allocation(),
        "kv_shared_from layer 2 must allocate 0 VkBuffers during ensure_gpu_state"
    );
    assert!(
        !session.model_state.layers[3].has_device_allocation(),
        "kv_shared_from layer 3 must allocate 0 VkBuffers during ensure_gpu_state"
    );
    assert_eq!(session.model_state.layers[2].num_kv_heads(), 0);
    assert_eq!(session.model_state.layers[3].num_kv_heads(), 0);

    // 3. Gemma4LayerWeights::device_bytes() accounts for q_bias, k_bias, and v_bias when present.
    let device = shared_vulkan_device();
    let unbiased_model = build_seeded_gemma4_model(Arc::clone(&device), Some(FINAL_LOGIT_SOFTCAP));
    let unbiased_gw = GraphWeights::upload(&unbiased_model).expect("upload unbiased GraphWeights");
    let unbiased_l0_bytes = unbiased_gw.gemma4().expect("gemma4 weights").layers[0]
        .as_ref()
        .expect("layer 0 active")
        .device_bytes();

    let mut biased_model = build_seeded_gemma4_model(device, Some(FINAL_LOGIT_SOFTCAP));
    let q_dim = NUM_HEADS * HEAD_DIM;
    let kv_dim = NUM_KV_HEADS * HEAD_DIM;
    if let AttentionModule::Gqa(ref mut gqa0) = biased_model.layers[0].attention {
        gqa0.q_bias = Some(vec![0.125_f32; q_dim]);
        gqa0.k_bias = Some(vec![-0.25_f32; kv_dim]);
        gqa0.v_bias = Some(vec![0.375_f32; kv_dim]);
    }
    let biased_gw = GraphWeights::upload(&biased_model).expect("upload biased GraphWeights");
    let biased_l0 = biased_gw.gemma4().expect("gemma4 weights").layers[0]
        .as_ref()
        .expect("layer 0 active");
    let expected_bias_bytes = ((q_dim + 2 * kv_dim) * size_of::<f32>()) as u64;
    assert_eq!(
        biased_l0.device_bytes(),
        unbiased_l0_bytes + expected_bias_bytes,
        "Gemma4LayerWeights::device_bytes() must include q_bias + k_bias + v_bias bytes"
    );
}
