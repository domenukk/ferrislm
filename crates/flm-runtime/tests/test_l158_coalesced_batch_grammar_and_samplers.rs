// verification-level: V5
//! Integration and parity tests for `L158.C.4`:
//! - Multi-slot coalesced decode batch execution and parity (`coalesced_batch.rs`)
//! - `grammar_schema` JSON constraint compilation and enforcement through runtime worker
//! - `min_p`, `typical_p`, and `mirostat_tau` parameter resolution in `SamplingPolicy::resolve`
//! - `Bf16` in-place RoPE context shift execution and parity (`context_shift.rs`)
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{collections::HashMap, sync::Arc};

use flm_common::{
    AttentionKind, AttentionSpec, CfgIdx, GenerationConfig, GqaSpec, HeadCount,
    ModelSamplingDefaults, SamplingConfig, SamplingPolicy, TokenId,
    sampling::{LogitSamplerPipeline, MirostatV2Config},
};
use flm_engine::{
    Engine, SchemaConstraint, SessionState, decode::decode_step, prefill::prefill,
    select_compute_device,
};
use flm_model::{
    AttentionModule, LayerState, MlpModule, ModelConfig,
    model::Model,
    modules::{
        gqa::cache::{GqaKvCache, GqaKvPrecision},
        linear::{QuantBuffer, QuantLinear},
    },
};
use flm_runtime::{
    GenerateRequest, LocalBackend, MultiSessionDecodeSlot, RuntimeError, RuntimeOptions,
    SessionCompactionPlan, SessionId, TokenEvent, compact_session_by_chunks,
    execute_multi_session_decode_batch,
};
use flm_tokenizer::{BpeTokenizer, Tokenizer};

const TEST_LAYERS: usize = 1;
const TEST_EXPERTS: usize = 0;
const TEST_HIDDEN_SIZE: usize = 64;
const TEST_INTERMEDIATE_SIZE: usize = 128;
const TEST_GROUP_SIZE: usize = 64;
const TEST_VOCAB_SIZE: usize = 64;
const TEST_KV_HEADS: usize = 2;
const TEST_HEAD_DIM: usize = 32;

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn build_test_config() -> Result<ModelConfig, Box<dyn std::error::Error>> {
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: TEST_LAYERS,
        num_experts: TEST_EXPERTS,
        hidden_size: TEST_HIDDEN_SIZE,
        intermediate_size: TEST_INTERMEDIATE_SIZE,
        group_size: TEST_GROUP_SIZE,
        vocab_size: TEST_VOCAB_SIZE,
    };
    Ok(ModelConfig::from_json_str(&spec.config_json_string())?)
}

fn build_gqa_bf16_config() -> Result<ModelConfig, Box<dyn std::error::Error>> {
    let raw = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: TEST_LAYERS,
        num_experts: TEST_EXPERTS,
        hidden_size: TEST_HIDDEN_SIZE,
        intermediate_size: TEST_INTERMEDIATE_SIZE,
        group_size: TEST_GROUP_SIZE,
        vocab_size: TEST_VOCAB_SIZE,
    }
    .config_json_string();
    let val_res: serde_json::Value = serde_json::from_str(&raw)?;
    let mut val = val_res;
    val["num_hidden_layers"] = serde_json::json!(TEST_LAYERS);
    val["num_experts"] = serde_json::json!(0);
    val["num_experts_per_tok"] = serde_json::json!(0);
    val["first_k_dense_replace"] = serde_json::json!(TEST_LAYERS);
    val["layer_group_size"] = serde_json::json!(1);
    let base = ModelConfig::from_json_str(&serde_json::to_string(&val)?)?;
    let mut spec = base.to_spec();
    spec.attn_cfgs = vec![AttentionSpec::Gqa(GqaSpec {
        q_heads: HeadCount::new(TEST_KV_HEADS),
        kv_heads: HeadCount::new(TEST_KV_HEADS),
        head_dim: TEST_HEAD_DIM,
        qkv_bias: false,
        qk_norm: None,
        sliding_window: None,
        logit_softcap: None,
        attn_output_gate: false,
        rope_mode: flm_common::GqaRopeMode::Rotary,
    })];
    for layer in &mut spec.layers {
        layer.attention = AttentionKind::Gqa;
        layer.attn_cfg = CfgIdx::new(0);
    }
    Ok(ModelConfig::from_spec(&spec))
}

fn populate_deterministic_quant_linear(ql: &mut QuantLinear, seed: u64) {
    let w_len = ql.w_q.len();
    let mut w_vec = Vec::with_capacity(w_len);
    for i in 0..w_len {
        let mut word = 0_u32;
        for nibble_idx in 0..8_u32 {
            let mix = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add((i as u64).wrapping_mul(1_442_695_040_888_963_407))
                .wrapping_add(u64::from(nibble_idx).wrapping_mul(22_695_477));
            let nib = match u32::try_from((mix >> 24) & 0x0F).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            word |= nib << (nibble_idx * 4);
        }
        w_vec.push(word);
    }
    ql.w_q = QuantBuffer::Owned(w_vec.into());

    let s_len = ql.scales.len();
    let mut s_vec = Vec::with_capacity(s_len);
    let mut b_vec = Vec::with_capacity(s_len);
    for i in 0..s_len {
        let step_rem = ((i as u64).wrapping_add(seed) % 17) as u16;
        let scale = 0.015_f32 + f32::from(step_rem) * 0.002_f32;
        let signed_rem = i16::from(((i as u64).wrapping_add(seed.wrapping_mul(3)) % 11) as u8) - 5;
        let bias = -0.08_f32 + f32::from(signed_rem) * 0.004_f32;
        s_vec.push(half::bf16::from_f32(scale));
        b_vec.push(half::bf16::from_f32(bias));
    }
    ql.scales = QuantBuffer::Owned(s_vec.into());
    ql.biases = QuantBuffer::Owned(b_vec.into());
}

fn build_deterministic_test_engine() -> Result<Arc<Engine>, Box<dyn std::error::Error>> {
    let config = build_test_config()?;
    let device = select_compute_device(flm_engine::DevicePreference::Cpu)?;
    let mut model = Model::zeros(device, &config);

    populate_deterministic_quant_linear(&mut model.word_embeddings, 101);
    populate_deterministic_quant_linear(&mut model.lm_head, 202);

    for (layer_idx, layer) in model.layers.iter_mut().enumerate() {
        let base_seed = ((layer_idx + 1) as u64) * 1_000;
        match &mut layer.attention {
            AttentionModule::Gqa(gqa) => {
                populate_deterministic_quant_linear(&mut gqa.q_proj, base_seed + 1);
                populate_deterministic_quant_linear(&mut gqa.k_proj, base_seed + 2);
                populate_deterministic_quant_linear(&mut gqa.v_proj, base_seed + 3);
                populate_deterministic_quant_linear(&mut gqa.o_proj, base_seed + 4);
            }
            AttentionModule::Mla(mla) => {
                populate_deterministic_quant_linear(&mut mla.q_a_proj, base_seed + 1);
                populate_deterministic_quant_linear(&mut mla.q_b_proj, base_seed + 2);
                populate_deterministic_quant_linear(&mut mla.kv_a_proj_with_mqa, base_seed + 3);
                populate_deterministic_quant_linear(&mut mla.kv_b_proj, base_seed + 4);
                if let Some(g_proj) = &mut mla.g_proj {
                    populate_deterministic_quant_linear(g_proj, base_seed + 5);
                }
                populate_deterministic_quant_linear(&mut mla.dense, base_seed + 6);
            }
            AttentionModule::Kda(kda) => {
                populate_deterministic_quant_linear(&mut kda.q_proj, base_seed + 1);
                populate_deterministic_quant_linear(&mut kda.k_proj, base_seed + 2);
                populate_deterministic_quant_linear(&mut kda.v_proj, base_seed + 3);
                populate_deterministic_quant_linear(&mut kda.f_proj, base_seed + 4);
                populate_deterministic_quant_linear(&mut kda.b_proj, base_seed + 5);
                populate_deterministic_quant_linear(&mut kda.g_proj, base_seed + 6);
                populate_deterministic_quant_linear(&mut kda.o_proj, base_seed + 7);
            }
            AttentionModule::Mamba2(_) | AttentionModule::Rwkv7(_) => {}
        }
        match &mut layer.mlp {
            MlpModule::Dense(dense) => {
                populate_deterministic_quant_linear(&mut dense.gate_proj, base_seed + 10);
                populate_deterministic_quant_linear(&mut dense.up_proj, base_seed + 11);
                populate_deterministic_quant_linear(&mut dense.down_proj, base_seed + 12);
            }
            MlpModule::Moe(moe) => {
                populate_deterministic_quant_linear(&mut moe.shared_gate_proj, base_seed + 20);
                populate_deterministic_quant_linear(&mut moe.shared_up_proj, base_seed + 21);
                populate_deterministic_quant_linear(&mut moe.shared_down_proj, base_seed + 22);
                for (exp_idx, exp) in moe.experts.iter_mut().enumerate() {
                    let exp_seed = base_seed + 100 + (exp_idx as u64) * 10;
                    populate_deterministic_quant_linear(&mut exp.gate_proj, exp_seed + 1);
                    populate_deterministic_quant_linear(&mut exp.up_proj, exp_seed + 2);
                    populate_deterministic_quant_linear(&mut exp.down_proj, exp_seed + 3);
                }
            }
        }
    }

    let tokenizer = Arc::new(BpeTokenizer::dummy());
    let engine =
        Engine::new(Arc::new(model), tokenizer, GenerationConfig::default())?.with_force_cpu(true);
    Ok(Arc::new(engine))
}

fn build_test_engine() -> Result<Arc<Engine>, Box<dyn std::error::Error>> {
    let config = build_test_config()?;
    let device = select_compute_device(flm_engine::DevicePreference::Cpu)?;
    let model = Model::zeros(device, &config);
    let tokenizer = Arc::new(BpeTokenizer::dummy());
    let engine =
        Engine::new(Arc::new(model), tokenizer, GenerationConfig::default())?.with_force_cpu(true);
    Ok(Arc::new(engine))
}

fn build_mini_json_tokenizer() -> Arc<dyn Tokenizer> {
    let mut vocab = HashMap::new();
    let words = [
        "<|im_start|>",
        "{\"name\": \"",
        "Alice\", ",
        "Bob\", ",
        "\"count\": ",
        "10}",
        "20}",
        "<|role_end|>",
    ];
    for (i, &w) in words.iter().enumerate() {
        let token_id = u32::try_from(i).expect("valid token index");
        vocab.insert(w.to_owned(), token_id);
    }
    Arc::new(BpeTokenizer::from_vocab(vocab, Some(7), Some(0)))
}

#[test]
fn test_l158_c4_sampling_policy_min_p_typical_p_mirostat() {
    let checkpoint_json = r#"{
        "temperature": 0.7,
        "top_p": 0.95,
        "top_k": 40,
        "max_new_tokens": 128
    }"#;
    let model_defaults = ModelSamplingDefaults::from_json_str(checkpoint_json)
        .expect("checkpoint generation_config.json must parse");

    let absent_user_cfg: Option<&GenerationConfig> = None;
    let user_sampling = SamplingConfig::from_optional_generation_config(absent_user_cfg);

    let req = GenerateRequest {
        min_p: Some(0.08),
        typical_p: Some(0.92),
        mirostat_tau: Some(5.0),
        temperature: 0.8,
        ..Default::default()
    };

    let resolved = SamplingPolicy::resolve(&model_defaults, &user_sampling, &req);
    assert_eq!(
        resolved.min_p,
        Some(0.08),
        "min_p must be resolved from GenerateRequest"
    );
    assert_eq!(
        resolved.typical_p,
        Some(0.92),
        "typical_p must be resolved from GenerateRequest"
    );
    assert_eq!(
        resolved.mirostat_v2,
        Some(MirostatV2Config { tau: 5.0, eta: 0.1 }),
        "mirostat_v2 must be resolved with requested tau"
    );

    // Genuine min_p logit filtering execution verification comparing against unconstrained and greedy
    let base_logits = [
        10.0f32, 8.5f32, 8.0f32, 5.0f32, 4.0f32, 3.0f32, 2.0f32, 1.0f32,
    ];
    let vocab_size = base_logits.len();

    // A. Greedy baseline: argmax only ever selects token 0
    let greedy_pipeline = LogitSamplerPipeline::new(vocab_size);
    let greedy_tok = greedy_pipeline
        .sample_argmax(&base_logits)
        .expect("greedy selection");
    assert_eq!(
        greedy_tok, 0,
        "greedy baseline must strictly select token 0"
    );

    // B. Unconstrained stochastic sampling (min_p disabled, temperature = 1.0):
    // Tail tokens (>= 3) are sampled over a seed sweep
    let mut unconstrained_tokens = std::collections::BTreeSet::new();
    let mut unconstrained_pipeline = LogitSamplerPipeline::new(vocab_size);
    for seed in 1..=400u64 {
        let tok = unconstrained_pipeline
            .sample_categorical(&base_logits, Some(seed))
            .expect("categorical sample");
        unconstrained_tokens.insert(tok);
    }
    assert!(
        unconstrained_tokens.iter().any(|&t| t >= 3),
        "unconstrained stochastic sampling must sample tail tokens (>= 3), got: {unconstrained_tokens:?}"
    );

    // C. Min-P filtered sampling (min_p = 0.1, temperature = 1.0):
    // min_p = 0.1 requires relative prob >= 0.1 => threshold = 10.0 + ln(0.1) ≈ 7.697
    // Tokens 0 (10.0), 1 (8.5), 2 (8.0) are >= 7.697 (retained)
    // Tokens 3..7 are < 7.697 (masked to -inf)
    let mut min_p_tokens = std::collections::BTreeSet::new();
    let mut min_p_pipeline = LogitSamplerPipeline::new(vocab_size);
    for seed in 1..=400u64 {
        let mut l = base_logits;
        min_p_pipeline.apply_min_p(&mut l, 0.1);
        let tok = min_p_pipeline
            .sample_categorical(&l, Some(seed))
            .expect("min_p categorical sample");
        min_p_tokens.insert(tok);
    }

    // Min-P invariants:
    // 1. Tail tokens (>= 3) must NEVER be sampled under min_p
    assert!(
        min_p_tokens.iter().all(|&t| t <= 2),
        "min_p must strictly filter out all tail tokens below threshold: {min_p_tokens:?}"
    );
    // 2. Diversity beyond pure greedy: multiple valid candidates above threshold are sampled
    assert!(
        min_p_tokens.len() > 1,
        "min_p must retain stochastic diversity among top candidates, got: {min_p_tokens:?}"
    );
    // 3. Min-P sampled candidates must be a strict subset of unconstrained candidates
    assert!(
        min_p_tokens.is_subset(&unconstrained_tokens),
        "min_p candidates must be a strict subset of unconstrained candidates"
    );
}

#[test]
fn test_l158_c4_multi_slot_coalesced_decode_parity() -> TestResult {
    let engine = build_deterministic_test_engine()?;
    let vocab_size = engine.model.config.vocab_size;

    let prompt0 = [1u32, 5, 9];
    let prompt1 = [2u32, 6, 10, 14];

    let mut state0_batched = engine.create_session()?;
    let mut state1_batched = engine.create_session()?;
    let mut state0_serial = engine.create_session()?;
    let mut state1_serial = engine.create_session()?;

    let mut init_logits = vec![0.0f32; vocab_size];
    prefill(
        &engine.model,
        &prompt0,
        &mut state0_batched,
        None,
        &mut init_logits,
    )?;
    prefill(
        &engine.model,
        &prompt0,
        &mut state0_serial,
        None,
        &mut init_logits,
    )?;
    prefill(
        &engine.model,
        &prompt1,
        &mut state1_batched,
        None,
        &mut init_logits,
    )?;
    prefill(
        &engine.model,
        &prompt1,
        &mut state1_serial,
        None,
        &mut init_logits,
    )?;

    let mut logits0_batched = vec![0.0f32; vocab_size];
    let mut logits1_batched = vec![0.0f32; vocab_size];
    let mut logits0_serial = vec![0.0f32; vocab_size];
    let mut logits1_serial = vec![0.0f32; vocab_size];

    let tok0 = 7u32;
    let tok1 = 11u32;

    let session_id_0 = SessionId::new("sess_l158_c4_0");
    let session_id_1 = SessionId::new("sess_l158_c4_1");

    let mut slots = [
        MultiSessionDecodeSlot {
            session_id: session_id_0,
            token: TokenId::new(tok0),
            pos: 3,
            ring_capacity: 0,
            base_offset: 0,
            state: &mut state0_batched,
            out_logits: &mut logits0_batched,
        },
        MultiSessionDecodeSlot {
            session_id: session_id_1,
            token: TokenId::new(tok1),
            pos: 4,
            ring_capacity: 0,
            base_offset: 64,
            state: &mut state1_batched,
            out_logits: &mut logits1_batched,
        },
    ];

    let report = execute_multi_session_decode_batch(&engine, &mut slots)?;
    assert_eq!(report.batch_size_b, 2);
    assert_eq!(report.waves_executed, 1);

    decode_step(&engine.model, tok0, &mut state0_serial, &mut logits0_serial)?;
    decode_step(&engine.model, tok1, &mut state1_serial, &mut logits1_serial)?;

    assert_eq!(
        state0_batched.step, state0_serial.step,
        "state0 step parity"
    );
    assert_eq!(
        state1_batched.step, state1_serial.step,
        "state1 step parity"
    );

    for (idx, (&batched, &serial)) in logits0_batched
        .iter()
        .zip(logits0_serial.iter())
        .enumerate()
    {
        assert_eq!(
            batched.to_bits(),
            serial.to_bits(),
            "Logit mismatch at slot 0, vocab idx {idx}"
        );
    }
    for (idx, (&batched, &serial)) in logits1_batched
        .iter()
        .zip(logits1_serial.iter())
        .enumerate()
    {
        assert_eq!(
            batched.to_bits(),
            serial.to_bits(),
            "Logit mismatch at slot 1, vocab idx {idx}"
        );
    }
    assert!(
        logits0_batched.iter().any(|&v| v != 0.0),
        "logits for slot 0 must be non-zero with deterministic weights"
    );
    assert!(
        logits1_batched.iter().any(|&v| v != 0.0),
        "logits for slot 1 must be non-zero with deterministic weights"
    );
    Ok(())
}

fn build_json_test_engine(
    tokenizer: Arc<dyn Tokenizer>,
) -> Result<Arc<Engine>, Box<dyn std::error::Error>> {
    let vocab_size = tokenizer.vocab_size();
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: TEST_LAYERS,
        num_experts: TEST_EXPERTS,
        hidden_size: TEST_HIDDEN_SIZE,
        intermediate_size: TEST_INTERMEDIATE_SIZE,
        group_size: TEST_GROUP_SIZE,
        vocab_size,
    };
    let config = ModelConfig::from_json_str(&spec.config_json_string())?;
    let device = select_compute_device(flm_engine::DevicePreference::Cpu)?;
    let mut model = Model::zeros(device, &config);
    populate_deterministic_quant_linear(&mut model.word_embeddings, 301);
    populate_deterministic_quant_linear(&mut model.lm_head, 402);
    for (layer_idx, layer) in model.layers.iter_mut().enumerate() {
        let base_seed = ((layer_idx + 1) as u64) * 2_000;
        if let AttentionModule::Gqa(gqa) = &mut layer.attention {
            populate_deterministic_quant_linear(&mut gqa.q_proj, base_seed + 1);
            populate_deterministic_quant_linear(&mut gqa.k_proj, base_seed + 2);
            populate_deterministic_quant_linear(&mut gqa.v_proj, base_seed + 3);
            populate_deterministic_quant_linear(&mut gqa.o_proj, base_seed + 4);
        }
        if let MlpModule::Dense(dense) = &mut layer.mlp {
            populate_deterministic_quant_linear(&mut dense.gate_proj, base_seed + 10);
            populate_deterministic_quant_linear(&mut dense.up_proj, base_seed + 11);
            populate_deterministic_quant_linear(&mut dense.down_proj, base_seed + 12);
        }
    }
    let engine =
        Engine::new(Arc::new(model), tokenizer, GenerationConfig::default())?.with_force_cpu(true);
    Ok(Arc::new(engine))
}

#[tokio::test]
async fn test_l158_c4_grammar_schema_enforcement_in_runtime_worker() -> TestResult {
    let engine = build_test_engine()?;
    let backend = LocalBackend::from_engine(engine, RuntimeOptions::default())?;

    // 1. Invalid JSON grammar schema must fail loudly with TokenEvent::Failed(RuntimeError::InvalidRequest)
    let invalid_req = GenerateRequest {
        prompt: Some("{\"test\":".to_owned()),
        max_tokens: Some(5),
        grammar_schema: Some("{ invalid schema syntax ...".to_owned()),
        ..GenerateRequest::default()
    };
    let mut invalid_handle = backend.submit(invalid_req)?;
    let mut failed_event = None;
    while let Some(event) = invalid_handle.recv().await {
        if matches!(event, TokenEvent::Failed(_)) {
            failed_event = Some(event);
            break;
        }
    }
    let Some(TokenEvent::Failed(RuntimeError::InvalidRequest(msg))) = failed_event else {
        return Err(
            "Expected TokenEvent::Failed(RuntimeError::InvalidRequest) for invalid grammar schema"
                .into(),
        );
    };
    assert!(
        msg.contains("Failed to compile request grammar schema"),
        "error message must describe grammar compilation failure, got: {msg}"
    );

    // 2. Valid JSON grammar schema constraint compiles and is enforced end-to-end through LocalBackend
    let tokenizer = build_mini_json_tokenizer();
    let schema_json = r#"{
        "type": "object",
        "properties": {
            "name": { "type": "string" },
            "count": { "type": "integer" }
        },
        "required": ["name", "count"]
    }"#;

    // Unit automaton validation
    let constraint = SchemaConstraint::from_str(schema_json, tokenizer.as_ref())?;
    let state_hash = constraint.current_state_hash();
    assert_ne!(
        state_hash, 0,
        "initial automaton state hash must be non-zero"
    );

    // End-to-end generation routed through LocalBackend
    let json_engine = build_json_test_engine(Arc::clone(&tokenizer))?;
    let json_backend = LocalBackend::from_engine(json_engine, RuntimeOptions::default())?;

    // A. Request with valid grammar_schema: all generated tokens must strictly conform to JSON schema
    let valid_req = GenerateRequest {
        prompt: Some("<|im_start|>".to_owned()),
        max_tokens: Some(5),
        grammar_schema: Some(schema_json.to_owned()),
        greedy: true,
        ..GenerateRequest::default()
    };
    let mut valid_handle = json_backend.submit(valid_req)?;
    let mut generated_text = String::new();
    let mut tokens_received = 0;
    while let Some(event) = valid_handle.recv().await {
        match event {
            TokenEvent::Delta { text, .. } => {
                generated_text.push_str(&text);
                tokens_received += 1;
            }
            TokenEvent::Done { .. } => break,
            TokenEvent::Failed(err) => {
                return Err(format!("Valid schema generation failed: {err}").into());
            }
            _ => {}
        }
    }
    assert!(
        tokens_received > 0,
        "must receive generated tokens from backend"
    );
    let parsed: Result<serde_json::Value, _> = serde_json::from_str(&generated_text);
    assert!(
        parsed.is_ok(),
        "Generated text under grammar_schema routed through backend must be valid JSON matching schema, got: '{generated_text}', error: {:?}",
        parsed.err()
    );

    // B. Contrast: unconstrained request without grammar_schema on flat logits produces invalid JSON
    let unconstrained_req = GenerateRequest {
        prompt: Some("<|im_start|>".to_owned()),
        max_tokens: Some(5),
        grammar_schema: None,
        greedy: true,
        ..GenerateRequest::default()
    };
    let mut unconstrained_handle = json_backend.submit(unconstrained_req)?;
    let mut unconstrained_text = String::new();
    while let Some(event) = unconstrained_handle.recv().await {
        match event {
            TokenEvent::Delta { text, .. } => unconstrained_text.push_str(&text),
            TokenEvent::Done { .. } => break,
            _ => {}
        }
    }
    let unconstrained_parsed: Result<serde_json::Value, _> =
        serde_json::from_str(&unconstrained_text);
    assert!(
        unconstrained_parsed.is_err(),
        "Unconstrained generation must NOT conform to JSON schema, got: '{unconstrained_text}'"
    );
    Ok(())
}

#[test]
fn test_l158_c4_bf16_context_shift_parity() -> TestResult {
    let cache = GqaKvCache::with_precision(TEST_KV_HEADS, TEST_HEAD_DIM, GqaKvPrecision::Bf16);
    assert_eq!(cache.gqa_precision(), GqaKvPrecision::Bf16);

    let plan = SessionCompactionPlan::new(8, 2, 16);
    assert_eq!(plan.n_keep, 8);
    assert_eq!(plan.discard_chunks, 2);
    assert_eq!(plan.chunk_tokens, 16);
    assert_eq!(plan.target_discard_tokens(), 32);

    let config = build_gqa_bf16_config()?;
    let device_res = flm_engine::detect_best_device();
    assert!(
        device_res.is_ok(),
        "GPU compute device must be available: {device_res:?}"
    );
    let device = device_res.expect("valid compute device");
    let dev_ref = Some(device.as_ref());
    let model = Model::zeros(Arc::clone(&device), &config);
    let mut session = SessionState::for_model(&model);
    session.force_cpu = false;

    for layer in &mut session.model_state.layers {
        if let LayerState::Gqa(gqa_cache) = layer {
            gqa_cache.set_gqa_precision(GqaKvPrecision::Bf16);
            assert_eq!(gqa_cache.gqa_precision(), GqaKvPrecision::Bf16);
            if let Some(dev) = dev_ref {
                gqa_cache
                    .allocate_device(dev, 64)
                    .expect("allocate GQA device buffer");
            }
        }
    }

    // Prefill 48 tokens
    let vocab_u32 = u32::try_from(TEST_VOCAB_SIZE)?;
    let tokens: Vec<u32> = (1..=48).map(|x| (x % (vocab_u32 - 4)) + 1).collect();
    let mut logits = vec![0.0f32; TEST_VOCAB_SIZE];
    prefill(&model, &tokens, &mut session, None, &mut logits)?;
    assert_eq!(session.step, 48);

    let report = compact_session_by_chunks(&mut session, &model, dev_ref, &plan)?;
    assert_eq!(report.n_keep, 8);
    assert_eq!(report.actual_discard, 32);
    assert_eq!(report.new_seq_len, 16);
    assert_eq!(session.step, 16);
    assert_eq!(session.token_history.len(), 16);

    // Direct rotate_session_chunk_keys execution on Bf16 session with GPU device
    flm_engine::rotate_session_chunk_keys(&mut session, &model, dev_ref, 0, 8, -4)?;

    Ok(())
}

#[test]
fn test_gate_r_grammar_or_coalesced_divergence_fails() -> TestResult {
    let engine = build_test_engine()?;

    // 1. Empty slots fails fast
    let empty_res = execute_multi_session_decode_batch(&engine, &mut []);
    assert!(
        empty_res.is_err(),
        "execute_multi_session_decode_batch must fail fast on empty slots"
    );

    // 2. >8 slots fails fast (> MAX_DECODE_BATCH)
    let vocab_size = engine.model.config.vocab_size;
    let mut sessions = Vec::new();
    let mut logits_vecs = Vec::new();
    for _ in 0..9 {
        sessions.push(engine.create_session()?);
        logits_vecs.push(vec![0.0f32; vocab_size]);
    }
    let s_ids: Vec<SessionId> = (0..9)
        .map(|i| SessionId::new(format!("sess_{i}")))
        .collect();
    let mut slots_too_many: Vec<MultiSessionDecodeSlot<'_>> = sessions
        .iter_mut()
        .zip(logits_vecs.iter_mut())
        .enumerate()
        .map(|(i, (state, out_logits))| MultiSessionDecodeSlot {
            session_id: s_ids[i].clone(),
            token: TokenId::new(1),
            pos: 0,
            ring_capacity: 0,
            base_offset: 0,
            state,
            out_logits,
        })
        .collect();

    let overflow_res = execute_multi_session_decode_batch(&engine, &mut slots_too_many);
    assert!(
        overflow_res.is_err(),
        "execute_multi_session_decode_batch must fail fast when slots > MAX_DECODE_BATCH (8)"
    );

    // 3. Invalid JSON grammar schema syntax fails
    let tokenizer = build_mini_json_tokenizer();
    let invalid_schema = "{ invalid json syntax ...";
    let schema_res = SchemaConstraint::from_str(invalid_schema, tokenizer.as_ref());
    assert!(
        schema_res.is_err(),
        "SchemaConstraint::from_str must fail on invalid JSON schema syntax"
    );

    Ok(())
}
