// verification-level: V5
//! Acceptance and Gate R tests for `L140.B.1`:
//! - Verified single source of KV precision and layout in resolved `ExecutionPolicy`.
//! - Creation of product sessions through `SessionState::for_model_with_policy` and `configure_iswa_ring_layouts`.
//! - SWA layers allocated with fixed-capacity ring layouts.
//! - Exact equality between session allocated KV bytes and `compute_kv_budget_bytes`.
//! - Numerical decode parity between `Bf16` and `F32` KV cache within tolerance.
//! - Gate R: budget precision mismatch triggers assertion failure.
#![cfg(test)]

use std::sync::Arc;

use flm_common::{
    AttentionKind, AttentionSpec, CfgIdx, GenerationConfig, HeadCount, Result, WindowSize,
    plan::compute_kv_budget_bytes, policy::KvPrecision, spec::GqaSpec,
};
use flm_engine::{Engine, SessionState, decode_step};
use flm_model::{ModelConfig, model::Model, modules::gqa::cache::KvLayout};
use flm_testkit::tolerance::{TOL_MLX_OP_BF16, rel_l2};
use flm_tokenizer::{DecodeOptions, EncodeOptions, EncodeScratch, Tokenizer};

const TEST_GQA_HEADS: usize = 4;
const TEST_GQA_HEAD_DIM: usize = 64;
const SWA_WINDOW: usize = 256;
const PROMPT_TOKENS: [u32; 4] = [1, 2, 3, 4];

#[derive(Debug)]
struct DummyTokenizer {
    vocab_size: usize,
}

impl DummyTokenizer {
    const fn new(vocab_size: usize) -> Self {
        Self { vocab_size }
    }
}

impl Tokenizer for DummyTokenizer {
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
            let byte = u8::try_from(id % 26).expect("id % 26 fits in u8") + b'a';
            out.push(byte);
        }
        Ok(())
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn eos_token_id(&self) -> Option<u32> {
        Some(u32::MAX)
    }

    fn bos_token_id(&self) -> Option<u32> {
        Some(1)
    }
}

fn build_sliding_window_fixture(device: Arc<dyn gpu_compute::ComputeDevice>) -> Model {
    let raw = flm_testkit::TinyModelSpec::default().config_json_string();
    let mut val: serde_json::Value = serde_json::from_str(&raw).expect("tiny config json");
    val["num_hidden_layers"] = serde_json::json!(2);
    val["num_experts"] = serde_json::json!(0);
    val["num_experts_per_tok"] = serde_json::json!(0);
    val["first_k_dense_replace"] = serde_json::json!(2);
    val["layer_group_size"] = serde_json::json!(1);
    val["hidden_size"] = serde_json::json!(TEST_GQA_HEADS * TEST_GQA_HEAD_DIM);
    val["intermediate_size"] = serde_json::json!(TEST_GQA_HEADS * TEST_GQA_HEAD_DIM * 2);
    val["max_position_embeddings"] = serde_json::json!(4096);
    let base = ModelConfig::from_json_str(&serde_json::to_string(&val).expect("serialize config"))
        .expect("parse tiny config");
    let mut spec = base.to_spec();
    spec.attn_cfgs = vec![
        AttentionSpec::Gqa(GqaSpec {
            q_heads: HeadCount::new(TEST_GQA_HEADS),
            kv_heads: HeadCount::new(TEST_GQA_HEADS),
            head_dim: TEST_GQA_HEAD_DIM,
            qkv_bias: false,
            qk_norm: None,
            sliding_window: None,
            logit_softcap: None,
            attn_output_gate: false,
            rope_mode: flm_common::GqaRopeMode::Rotary,
        }),
        AttentionSpec::Gqa(GqaSpec {
            q_heads: HeadCount::new(TEST_GQA_HEADS),
            kv_heads: HeadCount::new(TEST_GQA_HEADS),
            head_dim: TEST_GQA_HEAD_DIM,
            qkv_bias: false,
            qk_norm: None,
            sliding_window: Some(WindowSize::new(SWA_WINDOW)),
            logit_softcap: None,
            attn_output_gate: false,
            rope_mode: flm_common::GqaRopeMode::Rotary,
        }),
    ];
    spec.layers[0].attention = AttentionKind::Gqa;
    spec.layers[0].attn_cfg = CfgIdx::new(0);
    spec.layers[1].attention = AttentionKind::Gqa;
    spec.layers[1].attn_cfg = CfgIdx::new(1);
    let config = ModelConfig::from_spec(&spec);
    let mut model = Model::zeros(device, &config);
    if let flm_model::model::AttentionModule::Gqa(ref mut gqa) = model.layers[1].attention {
        gqa.sliding_window = SWA_WINDOW;
    }
    model.with_spec(spec)
}

#[test]
fn test_session_policy_kv_budget_parity_on_run_path() {
    let device: Arc<dyn gpu_compute::ComputeDevice> =
        Arc::new(flm_ops::device::cpu::CpuDevice::new());
    let model = Arc::new(build_sliding_window_fixture(Arc::clone(&device)));
    let vocab_size = model.config.vocab_size;
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(DummyTokenizer::new(vocab_size));
    let engine = Engine::new(Arc::clone(&model), tokenizer, GenerationConfig::default())
        .expect("engine construction must succeed");

    // Verify engine has resolved policy with Bf16 KV precision.
    assert_eq!(
        engine.policy.quant.kv,
        KvPrecision::Bf16,
        "Engine policy must resolve to Bf16 KV precision by default"
    );

    // Create session on the `flm run` path (Engine::create_session).
    let session = engine
        .create_session()
        .expect("create_session must succeed");

    // Verify session inherited policy KV precision.
    assert_eq!(
        session.kv_precision(),
        KvPrecision::Bf16,
        "Session on run path must allocate Bf16 KV cache"
    );

    // Verify SWA layer 1 uses ring layout while layer 0 uses linear layout.
    if let flm_model::model::LayerState::Gqa(cache) = &session.model_state.layers[0] {
        assert!(
            matches!(cache.layout(), KvLayout::Linear { .. }),
            "Layer 0 (full context) must use Linear layout"
        );
    } else {
        panic!("Layer 0 must be GQA");
    }

    if let flm_model::model::LayerState::Gqa(cache) = &session.model_state.layers[1] {
        assert!(
            matches!(cache.layout(), KvLayout::Ring { window, .. } if window == SWA_WINDOW),
            "Layer 1 (SWA) must use Ring layout with window {SWA_WINDOW}"
        );
    } else {
        panic!("Layer 1 must be GQA");
    }

    // Verify allocated KV bytes exactly equals compute_kv_budget_bytes.
    let max_context = engine
        .policy
        .kv_pages
        .max_pages()
        .saturating_mul(engine.policy.kv_pages.tokens_per_page());
    let shape = flm_common::policy::SessionShape {
        max_context_tokens: max_context,
        batch_size: 1,
        active_sessions: 1,
        expected_query_count: 1,
    };
    let expected_budget = compute_kv_budget_bytes(engine.model.spec(), &engine.policy, &shape);
    let actual_allocated = session.total_allocated_kv_bytes(max_context);
    assert_eq!(
        actual_allocated, expected_budget,
        "Session allocated KV bytes ({actual_allocated}) must exactly equal planner budget ({expected_budget})"
    );
}

#[test]
fn test_bf16_decode_matches_f32_within_kv_tolerance() {
    let ctx = gpu_compute::vulkan::Context::new().expect("Vulkan Context::new must succeed");
    let device: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(ctx);
    let model = Arc::new(build_sliding_window_fixture(Arc::clone(&device)));
    let vocab_size = model.config.vocab_size;
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(DummyTokenizer::new(vocab_size));
    let engine = Engine::new(Arc::clone(&model), tokenizer, GenerationConfig::default())
        .expect("engine construction must succeed");

    // Session A: Bf16 session created via run path.
    let mut session_bf16 = engine.create_session().expect("create Bf16 session");
    let mut logits_bf16 = vec![0.0f32; vocab_size];
    for &tok in &PROMPT_TOKENS {
        decode_step(&model, tok, &mut session_bf16, &mut logits_bf16).expect("decode step Bf16");
    }

    // Session B: F32 session with F32 policy.
    let mut f32_policy = engine.policy;
    f32_policy.quant.kv = KvPrecision::F32;
    let mut session_f32 = SessionState::for_model_with_policy(&model, &f32_policy);
    session_f32.configure_iswa_ring_layouts(&model, 0, false);
    session_f32.assert_kv_budget_parity(&model, &f32_policy);
    session_f32
        .ensure_gpu_state(&model)
        .expect("ensure gpu state F32");
    let mut logits_f32 = vec![0.0f32; vocab_size];
    for &tok in &PROMPT_TOKENS {
        decode_step(&model, tok, &mut session_f32, &mut logits_f32).expect("decode step F32");
    }

    // Relative L2 error between Bf16 and F32 logits must be within tolerance.
    let err = rel_l2(&logits_bf16, &logits_f32);
    assert!(
        err <= TOL_MLX_OP_BF16,
        "Logits rel_l2 {err} between Bf16 and F32 must be <= {TOL_MLX_OP_BF16}"
    );
}

#[test]
fn test_gate_r_planner_allocator_precision_mismatch_panics() {
    let device: Arc<dyn gpu_compute::ComputeDevice> =
        Arc::new(flm_ops::device::cpu::CpuDevice::new());
    let model = Arc::new(build_sliding_window_fixture(Arc::clone(&device)));
    let vocab_size = model.config.vocab_size;
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(DummyTokenizer::new(vocab_size));
    let engine = Engine::new(Arc::clone(&model), tokenizer, GenerationConfig::default())
        .expect("engine construction must succeed");

    // Session is allocated in Bf16.
    let session = engine.create_session().expect("create Bf16 session");
    assert_eq!(session.kv_precision(), KvPrecision::Bf16);

    // Planner policy is modified to budget F32.
    let mut mismatched_policy = engine.policy.clone();
    mismatched_policy.quant.kv = KvPrecision::F32;

    // Gate R: asserting budget parity with a mismatched planner policy MUST panic.
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        session.assert_kv_budget_parity(&engine.model, &mismatched_policy);
    }));

    assert!(
        result.is_err(),
        "Gate R requirement: asserting KV budget parity when planner budgets F32 but session allocates Bf16 must fail with assertion failure"
    );
}
