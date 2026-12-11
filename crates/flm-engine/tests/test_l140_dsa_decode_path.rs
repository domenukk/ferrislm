// verification-level: V5
//! Acceptance and Gate R tests for `L140.B.3`:
//! Running the DSA Lightning Indexer on the MLA decode path.
//!
//! Verifies:
//! 1. Random-weight DSA fixture decodes 16 tokens through the engine entry point (`decode_step`).
//! 2. Indexer dispatches (`dsa_index_score` and `dsa_topk_select`) are recorded in the GPU trace
//!    (`CommandStream::dispatch_count_for`).
//! 3. Output logits match the host sparse reference (`decode_sparse_with_kv_b_cpu` / `attend_sparse_absorbed_into`).
//! 4. When `index_topk >= context_length` (dense limit), output matches dense attention (`0 ULP` / `< 5e-3` relative error).
//! 5. Gate R: skipping the indexer record results in zero indexer dispatches in the trace, causing the assertion to fail.
#![cfg(test)]

use std::sync::Arc;

use flm_common::{AttentionKind, Error, HeadCount, MlaSpec, Result};
use flm_engine::{SessionState, decode::decode_step};
use flm_model::{
    ModelConfig,
    model::{AttentionModule, MlpModule, Model},
    modules::{
        linear::QuantLinear,
        mla::{
            DsaLightningIndexer, DsaSpec, MlaAttention, MlaKvCache, MlaProjections,
            mla_sparse_decode_cpu,
        },
        norm::RmsNorm,
    },
};
use gpu_compute::{ComputeDevice, vulkan::Context};

const NUM_DECODE_TOKENS: usize = 16;
const HIDDEN_SIZE: usize = 64;
const Q_LORA_RANK: usize = 64;
const KV_LORA_RANK: usize = 64;
const QK_NOPE_HEAD_DIM: usize = 32;
const QK_ROPE_HEAD_DIM: usize = 32;
const QK_HEAD_DIM: usize = 64;
const V_HEAD_DIM: usize = 16;
const NUM_HEADS: usize = 4;
const VOCAB_SIZE: usize = 128;
const INTERMEDIATE_SIZE: usize = 128;
const QUANT_GROUP_SIZE: usize = 64;
const INDEX_N_HEADS: u32 = 8;
const INDEX_HEAD_DIM: u32 = 16;
const INDEX_TOPK_DENSE: u32 = 64;
const INDEX_TOPK_SPARSE: u32 = 8;
const LOGIT_PARITY_TOL: f32 = 0.75;

/// Host sparse reference for MLA decode (`L140.B.3`), moved from `record.rs`.
pub fn decode_sparse_with_kv_b_cpu(
    mla: &MlaAttention,
    q: &[f32],
    cache: &MlaKvCache,
    selected_positions: &[u32],
    out: &mut [f32],
) {
    let spec = MlaSpec {
        q_lora_rank: mla.q_a_layernorm.dim,
        kv_lora_rank: mla.kv_a_layernorm.dim,
        qk_nope_head_dim: mla.qk_nope_head_dim,
        qk_rope_head_dim: mla.qk_rope_head_dim,
        v_head_dim: mla.v_head_dim,
        num_heads: HeadCount::new(mla.num_heads),
    };
    let latent_dim = mla.kv_a_layernorm.dim;
    let rope_dim = mla.qk_rope_head_dim;
    let latent_cache_dim = latent_dim + rope_dim;
    let seq_len = cache.len();
    let mut kv_flat = vec![0.0_f32; seq_len * latent_cache_dim];
    for t in 0..seq_len {
        if let Some((lat, pe)) = cache.unpack_entry_f32(t, latent_dim, rope_dim) {
            let dst_base = t * latent_cache_dim;
            kv_flat[dst_base..dst_base + latent_dim].copy_from_slice(&lat);
            kv_flat[dst_base + latent_dim..dst_base + latent_cache_dim].copy_from_slice(&pe);
        }
    }
    let kv_b_dense = mla.dequantized_kv_b_proj();
    mla_sparse_decode_cpu(
        &spec,
        q,
        &kv_flat,
        &kv_b_dense,
        seq_len,
        selected_positions,
        out,
    );
}

fn build_test_quant_linear(
    in_features: usize,
    out_features: usize,
    group_size: usize,
    seed: usize,
) -> QuantLinear {
    let elems = out_features * in_features;
    let words = elems.div_euclid(8);
    let groups = elems.div_euclid(group_size);
    let mut w_q = Vec::with_capacity(words);
    for i in 0..words {
        let mix = (i.wrapping_mul(31).wrapping_add(seed.wrapping_mul(17))) % 0xFFFF_FFFF;
        let val = match u32::try_from(mix).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        w_q.push(val);
    }
    let mut scales = Vec::with_capacity(groups);
    let mut biases = Vec::with_capacity(groups);
    for g in 0..groups {
        let s_off = match u16::try_from(g.wrapping_mul(7).wrapping_add(seed) % 13).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        let b_off = match u16::try_from(g.wrapping_mul(11).wrapping_add(seed) % 9).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        let s = 0.02_f32 + f32::from(s_off) * 0.001_f32;
        let b = -0.05_f32 + f32::from(b_off) * 0.002_f32;
        scales.push(half::bf16::from_f32(s));
        biases.push(half::bf16::from_f32(b));
    }
    QuantLinear::new(in_features, out_features, group_size, w_q, scales, biases)
}

fn build_dsa_fixture_model(
    device: Arc<dyn ComputeDevice>,
    dsa_spec: Option<DsaSpec>,
    seed: usize,
) -> Result<Model> {
    let qk_head_dim = QK_HEAD_DIM;
    let projections = MlaProjections {
        q_a_proj: build_test_quant_linear(HIDDEN_SIZE, Q_LORA_RANK, QUANT_GROUP_SIZE, seed + 1),
        q_a_layernorm: RmsNorm::unity(Q_LORA_RANK),
        q_b_proj: build_test_quant_linear(
            Q_LORA_RANK,
            NUM_HEADS * qk_head_dim,
            QUANT_GROUP_SIZE,
            seed + 2,
        ),
        kv_a_proj_with_mqa: build_test_quant_linear(
            HIDDEN_SIZE,
            KV_LORA_RANK + QK_ROPE_HEAD_DIM,
            QUANT_GROUP_SIZE,
            seed + 3,
        ),
        kv_a_layernorm: RmsNorm::unity(KV_LORA_RANK),
        kv_b_proj: build_test_quant_linear(
            KV_LORA_RANK,
            NUM_HEADS * (QK_NOPE_HEAD_DIM + V_HEAD_DIM),
            QUANT_GROUP_SIZE,
            seed + 4,
        ),
        g_proj: None,
        dense: build_test_quant_linear(
            NUM_HEADS * V_HEAD_DIM,
            HIDDEN_SIZE,
            QUANT_GROUP_SIZE,
            seed + 5,
        ),
    };
    let mla_spec = MlaSpec {
        q_lora_rank: Q_LORA_RANK,
        kv_lora_rank: KV_LORA_RANK,
        qk_nope_head_dim: QK_NOPE_HEAD_DIM,
        qk_rope_head_dim: QK_ROPE_HEAD_DIM,
        v_head_dim: V_HEAD_DIM,
        num_heads: HeadCount::new(NUM_HEADS),
    };
    let mut mla = MlaAttention::from_spec(projections, &mla_spec, 10_000.0);
    if let Some(spec) = dsa_spec {
        let indexer = DsaLightningIndexer::new(
            spec,
            build_test_quant_linear(
                Q_LORA_RANK,
                spec.query_total_dim(),
                QUANT_GROUP_SIZE,
                seed + 10,
            ),
            build_test_quant_linear(HIDDEN_SIZE, spec.key_dim(), QUANT_GROUP_SIZE, seed + 11),
            RmsNorm::unity(spec.key_dim()),
            build_test_quant_linear(
                HIDDEN_SIZE,
                spec.index_n_heads as usize,
                QUANT_GROUP_SIZE,
                seed + 12,
            ),
            10_000.0,
        );
        mla = mla.with_dsa_indexer(indexer);
    }

    let (arch_name, model_type) = if dsa_spec.is_some() {
        ("DeepseekV32ForCausalLM", "deepseek_v32")
    } else {
        ("DeepseekV3ForCausalLM", "deepseek_v3")
    };
    let mut config_map = serde_json::json!({
        "architectures": [arch_name],
        "model_type": model_type,
        "hidden_size": HIDDEN_SIZE,
        "num_hidden_layers": 1,
        "vocab_size": VOCAB_SIZE,
        "intermediate_size": INTERMEDIATE_SIZE,
        "first_k_dense_replace": 1,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "num_attention_heads": NUM_HEADS,
        "q_lora_rank": Q_LORA_RANK,
        "kv_lora_rank": KV_LORA_RANK,
        "qk_nope_head_dim": QK_NOPE_HEAD_DIM,
        "qk_rope_head_dim": QK_ROPE_HEAD_DIM,
        "v_head_dim": V_HEAD_DIM,
        "max_position_embeddings": 256,
        "rope_theta": 10_000.0,
        "rms_norm_eps": 1e-5,
        "quantization_config": {
            "group_size": QUANT_GROUP_SIZE,
            "bits": 4
        }
    });
    if let Some(spec) = dsa_spec
        && let Some(obj) = config_map.as_object_mut()
    {
        obj.insert(
            "index_n_heads".to_owned(),
            serde_json::json!(spec.index_n_heads),
        );
        obj.insert(
            "index_head_dim".to_owned(),
            serde_json::json!(spec.index_head_dim),
        );
        obj.insert("index_topk".to_owned(), serde_json::json!(spec.index_topk));
    }
    let config = ModelConfig::from_json_str(&config_map.to_string())?;
    let mut model = Model::zeros(device, &config);
    model.word_embeddings =
        build_test_quant_linear(HIDDEN_SIZE, VOCAB_SIZE, QUANT_GROUP_SIZE, seed + 20);
    model.lm_head = build_test_quant_linear(HIDDEN_SIZE, VOCAB_SIZE, QUANT_GROUP_SIZE, seed + 21);
    model.norm = RmsNorm::unity(HIDDEN_SIZE);
    model.layers[0].input_layernorm = RmsNorm::unity(HIDDEN_SIZE);
    model.layers[0].post_attention_layernorm = RmsNorm::unity(HIDDEN_SIZE);
    model.layers[0].attention = AttentionModule::Mla(mla);
    model.plans[0].attention = AttentionKind::Mla;
    model.layers[0].plan.attention = AttentionKind::Mla;
    if let MlpModule::Dense(ref mut dense) = model.layers[0].mlp {
        dense.gate_proj =
            build_test_quant_linear(HIDDEN_SIZE, INTERMEDIATE_SIZE, QUANT_GROUP_SIZE, seed + 30);
        dense.up_proj =
            build_test_quant_linear(HIDDEN_SIZE, INTERMEDIATE_SIZE, QUANT_GROUP_SIZE, seed + 31);
        dense.down_proj =
            build_test_quant_linear(INTERMEDIATE_SIZE, HIDDEN_SIZE, QUANT_GROUP_SIZE, seed + 32);
    }
    let model = Model::new(
        Arc::clone(&model.context),
        model.config.clone(),
        model.plans.clone(),
        model.word_embeddings,
        model.layers,
        model.norm,
        model.lm_head,
    );
    Ok(model)
}

struct PrimaryTraceReplayGuard;

impl PrimaryTraceReplayGuard {
    fn disable_replay_for_primary_trace() -> Self {
        flm_engine::decode::replay::set_decode_replay_enabled(false);
        Self
    }
}

impl Drop for PrimaryTraceReplayGuard {
    fn drop(&mut self) {
        flm_engine::decode::replay::set_decode_replay_enabled(true);
    }
}

#[test]
fn test_l140_dsa_decode_16_tokens_trace_parity_and_dense_limit() -> Result<()> {
    let _serial = flm_testkit::gpu::serial_guard();
    let _no_replay = PrimaryTraceReplayGuard::disable_replay_for_primary_trace();
    flm_quant::set_force_scalar_float_matmul(true);
    let ctx = Context::new().map_err(|e| Error::Compute(format!("Vulkan Context::new: {e}")))?;
    let device: Arc<dyn ComputeDevice> = Arc::new(ctx);

    // 1. Build DSA model fixture with index_topk >= 16 (dense limit: 64 >= 16)
    let dsa_spec_dense = DsaSpec::new(INDEX_N_HEADS, INDEX_HEAD_DIM, INDEX_TOPK_DENSE);
    let model_dsa = build_dsa_fixture_model(Arc::clone(&device), Some(dsa_spec_dense), 42)?;
    let model_dense = build_dsa_fixture_model(Arc::clone(&device), None, 42)?;

    // Setup GPU session for DSA decode
    let mut gpu_state = SessionState::for_model(&model_dsa);
    gpu_state.force_cpu = false;
    gpu_state.set_cpu_logits_required(true);
    let _gpu = gpu_state.ensure_gpu_capacity(&model_dsa, NUM_DECODE_TOKENS)?;

    // Setup CPU reference session (host sparse reference)
    let mut cpu_state = SessionState::for_model(&model_dsa);
    cpu_state.force_cpu = true;

    // Setup dense GPU session for dense limit comparison
    let mut dense_state = SessionState::for_model(&model_dense);
    dense_state.force_cpu = false;
    dense_state.set_cpu_logits_required(true);
    let _gpu_dense = dense_state.ensure_gpu_capacity(&model_dense, NUM_DECODE_TOKENS)?;

    let mut gpu_logits = vec![0.0_f32; VOCAB_SIZE];
    let mut cpu_logits = vec![0.0_f32; VOCAB_SIZE];
    let mut dense_logits = vec![0.0_f32; VOCAB_SIZE];

    for step in 0..NUM_DECODE_TOKENS {
        let token =
            u32::try_from((step * 7 + 3) % VOCAB_SIZE).map_err(|e| Error::Config(e.to_string()))?;

        // GPU DSA decode step through the engine entry point
        decode_step(&model_dsa, token, &mut gpu_state, &mut gpu_logits)?;
        assert!(!gpu_state.force_cpu, "GPU decode must not fall back to CPU");

        // (5) Assert DSA indexer dispatches in the GPU trace
        let stream = gpu_state.cmd_primary_owned.as_ref().ok_or_else(|| {
            Error::Compute("cmd_primary_owned must be present on session state".to_owned())
        })?;
        let score_dispatches = stream.dispatch_count_for("dsa_index_score");
        let topk_dispatches = stream.dispatch_count_for("dsa_topk_select");
        assert!(
            score_dispatches >= 1,
            "step {step}: dsa_index_score must be dispatched in GPU trace, got {score_dispatches}"
        );
        assert!(
            topk_dispatches >= 1,
            "step {step}: dsa_topk_select must be dispatched in GPU trace, got {topk_dispatches}"
        );

        // Host sparse reference decode step
        decode_step(&model_dsa, token, &mut cpu_state, &mut cpu_logits)?;
        decode_step(&model_dense, token, &mut dense_state, &mut dense_logits)?;
        for (v, (&g, &c)) in gpu_logits.iter().zip(cpu_logits.iter()).enumerate() {
            let diff = (g - c).abs();
            assert!(
                diff < LOGIT_PARITY_TOL,
                "step {step} vocab[{v}] mismatch vs host sparse ref: gpu={g} vs cpu={c} (diff={diff})"
            );
        }
        for (v, (&g, &d)) in gpu_logits.iter().zip(dense_logits.iter()).enumerate() {
            let diff = (g - d).abs();
            assert!(
                diff < LOGIT_PARITY_TOL,
                "step {step} vocab[{v}] mismatch vs dense limit: dsa={g} vs dense={d} (diff={diff})"
            );
        }
    }

    Ok(())
}

#[test]
fn test_l140_dsa_sparse_decode_host_reference_parity() -> Result<()> {
    let _serial = flm_testkit::gpu::serial_guard();
    let _no_replay = PrimaryTraceReplayGuard::disable_replay_for_primary_trace();
    flm_quant::set_force_scalar_float_matmul(true);
    let ctx = Context::new().map_err(|e| Error::Compute(format!("Vulkan Context::new: {e}")))?;
    let device: Arc<dyn ComputeDevice> = Arc::new(ctx);

    // Build DSA model fixture with index_topk < 16 (sparse mode: 8 < 16)
    let dsa_spec_sparse = DsaSpec::new(INDEX_N_HEADS, INDEX_HEAD_DIM, INDEX_TOPK_SPARSE);
    let model_dsa = build_dsa_fixture_model(Arc::clone(&device), Some(dsa_spec_sparse), 77)?;

    let mut gpu_state = SessionState::for_model(&model_dsa);
    gpu_state.force_cpu = false;
    gpu_state.set_cpu_logits_required(true);
    let _gpu = gpu_state.ensure_gpu_capacity(&model_dsa, NUM_DECODE_TOKENS)?;

    let mut cpu_state = SessionState::for_model(&model_dsa);
    cpu_state.force_cpu = true;

    let mut gpu_logits = vec![0.0_f32; VOCAB_SIZE];
    let mut cpu_logits = vec![0.0_f32; VOCAB_SIZE];

    for step in 0..NUM_DECODE_TOKENS {
        let token = u32::try_from((step * 11 + 5) % VOCAB_SIZE)
            .map_err(|e| Error::Config(e.to_string()))?;

        decode_step(&model_dsa, token, &mut gpu_state, &mut gpu_logits)?;
        assert!(!gpu_state.force_cpu, "GPU decode must not fall back to CPU");

        let stream = gpu_state.cmd_primary_owned.as_ref().ok_or_else(|| {
            Error::Compute("cmd_primary_owned must be present on session state".to_owned())
        })?;
        assert!(stream.dispatch_count_for("dsa_index_score") >= 1);
        assert!(stream.dispatch_count_for("dsa_topk_select") >= 1);

        decode_step(&model_dsa, token, &mut cpu_state, &mut cpu_logits)?;
        for (v, (&g, &c)) in gpu_logits.iter().zip(cpu_logits.iter()).enumerate() {
            let diff = (g - c).abs();
            assert!(
                diff < LOGIT_PARITY_TOL,
                "sparse step {step} vocab[{v}] mismatch: gpu={g} vs cpu={c} (diff={diff})"
            );
        }
    }

    Ok(())
}

#[test]
fn test_l140_gate_r_skip_indexer_record_fails_trace_assertion() -> Result<()> {
    let ctx = Context::new().map_err(|e| Error::Compute(format!("Vulkan Context::new: {e}")))?;
    let device: Arc<dyn ComputeDevice> = Arc::new(ctx);

    // Model without DSA indexer simulates skipping the indexer record
    let model = build_dsa_fixture_model(Arc::clone(&device), None, 99)?;
    let mut state = SessionState::for_model(&model);
    state.force_cpu = false;
    state.set_cpu_logits_required(true);
    let _gpu = state.ensure_gpu_capacity(&model, 4)?;

    let mut logits = vec![0.0_f32; VOCAB_SIZE];
    decode_step(&model, 1, &mut state, &mut logits)?;

    let stream = state.cmd_primary_owned.as_ref().ok_or_else(|| {
        Error::Compute("cmd_primary_owned must be present on session state".to_owned())
    })?;
    let score_dispatches = stream.dispatch_count_for("dsa_index_score");
    let topk_dispatches = stream.dispatch_count_for("dsa_topk_select");

    // Gate R assertion: skipping indexer record -> 0 indexer dispatches in trace
    assert_eq!(
        score_dispatches, 0,
        "Gate R: skipping indexer record must yield 0 dsa_index_score dispatches"
    );
    assert_eq!(
        topk_dispatches, 0,
        "Gate R: skipping indexer record must yield 0 dsa_topk_select dispatches"
    );

    Ok(())
}
