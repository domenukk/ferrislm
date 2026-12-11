// verification-level: V5
//! Acceptance test for One Scratch Arena per Role (`Track L153.C.5`).
//!
//! Asserts that:
//! 1. A 2,048-chunk `GpuPrefillScratch` allocates exactly one device buffer per role (`PREFILL_SCRATCH_ROLE_COUNT = 26`),
//!    eliminating thousands of redundant per-token buffer allocations.
//! 2. Multi-token chunk prefill numerical parity matches the CPU reference baseline.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use flm_engine::{
    Engine, ModelConfig, PrefillChunkSize,
    prefill::{GpuPrefillScratch, PREFILL_SCRATCH_ROLE_COUNT},
};
use flm_testkit::TinyModelSpec;
use flm_tokenizer::BpeTokenizer;
use gpu_compute::vulkan::Context;

static TEST_MUTEX: Mutex<()> = Mutex::new(());

const TEST_VOCAB_SIZE: usize = 1024;
const CHUNK_2048: usize = 2048;

fn test_model_config() -> Result<ModelConfig, Box<dyn std::error::Error>> {
    let spec = TinyModelSpec {
        num_layers: 4,
        num_experts: 8,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: TEST_VOCAB_SIZE,
    };
    let json_str = spec.config_json_string();
    let mut config = ModelConfig::from_json_str(&json_str)?;
    config.max_position_embeddings = 8192;
    Ok(config)
}

fn create_test_engine() -> Option<Arc<Engine>> {
    let raw_ctx = match Context::new() {
        Ok(ctx) => ctx,
        Err(err) => {
            tracing::warn!(error = %err, "Failed to create Vulkan context for test engine");
            return None;
        }
    };
    let context = Arc::new(raw_ctx);
    let config = match test_model_config() {
        Ok(cfg) => cfg,
        Err(err) => {
            tracing::error!(error = %err, "Failed to load test model config");
            return None;
        }
    };
    let tokenizer = Arc::new(BpeTokenizer::dummy());
    match Engine::with_dummy(context, &config, tokenizer) {
        Ok(mut engine) => {
            match PrefillChunkSize::new(CHUNK_2048) {
                Ok(chunk_size) => {
                    engine.prefill_chunk_size = chunk_size;
                }
                Err(err) => {
                    tracing::error!(error = %err, "Invalid prefill chunk size constant");
                }
            }
            Some(Arc::new(engine))
        }
        Err(err) => {
            tracing::error!(error = %err, "Failed to initialize dummy engine");
            None
        }
    }
}

fn require_test_engine() -> Option<Arc<Engine>> {
    if let Some(engine) = create_test_engine() {
        Some(engine)
    } else {
        assert!(
            !flm_testkit::gpu::require_gpu_env(),
            "Vulkan compute context is required but failed to initialize"
        );
        flm_testkit::gpu::warn_no_gpu();
        None
    }
}

#[test]
fn test_scratch_buffer_count_equals_number_of_roles_for_chunk_2048()
-> Result<(), Box<dyn std::error::Error>> {
    let test_lock = TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let scratch = GpuPrefillScratch::new_with_capacity(&engine.model, CHUNK_2048)?;
    let buf_count = scratch.buffer_count();
    let role_count = GpuPrefillScratch::role_count();

    assert_eq!(
        role_count, PREFILL_SCRATCH_ROLE_COUNT,
        "role_count must match PREFILL_SCRATCH_ROLE_COUNT constant"
    );
    assert_eq!(
        buf_count, role_count,
        "Buffer count of a 2,048-chunk scratch must equal the number of roles (got {buf_count}, expected {role_count})"
    );

    let hidden_dim = engine.model.config.hidden_size;
    let top_k = engine.model.config.num_experts_per_tok;
    for &t in &[0usize, 1, 63, CHUNK_2048 - 1] {
        let _h = scratch.token_h_binding(t, hidden_dim)?;
        let _m = scratch.token_m_in_binding(t, hidden_dim)?;
        let _mlp = scratch.token_mlp_out_binding(t, hidden_dim)?;
        let _exp = scratch.token_expert_out_binding(t, top_k, hidden_dim)?;
        let _idx = scratch.token_indices_binding(t, top_k)?;
        let _w = scratch.token_weights_binding(t, top_k)?;
        let _slots = scratch.token_resolved_slots_binding(t, top_k)?;
    }

    drop(test_lock);
    Ok(())
}

#[test]
fn test_prefill_numerical_parity_with_one_scratch_arena_per_role()
-> Result<(), Box<dyn std::error::Error>> {
    let test_lock = TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    let Some(engine) = require_test_engine() else {
        return Ok(());
    };

    let prompt: Vec<u32> = (0..64u32).map(|i| i % 200 + 1).collect();

    flm_engine::prefill::set_prefill_attention_mode(
        flm_engine::prefill::PrefillAttentionMode::BatchedAttention,
    );
    let mut state_arena = engine.create_session()?;
    state_arena.set_kv_precision(flm_common::KvPrecision::F32);
    let mut logits_arena = vec![0.0f32; TEST_VOCAB_SIZE];
    flm_engine::prefill(
        &engine.model,
        &prompt,
        &mut state_arena,
        Some(PrefillChunkSize::new(64)?),
        &mut logits_arena,
    )?;

    flm_engine::prefill::set_prefill_attention_mode(
        flm_engine::prefill::PrefillAttentionMode::PerTokenReference,
    );
    let mut state_ref_gpu = engine.create_session()?;
    state_ref_gpu.set_kv_precision(flm_common::KvPrecision::F32);
    let mut logits_ref_gpu = vec![0.0f32; TEST_VOCAB_SIZE];
    let ref_gpu_res = flm_engine::prefill(
        &engine.model,
        &prompt,
        &mut state_ref_gpu,
        Some(PrefillChunkSize::new(64)?),
        &mut logits_ref_gpu,
    );
    flm_engine::prefill::set_prefill_attention_mode(
        flm_engine::prefill::PrefillAttentionMode::BatchedAttention,
    );
    ref_gpu_res?;

    let mut state_cpu_exact = engine.create_session()?;
    state_cpu_exact.set_kv_precision(flm_common::KvPrecision::F32);
    state_cpu_exact.force_cpu = true;
    let mut logits_cpu_exact = vec![0.0f32; TEST_VOCAB_SIZE];
    flm_quant::q8_act::with_exact_f32_activations(|| {
        flm_engine::prefill(
            &engine.model,
            &prompt,
            &mut state_cpu_exact,
            Some(PrefillChunkSize::new(64)?),
            &mut logits_cpu_exact,
        )
    })?;

    let mut state_cpu = engine.create_session()?;
    state_cpu.set_kv_precision(flm_common::KvPrecision::F32);
    state_cpu.force_cpu = true;
    let mut logits_cpu = vec![0.0f32; TEST_VOCAB_SIZE];
    flm_engine::prefill(
        &engine.model,
        &prompt,
        &mut state_cpu,
        Some(PrefillChunkSize::new(64)?),
        &mut logits_cpu,
    )?;

    let scale = logits_cpu_exact.iter().fold(1.0f32, |m, v| m.max(v.abs()));
    let max_gpu_ref_diff = logits_arena
        .iter()
        .zip(&logits_ref_gpu)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(
        max_gpu_ref_diff <= 1e-4 * scale,
        "One-arena-per-role GPU batched prefill must match GPU per-token reference (max_diff={max_gpu_ref_diff}, scale={scale})"
    );

    let max_cpu_exact_diff = logits_arena
        .iter()
        .zip(&logits_cpu_exact)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(
        max_cpu_exact_diff <= 1e-4 * scale,
        "One-arena-per-role GPU prefill logits must match exact-f32 CPU baseline within 1e-4 (max_diff={max_cpu_exact_diff}, scale={scale})"
    );

    let max_cpu_diff = logits_arena
        .iter()
        .zip(&logits_cpu)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(
        max_cpu_diff <= 4e-2 * scale,
        "One-arena-per-role GPU prefill logits must match CPU Q8_1 baseline within relative tolerance (max_diff={max_cpu_diff}, scale={scale})"
    );

    drop(test_lock);
    Ok(())
}
