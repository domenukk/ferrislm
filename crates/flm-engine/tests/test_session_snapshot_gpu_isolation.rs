// verification-level: V5
//! Acceptance test for dynamic `ModelSpec` sizing, GPU-isolated snapshot/restore,
//! and `SlotPool` mutation epoch guard.
//!
//! Verifies 4 GPU decode steps (with `SlotPool` evictions) after `state.snapshot`,
//! restores the snapshot, and asserts next decoded logits match pre-advance state
//! bit-for-bit across MLA, GQA, and Hybrid KDA+GQA layers.
#![cfg(test)]

use std::sync::Arc;

use flm_common::{
    AttentionKind, AttentionSpec, CfgIdx, ExpertId, GqaSpec, HeadCount, KdaSpec, LayerIdx,
};
use flm_engine::{SessionState, decode_step};
use flm_model::{ModelConfig, model::Model};
use flm_stream::{ResidencyManager, SlotId, SlotPool, StreamOptions, VulkanSlotPool};
use gpu_compute::{ComputeDevice, vulkan::Context};

const NUM_TEST_LAYERS: usize = 2;
const TEST_SLOT_CAPACITY: usize = 4;
const TEST_SLOT_BUNDLE_BYTES: usize = 256;
const TOKEN_STEP_INITIAL: u32 = 10;
const TOKEN_STEP_BRANCH_TARGET: u32 = 20;
const TOKEN_STEP_ADVANCE_BASE: u32 = 100;
const ADVANCE_STEP_COUNT: usize = 4;
const HEAD_DIM_GQA: usize = 64;
const HEAD_COUNT_GQA: usize = 1;
const HEAD_DIM_KDA: usize = 128;
const HEAD_COUNT_KDA: usize = 16;
const CONV_KERNEL_KDA: usize = 4;
const CONV_DIM_KDA: usize = 2048;
const TEST_EXPERT_ID: usize = 1;
const TEST_SLOT_ID: usize = 0;

fn create_vulkan_context() -> Option<Arc<dyn ComputeDevice>> {
    match Context::new() {
        Ok(ctx) => Some(Arc::new(ctx)),
        Err(err) => {
            tracing::warn!("Vulkan compute context unavailable in test: {err}");
            None
        }
    }
}

fn build_base_config() -> ModelConfig {
    let raw = flm_testkit::TinyModelSpec::default().config_json_string();
    let mut val: serde_json::Value =
        serde_json::from_str(&raw).expect("valid synthetic RawConfig json");
    val["num_hidden_layers"] = serde_json::json!(NUM_TEST_LAYERS);
    val["num_experts"] = serde_json::json!(0);
    val["num_experts_per_tok"] = serde_json::json!(0);
    val["first_k_dense_replace"] = serde_json::json!(NUM_TEST_LAYERS);
    val["layer_group_size"] = serde_json::json!(1);
    let serialized = serde_json::to_string(&val).expect("serialize modified config");
    ModelConfig::from_json_str(&serialized).expect("parse modified ModelConfig")
}

fn mla_model_config() -> ModelConfig {
    build_base_config()
}

fn gqa_model_config() -> ModelConfig {
    let base = build_base_config();
    let mut spec = base.to_spec();
    spec.attn_cfgs = vec![AttentionSpec::Gqa(GqaSpec {
        q_heads: HeadCount::new(HEAD_COUNT_GQA),
        kv_heads: HeadCount::new(HEAD_COUNT_GQA),
        head_dim: HEAD_DIM_GQA,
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
    ModelConfig::from_spec(&spec)
}

fn hybrid_kda_gqa_model_config() -> ModelConfig {
    let base = build_base_config();
    let mut spec = base.to_spec();
    let kda_spec = AttentionSpec::Kda(KdaSpec {
        num_heads: HeadCount::new(HEAD_COUNT_KDA),
        head_dim: HEAD_DIM_KDA,
        conv_kernel_size: CONV_KERNEL_KDA,
        conv_dim: CONV_DIM_KDA,
    });
    let gqa_spec = AttentionSpec::Gqa(GqaSpec {
        q_heads: HeadCount::new(HEAD_COUNT_GQA),
        kv_heads: HeadCount::new(HEAD_COUNT_GQA),
        head_dim: HEAD_DIM_GQA,
        qkv_bias: false,
        qk_norm: None,
        sliding_window: None,
        logit_softcap: None,
        attn_output_gate: false,
        rope_mode: flm_common::GqaRopeMode::Rotary,
    });
    spec.attn_cfgs = vec![kda_spec, gqa_spec];
    if let Some(layer0) = spec.layers.get_mut(0) {
        layer0.attention = AttentionKind::Kda;
        layer0.attn_cfg = CfgIdx::new(0);
    }
    if let Some(layer1) = spec.layers.get_mut(1) {
        layer1.attention = AttentionKind::Gqa;
        layer1.attn_cfg = CfgIdx::new(1);
    }
    ModelConfig::from_spec(&spec)
}

fn assert_logits_bit_identical(actual: &[f32], expected: &[f32]) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "Logits buffer lengths must match"
    );
    for (idx, (&act, &exp)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(
            act.to_bits(),
            exp.to_bits(),
            "Logit bit mismatch at position {idx}: actual={act} ({:#010x}), expected={exp} ({:#010x})",
            act.to_bits(),
            exp.to_bits()
        );
    }
}

fn verify_snapshot_gpu_isolation_for_config(config: &ModelConfig, case_name: &str) {
    let Some(ctx) = create_vulkan_context() else {
        tracing::warn!("Skipping {case_name}: Vulkan compute context unavailable");
        return;
    };

    let model = Model::zeros(Arc::clone(&ctx), config);
    let stream_options = StreamOptions {
        slots: TEST_SLOT_CAPACITY,
        ..Default::default()
    };
    let pool_raw = VulkanSlotPool::from_options_with_slot_size(
        ctx.as_ref(),
        &stream_options,
        model.expert_bundle_bytes().max(TEST_SLOT_BUNDLE_BYTES),
    )
    .expect("VulkanSlotPool creation must succeed");
    let num_slots = pool_raw.num_slots();
    let slot_pool: Arc<dyn SlotPool> = Arc::new(pool_raw);
    let residency = ResidencyManager::new(num_slots);

    let mut state = SessionState::from_config(config)
        .with_slot_pool(Arc::clone(&slot_pool))
        .with_residency(residency);

    state
        .ensure_gpu_state(&model)
        .expect("GPU decode state must initialize");

    // 0. Step 0 snapshot & restore (verifies cache.reset_device for MLA/GQA at step 0)
    let step0_snapshot = state.snapshot();
    assert_eq!(step0_snapshot.step, 0);

    let mut step0_logits = vec![0.0f32; config.vocab_size];
    decode_step(&model, TOKEN_STEP_INITIAL, &mut state, &mut step0_logits)
        .expect("Initial step 0 decode step must succeed");
    assert_eq!(state.step, 1);

    state.restore(&step0_snapshot);
    assert_eq!(state.step, 0);
    assert_eq!(state.token_history.len(), 0);

    let mut restored_step0_logits = vec![0.0f32; config.vocab_size];
    decode_step(
        &model,
        TOKEN_STEP_INITIAL,
        &mut state,
        &mut restored_step0_logits,
    )
    .expect("Decoded step from restored step 0 snapshot must succeed");
    assert_eq!(state.step, 1);
    assert_logits_bit_identical(&restored_step0_logits, &step0_logits);

    // 1. Initial decode step to establish non-trivial KV/recurrent device state
    // Step is already 1 with TOKEN_STEP_INITIAL in token_history.
    if let Some(res) = state.residency_mut() {
        res.mark_resident(
            LayerIdx::new(0),
            ExpertId::new(TEST_EXPERT_ID),
            SlotId::new(TEST_SLOT_ID),
        );
    }

    // 2. Capture isolated session snapshot at step 1
    let snapshot = state.snapshot();
    assert_eq!(snapshot.step, 1);
    assert_eq!(snapshot.token_history, vec![TOKEN_STEP_INITIAL]);
    let initial_mutation_epoch = snapshot.snapshot_epoch;

    // 3. Obtain expected reference logits for branch token before state advance
    let mut expected_branch_logits = vec![0.0f32; config.vocab_size];
    decode_step(
        &model,
        TOKEN_STEP_BRANCH_TARGET,
        &mut state,
        &mut expected_branch_logits,
    )
    .expect("Expected branch decode step must succeed");
    assert_eq!(state.step, 2);

    // 4. Advance session with 3 further decode steps (4 advance steps total from snapshot)
    let mut dummy_logits = vec![0.0f32; config.vocab_size];
    for offset in 1..ADVANCE_STEP_COUNT {
        let token = TOKEN_STEP_ADVANCE_BASE + u32::try_from(offset).unwrap_or(0);
        decode_step(&model, token, &mut state, &mut dummy_logits)
            .expect("Advance decode step must succeed");
    }
    assert_eq!(
        state.step,
        1 + ADVANCE_STEP_COUNT,
        "Session step must have advanced by 4 steps from snapshot"
    );

    // 5. Trigger SlotPool eviction / mutation and verify mutation epoch advances
    let zero_payload = vec![0u8; slot_pool.slot_bytes()];
    slot_pool
        .write_slot(SlotId::new(TEST_SLOT_ID), &zero_payload)
        .expect("write_slot must succeed");
    assert!(
        slot_pool.mutation_epoch() > initial_mutation_epoch,
        "SlotPool mutation epoch must advance beyond snapshot epoch"
    );

    // 6. Restore snapshot
    state.restore(&snapshot);
    assert_eq!(state.step, 1, "Restored session step must match snapshot");
    assert_eq!(
        state.token_history,
        vec![TOKEN_STEP_INITIAL],
        "Restored token history must match snapshot"
    );
    // Non-pinned residency must be invalidated due to slot pool mutation epoch mismatch
    assert_eq!(
        state
            .residency()
            .and_then(|r| r.get_resident_slot(LayerIdx::new(0), ExpertId::new(TEST_EXPERT_ID))),
        None,
        "Non-pinned slot must be invalidated after mutation epoch mismatch"
    );

    // 7. Decode branch token again and assert bit-identical logits to pre-advance state
    let mut restored_branch_logits = vec![0.0f32; config.vocab_size];
    decode_step(
        &model,
        TOKEN_STEP_BRANCH_TARGET,
        &mut state,
        &mut restored_branch_logits,
    )
    .expect("Restored branch decode step must succeed");
    assert_eq!(state.step, 2);

    assert_logits_bit_identical(&restored_branch_logits, &expected_branch_logits);
}

#[test]
fn test_session_snapshot_gpu_isolation_mla() {
    let config = mla_model_config();
    verify_snapshot_gpu_isolation_for_config(&config, "MLA");
}

#[test]
fn test_session_snapshot_gpu_isolation_gqa() {
    let config = gqa_model_config();
    verify_snapshot_gpu_isolation_for_config(&config, "GQA");
}

#[test]
fn test_session_snapshot_gpu_isolation_hybrid_kda_gqa() {
    let config = hybrid_kda_gqa_model_config();
    verify_snapshot_gpu_isolation_for_config(&config, "Hybrid KDA+GQA");
}
