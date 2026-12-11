// verification-level: V5
//! Acceptance test for Batched Attention Per Chunk (`L153.C.1`).
//!
//! Asserts:
//! 1. Under `PrefillAttentionMode::BatchedAttention`, prefill attention records in batched chunks.
//! 2. Dispatches per chunk (`prefill_attention_dispatch_groups_total`) are invariant across chunk lengths (16, 64, 256)
//!    for GQA, MLA, and hybrid KDA models.
//! 3. Parity: logits match `PrefillAttentionMode::PerTokenReference` within `numerics_and_quant.md` tolerance.
//! 4. Gate R: routing production through `PerTokenReference` causes dispatches to scale linearly with chunk length, violating invariance.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use flm_common::AttentionKind;
use flm_engine::{
    ModelConfig, PrefillChunkSize, SessionState,
    prefill::{
        PrefillAttentionMode, get_prefill_attention_mode, prefill,
        prefill_attention_dispatch_groups_total, reset_prefill_attention_dispatch_groups_total,
        set_prefill_attention_mode,
    },
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::model::Model;
use flm_testkit::TinyModelSpec;
use gpu_compute::{ComputeDevice, vulkan::Context};

static TEST_MUTEX: Mutex<()> = Mutex::new(());

const TEST_VOCAB_SIZE: usize = 256;
const NUM_LAYERS: usize = 2;
const HIDDEN_SIZE: usize = 64;
const INTERMEDIATE_SIZE: usize = 128;
const GROUP_SIZE: usize = 64;
const MAX_POSITIONS: usize = 2048;
const TEST_SEED_MLA: u64 = 0x153C_1001;
const TEST_SEED_KDA: u64 = 0x153C_1002;
const TEST_SEED_GQA: u64 = 0x153C_1003;
const LOGIT_PARITY_TOLERANCE: f32 = 1e-4;
const CHUNK_LENGTHS: [usize; 3] = [16, 64, 256];
const PARITY_CHUNK_LEN: usize = 64;

struct AttentionModeResetGuard;

impl Drop for AttentionModeResetGuard {
    fn drop(&mut self) {
        set_prefill_attention_mode(PrefillAttentionMode::BatchedAttention);
    }
}

fn create_vulkan_device() -> Option<Arc<dyn ComputeDevice>> {
    match Context::new() {
        Ok(ctx) => {
            let dev: Arc<dyn ComputeDevice> = Arc::new(ctx);
            Some(dev)
        }
        Err(err) => {
            tracing::warn!(error = %err, "Failed to create Vulkan context for L153.C.1 test");
            assert!(
                !flm_testkit::gpu::require_gpu_env(),
                "Vulkan compute context is required but failed to initialize: {err}"
            );
            flm_testkit::gpu::warn_no_gpu();
            None
        }
    }
}

fn build_mla_model(device: Arc<dyn ComputeDevice>) -> flm_common::Result<Model> {
    let spec = TinyModelSpec {
        num_layers: NUM_LAYERS,
        num_experts: 4,
        hidden_size: HIDDEN_SIZE,
        intermediate_size: INTERMEDIATE_SIZE,
        group_size: GROUP_SIZE,
        vocab_size: TEST_VOCAB_SIZE,
    };
    let mut cfg = ModelConfig::from_json_str(&spec.config_json_string())?;
    cfg.layer_group_size = 1;
    cfg.max_position_embeddings = MAX_POSITIONS;
    let model = build_seeded_random_model(device, &cfg, TEST_SEED_MLA);
    assert!(
        model
            .plans
            .iter()
            .all(|p| p.attention == AttentionKind::Mla),
        "MLA model must have AttentionKind::Mla on all layers"
    );
    Ok(model)
}

fn build_hybrid_kda_model(device: Arc<dyn ComputeDevice>) -> flm_common::Result<Model> {
    let spec = TinyModelSpec {
        num_layers: NUM_LAYERS,
        num_experts: 4,
        hidden_size: HIDDEN_SIZE,
        intermediate_size: INTERMEDIATE_SIZE,
        group_size: GROUP_SIZE,
        vocab_size: TEST_VOCAB_SIZE,
    };
    let mut cfg = ModelConfig::from_json_str(&spec.config_json_string())?;
    cfg.layer_group_size = 2;
    cfg.max_position_embeddings = MAX_POSITIONS;
    let model = build_seeded_random_model(device, &cfg, TEST_SEED_KDA);
    assert!(
        model
            .plans
            .iter()
            .any(|p| p.attention == AttentionKind::Kda)
            && model
                .plans
                .iter()
                .any(|p| p.attention == AttentionKind::Mla),
        "Hybrid KDA model must contain both KDA and MLA layers"
    );
    Ok(model)
}

fn build_gqa_model(device: Arc<dyn ComputeDevice>) -> flm_common::Result<Model> {
    let gqa_json = serde_json::json!({
        "model_type": "llama",
        "hidden_size": HIDDEN_SIZE,
        "num_hidden_layers": NUM_LAYERS,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "intermediate_size": INTERMEDIATE_SIZE,
        "vocab_size": TEST_VOCAB_SIZE,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "max_position_embeddings": MAX_POSITIONS
    });
    let cfg = ModelConfig::from_json_str(&gqa_json.to_string())?;
    let model = build_seeded_random_model(device, &cfg, TEST_SEED_GQA);
    assert!(
        model
            .plans
            .iter()
            .all(|p| p.attention == AttentionKind::Gqa),
        "GQA model must have AttentionKind::Gqa on all layers"
    );
    Ok(model)
}

fn make_prompt(len: usize) -> Vec<u32> {
    (0..len)
        .map(|i| u32::try_from((i % 120) + 1).unwrap_or(1))
        .collect()
}

fn measure_prefill_dispatches_and_logits(
    model: &Model,
    chunk_len: usize,
    mode: PrefillAttentionMode,
) -> flm_common::Result<(u64, Vec<f32>)> {
    set_prefill_attention_mode(mode);
    reset_prefill_attention_dispatch_groups_total();
    let prompt = make_prompt(chunk_len);
    let mut state = SessionState::for_model(model);
    state.is_fully_resident = true;
    let mut logits = vec![0.0_f32; model.config.vocab_size];
    prefill(
        model,
        &prompt,
        &mut state,
        Some(PrefillChunkSize::new(chunk_len)?),
        &mut logits,
    )?;
    let dispatches = prefill_attention_dispatch_groups_total();
    Ok((dispatches, logits))
}

fn assert_logits_parity(label: &str, batched: &[f32], reference: &[f32]) {
    assert_eq!(batched.len(), reference.len());
    let mut max_diff = 0.0_f32;
    for (&a, &b) in batched.iter().zip(reference.iter()) {
        assert!(
            a.is_finite() && b.is_finite(),
            "{label}: logits must be finite"
        );
        let diff = (a - b).abs();
        if diff > max_diff {
            max_diff = diff;
        }
    }
    assert!(
        max_diff <= LOGIT_PARITY_TOLERANCE,
        "{label}: BatchedAttention logits must match PerTokenReference within tolerance (max_diff={max_diff})"
    );
}

#[test]
fn test_prefill_attention_mode_contract_and_dispatch_invariance() -> flm_common::Result<()> {
    let _lock = TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _mode_guard = AttentionModeResetGuard;

    set_prefill_attention_mode(PrefillAttentionMode::BatchedAttention);
    assert_eq!(
        get_prefill_attention_mode(),
        PrefillAttentionMode::BatchedAttention,
        "default prefill attention mode must be BatchedAttention"
    );

    let Some(device) = create_vulkan_device() else {
        return Ok(());
    };

    let models = [
        ("GQA", build_gqa_model(Arc::clone(&device))?),
        ("MLA", build_mla_model(Arc::clone(&device))?),
        ("HybridKDA", build_hybrid_kda_model(device)?),
    ];

    for (label, model) in &models {
        let mut dispatches_per_chunk = Vec::with_capacity(CHUNK_LENGTHS.len());
        let mut batched_logits_64 = Vec::new();
        for &chunk_len in &CHUNK_LENGTHS {
            let (count, logits) = measure_prefill_dispatches_and_logits(
                model,
                chunk_len,
                PrefillAttentionMode::BatchedAttention,
            )?;
            dispatches_per_chunk.push(count);
            if chunk_len == PARITY_CHUNK_LEN {
                batched_logits_64 = logits;
            }
        }

        assert_eq!(
            dispatches_per_chunk[0], NUM_LAYERS as u64,
            "{label}: BatchedAttention must record 1 dispatch group per layer"
        );
        assert_eq!(
            dispatches_per_chunk[0], dispatches_per_chunk[1],
            "{label}: dispatches per chunk must be invariant between chunk length 16 and 64"
        );
        assert_eq!(
            dispatches_per_chunk[1], dispatches_per_chunk[2],
            "{label}: dispatches per chunk must be invariant between chunk length 64 and 256"
        );

        let (_ref_dispatches, ref_logits_64) = measure_prefill_dispatches_and_logits(
            model,
            PARITY_CHUNK_LEN,
            PrefillAttentionMode::PerTokenReference,
        )?;
        assert_logits_parity(label, &batched_logits_64, &ref_logits_64);
    }

    Ok(())
}

#[test]
fn test_gate_r_per_token_reference_violates_dispatch_invariance() -> flm_common::Result<()> {
    let _lock = TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _mode_guard = AttentionModeResetGuard;

    let Some(device) = create_vulkan_device() else {
        return Ok(());
    };

    let model = build_mla_model(device)?;
    let mut ref_dispatches = Vec::with_capacity(CHUNK_LENGTHS.len());
    for &chunk_len in &CHUNK_LENGTHS {
        let (count, _logits) = measure_prefill_dispatches_and_logits(
            &model,
            chunk_len,
            PrefillAttentionMode::PerTokenReference,
        )?;
        ref_dispatches.push(count);
    }

    assert_ne!(
        ref_dispatches[0], ref_dispatches[1],
        "Gate R contract: PerTokenReference must scale dispatches with chunk length!"
    );
    assert_ne!(
        ref_dispatches[1], ref_dispatches[2],
        "Gate R contract: PerTokenReference must scale dispatches with chunk length!"
    );
    assert_eq!(ref_dispatches[0] * 4, ref_dispatches[1]);
    assert_eq!(ref_dispatches[1] * 4, ref_dispatches[2]);

    Ok(())
}

#[test]
fn test_prefill_attention_mode_toggle_and_reset() {
    let _lock = TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _mode_guard = AttentionModeResetGuard;

    set_prefill_attention_mode(PrefillAttentionMode::PerTokenReference);
    assert_eq!(
        get_prefill_attention_mode(),
        PrefillAttentionMode::PerTokenReference
    );

    set_prefill_attention_mode(PrefillAttentionMode::BatchedAttention);
    assert_eq!(
        get_prefill_attention_mode(),
        PrefillAttentionMode::BatchedAttention
    );
}
