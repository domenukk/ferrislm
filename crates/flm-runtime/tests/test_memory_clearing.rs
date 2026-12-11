// verification-level: V5
//! Memory hygiene, session reset, and bundle integrity tests (`docs/security_model.md` §3, §7, L25.12).
#![cfg(test)]

use std::sync::Arc;

use flm_common::{ExpertId, LayerIdx};
use flm_engine::{SessionState, prefill};
use flm_model::{ModelConfig, model::Model, modules::mla::MlaKvCache};
use flm_stream::{
    MultiChunkSlotPool, SlotId, SlotPool, StreamError, VulkanSlotPool,
    store::{BUNDLE_BYTES, ExpertStore},
};
use flm_testkit::TinyModelSpec;
use gpu_compute::vulkan::Context;

#[test]
fn test_pages_are_zeroed_on_allocation() {
    // 1. VulkanSlotPool initial allocation & recycled slot zeroing
    let slot_pool = VulkanSlotPool::new_host(2, 2048).expect("create host SlotPool");
    let slot0 = SlotId(0);
    let mut initial_buf = vec![0xFFu8; 2048];
    slot_pool
        .read_slot(slot0, &mut initial_buf)
        .expect("read initial slot");
    assert!(
        initial_buf.iter().all(|&b| b == 0),
        "Initial VulkanSlotPool allocation must be zeroed"
    );

    let dirty_slot_data = vec![0xCDu8; 2048];
    slot_pool
        .write_slot(slot0, &dirty_slot_data)
        .expect("write dirty slot");

    let mut slot_read_buf = vec![0xFFu8; 2048];
    slot_pool
        .read_slot(slot0, &mut slot_read_buf)
        .expect("read slot");
    assert_eq!(slot_read_buf, dirty_slot_data);

    slot_pool.zero_slot(slot0).expect("zero_slot");
    slot_pool
        .read_slot(slot0, &mut slot_read_buf)
        .expect("read zeroed slot");
    assert!(
        slot_read_buf.iter().all(|&b| b == 0),
        "Recycled VulkanSlotPool slot must be cleanly zeroed"
    );

    // 2. MultiChunkSlotPool recycled slot zeroing across chunks
    let cpu_dev = flm_engine::create_cpu_device();
    let multi_pool: Arc<dyn SlotPool> = Arc::new(
        MultiChunkSlotPool::new_device_with_mapping(cpu_dev.as_ref(), 4, 1024, 2048, true, 1)
            .expect("create MultiChunkSlotPool"),
    );
    let slot_chunk1 = SlotId(2);
    let mut chunk_read = vec![0xFFu8; 1024];
    multi_pool
        .read_slot(slot_chunk1, &mut chunk_read)
        .expect("read initial multi-chunk slot");
    assert!(
        chunk_read.iter().all(|&b| b == 0),
        "Initial MultiChunkSlotPool slot must be zeroed"
    );
    let dirty_chunk = vec![0xABu8; 1024];
    multi_pool
        .write_slot(slot_chunk1, &dirty_chunk)
        .expect("write dirty multi-chunk slot");
    multi_pool
        .read_slot(slot_chunk1, &mut chunk_read)
        .expect("read dirty multi-chunk slot");
    assert_eq!(chunk_read, dirty_chunk);
    multi_pool
        .zero_slot(slot_chunk1)
        .expect("zero_slot on MultiChunkSlotPool");
    multi_pool
        .read_slot(slot_chunk1, &mut chunk_read)
        .expect("read recycled multi-chunk slot");
    assert!(
        chunk_read.iter().all(|&b| b == 0),
        "Recycled MultiChunkSlotPool slot must be zeroed"
    );

    // 3. MlaKvCache truncate_tokens(0) clears host entries, prefix pages, and tail entries
    let mut mla_cache = MlaKvCache::new();
    for step in 0..70u8 {
        let latent = vec![f32::from(step) + 1.0; 512];
        let k_pe = vec![f32::from(step) + 0.5; 64];
        mla_cache.push(&latent, &k_pe);
    }
    assert_eq!(mla_cache.len(), 70);
    assert_ne!(mla_cache.prefix_pages.len(), 0);
    mla_cache.truncate_tokens(0);
    assert_eq!(mla_cache.len(), 0);
    assert!(mla_cache.entries.is_empty());
    assert_eq!(mla_cache.prefix_pages.len(), 0);
    assert!(mla_cache.tail_entries.is_empty());
}

#[test]
fn test_session_reset_clears_recurrent_state() {
    let ctx: Arc<dyn gpu_compute::ComputeDevice> = match Context::new() {
        Ok(c) => Arc::new(c),
        Err(err) => {
            tracing::warn!("GPU context unavailable, skipping test: {err}");
            return;
        }
    };
    let spec = TinyModelSpec::default();
    let json_str = spec.config_json_string();
    let config = ModelConfig::from_json_str(&json_str).expect("parse ModelConfig");

    let model = Model::zeros(Arc::clone(&ctx), &config);
    let mut session_reused = SessionState::from_config(&config);
    let mut session_fresh = SessionState::from_config(&config);

    // 1. Condition session 1 on prompt A (tokens [10, 20, 30])
    let prompt_a = [10u32, 20, 30];
    let mut logits_a = vec![0.0f32; config.vocab_size];
    prefill(&model, &prompt_a, &mut session_reused, None, &mut logits_a)
        .expect("prefill prompt A on session 1");

    // Recurrent step must be advanced
    assert_eq!(session_reused.step, 3);
    assert_eq!(session_reused.token_history.len(), 3);

    // 2. Call reset on session 1 (simulating session reuse for Tenant B)
    session_reused.reset();
    assert_eq!(session_reused.step, 0, "Step counter must be reset to 0");
    assert!(
        session_reused.token_history.is_empty(),
        "Token history must be cleared"
    );

    // 3. Forward prompt B (tokens [40, 50]) on both reset session and fresh session
    let prompt_b = [40u32, 50];
    let mut logits_reused = vec![0.0f32; config.vocab_size];
    let mut logits_fresh = vec![0.0f32; config.vocab_size];

    prefill(
        &model,
        &prompt_b,
        &mut session_reused,
        None,
        &mut logits_reused,
    )
    .expect("prefill prompt B on reused session");
    prefill(
        &model,
        &prompt_b,
        &mut session_fresh,
        None,
        &mut logits_fresh,
    )
    .expect("prefill prompt B on fresh session");

    // 4. Assert: Post-reset output is bit-for-bit identical to fresh session (KDA recurrence leak check)
    assert_eq!(logits_reused.len(), logits_fresh.len());
    for (i, (&v_reused, &v_fresh)) in logits_reused.iter().zip(logits_fresh.iter()).enumerate() {
        assert_eq!(
            v_reused.to_bits(),
            v_fresh.to_bits(),
            "Logit mismatch at index {i}: reused {v_reused} vs fresh {v_fresh} — recurrent state leaked across reset()"
        );
    }
}

#[test]
fn test_expert_bundle_hash_mismatch_is_error() {
    let spec = TinyModelSpec {
        num_layers: 2,
        num_experts: 2,
        hidden_size: 1536,
        intermediate_size: 512,
        group_size: 64,
        vocab_size: 256,
    };
    let safetensors_bytes = spec.generate_safetensors_bytes();
    let st = flm_safetensors::SafeTensors::from_bytes(&safetensors_bytes)
        .expect("open synthetic SafeTensors");
    let store = ExpertStore::new(Arc::new(st));

    let layer = LayerIdx::new(1);
    let expert = ExpertId::new(0);

    // 1. Get real bundle hash
    let expected_hash = store
        .bundle_hash(layer, expert)
        .expect("compute bundle hash");
    assert_ne!(expected_hash, 0);

    // 2. Verified read with correct hash succeeds
    let mut dst = vec![0u8; BUNDLE_BYTES];
    let res_ok = store.read_bundle_into_verified(layer, expert, &mut dst, expected_hash);
    assert!(
        matches!(res_ok, Ok(n) if n == BUNDLE_BYTES),
        "Verified read with matching hash must succeed"
    );

    // 3. Verified read with tampered / corrupted hash MUST FAIL
    let tampered_hash = expected_hash ^ 0xDEAD_BEEF_CAFE;
    let res_err = store.read_bundle_into_verified(layer, expert, &mut dst, tampered_hash);
    assert!(
        matches!(res_err, Err(StreamError::IntegrityHashMismatch { .. })),
        "Tampered bundle hash must return IntegrityHashMismatch error, got {res_err:?}"
    );

    if let Err(StreamError::IntegrityHashMismatch {
        expected_hash: exp,
        actual_hash: act,
        ..
    }) = res_err
    {
        assert_eq!(exp, tampered_hash);
        assert_eq!(act, expected_hash);
    }
}
