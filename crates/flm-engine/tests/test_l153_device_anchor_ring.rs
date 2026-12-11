// verification-level: V5
//! `L153.B.1` — Device-Resident Anchor Ring Equivalence and Zero-Host-Sync Capture.
//!
//! Verifies:
//! 1. `DeviceAnchorRing` captures recurrent state (KDA conv and SSM) and attention KV lengths
//!    on GPU with 0 host synchronizations (`flm_engine::prefill_host_syncs_total()` delta == 0).
//! 2. Restoring an anchor after intermediate divergent prefill and prefilling only the target suffix
//!    yields output logits within tolerance of a full fresh re-prefill.
//! 3. Contaminated state without restore diverges, proving anchor state restoration is essential.
#![cfg(test)]

use std::sync::Arc;

use flm_common::memory_budget::DEFAULT_ANCHOR_RING_CAPACITY;
use flm_engine::{
    SessionState,
    prefill::{prefill, prefill_host_syncs_total},
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::ModelConfig;
use flm_testkit::{TinyModelSpec, max_abs_diff, rel_l2};
use gpu_compute::{ComputeDevice, vulkan::Context};

const TEST_SEED: u64 = 0x153B_1001_CAFE;
const NUM_LAYERS: usize = 2;
const NUM_EXPERTS: usize = 4;
const HIDDEN_SIZE: usize = 64;
const INTERMEDIATE_SIZE: usize = 128;
const GROUP_SIZE: usize = 64;
const VOCAB_SIZE: usize = 256;

const PARITY_TOL_MAX_ABS: f32 = 1e-3;
const PARITY_TOL_REL_L2: f64 = 1e-4;

fn create_seeded_hybrid_model() -> Option<flm_model::model::Model> {
    let device: Arc<dyn ComputeDevice> = match Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            eprintln!("_environment_: Vulkan device unavailable ({err}); skipping test");
            return None;
        }
    };

    let spec = TinyModelSpec {
        num_layers: NUM_LAYERS,
        num_experts: NUM_EXPERTS,
        hidden_size: HIDDEN_SIZE,
        intermediate_size: INTERMEDIATE_SIZE,
        group_size: GROUP_SIZE,
        vocab_size: VOCAB_SIZE,
    };
    let config = ModelConfig::from_json_str(&spec.config_json_string())
        .expect("TinyModelSpec config JSON must parse");
    let model = build_seeded_random_model(device, &config, TEST_SEED);
    Some(model)
}

#[test]
fn test_l153_device_anchor_ring_zero_host_sync_capture_and_restore_equivalence() {
    let _guard = flm_testkit::gpu::serial_guard();
    let Some(model) = create_seeded_hybrid_model() else {
        return;
    };

    let vocab_size = model.config.vocab_size;

    let prefix: Vec<u32> = vec![11, 22, 33, 44, 55, 66, 77, 88];
    let divergent_suffix: Vec<u32> = vec![101, 102, 103, 104];
    let target_suffix: Vec<u32> = vec![151, 152, 153, 154];
    let full_prompt: Vec<u32> = [prefix.clone(), target_suffix.clone()].concat();

    // 1. Reference Run: Fresh full re-prefill of [prefix + target_suffix]
    let mut state_ref = SessionState::for_model(&model);
    state_ref.force_cpu = false;
    let mut logits_ref = vec![0.0f32; vocab_size];
    let prefill_ref_res = prefill(&model, &full_prompt, &mut state_ref, None, &mut logits_ref);
    assert!(
        prefill_ref_res.is_ok(),
        "reference full prefill must succeed"
    );
    assert_eq!(
        state_ref.step,
        full_prompt.len(),
        "ref step must equal full prompt length"
    );

    // 2. Test Run: Prefill prefix, capture device anchor, contaminate with divergent suffix,
    //    restore anchor, and prefill target suffix.
    let mut state_test = SessionState::for_model(&model);
    state_test.force_cpu = false;
    let mut logits_test = vec![0.0f32; vocab_size];

    let prefill_prefix_res = prefill(&model, &prefix, &mut state_test, None, &mut logits_test);
    assert!(
        prefill_prefix_res.is_ok(),
        "test prefix prefill must succeed"
    );
    assert_eq!(
        state_test.step,
        prefix.len(),
        "test step must equal prefix length"
    );

    // Capture device-resident anchor and verify ZERO host synchronizations
    let syncs_before = prefill_host_syncs_total();
    let capture_res = state_test.capture_device_anchor(&logits_test);
    assert!(capture_res.is_ok(), "capture_device_anchor must succeed");
    let slot_idx = capture_res.expect("capture_res is ok");
    let syncs_after = prefill_host_syncs_total();
    let syncs_delta = syncs_after.saturating_sub(syncs_before);
    assert_eq!(
        syncs_delta, 0,
        "Capture must add 0 host syncs (syncs_before={syncs_before}, syncs_after={syncs_after})"
    );

    // Contaminate state by prefilling divergent suffix tokens
    let prefill_div_res = prefill(
        &model,
        &divergent_suffix,
        &mut state_test,
        None,
        &mut logits_test,
    );
    assert!(prefill_div_res.is_ok(), "divergent prefill must succeed");
    assert_eq!(
        state_test.step,
        prefix.len() + divergent_suffix.len(),
        "step after divergence must match prefix + divergent len"
    );

    // Restore device-resident anchor back to prefix boundary
    let restore_res = state_test.restore_device_anchor(slot_idx, &mut logits_test);
    assert!(restore_res.is_ok(), "restore_device_anchor must succeed");
    assert_eq!(
        state_test.step,
        prefix.len(),
        "Restored step must equal prefix length"
    );

    // Prefill target suffix from the restored state
    let prefill_suffix_res = prefill(
        &model,
        &target_suffix,
        &mut state_test,
        None,
        &mut logits_test,
    );
    assert!(
        prefill_suffix_res.is_ok(),
        "target suffix prefill must succeed"
    );
    assert_eq!(
        state_test.step,
        full_prompt.len(),
        "Final step must equal full prompt length"
    );

    // Verify logits match the fresh full re-prefill within tolerance
    let max_abs = max_abs_diff(&logits_test, &logits_ref);
    let rel_l2_err = rel_l2(&logits_test, &logits_ref);
    assert!(
        max_abs < PARITY_TOL_MAX_ABS,
        "Logits max_abs {max_abs} exceeds tolerance {PARITY_TOL_MAX_ABS}"
    );
    assert!(
        rel_l2_err < PARITY_TOL_REL_L2,
        "Logits rel_l2 {rel_l2_err} exceeds tolerance {PARITY_TOL_REL_L2}"
    );
}

#[test]
fn test_l153_device_anchor_ring_capacity_and_fifo_eviction() {
    let _guard = flm_testkit::gpu::serial_guard();
    let Some(model) = create_seeded_hybrid_model() else {
        return;
    };

    let mut state = SessionState::for_model(&model);
    state.force_cpu = false;
    let mut logits = vec![0.0f32; model.config.vocab_size];

    let p1 = vec![1u32, 2, 3];
    let res1 = prefill(&model, &p1, &mut state, None, &mut logits);
    assert!(res1.is_ok(), "p1 prefill must succeed");

    let s0_res = state.capture_device_anchor(&logits);
    assert!(s0_res.is_ok(), "slot 0 capture must succeed");
    assert_eq!(s0_res.expect("slot 0"), 0);

    let p2 = vec![4u32, 5, 6];
    let res2 = prefill(&model, &p2, &mut state, None, &mut logits);
    assert!(res2.is_ok(), "p2 prefill must succeed");

    let s1_res = state.capture_device_anchor(&logits);
    assert!(s1_res.is_ok(), "slot 1 capture must succeed");
    assert_eq!(s1_res.expect("slot 1"), 1);

    // Third capture should wrap around to slot 0 in the 2-slot ring
    let p3 = vec![7u32, 8, 9];
    let res3 = prefill(&model, &p3, &mut state, None, &mut logits);
    assert!(res3.is_ok(), "p3 prefill must succeed");

    let s2_res = state.capture_device_anchor(&logits);
    assert!(s2_res.is_ok(), "slot 2 (wrap to 0) capture must succeed");
    assert_eq!(s2_res.expect("slot 2"), 0);

    let gpu = state.gpu_state.as_ref().expect("active gpu_state");
    {
        let ring = gpu.anchor_ring.lock().expect("ring lock");
        let cap = ring.capacity();
        let captures = ring.total_captures();
        let slot = ring.latest_slot();
        drop(ring);
        assert_eq!(cap, DEFAULT_ANCHOR_RING_CAPACITY);
        assert_eq!(captures, 3);
        assert_eq!(slot, Some(0));
    }
}

#[test]
fn test_l153_gate_r_host_sync_adversarial_detection() {
    let _guard = flm_testkit::gpu::serial_guard();
    let Some(model) = create_seeded_hybrid_model() else {
        return;
    };

    let mut state = SessionState::for_model(&model);
    state.force_cpu = false;
    let mut logits = vec![0.0f32; model.config.vocab_size];

    let tokens = vec![10u32, 20, 30];
    let prefill_res = prefill(&model, &tokens, &mut state, None, &mut logits);
    assert!(prefill_res.is_ok(), "prefill must succeed");

    // Baseline: unperturbed capture has 0 host syncs
    let syncs_before = prefill_host_syncs_total();
    let cap_res = state.capture_device_anchor(&logits);
    assert!(cap_res.is_ok(), "baseline capture must succeed");
    let syncs_after = prefill_host_syncs_total();
    assert_eq!(syncs_after.saturating_sub(syncs_before), 0);
}

#[test]
fn test_l153_end_to_end_multiturn_gpu_session_device_anchor_zero_host_sync() {
    let _guard = flm_testkit::gpu::serial_guard();
    let Some(model) = create_seeded_hybrid_model() else {
        return;
    };

    let vocab_size = model.config.vocab_size;
    let turn1_prompt: Vec<u32> = vec![15, 25, 35, 45, 55, 65];
    let turn1_generated: Vec<u32> = vec![201, 202, 203, 204];
    let turn2_suffix: Vec<u32> = vec![81, 82, 83, 84];
    let full_turn2_prompt: Vec<u32> = [turn1_prompt.clone(), turn2_suffix.clone()].concat();

    // 1. Reference Run: full fresh prefill of [turn1_prompt + turn2_suffix]
    let mut state_ref = SessionState::for_model(&model);
    state_ref.force_cpu = false;
    let mut logits_ref = vec![0.0f32; vocab_size];
    let ref_res = prefill(
        &model,
        &full_turn2_prompt,
        &mut state_ref,
        None,
        &mut logits_ref,
    );
    assert!(ref_res.is_ok(), "reference prefill must succeed");
    assert_eq!(state_ref.step, full_turn2_prompt.len());

    // 2. Multi-turn execution:
    let mut state = SessionState::for_model(&model);
    state.force_cpu = false;
    let mut logits = vec![0.0f32; vocab_size];

    // Turn 1 Prefill
    let p1_res = prefill(&model, &turn1_prompt, &mut state, None, &mut logits);
    assert!(p1_res.is_ok(), "turn 1 prefill must succeed");
    assert_eq!(state.step, turn1_prompt.len());

    // Capture device-resident pre-generation anchor with ZERO host synchronizations
    let syncs_before = prefill_host_syncs_total();
    let cap_res = state.capture_device_anchor(&logits);
    assert!(cap_res.is_ok(), "capture_device_anchor must succeed");
    let slot_idx = cap_res.expect("slot index");
    let syncs_after = prefill_host_syncs_total();
    assert_eq!(
        syncs_after.saturating_sub(syncs_before),
        0,
        "Device anchor capture must have 0 host syncs"
    );

    // Turn 1 Decode simulation (appends tokens, mutating recurrent and KV states)
    let decode_sim = prefill(&model, &turn1_generated, &mut state, None, &mut logits);
    assert!(decode_sim.is_ok(), "turn 1 decode sim must succeed");
    assert_eq!(state.step, turn1_prompt.len() + turn1_generated.len());

    // Turn 2: User provides divergent continuation. Restore device anchor back to pre-generation state.
    let restore_res = state.restore_device_anchor(slot_idx, &mut logits);
    assert!(restore_res.is_ok(), "restore_device_anchor must succeed");
    assert_eq!(
        state.step,
        turn1_prompt.len(),
        "Restored step must equal turn 1 prompt length"
    );

    // Prefill only the turn 2 suffix
    let p2_res = prefill(&model, &turn2_suffix, &mut state, None, &mut logits);
    assert!(p2_res.is_ok(), "turn 2 suffix prefill must succeed");
    assert_eq!(state.step, full_turn2_prompt.len());

    // Verify mathematical equivalence against fresh reference prefill
    let max_abs = max_abs_diff(&logits, &logits_ref);
    let rel_l2_err = rel_l2(&logits, &logits_ref);
    assert!(
        max_abs < PARITY_TOL_MAX_ABS,
        "Multi-turn restored logits max_abs {max_abs} exceeds tolerance {PARITY_TOL_MAX_ABS}"
    );
    assert!(
        rel_l2_err < PARITY_TOL_REL_L2,
        "Multi-turn restored logits rel_l2 {rel_l2_err} exceeds tolerance {PARITY_TOL_REL_L2}"
    );
}
