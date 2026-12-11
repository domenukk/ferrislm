// verification-level: V5
//! Integration tests for dynamic entropy-adaptive draft length governor (`Track L152.C.2`).
#![cfg(test)]

use flm_engine::speculative::{AdaptiveDraftGovernor, GovernorConfig, compute_shannon_entropy};

#[test]
fn test_governor_initial_state_and_defaults() {
    let governor = AdaptiveDraftGovernor::default();
    assert_eq!(governor.current_draft_length(), 4);
    assert_eq!(governor.flm_spec_decode_governor_draft_len(), 4);
    assert_eq!(governor.total_proposed_drafts(), 0);
    assert_eq!(governor.total_accepted_drafts(), 0);
    assert_eq!(governor.total_speculative_rounds(), 0);
    assert!((governor.acceptance_rate_ewma() - 0.70).abs() < 1e-4);
}

#[test]
fn test_governor_shannon_entropy_calculation() {
    // Empty logits yield zero entropy
    assert!(compute_shannon_entropy(&[]).abs() < f64::EPSILON);

    // Uniform logits over 4 tokens: H = ln(4) approx 1.38629 nats
    let uniform_logits = [0.0f32, 0.0, 0.0, 0.0];
    let uniform_entropy = compute_shannon_entropy(&uniform_logits);
    assert!((uniform_entropy - 4.0f64.ln()).abs() < 1e-4);

    // Highly peaked logits (one-hot): H approx 0.0 nats
    let peaked_logits = [50.0f32, -50.0, -50.0, -50.0];
    let peaked_entropy = compute_shannon_entropy(&peaked_logits);
    assert!(peaked_entropy < 0.01);
}

#[test]
fn test_governor_expands_draft_length_on_low_entropy_high_acceptance() {
    let mut governor = AdaptiveDraftGovernor::default();
    assert_eq!(governor.current_draft_length(), 4);

    // Peaked logits: low entropy (approx 0 nats)
    let peaked_logits = [30.0f32, 0.0, 0.0, 0.0];

    // Simulate 20 successive rounds of 100% acceptance on low-entropy boilerplate
    for _ in 0..20 {
        governor.record_draft_step(4, 4, &peaked_logits);
    }

    assert!(governor.acceptance_rate_ewma() > 0.90);
    assert!(governor.transition_entropy_ewma() < 0.50);
    assert_eq!(governor.current_draft_length(), 8);
    assert_eq!(governor.flm_spec_decode_governor_draft_len(), 8);
}

#[test]
fn test_governor_contracts_draft_length_on_high_entropy_low_acceptance() {
    let mut governor = AdaptiveDraftGovernor::default();
    assert_eq!(governor.current_draft_length(), 4);

    // High entropy uniform distribution over 16 tokens: H = ln(16) approx 2.77 nats
    let uniform_logits = [0.0f32; 16];

    // Simulate 20 successive rounds of 0% acceptance on high-entropy creative branching
    for _ in 0..20 {
        governor.record_draft_step(4, 0, &uniform_logits);
    }

    assert!(governor.acceptance_rate_ewma() < 0.20);
    assert!(governor.transition_entropy_ewma() > 2.00);
    assert_eq!(governor.current_draft_length(), 1);
    assert_eq!(governor.flm_spec_decode_governor_draft_len(), 1);
}

#[test]
fn test_governor_reset_restores_defaults() {
    let mut governor = AdaptiveDraftGovernor::default();
    let uniform_logits = [0.0f32; 16];
    for _ in 0..15 {
        governor.record_draft_step(4, 0, &uniform_logits);
    }
    assert_eq!(governor.current_draft_length(), 1);

    governor.reset();
    assert_eq!(governor.current_draft_length(), 4);
    assert_eq!(governor.total_speculative_rounds(), 0);
    assert_eq!(governor.total_proposed_drafts(), 0);
    assert_eq!(governor.total_accepted_drafts(), 0);
}

#[test]
fn test_governor_custom_bounds() {
    let config = GovernorConfig {
        min_draft_len: 2,
        max_draft_len: 6,
        initial_draft_len: 3,
        ..GovernorConfig::default()
    };
    let mut governor = AdaptiveDraftGovernor::new(config);
    assert_eq!(governor.current_draft_length(), 3);

    let uniform_logits = [0.0f32; 16];
    for _ in 0..25 {
        governor.record_draft_step(4, 0, &uniform_logits);
    }
    // Cannot contract below configured min_draft_len = 2
    assert_eq!(governor.current_draft_length(), 2);

    let peaked_logits = [30.0f32, 0.0, 0.0, 0.0];
    for _ in 0..25 {
        governor.record_draft_step(4, 4, &peaked_logits);
    }
    // Cannot expand above configured max_draft_len = 6
    assert_eq!(governor.current_draft_length(), 6);
}

#[test]
fn test_gate_r_frozen_governor_violates_dynamic_adaptation() {
    let mut governor = AdaptiveDraftGovernor::default();
    // Simulate Gate R perturbation: freeze draft length to constant 4
    governor.set_frozen_draft_length(Some(4));

    let peaked_logits = [30.0f32, 0.0, 0.0, 0.0];
    for _ in 0..20 {
        governor.record_draft_step(4, 4, &peaked_logits);
    }

    // With perturbation active, length is frozen to 4 and never expands to 8
    assert_eq!(governor.current_draft_length(), 4);

    // Unfreeze / restore normal governor behavior
    governor.set_frozen_draft_length(None);
    for _ in 0..20 {
        governor.record_draft_step(4, 4, &peaked_logits);
    }
    // Restored governor expands to 8
    assert_eq!(governor.current_draft_length(), 8);
}
