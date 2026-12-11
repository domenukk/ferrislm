// verification-level: V5
//! Integration tests for Dynamic Top-p ("Nucleus") Routing (`MoeRoutingPolicy`) and
//! Weight-Thresholded Soft-Miss Tail Elision (`MoeBlock::apply_soft_miss_tail_elision`).
//!
//! Reference: `docs/design/memory_budget_and_hot_path.md` §3.11.3 & §3.10.3.
#![cfg(test)]

use flm_model::modules::moe::{MoeBlock, MoeRoutingPolicy};

const TEST_TOP_K: usize = 8;
const TEST_N_GROUP: usize = 8;
const TEST_TOPK_GROUP: usize = 4;
const TEST_ROUTED_SCALING: f32 = 2.5;
const UNIT_ROUTED_SCALING: f32 = 1.0;
const NUCLEUS_P: f32 = 0.95;
const NUCLEUS_K_MIN: usize = 2;
const EPS_MISS_MASS: f32 = 0.03;
const MIN_RESIDENT_K: usize = 2;
const NORM_TOLERANCE: f32 = 1e-6;

/// Test 1: `MoeRoutingPolicy::ExactTopK` is bit-identical to `MoeBlock::select_experts`.
#[test]
fn test_exact_topk_policy_is_bit_identical_to_select_experts() {
    let num_experts: u16 = 32;
    let logits: Vec<f32> = (0..num_experts)
        .map(|i| (f32::from(i) * 0.37).sin() * 2.5 + (f32::from(i) * 0.11).cos())
        .collect();
    let bias: Vec<f32> = (0..num_experts)
        .map(|i| (f32::from(i) * 0.05) - 0.4)
        .collect();

    let (base_indices, base_weights) = MoeBlock::select_experts(
        &logits,
        Some(&bias),
        TEST_TOP_K,
        TEST_N_GROUP,
        TEST_TOPK_GROUP,
        TEST_ROUTED_SCALING,
    );
    let (policy_indices, policy_weights) = MoeBlock::select_experts_with_policy(
        &logits,
        Some(&bias),
        TEST_TOP_K,
        TEST_N_GROUP,
        TEST_TOPK_GROUP,
        TEST_ROUTED_SCALING,
        MoeRoutingPolicy::ExactTopK,
    );

    assert_eq!(base_indices, policy_indices);
    assert_eq!(base_weights.len(), policy_weights.len());
    for (bw, pw) in base_weights.iter().zip(policy_weights.iter()) {
        assert_eq!(
            bw.to_bits(),
            pw.to_bits(),
            "ExactTopK must be bit-identical"
        );
    }
    assert_eq!(MoeRoutingPolicy::default(), MoeRoutingPolicy::ExactTopK);
}

/// Test 2: `MoeRoutingPolicy::NucleusTopP { p: 0.95, k_min: 2 }` prunes low-mass tail experts
/// when top experts concentrate >= 95% mass, respects `k_min`, and preserves exact
/// `sum(tilde_g_i)` = 1.0 weight normalization.
#[test]
fn test_nucleus_top_p_prunes_tail_respects_k_min_and_normalizes() {
    let policy = MoeRoutingPolicy::NucleusTopP {
        p: NUCLEUS_P,
        k_min: NUCLEUS_K_MIN,
    };

    // Case A: Top 3 experts concentrate 0.50 + 0.30 + 0.16 = 0.96 >= 0.95 mass out of 8 slots.
    // Input intentionally unsorted to verify descending sort before prefix accumulation.
    let mut indices = vec![10, 2, 7, 14, 5, 21, 9, 1];
    let mut weights = vec![0.01, 0.30, 0.005, 0.50, 0.01, 0.16, 0.01, 0.005];
    MoeBlock::apply_routing_policy_in_place(&mut indices, &mut weights, policy);

    assert_eq!(
        indices,
        vec![14, 2, 21],
        "Expected top 3 experts (mass 0.96 >= 0.95) sorted descending by weight"
    );
    assert_eq!(weights.len(), 3);
    assert!(
        weights.windows(2).all(|w| w[0] >= w[1]),
        "Retained weights must be sorted descending"
    );
    let sum_a: f32 = weights.iter().copied().sum();
    assert!(
        (sum_a - 1.0).abs() <= NORM_TOLERANCE,
        "Expected normalized weight sum 1.0, got {sum_a}"
    );
    let expected_w0 = 0.50 / 0.96;
    assert!((weights[0] - expected_w0).abs() <= NORM_TOLERANCE);

    // Case B: Single dominant expert has 0.98 >= 0.95 mass, but `k_min = 2` must still retain 2 experts.
    let mut dom_indices = vec![4, 11, 8, 3];
    let mut dom_weights = vec![0.98, 0.01, 0.006, 0.004];
    MoeBlock::apply_routing_policy_in_place(&mut dom_indices, &mut dom_weights, policy);

    assert_eq!(
        dom_indices.len(),
        NUCLEUS_K_MIN,
        "k_min = 2 must be respected even when k = 1 exceeds p"
    );
    assert_eq!(dom_indices, vec![4, 11]);
    let sum_b: f32 = dom_weights.iter().copied().sum();
    assert!(
        (sum_b - 1.0).abs() <= NORM_TOLERANCE,
        "Expected normalized weight sum 1.0, got {sum_b}"
    );

    // Case C: End-to-end `MoeBlock::select_experts_with_policy` with concentrated logits.
    let mut peaked_logits = vec![-8.0f32; 32];
    peaked_logits[3] = 8.0;
    peaked_logits[19] = 6.0;
    let (sel_idx, sel_w) = MoeBlock::select_experts_with_policy(
        &peaked_logits,
        None,
        TEST_TOP_K,
        TEST_N_GROUP,
        TEST_TOPK_GROUP,
        UNIT_ROUTED_SCALING,
        policy,
    );
    assert!(
        sel_idx.len() >= NUCLEUS_K_MIN && sel_idx.len() < TEST_TOP_K,
        "Expected nucleus pruning to reduce k_eff from {TEST_TOP_K} to [{NUCLEUS_K_MIN}..{TEST_TOP_K}), got {}",
        sel_idx.len()
    );
    let sum_c: f32 = sel_w.iter().copied().sum();
    assert!(
        (sum_c - 1.0).abs() <= NORM_TOLERANCE,
        "Expected normalized weight sum 1.0 from select_experts_with_policy, got {sum_c}"
    );
}

/// Test 3: `MoeBlock::apply_soft_miss_tail_elision` drops cold misses when
/// `m_miss` <= `epsilon_miss_mass` and `k_hit` >= `min_resident_k`, renormalizing surviving weights to 1.0,
/// while refusing to drop when `m_miss` > `epsilon_miss_mass` or `k_hit` < `min_resident_k`.
#[test]
fn test_soft_miss_tail_elision_elides_low_mass_misses_and_guards_thresholds() {
    // Subcase 1: m_miss = 0.015 + 0.010 = 0.025 <= 0.03 and k_hit = 3 >= 2 -> drops cold tail & renormalizes.
    let mut indices = vec![5, 12, 99, 23, 104];
    let mut weights = vec![0.50, 0.30, 0.015, 0.175, 0.010];
    let resident_set = [5usize, 12, 23];

    let dropped = MoeBlock::apply_soft_miss_tail_elision(
        &mut indices,
        &mut weights,
        |e| resident_set.contains(&e),
        EPS_MISS_MASS,
        MIN_RESIDENT_K,
    );
    assert!(
        dropped,
        "Should elide non-resident tail when m_miss <= eps and k_hit >= min_k"
    );
    assert_eq!(indices, vec![5, 12, 23]);
    assert_eq!(weights.len(), 3);
    let sum_hit: f32 = weights.iter().copied().sum();
    assert!(
        (sum_hit - 1.0).abs() <= NORM_TOLERANCE,
        "Surviving resident weights must sum to 1.0, got {sum_hit}"
    );
    let expected_first = 0.50 / 0.975;
    assert!((weights[0] - expected_first).abs() <= NORM_TOLERANCE);

    // Subcase 2: m_miss = 0.08 > epsilon_miss_mass (0.03) -> must refuse to drop and leave inputs intact.
    let orig_indices = vec![5, 12, 99];
    let orig_weights = vec![0.52, 0.40, 0.08];
    let mut high_miss_indices = orig_indices.clone();
    let mut high_miss_weights = orig_weights.clone();
    let dropped_high_miss = MoeBlock::apply_soft_miss_tail_elision(
        &mut high_miss_indices,
        &mut high_miss_weights,
        |e| resident_set.contains(&e),
        EPS_MISS_MASS,
        MIN_RESIDENT_K,
    );
    assert!(
        !dropped_high_miss,
        "Must refuse soft-miss drop when m_miss > epsilon_miss_mass"
    );
    assert_eq!(high_miss_indices, orig_indices);
    assert_eq!(high_miss_weights, orig_weights);

    // Subcase 3: k_hit = 1 < min_resident_k (2), even though m_miss = 0.02 <= 0.03 -> must refuse to drop.
    let orig_low_k_indices = vec![5, 99];
    let orig_low_k_weights = vec![0.98, 0.02];
    let mut low_k_indices = orig_low_k_indices.clone();
    let mut low_k_weights = orig_low_k_weights.clone();
    let dropped_low_k = MoeBlock::apply_soft_miss_tail_elision(
        &mut low_k_indices,
        &mut low_k_weights,
        |e| e == 5,
        EPS_MISS_MASS,
        MIN_RESIDENT_K,
    );
    assert!(
        !dropped_low_k,
        "Must refuse soft-miss drop when k_hit < min_resident_k"
    );
    assert_eq!(low_k_indices, orig_low_k_indices);
    assert_eq!(low_k_weights, orig_low_k_weights);
}
