// verification-level: V5
//! End-to-end integration tests for `Track L120.D.1`:
//! 1. Batched `Class S` MoE Expert-Union Verification ($M = 1 + N$, $|\mathcal{U}_\ell(N)| < K(1+N)$,
//!    `GatherQmmSmallM` vs `CsrBucketedGatherQmm`, and `SpeculativeSlotQuarantine` zero `WorkingSet` eviction on rejection).
//! 2. Draft-Guided Asynchronous `IoPool` Prefetching (`DraftGuidedPrefetchPlanner` / `plan_draft_guided_prerouter_prefetch`
//!    LBA-sorted deduplicated ticket generation).
//! 3. Confidence-Weighted `StreamMode::SoftMiss` Shared-Expert Compensation (`\epsilon_{\text{soft}}(0) = 0.0`,
//!    `\epsilon_{\text{soft}}(m) = \epsilon_0 + \gamma(1-c_m)^2`, and variance-preserving `\beta_{\text{hit}}` & shared scale).
//! 4. Dual-State (`KdaRecurrentState` + `KdaConvState` + `GqaKvCache` / `MlaKvCache`) Ring-Buffer Snapshot & Rollback
//!    (`KdaSpeculativeStateRing`, bit-exact restoration of $S_{t+a}$ on partial acceptance $a < N$).
//! 5. Live `StreamingMetrics` Coupling in `SpeculativeDepthController` (`recommend_depth_with_streaming_health` scaling
//!    $N^*(t)$ between `0`, `2` `MTP`, and `4..=8` `DSpark`).
#![cfg(test)]

use std::collections::HashMap;

use flm_common::policy::SlotPinClass;
use flm_engine::speculative::{
    ev_controller::{
        SpeculativeDepthController, SpeculativeDrafterChoice, SpeculativeSlotQuarantine,
        StreamingHealthSnapshot,
    },
    moe_union_verify::{
        DEFAULT_SHARED_EXPERT_ALPHA_LAYER, DEFAULT_SOFT_MISS_EPS_0, DEFAULT_SOFT_MISS_GAMMA,
        DEFAULT_SOFT_MISS_NORM_EPS, DraftGuidedPrefetchPlanner, MoeUnionKernelRegime,
        apply_soft_miss_compensated_moe_output, compute_confidence_weighted_soft_miss_threshold,
        compute_moe_speculative_expert_union, compute_soft_miss_shared_expert_compensation,
        plan_draft_guided_prerouter_prefetch, rollback_dual_hybrid_qkv_state,
        rollback_dual_hybrid_state,
    },
};
use flm_model::modules::{
    gqa::cache::{GqaKvCache, GqaKvPrecision},
    kda::state::{KdaConvState, KdaRecurrentState, KdaSpeculativeStateRing},
    linear::Linear,
    mla::cache::MlaKvCache,
    prerouter::{BatchedPrerouter, EDGE0_EXPERT_SLOT_BYTES, FeatureTopKMode, PrerouterHead},
};

const TEST_NUM_EXPERTS: usize = 64;
const TEST_TOP_K: usize = 4;
const TEST_HOT_LRU_CAP: usize = 6;
const TEST_FREE_TRANSIENT_SLOTS: usize = 64;
const TEST_HIDDEN_SIZE: usize = 32;
const TEST_PREROUTER_HIDDEN: usize = 16;
const TEST_KDA_HEADS: usize = 4;
const TEST_KDA_HEAD_DIM: usize = 16;
const TEST_KDA_PROJ_DIM: usize = 64;
const TEST_KDA_CONV_KERNEL: usize = 4;
const TEST_FLOAT_TOL: f32 = 1.0e-5;

#[test]
fn test_l120_d1_moe_speculative_expert_union_and_quarantine_isolation() {
    let mut quarantine =
        SpeculativeSlotQuarantine::new(TEST_FREE_TRANSIENT_SLOTS, TEST_TOP_K, TEST_HOT_LRU_CAP);

    // Seed 6 hot WorkingSet experts in the Hot-expert LRU so the LRU is at full capacity (6/6).
    let initial_working_set: [(u16, u16); TEST_HOT_LRU_CAP] =
        [(0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6)];
    for &(layer, exp) in &initial_working_set {
        quarantine.promote_to_hot_lru(layer, exp);
    }
    assert_eq!(quarantine.hot_lru_entries().len(), TEST_HOT_LRU_CAP);
    let hot_snapshot_before: Vec<(u16, u16, u64)> = quarantine.hot_lru_entries().to_vec();

    let mut resident_mask = vec![false; TEST_NUM_EXPERTS];
    for &(_, exp) in &initial_working_set {
        resident_mask[usize::from(exp)] = true;
    }

    // Verification batch M = 1 + N = 5 tokens (anchor m=0 + 4 draft tokens m=1..=4), K = 4.
    // Adjacent tokens share topical experts (1, 2, 3), while draft positions m=1..=4 also route cold experts:
    // - m=1,2 (accepted): cold expert 10
    // - m=3,4 (rejected tail): cold experts 41, 42, 43, 44
    let per_token_topk: Vec<Vec<(u32, f32)>> = vec![
        vec![(1, 0.40), (2, 0.30), (3, 0.20), (4, 0.10)], // m=0 (anchor: all resident)
        vec![(1, 0.38), (2, 0.28), (10, 0.22), (4, 0.12)], // m=1 (accepted draft: cold 10)
        vec![(1, 0.36), (10, 0.30), (3, 0.22), (5, 0.12)], // m=2 (accepted draft: shares 10)
        vec![(2, 0.35), (41, 0.25), (42, 0.22), (6, 0.18)], // m=3 (rejected draft: cold 41, 42)
        vec![(1, 0.34), (43, 0.26), (44, 0.22), (3, 0.18)], // m=4 (rejected draft: cold 43, 44)
    ];
    let confidences = vec![0.95_f32, 0.88_f32, 0.54_f32, 0.31_f32];

    let plan = compute_moe_speculative_expert_union(
        &per_token_topk,
        &resident_mask,
        &confidences,
        &mut quarantine,
    );

    // 1. Prove |U_l(N)| < K * (1 + N):
    // Raw routed slots = 4 * 5 = 20, unique union experts = {1, 2, 3, 4, 5, 6, 10, 41, 42, 43, 44} = 11 < 20.
    assert_eq!(plan.total_tokens, 5);
    assert_eq!(plan.top_k, TEST_TOP_K);
    assert_eq!(plan.raw_routed_slots, 20);
    assert_eq!(plan.unique_union_experts.len(), 11);
    assert!(plan.unique_union_experts.len() < plan.raw_routed_slots);
    assert!((plan.union_compression_ratio - (11.0_f32 / 20.0_f32)).abs() < TEST_FLOAT_TOL);
    assert!(plan.union_compression_ratio < 1.0_f32);
    assert!(plan.ssd_io_amortization_factor > 1.8_f32);

    // 2. Prove kernel regime selection: M = 5 in [2, 8] -> GatherQmmSmallM; M = 10 >= 9 -> CsrBucketedGatherQmm.
    assert_eq!(plan.kernel_regime, MoeUnionKernelRegime::GatherQmmSmallM);
    assert_eq!(
        MoeUnionKernelRegime::select_for_batch_size(8),
        MoeUnionKernelRegime::GatherQmmSmallM
    );
    assert_eq!(
        MoeUnionKernelRegime::select_for_batch_size(9),
        MoeUnionKernelRegime::CsrBucketedGatherQmm
    );

    // 3. Verify cold draft experts (10, 41, 42, 43, 44) were quarantined as SpeculativeTransient
    // WITHOUT evicting or mutating any of the 6 WorkingSet experts in hot_lru before verification commits!
    assert_eq!(quarantine.hot_lru_entries(), hot_snapshot_before.as_slice());
    assert_eq!(
        plan.quarantined_draft_experts,
        vec![(1, 10), (3, 41), (3, 42), (4, 43), (4, 44)]
    );
    for assignment in &plan.expert_assignments {
        if assignment.is_resident {
            assert_eq!(assignment.assigned_pin_class, SlotPinClass::HotLru);
        } else {
            assert_eq!(
                assignment.assigned_pin_class,
                SlotPinClass::SpeculativeTransient
            );
        }
    }

    // Commit verification with only a = 2 accepted draft tokens (rejecting m = 3 and m = 4).
    // If cold experts 41, 42, 43, 44 had not been quarantined, they would have evicted 4 hot WorkingSet experts!
    // Instead, only accepted cold expert 10 (m = 1 <= 2) is promoted, while all 4 rejected cold experts (41..=44)
    // are immediately reclaimed with lru_generation = 0.
    let mut quarantine_reject_all = quarantine.clone();
    let (promoted_zero, reclaimed_all) = quarantine_reject_all.commit_verification(0);
    assert_eq!(promoted_zero, 0);
    assert_eq!(reclaimed_all, 5);
    // Zero WorkingSet eviction when all draft tokens are rejected (a = 0):
    assert_eq!(
        quarantine_reject_all.hot_lru_entries(),
        hot_snapshot_before.as_slice()
    );

    // Partial acceptance (a = 2):
    let (promoted_partial, reclaimed_partial) = quarantine.commit_verification(2);
    assert_eq!(promoted_partial, 1); // only expert 10 (m = 1 <= 2)
    assert_eq!(reclaimed_partial, 4); // experts 41, 42, 43, 44 (m in {3, 4} > 2)
    assert!(quarantine.is_in_hot_lru(0, 10));
    for rejected_exp in [41_u16, 42, 43, 44] {
        assert!(!quarantine.is_in_hot_lru(0, rejected_exp));
    }
    assert_eq!(quarantine.reclaimed_rejected_entries().len(), 4);
    for entry in quarantine.reclaimed_rejected_entries() {
        assert_eq!(entry.pin_class, SlotPinClass::SpeculativeTransient);
        assert_eq!(entry.lru_generation, 0);
        assert!(entry.draft_pos > 2);
    }
}

fn build_seeded_prerouter_head(owner_layer: usize, seed_bias: f32) -> PrerouterHead {
    let feat_dim = TEST_HIDDEN_SIZE + 2 * TEST_NUM_EXPERTS;
    let mut init_w = vec![0.0_f32; TEST_NUM_EXPERTS * feat_dim];
    for exp in 0..TEST_NUM_EXPERTS {
        for col in 0..feat_dim {
            let phase_u16 = match u16::try_from(
                exp.wrapping_mul(17)
                    .wrapping_add(col)
                    .wrapping_add(owner_layer.wrapping_mul(13))
                    % 29,
            )
            .as_ref()
            {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            let phase = f32::from(phase_u16);
            init_w[exp * feat_dim + col] = (phase - 14.0_f32) * 0.02_f32 + seed_bias;
        }
    }
    let fc1_w = vec![0.01_f32; TEST_PREROUTER_HIDDEN * feat_dim];
    let fc2_w = vec![0.01_f32; TEST_NUM_EXPERTS * TEST_PREROUTER_HIDDEN];

    PrerouterHead::new(
        owner_layer,
        Linear::new(feat_dim, TEST_NUM_EXPERTS, init_w, None),
        Linear::new(feat_dim, TEST_PREROUTER_HIDDEN, fc1_w, None),
        Linear::new(TEST_PREROUTER_HIDDEN, TEST_NUM_EXPERTS, fc2_w, None),
        FeatureTopKMode::Executed,
    )
}

#[test]
fn test_l120_d1_draft_guided_prerouter_lba_prefetch_batch() {
    let mut heads_map = HashMap::new();
    let head_layers = [6_usize, 12, 18, 24];
    let mut heads_vec = Vec::with_capacity(head_layers.len());
    for (idx, &layer) in head_layers.iter().enumerate() {
        let bias = f32::from(match u16::try_from(idx).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        }) * 0.005_f32;
        let head = build_seeded_prerouter_head(layer, bias);
        heads_vec.push(head.clone());
        heads_map.insert(layer, head);
    }
    let batched_prerouter = BatchedPrerouter::from_heads_map(&heads_map);

    // 4 drafted token embeddings E(y_1)..E(y_4), where E(y_1) and E(y_2) share similar features
    // so predicted experts overlap across draft tokens.
    let draft_embeddings: Vec<Vec<f32>> = (0..4_usize)
        .map(|m| {
            (0..TEST_HIDDEN_SIZE)
                .map(|d| {
                    let group = m.div_euclid(2);
                    let d_term = f32::from(
                        match u16::try_from(d.wrapping_add(group.wrapping_mul(5))).as_ref() {
                            Ok(&val) => val,
                            Err(_overflow) => 0,
                        },
                    );
                    d_term * 0.15_f32 - 1.2_f32
                })
                .collect()
        })
        .collect();

    // Mark two predicted (layer, expert) pairs as already resident in SlotPool so they must be filtered out.
    let slot_bytes = u32::try_from(EDGE0_EXPERT_SLOT_BYTES).unwrap_or(1_327_104);
    let unfiltered_batch = plan_draft_guided_prerouter_prefetch(
        &draft_embeddings,
        &batched_prerouter,
        TEST_TOP_K,
        &[],
        slot_bytes,
    );
    assert_ne!(unfiltered_batch.tickets.len(), 0);
    assert!(unfiltered_batch.is_lba_sorted());

    let resident_pair = (
        unfiltered_batch.tickets[0].layer_idx,
        unfiltered_batch.tickets[0].expert_id,
    );
    let filtered_batch = plan_draft_guided_prerouter_prefetch(
        &draft_embeddings,
        &batched_prerouter,
        TEST_TOP_K,
        &[resident_pair],
        slot_bytes,
    );

    // Verify resident expert was excluded, duplicates across the 4 draft tokens were coalesced,
    // and tickets are strictly sorted by physical SSD LBA byte offset.
    assert!(filtered_batch.is_lba_sorted());
    assert_eq!(
        filtered_batch.deduplicated_expert_count,
        filtered_batch.tickets.len()
    );
    assert_eq!(
        filtered_batch.deduplicated_expert_count + 1,
        unfiltered_batch.deduplicated_expert_count
    );
    assert!(filtered_batch.deduplicated_expert_count < filtered_batch.raw_predicted_requests);
    assert!(
        filtered_batch
            .tickets
            .iter()
            .all(|t| (t.layer_idx, t.expert_id) != resident_pair)
    );
    assert!(
        filtered_batch
            .tickets
            .iter()
            .all(|t| t.pin_class == SlotPinClass::SpeculativeTransient)
    );

    // Also test planner with individual PrerouterHeads and non-zero base LBA offset:
    let planner = DraftGuidedPrefetchPlanner::new(TEST_TOP_K, TEST_NUM_EXPERTS, slot_bytes, 4096);
    let head_batch =
        planner.plan_with_prerouter_heads(&draft_embeddings, &heads_vec, &[resident_pair]);
    assert!(head_batch.is_lba_sorted());
    assert_ne!(head_batch.tickets.len(), 0);
    assert!(head_batch.tickets[0].lba_offset_bytes >= 4096);
}

#[test]
fn test_l120_d1_confidence_weighted_soft_miss_and_variance_preservation() {
    // 1. Anchor position m = 0 MUST always have threshold 0.0 regardless of confidence argument.
    let eps_anchor = compute_confidence_weighted_soft_miss_threshold(
        0,
        0.10_f32,
        DEFAULT_SOFT_MISS_EPS_0,
        DEFAULT_SOFT_MISS_GAMMA,
    );
    assert_eq!(eps_anchor.to_bits(), 0.0_f32.to_bits());

    // 2. Draft positions m >= 1 follow eps_soft(m) = eps_0 + gamma * (1 - c_m)^2.
    let eps_high_conf = compute_confidence_weighted_soft_miss_threshold(
        1,
        0.90_f32,
        DEFAULT_SOFT_MISS_EPS_0,
        DEFAULT_SOFT_MISS_GAMMA,
    );
    let expected_high = DEFAULT_SOFT_MISS_EPS_0 + DEFAULT_SOFT_MISS_GAMMA * 0.01_f32;
    assert!((eps_high_conf - expected_high).abs() < TEST_FLOAT_TOL);

    let eps_low_conf = compute_confidence_weighted_soft_miss_threshold(
        3,
        0.25_f32,
        DEFAULT_SOFT_MISS_EPS_0,
        DEFAULT_SOFT_MISS_GAMMA,
    );
    let expected_low = DEFAULT_SOFT_MISS_EPS_0 + DEFAULT_SOFT_MISS_GAMMA * (0.75_f32 * 0.75_f32);
    assert!((eps_low_conf - expected_low).abs() < TEST_FLOAT_TOL);
    assert!(eps_low_conf > eps_high_conf);

    // 3. Verify anchor position m = 0 never bypasses any cold expert, whereas low-confidence draft m = 3
    // bypasses cold tail experts with weight < eps_soft(3) and applies variance-preserving compensation.
    let routed_topk = vec![
        (0_u32, 0.55_f32),
        (1_u32, 0.30_f32),
        (2_u32, 0.09_f32),
        (3_u32, 0.06_f32),
    ];
    // Experts 0 and 1 are resident; experts 2 (w=0.09) and 3 (w=0.06) are cold on SSD.
    let resident_mask = vec![true, true, false, false];

    let anchor_comp = compute_soft_miss_shared_expert_compensation(
        0,
        0.25_f32,
        &routed_topk,
        &resident_mask,
        (
            DEFAULT_SOFT_MISS_EPS_0,
            DEFAULT_SOFT_MISS_GAMMA,
            DEFAULT_SHARED_EXPERT_ALPHA_LAYER,
            DEFAULT_SOFT_MISS_NORM_EPS,
        ),
    );
    assert_eq!(anchor_comp.bypassed_cold_experts.len(), 0);
    assert_eq!(anchor_comp.hit_experts.len(), 4);
    assert!((anchor_comp.shared_expert_scale - 1.0_f32).abs() < TEST_FLOAT_TOL);
    assert!((anchor_comp.beta_hit_scale - 1.0_f32).abs() < TEST_FLOAT_TOL);

    // At m = 3 with c_3 = 0.25, eps_soft(3) = 0.03 + 0.12 * 0.5625 = 0.0975.
    // Both cold experts 2 (w=0.09 < 0.0975) and 3 (w=0.06 < 0.0975) are bypassed!
    let tail_comp = compute_soft_miss_shared_expert_compensation(
        3,
        0.25_f32,
        &routed_topk,
        &resident_mask,
        (
            DEFAULT_SOFT_MISS_EPS_0,
            DEFAULT_SOFT_MISS_GAMMA,
            DEFAULT_SHARED_EXPERT_ALPHA_LAYER,
            DEFAULT_SOFT_MISS_NORM_EPS,
        ),
    );
    assert_eq!(
        tail_comp.bypassed_cold_experts,
        vec![(2, 0.09_f32), (3, 0.06_f32)]
    );
    assert_eq!(tail_comp.hit_experts, vec![(0, 0.55_f32), (1, 0.30_f32)]);
    assert!((tail_comp.missed_weight_sum - 0.15_f32).abs() < TEST_FLOAT_TOL);
    assert!((tail_comp.shared_expert_scale - 1.15_f32).abs() < TEST_FLOAT_TOL);
    assert!(tail_comp.beta_hit_scale > 1.0_f32);
    assert!((tail_comp.preserved_energy_ratio - 1.0_f32).abs() < 1.0e-4_f32);

    let shared_out = vec![2.0_f32, -1.0_f32];
    let hit_out = vec![1.0_f32, 3.0_f32];
    let mut compensated = vec![0.0_f32; 2];
    apply_soft_miss_compensated_moe_output(&shared_out, &hit_out, &tail_comp, &mut compensated);
    let expected_0 = tail_comp.shared_expert_scale * 2.0_f32 + tail_comp.beta_hit_scale * 1.0_f32;
    assert!((compensated[0] - expected_0).abs() < TEST_FLOAT_TOL);
}

fn simulate_kda_step(
    step_num: usize,
    ssm: &mut KdaRecurrentState,
    conv_q: &mut KdaConvState,
    conv_k: &mut KdaConvState,
    conv_v: &mut KdaConvState,
) {
    let x_q: Vec<f32> = (0..TEST_KDA_PROJ_DIM)
        .map(|i| {
            let term = f32::from(
                match u16::try_from(i.wrapping_add(step_num.wrapping_mul(7))).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                },
            );
            term * 0.03_f32 - 0.4_f32
        })
        .collect();
    let x_k: Vec<f32> = (0..TEST_KDA_PROJ_DIM)
        .map(|i| {
            let term = f32::from(
                match u16::try_from(i.wrapping_add(step_num.wrapping_mul(11))).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                },
            );
            term * 0.025_f32 - 0.3_f32
        })
        .collect();
    let x_v: Vec<f32> = (0..TEST_KDA_PROJ_DIM)
        .map(|i| {
            let term = f32::from(
                match u16::try_from(i.wrapping_add(step_num.wrapping_mul(13))).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                },
            );
            term * 0.02_f32 + 0.1_f32
        })
        .collect();
    let w_conv: Vec<f32> = (0..(TEST_KDA_PROJ_DIM * TEST_KDA_CONV_KERNEL))
        .map(|i| {
            let term = f32::from(match u16::try_from(i % 9).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            });
            term * 0.05_f32 - 0.15_f32
        })
        .collect();
    let mut out_q = vec![0.0_f32; TEST_KDA_PROJ_DIM];
    let mut out_k = vec![0.0_f32; TEST_KDA_PROJ_DIM];
    let mut out_v = vec![0.0_f32; TEST_KDA_PROJ_DIM];

    conv_q.step(&x_q, &w_conv, &mut out_q);
    conv_k.step(&x_k, &w_conv, &mut out_k);
    conv_v.step(&x_v, &w_conv, &mut out_v);

    for (idx, val) in ssm.state.iter_mut().enumerate() {
        let q_term = out_q[idx % TEST_KDA_PROJ_DIM];
        let k_term = out_k[idx.div_euclid(TEST_KDA_HEAD_DIM) % TEST_KDA_PROJ_DIM];
        let v_term = out_v[(idx + step_num) % TEST_KDA_PROJ_DIM];
        *val = (*val * 0.93_f32) + (q_term * k_term + v_term) * 0.07_f32;
    }
}

#[test]
fn test_l120_d1_kda_recurrent_and_conv_ring_rollback_bit_exact() {
    let anchor_seq_len = 4usize;
    let proposed_drafts = 5usize; // N = 5 -> M = 1 + 5 = 6 steps (m = 0..=5)
    let accepted_count = 2usize; // a = 2 < N = 5

    let mut ssm = KdaRecurrentState::with_dim(TEST_KDA_HEADS, TEST_KDA_HEAD_DIM);
    let mut conv_q = KdaConvState::with_dim(TEST_KDA_PROJ_DIM);
    let mut conv_k = KdaConvState::with_dim(TEST_KDA_PROJ_DIM);
    let mut conv_v = KdaConvState::with_dim(TEST_KDA_PROJ_DIM);

    let mut gqa_cache = GqaKvCache::with_precision(2, 8, GqaKvPrecision::F32);
    let mut mla_cache = MlaKvCache::new();

    // Pre-populate anchor prefix t = 4 tokens in KV caches and KDA state.
    for prefix_step in 0..anchor_seq_len {
        simulate_kda_step(prefix_step, &mut ssm, &mut conv_q, &mut conv_k, &mut conv_v);
        gqa_cache.push(&vec![1.0_f32; 16], &vec![2.0_f32; 16]);
        mla_cache.push(&vec![0.5_f32; 8], &vec![0.25_f32; 4]);
    }
    assert_eq!(gqa_cache.len, anchor_seq_len);
    assert_eq!(mla_cache.len(), anchor_seq_len);

    // Allocate 1 + N = 6 slot KdaSpeculativeStateRing.
    let mut kda_ring = KdaSpeculativeStateRing::for_states(proposed_drafts, &ssm, &conv_q);
    assert_eq!(kda_ring.capacity(), proposed_drafts + 1);

    let mut expected_ssm_at_a = Vec::new();
    let mut gold_q_conv_at_a = Vec::new();
    let mut gold_key_conv_at_a = Vec::new();
    let mut gold_val_conv_at_a = Vec::new();

    // Execute M = 1 + N = 6 verification steps (m = 0 is anchor token x_t, m = 1..=5 are draft tokens).
    for m in 0..=proposed_drafts {
        simulate_kda_step(
            anchor_seq_len + m,
            &mut ssm,
            &mut conv_q,
            &mut conv_k,
            &mut conv_v,
        );
        let captured = kda_ring.capture_step_qkv(m, &ssm, &conv_q, &conv_k, &conv_v);
        assert!(captured);
        let m_f32 = f32::from(u8::try_from(m).unwrap_or(0));
        gqa_cache.push(&vec![m_f32 + 10.0_f32; 16], &vec![m_f32 + 20.0_f32; 16]);
        mla_cache.push(&vec![m_f32 + 1.0_f32; 8], &vec![m_f32 + 2.0_f32; 4]);

        if m == accepted_count {
            expected_ssm_at_a = ssm.state.clone();
            gold_q_conv_at_a = conv_q.buffer.clone();
            gold_key_conv_at_a = conv_k.buffer.clone();
            gold_val_conv_at_a = conv_v.buffer.clone();
        }
    }

    // Before rollback, state reflects m = 5 (rejected tail) and KV caches have length 4 + 6 = 10.
    assert_eq!(gqa_cache.len, anchor_seq_len + 1 + proposed_drafts);
    assert_eq!(mla_cache.len(), anchor_seq_len + 1 + proposed_drafts);
    assert_ne!(ssm.state, expected_ssm_at_a);
    assert_ne!(conv_q.buffer, gold_q_conv_at_a);

    // Roll back to accepted_count = 2 (restored_seq_len = 4 + 1 + 2 = 7):
    let outcome = rollback_dual_hybrid_qkv_state(
        (anchor_seq_len, proposed_drafts, accepted_count),
        &mut ssm,
        (&mut conv_q, &mut conv_k, &mut conv_v),
        &kda_ring,
        Some(&mut gqa_cache),
        Some(&mut mla_cache),
    );

    assert!(outcome.kda_restored);
    assert!(outcome.gqa_rewound);
    assert!(outcome.mla_rewound);
    assert_eq!(outcome.restored_seq_len, 7);
    assert_eq!(outcome.rolled_back_steps, 3);
    assert_eq!(gqa_cache.len, 7);
    assert_eq!(mla_cache.len(), 7);

    // Assert 100% bit-exact IEEE-754 parity of restored KdaRecurrentState (`h`) and KdaConvState (`conv_q/k/v`)!
    for (&actual, &expected) in ssm.state.iter().zip(expected_ssm_at_a.iter()) {
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
    for (&actual, &expected) in conv_q.buffer.iter().zip(gold_q_conv_at_a.iter()) {
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
    for (&actual, &expected) in conv_k.buffer.iter().zip(gold_key_conv_at_a.iter()) {
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
    for (&actual, &expected) in conv_v.buffer.iter().zip(gold_val_conv_at_a.iter()) {
        assert_eq!(actual.to_bits(), expected.to_bits());
    }

    // Also verify single-conv helper rollback_dual_hybrid_state and KdaRecurrentState::capture_speculative_step_ring:
    let mut single_ring = KdaSpeculativeStateRing::for_states(2, &ssm, &conv_q);
    assert!(ssm.capture_speculative_step_ring(&conv_q, &mut single_ring, 0));
    let saved_ssm_state = ssm.state.clone();
    let saved_conv_buffer = conv_q.buffer.clone();
    simulate_kda_step(99, &mut ssm, &mut conv_q, &mut conv_k, &mut conv_v);
    assert!(ssm.capture_speculative_step_ring(&conv_q, &mut single_ring, 1));
    let single_outcome =
        rollback_dual_hybrid_state((7, 1, 0), &mut ssm, &mut conv_q, &single_ring, None, None);
    assert!(single_outcome.kda_restored);
    assert_eq!(ssm.state, saved_ssm_state);
    assert_eq!(conv_q.buffer, saved_conv_buffer);
}

#[test]
fn test_l120_d1_ev_controller_streaming_health_coupling() {
    let mut controller = SpeculativeDepthController::new(8).with_class_s_quarantine(96, 8, 64);

    // 1. Cold cache (hit_rate < 0.65) -> auto-park at N = 0 (Disabled)
    let cold_health = StreamingHealthSnapshot::new(0.58, 2, 0.10);
    let (depth_cold, choice_cold) =
        controller.recommend_depth_with_streaming_health(&cold_health, true, true);
    assert_eq!(depth_cold, 0);
    assert_eq!(choice_cold, SpeculativeDrafterChoice::Disabled);
    assert_eq!(controller.selected_depth(), 0);

    // 2. Saturated IoPool queue (io_queue_depth > 8) even with high hit_rate -> auto-park at N = 0 (Disabled)
    let saturated_io_health = StreamingHealthSnapshot::new(0.92, 9, 0.05);
    let (depth_io, choice_io) =
        controller.recommend_depth_with_streaming_health(&saturated_io_health, true, true);
    assert_eq!(depth_io, 0);
    assert_eq!(choice_io, SpeculativeDrafterChoice::Disabled);

    // 3. Intermediate warm regime (0.65 <= hit_rate < 0.85, io_queue_depth <= 8) -> N = 2 (Mtp)
    let warm_health = StreamingHealthSnapshot::new(0.76, 3, 0.12);
    let (depth_mtp, choice_mtp) =
        controller.recommend_depth_with_streaming_health(&warm_health, true, true);
    assert_eq!(depth_mtp, 2);
    assert_eq!(choice_mtp, SpeculativeDrafterChoice::Mtp);
    assert_eq!(controller.selected_depth(), 2);

    // 4. Hot SlotPool regime (hit_rate >= 0.85) -> scales N in 4..=8 with DSpark
    let dspark_entry_health = StreamingHealthSnapshot::new(0.86, 1, 0.05);
    let (depth_ds_low, choice_ds_low) =
        controller.recommend_depth_with_streaming_health(&dspark_entry_health, true, true);
    assert!((4..=8).contains(&depth_ds_low));
    assert_eq!(choice_ds_low, SpeculativeDrafterChoice::DSpark);

    let dspark_peak_health = StreamingHealthSnapshot::new(0.99, 0, 0.02);
    let (depth_ds_peak, choice_ds_peak) =
        controller.recommend_depth_with_streaming_health(&dspark_peak_health, true, true);
    assert_eq!(depth_ds_peak, 8);
    assert_eq!(choice_ds_peak, SpeculativeDrafterChoice::DSpark);
    assert!(depth_ds_peak > depth_ds_low);
}
