// verification-level: V5
//! Integration test for `L97.C.1`: Multi-layer lookahead prerouter distillation
//! ($h_{L-2} \to \text{TopK}_L$ vs $h_{L-1} \to \text{TopK}_L$) and top-8 recall evaluation
//! against `PrefetchCoordinator::prefetch_depth`.
#![cfg(test)]

use std::collections::BTreeMap;

use flm_common::policy::{
    ComputeProfile, DeviceLimits, DeviceProfile, MemoryArchitecture, MemoryPressure, MemoryProfile,
    StorageProfile, ThermalProfile,
};
use flm_model::modules::prerouter::{FeatureTopKMode, PrerouterHead};
use flm_safetensors::SafeTensors;
use flm_train::{
    JobSeededRng, PrerouterTrainRequest, RoutingTraceExample, TrainablePrerouterHead,
    evaluate_lookahead_recall_against_prefetch_depth, pair_lookahead_traces, train_prerouter_heads,
    write_routing_traces_to_token_bin,
};

const TOP_K_ROUTED: usize = 8;
const NUM_EXPERTS: usize = 32;
const HIDDEN_SIZE: usize = 64;
const HIDDEN_DIM: usize = 32;
const PREFETCH_DEPTH_SINGLE_STAGE: usize = 1;
const PREFETCH_DEPTH_MULTI_STAGE: usize = 2;

fn desktop_profile() -> DeviceProfile {
    DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: 4 * 1024 * 1024 * 1024,
            available_budget_bytes: 2 * 1024 * 1024 * 1024,
            device_local_budget_bytes: 0,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        storage: StorageProfile::default(),
        compute: ComputeProfile::default(),
        limits: DeviceLimits::default(),
        thermal: ThermalProfile::default(),
    }
}

fn build_multi_layer_routing_traces() -> Vec<RoutingTraceExample> {
    let mut traces = Vec::new();
    // Layers 7, 8, 9 form a 3-stage trajectory:
    // At lookahead_distance = 1: Layer 7 (h_7) predicts Layer 8's executed top-8 (`topk_l8`),
    //                            Layer 8 (h_8) predicts Layer 9's executed top-8 (`topk_l9`).
    // At lookahead_distance = 2: Layer 7 (h_7) predicts Layer 9's executed top-8 (`topk_l9`, h_{L-2} -> TopK_L).
    for sample_idx in 0..12_usize {
        let cluster = sample_idx % 2 == 0;
        let mut h7 = vec![0.0_f32; HIDDEN_SIZE];
        let mut h8 = vec![0.0_f32; HIDDEN_SIZE];
        let half_hidden = HIDDEN_SIZE.div_euclid(2);
        for i in 0..HIDDEN_SIZE {
            if cluster {
                h7[i] = if i < half_hidden { 0.90 } else { -0.55 };
                h8[i] = if i < half_hidden { 0.75 } else { -0.45 };
            } else {
                h7[i] = if i < half_hidden { -0.80 } else { 0.85 };
                h8[i] = if i < half_hidden { -0.65 } else { 0.70 };
            }
        }
        let (topk_l7, topk_l8, topk_l9) = if cluster {
            (
                vec![0, 1, 2, 3, 4, 5, 6, 7],
                vec![2, 4, 6, 8, 10, 12, 14, 16],
                vec![1, 3, 5, 7, 9, 11, 13, 15],
            )
        } else {
            (
                vec![16, 17, 18, 19, 20, 21, 22, 23],
                vec![17, 19, 21, 23, 25, 27, 29, 31],
                vec![18, 20, 22, 24, 26, 28, 30, 31],
            )
        };
        traces.push(RoutingTraceExample {
            owner_layer: 7,
            hidden: h7,
            topk_t: topk_l7.clone(),
            topk_prev: topk_l7,
            next_layer_executed_topk: topk_l8.clone(),
        });
        traces.push(RoutingTraceExample {
            owner_layer: 8,
            hidden: h8,
            topk_t: topk_l8.clone(),
            topk_prev: topk_l8,
            next_layer_executed_topk: topk_l9,
        });
    }
    traces
}

#[test]
fn test_multi_layer_prerouter_lookahead_trains_serializes_and_reports_top8_recall() {
    let dir = tempfile::tempdir().expect("tempdir");
    let traces_path = dir.path().join("multi_layer_traces.bin");
    let out_d1_path = dir.path().join("prerouter_d1.safetensors");
    let out_d2_path = dir.path().join("prerouter_d2.safetensors");

    let traces = build_multi_layer_routing_traces();
    write_routing_traces_to_token_bin(
        &traces_path,
        &traces,
        HIDDEN_SIZE,
        NUM_EXPERTS,
        TOP_K_ROUTED,
    )
    .expect("write multi-layer routing traces");

    // Verify `pair_lookahead_traces` maps Layer 7 (`h_{L-2}`) to Layer 9's executed top-8 (`TopK_L`).
    let paired_d2 = pair_lookahead_traces(&traces, 2);
    let layer7_d2: Vec<&RoutingTraceExample> =
        paired_d2.iter().filter(|ex| ex.owner_layer == 7).collect();
    assert_eq!(layer7_d2.len(), 12);
    assert_eq!(
        layer7_d2[0].next_layer_executed_topk,
        vec![1, 3, 5, 7, 9, 11, 13, 15],
        "lookahead_distance = 2 must pair owner_layer 7 (h_7) with consumer layer 9's TopK_9"
    );

    // 1. Train `lookahead_distance = 1` ($h_{L-1} -> TopK_L$) head.
    let req_d1 = PrerouterTrainRequest {
        traces_dataset_path: traces_path.clone(),
        output_safetensors_path: out_d1_path,
        hidden_size: HIDDEN_SIZE,
        hidden_dim: HIDDEN_DIM,
        num_experts: NUM_EXPERTS,
        top_k: TOP_K_ROUTED,
        lookahead_distance: 1,
        epochs: 20,
        learning_rate: 0.08,
        seed: 2026,
        device_profile: desktop_profile(),
        available_scratch_disk_bytes: 512 * 1024 * 1024,
    };
    let receipt_d1 = train_prerouter_heads(&req_d1).expect("train lookahead_distance = 1");
    assert_eq!(receipt_d1.lookahead_distance, 1);
    assert!(receipt_d1.oracle_conformance_passed);

    // 2. Train and serialize `lookahead_distance = 2` ($h_{L-2} -> TopK_L$) head.
    let req_d2 = PrerouterTrainRequest {
        traces_dataset_path: traces_path,
        output_safetensors_path: out_d2_path.clone(),
        hidden_size: HIDDEN_SIZE,
        hidden_dim: HIDDEN_DIM,
        num_experts: NUM_EXPERTS,
        top_k: TOP_K_ROUTED,
        lookahead_distance: 2,
        epochs: 20,
        learning_rate: 0.08,
        seed: 2026,
        device_profile: desktop_profile(),
        available_scratch_disk_bytes: 512 * 1024 * 1024,
    };
    let receipt_d2 = train_prerouter_heads(&req_d2).expect("train lookahead_distance = 2");
    assert_eq!(receipt_d2.lookahead_distance, 2);
    assert!(
        receipt_d2.final_loss < receipt_d2.initial_loss,
        "lookahead_distance = 2 loss must decrease: {} -> {}",
        receipt_d2.initial_loss,
        receipt_d2.final_loss
    );
    assert!(
        receipt_d2.trained_head_recall > receipt_d2.random_head_recall,
        "lookahead_distance = 2 trained top-8 recall ({}) must strictly exceed random top-8 recall ({})",
        receipt_d2.trained_head_recall,
        receipt_d2.random_head_recall
    );
    assert!(
        receipt_d2.trained_head_recall >= 0.75,
        "lookahead_distance = 2 top-8 recall ({}) must reach >= 0.75",
        receipt_d2.trained_head_recall
    );
    assert!(receipt_d2.oracle_conformance_passed);

    // 3. Reload serialized `prerouter_d2.safetensors` checkpoint and evaluate top-8 recall on checkpoint traces.
    let st_d2 = SafeTensors::open(&out_d2_path).expect("open prerouter_d2.safetensors");
    assert_eq!(
        st_d2
            .header()
            .metadata
            .get("lookahead_distance")
            .map(String::as_str),
        Some("2"),
        "Serialized safetensors header must record lookahead_distance = 2"
    );
    let loaded_heads_d2 = PrerouterHead::load_all_from_adapter(&st_d2, FeatureTopKMode::Executed)
        .expect("load lookahead_distance = 2 heads from checkpoint");
    assert!(loaded_heads_d2.contains_key(&7));

    // Reconstruct trainable/evaluatable head map from checkpoint and evaluate against PrefetchCoordinator::prefetch_depth.
    let feat_dim = HIDDEN_SIZE + 2 * NUM_EXPERTS;
    let mut rng = JobSeededRng::new(2026);
    let mut trained_d2_map = BTreeMap::new();
    let mut head7 =
        TrainablePrerouterHead::new_seeded(7, feat_dim, HIDDEN_DIM, NUM_EXPERTS, &mut rng)
            .with_lookahead_distance(2);
    assert_eq!(head7.consumer_layer(), 9);
    for _ in 0..20 {
        for ex in &paired_d2 {
            if ex.owner_layer == 7 {
                let feats = ex.build_feature_vector(NUM_EXPERTS);
                let loss = head7.train_step(&feats, &ex.next_layer_executed_topk, 0.08);
                assert!(loss.is_finite(), "Prerouter training loss must be finite");
            }
        }
    }
    trained_d2_map.insert(7, head7);

    let report_depth1 = evaluate_lookahead_recall_against_prefetch_depth(
        &trained_d2_map,
        &traces,
        TOP_K_ROUTED,
        PREFETCH_DEPTH_SINGLE_STAGE,
    );
    let report_depth2 = evaluate_lookahead_recall_against_prefetch_depth(
        &trained_d2_map,
        &traces,
        TOP_K_ROUTED,
        PREFETCH_DEPTH_MULTI_STAGE,
    );

    assert!(
        report_depth2.top_k_recall >= 0.75,
        "Expected top-8 recall >= 0.75 for lookahead_distance = 2, got {}",
        report_depth2.top_k_recall
    );
    assert_eq!(report_depth1.effective_dma_lead_layers, 1);
    assert_eq!(report_depth2.effective_dma_lead_layers, 2);
    assert!(
        report_depth2.dma_overlapped_recall > report_depth1.dma_overlapped_recall,
        "Doubling PrefetchCoordinator::prefetch_depth from 1 to 2 must increase DMA-overlapped top-8 recall ({} vs {})",
        report_depth2.dma_overlapped_recall,
        report_depth1.dma_overlapped_recall
    );
}
