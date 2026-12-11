// verification-level: V5
//! Integration tests for `L74.E.1`: In-Tree Prerouter Head Trainer (`flm train-head`, `docs/design/training_and_quant.md` §5.1).
//!
//! Verifies that:
//! 1. Routing traces (`hidden || one_hot(topk_t) || one_hot(topk_{t-1})` + next-layer executed top-k)
//!    round-trip through `TokenBinDataset`.
//! 2. `train_prerouter_heads` fits `linear_init + fc2(gelu_erf(fc1(feats)))` with multi-label BCE
//!    through the `flm-train` tape so the trained head beats a random head on held-out top-k recall.
//! 3. The exported `prerouter.safetensors` loads cleanly through `PrerouterHead::load_all_from_adapter`
//!    and `BatchedPrerouter::from_heads_map` and passes the oracle conformance check.
#![cfg(test)]

use flm_common::policy::{
    ComputeProfile, DeviceLimits, DeviceProfile, MemoryArchitecture, MemoryPressure, MemoryProfile,
    StorageProfile, ThermalProfile,
};
use flm_model::modules::prerouter::{BatchedPrerouter, FeatureTopKMode, PrerouterHead};
use flm_safetensors::SafeTensors;
use flm_train::{
    PrerouterTrainRequest, RoutingTraceExample, read_routing_traces_from_token_bin,
    train_prerouter_heads, write_routing_traces_to_token_bin,
};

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

#[test]
fn test_prerouter_trainer_beats_random_head_on_held_out_recall_and_passes_oracle_conformance() {
    let dir = tempfile::tempdir().expect("tempdir");
    let traces_path = dir.path().join("routing_traces.bin");
    let out_safetensors = dir.path().join("prerouter.safetensors");

    let hidden_size = 64_usize;
    let hidden_dim = 32_usize;
    let num_experts = 16_usize;
    let top_k = 4_usize;

    let mut traces = Vec::new();
    for owner_layer in [7_usize, 8_usize] {
        for sample_idx in 0..8_usize {
            let pattern_a = sample_idx % 2 == 0;
            let mut hidden = vec![0.0_f32; hidden_size];
            for (i, slot) in hidden.iter_mut().enumerate() {
                *slot = if pattern_a {
                    if i * 2 < hidden_size { 0.85 } else { -0.45 }
                } else if i * 2 < hidden_size {
                    -0.75
                } else {
                    0.90
                };
            }
            let (topk_t, topk_prev, next_topk) = if pattern_a {
                (vec![0, 1, 2, 3], vec![1, 2, 3, 4], vec![2, 5, 8, 11])
            } else {
                (vec![8, 9, 10, 11], vec![9, 10, 11, 12], vec![1, 4, 7, 14])
            };
            traces.push(RoutingTraceExample {
                owner_layer,
                hidden,
                topk_t,
                topk_prev,
                next_layer_executed_topk: next_topk,
            });
        }
    }

    write_routing_traces_to_token_bin(&traces_path, &traces, hidden_size, num_experts, top_k)
        .expect("write routing traces to TokenBinDataset");
    let decoded = read_routing_traces_from_token_bin(&traces_path)
        .expect("read routing traces from TokenBinDataset");
    assert_eq!(decoded.len(), traces.len());

    let req = PrerouterTrainRequest {
        traces_dataset_path: traces_path,
        output_safetensors_path: out_safetensors.clone(),
        hidden_size,
        hidden_dim,
        num_experts,
        top_k,
        lookahead_distance: 1,
        epochs: 16,
        learning_rate: 0.08,
        seed: 1337,
        device_profile: desktop_profile(),
        available_scratch_disk_bytes: 512 * 1024 * 1024,
    };

    let receipt = train_prerouter_heads(&req).expect("train_prerouter_heads must succeed");
    assert!(
        receipt.final_loss < receipt.initial_loss,
        "multi-label BCE loss must decrease: initial={}, final={}",
        receipt.initial_loss,
        receipt.final_loss
    );
    assert!(
        receipt.trained_head_recall > receipt.random_head_recall,
        "trained head recall ({}) must strictly beat random head recall ({})",
        receipt.trained_head_recall,
        receipt.random_head_recall
    );
    assert!(
        receipt.trained_head_recall >= 0.75,
        "trained head recall ({}) must reach >= 0.75 on tiny fixture traces",
        receipt.trained_head_recall
    );
    assert!(receipt.oracle_conformance_passed);

    // Verify loader + BatchedPrerouter oracle conformance
    let st = SafeTensors::open(&out_safetensors).expect("open exported prerouter.safetensors");
    let heads_map = PrerouterHead::load_all_from_adapter(&st, FeatureTopKMode::Executed)
        .expect("PrerouterHead::load_all_from_adapter");
    assert_eq!(heads_map.len(), 2);
    assert!(heads_map.contains_key(&7));
    assert!(heads_map.contains_key(&8));

    let batched = BatchedPrerouter::from_heads_map(&heads_map);
    assert_eq!(batched.owner_layers, vec![7, 8]);
    assert_eq!(batched.feat_dim, hidden_size + 2 * num_experts);
    assert_eq!(batched.hidden_dim, hidden_dim);
    assert_eq!(batched.num_experts, num_experts);
}
