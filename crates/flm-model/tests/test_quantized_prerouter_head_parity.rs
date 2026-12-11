// verification-level: V5
//! Acceptance test for `L103.E.1`: `4-Bit` `QuantizedPrerouterHead` (`38.8 MB -> 10.9 MB`)
//! and Zero-Readback GPU `topk_cur` Feature Packing (`assemble_prerouter_input_on_gpu`).
#![cfg(test)]

use std::collections::BTreeSet;

use flm_common::{Error, Result};
use flm_model::{
    constants::{NUM_EXPERTS, PREROUTER_FEAT_DIM, PREROUTER_HIDDEN_DIM},
    modules::{
        linear::Linear,
        prerouter::{
            FeatureTopKMode, NUM_PREROUTER_HEADS_EDGE0_8B, PREROUTER_QUANT_GROUP_SIZE,
            PrerouterHead, PrerouterInputBuffer, QuantizedPrerouterHead,
            assemble_prerouter_input_on_gpu,
        },
    },
};

fn build_deterministic_edge0_head(owner_layer: usize) -> Result<PrerouterHead> {
    let feat_dim = PREROUTER_FEAT_DIM;
    let hidden_dim = PREROUTER_HIDDEN_DIM;
    let num_experts = NUM_EXPERTS;

    let mut w_init = vec![0.0_f32; num_experts * feat_dim];
    for (idx, slot) in w_init.iter_mut().enumerate() {
        let code = u16::try_from((idx * 13 + owner_layer * 7) % 101)
            .map_err(|e| Error::InvalidShape(e.to_string()))?;
        *slot = (f32::from(code) - 50.0_f32) * 0.012_f32;
    }

    let mut w_fc1 = vec![0.0_f32; hidden_dim * feat_dim];
    for (idx, slot) in w_fc1.iter_mut().enumerate() {
        let code = u16::try_from((idx * 17 + owner_layer * 11) % 97)
            .map_err(|e| Error::InvalidShape(e.to_string()))?;
        *slot = (f32::from(code) - 48.0_f32) * 0.003_f32;
    }

    let mut w_fc2 = vec![0.0_f32; num_experts * hidden_dim];
    for (idx, slot) in w_fc2.iter_mut().enumerate() {
        let code = u16::try_from((idx * 19 + owner_layer * 5) % 89)
            .map_err(|e| Error::InvalidShape(e.to_string()))?;
        *slot = (f32::from(code) - 44.0_f32) * 0.005_f32;
    }

    let linear_init = Linear::new(feat_dim, num_experts, w_init, None);
    let fc1 = Linear::new(feat_dim, hidden_dim, w_fc1, None);
    let fc2 = Linear::new(hidden_dim, num_experts, w_fc2, None);

    Ok(PrerouterHead::new(
        owner_layer,
        linear_init,
        fc1,
        fc2,
        FeatureTopKMode::Executed,
    ))
}

#[test]
fn test_quantized_prerouter_head_parity_and_gpu_topk_pack() -> Result<()> {
    let head_bf16 = build_deterministic_edge0_head(7)?;
    let q_head = QuantizedPrerouterHead::from_head(&head_bf16)?;

    assert_eq!(q_head.linear_init.group_size, PREROUTER_QUANT_GROUP_SIZE);
    assert_eq!(q_head.fc1.group_size, PREROUTER_QUANT_GROUP_SIZE);
    assert_eq!(q_head.fc2.group_size, PREROUTER_QUANT_GROUP_SIZE);

    assert_eq!(
        q_head.bf16_baseline_bytes() * NUM_PREROUTER_HEADS_EDGE0_8B,
        38_797_312
    );
    assert_eq!(q_head.byte_footprint(), 680_960);
    assert_eq!(q_head.total_16_heads_bytes(), 10_895_360);
    assert!(q_head.total_16_heads_bytes() <= 10_900_000);
    assert!(q_head.reclaimed_16_heads_bytes_vs_bf16() >= 27_800_000);
    assert_eq!(q_head.reclaimed_expert_slots_16_heads(), 21);

    let hidden_size = 1536;
    let mut h_in = vec![0.0_f32; hidden_size];
    for (d, slot) in h_in.iter_mut().enumerate() {
        let code =
            u16::try_from((d * 23 + 9) % 61).map_err(|e| Error::InvalidShape(e.to_string()))?;
        *slot = (f32::from(code) - 30.0_f32) * 0.02_f32;
    }

    let mut gpu_input_buf = PrerouterInputBuffer::new(hidden_size, NUM_EXPERTS);
    let topk_cur = [3_u32, 14, 27, 41, 58, 72, 99, 115];
    let topk_prev = [1_u32, 14, 33, 49, 64, 80, 102, 120];
    assemble_prerouter_input_on_gpu(&h_in, &topk_cur, &topk_prev, &mut gpu_input_buf)?;
    assert_eq!(gpu_input_buf.cpu_topk_readbacks(), 0);

    let mut ref_logits = vec![0.0_f32; NUM_EXPERTS];
    head_bf16.forward(gpu_input_buf.as_slice(), &mut ref_logits);
    let q4_logits = q_head.forward(gpu_input_buf.as_slice());

    let mut ref_ranked: Vec<usize> = (0..NUM_EXPERTS).collect();
    ref_ranked.sort_by(|&a, &b| ref_logits[b].total_cmp(&ref_logits[a]));
    let mut q4_ranked: Vec<usize> = (0..NUM_EXPERTS).collect();
    q4_ranked.sort_by(|&a, &b| q4_logits[b].total_cmp(&q4_logits[a]));

    let ref_top8: BTreeSet<usize> = ref_ranked.into_iter().take(8).collect();
    let q4_top8: BTreeSet<usize> = q4_ranked.into_iter().take(8).collect();
    let overlap = ref_top8.intersection(&q4_top8).count();
    assert!(overlap >= 7, "top-8 overlap {overlap}/8 below 7/8");

    let q_via_method = head_bf16.to_quantized()?;
    assert_eq!(q_via_method.byte_footprint(), q_head.byte_footprint());

    let ctx = gpu_compute::vulkan::Context::new()
        .map_err(|e| Error::Compute(format!("Vulkan Context::new: {e}")))?;
    let mut map = std::collections::HashMap::new();
    map.insert(7, head_bf16);
    let batched = flm_model::modules::prerouter::BatchedPrerouter::from_heads_map(&map);
    let uploaded_q4 =
        flm_model::modules::prerouter::DeviceBatchedPrerouter::upload_q4(&ctx, &batched)?;
    assert!(uploaded_q4.is_q4());
    assert_eq!(uploaded_q4.total_weight_bytes(), 680_960);
    Ok(())
}
