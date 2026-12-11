// verification-level: V5
//! Integration tests for `L103.E.1`: `4-bit` `QuantizedPrerouterHead` and GPU `topk_cur` feature pack.
//!
//! Verifies `38.8 MB -> 10.9 MB` (`681 KB/head`, reclaiming `>= 27.8 MB` = `21` expert slots) and
//! `prerouter_topk_pack.tmpl.wgsl` + `assemble_prerouter_input_on_gpu` with `0` CPU readbacks.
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
    let feat_dim = PREROUTER_FEAT_DIM; // 1792
    let hidden_dim = PREROUTER_HIDDEN_DIM; // 512
    let num_experts = NUM_EXPERTS; // 128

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
fn test_quantized_prerouter_head_footprint_and_top8_parity() -> Result<()> {
    let head_bf16 = build_deterministic_edge0_head(7)?;
    let q_head = QuantizedPrerouterHead::from_head(&head_bf16)?;

    // 1. Verify group_size == 64 and memory reduction from 38.8 MB (38,797,312 B) to <= 10.9 MB (10,895,360 B),
    //    680,960 B (~681 KB/head), reclaiming >= 27.8 MB (27,901,952 B = 21 expert slots).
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

    // 2. Verify top-8 prediction overlap and cosine similarity between unquantized and 4-bit quantized head.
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

    let mut ref_logits = vec![0.0_f32; NUM_EXPERTS];
    head_bf16.forward(gpu_input_buf.as_slice(), &mut ref_logits);
    let q4_logits = q_head.forward(gpu_input_buf.as_slice());

    let mut dot = 0.0_f32;
    let mut norm_ref = 0.0_f32;
    let mut norm_q4 = 0.0_f32;
    for (&a, &b) in ref_logits.iter().zip(q4_logits.iter()) {
        dot += a * b;
        norm_ref += a * a;
        norm_q4 += b * b;
    }
    let cos_sim = dot / (norm_ref.sqrt() * norm_q4.sqrt());
    assert!(
        cos_sim >= 0.99_f32,
        "QuantizedPrerouterHead cosine similarity {cos_sim} < 0.99"
    );

    let mut indexed_ref: Vec<(usize, f32)> = ref_logits.iter().copied().enumerate().collect();
    indexed_ref.sort_by(|(ia, va), (ib, vb)| {
        vb.partial_cmp(va)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| ia.cmp(ib))
    });
    let top8_ref: BTreeSet<usize> = indexed_ref.into_iter().take(8).map(|(i, _)| i).collect();
    let top8_q4: BTreeSet<usize> = q_head
        .predict_top_k(gpu_input_buf.as_slice(), 8)
        .into_iter()
        .collect();
    let overlap = top8_ref.intersection(&top8_q4).count();
    assert!(
        overlap >= 7,
        "top-8 expert overlap {overlap}/8 < 7/8 (ref={top8_ref:?}, q4={top8_q4:?})"
    );

    Ok(())
}

#[test]
fn test_gpu_topk_pack_zero_cpu_readbacks_and_exact_one_hot_slices() -> Result<()> {
    // The `prerouter_topk_pack` kernel is compiled on a real device in `crates/flm-ops/tests/test_l103_gpu_kernels_compile.rs`.
    let hidden_size = 1536;
    let num_experts = 128;
    let h_layer = vec![0.25_f32; hidden_size];
    let topk_cur = [0_u32, 7, 19, 31, 63, 77, 104, 127];
    let topk_prev = [2_u32, 11, 24, 39, 55, 88, 111, 126];

    let mut input_buf = PrerouterInputBuffer::new(hidden_size, num_experts);
    assemble_prerouter_input_on_gpu(&h_layer, &topk_cur, &topk_prev, &mut input_buf)?;

    // 1. Verify 0 CPU-side topk_cur readbacks occurred.
    assert_eq!(input_buf.cpu_topk_readbacks(), 0);

    // 2. Verify feature vector layout [h_L (1536) || one_hot(topk_cur, 128) || one_hot(topk_prev, 128)].
    let feats = input_buf.as_slice();
    assert_eq!(feats.len(), 1792);

    let cur_slice = feats
        .get(1536..1664)
        .ok_or_else(|| Error::InvalidShape("missing topk_cur slice".to_owned()))?;
    let prev_slice = feats
        .get(1664..1792)
        .ok_or_else(|| Error::InvalidShape("missing topk_prev slice".to_owned()))?;

    let cur_l1_sum: f32 = cur_slice.iter().sum();
    let prev_l1_sum: f32 = prev_slice.iter().sum();
    assert!((cur_l1_sum - 8.0_f32).abs() < f32::EPSILON);
    assert!((prev_l1_sum - 8.0_f32).abs() < f32::EPSILON);

    for &idx in &topk_cur {
        let i = usize::try_from(idx).map_err(|e| Error::InvalidShape(e.to_string()))?;
        let val = cur_slice
            .get(i)
            .copied()
            .ok_or_else(|| Error::InvalidShape("cur_slice index out of bounds".to_owned()))?;
        assert!((val - 1.0_f32).abs() < f32::EPSILON);
    }
    for &idx in &topk_prev {
        let i = usize::try_from(idx).map_err(|e| Error::InvalidShape(e.to_string()))?;
        let val = prev_slice
            .get(i)
            .copied()
            .ok_or_else(|| Error::InvalidShape("prev_slice index out of bounds".to_owned()))?;
        assert!((val - 1.0_f32).abs() < f32::EPSILON);
    }

    Ok(())
}
