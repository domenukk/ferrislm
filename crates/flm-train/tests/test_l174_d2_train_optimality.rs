// verification-level: V5
//! Acceptance tests for `Track L174.D.2` Part A (`crates/flm-train` optimality & correctness):
//! 1. [`Tape::plan_backward_traversal`] classifies unsegmented nodes across segmentless graphs,
//!    pre-segment ops, inter-segment gap ops, and post-layer head ops.
//! 2. [`chunked_cross_entropy_forward_backward`] and [`unchunked_cross_entropy_reference`] reject
//!    out-of-bounds and unmasked negative labels loudly with [`ERR_INVALID_CHUNKED_CE_ARGS`].
//! 3. [`TinyCpuTrainer::forward_hidden_states`] with hoisted multi-layer scratch and single-pass
//!    causal peer mixing matches a two-pass reference and isolates packed segments deterministically.
#![cfg(test)]

use flm_common::LayerIdx;
use flm_model::ArenaPolicy;
use flm_ops::kernels::{
    elementwise::{add_cpu, swiglu_cpu},
    norm::rmsnorm_cpu,
    rope::{
        ROPE_THETA, ROTARY_DIM, RopeLayout, compute_inv_freq_standard, rope_cpu_with_freqs,
        rope_interleaved_cpu,
    },
};
use flm_train::{
    ChunkedCrossEntropyConfig, DEFAULT_TINY_RMS_EPS, ERR_INVALID_CHUNKED_CE_ARGS, LmHeadProjection,
    Op, PackedSftBatch, SFT_IGNORE_INDEX, SavedTensors, SequenceMaskPlan, Tape, TinyCpuTrainer,
    TinyTrainConfig, chunked_cross_entropy_forward_backward, unchunked_cross_entropy_reference,
};

const RETAINED_ARENA_BYTES_CAP: u64 = 1024 * 1024;
const DEFAULT_HIDDEN_SIZE: usize = 32;
const DEFAULT_INTERMEDIATE_SIZE: usize = 64;
const DEFAULT_VOCAB_SIZE: usize = 24;
const DEFAULT_LORA_RANK: usize = 4;
const DEFAULT_LORA_SCALE: f32 = 2.0;
const CAUSAL_MIX_SCALE_REF: f32 = 0.125;
const FORWARD_PARITY_TOL: f32 = 1e-6;
const TRAINER_SEED: u64 = 0x174D_2001;

fn build_retained_tape(num_layers: usize, seq_len: usize, h: usize, min_layer: LayerIdx) -> Tape {
    let saved = SavedTensors::from_policy(ArenaPolicy::TrainingRetained {
        num_layers: num_layers.max(1),
        seq_len,
        micro_batch_size: 1,
        hidden_size: h,
        retained_bytes_cap: RETAINED_ARENA_BYTES_CAP,
    })
    .expect("allocate retained SavedTensors");
    Tape::new(saved, min_layer)
}

fn record_norm(tape: &mut Tape, layer: usize) {
    let op = Op::RmsNorm {
        layer_idx: LayerIdx::new(layer),
        eps: DEFAULT_TINY_RMS_EPS,
    };
    tape.record_op(op, Vec::new());
}

fn record_emb_and_ce(tape: &mut Tape, is_ce: bool) {
    let op = if is_ce {
        Op::ChunkedCrossEntropy {
            vocab_size: DEFAULT_VOCAB_SIZE,
            ignore_index: None,
        }
    } else {
        Op::Embedding {
            vocab_size: DEFAULT_VOCAB_SIZE,
            hidden_size: DEFAULT_HIDDEN_SIZE,
        }
    };
    tape.record_op(op, Vec::new());
}

#[test]
fn test_plan_backward_traversal_segmentless_includes_node_zero() {
    let mut tape = build_retained_tape(1, 4, DEFAULT_HIDDEN_SIZE, LayerIdx::new(0));
    record_emb_and_ce(&mut tape, false);
    record_norm(&mut tape, 0);
    record_emb_and_ce(&mut tape, true);

    assert_eq!(tape.segments().len(), 0);
    let report = tape.plan_backward_traversal();
    assert_eq!(report.total_segments, 0);
    assert_eq!(report.executed_segments, 0);
    assert_eq!(report.executed_node_count, 3);
}

#[test]
fn test_plan_backward_traversal_pre_segment_and_inter_segment_truncation() {
    let num_layers = 4_usize;
    let boundary = vec![0.25_f32; 2 * DEFAULT_HIDDEN_SIZE];
    let mut tape = build_retained_tape(num_layers, 2, DEFAULT_HIDDEN_SIZE, LayerIdx::new(2));

    record_emb_and_ce(&mut tape, false);
    record_norm(&mut tape, 0);

    for layer in 0..num_layers {
        let layer_idx = LayerIdx::new(layer);
        tape.begin_layer_segment(layer_idx, &boundary)
            .expect("begin_layer_segment");
        record_norm(&mut tape, layer);
        tape.record_op(Op::ResidualAdd { layer_idx }, Vec::new());
        tape.end_layer_segment();
        if layer == 0 {
            tape.record_op(Op::ResidualAdd { layer_idx }, Vec::new());
        }
    }

    record_norm(&mut tape, num_layers);
    record_emb_and_ce(&mut tape, true);

    let truncated = tape.plan_backward_traversal();
    assert_eq!(truncated.total_segments, 4);
    assert_eq!(truncated.executed_segments, 2);
    assert_eq!(truncated.truncated_segments_skipped, 2);
    assert_eq!(
        truncated.recomputed_layers,
        vec![LayerIdx::new(3), LayerIdx::new(2)]
    );
    assert_eq!(truncated.executed_node_count, 6);

    tape.set_lowest_trainable_layer(LayerIdx::new(1));
    assert_eq!(tape.plan_backward_traversal().executed_node_count, 9);

    tape.set_lowest_trainable_layer(LayerIdx::new(0));
    let full = tape.plan_backward_traversal();
    assert_eq!(full.executed_segments, 4);
    assert_eq!(full.truncated_segments_skipped, 0);
    assert_eq!(full.executed_node_count, 13);
}

#[test]
fn test_cross_entropy_rejects_oob_labels_and_matches_valid_bit_identically() {
    let (vocab_size, hidden_size, seq_len) = (DEFAULT_VOCAB_SIZE, 16_usize, 6_usize);
    let hidden_states: Vec<f32> = (0_u16..)
        .take(seq_len * hidden_size)
        .map(|idx| (f32::from(idx) * 0.071 - 0.5).sin() * 0.4)
        .collect();
    let dense_weights: Vec<f32> = (0_u16..)
        .take(vocab_size * hidden_size)
        .map(|idx| (f32::from(idx) * 0.037 + 0.2).cos() * 0.3)
        .collect();
    let lm_head = LmHeadProjection::DenseF32 {
        weights: &dense_weights,
        vocab_size,
        hidden_size,
        accumulate_weight_grad: true,
    };
    let ce_cfg = ChunkedCrossEntropyConfig {
        chunk_size: 2,
        ignore_index: SFT_IGNORE_INDEX,
        label_smoothing: 0.05,
    };

    let vocab_i32 = i32::try_from(vocab_size).expect("vocab_size fits i32");
    let wrapped_oob_i32 = i32::try_from(vocab_size * 3 + 1).expect("wrapped oob fits i32");
    for bad_labels in [
        vec![SFT_IGNORE_INDEX, 0, vocab_i32, 3, SFT_IGNORE_INDEX, 5],
        vec![SFT_IGNORE_INDEX, 1, wrapped_oob_i32, 4, 2, 6],
        vec![SFT_IGNORE_INDEX, -1, 2, 4, 3, 5],
    ] {
        let err_c =
            chunked_cross_entropy_forward_backward(&hidden_states, &lm_head, &bad_labels, ce_cfg)
                .expect_err("chunked CE must reject out-of-bounds or invalid negative label");
        assert_eq!(err_c, ERR_INVALID_CHUNKED_CE_ARGS);
        let err_u = unchunked_cross_entropy_reference(
            &hidden_states,
            &lm_head,
            &bad_labels,
            SFT_IGNORE_INDEX,
            ce_cfg.label_smoothing,
        )
        .expect_err("unchunked CE must reject out-of-bounds or invalid negative label");
        assert_eq!(err_u, ERR_INVALID_CHUNKED_CE_ARGS);
    }

    let valid_labels = vec![SFT_IGNORE_INDEX, 0, 7, vocab_i32 - 1, SFT_IGNORE_INDEX, 13];
    let full_cfg = ChunkedCrossEntropyConfig {
        chunk_size: seq_len,
        ..ce_cfg
    };
    let chunked =
        chunked_cross_entropy_forward_backward(&hidden_states, &lm_head, &valid_labels, full_cfg)
            .expect("valid chunked CE");
    let unchunked = unchunked_cross_entropy_reference(
        &hidden_states,
        &lm_head,
        &valid_labels,
        SFT_IGNORE_INDEX,
        ce_cfg.label_smoothing,
    )
    .expect("valid unchunked CE");

    assert_eq!(chunked.active_tokens, 4);
    assert_eq!(chunked.loss.to_bits(), unchunked.loss.to_bits());
    for (&dh_c, &dh_u) in chunked.d_hidden.iter().zip(&unchunked.d_hidden) {
        assert_eq!(dh_c.to_bits(), dh_u.to_bits());
    }
    let dw_c = chunked.d_lm_head.as_ref().expect("d_lm_head chunked");
    let dw_u = unchunked.d_lm_head.as_ref().expect("d_lm_head unchunked");
    for (&c, &u) in dw_c.iter().zip(dw_u) {
        assert_eq!(c.to_bits(), u.to_bits());
    }
}

fn apply_rope_ref(vec: &mut [f32], pos: usize) {
    let rot_dim = ROTARY_DIM.min(vec.len()) & !1;
    if rot_dim == 0 {
        return;
    }
    let slice = &mut vec[..rot_dim];
    if rot_dim == ROTARY_DIM {
        rope_interleaved_cpu(slice, 1, 1, rot_dim, pos);
    } else {
        let f = compute_inv_freq_standard(rot_dim, ROPE_THETA);
        rope_cpu_with_freqs(slice, 1, 1, rot_dim, pos, RopeLayout::Interleaved, Some(&f));
    }
}

fn reference_forward_hidden_states_two_pass(
    tr: &TinyCpuTrainer,
    tokens: &[u32],
    mask_plan: &SequenceMaskPlan,
) -> Vec<f32> {
    let c = &tr.config;
    let (seq_len, h, inter, v, eps) = (
        tokens.len(),
        c.hidden_size,
        c.intermediate_size,
        c.vocab_size,
        c.rms_norm_eps,
    );
    let mut cur_h = vec![0.0_f32; seq_len * h];
    for (dst, &tok) in cur_h.chunks_exact_mut(h).zip(tokens) {
        let id = (tok as usize) % v;
        dst.copy_from_slice(&tr.embeddings[id * h..(id + 1) * h]);
    }
    for layer in &tr.layers {
        let (attn_lora, down_lora) = (
            &tr.adapters[layer.attn_lora_idx],
            &tr.adapters[layer.down_lora_idx],
        );
        let mut per_pos_attn = vec![0.0_f32; seq_len * h];
        for (t, &pos_id) in mask_plan.position_ids.iter().enumerate() {
            let mut x_norm1 = vec![0.0_f32; h];
            rmsnorm_cpu(
                &cur_h[t * h..(t + 1) * h],
                &layer.input_layernorm,
                eps,
                &mut x_norm1,
            );
            let attn_slice = &mut per_pos_attn[t * h..(t + 1) * h];
            layer.attn_proj.forward_token(&x_norm1, attn_slice);
            attn_lora.forward_add_token(&x_norm1, attn_slice);
            apply_rope_ref(attn_slice, pos_id as usize);
        }
        let mut next_h = vec![0.0_f32; seq_len * h];
        for t in 0..seq_len {
            let mut mixed = per_pos_attn[t * h..(t + 1) * h].to_vec();
            let peers: Vec<usize> = (0..t).filter(|&k| mask_plan.can_attend(t, k)).collect();
            if !peers.is_empty() {
                let w = CAUSAL_MIX_SCALE_REF / f32::from(u16::try_from(peers.len()).expect("u16"));
                for k in peers {
                    for (m_d, &p_d) in mixed.iter_mut().zip(&per_pos_attn[k * h..(k + 1) * h]) {
                        *m_d += w * p_d;
                    }
                }
            }
            let (mut h_mid, mut x_norm2, mut mlp_out) = (vec![0.0; h], vec![0.0; h], vec![0.0; h]);
            let (mut gate, mut up, mut swiglu) =
                (vec![0.0; inter], vec![0.0; inter], vec![0.0; inter]);
            add_cpu(&cur_h[t * h..(t + 1) * h], &mixed, &mut h_mid);
            rmsnorm_cpu(&h_mid, &layer.post_attention_layernorm, eps, &mut x_norm2);
            layer.gate_proj.forward_token(&x_norm2, &mut gate);
            layer.up_proj.forward_token(&x_norm2, &mut up);
            swiglu_cpu(&gate, &up, &mut swiglu);
            layer.down_proj.forward_token(&swiglu, &mut mlp_out);
            down_lora.forward_add_token(&swiglu, &mut mlp_out);
            add_cpu(&h_mid, &mlp_out, &mut next_h[t * h..(t + 1) * h]);
        }
        cur_h = next_h;
    }
    let mut final_hidden = vec![0.0_f32; seq_len * h];
    for (src, dst) in cur_h.chunks_exact(h).zip(final_hidden.chunks_exact_mut(h)) {
        rmsnorm_cpu(src, &tr.final_norm, eps, dst);
    }
    final_hidden
}

#[test]
fn test_forward_hidden_states_hoisted_scratch_multi_layer_parity_and_determinism() {
    let cfg = TinyTrainConfig::new(
        4,
        DEFAULT_HIDDEN_SIZE,
        DEFAULT_INTERMEDIATE_SIZE,
        DEFAULT_VOCAB_SIZE,
        DEFAULT_LORA_RANK,
        DEFAULT_LORA_SCALE,
    );
    let trainer = TinyCpuTrainer::new_seeded(cfg, TRAINER_SEED);
    let batch = PackedSftBatch {
        input_ids: vec![2, 5, 9, 14, 3, 8, 11, 17],
        labels: vec![SFT_IGNORE_INDEX, 5, 9, 14, SFT_IGNORE_INDEX, 8, 11, 17],
        position_ids: vec![0, 1, 2, 3, 0, 1, 2, 3],
        sequence_ids: vec![0, 0, 0, 0, 1, 1, 1, 1],
        valid_tokens: 7,
        supervised_tokens: 6,
    };
    let mask_plan = SequenceMaskPlan::from_packed_batch(&batch).expect("packed mask plan");
    let mut tape = build_retained_tape(
        cfg.num_layers,
        batch.input_ids.len(),
        cfg.hidden_size,
        LayerIdx::new(1),
    );

    let h1 = trainer
        .forward_hidden_states(&mut tape, &batch.input_ids, &mask_plan)
        .expect("forward_hidden_states step 1");
    let h2 = trainer
        .forward_hidden_states(&mut tape, &batch.input_ids, &mask_plan)
        .expect("forward_hidden_states step 2");
    assert_eq!(h1, h2);

    let expected = reference_forward_hidden_states_two_pass(&trainer, &batch.input_ids, &mask_plan);
    for (idx, (&actual, &ref_val)) in h1.iter().zip(&expected).enumerate() {
        assert!(
            (actual - ref_val).abs() < FORWARD_PARITY_TOL,
            "multi-layer forward_hidden_states mismatch at {idx}: actual={actual} vs ref={ref_val}"
        );
    }
    let report = tape.plan_backward_traversal();
    assert_eq!(
        (
            report.total_segments,
            report.executed_segments,
            report.truncated_segments_skipped,
            report.executed_node_count
        ),
        (4, 3, 1, 33)
    );
}
