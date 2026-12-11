// verification-level: V5
//! Acceptance tests for `forward_hidden_states`, `SequenceMaskPlan` packed sequences, and `chunked_cross_entropy` (`L74.C.5`, `docs/design/training_and_quant.md` §4.4).
#![cfg(test)]

use flm_common::LayerIdx;
use flm_model::ArenaPolicy;
use flm_train::{
    ChunkedCrossEntropyConfig, LmHeadProjection, Op, PackedSftBatch, SFT_IGNORE_INDEX,
    SavedTensors, SequenceMaskPlan, Tape, TinyCpuTrainer, TinyTrainConfig,
    chunked_cross_entropy_forward_backward, unchunked_cross_entropy_reference,
};

const LOSS_PARITY_TOL: f32 = 1e-6;
const GRAD_PARITY_TOL: f32 = 1e-6;

fn build_retained_tape(
    num_layers: usize,
    seq_len: usize,
    hidden_size: usize,
) -> Result<Tape, &'static str> {
    let policy = ArenaPolicy::TrainingRetained {
        num_layers,
        seq_len,
        micro_batch_size: 1,
        hidden_size,
        retained_bytes_cap: 1024 * 1024,
    };
    let saved = SavedTensors::from_policy(policy)?;
    Ok(Tape::new(saved, LayerIdx::new(0)))
}

#[test]
fn test_chunked_cross_entropy_bounds_live_buffer_and_matches_unchunked_reference() {
    let cfg = TinyTrainConfig::new(2, 64, 128, 24, 4, 2.0);
    let trainer = TinyCpuTrainer::new_seeded(cfg, 0x74C5_0001);
    let seq_len = 16_usize;
    let chunk_size = 3_usize;
    let vocab_size = cfg.vocab_size;
    let hidden_size = cfg.hidden_size;

    let seq_len_u32 = u32::try_from(seq_len).expect("seq_len fits u32");
    let vocab_size_u32 = u32::try_from(vocab_size).expect("vocab_size fits u32");
    let tokens: Vec<u32> = (0..seq_len_u32)
        .map(|i| (i * 5 + 3) % vocab_size_u32)
        .collect();
    let labels: Vec<i32> = vec![
        SFT_IGNORE_INDEX,
        SFT_IGNORE_INDEX,
        4,
        9,
        11,
        SFT_IGNORE_INDEX,
        2,
        15,
        7,
        19,
        SFT_IGNORE_INDEX,
        SFT_IGNORE_INDEX,
        6,
        12,
        3,
        21,
    ];

    let mask_plan = SequenceMaskPlan::single_sequence(seq_len).expect("single_sequence plan");
    let mut tape =
        build_retained_tape(cfg.num_layers, seq_len, hidden_size).expect("build retained tape");
    let hidden_states = trainer
        .forward_hidden_states(&mut tape, &tokens, &mask_plan)
        .expect("forward_hidden_states");
    assert_eq!(hidden_states.len(), seq_len * hidden_size);

    // 1. Frozen 4-bit lm_head (QLoRA)
    let lm_head_4bit = LmHeadProjection::Frozen4Bit(&trainer.lm_head);
    let chunked = chunked_cross_entropy_forward_backward(
        &hidden_states,
        &lm_head_4bit,
        &labels,
        ChunkedCrossEntropyConfig {
            chunk_size,
            ignore_index: SFT_IGNORE_INDEX,
            label_smoothing: 0.0,
        },
    )
    .expect("chunked_cross_entropy_forward_backward");
    let unchunked = unchunked_cross_entropy_reference(
        &hidden_states,
        &lm_head_4bit,
        &labels,
        SFT_IGNORE_INDEX,
        0.0,
    )
    .expect("unchunked_cross_entropy_reference");

    // Largest live logit buffer must be bounded by chunk_size * vocab_size (< seq_len * vocab_size)
    assert_eq!(chunked.peak_live_logit_elements, chunk_size * vocab_size);
    assert_eq!(unchunked.peak_live_logit_elements, seq_len * vocab_size);
    assert!(
        chunked.peak_live_logit_elements < unchunked.peak_live_logit_elements,
        "chunked live buffer {} must be strictly smaller than unchunked {}",
        chunked.peak_live_logit_elements,
        unchunked.peak_live_logit_elements
    );
    assert_eq!(chunked.active_tokens, 11);
    assert_eq!(chunked.active_tokens, unchunked.active_tokens);
    assert!(
        (chunked.loss - unchunked.loss).abs() < LOSS_PARITY_TOL,
        "chunked loss {} != unchunked loss {}",
        chunked.loss,
        unchunked.loss
    );
    for (i, (&g_chunk, &g_ref)) in chunked
        .d_hidden
        .iter()
        .zip(unchunked.d_hidden.iter())
        .enumerate()
    {
        assert!(
            (g_chunk - g_ref).abs() < GRAD_PARITY_TOL,
            "d_hidden[{i}] mismatch: chunked={g_chunk} vs unchunked={g_ref}"
        );
    }

    // Masked positions must have exact 0.0 gradient in d_hidden
    for pos in [0_usize, 1, 5, 10, 11] {
        let slice = &chunked.d_hidden[pos * hidden_size..(pos + 1) * hidden_size];
        assert!(
            slice.iter().all(|&v| v == 0.0),
            "masked position {pos} must have zero gradient"
        );
    }

    // 2. Dense f32 lm_head with label smoothing and d_lm_head accumulation
    let dense_weights: Vec<f32> = (0_u16..)
        .take(vocab_size * hidden_size)
        .map(|idx| (f32::from(idx) * 0.013).sin() * 0.25)
        .collect();
    let lm_head_dense = LmHeadProjection::DenseF32 {
        weights: &dense_weights,
        vocab_size,
        hidden_size,
        accumulate_weight_grad: true,
    };
    let chunked_dense = chunked_cross_entropy_forward_backward(
        &hidden_states,
        &lm_head_dense,
        &labels,
        ChunkedCrossEntropyConfig {
            chunk_size: 4,
            ignore_index: SFT_IGNORE_INDEX,
            label_smoothing: 0.1,
        },
    )
    .expect("chunked dense CE");
    let unchunked_dense = unchunked_cross_entropy_reference(
        &hidden_states,
        &lm_head_dense,
        &labels,
        SFT_IGNORE_INDEX,
        0.1,
    )
    .expect("unchunked dense CE");

    assert_eq!(chunked_dense.peak_live_logit_elements, 4 * vocab_size);
    assert!((chunked_dense.loss - unchunked_dense.loss).abs() < LOSS_PARITY_TOL);
    let dw_chunked = chunked_dense.d_lm_head.as_ref().expect("d_lm_head present");
    let dw_unchunked = unchunked_dense
        .d_lm_head
        .as_ref()
        .expect("d_lm_head present");
    for (i, (&dw_c, &dw_u)) in dw_chunked.iter().zip(dw_unchunked.iter()).enumerate() {
        assert!(
            (dw_c - dw_u).abs() < GRAD_PARITY_TOL,
            "d_lm_head[{i}] mismatch: chunked={dw_c} vs unchunked={dw_u}"
        );
    }
}

#[test]
fn test_forward_hidden_states_respects_packed_sequence_masks_and_position_resets() {
    let cfg = TinyTrainConfig::new(2, 64, 128, 24, 4, 2.0);
    let trainer = TinyCpuTrainer::new_seeded(cfg, 0x74C5_0002);
    let h = cfg.hidden_size;

    let batch_a = PackedSftBatch {
        input_ids: vec![1, 2, 3, 4, 10, 11, 12, 13],
        labels: vec![SFT_IGNORE_INDEX, 2, 3, 4, SFT_IGNORE_INDEX, 11, 12, 13],
        position_ids: vec![0, 1, 2, 3, 0, 1, 2, 3],
        sequence_ids: vec![0, 0, 0, 0, 1, 1, 1, 1],
        valid_tokens: 8,
        supervised_tokens: 6,
    };
    // Perturb segment 0 tokens while keeping segment 1 tokens (indices 4..8) identical
    let batch_b = PackedSftBatch {
        input_ids: vec![19, 18, 17, 16, 10, 11, 12, 13],
        labels: vec![SFT_IGNORE_INDEX, 18, 17, 16, SFT_IGNORE_INDEX, 11, 12, 13],
        position_ids: vec![0, 1, 2, 3, 0, 1, 2, 3],
        sequence_ids: vec![0, 0, 0, 0, 1, 1, 1, 1],
        valid_tokens: 8,
        supervised_tokens: 6,
    };

    let plan_a = SequenceMaskPlan::from_packed_batch(&batch_a).expect("plan_a");
    let plan_b = SequenceMaskPlan::from_packed_batch(&batch_b).expect("plan_b");

    // Verify causal mask blocks cross-segment attention (segment 1 cannot attend to segment 0)
    assert!(plan_a.can_attend(3, 0));
    assert!(!plan_a.can_attend(4, 3));
    assert!(plan_a.can_attend(6, 4));

    let mut tape_a = build_retained_tape(cfg.num_layers, 8, h).expect("build retained tape a");
    let mut tape_b = build_retained_tape(cfg.num_layers, 8, h).expect("build retained tape b");

    let (hidden_a, report_a) = trainer
        .forward_and_chunked_loss_with_tape(
            &mut tape_a,
            &batch_a.input_ids,
            &batch_a.labels,
            &plan_a,
            ChunkedCrossEntropyConfig {
                chunk_size: 2,
                ignore_index: SFT_IGNORE_INDEX,
                label_smoothing: 0.0,
            },
        )
        .expect("forward_and_chunked_loss_with_tape A");
    let hidden_b = trainer
        .forward_hidden_states(&mut tape_b, &batch_b.input_ids, &plan_b)
        .expect("forward_hidden_states B");

    // Segment 0 hidden states must differ because segment 0 tokens were modified
    assert_ne!(&hidden_a[0..4 * h], &hidden_b[0..4 * h]);

    // Segment 1 hidden states (positions 4..8) must be bit-for-bit identical because causal mask isolates segments
    for (idx, (&ha, &hb)) in hidden_a[4 * h..8 * h]
        .iter()
        .zip(hidden_b[4 * h..8 * h].iter())
        .enumerate()
    {
        assert_eq!(
            ha.to_bits(),
            hb.to_bits(),
            "segment 1 leaked attention from segment 0 at element {idx}: {ha} vs {hb}"
        );
    }

    assert_eq!(report_a.peak_live_logit_elements, 2 * cfg.vocab_size);
    assert!(
        tape_a
            .nodes()
            .iter()
            .any(|node| matches!(node.op, Op::ChunkedCrossEntropy { .. })),
        "Op::ChunkedCrossEntropy must be recorded on the tape"
    );
}
