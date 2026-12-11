// verification-level: V5
//! Integration tests for `L74.C.1` & `L74.G.1`: `crates/flm-train` `Tape`, closed `Op` enum, `SavedTensors`, `RecomputeSegment`, and `TinyCpuTrainer` (`docs/design/training_and_quant.md` §4.2, §4.4, §5.4).
#![cfg(test)]

use flm_common::LayerIdx;
use flm_model::ArenaPolicy;
use flm_train::{SavedTensors, Tape, TinyCpuTrainer, TinyTrainConfig};

const NUM_LAYERS: usize = 2;
const HIDDEN_SIZE: usize = 64;
const INTERMEDIATE_SIZE: usize = 128;
const VOCAB_SIZE: usize = 128;
const LORA_RANK: usize = 4;
const LORA_SCALE: f32 = 2.0;
const FINITE_DIFF_EPS: f32 = 3e-3;
const GRAD_REL_L2_TOL: f64 = 2e-2;
const TRAINING_STEPS: usize = 8;
const LEARNING_RATE: f32 = 0.25;

fn rel_l2(actual: &[f32], reference: &[f32]) -> f64 {
    assert_eq!(actual.len(), reference.len());
    let mut diff_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for (&a, &r) in actual.iter().zip(reference.iter()) {
        let d = f64::from(a) - f64::from(r);
        diff_sq += d * d;
        ref_sq += f64::from(r) * f64::from(r);
    }
    diff_sq.sqrt() / ref_sq.sqrt().max(1e-12)
}

fn build_two_layer_trainer(seed: u64) -> (TinyTrainConfig, TinyCpuTrainer) {
    let config = TinyTrainConfig::new(
        NUM_LAYERS,
        HIDDEN_SIZE,
        INTERMEDIATE_SIZE,
        VOCAB_SIZE,
        LORA_RANK,
        LORA_SCALE,
    );
    let trainer = TinyCpuTrainer::new_seeded(config, seed);
    (config, trainer)
}

#[test]
fn test_two_layer_tiny_model_trains_end_to_end_and_matches_finite_differences() {
    let (spec, mut trainer) = build_two_layer_trainer(42);
    let tokens = [3_u32, 7, 11, 19];
    let targets = [7_u32, 11, 19, 23];

    let policy = ArenaPolicy::TrainingRetained {
        num_layers: spec.num_layers,
        seq_len: tokens.len(),
        micro_batch_size: 1,
        hidden_size: spec.hidden_size,
        retained_bytes_cap: 1024 * 1024,
    };
    let saved = SavedTensors::from_policy(policy).expect("allocate SavedTensors from ArenaPolicy");
    assert!(saved.is_retained());
    let mut tape = Tape::new(saved, LayerIdx::new(0));

    let (initial_loss, grads, report) = trainer
        .forward_and_backward(&mut tape, &tokens, &targets)
        .expect("forward_and_backward");

    assert!(initial_loss.is_finite() && initial_loss > 0.0);
    assert_eq!(report.total_segments, 2);
    assert_eq!(report.executed_segments, 2);
    assert_eq!(report.truncated_segments_skipped, 0);
    assert_eq!(
        report.recomputed_layers,
        vec![LayerIdx::new(1), LayerIdx::new(0)]
    );

    // Check analytical gradients against central finite differences on both Layer 0 and Layer 1
    let mut fd_tape = tape.clone();
    for adapter_idx in [0_usize, 1, 2, 3] {
        assert!(
            grads[adapter_idx].norm_sq() > 0.0,
            "adapter {adapter_idx} gradient must be non-zero"
        );
        let sample_count = grads[adapter_idx].d_lora_a.len().min(32);
        let mut analytical_slice = Vec::with_capacity(sample_count);
        let mut numerical_slice = Vec::with_capacity(sample_count);
        for (param_idx, &analytical_g) in grads[adapter_idx]
            .d_lora_a
            .iter()
            .enumerate()
            .take(sample_count)
        {
            let num_g = trainer
                .central_finite_diff_lora_a(
                    &mut fd_tape,
                    adapter_idx,
                    param_idx,
                    &tokens,
                    &targets,
                    FINITE_DIFF_EPS,
                )
                .expect("central_finite_diff_lora_a");
            analytical_slice.push(analytical_g);
            numerical_slice.push(num_g);
        }
        let err = rel_l2(&analytical_slice, &numerical_slice);
        assert!(
            err <= GRAD_REL_L2_TOL,
            "adapter {adapter_idx} analytical vs finite-diff rel_l2 {err:.6} exceeded {GRAD_REL_L2_TOL}"
        );
    }

    // Run end-to-end SGD training steps and assert strictly decreasing loss
    let mut prev_loss = initial_loss;
    trainer.apply_sgd_step(&grads, LEARNING_RATE);

    for step in 1..TRAINING_STEPS {
        let (loss, step_grads, _step_report) = trainer
            .forward_and_backward(&mut tape, &tokens, &targets)
            .expect("training step forward_and_backward");
        assert!(
            loss < prev_loss,
            "step {step}: loss {loss:.6} did not decrease below previous loss {prev_loss:.6}"
        );
        prev_loss = loss;
        trainer.apply_sgd_step(&step_grads, LEARNING_RATE);
    }
}

#[test]
fn test_retained_segment_survives_multi_layer_forward_and_fails_when_aliased() {
    let (spec, mut trainer) = build_two_layer_trainer(99);
    let tokens = [5_u32, 13, 29, 37];
    let targets = [13_u32, 29, 37, 41];

    // 1. Retained ArenaPolicy::TrainingRetained preserves Layer 0 and Layer 1 boundary tensors distinctly
    let retained_saved = SavedTensors::from_policy(ArenaPolicy::TrainingRetained {
        num_layers: spec.num_layers,
        seq_len: tokens.len(),
        micro_batch_size: 1,
        hidden_size: spec.hidden_size,
        retained_bytes_cap: 1024 * 1024,
    })
    .expect("allocate retained SavedTensors");
    let mut retained_tape = Tape::new(retained_saved, LayerIdx::new(0));

    let (_loss_ret, grads_ret, _rep_ret) = trainer
        .forward_and_backward(&mut retained_tape, &tokens, &targets)
        .expect("retained forward_and_backward");

    let layer0_saved = retained_tape
        .saved()
        .layer_boundary(LayerIdx::new(0))
        .expect("layer 0 boundary")
        .to_vec();
    let layer1_saved = retained_tape
        .saved()
        .layer_boundary(LayerIdx::new(1))
        .expect("layer 1 boundary")
        .to_vec();
    assert_ne!(
        layer0_saved, layer1_saved,
        "Retained arena must keep Layer 0 and Layer 1 boundary inputs disjoint across forward"
    );

    // Compute exact numerical finite-difference gradient for Layer 0 attn_lora (adapter 0)
    let mut fd_tape = retained_tape.clone();
    let sample_len = 12;
    let mut true_layer0_grad = Vec::with_capacity(sample_len);
    for i in 0..sample_len {
        true_layer0_grad.push(
            trainer
                .central_finite_diff_lora_a(&mut fd_tape, 0, i, &tokens, &targets, FINITE_DIFF_EPS)
                .expect("finite diff"),
        );
    }
    let retained_rel_err = rel_l2(&grads_ret[0].d_lora_a[..sample_len], &true_layer0_grad);
    assert!(
        retained_rel_err <= GRAD_REL_L2_TOL,
        "Retained arena Layer 0 gradient must match finite difference (got {retained_rel_err:.6})"
    );

    // 2. DecodeAliased policy is rejected by SavedTensors::from_policy so training can never alias layer boundaries.
    let aliased_err = SavedTensors::from_policy(ArenaPolicy::DecodeAliased)
        .expect_err("ArenaPolicy::DecodeAliased must be rejected for training SavedTensors");
    assert_ne!(aliased_err, "");
}

#[test]
fn test_lowest_trainable_layer_truncates_backward_traversal() {
    let (spec, trainer) = build_two_layer_trainer(7);
    let tokens = [2_u32, 4, 8, 16];
    let targets = [4_u32, 8, 16, 32];

    let saved = SavedTensors::from_policy(ArenaPolicy::TrainingRetained {
        num_layers: spec.num_layers,
        seq_len: tokens.len(),
        micro_batch_size: 1,
        hidden_size: spec.hidden_size,
        retained_bytes_cap: 1024 * 1024,
    })
    .expect("allocate SavedTensors");
    // Truncate backward pass at Layer 1 (freezing Layer 0)
    let mut tape = Tape::new(saved, LayerIdx::new(1));

    let (_loss, grads, report) = trainer
        .forward_and_backward(&mut tape, &tokens, &targets)
        .expect("forward_and_backward with truncation");

    assert_eq!(report.total_segments, 2);
    assert_eq!(report.executed_segments, 1);
    assert_eq!(report.truncated_segments_skipped, 1);
    assert_eq!(report.recomputed_layers, vec![LayerIdx::new(1)]);

    // Layer 0 adapters (0 and 1) were skipped and have exactly zero gradients
    assert!(
        grads[0].norm_sq() == 0.0,
        "skipped layer 0 adapter 0 must have exactly zero gradient, got {}",
        grads[0].norm_sq()
    );
    assert!(
        grads[1].norm_sq() == 0.0,
        "skipped layer 0 adapter 1 must have exactly zero gradient, got {}",
        grads[1].norm_sq()
    );
    // Layer 1 adapters (2 and 3) executed and have non-zero gradients
    assert!(grads[2].norm_sq() > 0.0);
    assert!(grads[3].norm_sq() > 0.0);
}
