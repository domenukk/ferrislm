//! Unit tests for multi-target `LoRA` backward kernels and dispatch.

use super::*;
use crate::{Tape, saved::SavedTensors, trainer::GpuLoraTrainer};

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
const GPU_PARITY_TOL: f32 = 5.0e-4;
const MIN_NONZERO_GRAD: f32 = 1.0e-6;
const QUAL_K_PROJ: &str = "self_attn.k_proj";
const QUAL_GATE_PROJ: &str = "mlp.gate_proj";
const UNKNOWN_PROJ: &str = "unknown_proj";
const TEST_NUM_LAYERS: usize = 2;
const TEST_SEQ_LEN: usize = 4;
const TEST_MICRO_BATCH: usize = 1;
const TEST_HIDDEN_SIZE: usize = 64;
const TEST_KV_DIM: usize = 32;
const TEST_INTERMEDIATE_SIZE: usize = 128;
const TEST_VOCAB_SIZE: usize = 64;
const TEST_LORA_RANK: usize = 4;
const TEST_LORA_SCALE: f32 = 2.0;
const TEST_Q_HEADS: usize = 4;
const TEST_KV_HEADS: usize = 2;
const TEST_SEED: u64 = 2026;
const RETAINED_BYTES_CAP: u64 = 1024 * 1024;
const EXPECTED_ADAPTER_COUNT: usize = TEST_NUM_LAYERS * NUM_LORA_PROJECTION_TARGETS;
const TEST_TOKENS: [u32; TEST_SEQ_LEN] = [2, 5, 9, 13];
const TEST_TARGETS: [u32; TEST_SEQ_LEN] = [5, 9, 13, 17];
const EXPECT_RETAINED_MSG: &str = "retained";
const EXPECT_PARSE_OK_MSG: &str = "ok";
const EXPECT_UNKNOWN_ERR_MSG: &str = "unknown target must fail";
const EXPECT_EMPTY_ERR_MSG: &str = "empty targets must fail";
const EXPECT_NEW_SEEDED_MSG: &str = "new_seeded";
const EXPECT_CPU_BWD_MSG: &str = "cpu backward";
const EXPECT_FWD_MSG: &str = "forward_with_tape";
#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
const EXPECT_GPU_BWD_MSG: &str = "gpu backward";

fn make_retained_tape() -> Tape {
    let p = flm_model::ArenaPolicy::TrainingRetained {
        num_layers: TEST_NUM_LAYERS,
        seq_len: TEST_SEQ_LEN,
        micro_batch_size: TEST_MICRO_BATCH,
        hidden_size: TEST_HIDDEN_SIZE,
        retained_bytes_cap: RETAINED_BYTES_CAP,
    };
    let s = SavedTensors::from_policy(p).expect(EXPECT_RETAINED_MSG);
    Tape::new(s, LayerIdx::new(0))
}

#[test]
fn test_lora_projection_target_parsing_and_geometry() {
    use LoraProjectionTarget::{DownProj, GateProj, KProj};
    let mut names: Vec<_> = ALL_LORA_PROJECTION_TARGETS
        .map(|t| t.as_str().to_owned())
        .to_vec();
    names[KProj.slot_index()] = QUAL_K_PROJ.to_owned();
    names[GateProj.slot_index()] = QUAL_GATE_PROJ.to_owned();
    names.push(TARGET_Q_PROJ.to_owned());
    let parsed = LoraProjectionTarget::parse_targets(&names).expect(EXPECT_PARSE_OK_MSG);
    assert_eq!(parsed, ALL_LORA_PROJECTION_TARGETS);
    for (t, exp) in [
        (KProj, (TEST_HIDDEN_SIZE, TEST_KV_DIM)),
        (GateProj, (TEST_HIDDEN_SIZE, TEST_INTERMEDIATE_SIZE)),
        (DownProj, (TEST_INTERMEDIATE_SIZE, TEST_HIDDEN_SIZE)),
    ] {
        assert_eq!(
            t.io_dims(TEST_HIDDEN_SIZE, TEST_KV_DIM, TEST_INTERMEDIATE_SIZE),
            exp
        );
    }
    let unknown_err = LoraProjectionTarget::parse(UNKNOWN_PROJ).expect_err(EXPECT_UNKNOWN_ERR_MSG);
    assert!(unknown_err.contains(UNKNOWN_PROJ));
    let empty_err = LoraProjectionTarget::parse_targets(&[]).expect_err(EXPECT_EMPTY_ERR_MSG);
    assert_ne!(empty_err, "");
}

#[test]
fn test_multi_target_gpu_cpu_backward_parity_and_nonzero_grads_all_seven_modules() {
    let dims = LoraModelDimensions::new(
        TEST_NUM_LAYERS,
        TEST_HIDDEN_SIZE,
        TEST_INTERMEDIATE_SIZE,
        TEST_VOCAB_SIZE,
    );
    let cfg = MultiTargetLoraConfig::new(dims, TEST_LORA_RANK, TEST_LORA_SCALE)
        .with_heads(TEST_Q_HEADS, TEST_KV_HEADS);
    let mut trainer = GpuLoraTrainer::new_seeded(cfg, TEST_SEED).expect(EXPECT_NEW_SEEDED_MSG);
    assert_eq!(trainer.adapters.len(), EXPECTED_ADAPTER_COUNT);
    let mut tp_c = make_retained_tape();
    let (host_loss, host_grads, _) = trainer
        .forward_and_backward_cpu(&mut tp_c, &TEST_TOKENS, &TEST_TARGETS)
        .expect(EXPECT_CPU_BWD_MSG);
    assert!(host_loss.is_finite() && host_loss > 0.0);
    for (idx, (g, &t)) in host_grads.iter().zip(&trainer.adapter_targets).enumerate() {
        let max_a = g.d_lora_a.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
        let max_b = g.d_lora_b.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
        assert!(max_a.min(max_b) > MIN_NONZERO_GRAD, "{idx} {t:?}");
    }
    for (i, hg) in host_grads
        .iter()
        .enumerate()
        .take(NUM_LORA_PROJECTION_TARGETS)
    {
        let (orig, e) = (trainer.adapters[i].lora_a[0], DEFAULT_GRAD_CHECK_EPS);
        let mut eval_at = |val: f32| {
            trainer.adapters[i].lora_a[0] = val;
            trainer
                .forward_with_tape(&mut tp_c, &TEST_TOKENS, &TEST_TARGETS)
                .expect(EXPECT_FWD_MSG)
        };
        let num = (eval_at(orig + e) - eval_at(orig - e)) / (2.0 * e);
        trainer.adapters[i].lora_a[0] = orig;
        assert!((hg.d_lora_a[0] - num).abs() < GRAD_CHECK_MAX_ABS_TOLERANCE);
    }
    #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
    {
        let serial_guard = flm_testkit::gpu::serial_guard();
        let raw = match gpu_compute::vulkan::Context::new() {
            Ok(c) => c,
            Err(err) => {
                drop(serial_guard);
                return assert_ne!(err.to_string(), "");
            }
        };
        let ctx: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(raw);
        let mut tp_g = make_retained_tape();
        let (dev_loss, dev_grads, _) = trainer
            .forward_and_backward_gpu(&ctx, &mut tp_g, &TEST_TOKENS, &TEST_TARGETS)
            .expect(EXPECT_GPU_BWD_MSG);
        assert!((host_loss - dev_loss).abs() < GPU_PARITY_TOL);
        for (hg, dg) in host_grads.iter().zip(&dev_grads) {
            assert!(max_abs_diff(&hg.d_lora_a, &dg.d_lora_a) < GPU_PARITY_TOL);
            assert!(max_abs_diff(&hg.d_lora_b, &dg.d_lora_b) < GPU_PARITY_TOL);
        }
        drop(ctx);
        drop(serial_guard);
    }
}

fn assert_mismatched_mask_plans_rejected(trainer: &GpuLoraTrainer, tape: &mut Tape) {
    let sample_tokens = [2_u32, 5, 9];
    let labels = [crate::SFT_IGNORE_INDEX, crate::SFT_IGNORE_INDEX, 13];
    let bad_seg = crate::forward::SequenceMaskPlan {
        position_ids: vec![0, 1, 2],
        segment_ids: vec![0, 0],
        valid_tokens: 3,
    };
    let bad_valid = crate::forward::SequenceMaskPlan {
        position_ids: vec![0, 1, 2],
        segment_ids: vec![0, 0, 0],
        valid_tokens: 4,
    };
    let err_seg = trainer
        .forward_and_backward_masked_cpu(tape, &sample_tokens, &labels, &bad_seg)
        .expect_err("GpuLoraTrainer must reject segment_ids.len() != tokens.len()");
    assert_ne!(err_seg, "");
    let err_valid = trainer
        .forward_and_backward_masked_cpu(tape, &sample_tokens, &labels, &bad_valid)
        .expect_err("GpuLoraTrainer must reject valid_tokens > tokens.len()");
    assert_ne!(err_valid, "");
    let tiny =
        crate::TinyCpuTrainer::new_seeded(crate::TinyTrainConfig::new(1, 16, 32, 32, 4, 2.0), 7);
    let mut tiny_tape = Tape::new(
        SavedTensors::from_policy(flm_model::ArenaPolicy::TrainingRetained {
            num_layers: 1,
            seq_len: 3,
            micro_batch_size: 1,
            hidden_size: 16,
            retained_bytes_cap: RETAINED_BYTES_CAP,
        })
        .expect(EXPECT_RETAINED_MSG),
        LayerIdx::new(0),
    );
    let err_hidden = tiny
        .forward_hidden_states(&mut tiny_tape, &sample_tokens, &bad_seg)
        .expect_err("forward_hidden_states must reject mismatched segment_ids");
    assert_ne!(err_hidden, "");
    let err_tiny_seg = tiny
        .forward_and_backward_masked(&mut tiny_tape, &sample_tokens, &labels, &bad_seg)
        .expect_err("TinyCpuTrainer must reject mismatched segment_ids");
    assert_ne!(err_tiny_seg, "");
    let err_tiny_valid = tiny
        .forward_and_backward_masked(&mut tiny_tape, &sample_tokens, &labels, &bad_valid)
        .expect_err("TinyCpuTrainer must reject valid_tokens > tokens.len()");
    assert_ne!(err_tiny_valid, "");
}

#[test]
fn test_interleaved_mask_plan_cross_run_gradients_and_mismatched_segment_ids_rejected() {
    let dims =
        LoraModelDimensions::new(1, TEST_HIDDEN_SIZE, TEST_INTERMEDIATE_SIZE, TEST_VOCAB_SIZE);
    let cfg = MultiTargetLoraConfig::new(dims, TEST_LORA_RANK, TEST_LORA_SCALE)
        .with_heads(TEST_Q_HEADS, TEST_KV_HEADS);
    let interleaved_plan = crate::forward::SequenceMaskPlan {
        position_ids: vec![0, 0, 1],
        segment_ids: vec![0, 1, 0],
        valid_tokens: 3,
    };
    let q_dim = cfg.num_q_heads * cfg.head_dim();
    let kv_dim = cfg.kv_dim();
    let qr: Vec<f32> = (0..3 * q_dim)
        .map(|i| crate::trainer::deterministic_val(11, i, 0.25))
        .collect();
    let kr: Vec<f32> = (0..3 * kv_dim)
        .map(|i| crate::trainer::deterministic_val(22, i, 0.25))
        .collect();
    let val: Vec<f32> = (0..3 * kv_dim)
        .map(|i| crate::trainer::deterministic_val(33, i, 0.35))
        .collect();
    let mut d_ao = vec![0.0_f32; 3 * q_dim];
    for (idx, slot) in d_ao[2 * q_dim..3 * q_dim].iter_mut().enumerate() {
        *slot = crate::trainer::deterministic_val(44, idx, 0.4);
    }
    let gqa_grads = dispatch::gqa_backward_masked(
        BackwardBackend::Cpu,
        &cfg,
        (&qr, &kr, &val, &d_ao),
        &interleaved_plan,
    )
    .expect("interleaved gqa_backward_masked");
    let key_first_max = gqa_grads.dk[..kv_dim].fold_max_abs_slice();
    let val_first_max = gqa_grads.dv[..kv_dim].fold_max_abs_slice();
    assert!(
        key_first_max > MIN_NONZERO_GRAD && val_first_max > MIN_NONZERO_GRAD,
        "cross-run token 2 -> token 0 attention must produce non-zero dk[0]={key_first_max} and dv[0]={val_first_max}"
    );
    assert!(
        gqa_grads.dk[kv_dim..2 * kv_dim].iter().all(|&v| v == 0.0)
            && gqa_grads.dv[kv_dim..2 * kv_dim].iter().all(|&v| v == 0.0),
        "disjoint segment 1 must receive zero gradient from token 2"
    );

    let mut trainer = GpuLoraTrainer::new_seeded(cfg, TEST_SEED).expect(EXPECT_NEW_SEEDED_MSG);
    let p_tape = flm_model::ArenaPolicy::TrainingRetained {
        num_layers: 1,
        seq_len: 3,
        micro_batch_size: TEST_MICRO_BATCH,
        hidden_size: TEST_HIDDEN_SIZE,
        retained_bytes_cap: RETAINED_BYTES_CAP,
    };
    let mut tape = Tape::new(
        SavedTensors::from_policy(p_tape).expect(EXPECT_RETAINED_MSG),
        LayerIdx::new(0),
    );
    let tokens_orig = [2_u32, 5, 9];
    let tokens_mut = [14_u32, 5, 9];
    let labels = [crate::SFT_IGNORE_INDEX, crate::SFT_IGNORE_INDEX, 13];
    let (loss_orig, grads_orig, _) = trainer
        .forward_and_backward_masked_cpu(&mut tape, &tokens_orig, &labels, &interleaved_plan)
        .expect("interleaved masked cpu orig");
    let (loss_mut, _, _) = trainer
        .forward_and_backward_masked_cpu(&mut tape, &tokens_mut, &labels, &interleaved_plan)
        .expect("interleaved masked cpu mut");
    assert!(
        (loss_orig - loss_mut).abs() > MIN_NONZERO_GRAD,
        "changing token 0 in segment 0 must change supervised loss at token 2 across interleaved segment 1"
    );
    for (ad_idx, grad) in grads_orig.iter().enumerate() {
        for p_idx in [0_usize, 3] {
            let orig_param = trainer.adapters[ad_idx].lora_a[p_idx];
            let eps = DEFAULT_GRAD_CHECK_EPS;
            trainer.adapters[ad_idx].lora_a[p_idx] = orig_param + eps;
            let (loss_plus, _, _) = trainer
                .forward_and_backward_masked_cpu(
                    &mut tape,
                    &tokens_orig,
                    &labels,
                    &interleaved_plan,
                )
                .expect("loss_plus");
            trainer.adapters[ad_idx].lora_a[p_idx] = orig_param - eps;
            let (loss_minus, _, _) = trainer
                .forward_and_backward_masked_cpu(
                    &mut tape,
                    &tokens_orig,
                    &labels,
                    &interleaved_plan,
                )
                .expect("loss_minus");
            trainer.adapters[ad_idx].lora_a[p_idx] = orig_param;
            let num_grad = (loss_plus - loss_minus) / (2.0 * eps);
            assert!(
                (grad.d_lora_a[p_idx] - num_grad).abs() < GRAD_CHECK_MAX_ABS_TOLERANCE,
                "adapter {ad_idx} lora_a[{p_idx}] analytical {} != finite-diff {num_grad}",
                grad.d_lora_a[p_idx]
            );
        }
    }
    assert_mismatched_mask_plans_rejected(&trainer, &mut tape);
}

trait SliceMaxAbsExt {
    fn fold_max_abs_slice(&self) -> f32;
}

impl SliceMaxAbsExt for [f32] {
    fn fold_max_abs_slice(&self) -> f32 {
        self.iter().fold(0.0_f32, |m, &v| m.max(v.abs()))
    }
}
