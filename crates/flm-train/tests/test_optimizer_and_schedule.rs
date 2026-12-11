// verification-level: V5
//! Integration tests for `L74.D.1`: `AdamW` bitwise parity (`adamw_step_fused` vs `adamw_step_unfused_reference`), closed `LrSchedule` table coverage, global-norm clipping, `MicroBatchAccumulator`, and `JobSeededRng` (`docs/design/training_and_quant.md` §4.5).
#![cfg(test)]

use flm_train::{
    AdamWConfig, AdamWOptimizer, JobSeededRng, LrSchedule, MicroBatchAccumulator, adamw_step_fused,
    adamw_step_unfused_reference, clip_gradients_by_global_norm, compute_global_grad_norm,
};

const SCHEDULE_ATOL: f32 = 1e-6;
const NORM_ATOL: f32 = 1e-5;

#[test]
fn test_adamw_fused_matches_cpu_reference_bitwise_across_multi_step_trajectory() {
    let config = AdamWConfig {
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.02,
    };

    let mut rng = JobSeededRng::from_job_seed(0xCAFE_BEEF_0001, 0);
    let len = 64;
    let init_params: Vec<f32> = std::iter::repeat_with(|| rng.uniform_signed_f32(0.5))
        .take(len)
        .collect();

    let mut params_fused = init_params.clone();
    let mut m_fused = vec![0.0_f32; len];
    let mut v_fused = vec![0.0_f32; len];

    let mut params_ref = init_params;
    let mut m_ref = vec![0.0_f32; len];
    let mut v_ref = vec![0.0_f32; len];

    for step in 1..=12_u64 {
        let grads: Vec<f32> = std::iter::repeat_with(|| rng.uniform_signed_f32(0.25))
            .take(len)
            .collect();
        let lr = 1e-3_f32;

        adamw_step_fused(
            &mut params_fused,
            &grads,
            &mut m_fused,
            &mut v_fused,
            lr,
            config,
            step,
        )
        .expect("adamw_step_fused");

        adamw_step_unfused_reference(
            &mut params_ref,
            &grads,
            &mut m_ref,
            &mut v_ref,
            lr,
            config,
            step,
        )
        .expect("adamw_step_unfused_reference");

        for i in 0..len {
            assert_eq!(
                params_fused[i].to_bits(),
                params_ref[i].to_bits(),
                "step {step} param[{i}] bitwise mismatch: fused={} vs ref={}",
                params_fused[i],
                params_ref[i]
            );
            assert_eq!(
                m_fused[i].to_bits(),
                m_ref[i].to_bits(),
                "step {step} m[{i}] bitwise mismatch"
            );
            assert_eq!(
                v_fused[i].to_bits(),
                v_ref[i].to_bits(),
                "step {step} v[{i}] bitwise mismatch"
            );
        }
    }
}

#[test]
fn test_lr_schedule_table_covers_every_closed_variant() {
    struct ScheduleCase {
        name: &'static str,
        schedule: LrSchedule,
        step: u64,
        expected_lr: f32,
    }

    let cases = [
        // 1. Constant
        ScheduleCase {
            name: "constant_step_0",
            schedule: LrSchedule::Constant { lr: 3e-4 },
            step: 0,
            expected_lr: 3e-4,
        },
        ScheduleCase {
            name: "constant_step_500",
            schedule: LrSchedule::Constant { lr: 3e-4 },
            step: 500,
            expected_lr: 3e-4,
        },
        // 2. LinearWarmupCosineDecay (warmup=10, total=110, peak=1.0, min=0.1)
        ScheduleCase {
            name: "cosine_warmup_first_step",
            schedule: LrSchedule::LinearWarmupCosineDecay {
                peak_lr: 1.0,
                min_lr: 0.1,
                warmup_steps: 10,
                total_steps: 110,
            },
            step: 0,
            expected_lr: 0.1,
        },
        ScheduleCase {
            name: "cosine_at_warmup_peak",
            schedule: LrSchedule::LinearWarmupCosineDecay {
                peak_lr: 1.0,
                min_lr: 0.1,
                warmup_steps: 10,
                total_steps: 110,
            },
            step: 10,
            expected_lr: 1.0,
        },
        ScheduleCase {
            name: "cosine_at_midpoint",
            schedule: LrSchedule::LinearWarmupCosineDecay {
                peak_lr: 1.0,
                min_lr: 0.1,
                warmup_steps: 10,
                total_steps: 110,
            },
            step: 60,
            expected_lr: 0.55,
        },
        ScheduleCase {
            name: "cosine_at_total_steps_floor",
            schedule: LrSchedule::LinearWarmupCosineDecay {
                peak_lr: 1.0,
                min_lr: 0.1,
                warmup_steps: 10,
                total_steps: 110,
            },
            step: 110,
            expected_lr: 0.1,
        },
        // 3. LinearWarmupLinearDecay (warmup=4, total=14, peak=0.8, min=0.2)
        ScheduleCase {
            name: "linear_warmup_halfway",
            schedule: LrSchedule::LinearWarmupLinearDecay {
                peak_lr: 0.8,
                min_lr: 0.2,
                warmup_steps: 4,
                total_steps: 14,
            },
            step: 1,
            expected_lr: 0.4,
        },
        ScheduleCase {
            name: "linear_decay_midpoint",
            schedule: LrSchedule::LinearWarmupLinearDecay {
                peak_lr: 0.8,
                min_lr: 0.2,
                warmup_steps: 4,
                total_steps: 14,
            },
            step: 9,
            expected_lr: 0.5,
        },
        ScheduleCase {
            name: "linear_decay_terminal",
            schedule: LrSchedule::LinearWarmupLinearDecay {
                peak_lr: 0.8,
                min_lr: 0.2,
                warmup_steps: 4,
                total_steps: 14,
            },
            step: 20,
            expected_lr: 0.2,
        },
        // 4. WarmupStableDecay (warmup=5, stable=10, decay=10, peak=0.5, min=0.05)
        ScheduleCase {
            name: "wsd_stable_plateau",
            schedule: LrSchedule::WarmupStableDecay {
                peak_lr: 0.5,
                min_lr: 0.05,
                warmup_steps: 5,
                stable_steps: 10,
                decay_steps: 10,
            },
            step: 12,
            expected_lr: 0.5,
        },
        ScheduleCase {
            name: "wsd_decay_midpoint",
            schedule: LrSchedule::WarmupStableDecay {
                peak_lr: 0.5,
                min_lr: 0.05,
                warmup_steps: 5,
                stable_steps: 10,
                decay_steps: 10,
            },
            step: 20,
            expected_lr: 0.275,
        },
        ScheduleCase {
            name: "wsd_post_decay_floor",
            schedule: LrSchedule::WarmupStableDecay {
                peak_lr: 0.5,
                min_lr: 0.05,
                warmup_steps: 5,
                stable_steps: 10,
                decay_steps: 10,
            },
            step: 30,
            expected_lr: 0.05,
        },
    ];

    for case in &cases {
        let actual = case.schedule.lr_at_step(case.step);
        let diff = (actual - case.expected_lr).abs();
        assert!(
            diff <= SCHEDULE_ATOL,
            "case {} at step {}: expected {}, got {} (diff={})",
            case.name,
            case.step,
            case.expected_lr,
            actual,
            diff
        );
    }
}

#[test]
fn test_global_norm_clipping_and_micro_batch_accumulation_equivalence() {
    // 1. Verify global norm clipping scales vectors of norm 5.0 down to max_norm = 1.0
    let mut g0 = [3.0_f32, 0.0];
    let mut g1 = [0.0_f32, 4.0];
    let pre_norm = compute_global_grad_norm(&[&g0, &g1]);
    assert!((pre_norm - 5.0).abs() <= NORM_ATOL);

    let mut slices: [&mut [f32]; 2] = [&mut g0, &mut g1];
    let (orig_norm, scale) = clip_gradients_by_global_norm(&mut slices, 1.0);
    assert!((orig_norm - 5.0).abs() <= NORM_ATOL);
    assert!((scale - 0.2).abs() <= NORM_ATOL);

    let post_norm = compute_global_grad_norm(&[&g0, &g1]);
    assert!((post_norm - 1.0).abs() <= NORM_ATOL);

    // 2. Verify MicroBatchAccumulator over 4 micro-batches equals a single step on the mean gradient
    let cfg = AdamWConfig::default();
    let mut opt_accum = AdamWOptimizer::new(cfg, &[4, 4]);
    let mut opt_direct = AdamWOptimizer::new(cfg, &[4, 4]);

    let mut p0_accum = vec![0.5_f32, -0.25, 0.75, -1.0];
    let mut p1_accum = vec![-0.5_f32, 0.4, -0.3, 0.8];
    let mut p0_direct = p0_accum.clone();
    let mut p1_direct = p1_accum.clone();

    let micro_g0 = [
        [0.4_f32, -0.2, 0.8, -0.4],
        [0.8_f32, -0.6, 0.4, -0.8],
        [1.2_f32, -0.4, 0.0, -1.2],
        [1.6_f32, -0.8, 0.4, -1.6],
    ];
    let micro_g1 = [
        [-0.2_f32, 0.1, 0.3, -0.5],
        [-0.6_f32, 0.3, 0.5, -0.3],
        [-0.4_f32, 0.5, 0.1, -0.1],
        [-0.8_f32, 0.7, 0.7, -0.7],
    ];

    let mut acc = MicroBatchAccumulator::new(&[4, 4], 4);
    for mb in 0..4 {
        assert!(!acc.is_ready_to_step());
        acc.accumulate(&[&micro_g0[mb], &micro_g1[mb]])
            .expect("accumulate micro-batch");
    }
    assert!(acc.is_ready_to_step());

    let mut accum_param_refs: [&mut [f32]; 2] = [&mut p0_accum, &mut p1_accum];
    let (_norm, _scale, step_num) = acc
        .finish_step_and_reset(&mut opt_accum, &mut accum_param_refs, 1e-2, 100.0)
        .expect("finish_step_and_reset");
    assert_eq!(step_num, 1);
    assert_eq!(acc.accumulated_micro_batches(), 0);

    // Compute exact mean gradient and run opt_direct.step
    let mut mean_g0 = [0.0_f32; 4];
    let mut mean_g1 = [0.0_f32; 4];
    for mb in 0..4 {
        for i in 0..4 {
            mean_g0[i] += micro_g0[mb][i] * 0.25;
            mean_g1[i] += micro_g1[mb][i] * 0.25;
        }
    }
    let mut direct_param_refs: [&mut [f32]; 2] = [&mut p0_direct, &mut p1_direct];
    opt_direct
        .step(&mut direct_param_refs, &[&mean_g0, &mean_g1], 1e-2)
        .expect("direct step");

    for i in 0..4 {
        assert_eq!(p0_accum[i].to_bits(), p0_direct[i].to_bits());
        assert_eq!(p1_accum[i].to_bits(), p1_direct[i].to_bits());
    }
}

#[test]
fn test_job_seeded_rng_reproducibility_and_distinct_streams() {
    let mut rng_a = JobSeededRng::from_job_seed(123_456_789, 3);
    let mut rng_b = JobSeededRng::from_job_seed(123_456_789, 3);
    let mut rng_diff_epoch = JobSeededRng::from_job_seed(123_456_789, 4);

    let mut perm_a: Vec<u32> = (0..32).collect();
    let mut perm_b: Vec<u32> = (0..32).collect();
    let mut perm_c: Vec<u32> = (0..32).collect();

    rng_a.shuffle_slice(&mut perm_a);
    rng_b.shuffle_slice(&mut perm_b);
    rng_diff_epoch.shuffle_slice(&mut perm_c);

    assert_eq!(
        perm_a, perm_b,
        "same job_seed and epoch must yield identical shuffle"
    );
    assert_ne!(
        perm_a, perm_c,
        "different epoch must yield distinct shuffle"
    );
}
