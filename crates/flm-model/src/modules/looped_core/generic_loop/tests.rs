//! Unit tests for `generic_loop` (`SenseNova-Loop-9B` + `MhcConfig`, `varloop` / `Ouro` /
//! `Huginn` early exit, nested/asymmetric segments, and per-logical-slot state isolation + rollback).

use flm_common::Result;
use serde_json::json;

use super::*;
use crate::arch::inkling::SenseNovaLoopConfig;

fn small_usize_to_f32(val: usize) -> f32 {
    match u16::try_from(val) {
        Ok(v) => f32::from(v),
        Err(_overflow) => 0.0,
    }
}

#[test]
fn sensenova_loop_9b_schedule_and_mhc_sinkhorn_mixing() -> Result<()> {
    let cfg_json = json!({
        "model_type": "sensenova_loop",
        "architectures": ["SenseNovaLoopForConditionalGeneration"],
        "text_config": {
            "model_type": "sensenova_loop_text",
            "hidden_size": 3584,
            "num_hidden_layers": 32,
            "vocab_size": 248_320,
            "max_position_embeddings": 524_288,
            "num_attention_heads": 28,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "intermediate_size": 10240,
            "linear_conv_kernel_dim": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "rms_norm_eps": 1e-6
        },
        "loop_settings": {
            "start": 4,
            "end": 28,
            "eval_count": 2,
            "counts": [1, 2, 3]
        },
        "mhc": {
            "start": 0,
            "end": 32,
            "streams": 4,
            "iterations": 20,
            "pre_scale": 0.5,
            "fixed_identity": false
        }
    });
    let sn_cfg = SenseNovaLoopConfig::from_config_json(&cfg_json)
        .map_err(|e| Error::Config(e.to_string()))?;
    let sched = GenericLoopedSchedule::from_sensenova_config(&sn_cfg)?;
    assert_eq!(sched.num_physical_layers(), 32);
    assert_eq!(sched.max_logical_layer_count(), 56);
    assert_eq!(sched.mhc_config(), sn_cfg.mhc);

    // Verify Sinkhorn-Knopp doubly stochastic property via SenseNovaMhcMixer.
    let mhc_cfg = sn_cfg.mhc.expect("mhc config present");
    let logits = [
        0.5, -0.3, 0.2, 0.1, -0.1, 0.8, 0.0, -0.2, 0.3, 0.1, 0.6, -0.4, -0.2, 0.2, -0.1, 0.9,
    ];
    let mixer = SenseNovaMhcMixer::from_logits(mhc_cfg, vec![0.25; 4], vec![0.5; 4], &logits)?;
    for row in 0..4 {
        let row_sum: f32 = (0..4).map(|c| mixer.h_res()[row * 4 + c]).sum();
        assert!((row_sum - 1.0).abs() < 1e-4, "row {row} sum={row_sum}");
    }
    for col in 0..4 {
        let col_sum: f32 = (0..4).map(|r| mixer.h_res()[r * 4 + col]).sum();
        assert!((col_sum - 1.0).abs() < 1e-4, "col {col} sum={col_sum}");
    }
    let streams = vec![1.0_f32; 4 * 8];
    let mut branch = vec![0.0_f32; 8];
    mixer.pre_read(&streams, 8, &mut branch)?;
    assert!((branch[0] - 0.5).abs() < 1e-5);
    let mut out_streams = vec![0.0_f32; 4 * 8];
    mixer.res_post_write(&streams, &branch, 8, &mut out_streams)?;
    assert!((out_streams[0] - 1.25).abs() < 1e-4);

    // Missing mhc_mixer must fail loudly with Error::Config (never a silent no-op!).
    let mut bad_state = sched.new_state(32, 2, 0);
    let mut bad_hidden = vec![1.0_f32; 32];
    let missing_err = sched
        .execute_token(
            &mut bad_hidden,
            &mut bad_state,
            &GenericLoopRuntimeGates::default(),
            |_step, _h, _slot| Ok(()),
        )
        .expect_err("MhcSinkhorn without mhc_mixer must fail loudly");
    assert!(matches!(missing_err, Error::Config(_)));

    // Executing with mhc_mixer must actively apply Sinkhorn stream mixing between passes!
    let mut ok_state = sched.new_state(32, 2, 0);
    let mut hidden_mhc: Vec<f32> = (0..32)
        .map(|i| 0.5 + small_usize_to_f32(i % 4) * 0.3)
        .collect();
    let hidden_before = hidden_mhc.clone();
    let report = sched.execute_token(
        &mut hidden_mhc,
        &mut ok_state,
        &GenericLoopRuntimeGates {
            mhc_mixer: Some(&mixer),
            ..GenericLoopRuntimeGates::default()
        },
        |_step, h, slot| {
            slot.append_kv(h, h)?;
            Ok(())
        },
    )?;
    assert_eq!(report.executed_logical_slots.len(), 56);
    let delta = hidden_mhc
        .iter()
        .zip(hidden_before.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        delta > 0.1,
        "MhcSinkhorn inside execute_token must transform multi-stream hidden state (delta={delta})"
    );
    Ok(())
}

#[test]
fn scalar_and_low_rank_gates_fail_loud_when_runtime_weights_missing() -> Result<()> {
    let scalar_sched = GenericLoopedSchedule::from_asymmetric_segments(
        4,
        vec![LoopSegment::flat(1, 3, 2, LoopGateKind::ScalarLogitGate)],
    )?;
    let mut st = scalar_sched.new_state(4, 2, 0);
    let mut h = vec![1.0_f32; 4];
    let err_missing_scalar = scalar_sched
        .execute_token(
            &mut h,
            &mut st,
            &GenericLoopRuntimeGates::default(),
            |_s, _h, _slot| Ok(()),
        )
        .expect_err("ScalarLogitGate without scalar_logits must fail loudly");
    assert!(matches!(err_missing_scalar, Error::Config(_)));

    let err_short_scalar = scalar_sched
        .execute_token(
            &mut h,
            &mut st,
            &GenericLoopRuntimeGates {
                scalar_logits: Some(&[]),
                ..GenericLoopRuntimeGates::default()
            },
            |_s, _h, _slot| Ok(()),
        )
        .expect_err("ScalarLogitGate with too-few logits must fail loudly");
    assert!(matches!(err_short_scalar, Error::Config(_)));

    let lr_sched = GenericLoopedSchedule::from_asymmetric_segments(
        4,
        vec![LoopSegment::flat(
            1,
            3,
            2,
            LoopGateKind::InterPassLowRank { gate_rank: 2 },
        )],
    )?;
    let mut lr_st = lr_sched.new_state(4, 2, 0);
    let err_missing_lr = lr_sched
        .execute_token(
            &mut h,
            &mut lr_st,
            &GenericLoopRuntimeGates::default(),
            |_s, _h, _slot| Ok(()),
        )
        .expect_err("InterPassLowRank without low_rank_gates must fail loudly");
    assert!(matches!(err_missing_lr, Error::Config(_)));
    Ok(())
}

#[test]
fn varloop_early_exit_respects_min_max_passes_and_halt_threshold() -> Result<()> {
    let exit_cfg = VarloopExitConfig {
        min_passes: 2,
        max_passes: 6,
        halt_epsilon: 0.05,
        rms_norm_eps: 1e-6,
        accumulate_weighted_hidden: true,
    };
    let sched = GenericLoopedSchedule::from_varloop(6, 1, 5, exit_cfg)?;
    // 1 prelude + 4 * 6 max core + 1 coda = 26 isolated slots.
    assert_eq!(sched.max_logical_layer_count(), 26);

    // High exit logit triggers immediate halt at min_passes = 2 (early exit!).
    let high_exit = VarloopExitGateWeights::new(vec![4.0; 4], 3.0, None)?;
    let mut state = sched.new_state(4, 2, 0);
    let mut hidden = vec![1.0_f32; 4];
    let gates = GenericLoopRuntimeGates {
        varloop_exit: Some(&high_exit),
        ..GenericLoopRuntimeGates::default()
    };
    let report = sched.execute_token(&mut hidden, &mut state, &gates, |step, h, slot| {
        slot.append_kv(h, h)?;
        slot.recurrent_state[0] += 1.0;
        for v in h.iter_mut() {
            *v += 0.05 * small_usize_to_f32(step.physical_layer);
        }
        Ok(())
    })?;
    assert_eq!(report.varloop_traces.len(), 1);
    let trace = &report.varloop_traces[0];
    assert_eq!(trace.executed_passes, 2);
    assert!(trace.exited_early);
    // Executed: prelude(1) + 2 passes * 4 core(8) + coda(1) = 10 slots; coda ran on slot 25!
    assert_eq!(report.executed_logical_slots.len(), 10);
    assert_eq!(report.executed_logical_slots.last(), Some(&25));
    // Unexecuted pass-2..5 slots remain completely clean (0 tokens, 0 recurrent state).
    assert_eq!(state.slot(9)?.kv_tokens, 0);
    assert_eq!(state.slot(25)?.kv_tokens, 1);

    // Low exit logit runs all max_passes = 6 without early exit.
    let low_exit = VarloopExitGateWeights::new(vec![0.0; 4], -6.0, None)?;
    let mut state_full = sched.new_state(4, 2, 0);
    let mut hidden_full = vec![1.0_f32; 4];
    let gates_low = GenericLoopRuntimeGates {
        varloop_exit: Some(&low_exit),
        ..GenericLoopRuntimeGates::default()
    };
    let report_full = sched.execute_token(
        &mut hidden_full,
        &mut state_full,
        &gates_low,
        |_step, h, slot| {
            slot.append_kv(h, h)?;
            Ok(())
        },
    )?;
    assert_eq!(report_full.varloop_traces[0].executed_passes, 6);
    assert!(!report_full.varloop_traces[0].exited_early);
    assert_eq!(report_full.executed_logical_slots.len(), 26);
    Ok(())
}

#[test]
fn asymmetric_nested_loop_schedule_slot_isolation_and_atomic_rollback() -> Result<()> {
    // Physical 8 layers:
    // - Segment A: 1..5 x 2 passes, with nested inner loop 2..4 x 2 passes
    //   => per outer pass: layer 1 (1) + (layers 2,3 x 2 = 4) + layer 4 (1) = 6 slots => 12 slots
    // - Segment B: 5..7 x 3 passes => 6 slots
    // - Implicit prelude 0..1 (1) + coda 7..8 (1) => total 20 isolated logical slots.
    let seg_a = LoopSegment::with_nested(
        1,
        5,
        2,
        LoopGateKind::None,
        vec![LoopSegment::flat(2, 4, 2, LoopGateKind::None)],
    );
    let seg_b = LoopSegment::flat(5, 7, 3, LoopGateKind::None);
    let sched = GenericLoopedSchedule::from_asymmetric_segments(8, vec![seg_a, seg_b])?;
    assert_eq!(sched.max_logical_layer_count(), 20);

    let mut state = sched.new_state(4, 4, 2);
    let mut h1 = vec![0.5_f32; 4];
    let rep1 = sched.execute_token(
        &mut h1,
        &mut state,
        &GenericLoopRuntimeGates::default(),
        |step, h, slot| {
            let tag = small_usize_to_f32(step.logical_slot) + 1.0;
            slot.append_kv(&[tag; 4], h)?;
            slot.recurrent_state[0] += tag;
            slot.conv_state[0] = tag;
            Ok(())
        },
    )?;
    assert_eq!(rep1.executed_logical_slots.len(), 20);
    // Verify pass isolation: physical layer 2 appears 4 times in distinct slots with distinct state!
    let phys2_slots: Vec<usize> = sched
        .unrolled_steps()
        .iter()
        .filter(|s| s.physical_layer == 2)
        .map(|s| s.logical_slot)
        .collect();
    assert_eq!(phys2_slots.len(), 4);
    for (idx, &slot_id) in phys2_slots.iter().enumerate() {
        let s = state.slot(slot_id)?;
        assert_eq!(s.kv_tokens, 1);
        let expected_tag = small_usize_to_f32(slot_id) + 1.0;
        assert!((s.key_at(0)?[0] - expected_tag).abs() < 1e-6);
        for &other_id in &phys2_slots[idx + 1..] {
            assert_ne!(
                state.slot(slot_id)?.recurrent_state[0],
                state.slot(other_id)?.recurrent_state[0]
            );
        }
    }

    // Capture snapshot after token 1, advance token 2, then roll back cleanly!
    let snap = state.capture_snapshot();
    let mut h2 = vec![1.25_f32; 4];
    let rep2 = sched.execute_token(
        &mut h2,
        &mut state,
        &GenericLoopRuntimeGates::default(),
        |step, h, slot| {
            slot.append_kv(&[99.0; 4], h)?;
            slot.recurrent_state[0] += 100.0 + small_usize_to_f32(step.logical_slot);
            Ok(())
        },
    )?;
    assert_eq!(rep2.executed_logical_slots.len(), 20);
    assert_eq!(state.position(), 2);
    assert_eq!(state.slot(0)?.kv_tokens, 2);

    state.rollback_to(&snap)?;
    assert_eq!(state.position(), 1);
    for slot_id in 0..20 {
        let s = state.slot(slot_id)?;
        assert_eq!(s.kv_tokens, 1);
        let expected_tag = small_usize_to_f32(slot_id) + 1.0;
        assert!((s.recurrent_state[0] - expected_tag).abs() < 1e-6);
    }
    Ok(())
}
