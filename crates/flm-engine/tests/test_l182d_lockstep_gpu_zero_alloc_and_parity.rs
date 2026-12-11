// verification-level: V5
//! Physical GPU parity and steady-state zero-allocation regression test for
//! `decode::lockstep_gpu` (`L182.D` P1-1).
//!
//! Verifies:
//! 1. Multi-slot batched GPU lockstep decode (`M = 3`) on a seeded non-zero MoE model
//!    matches serial per-slot GPU `decode_step` within `TOL_QMV_CPU_GPU_F32` AND produces
//!    bit-identical `prev_topk` / `prev_prev_topk` routing history after coalesced single-buffer
//!    router readback.
//! 2. After warm-up, steady-state `decode_step_heterogeneous_lockstep_gpu` performs strictly
//!    `0` heap allocations (`CountingAllocator`) and `0` additional `LockstepGpuScratch`
//!    arena reallocations across consecutive decode steps.
#![cfg(test)]
#![cfg(feature = "vulkan")]
#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_common::Result;
use flm_engine::{
    SessionState,
    decode::{
        HeterogeneousBranchSlot, LockstepExecution, PositionVectorMode,
        decode_step_heterogeneous_lockstep,
        lockstep_gpu::{
            decode_step_heterogeneous_lockstep_gpu, lockstep_scratch_allocations_total,
            reset_lockstep_scratch_allocations_total,
        },
        replay::set_decode_replay_enabled,
    },
    decode_step,
    prefill::prefill,
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::{ModelConfig, model::Model};
use flm_testkit::{
    CountingAllocator, TinyModelSpec,
    gpu::{DEVICE_NAME_VULKAN, require_gpu_env, serial_guard, warn_gpu_skip},
    tolerance::TOL_QMV_CPU_GPU_F32,
};
use gpu_compute::{ComputeDevice, vulkan::Context};

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

const SEED_LOCKSTEP_MOE: u64 = 0x182D_BEEF_10C4_57E9;
const LOCKSTEP_SLOTS_M: usize = 3;
const MODEL_LAYERS: usize = 3;
const MODEL_NUM_EXPERTS: usize = 8;
const MODEL_TOP_K: usize = 2;
const NON_EOS_SENTINEL: u32 = 999_999;
const WARMUP_STEPS: usize = 2;
const STEADY_STATE_STEPS: usize = 6;
const TOKEN_HISTORY_RESERVE: usize = 64;
const TOKEN_MODULO: u32 = 24;
const TOKEN_BASE_OFFSET: u32 = 3;

fn setup_context_vulkan() -> Option<Arc<dyn ComputeDevice>> {
    match Context::new() {
        Ok(ctx) => Some(Arc::new(ctx)),
        Err(err) => {
            assert!(
                !require_gpu_env(),
                "FLM_REQUIRE_GPU=1 set, but Vulkan Context::new() failed: {err}"
            );
            warn_gpu_skip(DEVICE_NAME_VULKAN, &err.to_string());
            None
        }
    }
}

fn prefill_fresh(model: &Model, prompt: &[u32]) -> Result<SessionState> {
    let mut state = SessionState::for_model(model);
    state.force_cpu = false;
    state.token_history.reserve(TOKEN_HISTORY_RESERVE);
    let mut logits = vec![0.0_f32; model.config.vocab_size];
    prefill(model, prompt, &mut state, None, &mut logits)?;
    Ok(state)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "logit slice lengths must match");
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
fn test_lockstep_gpu_moe_parity_and_steady_state_zero_alloc() -> Result<()> {
    let _guard = serial_guard();
    let Some(device) = setup_context_vulkan() else {
        return Ok(());
    };
    set_decode_replay_enabled(false);

    let spec = TinyModelSpec {
        num_layers: MODEL_LAYERS,
        num_experts: MODEL_NUM_EXPERTS,
        ..TinyModelSpec::default()
    };
    let mut cfg = ModelConfig::from_json_str(&spec.config_json_string())?;
    cfg.num_experts_per_tok = MODEL_TOP_K;
    cfg.eos_token_id = flm_common::types::TokenId::new(NON_EOS_SENTINEL);

    let model = Arc::new(build_seeded_random_model(device, &cfg, SEED_LOCKSTEP_MOE));
    let vocab_size = model.config.vocab_size;

    let prompts: [&[u32]; LOCKSTEP_SLOTS_M] = [
        &[3, 11, 19, 7],
        &[5, 13, 23, 9, 17, 29],
        &[2, 7, 15, 31, 4, 12, 21, 8],
    ];
    let mut lock_states = Vec::with_capacity(LOCKSTEP_SLOTS_M);
    let mut serial_states = Vec::with_capacity(LOCKSTEP_SLOTS_M);
    for prompt in prompts {
        lock_states.push(prefill_fresh(&model, prompt)?);
        serial_states.push(prefill_fresh(&model, prompt)?);
    }

    let mut lock_logits = vec![vec![0.0_f32; vocab_size]; LOCKSTEP_SLOTS_M];
    let mut serial_logits = vec![vec![0.0_f32; vocab_size]; LOCKSTEP_SLOTS_M];

    reset_lockstep_scratch_allocations_total();

    // Warm-up steps through the public lockstep entry point (`LockstepExecution::BatchedGpuAllWeights`)
    // so persistent `LockstepGpuScratch`, `prev_topk` / `prev_prev_topk` buffers, and compiled kernels
    // are fully populated before steady-state allocation measurement.
    for step_idx in 0..WARMUP_STEPS {
        let base_tok = TOKEN_BASE_OFFSET
            + (u32::try_from(step_idx).expect("step fits u32") * 5) % TOKEN_MODULO;
        let mut slots: Vec<HeterogeneousBranchSlot<'_>> = lock_states
            .iter_mut()
            .zip(lock_logits.iter_mut())
            .enumerate()
            .map(|(branch_idx, (st, out_logits))| {
                let pos = u32::try_from(st.step).expect("step fits u32");
                let tok = base_tok + u32::try_from(branch_idx).expect("branch fits u32");
                HeterogeneousBranchSlot {
                    branch_idx,
                    token: tok,
                    pos_offset: pos,
                    seq_len: pos,
                    state: st,
                    out_logits,
                }
            })
            .collect();
        let metrics = decode_step_heterogeneous_lockstep(
            &model,
            &mut slots,
            PositionVectorMode::HeterogeneousVector,
        )?;
        assert_eq!(metrics.execution, LockstepExecution::BatchedGpuAllWeights);
        assert_eq!(lockstep_scratch_allocations_total(), 1);

        for (slot_i, (ser_state, ser_out)) in serial_states
            .iter_mut()
            .zip(serial_logits.iter_mut())
            .enumerate()
        {
            let tok = base_tok + u32::try_from(slot_i).expect("slot fits u32");
            decode_step(&model, tok, ser_state, ser_out)?;
            let got = lock_logits.get(slot_i).expect("slot logits exist");
            let diff = f64::from(max_abs_diff(got, ser_out));
            assert!(
                diff <= TOL_QMV_CPU_GPU_F32,
                "warm-up step {step_idx} slot {slot_i}: lockstep vs serial max abs diff {diff} > {TOL_QMV_CPU_GPU_F32}"
            );
        }
    }

    // Steady-state measurement: pre-built slot slice & pos_offsets array, zero heap allocations
    // allowed inside `decode_step_heterogeneous_lockstep_gpu` across consecutive MoE decode steps.
    let mut steady_allocs_total = 0usize;
    let mut slot_buf_0 = lock_logits.remove(0);
    let mut slot_buf_1 = lock_logits.remove(0);
    let mut slot_buf_2 = lock_logits.remove(0);
    let (head_state, tail_states) = lock_states.split_at_mut(1);
    let (mid_state, last_state) = tail_states.split_at_mut(1);
    let st0 = head_state.first_mut().expect("slot 0 state");
    let st1 = mid_state.first_mut().expect("slot 1 state");
    let st2 = last_state.first_mut().expect("slot 2 state");

    for step_idx in 0..STEADY_STATE_STEPS {
        let base_tok = TOKEN_BASE_OFFSET
            + (u32::try_from(step_idx + WARMUP_STEPS).expect("step fits u32") * 5) % TOKEN_MODULO;
        let p0 = u32::try_from(st0.step).expect("step fits u32");
        let p1 = u32::try_from(st1.step).expect("step fits u32");
        let p2 = u32::try_from(st2.step).expect("step fits u32");
        let pos_offsets = [p0, p1, p2];

        let mut stack_slots = [
            HeterogeneousBranchSlot {
                branch_idx: 0,
                token: base_tok,
                pos_offset: p0,
                seq_len: p0,
                state: st0,
                out_logits: slot_buf_0.as_mut_slice(),
            },
            HeterogeneousBranchSlot {
                branch_idx: 1,
                token: base_tok + 1,
                pos_offset: p1,
                seq_len: p1,
                state: st1,
                out_logits: slot_buf_1.as_mut_slice(),
            },
            HeterogeneousBranchSlot {
                branch_idx: 2,
                token: base_tok + 2,
                pos_offset: p2,
                seq_len: p2,
                state: st2,
                out_logits: slot_buf_2.as_mut_slice(),
            },
        ];

        CountingAllocator::reset_and_enable_tracking();
        let step_res =
            decode_step_heterogeneous_lockstep_gpu(&model, &mut stack_slots, &pos_offsets);
        let step_allocs = CountingAllocator::disable_and_take_allocs();
        step_res?;
        steady_allocs_total = steady_allocs_total.saturating_add(step_allocs);
        assert_eq!(
            step_allocs, 0,
            "steady-state lockstep GPU step {step_idx} allocated {step_allocs} times (expected 0)"
        );
        assert_eq!(lockstep_scratch_allocations_total(), 1);

        let got_slices: [&[f32]; LOCKSTEP_SLOTS_M] = [&slot_buf_0, &slot_buf_1, &slot_buf_2];
        for (slot_i, (ser_state, ser_out)) in serial_states
            .iter_mut()
            .zip(serial_logits.iter_mut())
            .enumerate()
        {
            let tok = base_tok + u32::try_from(slot_i).expect("slot fits u32");
            decode_step(&model, tok, ser_state, ser_out)?;
            let got = got_slices.get(slot_i).expect("got slice");
            let diff = f64::from(max_abs_diff(got, ser_out));
            assert!(
                diff <= TOL_QMV_CPU_GPU_F32,
                "steady step {step_idx} slot {slot_i}: lockstep vs serial max abs diff {diff} > {TOL_QMV_CPU_GPU_F32}"
            );
        }
    }

    assert_eq!(steady_allocs_total, 0);
    for (slot_i, (lock_st, ser_st)) in [st0, st1, st2]
        .into_iter()
        .zip(serial_states.iter())
        .enumerate()
    {
        assert_eq!(
            lock_st.model_state.prev_topk, ser_st.model_state.prev_topk,
            "slot {slot_i}: prev_topk routing history must match serial decode"
        );
        assert_eq!(
            lock_st.model_state.prev_prev_topk, ser_st.model_state.prev_prev_topk,
            "slot {slot_i}: prev_prev_topk routing history must match serial decode"
        );
    }

    set_decode_replay_enabled(true);
    Ok(())
}
