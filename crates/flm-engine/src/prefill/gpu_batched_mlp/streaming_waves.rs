//! Windowed CSR streaming MoE prefill wave execution and async repair overlap (`L83.A.7` / `L100.D.1`).

use flm_common::{ExpertId, LayerIdx};
use flm_model::{model::graph_weights::MoeWeights, modules::MoeBlock};
use gpu_compute::CommandStream;

use super::{
    GpuChunkExecEnv, GpuPrefillScratch, execute_streaming_moe_without_coordinator,
    record_layer_mlp_plan_and_dispatch_groups,
    routed_window::{
        RoutedWindowMoeTarget, prepare_streaming_moe_plan, readback_moe_router_indices,
        record_final_combine_and_residual, record_token_shared_experts,
        record_window_routed_experts_for_tokens,
    },
    submit_wait_reset,
};
use crate::{
    decode::helpers::map_compute_error,
    prefill::{
        gpu_batched::{GpuPrefillTraceEvent, record_gpu_prefill_trace_event},
        release_transient_slot_pins,
    },
    state::SessionState,
};

fn sync_residency(
    dst: &mut Option<flm_stream::ResidencyManager>,
    src: &flm_stream::ResidencyManager,
) {
    match dst {
        Some(existing) => existing.clone_from(src),
        None => *dst = Some(src.clone()),
    }
}

fn update_streaming_window_pins(
    state: &mut SessionState,
    idx: LayerIdx,
    experts: &[ExpertId],
    pin: bool,
) -> flm_common::Result<()> {
    let layer_idx = idx.get();
    let Some(coord) = state.coordinator.as_mut() else {
        return Err(flm_common::Error::Compute(format!(
            "missing coordinator in update_streaming_window_pins (layer {layer_idx})"
        )));
    };
    if pin {
        coord.pin_window_experts(idx, experts);
    } else {
        coord.unpin_window_experts(idx, experts);
    }
    sync_residency(&mut state.residency, coord.residency());
    Ok(())
}

fn begin_streaming_window_repairs(
    state: &mut SessionState,
    idx: LayerIdx,
    window: &[ExpertId],
    window_idx: usize,
) -> flm_common::Result<Option<flm_stream::PendingLayerRepair>> {
    let layer_idx = idx.get();
    let Some(coord) = state.coordinator.as_mut() else {
        return Err(flm_common::Error::Compute(format!(
            "missing coordinator in begin_streaming_window_repairs (layer {layer_idx}, window {window_idx})"
        )));
    };
    let pending = coord.begin_window_repairs(idx, window).map_err(|e| {
        flm_common::Error::Compute(format!("begin_window_repairs w={window_idx}: {e}"))
    })?;
    sync_residency(&mut state.residency, coord.residency());
    record_gpu_prefill_trace_event(GpuPrefillTraceEvent::WindowTicketsSubmitted {
        layer_idx,
        window_idx,
        tickets_submitted: pending.repair_count,
    });
    Ok(Some(pending))
}

fn complete_streaming_window_repairs(
    state: &mut SessionState,
    layer_idx: usize,
    window_idx: usize,
    pending: &flm_stream::PendingLayerRepair,
) -> flm_common::Result<()> {
    let Some(coord) = state.coordinator.as_mut() else {
        tracing::error!(
            layer_idx,
            window_idx,
            "Missing PrefetchCoordinator while completing prefill window repairs"
        );
        return Err(flm_common::Error::Compute(format!(
            "missing coordinator in complete_layer_repairs (layer {layer_idx}, window {window_idx})"
        )));
    };
    coord.complete_layer_repairs(pending).map_err(|e| {
        flm_common::Error::Compute(format!("complete_layer_repairs w={window_idx}: {e}"))
    })?;
    sync_residency(&mut state.residency, coord.residency());
    record_gpu_prefill_trace_event(GpuPrefillTraceEvent::WindowTicketsWaited {
        layer_idx,
        window_idx,
    });
    Ok(())
}

struct StreamingMissLoopCtx<'a> {
    idx: LayerIdx,
    moe: &'a MoeBlock,
    moe_weights: &'a MoeWeights,
    miss_windows: &'a [Vec<ExpertId>],
    avail_slots: usize,
}

fn execute_streaming_miss_windows(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    state: &mut SessionState,
    scratch: &GpuPrefillScratch,
    ctx: &StreamingMissLoopCtx<'_>,
    mut current_pending: Option<flm_stream::PendingLayerRepair>,
) -> flm_common::Result<()> {
    let (model, layer_idx) = (env.model, ctx.idx.get());
    for (m_idx, miss_window) in ctx.miss_windows.iter().enumerate() {
        let window_idx = m_idx + 1;
        if let Some(pending) = current_pending.take() {
            complete_streaming_window_repairs(state, layer_idx, window_idx, &pending)?;
        }
        record_window_routed_experts_for_tokens(
            cmd,
            env,
            state,
            scratch,
            RoutedWindowMoeTarget {
                idx: ctx.idx,
                moe: ctx.moe,
                moe_weights: ctx.moe_weights,
                window_experts: miss_window,
            },
        )?;
        if m_idx + 1 == ctx.miss_windows.len() {
            record_final_combine_and_residual(cmd, env, scratch, ctx.moe, ctx.moe_weights)?;
        }
        let next_miss_opt = ctx.miss_windows.get(m_idx + 1);
        let can_overlap_next = next_miss_opt
            .is_some_and(|nm| miss_window.len().saturating_add(nm.len()) <= ctx.avail_slots);
        if can_overlap_next && let Some(next_miss) = next_miss_opt {
            current_pending =
                begin_streaming_window_repairs(state, ctx.idx, next_miss, window_idx + 1)?;
        }
        record_gpu_prefill_trace_event(GpuPrefillTraceEvent::WindowFinishDispatchRecorded {
            layer_idx,
            window_idx,
            num_experts: miss_window.len(),
        });
        crate::inc_prefill_host_syncs();
        cmd.submit_async()
            .map_err(|e| map_compute_error(model, &e))?;
        cmd.wait().map_err(|e| map_compute_error(model, &e))?;
        cmd.reset().map_err(|e| map_compute_error(model, &e))?;
        update_streaming_window_pins(state, ctx.idx, miss_window, false)?;
        if !can_overlap_next && let Some(next_miss) = next_miss_opt {
            current_pending =
                begin_streaming_window_repairs(state, ctx.idx, next_miss, window_idx + 1)?;
        }
    }
    Ok(())
}

pub(in crate::prefill) fn execute_streaming_moe_waves(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    state: &mut SessionState,
    scratch: &mut GpuPrefillScratch,
    idx: LayerIdx,
    moe: &MoeBlock,
    moe_weights: &MoeWeights,
) -> flm_common::Result<()> {
    let (model, layer_idx) = (env.model, idx.get());
    let _mlp_plan = record_layer_mlp_plan_and_dispatch_groups(
        state,
        idx,
        env.m_len,
        moe.shared_gate_proj.group_size,
        env.cached_layer_plans,
    );
    let (active_experts, unique_u32) =
        readback_moe_router_indices(env, state, scratch, layer_idx, moe.top_k)?;
    if state.coordinator.is_none() {
        return execute_streaming_moe_without_coordinator(
            cmd,
            env,
            state,
            scratch,
            RoutedWindowMoeTarget {
                idx,
                moe,
                moe_weights,
                window_experts: &[],
            },
            &unique_u32,
        );
    }
    let (plan, avail_slots) = prepare_streaming_moe_plan(state, idx, &active_experts)?;
    let first_miss_len = plan.miss_windows.first().map_or(0, Vec::len);
    let max_concurrent_resident = avail_slots.saturating_sub(first_miss_len).max(1);
    let overflow_split = plan
        .resident_hits
        .len()
        .saturating_sub(max_concurrent_resident);
    let (overflow_resident, main_resident) = plan.resident_hits.split_at(overflow_split);

    for sub_batch in overflow_resident.chunks(max_concurrent_resident) {
        update_streaming_window_pins(state, idx, sub_batch, true)?;
        record_window_routed_experts_for_tokens(
            cmd,
            env,
            state,
            scratch,
            RoutedWindowMoeTarget {
                idx,
                moe,
                moe_weights,
                window_experts: sub_batch,
            },
        )?;
        submit_wait_reset(cmd, model)?;
        update_streaming_window_pins(state, idx, sub_batch, false)?;
    }

    update_streaming_window_pins(state, idx, main_resident, true)?;
    record_token_shared_experts(cmd, env, state, idx, scratch, moe, moe_weights)?;
    record_window_routed_experts_for_tokens(
        cmd,
        env,
        state,
        scratch,
        RoutedWindowMoeTarget {
            idx,
            moe,
            moe_weights,
            window_experts: main_resident,
        },
    )?;
    if plan.miss_windows.is_empty() {
        record_final_combine_and_residual(cmd, env, scratch, moe, moe_weights)?;
        tracing::debug!(
            layer_idx,
            resident_hits = plan.resident_hits.len(),
            avail_slots,
            "GPU batched MoE prefill wave completed in window 0 with zero miss windows"
        );
    } else {
        tracing::debug!(
            layer_idx,
            resident_hits = plan.resident_hits.len(),
            miss_windows = plan.miss_windows.len(),
            avail_slots,
            "GPU batched MoE prefill wave dispatched window 0; streaming remaining miss windows"
        );
    }

    let can_overlap_w1 = main_resident.len().saturating_add(first_miss_len) <= avail_slots;
    let mut current_pending = can_overlap_w1
        .then(|| plan.miss_windows.first())
        .flatten()
        .map(|first_miss| begin_streaming_window_repairs(state, idx, first_miss, 1))
        .transpose()?
        .flatten();
    record_gpu_prefill_trace_event(GpuPrefillTraceEvent::WindowFinishDispatchRecorded {
        layer_idx,
        window_idx: 0,
        num_experts: plan.resident_hits.len(),
    });
    crate::inc_prefill_host_syncs();
    cmd.submit_async()
        .map_err(|e| map_compute_error(model, &e))?;
    cmd.wait().map_err(|e| map_compute_error(model, &e))?;
    cmd.reset().map_err(|e| map_compute_error(model, &e))?;
    update_streaming_window_pins(state, idx, main_resident, false)?;
    if !can_overlap_w1 && let Some(first_miss) = plan.miss_windows.first() {
        current_pending = begin_streaming_window_repairs(state, idx, first_miss, 1)?;
    }

    execute_streaming_miss_windows(
        cmd,
        env,
        state,
        scratch,
        &StreamingMissLoopCtx {
            idx,
            moe,
            moe_weights,
            miss_windows: &plan.miss_windows,
            avail_slots,
        },
        current_pending,
    )?;
    release_transient_slot_pins(state);
    Ok(())
}
