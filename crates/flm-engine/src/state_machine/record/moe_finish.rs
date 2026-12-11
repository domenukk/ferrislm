//! `MoE` finish recording (`record_moe_finish_inline`, `record_moe_finish_step`) and discrete-GPU
//! `GTT` command-buffer slice flushing for [`DecodeStateMachine`].

use flm_common::LayerIdx;
use flm_model::model::SlotChunkBinding;

use super::prerecord::{copy_prev_token_topk_if_prerouter, sync_canonical_router_indices};
use crate::{
    decode::helpers::{MAX_STACK_ROUTER_READBACK, forward_params, map_compute_error},
    state::GpuDecodeState,
    state_machine::{
        machine::DecodeStateMachine,
        slots::{
            ScopedSlotWindowSlices, populate_multi_chunk_bindings, resolve_slot_binding,
            resolve_slot_window,
        },
    },
};

impl DecodeStateMachine<'_> {
    /// Flushes `cmd_stream` (`submit_and_wait` + `reset`, incrementing `self.submissions`) when
    /// discrete-GPU `GTT` spillover slicing is active and `max_layers` have accumulated since the
    /// last submission.
    ///
    /// No-op when `is_last` (the final layer submits immediately with head/sampling) or when
    /// `self.gtt_max_layers_per_submit` is `None`.
    pub(super) fn maybe_flush_discrete_gtt_slice(
        &mut self,
        is_last: bool,
    ) -> flm_common::Result<()> {
        if is_last {
            self.gtt_layers_since_submit = 0;
            return Ok(());
        }
        let Some(max_layers) = self.gtt_max_layers_per_submit else {
            return Ok(());
        };
        self.gtt_layers_since_submit = self.gtt_layers_since_submit.saturating_add(1);
        if self.gtt_layers_since_submit < max_layers {
            return Ok(());
        }
        let cmd = self.cmd_stream.as_mut().ok_or_else(|| {
            flm_common::Error::Compute(
                "Missing owned CommandStream during discrete GTT slice flush".to_owned(),
            )
        })?;
        Self::submit_cmd_stream_ordered(self.model, cmd)?;
        cmd.wait()
            .map_err(|err| map_compute_error(self.model, &err))?;
        Self::clear_unretired_timeline_wait();
        if let Some(profiler) = &self.profiler {
            match cmd.timestamp_results_ms() {
                Ok(results) => profiler.accumulate_command_results(&results),
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "Failed to query GPU timestamps during discrete GTT slice flush"
                    );
                }
            }
        }
        cmd.reset()
            .map_err(|err| map_compute_error(self.model, &err))?;
        self.submissions = self.submissions.saturating_add(1);
        self.fences = self.fences.saturating_add(1);
        self.gtt_layers_since_submit = 0;
        Ok(())
    }

    /// Record MoE finish dispatches inline on `cmd_stream` without resetting or waiting (`miss_mask == 0`, `L75.H.1`, `L83.A.4`).
    pub(crate) fn record_moe_finish_inline(
        &mut self,
        gpu: &GpuDecodeState,
        layer_idx: LayerIdx,
        is_last: bool,
    ) -> flm_common::Result<()> {
        let shared_pre_dispatched = core::mem::replace(&mut self.router_shared_overlapped, false);
        {
            let scoped_slices = ScopedSlotWindowSlices::new(self.state, layer_idx);
            let mut chunk_bindings = ScopedSlotWindowSlices::empty_bindings(gpu);
            let slot_pool =
                scoped_slices.resolve_binding(self.state, gpu, layer_idx, &mut chunk_bindings);
            let indices_binding: &dyn gpu_compute::Binding = if slot_pool.is_some() {
                &gpu.router_slots_buf
            } else {
                &gpu.router.indices
            };
            let params_finish = forward_params(
                gpu,
                &self.state.model_state,
                self.model.hidden_clip,
                slot_pool,
                self.profiler.as_ref(),
            );
            let cmd = self.cmd_stream.as_mut().ok_or_else(|| {
                flm_common::Error::Compute(
                    "Missing owned CommandStream in record_moe_finish_inline".to_owned(),
                )
            })?;
            if shared_pre_dispatched {
                self.model
                    .record_layer_routed_moe_finish_with_expert_indices(
                        cmd,
                        &params_finish,
                        layer_idx,
                        (indices_binding, &gpu.router.indices),
                        &gpu.router.weights,
                    )?;
            } else {
                self.model.record_layer_moe_finish_with_expert_indices(
                    cmd,
                    &params_finish,
                    layer_idx,
                    (indices_binding, &gpu.router.indices),
                    &gpu.router.weights,
                )?;
            }
            if is_last {
                copy_prev_token_topk_if_prerouter(self.model, cmd, gpu)?;
                if !self.output.is_prefill_intermediate() {
                    Self::record_head_for_inline_sampling(
                        self.model,
                        &self.state.model_state,
                        self.profiler.as_ref(),
                        cmd,
                        gpu,
                    )?;
                }
            }
        }
        if is_last {
            if !self.output.is_prefill_intermediate() {
                self.record_inline_gpu_sampling(gpu)?;
            }
            let cmd = self.cmd_stream.as_mut().ok_or_else(|| {
                flm_common::Error::Compute(
                    "Missing owned CommandStream in record_moe_finish_inline".to_owned(),
                )
            })?;
            if self.replace_layers_mask != 0 || self.replace_head_predictions_mask != 0 {
                cmd.barrier(gpu_compute::Stage::Transfer, gpu_compute::Stage::Host)
                    .map_err(|err| map_compute_error(self.model, &err))?;
            }
            Self::submit_cmd_stream_ordered(self.model, cmd)?;
            self.submissions = self.submissions.saturating_add(1);
            self.gtt_layers_since_submit = 0;
        }
        Ok(())
    }

    pub(crate) fn record_moe_finish_step(
        &mut self,
        gpu: &GpuDecodeState,
        layer_idx: LayerIdx,
        is_last: bool,
        mapped_slots: &[u32],
    ) -> flm_common::Result<()> {
        let shared_already_dispatched =
            core::mem::replace(&mut self.shared_expert_dispatched, false);
        let shared_pre_dispatched = core::mem::replace(&mut self.router_shared_overlapped, false);
        {
            let mut single_arena_slice = None;
            let mut stack_chunk_slices: [Option<gpu_compute::TypedSlice<'_, u8>>;
                MAX_STACK_ROUTER_READBACK] = Default::default();
            let dummy_arena: &dyn gpu_compute::Binding = &gpu.expert_to_slot_buf;
            let mut stack_chunk_bindings = [SlotChunkBinding {
                chunk_idx: 0,
                arena: dummy_arena,
                window_base_slot: 0,
                window_slot_count: 0,
            }; MAX_STACK_ROUTER_READBACK];
            let mut num_active_chunks = 0usize;
            if let Some(pool) = self.state.slot_pool() {
                let window = resolve_slot_window(self.state, layer_idx);
                let any_outside_window = mapped_slots.iter().any(|&s| {
                    let slot = s as usize;
                    slot < window.base.get()
                        || slot >= window.base.get().saturating_add(window.count)
                });
                let window_res = if any_outside_window {
                    Err(flm_stream::StreamError::IoTask(
                        "mapped slot outside single window".to_owned(),
                    ))
                } else {
                    pool.window_slice(window.base, window.count)
                };
                match window_res {
                    Ok(slice) => {
                        single_arena_slice = Some(slice);
                    }
                    Err(window_err)
                        if pool.num_chunks() > 1 || pool.total_slots() > window.count =>
                    {
                        tracing::trace!(error = %window_err, "window_slice spans multiple chunks; populating multi-chunk bindings");
                        num_active_chunks = populate_multi_chunk_bindings(
                            pool.as_ref(),
                            mapped_slots,
                            dummy_arena,
                            &mut stack_chunk_slices,
                            &mut stack_chunk_bindings,
                        )?;
                        for (slice_opt, binding) in stack_chunk_slices
                            .iter()
                            .zip(stack_chunk_bindings.iter_mut())
                            .take(num_active_chunks)
                        {
                            if let Some(slice) = slice_opt {
                                binding.arena = slice;
                            }
                        }
                    }
                    Err(flm_stream::StreamError::HostOnlyStorage)
                        if self.model.expert_store.is_none() =>
                    {
                        tracing::trace!("Host-only SlotPool; executing static device MoE weights");
                    }
                    Err(err) => {
                        return Err(flm_common::Error::Compute(format!(
                            "Failed to slice SlotPool arena window: {err}"
                        )));
                    }
                }
            }
            let chunk_bindings = if single_arena_slice.is_some() {
                &[][..]
            } else {
                stack_chunk_bindings
                    .get(..num_active_chunks)
                    .unwrap_or(&stack_chunk_bindings)
            };
            let slot_pool = resolve_slot_binding(
                self.state,
                gpu,
                layer_idx,
                single_arena_slice.as_ref(),
                chunk_bindings,
            );
            if self.model.expert_store.is_some() && slot_pool.is_none() {
                return Err(flm_common::Error::Compute(
                    "Streaming MoE model requires an active SlotPool binding on SessionState"
                        .to_owned(),
                ));
            }
            let params_finish = forward_params(
                gpu,
                &self.state.model_state,
                self.model.hidden_clip,
                slot_pool,
                self.profiler.as_ref(),
            );
            let cmd = self
                .cmd_stream
                .as_mut()
                .ok_or_else(|| flm_common::Error::Compute("Missing CommandStream".to_owned()))?;
            cmd.reset()
                .map_err(|err| map_compute_error(self.model, &err))?;
            if slot_pool.is_some() {
                sync_canonical_router_indices(self.model, &self.state.model_state, gpu, layer_idx)?;
            }
            if shared_already_dispatched {
                let use_ordered = core::mem::replace(&mut self.use_ordered_split_combine, false);
                if self.miss_expert_count > 0 {
                    if let Some(s_slice) = self.miss_slots.get(..self.miss_expert_count) {
                        gpu.router_missing_indices
                            .write(s_slice)
                            .map_err(|err| map_compute_error(self.model, &err))?;
                    }
                    if !use_ordered
                        && let Some(w_slice) = self.miss_weights.get(..self.miss_expert_count)
                    {
                        gpu.router_missing_weights
                            .write(w_slice)
                            .map_err(|err| map_compute_error(self.model, &err))?;
                    }
                }
                cmd.barrier(gpu_compute::Stage::Host, gpu_compute::Stage::Compute)
                    .map_err(|err| map_compute_error(self.model, &err))?;
                if use_ordered {
                    self.model.record_layer_missing_routed_moe_finish_ordered(
                        cmd,
                        &params_finish,
                        &flm_model::model::record::OrderedMissingRoutedMoeArgs {
                            layer_idx,
                            indices: &gpu.router_missing_indices,
                            ordered_indices: &gpu.router.indices,
                            ordered_router_weights: &gpu.router.weights,
                            resident_count: self.resident_expert_count,
                            missing_count: self.miss_expert_count,
                            row_perm_nibbles: self.row_perm_nibbles,
                        },
                    )?;
                } else {
                    self.model
                        .record_layer_missing_routed_moe_finish_with_expert_indices(
                            cmd,
                            &params_finish,
                            &flm_model::model::record::MissingRoutedMoeArgs {
                                layer_idx,
                                indices: &gpu.router_missing_indices,
                                router_weights: &gpu.router_missing_weights,
                                resident_count: self.resident_expert_count,
                                missing_count: self.miss_expert_count,
                            },
                            (&gpu.router.indices, &gpu.router.weights),
                        )?;
                }
            } else {
                cmd.barrier(gpu_compute::Stage::Host, gpu_compute::Stage::Compute)
                    .map_err(|err| map_compute_error(self.model, &err))?;
                let indices_binding: &dyn gpu_compute::Binding = if slot_pool.is_some() {
                    &gpu.router_slots_buf
                } else {
                    &gpu.router.indices
                };
                if shared_pre_dispatched {
                    self.model
                        .record_layer_routed_moe_finish_with_expert_indices(
                            cmd,
                            &params_finish,
                            layer_idx,
                            (indices_binding, &gpu.router.indices),
                            &gpu.router.weights,
                        )?;
                } else {
                    self.model.record_layer_moe_finish_with_expert_indices(
                        cmd,
                        &params_finish,
                        layer_idx,
                        (indices_binding, &gpu.router.indices),
                        &gpu.router.weights,
                    )?;
                }
            }
            if is_last {
                copy_prev_token_topk_if_prerouter(self.model, cmd, gpu)?;
                if !self.output.is_prefill_intermediate() {
                    Self::record_head_for_inline_sampling(
                        self.model,
                        &self.state.model_state,
                        self.profiler.as_ref(),
                        cmd,
                        gpu,
                    )?;
                }
            }
        }
        if is_last && !self.output.is_prefill_intermediate() {
            self.record_inline_gpu_sampling(gpu)?;
        }
        self.gtt_layers_since_submit = 0;
        self.submit_or_rotate_moe_finish_step(is_last)
    }
}
