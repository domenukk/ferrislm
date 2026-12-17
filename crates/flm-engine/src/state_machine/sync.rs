//! Synchronization and suspension methods for decode state machine (`docs/design/browser_e2e.md` §8.3–8.4, L67.2.3, L67.2.4).

use std::{cell::RefCell, sync::Arc};

use flm_common::LayerIdx;

use crate::{
    decode::helpers::{
        MAX_STACK_ROUTER_READBACK, map_compute_error, mark_cmd_stream_idle, poll_ticket_blocking,
    },
    state_machine::{
        adapter::{GpuCompletion, NativePollCompletion},
        machine::DecodeStateMachine,
    },
};

#[derive(Default)]
struct TimelineStepState {
    pending_timeline_wait: Option<(u64, u64)>,
    unretired_timeline_wait: Option<(u64, u64)>,
    staged_window_lut_entries: Vec<(LayerIdx, u32, flm_common::SlotId)>,
    in_flight_streams: Vec<gpu_compute::CommandStream>,
}

impl TimelineStepState {
    const fn new() -> Self {
        Self {
            pending_timeline_wait: None,
            unretired_timeline_wait: None,
            staged_window_lut_entries: Vec::new(),
            in_flight_streams: Vec::new(),
        }
    }
}

thread_local! {
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static TIMELINE_STEP_STATE: RefCell<TimelineStepState> =
        const { RefCell::new(TimelineStepState::new()) };
}

const ROUTER_POLL_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(500);
const ROUTER_MAILBOX_SPIN_BUDGET: std::time::Duration = std::time::Duration::from_micros(350);
const ROUTER_MAILBOX_SPIN_CHECK_STRIDE: u32 = 32;
const MAX_RECYCLED_CMD_STREAMS: usize = 128;

impl DecodeStateMachine<'_> {
    pub(crate) fn reset_timeline_step_waits() {
        TIMELINE_STEP_STATE.with_borrow_mut(|s| {
            s.pending_timeline_wait = None;
            s.unretired_timeline_wait = None;
            s.staged_window_lut_entries.clear();
        });
    }
    #[must_use]
    pub(crate) fn has_upload_timeline_gate(&self) -> bool {
        let pool_supports_gate = self
            .state
            .slot_pool
            .as_ref()
            .is_some_and(|sp| sp.supports_upload_timeline_gate());
        if !pool_supports_gate {
            return false;
        }
        self.state
            .io_pool
            .as_ref()
            .and_then(|p| p.upload_gate())
            .is_some()
            || self
                .state
                .coordinator()
                .and_then(|c| c.io_pool())
                .and_then(|p| p.upload_gate())
                .is_some()
    }

    pub(crate) fn stage_timeline_repair(
        &mut self,
        layer_idx: LayerIdx,
        topk_indices: &[u32],
        pending: &flm_stream::PendingLayerRepair,
    ) -> flm_common::Result<()> {
        let io_pool = self
            .state
            .io_pool
            .clone()
            .or_else(|| self.state.coordinator().and_then(|c| c.io_pool().cloned()));
        let Some(pool) = io_pool else {
            return Ok(());
        };
        let Some(gate) = pool.upload_gate() else {
            return Ok(());
        };
        let sem_handle = gate.raw_handle();

        if self.model.expert_store.is_none()
            && let Some(slot_pool) = self.state.slot_pool.as_ref()
            && let Some(layer) = self.model.layers.get(layer_idx.get())
            && let flm_model::model::MlpModule::Moe(moe) = &layer.mlp
            && let Some(slots) = pending.resolved_slots.get(..pending.slot_count)
        {
            for (&slot_id, &idx) in slots.iter().zip(topk_indices.iter()) {
                if let Some(expert) = moe.experts.get(idx as usize) {
                    let written = expert.write_into_slot(slot_pool.as_ref(), slot_id)?;
                    tracing::trace!(
                        slot = slot_id.get(),
                        written,
                        "Wrote synthetic expert bundle to slot"
                    );
                }
            }
        }

        let target_val = if let Some(coord) = self.state.coordinator_mut() {
            coord
                .stage_timeline_pending_repairs(pending)
                .map_err(|err| {
                    flm_common::Error::Compute(format!("Timeline repair staging failed: {err}"))
                })?
        } else {
            let slot_bytes = self
                .state
                .slot_pool()
                .map_or(0u64, |p| p.slot_bytes() as u64);
            if let Some(residency) = self.state.residency_mut()
                && let Some(tickets) = pending.repair_tickets.get(..pending.repair_count)
            {
                residency.metrics_mut().sync_repairs += tickets.len() as u64;
                residency.metrics_mut().bytes_loaded +=
                    (tickets.len() as u64).saturating_mul(slot_bytes);
                for &ticket in tickets {
                    residency.complete_ticket(ticket);
                }
            }
            pool.last_timeline_target()
        };

        if target_val > 0 {
            TIMELINE_STEP_STATE.with_borrow_mut(|s| {
                let next_val = match s.pending_timeline_wait {
                    Some((prev_sem, prev_val)) if prev_sem == sem_handle => {
                        prev_val.max(target_val)
                    }
                    _ => target_val,
                };
                s.pending_timeline_wait = Some((sem_handle, next_val));
            });
        }
        Ok(())
    }

    pub(crate) fn take_pending_timeline_wait() -> Option<(u64, u64)> {
        TIMELINE_STEP_STATE.with_borrow_mut(|s| s.pending_timeline_wait.take())
    }

    pub(crate) fn set_unretired_timeline_wait(sem_handle: u64, wait_value: u64) {
        TIMELINE_STEP_STATE.with_borrow_mut(|s| {
            s.unretired_timeline_wait = Some((sem_handle, wait_value));
        });
    }

    pub(crate) fn clear_unretired_timeline_wait() {
        TIMELINE_STEP_STATE.with_borrow_mut(|s| {
            s.unretired_timeline_wait = None;
            s.staged_window_lut_entries.clear();
        });
    }

    pub(crate) fn push_staged_window_lut_entry(
        layer: LayerIdx,
        expert_id: u32,
        slot_id: flm_common::SlotId,
    ) {
        TIMELINE_STEP_STATE.with_borrow_mut(|s| {
            s.staged_window_lut_entries
                .retain(|&(l, e, sl)| sl != slot_id && !(l == layer && e == expert_id));
            s.staged_window_lut_entries
                .push((layer, expert_id, slot_id));
        });
    }

    pub(crate) fn with_staged_window_lut_entries<R>(
        f: impl FnOnce(&[(LayerIdx, u32, flm_common::SlotId)]) -> R,
    ) -> R {
        TIMELINE_STEP_STATE.with_borrow(|s| f(&s.staged_window_lut_entries))
    }

    pub(crate) fn submit_cmd_stream_ordered(
        model: &flm_model::model::Model,
        cmd: &mut gpu_compute::CommandStream,
    ) -> flm_common::Result<()> {
        let active_wait = TIMELINE_STEP_STATE.with_borrow_mut(|s| {
            let merged = match (s.pending_timeline_wait.take(), s.unretired_timeline_wait) {
                (Some((p_sem, p_val)), Some((u_sem, u_val))) if p_sem == u_sem => {
                    Some((p_sem, p_val.max(u_val)))
                }
                (Some(pending), _) => Some(pending),
                (None, unretired) => unretired,
            };
            s.unretired_timeline_wait = merged;
            merged
        });
        if let Some((sem_handle, wait_value)) = active_wait {
            cmd.submit_async_waiting_on_timeline(sem_handle, wait_value)
                .map_err(|err| map_compute_error(model, &err))
        } else {
            cmd.submit_async()
                .map_err(|err| map_compute_error(model, &err))
        }
    }

    fn try_retire_submitted_cmd_stream_nonblocking(
        &mut self,
        allow_rotate_on_incomplete: bool,
        has_timeline_gate: bool,
    ) -> flm_common::Result<bool> {
        if !allow_rotate_on_incomplete {
            return Ok(false);
        }
        if has_timeline_gate {
            self.rotate_in_flight_streams()?;
            Self::clear_unretired_timeline_wait();
            return Ok(true);
        }
        if let Some(cmd) = self.cmd_stream.as_mut() {
            cmd.wait()
                .map_err(|err| map_compute_error(self.model, &err))?;
            if let Some(profiler) = &self.profiler {
                match cmd.timestamp_results_ms() {
                    Ok(results) => profiler.accumulate_command_results(&results),
                    Err(err) => {
                        tracing::warn!(
                            error = %err,
                            "Failed to query intermediate GPU timestamps"
                        );
                    }
                }
            }
        }
        Self::clear_unretired_timeline_wait();
        Ok(true)
    }

    fn retire_submitted_cmd_stream_blocking(&mut self) -> flm_common::Result<()> {
        if self.has_upload_timeline_gate() {
            self.per_layer_waits = self.per_layer_waits.saturating_add(1);
        }
        {
            let cmd = self.cmd_stream.as_mut().ok_or_else(|| {
                flm_common::Error::Compute(
                    "Missing owned CommandStream in wait_routing_sync".to_owned(),
                )
            })?;
            cmd.wait()
                .map_err(|err| map_compute_error(self.model, &err))?;
            Self::clear_unretired_timeline_wait();
            if let Some(profiler) = &self.profiler {
                match cmd.timestamp_results_ms() {
                    Ok(results) => profiler.accumulate_command_results(&results),
                    Err(err) => {
                        tracing::warn!(
                            error = %err,
                            "Failed to query intermediate GPU timestamps"
                        );
                    }
                }
            }
        }
        self.retire_in_flight_streams_into_pool()
    }

    fn acquire_recording_stream(&mut self) -> flm_common::Result<gpu_compute::CommandStream> {
        while let Some(mut recycled) = self.state.cmd_recycled_pool.pop() {
            if Arc::ptr_eq(recycled.device(), &self.model.context) {
                recycled
                    .reset()
                    .map_err(|err| map_compute_error(self.model, &err))?;
                return Ok(recycled);
            }
        }
        gpu_compute::CommandStream::recording(Arc::clone(&self.model.context))
            .map_err(|err| map_compute_error(self.model, &err))
    }

    pub(crate) fn rotate_in_flight_streams(&mut self) -> flm_common::Result<()> {
        let mut new_primary = self.acquire_recording_stream()?;
        new_primary
            .barrier(gpu_compute::Stage::Host, gpu_compute::Stage::Compute)
            .map_err(|err| map_compute_error(self.model, &err))?;
        let new_secondary = self.acquire_recording_stream()?;
        let old_primary = self.cmd_stream.replace(new_primary);
        let old_secondary = self.cmd_secondary.replace(new_secondary);
        TIMELINE_STEP_STATE.with_borrow_mut(|s| {
            if let Some(p) = old_primary {
                s.in_flight_streams.push(p);
            }
            if let Some(sec) = old_secondary {
                s.in_flight_streams.push(sec);
            }
        });
        Ok(())
    }

    pub(crate) fn retire_in_flight_streams_into_pool(&mut self) -> flm_common::Result<()> {
        let streams =
            TIMELINE_STEP_STATE.with_borrow_mut(|s| core::mem::take(&mut s.in_flight_streams));
        for mut stream in streams {
            stream
                .wait()
                .map_err(|err| map_compute_error(self.model, &err))?;
            if let Some(profiler) = &self.profiler
                && let Ok(results) = stream.timestamp_results_ms()
                && !results.is_empty()
            {
                profiler.accumulate_command_results(&results);
            }
            if self.state.cmd_recycled_pool.len() < MAX_RECYCLED_CMD_STREAMS
                && Arc::ptr_eq(stream.device(), &self.model.context)
            {
                self.state.cmd_recycled_pool.push(stream);
            }
        }
        Ok(())
    }

    pub(crate) fn drain_in_flight_streams(&mut self) -> flm_common::Result<()> {
        self.active_verify_window = None;
        Self::reset_timeline_step_waits();
        self.retire_in_flight_streams_into_pool()
    }

    /// Enqueue a non-blocking 32-byte router top-k indices readback and return its [`gpu_compute::ReadbackTicket`] (`L67.2.3`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if scheduling the GPU readback fails.
    pub fn issue_routing_readback(
        &mut self,
        _layer_idx: LayerIdx,
    ) -> flm_common::Result<gpu_compute::ReadbackTicket> {
        if self.is_cpu_fallback {
            return Ok(gpu_compute::ReadbackTicket::next());
        }
        let Some(gpu) = &self.gpu else {
            return Ok(gpu_compute::ReadbackTicket::next());
        };
        let top_k = self.model.config.num_experts_per_tok;
        let buf_len = top_k.saturating_mul(2);
        let byte_len = buf_len.saturating_mul(size_of::<u32>());
        let byte_offset = usize::try_from(gpu.router.indices.offset_bytes()).map_err(|err| {
            flm_common::Error::InvalidShape(format!("router.indices offset overflow: {err}"))
        })?;
        self.model
            .context
            .enqueue_read(
                gpu.router.indices.device_buffer().as_ref(),
                byte_offset,
                byte_len,
            )
            .map_err(|err| map_compute_error(self.model, &err))
    }

    /// Consume pre-decoded router top-k indices (`&[u32]`), resolve expert slot residency, and record `MoE` finish dispatches (`L67.2.3`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `readback_slice` is shorter than `top_k`, residency resolution fails, or recording fails.
    pub fn consume_routing_readback_words(
        &mut self,
        layer_idx: LayerIdx,
        readback_slice: &[u32],
    ) -> flm_common::Result<()> {
        if self.is_cpu_fallback {
            return Ok(());
        }
        let Some(gpu) = self.gpu.as_ref().map(Arc::clone) else {
            return Ok(());
        };

        self.flush_pending_unpin();

        let top_k = self.model.config.num_experts_per_tok;
        if readback_slice.len() < top_k {
            return Err(flm_common::Error::InvalidShape(format!(
                "Router readback words ({}) shorter than required top_k ({top_k})",
                readback_slice.len()
            )));
        }
        let remapped = crate::decode::stage_profile::timed(
            crate::decode::stage_profile::DecodeStage::ResolveResidency,
            || self.remap_routing_slice(&gpu, layer_idx, readback_slice),
        )?;
        crate::decode::stage_profile::timed(
            crate::decode::stage_profile::DecodeStage::RecordMoeFinish,
            || self.finish_routing_step(&gpu, layer_idx, &remapped),
        )
    }

    /// Consume router readback bytes (`&[u8]`), resolve expert slot residency, and record `MoE` finish dispatches (`L67.2.3`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if byte length is insufficient, residency resolution fails, or recording fails.
    pub fn consume_routing_readback(
        &mut self,
        layer_idx: LayerIdx,
        bytes: &[u8],
    ) -> flm_common::Result<()> {
        if self.is_cpu_fallback {
            return Ok(());
        }
        let top_k = self.model.config.num_experts_per_tok;
        let buf_len = top_k.saturating_mul(2);
        if buf_len > MAX_STACK_ROUTER_READBACK {
            return Err(flm_common::Error::InvalidShape(
                "Router readback buffer exceeds stack capacity".to_owned(),
            ));
        }
        let required_bytes = top_k.saturating_mul(size_of::<u32>());
        if bytes.len() < required_bytes {
            return Err(flm_common::Error::InvalidShape(format!(
                "Router readback bytes ({}) shorter than required top_k bytes ({required_bytes})",
                bytes.len()
            )));
        }

        let mut stack_indices = [0u32; MAX_STACK_ROUTER_READBACK];
        let readback_slice =
            decode_readback_u32_words(bytes, &mut stack_indices, MAX_STACK_ROUTER_READBACK);
        self.consume_routing_readback_words(layer_idx, readback_slice)
    }

    /// Asynchronously consume router readback bytes, resolve expert slot residency with event-loop yielding,
    /// and record `MoE` finish dispatches (`L67.1.4`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if byte length is insufficient, residency resolution fails, or recording fails.
    pub async fn consume_routing_readback_async(
        &mut self,
        layer_idx: LayerIdx,
        bytes: &[u8],
    ) -> flm_common::Result<()> {
        if self.is_cpu_fallback {
            return Ok(());
        }
        let Some(gpu) = self.gpu.as_ref().map(Arc::clone) else {
            return Ok(());
        };

        self.flush_pending_unpin();

        let top_k = self.model.config.num_experts_per_tok;
        let buf_len = top_k.saturating_mul(2);
        if buf_len > MAX_STACK_ROUTER_READBACK {
            return Err(flm_common::Error::InvalidShape(
                "Router readback buffer exceeds stack capacity".to_owned(),
            ));
        }
        let required_bytes = top_k.saturating_mul(size_of::<u32>());
        if bytes.len() < required_bytes {
            return Err(flm_common::Error::InvalidShape(format!(
                "Router readback bytes ({}) shorter than required top_k bytes ({required_bytes})",
                bytes.len()
            )));
        }

        let mut stack_indices = [0u32; MAX_STACK_ROUTER_READBACK];
        let readback_slice =
            decode_readback_u32_words(bytes, &mut stack_indices, MAX_STACK_ROUTER_READBACK);

        let remapped = self
            .remap_routing_slice_async(&gpu, layer_idx, readback_slice)
            .await?;
        self.finish_routing_step(&gpu, layer_idx, &remapped)
    }

    /// Resolve routing residency and record `MoE` finish dispatches after routing readback completes.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if residency resolution or command recording fails.
    pub fn resolve_routing(&mut self, layer_idx: LayerIdx) -> flm_common::Result<()> {
        if self.is_cpu_fallback {
            return Ok(());
        }
        let ticket = self.issue_routing_readback(layer_idx)?;
        let bytes = poll_ticket_blocking(self.model.context.as_ref(), ticket)?;
        self.consume_routing_readback(layer_idx, &bytes)
    }

    /// Synchronously wait on routing readback completion (native blocking fence + shared `issue`/`consume`).
    fn await_routing_readback_inner(
        &mut self,
        layer: LayerIdx,
        buf_len: usize,
        stack_indices: &mut [u32; MAX_STACK_ROUTER_READBACK],
        router_masks: &mut [u32; 4],
    ) -> flm_common::Result<(bool, bool)> {
        let has_timeline_gate = self.has_upload_timeline_gate();
        let single_chunk_pool = self.is_layer_window_bindable(layer);
        let has_residency_lut = self
            .state
            .residency()
            .is_some_and(|res| res.device_lut().stride() > 0);
        let mailbox_support = self.model.context.caps().mailbox_support;
        let is_mailbox_supported =
            mailbox_support == gpu_compute::MailboxSupport::PersistentlyMapped;
        let Some(gpu) = self.gpu.as_ref().map(Arc::clone) else {
            return Ok((false, false));
        };

        if is_mailbox_supported && has_residency_lut && single_chunk_pool {
            let mut pause = gpu_compute::WAIT_READ_BACKOFF_INITIAL;
            let start = std::time::Instant::now();
            let timeout = ROUTER_POLL_TIMEOUT;
            let mut spin_iters = 0u32;
            let mut spinning = true;
            loop {
                if gpu.router_masks_buf.read_into(router_masks).is_ok()
                    && router_masks[0] != u32::MAX
                {
                    break;
                }
                if spinning {
                    spin_iters = spin_iters.wrapping_add(1);
                    if spin_iters.is_multiple_of(ROUTER_MAILBOX_SPIN_CHECK_STRIDE)
                        && start.elapsed() >= ROUTER_MAILBOX_SPIN_BUDGET
                    {
                        spinning = false;
                    } else {
                        core::hint::spin_loop();
                        continue;
                    }
                }
                if start.elapsed() > timeout {
                    break;
                }
                std::thread::park_timeout(pause);
                pause = (pause * 2).min(gpu_compute::WAIT_READ_BACKOFF_MAX);
            }

            if router_masks[0] != u32::MAX {
                let mask0 = router_masks[0];
                let poll_us = start.elapsed().as_micros();
                let allow_rotate = mask0 == 0 || has_timeline_gate;
                let retired_nonblocking = self
                    .try_retire_submitted_cmd_stream_nonblocking(allow_rotate, has_timeline_gate)?;
                if retired_nonblocking {
                    tracing::debug!(
                        target: "flm_engine::routing_sync",
                        layer = layer.get(),
                        path = "mailbox",
                        poll_us,
                        all_hits = mask0 == 0,
                        "routing wait"
                    );
                    if mask0 == 0 {
                        return Ok((false, true));
                    }
                    if has_timeline_gate
                        && let Some(dst_slice) = stack_indices.get_mut(..buf_len)
                        && gpu.router.indices.read_into(dst_slice).is_ok()
                    {
                        return Ok((true, false));
                    }
                }
            }
        }

        self.fences = self.fences.saturating_add(1);
        tracing::debug!(
            target: "flm_engine::routing_sync",
            layer = layer.get(),
            path = "fence",
            is_mailbox_supported,
            has_residency_lut,
            single_chunk_pool,
            "routing wait fallback"
        );
        let lut_resolves_on_device = has_residency_lut && single_chunk_pool;
        #[cfg(all(not(target_arch = "wasm32"), feature = "wgpu"))]
        if mailbox_support == gpu_compute::MailboxSupport::FenceFallback
            && self.profiler.is_none()
            && let (Some(masks_wgpu), Some(idx_wgpu)) = (
                gpu.router_masks_buf
                    .device_buffer()
                    .as_any()
                    .downcast_ref::<gpu_compute::wgpu::WgpuBuffer>(),
                gpu.router
                    .indices
                    .device_buffer()
                    .as_any()
                    .downcast_ref::<gpu_compute::wgpu::WgpuBuffer>(),
            )
            && let Some(dst_slice) = stack_indices.get_mut(..buf_len)
        {
            // L188.C.2: Collapse FenceFallback triple poll(Wait) (retire_cmd + masks + indices)
            // into a single combined staging copy + single poll(Wait) on the in-order wgpu queue.
            let combined_res = if lut_resolves_on_device {
                masks_wgpu.read_pair_bytes(
                    0,
                    bytemuck::cast_slice_mut(router_masks),
                    idx_wgpu,
                    0,
                    bytemuck::cast_slice_mut(dst_slice),
                )
            } else {
                gpu_compute::DeviceBuffer::read_bytes(
                    idx_wgpu,
                    0,
                    bytemuck::cast_slice_mut(dst_slice),
                )
            };
            match combined_res {
                Ok(()) => {
                    if let Some(cmd) = self.cmd_stream.as_mut() {
                        mark_cmd_stream_idle(cmd);
                    }
                    let all_hits = lut_resolves_on_device && router_masks[0] == 0;
                    return Ok((true, all_hits));
                }
                Err(err) => {
                    tracing::debug!(error = %err, "coalesced wgpu routing readback fell back");
                }
            }
        }
        let indices_read_early = mailbox_support == gpu_compute::MailboxSupport::FenceFallback
            && !lut_resolves_on_device
            && stack_indices
                .get_mut(..buf_len)
                .is_some_and(|dst_slice| gpu.router.indices.read_into(dst_slice).is_ok());
        self.retire_submitted_cmd_stream_blocking()?;

        if lut_resolves_on_device
            && gpu.router_masks_buf.read_into(router_masks).is_ok()
            && router_masks[0] == 0
        {
            if let Some(dst_slice) = stack_indices.get_mut(..buf_len)
                && let Err(err) = gpu.router.indices.read_into(dst_slice)
            {
                tracing::debug!(error = %err, "router.indices readback after LUT hit failed");
                return Ok((false, true));
            }
            return Ok((true, true));
        }
        if indices_read_early {
            return Ok((true, false));
        }
        if let Some(dst_slice) = stack_indices.get_mut(..buf_len)
            && gpu.router.indices.read_into(dst_slice).is_ok()
        {
            return Ok((true, false));
        }
        Ok((false, false))
    }

    fn handle_gpu_lut_all_hits(
        &mut self,
        gpu: &Arc<crate::state::GpuDecodeState>,
        layer: LayerIdx,
        stack_indices: &mut [u32; MAX_STACK_ROUTER_READBACK],
        indices_preloaded: bool,
    ) -> flm_common::Result<()> {
        let top_k = self.model.config.num_experts_per_tok;
        let indices_ready =
            if let Some(dst_slice) = stack_indices.get_mut(..top_k.saturating_mul(2)) {
                indices_preloaded || gpu.router.indices.read_into(dst_slice).is_ok()
            } else {
                false
            };
        if indices_ready
            && let Some(dst_slice) = stack_indices.get(..top_k.saturating_mul(2))
            && let Some(topk_slice) = dst_slice.get(..top_k)
        {
            self.state
                .model_state
                .record_layer_topk(layer.get(), topk_slice);
            self.routed_layers.insert(layer.get())?;
            if let Some(coord) = self.state.coordinator_mut() {
                coord.record_device_lut_hits(layer, topk_slice);
            } else if let Some(residency) = self.state.residency_mut() {
                for &exp_id in topk_slice {
                    match usize::try_from(exp_id) {
                        Ok(exp_usize) => {
                            let res_state =
                                residency.lookup(layer, flm_common::ExpertId::new(exp_usize));
                            tracing::trace!(
                                layer = layer.get(),
                                expert = exp_usize,
                                ?res_state,
                                "recorded host residency lookup"
                            );
                        }
                        Err(err) => {
                            tracing::debug!(exp_id, %err, "expert id overflowed usize in residency lookup");
                        }
                    }
                }
            }
            if let Some(actual_slice) = dst_slice.get(..top_k) {
                crate::state_machine::record::routing::record_prerouter_layer_overlap(
                    self.model,
                    self.state,
                    layer,
                    actual_slice,
                );
            }
            let gpu_has_head = gpu
                .prerouter
                .as_ref()
                .is_some_and(|p| p.owner_layers().contains(&layer.get()));
            let cpu_has_head = self.model.batched_prerouter.is_some()
                || self
                    .model
                    .layers
                    .get(layer.get())
                    .is_some_and(|l| l.prerouter.is_some());
            let prerouter_enabled = self
                .state
                .coordinator()
                .is_none_or(|c| c.strategy() != flm_stream::MoePrefetchStrategy::Disabled);
            if prerouter_enabled && (gpu_has_head || cpu_has_head) {
                if gpu_has_head && let Some(predicted_slice) = dst_slice.get(top_k..top_k * 2) {
                    let consumer_layer = layer.get() + 1;
                    let next_entry = self
                        .state
                        .next_predicted_experts
                        .entry(consumer_layer)
                        .or_default();
                    next_entry.clear();
                    next_entry.extend(predicted_slice.iter().map(|&idx| idx as usize));
                    let need_stage = self
                        .state
                        .predicted_experts
                        .get(&consumer_layer)
                        .is_none_or(Vec::is_empty);
                    if need_stage {
                        let cur_entry = self
                            .state
                            .predicted_experts
                            .entry(consumer_layer)
                            .or_default();
                        cur_entry.clear();
                        cur_entry.extend(predicted_slice.iter().map(|&idx| idx as usize));
                        if let Some(oracle) = &mut self.state.oracle {
                            let predicted_indices: Vec<usize> =
                                predicted_slice.iter().map(|&idx| idx as usize).collect();
                            oracle.submit_and_stage_prediction(
                                consumer_layer,
                                &[],
                                Vec::new(),
                                predicted_indices,
                            );
                        }
                        if !self.has_upload_timeline_gate() {
                            crate::decode::helpers::trigger_lookahead_prefetch_with_model(
                                Some(self.model),
                                self.state,
                                consumer_layer,
                            )?;
                        }
                    }
                } else if !self.has_upload_timeline_gate() {
                    crate::decode::helpers::trigger_lookahead_prefetch_with_model(
                        Some(self.model),
                        self.state,
                        layer.get() + 1,
                    )?;
                }
            }
        }
        {
            let cmd = self.cmd_stream.as_mut().ok_or_else(|| {
                flm_common::Error::Compute(
                    "Missing owned CommandStream in wait_routing_sync".to_owned(),
                )
            })?;
            cmd.reset()
                .map_err(|err| map_compute_error(self.model, &err))?;
        }
        let is_last = self.current_layer + 1 >= self.model.layers.len();
        self.record_moe_finish_inline(gpu, layer, is_last)?;
        self.current_layer += 1;
        self.step = if is_last {
            crate::state_machine::step::DecodeStep::AwaitToken
        } else {
            crate::state_machine::step::DecodeStep::Record(LayerIdx::new(self.current_layer))
        };
        Ok(())
    }

    /// # Errors
    /// Returns [`flm_common::Error`] if fence wait or routing resolution fails.
    pub fn wait_routing_sync(&mut self, layer: LayerIdx) -> flm_common::Result<()> {
        if self.is_cpu_fallback {
            return Ok(());
        }
        if self.has_pending_verify_window_at(layer) {
            return self.wait_verify_window_sync();
        }
        let top_k = self.model.config.num_experts_per_tok;
        let buf_len = top_k.saturating_mul(2).min(MAX_STACK_ROUTER_READBACK);
        let mut stack_indices = [0u32; MAX_STACK_ROUTER_READBACK];
        let mut router_masks = [u32::MAX; 4];
        let (direct_read_ok, gpu_lut_all_hits) = crate::decode::stage_profile::timed(
            crate::decode::stage_profile::DecodeStage::AwaitRoutingReadback,
            || {
                self.await_routing_readback_inner(
                    layer,
                    buf_len,
                    &mut stack_indices,
                    &mut router_masks,
                )
            },
        )?;
        self.flush_pending_unpin();
        self.readbacks = self.readbacks.saturating_add(1);
        if gpu_lut_all_hits && let Some(gpu) = self.gpu.as_ref().map(Arc::clone) {
            return self.handle_gpu_lut_all_hits(&gpu, layer, &mut stack_indices, direct_read_ok);
        }
        if !self.has_upload_timeline_gate() {
            self.per_layer_waits = self.per_layer_waits.saturating_add(1);
        }
        if router_masks[0] != 0 {
            self.layer_miss_mask |= 1u32 << (layer.get() & 31);
        }
        if direct_read_ok {
            let readback_slice = stack_indices.get(..buf_len).ok_or_else(|| {
                flm_common::Error::InvalidShape("Router readback slice out of bounds".to_owned())
            })?;
            return self.consume_routing_readback_words(layer, readback_slice);
        }
        let ticket = self.issue_routing_readback(layer)?;
        let bytes = poll_ticket_blocking(self.model.context.as_ref(), ticket)?;
        self.consume_routing_readback(layer, &bytes)
    }

    /// Asynchronously wait on routing readback completion (Worker `.await` suspension point 1, zero blocking fence).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if waiter future or routing resolution fails.
    pub async fn wait_routing_async<W: GpuCompletion>(
        &mut self,
        layer: LayerIdx,
        waiter: &W,
    ) -> flm_common::Result<()> {
        if self.is_cpu_fallback {
            return Ok(());
        }
        if self.has_pending_verify_window_at(layer) {
            return self.wait_verify_window_async(waiter).await;
        }
        self.per_layer_waits = self.per_layer_waits.saturating_add(1);
        self.fences = self.fences.saturating_add(1);
        self.readbacks = self.readbacks.saturating_add(1);
        let ticket = self.issue_routing_readback(layer)?;
        let bytes = waiter
            .await_readback(self.model.context.as_ref(), ticket)
            .await?;
        let has_residency_lut = self
            .state
            .residency()
            .is_some_and(|res| res.device_lut().stride() > 0);
        let mut router_masks = [u32::MAX; 4];
        let has_miss = if let Some(gpu) = &self.gpu
            && has_residency_lut
            && gpu.router_masks_buf.read_into(&mut router_masks).is_ok()
        {
            router_masks[0] != 0
        } else {
            let top_k = self.model.config.num_experts_per_tok;
            let mut word_scratch = vec![0u32; top_k];
            let words = decode_readback_u32_words(&bytes, &mut word_scratch, top_k);
            if words.len() < top_k {
                return Err(flm_common::Error::InvalidShape(format!(
                    "Router readback for layer {} holds {} expert ids, expected top_k = {top_k} ({} bytes)",
                    layer.get(),
                    words.len(),
                    bytes.len()
                )));
            }
            self.state
                .coordinator()
                .is_none_or(|c| c.has_missing_experts(layer, words))
        };
        if has_miss {
            self.layer_miss_mask |= 1u32 << (layer.get() & 31);
        }
        if let Some(cmd) = self.cmd_stream.as_mut() {
            if let Some(profiler) = &self.profiler {
                match cmd.timestamp_results_ms() {
                    Ok(results) => profiler.accumulate_command_results(&results),
                    Err(err) => {
                        tracing::warn!(error = %err, "Failed to query intermediate GPU timestamps");
                    }
                }
            }
            mark_cmd_stream_idle(cmd);
        }
        self.flush_pending_unpin();
        self.consume_routing_readback_async(layer, &bytes).await
    }

    /// Read back the `832 B` `token_routing_summary_buf` at end-of-token and enqueue background
    /// `StreamMode::SoftMiss` repairs into `PrefetchCoordinator` (`L103.B.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if reading `token_routing_summary_buf` or decoding `TokenRoutingSummary` fails.
    pub fn consume_soft_miss_token_routing_summary(
        &mut self,
        gpu: &crate::state::GpuDecodeState,
    ) -> flm_common::Result<usize> {
        const MAX_SUMMARY_WORDS: usize = 1 + 128 * 9;
        let staged_summary = self.staged_summary_bytes.take();
        let is_soft_miss = self
            .state
            .coordinator()
            .is_some_and(|c| c.mode() == flm_stream::StreamMode::SoftMiss);
        if !is_soft_miss {
            return Ok(0);
        }
        let target_words = gpu
            .token_routing_summary_buf
            .len()
            .clamp(1, MAX_SUMMARY_WORDS);
        let mut summary_words = [0u32; MAX_SUMMARY_WORDS];
        if let Some(bytes) = staged_summary.as_deref() {
            let decoded_words = decode_readback_u32_words(bytes, &mut summary_words, target_words);
            if decoded_words.is_empty() {
                return Ok(0);
            }
        } else {
            #[cfg(target_arch = "wasm32")]
            {
                return Ok(0);
            }
            #[cfg(not(target_arch = "wasm32"))]
            {
                if let Some(dst) = summary_words.get_mut(..target_words) {
                    gpu.token_routing_summary_buf
                        .read_into(dst)
                        .map_err(|err| map_compute_error(self.model, &err))?;
                }
            }
        }
        let mut summary = flm_stream::TokenRoutingSummary::empty();
        summary.sampled_token_id = summary_words[0];
        for (l_idx, layer_sum) in summary.layers.iter_mut().enumerate() {
            let base = 1 + l_idx * 9;
            if let Some(&[miss_mask, ref topk @ ..]) = summary_words.get(base..base + 9) {
                layer_sum.miss_mask = miss_mask;
                layer_sum.top_k_ids.copy_from_slice(topk);
            }
        }
        let enqueued = self.state.coordinator.as_mut().map_or(0usize, |coord| {
            coord.enqueue_soft_miss_repairs_local(&summary)
        });
        let active_summary = summary_words.get(..target_words).unwrap_or(&summary_words);
        let promoted =
            crate::state_machine::record::harvest_soft_miss_routing_summary_words_and_promote(
                self.state,
                self.model,
                gpu,
                active_summary,
            )?;
        Ok(enqueued.saturating_add(promoted))
    }

    /// Consume `DeviceResidualGateCascade::out_top_m_early_buf` at end-of-token and stage
    /// GPU-computed lookahead candidates for layers `1..=7` (`L103.D.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if reading `out_top_m_early_buf` fails.
    pub fn consume_cascade_lookahead(
        &mut self,
        gpu: &crate::state::GpuDecodeState,
    ) -> flm_common::Result<usize> {
        const MAX_CASCADE_WORDS: usize = 128;
        let staged_bytes = self.staged_cascade_bytes.take();
        if !self.cascade_layer0_recorded
            || self.cascade_recorded_mask == 0
            || self.model.has_prerouter()
            || self.state.coordinator.is_none()
            || self.state.is_resident_mode_fully_resident()
        {
            return Ok(0);
        }
        let recorded_mask = self.cascade_recorded_mask;
        let model = self.model;
        let allow_cascade_layer = |layer_idx: usize| -> bool {
            layer_idx < u16::BITS as usize
                && (recorded_mask & (1u16 << layer_idx)) != 0
                && layer_idx > 0
                && model
                    .layers
                    .get(layer_idx - 1)
                    .is_none_or(|owner| owner.prerouter.is_none())
        };
        let Some(cascade) = &gpu.residual_gate_cascade else {
            return Ok(0);
        };
        let word_len = cascade.out_top_m_early_buf.len().min(MAX_CASCADE_WORDS);
        if word_len == 0 {
            return Ok(0);
        }
        let mut word_scratch = [0u32; MAX_CASCADE_WORDS];
        if let Some(bytes) = staged_bytes.as_deref() {
            let words = decode_readback_u32_words(bytes, &mut word_scratch, word_len);
            let mut applied = 0usize;
            cascade.decode_lookahead_from_words(words, 1..=7, |layer_idx, top_cands| {
                if allow_cascade_layer(layer_idx) {
                    let entry = self.state.predicted_experts.entry(layer_idx).or_default();
                    entry.clear();
                    entry.extend_from_slice(top_cands);
                    applied = applied.saturating_add(top_cands.len());
                }
            });
            return Ok(applied);
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(dst) = word_scratch.get_mut(..word_len) {
            cascade
                .out_top_m_early_buf
                .read_into(dst)
                .map_err(|err| map_compute_error(self.model, &err))?;
            let mut applied = 0usize;
            cascade.decode_lookahead_from_words(dst, 1..=7, |layer_idx, top_cands| {
                if allow_cascade_layer(layer_idx) {
                    let entry = self.state.predicted_experts.entry(layer_idx).or_default();
                    entry.clear();
                    entry.extend_from_slice(top_cands);
                    applied = applied.saturating_add(top_cands.len());
                }
            });
            return Ok(applied);
        }
        Ok(0)
    }

    /// Synchronously wait on final token logits readback completion (native blocking fence + zero-alloc direct readback).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if fence wait or token finalization fails.
    pub fn wait_token_sync(&mut self) -> flm_common::Result<()> {
        if self.is_cpu_fallback {
            return Ok(());
        }
        self.fences = self.fences.saturating_add(1);
        let res = crate::decode::stage_profile::timed(
            crate::decode::stage_profile::DecodeStage::AwaitTokenReadback,
            || {
                if let Some(cmd) = self.cmd_stream.as_mut() {
                    cmd.wait()
                        .map_err(|err| map_compute_error(self.model, &err))?;
                }
                self.drain_in_flight_streams()?;
                self.flush_pending_unpin();
                self.finalize_token_sync_direct()
            },
        );
        self.readbacks = self.readbacks.saturating_add(1);
        self.state.last_stage_profile = Some(self.stage_profile());
        self.state
            .decode_telemetry
            .update_in_place(flm_stream::DecodeTelemetry {
                step: self.state.step,
                per_layer_waits: self.per_layer_waits,
                layer_miss_mask: self.layer_miss_mask,
                submissions: self.submissions.max(1),
            });
        res
    }

    /// Asynchronously wait on final token logits readback completion (Worker `.await` suspension point 2, zero blocking fence).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if waiter future or token finalization fails.
    pub async fn wait_token_async<W: GpuCompletion>(
        &mut self,
        waiter: &W,
    ) -> flm_common::Result<()> {
        if self.is_cpu_fallback {
            return Ok(());
        }
        let ticket = self.issue_token_readback()?;
        let aux_poller = NativePollCompletion::new();
        if let Some(logits_ticket) = self.pending_logits_ticket.take() {
            self.staged_logits_bytes = Some(
                aux_poller
                    .await_readback(self.model.context.as_ref(), logits_ticket)
                    .await?,
            );
        }
        if let Some(clip_ticket) = self.pending_clip_ticket.take() {
            self.staged_clip_bytes = Some(
                aux_poller
                    .await_readback(self.model.context.as_ref(), clip_ticket)
                    .await?,
            );
        }
        if let Some(hidden_ticket) = self.pending_hidden_ticket.take() {
            self.staged_hidden_bytes = Some(
                aux_poller
                    .await_readback(self.model.context.as_ref(), hidden_ticket)
                    .await?,
            );
        }
        if let Some(routing_ticket) = self.pending_routing_ticket.take() {
            self.staged_routing_bytes = Some(
                aux_poller
                    .await_readback(self.model.context.as_ref(), routing_ticket)
                    .await?,
            );
        }
        if let Some(summary_ticket) = self.pending_summary_ticket.take() {
            self.staged_summary_bytes = Some(
                aux_poller
                    .await_readback(self.model.context.as_ref(), summary_ticket)
                    .await?,
            );
        }
        if let Some(cascade_ticket) = self.pending_cascade_ticket.take() {
            self.staged_cascade_bytes = Some(
                aux_poller
                    .await_readback(self.model.context.as_ref(), cascade_ticket)
                    .await?,
            );
        }
        let bytes = waiter
            .await_readback(self.model.context.as_ref(), ticket)
            .await?;
        if let Some(cmd) = self.cmd_stream.as_mut() {
            mark_cmd_stream_idle(cmd);
        }
        self.fences = self.fences.saturating_add(1);
        self.readbacks = self.readbacks.saturating_add(1);
        self.flush_pending_unpin();
        let res = self.consume_token_readback(&bytes);
        self.state.last_stage_profile = Some(self.stage_profile());
        self.state
            .decode_telemetry
            .update_in_place(flm_stream::DecodeTelemetry {
                step: self.state.step,
                per_layer_waits: self.per_layer_waits,
                layer_miss_mask: self.layer_miss_mask,
                submissions: self.submissions.max(1),
            });
        res
    }
}

/// Zero-copy decode of a raw readback byte slice into `u32` words via `bytemuck::try_cast_slice`,
/// falling back to `bytemuck::pod_read_unaligned` into `scratch` only when `bytes` is not 4-byte aligned.
pub(crate) fn decode_readback_u32_words<'a>(
    bytes: &'a [u8],
    scratch: &'a mut [u32],
    max_words: usize,
) -> &'a [u32] {
    let (chunks, _) = bytes.as_chunks::<4>();
    let word_count = chunks.len().min(max_words).min(scratch.len());
    let byte_len = word_count * size_of::<u32>();
    let trimmed = bytes.get(..byte_len).unwrap_or(&[]);
    if cfg!(target_endian = "little")
        && let Ok(casted) = bytemuck::try_cast_slice::<u8, u32>(trimmed)
    {
        if let Some(dst) = scratch.get_mut(..word_count) {
            dst.copy_from_slice(casted);
        }
        return casted;
    }
    for (dst, chunk) in scratch.iter_mut().zip(chunks.iter()).take(word_count) {
        *dst = u32::from_le(bytemuck::pod_read_unaligned(chunk));
    }
    scratch.get(..word_count).unwrap_or(&[])
}
