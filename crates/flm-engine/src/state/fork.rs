//! Copy-on-write forks and snapshot restores of [`SessionState`] (`Rule CoW-1`, `L83.B.7`).
//!
//! The fallible [`SessionState::try_fork_cow`] / [`SessionState::try_restore`] propagate device
//! synchronization failures. The infallible [`SessionState::fork_cow`] / [`SessionState::restore`]
//! (needed by `Clone` and existing callers) never hand out stale KV: when device synchronization
//! fails they log the error and yield an empty (reset) session instead.

use flm_model::model::ModelState;

use super::{DeviceSyncState, SessionState, ZERO_HIDDEN_FALLBACK};
use crate::oracle::PrerouterOracle;

impl SessionState {
    /// Create a zero-copy `CoW` fork of the current session state (`Rule CoW-1` & `Rule CoW-2`, `L83.B.7`).
    ///
    /// Shares every sealed `Arc<MlaKvPage>` in `MlaKvCache` via `Arc::clone` (`0` host float copies,
    /// `Arc::strong_count >= 2`) and shares the `Arc`-wrapped mutable tail (`Arc::make_mut` on append),
    /// while deep-cloning the irreversible `KdaRecurrentState` and `KdaConvState` accumulators (`!std::ptr::eq`).
    /// Device-authoritative state is read back first (each cache by its own length).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if reading the device KV / recurrent state or `h_buf` fails.
    pub fn try_fork_cow(&self) -> flm_common::Result<Self> {
        let has_device = self.has_gpu_state();
        let mut model_state = if has_device
            && (self.device_state_dirty == DeviceSyncState::Dirty
                || self.model_state.needs_device_readback())
        {
            crate::record_device_readback();
            let mut synced = self.model_state.clone();
            synced.sync_from_device_by_cache_len()?;
            if let Some(gpu) = &self.gpu_state
                && self.step > 0
            {
                let hidden_size = gpu.h_buf.len();
                if hidden_size > 0 {
                    synced.ensure_scratch_capacity(hidden_size);
                    if let Some(slice) = synced.last_hidden.get_mut(..hidden_size) {
                        gpu.h_buf.read_into(slice).map_err(|err| {
                            flm_common::Error::Compute(format!(
                                "SessionState::fork_cow failed to read GPU h_buf: {err}"
                            ))
                        })?;
                    }
                }
            }
            synced.fork_cow()
        } else {
            self.model_state.fork_cow()
        };
        if has_device {
            model_state.detach_device();
        }
        Ok(self.fork_with_model_state(model_state))
    }

    /// Infallible [`Self::try_fork_cow`]: on a device synchronization failure the error is logged
    /// and an empty (reset) fork is returned, so callers never continue from stale KV.
    #[must_use]
    pub fn fork_cow(&self) -> Self {
        match self.try_fork_cow() {
            Ok(fork) => fork,
            Err(err) => {
                tracing::error!(
                    error = %err,
                    "SessionState::fork_cow could not sync device state; returning an empty fork"
                );
                let mut model_state = self.model_state.fork_cow();
                model_state.detach_device();
                let mut fork = self.fork_with_model_state(model_state);
                fork.reset();
                fork
            }
        }
    }

    /// Create an isolated snapshot of the current session state via [`SessionState::fork_cow`].
    #[must_use]
    pub fn snapshot(&self) -> Self {
        self.fork_cow()
    }

    /// Synchronize device-authoritative KV/KDA state and `h_buf` back to `self.model_state` in place
    /// if `self.device_state_dirty == DeviceSyncState::Dirty`, then mark `self.device_state_dirty = DeviceSyncState::Clean`.
    ///
    /// Subsequent [`Self::snapshot`] / [`Self::try_fork_cow`] calls before the next GPU step will
    /// therefore share `self.model_state` via zero-copy `CoW` without repeating GPU-to-CPU readbacks.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if reading device KV/KDA buffers or `h_buf` fails.
    pub fn sync_device_to_host_if_dirty(&mut self) -> flm_common::Result<()> {
        let has_device = self.has_gpu_state();
        if has_device
            && (self.device_state_dirty == DeviceSyncState::Dirty
                || self.model_state.needs_device_readback())
        {
            self.model_state.sync_from_device_by_cache_len()?;
            if let Some(gpu) = &self.gpu_state
                && self.step > 0
            {
                let hidden_size = gpu.h_buf.len();
                if hidden_size > 0 {
                    self.model_state.ensure_scratch_capacity(hidden_size);
                    if let Some(slice) = self.model_state.last_hidden.get_mut(..hidden_size) {
                        gpu.h_buf.read_into(slice).map_err(|err| {
                            flm_common::Error::Compute(format!(
                                "SessionState::sync_device_to_host_if_dirty failed to read GPU h_buf: {err}"
                            ))
                        })?;
                    }
                }
            }
            self.device_state_dirty = DeviceSyncState::Clean;
        } else if !has_device {
            self.device_state_dirty = DeviceSyncState::Clean;
        }
        Ok(())
    }

    /// Synchronize device state in place (if dirty) and fallibly return a zero-copy `CoW` snapshot.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if synchronizing device KV/KDA state or `h_buf` fails.
    pub fn try_snapshot_mut(&mut self) -> flm_common::Result<Self> {
        self.sync_device_to_host_if_dirty()?;
        self.try_fork_cow()
    }

    /// Synchronize device state in place (if dirty) and return a zero-copy `CoW` snapshot.
    #[must_use]
    pub fn snapshot_mut(&mut self) -> Self {
        if let Err(err) = self.sync_device_to_host_if_dirty() {
            tracing::error!(
                error = %err,
                "SessionState::snapshot_mut could not sync device state; falling back to fork_cow"
            );
        }
        self.fork_cow()
    }

    /// Assemble a device-free fork of `self` around an already forked `model_state`.
    fn fork_with_model_state(&self, mut model_state: ModelState) -> Self {
        let h_len = model_state.h.len();
        if h_len > 0 && model_state.h_norm.len() < h_len {
            model_state.h.clear();
            model_state.ensure_scratch_capacity(h_len);
            if let Some(dst) = model_state.h.get_mut(..self.model_state.h.len()) {
                dst.copy_from_slice(&self.model_state.h);
            }
        }

        let mut residency = self.residency().cloned();
        if let Some(r) = &mut residency {
            r.clear_pins();
        }

        let snapshot_epoch = self
            .slot_pool
            .as_ref()
            .map_or(0, |pool| pool.mutation_epoch());

        let new_session_pin_id = flm_stream::next_global_ticket_id();
        let forked = Self {
            step: self.step,
            token_history: self.token_history.clone(),
            history_epoch: self.history_epoch.wrapping_add(1),
            model_state,
            predicted_experts: self.predicted_experts.clone(),
            next_predicted_experts: self.next_predicted_experts.clone(),
            predicted_logits: self.predicted_logits.clone(),
            slot_pool: None,
            io_pool: self.io_pool.clone(),
            residency,
            shared_residency: self.shared_residency.clone(),
            session_pin_id: new_session_pin_id,
            coordinator: None,
            gpu_state: None,
            gpu_origin_keepalive: None,
            replay_evict_guard: super::ReplayEvictGuard(0),
            oracle: self.oracle.as_ref().map(PrerouterOracle::snapshot),
            prerouter_host_sync_count: self.prerouter_host_sync_count,
            profile_timestamps: self.profile_timestamps,
            last_kernel_breakdown: self.last_kernel_breakdown.clone(),
            last_stage_profile: self.last_stage_profile,
            last_sampled_token: self.last_sampled_token,
            force_cpu: self.force_cpu,
            snapshot_epoch,
            memory_pressure: self.memory_pressure.clone(),
            decode_telemetry: self.decode_telemetry.clone(),
            cpu_logits_required: std::sync::atomic::AtomicBool::new(true),
            is_fully_resident: self.is_fully_resident,
            device_state_dirty: DeviceSyncState::Clean,
            prerouter_staged_step: self.prerouter_staged_step,
            cmd_primary_owned: None,
            cmd_secondary_owned: None,
            cmd_recycled_pool: Vec::new(),
            sampling_workspace_owned: crate::sampling::SamplingWorkspace::default(),
            pending_unpin_stack_owned: None,
            execution_policy: self.execution_policy.clone(),
            context_shifts: crate::decode::ContextShiftLog::default(),
            prerecorded_decode_step: None,
        };
        let mut forked = forked;
        if let Some(cv) = self.control_vectors() {
            forked.set_control_vectors(Some(cv));
        }
        forked
    }

    /// Restore the session state from a previously captured snapshot.
    ///
    /// Afterwards host and device agree (the restored host state is written to the device, or the
    /// device state is detached), so the session is marked clean.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if zeroing or writing the device caches, restoring `h_buf`, or
    /// resetting the GPU transient state fails.
    pub fn try_restore(&mut self, snapshot: &Self) -> flm_common::Result<()> {
        self.step = snapshot.step;
        self.token_history.clone_from(&snapshot.token_history);
        self.bump_history_epoch();
        self.model_state.restore_host_from(&snapshot.model_state);
        self.predicted_experts
            .clone_from(&snapshot.predicted_experts);
        self.predicted_logits.clone_from(&snapshot.predicted_logits);
        self.oracle = snapshot.oracle.as_ref().map(PrerouterOracle::snapshot);
        self.prerouter_host_sync_count = snapshot.prerouter_host_sync_count;
        self.profile_timestamps = snapshot.profile_timestamps;
        self.last_kernel_breakdown
            .clone_from(&snapshot.last_kernel_breakdown);
        self.last_stage_profile = snapshot.last_stage_profile;
        self.last_sampled_token = snapshot.last_sampled_token;
        self.set_cpu_logits_required(true);
        self.force_cpu = snapshot.force_cpu;
        self.snapshot_epoch = snapshot.snapshot_epoch;
        self.prerouter_staged_step = snapshot.prerouter_staged_step;
        self.prerecorded_decode_step = None;

        if self.force_cpu {
            self.detach_device_state();
        } else {
            if self.model_state.has_device_allocation() {
                if self.step == 0 {
                    for layer in &mut self.model_state.layers {
                        match layer {
                            flm_model::model::LayerState::Mla(cache) => cache.reset_device()?,
                            flm_model::model::LayerState::Gqa(cache) => cache.reset_device()?,
                            flm_model::model::LayerState::Kda { .. }
                            | flm_model::model::LayerState::Mamba2(_)
                            | flm_model::model::LayerState::Rwkv7(_) => {}
                        }
                    }
                }
                self.model_state.sync_to_device()?;
            }
            if let Some(gpu) = &self.gpu_state {
                let hidden_size = gpu.h_buf.len();
                if hidden_size > 0 {
                    let restored_hidden = self
                        .model_state
                        .current_hidden_slice(hidden_size)
                        .filter(|slice| self.step > 0 && !slice.is_empty());
                    let hidden =
                        restored_hidden.or_else(|| ZERO_HIDDEN_FALLBACK.get(..hidden_size));
                    if let Some(hidden) = hidden {
                        gpu.h_buf.write(hidden).map_err(|err| {
                            flm_common::Error::Compute(format!(
                                "SessionState::restore failed to write GPU h_buf: {err}"
                            ))
                        })?;
                    }
                }
                self.reset_gpu_transient_state(gpu)?;
            }
        }
        self.device_state_dirty = DeviceSyncState::Clean;

        if let Some(snap_res) = &snapshot.residency {
            self.residency = Some(snap_res.clone());
            if let Some(coord) = &mut self.coordinator {
                coord.residency_mut().clone_from(snap_res);
            }
        }
        if let Some(coord) = &mut self.coordinator {
            coord.end_token();
        }
        if let Some(pool) = &self.slot_pool {
            let pool_epoch = pool.mutation_epoch();
            if pool_epoch != snapshot.snapshot_epoch {
                if let Some(coord) = &mut self.coordinator {
                    coord.residency_mut().invalidate_non_pinned();
                }
                if let Some(res) = &mut self.residency {
                    res.invalidate_non_pinned();
                }
            }
        }
        if let Some(coord) = &mut self.coordinator {
            coord.residency_mut().clear_pins();
        }
        if let Some(res) = &mut self.residency {
            res.clear_pins();
        }
        if let (Some(gpu), Some(res)) = (&self.gpu_state, self.residency()) {
            gpu.synced_lut_generation
                .store(0, std::sync::atomic::Ordering::Release);
            crate::gpu_decode_state::GpuDecodeState::sync_residency_lut_into(
                &gpu.expert_to_slot_buf,
                &gpu.synced_lut_generation,
                res.device_lut(),
            )?;
        }
        Ok(())
    }

    /// Infallible [`Self::try_restore`]: on a device synchronization failure the error is logged
    /// and the session is reset, so decoding never continues from a half-written device state.
    pub fn restore(&mut self, snapshot: &Self) {
        if let Err(err) = self.try_restore(snapshot) {
            tracing::error!(
                error = %err,
                "SessionState::restore could not sync device state; resetting the session"
            );
            self.reset();
        }
    }
}
