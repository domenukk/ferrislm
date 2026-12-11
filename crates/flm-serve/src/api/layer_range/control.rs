//! Worker-side in-band `FLMR` frame control execution, per-hop `one`/`spec`/`pre` compute latency
//! EMAs, wire `NaN`/`Inf` stage localization, and battery-gated `RingFrameKind::GpuWake` handling.

#![forbid(unsafe_code)]

use std::sync::{
    Arc,
    atomic::{AtomicU32, AtomicU64, Ordering},
};

use flm_engine::device::{LayerRangeExecutor, RemoteLayerRangeRequest};
use flm_runtime::ring_stream::{
    MAX_GPU_PREWAKE_MS, RingBinaryGpuWakeFrame, RingFrameControl, RingStageTelemetry,
    current_epoch_ms, update_stage_ema_ms,
};

use crate::state::AppState;

const STATUS_BAD_REQUEST: u16 = 400;
const STATUS_NOT_FOUND: u16 = 404;
/// Suppresses redundant `GpuWake` prewake kernels when this node executed GPU compute within this
/// many milliseconds (preventing prewake contention during pipelined prefill micro-batches).
pub const GPU_ALREADY_HOT_WINDOW_MS: u64 = 25;

fn map_control_executor_err(err: &flm_common::Error) -> (u16, String) {
    let api = super::executor_error_to_api(err);
    (api.status_code(), api.to_string())
}

/// Point-in-time snapshot of a worker's [`WorkerRingTelemetry`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WorkerRingTelemetrySnapshot {
    /// Worker EMA compute time (ms) for single-token decode frames (`one`).
    pub one_ema_ms: f32,
    /// Worker EMA compute time (ms) for speculative verification frames (`spec`).
    pub spec_ema_ms: f32,
    /// Worker EMA compute time (ms) for prompt prefill micro-batch frames (`pre`).
    pub prefill_ema_ms: f32,
    /// Inbound 6-byte active Wi-Fi `KeepAlive` frames received on this worker.
    pub keepalive_frames_received: u64,
    /// Unix epoch timestamp (ms) of the latest received binary ring frame or keep-alive.
    pub last_rx_epoch_ms: u64,
    /// `GpuWake` frames accepted (opt-in enabled + charging + non-throttled).
    pub gpu_prewake_accepted: u64,
    /// `GpuWake` frames suppressed due to unplugged battery or thermal throttling.
    pub gpu_prewake_suppressed_battery: u64,
    /// `GpuWake` frames ignored because `placement.gpu_prewake` is `false` (default).
    pub gpu_prewake_rejected_disabled: u64,
    /// In-band checkpoint `save_slot` operations executed on this worker.
    pub checkpoints_saved: u64,
    /// In-band checkpoint `load_slot` operations restored on this worker.
    pub checkpoints_loaded: u64,
    /// In-band checkpoint `drop_slots` operations executed on this worker.
    pub checkpoints_dropped: u64,
}

/// Lock-free per-worker ring telemetry, keep-alive tracking, and `GpuWake` guardrail counters.
#[derive(Debug, Default)]
pub struct WorkerRingTelemetry {
    one_ema_bits: AtomicU32,
    spec_ema_bits: AtomicU32,
    prefill_ema_bits: AtomicU32,
    keepalive_frames_received: AtomicU64,
    last_rx_epoch_ms: AtomicU64,
    last_gpu_active_epoch_ms: AtomicU64,
    gpu_prewake_accepted: AtomicU64,
    gpu_prewake_suppressed_battery: AtomicU64,
    gpu_prewake_rejected_disabled: AtomicU64,
    checkpoints_saved: AtomicU64,
    checkpoints_loaded: AtomicU64,
    checkpoints_dropped: AtomicU64,
}

impl WorkerRingTelemetry {
    /// Creates zero-initialized worker ring telemetry counters.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            one_ema_bits: AtomicU32::new(0),
            spec_ema_bits: AtomicU32::new(0),
            prefill_ema_bits: AtomicU32::new(0),
            keepalive_frames_received: AtomicU64::new(0),
            last_rx_epoch_ms: AtomicU64::new(0),
            last_gpu_active_epoch_ms: AtomicU64::new(0),
            gpu_prewake_accepted: AtomicU64::new(0),
            gpu_prewake_suppressed_battery: AtomicU64::new(0),
            gpu_prewake_rejected_disabled: AtomicU64::new(0),
            checkpoints_saved: AtomicU64::new(0),
            checkpoints_loaded: AtomicU64::new(0),
            checkpoints_dropped: AtomicU64::new(0),
        }
    }

    /// Records an inbound 6-byte `KeepAlive` frame and updates `last_rx_epoch_ms`.
    pub fn record_keepalive_rx(&self) {
        self.keepalive_frames_received
            .fetch_add(1, Ordering::Relaxed);
        self.touch_rx();
    }

    /// Refreshes `last_rx_epoch_ms` on any inbound binary ring frame.
    pub fn touch_rx(&self) {
        self.last_rx_epoch_ms
            .store(current_epoch_ms(), Ordering::Relaxed);
    }

    /// Marks this worker's GPU as actively executing compute right now.
    pub fn record_gpu_active(&self) {
        self.last_gpu_active_epoch_ms
            .store(current_epoch_ms(), Ordering::Relaxed);
    }

    /// Returns `true` when this worker executed GPU compute within the last `window_ms` ms.
    #[must_use]
    pub fn gpu_active_within_ms(&self, window_ms: u64) -> bool {
        let last = self.last_gpu_active_epoch_ms.load(Ordering::Relaxed);
        last > 0 && current_epoch_ms().saturating_sub(last) <= window_ms
    }

    /// Updates the appropriate stage EMA bucket (`one`, `spec`, or `pre`) and folds this hop into `upstream`.
    #[must_use]
    pub fn record_stage_compute(
        &self,
        upstream: RingStageTelemetry,
        batch_tokens: usize,
        spec_verify: bool,
        local_ms: f32,
        local_amax: f32,
    ) -> RingStageTelemetry {
        self.record_gpu_active();
        if spec_verify {
            update_atomic_f32_ema(&self.spec_ema_bits, local_ms);
        } else if batch_tokens <= 1 {
            update_atomic_f32_ema(&self.one_ema_bits, local_ms);
        } else {
            update_atomic_f32_ema(&self.prefill_ema_bits, local_ms);
        }
        let one = f32::from_bits(self.one_ema_bits.load(Ordering::Relaxed));
        let spec = f32::from_bits(self.spec_ema_bits.load(Ordering::Relaxed));
        let pre = f32::from_bits(self.prefill_ema_bits.load(Ordering::Relaxed));
        upstream.accumulate_hop(local_ms, local_amax, one, spec, pre)
    }

    /// Reads a point-in-time snapshot of all worker ring telemetry fields.
    #[must_use]
    pub fn snapshot(&self) -> WorkerRingTelemetrySnapshot {
        WorkerRingTelemetrySnapshot {
            one_ema_ms: f32::from_bits(self.one_ema_bits.load(Ordering::Relaxed)),
            spec_ema_ms: f32::from_bits(self.spec_ema_bits.load(Ordering::Relaxed)),
            prefill_ema_ms: f32::from_bits(self.prefill_ema_bits.load(Ordering::Relaxed)),
            keepalive_frames_received: self.keepalive_frames_received.load(Ordering::Relaxed),
            last_rx_epoch_ms: self.last_rx_epoch_ms.load(Ordering::Relaxed),
            gpu_prewake_accepted: self.gpu_prewake_accepted.load(Ordering::Relaxed),
            gpu_prewake_suppressed_battery: self
                .gpu_prewake_suppressed_battery
                .load(Ordering::Relaxed),
            gpu_prewake_rejected_disabled: self
                .gpu_prewake_rejected_disabled
                .load(Ordering::Relaxed),
            checkpoints_saved: self.checkpoints_saved.load(Ordering::Relaxed),
            checkpoints_loaded: self.checkpoints_loaded.load(Ordering::Relaxed),
            checkpoints_dropped: self.checkpoints_dropped.load(Ordering::Relaxed),
        }
    }
}

fn update_atomic_f32_ema(slot: &AtomicU32, sample_ms: f32) {
    if let Err(err) = slot.try_update(Ordering::Relaxed, Ordering::Relaxed, |prev_bits| {
        let next = update_stage_ema_ms(f32::from_bits(prev_bits), sample_ms);
        Some(next.to_bits())
    }) {
        tracing::trace!(prev_bits = err, "unreachable atomic EMA closure rejection");
    }
}

/// Applies in-band [`RingFrameControl`] directives before `executor.forward_layer_range(req)` in
/// strict canonical order: `rollback_to_pos -> save_slot -> drop_slots -> reset_before -> load_slot`.
///
/// # Errors
/// Returns `(status_code, message)` on simultaneous `load_slot` + `save_slot` (`400`), invalid
/// `rollback_to_pos`/`reset_before` (`400`), missing `load_slot` (`404`), or executor failure.
pub(crate) fn apply_ring_frame_control(
    executor: &dyn LayerRangeExecutor,
    req: &mut RemoteLayerRangeRequest,
    control: RingFrameControl,
    telemetry: &WorkerRingTelemetry,
) -> Result<(), (u16, String)> {
    if control.is_empty() {
        return Ok(());
    }
    if control.spec_verify {
        req.capture_speculative_snapshots = true;
    }
    if control.save_slot.is_some() && control.load_slot.is_some() {
        return Err((
            STATUS_BAD_REQUEST,
            "ambiguous simultaneous load_slot and save_slot".to_owned(),
        ));
    }
    let rollback_pos = match control.rollback_to_pos {
        Some(pos_u32) => {
            let pos = usize::try_from(pos_u32).map_err(|err| {
                (
                    STATUS_BAD_REQUEST,
                    format!("rollback_to_pos overflow: {err}"),
                )
            })?;
            if !control.reset_before && control.load_slot.is_none() && req.seq_pos != pos {
                return Err((
                    STATUS_BAD_REQUEST,
                    format!(
                        "control.rollback_to_pos ({pos}) must match frame seq_pos ({})",
                        req.seq_pos
                    ),
                ));
            }
            Some(pos)
        }
        None => None,
    };
    if control.reset_before && control.load_slot.is_none() && req.seq_pos != 0 {
        return Err((
            STATUS_BAD_REQUEST,
            format!(
                "control.reset_before without load_slot requires seq_pos == 0, got {}",
                req.seq_pos
            ),
        ));
    }
    let sid = req.session_id.as_deref();

    // 1. `rollback_to_pos`: first-class worker session state truncation back to `pos`.
    if let Some(pos) = rollback_pos {
        executor
            .rollback_session(sid, pos)
            .map_err(|err| map_control_executor_err(&err))?;
        if !control.reset_before && control.load_slot.is_none() {
            req.seq_pos = pos;
        }
    }

    // 2. `save_slot`: snapshot post-rollback committed session KV/recurrent state.
    if let Some(slot) = control.save_slot {
        executor
            .save_checkpoint_slot(sid, slot)
            .map_err(|err| map_control_executor_err(&err))?;
        telemetry.checkpoints_saved.fetch_add(1, Ordering::Relaxed);
    }

    // 3. `drop_slots`: release individual slots (`0..=65534`) or `DROP_ALL_CHECKPOINT_SLOTS`.
    for slot in control.drop_slots.into_iter().flatten() {
        executor
            .drop_checkpoint_slot(sid, slot)
            .map_err(|err| map_control_executor_err(&err))?;
        telemetry
            .checkpoints_dropped
            .fetch_add(1, Ordering::Relaxed);
    }

    // 4. `reset_before`: reset active session state to `seq_pos = 0` (retaining saved checkpoints).
    if control.reset_before {
        executor
            .reset_session(sid)
            .map_err(|err| map_control_executor_err(&err))?;
        if control.load_slot.is_none() {
            req.seq_pos = 0;
        }
    }

    // 5. `load_slot`: atomically restore checkpoint slot state and `seq_pos` prior to forward.
    if let Some(slot) = control.load_slot {
        let restored = executor
            .load_checkpoint_slot(sid, slot)
            .map_err(|err| map_control_executor_err(&err))?;
        if !restored {
            return Err((
                STATUS_NOT_FOUND,
                format!(
                    "checkpoint slot {slot} not found on worker layers {}..{}",
                    req.start_layer, req.end_layer
                ),
            ));
        }
        telemetry.checkpoints_loaded.fetch_add(1, Ordering::Relaxed);
    }

    Ok(())
}

/// Single-pass scan over a worker's output activations computing finite `max(|x|)` (`wire_amax`)
/// and immediately pinpointing `layers start..end` + exact token `seq_pos` on any `NaN` or `Inf`.
///
/// # Errors
/// Returns a diagnostic naming the faulty worker's `layers start..end` and `seq_pos` if non-finite.
pub(crate) fn scan_hidden_amax_and_finiteness(
    hidden_state: &[f32],
    start_layer: usize,
    end_layer: usize,
    base_seq_pos: usize,
    hidden_size: usize,
) -> Result<f32, String> {
    let width = hidden_size.max(1);
    let mut amax = 0.0_f32;
    for (idx, &val) in hidden_state.iter().enumerate() {
        if !val.is_finite() {
            let tok_offset = idx.div_euclid(width);
            let fault_seq_pos = base_seq_pos.saturating_add(tok_offset);
            let kind = if val.is_nan() { "NaN" } else { "Inf" };
            return Err(format!(
                "non-finite activation ({kind}) detected on worker layers {start_layer}..{end_layer} at seq_pos={fault_seq_pos} (element {idx})"
            ));
        }
        let abs = val.abs();
        if abs > amax {
            amax = abs;
        }
    }
    Ok(amax)
}

/// Returns `true` when `transport` represents a wired link (`ethernet` or `usb`) that never
/// enters 802.11 Wi-Fi power-save mode (`PSM`).
#[must_use]
pub const fn is_wired_cluster_transport(transport: Option<&str>) -> bool {
    let Some(raw) = transport else {
        return false;
    };
    raw.eq_ignore_ascii_case(crate::embedded::TRANSPORT_KIND_ETHERNET)
        || raw.eq_ignore_ascii_case(crate::embedded::TRANSPORT_KIND_USB)
}

/// Resolves the worker's outbound binary-ring keep-alive interval in milliseconds.
///
/// Honors an explicit `[placement].wire_keepalive_ms` override (`Some(0)` disables, `Some(ms)`
/// forces `ms`). Under the default auto setting (`None`), suppresses keep-alives (`0 ms`) whenever
/// device telemetry reports either an unplugged battery (`!is_charging`) or a wired Ethernet/USB
/// transport (where 802.11 power-save spikes do not occur).
#[must_use]
pub fn effective_worker_wire_keepalive_ms(state: &AppState) -> u16 {
    if let Some(explicit) = state.placement.wire_keepalive_ms {
        return explicit;
    }
    if let Some(power) = state.config.device_power_snapshot()
        && (!power.is_charging || is_wired_cluster_transport(power.preferred_transport.as_deref()))
    {
        return 0;
    }
    state.placement.effective_wire_keepalive_ms()
}

/// Checks worker opt-in, charging, thermal (`< THERMAL_STATUS_MODERATE`), and live paired-peer
/// guardrails for an inbound `RingFrameKind::GpuWake` hint, updating rejection/suppression counters.
fn check_worker_gpu_prewake_policy(state: &AppState) -> bool {
    state.ring_telemetry.touch_rx();
    let cli_opt_in = state.placement.gpu_prewake;
    let embedded_opt_in = crate::embedded::embedded_gpu_prewake_opt_in();
    if !cli_opt_in && !embedded_opt_in {
        state
            .ring_telemetry
            .gpu_prewake_rejected_disabled
            .fetch_add(1, Ordering::Relaxed);
        return false;
    }
    let snapshot_blocked = state.config.device_power_snapshot().is_some_and(|power| {
        !power.is_charging
            || power.thermal_throttling
            || power.thermal_status_level >= crate::embedded::THERMAL_STATUS_MODERATE
    });
    let live_peers = state
        .config
        .cluster_peers
        .len()
        .max(crate::embedded::embedded_paired_peer_count());
    let embedded_blocked =
        embedded_opt_in && !cli_opt_in && !crate::embedded::is_gpu_prewake_permitted(live_peers);
    if snapshot_blocked || embedded_blocked {
        state
            .ring_telemetry
            .gpu_prewake_suppressed_battery
            .fetch_add(1, Ordering::Relaxed);
        return false;
    }
    true
}

/// Evaluates opt-in, charging, thermal (`< THERMAL_STATUS_MODERATE`), and paired-peer guardrails
/// for an inbound `RingFrameKind::GpuWake` hint, updating [`AppState::ring_telemetry`] counters.
pub(crate) fn evaluate_worker_gpu_prewake_gate(state: &AppState) -> bool {
    if !check_worker_gpu_prewake_policy(state) {
        return false;
    }
    state
        .ring_telemetry
        .gpu_prewake_accepted
        .fetch_add(1, Ordering::Relaxed);
    true
}

/// Evaluates a worker's opt-in `RingFrameKind::GpuWake` hint against both `[placement].gpu_prewake`
/// (strictly `false` by default!) and live battery/thermal guardrails before touching the GPU.
pub(crate) async fn handle_worker_gpu_prewake(
    state: &AppState,
    executor: &Arc<dyn LayerRangeExecutor>,
    wake: RingBinaryGpuWakeFrame,
) {
    if !check_worker_gpu_prewake_policy(state) {
        return;
    }
    if !executor.is_gpu_prewake_enabled() {
        state
            .ring_telemetry
            .gpu_prewake_rejected_disabled
            .fetch_add(1, Ordering::Relaxed);
        return;
    }
    if state
        .ring_telemetry
        .gpu_active_within_ms(GPU_ALREADY_HOT_WINDOW_MS)
    {
        tracing::trace!(
            seq_pos = wake.seq_pos,
            window_ms = GPU_ALREADY_HOT_WINDOW_MS,
            "Suppressed opt-in GPU prewake because local GPU is already hot"
        );
        return;
    }
    state
        .ring_telemetry
        .gpu_prewake_accepted
        .fetch_add(1, Ordering::Relaxed);
    let clamped_ms = wake.budget_ms.clamp(1, MAX_GPU_PREWAKE_MS);
    let exec_c = Arc::clone(executor);
    let seq_pos = wake.seq_pos;
    if let Err(join_err) = tokio::task::spawn_blocking(move || {
        let dispatched = exec_c.prewake_gpu(clamped_ms);
        tracing::trace!(
            seq_pos,
            budget_ms = clamped_ms,
            dispatched,
            "Executed opt-in GPU prewake"
        );
    })
    .await
    {
        tracing::debug!(error = %join_err, "Worker GPU prewake task cancelled");
    }
}
