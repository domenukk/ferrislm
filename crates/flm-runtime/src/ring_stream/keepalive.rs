//! Active Wi-Fi power-save keep-alive scheduler (`RingFrameKind::KeepAlive`), in-band `FLMR`
//! frame control, per-hop worker compute EMA + `amax` telemetry, and opt-in `GpuWake` codec.
//!
//! Keep-alive frames are strictly 6-byte header-only packets transmitted ONLY on active ring
//! links while a compute frame moved within [`ACTIVE_KEEPALIVE_WINDOW`] (`1,500 ms`). Once idle,
//! the writer suspends its timer via `std::future::pending()` for zero CPU/battery wakeups.

use std::{
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

pub use flm_config::placement::{DEFAULT_RING_KEEPALIVE_MS, MAX_RING_KEEPALIVE_MS};
pub use flm_engine::device::CHECKPOINT_DROP_ALL_SLOTS as DROP_ALL_CHECKPOINT_SLOTS;

use super::{
    RING_FRAME_HEADER_BYTES, RING_FRAME_MAGIC, RING_FRAME_VERSION, RingFrameKind, RingStreamError,
    codec::{WireReader, push_preamble},
};

/// Active window (`1,500 ms`) after the last compute frame during which keep-alives may fire.
pub const ACTIVE_KEEPALIVE_WINDOW_MS: u64 = 1_500;

/// Active duration after the last compute frame before keep-alive timers suspend completely.
pub const ACTIVE_KEEPALIVE_WINDOW: Duration = Duration::from_millis(ACTIVE_KEEPALIVE_WINDOW_MS);

/// Maximum valid checkpoint slot identifier (`0..=65534`; `0xFFFF` = drop all).
pub const MAX_CHECKPOINT_SLOT_ID: u16 = 0xFFFE;

/// Maximum GPU pre-wake budget honored on any worker (`35 ms`).
pub const MAX_GPU_PREWAKE_MS: u16 = flm_engine::device::MAX_GPU_PREWAKE_BUDGET_MS;

/// Prior-sample weight in per-hop compute latency exponential moving averages (`0.7`).
pub const STAGE_EMA_PREV_WEIGHT: f32 = 0.7;

/// New-sample weight in per-hop compute latency exponential moving averages (`0.3`).
pub const STAGE_EMA_SAMPLE_WEIGHT: f32 = 0.3;

/// Fixed 6-byte zero-allocation `FLMR` v1 `KeepAlive` frame (`magic + version + kind`).
pub const KEEPALIVE_WIRE_FRAME: [u8; RING_FRAME_HEADER_BYTES] = [
    RING_FRAME_MAGIC[0],
    RING_FRAME_MAGIC[1],
    RING_FRAME_MAGIC[2],
    RING_FRAME_MAGIC[3],
    RING_FRAME_VERSION,
    RingFrameKind::KeepAlive.as_tag(),
];

const CTRL_FLAG_SPEC_VERIFY: u8 = 0x01;
const CTRL_FLAG_RESET_BEFORE: u8 = 0x02;
const CTRL_FLAG_ROLLBACK_POS: u8 = 0x04;
const CTRL_FLAG_SAVE_SLOT: u8 = 0x08;
const CTRL_FLAG_LOAD_SLOT: u8 = 0x10;
const CTRL_FLAG_DROP_SLOT_0: u8 = 0x20;
const CTRL_FLAG_DROP_SLOT_1: u8 = 0x40;
const CTRL_FLAG_KNOWN_MASK: u8 = CTRL_FLAG_SPEC_VERIFY
    | CTRL_FLAG_RESET_BEFORE
    | CTRL_FLAG_ROLLBACK_POS
    | CTRL_FLAG_SAVE_SLOT
    | CTRL_FLAG_LOAD_SLOT
    | CTRL_FLAG_DROP_SLOT_0
    | CTRL_FLAG_DROP_SLOT_1;

/// Returns the fixed 6-byte `FLMR` `KeepAlive` wire frame with zero heap allocation.
#[must_use]
pub const fn encode_keepalive_frame() -> [u8; RING_FRAME_HEADER_BYTES] {
    KEEPALIVE_WIRE_FRAME
}

/// Returns `true` iff `raw` is an exact 6-byte `FLMR` v1 `KeepAlive` frame.
#[must_use]
pub fn is_keepalive_frame(raw: &[u8]) -> bool {
    raw == KEEPALIVE_WIRE_FRAME
}

/// Computes the next keep-alive wakeup deadline, or `None` when the timer must stay suspended.
///
/// Returns `None` whenever `interval_ms == 0`, no compute frame has ever been transmitted, or
/// more than [`ACTIVE_KEEPALIVE_WINDOW`] has elapsed since `last_data_tx`.
#[must_use]
pub fn next_keepalive_deadline(
    last_data_tx: Option<Instant>,
    last_any_tx: Instant,
    now: Instant,
    interval_ms: u16,
) -> Option<Instant> {
    if interval_ms == 0 {
        return None;
    }
    let data_at = last_data_tx?;
    if now.saturating_duration_since(data_at) > ACTIVE_KEEPALIVE_WINDOW {
        return None;
    }
    let interval = Duration::from_millis(u64::from(interval_ms));
    let due = last_any_tx.checked_add(interval)?;
    let window_end = data_at.checked_add(ACTIVE_KEEPALIVE_WINDOW)?;
    if due > window_end { None } else { Some(due) }
}

/// Returns the current Unix epoch timestamp in milliseconds (saturating to `0` on clock error).
#[must_use]
pub fn current_epoch_ms() -> u64 {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(dur) => dur
            .as_secs()
            .saturating_mul(1_000)
            .saturating_add(u64::from(dur.subsec_millis())),
        Err(_before_epoch) => 0,
    }
}

/// Point-in-time snapshot of [`RingKeepAliveTelemetry`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RingKeepAliveSnapshot {
    /// Total 6-byte `KeepAlive` frames transmitted on active ring sockets.
    pub keepalive_frames_sent: u64,
    /// Total 6-byte `KeepAlive` frames received from ring peers.
    pub keepalive_frames_received: u64,
    /// Unix epoch timestamp (ms) of the most recent inbound frame or keep-alive (`0` if none).
    pub last_rx_epoch_ms: u64,
}

/// Lock-free atomic keep-alive and link-liveness counters.
#[derive(Debug, Default)]
pub struct RingKeepAliveTelemetry {
    keepalive_frames_sent: AtomicU64,
    keepalive_frames_received: AtomicU64,
    last_rx_epoch_ms: AtomicU64,
}

impl RingKeepAliveTelemetry {
    /// Creates zero-initialized keep-alive counters.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            keepalive_frames_sent: AtomicU64::new(0),
            keepalive_frames_received: AtomicU64::new(0),
            last_rx_epoch_ms: AtomicU64::new(0),
        }
    }

    /// Records one outbound 6-byte `KeepAlive` frame.
    pub fn record_sent(&self) {
        self.keepalive_frames_sent.fetch_add(1, Ordering::Relaxed);
    }

    /// Records one inbound 6-byte `KeepAlive` frame and refreshes `last_rx_epoch_ms`.
    pub fn record_received(&self) {
        self.keepalive_frames_received
            .fetch_add(1, Ordering::Relaxed);
        self.touch_rx();
    }

    /// Refreshes `last_rx_epoch_ms` on any inbound binary frame.
    pub fn touch_rx(&self) {
        self.last_rx_epoch_ms
            .store(current_epoch_ms(), Ordering::Relaxed);
    }

    /// Reads a point-in-time counter snapshot.
    #[must_use]
    pub fn snapshot(&self) -> RingKeepAliveSnapshot {
        RingKeepAliveSnapshot {
            keepalive_frames_sent: self.keepalive_frames_sent.load(Ordering::Relaxed),
            keepalive_frames_received: self.keepalive_frames_received.load(Ordering::Relaxed),
            last_rx_epoch_ms: self.last_rx_epoch_ms.load(Ordering::Relaxed),
        }
    }
}

/// In-band atomic session control directives piggybacked onto a [`super::LayerRangeBinaryForwardFrame`].
///
/// Executed on every worker hop before `forward_layer_range` in strict canonical order:
/// `rollback_to_pos -> save_slot -> drop_slots -> reset_before -> load_slot`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RingFrameControl {
    /// Tags a multi-token speculative verification batch (`spec` worker EMA bucket).
    pub spec_verify: bool,
    /// Resets active session KV/recurrent state to `0` (keeping saved checkpoints) before `load_slot`.
    pub reset_before: bool,
    /// Optional sequence position to truncate active session state back to first.
    pub rollback_to_pos: Option<u32>,
    /// Optional checkpoint slot (`0..=65534`) to snapshot before `drop_slots`/`reset_before`.
    pub save_slot: Option<u16>,
    /// Optional checkpoint slot (`0..=65534`) to restore before executing the forward.
    pub load_slot: Option<u16>,
    /// Up to two optional checkpoint slots to free (`0..=65534` or [`DROP_ALL_CHECKPOINT_SLOTS`]).
    pub drop_slots: [Option<u16>; 2],
}

impl RingFrameControl {
    /// Returns `true` when no control directive is active (zero wire overhead).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        !self.spec_verify
            && !self.reset_before
            && self.rollback_to_pos.is_none()
            && self.save_slot.is_none()
            && self.load_slot.is_none()
            && self.drop_slots[0].is_none()
            && self.drop_slots[1].is_none()
    }

    /// Returns `true` when any in-band checkpoint mutation (`save`, `load`, or `drop`) is queued
    /// and therefore cannot travel over legacy HTTP transport without silent data loss.
    #[must_use]
    pub const fn has_checkpoint_or_state_op(&self) -> bool {
        self.save_slot.is_some()
            || self.load_slot.is_some()
            || self.drop_slots[0].is_some()
            || self.drop_slots[1].is_some()
    }

    /// Validates slot identifiers against reserved sentinels.
    ///
    /// # Errors
    /// Returns [`RingStreamError::Codec`] if `save_slot` or `load_slot` equals `0xFFFF`.
    pub fn validate(&self) -> Result<(), RingStreamError> {
        if self.save_slot == Some(DROP_ALL_CHECKPOINT_SLOTS) {
            return Err(RingStreamError::Codec(
                "RingFrameControl.save_slot cannot equal DROP_ALL_CHECKPOINT_SLOTS (0xffff)"
                    .to_owned(),
            ));
        }
        if self.load_slot == Some(DROP_ALL_CHECKPOINT_SLOTS) {
            return Err(RingStreamError::Codec(
                "RingFrameControl.load_slot cannot equal DROP_ALL_CHECKPOINT_SLOTS (0xffff)"
                    .to_owned(),
            ));
        }
        Ok(())
    }

    /// Records a checkpoint drop slot (`0..=65534` or [`DROP_ALL_CHECKPOINT_SLOTS`]) into [`Self::drop_slots`].
    pub const fn push_drop_slot(&mut self, slot: u16) {
        if slot == DROP_ALL_CHECKPOINT_SLOTS {
            self.drop_slots = [Some(DROP_ALL_CHECKPOINT_SLOTS), None];
        } else if matches!(self.drop_slots[0], Some(DROP_ALL_CHECKPOINT_SLOTS)) {
            // Drop-all already subsumes every individual checkpoint slot.
        } else if self.drop_slots[0].is_none()
            || matches!(self.drop_slots[0], Some(existing) if existing == slot)
        {
            self.drop_slots[0] = Some(slot);
        } else {
            self.drop_slots[1] = Some(slot);
        }
    }

    pub(super) fn push_wire(&self, out: &mut Vec<u8>) -> Result<(), RingStreamError> {
        self.validate()?;
        let mut cflags = 0_u8;
        if self.spec_verify {
            cflags |= CTRL_FLAG_SPEC_VERIFY;
        }
        if self.reset_before {
            cflags |= CTRL_FLAG_RESET_BEFORE;
        }
        if self.rollback_to_pos.is_some() {
            cflags |= CTRL_FLAG_ROLLBACK_POS;
        }
        if self.save_slot.is_some() {
            cflags |= CTRL_FLAG_SAVE_SLOT;
        }
        if self.load_slot.is_some() {
            cflags |= CTRL_FLAG_LOAD_SLOT;
        }
        if self.drop_slots[0].is_some() {
            cflags |= CTRL_FLAG_DROP_SLOT_0;
        }
        if self.drop_slots[1].is_some() {
            cflags |= CTRL_FLAG_DROP_SLOT_1;
        }
        out.push(cflags);
        if let Some(pos) = self.rollback_to_pos {
            out.extend_from_slice(&pos.to_le_bytes());
        }
        if let Some(slot) = self.save_slot {
            out.extend_from_slice(&slot.to_le_bytes());
        }
        if let Some(slot) = self.load_slot {
            out.extend_from_slice(&slot.to_le_bytes());
        }
        if let Some(slot) = self.drop_slots[0] {
            out.extend_from_slice(&slot.to_le_bytes());
        }
        if let Some(slot) = self.drop_slots[1] {
            out.extend_from_slice(&slot.to_le_bytes());
        }
        Ok(())
    }

    pub(super) fn read_wire(r: &mut WireReader<'_>) -> Result<Self, RingStreamError> {
        let cflags = r.read_u8("control.flags")?;
        if cflags & !CTRL_FLAG_KNOWN_MASK != 0 {
            return Err(RingStreamError::Codec(format!(
                "unknown RingFrameControl flags {cflags:#04x}"
            )));
        }
        let rollback_to_pos = if cflags & CTRL_FLAG_ROLLBACK_POS != 0 {
            Some(r.read_u32("control.rollback_to_pos")?)
        } else {
            None
        };
        let save_slot = if cflags & CTRL_FLAG_SAVE_SLOT != 0 {
            Some(r.read_u16("control.save_slot")?)
        } else {
            None
        };
        let load_slot = if cflags & CTRL_FLAG_LOAD_SLOT != 0 {
            Some(r.read_u16("control.load_slot")?)
        } else {
            None
        };
        let drop_slot_0 = if cflags & CTRL_FLAG_DROP_SLOT_0 != 0 {
            Some(r.read_u16("control.drop_slot_0")?)
        } else {
            None
        };
        let drop_slot_1 = if cflags & CTRL_FLAG_DROP_SLOT_1 != 0 {
            Some(r.read_u16("control.drop_slot_1")?)
        } else {
            None
        };
        let ctrl = Self {
            spec_verify: cflags & CTRL_FLAG_SPEC_VERIFY != 0,
            reset_before: cflags & CTRL_FLAG_RESET_BEFORE != 0,
            rollback_to_pos,
            save_slot,
            load_slot,
            drop_slots: [drop_slot_0, drop_slot_1],
        };
        ctrl.validate()?;
        Ok(ctrl)
    }
}

/// Per-hop worker compute EMA and activation magnitude summary accumulated around a ring lap.
#[derive(Debug, Clone, Copy, Default)]
pub struct RingStageTelemetry {
    /// Worker EMA compute time (ms) for single-token decode steps (`one`).
    pub one_ema_ms: f32,
    /// Worker EMA compute time (ms) for speculative draft verification steps (`spec`).
    pub spec_ema_ms: f32,
    /// Worker EMA compute time (ms) for prompt prefill batches (`pre`).
    pub prefill_ema_ms: f32,
    /// Cumulative sum of worker local compute durations (ms) across all hops in this lap.
    pub total_worker_compute_ms: f32,
    /// Maximum finite activation magnitude (`max(|x|)`) across all worker hops in this lap.
    pub wire_amax: f32,
    /// Number of worker stages folded into this telemetry record.
    pub hop_count: u16,
}

impl PartialEq for RingStageTelemetry {
    fn eq(&self, other: &Self) -> bool {
        self.one_ema_ms.to_bits() == other.one_ema_ms.to_bits()
            && self.spec_ema_ms.to_bits() == other.spec_ema_ms.to_bits()
            && self.prefill_ema_ms.to_bits() == other.prefill_ema_ms.to_bits()
            && self.total_worker_compute_ms.to_bits() == other.total_worker_compute_ms.to_bits()
            && self.wire_amax.to_bits() == other.wire_amax.to_bits()
            && self.hop_count == other.hop_count
    }
}

impl Eq for RingStageTelemetry {}

impl RingStageTelemetry {
    /// Returns `true` when no worker hop has populated telemetry (`0` wire overhead).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.hop_count == 0
            && self.one_ema_ms.to_bits() == 0
            && self.spec_ema_ms.to_bits() == 0
            && self.prefill_ema_ms.to_bits() == 0
            && self.total_worker_compute_ms.to_bits() == 0
            && self.wire_amax.to_bits() == 0
    }

    /// Folds one worker hop's local compute sample, updated stage EMAs, and activation `amax`.
    #[must_use]
    pub fn accumulate_hop(
        self,
        local_compute_ms: f32,
        local_amax: f32,
        stage_one_ema_ms: f32,
        stage_spec_ema_ms: f32,
        stage_prefill_ema_ms: f32,
    ) -> Self {
        let safe_local = if local_compute_ms.is_finite() && local_compute_ms >= 0.0 {
            local_compute_ms
        } else {
            0.0
        };
        let safe_amax = if local_amax.is_finite() && local_amax >= 0.0 {
            local_amax
        } else {
            0.0
        };
        Self {
            one_ema_ms: self.one_ema_ms + sanitize_nonneg_f32(stage_one_ema_ms),
            spec_ema_ms: self.spec_ema_ms + sanitize_nonneg_f32(stage_spec_ema_ms),
            prefill_ema_ms: self.prefill_ema_ms + sanitize_nonneg_f32(stage_prefill_ema_ms),
            total_worker_compute_ms: self.total_worker_compute_ms + safe_local,
            wire_amax: self.wire_amax.max(safe_amax),
            hop_count: self.hop_count.saturating_add(1),
        }
    }

    pub(super) fn push_wire(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.one_ema_ms.to_bits().to_le_bytes());
        out.extend_from_slice(&self.spec_ema_ms.to_bits().to_le_bytes());
        out.extend_from_slice(&self.prefill_ema_ms.to_bits().to_le_bytes());
        out.extend_from_slice(&self.total_worker_compute_ms.to_bits().to_le_bytes());
        out.extend_from_slice(&self.wire_amax.to_bits().to_le_bytes());
        out.extend_from_slice(&self.hop_count.to_le_bytes());
    }

    pub(super) fn read_wire(r: &mut WireReader<'_>) -> Result<Self, RingStreamError> {
        Ok(Self {
            one_ema_ms: f32::from_bits(r.read_u32("telemetry.one_ema_ms")?),
            spec_ema_ms: f32::from_bits(r.read_u32("telemetry.spec_ema_ms")?),
            prefill_ema_ms: f32::from_bits(r.read_u32("telemetry.prefill_ema_ms")?),
            total_worker_compute_ms: f32::from_bits(r.read_u32("telemetry.total_compute_ms")?),
            wire_amax: f32::from_bits(r.read_u32("telemetry.wire_amax")?),
            hop_count: r.read_u16("telemetry.hop_count")?,
        })
    }
}

fn sanitize_nonneg_f32(val: f32) -> f32 {
    if val.is_finite() && val >= 0.0 {
        val
    } else {
        0.0
    }
}

/// Updates a worker stage compute latency EMA (`ema = 0.7 * prev + 0.3 * cur`).
#[must_use]
pub fn update_stage_ema_ms(prev_ms: f32, sample_ms: f32) -> f32 {
    let cur = sanitize_nonneg_f32(sample_ms);
    if prev_ms.is_finite() && prev_ms > 0.0 {
        STAGE_EMA_PREV_WEIGHT.mul_add(prev_ms, STAGE_EMA_SAMPLE_WEIGHT * cur)
    } else {
        cur
    }
}

/// Ground-truth lap timing and activation diagnostic recorded on `Phone 0` upon ring completion.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RingLapTelemetrySnapshot {
    /// End-to-end wall-clock lap latency on `Phone 0` in milliseconds.
    pub last_lap_ms: f32,
    /// Sum of local compute times reported across all worker hops in this lap (ms).
    pub total_worker_compute_ms: f32,
    /// Fraction of lap time spent on network/transport `((lap - compute) / lap).clamp(0, 1)`.
    pub network_share: f32,
    /// Sum of per-worker single-token decode EMAs (ms).
    pub one_ema_ms: f32,
    /// Sum of per-worker speculative verify EMAs (ms).
    pub spec_ema_ms: f32,
    /// Sum of per-worker prompt prefill EMAs (ms).
    pub prefill_ema_ms: f32,
    /// Maximum finite activation `|x|` recorded across all worker hops on this lap.
    pub wire_amax: f32,
    /// Number of worker hops that contributed to this lap.
    pub hop_count: u16,
}

impl RingLapTelemetrySnapshot {
    /// Derives a [`RingLapTelemetrySnapshot`] from head wall-clock `lap_ms` and `stage`.
    #[must_use]
    pub fn from_stage(lap_ms: f32, stage: RingStageTelemetry) -> Self {
        let safe_lap = sanitize_nonneg_f32(lap_ms);
        let safe_compute = sanitize_nonneg_f32(stage.total_worker_compute_ms);
        let network_share = if safe_lap > 0.0 {
            ((safe_lap - safe_compute) / safe_lap).clamp(0.0, 1.0)
        } else {
            0.0
        };
        Self {
            last_lap_ms: safe_lap,
            total_worker_compute_ms: safe_compute,
            network_share,
            one_ema_ms: sanitize_nonneg_f32(stage.one_ema_ms),
            spec_ema_ms: sanitize_nonneg_f32(stage.spec_ema_ms),
            prefill_ema_ms: sanitize_nonneg_f32(stage.prefill_ema_ms),
            wire_amax: sanitize_nonneg_f32(stage.wire_amax),
            hop_count: stage.hop_count,
        }
    }
}

/// Opt-in 12-byte `RingFrameKind::GpuWake` hint frame (strictly disabled by default!).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RingBinaryGpuWakeFrame {
    /// Sequence position about to arrive on the worker.
    pub seq_pos: u32,
    /// Requested GPU pre-wake budget in milliseconds (clamped by workers to `<= 35 ms`).
    pub budget_ms: u16,
}

impl RingBinaryGpuWakeFrame {
    /// Serializes this frame into 12 little-endian `FLMR` bytes (`magic + ver + kind + pos + ms`).
    #[must_use]
    pub fn encode(self) -> Vec<u8> {
        let mut out = Vec::with_capacity(12);
        push_preamble(&mut out, RingFrameKind::GpuWake);
        out.extend_from_slice(&self.seq_pos.to_le_bytes());
        out.extend_from_slice(&self.budget_ms.to_le_bytes());
        out
    }

    /// Decodes a `RingFrameKind::GpuWake` frame.
    ///
    /// # Errors
    /// Returns [`RingStreamError::Codec`] on wrong kind, truncation, or trailing bytes.
    pub fn decode(bytes: &[u8]) -> Result<Self, RingStreamError> {
        let mut r = WireReader::new(bytes);
        let kind = r.read_preamble()?;
        if kind != RingFrameKind::GpuWake {
            return Err(RingStreamError::Codec(format!(
                "expected GpuWake frame, got {kind:?}"
            )));
        }
        let frame = Self::decode_body(&mut r)?;
        r.finish()?;
        Ok(frame)
    }

    pub(super) fn decode_body(r: &mut WireReader<'_>) -> Result<Self, RingStreamError> {
        Ok(Self {
            seq_pos: r.read_u32("gpu_wake.seq_pos")?,
            budget_ms: r.read_u16("gpu_wake.budget_ms")?,
        })
    }
}

/// Outbound binary frame command sent from [`super::BinaryRingWsPool`] to its writer task.
pub(super) struct OutboundWriteCmd {
    pub(super) frame_bytes: tokio_tungstenite::tungstenite::Bytes,
    pub(super) ack: tokio::sync::oneshot::Sender<Result<(), RingStreamError>>,
}

/// Background writer loop multiplexing real outbound frames with active-only `8 ms` 6-byte
/// [`KEEPALIVE_WIRE_FRAME`] ticks while `now - last_data_tx <= 1,500 ms` and `!rx.is_empty()`.
///
/// Once [`ACTIVE_KEEPALIVE_WINDOW`] elapses without compute traffic, the timer branch resolves to
/// `std::future::pending()`, guaranteeing strictly zero idle CPU wakeups and zero battery drain.
pub(super) async fn run_conn_writer_loop<S>(
    mut sink: futures::stream::SplitSink<
        tokio_tungstenite::WebSocketStream<S>,
        tokio_tungstenite::tungstenite::Message,
    >,
    mut rx: tokio::sync::mpsc::Receiver<OutboundWriteCmd>,
    ws_url: String,
    alive: std::sync::Arc<std::sync::atomic::AtomicBool>,
    keepalive_eligible: bool,
    keepalive_ms: std::sync::Arc<std::sync::atomic::AtomicU16>,
    keepalive_telemetry: std::sync::Arc<RingKeepAliveTelemetry>,
) where
    S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin,
{
    use futures::SinkExt as _;
    use tokio_tungstenite::tungstenite::Message;

    let mut last_data_tx: Option<Instant> = None;
    let mut last_any_tx = Instant::now();
    loop {
        let interval = if keepalive_eligible && alive.load(Ordering::Relaxed) {
            keepalive_ms.load(Ordering::Relaxed)
        } else {
            0
        };
        let deadline = next_keepalive_deadline(last_data_tx, last_any_tx, Instant::now(), interval);
        let ka_sleep = async move {
            match deadline {
                Some(when) => tokio::time::sleep_until(tokio::time::Instant::from_std(when)).await,
                None => std::future::pending::<()>().await,
            }
        };
        tokio::select! {
            biased;
            maybe_cmd = rx.recv() => {
                let Some(cmd) = maybe_cmd else { break };
                let is_ka = is_keepalive_frame(&cmd.frame_bytes);
                let send_res = sink.send(Message::Binary(cmd.frame_bytes)).await;
                let now = Instant::now();
                last_any_tx = now;
                if !is_ka {
                    last_data_tx = Some(now);
                }
                let (failed, outcome) = match send_res {
                    Ok(()) => (false, Ok(())),
                    Err(err) => {
                        alive.store(false, Ordering::Release);
                        (
                            true,
                            Err(RingStreamError::Transport {
                                url: ws_url.clone(),
                                reason: format!("WebSocket binary send failed: {err}"),
                            }),
                        )
                    }
                };
                if let Err(_dropped) = cmd.ack.send(outcome) {
                    tracing::trace!(url = %ws_url, "Outbound ring WS caller dropped ack receiver");
                }
                if failed {
                    break;
                }
            }
            () = ka_sleep => {
                if !rx.is_empty() || !alive.load(Ordering::Acquire) {
                    continue;
                }
                let ka_msg = Message::Binary(KEEPALIVE_WIRE_FRAME.as_slice().into());
                if let Err(err) = sink.send(ka_msg).await {
                    tracing::debug!(url = %ws_url, error = %err, "Active keep-alive send failed");
                    alive.store(false, Ordering::Release);
                    break;
                }
                last_any_tx = Instant::now();
                keepalive_telemetry.record_sent();
            }
        }
    }
}
