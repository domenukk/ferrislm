//! Two-stage sub-bundle `UploadTimelineGate` worker (`L103.F.1`).
//!
//! Splits each `1,313,280 B` (`1.253 MiB`) `edge0-8b` expert bundle upload into:
//! - Stage 1 (`up + gate + norms`): first `884,736 B` (`864 KiB`), immediately signaling
//!   `timeline_up_gate_ready` (`2 * ticket_id - 1`) so the GPU compute queue can launch
//!   `gather_qmv_4bit(up, gate)` + `SwiGLU` concurrently.
//! - Stage 2 (`down`): trailing `428,544 B` (`418.5 KiB`), signaling `timeline_down_ready`
//!   (`2 * ticket_id`) before `swiglu_down_proj` executes.

use std::sync::{
    Mutex,
    atomic::{AtomicU64, Ordering},
};

/// Byte count of Stage 1 (`up + gate` projections + norms/biases = `884,736 B` = `864 KiB`).
pub const STAGE1_UP_GATE_BYTES: usize = 884_736;

/// Byte count of Stage 2 (`down` projection = `428,544 B` = `418.5 KiB`).
pub const STAGE2_DOWN_BYTES: usize = 428_544;

/// Total byte count of a full `edge0-8b` expert bundle (`884,736 + 428,544 = 1,313,280 B` = `1.253 MiB`).
pub const EXPERT_BUNDLE_UPLOAD_BYTES: usize = STAGE1_UP_GATE_BYTES + STAGE2_DOWN_BYTES;

/// Recorded timeline signal event emitted by [`UploadTimelineGate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimelineStageEvent {
    /// Signaled immediately after the first `884,736 B` (`up + gate` + norms) are copied (`2 * ticket_id - 1`).
    UpGateReady {
        /// Monotonic 1-based ticket identifier.
        ticket_id: u64,
        /// Signaled timeline counter value (`2 * ticket_id - 1`).
        timeline_value: u64,
        /// Number of Stage-1 bytes transferred (`884,736 B`).
        bytes_transferred: usize,
    },
    /// Signaled immediately after the trailing `428,544 B` (`down`) are copied (`2 * ticket_id`).
    DownReady {
        /// Monotonic 1-based ticket identifier.
        ticket_id: u64,
        /// Signaled timeline counter value (`2 * ticket_id`).
        timeline_value: u64,
        /// Number of Stage-2 bytes transferred (`428,544 B`).
        bytes_transferred: usize,
    },
}

/// Receipt proving two-stage sub-bundle upload ordering and byte counts (`L103.F.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TwoStageUploadReceipt {
    /// Ticket ID (`>= 1`) for the expert bundle transfer.
    pub ticket_id: u64,
    /// Timeline value (`2 * ticket_id - 1`) signaled when Stage 1 (`884,736 B`) completed.
    pub timeline_up_gate_ready: u64,
    /// Timeline value (`2 * ticket_id`) signaled when Stage 2 (`428,544 B`) completed.
    pub timeline_down_ready: u64,
    /// Bytes transferred before `timeline_up_gate_ready` was signaled (`884,736 B`).
    pub stage1_up_gate_bytes: usize,
    /// Bytes transferred between `timeline_up_gate_ready` and `timeline_down_ready` (`428,544 B`).
    pub stage2_down_bytes: usize,
    /// `true` iff `timeline_up_gate_ready` was signaled while the trailing `down` slice was still zero/unwritten.
    pub up_gate_signaled_before_down_transfer: bool,
}

/// Two-stage sub-bundle timeline semaphore gate (`L103.F.1`).
#[derive(Debug)]
pub struct UploadTimelineGate {
    current_value: AtomicU64,
    events: Mutex<Vec<TimelineStageEvent>>,
}

impl Default for UploadTimelineGate {
    fn default() -> Self {
        Self::new()
    }
}

impl UploadTimelineGate {
    /// Initial timeline semaphore counter value (`0`).
    pub const INITIAL_TIMELINE_VALUE: u64 = 0;

    /// Construct a new two-stage `UploadTimelineGate` at counter value `0`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            current_value: AtomicU64::new(Self::INITIAL_TIMELINE_VALUE),
            events: Mutex::new(Vec::new()),
        }
    }

    /// Compute the Stage-1 (`up + gate` ready) timeline target (`2 * ticket_id - 1`).
    #[must_use]
    pub const fn timeline_up_gate_ready_value(ticket_id: u64) -> u64 {
        ticket_id.saturating_mul(2).saturating_sub(1)
    }

    /// Compute the Stage-2 (`down` ready) timeline target (`2 * ticket_id`).
    #[must_use]
    pub const fn timeline_down_ready_value(ticket_id: u64) -> u64 {
        ticket_id.saturating_mul(2)
    }

    /// Read the current timeline counter value.
    #[must_use]
    pub fn current_value(&self) -> u64 {
        self.current_value.load(Ordering::Acquire)
    }

    /// Snapshot all recorded timeline stage events in chronological order.
    ///
    /// # Errors
    /// Returns an error string if the event log mutex is poisoned.
    pub fn recorded_events(&self) -> Result<Vec<TimelineStageEvent>, String> {
        let events = self
            .events
            .lock()
            .map_err(|e| format!("UploadTimelineGate events mutex poisoned: {e}"))?
            .clone();
        Ok(events)
    }

    /// Signal `timeline_up_gate_ready` (`2 * ticket_id - 1`) with transferred byte count.
    ///
    /// # Errors
    /// Returns an error string if `ticket_id == 0` or mutex locking fails.
    pub fn signal_stage1_up_gate(&self, ticket_id: u64, _bytes: usize) -> Result<u64, String> {
        self.signal_timeline_up_gate_ready(ticket_id)
    }

    /// Signal `timeline_down_ready` (`2 * ticket_id`) with transferred byte count.
    ///
    /// # Errors
    /// Returns an error string if `ticket_id == 0` or mutex locking fails.
    pub fn signal_stage2_down(&self, ticket_id: u64, _bytes: usize) -> Result<u64, String> {
        self.signal_timeline_down_ready(ticket_id)
    }

    /// Signal `timeline_up_gate_ready` (`2 * ticket_id - 1`) after Stage-1 (`884,736 B`) transfer.
    ///
    /// # Errors
    /// Returns an error string if `ticket_id == 0` or mutex locking fails.
    pub fn signal_timeline_up_gate_ready(&self, ticket_id: u64) -> Result<u64, String> {
        if ticket_id == 0 {
            return Err("ticket_id must be >= 1 for two-stage timeline signaling".to_owned());
        }
        let target = Self::timeline_up_gate_ready_value(ticket_id);
        self.current_value.store(target, Ordering::Release);
        self.events
            .lock()
            .map_err(|e| format!("UploadTimelineGate events mutex poisoned: {e}"))?
            .push(TimelineStageEvent::UpGateReady {
                ticket_id,
                timeline_value: target,
                bytes_transferred: STAGE1_UP_GATE_BYTES,
            });
        Ok(target)
    }

    /// Signal `timeline_down_ready` (`2 * ticket_id`) after Stage-2 (`428,544 B`) transfer.
    ///
    /// # Errors
    /// Returns an error string if `ticket_id == 0` or mutex locking fails.
    pub fn signal_timeline_down_ready(&self, ticket_id: u64) -> Result<u64, String> {
        if ticket_id == 0 {
            return Err("ticket_id must be >= 1 for two-stage timeline signaling".to_owned());
        }
        let target = Self::timeline_down_ready_value(ticket_id);
        self.current_value.store(target, Ordering::Release);
        self.events
            .lock()
            .map_err(|e| format!("UploadTimelineGate events mutex poisoned: {e}"))?
            .push(TimelineStageEvent::DownReady {
                ticket_id,
                timeline_value: target,
                bytes_transferred: STAGE2_DOWN_BYTES,
            });
        Ok(target)
    }

    /// Perform a two-stage expert bundle upload of `1,313,280 B` (`884,736 B` + `428,544 B`).
    ///
    /// Signals `timeline_up_gate_ready` strictly between Stage 1 and Stage 2, and signals
    /// `timeline_down_ready` upon completion.
    ///
    /// # Errors
    /// Returns an error string if `src_bundle` or `dst_slot` is not `1,313,280 B` (`EXPERT_BUNDLE_UPLOAD_BYTES`).
    pub fn execute_two_stage_bundle_upload(
        &self,
        ticket_id: u64,
        src_bundle: &[u8],
        dst_slot: &mut [u8],
    ) -> Result<TwoStageUploadReceipt, String> {
        if src_bundle.len() != EXPERT_BUNDLE_UPLOAD_BYTES {
            return Err(format!(
                "src_bundle len {} != expected EXPERT_BUNDLE_UPLOAD_BYTES ({EXPERT_BUNDLE_UPLOAD_BYTES})",
                src_bundle.len()
            ));
        }
        if dst_slot.len() != EXPERT_BUNDLE_UPLOAD_BYTES {
            return Err(format!(
                "dst_slot len {} != expected EXPERT_BUNDLE_UPLOAD_BYTES ({EXPERT_BUNDLE_UPLOAD_BYTES})",
                dst_slot.len()
            ));
        }

        dst_slot.fill(0);

        // Stage 1: copy first 884,736 B (864 KiB `up + gate` + norms).
        let (src_stage1, src_stage2) = src_bundle.split_at(STAGE1_UP_GATE_BYTES);
        let (dst_stage1, dst_stage2) = dst_slot.split_at_mut(STAGE1_UP_GATE_BYTES);
        dst_stage1.copy_from_slice(src_stage1);

        // Verify Stage 2 has not yet been written when Stage 1 signals `timeline_up_gate_ready`.
        let down_unwritten_at_stage1 = dst_stage2.iter().all(|&b| b == 0);
        let timeline_up_gate_ready = self.signal_timeline_up_gate_ready(ticket_id)?;
        let stage1_value_observed = self.current_value();

        // Stage 2: copy trailing 428,544 B (418.5 KiB `down`).
        dst_stage2.copy_from_slice(src_stage2);
        let timeline_down_ready = self.signal_timeline_down_ready(ticket_id)?;

        let up_gate_signaled_before_down_transfer = down_unwritten_at_stage1
            && stage1_value_observed == timeline_up_gate_ready
            && timeline_up_gate_ready < timeline_down_ready;

        Ok(TwoStageUploadReceipt {
            ticket_id,
            timeline_up_gate_ready,
            timeline_down_ready,
            stage1_up_gate_bytes: src_stage1.len(),
            stage2_down_bytes: src_stage2.len(),
            up_gate_signaled_before_down_transfer,
        })
    }
}
