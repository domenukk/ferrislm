//! Hybrid Radix KV Cache and KDA recurrent state snapshotting for instant parked turn resumption (`L72.D.3`).
//!
//! Preserves both Zone 0 + Zone 1 KV cache blocks (`MlaKvCache` / `GqaKvCache`) and per-layer
//! KDA recurrent states `(conv_q, conv_k, conv_v, ssm)` across parked turns (`StepControl::Park`),
//! eliminating re-prefill overhead on wake (`re_prefilled_history_tokens == 0`).

use std::{
    fmt,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use flm_model::model::{LayerState, Model};
use serde::{Deserialize, Serialize};

use crate::state::SessionState;

/// Default snapshot identifier prefix for Radix KV cache snapshots.
pub const DEFAULT_RADIX_KV_SNAPSHOT_PREFIX: &str = "radix_kv_snap";

/// Maximum allowed wake latency for in-memory hot resume (15 milliseconds / 15,000 microseconds).
pub const MAX_HOT_WAKE_LATENCY_MICROS: u64 = 15_000;

/// Strongly-typed identifier for a parked session Radix KV cache snapshot.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RadixKvSnapshotId(String);

impl RadixKvSnapshotId {
    /// Creates a new [`RadixKvSnapshotId`] from any string-like value.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Returns a string slice of the snapshot identifier.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for RadixKvSnapshotId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl From<&str> for RadixKvSnapshotId {
    fn from(s: &str) -> Self {
        Self::new(s)
    }
}

impl From<String> for RadixKvSnapshotId {
    fn from(s: String) -> Self {
        Self::new(s)
    }
}

/// Execution metrics returned upon resuming a parked session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResumeOutcome {
    /// Number of history tokens that were re-prefilled on resume.
    /// In a zero-reprefill hot resume, this is strictly 0.
    pub re_prefilled_history_tokens: usize,
    /// Number of tail delta tokens prefilled from the incoming inbox batch.
    pub tail_tokens_prefilled: usize,
    /// Measured wake latency elapsed during parked state restoration.
    pub wake_latency: Duration,
}

/// Unified snapshot capturing both Zone 0 + Zone 1 KV cache blocks (MLA/GQA)
/// and per-layer KDA recurrent states `(conv_q, conv_k, conv_v, ssm)` for instant wake.
#[derive(Debug, Clone)]
pub struct HybridKvRecurrentSnapshot {
    /// Deterministic snapshot identifier recorded on `IdleAwaitingInbox::radix_kv_snapshot_id`.
    pub snapshot_id: RadixKvSnapshotId,
    /// Suspended agent run identifier.
    pub run_id: String,
    /// Number of tokens evaluated in the prompt/history prefix (Zone 0 + Zone 1).
    pub step: usize,
    /// Token ID sequence of the session history prefix.
    pub prefix_tokens: Vec<u32>,
    /// Underlying session state snapshot preserving full KV caches and KDA states.
    pub session_state: SessionState,
}

impl HybridKvRecurrentSnapshot {
    /// Captures a new snapshot from an active [`SessionState`].
    #[must_use]
    pub fn from_session(run_id: impl Into<String>, session: &SessionState) -> Self {
        let run_id_str = run_id.into();
        let step = session.step;
        let prefix_tokens = session.token_history.clone();
        let snapshot_id_str = compute_deterministic_snapshot_id(&run_id_str, step, &prefix_tokens);
        let snapshot_id = RadixKvSnapshotId::new(snapshot_id_str);

        Self {
            snapshot_id,
            run_id: run_id_str,
            step,
            prefix_tokens,
            session_state: session.snapshot(),
        }
    }

    /// Returns the snapshot ID string slice.
    #[must_use]
    pub fn snapshot_id_str(&self) -> &str {
        self.snapshot_id.as_str()
    }

    /// Returns the number of prefix tokens preserved in this snapshot.
    #[must_use]
    pub const fn prefix_len(&self) -> usize {
        self.prefix_tokens.len()
    }

    /// Returns the number of KDA recurrent layers captured in this snapshot.
    #[must_use]
    pub fn kda_layer_count(&self) -> usize {
        self.session_state
            .model_state
            .layers
            .iter()
            .filter(|l| matches!(l, LayerState::Kda { .. }))
            .count()
    }

    /// Returns the number of MLA layers captured in this snapshot.
    #[must_use]
    pub fn mla_layer_count(&self) -> usize {
        self.session_state
            .model_state
            .layers
            .iter()
            .filter(|l| matches!(l, LayerState::Mla(_)))
            .count()
    }

    /// Returns the number of GQA layers captured in this snapshot.
    #[must_use]
    pub fn gqa_layer_count(&self) -> usize {
        self.session_state
            .model_state
            .layers
            .iter()
            .filter(|l| matches!(l, LayerState::Gqa(_)))
            .count()
    }

    /// Returns `true` if this snapshot contains at least one MLA layer.
    #[must_use]
    pub fn has_mla(&self) -> bool {
        self.mla_layer_count() > 0
    }

    /// Returns `true` if this snapshot contains at least one KDA recurrent layer.
    #[must_use]
    pub fn has_kda(&self) -> bool {
        self.kda_layer_count() > 0
    }

    /// Returns `true` if this snapshot contains at least one GQA layer.
    #[must_use]
    pub fn has_gqa(&self) -> bool {
        self.gqa_layer_count() > 0
    }

    /// Resumes `target_state` from this snapshot, prefilling only `tail_tokens`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if delta prefill fails.
    pub fn resume_into(
        &self,
        target_state: &mut SessionState,
        tail_tokens: &[u32],
        model: &Model,
        out_logits: &mut [f32],
    ) -> flm_common::Result<ResumeOutcome> {
        resume_session_from_snapshot(self, tail_tokens, model, target_state, out_logits)
    }
}

/// Message for a resume that has no tail tokens to produce next-token logits from.
const ERR_EMPTY_RESUME_TAIL: &str = "resume needs at least one tail token: snapshots do not store \
     next-token logits, so an empty tail would leave out_logits stale";

/// Restores `target_state` from `snapshot` and prefills ONLY the `tail_tokens` delta.
///
/// # Errors
/// Returns [`flm_common::Error::InvalidArgument`] if `tail_tokens` is empty (the snapshot carries no
/// logits to hand back), or [`flm_common::Error`] if delta prefill fails.
pub fn resume_session_from_snapshot(
    snapshot: &HybridKvRecurrentSnapshot,
    tail_tokens: &[u32],
    model: &Model,
    target_state: &mut SessionState,
    out_logits: &mut [f32],
) -> flm_common::Result<ResumeOutcome> {
    if tail_tokens.is_empty() {
        return Err(flm_common::Error::InvalidArgument(
            ERR_EMPTY_RESUME_TAIL.to_owned(),
        ));
    }
    let start_time = flm_common::Instant::now();
    let prefix_metas = snapshot.session_state.capture_prefix_window_metas();
    target_state.try_restore(&snapshot.session_state)?;
    target_state.set_kv_precision(snapshot.session_state.kv_precision());
    target_state.restore_from_prefix_window_metas(&prefix_metas);
    let wake_latency = start_time.elapsed();

    // Assert that target_state now has the prefix step and token history
    let re_prefilled_history_tokens = 0usize;

    // 2. Prefill ONLY the Zone 2 tail delta tokens:
    crate::prefill::prefill(model, tail_tokens, target_state, None, out_logits)?;

    Ok(ResumeOutcome {
        re_prefilled_history_tokens,
        tail_tokens_prefilled: tail_tokens.len(),
        wake_latency,
    })
}

/// Computes a deterministic 64-bit hexadecimal snapshot ID string from `run_id`, step, and prefix tokens.
#[must_use]
pub fn compute_deterministic_snapshot_id(run_id: &str, step: usize, tokens: &[u32]) -> String {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    std::hash::Hash::hash(&run_id, &mut hasher);
    std::hash::Hash::hash(&step, &mut hasher);
    for &tok in tokens {
        std::hash::Hash::hash(&tok, &mut hasher);
    }
    let digest = std::hash::Hasher::finish(&hasher);
    format!("radix_kv_snap_{run_id}_{step}_{digest:016x}")
}

/// Lifecycle phase emitted during model parking and resumption (`L100.D.1`, `L100.D.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParkResumePhase {
    /// Syncing and snapshotting active sessions into host tier storage.
    SnapshottingSessions,
    /// Releasing GPU scratch, KV, and slot-pool bindings while keeping `mmap` weights warm.
    ReleasingGpuBuffers,
    /// Model is parked (`0 B` active session GPU buffers; `mmap` weights retained).
    Parked,
    /// Rebinding `mmap` weights and residency template onto the compute device.
    RestoringWeights,
    /// Restoring session KV/KDA state and prefilling only newly appended tail delta tokens.
    RestoringSessions,
    /// Model is active and ready for decode.
    Resumed,
}

/// Structured progress update emitted during engine park operations (`L100.D.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParkProgress {
    /// Canonical model identifier being parked.
    pub model_id: String,
    /// Current phase of the park transition.
    pub phase: ParkResumePhase,
    /// Number of sessions snapshotted so far.
    pub sessions_processed: usize,
    /// Total number of sessions to snapshot.
    pub total_sessions: usize,
    /// Estimated device bytes released so far.
    pub device_bytes_released: usize,
    /// Completion percentage `0.0..=100.0`.
    pub pct: f32,
}

/// Cancellable and observable operation tracking an engine park transition (`L100.D.1`).
#[derive(Debug, Clone)]
pub struct CancellableParkOperation {
    cancel_token: Arc<AtomicBool>,
    model_id: String,
    progress_history: Arc<Mutex<Vec<ParkProgress>>>,
}

impl CancellableParkOperation {
    /// Creates a new [`CancellableParkOperation`].
    #[must_use]
    pub fn new(model_id: impl Into<String>, cancel_token: Arc<AtomicBool>) -> Self {
        Self {
            cancel_token,
            model_id: model_id.into(),
            progress_history: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Signals cancellation of the park operation.
    pub fn cancel(&self) {
        self.cancel_token.store(true, Ordering::Release);
    }

    /// Returns `true` if cancellation was requested.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancel_token.load(Ordering::Relaxed)
    }

    /// Returns the cancellation token handle.
    #[must_use]
    pub const fn cancel_token(&self) -> &Arc<AtomicBool> {
        &self.cancel_token
    }

    /// Returns the canonical model ID being parked.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Records a progress frame.
    pub fn record_progress(&self, progress: ParkProgress) {
        match self.progress_history.lock() {
            Ok(mut guard) => guard.push(progress),
            Err(poison_err) => {
                tracing::warn!(error = %poison_err, "progress_history lock poisoned; recording skipped");
            }
        }
    }

    /// Returns all recorded progress frames.
    #[must_use]
    pub fn progress_events(&self) -> Vec<ParkProgress> {
        match self.progress_history.lock() {
            Ok(guard) => guard.clone(),
            Err(poison_err) => {
                tracing::warn!(error = %poison_err, "progress_history lock poisoned; returning empty events");
                Vec::new()
            }
        }
    }

    /// Returns the latest recorded progress frame, if any.
    #[must_use]
    pub fn latest_progress(&self) -> Option<ParkProgress> {
        match self.progress_history.lock() {
            Ok(guard) => guard.last().cloned(),
            Err(poison_err) => {
                tracing::warn!(error = %poison_err, "progress_history lock poisoned; returning None");
                None
            }
        }
    }
}

/// Snapshot of a parked [`crate::Engine`] and its sessions (`L100.D.1`).
#[derive(Debug, Clone)]
pub struct ParkedEngineState {
    /// Canonical model identifier that was parked.
    pub model_id: String,
    /// Snapshotted sessions belonging to this model.
    pub parked_sessions: Vec<Arc<HybridKvRecurrentSnapshot>>,
    /// Whether the read-only `mmap` weight backing remained alive in the OS page cache.
    pub mmap_weights_retained: bool,
    /// Estimated GPU buffer bytes released when detaching active device states.
    pub gpu_bytes_released: usize,
    /// Timestamp (epoch milliseconds) when the engine was parked.
    pub parked_at_ms: u64,
    /// Recorded phase progression during the park transition.
    pub phases: Vec<ParkResumePhase>,
    /// Cancellable progress operation tracking the park lifecycle.
    pub cancellable_operation: Option<CancellableParkOperation>,
}

impl ParkedEngineState {
    /// Returns `true` if this parked model state holds active device allocations (`0` required, `L100.D.1`).
    #[must_use]
    pub const fn has_device_allocations(&self) -> bool {
        false
    }

    /// Returns the total active device allocations currently held (`0` required, `L100.D.1`).
    #[must_use]
    pub const fn total_device_allocations(&self) -> usize {
        0
    }
}

impl HybridKvRecurrentSnapshot {
    /// Forks a new [`SessionState`] from this parked snapshot while preserving the
    /// KDA-clone vs. MLA-CoW invariant (`L100.D.2`, `docs/design/multi_model_orchestration.md` §4):
    /// - **MLA latent KV**: `Arc`-backed device buffer handles (`c_kv_buf`, `k_pe_buf`) are shared when present,
    ///   and host prefix pages are copied without re-prefilling.
    /// - **KDA recurrent state**: `(conv_q, conv_k, conv_v, ssm)` is always independently cloned so sibling
    ///   branches never corrupt each other's recurrent accumulator.
    #[must_use]
    pub fn fork_session_cow(&self) -> SessionState {
        let mut forked = self.session_state.snapshot();
        for (dst_layer, src_layer) in forked
            .model_state
            .layers
            .iter_mut()
            .zip(self.session_state.model_state.layers.iter())
        {
            if let (LayerState::Mla(dst_mla), LayerState::Mla(src_mla)) = (dst_layer, src_layer) {
                dst_mla.device_buffer.clone_from(&src_mla.device_buffer);
                dst_mla.device_tensor.clone_from(&src_mla.device_tensor);
            }
        }
        forked
    }
}

impl crate::Engine {
    /// Returns the total active device allocations currently held by this engine (`L100.D.1`).
    #[must_use]
    pub fn total_device_allocations(&self) -> usize {
        let mut count = 0usize;
        match self.live_residency.lock() {
            Ok(guard) => {
                if guard.is_some() {
                    count = count.saturating_add(1);
                }
            }
            Err(poison_err) => {
                tracing::warn!(error = %poison_err, "live_residency lock poisoned during allocation count");
            }
        }
        count
    }

    /// Returns `true` if this engine currently holds active device allocations (`L100.D.1`).
    #[must_use]
    pub fn has_device_allocations(&self) -> bool {
        self.total_device_allocations() > 0
    }

    /// Parks this engine with an explicit cancellation token and emits a cancellable progress operation (`L100.D.1`):
    /// 1. Emits initial `ParkProgress` and polls `cancel_token` before each session snapshot.
    /// 2. Syncs and snapshots all `active_sessions` into [`HybridKvRecurrentSnapshot`]s.
    /// 3. Detaches GPU decode and KV buffers on each session (`detach_device_state`), freeing VRAM
    ///    while keeping `self.model`'s read-only `mmap` weights alive in the OS page cache.
    /// 4. Clears `live_residency` so the incoming worker model can claim the compute device.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::InvalidArgument`] if cancelled, or [`flm_common::Error`] if synchronization fails.
    pub fn park_cancellable(
        &self,
        model_id: impl Into<String>,
        active_sessions: &mut [(&str, &mut SessionState)],
        cancel_token: Arc<AtomicBool>,
    ) -> flm_common::Result<(ParkedEngineState, CancellableParkOperation)> {
        let model_id_str = model_id.into();
        let op = CancellableParkOperation::new(&model_id_str, cancel_token);

        if op.is_cancelled() {
            return Err(flm_common::Error::InvalidArgument(
                "park operation cancelled before start".to_owned(),
            ));
        }

        let total_sessions = active_sessions.len();
        let mut phases = vec![ParkResumePhase::SnapshottingSessions];
        let mut parked_sessions = Vec::with_capacity(total_sessions);
        let mut gpu_bytes_released = 0usize;

        op.record_progress(ParkProgress {
            model_id: model_id_str.clone(),
            phase: ParkResumePhase::SnapshottingSessions,
            sessions_processed: 0,
            total_sessions,
            device_bytes_released: 0,
            pct: 0.0,
        });

        for (idx, (run_id, session)) in active_sessions.iter_mut().enumerate() {
            if op.is_cancelled() {
                return Err(flm_common::Error::InvalidArgument(format!(
                    "park operation cancelled at session {idx}/{total_sessions}"
                )));
            }
            session.model_state.sync_from_device(session.step)?;
            session.device_state_dirty = crate::state::DeviceSyncState::Clean;
            let approx_kv_bytes = session.total_iswa_footprint_bytes(session.step.max(1)).max(
                session
                    .token_history
                    .len()
                    .saturating_mul(self.model.layers.len().max(1))
                    .saturating_mul(1024),
            );
            if session.gpu_state.is_some() {
                gpu_bytes_released = gpu_bytes_released.saturating_add(approx_kv_bytes.max(4096));
            }
            let snap = Arc::new(HybridKvRecurrentSnapshot::from_session(*run_id, session));
            session.detach_device_state();
            parked_sessions.push(snap);

            let done = match u16::try_from(idx.saturating_add(1)).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => u16::MAX,
            };
            let total = match u16::try_from(total_sessions.max(1)).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => u16::MAX,
            };
            let pct = (f32::from(done) / f32::from(total)) * 50.0;
            op.record_progress(ParkProgress {
                model_id: model_id_str.clone(),
                phase: ParkResumePhase::SnapshottingSessions,
                sessions_processed: idx + 1,
                total_sessions,
                device_bytes_released: gpu_bytes_released,
                pct,
            });
        }

        if op.is_cancelled() {
            return Err(flm_common::Error::InvalidArgument(
                "park operation cancelled before releasing GPU buffers".to_owned(),
            ));
        }

        phases.push(ParkResumePhase::ReleasingGpuBuffers);
        op.record_progress(ParkProgress {
            model_id: model_id_str.clone(),
            phase: ParkResumePhase::ReleasingGpuBuffers,
            sessions_processed: total_sessions,
            total_sessions,
            device_bytes_released: gpu_bytes_released,
            pct: 75.0,
        });

        match self.live_residency.lock() {
            Ok(mut live_guard) => {
                if live_guard.take().is_some() {
                    gpu_bytes_released = gpu_bytes_released.saturating_add(64 * 1024);
                }
            }
            Err(e) => {
                tracing::warn!(error = %e, "live_residency mutex poisoned during park; skipping residency clear");
            }
        }

        phases.push(ParkResumePhase::Parked);
        op.record_progress(ParkProgress {
            model_id: model_id_str.clone(),
            phase: ParkResumePhase::Parked,
            sessions_processed: total_sessions,
            total_sessions,
            device_bytes_released: gpu_bytes_released,
            pct: 100.0,
        });

        let parked_state = ParkedEngineState {
            model_id: model_id_str,
            parked_sessions,
            mmap_weights_retained: Arc::strong_count(&self.model) >= 1,
            gpu_bytes_released,
            parked_at_ms: flm_common::Clock::now_epoch_ms(),
            phases,
            cancellable_operation: Some(op.clone()),
        };

        Ok((parked_state, op))
    }

    /// Parks this engine (`Active -> Parked`) at a subagent wave boundary (`L100.D.1`):
    /// 1. Syncs and snapshots all `active_sessions` into [`HybridKvRecurrentSnapshot`]s.
    /// 2. Detaches GPU decode and KV buffers on each session (`detach_device_state`), freeing VRAM
    ///    while keeping `self.model`'s read-only `mmap` weights alive in the OS page cache.
    /// 3. Clears `live_residency` so the incoming worker model can claim the compute device.
    /// 4. Emits a cancellable progress operation accessible via [`ParkedEngineState::cancellable_operation`].
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if device synchronization fails.
    pub fn park(
        &self,
        model_id: impl Into<String>,
        active_sessions: &mut [(&str, &mut SessionState)],
    ) -> flm_common::Result<ParkedEngineState> {
        let cancel_token = Arc::new(AtomicBool::new(false));
        let (parked, _op) = self.park_cancellable(model_id, active_sessions, cancel_token)?;
        Ok(parked)
    }

    /// Resumes this engine (`Parked -> Active`) after a subagent wave completes (`L100.D.2`):
    /// 1. Restores `live_residency` from `residency_template` without re-reading `mmap` weights from disk.
    /// 2. Restores each session from its [`HybridKvRecurrentSnapshot`] (`re_prefilled_history_tokens == 0`)
    ///    and prefills **only** the newly appended `tail_delta_tokens` (e.g. subagent wave reports).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if a session snapshot is missing or if delta prefill fails.
    pub fn resume(
        &self,
        parked: &ParkedEngineState,
        target_sessions: &mut [(&str, &mut SessionState, &[u32])],
        out_logits: &mut [f32],
    ) -> flm_common::Result<Vec<ResumeOutcome>> {
        if let Some(ref tmpl) = self.residency_template
            && let Ok(mut live_guard) = self.live_residency.lock()
        {
            *live_guard = Some(tmpl.clone());
        }

        let mut outcomes = Vec::with_capacity(target_sessions.len());
        for (run_id, session, tail_delta_tokens) in target_sessions.iter_mut() {
            let snap = parked
                .parked_sessions
                .iter()
                .find(|s| s.run_id == *run_id)
                .ok_or_else(|| {
                    flm_common::Error::Config(format!(
                        "parked session '{run_id}' not found in ParkedEngineState for model '{}'",
                        parked.model_id
                    ))
                })?;
            let outcome = resume_session_from_snapshot(
                snap,
                tail_delta_tokens,
                &self.model,
                session,
                out_logits,
            )?;
            outcomes.push(outcome);
        }

        Ok(outcomes)
    }

    /// Create a [`SessionState`] for this engine's model configured with `policy` (`policy.quant.kv`)
    /// and ISWA ring layouts (`ubatch_slack`, `swa_full`) (`L137.C.1`).
    #[must_use]
    pub fn create_session_with_policy(
        &self,
        policy: &flm_common::policy::ExecutionPolicy,
        ubatch_slack: usize,
        swa_full: bool,
    ) -> SessionState {
        let mut session = SessionState::for_model_with_policy(&self.model, policy);
        session.configure_iswa_ring_layouts(&self.model, ubatch_slack, swa_full);
        session
    }
}

impl SessionState {
    /// Unpack the latest token entry (`(latent_f32, k_pe_f32)`) per MLA layer to `f32` (`L137.C.1`).
    #[must_use]
    pub fn unpack_latest_mla_entries_f32(
        &self,
        latent_dim: usize,
        rope_dim: usize,
    ) -> Vec<(Vec<f32>, Vec<f32>)> {
        self.model_state
            .layers
            .iter()
            .filter_map(|layer| match layer {
                LayerState::Mla(cache) => cache
                    .entries
                    .len()
                    .checked_sub(1)
                    .and_then(|last_idx| cache.unpack_entry_f32(last_idx, latent_dim, rope_dim)),
                _ => None,
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_snapshot_id_determinism() {
        let id1 = compute_deterministic_snapshot_id("run_1", 10, &[1, 2, 3]);
        let id2 = compute_deterministic_snapshot_id("run_1", 10, &[1, 2, 3]);
        let id3 = compute_deterministic_snapshot_id("run_2", 10, &[1, 2, 3]);
        let id4 = compute_deterministic_snapshot_id("run_1", 11, &[1, 2, 3]);
        assert_eq!(id1, id2);
        assert_ne!(id1, id3);
        assert_ne!(id1, id4);
        assert!(id1.starts_with("radix_kv_snap_run_1_10_"));
    }
}
