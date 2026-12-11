//! Parked model sessions lifecycle, suspension, and wake routines (`L100.D.1`, `L83.B.5`).

use std::{
    sync::{Arc, Mutex, atomic::AtomicBool},
    time::Instant,
};

use flm_engine::{CancellableParkOperation, ParkProgress, ParkResumePhase, ResumeOutcome};

use super::registry::SessionRegistry;
use crate::{error::RuntimeError, prefix_cache::ConfigFingerprint, types::SessionId};

/// Snapshot of a parked model's registered sessions in [`SessionRegistry`] (`L100.D.1`).
#[derive(Debug, Clone)]
pub struct ParkedModelSessions {
    /// Canonical model identifier.
    pub model_id: String,
    /// Config fingerprint of the model whose sessions were parked.
    pub config_fingerprint: ConfigFingerprint,
    /// Identifiers of all sessions parked into the tier ladder.
    pub session_ids: Vec<SessionId>,
    /// Timestamp when parked.
    pub parked_at: Instant,
    /// Progression of lifecycle phases recorded during the park transition.
    pub phases: Vec<ParkResumePhase>,
    /// Estimated device bytes released during park.
    pub device_bytes_released: usize,
    /// Cancellable progress operation tracking this park transition.
    pub operation: CancellableParkOperation,
}

/// RAII guard demoting a parent session to `SessionTier::YieldedToChildren` while child subagents run (`L83.B.5`).
#[derive(Debug)]
pub struct ParentYieldGuard {
    pub(super) registry: Arc<Mutex<SessionRegistry>>,
    pub(super) parent_id: SessionId,
}

impl Drop for ParentYieldGuard {
    fn drop(&mut self) {
        match self.registry.lock() {
            Ok(mut reg) => {
                reg.resume_parent(&self.parent_id);
            }
            Err(poisoned) => {
                let mut reg = poisoned.into_inner();
                reg.resume_parent(&self.parent_id);
            }
        }
    }
}

/// Yield handler coordinating subagent parent demotion and prefix sharing (`L83.B.5`).
#[derive(Debug, Clone)]
pub struct SessionRegistryYieldHandler {
    registry: Arc<Mutex<SessionRegistry>>,
}

impl SessionRegistryYieldHandler {
    /// Construct a new yield handler wrapping a shared [`SessionRegistry`].
    #[must_use]
    pub const fn new(registry: Arc<Mutex<SessionRegistry>>) -> Self {
        Self { registry }
    }

    /// Access the underlying shared [`SessionRegistry`].
    #[must_use]
    pub const fn registry(&self) -> &Arc<Mutex<SessionRegistry>> {
        &self.registry
    }

    /// Demote parent session to `SessionTier::YieldedToChildren`, returning an RAII [`ParentYieldGuard`] (`L83.B.5`).
    #[must_use]
    pub fn demote_parent(&self, parent_id: &SessionId) -> ParentYieldGuard {
        match self.registry.lock() {
            Ok(mut g) => g.yield_parent(parent_id),
            Err(p) => p.into_inner().yield_parent(parent_id),
        }
        ParentYieldGuard {
            registry: Arc::clone(&self.registry),
            parent_id: parent_id.clone(),
        }
    }
}

impl flm_agent::YieldHandler for SessionRegistryYieldHandler {
    fn on_yield(&self, _event: flm_agent::Yielded) {}

    fn demote_parent(
        &self,
        parent_id: &flm_agent::types::SessionId,
    ) -> Option<Box<dyn std::any::Any + Send>> {
        let sid = SessionId::new(parent_id.as_str());
        let guard = self.demote_parent(&sid);
        Some(Box::new(guard))
    }
}

impl SessionRegistry {
    /// Generalises memory pressure across a whole model (`L100.D.1`):
    ///
    /// 1. Snapshots every live session matching `fingerprint` into the tier ladder (`Warm`),
    ///    releasing session device buffers and slot pins.
    /// 2. Releases engine-level device buffers and live residency.
    /// 3. Emits progress via a cancellable operation.
    ///
    /// # Errors
    /// Returns [`RuntimeError::Cancelled`] if cancelled by `cancel_token`, or [`RuntimeError`] on failure.
    pub fn park_model_sessions(
        &mut self,
        engine: &flm_engine::Engine,
        model_id: impl Into<String>,
        fingerprint: ConfigFingerprint,
        cancel_token: Option<Arc<AtomicBool>>,
    ) -> Result<(ParkedModelSessions, CancellableParkOperation), RuntimeError> {
        let model_id_str = model_id.into();
        let token = cancel_token.unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
        let op = CancellableParkOperation::new(&model_id_str, Arc::clone(&token));

        if op.is_cancelled() {
            return Err(RuntimeError::Cancelled);
        }

        let matching_sids: Vec<SessionId> = self
            .sessions
            .iter()
            .filter(|(sid, entry)| {
                entry.config_fingerprint == fingerprint || sid.matches_fingerprint(&fingerprint)
            })
            .map(|(sid, _)| sid.clone())
            .collect();

        let total_sessions = matching_sids.len();
        let mut phases = vec![ParkResumePhase::SnapshottingSessions];
        let mut device_bytes_released = 0usize;

        op.record_progress(ParkProgress {
            model_id: model_id_str.clone(),
            phase: ParkResumePhase::SnapshottingSessions,
            sessions_processed: 0,
            total_sessions,
            device_bytes_released: 0,
            pct: 0.0,
        });

        for (idx, sid) in matching_sids.iter().enumerate() {
            if op.is_cancelled() {
                return Err(RuntimeError::Cancelled);
            }
            if let Some(entry) = self.sessions.get_mut(sid) {
                if entry.is_hot() {
                    let approx_bytes = entry.token_history().len().saturating_mul(1024).max(4096);
                    device_bytes_released = device_bytes_released.saturating_add(approx_bytes);
                    entry.demote_to_warm();
                }
                let freed = self.radix_cache.release_hot_snapshots_for_session(sid);
                device_bytes_released = device_bytes_released.saturating_add(freed);
            }

            let total_u16 =
                (match u16::try_from(total_sessions.min(usize::from(u16::MAX))).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => u16::MAX,
                })
                .max(1);
            let idx_u16 = u16::try_from(idx.saturating_add(1)).unwrap_or(total_u16);
            let pct = (f32::from(idx_u16) / f32::from(total_u16)) * 50.0_f32;
            op.record_progress(ParkProgress {
                model_id: model_id_str.clone(),
                phase: ParkResumePhase::SnapshottingSessions,
                sessions_processed: idx + 1,
                total_sessions,
                device_bytes_released,
                pct,
            });
        }

        if self.tier_counts().hot == 0 {
            let unowned_freed = self.radix_cache.release_unowned_hot_snapshots();
            device_bytes_released = device_bytes_released.saturating_add(unowned_freed);
        }

        if op.is_cancelled() {
            return Err(RuntimeError::Cancelled);
        }

        phases.push(ParkResumePhase::ReleasingGpuBuffers);
        op.record_progress(ParkProgress {
            model_id: model_id_str.clone(),
            phase: ParkResumePhase::ReleasingGpuBuffers,
            sessions_processed: total_sessions,
            total_sessions,
            device_bytes_released,
            pct: 75.0,
        });

        match engine.live_residency.lock() {
            Ok(mut live_guard) => {
                if live_guard.take().is_some() {
                    device_bytes_released = device_bytes_released.saturating_add(64 * 1024);
                }
            }
            Err(poison_err) => {
                tracing::warn!(error = %poison_err, "live_residency lock poisoned during park buffer release");
            }
        }

        phases.push(ParkResumePhase::Parked);
        op.record_progress(ParkProgress {
            model_id: model_id_str.clone(),
            phase: ParkResumePhase::Parked,
            sessions_processed: total_sessions,
            total_sessions,
            device_bytes_released,
            pct: 100.0,
        });

        let parked = ParkedModelSessions {
            model_id: model_id_str,
            config_fingerprint: fingerprint,
            session_ids: matching_sids,
            parked_at: Instant::now(),
            phases,
            device_bytes_released,
            operation: op.clone(),
        };

        Ok((parked, op))
    }

    /// Resumes a parked model and its sessions without re-prefill (`L100.D.1`):
    ///
    /// 1. Asserts `target_fingerprint == parked.config_fingerprint` (`SessionId = (ConversationId, BranchId, ConfigFingerprint)`
    ///    guarantees a snapshot can only restore into the model that produced it).
    /// 2. Rebinds live residency from `engine.residency_template`.
    /// 3. Restores each session from its snapshot into `Hot` (`re_prefilled_history_tokens == 0`)
    ///    and prefills ONLY the newly appended `tail_reports` delta tokens.
    ///
    /// # Errors
    /// Returns [`RuntimeError::InvalidRequest`] if fingerprint mismatch or session not found,
    /// or [`RuntimeError`] if delta prefill fails.
    pub fn resume_model_sessions(
        &mut self,
        engine: &flm_engine::Engine,
        target_fingerprint: ConfigFingerprint,
        parked: &ParkedModelSessions,
        tail_reports: &[(&SessionId, &[u32])],
        out_logits: &mut [f32],
    ) -> Result<Vec<ResumeOutcome>, RuntimeError> {
        if target_fingerprint != parked.config_fingerprint {
            return Err(RuntimeError::InvalidRequest(format!(
                "Model fingerprint mismatch: snapshot produced by model {:016x} cannot restore into model with fingerprint {:016x}",
                parked.config_fingerprint.get(),
                target_fingerprint.get()
            )));
        }

        for (sid, _) in tail_reports {
            if !sid.matches_fingerprint(&target_fingerprint) && !parked.session_ids.contains(sid) {
                return Err(RuntimeError::InvalidRequest(format!(
                    "SessionId '{sid}' does not match target model fingerprint {:016x}",
                    target_fingerprint.get()
                )));
            }
        }

        if let Some(ref tmpl) = engine.residency_template
            && let Ok(mut live_guard) = engine.live_residency.lock()
        {
            *live_guard = Some(tmpl.clone());
        }

        let mut outcomes = Vec::with_capacity(tail_reports.len());
        for (sid, tail_tokens) in tail_reports {
            let (state, _) = self.promote_session_to_hot(sid, engine)?;
            let start = Instant::now();
            let tail_len = tail_tokens.len();
            if !tail_tokens.is_empty() {
                flm_engine::prefill::prefill(&engine.model, tail_tokens, state, None, out_logits)?;
            }
            let wake_latency = start.elapsed();
            outcomes.push(ResumeOutcome {
                re_prefilled_history_tokens: 0,
                tail_tokens_prefilled: tail_len,
                wake_latency,
            });
        }

        Ok(outcomes)
    }
}
