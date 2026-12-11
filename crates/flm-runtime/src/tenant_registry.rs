//! Admission queue, session retention enforcement, and [`TenantRegistry`] for [`TenantScope`].

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use flm_agent::TokenCount;

use crate::{
    config::{DEFAULT_MAX_SESSIONS, DEFAULT_SESSION_IDLE_TTL_SECS},
    prefix_cache::{ConfigFingerprint, PrefixMatchOutcome},
    session::SessionRegistry,
    tenant::{
        DEFAULT_ESTIMATED_SLOT_WAIT_SECS, MAX_RETRY_AFTER_SECS, QueuedWaiter, Quota, QuotaError,
        ROLLING_RATE_WINDOW, TenantActiveSessionLease, TenantAdmissionTicket, TenantId,
        TenantQueuedSessionTicket, TenantScope, TenantServerQuotas, lock_or_recover,
        read_or_recover, write_or_recover,
    },
    types::SessionId,
};

impl TenantScope {
    /// Attempt to acquire an active session slot (`<= max_concurrent_active_sessions`) or enqueue
    ///
    /// into this tenant's prefill admission queue (`<= max_queued_sessions`) (`docs/design/serve.md` §16.9.4, `L76.F.2`).
    ///
    /// # Errors
    /// Returns [`QuotaError::QueuedSessionsExceeded`] with calculated `retry_after_secs` when `queued_sessions >= max_queued_sessions`.
    pub fn try_acquire_active_or_enqueue(
        self: &Arc<Self>,
    ) -> Result<TenantAdmissionTicket, QuotaError> {
        let sq = self.server_quotas();
        let max_active = sq.max_concurrent_active_sessions.max(1);
        let max_queued = sq.max_queued_sessions;

        let mut adm = lock_or_recover(&self.admission);
        if adm.active_sessions < max_active {
            adm.active_sessions = adm.active_sessions.saturating_add(1);
            drop(adm);
            return Ok(TenantAdmissionTicket::Active(TenantActiveSessionLease {
                scope: Arc::clone(self),
                released: false,
            }));
        }

        if adm.queued_sessions >= max_queued {
            let active = adm.active_sessions;
            let queued = adm.queued_sessions;
            drop(adm);
            let waves = (queued.saturating_add(1)).div_ceil(max_active) as u64;
            let retry_after_secs = waves
                .saturating_mul(DEFAULT_ESTIMATED_SLOT_WAIT_SECS)
                .clamp(1, MAX_RETRY_AFTER_SECS);
            self.record_throttled();
            return Err(QuotaError::QueuedSessionsExceeded {
                active,
                queued,
                max_queued,
                retry_after_secs,
            });
        }

        let waiter = Arc::new(QueuedWaiter::new());
        adm.queued_sessions = adm.queued_sessions.saturating_add(1);
        adm.wait_queue.push_back(Arc::clone(&waiter));
        drop(adm);

        Ok(TenantAdmissionTicket::Queued(TenantQueuedSessionTicket {
            scope: Arc::clone(self),
            waiter,
            promoted: false,
        }))
    }

    pub(crate) fn release_active_slot(&self) {
        let mut adm = lock_or_recover(&self.admission);
        while let Some(waiter) = adm.wait_queue.pop_front() {
            if waiter.try_promote() {
                adm.queued_sessions = adm.queued_sessions.saturating_sub(1);
                drop(adm);
                waiter.notify();
                return;
            }
        }
        adm.active_sessions = adm.active_sessions.saturating_sub(1);
    }

    pub(crate) fn cancel_queued_waiter(&self, target: &Arc<QueuedWaiter>) {
        let mut adm = lock_or_recover(&self.admission);
        let before = adm.wait_queue.len();
        adm.wait_queue.retain(|w| !Arc::ptr_eq(w, target));
        if adm.wait_queue.len() < before {
            adm.queued_sessions = adm.queued_sessions.saturating_sub(1);
        }
    }

    /// Admit or touch a session within this tenant's scope and enforce `max_retained_sessions` (`L76.F.2`).
    ///
    /// Returns the list of idle [`SessionId`]s evicted to satisfy `max_retained_sessions`.
    pub fn touch_or_admit_session(&self, session_id: &SessionId) -> Vec<SessionId> {
        let max_retained = self.server_quotas().max_retained_sessions.max(1);
        let mut evicted_ids = Vec::new();
        {
            let mut sessions = write_or_recover(&self.sessions);
            if sessions.get_mut(session_id).is_none() {
                while sessions.active_count() >= max_retained {
                    if let Some(old_id) = sessions.evict_lru() {
                        evicted_ids.push(old_id);
                    } else {
                        break;
                    }
                }
                if sessions.admit(session_id).is_err() {
                    if let Some(old_id) = sessions.evict_lru() {
                        evicted_ids.push(old_id);
                    }
                    let _admit_retry = sessions.admit(session_id);
                }
            } else {
                while sessions.active_count() > max_retained {
                    if let Some(old_id) = sessions.evict_lru() {
                        evicted_ids.push(old_id);
                    } else {
                        break;
                    }
                }
            }
        }
        if !evicted_ids.is_empty() {
            let mut stats = lock_or_recover(&self.stats);
            stats.evicted_sessions = stats
                .evicted_sessions
                .saturating_add(evicted_ids.len() as u64);
        }
        evicted_ids
    }

    /// Enforce `max_retained_sessions` by evicting the oldest idle sessions in LRU order (`L76.F.2`).
    pub fn enforce_retained_sessions_limit(&self) -> Vec<SessionId> {
        let max_retained = self.server_quotas().max_retained_sessions.max(1);
        let mut evicted_ids = Vec::new();
        {
            let mut sessions = write_or_recover(&self.sessions);
            while sessions.active_count() > max_retained {
                if let Some(old_id) = sessions.evict_lru() {
                    evicted_ids.push(old_id);
                } else {
                    break;
                }
            }
        }
        if !evicted_ids.is_empty() {
            let mut stats = lock_or_recover(&self.stats);
            stats.evicted_sessions = stats
                .evicted_sessions
                .saturating_add(evicted_ids.len() as u64);
        }
        evicted_ids
    }

    /// Meter expert storage bytes read to mitigate expert-thrash attacks (`docs/design/serve.md` §16.9.4).
    pub fn record_expert_bytes(&self, bytes: u64) {
        {
            let mut stats = lock_or_recover(&self.stats);
            stats.expert_bytes_read = stats.expert_bytes_read.saturating_add(bytes);
        }

        let is_window_expired = {
            let mut win_start = lock_or_recover(&self.window_start);
            if win_start.elapsed() >= Duration::from_mins(1) {
                *win_start = Instant::now();
                true
            } else {
                false
            }
        };

        let mut recent = lock_or_recover(&self.recent_expert_bytes);
        if is_window_expired {
            *recent = bytes;
        } else {
            *recent = recent.saturating_add(bytes);
        }
    }

    /// Check whether a candidate request can proceed under the expert bytes quota, returning `(QuotaError, retry_after_secs)` on violation (`L76.F.2`).
    ///
    /// # Errors
    /// Returns `(QuotaError::ExpertThrashThrottled, retry_after_secs)` if the per-request or per-minute quota is exceeded.
    pub fn check_expert_bytes_quota_with_retry(
        &self,
        candidate_bytes: u64,
    ) -> Result<(), (QuotaError, u64)> {
        let q = self.quota();
        let elapsed = lock_or_recover(&self.window_start).elapsed();
        let is_expired = elapsed >= Duration::from_mins(1);
        let window_remaining_secs = ROLLING_RATE_WINDOW
            .saturating_sub(elapsed)
            .as_secs()
            .clamp(1, MAX_RETRY_AFTER_SECS);

        if let Some(max_per_req) = q.max_expert_bytes_per_request
            && candidate_bytes > max_per_req
        {
            self.record_throttled();
            let err = QuotaError::ExpertThrashThrottled {
                used: candidate_bytes,
                limit: max_per_req,
            };
            let retry_secs = err.retry_after_secs();
            return Err((err, retry_secs));
        }
        if let Some(max_per_min) = q.max_expert_bytes_per_minute {
            let current_recent = if is_expired {
                0
            } else {
                *lock_or_recover(&self.recent_expert_bytes)
            };
            let projected = current_recent.saturating_add(candidate_bytes);
            if projected > max_per_min || (current_recent >= max_per_min && max_per_min > 0) {
                self.record_throttled();
                return Err((
                    QuotaError::ExpertThrashThrottled {
                        used: projected,
                        limit: max_per_min,
                    },
                    window_remaining_secs,
                ));
            }
        }
        Ok(())
    }

    /// Check whether a candidate request can proceed under the expert bytes quota.
    ///
    /// # Errors
    /// Returns [`QuotaError::ExpertThrashThrottled`] if the quota is exceeded.
    pub fn check_expert_bytes_quota(&self, candidate_bytes: u64) -> Result<(), QuotaError> {
        self.check_expert_bytes_quota_with_retry(candidate_bytes)
            .map_err(|(err, _)| err)
    }

    pub(crate) fn record_throttled(&self) {
        let mut stats = lock_or_recover(&self.stats);
        stats.throttled_requests = stats.throttled_requests.saturating_add(1);
    }

    /// Check if a new session can be admitted under tenant concurrency quotas.
    ///
    /// # Errors
    /// Returns [`QuotaError::ConcurrentSessionsExceeded`] if capacity is exhausted.
    pub fn check_session_admission(&self) -> Result<(), QuotaError> {
        let active = read_or_recover(&self.sessions).active_count();
        let q = self.quota();
        if let Some(max) = q.max_concurrent_sessions
            && active >= max
        {
            self.record_throttled();
            return Err(QuotaError::ConcurrentSessionsExceeded { active, max });
        }
        Ok(())
    }

    /// Check if a session belongs to this tenant and is currently active.
    #[must_use]
    pub fn has_session(&self, session_id: &SessionId) -> bool {
        read_or_recover(&self.sessions).get(session_id).is_some()
    }

    /// Execute an operation on this tenant's session registry.
    pub fn with_sessions<R>(&self, f: impl FnOnce(&mut SessionRegistry) -> R) -> R {
        f(&mut write_or_recover(&self.sessions))
    }

    /// Search the prefix cache index for a matching prefix within this tenant's scope (`docs/design/serve.md` §16.4.7, `L80.E.2`).
    #[must_use]
    pub fn check_prefix_match(
        &self,
        fingerprint: ConfigFingerprint,
        prompt_tokens: &[u32],
        min_reused: TokenCount,
    ) -> PrefixMatchOutcome {
        write_or_recover(&self.sessions).find_prefix_match(
            &self.prefix_scope,
            fingerprint,
            prompt_tokens,
            min_reused,
        )
    }
}

/// Registry managing multi-tenant lifecycle and scoped access (`docs/design/serve.md` §16.9.1).
#[derive(Debug, Default)]
pub struct TenantRegistry {
    scopes: Mutex<HashMap<TenantId, Arc<TenantScope>>>,
}

impl TenantRegistry {
    /// Construct a new empty `TenantRegistry`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            scopes: Mutex::new(HashMap::new()),
        }
    }

    /// Get existing scope or create a new scope for the given tenant ID.
    pub fn get_or_create(&self, tenant_id: TenantId, quota: Quota) -> Arc<TenantScope> {
        let mut lock = lock_or_recover(&self.scopes);
        if let Some(existing) = lock.get(&tenant_id) {
            return Arc::clone(existing);
        }
        let scope = Arc::new(TenantScope::new(
            tenant_id,
            quota,
            DEFAULT_MAX_SESSIONS,
            Duration::from_secs(DEFAULT_SESSION_IDLE_TTL_SECS),
        ));
        lock.insert(tenant_id, Arc::clone(&scope));
        scope
    }

    /// Get existing scope or create a new scope configured with explicit [`TenantServerQuotas`] (`L76.F.2`).
    pub fn get_or_create_with_server_quotas(
        &self,
        tenant_id: TenantId,
        quotas: TenantServerQuotas,
    ) -> Arc<TenantScope> {
        let mut lock = lock_or_recover(&self.scopes);
        if let Some(existing) = lock.get(&tenant_id) {
            existing.set_server_quotas(quotas);
            return Arc::clone(existing);
        }
        let scope = Arc::new(TenantScope::with_server_quotas(
            tenant_id,
            quotas,
            Duration::from_secs(DEFAULT_SESSION_IDLE_TTL_SECS),
        ));
        lock.insert(tenant_id, Arc::clone(&scope));
        scope
    }

    /// Resolve an existing tenant scope if present.
    #[must_use]
    pub fn get(&self, tenant_id: TenantId) -> Option<Arc<TenantScope>> {
        lock_or_recover(&self.scopes).get(&tenant_id).cloned()
    }

    /// Find which tenant currently owns `session_id`, if any (`docs/design/serve.md` §16.9.1).
    #[must_use]
    pub fn find_session_owner(&self, session_id: &SessionId) -> Option<TenantId> {
        lock_or_recover(&self.scopes)
            .iter()
            .find_map(|(&tid, scope)| scope.has_session(session_id).then_some(tid))
    }

    /// Number of active tenant scopes.
    #[must_use]
    pub fn len(&self) -> usize {
        lock_or_recover(&self.scopes).len()
    }

    /// Returns true if no tenants are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Check prefix match across the given tenant's session registry (`docs/design/serve.md` §16.4.7, §16.9.1, `L80.E.2`).
    #[must_use]
    pub fn check_prefix_match(
        &self,
        tenant_id: TenantId,
        fingerprint: ConfigFingerprint,
        prompt_tokens: &[u32],
        min_reused: TokenCount,
    ) -> PrefixMatchOutcome {
        self.get(tenant_id)
            .map_or_else(PrefixMatchOutcome::miss, |s| {
                s.check_prefix_match(fingerprint, prompt_tokens, min_reused)
            })
    }
}
