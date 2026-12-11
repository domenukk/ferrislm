//! Multi-tenancy isolation, tenant security scoping, and resource quotas (`docs/design/serve.md` §16.9).
//!
//! Provides strict logical isolation between multiple clients sharing a single engine instance:
//! - [`TenantId`]: strongly typed principal derived from API keys, never client-supplied fields (§16.9.1).
//! - [`TenantScope`]: encapsulates sessions, prefix cache scope, quota, and metering (§16.9.1).
//! - Cross-tenant access is unrepresentable: sessions can only be resolved through a `TenantScope`.
//! - [`Quota`] & [`TenantServerQuotas`]: token, session (`max_concurrent_active_sessions`,
//!   `max_queued_sessions`, `max_retained_sessions`), RPM/TPM, and `ExpertBytesRead` limits
//!   protecting against expert-thrash `DoS` (`docs/design/serve.md` §16.9.4, `L76.F.2`).

#![forbid(unsafe_code)]

use std::{
    collections::VecDeque,
    sync::{
        Arc, Condvar, Mutex, RwLock,
        atomic::{AtomicU8, Ordering},
    },
    time::{Duration, Instant},
};

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::{
    config::DEFAULT_SESSION_IDLE_TTL_SECS,
    session::SessionRegistry,
    types::{PrincipalScope, SessionId},
};

/// Default maximum concurrent active sessions (`Hot` prefill/decode) per tenant (`docs/design/serve.md` §16.9.4).
pub const DEFAULT_MAX_CONCURRENT_ACTIVE_SESSIONS: usize = 2;
/// Default maximum queued requests waiting for an active session slot per tenant (`docs/design/serve.md` §16.9.4).
pub const DEFAULT_MAX_QUEUED_SESSIONS: usize = 16;
/// Default maximum retained sessions (`Hot + Warm + Cold`) per tenant before LRU idle eviction (`docs/design/serve.md` §16.9.4).
pub const DEFAULT_MAX_RETAINED_SESSIONS: usize = 64;
/// Default per-tenant Requests Per Minute (`RPM`) rate limit (`docs/design/serve.md` §16.9.4).
pub const DEFAULT_RATE_LIMIT_REQUESTS_PER_MINUTE: u32 = 120;
/// Default per-tenant Tokens Per Minute (`TPM`) rate limit (`docs/design/serve.md` §16.9.4).
pub const DEFAULT_RATE_LIMIT_TOKENS_PER_MINUTE: u64 = 50_000;
/// Default maximum expert storage bytes read per minute (10 GiB/min) (`docs/design/serve.md` §16.9.4).
pub const DEFAULT_MAX_EXPERT_BYTES_PER_MINUTE: u64 = 10 * 1024 * 1024 * 1024;
/// Default maximum expert storage bytes read per single request (1 GiB/req) (`docs/design/serve.md` §16.9.4).
pub const DEFAULT_MAX_EXPERT_BYTES_PER_REQUEST: u64 = 1024 * 1024 * 1024;
/// Default maximum context tokens permitted per session.
pub const DEFAULT_TENANT_CONTEXT_WINDOW_TOKENS: usize = 4_096;
/// Default estimated wait duration in seconds per active execution wave for `Retry-After` headers.
pub const DEFAULT_ESTIMATED_SLOT_WAIT_SECS: u64 = 2;

pub(crate) const ROLLING_RATE_WINDOW: Duration = Duration::from_mins(1);
pub(crate) const MAX_RETRY_AFTER_SECS: u64 = 60;
const WAITER_STATE_WAITING: u8 = 0;
const WAITER_STATE_PROMOTED: u8 = 1;
const WAITER_STATE_CANCELLED: u8 = 2;

/// Strongly typed security principal derived from authentication credentials (`docs/design/serve.md` §16.9.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TenantId(Uuid);

impl TenantId {
    /// Generate a random tenant ID (e.g. for temporary or testing principals).
    #[must_use]
    pub fn new_random() -> Self {
        Self(Uuid::new_v4())
    }

    /// Construct a tenant ID directly from a UUID.
    #[must_use]
    pub const fn from_uuid(uuid: Uuid) -> Self {
        Self(uuid)
    }

    /// Derive a deterministic tenant ID from an authenticated API key (`docs/design/serve.md` §16.9.1).
    #[must_use]
    pub fn from_api_key(api_key: &str) -> Self {
        Self(Uuid::new_v5(&Uuid::NAMESPACE_OID, api_key.as_bytes()))
    }

    /// Access the underlying raw UUID.
    #[must_use]
    pub const fn uuid(&self) -> Uuid {
        self.0
    }
}

impl std::fmt::Display for TenantId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "tenant-{}", self.0)
    }
}

/// Errors occurring during tenant quota validation or session admission (`docs/design/serve.md` §16.9.4).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum QuotaError {
    /// Tenant exceeded concurrent active session limit.
    #[error("Concurrent session limit exceeded (active {active}, max {max})")]
    ConcurrentSessionsExceeded {
        /// Currently active sessions.
        active: usize,
        /// Maximum allowed sessions.
        max: usize,
    },
    /// Tenant exceeded queued session admission capacity (`max_queued_sessions`).
    #[error(
        "Queued session limit exceeded (active {active}, queued {queued}, max_queued {max_queued}; retry after {retry_after_secs}s)"
    )]
    QueuedSessionsExceeded {
        /// Currently active sessions.
        active: usize,
        /// Currently queued sessions waiting for a slot.
        queued: usize,
        /// Maximum allowed queued sessions.
        max_queued: usize,
        /// Calculated `Retry-After` delay in seconds.
        retry_after_secs: u64,
    },
    /// Tenant exceeded per-minute request rate limit (`RPM`).
    #[error(
        "Per-tenant RPM rate limit exceeded (used {used}, limit {limit} req/min; retry after {retry_after_secs}s)"
    )]
    RpmLimitExceeded {
        /// Requests served in the rolling 60s window.
        used: u32,
        /// Maximum permitted requests per minute.
        limit: u32,
        /// Calculated `Retry-After` delay in seconds.
        retry_after_secs: u64,
    },
    /// Tenant exceeded per-minute token rate limit (`TPM`).
    #[error(
        "Per-tenant TPM rate limit exceeded (used {used}, limit {limit} tokens/min; retry after {retry_after_secs}s)"
    )]
    TpmLimitExceeded {
        /// Tokens consumed in the rolling 60s window.
        used: u64,
        /// Maximum permitted tokens per minute.
        limit: u64,
        /// Calculated `Retry-After` delay in seconds.
        retry_after_secs: u64,
    },
    /// Tenant exceeded context token limit for a single session.
    #[error("Context token limit exceeded (requested {requested}, max {max})")]
    ContextTokensExceeded {
        /// Requested token count.
        requested: usize,
        /// Maximum permitted token count.
        max: usize,
    },
    /// `ExpertBytesRead` limit exceeded to prevent expert-thrash `DoS` attacks (`docs/design/serve.md` §16.9.4).
    #[error(
        "ExpertBytesRead quota exceeded (expert-thrash protection: used {used} bytes, limit {limit} bytes)"
    )]
    ExpertThrashThrottled {
        /// Expert bytes read so far.
        used: u64,
        /// Maximum allowed expert bytes read.
        limit: u64,
    },
    /// Cross-tenant session access rejected (`403 Forbidden`, `FLM-SERVE-1`, `L76.F.6`).
    #[error("Session `{session_id}` belongs to tenant `{owner}`, not `{requester}`")]
    CrossTenantSessionAccess {
        /// The requested session ID.
        session_id: SessionId,
        /// The owning tenant ID.
        owner: TenantId,
        /// The requesting tenant ID.
        requester: TenantId,
    },
}

impl QuotaError {
    /// Return the calculated `Retry-After` delay in seconds (`>= 1`) for HTTP `429` responses (`L76.F.2`).
    #[must_use]
    pub const fn retry_after_secs(&self) -> u64 {
        match self {
            Self::QueuedSessionsExceeded {
                retry_after_secs, ..
            }
            | Self::RpmLimitExceeded {
                retry_after_secs, ..
            }
            | Self::TpmLimitExceeded {
                retry_after_secs, ..
            } => {
                if *retry_after_secs == 0 {
                    1
                } else {
                    *retry_after_secs
                }
            }
            Self::ConcurrentSessionsExceeded { active, max } => {
                let denom = if *max == 0 { 1 } else { *max };
                let waves = active.div_ceil(denom) as u64;
                let wait = waves.saturating_mul(DEFAULT_ESTIMATED_SLOT_WAIT_SECS);
                if wait == 0 { 1 } else { wait }
            }
            Self::ExpertThrashThrottled { used, limit } => {
                let denom = if *limit == 0 { 1 } else { *limit };
                let ratio = used.saturating_sub(*limit).div_ceil(denom);
                let wait = ratio.saturating_add(DEFAULT_ESTIMATED_SLOT_WAIT_SECS);
                if wait > MAX_RETRY_AFTER_SECS {
                    MAX_RETRY_AFTER_SECS
                } else if wait == 0 {
                    1
                } else {
                    wait
                }
            }
            Self::ContextTokensExceeded { .. } | Self::CrossTenantSessionAccess { .. } => 1,
        }
    }
}

/// Resource quotas enforced per tenant (`docs/design/serve.md` §16.9.4).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Quota {
    /// Maximum concurrent active sessions permitted for this tenant.
    pub max_concurrent_sessions: Option<usize>,
    /// Maximum context tokens permitted per session.
    pub max_context_tokens: Option<usize>,
    /// Maximum expert bytes read permitted per minute to mitigate expert-thrash attacks (§16.9.4).
    pub max_expert_bytes_per_minute: Option<u64>,
    /// Maximum expert bytes read permitted for a single inference request.
    pub max_expert_bytes_per_request: Option<u64>,
}

impl Default for Quota {
    fn default() -> Self {
        Self {
            max_concurrent_sessions: Some(DEFAULT_MAX_CONCURRENT_ACTIVE_SESSIONS),
            max_context_tokens: Some(DEFAULT_TENANT_CONTEXT_WINDOW_TOKENS),
            max_expert_bytes_per_minute: Some(DEFAULT_MAX_EXPERT_BYTES_PER_MINUTE),
            max_expert_bytes_per_request: Some(DEFAULT_MAX_EXPERT_BYTES_PER_REQUEST),
        }
    }
}

/// Complete server-mode multi-tenant quota dimensions per `NamedApiKey` / `TenantScope` (`docs/design/serve.md` §16.9.4, `L76.F.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TenantServerQuotas {
    /// Maximum concurrent active sessions (`Hot` prefill/decode) per tenant (default: `2`).
    pub max_concurrent_active_sessions: usize,
    /// Maximum queued requests waiting in the tenant's prefill admission queue (default: `16`).
    pub max_queued_sessions: usize,
    /// Maximum retained sessions (`Hot + Warm + Cold`) before oldest idle sessions are evicted (default: `64`).
    pub max_retained_sessions: usize,
    /// Per-tenant Requests Per Minute (`RPM`) rate limit (default: `Some(120)`).
    pub rate_limit_requests_per_minute: Option<u32>,
    /// Per-tenant Tokens Per Minute (`TPM`) rate limit (default: `Some(50_000)`).
    pub rate_limit_tokens_per_minute: Option<u64>,
    /// Maximum `ExpertBytesRead` per minute to prevent asymmetric expert-thrash `DoS`.
    pub max_expert_bytes_per_minute: Option<u64>,
    /// Maximum `ExpertBytesRead` per single inference request.
    pub max_expert_bytes_per_request: Option<u64>,
}

impl Default for TenantServerQuotas {
    fn default() -> Self {
        Self {
            max_concurrent_active_sessions: DEFAULT_MAX_CONCURRENT_ACTIVE_SESSIONS,
            max_queued_sessions: DEFAULT_MAX_QUEUED_SESSIONS,
            max_retained_sessions: DEFAULT_MAX_RETAINED_SESSIONS,
            rate_limit_requests_per_minute: Some(DEFAULT_RATE_LIMIT_REQUESTS_PER_MINUTE),
            rate_limit_tokens_per_minute: Some(DEFAULT_RATE_LIMIT_TOKENS_PER_MINUTE),
            max_expert_bytes_per_minute: Some(DEFAULT_MAX_EXPERT_BYTES_PER_MINUTE),
            max_expert_bytes_per_request: Some(DEFAULT_MAX_EXPERT_BYTES_PER_REQUEST),
        }
    }
}

impl TenantServerQuotas {
    /// Construct [`TenantServerQuotas`] from a base [`Quota`] and retained session capacity.
    #[must_use]
    pub fn from_quota(quota: &Quota, max_retained_sessions: usize) -> Self {
        Self {
            max_concurrent_active_sessions: quota
                .max_concurrent_sessions
                .unwrap_or(DEFAULT_MAX_CONCURRENT_ACTIVE_SESSIONS)
                .max(1),
            max_queued_sessions: DEFAULT_MAX_QUEUED_SESSIONS,
            max_retained_sessions: max_retained_sessions.max(1),
            rate_limit_requests_per_minute: Some(DEFAULT_RATE_LIMIT_REQUESTS_PER_MINUTE),
            rate_limit_tokens_per_minute: Some(DEFAULT_RATE_LIMIT_TOKENS_PER_MINUTE),
            max_expert_bytes_per_minute: quota.max_expert_bytes_per_minute,
            max_expert_bytes_per_request: quota.max_expert_bytes_per_request,
        }
    }

    /// Convert into the base [`Quota`] representation.
    #[must_use]
    pub const fn to_base_quota(&self, max_context_tokens: Option<usize>) -> Quota {
        Quota {
            max_concurrent_sessions: Some(self.max_concurrent_active_sessions),
            max_context_tokens,
            max_expert_bytes_per_minute: self.max_expert_bytes_per_minute,
            max_expert_bytes_per_request: self.max_expert_bytes_per_request,
        }
    }
}

/// Resource utilization statistics tracked strictly per tenant (`docs/design/serve.md` §16.9.1, §16.9.4).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TenantStats {
    /// Total completed requests served for this tenant.
    pub total_requests: u64,
    /// Total prompt tokens processed.
    pub total_prompt_tokens: u64,
    /// Total completion tokens generated.
    pub total_completion_tokens: u64,
    /// Total expert storage bytes read (metering expert thrash).
    pub expert_bytes_read: u64,
    /// Number of requests throttled due to quota violations.
    pub throttled_requests: u64,
    /// Currently active concurrent sessions executing for this tenant.
    pub active_sessions: usize,
    /// Currently queued requests waiting for an active session slot for this tenant.
    pub queued_sessions: usize,
    /// Currently retained sessions in this tenant's `SessionRegistry`.
    pub retained_sessions: usize,
    /// Total idle sessions evicted due to `max_retained_sessions` enforcement.
    pub evicted_sessions: u64,
    /// Requests admitted in the rolling 60-second window.
    pub requests_last_minute: u32,
    /// Tokens consumed in the rolling 60-second window.
    pub tokens_last_minute: u64,
}

pub(crate) struct QueuedWaiter {
    state: AtomicU8,
    waker: Mutex<Option<Box<dyn FnOnce() + Send>>>,
    cvar: Condvar,
}

impl std::fmt::Debug for QueuedWaiter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QueuedWaiter")
            .field("state", &self.state.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

pub(crate) fn lock_or_recover<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    match mutex.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    }
}

pub(crate) fn read_or_recover<T>(rw: &RwLock<T>) -> std::sync::RwLockReadGuard<'_, T> {
    match rw.read() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    }
}

pub(crate) fn write_or_recover<T>(rw: &RwLock<T>) -> std::sync::RwLockWriteGuard<'_, T> {
    match rw.write() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    }
}

impl QueuedWaiter {
    pub(crate) fn new() -> Self {
        Self {
            state: AtomicU8::new(WAITER_STATE_WAITING),
            waker: Mutex::new(None),
            cvar: Condvar::new(),
        }
    }

    pub(crate) fn try_promote(&self) -> bool {
        self.state.compare_exchange(
            WAITER_STATE_WAITING,
            WAITER_STATE_PROMOTED,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) == Ok(WAITER_STATE_WAITING)
    }

    fn try_cancel(&self) -> bool {
        self.state.compare_exchange(
            WAITER_STATE_WAITING,
            WAITER_STATE_CANCELLED,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) == Ok(WAITER_STATE_WAITING)
    }

    fn is_promoted(&self) -> bool {
        self.state.load(Ordering::Acquire) == WAITER_STATE_PROMOTED
    }

    pub(crate) fn notify(&self) {
        let maybe_waker = lock_or_recover(&self.waker).take();
        if let Some(cb) = maybe_waker {
            cb();
        }
        self.cvar.notify_all();
    }
}

#[derive(Debug, Default)]
pub(crate) struct TenantAdmissionState {
    pub(crate) active_sessions: usize,
    pub(crate) queued_sessions: usize,
    pub(crate) wait_queue: VecDeque<Arc<QueuedWaiter>>,
    request_timestamps: VecDeque<Instant>,
    token_events: VecDeque<(Instant, u64)>,
}

impl TenantAdmissionState {
    fn prune_rolling_windows(&mut self, now: Instant) {
        while let Some(&front) = self.request_timestamps.front() {
            if now.duration_since(front) >= ROLLING_RATE_WINDOW {
                self.request_timestamps.pop_front();
            } else {
                break;
            }
        }
        while let Some(&(ts, _)) = self.token_events.front() {
            if now.duration_since(ts) >= ROLLING_RATE_WINDOW {
                self.token_events.pop_front();
            } else {
                break;
            }
        }
    }

    fn requests_in_window(&self) -> u32 {
        self.request_timestamps
            .iter()
            .fold(0u32, |acc, _| acc.saturating_add(1))
    }

    fn tokens_in_window(&self) -> u64 {
        self.token_events
            .iter()
            .fold(0u64, |acc, &(_, n)| acc.saturating_add(n))
    }
}

/// RAII lease representing an active concurrent session slot held by a tenant request (`L76.F.2`).
#[derive(Debug)]
pub struct TenantActiveSessionLease {
    pub(crate) scope: Arc<TenantScope>,
    pub(crate) released: bool,
}

impl TenantActiveSessionLease {
    /// Borrow the owning [`TenantScope`].
    #[must_use]
    pub const fn scope(&self) -> &Arc<TenantScope> {
        &self.scope
    }
}

impl Drop for TenantActiveSessionLease {
    fn drop(&mut self) {
        if !self.released {
            self.released = true;
            self.scope.release_active_slot();
        }
    }
}

/// RAII ticket representing a queued request waiting for an active session slot in a [`TenantScope`] (`L76.F.2`).
#[derive(Debug)]
pub struct TenantQueuedSessionTicket {
    pub(crate) scope: Arc<TenantScope>,
    pub(crate) waiter: Arc<QueuedWaiter>,
    pub(crate) promoted: bool,
}

impl TenantQueuedSessionTicket {
    /// Register a callback invoked immediately when this ticket is promoted to an active session slot.
    ///
    /// Returns `true` if the ticket was already promoted before registration (the callback is invoked inline).
    #[must_use]
    pub fn register_waker(&self, waker: Box<dyn FnOnce() + Send>) -> bool {
        let mut lock = lock_or_recover(&self.waiter.waker);
        if self.waiter.is_promoted() {
            drop(lock);
            waker();
            true
        } else {
            *lock = Some(waker);
            false
        }
    }

    /// Consume this ticket after notification and convert it into an active [`TenantActiveSessionLease`].
    #[must_use]
    pub fn into_active_lease(mut self) -> TenantActiveSessionLease {
        self.promoted = true;
        TenantActiveSessionLease {
            scope: Arc::clone(&self.scope),
            released: false,
        }
    }
}

impl Drop for TenantQueuedSessionTicket {
    fn drop(&mut self) {
        if self.promoted {
            return;
        }
        if self.waiter.try_cancel() {
            self.scope.cancel_queued_waiter(&self.waiter);
        } else {
            // Promoted concurrently just as the ticket was dropped; release the transferred active slot.
            self.scope.release_active_slot();
        }
    }
}

/// Outcome of attempting to acquire an active session slot for a tenant (`L76.F.2`).
#[derive(Debug)]
pub enum TenantAdmissionTicket {
    /// Request immediately acquired an active execution slot (`active <= max_concurrent_active_sessions`).
    Active(TenantActiveSessionLease),
    /// Request entered the tenant's FIFO prefill admission queue (`queued <= max_queued_sessions`).
    Queued(TenantQueuedSessionTicket),
}

/// Tenant isolation boundary making cross-tenant access unrepresentable (`docs/design/serve.md` §16.9.1).
#[derive(Debug)]
pub struct TenantScope {
    pub(crate) id: TenantId,
    pub(crate) sessions: RwLock<SessionRegistry>,
    pub(crate) prefix_scope: PrincipalScope,
    pub(crate) quota: Mutex<Quota>,
    pub(crate) server_quotas: Mutex<TenantServerQuotas>,
    pub(crate) admission: Mutex<TenantAdmissionState>,
    pub(crate) stats: Mutex<TenantStats>,
    pub(crate) window_start: Mutex<Instant>,
    pub(crate) recent_expert_bytes: Mutex<u64>,
}

impl TenantScope {
    /// Create a new isolated `TenantScope` for a given security principal.
    #[must_use]
    pub fn new(id: TenantId, quota: Quota, max_sessions: usize, idle_ttl: Duration) -> Self {
        let prefix_scope = PrincipalScope::Tenant(id.to_string());
        let server_quotas = TenantServerQuotas::from_quota(&quota, max_sessions);
        Self {
            id,
            sessions: RwLock::new(SessionRegistry::new(max_sessions, idle_ttl)),
            prefix_scope,
            quota: Mutex::new(quota),
            server_quotas: Mutex::new(server_quotas),
            admission: Mutex::new(TenantAdmissionState::default()),
            stats: Mutex::new(TenantStats::default()),
            window_start: Mutex::new(Instant::now()),
            recent_expert_bytes: Mutex::new(0),
        }
    }

    /// Create a new isolated `TenantScope` configured with explicit [`TenantServerQuotas`] (`L76.F.2`).
    #[must_use]
    pub fn with_server_quotas(
        id: TenantId,
        server_quotas: TenantServerQuotas,
        idle_ttl: Duration,
    ) -> Self {
        let quota = server_quotas.to_base_quota(Some(DEFAULT_TENANT_CONTEXT_WINDOW_TOKENS));
        let max_retained = server_quotas.max_retained_sessions.max(1);
        let prefix_scope = PrincipalScope::Tenant(id.to_string());
        Self {
            id,
            sessions: RwLock::new(SessionRegistry::new(max_retained, idle_ttl)),
            prefix_scope,
            quota: Mutex::new(quota),
            server_quotas: Mutex::new(server_quotas),
            admission: Mutex::new(TenantAdmissionState::default()),
            stats: Mutex::new(TenantStats::default()),
            window_start: Mutex::new(Instant::now()),
            recent_expert_bytes: Mutex::new(0),
        }
    }

    /// Construct a scope with default capacity and quota.
    #[must_use]
    pub fn default_for(id: TenantId) -> Self {
        Self::with_server_quotas(
            id,
            TenantServerQuotas::default(),
            Duration::from_secs(DEFAULT_SESSION_IDLE_TTL_SECS),
        )
    }

    /// Construct a `TenantScope` from an optional tenant label (`None` / empty -> `"public"`).
    #[must_use]
    pub fn from_opt(opt: Option<&str>) -> Self {
        let trimmed = opt.map(str::trim).filter(|s| !s.is_empty());
        let id = TenantId::from_api_key(trimmed.unwrap_or("public"));
        let mut scope = Self::default_for(id);
        scope.prefix_scope = match trimmed {
            Some(name) => PrincipalScope::Tenant(name.to_owned()),
            None => PrincipalScope::PUBLIC,
        };
        scope
    }

    /// Construct the default `"public"` `TenantScope`.
    #[must_use]
    pub fn public() -> Self {
        Self::from_opt(None)
    }

    /// Return the tenant identifier string if this scope is bound to a named tenant rather than `"public"`.
    #[must_use]
    pub const fn as_tenant_id(&self) -> Option<&str> {
        match &self.prefix_scope {
            PrincipalScope::Loopback => None,
            PrincipalScope::Tenant(t) | PrincipalScope::ApiKey(t) => Some(t.as_str()),
        }
    }

    /// The principal identifier for this scope.
    #[must_use]
    pub const fn id(&self) -> TenantId {
        self.id
    }

    /// The prefix cache principal scope for cross-tenant confidential prefix isolation (§16.4.7).
    #[must_use]
    pub const fn prefix_scope(&self) -> &PrincipalScope {
        &self.prefix_scope
    }

    /// Read current snapshot of tenant quotas.
    #[must_use]
    pub fn quota(&self) -> Quota {
        lock_or_recover(&self.quota).clone()
    }

    /// Read current snapshot of server-mode tenant quotas (`L76.F.2`).
    #[must_use]
    pub fn server_quotas(&self) -> TenantServerQuotas {
        lock_or_recover(&self.server_quotas).clone()
    }

    /// Update the [`TenantServerQuotas`] for this tenant scope and enforce `max_retained_sessions`.
    pub fn set_server_quotas(&self, quotas: TenantServerQuotas) {
        {
            let mut q_lock = lock_or_recover(&self.quota);
            let ctx = q_lock.max_context_tokens;
            *q_lock = quotas.to_base_quota(ctx);
        }
        *lock_or_recover(&self.server_quotas) = quotas;
        let evicted = self.enforce_retained_sessions_limit();
        tracing::trace!(
            ?evicted,
            "Enforced retained sessions limit after quota update"
        );
    }

    /// Return the current number of active concurrent sessions executing for this tenant.
    #[must_use]
    pub fn active_sessions_count(&self) -> usize {
        lock_or_recover(&self.admission).active_sessions
    }

    /// Return the current number of queued sessions waiting for an active slot in this tenant's admission queue.
    #[must_use]
    pub fn queued_sessions_count(&self) -> usize {
        lock_or_recover(&self.admission).queued_sessions
    }

    /// Return the current number of retained sessions in this tenant's `SessionRegistry`.
    #[must_use]
    pub fn retained_sessions_count(&self) -> usize {
        read_or_recover(&self.sessions).active_count()
    }

    /// Read current snapshot of tenant statistics.
    #[must_use]
    pub fn stats(&self) -> TenantStats {
        let now = Instant::now();
        let (active_sessions, queued_sessions, req_min, tok_min) = {
            let mut adm = lock_or_recover(&self.admission);
            adm.prune_rolling_windows(now);
            let reqs = adm.requests_in_window();
            let toks = adm.tokens_in_window();
            (adm.active_sessions, adm.queued_sessions, reqs, toks)
        };
        let retained_sessions = self.retained_sessions_count();
        let mut lock = lock_or_recover(&self.stats);
        lock.active_sessions = active_sessions;
        lock.queued_sessions = queued_sessions;
        lock.retained_sessions = retained_sessions;
        lock.requests_last_minute = req_min;
        lock.tokens_last_minute = tok_min;
        lock.clone()
    }

    /// Record completed request metrics and rolling RPM/TPM window tokens for this tenant.
    pub fn record_request(&self, prompt_tokens: usize, completion_tokens: usize) {
        let now = Instant::now();
        let total_tok = (prompt_tokens as u64).saturating_add(completion_tokens as u64);
        {
            let mut adm = lock_or_recover(&self.admission);
            adm.prune_rolling_windows(now);
            adm.request_timestamps.push_back(now);
            if total_tok > 0 {
                adm.token_events.push_back((now, total_tok));
            }
        }
        let mut lock = lock_or_recover(&self.stats);
        lock.total_requests = lock.total_requests.saturating_add(1);
        lock.total_prompt_tokens = lock
            .total_prompt_tokens
            .saturating_add(prompt_tokens as u64);
        lock.total_completion_tokens = lock
            .total_completion_tokens
            .saturating_add(completion_tokens as u64);
    }

    /// Check whether this tenant is within its configured RPM and TPM rate limits (`L76.F.2`).
    ///
    /// # Errors
    /// Returns [`QuotaError::RpmLimitExceeded`] or [`QuotaError::TpmLimitExceeded`] with calculated `retry_after_secs`.
    pub fn check_rate_limits(&self) -> Result<(), QuotaError> {
        let sq = self.server_quotas();
        let now = Instant::now();
        let mut adm = lock_or_recover(&self.admission);
        adm.prune_rolling_windows(now);

        if let Some(rpm_limit) = sq.rate_limit_requests_per_minute {
            let used_rpm = adm.requests_in_window();
            if used_rpm >= rpm_limit {
                let retry_after_secs = adm.request_timestamps.front().map_or(1, |oldest| {
                    ROLLING_RATE_WINDOW
                        .saturating_sub(now.duration_since(*oldest))
                        .as_secs()
                        .max(1)
                });
                drop(adm);
                self.record_throttled();
                return Err(QuotaError::RpmLimitExceeded {
                    used: used_rpm,
                    limit: rpm_limit,
                    retry_after_secs,
                });
            }
        }

        if let Some(tpm_limit) = sq.rate_limit_tokens_per_minute {
            let used_tpm = adm.tokens_in_window();
            if used_tpm >= tpm_limit {
                let retry_after_secs = adm.token_events.front().map_or(1, |(oldest, _)| {
                    ROLLING_RATE_WINDOW
                        .saturating_sub(now.duration_since(*oldest))
                        .as_secs()
                        .max(1)
                });
                drop(adm);
                self.record_throttled();
                return Err(QuotaError::TpmLimitExceeded {
                    used: used_tpm,
                    limit: tpm_limit,
                    retry_after_secs,
                });
            }
        }
        Ok(())
    }
}

pub use crate::tenant_registry::TenantRegistry;
