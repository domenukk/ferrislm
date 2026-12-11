//! Registry managing multi-session lifecycle, tiered demotion, and LRU eviction (`L180.F`).

mod indexing;
mod lifecycle;

use std::{
    collections::{HashMap, VecDeque},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

pub use super::parking::{ParentYieldGuard, ParkedModelSessions, SessionRegistryYieldHandler};
use super::{
    anchor::{AnchorSnapshot, PrefixIndexEntry},
    derive_max_sessions,
    entry::SessionEntry,
};
use crate::{
    config::{
        DEFAULT_MAX_PREFIX_INDEX_ENTRIES, DEFAULT_MAX_SESSIONS, DEFAULT_SESSION_IDLE_TTL_SECS,
        StateTieringConfig,
    },
    memory_pressure::RuntimeMemoryController,
    prefix_cache::{PrefixCache, PrefixHash, ShardedRadixConfig, ShardedRadixKvCache},
    tiered_state::ColdSpillStore,
    types::{PrincipalScope, SessionId, SessionTier, TierCounts},
};

/// Default initial `SlotPool` capacity (in slots) for standalone registries.
const DEFAULT_INITIAL_SLOT_POOL_CAP: usize = 64;

static NEXT_SESSION_REGISTRY_ID: AtomicU64 = AtomicU64::new(1);

pub(super) fn clear_scoped_ctx_checkpoints(
    registry_id: u64,
    scope: &PrincipalScope,
    id: &SessionId,
) {
    drop(crate::checkpoint::take_scoped_session_ctx_checkpoints(
        registry_id,
        scope,
        id,
    ));
}

/// Registry managing multi-session lifecycle, tiered demotion, and LRU eviction.
#[derive(Debug)]
pub struct SessionRegistry {
    pub(in crate::session) registry_id: u64,
    pub(in crate::session) max_sessions: usize,
    pub(in crate::session) session_idle_ttl: Duration,
    pub(in crate::session) tiering_config: StateTieringConfig,
    pub(in crate::session) spill_store: ColdSpillStore,
    pub(in crate::session) sessions: HashMap<SessionId, SessionEntry>,
    pub(in crate::session) prefix_index: Arc<HashMap<PrefixHash, Vec<PrefixIndexEntry>>>,
    pub(in crate::session) index_snapshot:
        Arc<flm_stream::ArcSwap<HashMap<PrefixHash, Vec<PrefixIndexEntry>>>>,
    pub(in crate::session) radix_cache: crate::prefix_cache::RadixKvCache,
    pub(in crate::session) sharded_radix_cache: Arc<ShardedRadixKvCache>,
    pub(in crate::session) max_prefix_index_entries: usize,
    pub(in crate::session) lru_keys: VecDeque<SessionId>,
    pub(in crate::session) memory_controller: Arc<RuntimeMemoryController>,
    pub(in crate::session) prefix_cache_fork_hits: usize,
    pub(in crate::session) index_snapshot_publications: AtomicU64,
}

impl Default for SessionRegistry {
    fn default() -> Self {
        Self::new(
            DEFAULT_MAX_SESSIONS,
            Duration::from_secs(DEFAULT_SESSION_IDLE_TTL_SECS),
        )
    }
}

impl SessionRegistry {
    /// Snapshot the most recent anchor checkpoint for `session_id`, if any.
    #[must_use]
    pub fn snapshot_anchor(&mut self, session_id: &SessionId) -> Option<AnchorSnapshot> {
        self.sessions
            .get(session_id)
            .and_then(|e| e.anchors.last())
            .cloned()
    }

    /// Create a new `SessionRegistry`.
    #[must_use]
    pub fn new(max_sessions: usize, session_idle_ttl: Duration) -> Self {
        let safe_capacity = max_sessions.max(1);
        let initial_alloc_capacity = safe_capacity.min(DEFAULT_INITIAL_SLOT_POOL_CAP);
        let tiering_config = StateTieringConfig::default();
        let spill_store = ColdSpillStore::new(tiering_config.spill_dir.clone());
        let prefix_cache = Arc::new(Mutex::new(PrefixCache::host_only()));
        let memory_controller = Arc::new(RuntimeMemoryController::new(
            prefix_cache,
            DEFAULT_INITIAL_SLOT_POOL_CAP,
        ));
        Self {
            registry_id: NEXT_SESSION_REGISTRY_ID.fetch_add(1, Ordering::Relaxed),
            max_sessions: safe_capacity,
            session_idle_ttl,
            tiering_config,
            spill_store,
            sessions: HashMap::with_capacity(initial_alloc_capacity),
            prefix_index: Arc::new(HashMap::with_capacity(initial_alloc_capacity)),
            index_snapshot: Arc::new(flm_stream::ArcSwap::new(Arc::new(HashMap::new()))),
            radix_cache: crate::prefix_cache::RadixKvCache::new(),
            sharded_radix_cache: Arc::new(ShardedRadixKvCache::new(ShardedRadixConfig::default())),
            max_prefix_index_entries: DEFAULT_MAX_PREFIX_INDEX_ENTRIES,
            lru_keys: VecDeque::with_capacity(initial_alloc_capacity),
            memory_controller,
            prefix_cache_fork_hits: 0,
            index_snapshot_publications: AtomicU64::new(0),
        }
    }

    /// Construct a new `SessionRegistry` derived dynamically from memory budget (`docs/design/serve.md` §16.9.3).
    #[must_use]
    pub fn new_with_memory_budget(
        available_memory_bytes: u64,
        max_context_tokens: usize,
        session_idle_ttl: Duration,
    ) -> Self {
        Self::new(
            derive_max_sessions(available_memory_bytes, max_context_tokens),
            session_idle_ttl,
        )
    }

    /// Construct a new `SessionRegistry` from model spec, device profile, and memory config (`L80.C.5`).
    ///
    /// # Errors
    /// Returns [`flm_common::MemoryBudgetError::SessionsDoNotFit`] if configured sessions exceed the memory budget.
    pub fn from_config_and_spec(
        spec: &flm_common::ModelSpec,
        profile: &flm_common::DeviceProfile,
        config: &flm_config::MemoryConfig,
        max_context_tokens: usize,
        session_idle_ttl: Duration,
    ) -> Result<Self, flm_common::MemoryBudgetError> {
        let budget = flm_common::memory_budget::derive_memory_budget(profile, spec, config).map_err(
            |err| {
                tracing::debug!(error = %err, "derive_memory_budget failed in SessionRegistry::from_config_and_spec");
                flm_common::MemoryBudgetError::SessionsDoNotFit
            },
        )?;
        let per_session_bytes = spec.session_state_bytes(max_context_tokens) as u64;
        let max_sessions = if let Some(sessions) = config.sessions {
            if (sessions as u64).saturating_mul(per_session_bytes) > budget.kv_cache.max {
                return Err(flm_common::MemoryBudgetError::SessionsDoNotFit);
            }
            sessions
        } else if let Some(quotient) = budget.kv_cache.max.checked_div(per_session_bytes) {
            usize::try_from(quotient).unwrap_or(1).max(1)
        } else {
            1
        };
        Ok(Self::new(max_sessions, session_idle_ttl))
    }

    /// Attempt to admit a session against the maximum session capacity (`L80.C.5`).
    ///
    /// # Errors
    /// Returns [`flm_common::MemoryBudgetError::SessionsDoNotFit`] if active sessions have reached `max_sessions`.
    pub fn admit(&mut self, id: &SessionId) -> Result<(), flm_common::MemoryBudgetError> {
        if !self.sessions.contains_key(id) {
            self.can_admit()?;
            self.sessions
                .insert(id.clone(), SessionEntry::empty(id.clone()));
            self.touch_lru(id);
        }
        Ok(())
    }

    /// Check whether an additional session can be admitted without registering it (`L80.C.5`).
    ///
    /// # Errors
    /// Returns [`flm_common::MemoryBudgetError::SessionsDoNotFit`] if active sessions have reached `max_sessions`.
    pub fn can_admit(&self) -> Result<(), flm_common::MemoryBudgetError> {
        if self.sessions.len() >= self.max_sessions {
            return Err(flm_common::MemoryBudgetError::SessionsDoNotFit);
        }
        Ok(())
    }

    /// Allocate a globally unique monotonic registry identifier.
    #[must_use]
    pub(crate) fn allocate_registry_id() -> u64 {
        NEXT_SESSION_REGISTRY_ID.fetch_add(1, Ordering::Relaxed)
    }

    /// Unique monotonic identifier isolating this registry's in-memory context checkpoints.
    #[must_use]
    pub const fn registry_id(&self) -> u64 {
        self.registry_id
    }

    /// Override this registry's identifier to match an owning [`crate::Runtime`].
    #[must_use]
    pub const fn with_registry_id(mut self, registry_id: u64) -> Self {
        self.registry_id = registry_id;
        self
    }

    /// Maximum active session capacity.
    #[must_use]
    pub const fn max_sessions(&self) -> usize {
        self.max_sessions
    }

    /// Active state tiering configuration.
    #[must_use]
    pub const fn tiering_config(&self) -> &StateTieringConfig {
        &self.tiering_config
    }
    /// Builder method to configure custom state tiering thresholds and spill directory.
    #[must_use]
    pub fn with_tiering(mut self, tiering_config: StateTieringConfig) -> Self {
        self.spill_store = ColdSpillStore::new(tiering_config.spill_dir.clone());
        self.tiering_config = tiering_config;
        self
    }

    /// Builder method to attach a shared [`RuntimeMemoryController`].
    #[must_use]
    pub fn with_memory_controller(mut self, controller: Arc<RuntimeMemoryController>) -> Self {
        self.memory_controller = controller;
        self
    }

    /// Access the underlying `ColdSpillStore`.
    #[must_use]
    pub const fn spill_store(&self) -> &ColdSpillStore {
        &self.spill_store
    }

    /// Number of currently resident active sessions across all tiers.
    #[must_use]
    pub fn active_count(&self) -> usize {
        self.sessions.len()
    }

    /// Total count of message-boundary anchor checkpoints active across all sessions.
    #[must_use]
    pub fn total_anchor_count(&self) -> usize {
        self.sessions.values().map(|e| e.anchors.len()).sum()
    }

    /// Count of sessions categorized by lifecycle tier.
    #[must_use]
    pub fn tier_counts(&self) -> TierCounts {
        let mut counts = TierCounts::default();
        for entry in self.sessions.values() {
            match entry.tier() {
                SessionTier::Hot => counts.hot += 1,
                SessionTier::Warm | SessionTier::YieldedToChildren => counts.warm += 1,
                SessionTier::Cold => counts.cold += 1,
                SessionTier::Evicted => counts.evicted += 1,
            }
        }
        counts
    }

    /// Total prefix cache hits achieved via zero-copy `CoW` snapshot forking (`L83.B.5`).
    #[must_use]
    pub const fn prefix_cache_fork_hits(&self) -> usize {
        self.prefix_cache_fork_hits
    }

    /// Total estimated memory bytes consumed in host RAM by all registered sessions.
    #[must_use]
    pub fn total_memory_bytes(&self) -> u64 {
        let sum: usize = self
            .sessions
            .values()
            .map(|e| e.estimated_memory_bytes)
            .sum();
        sum as u64
    }

    /// Access a session by ID immutably.
    #[must_use]
    pub fn get(&self, id: &SessionId) -> Option<&SessionEntry> {
        self.sessions.get(id)
    }

    /// Mutable iterator over all registered session entries.
    pub fn values_mut(&mut self) -> impl Iterator<Item = &mut SessionEntry> {
        self.sessions.values_mut()
    }

    /// Access a session mutably, updating its LRU position and access timestamp.
    pub fn get_mut(&mut self, id: &SessionId) -> Option<&mut SessionEntry> {
        if self.sessions.contains_key(id) {
            self.touch_lru(id);
            let entry = self.sessions.get_mut(id)?;
            entry.touch();
            Some(entry)
        } else {
            None
        }
    }

    /// Acquire an active execution lease on a session by ID.
    pub fn acquire_lease(&mut self, id: &SessionId) -> bool {
        if let Some(entry) = self.sessions.get_mut(id) {
            entry.acquire_lease();
            entry.touch();
            true
        } else {
            false
        }
    }

    /// Release an active execution lease on a session by ID.
    pub fn release_lease(&mut self, id: &SessionId) {
        if let Some(entry) = self.sessions.get_mut(id) {
            entry.release_lease();
        }
    }

    /// Query whether a session is currently leased.
    #[must_use]
    pub fn is_leased(&self, id: &SessionId) -> bool {
        self.sessions.get(id).is_some_and(SessionEntry::is_leased)
    }

    pub(in crate::session) fn touch_lru(&mut self, id: &SessionId) {
        self.lru_keys.retain(|k| k != id);
        self.lru_keys.push_back(id.clone());
    }

    /// Take the existing anchor snapshots for a session (`L80.E.4`).
    pub fn take_anchors(&mut self, id: &SessionId) -> Vec<AnchorSnapshot> {
        self.sessions
            .get_mut(id)
            .map_or_else(Vec::new, |e| std::mem::take(&mut e.anchors))
    }

    /// Restore anchor snapshots to a session entry (`L80.E.4`).
    pub fn restore_anchors(&mut self, id: &SessionId, anchors: Vec<AnchorSnapshot>) {
        if let Some(entry) = self.sessions.get_mut(id)
            && entry.anchors.is_empty()
        {
            entry.anchors = anchors;
        }
    }

    /// Register that a session is yielding during tool execution.
    pub fn register_yield(&mut self, id: &SessionId, expected_idle: Option<Duration>) {
        if let Some(entry) = self.sessions.get_mut(id) {
            entry.is_yielding = true;
            entry.yield_until = expected_idle.map(|d| Instant::now() + d);
        }
    }

    /// Clear yield status for a session.
    pub fn clear_yield(&mut self, id: &SessionId) {
        if let Some(entry) = self.sessions.get_mut(id) {
            entry.is_yielding = false;
            entry.yield_until = None;
        }
    }

    /// Check if a session is currently yielding.
    #[must_use]
    pub fn is_yielding(&self, id: &SessionId) -> bool {
        self.sessions.get(id).is_some_and(|e| e.is_yielding)
    }

    /// Access the lock-free read-sharded radix prefix cache (`L152.D.1`).
    #[must_use]
    pub const fn sharded_radix_cache(&self) -> &Arc<ShardedRadixKvCache> {
        &self.sharded_radix_cache
    }
}

impl Drop for SessionRegistry {
    fn drop(&mut self) {
        crate::checkpoint::clear_registry_ctx_checkpoints(self.registry_id);
    }
}

pub(crate) fn session_id_matches_prefix_boundary(a: &str, b: &str) -> bool {
    const DELIMITERS: [char; 4] = [':', '/', '#', '_'];
    if a.is_empty() || b.is_empty() {
        return false;
    }
    if a == b {
        return true;
    }
    if let Some(rest) = a.strip_prefix(b) {
        return rest.starts_with(DELIMITERS);
    }
    if let Some(rest) = b.strip_prefix(a) {
        return rest.starts_with(DELIMITERS);
    }
    false
}
