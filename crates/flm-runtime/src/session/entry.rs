//! Session entry holding active or tiered state, anchors, memory footprint, and leases.

use std::time::Instant;

use flm_engine::{Engine, SessionState};

use super::anchor::AnchorSnapshot;
use crate::{
    error::RuntimeError,
    prefix_cache::{ConfigFingerprint, PrefixHash},
    tiered_state::{ColdSpillStore, TieredSessionState},
    types::{PrincipalScope, ResidencySignature, SessionId, SessionTier},
};

/// A registered session entry holding active or tiered state, history, and timestamps.
#[derive(Debug, Clone)]
pub struct SessionEntry {
    /// Unique session identifier.
    pub id: SessionId,
    /// Principal security scope for tenant isolation (`docs/design/serve.md` §16.4.7, §16.7).
    pub scope: PrincipalScope,
    /// Model and runtime configuration fingerprint (`docs/design/serve.md` §16.4.7).
    pub config_fingerprint: ConfigFingerprint,
    /// Tiered session state container (Hot, Warm, Cold, Evicted).
    pub tiered_state: TieredSessionState,
    /// Message boundary checkpoint anchors (`docs/design/serve.md` §16.4.7).
    pub anchors: Vec<AnchorSnapshot>,
    /// Expert working set residency signature bitset (`docs/design/serve.md` §16.4.2).
    pub residency_signature: ResidencySignature,
    /// Instant when this session was last accessed or executed.
    pub last_accessed: Instant,
    /// Rolling 64-bit hash of the session's prompt token prefix.
    pub prefix_hash: PrefixHash,
    /// Estimated memory footprint in host RAM in bytes.
    pub estimated_memory_bytes: usize,
    /// Whether this session is currently yielding its execution slot in a tool gap.
    pub is_yielding: bool,
    /// Optional expected resume timestamp when yielding.
    pub yield_until: Option<Instant>,
    /// Number of active execution leases held on this session.
    pub active_leases: usize,
    /// Number of active child subagents currently yielding this parent session (`L83.B.5`).
    pub active_child_yields: usize,
    /// Prefix hashes registered in `SessionRegistry::prefix_index` for this session and its anchors (`L174.C.2`).
    pub(crate) indexed_prefix_hashes: Vec<PrefixHash>,
    /// Number of complete `16`-token blocks registered in `ShardedRadixKvCache` (`L174.C.2`).
    pub(crate) sharded_indexed_blocks: usize,
    /// Chained 64-bit digest of the last registered block (`0` when `sharded_indexed_blocks == 0`, `L174.C.2`).
    pub(crate) sharded_last_digest: u64,
    /// Rolling `PrefixHash` covering `&token_history[..sharded_indexed_blocks * RADIX_BLOCK_TOKENS]` (`L174.C.2`).
    pub(crate) sharded_prefix_hash: PrefixHash,
}

impl SessionEntry {
    /// Create a new empty/evicted session entry (`L80.C.5`).
    #[must_use]
    pub fn empty(id: SessionId) -> Self {
        Self {
            id,
            scope: PrincipalScope::default(),
            config_fingerprint: ConfigFingerprint::empty(),
            tiered_state: TieredSessionState::Evicted {
                prefix_hash: PrefixHash::default(),
                history_len: 0,
            },
            anchors: Vec::new(),
            residency_signature: ResidencySignature::empty(),
            last_accessed: Instant::now(),
            prefix_hash: PrefixHash::default(),
            estimated_memory_bytes: 0,
            is_yielding: false,
            yield_until: None,
            active_leases: 0,
            active_child_yields: 0,
            indexed_prefix_hashes: Vec::new(),
            sharded_indexed_blocks: 0,
            sharded_last_digest: 0,
            sharded_prefix_hash: PrefixHash::default(),
        }
    }

    /// Create a new session entry in the `Hot` tier with default scope and fingerprint.
    #[must_use]
    pub fn new(id: SessionId, state: SessionState, last_logits: Vec<f32>) -> Self {
        Self::with_scope_and_fingerprint(
            id,
            PrincipalScope::default(),
            ConfigFingerprint::empty(),
            state,
            last_logits,
        )
    }

    /// Create a new session entry with explicit principal scope and configuration fingerprint.
    #[must_use]
    pub fn with_scope_and_fingerprint(
        id: SessionId,
        scope: PrincipalScope,
        config_fingerprint: ConfigFingerprint,
        state: SessionState,
        last_logits: Vec<f32>,
    ) -> Self {
        let prefix_hash = PrefixHash::from_tokens(&state.token_history);
        let tiered_state = TieredSessionState::new_hot(state, last_logits);
        let memory_bytes = tiered_state.estimated_memory_bytes();
        Self {
            id,
            scope,
            config_fingerprint,
            tiered_state,
            anchors: Vec::new(),
            residency_signature: ResidencySignature::empty(),
            last_accessed: Instant::now(),
            prefix_hash,
            estimated_memory_bytes: memory_bytes,
            is_yielding: false,
            yield_until: None,
            active_leases: 0,
            active_child_yields: 0,
            indexed_prefix_hashes: Vec::new(),
            sharded_indexed_blocks: 0,
            sharded_last_digest: 0,
            sharded_prefix_hash: PrefixHash::default(),
        }
    }

    /// Whether this session is currently leased by an active in-flight turn or queue slice.
    #[must_use]
    pub const fn is_leased(&self) -> bool {
        self.active_leases > 0
    }

    /// Whether this session is currently active or protected from eviction (leased or yielding within window).
    #[must_use]
    pub fn is_protected(&self, now: Instant) -> bool {
        if self.is_leased() || self.active_child_yields > 0 {
            return true;
        }
        if self.is_yielding {
            if let Some(until) = self.yield_until {
                if now < until {
                    return true;
                }
            } else {
                return true;
            }
        }
        false
    }

    /// Acquire an active execution lease on this session, preventing LRU/TTL eviction and tier demotion.
    pub const fn acquire_lease(&mut self) {
        self.active_leases = self.active_leases.saturating_add(1);
    }

    /// Release an active execution lease on this session.
    pub const fn release_lease(&mut self) {
        self.active_leases = self.active_leases.saturating_sub(1);
    }

    /// Increment active child subagent yields counter (`L83.B.5`).
    pub const fn yield_to_child(&mut self) {
        self.active_child_yields = self.active_child_yields.saturating_add(1);
    }

    /// Decrement active child subagent yields counter (`L83.B.5`).
    pub const fn resume_from_child(&mut self) {
        self.active_child_yields = self.active_child_yields.saturating_sub(1);
    }

    /// Refresh access timestamp.
    pub fn touch(&mut self) {
        self.last_accessed = Instant::now();
    }

    /// Current lifecycle tier (`L83.B.5`).
    #[must_use]
    pub const fn tier(&self) -> SessionTier {
        if self.active_child_yields > 0 {
            SessionTier::YieldedToChildren
        } else {
            self.tiered_state.tier()
        }
    }

    /// Whether this session is currently resident in the Hot (f32) tier.
    #[must_use]
    pub const fn is_hot(&self) -> bool {
        self.active_child_yields == 0 && matches!(self.tiered_state, TieredSessionState::Hot { .. })
    }

    /// Whether this session is currently resident in the Warm (bf16) tier.
    #[must_use]
    pub const fn is_warm(&self) -> bool {
        matches!(self.tiered_state, TieredSessionState::Warm { .. })
    }

    /// Whether this session is currently resident in the Cold (disk spill) tier.
    #[must_use]
    pub const fn is_cold(&self) -> bool {
        matches!(self.tiered_state, TieredSessionState::Cold { .. })
    }

    /// Access token history slice without disk I/O.
    #[must_use]
    pub fn token_history(&self) -> &[u32] {
        self.tiered_state.token_history()
    }

    /// Immutable access to Hot state if resident.
    #[must_use]
    pub fn hot_state(&self) -> Option<(&SessionState, &[f32])> {
        match &self.tiered_state {
            TieredSessionState::Hot {
                state, last_logits, ..
            } => Some((state.as_ref(), last_logits.as_slice())),
            _ => None,
        }
    }

    /// Mutable access to Hot state if resident.
    pub fn hot_state_mut(&mut self) -> Option<(&mut SessionState, &mut Vec<f32>)> {
        match &mut self.tiered_state {
            TieredSessionState::Hot {
                state, last_logits, ..
            } => Some((state.as_mut(), last_logits)),
            _ => None,
        }
    }

    /// Add an anchor snapshot, enforcing `max_anchors` capacity via LRU / FIFO eviction.
    ///
    /// Returns the rolling prefix hash of any anchor snapshot evicted from the FIFO buffer.
    pub fn add_anchor(
        &mut self,
        anchor: AnchorSnapshot,
        max_anchors: usize,
        spill_store: &ColdSpillStore,
    ) -> Option<PrefixHash> {
        if max_anchors == 0 {
            return None;
        }
        let mut evicted_hash = None;
        while self.anchors.len() >= max_anchors {
            let removed = self.anchors.remove(0);
            evicted_hash = Some(removed.prefix_hash);
            if let TieredSessionState::Cold { ref spill_path, .. } = removed.tiered_state {
                match spill_store.remove(spill_path) {
                    Ok(()) => {}
                    Err(err) => {
                        tracing::debug!(error = %err, "Failed to remove evicted anchor spill file");
                    }
                }
            }
        }
        self.anchors.push(anchor);
        self.recompute_estimated_memory();
        evicted_hash
    }

    /// Demote session state and all anchors to Warm (bf16) tier.
    pub fn demote_to_warm(&mut self) {
        self.tiered_state.demote_to_warm();
        self.anchors.retain(|a| !a.is_device());
        for anchor in &mut self.anchors {
            anchor.tiered_state.demote_to_warm();
        }
        self.recompute_estimated_memory();
    }

    /// Demote session state and all anchors to Cold (disk spill) tier.
    ///
    /// # Errors
    /// Returns [`RuntimeError::Internal`] if spill fails.
    pub fn demote_to_cold(
        &mut self,
        spill_store: &ColdSpillStore,
        id: &SessionId,
        hash: PrefixHash,
    ) -> Result<(), RuntimeError> {
        self.tiered_state.demote_to_cold(spill_store, id, hash)?;
        self.anchors.retain(|a| !a.is_device());
        for (i, anchor) in self.anchors.iter_mut().enumerate() {
            let anchor_id = SessionId::new(format!("{id}_anc_{i}"));
            anchor
                .tiered_state
                .demote_to_cold(spill_store, &anchor_id, anchor.prefix_hash)?;
        }
        self.recompute_estimated_memory();
        Ok(())
    }

    /// Demote session state and all anchors to Evicted tier.
    ///
    /// # Errors
    /// Returns [`RuntimeError::Internal`] if spill cleanup fails.
    pub fn demote_to_evicted(
        &mut self,
        spill_store: &ColdSpillStore,
        hash: PrefixHash,
    ) -> Result<(), RuntimeError> {
        self.tiered_state.demote_to_evicted(spill_store, hash)?;
        self.anchors.retain(|a| !a.is_device());
        for anchor in &mut self.anchors {
            anchor
                .tiered_state
                .demote_to_evicted(spill_store, anchor.prefix_hash)?;
        }
        self.recompute_estimated_memory();
        Ok(())
    }

    pub(crate) fn recompute_estimated_memory(&mut self) {
        let base = self.tiered_state.estimated_memory_bytes();
        let anchors_mem: usize = self
            .anchors
            .iter()
            .map(|a| a.tiered_state.estimated_memory_bytes())
            .sum();
        self.estimated_memory_bytes = base.saturating_add(anchors_mem);
    }

    /// Ensure the session is promoted to `Hot` tier, allocating engine resources if needed.
    ///
    /// # Errors
    /// Returns [`RuntimeError::Internal`] if promotion fails.
    pub fn ensure_hot(
        &mut self,
        engine: &Engine,
        spill_store: &ColdSpillStore,
    ) -> Result<(&mut SessionState, &mut Vec<f32>), RuntimeError> {
        self.tiered_state.promote_to_hot(engine, spill_store)?;
        self.recompute_estimated_memory();
        match &mut self.tiered_state {
            TieredSessionState::Hot {
                state, last_logits, ..
            } => Ok((state.as_mut(), last_logits)),
            _ => Err(RuntimeError::Internal(
                "Expected hot state after promotion".to_owned(),
            )),
        }
    }
}
