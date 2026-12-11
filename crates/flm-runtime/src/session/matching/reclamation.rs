//! Radix cache accessors and tiered memory reclamation for [`crate::session::SessionRegistry`].

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

use flm_agent::TokenCount;
use flm_engine::SessionState;

use super::super::{anchor::PrefixIndexEntry, registry::SessionRegistry};
use crate::{
    memory_pressure::{MemoryTrimLevel, MemoryTrimReport, RuntimeMemoryController},
    prefix_cache::{ConfigFingerprint, PrefixCache, PrefixHash, PrefixMatchDecision},
    tiered_state::TieredSessionState,
    types::{PrincipalScope, SessionId, SessionTier},
};

impl SessionRegistry {
    /// Access the lock-free `ArcSwap` prefix index snapshot (`L75.I.2`).
    #[must_use]
    pub fn lock_free_prefix_index(&self) -> Arc<HashMap<PrefixHash, Vec<PrefixIndexEntry>>> {
        self.index_snapshot.load_full()
    }
    /// Access the shared [`flm_stream::ArcSwap`] handle backing the prefix index (`L75.I.2`).
    #[must_use]
    pub const fn index_snapshot_handle(
        &self,
    ) -> &Arc<flm_stream::ArcSwap<HashMap<PrefixHash, Vec<PrefixIndexEntry>>>> {
        &self.index_snapshot
    }
    /// Access the adapter-scoped [`crate::prefix_cache::RadixKvCache`] (`L75.I.2`).
    #[must_use]
    pub const fn radix_cache(&self) -> &crate::prefix_cache::RadixKvCache {
        &self.radix_cache
    }
    /// Mutably access the adapter-scoped [`crate::prefix_cache::RadixKvCache`] (`L75.I.2`).
    pub const fn radix_cache_mut(&mut self) -> &mut crate::prefix_cache::RadixKvCache {
        &mut self.radix_cache
    }
    /// Insert a shared prefix snapshot into [`crate::prefix_cache::RadixKvCache`] (`L75.I.2`).
    pub fn insert_radix_snapshot(
        &mut self,
        tokens: &[u32],
        adapter_digest: crate::prefix_cache::AdapterSetDigest,
        state: SessionState,
        last_logits: Vec<f32>,
    ) -> (PrefixHash, crate::prefix_cache::RadixPrefixLease) {
        self.insert_radix_snapshot_scoped(
            &PrincipalScope::default(),
            tokens,
            adapter_digest,
            state,
            last_logits,
        )
    }
    /// Insert a shared prefix snapshot scoped to `scope` into [`crate::prefix_cache::RadixKvCache`].
    pub fn insert_radix_snapshot_scoped(
        &mut self,
        scope: &PrincipalScope,
        tokens: &[u32],
        adapter_digest: crate::prefix_cache::AdapterSetDigest,
        state: SessionState,
        last_logits: Vec<f32>,
    ) -> (PrefixHash, crate::prefix_cache::RadixPrefixLease) {
        self.radix_cache
            .insert_snapshot_scoped(scope, tokens, adapter_digest, state, last_logits)
    }
    /// Fork a shared prefix snapshot from [`crate::prefix_cache::RadixKvCache`] (`L75.I.2`).
    pub fn fork_snapshot(
        &mut self,
        tokens: &[u32],
        adapter_digest: crate::prefix_cache::AdapterSetDigest,
    ) -> Option<(
        crate::prefix_cache::SharedSessionSnapshot,
        crate::prefix_cache::RadixPrefixLease,
    )> {
        self.fork_snapshot_scoped(&PrincipalScope::default(), tokens, adapter_digest)
    }
    /// Fork a shared prefix snapshot scoped to `scope` from [`crate::prefix_cache::RadixKvCache`].
    pub fn fork_snapshot_scoped(
        &mut self,
        scope: &PrincipalScope,
        tokens: &[u32],
        adapter_digest: crate::prefix_cache::AdapterSetDigest,
    ) -> Option<(
        crate::prefix_cache::SharedSessionSnapshot,
        crate::prefix_cache::RadixPrefixLease,
    )> {
        if self
            .radix_cache
            .fork_snapshot_scoped(scope, tokens, adapter_digest)
            .is_none()
        {
            let candidate = self.sessions.iter().find_map(|(sid, entry)| {
                if entry.scope == *scope
                    && entry.config_fingerprint.adapter_digest() == adapter_digest
                    && entry.token_history().starts_with(tokens)
                {
                    let (st, lg) = match &entry.tiered_state {
                        TieredSessionState::Hot {
                            state, last_logits, ..
                        } => match state.try_fork_cow() {
                            Ok(forked) => (Some(forked), last_logits.clone()),
                            Err(err) => {
                                tracing::warn!(
                                    session_id = %sid,
                                    error = %err,
                                    "Skipping Hot session radix backfill after GPU sync error"
                                );
                                (None, Vec::new())
                            }
                        },
                        TieredSessionState::Warm { payload } => {
                            let (forked_warm, _metrics) = payload.fork_branch_cow();
                            let (st, lg) = forked_warm.into_session_state();
                            (Some(st), lg)
                        }
                        _ => (None, Vec::new()),
                    };
                    st.map(|state| {
                        (
                            sid.clone(),
                            entry.scope.clone(),
                            entry.token_history().to_vec(),
                            entry.config_fingerprint,
                            state,
                            lg,
                        )
                    })
                } else {
                    None
                }
            });
            if let Some((sid, cand_scope, hist, fp, state, logits)) = candidate {
                self.register_radix_entry_scoped(&sid, &cand_scope, &hist, fp, &state, &logits);
            }
        }
        self.radix_cache
            .fork_snapshot_scoped(scope, tokens, adapter_digest)
    }
    /// Find the registered session with the longest valid prefix matching `prompt_tokens`.
    #[must_use]
    pub fn find_longest_prefix_match(
        &mut self,
        prompt_tokens: &[u32],
    ) -> Option<(SessionId, usize, SessionState, Vec<f32>)> {
        self.find_best_prefix_match_scoped(
            &PrincipalScope::default(),
            ConfigFingerprint::empty(),
            prompt_tokens,
        )
    }
    /// Find the registered session or scoped radix snapshot with the longest valid prefix matching `(scope, fingerprint, prompt_tokens)`.
    #[must_use]
    pub fn find_best_prefix_match_scoped(
        &mut self,
        scope: &PrincipalScope,
        fingerprint: ConfigFingerprint,
        prompt_tokens: &[u32],
    ) -> Option<(SessionId, usize, SessionState, Vec<f32>)> {
        let outcome = self.find_prefix_match(scope, fingerprint, prompt_tokens, TokenCount::new(1));
        if let (Some(id), PrefixMatchDecision::Extension { reused }, Some((state, logits))) =
            (outcome.session_id, outcome.decision, outcome.state)
        {
            Some((id, reused.get() as usize, state, logits))
        } else {
            None
        }
    }
    /// Clear all in-memory session entries and GPU state while preserving persisted disk `.flmprefix` files (`L171.C.1`).
    pub fn clear_in_memory(&mut self) {
        let count = self.sessions.len();
        self.sessions.clear();
        Arc::make_mut(&mut self.prefix_index).clear();
        self.radix_cache.clear();
        self.sharded_radix_cache.clear();
        self.lru_keys.clear();
        crate::checkpoint::clear_registry_ctx_checkpoints(self.registry_id);
        self.publish_index_snapshot();
        if count > 0 {
            tracing::info!(count, "Cleared in-memory session states from registry");
        }
    }

    /// Purge all in-memory session entries and delete all spilled `.flmprefix` files from disk (`L171.C.1`).
    pub fn purge_all_including_disk(&mut self) {
        self.spill_store.clear();
        self.clear_in_memory();
    }

    /// Clear all session entries and deallocate GPU/disk state.
    pub fn clear(&mut self) {
        self.purge_all_including_disk();
    }
    /// Access the underlying [`RuntimeMemoryController`].
    #[must_use]
    pub const fn memory_controller(&self) -> &Arc<RuntimeMemoryController> {
        &self.memory_controller
    }
    /// Access the managed [`PrefixCache`].
    #[must_use]
    pub fn prefix_cache(&self) -> &Arc<Mutex<PrefixCache>> {
        self.memory_controller.prefix_cache()
    }
    /// Query the current target `SlotPool` residency cap (in slots).
    #[must_use]
    pub fn slot_pool_cap(&self) -> usize {
        self.memory_controller.slot_pool_cap()
    }
    /// Set the target `SlotPool` residency cap (in slots).
    pub fn set_slot_pool_cap(&self, slots: usize) {
        self.memory_controller.set_slot_pool_cap(slots);
    }
    /// Register an open [`flm_safetensors::source::MmapSource`] shard for `MADV_DONTNEED` reclamation.
    pub fn register_mmap_source(&self, source: Arc<flm_safetensors::source::MmapSource>) {
        self.memory_controller.register_mmap_source(source);
    }

    /// Demote a session to `Cold` (`.flmprefix` disk spill), releasing its `Hot` `SessionState` (`L83.B.1`).
    ///
    /// # Errors
    /// Returns [`crate::error::RuntimeError`] if spilling to `.flmprefix` fails.
    pub fn demote_session_to_cold(
        &mut self,
        id: &SessionId,
    ) -> Result<Option<std::path::PathBuf>, crate::error::RuntimeError> {
        let freed = self.radix_cache.release_hot_snapshots_for_session(id);
        tracing::trace!(session_id = %id, freed_radix_bytes = freed, "Released hot radix snapshots before cold spill");
        let Some(entry) = self.sessions.get_mut(id) else {
            return Ok(None);
        };
        let hash = entry.prefix_hash;
        drop(crate::checkpoint::take_scoped_session_ctx_checkpoints(
            self.registry_id,
            &entry.scope,
            id,
        ));
        entry.demote_to_cold(&self.spill_store, id, hash)?;
        Ok(match entry.tiered_state {
            TieredSessionState::Cold { ref spill_path, .. } => Some(spill_path.clone()),
            _ => None,
        })
    }
    /// Total retained `Hot` `SessionState` bytes across all sessions, anchors, and `RadixKvCache` snapshots (`L83.B.1`).
    #[must_use]
    pub fn total_retained_hot_bytes(&self) -> usize {
        self.sessions
            .values()
            .fold(self.radix_cache.retained_hot_snapshot_bytes(), |acc, e| {
                let anc: usize = e
                    .anchors
                    .iter()
                    .map(|a| a.tiered_state.hot_memory_bytes())
                    .sum();
                acc.saturating_add(e.tiered_state.hot_memory_bytes())
                    .saturating_add(anc)
            })
    }
    /// Demote all unleased idle `Hot` or `Warm` sessions in this registry to `Cold` disk spill.
    pub fn demote_unleased_sessions_for_trim(&mut self, level: MemoryTrimLevel) -> usize {
        if !level.requires_aggressive_reclaim() {
            return 0;
        }
        let mut demoted = 0usize;
        for (id, entry) in &mut self.sessions {
            if entry.is_leased() {
                continue;
            }
            let freed = self.radix_cache.release_hot_snapshots_for_session(id);
            tracing::trace!(session_id = %id, freed_radix_bytes = freed, "Released hot radix snapshots for memory trim");
            drop(crate::checkpoint::take_scoped_session_ctx_checkpoints(
                self.registry_id,
                &entry.scope,
                id,
            ));
            if matches!(entry.tier(), SessionTier::Hot | SessionTier::Warm)
                && entry
                    .tiered_state
                    .demote_to_cold(&self.spill_store, id, entry.prefix_hash)
                    .is_ok()
            {
                entry.estimated_memory_bytes = entry.tiered_state.estimated_memory_bytes();
                demoted = demoted.saturating_add(1);
            }
            for (idx, a) in entry.anchors.iter_mut().enumerate() {
                let anc_id = SessionId::new(format!("{id}_anc_{idx}"));
                if matches!(a.tiered_state.tier(), SessionTier::Hot | SessionTier::Warm)
                    && a.tiered_state
                        .demote_to_cold(&self.spill_store, &anc_id, a.prefix_hash)
                        .is_ok()
                {
                    demoted = demoted.saturating_add(1);
                }
            }
        }
        demoted
    }
    /// Handle Android `onTrimMemory(level)` lifecycle callback on this session registry (`L43.3`).
    pub fn on_trim_memory(&mut self, level: MemoryTrimLevel) -> MemoryTrimReport {
        let extra_evicted = self.demote_unleased_sessions_for_trim(level);
        self.apply_memory_pressure(level.to_runtime_memory_pressure());
        self.memory_controller
            .execute_trim(level, None, extra_evicted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        SessionEntry,
        prefix_cache::{EMPTY_ADAPTER_SET_DIGEST, RADIX_BLOCK_TOKENS},
        session::registry::session_id_matches_prefix_boundary,
    };

    fn test_session_state() -> SessionState {
        let spec = flm_testkit::tiny_model::TinyModelSpec {
            num_layers: 1,
            num_experts: 8,
            hidden_size: 64,
            intermediate_size: 128,
            group_size: 64,
            vocab_size: 1024,
        };
        let config =
            flm_model::ModelConfig::from_json_str(&spec.config_json_string()).expect("config");
        SessionState::from_config(&config)
    }

    #[test]
    fn clear_wipes_radix_cache_and_sharded_radix_cache() {
        let mut registry = SessionRegistry::default();
        let tokens = [7_u32; RADIX_BLOCK_TOKENS];
        let mut state = test_session_state();
        state.token_history = tokens.to_vec();
        let (_hash, _lease) = registry.insert_radix_snapshot(
            &tokens,
            EMPTY_ADAPTER_SET_DIGEST,
            state,
            vec![0.0_f32; 8],
        );
        let digest = registry
            .sharded_radix_cache()
            .insert_block("sess-clear-test", 0, tokens);
        assert!(digest.is_ok());
        assert!(registry.radix_cache().snapshots_len() > 0);
        assert!(registry.sharded_radix_cache().total_blocks() > 0);

        registry.clear();

        assert_eq!(registry.radix_cache().snapshots_len(), 0);
        assert_eq!(registry.radix_cache().nodes_len(), 0);
        assert_eq!(registry.radix_cache().edges_len(), 0);
        assert_eq!(registry.sharded_radix_cache().total_blocks(), 0);
    }

    #[test]
    fn session_id_prefix_matching_requires_delimiter_boundary() {
        assert!(!session_id_matches_prefix_boundary("sess-1", "sess-10"));
        assert!(!session_id_matches_prefix_boundary("sess-10", "sess-1"));
        assert!(session_id_matches_prefix_boundary("sess-1", "sess-1:main"));
        assert!(session_id_matches_prefix_boundary("sess-1", "sess-1/sub"));
        assert!(session_id_matches_prefix_boundary("sess-1", "sess-1#2"));
        assert!(session_id_matches_prefix_boundary("sess-1", "sess-1_child"));

        let mut registry = SessionRegistry::default();
        let mut state = test_session_state();
        state.token_history = vec![1, 2, 3, 4];
        let sid_10 = SessionId::new("sess-10");
        registry.insert_or_update(&sid_10, state, vec![0.0; 4]);

        let sid_1 = SessionId::new("sess-1");
        registry.yield_parent(&sid_1);
        assert_eq!(
            registry.get(&sid_10).map(SessionEntry::tier),
            Some(SessionTier::Hot),
            "sess-1 must not collide with sess-10 during yield_parent"
        );
        assert!(
            !registry.fork_session_prefix(&sid_1, &SessionId::new("child-from-1")),
            "sess-1 must not fork from unrelated sess-10"
        );
    }
}
