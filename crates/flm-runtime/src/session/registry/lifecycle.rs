//! Tiered session lifecycle transitions, `max_hot_sessions` promotion enforcement,
//! LRU/TTL eviction, subagent `CoW` prefix forks, and chunk compaction (`L180.F`).

use std::time::Instant;

use flm_engine::SessionState;

use super::{SessionRegistry, clear_scoped_ctx_checkpoints, session_id_matches_prefix_boundary};
use crate::{
    error::RuntimeError,
    prefix_cache::{ConfigFingerprint, PrefixHash, RADIX_BLOCK_TOKENS},
    session::{anchor::AnchorSnapshot, entry::SessionEntry},
    tiered_state::TieredSessionState,
    types::{MemoryPressure, PrincipalScope, ResidencySignature, SessionId},
};

impl SessionRegistry {
    /// Insert or update a session state with default scope and fingerprint.
    pub fn insert_or_update(&mut self, id: &SessionId, state: SessionState, last_logits: Vec<f32>) {
        self.insert_or_update_scoped(
            id,
            PrincipalScope::default(),
            ConfigFingerprint::empty(),
            state,
            last_logits,
            Vec::new(),
        );
    }

    /// Insert or update a session state with full scope, fingerprint, and anchor checkpoints (`L180.F`).
    ///
    /// Enforces `max_hot_sessions` even when updating an existing `Warm` or `Cold` session back to `Hot`.
    pub fn insert_or_update_scoped(
        &mut self,
        id: &SessionId,
        scope: PrincipalScope,
        fingerprint: ConfigFingerprint,
        state: SessionState,
        last_logits: Vec<f32>,
        anchors: Vec<AnchorSnapshot>,
    ) {
        let expired = self.evict_expired_no_publish(Instant::now());
        if expired > 0 {
            tracing::trace!(expired, "Evicted expired sessions during insert");
        }
        let (existing_sig, existing_leases, sharded_cursor) = if let Some(old_entry) =
            self.sessions.remove(id)
        {
            let cursor = self.resolve_sharded_extension_cursor(
                &old_entry,
                &scope,
                fingerprint,
                &state.token_history,
            );
            let freed = self.radix_cache.release_hot_snapshots_for_session(id);
            tracing::trace!(
                session_id = %id,
                freed_radix_bytes = freed,
                "Released old hot radix snapshots on session update"
            );
            self.remove_hashes_from_prefix_index_no_publish(id, &old_entry.indexed_prefix_hashes);
            self.cleanup_session_spills(&old_entry);
            self.enforce_tier_limits_no_publish();
            (
                old_entry.residency_signature,
                old_entry.active_leases,
                cursor,
            )
        } else {
            self.enforce_tier_limits_no_publish();
            (
                ResidencySignature::empty(),
                0,
                (0, 0, PrefixHash::from_tokens(&[])),
            )
        };
        let mut entry = SessionEntry::with_scope_and_fingerprint(
            id.clone(),
            scope,
            fingerprint,
            state,
            last_logits,
        );
        entry.active_leases = existing_leases;
        let mut sig = existing_sig;
        if let Some((st, _)) = entry.hot_state() {
            sig.update_from_model_state(&st.model_state);
        }
        entry.residency_signature = sig;
        entry.anchors = anchors;
        entry.recompute_estimated_memory();
        if !entry.token_history().is_empty() {
            self.register_sharded_blocks_incremental(&mut entry, sharded_cursor);
        }
        let to_index = self.register_entry_radix_and_collect_hashes(id, fingerprint, &entry);
        self.sessions.insert(id.clone(), entry);
        for (hash, anchor_hash) in to_index {
            self.insert_into_prefix_index_no_publish(id.clone(), hash, anchor_hash);
        }
        self.touch_lru(id);
        self.publish_index_snapshot();
    }

    /// Promote a `Warm` or `Cold` session to `Hot`, strictly enforcing `max_hot_sessions` first (`L180.F`).
    ///
    /// Demotes the oldest unprotected `Hot` session(s) to `Warm` (and spills excess `Warm` sessions
    /// to `Cold`) before promoting `id`, so live `Hot` count never exceeds `max_hot_sessions`.
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if `id` is missing or promotion from `Warm`/`Cold` fails.
    pub fn promote_session_to_hot(
        &mut self,
        id: &SessionId,
        engine: &flm_engine::Engine,
    ) -> Result<(&mut SessionState, &mut Vec<f32>), RuntimeError> {
        if !self.sessions.contains_key(id) {
            return Err(RuntimeError::Session(format!(
                "session '{id}' not found for Hot promotion"
            )));
        }
        if !self.sessions.get(id).is_some_and(SessionEntry::is_hot) {
            self.make_room_for_hot_promotion(Some(id));
        }
        self.touch_lru(id);
        let promote_err = match self.sessions.get_mut(id) {
            Some(entry) => {
                entry.touch();
                entry.ensure_hot(engine, &self.spill_store).err()
            }
            None => Some(RuntimeError::Session(format!(
                "session '{id}' missing after LRU update"
            ))),
        };
        if let Some(err) = promote_err {
            self.enforce_warm_limit_no_publish(Instant::now(), None);
            return Err(err);
        }
        let entry = self.sessions.get_mut(id).ok_or_else(|| {
            RuntimeError::Session(format!("session '{id}' missing after Hot promotion"))
        })?;
        entry.ensure_hot(engine, &self.spill_store)
    }

    pub(in crate::session) fn make_room_for_hot_promotion(
        &mut self,
        exclude_id: Option<&SessionId>,
    ) {
        let now = Instant::now();
        let max_hot = self.tiering_config.max_hot_sessions;
        let mut hot_count = self.tier_counts().hot;
        if hot_count >= max_hot {
            for id in self.lru_keys.clone() {
                if hot_count < max_hot {
                    break;
                }
                if exclude_id == Some(&id) {
                    continue;
                }
                if let Some(entry) = self.sessions.get_mut(&id)
                    && entry.is_hot()
                    && !entry.is_protected(now)
                {
                    entry.demote_to_warm();
                    let freed = self.radix_cache.release_hot_snapshots_for_session(&id);
                    tracing::trace!(
                        session_id = %id,
                        freed_radix_bytes = freed,
                        "Demoted LRU Hot session to Warm before Warm->Hot promotion"
                    );
                    hot_count = hot_count.saturating_sub(1);
                }
            }
        }
        if hot_count == 0 {
            self.radix_cache.release_unowned_hot_snapshots();
        }
        self.enforce_warm_limit_no_publish(now, exclude_id);
    }

    /// Demote LRU unleased `Hot` sessions other than `keep_session_id` to `Warm`.
    pub fn demote_other_hot_sessions(&mut self, keep_session_id: Option<&SessionId>) {
        let (now, max_hot, mut hot_count) = (
            Instant::now(),
            self.tiering_config.max_hot_sessions.max(1),
            self.tier_counts().hot,
        );
        for id in self.lru_keys.clone() {
            if hot_count < max_hot {
                break;
            }
            if keep_session_id == Some(&id) {
                continue;
            }
            if let Some(entry) = self.sessions.get_mut(&id)
                && entry.is_hot()
                && !entry.is_protected(now)
            {
                entry.demote_to_warm();
                let freed = self.radix_cache.release_hot_snapshots_for_session(&id);
                tracing::trace!(
                    session_id = %id,
                    freed_radix_bytes = freed,
                    "Demoted hot session to warm"
                );
                hot_count = hot_count.saturating_sub(1);
            }
        }
    }

    /// Demote a specific session from `Hot` to `Warm`, releasing any `Hot` `SessionState` in `RadixKvCache` (`L83.B.1`).
    pub fn demote_hot_session(&mut self, id: &SessionId) {
        if let Some(entry) = self.sessions.get_mut(id)
            && entry.is_hot()
        {
            entry.demote_to_warm();
            let freed = self.radix_cache.release_hot_snapshots_for_session(id);
            tracing::trace!(
                session_id = %id,
                freed_radix_bytes = freed,
                "Demoted session from hot to warm"
            );
        }
        if self.tier_counts().hot == 0 {
            self.radix_cache.release_unowned_hot_snapshots();
        }
    }

    fn enforce_warm_limit_no_publish(&mut self, now: Instant, exclude_id: Option<&SessionId>) {
        let max_warm = self.tiering_config.max_warm_sessions;
        let mut warm_count = self.tier_counts().warm;
        if let Some(ex_id) = exclude_id
            && self.sessions.get(ex_id).is_some_and(|entry| {
                matches!(
                    entry.tier(),
                    crate::types::SessionTier::Warm | crate::types::SessionTier::YieldedToChildren
                )
            })
        {
            warm_count = warm_count.saturating_sub(1);
        }
        if warm_count > max_warm {
            for id in self.lru_keys.clone() {
                if warm_count <= max_warm {
                    break;
                }
                if exclude_id == Some(&id) {
                    continue;
                }
                if let Some(entry) = self.sessions.get_mut(&id)
                    && entry.is_warm()
                    && !entry.is_protected(now)
                {
                    let hash = entry.prefix_hash;
                    clear_scoped_ctx_checkpoints(self.registry_id, &entry.scope, &id);
                    if let Err(e) = entry.demote_to_cold(&self.spill_store, &id, hash) {
                        tracing::warn!(error = %e, session_id = %id, "Failed to demote to Cold; evicting");
                        if let Err(evict_err) = entry.demote_to_evicted(&self.spill_store, hash) {
                            tracing::error!(error = %evict_err, "Eviction fail");
                        }
                    } else {
                        warm_count = warm_count.saturating_sub(1);
                    }
                }
            }
        }
    }

    pub(super) fn enforce_tier_limits_no_publish(&mut self) {
        let now = Instant::now();
        let max_hot = self.tiering_config.max_hot_sessions;
        let mut hot_count = self.tier_counts().hot;
        if hot_count >= max_hot {
            for id in self.lru_keys.clone() {
                if hot_count < max_hot {
                    break;
                }
                if let Some(entry) = self.sessions.get_mut(&id)
                    && entry.is_hot()
                    && !entry.is_protected(now)
                {
                    entry.demote_to_warm();
                    let freed = self.radix_cache.release_hot_snapshots_for_session(&id);
                    tracing::trace!(
                        session_id = %id,
                        freed_radix_bytes = freed,
                        "Released hot radix snapshots during tier limit enforcement"
                    );
                    hot_count = hot_count.saturating_sub(1);
                }
            }
        }
        if hot_count == 0 {
            self.radix_cache.release_unowned_hot_snapshots();
        }

        self.enforce_warm_limit_no_publish(now, None);

        if self.sessions.len() >= self.max_sessions
            && let Some(evicted_id) = self.evict_lru_no_publish()
        {
            tracing::trace!(session_id = %evicted_id, "Evicted LRU session to satisfy max_sessions limit");
        }
    }

    /// Apply memory pressure policy, triggering automatic tier demotions in LRU order.
    pub fn apply_memory_pressure(&mut self, level: MemoryPressure) {
        match level {
            MemoryPressure::Normal => {}
            MemoryPressure::Moderate => self.apply_moderate_pressure(),
            MemoryPressure::Critical => self.apply_critical_pressure(),
        }
    }

    fn apply_moderate_pressure(&mut self) {
        let now = Instant::now();
        let max_hot = 1.min(self.tiering_config.max_hot_sessions);
        let mut hot_count = self.tier_counts().hot;
        for id in self.lru_keys.clone() {
            if hot_count <= max_hot {
                break;
            }
            if let Some(entry) = self.sessions.get_mut(&id)
                && entry.is_hot()
                && !entry.is_protected(now)
            {
                entry.demote_to_warm();
                let freed = self.radix_cache.release_hot_snapshots_for_session(&id);
                tracing::trace!(
                    session_id = %id,
                    freed_radix_bytes = freed,
                    "Released hot radix snapshots under moderate memory pressure"
                );
                hot_count = hot_count.saturating_sub(1);
            }
        }
        if hot_count == 0 {
            self.radix_cache.release_unowned_hot_snapshots();
        }
    }

    fn apply_critical_pressure(&mut self) {
        let now = Instant::now();
        for id in self.lru_keys.clone() {
            if let Some(entry) = self.sessions.get_mut(&id)
                && !entry.is_protected(now)
                && (entry.is_hot() || entry.is_warm())
            {
                let hash = entry.prefix_hash;
                let freed = self.radix_cache.release_hot_snapshots_for_session(&id);
                tracing::trace!(
                    session_id = %id,
                    freed_radix_bytes = freed,
                    "Released hot radix snapshots under critical memory pressure"
                );
                clear_scoped_ctx_checkpoints(self.registry_id, &entry.scope, &id);
                if let Err(e) = entry.demote_to_cold(&self.spill_store, &id, hash) {
                    tracing::warn!(error = %e, session_id = %id, "Failed to demote to Cold; evicting");
                    if let Err(evict_err) = entry.demote_to_evicted(&self.spill_store, hash) {
                        tracing::error!(error = %evict_err, "Eviction fail");
                    }
                }
            }
        }
        if self.tier_counts().hot == 0 {
            self.radix_cache.release_unowned_hot_snapshots();
        }
    }

    pub(super) fn evict_expired_no_publish(&mut self, now: Instant) -> usize {
        let ttl = self.session_idle_ttl;
        let expired_keys: Vec<SessionId> = self
            .sessions
            .iter()
            .filter(|(_, entry)| {
                !entry.is_protected(now) && now.saturating_duration_since(entry.last_accessed) > ttl
            })
            .map(|(id, _)| id.clone())
            .collect();
        for id in &expired_keys {
            if let Some(removed_entry) = self.sessions.remove(id) {
                let freed = self.radix_cache.release_hot_snapshots_for_session(id);
                tracing::trace!(
                    session_id = %id,
                    freed_radix_bytes = freed,
                    "Released hot radix snapshots for expired session"
                );
                clear_scoped_ctx_checkpoints(self.registry_id, &removed_entry.scope, id);
                self.remove_hashes_from_prefix_index_no_publish(
                    id,
                    &removed_entry.indexed_prefix_hashes,
                );
                self.lru_keys.retain(|k| k != id);
                self.cleanup_session_spills(&removed_entry);
            }
        }
        expired_keys.len()
    }

    /// Evict all sessions whose inactivity exceeds `session_idle_ttl`.
    pub fn evict_expired(&mut self, now: Instant) -> usize {
        let evicted = self.evict_expired_no_publish(now);
        if evicted > 0 {
            self.publish_index_snapshot();
        }
        evicted
    }

    pub(super) fn cleanup_session_spills(&self, entry: &SessionEntry) {
        if let TieredSessionState::Cold { ref spill_path, .. } = entry.tiered_state
            && let Err(err) = self.spill_store.remove(spill_path)
        {
            tracing::debug!(error = %err, "Spill file cleanup fail");
        }
        for anchor in &entry.anchors {
            if let TieredSessionState::Cold { ref spill_path, .. } = anchor.tiered_state
                && let Err(err) = self.spill_store.remove(spill_path)
            {
                tracing::debug!(error = %err, "Anchor spill file cleanup fail");
            }
        }
    }

    pub(super) fn evict_lru_no_publish(&mut self) -> Option<SessionId> {
        let now = Instant::now();
        let mut skipped = Vec::new();
        let mut evicted = None;
        while let Some(candidate) = self.lru_keys.pop_front() {
            if self
                .sessions
                .get(&candidate)
                .is_some_and(|entry| entry.is_protected(now))
            {
                skipped.push(candidate);
                continue;
            }
            if let Some(removed_entry) = self.sessions.remove(&candidate) {
                let freed = self
                    .radix_cache
                    .release_hot_snapshots_for_session(&candidate);
                tracing::trace!(
                    session_id = %candidate,
                    freed_radix_bytes = freed,
                    "Released hot radix snapshots on LRU eviction"
                );
                clear_scoped_ctx_checkpoints(self.registry_id, &removed_entry.scope, &candidate);
                self.remove_hashes_from_prefix_index_no_publish(
                    &candidate,
                    &removed_entry.indexed_prefix_hashes,
                );
                self.cleanup_session_spills(&removed_entry);
                evicted = Some(candidate);
                break;
            }
        }
        for id in skipped.into_iter().rev() {
            self.lru_keys.push_front(id);
        }
        evicted
    }

    /// Evict the least recently used session.
    pub fn evict_lru(&mut self) -> Option<SessionId> {
        let evicted = self.evict_lru_no_publish();
        if evicted.is_some() {
            self.publish_index_snapshot();
        }
        evicted
    }

    /// Explicitly remove and deallocate a specific session.
    pub fn evict(&mut self, id: &SessionId) -> bool {
        if let Some(removed_entry) = self.sessions.remove(id) {
            let freed = self.radix_cache.release_hot_snapshots_for_session(id);
            tracing::trace!(
                session_id = %id,
                freed_radix_bytes = freed,
                "Released hot radix snapshots on explicit eviction"
            );
            clear_scoped_ctx_checkpoints(self.registry_id, &removed_entry.scope, id);
            self.remove_hashes_from_prefix_index_no_publish(
                id,
                &removed_entry.indexed_prefix_hashes,
            );
            self.lru_keys.retain(|k| k != id);
            self.cleanup_session_spills(&removed_entry);
            self.publish_index_snapshot();
            true
        } else {
            false
        }
    }

    /// Clean up any Cold disk spill file associated with an evicted [`AnchorSnapshot`] (`L85.B.1`).
    pub fn handle_anchor_eviction(&self, removed: &AnchorSnapshot) {
        if let TieredSessionState::Cold { ref spill_path, .. } = removed.tiered_state
            && let Err(err) = self.spill_store.remove(spill_path)
        {
            tracing::debug!(error = %err, "Failed to remove evicted anchor spill file");
        }
    }

    /// Yield a parent session when child subagents are spawned (`L83.B.5`).
    pub fn yield_parent(&mut self, parent_id: &SessionId) {
        if let Some(entry) = self.sessions.get_mut(parent_id) {
            entry.yield_to_child();
        } else {
            for (sid, entry) in &mut self.sessions {
                if session_id_matches_prefix_boundary(sid.as_str(), parent_id.as_str()) {
                    entry.yield_to_child();
                    break;
                }
            }
        }
    }

    /// Resume a parent session when child subagents complete, enforcing `max_hot_sessions` (`L83.B.5`, `L180.F`).
    pub fn resume_parent(&mut self, parent_id: &SessionId) {
        let target_id = if self.sessions.contains_key(parent_id) {
            Some(parent_id.clone())
        } else {
            self.sessions
                .keys()
                .find(|sid| session_id_matches_prefix_boundary(sid.as_str(), parent_id.as_str()))
                .cloned()
        };
        let Some(resolved_id) = target_id else {
            return;
        };
        let will_become_hot = self.sessions.get(&resolved_id).is_some_and(|entry| {
            !entry.is_hot()
                && entry.active_child_yields <= 1
                && matches!(entry.tiered_state, TieredSessionState::Hot { .. })
        });
        if will_become_hot {
            self.make_room_for_hot_promotion(Some(&resolved_id));
        }
        if let Some(entry) = self.sessions.get_mut(&resolved_id) {
            entry.resume_from_child();
        }
    }

    fn retain_or_seed_sharded_fork_blocks(
        &self,
        parent_key: &SessionId,
        child_id: &SessionId,
        parent_scope: &PrincipalScope,
        fp: ConfigFingerprint,
        tokens: &[u32],
    ) {
        let adapter_digest = fp.adapter_digest();
        let expected_blocks = match tokens.len().checked_div(RADIX_BLOCK_TOKENS).as_ref() {
            Some(&val) => val,
            None => 0,
        };
        let expected_tokens = expected_blocks.saturating_mul(RADIX_BLOCK_TOKENS);
        match self.lookup_sharded_prefix_match_scoped(parent_scope, fp, tokens) {
            Ok(decision) => {
                let matched = decision.reused_tokens().map_or(0, |r| r.get() as usize);
                if matched < expected_tokens
                    && let Err(err) = self.sharded_radix_cache.insert_chained_blocks_from(
                        parent_scope,
                        adapter_digest,
                        tokens,
                        0,
                        0,
                    )
                {
                    tracing::debug!(error = %err, "Failed to seed sharded blocks during fork");
                }
                let retained_blocks = self.sharded_radix_cache.retain_prefix_blocks_scoped(
                    parent_scope,
                    adapter_digest,
                    tokens,
                );
                tracing::debug!(
                    parent_id = %parent_key,
                    child_id = %child_id,
                    matched_tokens = matched,
                    retained_blocks,
                    "Retained scoped ShardedRadixKvCache blocks during session prefix fork"
                );
            }
            Err(err) => {
                tracing::debug!(error = %err, "ShardedRadixKvCache lookup failed during fork");
            }
        }
    }

    /// Fork a parent session prefix to a child subagent session via zero-copy `CoW` (`1x` KDA clone, `L83.B.5`, `L180.F`).
    pub fn fork_session_prefix(&mut self, parent_id: &SessionId, child_id: &SessionId) -> bool {
        let parent_key = if self.sessions.contains_key(parent_id) {
            Some(parent_id.clone())
        } else {
            self.sessions
                .keys()
                .find(|k| session_id_matches_prefix_boundary(k.as_str(), parent_id.as_str()))
                .cloned()
        };
        let Some(parent_key) = parent_key else {
            return false;
        };

        let (parent_scope, tokens, fp, parent_sharded_meta) = {
            let Some(parent) = self.sessions.get(&parent_key) else {
                return false;
            };
            (
                parent.scope.clone(),
                parent.token_history().to_vec(),
                parent.config_fingerprint,
                (
                    parent.sharded_indexed_blocks,
                    parent.sharded_last_digest,
                    parent.sharded_prefix_hash,
                ),
            )
        };

        self.retain_or_seed_sharded_fork_blocks(&parent_key, child_id, &parent_scope, fp, &tokens);

        let adapter_digest = fp.adapter_digest();
        let forked_pair = if let Some((child_state, child_logits, _lease, _metrics)) = self
            .radix_cache
            .fork_snapshot_cow_scoped(&parent_scope, &tokens, adapter_digest)
        {
            Some((child_state, child_logits))
        } else {
            let fallback = self.sessions.get(&parent_key).and_then(|parent| {
                match parent.tiered_state.fork_snapshot_with_metrics(&self.spill_store) {
                    Ok(Some((st, lg, _metrics))) => Some((st, lg)),
                    Ok(None) => None,
                    Err(err) => {
                        tracing::warn!(parent_id = %parent_key, error = %err, "Failed to fork parent session prefix");
                        None
                    }
                }
            });
            if let Some((ref st, ref lg)) = fallback {
                let is_hot = self
                    .sessions
                    .get(&parent_key)
                    .is_some_and(SessionEntry::is_hot);
                if is_hot {
                    self.register_radix_entry_scoped(
                        &parent_key,
                        &parent_scope,
                        &tokens,
                        fp,
                        st,
                        lg,
                    );
                }
            }
            fallback
        };

        let Some((child_state, child_logits)) = forked_pair else {
            return false;
        };

        self.make_room_for_hot_promotion(Some(child_id));
        let mut child_entry = SessionEntry::with_scope_and_fingerprint(
            child_id.clone(),
            parent_scope,
            fp,
            child_state,
            child_logits,
        );
        child_entry.sharded_indexed_blocks = parent_sharded_meta.0;
        child_entry.sharded_last_digest = parent_sharded_meta.1;
        child_entry.sharded_prefix_hash = parent_sharded_meta.2;
        child_entry.touch();
        self.sessions.insert(child_id.clone(), child_entry);
        self.touch_lru(child_id);
        self.prefix_cache_fork_hits = self.prefix_cache_fork_hits.saturating_add(1);
        true
    }
}
