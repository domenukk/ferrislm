//! Prefix index `ArcSwap` publication, bounded capacity maintenance, sharded block cursors, and
//! radix registration for [`SessionRegistry`].

use std::sync::{Arc, atomic::Ordering};

use flm_engine::SessionState;

use super::SessionRegistry;
use crate::{
    context_compaction::{SessionCompactionPlan, compact_session_by_chunks},
    error::RuntimeError,
    prefix_cache::{ConfigFingerprint, PrefixHash, PrefixMatchDecision, RADIX_BLOCK_TOKENS},
    session::{anchor::PrefixIndexEntry, entry::SessionEntry},
    tiered_state::TieredSessionState,
    types::{PrincipalScope, SessionId},
};

impl SessionRegistry {
    pub(in crate::session) fn publish_index_snapshot(&self) {
        self.index_snapshot.store(Arc::clone(&self.prefix_index));
        self.index_snapshot_publications
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Total number of `ArcSwap` prefix index snapshots published (`L174.C.2`).
    #[must_use]
    pub fn index_snapshot_publications(&self) -> u64 {
        self.index_snapshot_publications.load(Ordering::Relaxed)
    }

    pub(in crate::session) fn rebuild_index_snapshot(&self) {
        self.publish_index_snapshot();
    }

    pub(in crate::session) fn insert_into_prefix_index_no_publish(
        &mut self,
        id: SessionId,
        hash: PrefixHash,
        anchor_hash: Option<PrefixHash>,
    ) {
        if let Some(entry) = self.sessions.get_mut(&id)
            && !entry.indexed_prefix_hashes.contains(&hash)
        {
            entry.indexed_prefix_hashes.push(hash);
        }
        let entries = Arc::make_mut(&mut self.prefix_index)
            .entry(hash)
            .or_default();
        let candidate = PrefixIndexEntry {
            session_id: id,
            anchor_hash,
        };
        if !entries.contains(&candidate) {
            entries.push(candidate);
        }
        self.enforce_prefix_index_capacity();
    }

    fn enforce_prefix_index_capacity(&mut self) {
        if self.prefix_index.len() <= self.max_prefix_index_entries {
            return;
        }
        let sessions = &self.sessions;
        let max_entries = self.max_prefix_index_entries;
        let index_mut = Arc::make_mut(&mut self.prefix_index);
        for (hash, entries) in &mut *index_mut {
            entries.retain(|cand| {
                if let Some(sess) = sessions.get(&cand.session_id) {
                    match cand.anchor_hash {
                        None => sess.prefix_hash == *hash,
                        Some(a_hash) => sess.anchors.iter().any(|a| a.prefix_hash == a_hash),
                    }
                } else {
                    false
                }
            });
        }
        index_mut.retain(|_, entries| !entries.is_empty());

        if index_mut.len() > max_entries {
            let mut keys_to_remove = Vec::new();
            for (&hash, entries) in &*index_mut {
                let all_unleased = entries.iter().all(|cand| {
                    sessions
                        .get(&cand.session_id)
                        .is_none_or(|s| !s.is_leased())
                });
                if all_unleased {
                    keys_to_remove.push(hash);
                    if index_mut.len().saturating_sub(keys_to_remove.len()) <= max_entries {
                        break;
                    }
                }
            }
            for k in keys_to_remove {
                index_mut.remove(&k);
            }
        }
    }

    pub(super) fn remove_hashes_from_prefix_index_no_publish(
        &mut self,
        id: &SessionId,
        hashes: &[PrefixHash],
    ) {
        if hashes.is_empty() {
            return;
        }
        let index_mut = Arc::make_mut(&mut self.prefix_index);
        for hash in hashes {
            let remove_bucket = if let Some(entries) = index_mut.get_mut(hash) {
                entries.retain(|cand| cand.session_id != *id);
                entries.is_empty()
            } else {
                false
            };
            if remove_bucket {
                index_mut.remove(hash);
            }
        }
    }

    pub(in crate::session) fn remove_from_prefix_index_no_publish(&mut self, id: &SessionId) {
        if let Some(entry) = self.sessions.get_mut(id) {
            let hashes = std::mem::take(&mut entry.indexed_prefix_hashes);
            self.remove_hashes_from_prefix_index_no_publish(id, &hashes);
        } else {
            let index_mut = Arc::make_mut(&mut self.prefix_index);
            for entries in index_mut.values_mut() {
                entries.retain(|cand| cand.session_id != *id);
            }
            index_mut.retain(|_, entries| !entries.is_empty());
        }
    }

    pub(super) fn resolve_sharded_extension_cursor(
        &self,
        old_entry: &SessionEntry,
        new_scope: &PrincipalScope,
        new_fp: ConfigFingerprint,
        new_tokens: &[u32],
    ) -> (usize, u64, PrefixHash) {
        let fresh = (0, 0, PrefixHash::from_tokens(&[]));
        let old_blocks = old_entry.sharded_indexed_blocks;
        if old_blocks == 0
            || old_entry.scope != *new_scope
            || old_entry.config_fingerprint.adapter_digest() != new_fp.adapter_digest()
        {
            return fresh;
        }
        let old_token_end = old_blocks.saturating_mul(RADIX_BLOCK_TOKENS);
        if new_tokens.len() < old_token_end {
            return fresh;
        }
        let prefix_matches = if old_entry.token_history().len() >= old_token_end {
            new_tokens.get(..old_token_end) == old_entry.token_history().get(..old_token_end)
        } else {
            new_tokens
                .get(..old_token_end)
                .is_some_and(|s| PrefixHash::from_tokens(s) == old_entry.sharded_prefix_hash)
        };
        if !prefix_matches {
            return fresh;
        }
        let Some(first_slice) = new_tokens.get(..RADIX_BLOCK_TOKENS) else {
            return fresh;
        };
        let Ok(first_block) = <&[u32; RADIX_BLOCK_TOKENS]>::try_from(first_slice) else {
            return fresh;
        };
        let last_offset = old_blocks
            .saturating_sub(1)
            .saturating_mul(RADIX_BLOCK_TOKENS);
        if !self.sharded_radix_cache.has_chained_block_scoped(
            new_scope,
            new_fp.adapter_digest(),
            first_block,
            old_entry.sharded_last_digest,
            last_offset,
        ) {
            return fresh;
        }
        (
            old_blocks,
            old_entry.sharded_last_digest,
            old_entry.sharded_prefix_hash,
        )
    }

    pub(super) fn register_sharded_blocks_incremental(
        &self,
        entry: &mut SessionEntry,
        cursor: (usize, u64, PrefixHash),
    ) {
        let (start_block_idx, initial_digest, base_hash) = cursor;
        let tokens = entry.token_history();
        let adapter_digest = entry.config_fingerprint.adapter_digest();
        match self.sharded_radix_cache.insert_chained_blocks_from(
            &entry.scope,
            adapter_digest,
            tokens,
            start_block_idx,
            initial_digest,
        ) {
            Ok((total_blocks, last_digest)) => {
                let start_offset = start_block_idx.saturating_mul(RADIX_BLOCK_TOKENS);
                let end_offset = total_blocks.saturating_mul(RADIX_BLOCK_TOKENS);
                let block_hash = if total_blocks == 0 {
                    PrefixHash::default()
                } else if let Some(delta) = tokens.get(start_offset..end_offset) {
                    base_hash.extend_tokens(delta)
                } else {
                    PrefixHash::default()
                };
                entry.sharded_indexed_blocks = total_blocks;
                entry.sharded_last_digest = last_digest;
                entry.sharded_prefix_hash = block_hash;
            }
            Err(err) => {
                tracing::debug!(error = %err, "Failed to insert chained blocks into ShardedRadixKvCache");
            }
        }
    }

    pub(super) fn register_entry_radix_and_collect_hashes(
        &mut self,
        id: &SessionId,
        fingerprint: ConfigFingerprint,
        entry: &SessionEntry,
    ) -> Vec<(PrefixHash, Option<PrefixHash>)> {
        let mut to_index = Vec::with_capacity(1 + entry.anchors.len());
        if !entry.token_history().is_empty() {
            if let Some((st, logits)) = entry.hot_state() {
                let has_device = st.gpu_state.is_some() || st.model_state.has_device_allocation();
                if !has_device {
                    self.register_radix_entry_scoped(
                        id,
                        &entry.scope,
                        entry.token_history(),
                        fingerprint,
                        st,
                        logits,
                    );
                }
            }
            to_index.push((entry.prefix_hash, None));
        }
        for anchor in &entry.anchors {
            if !anchor.token_history.is_empty() {
                if let Some((st, logits)) = anchor.tiered_state.hot_state() {
                    self.register_radix_entry_scoped(
                        id,
                        &entry.scope,
                        &anchor.token_history,
                        fingerprint,
                        st,
                        logits,
                    );
                }
                to_index.push((anchor.prefix_hash, Some(anchor.prefix_hash)));
            }
        }
        to_index
    }

    pub(in crate::session) fn register_radix_entry_scoped(
        &mut self,
        session_id: &SessionId,
        scope: &PrincipalScope,
        tokens: &[u32],
        fp: ConfigFingerprint,
        st: &SessionState,
        logits: &[f32],
    ) {
        let Ok(snap) = st.try_fork_cow().inspect_err(|err| {
            tracing::warn!(session_id = %session_id, error = %err, "Skipping RadixKvCache registration on GPU sync error");
        }) else {
            return;
        };
        let adapter_digest = fp.adapter_digest();
        let (radix_hash, radix_lease) = self.radix_cache.insert_snapshot_for_session_scoped(
            session_id.clone(),
            scope,
            tokens,
            adapter_digest,
            snap,
            logits.to_vec(),
        );
        tracing::trace!(
            ?radix_hash,
            reused_blocks = radix_lease.reused_blocks,
            "Registered prefix snapshot in RadixKvCache"
        );
    }

    /// Look up a tenant- and adapter-scoped prefix match in [`crate::prefix_cache::ShardedRadixKvCache`] (`L174.C.2`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if shard lookup fails.
    pub fn lookup_sharded_prefix_match_scoped(
        &self,
        scope: &PrincipalScope,
        fingerprint: ConfigFingerprint,
        prompt_tokens: &[u32],
    ) -> flm_common::Result<PrefixMatchDecision> {
        self.sharded_radix_cache.lookup_match_scoped(
            scope,
            fingerprint.adapter_digest(),
            prompt_tokens,
        )
    }

    /// Look up a prefix match in the lock-free read-sharded radix cache (`L152.D.1`, `L174.C.2`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if shard lookup fails.
    pub fn lookup_sharded_prefix_match(
        &self,
        session_id: &SessionId,
        prompt_tokens: &[u32],
    ) -> flm_common::Result<PrefixMatchDecision> {
        if let Some(entry) = self.sessions.get(session_id) {
            self.lookup_sharded_prefix_match_scoped(
                &entry.scope,
                entry.config_fingerprint,
                prompt_tokens,
            )
        } else {
            self.sharded_radix_cache
                .lookup_match(session_id.as_str(), prompt_tokens)
        }
    }
    /// Compact a hot session's KV cache by chunks using in-place RoPE delta rotation (`L152.D.2`).
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if the session is not found, not in the `Hot` tier, or if context shifting fails.
    pub fn compact_overflowing_session_by_chunks(
        &mut self,
        id: &SessionId,
        model: &flm_model::Model,
        device: Option<&dyn gpu_compute::ComputeDevice>,
        plan: &SessionCompactionPlan,
    ) -> Result<flm_engine::context_shift::ContextShiftReport, RuntimeError> {
        let entry = self.sessions.get_mut(id).ok_or_else(|| {
            RuntimeError::Session(format!("session '{id}' not found for chunk compaction"))
        })?;
        let TieredSessionState::Hot { ref mut state, .. } = entry.tiered_state else {
            return Err(RuntimeError::Session(format!(
                "session '{id}' is not in Hot tier for chunk compaction"
            )));
        };
        let report = compact_session_by_chunks(state, model, device, plan)?;
        entry.prefix_hash = PrefixHash::from_tokens(&state.token_history);
        entry.sharded_indexed_blocks = 0;
        entry.sharded_last_digest = 0;
        entry.sharded_prefix_hash = PrefixHash::default();
        entry.recompute_estimated_memory();
        Ok(report)
    }
}
