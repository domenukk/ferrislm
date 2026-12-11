//! Prefix matching, `RadixKvCache` integration, and tiered memory reclamation for [`SessionRegistry`].

use flm_agent::TokenCount;
use flm_engine::SessionState;

use super::{anchor::PrefixIndexEntry, entry::SessionEntry, registry::SessionRegistry};
use crate::{
    prefix_cache::{
        ConfigFingerprint, PrefixHash, PrefixMatchDecision, PrefixMatchOutcome,
        classify_prefix_match, classify_prefix_match_for_spec, common_prefix_length,
        compute_rolling_prefix_hashes, select_deepest_anchor_binary_search,
        supports_truncatable_prefix_recovery, truncate_pure_attention_session_to_prefix,
    },
    tiered_state::TieredSessionState,
    types::{PrincipalScope, SessionId},
};

const TRACE_RELEASED_HOT_RADIX_ON_PINNED_TAKE: &str = "Released hot radix snapshots on pinned take";

impl SessionRegistry {
    /// Search the prefix cache index for a matching prefix satisfying scoping and recurrence invariants (`docs/design/serve.md` §16.4.7, §16.7, `L80.E.2`, `L153.B.4`).
    #[must_use]
    pub fn find_prefix_match(
        &mut self,
        scope: &PrincipalScope,
        fingerprint: ConfigFingerprint,
        prompt_tokens: &[u32],
        min_reused: TokenCount,
    ) -> PrefixMatchOutcome {
        if prompt_tokens.is_empty() {
            return PrefixMatchOutcome::miss();
        }

        let min_reused_len = min_reused.get() as usize;
        let index = self.index_snapshot.load_full();
        if !self.sessions.is_empty() && !index.is_empty() {
            let rolling_hashes = compute_rolling_prefix_hashes(prompt_tokens);

            for (idx, hash) in rolling_hashes.iter().enumerate().rev() {
                let prefix_len = idx + 1;
                if prefix_len < min_reused_len {
                    break;
                }

                if let Some(candidates) = index.get(hash) {
                    for candidate in candidates {
                        if let Some(outcome) = self.check_candidate_match(
                            candidate,
                            scope,
                            fingerprint,
                            prompt_tokens,
                            prefix_len,
                        ) {
                            return outcome;
                        }
                    }
                }
            }
        }

        let adapter_digest = fingerprint.adapter_digest();
        // Cross-tenant isolation: RadixKvCache prefix fork is strictly scoped by PrincipalScope.
        if matches!(
            scope,
            PrincipalScope::Loopback | PrincipalScope::Tenant(_) | PrincipalScope::ApiKey(_)
        ) {
            let linear = self.radix_cache.lookup_longest_prefix_linear_scoped(
                scope,
                prompt_tokens,
                adapter_digest,
                min_reused_len,
            );
            if let Some((forked_state, forked_logits, radix_lease, _metrics)) = linear.forked
                && let Ok(reused) = u32::try_from(linear.matched_len)
            {
                tracing::trace!(
                    reused_blocks = radix_lease.reused_blocks,
                    hash_probes = linear.hash_probes,
                    fork_calls = linear.fork_snapshot_calls,
                    "Forked shared prefix snapshot from RadixKvCache via linear lookup"
                );
                return PrefixMatchOutcome {
                    session_id: None,
                    decision: PrefixMatchDecision::Extension {
                        reused: TokenCount::new(reused),
                    },
                    state: Some((forked_state, forked_logits)),
                    is_anchor: true,
                    device_slot: None,
                };
            }
        }

        PrefixMatchOutcome::miss()
    }

    /// Search the prefix cache for a matching prefix aware of `spec` recurrence capabilities (`L153.B.3`).
    ///
    /// When `supports_truncatable_prefix_recovery(spec)` is `true` and no exact extension hits,
    /// selects the registered session in `scope` + `fingerprint` with the longest common prefix
    /// (`>= min_reused`), truncates its KV cache in place to `common_prefix_length` without
    /// evicting the session, and returns `PrefixMatchDecision::Truncatable { common }`.
    #[must_use]
    pub fn find_prefix_match_for_spec(
        &mut self,
        spec: &flm_common::ModelSpec,
        scope: &PrincipalScope,
        fingerprint: ConfigFingerprint,
        prompt_tokens: &[u32],
        min_reused: TokenCount,
    ) -> PrefixMatchOutcome {
        let exact = self.find_prefix_match(scope, fingerprint, prompt_tokens, min_reused);
        if exact.decision.is_extension() {
            return exact;
        }
        if !supports_truncatable_prefix_recovery(spec) {
            return exact;
        }
        let min_reused_len = min_reused.get() as usize;
        let mut best_match: Option<(SessionId, usize)> = None;
        for (sid, entry) in &self.sessions {
            if entry.scope != *scope || entry.config_fingerprint != fingerprint {
                continue;
            }
            if let PrefixMatchDecision::Truncatable { common } =
                classify_prefix_match_for_spec(spec, entry.token_history(), prompt_tokens)
                && common >= min_reused_len
                && best_match.as_ref().is_none_or(|(_, best)| common > *best)
            {
                best_match = Some((sid.clone(), common));
            }
        }
        let Some((best_id, common)) = best_match else {
            return exact;
        };
        let forked_pair = {
            let Some(entry) = self.sessions.get_mut(&best_id) else {
                return exact;
            };
            let pair = match entry.tiered_state.fork_snapshot(&self.spill_store) {
                Ok(Some(pair)) => pair,
                Ok(None) => return exact,
                Err(err) => {
                    tracing::warn!(error = %err, session_id = %best_id, "Failed to fork session for truncatable prefix");
                    return exact;
                }
            };
            entry.touch();
            pair
        };
        let (mut forked_state, logits) = forked_pair;
        if truncate_pure_attention_session_to_prefix(spec, &mut forked_state, common) {
            return PrefixMatchOutcome {
                session_id: Some(best_id),
                decision: PrefixMatchDecision::Truncatable { common },
                state: Some((forked_state, logits)),
                is_anchor: false,
                device_slot: None,
            };
        }
        exact
    }

    /// Truncate a registered pure-attention session's KV cache to `common_prefix_length` via a
    /// copy-on-write fork without mutating shared `Arc` KV pages in place or evicting the session,
    /// returning an isolated `(SessionState, Vec<f32>)` snapshot (`L153.B.3`).
    pub fn truncate_pure_attention_session_to_prefix(
        &mut self,
        spec: &flm_common::ModelSpec,
        session_id: &SessionId,
        common_prefix_length: usize,
    ) -> Option<(SessionState, Vec<f32>)> {
        self.truncate_pure_attention_session_to_prefix_with_metrics(
            spec,
            session_id,
            common_prefix_length,
        )
        .map(|(state, logits, _metrics)| (state, logits))
    }

    fn truncate_pure_attention_session_to_prefix_with_metrics(
        &mut self,
        spec: &flm_common::ModelSpec,
        session_id: &SessionId,
        common_prefix_length: usize,
    ) -> Option<(SessionState, Vec<f32>, crate::tiered_state::ForkCowMetrics)> {
        if !supports_truncatable_prefix_recovery(spec) {
            return None;
        }
        let (mut forked_state, forked_logits) = {
            let entry = self.sessions.get(session_id)?;
            match entry.tiered_state.fork_snapshot(&self.spill_store) {
                Ok(Some(pair)) => pair,
                Ok(None) => return None,
                Err(err) => {
                    tracing::warn!(error = %err, session_id = %session_id, "Failed to fork session for truncatable prefix");
                    return None;
                }
            }
        };
        if !truncate_pure_attention_session_to_prefix(spec, &mut forked_state, common_prefix_length)
        {
            return None;
        }
        let caller_state = match forked_state.try_fork_cow() {
            Ok(s) => s,
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    session_id = %session_id,
                    "Failed to fork truncated pure-attention session; skipping prefix match"
                );
                return None;
            }
        };
        let metrics = crate::tiered_state::ForkCowMetrics::from_session_state_fork(
            &forked_state,
            &caller_state,
        );
        let caller_logits = forked_logits.clone();
        let updated_hash = PrefixHash::from_tokens(&forked_state.token_history);
        let has_tokens = !forked_state.token_history.is_empty();
        if !self
            .sessions
            .get(session_id)
            .is_some_and(SessionEntry::is_hot)
        {
            self.make_room_for_hot_promotion(Some(session_id));
        }
        let retained_anchor_hashes: Vec<PrefixHash>;
        {
            let entry = self.sessions.get_mut(session_id)?;
            let mut next_tiered = TieredSessionState::new_hot(forked_state, forked_logits);
            match &mut entry.tiered_state {
                TieredSessionState::Hot { radix_binding, .. } => {
                    if let Some((bound_id, radix_arc)) = radix_binding.take() {
                        next_tiered = next_tiered.with_radix_cache(bound_id, radix_arc);
                    }
                }
                TieredSessionState::Cold { spill_path, .. } => {
                    if let Err(err) = self.spill_store.remove(spill_path) {
                        tracing::debug!(error = %err, session_id = %session_id, "Failed to remove prior cold spill after CoW prefix truncation");
                    }
                }
                TieredSessionState::Warm { .. } | TieredSessionState::Evicted { .. } => {}
            }
            entry.tiered_state = next_tiered;
            entry.prefix_hash = updated_hash;
            entry
                .anchors
                .retain(|a| a.token_len() <= common_prefix_length);
            entry.estimated_memory_bytes = entry.tiered_state.estimated_memory_bytes();
            retained_anchor_hashes = entry.anchors.iter().map(|a| a.prefix_hash).collect();
            entry.touch();
        }
        self.remove_from_prefix_index_no_publish(session_id);
        if has_tokens {
            self.insert_into_prefix_index_no_publish(session_id.clone(), updated_hash, None);
        }
        for a_hash in retained_anchor_hashes {
            self.insert_into_prefix_index_no_publish(session_id.clone(), a_hash, Some(a_hash));
        }
        self.rebuild_index_snapshot();
        Some((caller_state, caller_logits, metrics))
    }

    fn check_candidate_match(
        &mut self,
        candidate: &PrefixIndexEntry,
        scope: &PrincipalScope,
        fingerprint: ConfigFingerprint,
        prompt_tokens: &[u32],
        prefix_len: usize,
    ) -> Option<PrefixMatchOutcome> {
        let (decision, reused, matched_tokens) = {
            let entry = self.sessions.get(&candidate.session_id)?;
            if entry.scope != *scope || entry.config_fingerprint != fingerprint {
                return None;
            }
            let history = match candidate.anchor_hash {
                None => entry.token_history(),
                Some(target_hash) => {
                    let anchor = entry
                        .anchors
                        .iter()
                        .find(|a| a.prefix_hash == target_hash)?;
                    &anchor.token_history[..]
                }
            };
            let decision = classify_prefix_match(history, prompt_tokens);
            let reused = decision.reused_tokens()?.get() as usize;
            if reused < prefix_len {
                return None;
            }
            (decision, reused, history.to_vec())
        };

        let adapter_digest = fingerprint.adapter_digest();
        let (state, last_logits) = if let Some((
            forked_state,
            forked_logits,
            radix_lease,
            _metrics,
        )) =
            self.radix_cache
                .fork_snapshot_cow_scoped(scope, &matched_tokens, adapter_digest)
        {
            tracing::trace!(session_id = %candidate.session_id, reused, reused_blocks = radix_lease.reused_blocks, "Forked candidate via RadixKvCache");
            (forked_state, forked_logits)
        } else {
            let entry = self.sessions.get(&candidate.session_id)?;
            let tiered_target = match candidate.anchor_hash {
                None => &entry.tiered_state,
                Some(target_hash) => {
                    &entry
                        .anchors
                        .iter()
                        .find(|a| a.prefix_hash == target_hash)?
                        .tiered_state
                }
            };
            match tiered_target.fork_snapshot(&self.spill_store) {
                Ok(Some(pair)) => pair,
                Ok(None) if candidate.anchor_hash.is_some() => {
                    let scoped_spill_id = crate::checkpoint::fp_scoped_spill_session_id(
                        &candidate.session_id,
                        fingerprint,
                    );
                    match self.spill_store.load_anchor(&scoped_spill_id) {
                        Ok(Some(payload)) if payload.token_history == matched_tokens => {
                            let (restored_state, restored_logits) = payload.into_session_state();
                            if crate::checkpoint::has_non_uniform_finite_logits(&restored_logits) {
                                (restored_state, restored_logits)
                            } else {
                                return None;
                            }
                        }
                        Ok(Some(_) | None) => return None,
                        Err(err) => {
                            tracing::warn!(
                                error = %err,
                                session_id = %candidate.session_id,
                                "Failed to load persisted pregen anchor for candidate session"
                            );
                            return None;
                        }
                    }
                }
                Ok(None) => return None,
                Err(err) => {
                    tracing::warn!(error = %err, session_id = %candidate.session_id, "Failed to load candidate session state");
                    return None;
                }
            }
        };

        Some(PrefixMatchOutcome {
            session_id: Some(candidate.session_id.clone()),
            decision,
            state: Some((state, last_logits)),
            is_anchor: candidate.anchor_hash.is_some(),
            device_slot: None,
        })
    }

    fn check_entry_anchors_match_with_metrics(
        &self,
        pinned_id: &SessionId,
        entry: &SessionEntry,
        prompt_tokens: &[u32],
        min_reused: TokenCount,
    ) -> Option<(PrefixMatchOutcome, crate::tiered_state::ForkCowMetrics)> {
        let min_reused_len = min_reused.get() as usize;
        let max_offset = common_prefix_length(entry.token_history(), prompt_tokens);
        if entry.anchors.windows(2).all(|w| {
            w.first()
                .zip(w.get(1))
                .is_some_and(|(a, b)| a.token_history.len() <= b.token_history.len())
        }) && let Some(a_idx) =
            select_deepest_anchor_binary_search(&entry.anchors, max_offset, min_reused_len, |a| {
                a.token_history.len()
            })
            && let Some(anchor) = entry.anchors.get(a_idx)
        {
            let anchor_decision = classify_prefix_match(&anchor.token_history, prompt_tokens);
            if let PrefixMatchDecision::Extension { reused } = anchor_decision
                && reused >= min_reused
                && let Ok(Some((state, last_logits, metrics))) = anchor
                    .tiered_state
                    .fork_snapshot_with_metrics(&self.spill_store)
            {
                return Some((
                    PrefixMatchOutcome {
                        session_id: Some(pinned_id.clone()),
                        decision: anchor_decision,
                        state: Some((state, last_logits)),
                        is_anchor: true,
                        device_slot: anchor.device_slot,
                    },
                    metrics,
                ));
            }
        }
        for (a_idx, anchor) in entry.anchors.iter().enumerate().rev() {
            let anchor_decision = classify_prefix_match(&anchor.token_history, prompt_tokens);
            if let PrefixMatchDecision::Extension { reused } = anchor_decision
                && reused >= min_reused
            {
                match anchor
                    .tiered_state
                    .fork_snapshot_with_metrics(&self.spill_store)
                {
                    Ok(Some((state, last_logits, metrics))) => {
                        return Some((
                            PrefixMatchOutcome {
                                session_id: Some(pinned_id.clone()),
                                decision: anchor_decision,
                                state: Some((state, last_logits)),
                                is_anchor: true,
                                device_slot: anchor.device_slot,
                            },
                            metrics,
                        ));
                    }
                    Ok(None) => {}
                    Err(err) => {
                        tracing::warn!(error = %err, session_id = %pinned_id, a_idx, "Failed to load anchor state");
                    }
                }
            }
        }
        None
    }

    /// Check a pinned session for prefix match, taking ownership via `take_hot_state` (`0` clones) when single-owner (`ref_count == 1`) (`L83.B.2`).
    pub fn check_pinned_session_match_take(
        &mut self,
        pinned_id: &SessionId,
        scope: &PrincipalScope,
        fingerprint: ConfigFingerprint,
        prompt_tokens: &[u32],
        min_reused: TokenCount,
    ) -> (PrefixMatchOutcome, crate::tiered_state::ForkCowMetrics) {
        if let Some(entry) = self.sessions.get_mut(pinned_id)
            && entry.scope == *scope
            && entry.config_fingerprint == fingerprint
        {
            let head_decision = classify_prefix_match(entry.token_history(), prompt_tokens);
            if let PrefixMatchDecision::Extension { reused } = head_decision
                && reused >= min_reused
                && let Ok(Some((state, last_logits, metrics))) = entry
                    .tiered_state
                    .take_hot_state_with_metrics(&self.spill_store)
            {
                let freed = self
                    .radix_cache
                    .release_hot_snapshots_for_session(pinned_id);
                tracing::trace!(
                    session_id = %pinned_id,
                    freed_radix_bytes = freed,
                    "{TRACE_RELEASED_HOT_RADIX_ON_PINNED_TAKE}"
                );
                return (
                    PrefixMatchOutcome {
                        session_id: Some(pinned_id.clone()),
                        decision: head_decision,
                        state: Some((state, last_logits)),
                        is_anchor: false,
                        device_slot: None,
                    },
                    metrics,
                );
            }

            let min_reused_len = min_reused.get() as usize;
            let max_offset = common_prefix_length(entry.token_history(), prompt_tokens);
            let has_live_gpu = entry
                .hot_state()
                .is_some_and(|(s, _)| s.gpu_state.is_some());
            if has_live_gpu
                && entry.anchors.windows(2).all(|w| {
                    w.first()
                        .zip(w.get(1))
                        .is_some_and(|(a, b)| a.token_history.len() <= b.token_history.len())
                })
                && let Some(a_idx) = select_deepest_anchor_binary_search(
                    &entry.anchors,
                    max_offset,
                    min_reused_len,
                    |a| a.token_history.len(),
                )
                && let Some(anchor) = entry.anchors.get(a_idx)
                && let Some(slot_idx) = anchor.device_slot
            {
                let anchor_decision = classify_prefix_match(&anchor.token_history, prompt_tokens);
                if let PrefixMatchDecision::Extension { reused } = anchor_decision
                    && reused >= min_reused
                    && let Ok(Some((state, last_logits, metrics))) = entry
                        .tiered_state
                        .take_hot_state_with_metrics(&self.spill_store)
                {
                    return (
                        PrefixMatchOutcome {
                            session_id: Some(pinned_id.clone()),
                            decision: anchor_decision,
                            state: Some((state, last_logits)),
                            is_anchor: true,
                            device_slot: Some(slot_idx),
                        },
                        metrics,
                    );
                }
            }

            if has_live_gpu {
                for anchor in entry.anchors.iter().rev() {
                    if let Some(slot_idx) = anchor.device_slot {
                        let anchor_decision =
                            classify_prefix_match(&anchor.token_history, prompt_tokens);
                        if let PrefixMatchDecision::Extension { reused } = anchor_decision
                            && reused >= min_reused
                            && let Ok(Some((state, last_logits, metrics))) = entry
                                .tiered_state
                                .take_hot_state_with_metrics(&self.spill_store)
                        {
                            return (
                                PrefixMatchOutcome {
                                    session_id: Some(pinned_id.clone()),
                                    decision: anchor_decision,
                                    state: Some((state, last_logits)),
                                    is_anchor: true,
                                    device_slot: Some(slot_idx),
                                },
                                metrics,
                            );
                        }
                    }
                }
            }
        }
        self.check_pinned_session_match_with_metrics(
            pinned_id,
            scope,
            fingerprint,
            prompt_tokens,
            min_reused,
        )
    }

    /// Check a pinned session for prefix match aware of `spec` recurrence capabilities, taking ownership
    /// when single-owner (`L153.B.3`, `L180.F`).
    pub fn check_pinned_session_match_take_for_spec(
        &mut self,
        spec: &flm_common::ModelSpec,
        pinned_id: &SessionId,
        scope: &PrincipalScope,
        fingerprint: ConfigFingerprint,
        prompt_tokens: &[u32],
        min_reused: TokenCount,
    ) -> (PrefixMatchOutcome, crate::tiered_state::ForkCowMetrics) {
        if supports_truncatable_prefix_recovery(spec) {
            let min_reused_len = min_reused.get() as usize;
            let head_truncatable_common = self.sessions.get(pinned_id).and_then(|entry| {
                if entry.scope != *scope || entry.config_fingerprint != fingerprint {
                    return None;
                }
                let best_anchor_reused = entry.anchors.iter().fold(0_usize, |acc, anchor| {
                    match classify_prefix_match(&anchor.token_history, prompt_tokens) {
                        PrefixMatchDecision::Extension { reused } if reused >= min_reused => {
                            acc.max(reused.get() as usize)
                        }
                        _ => acc,
                    }
                });
                match classify_prefix_match_for_spec(spec, entry.token_history(), prompt_tokens) {
                    PrefixMatchDecision::Truncatable { common }
                        if common >= min_reused_len && common >= best_anchor_reused =>
                    {
                        Some(common)
                    }
                    _ => None,
                }
            });
            if let Some(common) = head_truncatable_common
                && let Some(entry) = self.sessions.get_mut(pinned_id)
            {
                let truncated_in_place = match entry.tiered_state {
                    TieredSessionState::Hot { ref mut state, .. } => {
                        truncate_pure_attention_session_to_prefix(spec, state, common)
                    }
                    _ => false,
                };
                if truncated_in_place
                    && let Ok(Some((state, last_logits, metrics))) = entry
                        .tiered_state
                        .take_hot_state_with_metrics(&self.spill_store)
                {
                    entry.anchors.retain(|a| a.token_len() <= common);
                    let freed = self
                        .radix_cache
                        .release_hot_snapshots_for_session(pinned_id);
                    tracing::trace!(
                        session_id = %pinned_id,
                        freed_radix_bytes = freed,
                        "{TRACE_RELEASED_HOT_RADIX_ON_PINNED_TAKE}"
                    );
                    return (
                        PrefixMatchOutcome {
                            session_id: Some(pinned_id.clone()),
                            decision: PrefixMatchDecision::Truncatable { common },
                            state: Some((state, last_logits)),
                            is_anchor: false,
                            device_slot: None,
                        },
                        metrics,
                    );
                }
            }
        }
        let (outcome, metrics) = self.check_pinned_session_match_take(
            pinned_id,
            scope,
            fingerprint,
            prompt_tokens,
            min_reused,
        );
        if (outcome.decision.is_extension() && !outcome.is_anchor)
            || !supports_truncatable_prefix_recovery(spec)
        {
            return (outcome, metrics);
        }
        let (trunc_outcome, trunc_metrics) = self.check_pinned_session_match_for_spec_with_metrics(
            spec,
            pinned_id,
            scope,
            fingerprint,
            prompt_tokens,
            min_reused,
        );
        if matches!(
            trunc_outcome.decision,
            PrefixMatchDecision::Truncatable { .. }
        ) {
            return (trunc_outcome, trunc_metrics);
        }
        (outcome, metrics)
    }

    /// Check a pinned session for prefix match aware of `spec` recurrence capabilities (`L153.B.3`).
    pub fn check_pinned_session_match_for_spec(
        &mut self,
        spec: &flm_common::ModelSpec,
        pinned_id: &SessionId,
        scope: &PrincipalScope,
        fingerprint: ConfigFingerprint,
        prompt_tokens: &[u32],
        min_reused: TokenCount,
    ) -> PrefixMatchOutcome {
        self.check_pinned_session_match_for_spec_with_metrics(
            spec,
            pinned_id,
            scope,
            fingerprint,
            prompt_tokens,
            min_reused,
        )
        .0
    }

    fn check_pinned_session_match_for_spec_with_metrics(
        &mut self,
        spec: &flm_common::ModelSpec,
        pinned_id: &SessionId,
        scope: &PrincipalScope,
        fingerprint: ConfigFingerprint,
        prompt_tokens: &[u32],
        min_reused: TokenCount,
    ) -> (PrefixMatchOutcome, crate::tiered_state::ForkCowMetrics) {
        let (outcome, metrics) = self.check_pinned_session_match_with_metrics(
            pinned_id,
            scope,
            fingerprint,
            prompt_tokens,
            min_reused,
        );
        if outcome.decision.is_extension() && !outcome.is_anchor {
            return (outcome, metrics);
        }
        let anchor_reused = outcome
            .decision
            .reused_tokens()
            .map_or(0, |t| t.get() as usize);
        let min_reused_len = min_reused.get() as usize;
        let common_opt = {
            let Some(entry) = self.sessions.get(pinned_id) else {
                return (outcome, metrics);
            };
            if entry.scope != *scope || entry.config_fingerprint != fingerprint {
                return (outcome, metrics);
            }
            match classify_prefix_match_for_spec(spec, entry.token_history(), prompt_tokens) {
                PrefixMatchDecision::Truncatable { common }
                    if common >= min_reused_len && common >= anchor_reused =>
                {
                    Some(common)
                }
                _ => None,
            }
        };
        if let Some(common) = common_opt
            && let Some((truncated_state, logits, trunc_metrics)) =
                self.truncate_pure_attention_session_to_prefix_with_metrics(spec, pinned_id, common)
        {
            return (
                PrefixMatchOutcome {
                    session_id: Some(pinned_id.clone()),
                    decision: PrefixMatchDecision::Truncatable { common },
                    state: Some((truncated_state, logits)),
                    is_anchor: false,
                    device_slot: None,
                },
                trunc_metrics,
            );
        }
        (outcome, metrics)
    }

    /// Check a pinned session for prefix match, enforcing scoping and recurrence invariants (`docs/design/serve.md` §16.4.7).
    #[must_use]
    pub fn check_pinned_session_match(
        &self,
        pinned_id: &SessionId,
        scope: &PrincipalScope,
        fingerprint: ConfigFingerprint,
        prompt_tokens: &[u32],
        min_reused: TokenCount,
    ) -> PrefixMatchOutcome {
        self.check_pinned_session_match_with_metrics(
            pinned_id,
            scope,
            fingerprint,
            prompt_tokens,
            min_reused,
        )
        .0
    }

    fn check_pinned_session_match_with_metrics(
        &self,
        pinned_id: &SessionId,
        scope: &PrincipalScope,
        fingerprint: ConfigFingerprint,
        prompt_tokens: &[u32],
        min_reused: TokenCount,
    ) -> (PrefixMatchOutcome, crate::tiered_state::ForkCowMetrics) {
        let Some(entry) = self.sessions.get(pinned_id) else {
            return (
                PrefixMatchOutcome::miss(),
                crate::tiered_state::ForkCowMetrics::default(),
            );
        };
        if entry.scope != *scope {
            tracing::warn!(session_id = %pinned_id, "Pinned session scope mismatch; refusing cross-tenant reuse");
            return (
                PrefixMatchOutcome::miss(),
                crate::tiered_state::ForkCowMetrics::default(),
            );
        }
        if entry.config_fingerprint != fingerprint {
            tracing::debug!(session_id = %pinned_id, "Pinned session config fingerprint mismatch; refusing reuse");
            return (
                PrefixMatchOutcome::miss(),
                crate::tiered_state::ForkCowMetrics::default(),
            );
        }

        let head_decision = classify_prefix_match(entry.token_history(), prompt_tokens);
        if let PrefixMatchDecision::Extension { reused } = head_decision
            && reused >= min_reused
        {
            match entry
                .tiered_state
                .fork_snapshot_with_metrics(&self.spill_store)
            {
                Ok(Some((state, last_logits, metrics))) => {
                    return (
                        PrefixMatchOutcome {
                            session_id: Some(pinned_id.clone()),
                            decision: head_decision,
                            state: Some((state, last_logits)),
                            is_anchor: false,
                            device_slot: None,
                        },
                        metrics,
                    );
                }
                Ok(None) => {}
                Err(err) => {
                    tracing::warn!(error = %err, session_id = %pinned_id, "Failed to load pinned session state");
                }
            }
        }

        if let Some(anchor_outcome) =
            self.check_entry_anchors_match_with_metrics(pinned_id, entry, prompt_tokens, min_reused)
        {
            return anchor_outcome;
        }

        (
            PrefixMatchOutcome {
                session_id: Some(pinned_id.clone()),
                decision: head_decision,
                state: None,
                is_anchor: false,
                device_slot: None,
            },
            crate::tiered_state::ForkCowMetrics::default(),
        )
    }
}

mod reclamation;
