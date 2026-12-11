#![forbid(unsafe_code)]
//! Cancellation helpers for [`SubagentSupervisor`] extracted from [`super`].

use super::{SubagentCompletedEvent, SubagentSupervisor};

fn canonical_subagent_role_slug(raw_role: &str) -> Option<&'static str> {
    let lower = raw_role.trim().trim_start_matches('@').to_ascii_lowercase();
    if let Some(role) = flm_config::patch::validation::SubagentRole::from_role_or_alias(&lower) {
        return Some(role.slug());
    }
    if lower.contains("explore") || lower.contains("search") {
        Some("explore")
    } else if lower.contains("plan") || lower.contains("architect") {
        Some("plan")
    } else if lower.contains("verif") || lower.contains("test") {
        Some("verifier")
    } else if lower.contains("review") || lower.contains("audit") {
        Some("reviewer")
    } else if lower.contains("code") || lower.contains("implement") {
        Some("coder")
    } else {
        None
    }
}

fn is_implicit_role_default_tier(lower_tier: &str, canonical_role: &str) -> bool {
    if matches!(
        lower_tier,
        "" | "flm-subagent" | "default" | "inherit" | "balanced" | "edge"
    ) {
        return true;
    }
    match canonical_role {
        "explore" => lower_tier == "compact",
        "plan" => lower_tier == "local_heavy",
        "verifier" => lower_tier == "remote",
        "reviewer" => lower_tier == "reasoning",
        _ => false,
    }
}

fn is_tier_slot_alias(stripped_lower: &str) -> bool {
    matches!(
        stripped_lower,
        "tiny"
            | "small"
            | "medium"
            | "large"
            | "xlarge"
            | "small_cloud"
            | "cloud_small"
            | "large_cloud"
            | "cloud_large"
            | "remote"
            | "compact"
            | "local_heavy"
            | "reasoning"
    )
}

impl SubagentSupervisor {
    /// Resolves a user-supplied subagent identifier (raw key, canonical `sub_<hex16>`, or unique prefix)
    /// to the internal map key in `runs`.
    #[must_use]
    pub fn resolve_subagent_key(&self, query_id: &str) -> Option<String> {
        let trimmed = query_id.trim();
        if trimmed.is_empty() {
            return None;
        }
        let mut prefix_matches: Vec<String> = {
            let guard = self.lock_inner();
            if guard.runs.contains_key(trimmed) {
                return Some(trimmed.to_owned());
            }
            for key in guard.runs.keys() {
                let canonical = super::canonical_subagent_handle_id(key);
                if canonical.as_str() == trimmed {
                    return Some(key.clone());
                }
            }
            guard
                .runs
                .keys()
                .filter(|key| {
                    let canonical = super::canonical_subagent_handle_id(key);
                    key.starts_with(trimmed) || canonical.as_str().starts_with(trimmed)
                })
                .cloned()
                .collect()
        };
        if prefix_matches.len() == 1 {
            prefix_matches.pop()
        } else {
            None
        }
    }

    /// Cancels a single subagent (and any nested descendants) by `subagent_id` (`L72.E.5`).
    #[must_use]
    pub fn cancel(&self, subagent_id: &str) -> bool {
        let resolved = self
            .resolve_subagent_key(subagent_id)
            .unwrap_or_else(|| subagent_id.to_owned());
        !self.stop_run(&resolved).is_empty()
    }

    /// Cascades cancellation to all child and descendant subagents of `parent_run_id` (`L72.E.5`).
    #[must_use]
    pub fn cancel_children_of(&self, parent_run_id: &str) -> Vec<SubagentCompletedEvent> {
        self.stop_run(parent_run_id)
    }

    /// Cascades cancellation to all child subagents of a parent async task (`parent_task_id == Some(task_id)`).
    #[must_use]
    pub fn cancel_children_of_task(
        &self,
        parent_task_id: crate::durable::AsyncTaskId,
    ) -> Vec<SubagentCompletedEvent> {
        let run_ids: Vec<String> = {
            let guard = match self.inner.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard
                .runs
                .iter()
                .filter(|(_, n)| n.parent_task_id == Some(parent_task_id))
                .map(|(id, _)| id.clone())
                .collect()
        };
        let mut all_events = Vec::new();
        for id in run_ids {
            all_events.extend(self.stop_run(&id));
        }
        all_events
    }

    /// Cancels all active subagent runs and returns the number of stopped runs.
    #[must_use]
    pub fn cancel_all(&self) -> usize {
        let run_ids: Vec<String> = {
            let guard = match self.inner.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard.runs.keys().cloned().collect()
        };
        let mut count = 0;
        for id in run_ids {
            if !self.stop_run(&id).is_empty() {
                count += 1;
            }
        }
        count
    }

    fn node_to_summary(
        subagent_id: &str,
        node: &super::SupervisedRunNode,
        now_ms: u64,
    ) -> Option<crate::activity_snapshot::SubagentRunSummary> {
        let parent_run_id = node.parent_run_id.clone()?;
        let run_id = super::canonical_subagent_handle_id(subagent_id);
        let status_str = match node.status {
            None if node.suspend_reason.is_some() => "paused",
            None => "running",
            Some(super::SubagentOutcomeStatus::Completed) => "completed",
            Some(super::SubagentOutcomeStatus::Failed) => "failed",
            Some(super::SubagentOutcomeStatus::CancelledByUser) => "cancelled",
        };
        Some(crate::activity_snapshot::SubagentRunSummary {
            run_id,
            parent_run_id,
            parent_task_id: node.parent_task_id,
            role: node.role.clone(),
            model_id: node.resolved_model_id.as_str().to_owned(),
            model_tier: node.requested_model_tier.as_str().to_owned(),
            state: status_str.to_owned(),
            status: status_str.to_owned(),
            step_index: node.step_index,
            tokens_generated: node.tokens_generated,
            started_at_ms: node.started_at_ms,
            elapsed_ms: now_ms.saturating_sub(node.started_at_ms),
            total_log_bytes: node.log_ring.total_bytes_written(),
            latest_tail: node.log_ring.latest_tail(),
            last_tool_call: node.last_tool_call.clone(),
            live_delta_preview: node.live_delta_preview.clone(),
        })
    }

    /// Returns a [`crate::activity_snapshot::SubagentRunSummary`] for `subagent_id` (`L72.E.5`).
    #[must_use]
    pub fn status(
        &self,
        subagent_id: &str,
        now_ms: u64,
    ) -> Option<crate::activity_snapshot::SubagentRunSummary> {
        let key = self.resolve_subagent_key(subagent_id)?;
        self.lock_inner()
            .runs
            .get(&key)
            .and_then(|node| Self::node_to_summary(&key, node, now_ms))
    }

    /// Lists [`crate::activity_snapshot::SubagentRunSummary`] records for all child subagents (`L72.E.1`, `L72.E.5`, `L73.D.2`).
    #[must_use]
    pub fn list_summaries(&self, now_ms: u64) -> Vec<crate::activity_snapshot::SubagentRunSummary> {
        self.lock_inner()
            .runs
            .iter()
            .filter_map(|(id, node)| Self::node_to_summary(id, node, now_ms))
            .collect()
    }

    /// Query the [`crate::supervision::RunBudget`] for `run_id`.
    #[must_use]
    pub fn run_budget(&self, run_id: &str) -> Option<crate::supervision::RunBudget> {
        self.lock_inner().runs.get(run_id).map(|node| node.budget)
    }

    /// Query the [`crate::host_capabilities::CapabilitySet`] for `run_id`.
    #[must_use]
    pub fn run_capability_set(
        &self,
        run_id: &str,
    ) -> Option<crate::host_capabilities::CapabilitySet> {
        self.lock_inner()
            .runs
            .get(run_id)
            .map(|node| node.capability_set)
    }

    /// Query the [`crate::supervision::ResultContract`] for `run_id`.
    #[must_use]
    pub fn run_result_contract(
        &self,
        run_id: &str,
    ) -> Option<Option<crate::supervision::ResultContract>> {
        self.lock_inner()
            .runs
            .get(run_id)
            .map(|node| node.result_contract.clone())
    }

    /// Query the [`crate::supervision::SuspendReason`] for `run_id`.
    #[must_use]
    pub fn run_suspend_reason(
        &self,
        run_id: &str,
    ) -> Option<Option<crate::supervision::SuspendReason>> {
        self.lock_inner()
            .runs
            .get(run_id)
            .map(|node| node.suspend_reason.clone())
    }

    /// Executes a subagent [`crate::agent_loop::AgentLoop`] with a termination guard (`L90.A.4`).
    ///
    /// When the subagent loop stops via [`crate::agent_loop::FinishReason::Stop`] without having
    /// invoked `report_to_parent`, injects the corrective reminder prompt from
    /// `prompts/hooks/subagent_termination_reminder.tmpl.md` and resumes generation up to
    /// `max_guard_retries` times.
    pub async fn run_child_loop_with_termination_guard(
        &self,
        subagent_id: &str,
        child_loop: &crate::agent_loop::AgentLoop,
        backend: &dyn crate::backend::InferenceBackend,
        mut messages: Vec<crate::message::Message>,
        max_guard_retries: usize,
    ) -> crate::agent_loop::AgentOutcome {
        let mut attempt = 0_usize;
        loop {
            let out = child_loop.run(backend, messages).await;
            if self.run_status(subagent_id).is_some() {
                return out;
            }
            if out.finish_reason == crate::agent_loop::FinishReason::Stop
                && attempt < max_guard_retries
            {
                let reminder = crate::prompts::render_subagent_termination_reminder_prompt();
                messages = out.messages;
                messages.push(crate::message::Message {
                    id: crate::types::MessageId::new(format!(
                        "subagent_termination_guard_{attempt}"
                    )),
                    role: crate::message::Role::User,
                    content: vec![crate::message::ContentPart::Text(reminder)],
                    meta: crate::message::MessageMeta::default(),
                });
                attempt = attempt.saturating_add(1);
            } else {
                return out;
            }
        }
    }

    pub(crate) fn mark_run_failed_without_report(&self, subagent_id: &str) {
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if let Some(node) = guard.runs.get_mut(subagent_id)
            && node.status.is_none()
        {
            node.status = Some(super::SubagentOutcomeStatus::Failed);
        }
    }

    /// Registers a parent [`super::HybridKvRecurrentSnapshot`] so child subagents can `CoW`-fork Zone 0 / Zone 1
    /// `RadixKvCache` blocks and KDA `(conv_q, conv_k, conv_v, ssm)` recurrent state with `0` re-prefill (`L72.F.6`).
    pub fn register_parent_kv_snapshot(&self, snapshot: super::HybridKvRecurrentSnapshot) {
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard
            .kv_snapshots
            .insert(snapshot.snapshot_id().to_owned(), snapshot);
    }

    /// Spawns a child subagent from `spec`, `CoW`-forking the parent's `RadixKvCache` + KDA recurrent
    /// state according to `spec.fork_mode` with `0` parent prefix tokens re-prefilled (`L72.F.6`).
    ///
    /// # Errors
    /// Returns an error if the referenced `parent_kv_snapshot_id` is not registered.
    pub fn spawn_subagent_with_spec(
        &self,
        spec: &super::SubagentSpec,
        started_at_ms: u64,
    ) -> Result<
        (
            crate::durable::SubagentRunId,
            super::CancellationToken,
            std::sync::Arc<crate::log_ring::LogRingBuffer>,
            super::ChildForkedKvRecurrentState,
        ),
        String,
    > {
        let snapshot = {
            let guard = match self.inner.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            match &spec.fork_mode {
                super::ContextForkMode::ForkParentPrefixSnapshot {
                    parent_kv_snapshot_id,
                } => guard
                    .kv_snapshots
                    .get(parent_kv_snapshot_id.as_str())
                    .cloned()
                    .ok_or_else(|| {
                        format!(
                            "unknown parent_kv_snapshot_id '{parent_kv_snapshot_id}' for subagent spawn"
                        )
                    })?,
                super::ContextForkMode::IsolatedWithSharedZone0Prefix => guard
                    .kv_snapshots
                    .values()
                    .find(|s| s.parent_run_id() == spec.parent_run_id)
                    .cloned()
                    .ok_or_else(|| {
                        format!(
                            "No parent KV snapshot found for parent_run_id '{}' under IsolatedWithSharedZone0Prefix mode",
                            spec.parent_run_id
                        )
                    })?,
            }
        };

        let (sub_id, cancel_tok, _identity, ring) = self.spawn_subagent_compact(
            &spec.parent_run_id,
            &spec.role,
            &spec.model_tier,
            started_at_ms,
        );
        let forked = snapshot.fork_for_child(sub_id.as_str(), &spec.fork_mode);
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard
            .child_forks
            .insert(sub_id.as_str().to_owned(), forked.clone());
        drop(guard);
        Ok((sub_id, cancel_tok, ring, forked))
    }

    /// Registers a per-model [`crate::backend::InferenceBackend`] for worker waves (`L100.A.2`).
    pub fn register_model_backend(
        &self,
        model_id: impl Into<String>,
        backend: std::sync::Arc<dyn crate::backend::InferenceBackend>,
    ) {
        let key = model_id.into();
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if guard.synced_model_backend_keys.remove(&key) {
            tracing::trace!(key = %key, "promoted synced model backend key to manual registration");
        }
        let changed = guard
            .model_backends
            .get(&key)
            .is_some_and(|prev| !std::sync::Arc::ptr_eq(prev, &backend));
        if guard.model_backends.insert(key, backend).is_some() {
            tracing::trace!(changed, "replaced registered model backend");
        }
        drop(guard);
        if changed {
            self.clear_warmed_wave_zone0();
        }
    }

    /// Removes a previously registered per-model backend (`Wave R3`).
    #[must_use]
    pub fn unregister_model_backend(&self, model_id: &str) -> bool {
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let trimmed = model_id.trim();
        let lower = trimmed.to_ascii_lowercase();
        let removed_synced_exact = guard.synced_model_backend_keys.remove(trimmed);
        let removed_synced_lower = guard.synced_model_backend_keys.remove(&lower);
        let removed_exact = guard.model_backends.remove(trimmed).is_some();
        let removed_lower = guard.model_backends.remove(&lower).is_some();
        let removed_co_synced = guard.synced_co_resident_keys.remove(trimmed)
            || guard.synced_co_resident_keys.remove(&lower);
        let removed_co = guard.co_resident_backends.remove(trimmed).is_some()
            || guard.co_resident_backends.remove(&lower).is_some();
        let removed_fb = guard.synced_fallback_alias_keys.remove(trimmed)
            || guard.synced_fallback_alias_keys.remove(&lower);
        drop(guard);
        let any_removed = removed_exact
            || removed_lower
            || removed_co
            || removed_synced_exact
            || removed_synced_lower
            || removed_co_synced
            || removed_fb;
        if any_removed {
            self.clear_warmed_wave_zone0();
        }
        removed_exact || removed_lower
    }

    /// Returns the number of child subagent runs currently in flight (`status == None` and not paused) (`L193.B`).
    #[must_use]
    pub fn running_subagent_count(&self) -> usize {
        self.lock_inner()
            .runs
            .values()
            .filter(|node| {
                node.parent_run_id.is_some()
                    && node.status.is_none()
                    && node.suspend_reason.is_none()
            })
            .count()
    }

    /// Attaches a live [`super::LiveOrchestratorStateFn`] callback reporting active parent model,
    /// concurrent in-flight agent count, remaining prefill capacity, and cached prefix tokens (`L193.B`).
    pub fn set_live_orchestrator_state_fn(&self, provider: Option<super::LiveOrchestratorStateFn>) {
        self.lock_inner().live_orchestrator_state_fn = provider;
    }

    /// Builder variant of [`Self::set_live_orchestrator_state_fn`] (`L193.B`).
    #[must_use]
    pub fn with_live_orchestrator_state_fn(self, provider: super::LiveOrchestratorStateFn) -> Self {
        self.set_live_orchestrator_state_fn(Some(provider));
        self
    }

    /// Snapshots the live [`super::OrchestratorRuntimeState`] for subagent wave scheduling (`L193.B`).
    #[must_use]
    pub fn live_orchestrator_state(&self) -> super::OrchestratorRuntimeState {
        let provider_opt = self.lock_inner().live_orchestrator_state_fn.clone();
        if let Some(provider) = provider_opt {
            return provider();
        }
        let guard = self.lock_inner();
        let parent_model_id = guard
            .backend
            .as_ref()
            .map(|b| b.model_id().trim().to_owned())
            .filter(|s| !s.is_empty());
        let parent_throughput = guard
            .backend
            .as_ref()
            .and_then(|b| b.measured_throughput())
            .filter(|(pp, tg)| pp.is_finite() && *pp > 0.0 && tg.is_finite() && *tg > 0.0)
            .map(|(pp, tg)| super::SubagentThroughputEstimate::new(pp, tg))
            .or_else(|| {
                parent_model_id.as_deref().and_then(|mid| {
                    guard
                        .throughput_estimates
                        .get(mid)
                        .or_else(|| guard.throughput_estimates.get(&mid.to_ascii_lowercase()))
                        .copied()
                })
            });
        drop(guard);
        super::OrchestratorRuntimeState {
            parent_model_id,
            parent_throughput,
            ..super::OrchestratorRuntimeState::default()
        }
    }

    /// Registers an empirical or configured [`super::SubagentThroughputEstimate`] for `model_id` (`L193.B`).
    pub fn set_model_throughput_estimate(
        &self,
        model_id: impl Into<String>,
        throughput: super::SubagentThroughputEstimate,
    ) {
        let raw = model_id.into();
        let trimmed = raw.trim().to_owned();
        if trimmed.is_empty() {
            return;
        }
        let lower = trimmed.to_ascii_lowercase();
        let mut guard = self.lock_inner();
        guard.throughput_estimates.insert(trimmed, throughput);
        guard.throughput_estimates.insert(lower, throughput);
    }

    /// Builder variant of [`Self::set_model_throughput_estimate`] (`L193.B`).
    #[must_use]
    pub fn with_model_throughput_estimate(
        self,
        model_id: impl Into<String>,
        throughput: super::SubagentThroughputEstimate,
    ) -> Self {
        self.set_model_throughput_estimate(model_id, throughput);
        self
    }

    /// Explicitly registers a compact/cloud subagent backend with co-residency and throughput metadata (`L193.B`).
    pub fn register_co_resident_backend(
        &self,
        key: impl Into<String>,
        info: super::CoResidentBackendInfo,
    ) {
        let raw_key = key.into();
        let trimmed = raw_key.trim().to_owned();
        if trimmed.is_empty() {
            return;
        }
        let lower = trimmed.to_ascii_lowercase();
        let mid_trimmed = info.model_id.trim().to_owned();
        let mut guard = self.lock_inner();
        guard.synced_model_backend_keys.remove(&trimmed);
        guard.synced_model_backend_keys.remove(&lower);
        guard.synced_fallback_alias_keys.remove(&trimmed);
        guard.synced_fallback_alias_keys.remove(&lower);
        guard.synced_co_resident_keys.remove(&trimmed);
        guard.synced_co_resident_keys.remove(&lower);
        if let Some(tp) = info.throughput
            && !mid_trimmed.is_empty()
        {
            guard
                .throughput_estimates
                .insert(mid_trimmed.to_ascii_lowercase(), tp);
        }
        let new_backend = std::sync::Arc::clone(&info.backend);
        let mut changed = guard
            .model_backends
            .insert(trimmed.clone(), std::sync::Arc::clone(&new_backend))
            .is_some_and(|prev| !std::sync::Arc::ptr_eq(&prev, &new_backend));
        changed |= guard
            .model_backends
            .insert(lower.clone(), std::sync::Arc::clone(&new_backend))
            .is_some_and(|prev| !std::sync::Arc::ptr_eq(&prev, &new_backend));
        if !mid_trimmed.is_empty() {
            let mid_lower = mid_trimmed.to_ascii_lowercase();
            changed |= guard
                .model_backends
                .insert(mid_trimmed, std::sync::Arc::clone(&new_backend))
                .is_some_and(|prev| !std::sync::Arc::ptr_eq(&prev, &new_backend));
            changed |= guard
                .model_backends
                .insert(mid_lower.clone(), std::sync::Arc::clone(&new_backend))
                .is_some_and(|prev| !std::sync::Arc::ptr_eq(&prev, &new_backend));
            changed |= guard
                .co_resident_backends
                .insert(mid_lower, info.clone())
                .is_some_and(|prev| !std::sync::Arc::ptr_eq(&prev.backend, &new_backend));
        }
        changed |= guard
            .co_resident_backends
            .insert(trimmed, info.clone())
            .is_some_and(|prev| !std::sync::Arc::ptr_eq(&prev.backend, &new_backend));
        changed |= guard
            .co_resident_backends
            .insert(lower, info)
            .is_some_and(|prev| !std::sync::Arc::ptr_eq(&prev.backend, &new_backend));
        drop(guard);
        if changed {
            self.clear_warmed_wave_zone0();
        }
    }

    /// Builder variant of [`Self::register_co_resident_backend`] (`L193.B`).
    #[must_use]
    pub fn with_co_resident_backend(
        self,
        key: impl Into<String>,
        info: super::CoResidentBackendInfo,
    ) -> Self {
        self.register_co_resident_backend(key, info);
        self
    }

    /// Synchronizes genuinely co-resident compact/cloud backends vs parent-fallback aliases (`L193.B`).
    pub fn sync_co_resident_backends(
        &self,
        co_resident_backends: std::collections::BTreeMap<String, super::CoResidentBackendInfo>,
        fallback_alias_keys: std::collections::BTreeSet<String>,
    ) {
        let mut guard = self.lock_inner();
        let previous_synced_entries: Vec<(
            String,
            String,
            std::sync::Arc<dyn crate::backend::InferenceBackend>,
        )> = guard
            .synced_co_resident_keys
            .iter()
            .filter_map(|k| {
                guard.co_resident_backends.get(k).map(|info| {
                    (
                        k.clone(),
                        info.model_id.clone(),
                        std::sync::Arc::clone(&info.backend),
                    )
                })
            })
            .collect();
        let previous_synced = std::mem::take(&mut guard.synced_co_resident_keys);
        for old_key in previous_synced {
            if guard.co_resident_backends.remove(&old_key).is_some() {
                tracing::trace!(old_key = %old_key, "replaced synced co-resident backend key");
            }
        }
        let mut next_synced = std::collections::BTreeSet::new();
        for (raw_key, info) in co_resident_backends {
            let trimmed = raw_key.trim().to_owned();
            if trimmed.is_empty() {
                continue;
            }
            let lower = trimmed.to_ascii_lowercase();
            if !guard.co_resident_backends.contains_key(&trimmed) {
                if guard
                    .co_resident_backends
                    .insert(trimmed.clone(), info.clone())
                    .is_some()
                {
                    tracing::trace!(key = %trimmed, "updated co-resident backend entry");
                }
                if next_synced.insert(trimmed) {
                    tracing::trace!("tracked synced co-resident key");
                }
            }
            if !guard.co_resident_backends.contains_key(&lower) {
                if guard
                    .co_resident_backends
                    .insert(lower.clone(), info)
                    .is_some()
                {
                    tracing::trace!(key = %lower, "updated lowercase co-resident backend entry");
                }
                if next_synced.insert(lower) {
                    tracing::trace!("tracked lowercase synced co-resident key");
                }
            }
        }
        guard.synced_co_resident_keys = next_synced;
        guard.synced_fallback_alias_keys = fallback_alias_keys
            .into_iter()
            .flat_map(|k| {
                let t = k.trim().to_owned();
                let l = t.to_ascii_lowercase();
                [t, l]
            })
            .filter(|s| !s.is_empty())
            .collect();
        let backend_changed = previous_synced_entries
            .iter()
            .any(|(old_key, old_mid, old_b)| {
                guard
                    .co_resident_backends
                    .get(old_key)
                    .is_none_or(|new_info| {
                        !std::sync::Arc::ptr_eq(old_b, &new_info.backend)
                            || !old_mid.eq_ignore_ascii_case(&new_info.model_id)
                    })
            });
        drop(guard);
        if backend_changed {
            self.clear_warmed_wave_zone0();
        }
    }

    /// Atomically replaces the config-synchronized model/tier backends and role-to-tier backends
    /// while preserving any manually registered test backends (`Wave R3`).
    pub fn sync_configured_backends(
        &self,
        model_backends: std::collections::BTreeMap<
            String,
            std::sync::Arc<dyn crate::backend::InferenceBackend>,
        >,
        role_backends: std::collections::BTreeMap<
            String,
            (String, std::sync::Arc<dyn crate::backend::InferenceBackend>),
        >,
    ) {
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let previous_synced_entries: Vec<(
            String,
            std::sync::Arc<dyn crate::backend::InferenceBackend>,
        )> = guard
            .synced_model_backend_keys
            .iter()
            .filter_map(|k| {
                guard
                    .model_backends
                    .get(k)
                    .map(|b| (k.clone(), std::sync::Arc::clone(b)))
            })
            .collect();
        let previous_synced = std::mem::take(&mut guard.synced_model_backend_keys);
        for old_key in previous_synced {
            if guard.model_backends.remove(&old_key).is_some() {
                tracing::trace!(old_key = %old_key, "replaced synced model backend key");
            }
        }
        let mut next_synced = std::collections::BTreeSet::new();
        for (raw_key, backend) in model_backends {
            let trimmed = raw_key.trim().to_owned();
            if trimmed.is_empty() {
                continue;
            }
            let lower = trimmed.to_ascii_lowercase();
            if !guard.model_backends.contains_key(&trimmed) {
                if guard
                    .model_backends
                    .insert(trimmed.clone(), std::sync::Arc::clone(&backend))
                    .is_some()
                {
                    tracing::trace!(key = %trimmed, "updated synced model backend entry");
                }
                if next_synced.insert(trimmed) {
                    tracing::trace!("tracked synced model backend key");
                }
            }
            if !guard.model_backends.contains_key(&lower) {
                if guard
                    .model_backends
                    .insert(lower.clone(), backend)
                    .is_some()
                {
                    tracing::trace!(key = %lower, "updated lowercase synced model backend entry");
                }
                if next_synced.insert(lower) {
                    tracing::trace!("tracked lowercase synced model backend key");
                }
            }
        }
        guard.synced_model_backend_keys = next_synced;
        guard.role_backends = role_backends;
        let backend_changed = previous_synced_entries.iter().any(|(old_key, old_b)| {
            guard
                .model_backends
                .get(old_key)
                .is_none_or(|new_b| !std::sync::Arc::ptr_eq(old_b, new_b))
        });
        drop(guard);
        if backend_changed {
            self.clear_warmed_wave_zone0();
        }
    }

    /// Builder variant of [`Self::register_model_backend`] (`L100.A.2`).
    #[must_use]
    pub fn with_model_backend(
        self,
        model_id: impl Into<String>,
        backend: std::sync::Arc<dyn crate::backend::InferenceBackend>,
    ) -> Self {
        self.register_model_backend(model_id, backend);
        self
    }

    /// Looks up a strictly registered model or tier backend without falling back to the parent backend.
    #[must_use]
    pub fn registered_model_backend(
        &self,
        model_or_tier: &str,
    ) -> Option<std::sync::Arc<dyn crate::backend::InferenceBackend>> {
        let trimmed = model_or_tier.trim();
        if trimmed.is_empty() {
            return None;
        }
        let lower = trimmed.to_ascii_lowercase();
        let stripped = lower
            .strip_prefix("remote:")
            .or_else(|| lower.strip_prefix("tier:"))
            .or_else(|| lower.strip_prefix("cloud:"))
            .unwrap_or(&lower);
        let guard = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        for candidate in [trimmed, lower.as_str(), stripped] {
            if candidate.is_empty() {
                continue;
            }
            if let Some(b) = guard.model_backends.get(candidate) {
                return Some(std::sync::Arc::clone(b));
            }
        }
        None
    }

    /// Resolves the [`crate::backend::InferenceBackend`] and [`crate::model_roster::RoutingReason`] for `model_tier` (`L100.A.2`).
    #[must_use]
    pub fn resolve_backend_for_model(
        &self,
        model_tier: &str,
    ) -> (
        Option<std::sync::Arc<dyn crate::backend::InferenceBackend>>,
        crate::model_roster::RoutingReason,
    ) {
        let (backend, _resolved_id, reason) =
            self.resolve_backend_for_model_and_role(model_tier, None);
        (backend, reason)
    }

    /// Returns `true` when `(model_tier, role)` resolves to a configured non-local (cloud/remote)
    /// backend in `[model_tiers.subagent_role_tiers]`, ensuring orchestrator `Auto` planning never
    /// silently routes a cloud-pinned role back onto the local parent worker.
    #[must_use]
    pub(super) fn has_remote_role_backend(&self, model_tier: &str, role: Option<&str>) -> bool {
        let Some(raw_role) = role else {
            return false;
        };
        let Some(canonical_role) = canonical_subagent_role_slug(raw_role) else {
            return false;
        };
        let lower = model_tier.trim().to_ascii_lowercase();
        if !is_implicit_role_default_tier(&lower, canonical_role) {
            return false;
        }
        let guard = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard
            .role_backends
            .get(canonical_role)
            .is_some_and(|(_, b)| !super::subagent_child_loop::is_local_execution(b.as_ref()))
    }

    /// Resolves the execution backend, effective [`super::ResolvedModelId`], and [`crate::model_roster::RoutingReason`]
    /// for `(model_tier, role)`, honoring `[model_tiers.subagent_role_tiers]` and cloud/local tier slots (`Wave R3`).
    #[must_use]
    pub fn resolve_backend_for_model_and_role(
        &self,
        model_tier: &str,
        role: Option<&str>,
    ) -> (
        Option<std::sync::Arc<dyn crate::backend::InferenceBackend>>,
        super::ResolvedModelId,
        crate::model_roster::RoutingReason,
    ) {
        let guard = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let trimmed = model_tier.trim();
        let lower = trimmed.to_ascii_lowercase();
        let stripped = lower
            .strip_prefix("remote:")
            .or_else(|| lower.strip_prefix("tier:"))
            .or_else(|| lower.strip_prefix("cloud:"))
            .unwrap_or(&lower);

        let is_manual_override = (guard.model_backends.contains_key(trimmed)
            && !guard.synced_model_backend_keys.contains(trimmed))
            || (guard.model_backends.contains_key(&lower)
                && !guard.synced_model_backend_keys.contains(&lower));

        if !is_manual_override
            && let Some(raw_role) = role
            && let Some(canonical_role) = canonical_subagent_role_slug(raw_role)
            && is_implicit_role_default_tier(&lower, canonical_role)
            && let Some((role_model_id, role_backend)) = guard.role_backends.get(canonical_role)
        {
            return (
                Some(std::sync::Arc::clone(role_backend)),
                super::ResolvedModelId::new(role_model_id.clone()),
                crate::model_roster::RoutingReason::AgentRequested,
            );
        }

        for candidate in [trimmed, lower.as_str(), stripped] {
            if candidate.is_empty() {
                continue;
            }
            if let Some(b) = guard.model_backends.get(candidate) {
                let backend_mid = b.model_id().trim();
                let effective_id = if !backend_mid.is_empty() && is_tier_slot_alias(stripped) {
                    super::ResolvedModelId::new(backend_mid)
                } else {
                    super::ResolvedModelId::new(trimmed)
                };
                return (
                    Some(std::sync::Arc::clone(b)),
                    effective_id,
                    crate::model_roster::RoutingReason::AgentRequested,
                );
            }
        }

        if let Some(raw_role) = role
            && let Some(canonical_role) = canonical_subagent_role_slug(raw_role)
            && let Some((role_model_id, role_backend)) = guard.role_backends.get(canonical_role)
            && (trimmed.is_empty() || trimmed == "flm-subagent" || trimmed == "inherit")
        {
            return (
                Some(std::sync::Arc::clone(role_backend)),
                super::ResolvedModelId::new(role_model_id.clone()),
                crate::model_roster::RoutingReason::AgentRequested,
            );
        }

        let is_implicit_parent = trimmed.is_empty()
            || matches!(
                lower.as_str(),
                "flm-subagent" | "inherit" | "default" | "auto"
            );
        if is_implicit_parent {
            let parent_backend = guard.backend.clone();
            let resolved_id = parent_backend
                .as_ref()
                .map(|b| b.model_id().trim())
                .filter(|id| !id.is_empty())
                .map_or_else(
                    || super::ResolvedModelId::new(trimmed),
                    super::ResolvedModelId::new,
                );
            return (
                parent_backend,
                resolved_id,
                crate::model_roster::RoutingReason::AgentRequested,
            );
        }

        if let Some(ref parent_b) = guard.backend {
            let parent_mid = parent_b.model_id().trim();
            if !parent_mid.is_empty()
                && (parent_mid.eq_ignore_ascii_case(trimmed)
                    || parent_mid.eq_ignore_ascii_case(stripped))
            {
                return (
                    Some(std::sync::Arc::clone(parent_b)),
                    super::ResolvedModelId::new(parent_mid),
                    crate::model_roster::RoutingReason::AgentRequested,
                );
            }
        }

        let is_tier_fallback =
            is_tier_slot_alias(stripped) || matches!(lower.as_str(), "fast" | "balanced" | "edge");
        if is_tier_fallback {
            let parent_backend = guard.backend.clone();
            drop(guard);
            let actual_id = parent_backend
                .as_ref()
                .map(|b| b.model_id().trim())
                .filter(|id| !id.is_empty())
                .map_or_else(
                    || super::ResolvedModelId::new(""),
                    super::ResolvedModelId::new,
                );
            return (
                parent_backend,
                actual_id,
                crate::model_roster::RoutingReason::SwapNotWorthIt,
            );
        }

        tracing::warn!(
            requested_model = %trimmed,
            role = ?role,
            "Requested subagent model is not registered in SubagentSupervisor; refusing silent fallback"
        );
        (
            None,
            super::ResolvedModelId::new(""),
            crate::model_roster::RoutingReason::SwapNotWorthIt,
        )
    }

    /// Returns all [`SubagentCompletedEvent`]s delivered via [`crate::delivery_guard::TerminalDeliveryGuard`] to `parent_run_id`.
    #[must_use]
    pub fn parent_events(&self, parent_run_id: &str) -> Vec<SubagentCompletedEvent> {
        let mut pairs: Vec<(u64, SubagentCompletedEvent)> = self
            .lock_inner()
            .runs
            .values()
            .filter(|node| node.parent_run_id.as_deref() == Some(parent_run_id))
            .filter_map(|node| node.completed_event.clone())
            .collect();
        pairs.sort_by_key(|(seq, _)| *seq);
        pairs.into_iter().map(|(_, ev)| ev).collect()
    }

    /// Returns the current outcome status of `run_id`, if completed/cancelled.
    #[must_use]
    pub fn run_status(&self, run_id: &str) -> Option<super::SubagentOutcomeStatus> {
        let guard = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.runs.get(run_id).and_then(|n| n.status)
    }

    /// Returns `true` if `run_id`'s `CancellationToken` is cancelled.
    #[must_use]
    pub fn is_run_cancelled(&self, run_id: &str) -> bool {
        let guard = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard
            .runs
            .get(run_id)
            .is_some_and(|n| n.cancel_token.is_cancelled())
    }

    /// Returns the rendered `<subagent_identity>` prompt for `subagent_id`, if registered.
    #[must_use]
    pub fn subagent_identity_prompt(&self, subagent_id: &str) -> Option<String> {
        let guard = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard
            .runs
            .get(subagent_id)
            .map(|n| n.identity_prompt.clone())
    }

    /// Streams live output into `subagent_id`'s dedicated 64 KiB [`crate::log_ring::LogRingBuffer`] (`L72.E.5`).
    ///
    /// # Errors
    /// Returns [`crate::tools::schedule::HandleError::UnknownTaskId`] if `subagent_id` is not registered.
    pub fn append_log(
        &self,
        subagent_id: &str,
        chunk: &str,
    ) -> Result<u64, crate::tools::schedule::HandleError> {
        let ring = {
            let guard = match self.inner.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard
                .runs
                .get(subagent_id)
                .map(|n| std::sync::Arc::clone(&n.log_ring))
                .ok_or_else(|| crate::tools::schedule::HandleError::UnknownTaskId {
                    task_id: subagent_id.to_owned(),
                })?
        };
        Ok(ring.append(chunk))
    }

    /// Slices `subagent_id`'s dedicated 64 KiB [`crate::log_ring::LogRingBuffer`] (`L72.E.5`).
    ///
    /// # Errors
    /// Returns [`crate::tools::schedule::HandleError::UnknownTaskId`] if `subagent_id` is not registered.
    pub fn logs(
        &self,
        subagent_id: &str,
        window: crate::tools::schedule::summary::LogWindow,
    ) -> Result<
        (
            String,
            u64,
            crate::tools::schedule::manage::OutputWindowCompleteness,
        ),
        crate::tools::schedule::HandleError,
    > {
        let resolved = self
            .resolve_subagent_key(subagent_id)
            .unwrap_or_else(|| subagent_id.to_owned());
        let ring = {
            let guard = match self.inner.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard
                .runs
                .get(&resolved)
                .map(|n| std::sync::Arc::clone(&n.log_ring))
                .ok_or_else(|| crate::tools::schedule::HandleError::UnknownTaskId {
                    task_id: subagent_id.to_owned(),
                })?
        };
        let (slice_str, _total_usize, completeness) = ring.slice_window(window);
        Ok((slice_str, ring.total_bytes_written(), completeness))
    }
}
