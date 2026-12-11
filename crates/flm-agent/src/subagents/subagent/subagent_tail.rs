//! Submodule `subagent_tail` extracted from `subagent.rs` (`L113.B`).

pub(super) use super::*;

impl SubagentSupervisor {
    pub(crate) fn lock_inner(&self) -> std::sync::MutexGuard<'_, SupervisorInner> {
        match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "SubagentSupervisor mutex poisoned; recovering");
                poisoned.into_inner()
            }
        }
    }

    /// Creates a new [`SubagentSupervisor`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Connects this supervisor to the shared run-scoped [`crate::inbox::AgentInbox`] (`L72.B.3`, `L72.B.5`).
    #[must_use]
    pub fn with_inbox(mut self, inbox: crate::inbox::AgentInbox) -> Self {
        self.inbox = inbox;
        self
    }

    /// Returns a reference to the canonical [`crate::inbox::AgentInbox`] wired to this supervisor.
    #[must_use]
    pub const fn inbox(&self) -> &crate::inbox::AgentInbox {
        &self.inbox
    }

    /// Attaches an [`crate::backend::InferenceBackend`] used to execute child [`crate::agent_loop::AgentLoop`] runs (`L75.D.2`).
    #[must_use]
    pub fn with_backend(self, backend: Arc<dyn crate::backend::InferenceBackend>) -> Self {
        self.set_backend(backend);
        self
    }

    /// Updates the shared [`crate::backend::InferenceBackend`] used by child subagent runs (`L75.D.2`).
    pub fn set_backend(&self, backend: Arc<dyn crate::backend::InferenceBackend>) {
        let mut guard = self.lock_inner();
        let changed = guard
            .backend
            .as_ref()
            .is_some_and(|prev| !Arc::ptr_eq(prev, &backend));
        guard.backend = Some(backend);
        drop(guard);
        if changed {
            self.clear_warmed_wave_zone0();
        }
    }

    /// Releases any attached [`crate::backend::InferenceBackend`] reference.
    pub fn clear_backend(&self) {
        let mut guard = self.lock_inner();
        let cleared = guard.backend.take().is_some();
        drop(guard);
        if cleared {
            self.clear_warmed_wave_zone0();
        }
    }

    /// Returns the attached [`crate::backend::InferenceBackend`], if configured (`L75.D.2`).
    #[must_use]
    pub fn backend(&self) -> Option<Arc<dyn crate::backend::InferenceBackend>> {
        self.lock_inner().backend.clone()
    }

    /// Connects this supervisor to an [`crate::mailbox::AgentMailboxHub`] so spawned subagent role
    /// handles (`@<role>`) and lifecycle transitions are synchronized automatically (`L158.A.2`).
    #[must_use]
    pub fn with_mailbox_hub(self, hub: crate::mailbox::AgentMailboxHub) -> Self {
        self.set_mailbox_hub(hub);
        self
    }

    /// Sets the [`crate::mailbox::AgentMailboxHub`] synchronized with this supervisor (`L158.A.2`).
    pub fn set_mailbox_hub(&self, hub: crate::mailbox::AgentMailboxHub) {
        self.lock_inner().mailbox_hub = Some(hub);
    }

    /// Returns the attached [`crate::mailbox::AgentMailboxHub`], if configured (`L158.A.2`).
    #[must_use]
    pub fn mailbox_hub(&self) -> Option<crate::mailbox::AgentMailboxHub> {
        self.lock_inner().mailbox_hub.clone()
    }

    /// Returns the assigned `@<role>` handle for `subagent_id`, if registered (`L158.A.2`).
    #[must_use]
    pub fn role_handle_for_run(&self, subagent_id: &str) -> Option<String> {
        self.lock_inner()
            .runs
            .get(subagent_id)
            .map(|n| n.role_handle.clone())
    }

    /// Returns the spawning parent run identifier for `subagent_id`, if registered (`L158.A.1`).
    #[must_use]
    pub fn parent_run_id_for_run(&self, subagent_id: &str) -> Option<String> {
        let trimmed = subagent_id.trim();
        if trimmed.is_empty() {
            return None;
        }
        self.lock_inner()
            .runs
            .get(trimmed)
            .and_then(|n| n.parent_run_id.clone())
    }

    /// Resolves `@<role>`, `<role>`, `sub_<hex>`, `agent_<id>`, `run_<id>`, `conv_<id>`, or `<uuid>`
    /// to a canonical subagent run identifier (`L158.A.2`).
    #[must_use]
    pub fn resolve_subagent_handle(
        &self,
        handle_or_id: &str,
        parent_run_id: Option<&str>,
    ) -> Option<String> {
        let trimmed = handle_or_id.trim();
        if trimmed.is_empty() {
            return None;
        }
        let guard = self.lock_inner();
        if guard.runs.contains_key(trimmed) {
            return Some(trimmed.to_owned());
        }
        let lower = trimmed.to_ascii_lowercase();
        let at_key = if lower.starts_with('@') {
            lower
        } else {
            format!("@{lower}")
        };
        let bare_key = at_key.trim_start_matches('@');
        if let Some(pid) = parent_run_id {
            if let Some(found) = guard
                .parent_handle_to_run_id
                .get(&(pid.to_owned(), at_key.clone()))
                .or_else(|| {
                    guard
                        .parent_handle_to_run_id
                        .get(&(pid.to_owned(), bare_key.to_owned()))
                })
            {
                return Some(found.clone());
            }
            if let Some(shared_parent) =
                guard.runs.get(pid).and_then(|n| n.parent_run_id.as_deref())
                && let Some(found) = guard
                    .parent_handle_to_run_id
                    .get(&(shared_parent.to_owned(), at_key.clone()))
                    .or_else(|| {
                        guard
                            .parent_handle_to_run_id
                            .get(&(shared_parent.to_owned(), bare_key.to_owned()))
                    })
            {
                return Some(found.clone());
            }
        }
        let shared_parent = parent_run_id
            .and_then(|pid| guard.runs.get(pid))
            .and_then(|n| n.parent_run_id.as_deref());
        let matches_caller_scope = |candidate_run_id: &str| -> bool {
            let Some(pid) = parent_run_id
                .map(str::trim)
                .filter(|s| !s.is_empty() && *s != "app_root")
            else {
                return true;
            };
            let Some(node) = guard.runs.get(candidate_run_id) else {
                return true;
            };
            match node.parent_run_id.as_deref() {
                None | Some("app_root") => true,
                Some(owner) => owner == pid || shared_parent == Some(owner),
            }
        };
        if let Some(found) = guard
            .handle_to_run_id
            .get(&at_key)
            .or_else(|| guard.handle_to_run_id.get(bare_key))
            && matches_caller_scope(found)
        {
            return Some(found.clone());
        }
        let stripped = crate::mailbox::normalize_agent_core_id(trimmed);
        if !stripped.is_empty() {
            for (run_id, node) in &guard.runs {
                if node.parent_run_id.is_some()
                    && matches_caller_scope(run_id)
                    && (crate::mailbox::normalize_agent_core_id(run_id) == stripped
                        || slugify_role_handle(&node.role) == bare_key)
                {
                    return Some(run_id.clone());
                }
            }
        }
        None
    }

    /// Attaches a parent [`crate::registry::ToolRegistry`] template so spawned child subagents
    /// inherit custom and MCP tools (`L126.B.1`).
    #[must_use]
    pub fn with_parent_registry(self, registry: crate::registry::ToolRegistry) -> Self {
        self.set_parent_registry(registry);
        self
    }

    /// Updates the parent [`crate::registry::ToolRegistry`] template inherited by child subagents (`L126.B.1`).
    pub fn set_parent_registry(&self, registry: crate::registry::ToolRegistry) {
        self.lock_inner().parent_registry = Some(registry);
    }

    /// Returns the configured parent [`crate::registry::ToolRegistry`] template, if any (`L126.B.1`).
    #[must_use]
    pub fn parent_registry(&self) -> Option<crate::registry::ToolRegistry> {
        self.lock_inner().parent_registry.clone()
    }

    /// Registers the parent conversation's Zone 0 system prompt and tool schemas so spawned
    /// child subagents inherit `messages[0]` + sorted `tools` and achieve a 100% Zone 0 prefix hit (`L83.B.5`).
    pub fn set_parent_zone0_prefix(
        &self,
        parent_run_id: impl Into<String>,
        system_prompt: impl Into<String>,
        mut tool_specs: Vec<crate::tool::ToolSpec>,
    ) {
        tool_specs.sort_by(|a, b| a.name.cmp(&b.name));
        let sys_str = system_prompt.into();
        let mut guard = self.lock_inner();
        guard.default_zone0 = Some((sys_str.clone(), tool_specs.clone()));
        guard
            .parent_zone0
            .insert(parent_run_id.into(), (sys_str, tool_specs));
    }

    /// Builder variant of [`Self::set_parent_zone0_prefix`] (`L83.B.5`).
    #[must_use]
    pub fn with_parent_zone0_prefix(
        self,
        parent_run_id: impl Into<String>,
        system_prompt: impl Into<String>,
        tool_specs: Vec<crate::tool::ToolSpec>,
    ) -> Self {
        self.set_parent_zone0_prefix(parent_run_id, system_prompt, tool_specs);
        self
    }

    /// Attaches an [`crate::agent_loop::YieldHandler`] used to demote parent sessions while child subagents execute (`L83.B.5`).
    #[must_use]
    pub fn with_yield_handler(self, handler: Arc<dyn crate::agent_loop::YieldHandler>) -> Self {
        self.set_yield_handler(handler);
        self
    }

    /// Sets the [`crate::agent_loop::YieldHandler`] on this supervisor (`L83.B.5`).
    pub fn set_yield_handler(&self, handler: Arc<dyn crate::agent_loop::YieldHandler>) {
        self.lock_inner().yield_handler = Some(handler);
    }

    /// Maps a parent run ID to a strongly-typed [`crate::types::SessionId`] (`L83.B.5`).
    pub fn set_parent_session_id(
        &self,
        parent_run_id: impl Into<String>,
        session_id: crate::types::SessionId,
    ) {
        self.lock_inner()
            .parent_session_ids
            .insert(parent_run_id.into(), session_id);
    }

    /// Builder variant of [`Self::set_parent_session_id`] (`L83.B.5`).
    #[must_use]
    pub fn with_parent_session_id(
        self,
        parent_run_id: impl Into<String>,
        session_id: crate::types::SessionId,
    ) -> Self {
        self.set_parent_session_id(parent_run_id, session_id);
        self
    }

    /// Registers and schedules a subagent task in [`crate::inbox::AsyncToolRuntime`].
    ///
    /// Builds its child [`crate::agent_loop::AgentLoop`] and schedules it on
    /// [`crate::ownership::TaskOwnershipTree::spawn_owned`] with `TerminalDeliveryGuard`
    /// delivering `SubagentReported` into [`crate::inbox::AgentInbox`] (`L75.D.2`, `L80.I.2`).
    #[must_use]
    pub fn spawn_subagent(
        &self,
        runtime: &crate::inbox::AsyncToolRuntime,
        request: SubagentSpawnRequest,
    ) -> (
        crate::durable::AsyncTaskId,
        crate::durable::SubagentRunId,
        CancellationToken,
        String,
    ) {
        self.spawn_subagent_with_policy(runtime, request, None)
    }

    /// Registers a root orchestrator run and returns its root [`CancellationToken`].
    pub fn register_root_run(&self, run_id: impl Into<String>) -> CancellationToken {
        let token = CancellationToken::new();
        let mut guard = self.lock_inner();
        guard.runs.insert(
            run_id.into(),
            SupervisedRunNode::orchestrator(token.clone()),
        );
        drop(guard);
        token
    }

    /// Spawns a child subagent with a `fast_rands`-generated [`crate::durable::SubagentRunId`] (`sub_<16-hex>`)
    /// and a dedicated 64 KiB [`crate::log_ring::LogRingBuffer`] (`L72.E.5`).
    #[must_use]
    pub fn spawn_subagent_compact(
        &self,
        parent_run_id: impl Into<String>,
        role: impl Into<String>,
        model_tier: impl Into<ResolvedModelId>,
        started_at_ms: u64,
    ) -> (
        crate::durable::SubagentRunId,
        CancellationToken,
        String,
        Arc<crate::log_ring::LogRingBuffer>,
    ) {
        let sub_id = crate::durable::SubagentRunId::random_hex16();
        let ring = Arc::new(crate::log_ring::LogRingBuffer::new());
        let (tok, identity) = self.spawn_subagent_run_with_ring(
            sub_id.as_str(),
            parent_run_id,
            role,
            model_tier,
            started_at_ms,
            Arc::clone(&ring),
        );
        (sub_id, tok, identity, ring)
    }

    /// Spawns a child subagent under `parent_run_id`, creating a child [`CancellationToken`]
    /// and rendering its `<subagent_identity>` system prompt block.
    #[must_use]
    pub fn spawn_subagent_run(
        &self,
        subagent_id: impl Into<String>,
        parent_run_id: impl Into<String>,
        role: impl Into<String>,
        model_tier: impl Into<ResolvedModelId>,
    ) -> (CancellationToken, String) {
        let ring = Arc::new(crate::log_ring::LogRingBuffer::new());
        self.spawn_subagent_run_with_ring(subagent_id, parent_run_id, role, model_tier, 0, ring)
    }

    /// Spawns a child subagent under `parent_run_id` sharing the provided 64 KiB [`crate::log_ring::LogRingBuffer`] (`L72.E.5`).
    #[must_use]
    pub fn spawn_subagent_run_with_ring(
        &self,
        subagent_id: impl Into<String>,
        parent_run_id: impl Into<String>,
        role: impl Into<String>,
        model_tier: impl Into<ResolvedModelId>,
        started_at_ms: u64,
        log_ring: Arc<crate::log_ring::LogRingBuffer>,
    ) -> (CancellationToken, String) {
        let subagent_id = subagent_id.into();
        let parent_run_id = parent_run_id.into();
        let role = role.into();
        let resolved_model_id: ResolvedModelId = model_tier.into();

        let identity_prompt = render_subagent_identity_prompt(
            &subagent_id,
            &role,
            &parent_run_id,
            resolved_model_id.as_str(),
        );

        let mut guard = self.lock_inner();

        let parent_token = guard
            .runs
            .entry(parent_run_id.clone())
            .or_insert_with(|| SupervisedRunNode::orchestrator(CancellationToken::new()))
            .cancel_token
            .clone();

        if let Some(parent_node) = guard.runs.get_mut(&parent_run_id)
            && !parent_node.children.contains(&subagent_id)
        {
            parent_node.children.push(subagent_id.clone());
        }

        let role_handle = if let Some(existing) = guard.runs.get(&subagent_id) {
            existing.role_handle.clone()
        } else {
            let base_slug = slugify_role_handle(&role);
            let count = guard
                .role_counts_by_parent
                .entry((parent_run_id.clone(), base_slug.clone()))
                .or_insert(0);
            *count = count.saturating_add(1);
            let seq = *count;
            if seq <= 1 {
                format!("@{base_slug}")
            } else {
                format!("@{base_slug}-{seq}")
            }
        };
        let bare_handle = role_handle.trim_start_matches('@').to_owned();
        guard.parent_handle_to_run_id.insert(
            (parent_run_id.clone(), role_handle.clone()),
            subagent_id.clone(),
        );
        guard.parent_handle_to_run_id.insert(
            (parent_run_id.clone(), bare_handle.clone()),
            subagent_id.clone(),
        );
        guard
            .handle_to_run_id
            .entry(role_handle.clone())
            .or_insert_with(|| subagent_id.clone());
        guard
            .handle_to_run_id
            .entry(bare_handle)
            .or_insert_with(|| subagent_id.clone());

        let child_token = parent_token.child_token();
        let mut node = SupervisedRunNode::new(
            Some(parent_run_id.clone()),
            role.clone(),
            resolved_model_id.clone(),
            started_at_ms,
            identity_prompt.clone(),
            child_token.clone(),
            log_ring,
        );
        node.role_handle.clone_from(&role_handle);
        let hub_opt = guard.mailbox_hub.clone();
        guard.runs.insert(subagent_id.clone(), node);
        drop(guard);

        if let Some(hub) = hub_opt {
            let _entry = hub.register_subagent_with_handle(
                &subagent_id,
                &role_handle,
                Some(parent_run_id),
                &role,
                resolved_model_id.as_str(),
                started_at_ms,
            );
        }

        (child_token, identity_prompt)
    }

    /// Spawns an asynchronous subagent task wrapped in a [`crate::delivery_guard::TerminalDeliveryGuard`] (`L72.B.5`).
    pub fn spawn_subagent_future<F>(
        &self,
        subagent_id: crate::durable::SubagentRunId,
        parent_run_id: impl Into<String>,
        role: impl Into<String>,
        model_tier: impl Into<ResolvedModelId>,
        future: F,
    ) where
        F: Future<Output = Result<String, String>> + Send + 'static,
    {
        let parent_id_str = parent_run_id.into();
        let role_str = role.into();
        let (cancel_token, _identity_prompt) = self.spawn_subagent_run(
            subagent_id.as_str(),
            parent_id_str.clone(),
            role_str.clone(),
            model_tier,
        );
        let committed = self
            .lock_inner()
            .runs
            .get(subagent_id.as_str())
            .map_or_else(
                || Arc::new(AtomicBool::new(false)),
                |n| Arc::clone(&n.committed),
            );
        let delivery_guard = crate::delivery_guard::TerminalDeliveryGuard::new(
            self.inbox.clone(),
            parent_id_str,
            crate::durable::AsyncHandle::Subagent(subagent_id),
            role_str,
            committed,
        );
        crate::ownership::spawn_background_owned(
            None,
            crate::ownership::AsyncTaskKind::Subagent,
            async move {
                tokio::select! {
                    () = cancel_token.cancelled() => {
                        let _receipt = delivery_guard.complete(
                            crate::delivery_guard::TerminalOutcome::Cancelled {
                                by: crate::delivery_guard::CancellationReason::ExplicitCancel,
                            },
                            crate::types::UnixTimestampMs::from_raw(0),
                        );
                    }
                    res = future => {
                        let outcome = match res {
                            Ok(summary) => crate::delivery_guard::TerminalOutcome::Completed { output: summary },
                            Err(error) => crate::delivery_guard::TerminalOutcome::Failed { error },
                        };
                        let _receipt = delivery_guard.complete(
                            outcome,
                            crate::types::UnixTimestampMs::from_raw(0),
                        );
                    }
                }
            },
        );
    }

    /// Records a subagent completion handoff via `report_to_parent` and delivers the structured
    /// [`SubagentCompletedEvent`] through [`crate::delivery_guard::TerminalDeliveryGuard`] into [`crate::inbox::AgentInbox`].
    ///
    /// # Errors
    /// Returns an error string if `subagent_id` is unknown.
    pub fn record_report_to_parent(
        &self,
        subagent_id: &str,
        args: ReportToParentArgs,
    ) -> Result<SubagentCompletedEvent, String> {
        let (event, parent_run_id, role, committed) = {
            let mut guard = self.lock_inner();
            let node = guard
                .runs
                .get_mut(subagent_id)
                .ok_or_else(|| format!("unknown subagent run_id '{subagent_id}'"))?;

            let parent_run_id = node
                .parent_run_id
                .clone()
                .unwrap_or_else(|| "root".to_owned());
            let role = node.role.clone();
            let committed = Arc::clone(&node.committed);
            node.status = Some(args.status);

            let event = SubagentCompletedEvent {
                subagent_id: subagent_id.to_owned(),
                parent_run_id: parent_run_id.clone(),
                role: role.clone(),
                status: args.status,
                summary: args.summary,
                key_findings: args.key_findings,
                modified_files: args.modified_files,
                artifacts: args.artifacts,
                final_taint: node.final_taint,
            };
            drop(guard);
            (event, parent_run_id, role, committed)
        };

        let sub_id = canonical_subagent_handle_id(subagent_id);
        let delivery_guard = crate::delivery_guard::TerminalDeliveryGuard::new(
            self.inbox.clone(),
            parent_run_id,
            crate::durable::AsyncHandle::Subagent(sub_id),
            role,
            committed,
        );
        let outcome = crate::delivery_guard::TerminalOutcome::SubagentCompleted {
            event: Box::new(event.clone()),
        };
        let receipt = delivery_guard.complete(outcome, crate::types::UnixTimestampMs::from_raw(0));
        self.record_completion_event_inner(subagent_id, receipt.msg_id.len(), event.clone());

        Ok(event)
    }

    pub(super) fn record_completion_event_inner(
        &self,
        target_id: &str,
        msg_id_len: usize,
        event: SubagentCompletedEvent,
    ) {
        let mut guard = self.lock_inner();
        let msg_len_u64 = match u64::try_from(msg_id_len) {
            Ok(v) => v,
            Err(err) => {
                tracing::debug!(error = %err, "receipt.msg_id.len() overflowed u64");
                1
            }
        };
        guard.completion_seq = guard.completion_seq.saturating_add(1).max(msg_len_u64);
        let seq = guard.completion_seq;
        if let Some(node) = guard.runs.get_mut(target_id) {
            node.completed_event = Some((seq, event));
        }
    }

    /// Monotonically escalates the recorded 5-tier [`crate::taint::TurnTaint`] for `subagent_id`.
    pub fn escalate_run_final_taint(&self, subagent_id: &str, taint: crate::taint::TurnTaint) {
        if !taint.is_tainted() {
            return;
        }
        let resolved = self
            .resolve_subagent_key(subagent_id)
            .unwrap_or_else(|| subagent_id.to_owned());
        let mut guard = self.lock_inner();
        if let Some(node) = guard.runs.get_mut(&resolved) {
            node.final_taint.escalate(taint);
            if let Some((_seq, ev)) = node.completed_event.as_mut() {
                ev.final_taint.escalate(taint);
            }
        }
    }

    /// Returns the final 5-tier [`crate::taint::TurnTaint`] recorded for `subagent_id`.
    #[must_use]
    pub fn run_final_taint(&self, subagent_id: &str) -> crate::taint::TurnTaint {
        let resolved = self
            .resolve_subagent_key(subagent_id)
            .unwrap_or_else(|| subagent_id.to_owned());
        let guard = self.lock_inner();
        guard
            .runs
            .get(&resolved)
            .map_or(crate::taint::TurnTaint::Trusted, |n| n.final_taint)
    }

    /// Stops `run_id` via its hierarchical [`CancellationToken`] and delivers terminal completion
    /// events through [`crate::delivery_guard::TerminalDeliveryGuard`] into [`crate::inbox::AgentInbox`].
    #[must_use]
    pub fn stop_run(&self, run_id: &str) -> Vec<SubagentCompletedEvent> {
        let mut guard = self.lock_inner();

        let Some(root_node) = guard.runs.get(run_id) else {
            return Vec::new();
        };
        root_node.cancel_token.cancel();

        let mut to_visit = vec![run_id.to_owned()];
        let mut idx = 0;
        while let Some(current_id) = to_visit.get(idx).cloned() {
            idx += 1;
            if let Some(node) = guard.runs.get(&current_id) {
                for child_id in &node.children {
                    if !to_visit.contains(child_id) {
                        to_visit.push(child_id.clone());
                    }
                }
            }
        }

        let mut cancelled_events = Vec::new();
        let mut guard_deliveries = Vec::new();
        for target_id in to_visit {
            if let Some(node) = guard.runs.get_mut(&target_id) {
                node.cancel_token.cancel();
                if node.status.is_none() {
                    node.status = Some(SubagentOutcomeStatus::CancelledByUser);
                    if let Some(parent_id) = node.parent_run_id.clone() {
                        let role_cloned = node.role.clone();
                        let committed_cloned = Arc::clone(&node.committed);
                        let event = SubagentCompletedEvent {
                            subagent_id: target_id.clone(),
                            parent_run_id: parent_id.clone(),
                            role: role_cloned.clone(),
                            status: SubagentOutcomeStatus::CancelledByUser,
                            summary: format!("Subagent '{target_id}' was cancelled by user."),
                            key_findings: Vec::new(),
                            modified_files: Vec::new(),
                            artifacts: Vec::new(),
                            final_taint: node.final_taint,
                        };
                        cancelled_events.push(event.clone());
                        guard_deliveries.push((
                            target_id,
                            parent_id,
                            role_cloned,
                            committed_cloned,
                            event,
                        ));
                    }
                }
            }
        }
        drop(guard);

        for (target_id, parent_id, role, committed, event) in guard_deliveries {
            let sub_id = canonical_subagent_handle_id(&target_id);
            let delivery_guard = crate::delivery_guard::TerminalDeliveryGuard::new(
                self.inbox.clone(),
                parent_id,
                crate::durable::AsyncHandle::Subagent(sub_id),
                role,
                committed,
            );
            let outcome = crate::delivery_guard::TerminalOutcome::SubagentCompleted {
                event: Box::new(event.clone()),
            };
            let receipt =
                delivery_guard.complete(outcome, crate::types::UnixTimestampMs::from_raw(0));
            self.record_completion_event_inner(&target_id, receipt.msg_id.len(), event);
        }

        cancelled_events
    }

    /// Plans uniform subagent wave execution using [`OrchestratorSubagentPlanner`], live
    /// co-residency / in-flight prefill state, and wave-level Zone 0 requirements (`L193.B`).
    #[must_use]
    pub fn plan_subagent_wave(
        &self,
        parent_run_id: &str,
        mode_override: Option<OrchestratorSubagentMode>,
        requested_tier: &SubagentModelTier,
        routed_model_id: &ResolvedModelId,
        has_explicit_model_pin: bool,
        wave_children: &[crate::tools::spawn_subagent_params::ResolvedWaveChildSpec],
    ) -> PlannedSubagentWaveExecution {
        let wave_prompts: Vec<&str> = wave_children.iter().map(|c| c.prompt.as_str()).collect();
        let wave_needs_workspace_tools =
            subagent_child_loop::wave_requests_workspace_or_shell(&wave_prompts);
        let wave_appears_lightweight = is_lightweight_subagent_wave(wave_children);
        let live_state = self.live_orchestrator_state();
        let effective_mode = mode_override.unwrap_or(live_state.default_mode);
        let first_role = wave_children.first().map(|c| c.role.as_str());

        let has_remote_role_pin = !has_explicit_model_pin
            && effective_mode != OrchestratorSubagentMode::ForceSharedPrefill
            && self.has_remote_role_backend(routed_model_id.as_str(), first_role);
        let is_explicit_custom_or_remote = routed_model_id.as_str().starts_with("remote:")
            || has_remote_role_pin
            || (has_explicit_model_pin
                && matches!(
                    requested_tier,
                    SubagentModelTier::Custom(_) | SubagentModelTier::Remote
                )
                && effective_mode != OrchestratorSubagentMode::ForceSharedPrefill);

        if is_explicit_custom_or_remote {
            return self.plan_explicit_custom_or_remote_wave(
                parent_run_id,
                routed_model_id,
                first_role,
                wave_children.len(),
                wave_needs_workspace_tools,
                &live_state,
            );
        }

        let WavePlanningCandidatesSnapshot {
            parent_backend,
            has_any_backend,
            has_parent_zone0,
            est_parent_zone0_tokens,
            parent_tp,
            small_candidate,
        } = self.snapshot_wave_planning_candidates(parent_run_id, &live_state);

        let suffix_tokens_per_child = if wave_children.is_empty() {
            DEFAULT_SUBAGENT_SUFFIX_TOKENS_PER_CHILD
        } else {
            let total_prompt_bytes: usize = wave_children.iter().map(|c| c.prompt.len()).sum();
            let avg_bytes = total_prompt_bytes
                .div_euclid(wave_children.len())
                .saturating_add(160);
            avg_bytes.div_euclid(4).max(32)
        };

        let (small_model_id, small_tier, small_tp, small_can_co_reside, small_backend) =
            match small_candidate {
                Some(info) => {
                    let live_small_tp = info
                        .backend
                        .measured_throughput()
                        .filter(|(pp, tg)| {
                            pp.is_finite() && *pp > 0.0 && tg.is_finite() && *tg > 0.0
                        })
                        .map(|(pp, tg)| SubagentThroughputEstimate::new(pp, tg))
                        .or(info.throughput);
                    (
                        Some(info.model_id),
                        info.tier,
                        live_small_tp,
                        info.can_co_reside_without_eviction,
                        Some(info.backend),
                    )
                }
                None => (None, None, None, false, None),
            };
        let small_cached_prefix_tokens = small_model_id
            .as_deref()
            .map_or(0, |mid| self.cached_zone0_tokens_for_model(mid));
        let small_zone0_prefix_tokens = if small_cached_prefix_tokens > 0 {
            small_cached_prefix_tokens
        } else if est_parent_zone0_tokens > 0 {
            DEFAULT_SUBAGENT_ZONE0_TOKENS
        } else {
            0
        };

        let wave_input = OrchestratorSubagentWaveInput {
            mode: effective_mode,
            requested_tier: requested_tier.clone(),
            wave_size: wave_children.len().max(1),
            wave_appears_lightweight,
            zone0_prefix_tokens: est_parent_zone0_tokens,
            small_zone0_prefix_tokens,
            parent_cached_prefix_tokens: live_state.parent_cached_prefix_tokens,
            small_cached_prefix_tokens,
            suffix_tokens_per_child,
            expected_decode_tokens_per_child: DEFAULT_SUBAGENT_DECODE_TOKENS_PER_CHILD,
            parent_throughput: parent_tp,
            small_model_id,
            small_tier,
            small_throughput: small_tp,
            small_can_co_reside_without_eviction: small_can_co_reside,
            in_flight_agent_count: live_state.in_flight_agent_count,
            remaining_prefill_tokens: live_state.remaining_prefill_tokens,
            coalesce_in_flight_prefill: live_state.coalesce_in_flight_prefill,
        };
        let decision = OrchestratorSubagentPlanner::plan_wave(&wave_input);

        match &decision.chosen_target {
            OrchestratorTargetChoice::CoResidentSmall { model_id, .. } => {
                let elect_leader = wave_children.len() >= 2
                    && small_backend
                        .as_ref()
                        .is_some_and(|b| subagent_child_loop::is_local_execution(b.as_ref()));
                PlannedSubagentWaveExecution {
                    backend: small_backend,
                    resolved_model_id: ResolvedModelId::new(model_id.clone()),
                    routing_reason: decision.reason,
                    decision,
                    reuse_parent_prefill: false,
                    elect_wave_prefix_leader: elect_leader,
                    wave_needs_workspace_tools,
                    small_cached_prefix_tokens,
                }
            }
            OrchestratorTargetChoice::ReuseParentActive => {
                if !has_any_backend {
                    return PlannedSubagentWaveExecution {
                        backend: None,
                        resolved_model_id: routed_model_id.clone(),
                        routing_reason: crate::model_roster::RoutingReason::AgentRequested,
                        decision,
                        reuse_parent_prefill: true,
                        elect_wave_prefix_leader: false,
                        wave_needs_workspace_tools,
                        small_cached_prefix_tokens,
                    };
                }
                if effective_mode == OrchestratorSubagentMode::Disabled {
                    let (b_opt, rid, reason) = self
                        .resolve_backend_for_model_and_role(routed_model_id.as_str(), first_role);
                    let elect_leader = wave_children.len() >= 2
                        && !has_parent_zone0
                        && b_opt
                            .as_ref()
                            .is_some_and(|b| subagent_child_loop::is_local_execution(b.as_ref()));
                    return PlannedSubagentWaveExecution {
                        backend: b_opt,
                        resolved_model_id: rid,
                        routing_reason: reason,
                        decision,
                        reuse_parent_prefill: true,
                        elect_wave_prefix_leader: elect_leader,
                        wave_needs_workspace_tools,
                        small_cached_prefix_tokens,
                    };
                }
                let effective_parent_mid = live_state
                    .parent_model_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .or_else(|| {
                        parent_backend
                            .as_ref()
                            .map(|b| b.model_id().trim())
                            .filter(|s| !s.is_empty())
                    });
                let resolved_id = match effective_parent_mid {
                    Some(pmid) => ResolvedModelId::new(pmid),
                    None => routed_model_id.clone(),
                };
                let effective_reason = if wave_input.small_model_id.is_none()
                    && matches!(requested_tier, SubagentModelTier::Default)
                    && effective_mode == OrchestratorSubagentMode::Auto
                    && live_state.in_flight_agent_count == 0
                {
                    crate::model_roster::RoutingReason::AgentRequested
                } else {
                    decision.reason
                };
                let elect_leader = wave_children.len() >= 2
                    && !has_parent_zone0
                    && parent_backend
                        .as_ref()
                        .is_some_and(|b| subagent_child_loop::is_local_execution(b.as_ref()));
                PlannedSubagentWaveExecution {
                    backend: parent_backend,
                    resolved_model_id: resolved_id,
                    routing_reason: effective_reason,
                    decision,
                    reuse_parent_prefill: true,
                    elect_wave_prefix_leader: elect_leader,
                    wave_needs_workspace_tools,
                    small_cached_prefix_tokens,
                }
            }
        }
    }

    fn plan_explicit_custom_or_remote_wave(
        &self,
        parent_run_id: &str,
        routed_model_id: &ResolvedModelId,
        first_role: Option<&str>,
        wave_len: usize,
        wave_needs_workspace_tools: bool,
        live_state: &OrchestratorRuntimeState,
    ) -> PlannedSubagentWaveExecution {
        let (backend_opt, resolved_id, reason) =
            self.resolve_backend_for_model_and_role(routed_model_id.as_str(), first_role);
        let guard = self.lock_inner();
        let has_parent_zone0 =
            guard.parent_zone0.contains_key(parent_run_id) || guard.default_zone0.is_some();
        let same_as_parent = match backend_opt.as_ref() {
            Some(b) => {
                if guard.backend.is_none() && live_state.parent_model_id.is_none() {
                    true
                } else {
                    subagent_child_loop::is_same_backend_model(
                        b,
                        guard.backend.as_ref(),
                        live_state.parent_model_id.as_deref(),
                    )
                }
            }
            None => false,
        };
        drop(guard);
        let elect_leader = wave_len >= 2
            && !(same_as_parent && has_parent_zone0)
            && backend_opt
                .as_ref()
                .is_some_and(|b| subagent_child_loop::is_local_execution(b.as_ref()));
        PlannedSubagentWaveExecution {
            backend: backend_opt,
            resolved_model_id: resolved_id,
            routing_reason: reason,
            decision: OrchestratorSubagentWaveDecision {
                chosen_target: OrchestratorTargetChoice::ReuseParentActive,
                reason,
                reuse_parent_prefill: same_as_parent,
                elect_wave_prefix_leader: elect_leader,
                estimated_small_ms: 0,
                estimated_parent_ms: 0,
            },
            reuse_parent_prefill: same_as_parent,
            elect_wave_prefix_leader: elect_leader,
            wave_needs_workspace_tools,
            small_cached_prefix_tokens: 0,
        }
    }

    fn snapshot_wave_planning_candidates(
        &self,
        parent_run_id: &str,
        live_state: &OrchestratorRuntimeState,
    ) -> WavePlanningCandidatesSnapshot {
        let guard = self.lock_inner();
        let parent_backend = guard.backend.clone().or_else(|| {
            live_state.parent_model_id.as_deref().and_then(|pmid| {
                guard
                    .model_backends
                    .get(pmid)
                    .or_else(|| guard.model_backends.get(&pmid.to_ascii_lowercase()))
                    .cloned()
            })
        });
        let has_any_backend = parent_backend.is_some() || !guard.model_backends.is_empty();
        let parent_z0_ref = guard
            .parent_zone0
            .get(parent_run_id)
            .or(guard.default_zone0.as_ref());
        let has_parent_zone0 = parent_z0_ref.is_some();
        let est_parent_zone0_tokens = match parent_z0_ref {
            Some((sys_str, tools)) => {
                let tools_bytes: usize = tools
                    .iter()
                    .map(|t| t.name.len() + t.description.len() + t.parameters_json_arc().len())
                    .sum();
                sys_str
                    .len()
                    .saturating_add(tools_bytes)
                    .div_euclid(4)
                    .max(64)
            }
            None => 0,
        };
        let parent_tp = if let Some(tp) = live_state.parent_throughput {
            tp
        } else if let Some((pp, tg)) = parent_backend
            .as_ref()
            .and_then(|b| b.measured_throughput())
            .filter(|(pp, tg)| pp.is_finite() && *pp > 0.0 && tg.is_finite() && *tg > 0.0)
        {
            SubagentThroughputEstimate::new(pp, tg)
        } else {
            let by_id = live_state
                .parent_model_id
                .as_deref()
                .or_else(|| parent_backend.as_ref().map(|b| b.model_id().trim()))
                .filter(|s| !s.is_empty())
                .and_then(|mid| {
                    guard
                        .throughput_estimates
                        .get(mid)
                        .or_else(|| guard.throughput_estimates.get(&mid.to_ascii_lowercase()))
                        .copied()
                });
            match by_id {
                Some(tp) => tp,
                None => match live_state.parent_tier {
                    Some(slot) => SubagentThroughputEstimate::for_tier_slot(slot),
                    None => SubagentThroughputEstimate::for_tier_slot(
                        flm_common::tiers::ModelTierSlot::Large,
                    ),
                },
            }
        };

        let mut small_candidate: Option<CoResidentBackendInfo> = None;
        for key in ["compact", "tiny", "small", "small_cloud"] {
            if let Some(info) = guard.co_resident_backends.get(key) {
                let same_as_parent = subagent_child_loop::is_same_backend_model(
                    &info.backend,
                    parent_backend.as_ref(),
                    live_state.parent_model_id.as_deref(),
                );
                if !same_as_parent {
                    small_candidate = Some(info.clone());
                    break;
                }
            }
        }
        if small_candidate.is_none() {
            for (key, tier_slot) in [
                ("compact", flm_common::tiers::ModelTierSlot::Small),
                ("tiny", flm_common::tiers::ModelTierSlot::Tiny),
                ("small", flm_common::tiers::ModelTierSlot::Small),
                ("small_cloud", flm_common::tiers::ModelTierSlot::SmallCloud),
            ] {
                if guard.synced_fallback_alias_keys.contains(key) {
                    continue;
                }
                if let Some(cand_b) = guard.model_backends.get(key) {
                    let same_as_parent = subagent_child_loop::is_same_backend_model(
                        cand_b,
                        parent_backend.as_ref(),
                        live_state.parent_model_id.as_deref(),
                    );
                    if !same_as_parent {
                        let raw_mid = cand_b.model_id().trim();
                        let model_id = if raw_mid.is_empty() {
                            key.to_owned()
                        } else {
                            raw_mid.to_owned()
                        };
                        let tp = guard
                            .throughput_estimates
                            .get(&model_id)
                            .or_else(|| {
                                guard
                                    .throughput_estimates
                                    .get(&model_id.to_ascii_lowercase())
                            })
                            .or_else(|| guard.throughput_estimates.get(key))
                            .copied()
                            .or_else(|| Some(SubagentThroughputEstimate::for_tier_slot(tier_slot)));
                        small_candidate = Some(CoResidentBackendInfo {
                            model_id,
                            tier: Some(tier_slot),
                            throughput: tp,
                            can_co_reside_without_eviction: true,
                            backend: Arc::clone(cand_b),
                        });
                        break;
                    }
                }
            }
        }
        drop(guard);
        WavePlanningCandidatesSnapshot {
            parent_backend,
            has_any_backend,
            has_parent_zone0,
            est_parent_zone0_tokens,
            parent_tp,
            small_candidate,
        }
    }
}

struct WavePlanningCandidatesSnapshot {
    parent_backend: Option<Arc<dyn crate::backend::InferenceBackend>>,
    has_any_backend: bool,
    has_parent_zone0: bool,
    est_parent_zone0_tokens: usize,
    parent_tp: SubagentThroughputEstimate,
    small_candidate: Option<CoResidentBackendInfo>,
}
