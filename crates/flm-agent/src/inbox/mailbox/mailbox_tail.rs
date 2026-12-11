//! Submodule `mailbox_tail` extracted from `mailbox.rs` (`L113.B`).

pub(super) use super::*;

/// Directory entry describing an active or recently completed agent/subagent (`L158.A.1`, `L158.A.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AgentDirectoryEntry {
    /// Canonical agent or subagent run identifier (e.g., `"sub_0195f2a100000000"`).
    pub agent_id: String,
    /// Subagent run identifier alias (`sub_<hex>`).
    pub subagent_id: String,
    /// Run identifier alias (`run_id`).
    pub run_id: String,
    /// Trajectory identifier (`traj_<subagent_id>`).
    pub trajectory_id: String,
    /// Unique-per-parent slugified role handle (`"@auditor"`, `"@auditor-2"`).
    pub role_handle: String,
    /// Alias for `role_handle` (`"@auditor"`).
    pub handle: String,
    /// Human-readable role name (`"auditor"`).
    pub role: String,
    /// Parent run identifier, if spawned as a child subagent.
    #[serde(default)]
    pub parent_id: Option<String>,
    /// Active model identifier for this agent.
    pub model_id: String,
    /// Alias for `model_id` (`worker_model`).
    pub worker_model: String,
    /// Lifecycle state (`"running"`, `"parked"`, `"completed"`, `"failed"`, `"cancelled"`).
    pub state: String,
    /// Alias for `state` (`status`).
    pub status: String,
    /// Completed steps count.
    #[serde(default)]
    pub steps_completed: u32,
    /// Maximum allowed steps.
    #[serde(default)]
    pub max_steps: u32,
    /// Elapsed execution time in milliseconds.
    #[serde(default)]
    pub elapsed_ms: u64,
    /// Last activity timestamp in Unix milliseconds.
    #[serde(default)]
    pub last_activity_unix_ms: u64,
    /// Number of unread messages currently queued for this agent.
    #[serde(default)]
    pub unread_inbox_count: usize,
    /// Alias for `unread_inbox_count` (`pending_inbox_count`).
    #[serde(default)]
    pub pending_inbox_count: usize,
}

impl AgentDirectoryEntry {
    /// Creates a new [`AgentDirectoryEntry`] with consistent alias fields (`L158.A.1`, `L158.A.2`).
    #[must_use]
    pub fn new(
        agent_id: impl Into<String>,
        role_handle: impl Into<String>,
        role: impl Into<String>,
        parent_id: Option<String>,
        model_id: impl Into<String>,
        state: impl Into<String>,
        last_activity_unix_ms: u64,
    ) -> Self {
        let id_str = agent_id.into();
        let handle_str = role_handle.into();
        let normalized_handle = if handle_str.starts_with('@') {
            handle_str
        } else {
            format!("@{}", crate::subagent::slugify_role_handle(&handle_str))
        };
        let role_str = role.into();
        let model_str = model_id.into();
        let state_str = state.into();
        let traj_id = if id_str.starts_with("traj_") {
            id_str.clone()
        } else {
            format!("traj_{id_str}")
        };
        Self {
            subagent_id: id_str.clone(),
            run_id: id_str.clone(),
            agent_id: id_str,
            trajectory_id: traj_id,
            handle: normalized_handle.clone(),
            role_handle: normalized_handle,
            role: role_str,
            parent_id,
            worker_model: model_str.clone(),
            model_id: model_str,
            status: state_str.clone(),
            state: state_str,
            steps_completed: 0,
            max_steps: 16,
            elapsed_ms: 0,
            last_activity_unix_ms,
            unread_inbox_count: 0,
            pending_inbox_count: 0,
        }
    }
}

/// Strips canonical agent/run/trajectory prefixes (`sub_`, `agent_`, `run_`, `conv_`, `traj_`)
/// and hyphens for uniform handle resolution across tools (`L158.A.2`).
#[must_use]
pub fn normalize_agent_core_id(raw: &str) -> String {
    let mut s = raw.trim();
    for prefix in [
        "traj_sub_",
        "conv_sub_",
        "run_sub_",
        "agent_sub_",
        "sub_",
        "agent_",
        "run_",
        "conv_",
        "traj_",
    ] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest;
            break;
        }
    }
    s.chars()
        .filter(|c| *c != '-')
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

impl AgentMailboxHub {
    /// Sets the active model identifier used as the default `sender_model_id` (`L158.A.1`).
    #[must_use]
    pub fn with_active_model_id(self, model_id: impl Into<String>) -> Self {
        self.set_active_model_id(model_id);
        self
    }

    /// Updates the active model identifier for this mailbox hub (`L158.A.1`).
    pub fn set_active_model_id(&self, model_id: impl Into<String>) {
        let model = model_id.into();
        if !model.trim().is_empty() {
            self.lock_inner().active_model_id = model;
        }
    }

    /// Returns the currently configured active model identifier (`L158.A.1`).
    #[must_use]
    pub fn active_model_id(&self) -> String {
        self.lock_inner().active_model_id.clone()
    }

    /// Resolves the authentic `sender_model_id` for `sender_id` from the agent directory,
    /// trajectory records, or active model context (`L158.A.1`).
    #[must_use]
    pub fn resolve_sender_model_id(&self, sender_id: &str) -> String {
        if let Some(ctx_model) = crate::tool_outcome::current_tool_ctx()
            .and_then(|ctx| ctx.run_id)
            .and_then(|rid| {
                let guard = self.lock_inner();
                guard
                    .agent_directory
                    .get(&rid)
                    .map(|e| e.model_id.clone())
                    .or_else(|| {
                        guard
                            .trajectories
                            .get(&rid)
                            .map(|t| t.active_model_id.clone())
                    })
            })
            .filter(|m| !m.is_empty())
        {
            return ctx_model;
        }
        let active_model = {
            let guard = self.lock_inner();
            let canonical = Self::resolve_recipient_in_state(&guard, sender_id, None)
                .unwrap_or_else(|| sender_id.to_owned());
            if let Some(entry) = guard
                .agent_directory
                .get(&canonical)
                .or_else(|| guard.agent_directory.get(sender_id))
                && !entry.model_id.is_empty()
            {
                return entry.model_id.clone();
            }
            if let Some(traj) = guard
                .trajectories
                .get(&canonical)
                .or_else(|| guard.trajectories.get(sender_id))
                && !traj.active_model_id.is_empty()
            {
                return traj.active_model_id.clone();
            }
            guard.active_model_id.clone()
        };
        if !active_model.is_empty() {
            return active_model;
        }
        DEFAULT_ACTIVE_MODEL_ID.to_owned()
    }

    /// Registers an [`AgentDirectoryEntry`] and its `@<role>` handle in the mailbox directory (`L158.A.1`, `L158.A.2`).
    #[must_use]
    pub fn register_agent(&self, mut entry: AgentDirectoryEntry) -> String {
        let mut guard = self.lock_inner();
        let role_handle = if entry.role_handle.trim().is_empty() {
            Self::assign_role_handle_locked(
                &mut guard,
                entry.parent_id.as_deref(),
                &entry.role,
                &entry.agent_id,
            )
        } else {
            let h = if entry.role_handle.starts_with('@') {
                entry.role_handle.clone()
            } else {
                format!(
                    "@{}",
                    crate::subagent::slugify_role_handle(&entry.role_handle)
                )
            };
            Self::bind_role_handle_locked(
                &mut guard,
                entry.parent_id.as_deref(),
                &h,
                &entry.agent_id,
            );
            h
        };
        entry.role_handle.clone_from(&role_handle);
        entry.handle.clone_from(&role_handle);
        guard.agent_directory.insert(entry.agent_id.clone(), entry);
        role_handle
    }

    /// Registers a spawned subagent and assigns a unique-per-parent `@<role>` handle (`L158.A.2`).
    pub fn register_subagent(
        &self,
        agent_id: impl Into<String>,
        parent_id: Option<String>,
        role: impl Into<String>,
        model_id: impl Into<String>,
        started_at_ms: u64,
    ) -> AgentDirectoryEntry {
        let (id_str, role_str, model_str) = (agent_id.into(), role.into(), model_id.into());
        let mut guard = self.lock_inner();
        let role_handle = if let Some(existing) = guard.agent_directory.get(&id_str) {
            existing.role_handle.clone()
        } else {
            Self::assign_role_handle_locked(&mut guard, parent_id.as_deref(), &role_str, &id_str)
        };
        let entry = AgentDirectoryEntry::new(
            id_str.clone(),
            role_handle,
            role_str,
            parent_id,
            model_str,
            "running",
            started_at_ms,
        );
        guard.agent_directory.insert(id_str, entry.clone());
        entry
    }

    /// Registers a spawned subagent with a pre-computed `@<role>` handle (`L158.A.2`).
    #[must_use]
    pub fn register_subagent_with_handle(
        &self,
        agent_id: &str,
        role_handle: &str,
        parent_id: Option<String>,
        role: &str,
        model_id: &str,
        started_at_ms: u64,
    ) -> AgentDirectoryEntry {
        let mut guard = self.lock_inner();
        Self::bind_role_handle_locked(&mut guard, parent_id.as_deref(), role_handle, agent_id);
        let entry = AgentDirectoryEntry::new(
            agent_id,
            role_handle,
            role,
            parent_id,
            model_id,
            "running",
            started_at_ms,
        );
        guard
            .agent_directory
            .insert(agent_id.to_owned(), entry.clone());
        entry
    }

    /// Updates the lifecycle state of `agent_id` in the mailbox directory (`L158.A.1`).
    pub fn update_agent_state(&self, agent_id: &str, state: impl Into<String>, now_ms: u64) {
        let state_str = state.into();
        let mut guard = self.lock_inner();
        if let Some(entry) = guard.agent_directory.get_mut(agent_id) {
            entry.state.clone_from(&state_str);
            entry.status = state_str;
            if now_ms > 0 {
                entry.last_activity_unix_ms = now_ms.max(entry.last_activity_unix_ms);
            }
        }
    }

    fn assign_role_handle_locked(
        guard: &mut MailboxHubState,
        parent_id: Option<&str>,
        raw_role: &str,
        agent_id: &str,
    ) -> String {
        let base_slug = crate::subagent::slugify_role_handle(raw_role);
        let parent_key = parent_id.unwrap_or("root").to_owned();
        let count = guard
            .role_counts_by_parent
            .entry((parent_key, base_slug.clone()))
            .or_insert(0);
        *count = count.saturating_add(1);
        let seq = *count;
        let handle = if seq <= 1 {
            format!("@{base_slug}")
        } else {
            format!("@{base_slug}-{seq}")
        };
        Self::bind_role_handle_locked(guard, parent_id, &handle, agent_id);
        handle
    }

    pub(super) const fn budget_guard(&self) -> &ToolOutputBudgetGuard {
        &self.budget_guard
    }

    pub(super) fn bind_role_handle_locked(
        guard: &mut MailboxHubState,
        parent_id: Option<&str>,
        role_handle: &str,
        agent_id: &str,
    ) {
        let at_key = if role_handle.starts_with('@') {
            role_handle.to_ascii_lowercase()
        } else {
            format!("@{}", role_handle.to_ascii_lowercase())
        };
        let bare_key = at_key.trim_start_matches('@').to_owned();
        if let Some(pid) = parent_id {
            guard
                .parent_role_handles
                .insert((pid.to_owned(), at_key.clone()), agent_id.to_owned());
            guard
                .parent_role_handles
                .insert((pid.to_owned(), bare_key.clone()), agent_id.to_owned());
        }
        guard
            .role_handles
            .entry(at_key)
            .or_insert_with(|| agent_id.to_owned());
        guard
            .role_handles
            .entry(bare_key)
            .or_insert_with(|| agent_id.to_owned());
    }

    /// Resolves `@<role>`, `<role>`, `sub_<hex>`, `agent_<id>`, `run_<id>`, `conv_<id>`, or `<uuid>`
    /// to a canonical target agent/run identifier (`L158.A.2`).
    #[must_use]
    pub fn resolve_recipient(&self, raw: &str) -> Option<String> {
        Self::resolve_recipient_in_state(&self.lock_inner(), raw, None)
    }

    /// Resolves a recipient handle scoped to an optional `parent_id` (`L158.A.2`).
    #[must_use]
    pub fn resolve_recipient_for_parent(
        &self,
        raw: &str,
        parent_id: Option<&str>,
    ) -> Option<String> {
        Self::resolve_recipient_in_state(&self.lock_inner(), raw, parent_id)
    }

    pub(super) fn resolve_recipient_in_state(
        state: &MailboxHubState,
        raw: &str,
        parent_id: Option<&str>,
    ) -> Option<String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        if trimmed.eq_ignore_ascii_case("parent") || trimmed.eq_ignore_ascii_case("@parent") {
            let pid = parent_id.map(str::trim).filter(|s| !s.is_empty())?;
            if let Some(entry) = state.agent_directory.get(pid)
                && let Some(ref p) = entry.parent_id
            {
                return Some(p.clone());
            }
            if let Some(traj) = state.trajectories.get(pid)
                && let Some(ref p) = traj.parent_trajectory_id
            {
                return Some(p.clone());
            }
            return None;
        }
        if state.agent_directory.contains_key(trimmed) {
            return Some(trimmed.to_owned());
        }
        let lower = trimmed.to_ascii_lowercase();
        let at_key = if lower.starts_with('@') {
            format!("@{}", crate::subagent::slugify_role_handle(&lower))
        } else {
            format!("@{}", crate::subagent::slugify_role_handle(trimmed))
        };
        let bare_key = at_key.trim_start_matches('@');
        if let Some(pid) = parent_id {
            if let Some(found) = state
                .parent_role_handles
                .get(&(pid.to_owned(), at_key.clone()))
                .or_else(|| {
                    state
                        .parent_role_handles
                        .get(&(pid.to_owned(), bare_key.to_owned()))
                })
            {
                return Some(found.clone());
            }
            if let Some(shared_parent) = state
                .agent_directory
                .get(pid)
                .and_then(|e| e.parent_id.as_deref())
                && let Some(found) = state
                    .parent_role_handles
                    .get(&(shared_parent.to_owned(), at_key.clone()))
                    .or_else(|| {
                        state
                            .parent_role_handles
                            .get(&(shared_parent.to_owned(), bare_key.to_owned()))
                    })
            {
                return Some(found.clone());
            }
        }
        if let Some(found) = state
            .role_handles
            .get(&at_key)
            .or_else(|| state.role_handles.get(bare_key))
        {
            return Some(found.clone());
        }
        if !bare_key.is_empty() {
            let peer_handles = state.peer_trajectory_handles();
            for (traj_id, handle) in &peer_handles {
                let id_slug = crate::subagent::slugify_role_handle(traj_id);
                if handle.eq_ignore_ascii_case(&at_key) || id_slug == bare_key {
                    return Some(traj_id.clone());
                }
            }
        }
        if trimmed.starts_with('@') {
            return None;
        }
        let core = normalize_agent_core_id(trimmed);
        if !core.is_empty() {
            if let Some(found) = state.role_handles.get(&core) {
                return Some(found.clone());
            }
            for entry in state.agent_directory.values() {
                if normalize_agent_core_id(&entry.agent_id) == core
                    || normalize_agent_core_id(&entry.trajectory_id) == core
                {
                    return Some(entry.agent_id.clone());
                }
            }
            for traj_id in state.trajectories.keys() {
                if traj_id == trimmed || normalize_agent_core_id(traj_id) == core {
                    return Some(traj_id.clone());
                }
            }
        }
        None
    }

    /// Drains all pending messages addressed to `run_id` from `run_queues` (and the attached `AgentInbox` slot if present).
    #[must_use]
    pub fn drain_run_queue(&self, run_id: &str) -> Vec<AgentQueuedMessage> {
        let canonical = self
            .resolve_recipient(run_id)
            .unwrap_or_else(|| run_id.to_owned());
        if let Some(ref inbox) = self.inbox {
            let _drained_slot = inbox.slot_for_run(&canonical).drain();
        }
        self.lock_inner()
            .run_queues
            .remove(&canonical)
            .map_or_else(Vec::new, Vec::from)
    }

    /// Returns the unread inbox message count for `agent_id` (`L158.A.1`).
    #[must_use]
    pub fn unread_inbox_count_for(&self, agent_id: &str) -> usize {
        let mut guard = self.lock_inner();
        let canonical = Self::resolve_recipient_in_state(&guard, agent_id, None)
            .unwrap_or_else(|| agent_id.to_owned());
        let count = Self::unread_count_locked(&mut guard, self.inbox.as_ref(), &canonical);
        drop(guard);
        count
    }

    fn unread_count_locked(
        guard: &mut MailboxHubState,
        inbox: Option<&crate::inbox::AgentInbox>,
        agent_id: &str,
    ) -> usize {
        let hub_run_len = guard.run_queues.get(agent_id).map_or(0, VecDeque::len);
        let hub_traj_len = guard
            .trajectory_queues
            .get(agent_id)
            .map_or(0, VecDeque::len);
        let hub_parent_len = guard.parent_queues.get(agent_id).map_or(0, VecDeque::len);
        if let Some(inb) = inbox {
            let slot_len = match usize::try_from(inb.activity_snapshot(agent_id).queued_messages) {
                Ok(n) => n,
                Err(err) => {
                    tracing::warn!(
                        agent_id,
                        error = %err,
                        "activity snapshot queued_messages exceeded usize bounds; clamping to 0"
                    );
                    0
                }
            };
            if slot_len == 0 && hub_run_len > 0 {
                let _cleared = guard.run_queues.remove(agent_id);
                return hub_traj_len.saturating_add(hub_parent_len);
            }
            return slot_len
                .max(hub_run_len)
                .saturating_add(hub_traj_len)
                .saturating_add(hub_parent_len);
        }
        hub_run_len
            .saturating_add(hub_traj_len)
            .saturating_add(hub_parent_len)
    }

    /// Lists registered agents and peer trajectories in the directory with live unread inbox counts (`L158.A.1`, `L158.A.2`).
    #[must_use]
    pub fn list_agents(&self, include_completed: bool) -> Vec<AgentDirectoryEntry> {
        let mut guard = self.lock_inner();
        let ids: Vec<String> = guard.agent_directory.keys().cloned().collect();
        let mut out = Vec::with_capacity(ids.len().saturating_add(guard.trajectories.len()));
        for id in ids {
            let unread = Self::unread_count_locked(&mut guard, self.inbox.as_ref(), &id);
            if let Some(entry) = guard.agent_directory.get_mut(&id) {
                entry.unread_inbox_count = unread;
                entry.pending_inbox_count = unread;
                let is_active = matches!(
                    entry.state.as_str(),
                    "running" | "parked" | "active" | "idle" | "spawned"
                );
                if include_completed || is_active {
                    out.push(entry.clone());
                }
            }
        }
        let peer_handles = guard.peer_trajectory_handles();
        for (traj_id, handle) in peer_handles {
            let unread = Self::unread_count_locked(&mut guard, self.inbox.as_ref(), &traj_id);
            let Some(traj) = guard.trajectories.get(&traj_id).cloned() else {
                continue;
            };
            let role_label = if traj.title.trim().is_empty() {
                traj.trajectory_id.clone()
            } else {
                traj.title.trim().to_owned()
            };
            let last_ts = traj.turns.last().map_or(0, |t| t.timestamp_ms);
            let mut entry = AgentDirectoryEntry::new(
                traj.trajectory_id.clone(),
                handle,
                role_label,
                traj.parent_trajectory_id,
                if traj.active_model_id.is_empty() {
                    guard.active_model_id.clone()
                } else {
                    traj.active_model_id
                },
                "idle",
                last_ts,
            );
            entry.trajectory_id = traj.trajectory_id;
            let clamped_turns = traj.turns.len().min(MAX_INTROSPECTED_TURNS_PER_TRAJECTORY);
            entry.steps_completed = match u32::try_from(clamped_turns) {
                Ok(n) => n,
                Err(err) => {
                    tracing::warn!(error = %err, "clamped trajectory turn count exceeded u32");
                    0
                }
            };
            entry.unread_inbox_count = unread;
            entry.pending_inbox_count = unread;
            out.push(entry);
        }
        out
    }
}

impl MailboxHubState {
    /// Computes deterministic disambiguated `@<slug>` handles for peer trajectories not already
    /// in `agent_directory`, reserving `@parent` and all active/registered subagent handles (`L158.A.1`).
    pub(crate) fn peer_trajectory_handles(&self) -> Vec<(String, String)> {
        let mut used_handles = std::collections::HashSet::new();
        used_handles.insert("@parent".to_owned());
        for entry in self.agent_directory.values() {
            used_handles.insert(entry.handle.to_ascii_lowercase());
        }
        for key in self.role_handles.keys() {
            if key.starts_with('@') {
                used_handles.insert(key.to_ascii_lowercase());
            }
        }
        let mut out = Vec::new();
        for (tid, traj) in &self.trajectories {
            if tid.starts_with("traj_sub_")
                || self.agent_directory.contains_key(tid)
                || self
                    .agent_directory
                    .values()
                    .any(|e| e.trajectory_id == *tid || e.agent_id == *tid)
            {
                continue;
            }
            let role_label = if traj.title.trim().is_empty() {
                tid.as_str()
            } else {
                traj.title.trim()
            };
            let base_slug = crate::subagent::slugify_role_handle(role_label);
            let mut handle = format!("@{base_slug}");
            let mut suffix = 2_usize;
            while !used_handles.insert(handle.to_ascii_lowercase()) {
                handle = format!("@{base_slug}-{suffix}");
                suffix = suffix.saturating_add(1);
            }
            out.push((tid.clone(), handle));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tool_output_budget_guard_caps_and_warns_with_skipped_bytes() {
        let guard = ToolOutputBudgetGuard {
            max_output_bytes: 512,
        };
        let res = guard.enforce(&"A".repeat(2048));
        assert!(res.was_truncated && res.skipped_bytes > 1000);
        assert!(res.content.contains("bytes have been skipped from output"));
    }

    #[test]
    fn test_specialized_subagent_to_parent_and_peer_trajectory_queues() {
        let hub = AgentMailboxHub::new(ToolOutputBudgetGuard {
            max_output_bytes: 1024,
        });
        let child_env = hub.send_message(
            AgentMessageTarget::SubagentToParent {
                subagent_run_id: "run_child_1".to_owned(),
                parent_run_id: "run_parent_0".to_owned(),
                is_final_report: true,
            },
            "edge0-8b",
            AgentMessagePriority::High,
            "Completed unit test audit in crates/flm-stream.",
        );
        assert_eq!(child_env.id, "amsg_1");
        let parent_msgs = hub.drain_parent_queue("run_parent_0");
        assert_eq!(parent_msgs.len(), 1);
        assert_eq!(parent_msgs[0].sender_model_id, "edge0-8b");

        let peer_env = hub.send_message(
            AgentMessageTarget::ByTrajectoryId {
                from_trajectory_id: "conv_alpha".to_owned(),
                to_trajectory_id: "conv_beta".to_owned(),
            },
            "edge0-35b",
            AgentMessagePriority::Normal,
            "Found the root cause in slots.rs; sharing findings with your trajectory.",
        );
        assert_eq!(peer_env.id, "amsg_2");
        let peer_msgs = hub.drain_trajectory_queue("conv_beta");
        assert_eq!(peer_msgs.len(), 1);
        assert_eq!(peer_msgs[0].sender_model_id, "edge0-35b");
    }

    #[test]
    fn test_cross_trajectory_introspection_grep_models_and_truncation() {
        let hub = AgentMailboxHub::new(ToolOutputBudgetGuard {
            max_output_bytes: 400,
        });
        hub.register_trajectory(IntrospectedTrajectoryRecord {
            trajectory_id: "conv_re_audit".to_owned(),
            parent_trajectory_id: None,
            title: "Audit MoE SlotPool".to_owned(),
            active_model_id: "edge0-35b".to_owned(),
            models_used: vec!["edge0-8b".to_owned(), "edge0-35b".to_owned()],
            turns: vec![
                IntrospectedTurnSlice {
                    turn_index: 0,
                    role: "user".to_owned(),
                    model_id: "edge0-8b".to_owned(),
                    content: "Check MultiChunkSlotPool in slots.rs".to_owned(),
                    timestamp_ms: 1_700_000_000_000,
                },
                IntrospectedTurnSlice {
                    turn_index: 1,
                    role: "assistant".to_owned(),
                    model_id: "edge0-35b".to_owned(),
                    content: format!(
                        "MultiChunkSlotPool allocates 16x128MiB chunks. {}",
                        "X".repeat(1200)
                    ),
                    timestamp_ms: 1_700_000_001_000,
                },
            ],
        });
        let list_out = hub.introspect_list_trajectories(Some("edge0-35b"));
        assert!(list_out.content.contains("conv_re_audit"));
        assert!(
            list_out
                .content
                .contains("models_used=[edge0-8b, edge0-35b]")
        );
        let grep_out = hub.introspect_grep_trajectories("MultiChunkSlotPool", None, None);
        assert!(grep_out.was_truncated && grep_out.content.contains("bytes have been skipped"));
        let slice_out = hub.introspect_read_trajectory_slice("conv_re_audit", 0);
        assert!(slice_out.was_truncated && slice_out.content.contains("bytes have been skipped"));
    }

    #[test]
    fn test_inter_agent_message_model_override_enforces_user_allowed_models() {
        let hub = AgentMailboxHub::new(ToolOutputBudgetGuard::default());
        hub.set_allowed_models(vec!["edge0-8b".to_owned(), "edge0-35b".to_owned()]);
        let target = AgentMessageTarget::ByTrajectoryId {
            from_trajectory_id: "conv_main".to_owned(),
            to_trajectory_id: "conv_worker".to_owned(),
        };
        let ok_msg = hub
            .send_message_with_model(
                target.clone(),
                "edge0-35b",
                Some("edge0-8b".to_owned()),
                AgentMessagePriority::Normal,
                SteerMode::AfterCurrentTool,
                "Please run quick regex scan on crates/flm-engine",
            )
            .expect("edge0-8b is in allowed_models");
        assert_eq!(ok_msg.target_model_override.as_deref(), Some("edge0-8b"));
        let none_msg = hub
            .send_message_with_model(
                target.clone(),
                "edge0-35b",
                None,
                AgentMessagePriority::Normal,
                SteerMode::AfterCurrentTool,
                "Continue with default model",
            )
            .expect("None model override is always allowed");
        assert!(none_msg.target_model_override.is_none());
        let err = hub
            .send_message_with_model(
                target,
                "edge0-35b",
                Some("unauthorized-cloud-70b".to_owned()),
                AgentMessagePriority::Normal,
                SteerMode::AfterCurrentTool,
                "Attempt unauthorized model",
            )
            .unwrap_err();
        assert_eq!(
            err,
            MailboxError::ModelNotAllowedBySettings {
                requested: "unauthorized-cloud-70b".to_owned(),
                allowed: vec!["edge0-8b".to_owned(), "edge0-35b".to_owned()],
            }
        );
    }

    #[tokio::test]
    async fn test_shared_registry_trajectory_and_conversation_search_tools() {
        let registry =
            crate::registry::ToolRegistry::with_builtins(crate::policy::Policy::permissive());
        let exec_ctx = registry.execution_context();
        exec_ctx.mailbox_hub.record_turn(
            "traj_live_01",
            "assistant",
            "edge0-35b",
            "Reasoning: found heap overflow in parse_packet\ngrep {\"query\":\"parse_packet\"}",
        );
        exec_ctx.history_index.add_turn(
            "assistant",
            "Reasoning: found heap overflow in parse_packet",
        );
        let grep_tool = registry
            .get(&crate::types::ToolName::new("grep_trajectories"))
            .expect("grep_trajectories registered");
        let grep_out = grep_tool
            .execute(&serde_json::json!({ "query": "parse_packet" }))
            .await
            .expect("grep_trajectories succeeded");
        assert!(
            grep_out["output"]
                .as_str()
                .unwrap()
                .contains("traj_live_01")
        );
        let conv_tool = registry
            .get(&crate::types::ToolName::new("conversation_search"))
            .expect("conversation_search registered");
        let conv_out = conv_tool
            .execute(&serde_json::json!({ "query": "parse_packet" }))
            .await
            .expect("conversation_search succeeded");
        assert_eq!(conv_out["count"].as_u64(), Some(1));
    }
}
