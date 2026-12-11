#![forbid(unsafe_code)]
//! Sub-agent spawning tool with strictly narrowed capability inheritance (`docs/agent_core.md` §6.2, `L80.I.2`).
//!
//! Enforces the security invariant that a spawned child agent run can NEVER exceed
//! its parent's permission or capability boundary (`child ⊆ parent`), spawning the child
//! under [`crate::subagent::SubagentSupervisor`] (`AsyncTaskKind::Subagent`) and delivering
//! terminal completion through [`crate::delivery_guard::TerminalDeliveryGuard`] into the parent's
//! [`crate::inbox::AgentInbox`].
use std::{collections::HashSet, fmt};

use serde::Deserialize;

use crate::{
    permission::Permission,
    policy::Policy,
    tool::{Tool, ToolError, ToolFuture, ToolSpec},
    tools::visualization::{SubagentTreeNode, SubagentTreePayload, ToolVisualizationPayload},
    types::ToolName,
};

/// Tool name for spawning sub-agents.
pub const TOOL_NAME_SPAWN_SUBAGENT: &str = "spawn_subagent";

/// Legacy constant retained for API compatibility.
pub const SPAWN_SUBAGENT_UNAVAILABLE_DETAIL: &str = "spawn_subagent_supervised";

pub use super::spawn_subagent_params::*;

/// Subagent spawner tool enforcing strict permission narrowing and parent-linked supervision (`L72.B.3`, `L73.D.1`, `L80.I.2`).
pub struct SpawnSubagentTool {
    spec: ToolSpec,
    parent_policy: Policy,
    allowed_permissions: HashSet<Permission>,
    execution_context: crate::delivery_guard::AsyncExecutionContext,
    async_runtime: Option<(crate::inbox::AsyncToolRuntime, String)>,
}

impl fmt::Debug for SpawnSubagentTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpawnSubagentTool")
            .field("spec", &self.spec)
            .field("parent_policy", &self.parent_policy)
            .field("allowed_permissions", &self.allowed_permissions)
            .finish_non_exhaustive()
    }
}

impl SpawnSubagentTool {
    /// Creates a new `SpawnSubagentTool` inheriting permissions from `parent_policy` intersected with `allowed_permissions`.
    #[must_use]
    pub fn new(parent_policy: Policy, allowed_permissions: HashSet<Permission>) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(
            crate::prompts::render_tool_spawn_subagent_description(),
        );

        let execution_context = crate::delivery_guard::AsyncExecutionContext::new(
            crate::delivery_guard::DEFAULT_EXECUTION_CONTEXT_RUN_ID,
        );
        execution_context
            .subagent_supervisor
            .set_mailbox_hub(execution_context.mailbox_hub.clone());

        Self {
            spec,
            parent_policy,
            allowed_permissions,
            execution_context,
            async_runtime: None,
        }
    }

    /// Creates a new `SpawnSubagentTool` with the default desktop policy and read permissions.
    #[must_use]
    pub fn with_default_policy() -> Self {
        Self::new(Policy::default_desktop(), HashSet::from([Permission::Pure]))
    }

    /// Returns a reference to the [`crate::delivery_guard::AsyncExecutionContext`] backing this tool.
    #[must_use]
    pub const fn execution_context(&self) -> &crate::delivery_guard::AsyncExecutionContext {
        &self.execution_context
    }

    /// Attaches the shared [`crate::delivery_guard::AsyncExecutionContext`] so spawned subagents
    /// are registered in both `SubagentSupervisor` and `AsyncToolRuntime` (`L72.B.3`, `L80.I.2`).
    #[must_use]
    pub fn with_execution_context(
        mut self,
        ctx: crate::delivery_guard::AsyncExecutionContext,
    ) -> Self {
        ctx.subagent_supervisor
            .set_mailbox_hub(ctx.mailbox_hub.clone());
        self.execution_context = ctx;
        self
    }

    /// Attaches an [`crate::inbox::AsyncToolRuntime`] and `owner_run_id` so `tools.spawn_subagent(...)`
    /// registers `AsyncTaskKind::Subagent` children linked to `parent_task_id` (`L73.D.1`).
    #[must_use]
    pub fn with_async_runtime(
        mut self,
        runtime: crate::inbox::AsyncToolRuntime,
        owner_run_id: impl Into<String>,
    ) -> Self {
        self.async_runtime = Some((runtime, owner_run_id.into()));
        self
    }

    /// Evaluates requested [`Permission`] capabilities against parent permissions, returning `(granted, refused)`.
    #[must_use]
    pub fn narrow_capabilities(
        &self,
        requested: &[Permission],
    ) -> (Vec<Permission>, Vec<Permission>) {
        let mut granted = Vec::new();
        let mut refused = Vec::new();

        for &perm in requested {
            if self.allowed_permissions.contains(&perm) && !self.parent_policy.deny.contains(&perm)
            {
                if !granted.contains(&perm) {
                    granted.push(perm);
                }
            } else if !refused.contains(&perm) {
                refused.push(perm);
            }
        }

        if granted.is_empty() && requested.is_empty() {
            for perm in crate::permission::DEFAULT_SUBAGENT_PERMISSIONS {
                if self.allowed_permissions.contains(&perm)
                    && !self.parent_policy.deny.contains(&perm)
                {
                    granted.push(perm);
                }
            }
            if granted.is_empty() {
                granted.push(Permission::Pure);
            }
        }

        (granted, refused)
    }

    /// Builds the strictly narrowed child [`Policy`] (`child ⊆ parent`) from `granted_capabilities`.
    #[must_use]
    pub fn build_narrowed_child_policy(&self, granted_capabilities: &[Permission]) -> Policy {
        let mut child_policy = self.parent_policy.clone();
        let mut granted_perms = HashSet::new();
        for &perm in granted_capabilities {
            if self.allowed_permissions.contains(&perm) && !self.parent_policy.deny.contains(&perm)
            {
                granted_perms.insert(perm);
            }
        }
        for perm in crate::permission::ALL_PERMISSIONS {
            if !granted_perms.contains(&perm) {
                child_policy.auto_approve.remove(&perm);
                child_policy.ask.remove(&perm);
                child_policy.deny.insert(perm);
            }
        }
        child_policy
    }
    fn build_wave_union_policy(
        base_child_policy: &Policy,
        wave_children: &[ResolvedWaveChildSpec],
    ) -> Policy {
        let mut union_policy = base_child_policy.clone();
        let all_have_explicit_allowlist = !wave_children.is_empty()
            && wave_children.iter().all(|c| {
                c.allowed_tools
                    .iter()
                    .any(|t| !t.trim().is_empty() && t.trim() != TOOL_NAME_SPAWN_SUBAGENT)
            });
        if all_have_explicit_allowlist {
            for child_spec in wave_children {
                for tool_name in &child_spec.allowed_tools {
                    let trimmed = tool_name.trim();
                    if !trimmed.is_empty() && trimmed != TOOL_NAME_SPAWN_SUBAGENT {
                        let _inserted = union_policy
                            .subagent_allowed_tools
                            .insert(trimmed.to_owned());
                    }
                }
            }
        }
        if let Some(first) = wave_children.first() {
            for denied_name in &first.denied_tools {
                let trimmed = denied_name.trim();
                if !trimmed.is_empty()
                    && wave_children
                        .iter()
                        .all(|c| c.denied_tools.iter().any(|d| d.trim() == trimmed))
                {
                    let _inserted = union_policy
                        .subagent_denied_tools
                        .insert(trimmed.to_owned());
                }
            }
        }
        let _denied_spawn = union_policy
            .subagent_denied_tools
            .insert(TOOL_NAME_SPAWN_SUBAGENT.to_owned());
        union_policy
    }

    async fn prepare_wave_execution_options(
        &self,
        parent_run_id: &str,
        base_child_policy: &Policy,
        wave_children: &[ResolvedWaveChildSpec],
        planned_wave: &crate::subagent::PlannedSubagentWaveExecution,
    ) -> crate::subagent::SubagentWaveExecutionOptions {
        let Some(ref wave_backend) = planned_wave.backend else {
            return crate::subagent::SubagentWaveExecutionOptions {
                reuse_parent_prefill: Some(planned_wave.reuse_parent_prefill),
                wave_needs_workspace_tools: Some(planned_wave.wave_needs_workspace_tools),
                ..Default::default()
            };
        };

        let supervisor = &self.execution_context.subagent_supervisor;
        let can_reuse_warm_single_child = !planned_wave.elect_wave_prefix_leader
            && supervisor.warmed_wave_zone0_count() > 0
            && (!planned_wave.reuse_parent_prefill || !supervisor.has_parent_zone0(parent_run_id));

        if planned_wave.elect_wave_prefix_leader || can_reuse_warm_single_child {
            let wave_union_policy = Self::build_wave_union_policy(base_child_policy, wave_children);
            let wave_needs_messaging =
                crate::subagent::policy_requests_inter_agent_messaging(&wave_union_policy)
                    || wave_children.iter().any(|c| {
                        crate::subagent::wave_requests_inter_agent_messaging(&[c.prompt.as_str()])
                    });
            let (wave_zone0_prompt, wave_zone0_tools) = supervisor
                .build_wave_uniform_zone0_with_messaging(
                    Some(&wave_union_policy),
                    wave_backend.as_ref(),
                    planned_wave.wave_needs_workspace_tools,
                    wave_needs_messaging,
                );
            let effective_model_id = {
                let bid = wave_backend.model_id().trim();
                if bid.is_empty() {
                    planned_wave.resolved_model_id.as_str()
                } else {
                    bid
                }
            };
            let (cache_key, wave_zone0_sid) =
                crate::subagent::SubagentSupervisor::compute_wave_zone0_cache_key_for_backend(
                    effective_model_id,
                    wave_backend.as_ref(),
                    base_child_policy.execution_mode,
                    &wave_zone0_prompt,
                    &wave_zone0_tools,
                );
            if supervisor.is_wave_zone0_warm(&cache_key) {
                return crate::subagent::SubagentWaveExecutionOptions {
                    explicit_backend: Some(std::sync::Arc::clone(wave_backend)),
                    precomputed_zone0: Some((wave_zone0_prompt, wave_zone0_tools)),
                    fork_source_session_id: Some(wave_zone0_sid),
                    wave_zone0_cache_key: Some(cache_key),
                    reuse_parent_prefill: Some(planned_wave.reuse_parent_prefill),
                    wave_needs_workspace_tools: Some(planned_wave.wave_needs_workspace_tools),
                    demote_parent_while_running: None,
                };
            }
            if planned_wave.elect_wave_prefix_leader {
                let warmed_tokens = supervisor
                    .warm_wave_zone0_prefix(
                        wave_backend.as_ref(),
                        &wave_zone0_sid,
                        &wave_zone0_prompt,
                        &wave_zone0_tools,
                        base_child_policy.execution_mode,
                    )
                    .await;
                let warm_key_for_child = if warmed_tokens > 0 {
                    supervisor.mark_wave_zone0_warm(cache_key.clone(), warmed_tokens);
                    Some(cache_key)
                } else {
                    None
                };
                return crate::subagent::SubagentWaveExecutionOptions {
                    explicit_backend: Some(std::sync::Arc::clone(wave_backend)),
                    precomputed_zone0: Some((wave_zone0_prompt, wave_zone0_tools)),
                    fork_source_session_id: Some(wave_zone0_sid),
                    wave_zone0_cache_key: warm_key_for_child,
                    reuse_parent_prefill: Some(planned_wave.reuse_parent_prefill),
                    wave_needs_workspace_tools: Some(planned_wave.wave_needs_workspace_tools),
                    demote_parent_while_running: None,
                };
            }
        }

        crate::subagent::SubagentWaveExecutionOptions {
            explicit_backend: Some(std::sync::Arc::clone(wave_backend)),
            reuse_parent_prefill: Some(planned_wave.reuse_parent_prefill),
            wave_needs_workspace_tools: Some(planned_wave.wave_needs_workspace_tools),
            ..Default::default()
        }
    }

    fn spawn_wave_children(
        &self,
        runtime_ref: &crate::inbox::AsyncToolRuntime,
        parent_run_id: &str,
        base_child_policy: &Policy,
        wave_children: &[ResolvedWaveChildSpec],
        (meta, wave_opts): (
            &SpawnWaveMetadata,
            &crate::subagent::SubagentWaveExecutionOptions,
        ),
        now_ms: u64,
    ) -> Vec<SpawnedChildHandle> {
        let mut spawned_handles = Vec::with_capacity(wave_children.len());
        for child_spec in wave_children {
            let mut child_policy = base_child_policy.clone();
            for tool_name in &child_spec.allowed_tools {
                let trimmed = tool_name.trim();
                if !trimmed.is_empty() && trimmed != TOOL_NAME_SPAWN_SUBAGENT {
                    let _inserted = child_policy
                        .subagent_allowed_tools
                        .insert(trimmed.to_owned());
                }
            }
            for tool_name in &child_spec.denied_tools {
                let trimmed = tool_name.trim();
                if !trimmed.is_empty() {
                    let _inserted = child_policy
                        .subagent_denied_tools
                        .insert(trimmed.to_owned());
                }
            }
            let _denied_spawn = child_policy
                .subagent_denied_tools
                .insert(TOOL_NAME_SPAWN_SUBAGENT.to_owned());

            let (task_id, subagent_id, _child_token, identity_prompt) = self
                .execution_context
                .subagent_supervisor
                .spawn_subagent_with_wave_options(
                    runtime_ref,
                    crate::subagent::SubagentSpawnRequest {
                        parent_run_id: parent_run_id.to_owned(),
                        prompt: child_spec.prompt.clone(),
                        role: child_spec.role.clone(),
                        model_tier: meta.model_tier.clone(),
                        max_steps: child_spec.max_steps,
                        parent_task_id: meta.parent_tid,
                        started_at_ms: now_ms,
                    },
                    Some(child_policy),
                    wave_opts.clone(),
                );
            let role_handle = self
                .execution_context
                .subagent_supervisor
                .role_handle_for_run(subagent_id.as_str())
                .unwrap_or_else(|| {
                    format!(
                        "@{}",
                        crate::subagent::slugify_role_handle(&child_spec.role)
                    )
                });
            self.execution_context.mailbox_hub.record_turn(
                subagent_id.as_str(),
                "user",
                meta.model_tier.as_str(),
                &child_spec.prompt,
            );
            spawned_handles.push((
                task_id,
                subagent_id,
                child_spec.role.clone(),
                role_handle,
                child_spec.max_steps,
                identity_prompt,
            ));
        }
        spawned_handles
    }
}

/// Strongly-typed child subagent receipt in a `spawn_subagent` wave.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SubagentChildOutcome {
    /// Lifecycle status (`"completed"`, `"cancelled"`, or `"spawned"`).
    pub status: String,
    /// Backing async task handle.
    pub task_id: crate::durable::AsyncTaskId,
    /// Subagent run identifier.
    pub subagent_id: crate::durable::SubagentRunId,
    /// Optional parent task identifier.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_task_id: Option<crate::durable::AsyncTaskId>,
    /// Assigned subagent role title.
    pub role: String,
    /// Normalized `@<role>` handle.
    pub role_handle: String,
    /// Alias of [`Self::role_handle`].
    pub handle: String,
    /// Resolved worker model identifier.
    pub model_tier: crate::subagent::ResolvedModelId,
    /// Model routing reason.
    pub routing_reason: crate::model_roster::RoutingReason,
    /// Maximum step budget for the child loop.
    pub max_steps: u32,
    /// Optional completed output text.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
    /// Whether the child terminated with an error or cancellation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_error: Option<bool>,
    /// Granted sandbox permissions.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub granted_capabilities: Vec<Permission>,
    /// Refused sandbox permissions.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub refused_capabilities: Vec<Permission>,
    /// Rendered `<subagent_identity>` prompt header.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub identity_prompt: Option<String>,
    /// Final 5-tier execution taint reached by the child subagent (`L83.C.2`).
    #[serde(default)]
    pub final_taint: crate::taint::TurnTaint,
}

/// Strongly-typed top-level response returned by [`SpawnSubagentTool`] (`spawn_subagent`).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SubagentWaveOutput {
    /// Overall wave status (`"completed"`, `"cancelled"`, `"partial_completed"`, or `"spawned"`).
    pub status: String,
    /// Total number of children in the wave.
    pub wave_size: usize,
    /// Number of completed children (present on `"partial_completed"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completed_count: Option<usize>,
    /// Number of still-running children (present on `"partial_completed"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pending_count: Option<usize>,
    /// Primary/first child async task handle.
    pub task_id: crate::durable::AsyncTaskId,
    /// Primary/first child subagent run identifier.
    pub subagent_id: crate::durable::SubagentRunId,
    /// Parent task identifier, if any.
    pub parent_task_id: Option<crate::durable::AsyncTaskId>,
    /// Primary/first child role title.
    pub role: String,
    /// Primary/first child `@<role>` handle.
    pub role_handle: String,
    /// Alias of [`Self::role_handle`].
    pub handle: String,
    /// Resolved worker model identifier.
    pub model_tier: crate::subagent::ResolvedModelId,
    /// Model routing reason.
    pub routing_reason: crate::model_roster::RoutingReason,
    /// Primary/first child step budget.
    pub max_steps: u32,
    /// Combined or single child output text (present when completed or partially completed).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
    /// Whether any child terminated with an error (present when completed or partially completed).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_error: Option<bool>,
    /// Granted sandbox permissions.
    pub granted_capabilities: Vec<Permission>,
    /// Refused sandbox permissions.
    pub refused_capabilities: Vec<Permission>,
    /// Primary/first child `<subagent_identity>` prompt header.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub identity_prompt: Option<String>,
    /// Monotonic join of all completed child taint levels in the wave (`L83.C.2`).
    #[serde(default)]
    pub final_taint: crate::taint::TurnTaint,
    /// Per-child outcomes in wave spawn order.
    pub children: Vec<SubagentChildOutcome>,
    /// Optional live subagent hierarchy visualization card (`SubagentTreeCard`, `P2-1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visualization: Option<ToolVisualizationPayload>,
}

struct WaveOutputSpec {
    status: &'static str,
    completed_count: Option<usize>,
    pending_count: Option<usize>,
    output: Option<String>,
    is_error: Option<bool>,
    final_taint: crate::taint::TurnTaint,
    children: Vec<SubagentChildOutcome>,
    visualization: Option<ToolVisualizationPayload>,
}

impl SpawnSubagentTool {
    fn build_subagent_tree_visualization(
        &self,
        parent_run_id: &str,
        now_ms: u64,
    ) -> Option<ToolVisualizationPayload> {
        let all = self
            .execution_context
            .subagent_supervisor
            .list_summaries(now_ms);
        if all.is_empty() {
            return None;
        }
        let has_scoped = all.iter().any(|s| s.parent_run_id == parent_run_id);
        let to_u32 = |v: u64, label: &str| {
            u32::try_from(v).unwrap_or_else(|e| {
                tracing::warn!(%e, label, "subagent metric > u32::MAX");
                u32::MAX
            })
        };
        let nodes = all
            .iter()
            .filter(|s| !has_scoped || s.parent_run_id == parent_run_id)
            .map(|s| {
                let (toks, ms) = (
                    to_u32(s.tokens_generated, "tokens"),
                    to_u32(s.elapsed_ms, "elapsed_ms"),
                );
                let tokens_per_sec = if ms > 0 && toks > 0 {
                    f64::from(toks) * 1_000.0 / f64::from(ms)
                } else {
                    0.0
                };
                let mut step_logs: Vec<String> = s
                    .latest_tail
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty())
                    .map(str::to_owned)
                    .collect();
                if let Some(ref tool) = s.last_tool_call {
                    step_logs.push(format!("last_tool: {tool}"));
                }
                SubagentTreeNode {
                    subagent_id: s.run_id.as_str().to_owned(),
                    role: s.role.clone(),
                    model_tier: if s.model_tier.is_empty() {
                        s.model_id.clone()
                    } else {
                        s.model_tier.clone()
                    },
                    status: s.status.clone(),
                    tokens_per_sec,
                    step_logs,
                    can_stop: matches!(s.status.as_str(), "running" | "paused"),
                }
            })
            .collect();
        Some(ToolVisualizationPayload::SubagentTree(
            SubagentTreePayload {
                parent_run_id: parent_run_id.to_owned(),
                nodes,
            },
        ))
    }

    fn build_wave_output_from_handle(
        primary: &SpawnedChildHandle,
        meta: &SpawnWaveMetadata,
        spec: WaveOutputSpec,
    ) -> SubagentWaveOutput {
        let (task_id, subagent_id, role, role_handle, max_steps, identity_prompt) = primary;
        SubagentWaveOutput {
            status: spec.status.to_owned(),
            wave_size: spec.children.len(),
            completed_count: spec.completed_count,
            pending_count: spec.pending_count,
            task_id: *task_id,
            subagent_id: *subagent_id,
            parent_task_id: meta.parent_tid,
            role: role.clone(),
            role_handle: role_handle.clone(),
            handle: role_handle.clone(),
            model_tier: meta.model_tier.clone(),
            routing_reason: meta.routing_reason,
            max_steps: *max_steps,
            output: spec.output,
            is_error: spec.is_error,
            granted_capabilities: meta.granted.clone(),
            refused_capabilities: meta.refused.clone(),
            identity_prompt: Some(identity_prompt.clone()),
            final_taint: spec.final_taint,
            children: spec.children,
            visualization: spec.visualization,
        }
    }
    fn build_spawned_child_outcome(
        handle_tuple: &SpawnedChildHandle,
        meta: &SpawnWaveMetadata,
    ) -> SubagentChildOutcome {
        let (tid, sid, role, role_handle, steps, id_prompt) = handle_tuple;
        SubagentChildOutcome {
            status: "spawned".to_owned(),
            task_id: *tid,
            subagent_id: *sid,
            parent_task_id: None,
            role: role.clone(),
            role_handle: role_handle.clone(),
            handle: role_handle.clone(),
            model_tier: meta.model_tier.clone(),
            routing_reason: meta.routing_reason,
            max_steps: *steps,
            output: None,
            is_error: None,
            granted_capabilities: Vec::new(),
            refused_capabilities: Vec::new(),
            identity_prompt: Some(id_prompt.clone()),
            final_taint: crate::taint::TurnTaint::Trusted,
        }
    }

    async fn wait_for_wave_completion(
        runtime_ref: &crate::inbox::AsyncToolRuntime,
        supervisor: &crate::subagent::SubagentSupervisor,
        spawned_handles: &[SpawnedChildHandle],
        meta: &SpawnWaveMetadata,
        timeout_ms: u64,
    ) -> Option<SubagentWaveOutput> {
        let wait_budget = std::time::Duration::from_millis(timeout_ms);
        let start = flm_common::Instant::now();
        let mut child_outcomes: Vec<Option<SubagentChildOutcome>> =
            vec![None; spawned_handles.len()];

        loop {
            let notified = runtime_ref.task_state_notify().notified();
            tokio::pin!(notified);
            let already_notified = notified.as_mut().enable();
            let mut all_done = true;
            for (idx, (task_id, subagent_id, role, role_handle, max_steps, identity_prompt)) in
                spawned_handles.iter().enumerate()
            {
                if child_outcomes.get(idx).is_some_and(Option::is_some) {
                    continue;
                }
                if let Some(rec) = runtime_ref.task_status(subagent_id.as_str()) {
                    let child_taint = supervisor.run_final_taint(subagent_id.as_str());
                    let resolved_slot = match rec.state {
                        crate::durable::DurableAsyncTaskState::Completed {
                            output_text,
                            is_error,
                            ..
                        } => Some((
                            "completed",
                            Some(output_text),
                            is_error,
                            Some(identity_prompt.clone()),
                        )),
                        crate::durable::DurableAsyncTaskState::Cancelled { .. } => {
                            Some(("cancelled", None, true, None))
                        }
                        _ => {
                            all_done = false;
                            None
                        }
                    };
                    if let Some((status, output, is_error, id_prompt)) = resolved_slot
                        && let Some(slot) = child_outcomes.get_mut(idx)
                    {
                        *slot = Some(SubagentChildOutcome {
                            status: status.to_owned(),
                            task_id: *task_id,
                            subagent_id: *subagent_id,
                            parent_task_id: meta.parent_tid,
                            role: role.clone(),
                            role_handle: role_handle.clone(),
                            handle: role_handle.clone(),
                            model_tier: meta.model_tier.clone(),
                            routing_reason: meta.routing_reason,
                            max_steps: *max_steps,
                            output,
                            is_error: Some(is_error),
                            granted_capabilities: meta.granted.clone(),
                            refused_capabilities: meta.refused.clone(),
                            identity_prompt: id_prompt,
                            final_taint: child_taint,
                        });
                    }
                } else {
                    all_done = false;
                }
            }

            if all_done {
                let resolved_children: Vec<SubagentChildOutcome> =
                    child_outcomes.into_iter().flatten().collect();
                let joined_taint = resolved_children
                    .iter()
                    .fold(crate::taint::TurnTaint::Trusted, |acc, c| {
                        acc.join(c.final_taint)
                    });
                if resolved_children.len() == 1
                    && let Some(first) = resolved_children.first().cloned()
                {
                    let mut out = Self::build_wave_output_from_handle(
                        spawned_handles.first()?,
                        meta,
                        WaveOutputSpec {
                            status: "completed",
                            completed_count: None,
                            pending_count: None,
                            output: first.output,
                            is_error: first.is_error,
                            final_taint: first.final_taint,
                            children: resolved_children,
                            visualization: None,
                        },
                    );
                    out.status = first.status;
                    out.identity_prompt = first.identity_prompt;
                    return Some(out);
                }
                let combined_output = resolved_children
                    .iter()
                    .filter_map(|c| c.output.as_deref())
                    .collect::<Vec<_>>()
                    .join("\n\n");
                let any_error = resolved_children.iter().any(|c| c.is_error == Some(true));
                return Some(Self::build_wave_output_from_handle(
                    spawned_handles.first()?,
                    meta,
                    WaveOutputSpec {
                        status: "completed",
                        completed_count: None,
                        pending_count: None,
                        output: Some(combined_output),
                        is_error: Some(any_error),
                        final_taint: joined_taint,
                        children: resolved_children,
                        visualization: None,
                    },
                ));
            }
            let elapsed = start.elapsed();
            if elapsed >= wait_budget {
                return Self::build_partial_wave_completion(&child_outcomes, spawned_handles, meta);
            }
            if already_notified {
                continue;
            }
            let remaining = wait_budget.saturating_sub(elapsed);
            tokio::select! {
                () = &mut notified => {}
                () = crate::tools::schedule::driver::sleep_for_duration(remaining) => {
                    return Self::build_partial_wave_completion(&child_outcomes, spawned_handles, meta);
                }
            }
        }
    }

    fn default_wave_wait_ms(
        ctx: &crate::delivery_guard::AsyncExecutionContext,
        wave_opts: &crate::subagent::SubagentWaveExecutionOptions,
    ) -> u64 {
        const DEFAULT_FAST_WAVE_WAIT_MS: u64 = 5_000;
        const DEFAULT_LOCAL_WAVE_WAIT_MS: u64 = 180_000;
        let is_real_local = wave_opts
            .explicit_backend
            .clone()
            .or_else(|| ctx.subagent_supervisor.backend())
            .is_some_and(|b| {
                matches!(
                    b.caps().execution_path,
                    crate::backend::ExecutionPath::GpuVulkan
                        | crate::backend::ExecutionPath::WebGpu
                        | crate::backend::ExecutionPath::CpuReference
                )
            });
        if is_real_local {
            DEFAULT_LOCAL_WAVE_WAIT_MS
        } else {
            DEFAULT_FAST_WAVE_WAIT_MS
        }
    }

    fn build_partial_wave_completion(
        child_outcomes: &[Option<SubagentChildOutcome>],
        spawned_handles: &[SpawnedChildHandle],
        meta: &SpawnWaveMetadata,
    ) -> Option<SubagentWaveOutput> {
        let completed_count = child_outcomes.iter().filter(|c| c.is_some()).count();
        if completed_count == 0 {
            return None;
        }
        let pending_count = spawned_handles.len().saturating_sub(completed_count);
        let mut children_list = Vec::with_capacity(spawned_handles.len());
        let mut completed_outputs = Vec::new();
        let mut any_error = false;
        let mut joined_taint = crate::taint::TurnTaint::Trusted;
        for (idx, handle_tuple) in spawned_handles.iter().enumerate() {
            if let Some(Some(done)) = child_outcomes.get(idx) {
                if let Some(out_str) = done.output.as_deref() {
                    completed_outputs.push(out_str.to_owned());
                }
                if done.is_error == Some(true) {
                    any_error = true;
                }
                joined_taint = joined_taint.join(done.final_taint);
                children_list.push(done.clone());
            } else {
                children_list.push(Self::build_spawned_child_outcome(handle_tuple, meta));
            }
        }
        Some(Self::build_wave_output_from_handle(
            spawned_handles.first()?,
            meta,
            WaveOutputSpec {
                status: "partial_completed",
                completed_count: Some(completed_count),
                pending_count: Some(pending_count),
                output: Some(completed_outputs.join("\n\n")),
                is_error: Some(any_error),
                final_taint: joined_taint,
                children: children_list,
                visualization: None,
            },
        ))
    }
}

impl Tool for SpawnSubagentTool {
    fn name(&self) -> &ToolName {
        &self.spec.name
    }

    fn description(&self) -> &str {
        &self.spec.description
    }

    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::ReadLocal
    }

    fn timeout(&self) -> std::time::Duration {
        std::time::Duration::from_secs(310)
    }

    fn replayed_provenance(
        &self,
        result: &serde_json::Value,
    ) -> Option<crate::provenance::Provenance> {
        #[derive(serde::Deserialize)]
        struct ReplayedChildTaintProbe {
            #[serde(default)]
            output: Option<String>,
            #[serde(default)]
            final_taint: Option<crate::taint::TurnTaint>,
        }

        #[derive(serde::Deserialize)]
        struct ReplayedSubagentTaintProbe {
            #[serde(default)]
            status: Option<String>,
            #[serde(default)]
            output: Option<String>,
            #[serde(default)]
            final_taint: Option<crate::taint::TurnTaint>,
            #[serde(default)]
            granted_capabilities: Vec<String>,
            #[serde(default)]
            network_capable: bool,
            #[serde(default)]
            children: Vec<ReplayedChildTaintProbe>,
        }

        const STATUS_SPAWNED: &str = "spawned";
        const STATUS_PARTIAL_COMPLETED: &str = "partial_completed";
        const STATUS_COMPLETED: &str = "completed";

        fn text_contains_taint_markers(text: &str) -> bool {
            text.contains(crate::hardening::UNTRUSTED_QUARANTINE_OPEN_TAG)
                || text.contains(crate::quarantine::TOOL_OUTPUT_QUARANTINE_OPEN_TAG)
                || crate::hardening::has_injection_delimiters(text)
        }

        let probe = match serde_json::from_value::<ReplayedSubagentTaintProbe>(result.clone()) {
            Ok(parsed) => Some(parsed),
            Err(err) => {
                tracing::debug!(?err, "failed to deserialize SubagentWaveOutput taint probe");
                None
            }
        };
        let recorded_final_taint = probe.as_ref().and_then(|p| {
            let mut joined = p.final_taint;
            for child in &p.children {
                if let Some(ct) = child.final_taint {
                    joined = Some(joined.map_or(ct, |acc| acc.join(ct)));
                }
            }
            joined
        });
        if matches!(
            recorded_final_taint,
            Some(
                crate::taint::TurnTaint::UntrustedNetwork
                    | crate::taint::TurnTaint::HostileQuarantined
            )
        ) {
            return Some(crate::provenance::Provenance::Network {
                url: "subagent://tainted_child".to_owned(),
            });
        }
        if recorded_final_taint == Some(crate::taint::TurnTaint::ExternalMcp) {
            return Some(crate::provenance::Provenance::UntrustedMcp {
                server_name: "subagent".to_owned(),
            });
        }
        // Inspect child/wave `output` payloads rather than our own trusted `<subagent_identity>`
        // system header field (falling back to full JSON inspection if untyped/malformed).
        let output_tainted = if let Some(ref p) = probe {
            let has_structured_fields =
                p.status.is_some() || p.final_taint.is_some() || !p.children.is_empty();
            if has_structured_fields {
                p.output.as_deref().is_some_and(text_contains_taint_markers)
                    || p.children
                        .iter()
                        .filter_map(|c| c.output.as_deref())
                        .any(text_contains_taint_markers)
            } else {
                text_contains_taint_markers(&result.to_string())
            }
        } else {
            text_contains_taint_markers(&result.to_string())
        };
        if output_tainted {
            return Some(crate::provenance::Provenance::Network {
                url: "subagent://network_capable".to_owned(),
            });
        }
        let is_untainted_lifecycle_payload = probe.as_ref().is_some_and(|p| {
            (p.status.as_deref() == Some(STATUS_SPAWNED) && p.output.is_none())
                || (matches!(
                    p.status.as_deref(),
                    Some(STATUS_COMPLETED | STATUS_PARTIAL_COMPLETED)
                ) && recorded_final_taint == Some(crate::taint::TurnTaint::Trusted))
        });
        if is_untainted_lifecycle_payload {
            return None;
        }
        let granted_has_network = probe.is_some_and(|p| {
            p.network_capable
                || p.granted_capabilities
                    .iter()
                    .any(|cap| cap.eq_ignore_ascii_case("network"))
        });
        if granted_has_network {
            Some(crate::provenance::Provenance::Network {
                url: "subagent://network_capable".to_owned(),
            })
        } else {
            None
        }
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(async move {
            let parsed_args =
                SpawnSubagentArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
                    name: self.name().clone(),
                    reason: format!("invalid arguments for spawn_subagent: {err}"),
                })?;

            let (requested_tier, wave_children) =
                parsed_args
                    .resolve_wave()
                    .map_err(|reason| ToolError::InvalidArgs {
                        name: self.name().clone(),
                        reason,
                    })?;

            let routed_model_tier = requested_tier
                .route_for_ram_budget(parsed_args.ram_budget_class)
                .map_err(|msg| ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: msg.to_owned(),
                })?;

            let (granted, refused) = self.narrow_capabilities(&parsed_args.requested_capabilities);
            let base_child_policy = self.build_narrowed_child_policy(&granted);

            let parent_tid = parsed_args
                .parent_task_id
                .as_deref()
                .and_then(|s| match crate::durable::AsyncTaskId::parse(s) {
                    Ok(tid) => Some(tid),
                    Err(err) => {
                        tracing::debug!(?err, raw = %s, "failed to parse parent_task_id in spawn_subagent");
                        None
                    }
                });
            let now_ms = self.execution_context.clock.now_ms();

            let (runtime_ref, parent_run_id) = if let Some((rt, owner_run_id)) = &self.async_runtime
            {
                (rt, owner_run_id.clone())
            } else {
                let run_id = crate::tool_outcome::current_tool_ctx()
                    .and_then(|ctx| ctx.run_id)
                    .filter(|id| !id.is_empty())
                    .unwrap_or_else(|| self.execution_context.run_id.clone());
                (&self.execution_context.runtime, run_id)
            };

            let planned_wave = self
                .execution_context
                .subagent_supervisor
                .plan_subagent_wave(
                    &parent_run_id,
                    parsed_args.orchestrator_mode,
                    &requested_tier,
                    &routed_model_tier,
                    parsed_args.has_explicit_model_selection(),
                    &wave_children,
                );

            let should_wait = parsed_args.wait.unwrap_or(wave_children.len() > 1);
            let mut wave_exec_opts = self
                .prepare_wave_execution_options(
                    &parent_run_id,
                    &base_child_policy,
                    &wave_children,
                    &planned_wave,
                )
                .await;
            wave_exec_opts.demote_parent_while_running = Some(should_wait);

            let is_bg = parsed_args.ram_budget_class == Some(RamBudgetClass::BackgroundService);
            let meta = SpawnWaveMetadata {
                model_tier: if planned_wave.resolved_model_id.is_empty() && is_bg {
                    routed_model_tier
                } else {
                    planned_wave.resolved_model_id
                },
                routing_reason: planned_wave.routing_reason,
                parent_tid,
                granted,
                refused,
            };
            let spawned_handles = self.spawn_wave_children(
                runtime_ref,
                &parent_run_id,
                &base_child_policy,
                &wave_children,
                (&meta, &wave_exec_opts),
                now_ms,
            );

            let _snap = self.execution_context.refresh_activity_snapshot(now_ms);
            let default_wait_ms =
                Self::default_wave_wait_ms(&self.execution_context, &wave_exec_opts);

            if should_wait
                && let Some(mut completed_wave) = Self::wait_for_wave_completion(
                    runtime_ref,
                    &self.execution_context.subagent_supervisor,
                    &spawned_handles,
                    &meta,
                    parsed_args.timeout_ms.unwrap_or(default_wait_ms),
                )
                .await
            {
                let post_wait_ms = self.execution_context.clock.now_ms();
                completed_wave.visualization =
                    self.build_subagent_tree_visualization(&parent_run_id, post_wait_ms);
                return serde_json::to_value(completed_wave).map_err(|err| {
                    ToolError::ExecutionFailed {
                        name: self.name().clone(),
                        message: format!("failed serializing SubagentWaveOutput: {err}"),
                    }
                });
            }

            let children_outcomes: Vec<SubagentChildOutcome> = spawned_handles
                .iter()
                .map(|handle_tuple| Self::build_spawned_child_outcome(handle_tuple, &meta))
                .collect();
            let Some(first_handle) = spawned_handles.first() else {
                return Err(ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: "no subagents spawned in wave".to_owned(),
                });
            };
            let visualization = self.build_subagent_tree_visualization(&parent_run_id, now_ms);
            serde_json::to_value(Self::build_wave_output_from_handle(
                first_handle,
                &meta,
                WaveOutputSpec {
                    status: "spawned",
                    completed_count: None,
                    pending_count: None,
                    output: None,
                    is_error: None,
                    final_taint: crate::taint::TurnTaint::Trusted,
                    children: children_outcomes,
                    visualization,
                },
            ))
            .map_err(|err| ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("failed serializing SubagentWaveOutput: {err}"),
            })
        })
    }
}

crate::impl_rust_tool_for!(
    SpawnSubagentTool,
    TOOL_NAME_SPAWN_SUBAGENT,
    SpawnSubagentArgs,
    crate::prompts::render_tool_spawn_subagent_description()
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_spawn_subagent_wave_preserves_partial_completion_on_timeout() {
        let handles: Vec<SpawnedChildHandle> = vec![
            (
                crate::durable::AsyncTaskId::from_seq(1),
                crate::durable::SubagentRunId::from_seq(1),
                "fast-worker".to_owned(),
                "@fast-worker".to_owned(),
                4,
                "<subagent_identity>fast</subagent_identity>".to_owned(),
            ),
            (
                crate::durable::AsyncTaskId::from_seq(2),
                crate::durable::SubagentRunId::from_seq(2),
                "slow-worker".to_owned(),
                "@slow-worker".to_owned(),
                4,
                "<subagent_identity>slow</subagent_identity>".to_owned(),
            ),
        ];
        let meta = SpawnWaveMetadata {
            model_tier: crate::subagent::ResolvedModelId::new("flm-subagent"),
            routing_reason: crate::model_roster::RoutingReason::AgentRequested,
            parent_tid: None,
            granted: vec![Permission::ReadLocal],
            refused: Vec::new(),
        };

        // Case 1: 0 completed -> returns None so outer caller emits standard "status": "spawned"
        let none_done = vec![None, None];
        assert!(
            SpawnSubagentTool::build_partial_wave_completion(&none_done, &handles, &meta).is_none()
        );

        // Case 2: 1 of 2 completed -> returns Some("status": "partial_completed") preserving child 0's output!
        let partial_outcomes = vec![
            Some(SubagentChildOutcome {
                status: "completed".to_owned(),
                task_id: crate::durable::AsyncTaskId::from_seq(1),
                subagent_id: crate::durable::SubagentRunId::from_seq(1),
                parent_task_id: None,
                role: "fast-worker".to_owned(),
                role_handle: "@fast-worker".to_owned(),
                handle: "@fast-worker".to_owned(),
                model_tier: crate::subagent::ResolvedModelId::new("flm-subagent"),
                routing_reason: crate::model_roster::RoutingReason::AgentRequested,
                max_steps: 4,
                output: Some("Fast worker found 3 endpoints.".to_owned()),
                is_error: Some(false),
                granted_capabilities: vec![Permission::ReadLocal],
                refused_capabilities: Vec::new(),
                identity_prompt: Some("<subagent_identity>fast</subagent_identity>".to_owned()),
                final_taint: crate::taint::TurnTaint::Trusted,
            }),
            None,
        ];
        let partial_val =
            SpawnSubagentTool::build_partial_wave_completion(&partial_outcomes, &handles, &meta)
                .expect("partial wave completion must be returned when >= 1 child completed");
        assert_eq!(partial_val.status, "partial_completed");
        assert_eq!(partial_val.wave_size, 2);
        assert_eq!(partial_val.completed_count, Some(1));
        assert_eq!(partial_val.pending_count, Some(1));
        assert_eq!(
            partial_val.output.as_deref(),
            Some("Fast worker found 3 endpoints.")
        );
        assert_eq!(partial_val.children.len(), 2);
        assert_eq!(partial_val.children[0].status, "completed");
        assert_eq!(partial_val.children[1].status, "spawned");
        assert_eq!(partial_val.children[1].role, "slow-worker");
    }
}
