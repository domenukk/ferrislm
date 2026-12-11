#![forbid(unsafe_code)]
//! Child subagent loop construction and lifecycle execution (`L75.D.2`, `L80.I.2`, `L105.D.1`).

use std::sync::{Arc, atomic::AtomicBool};

use super::{
    CancellationToken, ReportToParentTool, SubagentSpawnRequest, SubagentSupervisor,
    SubagentWaveExecutionOptions, TOOL_NAME_REPORT_TO_PARENT,
};

mod wave_zone0;
#[cfg(test)]
pub(crate) use wave_zone0::local_child_zone0_for_task;
#[cfg(test)]
pub(crate) use wave_zone0::{LOCAL_CHILD_CORE_TOOLS, local_child_zone0};
pub(crate) use wave_zone0::{
    is_local_execution, is_same_backend_model, local_child_zone0_with_flags,
    policy_requests_inter_agent_messaging, task_requests_inter_agent_messaging,
    wave_requests_inter_agent_messaging, wave_requests_workspace_or_shell,
};

struct ResolvedSubagentSpawnContext {
    committed: Arc<AtomicBool>,
    backend_opt: Option<Arc<dyn crate::backend::InferenceBackend>>,
    inherited_zone0: Option<(String, Vec<crate::tool::ToolSpec>)>,
    yield_handler_opt: Option<Arc<dyn crate::agent_loop::YieldHandler>>,
    parent_sid: crate::types::SessionId,
    same_model_as_parent: bool,
}

struct SpawnedChildExecutionSpec {
    rt_clone: crate::inbox::AsyncToolRuntime,
    tid_str: String,
    sid_str: String,
    parent_id_for_child: String,
    role_str: String,
    prompt_str: String,
    sys_msg: String,
    model_lookup: String,
    max_steps: u32,
    started_at_ms: u64,
    child_policy: Option<crate::policy::Policy>,
    cancel_for_child: CancellationToken,
    delivery_guard: crate::delivery_guard::TerminalDeliveryGuard,
    yield_handler_opt: Option<Arc<dyn crate::agent_loop::YieldHandler>>,
    parent_sid: crate::types::SessionId,
    backend_opt: Option<Arc<dyn crate::backend::InferenceBackend>>,
    inherited_zone0: Option<(String, Vec<crate::tool::ToolSpec>)>,
    effective_zone0: Option<(String, Vec<crate::tool::ToolSpec>)>,
    fork_source_session_id: Option<crate::types::SessionId>,
    wave_zone0_cache_key: Option<String>,
    allow_parent_reuse: bool,
    wave_needs_workspace_tools: Option<bool>,
    demote_parent_while_running: bool,
}

/// Default child wall clock on an on-device backend, where the child also waits for the parent's
/// turn to release the single local engine before its own prefill starts.
pub(crate) const LOCAL_CHILD_DEFAULT_WALL_CLOCK: std::time::Duration =
    std::time::Duration::from_mins(10);

/// Characters of a failed child's final text written to the warning log.
const FAILED_CHILD_TEXT_LOG_CHARS: usize = 600;

struct ChildLoopInit<'a> {
    child_reg: crate::registry::ToolRegistry,
    budgets: crate::agent_loop::AgentBudgets,
    execution_mode: flm_config::SessionExecutionMode,
    child_session_id: &'a crate::types::SessionId,
    zone0_sys_prompt: String,
    zone0_tools: Vec<crate::tool::ToolSpec>,
    parent_reg: Option<&'a crate::registry::ToolRegistry>,
}

impl SubagentSupervisor {
    /// Builds a child [`crate::agent_loop::AgentLoop`] and its rendered Zone 0 system prompt with full workspace tools and monotone policy narrowing (`L105.D.1`).
    pub fn build_child_subagent_loop(
        &self,
        (parent_id_for_child, sid_str): (&str, &str),
        max_steps: u32,
        child_policy: Option<crate::policy::Policy>,
        inherited_zone0: Option<(String, Vec<crate::tool::ToolSpec>)>,
        backend: &dyn crate::backend::InferenceBackend,
    ) -> (crate::agent_loop::AgentLoop, String) {
        self.build_child_subagent_loop_with_zone0_options(
            (parent_id_for_child, sid_str),
            max_steps,
            child_policy,
            inherited_zone0,
            backend,
            ("", None),
        )
    }

    pub(crate) fn assemble_child_registry_for_zone0(
        &self,
        sid_str: &str,
        policy: &crate::policy::Policy,
    ) -> crate::registry::ToolRegistry {
        let parent_reg_snapshot = self.parent_registry();
        self.assemble_child_registry_inner(sid_str, policy, parent_reg_snapshot.as_ref())
    }

    fn assemble_child_registry_inner(
        &self,
        sid_str: &str,
        policy: &crate::policy::Policy,
        parent_reg_snapshot: Option<&crate::registry::ToolRegistry>,
    ) -> crate::registry::ToolRegistry {
        tracing::trace!(
            subagent_id = %sid_str,
            read_local_decision = ?policy.decide(
                &crate::types::ToolName::new(crate::names::TOOL_NAME_READ_FILE),
                crate::permission::Permission::ReadLocal,
                None,
            ),
            "resolved monotone ReadLocal policy for subagent"
        );
        let parent_sandbox =
            parent_reg_snapshot.and_then(crate::registry::ToolRegistry::fs_sandbox);
        let ws_root_opt = policy
            .active_workspace
            .clone()
            .or_else(|| parent_sandbox.as_ref().map(|sb| sb.root().to_path_buf()))
            .or_else(|| {
                parent_reg_snapshot.and_then(|r| {
                    r.workspace_context()
                        .map(crate::SharedWorkspaceContext::root)
                })
            });
        // Built-ins bind to the parent's workspace. The default `~/.local/share/...` root cannot be
        // created inside mobile sandboxes and silently degrades to a purgeable temp directory the
        // parent never sees.
        let builtins_cfg =
            Self::resolve_child_builtins_cfg(policy, ws_root_opt.as_deref(), parent_reg_snapshot);
        let mut child_reg =
            self.init_child_tool_registry(sid_str, policy, &builtins_cfg, parent_reg_snapshot);
        let role = self
            .lock_inner()
            .runs
            .get(sid_str)
            .map_or_else(|| "subagent".to_owned(), |n| n.role.clone());
        if let Some(ws_root) = ws_root_opt {
            let mut read_skill = crate::tools::ReadSkillTool::with_workspace_root(&ws_root);
            if let Some(disc) = child_reg
                .raw_tool(&crate::types::ToolName::new(
                    crate::names::TOOL_NAME_DISCOVER_TOOLS,
                ))
                .and_then(|t| t.as_any())
                .and_then(|a| a.downcast_ref::<crate::tools::DiscoverToolsTool>())
            {
                read_skill = read_skill.with_group_state(disc.state().clone());
            }
            if let Err(err) = child_reg.register_or_replace_llm_tool_nosync(read_skill) {
                tracing::warn!(error = %err, "failed to register read_skill tool in subagent");
            }
            self.inherit_workspace_context_nosync(&mut child_reg, &ws_root);
            match crate::tools::FsSandbox::new(&ws_root) {
                Ok(mut sandbox) => {
                    if let Some(ref parent_sb) = parent_sandbox
                        && parent_sb.root() == sandbox.root()
                    {
                        sandbox = parent_sb.clone();
                    }
                    child_reg.register_fs_tools_nosync(sandbox.for_subagent(sid_str, role));
                }
                Err(err) => {
                    tracing::warn!(error = %err, "failed to initialize FsSandbox for subagent");
                }
            }
            #[cfg(all(feature = "tool-shell", not(target_arch = "wasm32")))]
            {
                let mut agent_cfg = builtins_cfg;
                agent_cfg.execution.default_mode = policy.execution_mode;
                agent_cfg
                    .filesystem
                    .denylist
                    .clone_from(&policy.filesystem_denylist);
                agent_cfg.tools.clone_from(&policy.tools_config);
                agent_cfg.permissions.clone_from(&policy.permissions_matrix);
                let shell = crate::tools::ShellTool::new(agent_cfg)
                    .with_workspace_root(ws_root.clone())
                    .with_default_cwd(ws_root)
                    .with_execution_mode(policy.execution_mode)
                    .with_execution_control(child_reg.execution_control().clone());
                if let Err(err) = child_reg.register_or_replace_llm_tool_nosync(shell) {
                    tracing::warn!(error = %err, "failed to register shell tool in subagent");
                }
            }
        } else {
            tracing::debug!(
                subagent_id = %sid_str,
                "no workspace root bound for subagent; omitting unsandboxed host filesystem and shell tools"
            );
        }
        let child_taint_slot = child_reg.active_turn_taint_slot();
        if let Err(e) = child_reg.register_or_replace_llm_tool_nosync(
            ReportToParentTool::new(sid_str.to_owned(), self.clone())
                .with_child_taint_slot(child_taint_slot),
        ) {
            tracing::warn!("failed to register report_to_parent tool: {e}");
        }
        child_reg.update_tool_enabled_nosync(TOOL_NAME_REPORT_TO_PARENT, true);
        if child_reg
            .unregister_nosync(&crate::types::ToolName::new(
                crate::tools::spawn_subagent::TOOL_NAME_SPAWN_SUBAGENT,
            ))
            .is_some()
        {
            tracing::trace!(subagent_id = %sid_str, "removed spawn_subagent from child registry");
        }
        child_reg.update_tool_enabled_nosync(
            crate::tools::spawn_subagent::TOOL_NAME_SPAWN_SUBAGENT,
            false,
        );
        for allowed in &policy.subagent_allowed_tools {
            if parent_reg_snapshot.is_none_or(|parent_reg| parent_reg.is_tool_enabled(allowed)) {
                child_reg.update_tool_enabled_nosync(allowed, true);
            }
        }
        let denied_names: Vec<String> = child_reg
            .tools()
            .filter(|t| {
                let name = t.name().as_str();
                name != TOOL_NAME_REPORT_TO_PARENT
                    && (policy.deny.contains(&t.permission())
                        || !policy.tools_config.is_tool_allowed_for_scope(
                            name,
                            flm_config::ToolExecutionScope::Subagent,
                        )
                        || (!policy.subagent_allowed_tools.is_empty()
                            && !policy.subagent_allowed_tools.contains(name))
                        || policy.subagent_denied_tools.contains(name))
            })
            .map(|t| t.name().as_str().to_owned())
            .collect();
        for denied in &denied_names {
            child_reg.update_tool_enabled_nosync(denied, false);
        }
        child_reg.sync_catalog();
        child_reg
    }

    fn build_child_subagent_loop_with_zone0_options(
        &self,
        (parent_id_for_child, sid_str): (&str, &str),
        max_steps: u32,
        child_policy: Option<crate::policy::Policy>,
        inherited_zone0: Option<(String, Vec<crate::tool::ToolSpec>)>,
        backend: &dyn crate::backend::InferenceBackend,
        (task_prompt, wave_needs_workspace_tools): (&str, Option<bool>),
    ) -> (crate::agent_loop::AgentLoop, String) {
        let policy = child_policy.unwrap_or_else(|| {
            self.parent_registry()
                .map_or_else(crate::policy::Policy::default_mobile, |parent_reg| {
                    parent_reg.effective_policy()
                })
        });
        let parent_reg_snapshot = self.parent_registry();
        let child_reg =
            self.assemble_child_registry_inner(sid_str, &policy, parent_reg_snapshot.as_ref());
        let is_local = is_local_execution(backend);
        let mut default_sorted_tools = child_reg.build_sorted_specs().to_vec();
        default_sorted_tools.sort_by(|a, b| a.name.cmp(&b.name));
        let (zone0_sys_prompt, zone0_tools) = if let Some(inherited) = inherited_zone0 {
            inherited
        } else if is_local {
            let needs_messaging = task_requests_inter_agent_messaging(task_prompt)
                || policy_requests_inter_agent_messaging(&policy);
            let needs_workspace = wave_needs_workspace_tools
                .unwrap_or_else(|| wave_requests_workspace_or_shell(&[task_prompt]));
            local_child_zone0_with_flags(default_sorted_tools, needs_workspace, needs_messaging)
        } else {
            let base_prompt = crate::prompts::render_agent_prompt(
                &child_reg,
                None,
                crate::capabilities::ToolCallingStyle::Native,
            )
            .full_rendered;
            let aligned = crate::agent_loop::align_system_prompt_to_radix_page(
                &base_prompt,
                &default_sorted_tools,
            );
            (aligned, default_sorted_tools)
        };
        let child_session_id = crate::types::SessionId::scoped(
            &crate::types::ConversationId::new(parent_id_for_child),
            &crate::types::BranchId::new(sid_str),
            &crate::types::ConfigFingerprint::empty(),
        );
        let budgets = self.resolve_child_agent_budgets(sid_str, max_steps, is_local);
        let child_loop = Self::finalize_child_agent_loop(
            ChildLoopInit {
                child_reg,
                budgets,
                execution_mode: policy.execution_mode,
                child_session_id: &child_session_id,
                zone0_sys_prompt: zone0_sys_prompt.clone(),
                zone0_tools,
                parent_reg: parent_reg_snapshot.as_ref(),
            },
            backend,
        );
        (child_loop, zone0_sys_prompt)
    }

    fn resolve_child_builtins_cfg(
        policy: &crate::policy::Policy,
        ws_root_opt: Option<&std::path::Path>,
        parent_reg_snapshot: Option<&crate::registry::ToolRegistry>,
    ) -> flm_config::FlmConfig {
        let mut builtins_cfg = if let Some(parent_reg) = parent_reg_snapshot
            && let Some(inherited) = parent_reg.inherited_flm_config()
        {
            inherited
        } else {
            flm_config::FlmConfig::default()
        };
        builtins_cfg.execution.default_mode = policy.execution_mode;
        builtins_cfg
            .filesystem
            .denylist
            .clone_from(&policy.filesystem_denylist);
        builtins_cfg.tools.clone_from(&policy.tools_config);
        builtins_cfg
            .permissions
            .clone_from(&policy.permissions_matrix);
        if let Some(ws_root) = ws_root_opt {
            builtins_cfg.sandbox.app_local_root = ws_root.to_string_lossy().into_owned();
        }
        builtins_cfg
    }

    fn init_child_tool_registry(
        &self,
        sid_str: &str,
        policy: &crate::policy::Policy,
        builtins_cfg: &flm_config::FlmConfig,
        parent_reg_snapshot: Option<&crate::registry::ToolRegistry>,
    ) -> crate::registry::ToolRegistry {
        let mut child_reg =
            crate::registry::ToolRegistry::with_builtins_and_config(policy.clone(), builtins_cfg);
        child_reg.mark_as_child_subagent_registry();
        if let Some(parent_broker) =
            parent_reg_snapshot.and_then(|parent_reg| parent_reg.permission_broker().cloned())
        {
            child_reg.set_permission_broker_nosync(parent_broker);
        }
        if let Some(ctrl) = self.execution_control_for_run(sid_str) {
            child_reg.set_execution_control_nosync(ctrl);
        }
        child_reg.set_tools_config_nosync(policy.tools_config.clone());
        let mut child_ctx = if let Some(parent_reg) = parent_reg_snapshot {
            parent_reg.execution_context().clone()
        } else {
            let mut ctx = crate::delivery_guard::AsyncExecutionContext::new(sid_str);
            ctx.inbox = self.inbox.clone();
            ctx.subagent_supervisor = self.clone();
            if let Some(hub) = self.mailbox_hub() {
                ctx.mailbox_hub = hub;
            }
            ctx
        };
        sid_str.clone_into(&mut child_ctx.run_id);
        child_reg.set_execution_context_nosync(child_ctx);
        if let Some(parent_reg) = parent_reg_snapshot {
            if let Some(vault) = parent_reg.active_surrogate_vault() {
                child_reg.set_surrogate_vault(vault);
            }
            if let Some(bindings) = parent_reg.active_surrogate_host_bindings()
                && let Err(err) = child_reg.set_ext(bindings)
            {
                tracing::debug!(error = %err, "failed propagating SurrogateHostBindings to subagent");
            }
            let existing_child_names = child_reg.tool_names();
            for child_tn in existing_child_names {
                if !parent_reg.is_tool_enabled(child_tn.as_str()) {
                    child_reg.set_tool_enabled_nosync(child_tn.as_str(), false);
                }
            }
            for tool_arc in parent_reg.tools() {
                let tool_name = tool_arc.name();
                if tool_name.as_str() != crate::tools::spawn_subagent::TOOL_NAME_SPAWN_SUBAGENT
                    && !child_reg.contains(tool_name)
                {
                    if let Err(err) = child_reg.register_or_replace_nosync(Arc::clone(tool_arc)) {
                        tracing::debug!(error = %err, tool = %tool_name, "skipped inheriting parent tool in subagent");
                    } else {
                        child_reg.set_tool_enabled_nosync(
                            tool_name.as_str(),
                            parent_reg.is_tool_enabled(tool_name.as_str()),
                        );
                    }
                }
            }
            child_reg.sync_python_tool();
        }
        child_reg
    }

    fn finalize_child_agent_loop(
        init: ChildLoopInit<'_>,
        backend: &dyn crate::backend::InferenceBackend,
    ) -> crate::agent_loop::AgentLoop {
        let mut child_loop = crate::agent_loop::AgentLoop::new(init.child_reg)
            .with_budgets(init.budgets)
            .with_mode(init.execution_mode)
            .with_conversation_id(crate::types::ConversationId::new(
                init.child_session_id.as_str(),
            ))
            .with_zone0_prefix(init.zone0_sys_prompt, init.zone0_tools);
        if let Some(parent_reg) = init.parent_reg {
            if let Some((provider, is_custom)) = parent_reg.inherited_approval_provider() {
                child_loop = if is_custom {
                    child_loop.with_approval_provider(provider)
                } else {
                    child_loop.with_headless_approval_provider(provider)
                };
            }
            if let Some(parent_taint) = parent_reg.active_turn_taint()
                && (parent_taint.has_network_taint() || parent_taint.has_external_mcp_taint())
            {
                child_loop = child_loop.with_initial_turn_taint(parent_taint);
            }
        }
        if let Some(yield_handler) = backend.create_yield_handler(init.child_session_id) {
            child_loop = child_loop.with_yield_handler(yield_handler);
        }
        child_loop
    }

    fn resolve_child_agent_budgets(
        &self,
        sid_str: &str,
        max_steps: u32,
        is_local: bool,
    ) -> crate::agent_loop::AgentBudgets {
        const DEFAULT_WASM_LOCAL_CHILD_TOKEN_BUDGET: usize = 512;
        let guard = self.lock_inner();
        let node_budget = guard.runs.get(sid_str).map(|n| n.budget);
        let handle_budget = guard
            .supervision_handles
            .get(sid_str)
            .map(|(h, _)| h.budget);
        drop(guard);
        let effective_budget = handle_budget
            .filter(|b| b.max_wall_clock_ms > 0 || b.max_tool_calls > 0 || b.max_tokens > 0)
            .or(node_budget)
            .unwrap_or(crate::RunBudget {
                max_tokens: 0,
                max_tool_calls: 0,
                max_wall_clock_ms: 0,
            });
        let max_tool_calls = if effective_budget.max_tool_calls > 0 {
            effective_budget.max_tool_calls as usize
        } else {
            crate::agent_loop::DEFAULT_MAX_TOOL_CALLS
        };
        let token_budget = if effective_budget.max_tokens > 0 {
            usize::try_from(effective_budget.max_tokens)
                .unwrap_or(crate::agent_loop::DEFAULT_TOKEN_BUDGET)
        } else if cfg!(target_arch = "wasm32") && is_local {
            DEFAULT_WASM_LOCAL_CHILD_TOKEN_BUDGET
        } else {
            crate::agent_loop::DEFAULT_TOKEN_BUDGET
        };
        let wall_clock_timeout = if effective_budget.max_wall_clock_ms > 0 {
            std::time::Duration::from_millis(effective_budget.max_wall_clock_ms)
        } else if is_local {
            LOCAL_CHILD_DEFAULT_WALL_CLOCK
        } else {
            std::time::Duration::from_mins(2)
        };
        crate::agent_loop::AgentBudgets {
            max_steps: max_steps.max(1) as usize,
            max_tool_calls,
            token_budget,
            wall_clock_timeout,
            ..crate::agent_loop::AgentBudgets::default()
        }
    }

    /// Scopes the child registry to the parent's workspace, or to `ws_root` when the parent has
    /// none; the agent loop refuses tool calls without a workspace (`L164.B.3`).
    fn inherit_workspace_context_nosync(
        &self,
        child_reg: &mut crate::registry::ToolRegistry,
        ws_root: &std::path::Path,
    ) {
        let parent_workspace = self
            .parent_registry()
            .and_then(|parent_reg| parent_reg.workspace_context().cloned());
        if let Some(shared) = parent_workspace {
            child_reg.set_workspace_context_nosync(shared);
            return;
        }
        #[cfg(target_arch = "wasm32")]
        {
            let root_path = if ws_root.as_os_str().is_empty() {
                std::path::PathBuf::from(crate::tools::python_stdlib::VIRTUAL_WORKSPACE_ROOT)
            } else {
                ws_root.to_path_buf()
            };
            let ctx = crate::sandbox::WorkspaceContext::with_vfs(
                crate::sandbox::WorkspaceRoot::from_canonical_path("default", root_path.clone()),
                crate::sandbox::RelativePathBuf::root(),
                Arc::new(crate::sandbox::InMemoryBoxVfs::new(root_path)),
            );
            child_reg
                .set_workspace_context_nosync(crate::sandbox::SharedWorkspaceContext::new(ctx));
        }
        #[cfg(not(target_arch = "wasm32"))]
        match crate::sandbox::WorkspaceContext::new(ws_root) {
            Ok(ctx) => {
                child_reg
                    .set_workspace_context_nosync(crate::sandbox::SharedWorkspaceContext::new(ctx));
            }
            Err(err) => tracing::error!(
                error = %err,
                root = %ws_root.display(),
                "subagent workspace root is unusable; child tool calls will be refused"
            ),
        }
    }

    pub(crate) fn fail_subagent_delivery(
        &self,
        runtime: &crate::inbox::AsyncToolRuntime,
        (tid_str, sid_str): (&str, &str),
        started_at_ms: u64,
        guard_opt: &mut Option<crate::delivery_guard::TerminalDeliveryGuard>,
        err: String,
        code: u64,
    ) {
        self.mark_run_failed_without_report(sid_str);
        let task_result = runtime.complete_task(tid_str, err.clone(), true, code);
        let subagent_result = runtime.complete_task(sid_str, err.clone(), true, code);
        if let Some(guard) = guard_opt.take() {
            let completed = guard.complete(
                crate::delivery_guard::TerminalOutcome::Failed { error: err },
                crate::types::UnixTimestampMs::from_raw(started_at_ms),
            );
            tracing::debug!(
                ?task_result,
                ?subagent_result,
                ?completed,
                "subagent failed"
            );
        }
    }

    /// Registers and spawns a child subagent with an optional narrowed child [`crate::policy::Policy`] (`child ⊆ parent`, `L80.I.2`).
    #[must_use]
    pub fn spawn_subagent_with_policy(
        &self,
        runtime: &crate::inbox::AsyncToolRuntime,
        request: SubagentSpawnRequest,
        child_policy: Option<crate::policy::Policy>,
    ) -> (
        crate::durable::AsyncTaskId,
        crate::durable::SubagentRunId,
        CancellationToken,
        String,
    ) {
        self.spawn_subagent_with_wave_options(
            runtime,
            request,
            child_policy,
            SubagentWaveExecutionOptions::default(),
        )
    }

    /// Registers and spawns a child subagent with wave-level Zone 0 and session-fork coordination (`L193.B`).
    #[must_use]
    pub fn spawn_subagent_with_wave_options(
        &self,
        runtime: &crate::inbox::AsyncToolRuntime,
        request: SubagentSpawnRequest,
        child_policy: Option<crate::policy::Policy>,
        wave_opts: SubagentWaveExecutionOptions,
    ) -> (
        crate::durable::AsyncTaskId,
        crate::durable::SubagentRunId,
        CancellationToken,
        String,
    ) {
        let SubagentSpawnRequest {
            parent_run_id: parent_id_str,
            prompt: prompt_str,
            role: role_str,
            model_tier: model_str,
            max_steps,
            parent_task_id,
            started_at_ms,
        } = request;
        let SubagentWaveExecutionOptions {
            explicit_backend,
            precomputed_zone0,
            fork_source_session_id,
            wave_zone0_cache_key,
            reuse_parent_prefill,
            wave_needs_workspace_tools,
            demote_parent_while_running,
        } = wave_opts;
        let (task_id, subagent_id, _task_cancel) = runtime.register_subagent_task_with_parent(
            parent_id_str.clone(),
            role_str.clone(),
            model_str.as_str().to_owned(),
            max_steps,
            started_at_ms,
            parent_task_id,
        );
        let ring = runtime
            .task_log_ring(subagent_id.as_str())
            .unwrap_or_else(|err| {
                tracing::error!(
                    error = %err,
                    subagent_id = %subagent_id,
                    "freshly registered subagent has no runtime log ring; using a detached ring"
                );
                Arc::new(crate::log_ring::LogRingBuffer::new())
            });
        let model_lookup = model_str.as_str().to_owned();
        let (cancel_token, identity_prompt) = self.spawn_subagent_run_with_ring(
            subagent_id.as_str(),
            parent_id_str.clone(),
            role_str.clone(),
            model_str,
            started_at_ms,
            ring,
        );
        let ResolvedSubagentSpawnContext {
            committed,
            backend_opt,
            inherited_zone0,
            yield_handler_opt,
            parent_sid,
            same_model_as_parent,
        } = self.resolve_subagent_spawn_context(
            &subagent_id,
            &parent_id_str,
            &model_lookup,
            &role_str,
            parent_task_id,
            explicit_backend,
        );
        let allow_parent_reuse = match reuse_parent_prefill {
            Some(flag) => flag && same_model_as_parent,
            None => same_model_as_parent,
        };
        let effective_zone0 = match precomputed_zone0 {
            Some(wave_z0) => Some(wave_z0),
            None => {
                if allow_parent_reuse {
                    inherited_zone0.clone()
                } else {
                    None
                }
            }
        };
        let delivery_guard = crate::delivery_guard::TerminalDeliveryGuard::new(
            self.inbox.clone(),
            parent_id_str.clone(),
            crate::durable::AsyncHandle::Subagent(subagent_id),
            role_str.clone(),
            committed,
        );
        let spawned_spec = SpawnedChildExecutionSpec {
            rt_clone: runtime.clone(),
            tid_str: task_id.as_str().to_owned(),
            sid_str: subagent_id.as_str().to_owned(),
            parent_id_for_child: parent_id_str,
            role_str,
            prompt_str,
            sys_msg: identity_prompt.clone(),
            model_lookup,
            max_steps,
            started_at_ms,
            child_policy,
            cancel_for_child: cancel_token.clone(),
            delivery_guard,
            yield_handler_opt,
            parent_sid,
            backend_opt,
            inherited_zone0,
            effective_zone0,
            fork_source_session_id,
            wave_zone0_cache_key,
            allow_parent_reuse,
            wave_needs_workspace_tools,
            demote_parent_while_running: demote_parent_while_running != Some(false),
        };
        let sup_clone = self.clone();
        crate::ownership::spawn_background_owned(
            None,
            crate::ownership::AsyncTaskKind::Subagent,
            async move {
                sup_clone.execute_spawned_child_task(spawned_spec).await;
            },
        );
        (task_id, subagent_id, cancel_token, identity_prompt)
    }

    async fn execute_spawned_child_task(&self, spec: SpawnedChildExecutionSpec) {
        let SpawnedChildExecutionSpec {
            rt_clone,
            tid_str,
            sid_str,
            parent_id_for_child,
            role_str,
            prompt_str,
            sys_msg,
            model_lookup,
            max_steps,
            started_at_ms,
            child_policy,
            cancel_for_child,
            delivery_guard,
            yield_handler_opt,
            parent_sid,
            backend_opt,
            inherited_zone0,
            effective_zone0,
            fork_source_session_id,
            wave_zone0_cache_key,
            allow_parent_reuse,
            wave_needs_workspace_tools,
            demote_parent_while_running,
        } = spec;
        let mut delivery_guard_opt = Some(delivery_guard);
        let _parent_yield_guard = if demote_parent_while_running {
            yield_handler_opt
                .as_ref()
                .and_then(|h| h.demote_parent(&parent_sid))
        } else {
            None
        };
        let Some(backend) = backend_opt else {
            self.fail_subagent_delivery(
                &rt_clone,
                (&tid_str, &sid_str),
                started_at_ms,
                &mut delivery_guard_opt,
                format!(
                    "Subagent '{sid_str}' ({role_str}) failed to start: no InferenceBackend attached to SubagentSupervisor"
                ),
                0,
            );
            return;
        };
        let is_local = is_local_execution(backend.as_ref());
        let child_session_id = crate::types::SessionId::scoped(
            &crate::types::ConversationId::new(&parent_id_for_child),
            &crate::types::BranchId::new(&sid_str),
            &crate::types::ConfigFingerprint::empty(),
        );
        if let Some(ref wave_sid) = fork_source_session_id {
            let fork_hit = backend.fork_session_prefix(wave_sid, &child_session_id);
            if !fork_hit {
                if let Some(ref cache_key) = wave_zone0_cache_key {
                    let evicted = self.invalidate_wave_zone0_key(cache_key);
                    tracing::debug!(
                        wave_sid = %wave_sid,
                        cache_key = %cache_key,
                        evicted,
                        "wave Zone-0 prefix fork missed (likely LRU eviction or device recovery); invalidated warmed key so next wave re-warms"
                    );
                } else {
                    tracing::debug!(
                        wave_sid = %wave_sid,
                        "wave Zone-0 prefix fork missed without cache key"
                    );
                }
            }
        } else if allow_parent_reuse && (inherited_zone0.is_some() || !is_local) {
            let fork_hit = backend.fork_session_prefix(&parent_sid, &child_session_id);
            tracing::trace!(
                parent_sid = %parent_sid,
                child_session_id = %child_session_id,
                fork_hit,
                "parent prefix fork for child subagent"
            );
        }
        let (child_loop, zone0_sys_prompt) = self.build_child_subagent_loop_with_zone0_options(
            (&parent_id_for_child, &sid_str),
            max_steps,
            child_policy,
            effective_zone0,
            backend.as_ref(),
            (&prompt_str, wave_needs_workspace_tools),
        );
        let messages = vec![
            crate::message::Message::new(crate::message::Role::System, zone0_sys_prompt),
            crate::message::Message::new(
                crate::message::Role::User,
                format!("{sys_msg}\n\n{prompt_str}"),
            ),
        ];
        let max_guard_retries = if is_local {
            0
        } else {
            (max_steps.max(1) as usize).min(3)
        };
        #[cfg(not(target_arch = "wasm32"))]
        let child_timeout = child_loop.budgets().wall_clock_timeout;
        #[cfg(not(target_arch = "wasm32"))]
        let child_run = tokio::time::timeout(
            child_timeout,
            self.run_child_loop_with_termination_guard(
                &sid_str,
                &child_loop,
                backend.as_ref(),
                messages,
                max_guard_retries,
            ),
        );
        #[cfg(target_arch = "wasm32")]
        let child_run = async {
            Ok::<_, &'static str>(
                self.run_child_loop_with_termination_guard(
                    &sid_str,
                    &child_loop,
                    backend.as_ref(),
                    messages,
                    max_guard_retries,
                )
                .await,
            )
        };
        tokio::select! {
            () = cancel_for_child.cancelled() => {
                if let Some(guard) = delivery_guard_opt.take() {
                    let completed = guard.complete(
                        crate::delivery_guard::TerminalOutcome::Cancelled {
                            by: crate::delivery_guard::CancellationReason::ExplicitCancel,
                        },
                        crate::types::UnixTimestampMs::from_raw(started_at_ms),
                    );
                    tracing::debug!(?completed, "subagent cancelled");
                }
            }
            timed_res = child_run => match timed_res {
                Ok(out) => {
                    let mut observed_taint = child_loop
                        .registry()
                        .active_turn_taint()
                        .unwrap_or_else(crate::provenance::TurnTaint::new);
                    observed_taint.reconstruct_from_messages(&out.messages);
                    self.escalate_run_final_taint(
                        &sid_str,
                        observed_taint.to_lattice_taint(),
                    );
                    if is_local {
                        self.report_plain_answer_if_unreported(&sid_str, &out.messages);
                    }
                    self.complete_child_subagent_turn(
                        &rt_clone,
                        (&tid_str, &sid_str),
                        &model_lookup,
                        started_at_ms,
                        &out.messages,
                        &mut delivery_guard_opt,
                    );
                }
                Err(elapsed) => {
                    tracing::warn!(error = %elapsed, subagent_id = %sid_str, "subagent exceeded wall-clock timeout");
                    if let Some(hub) = self.mailbox_hub() {
                        hub.update_agent_state(&sid_str, "failed", started_at_ms);
                    }
                    #[cfg(not(target_arch = "wasm32"))]
                    let timeout_msg = format!("Subagent '{sid_str}' exceeded wall-clock timeout ({child_timeout:?})");
                    #[cfg(target_arch = "wasm32")]
                    let timeout_msg = format!("Subagent '{sid_str}' exceeded wall-clock timeout");
                    self.fail_subagent_delivery(
                        &rt_clone,
                        (&tid_str, &sid_str),
                        started_at_ms,
                        &mut delivery_guard_opt,
                        timeout_msg,
                        124,
                    );
                }
            },
        }
    }

    fn resolve_subagent_spawn_context(
        &self,
        subagent_id: &crate::durable::SubagentRunId,
        parent_id_str: &str,
        model_lookup: &str,
        role_str: &str,
        parent_task_id: Option<crate::durable::AsyncTaskId>,
        explicit_backend: Option<Arc<dyn crate::backend::InferenceBackend>>,
    ) -> ResolvedSubagentSpawnContext {
        let (backend_opt, resolved_model_id) = if let Some(explicit_b) = explicit_backend {
            let mid = explicit_b.model_id().trim();
            let resolved_id = if mid.is_empty() {
                super::ResolvedModelId::new(model_lookup)
            } else {
                super::ResolvedModelId::new(mid)
            };
            (Some(explicit_b), resolved_id)
        } else {
            let (b_opt, rid, _reason) =
                self.resolve_backend_for_model_and_role(model_lookup, Some(role_str));
            (b_opt, rid)
        };
        let live_state = self.live_orchestrator_state();
        let mut guard = self.lock_inner();
        let same_model_as_parent = match backend_opt.as_ref() {
            Some(child_b) => {
                if guard.backend.is_none() && live_state.parent_model_id.is_none() {
                    true
                } else {
                    is_same_backend_model(
                        child_b,
                        guard.backend.as_ref(),
                        live_state.parent_model_id.as_deref(),
                    )
                }
            }
            None => false,
        };
        if let Some(node) = guard.runs.get_mut(subagent_id.as_str()) {
            node.parent_task_id = parent_task_id;
            if !resolved_model_id.as_str().is_empty() {
                node.resolved_model_id = resolved_model_id;
            }
        }
        let committed = guard.runs.get(subagent_id.as_str()).map_or_else(
            || Arc::new(AtomicBool::new(false)),
            |n| Arc::clone(&n.committed),
        );
        let inherited_zone0 = guard
            .parent_zone0
            .get(parent_id_str)
            .cloned()
            .or_else(|| guard.default_zone0.clone());
        let yield_handler_opt = guard.yield_handler.clone();
        let parent_sid = guard
            .parent_session_ids
            .get(parent_id_str)
            .cloned()
            .unwrap_or_else(|| crate::types::SessionId::new(parent_id_str));
        drop(guard);
        ResolvedSubagentSpawnContext {
            committed,
            backend_opt,
            inherited_zone0,
            yield_handler_opt,
            parent_sid,
            same_model_as_parent,
        }
    }

    /// Records the child's plain final answer as a completed report when it stopped without calling
    /// `report_to_parent`; does nothing if it already reported or produced no visible text.
    pub(crate) fn report_plain_answer_if_unreported(
        &self,
        sid_str: &str,
        messages: &[crate::message::Message],
    ) {
        if self.run_status(sid_str).is_some() {
            return;
        }
        let Some(answer) = plain_final_answer(messages) else {
            return;
        };
        let args = super::ReportToParentArgs {
            status: super::SubagentOutcomeStatus::Completed,
            summary: answer.clone(),
            key_findings: vec![answer],
            modified_files: Vec::new(),
            artifacts: Vec::new(),
        };
        if let Err(err) = self.record_report_to_parent(sid_str, args) {
            tracing::warn!(subagent_id = %sid_str, error = %err, "recording plain subagent answer failed");
        }
    }

    fn complete_child_subagent_turn(
        &self,
        rt_clone: &crate::inbox::AsyncToolRuntime,
        (tid_str, sid_str): (&str, &str),
        model_lookup: &str,
        started_at_ms: u64,
        messages: &[crate::message::Message],
        delivery_guard_opt: &mut Option<crate::delivery_guard::TerminalDeliveryGuard>,
    ) {
        let final_text = self.record_and_extract_child_turn_text(sid_str, model_lookup, messages);
        if !final_text.trim().is_empty()
            && let Err(err) = self.append_log(sid_str, &format!("{final_text}\n"))
        {
            tracing::trace!(subagent_id = %sid_str, error = %err, "failed appending child output to log ring");
        }
        if self.run_status(sid_str).is_some() {
            if let Some(hub) = self.mailbox_hub() {
                hub.update_agent_state(sid_str, "completed", started_at_ms);
            }
            let task_result = rt_clone.complete_task(tid_str, final_text.clone(), false, 1);
            let subagent_result = rt_clone.complete_task(sid_str, final_text.clone(), false, 1);
            if let Some(guard) = delivery_guard_opt.take() {
                let completed = guard.complete(
                    crate::delivery_guard::TerminalOutcome::Completed { output: final_text },
                    crate::types::UnixTimestampMs::from_raw(started_at_ms),
                );
                tracing::debug!(
                    ?task_result,
                    ?subagent_result,
                    ?completed,
                    "subagent completed"
                );
            }
        } else {
            if let Some(hub) = self.mailbox_hub() {
                hub.update_agent_state(sid_str, "failed", started_at_ms);
            }
            let excerpt: String = final_text
                .chars()
                .take(FAILED_CHILD_TEXT_LOG_CHARS)
                .collect();
            tracing::warn!(
                subagent_id = %sid_str,
                final_text_chars = final_text.chars().count(),
                final_text = %excerpt,
                "subagent finished without calling report_to_parent"
            );
            let reminder = crate::prompts::render_subagent_termination_reminder_prompt();
            let failure_msg = if final_text.trim().is_empty() {
                reminder
            } else {
                format!("{reminder}\n\n[subagent_final_text]\n{final_text}")
            };
            self.fail_subagent_delivery(
                rt_clone,
                (tid_str, sid_str),
                started_at_ms,
                delivery_guard_opt,
                failure_msg,
                1,
            );
        }
    }

    pub(crate) fn record_and_extract_child_turn_text(
        &self,
        sid_str: &str,
        model_lookup: &str,
        messages: &[crate::message::Message],
    ) -> String {
        if let Some(hub) = self.mailbox_hub() {
            for msg in messages.iter().skip(2) {
                let role_label = match msg.role {
                    crate::message::Role::System => "system",
                    crate::message::Role::User => "user",
                    crate::message::Role::Assistant => "assistant",
                    crate::message::Role::Tool => "tool",
                };
                let text = msg
                    .content
                    .iter()
                    .filter_map(|p| match p {
                        crate::message::ContentPart::Text(t) => Some(t.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                if !text.is_empty() {
                    hub.record_turn(sid_str, role_label, model_lookup, text);
                }
            }
        }
        messages
            .iter()
            .rev()
            .find(|m| m.role == crate::message::Role::Assistant)
            .map_or_else(String::new, |m| {
                m.content
                    .iter()
                    .filter_map(|p| match p {
                        crate::message::ContentPart::Text(t) => Some(t.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n")
            })
    }
}

/// Visible text of the last assistant message (reasoning and inline `<think>` blocks removed), or
/// `None` when it is empty.
pub(crate) fn plain_final_answer(messages: &[crate::message::Message]) -> Option<String> {
    let last = messages
        .iter()
        .rev()
        .find(|m| m.role == crate::message::Role::Assistant)?;
    let text: String = last
        .content
        .iter()
        .filter_map(|part| match part {
            crate::message::ContentPart::Text(t) => Some(t.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join(" ");
    let visible = crate::prompts::strip_inline_think_blocks(&text);
    let trimmed = visible.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

#[cfg(test)]
mod tests;
