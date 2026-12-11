#![forbid(unsafe_code)]
//! Built-in tool registration and synchronization helpers for [`crate::registry::ToolRegistry`].

use std::{collections::HashSet, sync::Arc};

use crate::{
    config::AgentConfig,
    permission::Permission,
    policy::Policy,
    registry::{FALLBACK_WORKSPACE_DIR_NAME, RegistryError, ToolRegistry},
    tool::Tool,
    types::ToolName,
};

/// Marker extension stored in `ToolRegistry::tool_context` on child subagent registries so
/// `sync_python_tool` never overwrites the parent session's shared `TimerWheelService`
/// `PythonTool` or workspace root.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ChildSubagentRegistryMarker;

impl ToolRegistry {
    /// Marks this registry as a child subagent registry so `sync_python_tool` will not mutate
    /// the shared parent `TimerWheelService`.
    pub(crate) fn mark_as_child_subagent_registry(&self) {
        if let Err(err) = self.tool_context.set_ext(ChildSubagentRegistryMarker) {
            tracing::warn!(
                error = %err,
                "failed storing ChildSubagentRegistryMarker in ToolContext"
            );
        }
    }

    /// Returns `true` if this registry belongs to a child subagent.
    #[must_use]
    pub(crate) fn is_child_subagent_registry(&self) -> bool {
        self.tool_context
            .get_ext::<ChildSubagentRegistryMarker>()
            .is_some()
    }

    fn register_async_tool_if_allowed<T: Tool + llm_tool::RustTool + 'static>(
        &mut self,
        only_existing: bool,
        tool: T,
    ) {
        if only_existing && self.raw_tool(tool.name()).is_none() {
            return;
        }
        if let Err(e) = self.register_or_replace_llm_tool_nosync(tool) {
            tracing::warn!("failed to register async execution tool: {e}");
        }
    }

    pub(crate) fn rebind_async_execution_tools_nosync(&mut self) {
        self.bind_async_execution_tools_nosync(true);
    }

    pub(crate) fn bind_async_execution_tools_nosync(&mut self, only_existing: bool) {
        let ctx = self.execution_context().clone();
        let allowed_permissions: HashSet<_> = [
            Permission::Pure,
            Permission::ReadLocal,
            Permission::WriteLocal,
            Permission::Network,
            Permission::Dangerous,
        ]
        .into_iter()
        .filter(|perm| !self.policy().deny.contains(perm))
        .collect();

        self.register_async_tool_if_allowed(
            only_existing,
            crate::tools::AskQuestionTool::new(ctx.question_broker.clone()),
        );
        self.register_async_tool_if_allowed(
            only_existing,
            crate::tools::NotifyUserTool::new(ctx.notice_broker.clone()),
        );
        self.register_async_tool_if_allowed(
            only_existing,
            crate::tools::ScheduleTool::new(ctx.run_id.clone(), ctx.timer_wheel.clone())
                .with_clock(Arc::clone(&ctx.clock)),
        );
        ctx.subagent_supervisor
            .set_mailbox_hub(ctx.mailbox_hub.clone());
        self.register_async_tool_if_allowed(
            only_existing,
            crate::tools::ManageTasksTool::new(ctx.runtime.clone(), ctx.timer_wheel.clone())
                .with_subagent_supervisor(ctx.subagent_supervisor.clone())
                .with_mailbox_hub(ctx.mailbox_hub.clone())
                .with_owner_run_id(ctx.run_id.clone())
                .with_clock(Arc::clone(&ctx.clock)),
        );
        self.register_async_tool_if_allowed(
            only_existing,
            crate::mailbox::SendAgentMessageTool::new(ctx.mailbox_hub.clone())
                .with_subagent_supervisor(ctx.subagent_supervisor.clone())
                .with_runtime(ctx.runtime.clone())
                .with_sender_id(ctx.run_id.clone()),
        );
        self.register_async_tool_if_allowed(
            only_existing,
            crate::mailbox::ListAgentsTool::new(ctx.mailbox_hub.clone())
                .with_subagent_supervisor(ctx.subagent_supervisor.clone())
                .with_runtime(ctx.runtime.clone())
                .with_parent_id(ctx.run_id.clone()),
        );
        self.register_async_tool_if_allowed(
            only_existing,
            crate::subagent::ReportToParentTool::new(
                ctx.run_id.clone(),
                ctx.subagent_supervisor.clone(),
            ),
        );
        self.register_async_tool_if_allowed(
            only_existing,
            crate::tools::ConsultAdvisorTool::new(Arc::clone(&ctx.advisor_tracker)),
        );
        self.register_async_tool_if_allowed(
            only_existing,
            crate::mailbox::ListTrajectoriesTool::new(ctx.mailbox_hub.clone()),
        );
        self.register_async_tool_if_allowed(
            only_existing,
            crate::mailbox::GrepTrajectoriesTool::new(ctx.mailbox_hub.clone()),
        );
        self.register_async_tool_if_allowed(
            only_existing,
            crate::mailbox::ReadTrajectorySliceTool::new(ctx.mailbox_hub.clone()),
        );
        self.register_async_tool_if_allowed(
            only_existing,
            crate::tools::ConversationSearchTool::new(ctx.history_index.clone()),
        );
        let introspection_handle =
            crate::tools::RuntimeIntrospectionHandle::new(ctx.history_index.clone())
                .with_supervisor(ctx.subagent_supervisor.clone())
                .with_async_runtime(ctx.runtime.clone())
                .with_mailbox_hub(ctx.mailbox_hub.clone());
        self.register_async_tool_if_allowed(
            only_existing,
            crate::tools::RuntimeStatusTool::new(introspection_handle.clone()),
        );
        self.register_async_tool_if_allowed(
            only_existing,
            crate::tools::TrajectorySearchTool::new(introspection_handle),
        );
        if allowed_permissions.contains(&Permission::Pure) {
            self.register_async_tool_if_allowed(
                only_existing,
                crate::model_roster::ListModelsTool::from_rows(Vec::new()),
            );
        }
        let mobile_handle = ctx.mobile_intent_runtime.clone();
        self.register_async_tool_if_allowed(
            only_existing,
            crate::tools::AndroidIntentTool::new(mobile_handle.clone()),
        );
        self.register_async_tool_if_allowed(
            only_existing,
            crate::tools::AndroidBroadcastSubscribeTool::new(mobile_handle.clone()),
        );
        self.register_async_tool_if_allowed(
            only_existing,
            crate::tools::IosShortcutTool::new(mobile_handle.clone()),
        );
        self.register_async_tool_if_allowed(
            only_existing,
            crate::tools::IosLiveActivityTool::new(mobile_handle.clone()),
        );
        self.register_async_tool_if_allowed(
            only_existing,
            crate::tools::AiIntentReplyTool::new(mobile_handle.clone()),
        );
        self.register_async_tool_if_allowed(
            only_existing,
            crate::tools::MobileEventsPollTool::new(mobile_handle),
        );
        #[cfg_attr(
            not(all(feature = "tool-shell", not(target_arch = "wasm32"))),
            expect(
                clippy::redundant_clone,
                reason = "ctx is reused in the native tool-shell registration block below"
            )
        )]
        let subagent_ctx = ctx.clone();
        self.register_async_tool_if_allowed(
            only_existing,
            crate::tools::SpawnSubagentTool::new(self.policy().clone(), allowed_permissions)
                .with_execution_context(subagent_ctx),
        );
        self.bind_terminal_tools_nosync(only_existing);

        #[cfg(all(feature = "tool-shell", not(target_arch = "wasm32")))]
        {
            let existing_shell = self
                .get(&ToolName::new(crate::TOOL_NAME_SHELL))
                .and_then(|t| {
                    t.as_any()
                        .and_then(|a| a.downcast_ref::<crate::tools::ShellTool>())
                        .cloned()
                });
            if let Some(shell) = existing_shell {
                let mut rebound = shell.with_execution_control(self.execution_control().clone());
                if let Some(sink) = ctx.terminal_sink() {
                    rebound = rebound.with_terminal_sink(sink);
                }
                if let Err(e) = self.register_or_replace_llm_tool_nosync(rebound) {
                    tracing::warn!("failed to rebind shell tool terminal sink: {e}");
                }
            }
        }
    }

    pub(crate) fn bind_terminal_tools_nosync(&mut self, only_existing: bool) {
        let ctx = self.execution_context().clone();
        let fallback_terminal_session = Arc::new(crate::terminal::UserTerminalSession::new());
        if ctx.terminal_sink().is_none() {
            ctx.set_terminal_sink(Some(fallback_terminal_session.clone()));
        }
        let terminal_handle = crate::tools::SharedTerminalSinkHandle::new(
            Arc::clone(&ctx.terminal_sink),
            fallback_terminal_session,
        );
        self.register_async_tool_if_allowed(
            only_existing,
            crate::tools::TerminalReadTool::new(terminal_handle.clone()),
        );
        self.register_async_tool_if_allowed(
            only_existing,
            crate::tools::TerminalExecTool::new(terminal_handle.clone()),
        );
        self.register_async_tool_if_allowed(
            only_existing,
            crate::tools::TerminalSendInputTool::new(terminal_handle),
        );
    }

    pub(crate) fn rebind_async_execution_tools(&mut self) {
        self.rebind_async_execution_tools_nosync();
        if self.has_python_tool() {
            self.sync_python_tool();
        }
    }

    /// Creates a new `ToolRegistry` with the default desktop policy.
    #[must_use]
    pub fn with_default_policy() -> Self {
        Self::new(Policy::default_desktop())
    }

    /// Creates a new `ToolRegistry` with the default mobile policy.
    #[must_use]
    pub fn with_mobile_policy() -> Self {
        Self::new(Policy::default_mobile())
    }

    /// Creates a new `ToolRegistry` with a strict security policy.
    #[must_use]
    pub fn with_strict_policy() -> Self {
        Self::new(Policy::strict())
    }

    /// Creates a new `ToolRegistry` pre-populated with standard built-in tools and default configuration.
    #[must_use]
    pub fn with_builtins(policy: Policy) -> Self {
        Self::with_builtins_and_config(policy, &AgentConfig::default())
    }

    /// Creates a new `ToolRegistry` pre-populated with standard built-in tools and a shared [`crate::bookmarks::BookmarkStore`].
    #[must_use]
    pub fn with_builtins_and_bookmarks(
        policy: Policy,
        store: crate::bookmarks::BookmarkStore,
    ) -> Self {
        let mut registry = Self::with_builtins(policy);
        registry.register_bookmark_tools(store);
        registry
    }

    /// Creates a new `ToolRegistry` pre-populated with standard built-in tools configured by `config`.
    ///
    /// Also applies the `[tools].enabled_tools` and `[mcp].servers` enable/disable overrides
    /// from `config` via [`Self::apply_flm_config`] (`L84.A.4`), so every registry constructed
    /// from an [`AgentConfig`] honours them without a separate call.
    #[must_use]
    pub fn with_builtins_and_config(policy: Policy, config: &AgentConfig) -> Self {
        let mut registry = Self::new(policy);
        registry.apply_flm_config_nosync(config);
        registry.register_builtins(config);
        registry
    }

    pub(crate) fn register_bookmark_tools_nosync(
        &mut self,
        store: crate::bookmarks::BookmarkStore,
    ) {
        self.set_bookmark_store(store.clone());
        if let Err(e) = self.register_or_replace_llm_tool_nosync(
            crate::bookmarks::BookmarkAddTool::new(store.clone()),
        ) {
            tracing::warn!("failed to register bookmark_add tool: {e}");
        }
        if let Err(e) = self.register_or_replace_llm_tool_nosync(
            crate::bookmarks::BookmarkRemoveTool::new(store.clone()),
        ) {
            tracing::warn!("failed to register bookmark_remove tool: {e}");
        }
        if let Err(e) =
            self.register_or_replace_llm_tool_nosync(crate::bookmarks::BookmarkListTool::new(store))
        {
            tracing::warn!("failed to register bookmark_list tool: {e}");
        }
    }

    /// Registers `bookmark_add`, `bookmark_remove`, and `bookmark_list` bound to `store`.
    pub fn register_bookmark_tools(&mut self, store: crate::bookmarks::BookmarkStore) {
        self.register_bookmark_tools_nosync(store);
        if self.has_python_tool() {
            self.sync_python_tool();
        }
    }

    /// Attaches a [`crate::tools::device::HostDeviceBridge`] to this registry, registering all host device tools
    /// including `device_status` (`L80.B.6`).
    #[must_use]
    pub fn with_device_bridge(
        mut self,
        bridge: Arc<dyn crate::tools::device::HostDeviceBridge>,
    ) -> Self {
        self.set_device_bridge(bridge);
        self
    }

    /// Attaches a [`crate::tools::device::HostDeviceBridge`] to this registry, registering all host device tools
    /// including `device_status` (`L80.B.6`).
    pub fn set_device_bridge(&mut self, bridge: Arc<dyn crate::tools::device::HostDeviceBridge>) {
        if let Err(e) = crate::tools::register_all_device_tools(self, bridge) {
            tracing::warn!("failed to register host device tools: {e}");
        }
    }

    /// Registers all standard built-in tools for the agent runtime.
    ///
    /// Includes `clock`, `calculator`, `random`, `device_info`, `battery`, `wikipedia`, `ask_question`, `schedule`, `manage_tasks`, `spawn_subagent`, `memory_get`, `memory_put`, `conversation_search`, `http_fetch`, `http_request`, `web_fetch`, `web_search`, sandboxed `file_read`/`read_file`/`file_write`/`list_dir`/`edit_file`/`search_files`/`grep`, trajectory tools, device tools, `config_get`/`config_set`, `batch`, desktop `shell`, and sandboxed `python`.
    pub fn register_builtins(&mut self, config: &AgentConfig) {
        self.register_core_tools_nosync();
        self.register_network_and_fs_tools_nosync(config);
        let bridge: Arc<dyn crate::tools::HostDeviceBridge> =
            Arc::new(crate::tools::SystemHostDeviceBridge::shared());
        if let Err(e) = crate::tools::device_tools::register_all_device_tools_nosync(self, bridge) {
            tracing::warn!("failed to register default host device tools: {e}");
        }
        if !self.has_python_tool()
            && let Err(e) =
                self.register_or_replace_llm_tool_nosync(crate::tools::PythonTool::default())
        {
            tracing::warn!("failed to register placeholder python tool: {e}");
        }
        if !self
            .tools
            .contains_key(&ToolName::new(crate::names::TOOL_NAME_BATCH))
            && let Err(e) = self.register_or_replace_llm_tool_nosync(crate::tools::BatchTool::new(
                Arc::new(Self::new(self.policy().clone())),
            ))
        {
            tracing::warn!("failed to register placeholder batch tool: {e}");
        }
        self.sync_catalog();
    }

    /// Synchronizes the catalog across all registered tools, notifying observers and re-binding
    /// catalog-aware tools (including the embedded Python interpreter) (`L73.B.4`).
    pub fn sync_catalog(&mut self) {
        let specs: Vec<crate::tool::ToolSpec> = self.tools().map(|t| t.spec().clone()).collect();
        let mut enabled_tools = HashSet::new();
        for name in self.tools.keys() {
            if self.is_tool_enabled(name.as_str()) {
                enabled_tools.insert(name.clone());
            }
        }
        let snapshot = crate::catalog::ToolCatalogSnapshot::new(
            specs,
            enabled_tools,
            self.host_capabilities,
            self.workspace_context.clone(),
        );
        for tool in self.tools.values() {
            tool.on_catalog_updated(&snapshot);
        }
        self.sync_fs_sandbox_policy();
        if self
            .tools
            .contains_key(&ToolName::new(crate::names::TOOL_NAME_BATCH))
        {
            let batch_tool = crate::tools::BatchTool::new(Arc::new(self.clone_for_dispatch()));
            if let Err(e) = self.register_or_replace_llm_tool_nosync(batch_tool) {
                tracing::warn!("failed to rebind batch tool during sync_catalog: {e}");
            }
        }
        if self.has_python_tool() {
            self.sync_python_tool();
        }
    }

    /// Synchronizes the embedded `python` (`monty`) tool with all currently registered tools,
    /// policy, permission broker, and execution control handle.
    pub fn sync_python_tool(&mut self) {
        let mut python_tool = self
            .raw_tool(&ToolName::new(crate::tools::TOOL_NAME_PYTHON))
            .and_then(|t| t.as_any())
            .and_then(|a| a.downcast_ref::<crate::tools::PythonTool>())
            .map_or_else(crate::tools::PythonTool::default, Clone::clone)
            .with_async_runtime(
                self.execution_context().runtime.clone(),
                self.execution_context().run_id.clone(),
            );
        if let Some(backend) = self.execution_context().subagent_supervisor.backend() {
            python_tool.set_inference_backend(Some(backend));
        }
        python_tool.sync_from_registry(self);
        if self.scope == crate::registry::RegistryScope::Root && !self.is_child_subagent_registry()
        {
            self.execution_context()
                .timer_wheel
                .set_python_tool(python_tool.clone());
            if let Some(ref ws_ctx) = self.workspace_context {
                self.execution_context()
                    .timer_wheel
                    .set_workspace_root(Some(ws_ctx.snapshot().root.path));
            }
        }
        if let Err(e) = self.register_or_replace_llm_tool_nosync(python_tool) {
            tracing::warn!("failed to register python tool: {e}");
        }
    }

    pub(crate) fn register_observation_tool_nosync(
        &mut self,
        store: crate::observation::ObservationStore,
    ) {
        self.set_observation_store(store.clone());
        if let Err(e) = self.register_or_replace_llm_tool_nosync(
            crate::observation::ReadObservationTool::new(store),
        ) {
            tracing::warn!("failed to register read_observation tool: {e}");
        }
    }

    /// Replaces the observation store and re-binds `read_observation` to it.
    pub fn register_observation_tool(&mut self, store: crate::observation::ObservationStore) {
        self.register_observation_tool_nosync(store);
        if self.has_python_tool() {
            self.sync_python_tool();
        }
    }

    pub(crate) fn register_core_tools_nosync(&mut self) {
        self.set_observation_store(self.observation_store().clone());
        if let Err(e) = self.register_or_replace_llm_tool_nosync(
            crate::observation::ReadObservationTool::new(self.observation_store().clone()),
        ) {
            tracing::warn!("failed to register read_observation tool: {e}");
        }
        if let Err(e) =
            self.register_or_replace_llm_tool_nosync(crate::tools::DiscoverToolsTool::default())
        {
            tracing::warn!("failed to register discover_tools tool: {e}");
        }
        if let Err(e) = self.register_or_replace_llm_tool_nosync(crate::tools::ClockTool::new()) {
            tracing::warn!("failed to register clock tool: {e}");
        }
        if let Err(e) =
            self.register_or_replace_llm_tool_nosync(crate::tools::CalculatorTool::new())
        {
            tracing::warn!("failed to register calculator tool: {e}");
        }
        if let Err(e) = self.register_or_replace_llm_tool_nosync(crate::tools::RandomTool::new()) {
            tracing::warn!("failed to register random tool: {e}");
        }
        if let Err(e) =
            self.register_or_replace_llm_tool_nosync(crate::tools::DeviceInfoTool::new())
        {
            tracing::warn!("failed to register device_info tool: {e}");
        }
        if let Err(e) = self.register_or_replace_llm_tool_nosync(crate::tools::BatteryTool::new()) {
            tracing::warn!("failed to register battery tool: {e}");
        }
        if let Err(e) = self.register_or_replace_llm_tool_nosync(crate::tools::WikipediaTool::new())
        {
            tracing::warn!("failed to register wikipedia tool: {e}");
        }
        if let Err(e) =
            self.register_or_replace_llm_tool_nosync(crate::tools::ConfigGetTool::default())
        {
            tracing::warn!("failed to register config_get tool: {e}");
        }
        if let Err(e) =
            self.register_or_replace_llm_tool_nosync(crate::tools::ConfigSetTool::default())
        {
            tracing::warn!("failed to register config_set tool: {e}");
        }
        if let Err(e) = self.register_or_replace_llm_tool_nosync(
            crate::tools::StorageRecoveryTool::new(self.workspace_context.as_ref().map_or_else(
                || std::path::PathBuf::from("."),
                |ctx| ctx.snapshot().root.path,
            )),
        ) {
            tracing::warn!("failed to register storage_recovery tool: {e}");
        }

        self.bind_async_execution_tools_nosync(false);

        let mem_store = crate::tools::MemoryStore::new();
        self.register_memory_tools_nosync(mem_store);

        let todo_store = crate::tools::SharedTodoStore::new();
        if let Err(e) = self.register_or_replace_llm_tool_nosync(crate::tools::TodoWriteTool::new(
            todo_store.clone(),
        )) {
            tracing::warn!("failed to register todowrite tool: {e}");
        }
        if let Err(e) =
            self.register_or_replace_llm_tool_nosync(crate::tools::TodoReadTool::new(todo_store))
        {
            tracing::warn!("failed to register todoread tool: {e}");
        }

        let plan_root = self.workspace_context.as_ref().map_or_else(
            || std::path::PathBuf::from("."),
            |ctx| ctx.snapshot().root.path,
        );
        let plan_state = crate::tools::SharedPlanModeState::new(plan_root);
        if let Err(e) = self.register_or_replace_llm_tool_nosync(crate::tools::PlanEnterTool::new(
            plan_state.clone(),
        )) {
            tracing::warn!("failed to register plan_enter tool: {e}");
        }
        if let Err(e) =
            self.register_or_replace_llm_tool_nosync(crate::tools::PlanExitTool::new(plan_state))
        {
            tracing::warn!("failed to register plan_exit tool: {e}");
        }

        if self
            .raw_tool(&ToolName::new(
                crate::tools::TOOL_NAME_INSPECT_SIBLING_BRANCH,
            ))
            .is_none()
            && let Err(e) = self.register_or_replace_llm_tool_nosync(
                crate::tools::InspectSiblingBranchTool::default(),
            )
        {
            tracing::warn!("failed to register inspect_sibling_branch tool: {e}");
        }

        if self.bookmark_store().is_none() {
            self.register_bookmark_tools_nosync(crate::bookmarks::BookmarkStore::new());
        }
    }

    /// Registers core built-in tools bound to this registry's shared [`crate::delivery_guard::AsyncExecutionContext`] (`L72.B.3`).
    pub fn register_core_tools(&mut self) {
        self.register_core_tools_nosync();
        if self.has_python_tool() {
            self.sync_python_tool();
        }
    }

    pub(crate) fn register_network_and_fs_tools_nosync(&mut self, config: &AgentConfig) {
        #[cfg(target_arch = "wasm32")]
        let root_path = if config.sandbox.app_local_root.trim().is_empty() {
            flm_config::security::resolve_writable_temp_dir().join(FALLBACK_WORKSPACE_DIR_NAME)
        } else {
            std::path::PathBuf::from(config.sandbox.app_local_root.trim())
        };
        #[cfg(not(target_arch = "wasm32"))]
        let root_path = {
            let mut path = if config.sandbox.app_local_root.trim().is_empty() {
                flm_config::security::resolve_writable_temp_dir().join(FALLBACK_WORKSPACE_DIR_NAME)
            } else {
                crate::config::expand_tilde(std::path::Path::new(&config.sandbox.app_local_root))
            };
            if let Err(e) = std::fs::create_dir_all(&path) {
                let fallback = flm_config::security::resolve_writable_temp_dir()
                    .join(FALLBACK_WORKSPACE_DIR_NAME);
                tracing::warn!(
                    "failed to create app_local_root directory '{}': {e}; falling back to '{}'",
                    path.display(),
                    fallback.display()
                );
                if let Err(fallback_err) = std::fs::create_dir_all(&fallback) {
                    tracing::warn!(
                        "failed to create fallback workspace directory '{}': {fallback_err}",
                        fallback.display()
                    );
                } else {
                    path = fallback;
                }
            }
            path
        };

        if let Err(e) = self.register_or_replace_llm_tool_nosync(
            crate::tools::HttpRequestTool::new()
                .with_network_config(&config.network)
                .with_workspace_root(root_path.clone())
                .with_execution_mode(config.execution_mode())
                .with_filesystem_denylist(config.filesystem.denylist.clone()),
        ) {
            tracing::warn!("failed to register http_request tool: {e}");
        }
        if self
            .raw_tool(&ToolName::new(crate::names::TOOL_NAME_WEB_SEARCH))
            .is_none()
            && let Err(e) = self.register_or_replace_llm_tool_nosync(
                crate::tools::WebSearchTool::new(Arc::new(
                    crate::tools::search::HttpSearchProvider::default_provider()
                        .with_network_config(&config.network),
                )),
            )
        {
            tracing::warn!("failed to register web_search tool: {e}");
        }
        if self
            .raw_tool(&ToolName::new(crate::names::TOOL_NAME_HUB_SEARCH_MODELS))
            .is_none()
            && let Err(e) =
                self.register_or_replace_llm_tool_nosync(crate::tools::HubSearchModelsTool::new())
        {
            tracing::warn!("failed to register hub_search_models tool: {e}");
        }
        if self
            .raw_tool(&ToolName::new(
                crate::names::TOOL_NAME_PROPOSE_MODEL_DOWNLOAD,
            ))
            .is_none()
            && let Err(e) = self
                .register_or_replace_llm_tool_nosync(crate::tools::ProposeModelDownloadTool::new())
        {
            tracing::warn!("failed to register propose_model_download tool: {e}");
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Err(e) = self.register_or_replace_llm_tool_nosync(
                crate::tools::HttpFetchTool::new().with_network_config(&config.network),
            ) {
                tracing::warn!("failed to register http_fetch tool: {e}");
            }
            let web_fetch = crate::tools::WebFetchTool::new()
                .with_workspace_root(root_path.clone())
                .with_execution_mode(config.execution_mode())
                .with_network_config(&config.network);
            if let Err(e) = self.register_or_replace_llm_tool_nosync(web_fetch) {
                tracing::warn!("failed to register web_fetch tool: {e}");
            }
        }

        let mut read_skill_tool = crate::tools::ReadSkillTool::with_workspace_root(&root_path);
        if let Some(disc) = self
            .tools
            .get(&ToolName::new(crate::names::TOOL_NAME_DISCOVER_TOOLS))
            .and_then(|t| t.as_any())
            .and_then(|a| a.downcast_ref::<crate::tools::DiscoverToolsTool>())
        {
            read_skill_tool = read_skill_tool.with_group_state(disc.state().clone());
        }
        if let Err(e) = self.register_or_replace_llm_tool_nosync(read_skill_tool) {
            tracing::warn!("failed to register read_skill tool: {e}");
        }
        #[cfg(feature = "tool-webview")]
        {
            if let Err(e) = self.register_or_replace_llm_tool_nosync(
                crate::tools::WebViewInspectTool::new().with_workspace_root(&root_path),
            ) {
                tracing::warn!("failed to register webview_inspect tool: {e}");
            }
        }

        #[cfg(not(target_arch = "wasm32"))]
        match crate::tools::FsSandbox::new(&root_path) {
            Ok(sandbox) => {
                self.register_fs_tools_nosync(sandbox);
            }
            Err(err) => {
                tracing::warn!("failed to initialize FsSandbox for builtins: {err}");
            }
        }

        #[cfg(all(feature = "tool-shell", not(target_arch = "wasm32")))]
        {
            let shell = crate::tools::ShellTool::new(config.clone())
                .with_workspace_root(root_path.clone())
                .with_default_cwd(root_path)
                .with_execution_mode(config.execution_mode())
                .with_execution_control(self.execution_control().clone());
            if let Err(e) = self.register_or_replace_llm_tool_nosync(shell) {
                tracing::warn!("failed to register shell tool: {e}");
            }
        }
    }

    pub(crate) fn register_fs_tools_nosync(&mut self, sandbox: crate::tools::FsSandbox) {
        if let Some(ms) = self.memory_store()
            && ms.vault_dir().is_none()
        {
            ms.set_vault_dir(sandbox.root().join(".flm").join("memory"));
        }
        if let Err(e) = self
            .register_or_replace_llm_tool_nosync(crate::tools::FileReadTool::new(sandbox.clone()))
        {
            tracing::warn!("failed to register file_read tool: {e}");
        }
        if let Err(e) = self
            .register_or_replace_llm_tool_nosync(crate::tools::ReadFileTool::new(sandbox.clone()))
        {
            tracing::warn!("failed to register read_file tool: {e}");
        }
        let lsp_tool = Arc::new(crate::hardening::LspDiagnosticsTool::new(sandbox.clone()));
        let post_edit_pipeline = crate::hardening::PostEditPipeline::new(sandbox.clone())
            .with_lsp_tool(Arc::clone(&lsp_tool));

        if let Err(e) = self.register_or_replace_llm_tool_nosync(
            crate::hardening::WriteFileTool::with_pipeline(
                sandbox.clone(),
                post_edit_pipeline.clone(),
            ),
        ) {
            tracing::warn!("failed to register file_write tool: {e}");
        }
        if let Err(e) = self.register_or_replace_llm_tool_nosync(
            crate::hardening::WriteFileAliasTool::new(sandbox.clone(), post_edit_pipeline.clone()),
        ) {
            tracing::warn!("failed to register write_file tool: {e}");
        }
        if let Err(e) = self
            .register_or_replace_llm_tool_nosync(crate::tools::ListDirTool::new(sandbox.clone()))
        {
            tracing::warn!("failed to register list_dir tool: {e}");
        }
        if let Err(e) =
            self.register_or_replace_llm_tool_nosync(crate::hardening::EditFileTool::with_pipeline(
                sandbox.clone(),
                post_edit_pipeline.clone(),
            ))
        {
            tracing::warn!("failed to register edit_file tool: {e}");
        }
        if let Err(e) = self.register_or_replace_llm_tool_nosync(
            crate::hardening::ApplyPatchTool::with_pipeline(
                sandbox.clone(),
                post_edit_pipeline.clone(),
            ),
        ) {
            tracing::warn!("failed to register apply_patch tool: {e}");
        }
        if let Err(e) = self.register_or_replace_llm_tool_nosync(
            crate::hardening::MultiEditTool::with_pipeline(sandbox.clone(), post_edit_pipeline),
        ) {
            tracing::warn!("failed to register multiedit tool: {e}");
        }
        if let Err(e) = self.register_or_replace_llm_tool_nosync(
            crate::hardening::CodeSearchTool::new(sandbox.clone()),
        ) {
            tracing::warn!("failed to register codesearch tool: {e}");
        }
        if let Err(e) =
            self.register_or_replace_llm_tool_nosync(crate::tools::LspTool::with_config(
                sandbox.clone(),
                Arc::new(std::sync::RwLock::new(sandbox.lsp_config())),
            ))
        {
            tracing::warn!("failed to register lsp tool: {e}");
        }
        if let Err(e) = self.register_or_replace_llm_tool_nosync((*lsp_tool).clone()) {
            tracing::warn!("failed to register lsp_diagnostics tool: {e}");
        }
        if let Err(e) = self.register_or_replace_llm_tool_nosync(
            crate::tools::SearchFilesTool::new(sandbox.clone()),
        ) {
            tracing::warn!("failed to register search_files tool: {e}");
        }
        if let Err(e) =
            self.register_or_replace_llm_tool_nosync(crate::tools::GrepTool::new(sandbox.clone()))
        {
            tracing::warn!("failed to register grep tool: {e}");
        }
        if let Err(e) = self
            .register_or_replace_llm_tool_nosync(crate::tools::FindFilesTool::new(sandbox.clone()))
        {
            tracing::warn!("failed to register find_files tool: {e}");
        }
        if let Err(e) =
            self.register_or_replace_llm_tool_nosync(crate::tools::GlobTool::new(sandbox.clone()))
        {
            tracing::warn!("failed to register glob tool: {e}");
        }
        if let Err(e) =
            self.register_or_replace_llm_tool_nosync(crate::tools::FsStatTool::new(sandbox.clone()))
        {
            tracing::warn!("failed to register fs_stat tool: {e}");
        }
        if let Err(e) =
            self.register_or_replace_llm_tool_nosync(crate::tools::FsCopyTool::new(sandbox.clone()))
        {
            tracing::warn!("failed to register fs_copy tool: {e}");
        }
        if let Err(e) = self
            .register_or_replace_llm_tool_nosync(crate::tools::FsDeleteTool::new(sandbox.clone()))
        {
            tracing::warn!("failed to register fs_delete tool: {e}");
        }
        if let Err(e) =
            self.register_or_replace_llm_tool_nosync(crate::tools::FsMoveTool::new(sandbox.clone()))
        {
            tracing::warn!("failed to register fs_move tool: {e}");
        }
        if let Err(e) = self
            .register_or_replace_llm_tool_nosync(crate::tools::VcsStatusTool::new(sandbox.clone()))
        {
            tracing::warn!("failed to register vcs_status tool: {e}");
        }
        if let Err(e) = self
            .register_or_replace_llm_tool_nosync(crate::tools::VcsDiffTool::new(sandbox.clone()))
        {
            tracing::warn!("failed to register vcs_diff tool: {e}");
        }
        if let Err(e) =
            self.register_or_replace_llm_tool_nosync(crate::tools::VcsLogTool::new(sandbox.clone()))
        {
            tracing::warn!("failed to register vcs_log tool: {e}");
        }
        if let Err(e) = self
            .register_or_replace_llm_tool_nosync(crate::tools::VcsBlameTool::new(sandbox.clone()))
        {
            tracing::warn!("failed to register vcs_blame tool: {e}");
        }
        if let Err(e) = self
            .register_or_replace_llm_tool_nosync(crate::tools::VcsRestoreTool::new(sandbox.clone()))
        {
            tracing::warn!("failed to register vcs_restore tool: {e}");
        }
        if let Some(existing_http_req) = self
            .tools
            .get(&ToolName::new(crate::tools::TOOL_NAME_HTTP_REQUEST))
            .and_then(|t| t.as_any())
            .and_then(|a| a.downcast_ref::<crate::tools::HttpRequestTool>())
            .cloned()
            && let Err(e) = self.register_or_replace_llm_tool_nosync(
                existing_http_req.with_workspace_root(sandbox.root().to_path_buf()),
            )
        {
            tracing::warn!("failed to update http_request workspace_root: {e}");
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(existing_web_fetch) = self
            .tools
            .get(&ToolName::new(crate::tools::TOOL_NAME_WEB_FETCH))
            .and_then(|t| t.as_any())
            .and_then(|a| a.downcast_ref::<crate::tools::WebFetchTool>())
            .cloned()
            && let Err(e) = self.register_or_replace_llm_tool_nosync(
                existing_web_fetch.with_workspace_root(sandbox.root().to_path_buf()),
            )
        {
            tracing::warn!("failed to update web_fetch workspace_root: {e}");
        }
        #[cfg(feature = "tool-webview")]
        if self
            .tools
            .contains_key(&ToolName::new(crate::names::TOOL_NAME_WEBVIEW_INSPECT))
            && let Err(e) = self.register_or_replace_llm_tool_nosync(
                crate::tools::WebViewInspectTool::new()
                    .with_workspace_root(sandbox.root().to_path_buf()),
            )
        {
            tracing::warn!("failed to update webview_inspect workspace_root: {e}");
        }
        if let Some(plan_enter) = self
            .tools
            .get(&ToolName::new(crate::tools::TOOL_NAME_PLAN_ENTER))
            .and_then(|t| t.as_any())
            .and_then(|a| a.downcast_ref::<crate::tools::PlanEnterTool>())
        {
            plan_enter
                .state()
                .set_workspace_root(sandbox.root().to_path_buf());
        }
        if let Err(e) =
            self.register_or_replace_llm_tool_nosync(crate::tools::VcsCloneTool::new(sandbox))
        {
            tracing::warn!("failed to register vcs_clone tool: {e}");
        }
    }

    /// Registers sandboxed filesystem, search, and VCS tools bound to `sandbox`.
    ///
    /// Includes `file_read`, `read_file`, `file_write`, `list_dir`, `edit_file`, `apply_patch`, `search_files`, `grep`, `find_files`, `glob`, `fs_stat`, `fs_copy`, `fs_delete`, `fs_move`, `vcs_status`, `vcs_diff`, `vcs_log`, `vcs_blame`, and `vcs_restore`.
    pub fn register_fs_tools(&mut self, sandbox: crate::tools::FsSandbox) {
        self.register_fs_tools_nosync(sandbox);
        if self.has_python_tool() {
            self.sync_python_tool();
        }
    }

    /// Enables or disables all registered tools belonging to `group` (`L98.E.1`).
    pub fn set_group_enabled(&mut self, group: crate::catalog::ToolGroup, enabled: bool) {
        if group == crate::catalog::ToolGroup::Core && !enabled {
            return;
        }
        if enabled {
            let names = self.tool_names();
            for tn in names {
                if crate::catalog::ToolGroup::for_tool_name(tn.as_str()) == group {
                    self.set_tool_enabled(tn.as_str(), true);
                }
            }
        }
        if let Some(disc) = self
            .raw_tool(&ToolName::new(crate::names::TOOL_NAME_DISCOVER_TOOLS))
            .and_then(|t| t.as_any())
            .and_then(|a| a.downcast_ref::<crate::tools::DiscoverToolsTool>())
        {
            if enabled {
                disc.state().enable_group(group);
            } else {
                disc.state().disable_group(group);
            }
        }
        self.sync_catalog();
    }

    /// Registers the `http_fetch` tool with custom configuration into the registry.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn register_http_tool(&mut self, tool: crate::tools::HttpFetchTool) {
        if let Err(e) = self.register_or_replace_llm_tool(tool) {
            tracing::warn!("failed to register custom http_fetch tool: {e}");
        }
    }

    /// Registers the `web_search` tool with custom configuration into the registry.
    pub fn register_search_tool(&mut self, tool: crate::tools::WebSearchTool) {
        if let Err(e) = self.register_or_replace_llm_tool(tool) {
            tracing::warn!("failed to register custom web_search tool: {e}");
        }
    }

    /// Registers the `shell` tool with custom configuration into the registry (desktop only).
    #[cfg(all(feature = "tool-shell", not(target_arch = "wasm32")))]
    pub fn register_shell_tool(&mut self, tool: crate::tools::ShellTool) {
        if let Err(e) = self.register_or_replace_llm_tool(tool) {
            tracing::warn!("failed to register custom shell tool: {e}");
        }
    }

    /// Registers host device tools (`device_status`, `media_ocr`, `calendar_query`, `calendar_create`,
    /// `contacts_search`, `device_location`, `external_intent`, `health_summary`, `notification_schedule`,
    /// and `webview`) backed by `bridge` (`L80.B.6`).
    ///
    /// # Errors
    /// Returns [`RegistryError`] if tool registration fails.
    pub fn register_device_tools(
        &mut self,
        bridge: Arc<dyn crate::tools::HostDeviceBridge>,
    ) -> Result<(), RegistryError> {
        crate::tools::register_all_device_tools(self, bridge)
    }

    /// Registers a tool that implements both [`Tool`] and [`llm_tool::RustTool`] into both
    /// `self.tools` and `self.inner` (`llm_tool::ToolRegistry`).
    ///
    /// # Errors
    /// Returns [`RegistryError::InvalidToolName`] if the tool name is invalid.
    pub fn register_or_replace_llm_tool<T: Tool + llm_tool::RustTool + 'static>(
        &mut self,
        tool: T,
    ) -> Result<Option<Arc<dyn Tool>>, RegistryError> {
        let prev = self.register_or_replace_llm_tool_nosync(tool)?;
        if self.has_python_tool() {
            self.sync_python_tool();
        }
        Ok(prev)
    }
}

mod registry_builtins_tail;
