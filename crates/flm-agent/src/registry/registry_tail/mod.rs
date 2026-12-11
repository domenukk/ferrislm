//! Submodule `registry_tail` extracted from `registry.rs` (`L113.B`).

pub(super) use super::*;

impl ToolRegistry {
    /// Creates a new empty `ToolRegistry` with the provided [`Policy`].
    #[must_use]
    pub fn new(mut policy: Policy) -> Self {
        policy.reconcile_overrides_and_permissions();
        let execution_control =
            crate::execution_control::ExecutionControlHandle::new(policy.max_tool_memory_bytes);
        let execution_context =
            crate::delivery_guard::AsyncExecutionContext::new(DEFAULT_SCHEDULE_OWNER_RUN_ID);
        let tool_context = llm_tool::ToolContext::new();
        if let Err(err) = tool_context.set_ext(crate::tool::LastToolCallMetadataSlot::new()) {
            tracing::warn!(error = %err, "failed attaching LastToolCallMetadataSlot to ToolContext");
        }
        if let Err(err) = tool_context.set_ext(crate::tool::ActiveCallerIdSlot::new()) {
            tracing::warn!(error = %err, "failed attaching ActiveCallerIdSlot to ToolContext");
        }
        if let Err(err) = tool_context.set_ext(InheritedTurnTaintSlot::new()) {
            tracing::warn!(error = %err, "failed attaching InheritedTurnTaintSlot to ToolContext");
        }
        Self {
            tools: HashMap::new(),
            cached_specs: Arc::new(std::sync::OnceLock::new()),
            policy,
            bookmark_store: None,
            broker: None,
            disabled_tools: HashSet::new(),
            disabled_mcp_servers: HashSet::new(),
            execution_control,
            execution_context,
            host_capabilities: HostCapabilities::for_current_platform(),
            workspace_context: None,
            observation_store: crate::observation::ObservationStore::in_memory(),
            inner: llm_tool::ToolRegistry::new(),
            tool_context,
            inner_permissions: HashMap::new(),
            inner_registrars: HashMap::new(),
            tools_config: flm_config::ToolsConfig::default(),
            dynamic_disabled_tools: Arc::new(std::sync::RwLock::new(HashSet::new())),
            dynamic_tools_config: Arc::new(std::sync::RwLock::new(
                flm_config::ToolsConfig::default(),
            )),
            dynamic_specs_override: Arc::new(std::sync::RwLock::new(None)),
            #[cfg(feature = "tool-webview")]
            dynamic_web_sandbox_config: Arc::new(std::sync::RwLock::new(None)),
            dynamic_policy_override: Arc::new(std::sync::RwLock::new(None)),
            scope: RegistryScope::Root,
        }
    }

    /// Returns `true` if `"python"` is currently in `self.tools`.
    #[must_use]
    pub(crate) fn has_python_tool(&self) -> bool {
        self.tools
            .contains_key(&ToolName::new(crate::tools::TOOL_NAME_PYTHON))
    }

    /// Returns `true` if `name` is registered in `self.tools` or `self.inner_permissions`.
    #[must_use]
    pub fn has_tool(&self, name: &ToolName) -> bool {
        self.tools.contains_key(name) || self.inner_permissions.contains_key(name)
    }

    /// Returns a raw reference to a registered tool regardless of enablement or host capabilities.
    #[must_use]
    pub(crate) fn raw_tool(&self, name: &ToolName) -> Option<&Arc<dyn Tool>> {
        self.tools.get(name)
    }

    pub(crate) fn set_bookmark_store(&mut self, store: crate::bookmarks::BookmarkStore) {
        self.bookmark_store = Some(store);
    }

    pub(crate) fn set_observation_store(&mut self, store: crate::observation::ObservationStore) {
        self.observation_store = store;
    }

    /// Returns a reference to the session [`crate::bookmarks::BookmarkStore`] if registered.
    #[must_use]
    pub const fn bookmark_store(&self) -> Option<&crate::bookmarks::BookmarkStore> {
        self.bookmark_store.as_ref()
    }

    /// Returns the shared [`crate::observation::ObservationStore`] backing `read_observation`.
    #[must_use]
    pub const fn observation_store(&self) -> &crate::observation::ObservationStore {
        &self.observation_store
    }

    pub(crate) fn set_permission_broker_nosync(
        &mut self,
        broker: Arc<dyn crate::broker::PermissionBroker>,
    ) {
        self.broker = Some(broker);
    }

    /// Sets the interactive [`crate::broker::PermissionBroker`] on this registry and re-synchronizes the tool catalog.
    pub fn set_permission_broker(&mut self, broker: Arc<dyn crate::broker::PermissionBroker>) {
        self.set_permission_broker_nosync(broker);
        self.sync_catalog();
    }

    /// Returns a reference to the shared per-run [`crate::delivery_guard::AsyncExecutionContext`] (`L72.B.3`).
    #[must_use]
    pub const fn execution_context(&self) -> &crate::delivery_guard::AsyncExecutionContext {
        &self.execution_context
    }

    /// Injects a shared [`crate::delivery_guard::AsyncExecutionContext`] into this registry and
    /// re-wires the built-in asynchronous tools (`schedule`, `manage_tasks`, `spawn_subagent`,
    /// `report_to_parent`, `ask_question`) if already registered (`L72.B.3`).
    #[must_use]
    pub fn with_execution_context(
        mut self,
        ctx: crate::delivery_guard::AsyncExecutionContext,
    ) -> Self {
        self.set_execution_context(ctx);
        self
    }

    fn has_async_execution_tools(&self) -> bool {
        [
            crate::tools::TOOL_NAME_SCHEDULE,
            crate::tools::TOOL_NAME_MANAGE_TASKS,
            crate::tools::TOOL_NAME_SPAWN_SUBAGENT,
            crate::names::TOOL_NAME_TERMINAL_READ,
            crate::mailbox::TOOL_NAME_SEND_MESSAGE,
            crate::mailbox::TOOL_NAME_LIST_AGENTS,
            crate::subagent::TOOL_NAME_REPORT_TO_PARENT,
            crate::mailbox::TOOL_NAME_LIST_TRAJECTORIES,
            crate::mailbox::TOOL_NAME_GREP_TRAJECTORIES,
            crate::mailbox::TOOL_NAME_READ_TRAJECTORY_SLICE,
            crate::tools::TOOL_NAME_RUNTIME_STATUS,
            crate::tools::TOOL_NAME_TRAJECTORY_SEARCH,
            crate::TOOL_NAME_CONVERSATION_SEARCH,
            crate::tools::TOOL_NAME_ASK_QUESTION,
            crate::tools::TOOL_NAME_NOTIFY_USER,
            crate::tools::TOOL_NAME_CONSULT_ADVISOR,
        ]
        .into_iter()
        .any(|name| self.raw_tool(&ToolName::new(name)).is_some())
    }

    pub(crate) fn set_execution_context_nosync(
        &mut self,
        ctx: crate::delivery_guard::AsyncExecutionContext,
    ) {
        self.execution_context = ctx;
        if self.has_async_execution_tools() {
            self.rebind_async_execution_tools_nosync();
        }
    }

    /// Replaces the [`crate::delivery_guard::AsyncExecutionContext`] on this registry and re-binds
    /// any registered async tools (`L72.B.3`).
    pub fn set_execution_context(&mut self, ctx: crate::delivery_guard::AsyncExecutionContext) {
        let had_async = self.has_async_execution_tools();
        self.set_execution_context_nosync(ctx);
        if had_async {
            if self.has_python_tool() {
                self.sync_python_tool();
            }
        } else {
            self.sync_catalog();
        }
    }

    /// Attaches a [`crate::terminal::TerminalExecutionSink`] to this registry's execution context and rebinds terminal tools (`L92.C.1`).
    pub fn set_terminal_sink(
        &mut self,
        sink: Option<Arc<dyn crate::terminal::TerminalExecutionSink>>,
    ) {
        let has_sink = sink.is_some();
        self.execution_context.set_terminal_sink(sink);
        if has_sink {
            self.bind_terminal_tools_nosync(false);
        }
        self.rebind_async_execution_tools();
        self.sync_catalog();
    }

    /// Builder method attaching a [`crate::terminal::TerminalExecutionSink`] to this registry (`L92.C.1`).
    #[must_use]
    pub fn with_terminal_sink(
        mut self,
        sink: Arc<dyn crate::terminal::TerminalExecutionSink>,
    ) -> Self {
        self.set_terminal_sink(Some(sink));
        self
    }

    /// Updates the per-session `share_with_agent` privacy gate on the active terminal sink (`L92.C.1`).
    pub fn set_terminal_share_with_agent(&self, share: bool) {
        if let Some(sink) = self.execution_context.terminal_sink() {
            sink.set_share_with_agent(share);
        }
    }

    /// Returns whether the active terminal session allows agent access (`share_with_agent == true`, `L92.C.1`).
    #[must_use]
    pub fn is_terminal_shared_with_agent(&self) -> bool {
        self.execution_context
            .terminal_sink()
            .is_none_or(|s| s.is_shared_with_agent())
    }

    /// Returns a reference to the optional [`crate::broker::PermissionBroker`].
    #[must_use]
    pub fn permission_broker(&self) -> Option<&Arc<dyn crate::broker::PermissionBroker>> {
        self.broker.as_ref()
    }

    /// Returns a reference to the shared [`crate::execution_control::ExecutionControlHandle`].
    #[must_use]
    pub const fn execution_control(&self) -> &crate::execution_control::ExecutionControlHandle {
        &self.execution_control
    }

    pub(crate) fn set_execution_control_nosync(
        &mut self,
        control: crate::execution_control::ExecutionControlHandle,
    ) {
        self.execution_control = control;
        #[cfg(all(feature = "tool-shell", not(target_arch = "wasm32")))]
        if let Some(shell) = self
            .tools
            .get(&ToolName::new(crate::names::TOOL_NAME_SHELL))
            .and_then(|t| t.as_any())
            .and_then(|a| a.downcast_ref::<crate::tools::ShellTool>())
            .cloned()
        {
            let control_clone = self.execution_control.clone();
            if let Err(e) = self
                .register_or_replace_llm_tool_nosync(shell.with_execution_control(control_clone))
            {
                tracing::warn!("failed to rebind shell tool execution_control: {e}");
            }
        }
    }

    /// Replaces the shared [`crate::execution_control::ExecutionControlHandle`] and re-synchronizes the catalog.
    pub fn set_execution_control(
        &mut self,
        control: crate::execution_control::ExecutionControlHandle,
    ) {
        self.set_execution_control_nosync(control);
        self.sync_catalog();
    }

    /// Forks a conversation-scoped [`ToolRegistry`] from `self` so concurrent turns across
    /// distinct conversations do not clobber each other's `run_id`, `observation_store` scope,
    /// `PythonTool` bridge state, `ShellTool` working directory, or `ExecutionControlHandle`.
    #[must_use]
    pub fn fork_for_conversation(
        &self,
        conv_id: ConversationId,
        execution_control: crate::execution_control::ExecutionControlHandle,
    ) -> Self {
        let mut forked = self.clone_for_dispatch();
        forked.scope = RegistryScope::ScopedFork;
        forked.execution_control = execution_control;
        let scoped_obs = self.observation_store.with_scope(conv_id.clone());
        forked.set_observation_store(scoped_obs.clone());
        if forked
            .tools
            .contains_key(&ToolName::new(crate::names::TOOL_NAME_READ_OBSERVATION))
            && let Err(e) = forked.register_or_replace_llm_tool_nosync(
                crate::observation::ReadObservationTool::new(scoped_obs),
            )
        {
            tracing::warn!("failed to rebind read_observation in fork_for_conversation: {e}");
        }
        #[cfg(all(feature = "tool-shell", not(target_arch = "wasm32")))]
        if let Some(shell) = forked
            .tools
            .get(&ToolName::new(crate::names::TOOL_NAME_SHELL))
            .and_then(|t| t.as_any())
            .and_then(|a| a.downcast_ref::<crate::tools::ShellTool>())
            .cloned()
        {
            let forked_shell = shell
                .fork_workspace_context()
                .with_execution_control(forked.execution_control.clone());
            if let Err(e) = forked.register_or_replace_llm_tool_nosync(forked_shell) {
                tracing::warn!("failed to fork shell tool in fork_for_conversation: {e}");
            }
        }
        if let Some(py) = forked
            .tools
            .get(&ToolName::new(crate::tools::TOOL_NAME_PYTHON))
            .and_then(|t| t.as_any())
            .and_then(|a| a.downcast_ref::<crate::tools::PythonTool>())
            .cloned()
        {
            let forked_py = py.fork_bridge_state(Some(conv_id.clone()));
            if let Err(e) = forked.register_or_replace_llm_tool_nosync(forked_py) {
                tracing::warn!("failed to fork python tool in fork_for_conversation: {e}");
            }
        }
        let mut exec_ctx = forked.execution_context().clone();
        forked.tool_context = self.tool_context.with_caller(conv_id.0.clone());
        exec_ctx.run_id = conv_id.0;
        forked.set_execution_context_nosync(exec_ctx);
        if forked.has_python_tool() {
            forked.sync_python_tool();
        }
        forked
    }

    /// Returns a reference to the active [`crate::sandbox::SharedWorkspaceContext`], if configured (`L73.A.1`).
    #[must_use]
    pub const fn workspace_context(&self) -> Option<&crate::sandbox::SharedWorkspaceContext> {
        self.workspace_context.as_ref()
    }

    /// Resolves the effective workspace root directory across `workspace_context`, `fs_sandbox()`,
    /// `policy.active_workspace`, and the registered `webview_inspect` tool.
    ///
    /// The file tools' sandbox ranks above `policy.active_workspace`: hosts such as `flm-chat` set
    /// the latter to the app store directory to scope permission grants, while `file_write` puts
    /// pages under the sandbox root, so `webview_inspect` must resolve them against the sandbox.
    #[must_use]
    pub fn effective_workspace_root(&self) -> Option<std::path::PathBuf> {
        if let Some(ctx) = &self.workspace_context {
            return Some(ctx.snapshot().root.path);
        }
        if let Some(sb) = self.fs_sandbox() {
            return Some(sb.root().to_path_buf());
        }
        if let Some(root) = &self.policy.active_workspace {
            return Some(root.clone());
        }
        #[cfg(feature = "tool-webview")]
        {
            self.tools
                .get(&ToolName::new(crate::names::TOOL_NAME_WEBVIEW_INSPECT))
                .and_then(|t| t.as_any())
                .and_then(|a| a.downcast_ref::<crate::tools::WebViewInspectTool>())
                .and_then(|wv| wv.workspace_root().map(std::path::Path::to_path_buf))
        }
        #[cfg(not(feature = "tool-webview"))]
        {
            None
        }
    }

    pub(crate) fn set_workspace_context_nosync(
        &mut self,
        ctx: crate::sandbox::SharedWorkspaceContext,
    ) {
        #[cfg(feature = "tool-webview")]
        let root_path = ctx.snapshot().root.path;
        self.workspace_context = Some(ctx);
        #[cfg(feature = "tool-webview")]
        if self
            .tools
            .contains_key(&ToolName::new(crate::names::TOOL_NAME_WEBVIEW_INSPECT))
        {
            let mut updated_wv = crate::tools::WebViewInspectTool::new()
                .with_js_hooks(crate::tools::webview_backend::WebSandboxJsHookRegistry::shared())
                .with_workspace_root(root_path);
            if let Some(ws_cfg) = self.effective_web_sandbox_config() {
                updated_wv = updated_wv.with_sandbox_config(ws_cfg);
            }
            if let Err(err) = self.register_or_replace_llm_tool_nosync(updated_wv) {
                tracing::warn!(error = %err, "failed to rebind webview_inspect workspace_root");
            }
        }
    }

    /// Configures the active [`crate::sandbox::SharedWorkspaceContext`] on this registry (`L73.A.1`).
    pub fn set_workspace_context(&mut self, ctx: crate::sandbox::SharedWorkspaceContext) {
        self.set_workspace_context_nosync(ctx);
        self.sync_catalog();
    }

    /// Sets the active [`crate::sandbox::SharedWorkspaceContext`] on this registry builder (`L73.A.1`).
    #[must_use]
    pub fn with_workspace_context(mut self, ctx: crate::sandbox::SharedWorkspaceContext) -> Self {
        self.set_workspace_context(ctx);
        self
    }

    /// Returns a reference to the active host platform capabilities (`L73.A.2`).
    #[must_use]
    pub const fn platform_capabilities(&self) -> &HostCapabilities {
        &self.host_capabilities
    }

    /// Sets the active host platform capabilities, clearing cached specs (`L73.A.2`).
    pub fn set_host_capabilities(&mut self, caps: HostCapabilities) {
        self.host_capabilities = caps;
        self.cached_specs = Arc::new(std::sync::OnceLock::new());
        self.sync_catalog();
    }

    /// Configures the active host platform capabilities on this registry (`L73.A.2`).
    #[must_use]
    pub fn with_host_capabilities(mut self, caps: HostCapabilities) -> Self {
        self.set_host_capabilities(caps);
        self
    }

    pub(crate) fn register_or_replace_llm_tool_nosync<T: Tool + llm_tool::RustTool + 'static>(
        &mut self,
        tool: T,
    ) -> Result<Option<Arc<dyn Tool>>, RegistryError> {
        #[cfg(feature = "tool-webview")]
        let mut tool = tool;
        let name = tool.name().clone();
        if !is_valid_tool_name(name.as_str()) {
            return Err(RegistryError::InvalidToolName {
                name: name.0,
                reason: "tool name must match ^[a-z][a-z0-9_]{0,63}$".to_owned(),
            });
        }
        #[cfg(feature = "tool-webview")]
        if name.as_str() == crate::names::TOOL_NAME_WEBVIEW_INSPECT
            && let Some(wv) =
                <dyn std::any::Any>::downcast_mut::<crate::tools::WebViewInspectTool>(&mut tool)
        {
            let existing_dyn = self
                .dynamic_web_sandbox_config
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            if wv.sandbox_config() != &crate::tools::webview_backend::WebSandboxConfig::default() {
                *self
                    .dynamic_web_sandbox_config
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) =
                    Some(wv.sandbox_config().clone());
            } else if let Some(ws_cfg) = existing_dyn {
                *wv = wv.clone().with_sandbox_config(ws_cfg);
            }
        }
        let arc_tool: Arc<T> = Arc::new(tool);
        if let Err(err) = self
            .inner
            .try_register(crate::tool::SharedRustTool(Arc::clone(&arc_tool)))
        {
            tracing::debug!(?err, tool = %name, "llm_tool::ToolRegistry registration replaced or skipped");
        }
        self.inner_permissions
            .insert(name.clone(), arc_tool.permission());
        let arc_for_clone: Arc<T> = Arc::clone(&arc_tool);
        self.inner_registrars.insert(
            name.clone(),
            Arc::new(move |inner_reg: &mut llm_tool::ToolRegistry| {
                if let Err(err) =
                    inner_reg.try_register(crate::tool::SharedRustTool(Arc::clone(&arc_for_clone)))
                {
                    tracing::debug!(?err, "llm_tool::ToolRegistry clone registration skipped");
                }
            }),
        );
        self.cached_specs = Arc::new(std::sync::OnceLock::new());
        let dyn_tool: Arc<dyn Tool> = arc_tool;
        Ok(self.tools.insert(name, dyn_tool))
    }

    /// Registers a statically-typed `#[llm_tool]` inner tool with an explicitly declared [`Permission`] (`L84.A.9`).
    ///
    /// # Errors
    /// Returns [`RegistryError::InvalidToolName`] if the tool name does not conform to the pattern,
    /// or [`RegistryError::DuplicateTool`] if a tool with the same name is already registered.
    pub fn register_inner_with_permission<T: llm_tool::RustTool + Clone + Send + Sync + 'static>(
        &mut self,
        tool: T,
        permission: Permission,
    ) -> Result<(), RegistryError> {
        let name = ToolName::new(T::NAME);
        if !is_valid_tool_name(name.as_str()) {
            return Err(RegistryError::InvalidToolName {
                name: name.0,
                reason: "tool name must match ^[a-z][a-z0-9_]{0,63}$".to_owned(),
            });
        }
        if self.tools.contains_key(&name) || self.inner.contains(name.as_str()) {
            return Err(RegistryError::DuplicateTool(name));
        }
        let tool_for_clone = tool.clone();
        let adapter: Arc<dyn Tool> = Arc::new(
            crate::tool::RustToolAdapter::new(tool.clone(), permission)
                .with_tool_context(self.tool_context.clone()),
        );
        if let Err(err) = self.inner.try_register(tool) {
            tracing::debug!(?err, tool = %name, "llm_tool::ToolRegistry registration failed");
            return Err(RegistryError::DuplicateTool(name));
        }
        self.tools.insert(name.clone(), adapter);
        self.inner_permissions.insert(name.clone(), permission);
        self.inner_registrars.insert(
            name,
            Arc::new(move |inner_reg: &mut llm_tool::ToolRegistry| {
                if let Err(err) = inner_reg.try_register(tool_for_clone.clone()) {
                    tracing::debug!(?err, "llm_tool::ToolRegistry clone registration skipped");
                }
            }),
        );
        self.cached_specs = Arc::new(std::sync::OnceLock::new());
        self.sync_catalog();
        Ok(())
    }

    /// Registers a tool into the registry.
    ///
    /// # Errors
    ///
    /// Returns [`RegistryError::DuplicateTool`] if a tool with the same name exists,
    /// or [`RegistryError::InvalidToolName`] if the name does not conform to the pattern.
    pub fn register<T: Tool + 'static>(&mut self, tool: T) -> Result<(), RegistryError> {
        #[cfg(feature = "tool-webview")]
        if let Some(wv) =
            <dyn std::any::Any>::downcast_ref::<crate::tools::WebViewInspectTool>(&tool)
            && wv.sandbox_config() != &crate::tools::webview_backend::WebSandboxConfig::default()
        {
            *self
                .dynamic_web_sandbox_config
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner) =
                Some(wv.sandbox_config().clone());
        }
        self.register_arc(Arc::new(tool))
    }

    /// Registers an `Arc`-wrapped tool into the registry.
    ///
    /// # Errors
    ///
    /// Returns [`RegistryError::DuplicateTool`] if a tool with the same name exists,
    /// or [`RegistryError::InvalidToolName`] if the name does not conform to the pattern.
    pub fn register_arc(&mut self, tool: Arc<dyn Tool>) -> Result<(), RegistryError> {
        let name = tool.name().clone();
        if !is_valid_tool_name(name.as_str()) {
            return Err(RegistryError::InvalidToolName {
                name: name.0,
                reason: "tool name must match ^[a-z][a-z0-9_]{0,63}$".to_owned(),
            });
        }
        if self.tools.contains_key(&name) {
            return Err(RegistryError::DuplicateTool(name));
        }
        self.cached_specs = Arc::new(std::sync::OnceLock::new());
        let inserted = self.tools.insert(name, tool);
        debug_assert!(inserted.is_none());
        self.sync_catalog();
        Ok(())
    }

    pub(crate) fn register_or_replace_nosync(
        &mut self,
        tool: Arc<dyn Tool>,
    ) -> Result<Option<Arc<dyn Tool>>, RegistryError> {
        let name = tool.name().clone();
        if !is_valid_tool_name(name.as_str()) {
            return Err(RegistryError::InvalidToolName {
                name: name.0,
                reason: "tool name must match ^[a-z][a-z0-9_]{0,63}$".to_owned(),
            });
        }
        self.cached_specs = Arc::new(std::sync::OnceLock::new());
        Ok(self.tools.insert(name, tool))
    }

    /// Registers or replaces an existing tool in the registry.
    ///
    /// # Errors
    ///
    /// Returns [`RegistryError::InvalidToolName`] if the tool name does not match the valid pattern.
    pub fn register_or_replace(
        &mut self,
        tool: Arc<dyn Tool>,
    ) -> Result<Option<Arc<dyn Tool>>, RegistryError> {
        let prev = self.register_or_replace_nosync(tool)?;
        self.sync_catalog();
        Ok(prev)
    }

    pub(crate) fn unregister_nosync(&mut self, name: &ToolName) -> Option<Arc<dyn Tool>> {
        self.cached_specs = Arc::new(std::sync::OnceLock::new());
        self.inner_permissions.remove(name);
        self.inner_registrars.remove(name);
        self.tools.remove(name)
    }

    /// Unregisters a tool by name, returning the removed tool if found.
    pub fn unregister(&mut self, name: &ToolName) -> Option<Arc<dyn Tool>> {
        let removed = self.unregister_nosync(name);
        if name.as_str() != crate::tools::TOOL_NAME_PYTHON {
            self.sync_catalog();
        }
        removed
    }

    /// Retrieves a reference to a registered tool by name, respecting active host capabilities.
    #[must_use]
    pub fn get(&self, name: &ToolName) -> Option<Arc<dyn Tool>> {
        if !self.is_tool_enabled(name.as_str()) {
            return None;
        }
        let tool = self.tools.get(name)?;
        if !tool
            .required_capabilities()
            .is_supported_by(&self.host_capabilities)
        {
            return None;
        }
        #[cfg(feature = "tool-webview")]
        if name.as_str() == crate::names::TOOL_NAME_WEBVIEW_INSPECT
            && let Some(ws_cfg) = self.effective_web_sandbox_config()
        {
            let mut wv = crate::tools::WebViewInspectTool::new()
                .with_js_hooks(crate::tools::webview_backend::WebSandboxJsHookRegistry::shared())
                .with_sandbox_config(ws_cfg);
            if let Some(root) = self.effective_workspace_root() {
                wv = wv.with_workspace_root(root);
            }
            return Some(Arc::new(wv));
        }
        Some(Arc::clone(tool))
    }

    /// Returns `true` if a tool with the given name is registered and supported by host capabilities.
    #[must_use]
    pub fn contains(&self, name: &ToolName) -> bool {
        if !self.is_tool_enabled(name.as_str()) {
            return false;
        }
        if let Some(tool) = self.tools.get(name) {
            return tool
                .required_capabilities()
                .is_supported_by(&self.host_capabilities);
        }
        self.inner.contains(name.as_str())
    }

    /// Returns the number of distinct registered tools across `tools` and `inner`.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tools.len()
            + self
                .inner
                .definitions()
                .iter()
                .filter(|d| !self.tools.contains_key(&ToolName::new(&d.name)))
                .count()
    }

    /// Returns `true` if no tools are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tools.is_empty() && self.inner.is_empty()
    }

    /// Returns a list of all registered tool names in deterministic sorted order.
    #[must_use]
    pub fn tool_names(&self) -> Vec<ToolName> {
        let mut names: Vec<ToolName> = self.tools.keys().cloned().collect();
        for def in self.inner.definitions() {
            let tn = ToolName::new(&def.name);
            if !self.tools.contains_key(&tn) {
                names.push(tn);
            }
        }
        names.sort_by(|a, b| a.as_str().cmp(b.as_str()));
        names
    }

    pub(crate) fn apply_flm_config_nosync(&mut self, config: &flm_config::FlmConfig) {
        self.record_inherited_flm_config(config);
        self.disabled_tools.clear();
        self.disabled_mcp_servers.clear();
        self.tools_config = config.tools.clone();
        self.cached_specs = Arc::new(std::sync::OnceLock::new());
        self.policy.reconcile_overrides_and_permissions();

        for (t_name, &enabled) in &config.tools.enabled_tools {
            if !enabled {
                self.disabled_tools.insert(t_name.clone());
            }
        }
        for denied in &config.tools.denied_tools {
            self.disabled_tools.insert(denied.clone());
        }
        for known in self.tool_names() {
            if !config.tools.is_tool_enabled(known.as_str()) {
                self.disabled_tools.insert(known.as_str().to_owned());
            }
        }

        for (srv_id, srv_cfg) in &config.mcp.servers {
            if !srv_cfg.enabled {
                self.disabled_mcp_servers.insert(srv_id.clone());
            }
            for (tool_name, &tool_enabled) in &srv_cfg.tool_overrides {
                if !tool_enabled {
                    self.disabled_tools.insert(tool_name.clone());
                    self.disabled_tools
                        .insert(format!("mcp__{srv_id}__{tool_name}"));
                }
            }
        }

        #[cfg(feature = "tool-webview")]
        {
            let ws_cfg = crate::tools::webview_backend::WebSandboxConfig::from(&config.web_sandbox);
            *self
                .dynamic_web_sandbox_config
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(ws_cfg.clone());
            let wv_name = ToolName::new(crate::names::TOOL_NAME_WEBVIEW_INSPECT);
            if self.tools.contains_key(&wv_name) {
                let mut updated_wv = crate::tools::WebViewInspectTool::new()
                    .with_execution_mode(config.execution.default_mode)
                    .with_js_hooks(
                        crate::tools::webview_backend::WebSandboxJsHookRegistry::shared(),
                    )
                    .with_sandbox_config(ws_cfg);
                if let Some(root) = self.effective_workspace_root() {
                    updated_wv = updated_wv.with_workspace_root(root);
                }
                if let Err(err) = self.register_or_replace_llm_tool_nosync(updated_wv) {
                    tracing::warn!(error = %err, "failed to rebind webview_inspect workspace_root");
                }
            }
        }

        self.rebind_network_and_shell_tools_nosync(config);
        self.execution_context.runtime.async_upgrade_threshold_ms =
            config.agent.async_upgrade_threshold_ms;
    }

    fn rebind_network_and_shell_tools_nosync(&mut self, config: &flm_config::FlmConfig) {
        if let Some(http_req) = self
            .tools
            .get(&ToolName::new(crate::tools::TOOL_NAME_HTTP_REQUEST))
            .and_then(|t| t.as_any())
            .and_then(|a| a.downcast_ref::<crate::tools::HttpRequestTool>())
            .cloned()
            && let Err(err) = self.register_or_replace_llm_tool_nosync(
                http_req
                    .with_network_config(&config.network)
                    .with_execution_mode(config.execution_mode())
                    .with_filesystem_denylist(config.filesystem.denylist.clone()),
            )
        {
            tracing::warn!(error = %err, "failed to rebind http_request network config");
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Some(http_fetch) = self
                .tools
                .get(&ToolName::new(crate::names::TOOL_NAME_HTTP_FETCH))
                .and_then(|t| t.as_any())
                .and_then(|a| a.downcast_ref::<crate::tools::HttpFetchTool>())
                .cloned()
                && let Err(err) = self.register_or_replace_llm_tool_nosync(
                    http_fetch.with_network_config(&config.network),
                )
            {
                tracing::warn!(error = %err, "failed to rebind http_fetch network config");
            }
            if let Some(web_fetch) = self
                .tools
                .get(&ToolName::new(crate::tools::TOOL_NAME_WEB_FETCH))
                .and_then(|t| t.as_any())
                .and_then(|a| a.downcast_ref::<crate::tools::WebFetchTool>())
                .cloned()
                && let Err(err) = self.register_or_replace_llm_tool_nosync(
                    web_fetch.with_network_config(&config.network),
                )
            {
                tracing::warn!(error = %err, "failed to rebind web_fetch network config");
            }
        }
        #[cfg(all(feature = "tool-shell", not(target_arch = "wasm32")))]
        if let Some(shell_tool) = self
            .tools
            .get(&ToolName::new(crate::names::TOOL_NAME_SHELL))
            .and_then(|t| t.as_any())
            .and_then(|a| a.downcast_ref::<crate::tools::ShellTool>())
        {
            shell_tool.update_live_config(config.clone());
        }
    }

    /// Applies enable/disable, allow/denylist, and `[web_sandbox]` overrides from a resolved [`flm_config::FlmConfig`].
    pub fn apply_flm_config(&mut self, config: &flm_config::FlmConfig) {
        self.apply_flm_config_nosync(config);
        self.sync_catalog();
    }

    /// Resolves the effective [`crate::tools::webview_backend::WebSandboxConfig`] for `webview_inspect`.
    #[cfg(feature = "tool-webview")]
    #[must_use]
    pub fn effective_web_sandbox_config(
        &self,
    ) -> Option<crate::tools::webview_backend::WebSandboxConfig> {
        #[cfg(all(feature = "tool-shell", not(target_arch = "wasm32")))]
        if self
            .dynamic_specs_override
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_some()
            && let Some(shell_tool) = self
                .tools
                .get(&ToolName::new(crate::names::TOOL_NAME_SHELL))
                .and_then(|t| t.as_any())
                .and_then(|a| a.downcast_ref::<crate::tools::ShellTool>())
        {
            let shell_ws = crate::tools::webview_backend::WebSandboxConfig::from(
                &shell_tool.current_config().web_sandbox,
            );
            return Some(shell_ws);
        }
        self.dynamic_web_sandbox_config
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Updates the live `WebSandboxConfig` from a [`flm_config::WebSandboxTomlConfig`].
    pub fn apply_live_web_sandbox_config(&self, web_sandbox: &flm_config::WebSandboxTomlConfig) {
        #[cfg(feature = "tool-webview")]
        {
            let ws_cfg = crate::tools::webview_backend::WebSandboxConfig::from(web_sandbox);
            *self
                .dynamic_web_sandbox_config
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(ws_cfg);
        }
        #[cfg(not(feature = "tool-webview"))]
        tracing::trace!(
            registered_tools = self.tools.len(),
            backend_mode = ?web_sandbox.backend_mode,
            "skipping live web_sandbox update because tool-webview feature is disabled"
        );
    }

    /// Returns the active [`crate::tools::webview_backend::WebSandboxConfig`] of the registered `webview_inspect` tool.
    #[cfg(feature = "tool-webview")]
    #[must_use]
    pub fn webview_sandbox_config(
        &self,
    ) -> Option<crate::tools::webview_backend::WebSandboxConfig> {
        self.webview_tool().map(|wv| wv.sandbox_config().clone())
    }

    /// Returns the registered [`crate::tools::WebViewInspectTool`] hydrated with any live `[web_sandbox]` configuration.
    #[cfg(feature = "tool-webview")]
    #[must_use]
    pub fn webview_tool(&self) -> Option<crate::tools::WebViewInspectTool> {
        let wv_name = ToolName::new(crate::names::TOOL_NAME_WEBVIEW_INSPECT);
        if !self.contains(&wv_name) {
            return None;
        }
        let mut wv = crate::tools::WebViewInspectTool::new()
            .with_js_hooks(crate::tools::webview_backend::WebSandboxJsHookRegistry::shared());
        if let Some(ws_cfg) = self.effective_web_sandbox_config() {
            wv = wv.with_sandbox_config(ws_cfg);
        }
        if let Some(root) = self.effective_workspace_root() {
            wv = wv.with_workspace_root(root);
        }
        Some(wv)
    }
}

mod policy_ops;
