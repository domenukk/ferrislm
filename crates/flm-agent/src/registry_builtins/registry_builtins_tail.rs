//! Submodule `registry_builtins_tail` extracted from `registry_builtins.rs` (`L113.B`).

pub(super) use super::*;

impl ToolRegistry {
    /// Returns `true` if `group` is currently loaded for turn-prompt tool schema injection (`ToolGroup::Core` by default, plus any group activated via `read_skill` or `discover_tools`).
    #[must_use]
    pub fn is_tool_group_loaded_in_prompt(&self, group: crate::catalog::ToolGroup) -> bool {
        if let Some(disc) = self
            .tools
            .get(&ToolName::new(crate::names::TOOL_NAME_DISCOVER_TOOLS))
            .and_then(|t| t.as_any())
            .and_then(|a| a.downcast_ref::<crate::tools::DiscoverToolsTool>())
        {
            return disc.state().is_group_loaded_in_prompt(group);
        }
        group == crate::catalog::ToolGroup::Core
    }

    /// Dynamically activates `group` so its UI/CLI-enabled tools are included in [`Self::active_prompt_tool_specs`].
    pub fn enable_tool_group(&self, group: crate::catalog::ToolGroup) {
        if let Some(disc) = self
            .tools
            .get(&ToolName::new(crate::names::TOOL_NAME_DISCOVER_TOOLS))
            .and_then(|t| t.as_any())
            .and_then(|a| a.downcast_ref::<crate::tools::DiscoverToolsTool>())
        {
            disc.state().enable_group(group);
        }
    }

    /// Dynamically deactivates a non-core `group` from [`Self::active_prompt_tool_specs`].
    pub fn disable_tool_group(&self, group: crate::catalog::ToolGroup) {
        if let Some(disc) = self
            .tools
            .get(&ToolName::new(crate::names::TOOL_NAME_DISCOVER_TOOLS))
            .and_then(|t| t.as_any())
            .and_then(|a| a.downcast_ref::<crate::tools::DiscoverToolsTool>())
        {
            disc.state().disable_group(group);
        }
    }

    /// Returns the lazily-loaded subset of UI/CLI-enabled [`crate::tool::ToolSpec`]s to inject into the active turn prompt.
    ///
    /// Initially returns only [`crate::catalog::ToolGroup::Core`] tools (`< 250` tokens). When a tool-category skill (`read_skill`)
    /// or group discovery (`discover_tools`) is requested—or when a tool from a group is executed—that group's enabled tools are included.
    #[must_use]
    pub fn active_prompt_tool_specs(&self) -> Vec<crate::tool::ToolSpec> {
        self.tool_specs()
            .into_iter()
            .filter(|spec| {
                let grp = crate::catalog::ToolGroup::for_tool_name(spec.name.as_str());
                self.is_tool_group_loaded_in_prompt(grp)
            })
            .collect()
    }

    /// Filters a slice of [`crate::skills::LoadedSkillEntry`]s so only skills whose backing tools are enabled
    /// in the UI/CLI configuration and security policy are injected into `<skills>`.
    #[must_use]
    pub fn filter_enabled_skills(
        &self,
        skills: &[crate::skills::LoadedSkillEntry],
    ) -> Vec<crate::skills::LoadedSkillEntry> {
        crate::skill_categories::filter_enabled_skills_for_registry(skills, self)
    }

    /// Pre-authorizes outside-workspace filesystem paths and activates the tool's [`crate::catalog::ToolGroup`] in `SharedToolGroupState`.
    ///
    /// # Errors
    /// Returns [`crate::tool::ToolError`] if authorization fails.
    pub async fn pre_authorize_and_activate_tool(
        &self,
        tool_name: &ToolName,
        args: &serde_json::Value,
    ) -> Result<(), crate::tool::ToolError> {
        let grp = crate::catalog::ToolGroup::for_tool_name(tool_name.as_str());
        self.enable_tool_group(grp);
        if let Some(sb) = self.fs_sandbox() {
            sb.set_policy(self.policy().clone());
            sb.set_question_broker(Some(self.execution_context().question_broker.clone()));
            sb.outside_access()
                .authorize_outside_args_async(sb.root(), &sb.cwd(), tool_name, args)
                .await?;
        }
        Ok(())
    }

    /// Registers `inspect_sibling_branch` ([`crate::tools::InspectSiblingBranchTool`]) bound to `context` (`L112.D.1`).
    pub fn register_ensemble_inspection_tool(
        &mut self,
        context: Arc<std::sync::Mutex<crate::tools::EnsembleInspectionContext>>,
    ) {
        if let Err(err) =
            self.register_or_replace_llm_tool(crate::tools::InspectSiblingBranchTool::new(context))
        {
            tracing::warn!("failed to register inspect_sibling_branch tool: {err}");
        }
    }

    /// Builder helper that attaches `inspect_sibling_branch` bound to `context` (`L112.D.1`).
    #[must_use]
    pub fn with_ensemble_inspection(
        mut self,
        context: Arc<std::sync::Mutex<crate::tools::EnsembleInspectionContext>>,
    ) -> Self {
        self.register_ensemble_inspection_tool(context);
        self
    }

    /// Registers `memory_get`, `memory_put`, `memory_search`, and `memory_condense` bound to `store` without triggering Python tool sync (`L138.A.1`).
    pub(crate) fn register_memory_tools_nosync(&mut self, store: crate::tools::MemoryStore) {
        if let Err(e) = self
            .register_or_replace_llm_tool_nosync(crate::tools::MemoryGetTool::new(store.clone()))
        {
            tracing::warn!("failed to register memory_get tool: {e}");
        }
        if let Err(e) = self
            .register_or_replace_llm_tool_nosync(crate::tools::MemoryPutTool::new(store.clone()))
        {
            tracing::warn!("failed to register memory_put tool: {e}");
        }
        if let Err(e) = self
            .register_or_replace_llm_tool_nosync(crate::tools::MemorySearchTool::new(store.clone()))
        {
            tracing::warn!("failed to register memory_search tool: {e}");
        }
        if let Err(e) =
            self.register_or_replace_llm_tool_nosync(crate::tools::MemoryCondenseTool::new(store))
        {
            tracing::warn!("failed to register memory_condense tool: {e}");
        }
    }

    /// Registers `memory_get`, `memory_put`, `memory_search`, and `memory_condense` bound to `store` (`L138.A.1`).
    pub fn register_memory_tools(&mut self, store: crate::tools::MemoryStore) {
        self.register_memory_tools_nosync(store);
        if self.has_python_tool() {
            self.sync_python_tool();
        }
    }

    /// Returns the shared workspace [`crate::tools::fs::FileAccessLedger`] from the registered
    /// Returns the shared [`crate::tools::fs::FileAccessLedger`] registered across
    /// filesystem tools, if any.
    #[must_use]
    pub fn file_access_ledger(&self) -> Option<Arc<crate::tools::fs::FileAccessLedger>> {
        self.fs_sandbox().map(|sb| sb.ledger().clone())
    }

    /// Forks this [`ToolRegistry`] for a spawned subagent (`subagent_id`, `role`), preserving
    /// the shared [`crate::tools::fs::FileAccessLedger`] while tagging all filesystem tools and
    /// embedded Python VFS calls with the subagent's [`crate::tools::fs::FileAccessActor`].
    #[must_use]
    pub fn for_subagent(&self, subagent_id: impl Into<String>, role: impl Into<String>) -> Self {
        let subagent_id = subagent_id.into();
        let role = role.into();
        let mut child = self.clone();
        let sub_sandbox = self
            .fs_sandbox()
            .map(|sb| sb.for_subagent(&subagent_id, &role));
        if let Some(sb) = sub_sandbox {
            child.register_fs_tools(sb);
        }
        child
    }

    /// Propagates a live [`flm_config::FlmConfig`] update to registered runtime tools (`ShellTool`, `PythonTool`, memory limits) in-place (`L108.A.2`).
    pub fn apply_live_config(&self, cfg: &flm_config::FlmConfig) {
        {
            let mut dyn_tools = self
                .dynamic_tools_config
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *dyn_tools = cfg.tools.clone();
        }
        {
            let mut dyn_disabled = self
                .dynamic_disabled_tools
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            dyn_disabled.clear();
            for (tool_name, &enabled) in &cfg.tools.enabled_tools {
                if !enabled {
                    dyn_disabled.insert(tool_name.clone());
                }
            }
        }
        {
            let mut override_guard = self
                .dynamic_specs_override
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *override_guard = Some(self.build_sorted_specs());
        }
        for tool in self.tools.values() {
            #[cfg(all(feature = "tool-shell", not(target_arch = "wasm32")))]
            if let Some(shell_tool) = tool
                .as_any()
                .and_then(|a| a.downcast_ref::<crate::tools::ShellTool>())
            {
                let agent_cfg: AgentConfig = cfg.clone();
                shell_tool.update_live_config(agent_cfg);
            }
            if let Some(py_tool) = tool
                .as_any()
                .and_then(|a| a.downcast_ref::<crate::tools::PythonTool>())
            {
                py_tool.update_live_config(cfg);
            }
            if let Some(lsp_tool) = tool
                .as_any()
                .and_then(|a| a.downcast_ref::<crate::tools::LspTool>())
            {
                lsp_tool.update_live_config(cfg.lsp.clone());
            }
        }
    }

    /// Subscribes this [`ToolRegistry`]'s live-configurable tools (`ShellTool`, `PythonTool`) to a [`flm_config::HotReloadConfigEngine`] so any mutation via `config_set`, `FsSandbox` edits, or `ConfigService::apply` takes effect immediately (`L108.A.2`).
    pub fn attach_hot_reload_engine(&self, engine: &flm_config::HotReloadConfigEngine) {
        let registry_clone = self.clone();
        engine.on_update(move |snap: &flm_config::ConfigOverviewSnapshot| {
            registry_clone.apply_live_config(&snap.config);
        });
    }

    /// Returns the registered [`crate::tools::MemoryStore`] from `memory_get`, if any.
    #[must_use]
    pub fn memory_store(&self) -> Option<crate::tools::MemoryStore> {
        self.tools
            .get(&ToolName::new(crate::tools::memory::TOOL_NAME_MEMORY_GET))
            .and_then(|t| t.as_any())
            .and_then(|a| a.downcast_ref::<crate::tools::MemoryGetTool>())
            .map(|t| t.store().clone())
    }

    /// Returns the registered [`crate::tools::SharedTodoStore`] from `todowrite`, if any (`L165.D.7`).
    #[must_use]
    pub fn todo_store(&self) -> Option<crate::tools::SharedTodoStore> {
        self.tools
            .get(&ToolName::new(crate::tools::todo_tool::TOOL_NAME_TODOWRITE))
            .and_then(|t| t.as_any())
            .and_then(|a| a.downcast_ref::<crate::tools::TodoWriteTool>())
            .map(|t| t.store().clone())
    }

    /// Returns the registered [`crate::tools::SharedPlanModeState`] from `plan_enter`, if any (`L165.D.7`).
    #[must_use]
    pub fn plan_mode_state(&self) -> Option<crate::tools::SharedPlanModeState> {
        self.tools
            .get(&ToolName::new(
                crate::tools::plan_mode::TOOL_NAME_PLAN_ENTER,
            ))
            .and_then(|t| t.as_any())
            .and_then(|a| a.downcast_ref::<crate::tools::PlanEnterTool>())
            .map(|t| t.state().clone())
    }

    /// Returns the registered [`crate::tools::FsSandbox`] from filesystem tools, if any.
    #[must_use]
    pub fn fs_sandbox(&self) -> Option<crate::tools::FsSandbox> {
        for tool in self.tools.values() {
            if let Some(fw) = tool
                .as_any()
                .and_then(|a| a.downcast_ref::<crate::tools::FileWriteTool>())
            {
                return Some(fw.sandbox().clone());
            }
            if let Some(fr) = tool
                .as_any()
                .and_then(|a| a.downcast_ref::<crate::tools::FileReadTool>())
            {
                return Some(fr.sandbox().clone());
            }
        }
        None
    }

    /// Synchronizes the active [`Policy`] and [`crate::tools::UserQuestionBroker`] onto the shared [`crate::tools::FsSandbox`].
    pub fn sync_fs_sandbox_policy(&self) {
        if let Some(sb) = self.fs_sandbox() {
            sb.set_policy(self.policy().clone());
            sb.set_question_broker(Some(self.execution_context().question_broker.clone()));
        }
    }

    /// Returns `true` if `tool_name` is enabled by UI/CLI configuration (`disabled_tools`, `tools_config`, and `disabled_mcp_servers`),
    /// independent of whether its lazy [`crate::catalog::ToolGroup`] has been loaded into the turn prompt yet.
    #[must_use]
    pub fn is_tool_enabled_by_config(&self, tool_name: &str) -> bool {
        if self.disabled_tools.contains(tool_name) || !self.tools_config.is_tool_enabled(tool_name)
        {
            return false;
        }
        for srv_id in &self.disabled_mcp_servers {
            let prefix = format!("mcp__{srv_id}__");
            if tool_name.starts_with(&prefix) || tool_name == srv_id {
                return false;
            }
        }
        if let Some(disc) = self
            .tools
            .get(&ToolName::new(crate::names::TOOL_NAME_DISCOVER_TOOLS))
            .and_then(|t| t.as_any())
            .and_then(|a| a.downcast_ref::<crate::tools::DiscoverToolsTool>())
        {
            let grp = crate::catalog::ToolGroup::for_tool_name(tool_name);
            if disc.state().group_override(grp) == Some(false) {
                return false;
            }
        }
        true
    }
}
