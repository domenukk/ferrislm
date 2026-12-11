//! Live policy mutation, scoped enablement, and spec inspection for [`ToolRegistry`].

use super::{
    Arc, ConversationId, Decision, Permission, Policy, PolicyError, Tool, ToolCallRequest,
    ToolError, ToolExecutionScope, ToolName, ToolRegistry, ToolSpec,
};

impl ToolRegistry {
    /// Updates the live [`Policy`] override used by [`Self::check_permission`] and [`Self::dispatch`].
    pub fn update_live_policy(&self, mut policy: Policy) {
        policy.reconcile_overrides_and_permissions();
        *self
            .dynamic_policy_override
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(policy.clone());
        if let Some(py_tool) = self
            .raw_tool(&ToolName::new(crate::tools::TOOL_NAME_PYTHON))
            .and_then(|t| t.as_any())
            .and_then(|a| a.downcast_ref::<crate::tools::PythonTool>())
        {
            py_tool.set_live_policy(policy);
        }
    }

    /// Returns the effective [`Policy`] incorporating any live configuration reload.
    #[must_use]
    pub fn effective_policy(&self) -> Policy {
        let live_override = self
            .dynamic_policy_override
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if let Some(live) = live_override {
            return live;
        }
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
            let mut derived = self.policy.clone();
            derived.apply_live_flm_config(&shell_tool.current_config());
            return derived;
        }
        self.policy.clone()
    }

    /// Returns the active [`flm_config::ToolsConfig`] for this registry.
    #[must_use]
    pub const fn tools_config(&self) -> &flm_config::ToolsConfig {
        &self.tools_config
    }

    pub(crate) fn set_tools_config_nosync(&mut self, tools_config: flm_config::ToolsConfig) {
        self.tools_config = tools_config;
        self.cached_specs = Arc::new(std::sync::OnceLock::new());
    }

    /// Replaces the active [`flm_config::ToolsConfig`] for this registry.
    pub fn set_tools_config(&mut self, tools_config: flm_config::ToolsConfig) {
        self.set_tools_config_nosync(tools_config);
        self.sync_catalog();
    }

    /// Updates whether `tool_name` is enabled or disabled without re-syncing the catalog.
    pub(crate) fn update_tool_enabled_nosync(&mut self, tool_name: &str, enabled: bool) {
        if self.set_tool_enabled_nosync(tool_name, enabled) {
            tracing::trace!(tool = %tool_name, enabled, "updated tool enablement state");
        }
    }

    /// Explicitly sets whether a single tool name is enabled or disabled without re-syncing the catalog.
    pub fn set_tool_enabled_nosync(&mut self, tool_name: &str, enabled: bool) -> bool {
        let changed = if enabled {
            self.disabled_tools.remove(tool_name)
        } else {
            self.disabled_tools.insert(tool_name.to_owned())
        };
        if changed {
            self.cached_specs = Arc::new(std::sync::OnceLock::new());
        }
        changed
    }

    /// Explicitly sets whether a single tool name is enabled or disabled.
    pub fn set_tool_enabled(&mut self, tool_name: &str, enabled: bool) {
        if self.set_tool_enabled_nosync(tool_name, enabled)
            && tool_name != crate::tools::TOOL_NAME_PYTHON
        {
            self.sync_catalog();
        }
    }

    #[cfg(all(feature = "tool-shell", not(target_arch = "wasm32")))]
    fn is_internal_sandboxed_shell_tool(&self, tool_name: &str) -> bool {
        if tool_name == crate::names::TOOL_NAME_SHELL
            && let Some(shell) = self
                .tools
                .get(&ToolName::new(crate::names::TOOL_NAME_SHELL))
                .and_then(|t| t.as_any())
                .and_then(|a| a.downcast_ref::<crate::tools::ShellTool>())
        {
            return shell.current_config().shell.use_internal_shell;
        }
        false
    }

    /// Returns `true` if the tool is currently enabled (not disabled by `FlmConfig` tool/MCP overrides, iOS App Store policy, or dynamic `ToolGroup` overrides).
    #[must_use]
    pub fn is_tool_enabled(&self, tool_name: &str) -> bool {
        #[cfg(all(feature = "tool-shell", not(target_arch = "wasm32")))]
        let allow_internal_shell = self.is_internal_sandboxed_shell_tool(tool_name);
        #[cfg(not(all(feature = "tool-shell", not(target_arch = "wasm32"))))]
        let allow_internal_shell = false;
        if !allow_internal_shell
            && !crate::ios_appstore_policy::is_python_bridge_tool_allowed(
                self.host_capabilities.target_family,
                tool_name,
                crate::ios_appstore_policy::IOS_RESTRICTED_FEATURES_ENABLED,
            )
        {
            return false;
        }
        let is_disabled = {
            let dyn_disabled = self
                .dynamic_disabled_tools
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let dyn_tools = self
                .dynamic_tools_config
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.disabled_tools.contains(tool_name)
                || dyn_disabled.contains(tool_name)
                || !self.tools_config.is_tool_enabled(tool_name)
                || !dyn_tools.is_tool_enabled(tool_name)
        };
        if is_disabled {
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
            if let Some(group_enabled) = disc.state().group_override(grp)
                && !group_enabled
            {
                return false;
            }
        }
        true
    }

    /// Returns `true` if `tool_name` is enabled for the given [`flm_config::ToolExecutionScope`].
    #[must_use]
    pub fn is_tool_enabled_for_scope(&self, tool_name: &str, scope: ToolExecutionScope) -> bool {
        if !crate::ios_appstore_policy::is_python_bridge_tool_allowed(
            self.host_capabilities.target_family,
            tool_name,
            crate::ios_appstore_policy::IOS_RESTRICTED_FEATURES_ENABLED,
        ) {
            return false;
        }
        for srv_id in &self.disabled_mcp_servers {
            let prefix = format!("mcp__{srv_id}__");
            if tool_name.starts_with(&prefix) || tool_name == srv_id {
                return false;
            }
        }
        if scope == ToolExecutionScope::Python
            && self.tools_config.has_explicit_python_override(tool_name)
        {
            return self
                .tools_config
                .is_tool_allowed_for_scope(tool_name, scope);
        }
        self.is_tool_enabled(tool_name)
            && self
                .tools_config
                .is_tool_allowed_for_scope(tool_name, scope)
    }

    pub(crate) fn build_sorted_specs(&self) -> Arc<[ToolSpec]> {
        let mut specs: Vec<ToolSpec> = self
            .tools
            .values()
            .filter(|t| {
                self.is_tool_enabled(t.name().as_str())
                    && t.required_capabilities()
                        .is_supported_by(&self.host_capabilities)
            })
            .map(|t| t.spec().clone())
            .collect();
        for def in self.inner.definitions() {
            let tn = ToolName::new(&def.name);
            if !self.tools.contains_key(&tn) && self.is_tool_enabled(&def.name) {
                specs.push(ToolSpec::new(tn, def.description, def.parameter_schema));
            }
        }
        specs.sort_by(|a, b| a.name.cmp(&b.name));
        Arc::from(specs)
    }

    /// Returns a zero-allocation borrowed slice of all enabled [`ToolSpec`]s cached in [`std::sync::OnceLock`] (`L72.F.3`).
    #[must_use]
    pub fn specs_slice(&self) -> &[ToolSpec] {
        self.cached_specs
            .get_or_init(|| self.build_sorted_specs())
            .as_ref()
    }

    /// Returns a zero-allocation `Arc<[ToolSpec]>` snapshot of all enabled [`ToolSpec`]s cached in [`std::sync::OnceLock`] (`L72.F.3`).
    #[must_use]
    pub fn specs_arc(&self) -> Arc<[ToolSpec]> {
        if let Some(dyn_specs) = self
            .dynamic_specs_override
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
        {
            return Arc::clone(dyn_specs);
        }
        Arc::clone(self.cached_specs.get_or_init(|| self.build_sorted_specs()))
    }

    /// Returns references to all enabled registered tool specifications in deterministic sorted order.
    #[must_use]
    pub fn specs(&self) -> Vec<&ToolSpec> {
        self.specs_slice().iter().collect()
    }

    /// Returns owned clones of all enabled registered tool specifications in deterministic sorted order.
    #[must_use]
    pub fn tool_specs(&self) -> Vec<ToolSpec> {
        self.specs_slice().to_vec()
    }

    /// Builds an immutable [`crate::prompt_zones::Zone0StaticPrefix`] (`System + BTreeMap<ToolName, ToolSpec>`)
    /// from `system_instructions` and this registry's cached [`ToolSpec`]s (`L72.F.4`).
    ///
    /// # Errors
    /// Returns [`crate::prompt_zones::ZoneViolationError`] if `system_instructions` contains volatile markers.
    pub fn build_zone0_static_prefix(
        &self,
        system_instructions: &str,
    ) -> Result<crate::prompt_zones::Zone0StaticPrefix, crate::prompt_zones::ZoneViolationError>
    {
        let mut sorted_map = std::collections::BTreeMap::new();
        for spec in self.specs_arc().iter() {
            sorted_map.insert(spec.name.clone(), spec.clone());
        }
        crate::prompt_zones::Zone0StaticPrefix::new(system_instructions, &sorted_map)
    }

    /// Returns an iterator over all registered tool instances.
    pub fn tools(&self) -> impl Iterator<Item = &Arc<dyn Tool>> {
        self.tools.values()
    }

    /// Returns a reference to the active security policy.
    #[must_use]
    pub const fn policy(&self) -> &Policy {
        &self.policy
    }

    /// Returns a mutable reference to the active security policy.
    pub fn policy_mut(&mut self) -> &mut Policy {
        *self
            .dynamic_policy_override
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        &mut self.policy
    }

    /// Replaces the active security policy and synchronizes dependent tools (`python`).
    pub fn set_policy(&mut self, mut policy: Policy) {
        policy.reconcile_overrides_and_permissions();
        *self
            .dynamic_policy_override
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        self.policy = policy;
        self.sync_catalog();
    }

    /// Records a conversation-scoped permission grant.
    ///
    /// # Errors
    ///
    /// Returns [`PolicyError::DangerousCannotBeGranted`] if `permission` is [`Permission::Dangerous`].
    pub fn grant_for_conversation(
        &mut self,
        conversation_id: ConversationId,
        tool: ToolName,
        permission: Permission,
    ) -> Result<bool, PolicyError> {
        *self
            .dynamic_policy_override
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        self.policy
            .grant_for_conversation(conversation_id, tool, permission)
    }

    /// Sets a per-tool decision override.
    pub fn set_override(&mut self, tool: ToolName, decision: Decision) -> Option<Decision> {
        *self
            .dynamic_policy_override
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        self.policy.set_override(tool, decision)
    }

    /// Removes a per-tool decision override.
    pub fn remove_override(&mut self, tool: &ToolName) -> Option<Decision> {
        *self
            .dynamic_policy_override
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        self.policy.remove_override(tool)
    }

    /// Checks the policy decision for a given tool without executing it.
    ///
    /// # Errors
    ///
    /// Returns [`ToolError::UnknownTool`] if the tool is not registered.
    pub fn check_permission(
        &self,
        tool_name: &ToolName,
        conv_id: Option<&ConversationId>,
    ) -> Result<Decision, ToolError> {
        let active_policy = self.effective_policy();
        if let Some(tool) = self.tools.get(tool_name) {
            return Ok(active_policy.decide(tool_name, tool.permission(), conv_id));
        }
        if self.inner.contains(tool_name.as_str()) {
            let declared_permission = self
                .inner_permissions
                .get(tool_name)
                .copied()
                .ok_or_else(|| ToolError::PermissionDenied {
                    name: tool_name.clone(),
                    permission: Permission::Dangerous,
                    reason: "inner #[llm_tool] tool requires an explicit Permission declared via register_inner_with_permission".to_owned(),
                })?;
            return Ok(active_policy.decide(tool_name, declared_permission, conv_id));
        }
        Err(ToolError::UnknownTool {
            name: tool_name.clone(),
        })
    }

    /// Checks the policy decision for a structured [`ToolCallRequest`].
    ///
    /// # Errors
    ///
    /// Returns [`ToolError::UnknownTool`] if the tool is not registered.
    pub fn check_request(&self, req: &ToolCallRequest) -> Result<Decision, ToolError> {
        self.check_permission(&req.name, req.conversation_id.as_ref())
    }
}

impl Default for ToolRegistry {
    fn default() -> Self {
        Self::with_default_policy()
    }
}
