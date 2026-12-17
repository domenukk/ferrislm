//! Tool registry managing registration, permission checking, and execution dispatching.
//!
//! Enforces security policies, per-tool overrides, conversation grants, argument schema
//! validation, size caps, and per-tool timeouts.

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

pub use flm_config::ToolExecutionScope;
use serde::{Deserialize, Serialize};

use crate::{
    host_capabilities::HostCapabilities,
    permission::Permission,
    policy::{Decision, Policy, PolicyError},
    tool::{TOOL_ARGS_MAX_BYTES, TOOL_RESULT_MAX_BYTES, Tool, ToolError, ToolSpec},
    tool_outcome::SURROGATE_VAULT_TOOL_NAME,
    types::{ConversationId, ToolName, is_valid_tool_name},
};

/// Default owner run ID for the built-in `schedule` tool when initialized outside a specific subagent run.
pub const DEFAULT_SCHEDULE_OWNER_RUN_ID: &str = "app_root";

/// Fallback subdirectory under `std::env::temp_dir` when `app_local_root` cannot be created.
pub const FALLBACK_WORKSPACE_DIR_NAME: &str = "flm_workspace";

/// Errors occurring during tool registration and registry management.
#[derive(Debug, thiserror::Error, Clone, PartialEq, Eq)]
pub enum RegistryError {
    /// A tool with this name is already registered.
    #[error("tool '{0}' is already registered")]
    DuplicateTool(ToolName),

    /// The tool name is invalid according to pattern `^[a-z][a-z0-9_]{0,63}$`.
    #[error("invalid tool name '{name}': {reason}")]
    InvalidToolName {
        /// The invalid tool name.
        name: String,
        /// Reason for failure.
        reason: String,
    },
}

/// Request structure for dispatching a tool execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallRequest {
    /// Name of the tool to execute.
    pub name: ToolName,
    /// JSON arguments for the tool invocation.
    pub arguments: serde_json::Value,
    /// Optional conversation ID for conversation-scoped permission grants.
    pub conversation_id: Option<ConversationId>,
}

impl ToolCallRequest {
    /// Creates a new tool call request.
    #[must_use]
    pub const fn new(name: ToolName, arguments: serde_json::Value) -> Self {
        Self {
            name,
            arguments,
            conversation_id: None,
        }
    }

    /// Sets the conversation ID for this request.
    #[must_use]
    pub fn with_conversation(mut self, conversation_id: ConversationId) -> Self {
        self.conversation_id = Some(conversation_id);
        self
    }
}

/// Ownership scope of a [`ToolRegistry`] controlling whether catalog sync updates app-global
/// shared services such as `TimerWheelService`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RegistryScope {
    /// Application root registry owning global background service bindings (`TimerWheelService`).
    Root,
    /// Conversation- or turn-scoped fork whose ephemeral brokers, overrides, or stores must never
    /// overwrite global background service state.
    ScopedFork,
}

/// Registry of tools with policy enforcement and invocation dispatch (`L72.B.3`, `L72.F.3`).
pub struct ToolRegistry {
    pub(crate) scope: RegistryScope,
    pub(crate) tools: HashMap<ToolName, Arc<dyn Tool>>,
    /// Immutable cached snapshot of enabled [`ToolSpec`]s sorted by wire name (`L72.F.3`).
    cached_specs: Arc<std::sync::OnceLock<Arc<[ToolSpec]>>>,
    policy: Policy,
    bookmark_store: Option<crate::bookmarks::BookmarkStore>,
    broker: Option<Arc<dyn crate::broker::PermissionBroker>>,
    /// Set of explicitly disabled tool names from `FlmConfig`.
    pub(crate) disabled_tools: HashSet<String>,
    /// Set of explicitly disabled MCP server IDs from `FlmConfig`.
    pub(crate) disabled_mcp_servers: HashSet<String>,
    /// Shared execution control handle for pause/resume/stop and RAM budget enforcement.
    execution_control: crate::execution_control::ExecutionControlHandle,
    /// Single shared per-run asynchronous execution context (`L72.B.3`).
    execution_context: crate::delivery_guard::AsyncExecutionContext,
    /// Active host platform capabilities gating tool availability (`L73.A.2`).
    pub(crate) host_capabilities: HostCapabilities,
    /// Shared session workspace context ({ root, cwd, vfs }) (`L73.A.1`).
    pub(crate) workspace_context: Option<crate::sandbox::SharedWorkspaceContext>,
    /// Shared store of full tool observations backing `read_observation`.
    observation_store: crate::observation::ObservationStore,
    /// Inner registry for llm-tool statically typed tools.
    pub inner: llm_tool::ToolRegistry,
    /// Shared `llm_tool::ToolContext` passed to `#[llm_tool]` invocations (`SharedState`, `extensions`, `conversation_id`).
    pub(crate) tool_context: llm_tool::ToolContext,
    /// Explicit declared permissions for inner `#[llm_tool]` tools (`L84.A.9`).
    inner_permissions: HashMap<ToolName, Permission>,
    /// Replay closures to populate `inner` when `ToolRegistry` is cloned.
    inner_registrars: HashMap<ToolName, InnerRegistrarFn>,
    /// Active multi-scope tool enable/allow/denylist configuration (`[tools]`).
    pub(crate) tools_config: flm_config::ToolsConfig,
    /// Dynamic set of explicitly disabled tool names updated via `apply_live_config` (`L108.A.2`).
    pub(crate) dynamic_disabled_tools: Arc<std::sync::RwLock<HashSet<String>>>,
    /// Dynamic tools configuration updated via `apply_live_config` (`L108.A.2`).
    pub(crate) dynamic_tools_config: Arc<std::sync::RwLock<flm_config::ToolsConfig>>,
    /// Dynamic cached specs snapshot updated when live configuration changes (`L108.A.2`).
    pub(crate) dynamic_specs_override: Arc<std::sync::RwLock<Option<Arc<[ToolSpec]>>>>,
    /// Dynamic Web Sandbox configuration updated via `apply_flm_config` / `apply_live_config` (`L147.A.1`).
    #[cfg(feature = "tool-webview")]
    pub(crate) dynamic_web_sandbox_config:
        Arc<std::sync::RwLock<Option<crate::tools::webview_backend::WebSandboxConfig>>>,
    /// Dynamic security policy updated via live configuration reload (`L147.A.1`).
    pub(crate) dynamic_policy_override: Arc<std::sync::RwLock<Option<Policy>>>,
}

type InnerRegistrarFn = Arc<dyn Fn(&mut llm_tool::ToolRegistry) + Send + Sync>;

impl std::fmt::Debug for ToolRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut ds = f.debug_struct("ToolRegistry");
        ds.field("scope", &self.scope)
            .field("tools", &self.tools)
            .field("cached_specs", &self.cached_specs)
            .field("policy", &self.policy)
            .field("bookmark_store", &self.bookmark_store)
            .field("has_broker", &self.broker.is_some())
            .field("disabled_tools", &self.disabled_tools)
            .field("disabled_mcp_servers", &self.disabled_mcp_servers)
            .field("execution_control", &self.execution_control)
            .field("execution_context", &self.execution_context)
            .field("host_capabilities", &self.host_capabilities)
            .field("has_workspace_context", &self.workspace_context.is_some())
            .field("observation_store", &self.observation_store)
            .field("inner", &self.inner)
            .field("inner_permissions", &self.inner_permissions)
            .field("tools_config", &self.tools_config)
            .field("dynamic_disabled_tools", &self.dynamic_disabled_tools)
            .field("dynamic_tools_config", &self.dynamic_tools_config)
            .field("dynamic_specs_override", &self.dynamic_specs_override);
        #[cfg(feature = "tool-webview")]
        ds.field(
            "dynamic_web_sandbox_config",
            &self.dynamic_web_sandbox_config,
        );
        ds.field("dynamic_policy_override", &self.dynamic_policy_override)
            .finish_non_exhaustive()
    }
}

impl ToolRegistry {
    /// Clones this registry for `ToolRegistry::dispatch` consumers (`BatchTool`, `fork_for_conversation`, `AgentLoop`)
    /// without re-deriving `llm_tool` JSON schemas for tools already stored in `self.tools`.
    #[must_use]
    pub(crate) fn clone_for_dispatch(&self) -> Self {
        let mut cloned_inner = llm_tool::ToolRegistry::new();
        for (name, registrar) in &self.inner_registrars {
            if !self.tools.contains_key(name) {
                registrar(&mut cloned_inner);
            }
        }
        Self {
            scope: self.scope,
            tools: self.tools.clone(),
            cached_specs: Arc::clone(&self.cached_specs),
            policy: self.policy.clone(),
            bookmark_store: self.bookmark_store.clone(),
            broker: self.broker.clone(),
            disabled_tools: self.disabled_tools.clone(),
            disabled_mcp_servers: self.disabled_mcp_servers.clone(),
            execution_control: self.execution_control.clone(),
            execution_context: self.execution_context.clone(),
            host_capabilities: self.host_capabilities,
            workspace_context: self.workspace_context.clone(),
            observation_store: self.observation_store.clone(),
            inner: cloned_inner,
            tool_context: self.tool_context.clone(),
            inner_permissions: self.inner_permissions.clone(),
            inner_registrars: self.inner_registrars.clone(),
            tools_config: self.tools_config.clone(),
            dynamic_disabled_tools: Arc::clone(&self.dynamic_disabled_tools),
            dynamic_tools_config: Arc::clone(&self.dynamic_tools_config),
            dynamic_specs_override: Arc::clone(&self.dynamic_specs_override),
            #[cfg(feature = "tool-webview")]
            dynamic_web_sandbox_config: Arc::clone(&self.dynamic_web_sandbox_config),
            dynamic_policy_override: Arc::clone(&self.dynamic_policy_override),
        }
    }

    /// Returns the currently attached [`llm_tool::SurrogateVault`] if one has been initialized
    /// on this registry (zero-allocation `None` when unused).
    #[must_use]
    pub fn active_surrogate_vault(&self) -> Option<llm_tool::SurrogateVault> {
        self.tool_context.get_ext::<llm_tool::SurrogateVault>()
    }

    /// Obtains this registry's session [`llm_tool::SurrogateVault`], lazily initializing and
    /// attaching one into `self.tool_context` if not yet present.
    ///
    /// # Errors
    /// Returns [`llm_tool::ToolError`] if the `ToolContext` extensions lock is poisoned.
    pub fn surrogate_vault(&self) -> Result<llm_tool::SurrogateVault, llm_tool::ToolError> {
        self.tool_context.surrogate_vault()
    }

    /// Replaces the session [`llm_tool::SurrogateVault`] on this registry.
    pub fn set_surrogate_vault(&mut self, vault: llm_tool::SurrogateVault) {
        self.tool_context = self.tool_context.clone().with_surrogate_vault(vault);
    }

    /// Builder method attaching a session [`llm_tool::SurrogateVault`] to this registry.
    #[must_use]
    pub fn with_surrogate_vault(mut self, vault: llm_tool::SurrogateVault) -> Self {
        self.set_surrogate_vault(vault);
        self
    }

    /// Mints an opaque [`llm_tool::SurrogateHandle`] (`<surrogate:kind:id>`) in this registry's
    /// session [`llm_tool::SurrogateVault`].
    ///
    /// # Errors
    /// Returns [`ToolError`] if `kind` or `raw_value` is invalid or if the vault lock is poisoned.
    pub fn mint_surrogate(
        &self,
        kind: &str,
        raw_value: impl Into<String>,
    ) -> Result<llm_tool::SurrogateHandle, ToolError> {
        self.tool_context
            .mint_surrogate(kind, raw_value)
            .map_err(|err| ToolError::InvalidArgs {
                name: ToolName::new(SURROGATE_VAULT_TOOL_NAME),
                reason: err.to_string(),
            })
    }

    /// Returns the attached [`crate::tool_outcome::SurrogateHostBindings`] on this registry, if any (`SEC-14`).
    #[must_use]
    pub fn active_surrogate_host_bindings(
        &self,
    ) -> Option<crate::tool_outcome::SurrogateHostBindings> {
        self.tool_context
            .get_ext::<crate::tool_outcome::SurrogateHostBindings>()
    }

    /// Binds a surrogate token (`"<surrogate:kind:id>"`) to `allowed_hosts` on this registry (`SEC-14`).
    pub fn bind_surrogate_hosts<I, S>(&self, token: &str, allowed_hosts: I)
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let bindings = self.active_surrogate_host_bindings().unwrap_or_else(|| {
            let fresh = crate::tool_outcome::SurrogateHostBindings::new();
            if let Err(err) = self.tool_context.set_ext(fresh.clone()) {
                tracing::warn!(error = %err, "failed storing SurrogateHostBindings in ToolContext");
            }
            fresh
        });
        bindings.bind_token_hosts(token, allowed_hosts);
    }

    /// Mints a host-pinned [`llm_tool::SurrogateHandle`] restricted to `allowed_hosts` (`SEC-14`).
    ///
    /// # Errors
    /// Returns [`ToolError`] if minting fails.
    pub fn mint_surrogate_for_hosts<I, S>(
        &self,
        kind: &str,
        raw_value: impl Into<String>,
        allowed_hosts: I,
    ) -> Result<llm_tool::SurrogateHandle, ToolError>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let handle = self.mint_surrogate(kind, raw_value)?;
        self.bind_surrogate_hosts(handle.token(), allowed_hosts);
        Ok(handle)
    }

    /// Returns definitions of all enabled tools, including dynamically-type-erased and explicitly
    /// static `llm-tool` tools, populated with accurate [`llm_tool::ToolEffect`],
    /// [`llm_tool::ToolProvenance`], and [`llm_tool::OutputSanitization`] metadata.
    #[must_use]
    pub fn llm_definitions(&self) -> Vec<llm_tool::ToolDefinition> {
        let mut defs: Vec<llm_tool::ToolDefinition> = self
            .inner
            .definitions()
            .into_iter()
            .filter(|def| {
                self.is_tool_enabled(&def.name)
                    && !self.tools.contains_key(&ToolName::new(&def.name))
            })
            .collect();
        for spec in self.specs_slice() {
            let (effect, provenance, sanitization) = if let Some(tool) = self.tools.get(&spec.name)
            {
                let eff = if tool.is_idempotent() {
                    llm_tool::ToolEffect::ReadOnly
                } else {
                    tool.permission().to_tool_effect()
                };
                (eff, tool.tool_provenance(), tool.output_sanitization())
            } else {
                (
                    llm_tool::ToolEffect::Mutating,
                    llm_tool::ToolProvenance::Trusted,
                    llm_tool::OutputSanitization::default(),
                )
            };
            defs.push(
                llm_tool::ToolDefinition::with_effect(
                    spec.name.to_string(),
                    spec.description.clone(),
                    spec.parameters.clone(),
                    effect,
                )
                .with_provenance(provenance)
                .with_output_sanitization(sanitization),
            );
        }
        defs.sort_by(|a, b| a.name.cmp(&b.name));
        defs
    }
}

impl Clone for ToolRegistry {
    fn clone(&self) -> Self {
        let mut cloned_inner = llm_tool::ToolRegistry::new();
        for registrar in self.inner_registrars.values() {
            registrar(&mut cloned_inner);
        }
        Self {
            scope: self.scope,
            tools: self.tools.clone(),
            cached_specs: Arc::clone(&self.cached_specs),
            policy: self.policy.clone(),
            bookmark_store: self.bookmark_store.clone(),
            broker: self.broker.clone(),
            disabled_tools: self.disabled_tools.clone(),
            disabled_mcp_servers: self.disabled_mcp_servers.clone(),
            execution_control: self.execution_control.clone(),
            execution_context: self.execution_context.clone(),
            host_capabilities: self.host_capabilities,
            workspace_context: self.workspace_context.clone(),
            observation_store: self.observation_store.clone(),
            inner: cloned_inner,
            tool_context: self.tool_context.clone(),
            inner_permissions: self.inner_permissions.clone(),
            inner_registrars: self.inner_registrars.clone(),
            tools_config: self.tools_config.clone(),
            dynamic_disabled_tools: Arc::clone(&self.dynamic_disabled_tools),
            dynamic_tools_config: Arc::clone(&self.dynamic_tools_config),
            dynamic_specs_override: Arc::clone(&self.dynamic_specs_override),
            #[cfg(feature = "tool-webview")]
            dynamic_web_sandbox_config: Arc::clone(&self.dynamic_web_sandbox_config),
            dynamic_policy_override: Arc::clone(&self.dynamic_policy_override),
        }
    }
}

impl ToolRegistry {
    pub(crate) fn record_inherited_flm_config(&self, config: &flm_config::FlmConfig) {
        if let Err(err) = self
            .tool_context
            .set_ext(InheritedFlmConfigExt(config.clone()))
        {
            tracing::trace!(error = %err, "failed storing InheritedFlmConfigExt in ToolContext");
        }
    }

    #[must_use]
    pub(crate) fn inherited_flm_config(&self) -> Option<flm_config::FlmConfig> {
        self.tool_context
            .get_ext::<InheritedFlmConfigExt>()
            .map(|ext| ext.0)
    }

    pub(crate) fn record_inherited_approval_provider(
        &self,
        provider: Arc<dyn crate::agent_loop::ApprovalProvider>,
        has_custom_approval_provider: bool,
    ) {
        if let Err(err) = self.tool_context.set_ext(InheritedApprovalProviderExt {
            provider,
            has_custom_approval_provider,
        }) {
            tracing::trace!(
                error = %err,
                "failed storing InheritedApprovalProviderExt in ToolContext"
            );
        }
    }

    #[must_use]
    pub(crate) fn inherited_approval_provider(
        &self,
    ) -> Option<(Arc<dyn crate::agent_loop::ApprovalProvider>, bool)> {
        self.tool_context
            .get_ext::<InheritedApprovalProviderExt>()
            .map(|ext| (ext.provider, ext.has_custom_approval_provider))
    }

    pub(crate) fn publish_active_turn_taint(&self, taint: &crate::provenance::TurnTaint) {
        if let Some(slot) = self.tool_context.get_ext::<InheritedTurnTaintSlot>() {
            *slot
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = taint.clone();
        } else {
            let fresh = InheritedTurnTaintSlot(Arc::new(std::sync::Mutex::new(taint.clone())));
            if let Err(err) = self.tool_context.set_ext(fresh) {
                tracing::trace!(error = %err, "failed initializing InheritedTurnTaintSlot");
            }
        }
    }

    #[must_use]
    pub(crate) fn active_turn_taint(&self) -> Option<crate::provenance::TurnTaint> {
        self.tool_context
            .get_ext::<InheritedTurnTaintSlot>()
            .map(|slot| slot.current_lattice_or_raw().0)
    }

    #[must_use]
    pub(crate) fn active_turn_taint_slot(&self) -> Option<InheritedTurnTaintSlot> {
        self.tool_context.get_ext::<InheritedTurnTaintSlot>()
    }
}

#[derive(Clone)]
pub(crate) struct InheritedFlmConfigExt(pub(crate) flm_config::FlmConfig);

#[derive(Clone)]
pub(crate) struct InheritedApprovalProviderExt {
    pub(crate) provider: Arc<dyn crate::agent_loop::ApprovalProvider>,
    pub(crate) has_custom_approval_provider: bool,
}

#[derive(Clone)]
pub(crate) struct InheritedTurnTaintSlot(
    pub(crate) Arc<std::sync::Mutex<crate::provenance::TurnTaint>>,
);

impl std::fmt::Debug for InheritedTurnTaintSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InheritedTurnTaintSlot")
            .finish_non_exhaustive()
    }
}

impl InheritedTurnTaintSlot {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self(Arc::new(std::sync::Mutex::new(
            crate::provenance::TurnTaint::new(),
        )))
    }

    #[must_use]
    pub(crate) fn current_lattice_or_raw(
        &self,
    ) -> (crate::provenance::TurnTaint, crate::taint::TurnTaint) {
        let raw = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let lattice = raw.to_lattice_taint();
        (raw, lattice)
    }
}

mod dispatch;
#[cfg(feature = "tool-webview")]
pub(crate) use dispatch::current_dispatch_conversation_id;
mod registry_tail;
