#![forbid(unsafe_code)]
//! Agent subsystem wiring for `ChatApp`: `McpClientManager` (`L79.A.1`), `SkillLoader` (`L79.A.2`),
//! and `HookRegistry::dispatch` (`L79.B.1`).

use std::{
    collections::HashMap,
    path::Path,
    str::FromStr,
    sync::{Arc, RwLock},
    time::Duration,
};

use flm_agent::{
    Policy, ToolRegistry,
    hooks::{HookEvent, HookHandler, HookOutcome, HookRegistry},
    mcp::{
        MCP_CONSENT_FILENAME, McpClientManager, McpError, McpRpcLogEntry, McpServerState,
        McpServerStatus, McpServerTransport, McpToolAccessMode, McpToolSpec, McpTrafficLog,
        StdioMcpTransport, StdioServerCommand, discover_with_timeout,
    },
    skills::{ConsentRecord, LoadedSkillEntry, SkillCatalogInjectionResult, SkillLoader},
};
use flm_config::{
    error::ConfigError,
    mcp::{McpServerConfig, McpTransportConfig},
    secrets::SecretRef,
};

use crate::{app::ChatApp, error::ChatError, mcp_http_transport::HttpMcpTransport};

/// Upper bound for the handshake + `tools/list` of one server while `ChatApp` opens; a hung
/// server must not stall startup for the full per-request timeout.
pub const MCP_STARTUP_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// Shared subsystem state attached to `ChatAppInner` (`L79.A.1`, `L79.A.2`, `L79.B.1`).
#[derive(Debug)]
pub struct AgentSubsystemState {
    /// Connected MCP client manager (`L79.A.1`).
    pub mcp_manager: RwLock<McpClientManager>,
    /// Progressive skill loader scanning `.agents/skills/`, `.claude/skills/`, and `.ferrislm/skills/` (`L79.A.2`).
    pub skill_loader: Arc<RwLock<SkillLoader>>,
    /// Precomputed `Zone 0c` metadata-only skill catalog discovered at `t = 0` (`L79.A.2`).
    pub zone_0c_skills: SkillCatalogInjectionResult,
    /// Verified SHA-256 `ConsentRecord`s for skills on disk (`L79.A.2`).
    pub skill_consents: Arc<RwLock<HashMap<String, ConsentRecord>>>,
    /// Deterministic hook registry (`SessionStart`, `PreToolUse`, `PostToolUse`, `TurnEnd`, `Stop`, `L79.B.1`).
    pub hook_registry: tokio::sync::RwLock<HookRegistry>,
    /// Live remote control session credentials & connected client tracker (`/remote-control`).
    pub remote_control: crate::universal_mesh::remote_control::RemoteControlSessionState,
    /// Active background HTTP server handle started by `/remote-control start`.
    pub remote_control_server:
        tokio::sync::Mutex<Option<(std::net::SocketAddr, tokio::task::JoinHandle<()>)>>,
    /// In-memory foreground recurring prompt loop scheduler (`/loop`).
    pub session_loops: crate::commands::insights_recap::SessionLoopRegistry,
    /// Background ticker task driving active `/loop` entries.
    pub loop_ticker_task: tokio::sync::Mutex<Option<tokio::task::JoinHandle<()>>>,
    /// Active unified reasoning effort override (`/effort`).
    pub active_effort: RwLock<Option<flm_config::ReasoningEffortLevel>>,
    /// Whether classifier-guarded auto-approval (`/permissions auto-classifier`) is active.
    pub auto_classifier_enabled: std::sync::atomic::AtomicBool,
}

#[derive(Debug)]
struct BackendHookEvaluator {
    backend: Arc<dyn flm_agent::InferenceBackend>,
}

impl BackendHookEvaluator {
    async fn run_eval(&self, system_prompt: &str, user_payload: String) -> HookOutcome {
        let req = flm_agent::GenerateRequest {
            messages: vec![
                flm_agent::Message::new(flm_agent::Role::System, system_prompt),
                flm_agent::Message::user(user_payload),
            ],
            max_tokens: Some(flm_agent::TokenCount::new(512)),
            priority: flm_agent::RunPriority::Interactive,
            mode: flm_config::SessionExecutionMode::Anonymous,
            enable_thinking: Some(false),
            ..flm_agent::GenerateRequest::default()
        };
        let mut handle = match self.backend.generate(req).await {
            Ok(h) => h,
            Err(err) => {
                return HookOutcome::Error {
                    message: format!("hook evaluator backend error: {err}"),
                };
            }
        };
        let mut acc = String::new();
        while let Some(ev) = handle.next_event().await {
            match ev {
                flm_agent::backend::TokenEvent::Content(chunk) => {
                    if acc.len().saturating_add(chunk.len()) <= 32 * 1024 {
                        acc.push_str(&chunk);
                    }
                }
                flm_agent::backend::TokenEvent::Error(err) => {
                    return HookOutcome::Error {
                        message: format!("hook evaluator stream error: {err}"),
                    };
                }
                flm_agent::backend::TokenEvent::Finish => break,
                _ => {}
            }
        }
        flm_agent::hooks_extended::parse_structured_hook_output(&acc)
    }
}

impl flm_agent::hooks::PromptHookEvaluator for BackendHookEvaluator {
    fn evaluate<'a>(
        &'a self,
        template: &'a str,
        payload: &'a str,
    ) -> std::pin::Pin<Box<dyn Future<Output = HookOutcome> + Send + 'a>> {
        let user_msg =
            format!("Prompt hook instructions:\n{template}\n\nEvent payload:\n{payload}");
        Box::pin(async move {
            self.run_eval(
                "Evaluate the lifecycle hook and reply with JSON containing permissionDecision (allow|deny|ask) or additionalContext.",
                user_msg,
            )
            .await
        })
    }
}

impl flm_agent::hooks_extended::AgentHookEvaluator for BackendHookEvaluator {
    fn evaluate_agent<'a>(
        &'a self,
        event: &'a HookEvent,
        instructions: &'a str,
        payload: &'a str,
        _model: Option<&'a str>,
        max_steps: u32,
    ) -> std::pin::Pin<Box<dyn Future<Output = HookOutcome> + Send + 'a>> {
        let user_msg = format!(
            "Agent verifier hook (event={}, max_steps={max_steps}):\n{instructions}\n\nEvent payload:\n{payload}",
            event.as_str()
        );
        Box::pin(async move {
            self.run_eval(
                "You are a strict read-only verifier hook. Reply with JSON containing permissionDecision (allow|deny|ask), stopReason, or additionalContext.",
                user_msg,
            )
            .await
        })
    }
}

impl AgentSubsystemState {
    /// Initializes [`AgentSubsystemState`] for `workspace_root` and `mcp_cfg`, populating
    /// `Zone 0c` skill metadata at `t = 0` (unless `bare_mode` is active) and registering configured MCP tools into `tools_reg`.
    #[must_use]
    pub fn initialize(
        workspace_root: &Path,
        mcp_cfg: &flm_config::mcp::McpConfig,
        tools_reg: &mut ToolRegistry,
        bare_mode: bool,
    ) -> Self {
        let mcp_manager = McpClientManager::from_mcp_config(mcp_cfg)
            .with_consent_file(workspace_root.join(MCP_CONSENT_FILENAME));
        if !bare_mode && let Err(err) = mcp_manager.register_into_tool_registry(tools_reg) {
            tracing::warn!(error = %err, "Failed initial MCP tool registration");
        }
        let mut skill_loader = SkillLoader::new(workspace_root.to_string_lossy().into_owned());
        let discovered = if bare_mode {
            Vec::new()
        } else {
            skill_loader.discover_workspace_skills(workspace_root)
        };
        let zone_0c_skills = skill_loader.plan_zone_0c_skill_catalog(&discovered, 8192);
        let shared_skill_loader = Arc::new(RwLock::new(skill_loader));
        let skill_consents = Arc::new(RwLock::new(HashMap::new()));
        let mut read_skill_tool = flm_agent::tools::ReadSkillTool::from_shared_loader(
            Arc::clone(&shared_skill_loader),
            workspace_root.to_path_buf(),
        )
        .with_consents(Arc::clone(&skill_consents));
        if let Some(disc_arc) = tools_reg.get(&flm_agent::ToolName::new(
            flm_agent::names::TOOL_NAME_DISCOVER_TOOLS,
        )) && let Some(disc) = disc_arc
            .as_any()
            .and_then(|a| a.downcast_ref::<flm_agent::tools::DiscoverToolsTool>())
        {
            read_skill_tool = read_skill_tool.with_group_state(disc.state().clone());
        }
        if let Err(err) = tools_reg.register_or_replace_llm_tool(read_skill_tool) {
            tracing::warn!(error = %err, "Failed registering shared read_skill tool");
        }
        tracing::trace!(
            count = discovered.len(),
            bare_mode,
            "Discovered workspace skills at t = 0"
        );
        Self {
            mcp_manager: RwLock::new(mcp_manager),
            skill_loader: shared_skill_loader,
            zone_0c_skills,
            skill_consents,
            hook_registry: tokio::sync::RwLock::new(HookRegistry::empty()),
            remote_control: crate::universal_mesh::remote_control::RemoteControlSessionState::new(),
            remote_control_server: tokio::sync::Mutex::new(None),
            session_loops: crate::commands::insights_recap::SessionLoopRegistry::new(),
            loop_ticker_task: tokio::sync::Mutex::new(None),
            active_effort: RwLock::new(None),
            auto_classifier_enabled: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Returns `true` when at least one lifecycle hook handler is registered.
    pub async fn has_registered_hooks(&self) -> bool {
        let guard = self.hook_registry.read().await;
        !guard.is_empty()
    }

    /// Hydrates configured declarative hooks (`agent.toml` + `.claude/settings.json`) and enabled
    /// installed plugin skill directories at startup (skipped completely when `bare_mode` is `true`).
    pub fn hydrate_hooks_and_plugins(
        &self,
        hooks_cfg: &[flm_config::hooks::HookConfig],
        workspace_root: &Path,
        store_dir: &Path,
        backend: Arc<dyn flm_agent::InferenceBackend>,
        bare_mode: bool,
        workspace_trusted: bool,
    ) {
        if bare_mode {
            return;
        }
        if !hooks_cfg.is_empty() {
            match self.hook_registry.try_write() {
                Ok(mut guard) => {
                    let prompt_eval: Arc<dyn flm_agent::hooks::PromptHookEvaluator> =
                        Arc::new(BackendHookEvaluator {
                            backend: Arc::clone(&backend),
                        });
                    let agent_eval: Arc<dyn flm_agent::hooks_extended::AgentHookEvaluator> =
                        Arc::new(BackendHookEvaluator { backend });
                    flm_agent::hooks_extended::register_hooks_from_config(
                        &mut guard,
                        hooks_cfg,
                        flm_agent::hooks::HookSource::Project,
                        workspace_trusted,
                        Some(&prompt_eval),
                        Some(&agent_eval),
                    );
                }
                Err(err) => {
                    tracing::warn!(error = %err, "Could not acquire hook_registry write lock at startup");
                }
            }
        }
        match flm_config::PluginRegistryStore::load(store_dir) {
            Ok(store) => {
                let bundle = store.collect_enabled_assets();
                let mut loader = self
                    .skill_loader
                    .write()
                    .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
                loader.set_extra_skill_dirs(bundle.skill_dirs);
                let discovered = loader.discover_workspace_skills(workspace_root);
                drop(loader);
                tracing::debug!(
                    count = discovered.len(),
                    "Hydrated workspace and enabled plugin skills at startup"
                );
            }
            Err(err) => {
                tracing::debug!(error = %err, "Skipping plugin registry hydration at startup");
            }
        }
    }

    /// Read-locks the MCP manager (poisoning is tolerated: the manager's own state is
    /// interior-locked).
    fn mcp(&self) -> std::sync::RwLockReadGuard<'_, McpClientManager> {
        self.mcp_manager
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
    }

    /// Connects every server the manager knows as [`McpServerState::Configured`] (enabled in
    /// `[mcp].servers`): spawns/opens its transport, runs the handshake and `tools/list` within
    /// [`MCP_STARTUP_CONNECT_TIMEOUT`], and records the outcome per server. Failures are
    /// recorded as [`McpServerState::Failed`] and never abort the caller.
    ///
    /// The manager lock is only held around synchronous bookkeeping, never across an await.
    pub async fn connect_configured_mcp_servers(&self) -> Vec<McpServerStatus> {
        let (pending, log): (Vec<(String, McpServerConfig)>, McpTrafficLog) = {
            let mgr = self.mcp();
            let pending = mgr
                .server_statuses()
                .into_iter()
                .filter(|status| status.state == McpServerState::Configured)
                .filter_map(|status| {
                    mgr.server_config(&status.server_id)
                        .map(|cfg| (status.server_id.clone(), cfg.clone()))
                })
                .collect();
            (pending, mgr.traffic_log())
        };
        let connections = pending.into_iter().map(|(server_id, cfg)| {
            let log = log.clone();
            async move {
                let outcome = connect_one_mcp_server(&server_id, &cfg, log).await;
                (server_id, outcome)
            }
        });
        let outcomes = futures::future::join_all(connections).await;
        let mgr = self.mcp();
        for (server_id, outcome) in outcomes {
            match outcome {
                Ok((transport, tools)) => {
                    tracing::info!(server_id = %server_id, tools = tools.len(), "MCP server connected");
                    mgr.attach_connected_server(transport, tools);
                }
                Err((transport, err)) => {
                    tracing::warn!(server_id = %server_id, error = %err, "MCP server connection failed");
                    mgr.record_server_failure(&server_id, transport, &err);
                }
            }
        }
        mgr.server_statuses()
    }

    /// Returns `true` when `mcp_cfg` differs from the servers or enablement states currently tracked
    /// by [`Self::mcp_manager`], indicating a live MCP reload is needed (`P1-2`).
    #[must_use]
    pub fn needs_mcp_config_sync(&self, mcp_cfg: &flm_config::mcp::McpConfig) -> bool {
        let mgr = self.mcp();
        if mgr.configured_servers() != &mcp_cfg.servers {
            return true;
        }
        let statuses = mgr.server_statuses();
        drop(mgr);
        for (sid, srv_cfg) in &mcp_cfg.servers {
            let should_be_enabled = mcp_cfg.enabled && srv_cfg.enabled;
            let state = statuses
                .iter()
                .find(|s| s.server_id == *sid)
                .map(|s| &s.state);
            let is_disabled = matches!(state, Some(McpServerState::Disabled));
            if should_be_enabled == is_disabled {
                return true;
            }
        }
        false
    }

    /// Removes every live MCP transport from the manager and shuts it down (terminating stdio
    /// child processes, releasing HTTP sessions).
    pub async fn shutdown_mcp(&self) {
        let transports = self.mcp().take_transports();
        for transport in transports {
            if let Err(err) = transport.shutdown().await {
                tracing::warn!(server_id = transport.server_id(), error = %err, "MCP transport shutdown failed");
            }
        }
    }
}

/// Outcome of connecting one server: the transport plus its tools, or the transport (when it
/// was created) plus the error so it can still be shut down.
type ConnectOutcome = Result<
    (Arc<dyn McpServerTransport>, Vec<McpToolSpec>),
    (Option<Arc<dyn McpServerTransport>>, McpError),
>;

/// Builds and discovers one configured server within [`MCP_STARTUP_CONNECT_TIMEOUT`].
async fn connect_one_mcp_server(
    server_id: &str,
    cfg: &McpServerConfig,
    log: McpTrafficLog,
) -> ConnectOutcome {
    let transport = build_mcp_transport(server_id, cfg, log, MCP_STARTUP_CONNECT_TIMEOUT)
        .map_err(|err| (None, err))?;
    match discover_with_timeout(transport.as_ref(), MCP_STARTUP_CONNECT_TIMEOUT).await {
        Ok(tools) => Ok((transport, tools)),
        Err(err) => Err((Some(transport), err)),
    }
}

/// Builds the live transport declared by `cfg.transport`: a [`StdioMcpTransport`] child process
/// or an [`HttpMcpTransport`] (bearer token resolved through [`SecretRef`]).
///
/// # Errors
/// Returns [`McpError::Spawn`] when the stdio command cannot start, or
/// [`McpError::Configuration`] when the URL or `auth_token` reference is invalid/unresolvable.
pub fn build_mcp_transport(
    server_id: &str,
    cfg: &McpServerConfig,
    log: McpTrafficLog,
    timeout: Duration,
) -> Result<Arc<dyn McpServerTransport>, McpError> {
    match &cfg.transport {
        McpTransportConfig::Stdio { command, args, env } => {
            let mut spec = StdioServerCommand::new(command.clone(), args.clone());
            spec.env = env.clone();
            let transport = StdioMcpTransport::spawn_with_timeout(server_id, spec, log, timeout)?;
            Ok(Arc::new(transport))
        }
        McpTransportConfig::Http { url, auth_token } => {
            let token = auth_token
                .as_deref()
                .map(|raw| resolve_mcp_auth_token(server_id, raw))
                .transpose()?;
            let transport = HttpMcpTransport::with_options(server_id, url, token, log, timeout)?;
            Ok(Arc::new(transport))
        }
    }
}

/// Resolves the configured `auth_token`: `env:NAME` / `keychain:NAME` references go through the
/// [`SecretRef`] resolver; any other value is the literal bearer token the field documents.
fn resolve_mcp_auth_token(server_id: &str, raw: &str) -> Result<String, McpError> {
    let configuration_error = |reason: String| McpError::Configuration {
        server_id: server_id.to_owned(),
        reason,
    };
    match SecretRef::from_str(raw) {
        Ok(reference) => match reference.resolve() {
            Ok(Some(token)) => Ok(token),
            Ok(None) => Err(configuration_error(format!(
                "auth_token secret '{reference}' could not be resolved (unset variable or missing keychain entry)"
            ))),
            Err(err) => Err(configuration_error(format!(
                "auth_token secret '{reference}' is invalid: {err}"
            ))),
        },
        Err(ConfigError::RawSecretLiteralForbidden { .. }) => Ok(raw.to_owned()),
        Err(err) => Err(configuration_error(format!(
            "auth_token is a malformed secret reference: {err}"
        ))),
    }
}

impl ChatApp {
    /// Accesses the shared [`AgentSubsystemState`] (`L79.A.1`, `L79.A.2`, `L79.B.1`).
    #[must_use]
    pub fn subsystems(&self) -> &Arc<AgentSubsystemState> {
        &self.inner.subsystems
    }

    /// Accesses the shared [`crate::app::ChatAppInner`] reference.
    #[must_use]
    pub const fn inner_ref(&self) -> &Arc<crate::app::ChatAppInner> {
        &self.inner
    }

    /// Registers MCP tools for `server_id` in [`McpClientManager`] and binds `mcp__{server}__{tool}`
    /// into `ChatApp`'s live [`ToolRegistry`] (`L79.A.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if tool registration fails.
    pub fn register_mcp_server_tools(
        &self,
        server_id: &str,
        tools: Vec<McpToolSpec>,
    ) -> Result<Vec<String>, ChatError> {
        {
            let mgr = self
                .inner
                .subsystems
                .mcp_manager
                .write()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            mgr.register_server_tools(server_id.to_owned(), tools);
        }
        self.sync_mcp_tools_into_registry()
    }

    /// Grants a SHA-256 [`ConsentRecord`] for a write-capable MCP tool (`mcp__{server}__{tool}`)
    /// or MCP server (`L79.A.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if re-syncing the tool registry fails.
    pub fn grant_mcp_tool_consent(
        &self,
        canonical_tool_or_server_id: &str,
        consent: ConsentRecord,
    ) -> Result<(), ChatError> {
        {
            let mgr = self
                .inner
                .subsystems
                .mcp_manager
                .write()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            mgr.grant_tool_consent(canonical_tool_or_server_id.to_owned(), consent);
        }
        let registered = self.sync_mcp_tools_into_registry()?;
        tracing::trace!(
            count = registered.len(),
            "Synced MCP consent tools into ToolRegistry"
        );
        Ok(())
    }

    /// Configures the [`McpToolAccessMode`] (`ReadOnly` or `WriteCapable`) for `mcp__{server}__{tool}`
    /// and updates the live [`ToolRegistry`] (`L79.A.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if re-syncing the tool registry fails.
    pub fn set_mcp_tool_access_mode(
        &self,
        canonical_tool_name: &str,
        mode: McpToolAccessMode,
    ) -> Result<(), ChatError> {
        {
            let mgr = self
                .inner
                .subsystems
                .mcp_manager
                .write()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            mgr.set_tool_access_mode(canonical_tool_name.to_owned(), mode);
        }
        let registered = self.sync_mcp_tools_into_registry()?;
        tracing::trace!(
            count = registered.len(),
            "Synced MCP access mode tools into ToolRegistry"
        );
        Ok(())
    }

    /// Returns recorded MCP JSON-RPC traffic frames, optionally filtered by `server_id` and bounded by `limit` (`L76.D.5`).
    #[must_use]
    pub fn mcp_traffic_logs(
        &self,
        server_id: Option<&str>,
        limit: Option<usize>,
    ) -> Vec<McpRpcLogEntry> {
        let mgr = self
            .inner
            .subsystems
            .mcp_manager
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
        mgr.traffic_logs(server_id, limit)
    }

    /// Records an MCP JSON-RPC traffic frame into the subsystem's ring buffer (`L76.D.5`).
    pub fn record_mcp_traffic_log(&self, entry: McpRpcLogEntry) {
        let mgr = self
            .inner
            .subsystems
            .mcp_manager
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
        mgr.record_traffic_log(entry);
    }

    /// Connects a live [`McpServerTransport`]: runs the handshake and `tools/list`, stores the
    /// transport in the [`McpClientManager`], binds `mcp__{server}__{tool}` into the live
    /// [`ToolRegistry`], and enables the tools in the assistant preset (`L84.B.3`).
    ///
    /// # Errors
    /// Returns [`ChatError::Internal`] when discovery fails (the failure is also recorded in
    /// [`Self::mcp_server_statuses`]) or when registry binding fails.
    pub async fn connect_mcp_transport(
        &self,
        transport: Arc<dyn McpServerTransport>,
    ) -> Result<Vec<String>, ChatError> {
        let timeout = {
            let mgr = self.inner.subsystems.mcp();
            mgr.set_consent_file_path(self.inner.config.store_dir.join(MCP_CONSENT_FILENAME));
            mgr.request_timeout()
        };
        let discovered = discover_with_timeout(transport.as_ref(), timeout).await;
        match discovered {
            Ok(tools) => {
                let mgr = self.inner.subsystems.mcp();
                mgr.attach_connected_server(transport, tools);
            }
            Err(err) => {
                let server_id = transport.server_id().to_owned();
                let details = err.to_string();
                {
                    let mgr = self.inner.subsystems.mcp();
                    mgr.record_server_failure(&server_id, Some(transport), &err);
                }
                return Err(ChatError::Internal { details });
            }
        }
        self.rebind_mcp_tools_into_registry_and_preset().await
    }

    /// Connects every enabled `[mcp].servers` entry (see
    /// [`AgentSubsystemState::connect_configured_mcp_servers`]) and binds the discovered tools
    /// into the live registry. Never fails: per-server outcomes are in the returned statuses.
    pub async fn connect_configured_mcp_servers(&self) -> Vec<McpServerStatus> {
        let statuses = self.inner.subsystems.connect_configured_mcp_servers().await;
        let any_connected = statuses
            .iter()
            .any(|status| status.state == McpServerState::Connected);
        if any_connected && let Err(err) = self.rebind_mcp_tools_into_registry_and_preset().await {
            tracing::warn!(error = %err, "binding connected MCP tools into the registry failed");
        }
        statuses
    }

    /// Status of every known MCP server (configured, connected, failed, shut down).
    #[must_use]
    pub fn mcp_server_statuses(&self) -> Vec<McpServerStatus> {
        self.inner.subsystems.mcp().server_statuses()
    }

    /// Shuts down every live MCP transport (terminates stdio child processes).
    pub async fn shutdown_mcp(&self) {
        self.inner.subsystems.shutdown_mcp().await;
    }

    pub(crate) fn sync_mcp_tools_into_registry(&self) -> Result<Vec<String>, ChatError> {
        let mut cloned_reg = (*self.inner.tools()).clone();
        let names = {
            let mgr = self
                .inner
                .subsystems
                .mcp_manager
                .read()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            mgr.register_into_tool_registry(&mut cloned_reg)
                .map_err(|err| ChatError::Internal {
                    details: format!("MCP tool registration failed: {err}"),
                })?
        };
        {
            let mut tools_guard = self
                .inner
                .tools
                .write()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            *tools_guard = Arc::new(cloned_reg);
        }
        Ok(names)
    }

    /// Scans `.agents/skills/`, `.claude/skills/`, and `.ferrislm/skills/` under the workspace root
    /// at `t = 0` and plans the `Zone 0c` catalog within the 2% context budget (`L79.A.2`).
    #[must_use]
    pub fn discover_zone_0c_skills(&self, max_context_length: u32) -> SkillCatalogInjectionResult {
        let workdir = self.workdir();
        let mut loader = self
            .inner
            .subsystems
            .skill_loader
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
        let discovered: Vec<LoadedSkillEntry> = loader.discover_workspace_skills(&workdir);
        loader.plan_zone_0c_skill_catalog(&discovered, max_context_length)
    }

    /// Grants a SHA-256 [`ConsentRecord`] for a workspace skill (`L79.A.2`).
    pub fn grant_skill_consent(&self, skill_name: &str, consent: ConsentRecord) {
        let mut guard = self
            .inner
            .subsystems
            .skill_consents
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
        guard.insert(skill_name.to_owned(), consent);
    }

    /// Loads instructions for `skill_name` on demand from `.agents/skills/`, `.claude/skills/`,
    /// or `.ferrislm/skills/`, enforcing SHA-256 [`ConsentRecord`] verification (`L79.A.2`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if the skill file is missing or its SHA-256 digest mismatches `ConsentRecord`.
    pub fn load_skill_instructions_on_demand(&self, skill_name: &str) -> Result<String, ChatError> {
        let workdir = self.workdir();
        let loader = self
            .inner
            .subsystems
            .skill_loader
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
        let consents = self
            .inner
            .subsystems
            .skill_consents
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
        loader
            .load_instructions_on_demand(&workdir, skill_name, &consents)
            .map_err(|reason| ChatError::Internal { details: reason })
    }

    /// Enforces [`SkillLoader::narrow_capabilities`] for `skill_name`, restricting the session
    /// [`Policy`] and [`ToolRegistry`] strictly to the skill's `allowed_tools` (`L79.A.2`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if `skill_name` metadata is not loaded.
    pub async fn activate_skill_narrowed_policy(
        &self,
        skill_name: &str,
    ) -> Result<Policy, ChatError> {
        let meta = {
            let loader = self
                .inner
                .subsystems
                .skill_loader
                .read()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            loader
                .loaded_skills
                .iter()
                .find(|s| s.metadata.name == skill_name)
                .map(|s| s.metadata.clone())
        };
        let Some(meta) = meta else {
            return Err(ChatError::Internal {
                details: format!("Skill '{skill_name}' not found in loaded catalog"),
            });
        };
        let current_policy = self.inner.policy.read().await.clone();
        let narrowed_policy = {
            let loader = self
                .inner
                .subsystems
                .skill_loader
                .read()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            loader.narrow_capabilities(&current_policy, &meta.allowed_tools)
        };
        let allowed_tools = meta.allowed_tools;
        {
            let mut policy_guard = self.inner.policy.write().await;
            *policy_guard = narrowed_policy.clone();
        }
        {
            let mut cloned_reg = (*self.inner.tools()).clone();
            cloned_reg.set_policy(narrowed_policy.clone());
            for def in cloned_reg.llm_definitions() {
                let is_allowed = allowed_tools.iter().any(|t| t == &def.name);
                cloned_reg.set_tool_enabled(&def.name, is_allowed);
            }
            let mut tools_guard = self
                .inner
                .tools
                .write()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            *tools_guard = Arc::new(cloned_reg);
        }
        Ok(narrowed_policy)
    }

    /// Registers a lifecycle [`HookHandler`] into `ChatApp`'s [`HookRegistry`] (`L79.B.1`).
    pub async fn register_hook(&self, handler: Box<dyn HookHandler>) {
        let mut guard = self.inner.subsystems.hook_registry.write().await;
        guard.register(handler);
    }

    /// Dispatches a [`HookEvent`] through `ChatApp`'s [`HookRegistry`] (`L79.B.1`).
    ///
    /// # Errors
    /// Returns [`HookOutcome`] if a hook with `FailTurn` policy failed.
    pub async fn dispatch_hook(
        &self,
        event: &HookEvent,
        payload: String,
    ) -> Result<HookOutcome, HookOutcome> {
        let guard = self.inner.subsystems.hook_registry.read().await;
        guard.dispatch(event, payload).await
    }

    /// Returns the unified runtime slash command catalog merging compiled built-in descriptors
    /// (`ALL_SLASH_COMMAND_DESCRIPTORS`), discovered workspace/user skills from [`SkillLoader`],
    /// and MCP management commands (`L78.A.1`, `L79.A.2`).
    #[must_use]
    pub fn runtime_slash_command_descriptors(
        &self,
    ) -> Vec<flm_agent::commands::RuntimeSlashCommandDescriptor> {
        use flm_agent::commands::{
            ALL_SLASH_COMMAND_DESCRIPTORS, RuntimeSlashCommandDescriptor, SlashCommandSource,
        };

        let mut out: Vec<RuntimeSlashCommandDescriptor> = ALL_SLASH_COMMAND_DESCRIPTORS
            .iter()
            .map(RuntimeSlashCommandDescriptor::from)
            .collect();

        out.push(RuntimeSlashCommandDescriptor {
            name: "/mcp reload".to_owned(),
            description: "Reload MCP server connections and refresh bridged tool catalogs"
                .to_owned(),
            usage: "/mcp reload".to_owned(),
            icon: "integration_instructions".to_owned(),
            category: "Diagnostics & Introspection".to_owned(),
            is_destructive: false,
            source: SlashCommandSource::McpServer,
        });

        let skill_items: Vec<(String, String)> = {
            let loader = self
                .inner
                .subsystems
                .skill_loader
                .read()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            loader
                .loaded_skills
                .iter()
                .map(|entry| {
                    (
                        entry.metadata.name.clone(),
                        entry.metadata.description.clone(),
                    )
                })
                .collect()
        };
        for (name, description) in skill_items {
            let cmd_name = format!("/{name}");
            if !out.iter().any(|d| d.name.eq_ignore_ascii_case(&cmd_name)) {
                out.push(RuntimeSlashCommandDescriptor {
                    name: cmd_name.clone(),
                    description,
                    usage: format!("{cmd_name} [args]"),
                    icon: "auto_fix_high".to_owned(),
                    category: "Skills".to_owned(),
                    is_destructive: false,
                    source: SlashCommandSource::Skill,
                });
            }
        }
        out
    }

    /// Attempts to resolve and execute `cmd_str` as a user-invocable skill (`/<skill_name> [args]`)
    /// discovered by [`SkillLoader`] (`L79.A.2`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if narrowing policy fails.
    pub async fn try_execute_skill_slash_command(
        &self,
        cmd_str: &str,
    ) -> Result<Option<crate::slash_outcome::SlashCommandOutcome>, ChatError> {
        let trimmed = cmd_str.trim();
        let Some(without_slash) = trimmed.strip_prefix('/') else {
            return Ok(None);
        };
        let mut parts = without_slash.splitn(2, char::is_whitespace);
        let Some(head) = parts.next().filter(|s| !s.is_empty()) else {
            return Ok(None);
        };
        let args_tail = parts.next().map_or("", str::trim);
        let matched_meta = {
            let loader = self
                .inner
                .subsystems
                .skill_loader
                .read()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            loader
                .loaded_skills
                .iter()
                .find(|s| s.metadata.name.eq_ignore_ascii_case(head))
                .map(|s| s.metadata.clone())
        };
        let Some(meta) = matched_meta else {
            return Ok(None);
        };
        let narrowed = self.activate_skill_narrowed_policy(&meta.name).await?;
        drop(narrowed);
        let consents = self
            .inner
            .subsystems
            .skill_consents
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .clone();
        let workspace_root = self.workdir();
        let loaded_res = {
            let mut loader = self
                .inner
                .subsystems
                .skill_loader
                .write()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            loader.read_skill_instructions_with_args(
                &workspace_root,
                &meta.name,
                args_tail,
                &consents,
                flm_agent::skills::SkillPreprocessPolicy {
                    allow_shell_injection: false,
                },
            )
        };
        let body = match loaded_res {
            Ok((fm, _src, rendered, _count)) => {
                if !fm.options.user_invocable {
                    return Err(ChatError::InvalidArgument {
                        reason: format!(
                            "skill `/{}` is marked `user-invocable: false` and cannot be invoked directly via slash command",
                            meta.name
                        ),
                    });
                }
                rendered.body
            }
            Err(err) => {
                tracing::debug!(skill = %meta.name, error = %err, "failed loading full skill instructions; falling back to description");
                meta.description.clone()
            }
        };
        let rendered = if args_tail.is_empty() {
            format!("### Activated Skill `/{}`\n{}", meta.name, body.trim())
        } else {
            format!(
                "### Activated Skill `/{}` (`{args_tail}`)\n{}",
                meta.name,
                body.trim()
            )
        };
        Ok(Some(crate::slash_outcome::SlashCommandOutcome::Message(
            rendered,
        )))
    }

    /// Trigger on-demand loading of a skill's full instruction body (`SKILL.md` / `skill.tmpl.md`) and narrow `CapabilitySet` (`L79.A.2`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if instruction loading or `ConsentRecord` verification fails.
    pub async fn trigger_skill_for_turn(
        &self,
        user_prompt: &str,
        parent_caps: flm_agent::CapabilitySet,
    ) -> Result<
        Option<(
            flm_agent::skills::SkillMetadata,
            String,
            flm_agent::CapabilitySet,
            Policy,
        )>,
        ChatError,
    > {
        let workdir = self.workdir();
        let base_policy = self.inner.policy.read().await.clone();
        let (meta, body, narrowed_caps, narrowed_policy) =
            {
                let consents = self
                    .inner
                    .subsystems
                    .skill_consents
                    .read()
                    .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
                let mut loader = self.inner.subsystems.skill_loader.write().map_err(|_err| {
                    ChatError::Internal {
                        details: "skill_loader lock poisoned".to_owned(),
                    }
                })?;
                let matched = loader
                    .match_and_load_triggered_skill(&workdir, user_prompt, &consents)
                    .map_err(|details| ChatError::Internal { details })?;
                drop(consents);
                let Some((meta, body)) = matched else {
                    return Ok(None);
                };
                let (narrowed_caps, _tools) =
                    loader.narrow_capability_set(parent_caps, &meta.allowed_tools);
                let narrowed_policy = loader.narrow_capabilities(&base_policy, &meta.allowed_tools);
                drop(loader);
                (meta, body, narrowed_caps, narrowed_policy)
            };
        Ok(Some((meta, body, narrowed_caps, narrowed_policy)))
    }
}

/// Dispatches `HookEvent::SessionStart` at the beginning of a turn (`L79.B.1`).
pub async fn dispatch_session_start_hook(
    app: &crate::app::ChatAppInner,
    resumed: bool,
) -> HookOutcome {
    let payload_obj = if resumed {
        flm_agent::hooks::SessionStartPayload::resumed("checkpoint")
    } else {
        flm_agent::hooks::SessionStartPayload::fresh()
    };
    let payload = match serde_json::to_string(&payload_obj) {
        Ok(s) => s,
        Err(err) => {
            tracing::warn!(error = %err, "Failed serializing SessionStartPayload");
            String::new()
        }
    };
    let guard = app.subsystems.hook_registry.read().await;
    match guard.dispatch(&HookEvent::SessionStart, payload).await {
        Ok(outcome) | Err(outcome) => outcome,
    }
}

#[derive(serde::Serialize)]
struct PreToolUseHookPayload<'a> {
    tool_name: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    path: Option<&'a str>,
    arguments: &'a serde_json::Value,
}

/// Typed outcome returned by [`dispatch_pre_tool_use_hook`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PreToolUseHookVerdict {
    /// Proceed with executing the tool (arguments may have been rewritten in place).
    Proceed,
    /// Proceed and append additional hook context into the tool result.
    Inject {
        /// Additional context injected by the hook.
        message: String,
    },
    /// Hook requested explicit interactive user confirmation (fail-closed in headless mode).
    Ask {
        /// Confirmation prompt surfaced to the user.
        prompt: String,
    },
    /// Hook explicitly blocked tool execution or halted the turn.
    Block {
        /// Human-readable denial reason.
        reason: String,
    },
}

/// Dispatches `HookEvent::PreToolUse` before tool execution (`L79.B.1`).
///
/// Supports exit-code-2 block (`HookOutcome::Block`), explicit confirmation (`HookOutcome::Ask`),
/// context injection, and `updatedInput` JSON rewrite (`HookOutcome::Modify`).
pub async fn dispatch_pre_tool_use_hook(
    app: &crate::app::ChatAppInner,
    tool_name: &str,
    args: &mut serde_json::Value,
) -> PreToolUseHookVerdict {
    let path_hint = args
        .get("path")
        .or_else(|| args.get("file_path"))
        .or_else(|| args.get("file"))
        .and_then(serde_json::Value::as_str);
    let payload = match serde_json::to_string(&PreToolUseHookPayload {
        tool_name,
        path: path_hint,
        arguments: args,
    }) {
        Ok(s) => s,
        Err(err) => {
            tracing::warn!(tool = %tool_name, error = %err, "Failed serializing PreToolUse hook payload");
            String::new()
        }
    };
    let outcome = {
        let guard = app.subsystems.hook_registry.read().await;
        guard.dispatch(&HookEvent::PreToolUse, payload).await
    };
    match outcome {
        Ok(HookOutcome::Block { reason } | HookOutcome::StopRun { reason })
        | Err(HookOutcome::Block { reason } | HookOutcome::StopRun { reason }) => {
            tracing::debug!(tool = %tool_name, %reason, "PreToolUse hook blocked tool execution");
            PreToolUseHookVerdict::Block { reason }
        }
        Ok(HookOutcome::Ask { prompt }) | Err(HookOutcome::Ask { prompt }) => {
            tracing::debug!(tool = %tool_name, %prompt, "PreToolUse hook requested explicit approval");
            PreToolUseHookVerdict::Ask { prompt }
        }
        Err(HookOutcome::Error { message }) => {
            tracing::warn!(tool = %tool_name, %message, "PreToolUse hook errored; failing closed");
            PreToolUseHookVerdict::Block {
                reason: format!("PreToolUse hook error (fail-closed): {message}"),
            }
        }
        Ok(HookOutcome::Inject { message }) => PreToolUseHookVerdict::Inject { message },
        Ok(HookOutcome::Modify { updated_payload }) => {
            if let Some(rewritten) =
                flm_agent::hooks::HookEngine::extract_updated_input_json(&updated_payload)
            {
                *args = rewritten;
            }
            PreToolUseHookVerdict::Proceed
        }
        _ => PreToolUseHookVerdict::Proceed,
    }
}

#[derive(serde::Serialize)]
struct PostToolUseHookPayload<'a> {
    tool_name: &'a str,
    preview: &'a str,
}

/// Dispatches `HookEvent::PostToolUse` after tool execution (`L79.B.1`).
pub async fn dispatch_post_tool_use_hook(
    app: &crate::app::ChatAppInner,
    tool_name: &str,
    preview: &mut String,
) {
    let payload = match serde_json::to_string(&PostToolUseHookPayload { tool_name, preview }) {
        Ok(s) => s,
        Err(err) => {
            tracing::warn!(tool = %tool_name, error = %err, "Failed serializing PostToolUse hook payload");
            preview.clone()
        }
    };
    let outcome = {
        let guard = app.subsystems.hook_registry.read().await;
        guard.dispatch(&HookEvent::PostToolUse, payload).await
    };
    match outcome {
        Ok(HookOutcome::Modify { updated_payload }) => {
            *preview = updated_payload;
        }
        Ok(HookOutcome::Inject { message }) => {
            if !preview.is_empty() {
                preview.push('\n');
            }
            preview.push_str(&message);
        }
        _ => {}
    }
}

/// Dispatches `HookEvent::PostToolUseFailure` after a failed tool execution.
pub async fn dispatch_post_tool_use_failure_hook(
    app: &crate::app::ChatAppInner,
    tool_name: &str,
    preview: &mut String,
) {
    let payload = match serde_json::to_string(&PostToolUseHookPayload { tool_name, preview }) {
        Ok(s) => s,
        Err(err) => {
            tracing::warn!(tool = %tool_name, error = %err, "Failed serializing PostToolUseFailure hook payload");
            preview.clone()
        }
    };
    let outcome = {
        let guard = app.subsystems.hook_registry.read().await;
        guard
            .dispatch(&HookEvent::PostToolUseFailure, payload)
            .await
    };
    match outcome {
        Ok(HookOutcome::Modify { updated_payload }) => {
            *preview = updated_payload;
        }
        Ok(HookOutcome::Inject { message }) => {
            if !preview.is_empty() {
                preview.push('\n');
            }
            preview.push_str(&message);
        }
        _ => {}
    }
}

/// Dispatches `HookEvent::TurnEnd` and `HookEvent::Stop` at the conclusion of a turn (`L79.B.1`).
pub async fn dispatch_turn_end_and_stop_hooks(
    app: &crate::app::ChatAppInner,
    accumulated_text: &str,
    cancelled: bool,
) -> HookOutcome {
    let guard = app.subsystems.hook_registry.read().await;
    let turn_end = match guard
        .dispatch(&HookEvent::TurnEnd, accumulated_text.to_owned())
        .await
    {
        Ok(o) | Err(o) => o,
    };
    if cancelled || matches!(turn_end, HookOutcome::StopRun { .. }) {
        match guard
            .dispatch(&HookEvent::Stop, accumulated_text.to_owned())
            .await
        {
            Ok(stop_out) | Err(stop_out) => return stop_out,
        }
    }
    turn_end
}
