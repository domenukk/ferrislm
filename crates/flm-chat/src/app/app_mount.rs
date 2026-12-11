//! Storage mounting, encryption resolution, and configuration for `ChatApp`.

use std::{fmt, path::PathBuf, sync::Arc};

use flm_agent::AgentConfig;
use tokio::sync::{broadcast, mpsc};

use crate::{
    attachments::DEFAULT_MAX_ATTACHMENT_BYTES,
    encryption::{EncryptionCipher, KeyProvider, StorageKey},
    error::ChatError,
    events::ChatEvent,
    redb_store::RedbTrajectoryStore,
    run::RunId,
    store::{ConversationStore, FileConversationStore},
    types::{
        DEFAULT_SNAPSHOT_INTERVAL_TURNS, DIR_CONVERSATIONS, MessageId, PresetId, StatsFrame, TurnId,
    },
};

/// Default per-turn generation token cap (`16,384` tokens) providing headroom for `Coder` (`8,192`),
/// thinking/reasoning tokens, and large `<tool_call>` payloads without truncating at `4,096`.
pub const DEFAULT_MAX_TURN_TOKENS: u32 = 16_384;

/// Configuration options for the chat application runtime.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct ChatConfig {
    /// Directory root for conversation logs, indexes, and snapshots.
    pub store_dir: PathBuf,
    /// Active workspace root directory (`L85.C.3`).
    #[serde(default)]
    pub workdir: PathBuf,
    /// Optional directory root for model catalogue discovery.
    pub models_dir: Option<PathBuf>,
    /// Optional limit on total conversations stored.
    pub max_conversations: Option<usize>,
    /// Interval in turns between periodic snapshot checkpoints.
    pub snapshot_interval_turns: usize,
    /// Default preset identifier to initialize new conversations with.
    pub default_preset: PresetId,
    /// Per-turn token ceiling limit.
    pub max_turn_tokens: Option<u32>,
    /// Maximum allowable attachment size in bytes.
    pub max_attachment_bytes: usize,
    /// Whether to generate conversation titles asynchronously in the background.
    pub auto_title: bool,
    /// Security, filesystem, shell, and sandbox configuration.
    #[serde(default)]
    pub agent_config: AgentConfig,
    /// Optional explicit storage key for at-rest encryption.
    #[serde(skip)]
    pub encryption_key: Option<StorageKey>,
    /// Optional keystore key provider hook for at-rest encryption.
    #[serde(skip)]
    pub key_provider: Option<Arc<dyn KeyProvider>>,
    /// Optional pre-configured config service (e.g. for testing with `MemoryConfigStore`).
    #[serde(skip)]
    pub config_service: Option<Arc<crate::config_service::ConfigService>>,
    /// Retention period in days for conversation history.
    pub retention_days: Option<u32>,
    /// Explicit programmatic/CLI override for `[model_tiers].orchestrator_subagent_mode`
    /// that always takes precedence over `agent.toml` (including when set to `Disabled` or `Auto`).
    #[serde(default)]
    pub orchestrator_mode_override: Option<flm_config::OrchestratorSubagentMode>,
    /// Hermetic CI bare mode (`--bare`): disables workspace hooks, MCP servers, plugins, and `CLAUDE.md` discovery.
    #[serde(default)]
    pub bare_mode: bool,
    /// Optional explicit JSON Schema constraining model structured output (`--json-schema`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_json_schema: Option<String>,
    /// Optional spend cap in USD for headless cloud runs (`--max-budget-usd`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_budget_usd: Option<f64>,
}

impl fmt::Debug for ChatConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChatConfig")
            .field("store_dir", &self.store_dir)
            .field("workdir", &self.workdir)
            .field("models_dir", &self.models_dir)
            .field("max_conversations", &self.max_conversations)
            .field("snapshot_interval_turns", &self.snapshot_interval_turns)
            .field("default_preset", &self.default_preset)
            .field("max_turn_tokens", &self.max_turn_tokens)
            .field("max_attachment_bytes", &self.max_attachment_bytes)
            .field("auto_title", &self.auto_title)
            .field("agent_config", &self.agent_config)
            .field("retention_days", &self.retention_days)
            .field(
                "orchestrator_mode_override",
                &self.orchestrator_mode_override,
            )
            .field("bare_mode", &self.bare_mode)
            .field("response_json_schema", &self.response_json_schema)
            .field("max_budget_usd", &self.max_budget_usd)
            .field(
                "encryption_key",
                &self.encryption_key.as_ref().map(|_key| "[REDACTED]"),
            )
            .field(
                "key_provider",
                &self.key_provider.as_ref().map(|_provider| "[REDACTED]"),
            )
            .field(
                "config_service",
                &self.config_service.as_ref().map(|_svc| "[ConfigService]"),
            )
            .finish()
    }
}

impl ChatConfig {
    /// Creates a chat configuration for a specific storage path.
    #[must_use]
    pub fn new(store_dir: impl Into<PathBuf>) -> Self {
        let dir = store_dir.into();
        let workdir = dir.join(flm_agent::FALLBACK_WORKSPACE_DIR_NAME);
        Self {
            store_dir: dir.clone(),
            workdir,
            models_dir: Some(dir.join(crate::catalogue::DIR_MODELS)),
            max_conversations: None,
            snapshot_interval_turns: DEFAULT_SNAPSHOT_INTERVAL_TURNS,
            default_preset: PresetId::assistant(),
            max_turn_tokens: Some(DEFAULT_MAX_TURN_TOKENS),
            max_attachment_bytes: DEFAULT_MAX_ATTACHMENT_BYTES,
            auto_title: true,
            agent_config: AgentConfig::default(),
            encryption_key: None,
            key_provider: None,
            config_service: None,
            retention_days: None,
            orchestrator_mode_override: None,
            bare_mode: false,
            response_json_schema: None,
            max_budget_usd: None,
        }
    }

    /// Enables or disables hermetic `--bare` mode on this [`ChatConfig`].
    #[must_use]
    pub const fn with_bare_mode(mut self, bare: bool) -> Self {
        self.bare_mode = bare;
        self
    }

    /// Sets an explicit JSON Schema constraint (`--json-schema`) for structured model output.
    #[must_use]
    pub fn with_response_json_schema(mut self, schema: Option<String>) -> Self {
        self.response_json_schema = schema;
        self
    }

    /// Sets an optional spend cap in USD (`--max-budget-usd`) for cloud runs.
    #[must_use]
    pub const fn with_max_budget_usd(mut self, budget: Option<f64>) -> Self {
        self.max_budget_usd = budget;
        self
    }

    /// Sets an explicit caller/CLI override for `[model_tiers].orchestrator_subagent_mode`
    /// that takes strict precedence over `agent.toml` (`None` defers to `agent.toml`).
    #[must_use]
    pub const fn with_orchestrator_mode_override(
        mut self,
        mode: Option<flm_config::OrchestratorSubagentMode>,
    ) -> Self {
        self.orchestrator_mode_override = mode;
        self
    }

    /// Sets custom agent security and execution configuration.
    #[must_use]
    pub fn with_agent_config(mut self, agent_config: AgentConfig) -> Self {
        if !agent_config.sandbox.app_local_root.is_empty() {
            self.workdir = flm_agent::config::expand_tilde(std::path::Path::new(
                &agent_config.sandbox.app_local_root,
            ));
        }
        self.agent_config = agent_config;
        self
    }

    /// Sets the active workspace root directory (`workdir`).
    #[must_use]
    pub fn with_workdir(mut self, workdir: impl Into<PathBuf>) -> Self {
        let wd = workdir.into();
        self.agent_config.sandbox.app_local_root = wd.to_string_lossy().into_owned();
        self.workdir = wd;
        self
    }

    /// Sets the model catalogue discovery directory (`models_dir`).
    #[must_use]
    pub fn with_models_dir(mut self, models_dir: impl Into<PathBuf>) -> Self {
        self.models_dir = Some(models_dir.into());
        self
    }

    /// Sets an explicit storage encryption key.
    #[must_use]
    pub const fn with_encryption(mut self, key: StorageKey) -> Self {
        self.encryption_key = Some(key);
        self
    }

    /// Sets a keystore key provider hook.
    #[must_use]
    pub fn with_key_provider(mut self, provider: Arc<dyn KeyProvider>) -> Self {
        self.key_provider = Some(provider);
        self
    }

    /// Attaches an explicit [`crate::config_service::ConfigService`].
    #[must_use]
    pub fn with_config_service(
        mut self,
        config_service: Arc<crate::config_service::ConfigService>,
    ) -> Self {
        self.config_service = Some(config_service);
        self
    }

    /// Sets conversation retention period in days.
    #[must_use]
    pub const fn with_retention_days(mut self, days: u32) -> Self {
        self.retention_days = Some(days);
        self
    }

    /// Resolves the canonical conversation retention period in days (`[session].retention_days` primary `SSoT`).
    #[must_use]
    pub const fn effective_retention_days(&self) -> u32 {
        match self.retention_days {
            Some(days) => days,
            None => self.agent_config.effective_retention_days(),
        }
    }

    /// Hydrates `self.agent_config`, `self.workdir`, and `self.retention_days` from the resolved
    /// [`flm_config::ConfigOverviewSnapshot`] (`L147.A.1`), while preserving any explicit programmatic overrides.
    pub fn hydrate_from_snapshot(
        &mut self,
        snap: &flm_config::ConfigOverviewSnapshot,
        caller_app_local_root: &str,
    ) {
        let def = flm_config::FlmConfig::default();
        let src = &snap.config;
        self.hydrate_security_and_tools(src, &def, caller_app_local_root);

        let dst = &mut self.agent_config;
        if src.schema_version != def.schema_version {
            dst.schema_version = src.schema_version;
        }
        Self::merge_section(&mut dst.execution, &src.execution, &def.execution);
        Self::merge_section(&mut dst.backends, &src.backends, &def.backends);
        Self::merge_section(&mut dst.routing, &src.routing, &def.routing);
        Self::merge_section(&mut dst.scheduling, &src.scheduling, &def.scheduling);
        Self::merge_section(&mut dst.filesystem, &src.filesystem, &def.filesystem);
        Self::merge_section(&mut dst.network, &src.network, &def.network);
        Self::merge_section(&mut dst.storage, &src.storage, &def.storage);
        Self::merge_section(&mut dst.server, &src.server, &def.server);
        Self::merge_section(&mut dst.voice, &src.voice, &def.voice);
        Self::merge_section(&mut dst.agent, &src.agent, &def.agent);
        Self::merge_section(&mut dst.sampling, &src.sampling, &def.sampling);
        Self::merge_section(&mut dst.memory, &src.memory, &def.memory);
        Self::merge_section(&mut dst.hub, &src.hub, &def.hub);
        Self::merge_section(&mut dst.keybindings, &src.keybindings, &def.keybindings);
        Self::merge_section(
            &mut dst.notifications,
            &src.notifications,
            &def.notifications,
        );
        Self::merge_section(&mut dst.engine, &src.engine, &def.engine);
        Self::merge_section(&mut dst.model_tiers, &src.model_tiers, &def.model_tiers);
        Self::merge_section(&mut dst.agents, &src.agents, &def.agents);
        Self::merge_section(&mut dst.lsp, &src.lsp, &def.lsp);
        Self::merge_section(&mut dst.formatters, &src.formatters, &def.formatters);
        Self::merge_section(&mut dst.heartbeat, &src.heartbeat, &def.heartbeat);
        Self::merge_section(&mut dst.channels, &src.channels, &def.channels);
        Self::merge_section(&mut dst.web_sandbox, &src.web_sandbox, &def.web_sandbox);
        Self::merge_section(&mut dst.placement, &src.placement, &def.placement);
        Self::merge_section(&mut dst.ext, &src.ext, &def.ext);
        if self.bare_mode {
            dst.hooks.clear();
            dst.instructions.clear();
            dst.mcp.servers.clear();
        } else {
            if !src.hooks.is_empty() && dst.hooks.is_empty() {
                dst.hooks.clone_from(&src.hooks);
            }
            if !src.instructions.is_empty() && dst.instructions.is_empty() {
                dst.instructions.clone_from(&src.instructions);
            }
            if !src.webhooks.is_empty() && dst.webhooks.is_empty() {
                dst.webhooks.clone_from(&src.webhooks);
            }
        }

        let caller_session_retention = dst.session.retention_days;
        Self::merge_section(&mut dst.session, &src.session, &def.session);
        let resolved_retention_days =
            if caller_session_retention == flm_config::DEFAULT_RETENTION_DAYS {
                src.effective_retention_days_from_items(&snap.provenance)
            } else {
                caller_session_retention
            };
        dst.session.retention_days = resolved_retention_days;
        if self.retention_days.is_none() {
            self.retention_days = Some(resolved_retention_days);
        }
        self.agent_config.reconcile_policy_and_permissions();
    }

    fn merge_section<T: PartialEq + Clone>(dst: &mut T, src: &T, def: &T) {
        if src != def || dst == def {
            *dst = src.clone();
        }
    }

    fn hydrate_security_and_tools(
        &mut self,
        src: &flm_config::FlmConfig,
        def: &flm_config::FlmConfig,
        caller_app_local_root: &str,
    ) {
        self.hydrate_shell_and_sandbox(src, def, caller_app_local_root);
        self.hydrate_mcp_and_permissions(src, def);
    }

    fn hydrate_shell_and_sandbox(
        &mut self,
        src: &flm_config::FlmConfig,
        def: &flm_config::FlmConfig,
        caller_app_local_root: &str,
    ) {
        let dst = &mut self.agent_config;
        if !src.shell.enabled_on_desktop {
            dst.shell.enabled_on_desktop = false;
        }
        if src.shell.enabled_on_mobile {
            dst.shell.enabled_on_mobile = true;
        }
        if src.shell.termux_bridge_enabled != def.shell.termux_bridge_enabled {
            dst.shell.termux_bridge_enabled = src.shell.termux_bridge_enabled;
        }
        if src.shell.default_engine.is_some() {
            dst.shell
                .default_engine
                .clone_from(&src.shell.default_engine);
        }
        if src.shell.use_internal_shell != def.shell.use_internal_shell {
            dst.shell.use_internal_shell = src.shell.use_internal_shell;
        }
        if src.shell.full_shell {
            dst.shell.full_shell = true;
        }
        if src.shell.shell_program.is_some() {
            dst.shell.shell_program.clone_from(&src.shell.shell_program);
        }
        for pat in &src.shell.command_patterns {
            if !dst.shell.command_patterns.contains(pat) {
                dst.shell.command_patterns.push(pat.clone());
            }
        }
        for pat in &src.shell.deny_patterns {
            if !dst.shell.deny_patterns.contains(pat) {
                dst.shell.deny_patterns.push(pat.clone());
            }
        }
        if src.sandbox.allow_app_local_writes_in_standard
            != def.sandbox.allow_app_local_writes_in_standard
        {
            dst.sandbox.allow_app_local_writes_in_standard =
                src.sandbox.allow_app_local_writes_in_standard;
        }
        if src.sandbox.strict_ram_only_in_anonymous != def.sandbox.strict_ram_only_in_anonymous {
            dst.sandbox.strict_ram_only_in_anonymous = src.sandbox.strict_ram_only_in_anonymous;
        }
        for origin in &src.sandbox.allowed_origins {
            if !dst.sandbox.allowed_origins.contains(origin) {
                dst.sandbox.allowed_origins.push(origin.clone());
            }
        }
        if src.sandbox.app_local_root != def.sandbox.app_local_root
            && (caller_app_local_root.is_empty()
                || caller_app_local_root == def.sandbox.app_local_root)
        {
            self.workdir =
                flm_agent::config::expand_tilde(std::path::Path::new(&src.sandbox.app_local_root));
            dst.sandbox
                .app_local_root
                .clone_from(&src.sandbox.app_local_root);
        }
    }

    fn hydrate_mcp_and_permissions(
        &mut self,
        src: &flm_config::FlmConfig,
        def: &flm_config::FlmConfig,
    ) {
        let dst = &mut self.agent_config;
        if !src.mcp.enabled {
            dst.mcp.enabled = false;
        }
        for (srv_id, srv_cfg) in &src.mcp.servers {
            dst.mcp
                .servers
                .entry(srv_id.clone())
                .or_insert_with(|| srv_cfg.clone());
        }
        Self::merge_section(&mut dst.tools, &src.tools, &def.tools);
        if src.policy != def.policy || dst.policy == def.policy {
            let caller_overrides = dst.policy.tool_overrides.clone();
            dst.policy = src.policy.clone();
            for (k, v) in caller_overrides {
                dst.policy
                    .tool_overrides
                    .entry(k)
                    .and_modify(|existing| *existing = (*existing).max(v))
                    .or_insert(v);
            }
        }
        if src.permissions != def.permissions || dst.permissions == def.permissions {
            let caller_perms = dst.permissions.tools.clone();
            dst.permissions = src.permissions.clone();
            for (tool_key, rules) in caller_perms {
                let entry = dst.permissions.tools.entry(tool_key).or_default();
                for (pat, rule_dec) in rules.rules {
                    entry
                        .rules
                        .entry(pat)
                        .and_modify(|existing| {
                            let merged = existing.to_decision().max(rule_dec.to_decision());
                            *existing = match merged {
                                flm_config::Decision::Approve => {
                                    flm_config::PermissionRuleDecision::Allow
                                }
                                flm_config::Decision::AskUser => {
                                    flm_config::PermissionRuleDecision::Ask
                                }
                                flm_config::Decision::Deny => {
                                    flm_config::PermissionRuleDecision::Deny
                                }
                            };
                        })
                        .or_insert(rule_dec);
                }
            }
        }
    }
}

/// Telemetry subscription handle for live stats streaming.
#[derive(Debug, Clone)]
pub struct StatsHandle {
    pub(crate) tx: broadcast::Sender<StatsFrame>,
}

impl StatsHandle {
    /// Subscribes to real-time stats frames.
    #[must_use]
    pub fn subscribe(&self) -> broadcast::Receiver<StatsFrame> {
        self.tx.subscribe()
    }

    /// Broadcasts a stats frame to active subscribers.
    pub fn emit(&self, frame: StatsFrame) {
        if let Err(e) = self.tx.send(frame) {
            tracing::trace!("no active stats subscribers: {e}");
        }
    }
}

/// Bounded asynchronous event stream yielding [`ChatEvent`]s for an active turn.
#[derive(Debug)]
pub struct TurnStream {
    rx: mpsc::Receiver<ChatEvent>,
}

impl TurnStream {
    /// Creates a new `TurnStream` from an mpsc receiver.
    #[must_use]
    pub const fn new(rx: mpsc::Receiver<ChatEvent>) -> Self {
        Self { rx }
    }

    /// Returns the number of events currently queued in the stream channel.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rx.len()
    }

    /// Returns `true` if the event stream channel has no queued events.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rx.is_empty()
    }

    /// Awaits the next event in the generation stream.
    pub async fn next(&mut self) -> Option<ChatEvent> {
        self.rx.recv().await
    }
}

/// Suffix appended to the legacy `conversations/` directory once its content has been imported.
pub const LEGACY_CONVERSATIONS_ARCHIVE_SUFFIX: &str = ".migrated";

/// Opens the native [`RedbTrajectoryStore`], migrates any legacy JSON conversations, and runs
/// cold-start system recovery (`L72.D.2`).
///
/// # Errors
/// Returns [`ChatError`] if storage opening, migration, or cold-start recovery fails.
pub async fn open_native_redb_store(
    cfg: &ChatConfig,
    cipher: Option<Arc<EncryptionCipher>>,
) -> Result<(Arc<dyn ConversationStore>, RedbTrajectoryStore), ChatError> {
    let store = RedbTrajectoryStore::open_with(
        cfg.store_dir.clone(),
        cipher.clone(),
        DEFAULT_MAX_ATTACHMENT_BYTES,
    )
    .await?;
    let legacy_dir = cfg.store_dir.join(DIR_CONVERSATIONS);
    if tokio::fs::try_exists(&legacy_dir).await? {
        let legacy = match cipher {
            Some(c) => FileConversationStore::new_encrypted(cfg.store_dir.clone(), c),
            None => FileConversationStore::new(cfg.store_dir.clone()),
        };
        let imported = store.import_from(&legacy).await?;
        let mut archived = legacy_dir.clone().into_os_string();
        archived.push(LEGACY_CONVERSATIONS_ARCHIVE_SUFFIX);
        tokio::fs::rename(&legacy_dir, &archived).await?;
        tracing::info!(
            imported,
            archived = %std::path::Path::new(&archived).display(),
            "migrated legacy JSON conversations into trajectories.redb"
        );
    }
    let store_arc: Arc<dyn ConversationStore> = Arc::new(store.clone());
    Ok((store_arc, store))
}

/// Opens the native store of record, imports the legacy JSON layout exactly once, and runs
/// cold-start recovery (`L72.D.2`).
///
/// The legacy directory is renamed to `conversations.migrated` after a successful import so the
/// data stays available for manual inspection but is never imported twice.
///
/// # Errors
/// Returns [`ChatError`] if storage opening, migration, or filesystem operations fail.
pub async fn open_native_store(
    cfg: &ChatConfig,
    cipher: Option<Arc<EncryptionCipher>>,
) -> Result<Arc<dyn ConversationStore>, ChatError> {
    let (store_arc, _redb_store) = open_native_redb_store(cfg, cipher).await?;
    Ok(store_arc)
}

/// Resolves the storage encryption cipher from configuration or key provider hook.
///
/// # Errors
/// Returns [`ChatError`] if key provider lookup fails.
pub fn resolve_store_cipher(cfg: &ChatConfig) -> Result<Option<Arc<EncryptionCipher>>, ChatError> {
    if let Some(key) = &cfg.encryption_key {
        Ok(Some(Arc::new(EncryptionCipher::new(key.clone()))))
    } else if let Some(provider) = &cfg.key_provider {
        let key = provider.get_key()?;
        Ok(Some(Arc::new(EncryptionCipher::new(key))))
    } else if let Some(svc) = &cfg.config_service {
        let snapshot = svc.snapshot().map_err(|err| ChatError::InvalidKey {
            details: format!("failed to read config snapshot: {err}"),
        })?;
        if snapshot.config.storage.encrypted {
            Err(ChatError::InvalidKey {
                details: "storage.encrypted is enabled in configuration but no encryption key or key provider was configured".to_owned(),
            })
        } else {
            Ok(None)
        }
    } else {
        Ok(None)
    }
}

impl crate::app::ChatApp {
    /// Returns the active workspace root directory for this chat application.
    #[must_use]
    pub fn workdir(&self) -> PathBuf {
        let fallback_wd = self
            .inner
            .config
            .store_dir
            .join(flm_agent::FALLBACK_WORKSPACE_DIR_NAME);
        if self.inner.config.workdir != fallback_wd
            && !self.inner.config.workdir.as_os_str().is_empty()
        {
            self.inner.config.workdir.clone()
        } else {
            let app_local = &self.inner.config.agent_config.sandbox.app_local_root;
            if app_local.is_empty() {
                fallback_wd
            } else {
                flm_agent::config::expand_tilde(std::path::Path::new(app_local))
            }
        }
    }
}

pub use crate::app_recovery::*;

impl crate::app::ChatApp {
    /// Regenerates an assistant message from its parent user prompt, returning the full turn metadata.
    ///
    /// # Errors
    /// Returns [`ChatError`] if target model is not ready or branching fails.
    pub async fn regenerate_turn(
        &self,
        conv: crate::types::ConversationId,
        msg: MessageId,
    ) -> Result<RegeneratedTurn, ChatError> {
        self.prepare_conversation_for_rollback(&conv, false).await;
        crate::commands::rewind::with_conversation_redo_stack(
            &conv,
            crate::slash_commands::RedoStack::clear_redo,
        );
        let mut tree = self.get_conversation(&conv).await?;
        let requested_model = self.resolve_target_model(&tree.preset).await;
        let target_model = if let Some(eval) = self.evaluate_turn_device_policy(&requested_model) {
            eval.routing.selected_model
        } else {
            requested_model
        };
        self.validate_model_ready(&target_model).await?;

        let is_fg = {
            let fg_guard = self.inner.foreground_conversation.read().await;
            fg_guard.as_ref() == Some(&conv)
        };
        let priority = if is_fg {
            crate::run::RunPriority::Interactive
        } else {
            crate::run::RunPriority::Background
        };

        let new_asst_id = tree.regenerate_assistant_message(&msg, Some(target_model.clone()))?;
        let branch = tree.active_branch();
        let mode = self.inner.effective_session_mode(&conv);
        let model_ref = self.inner.model_ref_for_target(&target_model);

        let spec = crate::run::RunSpec {
            conversation: conv,
            branch,
            model: model_ref,
            priority,
            mode,
            parent: None,
            enable_thinking_override: None,
        };

        let started = self
            .start_turn_for_run(spec, tree, new_asst_id.clone())
            .await?;
        Ok(RegeneratedTurn {
            turn_id: started.turn_id,
            run_id: started.run_id,
            asst_msg_id: new_asst_id,
            stream: started.stream,
        })
    }

    /// Regenerates an assistant message from its parent user prompt, validating model readiness.
    ///
    /// # Errors
    /// Returns [`ChatError`] if target model is not ready or branching fails.
    pub async fn regenerate(
        &self,
        conv: crate::types::ConversationId,
        msg: MessageId,
    ) -> Result<TurnStream, ChatError> {
        let regenerated = self.regenerate_turn(conv, msg).await?;
        Ok(regenerated.stream)
    }

    /// Edits a previous user message and starts a fresh generation turn, validating model readiness.
    ///
    /// # Errors
    /// Returns [`ChatError`] if target model is not ready or editing fails.
    pub async fn edit_and_branch(
        &self,
        conv: crate::types::ConversationId,
        msg: MessageId,
        text: String,
    ) -> Result<TurnStream, ChatError> {
        self.prepare_conversation_for_rollback(&conv, false).await;
        crate::commands::rewind::with_conversation_redo_stack(
            &conv,
            crate::slash_commands::RedoStack::clear_redo,
        );
        let mut tree = self.get_conversation(&conv).await?;
        let target_model = self.resolve_target_model(&tree.preset).await;
        self.validate_model_ready(&target_model).await?;
        self.sync_workspace_to_node(&tree, &msg).await?;

        let (new_user_id, new_asst_id) = tree.branch_user_message(&msg, text)?;
        debug_assert_ne!(new_user_id.as_str(), "");
        if let Some(asst_node) = tree.nodes.get_mut(&new_asst_id) {
            asst_node.message.meta.model = Some(target_model.clone());
        }

        let is_fg = {
            let fg_guard = self.inner.foreground_conversation.read().await;
            fg_guard.as_ref() == Some(&conv)
        };
        let priority = if is_fg {
            crate::run::RunPriority::Interactive
        } else {
            crate::run::RunPriority::Background
        };
        let branch = tree.active_branch();
        let mode = self.inner.effective_session_mode(&conv);
        let model_ref = self.inner.model_ref_for_target(&target_model);

        let spec = crate::run::RunSpec {
            conversation: conv,
            branch,
            model: model_ref,
            priority,
            mode,
            parent: None,
            enable_thinking_override: None,
        };

        let started = self.start_turn_for_run(spec, tree, new_asst_id).await?;
        Ok(started.stream)
    }

    /// Forks an ongoing conversation from an optional message ID and title (`L158.B.1`).
    ///
    /// Copies DAG ancestors up to `from_message_id`, links bidirectional provenance,
    /// synchronizes shared KV prefix in `RadixKvCache`, and returns the persisted child conversation tree.
    ///
    /// # Errors
    /// Returns [`ChatError`] if the source conversation or target message is not found,
    /// or if saving the forked conversation fails.
    pub async fn fork_conversation(
        &self,
        conv: &crate::types::ConversationId,
        from_message_id: Option<MessageId>,
        title: Option<String>,
    ) -> Result<crate::turn::tree::ConversationTree, ChatError> {
        let mut parent_tree = self.get_conversation(conv).await?;
        let new_conv_id = crate::types::ConversationId::new(uuid::Uuid::new_v4().to_string());
        let target_msg_id = from_message_id
            .clone()
            .or_else(|| parent_tree.cursor.clone());
        let messages = collect_ancestor_messages(&parent_tree, target_msg_id.as_ref());
        let (forked_kv, shared_tokens, reprefilled_tokens) =
            self.fork_conversation_radix_kv(conv, &messages);
        tracing::debug!(
            parent_conv = %conv,
            new_conv_id = %new_conv_id,
            shared_tokens,
            reprefilled_tokens,
            "forked conversation radix kv cache"
        );

        let parent_sid = flm_agent::SessionId::new(conv.as_str());
        let child_sid = flm_agent::SessionId::new(new_conv_id.as_str());
        let backend_fork_shared = self
            .inner
            .backend
            .fork_session_prefix(&parent_sid, &child_sid);
        tracing::debug!(
            parent_conv = %conv,
            child_conv = %new_conv_id,
            backend_fork_shared,
            "fork_conversation: backend session prefix link established"
        );

        {
            let mut guard = match self.inner.execution_context.radix_kv_caches.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.insert(new_conv_id.as_str().to_owned(), forked_kv);
        }

        let mut forked_tree = parent_tree.fork_conversation_from_message(
            new_conv_id.clone(),
            from_message_id.clone(),
            title,
            Some(shared_tokens),
        )?;
        let kda_state_clones = forked_tree.estimate_kda_state_clones_for_model(
            Some(self.inner.backend.model_id()),
            shared_tokens,
        );
        let cow_metrics = crate::turn::tree::ForkCowMetrics {
            shared_prefix_tokens: shared_tokens,
            mla_page_deep_copies: 0,
            kda_state_clones,
        };
        forked_tree.fork_cow_metrics = Some(cow_metrics);

        // Record child reference on parent tree and persist parent for bidirectional provenance (`L158.B.1`)
        parent_tree.record_forked_child(&new_conv_id, from_message_id);
        self.save_conversation(conv, parent_tree).await?;

        let forked_redo_stack =
            crate::commands::rewind::with_conversation_redo_stack(conv, |stack| {
                stack.clone_for_forked_nodes(&forked_tree.nodes)
            });
        crate::commands::rewind::with_conversation_redo_stack(&new_conv_id, |stack| {
            *stack = forked_redo_stack;
        });
        {
            let mut queues = self.inner.queues.lock().await;
            queues.insert(
                new_conv_id.clone(),
                crate::queue::TurnQueueController::new(new_conv_id.clone()),
            );
        }

        self.fork_vcs_branch_for_conversation(
            conv,
            &new_conv_id,
            &forked_tree,
            target_msg_id.as_ref(),
        )
        .await;

        self.save_conversation(&new_conv_id, forked_tree.clone())
            .await?;
        self.inner.sync_tree_to_mailbox_hub(&forked_tree);
        crate::app_queue::spawn_idle_inbox_wakeup_watcher(Arc::clone(&self.inner), new_conv_id);
        Ok(forked_tree)
    }

    async fn fork_vcs_branch_for_conversation(
        &self,
        conv: &crate::types::ConversationId,
        new_conv_id: &crate::types::ConversationId,
        forked_tree: &crate::turn::tree::ConversationTree,
        target_msg_id: Option<&MessageId>,
    ) {
        let mut vcs_guard = self.inner.workspace_vcs.write().await;
        if let Some(engine) = vcs_guard.as_mut() {
            let base_commit = target_msg_id
                .and_then(|mid| Self::find_ancestor_commit_id(forked_tree, mid))
                .map_or_else(|| engine.jj_commit_id().clone(), flm_vcs::CommitId);
            let branch_name = new_conv_id.as_str();
            let desc = format!("fork conversation {new_conv_id} from {conv}");
            match engine.create_branch_from(&base_commit, &desc) {
                Ok(lineage) => {
                    if let Err(err) = engine.set_branch_head(branch_name, &lineage.jj_commit_id) {
                        tracing::debug!(error = %err, "failed to set branch head on fork");
                    }
                    if let Err(err) = engine
                        .set_branch_head(&format!("fork/{branch_name}"), &lineage.jj_commit_id)
                    {
                        tracing::debug!(error = %err, "failed to set fork alias branch head on fork");
                    }
                }
                Err(branch_err) => {
                    tracing::debug!(error = %branch_err, "create_branch_from failed on fork; falling back to base_commit");
                    if let Err(err) = engine.set_branch_head(branch_name, &base_commit) {
                        tracing::debug!(error = %err, "failed to set base branch head on fork");
                    }
                    if let Err(err) =
                        engine.set_branch_head(&format!("fork/{branch_name}"), &base_commit)
                    {
                        tracing::debug!(error = %err, "failed to set base fork alias branch head on fork");
                    }
                }
            }
        }
    }
}

fn collect_ancestor_messages(
    tree: &crate::turn::tree::ConversationTree,
    target_msg_id: Option<&MessageId>,
) -> Vec<flm_agent::Message> {
    let mut ancestors = Vec::new();
    if let Some(mut cur) = target_msg_id.cloned() {
        while let Some(node) = tree.nodes.get(&cur) {
            ancestors.push(node);
            if let Some(ref parent) = node.message.meta.parent {
                cur.clone_from(parent);
            } else {
                break;
            }
        }
        ancestors.reverse();
    }
    ancestors.into_iter().map(|n| n.message.clone()).collect()
}

/// Output of regenerating an assistant turn.
#[derive(Debug)]
pub struct RegeneratedTurn {
    /// Turn identifier.
    pub turn_id: TurnId,
    /// Associated run identifier.
    pub run_id: RunId,
    /// Newly created assistant message identifier.
    pub asst_msg_id: MessageId,
    /// Active turn event stream.
    pub stream: TurnStream,
}

/// Output of starting an assistant turn.
#[derive(Debug)]
pub struct StartedTurn {
    /// Turn identifier.
    pub turn_id: TurnId,
    /// Associated run identifier.
    pub run_id: RunId,
    /// Active turn event stream.
    pub stream: TurnStream,
}
