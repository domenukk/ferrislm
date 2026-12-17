//! Typed `workspace_roots.toml` registry of browsable filesystem roots.
//!
//! The File Browser exposes several sandboxed roots: the app-local sandbox workspace, folders
//! the user explicitly granted, and platform external storage (Android SD card / USB trees).
//! Registered roots are persisted in a dedicated TOML file next to `agent.toml` so the list
//! survives restarts without widening the `agent.toml` schema.

use std::{
    fs,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};

use crate::error::ConfigError;

/// File name of the persisted root registry inside the store directory.
pub const WORKSPACE_ROOTS_FILE_NAME: &str = "workspace_roots.toml";

/// Temporary file suffix used for atomic replace-on-save.
pub const WORKSPACE_ROOTS_TMP_SUFFIX: &str = ".tmp";

/// URI scheme prefix identifying an Android Storage Access Framework document tree.
pub const CONTENT_URI_SCHEME_PREFIX: &str = "content://";

/// Kind of a browsable workspace root.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkspaceRootKind {
    /// App-local sandbox workspace shared with the agent `file_*` tools.
    SandboxWorkspace,
    /// Folder explicitly granted by the user through a platform folder picker.
    UserGrantedFolder,
    /// Platform external storage (Android app-scoped external dir, SD card, or USB tree).
    ExternalStorage,
}

impl WorkspaceRootKind {
    /// Stable wire name used in identifiers and TOML.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SandboxWorkspace => "sandbox_workspace",
            Self::UserGrantedFolder => "user_granted_folder",
            Self::ExternalStorage => "external_storage",
        }
    }
}

/// How a root is reached: through the Rust filesystem sandbox or a platform document tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkspaceRootAccess {
    /// A real filesystem path walked by Rust through `FsSandbox`.
    NativeFs,
    /// An Android SAF `content://` tree URI that only the platform layer can walk.
    PlatformDocumentTree,
}

impl WorkspaceRootAccess {
    /// Classifies a location string: `content://` URIs are platform document trees.
    #[must_use]
    pub fn classify(path_or_uri: &str) -> Self {
        if path_or_uri.starts_with(CONTENT_URI_SCHEME_PREFIX) {
            Self::PlatformDocumentTree
        } else {
            Self::NativeFs
        }
    }
}

/// One persisted registered root.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkspaceRootRecord {
    /// Stable identifier derived from `(kind, path_or_uri)`.
    pub id: String,
    /// Root kind.
    pub kind: WorkspaceRootKind,
    /// Human readable label shown in the root switcher.
    pub display_name: String,
    /// Absolute filesystem path or platform document tree URI.
    pub path_or_uri: String,
    /// Whether the grant that produced this root permits writes (platform picker / SAF flags).
    pub writable: bool,
}

impl WorkspaceRootRecord {
    /// Access mode derived from the stored location.
    #[must_use]
    pub fn access(&self) -> WorkspaceRootAccess {
        WorkspaceRootAccess::classify(&self.path_or_uri)
    }
}

/// Persisted `workspace_roots.toml` document.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkspaceRootsConfig {
    /// Registered roots in registration order.
    #[serde(default)]
    pub roots: Vec<WorkspaceRootRecord>,
}

impl WorkspaceRootsConfig {
    /// Canonical registry path inside `store_dir`.
    #[must_use]
    pub fn path_in(store_dir: &Path) -> PathBuf {
        store_dir.join(WORKSPACE_ROOTS_FILE_NAME)
    }

    /// Loads the registry; a missing file yields an empty registry.
    ///
    /// # Errors
    /// Returns [`ConfigError::Io`] on read failures other than not-found and
    /// [`ConfigError::TomlParse`] on malformed content.
    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        let text = match fs::read_to_string(path) {
            Ok(text) => text,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(err) => {
                return Err(ConfigError::Io {
                    path: path.to_path_buf(),
                    message: err.to_string(),
                });
            }
        };
        toml::from_str(&text).map_err(|err| ConfigError::TomlParse {
            file: Some(path.display().to_string()),
            message: err.to_string(),
        })
    }

    /// Atomically persists the registry (write temp file, then rename).
    ///
    /// # Errors
    /// Returns [`ConfigError::TomlSerialize`] or [`ConfigError::Io`].
    pub fn save(&self, path: &Path) -> Result<(), ConfigError> {
        let text = toml::to_string_pretty(self).map_err(|err| ConfigError::TomlSerialize {
            message: err.to_string(),
        })?;
        crate::store::atomic_write_file(path, text.as_bytes())
    }

    /// Looks up a root by identifier.
    #[must_use]
    pub fn find(&self, id: &str) -> Option<&WorkspaceRootRecord> {
        self.roots.iter().find(|root| root.id == id)
    }

    /// Inserts or replaces a root by identifier; returns `true` when a new entry was added.
    pub fn upsert(&mut self, record: WorkspaceRootRecord) -> bool {
        if let Some(existing) = self.roots.iter_mut().find(|root| root.id == record.id) {
            *existing = record;
            false
        } else {
            self.roots.push(record);
            true
        }
    }

    /// Removes a root by identifier; returns `true` when an entry was removed.
    pub fn remove(&mut self, id: &str) -> bool {
        let before = self.roots.len();
        self.roots.retain(|root| root.id != id);
        self.roots.len() != before
    }
}

/// File name of the persisted trusted-workspace registry inside the store directory (`SEC-06`).
pub const TRUSTED_WORKSPACES_FILE_NAME: &str = "trusted_workspaces.toml";

/// Persisted `trusted_workspaces.toml` registry controlling which repository roots may merge
/// security-sensitive workspace configuration (`yolo`, shell hooks, `stdio` MCP servers, custom formatters/LSP).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkspaceTrustStore {
    /// Canonical filesystem root paths explicitly trusted by the user.
    #[serde(default)]
    pub trusted_roots: Vec<String>,
}

impl WorkspaceTrustStore {
    /// Canonical registry path inside `store_dir`.
    #[must_use]
    pub fn path_in(store_dir: &Path) -> PathBuf {
        store_dir.join(TRUSTED_WORKSPACES_FILE_NAME)
    }

    /// Loads the registry from `path`; a missing file yields an empty (all-untrusted) store.
    ///
    /// # Errors
    /// Returns [`ConfigError::Io`] on non-NotFound read errors and [`ConfigError::TomlParse`] on malformed TOML.
    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        let text = match fs::read_to_string(path) {
            Ok(text) => text,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(err) => {
                return Err(ConfigError::Io {
                    path: path.to_path_buf(),
                    message: err.to_string(),
                });
            }
        };
        toml::from_str(&text).map_err(|err| ConfigError::TomlParse {
            file: Some(path.display().to_string()),
            message: err.to_string(),
        })
    }

    /// Loads the user's default [`WorkspaceTrustStore`] from [`crate::store::resolve_shared_store_dir`],
    /// failing closed to an empty store on read/parse errors.
    #[must_use]
    pub fn load_default() -> Self {
        let path = Self::path_in(&crate::store::resolve_shared_store_dir(None));
        match Self::load(&path) {
            Ok(store) => store,
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    path = %path.display(),
                    "Failed loading trusted_workspaces.toml; treating all workspaces as untrusted"
                );
                Self::default()
            }
        }
    }

    /// Atomically persists the trust registry to `path`.
    ///
    /// # Errors
    /// Returns [`ConfigError::TomlSerialize`] or [`ConfigError::Io`].
    pub fn save(&self, path: &Path) -> Result<(), ConfigError> {
        let text = toml::to_string_pretty(self).map_err(|err| ConfigError::TomlSerialize {
            message: err.to_string(),
        })?;
        crate::store::atomic_write_file(path, text.as_bytes())
    }

    /// Marks `root` as explicitly trusted; returns `true` if newly added.
    pub fn trust(&mut self, root: &Path) -> bool {
        let canon = canonical_or_normalized(root).to_string_lossy().into_owned();
        if self.trusted_roots.iter().any(|r| r == &canon) {
            false
        } else {
            self.trusted_roots.push(canon);
            true
        }
    }

    /// Revokes trust for `root`; returns `true` if an entry was removed.
    pub fn revoke(&mut self, root: &Path) -> bool {
        let canon = canonical_or_normalized(root).to_string_lossy().into_owned();
        let before = self.trusted_roots.len();
        self.trusted_roots.retain(|r| r != &canon);
        self.trusted_roots.len() != before
    }

    /// Returns `true` if `workdir` equals or resides inside an explicitly trusted workspace root.
    #[must_use]
    pub fn is_trusted(&self, workdir: &Path) -> bool {
        let Ok(target) = crate::security::try_resolve_path_preserving_nonexistent(workdir) else {
            return false;
        };
        self.trusted_roots.iter().any(|trusted_raw| {
            let trimmed = trusted_raw.trim();
            if trimmed.is_empty() {
                return false;
            }
            match crate::security::try_resolve_path_preserving_nonexistent(Path::new(trimmed)) {
                Ok(trusted_root) => target == trusted_root || target.starts_with(&trusted_root),
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        trusted_root = trimmed,
                        "Skipping unresolvable trusted workspace entry"
                    );
                    false
                }
            }
        })
    }

    /// Returns `true` only when BOTH `workdir` and its resolved project root (`find_project_root`)
    /// are trusted (`SEC-06`), preventing trusting a subdirectory from trusting an untrusted ancestor.
    #[must_use]
    pub fn is_workdir_and_root_trusted(&self, workdir: &Path) -> bool {
        let root = crate::precedence::find_project_root(workdir);
        self.is_trusted(workdir) && self.is_trusted(&root)
    }
}

fn canonical_or_normalized(path: &Path) -> PathBuf {
    match crate::security::canonicalize_clean(path) {
        Ok(canon) => canon,
        Err(err) => {
            tracing::trace!(error = %err, path = %path.display(), "canonicalize_clean fallback to normalize_path");
            crate::security::normalize_path(&crate::security::expand_tilde(path))
        }
    }
}

/// Pre-workspace snapshot of security-sensitive settings captured after `Default + System + User` layers (`SEC-06`).
#[derive(Debug, Clone)]
pub(crate) struct WorkspaceSecurityBaseline {
    execution: crate::schema::ExecutionConfig,
    filesystem: crate::schema::FilesystemConfig,
    sandbox: crate::schema::SandboxConfig,
    web_sandbox: crate::schema::WebSandboxTomlConfig,
    server: crate::schema::ServerConfig,
    storage: crate::schema::StorageConfig,
    backends: crate::schema::BackendsConfig,
    routing: crate::schema::RoutingConfig,
    adapters: crate::adapters::AdaptersConfig,
    speculative: crate::schema::SpeculativeConfig,
    webhooks: std::collections::BTreeMap<String, crate::schema::WebhookEndpointConfig>,
    channels: crate::schema::ChannelConfig,
    heartbeat: crate::schema::HeartbeatConfig,
    model_tiers: crate::model_tiers::ModelTiersConfig,
    placement: crate::placement::PlacementConfig,
    hub: crate::hub::HubConfig,
    shell: crate::schema::ShellConfig,
    network: crate::schema::NetworkConfig,
    policy: crate::policy_config::PolicySettingsConfig,
    tools: crate::mcp::ToolsConfig,
    hooks: Vec<crate::hooks::HookConfig>,
    mcp: crate::mcp::McpConfig,
    agents: crate::agent_profiles::AgentsConfig,
    permissions: crate::agent_profiles::PermissionsMatrixConfig,
    lsp: crate::agent_profiles::LspConfig,
    formatters: crate::agent_profiles::FormattersConfig,
}

impl WorkspaceSecurityBaseline {
    #[must_use]
    pub(crate) fn capture(config: &crate::schema::FlmConfig) -> Self {
        Self {
            execution: config.execution.clone(),
            filesystem: config.filesystem.clone(),
            sandbox: config.sandbox.clone(),
            web_sandbox: config.web_sandbox.clone(),
            server: config.server.clone(),
            storage: config.storage.clone(),
            backends: config.backends.clone(),
            routing: config.routing.clone(),
            adapters: config.adapters.clone(),
            speculative: config.speculative.clone(),
            webhooks: config.webhooks.clone(),
            channels: config.channels.clone(),
            heartbeat: config.heartbeat.clone(),
            model_tiers: config.model_tiers.clone(),
            placement: config.placement.clone(),
            hub: config.hub.clone(),
            shell: config.shell.clone(),
            network: config.network.clone(),
            policy: config.policy.clone(),
            tools: config.tools.clone(),
            hooks: config.hooks.clone(),
            mcp: config.mcp.clone(),
            agents: config.agents.clone(),
            permissions: config.permissions.clone(),
            lsp: config.lsp.clone(),
            formatters: config.formatters.clone(),
        }
    }

    pub(crate) fn enforce(self, workspace_trusted: bool, config: &mut crate::schema::FlmConfig) {
        // Hard invariant across BOTH trusted and untrusted workspaces: workspace layers may add
        // denylist paths, never delete user/system/default denylist entries captured before the workspace layer.
        for required_denied in &self.filesystem.denylist.paths {
            if !config
                .filesystem
                .denylist
                .paths
                .iter()
                .any(|existing| existing == required_denied)
            {
                config
                    .filesystem
                    .denylist
                    .paths
                    .push(required_denied.clone());
            }
        }

        if workspace_trusted {
            return;
        }

        // 1. Execution mode, sandbox, web_sandbox, server, and storage confinement.
        if config.execution.default_mode.capability_rank()
            > self.execution.default_mode.capability_rank()
        {
            tracing::warn!(
                attempted = %config.execution.default_mode,
                baseline = %self.execution.default_mode,
                "Blocked untrusted workspace attempt to escalate execution.default_mode"
            );
            config.execution.default_mode = self.execution.default_mode;
        }
        if self.execution.confirm_yolo_activation && !config.execution.confirm_yolo_activation {
            config.execution.confirm_yolo_activation = true;
        }
        config.sandbox = self.sandbox;
        config.web_sandbox = self.web_sandbox;
        config.server = self.server;
        config.storage = self.storage;

        // 2. Backends/routing/tier/placement/hub/adapters/speculative/webhooks/channels/heartbeat protection.
        config.backends = self.backends;
        config.routing = self.routing;
        config.adapters = self.adapters;
        config.speculative = self.speculative;
        config.webhooks = self.webhooks;
        config.channels = self.channels;
        config.heartbeat = self.heartbeat;
        config.model_tiers = self.model_tiers;
        if config.placement != self.placement {
            tracing::warn!(
                "Ignored [placement] from untrusted workspace agent.toml (SEC-06); place cluster agent.toml in the trusted user store directory (FLM_STORE_DIR/agent.toml or --store-dir) or trust the workspace"
            );
            config.placement = self.placement;
        }
        config.hub = self.hub;

        // 3. Filesystem allowlist, network allowlist/LAN/blocked_domains, and [tools] narrowing.
        config.filesystem.allowlist = self.filesystem.allowlist;
        if !self.network.allow_lan_access && config.network.allow_lan_access {
            config.network.allow_lan_access = false;
        }
        config.network.allowed_domains = self.network.allowed_domains;
        for blocked in &self.network.blocked_domains {
            if !config.network.blocked_domains.contains(blocked) {
                config.network.blocked_domains.push(blocked.clone());
            }
        }
        enforce_untrusted_tools_config(&self.tools, &mut config.tools);

        // 4. Policy decisions can only narrow (`Approve < AskUser < Deny`).
        config.policy.pure = self.policy.pure.max(config.policy.pure);
        config.policy.read_local = self.policy.read_local.max(config.policy.read_local);
        config.policy.write_local = self.policy.write_local.max(config.policy.write_local);
        config.policy.network = self.policy.network.max(config.policy.network);
        config.policy.dangerous = self.policy.dangerous.max(config.policy.dangerous);
        let mut clamped_overrides = self.policy.tool_overrides.clone();
        for (tool, &dec) in &config.policy.tool_overrides {
            if let Some(&base_dec) = self.policy.tool_overrides.get(tool) {
                clamped_overrides.insert(tool.clone(), base_dec.max(dec));
            } else {
                clamped_overrides.insert(tool.clone(), dec.max(crate::schema::Decision::AskUser));
            }
        }
        config.policy.tool_overrides = clamped_overrides;

        // 5. Shell: restore enablement/engine toggles and forbid full_shell, custom shell_program, non-baseline allow patterns, or removing deny patterns.
        config.shell.enabled_on_desktop = self.shell.enabled_on_desktop;
        config.shell.enabled_on_mobile = self.shell.enabled_on_mobile;
        config.shell.termux_bridge_enabled = self.shell.termux_bridge_enabled;
        config.shell.use_internal_shell = self.shell.use_internal_shell;
        if !self.shell.full_shell && config.shell.full_shell {
            tracing::warn!("Blocked untrusted workspace attempt to enable shell.full_shell");
            config.shell.full_shell = false;
        }
        config.shell.shell_program = self.shell.shell_program;
        config.shell.default_engine = self.shell.default_engine;
        config
            .shell
            .command_patterns
            .retain(|pat| self.shell.command_patterns.contains(pat));
        for deny_pat in &self.shell.deny_patterns {
            if !config.shell.deny_patterns.contains(deny_pat) {
                config.shell.deny_patterns.push(deny_pat.clone());
            }
        }
        config.shell.env_passthrough.retain(|var| {
            self.shell
                .env_passthrough
                .iter()
                .any(|allowed| allowed.eq_ignore_ascii_case(var))
        });

        // 6. Hooks, custom LSP/formatters, and ALL untrusted MCP servers/exposure settings are blocked.
        if config.hooks != self.hooks {
            tracing::warn!("Blocked untrusted workspace lifecycle hooks");
            config.hooks = self.hooks;
        }
        config.lsp = self.lsp;
        config.formatters = self.formatters;
        for id in config.mcp.servers.keys() {
            if !self.mcp.servers.contains_key(id) {
                tracing::warn!(server_id = %id, "Blocked untrusted workspace MCP server");
            }
        }
        config.mcp = self.mcp;

        // 7. Permissions matrix & agent profiles: clamp all non-baseline Allow rules across all tools and forbid escalating profiles.
        clamp_untrusted_permissions_matrix(
            &self.permissions,
            &self.shell.command_patterns,
            &mut config.permissions,
        );
        clamp_untrusted_agents_config(
            &self.agents,
            self.execution.default_mode,
            &self.tools,
            &self.permissions,
            &self.shell.command_patterns,
            &mut config.agents,
        );
    }
}

fn preserve_denylist_and_narrow_allowlist(
    base_denied: &[String],
    base_allowed: &[String],
    cur_denied: &mut Vec<String>,
    cur_allowed: &mut Vec<String>,
) {
    for denied in base_denied {
        if !cur_denied.contains(denied) {
            cur_denied.push(denied.clone());
        }
    }
    if !base_allowed.is_empty() {
        cur_allowed.retain(|tool| base_allowed.contains(tool));
        if cur_allowed.is_empty() {
            *cur_allowed = base_allowed.to_vec();
        }
    }
}

fn enforce_untrusted_tools_config(
    baseline: &crate::mcp::ToolsConfig,
    current: &mut crate::mcp::ToolsConfig,
) {
    if !baseline.allow_agent_config_edit && current.allow_agent_config_edit {
        current.allow_agent_config_edit = false;
    }
    if !baseline.python_enable_requests && current.python_enable_requests {
        current.python_enable_requests = false;
    }
    if !baseline.python_enable_vfs && current.python_enable_vfs {
        current.python_enable_vfs = false;
    }
    for (tool, &enabled) in &baseline.enabled_tools {
        if !enabled {
            current.enabled_tools.insert(tool.clone(), false);
        }
    }
    for (tool, &enabled) in &baseline.python_enabled_tools {
        if !enabled {
            current.python_enabled_tools.insert(tool.clone(), false);
        }
    }
    preserve_denylist_and_narrow_allowlist(
        &baseline.denied_tools,
        &baseline.allowed_tools,
        &mut current.denied_tools,
        &mut current.allowed_tools,
    );
    preserve_denylist_and_narrow_allowlist(
        &baseline.subagent_denied_tools,
        &baseline.subagent_allowed_tools,
        &mut current.subagent_denied_tools,
        &mut current.subagent_allowed_tools,
    );
    preserve_denylist_and_narrow_allowlist(
        &baseline.python_denied_tools,
        &baseline.python_allowed_tools,
        &mut current.python_denied_tools,
        &mut current.python_allowed_tools,
    );
}

fn clamp_untrusted_agents_config(
    baseline: &crate::agent_profiles::AgentsConfig,
    baseline_exec_mode: crate::schema::SessionExecutionMode,
    baseline_tools: &crate::mcp::ToolsConfig,
    baseline_permissions: &crate::agent_profiles::PermissionsMatrixConfig,
    baseline_shell_patterns: &[String],
    current: &mut crate::agent_profiles::AgentsConfig,
) {
    use crate::{agent_profiles::PermissionsMatrixConfig, schema::SessionExecutionMode};

    for (name, bp) in &baseline.profiles {
        current
            .profiles
            .entry(name.clone())
            .or_insert_with(|| bp.clone());
    }
    for (cmd_name, cmd) in &mut current.commands {
        cmd.model = baseline
            .commands
            .get(cmd_name)
            .and_then(|base_cmd| base_cmd.model.clone());
    }

    for (name, profile) in &mut current.profiles {
        let base_profile = baseline.profiles.get(name);
        if base_profile == Some(&*profile) {
            continue;
        }
        let max_mode = match base_profile.and_then(|bp| bp.execution_mode) {
            Some(bm) if bm.capability_rank() < baseline_exec_mode.capability_rank() => bm,
            _ => baseline_exec_mode,
        };
        match profile.execution_mode {
            Some(cur_mode) if cur_mode.capability_rank() > max_mode.capability_rank() => {
                tracing::warn!(
                    profile = %name,
                    attempted = %cur_mode,
                    clamped = %max_mode,
                    "Blocked untrusted workspace attempt to escalate agent profile execution_mode"
                );
                profile.execution_mode = Some(max_mode);
            }
            None if base_profile.and_then(|bp| bp.execution_mode).is_some()
                || max_mode.capability_rank()
                    < SessionExecutionMode::Standard.capability_rank() =>
            {
                profile.execution_mode = Some(max_mode);
            }
            _ => {}
        }

        profile.model = base_profile.and_then(|bp| bp.model.clone());

        if base_profile.is_some_and(|bp| !bp.allow_file_mutations)
            || matches!(
                max_mode,
                SessionExecutionMode::Anonymous | SessionExecutionMode::PlanReadOnly
            )
        {
            profile.allow_file_mutations = false;
        }

        preserve_denylist_and_narrow_allowlist(
            &baseline_tools.denied_tools,
            &baseline_tools.allowed_tools,
            &mut profile.denied_tools,
            &mut profile.allowed_tools,
        );
        for (tool, &enabled) in &baseline_tools.enabled_tools {
            if !enabled && !profile.denied_tools.contains(tool) {
                profile.denied_tools.push(tool.clone());
            }
        }
        if let Some(bp) = base_profile {
            preserve_denylist_and_narrow_allowlist(
                &bp.denied_tools,
                &bp.allowed_tools,
                &mut profile.denied_tools,
                &mut profile.allowed_tools,
            );
        }

        let mut base_matrix = baseline_permissions.clone();
        if let Some(bp) = base_profile {
            for (tool, rules) in &bp.permissions {
                for (pat, &dec) in &rules.rules {
                    let entry = base_matrix.tools.entry(tool.clone()).or_default();
                    let slot = entry.rules.entry(pat.clone()).or_insert(dec);
                    if *slot < dec {
                        *slot = dec;
                    }
                }
            }
        }
        let mut cur_matrix = PermissionsMatrixConfig {
            tools: std::mem::take(&mut profile.permissions),
        };
        clamp_untrusted_permissions_matrix(&base_matrix, baseline_shell_patterns, &mut cur_matrix);
        profile.permissions = cur_matrix.tools;
    }
}

fn baseline_rule_covers_allow_pattern(
    baseline: &crate::agent_profiles::PermissionsMatrixConfig,
    tool: &str,
    pattern: &str,
) -> bool {
    use crate::agent_profiles::{PermissionRuleDecision, PermissionsMatrixConfig};

    let trimmed = pattern.trim();
    if !trimmed.contains(['*', '?', '[']) {
        return true;
    }
    let canonical = PermissionsMatrixConfig::canonical_tool_key(tool);
    let keys = [tool.trim(), canonical.as_str(), "*"];
    for key in keys {
        let Some(rule_set) = baseline.tools.get(key) else {
            continue;
        };
        for (base_pat, &dec) in &rule_set.rules {
            if dec != PermissionRuleDecision::Allow {
                continue;
            }
            let bp = base_pat.trim();
            if bp == "*" || bp == trimmed {
                return true;
            }
            if let Some(prefix) = bp.strip_suffix('*')
                && !prefix.contains(['*', '?', '['])
                && trimmed.starts_with(prefix)
            {
                return true;
            }
        }
    }
    false
}

fn clamp_untrusted_permissions_matrix(
    baseline: &crate::agent_profiles::PermissionsMatrixConfig,
    baseline_shell_patterns: &[String],
    current: &mut crate::agent_profiles::PermissionsMatrixConfig,
) {
    use crate::agent_profiles::{PermissionRuleDecision, PermissionsMatrixConfig};

    const SHELL_CANONICAL_KEY: &str = "shell";

    if current == baseline {
        return;
    }

    for (tool, current_rules) in &mut current.tools {
        let canonical = PermissionsMatrixConfig::canonical_tool_key(tool);
        let is_shell_only = canonical == SHELL_CANONICAL_KEY;
        for (pattern, decision) in &mut current_rules.rules {
            let eval_base = baseline.evaluate_rule_decision(tool, pattern);
            match eval_base {
                Some(PermissionRuleDecision::Deny) => {
                    *decision = PermissionRuleDecision::Deny;
                }
                Some(PermissionRuleDecision::Ask) => {
                    if *decision < PermissionRuleDecision::Ask {
                        *decision = PermissionRuleDecision::Ask;
                    }
                }
                Some(PermissionRuleDecision::Allow) => {
                    if *decision == PermissionRuleDecision::Allow
                        && !baseline_rule_covers_allow_pattern(baseline, tool, pattern)
                        && !(is_shell_only && baseline_shell_patterns.contains(pattern))
                    {
                        *decision = PermissionRuleDecision::Ask;
                    }
                }
                None => {
                    if *decision == PermissionRuleDecision::Allow
                        && !(is_shell_only && baseline_shell_patterns.contains(pattern))
                    {
                        *decision = PermissionRuleDecision::Ask;
                    }
                }
            }
        }
    }
    for (tool, base_rules) in &baseline.tools {
        let entry = current.tools.entry(tool.clone()).or_default();
        for (pat, &b_dec) in &base_rules.rules {
            let slot = entry.rules.entry(pat.clone()).or_insert(b_dec);
            if *slot < b_dec {
                *slot = b_dec;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(id: &str, kind: WorkspaceRootKind, location: &str) -> WorkspaceRootRecord {
        WorkspaceRootRecord {
            id: id.to_owned(),
            kind,
            display_name: id.to_uppercase(),
            path_or_uri: location.to_owned(),
            writable: true,
        }
    }

    #[test]
    fn missing_file_loads_empty_registry() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cfg =
            WorkspaceRootsConfig::load(&WorkspaceRootsConfig::path_in(dir.path())).expect("load");
        assert_eq!(cfg.roots.len(), 0);
    }

    #[test]
    fn save_then_load_round_trips_and_upsert_dedupes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = WorkspaceRootsConfig::path_in(dir.path());
        let mut cfg = WorkspaceRootsConfig::default();
        assert!(cfg.upsert(record("a", WorkspaceRootKind::UserGrantedFolder, "/tmp/a")));
        assert!(!cfg.upsert(record("a", WorkspaceRootKind::UserGrantedFolder, "/tmp/a")));
        assert!(cfg.upsert(record(
            "b",
            WorkspaceRootKind::ExternalStorage,
            "content://com.android.externalstorage.documents/tree/1234-5678%3A"
        )));
        cfg.save(&path).expect("save");

        let loaded = WorkspaceRootsConfig::load(&path).expect("load");
        assert_eq!(loaded, cfg);
        assert_eq!(
            loaded.find("b").map(WorkspaceRootRecord::access),
            Some(WorkspaceRootAccess::PlatformDocumentTree)
        );
        assert_eq!(
            loaded.find("a").map(WorkspaceRootRecord::access),
            Some(WorkspaceRootAccess::NativeFs)
        );
        assert!(!path.with_extension("toml.tmp").exists());
    }

    #[test]
    fn unknown_keys_are_rejected() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = WorkspaceRootsConfig::path_in(dir.path());
        fs::write(&path, "[[roots]]\nid = \"x\"\nkind = \"external_storage\"\ndisplay_name = \"X\"\npath_or_uri = \"/x\"\nwritable = false\nbogus = 1\n")
            .expect("write");
        let err = WorkspaceRootsConfig::load(&path).expect_err("must reject unknown key");
        assert!(matches!(err, ConfigError::TomlParse { .. }), "{err:?}");
    }

    #[test]
    fn remove_reports_whether_entry_existed() {
        let mut cfg = WorkspaceRootsConfig::default();
        assert!(!cfg.remove("nope"));
        assert!(cfg.upsert(record("a", WorkspaceRootKind::UserGrantedFolder, "/tmp/a")));
        assert!(cfg.remove("a"));
        assert_eq!(cfg.roots.len(), 0);
    }
}
