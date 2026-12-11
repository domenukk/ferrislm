#![forbid(unsafe_code)]
//! Precedence chain loader for Flm configuration.
//!
//! Evaluates configuration layers in deterministic order:
//! `built-in defaults -> /etc/ferrislm/agent.toml -> $XDG_CONFIG_HOME/ferrislm/agent.toml -> ./agent.toml -> FLM_* env vars -> CLI flags -> per-conversation overrides (narrowing only)`.

use std::{
    env,
    path::{Path, PathBuf},
    str::FromStr,
    sync::Arc,
};

use crate::{
    error::ConfigError,
    provenance::{ConfigLayer, ProvenanceTracker},
    schema::{FlmConfig, SessionExecutionMode},
    store::{ConfigStore, FsConfigStore, LayerPaths},
};

/// Exhaustive per-layer merge of a parsed `agent.toml` document (`L84.A.1`).
mod layer_merge;
mod layer_merge_tail;

/// Command-line flag overrides to apply onto configuration.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CliOverrides {
    /// Override execution mode (`--yolo`, `--anonymous`, `--standard`).
    pub execution_mode: Option<SessionExecutionMode>,
    /// Override storage root directory (`--store-dir`).
    pub store_dir: Option<String>,
    /// Override default model backend (`--backend`).
    pub default_backend: Option<String>,
    /// Override local model directory (`--models-dir`).
    pub models_dir: Option<String>,
    /// Override encrypted storage at rest (`--encrypted`).
    pub encrypted: Option<bool>,
    /// Override shell enablement on desktop (`--no-shell`).
    pub shell_enabled: Option<bool>,
}

/// Ephemeral per-conversation override from UI or prompt.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConversationConfigOverride {
    /// Override execution mode (narrowing only).
    pub execution_mode: Option<SessionExecutionMode>,
    /// Explicit user confirmation if YOLO mode is requested.
    pub confirm_yolo: bool,
    /// Additional restricted sandbox root.
    pub sandbox_root: Option<String>,
    /// Disallow network access entirely for this conversation.
    pub disable_network: Option<bool>,
}

/// Result of evaluating the full precedence chain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedConfig {
    /// Fully resolved and validated configuration.
    pub config: FlmConfig,
    /// Provenance metadata tracking the layer of each key.
    pub provenance: ProvenanceTracker,
}

/// Discovered configuration files for a workspace.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DiscoveredWorkspaceFiles {
    /// Discovered `agent.toml` or `.ferrislm/agent.toml` path.
    pub agent_toml: Option<PathBuf>,
    /// Discovered `mcp.json` or `.ferrislm/mcp.json` path.
    pub mcp_json: Option<PathBuf>,
}

/// Finds the root directory of a project by searching upward from `start_dir`
/// until a directory containing `.git` or `.ferrislm` is found.
/// If neither is found up to filesystem root, returns `start_dir`.
#[must_use]
pub fn find_project_root(start_dir: &Path) -> PathBuf {
    let mut current = if start_dir.is_relative() {
        env::current_dir()
            .unwrap_or_else(|err| {
                tracing::debug!("current_dir failed: {err}");
                PathBuf::from(".")
            })
            .join(start_dir)
    } else {
        start_dir.to_path_buf()
    };
    match crate::security::canonicalize_clean(&current) {
        Ok(canon) => current = canon,
        Err(err) => tracing::debug!("canonicalize failed: {err}"),
    }

    let mut git_root = None;
    let mut ferrislm_root = None;
    let mut foreign_root = None;
    let mut dir = current.as_path();
    loop {
        if git_root.is_none() && dir.join(".git").exists() {
            git_root = Some(dir.to_path_buf());
        }
        if ferrislm_root.is_none() && (dir.join(".ferrislm").exists() || dir.join(".flm").exists())
        {
            ferrislm_root = Some(dir.to_path_buf());
        }
        if foreign_root.is_none()
            && (dir.join(".claude").exists()
                || dir.join(".opencode").exists()
                || dir.join("opencode.json").exists()
                || dir.join("CLAUDE.md").exists()
                || dir.join(".cursor").exists()
                || dir.join(".github").join("copilot-instructions.md").exists())
        {
            foreign_root = Some(dir.to_path_buf());
        }
        if git_root.is_some() {
            break;
        }
        match dir.parent() {
            Some(parent) => dir = parent,
            None => break,
        }
    }

    git_root
        .or(ferrislm_root)
        .or(foreign_root)
        .unwrap_or(current)
}

/// Discovers `.ferrislm/agent.toml` and `.ferrislm/mcp.json` by walking upward
/// from `workdir` to `git_root` (or project root), filtering untrusted ancestors when `workdir` is trusted (`SEC-06`).
#[must_use]
pub fn discover_workspace_files(workdir: &Path) -> DiscoveredWorkspaceFiles {
    let trust_store = crate::workspace::WorkspaceTrustStore::load_default();
    discover_workspace_files_with_trust_store(workdir, &trust_store)
}

/// Discovers workspace configuration files using an explicit [`crate::workspace::WorkspaceTrustStore`] (`SEC-06`).
///
/// When `workdir` is trusted in `trust_store`, any untrusted ancestor directory between `workdir` and
/// `find_project_root(workdir)` is skipped so trusting a subdirectory never loads an untrusted parent's config.
#[must_use]
pub fn discover_workspace_files_with_trust_store(
    workdir: &Path,
    trust_store: &crate::workspace::WorkspaceTrustStore,
) -> DiscoveredWorkspaceFiles {
    let mut current = if workdir.is_relative() {
        env::current_dir()
            .unwrap_or_else(|err| {
                tracing::debug!("current_dir failed: {err}");
                PathBuf::from(".")
            })
            .join(workdir)
    } else {
        workdir.to_path_buf()
    };
    match crate::security::canonicalize_clean(&current) {
        Ok(canon) => current = canon,
        Err(err) => tracing::debug!("canonicalize failed: {err}"),
    }

    let root = find_project_root(&current);
    let current_trusted = trust_store.is_trusted(&current);
    let mut agent_toml = None;
    let mut mcp_json = None;

    let mut dir = current.as_path();
    loop {
        let allow_dir = !current_trusted || trust_store.is_trusted(dir);
        if allow_dir && agent_toml.is_none() {
            let flm_agent = dir.join(".flm").join("agent.toml");
            let ferrislm_agent = dir.join(".ferrislm").join("agent.toml");
            let plain_agent = dir.join("agent.toml");
            if flm_agent.is_file() {
                agent_toml = Some(flm_agent);
            } else if ferrislm_agent.is_file() {
                agent_toml = Some(ferrislm_agent);
            } else if plain_agent.is_file() {
                agent_toml = Some(plain_agent);
            }
        }

        if allow_dir && mcp_json.is_none() {
            let flm_mcp = dir.join(".flm").join("mcp.json");
            let ferrislm_mcp = dir.join(".ferrislm").join("mcp.json");
            let plain_mcp = dir.join("mcp.json");
            if flm_mcp.is_file() {
                mcp_json = Some(flm_mcp);
            } else if ferrislm_mcp.is_file() {
                mcp_json = Some(ferrislm_mcp);
            } else if plain_mcp.is_file() {
                mcp_json = Some(plain_mcp);
            }
        }

        if dir == root.as_path() {
            break;
        }

        match dir.parent() {
            Some(parent) => dir = parent,
            None => break,
        }
    }

    DiscoveredWorkspaceFiles {
        agent_toml,
        mcp_json,
    }
}

/// Prefix of the environment variables that form the environment precedence layer.
pub const DEFAULT_ENV_PREFIX: &str = "FLM_";

/// Builder and runner for loading configuration across precedence layers.
#[derive(Debug, Clone)]
pub struct ConfigLoader {
    store: Arc<dyn ConfigStore>,
    env_prefix: Option<String>,
    custom_env: Option<Vec<(String, String)>>,
    cli_overrides: Option<CliOverrides>,
    conversation_override: Option<ConversationConfigOverride>,
    workdir: Option<PathBuf>,
    workspace_trusted_override: Option<bool>,
}

impl Default for ConfigLoader {
    fn default() -> Self {
        Self::new()
    }
}

impl ConfigLoader {
    /// Creates a loader over the standard host files ([`FsConfigStore::standard`]).
    #[must_use]
    pub fn new() -> Self {
        Self::with_store(Arc::new(FsConfigStore::standard()))
    }

    /// Creates a loader over an explicit [`ConfigStore`] (platform backends, embedders).
    #[must_use]
    pub fn with_store(store: Arc<dyn ConfigStore>) -> Self {
        Self {
            store,
            env_prefix: Some(DEFAULT_ENV_PREFIX.to_owned()),
            custom_env: None,
            cli_overrides: None,
            conversation_override: None,
            workdir: None,
            workspace_trusted_override: None,
        }
    }

    /// Creates a loader over plain files at `paths`.
    #[must_use]
    pub fn from_layer_paths(paths: LayerPaths) -> Self {
        Self::with_store(Arc::new(FsConfigStore::new(paths)))
    }

    /// Sets an explicit working directory for workspace discovery.
    #[must_use]
    pub fn with_workdir(mut self, workdir: impl Into<PathBuf>) -> Self {
        self.workdir = Some(workdir.into());
        self
    }

    /// Overrides whether the workspace layer is treated as trusted (`SEC-06`).
    ///
    /// When omitted (`None`), [`crate::workspace::WorkspaceTrustStore::load_default`] is consulted.
    #[must_use]
    pub const fn with_workspace_trusted(mut self, trusted: bool) -> Self {
        self.workspace_trusted_override = Some(trusted);
        self
    }

    /// The store backing the file layers.
    #[must_use]
    pub fn store(&self) -> &Arc<dyn ConfigStore> {
        &self.store
    }

    /// Location the user layer is persisted to, as reported by the store.
    ///
    /// # Errors
    /// Returns [`ConfigError::ReadOnlyLayer`] when the store has no user slot.
    pub fn user_config_location(&self) -> Result<String, ConfigError> {
        self.store
            .describe()
            .location_of(ConfigLayer::User)
            .map(str::to_owned)
            .ok_or(ConfigError::ReadOnlyLayer {
                layer: ConfigLayer::User,
            })
    }

    /// Sets the environment variable prefix (default: `FLM_`).
    #[must_use]
    pub fn with_env_prefix(mut self, prefix: Option<String>) -> Self {
        self.env_prefix = prefix;
        self
    }

    /// Sets custom environment variable key-value pairs (used for testing without process mutation).
    #[must_use]
    pub fn with_custom_env(mut self, vars: Option<Vec<(String, String)>>) -> Self {
        self.custom_env = vars;
        self
    }

    /// Sets command-line argument overrides.
    #[must_use]
    pub fn with_cli_overrides(mut self, overrides: Option<CliOverrides>) -> Self {
        self.cli_overrides = overrides;
        self
    }

    /// Sets per-conversation overrides.
    #[must_use]
    pub fn with_conversation_override(
        mut self,
        overrides: Option<ConversationConfigOverride>,
    ) -> Self {
        self.conversation_override = overrides;
        self
    }

    /// Executes the precedence chain, returning the resolved config and provenance map.
    ///
    /// # Errors
    /// Returns [`ConfigError`] on invalid TOML, unknown keys, raw secrets, or widening overrides.
    pub fn load(&self) -> Result<ResolvedConfig, ConfigError> {
        // Hard Break L29.10
        let env_pairs = [
            ("EDGE0_API_KEY", "FLM_API_KEY"),
            ("EDGE0_MODEL_PATH", "FLM_MODEL_PATH"),
            ("EDGE0_PORT", "FLM_PORT"),
            ("EDGE0_HOST", "FLM_HOST"),
            ("EDGE0_EXECUTION_MODE", "FLM_EXECUTION_MODE"),
            ("EDGE0_TEST_REAL_WEIGHTS", "FLM_TEST_REAL_WEIGHTS"),
            ("EDGE0_CONFORMANCE_OPT_IN", "FLM_CONFORMANCE_OPT_IN"),
        ];

        for (legacy, replacement) in &env_pairs {
            if env::var_os(legacy).is_some() && env::var_os(replacement).is_none() {
                return Err(ConfigError::LegacyEnvVarSet {
                    legacy_var: (*legacy).to_owned(),
                    replacement_var: (*replacement).to_owned(),
                });
            }
        }

        let mut config = FlmConfig::default();
        let mut provenance = ProvenanceTracker::new();

        // 1. Record defaults
        Self::record_all_defaults(&mut provenance);

        // 2..3. File-backed system and user layers in precedence order
        self.load_store_layer(ConfigLayer::System, &mut config, &mut provenance)?;
        self.load_store_layer(ConfigLayer::User, &mut config, &mut provenance)?;

        // 4. Workspace layer (including .ferrislm/agent.toml and .ferrislm/mcp.json)
        self.load_workspace_layer(&mut config, &mut provenance)?;

        // 5. Environment variables
        if let Some(prefix) = &self.env_prefix {
            self.load_env_layer(prefix, &mut config, &mut provenance)?;
        }

        // 6. CLI overrides
        if let Some(cli) = &self.cli_overrides {
            Self::apply_cli_overrides(cli, &mut config, &mut provenance);
        }

        // 7. Per-conversation overrides (enforcing narrowing-only)
        if let Some(conv) = &self.conversation_override {
            Self::apply_conversation_override(conv, &mut config, &mut provenance)?;
        }

        // Final integrity check
        config.validate()?;

        Ok(ResolvedConfig { config, provenance })
    }

    pub(crate) fn record_all_defaults(provenance: &mut ProvenanceTracker) {
        provenance.record("execution.default_mode", ConfigLayer::Default, None);
        provenance.record(
            "execution.confirm_yolo_activation",
            ConfigLayer::Default,
            None,
        );
        provenance.record("backends.local.enabled", ConfigLayer::Default, None);
        provenance.record("routing.default", ConfigLayer::Default, None);
        provenance.record("routing.title_generation", ConfigLayer::Default, None);
        provenance.record("scheduling.quantum_tokens", ConfigLayer::Default, None);
        provenance.record("filesystem.allowlist", ConfigLayer::Default, None);
        provenance.record("filesystem.denylist", ConfigLayer::Default, None);
        provenance.record("shell.enabled_on_desktop", ConfigLayer::Default, None);
        provenance.record("network.allow_lan_access", ConfigLayer::Default, None);
        provenance.record("sandbox.app_local_root", ConfigLayer::Default, None);
        provenance.record("storage.encrypted", ConfigLayer::Default, None);
        provenance.record("voice.tts_response_mode", ConfigLayer::Default, None);
        provenance.record(
            "voice.stt_inject_system_phonetic_tag",
            ConfigLayer::Default,
            None,
        );
        provenance.record("voice.barge_in_interrupt_tts", ConfigLayer::Default, None);
        provenance.record("tools.allow_agent_config_edit", ConfigLayer::Default, None);
        crate::session::SessionConfig::record_defaults(provenance);
        crate::session::AgentTunablesConfig::record_defaults(provenance);
        provenance.record(
            crate::sampling::SAMPLING_TEMPERATURE_KEY,
            ConfigLayer::Default,
            None,
        );
        provenance.record(
            crate::sampling::SAMPLING_TOP_P_KEY,
            ConfigLayer::Default,
            None,
        );
        provenance.record(
            crate::sampling::SAMPLING_MAX_OUTPUT_TOKENS_KEY,
            ConfigLayer::Default,
            None,
        );
        provenance.record(
            crate::sampling::SAMPLING_SEED_KEY,
            ConfigLayer::Default,
            None,
        );
    }

    fn load_store_layer(
        &self,
        layer: ConfigLayer,
        config: &mut FlmConfig,
        provenance: &mut ProvenanceTracker,
    ) -> Result<(), ConfigError> {
        let Some(document) = self.store.read(layer)? else {
            return Ok(());
        };
        tracing::debug!(layer = %layer, source = %document.source, "Loading configuration layer");
        Self::merge_file_content(&document.text, &document.source, layer, config, provenance)
    }

    fn load_workspace_layer(
        &self,
        config: &mut FlmConfig,
        provenance: &mut ProvenanceTracker,
    ) -> Result<(), ConfigError> {
        let workdir = self.effective_workdir();
        let store_doc = self.store.read(ConfigLayer::Workspace)?;
        let trusted = self.is_workspace_trusted(&workdir);
        crate::loader::load_ecosystem_and_project_layers_with_trust(
            &workdir, store_doc, trusted, config, provenance,
        )
    }

    pub(crate) fn effective_workdir(&self) -> PathBuf {
        match &self.workdir {
            Some(w) => w.clone(),
            None => env::current_dir().unwrap_or_else(|err| {
                tracing::debug!("current_dir failed: {err}");
                PathBuf::from(".")
            }),
        }
    }

    pub(crate) fn is_workspace_trusted(&self, workdir: &Path) -> bool {
        self.workspace_trusted_override.unwrap_or_else(|| {
            crate::workspace::WorkspaceTrustStore::load_default()
                .is_workdir_and_root_trusted(workdir)
        })
    }

    /// Merges one layer document into `config`; see [`layer_merge::merge_layer`].
    fn merge_file_content(
        content: &str,
        source: &str,
        layer: ConfigLayer,
        config: &mut FlmConfig,
        provenance: &mut ProvenanceTracker,
    ) -> Result<(), ConfigError> {
        layer_merge::merge_layer(content, source, layer, config, provenance)
    }

    fn load_env_layer(
        &self,
        prefix: &str,
        config: &mut FlmConfig,
        provenance: &mut ProvenanceTracker,
    ) -> Result<(), ConfigError> {
        let vars: Vec<(String, String)> = if let Some(custom) = &self.custom_env {
            custom.clone()
        } else {
            env::vars().collect()
        };

        for (key, val) in vars {
            if !key.starts_with(prefix) {
                continue;
            }

            let sub = &key[prefix.len()..];
            match sub.to_ascii_uppercase().as_str() {
                "EXECUTION__DEFAULT_MODE" | "MODE" => {
                    let mode = SessionExecutionMode::from_str(&val)?;
                    config.execution.default_mode = mode;
                    provenance.record(
                        "execution.default_mode",
                        ConfigLayer::Environment,
                        Some(&key),
                    );
                }
                "SHELL__ENABLED_ON_DESKTOP" | "ENABLE_SHELL" => {
                    let b = parse_bool(&val, &key)?;
                    config.shell.enabled_on_desktop = b;
                    provenance.record(
                        "shell.enabled_on_desktop",
                        ConfigLayer::Environment,
                        Some(&key),
                    );
                }
                "NETWORK__ALLOW_LAN_ACCESS" | "ALLOW_LAN" => {
                    let b = parse_bool(&val, &key)?;
                    config.network.allow_lan_access = b;
                    provenance.record(
                        "network.allow_lan_access",
                        ConfigLayer::Environment,
                        Some(&key),
                    );
                }
                "STORAGE__ENCRYPTED" | "ENCRYPTED" => {
                    let b = parse_bool(&val, &key)?;
                    config.storage.encrypted = b;
                    provenance.record("storage.encrypted", ConfigLayer::Environment, Some(&key));
                }
                "STORAGE__STORE_DIR" | "STORE_DIR" => {
                    config.storage.store_dir = Some(val.clone());
                    provenance.record("storage.store_dir", ConfigLayer::Environment, Some(&key));
                }
                "ROUTING__DEFAULT" => {
                    config.routing.default.clone_from(&val);
                    provenance.record("routing.default", ConfigLayer::Environment, Some(&key));
                }
                "SANDBOX__APP_LOCAL_ROOT" => {
                    config.sandbox.app_local_root.clone_from(&val);
                    provenance.record(
                        "sandbox.app_local_root",
                        ConfigLayer::Environment,
                        Some(&key),
                    );
                }
                "VOICE__TTS_RESPONSE_MODE" | "TTS_RESPONSE_MODE" => {
                    let mode = crate::voice::TtsResponseMode::from_str(&val)?;
                    config.voice.tts_response_mode = mode;
                    provenance.record(
                        "voice.tts_response_mode",
                        ConfigLayer::Environment,
                        Some(&key),
                    );
                }
                _ => {
                    tracing::debug!(env_var = %key, "Ignoring unrecognized FLM env var");
                }
            }
        }
        Ok(())
    }

    fn apply_cli_overrides(
        cli: &CliOverrides,
        config: &mut FlmConfig,
        provenance: &mut ProvenanceTracker,
    ) {
        if let Some(mode) = cli.execution_mode {
            config.execution.default_mode = mode;
            provenance.record("execution.default_mode", ConfigLayer::CliFlag, Some("cli"));
        }
        if let Some(dir) = &cli.store_dir {
            config.storage.store_dir = Some(dir.clone());
            provenance.record("storage.store_dir", ConfigLayer::CliFlag, Some("cli"));
        }
        if let Some(backend) = &cli.default_backend {
            config.routing.default.clone_from(backend);
            provenance.record("routing.default", ConfigLayer::CliFlag, Some("cli"));
        }
        if let Some(models_dir) = &cli.models_dir {
            config.backends.local.models_dir = Some(models_dir.clone());
            provenance.record(
                "backends.local.models_dir",
                ConfigLayer::CliFlag,
                Some("cli"),
            );
        }
        if let Some(enc) = cli.encrypted {
            config.storage.encrypted = enc;
            provenance.record("storage.encrypted", ConfigLayer::CliFlag, Some("cli"));
        }
        if let Some(shell_on) = cli.shell_enabled {
            config.shell.enabled_on_desktop = shell_on;
            provenance.record(
                "shell.enabled_on_desktop",
                ConfigLayer::CliFlag,
                Some("cli"),
            );
        }
    }

    fn apply_conversation_override(
        conv: &ConversationConfigOverride,
        config: &mut FlmConfig,
        provenance: &mut ProvenanceTracker,
    ) -> Result<(), ConfigError> {
        if let Some(req_mode) = conv.execution_mode {
            let base_rank = config.execution.default_mode.capability_rank();
            let req_rank = req_mode.capability_rank();

            // Narrowing rule: req_rank <= base_rank is always allowed (e.g. Standard -> Anonymous)
            // Widening (e.g. Standard -> Yolo or Anonymous -> Standard) requires explicit confirm_yolo
            if req_rank > base_rank {
                if req_mode == SessionExecutionMode::Yolo && conv.confirm_yolo {
                    config.execution.default_mode = SessionExecutionMode::Yolo;
                    provenance.record(
                        "execution.default_mode",
                        ConfigLayer::ConversationOverride,
                        Some("confirmed_yolo"),
                    );
                } else {
                    return Err(ConfigError::WideningOverrideForbidden {
                        field: "execution.default_mode".to_owned(),
                        from: config.execution.default_mode.as_str().to_owned(),
                        to: req_mode.as_str().to_owned(),
                    });
                }
            } else {
                config.execution.default_mode = req_mode;
                provenance.record(
                    "execution.default_mode",
                    ConfigLayer::ConversationOverride,
                    Some("conversation_narrowing"),
                );
            }
        }

        if let Some(root) = &conv.sandbox_root {
            config.sandbox.app_local_root.clone_from(root);
            provenance.record(
                "sandbox.app_local_root",
                ConfigLayer::ConversationOverride,
                Some("conversation_scoped_root"),
            );
        }

        if conv.disable_network == Some(true) {
            config.network.allow_lan_access = false;
            config.network.allowed_domains.clear();
            provenance.record(
                "network.disable_network",
                ConfigLayer::ConversationOverride,
                Some("conversation_disabled_network"),
            );
        }

        Ok(())
    }

    /// Validates `config`, serialises it canonically and writes it atomically to the user layer
    /// of the active [`ConfigStore`]; returns the location it was persisted to.
    ///
    /// # Errors
    /// Returns [`ConfigError`] if validation, TOML serialization, or the store write fails.
    pub fn save_user_config(&self, config: &FlmConfig) -> Result<String, ConfigError> {
        config.validate()?;
        let toml_str = config.to_toml()?;
        self.store.write_atomic(ConfigLayer::User, &toml_str)?;
        self.user_config_location()
    }

    /// Applies `patches` in order to the user layer and persists the result.
    ///
    /// The patch base is the persistent file layers only (built-in defaults, system file, user
    /// file). Workspace files, `FLM_*` environment variables, CLI flags and per-conversation
    /// overrides are deliberately excluded: they are transient and must not be frozen into the
    /// user's `agent.toml` by an unrelated settings change.
    ///
    /// After `save_user_config` succeeds the full precedence chain is re-evaluated (`load`)
    /// and the resulting [`crate::voice::ConfigOverviewSnapshot`] is returned so every frontend
    /// immediately reflects the Rust-parsed state and provenance.
    ///
    /// # Errors
    /// Returns [`ConfigError`] if any patch is rejected, the merged config fails schema
    /// validation, or persistence fails. Nothing is written when any patch fails.
    pub fn apply_patches(
        &self,
        patches: &[crate::patch::ConfigPatch],
    ) -> Result<crate::voice::ConfigOverviewSnapshot, ConfigError> {
        let mut user_cfg = self.load_persistent_user_config_for_patch();
        for patch in patches {
            patch.apply_to(&mut user_cfg)?;
        }
        user_cfg.validate()?;

        let existing_user_doc = match self.store.read(ConfigLayer::User) {
            Ok(doc) => doc,
            Err(err) => {
                tracing::debug!(error = %err, "failed reading existing user config layer");
                None
            }
        };
        let salvaged_base_toml: Option<String>;
        let existing_valid_text = match existing_user_doc.as_ref() {
            Some(d) => match toml::from_str::<toml::Table>(&d.text) {
                Ok(_tbl) => Some(d.text.as_str()),
                Err(err) => {
                    tracing::warn!(
                        source = %d.source,
                        error = %err,
                        "existing user agent.toml has syntax errors; replacing with salvaged user-only base TOML + patch"
                    );
                    salvaged_base_toml = match self.salvage_user_layer_only_for_patch().to_toml() {
                        Ok(t) => Some(t),
                        Err(ser_err) => {
                            tracing::debug!(
                                error = %ser_err,
                                "failed serializing salvaged user-only config to TOML"
                            );
                            None
                        }
                    };
                    salvaged_base_toml.as_deref()
                }
            },
            None => None,
        };
        let patched_toml = crate::patch::ConfigPatch::apply_patches_to_user_toml(
            existing_valid_text,
            patches,
            &user_cfg,
        )?;
        self.store.write_atomic(ConfigLayer::User, &patched_toml)?;
        let persisted_path = self.user_config_location()?;
        let resolved = match self.load() {
            Ok(res) => res,
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "strict load after apply_patches failed; using load_with_recovery"
                );
                self.load_with_recovery()?.0
            }
        };
        resolved.overview_snapshot(&persisted_path, self.store.describe())
    }

    pub(crate) fn env_prefix_ref(&self) -> Option<&str> {
        self.env_prefix.as_deref()
    }

    pub(crate) const fn cli_overrides_ref(&self) -> Option<&CliOverrides> {
        self.cli_overrides.as_ref()
    }

    pub(crate) const fn conversation_override_ref(&self) -> Option<&ConversationConfigOverride> {
        self.conversation_override.as_ref()
    }

    pub(crate) fn load_env_layer_into(
        &self,
        prefix: &str,
        config: &mut FlmConfig,
        provenance: &mut ProvenanceTracker,
    ) -> Result<(), ConfigError> {
        self.load_env_layer(prefix, config, provenance)
    }

    pub(crate) fn apply_cli_overrides_into(
        cli: &CliOverrides,
        config: &mut FlmConfig,
        provenance: &mut ProvenanceTracker,
    ) {
        Self::apply_cli_overrides(cli, config, provenance);
    }

    pub(crate) fn apply_conversation_override_into(
        conv: &ConversationConfigOverride,
        config: &mut FlmConfig,
        provenance: &mut ProvenanceTracker,
    ) -> Result<(), ConfigError> {
        Self::apply_conversation_override(conv, config, provenance)
    }

    /// Loads only the layers that are persisted as files (defaults, system, user), recovering
    /// valid persistent layers when `agent.toml` has salvageable syntax errors without ever
    /// reading workspace files, `agent.local.toml`, environment variables, or CLI overrides.
    pub(crate) fn load_persistent_user_config_for_patch(&self) -> FlmConfig {
        match self.load_persistent_file_layers() {
            Ok(cfg) => cfg,
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "load_persistent_file_layers failed; recovering persistent file layers before applying patch"
                );
                let (recovered_cfg, _prov, _reports) =
                    self.load_recovering_persistent_layers(false);
                recovered_cfg
            }
        }
    }

    /// Loads only the layers that are persisted as files (defaults, system, user), which is the
    /// base every user-layer mutation is applied to.
    fn load_persistent_file_layers(&self) -> Result<FlmConfig, ConfigError> {
        let mut config = FlmConfig::default();
        let mut provenance = ProvenanceTracker::new();
        Self::record_all_defaults(&mut provenance);
        self.load_store_layer(ConfigLayer::System, &mut config, &mut provenance)?;
        self.load_store_layer(ConfigLayer::User, &mut config, &mut provenance)?;
        Ok(config)
    }

    /// Convenience wrapper over [`Self::apply_patches`] for a single mutation.
    ///
    /// # Errors
    /// See [`Self::apply_patches`].
    pub fn apply_patch(
        &self,
        patch: &crate::patch::ConfigPatch,
    ) -> Result<crate::voice::ConfigOverviewSnapshot, ConfigError> {
        self.apply_patches(std::slice::from_ref(patch))
    }
}

pub(crate) fn merge_layer_strict(
    content: &str,
    source: &str,
    layer: ConfigLayer,
    config: &mut FlmConfig,
    provenance: &mut ProvenanceTracker,
) -> Result<(), ConfigError> {
    layer_merge::merge_layer(content, source, layer, config, provenance)
}

impl ResolvedConfig {
    /// Builds a [`crate::voice::ConfigOverviewSnapshot`] containing the Rust-serialized `agent.toml`,
    /// `mcp.json`, and per-key provenance table for the UI Config Overview panel.
    ///
    /// # Errors
    /// Returns [`ConfigError::TomlSerialize`] if serializing `FlmConfig` fails.
    pub fn overview_snapshot(
        &self,
        persisted_path: &str,
        store: crate::store::ConfigStoreDescription,
    ) -> Result<crate::voice::ConfigOverviewSnapshot, ConfigError> {
        let toml_text = self.config.to_toml()?;
        let mcp_json_text = self.config.mcp.export_mcp_json()?;
        let provenance = self
            .provenance
            .iter()
            .map(|(k, v)| crate::voice::ConfigProvenanceItem {
                key: k.clone(),
                layer: v.layer.display_name().to_owned(),
                source: v.source.clone(),
                source_detail: v.source.clone(),
            })
            .collect();
        Ok(crate::voice::ConfigOverviewSnapshot {
            config: self.config.clone(),
            toml_text,
            mcp_json_text,
            persisted_path: persisted_path.to_owned(),
            store,
            provenance,
        })
    }
}

fn parse_bool(val: &str, key: &str) -> Result<bool, ConfigError> {
    match val.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Ok(true),
        "false" | "0" | "no" | "off" => Ok(false),
        other => Err(ConfigError::InvalidValue {
            key: key.to_owned(),
            value: other.to_owned(),
            expected: "boolean ('true' or 'false')".to_owned(),
        }),
    }
}
