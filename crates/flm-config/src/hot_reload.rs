#![forbid(unsafe_code)]
//! Transactional hot-reload engine for agent configuration edits and unified line-diff generator.
//!
//! When an agent modifies `.ferrislm/agent.toml`, `agent.toml`, or `.ferrislm/mcp.json`,
//! [`HotReloadConfigEngine`] validates the candidate against the strict `FlmConfig` schema.
//! - On success: atomically swaps the active configuration, persists to disk, and emits a
//!   [`ConfigOverviewSnapshot`] so the Flutter UI / CLI hot-reloads immediately.
//! - On validation error: retains the previous valid configuration, rolls back the disk file,
//!   and returns a structured diagnostic message prompting the agent to fix its syntax/schema error.

use std::sync::{Arc, Mutex, RwLock};

use crate::{
    error::ConfigError, precedence::ConfigLoader, schema::FlmConfig, voice::ConfigOverviewSnapshot,
};

/// Result of an agent-initiated configuration edit attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HotReloadOutcome {
    /// Configuration validated cleanly, was persisted, and hot-reloaded.
    Applied {
        /// Updated overview snapshot ready for UI/CLI broadcast.
        snapshot: Box<ConfigOverviewSnapshot>,
        /// Unified diff between the previous and new configuration text.
        unified_diff: String,
    },
    /// Validation failed; the prior valid configuration remains active.
    ValidationFailed {
        /// Detailed validation error message to return directly to the agent.
        agent_diagnostic: String,
        /// The preserved previous valid `agent.toml` text.
        preserved_toml: String,
    },
    /// Agent config editing is disabled in `[tools].allow_agent_config_edit = false`.
    PermissionDenied {
        /// Reason message returned to the agent.
        reason: String,
    },
}

/// Listener callback invoked synchronously whenever [`HotReloadConfigEngine`] commits a new snapshot.
pub type ConfigUpdateListener = Arc<dyn Fn(&ConfigOverviewSnapshot) + Send + Sync>;

/// Default broadcast channel capacity for [`HotReloadConfigEngine`] snapshot subscribers (`L108.A.1`).
pub const DEFAULT_HOT_RELOAD_BROADCAST_CAPACITY: usize = 32;

/// Thread-safe transactional hot-reload manager for `FlmConfig`.
#[derive(Clone)]
pub struct HotReloadConfigEngine {
    loader: ConfigLoader,
    mutation_lock: Arc<Mutex<()>>,
    active_snapshot: Arc<RwLock<ConfigOverviewSnapshot>>,
    recovery_reports: Arc<RwLock<Vec<crate::recovery::ConfigRecoveryReport>>>,
    listeners: Arc<RwLock<Vec<ConfigUpdateListener>>>,
    broadcast_tx: tokio::sync::broadcast::Sender<ConfigOverviewSnapshot>,
    last_user_layer_text: Arc<RwLock<Option<String>>>,
}

impl std::fmt::Debug for HotReloadConfigEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HotReloadConfigEngine")
            .field("loader", &self.loader)
            .field("active_snapshot", &self.active_snapshot)
            .field("recovery_reports", &self.recovery_reports)
            .finish_non_exhaustive()
    }
}

impl HotReloadConfigEngine {
    /// Creates a new `HotReloadConfigEngine` backed by the given `ConfigLoader`.
    ///
    /// Automatically recovers from corrupted `agent.toml`, `.bak.{1..3}`, or `mcp.json` files
    /// on startup so a broken config on copy or disk never prevents application startup.
    ///
    /// # Errors
    /// Returns [`ConfigError`] only if user config location or snapshot serialization fails.
    pub fn new(loader: ConfigLoader) -> Result<Self, ConfigError> {
        let (resolved, reports) = loader.load_with_recovery()?;
        let store = loader.store().describe();
        let persisted_loc = loader.user_config_location().unwrap_or_else(|err| {
            tracing::debug!(error = %err, "user_config_location unavailable; falling back to store description");
            store.to_string()
        });
        let snapshot = resolved.overview_snapshot(&persisted_loc, store)?;
        let initial_user_text = match loader.store().read(crate::store::ConfigLayer::User) {
            Ok(doc) => doc.map(|d| d.text),
            Err(err) => {
                tracing::debug!(error = %err, "failed to read initial user config layer text in ConfigService::new");
                None
            }
        };
        let (broadcast_tx, _) =
            tokio::sync::broadcast::channel(DEFAULT_HOT_RELOAD_BROADCAST_CAPACITY);
        Ok(Self {
            loader,
            mutation_lock: Arc::new(Mutex::new(())),
            active_snapshot: Arc::new(RwLock::new(snapshot)),
            recovery_reports: Arc::new(RwLock::new(reports)),
            listeners: Arc::new(RwLock::new(Vec::new())),
            broadcast_tx,
            last_user_layer_text: Arc::new(RwLock::new(initial_user_text)),
        })
    }

    fn acquire_mutation_guard(&self) -> std::sync::MutexGuard<'_, ()> {
        match self.mutation_lock.lock() {
            Ok(guard) => guard,
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "recovered poisoned HotReloadConfigEngine::mutation_lock");
                poisoned.into_inner()
            }
        }
    }

    /// Subscribes to real-time configuration snapshot updates emitted by this engine (`L108.A.1`).
    #[must_use]
    pub fn subscribe(&self) -> tokio::sync::broadcast::Receiver<ConfigOverviewSnapshot> {
        self.broadcast_tx.subscribe()
    }

    /// Registers a callback invoked synchronously whenever the active configuration snapshot changes
    /// (whether via UI `ConfigPatch`, agent `config_set`, `FsSandbox` hot-reload, or external file reload).
    pub fn on_update(&self, listener: impl Fn(&ConfigOverviewSnapshot) + Send + Sync + 'static) {
        let cb: ConfigUpdateListener = Arc::new(listener);
        match self.listeners.write() {
            Ok(mut guard) => guard.push(cb),
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "recovered poisoned ConfigService::listeners write lock");
                poisoned.into_inner().push(cb);
            }
        }
    }

    fn commit_and_notify(&self, new_snapshot: ConfigOverviewSnapshot) {
        match self.loader.store().read(crate::store::ConfigLayer::User) {
            Ok(user_doc) => {
                let latest_text = user_doc.map(|d| d.text);
                match self.last_user_layer_text.write() {
                    Ok(mut guard) => *guard = latest_text,
                    Err(poisoned) => {
                        tracing::warn!(error = %poisoned, "recovered poisoned ConfigService::last_user_layer_text write lock");
                        *poisoned.into_inner() = latest_text;
                    }
                }
            }
            Err(err) => {
                tracing::debug!(error = %err, "failed to read user config layer during commit_and_notify");
            }
        }
        let listeners = match self.listeners.read() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "recovered poisoned ConfigService::listeners read lock");
                poisoned.into_inner().clone()
            }
        };
        for listener in &listeners {
            listener(&new_snapshot);
        }
        if let Err(err) = self.broadcast_tx.send(new_snapshot.clone()) {
            tracing::trace!("HotReloadConfigEngine broadcast has no active receivers: {err}");
        }
        match self.active_snapshot.write() {
            Ok(mut guard) => *guard = new_snapshot,
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "recovered poisoned ConfigService::active_snapshot write lock");
                *poisoned.into_inner() = new_snapshot;
            }
        }
    }

    /// Checks whether the underlying user configuration layer on disk/store has changed since the last
    /// load or in-process commit, and if so, re-evaluates the precedence chain, updates the active
    /// snapshot, and broadcasts to all registered listeners.
    ///
    /// # Errors
    /// Returns [`ConfigError`] if store reading or config resolution fails.
    pub fn reload_from_disk_if_changed(
        &self,
    ) -> Result<Option<ConfigOverviewSnapshot>, ConfigError> {
        let _mutation_guard = self.acquire_mutation_guard();
        let current_user_text = self
            .loader
            .store()
            .read(crate::store::ConfigLayer::User)?
            .map(|doc| doc.text);
        let unchanged = match self.last_user_layer_text.read() {
            Ok(guard) => *guard == current_user_text,
            Err(poisoned) => *poisoned.into_inner() == current_user_text,
        };
        if unchanged {
            return Ok(None);
        }
        let resolved = self.loader.load()?;
        let store = self.loader.store().describe();
        let persisted_loc = self.loader.user_config_location().unwrap_or_else(|err| {
            tracing::debug!(error = %err, "user_config_location unavailable; falling back to store description");
            store.to_string()
        });
        let new_snapshot = resolved.overview_snapshot(&persisted_loc, store)?;
        self.commit_and_notify(new_snapshot.clone());
        Ok(Some(new_snapshot))
    }

    /// Returns any [`crate::recovery::ConfigRecoveryReport`]s generated during config loading or recovery.
    #[must_use]
    pub fn recovery_reports(&self) -> Vec<crate::recovery::ConfigRecoveryReport> {
        match self.recovery_reports.read() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    /// Returns a clone of the currently active [`ConfigOverviewSnapshot`].
    #[must_use]
    pub fn current_snapshot(&self) -> ConfigOverviewSnapshot {
        match self.active_snapshot.read() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    /// Returns `true` if agent self-configuration (`[tools].allow_agent_config_edit`) is enabled.
    #[must_use]
    pub fn is_agent_edit_enabled(&self) -> bool {
        self.current_snapshot().config.tools.allow_agent_config_edit
    }

    /// Returns the currently active `agent.toml` text.
    #[must_use]
    pub fn active_toml(&self) -> String {
        self.current_snapshot().toml_text
    }

    /// Returns the currently active `mcp.json` text.
    #[must_use]
    pub fn active_mcp_json(&self) -> String {
        self.current_snapshot().mcp_json_text
    }

    /// Attempts to apply an agent-proposed edit to `agent.toml`.
    ///
    /// If `candidate_toml` fails `FlmConfig::from_toml` or semantic validation, the previous
    /// configuration is preserved and [`HotReloadOutcome::ValidationFailed`] is returned with
    /// a clear diagnostic message for the agent to self-correct.
    #[must_use]
    pub fn apply_agent_toml_edit(&self, candidate_toml: &str) -> HotReloadOutcome {
        let _mutation_guard = self.acquire_mutation_guard();
        let current = self.current_snapshot();
        if !current.config.tools.allow_agent_config_edit {
            return HotReloadOutcome::PermissionDenied {
                reason: "Agent config editing is disabled (`[tools].allow_agent_config_edit = false`). Ask the user to enable it in Settings if needed.".to_owned(),
            };
        }

        match FlmConfig::from_toml(candidate_toml) {
            Ok(valid_cfg) => {
                let unified_diff =
                    compute_unified_diff("agent.toml", &current.toml_text, candidate_toml);
                match self.loader.save_user_config(&valid_cfg) {
                    Ok(persisted_path) => match self.loader.load() {
                        Ok(resolved) => match resolved
                            .overview_snapshot(&persisted_path, self.loader.store().describe())
                        {
                            Ok(new_snapshot) => {
                                self.commit_and_notify(new_snapshot.clone());
                                HotReloadOutcome::Applied {
                                    snapshot: Box::new(new_snapshot),
                                    unified_diff,
                                }
                            }
                            Err(err) => HotReloadOutcome::ValidationFailed {
                                agent_diagnostic: format!(
                                    "Config hot-reload snapshot generation failed: {err}. Active config reverted to previous valid state."
                                ),
                                preserved_toml: current.toml_text,
                            },
                        },
                        Err(err) => HotReloadOutcome::ValidationFailed {
                            agent_diagnostic: format!(
                                "Config reload validation failed: {err}. Active config reverted to previous valid state."
                            ),
                            preserved_toml: current.toml_text,
                        },
                    },
                    Err(err) => HotReloadOutcome::ValidationFailed {
                        agent_diagnostic: format!(
                            "Failed to persist updated agent.toml: {err}. Active config reverted to previous valid state."
                        ),
                        preserved_toml: current.toml_text,
                    },
                }
            }
            Err(err) => HotReloadOutcome::ValidationFailed {
                agent_diagnostic: format!(
                    "CONFIG HOT-RELOAD VALIDATION FAILED:\n{err}\n\nYour edit to `agent.toml` was NOT applied and the prior valid configuration remains active. Please fix the TOML syntax or schema error and try again."
                ),
                preserved_toml: current.toml_text,
            },
        }
    }

    /// Attempts to apply an agent-proposed edit to `mcp.json` (`{"mcpServers": { ... }}`).
    #[must_use]
    pub fn apply_agent_mcp_json_edit(&self, candidate_json: &str) -> HotReloadOutcome {
        let _mutation_guard = self.acquire_mutation_guard();
        let current = self.current_snapshot();
        if !current.config.tools.allow_agent_config_edit {
            return HotReloadOutcome::PermissionDenied {
                reason:
                    "Agent config editing is disabled (`[tools].allow_agent_config_edit = false`)."
                        .to_owned(),
            };
        }

        let mut updated_cfg = current.config.clone();
        match updated_cfg.mcp.import_mcp_json(candidate_json) {
            Ok(count) => {
                tracing::debug!(
                    imported_servers = count,
                    "validated candidate mcp.json edit"
                );
                let unified_diff =
                    compute_unified_diff("mcp.json", &current.mcp_json_text, candidate_json);
                let import_patch =
                    crate::patch::ConfigPatch::ImportMcpJson(candidate_json.to_owned());
                match self.apply_patches_unlocked(std::slice::from_ref(&import_patch)) {
                    Ok(new_snapshot) => HotReloadOutcome::Applied {
                        snapshot: Box::new(new_snapshot),
                        unified_diff,
                    },
                    Err(err) => HotReloadOutcome::ValidationFailed {
                        agent_diagnostic: format!(
                            "Failed saving MCP config to agent.toml: {err}. Prior config retained."
                        ),
                        preserved_toml: current.toml_text,
                    },
                }
            }
            Err(err) => HotReloadOutcome::ValidationFailed {
                agent_diagnostic: format!(
                    "MCP JSON HOT-RELOAD VALIDATION FAILED:\n{err}\n\nYour edit to `mcp.json` was NOT applied and the prior valid MCP configuration remains active. Ensure valid JSON matching `{{\"mcpServers\": {{ \"<id>\": {{ \"command\": \"...\", \"args\": [...] }} }}}}`."
                ),
                preserved_toml: current.toml_text,
            },
        }
    }

    /// Persists an `[a] Always allow prefix` approval rule into `[permissions.<tool>]` in the
    /// active user `agent.toml` and immediately hot-reloads the snapshot (`L132.B.1`).
    ///
    /// # Errors
    /// Returns [`ConfigError`] if TOML serialization, validation, or disk persistence fails.
    pub fn persist_always_allow_prefix(
        &self,
        tool_name: &str,
        prefix_or_pattern: &str,
    ) -> Result<HotReloadOutcome, ConfigError> {
        let pattern = derive_always_allow_prefix(prefix_or_pattern);
        self.persist_permission_rule(
            tool_name,
            &pattern,
            crate::agent_profiles::PermissionRuleDecision::Allow,
        )
    }

    /// Persists a glob rule (`pattern -> decision`) under `[permissions.<tool>]` in the user's
    /// `agent.toml` and hot-reloads the configuration (`L132.B.1`).
    ///
    /// # Errors
    /// Returns [`ConfigError`] if validation or persistence fails.
    pub fn persist_permission_rule(
        &self,
        tool_name: &str,
        pattern: &str,
        decision: crate::agent_profiles::PermissionRuleDecision,
    ) -> Result<HotReloadOutcome, ConfigError> {
        let clean_tool = tool_name.trim();
        let clean_pattern = pattern.trim();
        if clean_tool.is_empty() || clean_pattern.is_empty() {
            return Err(ConfigError::InvalidValue {
                key: "permissions".to_owned(),
                value: format!("{clean_tool}:{clean_pattern}"),
                expected: "non-empty tool name and glob pattern".to_owned(),
            });
        }
        let _mutation_guard = self.acquire_mutation_guard();
        let current = self.current_snapshot();
        let existing_user_text = match self.loader.store().read(crate::store::ConfigLayer::User)? {
            Some(doc) => doc.text,
            None => String::new(),
        };
        let mut doc = existing_user_text
            .parse::<toml_edit::DocumentMut>()
            .map_err(|err| ConfigError::TomlParse {
                file: None,
                message: err.to_string(),
            })?;
        if !doc
            .as_table()
            .get("permissions")
            .is_some_and(toml_edit::Item::is_table)
            && let Some(prev) = doc.as_table_mut().insert(
                "permissions",
                toml_edit::Item::Table(toml_edit::Table::new()),
            )
        {
            tracing::debug!(?prev, "replaced non-table permissions item in toml");
        }
        if let Some(perms_tbl) = doc
            .get_mut("permissions")
            .and_then(toml_edit::Item::as_table_mut)
        {
            if !perms_tbl
                .get(clean_tool)
                .is_some_and(toml_edit::Item::is_table)
                && let Some(prev) =
                    perms_tbl.insert(clean_tool, toml_edit::Item::Table(toml_edit::Table::new()))
            {
                tracing::debug!(
                    tool = %clean_tool,
                    ?prev,
                    "replaced non-table tool item in permissions toml"
                );
            }
            if let Some(tool_tbl) = perms_tbl
                .get_mut(clean_tool)
                .and_then(toml_edit::Item::as_table_mut)
                && let Some(prev) =
                    tool_tbl.insert(clean_pattern, toml_edit::value(decision.as_str()))
            {
                tracing::debug!(
                    tool = %clean_tool,
                    pattern = %clean_pattern,
                    ?prev,
                    "updated existing permission rule in toml"
                );
            }
        }
        let updated_user_toml = doc.to_string();
        // Validate the candidate user layer before persisting
        let validated_user = FlmConfig::from_toml(&updated_user_toml)?;
        validated_user.validate()?;
        self.loader
            .store()
            .write_atomic(crate::store::ConfigLayer::User, &updated_user_toml)?;
        let persisted_path = self.loader.user_config_location().unwrap_or_else(|err| {
            tracing::debug!(error = %err, "user_config_location fallback in persist_permission_rule");
            self.loader.store().describe().to_string()
        });
        let resolved = self.loader.load()?;
        let new_snapshot =
            resolved.overview_snapshot(&persisted_path, self.loader.store().describe())?;
        let unified_diff =
            compute_unified_diff("agent.toml", &current.toml_text, &new_snapshot.toml_text);
        self.commit_and_notify(new_snapshot.clone());
        Ok(HotReloadOutcome::Applied {
            snapshot: Box::new(new_snapshot),
            unified_diff,
        })
    }

    /// Applies a strongly-typed [`crate::patch::ConfigPatch`] to the configuration, hot-reloading
    /// the active snapshot.
    ///
    /// # Errors
    /// Returns [`ConfigError`] if patch application or persistence fails.
    pub fn apply_patch(
        &self,
        patch: &crate::patch::ConfigPatch,
    ) -> Result<ConfigOverviewSnapshot, ConfigError> {
        self.apply_patches(std::slice::from_ref(patch))
    }

    fn apply_patches_unlocked(
        &self,
        patches: &[crate::patch::ConfigPatch],
    ) -> Result<ConfigOverviewSnapshot, ConfigError> {
        let new_snapshot = self.loader.apply_patches(patches)?;
        self.commit_and_notify(new_snapshot.clone());
        Ok(new_snapshot)
    }

    /// Applies a sequence of [`crate::patch::ConfigPatch`]es in order, hot-reloading the active snapshot.
    ///
    /// # Errors
    /// Returns [`ConfigError`] if any patch is rejected or persistence fails.
    pub fn apply_patches(
        &self,
        patches: &[crate::patch::ConfigPatch],
    ) -> Result<ConfigOverviewSnapshot, ConfigError> {
        let _mutation_guard = self.acquire_mutation_guard();
        self.apply_patches_unlocked(patches)
    }

    /// Surgically removes a remote catalogue model entry by canonical ID from the persistent user
    /// layer (`agent.toml`) via [`crate::patch::ConfigPatch::RemoveRemoteCatalogueModel`] under
    /// `mutation_lock`, returning `(removed, snapshot)`.
    ///
    /// If no matching entry exists in the persistent user layer, returns `Ok((false, current_snapshot))`
    /// without rewriting `agent.toml` or copying transient layers (`agent.local.toml`, env).
    ///
    /// # Errors
    /// Returns [`ConfigError`] if `id` is blank or persisting the updated configuration fails.
    pub fn remove_remote_catalogue_model(
        &self,
        id: &str,
    ) -> Result<(bool, ConfigOverviewSnapshot), ConfigError> {
        let trimmed = id.trim();
        if trimmed.is_empty() {
            return Err(ConfigError::InvalidValue {
                key: "model_tiers.remote_models.id".to_owned(),
                value: id.to_owned(),
                expected: "non-empty remote catalogue model identifier".to_owned(),
            });
        }
        let _mutation_guard = self.acquire_mutation_guard();
        let persistent_cfg = self.loader.load_persistent_user_config_for_patch();
        let exists_in_persistent = persistent_cfg
            .model_tiers
            .remote_models
            .iter()
            .any(|r| r.resolved_id().eq_ignore_ascii_case(trimmed));
        if !exists_in_persistent {
            return Ok((false, self.current_snapshot()));
        }
        let patch = crate::patch::ConfigPatch::RemoveRemoteCatalogueModel {
            id: trimmed.to_owned(),
        };
        let new_snapshot = self.apply_patches_unlocked(std::slice::from_ref(&patch))?;
        Ok((true, new_snapshot))
    }

    /// Validates, persists, and hot-reloads an updated [`FlmConfig`] snapshot.
    ///
    /// # Errors
    /// Returns [`ConfigError`] if validation, persistence, or snapshot construction fails.
    pub fn commit_updated_config(
        &self,
        updated_cfg: &FlmConfig,
    ) -> Result<ConfigOverviewSnapshot, ConfigError> {
        let _mutation_guard = self.acquire_mutation_guard();
        let persisted_path = self.loader.save_user_config(updated_cfg)?;
        let resolved = self.loader.load()?;
        let new_snapshot =
            resolved.overview_snapshot(&persisted_path, self.loader.store().describe())?;
        self.commit_and_notify(new_snapshot.clone());
        Ok(new_snapshot)
    }
}

fn push_prefixed_line(out: &mut String, prefix: char, line: &str) {
    out.push(prefix);
    out.push_str(line);
    out.push('\n');
}

/// Number of lines scanned ahead on each side when re-synchronising after a divergence.
const DIFF_RESYNC_LOOKAHEAD_LINES: usize = 8;

/// Bounds the diff walk against pathological inputs, as a multiple of the longer side.
const DIFF_WALK_ITERATION_BUDGET_FACTOR: usize = 4;

/// Finds the nearest pair of equal lines at or after `(i, j)` within the lookahead window.
///
/// Candidates are ranked by combined distance `di + dj` first, then by how balanced they
/// are, then by position -- so the walk resynchronises on the nearest diagonal. Scanning
/// `di` in an outer loop and taking the first hit (as this once did) is biased towards
/// large `dj`: it reports a one-line substitution as several added lines followed by
/// several removed ones, which is exactly the noise an agent then tries to "fix".
fn find_resync_anchor(
    old_lines: &[&str],
    new_lines: &[&str],
    i: usize,
    j: usize,
) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize, usize, usize)> = None;
    for di in 0..DIFF_RESYNC_LOOKAHEAD_LINES {
        for dj in 0..DIFF_RESYNC_LOOKAHEAD_LINES {
            let (Some(&old_cand), Some(&new_cand)) = (old_lines.get(i + di), new_lines.get(j + dj))
            else {
                continue;
            };
            if old_cand != new_cand {
                continue;
            }
            let ranked = (di.saturating_add(dj), di.abs_diff(dj), di, dj);
            if best.is_none_or(|current| ranked < current) {
                best = Some(ranked);
            }
        }
    }
    best.map(|(_, _, di, dj)| (i.saturating_add(di), j.saturating_add(dj)))
}

/// Computes a clean, deterministic unified diff between `old_text` and `new_text` for any file edit.
#[must_use]
pub fn compute_unified_diff(file_path: &str, old_text: &str, new_text: &str) -> String {
    let old_lines: Vec<&str> = old_text.lines().collect();
    let new_lines: Vec<&str> = new_text.lines().collect();

    let mut out = format!("--- a/{file_path}\n+++ b/{file_path}\n");

    if old_text == new_text {
        return out;
    }

    let header = format!("@@ -1,{} +1,{} @@\n", old_lines.len(), new_lines.len());
    out.push_str(&header);

    // Greedy line walk that re-synchronises on the nearest matching diagonal.
    let max_len = old_lines.len().max(new_lines.len());
    let mut i = 0;
    let mut j = 0;
    while i < old_lines.len() || j < new_lines.len() {
        if let (Some(&old_line), Some(&new_line)) = (old_lines.get(i), new_lines.get(j))
            && old_line == new_line
        {
            push_prefixed_line(&mut out, ' ', old_line);
            i += 1;
            j += 1;
        } else if let Some((mo, mn)) = find_resync_anchor(&old_lines, &new_lines, i, j) {
            while i < mo {
                if let Some(&old_line) = old_lines.get(i) {
                    push_prefixed_line(&mut out, '-', old_line);
                }
                i += 1;
            }
            while j < mn {
                if let Some(&new_line) = new_lines.get(j) {
                    push_prefixed_line(&mut out, '+', new_line);
                }
                j += 1;
            }
        } else {
            if let Some(&old_line) = old_lines.get(i) {
                push_prefixed_line(&mut out, '-', old_line);
                i += 1;
            }
            if let Some(&new_line) = new_lines.get(j) {
                push_prefixed_line(&mut out, '+', new_line);
                j += 1;
            }
        }
        if i + j > max_len.saturating_mul(DIFF_WALK_ITERATION_BUDGET_FACTOR) {
            break;
        }
    }

    out
}

/// Derives a safe glob prefix pattern (`"cargo test*"`) from a command or resource string
/// when the user selects `[a] Always allow prefix` (`L132.B.1`).
#[must_use]
pub fn derive_always_allow_prefix(command_or_input: &str) -> String {
    let trimmed = command_or_input.trim();
    if trimmed.is_empty() {
        return "*".to_owned();
    }
    if trimmed.contains('*') || trimmed.contains('?') {
        return trimmed.to_owned();
    }
    let tokens: Vec<&str> = trimmed.split_whitespace().collect();
    if let [first, second, ..] = tokens.as_slice()
        && matches!(
            *first,
            "cargo"
                | "git"
                | "npm"
                | "pnpm"
                | "yarn"
                | "flutter"
                | "dart"
                | "python"
                | "python3"
                | "go"
                | "kubectl"
                | "docker"
        )
    {
        format!("{first} {second}*")
    } else if let Some(first) = tokens.first() {
        format!("{first}*")
    } else {
        format!("{trimmed}*")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hot_reload_valid_and_invalid_agent_edits() -> Result<(), Box<dyn std::error::Error>> {
        let temp_dir = tempfile::tempdir()?;
        let user_toml_path = temp_dir.path().join("agent.toml");
        let loader =
            ConfigLoader::from_layer_paths(crate::store::LayerPaths::user_only(user_toml_path))
                .with_env_prefix(None);

        let engine = HotReloadConfigEngine::new(loader)?;

        // 1. Valid edit: disable `calculator` tool
        let mut new_cfg = engine.current_snapshot().config;
        new_cfg.tools.set_tool_enabled("calculator", false);
        let valid_toml = new_cfg.to_toml()?;

        let outcome = engine.apply_agent_toml_edit(&valid_toml);
        match outcome {
            HotReloadOutcome::Applied {
                snapshot,
                unified_diff,
            } => {
                assert!(!snapshot.config.tools.is_tool_enabled("calculator"));
                assert!(unified_diff.contains("+calculator = false"));
            }
            other => panic!("expected Applied, got {other:?}"),
        }

        // 2. Invalid edit: unknown field or syntax error
        let invalid_toml = "schema_version = 1\n[unknown_section]\nfoo = 'bar'\n";
        let bad_outcome = engine.apply_agent_toml_edit(invalid_toml);
        match bad_outcome {
            HotReloadOutcome::ValidationFailed {
                agent_diagnostic,
                preserved_toml,
            } => {
                assert!(agent_diagnostic.contains("CONFIG HOT-RELOAD VALIDATION FAILED"));
                assert!(preserved_toml.contains("calculator = false"));
                // Verify prior valid state is still active
                assert!(
                    !engine
                        .current_snapshot()
                        .config
                        .tools
                        .is_tool_enabled("calculator")
                );
            }
            other => panic!("expected ValidationFailed, got {other:?}"),
        }
        Ok(())
    }

    /// Counts the `+` and `-` body lines of a unified diff, ignoring the `---`/`+++` header.
    fn count_diff_body(diff: &str) -> (usize, usize) {
        diff.lines()
            .skip_while(|line| line.starts_with("--- ") || line.starts_with("+++ "))
            .filter(|line| !line.starts_with("@@"))
            .fold((0, 0), |(added, removed), line| {
                match line.as_bytes().first() {
                    Some(b'+') => (added + 1, removed),
                    Some(b'-') => (added, removed + 1),
                    _ => (added, removed),
                }
            })
    }

    const DIFF_SUBJECT_PATH: &str = "subject.rs";

    /// Three structurally identical blocks; only the middle statement changes.
    ///
    /// This is the shape that defeated the old `di`-major anchor scan: the replacement
    /// text reappears further down the file, so the scan resynchronised on the *third*
    /// block and reported three added and three removed lines for a one-line edit.
    #[test]
    fn test_unified_diff_of_repeated_blocks_reports_one_line_changed() {
        let old_text = concat!(
            "fn a() {\n",
            "    return ok();\n",
            "}\n",
            "fn b() {\n",
            "    return ok();\n",
            "}\n",
            "fn c() {\n",
            "    return ok();\n",
            "}\n",
        );
        let new_text = old_text.replacen("fn b() {\n    return ok();", "fn b() {\n    ok()", 1);

        let diff = compute_unified_diff(DIFF_SUBJECT_PATH, old_text, &new_text);
        assert_eq!(
            count_diff_body(&diff),
            (1, 1),
            "a one-line substitution must diff as one line, got:\n{diff}"
        );
    }

    #[test]
    fn test_unified_diff_of_single_substitution() {
        let diff = compute_unified_diff(
            DIFF_SUBJECT_PATH,
            "alpha\nbeta\ngamma\n",
            "alpha\nBETA\ngamma\n",
        );
        assert_eq!(count_diff_body(&diff), (1, 1), "got:\n{diff}");
        assert!(diff.contains("-beta\n"), "got:\n{diff}");
        assert!(diff.contains("+BETA\n"), "got:\n{diff}");
    }

    #[test]
    fn test_unified_diff_of_pure_insertion() {
        let diff =
            compute_unified_diff(DIFF_SUBJECT_PATH, "alpha\ngamma\n", "alpha\nbeta\ngamma\n");
        assert_eq!(count_diff_body(&diff), (1, 0), "got:\n{diff}");
    }

    #[test]
    fn test_unified_diff_of_pure_deletion() {
        let diff =
            compute_unified_diff(DIFF_SUBJECT_PATH, "alpha\nbeta\ngamma\n", "alpha\ngamma\n");
        assert_eq!(count_diff_body(&diff), (0, 1), "got:\n{diff}");
    }

    #[test]
    fn test_unified_diff_of_identical_text_has_no_body() {
        let text = "alpha\nbeta\n";
        let diff = compute_unified_diff(DIFF_SUBJECT_PATH, text, text);
        assert_eq!(count_diff_body(&diff), (0, 0), "got:\n{diff}");
        assert!(
            !diff.contains("@@"),
            "an unchanged file needs no hunk, got:\n{diff}"
        );
    }

    #[test]
    fn test_unified_diff_of_multi_line_block_replacement() {
        let old_text = "head\nold_one\nold_two\ntail\n";
        let new_text = "head\nnew_one\nnew_two\ntail\n";
        let diff = compute_unified_diff(DIFF_SUBJECT_PATH, old_text, new_text);
        assert_eq!(count_diff_body(&diff), (2, 2), "got:\n{diff}");
    }

    #[test]
    fn test_unified_diff_beyond_lookahead_window_still_terminates() {
        // A divergence wider than the lookahead window falls back to one-for-one
        // substitution rather than scanning the rest of the file.
        use std::fmt::Write as _;
        let old = (0..40).fold(String::new(), |mut acc, n| {
            assert!(writeln!(acc, "old line {n}").is_ok());
            acc
        });
        let new = (0..40).fold(String::new(), |mut acc, n| {
            assert!(writeln!(acc, "new line {n}").is_ok());
            acc
        });
        let diff = compute_unified_diff(DIFF_SUBJECT_PATH, &old, &new);
        let (added, removed) = count_diff_body(&diff);
        assert!(added > 0 && removed > 0, "got:\n{diff}");
    }

    #[test]
    fn test_persist_permission_rule_preserves_user_comments()
    -> Result<(), Box<dyn std::error::Error>> {
        let temp_dir = tempfile::tempdir()?;
        let user_toml_path = temp_dir.path().join("agent.toml");
        let initial_toml = concat!(
            "# Top-level user comment in agent.toml\n",
            "schema_version = 1\n\n",
            "[sampling]\n",
            "# Keep sampling comment intact\n",
            "temperature = 0.65\n",
        );
        std::fs::write(&user_toml_path, initial_toml)?;

        let loader = ConfigLoader::from_layer_paths(crate::store::LayerPaths::user_only(
            user_toml_path.clone(),
        ))
        .with_env_prefix(None);
        let engine = HotReloadConfigEngine::new(loader)?;

        let outcome = engine.persist_permission_rule(
            "shell",
            "cargo test*",
            crate::agent_profiles::PermissionRuleDecision::Allow,
        )?;
        match outcome {
            HotReloadOutcome::Applied { snapshot, .. } => {
                assert_eq!(
                    snapshot
                        .config
                        .permissions
                        .tools
                        .get("shell")
                        .and_then(|t| t.rules.get("cargo test*")),
                    Some(&crate::agent_profiles::PermissionRuleDecision::Allow)
                );
            }
            other => panic!("expected Applied, got {other:?}"),
        }

        let persisted = std::fs::read_to_string(&user_toml_path)?;
        assert!(
            persisted.contains("# Top-level user comment in agent.toml"),
            "top-level comment was lost:\n{persisted}"
        );
        assert!(
            persisted.contains("# Keep sampling comment intact"),
            "section comment was lost:\n{persisted}"
        );
        assert!(persisted.contains("cargo test*"));
        Ok(())
    }
}
