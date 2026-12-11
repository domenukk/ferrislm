#![forbid(unsafe_code)]
//! Resilient configuration recovery and partial salvage for corrupted `agent.toml`,
//! `.bak.{1..3}` backups, and `mcp.json` files (`docs/design/persistence_and_resume.md` §2.2).
//!
//! When a configuration file is truncated on copy, contains syntax errors, merge conflict
//! markers, or has an invalid/unknown field in one section, [`ConfigLoader::load_with_recovery`]
//! quarantines the broken file (`<path>.corrupt`), restores any valid baseline from
//! `agent.toml.bak.{1..3}`, and salvages every valid section and individual `key = value` pair
//! from the corrupted document so the user loses as little configuration as possible.

use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use serde::{Deserialize, Serialize};

use crate::{
    error::ConfigError,
    precedence::{ConfigLoader, ResolvedConfig, discover_workspace_files, find_project_root},
    provenance::{ConfigLayer, ProvenanceTracker},
    schema::FlmConfig,
    store::{CONFIG_BACKUP_SUFFIX, USER_CONFIG_BACKUP_COUNT, atomic_write_file},
};

/// Suffix used when quarantining a corrupted configuration file on disk.
pub const CONFIG_CORRUPT_QUARANTINE_SUFFIX: &str = ".corrupt";

static QUARANTINE_SEQ: AtomicU64 = AtomicU64::new(1);

/// Structured diagnostic report emitted when a configuration layer or `mcp.json` is recovered
/// from corruption or backup.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfigRecoveryReport {
    /// Precedence layer where the corruption occurred.
    pub layer: ConfigLayer,
    /// Path or URI of the corrupted document.
    pub corrupted_path: String,
    /// Path where the raw corrupted bytes were quarantined, if backed by the filesystem.
    pub quarantined_path: Option<String>,
    /// Path of the `.bak.N` backup used as a baseline before applying salvaged keys, if any.
    pub restored_from_backup: Option<String>,
    /// Dotted keys (`section.key` or `mcp.servers.<id>`) successfully salvaged from the broken file.
    pub salvaged_keys: Vec<String>,
    /// Unparseable lines or invalid keys that had to be skipped during salvage.
    pub dropped_fragments: Vec<String>,
    /// Original strict validation or parse error message.
    pub original_error: String,
}

/// Quarantines a corrupted filesystem config file to `<path>.corrupt` (or `<path>.corrupt.<seq>`)
/// without deleting the original until a healed version is written.
#[must_use]
pub fn quarantine_corrupted_file(path: &Path, raw_text: &str) -> Option<PathBuf> {
    if !path.exists() {
        return None;
    }
    let primary_corrupt = {
        let mut s = path.as_os_str().to_owned();
        s.push(CONFIG_CORRUPT_QUARANTINE_SUFFIX);
        PathBuf::from(s)
    };
    match fs::read_to_string(&primary_corrupt) {
        Ok(existing) if existing == raw_text => return Some(primary_corrupt),
        Ok(_other) => {}
        Err(err) => {
            tracing::trace!(
                path = %primary_corrupt.display(),
                error = %err,
                "existing quarantine copy not present or unreadable"
            );
        }
    }
    let target = if primary_corrupt.exists() {
        let seq = QUARANTINE_SEQ.fetch_add(1, Ordering::Relaxed);
        let mut s = path.as_os_str().to_owned();
        s.push(format!("{CONFIG_CORRUPT_QUARANTINE_SUFFIX}.{seq}"));
        PathBuf::from(s)
    } else {
        primary_corrupt
    };
    match atomic_write_file(&target, raw_text.as_bytes()) {
        Ok(()) => Some(target),
        Err(err) => {
            tracing::warn!(
                path = %target.display(),
                error = %err,
                "failed writing quarantined config copy"
            );
            None
        }
    }
}

/// Attempts to parse `raw_toml` into a `toml::Table`, stripping broken lines if syntax errors
/// (such as truncated EOF on copy or conflict markers) prevent whole-document parsing.
#[must_use]
pub fn parse_or_salvage_toml_table(
    raw_toml: &str,
    dropped_fragments: &mut Vec<String>,
) -> toml::Table {
    match toml::from_str::<toml::Table>(raw_toml) {
        Ok(table) => return table,
        Err(err) => {
            tracing::warn!(
                error = %err,
                "whole-document TOML parse failed; falling back to line-by-line section salvage"
            );
        }
    }

    // Section-aware line-by-line reconstruction: supports duplicate `[section]` headers and
    // duplicate keys (e.g. git merge conflicts where both `HEAD` and `branch` blocks exist),
    // later valid lines winning per key without losing section context.
    let mut out = toml::Table::new();
    let mut current_path: Vec<String> = Vec::new();

    for raw_line in raw_toml.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed.starts_with("<<<<<<<")
            || trimmed.starts_with("=======")
            || trimmed.starts_with(">>>>>>>")
            || raw_line.contains('\0')
        {
            tracing::warn!(
                line = trimmed,
                "dropping conflict marker or NUL-corrupted TOML line"
            );
            dropped_fragments.push(trimmed.to_owned());
            continue;
        }

        if trimmed.starts_with('[') && !trimmed.starts_with("[[") {
            if let Some(end_bracket) = trimmed.find(']') {
                let header_body = trimmed[1..end_bracket].trim();
                let parts: Vec<String> = header_body
                    .split('.')
                    .map(|p| p.trim().trim_matches('"').trim_matches('\'').to_owned())
                    .filter(|p| !p.is_empty())
                    .collect();
                if !parts.is_empty() && parts.iter().all(|p| !p.contains([' ', '[', ']'])) {
                    current_path = parts;
                    continue;
                }
            }
            tracing::warn!(line = trimmed, "dropping malformed TOML section header");
            dropped_fragments.push(trimmed.to_owned());
            continue;
        }

        match toml::from_str::<toml::Table>(trimmed) {
            Ok(kv_table) => {
                for (k, v) in kv_table {
                    insert_nested_kv(&mut out, &current_path, k, v);
                }
            }
            Err(err) => {
                tracing::debug!(line = trimmed, error = %err, "dropping unparseable TOML line during salvage");
                dropped_fragments.push(trimmed.to_owned());
            }
        }
    }

    out
}

fn insert_nested_kv(root: &mut toml::Table, path: &[String], key: String, val: toml::Value) {
    let Some((first, rest)) = path.split_first() else {
        root.insert(key, val);
        return;
    };
    let entry = root
        .entry(first.clone())
        .or_insert_with(|| toml::Value::Table(toml::Table::new()));
    if !entry.is_table() {
        *entry = toml::Value::Table(toml::Table::new());
    }
    if let Some(sub) = entry.as_table_mut() {
        insert_nested_kv(sub, rest, key, val);
    }
}

struct SalvageContext<'a> {
    source: &'a str,
    layer: ConfigLayer,
    config: &'a mut FlmConfig,
    provenance: &'a mut ProvenanceTracker,
    salvaged_keys: &'a mut Vec<String>,
    dropped_fragments: &'a mut Vec<String>,
}

impl SalvageContext<'_> {
    fn try_merge_table(&mut self, tbl: &toml::Table) -> bool {
        match toml::to_string(tbl) {
            Ok(serialized) => match super::precedence::merge_layer_strict(
                &serialized,
                self.source,
                self.layer,
                self.config,
                self.provenance,
            ) {
                Ok(()) => true,
                Err(err) => {
                    tracing::debug!(source = self.source, error = %err, "subtable failed strict merge; descending into individual keys");
                    false
                }
            },
            Err(err) => {
                tracing::debug!(source = self.source, error = %err, "failed serializing TOML subtable during salvage");
                false
            }
        }
    }
}

/// Salvages every valid section and key-value assignment from `raw_toml` into `config` and `provenance`.
pub fn salvage_toml_into_config(
    raw_toml: &str,
    source: &str,
    layer: ConfigLayer,
    config: &mut FlmConfig,
    provenance: &mut ProvenanceTracker,
    salvaged_keys: &mut Vec<String>,
    dropped_fragments: &mut Vec<String>,
) {
    // Fast path: whole document is valid.
    match super::precedence::merge_layer_strict(raw_toml, source, layer, config, provenance) {
        Ok(()) => {
            match toml::from_str::<toml::Table>(raw_toml) {
                Ok(tbl) => {
                    for k in tbl.keys() {
                        salvaged_keys.push(k.clone());
                    }
                }
                Err(err) => {
                    tracing::debug!(source, error = %err, "unexpected TOML table parse failure after merge_layer_strict");
                }
            }
            return;
        }
        Err(err) => {
            tracing::warn!(source, layer = %layer, error = %err, "strict config merge failed; starting granular TOML salvage");
        }
    }

    let root_table = parse_or_salvage_toml_table(raw_toml, dropped_fragments);
    let mut ctx = SalvageContext {
        source,
        layer,
        config,
        provenance,
        salvaged_keys,
        dropped_fragments,
    };

    for (top_key, top_val) in &root_table {
        // Build a single-entry top-level table and try merging it as a unit.
        let mut single_top = toml::Table::new();
        single_top.insert(top_key.clone(), top_val.clone());
        if ctx.try_merge_table(&single_top) {
            ctx.salvaged_keys.push(top_key.clone());
            continue;
        }

        // If `top_val` is a table (e.g. `[session]`, `[sampling]`, `[ext]`, `[mcp]`, `[backends]`),
        // salvage each child key or nested subtable individually!
        if let toml::Value::Table(sub_table) = top_val {
            salvage_subtable_entries(top_key, sub_table, &mut ctx);
        } else if let toml::Value::Array(items) = top_val {
            salvage_array_entries(top_key, items, &mut ctx);
        } else {
            ctx.dropped_fragments.push(format!("{top_key} = {top_val}"));
        }
    }
}

fn salvage_array_entries(top_key: &str, items: &[toml::Value], ctx: &mut SalvageContext<'_>) {
    let mut valid_items = Vec::new();
    for item in items {
        let mut probe_arr = valid_items.clone();
        probe_arr.push(item.clone());
        let mut probe_top = toml::Table::new();
        probe_top.insert(top_key.to_owned(), toml::Value::Array(probe_arr.clone()));
        let mut probe_cfg = ctx.config.clone();
        let mut probe_prov = ctx.provenance.clone();
        let probe_ok = match toml::to_string(&probe_top) {
            Ok(probe_toml) => match super::precedence::merge_layer_strict(
                &probe_toml,
                ctx.source,
                ctx.layer,
                &mut probe_cfg,
                &mut probe_prov,
            ) {
                Ok(()) => true,
                Err(err) => {
                    tracing::warn!(source = ctx.source, key = %top_key, error = %err, "dropping invalid array element during TOML salvage");
                    false
                }
            },
            Err(err) => {
                tracing::warn!(source = ctx.source, key = %top_key, error = %err, "failed serializing array element during TOML salvage");
                false
            }
        };
        if probe_ok {
            valid_items = probe_arr;
        } else {
            ctx.dropped_fragments.push(format!("{top_key}[item]"));
        }
    }
    if !valid_items.is_empty() {
        let mut final_top = toml::Table::new();
        final_top.insert(top_key.to_owned(), toml::Value::Array(valid_items));
        if ctx.try_merge_table(&final_top) {
            ctx.salvaged_keys.push(top_key.to_owned());
        }
    }
}

fn salvage_subtable_entries(
    section_name: &str,
    sub_table: &toml::Table,
    ctx: &mut SalvageContext<'_>,
) {
    for (child_key, child_val) in sub_table {
        let mut child_tbl = toml::Table::new();
        child_tbl.insert(child_key.clone(), child_val.clone());
        let mut wrapper = toml::Table::new();
        wrapper.insert(section_name.to_owned(), toml::Value::Table(child_tbl));

        if ctx.try_merge_table(&wrapper) {
            ctx.salvaged_keys
                .push(format!("{section_name}.{child_key}"));
            continue;
        }

        // Handle 2nd-level nested tables like `[backends.local]`, `[mcp.servers.<id>]`, `[tools.enabled_tools]`.
        if let toml::Value::Table(grandchild_table) = child_val {
            for (gk, gv) in grandchild_table {
                let mut g_tbl = toml::Table::new();
                g_tbl.insert(gk.clone(), gv.clone());
                let mut c_tbl = toml::Table::new();
                c_tbl.insert(child_key.clone(), toml::Value::Table(g_tbl));
                let mut top_tbl = toml::Table::new();
                top_tbl.insert(section_name.to_owned(), toml::Value::Table(c_tbl));
                if ctx.try_merge_table(&top_tbl) {
                    ctx.salvaged_keys
                        .push(format!("{section_name}.{child_key}.{gk}"));
                } else {
                    ctx.dropped_fragments
                        .push(format!("{section_name}.{child_key}.{gk}"));
                }
            }
        } else {
            ctx.dropped_fragments
                .push(format!("{section_name}.{child_key}"));
        }
    }
}

/// Recovers a corrupted configuration layer by:
/// 1. Quarantining the broken file (`<path>.corrupt`),
/// 2. Loading the newest valid `.bak.1..3` backup as baseline (if on disk),
/// 3. Overlaying every valid section/key salvaged from `raw_text`,
/// 4. Healing the user config file on disk if writable.
pub fn recover_corrupted_layer(
    raw_text: &str,
    source: &str,
    layer: ConfigLayer,
    original_err: &ConfigError,
    config: &mut FlmConfig,
    provenance: &mut ProvenanceTracker,
    heal_on_disk: bool,
) -> ConfigRecoveryReport {
    let source_path = Path::new(source);
    let quarantined = if source_path.exists() {
        quarantine_corrupted_file(source_path, raw_text).map(|p| p.to_string_lossy().into_owned())
    } else {
        None
    };

    let mut restored_from_backup = None;
    if source_path.exists() {
        for idx in 1..=USER_CONFIG_BACKUP_COUNT {
            let mut bname = source_path.as_os_str().to_owned();
            bname.push(format!("{CONFIG_BACKUP_SUFFIX}.{idx}"));
            let backup_path = PathBuf::from(bname);
            if backup_path.is_file()
                && let Ok(bak_text) = fs::read_to_string(&backup_path)
            {
                let bak_source = backup_path.to_string_lossy().into_owned();
                match super::precedence::merge_layer_strict(
                    &bak_text,
                    &bak_source,
                    layer,
                    config,
                    provenance,
                ) {
                    Ok(()) => {
                        restored_from_backup = Some(bak_source);
                        break;
                    }
                    Err(err) => {
                        tracing::warn!(
                            backup = %bak_source,
                            error = %err,
                            "backup config file was also corrupted; trying next backup"
                        );
                    }
                }
            }
        }
    }

    let mut salvaged_keys = Vec::new();
    let mut dropped_fragments = Vec::new();
    salvage_toml_into_config(
        raw_text,
        source,
        layer,
        config,
        provenance,
        &mut salvaged_keys,
        &mut dropped_fragments,
    );

    if heal_on_disk
        && layer == ConfigLayer::User
        && source_path.exists()
        && let Ok(healed_toml) = config.to_toml()
        && let Err(err) = atomic_write_file(source_path, healed_toml.as_bytes())
    {
        tracing::warn!(
            path = %source_path.display(),
            error = %err,
            "failed healing user agent.toml after recovery"
        );
    }

    let report = ConfigRecoveryReport {
        layer,
        corrupted_path: source.to_owned(),
        quarantined_path: quarantined,
        restored_from_backup,
        salvaged_keys,
        dropped_fragments,
        original_error: original_err.to_string(),
    };
    tracing::warn!(
        layer = %report.layer,
        corrupted_path = %report.corrupted_path,
        quarantined_path = ?report.quarantined_path,
        restored_from_backup = ?report.restored_from_backup,
        salvaged_count = report.salvaged_keys.len(),
        dropped_count = report.dropped_fragments.len(),
        "Recovered configuration layer from corruption"
    );
    report
}

/// Salvages individual valid server entries from a corrupted or partially invalid `mcp.json`.
pub fn salvage_mcp_json_content(
    raw_json: &str,
    source: &str,
    original_err: &ConfigError,
    config: &mut FlmConfig,
    provenance: &mut ProvenanceTracker,
) -> ConfigRecoveryReport {
    let source_path = Path::new(source);
    let quarantined = if source_path.exists() {
        quarantine_corrupted_file(source_path, raw_json).map(|p| p.to_string_lossy().into_owned())
    } else {
        None
    };

    let mut salvaged_keys = Vec::new();
    let mut dropped_fragments = Vec::new();

    match serde_json::from_str::<serde_json::Value>(raw_json) {
        Ok(val) => {
            if let Some(servers_obj) = val.get("mcpServers").and_then(serde_json::Value::as_object)
            {
                #[derive(Serialize)]
                struct SingleMcpServersDoc<'a> {
                    #[serde(rename = "mcpServers")]
                    mcp_servers: std::collections::BTreeMap<&'a str, &'a serde_json::Value>,
                }

                for (srv_id, srv_val) in servers_obj {
                    let single = SingleMcpServersDoc {
                        mcp_servers: std::collections::BTreeMap::from([(srv_id.as_str(), srv_val)]),
                    };
                    match serde_json::to_string(&single) {
                        Ok(single_str) => match config.mcp.import_mcp_json(&single_str) {
                            Ok(_count) => salvaged_keys.push(format!("mcp.servers.{srv_id}")),
                            Err(err) => {
                                tracing::warn!(
                                    source,
                                    server_id = %srv_id,
                                    error = %err,
                                    "dropping invalid MCP server entry during mcp.json salvage"
                                );
                                dropped_fragments.push(format!("mcp.servers.{srv_id}"));
                            }
                        },
                        Err(err) => {
                            tracing::warn!(
                                source,
                                server_id = %srv_id,
                                error = %err,
                                "failed serializing single MCP server entry during salvage"
                            );
                            dropped_fragments.push(format!("mcp.servers.{srv_id}"));
                        }
                    }
                }
            } else {
                tracing::warn!(
                    source,
                    "mcp.json missing valid mcpServers object during salvage"
                );
                dropped_fragments.push("mcp.json".to_owned());
            }
        }
        Err(err) => {
            tracing::warn!(source, error = %err, "mcp.json is not valid JSON; quarantining and skipping");
            dropped_fragments.push("mcp.json".to_owned());
        }
    }

    if !salvaged_keys.is_empty() {
        provenance.record("mcp.servers", ConfigLayer::Workspace, Some(source));
    }

    ConfigRecoveryReport {
        layer: ConfigLayer::Workspace,
        corrupted_path: source.to_owned(),
        quarantined_path: quarantined,
        restored_from_backup: None,
        salvaged_keys,
        dropped_fragments,
        original_error: original_err.to_string(),
    }
}

impl ConfigLoader {
    /// Loads configuration across all precedence layers, automatically recovering from corrupted
    /// `agent.toml`, `.bak.{1..3}`, or `mcp.json` files without losing valid settings.
    ///
    /// Returns the resolved configuration together with any [`ConfigRecoveryReport`]s generated.
    ///
    /// # Errors
    /// Returns [`ConfigError`] only if an unrecoverable environment/CLI/conversation-narrowing
    /// invariant fails.
    pub fn load_with_recovery(
        &self,
    ) -> Result<(ResolvedConfig, Vec<ConfigRecoveryReport>), ConfigError> {
        match self.load() {
            Ok(clean) => Ok((clean, Vec::new())),
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "strict ConfigLoader::load failed; invoking load_recovering_layers"
                );
                Ok(self.load_recovering_layers(true))
            }
        }
    }

    fn salvage_persistent_store_layer(
        &self,
        layer: ConfigLayer,
        config: &mut FlmConfig,
        provenance: &mut ProvenanceTracker,
        reports: &mut Vec<ConfigRecoveryReport>,
        heal_on_disk: bool,
    ) {
        match self.store().read(layer) {
            Ok(Some(doc)) => {
                if let Err(err) = super::precedence::merge_layer_strict(
                    &doc.text,
                    &doc.source,
                    layer,
                    config,
                    provenance,
                ) {
                    let rep = recover_corrupted_layer(
                        &doc.text,
                        &doc.source,
                        layer,
                        &err,
                        config,
                        provenance,
                        heal_on_disk,
                    );
                    reports.push(rep);
                }
            }
            Ok(None) => {}
            Err(err) => {
                tracing::warn!(layer = %layer, error = %err, "config store read error; continuing with defaults");
            }
        }
    }

    /// Salvages ONLY the persistent `[ConfigLayer::System, ConfigLayer::User]` layers without
    /// touching workspace files (`.flm/agent.toml`, `.flm/agent.local.toml`, `.flm/mcp.json`),
    /// `FLM_*` environment variables, CLI flags, or conversation overrides.
    pub(crate) fn load_recovering_persistent_layers(
        &self,
        heal_on_disk: bool,
    ) -> (FlmConfig, ProvenanceTracker, Vec<ConfigRecoveryReport>) {
        let mut config = FlmConfig::default();
        let mut provenance = ProvenanceTracker::new();
        let mut reports = Vec::new();

        Self::record_all_defaults(&mut provenance);
        self.salvage_persistent_store_layer(
            ConfigLayer::System,
            &mut config,
            &mut provenance,
            &mut reports,
            heal_on_disk,
        );
        let system_baseline = config.clone();
        self.salvage_persistent_store_layer(
            ConfigLayer::User,
            &mut config,
            &mut provenance,
            &mut reports,
            heal_on_disk,
        );

        if let Err(err) = config.validate() {
            tracing::warn!(
                error = %err,
                "post-salvage persistent config validation failed; restoring system baseline"
            );
            config = system_baseline;
            if let Err(fallback_err) = config.validate() {
                tracing::warn!(
                    error = %fallback_err,
                    "system baseline also failed validation; resetting persistent salvage to defaults"
                );
                config = FlmConfig::default();
            }
        }

        (config, provenance, reports)
    }

    /// Salvages ONLY [`ConfigLayer::User`] onto built-in defaults (excluding `System`, workspace,
    /// `agent.local.toml`, env, CLI, and conversation overrides) for healing or patching a
    /// user `agent.toml` layer without leaking transient or workspace-local secrets.
    #[must_use]
    pub fn salvage_user_layer_only_for_patch(&self) -> FlmConfig {
        let mut config = FlmConfig::default();
        let mut provenance = ProvenanceTracker::new();
        let mut reports = Vec::new();

        Self::record_all_defaults(&mut provenance);
        self.salvage_persistent_store_layer(
            ConfigLayer::User,
            &mut config,
            &mut provenance,
            &mut reports,
            false,
        );
        if let Err(err) = config.validate() {
            tracing::warn!(
                error = %err,
                "salvaged user-only layer failed validation; resetting to defaults before patch"
            );
            config = FlmConfig::default();
        }
        config
    }

    pub(crate) fn load_recovering_layers(
        &self,
        heal_on_disk: bool,
    ) -> (ResolvedConfig, Vec<ConfigRecoveryReport>) {
        let mut config = FlmConfig::default();
        let mut provenance = ProvenanceTracker::new();
        let mut reports = Vec::new();

        Self::record_all_defaults(&mut provenance);

        for layer in [ConfigLayer::System, ConfigLayer::User] {
            self.salvage_persistent_store_layer(
                layer,
                &mut config,
                &mut provenance,
                &mut reports,
                heal_on_disk,
            );
        }

        let workdir = self.effective_workdir();
        let trusted = self.is_workspace_trusted(&workdir);
        let pre_workspace_cfg = config.clone();
        let baseline = crate::workspace::WorkspaceSecurityBaseline::capture(&config);
        self.load_workspace_layer_with_recovery(
            &workdir,
            &mut config,
            &mut provenance,
            &mut reports,
            heal_on_disk,
        );
        baseline.clone().enforce(trusted, &mut config);

        if let Some(prefix) = self.env_prefix_ref()
            && let Err(err) = self.load_env_layer_into(prefix, &mut config, &mut provenance)
        {
            tracing::warn!(error = %err, "ignoring invalid FLM_* environment variable during config recovery");
        }

        if let Some(cli) = self.cli_overrides_ref() {
            Self::apply_cli_overrides_into(cli, &mut config, &mut provenance);
        }

        if let Some(conv) = self.conversation_override_ref()
            && let Err(err) =
                Self::apply_conversation_override_into(conv, &mut config, &mut provenance)
        {
            tracing::warn!(error = %err, "ignoring invalid conversation override during config recovery");
        }

        if let Err(err) = config.validate() {
            tracing::warn!(error = %err, "post-recovery config validation failed; restoring pre-workspace baseline");
            config = pre_workspace_cfg;
            baseline.clone().enforce(trusted, &mut config);
            if let Err(fallback_err) = config.validate() {
                tracing::warn!(error = %fallback_err, "pre-workspace config also failed validation; enforcing security baseline over defaults");
                config = FlmConfig::default();
                baseline.enforce(false, &mut config);
            }
        }

        (ResolvedConfig { config, provenance }, reports)
    }

    fn load_workspace_layer_with_recovery(
        &self,
        workdir: &Path,
        config: &mut FlmConfig,
        provenance: &mut ProvenanceTracker,
        reports: &mut Vec<ConfigRecoveryReport>,
        heal_on_disk: bool,
    ) {
        let discovered = discover_workspace_files(workdir);
        let mut workspace_loaded = false;

        if let Some(ref agent_path) = discovered.agent_toml {
            let path_str = agent_path.to_string_lossy();
            let is_hidden_project_agent_toml = path_str.ends_with(".ferrislm/agent.toml")
                || path_str.ends_with(".ferrislm\\agent.toml")
                || path_str.ends_with(".flm/agent.toml")
                || path_str.ends_with(".flm\\agent.toml");
            if is_hidden_project_agent_toml {
                match fs::read_to_string(agent_path) {
                    Ok(content) => {
                        let source = path_str.into_owned();
                        merge_or_recover_workspace_toml(
                            &content,
                            &source,
                            config,
                            provenance,
                            reports,
                            heal_on_disk,
                        );
                        workspace_loaded = true;
                    }
                    Err(err) => {
                        tracing::debug!(
                            error = %err,
                            path = %agent_path.display(),
                            "failed reading hidden workspace agent.toml during recovery"
                        );
                    }
                }
            }
        }

        if !workspace_loaded {
            let ws_doc = match self.store().read(ConfigLayer::Workspace) {
                Ok(opt) => opt,
                Err(err) => {
                    tracing::debug!(error = %err, "failed reading workspace config layer during recovery");
                    None
                }
            };
            if let Some(doc) = ws_doc {
                merge_or_recover_workspace_toml(
                    &doc.text,
                    &doc.source,
                    config,
                    provenance,
                    reports,
                    heal_on_disk,
                );
            } else if let Some(ref agent_path) = discovered.agent_toml
                && let Some(content) = match fs::read_to_string(agent_path) {
                    Ok(s) => Some(s),
                    Err(read_err) => {
                        tracing::debug!(error = %read_err, "failed reading fallback workspace agent.toml");
                        None
                    }
                }
            {
                let source = agent_path.to_string_lossy().into_owned();
                merge_or_recover_workspace_toml(
                    &content,
                    &source,
                    config,
                    provenance,
                    reports,
                    heal_on_disk,
                );
            }
        }

        load_workspace_local_and_mcp_with_recovery(
            workdir,
            &discovered,
            config,
            provenance,
            reports,
        );
    }
}

fn merge_or_recover_workspace_toml(
    content: &str,
    source: &str,
    config: &mut FlmConfig,
    provenance: &mut ProvenanceTracker,
    reports: &mut Vec<ConfigRecoveryReport>,
    heal_on_disk: bool,
) {
    if let Err(err) = super::precedence::merge_layer_strict(
        content,
        source,
        ConfigLayer::Workspace,
        config,
        provenance,
    ) {
        reports.push(recover_corrupted_layer(
            content,
            source,
            ConfigLayer::Workspace,
            &err,
            config,
            provenance,
            heal_on_disk,
        ));
    }
}

fn load_workspace_local_and_mcp_with_recovery(
    workdir: &Path,
    discovered: &super::precedence::DiscoveredWorkspaceFiles,
    config: &mut FlmConfig,
    provenance: &mut ProvenanceTracker,
    reports: &mut Vec<ConfigRecoveryReport>,
) {
    let trust_store = crate::workspace::WorkspaceTrustStore::load_default();
    let root = find_project_root(workdir);
    let allow_root = !trust_store.is_trusted(workdir) || trust_store.is_trusted(&root);
    let mut local_candidates = Vec::new();
    if allow_root {
        local_candidates.push(root.join(".flm").join("agent.local.toml"));
        local_candidates.push(root.join(".ferrislm").join("agent.local.toml"));
        local_candidates.push(root.join("agent.local.toml"));
    }
    local_candidates.push(workdir.join(".flm").join("agent.local.toml"));
    local_candidates.push(workdir.join(".ferrislm").join("agent.local.toml"));
    local_candidates.push(workdir.join("agent.local.toml"));

    for candidate in local_candidates {
        if !candidate.is_file() {
            continue;
        }
        let raw = match fs::read_to_string(&candidate) {
            Ok(s) => s,
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    path = %candidate.display(),
                    "failed reading agent.local.toml during recovery"
                );
                continue;
            }
        };
        let mut dropped = Vec::new();
        let mut doc = parse_or_salvage_toml_table(&raw, &mut dropped);
        doc.remove("secrets");
        if !doc.is_empty() {
            match toml::to_string(&doc) {
                Ok(cleaned_toml) => {
                    let source = candidate.to_string_lossy().into_owned();
                    let mut salvaged = Vec::new();
                    salvage_toml_into_config(
                        &cleaned_toml,
                        &source,
                        ConfigLayer::Workspace,
                        config,
                        provenance,
                        &mut salvaged,
                        &mut dropped,
                    );
                }
                Err(err) => {
                    tracing::debug!(
                        error = %err,
                        path = %candidate.display(),
                        "failed re-serializing salvaged agent.local.toml"
                    );
                }
            }
        }
        break;
    }

    if let Some(ref mcp_path) = discovered.mcp_json {
        match fs::read_to_string(mcp_path) {
            Ok(content) => {
                let trimmed = content.trim();
                if !trimmed.is_empty() {
                    let source = mcp_path.to_string_lossy().into_owned();
                    match config.mcp.import_mcp_json(trimmed) {
                        Ok(_imported) => {
                            provenance.record("mcp.servers", ConfigLayer::Workspace, Some(&source));
                        }
                        Err(err) => {
                            reports.push(salvage_mcp_json_content(
                                trimmed, &source, &err, config, provenance,
                            ));
                        }
                    }
                }
            }
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    path = %mcp_path.display(),
                    "failed reading workspace mcp.json during recovery"
                );
            }
        }
    }
}
