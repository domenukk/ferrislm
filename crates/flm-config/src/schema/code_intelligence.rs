#![forbid(unsafe_code)]
//! `[lsp]` and `[formatters]` code-intelligence status projection and TOML inspection (`L150.C.3`, `L181.A`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{
    agent_profiles::{FormatterRuleConfig, LspServerConfig},
    schema::FlmConfig,
};

const CANONICAL_LSP_SERVER_IDS: &[&str] =
    &["rust-analyzer", "pyright", "typescript", "gopls", "dart"];
const CANONICAL_FORMATTER_IDS: &[&str] = &["rustfmt", "ruff", "prettier", "gofmt", "dart"];

const KEY_LSP: &str = "lsp";
const KEY_FORMATTERS: &str = "formatters";
const KEY_ENABLED: &str = "enabled";
const KEY_DISABLED: &str = "disabled";
const KEY_SERVERS: &str = "servers";
const KEY_RULES: &str = "rules";
const KEY_COMMAND: &str = "command";
const KEY_ARGS: &str = "args";
const KEY_EXTENSIONS: &str = "extensions";
const KEY_TIMEOUT_MS: &str = "timeout_ms";
const KEY_FORMAT_ON_EDIT: &str = "format_on_edit";

/// Language server status entry projected from `[lsp]` (`L150.C.3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfigLspServerDto {
    /// Logical server identifier (e.g. `"rust-analyzer"`, `"pyright"`, `"gopls"`).
    pub id: String,
    /// Executable command name or path.
    pub command: String,
    /// Command-line arguments passed to the language server.
    pub args: Vec<String>,
    /// File extensions handled by this language server (without leading dot).
    pub extensions: Vec<String>,
    /// Whether this language server is active (`cfg.lsp.enabled && !srv.disabled`).
    pub enabled: bool,
}

/// Post-edit code formatter status entry projected from `[formatters]` (`L150.C.3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfigFormatterDto {
    /// Logical formatter identifier (e.g. `"rustfmt"`, `"ruff"`, `"prettier"`, `"gofmt"`, `"dart"`).
    pub id: String,
    /// Executable command name or path.
    pub command: String,
    /// Command-line arguments passed to the formatter.
    pub args: Vec<String>,
    /// File extensions formatted by this rule (without leading dot).
    pub extensions: Vec<String>,
    /// Whether this formatter rule is active (`cfg.formatters.enabled && !rule.disabled`).
    pub enabled: bool,
}

/// Combined `[lsp]` and `[formatters]` code intelligence status DTO (`L150.C.3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfigCodeIntelligenceDto {
    /// Global `[lsp].enabled` flag.
    pub lsp_enabled: bool,
    /// Global `[formatters].enabled` flag.
    pub formatters_enabled: bool,
    /// Automatic post-edit formatting toggle (`[formatters].format_on_edit`).
    pub format_on_edit: bool,
    /// Configured language servers in canonical display order.
    pub lsp_servers: Vec<ConfigLspServerDto>,
    /// Configured code formatters in canonical display order.
    pub formatters: Vec<ConfigFormatterDto>,
}

/// Projects `[lsp]` and `[formatters]` status from a resolved [`FlmConfig`] (`L150.C.3`).
#[must_use]
pub fn build_code_intelligence_dto(cfg: &FlmConfig) -> ConfigCodeIntelligenceDto {
    let mut lsp_servers = Vec::new();
    if cfg.lsp.enabled && !cfg.lsp.servers.is_empty() {
        for &canonical_id in CANONICAL_LSP_SERVER_IDS {
            if let Some(srv) = cfg.lsp.servers.get(canonical_id) {
                lsp_servers.push(ConfigLspServerDto {
                    id: canonical_id.to_owned(),
                    command: srv.command.clone(),
                    args: srv.args.clone(),
                    extensions: srv.extensions.clone(),
                    enabled: !srv.disabled,
                });
            }
        }
        for (id, srv) in &cfg.lsp.servers {
            if !CANONICAL_LSP_SERVER_IDS.contains(&id.as_str()) {
                lsp_servers.push(ConfigLspServerDto {
                    id: id.clone(),
                    command: srv.command.clone(),
                    args: srv.args.clone(),
                    extensions: srv.extensions.clone(),
                    enabled: !srv.disabled,
                });
            }
        }
    }

    let mut formatters = Vec::new();
    for &canonical_id in CANONICAL_FORMATTER_IDS {
        if let Some(rule) = cfg.formatters.rules.get(canonical_id) {
            formatters.push(ConfigFormatterDto {
                id: canonical_id.to_owned(),
                command: rule.command.clone(),
                args: rule.args.clone(),
                extensions: rule.extensions.clone(),
                enabled: cfg.formatters.enabled && !rule.disabled,
            });
        }
    }
    for (id, rule) in &cfg.formatters.rules {
        if !CANONICAL_FORMATTER_IDS.contains(&id.as_str()) {
            formatters.push(ConfigFormatterDto {
                id: id.clone(),
                command: rule.command.clone(),
                args: rule.args.clone(),
                extensions: rule.extensions.clone(),
                enabled: cfg.formatters.enabled && !rule.disabled,
            });
        }
    }

    ConfigCodeIntelligenceDto {
        lsp_enabled: cfg.lsp.enabled,
        formatters_enabled: cfg.formatters.enabled,
        format_on_edit: cfg.formatters.format_on_edit,
        lsp_servers,
        formatters,
    }
}

fn parse_string_array_field(sub: &toml::Table, key: &str) -> Option<Vec<String>> {
    sub.get(key).and_then(toml::Value::as_array).map(|arr| {
        arr.iter()
            .filter_map(toml::Value::as_str)
            .map(str::to_owned)
            .collect()
    })
}

fn parse_disabled_field(sub: &toml::Table) -> Option<bool> {
    sub.get(KEY_DISABLED)
        .and_then(toml::Value::as_bool)
        .or_else(|| {
            sub.get(KEY_ENABLED)
                .and_then(toml::Value::as_bool)
                .map(|en| !en)
        })
}

fn apply_lsp_subtable_entry(
    servers: &mut BTreeMap<String, LspServerConfig>,
    srv_id: &str,
    srv_sub: &toml::Table,
) {
    let parsed_args = parse_string_array_field(srv_sub, KEY_ARGS);
    let parsed_exts = parse_string_array_field(srv_sub, KEY_EXTENSIONS);
    let parsed_disabled = parse_disabled_field(srv_sub);
    if let Some(existing) = servers.get_mut(srv_id) {
        if let Some(cmd) = srv_sub.get(KEY_COMMAND).and_then(toml::Value::as_str) {
            cmd.clone_into(&mut existing.command);
        }
        if let Some(args) = parsed_args {
            existing.args = args;
        }
        if let Some(exts) = parsed_exts {
            existing.extensions = exts;
        }
        if let Some(disabled) = parsed_disabled {
            existing.disabled = disabled;
        }
    } else if let Some(cmd) = srv_sub.get(KEY_COMMAND).and_then(toml::Value::as_str) {
        let args = if let Some(v) = parsed_args {
            v
        } else {
            tracing::trace!("defaulting empty args for LSP server {srv_id}");
            Vec::new()
        };
        let extensions = if let Some(v) = parsed_exts {
            v
        } else {
            tracing::trace!("defaulting empty extensions for LSP server {srv_id}");
            Vec::new()
        };
        servers.insert(
            srv_id.to_owned(),
            LspServerConfig {
                command: cmd.to_owned(),
                args,
                extensions,
                env: BTreeMap::new(),
                initialization_options: None,
                disabled: matches!(parsed_disabled, Some(true)),
            },
        );
    }
}

fn apply_formatter_subtable_entry(
    rules: &mut BTreeMap<String, FormatterRuleConfig>,
    rule_id: &str,
    rule_sub: &toml::Table,
) {
    let parsed_args = parse_string_array_field(rule_sub, KEY_ARGS);
    let parsed_exts = parse_string_array_field(rule_sub, KEY_EXTENSIONS);
    let parsed_disabled = parse_disabled_field(rule_sub);
    if let Some(existing) = rules.get_mut(rule_id) {
        if let Some(cmd) = rule_sub.get(KEY_COMMAND).and_then(toml::Value::as_str) {
            cmd.clone_into(&mut existing.command);
        }
        if let Some(args) = parsed_args {
            existing.args = args;
        }
        if let Some(exts) = parsed_exts {
            existing.extensions = exts;
        }
        if let Some(disabled) = parsed_disabled {
            existing.disabled = disabled;
        }
    } else if let Some(cmd) = rule_sub.get(KEY_COMMAND).and_then(toml::Value::as_str) {
        let args = if let Some(v) = parsed_args {
            v
        } else {
            tracing::trace!("defaulting empty args for formatter {rule_id}");
            Vec::new()
        };
        let extensions = if let Some(v) = parsed_exts {
            v
        } else {
            tracing::trace!("defaulting empty extensions for formatter {rule_id}");
            Vec::new()
        };
        rules.insert(
            rule_id.to_owned(),
            FormatterRuleConfig {
                command: cmd.to_owned(),
                args,
                extensions,
                env: BTreeMap::new(),
                disabled: matches!(parsed_disabled, Some(true)),
            },
        );
    }
}

/// Parses `[lsp]` and `[formatters]` code intelligence status from raw `agent.toml` text (`L150.C.3`).
#[must_use]
pub fn parse_code_intelligence_from_toml(toml_text: &str) -> ConfigCodeIntelligenceDto {
    let mut cfg = FlmConfig::default();
    let root_table = match toml::from_str::<toml::Table>(toml_text) {
        Ok(tbl) => tbl,
        Err(err) => {
            tracing::debug!(error = %err, "Failed to parse TOML in parse_code_intelligence_from_toml; using defaults");
            return build_code_intelligence_dto(&cfg);
        }
    };

    if let Some(lsp_tbl) = root_table.get(KEY_LSP).and_then(toml::Value::as_table) {
        if let Some(enabled) = lsp_tbl.get(KEY_ENABLED).and_then(toml::Value::as_bool) {
            cfg.lsp.enabled = enabled;
        }
        if let Some(servers_val) = lsp_tbl.get(KEY_SERVERS) {
            let explicitly_empty = servers_val.as_table().is_some_and(toml::Table::is_empty)
                || servers_val.as_array().is_some_and(Vec::is_empty);
            if explicitly_empty {
                cfg.lsp.servers.clear();
            } else if let Some(servers_tbl) = servers_val.as_table() {
                for (srv_id, srv_val) in servers_tbl {
                    if let Some(srv_sub) = srv_val.as_table() {
                        apply_lsp_subtable_entry(&mut cfg.lsp.servers, srv_id, srv_sub);
                    }
                }
            }
        }
        for (key, val) in lsp_tbl {
            if matches!(key.as_str(), KEY_ENABLED | KEY_TIMEOUT_MS | KEY_SERVERS) {
                continue;
            }
            if let Some(srv_sub) = val.as_table() {
                apply_lsp_subtable_entry(&mut cfg.lsp.servers, key, srv_sub);
            }
        }
    }

    if let Some(fmt_tbl) = root_table
        .get(KEY_FORMATTERS)
        .and_then(toml::Value::as_table)
    {
        if let Some(enabled) = fmt_tbl.get(KEY_ENABLED).and_then(toml::Value::as_bool) {
            cfg.formatters.enabled = enabled;
        }
        if let Some(format_on_edit) = fmt_tbl
            .get(KEY_FORMAT_ON_EDIT)
            .and_then(toml::Value::as_bool)
        {
            cfg.formatters.format_on_edit = format_on_edit;
        }
        if let Some(rules_val) = fmt_tbl.get(KEY_RULES) {
            let explicitly_empty = rules_val.as_table().is_some_and(toml::Table::is_empty)
                || rules_val.as_array().is_some_and(Vec::is_empty);
            if explicitly_empty {
                cfg.formatters.rules.clear();
            } else if let Some(rules_tbl) = rules_val.as_table() {
                for (rule_id, rule_val) in rules_tbl {
                    if let Some(rule_sub) = rule_val.as_table() {
                        apply_formatter_subtable_entry(
                            &mut cfg.formatters.rules,
                            rule_id,
                            rule_sub,
                        );
                    }
                }
            }
        }
        for (key, val) in fmt_tbl {
            if matches!(
                key.as_str(),
                KEY_ENABLED | KEY_FORMAT_ON_EDIT | KEY_TIMEOUT_MS | KEY_RULES
            ) {
                continue;
            }
            if let Some(rule_sub) = val.as_table() {
                apply_formatter_subtable_entry(&mut cfg.formatters.rules, key, rule_sub);
            }
        }
    }

    build_code_intelligence_dto(&cfg)
}
