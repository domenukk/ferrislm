//! CLI subcommands for managing `FerrisLM`'s single-source-of-truth configuration (`agent.toml` & `mcp.json`).

use std::path::PathBuf;

use clap::Subcommand;
use flm_config::{ConfigLoader, ConfigPatch, HotReloadConfigEngine, HotReloadOutcome};

/// Subcommands under `flm config`.
#[derive(Subcommand, Debug, Clone)]
pub enum ConfigSubcommand {
    /// Show the resolved single-source-of-truth configuration (`agent.toml` + `mcp.json`) and provenance.
    #[command(visible_alias = "list")]
    Show {
        /// Display effective resolved values and layer provenance per key (`L80.F.5`).
        #[arg(long, default_value_t = false)]
        effective: bool,
        /// Display hierarchical provenance chain (`Built-in Defaults < Global < Ecosystem Compat < Project < Local Override < Env Vars < CLI Flags`, `L132.A.1`).
        #[arg(long, default_value_t = false)]
        provenance: bool,
    },
    /// Display effective resolved values and hierarchical layer provenance per key (`flm config provenance`).
    Provenance,
    /// Emit the draft-2020-12 JSON Schema for `agent.toml` (`L132.A.1`).
    Schema {
        /// Pretty-print the JSON Schema output.
        #[arg(long, default_value_t = true)]
        pretty: bool,
    },
    /// Print the active user configuration file path (`agent.toml`).
    Path,
    /// Import standard MCP server configuration from a JSON file or inline JSON string.
    McpImport {
        /// Path to an `mcp.json` file or inline JSON string (`{"mcpServers": { ... }}`).
        source: String,
    },
    /// Export configured MCP servers as standard `mcp.json`.
    McpExport,
    /// Enable or disable an MCP server by ID.
    McpToggle {
        /// Server identifier.
        server_id: String,
        /// Whether to enable (`true`) or disable (`false`) the server.
        #[arg(action = clap::ArgAction::Set)]
        enabled: bool,
    },
    /// Enable or disable a built-in or MCP tool by name.
    ToolToggle {
        /// Tool name (e.g. `file_write`, `shell`, `web_search`).
        tool_name: String,
        /// Whether to enable (`true`) or disable (`false`) the tool.
        #[arg(action = clap::ArgAction::Set)]
        enabled: bool,
    },
    /// Allow or disallow agents to edit `.ferrislm/agent.toml` and `.ferrislm/mcp.json` with hot-reload validation.
    AgentEdit {
        /// Whether agents can edit configuration (`true` or `false`).
        #[arg(action = clap::ArgAction::Set)]
        allow: bool,
    },
    /// Validate and hot-reload an `agent.toml` file, displaying the unified diff on success.
    ApplyToml {
        /// Path to the candidate `agent.toml` file.
        path: PathBuf,
    },
    /// Set a single-source-of-truth configuration key (e.g. `session.autoresume continue_output`).
    Set {
        /// Configuration key path (e.g. `session.autoresume`, `sampling.temperature`).
        key: String,
        /// New value to assign.
        value: String,
    },
    /// Get the value of a configuration key, or display full configuration if omitted.
    Get {
        /// Configuration key path to inspect (optional).
        key: Option<String>,
    },
    /// Persist an `[a] Always allow prefix` glob rule under `[permissions.<tool>]` in `agent.toml` (`L132.B.1`).
    AlwaysAllow {
        /// Tool name (e.g. `shell`, `edit_file`).
        tool_name: String,
        /// Command prefix or glob pattern (e.g. `cargo test`).
        prefix: String,
    },
    /// One-time migration command that translates `OLLAMA_*` environment variables into `agent.toml` (`L145.B.2`).
    ImportOllamaEnv {
        /// Automatically apply the generated `agent.toml` diff without interactive confirmation.
        #[arg(long, short = 'y', default_value_t = false)]
        yes: bool,
    },
}

const STATUS_IMPORTED: &str = "imported";
const STATUS_APPLIED: &str = "applied";
const STATUS_OK: &str = "ok";

#[derive(Debug, serde::Serialize)]
struct ConfigProvenanceRowJson<'a> {
    key: &'a str,
    value: String,
    layer: &'a str,
    precedence_tier: String,
    source: Option<&'a str>,
}

#[derive(Debug, serde::Serialize)]
struct ConfigShowReportJson<'a> {
    persisted_path: &'a str,
    toml_text: &'a str,
    mcp_json_text: &'a str,
    provenance_count: usize,
    provenance: Vec<ConfigProvenanceRowJson<'a>>,
}

#[derive(Debug, serde::Serialize)]
struct OllamaSkippedEnvJson<'a> {
    env: &'static str,
    raw_value: &'a str,
    reason: &'a str,
}

#[derive(Debug, serde::Serialize)]
struct OllamaImportReportJson<'a> {
    persisted_path: &'a str,
    applied_count: usize,
    skipped: Vec<OllamaSkippedEnvJson<'a>>,
    unified_diff: &'a str,
}

#[derive(Debug, serde::Serialize)]
struct ConfigGetKeyJson<'a> {
    key: &'a str,
    value: &'a serde_json::Value,
}

#[derive(Debug, serde::Serialize)]
struct ConfigGetOverviewJson<'a> {
    persisted_path: &'a str,
    toml_text: &'a str,
}

#[derive(Debug, serde::Serialize)]
struct ConfigMcpImportReportJson<'a> {
    status: &'static str,
    persisted_path: &'a str,
    mcp_json_text: &'a str,
}

#[derive(Debug, serde::Serialize)]
struct ConfigApplyTomlReportJson<'a> {
    status: &'static str,
    persisted_path: &'a str,
    unified_diff: &'a str,
}

#[derive(Debug, serde::Serialize)]
struct ConfigSetReportJson<'a> {
    status: &'static str,
    key: &'a str,
    value: &'a serde_json::Value,
    persisted_path: &'a str,
}

#[derive(Debug, serde::Serialize)]
struct ConfigAlwaysAllowReportJson<'a> {
    tool: &'a str,
    prefix: &'a str,
    persisted_path: &'a str,
    unified_diff: &'a str,
}

#[derive(Debug, serde::Serialize)]
#[serde(untagged)]
enum ConfigTogglePayloadJson<'a> {
    McpServer { server_id: &'a str, enabled: bool },
    Tool { tool: &'a str, enabled: bool },
    AgentEdit { allow_agent_config_edit: bool },
}

#[derive(Debug, serde::Serialize)]
struct ConfigToggleReportJson<'a> {
    #[serde(flatten)]
    payload: ConfigTogglePayloadJson<'a>,
    persisted_path: &'a str,
}

#[derive(Debug, serde::Serialize)]
struct ConfigPathReportJson<'a, S> {
    path: &'a str,
    store: S,
}

fn handle_config_show(
    loader: &ConfigLoader,
    effective: bool,
    provenance: bool,
) -> flm_common::Result<()> {
    use std::io::Write as _;
    let show_prov = effective || provenance;
    let resolved = loader
        .load()
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    let persisted_path = loader
        .user_config_location()
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    let snapshot = resolved
        .overview_snapshot(&persisted_path, loader.store().describe())
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;

    if crate::output::is_json() {
        let prov_rows: Vec<ConfigProvenanceRowJson<'_>> = snapshot
            .provenance
            .iter()
            .map(|item| {
                let tier = flm_config::classify_provenance_layer_label(
                    &item.layer,
                    item.source.as_deref(),
                );
                ConfigProvenanceRowJson {
                    key: &item.key,
                    value: resolved.config.resolve_provenance_value_display(&item.key),
                    layer: &item.layer,
                    precedence_tier: tier,
                    source: item.source.as_deref(),
                }
            })
            .collect();
        crate::out_json!(&ConfigShowReportJson {
            persisted_path: &snapshot.persisted_path,
            toml_text: &snapshot.toml_text,
            mcp_json_text: &snapshot.mcp_json_text,
            provenance_count: snapshot.provenance.len(),
            provenance: prov_rows,
        });
        return Ok(());
    }

    let mut out = std::io::stdout().lock();
    writeln!(out, "=== Active User Config Path ===")?;
    writeln!(out, "{}\n", snapshot.persisted_path)?;
    writeln!(out, "=== agent.toml ===")?;
    writeln!(out, "{}", snapshot.toml_text)?;
    writeln!(out, "=== mcp.json ===")?;
    writeln!(out, "{}", snapshot.mcp_json_text)?;
    if show_prov {
        writeln!(out, "\n=== Effective Provenance Per Key ===")?;
        for item in &snapshot.provenance {
            let val = resolved.config.resolve_provenance_value_display(&item.key);
            let tier =
                flm_config::classify_provenance_layer_label(&item.layer, item.source.as_deref());
            match &item.source {
                Some(src) => {
                    writeln!(
                        out,
                        "{} = {}  (layer: {}, tier: {}, source: {})",
                        item.key, val, item.layer, tier, src
                    )?;
                }
                None => {
                    writeln!(
                        out,
                        "{} = {}  (layer: {}, tier: {})",
                        item.key, val, item.layer, tier
                    )?;
                }
            }
        }
    }
    Ok(())
}

fn handle_import_ollama_env(loader: &ConfigLoader, yes: bool) -> flm_common::Result<()> {
    use std::io::Write as _;
    let report = flm_config::import_ollama_env_into_loader(loader, std::env::vars(), yes)
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    let persisted_path = loader
        .user_config_location()
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;

    if crate::output::is_json() {
        let skipped_json: Vec<OllamaSkippedEnvJson<'_>> = report
            .skipped
            .iter()
            .map(|s| OllamaSkippedEnvJson {
                env: s.var.env_name(),
                raw_value: &s.raw_value,
                reason: s.reason,
            })
            .collect();
        crate::out_json!(&OllamaImportReportJson {
            persisted_path: &persisted_path,
            applied_count: report.applied.len(),
            skipped: skipped_json,
            unified_diff: &report.unified_diff,
        });
        return Ok(());
    }

    let mut out = std::io::stdout().lock();
    for skipped in &report.skipped {
        writeln!(
            out,
            "Skipped {}={} ({})",
            skipped.var.env_name(),
            skipped.raw_value,
            skipped.reason
        )?;
    }

    if report.applied.is_empty() {
        writeln!(
            out,
            "No canonical OLLAMA_* environment variables found to import."
        )?;
        return Ok(());
    }

    writeln!(out, "{}", report.unified_diff)?;

    if yes {
        writeln!(
            out,
            "Applied {} OLLAMA_* setting(s) to {persisted_path}",
            report.applied.len()
        )?;
        return Ok(());
    }

    write!(out, "Apply these changes to {persisted_path}? [y/N]: ")?;
    out.flush()?;
    drop(out);

    let mut answer = String::new();
    std::io::stdin().read_line(&mut answer)?;
    let mut out = std::io::stdout().lock();
    let trimmed = answer.trim();
    if trimmed.eq_ignore_ascii_case("y") || trimmed.eq_ignore_ascii_case("yes") {
        loader
            .store()
            .write_atomic(flm_config::ConfigLayer::User, &report.after_toml)
            .map_err(|e| flm_common::Error::Config(e.to_string()))?;
        writeln!(
            out,
            "Applied {} OLLAMA_* setting(s) to {persisted_path}",
            report.applied.len()
        )?;
    } else {
        writeln!(out, "Aborted; {persisted_path} was not modified.")?;
    }
    Ok(())
}

fn handle_config_get(loader: &ConfigLoader, key: Option<&str>) -> flm_common::Result<()> {
    use std::io::Write as _;
    let resolved = loader
        .load()
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    if let Some(k) = key {
        let val = resolved
            .config
            .get_key_value(k)
            .map_err(|e| flm_common::Error::Config(e.to_string()))?;
        match val {
            Some(v) => {
                if crate::output::is_json() {
                    crate::out_json!(&ConfigGetKeyJson { key: k, value: &v });
                } else {
                    let mut out = std::io::stdout().lock();
                    if let serde_json::Value::String(s) = v {
                        writeln!(out, "{s}")?;
                    } else {
                        writeln!(out, "{v}")?;
                    }
                }
                Ok(())
            }
            None => Err(flm_common::Error::Config(format!(
                "Configuration key '{k}' not found"
            ))),
        }
    } else {
        let persisted_path = loader
            .user_config_location()
            .map_err(|e| flm_common::Error::Config(e.to_string()))?;
        let snapshot = resolved
            .overview_snapshot(&persisted_path, loader.store().describe())
            .map_err(|e| flm_common::Error::Config(e.to_string()))?;
        if crate::output::is_json() {
            crate::out_json!(&ConfigGetOverviewJson {
                persisted_path: &snapshot.persisted_path,
                toml_text: &snapshot.toml_text,
            });
        } else {
            let mut out = std::io::stdout().lock();
            writeln!(out, "{}", snapshot.toml_text)?;
        }
        Ok(())
    }
}

fn handle_config_mcp_import(loader: &ConfigLoader, source: &str) -> flm_common::Result<()> {
    use std::io::Write as _;
    let json_text = if std::path::Path::new(source).exists() {
        std::fs::read_to_string(source)?
    } else {
        source.to_owned()
    };
    let patch = ConfigPatch::ImportMcpJson(json_text);
    let snapshot = loader
        .apply_patch(&patch)
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    if crate::output::is_json() {
        crate::out_json!(&ConfigMcpImportReportJson {
            status: STATUS_IMPORTED,
            persisted_path: &snapshot.persisted_path,
            mcp_json_text: &snapshot.mcp_json_text,
        });
    } else {
        let mut out = std::io::stdout().lock();
        writeln!(
            out,
            "Successfully imported MCP servers into {}",
            snapshot.persisted_path
        )?;
        writeln!(out, "{}", snapshot.mcp_json_text)?;
    }
    Ok(())
}

fn handle_config_apply_toml(
    loader: ConfigLoader,
    path: &std::path::Path,
) -> flm_common::Result<()> {
    use std::io::Write as _;
    let candidate_toml = std::fs::read_to_string(path)?;
    let engine =
        HotReloadConfigEngine::new(loader).map_err(|e| flm_common::Error::Config(e.to_string()))?;
    match engine.apply_agent_toml_edit(&candidate_toml) {
        HotReloadOutcome::Applied {
            snapshot,
            unified_diff,
        } => {
            if crate::output::is_json() {
                crate::out_json!(&ConfigApplyTomlReportJson {
                    status: STATUS_APPLIED,
                    persisted_path: &snapshot.persisted_path,
                    unified_diff: &unified_diff,
                });
            } else {
                let mut out = std::io::stdout().lock();
                writeln!(
                    out,
                    "Configuration validated and applied to {}:\n{unified_diff}",
                    snapshot.persisted_path
                )?;
            }
            Ok(())
        }
        HotReloadOutcome::ValidationFailed {
            agent_diagnostic, ..
        } => Err(flm_common::Error::Config(agent_diagnostic)),
        HotReloadOutcome::PermissionDenied { reason } => Err(flm_common::Error::Config(reason)),
    }
}

fn handle_config_set(loader: &ConfigLoader, key: &str, value: &str) -> flm_common::Result<()> {
    use std::io::Write as _;
    let json_val = serde_json::from_str(value).unwrap_or_else(|err| {
        tracing::debug!(error = %err, key, "Config value is not raw JSON; treating as string literal");
        serde_json::Value::String(value.to_owned())
    });
    let patch = ConfigPatch::from_key_value(key, json_val.clone())
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    let snapshot = loader
        .apply_patch(&patch)
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    if crate::output::is_json() {
        crate::out_json!(&ConfigSetReportJson {
            status: STATUS_OK,
            key,
            value: &json_val,
            persisted_path: &snapshot.persisted_path,
        });
    } else {
        let mut out = std::io::stdout().lock();
        writeln!(
            out,
            "Configuration '{key}' set to '{value}' in {}",
            snapshot.persisted_path
        )?;
    }
    Ok(())
}

fn handle_config_always_allow(
    loader: ConfigLoader,
    tool_name: &str,
    prefix: &str,
) -> flm_common::Result<()> {
    use std::io::Write as _;
    let engine =
        HotReloadConfigEngine::new(loader).map_err(|e| flm_common::Error::Config(e.to_string()))?;
    let outcome = engine
        .persist_always_allow_prefix(tool_name, prefix)
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    match outcome {
        HotReloadOutcome::Applied {
            snapshot,
            unified_diff,
        } => {
            if crate::output::is_json() {
                crate::out_json!(&ConfigAlwaysAllowReportJson {
                    tool: tool_name,
                    prefix,
                    persisted_path: &snapshot.persisted_path,
                    unified_diff: &unified_diff,
                });
            } else {
                let mut out = std::io::stdout().lock();
                writeln!(out, "{unified_diff}")?;
            }
            Ok(())
        }
        HotReloadOutcome::ValidationFailed {
            agent_diagnostic, ..
        } => Err(flm_common::Error::Config(agent_diagnostic)),
        HotReloadOutcome::PermissionDenied { reason } => Err(flm_common::Error::Config(reason)),
    }
}

fn handle_config_patch_toggle(
    loader: &ConfigLoader,
    patch: &ConfigPatch,
    payload: ConfigTogglePayloadJson<'_>,
    human_prefix: &str,
) -> flm_common::Result<()> {
    use std::io::Write as _;
    let snapshot = loader
        .apply_patch(patch)
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    if crate::output::is_json() {
        crate::out_json!(&ConfigToggleReportJson {
            payload,
            persisted_path: &snapshot.persisted_path,
        });
    } else {
        let mut out = std::io::stdout().lock();
        writeln!(out, "{human_prefix} in {}", snapshot.persisted_path)?;
    }
    Ok(())
}

fn handle_config_path_or_schema(
    loader: &ConfigLoader,
    pretty_schema: Option<bool>,
) -> flm_common::Result<()> {
    use std::io::Write as _;
    let mut out = std::io::stdout().lock();
    if let Some(pretty) = pretty_schema {
        let schema = flm_config::generate_agent_toml_json_schema();
        let rendered = if pretty {
            serde_json::to_string_pretty(&schema)
        } else {
            serde_json::to_string(&schema)
        }
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
        writeln!(out, "{rendered}")?;
        return Ok(());
    }
    let persisted_path = loader
        .user_config_location()
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    if crate::output::is_json() {
        drop(out);
        crate::out_json!(&ConfigPathReportJson {
            path: &persisted_path,
            store: loader.store().describe(),
        });
    } else {
        writeln!(out, "{persisted_path}")?;
    }
    Ok(())
}

/// Executes a `flm config` subcommand with a specified [`ConfigLoader`].
///
/// # Errors
/// Returns [`flm_common::Error`] if configuration loading, validation, or persistence fails.
pub fn run_config_command_with_loader(
    cmd: &ConfigSubcommand,
    loader: ConfigLoader,
) -> flm_common::Result<()> {
    use std::io::Write as _;

    match cmd {
        ConfigSubcommand::Path => handle_config_path_or_schema(&loader, None),
        ConfigSubcommand::Show {
            effective,
            provenance,
        } => handle_config_show(&loader, *effective, *provenance),
        ConfigSubcommand::Provenance => handle_config_show(&loader, true, true),
        ConfigSubcommand::Schema { pretty } => handle_config_path_or_schema(&loader, Some(*pretty)),
        ConfigSubcommand::McpImport { source } => handle_config_mcp_import(&loader, source),
        ConfigSubcommand::McpExport => {
            let resolved = loader
                .load()
                .map_err(|e| flm_common::Error::Config(e.to_string()))?;
            let json = resolved
                .config
                .mcp
                .export_mcp_json()
                .map_err(|e| flm_common::Error::Config(e.to_string()))?;
            let mut out = std::io::stdout().lock();
            writeln!(out, "{json}")?;
            Ok(())
        }
        ConfigSubcommand::McpToggle { server_id, enabled } => {
            let patch = ConfigPatch::McpServerEnabled {
                server_id: server_id.clone(),
                enabled: *enabled,
            };
            handle_config_patch_toggle(
                &loader,
                &patch,
                ConfigTogglePayloadJson::McpServer {
                    server_id,
                    enabled: *enabled,
                },
                &format!("MCP server '{server_id}' set to enabled={enabled}"),
            )
        }
        ConfigSubcommand::ToolToggle { tool_name, enabled } => {
            let patch = ConfigPatch::ToolEnabled {
                tool: tool_name.clone(),
                enabled: *enabled,
            };
            handle_config_patch_toggle(
                &loader,
                &patch,
                ConfigTogglePayloadJson::Tool {
                    tool: tool_name,
                    enabled: *enabled,
                },
                &format!("Tool '{tool_name}' set to enabled={enabled}"),
            )
        }
        ConfigSubcommand::AgentEdit { allow } => {
            let patch = ConfigPatch::AllowAgentConfigEdit(*allow);
            handle_config_patch_toggle(
                &loader,
                &patch,
                ConfigTogglePayloadJson::AgentEdit {
                    allow_agent_config_edit: *allow,
                },
                &format!("[tools].allow_agent_config_edit set to {allow}"),
            )
        }
        ConfigSubcommand::ApplyToml { path } => handle_config_apply_toml(loader, path),
        ConfigSubcommand::Set { key, value } => handle_config_set(&loader, key, value),
        ConfigSubcommand::AlwaysAllow { tool_name, prefix } => {
            handle_config_always_allow(loader, tool_name, prefix)
        }
        ConfigSubcommand::Get { key } => handle_config_get(&loader, key.as_deref()),
        ConfigSubcommand::ImportOllamaEnv { yes } => handle_import_ollama_env(&loader, *yes),
    }
}

/// Executes a `flm config` subcommand using standard platform configuration paths.
///
/// # Errors
/// Returns [`flm_common::Error`] if configuration loading, validation, or persistence fails.
pub fn run_config_command(cmd: &ConfigSubcommand) -> flm_common::Result<()> {
    run_config_command_with_loader(cmd, ConfigLoader::new())
}
