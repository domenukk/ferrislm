#![forbid(unsafe_code)]
//! `flm plugin {list, install, remove, enable, disable, validate}` CLI surface
//! backed by [`flm_config::PluginRegistryStore`].

use std::path::{Path, PathBuf};

use clap::{Args, Subcommand};
use flm_common::{Error, Result};
use flm_config::{
    InstalledPluginRecord, PluginRegistryStore, PluginValidationReport, PluginValidationSeverity,
    validate_plugin_dir,
};
use serde::{Deserialize, Serialize};

use super::state_cmd::resolve_shared_store_dir;

const ACTION_LIST: &str = "list";
const ACTION_INSTALL: &str = "install";
const ACTION_REMOVE: &str = "remove";
const ACTION_ENABLE: &str = "enable";
const ACTION_DISABLE: &str = "disable";
const ACTION_VALIDATE: &str = "validate";

const GIT_URL_SCHEMES: [&str; 5] = ["https://", "http://", "ssh://", "git://", "file://"];

/// CLI arguments for `flm plugin`.
#[derive(Args, Debug, Clone, Default, PartialEq, Eq)]
pub struct PluginCliArgs {
    /// Optional explicit ferrisLM state store directory (overrides `FLM_STORE_DIR`).
    #[arg(long = "store-dir", global = true)]
    pub store_dir: Option<PathBuf>,
    /// Plugin subcommand (`list`, `install`, `remove`, `enable`, `disable`, `validate`; defaults to `list`).
    #[command(subcommand)]
    pub command: Option<PluginSubcommand>,
}

/// Subcommands for `flm plugin`.
#[derive(Subcommand, Debug, Clone, PartialEq, Eq)]
pub enum PluginSubcommand {
    /// List installed plugins, their versions, status, and source paths.
    #[command(visible_alias = "ls")]
    List,
    /// Validate and install a plugin from a local directory path or Git repository URL.
    #[command(visible_alias = "add")]
    Install {
        /// Local plugin directory path or Git repository URL (`https://...`, `ssh://...`, `git@...`).
        source: String,
        /// Optional Git branch, tag, or commit SHA when installing from a Git URL.
        #[arg(long)]
        rev: Option<String>,
    },
    /// Remove an installed plugin by name.
    #[command(visible_alias = "rm", visible_alias = "uninstall")]
    Remove {
        /// Installed plugin name to remove.
        name: String,
    },
    /// Enable a previously disabled installed plugin.
    Enable {
        /// Installed plugin name to enable.
        name: String,
    },
    /// Disable an installed plugin without removing its files.
    Disable {
        /// Installed plugin name to disable.
        name: String,
    },
    /// Validate a plugin directory (`.flm-plugin/plugin.json` or `.claude-plugin/plugin.json`).
    #[command(visible_alias = "check")]
    Validate {
        /// Path to the plugin root directory (defaults to `.`).
        #[arg(default_value = ".")]
        path: PathBuf,
    },
}

/// Structured report returned by [`execute_plugin_command`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginCommandReport {
    /// Subcommand action executed (`list`, `install`, `remove`, `enable`, `disable`, `validate`).
    pub action: String,
    /// Human-readable formatted summary.
    pub formatted_output: String,
    /// Installed plugins (populated for `list`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub plugins: Vec<InstalledPluginRecord>,
    /// Affected plugin record (populated for `install`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub installed: Option<InstalledPluginRecord>,
    /// Validation report (populated for `validate`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub validation: Option<PluginValidationReport>,
    /// Whether the targeted plugin existed (`remove`, `enable`, `disable`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub changed: Option<bool>,
}

fn plugin_err_to_core(err: &impl std::fmt::Display) -> Error {
    Error::Io(std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        err.to_string(),
    ))
}

fn looks_like_git_source(raw: &str) -> bool {
    let trimmed = raw.trim();
    if GIT_URL_SCHEMES.iter().any(|p| trimmed.starts_with(p)) {
        return true;
    }
    trimmed.split_once(':').is_some_and(|(host, repo)| {
        !host.is_empty() && !repo.is_empty() && host.contains('@') && !host.contains('/')
    })
}

fn format_plugin_list(records: &[InstalledPluginRecord]) -> String {
    if records.is_empty() {
        return "No plugins installed. Run `flm plugin install <path-or-git-url>` to install one."
            .to_owned();
    }
    let mut lines = Vec::with_capacity(records.len() + 1);
    lines.push(format!("Installed plugins ({}):", records.len()));
    for rec in records {
        let state = if rec.enabled { "enabled" } else { "disabled" };
        lines.push(format!(
            "- {} v{} [{}] — {} ({})",
            rec.id,
            rec.manifest.version,
            state,
            rec.manifest.description,
            rec.install_dir.display()
        ));
    }
    lines.join("\n")
}

fn format_validation_report(path: &Path, report: &PluginValidationReport) -> String {
    let status = if report.valid { "VALID" } else { "INVALID" };
    let mut lines = vec![format!(
        "Plugin validation [{status}] for `{}` (assets: {} skills, {} commands, {} agents).",
        path.display(),
        report.discovered_skills,
        report.discovered_commands,
        report.discovered_agents
    )];
    for issue in &report.issues {
        let sev = match issue.severity {
            PluginValidationSeverity::Error => "error",
            PluginValidationSeverity::Warning => "warn",
        };
        lines.push(format!(
            "- [{sev}] {}: {} ({})",
            issue.code,
            issue.message,
            issue.path.as_deref().unwrap_or("-")
        ));
    }
    lines.join("\n")
}

/// Executes a `flm plugin` subcommand against `store_dir`.
///
/// # Errors
/// Returns [`flm_common::Error`] when loading, validating, installing, updating, or removing plugins fails.
pub fn execute_plugin_command(
    args: &PluginCliArgs,
    store_dir: &Path,
) -> Result<PluginCommandReport> {
    let subcmd = args.command.clone().unwrap_or(PluginSubcommand::List);
    match subcmd {
        PluginSubcommand::List => {
            let store = PluginRegistryStore::load(store_dir).map_err(|e| plugin_err_to_core(&e))?;
            let plugins = store.list().to_vec();
            let formatted = format_plugin_list(&plugins);
            Ok(PluginCommandReport {
                action: ACTION_LIST.to_owned(),
                formatted_output: formatted,
                plugins,
                installed: None,
                validation: None,
                changed: None,
            })
        }
        PluginSubcommand::Install { source, rev } => {
            let mut store =
                PluginRegistryStore::load(store_dir).map_err(|e| plugin_err_to_core(&e))?;
            let rec = if looks_like_git_source(&source) {
                store
                    .install_git(&source, rev.as_deref())
                    .map_err(|e| plugin_err_to_core(&e))?
            } else {
                store
                    .install_local(Path::new(&source))
                    .map_err(|e| plugin_err_to_core(&e))?
            };
            let formatted = format!(
                "Installed plugin `{}` v{} to `{}` (sha256={}).",
                rec.id,
                rec.manifest.version,
                rec.install_dir.display(),
                rec.sha256_digest
            );
            Ok(PluginCommandReport {
                action: ACTION_INSTALL.to_owned(),
                formatted_output: formatted,
                plugins: Vec::new(),
                installed: Some(rec),
                validation: None,
                changed: Some(true),
            })
        }
        PluginSubcommand::Remove { name } => {
            let mut store =
                PluginRegistryStore::load(store_dir).map_err(|e| plugin_err_to_core(&e))?;
            let removed = store.remove(&name).map_err(|e| plugin_err_to_core(&e))?;
            let formatted = if removed {
                format!("Removed plugin `{name}`.")
            } else {
                format!("Plugin `{name}` is not installed.")
            };
            Ok(PluginCommandReport {
                action: ACTION_REMOVE.to_owned(),
                formatted_output: formatted,
                plugins: Vec::new(),
                installed: None,
                validation: None,
                changed: Some(removed),
            })
        }
        PluginSubcommand::Enable { name } => {
            let mut store =
                PluginRegistryStore::load(store_dir).map_err(|e| plugin_err_to_core(&e))?;
            let found = store
                .set_enabled(&name, true)
                .map_err(|e| plugin_err_to_core(&e))?;
            let formatted = if found {
                format!("Enabled plugin `{name}`.")
            } else {
                format!("Plugin `{name}` is not installed.")
            };
            Ok(PluginCommandReport {
                action: ACTION_ENABLE.to_owned(),
                formatted_output: formatted,
                plugins: Vec::new(),
                installed: None,
                validation: None,
                changed: Some(found),
            })
        }
        PluginSubcommand::Disable { name } => {
            let mut store =
                PluginRegistryStore::load(store_dir).map_err(|e| plugin_err_to_core(&e))?;
            let found = store
                .set_enabled(&name, false)
                .map_err(|e| plugin_err_to_core(&e))?;
            let formatted = if found {
                format!("Disabled plugin `{name}`.")
            } else {
                format!("Plugin `{name}` is not installed.")
            };
            Ok(PluginCommandReport {
                action: ACTION_DISABLE.to_owned(),
                formatted_output: formatted,
                plugins: Vec::new(),
                installed: None,
                validation: None,
                changed: Some(found),
            })
        }
        PluginSubcommand::Validate { path } => {
            let report = validate_plugin_dir(&path);
            let formatted = format_validation_report(&path, &report);
            if !report.valid {
                return Err(Error::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    formatted,
                )));
            }
            Ok(PluginCommandReport {
                action: ACTION_VALIDATE.to_owned(),
                formatted_output: formatted,
                plugins: Vec::new(),
                installed: None,
                validation: Some(report),
                changed: None,
            })
        }
    }
}

/// Runs `flm plugin` and prints human or JSON output.
///
/// # Errors
/// Returns [`flm_common::Error`] if plugin execution fails.
pub fn run_plugin_cmd(args: &PluginCliArgs, json_output: bool) -> Result<PluginCommandReport> {
    let store_dir = resolve_shared_store_dir(args.store_dir.as_deref());
    let report = execute_plugin_command(args, &store_dir)?;
    if json_output {
        crate::out_json!(&report);
    } else {
        crate::out_println!("{}", report.formatted_output);
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_sample_plugin(dir: &Path) {
        let manifest_dir = dir.join(".claude-plugin");
        std::fs::create_dir_all(&manifest_dir).expect("create manifest dir");
        std::fs::write(
            manifest_dir.join("plugin.json"),
            r#"{
  "name": "sample-cli-plugin",
  "version": "0.1.0",
  "description": "Sample plugin for CLI lifecycle test"
}"#,
        )
        .expect("write plugin.json");
        let skill_dir = dir.join("skills").join("hello-world");
        std::fs::create_dir_all(&skill_dir).expect("create skill dir");
        std::fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: hello-world\ndescription: Say hello\n---\nHello from plugin.\n",
        )
        .expect("write SKILL.md");
    }

    #[test]
    fn plugin_cli_full_lifecycle_validate_install_toggle_remove() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let store_dir = tmp.path().join("store");
        let plugin_src = tmp.path().join("my-plugin");
        create_sample_plugin(&plugin_src);

        let validate = execute_plugin_command(
            &PluginCliArgs {
                store_dir: Some(store_dir.clone()),
                command: Some(PluginSubcommand::Validate {
                    path: plugin_src.clone(),
                }),
            },
            &store_dir,
        )
        .expect("validate succeeds");
        assert_eq!(validate.action, ACTION_VALIDATE);
        assert!(validate.validation.as_ref().is_some_and(|v| v.valid));

        let install = execute_plugin_command(
            &PluginCliArgs {
                store_dir: Some(store_dir.clone()),
                command: Some(PluginSubcommand::Install {
                    source: plugin_src.to_string_lossy().into_owned(),
                    rev: None,
                }),
            },
            &store_dir,
        )
        .expect("install succeeds");
        assert_eq!(
            install.installed.as_ref().map(|r| r.id.as_str()),
            Some("sample-cli-plugin")
        );

        let disable = execute_plugin_command(
            &PluginCliArgs {
                store_dir: Some(store_dir.clone()),
                command: Some(PluginSubcommand::Disable {
                    name: "sample-cli-plugin".to_owned(),
                }),
            },
            &store_dir,
        )
        .expect("disable succeeds");
        assert_eq!(disable.changed, Some(true));

        let listed = execute_plugin_command(
            &PluginCliArgs {
                store_dir: Some(store_dir.clone()),
                command: Some(PluginSubcommand::List),
            },
            &store_dir,
        )
        .expect("list succeeds");
        assert_eq!(listed.plugins.len(), 1);
        assert!(!listed.plugins[0].enabled);

        let enable = execute_plugin_command(
            &PluginCliArgs {
                store_dir: Some(store_dir.clone()),
                command: Some(PluginSubcommand::Enable {
                    name: "sample-cli-plugin".to_owned(),
                }),
            },
            &store_dir,
        )
        .expect("enable succeeds");
        assert_eq!(enable.changed, Some(true));

        let remove = execute_plugin_command(
            &PluginCliArgs {
                store_dir: Some(store_dir.clone()),
                command: Some(PluginSubcommand::Remove {
                    name: "sample-cli-plugin".to_owned(),
                }),
            },
            &store_dir,
        )
        .expect("remove succeeds");
        assert_eq!(remove.changed, Some(true));

        let empty_list = execute_plugin_command(
            &PluginCliArgs {
                store_dir: Some(store_dir.clone()),
                command: Some(PluginSubcommand::List),
            },
            &store_dir,
        )
        .expect("list after remove");
        assert_eq!(empty_list.plugins.len(), 0);
    }

    #[test]
    fn plugin_cli_validate_rejects_missing_manifest() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let empty = tmp.path().join("empty-dir");
        std::fs::create_dir_all(&empty).expect("mkdir");
        let err = execute_plugin_command(
            &PluginCliArgs {
                store_dir: None,
                command: Some(PluginSubcommand::Validate { path: empty }),
            },
            tmp.path(),
        )
        .expect_err("missing manifest must fail");
        assert!(err.to_string().contains("INVALID"));
    }
}
