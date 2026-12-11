#![forbid(unsafe_code)]
//! `flm permissions list|grant|revoke|clear` CLI surface backed by `RedbPermissionGrantStore` (`L73.G.1`, `L73.G.2`).

use std::path::{Path, PathBuf};

use clap::{Args, Subcommand};
use flm_agent::{PermissionGrantRecord, PermissionGrantScope, policy::PermissionGrantDecision};
use flm_chat::RedbPermissionGrantStore;
use flm_common::{Error, Result};

use super::state_cmd::resolve_shared_store_dir;

/// CLI arguments for `flm permissions` (`L73.G.2`).
#[derive(Args, Debug, Clone, Default)]
pub struct PermissionsCliArgs {
    /// Optional explicit store directory override (populated from global `--store-dir`).
    #[arg(skip)]
    pub store_dir: Option<PathBuf>,
    /// Permissions subcommand (`list`, `grant`, `revoke`, `clear`; defaults to `list`).
    #[command(subcommand)]
    pub command: Option<PermissionsSubcommand>,
}

/// Subcommands for `flm permissions` (`L73.G.2`).
#[derive(Subcommand, Debug, Clone)]
pub enum PermissionsSubcommand {
    /// List all persisted permission grants in `TABLE_PERMISSION_GRANTS`.
    List,
    /// Persist an `Allow` or `Deny` permission grant for `tool_name` and `path_prefix`.
    Grant {
        /// Tool name (e.g. `fs_write`, `http_request`, `shell`).
        tool_name: String,
        /// Allowed path prefix or domain pattern (e.g. `/workspace` or `*`).
        #[arg(default_value = "*")]
        path_prefix: String,
        /// Permission decision or level (`allow`, `deny`, `write_local`, etc.).
        #[arg(long, default_value = "allow")]
        permission: String,
    },
    /// Revoke a permission grant by `grant_id` or `tool_name`.
    Revoke {
        /// Grant ID or tool name to revoke.
        id_or_tool: String,
    },
    /// Clear all persisted permission grants.
    Clear,
}

fn parse_grant_decision(raw: &str) -> Result<PermissionGrantDecision> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "allow" | "grant" => Ok(PermissionGrantDecision::Allow),
        "deny" | "block" => Ok(PermissionGrantDecision::Deny),
        other => Err(Error::InvalidArgument(format!(
            "unrecognized --permission value `{other}` (expected `allow`, `grant`, `deny`, or `block`)"
        ))),
    }
}

/// Column width for `GRANT_ID` in `flm permissions list`.
const COL_GRANT_ID_WIDTH: usize = 28;
/// Column width for `TOOL` in `flm permissions list`.
const COL_TOOL_WIDTH: usize = 16;
/// Column width for `DECISION` in `flm permissions list`.
const COL_DECISION_WIDTH: usize = 14;
/// Divider width for `flm permissions list`.
const PERMISSIONS_TABLE_DIVIDER_WIDTH: usize = 80;

fn execute_permissions_list(store: &RedbPermissionGrantStore, json_output: bool) -> Result<String> {
    let grants = store
        .list_grants()
        .map_err(|e| Error::Io(std::io::Error::other(format!("list_grants failed: {e}"))))?;
    if json_output {
        return serde_json::to_string_pretty(&grants).map_err(Error::Json);
    }
    if grants.is_empty() {
        return Ok("No persisted permission grants.".to_owned());
    }
    let mut lines = Vec::with_capacity(grants.len() + 2);
    lines.push(format!(
        "{:<COL_GRANT_ID_WIDTH$} {:<COL_TOOL_WIDTH$} {:<COL_DECISION_WIDTH$} SCOPE",
        "GRANT_ID", "TOOL", "DECISION"
    ));
    lines.push("-".repeat(PERMISSIONS_TABLE_DIVIDER_WIDTH));
    for g in grants {
        lines.push(format!(
            "{:<COL_GRANT_ID_WIDTH$} {:<COL_TOOL_WIDTH$} {:<COL_DECISION_WIDTH$} {:?} ({})",
            g.grant_id,
            g.tool_name,
            format!("{:?}", g.decision),
            g.scope,
            g.resource_pattern
        ));
    }
    Ok(lines.join("\n"))
}

#[derive(Debug, serde::Serialize)]
struct PermissionsRevokeReportJson<'a> {
    revoked: bool,
    target: &'a str,
}

#[derive(Debug, serde::Serialize)]
struct PermissionsClearReportJson {
    cleared: usize,
}

fn execute_permissions_revoke(
    store: &RedbPermissionGrantStore,
    id_or_tool: &str,
    json_output: bool,
) -> Result<String> {
    let mut removed = store
        .remove_grant(id_or_tool)
        .map_err(|e| Error::Io(std::io::Error::other(format!("remove_grant failed: {e}"))))?;
    if !removed {
        let all = store
            .list_grants()
            .map_err(|e| Error::Io(std::io::Error::other(format!("list_grants failed: {e}"))))?;
        for g in all {
            if g.tool_name == id_or_tool {
                let was_removed = store.remove_grant(&g.grant_id).map_err(|e| {
                    Error::Io(std::io::Error::other(format!("remove_grant failed: {e}")))
                })?;
                tracing::trace!(grant_id = %g.grant_id, was_removed, "removed matching tool grant");
                removed = true;
            }
        }
    }
    if json_output {
        serde_json::to_string_pretty(&PermissionsRevokeReportJson {
            revoked: removed,
            target: id_or_tool,
        })
        .map_err(Error::Json)
    } else {
        Ok(format!("Revoked '{id_or_tool}': {removed}"))
    }
}

fn execute_permissions_clear(
    store: &RedbPermissionGrantStore,
    json_output: bool,
) -> Result<String> {
    let all = store
        .list_grants()
        .map_err(|e| Error::Io(std::io::Error::other(format!("list_grants failed: {e}"))))?;
    let mut count = 0usize;
    for g in all {
        match store.remove_grant(&g.grant_id) {
            Ok(true) => count += 1,
            Ok(false) => {}
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    grant_id = %g.grant_id,
                    "Failed removing permission grant during clear"
                );
            }
        }
    }
    if json_output {
        serde_json::to_string_pretty(&PermissionsClearReportJson { cleared: count })
            .map_err(Error::Json)
    } else {
        Ok(format!("Cleared {count} permission grant(s)."))
    }
}

/// Executes `flm permissions list|grant|revoke|clear` on `store_dir` (`L73.G.1`, `L73.G.2`).
///
/// # Errors
/// Returns an error if `RedbPermissionGrantStore` cannot be opened or updated.
pub fn execute_permissions_command(
    store_dir: &Path,
    command: &PermissionsSubcommand,
    json_output: bool,
) -> Result<String> {
    let store = RedbPermissionGrantStore::open_in_dir(store_dir).map_err(|e| {
        Error::Io(std::io::Error::other(format!(
            "failed opening RedbPermissionGrantStore: {e}"
        )))
    })?;

    match command {
        PermissionsSubcommand::List => execute_permissions_list(&store, json_output),
        PermissionsSubcommand::Grant {
            tool_name,
            path_prefix,
            permission,
        } => {
            let decision = parse_grant_decision(permission)?;
            let grant_id = format!("grant_{}_{}", tool_name.trim(), path_prefix.trim());
            let record = PermissionGrantRecord {
                grant_id: grant_id.clone(),
                scope: PermissionGrantScope::Global,
                tool_name: tool_name.trim().to_owned(),
                resource_pattern: path_prefix.clone(),
                decision,
                created_at_unix_ms: flm_agent::tools::schedule::UnixTimestampMs::now().as_u64(),
            };
            store
                .save_grant(&record)
                .map_err(|e| Error::Io(std::io::Error::other(format!("save_grant failed: {e}"))))?;
            if json_output {
                serde_json::to_string_pretty(&record).map_err(Error::Json)
            } else {
                Ok(format!(
                    "Granted {tool_name} ({decision:?}) with id '{grant_id}'"
                ))
            }
        }
        PermissionsSubcommand::Revoke { id_or_tool } => {
            execute_permissions_revoke(&store, id_or_tool, json_output)
        }
        PermissionsSubcommand::Clear => execute_permissions_clear(&store, json_output),
    }
}

/// Entrypoint invoked by `flm permissions` (`L73.G.2`).
///
/// # Errors
/// Returns an error if `execute_permissions_command` fails.
pub fn run_permissions_cmd(args: &PermissionsCliArgs, json_output: bool) -> Result<()> {
    let store_dir = resolve_shared_store_dir(args.store_dir.as_deref());
    let effective_cmd = args
        .command
        .as_ref()
        .unwrap_or(&PermissionsSubcommand::List);
    let rendered = execute_permissions_command(&store_dir, effective_cmd, json_output)?;
    if !crate::output::is_quiet() {
        crate::output::write_stdout_line(format_args!("{rendered}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_grant_decision_accepts_valid_and_rejects_invalid_flags() {
        assert_eq!(
            parse_grant_decision("allow").expect("allow must parse"),
            PermissionGrantDecision::Allow
        );
        assert_eq!(
            parse_grant_decision("GRANT").expect("grant must parse"),
            PermissionGrantDecision::Allow
        );
        assert_eq!(
            parse_grant_decision("deny").expect("deny must parse"),
            PermissionGrantDecision::Deny
        );
        assert_eq!(
            parse_grant_decision(" block ").expect("block must parse"),
            PermissionGrantDecision::Deny
        );
        for invalid in ["denny", "forbid", "never", "", "read_only"] {
            let err = parse_grant_decision(invalid)
                .expect_err("invalid --permission flag must be rejected");
            assert!(
                matches!(err, Error::InvalidArgument(_)),
                "expected InvalidArgument for `{invalid}`, got {err:?}"
            );
        }
    }
}
