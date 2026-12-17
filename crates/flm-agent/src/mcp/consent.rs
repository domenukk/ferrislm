//! Canonical bridged tool naming, SHA-256 schema digests, and persisted `ConsentRecord`s for
//! write-capable MCP tools (`docs/agent/mcp.md` §3–§5, `L79.A.1`).

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{Arc, RwLock},
};

use serde::{Deserialize, Serialize};

pub use super::transport::jsonrpc::McpToolAnnotations;
use super::transport::jsonrpc::McpToolSpec;
use crate::skills::ConsentRecord;

/// Canonical prefix for MCP tool names registered in `ToolRegistry` (`L79.A.1`).
pub const MCP_CANONICAL_TOOL_PREFIX: &str = "mcp__";

/// Separator between the server id and the raw tool name inside a canonical name.
pub const MCP_CANONICAL_SEPARATOR: &str = "__";

/// Default filename for persisted MCP tool SHA-256 consent records (`L79.A.1`).
pub const MCP_CONSENT_FILENAME: &str = "mcp_consent.json";

/// Explicit allowlist of leading verb tokens that permit an unannotated MCP tool to be classified
/// as [`McpToolAccessMode::ReadOnly`] when no mutating token is present (`L139.D.1`).
pub const READ_ONLY_VERBS: &[&str] = &[
    "get", "list", "read", "search", "find", "query", "fetch", "inspect", "describe", "status",
    "ping", "check", "view", "show", "count",
];

/// Explicit denylist of mutating or dangerous token segments that always classify an unannotated
/// MCP tool as [`McpToolAccessMode::WriteCapable`] (`L139.D.1`).
pub const MUTATING_TOKENS: &[&str] = &[
    "write",
    "edit",
    "delete",
    "remove",
    "create",
    "update",
    "insert",
    "drop",
    "truncate",
    "purge",
    "clear",
    "wipe",
    "destroy",
    "sync",
    "transfer",
    "alter",
    "grant",
    "revoke",
    "exec",
    "run",
    "shell",
    "bash",
    "cmd",
    "command",
    "send",
    "post",
    "put",
    "patch",
    "modify",
    "set",
    "reset",
    "kill",
    "terminate",
    "deploy",
    "push",
    "commit",
    "merge",
    "rebase",
    "chmod",
    "chown",
    "install",
    "uninstall",
    "spawn",
    "launch",
    "invoke",
    "eval",
    "apply",
    "rm",
    "mv",
    "cp",
    "sh",
];

/// Lower-cased substring fragments that unambiguously classify an unannotated MCP tool as write-capable.
const WRITE_CAPABLE_SUBSTRING_MARKERS: [&str; 8] = [
    "write", "delete", "update", "exec", "create", "remove", "modify", "insert",
];

/// Access capability mode of an MCP tool (`L79.A.1`, `L139.D.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum McpToolAccessMode {
    /// Read-only query tool.
    #[default]
    ReadOnly,
    /// Write-capable / state-mutating tool requiring SHA-256 `ConsentRecord` verification before execution.
    WriteCapable,
}

impl McpToolAccessMode {
    /// Stable lower-case label (`read_only` / `write_capable`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ReadOnly => "read_only",
            Self::WriteCapable => "write_capable",
        }
    }

    /// Classifies an MCP tool using explicit MCP 2025-03-26 [`McpToolAnnotations`] when present,
    /// falling back to [`Self::infer_access_mode`] on `tool_name` (`L139.D.1`).
    ///
    /// Precedence:
    /// 1. `destructive_hint == Some(true)` -> [`Self::WriteCapable`] (overrides `read_only_hint`).
    /// 2. `read_only_hint == Some(true)` -> [`Self::ReadOnly`].
    /// 3. `read_only_hint == Some(false)` -> [`Self::WriteCapable`].
    /// 4. Otherwise -> [`Self::infer_access_mode`].
    #[must_use]
    pub fn from_annotations_or_name(
        annotations: Option<&McpToolAnnotations>,
        tool_name: &str,
    ) -> Self {
        if let Some(ann) = annotations {
            if ann.destructive_hint == Some(true) {
                return Self::WriteCapable;
            }
            if ann.read_only_hint == Some(true) {
                return Self::ReadOnly;
            }
            if ann.read_only_hint == Some(false) {
                return Self::WriteCapable;
            }
        }
        Self::infer_access_mode(tool_name)
    }

    /// Closed-by-default classification of an unannotated raw or canonical MCP tool name (`L139.D.1`).
    ///
    /// An unannotated tool is classified as [`Self::ReadOnly`] **only** when:
    /// 1. Its leading alphanumeric token (after stripping any `<server>__` prefix) is in [`READ_ONLY_VERBS`], AND
    /// 2. None of its alphanumeric segments match [`MUTATING_TOKENS`] and no `WRITE_CAPABLE_SUBSTRING_MARKERS` appear.
    ///
    /// All other unannotated tool names default to [`Self::WriteCapable`].
    #[must_use]
    pub fn infer_access_mode(raw_tool_name: &str) -> Self {
        let base_name = raw_tool_name
            .rsplit_once(MCP_CANONICAL_SEPARATOR)
            .map_or(raw_tool_name, |(_, tail)| tail);
        let lower = base_name.trim().to_ascii_lowercase();
        if lower.is_empty() {
            return Self::WriteCapable;
        }
        if WRITE_CAPABLE_SUBSTRING_MARKERS
            .iter()
            .any(|marker| lower.contains(marker))
        {
            return Self::WriteCapable;
        }
        let segments: Vec<&str> = lower
            .split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|s| !s.is_empty())
            .collect();
        if segments.iter().any(|seg| MUTATING_TOKENS.contains(seg)) {
            return Self::WriteCapable;
        }
        let Some(&first_seg) = segments.first() else {
            return Self::WriteCapable;
        };
        if READ_ONLY_VERBS.contains(&first_seg)
            || READ_ONLY_VERBS
                .iter()
                .any(|verb| first_seg.starts_with(verb))
        {
            Self::ReadOnly
        } else {
            Self::WriteCapable
        }
    }
}

/// Closed-by-default classification of an unannotated tool name (`L79.A.1`, `L139.D.1`).
#[must_use]
pub fn infer_access_mode(raw_tool_name: &str) -> McpToolAccessMode {
    McpToolAccessMode::infer_access_mode(raw_tool_name)
}

/// Annotation-aware classification of an MCP tool (`L139.D.1`).
#[must_use]
pub fn infer_access_mode_with_annotations(
    raw_tool_name: &str,
    annotations: Option<&McpToolAnnotations>,
) -> McpToolAccessMode {
    McpToolAccessMode::from_annotations_or_name(annotations, raw_tool_name)
}

/// Maximum length of a canonical [`crate::ToolName`] (`^[a-z][a-z0-9_]{0,63}$`).
const MAX_CANONICAL_MCP_TOOL_NAME_LEN: usize = 64;
/// Number of lowercase hex digest bytes appended (`_xxxxxxxx`) when truncating overlong names.
const TRUNCATED_HASH_SUFFIX_HEX_CHARS: usize = 8;

/// Sanitizes an MCP server ID or tool name segment to lowercase `[a-z0-9_]`.
#[must_use]
fn sanitize_mcp_name_segment(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        let lower = ch.to_ascii_lowercase();
        if lower.is_ascii_lowercase() || lower.is_ascii_digit() || lower == '_' {
            out.push(lower);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        out.push('x');
    }
    out
}

/// Strips a `mcp__{server_id}__` or `{server_id}__` prefix from `tool_name`, if present.
#[must_use]
pub fn strip_server_prefix<'a>(server_id: &str, tool_name: &'a str) -> &'a str {
    let prefix_full = format!("{MCP_CANONICAL_TOOL_PREFIX}{server_id}{MCP_CANONICAL_SEPARATOR}");
    let prefix_short = format!("{server_id}{MCP_CANONICAL_SEPARATOR}");
    if let Some(rest) = tool_name
        .strip_prefix(&prefix_full)
        .or_else(|| tool_name.strip_prefix(&prefix_short))
    {
        return rest;
    }
    let sanitized_server = sanitize_mcp_name_segment(server_id);
    if sanitized_server != server_id {
        let sanitized_full =
            format!("{MCP_CANONICAL_TOOL_PREFIX}{sanitized_server}{MCP_CANONICAL_SEPARATOR}");
        let sanitized_short = format!("{sanitized_server}{MCP_CANONICAL_SEPARATOR}");
        if let Some(rest) = tool_name
            .strip_prefix(&sanitized_full)
            .or_else(|| tool_name.strip_prefix(&sanitized_short))
        {
            return rest;
        }
    }
    tool_name
}

/// Format the canonical `ToolRegistry` name `mcp__{server}__{tool}` (`L79.A.1`).
///
/// Normalizes hyphens, dots, and uppercase characters into valid `ToolName` characters
/// (`^[a-z][a-z0-9_]{0,63}$`) while preserving the raw upstream tool name for wire `tools/call`.
#[must_use]
pub fn canonical_mcp_tool_name(server_id: &str, tool_name: &str) -> String {
    let stripped = strip_server_prefix(server_id, tool_name);
    let safe_server = sanitize_mcp_name_segment(server_id);
    let safe_tool = sanitize_mcp_name_segment(stripped);
    let full =
        format!("{MCP_CANONICAL_TOOL_PREFIX}{safe_server}{MCP_CANONICAL_SEPARATOR}{safe_tool}");
    if full.len() <= MAX_CANONICAL_MCP_TOOL_NAME_LEN {
        return full;
    }
    let hex_digest = crate::skills::compute_skill_sha256_hex(&full);
    let hash_suffix = hex_digest
        .get(..TRUNCATED_HASH_SUFFIX_HEX_CHARS)
        .unwrap_or("00000000");
    let keep_len = MAX_CANONICAL_MCP_TOOL_NAME_LEN
        .saturating_sub(TRUNCATED_HASH_SUFFIX_HEX_CHARS.saturating_add(1));
    let prefix = full.get(..keep_len).unwrap_or(&full);
    format!("{prefix}_{hash_suffix}")
}

/// Canonicalize a [`serde_json::Value`] with lexicographically sorted object keys (`L79.A.1`).
#[must_use]
pub fn canonical_json_string(value: &serde_json::Value) -> String {
    fn sort_value(v: &serde_json::Value) -> serde_json::Value {
        match v {
            serde_json::Value::Object(map) => {
                let mut sorted: Vec<(&String, serde_json::Value)> =
                    map.iter().map(|(k, val)| (k, sort_value(val))).collect();
                sorted.sort_by_key(|(a, _)| *a);
                let mut out = serde_json::Map::with_capacity(sorted.len());
                for (k, val) in sorted {
                    out.insert(k.clone(), val);
                }
                serde_json::Value::Object(out)
            }
            serde_json::Value::Array(arr) => {
                serde_json::Value::Array(arr.iter().map(sort_value).collect())
            }
            other => other.clone(),
        }
    }
    super::log::json_payload_string(&sort_value(value))
}

/// Compute the deterministic SHA-256 hex digest `sha256(server_id || "\0" || tool_name || "\0" || canonical_json(input_schema))` (`docs/agent/mcp.md` §3–§5, `L79.A.1`).
#[must_use]
pub fn compute_mcp_tool_sha256(server_id: &str, spec: &McpToolSpec) -> String {
    let raw_name = strip_server_prefix(server_id, &spec.name);
    let schema_str = canonical_json_string(&spec.input_schema);
    crate::skills::compute_skill_sha256_hex(&format!("{server_id}\0{raw_name}\0{schema_str}"))
}

/// Mutable state behind a [`ConsentStore`].
#[derive(Debug, Default)]
struct ConsentState {
    records: HashMap<String, ConsentRecord>,
    file_path: Option<PathBuf>,
}

/// Shared, cloneable store of SHA-256 [`ConsentRecord`]s keyed by canonical tool name or server id.
///
/// Clones share the same records and file path, so a consent granted through the
/// [`crate::mcp::McpClientManager`] is immediately visible to every bridged tool.
#[derive(Debug, Clone, Default)]
pub struct ConsentStore {
    inner: Arc<RwLock<ConsentState>>,
}

impl ConsentStore {
    /// Creates an empty in-memory store with no backing file.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Path of the backing `mcp_consent.json`, if configured.
    #[must_use]
    pub fn file_path(&self) -> Option<PathBuf> {
        self.inner
            .read()
            .unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "mcp consent read lock poisoned; recovering");
                poisoned.into_inner()
            })
            .file_path
            .clone()
    }

    /// Sets the backing file and merges any records it already contains.
    ///
    /// # Errors
    /// Returns [`std::io::Error`] if an existing file cannot be read or parsed.
    pub fn set_file_path(&self, path: impl Into<PathBuf>) -> std::io::Result<()> {
        let path = path.into();
        let loaded = self.load_from(&path);
        self.inner
            .write()
            .unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "mcp consent write lock poisoned; recovering");
                poisoned.into_inner()
            })
            .file_path = Some(path);
        loaded
    }

    /// Merges records from `path` into memory (a missing file is not an error).
    ///
    /// # Errors
    /// Returns [`std::io::Error`] if reading or parsing fails.
    pub fn load_from(&self, path: &Path) -> std::io::Result<()> {
        let Some(parsed) = read_consent_file(path)? else {
            return Ok(());
        };
        self.inner
            .write()
            .unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "mcp consent write lock poisoned; recovering");
                poisoned.into_inner()
            })
            .records
            .extend(parsed);
        Ok(())
    }

    /// Persists all in-memory records to `path` as pretty JSON.
    ///
    /// # Errors
    /// Returns [`std::io::Error`] if serialization or writing fails.
    pub fn save_to(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let json = {
            let guard = self.inner.read().unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "mcp consent read lock poisoned; recovering");
                poisoned.into_inner()
            });
            serde_json::to_string_pretty(&guard.records).map_err(std::io::Error::other)?
        };
        std::fs::write(path, json)
    }

    /// Records `consent` under `key` (canonical tool name or server id) and persists to the
    /// backing file when one is configured.
    ///
    /// # Errors
    /// Returns [`std::io::Error`] if persisting to the backing file fails.
    pub fn grant(&self, key: impl Into<String>, consent: ConsentRecord) -> std::io::Result<()> {
        let path = {
            let mut guard = self.inner.write().unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "mcp consent write lock poisoned; recovering");
                poisoned.into_inner()
            });
            guard.records.insert(key.into(), consent);
            guard.file_path.clone()
        };
        match path {
            Some(p) => self.save_to(&p),
            None => Ok(()),
        }
    }

    /// Records `consent` under `key` in memory only for the current process/session without
    /// modifying any backing `mcp_consent.json` file on disk.
    pub fn grant_session_only(&self, key: impl Into<String>, consent: ConsentRecord) {
        self.inner
            .write()
            .unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "mcp consent write lock poisoned; recovering");
                poisoned.into_inner()
            })
            .records
            .insert(key.into(), consent);
    }

    /// Looks up the effective consent for a tool.
    ///
    /// The backing file (re-read so out-of-band edits are honoured) takes precedence over
    /// in-memory records; the canonical tool name takes precedence over a server-wide grant.
    #[must_use]
    pub fn lookup(&self, canonical_tool_name: &str, server_id: &str) -> Option<ConsentRecord> {
        let (file_path, mem_record) = {
            let guard = self.inner.read().unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "mcp consent read lock poisoned; recovering");
                poisoned.into_inner()
            });
            let mem = guard
                .records
                .get(canonical_tool_name)
                .or_else(|| guard.records.get(server_id))
                .cloned();
            (guard.file_path.clone(), mem)
        };
        let file_record = file_path.as_deref().and_then(|p| match read_consent_file(p) {
            Ok(Some(map)) => map
                .get(canonical_tool_name)
                .or_else(|| map.get(server_id))
                .cloned(),
            Ok(None) => None,
            Err(err) => {
                tracing::warn!(path = %p.display(), error = %err, "failed re-reading mcp_consent.json");
                None
            }
        });
        file_record.or(mem_record)
    }

    /// Snapshot of all in-memory records.
    #[must_use]
    pub fn snapshot(&self) -> HashMap<String, ConsentRecord> {
        self.inner
            .read()
            .unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "mcp consent read lock poisoned; recovering");
                poisoned.into_inner()
            })
            .records
            .clone()
    }
}

/// Reads and parses a consent file; `Ok(None)` when the file does not exist.
fn read_consent_file(path: &Path) -> std::io::Result<Option<HashMap<String, ConsentRecord>>> {
    if !path.is_file() {
        return Ok(None);
    }
    let raw = std::fs::read_to_string(path)?;
    let parsed: HashMap<String, ConsentRecord> =
        serde_json::from_str(&raw).map_err(std::io::Error::other)?;
    Ok(Some(parsed))
}

/// Outcome of verifying a write-capable tool's live schema digest against its consent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConsentVerdict {
    /// A consent record matches both the registered and the live digest.
    Verified,
    /// No matching record, or the live schema drifted from the consented one.
    Rejected {
        /// SHA-256 of the schema the server advertises right now.
        live_sha256: String,
        /// SHA-256 recorded when the tool was registered.
        registered_sha256: String,
        /// SHA-256 stored in the consent record, if any record exists.
        consented_sha256: Option<String>,
    },
}

/// Verifies `live_sha256` against the registered digest and the stored consent.
#[must_use]
pub fn verify_consent(
    record: Option<&ConsentRecord>,
    live_sha256: &str,
    registered_sha256: &str,
) -> ConsentVerdict {
    let matches = record.is_some_and(|c| c.hash == live_sha256 && live_sha256 == registered_sha256);
    if matches {
        ConsentVerdict::Verified
    } else {
        ConsentVerdict::Rejected {
            live_sha256: live_sha256.to_owned(),
            registered_sha256: registered_sha256.to_owned(),
            consented_sha256: record.map(|c| c.hash.clone()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_infer_access_mode_classifies_write_and_read_tools() {
        for write_tool in [
            "write_file",
            "delete_record",
            "update_issue",
            "exec_sql",
            "run_command",
            "bash_eval",
            "create_branch",
            "remove_file",
            "git_push",
            "http_post",
            "http_put",
            "apply_patch",
            "drop_table",
            "insert_row",
            "set_config",
            "send_message",
            "git_commit",
            "git_reset",
            "sync_database",
            "transfer_funds",
            "truncate_table",
            "flush_cache",
            "do_something",
            "refresh_status",
            "get_and_delete",
            "list_and_remove",
        ] {
            assert_eq!(
                infer_access_mode(write_tool),
                McpToolAccessMode::WriteCapable,
                "expected {write_tool} to be classified as WriteCapable"
            );
        }
        for read_tool in [
            "read_file",
            "search_code",
            "list_directory",
            "get_dataset_info",
            "fetch_output_logs",
            "status_check",
            "inspect_branch",
            "describe_table",
            "query_rows",
            "find_symbol",
            "ping_server",
            "view_log",
            "show_diff",
            "count_items",
        ] {
            assert_eq!(
                infer_access_mode(read_tool),
                McpToolAccessMode::ReadOnly,
                "expected {read_tool} to be classified as ReadOnly"
            );
        }
    }

    #[test]
    fn canonical_mcp_tool_name_sanitizes_hyphens_case_and_length() {
        let hyphen = canonical_mcp_tool_name("local-flm", "read-file.v2");
        assert_eq!(hyphen, "mcp__local_flm__read_file_v2");
        assert!(crate::ToolName::try_new(hyphen).is_ok());

        let camel = canonical_mcp_tool_name("GitHub-Server", "createIssue");
        assert_eq!(camel, "mcp__github_server__createissue");
        assert!(crate::ToolName::try_new(camel).is_ok());

        let stripped = strip_server_prefix("local-flm", "mcp__local_flm__calculator");
        assert_eq!(stripped, "calculator");

        let long_name = canonical_mcp_tool_name(
            "very-long-enterprise-mcp-server-identifier",
            "extremely_verbose_external_tool_operation_name_v2",
        );
        assert_eq!(long_name.len(), MAX_CANONICAL_MCP_TOOL_NAME_LEN);
        assert!(crate::ToolName::try_new(long_name).is_ok());
    }
}
