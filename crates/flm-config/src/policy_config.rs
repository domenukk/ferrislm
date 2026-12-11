#![forbid(unsafe_code)]
//! Unified security policy and resource-cap settings (`[policy]` in `agent.toml`).
//!
//! Centralizes permission-class defaults (`Pure`, `ReadLocal`, `WriteLocal`, `Network`,
//! `Dangerous`), per-tool decision overrides, and hard RAM / step / suspension caps
//! for `monty` Python scripts, `ShellTool` subprocesses, and sandboxed traversal tools.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::schema::{Decision, SessionExecutionMode};

/// Default maximum RAM cap per tool / Python script execution in MiB (64 MiB).
pub const DEFAULT_MAX_TOOL_MEMORY_MB: u64 = 64;

/// Minimum allowed tool RAM cap in MiB (8 MiB).
pub const MIN_TOOL_MEMORY_MB: u64 = 8;

/// Bytes in one mebibyte, used to convert `max_tool_memory_mb` into a byte budget.
const BYTES_PER_MIB: usize = 1024 * 1024;

/// Maximum allowed tool RAM cap in MiB (4096 MiB / 4 GiB).
pub const MAX_TOOL_MEMORY_MB: u64 = 4096;

/// [`MAX_TOOL_MEMORY_MB`] in the pointer-width domain used for byte budgets.
const MAX_TOOL_MEMORY_MB_USIZE: usize = 4096;

// A clamped MiB count is at most `MAX_TOOL_MEMORY_MB`, which must fit in `usize` on every
// supported target for `max_tool_memory_bytes` to be total without a runtime check.
const _: () = assert!(MAX_TOOL_MEMORY_MB_USIZE as u64 == MAX_TOOL_MEMORY_MB);

/// Default maximum number of in-script `llm_tool` calls (`RunProgress::FunctionCall` suspensions)
/// allowed in a single `monty` Python script invocation.
pub const DEFAULT_MAX_PYTHON_SUSPENSIONS: usize = 64;

/// Default maximum compute duration in seconds for a single `monty` Python script invocation.
pub const DEFAULT_MAX_PYTHON_DURATION_SECS: u64 = 10;

/// Default maximum recursion depth for `monty` Python scripts.
pub const DEFAULT_MAX_PYTHON_RECURSION_DEPTH: usize = 128;

/// Default maximum directory/file entries scanned in a single `list_dir` or `search_files` call
/// before cooperative truncation/limiting.
pub const DEFAULT_MAX_TRAVERSAL_ENTRIES: usize = 5_000;

const fn default_approve() -> Decision {
    Decision::Approve
}

const fn default_ask_user() -> Decision {
    Decision::AskUser
}

const fn default_max_tool_memory_mb() -> u64 {
    DEFAULT_MAX_TOOL_MEMORY_MB
}

const fn default_max_python_suspensions() -> usize {
    DEFAULT_MAX_PYTHON_SUSPENSIONS
}

const fn default_max_python_duration_secs() -> u64 {
    DEFAULT_MAX_PYTHON_DURATION_SECS
}

const fn default_max_python_recursion_depth() -> usize {
    DEFAULT_MAX_PYTHON_RECURSION_DEPTH
}

const fn default_max_traversal_entries() -> usize {
    DEFAULT_MAX_TRAVERSAL_ENTRIES
}

/// Policy and resource-cap configuration section (`[policy]` in `agent.toml`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PolicySettingsConfig {
    /// Default decision for `Permission::Pure` tools (e.g. `calculator`, pure `python` math).
    #[serde(default = "default_approve")]
    pub pure: Decision,
    /// Default decision for `Permission::ReadLocal` tools (e.g. `file_read`, `list_dir`).
    #[serde(default = "default_approve")]
    pub read_local: Decision,
    /// Default decision for `Permission::WriteLocal` tools (e.g. `file_write`, `edit_file`).
    #[serde(default = "default_ask_user")]
    pub write_local: Decision,
    /// Default decision for `Permission::Network` tools (e.g. `http_fetch`, `wikipedia`, `web_search`).
    #[serde(default = "default_ask_user")]
    pub network: Decision,
    /// Default decision for `Permission::Dangerous` tools (e.g. `shell`).
    #[serde(default = "default_ask_user")]
    pub dangerous: Decision,
    /// Per-tool explicit decision overrides (`tool_name -> Decision::Approve | AskUser | Deny`).
    #[serde(default)]
    pub tool_overrides: BTreeMap<String, Decision>,
    /// Hard RAM ceiling in MiB for any executed tool (`python`, `shell`, `search_files`).
    /// Executions exceeding this cap are immediately terminated with `ToolError::TooLarge`.
    #[serde(default = "default_max_tool_memory_mb")]
    pub max_tool_memory_mb: u64,
    /// Maximum number of host `llm_tool` calls (`RunProgress::FunctionCall`) a single `python`
    /// script may invoke before being terminated.
    #[serde(default = "default_max_python_suspensions")]
    pub max_python_suspensions: usize,
    /// Maximum active compute duration in seconds for a `python` script (excluding time paused
    /// waiting for user popup confirmation).
    #[serde(default = "default_max_python_duration_secs")]
    pub max_python_duration_secs: u64,
    /// Maximum call-stack recursion depth inside a `python` script.
    #[serde(default = "default_max_python_recursion_depth")]
    pub max_python_recursion_depth: usize,
    /// Maximum number of entries visited by filesystem traversal/find tools before halting.
    #[serde(default = "default_max_traversal_entries")]
    pub max_traversal_entries: usize,
}

impl Default for PolicySettingsConfig {
    fn default() -> Self {
        Self {
            pure: Decision::Approve,
            read_local: Decision::Approve,
            write_local: Decision::AskUser,
            network: Decision::AskUser,
            dangerous: Decision::AskUser,
            tool_overrides: BTreeMap::new(),
            max_tool_memory_mb: DEFAULT_MAX_TOOL_MEMORY_MB,
            max_python_suspensions: DEFAULT_MAX_PYTHON_SUSPENSIONS,
            max_python_duration_secs: DEFAULT_MAX_PYTHON_DURATION_SECS,
            max_python_recursion_depth: DEFAULT_MAX_PYTHON_RECURSION_DEPTH,
            max_traversal_entries: DEFAULT_MAX_TRAVERSAL_ENTRIES,
        }
    }
}

impl PolicySettingsConfig {
    /// Returns the configured hard RAM limit in bytes (`max_tool_memory_mb * 1024 * 1024`),
    /// clamped to `[MIN_TOOL_MEMORY_MB, MAX_TOOL_MEMORY_MB]`.
    #[must_use]
    pub fn max_tool_memory_bytes(&self) -> usize {
        let clamped_mb = self
            .max_tool_memory_mb
            .clamp(MIN_TOOL_MEMORY_MB, MAX_TOOL_MEMORY_MB);
        // `clamped_mb <= MAX_TOOL_MEMORY_MB`, so a failed conversion can only mean the value
        // is beyond the cap: clamping to the cap is the defined outcome, not a fallback.
        let mb_usize = usize::try_from(clamped_mb).unwrap_or(MAX_TOOL_MEMORY_MB_USIZE);
        mb_usize.saturating_mul(BYTES_PER_MIB)
    }

    /// Sets the decision for a named permission class (`pure`, `read_local`, `write_local`,
    /// `network`, `dangerous`). Returns `true` if the class name was valid.
    pub fn set_class_decision(&mut self, class_name: &str, decision: Decision) -> bool {
        match class_name.trim().to_ascii_lowercase().as_str() {
            "pure" => {
                self.pure = decision;
                true
            }
            "read_local" | "read" => {
                self.read_local = decision;
                true
            }
            "write_local" | "write" => {
                self.write_local = decision;
                true
            }
            "network" | "net" => {
                self.network = decision;
                true
            }
            "dangerous" | "exec_shell" | "shell" => {
                self.dangerous = decision;
                true
            }
            _ => false,
        }
    }

    /// Sets or updates a per-tool decision override (`tool_name -> Decision`).
    pub fn set_tool_override(&mut self, tool_name: impl Into<String>, decision: Decision) {
        let clean = tool_name.into().trim().to_owned();
        if !clean.is_empty() {
            self.tool_overrides.insert(clean, decision);
        }
    }

    /// Removes a per-tool decision override.
    pub fn remove_tool_override(&mut self, tool_name: &str) -> Option<Decision> {
        self.tool_overrides.remove(tool_name.trim())
    }

    /// Resolves the effective decision for a permission class given the active [`SessionExecutionMode`].
    #[must_use]
    pub const fn effective_class_decision(
        &self,
        mode: SessionExecutionMode,
        class_decision: Decision,
        is_write_or_dangerous: bool,
    ) -> Decision {
        match mode {
            SessionExecutionMode::Yolo => {
                if matches!(class_decision, Decision::Deny) {
                    Decision::Deny
                } else {
                    Decision::Approve
                }
            }
            SessionExecutionMode::Anonymous | SessionExecutionMode::PlanReadOnly => {
                if is_write_or_dangerous {
                    Decision::Deny
                } else {
                    class_decision
                }
            }
            SessionExecutionMode::Standard => class_decision,
        }
    }
}

/// Type alias for policy decision setting.
pub type PolicyDecisionSetting = Decision;
