//! `[execution]` settings section, RAM budget classes, and background service resource limits (`L73.C.3`).

use serde::{Deserialize, Serialize};

use crate::{error::ConfigError, schema::SessionExecutionMode};

/// Default RAM limit (in MiB) for a background service / daemon worker (`L73.C.3`).
pub const DEFAULT_BACKGROUND_SERVICE_RAM_LIMIT_MB: u32 = 256;

/// Minimum user-configurable background service RAM limit in MiB (`L73.C.3`).
pub const MIN_BACKGROUND_SERVICE_RAM_LIMIT_MB: u32 = 64;

/// Maximum user-configurable background service RAM limit in MiB (`L73.C.3`).
pub const MAX_BACKGROUND_SERVICE_RAM_LIMIT_MB: u32 = 2048;

/// Default `monty` Python heap limit (in MiB) for headless background scripts (`L73.C.3`).
pub const DEFAULT_BACKGROUND_PYTHON_HEAP_LIMIT_MB: u32 = 32;

/// Minimum `monty` Python heap limit (in MiB) for headless background scripts (`L73.C.3`).
pub const MIN_BACKGROUND_PYTHON_HEAP_LIMIT_MB: u32 = 8;

/// Maximum `monty` Python heap limit (in MiB) for headless background scripts (`L73.C.3`).
pub const MAX_BACKGROUND_PYTHON_HEAP_LIMIT_MB: u32 = 512;

const fn default_true() -> bool {
    true
}

const fn default_background_service_ram_limit_mb() -> u32 {
    DEFAULT_BACKGROUND_SERVICE_RAM_LIMIT_MB
}

const fn default_background_python_heap_limit_mb() -> u32 {
    DEFAULT_BACKGROUND_PYTHON_HEAP_LIMIT_MB
}

/// Process RAM budget class distinguishing interactive foreground execution from
/// headless background service / daemon worker execution (`L73.C.3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RamBudgetClass {
    /// Interactive foreground session governed by `[memory]` device budgets.
    #[default]
    ForegroundInteractive,
    /// Headless background service / daemon worker governed by `[execution].background_service_ram_limit_mb`.
    BackgroundService,
}

impl RamBudgetClass {
    /// Returns `true` when operating in the background service / daemon budget class.
    #[must_use]
    pub const fn is_background_service(self) -> bool {
        matches!(self, Self::BackgroundService)
    }
}

/// Granular scope selection from interactive permission popups.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalGrantScope {
    /// Approve this single tool execution only.
    AllowOnce,
    /// Approve this tool/path for the duration of the current session.
    AllowForSession,
    /// Add canonical file path permanently to `[filesystem.allowlist].files`.
    AllowThisFileAlways,
    /// Add parent directory permanently to `[filesystem.allowlist].directories`.
    AllowThisFolderAlways,
    /// Deny this single tool execution.
    DenyOnce,
    /// Add path permanently to `[filesystem.denylist].paths`.
    NeverAllowPath,
    /// Run shell command once.
    RunCommandOnce,
    /// Allow this exact shell command for the current session.
    AllowCommandForSession,
    /// Add exact command permanently to `[shell].command_patterns`.
    AllowExactCommandAlways,
    /// Add command prefix glob permanently to `[shell].command_patterns`.
    AllowCommandPrefixAlways,
    /// Add command pattern permanently to `[shell].deny_patterns`.
    NeverAllowCommand,
    /// Immediately abort/stop the active Python script or tool execution turn from the popup.
    AbortScript,
}

/// Action to take when local model backend is unavailable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum FallbackAction {
    /// Prompt the user before routing to a remote fallback.
    #[default]
    Ask,
    /// Queue the run until local resources become available.
    Queue,
    /// Immediately fail the request without routing.
    Fail,
}

/// Execution settings section in `agent.toml` (`[execution]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutionConfig {
    /// Default execution mode for newly created conversations.
    #[serde(default)]
    pub default_mode: SessionExecutionMode,
    /// Require explicit confirmation dialog before activating YOLO mode.
    #[serde(default = "default_true")]
    pub confirm_yolo_activation: bool,
    /// Maximum total RAM budget in MiB for headless background service execution (`L73.C.3`).
    #[serde(default = "default_background_service_ram_limit_mb")]
    pub background_service_ram_limit_mb: u32,
    /// Maximum `monty` Python VM heap budget in MiB for background scheduled scripts (`L73.C.3`).
    #[serde(default = "default_background_python_heap_limit_mb")]
    pub background_python_heap_limit_mb: u32,
}

impl Default for ExecutionConfig {
    fn default() -> Self {
        Self {
            default_mode: SessionExecutionMode::Standard,
            confirm_yolo_activation: true,
            background_service_ram_limit_mb: DEFAULT_BACKGROUND_SERVICE_RAM_LIMIT_MB,
            background_python_heap_limit_mb: DEFAULT_BACKGROUND_PYTHON_HEAP_LIMIT_MB,
        }
    }
}

impl ExecutionConfig {
    /// Validates `[execution]` resource budget bounds (`L73.C.3`).
    ///
    /// # Errors
    /// Returns [`ConfigError::InvalidValue`] if `background_service_ram_limit_mb` is outside
    /// `64..=2048` MiB or `background_python_heap_limit_mb` exceeds `background_service_ram_limit_mb`.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if !(MIN_BACKGROUND_SERVICE_RAM_LIMIT_MB..=MAX_BACKGROUND_SERVICE_RAM_LIMIT_MB)
            .contains(&self.background_service_ram_limit_mb)
        {
            return Err(ConfigError::InvalidValue {
                key: "execution.background_service_ram_limit_mb".to_owned(),
                value: self.background_service_ram_limit_mb.to_string(),
                expected: format!(
                    "an integer in {MIN_BACKGROUND_SERVICE_RAM_LIMIT_MB}..={MAX_BACKGROUND_SERVICE_RAM_LIMIT_MB} MiB"
                ),
            });
        }
        if !(MIN_BACKGROUND_PYTHON_HEAP_LIMIT_MB..=MAX_BACKGROUND_PYTHON_HEAP_LIMIT_MB)
            .contains(&self.background_python_heap_limit_mb)
            || self.background_python_heap_limit_mb > self.background_service_ram_limit_mb
        {
            return Err(ConfigError::InvalidValue {
                key: "execution.background_python_heap_limit_mb".to_owned(),
                value: self.background_python_heap_limit_mb.to_string(),
                expected: format!(
                    "an integer in {MIN_BACKGROUND_PYTHON_HEAP_LIMIT_MB}..={} MiB",
                    self.background_service_ram_limit_mb
                        .min(MAX_BACKGROUND_PYTHON_HEAP_LIMIT_MB)
                ),
            });
        }
        Ok(())
    }
}
