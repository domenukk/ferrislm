#![forbid(unsafe_code)]
//! Unified `FlmConfig` (`FlmConfig`) TOML schema, execution modes, and security policy engine.
//!
//! Provides strongly typed, exhaustive configuration for all ferrisLM frontends and runtime layers,
//! enforcing strict `#[serde(deny_unknown_fields)]` with fail-loud validation.

use std::{fmt, str::FromStr};

use serde::{Deserialize, Serialize};

pub use crate::{
    agent_profiles::{
        AgentProfileConfig, AgentProfileMode, AgentsConfig, CustomCommandConfig,
        EcosystemSourceKind, FormatterRuleConfig, FormattersConfig, InstructionDocument, LspConfig,
        LspServerConfig, PermissionRuleDecision, PermissionsMatrixConfig, ToolPermissionRules,
        glob_match,
    },
    hub::HubConfig,
    sampling::SAMPLING_REASONING_BUDGET_KEY,
    session::{
        AgentTunablesConfig, CHECKPOINT_STRIDE, DEFAULT_ASYNC_UPGRADE_THRESHOLD_MS,
        DEFAULT_MAX_TURN_STEPS, DEFAULT_TOOL_TIMEOUT, DEFAULT_TOOL_TIMEOUT_SECS,
        MAX_POST_CANCEL_STEPS, SESSION_STATE_DEBOUNCE_MS,
    },
};
use crate::{
    defaults::{
        default_app_local_root, default_denylist_paths, default_shell_command_patterns,
        default_shell_deny_patterns,
    },
    error::ConfigError,
    hooks::HookConfig,
};

/// Default schema version for `agent.toml`.
pub const DEFAULT_SCHEMA_VERSION: u32 = 1;
/// Default app-local workspace root relative path.
pub const DEFAULT_APP_LOCAL_ROOT: &str = "~/.local/share/flm/workspaces";
/// Primary relative path for user config (`~/.config/ferrislm/agent.toml`).
pub const DEFAULT_CONFIG_RELATIVE_PATH: &str = ".config/ferrislm/agent.toml";
/// Legacy relative path for user config (`~/.config/flm/agent.toml`).
pub const DEFAULT_LEGACY_CONFIG_RELATIVE_PATH: &str = ".config/flm/agent.toml";
/// Primary system-wide configuration file path (`/etc/ferrislm/agent.toml`).
pub const DEFAULT_SYSTEM_CONFIG_PATH: &str = "/etc/ferrislm/agent.toml";
/// Legacy system-wide configuration file path (`/etc/flm/agent.toml`).
pub const DEFAULT_LEGACY_SYSTEM_CONFIG_PATH: &str = "/etc/flm/agent.toml";
/// String representation for [`Decision::Approve`].
pub const DECISION_APPROVE_STR: &str = "approve";
/// String representation for [`Decision::AskUser`].
pub const DECISION_ASK_USER_STR: &str = "ask_user";
/// String representation for [`Decision::Deny`].
pub const DECISION_DENY_STR: &str = "deny";

/// Security decision outcome for tool/filesystem/network operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Decision {
    /// Operation is authorized and proceeds without interactive prompt.
    Approve,
    /// Operation requires interactive user approval.
    AskUser,
    /// Operation is unauthorized and immediately denied.
    Deny,
}

impl Decision {
    /// Returns the static string representation of this decision.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Approve => DECISION_APPROVE_STR,
            Self::AskUser => DECISION_ASK_USER_STR,
            Self::Deny => DECISION_DENY_STR,
        }
    }
    /// Parses a wire string representation into a [`Decision`].
    #[must_use]
    pub fn parse_str(s: &str) -> Option<Self> {
        match s.trim() {
            DECISION_APPROVE_STR | "allow" => Some(Self::Approve),
            DECISION_ASK_USER_STR | "ask" => Some(Self::AskUser),
            DECISION_DENY_STR | "block" => Some(Self::Deny),
            _ => None,
        }
    }
    /// Returns `true` if the decision is [`Decision::Deny`].
    #[must_use]
    pub const fn is_denied(self) -> bool {
        matches!(self, Self::Deny)
    }
    /// Returns `true` if the decision is [`Decision::Approve`].
    #[must_use]
    pub const fn is_approved(self) -> bool {
        matches!(self, Self::Approve)
    }
    /// Returns `true` if the decision is [`Decision::AskUser`].
    #[must_use]
    pub const fn is_ask_user(self) -> bool {
        matches!(self, Self::AskUser)
    }
    /// Returns `true` if this decision requires user confirmation.
    #[must_use]
    pub const fn requires_user(self) -> bool {
        matches!(self, Self::AskUser)
    }
}

impl fmt::Display for Decision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Execution mode for a conversation or agent run.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "snake_case")]
pub enum SessionExecutionMode {
    /// Full persistence, app-local auto-approval, interactive popups for external files/shell.
    #[default]
    Standard,
    /// Zero disk persistence (RAM-only), disk-mutating tools denied, stealth UI header.
    Anonymous,
    /// Auto-approves operations while strictly enforcing hard denylist guardrails.
    Yolo,
    /// Hard read-only `/plan` mode: restricts tool dispatch to `CapabilitySet::READ_ONLY` (`L78.D.2`).
    PlanReadOnly,
}

impl SessionExecutionMode {
    /// Returns the static string representation of this execution mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Anonymous => "anonymous",
            Self::Yolo => "yolo",
            Self::PlanReadOnly => "plan_read_only",
        }
    }
    /// Returns `true` if this mode is Anonymous.
    #[must_use]
    pub const fn is_anonymous(self) -> bool {
        matches!(self, Self::Anonymous)
    }
    /// Returns `true` if this mode is YOLO.
    #[must_use]
    pub const fn is_yolo(self) -> bool {
        matches!(self, Self::Yolo)
    }
    /// Returns `true` if this mode is `PlanReadOnly` (`L78.D.2`).
    #[must_use]
    pub const fn is_plan_read_only(self) -> bool {
        matches!(self, Self::PlanReadOnly)
    }
    /// Returns `true` if this mode is Standard.
    #[must_use]
    pub const fn is_standard(self) -> bool {
        matches!(self, Self::Standard)
    }
    /// Returns the discrete capability ordering rank (0=Anonymous, 1=Standard, 2=Yolo).
    #[must_use]
    pub const fn capability_rank(self) -> u8 {
        match self {
            Self::Anonymous => 0,
            Self::PlanReadOnly => 1,
            Self::Standard => 2,
            Self::Yolo => 3,
        }
    }
}

impl fmt::Display for SessionExecutionMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Canonical metadata descriptor for a session execution mode (`agent.toml` and UI chip).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionModeDescriptor {
    /// Machine identifier (e.g. `"standard"`, `"anonymous"`, `"yolo"`, `"plan_read_only"`).
    pub id: &'static str,
    /// Human-readable title displayed in settings and menus.
    pub title: &'static str,
    /// Short label displayed inside the composer pill.
    pub chip_label: &'static str,
    /// Detailed description of the safety profile.
    pub description: &'static str,
    /// Whether this mode weakens safety guarantees and elevates risk.
    pub is_elevated_risk: bool,
    /// Whether entering this mode requires explicit user consent confirmation.
    pub requires_consent: bool,
}

/// Canonical table of session execution modes matching the Rust backend SSOT.
pub const ALL_SESSION_MODE_DESCRIPTORS: &[SessionModeDescriptor] = &[
    SessionModeDescriptor {
        id: "standard",
        title: "Standard Mode",
        chip_label: "Standard",
        description: "Full conversation history with auto-approved sandbox writes.",
        is_elevated_risk: false,
        requires_consent: false,
    },
    SessionModeDescriptor {
        id: "anonymous",
        title: "Anonymous Mode",
        chip_label: "Anonymous",
        description: "Zero disk persistence, in-memory volatile session, disk writes blocked.",
        is_elevated_risk: true,
        requires_consent: false,
    },
    SessionModeDescriptor {
        id: "yolo",
        title: "YOLO Mode",
        chip_label: "YOLO",
        description: "Auto-approves tool calls without popups (hard denylists enforced).",
        is_elevated_risk: true,
        requires_consent: true,
    },
    SessionModeDescriptor {
        id: "plan_read_only",
        title: "Plan Mode (Read-Only)",
        chip_label: "Plan",
        description: "Hard read-only planning mode: restricts tool dispatch to read-only tools.",
        is_elevated_risk: false,
        requires_consent: false,
    },
];

/// Canonical list of all session execution mode string identifiers.
pub const ALL_SESSION_MODE_NAMES: &[&str] = &["standard", "anonymous", "yolo", "plan_read_only"];
/// String discriminator for `Interactive` run priority.
pub const RUN_PRIORITY_INTERACTIVE: &str = "interactive";
/// String discriminator for `Background` run priority.
pub const RUN_PRIORITY_BACKGROUND: &str = "background";
/// String discriminator for `Bulk` run priority.
pub const RUN_PRIORITY_BULK: &str = "bulk";

/// Scheduling priority class for an agent run (`docs/agent_core.md` §7.3).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "snake_case")]
pub enum RunPriority {
    /// Foreground active conversation on screen (highest token credit accumulation rate, weight 4).
    Interactive,
    /// Non-foreground conversation or user-initiated background task (weight 2).
    #[default]
    Background,
    /// Autonomous background workload: title generation, summarisation, fan-out indexing (weight 1).
    Bulk,
}

impl RunPriority {
    /// Returns the static string representation of this priority class.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Interactive => RUN_PRIORITY_INTERACTIVE,
            Self::Background => RUN_PRIORITY_BACKGROUND,
            Self::Bulk => RUN_PRIORITY_BULK,
        }
    }
    /// Deficit round-robin credit multiplier weight ($W$).
    #[must_use]
    pub const fn weight(self) -> usize {
        match self {
            Self::Interactive => 4,
            Self::Background => 2,
            Self::Bulk => 1,
        }
    }
    /// Returns `true` if this priority is interactive foreground.
    #[must_use]
    pub const fn is_interactive(self) -> bool {
        matches!(self, Self::Interactive)
    }
    /// Returns `true` if this priority is background.
    #[must_use]
    pub const fn is_background(self) -> bool {
        matches!(self, Self::Background)
    }
    /// Returns `true` if this priority is bulk.
    #[must_use]
    pub const fn is_bulk(self) -> bool {
        matches!(self, Self::Bulk)
    }
}

impl fmt::Display for RunPriority {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Strongly typed binding linking a conversation branch to a backend and model (`docs/agent_core.md` §5.1).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ModelRef {
    /// Backend identifier (e.g. "local", "anthropic", "openai").
    pub backend: String,
    /// Canonical model identifier (e.g. "edge0-8b-instruct", "claude-3-7-sonnet").
    pub model: String,
}

impl ModelRef {
    /// Constructs a new `ModelRef`.
    #[must_use]
    pub fn new(backend: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            backend: backend.into(),
            model: model.into(),
        }
    }

    /// Default local model reference.
    #[must_use]
    pub fn default_local() -> Self {
        Self {
            backend: "local".to_owned(),
            model: "edge0-8b".to_owned(),
        }
    }
}

impl fmt::Display for ModelRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.backend, self.model)
    }
}

impl FromStr for SessionExecutionMode {
    type Err = ConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "standard" => Ok(Self::Standard),
            "anonymous" | "incognito" => Ok(Self::Anonymous),
            "yolo" => Ok(Self::Yolo),
            other => Err(ConfigError::InvalidValue {
                key: "execution.default_mode".to_owned(),
                value: other.to_owned(),
                expected: "'standard', 'anonymous', or 'yolo'".to_owned(),
            }),
        }
    }
}

pub use crate::execution::{
    ApprovalGrantScope, DEFAULT_BACKGROUND_PYTHON_HEAP_LIMIT_MB,
    DEFAULT_BACKGROUND_SERVICE_RAM_LIMIT_MB, ExecutionConfig, FallbackAction,
    MAX_BACKGROUND_PYTHON_HEAP_LIMIT_MB, MAX_BACKGROUND_SERVICE_RAM_LIMIT_MB,
    MIN_BACKGROUND_PYTHON_HEAP_LIMIT_MB, MIN_BACKGROUND_SERVICE_RAM_LIMIT_MB, RamBudgetClass,
};

mod backends;
pub use backends::*;
pub mod code_intelligence;
pub use code_intelligence::*;
pub mod fit_settings;
pub use fit_settings::*;

/// Scheduling and multi-agent concurrency ladder section in `agent.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SchedulingConfig {
    /// Quantum token slice size for deficit round-robin scheduling.
    #[serde(default = "default_quantum_tokens")]
    pub quantum_tokens: usize,
    /// Credit weight assigned to interactive foreground runs.
    #[serde(default = "default_interactive_weight")]
    pub interactive_weight: u32,
    /// Credit weight assigned to background tasks.
    #[serde(default = "default_background_weight")]
    pub background_weight: u32,
    /// Credit weight assigned to bulk operations (title gen, indexing).
    #[serde(default = "default_bulk_weight")]
    pub bulk_weight: u32,
    /// Upper limit on concurrently admitted runs.
    #[serde(default)]
    pub max_concurrent_runs: Option<usize>,
}

impl Default for SchedulingConfig {
    fn default() -> Self {
        Self {
            quantum_tokens: default_quantum_tokens(),
            interactive_weight: default_interactive_weight(),
            background_weight: default_background_weight(),
            bulk_weight: default_bulk_weight(),
            max_concurrent_runs: None,
        }
    }
}

/// Filesystem allowlist section in `agent.toml`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FilesystemAllowlistConfig {
    /// Individual canonical file paths approved for read/write.
    #[serde(default)]
    pub files: Vec<String>,
    /// Directory prefixes approved for read/write.
    #[serde(default)]
    pub directories: Vec<String>,
}

/// Filesystem denylist section in `agent.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FilesystemDenylistConfig {
    /// Hard-blocked paths rejected even in YOLO mode.
    #[serde(default = "default_denylist_paths")]
    pub paths: Vec<String>,
}

impl Default for FilesystemDenylistConfig {
    fn default() -> Self {
        Self {
            paths: default_denylist_paths(),
        }
    }
}

/// Filesystem access control section in `agent.toml`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FilesystemConfig {
    /// Configured allowlist for external files and directories.
    #[serde(default)]
    pub allowlist: FilesystemAllowlistConfig,
    /// Hard-blocked denylist paths.
    #[serde(default)]
    pub denylist: FilesystemDenylistConfig,
}

/// Whether `[shell].use_internal_shell` defaults to the built-in `flm-box` shell.
///
/// Phones default to it: iOS can never spawn host processes, and Android spawns
/// `/system/bin/sh` only after `[shell].enabled_on_mobile` is turned on, so a system-shell
/// default would leave the agent's `shell` tool failing out of the box.
const fn default_use_internal_shell() -> bool {
    cfg!(any(
        feature = "internal-shell",
        target_os = "ios",
        target_os = "android"
    ))
}

/// Desktop and mobile shell execution section in `agent.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShellConfig {
    /// Whether desktop shell command execution is enabled.
    #[serde(default = "default_true")]
    pub enabled_on_desktop: bool,
    /// Whether to use the built-in `flm-box` internal shell (`rg`, `fd`, `jq`, `tree`,
    /// `git`/`jj` over `JjWorkspaceEngine`, `python3` via `monty`) instead of the system shell.
    #[serde(default = "default_use_internal_shell")]
    pub use_internal_shell: bool,
    /// Whether optional unrestricted full desktop shell mode is enabled (`bash`/`$SHELL`).
    #[serde(default)]
    pub full_shell: bool,
    /// Optional explicit shell executable path or name for `full_shell` mode (e.g. `"/bin/bash"`, `"zsh"`).
    #[serde(default)]
    pub shell_program: Option<String>,
    /// Optional default shell interpreter or engine (`"sh"`, `"bash"`, `"zsh"`, `"python"`, `"termux"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_engine: Option<String>,
    /// Whether sandboxed `/system/bin/sh` execution is enabled on Android (`false` by default; iOS never spawns host processes).
    #[serde(default)]
    pub enabled_on_mobile: bool,
    /// Whether Android Termux `$PREFIX` (`/data/data/com.termux/files/usr/bin`) and `RUN_COMMAND` (`apt`/`pkg`) bridge is enabled.
    #[serde(default)]
    pub termux_bridge_enabled: bool,
    /// Command glob/prefix patterns executed without interactive approval.
    #[serde(default = "default_shell_command_patterns")]
    pub command_patterns: Vec<String>,
    /// Hard-blocked destructive shell patterns rejected even in `YOLO/full_shell` mode.
    #[serde(default = "default_shell_deny_patterns")]
    pub deny_patterns: Vec<String>,
    /// Parent environment variable names explicitly passed through to sandboxed shell child
    /// processes (e.g. trusted local daemon socket addresses; secret-shaped names like `*_API_KEY`
    /// and `*_TOKEN` remain unconditionally blocked).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub env_passthrough: Vec<String>,
}

impl ShellConfig {
    /// Canonical engine identifier for Termux (`"termux"`).
    pub const ENGINE_TERMUX: &'static str = "termux";
    /// Canonical engine identifier for Termux Bridge (`"termux_bridge"`).
    pub const ENGINE_TERMUX_BRIDGE: &'static str = "termux_bridge";
    /// Compact alias for Termux Bridge (`"termuxbridge"`).
    pub const ENGINE_TERMUX_BRIDGE_COMPACT: &'static str = "termuxbridge";

    /// Returns `true` when [`ShellConfig::use_internal_shell`] is enabled.
    #[must_use]
    pub const fn is_internal_shell_active(&self) -> bool {
        self.use_internal_shell
    }

    /// Returns `true` when Android Termux bridge execution is enabled (`[shell].termux_bridge_enabled = true`
    /// or `default_engine` / `shell_program` is `"termux"` / `"termux_bridge"`).
    #[must_use]
    pub fn is_termux_bridge_active(&self) -> bool {
        if self.termux_bridge_enabled {
            return true;
        }
        let matches_termux = |s: &str| {
            let trimmed = s.trim();
            trimmed.eq_ignore_ascii_case(Self::ENGINE_TERMUX)
                || trimmed.eq_ignore_ascii_case(Self::ENGINE_TERMUX_BRIDGE)
                || trimmed.eq_ignore_ascii_case(Self::ENGINE_TERMUX_BRIDGE_COMPACT)
        };
        self.default_engine.as_deref().is_some_and(matches_termux)
            || self.shell_program.as_deref().is_some_and(matches_termux)
    }
}

impl Default for ShellConfig {
    fn default() -> Self {
        Self {
            enabled_on_desktop: true,
            use_internal_shell: default_use_internal_shell(),
            full_shell: false,
            shell_program: None,
            default_engine: None,
            enabled_on_mobile: false,
            termux_bridge_enabled: false,
            command_patterns: default_shell_command_patterns(),
            deny_patterns: default_shell_deny_patterns(),
            env_passthrough: Vec::new(),
        }
    }
}

/// Network fetch settings section in `agent.toml`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NetworkConfig {
    /// Permit requests to private RFC 1918 LAN addresses.
    #[serde(default)]
    pub allow_lan_access: bool,
    /// Specific domains explicitly approved.
    #[serde(default)]
    pub allowed_domains: Vec<String>,
    /// Specific domains explicitly blocked.
    #[serde(default)]
    pub blocked_domains: Vec<String>,
}

/// Sandbox settings section in `agent.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SandboxConfig {
    /// App-local directory root where workspace writes are auto-approved.
    #[serde(default = "default_app_local_root")]
    pub app_local_root: String,
    /// Auto-approve writes inside `app_local_root` in standard mode.
    #[serde(default = "default_true")]
    pub allow_app_local_writes_in_standard: bool,
    /// In anonymous mode, strictly forbid all disk writes.
    #[serde(default = "default_true")]
    pub strict_ram_only_in_anonymous: bool,
    /// Allowed origins for interactive web view rendering.
    #[serde(default)]
    pub allowed_origins: Vec<String>,
}

impl Default for SandboxConfig {
    fn default() -> Self {
        Self {
            app_local_root: default_app_local_root(),
            allow_app_local_writes_in_standard: true,
            strict_ram_only_in_anonymous: true,
            allowed_origins: Vec::new(),
        }
    }
}

/// Storage, persistence, and encryption section in `agent.toml`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StorageConfig {
    /// Storage root path for conversation trees and snapshots.
    #[serde(default)]
    pub store_dir: Option<String>,
    /// Whether persistent stores must be AES-GCM encrypted at rest.
    #[serde(default)]
    pub encrypted: bool,
    /// Retention period in days for conversation history.
    #[serde(default)]
    pub retention_days: Option<u32>,
    /// Turn frequency between automatic periodic snapshots.
    #[serde(default)]
    pub snapshot_interval_turns: Option<usize>,
}

pub use crate::server_config::{ServerConfig, ServerTokenConfig, ServerToolsConfig};
mod schema_runtime;
pub use schema_runtime::SpeculativeConfig;

/// Primary strongly typed configuration root for ferrisLM (`agent.toml`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, remote = "Self")]
pub struct FlmConfig {
    /// Schema format version.
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    /// Execution mode preferences.
    #[serde(default)]
    pub execution: ExecutionConfig,
    /// Inference backends configuration.
    #[serde(default)]
    pub backends: BackendsConfig,
    /// Model and request routing.
    #[serde(default)]
    pub routing: RoutingConfig,
    /// Concurrency and scheduling ladder.
    #[serde(default)]
    pub scheduling: SchedulingConfig,
    /// Filesystem access control.
    #[serde(default)]
    pub filesystem: FilesystemConfig,
    /// Shell command execution rules.
    #[serde(default)]
    pub shell: ShellConfig,
    /// Network fetch settings.
    #[serde(default)]
    pub network: NetworkConfig,
    /// Sandboxing rules.
    #[serde(default)]
    pub sandbox: SandboxConfig,
    /// Storage and encryption rules.
    #[serde(default)]
    pub storage: StorageConfig,
    /// HTTP server settings.
    #[serde(default)]
    pub server: ServerConfig,
    /// Voice, Speech-to-Text (host `speech_to_text` plugin), and Text-to-Speech (`flutter_tts`) settings.
    #[serde(default)]
    pub voice: crate::voice::VoiceConfig,
    /// Model Context Protocol (`MCP`) servers and client settings (`mcp.json` / `[mcp]`).
    #[serde(default)]
    pub mcp: crate::mcp::McpConfig,
    /// Tool enablement/disablement and agent self-config permissions (`[tools]`).
    #[serde(default)]
    pub tools: crate::mcp::ToolsConfig,
    /// Unified security policy and resource caps (`[policy]`).
    #[serde(default)]
    pub policy: crate::policy_config::PolicySettingsConfig,
    /// Lifecycle hooks.
    #[serde(default)]
    pub hooks: Vec<HookConfig>,
    /// Resume policy and session persistence tunables (`[session]`).
    #[serde(default)]
    pub session: crate::session::SessionConfig,
    /// Agent runtime loop, tool timeout, and async upgrade tunables (`[agent]`, `L75.J.5`).
    #[serde(default)]
    pub agent: AgentTunablesConfig,
    /// Default generation parameters (`[sampling]`).
    #[serde(default)]
    pub sampling: crate::sampling::SamplingConfig,
    /// Per-device memory budget configuration (`[memory]`).
    #[serde(default, skip_serializing_if = "crate::memory::MemoryConfig::is_empty")]
    pub memory: crate::memory::MemoryConfig,
    /// Model hub credentials, mirror endpoint and download parallelism (`[hub]`, `L84.D.2`).
    #[serde(default)]
    pub hub: HubConfig,
    /// Keyboard shortcuts, chords, contexts, and Vim mode (`[keybindings]`, `L84.J.1`).
    #[serde(
        default,
        skip_serializing_if = "crate::keybindings::KeybindingConfig::is_empty"
    )]
    pub keybindings: crate::keybindings::KeybindingConfig,
    /// App-wide attention banner and native OS system notification settings (`[notifications]`, `L95.D.1`).
    #[serde(
        default,
        skip_serializing_if = "crate::notifications::NotificationConfig::is_default"
    )]
    pub notifications: crate::notifications::NotificationConfig,
    /// Inference engine and MoE routing configuration (`[engine]`, `L83.A.9`).
    #[serde(default, skip_serializing_if = "EngineConfig::is_default")]
    pub engine: EngineConfig,
    /// Unified model tiers (`Tiny`, `Small`, `Large`, `SmallCloud`, `LargeCloud`), first-class remote catalogue models, and smart scheduler settings (`[model_tiers]`).
    #[serde(
        default,
        skip_serializing_if = "crate::model_tiers::ModelTiersConfig::is_default"
    )]
    pub model_tiers: crate::model_tiers::ModelTiersConfig,
    /// Declarative agent profiles (`[agents.<name>]` & `.flm/agents/*.md`, `L132.B.1`).
    #[serde(default, skip_serializing_if = "AgentsConfig::is_default")]
    pub agents: AgentsConfig,
    /// Pattern-matched tool permission matrix (`[permissions.<tool>]`, `L132.B.1`).
    #[serde(default, skip_serializing_if = "PermissionsMatrixConfig::is_default")]
    pub permissions: PermissionsMatrixConfig,
    /// First-class LSP server configurations (`[lsp]`, `L132.B.1`).
    #[serde(default, skip_serializing_if = "LspConfig::is_default")]
    pub lsp: LspConfig,
    /// First-class post-edit code formatter configurations (`[formatters]`, `L132.B.1`).
    #[serde(default, skip_serializing_if = "FormattersConfig::is_default")]
    pub formatters: FormattersConfig,
    /// Discovered zero-migration instruction documents (`CLAUDE.md`, `.cursor/rules/*.mdc`, `.github/copilot-instructions.md`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub instructions: Vec<InstructionDocument>,
    /// Two-stage proactive heartbeat check-in configuration (`[heartbeat]`, `L138.B.1`).
    #[serde(default, skip_serializing_if = "HeartbeatConfig::is_default")]
    pub heartbeat: HeartbeatConfig,
    /// Per-endpoint authenticated inbound HTTP webhook configurations (`[webhooks.<hook_id>]`, `L138.B.1`).
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub webhooks: std::collections::BTreeMap<String, WebhookEndpointConfig>,
    /// Opt-in messaging bot gateway configurations (`[channels]`, `L138.F.1`).
    #[serde(default, skip_serializing_if = "ChannelConfig::is_default")]
    pub channels: ChannelConfig,
    /// Cross-platform Web Sandbox and persistent CDP browser configuration (`[web_sandbox]`, `L138.G.4`).
    #[serde(default, skip_serializing_if = "WebSandboxTomlConfig::is_default")]
    pub web_sandbox: WebSandboxTomlConfig,
    /// Namespaced key/value extensions owned by frontends, CLI or the agent (`[ext]`).
    #[serde(default, skip_serializing_if = "crate::ext::ExtTable::is_empty")]
    pub ext: crate::ext::ExtTable,
    /// Speculative drafting and n-gram cache settings (`[speculative]`, `L140.C.2`).
    #[serde(default, skip_serializing_if = "SpeculativeConfig::is_default")]
    pub speculative: SpeculativeConfig,
    /// Host CPU thread counts, polling, core affinity and priority (`[cpu]`, `L141.A.2`).
    #[serde(default, skip_serializing_if = "CpuConfig::is_default")]
    pub cpu: CpuConfig,
    /// Layer-range pipeline placement across HTTP peers (`[placement]`, `L148.B.1`).
    #[serde(
        default,
        skip_serializing_if = "crate::placement::PlacementConfig::is_default"
    )]
    pub placement: crate::placement::PlacementConfig,
    /// Control vector and adapter configuration (`[adapters]`, `L145.D.1`).
    #[serde(
        default,
        skip_serializing_if = "crate::adapters::AdaptersConfig::is_default"
    )]
    pub adapters: crate::adapters::AdaptersConfig,
}

impl Serialize for FlmConfig {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        Self::serialize(self, serializer)
    }
}

impl<'de> Deserialize<'de> for FlmConfig {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut cfg = Self::deserialize(deserializer)?;
        cfg.reconcile_policy_and_permissions();
        Ok(cfg)
    }
}

/// Type alias for backward compatibility with `AgentConfig`.
pub type AgentConfig = FlmConfig;

impl Default for FlmConfig {
    fn default() -> Self {
        Self {
            schema_version: DEFAULT_SCHEMA_VERSION,
            execution: ExecutionConfig::default(),
            backends: BackendsConfig::default(),
            routing: RoutingConfig::default(),
            scheduling: SchedulingConfig::default(),
            filesystem: FilesystemConfig::default(),
            shell: ShellConfig::default(),
            network: NetworkConfig::default(),
            sandbox: SandboxConfig::default(),
            storage: StorageConfig::default(),
            server: ServerConfig::default(),
            voice: crate::voice::VoiceConfig::default(),
            mcp: crate::mcp::McpConfig::default(),
            tools: crate::mcp::ToolsConfig::default(),
            policy: crate::policy_config::PolicySettingsConfig::default(),
            hooks: Vec::new(),
            session: crate::session::SessionConfig::default(),
            agent: AgentTunablesConfig::default(),
            sampling: crate::sampling::SamplingConfig::default(),
            memory: crate::memory::MemoryConfig::default(),
            hub: HubConfig::default(),
            keybindings: crate::keybindings::KeybindingConfig::default(),
            notifications: crate::notifications::NotificationConfig::default(),
            engine: EngineConfig::default(),
            model_tiers: crate::model_tiers::ModelTiersConfig::default(),
            agents: AgentsConfig::default(),
            permissions: PermissionsMatrixConfig::default(),
            lsp: LspConfig::default(),
            formatters: FormattersConfig::default(),
            instructions: Vec::new(),
            heartbeat: HeartbeatConfig::default(),
            webhooks: std::collections::BTreeMap::new(),
            channels: ChannelConfig::default(),
            web_sandbox: WebSandboxTomlConfig::default(),
            ext: crate::ext::ExtTable::default(),
            speculative: SpeculativeConfig::default(),
            cpu: CpuConfig::default(),
            placement: crate::placement::PlacementConfig::default(),
            adapters: crate::adapters::AdaptersConfig::default(),
        }
    }
}

mod schema_channels;
pub use schema_channels::*;
mod web_sandbox;
pub use web_sandbox::*;
mod shell_safety;
pub use shell_safety::{
    contains_disallowed_shell_allowlist_syntax, contains_shell_chaining_or_redirection,
    dequote_shell_command, match_command_pattern,
};
mod kv_cache;
pub use kv_cache::{
    DEFAULT_CONFIG_SPARSE_KV_ANCHOR_TOKENS, DEFAULT_CONFIG_SPARSE_KV_RECENT_WINDOW,
    KvCacheTypeConfig, MIN_CONFIG_SPARSE_KV_PAGE_TOKENS, STR_CONFIG_CENTROID_ENABLED,
    STR_CONFIG_SPARSE_AUTO, STR_CONFIG_SPARSE_DISABLED, STR_CONFIG_SPARSE_WHT_SKETCH_TOPK,
    STR_KV_TYPE_BF16, STR_KV_TYPE_F32, STR_KV_TYPE_FP8_E4M3, STR_KV_TYPE_WHT_KV4,
    SparseCentroidModeConfig, SparseKvConfig, SparseKvModeConfig,
};
mod schema_grants;
pub use schema_grants::*;
use schema_grants::{
    default_background_weight, default_bulk_weight, default_interactive_weight,
    default_long_context_threshold, default_quantum_tokens, default_routing_target,
    default_schema_version, default_true,
};

pub use crate::security::{
    expand_tilde, is_ssrf_blocked_hostname, is_ssrf_blocked_ip, normalize_path, sanitize_path,
    validate_store_dir,
};
