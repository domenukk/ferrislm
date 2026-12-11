//! Closed set of configuration mutations ([`ConfigPatch`]).
//!
//! Every frontend — Flutter over FFI, the `flm config` CLI, the agent's config tool — mutates
//! `agent.toml` through exactly one of these variants. The loader applies them in order to the
//! user layer, validates the result, persists it atomically and re-resolves the precedence chain
//! (see `docs/design/persistence_and_resume.md` §2.3).

pub mod advanced;
mod apply;
mod document;
mod remote_catalogue;
pub mod validation;

pub use advanced::{
    AppendHookPatchData, CodeIntelligencePatchData, CpuExecutionPatchData, MemoryBudgetPatchData,
    PatchFieldUpdate, PlacementAndAdaptersPatchData, SpeculativeDecodingPatchData,
    SpeculativeModePatch, decode_config_patch_json_value,
};
use serde::{Deserialize, Serialize};
pub use validation::*;

#[cfg(test)]
use crate::{error::ConfigError, sampling::FiniteF64, schema::FlmConfig};
use crate::{
    ext::ExtKeyName,
    mcp::McpServerExposureScope,
    model_tiers::RemoteModelEntryConfig,
    schema::{Decision, EngineMoeConfig, SessionExecutionMode},
    session::{ArtifactCleanupPolicy, AutoresumePolicy, TrajectoryCompressionMode},
    tiers::{ModelTierSlot, OrchestratorSubagentMode},
    voice::TtsResponseMode,
};

/// Identifier used when a remote backend is created implicitly by [`ConfigPatch::RemoteEndpoint`].
pub const IMPLICIT_REMOTE_BACKEND_ID: &str = "remote";

/// One strongly typed mutation of the user configuration layer.
///
/// Variants are applied in the order given to [`crate::ConfigLoader::apply_patches`]; a
/// [`ConfigPatch::RawTomlOverride`] replaces everything applied before it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ConfigPatch {
    /// `[voice].tts_response_mode`.
    TtsResponseMode(TtsResponseMode),
    /// `[execution].default_mode` — the mode new sessions start in.
    DefaultSessionMode(SessionExecutionMode),
    /// `[routing].default` (`"local"` or a remote backend id).
    DefaultBackend(String),
    /// `[backends.remote[0]].endpoint`; creates the backend when none exists.
    RemoteEndpoint(String),
    /// `[backends.remote[0]].default_model`; creates the backend when none exists (`None` or empty clears).
    RemoteDefaultModel(Option<String>),
    /// `[backends.remote[0]].provider`; creates the backend when none exists (`None` or empty clears).
    RemoteProvider(Option<String>),
    /// `[backends.local].model_path`.
    LocalModelPath(String),
    /// `[routing].allowed_models`.
    AllowedModels(Vec<String>),
    /// `[tools].allow_agent_config_edit`.
    AllowAgentConfigEdit(bool),
    /// Toggle one built-in or bridged tool in `[tools.enabled_tools]`.
    ToolEnabled {
        /// Canonical tool name (e.g. `shell`, `web_fetch`).
        tool: String,
        /// Desired enabled state.
        enabled: bool,
    },
    /// Toggle one tool specifically for the embedded Python (`monty`) sandbox in `[tools.python_enabled_tools]`.
    PythonToolEnabled {
        /// Canonical tool name (e.g. `http_request`, `calculator`).
        tool: String,
        /// Desired enabled state inside Python.
        enabled: bool,
    },
    /// `[tools].python_enable_requests`.
    PythonEnableRequests(bool),
    /// `[tools].python_enable_vfs`.
    PythonEnableVfs(bool),
    /// Toggle one MCP server in `[mcp.servers.<id>]`.
    McpServerEnabled {
        /// Server identifier under `[mcp.servers]`.
        server_id: String,
        /// Desired enabled state.
        enabled: bool,
    },
    /// `[mcp].expose_builtin_tools_as_server`.
    McpExposeBuiltinToolsAsServer(bool),
    /// `[mcp].server_exposure_scope`.
    McpServerExposureScope(McpServerExposureScope),
    /// `[mcp].server_auth_token` (`None` clears the token).
    McpServerAuthToken(Option<String>),
    /// Toggle a single tool override under `[mcp.servers.<server_id>.tool_overrides]`.
    McpServerToolOverride {
        /// Server identifier under `[mcp.servers]`.
        server_id: String,
        /// Tool name advertised by the MCP server.
        tool: String,
        /// Desired enabled state.
        enabled: bool,
    },
    /// Import a standard `mcp.json` document into `[mcp]`.
    ImportMcpJson(String),
    /// `[session].autoresume`.
    Autoresume(AutoresumePolicy),
    /// `[session].compress_after_days`.
    SessionCompressAfterDays(u32),
    /// `[session].compression_mode`.
    SessionCompressionMode(TrajectoryCompressionMode),
    /// `[session].retention_days`.
    SessionRetentionDays(u32),
    /// `[session].max_retained_conversations`.
    SessionMaxRetainedConversations(u32),
    /// `[session].artifact_cleanup_policy`.
    SessionArtifactCleanupPolicy(ArtifactCleanupPolicy),
    /// `[session].artifact_retention_days`.
    SessionArtifactRetentionDays(u32),
    /// `[session].max_artifact_versions`.
    SessionMaxArtifactVersions(u32),
    /// `[session].prune_unreferenced_attachments`.
    SessionPruneUnreferencedAttachments(bool),
    /// `[session].preserve_bookmarked_conversations`.
    SessionPreserveBookmarkedConversations(bool),
    /// `[session].maintenance_batch_size`.
    SessionMaintenanceBatchSize(usize),
    /// `[backends.local].max_context` in tokens.
    LocalMaxContext(usize),
    /// `[sampling].temperature`.
    SamplingTemperature(f64),
    /// `[sampling].top_p`.
    SamplingTopP(f64),
    /// `[sampling].max_output_tokens`.
    SamplingMaxOutputTokens(u32),
    /// `[sampling].seed`; `None` clears the fixed seed.
    SamplingSeed(Option<u64>),
    /// `[execution].background_service_ram_limit_mb` (`L73.C.3`).
    BackgroundServiceRamLimitMb(u32),
    /// `[execution].background_python_heap_limit_mb` (`L73.C.3`).
    BackgroundPythonHeapLimitMb(u32),
    /// `[shell].command_patterns` allowlist patterns (`L78.F.2`).
    ShellCommandPatterns(Vec<String>),
    /// `[shell].use_internal_shell` (`true` uses built-in `flm-box` shell instead of `/bin/sh`).
    ShellUseInternalShell(bool),
    /// `[shell].full_shell` (`true` allows full desktop shell execution).
    ShellFullShell(bool),
    /// `[shell].enabled_on_mobile` (`true` allows shell execution on mobile targets such as Android).
    ShellEnabledOnMobile(bool),
    /// `[shell].termux_bridge_enabled` (`true` enables Android Termux `$PREFIX` and `RUN_COMMAND` `apt`/`pkg` bridge).
    ShellTermuxBridgeEnabled(bool),
    /// `[shell].default_engine` default shell interpreter or engine (`"sh"`, `"bash"`, `"zsh"`, `"python"`, `"termux"`).
    ShellDefaultEngine(String),
    /// `[agent].tool_timeout_secs` (`L108.A.1`, `L108.B.1`).
    AgentToolTimeoutSecs(u64),
    /// `[policy].<class_name>` permission-class default decision (`L147.A.2`).
    PolicyClassDecision {
        /// Permission class name (`pure`, `read_local`, `write_local`, `network`, `dangerous`).
        class_name: String,
        /// Decision (`approve`, `ask_user`, `deny`).
        decision: Decision,
    },
    /// `[policy.tool_overrides].<tool>` per-tool decision override (`L147.A.2`).
    PolicyToolOverride {
        /// Canonical tool identifier (e.g. `read_file`, `write_file`, `web_fetch`, `shell`).
        tool: String,
        /// Decision (`approve`, `ask_user`, `deny`).
        decision: Decision,
    },
    /// `[filesystem.allowlist].files` canonical file allowlist (`L147.A.2`).
    PolicyAllowlistFiles(Vec<String>),
    /// `[filesystem.allowlist].directories` canonical directory prefix allowlist (`L147.A.2`).
    PolicyAllowlistDirectories(Vec<String>),
    /// `[network].allow_lan_access` private RFC 1918 LAN access toggle (`L147.A.2`).
    SandboxAllowLan(bool),
    /// `[policy]` sandbox resource ceilings (`max_tool_memory_mb`, `max_python_suspensions`, `max_traversal_entries`) (`L147.A.2`).
    SandboxLimits {
        /// Hard RAM ceiling in MiB per tool/script execution.
        max_tool_memory_mb: u64,
        /// Max host tool-call suspensions in a single `monty` Python script.
        max_python_suspensions: usize,
        /// Max directory/file entries visited in a single traversal call.
        max_traversal_entries: usize,
    },
    /// Set one `[ext]` key.
    ExtSet {
        /// Namespaced key, e.g. `ui.theme_mode`.
        key: ExtKeyName,
        /// Scalar or list-of-string value.
        value: toml::Value,
    },
    /// Remove one `[ext]` key; removing an absent key is not an error.
    ExtRemove(ExtKeyName),
    /// `[model_tiers.active.<slot>]` (`L150.A.3`).
    ModelTierSlotActive {
        /// Active model tier slot (`tiny`, `small`, `large`, `small_cloud`, `large_cloud`).
        slot: ModelTierSlot,
        /// Model identifier to assign, or `None` to clear.
        model_id: Option<String>,
    },
    /// Upsert one `[[model_tiers.remote_models]]` entry and optionally assign its active cloud tier slot.
    UpsertRemoteCatalogueModel {
        /// Remote/cloud model entry to insert or update in-place by canonical ID.
        entry: Box<RemoteModelEntryConfig>,
        /// Optional active cloud tier slot (`SmallCloud` or `LargeCloud`).
        assign_active_tier: Option<ModelTierSlot>,
    },
    /// Remove one `[[model_tiers.remote_models]]` entry by canonical ID and clear matching active cloud slots.
    RemoveRemoteCatalogueModel {
        /// Canonical model catalogue ID (e.g. `"anthropic/claude-sonnet-4-5"`).
        id: String,
    },
    /// Enable or disable an on-device OS system model (`[[model_tiers.os_system_models]]`) and clear active local slots when disabled.
    SetOsSystemCatalogueModelEnabled {
        /// OS system model identifier or preset slug (e.g. `"os/android-gemini-nano"`).
        id: String,
        /// Desired enabled state.
        enabled: bool,
    },
    /// Tag a model in `[model_tiers]` (`[[model_tiers.remote_models]]` or `[model_tiers.local_tags]`) with a candidate size tier.
    SetModelSizeTierTag {
        /// Canonical model identifier (local checkpoint, OS system model, or remote catalogue ID).
        model_id: String,
        /// Assigned size tier slot (`Tiny`..`XLarge` for local/OS, `SmallCloud`..`LargeCloud` for cloud).
        tier: ModelTierSlot,
    },
    /// `[model_tiers.subagent_role_tiers.<role>]` (`L150.A.3`).
    SubagentRoleTier {
        /// Specialist subagent role name (e.g. `"explore"`, `"coder"`, `"plan"`, `"verifier"`, `"reviewer"`).
        role: String,
        /// Assigned model tier slot.
        slot: ModelTierSlot,
    },
    /// `[model_tiers].orchestrator_subagent_mode` prefix- & residency-aware subagent wave mode (`L194.B`).
    OrchestratorSubagentMode(OrchestratorSubagentMode),
    /// `[scheduling]` token concurrency ladder and deficit round-robin weights (`L150.B.1`).
    SchedulingLimits {
        /// Quantum token slice size for deficit round-robin scheduling (`> 0`).
        quantum_tokens: usize,
        /// Credit weight assigned to interactive foreground runs (`> 0`).
        interactive_weight: u32,
        /// Credit weight assigned to background tasks (`> 0`).
        background_weight: u32,
        /// Credit weight assigned to bulk operations (`> 0`).
        bulk_weight: u32,
        /// Upper limit on concurrently admitted runs (`None` for unlimited, or `Some(> 0)`).
        max_concurrent_runs: Option<usize>,
    },
    /// `[engine].wgpu_shader_bounds` native `wgpu` shader bounds-check policy (`L192.B`).
    WgpuShaderBounds(crate::schema::WgpuShaderBoundsConfig),
    /// `[engine.moe]` dynamic Top-$p$ routing and cold-tail pruning configuration (`L150.B.2`).
    EngineMoe(EngineMoeConfig),
    /// `[agent]` runtime loop and tool execution tunables (`L150.B.3`).
    AgentTunables {
        /// Maximum number of agent loop steps per turn (`1..=500`).
        max_turn_steps: usize,
        /// Tool execution timeout in seconds (`1..=86_400`).
        tool_timeout_secs: u64,
        /// Threshold in milliseconds before a blocking tool call upgrades to an async job (`100..=600_000`).
        async_upgrade_threshold_ms: u64,
    },
    /// `[notifications]` system alerts, sound chime, and attention banner preferences (`L150.C.1`).
    NotificationSettings {
        /// Enable native OS desktop/mobile notifications (`os_notifications_on_decision`, `os_notifications_on_completion`).
        system_notifications: bool,
        /// Enable completion & decision approval sound chime (`cli_terminal_bell_on_decision`).
        sound: bool,
        /// Enable in-app attention banners (`in_app_decision_banners`, `in_app_completion_banners`).
        attention_banner: bool,
    },
    /// `[keybindings]` modal Vim mode and leader key configuration (`L150.C.2`).
    Keybindings {
        /// Enable modal Vim editing (`INSERT` / `NORMAL` / `VISUAL` mode).
        vim_mode: bool,
        /// Modal Vim leader key (`"<Space>"`, `","`, `"\\"`).
        leader_key: String,
    },
    /// `[hub]` download mirror endpoint, parallel file transfers, and token secret reference (`L150.F.1`).
    HubSettings {
        /// Absolute `http(s)` base URL of a Hugging Face compatible mirror (`None` or empty clears).
        endpoint: Option<String>,
        /// Upper bound on concurrently transferred repository files (`1..=32`).
        max_parallel_files: Option<usize>,
        /// Optional token secret reference (`env:...`, `keychain:...`, or keychain key; empty clears).
        token: Option<String>,
    },
    /// `[storage]` conversation retention window and periodic snapshot turn stride (`L150.F.2`).
    StorageRetention {
        /// Conversation history retention period in days (`None` for unlimited).
        retention_days: Option<u32>,
        /// Turn frequency between automatic periodic snapshots (`>= 1`, or `None` for default).
        snapshot_interval_turns: Option<usize>,
    },
    /// `[sampling]` default generation parameters (`temperature`, `top_p`, `top_k`, `max_tokens`) (`L150.F.3`).
    SamplingDefaults {
        /// Softmax temperature in `0.0..=2.0`.
        temperature: Option<f32>,
        /// Nucleus sampling threshold in `(0.0, 1.0]`.
        top_p: Option<f32>,
        /// Top-$k$ candidate cutoff (`>= 1`).
        top_k: Option<usize>,
        /// Maximum output tokens per turn (`1..=1_048_576`).
        max_tokens: Option<usize>,
    },
    /// `[lsp]` and `[formatters]` code-intelligence toggles (`L181.D`).
    CodeIntelligence(CodeIntelligencePatchData),
    /// `[cpu]` thread count, polling, priority, and repack settings (`L181.D`).
    CpuExecution(CpuExecutionPatchData),
    /// `[speculative]` drafting mode, n-gram cache, draft model, and acceptance bounds (`L181.D`).
    SpeculativeDecoding(SpeculativeDecodingPatchData),
    /// `[engine.placement]`, `[placement]`, and `[adapters]` configuration (`L181.D`).
    PlacementAndAdapters(PlacementAndAdaptersPatchData),
    /// `[memory]` coexistence mode and RAM cap (`L181.D`).
    MemoryBudget(MemoryBudgetPatchData),
    /// Append a `[[hooks]]` command entry (`L181.D`).
    AppendHook(AppendHookPatchData),
    /// Remove all `[[hooks]]` entries (`L181.D`).
    ClearHooks,
    /// Validated JSON-encoded [`ConfigPatch`] payload (`L181.D`).
    StructuredJson(String),
    /// Apply a sequence of configuration patches atomically in order while preserving non-user layers.
    Batch(Vec<Self>),
    /// Parse a full or partial TOML document and replace `config` after validation.
    RawTomlOverride(String),
}

impl ConfigPatch {
    /// Stable machine name of the variant, used for provenance and audit logs.
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::TtsResponseMode(_) => "tts_response_mode",
            Self::DefaultSessionMode(_) => "default_session_mode",
            Self::DefaultBackend(_) => "default_backend",
            Self::RemoteEndpoint(_) => "remote_endpoint",
            Self::RemoteDefaultModel(_) => "remote_default_model",
            Self::RemoteProvider(_) => "remote_provider",
            Self::LocalModelPath(_) => "local_model_path",
            Self::AllowedModels(_) => "allowed_models",
            Self::AllowAgentConfigEdit(_) => "allow_agent_config_edit",
            Self::ToolEnabled { .. } => "tool_enabled",
            Self::PythonToolEnabled { .. } => "python_tool_enabled",
            Self::PythonEnableRequests(_) => "python_enable_requests",
            Self::PythonEnableVfs(_) => "python_enable_vfs",
            Self::McpServerEnabled { .. } => "mcp_server_enabled",
            Self::McpExposeBuiltinToolsAsServer(_) => "mcp_expose_builtin_tools_as_server",
            Self::McpServerExposureScope(_) => "mcp_server_exposure_scope",
            Self::McpServerAuthToken(_) => "mcp_server_auth_token",
            Self::McpServerToolOverride { .. } => "mcp_server_tool_override",
            Self::ImportMcpJson(_) => "import_mcp_json",
            Self::Autoresume(_) => "autoresume",
            Self::SessionCompressAfterDays(_) => "session_compress_after_days",
            Self::SessionCompressionMode(_) => "session_compression_mode",
            Self::SessionRetentionDays(_) => "session_retention_days",
            Self::SessionMaxRetainedConversations(_) => "session_max_retained_conversations",
            Self::SessionArtifactCleanupPolicy(_) => "session_artifact_cleanup_policy",
            Self::SessionArtifactRetentionDays(_) => "session_artifact_retention_days",
            Self::SessionMaxArtifactVersions(_) => "session_max_artifact_versions",
            Self::SessionPruneUnreferencedAttachments(_) => {
                "session_prune_unreferenced_attachments"
            }
            Self::SessionPreserveBookmarkedConversations(_) => {
                "session_preserve_bookmarked_conversations"
            }
            Self::SessionMaintenanceBatchSize(_) => "session_maintenance_batch_size",
            Self::LocalMaxContext(_) => "local_max_context",
            Self::SamplingTemperature(_) => "sampling_temperature",
            Self::SamplingTopP(_) => "sampling_top_p",
            Self::SamplingMaxOutputTokens(_) => "sampling_max_output_tokens",
            Self::SamplingSeed(_) => "sampling_seed",
            Self::BackgroundServiceRamLimitMb(_) => "background_service_ram_limit_mb",
            Self::BackgroundPythonHeapLimitMb(_) => "background_python_heap_limit_mb",
            Self::ShellCommandPatterns(_) => "shell_command_patterns",
            Self::ShellUseInternalShell(_) => "shell_use_internal_shell",
            Self::ShellFullShell(_) => "shell_full_shell",
            Self::ShellEnabledOnMobile(_) => "shell_enabled_on_mobile",
            Self::ShellTermuxBridgeEnabled(_) => "shell_termux_bridge_enabled",
            Self::ShellDefaultEngine(_) => "shell_default_engine",
            Self::AgentToolTimeoutSecs(_) => "agent_tool_timeout_secs",
            Self::PolicyClassDecision { .. } => "policy_class_decision",
            Self::PolicyToolOverride { .. } => "policy_tool_override",
            Self::PolicyAllowlistFiles(_) => "policy_allowlist_files",
            Self::PolicyAllowlistDirectories(_) => "policy_allowlist_directories",
            Self::SandboxAllowLan(_) => "sandbox_allow_lan",
            Self::SandboxLimits { .. } => "sandbox_limits",
            Self::ExtSet { .. } => "ext_set",
            Self::ExtRemove(_) => "ext_remove",
            Self::ModelTierSlotActive { .. } => "model_tier_slot_active",
            Self::UpsertRemoteCatalogueModel { .. } => "upsert_remote_catalogue_model",
            Self::RemoveRemoteCatalogueModel { .. } => "remove_remote_catalogue_model",
            Self::SetOsSystemCatalogueModelEnabled { .. } => {
                "set_os_system_catalogue_model_enabled"
            }
            Self::SetModelSizeTierTag { .. } => "set_model_size_tier_tag",
            Self::SubagentRoleTier { .. } => "subagent_role_tier",
            Self::OrchestratorSubagentMode(_) => "orchestrator_subagent_mode",
            Self::SchedulingLimits { .. } => "scheduling_limits",
            Self::WgpuShaderBounds(_) => "wgpu_shader_bounds",
            Self::EngineMoe(_) => "engine_moe",
            Self::AgentTunables { .. } => "agent_tunables",
            Self::NotificationSettings { .. } => "notification_settings",
            Self::Keybindings { .. } => "keybindings",
            Self::HubSettings { .. } => "hub_settings",
            Self::StorageRetention { .. } => "storage_retention",
            Self::SamplingDefaults { .. } => "sampling_defaults",
            Self::CodeIntelligence(_) => "code_intelligence",
            Self::CpuExecution(_) => "cpu_execution",
            Self::SpeculativeDecoding(_) => "speculative_decoding",
            Self::PlacementAndAdapters(_) => "placement_and_adapters",
            Self::MemoryBudget(_) => "memory_budget",
            Self::AppendHook(_) => "append_hook",
            Self::ClearHooks => "clear_hooks",
            Self::StructuredJson(_) => "structured_json",
            Self::Batch(_) => "batch",
            Self::RawTomlOverride(_) => "raw_toml_override",
        }
    }
}

#[cfg(test)]
mod tests;
