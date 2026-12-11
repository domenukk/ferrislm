//! Data Transfer Objects (DTOs) for the Flutter FFI configuration interface.

use flm_config::SessionExecutionMode;

/// Closed FFI representation of session execution mode (`[execution].default_mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfigSessionMode {
    /// Interactive user-driven turns with confirmation gates.
    Standard,
    /// Ephemeral conversation that does not persist.
    Anonymous,
    /// Unsupervised execution with relaxed confirmation gates.
    Yolo,
    /// Plan mode (read-only exploration).
    PlanReadOnly,
}

impl From<SessionExecutionMode> for ConfigSessionMode {
    fn from(mode: SessionExecutionMode) -> Self {
        match mode {
            SessionExecutionMode::Standard => Self::Standard,
            SessionExecutionMode::Anonymous => Self::Anonymous,
            SessionExecutionMode::Yolo => Self::Yolo,
            SessionExecutionMode::PlanReadOnly => Self::PlanReadOnly,
        }
    }
}

impl From<ConfigSessionMode> for SessionExecutionMode {
    fn from(mode: ConfigSessionMode) -> Self {
        match mode {
            ConfigSessionMode::Standard => Self::Standard,
            ConfigSessionMode::Anonymous => Self::Anonymous,
            ConfigSessionMode::Yolo => Self::Yolo,
            ConfigSessionMode::PlanReadOnly => Self::PlanReadOnly,
        }
    }
}

/// One provenance item describing the resolution origin of a configuration value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigProvenanceItemDto {
    /// Dot-separated configuration key path.
    pub key: String,
    /// Active precedence layer name (`"default"`, `"user"`, `"workspace"`, `"env"`, `"cli"`).
    pub layer: String,
    /// Source path or environment variable name, if applicable.
    pub source_detail: Option<String>,
}

/// Enabled state for one registered tool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigToolEntryDto {
    /// Tool name.
    pub name: String,
    /// Whether the tool is enabled.
    pub enabled: bool,
}

/// One configured MCP server under `[mcp.servers.<id>]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigMcpServerEntryDto {
    /// Server identifier.
    pub id: String,
    /// Whether the server is enabled.
    pub enabled: bool,
    /// One-line transport description (`stdio: <command>` or `http: <url>`).
    pub transport_summary: String,
}

/// One entry from the `[ext]` table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigExtEntryDto {
    /// Dot-separated configuration key path (e.g. `"ui.theme_mode"`).
    pub key: String,
    /// Human-readable value representation.
    pub value_display: String,
    /// Whether the key is declared in the canonical schema registry ([`flm_config::ext_registry`]).
    pub is_declared: bool,
}

/// One active model tier slot assignment under `[model_tiers.active]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigActiveTierEntryDto {
    /// Tier slot name (`"tiny"`, `"small"`, `"large"`, `"small_cloud"`, `"large_cloud"`).
    pub slot: String,
    /// Active model identifier, or `None` if unassigned.
    pub model_id: Option<String>,
}

/// One specialist subagent role tier assignment under `[model_tiers.subagent_role_tiers]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigSubagentRoleTierDto {
    /// Specialist subagent role name (e.g. `"explore"`, `"coder"`).
    pub role: String,
    /// Tier slot name (`"tiny"`, `"small"`, `"large"`, `"small_cloud"`, `"large_cloud"`).
    pub slot: String,
}

/// One configured remote/cloud catalogue model entry under `[[model_tiers.remote_models]]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigRemoteModelEntryDto {
    /// Canonical model catalogue identifier (e.g. `"{preset}/{remote_model_id}"`).
    pub id: String,
    /// User-visible friendly display name.
    pub display_name: String,
    /// Provider preset wire slug (`"google"`, `"anthropic"`, `"openai"`, `"openrouter"`, `"flm_serve"`, `"custom"`, etc.).
    pub preset: String,
    /// Effective HTTP/HTTPS endpoint URL (`preset.default_endpoint()` when unset).
    pub endpoint_url: String,
    /// Explicit provider model identifier (`remote_model_id`).
    pub remote_model_id: String,
    /// Whether an API key or secret reference is configured for this entry (never exposes raw secret bytes).
    pub has_api_key: bool,
    /// Optional context window override or probed token capacity.
    pub context_window: Option<u32>,
    /// Optional vision capability flag.
    pub supports_vision: Option<bool>,
    /// Optional audio capability flag.
    pub supports_audio: Option<bool>,
    /// Optional video capability flag.
    pub supports_video: Option<bool>,
    /// Optional structured tool-calling capability flag.
    pub supports_tools: Option<bool>,
    /// Optional extended reasoning/thinking capability flag.
    pub supports_thinking: Option<bool>,
    /// Assigned candidate cloud tier slots (`"small_cloud"`, `"large_cloud"`).
    pub candidate_tiers: Vec<String>,
    /// Functional use-case tags (`"general_chat"`, `"coding"`, etc.).
    pub use_case_tags: Vec<String>,
}

/// Strongly-typed projection DTO of the canonical Rust configuration overview.
///
/// Not `Eq` because the sampling parameters are floats.
#[derive(Debug, Clone, PartialEq)]
pub struct ConfigOverviewDto {
    /// Canonical `agent.toml` generated by Rust.
    pub toml_text: String,
    /// Canonical `mcp.json` exported by Rust.
    pub mcp_json_text: String,
    /// Path where user configuration is persisted.
    pub persisted_path: String,
    /// Backing store implementation kind (`"native_filesystem"` or `"browser_storage"`).
    pub store_kind: String,
    /// Full storage description from `store.describe` (e.g. `"Filesystem (/path/to/agent.toml)"`).
    pub store_description: String,
    /// Theme mode wire string from `[ext].ui.theme_mode` if present.
    pub theme_mode: Option<String>,
    /// Whether onboarding has been completed.
    pub onboarding_completed: bool,
    /// Last active settings category.
    pub settings_last_category: Option<String>,
    /// Desktop left rail width in pixels.
    pub workbench_left_rail_width: Option<i64>,
    /// `[execution].default_mode`.
    pub default_session_mode: ConfigSessionMode,
    /// Spoken response policy wire string (`when_input_was_stt` | `always_enabled` | `always_disabled`).
    pub tts_response_mode: String,
    /// Default routing backend identifier.
    pub default_backend: String,
    /// Remote backend endpoint URL, if configured.
    pub remote_endpoint: Option<String>,
    /// Explicit default remote model identifier (`[backends.remote[0]].default_model` or `models[0]`).
    pub remote_default_model: Option<String>,
    /// Resolved remote provider wire slug (`"gemini"`, `"openai"`, `"anthropic"`, `"openrouter"`, `"flm_serve"`, `"custom"`).
    pub remote_provider: Option<String>,
    /// Effective resolved remote HTTP/HTTPS endpoint URL (`RemoteBackendConfig::resolved_endpoint`).
    pub remote_resolved_endpoint: Option<String>,
    /// Registered remote/cloud catalogue entries from `[[model_tiers.remote_models]]`.
    pub remote_models: Vec<ConfigRemoteModelEntryDto>,
    /// Local backend maximum context length in tokens if configured.
    pub max_context_length: Option<u32>,
    /// Allowlist of model names permitted for execution.
    pub allowed_models: Vec<String>,
    /// Whether the agent is allowed to edit configuration.
    pub allow_agent_config_edit: bool,
    /// Per-tool enablement entries for the main agent (`[tools.enabled_tools]`).
    pub enabled_tools: Vec<ConfigToolEntryDto>,
    /// Configured MCP servers in id order.
    pub mcp_servers: Vec<ConfigMcpServerEntryDto>,
    /// `[session].autoresume` wire string (off | `restore_view` | `resume_prompt` | `continue_output`).
    pub autoresume_policy: String,
    /// `[sampling].temperature`.
    pub temperature: f64,
    /// `[sampling].top_p`.
    pub top_p: f64,
    /// `[sampling].max_output_tokens`.
    pub max_output_tokens: u32,
    /// `[sampling].seed`, if pinned.
    pub seed: Option<u64>,
    /// `[ext].assistant.active_preset`, or the built-in assistant preset when unset.
    pub active_preset: String,
    /// `[ext].ui.microphone_permission_granted`, `false` when unset.
    pub microphone_permission_granted: bool,
    /// `[ext].ui.background_service_permission_granted`, `false` when unset.
    pub background_service_permission_granted: bool,
    /// Full key-level provenance report.
    pub provenance: Vec<ConfigProvenanceItemDto>,
    /// All entries present in the `[ext]` table.
    pub ext_entries: Vec<ConfigExtEntryDto>,
    /// Active model assigned per model tier slot (`[model_tiers.active]`).
    pub active_model_tiers: Vec<ConfigActiveTierEntryDto>,
    /// Specialist subagent role tier assignments (`[model_tiers.subagent_role_tiers]`).
    pub subagent_role_tiers: Vec<ConfigSubagentRoleTierDto>,
    /// Prefix- & residency-aware orchestrator subagent mode wire string (`[model_tiers].orchestrator_subagent_mode`, `L194.B`).
    pub orchestrator_subagent_mode: String,
    /// `[shell]` section settings (`use_internal_shell`, `compiled_with_internal_shell`, timeouts, and full-shell policy).
    pub shell: ConfigShellSectionDto,
    /// `[agent.trajectory_maintenance]` background indexer/compaction settings.
    pub trajectory_maintenance: ConfigTrajectoryMaintenanceDto,
    /// `[tools.python.sandbox]` resource ceilings.
    pub python_sandbox: ConfigPythonSandboxDto,
    /// `[policy]` and `[filesystem.allowlist]` settings (`L147.A.2`).
    pub policy: ConfigPolicySectionDto,
    /// `[network].allow_lan_access` and `[policy]` resource limits (`L147.A.2`).
    pub sandbox: ConfigSandboxSectionDto,
    /// `[scheduling]` concurrency ladder and deficit round-robin weights (`L150.B.1`).
    pub scheduling: ConfigSchedulingSectionDto,
    /// Native `wgpu` shader runtime bounds-check policy wire string (`[engine].wgpu_shader_bounds`, `L192.B`).
    pub wgpu_shader_bounds: String,
    /// `[engine.moe]` routing and expert cache tunables (`L150.B.2`).
    pub engine_moe: ConfigEngineMoeDto,
    /// `[agent]` runtime loop and tool execution tunables (`L150.B.3`).
    pub agent_tunables: ConfigAgentTunablesDto,
}

/// Typed `[agent]` runtime loop and tool execution tunables projection DTO (`L150.B.3`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigAgentTunablesDto {
    /// Maximum turn iterations per user message before forceful termination (`[agent].max_turn_steps`).
    pub max_turn_steps: usize,
    /// Per-tool invocation wall-clock timeout in seconds (`[agent].tool_timeout_secs`).
    pub tool_timeout_secs: u64,
    /// Synchronous tool execution window in milliseconds before background task upgrade (`[agent].async_upgrade_threshold_ms`).
    pub async_upgrade_threshold_ms: u64,
}

impl Default for ConfigAgentTunablesDto {
    fn default() -> Self {
        Self {
            max_turn_steps: 30,
            tool_timeout_secs: 120,
            async_upgrade_threshold_ms: 5_000,
        }
    }
}

/// Typed `[notifications]` system alerts, sound chime, and attention banner preferences projection DTO (`L150.C.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigNotificationDto {
    /// Whether native OS desktop/mobile notifications are enabled (`os_notifications_on_decision`, `os_notifications_on_completion`).
    pub system_notifications: bool,
    /// Whether completion & approval sound chime is enabled (`cli_terminal_bell_on_decision`).
    pub sound: bool,
    /// Whether in-app attention banners are enabled (`in_app_decision_banners`, `in_app_completion_banners`).
    pub attention_banner: bool,
}

impl Default for ConfigNotificationDto {
    fn default() -> Self {
        Self {
            system_notifications: true,
            sound: true,
            attention_banner: true,
        }
    }
}

/// Typed `[keybindings]` modal Vim mode and leader key projection DTO (`L150.C.2`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigKeybindingsDto {
    /// Whether modal Vim editing (`INSERT` / `NORMAL` / `VISUAL` mode) is enabled (`[keybindings].vim_mode`).
    pub vim_mode: bool,
    /// Modal Vim leader key (`[keybindings].leader_key`).
    pub leader_key: String,
}

impl Default for ConfigKeybindingsDto {
    fn default() -> Self {
        Self {
            vim_mode: false,
            leader_key: "<Space>".to_owned(),
        }
    }
}

/// Default Top-$k$ candidate cutoff when not overridden (`L150.F.3`).
pub const DEFAULT_SAMPLING_TOP_K: usize = 40;

/// Typed `[hub]` model hub mirror, transfer parallelism, and credential status projection DTO (`L150.F.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigHubSectionDto {
    /// Absolute `http(s)` base URL of a Hugging Face compatible mirror (`[hub].endpoint`).
    pub endpoint: Option<String>,
    /// Upper bound on concurrently transferred repository files (`[hub].max_parallel_files`).
    pub max_parallel_files: usize,
    /// Whether a token secret reference is configured in `[hub].token_ref`.
    pub has_token: bool,
}

impl Default for ConfigHubSectionDto {
    fn default() -> Self {
        Self {
            endpoint: None,
            max_parallel_files: flm_config::hub::DEFAULT_HUB_MAX_PARALLEL_FILES,
            has_token: false,
        }
    }
}

/// Typed `[storage]` conversation retention window, snapshot interval, and encryption status projection DTO (`L150.F.2`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConfigStorageSectionDto {
    /// Conversation history retention period in days (`[storage].retention_days`).
    pub retention_days: Option<u32>,
    /// Turn frequency between automatic periodic snapshots (`[storage].snapshot_interval_turns`).
    pub snapshot_interval_turns: Option<usize>,
    /// Whether persistent stores are AES-GCM encrypted at rest (`[storage].encrypted`).
    pub is_encrypted: bool,
}

/// Typed `[sampling]` default generation parameters projection DTO (`L150.F.3`).
#[derive(Debug, Clone, PartialEq)]
pub struct ConfigSamplingSectionDto {
    /// Softmax temperature in `0.0..=2.0` (`[sampling].temperature`).
    pub temperature: f32,
    /// Nucleus sampling threshold in `(0.0, 1.0]` (`[sampling].top_p`).
    pub top_p: f32,
    /// Top-$k$ candidate cutoff (`>= 1`).
    pub top_k: usize,
    /// Upper bound on generated tokens per turn (`[sampling].max_output_tokens`).
    pub max_tokens: Option<usize>,
}

impl Default for ConfigSamplingSectionDto {
    fn default() -> Self {
        let def = flm_config::sampling::SamplingConfig::default();
        Self {
            temperature: def.temperature.as_f32(),
            top_p: def.top_p.as_f32(),
            top_k: DEFAULT_SAMPLING_TOP_K,
            max_tokens: Some(def.max_output_tokens as usize),
        }
    }
}

/// Typed `[engine.moe]` routing and expert cache tunables projection DTO (`L150.B.2`).
#[derive(Debug, Clone, PartialEq)]
pub struct ConfigEngineMoeDto {
    /// Minimum number of experts retained per token (`[engine.moe].min_k`).
    pub min_k: usize,
    /// Maximum number of experts selected per token (`[engine.moe].max_k`).
    pub max_k: usize,
    /// Dynamic Top-$p$ expert routing cutoff (`[engine.moe].top_p_experts`).
    pub top_p_experts: Option<f32>,
    /// Additive logit bonus for resident experts under high cold-slot pressure (`[engine.moe].locality_bias_delta`).
    pub locality_bias_delta: f32,
    /// Maximum unique cold experts loaded per layer in `Class S` prefill (`[engine.moe].max_cold_experts_per_layer`).
    pub max_cold_experts_per_layer: usize,
    /// Singleton miss weight floor (`[engine.moe].singleton_miss_weight_floor`).
    pub singleton_miss_weight_floor: f32,
}

impl Default for ConfigEngineMoeDto {
    fn default() -> Self {
        let def = flm_config::EngineMoeConfig::default();
        Self {
            min_k: def.min_k,
            max_k: def.max_k,
            top_p_experts: def.top_p_experts,
            locality_bias_delta: def.locality_bias_delta,
            max_cold_experts_per_layer: def.max_cold_experts_per_layer,
            singleton_miss_weight_floor: def.singleton_miss_weight_floor,
        }
    }
}

/// Typed `[scheduling]` token concurrency ladder and deficit round-robin weights projection DTO (`L150.B.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigSchedulingSectionDto {
    /// Quantum token slice size for deficit round-robin scheduling (`[scheduling].quantum_tokens`).
    pub quantum_tokens: usize,
    /// Credit weight assigned to interactive foreground runs (`[scheduling].interactive_weight`).
    pub interactive_weight: u32,
    /// Credit weight assigned to background tasks (`[scheduling].background_weight`).
    pub background_weight: u32,
    /// Credit weight assigned to bulk operations (`[scheduling].bulk_weight`).
    pub bulk_weight: u32,
    /// Upper limit on concurrently admitted runs (`[scheduling].max_concurrent_runs`).
    pub max_concurrent_runs: Option<usize>,
}

impl Default for ConfigSchedulingSectionDto {
    fn default() -> Self {
        let def = flm_config::SchedulingConfig::default();
        Self {
            quantum_tokens: def.quantum_tokens,
            interactive_weight: def.interactive_weight,
            background_weight: def.background_weight,
            bulk_weight: def.bulk_weight,
            max_concurrent_runs: def.max_concurrent_runs,
        }
    }
}

/// One permission decision entry (`[policy]` class or `[policy.tool_overrides]` tool) (`L147.A.2`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConfigPolicyDecisionEntryDto {
    /// Permission class name or canonical tool identifier.
    pub key: String,
    /// Decision wire string (`"approve"`, `"ask_user"`, or `"deny"`).
    pub decision: String,
}

/// Typed `[policy]` and `[filesystem.allowlist]` projection DTO (`L147.A.2`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConfigPolicySectionDto {
    /// Permission class default decisions (`pure`, `read_local`, `write_local`, `network`, `dangerous`).
    pub class_decisions: Vec<ConfigPolicyDecisionEntryDto>,
    /// Per-tool decision overrides under `[policy.tool_overrides]`.
    pub tool_overrides: Vec<ConfigPolicyDecisionEntryDto>,
    /// Canonical file allowlist under `[filesystem.allowlist].files`.
    pub allowlist_files: Vec<String>,
    /// Canonical directory prefix allowlist under `[filesystem.allowlist].directories`.
    pub allowlist_directories: Vec<String>,
}

/// Typed `[network].allow_lan_access` and `[policy]` resource limits projection DTO (`L147.A.2`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigSandboxSectionDto {
    /// Whether outbound HTTP requests to private RFC 1918 LAN addresses are permitted (`[network].allow_lan_access`).
    pub allow_lan: bool,
    /// Hard RAM ceiling in MiB per tool/script execution (`[policy].max_tool_memory_mb`).
    pub max_tool_memory_mb: u64,
    /// Maximum host tool-call suspensions in a single `monty` Python script (`[policy].max_python_suspensions`).
    pub max_python_suspensions: usize,
    /// Maximum directory/file entries visited in a single traversal call (`[policy].max_traversal_entries`).
    pub max_traversal_entries: usize,
}

impl Default for ConfigSandboxSectionDto {
    fn default() -> Self {
        Self {
            allow_lan: false,
            max_tool_memory_mb: 64,
            max_python_suspensions: 64,
            max_traversal_entries: 5_000,
        }
    }
}

/// Typed `[shell]` configuration projection DTO (`L108.B.1`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConfigShellSectionDto {
    /// Whether the built-in `flm-box` shell is selected (`[shell].use_internal_shell`).
    pub use_internal_shell: bool,
    /// Whether this binary was compiled with the `internal-shell` feature (`ShellConfig::COMPILED_WITH_INTERNAL_SHELL`).
    pub compiled_with_internal_shell: bool,
    /// Whether full desktop host shell access is enabled (`[shell].full_shell`).
    pub full_shell: bool,
    /// Default shell execution timeout in seconds (`[shell].timeout_secs`).
    pub timeout_secs: u64,
    /// Maximum shell stdout/stderr capture size in bytes (`[shell].max_output_bytes`).
    pub max_output_bytes: usize,
    /// Command glob/prefix patterns executed without interactive approval (`[shell].command_patterns`).
    pub allowed_commands: Vec<String>,
    /// Hard-blocked destructive shell patterns rejected even in `YOLO/full_shell` mode (`[shell].deny_patterns`).
    pub denied_commands: Vec<String>,
}

/// Typed `[session]` trajectory maintenance projection DTO (`L108.B.1`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConfigTrajectoryMaintenanceDto {
    /// Compress conversations inactive for more than this many days (`[session].compress_after_days`).
    pub compress_after_days: u32,
    /// Compression mode wire string (`[session].compression_mode`).
    pub compression_mode: String,
    /// Conversation retention age limit in days (`[session].retention_days`).
    pub retention_days: u32,
    /// Maximum number of conversations retained in store (`[session].max_retained_conversations`).
    pub max_retained_conversations: u32,
    /// Artifact cleanup policy wire string (`[session].artifact_cleanup_policy`).
    pub artifact_cleanup_policy: String,
    /// Artifact retention age limit in days (`[session].artifact_retention_days`).
    pub artifact_retention_days: u32,
    /// Maximum number of versions kept per artifact (`[session].max_artifact_versions`).
    pub max_artifact_versions: u32,
    /// Whether unreferenced attachments are pruned (`[session].prune_unreferenced_attachments`).
    pub prune_unreferenced_attachments: bool,
    /// Whether bookmarked conversations are preserved (`[session].preserve_bookmarked_conversations`).
    pub preserve_bookmarked_conversations: bool,
    /// Maximum conversations processed per maintenance batch (`[session].maintenance_batch_size`).
    pub maintenance_batch_size: usize,
}

/// Typed `[tools]` Python sandbox projection DTO (`L108.B.1`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConfigPythonSandboxDto {
    /// Whether outbound HTTP requests are enabled in Python (`[tools].python_enable_requests`).
    pub python_enable_requests: bool,
    /// Whether virtual filesystem sandbox is enabled in Python (`[tools].python_enable_vfs`).
    pub python_enable_vfs: bool,
    /// Per-tool enablement entries for the embedded Python sandbox (`[tools.python_enabled_tools]`).
    pub python_enabled_tools: Vec<ConfigToolEntryDto>,
}
