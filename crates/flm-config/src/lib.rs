#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
#![recursion_limit = "256"]
//! Unified configuration schema, precedence chain, secret resolution, and provenance for ferrisLM (Flm).
//!
//! Companion to `docs/agent_core.md` §3 and `docs/design/application_surface.md` §17.

pub mod adapters;
pub mod agent_profiles;

pub use adapters::{
    ADAPTERS_CONTROL_VECTOR_LAYERS_KEY, ADAPTERS_CONTROL_VECTOR_PATH_KEY,
    ADAPTERS_CONTROL_VECTOR_SCALE_KEY, AdaptersConfig, ControlVectorEntryConfig,
    DEFAULT_CONTROL_VECTOR_SCALE,
};

pub mod defaults;
pub mod error;
pub mod execution;
pub mod ext;
pub mod ext_registry;
/// Lifecycle hooks configuration.
pub mod hooks;
pub mod hot_reload;
pub mod hub;
pub mod key_value;
pub mod keybindings;
pub mod loader;
pub mod loader_memory;
pub mod mcp;
pub mod memory;
pub mod model_tiers;
pub use model_tiers::tiers::*;
pub mod notifications;
pub mod ollama_env;
pub mod patch;
pub mod placement;
/// Plugin and marketplace manifest, validation, and installation registry (`Claude Code` parity).
pub mod plugins;
pub mod policy_config;
pub mod precedence;
pub mod provenance;
pub mod recovery;
pub mod sampling;
pub mod schema;
pub mod secrets;
pub mod security;
pub mod server_config;
pub mod session;
pub mod ssrf;
pub mod store;
pub mod tiers;
pub mod voice;
pub mod workspace;

pub use defaults::{
    DEFAULT_BENCH_SLOTS, DEFAULT_SERVER_PORT, default_denylist_paths_for_platform,
    default_shell_command_patterns_for_platform, default_shell_deny_patterns_for_platform,
};
pub use error::{ConfigError, REDACTED_SECRET_LITERAL};
pub use execution::{
    DEFAULT_BACKGROUND_PYTHON_HEAP_LIMIT_MB, DEFAULT_BACKGROUND_SERVICE_RAM_LIMIT_MB,
    MAX_BACKGROUND_PYTHON_HEAP_LIMIT_MB, MAX_BACKGROUND_SERVICE_RAM_LIMIT_MB,
    MIN_BACKGROUND_PYTHON_HEAP_LIMIT_MB, MIN_BACKGROUND_SERVICE_RAM_LIMIT_MB, RamBudgetClass,
};
pub use ext::{
    EXT_TABLE_NAME, ExtKey, ExtKeyName, ExtTable, ExtValue, ExtValueKind, FIRST_CLASS_SECTIONS,
    MAX_EXT_KEYS, MAX_EXT_VALUE_BYTES,
};
pub use ext_registry::{
    DECLARED_EXT_KEYS, DeclaredExtKey, GitSshTransportMode, GitSshTransportModeDescriptor,
    UI_ONBOARDING_COMPLETED, UI_SETTINGS_LAST_CATEGORY, UI_THEME_MODE,
    UI_WORKBENCH_LEFT_RAIL_WIDTH, VALID_VCS_SSH_TRANSPORT_MODES, VCS_SSH_TRANSPORT_MODE,
    declared_ext_key,
};
pub use hot_reload::{
    HotReloadConfigEngine, HotReloadOutcome, compute_unified_diff, derive_always_allow_prefix,
};
pub use keybindings::{
    ChordBindingSpec, DEFAULT_CHORD_TIMEOUT_MS, DEFAULT_DOUBLE_SIGINT_EXIT_WINDOW_MS,
    DEFAULT_DOUBLE_TAP_WINDOW_MS, EnvProbe, KeyAction, KeyCodeName, KeyContext, KeyHostPlatform,
    KeyModifiers, KeybindingConfig, KeybindingDiagnostic, Keystroke, KeystrokeChord,
    UNBOUND_SPEC_STR,
};
pub use mcp::{
    ALL_BUILTIN_TOOL_NAMES, MCP_SERVERS_JSON_KEY, McpConfig, McpServerConfig, McpTransportConfig,
    StandardMcpJsonDocument, StandardMcpJsonEntry, ToolExecutionScope, ToolsConfig,
};
pub use memory::{
    ByteSize, DEFAULT_EXPERT_CACHE_FRACTION, ENV_FLM_BATCH_SIZE, ENV_FLM_LEAVE_FREE_RAM,
    ENV_FLM_MAX_CONTEXT, ENV_FLM_MAX_RAM, ENV_FLM_MEMORY_MODE, ENV_FLM_MODEL_DRAFT,
    FLAG_BATCH_SIZE, FLAG_BATCH_SIZE_EQ, FLAG_CTX_SIZE, FLAG_CTX_SIZE_EQ, FLAG_LEAVE_FREE_RAM,
    FLAG_LEAVE_FREE_RAM_EQ, FLAG_MAX_RAM, FLAG_MAX_RAM_EQ, FLAG_MEMORY_MODE, FLAG_MEMORY_MODE_EQ,
    FLAG_MODEL_DRAFT, FLAG_MODEL_DRAFT_EQ, GIB_BYTES, KEY_EXPERT_CACHE_FRACTION,
    KEY_EXPERT_CACHE_MAX_BYTES, KEY_HOST_RESERVE_BYTES, KEY_IO_STAGING_BYTES,
    KEY_KV_CACHE_MAX_BYTES, KEY_MAX_TOTAL_BYTES, KEY_MEMORY_MODE, KIB_BYTES, MIB_BYTES,
    MIN_HOST_RESERVE_BYTES, MIN_RAM_BYTES_LOCAL_MEDIUM_TIER, MIN_RAM_BYTES_LOCAL_SMALL_TIER,
    MIN_RAM_BYTES_LOCAL_XLARGE_TIER, MemoryCoexistenceMode, MemoryConfig, UnitFraction,
    f64_to_u64_saturating, recommend_local_tier_for_ram_bytes, u64_to_f64,
};
pub mod os_models;
pub use agent_profiles::{
    AgentIsolationMode, AgentMemoryScope, AgentProfileConfig, AgentProfileMode, AgentsConfig,
    CustomCommandConfig, EcosystemSourceKind, FormatterRuleConfig, FormattersConfig,
    InstructionDocument, LspConfig, LspServerConfig, PLAN_ARTIFACT_EXTENSION,
    PLAN_ARTIFACTS_DIR_PREFIX, PLAN_ARTIFACTS_SUBPATH_MARKER, PermissionRuleDecision,
    PermissionsMatrixConfig, ReasoningEffortLevel, ToolPermissionRules, glob_match,
    is_plan_artifact_mutation_tool, is_plan_artifact_path, is_plan_artifact_path_in_workspace,
};
pub use loader::{
    AGENT_TOML_SCHEMA_ID, AGENTS_DIR_NAME, CLAUDE_DIR_NAME, ClaudeSettingsHooksAndEnv,
    DiscoveredEcosystemAssets, DiscoveredMemoryTopic, FLM_DIR_NAME, JSON_SCHEMA_DRAFT_2020_12_URI,
    MAX_IMPORTED_FILE_BYTES, MAX_INSTRUCTION_IMPORT_DEPTH, MEMORY_MD_FILENAME,
    MEMORY_TOPICS_DIRNAME, ParsedMemoryFrontmatter, RULES_SUBDIR_NAME, ResolvedInstructionImports,
    SKILLS_SUBDIR_NAME, SOUL_MD_FILENAME, USER_MD_FILENAME, classify_provenance_layer_label,
    default_global_flm_config_dirs, discover_ecosystem_compat,
    discover_ecosystem_compat_with_global, discover_ecosystem_compat_with_trust_store,
    discover_nested_and_global_skill_dirs, discover_path_scoped_rules,
    discover_path_scoped_rules_with_globals, filter_rules_for_touched_paths,
    generate_agent_toml_json_schema, load_ecosystem_and_project_layers,
    load_ecosystem_and_project_layers_with_trust, parse_claude_settings_hooks_and_env,
    parse_cursor_mdc_rule, parse_markdown_agent_profile, parse_markdown_command,
    parse_memory_topic_markdown, parse_path_scoped_rule, resolve_instruction_imports,
};
pub use model_tiers::{
    CLOUD_MODEL_ID_PREFIX, DEFAULT_CLOUD_MODEL_CONTEXT_TOKENS, DEFAULT_MAX_TRIAGE_RETRIES,
    DEFAULT_OS_SYSTEM_MODEL_CONTEXT_TOKENS, InferredCloudModelMetadata, LocalModelTagConfig,
    ModelRuntimeFamily, ModelTiersConfig, OS_MODEL_ID_ANDROID_GEMINI_NANO, OS_MODEL_ID_APPLE_IOS,
    OS_MODEL_ID_APPLE_MACOS, OS_MODEL_ID_WEB_PROMPT_API, OS_SYSTEM_MODEL_SIZE_TAG,
    OsSystemModelEntryConfig, OsSystemProvider, OsSystemProviderPreset, RemoteModelEntryConfig,
    cache_probed_cloud_model_metadata, has_cloud_model_prefix, infer_known_cloud_model_metadata,
    is_os_system_model_id, lookup_probed_cloud_model_metadata, parse_v1_models_entry_metadata,
    register_probed_cloud_model_metadata, strip_cloud_model_prefix,
};
pub use notifications::{
    DEFAULT_MIN_BACKGROUND_DURATION_SECS, DEFAULT_NOTIFY_ON_BACKGROUND_TURN_COMPLETE,
    DEFAULT_NOTIFY_ON_DECISION_REQUIRED, DEFAULT_REDACT_PREVIEW_IN_OS_NOTIFICATIONS,
    NotificationConfig,
};
pub use ollama_env::{
    DEFAULT_OLLAMA_IMPORT_PORT, OllamaEnvAppliedEntry, OllamaEnvImportReport, OllamaEnvMapping,
    OllamaEnvSkippedEntry, OllamaEnvTransform, OllamaEnvVar, import_ollama_env_from_map,
    import_ollama_env_into_loader,
};
pub use patch::{ConfigPatch, IMPLICIT_REMOTE_BACKEND_ID};
pub use plugins::{
    CLAUDE_PLUGIN_MANIFEST_DIR, CODE_ABSOLUTE_PATH, CODE_ASSET_INVALID_JSON,
    CODE_EMPTY_DESCRIPTION, CODE_INVALID_NAME, CODE_INVALID_VERSION, CODE_MANIFEST_INVALID,
    CODE_MANIFEST_MISSING, CODE_NO_DISCOVERABLE_ASSETS, CODE_PATH_TRAVERSAL,
    FLM_PLUGIN_MANIFEST_DIR, InstalledPluginRecord, MARKETPLACE_MANIFEST_FILENAME,
    MAX_PLUGIN_SCAN_DEPTH, MarketplaceManifest, MarketplacePluginEntry, MarketplacePluginSource,
    MarketplaceRemoteKind, PLUGIN_MANIFEST_FILENAME, PLUGINS_INSTALLED_SUBDIR,
    PLUGINS_REGISTRY_FILENAME, PLUGINS_STORE_SUBDIR, PluginAssetBundle, PluginAuthor, PluginError,
    PluginManifest, PluginRegistryStore, PluginSource, PluginValidationIssue,
    PluginValidationReport, PluginValidationSeverity, SKILL_MANIFEST_FILENAME,
    locate_plugin_manifest, parse_marketplace_manifest, validate_plugin_dir,
};
pub use policy_config::{
    DEFAULT_MAX_PYTHON_DURATION_SECS, DEFAULT_MAX_PYTHON_RECURSION_DEPTH,
    DEFAULT_MAX_PYTHON_SUSPENSIONS, DEFAULT_MAX_TOOL_MEMORY_MB, DEFAULT_MAX_TRAVERSAL_ENTRIES,
    MAX_TOOL_MEMORY_MB, MIN_TOOL_MEMORY_MB, PolicyDecisionSetting, PolicySettingsConfig,
};
pub use precedence::{
    CliOverrides, ConfigLoader, ConversationConfigOverride, DEFAULT_ENV_PREFIX,
    DiscoveredWorkspaceFiles, ResolvedConfig, discover_workspace_files,
    discover_workspace_files_with_trust_store, find_project_root,
};
pub use provenance::{ConfigLayer, ProvenanceTracker, SettingProvenance};
pub use recovery::{
    CONFIG_CORRUPT_QUARANTINE_SUFFIX, ConfigRecoveryReport, parse_or_salvage_toml_table,
    quarantine_corrupted_file, recover_corrupted_layer, salvage_mcp_json_content,
    salvage_toml_into_config,
};
pub use schema::{
    ALL_SESSION_MODE_DESCRIPTORS, ALL_SESSION_MODE_NAMES, AgentConfig, ApprovalGrantScope,
    BackendsConfig, ChannelConfig, DECISION_APPROVE_STR, DECISION_ASK_USER_STR, DECISION_DENY_STR,
    DEFAULT_APP_LOCAL_ROOT, DEFAULT_CHANNEL_EDIT_DEBOUNCE_MS, DEFAULT_CONFIG_RELATIVE_PATH,
    DEFAULT_HEARTBEAT_CHECKLIST_PATH, DEFAULT_HEARTBEAT_GATEKEEPER_SCRIPT,
    DEFAULT_HEARTBEAT_INTERVAL_SECS, DEFAULT_HEARTBEAT_TARGET_CONVERSATION_ID,
    DEFAULT_LEGACY_CONFIG_RELATIVE_PATH, DEFAULT_LEGACY_SYSTEM_CONFIG_PATH, DEFAULT_SCHEMA_VERSION,
    DEFAULT_SYSTEM_CONFIG_PATH, DEFAULT_TELEGRAM_POLL_TIMEOUT_SECS,
    DEFAULT_WEBHOOK_SIGNATURE_HEADER, Decision, DiscordChannelConfig,
    ENGINE_WGPU_SHADER_BOUNDS_KEY, EngineConfig, EngineMoeConfig, ExecutionConfig, FallbackAction,
    FilesystemAllowlistConfig, FilesystemConfig, FilesystemDenylistConfig, FlmConfig,
    GITHUB_WEBHOOK_SIGNATURE_HEADER, GenericWebhookChannelConfig, HeartbeatAction, HeartbeatConfig,
    HeartbeatStage0Mode, HeartbeatStage0Output, HeartbeatTickOutcome, InboxMessage, InboxPriority,
    LocalBackendConfig, MCP_OAUTH_PKCE_TOKEN_PREFIX, McpOAuthPresetId, McpOAuthPresetSpec,
    ModelRef, NetworkConfig, RUN_PRIORITY_BACKGROUND, RUN_PRIORITY_BULK, RUN_PRIORITY_INTERACTIVE,
    RemoteBackendConfig, RemoteProviderKind, RoutingConfig, RunPriority, SandboxConfig,
    SchedulingConfig, ServerConfig, ServerTokenConfig, ServerToolsConfig, SessionExecutionMode,
    SessionModeDescriptor, ShellConfig, SlackChannelConfig, StorageConfig, TelegramChannelConfig,
    WEBHOOK_AUTHORIZATION_HEADER, WGPU_SHADER_BOUNDS_CHECKED_STR, WGPU_SHADER_BOUNDS_TRUSTED_STR,
    WebSandboxBackendModeConfig, WebSandboxTomlConfig, WebhookAuthPolicy, WebhookEndpointConfig,
    WgpuShaderBoundsConfig, all_mcp_oauth_presets, contains_shell_chaining_or_redirection,
    expand_tilde, is_ssrf_blocked_hostname, is_ssrf_blocked_ip, match_command_pattern,
    normalize_path, parse_quiet_hours_utc_str, sanitize_path, validate_channel_sender_allowlist,
    validate_store_dir,
};
pub use secrets::{SecretRef, resolve_secret_from_env_or_local_files};
pub use security::set_fallback_home_dir;
pub use session::{
    ARTIFACT_CLEANUP_KEEP_ALL_STR, ARTIFACT_CLEANUP_PRUNE_OLD_VERSIONS_STR,
    ARTIFACT_CLEANUP_REMOVE_OLD_ARTIFACTS_STR, AUTORESUME_CONTINUE_OUTPUT_STR, AUTORESUME_OFF_STR,
    AUTORESUME_RESTORE_VIEW_STR, AUTORESUME_RESUME_PROMPT_STR, AdapterIdentity,
    AgentTunablesConfig, ArtifactCleanupPolicy, AutoresumePolicy, CHECKPOINT_STRIDE,
    COMPRESSION_MODE_AGGRESSIVE_STR, COMPRESSION_MODE_COMPACT_DELTAS_AND_ZLIB_STR,
    COMPRESSION_MODE_OFF_STR, DEFAULT_ADAPTER_SCALE_MILLI, DEFAULT_ARTIFACT_RETENTION_DAYS,
    DEFAULT_ASYNC_UPGRADE_THRESHOLD_MS, DEFAULT_COMPRESS_AFTER_DAYS,
    DEFAULT_MAINTENANCE_BATCH_SIZE, DEFAULT_MAX_ARTIFACT_VERSIONS,
    DEFAULT_MAX_RETAINED_CONVERSATIONS, DEFAULT_MAX_TURN_STEPS, DEFAULT_RESUME_MAX_AGE_SECS,
    DEFAULT_RETENTION_DAYS, DEFAULT_SHELL_TIMEOUT, DEFAULT_TOOL_TIMEOUT, DEFAULT_TOOL_TIMEOUT_SECS,
    HostPlatformClass, MAX_POST_CANCEL_STEPS, SESSION_ARTIFACT_CLEANUP_POLICY_KEY,
    SESSION_ARTIFACT_RETENTION_DAYS_KEY, SESSION_AUTORESUME_KEY, SESSION_COMPRESS_AFTER_DAYS_KEY,
    SESSION_COMPRESSION_MODE_KEY, SESSION_DEFAULT_ADAPTER_KEY, SESSION_MAINTENANCE_BATCH_SIZE_KEY,
    SESSION_MAX_ARTIFACT_VERSIONS_KEY, SESSION_MAX_RETAINED_CONVERSATIONS_KEY,
    SESSION_PRESERVE_BOOKMARKED_CONVERSATIONS_KEY, SESSION_PRUNE_UNREFERENCED_ATTACHMENTS_KEY,
    SESSION_RESUME_MAX_AGE_KEY, SESSION_RETENTION_DAYS_KEY, SESSION_STATE_DEBOUNCE_MS,
    SessionConfig, TrajectoryCompressionMode,
};
pub use store::{
    CONFIG_BACKUP_SUFFIX, CONFIG_FILE_NAME, CONFIG_TEMP_SUFFIX, ConfigStore,
    ConfigStoreDescription, ConfigStoreKind, DEFAULT_FALLBACK_STORE_SUBDIR, FLM_STORE_DIR_ENV_VAR,
    FsConfigStore, LEGACY_EDGE0_SYSTEM_CONFIG_PATH, LEGACY_EDGE0_USER_CONFIG_PATH, LayerDocument,
    LayerLocation, LayerPaths, MEMORY_LOCATION_SYSTEM, MEMORY_LOCATION_USER,
    MEMORY_LOCATION_WORKSPACE, MEMORY_STORE_ERROR_PATH, MEMORY_URI_PREFIX, MemoryConfigStore,
    SHARED_STORE_DIR_NAME, USER_CONFIG_BACKUP_COUNT, WORKSPACE_CONFIG_PATH, XDG_CONFIG_HOME_VAR,
    XDG_CONFIG_RELATIVE_PATH, XDG_DATA_HOME_VAR, atomic_write_file, cli_store_dir_override,
    resolve_shared_store_dir, set_cli_store_dir_override,
};
pub use voice::{
    ConfigOverviewSnapshot, ConfigProvenanceItem, TTS_MODE_ALWAYS_DISABLED_STR,
    TTS_MODE_ALWAYS_ENABLED_STR, TTS_MODE_WHEN_INPUT_WAS_STT_STR, TtsResponseMode, VoiceConfig,
};
pub use workspace::{TRUSTED_WORKSPACES_FILE_NAME, WorkspaceTrustStore};
