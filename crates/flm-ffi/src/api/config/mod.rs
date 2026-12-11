#![forbid(unsafe_code)]
//! Configuration management and reactive snapshot streaming API entrypoints.

pub use flm_chat::{ChatError, ConfigOverviewSnapshot, ConfigPatch, FlmDeepLink};
use flm_config::{
    ext::{ExtKey, ExtValue},
    ext_registry::{
        ASSISTANT_ACTIVE_PRESET, UI_BACKGROUND_SERVICE_PERMISSION_GRANTED,
        UI_MICROPHONE_PERMISSION_GRANTED, UI_ONBOARDING_COMPLETED, UI_SETTINGS_LAST_CATEGORY,
        UI_THEME_MODE,
    },
    schema::Decision,
    session::AutoresumePolicy,
    voice::{
        TTS_MODE_ALWAYS_DISABLED_STR, TTS_MODE_ALWAYS_ENABLED_STR, TTS_MODE_WHEN_INPUT_WAS_STT_STR,
        TtsResponseMode,
    },
};

use crate::{
    frb_generated::StreamSink,
    names::TARGET_FLM_FFI,
    state::{get_app, run_boundary_async, run_boundary_sync, spawn_bg_task},
};

pub mod overview;
pub mod types;

pub use types::*;

/// Builds an `ExtSet` patch for a declared typed `[ext]` key.
fn ext_set_patch<T: ExtValue>(key: &ExtKey<T>, value: T) -> Result<ConfigPatch, ChatError> {
    let key = key.key_name()?;
    Ok(ConfigPatch::ExtSet {
        key,
        value: value.into_toml(),
    })
}

/// Converts an opaque [`ConfigOverviewSnapshot`] into a projection [`ConfigOverviewDto`].
///
/// # Errors
/// Returns [`ChatError`] when the snapshot holds an `[ext]` value of the wrong shape.
#[flutter_rust_bridge::frb(sync)]
pub fn snapshot_to_dto(snapshot: &ConfigOverviewSnapshot) -> Result<ConfigOverviewDto, ChatError> {
    ConfigOverviewDto::from_snapshot(snapshot)
}

/// Retrieves the current active configuration snapshot.
///
/// # Errors
/// Returns [`ChatError`] if the app is not initialized or snapshot retrieval fails.
pub fn config_snapshot() -> Result<ConfigOverviewSnapshot, ChatError> {
    run_boundary_sync(|| {
        let app = get_app()?;
        app.config_service().snapshot().map_err(Into::into)
    })
}

/// Retrieves the current active configuration as a projection DTO.
///
/// # Errors
/// Returns [`ChatError`] if the app is not initialized.
pub fn config_snapshot_dto() -> Result<ConfigOverviewDto, ChatError> {
    let snapshot = config_snapshot()?;
    ConfigOverviewDto::from_snapshot(&snapshot)
}

/// Applies a strongly-typed configuration patch, updating configuration at rest,
/// refreshing the active snapshot, and broadcasting the new snapshot.
///
/// # Errors
/// Returns [`ChatError`] if the patch cannot be validated, applied, or persisted.
pub async fn config_apply(patch: ConfigPatch) -> Result<ConfigOverviewSnapshot, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        app.config_service().apply(patch).await.map_err(Into::into)
    })
    .await
}

/// Subscribes to real-time configuration snapshot updates from UI, CLI, agent, or external edits.
///
/// # Errors
/// Returns [`ChatError`] if the app is not initialized.
pub fn config_stream(sink: StreamSink<ConfigOverviewSnapshot>) -> Result<(), ChatError> {
    let app = get_app()?;
    let mut rx = app.config_service().subscribe();
    spawn_bg_task(async move {
        loop {
            match rx.recv().await {
                Ok(snapshot) => {
                    if let Err(err) = sink.add(snapshot) {
                        tracing::debug!(target: TARGET_FLM_FFI, "Config stream subscriber closed: {err:?}");
                        break;
                    }
                }
                Err(tokio::sync::broadcast::error::RecvError::Lagged(skipped)) => {
                    tracing::trace!(target: TARGET_FLM_FFI, "Config stream subscriber lagged: {skipped} frames");
                }
                Err(tokio::sync::broadcast::error::RecvError::Closed) => {
                    tracing::debug!(target: TARGET_FLM_FFI, "Config broadcast channel closed");
                    break;
                }
            }
        }
    });
    Ok(())
}

/// Creates a [`ConfigPatch`] to update `[ext].ui.theme_mode`.
///
/// # Errors
/// Returns [`ChatError`] if key declaration fails.
#[flutter_rust_bridge::frb(sync)]
pub fn patch_theme_mode(theme_mode: String) -> Result<ConfigPatch, ChatError> {
    ext_set_patch(&UI_THEME_MODE, theme_mode)
}

/// Creates a [`ConfigPatch`] to update `[session].autoresume`.
///
/// # Errors
/// Returns [`ChatError`] if `policy` is not a valid autoresume wire string.
#[flutter_rust_bridge::frb(sync)]
pub fn patch_autoresume(policy: String) -> Result<ConfigPatch, ChatError> {
    let parsed: AutoresumePolicy = policy.parse()?;
    Ok(ConfigPatch::Autoresume(parsed))
}

/// Creates a [`ConfigPatch`] to update `[backends.local].max_context`.
///
/// # Errors
/// Returns [`ChatError`] if `max_context` does not fit the host `usize`.
#[flutter_rust_bridge::frb(sync)]
pub fn patch_local_max_context(max_context: u32) -> Result<ConfigPatch, ChatError> {
    let max_context = usize::try_from(max_context).map_err(|err| ChatError::InvalidArgument {
        reason: format!("max_context {max_context} does not fit the host word size: {err}"),
    })?;
    Ok(ConfigPatch::LocalMaxContext(max_context))
}

/// Creates a [`ConfigPatch`] to update `[sampling].temperature`; range-checked on apply.
#[flutter_rust_bridge::frb(sync)]
#[must_use]
pub fn patch_sampling_temperature(temperature: f64) -> ConfigPatch {
    ConfigPatch::SamplingTemperature(temperature)
}

/// Creates a [`ConfigPatch`] to update `[sampling].top_p`; range-checked on apply.
#[flutter_rust_bridge::frb(sync)]
#[must_use]
pub fn patch_sampling_top_p(top_p: f64) -> ConfigPatch {
    ConfigPatch::SamplingTopP(top_p)
}

/// Creates a [`ConfigPatch`] to update `[sampling].max_output_tokens`; range-checked on apply.
#[flutter_rust_bridge::frb(sync)]
#[must_use]
pub fn patch_sampling_max_output_tokens(max_output_tokens: u32) -> ConfigPatch {
    ConfigPatch::SamplingMaxOutputTokens(max_output_tokens)
}

/// Creates a [`ConfigPatch`] to pin (`Some`) or clear (`None`) `[sampling].seed`.
#[flutter_rust_bridge::frb(sync)]
#[must_use]
pub fn patch_sampling_seed(seed: Option<u64>) -> ConfigPatch {
    ConfigPatch::SamplingSeed(seed)
}

/// Creates a [`ConfigPatch`] to update `[ext].assistant.active_preset`.
///
/// # Errors
/// Returns [`ChatError`] if key declaration fails.
#[flutter_rust_bridge::frb(sync)]
pub fn patch_active_preset(preset: String) -> Result<ConfigPatch, ChatError> {
    ext_set_patch(&ASSISTANT_ACTIVE_PRESET, preset)
}

/// Creates a [`ConfigPatch`] to update `[ext].ui.microphone_permission_granted`.
///
/// # Errors
/// Returns [`ChatError`] if key declaration fails.
#[flutter_rust_bridge::frb(sync)]
pub fn patch_microphone_permission_granted(granted: bool) -> Result<ConfigPatch, ChatError> {
    ext_set_patch(&UI_MICROPHONE_PERMISSION_GRANTED, granted)
}

/// Creates a [`ConfigPatch`] to update `[ext].ui.background_service_permission_granted`.
///
/// # Errors
/// Returns [`ChatError`] if key declaration fails.
#[flutter_rust_bridge::frb(sync)]
pub fn patch_background_service_permission_granted(
    granted: bool,
) -> Result<ConfigPatch, ChatError> {
    ext_set_patch(&UI_BACKGROUND_SERVICE_PERMISSION_GRANTED, granted)
}

/// Creates a [`ConfigPatch`] to update `[execution].default_mode`.
#[flutter_rust_bridge::frb(sync)]
#[must_use]
pub fn patch_default_session_mode(mode: ConfigSessionMode) -> ConfigPatch {
    ConfigPatch::DefaultSessionMode(mode.into())
}

/// Creates a [`ConfigPatch`] to update `[ext].ui.onboarding_completed`.
///
/// # Errors
/// Returns [`ChatError`] if key declaration fails.
#[flutter_rust_bridge::frb(sync)]
pub fn patch_onboarding_completed(completed: bool) -> Result<ConfigPatch, ChatError> {
    ext_set_patch(&UI_ONBOARDING_COMPLETED, completed)
}

/// Creates a [`ConfigPatch`] to update `[ext].ui.settings.last_category`.
///
/// # Errors
/// Returns [`ChatError`] if key declaration fails.
#[flutter_rust_bridge::frb(sync)]
pub fn patch_settings_last_category(category: String) -> Result<ConfigPatch, ChatError> {
    ext_set_patch(&UI_SETTINGS_LAST_CATEGORY, category)
}

/// Creates a [`ConfigPatch`] to update `[routing].default`.
#[flutter_rust_bridge::frb(sync)]
#[must_use]
pub fn patch_default_backend(backend: String) -> ConfigPatch {
    ConfigPatch::DefaultBackend(backend)
}

/// Creates a [`ConfigPatch`] to update `[backends.remote[0]].endpoint`.
#[flutter_rust_bridge::frb(sync)]
#[must_use]
pub fn patch_remote_endpoint(endpoint: String) -> ConfigPatch {
    ConfigPatch::RemoteEndpoint(endpoint)
}

/// Creates a [`ConfigPatch`] to update (`Some`) or clear (`None`/empty) `[backends.remote[0]].default_model`.
#[flutter_rust_bridge::frb(sync)]
#[must_use]
pub fn patch_remote_default_model(model: Option<String>) -> ConfigPatch {
    let normalized = model.map(|m| m.trim().to_owned()).filter(|m| !m.is_empty());
    ConfigPatch::RemoteDefaultModel(normalized)
}

/// Creates a [`ConfigPatch`] to update (`Some`) or clear (`None`/empty) `[backends.remote[0]].provider`.
#[flutter_rust_bridge::frb(sync)]
#[must_use]
pub fn patch_remote_provider(provider: Option<String>) -> ConfigPatch {
    let normalized = provider
        .map(|p| p.trim().to_owned())
        .filter(|p| !p.is_empty());
    ConfigPatch::RemoteProvider(normalized)
}

/// Creates a [`ConfigPatch`] to update `[routing].allowed_models`.
#[flutter_rust_bridge::frb(sync)]
#[must_use]
pub fn patch_allowed_models(models: Vec<String>) -> ConfigPatch {
    ConfigPatch::AllowedModels(models)
}

/// Creates a [`ConfigPatch`] to update `[tools].allow_agent_config_edit`.
#[flutter_rust_bridge::frb(sync)]
#[must_use]
pub fn patch_allow_agent_config_edit(allow: bool) -> ConfigPatch {
    ConfigPatch::AllowAgentConfigEdit(allow)
}

/// Creates a [`ConfigPatch`] to update `[model_tiers.active.<slot>]` (`L150.A.3`).
///
/// # Errors
/// Returns [`ChatError::InvalidArgument`] if `slot` is not a valid tier slot identifier.
#[flutter_rust_bridge::frb(sync)]
pub fn patch_model_tier_slot_active(
    slot: String,
    model_id: Option<String>,
) -> Result<ConfigPatch, ChatError> {
    let parsed_slot =
        slot.parse::<flm_config::ModelTierSlot>()
            .map_err(|err| ChatError::InvalidArgument {
                reason: format!("Invalid model tier slot '{slot}': {err}"),
            })?;
    Ok(ConfigPatch::ModelTierSlotActive {
        slot: parsed_slot,
        model_id,
    })
}

/// Creates a [`ConfigPatch`] to update `[model_tiers.subagent_role_tiers.<role>]` (`L150.A.3`).
///
/// # Errors
/// Returns [`ChatError::InvalidArgument`] if `slot` is not a valid tier slot identifier.
#[flutter_rust_bridge::frb(sync)]
pub fn patch_subagent_role_tier(role: String, slot: String) -> Result<ConfigPatch, ChatError> {
    let parsed_slot =
        slot.parse::<flm_config::ModelTierSlot>()
            .map_err(|err| ChatError::InvalidArgument {
                reason: format!("Invalid model tier slot '{slot}': {err}"),
            })?;
    Ok(ConfigPatch::SubagentRoleTier {
        role,
        slot: parsed_slot,
    })
}

/// Creates a [`ConfigPatch`] to update `[model_tiers].orchestrator_subagent_mode` (`L194.B`).
///
/// # Errors
/// Returns [`ChatError::InvalidArgument`] if `mode` is not a valid orchestrator subagent mode wire string.
#[flutter_rust_bridge::frb(sync)]
pub fn patch_orchestrator_subagent_mode(mode: String) -> Result<ConfigPatch, ChatError> {
    let parsed = flm_config::patch::parse_orchestrator_subagent_mode(&mode).map_err(|err| {
        ChatError::InvalidArgument {
            reason: err.to_string(),
        }
    })?;
    Ok(ConfigPatch::OrchestratorSubagentMode(parsed))
}

/// Creates a [`ConfigPatch`] to update `[engine].wgpu_shader_bounds` (`L192.B`).
///
/// # Errors
/// Returns [`ChatError::InvalidArgument`] if `policy` is not `"checked"` or `"trusted"`.
#[flutter_rust_bridge::frb(sync)]
pub fn patch_wgpu_shader_bounds(policy: String) -> Result<ConfigPatch, ChatError> {
    let parsed = flm_config::WgpuShaderBoundsConfig::parse(&policy).map_err(|err| {
        ChatError::InvalidArgument {
            reason: err.to_string(),
        }
    })?;
    Ok(ConfigPatch::WgpuShaderBounds(parsed))
}

/// Creates a [`ConfigPatch`] to update `[scheduling]` token concurrency ladder and weights (`L150.B.1`).
///
/// # Errors
/// Returns [`ChatError`] if `quantum_tokens == 0`, any weight is `0`, or
/// `max_concurrent_runs == Some(0)`.
#[flutter_rust_bridge::frb(sync)]
pub fn patch_scheduling_limits(
    quantum_tokens: usize,
    interactive_weight: u32,
    background_weight: u32,
    bulk_weight: u32,
    max_concurrent_runs: Option<usize>,
) -> Result<ConfigPatch, ChatError> {
    flm_config::patch::validate_scheduling_limits(
        quantum_tokens,
        interactive_weight,
        background_weight,
        bulk_weight,
        max_concurrent_runs,
    )?;
    Ok(ConfigPatch::SchedulingLimits {
        quantum_tokens,
        interactive_weight,
        background_weight,
        bulk_weight,
        max_concurrent_runs,
    })
}

/// Creates a [`ConfigPatch`] to update `[engine.moe]` routing and expert cache tunables (`L150.B.2`).
///
/// # Errors
/// Returns [`ChatError`] if `min_k == 0`, `min_k > max_k`, `max_k > 64`, `top_p_experts` is out of
/// `0.05..=1.0`, `locality_bias_delta` or `singleton_miss_weight_floor` is out of `0.0..=1.0`,
/// or `max_cold_experts_per_layer == 0`.
#[flutter_rust_bridge::frb(sync)]
pub fn patch_engine_moe(
    min_k: usize,
    max_k: usize,
    top_p_experts: Option<f32>,
    locality_bias_delta: f32,
    max_cold_experts_per_layer: usize,
    singleton_miss_weight_floor: f32,
) -> Result<ConfigPatch, ChatError> {
    let moe = flm_config::EngineMoeConfig {
        top_p_experts,
        min_k,
        max_k,
        locality_bias_delta,
        max_cold_experts_per_layer,
        singleton_miss_weight_floor,
    };
    flm_config::patch::validate_engine_moe(&moe).map_err(|err| ChatError::InvalidArgument {
        reason: err.to_string(),
    })?;
    Ok(ConfigPatch::EngineMoe(moe))
}

/// Creates a [`ConfigPatch`] to update `[agent]` runtime loop and tool execution tunables (`L150.B.3`).
///
/// # Errors
/// Returns [`ChatError`] if `max_turn_steps` is outside `1..=500`, `tool_timeout_secs` is outside
/// `1..=86_400`, or `async_upgrade_threshold_ms` is outside `100..=600_000`.
#[flutter_rust_bridge::frb(sync)]
pub fn patch_agent_tunables(
    max_turn_steps: usize,
    tool_timeout_secs: u64,
    async_upgrade_threshold_ms: u64,
) -> Result<ConfigPatch, ChatError> {
    flm_config::patch::validate_agent_tunables(
        max_turn_steps,
        tool_timeout_secs,
        async_upgrade_threshold_ms,
    )
    .map_err(|err| ChatError::InvalidArgument {
        reason: err.to_string(),
    })?;
    Ok(ConfigPatch::AgentTunables {
        max_turn_steps,
        tool_timeout_secs,
        async_upgrade_threshold_ms,
    })
}

/// Creates a [`ConfigPatch`] to update `[notifications]` system alerts, sound chime, and banner preferences (`L150.C.1`).
///
/// # Errors
/// Returns [`ChatError`] if the notification preference combination is invalid.
#[flutter_rust_bridge::frb(sync)]
pub fn patch_notification_settings(
    system_notifications: bool,
    sound: bool,
    attention_banner: bool,
) -> Result<ConfigPatch, ChatError> {
    Ok(ConfigPatch::NotificationSettings {
        system_notifications,
        sound,
        attention_banner,
    })
}

/// Creates a [`ConfigPatch`] to update `[keybindings]` modal Vim mode and leader key (`L150.C.2`).
///
/// # Errors
/// Returns [`ChatError::InvalidArgument`] if `leader_key.trim()` is empty.
#[flutter_rust_bridge::frb(sync)]
pub fn patch_keybindings(vim_mode: bool, leader_key: String) -> Result<ConfigPatch, ChatError> {
    let clean_leader =
        flm_config::patch::validate_keybindings_leader_key(&leader_key).map_err(|err| {
            ChatError::InvalidArgument {
                reason: err.to_string(),
            }
        })?;
    Ok(ConfigPatch::Keybindings {
        vim_mode,
        leader_key: clean_leader.to_owned(),
    })
}

/// Creates a [`ConfigPatch`] to update `[hub]` mirror endpoint, parallel transfer cap, and optional token (`L150.F.1`).
///
/// # Errors
/// Returns [`ChatError::InvalidArgument`] if `endpoint` does not start with `https://` or `http://`,
/// or `max_parallel_files` is outside `1..=16`.
#[flutter_rust_bridge::frb(sync)]
pub fn patch_hub_settings(
    endpoint: Option<String>,
    max_parallel_files: Option<usize>,
    token: Option<String>,
) -> Result<ConfigPatch, ChatError> {
    let clean_endpoint = endpoint.and_then(|value| {
        let trimmed = value.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_owned())
        }
    });
    let clean_token = token.map(|value| value.trim().to_owned());
    flm_config::patch::validate_hub_settings(
        clean_endpoint.as_deref(),
        max_parallel_files,
        clean_token.as_deref(),
    )
    .map_err(|err| ChatError::InvalidArgument {
        reason: err.to_string(),
    })?;
    Ok(ConfigPatch::HubSettings {
        endpoint: clean_endpoint,
        max_parallel_files,
        token: clean_token,
    })
}

/// Creates a [`ConfigPatch`] to update `[storage]` retention days and `[session]` snapshot interval turns (`L150.F.2`).
///
/// # Errors
/// Returns [`ChatError::InvalidArgument`] if `retention_days` is outside `1..=3650` or
/// `snapshot_interval_turns` is outside `1..=200`.
#[flutter_rust_bridge::frb(sync)]
pub fn patch_storage_retention(
    retention_days: Option<u32>,
    snapshot_interval_turns: Option<usize>,
) -> Result<ConfigPatch, ChatError> {
    flm_config::patch::validate_storage_retention(retention_days, snapshot_interval_turns)
        .map_err(|err| ChatError::InvalidArgument {
            reason: err.to_string(),
        })?;
    Ok(ConfigPatch::StorageRetention {
        retention_days,
        snapshot_interval_turns,
    })
}

/// Creates a [`ConfigPatch`] to update `[sampling]` global generation defaults (`L150.F.3`).
///
/// # Errors
/// Returns [`ChatError::InvalidArgument`] if `temperature` is outside `0.0..=2.0`, `top_p` is outside
/// `(0.0, 1.0]`, `top_k` is outside `1..=500`, or `max_tokens` is outside `1..=131_072`.
#[flutter_rust_bridge::frb(sync)]
pub fn patch_sampling_defaults(
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    max_tokens: Option<usize>,
) -> Result<ConfigPatch, ChatError> {
    flm_config::patch::validate_sampling_defaults(temperature, top_p, top_k, max_tokens).map_err(
        |err| ChatError::InvalidArgument {
            reason: err.to_string(),
        },
    )?;
    Ok(ConfigPatch::SamplingDefaults {
        temperature,
        top_p,
        top_k,
        max_tokens,
    })
}

#[flutter_rust_bridge::frb(ignore)]
fn tool_key_shell_use_internal() -> &'static str {
    "shell.use_internal_shell"
}

#[flutter_rust_bridge::frb(ignore)]
fn tool_key_shell_enabled_on_mobile() -> &'static str {
    "shell.enabled_on_mobile"
}

#[flutter_rust_bridge::frb(ignore)]
fn tool_key_shell_full_shell() -> &'static str {
    "shell.full_shell"
}

/// Creates a [`ConfigPatch`] to toggle a tool under `[tools]`.
#[flutter_rust_bridge::frb(sync)]
#[must_use]
pub fn patch_tool_enabled(tool: String, enabled: bool) -> ConfigPatch {
    if tool == tool_key_shell_use_internal() {
        patch_shell_use_internal_shell(enabled)
    } else if tool == tool_key_shell_enabled_on_mobile() {
        ConfigPatch::ShellEnabledOnMobile(enabled)
    } else if tool == tool_key_shell_full_shell() {
        ConfigPatch::ShellFullShell(enabled)
    } else {
        ConfigPatch::ToolEnabled { tool, enabled }
    }
}

/// Creates a [`ConfigPatch`] to toggle an MCP server under `[mcp.servers.<id>]`.
#[flutter_rust_bridge::frb(sync)]
#[must_use]
pub fn patch_mcp_server_enabled(server_id: String, enabled: bool) -> ConfigPatch {
    ConfigPatch::McpServerEnabled { server_id, enabled }
}

/// Creates a [`ConfigPatch`] to import standard `mcp.json` text into `[mcp]`.
#[flutter_rust_bridge::frb(sync)]
#[must_use]
pub fn patch_import_mcp_json(json: String) -> ConfigPatch {
    ConfigPatch::ImportMcpJson(json)
}

/// Creates a [`ConfigPatch`] to update `[voice].tts_response_mode`.
///
/// # Errors
/// Returns [`ChatError`] if `mode` is not a valid TTS response mode wire string.
#[flutter_rust_bridge::frb(sync)]
pub fn patch_tts_response_mode(mode: String) -> Result<ConfigPatch, ChatError> {
    let mode_enum = match mode.as_str() {
        TTS_MODE_WHEN_INPUT_WAS_STT_STR => TtsResponseMode::WhenInputWasStt,
        TTS_MODE_ALWAYS_ENABLED_STR => TtsResponseMode::AlwaysEnabled,
        TTS_MODE_ALWAYS_DISABLED_STR => TtsResponseMode::AlwaysDisabled,
        other => {
            return Err(ChatError::InvalidArgument {
                reason: format!("Invalid tts_response_mode: {other}"),
            });
        }
    };
    Ok(ConfigPatch::TtsResponseMode(mode_enum))
}

/// Creates a [`ConfigPatch`] to replace user configuration with raw TOML text.
#[flutter_rust_bridge::frb(sync)]
#[must_use]
pub fn patch_raw_toml(toml: String) -> ConfigPatch {
    ConfigPatch::from_raw_toml_or_json(toml)
}

/// Creates a [`ConfigPatch`] to toggle `[shell].use_internal_shell` (`L108.B.1`).
#[flutter_rust_bridge::frb(sync)]
#[must_use]
pub fn patch_shell_use_internal_shell(enabled: bool) -> ConfigPatch {
    ConfigPatch::ShellUseInternalShell(enabled)
}

/// Creates a [`ConfigPatch`] to update `[shell].command_patterns` (`L147.A.2`).
#[flutter_rust_bridge::frb(sync)]
#[must_use]
pub fn patch_shell_command_patterns(patterns: Vec<String>) -> ConfigPatch {
    ConfigPatch::ShellCommandPatterns(patterns)
}

fn parse_policy_decision(decision: &str) -> Result<Decision, ChatError> {
    match decision.trim().to_ascii_lowercase().as_str() {
        "approve" | "allow" => Ok(Decision::Approve),
        "ask_user" | "ask" => Ok(Decision::AskUser),
        "deny" | "block" => Ok(Decision::Deny),
        _ => Err(ChatError::InvalidArgument {
            reason: format!(
                "Invalid policy decision '{decision}'; expected approve, ask_user, or deny"
            ),
        }),
    }
}

/// Creates a [`ConfigPatch`] to update `[policy].<class_name>` (`L147.A.2`).
///
/// # Errors
/// Returns [`ChatError::InvalidArgument`] if `decision` is not a valid decision wire string.
#[flutter_rust_bridge::frb(sync)]
pub fn patch_policy_class_decision(
    class_name: String,
    decision: String,
) -> Result<ConfigPatch, ChatError> {
    Ok(ConfigPatch::PolicyClassDecision {
        class_name,
        decision: parse_policy_decision(&decision)?,
    })
}

/// Creates a [`ConfigPatch`] to update `[policy.tool_overrides].<tool>` (`L147.A.2`).
///
/// # Errors
/// Returns [`ChatError::InvalidArgument`] if `decision` is not a valid decision wire string.
#[flutter_rust_bridge::frb(sync)]
pub fn patch_policy_tool_override(
    tool: String,
    decision: String,
) -> Result<ConfigPatch, ChatError> {
    Ok(ConfigPatch::PolicyToolOverride {
        tool,
        decision: parse_policy_decision(&decision)?,
    })
}

/// Creates a [`ConfigPatch`] to update `[filesystem.allowlist].files` (`L147.A.2`).
#[flutter_rust_bridge::frb(sync)]
#[must_use]
pub fn patch_policy_allowlist_files(files: Vec<String>) -> ConfigPatch {
    ConfigPatch::PolicyAllowlistFiles(files)
}

/// Creates a [`ConfigPatch`] to update `[filesystem.allowlist].directories` (`L147.A.2`).
#[flutter_rust_bridge::frb(sync)]
#[must_use]
pub fn patch_policy_allowlist_directories(directories: Vec<String>) -> ConfigPatch {
    ConfigPatch::PolicyAllowlistDirectories(directories)
}

/// Creates a [`ConfigPatch`] to update `[network].allow_lan_access` (`L147.A.2`).
#[flutter_rust_bridge::frb(sync)]
#[must_use]
pub fn patch_sandbox_allow_lan(allow_lan: bool) -> ConfigPatch {
    ConfigPatch::SandboxAllowLan(allow_lan)
}

/// Creates a [`ConfigPatch`] to update `[policy]` sandbox resource limits (`L147.A.2`).
#[flutter_rust_bridge::frb(sync)]
#[must_use]
pub fn patch_sandbox_limits(
    max_tool_memory_mb: u64,
    max_python_suspensions: usize,
    max_traversal_entries: usize,
) -> ConfigPatch {
    ConfigPatch::SandboxLimits {
        max_tool_memory_mb,
        max_python_suspensions,
        max_traversal_entries,
    }
}

/// Creates an atomic [`ConfigPatch::Batch`] updating `[policy]`, `[filesystem.allowlist]`,
/// and `[network].allow_lan_access` (`L147.A.2`).
///
/// # Errors
/// Returns [`ChatError::InvalidArgument`] if any decision wire string is invalid.
#[flutter_rust_bridge::frb(sync)]
pub fn patch_policy_and_sandbox(
    policy: ConfigPolicySectionDto,
    sandbox: ConfigSandboxSectionDto,
) -> Result<ConfigPatch, ChatError> {
    let mut patches =
        Vec::with_capacity(policy.class_decisions.len() + policy.tool_overrides.len() + 4);
    for entry in policy.class_decisions {
        patches.push(patch_policy_class_decision(entry.key, entry.decision)?);
    }
    for entry in policy.tool_overrides {
        patches.push(patch_policy_tool_override(entry.key, entry.decision)?);
    }
    patches.push(patch_policy_allowlist_files(policy.allowlist_files));
    patches.push(patch_policy_allowlist_directories(
        policy.allowlist_directories,
    ));
    patches.push(patch_sandbox_allow_lan(sandbox.allow_lan));
    patches.push(patch_sandbox_limits(
        sandbox.max_tool_memory_mb,
        sandbox.max_python_suspensions,
        sandbox.max_traversal_entries,
    ));
    Ok(ConfigPatch::Batch(patches))
}

/// Creates an atomic [`ConfigPatch::Batch`] updating `[session]` trajectory maintenance (`L108.B.1`).
///
/// # Errors
/// Returns [`ChatError::InvalidArgument`] if `compression_mode` is invalid.
#[flutter_rust_bridge::frb(sync)]
pub fn patch_trajectory_maintenance(
    dto: ConfigTrajectoryMaintenanceDto,
) -> Result<ConfigPatch, ChatError> {
    let mode = match dto.compression_mode.trim() {
        "compact_deltas_and_zlib" | "compact_deltas" | "zstd_dictionary" | "zstd" | "lz4" => {
            flm_config::TrajectoryCompressionMode::CompactDeltasAndZlib
        }
        "aggressive" => flm_config::TrajectoryCompressionMode::Aggressive,
        "off" | "none" => flm_config::TrajectoryCompressionMode::Off,
        other => {
            return Err(ChatError::InvalidArgument {
                reason: format!("Invalid trajectory compression_mode: {other}"),
            });
        }
    };
    let policy = match dto.artifact_cleanup_policy.trim() {
        "remove_old_artifacts" | "remove_old" => {
            flm_config::ArtifactCleanupPolicy::RemoveOldArtifacts
        }
        "keep_all_versions" | "keep_all" => flm_config::ArtifactCleanupPolicy::KeepAll,
        "prune_old_versions" | "prune_old" => flm_config::ArtifactCleanupPolicy::PruneOldVersions,
        other => {
            return Err(ChatError::InvalidArgument {
                reason: format!("Invalid trajectory artifact_cleanup_policy: {other}"),
            });
        }
    };
    Ok(ConfigPatch::Batch(vec![
        ConfigPatch::SessionCompressionMode(mode),
        ConfigPatch::SessionCompressAfterDays(dto.compress_after_days),
        ConfigPatch::SessionRetentionDays(dto.retention_days),
        ConfigPatch::SessionMaxRetainedConversations(dto.max_retained_conversations),
        ConfigPatch::SessionArtifactCleanupPolicy(policy),
        ConfigPatch::SessionArtifactRetentionDays(dto.artifact_retention_days),
        ConfigPatch::SessionMaxArtifactVersions(dto.max_artifact_versions),
        ConfigPatch::SessionPruneUnreferencedAttachments(dto.prune_unreferenced_attachments),
        ConfigPatch::SessionPreserveBookmarkedConversations(dto.preserve_bookmarked_conversations),
        ConfigPatch::SessionMaintenanceBatchSize(dto.maintenance_batch_size),
    ]))
}

/// Creates an atomic [`ConfigPatch::Batch`] updating `[tools]` embedded Python sandbox flags and
/// `[tools.python_enabled_tools]` (`L108.B.1`).
#[flutter_rust_bridge::frb(sync)]
#[must_use]
pub fn patch_python_tools_sandbox(dto: ConfigPythonSandboxDto) -> ConfigPatch {
    let mut patches = vec![
        ConfigPatch::PythonEnableRequests(dto.python_enable_requests),
        ConfigPatch::PythonEnableVfs(dto.python_enable_vfs),
    ];
    for tool in dto.python_enabled_tools {
        patches.push(ConfigPatch::PythonToolEnabled {
            tool: tool.name,
            enabled: tool.enabled,
        });
    }
    ConfigPatch::Batch(patches)
}

pub mod config_wire;
pub use config_wire::{
    DEFAULT_CLASS_S_CHUNK_SIZE, DEFAULT_MAX_RSS_GIB, DEFAULT_VRAM_HEADROOM_MIB, PrivacyConfig,
    ResourceBudgetConfig, ShellConfig, WireAppConfig,
};

/// Parses and validates an `flm://` deep-link URI over the FFI boundary (`L84.I.3`).
///
/// # Errors
/// Returns [`ChatError::InvalidArgument`] if the URI violates scheme, path traversal, or shell injection rules.
#[flutter_rust_bridge::frb(sync)]
pub fn resolve_deep_link(uri: String) -> Result<FlmDeepLink, ChatError> {
    FlmDeepLink::parse(&uri).map_err(|err| ChatError::InvalidArgument {
        reason: err.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use flm_config::SessionExecutionMode;

    use super::*;

    #[test]
    fn every_session_mode_round_trips_and_patches_through_the_ffi_enum() {
        let modes = [
            SessionExecutionMode::Standard,
            SessionExecutionMode::Anonymous,
            SessionExecutionMode::Yolo,
            SessionExecutionMode::PlanReadOnly,
        ];
        let ffi: Vec<ConfigSessionMode> = modes.into_iter().map(Into::into).collect();
        for (i, &mode) in modes.iter().enumerate() {
            assert_eq!(SessionExecutionMode::from(ffi[i]), mode);
            for b in ffi.iter().skip(i + 1) {
                assert_ne!(&ffi[i], b);
            }
            let patch = patch_default_session_mode(mode.into());
            assert!(matches!(patch, ConfigPatch::DefaultSessionMode(inner) if inner == mode));
        }
    }

    #[test]
    fn patch_autoresume_accepts_only_autoresume_policies_and_rejects_wire_smuggling()
    -> Result<(), ChatError> {
        assert_eq!(
            patch_autoresume("resume_prompt".to_owned())?,
            ConfigPatch::Autoresume(AutoresumePolicy::ResumePrompt)
        );
        assert_eq!(
            patch_autoresume("continue_output".to_owned())?,
            ConfigPatch::Autoresume(AutoresumePolicy::ContinueOutput)
        );
        assert_eq!(
            patch_autoresume("off".to_owned())?,
            ConfigPatch::Autoresume(AutoresumePolicy::Off)
        );
        assert!(patch_autoresume("policy_class:read:allow".to_owned()).is_err());
        assert!(patch_autoresume("engine_moe:2:6:0.9:0.03:24:0.04".to_owned()).is_err());
        assert!(patch_autoresume("agent_tunables:45:180:7500".to_owned()).is_err());
        assert!(
            patch_autoresume("hub_settings:8:hf_test_secret:https://hf-mirror.com".to_owned())
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn test_engine_moe_ffi_patch_and_dto_roundtrip() -> Result<(), ChatError> {
        let patch = patch_engine_moe(2, 6, Some(0.90), 0.03, 24, 0.04)?;
        assert_eq!(patch.kind(), "engine_moe");

        let class_r_patch = patch_engine_moe(2, 6, None, 0.0, 256, 0.0)?;
        assert!(matches!(
            class_r_patch,
            ConfigPatch::EngineMoe(ref moe) if moe.top_p_experts.is_none() && moe.max_cold_experts_per_layer == 256
        ));

        assert!(matches!(
            patch_engine_moe(0, 6, None, 0.0, 24, 0.0),
            Err(ChatError::InvalidArgument { .. })
        ));
        assert!(matches!(
            patch_engine_moe(8, 4, None, 0.0, 24, 0.0),
            Err(ChatError::InvalidArgument { .. })
        ));
        Ok(())
    }

    #[test]
    fn test_agent_tunables_ffi_patch_and_dto_roundtrip() -> Result<(), ChatError> {
        let patch = patch_agent_tunables(45, 180, 7500)?;
        assert_eq!(patch.kind(), "agent_tunables");

        let dto = ConfigAgentTunablesDto::default();
        assert_eq!(dto.max_turn_steps, 30);
        assert_eq!(dto.tool_timeout_secs, 120);
        assert_eq!(dto.async_upgrade_threshold_ms, 5000);

        assert!(matches!(
            patch_agent_tunables(0, 120, 5000),
            Err(ChatError::InvalidArgument { .. })
        ));
        assert!(matches!(
            patch_agent_tunables(30, 0, 5000),
            Err(ChatError::InvalidArgument { .. })
        ));
        Ok(())
    }

    #[test]
    fn test_notification_settings_ffi_patch_and_dto_roundtrip() -> Result<(), ChatError> {
        let patch = patch_notification_settings(false, false, true)?;
        assert_eq!(patch.kind(), "notification_settings");

        let dto = ConfigNotificationDto::default();
        assert!(dto.system_notifications);
        assert!(dto.sound);
        assert!(dto.attention_banner);

        let mut cfg = flm_config::FlmConfig::default();
        patch
            .apply_to(&mut cfg)
            .map_err(|err| ChatError::InvalidArgument {
                reason: err.to_string(),
            })?;
        let projected = overview::build_notification_dto(&cfg.notifications);
        assert!(!projected.system_notifications);
        assert!(!projected.sound);
        assert!(projected.attention_banner);
        Ok(())
    }

    #[test]
    fn test_keybindings_ffi_patch_and_dto_roundtrip() -> Result<(), ChatError> {
        let patch = patch_keybindings(true, ",".to_owned())?;
        assert_eq!(patch.kind(), "keybindings");

        let dto = ConfigKeybindingsDto::default();
        assert!(!dto.vim_mode);
        assert_eq!(dto.leader_key, "<Space>");

        let mut cfg = flm_config::FlmConfig::default();
        patch
            .apply_to(&mut cfg)
            .map_err(|err| ChatError::InvalidArgument {
                reason: err.to_string(),
            })?;
        let projected = overview::build_keybindings_dto(&cfg.keybindings);
        assert!(projected.vim_mode);
        assert_eq!(projected.leader_key, ",");

        assert!(matches!(
            patch_keybindings(true, "   ".to_owned()),
            Err(ChatError::InvalidArgument { .. })
        ));
        Ok(())
    }

    #[test]
    fn test_phase_f_ffi_patches_and_dto_roundtrip() -> Result<(), ChatError> {
        let hub_patch = patch_hub_settings(
            Some("https://hf-mirror.com".to_owned()),
            Some(8),
            Some("hf_test_secret".to_owned()),
        )?;
        assert_eq!(hub_patch.kind(), "hub_settings");
        assert!(matches!(
            patch_hub_settings(Some("ftp://hf-mirror.com".to_owned()), Some(4), None),
            Err(ChatError::InvalidArgument { .. })
        ));

        let storage_patch = patch_storage_retention(Some(45), Some(15))?;
        assert_eq!(storage_patch.kind(), "storage_retention");

        let sampling_patch = patch_sampling_defaults(Some(0.4), Some(0.85), Some(64), Some(8192))?;
        assert_eq!(sampling_patch.kind(), "sampling_defaults");
        Ok(())
    }

    #[test]
    fn test_orchestrator_subagent_mode_ffi_patch_and_dto_roundtrip() -> Result<(), ChatError> {
        use flm_config::tiers::OrchestratorSubagentMode;

        for mode in OrchestratorSubagentMode::ALL {
            let patch = patch_orchestrator_subagent_mode(mode.as_str().to_owned())?;
            assert_eq!(patch.kind(), "orchestrator_subagent_mode");
            assert_eq!(patch, ConfigPatch::OrchestratorSubagentMode(mode));

            let mut cfg = flm_config::FlmConfig::default();
            patch
                .apply_to(&mut cfg)
                .map_err(|err| ChatError::InvalidArgument {
                    reason: err.to_string(),
                })?;
            let toml_text = cfg.to_toml().map_err(|err| ChatError::Internal {
                details: err.to_string(),
            })?;
            let snapshot = ConfigOverviewSnapshot {
                config: cfg,
                toml_text,
                mcp_json_text: "{}".to_owned(),
                persisted_path: String::new(),
                store: flm_config::ConfigStoreDescription {
                    kind: flm_config::ConfigStoreKind::Memory,
                    layers: Vec::new(),
                },
                provenance: Vec::new(),
            };
            let dto = ConfigOverviewDto::from_snapshot(&snapshot)?;
            assert_eq!(dto.orchestrator_subagent_mode, mode.as_str());
        }

        assert_eq!(
            patch_orchestrator_subagent_mode("prefer-small-subagents".to_owned())?,
            ConfigPatch::OrchestratorSubagentMode(OrchestratorSubagentMode::PreferSmallSubagents)
        );
        assert!(matches!(
            patch_orchestrator_subagent_mode(String::new()),
            Err(ChatError::InvalidArgument { .. })
        ));
        assert!(matches!(
            patch_orchestrator_subagent_mode("invalid_mode".to_owned()),
            Err(ChatError::InvalidArgument { .. })
        ));
        Ok(())
    }

    #[test]
    fn test_wgpu_shader_bounds_ffi_patch_and_dto_roundtrip() -> Result<(), ChatError> {
        use flm_config::WgpuShaderBoundsConfig;

        for policy in [
            WgpuShaderBoundsConfig::Checked,
            WgpuShaderBoundsConfig::Trusted,
        ] {
            let patch = patch_wgpu_shader_bounds(policy.as_str().to_owned())?;
            assert_eq!(patch.kind(), "wgpu_shader_bounds");
            assert_eq!(patch, ConfigPatch::WgpuShaderBounds(policy));

            let mut cfg = flm_config::FlmConfig::default();
            patch
                .apply_to(&mut cfg)
                .map_err(|err| ChatError::InvalidArgument {
                    reason: err.to_string(),
                })?;
            let toml_text = cfg.to_toml().map_err(|err| ChatError::Internal {
                details: err.to_string(),
            })?;
            let snapshot = ConfigOverviewSnapshot {
                config: cfg,
                toml_text,
                mcp_json_text: "{}".to_owned(),
                persisted_path: String::new(),
                store: flm_config::ConfigStoreDescription {
                    kind: flm_config::ConfigStoreKind::Memory,
                    layers: Vec::new(),
                },
                provenance: Vec::new(),
            };
            let dto = ConfigOverviewDto::from_snapshot(&snapshot)?;
            assert_eq!(dto.wgpu_shader_bounds, policy.as_str());
        }

        assert!(matches!(
            patch_wgpu_shader_bounds(String::new()),
            Err(ChatError::InvalidArgument { .. })
        ));
        assert!(matches!(
            patch_wgpu_shader_bounds("unchecked".to_owned()),
            Err(ChatError::InvalidArgument { .. })
        ));
        assert!(matches!(
            patch_wgpu_shader_bounds("TRUSTED".to_owned()),
            Err(ChatError::InvalidArgument { .. })
        ));
        Ok(())
    }
}
