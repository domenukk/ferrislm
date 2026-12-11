#![forbid(unsafe_code)]
//! Projection DTO builders for configuration snapshot.

use flm_chat::{ChatError, ConfigOverviewSnapshot, PRESET_NAME_ASSISTANT};
use flm_config::{
    ModelTierSlot,
    ext::{ExtKey, ExtValue},
    ext_registry::{
        ASSISTANT_ACTIVE_PRESET, UI_BACKGROUND_SERVICE_PERMISSION_GRANTED,
        UI_MICROPHONE_PERMISSION_GRANTED, UI_ONBOARDING_COMPLETED, UI_SETTINGS_LAST_CATEGORY,
        UI_THEME_MODE, UI_WORKBENCH_LEFT_RAIL_WIDTH,
    },
    mcp::McpTransportConfig,
};

use crate::api::config::types::{
    ConfigActiveTierEntryDto, ConfigAgentTunablesDto, ConfigEngineMoeDto, ConfigExtEntryDto,
    ConfigHubSectionDto, ConfigKeybindingsDto, ConfigMcpServerEntryDto, ConfigNotificationDto,
    ConfigOverviewDto, ConfigPolicyDecisionEntryDto, ConfigPolicySectionDto,
    ConfigPythonSandboxDto, ConfigRemoteModelEntryDto, ConfigSamplingSectionDto,
    ConfigSandboxSectionDto, ConfigSchedulingSectionDto, ConfigShellSectionDto,
    ConfigStorageSectionDto, ConfigSubagentRoleTierDto, ConfigToolEntryDto,
    ConfigTrajectoryMaintenanceDto, DEFAULT_SAMPLING_TOP_K,
};

fn read_ext<T: ExtValue>(
    key: &ExtKey<T>,
    snapshot: &ConfigOverviewSnapshot,
) -> Result<Option<T>, ChatError> {
    key.get(&snapshot.config.ext).map_err(Into::into)
}

/// Summarises an MCP transport for a settings row.
fn mcp_transport_summary(transport: &McpTransportConfig) -> String {
    match transport {
        McpTransportConfig::Stdio { command, .. } => format!("stdio: {command}"),
        McpTransportConfig::Http { url, .. } => format!("http: {url}"),
    }
}

pub(crate) fn build_policy_section_dto(config: &flm_config::FlmConfig) -> ConfigPolicySectionDto {
    let class_decisions = [
        ("pure", config.policy.pure),
        ("read_local", config.policy.read_local),
        ("write_local", config.policy.write_local),
        ("network", config.policy.network),
        ("dangerous", config.policy.dangerous),
    ]
    .into_iter()
    .map(|(key, decision)| ConfigPolicyDecisionEntryDto {
        key: key.to_owned(),
        decision: decision.as_str().to_owned(),
    })
    .collect();

    let mut normalized_overrides = std::collections::BTreeMap::new();
    for (tool, decision) in &config.policy.tool_overrides {
        let canonical = flm_config::patch::canonical_policy_tool_key(tool);
        if !normalized_overrides.contains_key(&canonical) || tool == &canonical {
            normalized_overrides.insert(canonical, decision.as_str().to_owned());
        }
    }
    let tool_overrides = normalized_overrides
        .into_iter()
        .map(|(key, decision)| ConfigPolicyDecisionEntryDto { key, decision })
        .collect();

    ConfigPolicySectionDto {
        class_decisions,
        tool_overrides,
        allowlist_files: config.filesystem.allowlist.files.clone(),
        allowlist_directories: config.filesystem.allowlist.directories.clone(),
    }
}

struct ProjectedRemoteBackendFields {
    endpoint: Option<String>,
    default_model: Option<String>,
    provider: Option<String>,
    resolved_endpoint: Option<String>,
}

fn extract_remote_backend_fields(
    snapshot: &ConfigOverviewSnapshot,
) -> ProjectedRemoteBackendFields {
    let primary = crate::mount::select_primary_remote_backend(&snapshot.config);

    let Some(backend) = primary else {
        return ProjectedRemoteBackendFields {
            endpoint: None,
            default_model: None,
            provider: None,
            resolved_endpoint: None,
        };
    };

    let resolved_ep = backend.resolved_endpoint();
    ProjectedRemoteBackendFields {
        endpoint: Some(backend.endpoint.clone()),
        default_model: backend.resolved_default_model().map(ToOwned::to_owned),
        provider: Some(backend.resolved_provider().to_owned()),
        resolved_endpoint: (!resolved_ep.is_empty()).then_some(resolved_ep),
    }
}

fn extract_remote_model_entry_dtos(
    model_tiers: &flm_config::ModelTiersConfig,
) -> Vec<ConfigRemoteModelEntryDto> {
    model_tiers
        .remote_models
        .iter()
        .map(|entry| ConfigRemoteModelEntryDto {
            id: entry.resolved_id(),
            display_name: entry.resolved_display_name(),
            preset: entry.preset.as_str().to_owned(),
            endpoint_url: entry.resolved_endpoint_url(),
            remote_model_id: entry.resolved_remote_model_id().to_owned(),
            has_api_key: entry.api_key_ref.is_some()
                || entry
                    .api_key
                    .as_deref()
                    .is_some_and(|k| !k.trim().is_empty())
                || entry.resolve_api_key().is_some(),
            context_window: entry.context_window,
            supports_vision: entry.supports_vision,
            supports_audio: entry.supports_audio,
            supports_video: entry.supports_video,
            supports_tools: entry.supports_tools,
            supports_thinking: entry.supports_thinking,
            candidate_tiers: entry
                .candidate_tiers
                .iter()
                .map(|slot| slot.as_str().to_owned())
                .collect(),
            use_case_tags: entry
                .use_case_tags
                .iter()
                .map(|tag| tag.as_str().to_owned())
                .collect(),
        })
        .collect()
}

fn extract_sorted_tools_and_ext(
    snapshot: &ConfigOverviewSnapshot,
) -> (Vec<ConfigToolEntryDto>, Vec<ConfigExtEntryDto>) {
    let mut enabled_tools: Vec<ConfigToolEntryDto> = snapshot
        .config
        .tools
        .effective_tool_entries()
        .into_iter()
        .map(|(name, enabled)| ConfigToolEntryDto { name, enabled })
        .collect();
    enabled_tools.sort_by(|a, b| a.name.cmp(&b.name));

    let mut ext_entries: Vec<ConfigExtEntryDto> = snapshot
        .config
        .ext
        .iter()
        .map(|(k, v)| {
            let is_declared = flm_config::ext_registry::declared_ext_key(k.as_str()).is_some();
            let value_display = match v {
                toml::Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            ConfigExtEntryDto {
                key: k.as_str().to_owned(),
                value_display,
                is_declared,
            }
        })
        .collect();
    ext_entries.sort_by(|a, b| a.key.cmp(&b.key));
    (enabled_tools, ext_entries)
}

fn extract_model_tier_dtos(
    model_tiers: &flm_config::ModelTiersConfig,
) -> (
    Vec<ConfigActiveTierEntryDto>,
    Vec<ConfigSubagentRoleTierDto>,
) {
    let active_model_tiers = ModelTierSlot::ALL
        .into_iter()
        .map(|slot| ConfigActiveTierEntryDto {
            slot: slot.as_str().to_owned(),
            model_id: model_tiers.active.get(slot).map(ToOwned::to_owned),
        })
        .collect();

    let subagent_role_tiers = model_tiers
        .subagent_role_tiers
        .iter()
        .map(|(role, slot)| ConfigSubagentRoleTierDto {
            role: role.clone(),
            slot: slot.as_str().to_owned(),
        })
        .collect();
    (active_model_tiers, subagent_role_tiers)
}

fn build_shell_section_dto(config: &flm_config::FlmConfig) -> ConfigShellSectionDto {
    ConfigShellSectionDto {
        use_internal_shell: config.shell.use_internal_shell,
        compiled_with_internal_shell: flm_config::ShellConfig::default().use_internal_shell,
        full_shell: config.shell.full_shell,
        timeout_secs: config.agent.tool_timeout_secs,
        max_output_bytes: 65_536,
        allowed_commands: config.shell.command_patterns.clone(),
        denied_commands: config.shell.deny_patterns.clone(),
    }
}

fn build_python_sandbox_dto(tools: &flm_config::ToolsConfig) -> ConfigPythonSandboxDto {
    ConfigPythonSandboxDto {
        python_enable_requests: tools.python_enable_requests,
        python_enable_vfs: tools.python_enable_vfs,
        python_enabled_tools: tools
            .python_enabled_tools
            .iter()
            .map(|(name, &enabled)| ConfigToolEntryDto {
                name: name.clone(),
                enabled,
            })
            .collect(),
    }
}

const fn build_sandbox_section_dto(config: &flm_config::FlmConfig) -> ConfigSandboxSectionDto {
    ConfigSandboxSectionDto {
        allow_lan: config.network.allow_lan_access,
        max_tool_memory_mb: config.policy.max_tool_memory_mb,
        max_python_suspensions: config.policy.max_python_suspensions,
        max_traversal_entries: config.policy.max_traversal_entries,
    }
}

const fn build_scheduling_section_dto(
    scheduling: &flm_config::SchedulingConfig,
) -> ConfigSchedulingSectionDto {
    ConfigSchedulingSectionDto {
        quantum_tokens: scheduling.quantum_tokens,
        interactive_weight: scheduling.interactive_weight,
        background_weight: scheduling.background_weight,
        bulk_weight: scheduling.bulk_weight,
        max_concurrent_runs: scheduling.max_concurrent_runs,
    }
}

const MAX_CACHED_OVERVIEW_SECTIONS: usize = 8;

#[derive(Debug, Clone)]
struct ProjectedConfigOverviewSections {
    notifications: ConfigNotificationDto,
    keybindings: ConfigKeybindingsDto,
    hub: ConfigHubSectionDto,
    storage_retention: ConfigStorageSectionDto,
    sampling_defaults: ConfigSamplingSectionDto,
}

impl ProjectedConfigOverviewSections {
    fn from_config(config: &flm_config::FlmConfig) -> Self {
        Self {
            notifications: build_notification_dto(&config.notifications),
            keybindings: build_keybindings_dto(&config.keybindings),
            hub: build_hub_section_dto(&config.hub),
            storage_retention: build_storage_section_dto(&config.storage, &config.session),
            sampling_defaults: build_sampling_section_dto(&config.sampling),
        }
    }
}

fn overview_sections_cache()
-> &'static std::sync::Mutex<std::collections::VecDeque<(String, ProjectedConfigOverviewSections)>>
{
    static CACHE: std::sync::OnceLock<
        std::sync::Mutex<std::collections::VecDeque<(String, ProjectedConfigOverviewSections)>>,
    > = std::sync::OnceLock::new();
    CACHE.get_or_init(|| {
        std::sync::Mutex::new(std::collections::VecDeque::with_capacity(
            MAX_CACHED_OVERVIEW_SECTIONS,
        ))
    })
}

fn cache_overview_sections(toml_text: &str, sections: ProjectedConfigOverviewSections) {
    let mut guard = overview_sections_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(pos) = guard.iter().position(|(k, _)| k == toml_text) {
        guard.remove(pos);
    }
    if guard.len() >= MAX_CACHED_OVERVIEW_SECTIONS {
        guard.pop_front();
    }
    guard.push_back((toml_text.to_owned(), sections));
}

fn lookup_cached_overview_sections(toml_text: &str) -> Option<ProjectedConfigOverviewSections> {
    let guard = overview_sections_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard
        .iter()
        .rev()
        .find(|(k, _)| k == toml_text)
        .map(|(_, v)| v.clone())
}

#[cfg(test)]
static TEST_TOML_PARSE_COUNT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

fn parse_and_cache_overview_sections(toml_text: &str) -> Option<ProjectedConfigOverviewSections> {
    if let Some(cached) = lookup_cached_overview_sections(toml_text) {
        return Some(cached);
    }
    #[cfg(test)]
    TEST_TOML_PARSE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    match flm_config::FlmConfig::from_toml(toml_text) {
        Ok(cfg) => {
            let sections = ProjectedConfigOverviewSections::from_config(&cfg);
            cache_overview_sections(toml_text, sections.clone());
            Some(sections)
        }
        Err(err) => {
            tracing::debug!("fallback to default projected ConfigOverviewDto sections: {err}");
            None
        }
    }
}

impl ConfigOverviewDto {
    /// Extracts a projection DTO from a canonical Rust [`ConfigOverviewSnapshot`].
    ///
    /// # Errors
    /// Returns [`ChatError`] when a declared `[ext]` key holds a value of the wrong shape or the
    /// local context budget does not fit the FFI integer width.
    pub fn from_snapshot(snapshot: &ConfigOverviewSnapshot) -> Result<Self, ChatError> {
        let remote_fields = extract_remote_backend_fields(snapshot);
        let remote_models = extract_remote_model_entry_dtos(&snapshot.config.model_tiers);
        let (enabled_tools, ext_entries) = extract_sorted_tools_and_ext(snapshot);
        let (active_model_tiers, subagent_role_tiers) =
            extract_model_tier_dtos(&snapshot.config.model_tiers);

        let provenance = snapshot
            .provenance
            .iter()
            .map(|p| crate::api::config::types::ConfigProvenanceItemDto {
                key: p.key.clone(),
                layer: p.layer.clone(),
                source_detail: p.source_detail.clone(),
            })
            .collect();

        let mcp_servers: Vec<ConfigMcpServerEntryDto> = snapshot
            .config
            .mcp
            .servers
            .values()
            .map(|server| ConfigMcpServerEntryDto {
                id: server.id.clone(),
                enabled: server.enabled,
                transport_summary: mcp_transport_summary(&server.transport),
            })
            .collect();

        let max_context_length = snapshot
            .config
            .backends
            .local
            .max_context
            .map(u32::try_from)
            .transpose()
            .map_err(|e| ChatError::Internal {
                details: format!("max_context out of u32 range: {e}"),
            })?;

        cache_overview_sections(
            &snapshot.toml_text,
            ProjectedConfigOverviewSections::from_config(&snapshot.config),
        );

        Ok(Self {
            toml_text: snapshot.toml_text.clone(),
            mcp_json_text: snapshot.mcp_json_text.clone(),
            persisted_path: snapshot.persisted_path.clone(),
            store_kind: format!("{:?}", snapshot.store.kind),
            store_description: snapshot.store.describe(),
            theme_mode: read_ext(&UI_THEME_MODE, snapshot)?,
            onboarding_completed: matches!(
                read_ext(&UI_ONBOARDING_COMPLETED, snapshot)?,
                Some(true)
            ),
            settings_last_category: read_ext(&UI_SETTINGS_LAST_CATEGORY, snapshot)?,
            workbench_left_rail_width: read_ext(&UI_WORKBENCH_LEFT_RAIL_WIDTH, snapshot)?,
            default_session_mode: snapshot.config.execution.default_mode.into(),
            tts_response_mode: snapshot.config.voice.tts_response_mode.as_str().to_owned(),
            default_backend: snapshot.config.routing.default.clone(),
            remote_endpoint: remote_fields.endpoint,
            remote_default_model: remote_fields.default_model,
            remote_provider: remote_fields.provider,
            remote_resolved_endpoint: remote_fields.resolved_endpoint,
            remote_models,
            max_context_length,
            allowed_models: snapshot.config.routing.allowed_models.clone(),
            allow_agent_config_edit: snapshot.config.tools.allow_agent_config_edit,
            enabled_tools,
            mcp_servers,
            autoresume_policy: snapshot.config.session.autoresume.as_str().to_owned(),
            temperature: snapshot.config.sampling.temperature.get(),
            top_p: snapshot.config.sampling.top_p.get(),
            max_output_tokens: snapshot.config.sampling.max_output_tokens,
            seed: snapshot.config.sampling.seed,
            active_preset: read_ext(&ASSISTANT_ACTIVE_PRESET, snapshot)?
                .unwrap_or_else(|| PRESET_NAME_ASSISTANT.to_owned()),
            microphone_permission_granted: matches!(
                read_ext(&UI_MICROPHONE_PERMISSION_GRANTED, snapshot)?,
                Some(true)
            ),
            background_service_permission_granted: !matches!(
                read_ext(&UI_BACKGROUND_SERVICE_PERMISSION_GRANTED, snapshot)?,
                Some(false)
            ),
            provenance,
            ext_entries,
            active_model_tiers,
            subagent_role_tiers,
            orchestrator_subagent_mode: snapshot
                .config
                .model_tiers
                .orchestrator_subagent_mode
                .as_str()
                .to_owned(),
            shell: build_shell_section_dto(&snapshot.config),
            trajectory_maintenance: build_trajectory_maintenance_dto(&snapshot.config.session),
            python_sandbox: build_python_sandbox_dto(&snapshot.config.tools),
            policy: build_policy_section_dto(&snapshot.config),
            sandbox: build_sandbox_section_dto(&snapshot.config),
            scheduling: build_scheduling_section_dto(&snapshot.config.scheduling),
            wgpu_shader_bounds: snapshot
                .config
                .engine
                .wgpu_shader_bounds
                .as_str()
                .to_owned(),
            engine_moe: build_engine_moe_dto(&snapshot.config.engine.moe),
            agent_tunables: build_agent_tunables_dto(&snapshot.config.agent),
        })
    }

    /// Projects `[notifications]` preferences from this overview DTO (`L150.C.1`).
    #[flutter_rust_bridge::frb(ignore)]
    #[must_use]
    pub fn notifications(&self) -> ConfigNotificationDto {
        parse_and_cache_overview_sections(&self.toml_text)
            .map_or_else(ConfigNotificationDto::default, |s| s.notifications)
    }

    /// Projects `[keybindings]` Vim mode and leader key settings from this overview DTO (`L150.C.2`).
    #[flutter_rust_bridge::frb(ignore)]
    #[must_use]
    pub fn keybindings(&self) -> ConfigKeybindingsDto {
        parse_and_cache_overview_sections(&self.toml_text)
            .map_or_else(ConfigKeybindingsDto::default, |s| s.keybindings)
    }

    /// Projects `[hub]` mirror endpoint, parallelism, and token status from this overview DTO (`L150.F.1`).
    #[flutter_rust_bridge::frb(ignore)]
    #[must_use]
    pub fn hub(&self) -> ConfigHubSectionDto {
        parse_and_cache_overview_sections(&self.toml_text)
            .map_or_else(ConfigHubSectionDto::default, |s| s.hub)
    }

    /// Projects `[storage]` retention days, snapshot turn interval, and encryption status from this overview DTO (`L150.F.2`).
    #[flutter_rust_bridge::frb(ignore)]
    #[must_use]
    pub fn storage_retention(&self) -> ConfigStorageSectionDto {
        parse_and_cache_overview_sections(&self.toml_text)
            .map_or_else(ConfigStorageSectionDto::default, |s| s.storage_retention)
    }

    /// Projects `[sampling]` default generation parameters from this overview DTO (`L150.F.3`).
    #[flutter_rust_bridge::frb(ignore)]
    #[must_use]
    pub fn sampling_defaults(&self) -> ConfigSamplingSectionDto {
        parse_and_cache_overview_sections(&self.toml_text).map_or_else(
            || ConfigSamplingSectionDto {
                temperature: std::time::Duration::try_from_secs_f64(self.temperature.max(0.0))
                    .map_or(0.0_f32, |d| d.as_secs_f32()),
                top_p: std::time::Duration::try_from_secs_f64(self.top_p.max(0.0))
                    .map_or(0.0_f32, |d| d.as_secs_f32()),
                top_k: DEFAULT_SAMPLING_TOP_K,
                max_tokens: Some(self.max_output_tokens as usize),
            },
            |s| s.sampling_defaults,
        )
    }
}

/// Projects [`flm_config::notifications::NotificationConfig`] into [`ConfigNotificationDto`] (`L150.C.1`).
#[flutter_rust_bridge::frb(ignore)]
#[must_use]
pub const fn build_notification_dto(
    notifications: &flm_config::notifications::NotificationConfig,
) -> ConfigNotificationDto {
    ConfigNotificationDto {
        system_notifications: notifications.os_notifications_on_decision
            || notifications.os_notifications_on_completion,
        sound: notifications.cli_terminal_bell_on_decision,
        attention_banner: notifications.in_app_decision_banners
            || notifications.in_app_completion_banners,
    }
}

/// Projects [`flm_config::keybindings::KeybindingConfig`] into [`ConfigKeybindingsDto`] (`L150.C.2`).
#[flutter_rust_bridge::frb(ignore)]
#[must_use]
pub fn build_keybindings_dto(
    keybindings: &flm_config::keybindings::KeybindingConfig,
) -> ConfigKeybindingsDto {
    ConfigKeybindingsDto {
        vim_mode: keybindings.vim_mode,
        leader_key: keybindings.leader_key.clone(),
    }
}

/// Projects [`flm_config::hub::HubConfig`] into [`ConfigHubSectionDto`] (`L150.F.1`).
#[flutter_rust_bridge::frb(ignore)]
#[must_use]
pub fn build_hub_section_dto(hub: &flm_config::hub::HubConfig) -> ConfigHubSectionDto {
    ConfigHubSectionDto {
        endpoint: hub.endpoint.clone(),
        max_parallel_files: hub.max_parallel_files,
        has_token: hub.token_ref.is_some(),
    }
}

/// Projects [`flm_config::StorageConfig`] and [`flm_config::SessionConfig`] into [`ConfigStorageSectionDto`] (`L150.F.2`).
#[flutter_rust_bridge::frb(ignore)]
#[must_use]
pub const fn build_storage_section_dto(
    storage: &flm_config::StorageConfig,
    session: &flm_config::SessionConfig,
) -> ConfigStorageSectionDto {
    let retention_days = match storage.retention_days {
        Some(days) => Some(days),
        None if session.retention_days > 0 => Some(session.retention_days),
        None => None,
    };
    ConfigStorageSectionDto {
        retention_days,
        snapshot_interval_turns: storage.snapshot_interval_turns,
        is_encrypted: storage.encrypted,
    }
}

/// Projects [`flm_config::sampling::SamplingConfig`] into [`ConfigSamplingSectionDto`] (`L150.F.3`).
#[flutter_rust_bridge::frb(ignore)]
#[must_use]
pub fn build_sampling_section_dto(
    sampling: &flm_config::sampling::SamplingConfig,
) -> ConfigSamplingSectionDto {
    ConfigSamplingSectionDto {
        temperature: sampling.temperature.as_f32(),
        top_p: sampling.top_p.as_f32(),
        top_k: DEFAULT_SAMPLING_TOP_K,
        max_tokens: Some(sampling.max_output_tokens as usize),
    }
}

fn build_trajectory_maintenance_dto(
    session: &flm_config::SessionConfig,
) -> ConfigTrajectoryMaintenanceDto {
    ConfigTrajectoryMaintenanceDto {
        compress_after_days: session.compress_after_days,
        compression_mode: session.compression_mode.to_string(),
        retention_days: session.retention_days,
        max_retained_conversations: session.max_retained_conversations,
        artifact_cleanup_policy: session.artifact_cleanup_policy.to_string(),
        artifact_retention_days: session.artifact_retention_days,
        max_artifact_versions: session.max_artifact_versions,
        prune_unreferenced_attachments: session.prune_unreferenced_attachments,
        preserve_bookmarked_conversations: session.preserve_bookmarked_conversations,
        maintenance_batch_size: session.maintenance_batch_size,
    }
}

const fn build_engine_moe_dto(moe: &flm_config::EngineMoeConfig) -> ConfigEngineMoeDto {
    ConfigEngineMoeDto {
        min_k: moe.min_k,
        max_k: moe.max_k,
        top_p_experts: moe.top_p_experts,
        locality_bias_delta: moe.locality_bias_delta,
        max_cold_experts_per_layer: moe.max_cold_experts_per_layer,
        singleton_miss_weight_floor: moe.singleton_miss_weight_floor,
    }
}

const fn build_agent_tunables_dto(
    agent: &flm_config::AgentTunablesConfig,
) -> ConfigAgentTunablesDto {
    ConfigAgentTunablesDto {
        max_turn_steps: agent.max_turn_steps,
        tool_timeout_secs: agent.tool_timeout_secs,
        async_upgrade_threshold_ms: agent.async_upgrade_threshold_ms,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use super::*;

    #[test]
    fn config_overview_dto_projects_all_five_sections_without_reparsing_toml() {
        let mut cfg = flm_config::FlmConfig::default();
        cfg.keybindings.vim_mode = true;
        cfg.hub.max_parallel_files = 6;
        cfg.storage.retention_days = Some(45);
        cfg.sampling.max_output_tokens = 2048;
        cfg.model_tiers.orchestrator_subagent_mode =
            flm_config::tiers::OrchestratorSubagentMode::PreferSmallSubagents;
        cfg.engine.wgpu_shader_bounds = flm_config::WgpuShaderBoundsConfig::Trusted;
        let toml_text = cfg.to_toml().expect("serialize config toml");

        let snapshot = ConfigOverviewSnapshot {
            config: cfg,
            toml_text: format!("{toml_text}\n# overview-cache-test-unique-from-snapshot"),
            mcp_json_text: "{}".to_owned(),
            persisted_path: String::new(),
            store: flm_config::ConfigStoreDescription {
                kind: flm_config::ConfigStoreKind::Memory,
                layers: Vec::new(),
            },
            provenance: Vec::new(),
        };
        let dto = ConfigOverviewDto::from_snapshot(&snapshot).expect("from_snapshot");
        assert_eq!(
            dto.orchestrator_subagent_mode,
            flm_config::tiers::ORCHESTRATOR_MODE_PREFER_SMALL_SUBAGENTS_STR
        );
        assert_eq!(
            dto.wgpu_shader_bounds,
            flm_config::WGPU_SHADER_BOUNDS_TRUSTED_STR
        );

        let before_snapshot_reads = TEST_TOML_PARSE_COUNT.load(Ordering::Acquire);
        let notif = dto.notifications();
        let kb = dto.keybindings();
        let hub = dto.hub();
        let storage = dto.storage_retention();
        let sampling = dto.sampling_defaults();
        let after_snapshot_reads = TEST_TOML_PARSE_COUNT.load(Ordering::Acquire);
        assert_eq!(
            after_snapshot_reads, before_snapshot_reads,
            "from_snapshot must pre-project all 5 sections with 0 TOML re-parses"
        );
        let default_notif = ConfigNotificationDto::default();
        assert_eq!(
            notif.system_notifications,
            default_notif.system_notifications
        );
        assert_eq!(notif.sound, default_notif.sound);
        assert_eq!(notif.attention_banner, default_notif.attention_banner);
        assert!(kb.vim_mode);
        assert_eq!(hub.max_parallel_files, 6);
        assert_eq!(storage.retention_days, Some(45));
        assert_eq!(sampling.max_tokens, Some(2048));

        let mut manual_dto = dto;
        manual_dto.toml_text = format!("{toml_text}\n# overview-cache-test-unique-manual");
        let before_manual = TEST_TOML_PARSE_COUNT.load(Ordering::Acquire);
        let notif2 = manual_dto.notifications();
        let kb2 = manual_dto.keybindings();
        let hub2 = manual_dto.hub();
        let storage2 = manual_dto.storage_retention();
        let sampling2 = manual_dto.sampling_defaults();
        let after_manual = TEST_TOML_PARSE_COUNT.load(Ordering::Acquire);
        assert_eq!(
            after_manual - before_manual,
            1,
            "all 5 section projections on an uncached ConfigOverviewDto must parse TOML at most once"
        );
        assert_eq!(notif2.system_notifications, notif.system_notifications);
        assert_eq!(notif2.sound, notif.sound);
        assert_eq!(notif2.attention_banner, notif.attention_banner);
        assert_eq!(kb2.vim_mode, kb.vim_mode);
        assert_eq!(kb2.leader_key, kb.leader_key);
        assert_eq!(hub2.max_parallel_files, hub.max_parallel_files);
        assert_eq!(storage2.retention_days, storage.retention_days);
        assert_eq!(sampling2.max_tokens, sampling.max_tokens);
    }
}
