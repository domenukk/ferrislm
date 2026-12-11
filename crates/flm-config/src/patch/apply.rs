//! In-memory configuration application logic for [`crate::patch::ConfigPatch`].

use std::borrow::ToOwned;

use super::{
    ConfigPatch, IMPLICIT_REMOTE_BACKEND_ID,
    validation::{
        canonical_policy_tool_key, legacy_policy_tool_aliases, parse_hub_token_ref,
        validate_agent_tunables, validate_engine_moe, validate_hub_settings,
        validate_keybindings_leader_key, validate_model_tier_active_id, validate_sampling_defaults,
        validate_scheduling_limits, validate_storage_retention, validate_subagent_role,
    },
};
use crate::{
    error::ConfigError,
    mcp::McpServerExposureScope,
    policy_config::{MAX_TOOL_MEMORY_MB, MIN_TOOL_MEMORY_MB},
    sampling::FiniteF64,
    schema::{FlmConfig, RemoteBackendConfig},
};

const LOCAL_BACKEND_ROUTING_ID: &str = "local";

fn update_primary_remote_backend<F: FnOnce(&mut RemoteBackendConfig)>(
    config: &mut FlmConfig,
    mutate: F,
) {
    let routing_default = config.routing.default.trim();
    let idx = if !routing_default.is_empty() && routing_default != LOCAL_BACKEND_ROUTING_ID {
        config
            .backends
            .remote
            .iter()
            .position(|b| b.id == routing_default)
    } else {
        None
    }
    .or_else(|| {
        config
            .backends
            .remote
            .iter()
            .position(|b| b.id == IMPLICIT_REMOTE_BACKEND_ID)
    })
    .or_else(|| (!config.backends.remote.is_empty()).then_some(0));

    if let Some(target_idx) = idx
        && let Some(target) = config.backends.remote.get_mut(target_idx)
    {
        mutate(target);
    } else {
        let new_id = if !routing_default.is_empty() && routing_default != LOCAL_BACKEND_ROUTING_ID {
            routing_default.to_owned()
        } else {
            IMPLICIT_REMOTE_BACKEND_ID.to_owned()
        };
        let mut entry = RemoteBackendConfig {
            id: new_id,
            ..RemoteBackendConfig::default()
        };
        mutate(&mut entry);
        config.backends.remote.push(entry);
    }
}

impl ConfigPatch {
    /// Applies this patch in-place to an in-memory [`FlmConfig`].
    ///
    /// # Errors
    /// Returns [`ConfigError`] when the patch references an unknown MCP server, carries an
    /// invalid `[ext]` value or `mcp.json`/TOML document that does not parse.
    pub fn apply_to(&self, config: &mut FlmConfig) -> Result<(), ConfigError> {
        match self {
            Self::TtsResponseMode(mode) => config.voice.tts_response_mode = *mode,
            Self::DefaultSessionMode(mode) => config.execution.default_mode = *mode,
            Self::DefaultBackend(backend) => config.routing.default.clone_from(backend),
            Self::RemoteEndpoint(_)
            | Self::RemoteDefaultModel(_)
            | Self::RemoteProvider(_)
            | Self::LocalModelPath(_)
            | Self::AllowedModels(_)
            | Self::AllowAgentConfigEdit(_)
            | Self::ToolEnabled { .. }
            | Self::PythonToolEnabled { .. }
            | Self::PythonEnableRequests(_)
            | Self::PythonEnableVfs(_)
            | Self::McpServerEnabled { .. }
            | Self::McpExposeBuiltinToolsAsServer(_)
            | Self::McpServerExposureScope(_)
            | Self::McpServerAuthToken(_)
            | Self::McpServerToolOverride { .. }
            | Self::ImportMcpJson(_) => {
                self.apply_mcp_to_config(config)?;
            }
            Self::Autoresume(_)
            | Self::SessionCompressAfterDays(_)
            | Self::SessionCompressionMode(_)
            | Self::SessionRetentionDays(_)
            | Self::SessionMaxRetainedConversations(_)
            | Self::SessionArtifactCleanupPolicy(_)
            | Self::SessionArtifactRetentionDays(_)
            | Self::SessionMaxArtifactVersions(_)
            | Self::SessionPruneUnreferencedAttachments(_)
            | Self::SessionPreserveBookmarkedConversations(_)
            | Self::SessionMaintenanceBatchSize(_)
            | Self::LocalMaxContext(_)
            | Self::SamplingTemperature(_)
            | Self::SamplingTopP(_)
            | Self::SamplingMaxOutputTokens(_)
            | Self::SamplingSeed(_)
            | Self::BackgroundServiceRamLimitMb(_)
            | Self::BackgroundPythonHeapLimitMb(_)
            | Self::ShellCommandPatterns(_)
            | Self::ShellUseInternalShell(_)
            | Self::ShellFullShell(_)
            | Self::ShellEnabledOnMobile(_)
            | Self::ShellTermuxBridgeEnabled(_)
            | Self::ShellDefaultEngine(_)
            | Self::AgentToolTimeoutSecs(_) => {
                self.apply_session_or_sampling_to_config(config)?;
            }
            Self::PolicyClassDecision { .. }
            | Self::PolicyToolOverride { .. }
            | Self::PolicyAllowlistFiles(_)
            | Self::PolicyAllowlistDirectories(_)
            | Self::SandboxAllowLan(_)
            | Self::SandboxLimits { .. } => {
                self.apply_policy_or_sandbox_to_config(config)?;
            }
            Self::ExtSet { key, value } => config.ext.insert(key.clone(), value.clone())?,
            Self::ExtRemove(key) => {
                let removed = config.ext.remove(key);
                if removed {
                    tracing::debug!(key = %key.as_str(), "removed ext key during patch application");
                }
            }
            Self::ModelTierSlotActive { .. }
            | Self::UpsertRemoteCatalogueModel { .. }
            | Self::RemoveRemoteCatalogueModel { .. }
            | Self::SetOsSystemCatalogueModelEnabled { .. }
            | Self::SetModelSizeTierTag { .. }
            | Self::SubagentRoleTier { .. }
            | Self::OrchestratorSubagentMode(_)
            | Self::SchedulingLimits { .. }
            | Self::WgpuShaderBounds(_)
            | Self::EngineMoe(_)
            | Self::AgentTunables { .. }
            | Self::NotificationSettings { .. }
            | Self::Keybindings { .. } => {
                self.apply_tier_or_scheduling_to_config(config)?;
            }
            Self::HubSettings { .. }
            | Self::StorageRetention { .. }
            | Self::SamplingDefaults { .. } => {
                self.apply_phase_f_to_config(config)?;
            }
            Self::CodeIntelligence(_)
            | Self::CpuExecution(_)
            | Self::SpeculativeDecoding(_)
            | Self::PlacementAndAdapters(_)
            | Self::MemoryBudget(_)
            | Self::AppendHook(_)
            | Self::ClearHooks
            | Self::StructuredJson(_) => {
                self.apply_advanced_to_config(config)?;
            }
            Self::Batch(patches) => {
                for patch in patches {
                    patch.apply_to(config)?;
                }
            }
            Self::RawTomlOverride(raw) => {
                let mut parsed = FlmConfig::from_toml(raw)?;
                parsed.model_tiers.validate_no_raw_secret_literals()?;
                for remote in &mut parsed.model_tiers.remote_models {
                    if let Some(raw_key) = remote.api_key.take() {
                        let trimmed = raw_key.trim();
                        if !trimmed.is_empty() && remote.api_key_ref.is_none() {
                            remote.api_key_ref =
                                Some(trimmed.parse::<crate::model_tiers::RemoteApiKeyRef>()?);
                        }
                    }
                }
                *config = parsed;
            }
        }
        Ok(())
    }

    fn apply_mcp_to_config(&self, config: &mut FlmConfig) -> Result<(), ConfigError> {
        match self {
            Self::RemoteEndpoint(endpoint) => {
                update_primary_remote_backend(config, |first| first.endpoint.clone_from(endpoint));
            }
            Self::RemoteDefaultModel(model) => {
                let normalized = model
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned);
                update_primary_remote_backend(config, |first| first.default_model = normalized);
            }
            Self::RemoteProvider(provider) => {
                let normalized = provider
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned);
                update_primary_remote_backend(config, |first| first.provider = normalized);
            }
            Self::LocalModelPath(path) => config.backends.local.model_path = Some(path.clone()),
            Self::AllowedModels(models) => config.routing.allowed_models.clone_from(models),
            Self::AllowAgentConfigEdit(allow) => config.tools.allow_agent_config_edit = *allow,
            Self::ToolEnabled { tool, enabled } => {
                config.tools.set_tool_enabled(tool.clone(), *enabled);
            }
            Self::PythonToolEnabled { tool, enabled } => {
                config.tools.set_python_tool_enabled(tool.clone(), *enabled);
            }
            Self::PythonEnableRequests(enable) => {
                config.tools.python_enable_requests = *enable;
            }
            Self::PythonEnableVfs(enable) => {
                config.tools.python_enable_vfs = *enable;
            }
            Self::McpServerEnabled { server_id, enabled } => {
                let server = config.mcp.servers.get_mut(server_id).ok_or_else(|| {
                    ConfigError::UnknownMcpServer {
                        server_id: server_id.clone(),
                    }
                })?;
                server.enabled = *enabled;
            }
            Self::McpExposeBuiltinToolsAsServer(expose) => {
                config.mcp.expose_builtin_tools_as_server = *expose;
                if !*expose {
                    config.mcp.server_exposure_scope = McpServerExposureScope::Disabled;
                } else if config.mcp.server_exposure_scope == McpServerExposureScope::Disabled {
                    config.mcp.server_exposure_scope = McpServerExposureScope::LoopbackOnly;
                }
            }
            Self::McpServerExposureScope(scope) => {
                config.mcp.server_exposure_scope = *scope;
                config.mcp.expose_builtin_tools_as_server =
                    *scope != McpServerExposureScope::Disabled;
            }
            Self::McpServerAuthToken(token) => {
                config.mcp.server_auth_token = token
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned);
            }
            Self::McpServerToolOverride {
                server_id,
                tool,
                enabled,
            } => {
                let server = config.mcp.servers.get_mut(server_id).ok_or_else(|| {
                    ConfigError::UnknownMcpServer {
                        server_id: server_id.clone(),
                    }
                })?;
                server.tool_overrides.insert(tool.clone(), *enabled);
            }
            Self::ImportMcpJson(json) => {
                let imported = config.mcp.import_mcp_json(json)?;
                if imported == 0 {
                    return Err(ConfigError::InvalidValue {
                        key: "mcp".to_owned(),
                        value: json.clone(),
                        expected: "an mcp.json document declaring at least one server".to_owned(),
                    });
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn apply_session_or_sampling_to_config(
        &self,
        config: &mut FlmConfig,
    ) -> Result<(), ConfigError> {
        match self {
            Self::Autoresume(policy) => config.session.autoresume = *policy,
            Self::SessionCompressAfterDays(days) => config.session.compress_after_days = *days,
            Self::SessionCompressionMode(mode) => config.session.compression_mode = *mode,
            Self::SessionRetentionDays(days) => config.session.retention_days = *days,
            Self::SessionMaxRetainedConversations(max_conv) => {
                config.session.max_retained_conversations = *max_conv;
            }
            Self::SessionArtifactCleanupPolicy(policy) => {
                config.session.artifact_cleanup_policy = *policy;
            }
            Self::SessionArtifactRetentionDays(days) => {
                config.session.artifact_retention_days = *days;
            }
            Self::SessionMaxArtifactVersions(max_ver) => {
                config.session.max_artifact_versions = *max_ver;
                config.session.validate()?;
            }
            Self::SessionPruneUnreferencedAttachments(prune) => {
                config.session.prune_unreferenced_attachments = *prune;
            }
            Self::SessionPreserveBookmarkedConversations(preserve) => {
                config.session.preserve_bookmarked_conversations = *preserve;
            }
            Self::SessionMaintenanceBatchSize(batch_size) => {
                config.session.maintenance_batch_size = *batch_size;
                config.session.validate()?;
            }
            Self::LocalMaxContext(max_context) => {
                config.backends.local.max_context = Some(*max_context);
            }
            Self::SamplingTemperature(temperature) => {
                config.sampling.temperature = FiniteF64::new(*temperature)?;
                config.sampling.validate()?;
            }
            Self::SamplingTopP(top_p) => {
                config.sampling.top_p = FiniteF64::new(*top_p)?;
                config.sampling.validate()?;
            }
            Self::SamplingMaxOutputTokens(max_output_tokens) => {
                config.sampling.max_output_tokens = *max_output_tokens;
                config.sampling.validate()?;
            }
            Self::SamplingSeed(seed) => {
                config.sampling.seed = *seed;
                config.sampling.validate()?;
            }
            Self::BackgroundServiceRamLimitMb(limit_mb) => {
                config.execution.background_service_ram_limit_mb = *limit_mb;
                config.execution.validate()?;
            }
            Self::BackgroundPythonHeapLimitMb(limit_mb) => {
                config.execution.background_python_heap_limit_mb = *limit_mb;
                config.execution.validate()?;
            }
            Self::ShellCommandPatterns(patterns) => {
                let mut deduped = Vec::with_capacity(patterns.len());
                for pat in patterns.iter().map(|s| s.trim()).filter(|s| !s.is_empty()) {
                    if !deduped.iter().any(|existing: &String| existing == pat) {
                        deduped.push(pat.to_owned());
                    }
                }
                config.shell.command_patterns = deduped;
            }
            Self::ShellUseInternalShell(use_internal) => {
                config.shell.use_internal_shell = *use_internal;
            }
            Self::ShellFullShell(full) => config.shell.full_shell = *full,
            Self::ShellEnabledOnMobile(enabled) => config.shell.enabled_on_mobile = *enabled,
            Self::ShellTermuxBridgeEnabled(enabled) => {
                config.shell.termux_bridge_enabled = *enabled;
            }
            Self::ShellDefaultEngine(engine) => {
                let trimmed = engine.trim();
                config.shell.default_engine = (!trimmed.is_empty()).then(|| trimmed.to_owned());
            }
            Self::AgentToolTimeoutSecs(secs) => config.agent.tool_timeout_secs = *secs,
            _ => {}
        }
        Ok(())
    }

    fn apply_phase_f_to_config(&self, config: &mut FlmConfig) -> Result<(), ConfigError> {
        match self {
            Self::HubSettings {
                endpoint,
                max_parallel_files,
                token,
            } => {
                validate_hub_settings(endpoint.as_deref(), *max_parallel_files, token.as_deref())?;
                config.hub.endpoint = endpoint
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned);
                if let Some(n) = max_parallel_files {
                    config.hub.max_parallel_files = *n;
                }
                if let Some(tok) = token {
                    config.hub.token_ref = parse_hub_token_ref(tok)?;
                }
            }
            Self::StorageRetention {
                retention_days,
                snapshot_interval_turns,
            } => {
                validate_storage_retention(*retention_days, *snapshot_interval_turns)?;
                config.storage.retention_days = *retention_days;
                if let Some(days) = retention_days {
                    config.session.retention_days = *days;
                }
                config.storage.snapshot_interval_turns = *snapshot_interval_turns;
            }
            Self::SamplingDefaults {
                temperature,
                top_p,
                top_k,
                max_tokens,
            } => {
                validate_sampling_defaults(*temperature, *top_p, *top_k, *max_tokens)?;
                if let Some(t) = temperature {
                    let f64_val =
                        t.to_string()
                            .parse::<f64>()
                            .map_err(|err| ConfigError::InvalidValue {
                                key: crate::sampling::SAMPLING_TEMPERATURE_KEY.to_owned(),
                                value: t.to_string(),
                                expected: err.to_string(),
                            })?;
                    config.sampling.temperature = FiniteF64::new(f64_val)?;
                }
                if let Some(p) = top_p {
                    let f64_val =
                        p.to_string()
                            .parse::<f64>()
                            .map_err(|err| ConfigError::InvalidValue {
                                key: crate::sampling::SAMPLING_TOP_P_KEY.to_owned(),
                                value: p.to_string(),
                                expected: err.to_string(),
                            })?;
                    config.sampling.top_p = FiniteF64::new(f64_val)?;
                }
                if let Some(k) = top_k {
                    config.sampling.top_k = Some(*k);
                }
                if let Some(m) = max_tokens {
                    config.sampling.max_output_tokens =
                        u32::try_from(*m).map_err(|err| ConfigError::InvalidValue {
                            key: crate::sampling::SAMPLING_MAX_OUTPUT_TOKENS_KEY.to_owned(),
                            value: m.to_string(),
                            expected: err.to_string(),
                        })?;
                }
                config.sampling.validate()?;
            }
            _ => {}
        }
        Ok(())
    }

    fn apply_tier_or_scheduling_to_config(
        &self,
        config: &mut FlmConfig,
    ) -> Result<(), ConfigError> {
        match self {
            Self::ModelTierSlotActive { slot, model_id } => {
                let clean = validate_model_tier_active_id(*slot, model_id)?.map(ToOwned::to_owned);
                config
                    .model_tiers
                    .active
                    .assign_exclusive_slot(*slot, clean);
                config.model_tiers.validate()?;
            }
            Self::UpsertRemoteCatalogueModel {
                entry,
                assign_active_tier,
            } => {
                let (normalized, resolved_id) =
                    super::remote_catalogue::validate_and_normalize_remote_entry(
                        entry,
                        *assign_active_tier,
                    )?;
                config
                    .model_tiers
                    .upsert_remote_model(normalized, *assign_active_tier)
                    .map_err(|reason| ConfigError::InvalidValue {
                        key: "model_tiers.remote_models".to_owned(),
                        value: resolved_id,
                        expected: reason,
                    })?;
                config.model_tiers.validate()?;
            }
            Self::RemoveRemoteCatalogueModel { id } => {
                let trimmed = id.trim();
                if trimmed.is_empty() {
                    return Err(ConfigError::InvalidValue {
                        key: "model_tiers.remote_models.id".to_owned(),
                        value: id.clone(),
                        expected: "non-empty remote catalogue model identifier".to_owned(),
                    });
                }
                let removed = config.model_tiers.remove_remote_model(trimmed);
                if removed {
                    tracing::debug!(id = %trimmed, "removed remote catalogue model during patch application");
                }
            }
            Self::SetOsSystemCatalogueModelEnabled { id, enabled } => {
                config
                    .model_tiers
                    .set_os_system_model_enabled(id, *enabled)
                    .map_err(|reason| ConfigError::InvalidValue {
                        key: "model_tiers.os_system_models.id".to_owned(),
                        value: id.clone(),
                        expected: reason,
                    })?;
                config.model_tiers.validate()?;
            }
            Self::SetModelSizeTierTag { model_id, tier } => {
                config
                    .model_tiers
                    .set_model_size_tier_tag(model_id, *tier)
                    .map_err(|reason| ConfigError::InvalidValue {
                        key: "model_tiers.size_tier_tag".to_owned(),
                        value: model_id.clone(),
                        expected: reason,
                    })?;
                config.model_tiers.validate()?;
            }
            Self::SubagentRoleTier { role, slot } => {
                let clean_role = validate_subagent_role(role)?;
                config
                    .model_tiers
                    .subagent_role_tiers
                    .insert(clean_role, *slot);
            }
            Self::OrchestratorSubagentMode(mode) => {
                config.model_tiers.orchestrator_subagent_mode = *mode;
            }
            Self::SchedulingLimits {
                quantum_tokens,
                interactive_weight,
                background_weight,
                bulk_weight,
                max_concurrent_runs,
            } => {
                validate_scheduling_limits(
                    *quantum_tokens,
                    *interactive_weight,
                    *background_weight,
                    *bulk_weight,
                    *max_concurrent_runs,
                )?;
                config.scheduling.quantum_tokens = *quantum_tokens;
                config.scheduling.interactive_weight = *interactive_weight;
                config.scheduling.background_weight = *background_weight;
                config.scheduling.bulk_weight = *bulk_weight;
                config.scheduling.max_concurrent_runs = *max_concurrent_runs;
            }
            Self::WgpuShaderBounds(policy) => {
                config.engine.wgpu_shader_bounds = *policy;
            }
            Self::EngineMoe(moe) => {
                validate_engine_moe(moe)?;
                config.engine.moe = moe.clone();
            }
            Self::AgentTunables {
                max_turn_steps,
                tool_timeout_secs,
                async_upgrade_threshold_ms,
            } => {
                validate_agent_tunables(
                    *max_turn_steps,
                    *tool_timeout_secs,
                    *async_upgrade_threshold_ms,
                )?;
                config.agent.max_turn_steps = *max_turn_steps;
                config.agent.tool_timeout_secs = *tool_timeout_secs;
                config.agent.async_upgrade_threshold_ms = *async_upgrade_threshold_ms;
            }
            Self::NotificationSettings {
                system_notifications,
                sound,
                attention_banner,
            } => {
                config.notifications.os_notifications_on_decision = *system_notifications;
                config.notifications.os_notifications_on_completion = *system_notifications;
                config.notifications.notify_on_decision_required =
                    *system_notifications || *attention_banner;
                config.notifications.notify_on_background_turn_complete =
                    *system_notifications || *attention_banner;
                config.notifications.cli_terminal_bell_on_decision = *sound;
                config.notifications.in_app_decision_banners = *attention_banner;
                config.notifications.in_app_completion_banners = *attention_banner;
            }
            Self::Keybindings {
                vim_mode,
                leader_key,
            } => {
                let clean_leader = validate_keybindings_leader_key(leader_key)?;
                config.keybindings.vim_mode = *vim_mode;
                clean_leader.clone_into(&mut config.keybindings.leader_key);
            }
            _ => {}
        }
        Ok(())
    }

    fn apply_policy_or_sandbox_to_config(&self, config: &mut FlmConfig) -> Result<(), ConfigError> {
        match self {
            Self::PolicyClassDecision {
                class_name,
                decision,
            } if !config.policy.set_class_decision(class_name, *decision) => {
                Err(ConfigError::InvalidValue {
                    key: format!("policy.{}", class_name.trim()),
                    value: decision.as_str().to_owned(),
                    expected:
                        "permission class in {pure, read_local, write_local, network, dangerous}"
                            .to_owned(),
                })
            }
            Self::PolicyToolOverride { tool, decision } => {
                let clean = canonical_policy_tool_key(tool);
                if clean.is_empty() {
                    return Err(ConfigError::InvalidValue {
                        key: "policy.tool_overrides".to_owned(),
                        value: tool.clone(),
                        expected: "non-empty tool identifier".to_owned(),
                    });
                }
                if clean != tool.trim() {
                    let removed = config.policy.remove_tool_override(tool.trim());
                    if removed.is_some() {
                        tracing::debug!(tool = %tool.trim(), "removed legacy tool override");
                    }
                }
                for alias in legacy_policy_tool_aliases(&clean) {
                    let removed = config.policy.remove_tool_override(alias);
                    if removed.is_some() {
                        tracing::debug!(alias = %alias, "removed legacy tool override alias");
                    }
                }
                config.policy.set_tool_override(clean, *decision);
                config.reconcile_policy_and_permissions();
                Ok(())
            }
            Self::PolicyAllowlistFiles(files) => {
                config.filesystem.allowlist.files = files
                    .iter()
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
                    .collect();
                Ok(())
            }
            Self::PolicyAllowlistDirectories(directories) => {
                config.filesystem.allowlist.directories = directories
                    .iter()
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
                    .collect();
                Ok(())
            }
            Self::SandboxAllowLan(allow_lan) => {
                config.network.allow_lan_access = *allow_lan;
                Ok(())
            }
            Self::SandboxLimits {
                max_tool_memory_mb,
                max_python_suspensions,
                max_traversal_entries,
            } => {
                if !(*max_tool_memory_mb >= MIN_TOOL_MEMORY_MB
                    && *max_tool_memory_mb <= MAX_TOOL_MEMORY_MB)
                {
                    return Err(ConfigError::InvalidValue {
                        key: "policy.max_tool_memory_mb".to_owned(),
                        value: max_tool_memory_mb.to_string(),
                        expected: format!("integer in {MIN_TOOL_MEMORY_MB}..={MAX_TOOL_MEMORY_MB}"),
                    });
                }
                if *max_python_suspensions == 0 {
                    return Err(ConfigError::InvalidValue {
                        key: "policy.max_python_suspensions".to_owned(),
                        value: "0".to_owned(),
                        expected: "positive integer >= 1".to_owned(),
                    });
                }
                if *max_traversal_entries == 0 {
                    return Err(ConfigError::InvalidValue {
                        key: "policy.max_traversal_entries".to_owned(),
                        value: "0".to_owned(),
                        expected: "positive integer >= 1".to_owned(),
                    });
                }
                config.policy.max_tool_memory_mb = *max_tool_memory_mb;
                config.policy.max_python_suspensions = *max_python_suspensions;
                config.policy.max_traversal_entries = *max_traversal_entries;
                Ok(())
            }
            _ => Ok(()),
        }
    }
}
