//! TOML document mutation and round-trip preservation for [`crate::patch::ConfigPatch`].

use super::{
    ConfigPatch,
    validation::{
        canonical_policy_class_key, canonical_policy_tool_key, legacy_policy_tool_aliases,
        parse_hub_token_ref, validate_agent_tunables, validate_engine_moe, validate_hub_settings,
        validate_keybindings_leader_key, validate_model_tier_active_id, validate_sampling_defaults,
        validate_scheduling_limits, validate_storage_retention, validate_subagent_role,
    },
};
use crate::{
    error::ConfigError,
    mcp::McpServerExposureScope,
    schema::{EngineMoeConfig, FlmConfig},
};

impl ConfigPatch {
    /// Applies `patches` directly to the raw user TOML document via `toml_edit::DocumentMut` (`L75.J.4`).
    ///
    /// Preserves user comments and whitespace byte-for-byte while ensuring env/workspace/system/default
    /// layers are never flattened into the user's `agent.toml`.
    ///
    /// # Errors
    /// Returns [`ConfigError`] if parsing the existing user TOML or serializing a patch fragment fails.
    pub fn apply_patches_to_user_toml(
        existing_user_toml: Option<&str>,
        patches: &[Self],
        merged_user_cfg: &FlmConfig,
    ) -> Result<String, ConfigError> {
        let mut doc = existing_user_toml
            .unwrap_or("")
            .parse::<toml_edit::DocumentMut>()
            .map_err(|err| ConfigError::TomlParse {
                file: None,
                message: err.to_string(),
            })?;

        prune_legacy_full_dump_defaults(&mut doc);

        for patch in patches {
            patch.apply_to_toml_doc(&mut doc, merged_user_cfg)?;
        }
        Ok(doc.to_string())
    }

    pub(super) fn apply_to_toml_doc(
        &self,
        doc: &mut toml_edit::DocumentMut,
        merged_user_cfg: &FlmConfig,
    ) -> Result<(), ConfigError> {
        match self {
            Self::TtsResponseMode(mode) => {
                ensure_table(doc, "voice")["tts_response_mode"] = toml_edit::value(mode.as_str());
            }
            Self::DefaultSessionMode(mode) => {
                ensure_table(doc, "execution")["default_mode"] = toml_edit::value(mode.as_str());
            }
            Self::DefaultBackend(backend) => {
                ensure_table(doc, "routing")["default"] = toml_edit::value(backend.as_str());
            }
            Self::RemoteEndpoint(_) | Self::RemoteDefaultModel(_) | Self::RemoteProvider(_) => {
                let sub = toml_edit::ser::to_document(&merged_user_cfg.backends).map_err(|e| {
                    ConfigError::TomlSerialize {
                        message: e.to_string(),
                    }
                })?;
                if let Some(remote_item) = sub.get("remote") {
                    ensure_table(doc, "backends")["remote"] = remote_item.clone();
                }
            }
            Self::LocalModelPath(path) => {
                ensure_subtable(doc, "backends", "local")["model_path"] =
                    toml_edit::value(path.as_str());
            }
            Self::AllowedModels(_)
            | Self::AllowAgentConfigEdit(_)
            | Self::ToolEnabled { .. }
            | Self::PythonToolEnabled { .. }
            | Self::PythonEnableRequests(_)
            | Self::PythonEnableVfs(_) => {
                self.apply_tools_to_toml_doc(doc);
            }
            Self::McpServerEnabled { .. }
            | Self::McpExposeBuiltinToolsAsServer(_)
            | Self::McpServerExposureScope(_)
            | Self::McpServerAuthToken(_)
            | Self::McpServerToolOverride { .. }
            | Self::ImportMcpJson(_) => {
                self.apply_mcp_to_toml_doc(doc, merged_user_cfg)?;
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
            | Self::AgentToolTimeoutSecs(_)
            | Self::AgentTunables { .. } => self.apply_session_or_sampling_to_toml_doc(doc)?,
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
            | Self::NotificationSettings { .. }
            | Self::Keybindings { .. } => {
                self.apply_tiers_or_ui_to_toml_doc(doc, merged_user_cfg)?;
            }
            Self::CodeIntelligence(_)
            | Self::CpuExecution(_)
            | Self::SpeculativeDecoding(_)
            | Self::PlacementAndAdapters(_)
            | Self::MemoryBudget(_)
            | Self::AppendHook(_)
            | Self::ClearHooks
            | Self::StructuredJson(_) => {
                self.apply_advanced_to_toml_doc(doc, merged_user_cfg)?;
            }
            Self::PolicyClassDecision { .. }
            | Self::PolicyToolOverride { .. }
            | Self::PolicyAllowlistFiles(_)
            | Self::PolicyAllowlistDirectories(_)
            | Self::SandboxAllowLan(_)
            | Self::SandboxLimits { .. }
            | Self::ExtSet { .. }
            | Self::ExtRemove(_)
            | Self::HubSettings { .. }
            | Self::StorageRetention { .. }
            | Self::SamplingDefaults { .. }
            | Self::Batch(_)
            | Self::RawTomlOverride(_) => {
                self.apply_policy_or_ext_to_toml_doc(doc, merged_user_cfg)?;
            }
        }
        Ok(())
    }

    fn apply_tools_to_toml_doc(&self, doc: &mut toml_edit::DocumentMut) {
        match self {
            Self::AllowedModels(models) => {
                let mut arr = toml_edit::Array::new();
                for m in models {
                    arr.push(m.as_str());
                }
                ensure_table(doc, "routing")["allowed_models"] = toml_edit::value(arr);
            }
            Self::AllowAgentConfigEdit(allow) => {
                ensure_table(doc, "tools")["allow_agent_config_edit"] = toml_edit::value(*allow);
            }
            Self::ToolEnabled { tool, enabled } => {
                ensure_subtable(doc, "tools", "enabled_tools")[tool.as_str()] =
                    toml_edit::value(*enabled);
            }
            Self::PythonToolEnabled { tool, enabled } => {
                ensure_subtable(doc, "tools", "python_enabled_tools")[tool.as_str()] =
                    toml_edit::value(*enabled);
            }
            Self::PythonEnableRequests(enable) => {
                ensure_table(doc, "tools")["python_enable_requests"] = toml_edit::value(*enable);
            }
            Self::PythonEnableVfs(enable) => {
                ensure_table(doc, "tools")["python_enable_vfs"] = toml_edit::value(*enable);
            }
            _ => {}
        }
    }

    fn apply_mcp_to_toml_doc(
        &self,
        doc: &mut toml_edit::DocumentMut,
        merged_user_cfg: &FlmConfig,
    ) -> Result<(), ConfigError> {
        match self {
            Self::McpServerEnabled { server_id, enabled } => {
                apply_mcp_server_enabled_to_toml(doc, merged_user_cfg, server_id, *enabled)?;
            }
            Self::McpExposeBuiltinToolsAsServer(expose) => {
                let mcp_tab = ensure_table(doc, "mcp");
                mcp_tab["expose_builtin_tools_as_server"] = toml_edit::value(*expose);
                if *expose {
                    let existing_scope = mcp_tab
                        .get("server_exposure_scope")
                        .and_then(toml_edit::Item::as_str);
                    if existing_scope.is_none()
                        || existing_scope == Some(McpServerExposureScope::Disabled.as_str())
                    {
                        mcp_tab["server_exposure_scope"] =
                            toml_edit::value(McpServerExposureScope::LoopbackOnly.as_str());
                    }
                } else {
                    mcp_tab["server_exposure_scope"] =
                        toml_edit::value(McpServerExposureScope::Disabled.as_str());
                }
            }
            Self::McpServerExposureScope(scope) => {
                ensure_table(doc, "mcp")["server_exposure_scope"] =
                    toml_edit::value(scope.as_str());
                ensure_table(doc, "mcp")["expose_builtin_tools_as_server"] =
                    toml_edit::value(*scope != McpServerExposureScope::Disabled);
            }
            Self::McpServerAuthToken(Some(token)) if !token.trim().is_empty() => {
                ensure_table(doc, "mcp")["server_auth_token"] = toml_edit::value(token.trim());
            }
            Self::McpServerAuthToken(_) => {
                if let Some(tab) = doc.get_mut("mcp").and_then(toml_edit::Item::as_table_mut)
                    && tab.remove("server_auth_token").is_some()
                {
                    tracing::debug!("cleared server_auth_token in mcp table");
                }
            }
            Self::McpServerToolOverride {
                server_id,
                tool,
                enabled,
            } => {
                apply_mcp_server_tool_override_to_toml(doc, server_id, tool, *enabled);
            }
            Self::ImportMcpJson(_) => {
                let mcp_doc = toml_edit::ser::to_document(&merged_user_cfg.mcp).map_err(|e| {
                    ConfigError::TomlSerialize {
                        message: e.to_string(),
                    }
                })?;
                if let Some(servers_item) = mcp_doc.get("servers") {
                    ensure_table(doc, "mcp")["servers"] = servers_item.clone();
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn apply_session_or_sampling_to_toml_doc(
        &self,
        doc: &mut toml_edit::DocumentMut,
    ) -> Result<(), ConfigError> {
        match self {
            Self::Autoresume(policy) => {
                ensure_table(doc, "session")["autoresume"] = toml_edit::value(policy.as_str());
            }
            Self::SessionCompressAfterDays(days) => {
                ensure_table(doc, "session")["compress_after_days"] =
                    toml_edit::value(i64::from(*days));
            }
            Self::SessionCompressionMode(mode) => {
                ensure_table(doc, "session")["compression_mode"] = toml_edit::value(mode.as_str());
            }
            Self::SessionRetentionDays(days) => {
                ensure_table(doc, "session")["retention_days"] = toml_edit::value(i64::from(*days));
            }
            Self::SessionMaxRetainedConversations(max_conv) => {
                ensure_table(doc, "session")["max_retained_conversations"] =
                    toml_edit::value(i64::from(*max_conv));
            }
            Self::SessionArtifactCleanupPolicy(policy) => {
                ensure_table(doc, "session")["artifact_cleanup_policy"] =
                    toml_edit::value(policy.as_str());
            }
            Self::SessionArtifactRetentionDays(days) => {
                ensure_table(doc, "session")["artifact_retention_days"] =
                    toml_edit::value(i64::from(*days));
            }
            Self::SessionMaxArtifactVersions(max_ver) => {
                ensure_table(doc, "session")["max_artifact_versions"] =
                    toml_edit::value(i64::from(*max_ver));
            }
            Self::SessionPruneUnreferencedAttachments(prune) => {
                ensure_table(doc, "session")["prune_unreferenced_attachments"] =
                    toml_edit::value(*prune);
            }
            Self::SessionPreserveBookmarkedConversations(preserve) => {
                ensure_table(doc, "session")["preserve_bookmarked_conversations"] =
                    toml_edit::value(*preserve);
            }
            Self::SessionMaintenanceBatchSize(batch_size) => {
                ensure_table(doc, "session")["maintenance_batch_size"] =
                    toml_edit::value(to_toml_i64("session.maintenance_batch_size", *batch_size)?);
            }
            Self::LocalMaxContext(max_context) => {
                ensure_subtable(doc, "backends", "local")["max_context"] =
                    toml_edit::value(to_toml_i64("backends.local.max_context", *max_context)?);
            }
            Self::SamplingTemperature(temperature) => {
                ensure_table(doc, "sampling")["temperature"] = toml_edit::value(*temperature);
            }
            Self::SamplingTopP(top_p) => {
                ensure_table(doc, "sampling")["top_p"] = toml_edit::value(*top_p);
            }
            Self::SamplingMaxOutputTokens(max_output_tokens) => {
                ensure_table(doc, "sampling")["max_output_tokens"] =
                    toml_edit::value(i64::from(*max_output_tokens));
            }
            Self::SamplingSeed(Some(seed)) => {
                ensure_table(doc, "sampling")["seed"] =
                    toml_edit::value(to_toml_i64("sampling.seed", *seed)?);
            }
            Self::SamplingSeed(None) => {
                if let Some(tab) = doc
                    .get_mut("sampling")
                    .and_then(toml_edit::Item::as_table_mut)
                    && tab.remove("seed").is_some()
                {
                    tracing::debug!("cleared sampling.seed");
                }
            }
            Self::BackgroundServiceRamLimitMb(limit_mb) => {
                ensure_table(doc, "execution")["background_service_ram_limit_mb"] =
                    toml_edit::value(i64::from(*limit_mb));
            }
            Self::BackgroundPythonHeapLimitMb(limit_mb) => {
                ensure_table(doc, "execution")["background_python_heap_limit_mb"] =
                    toml_edit::value(i64::from(*limit_mb));
            }
            Self::ShellCommandPatterns(_)
            | Self::ShellUseInternalShell(_)
            | Self::ShellFullShell(_)
            | Self::ShellEnabledOnMobile(_)
            | Self::ShellTermuxBridgeEnabled(_)
            | Self::ShellDefaultEngine(_)
            | Self::AgentToolTimeoutSecs(_)
            | Self::AgentTunables { .. } => {
                self.apply_policy_or_sandbox_to_toml_doc(doc)?;
            }
            _ => {}
        }
        Ok(())
    }

    fn apply_policy_or_sandbox_to_toml_doc(
        &self,
        doc: &mut toml_edit::DocumentMut,
    ) -> Result<(), ConfigError> {
        match self {
            Self::ShellCommandPatterns(patterns) => {
                apply_shell_command_patterns_to_toml(doc, patterns);
            }
            Self::ShellUseInternalShell(use_internal) => {
                ensure_table(doc, "shell")["use_internal_shell"] = toml_edit::value(*use_internal);
            }
            Self::ShellFullShell(full) => {
                ensure_table(doc, "shell")["full_shell"] = toml_edit::value(*full);
            }
            Self::ShellEnabledOnMobile(enabled) => {
                ensure_table(doc, "shell")["enabled_on_mobile"] = toml_edit::value(*enabled);
            }
            Self::ShellTermuxBridgeEnabled(enabled) => {
                ensure_table(doc, "shell")["termux_bridge_enabled"] = toml_edit::value(*enabled);
            }
            Self::ShellDefaultEngine(engine) => {
                let trimmed = engine.trim();
                let shell_tab = ensure_table(doc, "shell");
                if trimmed.is_empty() {
                    if remove_table_key(shell_tab, "default_engine") {
                        tracing::debug!("cleared shell.default_engine from toml");
                    }
                } else {
                    shell_tab["default_engine"] = toml_edit::value(trimmed);
                }
            }
            Self::AgentToolTimeoutSecs(secs) => {
                ensure_table(doc, "agent")["tool_timeout_secs"] =
                    toml_edit::value(to_toml_i64("agent.tool_timeout_secs", *secs)?);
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
                let agent_tab = ensure_table(doc, "agent");
                agent_tab["max_turn_steps"] =
                    toml_edit::value(to_toml_i64("agent.max_turn_steps", *max_turn_steps)?);
                agent_tab["tool_timeout_secs"] =
                    toml_edit::value(to_toml_i64("agent.tool_timeout_secs", *tool_timeout_secs)?);
                agent_tab["async_upgrade_threshold_ms"] = toml_edit::value(to_toml_i64(
                    "agent.async_upgrade_threshold_ms",
                    *async_upgrade_threshold_ms,
                )?);
            }
            _ => {}
        }
        Ok(())
    }

    fn apply_policy_or_ext_to_toml_doc(
        &self,
        doc: &mut toml_edit::DocumentMut,
        merged_user_cfg: &FlmConfig,
    ) -> Result<(), ConfigError> {
        match self {
            Self::PolicyClassDecision {
                class_name,
                decision,
            } => {
                let key = canonical_policy_class_key(class_name)?;
                ensure_table(doc, "policy")[key] = toml_edit::value(decision.as_str());
            }
            Self::PolicyToolOverride { tool, decision } => {
                let clean = canonical_policy_tool_key(tool);
                let overrides_tab = ensure_subtable(doc, "policy", "tool_overrides");
                if clean != tool.trim() && remove_table_key(overrides_tab, tool.trim()) {
                    tracing::debug!(tool = %tool.trim(), "removed non-canonical tool override key");
                }
                for alias in legacy_policy_tool_aliases(&clean) {
                    if remove_table_key(overrides_tab, alias) {
                        tracing::debug!(alias = %alias, "removed legacy tool override alias");
                    }
                }
                overrides_tab[&clean] = toml_edit::value(decision.as_str());
            }
            Self::PolicyAllowlistFiles(files) => {
                set_trimmed_allowlist(doc, "files", files);
            }
            Self::PolicyAllowlistDirectories(directories) => {
                set_trimmed_allowlist(doc, "directories", directories);
            }
            Self::SandboxAllowLan(allow_lan) => {
                ensure_table(doc, "network")["allow_lan_access"] = toml_edit::value(*allow_lan);
            }
            Self::SandboxLimits {
                max_tool_memory_mb,
                max_python_suspensions,
                max_traversal_entries,
            } => {
                let policy_tab = ensure_table(doc, "policy");
                policy_tab["max_tool_memory_mb"] = toml_edit::value(to_toml_i64(
                    "policy.max_tool_memory_mb",
                    *max_tool_memory_mb,
                )?);
                policy_tab["max_python_suspensions"] = toml_edit::value(to_toml_i64(
                    "policy.max_python_suspensions",
                    *max_python_suspensions,
                )?);
                policy_tab["max_traversal_entries"] = toml_edit::value(to_toml_i64(
                    "policy.max_traversal_entries",
                    *max_traversal_entries,
                )?);
            }
            Self::ExtSet { key, value } => {
                ensure_table(doc, "ext")[key.as_str()] = toml_value_to_edit_item(value);
            }
            Self::ExtRemove(key) => {
                if let Some(tab) = doc.get_mut("ext").and_then(toml_edit::Item::as_table_mut)
                    && tab.remove(key.as_str()).is_some()
                {
                    tracing::debug!(key = %key.as_str(), "removed ext key from toml");
                }
            }
            Self::HubSettings { .. }
            | Self::StorageRetention { .. }
            | Self::SamplingDefaults { .. } => {
                self.apply_phase_f_to_toml_doc(doc)?;
            }
            Self::Batch(patches) => {
                for patch in patches {
                    patch.apply_to_toml_doc(doc, merged_user_cfg)?;
                }
            }
            Self::RawTomlOverride(raw) => {
                let parsed_cfg = FlmConfig::from_toml(raw)?;
                parsed_cfg.model_tiers.validate_no_raw_secret_literals()?;
                let mut parsed_doc = raw.parse::<toml_edit::DocumentMut>().map_err(|err| {
                    ConfigError::TomlParse {
                        file: None,
                        message: err.to_string(),
                    }
                })?;
                scrub_remote_models_api_key_in_doc(&mut parsed_doc)?;
                *doc = parsed_doc;
            }
            _ => {}
        }
        Ok(())
    }

    fn apply_tiers_or_ui_to_toml_doc(
        &self,
        doc: &mut toml_edit::DocumentMut,
        merged_user_cfg: &FlmConfig,
    ) -> Result<(), ConfigError> {
        match self {
            Self::ModelTierSlotActive { slot, model_id } => {
                let clean = validate_model_tier_active_id(*slot, model_id)?;
                super::remote_catalogue::apply_exclusive_active_tier_slot_to_toml(
                    doc, *slot, clean,
                );
            }
            Self::UpsertRemoteCatalogueModel {
                entry,
                assign_active_tier,
            } => {
                super::remote_catalogue::apply_upsert_remote_catalogue_model_to_toml(
                    doc,
                    entry,
                    *assign_active_tier,
                )?;
            }
            Self::RemoveRemoteCatalogueModel { id } => {
                super::remote_catalogue::apply_remove_remote_catalogue_model_to_toml(doc, id)?;
            }
            Self::SetOsSystemCatalogueModelEnabled { id, enabled } => {
                super::remote_catalogue::apply_set_os_system_catalogue_model_enabled_to_toml(
                    doc, id, *enabled,
                )?;
            }
            Self::SetModelSizeTierTag { model_id, tier } => {
                super::remote_catalogue::apply_set_model_size_tier_tag_to_toml(
                    doc,
                    merged_user_cfg,
                    model_id,
                    *tier,
                )?;
            }
            Self::SubagentRoleTier { role, slot } => {
                let clean_role = validate_subagent_role(role)?;
                let subtable = ensure_subtable(doc, "model_tiers", "subagent_role_tiers");
                if let Some(t) = subtable.as_table_mut() {
                    let stale_keys: Vec<String> = t
                        .iter()
                        .filter(|&(k, _)| !super::validation::CANONICAL_SUBAGENT_ROLES.contains(&k))
                        .map(|(k, _)| k.to_owned())
                        .collect();
                    for stale in stale_keys {
                        t.remove(&stale);
                    }
                }
                subtable[&clean_role] = toml_edit::value(slot.as_str());
            }
            Self::OrchestratorSubagentMode(mode) => {
                let tiers_tab = ensure_table(doc, "model_tiers");
                tiers_tab["orchestrator_subagent_mode"] = toml_edit::value(mode.as_str());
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
                let sched_tab = ensure_table(doc, "scheduling");
                sched_tab["quantum_tokens"] =
                    toml_edit::value(to_toml_i64("scheduling.quantum_tokens", *quantum_tokens)?);
                sched_tab["interactive_weight"] = toml_edit::value(i64::from(*interactive_weight));
                sched_tab["background_weight"] = toml_edit::value(i64::from(*background_weight));
                sched_tab["bulk_weight"] = toml_edit::value(i64::from(*bulk_weight));
                if let Some(max_runs) = max_concurrent_runs {
                    sched_tab["max_concurrent_runs"] =
                        toml_edit::value(to_toml_i64("scheduling.max_concurrent_runs", *max_runs)?);
                } else if remove_table_key(sched_tab, "max_concurrent_runs") {
                    tracing::debug!("cleared scheduling.max_concurrent_runs from toml");
                }
            }
            Self::WgpuShaderBounds(policy) => {
                let engine_tab = ensure_table(doc, "engine");
                engine_tab["wgpu_shader_bounds"] = toml_edit::value(policy.as_str());
            }
            Self::EngineMoe(moe) => {
                apply_engine_moe_to_toml(doc, moe)?;
            }
            Self::NotificationSettings {
                system_notifications,
                sound,
                attention_banner,
            } => {
                let notify_any = *system_notifications || *attention_banner;
                let notif_tab = ensure_table(doc, "notifications");
                notif_tab["os_notifications_on_decision"] = toml_edit::value(*system_notifications);
                notif_tab["os_notifications_on_completion"] =
                    toml_edit::value(*system_notifications);
                notif_tab["notify_on_decision_required"] = toml_edit::value(notify_any);
                notif_tab["notify_on_background_turn_complete"] = toml_edit::value(notify_any);
                notif_tab["cli_terminal_bell_on_decision"] = toml_edit::value(*sound);
                notif_tab["in_app_decision_banners"] = toml_edit::value(*attention_banner);
                notif_tab["in_app_completion_banners"] = toml_edit::value(*attention_banner);
            }
            Self::Keybindings {
                vim_mode,
                leader_key,
            } => {
                let clean_leader = validate_keybindings_leader_key(leader_key)?;
                let kb_tab = ensure_table(doc, "keybindings");
                kb_tab["vim_mode"] = toml_edit::value(*vim_mode);
                kb_tab["leader_key"] = toml_edit::value(clean_leader);
            }
            _ => {}
        }
        Ok(())
    }

    fn apply_phase_f_to_toml_doc(
        &self,
        doc: &mut toml_edit::DocumentMut,
    ) -> Result<(), ConfigError> {
        match self {
            Self::HubSettings {
                endpoint,
                max_parallel_files,
                token,
            } => {
                validate_hub_settings(endpoint.as_deref(), *max_parallel_files, token.as_deref())?;
                let hub_tab = ensure_table(doc, "hub");
                if let Some(ep) = endpoint.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    hub_tab["endpoint"] = toml_edit::value(ep);
                } else if remove_table_key(hub_tab, "endpoint") {
                    tracing::debug!("cleared hub.endpoint from toml");
                }
                if let Some(n) = max_parallel_files {
                    hub_tab["max_parallel_files"] =
                        toml_edit::value(to_toml_i64("hub.max_parallel_files", *n)?);
                }
                if let Some(tok) = token {
                    if let Some(secret_ref) = parse_hub_token_ref(tok)? {
                        hub_tab["token_ref"] = toml_edit::value(secret_ref.to_string());
                    } else if remove_table_key(hub_tab, "token_ref") {
                        tracing::debug!("cleared hub.token_ref from toml");
                    }
                }
            }
            Self::StorageRetention {
                retention_days,
                snapshot_interval_turns,
            } => {
                validate_storage_retention(*retention_days, *snapshot_interval_turns)?;
                let storage_tab = ensure_table(doc, "storage");
                if let Some(days) = retention_days {
                    storage_tab["retention_days"] = toml_edit::value(i64::from(*days));
                } else if remove_table_key(storage_tab, "retention_days") {
                    tracing::debug!("cleared storage.retention_days from toml");
                }
                if let Some(turns) = snapshot_interval_turns {
                    storage_tab["snapshot_interval_turns"] =
                        toml_edit::value(to_toml_i64("storage.snapshot_interval_turns", *turns)?);
                } else if remove_table_key(storage_tab, "snapshot_interval_turns") {
                    tracing::debug!("cleared storage.snapshot_interval_turns from toml");
                }
                if let Some(days) = retention_days {
                    ensure_table(doc, "session")["retention_days"] =
                        toml_edit::value(i64::from(*days));
                }
            }
            Self::SamplingDefaults {
                temperature,
                top_p,
                top_k,
                max_tokens,
            } => {
                validate_sampling_defaults(*temperature, *top_p, *top_k, *max_tokens)?;
                let sampling_tab = ensure_table(doc, "sampling");
                if let Some(t) = temperature {
                    sampling_tab["temperature"] =
                        toml_edit::value(f32_to_toml_f64("sampling.temperature", *t)?);
                }
                if let Some(p) = top_p {
                    sampling_tab["top_p"] =
                        toml_edit::value(f32_to_toml_f64("sampling.top_p", *p)?);
                }
                if let Some(k) = top_k {
                    sampling_tab["top_k"] = toml_edit::value(to_toml_i64("sampling.top_k", *k)?);
                }
                if let Some(m) = max_tokens {
                    sampling_tab["max_output_tokens"] =
                        toml_edit::value(to_toml_i64("sampling.max_output_tokens", *m)?);
                }
            }
            _ => {}
        }
        Ok(())
    }
}

fn f32_to_toml_f64(key: &'static str, val: f32) -> Result<f64, ConfigError> {
    val.to_string()
        .parse::<f64>()
        .map_err(|err| ConfigError::InvalidValue {
            key: key.to_owned(),
            value: val.to_string(),
            expected: err.to_string(),
        })
}

fn apply_engine_moe_to_toml(
    doc: &mut toml_edit::DocumentMut,
    moe: &EngineMoeConfig,
) -> Result<(), ConfigError> {
    validate_engine_moe(moe)?;
    let moe_tab = ensure_subtable(doc, "engine", "moe");
    moe_tab["min_k"] = toml_edit::value(to_toml_i64("engine.moe.min_k", moe.min_k)?);
    moe_tab["max_k"] = toml_edit::value(to_toml_i64("engine.moe.max_k", moe.max_k)?);
    if let Some(p) = moe.top_p_experts {
        moe_tab["top_p_experts"] =
            toml_edit::value(f32_to_toml_f64("engine.moe.top_p_experts", p)?);
    } else if remove_table_key(moe_tab, "top_p_experts") {
        tracing::debug!("cleared engine.moe.top_p_experts from toml");
    }
    moe_tab["locality_bias_delta"] = toml_edit::value(f32_to_toml_f64(
        "engine.moe.locality_bias_delta",
        moe.locality_bias_delta,
    )?);
    moe_tab["max_cold_experts_per_layer"] = toml_edit::value(to_toml_i64(
        "engine.moe.max_cold_experts_per_layer",
        moe.max_cold_experts_per_layer,
    )?);
    moe_tab["singleton_miss_weight_floor"] = toml_edit::value(f32_to_toml_f64(
        "engine.moe.singleton_miss_weight_floor",
        moe.singleton_miss_weight_floor,
    )?);
    Ok(())
}

pub(super) fn to_toml_i64<T>(key: &'static str, val: T) -> Result<i64, ConfigError>
where
    T: core::fmt::Display + Copy,
    i64: TryFrom<T>,
    <i64 as TryFrom<T>>::Error: core::fmt::Display,
{
    i64::try_from(val).map_err(|err| ConfigError::InvalidValue {
        key: key.to_owned(),
        value: val.to_string(),
        expected: format!("integer <= {} ({err})", i64::MAX),
    })
}

fn apply_mcp_server_enabled_to_toml(
    doc: &mut toml_edit::DocumentMut,
    merged_user_cfg: &FlmConfig,
    server_id: &str,
    enabled: bool,
) -> Result<(), ConfigError> {
    let mcp_tab = ensure_subtable(doc, "mcp", "servers");
    if !mcp_tab
        .as_table()
        .is_some_and(|t| t.contains_key(server_id))
        && let Some(srv) = merged_user_cfg.mcp.servers.get(server_id)
    {
        let srv_doc = toml_edit::ser::to_document(srv).map_err(|e| ConfigError::TomlSerialize {
            message: e.to_string(),
        })?;
        mcp_tab[server_id] = toml_edit::Item::Table(srv_doc.as_table().clone());
    }
    if let Some(srv_tab) = mcp_tab
        .get_mut(server_id)
        .and_then(toml_edit::Item::as_table_like_mut)
    {
        srv_tab.insert("enabled", toml_edit::value(enabled));
    }
    Ok(())
}

fn apply_mcp_server_tool_override_to_toml(
    doc: &mut toml_edit::DocumentMut,
    server_id: &str,
    tool: &str,
    enabled: bool,
) {
    let mcp_tab = ensure_subtable(doc, "mcp", "servers");
    if let Some(srv_tab) = mcp_tab
        .get_mut(server_id)
        .and_then(toml_edit::Item::as_table_like_mut)
    {
        if !srv_tab.contains_key("tool_overrides") {
            srv_tab.insert(
                "tool_overrides",
                toml_edit::Item::Table(toml_edit::Table::new()),
            );
        }
        if let Some(overrides) = srv_tab
            .get_mut("tool_overrides")
            .and_then(toml_edit::Item::as_table_like_mut)
        {
            overrides.insert(tool, toml_edit::value(enabled));
        }
    }
}

fn set_trimmed_allowlist(doc: &mut toml_edit::DocumentMut, key: &str, values: &[String]) {
    let mut arr = toml_edit::Array::new();
    for v in values.iter().map(|s| s.trim()).filter(|s| !s.is_empty()) {
        arr.push(v);
    }
    ensure_subtable(doc, "filesystem", "allowlist")[key] = toml_edit::value(arr);
}

fn apply_shell_command_patterns_to_toml(doc: &mut toml_edit::DocumentMut, patterns: &[String]) {
    let mut arr = toml_edit::Array::new();
    for pat in patterns.iter().map(|s| s.trim()).filter(|s| !s.is_empty()) {
        if !arr.iter().any(|v| v.as_str() == Some(pat)) {
            arr.push(pat);
        }
    }
    ensure_table(doc, "shell")["command_patterns"] = toml_edit::value(arr);
}

/// Removes top-level entries from legacy full `FlmConfig::to_toml` dumps that match `FlmConfig::default`.
fn prune_legacy_full_dump_defaults(doc: &mut toml_edit::DocumentMut) {
    if !doc.contains_key("hooks") || !doc.contains_key("policy") || !doc.contains_key("server") {
        return;
    }
    let Ok(default_toml) = FlmConfig::default().to_toml() else {
        return;
    };
    let Ok(default_table) = toml::from_str::<toml::Table>(&default_toml) else {
        return;
    };
    let Ok(doc_table) = toml::from_str::<toml::Table>(&doc.to_string()) else {
        return;
    };
    let keys_to_remove: Vec<String> = doc
        .iter()
        .filter_map(|(k, _)| {
            if k == "schema_version" || k == "ext" {
                return None;
            }
            let def_val = default_table.get(k)?;
            let cur_val = doc_table.get(k)?;
            if cur_val == def_val {
                Some(k.to_owned())
            } else {
                None
            }
        })
        .collect();
    for k in keys_to_remove {
        if doc.remove(&k).is_some() {
            tracing::trace!(key = %k, "pruned legacy default from toml");
        }
    }
}

pub(super) fn remove_table_key(item: &mut toml_edit::Item, key: &str) -> bool {
    item.as_table_like_mut()
        .is_some_and(|t| t.remove(key).is_some())
}

pub(super) fn ensure_table<'a>(
    doc: &'a mut toml_edit::DocumentMut,
    section: &str,
) -> &'a mut toml_edit::Item {
    match doc.as_table().get(section) {
        Some(toml_edit::Item::Table(_)) => {}
        Some(toml_edit::Item::Value(toml_edit::Value::InlineTable(it))) => {
            let tbl = it.clone().into_table();
            doc[section] = toml_edit::Item::Table(tbl);
        }
        _ => {
            doc[section] = toml_edit::Item::Table(toml_edit::Table::new());
        }
    }
    &mut doc[section]
}

pub(super) fn table_has_comments(tbl: &toml_edit::Table) -> bool {
    let prefix_has_hash = tbl
        .decor()
        .prefix()
        .and_then(toml_edit::RawString::as_str)
        .is_some_and(|s| s.contains('#'));
    let suffix_has_hash = tbl
        .decor()
        .suffix()
        .and_then(toml_edit::RawString::as_str)
        .is_some_and(|s| s.contains('#'));
    prefix_has_hash || suffix_has_hash
}

pub(super) fn ensure_subtable<'a>(
    doc: &'a mut toml_edit::DocumentMut,
    section: &str,
    sub: &str,
) -> &'a mut toml_edit::Item {
    let parent = ensure_table(doc, section);
    match parent.get(sub) {
        Some(toml_edit::Item::Table(_)) => {}
        Some(toml_edit::Item::Value(toml_edit::Value::InlineTable(it))) => {
            let tbl = it.clone().into_table();
            parent[sub] = toml_edit::Item::Table(tbl);
        }
        _ => {
            parent[sub] = toml_edit::Item::Table(toml_edit::Table::new());
        }
    }
    &mut parent[sub]
}

fn toml_value_to_edit_item(val: &toml::Value) -> toml_edit::Item {
    match val {
        toml::Value::String(s) => toml_edit::value(s.as_str()),
        toml::Value::Integer(i) => toml_edit::value(*i),
        toml::Value::Float(f) => toml_edit::value(*f),
        toml::Value::Boolean(b) => toml_edit::value(*b),
        toml::Value::Datetime(dt) => toml_edit::value(dt.to_string()),
        toml::Value::Array(items) => {
            let mut arr = toml_edit::Array::new();
            for item in items {
                match toml_value_to_edit_item(item).into_value() {
                    Ok(v) => arr.push_formatted(v),
                    Err(non_value_item) => {
                        tracing::debug!(
                            ?non_value_item,
                            "skipping non-value item in TOML array conversion"
                        );
                    }
                }
            }
            toml_edit::value(arr)
        }
        toml::Value::Table(map) => {
            let mut tbl = toml_edit::Table::new();
            for (k, v) in map {
                tbl.insert(k, toml_value_to_edit_item(v));
            }
            toml_edit::Item::Table(tbl)
        }
    }
}

fn scrub_remote_models_api_key_in_doc(doc: &mut toml_edit::DocumentMut) -> Result<(), ConfigError> {
    let Some(tiers_like) = doc
        .get_mut("model_tiers")
        .and_then(toml_edit::Item::as_table_like_mut)
    else {
        return Ok(());
    };
    match tiers_like.get_mut("remote_models") {
        Some(toml_edit::Item::ArrayOfTables(aot)) => {
            for (idx, tbl) in aot.iter_mut().enumerate() {
                if let Some(removed_key) = tbl.remove("api_key")
                    && let Some(raw_str) = removed_key.as_str().map(str::trim)
                    && !raw_str.is_empty()
                {
                    let parsed_ref = raw_str
                        .parse::<crate::model_tiers::RemoteApiKeyRef>()
                        .map_err(|err| match err {
                            ConfigError::RawSecretLiteralForbidden { .. } => {
                                ConfigError::RawSecretLiteralForbidden {
                                    key: format!("model_tiers.remote_models[{idx}].api_key"),
                                }
                            }
                            other => other,
                        })?;
                    if !tbl.contains_key("api_key_ref") {
                        tbl.insert("api_key_ref", toml_edit::value(parsed_ref.to_string()));
                    }
                }
            }
        }
        Some(toml_edit::Item::Value(toml_edit::Value::Array(arr))) => {
            for (idx, val) in arr.iter_mut().enumerate() {
                if let Some(inline) = val.as_inline_table_mut()
                    && let Some(removed_val) = inline.remove("api_key")
                    && let Some(raw_str) = removed_val.as_str().map(str::trim)
                    && !raw_str.is_empty()
                {
                    let parsed_ref = raw_str
                        .parse::<crate::model_tiers::RemoteApiKeyRef>()
                        .map_err(|err| match err {
                            ConfigError::RawSecretLiteralForbidden { .. } => {
                                ConfigError::RawSecretLiteralForbidden {
                                    key: format!("model_tiers.remote_models[{idx}].api_key"),
                                }
                            }
                            other => other,
                        })?;
                    if !inline.contains_key("api_key_ref") {
                        inline.insert(
                            "api_key_ref",
                            toml_edit::Value::from(parsed_ref.to_string()),
                        );
                    }
                }
            }
        }
        _ => {}
    }
    Ok(())
}
