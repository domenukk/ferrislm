#![forbid(unsafe_code)]
//! Canonical dot-path key-value parsing ([`ConfigPatch::from_key_value`]) and retrieval ([`FlmConfig::get_key_value`]).

use std::collections::BTreeSet;

use serde::Deserialize;

use crate::{
    error::ConfigError,
    ext::{ExtKeyName, MAX_EXT_VALUE_BYTES},
    mcp::MCP_SERVERS_JSON_KEY,
    model_tiers::RemoteModelEntryConfig,
    patch::{
        ConfigPatch,
        validation::{
            parse_model_tier_slot, parse_orchestrator_subagent_mode, validate_model_tier_active_id,
            validate_subagent_role,
        },
    },
    schema::{
        ENGINE_WGPU_SHADER_BOUNDS_KEY, FlmConfig, SessionExecutionMode, WgpuShaderBoundsConfig,
    },
    session::{ArtifactCleanupPolicy, AutoresumePolicy, TrajectoryCompressionMode},
    tiers::{
        CloudProviderPreset, MODEL_TIERS_ORCHESTRATOR_SUBAGENT_MODE_KEY, ModelTierSlot,
        ModelUseCaseTag, ORCHESTRATOR_MODE_AUTO_STR, ORCHESTRATOR_MODE_DISABLED_STR,
        ORCHESTRATOR_MODE_FORCE_SHARED_PREFILL_STR, ORCHESTRATOR_MODE_PREFER_SMALL_SUBAGENTS_STR,
    },
    voice::TtsResponseMode,
};

const MODEL_TIERS_NAMESPACE: &str = "model_tiers";
const MODEL_TIERS_DOT_PREFIX: &str = "model_tiers.";
const MODEL_TIERS_UPSERT_REMOTE_MODEL_KEY: &str = "model_tiers.upsert_remote_model";
const MODEL_TIERS_ACTIVE_PREFIX: &str = "model_tiers.active.";
const MODEL_TIERS_SUBAGENT_ROLE_PREFIX: &str = "model_tiers.subagent_role_tiers.";
const CLOUD_MODEL_ID_PREFIX: &str = "cloud:";

impl FlmConfig {
    /// Retrieves the current value of a dot-separated configuration key as a [`serde_json::Value`].
    ///
    /// # Errors
    /// Returns [`ConfigError`] if serialization fails.
    pub fn get_key_value(&self, key: &str) -> Result<Option<serde_json::Value>, ConfigError> {
        let key_trimmed = key.trim();
        if key_trimmed.is_empty() {
            return Ok(None);
        }
        if key_trimmed == ENGINE_WGPU_SHADER_BOUNDS_KEY {
            return Ok(Some(serde_json::Value::String(
                self.engine.wgpu_shader_bounds.as_str().to_owned(),
            )));
        }
        if key_trimmed == MODEL_TIERS_ORCHESTRATOR_SUBAGENT_MODE_KEY {
            return Ok(Some(serde_json::Value::String(
                self.model_tiers
                    .orchestrator_subagent_mode
                    .as_str()
                    .to_owned(),
            )));
        }
        let ext_lookup_key = key_trimmed.strip_prefix("ext.").unwrap_or(key_trimmed);
        match ExtKeyName::parse(ext_lookup_key) {
            Ok(ext_key) => {
                if let Some(toml_val) = self.ext.get_raw(&ext_key) {
                    let json_val = serde_json::to_value(toml_val).map_err(|err| {
                        ConfigError::InvalidValue {
                            key: key_trimmed.to_owned(),
                            value: toml_val.to_string(),
                            expected: format!("JSON-serializable value ({err})"),
                        }
                    })?;
                    return Ok(Some(json_val));
                }
            }
            Err(parse_err) => {
                tracing::debug!(
                    error = %parse_err,
                    ext_lookup_key,
                    "Config key is not a valid ExtKeyName; falling back to structured JSON lookup"
                );
            }
        }
        let full_json = serde_json::to_value(self).map_err(|err| ConfigError::TomlSerialize {
            message: err.to_string(),
        })?;
        let mut current = &full_json;
        for segment in key_trimmed.split('.') {
            if let Some(next) = current.get(segment) {
                current = next;
            } else {
                return Ok(None);
            }
        }
        Ok(Some(current.clone()))
    }
}

impl ConfigPatch {
    /// Converts a dot-separated configuration key and JSON value into a [`ConfigPatch`].
    ///
    /// # Errors
    /// Returns [`ConfigError`] if the key is unsupported or the value has an invalid type.
    pub fn from_key_value(key: &str, value_in: serde_json::Value) -> Result<Self, ConfigError> {
        let value = &value_in;
        let key = key.trim();
        for parser in [
            parse_sampling_or_shell_patch,
            parse_execution_or_routing_patch,
            parse_tools_patch,
            parse_mcp_patch,
            parse_session_patch,
            parse_model_tiers_patch,
        ] {
            if let Some(patch) = parser(key, value)? {
                return Ok(patch);
            }
        }

        let ext_key_str = key.strip_prefix("ext.").unwrap_or(key);
        let result = match ExtKeyName::parse(ext_key_str) {
            Ok(ext_key) => {
                if value.is_null() {
                    Ok(Self::ExtRemove(ext_key))
                } else {
                    let toml_val = json_to_toml_value(value)
                        .map_err(|reason| invalid_val(key, value, &reason))?;
                    Ok(Self::ExtSet {
                        key: ext_key,
                        value: toml_val,
                    })
                }
            }
            Err(err) => Err(ConfigError::InvalidValue {
                key: key.to_owned(),
                value: value.to_string(),
                expected: format!("supported config key or valid [ext] key ({err})"),
            }),
        };
        drop(value_in);
        result
    }
}

fn invalid_val(key: &str, val: &serde_json::Value, expected: &str) -> ConfigError {
    ConfigError::InvalidValue {
        key: key.to_owned(),
        value: val.to_string(),
        expected: expected.to_owned(),
    }
}

fn parse_sampling_or_shell_patch(
    key: &str,
    value: &serde_json::Value,
) -> Result<Option<ConfigPatch>, ConfigError> {
    if key == "sampling.temperature" {
        let temp = value
            .as_f64()
            .ok_or_else(|| invalid_val(key, value, "floating point number"))?;
        return Ok(Some(ConfigPatch::SamplingTemperature(temp)));
    }
    if key == "sampling.top_p" {
        let top_p = value
            .as_f64()
            .ok_or_else(|| invalid_val(key, value, "floating point number"))?;
        return Ok(Some(ConfigPatch::SamplingTopP(top_p)));
    }
    if key == "sampling.max_output_tokens" {
        let tokens = value
            .as_u64()
            .ok_or_else(|| invalid_val(key, value, "unsigned integer"))?;
        let tokens_u32 =
            u32::try_from(tokens).map_err(|_err| invalid_val(key, value, "u32 integer"))?;
        return Ok(Some(ConfigPatch::SamplingMaxOutputTokens(tokens_u32)));
    }
    if key == "sampling.seed" {
        if value.is_null() {
            return Ok(Some(ConfigPatch::SamplingSeed(None)));
        }
        let seed = value
            .as_u64()
            .ok_or_else(|| invalid_val(key, value, "unsigned integer or null"))?;
        return Ok(Some(ConfigPatch::SamplingSeed(Some(seed))));
    }
    if key == "shell.use_internal_shell" {
        let b = value
            .as_bool()
            .ok_or_else(|| invalid_val(key, value, "boolean (true or false)"))?;
        return Ok(Some(ConfigPatch::ShellUseInternalShell(b)));
    }
    if key == "shell.full_shell" {
        let b = value
            .as_bool()
            .ok_or_else(|| invalid_val(key, value, "boolean (true or false)"))?;
        return Ok(Some(ConfigPatch::ShellFullShell(b)));
    }
    if key == "shell.enabled_on_mobile" {
        let b = value
            .as_bool()
            .ok_or_else(|| invalid_val(key, value, "boolean (true or false)"))?;
        return Ok(Some(ConfigPatch::ShellEnabledOnMobile(b)));
    }
    if key == "shell.termux_bridge_enabled" {
        let b = value
            .as_bool()
            .ok_or_else(|| invalid_val(key, value, "boolean (true or false)"))?;
        return Ok(Some(ConfigPatch::ShellTermuxBridgeEnabled(b)));
    }
    if key == "shell.default_engine" {
        let engine = value
            .as_str()
            .ok_or_else(|| invalid_val(key, value, "string engine identifier"))?;
        return Ok(Some(ConfigPatch::ShellDefaultEngine(engine.to_owned())));
    }
    if key == "agent.tool_timeout_secs" {
        let secs = value
            .as_u64()
            .ok_or_else(|| invalid_val(key, value, "unsigned integer seconds"))?;
        return Ok(Some(ConfigPatch::AgentToolTimeoutSecs(secs)));
    }
    if key == "voice.tts_response_mode" {
        let mode: TtsResponseMode = serde_json::from_value(value.clone())
            .map_err(|err| invalid_val(key, value, &format!("valid TtsResponseMode: {err}")))?;
        return Ok(Some(ConfigPatch::TtsResponseMode(mode)));
    }
    Ok(None)
}

fn parse_u32_mb(key: &str, value: &serde_json::Value) -> Result<u32, ConfigError> {
    let raw = value
        .as_u64()
        .ok_or_else(|| invalid_val(key, value, "u32 megabytes"))?;
    u32::try_from(raw).map_err(|_err| invalid_val(key, value, "u32 megabytes"))
}

fn parse_execution_or_routing_patch(
    key: &str,
    value: &serde_json::Value,
) -> Result<Option<ConfigPatch>, ConfigError> {
    if key == ENGINE_WGPU_SHADER_BOUNDS_KEY {
        let raw = value
            .as_str()
            .ok_or_else(|| invalid_val(key, value, "'checked' or 'trusted'"))?;
        let policy = WgpuShaderBoundsConfig::parse(raw)?;
        return Ok(Some(ConfigPatch::WgpuShaderBounds(policy)));
    }
    if key == "execution.default_mode" {
        let mode: SessionExecutionMode = serde_json::from_value(value.clone()).map_err(|err| {
            invalid_val(key, value, &format!("valid SessionExecutionMode: {err}"))
        })?;
        return Ok(Some(ConfigPatch::DefaultSessionMode(mode)));
    }
    if key == "execution.background_python_heap_limit_mb" {
        return Ok(Some(ConfigPatch::BackgroundPythonHeapLimitMb(
            parse_u32_mb(key, value)?,
        )));
    }
    if key == "execution.background_service_ram_limit_mb" {
        return Ok(Some(ConfigPatch::BackgroundServiceRamLimitMb(
            parse_u32_mb(key, value)?,
        )));
    }
    if key == "routing.default" {
        let backend = value
            .as_str()
            .ok_or_else(|| invalid_val(key, value, "string backend identifier"))?;
        return Ok(Some(ConfigPatch::DefaultBackend(backend.to_owned())));
    }
    if key == "routing.allowed_models" {
        let models: Vec<String> = serde_json::from_value(value.clone())
            .map_err(|err| invalid_val(key, value, &format!("list of model identifiers: {err}")))?;
        return Ok(Some(ConfigPatch::AllowedModels(models)));
    }
    if key == "backends.local.model_path" {
        let path = value
            .as_str()
            .ok_or_else(|| invalid_val(key, value, "string path"))?;
        return Ok(Some(ConfigPatch::LocalModelPath(path.to_owned())));
    }
    if key == "backends.local.max_context" {
        let max_ctx = value
            .as_u64()
            .ok_or_else(|| invalid_val(key, value, "unsigned integer tokens"))?;
        let max_ctx_usize =
            usize::try_from(max_ctx).map_err(|_err| invalid_val(key, value, "usize tokens"))?;
        return Ok(Some(ConfigPatch::LocalMaxContext(max_ctx_usize)));
    }
    if key == "backends.remote.endpoint" || key == "remote.endpoint" {
        let ep = value
            .as_str()
            .ok_or_else(|| invalid_val(key, value, "string endpoint URL"))?;
        return Ok(Some(ConfigPatch::RemoteEndpoint(ep.to_owned())));
    }
    if key == "backends.remote.default_model" || key == "remote.default_model" {
        if value.is_null() {
            return Ok(Some(ConfigPatch::RemoteDefaultModel(None)));
        }
        let model = value
            .as_str()
            .ok_or_else(|| invalid_val(key, value, "string model ID or null"))?;
        return Ok(Some(ConfigPatch::RemoteDefaultModel(Some(
            model.to_owned(),
        ))));
    }
    if key == "backends.remote.provider" || key == "remote.provider" {
        if value.is_null() {
            return Ok(Some(ConfigPatch::RemoteProvider(None)));
        }
        let provider = value
            .as_str()
            .ok_or_else(|| invalid_val(key, value, "string provider slug or null"))?;
        return Ok(Some(ConfigPatch::RemoteProvider(Some(provider.to_owned()))));
    }
    Ok(None)
}

fn parse_tools_patch(
    key: &str,
    value: &serde_json::Value,
) -> Result<Option<ConfigPatch>, ConfigError> {
    if key == "tools.allow_agent_config_edit" {
        let allow = value
            .as_bool()
            .ok_or_else(|| invalid_val(key, value, "boolean"))?;
        return Ok(Some(ConfigPatch::AllowAgentConfigEdit(allow)));
    }
    if key == "tools.python_enable_requests" {
        let enable = value
            .as_bool()
            .ok_or_else(|| invalid_val(key, value, "boolean"))?;
        return Ok(Some(ConfigPatch::PythonEnableRequests(enable)));
    }
    if key == "tools.python_enable_vfs" {
        let enable = value
            .as_bool()
            .ok_or_else(|| invalid_val(key, value, "boolean"))?;
        return Ok(Some(ConfigPatch::PythonEnableVfs(enable)));
    }
    if let Some(rest) = key
        .strip_prefix("tools.python_enabled_tools.")
        .or_else(|| key.strip_prefix("tools.python."))
    {
        let tool_name = rest.strip_suffix(".enabled").unwrap_or(rest);
        let enabled = value
            .as_bool()
            .ok_or_else(|| invalid_val(key, value, "boolean for Python tool enabled state"))?;
        return Ok(Some(ConfigPatch::PythonToolEnabled {
            tool: tool_name.to_owned(),
            enabled,
        }));
    }
    if let Some(rest) = key.strip_prefix("tools.") {
        let after_prefix = rest.strip_prefix("enabled_tools.").unwrap_or(rest);
        let tool_name = after_prefix
            .strip_suffix(".enabled")
            .unwrap_or(after_prefix);
        let enabled = value
            .as_bool()
            .ok_or_else(|| invalid_val(key, value, "boolean for tool enabled state"))?;
        return Ok(Some(ConfigPatch::ToolEnabled {
            tool: tool_name.to_owned(),
            enabled,
        }));
    }
    Ok(None)
}

fn parse_mcp_patch(
    key: &str,
    value: &serde_json::Value,
) -> Result<Option<ConfigPatch>, ConfigError> {
    if let Some(rest) = key.strip_prefix("mcp.servers.") {
        if let Some(server_id) = rest.strip_suffix(".enabled") {
            let enabled = value
                .as_bool()
                .ok_or_else(|| invalid_val(key, value, "boolean for MCP server enabled state"))?;
            return Ok(Some(ConfigPatch::McpServerEnabled {
                server_id: server_id.to_owned(),
                enabled,
            }));
        }
        if let Some(enabled) = value.as_bool() {
            return Ok(Some(ConfigPatch::McpServerEnabled {
                server_id: rest.to_owned(),
                enabled,
            }));
        }
        if !rest.is_empty() && !rest.contains('.') {
            let entry_obj: serde_json::Value = if let Some(raw_str) = value.as_str() {
                serde_json::from_str(raw_str).map_err(|err| {
                    invalid_val(
                        key,
                        value,
                        &format!("JSON object or string for MCP server entry: {err}"),
                    )
                })?
            } else if value.is_object() {
                value.clone()
            } else {
                return Err(invalid_val(
                    key,
                    value,
                    "JSON object describing MCP server transport (`command`/`args` or `url`)",
                ));
            };
            let mut servers_map = serde_json::Map::new();
            servers_map.insert(rest.to_owned(), entry_obj);
            let mut envelope = serde_json::Map::new();
            envelope.insert(
                MCP_SERVERS_JSON_KEY.to_owned(),
                serde_json::Value::Object(servers_map),
            );
            let json_str = serde_json::to_string(&serde_json::Value::Object(envelope))
                .map_err(|err| invalid_val(key, value, &err.to_string()))?;
            return Ok(Some(ConfigPatch::ImportMcpJson(json_str)));
        }
    }
    if key == "mcp.import_json" || key == "mcp.json" {
        let json_str = if let Some(s) = value.as_str() {
            s.to_owned()
        } else {
            serde_json::to_string(value).map_err(|err| invalid_val(key, value, &err.to_string()))?
        };
        return Ok(Some(ConfigPatch::ImportMcpJson(json_str)));
    }
    Ok(None)
}

fn parse_session_patch(
    key: &str,
    value: &serde_json::Value,
) -> Result<Option<ConfigPatch>, ConfigError> {
    if key == "session.autoresume" {
        let policy: AutoresumePolicy = serde_json::from_value(value.clone())
            .map_err(|err| invalid_val(key, value, &format!("valid AutoresumePolicy: {err}")))?;
        return Ok(Some(ConfigPatch::Autoresume(policy)));
    }
    if key == "session.compress_after_days" {
        let days: u32 = serde_json::from_value(value.clone())
            .map_err(|err| invalid_val(key, value, &format!("u32 days: {err}")))?;
        return Ok(Some(ConfigPatch::SessionCompressAfterDays(days)));
    }
    if key == "session.compression_mode" {
        let mode: TrajectoryCompressionMode =
            serde_json::from_value(value.clone()).map_err(|err| {
                invalid_val(
                    key,
                    value,
                    &format!("valid TrajectoryCompressionMode: {err}"),
                )
            })?;
        return Ok(Some(ConfigPatch::SessionCompressionMode(mode)));
    }
    if key == "session.retention_days" {
        let days: u32 = serde_json::from_value(value.clone())
            .map_err(|err| invalid_val(key, value, &format!("u32 days: {err}")))?;
        return Ok(Some(ConfigPatch::SessionRetentionDays(days)));
    }
    if key == "session.max_retained_conversations" {
        let count: u32 = serde_json::from_value(value.clone())
            .map_err(|err| invalid_val(key, value, &format!("u32 count: {err}")))?;
        return Ok(Some(ConfigPatch::SessionMaxRetainedConversations(count)));
    }
    if key == "session.artifact_cleanup_policy" {
        let policy: ArtifactCleanupPolicy =
            serde_json::from_value(value.clone()).map_err(|err| {
                invalid_val(key, value, &format!("valid ArtifactCleanupPolicy: {err}"))
            })?;
        return Ok(Some(ConfigPatch::SessionArtifactCleanupPolicy(policy)));
    }
    if key == "session.artifact_retention_days" {
        let days: u32 = serde_json::from_value(value.clone())
            .map_err(|err| invalid_val(key, value, &format!("u32 days: {err}")))?;
        return Ok(Some(ConfigPatch::SessionArtifactRetentionDays(days)));
    }
    if key == "session.max_artifact_versions" {
        let versions: u32 = serde_json::from_value(value.clone())
            .map_err(|err| invalid_val(key, value, &format!("u32 >= 1: {err}")))?;
        return Ok(Some(ConfigPatch::SessionMaxArtifactVersions(versions)));
    }
    if key == "session.prune_unreferenced_attachments" {
        let prune: bool = serde_json::from_value(value.clone())
            .map_err(|err| invalid_val(key, value, &format!("boolean: {err}")))?;
        return Ok(Some(ConfigPatch::SessionPruneUnreferencedAttachments(
            prune,
        )));
    }
    if key == "session.preserve_bookmarked_conversations" {
        let preserve: bool = serde_json::from_value(value.clone())
            .map_err(|err| invalid_val(key, value, &format!("boolean: {err}")))?;
        return Ok(Some(ConfigPatch::SessionPreserveBookmarkedConversations(
            preserve,
        )));
    }
    if key == "session.maintenance_batch_size" {
        let size: usize = serde_json::from_value(value.clone())
            .map_err(|err| invalid_val(key, value, &format!("usize >= 1: {err}")))?;
        return Ok(Some(ConfigPatch::SessionMaintenanceBatchSize(size)));
    }
    if key == "raw_toml_override" || key == "raw_toml" {
        let raw = value
            .as_str()
            .ok_or_else(|| invalid_val(key, value, "TOML document string"))?;
        let parsed = FlmConfig::from_toml(raw)?;
        parsed.model_tiers.validate_no_raw_secret_literals()?;
        return Ok(Some(ConfigPatch::RawTomlOverride(raw.to_owned())));
    }
    Ok(None)
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct KeyValueRemoteModelWireEntry {
    id: String,
    #[serde(default)]
    display_name: Option<String>,
    preset: CloudProviderPreset,
    #[serde(default)]
    endpoint_url: String,
    remote_model_id: String,
    #[serde(default)]
    api_key_ref: Option<crate::model_tiers::RemoteApiKeyRef>,
    #[serde(default)]
    api_key: Option<String>,
    #[serde(default)]
    context_window: Option<i64>,
    #[serde(default)]
    supports_vision: Option<bool>,
    #[serde(default)]
    supports_audio: Option<bool>,
    #[serde(default)]
    supports_video: Option<bool>,
    #[serde(default)]
    supports_tools: Option<bool>,
    #[serde(default)]
    supports_thinking: Option<bool>,
    #[serde(default)]
    candidate_tiers: BTreeSet<ModelTierSlot>,
    #[serde(default)]
    use_case_tags: BTreeSet<ModelUseCaseTag>,
}

fn parse_upsert_remote_model_patch(
    key: &str,
    value: &serde_json::Value,
) -> Result<ConfigPatch, ConfigError> {
    let wire: KeyValueRemoteModelWireEntry = serde_json::from_value(value.clone())
        .map_err(|err| invalid_val(key, value, &format!("valid remote model entry: {err}")))?;
    let trimmed_id = wire.id.trim();
    let clean_id = trimmed_id
        .strip_prefix(CLOUD_MODEL_ID_PREFIX)
        .unwrap_or(trimmed_id)
        .trim();
    if clean_id.is_empty() {
        return Err(invalid_val(key, value, "non-empty remote model `id`"));
    }
    let clean_remote_model_id = wire.remote_model_id.trim();
    if clean_remote_model_id.is_empty() {
        return Err(invalid_val(
            key,
            value,
            "non-empty provider `remote_model_id`",
        ));
    }
    let context_window = match wire.context_window {
        Some(raw) if raw <= 0 => {
            return Err(invalid_val(
                key,
                value,
                "positive u32 `context_window` (> 0)",
            ));
        }
        Some(raw) => Some(
            u32::try_from(raw)
                .map_err(|err| invalid_val(key, value, &format!("u32 `context_window`: {err}")))?,
        ),
        None => None,
    };
    if wire.candidate_tiers.iter().any(|slot| !slot.is_cloud()) {
        return Err(invalid_val(
            key,
            value,
            "cloud tier slots (`small_cloud`, `large_cloud`) in `candidate_tiers`",
        ));
    }
    let mut resolved_key_ref = wire.api_key_ref;
    if let Some(raw_key) = wire.api_key {
        let trimmed = raw_key.trim();
        if !trimmed.is_empty() {
            resolved_key_ref = Some(trimmed.parse::<crate::model_tiers::RemoteApiKeyRef>()?);
        }
    }
    let entry = RemoteModelEntryConfig {
        id: clean_id.to_owned(),
        display_name: wire
            .display_name
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty()),
        preset: wire.preset,
        endpoint_url: wire.endpoint_url.trim().to_owned(),
        remote_model_id: clean_remote_model_id.to_owned(),
        api_key_ref: resolved_key_ref,
        api_key: None,
        context_window,
        supports_vision: wire.supports_vision,
        supports_audio: wire.supports_audio,
        supports_video: wire.supports_video,
        supports_tools: wire.supports_tools,
        supports_thinking: wire.supports_thinking,
        cost_per_m_input_usd: None,
        cost_per_m_output_usd: None,
        candidate_tiers: wire.candidate_tiers,
        use_case_tags: wire.use_case_tags,
    };
    if entry.resolved_endpoint_url().trim().is_empty() {
        return Err(invalid_val(
            key,
            value,
            "non-empty HTTP/HTTPS `endpoint_url`",
        ));
    }
    Ok(ConfigPatch::UpsertRemoteCatalogueModel {
        entry: Box::new(entry),
        assign_active_tier: None,
    })
}

fn parse_model_tiers_patch(
    key: &str,
    value: &serde_json::Value,
) -> Result<Option<ConfigPatch>, ConfigError> {
    if key == MODEL_TIERS_ORCHESTRATOR_SUBAGENT_MODE_KEY {
        let raw = value.as_str().ok_or_else(|| {
            invalid_val(
                key,
                value,
                &format!(
                    "one of: {ORCHESTRATOR_MODE_DISABLED_STR}, {ORCHESTRATOR_MODE_AUTO_STR}, {ORCHESTRATOR_MODE_PREFER_SMALL_SUBAGENTS_STR}, {ORCHESTRATOR_MODE_FORCE_SHARED_PREFILL_STR}"
                ),
            )
        })?;
        let mode = parse_orchestrator_subagent_mode(raw)?;
        return Ok(Some(ConfigPatch::OrchestratorSubagentMode(mode)));
    }
    if key == MODEL_TIERS_UPSERT_REMOTE_MODEL_KEY {
        return parse_upsert_remote_model_patch(key, value).map(Some);
    }
    if let Some(slot_raw) = key.strip_prefix(MODEL_TIERS_ACTIVE_PREFIX) {
        if slot_raw.is_empty() || slot_raw != slot_raw.trim() || slot_raw.contains('.') {
            return Err(invalid_val(
                key,
                value,
                "canonical model tier slot (`tiny`, `small`, `medium`, `large`, `xlarge`, `small_cloud`, `large_cloud`)",
            ));
        }
        let slot = parse_model_tier_slot(slot_raw).map_err(|err| ConfigError::InvalidValue {
            key: key.to_owned(),
            value: slot_raw.to_owned(),
            expected: err.to_string(),
        })?;
        let model_id = if value.is_null() {
            None
        } else {
            let raw_str = value
                .as_str()
                .ok_or_else(|| invalid_val(key, value, "non-empty model ID string or null"))?;
            let trimmed = raw_str.trim();
            let stripped = trimmed
                .strip_prefix(CLOUD_MODEL_ID_PREFIX)
                .unwrap_or(trimmed)
                .trim();
            let candidate = Some(stripped.to_owned());
            validate_model_tier_active_id(slot, &candidate)?.map(str::to_owned)
        };
        return Ok(Some(ConfigPatch::ModelTierSlotActive { slot, model_id }));
    }
    if let Some(role_raw) = key.strip_prefix(MODEL_TIERS_SUBAGENT_ROLE_PREFIX) {
        if role_raw.is_empty() || role_raw != role_raw.trim() || role_raw.contains('.') {
            return Err(invalid_val(
                key,
                value,
                "canonical subagent role (`explore`, `coder`, `plan`, `verifier`, `reviewer`)",
            ));
        }
        let role = validate_subagent_role(role_raw)?;
        let slot_str = value
            .as_str()
            .ok_or_else(|| invalid_val(key, value, "model tier slot string"))?;
        let slot = parse_model_tier_slot(slot_str).map_err(|err| ConfigError::InvalidValue {
            key: key.to_owned(),
            value: slot_str.to_owned(),
            expected: err.to_string(),
        })?;
        return Ok(Some(ConfigPatch::SubagentRoleTier { role, slot }));
    }
    if key == MODEL_TIERS_NAMESPACE || key.starts_with(MODEL_TIERS_DOT_PREFIX) {
        return Err(invalid_val(
            key,
            value,
            "supported model_tiers key (`model_tiers.orchestrator_subagent_mode`, `model_tiers.upsert_remote_model`, `model_tiers.active.<slot>`, or `model_tiers.subagent_role_tiers.<role>`)",
        ));
    }
    Ok(None)
}

fn json_to_toml_value(json: &serde_json::Value) -> Result<toml::Value, String> {
    match json {
        serde_json::Value::Null => Err("TOML does not support null values".to_owned()),
        serde_json::Value::Bool(b) => Ok(toml::Value::Boolean(*b)),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(toml::Value::Integer(i))
            } else if let Some(f) = n.as_f64() {
                Ok(toml::Value::Float(f))
            } else {
                Err("invalid number format".to_owned())
            }
        }
        serde_json::Value::String(s) => {
            if s.len() > MAX_EXT_VALUE_BYTES {
                return Err(format!("string exceeds {MAX_EXT_VALUE_BYTES} bytes limit"));
            }
            Ok(toml::Value::String(s.clone()))
        }
        serde_json::Value::Array(arr) => {
            let mut toml_arr = Vec::with_capacity(arr.len());
            for item in arr {
                toml_arr.push(json_to_toml_value(item)?);
            }
            Ok(toml::Value::Array(toml_arr))
        }
        serde_json::Value::Object(map) => {
            let mut table = toml::map::Map::new();
            for (k, v) in map {
                let val = json_to_toml_value(v)?;
                let prev = table.insert(k.clone(), val);
                debug_assert!(prev.is_none());
            }
            Ok(toml::Value::Table(table))
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        ConfigLoader, ConfigPatch, HotReloadConfigEngine, LayerPaths,
        tiers::{CloudProviderPreset, ModelTierSlot, ModelUseCaseTag},
    };

    #[test]
    fn gate_r_p1_2_browser_legacy_migration_key_values_persist_end_to_end_without_ext_shadow() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let config_path = tmp.path().join("agent.toml");
        std::fs::write(&config_path, "schema_version = 1\n").expect("seed agent.toml");

        let engine = HotReloadConfigEngine::new(ConfigLoader::from_layer_paths(
            LayerPaths::user_only(config_path.clone()),
        ))
        .expect("init HotReloadConfigEngine");

        let raw_wire_entries = r#"[
            ["ui.theme_mode", "dark"],
            ["model_tiers.upsert_remote_model", {
                "id": "openai/gpt-4.1-mini",
                "display_name": "GPT-4.1 Mini",
                "preset": "openai",
                "endpoint_url": "https://api.openai.com/v1",
                "remote_model_id": "gpt-4.1-mini",
                "context_window": 128000,
                "supports_vision": true,
                "supports_tools": true,
                "candidate_tiers": ["small_cloud"],
                "use_case_tags": ["general_chat", "coding"]
            }],
            ["model_tiers.upsert_remote_model", {
                "id": "anthropic/claude-sonnet-4-5",
                "display_name": "Claude Sonnet 4.5",
                "preset": "anthropic",
                "endpoint_url": "https://api.anthropic.com/v1",
                "remote_model_id": "claude-sonnet-4-5",
                "context_window": 200000,
                "supports_thinking": true,
                "candidate_tiers": ["large_cloud"],
                "use_case_tags": ["coding"]
            }],
            ["model_tiers.active.small_cloud", "openai/gpt-4.1-mini"],
            ["model_tiers.active.large_cloud", "anthropic/claude-sonnet-4-5"],
            ["model_tiers.subagent_role_tiers.coder", "large_cloud"]
        ]"#;

        let wire_entries: Vec<(String, serde_json::Value)> =
            serde_json::from_str(raw_wire_entries).expect("deserialize Dart migration entries");
        let patches: Vec<ConfigPatch> = wire_entries
            .into_iter()
            .map(|(k, v)| ConfigPatch::from_key_value(&k, v))
            .collect::<Result<Vec<_>, _>>()
            .expect("all browser migration keys must parse without ExtShadowsSection");

        let snap = engine
            .apply_patches(&patches)
            .expect("apply_patches must persist all model_tiers entries atomically");

        assert_eq!(
            snap.config
                .get_key_value("ui.theme_mode")
                .expect("get ui.theme_mode"),
            Some(serde_json::Value::String("dark".to_owned()))
        );
        assert_eq!(snap.config.model_tiers.remote_models.len(), 2);

        let gpt = snap
            .config
            .model_tiers
            .find_remote_model("openai/gpt-4.1-mini")
            .expect("persisted openai/gpt-4.1-mini");
        assert_eq!(gpt.preset, CloudProviderPreset::OpenAi);
        assert_eq!(gpt.display_name.as_deref(), Some("GPT-4.1 Mini"));
        assert_eq!(gpt.endpoint_url, "https://api.openai.com/v1");
        assert_eq!(gpt.context_window, Some(128_000));
        assert_eq!(gpt.supports_vision, Some(true));
        assert_eq!(gpt.supports_tools, Some(true));
        assert!(gpt.candidate_tiers.contains(&ModelTierSlot::SmallCloud));
        assert!(gpt.use_case_tags.contains(&ModelUseCaseTag::Coding));

        let claude = snap
            .config
            .model_tiers
            .find_remote_model("anthropic/claude-sonnet-4-5")
            .expect("persisted anthropic/claude-sonnet-4-5");
        assert_eq!(claude.preset, CloudProviderPreset::Anthropic);
        assert_eq!(claude.context_window, Some(200_000));
        assert_eq!(claude.supports_thinking, Some(true));
        assert!(claude.candidate_tiers.contains(&ModelTierSlot::LargeCloud));

        assert_eq!(
            snap.config
                .model_tiers
                .active
                .get(ModelTierSlot::SmallCloud),
            Some("openai/gpt-4.1-mini")
        );
        assert_eq!(
            snap.config
                .model_tiers
                .active
                .get(ModelTierSlot::LargeCloud),
            Some("anthropic/claude-sonnet-4-5")
        );
        assert_eq!(
            snap.config.model_tiers.subagent_tier_for_role("coder"),
            ModelTierSlot::LargeCloud
        );

        let on_disk_toml = std::fs::read_to_string(&config_path).expect("read agent.toml");
        assert!(on_disk_toml.contains("[[model_tiers.remote_models]]"));
        assert!(on_disk_toml.contains("openai/gpt-4.1-mini"));
        assert!(on_disk_toml.contains("anthropic/claude-sonnet-4-5"));
        assert!(on_disk_toml.contains("[model_tiers.active]"));
        assert!(on_disk_toml.contains("[model_tiers.subagent_role_tiers]"));
        assert!(!on_disk_toml.contains("model_tiers.upsert_remote_model"));
    }

    #[test]
    fn gate_r_p1_2_model_tiers_key_value_rejects_invalid_slots_roles_empty_ids_and_non_positive_context()
     {
        let invalid_cases = [
            ("model_tiers.active.not_a_slot", r#""openai/gpt-4.1-mini""#),
            ("model_tiers.active.small_cloud", r#""""#),
            (
                "model_tiers.subagent_role_tiers.unknown_role",
                r#""small_cloud""#,
            ),
            ("model_tiers.subagent_role_tiers.coder", r#""bogus_tier""#),
            (
                "model_tiers.upsert_remote_model",
                r#"{"id":"","preset":"openai","endpoint_url":"https://api.openai.com/v1","remote_model_id":"gpt-4.1"}"#,
            ),
            (
                "model_tiers.upsert_remote_model",
                r#"{"id":"openai/gpt-4.1","preset":"openai","endpoint_url":"https://api.openai.com/v1","remote_model_id":"   "}"#,
            ),
            (
                "model_tiers.upsert_remote_model",
                r#"{"id":"openai/gpt-4.1","preset":"openai","endpoint_url":"https://api.openai.com/v1","remote_model_id":"gpt-4.1","context_window":0}"#,
            ),
            (
                "model_tiers.upsert_remote_model",
                r#"{"id":"openai/gpt-4.1","preset":"openai","endpoint_url":"https://api.openai.com/v1","remote_model_id":"gpt-4.1","context_window":-4096}"#,
            ),
        ];

        for (key, raw_json) in invalid_cases {
            let val: serde_json::Value =
                serde_json::from_str(raw_json).expect("valid test JSON literal");
            let err = ConfigPatch::from_key_value(key, val)
                .expect_err("invalid model_tiers key/value must fail loudly");
            let msg = err.to_string();
            assert!(
                !msg.contains("shadows first-class section"),
                "key {key} must fail domain validation, not ExtShadowsSection: {msg}"
            );
        }
    }
}
