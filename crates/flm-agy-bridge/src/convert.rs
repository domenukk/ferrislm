//! Strongly-typed conversions between `agy_bridge` and `flm_agent::sdk` domain types.

use std::{collections::HashSet, path::PathBuf};

use crate::constants::{
    ASCII_UNDERSCORE, BINARY_DOC_BYTES_LABEL, BINARY_DOC_PREFIX, BRACKET_CLOSE,
    CONVERSATION_FILE_EXTENSION, DEFAULT_USE_MODEL_REPORTED_TOKENS, ENV_KV_SEPARATOR,
    ERR_CREATE_ONLY_EXISTS_PREFIX, ERR_RESUME_MISSING_FILE_PREFIX, ERR_RESUME_MISSING_ID,
    EXTENSION_DOT_SEPARATOR, HISTORY_ROLE_TOOL, HTTP_STATUS_UNKNOWN, MAX_TOKEN_BUDGET_CEILING,
    MCP_ENV_WRAPPER_CMD, MEDIA_DESCRIPTION_SEP, MIN_TRIGGER_INTERVAL_SECS, TOOL_CALL_TAG_PREFIX,
};

fn validate_conversation_id_str(cid: &str) -> Result<&str, String> {
    let trimmed = cid.trim();
    if trimmed.is_empty()
        || trimmed == "."
        || trimmed == ".."
        || cid.contains("..")
        || cid
            .chars()
            .any(|c| c.is_control() || matches!(c, '/' | '\\' | ':'))
    {
        return Err(
            "invalid conversation_id: path separators, ':', '..', and control bytes are forbidden"
                .to_owned(),
        );
    }
    Ok(trimmed)
}

/// Validates [`agy_bridge::SessionContinuationMode`] against `save_dir` and `conversation_id`.
pub(crate) fn validate_continuation_mode(
    config: &agy_bridge::AgentConfig,
) -> Result<(), agy_bridge::Error> {
    let validated_cid = match config.conversation_id.as_deref() {
        Some(cid) => Some(
            validate_conversation_id_str(cid)
                .map_err(|message| agy_bridge::Error::InvalidConfig { message })?,
        ),
        None => None,
    };
    let Some(mode) = config.session_continuation_mode else {
        return Ok(());
    };
    match mode {
        agy_bridge::SessionContinuationMode::Resume => {
            let Some(valid_cid) = validated_cid else {
                return Err(agy_bridge::Error::InvalidConfig {
                    message: ERR_RESUME_MISSING_ID.to_owned(),
                });
            };
            if let Some(ref save_dir) = config.save_dir {
                let path = conversation_file_path(save_dir, valid_cid);
                if !path.is_file() {
                    return Err(agy_bridge::Error::InvalidConfig {
                        message: format!("{ERR_RESUME_MISSING_FILE_PREFIX}{}", path.display()),
                    });
                }
            }
            Ok(())
        }
        agy_bridge::SessionContinuationMode::CreateOnly => {
            if let (Some(save_dir), Some(valid_cid)) = (&config.save_dir, validated_cid) {
                let path = conversation_file_path(save_dir, valid_cid);
                if path.is_file() {
                    return Err(agy_bridge::Error::InvalidConfig {
                        message: format!("{ERR_CREATE_ONLY_EXISTS_PREFIX}{}", path.display()),
                    });
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

#[must_use]
fn conversation_file_path(save_dir: &std::path::Path, conversation_id: &str) -> PathBuf {
    let mut filename = String::with_capacity(
        conversation_id
            .len()
            .saturating_add(CONVERSATION_FILE_EXTENSION.len())
            .saturating_add(1),
    );
    filename.push_str(conversation_id);
    filename.push(EXTENSION_DOT_SEPARATOR);
    filename.push_str(CONVERSATION_FILE_EXTENSION);
    save_dir.join(filename)
}

/// Visits `raw_name` followed by every `flm-agent` built-in alias when `raw_name` matches an SDK
/// built-in tool name (`BuiltinTools::as_sdk_name() -> BuiltinTools::flm_tool_names()`).
pub(crate) fn for_each_expanded_tool_name(raw_name: &str, visit: impl FnMut(&str)) {
    flm_agent::BuiltinTools::for_each_alias(raw_name, visit);
}

/// Translates [`agy_bridge::PolicyRule`] entries into [`flm_agent::PolicyRule`] entries,
/// expanding SDK built-in aliases via [`flm_agent::BuiltinTools::flm_tool_names`] and preserving
/// first-match + default-deny semantics.
#[must_use]
pub(crate) fn translate_policy_rules(
    policies: &[agy_bridge::PolicyRule],
    workspaces: &mut Vec<PathBuf>,
) -> Vec<flm_agent::PolicyRule> {
    let mut flm_policies = Vec::with_capacity(policies.len().saturating_add(1));
    let mut seen_tools: HashSet<String> = HashSet::new();
    let mut saw_catch_all = false;

    for rule in policies {
        if let agy_bridge::PolicyRule::WorkspaceOnly(paths) = rule {
            if workspaces.is_empty() {
                workspaces.extend(paths.iter().cloned());
            }
            flm_policies.push(flm_agent::PolicyRule::WorkspaceOnly(paths.clone()));
            continue;
        }
        if saw_catch_all {
            continue;
        }
        match rule {
            agy_bridge::PolicyRule::AllowAll => {
                saw_catch_all = true;
                flm_policies.push(flm_agent::PolicyRule::AllowAll);
            }
            agy_bridge::PolicyRule::DenyAll => {
                saw_catch_all = true;
                flm_policies.push(flm_agent::PolicyRule::DenyAll);
            }
            agy_bridge::PolicyRule::Allow(tool) => {
                for_each_expanded_tool_name(tool, |expanded| {
                    if seen_tools.insert(expanded.to_owned()) {
                        flm_policies.push(flm_agent::PolicyRule::Allow(expanded.to_owned()));
                    }
                });
            }
            agy_bridge::PolicyRule::Deny(tool) => {
                for_each_expanded_tool_name(tool, |expanded| {
                    if seen_tools.insert(expanded.to_owned()) {
                        flm_policies.push(flm_agent::PolicyRule::Deny(expanded.to_owned()));
                    }
                });
            }
            agy_bridge::PolicyRule::AskUser { tool, handler_id } => {
                for_each_expanded_tool_name(tool, |expanded| {
                    if seen_tools.insert(expanded.to_owned()) {
                        flm_policies.push(flm_agent::PolicyRule::AskUser {
                            tool: expanded.to_owned(),
                            handler_id: handler_id.clone(),
                        });
                    }
                });
            }
            agy_bridge::PolicyRule::WorkspaceOnly(_) => {}
            other => {
                tracing::warn!(rule = ?other, "unrecognized PolicyRule variant; treating as DenyAll");
                saw_catch_all = true;
                flm_policies.push(flm_agent::PolicyRule::DenyAll);
            }
        }
    }

    if !saw_catch_all {
        flm_policies.push(flm_agent::PolicyRule::DenyAll);
    }

    flm_policies
}

/// Translates an [`agy_bridge::AgentConfig`] into [`flm_agent::SdkAgentConfig`].
///
/// # Errors
/// Returns an error string if no model or [`flm_agent::ModelSpec`] was configured.
pub(crate) fn translate_agent_config(
    config: &agy_bridge::AgentConfig,
    runtime_model_spec: Option<&flm_agent::ModelSpec>,
) -> Result<flm_agent::SdkAgentConfig, String> {
    let normalized_conversation_id = match config.conversation_id.as_deref() {
        Some(cid) => Some(validate_conversation_id_str(cid)?.to_owned()),
        None => None,
    };
    let effective_api_key = config.effective_api_key();
    let effective_base_url = config.effective_base_url();
    let flm_gemini = translate_gemini_config(
        config.gemini.as_ref(),
        effective_base_url.as_deref(),
        &config.model,
    );

    let primary_model_spec = resolve_effective_model_spec(
        runtime_model_spec,
        flm_gemini.as_ref(),
        &config.model,
        effective_api_key.as_deref(),
    )?;
    let model_id = primary_model_spec.model_id();

    let mut workspaces = config.workspaces.clone();
    let flm_policies = translate_policy_rules(&config.policies, &mut workspaces);

    Ok(flm_agent::SdkAgentConfig {
        model: model_id,
        model_spec: Some(primary_model_spec),
        fallback_models: Vec::new(),
        compaction_model: None,
        api_key: effective_api_key,
        system_instructions: config
            .system_instructions
            .as_ref()
            .and_then(translate_system_instructions),
        capabilities: config.capabilities.as_ref().map(translate_capabilities),
        workspaces,
        tools: config.tools.clone(),
        policies: flm_policies,
        hooks: config
            .hooks
            .iter()
            .filter_map(translate_hook_entry)
            .collect(),
        mcp_servers: config
            .mcp_servers
            .iter()
            .filter_map(translate_mcp_server)
            .collect(),
        triggers: config
            .triggers
            .iter()
            .filter_map(translate_trigger_entry)
            .collect(),
        skills: config.skills.clone(),
        inline_skills: config
            .inline_skills
            .iter()
            .map(translate_inline_skill)
            .collect(),
        conversation_id: normalized_conversation_id,
        save_dir: config.save_dir.clone(),
        app_data_dir: config.app_data_dir.clone(),
        response_schema: config
            .response_schema
            .as_ref()
            .map(|schema| flm_agent::JsonSchema::new(schema.as_value().clone())),
        gemini: flm_gemini,
        initial_history: config
            .initial_history
            .iter()
            .map(translate_initial_message)
            .collect(),
        retry_config: config.retry_config.as_ref().map(translate_retry_config),
        budget_config: config.budget_config.as_ref().map(translate_budget_config),
        compaction_config: config
            .compaction_config
            .as_ref()
            .map(translate_compaction_config),
        subagents: config
            .subagents
            .iter()
            .map(translate_subagent_config)
            .collect(),
        session_continuation_mode: config
            .session_continuation_mode
            .map(translate_continuation_mode),
    })
}

fn resolve_effective_model_spec(
    runtime_model_spec: Option<&flm_agent::ModelSpec>,
    flm_gemini: Option<&flm_agent::GeminiConfig>,
    model_name: &str,
    effective_api_key: Option<&str>,
) -> Result<flm_agent::ModelSpec, String> {
    let trimmed_model = model_name.trim();
    let upstream_default_model = agy_bridge::AgentConfig::default().model;
    let explicit_model_name = if trimmed_model == upstream_default_model {
        ""
    } else {
        trimmed_model
    };
    let Some(base_spec) = runtime_model_spec else {
        return flm_agent::ModelSpec::from_gemini_config(
            flm_gemini,
            explicit_model_name,
            effective_api_key,
        );
    };

    let mut resolved = base_spec.clone();
    if !explicit_model_name.is_empty() {
        match resolved {
            flm_agent::ModelSpec::Remote(ref mut r) => {
                explicit_model_name.clone_into(&mut r.model_id);
            }
            flm_agent::ModelSpec::Hub(ref mut h) => {
                explicit_model_name.clone_into(&mut h.repo_or_alias);
            }
            flm_agent::ModelSpec::LocalPath(_) | flm_agent::ModelSpec::Backend(_) => {}
        }
    }
    if let Some(key) = effective_api_key {
        resolved = resolved.with_api_key(key.to_owned());
    }
    if let Some(gem) = flm_gemini {
        if let Some(ref url) = gem.base_url {
            resolved = resolved.with_base_url(url.clone());
        }
        if let Some(level) = gem.models.default.generation.thinking_level {
            resolved = resolved.with_thinking_level(level);
        }
        if let Some(max_tok) = gem.models.default.generation.max_output_tokens {
            resolved = resolved.with_max_output_tokens(max_tok);
        }
    }
    Ok(resolved)
}

#[must_use]
fn translate_gemini_config(
    gemini: Option<&agy_bridge::GeminiConfig>,
    effective_base_url: Option<&str>,
    _primary_model: &str,
) -> Option<flm_agent::GeminiConfig> {
    match gemini {
        Some(cfg) => {
            let upstream_models = agy_bridge::config::models::ModelConfig::default();
            let mut default_entry = translate_model_entry(&cfg.models.default);
            if default_entry.name == upstream_models.default.name {
                default_entry.name.clear();
            }
            let mut image_entry = translate_model_entry(&cfg.models.image_generation);
            if image_entry.name == upstream_models.image_generation.name {
                image_entry.name.clear();
            }
            Some(flm_agent::GeminiConfig {
                api_key: cfg.api_key.clone(),
                base_url: cfg
                    .base_url
                    .clone()
                    .or_else(|| effective_base_url.map(str::to_owned)),
                models: flm_agent::ModelConfig {
                    default: default_entry,
                    image_generation: image_entry,
                },
            })
        }
        None => effective_base_url.map(|url| flm_agent::GeminiConfig {
            api_key: None,
            base_url: Some(url.to_owned()),
            models: flm_agent::ModelConfig::default(),
        }),
    }
}

#[must_use]
fn translate_model_entry(entry: &agy_bridge::config::models::ModelEntry) -> flm_agent::ModelEntry {
    flm_agent::ModelEntry {
        name: entry.name.clone(),
        api_key: entry.api_key.clone(),
        generation: translate_generation_config(&entry.generation),
    }
}

#[must_use]
fn translate_generation_config(
    generation: &agy_bridge::config::models::GenerationConfig,
) -> flm_agent::GenerationConfig {
    let max_output_tokens = match generation.max_output_tokens {
        Some(raw_tokens) => match u32::try_from(raw_tokens) {
            Ok(valid) => Some(valid),
            Err(err) => {
                tracing::warn!(
                    value = raw_tokens,
                    error = %err,
                    "ignoring negative max_output_tokens in GenerationConfig"
                );
                None
            }
        },
        None => None,
    };
    flm_agent::GenerationConfig {
        thinking_level: generation.thinking_level.and_then(translate_thinking_level),
        service_tier: generation.service_tier.and_then(translate_service_tier),
        temperature: None,
        top_p: None,
        max_output_tokens,
    }
}

#[must_use]
fn translate_thinking_level(
    level: agy_bridge::config::models::ThinkingLevel,
) -> Option<flm_agent::ThinkingLevel> {
    match level {
        agy_bridge::config::models::ThinkingLevel::Minimal => {
            Some(flm_agent::ThinkingLevel::Minimal)
        }
        agy_bridge::config::models::ThinkingLevel::Low => Some(flm_agent::ThinkingLevel::Low),
        agy_bridge::config::models::ThinkingLevel::Medium => Some(flm_agent::ThinkingLevel::Medium),
        agy_bridge::config::models::ThinkingLevel::High => Some(flm_agent::ThinkingLevel::High),
        agy_bridge::config::models::ThinkingLevel::ExtraHigh => {
            Some(flm_agent::ThinkingLevel::ExtraHigh)
        }
        other => {
            tracing::warn!(level = ?other, "unrecognized ThinkingLevel variant; using model default");
            None
        }
    }
}

#[must_use]
const fn translate_service_tier(tier: agy_bridge::ServiceTier) -> Option<flm_agent::ServiceTier> {
    match tier {
        agy_bridge::ServiceTier::Standard => Some(flm_agent::ServiceTier::Standard),
        agy_bridge::ServiceTier::Priority => Some(flm_agent::ServiceTier::Priority),
        agy_bridge::ServiceTier::Flex => Some(flm_agent::ServiceTier::Flex),
        agy_bridge::ServiceTier::Unknown => None,
    }
}

#[must_use]
fn translate_system_instructions(
    sys: &agy_bridge::SystemInstructions,
) -> Option<flm_agent::SystemInstructions> {
    match sys {
        agy_bridge::SystemInstructions::Custom(text) => {
            Some(flm_agent::SystemInstructions::Custom(text.clone()))
        }
        agy_bridge::SystemInstructions::TitledCustom { text, title } => match title {
            Some(heading) if !heading.trim().is_empty() => {
                Some(flm_agent::SystemInstructions::Templated {
                    identity: None,
                    sections: vec![flm_agent::SystemInstructionSection {
                        content: text.clone(),
                        title: heading.clone(),
                    }],
                })
            }
            Some(_) | None => Some(flm_agent::SystemInstructions::Custom(text.clone())),
        },
        agy_bridge::SystemInstructions::Templated { identity, sections } => {
            Some(flm_agent::SystemInstructions::Templated {
                identity: identity.clone(),
                sections: sections
                    .iter()
                    .map(|sec| flm_agent::SystemInstructionSection {
                        content: sec.content.clone(),
                        title: sec.title.clone(),
                    })
                    .collect(),
            })
        }
        other => {
            tracing::warn!(instructions = ?other, "unrecognized SystemInstructions variant");
            None
        }
    }
}

#[must_use]
fn translate_capabilities(caps: &agy_bridge::CapabilitiesConfig) -> flm_agent::CapabilitiesConfig {
    flm_agent::CapabilitiesConfig {
        enable_subagents: caps.enable_subagents,
        agent_behavior: translate_agent_behavior(caps.agent_behavior),
        max_subagent_depth: caps.max_subagent_depth,
        allowed_subagents: caps.allowed_subagents.clone(),
        command_timeout_ms: caps.command_timeout_ms,
        enabled_tools: caps.enabled_tools.as_ref().map(|list| {
            list.iter()
                .copied()
                .filter_map(translate_builtin_tool)
                .collect()
        }),
        disabled_tools: caps.disabled_tools.as_ref().map(|list| {
            list.iter()
                .copied()
                .filter_map(translate_builtin_tool)
                .collect()
        }),
        compaction_threshold: caps.compaction_threshold,
        mcp_max_output_bytes: caps.mcp_max_output_bytes.map(|b| b as usize),
        image_model: {
            let trimmed = caps.image_model.trim();
            let upstream_default_img = agy_bridge::CapabilitiesConfig::default().image_model;
            if trimmed.is_empty() || trimmed == upstream_default_img.trim() {
                String::new()
            } else {
                caps.image_model.clone()
            }
        },
        finish_tool_schema_json: caps.finish_tool_schema_json.clone(),
        run_command_config: caps
            .run_command_config
            .as_ref()
            .map(translate_run_command_config),
    }
}

#[must_use]
const fn translate_agent_behavior(behavior: agy_bridge::AgentBehavior) -> flm_agent::AgentBehavior {
    match behavior {
        agy_bridge::AgentBehavior::Autonomous | agy_bridge::AgentBehavior::Minimal => {
            flm_agent::AgentBehavior::Autonomous
        }
        agy_bridge::AgentBehavior::Interactive => flm_agent::AgentBehavior::Interactive,
    }
}

#[must_use]
const fn translate_run_command_config(
    cfg: &agy_bridge::RunCommandConfig,
) -> flm_agent::RunCommandConfig {
    flm_agent::RunCommandConfig {
        enable_daemons: cfg.enable_daemons,
        timeout_seconds: cfg.timeout_seconds,
        enable_sandbox: cfg.enable_sandbox,
    }
}

#[must_use]
fn translate_builtin_tool(tool: agy_bridge::BuiltinTools) -> Option<flm_agent::BuiltinTools> {
    match tool {
        agy_bridge::BuiltinTools::ListDir => Some(flm_agent::BuiltinTools::ListDir),
        agy_bridge::BuiltinTools::SearchDir => Some(flm_agent::BuiltinTools::SearchDir),
        agy_bridge::BuiltinTools::FindFile => Some(flm_agent::BuiltinTools::FindFile),
        agy_bridge::BuiltinTools::ViewFile => Some(flm_agent::BuiltinTools::ViewFile),
        agy_bridge::BuiltinTools::CreateFile => Some(flm_agent::BuiltinTools::CreateFile),
        agy_bridge::BuiltinTools::EditFile => Some(flm_agent::BuiltinTools::EditFile),
        agy_bridge::BuiltinTools::RunCommand => Some(flm_agent::BuiltinTools::RunCommand),
        agy_bridge::BuiltinTools::AskQuestion => Some(flm_agent::BuiltinTools::AskQuestion),
        agy_bridge::BuiltinTools::InvokeSubagent => Some(flm_agent::BuiltinTools::InvokeSubagent),
        agy_bridge::BuiltinTools::RunWorkflow => Some(flm_agent::BuiltinTools::RunWorkflow),
        agy_bridge::BuiltinTools::GenerateImage => Some(flm_agent::BuiltinTools::GenerateImage),
        agy_bridge::BuiltinTools::SearchWeb => Some(flm_agent::BuiltinTools::SearchWeb),
        agy_bridge::BuiltinTools::ReadUrlContent => Some(flm_agent::BuiltinTools::ReadUrlContent),
        agy_bridge::BuiltinTools::Schedule => Some(flm_agent::BuiltinTools::Schedule),
        agy_bridge::BuiltinTools::Finish => Some(flm_agent::BuiltinTools::Finish),
        other => {
            tracing::warn!(tool = ?other, "unrecognized BuiltinTools variant");
            None
        }
    }
}

#[must_use]
fn translate_hook_entry(entry: &agy_bridge::HookEntry) -> Option<flm_agent::HookEntry> {
    let point = match entry.point {
        agy_bridge::HookPoint::PreTurn => flm_agent::HookPoint::PreTurn,
        agy_bridge::HookPoint::PostTurn => flm_agent::HookPoint::PostTurn,
        agy_bridge::HookPoint::PreToolCallDecide => flm_agent::HookPoint::PreToolCallDecide,
        agy_bridge::HookPoint::PostToolCall => flm_agent::HookPoint::PostToolCall,
        agy_bridge::HookPoint::OnCompaction => flm_agent::HookPoint::OnCompaction,
        agy_bridge::HookPoint::OnSessionStart => flm_agent::HookPoint::OnSessionStart,
        agy_bridge::HookPoint::OnSessionEnd => flm_agent::HookPoint::OnSessionEnd,
        agy_bridge::HookPoint::OnToolError => flm_agent::HookPoint::OnToolError,
        agy_bridge::HookPoint::OnInteraction => flm_agent::HookPoint::OnInteraction,
        agy_bridge::HookPoint::Stop => flm_agent::HookPoint::Stop,
        other => {
            tracing::warn!(point = ?other, "unrecognized HookPoint variant");
            return None;
        }
    };
    Some(flm_agent::HookEntry {
        name: entry.name.clone(),
        point,
        callback_id: entry.callback_id.clone(),
    })
}

#[must_use]
fn translate_mcp_server(server: &agy_bridge::McpServer) -> Option<flm_agent::McpServer> {
    let resolved_name = server.server_name();
    match server {
        agy_bridge::McpServer::Stdio(stdio) => {
            let (cmd, args, env) = split_stdio_env_wrapper(&stdio.command, &stdio.args);
            Some(flm_agent::McpServer::Stdio(flm_agent::McpStdioServer {
                name: resolved_name,
                command: cmd,
                args,
                env,
                allowed_tools: stdio.enabled_tools.clone(),
                rejected_tools: stdio.disabled_tools.clone(),
            }))
        }
        agy_bridge::McpServer::Sse(sse) => {
            Some(flm_agent::McpServer::Sse(flm_agent::McpSseServer {
                name: resolved_name,
                url: sse.url.clone(),
                headers: sse
                    .headers
                    .as_ref()
                    .map_or_else(std::collections::HashMap::new, Clone::clone),
                allowed_tools: sse.enabled_tools.clone(),
                rejected_tools: sse.disabled_tools.clone(),
            }))
        }
        agy_bridge::McpServer::Http(http) => Some(flm_agent::McpServer::StreamableHttp(
            flm_agent::McpStreamableHttpServer {
                name: resolved_name,
                url: http.url.clone(),
                headers: http
                    .headers
                    .as_ref()
                    .map_or_else(std::collections::HashMap::new, Clone::clone),
                allowed_tools: http.enabled_tools.clone(),
                rejected_tools: http.disabled_tools.clone(),
            },
        )),
        other => {
            tracing::warn!(server = ?other, "unrecognized McpServer transport variant");
            None
        }
    }
}

#[must_use]
fn split_stdio_env_wrapper(
    command: &str,
    args: &[String],
) -> (
    String,
    Vec<String>,
    std::collections::HashMap<String, String>,
) {
    if command == MCP_ENV_WRAPPER_CMD {
        let env_count = args.iter().take_while(|arg| is_env_kv(arg)).count();
        if let Some(real_cmd) = args.get(env_count)
            && env_count > 0
        {
            let mut env_map = std::collections::HashMap::with_capacity(env_count);
            for item in args.iter().take(env_count) {
                if let Some((k, v)) = item.split_once(ENV_KV_SEPARATOR) {
                    env_map.insert(k.to_owned(), v.to_owned());
                }
            }
            let remaining = args
                .get(env_count.saturating_add(1)..)
                .map_or_else(Vec::new, <[String]>::to_vec);
            return (real_cmd.clone(), remaining, env_map);
        }
    }
    (
        command.to_owned(),
        args.to_vec(),
        std::collections::HashMap::new(),
    )
}

#[must_use]
fn is_env_kv(arg: &str) -> bool {
    let Some((key, _)) = arg.split_once(ENV_KV_SEPARATOR) else {
        return false;
    };
    !key.is_empty()
        && key.bytes().enumerate().all(|(idx, byte)| {
            if idx == 0 {
                byte.is_ascii_alphabetic() || byte == ASCII_UNDERSCORE
            } else {
                byte.is_ascii_alphanumeric() || byte == ASCII_UNDERSCORE
            }
        })
}

#[must_use]
fn translate_trigger_entry(entry: &agy_bridge::TriggerEntry) -> Option<flm_agent::TriggerEntry> {
    let config = match &entry.config {
        agy_bridge::TriggerConfig::Every { interval } => flm_agent::TriggerConfig::Timer {
            interval_secs: interval.as_secs().max(MIN_TRIGGER_INTERVAL_SECS),
            prompt: entry.message_template.clone(),
            max_fires: None,
        },
        agy_bridge::TriggerConfig::OnFileChange { path } => flm_agent::TriggerConfig::FileChange {
            paths: vec![path.to_string_lossy().into_owned()],
            prompt: entry.message_template.clone(),
            poll_interval_ms: 250,
        },
        other => {
            tracing::warn!(trigger = ?other, "unrecognized TriggerConfig variant");
            return None;
        }
    };
    Some(flm_agent::TriggerEntry {
        id: entry.name.clone(),
        config,
    })
}

#[must_use]
fn translate_inline_skill(skill: &agy_bridge::InlineSkill) -> flm_agent::InlineSkill {
    flm_agent::InlineSkill::new(
        skill.name.clone(),
        skill.description.clone(),
        skill.content.clone(),
    )
}

#[must_use]
fn translate_initial_message(
    msg: &agy_bridge::ConversationMessage,
) -> flm_agent::ConversationMessage {
    let role = match &msg.role {
        agy_bridge::MessageRole::Model => flm_agent::MessageRole::Assistant,
        agy_bridge::MessageRole::System => flm_agent::MessageRole::System,
        agy_bridge::MessageRole::Unknown(other) if other == HISTORY_ROLE_TOOL => {
            flm_agent::MessageRole::Tool
        }
        _ => flm_agent::MessageRole::User,
    };
    flm_agent::ConversationMessage {
        role,
        content: msg.content.clone(),
        thought: None,
        parts: Vec::new(),
        provider_reasoning_meta: None,
    }
}

#[must_use]
fn translate_retry_config(retry: &agy_bridge::RetryConfig) -> flm_agent::sdk::RetryConfig {
    flm_agent::sdk::RetryConfig {
        api_retry: retry
            .api_retry
            .as_ref()
            .map(|api| flm_agent::sdk::ModelAPIRetryConfig {
                max_retries: api.max_retries,
                initial_sleep_duration_ms: api.initial_sleep_duration_ms,
                exponential_multiplier: api.exponential_multiplier,
                jitter_range: api.jitter_range,
            }),
        max_output_retries: retry
            .model_output_retry
            .as_ref()
            .and_then(|out| out.max_retries),
    }
}

#[must_use]
fn translate_budget_config(budget: &agy_bridge::BudgetConfig) -> flm_agent::BudgetConfig {
    let mut mapped = flm_agent::BudgetConfig::default();
    if let Some(max_model_calls) = budget.max_model_calls {
        mapped.max_steps = max_model_calls as usize;
    }
    if let Some(max_tool_calls) = budget.max_tool_calls {
        mapped.max_tool_calls = max_tool_calls as usize;
    }
    if let Some(tok_limit) = budget.max_total_tokens.or(budget.max_output_tokens) {
        mapped.token_budget = match u32::try_from(tok_limit) {
            Ok(tokens) => tokens,
            Err(overflow) => {
                tracing::debug!(
                    limit = tok_limit,
                    error = %overflow,
                    "clamping u64 token budget to MAX_TOKEN_BUDGET_CEILING"
                );
                MAX_TOKEN_BUDGET_CEILING
            }
        };
    }
    mapped
}

#[must_use]
fn translate_compaction_config(comp: &agy_bridge::CompactionConfig) -> flm_agent::CompactionConfig {
    flm_agent::CompactionConfig {
        token_threshold: comp
            .token_threshold
            .map_or(flm_agent::sdk::DEFAULT_COMPACTION_TOKEN_THRESHOLD, |v| {
                v as usize
            }),
        max_context_tokens: comp
            .max_context_tokens
            .map_or(flm_agent::sdk::DEFAULT_MAX_CONTEXT_TOKENS, |v| v as usize),
        summary_prompt_override: comp.summary_prompt_override.clone(),
        use_model_reported_token_count: comp
            .use_model_reported_token_count
            .unwrap_or(DEFAULT_USE_MODEL_REPORTED_TOKENS),
    }
}

#[must_use]
fn translate_subagent_config(sub: &agy_bridge::SubagentConfig) -> flm_agent::SubagentConfig {
    let system_prompt = sub
        .system_instructions
        .as_ref()
        .and_then(translate_system_instructions)
        .map_or_else(String::new, |ins| ins.render());
    let capabilities = sub
        .capabilities
        .as_ref()
        .map(|caps| flm_agent::CapabilitiesConfig {
            enable_subagents: caps
                .allowed_subagents
                .as_ref()
                .is_some_and(|v| !v.is_empty()),
            agent_behavior: translate_agent_behavior(caps.agent_behavior),
            max_subagent_depth: None,
            allowed_subagents: caps.allowed_subagents.clone(),
            command_timeout_ms: None,
            enabled_tools: caps.enabled_tools.as_ref().map(|list| {
                list.iter()
                    .copied()
                    .filter_map(translate_builtin_tool)
                    .collect()
            }),
            disabled_tools: caps.disabled_tools.as_ref().map(|list| {
                list.iter()
                    .copied()
                    .filter_map(translate_builtin_tool)
                    .collect()
            }),
            compaction_threshold: None,
            mcp_max_output_bytes: None,
            image_model: String::new(),
            finish_tool_schema_json: None,
            run_command_config: caps
                .run_command_config
                .as_ref()
                .map(translate_run_command_config),
        });
    let skills_config = match &sub.skills_config {
        Some(agy_bridge::SubagentSkillsConfig::None) => flm_agent::SubagentSkillsConfig::Disabled,
        Some(agy_bridge::SubagentSkillsConfig::Override {
            skills_paths,
            inline_skills,
        }) => flm_agent::SubagentSkillsConfig::Override {
            skills_paths: skills_paths.clone(),
            inline_skills: inline_skills.iter().map(translate_inline_skill).collect(),
        },
        Some(agy_bridge::SubagentSkillsConfig::Inherit { .. }) | None => {
            flm_agent::SubagentSkillsConfig::Inherit
        }
    };
    flm_agent::SubagentConfig {
        name: sub.name.clone(),
        description: sub.description.clone(),
        system_prompt,
        model: sub.model.clone(),
        capabilities,
        skills_config,
    }
}

#[must_use]
const fn translate_continuation_mode(
    mode: agy_bridge::SessionContinuationMode,
) -> flm_agent::SessionContinuationMode {
    match mode {
        agy_bridge::SessionContinuationMode::Resume => flm_agent::SessionContinuationMode::Resume,
        agy_bridge::SessionContinuationMode::CreateOnly => {
            flm_agent::SessionContinuationMode::CreateOnly
        }
        _ => flm_agent::SessionContinuationMode::CreateOrResume,
    }
}

/// Converts [`agy_bridge::Content`] into [`flm_agent::Content`].
#[must_use]
pub(crate) fn convert_content(content: &agy_bridge::Content) -> flm_agent::Content {
    match content {
        agy_bridge::Content::Text { text } => flm_agent::Content::Text(text.clone()),
        agy_bridge::Content::Image(img) => {
            flm_agent::Content::Parts(vec![flm_agent::ContentPrimitive::Image(convert_image(img))])
        }
        agy_bridge::Content::Document(doc) => {
            flm_agent::Content::Parts(vec![flm_agent::ContentPrimitive::Document(
                convert_document(doc),
            )])
        }
        agy_bridge::Content::Audio(aud) => {
            flm_agent::Content::Parts(vec![flm_agent::ContentPrimitive::Audio(convert_audio(aud))])
        }
        agy_bridge::Content::Video(vid) => {
            flm_agent::Content::Parts(vec![flm_agent::ContentPrimitive::Video(convert_video(vid))])
        }
        agy_bridge::Content::Multi { parts } => {
            flm_agent::Content::Parts(parts.iter().map(convert_content_primitive).collect())
        }
        other => flm_agent::Content::Text(other.to_string()),
    }
}

#[must_use]
fn convert_content_primitive(prim: &agy_bridge::ContentPrimitive) -> flm_agent::ContentPrimitive {
    match prim {
        agy_bridge::ContentPrimitive::Text { text } => {
            flm_agent::ContentPrimitive::Text(text.clone())
        }
        agy_bridge::ContentPrimitive::Image(img) => {
            flm_agent::ContentPrimitive::Image(convert_image(img))
        }
        agy_bridge::ContentPrimitive::Document(doc) => {
            flm_agent::ContentPrimitive::Document(convert_document(doc))
        }
        agy_bridge::ContentPrimitive::Audio(aud) => {
            flm_agent::ContentPrimitive::Audio(convert_audio(aud))
        }
        agy_bridge::ContentPrimitive::Video(vid) => {
            flm_agent::ContentPrimitive::Video(convert_video(vid))
        }
        other => flm_agent::ContentPrimitive::Text(format!("{other:?}")),
    }
}

const MIME_APPLICATION_PDF: &str = "application/pdf";

#[must_use]
fn extract_media_description_suffix(marker_with_desc: &str) -> Option<String> {
    let (_head, rest) = marker_with_desc.split_once(BRACKET_CLOSE)?;
    let desc = rest.strip_prefix(MEDIA_DESCRIPTION_SEP)?;
    (!desc.is_empty()).then(|| desc.to_owned())
}

#[must_use]
fn convert_image(img: &agy_bridge::Image) -> flm_agent::Image {
    let mut converted = flm_agent::Image::from_bytes(&img.data, img.mime_type.clone());
    if let Some(ref desc) = img.description
        && !desc.is_empty()
    {
        converted.data_description.push_str(MEDIA_DESCRIPTION_SEP);
        converted.data_description.push_str(desc);
    }
    converted
}

#[must_use]
fn convert_flm_image(img: &flm_agent::Image) -> agy_bridge::Image {
    agy_bridge::Image {
        data: img.bytes().to_vec(),
        mime_type: img.mime_type.clone(),
        description: extract_media_description_suffix(&img.data_description),
    }
}

#[must_use]
fn convert_document(doc: &agy_bridge::Document) -> flm_agent::Document {
    let name = match &doc.description {
        Some(desc) if !desc.is_empty() => desc.clone(),
        Some(_) | None => doc.mime_type.clone(),
    };
    if doc.mime_type.eq_ignore_ascii_case(MIME_APPLICATION_PDF) {
        return flm_agent::Document::from_bytes(name, doc.mime_type.clone(), &doc.data);
    }
    match std::str::from_utf8(&doc.data) {
        Ok(utf8_body) => flm_agent::Document::from_text(name, utf8_body),
        Err(utf8_err) => {
            if !doc.data.is_empty() {
                return flm_agent::Document::from_bytes(name, doc.mime_type.clone(), &doc.data);
            }
            tracing::trace!(
                mime_type = %doc.mime_type,
                error = %utf8_err,
                "representing empty non-UTF-8 document payload as byte-count descriptor"
            );
            let text = format!(
                "{BINARY_DOC_PREFIX}{}{BINARY_DOC_BYTES_LABEL}{}{BRACKET_CLOSE}",
                doc.mime_type,
                doc.data.len()
            );
            flm_agent::Document::from_text(name, text)
        }
    }
}

#[must_use]
fn convert_audio(aud: &agy_bridge::Audio) -> flm_agent::sdk::Audio {
    let mut converted = flm_agent::sdk::Audio::from_bytes(&aud.data, aud.mime_type.clone());
    if let Some(ref desc) = aud.description
        && !desc.is_empty()
    {
        converted.data_description.push_str(MEDIA_DESCRIPTION_SEP);
        converted.data_description.push_str(desc);
    }
    converted
}

#[must_use]
fn convert_flm_audio(aud: &flm_agent::sdk::Audio) -> agy_bridge::Audio {
    agy_bridge::Audio {
        data: aud.bytes().to_vec(),
        mime_type: aud.mime_type.clone(),
        description: extract_media_description_suffix(&aud.data_description),
    }
}

#[must_use]
fn convert_video(vid: &agy_bridge::Video) -> flm_agent::Video {
    let mut converted = flm_agent::Video::from_bytes(&vid.data, vid.mime_type.clone());
    if let Some(ref desc) = vid.description
        && !desc.is_empty()
    {
        converted.data_description.push_str(MEDIA_DESCRIPTION_SEP);
        converted.data_description.push_str(desc);
    }
    converted
}

#[must_use]
fn convert_flm_video(vid: &flm_agent::Video) -> agy_bridge::Video {
    agy_bridge::Video {
        data: vid.bytes().to_vec(),
        mime_type: vid.mime_type.clone(),
        description: extract_media_description_suffix(&vid.data_description),
    }
}

impl crate::FlmRuntime {
    /// Converts an [`agy_bridge::Image`] into [`flm_agent::Image`] preserving exact raw bytes.
    #[must_use]
    pub fn image_to_flm(img: &agy_bridge::Image) -> flm_agent::Image {
        convert_image(img)
    }

    /// Converts an [`flm_agent::Image`] into [`agy_bridge::Image`] preserving exact raw bytes.
    #[must_use]
    pub fn image_from_flm(img: &flm_agent::Image) -> agy_bridge::Image {
        convert_flm_image(img)
    }

    /// Converts an [`agy_bridge::Audio`] into [`flm_agent::sdk::Audio`] preserving exact raw bytes.
    #[must_use]
    pub fn audio_to_flm(aud: &agy_bridge::Audio) -> flm_agent::sdk::Audio {
        convert_audio(aud)
    }

    /// Converts an [`flm_agent::sdk::Audio`] into [`agy_bridge::Audio`] preserving exact raw bytes.
    #[must_use]
    pub fn audio_from_flm(aud: &flm_agent::sdk::Audio) -> agy_bridge::Audio {
        convert_flm_audio(aud)
    }

    /// Converts an [`agy_bridge::Video`] into [`flm_agent::Video`] preserving exact raw bytes.
    #[must_use]
    pub fn video_to_flm(vid: &agy_bridge::Video) -> flm_agent::Video {
        convert_video(vid)
    }

    /// Converts an [`flm_agent::Video`] into [`agy_bridge::Video`] preserving exact raw bytes.
    #[must_use]
    pub fn video_from_flm(vid: &flm_agent::Video) -> agy_bridge::Video {
        convert_flm_video(vid)
    }
}

/// Converts [`flm_agent::AvailableTool`] metadata into [`agy_bridge::AvailableTool`].
#[must_use]
pub(crate) fn convert_available_tools(
    tools: &[flm_agent::AvailableTool],
) -> Vec<agy_bridge::AvailableTool> {
    tools
        .iter()
        .map(|tool| agy_bridge::AvailableTool {
            name: tool.name.clone(),
            description: tool.description.clone(),
            parameter_schema: tool.parameter_schema.clone(),
            source: match tool.source {
                flm_agent::ToolSource::Builtin => agy_bridge::ToolSource::Builtin,
                flm_agent::ToolSource::Custom => agy_bridge::ToolSource::Custom,
                flm_agent::ToolSource::Mcp => agy_bridge::ToolSource::Mcp,
            },
        })
        .collect()
}

/// Converts a [`flm_agent::ConversationMessage`] into [`agy_bridge::ConversationMessage`].
#[must_use]
pub(crate) fn convert_history_message(
    msg: &flm_agent::ConversationMessage,
) -> agy_bridge::ConversationMessage {
    let role = match msg.role {
        flm_agent::MessageRole::User => agy_bridge::MessageRole::User,
        flm_agent::MessageRole::Assistant => agy_bridge::MessageRole::Model,
        flm_agent::MessageRole::System => agy_bridge::MessageRole::System,
        flm_agent::MessageRole::Tool => {
            agy_bridge::MessageRole::Unknown(HISTORY_ROLE_TOOL.to_owned())
        }
    };
    let clean_content = if msg.role == flm_agent::MessageRole::Assistant
        && msg.content.contains(TOOL_CALL_TAG_PREFIX)
    {
        let (clean_text, calls) = flm_agent::parse_tool_calls(&msg.content);
        if calls.is_empty() {
            msg.content.clone()
        } else {
            clean_text
        }
    } else {
        msg.content.clone()
    };
    agy_bridge::ConversationMessage {
        role,
        content: clean_content,
    }
}

/// Converts [`flm_agent::UsageMetadata`] into [`agy_bridge::UsageMetadata`].
#[must_use]
pub(crate) fn convert_usage(usage: &flm_agent::UsageMetadata) -> agy_bridge::UsageMetadata {
    agy_bridge::UsageMetadata {
        prompt_token_count: Some(u64::from(usage.prompt_token_count)),
        cached_content_token_count: None,
        candidates_token_count: Some(u64::from(usage.candidates_token_count)),
        thoughts_token_count: Some(u64::from(usage.thoughts_token_count)),
        total_token_count: Some(u64::from(usage.total_token_count)),
        prompt_tokens_details: Vec::new(),
        cache_tokens_details: Vec::new(),
        candidates_tokens_details: Vec::new(),
        tool_use_prompt_tokens_details: Vec::new(),
        service_tier: None,
    }
}

/// Converts an [`flm_agent::sdk::Error`] into [`agy_bridge::Error`].
#[must_use]
pub(crate) fn convert_flm_error(err: flm_agent::sdk::Error) -> agy_bridge::Error {
    match err {
        flm_agent::sdk::Error::InvalidConfig { message } => {
            agy_bridge::Error::InvalidConfig { message }
        }
        flm_agent::sdk::Error::BackendError { message }
        | flm_agent::sdk::Error::ToolError { message } => {
            agy_bridge::Error::BackendError { message }
        }
        flm_agent::sdk::Error::AgentNotStarted => agy_bridge::Error::AgentNotStarted,
        flm_agent::sdk::Error::Cancelled { reason } => {
            agy_bridge::Error::BackendError { message: reason }
        }
        flm_agent::sdk::Error::Io { message } => agy_bridge::Error::Io {
            message,
            kind: std::io::ErrorKind::Other,
        },
    }
}

/// Converts an [`flm_agent::sdk::Error`] into an [`agy_bridge::streaming::StreamError`].
#[must_use]
pub(crate) fn stream_error_from_flm(
    err: &flm_agent::sdk::Error,
) -> agy_bridge::streaming::StreamError {
    let msg = match err {
        flm_agent::sdk::Error::InvalidConfig { message }
        | flm_agent::sdk::Error::BackendError { message }
        | flm_agent::sdk::Error::ToolError { message }
        | flm_agent::sdk::Error::Io { message } => message.clone(),
        flm_agent::sdk::Error::Cancelled { reason } => reason.clone(),
        flm_agent::sdk::Error::AgentNotStarted => err.to_string(),
    };
    agy_bridge::streaming::StreamError::with_http_code(msg, HTTP_STATUS_UNKNOWN)
}
