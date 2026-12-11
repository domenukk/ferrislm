#![forbid(unsafe_code)]
//! Web sandbox, messaging channel gateway, and inbound HTTP webhook FFI entrypoints (`L138.H.3`).

use flm_chat::ChatError;
use flm_config::{
    DEFAULT_HEARTBEAT_TARGET_CONVERSATION_ID, DEFAULT_WEBHOOK_SIGNATURE_HEADER, FlmConfig,
    SessionExecutionMode, WebSandboxBackendModeConfig, WebSandboxTomlConfig, WebhookEndpointConfig,
    validate_channel_sender_allowlist,
};

use super::{
    CHANNEL_ID_DISCORD, CHANNEL_ID_SLACK, CHANNEL_ID_TELEGRAM, CHANNEL_ID_WEBHOOK_CHAT,
    ChannelGatewayEntryDto, ChannelsAndWebhooksDto, HeartbeatConfigDto, PersonaMarkdownFileKind,
    WebSandboxConfigDto, WebhookEndpointEntryDto, delete_memory_vault_topic,
    get_heartbeat_config_dto, get_memory_vault_topic, install_skill_vcs_dto,
    list_memory_vault_topics, list_persona_markdown_slots, list_skills_audit_dto,
    load_workspace_flm_config, put_memory_vault_topic, remove_skill_dto, resolve_effective_workdir,
    run_heartbeat_tick_now_dto, save_persona_markdown_slot, save_workspace_flm_config,
    search_memory_vault_hybrid, set_heartbeat_config_dto,
};
use crate::state::run_boundary_sync;

fn web_sandbox_to_dto(ws: &WebSandboxTomlConfig) -> WebSandboxConfigDto {
    WebSandboxConfigDto {
        backend_mode: ws.backend_mode.as_str().to_owned(),
        cdp_endpoint: ws.cdp_endpoint.clone(),
        user_data_dir: ws.user_data_dir.clone(),
        allow_js_eval: ws.allow_js_eval,
        allow_external_navigation: ws.allow_external_navigation,
    }
}

/// Reads the `[web_sandbox]` configuration for `<workdir>` (`L138.H.3`).
///
/// # Errors
/// Returns [`ChatError`] if reading or parsing `agent.toml` fails.
#[flutter_rust_bridge::frb(ignore)]
pub fn get_web_sandbox_config_dto(
    workdir_override: Option<String>,
) -> Result<WebSandboxConfigDto, ChatError> {
    run_boundary_sync(move || {
        let used_override = workdir_override.is_some();
        let workdir = resolve_effective_workdir(workdir_override)?;
        let cfg = load_workspace_flm_config(&workdir, used_override)?;
        Ok(web_sandbox_to_dto(&cfg.web_sandbox))
    })
}

/// Updates and persists `[web_sandbox]` configuration for `<workdir>` (`L138.H.3`).
///
/// # Errors
/// Returns [`ChatError::InvalidArgument`] if `backend_mode` is unrecognized.
#[flutter_rust_bridge::frb(ignore)]
pub fn set_web_sandbox_config_dto(
    dto: WebSandboxConfigDto,
    workdir_override: Option<String>,
) -> Result<WebSandboxConfigDto, ChatError> {
    run_boundary_sync(move || {
        let mode = WebSandboxBackendModeConfig::parse_mode(&dto.backend_mode).ok_or_else(|| {
            ChatError::InvalidArgument {
                reason: format!("Invalid web_sandbox.backend_mode '{}'", dto.backend_mode),
            }
        })?;
        let used_override = workdir_override.is_some();
        let workdir = resolve_effective_workdir(workdir_override)?;
        let mut cfg = load_workspace_flm_config(&workdir, used_override)?;
        cfg.web_sandbox.backend_mode = mode;
        cfg.web_sandbox.cdp_endpoint = dto
            .cdp_endpoint
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        cfg.web_sandbox.user_data_dir = dto
            .user_data_dir
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        cfg.web_sandbox.allow_js_eval = dto.allow_js_eval;
        cfg.web_sandbox.allow_external_navigation = dto.allow_external_navigation;
        save_workspace_flm_config(&workdir, &cfg, used_override)?;
        Ok(web_sandbox_to_dto(&cfg.web_sandbox))
    })
}

fn parse_execution_mode_str(raw: &str) -> Result<SessionExecutionMode, ChatError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "standard" => Ok(SessionExecutionMode::Standard),
        "anonymous" => Ok(SessionExecutionMode::Anonymous),
        "yolo" => Ok(SessionExecutionMode::Yolo),
        "plan" | "plan_read_only" => Ok(SessionExecutionMode::PlanReadOnly),
        other => Err(ChatError::InvalidArgument {
            reason: format!("Invalid channel default_execution_mode '{other}'"),
        }),
    }
}

const fn execution_mode_to_str(mode: SessionExecutionMode) -> &'static str {
    match mode {
        SessionExecutionMode::Standard => "standard",
        SessionExecutionMode::Anonymous => "anonymous",
        SessionExecutionMode::Yolo => "yolo",
        SessionExecutionMode::PlanReadOnly => "plan",
    }
}

fn build_channels_and_webhooks_dto(cfg: &FlmConfig) -> ChannelsAndWebhooksDto {
    let channels = vec![
        ChannelGatewayEntryDto {
            channel_id: CHANNEL_ID_TELEGRAM.to_owned(),
            enabled: cfg.channels.telegram.enabled,
            bot_token_secret: cfg.channels.telegram.bot_token_secret.clone(),
            allowed_sender_ids: cfg.channels.telegram.allowed_sender_ids.clone(),
            default_execution_mode: execution_mode_to_str(
                cfg.channels.telegram.default_execution_mode,
            )
            .to_owned(),
        },
        ChannelGatewayEntryDto {
            channel_id: CHANNEL_ID_SLACK.to_owned(),
            enabled: cfg.channels.slack.enabled,
            bot_token_secret: cfg.channels.slack.bot_token_secret.clone(),
            allowed_sender_ids: cfg.channels.slack.allowed_sender_ids.clone(),
            default_execution_mode: execution_mode_to_str(
                cfg.channels.slack.default_execution_mode,
            )
            .to_owned(),
        },
        ChannelGatewayEntryDto {
            channel_id: CHANNEL_ID_DISCORD.to_owned(),
            enabled: cfg.channels.discord.enabled,
            bot_token_secret: cfg.channels.discord.bot_token_secret.clone(),
            allowed_sender_ids: cfg.channels.discord.allowed_sender_ids.clone(),
            default_execution_mode: execution_mode_to_str(
                cfg.channels.discord.default_execution_mode,
            )
            .to_owned(),
        },
        ChannelGatewayEntryDto {
            channel_id: CHANNEL_ID_WEBHOOK_CHAT.to_owned(),
            enabled: cfg.channels.webhook_chat.enabled,
            bot_token_secret: cfg.channels.webhook_chat.secret_key_name.clone(),
            allowed_sender_ids: cfg.channels.webhook_chat.allowed_sender_ids.clone(),
            default_execution_mode: execution_mode_to_str(
                cfg.channels.webhook_chat.default_execution_mode,
            )
            .to_owned(),
        },
    ];
    let webhooks = cfg
        .webhooks
        .iter()
        .map(|(hook_id, wh)| WebhookEndpointEntryDto {
            hook_id: hook_id.clone(),
            secret_key_name: wh.secret_key_name.clone(),
            signature_header: wh.signature_header.clone(),
            target_conversation_id: wh.target_conversation_id.clone(),
            allowed_tools_override: wh.allowed_tools_override.clone().unwrap_or_else(Vec::new),
        })
        .collect();
    ChannelsAndWebhooksDto { channels, webhooks }
}

/// Reads all configured `[channels]` gateways and `[webhooks.<hook_id>]` endpoints for `<workdir>` (`L138.H.3`).
///
/// # Errors
/// Returns [`ChatError`] if reading or parsing `agent.toml` fails.
#[flutter_rust_bridge::frb(ignore)]
pub fn get_channels_and_webhooks_dto(
    workdir_override: Option<String>,
) -> Result<ChannelsAndWebhooksDto, ChatError> {
    run_boundary_sync(move || {
        let used_override = workdir_override.is_some();
        let workdir = resolve_effective_workdir(workdir_override)?;
        let cfg = load_workspace_flm_config(&workdir, used_override)?;
        Ok(build_channels_and_webhooks_dto(&cfg))
    })
}

/// Updates a messaging channel gateway under `[channels.<channel_id>]`, enforcing non-empty
/// `allowed_sender_ids` whenever `dto.enabled` is `true` (`L138.H.3`).
///
/// # Errors
/// Returns [`ChatError::InvalidArgument`] if `dto.enabled` is `true` and `allowed_sender_ids` is empty,
/// or if `channel_id` / `default_execution_mode` is invalid.
#[flutter_rust_bridge::frb(ignore)]
pub fn set_channel_gateway_dto(
    dto: ChannelGatewayEntryDto,
    workdir_override: Option<String>,
) -> Result<ChannelGatewayEntryDto, ChatError> {
    run_boundary_sync(move || {
        let channel_id = dto.channel_id.trim().to_ascii_lowercase();
        if channel_id.is_empty() {
            return Err(ChatError::InvalidArgument {
                reason: "channel_id must not be empty".to_owned(),
            });
        }
        let clean_allowlist: Vec<String> = dto
            .allowed_sender_ids
            .iter()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .collect();
        if dto.enabled {
            validate_channel_sender_allowlist(&channel_id, &clean_allowlist).map_err(|err| {
                ChatError::InvalidArgument {
                    reason: err.to_string(),
                }
            })?;
        }
        let exec_mode = parse_execution_mode_str(&dto.default_execution_mode)?;
        let used_override = workdir_override.is_some();
        let workdir = resolve_effective_workdir(workdir_override)?;
        let mut cfg = load_workspace_flm_config(&workdir, used_override)?;

        match channel_id.as_str() {
            CHANNEL_ID_TELEGRAM => {
                cfg.channels.telegram.enabled = dto.enabled;
                cfg.channels.telegram.bot_token_secret = dto.bot_token_secret.trim().to_owned();
                cfg.channels
                    .telegram
                    .allowed_sender_ids
                    .clone_from(&clean_allowlist);
                cfg.channels.telegram.default_execution_mode = exec_mode;
            }
            CHANNEL_ID_SLACK => {
                cfg.channels.slack.enabled = dto.enabled;
                cfg.channels.slack.bot_token_secret = dto.bot_token_secret.trim().to_owned();
                cfg.channels
                    .slack
                    .allowed_sender_ids
                    .clone_from(&clean_allowlist);
                cfg.channels.slack.default_execution_mode = exec_mode;
            }
            CHANNEL_ID_DISCORD => {
                cfg.channels.discord.enabled = dto.enabled;
                cfg.channels.discord.bot_token_secret = dto.bot_token_secret.trim().to_owned();
                cfg.channels
                    .discord
                    .allowed_sender_ids
                    .clone_from(&clean_allowlist);
                cfg.channels.discord.default_execution_mode = exec_mode;
            }
            CHANNEL_ID_WEBHOOK_CHAT => {
                cfg.channels.webhook_chat.enabled = dto.enabled;
                cfg.channels.webhook_chat.secret_key_name = dto.bot_token_secret.trim().to_owned();
                cfg.channels
                    .webhook_chat
                    .allowed_sender_ids
                    .clone_from(&clean_allowlist);
                cfg.channels.webhook_chat.default_execution_mode = exec_mode;
            }
            other => {
                return Err(ChatError::InvalidArgument {
                    reason: format!(
                        "Unsupported channel_id '{other}' (expected telegram, slack, discord, or webhook_chat)"
                    ),
                });
            }
        }

        save_workspace_flm_config(&workdir, &cfg, used_override)?;
        Ok(ChannelGatewayEntryDto {
            channel_id,
            enabled: dto.enabled,
            bot_token_secret: dto.bot_token_secret.trim().to_owned(),
            allowed_sender_ids: clean_allowlist,
            default_execution_mode: execution_mode_to_str(exec_mode).to_owned(),
        })
    })
}

/// Creates or updates an inbound HTTP webhook endpoint under `[webhooks.<hook_id>]` (`L138.H.3`).
///
/// # Errors
/// Returns [`ChatError::InvalidArgument`] if `hook_id` or `secret_key_name` is empty.
#[flutter_rust_bridge::frb(ignore)]
pub fn upsert_webhook_endpoint_dto(
    dto: WebhookEndpointEntryDto,
    workdir_override: Option<String>,
) -> Result<WebhookEndpointEntryDto, ChatError> {
    run_boundary_sync(move || {
        let hook_id = dto.hook_id.trim().to_owned();
        if hook_id.is_empty() {
            return Err(ChatError::InvalidArgument {
                reason: "webhook hook_id must not be empty".to_owned(),
            });
        }
        let secret_key_name = dto.secret_key_name.trim().to_owned();
        if secret_key_name.is_empty() {
            return Err(ChatError::InvalidArgument {
                reason: format!("webhooks.{hook_id}.secret_key_name must not be empty"),
            });
        }
        let signature_header = if dto.signature_header.trim().is_empty() {
            DEFAULT_WEBHOOK_SIGNATURE_HEADER.to_owned()
        } else {
            dto.signature_header.trim().to_owned()
        };
        let target_conversation_id = if dto.target_conversation_id.trim().is_empty() {
            DEFAULT_HEARTBEAT_TARGET_CONVERSATION_ID.to_owned()
        } else {
            dto.target_conversation_id.trim().to_owned()
        };
        let clean_tools: Vec<String> = dto
            .allowed_tools_override
            .iter()
            .map(|t| t.trim().to_owned())
            .filter(|t| !t.is_empty())
            .collect();

        let used_override = workdir_override.is_some();
        let workdir = resolve_effective_workdir(workdir_override)?;
        let mut cfg = load_workspace_flm_config(&workdir, used_override)?;

        let endpoint_cfg = WebhookEndpointConfig {
            enabled: true,
            auth: None,
            secret_key_name: secret_key_name.clone(),
            signature_header: signature_header.clone(),
            target_conversation_id: target_conversation_id.clone(),
            allowed_tools_override: (!clean_tools.is_empty()).then_some(clean_tools.clone()),
        };
        cfg.webhooks.insert(hook_id.clone(), endpoint_cfg);
        save_workspace_flm_config(&workdir, &cfg, used_override)?;

        Ok(WebhookEndpointEntryDto {
            hook_id,
            secret_key_name,
            signature_header,
            target_conversation_id,
            allowed_tools_override: clean_tools,
        })
    })
}

/// Removes an inbound HTTP webhook endpoint from `[webhooks.<hook_id>]` (`L138.H.3`).
///
/// # Errors
/// Returns [`ChatError::InvalidArgument`] if `hook_id` is empty.
#[flutter_rust_bridge::frb(ignore)]
pub fn remove_webhook_endpoint_dto(
    hook_id: String,
    workdir_override: Option<String>,
) -> Result<bool, ChatError> {
    run_boundary_sync(move || {
        let trimmed = hook_id.trim();
        if trimmed.is_empty() {
            return Err(ChatError::InvalidArgument {
                reason: "webhook hook_id must not be empty".to_owned(),
            });
        }
        let used_override = workdir_override.is_some();
        let workdir = resolve_effective_workdir(workdir_override)?;
        let mut cfg = load_workspace_flm_config(&workdir, used_override)?;
        let removed = cfg.webhooks.remove(trimmed).is_some();
        if removed {
            save_workspace_flm_config(&workdir, &cfg, used_override)?;
        }
        Ok(removed)
    })
}

/// JSON-serialized personal assistant RPC request tunneled over FFI (`L138.H.2` & `L138.H.3`).
#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum PersonalAssistantRpcRequest {
    /// Lists all memory vault topics in `.flm/memory/`.
    ListMemoryVaultTopics {
        /// Optional workspace directory override.
        workdir_override: Option<String>,
    },
    /// Fetches a single memory vault topic by `key`.
    GetMemoryVaultTopic {
        /// Topic key.
        key: String,
        /// Optional workspace directory override.
        workdir_override: Option<String>,
    },
    /// Creates or updates a sanitized memory vault topic.
    PutMemoryVaultTopic {
        /// Topic key.
        key: String,
        /// Markdown body content.
        content: String,
        /// Frontmatter description.
        description: String,
        /// Frontmatter tags.
        tags: Vec<String>,
        /// Optional workspace directory override.
        workdir_override: Option<String>,
    },
    /// Deletes a memory vault topic by `key`.
    DeleteMemoryVaultTopic {
        /// Topic key.
        key: String,
        /// Optional workspace directory override.
        workdir_override: Option<String>,
    },
    /// Runs hybrid BM25 + semantic RRF search across `.flm/memory/`.
    SearchMemoryVaultHybrid {
        /// Search query.
        query: String,
        /// Maximum number of hits.
        limit: usize,
        /// Optional workspace directory override.
        workdir_override: Option<String>,
    },
    /// Lists the three persona markdown slots (`SOUL.md`, `USER.md`, `MEMORY.md`).
    ListPersonaMarkdownSlots {
        /// Optional workspace directory override.
        workdir_override: Option<String>,
    },
    /// Saves and sanitizes a persona markdown slot.
    SavePersonaMarkdownSlot {
        /// Persona markdown file kind.
        kind: PersonaMarkdownFileKind,
        /// Raw markdown content.
        content: String,
        /// Optional workspace directory override.
        workdir_override: Option<String>,
    },
    /// Reads `[heartbeat]` configuration.
    GetHeartbeatConfigDto {
        /// Optional workspace directory override.
        workdir_override: Option<String>,
    },
    /// Updates `[heartbeat]` configuration.
    SetHeartbeatConfigDto {
        /// Updated heartbeat configuration DTO.
        dto: HeartbeatConfigDto,
        /// Optional workspace directory override.
        workdir_override: Option<String>,
    },
    /// Runs an on-demand Stage 0/Stage 1 heartbeat tick.
    RunHeartbeatTickNowDto {
        /// Current UTC hour (`0..24`).
        hour_utc: u8,
        /// Current UTC minute (`0..60`).
        minute_utc: u8,
        /// Optional workspace directory override.
        workdir_override: Option<String>,
    },
    /// Lists discovered skills with eligibility audit.
    ListSkillsAuditDto {
        /// Optional workspace directory override.
        workdir_override: Option<String>,
    },
    /// Installs a skill from VCS or local path.
    InstallSkillVcsDto {
        /// Repository URL or local directory path.
        repo_or_path: String,
        /// Optional subpath inside repository.
        subpath: Option<String>,
        /// Whether to install into global skills directory.
        global: bool,
        /// Optional workspace directory override.
        workdir_override: Option<String>,
    },
    /// Removes an installed skill by `name`.
    RemoveSkillDto {
        /// Skill name.
        name: String,
        /// Whether to remove from global skills directory.
        global: bool,
        /// Optional workspace directory override.
        workdir_override: Option<String>,
    },
    /// Reads `[web_sandbox]` configuration.
    GetWebSandboxConfigDto {
        /// Optional workspace directory override.
        workdir_override: Option<String>,
    },
    /// Updates `[web_sandbox]` configuration.
    SetWebSandboxConfigDto {
        /// Updated web sandbox configuration DTO.
        dto: WebSandboxConfigDto,
        /// Optional workspace directory override.
        workdir_override: Option<String>,
    },
    /// Reads `[channels]` and `[webhooks]` configuration.
    GetChannelsAndWebhooksDto {
        /// Optional workspace directory override.
        workdir_override: Option<String>,
    },
    /// Updates a `[channels.<channel_id>]` gateway entry.
    SetChannelGatewayDto {
        /// Updated channel gateway DTO.
        dto: ChannelGatewayEntryDto,
        /// Optional workspace directory override.
        workdir_override: Option<String>,
    },
    /// Creates or updates a `[webhooks.<hook_id>]` endpoint entry.
    UpsertWebhookEndpointDto {
        /// Webhook endpoint DTO.
        dto: WebhookEndpointEntryDto,
        /// Optional workspace directory override.
        workdir_override: Option<String>,
    },
    /// Removes a `[webhooks.<hook_id>]` endpoint entry.
    RemoveWebhookEndpointDto {
        /// Webhook endpoint identifier.
        hook_id: String,
        /// Optional workspace directory override.
        workdir_override: Option<String>,
    },
}

fn to_rpc_json<T: serde::Serialize>(res: Result<T, ChatError>) -> Result<String, String> {
    let val = res.map_err(|e| e.to_string())?;
    serde_json::to_string(&val).map_err(|e| e.to_string())
}

/// Dispatches a JSON-encoded [`PersonalAssistantRpcRequest`] across the FFI boundary (`L138.H.2` & `L138.H.3`).
///
/// # Errors
/// Returns an error string if the request payload cannot be parsed or if the underlying operation fails.
#[flutter_rust_bridge::frb(ignore)]
pub fn handle_personal_assistant_rpc_json(payload: &str) -> Result<String, String> {
    let req: PersonalAssistantRpcRequest = serde_json::from_str(payload)
        .map_err(|err| format!("invalid PersonalAssistantRpcRequest: {err}"))?;
    match req {
        PersonalAssistantRpcRequest::ListMemoryVaultTopics { workdir_override } => {
            to_rpc_json(list_memory_vault_topics(workdir_override))
        }
        PersonalAssistantRpcRequest::GetMemoryVaultTopic {
            key,
            workdir_override,
        } => to_rpc_json(get_memory_vault_topic(key, workdir_override)),
        PersonalAssistantRpcRequest::PutMemoryVaultTopic {
            key,
            content,
            description,
            tags,
            workdir_override,
        } => to_rpc_json(put_memory_vault_topic(
            key,
            content,
            description,
            tags,
            workdir_override,
        )),
        PersonalAssistantRpcRequest::DeleteMemoryVaultTopic {
            key,
            workdir_override,
        } => to_rpc_json(delete_memory_vault_topic(key, workdir_override)),
        PersonalAssistantRpcRequest::SearchMemoryVaultHybrid {
            query,
            limit,
            workdir_override,
        } => to_rpc_json(search_memory_vault_hybrid(query, limit, workdir_override)),
        PersonalAssistantRpcRequest::ListPersonaMarkdownSlots { workdir_override } => {
            to_rpc_json(list_persona_markdown_slots(workdir_override))
        }
        PersonalAssistantRpcRequest::SavePersonaMarkdownSlot {
            kind,
            content,
            workdir_override,
        } => to_rpc_json(save_persona_markdown_slot(kind, content, workdir_override)),
        PersonalAssistantRpcRequest::GetHeartbeatConfigDto { workdir_override } => {
            to_rpc_json(get_heartbeat_config_dto(workdir_override))
        }
        PersonalAssistantRpcRequest::SetHeartbeatConfigDto {
            dto,
            workdir_override,
        } => to_rpc_json(set_heartbeat_config_dto(dto, workdir_override)),
        PersonalAssistantRpcRequest::RunHeartbeatTickNowDto {
            hour_utc,
            minute_utc,
            workdir_override,
        } => to_rpc_json(run_heartbeat_tick_now_dto(
            hour_utc,
            minute_utc,
            workdir_override,
        )),
        PersonalAssistantRpcRequest::ListSkillsAuditDto { workdir_override } => {
            to_rpc_json(list_skills_audit_dto(workdir_override))
        }
        PersonalAssistantRpcRequest::InstallSkillVcsDto {
            repo_or_path,
            subpath,
            global,
            workdir_override,
        } => to_rpc_json(install_skill_vcs_dto(
            repo_or_path,
            subpath,
            global,
            workdir_override,
        )),
        PersonalAssistantRpcRequest::RemoveSkillDto {
            name,
            global,
            workdir_override,
        } => to_rpc_json(remove_skill_dto(name, global, workdir_override)),
        PersonalAssistantRpcRequest::GetWebSandboxConfigDto { workdir_override } => {
            to_rpc_json(get_web_sandbox_config_dto(workdir_override))
        }
        PersonalAssistantRpcRequest::SetWebSandboxConfigDto {
            dto,
            workdir_override,
        } => to_rpc_json(set_web_sandbox_config_dto(dto, workdir_override)),
        PersonalAssistantRpcRequest::GetChannelsAndWebhooksDto { workdir_override } => {
            to_rpc_json(get_channels_and_webhooks_dto(workdir_override))
        }
        PersonalAssistantRpcRequest::SetChannelGatewayDto {
            dto,
            workdir_override,
        } => to_rpc_json(set_channel_gateway_dto(dto, workdir_override)),
        PersonalAssistantRpcRequest::UpsertWebhookEndpointDto {
            dto,
            workdir_override,
        } => to_rpc_json(upsert_webhook_endpoint_dto(dto, workdir_override)),
        PersonalAssistantRpcRequest::RemoveWebhookEndpointDto {
            hook_id,
            workdir_override,
        } => to_rpc_json(remove_webhook_endpoint_dto(hook_id, workdir_override)),
    }
}
