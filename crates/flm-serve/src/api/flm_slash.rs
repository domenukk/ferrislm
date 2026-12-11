//! Remote slash command (`POST /v1/flm/slash`) and conversation fork (`POST /v1/flm/conversations/{id}/fork`)
//! endpoints for `flm-serve`.

#![forbid(unsafe_code)]

use std::sync::Arc;

use axum::{extract::State, response::Json};

use crate::state::AppState;

/// Request payload for `POST /v1/flm/conversations/{id}/fork` (`L158.B.1`).
#[derive(Debug, Clone, Default, serde::Deserialize, serde::Serialize)]
pub struct ForkConversationRequest {
    /// Optional message ID to fork from (defaults to cursor).
    #[serde(default)]
    pub from_message_id: Option<String>,
    /// Optional title for the forked conversation.
    #[serde(default)]
    pub title: Option<String>,
}

/// Response payload from `POST /v1/flm/conversations/{id}/fork` (`L158.B.1`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ForkConversationResponse {
    /// Identifier of the created child conversation.
    pub forked_conversation_id: String,
    /// Parent conversation identifier.
    pub parent_conversation_id: String,
    /// Title of the forked conversation.
    pub title: String,
    /// Number of prefix tokens reused via copy-on-write radix prefix cache.
    pub shared_prefix_tokens: usize,
    /// Timestamp of creation in seconds since UNIX epoch.
    pub created_at: u64,
}

/// Handles `POST /v1/flm/conversations/{id}/fork` (`L158.B.1`).
///
/// # Errors
/// Returns [` crate::error::ApiError`] if the trajectory store is not attached, IDs are invalid,
/// or conversation forking fails.
pub async fn handle_fork_conversation(
    State(state): State<Arc<AppState>>,
    client_ext: Option<axum::Extension<crate::auth_keys::AuthenticatedClient>>,
    axum::extract::Path(id): axum::extract::Path<String>,
    Json(payload): Json<ForkConversationRequest>,
) -> Result<(http::StatusCode, Json<ForkConversationResponse>), crate::error::ApiError> {
    let crate::state::TrajectoryStoreAttachment::Attached(app) = &state.trajectory_store else {
        return Err(crate::error::ApiError::not_implemented(
            "Trajectory store is not attached; conversation forking is unavailable",
        ));
    };

    let conv_id = flm_chat::ConversationId::try_from(id.as_str()).map_err(|err| {
        crate::error::ApiError::bad_request(format!("invalid conversation id: {err}"))
    })?;
    let active_tenant =
        crate::api::trajectory::resolve_trajectory_tenant_scope(&state, client_ext.as_ref());
    if let Some(ref tenant) = active_tenant {
        crate::api::trajectory::verify_conversation_owned_by_tenant(
            &state,
            app.store_dir(),
            conv_id.as_str(),
            tenant,
        )
        .await?;
    }

    let from_msg_id = payload
        .from_message_id
        .as_deref()
        .map(flm_chat::MessageId::try_from)
        .transpose()
        .map_err(|err| crate::error::ApiError::bad_request(format!("invalid message id: {err}")))?;

    let tree = app
        .fork_conversation(&conv_id, from_msg_id, payload.title)
        .await
        .map_err(|err| {
            crate::error::ApiError::internal(
                format!("fork failed: {err}"),
                crate::names::ERROR_TYPE_SERVER,
            )
        })?;
    if let Some(ref tenant) = active_tenant {
        crate::api::trajectory::claim_conversation_for_tenant(
            &state,
            tree.conversation_id.as_str(),
            tenant,
        )
        .await?;
    }

    let resp = ForkConversationResponse {
        forked_conversation_id: tree.conversation_id.to_string(),
        parent_conversation_id: id,
        title: tree.title,
        shared_prefix_tokens: match tree.shared_kv_prefix_tokens.as_ref() {
            Some(&val) => val,
            None => 0,
        },
        created_at: tree.created_at,
    };
    Ok((http::StatusCode::CREATED, Json(resp)))
}

/// Request payload for `POST /v1/flm/slash`.
#[derive(Debug, Clone, Default, serde::Deserialize, serde::Serialize)]
pub struct SlashCommandRequest {
    /// Target conversation identifier.
    #[serde(default)]
    pub conversation_id: String,
    /// Slash command string (e.g. `"/status"`, `"/think on"`, `"/clear"`).
    #[serde(default)]
    pub command: String,
}

/// Strongly-typed tagged-union response for `POST /v1/flm/slash`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RemoteSlashCommandOutcomeDto {
    /// Opened a forked child side conversation via `/side`.
    SideOpened {
        /// Child conversation identifier.
        child_conversation_id: String,
        /// Pinned parent conversation identifier.
        parent_conversation_id: String,
        /// Number of shared prefix tokens reused.
        reused_prefix_tokens: usize,
        /// Optional initial prompt executed in the side thread.
        initial_prompt: Option<String>,
    },
    /// Ephemeral `/btw` side query answer.
    BtwAnswered {
        /// Original question string.
        question: String,
        /// Synthesized answer text.
        answer: String,
        /// Number of parent prefix tokens reused.
        reused_prefix_tokens: usize,
        /// Number of history tokens re-prefilled.
        reprefilled_history_tokens: usize,
    },
    /// Cloned a background session via `/fork`.
    Forked {
        /// New independent conversation identifier.
        new_conversation_id: String,
        /// Source conversation identifier.
        source_conversation_id: String,
        /// Shared prefix tokens reused.
        reused_prefix_tokens: usize,
        /// Optional initial prompt executed in the forked session.
        initial_prompt: Option<String>,
    },
    /// Created an in-place named branch.
    Branched {
        /// Allocated branch identifier.
        branch_id: String,
        /// Human-readable branch name.
        branch_name: String,
        /// Shared prefix tokens reused.
        reused_prefix_tokens: usize,
    },
    /// Toggled read-only `/plan` mode or approved the active plan.
    PlanModeChanged {
        /// True when plan mode is enabled.
        enabled: bool,
        /// True when `/plan approve` promoted the plan.
        approved: bool,
    },
    /// Thinking mode was changed via `/think`.
    ThinkingChanged {
        /// Canonical thinking mode string (`"on"`, `"off"`, `"auto"`, `"compact"`).
        mode: String,
    },
    /// Switched active model via `/model`.
    ModelSwitched {
        /// Target model identifier.
        model_id: String,
    },
    /// Cleared conversation message nodes via `/clear`.
    Clear,
    /// Undid recent message(s) via `/undo`.
    Undone {
        /// Number of messages undone.
        message_count: usize,
    },
    /// Rewound conversation/code state via `/rewind`.
    Rewound {
        /// Number of turns rewound.
        turns: usize,
        /// Canonical rewind mode string.
        mode: String,
        /// Target node identifier after rewind.
        target_node_id: String,
        /// Number of restored workspace files.
        restored_files_count: usize,
        /// Human-readable summary markdown.
        summary: String,
    },
    /// Formatted markdown message output for chat/system banner display.
    Message {
        /// Markdown message text.
        text: String,
    },
}

impl From<flm_chat::SlashCommandOutcome> for RemoteSlashCommandOutcomeDto {
    fn from(outcome: flm_chat::SlashCommandOutcome) -> Self {
        match outcome {
            flm_chat::SlashCommandOutcome::SideOpened {
                child_conversation_id,
                parent_conversation_id,
                reused_prefix_tokens,
                initial_prompt,
            } => Self::SideOpened {
                child_conversation_id: child_conversation_id.to_string(),
                parent_conversation_id: parent_conversation_id.to_string(),
                reused_prefix_tokens,
                initial_prompt,
            },
            flm_chat::SlashCommandOutcome::BtwAnswer {
                question,
                answer,
                reused_prefix_tokens,
                reprefilled_history_tokens,
            } => Self::BtwAnswered {
                question,
                answer,
                reused_prefix_tokens,
                reprefilled_history_tokens,
            },
            flm_chat::SlashCommandOutcome::Forked {
                forked_conversation_id,
                source_conversation_id,
                reused_prefix_tokens,
                initial_prompt,
            } => Self::Forked {
                new_conversation_id: forked_conversation_id.to_string(),
                source_conversation_id: source_conversation_id.to_string(),
                reused_prefix_tokens,
                initial_prompt,
            },
            flm_chat::SlashCommandOutcome::Branched {
                branch_id,
                branch_name,
                reused_prefix_tokens,
            } => Self::Branched {
                branch_id,
                branch_name,
                reused_prefix_tokens,
            },
            flm_chat::SlashCommandOutcome::PlanModeChanged { enabled, approved } => {
                Self::PlanModeChanged { enabled, approved }
            }
            flm_chat::SlashCommandOutcome::ThinkingChanged { mode } => Self::ThinkingChanged {
                mode: format!("{mode:?}").to_ascii_lowercase(),
            },
            flm_chat::SlashCommandOutcome::ModelSwitched { model_id } => {
                Self::ModelSwitched { model_id }
            }
            flm_chat::SlashCommandOutcome::Clear => Self::Clear,
            flm_chat::SlashCommandOutcome::Undone { message_count } => {
                Self::Undone { message_count }
            }
            flm_chat::SlashCommandOutcome::Message(text) => {
                if let Some(env) = flm_chat::rewind::RewindOutcome::decode_outcome_markdown(&text) {
                    Self::Rewound {
                        turns: env.turns,
                        mode: env.mode,
                        target_node_id: env.new_cursor.unwrap_or_else(String::new),
                        restored_files_count: env.restored_files.len(),
                        summary: env.summary,
                    }
                } else {
                    Self::Message { text }
                }
            }
            other => Self::Message {
                text: other.to_display_markdown(),
            },
        }
    }
}

const SLASH_CMD_CLEAR: &str = "/clear";
const SLASH_CMD_UNDO: &str = "/undo";
const SLASH_CMD_CHECKPOINT: &str = "/checkpoint";
const SLASH_CMD_THINK: &str = "/think";
const SLASH_CMD_PLAN: &str = "/plan";
const SLASH_CMD_MODEL: &str = "/model";
const SLASH_CMD_MODELS: &str = "/models";
const SLASH_CMD_BRANCH: &str = "/branch";
const SLASH_CMD_SIDE: &str = "/side";
const SLASH_CMD_FORK: &str = "/fork";
const SLASH_CMD_BTW: &str = "/btw";
const SLASH_CMD_STATUS: &str = "/status";
const SLASH_CMD_STATS: &str = "/stats";
const DEFAULT_THINK_MODE: &str = "auto";
const PLAN_ARG_APPROVE: &str = "approve";
const PLAN_ARG_ON: &str = "on";
const PLAN_ARG_TRUE: &str = "true";
const DEFAULT_BRANCH_NAME: &str = "branch-1";

fn evaluate_stateless_slash_command(
    state: &AppState,
    conv_id: &str,
    cmd: &str,
) -> RemoteSlashCommandOutcomeDto {
    let trimmed = cmd.trim();
    let mut parts = trimmed.split_whitespace();
    let head = parts.next().unwrap_or("").to_ascii_lowercase();
    let rest = parts.collect::<Vec<_>>().join(" ");
    match head.as_str() {
        SLASH_CMD_CLEAR => RemoteSlashCommandOutcomeDto::Clear,
        SLASH_CMD_UNDO | SLASH_CMD_CHECKPOINT => {
            RemoteSlashCommandOutcomeDto::Undone { message_count: 1 }
        }
        SLASH_CMD_THINK => RemoteSlashCommandOutcomeDto::ThinkingChanged {
            mode: if rest.is_empty() {
                DEFAULT_THINK_MODE.to_owned()
            } else {
                rest.to_ascii_lowercase()
            },
        },
        SLASH_CMD_PLAN => {
            let lower = rest.to_ascii_lowercase();
            if lower == PLAN_ARG_APPROVE {
                RemoteSlashCommandOutcomeDto::PlanModeChanged {
                    enabled: false,
                    approved: true,
                }
            } else {
                let enabled = lower.is_empty() || lower == PLAN_ARG_ON || lower == PLAN_ARG_TRUE;
                RemoteSlashCommandOutcomeDto::PlanModeChanged {
                    enabled,
                    approved: false,
                }
            }
        }
        SLASH_CMD_MODEL | SLASH_CMD_MODELS => RemoteSlashCommandOutcomeDto::ModelSwitched {
            model_id: if rest.is_empty() {
                state.backend.model_name().to_owned()
            } else {
                rest
            },
        },
        SLASH_CMD_BRANCH => {
            let name = if rest.is_empty() {
                DEFAULT_BRANCH_NAME.to_owned()
            } else {
                rest
            };
            RemoteSlashCommandOutcomeDto::Branched {
                branch_id: format!("branch_{name}"),
                branch_name: name,
                reused_prefix_tokens: 0,
            }
        }
        SLASH_CMD_SIDE => RemoteSlashCommandOutcomeDto::SideOpened {
            child_conversation_id: format!("side_{conv_id}"),
            parent_conversation_id: conv_id.to_owned(),
            reused_prefix_tokens: 0,
            initial_prompt: (!rest.is_empty()).then_some(rest),
        },
        SLASH_CMD_FORK => RemoteSlashCommandOutcomeDto::Forked {
            new_conversation_id: format!("fork_{conv_id}"),
            source_conversation_id: conv_id.to_owned(),
            reused_prefix_tokens: 0,
            initial_prompt: (!rest.is_empty()).then_some(rest),
        },
        SLASH_CMD_BTW => RemoteSlashCommandOutcomeDto::BtwAnswered {
            question: rest.clone(),
            answer: format!("Server answer ({}) for: {rest}", state.backend.model_name()),
            reused_prefix_tokens: 0,
            reprefilled_history_tokens: 0,
        },
        SLASH_CMD_STATUS | SLASH_CMD_STATS => RemoteSlashCommandOutcomeDto::Message {
            text: format!(
                "### Session Status\n- **Conversation:** `{conv_id}`\n- **Model:** `{}`\n- **Active Requests:** {}\n- **Runtime:** Ready",
                state.backend.model_name(),
                state.active_requests_count()
            ),
        },
        _ => RemoteSlashCommandOutcomeDto::Message {
            text: format!("Executed `{trimmed}` on `{}`.", state.backend.model_name()),
        },
    }
}

fn is_allowed_remote_session_slash_head(head_lower: &str) -> bool {
    matches!(
        head_lower,
        "/status"
            | "/stats"
            | "/clear"
            | "/undo"
            | "/think"
            | "/plan"
            | "/model"
            | "/branch"
            | "/prompts"
            | "/context"
            | "/cost"
            | "/help"
    )
}

/// Handle `POST /v1/flm/slash` requests from remote clients (`RemoteBackendService`).
///
/// # Errors
/// Returns [`crate::error::ApiError::Forbidden`] if an authenticated tenant targets another
/// tenant's conversation (`[P1-2]`).
pub async fn handle_slash_command(
    State(state): State<Arc<AppState>>,
    client: Option<axum::Extension<crate::auth_keys::AuthenticatedClient>>,
    Json(payload): Json<SlashCommandRequest>,
) -> Result<Json<RemoteSlashCommandOutcomeDto>, crate::error::ApiError> {
    let trimmed = payload.command.trim();
    let head_raw = trimmed.split_whitespace().next().unwrap_or("");
    let head_lower = head_raw.to_ascii_lowercase();

    let client_ref = client.as_ref().map(|axum::Extension(c)| c);
    let active_tenant =
        crate::api::trajectory::resolve_trajectory_tenant_scope(&state, client.as_ref());
    let raw_conv_id = payload.conversation_id.trim();
    if let Some(ref tenant) = active_tenant
        && !raw_conv_id.is_empty()
    {
        if let crate::state::TrajectoryStoreAttachment::Attached(ref app) = state.trajectory_store {
            crate::api::trajectory::verify_conversation_owned_by_tenant(
                &state,
                app.store_dir(),
                raw_conv_id,
                tenant,
            )
            .await
            .map_err(|_unowned| {
                crate::error::ApiError::forbidden(format!(
                    "Conversation '{raw_conv_id}' belongs to another authenticated tenant"
                ))
            })?;
        } else if crate::api::trajectory::has_foreign_tenant_prefix(raw_conv_id, tenant) {
            return Err(crate::error::ApiError::forbidden(format!(
                "Conversation '{raw_conv_id}' belongs to another authenticated tenant"
            )));
        }
    }

    if head_lower == "/run" {
        if !crate::api::flm::client_allows_mcp_or_scripts(&state, client_ref) {
            return Ok(Json(RemoteSlashCommandOutcomeDto::Message {
                text: "Error: API key policy (`allow_mcp = false`) forbids `/run` execution."
                    .to_owned(),
            }));
        }
        let Some(root) = crate::api::flm::effective_workspace_root(&state) else {
            return Ok(Json(RemoteSlashCommandOutcomeDto::Message {
                text: "Error: `/run` is disabled on `/v1/flm/slash` unless `workspace_root` is explicitly configured."
                    .to_owned(),
            }));
        };
        let code = trimmed.get(head_raw.len()..).map_or("", str::trim);
        if code.is_empty() {
            return Ok(Json(RemoteSlashCommandOutcomeDto::Message {
                text: "Error: `/run` requires non-empty Python code.".to_owned(),
            }));
        }
        let est_prompt_tokens = code.len().div_ceil(4).max(1);
        let (_max_toks, mut budget_reservation) = match state.authorize_and_reserve_model_quota(
            client_ref,
            None,
            est_prompt_tokens,
            state.config.default_max_tokens,
        ) {
            Ok(pair) => pair,
            Err(api_err) => {
                return Ok(Json(RemoteSlashCommandOutcomeDto::Message {
                    text: format!("Error: `/run` rejected by quota/model policy: {api_err}"),
                }));
            }
        };
        let outcome_msg = match flm_agent::tools::FsSandbox::new(&root) {
            Ok(sandbox) => {
                let mut policy = flm_agent::Policy::default_desktop();
                policy.set_active_workspace(Some(root));
                policy.auto_approve.insert(flm_agent::Permission::Pure);
                policy.auto_approve.insert(flm_agent::Permission::ReadLocal);
                let py_tool = flm_agent::tools::PythonTool::new()
                    .with_policy(policy)
                    .with_sandbox(&sandbox)
                    .with_inference_backend(resolve_script_agent_backend(&state));
                match serde_json::to_value(PythonRunToolArgs { code }) {
                    Ok(args) => match flm_agent::Tool::execute(&py_tool, &args).await {
                        Ok(val) => {
                            match serde_json::from_value::<crate::api::flm::RunScriptResponse>(val)
                            {
                                Ok(parsed) => {
                                    let result_str = parsed.result.map_or_else(String::new, |r| {
                                        if r.is_null() {
                                            String::new()
                                        } else {
                                            r.to_string()
                                        }
                                    });
                                    if parsed.stdout.is_empty() {
                                        result_str
                                    } else if result_str.is_empty() {
                                        parsed.stdout
                                    } else {
                                        format!("{}\n{result_str}", parsed.stdout)
                                    }
                                }
                                Err(err) => {
                                    format!("Error decoding `/run` response payload: {err}")
                                }
                            }
                        }
                        Err(err) => format!("Error executing `/run`: {err}"),
                    },
                    Err(err) => format!("Error serializing `/run` arguments: {err}"),
                }
            }
            Err(err) => format!("Failed initializing sandbox for `/run`: {err}"),
        };
        if let Some(ref mut reservation) = budget_reservation {
            let committed = reservation.commit_actual(est_prompt_tokens as u64);
            tracing::trace!(
                requests_last_minute = committed.requests_last_minute,
                "committed /run slash command quota usage"
            );
        }
        return Ok(Json(RemoteSlashCommandOutcomeDto::Message {
            text: outcome_msg,
        }));
    }

    if !is_allowed_remote_session_slash_head(&head_lower)
        || (head_lower == SLASH_CMD_PLAN
            && trimmed
                .split_whitespace()
                .nth(1)
                .is_some_and(|arg| arg.eq_ignore_ascii_case(PLAN_ARG_APPROVE)))
    {
        let label = if head_raw.is_empty() {
            "<empty>"
        } else {
            head_raw
        };
        return Ok(Json(RemoteSlashCommandOutcomeDto::Message {
            text: format!("Error: `{label}` is forbidden over remote `/v1/flm/slash`."),
        }));
    }

    if let crate::state::TrajectoryStoreAttachment::Attached(ref app) = state.trajectory_store
        && !raw_conv_id.is_empty()
    {
        let conv_id = match flm_chat::ConversationId::try_from(raw_conv_id) {
            Ok(id) => id,
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    conversation_id = %raw_conv_id,
                    "Invalid conversation_id on /v1/flm/slash with attached ChatApp"
                );
                return Ok(Json(RemoteSlashCommandOutcomeDto::Message {
                    text: format!("Error: invalid conversation_id '{raw_conv_id}': {err}"),
                }));
            }
        };
        return match app.execute_slash_command(&conv_id, &payload.command).await {
            Ok(outcome) => Ok(Json(RemoteSlashCommandOutcomeDto::from(outcome))),
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    conversation_id = %raw_conv_id,
                    command = %payload.command,
                    "Attached ChatApp execute_slash_command failed"
                );
                Ok(Json(RemoteSlashCommandOutcomeDto::Message {
                    text: format!("Error executing slash command: {err}"),
                }))
            }
        };
    }
    Ok(Json(evaluate_stateless_slash_command(
        &state,
        &payload.conversation_id,
        &payload.command,
    )))
}

#[derive(Debug, serde::Serialize)]
struct PythonRunToolArgs<'a> {
    code: &'a str,
}

const SERVE_AGENT_STREAM_BUFFER: usize = 256;
const DEFAULT_SERVE_ADAPTER_EMBED_DIMS: usize = 64;
const SERVE_TOOL_CHOICE_AUTO: &str = "auto";
const SERVE_TOOL_CHOICE_NONE: &str = "none";
const SERVE_TOOL_CHOICE_REQUIRED: &str = "required";

#[derive(Debug)]
struct StreamingServeGenerationHandle {
    rx: tokio::sync::mpsc::Receiver<flm_agent::TokenEvent>,
    cancel_flag: Arc<std::sync::atomic::AtomicBool>,
}

impl flm_agent::GenerationHandle for StreamingServeGenerationHandle {
    fn next_event(&mut self) -> flm_agent::NextEventFuture<'_> {
        Box::pin(async move { self.rx.recv().await })
    }

    fn abort(&mut self) {
        self.cancel_flag
            .store(true, std::sync::atomic::Ordering::Release);
        self.rx.close();
    }
}

fn map_agent_message_to_chat(
    msg: &flm_agent::Message,
) -> flm_tokenizer::chat_template::ChatMessage {
    let role = match msg.role {
        flm_agent::Role::System => flm_tokenizer::chat_template::ChatRole::System,
        flm_agent::Role::User => flm_tokenizer::chat_template::ChatRole::User,
        flm_agent::Role::Assistant => flm_tokenizer::chat_template::ChatRole::Assistant,
        flm_agent::Role::Tool => flm_tokenizer::chat_template::ChatRole::Tool,
    };
    flm_tokenizer::chat_template::ChatMessage::new(role, msg.content_text())
}

fn map_agent_tools_to_tokenizer(
    tools: &[flm_agent::ToolSpec],
) -> Vec<flm_tokenizer::chat_template::ToolSpec> {
    tools
        .iter()
        .map(|spec| flm_tokenizer::chat_template::ToolSpec {
            name: spec.name.as_str().to_owned(),
            description: spec.description.clone(),
            parameters: spec.parameters.clone(),
        })
        .collect()
}

fn map_agent_tool_choice_str(choice: &flm_agent::ToolChoice) -> String {
    match choice {
        flm_agent::ToolChoice::Auto => SERVE_TOOL_CHOICE_AUTO.to_owned(),
        flm_agent::ToolChoice::None => SERVE_TOOL_CHOICE_NONE.to_owned(),
        flm_agent::ToolChoice::Required => SERVE_TOOL_CHOICE_REQUIRED.to_owned(),
        flm_agent::ToolChoice::Named(name) => name.clone(),
    }
}

fn build_serve_schema_constraint(
    backend: &dyn crate::backend::InferenceBackend,
    grammar_schema: Option<&str>,
) -> Result<Option<flm_engine::SchemaConstraint>, String> {
    let Some(schema_str) = grammar_schema.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let Some(tokenizer) = backend.tokenizer() else {
        tracing::debug!(
            model = backend.model_name(),
            "ServeAgentBackendAdapter skipping SchemaConstraint: backend exposes no Tokenizer"
        );
        return Ok(None);
    };
    let constraint = if schema_str.starts_with('{') {
        flm_engine::SchemaConstraint::from_str(schema_str, tokenizer.as_ref())
            .map_err(|err| format!("failed compiling JSON schema constraint: {err}"))?
    } else {
        flm_engine::SchemaConstraint::from_gbnf_str(schema_str, tokenizer.as_ref())
            .map_err(|err| format!("failed compiling GBNF grammar constraint: {err}"))?
    };
    Ok(Some(constraint))
}

fn render_chat_messages_for_agent(
    template: &flm_tokenizer::chat_template::ChatTemplate,
    messages: &[flm_tokenizer::chat_template::ChatMessage],
    tools: &[flm_tokenizer::chat_template::ToolSpec],
) -> Result<String, String> {
    if tools.is_empty() {
        template
            .render(messages, true)
            .map_err(|err| format!("failed rendering chat template: {err}"))
    } else {
        template
            .render_with_tools(messages, tools, true)
            .map_err(|err| format!("failed rendering chat template with tools: {err}"))
    }
}

fn render_and_lower_agent_prompt(
    backend: &dyn crate::backend::InferenceBackend,
    chat_messages: &[flm_tokenizer::chat_template::ChatMessage],
    tokenizer_tools: &[flm_tokenizer::chat_template::ToolSpec],
    thinking: flm_tokenizer::chat_template::ThinkingOption,
) -> Result<(String, flm_tokenizer::PromptPlan), String> {
    let template = crate::api::prep::chat_template_for(backend, thinking)
        .map_err(|err| format!("failed resolving chat template: {err}"))?;
    let prompt = render_chat_messages_for_agent(&template, chat_messages, tokenizer_tools)?;
    if crate::api::multimodal_plan::messages_have_inline_media(chat_messages) {
        let (sentinel_messages, attachments) =
            crate::api::multimodal_plan::substitute_inline_media_markers_with_sentinels(
                chat_messages,
            );
        if !attachments.is_empty() {
            let sentinel_prompt =
                render_chat_messages_for_agent(&template, &sentinel_messages, tokenizer_tools)?;
            let plan = crate::api::multimodal_plan::lower_rendered_sentinels_for_backend_with_first_span_options(
                backend,
                &sentinel_prompt,
                &attachments,
                flm_tokenizer::EncodeOptions::TEMPLATE_CONTINUATION,
            )
            .map_err(|err| format!("failed lowering multimodal agent prompt plan: {err}"))?;
            return Ok((prompt, plan));
        }
    }
    let prompt_tokens = backend
        .encode(&prompt, false)
        .map_err(|err| format!("failed encoding rendered prompt: {err}"))?;
    Ok((
        prompt,
        flm_tokenizer::PromptPlan::from_tokens(prompt_tokens),
    ))
}

struct ServeAdapterTemplateProfile {
    parser_dialect: flm_agent::ParserDialect,
    prefills_open_think_when_enabled: bool,
}

/// Adapter bridging [`crate::backend::InferenceBackend`] into [`flm_agent::InferenceBackend`] for `/v1/flm/scripts/run`.
#[derive(Debug)]
pub struct ServeAgentBackendAdapter {
    backend: Arc<dyn crate::backend::InferenceBackend>,
    caps: flm_agent::BackendCaps,
    parser_dialect: flm_agent::ParserDialect,
    prefills_open_think_when_enabled: bool,
}

impl ServeAgentBackendAdapter {
    /// Creates a new adapter around `backend`.
    #[must_use]
    pub fn new(backend: Arc<dyn crate::backend::InferenceBackend>) -> Self {
        let max_ctx = match backend.max_context_length() {
            Some(n) => match u32::try_from(n) {
                Ok(v) => v,
                Err(err) => {
                    tracing::debug!(error = %err, "max_context_length overflowed u32; clamping to u32::MAX");
                    u32::MAX
                }
            },
            None => 8192,
        };
        let execution_path = match backend.platform() {
            crate::api::tool_dto::Platform::Vulkan
            | crate::api::tool_dto::Platform::Metal
            | crate::api::tool_dto::Platform::Cuda => flm_agent::ExecutionPath::GpuVulkan,
            crate::api::tool_dto::Platform::Webgpu => flm_agent::ExecutionPath::WebGpu,
            crate::api::tool_dto::Platform::Cpu => flm_agent::ExecutionPath::CpuReference,
        };
        let caps = flm_agent::BackendCaps {
            supports_reasoning: backend.supports_reasoning(),
            supports_tools: backend.supports_tools(),
            max_context_length: flm_agent::TokenCount::new(max_ctx),
            execution_path,
        };
        let template_profile = match backend.chat_template_style() {
            Ok(style) => {
                let tpl = flm_tokenizer::chat_template::ChatTemplate::new()
                    .with_style(style)
                    .with_supports_thinking(caps.supports_reasoning)
                    .with_thinking(flm_tokenizer::chat_template::ThinkingOption::On);
                ServeAdapterTemplateProfile {
                    parser_dialect: tpl.parser_dialect(),
                    prefills_open_think_when_enabled: tpl.prompt_prefills_open_think(),
                }
            }
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    model = backend.model_name(),
                    "ServeAgentBackendAdapter chat_template_style unavailable; defaulting parser_dialect to Standard"
                );
                ServeAdapterTemplateProfile {
                    parser_dialect: flm_agent::ParserDialect::Standard,
                    prefills_open_think_when_enabled: caps.supports_reasoning,
                }
            }
        };
        Self {
            backend,
            caps,
            parser_dialect: template_profile.parser_dialect,
            prefills_open_think_when_enabled: template_profile.prefills_open_think_when_enabled,
        }
    }
}

impl flm_agent::InferenceBackend for ServeAgentBackendAdapter {
    fn caps(&self) -> &flm_agent::BackendCaps {
        &self.caps
    }

    fn parser_dialect(&self) -> flm_agent::ParserDialect {
        self.parser_dialect
    }

    fn prompt_prefills_open_think(&self, enable_thinking: bool) -> bool {
        enable_thinking && self.prefills_open_think_when_enabled
    }

    fn model_id(&self) -> &str {
        self.backend.model_name()
    }

    fn available_models(&self) -> Vec<serde_json::Value> {
        flm_agent::backend::build_available_model_card(self.backend.model_name(), &self.caps)
            .into_iter()
            .collect()
    }

    fn embed(&self, text: &str) -> Result<Vec<f64>, flm_agent::backend::AgentError> {
        let tokens = self
            .backend
            .encode(text, false)
            .map_err(flm_agent::backend::AgentError::Backend)?;
        match self
            .backend
            .embed(&tokens, DEFAULT_SERVE_ADAPTER_EMBED_DIMS)
        {
            Ok(vec_f32) => Ok(vec_f32.into_iter().map(f64::from).collect()),
            Err(err) => Err(flm_agent::backend::AgentError::Unsupported(err)),
        }
    }

    fn generate(&self, req: flm_agent::GenerateRequest) -> flm_agent::GenerateFuture<'_> {
        let backend = Arc::clone(&self.backend);
        Box::pin(async move {
            let thinking = if req.enable_thinking.unwrap_or(false) {
                flm_tokenizer::chat_template::ThinkingOption::On
            } else {
                flm_tokenizer::chat_template::ThinkingOption::Off
            };
            let chat_messages: Vec<flm_tokenizer::chat_template::ChatMessage> =
                req.messages.iter().map(map_agent_message_to_chat).collect();
            let tokenizer_tools = map_agent_tools_to_tokenizer(&req.tools);
            let tool_choice_owned = req.tool_choice.as_ref().map(map_agent_tool_choice_str);
            let session_id_owned = req.session_id.as_ref().map(|s| s.as_str().to_owned());

            let (prompt, prompt_plan) = render_and_lower_agent_prompt(
                backend.as_ref(),
                &chat_messages,
                &tokenizer_tools,
                thinking,
            )?;

            let mut gen_cfg = backend.default_gen_config();
            gen_cfg.temperature = f64::from(req.temperature);
            gen_cfg.top_p = f64::from(req.top_p);
            if let Some(top_k) = req.top_k {
                gen_cfg.top_k = top_k;
            }
            if let Some(rep_pen) = req.repetition_penalty {
                gen_cfg.repetition_penalty = Some(f64::from(rep_pen));
            }
            let max_tokens = req.max_tokens.map(|t| t.get() as usize);
            if let Some(mt) = max_tokens {
                gen_cfg.max_new_tokens = Some(mt);
            }
            let greedy = req.temperature <= 0.0;
            let seed = req.seed;
            let schema_constraint =
                build_serve_schema_constraint(backend.as_ref(), req.grammar_schema.as_deref())?;

            let (tx, rx) = tokio::sync::mpsc::channel(SERVE_AGENT_STREAM_BUFFER);
            let cancel_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let cancel_worker = Arc::clone(&cancel_flag);
            let turn_close_marker = match backend.chat_template_style() {
                Ok(style) => {
                    let marker = style.turn_close_marker();
                    (!marker.is_empty()).then(|| marker.to_owned())
                }
                Err(err) => {
                    tracing::trace!(error = %err, "ServeAgentBackendAdapter turn close marker unavailable");
                    None
                }
            };

            let _worker = tokio::task::spawn_blocking(move || {
                let mut stop_filter =
                    crate::api::stop_holdback::StopHoldbackFilter::for_single_marker(
                        turn_close_marker,
                    );
                let mut last_tok_id: Option<u32> = None;
                let send_piece = |text: String, tok_id: Option<u32>| -> bool {
                    if text.is_empty() {
                        return true;
                    }
                    let ev = flm_agent::TokenEvent::content_with_token_id(text, tok_id);
                    if let Err(send_err) = tx.blocking_send(ev) {
                        tracing::debug!(
                            error = %send_err,
                            "ServeAgentBackendAdapter receiver dropped during streaming"
                        );
                        cancel_worker.store(true, std::sync::atomic::Ordering::Release);
                        return false;
                    }
                    true
                };
                let mut cb = |tok_str: &str, tok_id: u32| -> Result<bool, String> {
                    if cancel_worker.load(std::sync::atomic::Ordering::Acquire) {
                        return Ok(false);
                    }
                    last_tok_id = Some(tok_id);
                    match stop_filter.push(tok_str) {
                        crate::api::stop_holdback::StopPushOutcome::Continue { emit } => {
                            if !send_piece(emit, Some(tok_id)) {
                                return Ok(false);
                            }
                            Ok(!cancel_worker.load(std::sync::atomic::Ordering::Acquire))
                        }
                        crate::api::stop_holdback::StopPushOutcome::Stopped { prefix, .. } => {
                            let _sent = send_piece(prefix, Some(tok_id));
                            Ok(false)
                        }
                    }
                };
                let opts = crate::backend::StreamGenerationOptions {
                    prompt_plan: &prompt_plan,
                    config: Some(&gen_cfg),
                    max_tokens,
                    seed,
                    greedy,
                    tools: &tokenizer_tools,
                    tool_choice: tool_choice_owned.as_deref(),
                    session_id: session_id_owned.as_deref(),
                };
                let gen_res = crate::inference::with_active_schema_constraint(
                    schema_constraint.as_ref(),
                    || backend.generate_stream_with_tools(&prompt, &opts, &mut cb),
                );
                if gen_res.is_ok()
                    && !cancel_worker.load(std::sync::atomic::Ordering::Acquire)
                    && !stop_filter.is_stopped()
                {
                    let tail = match stop_filter.finish() {
                        crate::api::stop_holdback::StopPushOutcome::Continue { emit } => emit,
                        crate::api::stop_holdback::StopPushOutcome::Stopped { prefix, .. } => {
                            prefix
                        }
                    };
                    let _sent = send_piece(tail, last_tok_id);
                }
                let terminal = match gen_res {
                    Ok(_) => flm_agent::TokenEvent::Finish,
                    Err(err) => flm_agent::TokenEvent::Error(err),
                };
                if let Err(send_err) = tx.blocking_send(terminal) {
                    tracing::trace!(
                        error = %send_err,
                        "ServeAgentBackendAdapter receiver dropped before terminal event"
                    );
                }
            });

            let handle: Box<dyn flm_agent::GenerationHandle> =
                Box::new(StreamingServeGenerationHandle { rx, cancel_flag });
            Ok(handle)
        })
    }
}

/// Resolves an [`flm_agent::InferenceBackend`] from [`AppState`] for `/v1/flm/scripts/run`.
#[must_use]
pub fn resolve_script_agent_backend(state: &AppState) -> Arc<dyn flm_agent::InferenceBackend> {
    if let crate::state::TrajectoryStoreAttachment::Attached(ref app) = state.trajectory_store {
        return Arc::clone(app.backend());
    }
    Arc::new(ServeAgentBackendAdapter::new(Arc::clone(&state.backend)))
}
