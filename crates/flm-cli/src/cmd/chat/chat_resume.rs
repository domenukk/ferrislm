#![forbid(unsafe_code)]
//! CLI conversation resume, continue, fork, and session state persistence (`CLI-1`, `CLI-2`, `CLI-4`).

use std::{path::Path, sync::Arc};

use flm_agent::{ContentPart, Message, MessageMeta, Role};
use flm_chat::{
    ChatApp, ChatConfig, ConversationId, HeadlessNoopBackend, MessageId, MessageNode, Page,
    PresetId, ResumedTurn, SessionState, TurnExecutionStatus, types::current_timestamp_secs,
};
use flm_common::Result;

const CMD_EXIT: &str = "exit";
const CMD_QUIT: &str = "quit";
const CMD_SLASH_EXIT: &str = "/exit";
const CMD_SLASH_QUIT: &str = "/quit";
const RESUME_LAST_SENTINEL: &str = "last";
const MAX_PREFIX_SCAN_CONVERSATIONS: usize = 200;

/// Session resume, continue, and branch-fork options for interactive and headless CLI sessions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CliSessionResumeOptions<'a> {
    /// Whether `--resume` was passed on the subcommand.
    pub resume: bool,
    /// Optional explicit conversation ID (`--resume <id>` / `-r <id>`).
    pub resume_id: Option<&'a str>,
    /// Whether `-c` / `--continue` was passed to resume the most recent conversation.
    pub continue_session: bool,
    /// Whether `--fork` was passed to fork the resumed conversation before starting.
    pub fork: bool,
}

impl CliSessionResumeOptions<'_> {
    /// Constructs options from a boolean `--resume` flag.
    #[must_use]
    pub const fn from_resume_flag(resume: bool) -> Self {
        Self {
            resume,
            resume_id: None,
            continue_session: false,
            fork: false,
        }
    }

    /// Returns `true` if any resume or continue flag was requested.
    #[must_use]
    pub const fn should_attempt_resume(&self) -> bool {
        self.resume || self.continue_session || self.resume_id.is_some()
    }
}

/// Returns `true` if `raw` (after trimming whitespace) is a canonical CLI exit command
/// (`exit`, `quit`, `/exit`, `/quit`).
#[must_use]
pub fn is_cli_exit_command(raw: &str) -> bool {
    let trimmed = raw.trim();
    trimmed.eq_ignore_ascii_case(CMD_EXIT)
        || trimmed.eq_ignore_ascii_case(CMD_QUIT)
        || trimmed.eq_ignore_ascii_case(CMD_SLASH_EXIT)
        || trimmed.eq_ignore_ascii_case(CMD_SLASH_QUIT)
}

const CLI_WORKSPACE_SESSIONS_FILE: &str = "cli_workspace_sessions.json";

#[derive(Debug, Default, serde::Serialize, serde::Deserialize)]
struct CliWorkspaceSessionIndex {
    #[serde(default)]
    by_workdir: std::collections::BTreeMap<String, String>,
}

fn canonical_workdir_session_key(workdir: &Path) -> String {
    match std::fs::canonicalize(workdir) {
        Ok(canon) => canon.to_string_lossy().into_owned(),
        Err(err) => {
            tracing::trace!(error = %err, path = %workdir.display(), "using raw workdir key");
            workdir.to_string_lossy().into_owned()
        }
    }
}

fn record_workspace_cli_session(store_dir: &Path, workdir: &Path, conv_id: &ConversationId) {
    let index_path = store_dir.join(CLI_WORKSPACE_SESSIONS_FILE);
    let mut index = match std::fs::read_to_string(&index_path) {
        Ok(raw) => match serde_json::from_str::<CliWorkspaceSessionIndex>(&raw) {
            Ok(parsed) => parsed,
            Err(err) => {
                tracing::debug!(error = %err, "resetting malformed cli_workspace_sessions.json");
                CliWorkspaceSessionIndex::default()
            }
        },
        Err(err) => {
            tracing::trace!(error = %err, "initializing cli_workspace_sessions.json");
            CliWorkspaceSessionIndex::default()
        }
    };
    index.by_workdir.insert(
        canonical_workdir_session_key(workdir),
        conv_id.as_str().to_owned(),
    );
    match serde_json::to_string(&index) {
        Ok(json) => {
            if let Err(err) = std::fs::write(&index_path, json) {
                tracing::debug!(error = %err, "failed writing cli_workspace_sessions.json");
            }
        }
        Err(err) => {
            tracing::debug!(error = %err, "failed serializing cli_workspace_sessions.json");
        }
    }
}

fn lookup_workspace_cli_session(store_dir: &Path, workdir: &Path) -> Option<ConversationId> {
    let index_path = store_dir.join(CLI_WORKSPACE_SESSIONS_FILE);
    let raw = match std::fs::read_to_string(&index_path) {
        Ok(s) => s,
        Err(err) => {
            tracing::trace!(error = %err, "no cli_workspace_sessions.json present");
            return None;
        }
    };
    let index = match serde_json::from_str::<CliWorkspaceSessionIndex>(&raw) {
        Ok(parsed) => parsed,
        Err(err) => {
            tracing::debug!(error = %err, "failed parsing cli_workspace_sessions.json");
            return None;
        }
    };
    let key = canonical_workdir_session_key(workdir);
    let raw_cid = index.by_workdir.get(&key)?;
    match ConversationId::try_from(raw_cid.as_str()) {
        Ok(cid) => Some(cid),
        Err(err) => {
            tracing::debug!(error = %err, raw_cid, "invalid conversation ID in workspace index");
            None
        }
    }
}

/// Persists `conv_id` as the active conversation in [`ChatApp`]'s durable [`SessionState`].
pub async fn persist_active_cli_session(app: &ChatApp, conv_id: &ConversationId) {
    record_workspace_cli_session(app.store_dir(), &app.workdir(), conv_id);
    let mut state = match app.get_session_state().await {
        Ok(Some(existing)) => existing,
        Ok(None) => SessionState::default(),
        Err(err) => {
            tracing::debug!(error = %err, "Failed reading prior session state before save; using default");
            SessionState::default()
        }
    };
    state.active_conversation_id = Some(conv_id.clone());
    if let Err(err) = app.put_session_state(&state).await {
        tracing::warn!(
            error = %err,
            conversation_id = %conv_id,
            "Failed persisting active CLI conversation in session state"
        );
    }
}

async fn conversation_exists(app: &ChatApp, id: &ConversationId) -> bool {
    match app.get_conversation(id).await {
        Ok(_tree) => true,
        Err(err) => {
            tracing::debug!(error = %err, conversation_id = %id, "Conversation not found during resume check");
            false
        }
    }
}

async fn find_conversation_by_id_or_prefix(app: &ChatApp, raw_id: &str) -> Option<ConversationId> {
    match ConversationId::try_from(raw_id) {
        Ok(exact_id) => {
            if conversation_exists(app, &exact_id).await {
                return Some(exact_id);
            }
        }
        Err(err) => {
            tracing::debug!(error = %err, raw_id, "Raw resume ID is not an exact ConversationId; trying prefix lookup");
        }
    }
    let summaries = match app
        .conversations(Page {
            offset: 0,
            limit: MAX_PREFIX_SCAN_CONVERSATIONS,
        })
        .await
    {
        Ok(list) => list,
        Err(err) => {
            tracing::debug!(error = %err, "Failed listing conversations during resume lookup");
            return None;
        }
    };
    summaries
        .into_iter()
        .find(|summary| summary.id.as_str() == raw_id || summary.id.as_str().starts_with(raw_id))
        .map(|summary| summary.id)
}

async fn find_latest_conversation(app: &ChatApp) -> Option<ConversationId> {
    if let Some(ws_cid) = lookup_workspace_cli_session(app.store_dir(), &app.workdir())
        && conversation_exists(app, &ws_cid).await
    {
        return Some(ws_cid);
    }
    match app.get_session_state().await {
        Ok(Some(session)) => {
            if let Some(active_id) = session.active_conversation_id
                && conversation_exists(app, &active_id).await
            {
                return Some(active_id);
            }
        }
        Ok(None) => {}
        Err(err) => {
            tracing::debug!(error = %err, "Failed reading session state during latest conversation lookup");
        }
    }
    match app
        .conversations(Page {
            offset: 0,
            limit: 1,
        })
        .await
    {
        Ok(list) => list.into_iter().next().map(|summary| summary.id),
        Err(err) => {
            tracing::debug!(error = %err, "Failed listing latest conversation during resume");
            None
        }
    }
}

/// Resolves or creates a CLI conversation and records it in [`SessionState`].
///
/// Supports `--resume <id>`, `--continue`, `--resume`, and `--fork`.
///
/// # Errors
/// Returns [`flm_common::Error`] if resuming in-flight turns, forking, or creating a conversation fails.
pub async fn resolve_or_resume_cli_conversation(
    app: &ChatApp,
    opts: &CliSessionResumeOptions<'_>,
    fallback_preset_id: PresetId,
) -> Result<(ConversationId, Vec<ResumedTurn>)> {
    let resumed_turns = if opts.should_attempt_resume() {
        app.resume_in_flight_turns()
            .await
            .map_err(|e| flm_common::Error::Config(e.to_string()))?
    } else {
        Vec::new()
    };

    let explicit_id = opts
        .resume_id
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case(RESUME_LAST_SENTINEL));

    let base_conv_id = if let Some(target_raw) = explicit_id {
        let Some(found) = find_conversation_by_id_or_prefix(app, target_raw).await else {
            return Err(flm_common::Error::Config(format!(
                "Conversation '{target_raw}' not found in store"
            )));
        };
        Some(found)
    } else if opts.should_attempt_resume() {
        if let Some(first_resumed) = resumed_turns.first() {
            Some(first_resumed.conversation_id.clone())
        } else {
            find_latest_conversation(app).await
        }
    } else {
        None
    };

    let resolved_id = if let Some(existing_id) = base_conv_id {
        if opts.fork {
            let forked = app
                .fork_conversation(&existing_id, None, None)
                .await
                .map_err(|e| flm_common::Error::Config(e.to_string()))?;
            forked.conversation_id
        } else {
            existing_id
        }
    } else {
        app.create(fallback_preset_id)
            .await
            .map_err(|e| flm_common::Error::Config(e.to_string()))?
    };

    persist_active_cli_session(app, &resolved_id).await;
    Ok((resolved_id, resumed_turns))
}

fn append_agent_message_node(tree: &mut flm_chat::ConversationTree, msg: &Message) {
    let now = current_timestamp_secs();
    let seq = tree.nodes.len();
    let msg_id = if msg.id.as_str().is_empty() {
        MessageId::new(format!("msg_{now}_{seq}"))
    } else {
        let candidate = msg.id.clone();
        if tree.nodes.contains_key(&candidate) {
            MessageId::new(format!("msg_{now}_{seq}"))
        } else {
            candidate
        }
    };
    let parent = tree.cursor.clone();
    let branch_id = parent
        .as_ref()
        .and_then(|pid| tree.nodes.get(pid).map(|n| n.branch_id.clone()))
        .unwrap_or_else(|| tree.next_branch_id());

    if tree.title == flm_chat::tree::DEFAULT_CONVERSATION_TITLE
        && msg.role == Role::User
        && let Some(ContentPart::Text(first_text)) = msg.content.first()
        && !first_text.trim().is_empty()
    {
        first_text.trim().clone_into(&mut tree.title);
    }

    let mut stored_msg = msg.clone();
    stored_msg.id = msg_id.clone();
    stored_msg.meta = MessageMeta {
        created_at: stored_msg.meta.created_at.or(Some(now)),
        parent: parent.clone(),
        ..stored_msg.meta
    };

    let node = MessageNode {
        id: msg_id.clone(),
        parent: parent.clone(),
        children: Vec::new(),
        message: stored_msg,
        branch_id,
        created_at: now,
        attachments: Vec::new(),
        execution_status: Some(TurnExecutionStatus::Completed),
        checkpoint_id: None,
        model_binding: None,
        resolved_content_parts: Vec::new(),
        tool_timings: Vec::new(),
    };

    if let Some(ref pid) = parent {
        if let Some(pnode) = tree.nodes.get_mut(pid) {
            pnode.children.push(msg_id.clone());
        }
    } else {
        tree.root = Some(msg_id.clone());
    }
    let replaced = tree.nodes.insert(msg_id.clone(), node);
    debug_assert!(replaced.is_none());
    tree.cursor = Some(msg_id);
    tree.updated_at = now;
}

/// Loads prior conversation messages when resuming a headless `flm agent --prompt` session (`CLI-4`).
pub async fn load_resumed_headless_messages(
    store_dir: &Path,
    workdir: &Path,
    resume_opts: &CliSessionResumeOptions<'_>,
) -> Option<(ConversationId, Vec<Message>)> {
    if !resume_opts.should_attempt_resume() {
        return None;
    }
    let cfg = ChatConfig::new(store_dir).with_workdir(workdir.to_path_buf());
    let app = match ChatApp::open(cfg, Arc::new(HeadlessNoopBackend::new())).await {
        Ok(app) => app,
        Err(err) => {
            tracing::debug!(error = %err, "Failed opening ChatApp for headless resume");
            return None;
        }
    };
    let (conv_id, _resumed) =
        match resolve_or_resume_cli_conversation(&app, resume_opts, PresetId::assistant()).await {
            Ok(pair) => pair,
            Err(err) => {
                tracing::debug!(error = %err, "Failed resolving conversation for headless resume");
                return None;
            }
        };
    let tree = match app.get_conversation(&conv_id).await {
        Ok(tree) => tree,
        Err(err) => {
            tracing::debug!(error = %err, "Failed loading conversation tree for headless resume");
            return None;
        }
    };
    let active_msgs = tree.active_messages();
    Some((conv_id, active_msgs))
}

/// Persists a non-ephemeral headless `flm agent --prompt` trajectory (`CLI-4`).
///
/// Updates [`SessionState`] so subsequent `flm --continue` or `flm agent --resume` calls can resume it.
///
/// # Errors
/// Returns [`flm_common::Error`] if opening the store or saving the conversation fails.
pub async fn persist_headless_agent_trajectory(
    store_dir: &Path,
    workdir: &Path,
    existing_conv_id: Option<ConversationId>,
    new_messages: &[Message],
) -> Result<ConversationId> {
    let cfg = ChatConfig::new(store_dir).with_workdir(workdir.to_path_buf());
    let app = ChatApp::open(cfg, Arc::new(HeadlessNoopBackend::new()))
        .await
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;

    let conv_id = if let Some(cid) = existing_conv_id {
        cid
    } else {
        app.create(PresetId::assistant())
            .await
            .map_err(|e| flm_common::Error::Config(e.to_string()))?
    };

    let mut tree = app
        .get_conversation(&conv_id)
        .await
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;

    for msg in new_messages {
        append_agent_message_node(&mut tree, msg);
    }

    app.save_conversation(&conv_id, tree)
        .await
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    persist_active_cli_session(&app, &conv_id).await;
    Ok(conv_id)
}

/// Prints the formatted interactive slash command catalog table.
pub fn print_slash_command_catalog(app: &ChatApp) {
    let descriptors = app.runtime_slash_command_descriptors();
    let total = descriptors.len();
    crate::out_println!(
        "╭─────────────────────────────────────────────────────────────────────────────╮"
    );
    crate::out_println!(
        "│ Available Slash Commands ({total:<3})                                        │"
    );
    crate::out_println!(
        "├─────────────────────────────────────────────────────────────────────────────┤"
    );
    let mut current_cat = "";
    for desc in &descriptors {
        if desc.category != current_cat {
            current_cat = &desc.category;
            crate::out_println!("│ [{current_cat}]");
        }
        let usage = if desc.usage.is_empty() {
            &desc.name
        } else {
            &desc.usage
        };
        let destructive_tag = if desc.is_destructive {
            " (destructive)"
        } else {
            ""
        };
        crate::out_println!("│   {usage:<28} {:<42}{destructive_tag}", desc.description);
    }
    crate::out_println!(
        "╰─────────────────────────────────────────────────────────────────────────────╯"
    );
}

/// Renders a [`flm_chat::slash_commands::SlashCommandOutcome`] to stdout if non-empty.
pub fn render_slash_command_outcome(outcome: &flm_chat::slash_commands::SlashCommandOutcome) {
    let md = outcome.to_display_markdown();
    if !md.is_empty() {
        crate::out_println!("{md}");
    }
}

const CLOUD_MODEL_ID_PREFIX: &str = "cloud:";

const fn protocol_and_flm_serve_for_cloud_preset(
    preset: flm_config::CloudProviderPreset,
) -> (
    flm_chat::remote_providers::ApiProviderProtocol,
    Option<bool>,
) {
    use flm_chat::remote_providers::ApiProviderProtocol;
    use flm_config::CloudProviderPreset;
    match preset {
        CloudProviderPreset::Google => (ApiProviderProtocol::GeminiNative, Some(false)),
        CloudProviderPreset::Anthropic => (ApiProviderProtocol::AnthropicMessages, Some(false)),
        CloudProviderPreset::FlmServe => (ApiProviderProtocol::OpenAiCompatible, Some(true)),
        CloudProviderPreset::Custom => (ApiProviderProtocol::Auto, None),
        CloudProviderPreset::OpenAi
        | CloudProviderPreset::Mistral
        | CloudProviderPreset::OpenRouter
        | CloudProviderPreset::Groq
        | CloudProviderPreset::DeepSeek => (ApiProviderProtocol::OpenAiCompatible, Some(false)),
    }
}

fn find_matching_remote_model_entry<'a>(
    config: &'a flm_config::FlmConfig,
    provider: Option<&str>,
    remote_url: Option<&str>,
    remote_model: Option<&str>,
) -> Option<&'a flm_config::RemoteModelEntryConfig> {
    if let Some(raw_model) = remote_model.map(str::trim).filter(|s| !s.is_empty()) {
        let stripped = raw_model
            .strip_prefix(CLOUD_MODEL_ID_PREFIX)
            .unwrap_or(raw_model);
        if let Some(exact) = config.model_tiers.remote_models.iter().find(|entry| {
            let entry_id = entry.resolved_id();
            let slug = entry.resolved_remote_model_id();
            let model_match = entry_id.eq_ignore_ascii_case(stripped)
                || entry_id.eq_ignore_ascii_case(raw_model)
                || slug.eq_ignore_ascii_case(stripped);
            let provider_ok = provider
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .is_none_or(|p| entry.preset.as_str().eq_ignore_ascii_case(p));
            let url_ok = remote_url
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .is_none_or(|u| entry.resolved_endpoint_url().eq_ignore_ascii_case(u));
            model_match && provider_ok && url_ok
        }) {
            return Some(exact);
        }
    }
    if let Some(raw_provider) = provider.map(str::trim).filter(|s| !s.is_empty()) {
        let stripped = raw_provider
            .strip_prefix(CLOUD_MODEL_ID_PREFIX)
            .unwrap_or(raw_provider);
        return config.model_tiers.remote_models.iter().find(|entry| {
            entry.resolved_id().eq_ignore_ascii_case(stripped)
                || entry.preset.as_str().eq_ignore_ascii_case(stripped)
        });
    }
    if let Some(raw_url) = remote_url.map(str::trim).filter(|s| !s.is_empty()) {
        return config
            .model_tiers
            .remote_models
            .iter()
            .find(|entry| entry.resolved_endpoint_url().eq_ignore_ascii_case(raw_url));
    }
    None
}

fn find_default_remote_model_entry(
    config: &flm_config::FlmConfig,
) -> Option<&flm_config::RemoteModelEntryConfig> {
    let routing_default = config.routing.default.trim();
    let routing_stripped = routing_default
        .strip_prefix(CLOUD_MODEL_ID_PREFIX)
        .unwrap_or(routing_default);
    if !routing_stripped.is_empty()
        && let Some(by_route) = config.model_tiers.remote_models.iter().find(|entry| {
            entry.resolved_id().eq_ignore_ascii_case(routing_stripped)
                || entry
                    .resolved_remote_model_id()
                    .eq_ignore_ascii_case(routing_stripped)
                || entry.preset.as_str().eq_ignore_ascii_case(routing_stripped)
        })
    {
        return Some(by_route);
    }
    for slot in [
        flm_config::ModelTierSlot::LargeCloud,
        flm_config::ModelTierSlot::SmallCloud,
    ] {
        if let Some(assigned) = config.model_tiers.active.get(slot) {
            let assigned_stripped = assigned
                .strip_prefix(CLOUD_MODEL_ID_PREFIX)
                .unwrap_or(assigned);
            if let Some(matched) = config.model_tiers.remote_models.iter().find(|entry| {
                entry.resolved_id().eq_ignore_ascii_case(assigned_stripped)
                    || entry
                        .resolved_remote_model_id()
                        .eq_ignore_ascii_case(assigned_stripped)
            }) {
                return Some(matched);
            }
        }
    }
    config
        .model_tiers
        .remote_models
        .iter()
        .find(|entry| !entry.resolved_remote_model_id().is_empty())
}

fn build_backend_from_remote_model_entry(
    entry: &flm_config::RemoteModelEntryConfig,
    explicit_api_key: Option<&str>,
    explicit_url: Option<&str>,
    explicit_model: Option<&str>,
    secret_resolver: &flm_chat::app::SecretResolver,
    transport: Arc<dyn flm_chat::HttpClientTransport>,
) -> Result<(flm_chat::RemoteHttpBackend, String)> {
    let entry_id = entry.resolved_id();
    let model_id = explicit_model
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map_or_else(
            || entry.resolved_remote_model_id(),
            |m| {
                let stripped = m.strip_prefix(CLOUD_MODEL_ID_PREFIX).unwrap_or(m);
                if stripped.eq_ignore_ascii_case(&entry_id) {
                    entry.resolved_remote_model_id()
                } else {
                    stripped
                }
            },
        );
    if model_id.is_empty() {
        return Err(flm_common::Error::Config(format!(
            "configured cloud model `{}` requires a non-empty `remote_model_id`",
            entry.preset.as_str()
        )));
    }
    let endpoint = explicit_url
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map_or_else(|| entry.resolved_endpoint_url(), str::to_owned);
    let (protocol, flm_serve_flag) = protocol_and_flm_serve_for_cloud_preset(entry.preset);
    let mut effective_entry = entry.clone();
    endpoint.clone_into(&mut effective_entry.endpoint_url);
    let resolved_key = explicit_api_key
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| effective_entry.resolve_api_key_with(Some(secret_resolver.as_ref())));
    let mut backend =
        flm_chat::RemoteHttpBackend::new(endpoint.clone(), model_id.to_owned(), transport)
            .with_protocol(protocol);
    if let Some(flag) = flm_serve_flag {
        backend = backend.with_flm_serve_mode(flag);
    }
    if let Some(key) = resolved_key {
        backend = backend.with_api_key(key);
    }
    let summary = format!(
        "Remote API: {} | model: {model_id} | {endpoint}",
        entry.preset.as_str()
    );
    Ok((backend, summary))
}

fn apply_vault_key_to_legacy_remote_config(
    remote_cfg: &mut flm_config::schema::RemoteBackendConfig,
    secret_resolver: &flm_chat::app::SecretResolver,
) {
    if let Some(raw) = remote_cfg.api_key.as_deref().map(str::trim).filter(|s| {
        s.starts_with(flm_config::model_tiers::VAULT_REF_PREFIX)
            || s.starts_with(flm_config::model_tiers::KEYCHAIN_REF_PREFIX)
    }) && let Some(resolved) = secret_resolver(raw)
    {
        remote_cfg.api_key = Some(resolved);
        return;
    }
    if remote_cfg.api_key.is_none()
        && let Some(ref sec_ref) = remote_cfg.api_key_ref
        && let Some(resolved) = secret_resolver(&sec_ref.to_string())
    {
        remote_cfg.api_key = Some(resolved);
    }
}

/// Resolves a remote API key for a [`flm_config::RemoteModelEntryConfig`] using the `SecretVault`
/// stored under `store_dir` (or [`flm_config::resolve_shared_store_dir`] when `None`).
#[must_use]
pub fn resolve_remote_model_entry_api_key(
    entry: &flm_config::RemoteModelEntryConfig,
    store_dir: Option<&Path>,
) -> Option<String> {
    let owned_store;
    let effective_store = if let Some(dir) = store_dir {
        dir
    } else {
        owned_store = flm_config::resolve_shared_store_dir(None);
        owned_store.as_path()
    };
    let resolver = flm_chat::app::secret_vault::build_store_dir_secret_resolver(effective_store);
    entry.resolve_api_key_with(Some(resolver.as_ref()))
}

/// Resolves a [`flm_chat::RemoteHttpBackend`] from CLI overrides or `agent.toml` configuration.
///
/// Honors explicit CLI flags (`provider`, `api_key`, `remote_url`, `remote_model`),
/// `[[model_tiers.remote_models]]` catalogue entries (including `SecretVault` references), and
/// `[[backends.remote]]` entries.
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if a remote provider is requested without an explicit model identifier
/// (`--remote-model <model-id>`, `remote_model_id`, or `default_model` / `models` in `agent.toml`).
pub fn resolve_remote_backend_from_params(
    model_dir: &Path,
    provider: Option<&str>,
    api_key: Option<&str>,
    remote_url: Option<&str>,
    remote_model: Option<&str>,
    config: &flm_config::FlmConfig,
) -> Result<Option<(flm_chat::RemoteHttpBackend, String)>> {
    let store_dir = flm_config::resolve_shared_store_dir(None);
    resolve_remote_backend_from_params_in_store(
        model_dir,
        provider,
        api_key,
        remote_url,
        remote_model,
        config,
        &store_dir,
    )
}

/// Store-scoped variant of [`resolve_remote_backend_from_params`] resolving `vault:` / `keychain:` / `env:`
/// credentials via `store_dir`'s `SecretVault`.
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if a remote backend is selected without an explicit model identifier.
pub fn resolve_remote_backend_from_params_in_store(
    model_dir: &Path,
    provider: Option<&str>,
    api_key: Option<&str>,
    remote_url: Option<&str>,
    remote_model: Option<&str>,
    config: &flm_config::FlmConfig,
    store_dir: &Path,
) -> Result<Option<(flm_chat::RemoteHttpBackend, String)>> {
    let transport: Arc<dyn flm_chat::HttpClientTransport> =
        Arc::new(flm_chat::remote_transport::ReqwestTransport::new());
    let secret_resolver = flm_chat::app::secret_vault::build_store_dir_secret_resolver(store_dir);

    if provider.is_some() || api_key.is_some() || remote_url.is_some() || remote_model.is_some() {
        let matched_legacy = config.backends.remote.iter().find(|r| {
            provider.is_some_and(|p| {
                r.id.eq_ignore_ascii_case(p) || r.resolved_provider().eq_ignore_ascii_case(p)
            })
        });
        if matched_legacy.is_none()
            && let Some(entry) =
                find_matching_remote_model_entry(config, provider, remote_url, remote_model)
        {
            return build_backend_from_remote_model_entry(
                entry,
                api_key,
                remote_url,
                remote_model,
                &secret_resolver,
                transport,
            )
            .map(Some);
        }
        let mut remote_cfg =
            matched_legacy
                .cloned()
                .unwrap_or_else(|| flm_config::schema::RemoteBackendConfig {
                    id: provider.unwrap_or("remote").to_owned(),
                    provider: provider.map(str::to_owned),
                    endpoint: String::new(),
                    api_key: None,
                    api_key_ref: None,
                    default_model: None,
                    models: Vec::new(),
                    max_concurrent_runs: None,
                });
        if let Some(p) = provider {
            remote_cfg.provider = Some(p.to_owned());
        }
        if let Some(u) = remote_url {
            u.clone_into(&mut remote_cfg.endpoint);
        }
        if let Some(k) = api_key {
            remote_cfg.api_key = Some(k.to_owned());
        }
        if let Some(m) = remote_model {
            let trimmed = m.trim();
            let clean = trimmed
                .strip_prefix(CLOUD_MODEL_ID_PREFIX)
                .unwrap_or(trimmed);
            remote_cfg.default_model = Some(clean.to_owned());
        }
        apply_vault_key_to_legacy_remote_config(&mut remote_cfg, &secret_resolver);
        let model_id = remote_cfg
            .require_default_model()
            .map_err(|e| {
                flm_common::Error::Config(format!(
                    "remote provider `{}` requires an explicit model: pass `--remote-model <model-id>` or set `default_model = \"<model-id>\"` in `agent.toml` ({e})",
                    remote_cfg.resolved_provider()
                ))
            })?
            .to_owned();
        let summary = format!(
            "Remote API: {} | model: {model_id} | {}",
            remote_cfg.resolved_provider(),
            remote_cfg.resolved_endpoint()
        );
        let backend = flm_chat::RemoteHttpBackend::from_remote_config(&remote_cfg, transport)
            .map_err(|e| flm_common::Error::Config(e.to_string()))?;
        return Ok(Some((backend, summary)));
    }

    let is_default_model_dir = model_dir.starts_with("./models")
        || model_dir.starts_with("models")
        || model_dir == Path::new(".");
    let has_local_weights = crate::cmd::init::is_local_checkpoint_path(model_dir);
    let explicit_local_routing = config.routing.default.trim().eq_ignore_ascii_case("local")
        && config.backends.local.enabled
        && (config
            .backends
            .local
            .model_path
            .as_deref()
            .is_some_and(|p| !p.trim().is_empty())
            || config
                .backends
                .local
                .default_model
                .as_deref()
                .is_some_and(|m| !m.trim().is_empty()));
    if !has_local_weights && !explicit_local_routing && (is_default_model_dir || model_dir.exists())
    {
        if let Some(remote_cfg) = config
            .backends
            .remote
            .iter()
            .find(|r| r.id.eq_ignore_ascii_case(&config.routing.default))
        {
            let mut effective = remote_cfg.clone();
            apply_vault_key_to_legacy_remote_config(&mut effective, &secret_resolver);
            let model_id = effective.require_default_model().map_err(|e| {
                flm_common::Error::Config(format!(
                    "configured remote backend `{}` in `agent.toml` requires an explicit model: set `default_model = \"<model-id>\"` or pass `--remote-model <model-id>` ({e})",
                    effective.id
                ))
            })?;
            let summary = format!(
                "Remote API (from agent.toml `{}`): {} | model: {model_id} | {}",
                effective.id,
                effective.resolved_provider(),
                effective.resolved_endpoint()
            );
            let backend = flm_chat::RemoteHttpBackend::from_remote_config(&effective, transport)
                .map_err(|e| flm_common::Error::Config(e.to_string()))?;
            return Ok(Some((backend, summary)));
        }
        if let Some(entry) = find_default_remote_model_entry(config) {
            return build_backend_from_remote_model_entry(
                entry,
                None,
                None,
                None,
                &secret_resolver,
                transport,
            )
            .map(Some);
        }
        if let Some(remote_cfg) = config.backends.remote.first() {
            let mut effective = remote_cfg.clone();
            apply_vault_key_to_legacy_remote_config(&mut effective, &secret_resolver);
            let model_id = effective.require_default_model().map_err(|e| {
                flm_common::Error::Config(format!(
                    "configured remote backend `{}` in `agent.toml` requires an explicit model: set `default_model = \"<model-id>\"` or pass `--remote-model <model-id>` ({e})",
                    effective.id
                ))
            })?;
            let summary = format!(
                "Remote API (from agent.toml `{}`): {} | model: {model_id} | {}",
                effective.id,
                effective.resolved_provider(),
                effective.resolved_endpoint()
            );
            let backend = flm_chat::RemoteHttpBackend::from_remote_config(&effective, transport)
                .map_err(|e| flm_common::Error::Config(e.to_string()))?;
            return Ok(Some((backend, summary)));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod remote_resolution_tests {
    use std::path::Path;

    use super::{resolve_remote_backend_from_params_in_store, resolve_remote_model_entry_api_key};

    #[test]
    fn resolves_configured_remote_models_and_secret_vault_api_key_ref() {
        let temp = tempfile::tempdir().expect("create tempdir");
        let store_dir = temp.path().join("store");
        std::fs::create_dir_all(&store_dir).expect("create store dir");
        let vault_path = store_dir.join(flm_config::model_tiers::KEYSTORE_VAULT_FILE_NAME);
        flm_chat::app::secret_vault::keystore_vault_write_secret(
            &vault_path.to_string_lossy(),
            "my_custom_cloud_key",
            "sk-vault-secret-999".to_owned(),
            None,
        )
        .expect("store secret in vault");

        let mut entry = flm_config::RemoteModelEntryConfig::from_preset(
            flm_config::CloudProviderPreset::Anthropic,
            "claude-test-model",
            None,
            None,
        )
        .expect("build remote entry");
        entry.api_key_ref = Some(flm_config::model_tiers::RemoteApiKeyRef::Vault(
            "my_custom_cloud_key".to_owned(),
        ));

        let resolved_key = resolve_remote_model_entry_api_key(&entry, Some(&store_dir));
        assert_eq!(resolved_key.as_deref(), Some("sk-vault-secret-999"));

        let mut cfg = flm_config::FlmConfig::default();
        cfg.model_tiers.active.large_cloud = Some(entry.resolved_id());
        cfg.model_tiers.remote_models.push(entry);

        let missing_models_dir = temp.path().join("empty_models");
        let (_backend, summary) = resolve_remote_backend_from_params_in_store(
            Path::new("models"),
            None,
            None,
            None,
            None,
            &cfg,
            &store_dir,
        )
        .expect("resolve default remote_models entry")
        .expect("expected Some remote backend");
        assert!(summary.contains("anthropic"), "{summary}");
        assert!(summary.contains("claude-test-model"), "{summary}");
        assert!(!missing_models_dir.exists());
    }
}
