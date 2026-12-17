//! MCP `/mcp:<server>:<prompt>` slash command runtime (`L131.C.1`) and unified [`ChatSessionTransport`].
//!
//! Provides [`InProcessChatTransport`], [`RemoteHttpSseChatTransport`], the piped `stdin`
//! headless turn driver, and the `flm attach <url>` client (`L131.A.1`).

#![forbid(unsafe_code)]

mod remote_attach;

use std::{
    collections::BTreeMap,
    future::Future,
    pin::Pin,
    sync::{Arc, OnceLock, RwLock},
};

use clap::ValueEnum;
use flm_serve::api::ide_context::global_ide_context_hub;
pub use remote_attach::{RemoteHttpSseChatTransport, run_remote_attach_session};
use serde::{Deserialize, Serialize};

use crate::cmd::chat::composer::resolve_composer_submission_with_global_mcp;

/// Slash command prefix for MCP server prompt invocations (`/mcp:<server>:<prompt>`).
pub const MCP_SLASH_COMMAND_PREFIX: &str = "/mcp:";
const MOCK_BACKEND_DEFAULT_MODEL_ID: &str = "mock-model";
const MOCK_ISOLATED_MODELS_SUBDIR: &str = "models";

/// Output format for non-interactive headless / piped turns (`--format json|ndjson|markdown|text`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CliOutputFormat {
    /// Single JSON object receipt.
    Json,
    /// Newline-delimited JSON event stream (`turn_start`, `delta`, `turn_complete`).
    Ndjson,
    /// Claude Code compatible streaming NDJSON event protocol (`--format stream-json`).
    #[value(name = "stream-json")]
    StreamJson,
    /// Rendered Markdown text.
    Markdown,
    /// Plain text output.
    Text,
}

impl CliOutputFormat {
    /// Return the canonical lowercase name of the output format.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Json => "json",
            Self::Ndjson => "ndjson",
            Self::StreamJson => "stream-json",
            Self::Markdown => "markdown",
            Self::Text => "text",
        }
    }
}

/// Headless CI & scripting options (`-p`/`--print`, `--bare`, `--allowed-tools`, `--max-turns`, `--json-schema`, `--add-dir`, `--effort`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct HeadlessCiOptions {
    /// Non-interactive print mode (`-p` / `--print`).
    pub print_mode: bool,
    /// Skip local hooks, MCP servers, and `CLAUDE.md` discovery (`--bare`) for hermetic CI.
    pub bare: bool,
    /// Per-run explicit tool allowlist (`--allowed-tools` / `--allowedTools`).
    #[serde(default)]
    pub allowed_tools: Vec<String>,
    /// Per-run explicit tool denylist (`--disallowed-tools` / `--disallowedTools`).
    #[serde(default)]
    pub disallowed_tools: Vec<String>,
    /// Maximum agentic turns before halting (`--max-turns`).
    pub max_turns: Option<u32>,
    /// Maximum spend cap in USD for cloud providers (`--max-budget-usd`).
    pub max_budget_usd: Option<f64>,
    /// Additional accessible directories outside the primary workspace (`--add-dir`).
    #[serde(default)]
    pub add_dirs: Vec<std::path::PathBuf>,
    /// Optional JSON Schema string or path constraining structured output (`--json-schema`).
    pub json_schema: Option<String>,
    /// Optional reasoning effort override (`--effort low|medium|high|max`).
    pub effort: Option<flm_config::ReasoningEffortLevel>,
}

/// Top-level and `flm chat` session launch options (`--continue`, `--resume <id>`, `--fork`, `--agent <profile>`, `--command <slash_cmd>`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatLaunchOptions {
    /// Continue the most recent conversation in the active workspace (`-c` / `--continue`).
    pub continue_session: bool,
    /// Resume a specific conversation ID (`-r <id>` / `--resume <id>`).
    pub resume_id: Option<String>,
    /// Fork the resumed/continued conversation branch before starting the turn (`--fork`).
    pub fork: bool,
    /// Active declarative agent profile (`--agent <profile>`, e.g. `"build"`, `"plan"`, `"explore"`).
    pub agent_profile: Option<String>,
    /// Initial slash command to execute upon session launch (`--command <slash_cmd>`).
    pub initial_slash_command: Option<String>,
    /// Initial prompt text passed on the command line (`flm "<prompt>"`).
    pub initial_prompt: Option<String>,
    /// Output format when running headlessly (`--format json|ndjson|markdown|text`).
    pub output_format: Option<CliOutputFormat>,
    /// Optional remote `flm serve` base URL (`flm attach <http://host:port>`).
    pub attach_url: Option<String>,
    /// Optional piped `stdin` content captured when `!stdin.is_terminal()`.
    pub piped_stdin: Option<String>,
}

/// Argument specification for an MCP server prompt (`prompts/list`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpPromptArgumentSpec {
    /// Argument parameter name.
    pub name: String,
    /// Optional description.
    pub description: Option<String>,
    /// Whether the argument is required when invoking `/mcp:<server>:<prompt>`.
    pub required: bool,
}

/// MCP server prompt definition registered as `/mcp:<server>:<name>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpPromptDefinition {
    /// Originating MCP server name.
    pub server: String,
    /// Prompt identifier on the MCP server.
    pub name: String,
    /// Optional human-readable summary.
    pub description: Option<String>,
    /// Declared prompt arguments.
    pub arguments: Vec<McpPromptArgumentSpec>,
    /// Prompt template supporting `{{arg}}`, `{arg}`, `$1`..`$9`, and `$ARGUMENTS`.
    pub template: String,
}

impl McpPromptDefinition {
    /// Return the canonical slash command trigger (`/mcp:<server>:<name>`).
    #[must_use]
    pub fn slash_command(&self) -> String {
        format!("{MCP_SLASH_COMMAND_PREFIX}{}:{}", self.server, self.name)
    }
}

/// Parsed `/mcp:<server>:<prompt> [args...]` invocation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpSlashInvocation {
    /// Original slash command input string.
    pub raw_command: String,
    /// Target MCP server name.
    pub server: String,
    /// Target MCP prompt name.
    pub prompt_name: String,
    /// Positional arguments in order.
    pub positional_args: Vec<String>,
    /// Named arguments (`key=value` or `--key value`).
    pub named_args: BTreeMap<String, String>,
}

/// Expanded prompt output produced by executing `/mcp:<server>:<prompt>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpandedMcpSlashPrompt {
    /// Canonical slash command (`/mcp:<server>:<prompt>`).
    pub slash_command: String,
    /// Target MCP server name.
    pub server: String,
    /// Target MCP prompt name.
    pub prompt_name: String,
    /// Rendered prompt text ready for turn execution.
    pub rendered_prompt: String,
    /// Arguments bound during template rendering.
    pub applied_arguments: BTreeMap<String, String>,
}

/// Parse a `/mcp:<server>:<prompt> [args...]` command line into [`McpSlashInvocation`].
#[must_use]
pub fn parse_mcp_slash_command(input: &str) -> Option<McpSlashInvocation> {
    let trimmed = input.trim();
    let rest = trimmed.strip_prefix(MCP_SLASH_COMMAND_PREFIX)?;
    let mut parts = rest.split_whitespace();
    let head = parts.next()?;
    let (server, prompt_name) = head.split_once(':')?;
    if server.trim().is_empty() || prompt_name.trim().is_empty() {
        return None;
    }

    let mut positional_args = Vec::new();
    let mut named_args = BTreeMap::new();
    let tokens: Vec<&str> = parts.collect();
    let mut idx = 0usize;
    while let Some(&tok) = tokens.get(idx) {
        if let Some(flag_key) = tok.strip_prefix("--") {
            if let Some((k, v)) = flag_key.split_once('=') {
                named_args.insert(k.to_owned(), v.trim_matches('"').to_owned());
            } else if let Some(&next_tok) = tokens.get(idx + 1)
                && !next_tok.starts_with("--")
            {
                named_args.insert(flag_key.to_owned(), next_tok.trim_matches('"').to_owned());
                idx += 1;
            } else {
                named_args.insert(flag_key.to_owned(), "true".to_owned());
            }
        } else if let Some((k, v)) = tok.split_once('=') {
            named_args.insert(k.to_owned(), v.trim_matches('"').to_owned());
        } else {
            positional_args.push(tok.trim_matches('"').to_owned());
        }
        idx += 1;
    }

    Some(McpSlashInvocation {
        raw_command: trimmed.to_owned(),
        server: server.trim().to_owned(),
        prompt_name: prompt_name.trim().to_owned(),
        positional_args,
        named_args,
    })
}

/// Registry and execution runtime for `/mcp:<server>:<prompt>` slash commands.
#[derive(Debug, Default)]
pub struct McpSlashCommandRuntime {
    prompts: RwLock<BTreeMap<(String, String), McpPromptDefinition>>,
}

impl McpSlashCommandRuntime {
    /// Create an empty [`McpSlashCommandRuntime`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            prompts: RwLock::new(BTreeMap::new()),
        }
    }

    /// Register a single [`McpPromptDefinition`] as `/mcp:<server>:<name>`.
    pub fn register_prompt(&self, def: McpPromptDefinition) {
        match self.prompts.write() {
            Ok(mut guard) => {
                guard.insert((def.server.clone(), def.name.clone()), def);
            }
            Err(poisoned) => {
                tracing::warn!("McpSlashCommandRuntime write lock poisoned: {poisoned}");
                let mut guard = poisoned.into_inner();
                guard.insert((def.server.clone(), def.name.clone()), def);
            }
        }
    }

    /// Register all prompts discovered from an MCP server (`prompts/list`).
    pub fn register_server_prompts(&self, server: &str, defs: Vec<McpPromptDefinition>) {
        for mut def in defs {
            server.clone_into(&mut def.server);
            self.register_prompt(def);
        }
    }

    /// Return all registered `/mcp:<server>:<prompt>` slash command names sorted alphabetically.
    #[must_use]
    pub fn list_registered_slash_commands(&self) -> Vec<String> {
        let guard = match self.prompts.read() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!("McpSlashCommandRuntime read lock poisoned: {poisoned}");
                poisoned.into_inner()
            }
        };
        guard
            .values()
            .map(McpPromptDefinition::slash_command)
            .collect()
    }

    /// Expand a `/mcp:<server>:<prompt> [args...]` invocation into an [`ExpandedMcpSlashPrompt`].
    ///
    /// # Errors
    /// Returns a descriptive error string if the prompt is not registered or a required argument is missing.
    pub fn execute_mcp_slash_command(&self, input: &str) -> Result<ExpandedMcpSlashPrompt, String> {
        let inv = parse_mcp_slash_command(input)
            .ok_or_else(|| format!("Invalid MCP slash command syntax: '{input}'"))?;

        let guard = match self.prompts.read() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!("McpSlashCommandRuntime read lock poisoned: {poisoned}");
                poisoned.into_inner()
            }
        };

        let def = guard
            .get(&(inv.server.clone(), inv.prompt_name.clone()))
            .cloned()
            .ok_or_else(|| {
                format!(
                    "MCP prompt '/mcp:{}:{}' is not registered",
                    inv.server, inv.prompt_name
                )
            })?;
        drop(guard);

        let mut bound = inv.named_args.clone();
        for (idx, arg_spec) in def.arguments.iter().enumerate() {
            if !bound.contains_key(&arg_spec.name)
                && let Some(pos_val) = inv.positional_args.get(idx)
            {
                bound.insert(arg_spec.name.clone(), pos_val.clone());
            }
            if arg_spec.required && !bound.contains_key(&arg_spec.name) {
                return Err(format!(
                    "Missing required argument '{}' for {}",
                    arg_spec.name,
                    def.slash_command()
                ));
            }
        }

        let mut rendered = def.template.clone();
        for (k, v) in &bound {
            rendered = rendered.replace(&format!("{{{{{k}}}}}"), v);
            rendered = rendered.replace(&format!("{{{k}}}"), v);
        }
        for (idx, pos_val) in inv.positional_args.iter().enumerate() {
            let placeholder = format!("${}", idx + 1);
            rendered = rendered.replace(&placeholder, pos_val);
        }
        let all_args_joined = inv.positional_args.join(" ");
        rendered = rendered.replace("$ARGUMENTS", &all_args_joined);

        Ok(ExpandedMcpSlashPrompt {
            slash_command: def.slash_command(),
            server: def.server,
            prompt_name: def.name,
            rendered_prompt: rendered,
            applied_arguments: bound,
        })
    }
}

/// Global singleton [`McpSlashCommandRuntime`] shared by `flm chat`, `flm acp`, and `--command`.
#[must_use]
pub fn global_mcp_slash_runtime() -> &'static Arc<McpSlashCommandRuntime> {
    static RUNTIME: OnceLock<Arc<McpSlashCommandRuntime>> = OnceLock::new();
    RUNTIME.get_or_init(|| Arc::new(McpSlashCommandRuntime::new()))
}

/// Format a prompt combined with piped `stdin` wrapped in `<piped_stdin>...</piped_stdin>`.
#[must_use]
pub fn build_piped_stdin_prompt(prompt: Option<&str>, piped_stdin: &str) -> String {
    let trimmed_stdin = piped_stdin.trim_end_matches('\n');
    let base_prompt = prompt
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("Analyze and explain the provided stdin input.");
    if trimmed_stdin.is_empty() {
        base_prompt.to_owned()
    } else {
        let escaped_stdin = trimmed_stdin.replace("</piped_stdin>", "<\\/piped_stdin>");
        format!("<piped_stdin>\n{escaped_stdin}\n</piped_stdin>\n\n{base_prompt}")
    }
}

/// Receipt returned by executing a headless piped or `--format json|ndjson` CLI turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeadlessTurnReceipt {
    /// Execution status (`"completed"`).
    pub status: String,
    /// Output format (`"json"`, `"ndjson"`, `"markdown"`, `"text"`).
    pub format: String,
    /// Session ID (`resumed`, `forked`, `continued`, or `ephemeral`).
    pub session_id: String,
    /// Whether the session was forked (`--fork`).
    pub forked: bool,
    /// Active agent profile (`"build"`, `"plan"`, `"explore"`, etc.).
    pub agent_profile: String,
    /// Resolved prompt including `<piped_stdin>`, `<mcp_resource>`, or `/mcp:` expansion.
    pub prompt: String,
    /// Number of bytes read from piped `stdin`.
    pub piped_stdin_bytes: usize,
    /// Assistant response text.
    pub response: String,
    /// Generated NDJSON lines when `format == Ndjson`.
    pub ndjson_events: Vec<String>,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum HeadlessNdjsonEvent<'a> {
    TurnStart {
        session_id: &'a str,
        agent_profile: &'a str,
        forked: bool,
        piped_stdin_bytes: usize,
    },
    Delta {
        session_id: &'a str,
        text: &'a str,
    },
    TurnComplete {
        session_id: &'a str,
        status: &'static str,
        response: &'a str,
    },
}

fn build_headless_ndjson_events(
    session_id: &str,
    agent_profile: &str,
    forked: bool,
    piped_stdin_bytes: usize,
    response: &str,
) -> Vec<String> {
    let mut ndjson_events = Vec::with_capacity(3);
    for ev in [
        HeadlessNdjsonEvent::TurnStart {
            session_id,
            agent_profile,
            forked,
            piped_stdin_bytes,
        },
        HeadlessNdjsonEvent::Delta {
            session_id,
            text: response,
        },
        HeadlessNdjsonEvent::TurnComplete {
            session_id,
            status: "completed",
            response,
        },
    ] {
        match serde_json::to_string(&ev) {
            Ok(s) if !s.is_empty() => ndjson_events.push(s),
            Ok(_) => {}
            Err(err) => tracing::warn!("failed to serialize headless ndjson event: {err}"),
        }
    }
    ndjson_events
}

fn resolve_headless_base_prompt(
    prompt: Option<&str>,
    piped_stdin: &str,
    opts: &ChatLaunchOptions,
) -> flm_common::Result<String> {
    if let Some(cmd) = &opts.initial_slash_command {
        let trimmed = cmd.trim();
        if trimmed.starts_with(MCP_SLASH_COMMAND_PREFIX) {
            return Ok(global_mcp_slash_runtime()
                .execute_mcp_slash_command(trimmed)
                .map_err(flm_common::Error::Config)?
                .rendered_prompt);
        }
        return Ok(trimmed.to_owned());
    }
    if let Some(p) = prompt
        && p.trim_start().starts_with(MCP_SLASH_COMMAND_PREFIX)
    {
        return Ok(global_mcp_slash_runtime()
            .execute_mcp_slash_command(p)
            .map_err(flm_common::Error::Config)?
            .rendered_prompt);
    }
    Ok(build_piped_stdin_prompt(prompt, piped_stdin))
}

const EXT_GGUF: &str = "gguf";

fn find_single_gguf_in_dir(
    dir: &std::path::Path,
) -> flm_common::Result<Option<std::path::PathBuf>> {
    if !dir.is_dir() {
        return Ok(None);
    }
    let entries = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(err) => {
            tracing::trace!(path = %dir.display(), error = %err, "cannot scan directory for .gguf checkpoint");
            return Ok(None);
        }
    };
    let mut gguf_files = Vec::new();
    for entry_res in entries {
        match entry_res {
            Ok(entry) => {
                let path = entry.path();
                if crate::backend::gguf::is_gguf_file(&path) {
                    let is_mmproj = path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.to_ascii_lowercase().contains("mmproj"));
                    if !is_mmproj {
                        gguf_files.push(path);
                    }
                }
            }
            Err(err) => {
                tracing::trace!(error = %err, "skipping unreadable dir entry during .gguf lookup");
            }
        }
    }
    gguf_files.sort();
    match gguf_files.len() {
        0 => Ok(None),
        1 => Ok(gguf_files.into_iter().next()),
        count => {
            let names: Vec<String> = gguf_files
                .iter()
                .map(|p| {
                    p.file_name().map_or_else(
                        || p.display().to_string(),
                        |n| n.to_string_lossy().into_owned(),
                    )
                })
                .collect();
            Err(flm_common::Error::Config(format!(
                "Ambiguous directory '{}': found {count} .gguf checkpoints ({}); pass the explicit .gguf file path.",
                dir.display(),
                names.join(", ")
            )))
        }
    }
}

fn resolve_headless_store_dir(
    backend: &dyn flm_chat::InferenceBackend,
) -> (std::path::PathBuf, Option<tempfile::TempDir>) {
    let has_explicit_store = flm_config::cli_store_dir_override().is_some()
        || std::env::var_os(flm_config::FLM_STORE_DIR_ENV_VAR).is_some();
    if !has_explicit_store && backend.caps().execution_path == flm_agent::ExecutionPath::Mock {
        return crate::cmd::chat::resolve_store_dir(true);
    }
    (flm_config::resolve_shared_store_dir(None), None)
}

fn resolve_in_process_inference_backend(
    model_hint: &str,
    workdir: &std::path::Path,
    cfg: &flm_config::FlmConfig,
) -> flm_common::Result<Arc<dyn flm_chat::InferenceBackend>> {
    let requested = if model_hint.trim().is_empty() {
        std::path::Path::new(".")
    } else {
        std::path::Path::new(model_hint.trim())
    };
    if let Some((remote_backend, _summary)) = crate::cmd::chat::resolve_remote_backend_from_params(
        requested, None, None, None, None, cfg,
    )? {
        return Ok(Arc::new(remote_backend));
    }
    let direct_candidate = if requested.is_absolute() {
        requested.to_path_buf()
    } else {
        workdir.join(requested)
    };
    if crate::backend::gguf::is_gguf_file(requested) {
        let engine = crate::backend::load_engine_with_slots(
            requested,
            None,
            crate::backend::BackendKind::Auto,
            false,
            None,
        )?;
        let (local_backend, _plan) =
            crate::backend::build_local_runtime_backend_from_engine(engine, None, None, false)?;
        return Ok(local_backend);
    }
    if crate::backend::gguf::is_gguf_file(&direct_candidate) {
        let engine = crate::backend::load_engine_with_slots(
            &direct_candidate,
            None,
            crate::backend::BackendKind::Auto,
            false,
            None,
        )?;
        let (local_backend, _plan) =
            crate::backend::build_local_runtime_backend_from_engine(engine, None, None, false)?;
        return Ok(local_backend);
    }
    let initial_dir = crate::backend::model_dir_resolver::resolve_model_dir_in(requested, workdir);
    let resolved_dir = crate::backend::ensure_or_pull_hf_model_dir(requested, &initial_dir);
    if crate::backend::gguf::is_gguf_file(&resolved_dir)
        || resolved_dir
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case(EXT_GGUF))
    {
        let engine = crate::backend::load_engine_with_slots(
            &resolved_dir,
            None,
            crate::backend::BackendKind::Auto,
            false,
            None,
        )?;
        let (local_backend, _plan) =
            crate::backend::build_local_runtime_backend_from_engine(engine, None, None, false)?;
        return Ok(local_backend);
    }
    if let Some(gguf_file) = find_single_gguf_in_dir(&resolved_dir)? {
        let engine = crate::backend::load_engine_with_slots(
            &gguf_file,
            None,
            crate::backend::BackendKind::Auto,
            false,
            None,
        )?;
        let (local_backend, _plan) =
            crate::backend::build_local_runtime_backend_from_engine(engine, None, None, false)?;
        return Ok(local_backend);
    }
    if !resolved_dir.join(crate::backend::FILE_CONFIG_JSON).exists() {
        return Err(flm_common::Error::Config(
            crate::backend::format_missing_model_config_error(requested, &resolved_dir),
        ));
    }
    let engine = crate::backend::load_engine_with_slots(
        &resolved_dir,
        None,
        crate::backend::BackendKind::Auto,
        false,
        None,
    )?;
    let (local_backend, _plan) =
        crate::backend::build_local_runtime_backend_from_engine(engine, None, None, false)?;
    Ok(local_backend)
}

#[derive(Debug, Clone, Default)]
pub(crate) struct HeadlessConversationTarget {
    pub(crate) resume_id: Option<String>,
    pub(crate) continue_session: bool,
    pub(crate) fork: bool,
}

async fn resolve_headless_conversation_id(
    app: &flm_chat::ChatApp,
    preset_id: flm_chat::PresetId,
    target: &HeadlessConversationTarget,
) -> flm_common::Result<(flm_chat::ConversationId, Option<String>)> {
    let base_conv = if let Some(ref explicit_id) = target.resume_id {
        let candidate = flm_chat::ConversationId::new(explicit_id.as_str());
        if app.get_conversation(&candidate).await.is_ok() {
            Some(candidate)
        } else {
            tracing::warn!(
                resume_id = %explicit_id,
                "Requested headless --resume conversation ID not found in store; starting a new conversation"
            );
            None
        }
    } else if target.continue_session {
        match app.conversations(flm_chat::Page::default()).await {
            Ok(list) => list.into_iter().next().map(|summary| summary.id),
            Err(err) => {
                tracing::debug!(error = %err, "failed listing conversations for --continue");
                None
            }
        }
    } else {
        None
    };

    if let Some(existing_id) = base_conv {
        if target.fork {
            let forked = app
                .fork_conversation(&existing_id, None, None)
                .await
                .map_err(|e| flm_common::Error::Config(e.to_string()))?;
            let id_str = forked.conversation_id.as_str().to_owned();
            return Ok((forked.conversation_id, Some(id_str)));
        }
        let id_str = existing_id.as_str().to_owned();
        return Ok((existing_id, Some(id_str)));
    }

    let fresh_id = app
        .create_conversation(preset_id)
        .await
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    let returned_id = if target.resume_id.is_some() || target.continue_session {
        None
    } else {
        Some(fresh_id.as_str().to_owned())
    };
    Ok((fresh_id, returned_id))
}

async fn execute_chat_app_turn_or_slash(
    explicit_backend: Option<Arc<dyn flm_chat::InferenceBackend>>,
    model_hint: &str,
    agent_profile: &str,
    prompt_or_slash: &str,
    target: &HeadlessConversationTarget,
) -> flm_common::Result<(String, usize, Option<String>)> {
    let workdir = std::env::current_dir().unwrap_or_else(|err| {
        tracing::debug!(error = %err, "Failed reading current_dir for headless ChatApp turn");
        std::path::PathBuf::from(".")
    });
    Box::pin(execute_chat_app_turn_in_workdir_with_target(
        explicit_backend,
        model_hint,
        agent_profile,
        &workdir,
        prompt_or_slash,
        target,
    ))
    .await
}

pub(crate) async fn execute_chat_app_turn_in_workdir(
    explicit_backend: Option<Arc<dyn flm_chat::InferenceBackend>>,
    model_hint: &str,
    agent_profile: &str,
    workdir: &std::path::Path,
    prompt_or_slash: &str,
) -> flm_common::Result<(String, usize)> {
    let (text, chunks, _resolved_sid) = Box::pin(execute_chat_app_turn_in_workdir_with_target(
        explicit_backend,
        model_hint,
        agent_profile,
        workdir,
        prompt_or_slash,
        &HeadlessConversationTarget::default(),
    ))
    .await?;
    Ok((text, chunks))
}

async fn execute_chat_app_turn_in_workdir_with_target(
    explicit_backend: Option<Arc<dyn flm_chat::InferenceBackend>>,
    model_hint: &str,
    agent_profile: &str,
    workdir: &std::path::Path,
    prompt_or_slash: &str,
    target: &HeadlessConversationTarget,
) -> flm_common::Result<(String, usize, Option<String>)> {
    let (_resolved_workdir, loaded) =
        crate::cmd::chat::resolve_cli_workdir_and_config(Some(workdir), None)?;
    let backend = match explicit_backend {
        Some(b) => b,
        None => resolve_in_process_inference_backend(model_hint, workdir, &loaded.config)?,
    };
    let is_mock_backend = backend.caps().execution_path == flm_agent::ExecutionPath::Mock;
    let raw_model_id = backend.model_id().trim();
    let backend_model_id = if raw_model_id.is_empty() && is_mock_backend {
        MOCK_BACKEND_DEFAULT_MODEL_ID.to_owned()
    } else {
        raw_model_id.to_owned()
    };
    let (store_dir, temp_guard) = resolve_headless_store_dir(backend.as_ref());
    let isolated_models_dir = temp_guard
        .is_some()
        .then(|| store_dir.join(MOCK_ISOLATED_MODELS_SUBDIR));
    let mut chat_cfg =
        crate::cmd::chat::build_cli_chat_config(store_dir, &loaded.config, workdir, None, false);
    if let Some(mock_models_dir) = isolated_models_dir {
        chat_cfg.models_dir = Some(mock_models_dir);
    }
    chat_cfg.auto_title = false;
    let app = flm_chat::ChatApp::open(chat_cfg, backend)
        .await
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    app.set_model_status(&backend_model_id, flm_chat::ModelStatus::Ready, None)
        .await;

    let mut preset = flm_chat::Preset::default_assistant();
    preset.model = (!backend_model_id.trim().is_empty()).then_some(backend_model_id);
    if let Some(prof) = loaded.config.agents.get(agent_profile) {
        if let Some(ref sys) = prof.system_prompt {
            sys.clone_into(&mut preset.system_prompt);
        }
        if let Some(t) = prof.temperature {
            preset.temperature = t;
        }
        if let Some(tp) = prof.top_p {
            preset.top_p = tp;
        }
    }
    let preset_id = preset.id.clone();
    app.presets().write().await.register(preset);
    let (conv_id, resolved_session_id) =
        resolve_headless_conversation_id(&app, preset_id, target).await?;

    let trimmed = prompt_or_slash.trim_start();
    if trimmed.starts_with('/') {
        let outcome = app
            .execute_slash_command(&conv_id, trimmed.trim_end())
            .await
            .map_err(|e| flm_common::Error::Config(e.to_string()))?;
        return Ok((outcome.to_display_markdown(), 1, resolved_session_id));
    }

    let mut stream = app
        .send(conv_id, flm_chat::UserInput::text(prompt_or_slash))
        .await
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    let mut assembled = String::new();
    let mut chunks = 0usize;
    while let Some(event) = stream.next().await {
        match event {
            flm_chat::ChatEvent::Delta { text } => {
                assembled.push_str(&text);
                chunks += 1;
            }
            flm_chat::ChatEvent::Error(err) => {
                return Err(flm_common::Error::Config(err.to_string()));
            }
            _ => {}
        }
    }
    Ok((assembled, chunks.max(1), resolved_session_id))
}

/// Execute a non-interactive headless turn for piped `stdin` or `flm run --prompt ... --format json|ndjson`.
///
/// # Errors
/// Returns [`flm_common::Error`] if slash expansion, backend resolution, or turn execution fails.
pub fn execute_headless_pipe_turn(
    prompt: Option<&str>,
    piped_stdin: &str,
    format: CliOutputFormat,
    opts: &ChatLaunchOptions,
) -> flm_common::Result<HeadlessTurnReceipt> {
    execute_headless_pipe_turn_with_backend(prompt, piped_stdin, format, opts, None)
}

/// Execute a non-interactive headless turn with an optional pre-resolved [`flm_chat::InferenceBackend`].
///
/// # Errors
/// Returns [`flm_common::Error`] if slash expansion, backend resolution, or turn execution fails.
pub fn execute_headless_pipe_turn_with_backend(
    prompt: Option<&str>,
    piped_stdin: &str,
    format: CliOutputFormat,
    opts: &ChatLaunchOptions,
    backend: Option<Arc<dyn flm_chat::InferenceBackend>>,
) -> flm_common::Result<HeadlessTurnReceipt> {
    let base_prompt = resolve_headless_base_prompt(prompt, piped_stdin, opts)?;
    let ide_snap = global_ide_context_hub().latest_snapshot();
    let ide_pair = ide_snap
        .as_ref()
        .map(|s| (s.chip_label.as_str(), s.context_markdown.as_str()));

    let resolved = resolve_composer_submission_with_global_mcp(&base_prompt, ide_pair)
        .unwrap_or_else(|err| {
            tracing::debug!("failed to resolve composer submission with global mcp: {err}");
            crate::cmd::chat::composer::ComposerResolvedSubmission {
                original_text: base_prompt.clone(),
                expanded_prompt: base_prompt.clone(),
                mcp_mentions: Vec::new(),
                mcp_attachments: Vec::new(),
                ide_chip: ide_pair.map(|(c, _)| c.to_owned()),
            }
        });

    let base_session = if let Some(id) = &opts.resume_id {
        id.clone()
    } else if opts.continue_session {
        "session-continued-latest".to_owned()
    } else {
        format!("session-{}", flm_common::Clock::now_epoch_ms())
    };
    let session_id = if opts.fork {
        format!("{base_session}-fork")
    } else {
        base_session
    };
    let agent_profile = opts
        .agent_profile
        .clone()
        .unwrap_or_else(|| "build".to_owned());

    let conv_target = HeadlessConversationTarget {
        resume_id: opts.resume_id.clone(),
        continue_session: opts.continue_session,
        fork: opts.fork,
    };

    let run_headless_future = || -> flm_common::Result<(String, Option<String>)> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(flm_common::Error::Io)?;
        if let Some(url) = &opts.attach_url {
            let transport = RemoteHttpSseChatTransport::new(url.clone());
            let stream_rec = rt
                .block_on(transport.send_turn_and_stream(&session_id, &resolved.expanded_prompt))?;
            Ok((stream_rec.assistant_text, None))
        } else {
            let transport = match backend {
                Some(b) => InProcessChatTransport::with_backend(".", b),
                None => InProcessChatTransport::new("."),
            };
            let (assistant_text, chunk_count, resolved_sid) =
                rt.block_on(execute_chat_app_turn_or_slash(
                    transport.backend,
                    &transport.model_name,
                    &agent_profile,
                    &resolved.expanded_prompt,
                    &conv_target,
                ))?;
            tracing::trace!(chunk_count, "completed headless pipe turn");
            Ok((assistant_text, resolved_sid))
        }
    };

    let (response, resolved_sid_opt) = if tokio::runtime::Handle::try_current().is_ok() {
        std::thread::scope(|s| {
            s.spawn(run_headless_future).join().map_err(|_panic| {
                flm_common::Error::Config("headless turn worker thread panicked".to_owned())
            })?
        })?
    } else {
        run_headless_future()?
    };
    let session_id = resolved_sid_opt.unwrap_or(session_id);

    let ndjson_events = build_headless_ndjson_events(
        &session_id,
        &agent_profile,
        opts.fork,
        piped_stdin.len(),
        &response,
    );

    let receipt = HeadlessTurnReceipt {
        status: "completed".to_owned(),
        format: format.as_str().to_owned(),
        session_id,
        forked: opts.fork,
        agent_profile,
        prompt: resolved.expanded_prompt,
        piped_stdin_bytes: piped_stdin.len(),
        response,
        ndjson_events,
    };

    match format {
        CliOutputFormat::Json => match serde_json::to_string(&receipt) {
            Ok(s) => crate::out_println!("{s}"),
            Err(err) => {
                tracing::warn!("failed to serialize headless receipt to JSON: {err}");
            }
        },
        CliOutputFormat::Ndjson | CliOutputFormat::StreamJson => {
            for line in &receipt.ndjson_events {
                crate::out_println!("{line}");
            }
        }
        CliOutputFormat::Markdown | CliOutputFormat::Text => {
            crate::out_println!("{}", receipt.response);
        }
    }

    Ok(receipt)
}

/// Receipt produced when attaching to or resuming a session over [`ChatSessionTransport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteAttachSessionSummary {
    /// Transport kind (`"in_process"` or `"remote_http_sse"`).
    pub transport_kind: String,
    /// Remote server URL (`http://host:port` or `"in-process"`).
    pub endpoint_url: String,
    /// Resolved session ID.
    pub session_id: String,
    /// Whether the session was forked (`--fork`).
    pub forked: bool,
    /// Active agent profile (`build`, `plan`, `explore`).
    pub agent_profile: String,
    /// Server reported model name.
    pub remote_model: String,
    /// Optional response from initial prompt or `--command`.
    pub initial_turn_response: Option<String>,
}

/// Receipt from streaming a single turn over [`ChatSessionTransport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteTurnStreamReceipt {
    /// Session ID.
    pub session_id: String,
    /// Assembled assistant response text.
    pub assistant_text: String,
    /// Number of SSE delta chunks received.
    pub sse_chunks_received: usize,
}

/// Unified session transport trait abstracting in-process `ChatApp` and remote `flm serve` HTTP+SSE (`L131.A.1`).
pub trait ChatSessionTransport: Send + Sync {
    /// Identifier of the transport implementation (`"in_process"` or `"remote_http_sse"`).
    fn transport_kind(&self) -> &'static str;

    /// Connect to the session endpoint, honoring `--continue`, `--resume <id>`, `--fork`, `--agent`, and `--command`.
    fn connect_or_resume<'a>(
        &'a self,
        opts: &'a ChatLaunchOptions,
    ) -> Pin<Box<dyn Future<Output = flm_common::Result<RemoteAttachSessionSummary>> + Send + 'a>>;

    /// Send a prompt turn and stream the completion chunks.
    fn send_turn_and_stream<'a>(
        &'a self,
        session_id: &'a str,
        prompt: &'a str,
    ) -> Pin<Box<dyn Future<Output = flm_common::Result<RemoteTurnStreamReceipt>> + Send + 'a>>;
}

/// In-process implementation of [`ChatSessionTransport`] backed by [`flm_chat::ChatApp`].
#[derive(Clone, Default)]
pub struct InProcessChatTransport {
    /// Model identifier or directory hint.
    pub model_name: String,
    backend: Option<Arc<dyn flm_chat::InferenceBackend>>,
}

impl std::fmt::Debug for InProcessChatTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InProcessChatTransport")
            .field("model_name", &self.model_name)
            .field("has_backend", &self.backend.is_some())
            .finish()
    }
}

impl InProcessChatTransport {
    /// Create a new [`InProcessChatTransport`] resolving local or configured remote backend on demand.
    #[must_use]
    pub fn new(model_name: impl Into<String>) -> Self {
        Self {
            model_name: model_name.into(),
            backend: None,
        }
    }

    /// Create a new [`InProcessChatTransport`] bound to an explicit [`flm_chat::InferenceBackend`].
    #[must_use]
    pub fn with_backend(
        model_name: impl Into<String>,
        backend: Arc<dyn flm_chat::InferenceBackend>,
    ) -> Self {
        Self {
            model_name: model_name.into(),
            backend: Some(backend),
        }
    }
}

impl ChatSessionTransport for InProcessChatTransport {
    fn transport_kind(&self) -> &'static str {
        "in_process"
    }

    fn connect_or_resume<'a>(
        &'a self,
        opts: &'a ChatLaunchOptions,
    ) -> Pin<Box<dyn Future<Output = flm_common::Result<RemoteAttachSessionSummary>> + Send + 'a>>
    {
        Box::pin(async move {
            let base_id = opts.resume_id.clone().unwrap_or_else(|| {
                if opts.continue_session {
                    "continued-latest".to_owned()
                } else {
                    format!("session-{}", flm_common::Clock::now_epoch_ms())
                }
            });
            let session_id = if opts.fork {
                format!("{base_id}-fork")
            } else {
                base_id
            };
            let agent_profile = opts
                .agent_profile
                .clone()
                .unwrap_or_else(|| "build".to_owned());
            let initial_input = if let Some(cmd) = &opts.initial_slash_command {
                if cmd.trim_start().starts_with(MCP_SLASH_COMMAND_PREFIX) {
                    Some(
                        global_mcp_slash_runtime()
                            .execute_mcp_slash_command(cmd)
                            .map_err(flm_common::Error::Config)?
                            .rendered_prompt,
                    )
                } else {
                    Some(cmd.trim().to_owned())
                }
            } else {
                opts.initial_prompt.clone()
            };
            let (initial_turn_response, resolved_id) = if let Some(ref p) = initial_input {
                let target = HeadlessConversationTarget {
                    resume_id: opts.resume_id.clone(),
                    continue_session: opts.continue_session,
                    fork: opts.fork,
                };
                let (assistant_text, chunk_count, maybe_resolved_id) =
                    Box::pin(execute_chat_app_turn_or_slash(
                        self.backend.clone(),
                        &self.model_name,
                        &agent_profile,
                        p,
                        &target,
                    ))
                    .await?;
                tracing::trace!(chunk_count, "completed initial in-process headless turn");
                (Some(assistant_text), maybe_resolved_id)
            } else {
                let workdir = std::env::current_dir().unwrap_or_else(|err| {
                    tracing::debug!(error = %err, "Failed reading current_dir in connect_or_resume");
                    std::path::PathBuf::from(".")
                });
                let loaded = flm_config::ConfigLoader::new()
                    .with_workdir(&workdir)
                    .load()
                    .map_err(|e| flm_common::Error::Config(e.to_string()))?;
                if self.backend.is_none() {
                    let backend = resolve_in_process_inference_backend(
                        &self.model_name,
                        &workdir,
                        &loaded.config,
                    )?;
                    tracing::trace!(path = ?backend.caps().execution_path, "verified in-process backend");
                }
                (None, None)
            };
            let final_session_id = resolved_id.unwrap_or(session_id);
            Ok(RemoteAttachSessionSummary {
                transport_kind: self.transport_kind().to_owned(),
                endpoint_url: "in-process".to_owned(),
                session_id: final_session_id,
                forked: opts.fork,
                agent_profile,
                remote_model: self.model_name.clone(),
                initial_turn_response,
            })
        })
    }

    fn send_turn_and_stream<'a>(
        &'a self,
        session_id: &'a str,
        prompt: &'a str,
    ) -> Pin<Box<dyn Future<Output = flm_common::Result<RemoteTurnStreamReceipt>> + Send + 'a>>
    {
        Box::pin(async move {
            let target = HeadlessConversationTarget {
                resume_id: Some(session_id.to_owned()),
                continue_session: false,
                fork: false,
            };
            let (assistant_text, sse_chunks_received, resolved_id) =
                Box::pin(execute_chat_app_turn_or_slash(
                    self.backend.clone(),
                    &self.model_name,
                    "build",
                    prompt,
                    &target,
                ))
                .await?;
            Ok(RemoteTurnStreamReceipt {
                session_id: resolved_id.unwrap_or_else(|| session_id.to_owned()),
                assistant_text,
                sse_chunks_received,
            })
        })
    }
}

#[cfg(test)]
mod gguf_lookup_tests {
    use super::find_single_gguf_in_dir;

    #[test]
    fn find_single_gguf_ignores_mmproj_and_rejects_ambiguous_dirs() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("mmproj-model-f16.gguf"), b"mmproj").expect("write mmproj");
        assert!(
            find_single_gguf_in_dir(dir.path())
                .expect("mmproj-only lookup should succeed with None")
                .is_none()
        );

        let model_a = dir.path().join("alpha-q4.gguf");
        std::fs::write(&model_a, b"gguf-a").expect("write alpha");
        assert_eq!(
            find_single_gguf_in_dir(dir.path()).expect("single gguf succeeds"),
            Some(model_a)
        );

        std::fs::write(dir.path().join("beta-q8.gguf"), b"gguf-b").expect("write beta");
        let err = find_single_gguf_in_dir(dir.path())
            .expect_err("ambiguous directory with two model gguf files must fail loudly");
        let msg = err.to_string();
        assert!(
            msg.contains("alpha-q4.gguf") && msg.contains("beta-q8.gguf"),
            "{msg}"
        );
    }
}
