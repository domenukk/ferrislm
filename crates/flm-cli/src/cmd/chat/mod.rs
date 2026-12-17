//! Interactive multi-turn chat REPL driving `ChatApp` and `LocalBackend`.

use std::{
    io::{self, Write},
    path::{Path, PathBuf},
    sync::Arc,
};

use flm_chat::{ChatApp, DEFAULT_MODEL_NAME, ModelStatus, Preset, PresetId, UserInput};
use flm_common::Result;

use crate::{
    backend::BackendKind,
    cmd::turn_driver::{RenderStyle, TurnDriveOutcome, TurnDriver, ctrl_c_interrupt},
};

mod dropped_media;
pub mod headless_ci;
pub mod session_bootstrap;
pub use dropped_media::{
    ExtractedPromptMedia, extract_dropped_media_from_prompt, is_dropped_file_start,
    normalize_dropped_file_path, unwrap_triple_quoted_prompt, verify_media_magic_bytes,
};
pub use headless_ci::{
    active_cli_headless_ci_options, apply_headless_ci_options, set_cli_headless_ci_options,
};
pub use session_bootstrap::*;

pub use crate::cmd::mcp::runtime::HeadlessCiOptions;

const REPL_PROMPT: &str = ">>> ";
const ASST_PROMPT: &str = "Assistant: ";
const CMD_REFS: &str = "/refs";
const CMD_TRAJECTORY: &str = "/trajectory";
const EXIT_GOODBYE: &str = "Goodbye!";
const EXIT_CHAT: &str = "\nExiting chat.";
const SESSION_DIVIDER: &str = "============================================================";
const SESSION_HELP: &str = "Type '/refs' to list trajectory handles (@turn:N, @think:last, @tool:id, @artifact:id), or 'exit'/'quit' to end.";
const EPHEMERAL_NOTICE: &str = "Mode: Ephemeral (Anonymous - no persistent disk history)";
const SMALL_CONTEXT_THRESHOLD_TOKENS: flm_agent::TokenCount = flm_agent::TokenCount(1024);

/// Arguments for running an interactive multi-turn chat REPL session.
#[derive(Debug, Clone)]
pub struct ChatArgs<'a> {
    /// Path to model directory.
    pub model_dir: &'a Path,
    /// Explicit architecture override.
    pub arch: Option<&'a str>,
    /// Optional system prompt instructions.
    pub system_prompt: Option<&'a str>,
    /// Sampling temperature override.
    pub temp: Option<f32>,
    /// Maximum tokens per response.
    pub max_tokens: Option<usize>,
    /// Whether to force greedy sampling.
    pub greedy: bool,
    /// Force reasoning/thinking mode on.
    pub thinking: bool,
    /// Force reasoning/thinking mode off.
    pub no_thinking: bool,
    /// Optional explicit reasoning token budget per turn (`--reasoning-budget`).
    pub reasoning_budget: Option<usize>,
    /// Whether to run session in ephemeral anonymous mode without saving history.
    pub ephemeral: bool,
    /// Execution backend to use for compute.
    pub backend: BackendKind,
    /// Disable speculative lookahead prerouter.
    pub no_prerouter: bool,
    /// Optional expert LRU slot capacity override.
    pub slots: Option<usize>,
    /// Whether to resume in-flight turns and restore session state.
    pub resume: bool,
    /// Optional remote API provider (`gemini`, `openai`, `openrouter`, `custom`).
    pub provider: Option<&'a str>,
    /// Optional API key (`AQ....`, `AIza...`, `sk-...`, or `env:VAR_NAME`).
    pub api_key: Option<&'a str>,
    /// Optional remote HTTP(S) endpoint URL override.
    pub remote_url: Option<&'a str>,
    /// Optional remote model identifier override (`gemini-2.5-pro`, `gpt-4o`, etc.).
    pub remote_model: Option<&'a str>,
    /// Optional declarative agent profile override (`build`, `plan`, `explore`, `verify`, etc.).
    pub agent_profile: Option<&'a str>,
    /// Optional initial slash command to execute upon session launch (`--command <slash_cmd>`).
    pub initial_slash_command: Option<&'a str>,
}

const EPHEMERAL_DIR_PREFIX: &str = "flm_ephemeral_";
const EPHEMERAL_FALLBACK_SUBDIR: &str = "flm_ephemeral";

/// Resolves storage directory for the session, returning a temp directory handle if ephemeral
/// and delegating persistent sessions directly to [`flm_config::resolve_shared_store_dir`].
#[must_use]
pub fn resolve_store_dir(ephemeral: bool) -> (PathBuf, Option<tempfile::TempDir>) {
    if ephemeral {
        match tempfile::Builder::new()
            .prefix(EPHEMERAL_DIR_PREFIX)
            .tempdir()
        {
            Ok(tmp) => {
                let path = tmp.path().to_path_buf();
                (path, Some(tmp))
            }
            Err(e) => {
                tracing::warn!("failed to create tempdir: {e}");
                let fallback = std::env::temp_dir().join(EPHEMERAL_FALLBACK_SUBDIR);
                if let Err(e) = std::fs::create_dir_all(&fallback) {
                    tracing::warn!("failed to create fallback ephemeral dir: {e}");
                }
                (fallback, None)
            }
        }
    } else {
        (flm_config::resolve_shared_store_dir(None), None)
    }
}

/// Builds the system prompt for `flm chat` by rendering the base system prompt with
/// available tools first, followed by `<project_context>` if present (`L80.B.7`).
///
/// Placing `<project_context>` after the static `Available tools:` block preserves
/// the KV prefix cache across git commits.
#[must_use]
pub fn build_chat_system_prompt(
    base_prompt: &str,
    project_ctx: Option<&str>,
    tools: &flm_agent::ToolRegistry,
) -> String {
    let rendered_tools = flm_agent::prompts::render_agent_prompt(
        tools,
        Some(base_prompt),
        flm_agent::ToolCallingStyle::PromptedParser,
    );
    let base_rendered = rendered_tools.full_rendered.trim().to_owned();
    if let Some(pctx) = project_ctx {
        format!("{base_rendered}\n\n{pctx}")
    } else {
        base_rendered
    }
}

async fn configure_chat_preset(
    args: &ChatArgs<'_>,
    app: &ChatApp,
    project_ctx: Option<&str>,
    config: &flm_config::FlmConfig,
) -> PresetId {
    let mut preset = Preset::default_assistant();
    let profile_cfg = args.agent_profile.and_then(|name| config.agents.get(name));
    let is_custom = args.agent_profile.is_some()
        || args.system_prompt.is_some()
        || project_ctx.is_some()
        || args.temp.is_some()
        || args.greedy
        || args.max_tokens.is_some()
        || args.thinking
        || args.no_thinking;

    let backend_max_ctx = app.backend().caps().max_context_length;
    let is_small_local = backend_max_ctx <= SMALL_CONTEXT_THRESHOLD_TOKENS;
    let zone_0c_catalog = if is_small_local {
        String::new()
    } else {
        let loader = app
            .inner()
            .subsystems
            .skill_loader
            .read()
            .unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "Skill loader RwLock poisoned in chat setup; recovering inner state");
                poisoned.into_inner()
            });
        loader.render_zone_0c_catalog(&loader.loaded_skills)
    };
    let base_sys = if let Some(sys) = args.system_prompt {
        sys.to_owned()
    } else if let Some(prof_sys) = profile_cfg.and_then(|p| p.system_prompt.as_deref()) {
        prof_sys.to_owned()
    } else if is_small_local {
        flm_agent::tool_prompts::render_persona_system_prompt(
            flm_agent::tool_prompts::PersonaKind::HelpfulAssistant,
            flm_agent::tool_prompts::PersonaVerbosity::Concise,
            flm_agent::tool_prompts::PersonaTone::Direct,
        )
    } else {
        preset.system_prompt.clone()
    };
    let merged_ctx = match (project_ctx, zone_0c_catalog.is_empty()) {
        (Some(p), false) => Some(format!("{p}\n\n{zone_0c_catalog}")),
        (Some(p), true) => Some(p.to_owned()),
        (None, false) => Some(zone_0c_catalog),
        (None, true) => None,
    };
    preset.system_prompt = if let Some(ref mctx) = merged_ctx {
        format!("{base_sys}\n\n{mctx}")
    } else {
        base_sys
    };

    apply_cli_preset_sampling_overrides(
        &mut preset,
        config,
        CliPresetSamplingInputs {
            agent_profile: args.agent_profile,
            temp: args.temp,
            greedy: args.greedy,
            max_tokens: args.max_tokens,
            thinking: args.thinking,
            no_thinking: args.no_thinking,
            use_config_sampling_defaults: true,
        },
    );

    if is_custom {
        let custom_id = PresetId::new(args.agent_profile.unwrap_or("custom_cli_chat"));
        if let Some(prof_name) = args.agent_profile {
            prof_name.clone_into(&mut preset.name);
        }
        preset.id = custom_id.clone();
        app.presets().write().await.register(preset);
        custom_id
    } else {
        PresetId::assistant()
    }
}

/// Builds a [`UserInput`] from `user_text` after extracting and persisting any dropped/inline
/// image, audio, or video files (`L106.H.2`, `L209.A`).
///
/// # Errors
/// Returns [`flm_common::Error`] if any media file fails magic-byte verification or cannot be read.
pub fn build_user_input_with_dropped_media(
    store_dir: &Path,
    user_text: &str,
    thinking_override: Option<bool>,
) -> Result<(UserInput, ExtractedPromptMedia)> {
    let mut extracted = extract_dropped_media_from_prompt(user_text)?;
    let ide_snap = flm_serve::api::ide_context::global_ide_context_hub().latest_snapshot();
    let ide_pair = ide_snap
        .as_ref()
        .map(|s| (s.chip_label.as_str(), s.context_markdown.as_str()));
    if extracted
        .prompt_text
        .contains(composer::MCP_RESOURCE_MENTION_PREFIX)
        || ide_pair.is_some()
    {
        match composer::resolve_composer_submission_with_global_mcp(
            &extracted.prompt_text,
            ide_pair,
        ) {
            Ok(resolved) => extracted.prompt_text = resolved.expanded_prompt,
            Err(err) => {
                tracing::debug!(error = %err, "composer MCP submission resolution skipped");
            }
        }
    }
    let mut att_refs = Vec::with_capacity(extracted.attachments.len());
    if !extracted.attachments.is_empty() {
        let blobs_dir = store_dir.join(flm_chat::attachments::DIR_ATTACHMENTS);
        if let Err(err) = std::fs::create_dir_all(&blobs_dir) {
            tracing::warn!(error = %err, "Failed creating attachments directory");
        }
        for (att_ref, raw_bytes) in &extracted.attachments {
            let blob_path = blobs_dir.join(format!(
                "{}.{}",
                att_ref.hash,
                flm_chat::attachments::EXT_BLOB
            ));
            if let Err(err) = std::fs::write(&blob_path, raw_bytes) {
                tracing::warn!(path = %blob_path.display(), error = %err, "Failed writing attachment blob");
            }
            att_refs.push(att_ref.clone());
        }
    }

    let mut input = if att_refs.is_empty() {
        UserInput::text(extracted.prompt_text.clone())
    } else {
        UserInput::with_attachments(extracted.prompt_text.clone(), att_refs)
    };
    if let Some(think) = thinking_override {
        input = input.with_thinking(think);
    }
    Ok((input, extracted))
}

async fn stream_chat_turn(
    app: &ChatApp,
    conv_id: &flm_chat::ConversationId,
    user_text: &str,
    args: &ChatArgs<'_>,
) -> Result<TurnDriveOutcome> {
    let thinking_override = if args.thinking {
        Some(true)
    } else if args.no_thinking {
        Some(false)
    } else {
        None
    };
    let (input, _extracted) =
        build_user_input_with_dropped_media(app.store_dir(), user_text, thinking_override)?;

    let outcome = Box::pin(app.submit_or_queue_when_unavailable(conv_id.clone(), input))
        .await
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    match outcome {
        flm_chat::SubmitOrQueueOutcome::Started(mut stream) => {
            crate::out_print!("{ASST_PROMPT}");
            if let Err(e) = io::stdout().flush() {
                tracing::warn!("failed flushing stdout: {e}");
            }
            let drive_res = chat_turn_driver(app)
                .drive(&mut stream, ctrl_c_interrupt)
                .await;
            crate::out_println!();
            Ok(drive_res)
        }
        flm_chat::SubmitOrQueueOutcome::Queued {
            depth,
            pending_model_status: Some((model, status)),
            ..
        } => {
            crate::out_println!(
                "[Queued message #{depth} — model '{model}' is not available yet ({status:?}). Your message will be sent once the model is ready.]"
            );
            Ok(TurnDriveOutcome::Completed)
        }
        flm_chat::SubmitOrQueueOutcome::Queued { depth, .. } => {
            crate::out_println!(
                "[Queued message #{depth} — turn is currently active. Your message will be sent when the current turn finishes.]"
            );
            Ok(TurnDriveOutcome::Completed)
        }
    }
}

/// Terminal-backed driver for `flm chat` turns.
fn chat_turn_driver(app: &ChatApp) -> TurnDriver<'_> {
    build_cli_turn_driver(app, RenderStyle::Chat)
}

async fn print_trajectory_refs(app: &ChatApp, conv_id: &flm_chat::ConversationId) {
    match app.get_conversation(conv_id).await {
        Ok(tree) => {
            let refs = tree.list_trajectory_refs();
            if refs.is_empty() {
                crate::out_println!("No trajectory items available yet in this conversation.");
                return;
            }
            crate::out_println!("Available Trajectory References (use handle in your prompt):");
            for item in refs {
                crate::out_println!(
                    "  {:<22} | {:<26} | {}",
                    item.handle,
                    item.title,
                    item.snippet
                );
            }
        }
        Err(err) => {
            crate::out_println!("Failed to inspect conversation trajectory: {err}");
        }
    }
}

mod slash_helpers;
use slash_helpers::{
    handle_session_tracker_slash_command, repl_workspace_context, save_session_preset_overlay,
};

/// Executes an interactive REPL slash command (`/prompts`, `/bookmark`, `/compact`, `/help`, `/save`, etc.).
///
/// Returns `true` if `cmd` was handled as a slash command, or `false` if `cmd` is a regular prompt
/// or starts with a dropped file path (`L106.H.2`).
pub async fn handle_slash_command(
    app: &ChatApp,
    conv_id: &flm_chat::ConversationId,
    cmd: &str,
) -> bool {
    if is_dropped_file_start(cmd) {
        return false;
    }

    if cmd.eq_ignore_ascii_case(CMD_REFS) || cmd.eq_ignore_ascii_case(CMD_TRAJECTORY) {
        print_trajectory_refs(app, conv_id).await;
        return true;
    }
    if cmd.eq_ignore_ascii_case("/prompts") {
        match app.get_conversation(conv_id).await {
            Ok(tree) => {
                let anchors = tree.list_human_prompt_anchors();
                let table = flm_chat::trajectory_view::format_prompts_table(&anchors);
                crate::out_println!("{table}");
                return true;
            }
            Err(err) => {
                tracing::debug!("Failed to inspect prompts for conversation: {err}");
            }
        }
    }
    if !cmd.starts_with('/') {
        return false;
    }
    if cmd
        .trim_start()
        .starts_with(mcp_runtime::MCP_SLASH_COMMAND_PREFIX)
    {
        match global_mcp_slash_runtime().execute_mcp_slash_command(cmd) {
            Ok(expanded) => crate::out_println!("{}", expanded.rendered_prompt),
            Err(err) => crate::out_println!("MCP slash command error: {err}"),
        }
        return true;
    }
    if let Some(preset_raw) = cmd.strip_prefix("/save")
        && (preset_raw.is_empty() || preset_raw.starts_with(char::is_whitespace))
    {
        save_session_preset_overlay(app, preset_raw).await;
        return true;
    }
    let ws_ctx = match repl_workspace_context() {
        Ok(ctx) => ctx,
        Err(err) => {
            crate::out_println!("Command error: {err}");
            return true;
        }
    };
    match crate::cmd::tui_dashboard::dispatch_chat_app_slash_command(app, conv_id, cmd, ws_ctx)
        .await
    {
        Ok(Some(parity_out)) => {
            crate::out_println!("{parity_out}");
            return true;
        }
        Ok(None) => {}
        Err(err) => {
            crate::out_println!("Command error: {err}");
            return true;
        }
    }

    if handle_session_tracker_slash_command(cmd) {
        return true;
    }
    if cmd.eq_ignore_ascii_case("/commands") || cmd.eq_ignore_ascii_case("/help") {
        print_slash_command_catalog(app);
        return true;
    }
    if let Some(ctx_arg) = strip_slash_word(cmd, "/context") {
        if !ctx_arg.is_empty() {
            match app.inspect_context_drilldown(Some(conv_id), ctx_arg).await {
                Ok(Some(detail)) => {
                    crate::out_println!("{}", detail.render_markdown());
                    return true;
                }
                Ok(None) => {
                    crate::out_println!(
                        "Unknown context target '{ctx_arg}'. Use `/context` or `/context <system|tools|skills|memory|summary|turns|tool_name|skill_name>`."
                    );
                    return true;
                }
                Err(err) => {
                    tracing::debug!(error = %err, "inspect_context_drilldown failed in /context");
                }
            }
        }
        match app.inspect_context(Some(conv_id)).await {
            Ok(report) => {
                let viz = report.build_visualization(flm_agent::DEFAULT_CONTEXT_BAR_WIDTH);
                crate::out_println!("{}", viz.render_cli_table(true));
                return true;
            }
            Err(err) => {
                tracing::debug!(error = %err, "inspect_context failed in /context; delegating to slash command handler");
            }
        }
    }

    match app.execute_slash_command(conv_id, cmd).await {
        Ok(outcome) => render_slash_command_outcome(&outcome),
        Err(err) => crate::out_println!("Command error: {err}"),
    }
    true
}

fn strip_slash_word<'a>(input: &'a str, cmd: &str) -> Option<&'a str> {
    let prefix = input.get(..cmd.len())?;
    if !prefix.eq_ignore_ascii_case(cmd) {
        return None;
    }
    let tail = input.get(cmd.len()..)?;
    if tail.is_empty() {
        Some("")
    } else if tail.starts_with(char::is_whitespace) {
        Some(tail.trim())
    } else {
        None
    }
}

fn resolve_remote_backend_from_args_or_config(
    args: &ChatArgs<'_>,
    config: &flm_config::FlmConfig,
) -> Result<Option<(flm_chat::RemoteHttpBackend, String)>> {
    resolve_remote_backend_from_params(
        args.model_dir,
        args.provider,
        args.api_key,
        args.remote_url,
        args.remote_model,
        config,
    )
}

async fn run_chat_loop(
    args: &ChatArgs<'_>,
    resume_opts: &CliSessionResumeOptions<'_>,
    backend: Arc<dyn flm_chat::InferenceBackend>,
    config: &flm_config::FlmConfig,
    workdir: &Path,
) -> Result<()> {
    let project_ctx = crate::project_context::discover_project_context(workdir);
    let (store_dir, temp_guard) = resolve_store_dir(args.ephemeral);
    let history_path = store_dir.join("chat_history.txt");
    let mut repl = crate::repl_editor::ReplEditor::new(args.ephemeral, history_path);
    let mut effective_cfg = config.clone();
    if let Some(rb) = args.reasoning_budget {
        effective_cfg.sampling.reasoning_budget = Some(rb);
    }
    let chat_cfg = build_cli_chat_config(store_dir, &effective_cfg, workdir, args.max_tokens, true);

    let app = ChatApp::open(chat_cfg, backend)
        .await
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;

    let skill_names: Vec<String> = app
        .runtime_slash_command_descriptors()
        .into_iter()
        .filter(|d| d.source == flm_agent::commands::SlashCommandSource::Skill)
        .map(|d| d.name)
        .collect();
    repl.set_skills(skill_names);

    let preset_id = configure_chat_preset(args, &app, project_ctx.as_deref(), config).await;
    let (conv_id, resumed) =
        resolve_or_resume_cli_conversation(&app, resume_opts, preset_id).await?;
    for mut rt in resumed {
        crate::out_println!(
            "[Resuming turn {} in conversation {}...]",
            rt.turn_id,
            rt.conversation_id
        );
        crate::out_print!("{ASST_PROMPT}");
        if let Err(e) = io::stdout().flush() {
            tracing::warn!("failed flushing stdout: {e}");
        }
        let outcome = chat_turn_driver(&app)
            .drive(&mut rt.stream, ctrl_c_interrupt)
            .await;
        crate::out_println!();
        if outcome == TurnDriveOutcome::ExitRequested {
            persist_active_cli_session(&app, &conv_id).await;
            return Ok(());
        }
    }

    if let Some(cmd) = args.initial_slash_command {
        let trimmed_cmd = cmd.trim();
        if !trimmed_cmd.is_empty() && !handle_slash_command(&app, &conv_id, trimmed_cmd).await {
            tracing::warn!(
                command = %trimmed_cmd,
                "Initial --command was not recognized as a slash command"
            );
        }
    }

    loop {
        let Some(submission) = repl
            .read_next_submission(REPL_PROMPT)
            .map_err(flm_common::Error::Io)?
        else {
            crate::out_println!("{EXIT_CHAT}");
            break;
        };

        let trimmed = submission.trim();
        if is_cli_exit_command(trimmed) {
            crate::out_println!("{EXIT_GOODBYE}");
            break;
        }
        if trimmed.is_empty() || handle_slash_command(&app, &conv_id, trimmed).await {
            continue;
        }
        if Box::pin(stream_chat_turn(&app, &conv_id, trimmed, args)).await?
            == TurnDriveOutcome::ExitRequested
        {
            crate::out_println!("{EXIT_GOODBYE}");
            break;
        }
    }

    persist_active_cli_session(&app, &conv_id).await;
    if let Some(dir) = &temp_guard {
        tracing::trace!("closing ephemeral chat store: {}", dir.path().display());
    }
    Ok(())
}

/// Run an interactive multi-turn chat REPL session.
///
/// # Errors
/// Returns an error if model files cannot be loaded, or if I/O or token generation fails.
pub fn run_chat(args: &ChatArgs<'_>) -> Result<()> {
    let resume_opts = CliSessionResumeOptions::from_resume_flag(args.resume);
    run_chat_with_resume_options(args, &resume_opts)
}

/// Run an interactive multi-turn chat REPL session with explicit resume/continue/fork options (`CLI-1`).
///
/// # Errors
/// Returns an error if model files cannot be loaded, or if I/O or token generation fails.
pub fn run_chat_with_resume_options(
    args: &ChatArgs<'_>,
    resume_opts: &CliSessionResumeOptions<'_>,
) -> Result<()> {
    let (workdir, loaded_config) = resolve_cli_workdir_and_config(None, None)?;

    let ferris_banner = crate::mascot::render_default_ferris_cli_banner(
        crate::mascot::FerrisCliMood::Friendly,
        crate::mascot::ColorMode::detect(),
    );
    let backend: Arc<dyn flm_chat::InferenceBackend> = if let Some((remote_backend, summary)) =
        resolve_remote_backend_from_args_or_config(args, &loaded_config.config)?
    {
        crate::out_println!("{SESSION_DIVIDER}\n{ferris_banner}Flm Chat Session ({summary})");
        if args.ephemeral {
            crate::out_println!("{EPHEMERAL_NOTICE}");
        }
        crate::out_println!("{SESSION_HELP}\n{SESSION_DIVIDER}\nReady!");
        Arc::new(remote_backend)
    } else if super::strata_cmd::is_strata_pack(args.model_dir) {
        let strata = super::strata_cmd::load_strata_backend(args.model_dir, args.backend)?;
        crate::out_println!(
            "{SESSION_DIVIDER}\n{ferris_banner}Flm Chat Session ({})\n{}",
            args.model_dir.display(),
            super::strata_cmd::format_strata_banner(&strata)
        );
        if args.ephemeral {
            crate::out_println!("{EPHEMERAL_NOTICE}");
        }
        crate::out_println!("{SESSION_HELP}\n{SESSION_DIVIDER}\nReady!");
        strata
    } else {
        let engine = crate::backend::load_engine_with_slots(
            args.model_dir,
            args.arch,
            args.backend,
            args.no_prerouter,
            args.slots,
        )?;
        let plan = crate::backend::derive_execution_plan_for_engine(&engine, args.slots)?;
        crate::out_println!(
            "{SESSION_DIVIDER}\n{ferris_banner}Flm Chat Session ({})\n{}",
            args.model_dir.display(),
            plan.banner_summary()
        );
        if args.ephemeral {
            crate::out_println!("{EPHEMERAL_NOTICE}");
        }
        crate::out_println!(
            "{SESSION_HELP}\n{SESSION_DIVIDER}\nUploading model weights to GPU memory..."
        );
        let (local_backend, _plan) =
            build_local_runtime_from_loaded_engine(engine, args.slots, args.ephemeral, true)?;
        crate::out_println!("Ready!");
        local_backend
    };

    run_on_cli_tokio_runtime(
        true,
        run_chat_loop(args, resume_opts, backend, &loaded_config.config, &workdir),
    )
}

pub mod chat_resume;
pub use chat_resume::*;

mod ps;
pub use ps::*;

pub mod fork;
pub use fork::*;

pub mod acp;
/// Re-exported composer `@mcp:<server>:<uri>` resource attachment (`L131.C.1`).
pub mod composer {
    pub use flm_agent::mcp::composer::*;
}
pub use crate::cmd::mcp::{cli as mcp_cli, runtime as mcp_runtime};
pub mod pr_github;

/// Re-exported MCP CLI (`flm mcp auth`) and slash prompt runtime (`/mcp:<server>:<prompt>`).
pub mod mcp {
    pub use super::{mcp_cli as cli, mcp_runtime as runtime};
}

pub use mcp_runtime::{
    ChatLaunchOptions, ChatSessionTransport, CliOutputFormat, ExpandedMcpSlashPrompt,
    HeadlessTurnReceipt, InProcessChatTransport, McpPromptArgumentSpec, McpPromptDefinition,
    McpSlashCommandRuntime, McpSlashInvocation, RemoteAttachSessionSummary,
    RemoteHttpSseChatTransport, RemoteTurnStreamReceipt, build_piped_stdin_prompt,
    execute_headless_pipe_turn, execute_headless_pipe_turn_with_backend, global_mcp_slash_runtime,
    parse_mcp_slash_command, run_remote_attach_session,
};
