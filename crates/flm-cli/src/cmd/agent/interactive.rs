//! Interactive `ChatApp`-backed REPL loop, preset registration, and terminal approval prompts for `flm agent`.

use std::{
    io::{self, Write},
    path::{Path, PathBuf},
    sync::Arc,
};

use flm_agent::Permission;
use flm_chat::{ChatApp, ChatEvent, DEFAULT_MODEL_NAME, ModelStatus, Preset, PresetId, UserInput};
use flm_common::Result;

use super::{
    AGENT_HEADER, AgentArgs, EXIT_AGENT, EXIT_GOODBYE, REPL_PROMPT, SMALL_CONTEXT_THRESHOLD_TOKENS,
    TerminalApprovalDecision, parse_terminal_approval_decision, render_agent_prompt,
    render_approval_prompt,
};
use crate::cmd::{
    chat::{
        CliPresetSamplingInputs, apply_cli_agent_sandbox_and_mode,
        apply_cli_preset_sampling_overrides, build_cli_chat_config, build_cli_turn_driver,
        resolve_cli_workdir_and_config, resolve_store_dir,
    },
    turn_driver::{RenderStyle, TurnDriveOutcome, TurnDriver, ctrl_c_interrupt, read_stdin_line},
};

/// Interactive approval handler for `ChatApp` turns with multi-scope decisions (`TODO L70.B.2`).
pub async fn handle_chat_approval(
    app: &ChatApp,
    id: flm_chat::ApprovalId,
    tool: &flm_agent::ToolName,
    args: &serde_json::Value,
    permission: Permission,
) -> TerminalApprovalDecision {
    let prompt = render_approval_prompt(tool.as_str(), &permission, &args.to_string());
    crate::out_print!("{prompt}");
    if let Err(e) = io::stdout().flush() {
        tracing::warn!("failed flushing stdout: {e}");
    }
    let line = read_stdin_line().await.unwrap_or_else(String::new);
    let choice = parse_terminal_approval_decision(&line);

    let chat_decision: flm_chat::ApprovalDecision = choice.into();
    if let Err(err) = app.respond_to_approval(id, chat_decision).await {
        tracing::warn!("failed to send approval response: {err}");
    }
    choice
}

/// Terminal-backed driver for `flm agent` turns.
fn agent_turn_driver(app: &ChatApp) -> TurnDriver<'_> {
    build_cli_turn_driver(app, RenderStyle::Agent)
}

/// Emits every event as one JSON line; the first Ctrl-C stops the turn, a second within 2s exits.
async fn stream_agent_turn_jsonl(
    app: &ChatApp,
    stream: &mut flm_chat::TurnStream,
    yolo: bool,
) -> TurnDriveOutcome {
    let mut interrupt = Box::pin(ctrl_c_interrupt());
    let mut turn_id = None;
    let mut outcome = TurnDriveOutcome::Completed;
    let mut last_ctrl_c_at: Option<std::time::Instant> = None;
    loop {
        tokio::select! {
            biased;
            () = &mut interrupt => {
                let now = std::time::Instant::now();
                let window = std::time::Duration::from_secs(
                    crate::cmd::turn_driver::DOUBLE_CTRL_C_WINDOW_SECS,
                );
                if last_ctrl_c_at.is_some_and(|prev| now.duration_since(prev) <= window) {
                    if let Some(turn) = turn_id.clone() {
                        if let Err(err) = app.stop(turn).await {
                            tracing::warn!("failed to stop turn on exit interrupt: {err}");
                        }
                    } else if let Err(err) = app.stop_active_turn().await {
                        tracing::warn!("failed to stop active turn on exit interrupt: {err}");
                    }
                    return TurnDriveOutcome::ExitRequested;
                }
                last_ctrl_c_at = Some(now);
                outcome = TurnDriveOutcome::Stopped;
                if let Some(turn) = turn_id.clone() {
                    if let Err(err) = app.stop(turn).await {
                        tracing::warn!("failed to stop turn on interrupt: {err}");
                    }
                } else if let Err(err) = app.stop_active_turn().await {
                    tracing::warn!("failed to stop active turn on interrupt fallback: {err}");
                }
                interrupt = Box::pin(ctrl_c_interrupt());
            }
            event = stream.next() => {
                let Some(event) = event else {
                    break;
                };
                if let ChatEvent::TurnStarted { turn, .. } = &event {
                    turn_id = Some(turn.clone());
                }
                match serde_json::to_string(&event) {
                    Ok(json_line) => {
                        crate::out_println!("{json_line}");
                    }
                    Err(e) => tracing::warn!("failed serializing event: {e}"),
                }
                if let ChatEvent::ApprovalRequest { id, .. } = &event {
                    let decision = if yolo {
                        flm_chat::ApprovalDecision::AllowOnce
                    } else {
                        flm_chat::ApprovalDecision::Deny
                    };
                    if let Err(e) = app.respond_to_approval(id.clone(), decision).await {
                        tracing::warn!("failed to auto-respond to approval in jsonl mode: {e}");
                    }
                }
            }
        }
    }
    outcome
}

async fn stream_agent_turn(
    app: &ChatApp,
    conv_id: &flm_chat::ConversationId,
    user_text: &str,
    args: &AgentArgs<'_>,
) -> Result<TurnDriveOutcome> {
    if !args.jsonl {
        crate::out_println!("{AGENT_HEADER}");
    }

    let mut input = UserInput::text(user_text);
    if args.thinking {
        input = input.with_thinking(true);
    } else if args.no_thinking {
        input = input.with_thinking(false);
    }

    let prev_ledger_len = app.file_access_ledger().map_or(0, |l| l.len());

    let mut stream = app
        .send(conv_id.clone(), input)
        .await
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;

    let outcome = if args.jsonl {
        stream_agent_turn_jsonl(app, &mut stream, args.yolo).await
    } else {
        agent_turn_driver(app)
            .drive(&mut stream, ctrl_c_interrupt)
            .await
    };
    if !args.jsonl {
        crate::out_println!();
        if let Some(ledger) = app.file_access_ledger()
            && ledger.len() > prev_ledger_len
        {
            crate::out_print!("{}", ledger.format_cli_report());
        }
    }
    Ok(outcome)
}

async fn configure_agent_preset(
    args: &AgentArgs<'_>,
    app: &ChatApp,
    system_prompt: &str,
    config: &flm_config::FlmConfig,
) -> PresetId {
    let mut preset = Preset::default_assistant();
    let profile_cfg = args.agent_profile.and_then(|name| config.agents.get(name));
    let profile_id = args.agent_profile.unwrap_or("agent_profile");
    preset.id = PresetId::new(profile_id);
    if let Some(prof_name) = args.agent_profile {
        prof_name.clone_into(&mut preset.name);
    } else {
        "Agent".clone_into(&mut preset.name);
    }
    system_prompt.clone_into(&mut preset.system_prompt);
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
            use_config_sampling_defaults: false,
        },
    );
    let backend_max_ctx = app.backend().caps().max_context_length;
    if backend_max_ctx > SMALL_CONTEXT_THRESHOLD_TOKENS {
        preset.enabled_tools = app
            .tools()
            .tool_specs()
            .into_iter()
            .filter(|s| {
                profile_cfg.is_none_or(|prof| {
                    let is_mut = flm_config::is_plan_artifact_mutation_tool(s.name.as_str());
                    prof.evaluate_tool_access(s.name.as_str(), is_mut, None)
                        != Some(flm_config::Decision::Deny)
                })
            })
            .map(|s| s.name)
            .collect();
    }
    let p_id = preset.id.clone();
    app.presets().write().await.register(preset);
    p_id
}

async fn open_agent_chat_app(
    args: &AgentArgs<'_>,
    backend: Arc<dyn flm_chat::InferenceBackend>,
    workdir: &Path,
    store_dir: PathBuf,
) -> Result<(ChatApp, PresetId)> {
    let project_ctx = crate::project_context::discover_project_context(workdir);
    let (_resolved_workdir, loaded) = resolve_cli_workdir_and_config(Some(workdir), None)?;
    let mut cfg = loaded.config;
    apply_cli_agent_sandbox_and_mode(&mut cfg, workdir, args.yolo, args.agent_profile);
    if let Some(rb) = args.reasoning_budget {
        cfg.sampling.reasoning_budget = Some(rb);
    }
    cfg.model_tiers.orchestrator_subagent_mode =
        super::resolve_effective_orchestrator_mode(cfg.model_tiers.orchestrator_subagent_mode);
    let chat_cfg = build_cli_chat_config(store_dir, &cfg, workdir, args.max_tokens, false);

    let active_model = {
        let id = backend.model_id().trim();
        if id.is_empty() {
            DEFAULT_MODEL_NAME.to_owned()
        } else {
            id.to_owned()
        }
    };
    let app = ChatApp::open(chat_cfg, backend)
        .await
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    let reloaded_mcp = app
        .reload_mcp_servers()
        .await
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    tracing::debug!(
        reloaded_count = reloaded_mcp.len(),
        "reloaded MCP servers for interactive agent session"
    );

    app.set_model_status(&active_model, ModelStatus::Ready, None)
        .await;

    let profile_sys = args
        .agent_profile
        .and_then(|name| cfg.agents.get(name))
        .and_then(|p| p.system_prompt.as_deref());
    let effective_custom_sys = args.system_prompt.or(profile_sys);
    let backend_max_ctx = app.backend().caps().max_context_length;
    let base_prompt = if let Some(sys) = effective_custom_sys {
        sys.to_owned()
    } else if backend_max_ctx <= SMALL_CONTEXT_THRESHOLD_TOKENS {
        flm_agent::tool_prompts::render_persona_system_prompt(
            flm_agent::tool_prompts::PersonaKind::HelpfulAssistant,
            flm_agent::tool_prompts::PersonaVerbosity::Concise,
            flm_agent::tool_prompts::PersonaTone::Direct,
        )
    } else {
        render_agent_prompt(
            &app.tools(),
            None,
            flm_agent::ToolCallingStyle::PromptedParser,
        )
        .full_rendered
    };
    let full_sys_prompt = if let Some(ref pctx) = project_ctx {
        format!("{base_prompt}\n\n{pctx}")
    } else {
        base_prompt
    };

    let preset_id = configure_agent_preset(args, &app, full_sys_prompt.as_str(), &cfg).await;
    Ok((app, preset_id))
}

pub(super) async fn run_agent_loop(
    args: &AgentArgs<'_>,
    resume_opts: &crate::cmd::chat::CliSessionResumeOptions<'_>,
    backend: Arc<dyn flm_chat::InferenceBackend>,
    workdir: PathBuf,
) -> Result<()> {
    let (store_dir, temp_guard) = resolve_store_dir(args.ephemeral);
    let history_path = store_dir.join("agent_history.txt");
    let mut repl = crate::repl_editor::ReplEditor::new(args.ephemeral, history_path);
    let (app, preset_id) = open_agent_chat_app(args, backend, &workdir, store_dir).await?;
    let (conv_id, resumed) =
        crate::cmd::chat::resolve_or_resume_cli_conversation(&app, resume_opts, preset_id).await?;
    for mut rt in resumed {
        crate::out_println!(
            "[Resuming turn {} in conversation {}...]",
            rt.turn_id,
            rt.conversation_id
        );
        let outcome = if args.jsonl {
            stream_agent_turn_jsonl(&app, &mut rt.stream, args.yolo).await
        } else {
            agent_turn_driver(&app)
                .drive(&mut rt.stream, ctrl_c_interrupt)
                .await
        };
        crate::out_println!();
        if outcome == TurnDriveOutcome::ExitRequested {
            crate::cmd::chat::persist_active_cli_session(&app, &conv_id).await;
            app.subsystems().shutdown_mcp().await;
            return Ok(());
        }
    }

    loop {
        let Some(submission) = repl
            .read_next_submission(REPL_PROMPT)
            .map_err(flm_common::Error::Io)?
        else {
            crate::out_println!("{EXIT_AGENT}");
            break;
        };

        let trimmed = submission.trim();
        if crate::cmd::chat::is_cli_exit_command(trimmed) {
            crate::out_println!("{EXIT_GOODBYE}");
            break;
        }
        if trimmed.is_empty() {
            continue;
        }
        if crate::cmd::chat::handle_slash_command(&app, &conv_id, trimmed).await {
            continue;
        }

        if stream_agent_turn(&app, &conv_id, trimmed, args).await?
            == TurnDriveOutcome::ExitRequested
        {
            crate::out_println!("{EXIT_GOODBYE}");
            break;
        }
    }

    crate::cmd::chat::persist_active_cli_session(&app, &conv_id).await;
    app.subsystems().shutdown_mcp().await;
    if let Some(dir) = &temp_guard {
        tracing::trace!("closing ephemeral agent store: {}", dir.path().display());
    }
    Ok(())
}
