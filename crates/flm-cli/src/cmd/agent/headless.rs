//! Non-interactive headless multi-turn agent loop execution and report finalization.

use std::{
    io::{self, Write},
    path::{Path, PathBuf},
    sync::{Arc, RwLock},
};

use flm_agent::{
    AgentProfile, ApprovalProvider, HostCapabilities, Message, ModelCapabilities,
    agent_loop::AgentLoopEvent,
};
use flm_common::Result;
use flm_config::SessionExecutionMode;

use super::{
    AGENT_HEADER, AGENT_HEADER_PLAIN, AgentArgs, CLI_FALLBACK_CONTEXT_WINDOW_TOKENS,
    COMPLETION_RESERVATION_DIVISOR, DEFAULT_HEADLESS_RESERVED_TOKENS,
    DEFAULT_HEADLESS_SAFETY_MARGIN_TOKENS, INITIAL_USER_MESSAGE_ID, format_agent_event,
    markup_filter::{MarkupSegment, ToolCallMarkupFilter},
    render_agent_prompt, should_use_ansi_color,
};
use crate::cmd::chat::{
    apply_cli_agent_sandbox_and_mode, resolve_cli_workdir_and_config, resolve_store_dir,
};

/// Default maximum number of turns in headless autonomous agent mode (`--max-turns`).
pub const DEFAULT_HEADLESS_MAX_TURNS: usize = 10;

/// Result report from a headless autonomous agent execution run.
#[derive(Debug)]
pub struct HeadlessAgentReport {
    /// Final outcome of the multi-turn agent loop.
    pub outcome: flm_agent::agent_loop::AgentOutcome,
    /// Single-line JSON strings emitted when `--jsonl` is active.
    pub jsonl_lines: Vec<String>,
    /// Connected MCP client manager wired into `ToolRegistry` (`L79.A.1`).
    pub mcp_manager: Arc<RwLock<flm_agent::mcp::McpClientManager>>,
    /// Shared workspace file access & provenance ledger (`L98.A.1`).
    pub file_ledger: Option<Arc<flm_agent::tools::fs::ledger::FileAccessLedger>>,
}

/// Minimum local context window (in tokens) required to expose the full agent toolset (`P1-4`).
///
/// Backends at or above this threshold retain `vcs_*`, `memory_*`, `http_request`,
/// `AGENTS.md` project context, and the Zone 0c `SKILL.md` catalog instead of compact
/// tight-budget stripping.
pub const FULL_AGENT_TOOLSET_MIN_CONTEXT_TOKENS: u32 = 16_384;
const LOCAL_COMPACT_TOOLS_SAFETY_HEADROOM_TOKENS: u32 = 256;
const MINIMAL_PERSONA_MAX_CONTEXT_TOKENS: u32 = 1024;
const MCP_TOOL_NAME_PREFIX: &str = "mcp__";

const LOCAL_CORE_TOOL_NAMES: &[&str] = &[
    "python",
    "file_write",
    "write_file",
    "file_read",
    "read_file",
    "edit_file",
    "multiedit",
    "apply_patch",
    "list_dir",
    "search_files",
    "find_files",
    "shell",
    "discover_tools",
    "read_skill",
    "read_observation",
    "spawn_subagent",
    "manage_tasks",
    "report_to_parent",
    "webview_inspect",
    "calculator",
];

/// Focused headless CLI agent toolset exposed when the model context accommodates full agent
/// workflows (`>= FULL_AGENT_TOOLSET_MIN_CONTEXT_TOKENS`).
///
/// Omits mobile/GUI-only device tools (`battery`, `calendar_*`, `contacts_*`, `webview_inspect`,
/// `ask_question`, etc.) and duplicate wire aliases (`file_read`/`file_write`/`grep`/`glob`)
/// unless explicitly mentioned in the prompt, keeping every coding, VCS, memory, HTTP, MCP, and
/// subagent capability directly callable while cutting prompt schema overhead ~4-6x.
const HEADLESS_CLI_TOOL_NAMES: &[&str] = &[
    "read_file",
    "write_file",
    "edit_file",
    "multiedit",
    "apply_patch",
    "list_dir",
    "search_files",
    "find_files",
    "fs_stat",
    "fs_move",
    "fs_copy",
    "shell",
    "python",
    "calculator",
    "vcs_status",
    "vcs_diff",
    "vcs_log",
    "vcs_blame",
    "vcs_restore",
    "memory_get",
    "memory_put",
    "memory_search",
    "http_request",
    "web_fetch",
    "web_search",
    "lsp",
    "lsp_diagnostics",
    "discover_tools",
    "read_skill",
    "read_observation",
    "spawn_subagent",
    "manage_tasks",
    "todoread",
    "todowrite",
];

struct HeadlessPromptParams<'a> {
    args: &'a AgentArgs<'a>,
    cfg: &'a flm_config::FlmConfig,
    assembled: &'a flm_agent::AssembledAgent,
    backend: &'a Arc<dyn flm_agent::InferenceBackend>,
    prompt_text: &'a str,
    project_ctx: Option<&'a str>,
    is_real_local: bool,
    has_explicit_small_ctx: bool,
    backend_max_ctx: u32,
}

fn build_headless_system_prompt(
    params: &HeadlessPromptParams<'_>,
) -> (String, Option<Vec<flm_agent::ToolSpec>>) {
    let args = params.args;
    let assembled = params.assembled;
    let backend = params.backend;
    let prompt_text = params.prompt_text;
    let project_ctx = params.project_ctx;
    let is_real_local = params.is_real_local;
    let is_compact_target = is_real_local || params.has_explicit_small_ctx;
    let backend_max_ctx = params.backend_max_ctx;
    let use_compact_local_budget =
        is_compact_target && backend_max_ctx < FULL_AGENT_TOOLSET_MIN_CONTEXT_TOKENS;
    let model_caps = ModelCapabilities::default();
    let effective_style = if !use_compact_local_budget && backend.caps().supports_tools {
        flm_agent::ToolCallingStyle::None
    } else if model_caps.tool_calling == flm_agent::ToolCallingStyle::None {
        flm_agent::ToolCallingStyle::PromptedParser
    } else {
        model_caps.tool_calling
    };
    let full_rendered =
        render_agent_prompt(&assembled.registry, args.system_prompt, effective_style).full_rendered;
    let token_counter = flm_agent::context::BackendTokenCounter::new(Arc::clone(backend));

    let active_profile = args
        .agent_profile
        .and_then(|name| params.cfg.agents.get(name));
    let explicit_allowed = &params.cfg.tools.allowed_tools;
    let prompt_lower = prompt_text.to_ascii_lowercase();
    let mut filtered_local_specs: Vec<flm_agent::ToolSpec> = assembled
        .registry
        .specs()
        .into_iter()
        .filter(|s| {
            let name = s.name.as_str();
            if !explicit_allowed.is_empty() {
                return is_explicitly_allowed_tool(name, explicit_allowed);
            }
            if use_compact_local_budget {
                LOCAL_CORE_TOOL_NAMES.contains(&name)
                    || name.starts_with(MCP_TOOL_NAME_PREFIX)
                    || flm_chat::turn_prompt::contains_tool_name_token(&prompt_lower, name)
            } else {
                HEADLESS_CLI_TOOL_NAMES.contains(&name)
                    || name.starts_with(MCP_TOOL_NAME_PREFIX)
                    || flm_chat::turn_prompt::contains_tool_name_token(&prompt_lower, name)
            }
        })
        .filter(|s| {
            active_profile.is_none_or(|prof| {
                let is_mut =
                    flm_config::agent_profiles::is_plan_artifact_mutation_tool(s.name.as_str());
                prof.evaluate_tool_access(s.name.as_str(), is_mut, None)
                    != Some(flm_config::Decision::Deny)
            })
        })
        .cloned()
        .collect();
    flm_chat::turn_prompt::canonicalize_tool_specs_for_prefix_cache(&mut filtered_local_specs);
    if use_compact_local_budget || is_real_local {
        narrow_local_headless_tools(
            &mut filtered_local_specs,
            prompt_text,
            &prompt_lower,
            backend_max_ctx,
            use_compact_local_budget,
            explicit_allowed,
        );
    }
    flm_agent::compact_tool_specs_for_local(&mut filtered_local_specs);
    let local_tools_tokens: u32 = filtered_local_specs
        .iter()
        .map(|s| flm_agent::context::estimate_tool_spec_tokens(s, &token_counter))
        .sum();
    let fits_model_ctx = !is_compact_target
        || local_tools_tokens.saturating_add(LOCAL_COMPACT_TOOLS_SAFETY_HEADROOM_TOKENS)
            < backend_max_ctx;

    let (mut sys_prompt, compact_tool_specs) = if fits_model_ctx {
        if use_compact_local_budget {
            let local_rendered = args.system_prompt.map_or_else(
                || {
                    flm_agent::tool_prompts::render_persona_system_prompt(
                        flm_agent::tool_prompts::PersonaKind::AutonomousAgent,
                        flm_agent::tool_prompts::PersonaVerbosity::Concise,
                        flm_agent::tool_prompts::PersonaTone::Direct,
                    )
                },
                str::to_owned,
            );
            (local_rendered, Some(filtered_local_specs))
        } else {
            (full_rendered, Some(filtered_local_specs))
        }
    } else {
        let minimal = if backend_max_ctx <= MINIMAL_PERSONA_MAX_CONTEXT_TOKENS {
            args.system_prompt.map_or_else(
                || {
                    flm_agent::tool_prompts::render_persona_system_prompt(
                        flm_agent::tool_prompts::PersonaKind::HelpfulAssistant,
                        flm_agent::tool_prompts::PersonaVerbosity::Concise,
                        flm_agent::tool_prompts::PersonaTone::Direct,
                    )
                },
                str::to_owned,
            )
        } else {
            render_agent_prompt(
                &assembled.registry,
                args.system_prompt,
                flm_agent::ToolCallingStyle::None,
            )
            .full_rendered
        };
        (minimal, Some(Vec::new()))
    };
    let has_active_local_tools = compact_tool_specs
        .as_ref()
        .is_some_and(|specs| !specs.is_empty());
    if fits_model_ctx {
        if use_compact_local_budget {
            if has_active_local_tools && let Some(ws) = assembled.registry.workspace_context() {
                let ws_ctx = flm_agent::render_project_context(&ws.snapshot());
                sys_prompt = format!("{sys_prompt}\n\n{ws_ctx}");
            }
        } else {
            append_full_headless_context_blocks(
                &mut sys_prompt,
                assembled,
                project_ctx,
                &token_counter,
                backend_max_ctx
                    .saturating_sub(local_tools_tokens)
                    .div_euclid(2),
                has_active_local_tools,
            );
        }
    }
    (sys_prompt, compact_tool_specs)
}

fn is_explicitly_allowed_tool(name: &str, allowed_tools: &[String]) -> bool {
    allowed_tools
        .iter()
        .any(|allowed| allowed.eq_ignore_ascii_case(name))
}

fn narrow_local_headless_tools(
    specs: &mut Vec<flm_agent::ToolSpec>,
    prompt_text: &str,
    prompt_lower: &str,
    backend_max_ctx: u32,
    use_compact_local_budget: bool,
    explicit_allowed: &[String],
) {
    const MAX_LOCAL_HEADLESS_SMALL_CTX_TOOLS: usize = 2;
    const MAX_LOCAL_HEADLESS_ACTIVE_TOOLS: usize = 4;
    const MAX_LOCAL_WEB_HEADLESS_ACTIVE_TOOLS: usize = 6;
    const MAX_LOCAL_FULL_CTX_ACTIVE_TOOLS: usize = 10;
    const MIN_WEB_MULTI_TOOL_CTX_TOKENS: u32 = 4096;
    const TOOL_DISCOVER: &str = "discover_tools";

    // When the caller passed an explicit `--allowed-tools` allowlist, retain every allowlisted
    // tool directly in Zone 0 (including `mcp__*` tools) without compact truncation.
    if !explicit_allowed.is_empty() {
        specs.retain(|s| is_explicitly_allowed_tool(s.name.as_str(), explicit_allowed));
        flm_chat::turn_prompt::canonicalize_tool_specs_for_prefix_cache(specs);
        return;
    }

    let user_msg = Message {
        id: flm_agent::MessageId::new(INITIAL_USER_MESSAGE_ID),
        role: flm_agent::Role::User,
        content: vec![flm_agent::ContentPart::Text(prompt_text.to_owned())],
        meta: flm_agent::MessageMeta::default(),
    };
    let is_web_workflow =
        flm_chat::turn_prompt::is_web_or_server_intent(std::slice::from_ref(&user_msg))
            && backend_max_ctx >= MIN_WEB_MULTI_TOOL_CTX_TOKENS;
    let max_active_tools = if !use_compact_local_budget {
        MAX_LOCAL_FULL_CTX_ACTIVE_TOOLS
    } else if is_web_workflow {
        MAX_LOCAL_WEB_HEADLESS_ACTIVE_TOOLS
    } else if backend_max_ctx >= MIN_WEB_MULTI_TOOL_CTX_TOKENS {
        MAX_LOCAL_HEADLESS_ACTIVE_TOOLS
    } else {
        MAX_LOCAL_HEADLESS_SMALL_CTX_TOOLS
    };
    let prompt_named: Vec<flm_agent::ToolSpec> = specs
        .iter()
        .filter(|s| flm_chat::turn_prompt::contains_tool_name_token(prompt_lower, s.name.as_str()))
        .cloned()
        .collect();
    let mcp_specs: Vec<flm_agent::ToolSpec> = specs
        .iter()
        .filter(|s| s.name.as_str().starts_with(MCP_TOOL_NAME_PREFIX))
        .cloned()
        .collect();
    let mut explicit_matches = prompt_named.clone();
    for spec in mcp_specs {
        if !explicit_matches
            .iter()
            .any(|existing| existing.name == spec.name)
        {
            explicit_matches.push(spec);
        }
    }
    let selected =
        flm_chat::turn_prompt::keyword_select_tools(std::slice::from_ref(&user_msg), specs);
    let effective_limit = max_active_tools.max(prompt_named.len());
    if !explicit_matches.is_empty() || !selected.is_empty() {
        let discover_spec = specs
            .iter()
            .find(|s| s.name.as_str() == TOOL_DISCOVER)
            .cloned();
        let mut merged = explicit_matches;
        for spec in selected {
            if !merged.iter().any(|existing| existing.name == spec.name) {
                merged.push(spec);
            }
        }
        if let Some(disc) = discover_spec
            && merged.len() < effective_limit
            && !merged.iter().any(|existing| existing.name == disc.name)
        {
            merged.push(disc);
        }
        *specs = merged;
    } else if !use_compact_local_budget {
        return;
    }
    specs.truncate(effective_limit);
    flm_chat::turn_prompt::canonicalize_tool_specs_for_prefix_cache(specs);
}

fn append_full_headless_context_blocks(
    sys_prompt: &mut String,
    assembled: &flm_agent::AssembledAgent,
    project_ctx: Option<&str>,
    token_counter: &flm_agent::context::BackendTokenCounter,
    max_extra_prompt_tokens: u32,
    has_active_local_tools: bool,
) {
    use flm_agent::context::TokenCounter as _;
    let mut cur_sys_tokens = token_counter.count_tokens(sys_prompt);
    if has_active_local_tools && let Some(ws) = assembled.registry.workspace_context() {
        let ws_ctx = flm_agent::render_project_context(&ws.snapshot());
        let ws_tokens = token_counter.count_tokens(&ws_ctx);
        if cur_sys_tokens.saturating_add(ws_tokens) <= max_extra_prompt_tokens {
            sys_prompt.push_str("\n\n");
            sys_prompt.push_str(&ws_ctx);
            cur_sys_tokens = cur_sys_tokens.saturating_add(ws_tokens);
        }
    }
    if let Some(pctx) = project_ctx {
        let pctx_tokens = token_counter.count_tokens(pctx);
        if cur_sys_tokens.saturating_add(pctx_tokens) <= max_extra_prompt_tokens {
            sys_prompt.push_str("\n\n");
            sys_prompt.push_str(pctx);
            cur_sys_tokens = cur_sys_tokens.saturating_add(pctx_tokens);
        } else {
            tracing::warn!(
                pctx_tokens,
                max_extra_prompt_tokens,
                "skipping oversized ancestor project context in headless system prompt"
            );
        }
    }
    if !assembled.zone_0c_skills.injected_skills.is_empty() {
        match assembled.skill_loader.read() {
            Ok(loader) => {
                let catalog =
                    loader.render_zone_0c_catalog(&assembled.zone_0c_skills.injected_skills);
                let cat_tokens = token_counter.count_tokens(&catalog);
                if cur_sys_tokens.saturating_add(cat_tokens) <= max_extra_prompt_tokens {
                    sys_prompt.push_str("\n\n");
                    sys_prompt.push_str(&catalog);
                } else {
                    tracing::warn!(
                        cat_tokens,
                        max_extra_prompt_tokens,
                        "skipping oversized Zone 0c skill catalog in headless system prompt"
                    );
                }
            }
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "skill_loader read lock poisoned while rendering Zone 0c catalog"
                );
            }
        }
    }
}

/// Executes an autonomous multi-turn agent loop in headless mode against any [`flm_agent::InferenceBackend`].
///
/// # Errors
/// Returns a typed [`flm_common::Error`] if configuration fails, turn budget is exhausted,
/// tool loops are detected, or generation encounters an error.
pub async fn run_headless_agent_with_backend(
    args: &AgentArgs<'_>,
    backend: Arc<dyn flm_agent::InferenceBackend>,
    workdir: PathBuf,
) -> Result<HeadlessAgentReport> {
    let resume_opts = crate::cmd::chat::CliSessionResumeOptions::from_resume_flag(args.resume);
    Box::pin(run_headless_agent_with_backend_and_resume(
        args,
        &resume_opts,
        backend,
        workdir,
    ))
    .await
}

async fn connect_and_register_headless_mcp(
    assembled: &mut flm_agent::AssembledAgent,
    cfg: &flm_config::FlmConfig,
    store_dir: &Path,
    workdir: &Path,
    yolo: bool,
) {
    let extracted_mgr = match assembled.mcp_manager.write() {
        Ok(mut guard) => Some(std::mem::take(&mut *guard)),
        Err(err) => {
            tracing::warn!(error = %err, "MCP manager lock poisoned in headless CLI agent");
            None
        }
    };
    let Some(mgr) = extracted_mgr else {
        return;
    };
    let store_consent = store_dir.join(flm_agent::mcp::MCP_CONSENT_FILENAME);
    mgr.set_consent_file_path(&store_consent);
    let workdir_consent = workdir.join(flm_agent::mcp::MCP_CONSENT_FILENAME);
    if workdir_consent != store_consent
        && let Err(err) = mgr.load_consent_file(&workdir_consent)
    {
        tracing::warn!(
            path = %workdir_consent.display(),
            error = %err,
            "Failed merging workspace mcp_consent.json in headless CLI agent"
        );
    }
    let statuses = mgr.connect_configured_servers().await;
    let connected_count = statuses
        .iter()
        .filter(|st| st.state == flm_agent::mcp::McpServerState::Connected)
        .count();
    tracing::debug!(
        total_servers = statuses.len(),
        connected_count,
        "Connected configured MCP servers for headless CLI agent"
    );
    match mgr.register_into_tool_registry(&mut assembled.registry) {
        Ok(registered) => {
            if !registered.is_empty() {
                if yolo || !cfg.tools.allowed_tools.is_empty() {
                    let consents = mgr.consent_store();
                    for cname in &registered {
                        let explicitly_allowed = yolo
                            || cfg
                                .tools
                                .allowed_tools
                                .iter()
                                .any(|a| a.trim() == cname.as_str());
                        if explicitly_allowed
                            && let Some(tool) =
                                assembled.registry.get(&flm_agent::ToolName::new(cname))
                            && let Some(mcp_tool) = tool.as_any().and_then(|any| {
                                any.downcast_ref::<flm_agent::mcp::McpRegisteredTool>()
                            })
                            && consents.lookup(cname, mcp_tool.server_id()).is_none()
                        {
                            consents.grant_session_only(
                                cname.clone(),
                                flm_agent::skills::ConsentRecord {
                                    hash: mcp_tool.expected_sha256_hex().to_owned(),
                                    timestamp: 0,
                                },
                            );
                        }
                    }
                }
                let populated_batch = Arc::new(flm_agent::tools::BatchTool::new(Arc::new(
                    assembled.registry.clone(),
                )));
                if let Err(err) = assembled.registry.register_or_replace(populated_batch) {
                    tracing::warn!(error = %err, "Failed refreshing BatchTool after MCP registration");
                }
                assembled.registry.apply_flm_config(cfg);
                assembled.registry.sync_python_tool();
            }
        }
        Err(err) => {
            tracing::warn!("Failed registering MCP tools in headless CLI agent: {err}");
        }
    }
    match assembled.mcp_manager.write() {
        Ok(mut guard) => *guard = mgr,
        Err(err) => {
            tracing::warn!(error = %err, "MCP manager lock poisoned restoring connected MCP manager");
        }
    }
}

async fn shutdown_headless_mcp_transports(
    mcp_manager: &Arc<RwLock<flm_agent::mcp::McpClientManager>>,
) {
    let transports = match mcp_manager.read() {
        Ok(mgr) => mgr.take_transports(),
        Err(err) => {
            tracing::warn!(error = %err, "MCP manager lock poisoned during headless shutdown");
            Vec::new()
        }
    };
    for transport in transports {
        if let Err(err) = transport.shutdown().await {
            tracing::warn!(
                server_id = transport.server_id(),
                error = %err,
                "MCP transport shutdown failed on headless CLI agent exit"
            );
        }
    }
}

async fn assemble_headless_agent_profile(
    args: &AgentArgs<'_>,
    workdir: &Path,
    store_dir: &Path,
    backend: &Arc<dyn flm_agent::InferenceBackend>,
) -> Result<(flm_config::FlmConfig, flm_agent::AssembledAgent)> {
    let (_resolved_workdir, loaded) = resolve_cli_workdir_and_config(Some(workdir), None)?;
    let mut cfg = loaded.config;
    // Headless `--yolo` uses `TaintedHeadlessAutoApprover` + `.with_headless_approval_provider(...)`
    // rather than `SessionExecutionMode::Yolo` so SEC-11 Biba taint stripping remains active after
    // untrusted observations while untainted turns still auto-approve (`P0-3`).
    apply_cli_agent_sandbox_and_mode(&mut cfg, workdir, false, args.agent_profile);
    cfg.model_tiers.orchestrator_subagent_mode =
        super::resolve_effective_orchestrator_mode(cfg.model_tiers.orchestrator_subagent_mode);
    if args.yolo && cfg.execution.default_mode == SessionExecutionMode::Yolo {
        cfg.execution.default_mode = SessionExecutionMode::Standard;
    }

    let model_caps = ModelCapabilities::default();
    let mut assembled = AgentProfile::assemble(&cfg, HostCapabilities::current(), &model_caps)
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    let workspace = flm_agent::WorkspaceContext::new(workdir).map_err(|err| {
        flm_common::Error::Config(format!(
            "headless agent workdir '{}' is not a usable workspace root: {err}",
            workdir.display()
        ))
    })?;
    assembled
        .registry
        .set_workspace_context(flm_agent::SharedWorkspaceContext::new(workspace));
    if cfg.execution.default_mode != SessionExecutionMode::Anonymous {
        match flm_agent::tools::FsSandbox::new(workdir) {
            Ok(sandbox) => assembled.registry.register_fs_tools(sandbox),
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    workdir = %workdir.display(),
                    "Failed initializing FsSandbox for headless VCS/FS tool registration"
                );
            }
        }
    }
    connect_and_register_headless_mcp(&mut assembled, &cfg, store_dir, workdir, args.yolo).await;
    assembled
        .registry
        .register_bookmark_tools(flm_agent::bookmarks::BookmarkStore::new());
    assembled
        .registry
        .execution_context()
        .set_backend(Arc::clone(backend));
    assembled
        .subagent_supervisor
        .set_parent_registry(assembled.registry.clone());
    let (live_roster, _resolved_paths) =
        crate::cmd::models_cmd::resolve_effective_local_tier_roster(&cfg.model_tiers);
    let live_coalesce = cfg.model_tiers.coalesce_in_flight_prefill;
    let live_mode = cfg.model_tiers.orchestrator_subagent_mode;
    let live_backend = Arc::clone(backend);
    let live_supervisor = assembled.subagent_supervisor.clone();
    assembled
        .subagent_supervisor
        .set_live_orchestrator_state_fn(Some(Arc::new(move || {
            let raw_mid = live_backend.model_id().trim();
            let active_mid = (!raw_mid.is_empty()).then_some(raw_mid);
            let (measured_pp_tok_s, measured_tg_tok_s) = match live_backend.measured_throughput() {
                Some((pp, tg)) => (
                    (pp.is_finite() && pp > 0.0).then_some(pp),
                    (tg.is_finite() && tg > 0.0).then_some(tg),
                ),
                None => (None, None),
            };
            let in_flight = live_supervisor.running_subagent_count();
            flm_runtime::tier_scheduler::build_live_orchestrator_runtime_state(
                flm_runtime::tier_scheduler::LiveOrchestratorSnapshotParams {
                    roster: &live_roster,
                    active_model_id: active_mid,
                    coalesce_in_flight_prefill: live_coalesce,
                    in_flight_agent_count: in_flight,
                    in_flight_prefill_tokens: 0,
                    prefill_chunk_capacity: flm_runtime::DEFAULT_PREFILL_COALESCE_CAPACITY_TOKENS,
                    parent_cached_prefix_tokens: 0,
                    measured_pp_tok_s,
                    measured_tg_tok_s,
                    default_mode: live_mode,
                },
            )
        })));
    Ok((cfg, assembled))
}

fn build_headless_context_planner(
    args: &AgentArgs<'_>,
    backend: &Arc<dyn flm_agent::InferenceBackend>,
    backend_max_ctx: u32,
) -> flm_agent::context::ContextPlanner {
    let token_counter = flm_agent::context::BackendTokenCounter::new(Arc::clone(backend));
    let max_ctx = if backend_max_ctx > 0 {
        backend_max_ctx
    } else {
        CLI_FALLBACK_CONTEXT_WINDOW_TOKENS
    };
    let reserved = args
        .max_tokens
        .map_or(DEFAULT_HEADLESS_RESERVED_TOKENS, |m| {
            u32::try_from(m.min(max_ctx as usize)).unwrap_or_else(|err| {
                tracing::debug!(error = %err, "max_tokens overflowed u32");
                max_ctx
            })
        })
        .min(max_ctx.div_euclid(COMPLETION_RESERVATION_DIVISOR));
    let budget_config = flm_agent::context::ContextBudgetConfig {
        max_context_tokens: max_ctx,
        reserved_completion_tokens: reserved,
        safety_margin: DEFAULT_HEADLESS_SAFETY_MARGIN_TOKENS,
    };
    flm_agent::context::ContextPlanner::new(budget_config, Arc::new(token_counter))
}

/// Default inactivity timeout (10 minutes) for local headless agent turns (`--timeout <SECS>`).
pub const DEFAULT_LOCAL_AGENT_INACTIVITY_TIMEOUT_SECS: u64 = 600;
/// Sentinel multi-year duration representing an unbounded timeout when `--timeout 0` is passed.
const UNBOUNDED_AGENT_TIMEOUT_SECS: u64 = 365 * 24 * 3600;

const fn resolve_headless_agent_timeout(
    timeout_secs: Option<u64>,
    is_real_local: bool,
) -> (std::time::Duration, flm_agent::agent_loop::AgentTimeoutMode) {
    let mode = if is_real_local {
        flm_agent::agent_loop::AgentTimeoutMode::Inactivity
    } else {
        flm_agent::agent_loop::AgentTimeoutMode::WallClock
    };
    let duration = match timeout_secs {
        Some(0) => std::time::Duration::from_secs(UNBOUNDED_AGENT_TIMEOUT_SECS),
        Some(secs) => std::time::Duration::from_secs(secs),
        None if is_real_local => {
            std::time::Duration::from_secs(DEFAULT_LOCAL_AGENT_INACTIVITY_TIMEOUT_SECS)
        }
        None => flm_agent::agent_loop::DEFAULT_WALL_CLOCK_TIMEOUT,
    };
    (duration, mode)
}

fn format_agent_timeout_breakdown(
    stats: &flm_agent::agent_loop::AgentStats,
    timeout_mode: flm_agent::agent_loop::AgentTimeoutMode,
    timeout_limit: std::time::Duration,
) -> String {
    let mode_label = match timeout_mode {
        flm_agent::agent_loop::AgentTimeoutMode::Inactivity => "inactivity",
        flm_agent::agent_loop::AgentTimeoutMode::WallClock => "wall_clock",
    };
    format!(
        "agent stopped: execution timed out ({mode_label} limit={:.1}s; turns={}, tokens={}, tool_calls={}, total_elapsed={:.1}s, generation_elapsed={:.1}s, tool_elapsed={:.1}s)",
        timeout_limit.as_secs_f64(),
        stats.steps,
        stats.tokens_consumed,
        stats.tool_calls,
        stats.wall_clock_duration.as_secs_f64(),
        stats.generation_duration.as_secs_f64(),
        stats.tool_execution_duration.as_secs_f64(),
    )
}

fn build_configured_headless_agent_loop(
    args: &AgentArgs<'_>,
    cfg: &flm_config::FlmConfig,
    assembled: &flm_agent::AssembledAgent,
    backend: &Arc<dyn flm_agent::InferenceBackend>,
    prompt_text: &str,
    project_ctx: Option<&str>,
    loop_conv_id: flm_agent::ConversationId,
) -> flm_agent::agent_loop::AgentLoop {
    let is_real_local = matches!(
        backend.caps().execution_path,
        flm_agent::ExecutionPath::GpuVulkan
            | flm_agent::ExecutionPath::WebGpu
            | flm_agent::ExecutionPath::CpuReference
    );
    let cap_max_ctx = backend.caps().max_context_length.get();
    let explicit_cli_ctx = crate::backend::active_fit_overrides()
        .explicit_context
        .map(crate::cmd::chat::saturate_cli_max_tokens_u32);
    let has_explicit_small_ctx =
        explicit_cli_ctx.is_some_and(|c| c > 0 && c < FULL_AGENT_TOOLSET_MIN_CONTEXT_TOKENS);
    let backend_max_ctx = if is_real_local {
        let cfg_clamped = cfg
            .backends
            .local
            .max_context
            .filter(|&limit| limit > 0)
            .map_or(cap_max_ctx, |limit| {
                cap_max_ctx.min(u32::try_from(limit).unwrap_or(cap_max_ctx))
            });
        explicit_cli_ctx
            .filter(|&limit| limit > 0)
            .map_or(cfg_clamped, |limit| cfg_clamped.min(limit))
    } else {
        explicit_cli_ctx
            .filter(|&limit| limit > 0)
            .map_or(cap_max_ctx, |limit| cap_max_ctx.min(limit))
    };

    let (sys_prompt, compact_tool_specs) = build_headless_system_prompt(&HeadlessPromptParams {
        args,
        cfg,
        assembled,
        backend,
        prompt_text,
        project_ctx,
        is_real_local,
        has_explicit_small_ctx,
        backend_max_ctx,
    });
    let (timeout_duration, timeout_mode) =
        resolve_headless_agent_timeout(args.timeout_secs, is_real_local);
    let budgets = flm_agent::agent_loop::AgentBudgets {
        max_steps: args.max_turns.unwrap_or(DEFAULT_HEADLESS_MAX_TURNS),
        wall_clock_timeout: timeout_duration,
        ..Default::default()
    };
    let context_planner = build_headless_context_planner(args, backend, backend_max_ctx);
    let approver: Arc<dyn ApprovalProvider> =
        if args.yolo || cfg.execution.default_mode == SessionExecutionMode::PlanReadOnly {
            Arc::new(flm_agent::inbox::taint::TaintedHeadlessAutoApprover::new(
                flm_agent::inbox::taint::TurnTaint::Trusted,
            ))
        } else {
            Arc::new(flm_agent::agent_loop::AutoDenier)
        };

    let idle_timeout = if is_real_local || args.timeout_secs.is_some() {
        timeout_duration
    } else {
        flm_agent::agent_loop::DEFAULT_STREAM_IDLE_TIMEOUT
    };
    let effective_reasoning_budget = args.reasoning_budget.or(cfg.sampling.reasoning_budget);
    let mut agent_loop = flm_agent::agent_loop::AgentLoop::new(assembled.registry.clone())
        .with_mode(cfg.execution.default_mode)
        .with_conversation_id(loop_conv_id)
        .with_budgets(budgets)
        .with_timeout_mode(timeout_mode)
        .with_stream_idle_timeout(idle_timeout)
        .with_reasoning_budget(effective_reasoning_budget)
        .with_headless_approval_provider(approver)
        .with_context_planner(context_planner);
    if let Some(specs) = compact_tool_specs {
        agent_loop = agent_loop.with_zone0_prefix(sys_prompt, specs);
    } else {
        agent_loop = agent_loop.with_system_prompt(sys_prompt);
    }

    if let Some(t) = args.temp {
        agent_loop = agent_loop.with_temperature(t);
    } else if args.greedy {
        agent_loop = agent_loop.with_temperature(0.0);
    }
    if let Some(m) = args.max_tokens {
        match u32::try_from(m) {
            Ok(tc) => {
                agent_loop = agent_loop.with_max_tokens(flm_agent::TokenCount::new(tc));
            }
            Err(err) => {
                tracing::debug!(error = %err, max_tokens = m, "headless max_tokens overflowed u32");
            }
        }
    }
    if args.thinking {
        agent_loop = agent_loop.with_thinking(true);
    } else if args.no_thinking {
        agent_loop = agent_loop.with_thinking(false);
    }
    agent_loop
}

fn print_markup_segments(segments: Vec<MarkupSegment>, suppress_thinking: bool) {
    let mut printed_any = false;
    for seg in segments {
        match seg {
            MarkupSegment::Prose(text) => {
                if !text.is_empty() {
                    crate::out_print!("{text}");
                    printed_any = true;
                }
            }
            MarkupSegment::Thinking(text) => {
                if !suppress_thinking
                    && !text.is_empty()
                    && let Some(formatted) =
                        format_agent_event(&AgentLoopEvent::ReasoningChunk(text))
                {
                    crate::out_print!("{formatted}");
                    printed_any = true;
                }
            }
        }
    }
    if printed_any && let Err(e) = io::stdout().flush() {
        tracing::warn!("failed flushing stdout: {e}");
    }
}

fn handle_headless_agent_event(
    event: &AgentLoopEvent,
    jsonl: bool,
    suppress_thinking: bool,
    jsonl_lines: &mut Vec<String>,
    markup_filter: &mut ToolCallMarkupFilter,
) {
    if jsonl {
        match serde_json::to_string(event) {
            Ok(line) => {
                crate::out_jsonl!(event);
                jsonl_lines.push(line);
            }
            Err(e) => tracing::warn!("failed serializing event: {e}"),
        }
    } else if let AgentLoopEvent::TokenChunk(chunk) = event {
        let segments = markup_filter.push_segments(chunk);
        print_markup_segments(segments, suppress_thinking);
    } else if matches!(event, AgentLoopEvent::ReasoningChunk(_)) && suppress_thinking {
        // Explicit `--no-thinking`: suppress reasoning chunks from human-readable stdout.
    } else if let Some(formatted) = format_agent_event(event) {
        if matches!(
            event,
            AgentLoopEvent::ToolExecutionStarted { .. }
                | AgentLoopEvent::ToolExecutionCompleted { .. }
        ) {
            let flushed = markup_filter.finish_segments();
            print_markup_segments(flushed, suppress_thinking);
        }
        match event {
            AgentLoopEvent::ReasoningChunk(_) => {
                crate::out_print!("{formatted}");
                if let Err(e) = io::stdout().flush() {
                    tracing::warn!("failed flushing stdout: {e}");
                }
            }
            _ => crate::out_println!("{formatted}"),
        }
    }
}

/// Executes an autonomous multi-turn agent loop in headless mode with explicit resume options (`CLI-4`).
///
/// # Errors
/// Returns a typed [`flm_common::Error`] if configuration fails, turn budget is exhausted,
/// tool loops are detected, or generation encounters an error.
pub async fn run_headless_agent_with_backend_and_resume(
    args: &AgentArgs<'_>,
    resume_opts: &crate::cmd::chat::CliSessionResumeOptions<'_>,
    backend: Arc<dyn flm_agent::InferenceBackend>,
    workdir: PathBuf,
) -> Result<HeadlessAgentReport> {
    let prompt_text = args.prompt.ok_or_else(|| {
        flm_common::Error::Config("Headless execution mode requires --prompt".to_owned())
    })?;

    let project_ctx = crate::project_context::discover_project_context(&workdir);
    let (store_dir, _temp_guard) = resolve_store_dir(args.ephemeral);
    let (cfg, assembled) =
        assemble_headless_agent_profile(args, &workdir, &store_dir, &backend).await?;
    let _timer_driver = flm_agent::TimerWheelDriver::spawn(
        assembled.registry.execution_context().timer_wheel.clone(),
    );
    let (resumed_conv_id, mut initial_messages) = if args.ephemeral {
        (None, Vec::new())
    } else {
        match crate::cmd::chat::load_resumed_headless_messages(&store_dir, &workdir, resume_opts)
            .await
        {
            Some((cid, msgs)) => (Some(cid), msgs),
            None => (None, Vec::new()),
        }
    };
    let prior_msg_count = initial_messages.len();
    initial_messages.push(Message {
        id: flm_agent::MessageId::new(format!("msg_user_{prior_msg_count}")),
        role: flm_agent::Role::User,
        content: vec![flm_agent::ContentPart::Text(prompt_text.to_owned())],
        meta: flm_agent::MessageMeta::default(),
    });

    let file_ledger = assembled.registry.file_access_ledger();
    let loop_conv_id = resumed_conv_id.clone().unwrap_or_else(|| {
        flm_agent::ConversationId::new(format!(
            "cli_headless_{}",
            flm_common::Clock::now_epoch_ms()
        ))
    });
    let agent_loop = build_configured_headless_agent_loop(
        args,
        &cfg,
        &assembled,
        &backend,
        prompt_text,
        project_ctx.as_deref(),
        loop_conv_id,
    );

    let mut jsonl_lines = Vec::new();
    let suppress_thinking = args.no_thinking;
    let mut markup_filter = ToolCallMarkupFilter::new(suppress_thinking);
    if !args.jsonl {
        let header = if should_use_ansi_color() {
            AGENT_HEADER
        } else {
            AGENT_HEADER_PLAIN
        };
        crate::out_println!("{header}");
    }

    let timeout_mode = agent_loop.timeout_mode();
    let timeout_limit = agent_loop.budgets().wall_clock_timeout;
    let outcome = agent_loop
        .run_with_events(backend.as_ref(), initial_messages, |event| {
            handle_headless_agent_event(
                &event,
                args.jsonl,
                suppress_thinking,
                &mut jsonl_lines,
                &mut markup_filter,
            );
        })
        .await;
    if !args.jsonl {
        let tail = markup_filter.finish_segments();
        print_markup_segments(tail, suppress_thinking);
    }

    if !args.ephemeral {
        let new_msgs = outcome.messages.get(prior_msg_count..).unwrap_or(&[]);
        if let Err(err) = crate::cmd::chat::persist_headless_agent_trajectory(
            &store_dir,
            &workdir,
            resumed_conv_id,
            new_msgs,
        )
        .await
        {
            tracing::warn!(error = %err, "Failed persisting headless agent trajectory");
        }
    }

    shutdown_headless_mcp_transports(&assembled.mcp_manager).await;

    finalize_headless_report(
        outcome,
        jsonl_lines,
        assembled.mcp_manager,
        file_ledger,
        args.jsonl,
        HeadlessTimeoutContext {
            mode: timeout_mode,
            limit: timeout_limit,
        },
    )
}

#[derive(Debug, Clone, Copy)]
struct HeadlessTimeoutContext {
    mode: flm_agent::agent_loop::AgentTimeoutMode,
    limit: std::time::Duration,
}

fn finalize_headless_report(
    outcome: flm_agent::agent_loop::AgentOutcome,
    jsonl_lines: Vec<String>,
    mcp_manager: Arc<RwLock<flm_agent::mcp::McpClientManager>>,
    file_ledger: Option<Arc<flm_agent::tools::fs::ledger::FileAccessLedger>>,
    jsonl: bool,
    timeout_ctx: HeadlessTimeoutContext,
) -> Result<HeadlessAgentReport> {
    if !jsonl {
        crate::out_println!();
        if let Some(ref ledger) = file_ledger
            && !ledger.is_empty()
        {
            crate::out_print!("{}", ledger.format_cli_report());
        }
    }

    match &outcome.finish_reason {
        flm_agent::agent_loop::FinishReason::Stop | flm_agent::agent_loop::FinishReason::Length => {
            Ok(HeadlessAgentReport {
                outcome,
                jsonl_lines,
                mcp_manager,
                file_ledger,
            })
        }
        flm_agent::agent_loop::FinishReason::BudgetExceeded(kind) => {
            Err(flm_common::Error::Compute(format!(
                "agent budget exhausted ({kind:?}); increase --max-turns if needed"
            )))
        }
        flm_agent::agent_loop::FinishReason::LoopDetected { details } => {
            Err(flm_common::Error::Compute(format!(
                "agent stopped: repetitive tool call loop detected ({details})"
            )))
        }
        flm_agent::agent_loop::FinishReason::Timeout => Err(flm_common::Error::Compute(
            format_agent_timeout_breakdown(&outcome.stats, timeout_ctx.mode, timeout_ctx.limit),
        )),
        flm_agent::agent_loop::FinishReason::Cancelled => Err(flm_common::Error::Compute(
            "agent execution cancelled".to_owned(),
        )),
        flm_agent::agent_loop::FinishReason::MalformedToolCalls { attempts } => {
            Err(flm_common::Error::Compute(format!(
                "agent stopped: malformed tool calls after {attempts} attempts"
            )))
        }
        flm_agent::agent_loop::FinishReason::ContentFilter => Err(flm_common::Error::Compute(
            "agent stopped by content filter".to_owned(),
        )),
        flm_agent::agent_loop::FinishReason::ToolCalls => Err(flm_common::Error::Compute(
            "agent halted with unexecuted tool calls".to_owned(),
        )),
        flm_agent::agent_loop::FinishReason::Error(err) => Err(flm_common::Error::Compute(
            format!("agent execution failed: {err}"),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_agent_event_with_color_respects_no_color_flag() {
        let ev = AgentLoopEvent::ToolExecutionStarted {
            call_id: flm_agent::ToolCallId::new("c1"),
            name: flm_agent::ToolName::new("read_file"),
        };
        let plain = super::super::format_agent_event_with_color(&ev, false).expect("plain");
        assert!(
            !plain.contains("\x1b["),
            "plain output must omit ANSI codes: {plain}"
        );
        let colored = super::super::format_agent_event_with_color(&ev, true).expect("colored");
        assert!(
            colored.contains("\x1b["),
            "colored output must include ANSI codes: {colored}"
        );
    }
}
