//! CLI argument normalization and top-level `RawCli` / `Cli` parser (`L131.A.1`, `L138.H.1`).

use std::path::PathBuf;

use clap::Parser;
use flm_cli::{backend::BackendKind, cmd};

use crate::Commands;

fn parse_effort_level_arg(raw: &str) -> Result<flm_config::ReasoningEffortLevel, String> {
    flm_config::ReasoningEffortLevel::parse_token(raw)
        .ok_or_else(|| format!("invalid --effort '{raw}': expected low, medium, high, or max"))
}

/// Separate `clap::Args` group for headless CI flags so `RawCli::augment_args` stays compact on debug stacks.
#[derive(clap::Args, Debug, Default)]
pub(crate) struct HeadlessCiCliArgs {
    /// Explicit non-interactive single-turn print mode (`-p` / `--print`, Claude Code CI parity).
    #[arg(short = 'p', long = "print")]
    pub(crate) print_mode: bool,

    /// Hermetic CI mode: skip local hooks, MCP servers, and `AGENTS.md` / `CLAUDE.md` discovery.
    #[arg(long = "bare", global = true, help_heading = "Agent & CI")]
    pub(crate) bare: bool,

    /// Per-run tool allowlist (comma-separated or repeated: `--allowed-tools Read,Edit,Bash`).
    #[arg(
        long = "allowed-tools",
        visible_alias = "allowedTools",
        value_delimiter = ',',
        global = true,
        help_heading = "Agent & CI"
    )]
    pub(crate) allowed_tools: Vec<String>,

    /// Per-run tool denylist (comma-separated or repeated: `--disallowed-tools shell,http_fetch`).
    #[arg(
        long = "disallowed-tools",
        visible_alias = "disallowedTools",
        value_delimiter = ',',
        global = true,
        help_heading = "Agent & CI"
    )]
    pub(crate) disallowed_tools: Vec<String>,

    /// Maximum agentic turns before stopping in headless mode.
    #[arg(long = "max-turns", global = true, help_heading = "Agent & CI")]
    pub(crate) max_turns: Option<u32>,

    /// Maximum cloud spend budget in USD before halting.
    #[arg(long = "max-budget-usd", global = true, help_heading = "Agent & CI")]
    pub(crate) max_budget_usd: Option<f64>,

    /// Additional workspace directory accessible to file tools.
    #[arg(long = "add-dir", global = true, help_heading = "Agent & CI")]
    pub(crate) add_dirs: Vec<PathBuf>,

    /// JSON Schema constraining structured final output in headless mode.
    #[arg(long = "json-schema", global = true, help_heading = "Agent & CI")]
    pub(crate) json_schema: Option<String>,

    /// Unified reasoning effort override (`low`, `medium`, `high`, `max`).
    #[arg(
        long = "effort",
        global = true,
        value_parser = parse_effort_level_arg,
        help_heading = "Sampling & Thinking"
    )]
    pub(crate) effort: Option<flm_config::ReasoningEffortLevel>,
}

#[derive(Parser, Debug)]
#[command(
    author,
    version,
    about = "Fast local MoE inference, chat, and coding agent in pure Rust",
    args_conflicts_with_subcommands = false
)]
pub(crate) struct RawCli {
    /// Enable verbose tracing diagnostics and banner output (alias: --debug).
    #[arg(
        short,
        long,
        global = true,
        visible_alias = "debug",
        help_heading = "Output & Logging"
    )]
    pub(crate) verbose: bool,

    /// Suppress all normal output, only printing errors (or JSON data).
    #[arg(short, long, global = true, help_heading = "Output & Logging")]
    pub(crate) quiet: bool,

    /// Format output as JSON.
    #[arg(long, global = true, help_heading = "Output & Logging")]
    pub(crate) json: bool,

    /// Explicit log level filter (trace, debug, info, warn, error, off).
    #[arg(long, global = true, help_heading = "Output & Logging")]
    pub(crate) log_level: Option<flm_cli::output::LogLevel>,

    /// Path to file where tracing logs should be written instead of stderr.
    #[arg(long, global = true, help_heading = "Output & Logging")]
    pub(crate) log_file: Option<PathBuf>,

    /// Execution backend to use for compute.
    #[arg(
        long,
        global = true,
        value_enum,
        default_value_t = BackendKind::Auto,
        help_heading = "Engine & Memory"
    )]
    pub(crate) backend: BackendKind,

    /// Compile audited first-party `wgpu` shaders without Naga runtime bounds checks.
    #[arg(long, global = true, help_heading = "Engine & Memory")]
    pub(crate) wgpu_trusted_shaders: bool,

    /// Disable speculative lookahead prerouter, forcing pure demand paging.
    #[arg(long, global = true, help_heading = "Engine & Memory")]
    pub(crate) no_prerouter: bool,

    /// Explicitly enable speculative lookahead prerouter.
    #[arg(long, global = true, help_heading = "Engine & Memory")]
    pub(crate) prerouter: bool,

    /// Enable legacy history slot staging on non-consumer layers.
    #[arg(long, global = true, help_heading = "Engine & Memory")]
    pub(crate) history_slots: bool,

    /// Skip eager whole-layer expert preload and load experts on demand during prefill.
    #[arg(long, global = true, help_heading = "Engine & Memory")]
    pub(crate) prefill_ondemand: bool,

    // Track L103.H.3
    /// Speculative MoE expert prefetch strategy (`none`, `depth-1`, `adaptive`, `disabled`, `lookahead-gate`, `early-async`).
    #[arg(long, global = true, help_heading = "Engine & Memory")]
    pub(crate) moe_prefetch: Option<flm_stream::MoePrefetchStrategy>,

    // Track L103.A.1
    /// Repack model weights in place with crash-safe recovery and minimal extra disk space.
    #[arg(long, global = true, hide = true)]
    pub(crate) in_place: bool,

    // Track L115.E.2
    /// Memory coexistence policy (`max`, `balanced`, `coexist`).
    #[arg(long, global = true, help_heading = "Engine & Memory")]
    pub(crate) memory_mode: Option<String>,

    // Track L115.E.2
    /// Maximum total RAM budget for model weights, KV cache, and I/O buffers (e.g. `"6 GiB"`).
    #[arg(long, global = true, help_heading = "Engine & Memory")]
    pub(crate) max_ram: Option<String>,

    // Track L115.E.2
    /// Minimum host RAM kept free for the operating system (e.g. `"4 GiB"`).
    #[arg(long, global = true, help_heading = "Engine & Memory")]
    pub(crate) leave_free_ram: Option<String>,

    // Track L131.A.1
    /// Continue the most recent conversation in the active workspace (`-c` / `--continue`).
    #[arg(
        short = 'c',
        long = "continue",
        global = true,
        help_heading = "Session"
    )]
    pub(crate) continue_session: bool,

    // Track L131.A.1
    /// Resume a specific conversation ID (`-r <id>` / `--resume <id>`).
    #[arg(
        short = 'r',
        long = "resume-id",
        visible_alias = "resume",
        help_heading = "Session"
    )]
    pub(crate) resume_id: Option<String>,

    // Track L131.A.1
    /// Fork the resumed or continued conversation branch (`--fork`).
    #[arg(long, global = true, help_heading = "Session")]
    pub(crate) fork: bool,

    // Track L131.A.1
    /// Select declarative agent profile (`--agent <profile>`, e.g. `build`, `plan`, `explore`).
    #[arg(long = "agent-profile", visible_alias = "agent")]
    pub(crate) agent_profile: Option<String>,

    // Track L131.A.1
    /// Execute an initial slash command upon session launch (`--command <slash_cmd>`).
    #[arg(long = "command")]
    pub(crate) slash_command: Option<String>,

    // Track L131.A.1
    /// Output format for headless/piped turns (`json`, `ndjson`, `stream-json`, `markdown`, `text`).
    #[arg(long = "format", visible_alias = "output-format", value_enum)]
    pub(crate) output_format: Option<cmd::chat::CliOutputFormat>,

    /// Headless CI & scripting flags (`-p`/`--print`, `--bare`, `--allowed-tools`, `--max-turns`, `--effort`, ...).
    #[command(flatten)]
    pub(crate) headless_ci: HeadlessCiCliArgs,

    // Track L131.D.1
    /// Isolate the session inside a dedicated Git/Jujutsu worktree.
    #[arg(long = "worktree", global = true, help_heading = "Session")]
    pub(crate) worktree: Option<String>,

    /// Override the shared persistent store directory (`trajectories.redb`, `agent.toml`, `models/`).
    #[arg(long = "store-dir", global = true, help_heading = "Session")]
    pub(crate) store_dir: Option<PathBuf>,

    /// Orchestrator subagent wave routing mode (`disabled`, `auto`, `prefer-small-subagents`, `force-shared-prefill`).
    #[arg(
        long = "orchestrator-mode",
        global = true,
        value_name = "MODE",
        help_heading = "Agent & CI"
    )]
    pub(crate) orchestrator_mode: Option<flm_config::OrchestratorSubagentMode>,

    /// Explicit KV cache precision override (`f32`, `bf16`, `fp8_e4m3`, `wht_kv4`).
    #[arg(
        long = "kv-precision",
        global = true,
        value_name = "PRECISION",
        help_heading = "Engine & Memory"
    )]
    pub(crate) kv_precision: Option<String>,

    /// Training-free `WHT-2bit` sparse KV paging mode (`disabled`, `auto`, `wht_sketch_topk`).
    #[arg(
        long = "sparse-kv",
        global = true,
        value_name = "MODE",
        help_heading = "Engine & Memory"
    )]
    pub(crate) sparse_kv: Option<String>,

    // Track L131.A.1
    /// Optional top-level initial prompt (`flm "<prompt>"`).
    #[arg(value_name = "PROMPT")]
    pub(crate) prompt: Option<String>,

    #[command(subcommand)]
    pub(crate) command: Option<Commands>,
}

#[derive(Debug)]
pub(crate) struct Cli {
    pub(crate) verbose: bool,
    pub(crate) quiet: bool,
    pub(crate) json: bool,
    pub(crate) log_level: Option<flm_cli::output::LogLevel>,
    pub(crate) log_file: Option<PathBuf>,
    pub(crate) backend: BackendKind,
    #[cfg(test)]
    pub(crate) wgpu_trusted_shaders: bool,
    pub(crate) no_prerouter: bool,
    pub(crate) prerouter: bool,
    pub(crate) history_slots: bool,
    pub(crate) prefill_ondemand: bool,
    pub(crate) moe_prefetch: Option<flm_stream::MoePrefetchStrategy>,
    pub(crate) in_place: bool,
    pub(crate) memory_mode: Option<String>,
    pub(crate) max_ram: Option<String>,
    pub(crate) leave_free_ram: Option<String>,
    pub(crate) continue_session: bool,
    pub(crate) resume_id: Option<String>,
    pub(crate) fork: bool,
    pub(crate) agent_profile: Option<String>,
    pub(crate) slash_command: Option<String>,
    pub(crate) output_format: Option<cmd::chat::CliOutputFormat>,
    pub(crate) headless_ci: cmd::chat::HeadlessCiOptions,
    pub(crate) worktree: Option<String>,
    pub(crate) store_dir: Option<PathBuf>,
    #[cfg(test)]
    pub(crate) orchestrator_mode: Option<flm_config::OrchestratorSubagentMode>,
    pub(crate) kv_precision: Option<String>,
    pub(crate) sparse_kv: Option<String>,
    pub(crate) initial_prompt: Option<String>,
    pub(crate) zero_arg_entry: bool,
    pub(crate) command: Commands,
}

pub(crate) fn is_known_subcommand(tok: &str) -> bool {
    matches!(
        tok,
        "download"
            | "pull"
            | "get"
            | "search"
            | "repack"
            | "strip-vision"
            | "quantize"
            | "eval"
            | "finetune"
            | "distil"
            | "pretrain"
            | "train-head"
            | "adapter"
            | "inspect"
            | "run"
            | "chat"
            | "bench"
            | "benchmark"
            | "status"
            | "verify"
            | "serve"
            | "agent"
            | "models"
            | "list"
            | "supervise"
            | "runs"
            | "attach"
            | "steer"
            | "cancel"
            | "grant"
            | "changes"
            | "diff"
            | "revert"
            | "review"
            | "config"
            | "mcp"
            | "mcp-auth"
            | "mcp-tunnel-connect"
            | "init"
            | "replay"
            | "tasks"
            | "state"
            | "permissions"
            | "workspace"
            | "device"
            | "tui"
            | "export"
            | "stats"
            | "completions"
            | "ps"
            | "stop"
            | "create"
            | "doctor"
            | "box"
            | "flm-box"
            | "acp"
            | "pr"
            | "github"
            | "skills"
            | "plugin"
            | "plugins"
            | "memory"
            | "node"
            | "pair"
            | "cluster"
            | "heartbeat"
            | "channels"
            | "ngram"
            | "help"
    )
}

fn normalize_state_export_positional(raw: &mut Vec<String>) {
    let Some(state_idx) = raw.iter().position(|t| t == "state") else {
        return;
    };
    let Some(export_offset) = raw
        .get(state_idx + 1..)
        .and_then(|s| s.iter().position(|t| t == "export"))
    else {
        return;
    };
    let export_idx = state_idx + 1 + export_offset;
    let tail = raw.get(export_idx + 1..).unwrap_or(&[]);
    if tail.iter().any(|t| {
        t == "-o" || t == "--output" || t.starts_with("--output=") || t == "-h" || t == "--help"
    }) {
        return;
    }
    let mut i = export_idx + 1;
    while let Some(tok) = raw.get(i) {
        if matches!(
            tok.as_str(),
            "--days"
                | "--store-dir"
                | "--log-level"
                | "--log-file"
                | "--backend"
                | "--moe-prefetch"
                | "--memory-mode"
                | "--max-ram"
                | "--leave-free-ram"
                | "-r"
                | "--resume-id"
                | "--agent-profile"
                | "--worktree"
                | "--orchestrator-mode"
        ) {
            i += 2;
            continue;
        }
        if !tok.starts_with('-') {
            raw.insert(i, "--output".to_owned());
            return;
        }
        i += 1;
    }
}

fn normalize_run_positional_prompt(raw: &mut Vec<String>) {
    let Some(run_idx) = raw.iter().skip(1).position(|t| t == "run").map(|p| p + 1) else {
        return;
    };
    let tail = raw.get(run_idx + 1..).unwrap_or(&[]);
    if tail.iter().any(|t| {
        t == "-p" || t == "--prompt" || t.starts_with("--prompt=") || t == "-h" || t == "--help"
    }) {
        return;
    }
    let mut positional_indices = Vec::new();
    let mut i = run_idx + 1;
    while let Some(tok) = raw.get(i) {
        if matches!(
            tok.as_str(),
            "--arch"
                | "--max-tokens"
                | "--log-level"
                | "--log-file"
                | "--temp"
                | "--top-p"
                | "--backend"
                | "--top-k"
                | "--min-p"
                | "--repeat-penalty"
                | "--stop"
                | "--moe-prefetch"
                | "--seed"
                | "--memory-mode"
                | "--max-ram"
                | "--leave-free-ram"
                | "--slots"
                | "--reasoning-budget"
                | "--grammar-file"
                | "-r"
                | "--resume-id"
                | "--threads"
                | "--agent-profile"
                | "--threads-batch"
                | "--worktree"
                | "--store-dir"
                | "--orchestrator-mode"
        ) {
            i += 2;
            continue;
        }
        if !tok.starts_with('-') {
            positional_indices.push(i);
            if positional_indices.len() == 2 {
                raw.insert(i, "--prompt".to_owned());
                return;
            }
        }
        i += 1;
    }
}

fn try_rewrite_mcp_subcommand(raw: &[String]) -> Option<Vec<String>> {
    let pos = raw.iter().enumerate().skip(1).find_map(|(i, t)| {
        (t == "mcp"
            && matches!(
                raw.get(i + 1).map(String::as_str),
                Some("auth" | "tunnel-connect")
            ))
        .then_some(i)
    })?;
    let mut rewritten = raw.get(..pos).unwrap_or(&[]).to_vec();
    if let Some(sub) = raw.get(pos + 1) {
        rewritten.push(format!("mcp-{sub}"));
    }
    if let Some(tail) = raw.get(pos + 2..) {
        rewritten.extend_from_slice(tail);
    }
    Some(rewritten)
}

fn copy_passthrough_or_box_tail(raw: &[String], mut idx: usize, out: &mut Vec<String>) {
    let Some(tok) = raw.get(idx) else {
        return;
    };
    out.push(tok.clone());
    idx += 1;
    if tok == "box" || tok == "flm-box" {
        while let Some(opt_tok) = raw.get(idx) {
            if opt_tok == "--json" || opt_tok == "--quiet" || opt_tok == "-q" {
                out.push(opt_tok.clone());
                idx += 1;
            } else {
                break;
            }
        }
        if let Some(next_tok) = raw.get(idx) {
            let is_single_help = raw.len() == idx + 1 && (next_tok == "-h" || next_tok == "--help");
            if next_tok != "--" && !is_single_help {
                out.push("--".to_owned());
            }
        }
    }
    while let Some(rem) = raw.get(idx) {
        out.push(rem.clone());
        idx += 1;
    }
}

pub(crate) fn normalize_l131_argv<I, T>(itr: I) -> Vec<String>
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    let mut raw: Vec<String> = itr
        .into_iter()
        .map(|x| x.into().to_string_lossy().into_owned())
        .collect();
    normalize_state_export_positional(&mut raw);
    normalize_run_positional_prompt(&mut raw);
    if let Some(rewritten) = try_rewrite_mcp_subcommand(&raw) {
        return rewritten;
    }
    let has_chat_or_agent_subcmd = raw.iter().skip(1).any(|t| t == "chat" || t == "agent");
    let has_finetune_subcmd = raw.iter().skip(1).any(|t| t == "finetune");
    let has_export_subcmd = raw.iter().skip(1).any(|t| t == "export");
    let mut hoisted_top_flags: Vec<String> = Vec::new();
    let mut out = Vec::with_capacity(raw.len() + 2);
    let mut idx = 0usize;
    while let Some(tok) = raw.get(idx) {
        if idx > 0 && (tok == "--" || tok == "box" || tok == "flm-box") {
            copy_passthrough_or_box_tail(&raw, idx, &mut out);
            break;
        }
        if !has_export_subcmd && idx > 0 {
            if tok == "--format"
                && let Some(next) = raw.get(idx + 1)
            {
                hoisted_top_flags.push("--format".to_owned());
                hoisted_top_flags.push(next.clone());
                idx += 2;
                continue;
            }
            if tok.starts_with("--format=") {
                hoisted_top_flags.push(tok.clone());
                idx += 1;
                continue;
            }
        }
        if (tok == "-r" || tok == "--resume-id")
            && idx > 0
            && let Some(next) = raw.get(idx + 1)
        {
            hoisted_top_flags.push("--resume-id".to_owned());
            hoisted_top_flags.push(next.clone());
            idx += 2;
            continue;
        }
        if let Some(val) = tok.strip_prefix("--resume-id=")
            && idx > 0
        {
            hoisted_top_flags.push(format!("--resume-id={val}"));
            idx += 1;
            continue;
        }
        if tok == "--agent-profile"
            && idx > 0
            && let Some(next) = raw.get(idx + 1)
        {
            hoisted_top_flags.push("--agent-profile".to_owned());
            hoisted_top_flags.push(next.clone());
            idx += 2;
            continue;
        }
        if let Some(val) = tok.strip_prefix("--agent-profile=")
            && idx > 0
        {
            hoisted_top_flags.push(format!("--agent-profile={val}"));
            idx += 1;
            continue;
        }
        if tok == "--resume" && !has_finetune_subcmd {
            if let Some(next) = raw.get(idx + 1)
                && !next.starts_with('-')
                && !is_known_subcommand(next)
            {
                hoisted_top_flags.push("--resume-id".to_owned());
                hoisted_top_flags.push(next.clone());
                if has_chat_or_agent_subcmd {
                    out.push("--resume".to_owned());
                }
                idx += 2;
                continue;
            }
            if !has_chat_or_agent_subcmd {
                hoisted_top_flags.push("--resume-id".to_owned());
                hoisted_top_flags.push("last".to_owned());
                idx += 1;
                continue;
            }
        } else if tok == "--agent" {
            if let Some(next) = raw.get(idx + 1)
                && !next.starts_with('-')
                && !is_known_subcommand(next)
            {
                hoisted_top_flags.push("--agent-profile".to_owned());
                hoisted_top_flags.push(next.clone());
                if has_chat_or_agent_subcmd {
                    out.push("--agent".to_owned());
                }
                idx += 2;
                continue;
            }
            if !has_chat_or_agent_subcmd {
                hoisted_top_flags.push("--agent-profile".to_owned());
                hoisted_top_flags.push("build".to_owned());
                idx += 1;
                continue;
            }
        }
        out.push(tok.clone());
        idx += 1;
    }
    if !hoisted_top_flags.is_empty() && !out.is_empty() {
        out.splice(1..1, hoisted_top_flags);
    }
    out
}

fn propagate_store_dir_to_subcommand(command: &mut Commands, store_override: &std::path::Path) {
    match command {
        Commands::Doctor(args) if args.store_dir.is_none() => {
            args.store_dir = Some(store_override.to_path_buf());
        }
        Commands::Permissions(args) if args.store_dir.is_none() => {
            args.store_dir = Some(store_override.to_path_buf());
        }
        Commands::State(args) if args.store_dir.is_none() => {
            args.store_dir = Some(store_override.to_path_buf());
        }
        Commands::Export(args) if args.store_dir.is_none() => {
            args.store_dir = Some(store_override.to_path_buf());
        }
        Commands::Stats(args) if args.store_dir.is_none() => {
            args.store_dir = Some(store_override.to_path_buf());
        }
        Commands::Tasks(args) if args.store_dir.is_none() => {
            args.store_dir = Some(store_override.to_path_buf());
        }
        Commands::Tui(args) if args.store_dir.is_none() => {
            args.store_dir = Some(store_override.to_path_buf());
        }
        Commands::Plugin(args) if args.store_dir.is_none() => {
            args.store_dir = Some(store_override.to_path_buf());
        }
        Commands::Adapter {
            command:
                cmd::AdapterSubcommand::Activate { store_dir, .. }
                | cmd::AdapterSubcommand::Deactivate { store_dir, .. },
        } => {
            *store_dir = store_override.to_path_buf();
        }
        _ => {}
    }
}

impl Cli {
    pub(crate) fn from_raw(raw: RawCli) -> Self {
        flm_cli::backend::set_cli_wgpu_trusted_shaders_override(Some(raw.wgpu_trusted_shaders));
        cmd::agent::set_cli_orchestrator_mode_override(raw.orchestrator_mode);
        let headless_ci = cmd::chat::HeadlessCiOptions {
            print_mode: raw.headless_ci.print_mode,
            bare: raw.headless_ci.bare,
            allowed_tools: raw.headless_ci.allowed_tools,
            disallowed_tools: raw.headless_ci.disallowed_tools,
            max_turns: raw.headless_ci.max_turns,
            max_budget_usd: raw.headless_ci.max_budget_usd,
            add_dirs: raw.headless_ci.add_dirs,
            json_schema: raw.headless_ci.json_schema,
            effort: raw.headless_ci.effort,
        };
        cmd::chat::set_cli_headless_ci_options(Some(headless_ci.clone()));
        if raw.max_ram.is_some() || raw.leave_free_ram.is_some() || raw.memory_mode.is_some() {
            let mut overrides = flm_cli::backend::active_fit_overrides();
            if let Some(ref max_ram) = raw.max_ram {
                overrides.memory_ceiling = Some(max_ram.clone());
            }
            if let Some(ref leave_free_ram) = raw.leave_free_ram {
                overrides.leave_free_ram = Some(leave_free_ram.clone());
            }
            if let Some(ref mode_raw) = raw.memory_mode {
                match mode_raw.parse::<flm_config::MemoryCoexistenceMode>() {
                    Ok(mode) => overrides.memory_mode = Some(mode),
                    Err(err) => {
                        tracing::warn!(error = %err, mode = %mode_raw, "Invalid --memory-mode value");
                    }
                }
            }
            flm_cli::backend::set_cli_fit_overrides(Some(overrides));
        }
        let zero_arg_entry = raw.command.is_none();
        let resume_flag = raw.continue_session || raw.resume_id.is_some();
        let agent_profile = raw.agent_profile.or_else(|| {
            if zero_arg_entry {
                Some("build".to_owned())
            } else {
                None
            }
        });
        let mut command = raw.command.unwrap_or_else(|| Commands::Chat {
            subcommand: None,
            model_dir: PathBuf::from("."),
            arch: None,
            system: None,
            temp: None,
            max_tokens: None,
            greedy: false,
            ephemeral: false,
            agent: true,
            thinking: false,
            no_thinking: false,
            slots: None,
            resume: resume_flag,
            provider: None,
            api_key: None,
            remote_url: None,
            remote_model: None,
            tier: None,
            cloud_policy: None,
            reasoning_budget: None,
        });
        if let Some(ref store_override) = raw.store_dir {
            propagate_store_dir_to_subcommand(&mut command, store_override);
        }
        Self {
            verbose: raw.verbose,
            quiet: raw.quiet,
            json: raw.json,
            log_level: raw.log_level,
            log_file: raw.log_file,
            backend: raw.backend,
            #[cfg(test)]
            wgpu_trusted_shaders: raw.wgpu_trusted_shaders,
            no_prerouter: raw.no_prerouter,
            prerouter: raw.prerouter,
            history_slots: raw.history_slots,
            prefill_ondemand: raw.prefill_ondemand,
            moe_prefetch: raw.moe_prefetch,
            in_place: raw.in_place,
            memory_mode: raw.memory_mode,
            max_ram: raw.max_ram,
            leave_free_ram: raw.leave_free_ram,
            continue_session: raw.continue_session,
            resume_id: raw.resume_id,
            fork: raw.fork,
            agent_profile,
            slash_command: raw.slash_command,
            output_format: raw.output_format,
            headless_ci,
            worktree: raw.worktree,
            store_dir: raw.store_dir,
            #[cfg(test)]
            orchestrator_mode: raw.orchestrator_mode,
            kv_precision: raw.kv_precision,
            sparse_kv: raw.sparse_kv,
            initial_prompt: raw.prompt,
            zero_arg_entry,
            command,
        }
    }

    #[cfg(test)]
    pub(crate) fn try_parse_from<I, T>(itr: I) -> Result<Self, clap::Error>
    where
        I: IntoIterator<Item = T>,
        T: Into<std::ffi::OsString> + Clone,
    {
        // Serialize against tests inspecting process-global overrides mutated by `from_raw`.
        let _lock = tests::lock_cli_global_overrides();
        let normalized = normalize_l131_argv(itr);
        RawCli::try_parse_from(normalized).map(Self::from_raw)
    }

    pub(crate) fn to_launch_options(
        &self,
        piped_stdin: Option<String>,
    ) -> cmd::chat::ChatLaunchOptions {
        cmd::chat::ChatLaunchOptions {
            continue_session: self.continue_session,
            resume_id: self.resume_id.clone(),
            fork: self.fork,
            agent_profile: self.agent_profile.clone(),
            initial_slash_command: self.slash_command.clone(),
            initial_prompt: self.initial_prompt.clone(),
            output_format: self.output_format,
            attach_url: None,
            piped_stdin,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Cli;

    static CLI_GLOBAL_OVERRIDE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    thread_local! {
        static CLI_OVERRIDE_LOCK_HELD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    pub(super) struct CliGlobalOverrideGuard(Option<std::sync::MutexGuard<'static, ()>>);

    impl Drop for CliGlobalOverrideGuard {
        fn drop(&mut self) {
            if self.0.is_some() {
                CLI_OVERRIDE_LOCK_HELD.with(|held| held.set(false));
            }
        }
    }

    pub(super) fn lock_cli_global_overrides() -> CliGlobalOverrideGuard {
        if CLI_OVERRIDE_LOCK_HELD.with(std::cell::Cell::get) {
            return CliGlobalOverrideGuard(None);
        }
        let guard = CLI_GLOBAL_OVERRIDE_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        CLI_OVERRIDE_LOCK_HELD.with(|held| held.set(true));
        CliGlobalOverrideGuard(Some(guard))
    }

    #[test]
    fn l192b_cli_parses_wgpu_trusted_shaders_global_flag() {
        let _lock = lock_cli_global_overrides();
        let default_cli = Cli::try_parse_from(["flm", "run", "/tmp/m", "-p", "hi"])
            .expect("parse default run args");
        assert!(!default_cli.wgpu_trusted_shaders);
        assert_eq!(
            flm_cli::backend::cli_wgpu_trusted_shaders_override(),
            Some(false)
        );

        let trusted_run = Cli::try_parse_from([
            "flm",
            "run",
            "/tmp/m",
            "-p",
            "hi",
            "--backend",
            "wgpu",
            flm_cli::backend::FLAG_WGPU_TRUSTED_SHADERS,
        ])
        .expect("parse run --wgpu-trusted-shaders");
        assert!(trusted_run.wgpu_trusted_shaders);
        assert_eq!(
            flm_cli::backend::cli_wgpu_trusted_shaders_override(),
            Some(true)
        );
        assert_eq!(
            flm_cli::backend::resolve_cli_wgpu_shader_bounds_policy(
                flm_config::WgpuShaderBoundsConfig::Checked,
                trusted_run.wgpu_trusted_shaders,
            ),
            gpu_compute::WgpuShaderBoundsPolicy::Trusted,
        );

        // Clean up global override so later tests observe default Checked behavior.
        flm_cli::backend::set_cli_wgpu_trusted_shaders_override(None);
    }

    #[test]
    fn l194b_cli_parses_orchestrator_mode_global_flag() {
        use flm_config::{FlmConfig, OrchestratorSubagentMode};
        struct OverrideResetGuard;
        impl Drop for OverrideResetGuard {
            fn drop(&mut self) {
                flm_cli::cmd::agent::set_cli_orchestrator_mode_override(None);
            }
        }

        let _lock = lock_cli_global_overrides();
        let _reset_guard = OverrideResetGuard;

        let default_cli = Cli::try_parse_from(["flm", "agent", "."]).expect("parse default agent");
        assert_eq!(default_cli.orchestrator_mode, None);
        assert_eq!(flm_cli::cmd::agent::cli_orchestrator_mode_override(), None);
        assert_eq!(
            flm_cli::cmd::agent::resolve_effective_orchestrator_mode(
                OrchestratorSubagentMode::Auto
            ),
            OrchestratorSubagentMode::Auto
        );

        for (flag_val, expected) in [
            ("disabled", OrchestratorSubagentMode::Disabled),
            ("auto", OrchestratorSubagentMode::Auto),
            (
                "prefer-small-subagents",
                OrchestratorSubagentMode::PreferSmallSubagents,
            ),
            (
                "force-shared-prefill",
                OrchestratorSubagentMode::ForceSharedPrefill,
            ),
        ] {
            let parsed = Cli::try_parse_from([
                "flm",
                "agent",
                ".",
                flm_cli::cmd::agent::FLAG_ORCHESTRATOR_MODE,
                flag_val,
            ])
            .expect("parse agent --orchestrator-mode");
            assert_eq!(parsed.orchestrator_mode, Some(expected));
            assert_eq!(
                flm_cli::cmd::agent::cli_orchestrator_mode_override(),
                Some(expected)
            );
            assert_eq!(
                flm_cli::cmd::agent::resolve_effective_orchestrator_mode(
                    OrchestratorSubagentMode::Auto
                ),
                expected
            );
        }

        let tmp = tempfile::tempdir().expect("tempdir");
        let chat_parsed = Cli::try_parse_from([
            "flm",
            "chat",
            flm_cli::cmd::agent::FLAG_ORCHESTRATOR_MODE,
            "force-shared-prefill",
        ])
        .expect("parse chat --orchestrator-mode");
        assert_eq!(
            chat_parsed.orchestrator_mode,
            Some(OrchestratorSubagentMode::ForceSharedPrefill)
        );
        let (_wd, resolved_chat_cfg) =
            flm_cli::cmd::chat::resolve_cli_workdir_and_config(Some(tmp.path()), None)
                .expect("resolve chat config");
        assert_eq!(
            resolved_chat_cfg
                .config
                .model_tiers
                .orchestrator_subagent_mode,
            OrchestratorSubagentMode::ForceSharedPrefill
        );
        let chat_cfg = flm_cli::cmd::chat::build_cli_chat_config(
            tmp.path().to_path_buf(),
            &FlmConfig::default(),
            tmp.path(),
            None,
            true,
        );
        assert_eq!(
            chat_cfg.agent_config.model_tiers.orchestrator_subagent_mode,
            OrchestratorSubagentMode::ForceSharedPrefill
        );

        let prompt_parsed = Cli::try_parse_from([
            "flm",
            "summarize",
            flm_cli::cmd::agent::FLAG_ORCHESTRATOR_MODE,
            "prefer-small-subagents",
        ])
        .expect("parse default prompt --orchestrator-mode");
        assert_eq!(
            prompt_parsed.orchestrator_mode,
            Some(OrchestratorSubagentMode::PreferSmallSubagents)
        );
        let prompt_chat_cfg = flm_cli::cmd::chat::build_cli_chat_config(
            tmp.path().to_path_buf(),
            &FlmConfig::default(),
            tmp.path(),
            None,
            false,
        );
        assert_eq!(
            prompt_chat_cfg
                .agent_config
                .model_tiers
                .orchestrator_subagent_mode,
            OrchestratorSubagentMode::PreferSmallSubagents
        );

        let bad_err = Cli::try_parse_from([
            "flm",
            "agent",
            ".",
            flm_cli::cmd::agent::FLAG_ORCHESTRATOR_MODE,
            "invalid-mode",
        ])
        .expect_err("invalid --orchestrator-mode must fail clap validation");
        assert!(bad_err.to_string().contains("invalid-mode"));
    }

    #[test]
    fn headless_ci_flags_and_plugin_subcommand_parse() {
        struct CiOverrideResetGuard;
        impl Drop for CiOverrideResetGuard {
            fn drop(&mut self) {
                flm_cli::cmd::chat::set_cli_headless_ci_options(None);
                flm_cli::cmd::agent::set_cli_orchestrator_mode_override(None);
            }
        }

        let _lock = lock_cli_global_overrides();
        let _reset = CiOverrideResetGuard;
        let parsed = Cli::try_parse_from([
            "flm",
            "-p",
            "--bare",
            "--allowed-tools",
            "file_read,lsp",
            "--disallowed-tools",
            "shell_exec",
            "--max-turns",
            "7",
            "--max-budget-usd",
            "1.5",
            "--add-dir",
            "/tmp/extra-a",
            "--json-schema",
            r#"{"type":"object"}"#,
            "--effort",
            "high",
            "--format",
            "stream-json",
            "audit the crate",
        ])
        .expect("parse headless CI flags");
        assert!(parsed.headless_ci.print_mode);
        assert!(parsed.headless_ci.bare);
        assert_eq!(parsed.headless_ci.allowed_tools, vec!["file_read", "lsp"]);
        assert_eq!(parsed.headless_ci.disallowed_tools, vec!["shell_exec"]);
        assert_eq!(parsed.headless_ci.max_turns, Some(7));
        assert_eq!(parsed.headless_ci.max_budget_usd, Some(1.5));
        assert_eq!(
            parsed.headless_ci.add_dirs,
            vec![std::path::PathBuf::from("/tmp/extra-a")]
        );
        assert_eq!(
            parsed.headless_ci.json_schema.as_deref(),
            Some(r#"{"type":"object"}"#)
        );
        assert_eq!(
            parsed.headless_ci.effort,
            Some(flm_config::ReasoningEffortLevel::High)
        );
        assert_eq!(
            parsed.output_format,
            Some(flm_cli::cmd::chat::CliOutputFormat::StreamJson)
        );

        let camel = Cli::try_parse_from([
            "flm",
            "--allowedTools",
            "grep_search",
            "--disallowedTools",
            "file_write",
            "check",
        ])
        .expect("parse camelCase Claude Code aliases");
        assert_eq!(camel.headless_ci.allowed_tools, vec!["grep_search"]);
        assert_eq!(camel.headless_ci.disallowed_tools, vec!["file_write"]);

        let plugin = Cli::try_parse_from([
            "flm",
            "--store-dir",
            "/tmp/custom-store",
            "plugin",
            "install",
            "/tmp/my-plugin",
        ])
        .expect("parse flm plugin install");
        match plugin.command {
            crate::Commands::Plugin(args) => {
                assert_eq!(
                    args.store_dir,
                    Some(std::path::PathBuf::from("/tmp/custom-store"))
                );
                assert_eq!(
                    args.command,
                    Some(flm_cli::cmd::PluginSubcommand::Install {
                        source: "/tmp/my-plugin".to_owned(),
                        rev: None,
                    })
                );
            }
            other => panic!("expected Commands::Plugin, got {other:?}"),
        }
    }
}
