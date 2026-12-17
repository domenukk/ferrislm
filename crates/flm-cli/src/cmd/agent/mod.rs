//! Interactive sandboxed agent session with tool execution and multi-turn loops.

mod headless;
mod interactive;
mod markup_filter;

use std::{path::Path, sync::Arc};

pub use flm_agent::prompt::{
    BOOL_FALSE_STR, BOOL_TRUE_STR, THINK_CLOSE_TAG, THINK_OPEN_TAG, TOOL_CALL_ARGS_SEPARATOR,
    TOOL_CALL_PREFIX, TOOL_CALL_SUFFIX, TOOL_RESPONSE_IS_ERROR_SEPARATOR,
    TOOL_RESPONSE_OUTPUT_SEPARATOR, TOOL_RESPONSE_PREFIX, TOOL_RESPONSE_SUFFIX,
    render_agent_prompt,
};
use flm_agent::{Message, agent_loop::AgentLoopEvent};
use flm_common::Result;
use flm_runtime::backend::LocalBackend;
use flm_tokenizer::chat_template::ChatMessage;
pub use headless::{
    DEFAULT_HEADLESS_MAX_TURNS, DEFAULT_LOCAL_AGENT_INACTIVITY_TIMEOUT_SECS,
    FULL_AGENT_TOOLSET_MIN_CONTEXT_TOKENS, HeadlessAgentReport, run_headless_agent_with_backend,
    run_headless_agent_with_backend_and_resume,
};
pub use interactive::handle_chat_approval;
use interactive::run_agent_loop;

pub use super::agent_approval::*;
use crate::{
    backend::BackendKind,
    cmd::chat::{
        build_local_runtime_session, resolve_cli_workdir_and_config, run_on_cli_tokio_runtime,
    },
};

/// Fallback context window limit in tokens when CLI backend capabilities report 0.
pub const CLI_FALLBACK_CONTEXT_WINDOW_TOKENS: u32 = 32_768;
/// Default completion tokens reserved for response generation in headless mode.
pub const DEFAULT_HEADLESS_RESERVED_TOKENS: u32 = 512;
/// Default safety margin tokens for headless context planning.
pub const DEFAULT_HEADLESS_SAFETY_MARGIN_TOKENS: u32 = 64;
/// Fractional divisor for max completion token reservation.
pub const COMPLETION_RESERVATION_DIVISOR: u32 = 4;
/// Channel buffer capacity for token streaming.
pub const CHANNEL_BUFFER_CAPACITY: usize = 64;
/// Canonical CLI flag selecting the orchestrator subagent wave routing mode (`L194.B`).
pub const FLAG_ORCHESTRATOR_MODE: &str = "--orchestrator-mode";

static CLI_ORCHESTRATOR_MODE_OVERRIDE: std::sync::RwLock<
    Option<flm_config::OrchestratorSubagentMode>,
> = std::sync::RwLock::new(None);

/// Records the process-level `--orchestrator-mode` CLI override (`L194.B`).
pub fn set_cli_orchestrator_mode_override(mode: Option<flm_config::OrchestratorSubagentMode>) {
    let mut guard = match CLI_ORCHESTRATOR_MODE_OVERRIDE.write() {
        Ok(g) => g,
        Err(poisoned) => {
            tracing::warn!(error = %poisoned, "CLI orchestrator mode override lock poisoned");
            poisoned.into_inner()
        }
    };
    *guard = mode;
}

/// Returns the active `--orchestrator-mode` CLI override, if set (`L194.B`).
#[must_use]
pub fn cli_orchestrator_mode_override() -> Option<flm_config::OrchestratorSubagentMode> {
    match CLI_ORCHESTRATOR_MODE_OVERRIDE.read() {
        Ok(g) => *g,
        Err(poisoned) => {
            tracing::warn!(error = %poisoned, "CLI orchestrator mode override lock poisoned");
            *poisoned.into_inner()
        }
    }
}

/// Resolves the effective [`flm_config::OrchestratorSubagentMode`], giving precedence to an
/// explicit `--orchestrator-mode` CLI override over `configured` (`L194.B`).
#[must_use]
pub fn resolve_effective_orchestrator_mode(
    configured: flm_config::OrchestratorSubagentMode,
) -> flm_config::OrchestratorSubagentMode {
    cli_orchestrator_mode_override().unwrap_or(configured)
}

pub(super) const REPL_PROMPT: &str = ">>> ";
pub(super) const AGENT_HEADER_PLAIN: &str = "Agent:";
pub(super) const AGENT_HEADER: &str = "\x1b[1mAgent:\x1b[0m";
pub(super) const EXIT_GOODBYE: &str = "Goodbye!";
pub(super) const EXIT_AGENT: &str = "\nExiting agent.";
const SESSION_DIVIDER: &str = "============================================================";
const SESSION_HELP: &str = "Type 'exit' or 'quit' or send EOF (Ctrl+D) to end the session.";
const EPHEMERAL_NOTICE: &str = "Mode: Ephemeral (Anonymous - no persistent disk history)";
pub(super) const SMALL_CONTEXT_THRESHOLD_TOKENS: flm_agent::TokenCount =
    flm_agent::TokenCount(1024);
pub(super) const INITIAL_USER_MESSAGE_ID: &str = "u_init";

/// Arguments configuring the `flm agent` subcommand.
#[derive(Debug, Clone)]
pub struct AgentArgs<'a> {
    /// Path to model directory.
    pub model_dir: &'a Path,
    /// Explicit architecture override.
    pub arch: Option<&'a str>,
    /// Sandboxed working directory for file operations.
    pub workdir: Option<&'a Path>,
    /// Optional custom system prompt.
    pub system_prompt: Option<&'a str>,
    /// Optional headless prompt to execute non-interactively.
    pub prompt: Option<&'a str>,
    /// Maximum autonomous turns when running in headless mode.
    pub max_turns: Option<usize>,
    /// Whether to emit structured JSONL events to stdout.
    pub jsonl: bool,
    /// Sampling temperature override.
    pub temp: Option<f32>,
    /// Maximum new tokens per assistant turn.
    pub max_tokens: Option<usize>,
    /// Whether to force greedy sampling.
    pub greedy: bool,
    /// Force reasoning/thinking mode on.
    pub thinking: bool,
    /// Force reasoning/thinking mode off.
    pub no_thinking: bool,
    /// Optional explicit reasoning token budget per turn (`--reasoning-budget`).
    pub reasoning_budget: Option<usize>,
    /// Optional headless inactivity / wall-clock timeout in seconds (`--timeout <SECS>`).
    pub timeout_secs: Option<u64>,
    /// Whether to run session in ephemeral anonymous mode.
    pub ephemeral: bool,
    /// Execution compute backend.
    pub backend: BackendKind,
    /// Disable speculative lookahead prerouter.
    pub no_prerouter: bool,
    /// Whether to run in YOLO mode (auto-approves tool execution in headless mode).
    pub yolo: bool,
    /// Optional expert LRU slot capacity override.
    pub slots: Option<usize>,
    /// Resume an interrupted turn or conversation on startup.
    pub resume: bool,
    /// Optional declarative agent profile override (`build`, `plan`, `explore`, `verify`, etc.).
    pub agent_profile: Option<&'a str>,
}

/// Multi-scope user decision at an interactive security approval prompt (`TODO L70.B.2`).
/// Converts internal agent messages to tokenizer chat messages with XML tool markup.
#[must_use]
pub fn map_agent_messages_to_chat(messages: &[Message]) -> Vec<ChatMessage> {
    flm_agent::prompt::map_agent_messages_to_chat(messages)
}

/// Returns `true` when terminal stdout supports ANSI color and `NO_COLOR` is unset.
#[must_use]
pub fn should_use_ansi_color() -> bool {
    use std::io::IsTerminal;
    std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none()
}

/// Formats an agent loop event for terminal display (using ANSI color only on interactive TTYs).
#[must_use]
pub fn format_agent_event(event: &AgentLoopEvent) -> Option<String> {
    format_agent_event_with_color(event, should_use_ansi_color())
}

/// Formats an agent loop event for terminal display with explicit ANSI color control.
#[must_use]
pub fn format_agent_event_with_color(event: &AgentLoopEvent, use_color: bool) -> Option<String> {
    match event {
        AgentLoopEvent::ReasoningChunk(chunk) => Some(if use_color {
            format!("\x1b[90m{chunk}\x1b[0m")
        } else {
            chunk.clone()
        }),
        AgentLoopEvent::TokenChunk(chunk) => Some(chunk.clone()),
        AgentLoopEvent::ToolExecutionStarted { name, .. } => Some(if use_color {
            format!("\n\x1b[36m⚙ Executing tool: \x1b[1m{name}\x1b[0m...")
        } else {
            format!("\n⚙ Executing tool: {name}...")
        }),
        AgentLoopEvent::ToolExecutionCompleted {
            name,
            is_error,
            provenance,
            ..
        } => Some(match (*is_error, use_color) {
            (true, true) => format!("\x1b[31m✖ Tool '{name}' failed [{provenance}]\x1b[0m"),
            (true, false) => format!("✖ Tool '{name}' failed [{provenance}]"),
            (false, true) => format!("\x1b[32m✔ Tool '{name}' succeeded [{provenance}]\x1b[0m"),
            (false, false) => format!("✔ Tool '{name}' succeeded [{provenance}]"),
        }),
        AgentLoopEvent::ContextCompactionStarted {
            before_tokens,
            available_tokens,
            candidate_turns,
            summary_token_budget,
        } => {
            let msg = format!(
                "🗜️  Compacting context ({before_tokens}/{available_tokens} tokens · summarizing {candidate_turns} older turns via active model, summary budget {summary_token_budget} tokens)..."
            );
            Some(if use_color {
                format!("\x1b[33m{msg}\x1b[0m")
            } else {
                msg
            })
        }
        AgentLoopEvent::ContextCompacted(c) => Some(c.format_cli_banner()),
        AgentLoopEvent::PhaseTransition { .. } | AgentLoopEvent::Yielded(_) => None,
    }
}

/// Run an interactive or headless autonomous agent session with optional remote provider overrides.
///
/// # Errors
/// Returns an error if model files or remote configuration fail to load, turn budget is exhausted
/// in headless mode, or agent execution encounters a fatal error.
pub fn run_agent_with_remote(
    args: &AgentArgs<'_>,
    provider: Option<&str>,
    api_key: Option<&str>,
    remote_url: Option<&str>,
    remote_model: Option<&str>,
) -> Result<()> {
    let resume_opts = crate::cmd::chat::CliSessionResumeOptions::from_resume_flag(args.resume);
    run_agent_with_remote_and_resume(
        args,
        &resume_opts,
        provider,
        api_key,
        remote_url,
        remote_model,
    )
}

fn build_local_agent_backend(args: &AgentArgs<'_>) -> Result<Arc<LocalBackend>> {
    let (local_backend, _plan) = build_local_runtime_session(
        args.model_dir,
        args.arch,
        args.backend,
        args.no_prerouter,
        args.slots,
        args.ephemeral,
        false,
    )?;
    Ok(local_backend)
}

fn print_agent_session_banner(args: &AgentArgs<'_>, label: &str, workdir: &Path, headless: bool) {
    if headless && args.jsonl {
        return;
    }
    crate::out_println!("{SESSION_DIVIDER}");
    if headless {
        crate::out_println!("Flm Headless Agent Session ({label})");
    } else {
        crate::out_println!("Flm Agent Session ({label})");
    }
    crate::out_println!("Sandbox: {}", workdir.display());
    if !headless {
        if args.ephemeral {
            crate::out_println!("{EPHEMERAL_NOTICE}");
        }
        crate::out_println!("{SESSION_HELP}");
    }
    crate::out_println!("{SESSION_DIVIDER}");
}

/// Run an interactive or headless autonomous agent session with explicit resume/continue/fork options (`CLI-1`, `CLI-4`).
///
/// # Errors
/// Returns an error if model files or remote configuration fail to load, turn budget is exhausted
/// in headless mode, or agent execution encounters a fatal error.
pub fn run_agent_with_remote_and_resume(
    args: &AgentArgs<'_>,
    resume_opts: &crate::cmd::chat::CliSessionResumeOptions<'_>,
    provider: Option<&str>,
    api_key: Option<&str>,
    remote_url: Option<&str>,
    remote_model: Option<&str>,
) -> Result<()> {
    let (workdir, loaded) = resolve_cli_workdir_and_config(args.workdir, Some(args.model_dir))?;

    if let Some((remote_backend, summary)) = crate::cmd::chat::resolve_remote_backend_from_params(
        args.model_dir,
        provider,
        api_key,
        remote_url,
        remote_model,
        &loaded.config,
    )? {
        if !args.jsonl && !crate::output::is_quiet() {
            remote_backend.on_connection_state_change(|state| {
                use std::io::Write as _;

                use flm_chat::remote_transport::RemoteConnectionState;
                let notice = match state {
                    RemoteConnectionState::Reconnecting {
                        attempt,
                        max_attempts,
                        next_retry_in_ms,
                        ..
                    } => Some(format!(
                        "Remote endpoint unreachable — retrying ({attempt}/{max_attempts}, next attempt in {next_retry_in_ms} ms)..."
                    )),
                    RemoteConnectionState::RateLimited {
                        retry_after_ms,
                        attempt,
                    } => Some(match retry_after_ms {
                        Some(ms) => format!(
                            "Remote endpoint rate-limited — waiting {ms} ms (attempt {attempt})..."
                        ),
                        None => format!("Remote endpoint rate-limited (attempt {attempt})..."),
                    }),
                    RemoteConnectionState::Connected
                    | RemoteConnectionState::Connecting
                    | RemoteConnectionState::QuotaExhausted { .. }
                    | RemoteConnectionState::DegradedMobileLink { .. }
                    | RemoteConnectionState::FellBackToLocal { .. }
                    | RemoteConnectionState::Offline { .. } => None,
                };
                if let Some(msg) = notice
                    && let Err(err) = writeln!(std::io::stderr().lock(), "{msg}")
                {
                    tracing::trace!("failed writing connection state notice to stderr: {err}");
                }
            });
        }
        let remote_arc = Arc::new(remote_backend);
        if args.prompt.is_some() {
            print_agent_session_banner(args, &summary, &workdir, true);
            let report = run_on_cli_tokio_runtime(
                false,
                run_headless_agent_with_backend_and_resume(args, resume_opts, remote_arc, workdir),
            )?;
            tracing::debug!(
                steps = report.outcome.stats.steps,
                tool_calls = report.outcome.stats.tool_calls,
                "Headless remote agent session completed"
            );
            return Ok(());
        }
        print_agent_session_banner(args, &summary, &workdir, false);
        return run_on_cli_tokio_runtime(
            false,
            run_agent_loop(args, resume_opts, remote_arc, workdir),
        );
    }

    if !args.jsonl && !crate::output::is_quiet() {
        use std::io::Write as _;
        if let Err(err) = writeln!(
            std::io::stderr().lock(),
            "Loading local model from '{}'...",
            args.model_dir.display()
        ) {
            tracing::trace!("failed writing loading notice to stderr: {err}");
        }
    }
    let local_backend: Arc<dyn flm_agent::InferenceBackend> =
        if super::strata_cmd::is_strata_pack(args.model_dir) {
            super::strata_cmd::load_strata_backend(args.model_dir, args.backend)?
        } else {
            build_local_agent_backend(args)?
        };
    let label = args.model_dir.display().to_string();
    if args.prompt.is_some() {
        print_agent_session_banner(args, &label, &workdir, true);
        let report = run_on_cli_tokio_runtime(
            true,
            run_headless_agent_with_backend_and_resume(args, resume_opts, local_backend, workdir),
        )?;
        tracing::debug!(
            steps = report.outcome.stats.steps,
            tool_calls = report.outcome.stats.tool_calls,
            "Headless agent session completed"
        );
        return Ok(());
    }

    print_agent_session_banner(args, &label, &workdir, false);
    run_on_cli_tokio_runtime(
        true,
        run_agent_loop(args, resume_opts, local_backend, workdir),
    )
}

/// Combines an optional explicit `flm agent -p <PROMPT>` flag with optional piped `stdin` content.
///
/// - When both `explicit_prompt` and non-empty `piped_stdin` are present, formats `<piped_stdin>...</piped_stdin>`
///   followed by `explicit_prompt` using [`crate::cmd::mcp::runtime::build_piped_stdin_prompt`].
/// - When `explicit_prompt` is absent or blank and `piped_stdin` is non-empty, uses the trimmed `piped_stdin` directly.
/// - Otherwise returns `explicit_prompt` trimmed (if non-empty) or `None`.
#[must_use]
pub fn resolve_agent_prompt_with_piped_stdin(
    explicit_prompt: Option<&str>,
    piped_stdin: Option<&str>,
) -> Option<String> {
    let trimmed_explicit = explicit_prompt.map(str::trim).filter(|s| !s.is_empty());
    let trimmed_stdin = piped_stdin
        .map(|s| s.trim_end_matches(['\r', '\n']))
        .filter(|s| !s.trim().is_empty());
    match (trimmed_explicit, trimmed_stdin) {
        (Some(prompt), Some(stdin_body)) => Some(
            crate::cmd::mcp::runtime::build_piped_stdin_prompt(Some(prompt), stdin_body),
        ),
        (Some(prompt), None) => Some(prompt.to_owned()),
        (None, Some(stdin_body)) => Some(stdin_body.trim().to_owned()),
        (None, None) => None,
    }
}

/// Maximum bytes (`16 MiB`) read from non-TTY piped `stdin` to prevent host OOM on unbounded streams.
pub const MAX_PIPED_STDIN_BYTES: usize = 16 * 1024 * 1024;

#[cfg(unix)]
fn stdin_has_piped_data_ready() -> bool {
    const STDIN_POLL_TIMEOUT_NS: i64 = 100_000_000;
    use rustix::event::{PollFd, PollFlags, Timespec, poll};
    let stdin = std::io::stdin();
    let mut fds = [PollFd::new(&stdin, PollFlags::IN | PollFlags::HUP)];
    let timeout = Timespec {
        tv_sec: 0,
        tv_nsec: STDIN_POLL_TIMEOUT_NS,
    };
    match poll(&mut fds, Some(&timeout)) {
        Ok(ready) => ready > 0,
        Err(err) => {
            tracing::debug!(error = %err, "poll(stdin) failed checking for piped data");
            false
        }
    }
}

#[cfg(windows)]
fn stdin_has_piped_data_ready() -> bool {
    const STDIN_POLL_TIMEOUT_MS: u64 = 100;
    flm_common::host_os::stdin_has_piped_data_ready_windows(STDIN_POLL_TIMEOUT_MS)
}

#[cfg(not(any(unix, windows)))]
const fn stdin_has_piped_data_ready() -> bool {
    false
}

/// Reads up to `max_bytes` from `reader`, strips any leading UTF-8 BOM (`\u{FEFF}`), and safely
/// handles a trailing multi-byte UTF-8 scalar split exactly at the `max_bytes` cap.
///
/// # Errors
/// Returns an `std::io::Error` if reading from `reader` fails.
pub fn read_bounded_utf8<R: std::io::Read>(reader: R, max_bytes: usize) -> std::io::Result<String> {
    let mut bytes = Vec::new();
    let mut bounded = std::io::Read::take(reader, max_bytes as u64);
    std::io::Read::read_to_end(&mut bounded, &mut bytes)?;
    let decoded = match String::from_utf8(bytes) {
        Ok(text) => text,
        Err(utf8_err) => {
            let err = utf8_err.utf8_error();
            let valid_up_to = err.valid_up_to();
            let mut raw = utf8_err.into_bytes();
            if err.error_len().is_none() && raw.len() >= max_bytes {
                tracing::debug!(
                    valid_bytes = valid_up_to,
                    total_bytes = raw.len(),
                    max_bytes,
                    "Trimmed incomplete trailing UTF-8 scalar at bounded stdin cap"
                );
                raw.truncate(valid_up_to);
                String::from_utf8(raw).unwrap_or_else(|unexpected| {
                    String::from_utf8_lossy(&unexpected.into_bytes()).into_owned()
                })
            } else {
                tracing::warn!(
                    valid_up_to,
                    total_bytes = raw.len(),
                    "Piped stdin contained invalid or truncated UTF-8 bytes; decoding lossily"
                );
                String::from_utf8_lossy(&raw).into_owned()
            }
        }
    };
    if let Some(stripped) = decoded.strip_prefix('\u{FEFF}') {
        Ok(stripped.to_owned())
    } else {
        Ok(decoded)
    }
}

/// Returns `true` when `flm agent` should consume non-TTY piped `stdin` before dispatch.
///
/// Interactive REPL mode (`explicit_prompt.is_none()`) MUST keep `stdin` untouched so callers and
/// automated runners (`Stdio::piped()`) can drive line-by-line commands and `exit` cleanly.
#[must_use]
pub const fn should_read_agent_piped_stdin(explicit_prompt_is_some: bool) -> bool {
    explicit_prompt_is_some
}

/// Reads piped `stdin` into a `String` bounded to [`MAX_PIPED_STDIN_BYTES`].
///
/// Returns `None` when `stdin` is a TTY or no data/EOF is ready within the poll window
/// (preventing hangs on idle unclosed pipes such as `adb shell`).
#[must_use]
pub fn read_non_tty_piped_stdin() -> Option<String> {
    let stdin = std::io::stdin();
    if std::io::IsTerminal::is_terminal(&stdin) || !stdin_has_piped_data_ready() {
        return None;
    }
    let read_res = {
        let locked = stdin.lock();
        read_bounded_utf8(locked, MAX_PIPED_STDIN_BYTES)
    };
    match read_res {
        Ok(buf) if buf.trim().is_empty() => None,
        Ok(buf) => Some(buf),
        Err(err) => {
            tracing::debug!(error = %err, "Failed reading non-TTY stdin for `flm agent`");
            None
        }
    }
}

/// Run an interactive or headless autonomous agent session with tool calling and sandboxed execution.
///
/// # Errors
/// Returns an error if model files fail to load, turn budget is exhausted in headless mode,
/// or agent execution encounters a fatal error.
pub fn run_agent(args: &AgentArgs<'_>) -> Result<()> {
    run_agent_with_remote(args, None, None, None, None)
}

#[cfg(test)]
mod stdin_tests {
    use super::resolve_agent_prompt_with_piped_stdin;

    #[test]
    fn resolve_agent_prompt_combines_or_falls_back_to_piped_stdin() {
        let combined = resolve_agent_prompt_with_piped_stdin(
            Some("Summarize this diff"),
            Some("--- a/foo.rs\n+++ b/foo.rs\n"),
        )
        .expect("combined prompt");
        assert!(combined.contains("<piped_stdin>\n--- a/foo.rs\n+++ b/foo.rs\n</piped_stdin>"));
        assert!(combined.ends_with("Summarize this diff"));

        let stdin_only = resolve_agent_prompt_with_piped_stdin(None, Some("Inspect Cargo.toml\n"))
            .expect("stdin-only prompt");
        assert_eq!(stdin_only, "Inspect Cargo.toml");

        let explicit_only = resolve_agent_prompt_with_piped_stdin(Some("Run tests"), Some("   \n"))
            .expect("explicit-only prompt");
        assert_eq!(explicit_only, "Run tests");

        assert_eq!(resolve_agent_prompt_with_piped_stdin(None, None), None);
        assert_eq!(
            resolve_agent_prompt_with_piped_stdin(Some("  "), Some("\n")),
            None
        );
    }

    #[test]
    fn read_bounded_utf8_preserves_multibyte_boundary_and_caps_size() {
        // "hi" (2 bytes) + '🚀' (4 bytes: F0 9F 9A 80) = 6 bytes; cap at 4 splits inside '🚀'.
        let input = "hi🚀tail".as_bytes();
        let truncated = super::read_bounded_utf8(input, 4).expect("bounded read succeeds");
        assert_eq!(truncated, "hi");

        let exact = super::read_bounded_utf8(input, 6).expect("exact emoji cap succeeds");
        assert_eq!(exact, "hi🚀");

        let bad_utf8: &[u8] = &[b'a', 0xff, b'b'];
        let lossy = super::read_bounded_utf8(bad_utf8, 16).expect("lossy fallback succeeds");
        assert_eq!(lossy, "a\u{FFFD}b");

        // Incomplete trailing UTF-8 at real EOF (< max_bytes) emits U+FFFD rather than silent drop.
        let truncated_eof: &[u8] = &[b'h', b'i', 0xF0, 0x9F];
        let eof_lossy =
            super::read_bounded_utf8(truncated_eof, 16).expect("truncated EOF decode succeeds");
        assert_eq!(eof_lossy, "hi\u{FFFD}");

        // Leading UTF-8 BOM (\u{FEFF}) is stripped so slash commands and empty-BOM inputs work cleanly.
        let bom_only = "\u{FEFF}\n".as_bytes();
        let stripped_empty = super::read_bounded_utf8(bom_only, 16).expect("BOM strip succeeds");
        assert_eq!(stripped_empty.trim(), "");

        let bom_slash = "\u{FEFF}/tools".as_bytes();
        let stripped_slash = super::read_bounded_utf8(bom_slash, 16).expect("BOM slash succeeds");
        assert_eq!(stripped_slash, "/tools");

        // Interactive `flm agent` (no -p/--prompt) must not pre-drain stdin.
        assert!(!super::should_read_agent_piped_stdin(false));
        assert!(super::should_read_agent_piped_stdin(true));
    }
}
