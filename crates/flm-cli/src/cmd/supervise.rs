//! Supervise command for inspecting, steering, and managing agent runs and subagent trees (`docs/design/application_surface.md` §17).

use std::sync::Arc;

use flm_agent::{ContentPart, Role};
use flm_chat::{
    ChatApp, ChatConfig, HeadlessNoopBackend,
    run::RunId,
    types::{ConversationId, Page},
};
use flm_common::Result;

use crate::cmd::chat::resolve_store_dir;

const SECONDS_PER_MINUTE: u64 = 60;
const SECONDS_PER_HOUR: u64 = 3600;
const HOURS_PER_DAY: u64 = 24;
const DEFAULT_GRANTED_TOKENS: usize = 2048;
const MAX_PREVIEW_SNIPPET_LEN: usize = 120;
const TRUNCATED_PREFIX_LEN: usize = 117;

const STATUS_STEERED: &str = "steered";
const STATUS_CANCELLED: &str = "cancelled";
const STATUS_GRANTED: &str = "granted";
const ROLE_USER: &str = "user";
const ROLE_ASSISTANT: &str = "assistant";
const ROLE_TOOL: &str = "tool";
const ROLE_SYSTEM: &str = "system";

#[derive(Debug, serde::Serialize)]
struct SuperviseRunSummaryJson<'a> {
    id: &'a str,
    preset: &'a str,
    message_count: usize,
    updated_at: u64,
}

#[derive(Debug, serde::Serialize)]
struct SuperviseRunsListJson<'a> {
    count: usize,
    runs: Vec<SuperviseRunSummaryJson<'a>>,
}

#[derive(Debug, serde::Serialize)]
struct SuperviseTurnMessageJson {
    turn: usize,
    role: &'static str,
    content: String,
}

#[derive(Debug, serde::Serialize)]
struct SuperviseAttachReportJson<'a> {
    run_id: &'a str,
    message_count: usize,
    messages: Vec<SuperviseTurnMessageJson>,
}

#[derive(Debug, serde::Serialize)]
struct SuperviseSteerReportJson<'a> {
    run_id: &'a str,
    status: &'static str,
    note: &'a str,
}

#[derive(Debug, serde::Serialize)]
struct SuperviseCancelReportJson<'a> {
    run_id: &'a str,
    status: &'static str,
}

#[derive(Debug, serde::Serialize)]
struct SuperviseGrantReportJson<'a> {
    run_id: &'a str,
    status: &'static str,
    granted_tokens: usize,
}

/// Subcommands for `flm supervise` (`L76.D.4`).
#[derive(clap::Subcommand, Debug, Clone)]
pub enum SuperviseSubcommand {
    /// List active and historical agent runs and subagent hierarchies.
    List,
    /// Attach to an ongoing agent run to inspect its latest turns.
    Attach {
        /// Run identifier to attach to.
        run_id: String,
    },
    /// Steer an ongoing agent run with a guidance note.
    Steer {
        /// Run identifier to steer.
        run_id: String,
        /// Guidance instruction note.
        note: String,
    },
    /// Cancel an ongoing agent run.
    Cancel {
        /// Run identifier to cancel.
        run_id: String,
    },
    /// Grant token budget to an agent run.
    Grant {
        /// Run identifier to grant budget to.
        run_id: String,
        /// Additional tokens to grant.
        #[arg(long)]
        tokens: Option<usize>,
    },
}

/// Dispatches `flm supervise` subcommands (`L76.D.4`).
///
/// # Errors
/// Returns an error if the underlying supervisor operation fails.
pub fn run_supervise(cmd: SuperviseSubcommand) -> Result<()> {
    match cmd {
        SuperviseSubcommand::List => run_list(),
        SuperviseSubcommand::Attach { run_id } => run_attach(&run_id),
        SuperviseSubcommand::Steer { run_id, note } => run_steer(&run_id, &note),
        SuperviseSubcommand::Cancel { run_id } => run_cancel(&run_id),
        SuperviseSubcommand::Grant { run_id, tokens } => run_grant(&run_id, tokens),
    }
}

fn open_supervise_app() -> Result<(ChatApp, Option<tempfile::TempDir>, tokio::runtime::Runtime)> {
    let (store_dir, guard) = resolve_store_dir(false);
    let mut cfg = ChatConfig::new(store_dir);
    cfg.auto_title = false;
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| flm_common::Error::Config(format!("failed to initialize runtime: {e}")))?;
    let app = rt
        .block_on(ChatApp::open(cfg, Arc::new(HeadlessNoopBackend::new())))
        .map_err(|e| flm_common::Error::Config(format!("failed to open ChatApp: {e}")))?;
    Ok((app, guard, rt))
}

/// List active and historical agent runs and subagent hierarchies.
///
/// # Errors
/// Returns an error if querying the conversation store fails.
pub fn run_list() -> Result<()> {
    let (app, guard, rt) = open_supervise_app()?;
    let summaries = rt
        .block_on(app.conversations(Page::default()))
        .map_err(|e| flm_common::Error::Config(format!("failed to load runs index: {e}")))?;
    drop(guard);

    if crate::output::is_json() {
        let runs: Vec<SuperviseRunSummaryJson<'_>> = summaries
            .iter()
            .map(|s| SuperviseRunSummaryJson {
                id: s.id.as_str(),
                preset: s.preset.as_str(),
                message_count: s.message_count,
                updated_at: s.updated_at,
            })
            .collect();
        crate::out_json!(&SuperviseRunsListJson {
            count: runs.len(),
            runs,
        });
        return Ok(());
    }

    if summaries.is_empty() {
        crate::out_println!("No recorded agent runs found");
        return Ok(());
    }

    crate::out_println!("\x1b[1mActive and Historical Agent Runs:\x1b[0m");
    crate::out_println!(
        "{:<38} {:<18} {:<10} {:<24}",
        "RUN ID",
        "PRESET / MODEL",
        "MESSAGES",
        "UPDATED"
    );
    crate::out_println!("{:-<94}", "");

    for summary in summaries {
        let updated_time = format_timestamp(summary.updated_at);
        crate::out_println!(
            "{:<38} {:<18} {:<10} {:<24}",
            summary.id.as_str(),
            summary.preset.as_str(),
            summary.message_count,
            updated_time,
        );
    }
    Ok(())
}

/// Attach to an ongoing agent run to inspect its latest turns.
///
/// # Errors
/// Returns an error if attaching to or reading the run fails.
pub fn run_attach(run_id: &str) -> Result<()> {
    let (app, guard, rt) = open_supervise_app()?;
    let conv_id = ConversationId::new(run_id);
    let conv = rt
        .block_on(app.get_conversation(&conv_id))
        .map_err(|e| flm_common::Error::Config(format!("failed to load run '{run_id}': {e}")))?;
    drop(guard);

    let messages = conv.active_messages();
    if crate::output::is_json() {
        let json_messages: Vec<SuperviseTurnMessageJson> = messages
            .iter()
            .enumerate()
            .map(|(idx, msg)| {
                let role_name = match msg.role {
                    Role::User => ROLE_USER,
                    Role::Assistant => ROLE_ASSISTANT,
                    Role::Tool => ROLE_TOOL,
                    Role::System => ROLE_SYSTEM,
                };
                SuperviseTurnMessageJson {
                    turn: idx + 1,
                    role: role_name,
                    content: format_message_snippet(msg),
                }
            })
            .collect();
        crate::out_json!(&SuperviseAttachReportJson {
            run_id,
            message_count: json_messages.len(),
            messages: json_messages,
        });
        return Ok(());
    }

    crate::out_println!(
        "\x1b[1m=== Attached to Agent Run: {} ({} messages) ===\x1b[0m",
        run_id,
        messages.len()
    );

    for (idx, msg) in messages.iter().enumerate() {
        let role_str = match msg.role {
            Role::User => "\x1b[34;1mUser\x1b[0m",
            Role::Assistant => "\x1b[32;1mAssistant\x1b[0m",
            Role::Tool => "\x1b[33;1mTool\x1b[0m",
            Role::System => "\x1b[35;1mSystem\x1b[0m",
        };
        let snippet = format_message_snippet(msg);
        let truncated = if snippet.len() > MAX_PREVIEW_SNIPPET_LEN {
            let safe_end = snippet.floor_char_boundary(TRUNCATED_PREFIX_LEN);
            format!("{}...", &snippet[..safe_end])
        } else {
            snippet
        };
        crate::out_println!("Turn #{:<3} {}: {}", idx + 1, role_str, truncated);
    }
    Ok(())
}

fn format_message_snippet(msg: &flm_agent::Message) -> String {
    let mut snippet = String::new();
    for part in &msg.content {
        match part {
            ContentPart::Text(t) => {
                snippet.push_str(t.as_str());
            }
            ContentPart::Reasoning(r) => {
                use std::fmt::Write as _;
                if let Err(err) = write!(snippet, "[Reasoning: {} chars]", r.len()) {
                    tracing::debug!(error = %err, "Failed to write reasoning snippet");
                }
            }
            ContentPart::ToolCall {
                name, arguments, ..
            } => {
                use std::fmt::Write as _;
                if let Err(err) = write!(snippet, "[ToolCall: {name}({arguments})]") {
                    tracing::debug!(error = %err, "Failed to write tool call snippet");
                }
            }
            ContentPart::ToolResult {
                output, is_error, ..
            } => {
                use std::fmt::Write as _;
                if let Err(err) = write!(
                    snippet,
                    "[ToolResult(error={is_error}): {} chars]",
                    output.len()
                ) {
                    tracing::debug!(error = %err, "Failed to write tool result snippet");
                }
            }
        }
    }
    if snippet.is_empty() {
        "[No text content]".clone_into(&mut snippet);
    }
    snippet
}

/// Steer an ongoing agent run with a guidance note (`L76.D.4`).
///
/// # Errors
/// Returns an error if steering the run fails.
pub fn run_steer(run_id: &str, note: &str) -> Result<()> {
    let (app, guard, rt) = open_supervise_app()?;
    let r_id = RunId::new(run_id);
    rt.block_on(app.steer_run(&r_id, note))
        .map_err(|e| flm_common::Error::Config(format!("failed to steer run '{run_id}': {e}")))?;
    drop(guard);

    if crate::output::is_json() {
        crate::out_json!(&SuperviseSteerReportJson {
            run_id,
            status: STATUS_STEERED,
            note,
        });
    } else {
        crate::out_println!("\x1b[32;1m✓ Steering guidance injected into run:\x1b[0m {run_id}");
        crate::out_println!("  Guidance Note: {note}");
    }
    Ok(())
}

/// Cancel an ongoing agent run (`L76.D.4`).
///
/// # Errors
/// Returns an error if cancelling the run fails.
pub fn run_cancel(run_id: &str) -> Result<()> {
    let (app, guard, rt) = open_supervise_app()?;
    let r_id = RunId::new(run_id);
    rt.block_on(app.stop_run(&r_id))
        .map_err(|e| flm_common::Error::Config(format!("failed to cancel run '{run_id}': {e}")))?;
    drop(guard);

    if crate::output::is_json() {
        crate::out_json!(&SuperviseCancelReportJson {
            run_id,
            status: STATUS_CANCELLED,
        });
    } else {
        crate::out_println!("\x1b[33;1m✓ Agent run marked as cancelled:\x1b[0m {run_id}");
    }
    Ok(())
}

/// Grant token budget to an agent run (`L76.D.4`).
///
/// # Errors
/// Returns an error if granting tokens fails.
pub fn run_grant(run_id: &str, tokens: Option<usize>) -> Result<()> {
    let granted = tokens.unwrap_or(DEFAULT_GRANTED_TOKENS);
    let (app, guard, rt) = open_supervise_app()?;
    let r_id = RunId::new(run_id);
    rt.block_on(app.grant_run_budget(&r_id, granted))
        .map_err(|e| {
            flm_common::Error::Config(format!("failed to grant budget to run '{run_id}': {e}"))
        })?;
    drop(guard);

    if crate::output::is_json() {
        crate::out_json!(&SuperviseGrantReportJson {
            run_id,
            status: STATUS_GRANTED,
            granted_tokens: granted,
        });
    } else {
        crate::out_println!(
            "\x1b[32;1m✓ Granted {granted} additional tokens to agent run:\x1b[0m {run_id}"
        );
    }
    Ok(())
}

fn format_timestamp(ts: u64) -> String {
    const SECONDS_PER_DAY: u64 = SECONDS_PER_HOUR * HOURS_PER_DAY;
    const CIVIL_EPOCH_OFFSET_DAYS: u64 = 719_468;
    const DAYS_PER_ERA: u64 = 146_097;
    const DAYS_PER_4_YEARS: u64 = 1460;
    const DAYS_PER_100_YEARS: u64 = 36_524;
    const DAYS_PER_400_YEARS_MINUS_1: u64 = 146_096;
    const YEARS_PER_ERA: u64 = 400;
    const DAYS_PER_YEAR: u64 = 365;
    const LEAP_CYCLE_4_YEARS: u64 = 4;
    const LEAP_CYCLE_100_YEARS: u64 = 100;
    const MARCH_MONTH_SCALE: u64 = 5;
    const MARCH_MONTH_OFFSET: u64 = 2;
    const MARCH_DAYS_CYCLE: u64 = 153;
    const MARCH_SPLIT_MONTH: u64 = 10;
    const MARCH_EARLY_OFFSET: u64 = 3;
    const MARCH_LATE_OFFSET: u64 = 9;
    const FEB_MONTH_INDEX: u64 = 2;
    if ts == 0 {
        return "Unknown".to_owned();
    }
    let days = ts.div_euclid(SECONDS_PER_DAY) + CIVIL_EPOCH_OFFSET_DAYS;
    let era = days.div_euclid(DAYS_PER_ERA);
    let doe = days - era * DAYS_PER_ERA;
    let yoe = (doe - doe.div_euclid(DAYS_PER_4_YEARS) + doe.div_euclid(DAYS_PER_100_YEARS)
        - doe.div_euclid(DAYS_PER_400_YEARS_MINUS_1))
    .div_euclid(DAYS_PER_YEAR);
    let y = yoe + era * YEARS_PER_ERA;
    let doy = doe
        - (DAYS_PER_YEAR * yoe + yoe.div_euclid(LEAP_CYCLE_4_YEARS)
            - yoe.div_euclid(LEAP_CYCLE_100_YEARS));
    let mp = (MARCH_MONTH_SCALE * doy + MARCH_MONTH_OFFSET).div_euclid(MARCH_DAYS_CYCLE);
    let day = doy - (MARCH_DAYS_CYCLE * mp + MARCH_MONTH_OFFSET).div_euclid(MARCH_MONTH_SCALE) + 1;
    let month = if mp < MARCH_SPLIT_MONTH {
        mp + MARCH_EARLY_OFFSET
    } else {
        mp - MARCH_LATE_OFFSET
    };
    let year = if month <= FEB_MONTH_INDEX { y + 1 } else { y };
    let hours = ts.div_euclid(SECONDS_PER_HOUR) % HOURS_PER_DAY;
    let mins = ts.div_euclid(SECONDS_PER_MINUTE) % SECONDS_PER_MINUTE;
    let secs_rem = ts % SECONDS_PER_MINUTE;
    format!("{year:04}-{month:02}-{day:02} {hours:02}:{mins:02}:{secs_rem:02} UTC")
}
