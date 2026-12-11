#![forbid(unsafe_code)]
//! Session analytics (`/insights`), catch-up recap (`/recap`), and foreground loops (`/loop`).

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    sync::{PoisonError, RwLock},
};

use flm_agent::{ContentPart, Role};
use serde::{Deserialize, Serialize};

use crate::{
    error::ChatError,
    tree::{ConversationTree, DEFAULT_CONVERSATION_TITLE, MessageNode},
    types::{ConversationId, TurnExecutionStatus, TurnStats, current_timestamp_secs},
};

/// Minimum allowed interval in seconds for `/loop` (`10s`).
pub const MIN_LOOP_INTERVAL_SECS: u64 = 10;
/// Maximum allowed interval in seconds for `/loop` (`24h` = `86,400s`).
pub const MAX_LOOP_INTERVAL_SECS: u64 = 86_400;
/// Maximum concurrently active foreground session loops per [`SessionLoopRegistry`].
pub const MAX_ACTIVE_SESSION_LOOPS: usize = 32;
/// Identifier prefix assigned to session loops (`loop_1`, `loop_2`, ...).
pub const SESSION_LOOP_ID_PREFIX: &str = "loop_";

const TOP_TOOLS_CAP: usize = 15;
const MIN_TOOL_ERRORS: u64 = 2;
const ERR_RATE_PCT: f64 = 25.0;
const HIGH_ERR_COUNT: u64 = 3;
const STREAK_MIN: u64 = 3;
const COMPACT_MIN: u64 = 2;
const RECAP_OBJ_CHARS: usize = 96;
const RECAP_RECENT_CAP: usize = 4;
const SECS_MIN: u64 = 60;
const SECS_HOUR: u64 = 3_600;
const SECS_DAY: u64 = 86_400;
const UNKNOWN_TOOL: &str = "unknown";
const UNMEASURED: &str = "unmeasured";

/// Measured invocation and error statistics for a single tool across analyzed trajectories.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolUsageStat {
    /// Canonical tool name recorded in `ContentPart::ToolCall`.
    pub name: String,
    /// Total observed invocations.
    pub calls: u64,
    /// Total observed invocations whose `ToolResult` had `is_error == true`.
    pub errors: u64,
    /// Error percentage in `[0.0, 100.0]` rounded to one decimal place.
    pub error_rate_pct: f64,
}

/// Classification of measured workflow friction surfaced by `/insights`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrictionKind {
    /// Tool failed repeatedly or exceeded error-rate threshold.
    RepeatedToolFailure,
    /// Same tool was invoked consecutively in a tight retry loop.
    ToolRetryLoop,
    /// Sustained consecutive streak of tool errors in a single conversation.
    LongErrorStreak,
    /// Conversation underwent heavy context compaction or turn eviction.
    HighCompactionSession,
}

/// Concrete workflow friction hotspot backed strictly by measured trajectory records.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrictionHotspot {
    /// Hotspot category.
    pub kind: FrictionKind,
    /// Tool name or conversation identifier exhibiting friction.
    pub subject: String,
    /// Measured count (errors, consecutive retries, streak length, or compactions).
    pub count: u64,
    /// Concise evidence description.
    pub summary: String,
}

impl FrictionHotspot {
    const fn new(kind: FrictionKind, subject: String, count: u64, summary: String) -> Self {
        Self {
            kind,
            subject,
            count,
            summary,
        }
    }
}

/// Pure, zero-fabricated-numbers trajectory analytics report produced by `/insights`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionInsightsReport {
    /// Number of conversations analyzed.
    pub total_conversations: usize,
    /// Total `Role::User` turns observed.
    pub total_user_turns: u64,
    /// Total `Role::Assistant` turns observed.
    pub total_assistant_turns: u64,
    /// Total tool invocations observed.
    pub total_tool_calls: u64,
    /// Total tool results marked `is_error == true`.
    pub failed_tool_calls: u64,
    /// Tools ranked by call volume descending.
    pub top_tools: Vec<ToolUsageStat>,
    /// Measured workflow friction hotspots.
    pub friction_hotspots: Vec<FrictionHotspot>,
    /// Exact cumulative measured tokens (`None` when no token telemetry was recorded).
    pub total_measured_tokens: Option<u64>,
    /// Deterministic workflow recommendations derived from [`Self::friction_hotspots`].
    pub recommendations: Vec<String>,
}

#[derive(Default)]
struct InsightsAcc {
    users: u64,
    assts: u64,
    calls: u64,
    fails: u64,
    tools: BTreeMap<String, (u64, u64)>,
    retries: BTreeMap<String, u64>,
    hotspots: Vec<FrictionHotspot>,
    tok_sum: u64,
    tok_seen: bool,
}

impl SessionInsightsReport {
    /// Analyzes `trees` without fabricating or estimating unmeasured counters.
    #[must_use]
    pub fn analyze(trees: &[ConversationTree]) -> Self {
        let mut acc = InsightsAcc::default();
        for t in trees {
            scan_tree(t, &mut acc);
        }
        let mut tools = Vec::with_capacity(acc.tools.len());
        for (name, (calls, errors)) in acc.tools {
            tools.push(ToolUsageStat {
                name,
                calls,
                errors,
                error_rate_pct: pct_tenths(errors, calls),
            });
        }
        tools.sort_by(|a, b| {
            let ord = b.calls.cmp(&a.calls).then_with(|| b.errors.cmp(&a.errors));
            ord.then_with(|| a.name.cmp(&b.name))
        });
        for st in &tools {
            let rate_bad = st.errors >= MIN_TOOL_ERRORS && st.error_rate_pct >= ERR_RATE_PCT;
            if st.errors >= HIGH_ERR_COUNT || rate_bad {
                let (n, e, c, r) = (&st.name, st.errors, st.calls, st.error_rate_pct);
                let msg = format!("Tool '{n}' failed {e}/{c} ({r:.1}%)");
                acc.hotspots.push(FrictionHotspot::new(
                    FrictionKind::RepeatedToolFailure,
                    n.clone(),
                    e,
                    msg,
                ));
            }
        }
        for (tool, n) in acc.retries {
            if n >= STREAK_MIN {
                let msg = format!("Tool '{tool}' invoked {n} times consecutively");
                acc.hotspots.push(FrictionHotspot::new(
                    FrictionKind::ToolRetryLoop,
                    tool,
                    n,
                    msg,
                ));
            }
        }
        let recommendations = build_recommendations(&acc.hotspots);
        tools.truncate(TOP_TOOLS_CAP);
        Self {
            total_conversations: trees.len(),
            total_user_turns: acc.users,
            total_assistant_turns: acc.assts,
            total_tool_calls: acc.calls,
            failed_tool_calls: acc.fails,
            top_tools: tools,
            friction_hotspots: acc.hotspots,
            total_measured_tokens: acc.tok_seen.then_some(acc.tok_sum),
            recommendations,
        }
    }

    /// Renders this insights report as a clean Markdown summary table.
    #[must_use]
    pub fn format_markdown(&self) -> String {
        let tok = self
            .total_measured_tokens
            .map_or_else(|| UNMEASURED.to_owned(), |t| t.to_string());
        let (nc, nu, na, nt, nf) = (
            self.total_conversations,
            self.total_user_turns,
            self.total_assistant_turns,
            self.total_tool_calls,
            self.failed_tool_calls,
        );
        let mut md = format!(
            "### Session Insights\n\n| Metric | Value |\n| --- | --- |\n\
             | Conversations | {nc} |\n| Turns | {nu} user / {na} assistant |\n\
             | Tool calls (failed) | {nt} ({nf}) |\n| Measured tokens | {tok} |\n"
        );
        if !self.top_tools.is_empty() {
            md.push_str("\n| Tool | Calls | Errors | Rate |\n| --- | --- | --- | --- |\n");
            for t in &self.top_tools {
                let (n, c, e, r) = (&t.name, t.calls, t.errors, t.error_rate_pct);
                if let Err(err) = std::fmt::Write::write_fmt(
                    &mut md,
                    format_args!("| `{n}` | {c} | {e} | {r:.1}% |\n"),
                ) {
                    tracing::trace!(error = %err, "insights markdown fmt");
                }
            }
        }
        for h in &self.friction_hotspots {
            md.push_str("- ");
            md.push_str(&h.summary);
            md.push('\n');
        }
        for rec in &self.recommendations {
            md.push_str("- ");
            md.push_str(rec);
            md.push('\n');
        }
        md
    }

    /// Renders a self-contained HTML5 report with strict HTML escaping and zero external CDNs.
    #[must_use]
    pub fn render_html_report(&self) -> String {
        let raw_tok = self
            .total_measured_tokens
            .map_or_else(|| UNMEASURED.to_owned(), |t| t.to_string());
        let tok = escape_html(&raw_tok);
        let (nc, nu, na, nt, nf) = (
            self.total_conversations,
            self.total_user_turns,
            self.total_assistant_turns,
            self.total_tool_calls,
            self.failed_tool_calls,
        );
        let mut body = String::new();
        for t in &self.top_tools {
            let (n, c, e, r) = (escape_html(&t.name), t.calls, t.errors, t.error_rate_pct);
            if let Err(err) = std::fmt::Write::write_fmt(
                &mut body,
                format_args!(
                    "<tr><td><code>{n}</code></td><td>{c}</td><td>{e}</td><td>{r:.1}%</td></tr>"
                ),
            ) {
                tracing::trace!(error = %err, "insights html row fmt");
            }
        }
        let mut notes = String::new();
        for h in &self.friction_hotspots {
            notes.push_str("<li>");
            notes.push_str(&escape_html(&h.summary));
            notes.push_str("</li>");
        }
        for rec in &self.recommendations {
            notes.push_str("<li>");
            notes.push_str(&escape_html(rec));
            notes.push_str("</li>");
        }
        format!(
            "<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>Session Insights</title>\
             <style>body{{font-family:system-ui,sans-serif;margin:2rem}}table{{border-collapse:collapse;width:100%}}\
             th,td{{padding:.5rem;border-bottom:1px solid #ddd}}</style></head><body><h1>Session Insights</h1>\
             <table><tr><th>Conversations</th><td>{nc}</td></tr><tr><th>Turns</th><td>{nu} / {na}</td></tr>\
             <tr><th>Tool calls (failed)</th><td>{nt} ({nf})</td></tr><tr><th>Measured tokens</th><td>{tok}</td></tr></table>\
             <table><tr><th>Tool</th><th>Calls</th><th>Errors</th><th>Rate</th></tr>{body}</table><ul>{notes}</ul></body></html>"
        )
    }
}

fn scan_tree(tree: &ConversationTree, acc: &mut InsightsAcc) {
    const SUMMARY_NODE_MARKER: &str = "summary";
    const COMPACT_NODE_MARKER: &str = "compact";
    const CONTEXT_SUMMARY_OPEN_TAG: &str = "<context_summary>";
    let nodes = trajectory_nodes(tree);
    let tree_tok = tree.stats.total_tokens;
    if tree_tok > 0 {
        acc.tok_seen = true;
        acc.tok_sum = acc.tok_sum.saturating_add(tree_tok);
    }
    let (mut cmap, mut seen) = (HashMap::new(), BTreeSet::new());
    let (mut prev_t, mut r_run, mut e_run, mut max_e) = (String::new(), 0_u64, 0_u64, 0_u64);
    let (mut conv_asst, mut compactions) = (0_u64, 0_u64);
    for n in &nodes {
        if tree_tok == 0 {
            let parsed_ts = n.message.meta.stats.as_deref().and_then(|raw| {
                match serde_json::from_str::<TurnStats>(raw) {
                    Ok(ts) if ts.prompt_tokens > 0 || ts.tokens_generated > 0 => Some(ts),
                    Ok(_) => None,
                    Err(err) => {
                        tracing::debug!(error = %err, "unparseable TurnStats JSON");
                        None
                    }
                }
            });
            if let Some(ts) = parsed_ts {
                acc.tok_sum += u64::from(ts.prompt_tokens) + u64::from(ts.tokens_generated);
                acc.tok_seen = true;
            } else if let Some(tc) = n.message.meta.token_count
                && tc.get() > 0
            {
                acc.tok_sum += u64::from(tc.get());
                acc.tok_seen = true;
            }
        }
        let id_s = n.id.as_str();
        if id_s.contains(SUMMARY_NODE_MARKER)
            || id_s.contains(COMPACT_NODE_MARKER)
            || n.content_text().contains(CONTEXT_SUMMARY_OPEN_TAG)
        {
            compactions += 1;
        }
        match n.message.role {
            Role::User => acc.users += 1,
            Role::Assistant => {
                acc.assts += 1;
                conv_asst += 1;
            }
            Role::System | Role::Tool => {}
        }
        for part in &n.message.content {
            match part {
                ContentPart::ToolCall { id, name, .. } => {
                    let tn = if name.trim().is_empty() {
                        UNKNOWN_TOOL.to_owned()
                    } else {
                        name.trim().to_owned()
                    };
                    cmap.insert(id.as_str().to_owned(), tn.clone());
                    if seen.insert(id.as_str().to_owned()) {
                        acc.calls += 1;
                        acc.tools.entry(tn.clone()).or_insert((0, 0)).0 += 1;
                    }
                    r_run = if prev_t == tn { r_run + 1 } else { 1 };
                    prev_t.clone_from(&tn);
                    let p = acc.retries.entry(tn).or_insert(0);
                    *p = (*p).max(r_run);
                }
                ContentPart::ToolResult { id, is_error, .. } => {
                    let tn = cmap
                        .get(id.as_str())
                        .map_or_else(|| UNKNOWN_TOOL.to_owned(), Clone::clone);
                    if seen.insert(id.as_str().to_owned()) {
                        acc.calls += 1;
                        acc.tools.entry(tn.clone()).or_insert((0, 0)).0 += 1;
                    }
                    if *is_error {
                        acc.fails += 1;
                        acc.tools.entry(tn).or_insert((0, 0)).1 += 1;
                        e_run += 1;
                        max_e = max_e.max(e_run);
                    } else {
                        e_run = 0;
                    }
                }
                ContentPart::Text(_) | ContentPart::Reasoning(_) => {}
            }
        }
    }
    let t_trim = tree.title.trim();
    let label = if t_trim.is_empty() || t_trim == DEFAULT_CONVERSATION_TITLE {
        tree.conversation_id.as_str().to_owned()
    } else {
        t_trim.to_owned()
    };
    if max_e >= STREAK_MIN {
        let m = format!("Conversation '{label}' hit {max_e} consecutive tool errors");
        acc.hotspots.push(FrictionHotspot::new(
            FrictionKind::LongErrorStreak,
            label.clone(),
            max_e,
            m,
        ));
    }
    let c_score = compactions.max(tree.stats.total_turns.saturating_sub(conv_asst));
    if c_score >= COMPACT_MIN {
        let m = format!("Conversation '{label}' recorded {c_score} compaction/eviction events");
        acc.hotspots.push(FrictionHotspot::new(
            FrictionKind::HighCompactionSession,
            label,
            c_score,
            m,
        ));
    }
}

fn pct_tenths(part: u64, total: u64) -> f64 {
    if total == 0 {
        return 0.0;
    }
    let clamp = |v: u64| {
        u32::try_from(v).unwrap_or_else(|e| {
            tracing::warn!(error = %e, "clamp");
            u32::MAX
        })
    };
    ((f64::from(clamp(part)) * 100.0 / f64::from(clamp(total))) * 10.0).round() / 10.0
}

fn build_recommendations(hotspots: &[FrictionHotspot]) -> Vec<String> {
    let (mut seen, mut out) = (BTreeSet::new(), Vec::new());
    for h in hotspots {
        let s = &h.subject;
        let rec = match h.kind {
            FrictionKind::RepeatedToolFailure => {
                format!("Add a test/hook or `CLAUDE.md` rule for `{s}`.")
            }
            FrictionKind::ToolRetryLoop => {
                format!("Document `{s}` retry preconditions in `CLAUDE.md`.")
            }
            FrictionKind::LongErrorStreak => format!("Use `/plan` or `/verify` early in `{s}`."),
            FrictionKind::HighCompactionSession => {
                format!("Use `/bookmark` or `/side` to split `{s}`.")
            }
        };
        if seen.insert(rec.clone()) {
            out.push(rec);
        }
    }
    out
}

/// Tail execution state observed when summarizing a conversation for `/recap`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecapTailState {
    /// Conversation contains no messages yet.
    Empty,
    /// Last assistant turn completed cleanly.
    Idle,
    /// User prompt is waiting for an assistant reply.
    AwaitingReply,
    /// Assistant turn is actively streaming.
    Streaming,
    /// Last turn was interrupted or stopped by the user.
    Interrupted,
    /// Last turn failed or ended with an unresolved tool error.
    Failed,
}

/// Concise catch-up summary generated by `/recap` for a single [`ConversationTree`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionRecap {
    /// Target conversation identifier.
    pub conversation_id: ConversationId,
    /// Conversation title.
    pub title: String,
    /// Formatted relative age string (e.g. `"15m ago"`, `"2h ago"`).
    pub last_activity_age_label: String,
    /// Most recent user prompt objective snippet, if any.
    pub last_user_objective: Option<String>,
    /// Distinct recent tool names invoked near the tail of the active branch.
    pub recent_tools: Vec<String>,
    /// Distinct recent file paths extracted from tool arguments.
    pub recent_files: Vec<String>,
    /// Tail operational state of the conversation.
    pub tail_state: RecapTailState,
    /// Suggested next action when resuming this conversation.
    pub suggested_next_step: String,
}

#[derive(Debug, Default, Deserialize)]
struct ToolPathProbe {
    path: Option<String>,
    file_path: Option<String>,
    file: Option<String>,
    target_path: Option<String>,
}

impl SessionRecap {
    /// Computes a [`SessionRecap`] relative to the current UTC system clock.
    #[must_use]
    pub fn from_tree(tree: &ConversationTree) -> Self {
        Self::from_tree_at(tree, current_timestamp_secs())
    }

    /// Computes a [`SessionRecap`] relative to an explicit `now_unix_secs` timestamp.
    #[must_use]
    pub fn from_tree_at(tree: &ConversationTree, now_unix_secs: u64) -> Self {
        let nodes = trajectory_nodes(tree);
        let mut latest = tree.updated_at;
        for n in &nodes {
            latest = latest.max(n.message.meta.created_at.unwrap_or(n.created_at));
        }
        let age_label =
            match (latest > 0 && now_unix_secs >= latest).then(|| now_unix_secs - latest) {
                None => "unknown".to_owned(),
                Some(s) if s < MIN_LOOP_INTERVAL_SECS => "just now".to_owned(),
                Some(s) if s < SECS_MIN => format!("{s}s ago"),
                Some(s) if s < SECS_HOUR => format!("{}m ago", s.div_euclid(SECS_MIN)),
                Some(s) if s < SECS_DAY => format!("{}h ago", s.div_euclid(SECS_HOUR)),
                Some(s) => format!("{}d ago", s.div_euclid(SECS_DAY)),
            };
        let last_user_objective = nodes
            .iter()
            .rev()
            .find(|n| n.message.role == Role::User)
            .map(|n| {
                let flat = n
                    .content_text()
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ");
                if flat.chars().count() <= RECAP_OBJ_CHARS {
                    flat
                } else {
                    format!(
                        "{}...",
                        flat.chars().take(RECAP_OBJ_CHARS - 3).collect::<String>()
                    )
                }
            })
            .filter(|s| !s.is_empty());

        let (mut tools, mut files, mut tail_err) = (Vec::new(), Vec::new(), false);
        for n in nodes.iter().rev() {
            for part in n.message.content.iter().rev() {
                match part {
                    ContentPart::ToolCall {
                        name, arguments, ..
                    } => {
                        let tn = if name.trim().is_empty() {
                            UNKNOWN_TOOL.to_owned()
                        } else {
                            name.trim().to_owned()
                        };
                        if tools.len() < RECAP_RECENT_CAP && !tools.contains(&tn) {
                            tools.push(tn);
                        }
                        if files.len() < RECAP_RECENT_CAP {
                            let parsed_fp = match serde_json::from_str::<ToolPathProbe>(arguments) {
                                Ok(p) => p.path.or(p.file_path).or(p.file).or(p.target_path),
                                Err(err) => {
                                    tracing::trace!(error = %err, "tool args did not match path probe");
                                    None
                                }
                            };
                            if let Some(fp) = parsed_fp
                                .map(|s| s.trim().to_owned())
                                .filter(|s| !s.is_empty())
                                && !files.contains(&fp)
                            {
                                files.push(fp);
                            }
                        }
                    }
                    ContentPart::ToolResult { is_error, .. } if tools.is_empty() && *is_error => {
                        tail_err = true;
                    }
                    _ => {}
                }
            }
        }
        tools.reverse();
        files.reverse();
        let tail_state = match nodes.last() {
            None => RecapTailState::Empty,
            Some(l) => match l.execution_status {
                Some(TurnExecutionStatus::Streaming) => RecapTailState::Streaming,
                Some(TurnExecutionStatus::Interrupted | TurnExecutionStatus::StoppedByUser) => {
                    RecapTailState::Interrupted
                }
                Some(TurnExecutionStatus::Failed) => RecapTailState::Failed,
                _ if tail_err => RecapTailState::Failed,
                _ if l.message.role == Role::User => RecapTailState::AwaitingReply,
                _ => RecapTailState::Idle,
            },
        };
        let suggested_next_step = match tail_state {
            RecapTailState::Empty => "Send an initial prompt to start this session.".to_owned(),
            RecapTailState::AwaitingReply => {
                "Run generation to answer the pending prompt.".to_owned()
            }
            RecapTailState::Streaming => {
                "Wait for the active turn to finish or stop it.".to_owned()
            }
            RecapTailState::Interrupted => {
                "Resume the interrupted objective or `/rewind`.".to_owned()
            }
            RecapTailState::Failed => "Inspect the latest error and run `/verify`.".to_owned(),
            RecapTailState::Idle => match files.last() {
                Some(f) => format!("Review `{f}` or send the next follow-up prompt."),
                None => "Continue from the last reply or start a follow-up task.".to_owned(),
            },
        };
        let t_str = tree.title.trim();
        let title = if t_str.is_empty() {
            DEFAULT_CONVERSATION_TITLE.to_owned()
        } else {
            t_str.to_owned()
        };
        Self {
            conversation_id: tree.conversation_id.clone(),
            title,
            last_activity_age_label: age_label,
            last_user_objective,
            recent_tools: tools,
            recent_files: files,
            tail_state,
            suggested_next_step,
        }
    }

    /// Formats a crisp 3-line catch-up summary suitable for terminal and chat display.
    #[must_use]
    pub fn format_recap(&self) -> String {
        let obj = self
            .last_user_objective
            .as_deref()
            .unwrap_or("No user prompts yet");
        let (tl, fl) = (self.recent_tools.join(", "), self.recent_files.join(", "));
        let recent = match (tl.is_empty(), fl.is_empty()) {
            (true, true) => "none".to_owned(),
            (false, true) => format!("tools: {tl}"),
            (true, false) => format!("files: {fl}"),
            (false, false) => format!("tools: {tl} · files: {fl}"),
        };
        let st = match self.tail_state {
            RecapTailState::Empty => "empty",
            RecapTailState::Idle => "idle",
            RecapTailState::AwaitingReply => "awaiting reply",
            RecapTailState::Streaming => "in-progress",
            RecapTailState::Interrupted => "interrupted",
            RecapTailState::Failed => "failed",
        };
        let (t, age, nxt) = (
            &self.title,
            &self.last_activity_age_label,
            &self.suggested_next_step,
        );
        format!(
            "Session: {t} ({age}) · Status: {st}\nObjective: {obj} | Recent: {recent}\nNext: {nxt}"
        )
    }
}

/// Parses a human interval token (`"30s"`, `"5m"`, `"2h"`) into bounded seconds
/// within `[MIN_LOOP_INTERVAL_SECS, MAX_LOOP_INTERVAL_SECS]`.
///
/// # Errors
/// Returns [`ChatError::InvalidArgument`] if `raw` is malformed or outside `[10, 86_400]` seconds.
pub fn parse_loop_interval(raw: &str) -> Result<u64, ChatError> {
    const UNIT_SECONDS: &str = "s";
    const UNIT_MINUTES: &str = "m";
    const UNIT_HOURS: &str = "h";
    let s = raw.trim();
    let idx = s.len().saturating_sub(1);
    let bad = || ChatError::InvalidArgument {
        reason: format!("invalid interval '{s}'"),
    };
    let (num_s, unit_s) = s.get(..idx).zip(s.get(idx..)).ok_or_else(bad)?;
    if num_s.is_empty() || !num_s.bytes().all(|b| b.is_ascii_digit()) {
        return Err(bad());
    }
    let mult = match unit_s.to_ascii_lowercase().as_str() {
        UNIT_SECONDS => 1_u64,
        UNIT_MINUTES => SECS_MIN,
        UNIT_HOURS => SECS_HOUR,
        _ => return Err(bad()),
    };
    let n = num_s.parse::<u64>().map_err(|_e| bad())?;
    let secs = n.checked_mul(mult).ok_or_else(bad)?;
    if !(MIN_LOOP_INTERVAL_SECS..=MAX_LOOP_INTERVAL_SECS).contains(&secs) {
        return Err(bad());
    }
    Ok(secs)
}

/// In-memory specification of an active foreground `/loop` task.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionLoopSpec {
    /// Unique loop identifier (`loop_1`, `loop_2`, ...).
    pub id: String,
    /// Conversation targeted on each tick.
    pub conversation_id: ConversationId,
    /// Cadence in seconds (`[MIN_LOOP_INTERVAL_SECS, MAX_LOOP_INTERVAL_SECS]`).
    pub interval_secs: u64,
    /// Prompt text dispatched on each tick.
    pub prompt: String,
    /// Optional ceiling of iterations before automatic deactivation.
    pub max_iterations: Option<u32>,
    /// Number of ticks triggered so far.
    pub iterations_completed: u32,
    /// Whether this loop remains active for future ticks.
    pub active: bool,
}

#[derive(Debug, Default)]
struct LoopRegistryState {
    next_seq: u64,
    loops: BTreeMap<u64, (u64, SessionLoopSpec)>,
}

/// Pure in-memory foreground `/loop` scheduler (never persists cron jobs to disk).
#[derive(Debug, Default)]
pub struct SessionLoopRegistry {
    inner: RwLock<LoopRegistryState>,
}

impl SessionLoopRegistry {
    /// Creates an empty [`SessionLoopRegistry`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers and starts a new foreground session loop.
    ///
    /// # Errors
    /// Returns [`ChatError::InvalidArgument`] if arguments or active loop limits are violated.
    pub fn start(
        &self,
        conversation_id: ConversationId,
        interval_secs: u64,
        prompt: &str,
        max_iterations: Option<u32>,
        now_unix_secs: u64,
    ) -> Result<SessionLoopSpec, ChatError> {
        let clean = prompt.trim();
        let in_bounds = (MIN_LOOP_INTERVAL_SECS..=MAX_LOOP_INTERVAL_SECS).contains(&interval_secs);
        if !in_bounds || clean.is_empty() || max_iterations == Some(0) {
            return Err(ChatError::InvalidArgument {
                reason: "invalid loop spec".to_owned(),
            });
        }
        let mut g = self.inner.write().unwrap_or_else(PoisonError::into_inner);
        if g.loops.values().filter(|(_, s)| s.active).count() >= MAX_ACTIVE_SESSION_LOOPS {
            return Err(ChatError::InvalidArgument {
                reason: "active loop limit reached".to_owned(),
            });
        }
        g.next_seq += 1;
        let seq = g.next_seq;
        let spec = SessionLoopSpec {
            id: format!("{SESSION_LOOP_ID_PREFIX}{seq}"),
            conversation_id,
            interval_secs,
            prompt: clean.to_owned(),
            max_iterations,
            iterations_completed: 0,
            active: true,
        };
        g.loops.insert(
            seq,
            (now_unix_secs.saturating_add(interval_secs), spec.clone()),
        );
        drop(g);
        Ok(spec)
    }

    /// Lists all currently active session loops in creation order.
    #[must_use]
    pub fn list(&self) -> Vec<SessionLoopSpec> {
        let g = self.inner.read().unwrap_or_else(PoisonError::into_inner);
        g.loops
            .values()
            .filter(|(_, s)| s.active)
            .map(|(_, s)| s.clone())
            .collect()
    }

    /// Cancels and removes a loop by `id`, returning `true` if an active loop was cancelled.
    pub fn cancel(&self, loop_id: &str) -> bool {
        let id = loop_id.trim();
        let mut g = self.inner.write().unwrap_or_else(PoisonError::into_inner);
        let key = g
            .loops
            .iter()
            .find_map(|(&k, (_, s))| (s.id == id && s.active).then_some(k));
        let removed = key.and_then(|k| g.loops.remove(&k)).is_some();
        drop(g);
        removed
    }

    /// Cancels and removes all active loops, returning the number of loops cancelled.
    pub fn cancel_all(&self) -> usize {
        let mut g = self.inner.write().unwrap_or_else(PoisonError::into_inner);
        let count = g.loops.values().filter(|(_, s)| s.active).count();
        g.loops.clear();
        count
    }

    /// Advances all loops due at `now_unix_secs`, retiring any loop that reaches `max_iterations`.
    #[must_use]
    pub fn due_loops(&self, now_unix_secs: u64) -> Vec<SessionLoopSpec> {
        let mut g = self.inner.write().unwrap_or_else(PoisonError::into_inner);
        let (mut due, mut done) = (Vec::new(), Vec::new());
        for (&seq, (next_at, s)) in &mut g.loops {
            if !s.active || *next_at > now_unix_secs {
                continue;
            }
            s.iterations_completed += 1;
            if s.max_iterations
                .is_some_and(|m| s.iterations_completed >= m)
            {
                s.active = false;
                done.push(seq);
            } else {
                *next_at = now_unix_secs.saturating_add(s.interval_secs);
            }
            due.push(s.clone());
        }
        for k in done {
            g.loops.remove(&k);
        }
        due
    }
}

/// Escapes untrusted text for safe interpolation inside HTML elements and attributes.
#[must_use]
pub fn escape_html(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            other => out.push(other),
        }
    }
    out
}

fn trajectory_nodes(tree: &ConversationTree) -> Vec<&MessageNode> {
    let path = tree.path_to_cursor();
    if !path.is_empty() || tree.nodes.is_empty() {
        return path;
    }
    let mut all: Vec<&MessageNode> = tree.nodes.values().collect();
    all.sort_by(|a, b| {
        a.created_at
            .cmp(&b.created_at)
            .then_with(|| a.id.cmp(&b.id))
    });
    all
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::{
        events::ChatEvent,
        types::{FinishReason, PresetId, ToolCallId, ToolName, Usage},
    };

    fn add_step(
        t: &mut ConversationTree,
        id: &str,
        tool: &str,
        args: &str,
        ok: bool,
    ) -> Result<(), ChatError> {
        let cid = ToolCallId::new(id);
        let call = ChatEvent::ToolCall {
            id: cid.clone(),
            name: ToolName::new(tool),
            args_delta: args.to_owned(),
        };
        t.apply_event_to_active_message(&call)?;
        let res = ChatEvent::ToolResult {
            id: cid,
            ok,
            preview: "out".to_owned(),
            duration: Duration::from_millis(5),
        };
        t.apply_event_to_active_message(&res)
    }

    #[test]
    fn insights_recap_and_loop_end_to_end() -> Result<(), ChatError> {
        let mut unmeasured =
            ConversationTree::new(ConversationId::new("c0"), PresetId::assistant());
        unmeasured.append_user_message("Hello".to_owned(), Vec::new())?;
        unmeasured.append_assistant_message("Hi".to_owned())?;
        let r0 = SessionInsightsReport::analyze(&[unmeasured]);
        assert!(r0.total_measured_tokens.is_none() && r0.format_markdown().contains(UNMEASURED));

        let mut t1 = ConversationTree::new(ConversationId::new("c1"), PresetId::assistant());
        t1.title = "<script>alert(\"xss\")</script>".to_owned();
        t1.append_user_message("Fix build".to_owned(), Vec::new())?;
        let aid = t1.append_assistant_placeholder(None)?;
        for idx in ["k1", "k2", "k3"] {
            add_step(
                &mut t1,
                idx,
                "shell_exec",
                "{\"file_path\":\"src/auth.rs\"}",
                false,
            )?;
        }
        add_step(
            &mut t1,
            "k4",
            "read_file",
            "{\"path\":\"Cargo.toml\"}",
            true,
        )?;
        let usage = Usage {
            prompt_tokens: 120,
            completion_tokens: 80,
            total_tokens: 200,
        };
        let stats = TurnStats {
            prompt_tokens: 120,
            tokens_generated: 80,
            tool_call_count: 4,
            ..TurnStats::default()
        };
        t1.apply_event_to_active_message(&ChatEvent::Done {
            reason: FinishReason::Stop,
            usage,
            stats,
        })?;
        t1.updated_at = 1_700_000_000;
        for node in t1.nodes.values_mut() {
            node.created_at = 1_700_000_000;
            node.message.meta.created_at = Some(1_700_000_000);
        }
        if let Some(node) = t1.nodes.get_mut(&aid) {
            node.execution_status = Some(TurnExecutionStatus::Interrupted);
        }

        let mut t2 = ConversationTree::new(ConversationId::new("c2"), PresetId::assistant());
        t2.stats.total_turns = 5;
        t2.stats.total_tokens = 350;
        t2.append_user_message("Status".to_owned(), Vec::new())?;
        t2.append_assistant_message("Green".to_owned())?;

        let rep = SessionInsightsReport::analyze(&[t1.clone(), t2]);
        assert_eq!(
            (
                rep.total_conversations,
                rep.total_user_turns,
                rep.total_assistant_turns
            ),
            (2, 2, 2)
        );
        assert_eq!(
            (
                rep.total_tool_calls,
                rep.failed_tool_calls,
                rep.total_measured_tokens
            ),
            (4, 3, Some(550))
        );
        let top = &rep.top_tools[0];
        assert_eq!(
            (top.name.as_str(), top.calls, top.errors),
            ("shell_exec", 3, 3)
        );
        assert!(
            (top.error_rate_pct - 100.0).abs() < f64::EPSILON && !rep.recommendations.is_empty()
        );
        for k in [
            FrictionKind::RepeatedToolFailure,
            FrictionKind::ToolRetryLoop,
            FrictionKind::LongErrorStreak,
            FrictionKind::HighCompactionSession,
        ] {
            assert!(rep.friction_hotspots.iter().any(|h| h.kind == k));
        }
        let html = rep.render_html_report();
        assert!(!html.contains("<script>") && !html.contains("https://"));
        assert!(html.contains("&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;"));

        let empty = ConversationTree::new(ConversationId::new("ce"), PresetId::assistant());
        let re = SessionRecap::from_tree_at(&empty, 1_700_000_000);
        assert_eq!(
            (re.tail_state, re.format_recap().lines().count()),
            (RecapTailState::Empty, 3)
        );
        let rec = SessionRecap::from_tree_at(&t1, 1_700_007_200);
        assert_eq!(
            (rec.tail_state, rec.last_activity_age_label.as_str()),
            (RecapTailState::Interrupted, "2h ago")
        );
        assert!(
            rec.recent_files.contains(&"src/auth.rs".to_owned())
                && rec.format_recap().lines().count() == 3
        );

        assert_eq!(
            (
                parse_loop_interval("30s")?,
                parse_loop_interval("5m")?,
                parse_loop_interval("2h")?
            ),
            (30, 300, 7_200)
        );
        for bad in ["", "0s", "9s", "25h", "86401s", "10d", "abc", "-5m"] {
            assert!(parse_loop_interval(bad).is_err());
        }
        let reg = SessionLoopRegistry::new();
        let conv = ConversationId::new("c_loop");
        let l1 = reg.start(conv.clone(), 30, "check", Some(2), 1_000)?;
        let l2 = reg.start(conv, 60, "poll", None, 1_000)?;
        assert_eq!(reg.due_loops(1_029).len(), 0);
        let d1 = reg.due_loops(1_030);
        assert_eq!(
            (d1.len(), d1[0].iterations_completed, d1[0].active),
            (1, 1, true)
        );
        let d2 = reg.due_loops(1_060);
        assert!(
            d2.iter()
                .any(|s| s.id == l1.id && s.iterations_completed == 2 && !s.active)
        );
        assert!(reg.cancel(&l2.id) && !reg.cancel(&l2.id) && reg.list().is_empty());
        reg.start(ConversationId::new("ca"), 15, "ping", None, 2_000)?;
        assert_eq!(reg.cancel_all(), 1);
        Ok(())
    }
}
