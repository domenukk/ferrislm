#![forbid(unsafe_code)]
//! `flm export [--sanitize]` and `flm stats [--days N]` CLI commands (`L131.D.1`).

use std::{
    collections::BTreeMap,
    fmt::Write as _,
    path::{Path, PathBuf},
};

use clap::Args;
use flm_agent::{ContentPart, Role};
use flm_chat::{
    ConversationId, ConversationStore, ConversationTree, FileConversationStore,
    RedbTrajectoryStore, current_timestamp_secs, filter_tree_by_window,
};
use flm_common::{Error, Result};
use serde::{Deserialize, Serialize};

use super::state_cmd::resolve_shared_store_dir;

const SECS_PER_DAY: u64 = 86_400;
const PLACEHOLDER_WORKSPACE: &str = "<WORKSPACE>";
const PLACEHOLDER_HOME: &str = "<HOME>";

/// CLI arguments for `flm export` (`L131.D.1`).
#[derive(Args, Debug, Clone, Default)]
pub struct ExportCliArgs {
    /// Optional conversation ID to export (defaults to all conversations in the store).
    #[arg(long)]
    pub conversation_id: Option<String>,
    /// Export format (`markdown` or `json`).
    #[arg(long, default_value = "markdown")]
    pub format: String,
    /// Redact API keys/tokens and normalize workspace/home filesystem paths (`--sanitize`).
    #[arg(long)]
    pub sanitize: bool,
    /// Optional output file path (writes to stdout when omitted).
    #[arg(short = 'o', long)]
    pub output: Option<PathBuf>,
    /// Optional explicit store directory override (populated from global `--store-dir`).
    #[arg(skip)]
    pub store_dir: Option<PathBuf>,
}

/// CLI arguments for `flm stats` (`L131.D.1`).
#[derive(Args, Debug, Clone, Default)]
pub struct StatsCliArgs {
    /// Rolling time window in days (e.g. `--days 7`; omit for all history).
    #[arg(long)]
    pub days: Option<u32>,
    /// Optional explicit store directory override (populated from global `--store-dir`).
    #[arg(skip)]
    pub store_dir: Option<PathBuf>,
    /// Emit structured JSON usage report.
    #[arg(long)]
    pub json: bool,
}

/// Aggregated token, model, and tool-call usage statistics across workspace conversations (`L131.D.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceUsageStats {
    /// Optional rolling window in days applied to the query.
    pub days_window: Option<u32>,
    /// Total number of conversations included in the window.
    pub conversations_count: usize,
    /// Total number of messages across included conversations.
    pub messages_count: usize,
    /// Total prompt/input tokens consumed.
    pub prompt_tokens: u64,
    /// Total completion/output tokens generated.
    pub completion_tokens: u64,
    /// Total combined tokens (`prompt_tokens + completion_tokens`).
    pub total_tokens: u64,
    /// Total number of tool call invocations.
    pub tool_calls_count: u64,
    /// Tool call counts broken down by tool name.
    pub tool_calls_by_name: BTreeMap<String, usize>,
    /// Message counts broken down by model identifier.
    pub models_used: BTreeMap<String, usize>,
}

fn redact_token_with_prefix(input: &str, prefix: &str, replacement: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(idx) = rest.find(prefix) {
        out.push_str(&rest[..idx]);
        let after_prefix = &rest[idx + prefix.len()..];
        if after_prefix.starts_with("[REDACTED]")
            || after_prefix.starts_with("proj-[REDACTED]")
            || after_prefix.starts_with("ant-[REDACTED]")
        {
            out.push_str(prefix);
            rest = after_prefix;
            continue;
        }
        let token_len = after_prefix
            .chars()
            .take_while(|c| {
                c.is_ascii_alphanumeric()
                    || matches!(*c, '_' | '-' | '.' | '/' | '+' | '=' | ':' | '~')
            })
            .map(char::len_utf8)
            .sum::<usize>();
        if token_len >= 4 {
            out.push_str(replacement);
            rest = &after_prefix[token_len..];
        } else {
            out.push_str(prefix);
            rest = after_prefix;
        }
    }
    out.push_str(rest);
    out
}

/// Redacts secret tokens (`sk-...`, `ghp_...`, `github_pat_...`, `AIza...`, `Bearer ...`)
/// and normalizes workspace and home directory paths to `<WORKSPACE>` and `<HOME>` (`L131.D.1`).
#[must_use]
pub fn sanitize_exported_trajectory_text(raw: &str, workdir: Option<&Path>) -> String {
    let mut text = raw.to_owned();
    if let Some(wd) = workdir {
        let wd_native = wd.to_string_lossy();
        if !wd_native.is_empty() && wd_native != "." && wd_native != "/" {
            text = text.replace(wd_native.as_ref(), PLACEHOLDER_WORKSPACE);
            let wd_slash = wd_native.replace('\\', "/");
            text = text.replace(&wd_slash, PLACEHOLDER_WORKSPACE);
        }
    }
    for env_key in ["HOME", "USERPROFILE"] {
        match std::env::var(env_key) {
            Ok(home_val) if !home_val.trim().is_empty() => {
                let trimmed = home_val.trim();
                text = text.replace(trimmed, PLACEHOLDER_HOME);
                let home_slash = trimmed.replace('\\', "/");
                text = text.replace(&home_slash, PLACEHOLDER_HOME);
            }
            Ok(_) => {}
            Err(err) => {
                tracing::trace!(error = %err, env_key, "Home env var not set during sanitize");
            }
        }
    }
    for (prefix, replacement) in [
        ("sk-ant-", "sk-ant-[REDACTED]"),
        ("sk-proj-", "sk-proj-[REDACTED]"),
        ("sk-", "sk-[REDACTED]"),
        ("ghp_", "ghp_[REDACTED]"),
        ("github_pat_", "github_pat_[REDACTED]"),
        ("AIza", "AIza[REDACTED]"),
        ("xoxb-", "xoxb-[REDACTED]"),
        ("Bearer ", "Bearer [REDACTED]"),
    ] {
        text = redact_token_with_prefix(&text, prefix, replacement);
    }
    text
}

async fn load_store_conversations(
    store_dir: &Path,
    days: Option<u32>,
) -> Result<Vec<ConversationTree>> {
    if !store_dir.exists() {
        return Ok(Vec::new());
    }
    let now_secs = current_timestamp_secs();
    let cutoff_secs =
        days.map(|d| now_secs.saturating_sub(u64::from(d).saturating_mul(SECS_PER_DAY)));
    let mut by_id: BTreeMap<String, ConversationTree> = BTreeMap::new();

    match RedbTrajectoryStore::open(store_dir).await {
        Ok(redb_store) => match redb_store.load_index().await {
            Ok(summaries) => {
                for summary in summaries {
                    match redb_store.load_conversation(&summary.id).await {
                        Ok(tree) => {
                            let filtered = match cutoff_secs {
                                Some(cutoff) => filter_tree_by_window(&tree, cutoff),
                                None => Some(tree),
                            };
                            if let Some(t) = filtered {
                                by_id.insert(t.conversation_id.to_string(), t);
                            }
                        }
                        Err(err) => {
                            tracing::debug!(error = %err, id = %summary.id, "Skipping unreadable redb conversation");
                        }
                    }
                }
            }
            Err(err) => {
                tracing::debug!(error = %err, "RedbTrajectoryStore::load_index failed");
            }
        },
        Err(err) => {
            tracing::debug!(error = %err, "RedbTrajectoryStore::open skipped");
        }
    }

    let file_store = FileConversationStore::new(store_dir.to_path_buf());
    match file_store.load_index().await {
        Ok(summaries) => {
            for summary in summaries {
                if by_id.contains_key(summary.id.as_str()) {
                    continue;
                }
                match file_store.load_conversation(&summary.id).await {
                    Ok(tree) => {
                        let filtered = match cutoff_secs {
                            Some(cutoff) => filter_tree_by_window(&tree, cutoff),
                            None => Some(tree),
                        };
                        if let Some(t) = filtered {
                            by_id.insert(t.conversation_id.to_string(), t);
                        }
                    }
                    Err(err) => {
                        tracing::debug!(error = %err, id = %summary.id, "Skipping unreadable file conversation");
                    }
                }
            }
        }
        Err(err) => {
            tracing::debug!(error = %err, "FileConversationStore::load_index skipped");
        }
    }

    Ok(by_id.into_values().collect())
}

fn format_trees_as_markdown(trees: &[ConversationTree]) -> Result<String> {
    let mut out = String::with_capacity(2048);
    writeln!(out, "# ferrisLM Exported Trajectories ({})", trees.len())
        .map_err(|e| Error::Config(e.to_string()))?;
    for tree in trees {
        writeln!(
            out,
            "\n## Conversation `{}` — {}\n- Preset: `{}`\n- Messages: {}",
            tree.conversation_id,
            tree.title,
            tree.preset,
            tree.nodes.len()
        )
        .map_err(|e| Error::Config(e.to_string()))?;
        for msg in tree.active_messages() {
            let role_label = match msg.role {
                Role::System => "System",
                Role::User => "User",
                Role::Assistant => "Assistant",
                Role::Tool => "Tool",
            };
            writeln!(out, "\n### {role_label} (`{}`)", msg.id)
                .map_err(|e| Error::Config(e.to_string()))?;
            for part in &msg.content {
                match part {
                    ContentPart::Text(t) => {
                        writeln!(out, "{t}").map_err(|e| Error::Config(e.to_string()))?;
                    }
                    ContentPart::Reasoning(th) => {
                        writeln!(out, "<thinking>\n{th}\n</thinking>")
                            .map_err(|e| Error::Config(e.to_string()))?;
                    }
                    ContentPart::ToolCall {
                        id,
                        name,
                        arguments,
                    } => {
                        writeln!(out, "- ToolCall `{name}` (`{id}`): `{arguments}`")
                            .map_err(|e| Error::Config(e.to_string()))?;
                    }
                    ContentPart::ToolResult {
                        id,
                        output,
                        is_error,
                    } => {
                        writeln!(out, "- ToolResult (`{id}`, error={is_error}): `{output}`")
                            .map_err(|e| Error::Config(e.to_string()))?;
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Executes `flm export` and returns the rendered Markdown or JSON trajectory (`L131.D.1`).
///
/// # Errors
/// Returns an error if reading the store or writing the output file fails.
pub async fn execute_export_command(
    args: &ExportCliArgs,
    workdir: Option<&Path>,
) -> Result<String> {
    let store_dir = resolve_shared_store_dir(args.store_dir.as_deref());
    let mut trees = load_store_conversations(&store_dir, None).await?;
    if let Some(ref target_id) = args.conversation_id {
        let target_cid = ConversationId::new(target_id.as_str());
        trees.retain(|t| {
            t.conversation_id == target_cid
                || t.conversation_id.as_str().starts_with(target_id.as_str())
        });
    }
    let raw_rendered = if args.format.eq_ignore_ascii_case("json") {
        serde_json::to_string_pretty(&trees).map_err(Error::Json)?
    } else {
        format_trees_as_markdown(&trees)?
    };
    let final_output = if args.sanitize {
        sanitize_exported_trajectory_text(&raw_rendered, workdir)
    } else {
        raw_rendered
    };
    if let Some(ref out_path) = args.output {
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(Error::Io)?;
        }
        std::fs::write(out_path, &final_output).map_err(Error::Io)?;
    }
    Ok(final_output)
}

/// Computes aggregated [`WorkspaceUsageStats`] across all conversations in `store_dir` (`L131.D.1`).
///
/// # Errors
/// Returns an error if reading the store fails.
pub async fn compute_workspace_usage_stats(
    store_dir: &Path,
    days: Option<u32>,
) -> Result<WorkspaceUsageStats> {
    let trees = load_store_conversations(store_dir, days).await?;
    let mut stats = WorkspaceUsageStats {
        days_window: days,
        conversations_count: trees.len(),
        messages_count: 0,
        prompt_tokens: 0,
        completion_tokens: 0,
        total_tokens: 0,
        tool_calls_count: 0,
        tool_calls_by_name: BTreeMap::new(),
        models_used: BTreeMap::new(),
    };

    for tree in &trees {
        stats.messages_count = stats.messages_count.saturating_add(tree.nodes.len());
        let mut tree_prompt_from_nodes = 0u64;
        let mut tree_completion_from_nodes = 0u64;
        let mut tree_tools_from_nodes = 0u64;

        for node in tree.nodes.values() {
            let model_id = node
                .model_binding
                .as_ref()
                .map(|b| b.model_id.as_str())
                .or(node.message.meta.model.as_deref())
                .unwrap_or_else(|| tree.preset.as_str());
            *stats.models_used.entry(model_id.to_owned()).or_insert(0) += 1;

            let node_tokens = node
                .message
                .meta
                .token_count
                .map_or(0, |tc| u64::from(tc.get()));
            match node.message.role {
                Role::User | Role::System | Role::Tool => {
                    tree_prompt_from_nodes = tree_prompt_from_nodes.saturating_add(node_tokens);
                }
                Role::Assistant => {
                    tree_completion_from_nodes =
                        tree_completion_from_nodes.saturating_add(node_tokens);
                }
            }

            for part in &node.message.content {
                if let ContentPart::ToolCall { name, .. } = part {
                    tree_tools_from_nodes = tree_tools_from_nodes.saturating_add(1);
                    *stats
                        .tool_calls_by_name
                        .entry(name.as_str().to_owned())
                        .or_insert(0) += 1;
                }
            }
        }

        let prompt_add = tree.stats.total_prompt_tokens.max(tree_prompt_from_nodes);
        let completion_add = tree
            .stats
            .total_completion_tokens
            .max(tree_completion_from_nodes);
        let total_add = tree
            .stats
            .total_tokens
            .max(prompt_add.saturating_add(completion_add));
        let tools_add = tree.stats.total_tool_calls.max(tree_tools_from_nodes);

        stats.prompt_tokens = stats.prompt_tokens.saturating_add(prompt_add);
        stats.completion_tokens = stats.completion_tokens.saturating_add(completion_add);
        stats.total_tokens = stats.total_tokens.saturating_add(total_add);
        stats.tool_calls_count = stats.tool_calls_count.saturating_add(tools_add);
    }

    Ok(stats)
}

/// Executes `flm stats [--days N]` and formats the usage report as text or JSON (`L131.D.1`).
///
/// # Errors
/// Returns an error if reading the store or serializing JSON fails.
pub async fn execute_stats_command(args: &StatsCliArgs, json_output: bool) -> Result<String> {
    let store_dir = resolve_shared_store_dir(args.store_dir.as_deref());
    let stats = compute_workspace_usage_stats(&store_dir, args.days).await?;
    if json_output || args.json {
        return serde_json::to_string_pretty(&stats).map_err(Error::Json);
    }
    let window_str = match stats.days_window {
        Some(d) => format!("last {d} day(s)"),
        None => "all time".to_owned(),
    };
    let mut out = String::with_capacity(512);
    writeln!(
        out,
        "=== ferrisLM Workspace Usage Statistics ({window_str}) ===\n  \
         Conversations     : {}\n  \
         Messages          : {}\n  \
         Prompt Tokens     : {}\n  \
         Completion Tokens : {}\n  \
         Total Tokens      : {}\n  \
         Tool Calls        : {}",
        stats.conversations_count,
        stats.messages_count,
        stats.prompt_tokens,
        stats.completion_tokens,
        stats.total_tokens,
        stats.tool_calls_count,
    )
    .map_err(|e| Error::Config(e.to_string()))?;

    writeln!(out, "\n[Models Used]").map_err(|e| Error::Config(e.to_string()))?;
    if stats.models_used.is_empty() {
        writeln!(out, "  (none)").map_err(|e| Error::Config(e.to_string()))?;
    } else {
        for (model, count) in &stats.models_used {
            writeln!(out, "  • {model}: {count} message(s)")
                .map_err(|e| Error::Config(e.to_string()))?;
        }
    }

    writeln!(out, "\n[Tool Calls Breakdown]").map_err(|e| Error::Config(e.to_string()))?;
    if stats.tool_calls_by_name.is_empty() {
        writeln!(out, "  (none)").map_err(|e| Error::Config(e.to_string()))?;
    } else {
        for (tool, count) in &stats.tool_calls_by_name {
            writeln!(out, "  • {tool}: {count} call(s)")
                .map_err(|e| Error::Config(e.to_string()))?;
        }
    }
    Ok(out)
}

/// CLI entrypoint for `flm export` (`L131.D.1`).
///
/// # Errors
/// Returns an error if exporting fails.
pub fn run_export_cmd(args: &ExportCliArgs, json_output: bool) -> Result<()> {
    if args.format.eq_ignore_ascii_case("gguf") {
        return super::export::run_export_gguf(args, json_output);
    }
    let mut effective = args.clone();
    if json_output {
        "json".clone_into(&mut effective.format);
    }
    let cwd = match std::env::current_dir() {
        Ok(d) => Some(d),
        Err(err) => {
            tracing::debug!(error = %err, "Failed resolving current_dir for flm export");
            None
        }
    };
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(Error::Io)?;
    let out = rt.block_on(execute_export_command(&effective, cwd.as_deref()))?;
    if json_output || effective.format.eq_ignore_ascii_case("json") {
        if !crate::output::is_quiet() {
            crate::output::write_stdout_line(format_args!("{out}"));
        }
    } else {
        crate::out_println!("{out}");
    }
    Ok(())
}

/// CLI entrypoint for `flm stats` (`L131.D.1`).
///
/// # Errors
/// Returns an error if computing statistics fails.
pub fn run_stats_cmd(args: &StatsCliArgs, json_output: bool) -> Result<()> {
    let is_json = json_output || args.json || crate::output::is_json();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(Error::Io)?;
    let out = rt.block_on(execute_stats_command(args, is_json))?;
    if is_json {
        if !crate::output::is_quiet() {
            crate::output::write_stdout_line(format_args!("{out}"));
        }
    } else {
        crate::out_println!("{out}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redact_sensitive_tokens_redacts_base64_bearer_and_short_tokens() {
        let raw = "Authorization: Bearer ab/cd+ef== and Bearer xy/z+1 and sk-ab12";
        let sanitized = sanitize_exported_trajectory_text(raw, None);
        assert_eq!(
            sanitized,
            "Authorization: Bearer [REDACTED] and Bearer [REDACTED] and sk-[REDACTED]"
        );
        assert!(!sanitized.contains("ab/cd+ef=="));
        assert!(!sanitized.contains("xy/z+1"));
        assert!(!sanitized.contains("ab12"));
    }
}
