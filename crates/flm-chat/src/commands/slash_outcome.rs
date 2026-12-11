#![forbid(unsafe_code)]
//! Structured outcomes produced by slash command execution (`L78.A.1`).

use crate::types::{ConversationId, ThinkingMode};

const MSG_CONVERSATION_CLEARED: &str = "Conversation history cleared.";
const MSG_EXIT_REQUESTED: &str = "Session exit requested.";
const MSG_NO_ACTIVE_RUNS: &str = "No active background runs.";
const MSG_NO_TOOLS_ENABLED: &str = "No tools enabled.";
const MSG_NO_ACTIVE_MCP_BRIDGES: &str = "No active MCP bridges connected.";
const MSG_AGENT_MODE_ENABLED: &str = "Agent mode **enabled**.";
const MSG_AGENT_MODE_DISABLED: &str = "Agent mode **disabled**.";

/// Outcome of executing a slash command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlashCommandOutcome {
    /// Generic formatted text message output (used by `/bookmark`, `/prompts`, `/compact`).
    Message(String),
    /// Thinking mode was toggled.
    ThinkingChanged {
        /// The new thinking mode.
        mode: ThinkingMode,
    },
    /// Agent mode was toggled.
    AgentModeChanged {
        /// True if agent mode is now enabled.
        enabled: bool,
    },
    /// List of available runs.
    RunList {
        /// The run IDs.
        runs: Vec<String>,
    },
    /// Attached to a specific run.
    Attached {
        /// The run ID.
        run_id: String,
    },
    /// Steered a specific run.
    Steered {
        /// The run ID.
        run_id: String,
    },
    /// List of available tools.
    ToolList {
        /// The tool names.
        tools: Vec<String>,
    },
    /// Displayed conversation stats.
    Stats {
        /// The summary of stats.
        summary: String,
    },
    /// Conversation was compacted.
    Compacted {
        /// The summary of compaction.
        summary: String,
    },
    /// Undid the last message.
    Undone {
        /// How many messages were undone.
        message_count: usize,
    },
    /// Showed git diff.
    Diff {
        /// The formatted diff or status string.
        diff: String,
    },
    /// Generated review feedback.
    Review {
        /// The review feedback.
        feedback: String,
    },
    /// Switched active model.
    ModelSwitched {
        /// The target model ID.
        model_id: String,
    },
    /// Configured the remote inference URL.
    RemoteConfigured {
        /// The target URL.
        url: String,
    },
    /// Displayed command help.
    Help {
        /// The help text.
        text: String,
    },
    /// Displayed or modified active bookmarks.
    BookmarkResult {
        /// Formatted output from the bookmark operation.
        output: String,
    },
    /// Listed human prompt anchors in the conversation.
    PromptList {
        /// Formatted list of human prompts.
        summary: String,
    },
    /// Cleared conversation message nodes while preserving root.
    Clear,
    /// Displayed conversation cost breakdown.
    Cost {
        /// The summary of cost breakdown.
        summary: String,
    },
    /// Run diagnostic check on active backend, storage, and devices.
    Doctor {
        /// The diagnostic report.
        report: String,
    },
    /// List of active MCP server bridges.
    Mcp {
        /// The server bridge descriptions.
        servers: Vec<String>,
    },
    /// Ephemeral `/btw` side query answer (`L78.A.2`).
    BtwAnswer {
        /// Original question string.
        question: String,
        /// Synthesized answer text.
        answer: String,
        /// Number of parent `RadixKvCache` tokens reused via `fork_snapshot`.
        reused_prefix_tokens: usize,
        /// Number of history tokens re-prefilled (`0` on warm cache).
        reprefilled_history_tokens: usize,
    },
    /// Created an in-place named branch inside `ConversationTree` (`L78.A.3`).
    Branched {
        /// Allocated branch identifier.
        branch_id: String,
        /// Human-readable branch name.
        branch_name: String,
        /// Shared `RadixKvCache` prefix tokens inherited via `fork_snapshot`.
        reused_prefix_tokens: usize,
    },
    /// Opened a forked child side conversation via `/side` (`L78.A.3`).
    SideOpened {
        /// Child `ConversationId` linked via `parent_conversation_id`.
        child_conversation_id: ConversationId,
        /// Pinned parent `ConversationId`.
        parent_conversation_id: ConversationId,
        /// Shared `RadixKvCache` prefix tokens inherited via `fork_snapshot`.
        reused_prefix_tokens: usize,
        /// Optional initial prompt executed in the side thread.
        initial_prompt: Option<String>,
    },
    /// Cloned a background session via `/fork` (`L78.A.3`).
    Forked {
        /// New independent `ConversationId`.
        forked_conversation_id: ConversationId,
        /// Source `ConversationId`.
        source_conversation_id: ConversationId,
        /// Shared `RadixKvCache` prefix tokens inherited via `fork_snapshot`.
        reused_prefix_tokens: usize,
        /// Optional initial prompt executed in the forked session.
        initial_prompt: Option<String>,
    },
    /// Configured or queried the higher-tier advisor model via `/advisor` (`L78.B.1`).
    AdvisorConfigured {
        /// Active advisor model identifier (`None` when disabled).
        advisor_model: Option<String>,
        /// Formatted status or confirmation summary.
        summary: String,
    },
    /// Executed an explicit `/advisor ask <question>` critique (`L78.B.1`).
    AdvisorCritique {
        /// Advisor model identifier.
        advisor_model: String,
        /// Guidance returned by the advisor model.
        guidance: String,
        /// Cumulative advisor tokens spent.
        advisor_tokens: u32,
    },
    /// Toggled read-only `/plan` mode or approved the active plan (`L78.A.1`, `L78.D.2`).
    PlanModeChanged {
        /// True when `SessionExecutionMode::PlanReadOnly` is enabled.
        enabled: bool,
        /// True when `/plan approve` promoted the plan.
        approved: bool,
    },
    /// Session exit signal.
    Exit,
}

impl SlashCommandOutcome {
    /// Returns the text message payload if this outcome carries a human-readable string.
    #[must_use]
    pub fn message(&self) -> Option<&str> {
        match self {
            Self::Message(m)
            | Self::Compacted { summary: m }
            | Self::Stats { summary: m }
            | Self::PromptList { summary: m }
            | Self::BookmarkResult { output: m }
            | Self::Help { text: m }
            | Self::Diff { diff: m }
            | Self::Review { feedback: m }
            | Self::Cost { summary: m }
            | Self::Doctor { report: m }
            | Self::BtwAnswer { answer: m, .. }
            | Self::AdvisorConfigured { summary: m, .. }
            | Self::AdvisorCritique { guidance: m, .. } => Some(m),
            _ => None,
        }
    }

    /// Formats any slash command outcome as user-facing Markdown for inline chat display.
    #[must_use]
    pub fn to_display_markdown(&self) -> String {
        match self {
            Self::Message(m)
            | Self::Compacted { summary: m }
            | Self::Stats { summary: m }
            | Self::PromptList { summary: m }
            | Self::BookmarkResult { output: m }
            | Self::Help { text: m }
            | Self::Diff { diff: m }
            | Self::Review { feedback: m }
            | Self::Cost { summary: m }
            | Self::Doctor { report: m }
            | Self::AdvisorConfigured { summary: m, .. } => m.clone(),
            Self::BtwAnswer {
                question,
                answer,
                reused_prefix_tokens,
                ..
            } => format!(
                "**`/btw`** ({question} — reused {reused_prefix_tokens} KV prefix tokens):\n{answer}"
            ),
            Self::Branched {
                branch_id,
                branch_name,
                reused_prefix_tokens,
            } => format!(
                "Created branch **`{branch_name}`** (`{branch_id}`, shared {reused_prefix_tokens} KV prefix tokens)."
            ),
            Self::SideOpened {
                child_conversation_id,
                parent_conversation_id,
                reused_prefix_tokens,
                ..
            } => format!(
                "Opened side thread `{child_conversation_id}` (pinned parent `{parent_conversation_id}`, shared {reused_prefix_tokens} KV prefix tokens)."
            ),
            Self::Forked {
                forked_conversation_id,
                source_conversation_id,
                reused_prefix_tokens,
                ..
            } => format!(
                "Forked session `{forked_conversation_id}` from `{source_conversation_id}` (shared {reused_prefix_tokens} KV prefix tokens)."
            ),
            Self::AdvisorCritique {
                advisor_model,
                guidance,
                advisor_tokens,
            } => format!("### Advisor (`{advisor_model}`, {advisor_tokens} tok)\n{guidance}"),
            other => other.format_state_outcome_markdown(),
        }
    }

    fn format_state_outcome_markdown(&self) -> String {
        match self {
            Self::PlanModeChanged { enabled, approved } => {
                if *approved {
                    "Approved active plan and transitioned to **Standard** execution mode."
                        .to_owned()
                } else if *enabled {
                    "Plan mode **enabled** (`PlanReadOnly`).".to_owned()
                } else {
                    "Plan mode **disabled** (`Standard`).".to_owned()
                }
            }
            Self::ThinkingChanged { mode } => format!("Thinking mode set to **{mode:?}**."),
            Self::AgentModeChanged { enabled } => {
                if *enabled {
                    MSG_AGENT_MODE_ENABLED.to_owned()
                } else {
                    MSG_AGENT_MODE_DISABLED.to_owned()
                }
            }
            Self::RunList { runs } => {
                if runs.is_empty() {
                    MSG_NO_ACTIVE_RUNS.to_owned()
                } else {
                    format!("### Active Runs ({})\n- {}", runs.len(), runs.join("\n- "))
                }
            }
            Self::Attached { run_id } => format!("Attached to run `{run_id}`."),
            Self::Steered { run_id } => format!("Sent steer directive to run `{run_id}`."),
            Self::ToolList { tools } => {
                if tools.is_empty() {
                    MSG_NO_TOOLS_ENABLED.to_owned()
                } else {
                    format_grouped_tool_list_markdown(tools)
                }
            }
            Self::Undone { message_count } => format!("Reverted **{message_count}** message(s)."),
            Self::ModelSwitched { model_id } => {
                format!("Switched active model to **`{model_id}`**.")
            }
            Self::RemoteConfigured { url } => {
                format!("Configured remote inference endpoint: `{url}`.")
            }
            Self::Clear => MSG_CONVERSATION_CLEARED.to_owned(),
            Self::Mcp { servers } => {
                if servers.is_empty() {
                    MSG_NO_ACTIVE_MCP_BRIDGES.to_owned()
                } else {
                    format!(
                        "### Active MCP Bridges ({})\n- {}",
                        servers.len(),
                        servers.join("\n- ")
                    )
                }
            }
            Self::Exit => MSG_EXIT_REQUESTED.to_owned(),
            _ => String::new(),
        }
    }
}

fn extract_tool_wire_name(entry: &str) -> &str {
    if let Some((_, after_tick)) = entry.split_once('`')
        && let Some((wire, _)) = after_tick.split_once('`')
        && !wire.trim().is_empty()
    {
        return wire.trim();
    }
    entry.split_whitespace().next().unwrap_or(entry).trim()
}

fn humanize_snake_case_tool_name(wire: &str) -> String {
    wire.split('_')
        .filter(|seg| !seg.is_empty())
        .map(|seg| {
            let mut chars = seg.chars();
            match chars.next() {
                Some(first) => {
                    let mut word = first.to_uppercase().collect::<String>();
                    word.push_str(chars.as_str());
                    word
                }
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn classify_tool_category(wire: &str) -> (u8, &'static str) {
    if matches!(
        wire,
        "read_file"
            | "file_read"
            | "write_file"
            | "file_write"
            | "edit_file"
            | "multiedit"
            | "apply_patch"
            | "list_dir"
            | "find_files"
            | "glob"
            | "grep"
            | "search_files"
            | "codesearch"
            | "fs_stat"
            | "fs_copy"
            | "fs_move"
            | "fs_delete"
            | "lsp_diagnostics"
    ) {
        (0, "Workspace & Files")
    } else if matches!(
        wire,
        "shell"
            | "terminal_exec"
            | "terminal_read"
            | "terminal_send_input"
            | "python"
            | "calculator"
            | "batch"
    ) {
        (1, "Execution & Shell")
    } else if wire.starts_with("vcs_") {
        (2, "Version Control")
    } else if matches!(
        wire,
        "web_search"
            | "web_fetch"
            | "http_fetch"
            | "http_request"
            | "wikipedia"
            | "webview_inspect"
            | "hub_search_models"
            | "propose_model_download"
    ) {
        (3, "Web & Research")
    } else if wire.starts_with("memory_")
        || wire.starts_with("bookmark_")
        || wire.starts_with("todo")
        || wire.starts_with("plan_")
        || matches!(
            wire,
            "schedule"
                | "manage_tasks"
                | "ask_question"
                | "notify_user"
                | "read_skill"
                | "discover_tools"
        )
    {
        (4, "Planning, Memory & Tasks")
    } else if matches!(
        wire,
        "spawn_subagent"
            | "list_agents"
            | "send_message"
            | "report_to_parent"
            | "consult_advisor"
            | "inspect_sibling_branch"
            | "runtime_status"
            | "list_models"
            | "config_get"
            | "config_set"
            | "read_observation"
            | "storage_recovery"
    ) || wire.contains("trajector")
        || wire == "conversation_search"
    {
        (5, "Agents & Runtime")
    } else {
        (6, "Device & Integrations")
    }
}

fn format_grouped_tool_list_markdown(tools: &[String]) -> String {
    let mut groups: std::collections::BTreeMap<(u8, &'static str), Vec<String>> =
        std::collections::BTreeMap::new();
    for entry in tools {
        let wire = extract_tool_wire_name(entry);
        let label = flm_agent::names::ALL_BUILTIN_TOOL_DESCRIPTORS
            .iter()
            .find(|d| d.wire_name == wire)
            .map_or_else(
                || format!("{} (`{wire}`)", humanize_snake_case_tool_name(wire)),
                |d| format!("{} (`{}`)", d.display_name, d.wire_name),
            );
        let cat = classify_tool_category(wire);
        let list = groups.entry(cat).or_default();
        if !list.contains(&label) {
            list.push(label);
        }
    }
    let mut lines = Vec::with_capacity(groups.len() + 1);
    lines.push(format!("### Enabled Agent Tools ({})", tools.len()));
    for ((_order, cat_name), items) in groups {
        lines.push(format!(
            "- **{cat_name}** ({}): {}",
            items.len(),
            items.join(" · ")
        ));
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_slash_command_outcome_to_display_markdown_tools_and_help() {
        let mut reg = flm_agent::ToolRegistry::with_builtins(flm_agent::Policy::default_desktop());
        let defs = reg.llm_definitions();
        assert!(
            defs.len() >= 20,
            "Expected at least 20 built-in llm_tool definitions, found {}",
            defs.len()
        );
        let tools: Vec<String> = defs
            .into_iter()
            .map(|def| {
                let first_line = def
                    .description
                    .lines()
                    .find(|l| !l.trim().is_empty())
                    .unwrap_or(&def.description)
                    .trim();
                format!("**`{}`** — {}", def.name, first_line)
            })
            .collect();
        let outcome = SlashCommandOutcome::ToolList { tools };
        let md = outcome.to_display_markdown();
        assert!(md.contains("### Enabled Agent Tools"));
        assert!(md.contains("**Workspace & Files**"));
        assert!(md.contains("**Execution & Shell**"));
        assert!(md.contains("`calculator`"));
        assert!(md.contains("`wikipedia`"));
        assert!(md.contains("`http_request`"));
        assert!(md.contains("`file_read`"));

        reg.set_tool_enabled("calculator", false);
        assert!(!reg.is_tool_enabled("calculator"));
    }
}
