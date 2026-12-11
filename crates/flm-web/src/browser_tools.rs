//! Browser-native agent `ToolSpec` catalog and context-aware tool selection for `flm-web`.

use flm_agent::{
    ContentPart, Message, Role, Tool, ToolName, ToolSpec,
    hardening::multiedit::MultiEditArgs,
    tools::{
        BatchArgs, CalculatorTool, ClockTool, MemoryGetTool, MemoryPutTool, MemoryStore,
        PythonToolArgs, SharedTodoStore, TerminalExecArgs, TodoReadTool, TodoWriteTool,
        fs::{
            ApplyPatchArgs, EditFileArgs, FileReadArgs, FileWriteArgs, FindFilesArgs, ListDirArgs,
            SearchFilesArgs,
        },
    },
};

/// Maximum number of active `ToolSpec` declarations injected into a single browser generation prompt
/// so small in-browser context windows (`512`–`4096` tokens) retain headroom for user history.
pub const MAX_BROWSER_PROMPT_ACTIVE_TOOLS: usize = 3;

const TOOL_NAME_READ_FILE: &str = "read_file";
const TOOL_NAME_WRITE_FILE: &str = "write_file";
const TOOL_NAME_EDIT_FILE: &str = "edit_file";
const TOOL_NAME_MULTIEDIT: &str = "multiedit";
const TOOL_NAME_APPLY_PATCH: &str = "apply_patch";
const TOOL_NAME_LIST_DIR: &str = "list_dir";
const TOOL_NAME_FIND_FILES: &str = "find_files";
const TOOL_NAME_GREP: &str = "grep";
const TOOL_NAME_RUN_SCRIPT: &str = "run_script";
const TOOL_NAME_TERMINAL_EXEC: &str = "terminal_exec";
const TOOL_NAME_CALCULATOR: &str = "calculator";
const TOOL_NAME_CLOCK: &str = "clock";
const TOOL_NAME_TODOWRITE: &str = "todowrite";
const TOOL_NAME_TODOREAD: &str = "todoread";
const TOOL_NAME_MEMORY_PUT: &str = "memory_put";
const TOOL_NAME_MEMORY_GET: &str = "memory_get";
const TOOL_NAME_READ_SKILL: &str = "read_skill";
const TOOL_NAME_DISCOVER_TOOLS: &str = "discover_tools";
const TOOL_NAME_WEB_SEARCH: &str = "web_search";
const TOOL_NAME_WIKIPEDIA: &str = "wikipedia";
const TOOL_NAME_RUNTIME_STATUS: &str = "runtime_status";
const TOOL_NAME_TRAJECTORY_SEARCH: &str = "trajectory_search";
const TOOL_NAME_SCHEDULE: &str = "schedule";
const TOOL_NAME_MANAGE_TASKS: &str = "manage_tasks";
const TOOL_NAME_SPAWN_SUBAGENT: &str = "spawn_subagent";
const TOOL_NAME_SEND_MESSAGE: &str = "send_message";
const TOOL_NAME_WEBVIEW_INSPECT: &str = "webview_inspect";
const TOOL_NAME_BATCH: &str = "batch";

const TOOL_ALIAS_PYTHON: &str = "python";
const TOOL_ALIAS_FILE_READ: &str = "file_read";
const TOOL_ALIAS_FILE_WRITE: &str = "file_write";
const TOOL_ALIAS_SEARCH_FILES: &str = "search_files";

const TOOL_CALL_TAG_LOWER: &str = "<tool_call>";
const TOOL_RESPONSE_TAG_PREFIX_LOWER: &str = "<tool_response";

struct BrowserToolConfigAlias {
    browser_name: &'static str,
    config_alias: &'static str,
}

const BROWSER_TOOL_CONFIG_ALIASES: &[BrowserToolConfigAlias] = &[
    BrowserToolConfigAlias {
        browser_name: TOOL_NAME_RUN_SCRIPT,
        config_alias: TOOL_ALIAS_PYTHON,
    },
    BrowserToolConfigAlias {
        browser_name: TOOL_NAME_READ_FILE,
        config_alias: TOOL_ALIAS_FILE_READ,
    },
    BrowserToolConfigAlias {
        browser_name: TOOL_NAME_WRITE_FILE,
        config_alias: TOOL_ALIAS_FILE_WRITE,
    },
    BrowserToolConfigAlias {
        browser_name: TOOL_NAME_GREP,
        config_alias: TOOL_ALIAS_SEARCH_FILES,
    },
];

/// Returns the canonical `[tools].enabled_tools` peer alias for a browser tool name, if one exists.
#[must_use]
pub fn browser_tool_config_alias(tool_name: &str) -> Option<&'static str> {
    for entry in BROWSER_TOOL_CONFIG_ALIASES {
        if entry.browser_name == tool_name {
            return Some(entry.config_alias);
        }
        if entry.config_alias == tool_name {
            return Some(entry.browser_name);
        }
    }
    None
}

/// Returns `true` when `tool_name` and any canonical `[tools].enabled_tools` alias are enabled.
#[must_use]
pub fn is_browser_tool_enabled(
    tool_name: &str,
    enabled_entries: &std::collections::BTreeMap<String, bool>,
) -> bool {
    if enabled_entries.get(tool_name) == Some(&false) {
        return false;
    }
    if let Some(alias) = browser_tool_config_alias(tool_name)
        && enabled_entries.get(alias) == Some(&false)
    {
        return false;
    }
    true
}

static BROWSER_TOOL_SPECS: std::sync::OnceLock<Vec<ToolSpec>> = std::sync::OnceLock::new();

fn build_browser_agent_tool_specs() -> Vec<ToolSpec> {
    let exec_ctx = flm_agent::delivery_guard::AsyncExecutionContext::new("browser");
    vec![
        ToolSpec::from_schema::<FileReadArgs>(
            ToolName::new(TOOL_NAME_READ_FILE),
            "Read UTF-8 file contents from `path` in `/workspace`.",
        )
        .with_idempotent(true),
        ToolSpec::from_schema::<FileWriteArgs>(
            ToolName::new(TOOL_NAME_WRITE_FILE),
            "Write `content` to `path` in `/workspace`.",
        ),
        ToolSpec::from_schema::<EditFileArgs>(
            ToolName::new(TOOL_NAME_EDIT_FILE),
            "Replace `old_str` with `new_str` in `path`.",
        ),
        ToolSpec::from_schema::<MultiEditArgs>(
            ToolName::new(TOOL_NAME_MULTIEDIT),
            "Apply ordered `edits` (`old_string` -> `new_string`) to `path`.",
        ),
        ToolSpec::from_schema::<ApplyPatchArgs>(
            ToolName::new(TOOL_NAME_APPLY_PATCH),
            "Apply unified diff `patch` to `path` in `/workspace`.",
        ),
        ToolSpec::from_schema::<ListDirArgs>(
            ToolName::new(TOOL_NAME_LIST_DIR),
            "List directory entries under `path` in `/workspace`.",
        )
        .with_idempotent(true),
        ToolSpec::from_schema::<FindFilesArgs>(
            ToolName::new(TOOL_NAME_FIND_FILES),
            "Find files matching glob `pattern` under `path` in `/workspace`.",
        )
        .with_idempotent(true),
        ToolSpec::from_schema::<SearchFilesArgs>(
            ToolName::new(TOOL_NAME_GREP),
            "Search files in `path` for regex `query`.",
        )
        .with_idempotent(true),
        ToolSpec::from_schema::<PythonToolArgs>(
            ToolName::new(TOOL_NAME_RUN_SCRIPT),
            "Execute Python 3 `code` in the isolated browser sandbox.",
        ),
        ToolSpec::from_schema::<TerminalExecArgs>(
            ToolName::new(TOOL_NAME_TERMINAL_EXEC),
            "Execute POSIX shell `command` in the isolated browser sandbox.",
        ),
        CalculatorTool::new().spec().clone(),
        ClockTool::new().spec().clone(),
        TodoWriteTool::new(SharedTodoStore::new()).spec().clone(),
        TodoReadTool::new(SharedTodoStore::new()).spec().clone(),
        MemoryPutTool::new(MemoryStore::new()).spec().clone(),
        MemoryGetTool::new(MemoryStore::new()).spec().clone(),
        flm_agent::tools::ReadSkillTool::with_workspace_root("/workspace")
            .spec()
            .clone(),
        flm_agent::tools::DiscoverToolsTool::default()
            .spec()
            .clone(),
        flm_agent::tools::WebSearchTool::with_default_provider()
            .spec()
            .clone(),
        flm_agent::tools::WikipediaTool::new().spec().clone(),
        flm_agent::tools::RuntimeStatusTool::new(
            flm_agent::tools::RuntimeIntrospectionHandle::default(),
        )
        .spec()
        .clone(),
        flm_agent::tools::TrajectorySearchTool::new(
            flm_agent::tools::RuntimeIntrospectionHandle::default(),
        )
        .spec()
        .clone(),
        flm_agent::tools::ScheduleTool::new("browser", exec_ctx.timer_wheel.clone())
            .spec()
            .clone(),
        flm_agent::tools::ManageTasksTool::new(
            exec_ctx.runtime.clone(),
            exec_ctx.timer_wheel.clone(),
        )
        .spec()
        .clone(),
        flm_agent::tools::SpawnSubagentTool::new(
            flm_agent::Policy::default_desktop(),
            [
                flm_agent::Permission::Pure,
                flm_agent::Permission::ReadLocal,
            ]
            .into_iter()
            .collect(),
        )
        .spec()
        .clone(),
        flm_agent::SendAgentMessageTool::new(exec_ctx.mailbox_hub)
            .spec()
            .clone(),
        flm_agent::tools::WebViewInspectTool::new().spec().clone(),
        ToolSpec::from_schema::<BatchArgs>(
            ToolName::new(TOOL_NAME_BATCH),
            "Execute multiple tool `invocations` in a single batch.",
        ),
    ]
}

/// Returns a cached static slice of all browser-supported agent [`ToolSpec`]s backed by [`crate::WebTerminalSession`].
#[must_use]
pub fn all_browser_agent_tool_specs_slice() -> &'static [ToolSpec] {
    BROWSER_TOOL_SPECS.get_or_init(build_browser_agent_tool_specs)
}

/// Returns the complete catalog of browser-supported agent [`ToolSpec`]s backed by [`crate::WebTerminalSession`].
#[must_use]
pub fn all_browser_agent_tool_specs() -> Vec<ToolSpec> {
    all_browser_agent_tool_specs_slice().to_vec()
}

struct ToolQueryRule {
    tool_names: &'static [&'static str],
    keywords: &'static [&'static str],
    weight: u32,
}

const EXACT_TOOL_NAME_SCORE: u32 = 10;
const HIGH_INTENT_TOOL_SCORE: u32 = 8;
const NORMAL_INTENT_TOOL_SCORE: u32 = 6;

const TOOL_QUERY_RULES: &[ToolQueryRule] = &[
    ToolQueryRule {
        tool_names: &[TOOL_NAME_READ_FILE],
        keywords: &["read ", "cat ", "inspect ", "/workspace/"],
        weight: NORMAL_INTENT_TOOL_SCORE,
    },
    ToolQueryRule {
        tool_names: &[TOOL_NAME_WRITE_FILE],
        keywords: &["write ", "create ", "save ", "/workspace/"],
        weight: NORMAL_INTENT_TOOL_SCORE,
    },
    ToolQueryRule {
        tool_names: &[TOOL_NAME_EDIT_FILE],
        keywords: &["edit ", "replace ", "modify "],
        weight: NORMAL_INTENT_TOOL_SCORE,
    },
    ToolQueryRule {
        tool_names: &[TOOL_NAME_MULTIEDIT],
        keywords: &["multiedit", "multiple edits"],
        weight: HIGH_INTENT_TOOL_SCORE,
    },
    ToolQueryRule {
        tool_names: &[TOOL_NAME_APPLY_PATCH],
        keywords: &["patch", "unified diff"],
        weight: HIGH_INTENT_TOOL_SCORE,
    },
    ToolQueryRule {
        tool_names: &[TOOL_NAME_LIST_DIR],
        keywords: &["list ", "ls ", "directory"],
        weight: NORMAL_INTENT_TOOL_SCORE,
    },
    ToolQueryRule {
        tool_names: &[TOOL_NAME_FIND_FILES],
        keywords: &["find ", "glob "],
        weight: NORMAL_INTENT_TOOL_SCORE,
    },
    ToolQueryRule {
        tool_names: &[TOOL_NAME_GREP],
        keywords: &["grep", "search "],
        weight: NORMAL_INTENT_TOOL_SCORE,
    },
    ToolQueryRule {
        tool_names: &[TOOL_NAME_RUN_SCRIPT],
        keywords: &["python", "script"],
        weight: NORMAL_INTENT_TOOL_SCORE,
    },
    ToolQueryRule {
        tool_names: &[TOOL_NAME_TERMINAL_EXEC],
        keywords: &["shell", "terminal", "command", "bash"],
        weight: HIGH_INTENT_TOOL_SCORE,
    },
    ToolQueryRule {
        tool_names: &[TOOL_NAME_CALCULATOR],
        keywords: &["calculate", "math"],
        weight: NORMAL_INTENT_TOOL_SCORE,
    },
    ToolQueryRule {
        tool_names: &[TOOL_NAME_CLOCK],
        keywords: &["clock", "current time"],
        weight: NORMAL_INTENT_TOOL_SCORE,
    },
    ToolQueryRule {
        tool_names: &[TOOL_NAME_TODOWRITE, TOOL_NAME_TODOREAD],
        keywords: &["todo", "checklist"],
        weight: NORMAL_INTENT_TOOL_SCORE,
    },
    ToolQueryRule {
        tool_names: &[TOOL_NAME_MEMORY_PUT, TOOL_NAME_MEMORY_GET],
        keywords: &[
            "remember",
            "save to memory",
            "store in memory",
            "memory store",
            "memory key",
        ],
        weight: NORMAL_INTENT_TOOL_SCORE,
    },
    ToolQueryRule {
        tool_names: &[TOOL_NAME_READ_SKILL, TOOL_NAME_DISCOVER_TOOLS],
        keywords: &["skill", "discover"],
        weight: NORMAL_INTENT_TOOL_SCORE,
    },
    ToolQueryRule {
        tool_names: &[TOOL_NAME_WEB_SEARCH],
        keywords: &[
            "web search",
            "search the web",
            "search online",
            "look up",
            "latest ",
            "news ",
        ],
        weight: HIGH_INTENT_TOOL_SCORE,
    },
    ToolQueryRule {
        tool_names: &[TOOL_NAME_WIKIPEDIA],
        keywords: &["wikipedia", "wiki "],
        weight: HIGH_INTENT_TOOL_SCORE,
    },
    ToolQueryRule {
        tool_names: &[TOOL_NAME_RUNTIME_STATUS, TOOL_NAME_TRAJECTORY_SEARCH],
        keywords: &["runtime", "trajectory", "introspect"],
        weight: NORMAL_INTENT_TOOL_SCORE,
    },
    ToolQueryRule {
        tool_names: &[TOOL_NAME_SCHEDULE, TOOL_NAME_MANAGE_TASKS],
        keywords: &["schedule", "timer", "cron", "task"],
        weight: NORMAL_INTENT_TOOL_SCORE,
    },
    ToolQueryRule {
        tool_names: &[TOOL_NAME_SPAWN_SUBAGENT, TOOL_NAME_SEND_MESSAGE],
        keywords: &["subagent", "delegate", "swarm"],
        weight: NORMAL_INTENT_TOOL_SCORE,
    },
    ToolQueryRule {
        tool_names: &[TOOL_NAME_WEBVIEW_INSPECT],
        keywords: &[
            "webpage",
            "web page",
            "website",
            "html",
            "css",
            "webserver",
            "web server",
            "http.server",
            "webview",
            "view it",
        ],
        weight: HIGH_INTENT_TOOL_SCORE,
    },
];

fn score_tool_for_query(tool_name: &str, query: &str) -> u32 {
    if query.contains(tool_name) {
        return EXACT_TOOL_NAME_SCORE;
    }
    for rule in TOOL_QUERY_RULES {
        if rule.tool_names.contains(&tool_name)
            && rule.keywords.iter().any(|&kw| query.contains(kw))
        {
            return rule.weight;
        }
    }
    0
}

struct ScoredBrowserTool {
    score: u32,
    catalog_idx: usize,
    spec: &'static ToolSpec,
}

/// Weight multiplier applied to the latest user turn so earlier turns never starve current tool intent (`L173`).
const LATEST_USER_TURN_WEIGHT: u32 = 16;

/// Selects relevant browser [`ToolSpec`]s for `messages` (`<= MAX_BROWSER_PROMPT_ACTIVE_TOOLS`),
/// returned in canonical alphabetical order by tool name for stable Zone-0 KV prefix caching.
///
/// Weights the **latest** user message highest (`LATEST_USER_TURN_WEIGHT`) so historical turns
/// mentioning `wikipedia` or `webview_inspect` never starve `read_file`/`write_file`/`terminal_exec`
/// on the current turn, and returns an empty `Vec` for non-tool conversational prompts.
#[must_use]
pub fn browser_agent_tool_specs_for_messages(messages: &[Message]) -> Vec<ToolSpec> {
    let last_user_idx = messages.iter().rposition(|m| m.role == Role::User);
    let mut latest_query = String::new();
    let mut prior_query = String::new();
    let mut has_active_tool_turn = false;
    let last_msg_is_tool = messages.last().is_some_and(|m| m.role == Role::Tool);

    for (idx, msg) in messages.iter().enumerate() {
        if msg.role == Role::Tool {
            has_active_tool_turn = true;
        }
        for part in &msg.content {
            match part {
                ContentPart::Text(t) => {
                    let lower = t.to_ascii_lowercase();
                    if lower.contains(TOOL_CALL_TAG_LOWER)
                        || lower.contains(TOOL_RESPONSE_TAG_PREFIX_LOWER)
                    {
                        has_active_tool_turn = true;
                    }
                    if msg.role == Role::User {
                        if Some(idx) == last_user_idx {
                            latest_query.push_str(&lower);
                            latest_query.push(' ');
                        } else {
                            prior_query.push_str(&lower);
                            prior_query.push(' ');
                        }
                    }
                }
                ContentPart::ToolCall { .. } | ContentPart::ToolResult { .. } => {
                    has_active_tool_turn = true;
                }
                ContentPart::Reasoning(_) => {}
            }
        }
    }

    let catalog = all_browser_agent_tool_specs_slice();
    let latest_has_any_match = !latest_query.is_empty()
        && catalog
            .iter()
            .any(|spec| score_tool_for_query(spec.name.as_str(), &latest_query) > 0);

    if !latest_has_any_match && !last_msg_is_tool && !has_active_tool_turn {
        return Vec::new();
    }

    let mut scored: Vec<ScoredBrowserTool> = catalog
        .iter()
        .enumerate()
        .filter_map(|(catalog_idx, spec)| {
            let latest_s = score_tool_for_query(spec.name.as_str(), &latest_query);
            let prior_s = if latest_has_any_match || last_msg_is_tool {
                score_tool_for_query(spec.name.as_str(), &prior_query)
            } else {
                0
            };
            let total = latest_s
                .saturating_mul(LATEST_USER_TURN_WEIGHT)
                .saturating_add(prior_s);
            if total > 0 {
                Some(ScoredBrowserTool {
                    score: total,
                    catalog_idx,
                    spec,
                })
            } else {
                None
            }
        })
        .collect();
    scored.sort_by(|a, b| {
        b.score
            .cmp(&a.score)
            .then_with(|| a.catalog_idx.cmp(&b.catalog_idx))
    });

    let mut selected: Vec<ToolSpec> = if scored.is_empty() && has_active_tool_turn {
        catalog
            .iter()
            .take(MAX_BROWSER_PROMPT_ACTIVE_TOOLS)
            .cloned()
            .collect()
    } else {
        scored
            .into_iter()
            .take(MAX_BROWSER_PROMPT_ACTIVE_TOOLS)
            .map(|item| item.spec.clone())
            .collect()
    };
    selected.sort_by(|a, b| a.name.as_str().cmp(b.name.as_str()));
    selected
}

#[cfg(test)]
mod tests {
    use flm_agent::{MessageId, MessageMeta};

    use super::*;

    #[test]
    fn plain_chat_prompt_selects_zero_tools_while_workspace_prompt_selects_relevant_specs() {
        let plain = vec![
            Message {
                id: MessageId::new("m1"),
                role: Role::User,
                content: vec![ContentPart::Text(
                    "What is the capital of France?".to_owned(),
                )],
                meta: MessageMeta::default(),
            },
            Message {
                id: MessageId::new("m1b"),
                role: Role::User,
                content: vec![ContentPart::Text(
                    "How does sparse MoE expert routing optimize memory bandwidth?".to_owned(),
                )],
                meta: MessageMeta::default(),
            },
        ];
        assert_eq!(browser_agent_tool_specs_for_messages(&plain).len(), 0);

        let agentic = vec![Message {
            id: MessageId::new("m2"),
            role: Role::User,
            content: vec![ContentPart::Text(
                "Please read_file /workspace/notes.txt and grep for TODO".to_owned(),
            )],
            meta: MessageMeta::default(),
        }];
        let specs = browser_agent_tool_specs_for_messages(&agentic);
        assert_ne!(specs.len(), 0);
        assert!(specs.iter().any(|s| s.name.as_str() == "read_file"));
        assert!(specs.iter().any(|s| s.name.as_str() == "grep"));

        let wiki_and_timer = vec![Message {
            id: MessageId::new("m3"),
            role: Role::User,
            content: vec![ContentPart::Text(
                "Search wikipedia for Rust and schedule a timer".to_owned(),
            )],
            meta: MessageMeta::default(),
        }];
        let wt_specs = browser_agent_tool_specs_for_messages(&wiki_and_timer);
        assert!(wt_specs.iter().any(|s| s.name.as_str() == "wikipedia"));
        assert!(wt_specs.iter().any(|s| s.name.as_str() == "schedule"));

        // Verify OnceLock catalog slice returns the exact same pointer across calls.
        let s1 = all_browser_agent_tool_specs_slice();
        let s2 = all_browser_agent_tool_specs_slice();
        assert!(std::ptr::eq(s1, s2));
        assert!(s1.iter().any(|s| s.name.as_str() == "webview_inspect"));
        for spec in s1 {
            assert!(
                !spec.description.contains("MontyRepl") && !spec.description.contains("FlmBox"),
                "tool description leaked internal Rust struct name: {} -> {}",
                spec.name,
                spec.description
            );
        }

        // Verify old turns mentioning wikipedia/webview_inspect never starve read_file/write_file/terminal_exec
        let multi_turn = vec![
            Message {
                id: MessageId::new("u_old_1"),
                role: Role::User,
                content: vec![ContentPart::Text(
                    "Search wikipedia for WebGPU and inspect webpage with webview_inspect"
                        .to_owned(),
                )],
                meta: MessageMeta::default(),
            },
            Message {
                id: MessageId::new("a_old_1"),
                role: Role::Assistant,
                content: vec![ContentPart::Text("Done.".to_owned())],
                meta: MessageMeta::default(),
            },
            Message {
                id: MessageId::new("u_current"),
                role: Role::User,
                content: vec![ContentPart::Text(
                    "Now read /workspace/in.txt, write /workspace/out.txt, and run shell command ls"
                        .to_owned(),
                )],
                meta: MessageMeta::default(),
            },
        ];
        let latest_selected = browser_agent_tool_specs_for_messages(&multi_turn);
        assert!(
            latest_selected
                .iter()
                .any(|s| s.name.as_str() == "read_file")
        );
        assert!(
            latest_selected
                .iter()
                .any(|s| s.name.as_str() == "write_file")
        );
        assert!(
            latest_selected
                .iter()
                .any(|s| s.name.as_str() == "terminal_exec")
        );
        assert!(
            !latest_selected
                .iter()
                .any(|s| s.name.as_str() == "wikipedia")
        );
    }
}
