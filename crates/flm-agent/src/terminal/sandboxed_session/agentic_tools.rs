//! Extended agentic tool handlers for [`super::WebTerminalSession`].
//!
//! Covers `read_skill`, `discover_tools`, `wikipedia`, `runtime_status`, `trajectory_search`,
//! `conversation_search`, `list_models`, `read_observation`, `schedule`, `manage_tasks`,
//! `spawn_subagent`, `send_message`, `list_agents`, `report_to_parent`, `list_trajectories`,
//! `grep_trajectories`, `read_trajectory_slice`, `ask_question`, `notify_user`, `config_get`,
//! and `config_set`.

use std::{
    collections::{BTreeMap, HashSet},
    path::Path,
    sync::Arc,
};

use flm_box::BoxVfs;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{
    DEFAULT_WEB_WORKSPACE_CWD, STATUS_OK, WebTerminalSession, extract_str_param_or_empty,
    tools::{run_sync_agent_tool, tool_err_json},
    wire::{serialize_wire_value, wrap_tool_ok_envelope_wire},
};
use crate::{
    HostCapabilities, Permission, Policy, Tool, ToolName, ToolSpec,
    catalog::ToolCatalogSnapshot,
    skills::{ReadSkillResult, SkillSource},
};

#[derive(Serialize)]
struct WebRpcReadSkillOkWire<'a> {
    status: &'static str,
    tool: &'a str,
    #[serde(flatten)]
    result: ReadSkillResult,
}

#[cfg(feature = "tool-webview")]
#[derive(Serialize)]
struct WebRpcWebViewInspectOkWire<'a> {
    status: &'static str,
    tool: &'a str,
    quarantined: bool,
    output: String,
}

#[derive(Serialize, Deserialize)]
struct WebRpcWikipediaOkWire {
    status: String,
    tool: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    quarantined: Option<bool>,
    #[serde(flatten)]
    rest: BTreeMap<String, Value>,
}

#[derive(Serialize, Deserialize)]
struct WebRpcObservationPayloadWire {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    text: Option<String>,
    #[serde(flatten)]
    rest: BTreeMap<String, Value>,
}

#[derive(Serialize, Deserialize)]
struct WebRpcReadObservationWire {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    payload: Option<WebRpcObservationPayloadWire>,
    #[serde(flatten)]
    rest: BTreeMap<String, Value>,
}

pub(super) const TOOL_READ_SKILL: &str = "read_skill";
pub(super) const TOOL_WEB_SEARCH: &str = "web_search";
pub(super) const TOOL_WIKIPEDIA: &str = "wikipedia";
pub(super) const TOOL_RUNTIME_STATUS: &str = "runtime_status";
pub(super) const TOOL_TRAJECTORY_SEARCH: &str = "trajectory_search";
pub(super) const TOOL_CONVERSATION_SEARCH: &str = "conversation_search";
pub(super) const TOOL_LIST_MODELS: &str = "list_models";
pub(super) const TOOL_READ_OBSERVATION: &str = "read_observation";
pub(super) const TOOL_SCHEDULE: &str = "schedule";
pub(super) const TOOL_MANAGE_TASKS: &str = "manage_tasks";
pub(super) const TOOL_SPAWN_SUBAGENT: &str = "spawn_subagent";
pub(super) const TOOL_SEND_MESSAGE: &str = "send_message";
pub(super) const TOOL_LIST_AGENTS: &str = "list_agents";
pub(super) const TOOL_REPORT_TO_PARENT: &str = "report_to_parent";
pub(super) const TOOL_LIST_TRAJECTORIES: &str = "list_trajectories";
pub(super) const TOOL_GREP_TRAJECTORIES: &str = "grep_trajectories";
pub(super) const TOOL_READ_TRAJECTORY_SLICE: &str = "read_trajectory_slice";
pub(super) const TOOL_ASK_QUESTION: &str = "ask_question";
pub(super) const TOOL_NOTIFY_USER: &str = "notify_user";
pub(super) const TOOL_CONFIG_GET: &str = "config_get";
pub(super) const TOOL_CONFIG_SET: &str = "config_set";
pub(super) const TOOL_WEBVIEW_INSPECT: &str = "webview_inspect";
const SANDBOX_SCHEDULE_CONVERSATION_ID: &str = "sandbox";

const WORKSPACE_SKILL_SEARCH_DIRS: &[(&str, SkillSource)] = &[
    (
        "/workspace/.ferrislm/skills",
        SkillSource::WorkspaceFerrisLm,
    ),
    ("/workspace/.flm/skills", SkillSource::WorkspaceFerrisLm),
    ("/workspace/.agents/skills", SkillSource::WorkspaceAgents),
    ("/workspace/.claude/skills", SkillSource::WorkspaceClaude),
];

static SANDBOXED_TOOL_CATALOG_SNAPSHOT: std::sync::OnceLock<ToolCatalogSnapshot> =
    std::sync::OnceLock::new();
static LIST_MODELS_TOOL: std::sync::OnceLock<crate::model_roster::ListModelsTool> =
    std::sync::OnceLock::new();
static CONFIG_GET_TOOL: std::sync::OnceLock<crate::tools::ConfigGetTool> =
    std::sync::OnceLock::new();
static CONFIG_SET_TOOL: std::sync::OnceLock<crate::tools::ConfigSetTool> =
    std::sync::OnceLock::new();

/// Builds a [`crate::tools::SharedToolGroupState`] pre-populated with all built-in tools
/// supported by [`WebTerminalSession`] so `discover_tools` and `read_skill` inspect and activate
/// real tool groups and schemas.
#[must_use]
pub(super) fn build_sandboxed_tool_group_state(
    execution_ctx: &crate::delivery_guard::AsyncExecutionContext,
    observation_store: &crate::observation::ObservationStore,
) -> crate::tools::SharedToolGroupState {
    let state = crate::tools::SharedToolGroupState::new();
    let snapshot = SANDBOXED_TOOL_CATALOG_SNAPSHOT
        .get_or_init(|| {
            let specs = vec![
                ToolSpec::from_schema::<crate::tools::fs::FileReadArgs>(
                    ToolName::new("read_file"),
                    "Read UTF-8 file contents from `path` in `/workspace`.",
                )
                .with_idempotent(true),
                ToolSpec::from_schema::<crate::tools::fs::FileReadArgs>(
                    ToolName::new("file_read"),
                    "Read UTF-8 file contents from `path` in `/workspace`.",
                )
                .with_idempotent(true),
                ToolSpec::from_schema::<crate::tools::fs::FileWriteArgs>(
                    ToolName::new("write_file"),
                    "Write `content` to `path` in `/workspace`.",
                ),
                ToolSpec::from_schema::<crate::tools::fs::FileWriteArgs>(
                    ToolName::new("file_write"),
                    "Write `content` to `path` in `/workspace`.",
                ),
                ToolSpec::from_schema::<crate::tools::fs::EditFileArgs>(
                    ToolName::new("edit_file"),
                    "Replace `old_str` with `new_str` in `path`.",
                ),
                ToolSpec::from_schema::<crate::hardening::multiedit::MultiEditArgs>(
                    ToolName::new("multiedit"),
                    "Apply ordered `edits` (`old_string` -> `new_string`) to `path`.",
                ),
                ToolSpec::from_schema::<crate::tools::fs::ApplyPatchArgs>(
                    ToolName::new("apply_patch"),
                    "Apply unified diff `patch` to `path` in `/workspace`.",
                ),
                ToolSpec::from_schema::<crate::tools::fs::ListDirArgs>(
                    ToolName::new("list_dir"),
                    "List directory entries under `path` in `/workspace`.",
                )
                .with_idempotent(true),
                ToolSpec::from_schema::<crate::tools::fs::FindFilesArgs>(
                    ToolName::new("find_files"),
                    "Find files matching glob `pattern` under `path` in `/workspace`.",
                )
                .with_idempotent(true),
                ToolSpec::from_schema::<crate::tools::fs::FindFilesArgs>(
                    ToolName::new("glob"),
                    "Find files matching glob `pattern` under `path` in `/workspace`.",
                )
                .with_idempotent(true),
                ToolSpec::from_schema::<crate::tools::fs::SearchFilesArgs>(
                    ToolName::new("grep"),
                    "Search files in `path` for regex or literal `query`.",
                )
                .with_idempotent(true),
                ToolSpec::from_schema::<crate::tools::fs::SearchFilesArgs>(
                    ToolName::new("search_files"),
                    "Search files in `path` for regex or literal `query`.",
                )
                .with_idempotent(true),
                ToolSpec::from_schema::<crate::tools::PythonToolArgs>(
                    ToolName::new("python"),
                    "Execute Python `code` in the sandboxed workspace runtime.",
                ),
                ToolSpec::from_schema::<crate::tools::TerminalExecArgs>(
                    ToolName::new("shell"),
                    "Execute POSIX shell `command` in the sandboxed workspace terminal.",
                ),
                ToolSpec::from_schema::<crate::tools::TerminalExecArgs>(
                    ToolName::new("terminal_exec"),
                    "Execute POSIX shell `command` in the sandboxed workspace terminal.",
                ),
                crate::tools::CalculatorTool::new().spec().clone(),
                crate::tools::ClockTool::new().spec().clone(),
                crate::tools::RandomTool::new().spec().clone(),
                crate::tools::WebSearchTool::with_default_provider()
                    .spec()
                    .clone(),
                crate::tools::WikipediaTool::new().spec().clone(),
                crate::tools::ReadSkillTool::with_workspace_root(DEFAULT_WEB_WORKSPACE_CWD)
                    .spec()
                    .clone(),
                crate::tools::DiscoverToolsTool::default().spec().clone(),
                crate::tools::TodoWriteTool::new(crate::tools::SharedTodoStore::new())
                    .spec()
                    .clone(),
                crate::tools::TodoReadTool::new(crate::tools::SharedTodoStore::new())
                    .spec()
                    .clone(),
                crate::tools::MemoryPutTool::new(crate::tools::MemoryStore::new())
                    .spec()
                    .clone(),
                crate::tools::MemoryGetTool::new(crate::tools::MemoryStore::new())
                    .spec()
                    .clone(),
                crate::tools::MemorySearchTool::new(crate::tools::MemoryStore::new())
                    .spec()
                    .clone(),
                crate::bookmarks::BookmarkAddTool::new(crate::bookmarks::BookmarkStore::new())
                    .spec()
                    .clone(),
                crate::bookmarks::BookmarkRemoveTool::new(crate::bookmarks::BookmarkStore::new())
                    .spec()
                    .clone(),
                crate::bookmarks::BookmarkListTool::new(crate::bookmarks::BookmarkStore::new())
                    .spec()
                    .clone(),
                crate::tools::RuntimeStatusTool::new(
                    crate::tools::RuntimeIntrospectionHandle::default(),
                )
                .spec()
                .clone(),
                crate::tools::TrajectorySearchTool::new(
                    crate::tools::RuntimeIntrospectionHandle::default(),
                )
                .spec()
                .clone(),
                crate::tools::ConversationSearchTool::new(
                    crate::tools::ConversationHistoryIndex::new(),
                )
                .spec()
                .clone(),
                crate::model_roster::ListModelsTool::from_rows(Vec::new())
                    .spec()
                    .clone(),
                crate::observation::ReadObservationTool::new(observation_store.clone())
                    .spec()
                    .clone(),
                crate::tools::ScheduleTool::new(
                    SANDBOX_SCHEDULE_CONVERSATION_ID,
                    execution_ctx.timer_wheel.clone(),
                )
                .spec()
                .clone(),
                crate::tools::ManageTasksTool::new(
                    execution_ctx.runtime.clone(),
                    execution_ctx.timer_wheel.clone(),
                )
                .spec()
                .clone(),
                crate::tools::SpawnSubagentTool::new(
                    Policy::default_desktop(),
                    [Permission::Pure, Permission::ReadLocal]
                        .into_iter()
                        .collect(),
                )
                .spec()
                .clone(),
                crate::mailbox::SendAgentMessageTool::new(execution_ctx.mailbox_hub.clone())
                    .spec()
                    .clone(),
                crate::mailbox::ListAgentsTool::new(execution_ctx.mailbox_hub.clone())
                    .spec()
                    .clone(),
                crate::subagent::ReportToParentTool::new(
                    "sandbox",
                    crate::subagent::SubagentSupervisor::new(),
                )
                .spec()
                .clone(),
                #[cfg(feature = "tool-webview")]
                crate::tools::WebViewInspectTool::new().spec().clone(),
                ToolSpec::from_schema::<crate::tools::BatchArgs>(
                    ToolName::new("batch"),
                    "Execute multiple tool `calls` in a single batch.",
                ),
            ];
            let enabled: HashSet<ToolName> = specs.iter().map(|s| s.name.clone()).collect();
            ToolCatalogSnapshot::new(specs, enabled, HostCapabilities::web_wasm(), None)
        })
        .clone();
    state.update_snapshot(snapshot);
    state
}

/// Runs an asynchronous [`Tool::execute`] future to completion safely on both `wasm32` and native
/// (using `tokio::task::block_in_place` when called inside a multi-threaded Tokio runtime).
pub(super) fn run_async_agent_tool(normalized: &str, tool: &dyn Tool, params: &Value) -> Value {
    let exec_res = {
        #[cfg(not(target_arch = "wasm32"))]
        {
            match tokio::runtime::Handle::try_current() {
                Ok(handle)
                    if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread =>
                {
                    tokio::task::block_in_place(|| {
                        futures::executor::block_on(tool.execute(params))
                    })
                }
                Ok(_current_thread) => futures::executor::block_on(tool.execute(params)),
                Err(err) => {
                    tracing::trace!(error = %err, "No active Tokio runtime; running tool via temporary current_thread runtime");
                    match tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                    {
                        Ok(rt) => rt.block_on(tool.execute(params)),
                        Err(_rt_err) => futures::executor::block_on(tool.execute(params)),
                    }
                }
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            futures::executor::block_on(tool.execute(params))
        }
    };
    match exec_res {
        Ok(val) => wrap_tool_ok_envelope_wire(normalized, val),
        Err(err) => tool_err_json(normalized, err.to_string()),
    }
}

fn is_safe_skill_segment(seg: &str) -> bool {
    !seg.is_empty()
        && !seg.starts_with('.')
        && !seg.contains("..")
        && !seg.contains(['/', '\\', '\0'])
}

fn try_read_vfs_workspace_skill(
    vfs: &dyn BoxVfs,
    skill_name: &str,
) -> Option<(String, String, SkillSource)> {
    if !is_safe_skill_segment(skill_name) {
        return None;
    }
    for &(dir, source) in WORKSPACE_SKILL_SEARCH_DIRS {
        for sub in ["SKILL.md", "skill.tmpl.md", "skill.md"] {
            if !is_safe_skill_segment(sub) {
                continue;
            }
            let candidate = format!("{dir}/{skill_name}/{sub}");
            if vfs.exists(&candidate) && !vfs.is_dir(&candidate) {
                match vfs.read_to_string(&candidate) {
                    Ok(content) => return Some((candidate, content, source)),
                    Err(err) => {
                        tracing::debug!(
                            path = %candidate,
                            error = %err,
                            "Failed reading workspace skill file from VFS"
                        );
                    }
                }
            }
        }
        for ext in ["md", "tmpl.md"] {
            if !is_safe_skill_segment(ext) {
                continue;
            }
            let candidate = format!("{dir}/{skill_name}.{ext}");
            if vfs.exists(&candidate) && !vfs.is_dir(&candidate) {
                match vfs.read_to_string(&candidate) {
                    Ok(content) => return Some((candidate, content, source)),
                    Err(err) => {
                        tracing::debug!(
                            path = %candidate,
                            error = %err,
                            "Failed reading workspace skill file from VFS"
                        );
                    }
                }
            }
        }
    }
    None
}

impl WebTerminalSession {
    pub(super) fn execute_read_skill_tool_call(
        &mut self,
        normalized: &str,
        params: &Value,
    ) -> Value {
        let skill_name = extract_str_param_or_empty(params, &["name", "skill", "skill_name"]);
        let trimmed = skill_name.trim();
        if trimmed.is_empty() {
            return tool_err_json(normalized, "skill 'name' must be non-empty");
        }
        if !is_safe_skill_segment(trimmed)
            || !crate::skills::SkillLoader::is_valid_skill_lookup_name(trimmed)
        {
            return tool_err_json(
                normalized,
                format!(
                    "skill name '{trimmed}' rejected: must be a single safe segment without path traversal, separators, NUL bytes, or leading '.'"
                ),
            );
        }
        if let Some((vfs_path, raw_content, source)) =
            try_read_vfs_workspace_skill(self.flm_box.vfs(), trimmed)
        {
            let is_tainted = self.tainted_vfs_paths.contains(&vfs_path);
            let parsed = crate::skills::parse_skill_frontmatter(trimmed, &raw_content);
            let meta = parsed.to_skill_metadata();
            let instructions = if is_tainted {
                let tier = if crate::hardening::has_injection_delimiters(&raw_content) {
                    crate::taint::TurnTaint::HostileQuarantined
                } else {
                    crate::taint::TurnTaint::UntrustedNetwork
                };
                self.turn_taint.escalate(tier);
                crate::quarantine::quarantine_output_idempotent(&parsed.body)
            } else {
                for tool_name in &meta.allowed_tools {
                    let grp = crate::catalog::ToolGroup::for_tool_name(tool_name);
                    self.tool_group_state.enable_group(grp);
                }
                crate::hardening::neutralize_chatml_delimiters(&parsed.body)
            };
            let res = ReadSkillResult {
                name: meta.name,
                source: source.to_string(),
                description: meta.description,
                allowed_tools: meta.allowed_tools,
                instructions,
                invocation_count: 1,
                execution_context: parsed.options.context,
                delegated_agent: parsed.options.agent,
                effort: parsed.options.effort,
            };
            return serialize_wire_value(&WebRpcReadSkillOkWire {
                status: STATUS_OK,
                tool: normalized,
                result: res,
            });
        }

        let tool =
            crate::tools::ReadSkillTool::with_workspace_root(Path::new(DEFAULT_WEB_WORKSPACE_CWD))
                .with_group_state(self.tool_group_state.clone());
        run_sync_agent_tool(normalized, &tool, params)
    }

    #[cfg(target_arch = "wasm32")]
    fn execute_web_search_tool_call(&self, normalized: &str, params: &Value) -> Value {
        let param_count = params.as_object().map_or(0, serde_json::Map::len);
        tracing::trace!(
            run_id = %self.execution_ctx.run_id,
            param_count,
            "web_search deferred to async browser fetch executor on wasm32"
        );
        tool_err_json(
            normalized,
            "web_search requires the async browser fetch executor in wasm32 sessions",
        )
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn execute_web_search_tool_call(&mut self, normalized: &str, params: &Value) -> Value {
        {
            let search = crate::tools::WebSearchTool::with_default_provider();
            let val = run_async_agent_tool(normalized, &search, params);
            let raw_json = val.to_string();
            let tier = if crate::hardening::has_injection_delimiters(&raw_json) {
                crate::taint::TurnTaint::HostileQuarantined
            } else {
                crate::taint::TurnTaint::UntrustedNetwork
            };
            self.turn_taint.escalate(tier);
            val
        }
    }

    fn execute_wikipedia_tool_call(&mut self, normalized: &str, params: &Value) -> Value {
        let wiki = match self.wikipedia_tool.read() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        let val = run_async_agent_tool(normalized, &wiki, params);
        match serde_json::from_value::<WebRpcWikipediaOkWire>(val.clone()) {
            Ok(mut env) if env.status == STATUS_OK => {
                let raw_json = val.to_string();
                let tier = if crate::hardening::has_injection_delimiters(&raw_json) {
                    crate::taint::TurnTaint::HostileQuarantined
                } else {
                    crate::taint::TurnTaint::UntrustedNetwork
                };
                self.turn_taint.escalate(tier);
                if let Some(content) = env.content.as_deref() {
                    env.content = Some(crate::hardening::quarantine_output_idempotent(content));
                    env.quarantined = Some(true);
                }
                serialize_wire_value(&env)
            }
            Ok(_non_ok) => val,
            Err(err) => {
                tracing::debug!(error = %err, "Wikipedia tool output did not match WebRpcWikipediaOkWire");
                val
            }
        }
    }

    fn execute_read_observation_tool_call(&mut self, normalized: &str, params: &Value) -> Value {
        let obs_tool = crate::observation::ReadObservationTool::new(self.observation_store.clone());
        let val = run_sync_agent_tool(normalized, &obs_tool, params);
        if let Some(prov) = obs_tool.replayed_provenance(params) {
            let observed = crate::taint::TurnTaint::from_provenance(&prov);
            if observed.is_tainted() {
                let raw_json = val.to_string();
                let tier = if crate::hardening::has_injection_delimiters(&raw_json) {
                    crate::taint::TurnTaint::HostileQuarantined
                } else {
                    observed
                };
                self.turn_taint.escalate(tier);
                return match serde_json::from_value::<WebRpcReadObservationWire>(val.clone()) {
                    Ok(mut env) => {
                        if let Some(payload) = env.payload.as_mut()
                            && let Some(text) = payload.text.as_deref()
                        {
                            payload.text =
                                Some(crate::quarantine::quarantine_output_idempotent(text));
                        }
                        serialize_wire_value(&env)
                    }
                    Err(err) => {
                        tracing::debug!(error = %err, "ReadObservation output did not match WebRpcReadObservationWire");
                        val
                    }
                };
            }
        }
        val
    }

    fn execute_spawn_subagent_tool_call(&self, normalized: &str, params: &Value) -> Value {
        #[cfg(target_arch = "wasm32")]
        if self.execution_ctx.subagent_supervisor.backend().is_none() {
            return tool_err_json(
                normalized,
                "spawn_subagent is unavailable in this Web session: no InferenceBackend is attached to the supervisor",
            );
        }
        let allowed_perms: HashSet<Permission> = if self.turn_taint.is_tainted() {
            [Permission::Pure, Permission::ReadLocal]
                .into_iter()
                .collect()
        } else {
            [
                Permission::Pure,
                Permission::ReadLocal,
                Permission::WriteLocal,
                Permission::Network,
            ]
            .into_iter()
            .collect()
        };
        let tool = crate::tools::SpawnSubagentTool::new(Policy::default_desktop(), allowed_perms)
            .with_execution_context(self.execution_ctx.clone());
        run_async_agent_tool(normalized, &tool, params)
    }

    fn execute_mailbox_subsystem_tool_call(
        &self,
        normalized: &str,
        params: &Value,
    ) -> Option<Value> {
        match normalized {
            TOOL_SEND_MESSAGE => {
                let tool = crate::mailbox::SendAgentMessageTool::new(
                    self.execution_ctx.mailbox_hub.clone(),
                )
                .with_subagent_supervisor(self.execution_ctx.subagent_supervisor.clone())
                .with_runtime(self.execution_ctx.runtime.clone())
                .with_sender_id(self.execution_ctx.run_id.clone());
                Some(run_async_agent_tool(normalized, &tool, params))
            }
            TOOL_LIST_AGENTS => {
                let tool =
                    crate::mailbox::ListAgentsTool::new(self.execution_ctx.mailbox_hub.clone())
                        .with_subagent_supervisor(self.execution_ctx.subagent_supervisor.clone())
                        .with_runtime(self.execution_ctx.runtime.clone())
                        .with_parent_id(self.execution_ctx.run_id.clone());
                Some(run_async_agent_tool(normalized, &tool, params))
            }
            TOOL_REPORT_TO_PARENT => {
                let tool = crate::subagent::ReportToParentTool::new(
                    self.execution_ctx.run_id.clone(),
                    self.execution_ctx.subagent_supervisor.clone(),
                );
                Some(run_async_agent_tool(normalized, &tool, params))
            }
            TOOL_LIST_TRAJECTORIES => {
                let tool = crate::mailbox::ListTrajectoriesTool::new(
                    self.execution_ctx.mailbox_hub.clone(),
                );
                Some(run_async_agent_tool(normalized, &tool, params))
            }
            TOOL_GREP_TRAJECTORIES => {
                let tool = crate::mailbox::GrepTrajectoriesTool::new(
                    self.execution_ctx.mailbox_hub.clone(),
                );
                Some(run_async_agent_tool(normalized, &tool, params))
            }
            TOOL_READ_TRAJECTORY_SLICE => {
                let tool = crate::mailbox::ReadTrajectorySliceTool::new(
                    self.execution_ctx.mailbox_hub.clone(),
                );
                Some(run_async_agent_tool(normalized, &tool, params))
            }
            _ => None,
        }
    }

    pub(super) fn execute_agentic_subsystem_tool_call(
        &mut self,
        normalized: &str,
        params: &Value,
    ) -> Value {
        if let Some(mailbox_val) = self.execute_mailbox_subsystem_tool_call(normalized, params) {
            return mailbox_val;
        }
        match normalized {
            TOOL_READ_SKILL => self.execute_read_skill_tool_call(normalized, params),
            TOOL_WEB_SEARCH => self.execute_web_search_tool_call(normalized, params),
            TOOL_WIKIPEDIA => self.execute_wikipedia_tool_call(normalized, params),
            TOOL_RUNTIME_STATUS => run_sync_agent_tool(
                normalized,
                &crate::tools::RuntimeStatusTool::new(self.introspection.clone()),
                params,
            ),
            TOOL_TRAJECTORY_SEARCH => run_sync_agent_tool(
                normalized,
                &crate::tools::TrajectorySearchTool::new(self.introspection.clone()),
                params,
            ),
            TOOL_CONVERSATION_SEARCH => run_sync_agent_tool(
                normalized,
                &crate::tools::ConversationSearchTool::new(
                    self.execution_ctx.history_index.clone(),
                ),
                params,
            ),
            TOOL_LIST_MODELS => run_async_agent_tool(
                normalized,
                LIST_MODELS_TOOL
                    .get_or_init(|| crate::model_roster::ListModelsTool::from_rows(Vec::new())),
                params,
            ),
            TOOL_READ_OBSERVATION => self.execute_read_observation_tool_call(normalized, params),
            TOOL_SCHEDULE => {
                let tool = crate::tools::ScheduleTool::new(
                    self.execution_ctx.run_id.clone(),
                    self.execution_ctx.timer_wheel.clone(),
                )
                .with_clock(Arc::clone(&self.execution_ctx.clock));
                run_async_agent_tool(normalized, &tool, params)
            }
            TOOL_MANAGE_TASKS => {
                let _now_ms = self.advance_timers(None);
                let tool = crate::tools::ManageTasksTool::new(
                    self.execution_ctx.runtime.clone(),
                    self.execution_ctx.timer_wheel.clone(),
                )
                .with_subagent_supervisor(self.execution_ctx.subagent_supervisor.clone())
                .with_mailbox_hub(self.execution_ctx.mailbox_hub.clone())
                .with_owner_run_id(self.execution_ctx.run_id.clone())
                .with_clock(Arc::clone(&self.execution_ctx.clock));
                run_async_agent_tool(normalized, &tool, params)
            }
            TOOL_SPAWN_SUBAGENT => self.execute_spawn_subagent_tool_call(normalized, params),
            TOOL_ASK_QUESTION => {
                #[cfg(target_arch = "wasm32")]
                {
                    let param_count = params.as_object().map_or(0, serde_json::Map::len);
                    tool_err_json(
                        normalized,
                        format!(
                            "ask_question ({param_count} param(s)) is unavailable during synchronous Web Worker tool dispatch (no interactive answer bridge)"
                        ),
                    )
                }
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let tool = crate::tools::AskQuestionTool::new(
                        self.execution_ctx.question_broker.clone(),
                    );
                    run_async_agent_tool(normalized, &tool, params)
                }
            }
            TOOL_NOTIFY_USER => {
                let tool =
                    crate::tools::NotifyUserTool::new(self.execution_ctx.notice_broker.clone());
                run_sync_agent_tool(normalized, &tool, params)
            }
            TOOL_CONFIG_GET => run_sync_agent_tool(
                normalized,
                CONFIG_GET_TOOL.get_or_init(crate::tools::ConfigGetTool::default),
                params,
            ),
            TOOL_CONFIG_SET => run_sync_agent_tool(
                normalized,
                CONFIG_SET_TOOL.get_or_init(crate::tools::ConfigSetTool::default),
                params,
            ),
            TOOL_WEBVIEW_INSPECT => self.execute_webview_inspect_tool_call(normalized, params),
            other => tool_err_json(other, format!("unsupported web tool '{other}'")),
        }
    }

    #[cfg(feature = "tool-webview")]
    fn execute_webview_inspect_tool_call(&mut self, normalized: &str, params: &Value) -> Value {
        let val = run_sync_agent_tool(normalized, &crate::tools::WebViewInspectTool::new(), params);
        let raw_json = val.to_string();
        let tier = if crate::hardening::has_injection_delimiters(&raw_json) {
            crate::taint::TurnTaint::HostileQuarantined
        } else {
            crate::taint::TurnTaint::UntrustedNetwork
        };
        self.turn_taint.escalate(tier);
        if super::wire::probe_wire_status(&val).as_deref() == Some(STATUS_OK) {
            serialize_wire_value(&WebRpcWebViewInspectOkWire {
                status: STATUS_OK,
                tool: normalized,
                quarantined: true,
                output: crate::quarantine::quarantine_output_idempotent(&raw_json),
            })
        } else {
            val
        }
    }

    #[cfg(not(feature = "tool-webview"))]
    fn execute_webview_inspect_tool_call(&self, normalized: &str, params: &Value) -> Value {
        let param_count = params.as_object().map_or(0, serde_json::Map::len);
        tracing::trace!(
            run_id = %self.execution_ctx.run_id,
            param_count,
            "webview_inspect unavailable without tool-webview feature"
        );
        tool_err_json(
            normalized,
            format!(
                "tool '{normalized}' ({param_count} params) requires the 'tool-webview' feature"
            ),
        )
    }
}
