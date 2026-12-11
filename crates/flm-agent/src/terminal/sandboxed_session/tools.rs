//! Extended built-in agent tool handlers and output token sanitization for [`super::WebTerminalSession`].

use flm_box::BoxVfs;
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::{
    DEFAULT_WEB_WORKSPACE_CWD, RPC_KEY_CONTENT, RPC_KEY_DIR_PATH, RPC_KEY_FILE_PATH, RPC_KEY_PATH,
    RPC_KEY_PATTERN, RPC_KEY_QUERY, RPC_KEY_TARGET_FILE, RPC_KEY_TEXT, STATUS_ERROR, STATUS_OK,
    SandboxedCommandBlockResult, WebTerminalSession, extract_str_param, extract_str_param_or_empty,
    wire::{
        BatchToolResultWire, DeniedPlanModeWire, FindFilesOkWire, FsCopyOkWire, FsDeleteOkWire,
        FsStatMissingWire, FsStatOkWire, PathToolErrorWire, PlanModeToggleWire,
        TaintGateDeniedWire, ToolErrorWire, empty_json_object, probe_wire_status,
        serialize_wire_value, wrap_tool_ok_envelope_wire,
    },
};
use crate::Tool;

#[derive(serde::Serialize)]
struct BytesWrittenWithDiffWire<'a> {
    status: &'static str,
    tool: &'a str,
    path: &'a str,
    bytes_written: usize,
    visualization: crate::tools::visualization::ToolVisualizationPayload,
}

fn build_file_diff_visualization(
    path: &str,
    before: &str,
    after: &str,
) -> crate::tools::visualization::ToolVisualizationPayload {
    let clean = path
        .trim()
        .strip_prefix("opfs://workspace/")
        .or_else(|| path.trim().strip_prefix("/workspace/"))
        .unwrap_or_else(|| path.trim())
        .trim_start_matches('/');
    let display = if clean.is_empty() { path } else { clean };
    let unified = flm_vcs::generate_unified_diff(display, before, after);
    crate::tools::visualization::ToolVisualizationPayload::FileDiff(
        crate::tools::visualization::FileDiffPayload::from_snapshots(
            display, before, after, unified,
        ),
    )
}

const TOOL_APPLY_PATCH: &str = "apply_patch";
const TOOL_FIND_FILES: &str = "find_files";
const TOOL_GLOB: &str = "glob";
const TOOL_FS_STAT: &str = "fs_stat";
const TOOL_FS_COPY: &str = "fs_copy";
const TOOL_FS_DELETE: &str = "fs_delete";
const TOOL_FS_MOVE: &str = "fs_move";
const TOOL_VCS_STATUS: &str = "vcs_status";
const TOOL_VCS_DIFF: &str = "vcs_diff";
const TOOL_VCS_LOG: &str = "vcs_log";
const TOOL_VCS_BLAME: &str = "vcs_blame";
const TOOL_VCS_RESTORE: &str = "vcs_restore";
const TOOL_CALCULATOR: &str = "calculator";
const TOOL_CLOCK: &str = "clock";
const TOOL_RANDOM: &str = "random";
const TOOL_TODOWRITE: &str = "todowrite";
const TOOL_TODOREAD: &str = "todoread";
const TOOL_MEMORY_PUT: &str = "memory_put";
const TOOL_MEMORY_GET: &str = "memory_get";
const TOOL_MEMORY_SEARCH: &str = "memory_search";
const TOOL_BOOKMARK_ADD: &str = "bookmark_add";
const TOOL_BOOKMARK_REMOVE: &str = "bookmark_remove";
const TOOL_BOOKMARK_LIST: &str = "bookmark_list";
const TOOL_PLAN_ENTER: &str = "plan_enter";
const TOOL_PLAN_EXIT: &str = "plan_exit";
const TOOL_DISCOVER_TOOLS: &str = "discover_tools";
const TOOL_BATCH: &str = "batch";
const TOOL_BATCH_TOOLS: &str = "batch_tools";
const MAX_BATCH_RECURSION_DEPTH: usize = 1;
const MAX_BATCH_FAN_OUT: usize = 32;

const RPC_KEY_PATCH: &str = "patch";
const RPC_KEY_DIFF: &str = "diff";
const RPC_KEY_GLOB: &str = "glob";
const RPC_KEY_SRC: &str = "src";
const RPC_KEY_FROM: &str = "from";
const RPC_KEY_SOURCE: &str = "source";
const RPC_KEY_DST: &str = "dst";
const RPC_KEY_TO: &str = "to";
const RPC_KEY_DESTINATION: &str = "destination";
const RPC_KEY_TARGET: &str = "target";

#[derive(Deserialize)]
struct MultieditEditItemWire {
    #[serde(default)]
    old_string: Option<String>,
    #[serde(default)]
    old_text: Option<String>,
    #[serde(default)]
    target_content: Option<String>,
    #[serde(default)]
    new_string: Option<String>,
    #[serde(default)]
    new_text: Option<String>,
    #[serde(default)]
    replacement_content: Option<String>,
    #[serde(default)]
    content: Option<String>,
}

impl MultieditEditItemWire {
    fn into_pair(self) -> (String, String) {
        let old = self
            .old_string
            .as_deref()
            .or(self.old_text.as_deref())
            .or(self.target_content.as_deref())
            .unwrap_or("")
            .to_owned();
        let new = self
            .new_string
            .as_deref()
            .or(self.new_text.as_deref())
            .or(self.replacement_content.as_deref())
            .or(self.content.as_deref())
            .unwrap_or("")
            .to_owned();
        (old, new)
    }
}

#[derive(Deserialize)]
struct MultieditToolParamsWire {
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    file_path: Option<String>,
    #[serde(default)]
    target_file: Option<String>,
    #[serde(default)]
    edits: Option<Vec<MultieditEditItemWire>>,
}

impl MultieditToolParamsWire {
    fn resolved_path(&self) -> String {
        self.path
            .as_deref()
            .or(self.file_path.as_deref())
            .or(self.target_file.as_deref())
            .unwrap_or("")
            .to_owned()
    }
}

#[derive(Deserialize)]
struct BatchInvocationItemWire {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    tool: Option<String>,
    #[serde(default)]
    tool_name: Option<String>,
    #[serde(default)]
    arguments: Option<Value>,
    #[serde(default)]
    args: Option<Value>,
    #[serde(default)]
    params: Option<Value>,
}

impl BatchInvocationItemWire {
    fn resolved_tool_name(&self) -> &str {
        self.name
            .as_deref()
            .or(self.tool.as_deref())
            .or(self.tool_name.as_deref())
            .unwrap_or("")
    }

    fn resolved_params(self) -> Value {
        self.arguments
            .or(self.args)
            .or(self.params)
            .unwrap_or_else(empty_json_object)
    }
}

#[derive(Deserialize)]
struct BatchToolParamsWire {
    #[serde(default)]
    invocations: Option<Vec<BatchInvocationItemWire>>,
    #[serde(default)]
    calls: Option<Vec<BatchInvocationItemWire>>,
    #[serde(default)]
    tools: Option<Vec<BatchInvocationItemWire>>,
}

impl BatchToolParamsWire {
    fn into_calls(self) -> Option<Vec<BatchInvocationItemWire>> {
        self.invocations.or(self.calls).or(self.tools)
    }
}

thread_local! {
    static SANDBOX_BATCH_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

struct BatchDepthGuard;

impl BatchDepthGuard {
    fn try_enter() -> Option<Self> {
        SANDBOX_BATCH_DEPTH.with(|depth| {
            let current = depth.get();
            if current >= MAX_BATCH_RECURSION_DEPTH {
                None
            } else {
                depth.set(current.saturating_add(1));
                Some(Self)
            }
        })
    }
}

impl Drop for BatchDepthGuard {
    fn drop(&mut self) {
        SANDBOX_BATCH_DEPTH.with(|depth| {
            depth.set(depth.get().saturating_sub(1));
        });
    }
}

static CALCULATOR_TOOL: std::sync::OnceLock<crate::tools::CalculatorTool> =
    std::sync::OnceLock::new();
static CLOCK_TOOL: std::sync::OnceLock<crate::tools::ClockTool> = std::sync::OnceLock::new();
static RANDOM_TOOL: std::sync::OnceLock<crate::tools::RandomTool> = std::sync::OnceLock::new();

/// Recursively neutralizes LLM control and role delimiters (`<|im_start|>`, `<tool_call>`, etc.)
/// across all string values in a tool output JSON payload, preserving already-quarantined envelopes.
#[must_use]
pub(super) fn sanitize_tool_result_value(val: Value) -> Value {
    match val {
        Value::String(s) => {
            if crate::quarantine::is_quarantined_output(&s) {
                Value::String(s)
            } else {
                Value::String(crate::quarantine::neutralize_delimiter_rules(&s))
            }
        }
        Value::Array(items) => {
            Value::Array(items.into_iter().map(sanitize_tool_result_value).collect())
        }
        Value::Object(map) => Value::Object(
            map.into_iter()
                .map(|(k, v)| (k, sanitize_tool_result_value(v)))
                .collect(),
        ),
        other => other,
    }
}

#[must_use]
pub(super) fn is_denied_in_plan_mode(normalized: &str) -> bool {
    matches!(
        normalized,
        "write_file"
            | "file_write"
            | "workspace_write_file"
            | "edit_file"
            | "multiedit"
            | "apply_patch"
            | "fs_copy"
            | "fs_delete"
            | "fs_move"
            | "vcs_restore"
            | "shell"
            | "bash"
            | "flm_box"
            | "terminal_exec"
            | "python"
            | "run_script"
            | "monty_repl"
            | "config_set"
            | "schedule"
            | "spawn_subagent"
            | "send_message"
    )
}

#[must_use]
pub(super) fn denied_in_plan_mode_json(normalized: &str) -> Value {
    serialize_wire_value(&DeniedPlanModeWire {
        status: STATUS_ERROR,
        tool: normalized,
        code: crate::tool::TOOL_ERR_DENIED_IN_PLAN_MODE,
        error: format!(
            "tool '{normalized}' denied in PlanReadOnly mode: exit plan mode via plan_exit before mutating workspace state"
        ),
    })
}

fn resolve_taint_gate_permission(
    taint: crate::taint::TurnTaint,
    normalized: &str,
    params: &Value,
) -> Option<crate::Permission> {
    let is_hostile = taint == crate::taint::TurnTaint::HostileQuarantined;
    match normalized {
        "config_set" => Some(crate::Permission::ConfigWrite),
        "spawn_subagent" => Some(crate::Permission::Pure),
        "shell" | "bash" | "flm_box" | "terminal_exec" | "python" | "run_script" | "monty_repl" => {
            Some(crate::Permission::Dangerous)
        }
        "web_search" | "webview_inspect" => Some(crate::Permission::Network),
        "wikipedia" => is_hostile.then_some(crate::Permission::Network),
        "write_file"
        | "file_write"
        | "workspace_write_file"
        | "edit_file"
        | "multiedit"
        | "apply_patch"
        | "fs_copy"
        | "fs_delete"
        | "fs_move"
        | "vcs_restore"
        | "memory_put"
        | "schedule"
        | "send_message" => Some(crate::Permission::WriteLocal),
        "manage_tasks" => {
            let is_read_only = matches!(
                extract_str_param(params, &["action"])
                    .as_deref()
                    .map(str::trim),
                Some("list" | "status")
            );
            (!is_read_only).then_some(crate::Permission::WriteLocal)
        }
        _ => None,
    }
}

fn format_applet_output_tool_result(
    tool: &str,
    output: &flm_box::CommandOutput,
    cwd: &std::path::Path,
) -> Value {
    let combined = if output.stderr.is_empty() {
        output.stdout.clone()
    } else if output.stdout.is_empty() {
        output.stderr.clone()
    } else {
        format!("{}\n{}", output.stdout, output.stderr)
    };
    let typed = SandboxedCommandBlockResult {
        status: if output.exit_code == 0 {
            STATUS_OK.to_owned()
        } else {
            STATUS_ERROR.to_owned()
        },
        tool: tool.to_owned(),
        exit_code: output.exit_code,
        stdout: output.stdout.clone(),
        stderr: output.stderr.clone(),
        output: combined,
        cwd: cwd.to_string_lossy().into_owned(),
    };
    serialize_wire_value(&typed)
}

impl WebTerminalSession {
    pub(super) fn check_taint_gate(&self, normalized: &str, params: &Value) -> Option<Value> {
        if !self.turn_taint.is_tainted() {
            return None;
        }
        let permission = resolve_taint_gate_permission(self.turn_taint, normalized, params)?;
        if !self
            .turn_taint
            .is_headless_tool_call_with_args_allowed(normalized, permission, params)
        {
            return Some(serialize_wire_value(&TaintGateDeniedWire {
                status: STATUS_ERROR,
                tool: normalized,
                code: crate::tool::TOOL_ERR_PERMISSION_DENIED,
                taint: format!("{:?}", self.turn_taint),
                error: format!(
                    "tool '{normalized}' denied under active Biba taint ({:?})",
                    self.turn_taint
                ),
            }));
        }
        None
    }

    fn exec_applet_direct(
        &self,
        applet: &str,
        args: &[String],
        stdin: Option<&str>,
    ) -> Result<flm_box::CommandOutput, flm_box::BoxError> {
        let mut env = self.flm_box.env().clone();
        if let Some(input) = stdin {
            input.clone_into(&mut env.stdin);
        }
        let output = if applet == "grep" {
            if !env.is_applet_enabled(applet) {
                return Err(flm_box::BoxError::PermissionDenied {
                    path: applet.to_owned(),
                    reason: format!(
                        "applet '{applet}' is disabled in {:?} mode (sandboxed={})",
                        env.platform_profile, env.sandboxed
                    ),
                });
            }
            flm_box::applet_grep_enhanced(args, self.flm_box.box_vfs(), &env)?
        } else {
            flm_box::execute_applet(applet, args, self.flm_box.box_vfs(), &mut env)?
        };
        let (stdout, _, _) = flm_box::elide_middle_output(&output.stdout, env.max_output_bytes);
        let (stderr, _, _) = flm_box::elide_middle_output(&output.stderr, env.max_output_bytes);
        Ok(flm_box::CommandOutput {
            stdout,
            stderr,
            exit_code: output.exit_code,
        })
    }
    pub(super) fn execute_multiedit_tool_call(
        &mut self,
        normalized: &str,
        params: &Value,
    ) -> Value {
        let parsed: MultieditToolParamsWire = match serde_json::from_value(params.clone()) {
            Ok(p) => p,
            Err(_err) => MultieditToolParamsWire {
                path: None,
                file_path: None,
                target_file: None,
                edits: None,
            },
        };
        let path = parsed.resolved_path();
        let Some(edits) = parsed.edits else {
            return serialize_wire_value(&PathToolErrorWire {
                status: STATUS_ERROR,
                tool: normalized,
                path: &path,
                error: "missing 'edits' array for multiedit",
            });
        };
        let parsed_edits: Vec<(String, String)> = edits
            .into_iter()
            .map(MultieditEditItemWire::into_pair)
            .collect();
        let before_content = match self.read_file_utf8(&path) {
            Ok(content) => content,
            Err(err) => {
                tracing::debug!(path = %path, error = %err, "pre-multiedit read returned empty baseline");
                String::new()
            }
        };
        match self.apply_text_edits(&path, &parsed_edits) {
            Ok(bytes_written) => {
                let after_content = match self.read_file_utf8(&path) {
                    Ok(content) => content,
                    Err(err) => {
                        tracing::debug!(path = %path, error = %err, "post-multiedit read failed for diff preview");
                        String::new()
                    }
                };
                serialize_wire_value(&BytesWrittenWithDiffWire {
                    status: STATUS_OK,
                    tool: normalized,
                    path: &path,
                    bytes_written,
                    visualization: build_file_diff_visualization(
                        &path,
                        &before_content,
                        &after_content,
                    ),
                })
            }
            Err(err) => serialize_wire_value(&PathToolErrorWire {
                status: STATUS_ERROR,
                tool: normalized,
                path: &path,
                error: &err,
            }),
        }
    }

    pub(super) fn execute_grep_tool_call(&self, normalized: &str, params: &Value) -> Value {
        let pattern = extract_str_param_or_empty(params, &[RPC_KEY_PATTERN, RPC_KEY_QUERY]);
        let path = extract_str_param(params, &[RPC_KEY_PATH, RPC_KEY_DIR_PATH])
            .unwrap_or_else(|| DEFAULT_WEB_WORKSPACE_CWD.to_owned());
        let norm_path = match self.resolve_workspace_path(&path) {
            Ok(p) => p,
            Err(err) => {
                return tool_err_json(normalized, err);
            }
        };
        let args = [
            "-rn".to_owned(),
            "-e".to_owned(),
            pattern,
            "--".to_owned(),
            norm_path,
        ];
        match self.exec_applet_direct("grep", &args, None) {
            Ok(output) => format_applet_output_tool_result(normalized, &output, self.cwd()),
            Err(err) => tool_err_json(normalized, err.to_string()),
        }
    }

    pub(super) fn execute_extended_tool_call(&mut self, normalized: &str, params: &Value) -> Value {
        match normalized {
            TOOL_APPLY_PATCH => self.execute_apply_patch_tool_call(normalized, params),
            TOOL_FIND_FILES | TOOL_GLOB => self.execute_find_files_tool_call(normalized, params),
            TOOL_FS_STAT => self.execute_fs_stat_tool_call(normalized, params),
            TOOL_FS_COPY => self.execute_fs_copy_tool_call(normalized, params),
            TOOL_FS_DELETE => self.execute_fs_delete_tool_call(normalized, params),
            TOOL_FS_MOVE => self.execute_fs_move_tool_call(normalized, params),
            TOOL_VCS_STATUS => self.execute_vcs_applet_tool_call(normalized, &["status"]),
            TOOL_VCS_DIFF => self.execute_vcs_applet_tool_call(normalized, &["diff"]),
            TOOL_VCS_LOG => self.execute_vcs_applet_tool_call(normalized, &["log"]),
            TOOL_VCS_BLAME => {
                let raw = extract_str_param_or_empty(
                    params,
                    &[RPC_KEY_PATH, RPC_KEY_FILE_PATH, RPC_KEY_TARGET_FILE],
                );
                match self.resolve_workspace_path(&raw) {
                    Ok(p) => {
                        self.execute_vcs_applet_tool_call(normalized, &["file", "annotate", &p])
                    }
                    Err(err) => tool_err_json(normalized, err),
                }
            }
            TOOL_VCS_RESTORE => {
                let raw = extract_str_param_or_empty(
                    params,
                    &[RPC_KEY_PATH, RPC_KEY_FILE_PATH, RPC_KEY_TARGET_FILE],
                );
                match self.resolve_workspace_path(&raw) {
                    Ok(p) => self.execute_vcs_applet_tool_call(normalized, &["restore", &p]),
                    Err(err) => tool_err_json(normalized, err),
                }
            }
            TOOL_CALCULATOR => run_sync_agent_tool(
                normalized,
                CALCULATOR_TOOL.get_or_init(crate::tools::CalculatorTool::new),
                params,
            ),
            TOOL_CLOCK => run_sync_agent_tool(
                normalized,
                CLOCK_TOOL.get_or_init(crate::tools::ClockTool::new),
                params,
            ),
            TOOL_RANDOM => run_sync_agent_tool(
                normalized,
                RANDOM_TOOL.get_or_init(crate::tools::RandomTool::new),
                params,
            ),
            TOOL_TODOWRITE => run_sync_agent_tool(
                normalized,
                &crate::tools::TodoWriteTool::new(self.todo_store.clone()),
                params,
            ),
            TOOL_TODOREAD => run_sync_agent_tool(
                normalized,
                &crate::tools::TodoReadTool::new(self.todo_store.clone()),
                params,
            ),
            TOOL_MEMORY_PUT => run_sync_agent_tool(
                normalized,
                &crate::tools::MemoryPutTool::new(self.memory_store.clone()),
                params,
            ),
            TOOL_MEMORY_GET => run_sync_agent_tool(
                normalized,
                &crate::tools::MemoryGetTool::new(self.memory_store.clone()),
                params,
            ),
            TOOL_MEMORY_SEARCH => run_sync_agent_tool(
                normalized,
                &crate::tools::MemorySearchTool::new(self.memory_store.clone()),
                params,
            ),
            TOOL_BOOKMARK_ADD => run_sync_agent_tool(
                normalized,
                &crate::bookmarks::BookmarkAddTool::new(self.bookmark_store.clone()),
                params,
            ),
            TOOL_BOOKMARK_REMOVE => run_sync_agent_tool(
                normalized,
                &crate::bookmarks::BookmarkRemoveTool::new(self.bookmark_store.clone()),
                params,
            ),
            TOOL_BOOKMARK_LIST => run_sync_agent_tool(
                normalized,
                &crate::bookmarks::BookmarkListTool::new(self.bookmark_store.clone()),
                params,
            ),
            TOOL_PLAN_ENTER => {
                self.plan_mode_enabled = true;
                serialize_wire_value(&PlanModeToggleWire {
                    status: STATUS_OK,
                    tool: normalized,
                    plan_mode: true,
                })
            }
            TOOL_PLAN_EXIT => {
                self.plan_mode_enabled = false;
                serialize_wire_value(&PlanModeToggleWire {
                    status: STATUS_OK,
                    tool: normalized,
                    plan_mode: false,
                })
            }
            TOOL_DISCOVER_TOOLS => run_sync_agent_tool(
                normalized,
                &crate::tools::DiscoverToolsTool::new(self.tool_group_state.clone()),
                params,
            ),
            TOOL_BATCH | TOOL_BATCH_TOOLS => self.execute_batch_tool_call(normalized, params),
            other => self.execute_agentic_subsystem_tool_call(other, params),
        }
    }

    fn execute_apply_patch_tool_call(&mut self, normalized: &str, params: &Value) -> Value {
        let raw_path = extract_str_param_or_empty(
            params,
            &[RPC_KEY_PATH, RPC_KEY_FILE_PATH, RPC_KEY_TARGET_FILE],
        );
        let patch_text =
            extract_str_param_or_empty(params, &[RPC_KEY_PATCH, RPC_KEY_DIFF, RPC_KEY_CONTENT]);
        let norm_path = match self.resolve_workspace_path(&raw_path) {
            Ok(p) => p,
            Err(err) => return tool_err_json(normalized, err),
        };
        let before_content = match self.read_file_utf8(&norm_path) {
            Ok(content) => content,
            Err(err) => {
                tracing::debug!(path = %norm_path, error = %err, "pre-patch read returned empty baseline");
                String::new()
            }
        };
        let exec_res =
            self.exec_applet_direct("patch", std::slice::from_ref(&norm_path), Some(&patch_text));
        match exec_res {
            Ok(output) if output.exit_code == 0 => {
                if self.turn_taint.is_tainted() {
                    self.tainted_vfs_paths.insert(norm_path.clone());
                }
                let after_content = match self.read_file_utf8(&norm_path) {
                    Ok(content) => content,
                    Err(err) => {
                        tracing::debug!(path = %norm_path, error = %err, "post-patch read failed for diff preview");
                        String::new()
                    }
                };
                serialize_wire_value(&BytesWrittenWithDiffWire {
                    status: STATUS_OK,
                    tool: normalized,
                    path: &raw_path,
                    bytes_written: after_content.len(),
                    visualization: build_file_diff_visualization(
                        &raw_path,
                        &before_content,
                        &after_content,
                    ),
                })
            }
            Ok(output) => tool_err_json(
                normalized,
                format!("{}{}", output.stdout, output.stderr)
                    .trim()
                    .to_owned(),
            ),
            Err(err) => tool_err_json(normalized, err.to_string()),
        }
    }

    fn execute_find_files_tool_call(&self, normalized: &str, params: &Value) -> Value {
        let pattern = extract_str_param(
            params,
            &[RPC_KEY_PATTERN, RPC_KEY_QUERY, RPC_KEY_GLOB, RPC_KEY_TEXT],
        )
        .unwrap_or_else(|| "*".to_owned());
        let base_raw = extract_str_param(params, &[RPC_KEY_PATH, RPC_KEY_DIR_PATH])
            .unwrap_or_else(|| DEFAULT_WEB_WORKSPACE_CWD.to_owned());
        let norm_base = match self.resolve_workspace_path(&base_raw) {
            Ok(p) => p,
            Err(err) => return tool_err_json(normalized, err),
        };
        let mut matches = Vec::new();
        collect_vfs_files_matching(self.flm_box.vfs(), &norm_base, "", &pattern, &mut matches);
        matches.sort();
        let count = matches.len();
        serialize_wire_value(&FindFilesOkWire {
            status: STATUS_OK,
            tool: normalized,
            path: norm_base,
            files: matches,
            count,
        })
    }

    fn execute_fs_stat_tool_call(&self, normalized: &str, params: &Value) -> Value {
        let raw_path = extract_str_param_or_empty(
            params,
            &[RPC_KEY_PATH, RPC_KEY_FILE_PATH, RPC_KEY_TARGET_FILE],
        );
        let norm_path = match self.resolve_workspace_path(&raw_path) {
            Ok(p) => p,
            Err(err) => return tool_err_json(normalized, err),
        };
        let vfs = self.flm_box.vfs();
        if !vfs.exists(&norm_path) {
            return serialize_wire_value(&FsStatMissingWire {
                status: STATUS_ERROR,
                tool: normalized,
                path: norm_path,
                exists: false,
                error: format!("path not found: '{raw_path}'"),
            });
        }
        let is_dir = vfs.is_dir(&norm_path);
        let (size_bytes, sha256_hex) = if is_dir {
            (0usize, String::new())
        } else {
            match vfs.read_file(&norm_path) {
                Ok(bytes) => {
                    let mut hasher = Sha256::new();
                    hasher.update(&bytes);
                    let digest = hex::encode(hasher.finalize());
                    (bytes.len(), digest)
                }
                Err(err) => return tool_err_json(normalized, err.to_string()),
            }
        };
        serialize_wire_value(&FsStatOkWire {
            status: STATUS_OK,
            tool: normalized,
            path: norm_path,
            exists: true,
            is_dir,
            size_bytes,
            sha256: sha256_hex,
        })
    }

    fn resolve_src_and_dst_paths(&self, params: &Value) -> Result<(String, String), String> {
        let src_raw = extract_str_param_or_empty(
            params,
            &[
                "from_path",
                RPC_KEY_SRC,
                RPC_KEY_FROM,
                RPC_KEY_SOURCE,
                RPC_KEY_PATH,
            ],
        );
        let dst_raw = extract_str_param_or_empty(
            params,
            &[
                "to_path",
                RPC_KEY_DST,
                RPC_KEY_TO,
                RPC_KEY_DESTINATION,
                RPC_KEY_TARGET,
            ],
        );
        let src_norm = self.resolve_workspace_path(&src_raw)?;
        let dst_norm = self.resolve_workspace_path(&dst_raw)?;
        Ok((src_norm, dst_norm))
    }

    fn execute_fs_copy_tool_call(&mut self, normalized: &str, params: &Value) -> Value {
        let (src_norm, dst_norm) = match self.resolve_src_and_dst_paths(params) {
            Ok(pair) => pair,
            Err(err) => return tool_err_json(normalized, err),
        };
        let vfs = self.flm_box.vfs();
        let bytes = match vfs.read_file(&src_norm) {
            Ok(b) => b,
            Err(err) => return tool_err_json(normalized, err.to_string()),
        };
        if let Err(err) = vfs.write_file(&dst_norm, &bytes) {
            return tool_err_json(normalized, err.to_string());
        }
        if self.turn_taint.is_tainted() || self.tainted_vfs_paths.contains(&src_norm) {
            self.tainted_vfs_paths.insert(dst_norm.clone());
        }
        serialize_wire_value(&FsCopyOkWire {
            status: STATUS_OK,
            tool: normalized,
            src: src_norm,
            dst: dst_norm,
            bytes_copied: bytes.len(),
        })
    }

    fn execute_fs_delete_tool_call(&mut self, normalized: &str, params: &Value) -> Value {
        let raw_path = extract_str_param_or_empty(
            params,
            &[RPC_KEY_PATH, RPC_KEY_FILE_PATH, RPC_KEY_TARGET_FILE],
        );
        let norm_path = match self.resolve_workspace_path(&raw_path) {
            Ok(p) => p,
            Err(err) => return tool_err_json(normalized, err),
        };
        if norm_path == DEFAULT_WEB_WORKSPACE_CWD {
            return tool_err_json(normalized, "refusing to delete workspace root '/workspace'");
        }
        let vfs = self.flm_box.vfs();
        let res = if vfs.is_dir(&norm_path) {
            vfs.remove_dir_all(&norm_path)
        } else {
            vfs.remove_file(&norm_path)
        };
        match res {
            Ok(()) => {
                self.tainted_vfs_paths.remove(&norm_path);
                serialize_wire_value(&FsDeleteOkWire {
                    status: STATUS_OK,
                    tool: normalized,
                    path: norm_path,
                    deleted: true,
                })
            }
            Err(err) => tool_err_json(normalized, err.to_string()),
        }
    }

    fn execute_fs_move_tool_call(&mut self, normalized: &str, params: &Value) -> Value {
        let (src_norm, _dst_norm) = match self.resolve_src_and_dst_paths(params) {
            Ok(pair) => pair,
            Err(err) => return tool_err_json(normalized, err),
        };
        let copy_res = self.execute_fs_copy_tool_call(normalized, params);
        if probe_wire_status(&copy_res).as_deref() != Some(STATUS_OK) {
            return copy_res;
        }
        if let Err(err) = self.flm_box.vfs().remove_file(&src_norm) {
            return tool_err_json(normalized, err.to_string());
        }
        self.tainted_vfs_paths.remove(&src_norm);
        copy_res
    }

    fn execute_vcs_applet_tool_call(&self, normalized: &str, args: &[&str]) -> Value {
        let owned_args: Vec<String> = args.iter().map(|arg| (*arg).to_owned()).collect();
        match self.exec_applet_direct(flm_box::APPLET_JJ, &owned_args, None) {
            Ok(output) => format_applet_output_tool_result(normalized, &output, self.cwd()),
            Err(err) => tool_err_json(normalized, err.to_string()),
        }
    }

    fn execute_batch_tool_call(&mut self, normalized: &str, params: &Value) -> Value {
        let Some(depth_guard) = BatchDepthGuard::try_enter() else {
            return tool_err_json(
                normalized,
                "recursive batch invocation is not allowed (max depth 1)",
            );
        };
        let parsed: BatchToolParamsWire = match serde_json::from_value(params.clone()) {
            Ok(p) => p,
            Err(err) => {
                tracing::debug!(error = %err, "invalid batch tool arguments");
                drop(depth_guard);
                return tool_err_json(normalized, format!("invalid batch arguments: {err}"));
            }
        };
        let Some(calls) = parsed.into_calls() else {
            drop(depth_guard);
            return tool_err_json(normalized, "missing 'invocations' array for batch tool");
        };
        if calls.len() > MAX_BATCH_FAN_OUT {
            drop(depth_guard);
            return tool_err_json(
                normalized,
                format!(
                    "batch invocation count {} exceeds maximum fan-out of {MAX_BATCH_FAN_OUT}",
                    calls.len()
                ),
            );
        }
        let mut results = Vec::with_capacity(calls.len());
        let mut all_ok = true;
        for item in calls {
            let sub_tool = item.resolved_tool_name().to_owned();
            let sub_normalized = sub_tool.trim().to_ascii_lowercase();
            if sub_normalized == TOOL_BATCH || sub_normalized == TOOL_BATCH_TOOLS {
                all_ok = false;
                results.push(tool_err_json(
                    &sub_normalized,
                    "recursive batch invocation is not allowed",
                ));
                continue;
            }
            let sub_params = item.resolved_params();
            let res = self.execute_tool_call(&sub_tool, &sub_params);
            if probe_wire_status(&res).as_deref() == Some(STATUS_ERROR) {
                all_ok = false;
            }
            results.push(res);
        }
        drop(depth_guard);
        let count = results.len();
        serialize_wire_value(&BatchToolResultWire {
            status: if all_ok { STATUS_OK } else { STATUS_ERROR },
            tool: normalized,
            count,
            results,
        })
    }
}

pub(super) fn run_sync_agent_tool(normalized: &str, tool: &dyn Tool, params: &Value) -> Value {
    match tool.execute_sync(params) {
        Ok(val) => wrap_tool_ok_envelope_wire(normalized, val),
        Err(err) => tool_err_json(normalized, err.to_string()),
    }
}

pub(super) fn tool_err_json(tool: &str, message: impl Into<String>) -> Value {
    serialize_wire_value(&ToolErrorWire {
        status: STATUS_ERROR,
        tool,
        error: message.into(),
    })
}

fn collect_vfs_files_matching(
    vfs: &dyn BoxVfs,
    abs_dir: &str,
    rel_prefix: &str,
    pattern: &str,
    out: &mut Vec<String>,
) {
    let Ok(entries) = vfs.read_dir(abs_dir) else {
        return;
    };
    let clean_pat = pattern.strip_prefix("./").unwrap_or(pattern);
    for entry in entries {
        let rel = if rel_prefix.is_empty() {
            entry.name.clone()
        } else {
            format!("{rel_prefix}/{}", entry.name)
        };
        let child_abs = if abs_dir == "/" {
            format!("/{}", entry.name)
        } else {
            format!("{abs_dir}/{}", entry.name)
        };
        if entry.is_dir() {
            collect_vfs_files_matching(vfs, &child_abs, &rel, clean_pat, out);
        } else if clean_pat == "*"
            || crate::tools::python_stdlib::glob_pattern_matches(clean_pat, &rel, &entry.name)
            || rel.contains(clean_pat)
        {
            out.push(rel);
        }
    }
}
