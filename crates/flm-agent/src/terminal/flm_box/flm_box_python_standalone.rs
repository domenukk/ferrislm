#![forbid(unsafe_code)]
//! Standalone VFS and runtime tool execution for `MontyReplEngine` and `flm-box` Python
//! when no external session tool dispatcher is attached.

use flm_box::{BoxEnv, BoxError, BoxVfs, CommandSafetyPolicy};
use monty_types::{ExcType, MontyException};
use serde::Serialize;

use super::flm_box_python::{box_err_to_monty_exc, resolve_confined_box_path};

const STATUS_OK: &str = "ok";
const STATUS_ERROR: &str = "error";
const DEFAULT_SKILL_WORKSPACE: &str = "/workspace";
const CURRENT_DIR_DOT: &str = ".";
const CURRENT_DIR_SLASH_PREFIX: &str = "./";
const PARENT_DIR_DOTDOT: &str = "..";
const TILDE_CHAR: char = '~';
const PATH_SEP_CHAR: char = '/';
const DEFAULT_GLOB_WILDCARD: &str = "*";
const GLOB_META_CHARS: [char; 3] = ['*', '?', '['];
const PATH_SEP_STR: &str = "/";
const LINE_ONE: usize = 1;

const KEY_PATH: &str = "path";
const KEY_FILE: &str = "file";
const KEY_FILE_PATH: &str = "file_path";
const KEY_DIR: &str = "dir";
const KEY_DIRECTORY: &str = "directory";
const KEY_CONTENT: &str = "content";
const KEY_TEXT: &str = "text";
const KEY_OLD_STRING: &str = "old_string";
const KEY_OLD_STR: &str = "old_str";
const KEY_OLD_TEXT: &str = "old_text";
const KEY_NEW_STRING: &str = "new_string";
const KEY_NEW_STR: &str = "new_str";
const KEY_NEW_TEXT: &str = "new_text";
const KEY_SRC: &str = "src";
const KEY_FROM: &str = "from";
const KEY_SOURCE: &str = "source";
const KEY_DST: &str = "dst";
const KEY_TO: &str = "to";
const KEY_DEST: &str = "dest";
const KEY_DESTINATION: &str = "destination";
const KEY_PATTERN: &str = "pattern";
const KEY_QUERY: &str = "query";
const KEY_START_LINE: &str = "start_line";
const KEY_END_LINE: &str = "end_line";

const VIRTUAL_AGENT_STATUS: &str = "__agent_status";
const VIRTUAL_LLM_MODELS: &str = "__llm_models";
const VIRTUAL_AGENT_SPAWN: &str = "__agent_spawn";
const VIRTUAL_AGENT_CONSULT_ADVISOR: &str = "__agent_consult_advisor";

const UNATTACHED_LLM_CALLS: &[&str] = &[
    "__llm_chat",
    "__llm_generate",
    "__llm_complete",
    "__llm_query",
    "__llm_batch",
    "__llm_embed",
    "__agent_run",
];

#[derive(Serialize)]
struct StandaloneToolErrDto<'a> {
    status: &'static str,
    tool: &'a str,
    error: String,
}

#[derive(Serialize)]
struct StandaloneFileReadDto<'a> {
    status: &'static str,
    tool: &'a str,
    path: String,
    content: String,
    bytes: usize,
}

#[derive(Serialize)]
struct StandaloneFileWriteDto<'a> {
    status: &'static str,
    tool: &'a str,
    path: String,
    bytes_written: usize,
}

#[derive(Serialize)]
struct StandaloneFileEditDto<'a> {
    status: &'static str,
    tool: &'a str,
    path: String,
    replacements: usize,
}

#[derive(Serialize)]
struct StandalonePathActionDto<'a> {
    status: &'static str,
    tool: &'a str,
    path: String,
}

#[derive(Serialize)]
struct StandaloneStatDto<'a> {
    status: &'static str,
    tool: &'a str,
    path: String,
    exists: bool,
    is_dir: bool,
    size_bytes: usize,
}

#[derive(Serialize)]
struct StandaloneDirEntryDto {
    name: String,
    is_dir: bool,
    size_bytes: u64,
}

#[derive(Serialize)]
struct StandaloneListDirDto<'a> {
    status: &'static str,
    tool: &'a str,
    path: String,
    entries: Vec<StandaloneDirEntryDto>,
}

#[derive(Serialize)]
struct StandaloneFindFilesDto<'a> {
    status: &'static str,
    tool: &'a str,
    path: String,
    count: usize,
    files: Vec<String>,
}

#[derive(Serialize)]
struct StandaloneGrepMatchDto {
    path: String,
    line: usize,
    text: String,
}

#[derive(Serialize)]
struct StandaloneGrepDto<'a> {
    status: &'static str,
    tool: &'a str,
    query: String,
    count: usize,
    matches: Vec<StandaloneGrepMatchDto>,
}

#[derive(Serialize)]
struct StandaloneModelsDto<'a> {
    status: &'static str,
    tool: &'a str,
    models: Vec<String>,
}

fn to_wire_value<T: Serialize>(dto: &T) -> serde_json::Value {
    match serde_json::to_value(dto) {
        Ok(val) => val,
        Err(err) => {
            tracing::warn!(error = %err, "failed serializing standalone python tool DTO");
            serde_json::Value::Object(serde_json::Map::new())
        }
    }
}

fn err_value(tool: &str, error: String) -> serde_json::Value {
    to_wire_value(&StandaloneToolErrDto {
        status: STATUS_ERROR,
        tool,
        error,
    })
}

fn str_param<'a>(params: &'a serde_json::Value, key: &str) -> Option<&'a str> {
    params.get(key).and_then(serde_json::Value::as_str)
}

fn str_param_any<'a>(params: &'a serde_json::Value, keys: &[&str]) -> Option<&'a str> {
    keys.iter().find_map(|key| str_param(params, key))
}

fn vfs_err_or_security_exc(
    tool: &str,
    err: &BoxError,
) -> Result<serde_json::Value, MontyException> {
    match err {
        BoxError::SafetyPolicyViolation { .. } | BoxError::PermissionDenied { .. } => {
            Err(box_err_to_monty_exc(err))
        }
        other => Ok(err_value(tool, other.to_string())),
    }
}

fn usize_param(params: &serde_json::Value, key: &str) -> Option<usize> {
    let raw = params.get(key)?.as_u64()?;
    match usize::try_from(raw) {
        Ok(v) => Some(v),
        Err(err) => {
            tracing::debug!(error = %err, key, "line parameter overflowed usize");
            None
        }
    }
}

/// Returns `true` if `name` is a virtual `llm.*`, `agent.*`, `tools.*` meta, or `mobile.*` host function.
pub(super) fn is_virtual_bridge_host_function(name: &str) -> bool {
    matches!(
        name,
        VIRTUAL_AGENT_STATUS
            | VIRTUAL_LLM_MODELS
            | VIRTUAL_AGENT_SPAWN
            | VIRTUAL_AGENT_CONSULT_ADVISOR
            | "__tools_help"
            | "__tools_catalog"
            | "__tools_info"
    ) || UNATTACHED_LLM_CALLS.contains(&name)
        || is_mobile_host_tool(name)
}

/// Maps virtual `__agent_*` / `__llm_models` function names to canonical built-in tool names.
pub(super) fn resolve_canonical_bridge_tool(name: &str) -> Option<&'static str> {
    match name {
        VIRTUAL_AGENT_STATUS => Some(crate::tools::TOOL_NAME_RUNTIME_STATUS),
        VIRTUAL_LLM_MODELS => Some(crate::TOOL_NAME_LIST_MODELS),
        VIRTUAL_AGENT_SPAWN => Some(crate::TOOL_NAME_SPAWN_SUBAGENT),
        VIRTUAL_AGENT_CONSULT_ADVISOR => Some(crate::TOOL_NAME_CONSULT_ADVISOR),
        _ => None,
    }
}

/// Returns a descriptive `RuntimeError` if `name` is an `llm.*`/`agent.run` call needing a mounted backend.
pub(super) fn check_unattached_llm_call(name: &str) -> Option<MontyException> {
    if UNATTACHED_LLM_CALLS.contains(&name) {
        return Some(MontyException::new(
            ExcType::RuntimeError,
            Some(format!(
                "'{name}' requires an active mounted InferenceBackend (not attached to standalone synchronous MontyRepl)"
            )),
        ));
    }
    None
}

/// Resolves a `mobile.*` device bridge target tool name to its `'static` canonical name.
pub(super) fn resolve_mobile_host_tool(name: &str) -> Option<&'static str> {
    crate::tools::device_intents::MOBILE_PYTHON_METHOD_ALIASES
        .iter()
        .find_map(|&(_, target)| (target == name).then_some(target))
}

/// Returns `true` if `name` is a `mobile.*` device bridge target tool name.
pub(super) fn is_mobile_host_tool(name: &str) -> bool {
    resolve_mobile_host_tool(name).is_some()
}

/// Executes a built-in pure, runtime, or VFS-backed tool synchronously without an external dispatcher.
pub(super) fn dispatch_standalone_box_python_tool(
    tool_name: &str,
    params: &serde_json::Value,
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
    safety_policy: Option<&CommandSafetyPolicy>,
) -> Result<serde_json::Value, MontyException> {
    use crate::Tool;
    if let Some(vfs_res) = try_dispatch_vfs_tool(tool_name, params, vfs, env, safety_policy) {
        return vfs_res;
    }
    if tool_name == crate::TOOL_NAME_LIST_MODELS {
        return Ok(to_wire_value(&StandaloneModelsDto {
            status: STATUS_OK,
            tool: tool_name,
            models: Vec::new(),
        }));
    }
    let res = match tool_name {
        "calculator" => crate::tools::CalculatorTool::new().execute_sync(params),
        "clock" => crate::tools::ClockTool::new().execute_sync(params),
        "random" => crate::tools::RandomTool::new().execute_sync(params),
        "read_skill" => crate::tools::ReadSkillTool::with_workspace_root(DEFAULT_SKILL_WORKSPACE)
            .execute_sync(params),
        "discover_tools" => crate::tools::DiscoverToolsTool::default().execute_sync(params),
        "runtime_status" => crate::tools::RuntimeStatusTool::new(
            crate::tools::RuntimeIntrospectionHandle::default(),
        )
        .execute_sync(params),
        other => Err(crate::ToolError::ExecutionFailed {
            name: crate::ToolName::new(other),
            message: format!("tool '{other}' requires an attached session tool dispatcher"),
        }),
    };
    match res {
        Ok(val) => Ok(val),
        Err(err) => Ok(err_value(tool_name, err.to_string())),
    }
}

fn slice_lines(text: &str, start_line: Option<usize>, end_line: Option<usize>) -> String {
    if start_line.is_none() && end_line.is_none() {
        return text.to_owned();
    }
    let lines: Vec<&str> = text.lines().collect();
    let start_idx = match start_line {
        Some(n) => n.max(LINE_ONE).saturating_sub(LINE_ONE).min(lines.len()),
        None => 0,
    };
    let end_idx = match end_line {
        Some(n) => n.min(lines.len()),
        None => lines.len(),
    };
    match lines.get(start_idx..end_idx) {
        Some(slice) => slice.join("\n"),
        None => String::new(),
    }
}

fn try_dispatch_vfs_tool(
    tool_name: &str,
    params: &serde_json::Value,
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
    safety_policy: Option<&CommandSafetyPolicy>,
) -> Option<Result<serde_json::Value, MontyException>> {
    match tool_name {
        "read_file" | "file_read" => {
            Some(exec_vfs_read(tool_name, params, vfs, env, safety_policy))
        }
        "write_file" | "file_write" => {
            Some(exec_vfs_write(tool_name, params, vfs, env, safety_policy))
        }
        "edit_file" => Some(exec_vfs_edit(tool_name, params, vfs, env, safety_policy)),
        "list_dir" => Some(exec_vfs_list_dir(
            tool_name,
            params,
            vfs,
            env,
            safety_policy,
        )),
        "fs_stat" => Some(exec_vfs_stat(tool_name, params, vfs, env, safety_policy)),
        "fs_delete" => Some(exec_vfs_delete(tool_name, params, vfs, env, safety_policy)),
        "fs_copy" | "fs_move" => Some(exec_vfs_copy_or_move(
            tool_name,
            params,
            vfs,
            env,
            safety_policy,
            tool_name == "fs_move",
        )),
        "find_files" | "glob" => Some(exec_vfs_find(tool_name, params, vfs, env, safety_policy)),
        "grep" | "search_files" => Some(exec_vfs_grep(tool_name, params, vfs, env, safety_policy)),
        _ => None,
    }
}

fn exec_vfs_read(
    tool: &str,
    params: &serde_json::Value,
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
    safety_policy: Option<&CommandSafetyPolicy>,
) -> Result<serde_json::Value, MontyException> {
    let Some(raw_path) = str_param_any(params, &[KEY_PATH, KEY_FILE, KEY_FILE_PATH]) else {
        return Ok(err_value(
            tool,
            "missing required 'path' argument".to_owned(),
        ));
    };
    let resolved = resolve_confined_box_path(env, safety_policy, raw_path)?;
    match vfs.read_to_string(&resolved) {
        Ok(full) => {
            let content = slice_lines(
                &full,
                usize_param(params, KEY_START_LINE),
                usize_param(params, KEY_END_LINE),
            );
            let bytes = content.len();
            Ok(to_wire_value(&StandaloneFileReadDto {
                status: STATUS_OK,
                tool,
                path: resolved,
                content,
                bytes,
            }))
        }
        Err(err) => vfs_err_or_security_exc(tool, &err),
    }
}

fn exec_vfs_write(
    tool: &str,
    params: &serde_json::Value,
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
    safety_policy: Option<&CommandSafetyPolicy>,
) -> Result<serde_json::Value, MontyException> {
    let (Some(raw_path), Some(content)) = (
        str_param_any(params, &[KEY_PATH, KEY_FILE, KEY_FILE_PATH]),
        str_param_any(params, &[KEY_CONTENT, KEY_TEXT]),
    ) else {
        return Ok(err_value(
            tool,
            "missing required 'path' or 'content' argument".to_owned(),
        ));
    };
    let resolved = resolve_confined_box_path(env, safety_policy, raw_path)?;
    match vfs.write_file(&resolved, content.as_bytes()) {
        Ok(()) => Ok(to_wire_value(&StandaloneFileWriteDto {
            status: STATUS_OK,
            tool,
            path: resolved,
            bytes_written: content.len(),
        })),
        Err(err) => vfs_err_or_security_exc(tool, &err),
    }
}

fn exec_vfs_edit(
    tool: &str,
    params: &serde_json::Value,
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
    safety_policy: Option<&CommandSafetyPolicy>,
) -> Result<serde_json::Value, MontyException> {
    let (Some(raw_path), Some(old_s), Some(new_s)) = (
        str_param_any(params, &[KEY_PATH, KEY_FILE, KEY_FILE_PATH]),
        str_param_any(params, &[KEY_OLD_STRING, KEY_OLD_STR, KEY_OLD_TEXT]),
        str_param_any(params, &[KEY_NEW_STRING, KEY_NEW_STR, KEY_NEW_TEXT]),
    ) else {
        return Ok(err_value(
            tool,
            "missing required 'path', 'old_string', or 'new_string' argument".to_owned(),
        ));
    };
    let resolved = resolve_confined_box_path(env, safety_policy, raw_path)?;
    let existing = match vfs.read_to_string(&resolved) {
        Ok(s) => s,
        Err(err) => return vfs_err_or_security_exc(tool, &err),
    };
    if !existing.contains(old_s) {
        return Ok(err_value(
            tool,
            format!("old_string not found in '{resolved}'"),
        ));
    }
    let updated = existing.replacen(old_s, new_s, LINE_ONE);
    match vfs.write_file(&resolved, updated.as_bytes()) {
        Ok(()) => Ok(to_wire_value(&StandaloneFileEditDto {
            status: STATUS_OK,
            tool,
            path: resolved,
            replacements: LINE_ONE,
        })),
        Err(err) => vfs_err_or_security_exc(tool, &err),
    }
}

fn exec_vfs_list_dir(
    tool: &str,
    params: &serde_json::Value,
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
    safety_policy: Option<&CommandSafetyPolicy>,
) -> Result<serde_json::Value, MontyException> {
    let raw_path = match str_param_any(params, &[KEY_PATH, KEY_DIR, KEY_DIRECTORY]) {
        Some(p) if !p.is_empty() => p,
        _ => CURRENT_DIR_DOT,
    };
    let resolved = resolve_confined_box_path(env, safety_policy, raw_path)?;
    match vfs.list_dir(&resolved) {
        Ok(list) => {
            let entries = list
                .into_iter()
                .map(|e| {
                    let is_dir = e.is_dir();
                    StandaloneDirEntryDto {
                        name: e.name,
                        is_dir,
                        size_bytes: e.size_bytes,
                    }
                })
                .collect();
            Ok(to_wire_value(&StandaloneListDirDto {
                status: STATUS_OK,
                tool,
                path: resolved,
                entries,
            }))
        }
        Err(err) => vfs_err_or_security_exc(tool, &err),
    }
}

fn exec_vfs_stat(
    tool: &str,
    params: &serde_json::Value,
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
    safety_policy: Option<&CommandSafetyPolicy>,
) -> Result<serde_json::Value, MontyException> {
    let Some(raw_path) = str_param_any(params, &[KEY_PATH, KEY_FILE, KEY_FILE_PATH]) else {
        return Ok(err_value(
            tool,
            "missing required 'path' argument".to_owned(),
        ));
    };
    let resolved = resolve_confined_box_path(env, safety_policy, raw_path)?;
    let exists = vfs.exists(&resolved);
    let is_dir = exists && vfs.is_dir(&resolved);
    let size_bytes = if exists && !is_dir {
        match vfs.read_file(&resolved) {
            Ok(b) => b.len(),
            Err(err) => {
                tracing::debug!(error = %err, path = %resolved, "stat size read note");
                0
            }
        }
    } else {
        0
    };
    Ok(to_wire_value(&StandaloneStatDto {
        status: STATUS_OK,
        tool,
        path: resolved,
        exists,
        is_dir,
        size_bytes,
    }))
}

fn exec_vfs_delete(
    tool: &str,
    params: &serde_json::Value,
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
    safety_policy: Option<&CommandSafetyPolicy>,
) -> Result<serde_json::Value, MontyException> {
    let Some(raw_path) = str_param_any(params, &[KEY_PATH, KEY_FILE, KEY_FILE_PATH]) else {
        return Ok(err_value(
            tool,
            "missing required 'path' argument".to_owned(),
        ));
    };
    let resolved = resolve_confined_box_path(env, safety_policy, raw_path)?;
    let op = if vfs.is_dir(&resolved) {
        vfs.remove_dir_all(&resolved)
    } else {
        vfs.remove_file(&resolved)
    };
    match op {
        Ok(()) => Ok(to_wire_value(&StandalonePathActionDto {
            status: STATUS_OK,
            tool,
            path: resolved,
        })),
        Err(err) => vfs_err_or_security_exc(tool, &err),
    }
}

fn exec_vfs_copy_or_move(
    tool: &str,
    params: &serde_json::Value,
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
    safety_policy: Option<&CommandSafetyPolicy>,
    remove_src: bool,
) -> Result<serde_json::Value, MontyException> {
    let (Some(src), Some(dst)) = (
        str_param_any(params, &[KEY_SRC, KEY_FROM, KEY_SOURCE]),
        str_param_any(params, &[KEY_DST, KEY_TO, KEY_DEST, KEY_DESTINATION]),
    ) else {
        return Ok(err_value(
            tool,
            "missing required 'src' or 'dst' argument".to_owned(),
        ));
    };
    let src_res = resolve_confined_box_path(env, safety_policy, src)?;
    let dst_res = resolve_confined_box_path(env, safety_policy, dst)?;
    let bytes = match vfs.read_file(&src_res) {
        Ok(b) => b,
        Err(err) => return vfs_err_or_security_exc(tool, &err),
    };
    if let Err(err) = vfs.write_file(&dst_res, &bytes) {
        return vfs_err_or_security_exc(tool, &err);
    }
    if remove_src && let Err(err) = vfs.remove_file(&src_res) {
        return vfs_err_or_security_exc(tool, &err);
    }
    Ok(to_wire_value(&StandalonePathActionDto {
        status: STATUS_OK,
        tool,
        path: dst_res,
    }))
}

fn exec_vfs_find(
    tool: &str,
    params: &serde_json::Value,
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
    safety_policy: Option<&CommandSafetyPolicy>,
) -> Result<serde_json::Value, MontyException> {
    let raw_pat = match str_param_any(params, &[KEY_PATTERN, KEY_QUERY]) {
        Some(p) if !p.is_empty() => p,
        _ => DEFAULT_GLOB_WILDCARD,
    };
    if safety_policy.is_some() && raw_pat.trim_start().starts_with(TILDE_CHAR) {
        let _tilde_denied = resolve_confined_box_path(env, safety_policy, raw_pat)?;
    }
    let pat = raw_pat
        .strip_prefix(CURRENT_DIR_SLASH_PREFIX)
        .unwrap_or(raw_pat);
    let raw_base = match str_param_any(params, &[KEY_PATH, KEY_DIR, KEY_DIRECTORY]) {
        Some(p) if !p.is_empty() => p,
        _ => CURRENT_DIR_DOT,
    };
    let base = resolve_confined_box_path(env, safety_policy, raw_base)?;
    let dir_probe = match pat.find(GLOB_META_CHARS) {
        Some(meta_idx) => {
            let before_meta = pat.get(..meta_idx).unwrap_or("");
            match before_meta.rfind(PATH_SEP_CHAR) {
                Some(slash_idx) => before_meta.get(..=slash_idx).unwrap_or(CURRENT_DIR_DOT),
                None => CURRENT_DIR_DOT,
            }
        }
        None => pat,
    };
    if dir_probe.starts_with(PATH_SEP_STR) {
        let _confined_probe = resolve_confined_box_path(env, safety_policy, dir_probe)?;
    } else if dir_probe.contains(PARENT_DIR_DOTDOT) {
        let joined_probe = format!("{base}{PATH_SEP_STR}{dir_probe}");
        let _confined_probe = resolve_confined_box_path(env, safety_policy, &joined_probe)?;
    }
    let mut files = Vec::new();
    let mut visited = 0usize;
    walk_vfs_files(
        vfs,
        &base,
        "",
        &mut files,
        &mut visited,
        flm_config::DEFAULT_MAX_TRAVERSAL_ENTRIES,
    );
    let matched: Vec<String> = files
        .into_iter()
        .filter(|rel| {
            let basename = rel.rsplit(PATH_SEP_STR).next().unwrap_or(rel.as_str());
            crate::tools::python_stdlib::glob_pattern_matches(pat, rel, basename)
        })
        .collect();
    let count = matched.len();
    Ok(to_wire_value(&StandaloneFindFilesDto {
        status: STATUS_OK,
        tool,
        path: base,
        count,
        files: matched,
    }))
}

fn exec_vfs_grep(
    tool: &str,
    params: &serde_json::Value,
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
    safety_policy: Option<&CommandSafetyPolicy>,
) -> Result<serde_json::Value, MontyException> {
    let Some(query) = str_param_any(params, &[KEY_QUERY, KEY_PATTERN]) else {
        return Ok(err_value(
            tool,
            "missing required 'query' or 'pattern' argument".to_owned(),
        ));
    };
    let raw_base = match str_param_any(params, &[KEY_PATH, KEY_DIR, KEY_DIRECTORY]) {
        Some(p) if !p.is_empty() => p,
        _ => CURRENT_DIR_DOT,
    };
    let base = resolve_confined_box_path(env, safety_policy, raw_base)?;
    let mut files = Vec::new();
    let mut visited = 0usize;
    walk_vfs_files(
        vfs,
        &base,
        "",
        &mut files,
        &mut visited,
        flm_config::DEFAULT_MAX_TRAVERSAL_ENTRIES,
    );
    let mut matches = Vec::new();
    for rel in files {
        let abs = if base == PATH_SEP_STR {
            format!("{PATH_SEP_STR}{rel}")
        } else {
            format!("{base}{PATH_SEP_STR}{rel}")
        };
        let content = match vfs.read_to_string(&abs) {
            Ok(text) => text,
            Err(err) => {
                tracing::trace!(error = %err, path = %abs, "skipping non-UTF8 or unreadable file in grep");
                continue;
            }
        };
        for (idx, line) in content.lines().enumerate() {
            if line.contains(query) {
                matches.push(StandaloneGrepMatchDto {
                    path: rel.clone(),
                    line: idx.saturating_add(LINE_ONE),
                    text: line.to_owned(),
                });
            }
        }
    }
    let count = matches.len();
    Ok(to_wire_value(&StandaloneGrepDto {
        status: STATUS_OK,
        tool,
        query: query.to_owned(),
        count,
        matches,
    }))
}

fn walk_vfs_files(
    vfs: &dyn BoxVfs,
    abs_dir: &str,
    rel_prefix: &str,
    out: &mut Vec<String>,
    visited: &mut usize,
    max_entries: usize,
) {
    let entries = match vfs.list_dir(abs_dir) {
        Ok(list) => list,
        Err(err) => {
            tracing::trace!(error = %err, abs_dir, "skipping unreadable dir in standalone walk");
            return;
        }
    };
    for entry in entries {
        *visited = visited.saturating_add(LINE_ONE);
        if *visited > max_entries {
            return;
        }
        let rel = if rel_prefix.is_empty() {
            entry.name.clone()
        } else {
            format!("{rel_prefix}{PATH_SEP_STR}{}", entry.name)
        };
        let child_abs = if abs_dir == PATH_SEP_STR {
            format!("{PATH_SEP_STR}{}", entry.name)
        } else {
            format!("{abs_dir}{PATH_SEP_STR}{}", entry.name)
        };
        if entry.is_dir() {
            walk_vfs_files(vfs, &child_abs, &rel, out, visited, max_entries);
        } else {
            out.push(rel);
        }
    }
}
