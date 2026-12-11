#![forbid(unsafe_code)]
//! Sandboxed `monty` Python interpreter handler (`python` / `python3`) and shared suspension
//! driver for `flm-box` shell pipelines and [`crate::terminal::MontyReplEngine`] (`L92.A.1`, `L181.B`).

pub(crate) mod bridge;
mod host_calls;

use std::{
    borrow::Cow,
    collections::BTreeSet,
    sync::{
        OnceLock,
        atomic::{AtomicBool, Ordering},
    },
};

pub use bridge::{
    MontyAgentBridgeMethod, MontyHostBridgeError, MontyHostBridgeProvider, MontyLlmBridgeMethod,
    MontyMobileBridgeMethod, MontyModelDescriptor,
};
use flm_box::{
    AllowedWorkspaceRoots, BoxCommandHandler, BoxEnv, BoxError, BoxVfs, CommandOutput,
    CommandSafetyPolicy, EXIT_CODE_ERROR,
};
use host_calls::{
    BoxFunctionCallEnv, handle_box_python_function_call, handle_box_python_os_call,
    keyboard_interrupt_exc,
};
pub(crate) use host_calls::{box_err_to_monty_exc, resolve_confined_box_path};
use monty::{MontyRepl, ReplProgress};
use monty_types::{
    CompileOptions, ExcType, ExtFunctionResult, MontyException, MontyObject, NameLookupResult,
    OsFunctionCall, PrintWriter, PrintWriterCallback, ResourceLimits, ResourceTracker,
};

const APPLET_PYTHON: &str = "python";
const APPLET_PYTHON3: &str = "python3";
const FLAG_VERSION_SHORT: &str = "-V";
const FLAG_VERSION_LONG: &str = "--version";
const FLAG_COMMAND_CODE: &str = "-c";
const FLAG_MODULE_NAME: &str = "-m";
const MODULE_HTTP_SERVER: &str = "http.server";
const STDIN_SCRIPT_NAME: &str = "-";
const SHELL_PYTHON_FILENAME: &str = "shell_python.py";
const PYTHON_VERSION_BANNER: &str = "Python 3.12.0 (monty)\n";
pub(super) const CURRENT_DIR_DOT: &str = ".";
pub(super) const CURRENT_DIR_SLASH_PREFIX: &str = "./";
pub(super) const RECURSIVE_GLOB_DOUBLESTAR: &str = "**";
pub(super) const PATH_SEP_CHAR: char = '/';
pub(super) const PATH_SEP_STR: &str = "/";
const ASYNC_FUTURE_UNSUPPORTED_MSG: &str =
    "Async coroutine awaiting is not supported in synchronous MontyRepl execution";
const BOX_STAT_FILE_MODE: i64 = 0o644;
const BOX_STAT_DIR_MODE: i64 = 0o755;

pub(super) fn handle_readonly_box_python_os_call(
    call: &OsFunctionCall,
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
    safety_policy: Option<&CommandSafetyPolicy>,
) -> Result<MontyObject, MontyException> {
    match call {
        OsFunctionCall::Stat(path) => {
            let resolved = resolve_confined_box_path(env, safety_policy, path.as_str())?;
            if !vfs.exists(&resolved) {
                return Err(MontyException::new(
                    ExcType::FileNotFoundError,
                    Some(format!("No such file or directory: '{}'", path.as_str())),
                ));
            }
            if vfs.is_dir(&resolved) {
                return Ok(monty_types::dir_stat(BOX_STAT_DIR_MODE, 0.0));
            }
            let bytes = vfs
                .read_file(&resolved)
                .map_err(|err| box_err_to_monty_exc(&err))?;
            let size_i64 = i64::try_from(bytes.len()).map_err(|err| {
                MontyException::new(
                    ExcType::OverflowError,
                    Some(format!("file size overflow: {err}")),
                )
            })?;
            Ok(monty_types::file_stat(BOX_STAT_FILE_MODE, size_i64, 0.0))
        }
        OsFunctionCall::Exists(path) => {
            let resolved = resolve_confined_box_path(env, safety_policy, path.as_str())?;
            Ok(MontyObject::bool(vfs.exists(&resolved)))
        }
        OsFunctionCall::IsFile(path) => {
            let resolved = resolve_confined_box_path(env, safety_policy, path.as_str())?;
            Ok(MontyObject::bool(
                vfs.exists(&resolved) && !vfs.is_dir(&resolved),
            ))
        }
        OsFunctionCall::IsDir(path) => {
            let resolved = resolve_confined_box_path(env, safety_policy, path.as_str())?;
            Ok(MontyObject::bool(vfs.is_dir(&resolved)))
        }
        OsFunctionCall::IsSymlink(path) => {
            let _resolved = resolve_confined_box_path(env, safety_policy, path.as_str())?;
            Ok(MontyObject::bool(false))
        }
        OsFunctionCall::Iterdir(path) => {
            let resolved = resolve_confined_box_path(env, safety_policy, path.as_str())?;
            if !vfs.exists(&resolved) {
                return Err(MontyException::new(
                    ExcType::FileNotFoundError,
                    Some(format!("No such file or directory: '{}'", path.as_str())),
                ));
            }
            if !vfs.is_dir(&resolved) {
                return Err(MontyException::new(
                    ExcType::NotADirectoryError,
                    Some(format!("Not a directory: '{}'", path.as_str())),
                ));
            }
            let entries = vfs
                .read_dir(&resolved)
                .map_err(|err| box_err_to_monty_exc(&err))?;
            let mut names: Vec<String> = entries.into_iter().map(|e| e.name).collect();
            names.sort();
            Ok(MontyObject::list(names.into_iter().map(MontyObject::path)))
        }
        OsFunctionCall::Resolve(path) | OsFunctionCall::Absolute(path) => {
            let resolved = resolve_confined_box_path(env, safety_policy, path.as_str())?;
            Ok(MontyObject::path(resolved))
        }
        _ => Err(MontyException::new(
            ExcType::PermissionError,
            Some("unsupported OS syscall in flm-box python sandbox".to_owned()),
        )),
    }
}

/// Optional callback invoked when Python code inside [`MontyRepl`] calls `tools.<name>(**kwargs)`.
pub(crate) type BoxPythonToolDispatcher<'a> =
    &'a mut dyn FnMut(&str, &serde_json::Value) -> serde_json::Value;

/// Optional incremental stdout/stderr stream callback (`is_stderr`, `chunk_text`).
pub(crate) type BoxPythonStreamCallback<'a> = &'a mut dyn FnMut(bool, &str);

/// Built-in agent tool names exposed under the `tools.<name>` namespace in sandboxed `MontyRepl` and `flm-box` Python.
pub(crate) const SANDBOXED_PYTHON_TOOL_NAMES: &[&str] = &[
    "calculator",
    "clock",
    "todowrite",
    "todoread",
    "memory_put",
    "memory_get",
    "memory_search",
    "bookmark_add",
    "bookmark_remove",
    "bookmark_list",
    "read_skill",
    "discover_tools",
    "wikipedia",
    "runtime_status",
    "trajectory_search",
    "conversation_search",
    "list_models",
    "read_observation",
    "schedule",
    "manage_tasks",
    "spawn_subagent",
    "send_message",
    "list_agents",
    "report_to_parent",
    "list_trajectories",
    "grep_trajectories",
    "read_trajectory_slice",
    "ask_question",
    "notify_user",
    "config_get",
    "config_set",
    "fs_stat",
    "fs_copy",
    "fs_delete",
    "fs_move",
    "find_files",
    "glob",
    "grep",
    "search_files",
    "file_read",
    "file_write",
    "read_file",
    "write_file",
    "list_dir",
    "edit_file",
    "multiedit",
    "apply_patch",
    "vcs_status",
    "vcs_diff",
    "vcs_log",
    "vcs_blame",
    "vcs_restore",
    "plan_enter",
    "plan_exit",
    "batch",
    "shell",
];

static SANDBOXED_PYTHON_TOOL_NAMES_VEC: OnceLock<Vec<String>> = OnceLock::new();
pub(super) static MONTY_PYTHON_TOOLS_LIST: OnceLock<Vec<MontyObject>> = OnceLock::new();

/// Returns [`SANDBOXED_PYTHON_TOOL_NAMES`] as a cached `&'static [String]` slice.
#[must_use]
pub(crate) fn sandboxed_python_tool_names_slice() -> &'static [String] {
    SANDBOXED_PYTHON_TOOL_NAMES_VEC.get_or_init(|| {
        SANDBOXED_PYTHON_TOOL_NAMES
            .iter()
            .map(|&s| s.to_owned())
            .collect()
    })
}

struct StreamingCancelPrintWriter<'a, 's> {
    stdout_buf: &'a mut String,
    pending_line: String,
    stream_cb: &'a mut Option<BoxPythonStreamCallback<'s>>,
    cancel_flag: Option<&'a AtomicBool>,
}

impl StreamingCancelPrintWriter<'_, '_> {
    fn check_cancel(&self) -> Result<(), MontyException> {
        if self
            .cancel_flag
            .is_some_and(|flag| flag.load(Ordering::Acquire))
        {
            return Err(keyboard_interrupt_exc());
        }
        Ok(())
    }

    fn flush_pending(&mut self) {
        if !self.pending_line.is_empty() {
            if let Some(cb) = self.stream_cb.as_mut() {
                cb(false, &self.pending_line);
            }
            self.pending_line.clear();
        }
    }
}

impl PrintWriterCallback for StreamingCancelPrintWriter<'_, '_> {
    fn stdout_write(&mut self, output: Cow<'_, str>) -> Result<(), MontyException> {
        self.check_cancel()?;
        self.stdout_buf.push_str(&output);
        if self.stream_cb.is_some() {
            self.pending_line.push_str(&output);
            if self.pending_line.contains('\n') {
                self.flush_pending();
            }
        }
        Ok(())
    }

    fn stdout_push(&mut self, end: char) -> Result<(), MontyException> {
        self.check_cancel()?;
        self.stdout_buf.push(end);
        if self.stream_cb.is_some() {
            self.pending_line.push(end);
            if end == '\n' {
                self.flush_pending();
            }
        }
        Ok(())
    }
}

/// Optional execution hooks for [`drive_box_python_repl_snippet_full`].
#[derive(Default)]
pub(crate) struct BoxPythonExecHooks<'a, 'd, 's> {
    pub(crate) tool_dispatcher: Option<BoxPythonToolDispatcher<'d>>,
    pub(crate) host_bridge: Option<&'a dyn MontyHostBridgeProvider>,
    pub(crate) cancel_flag: Option<&'a AtomicBool>,
    pub(crate) stream_cb: Option<BoxPythonStreamCallback<'s>>,
    pub(crate) safety_policy: Option<&'a CommandSafetyPolicy>,
}

/// Shared suspension driver with live streaming, cancellation, host bridge, and tool hooks (`L181.B`).
pub(crate) fn drive_box_python_repl_snippet_full(
    mut repl: MontyRepl,
    rewritten_code: &str,
    inputs: Vec<(String, MontyObject)>,
    vfs: &dyn BoxVfs,
    env: &mut BoxEnv,
    stdout_buf: &mut String,
    mut hooks: BoxPythonExecHooks<'_, '_, '_>,
) -> (MontyRepl, Result<MontyObject, MontyException>) {
    if hooks
        .cancel_flag
        .is_some_and(|flag| flag.load(Ordering::Acquire))
    {
        return (repl, Err(keyboard_interrupt_exc()));
    }
    repl.set_cwd(&env.cwd);
    let mut active_write_handles = BTreeSet::new();
    let mut writer = StreamingCancelPrintWriter {
        stdout_buf,
        pending_line: String::new(),
        stream_cb: &mut hooks.stream_cb,
        cancel_flag: hooks.cancel_flag,
    };
    let mut progress_res =
        repl.feed_start(rewritten_code, inputs, PrintWriter::Callback(&mut writer));

    loop {
        match progress_res {
            Ok(ReplProgress::Complete { repl, value }) => {
                writer.flush_pending();
                return (repl, Ok(value));
            }
            Ok(ReplProgress::NameLookup(lookup)) => {
                if hooks
                    .cancel_flag
                    .is_some_and(|flag| flag.load(Ordering::Acquire))
                {
                    writer.flush_pending();
                    return (lookup.into_repl(), Err(keyboard_interrupt_exc()));
                }
                let found = if is_shell_python_host_function(&lookup.name) {
                    NameLookupResult::Value(MontyObject::function(lookup.name.clone(), None))
                } else {
                    NameLookupResult::Undefined
                };
                progress_res = lookup.resume(found, PrintWriter::Callback(&mut writer));
            }
            Ok(ReplProgress::FunctionCall(call)) => {
                let mut call_env = BoxFunctionCallEnv {
                    vfs,
                    env,
                    active_write_handles: &mut active_write_handles,
                    tool_dispatcher: &mut hooks.tool_dispatcher,
                    host_bridge: hooks.host_bridge,
                    cancel_flag: hooks.cancel_flag,
                    safety_policy: hooks.safety_policy,
                };
                let (call_args, call_kwargs) =
                    crate::tools::python_bridge::unpack_monty_call_args(&call.args);
                let ext_res = handle_box_python_function_call(
                    &call.function_name,
                    &call_args,
                    &call_kwargs,
                    &mut call_env,
                );
                progress_res = call.resume(ext_res, PrintWriter::Callback(&mut writer));
            }
            Ok(ReplProgress::OsCall(os_call)) => {
                let ext_res = if hooks
                    .cancel_flag
                    .is_some_and(|flag| flag.load(Ordering::Acquire))
                {
                    ExtFunctionResult::Error(keyboard_interrupt_exc())
                } else {
                    handle_box_python_os_call(
                        &os_call.function_call,
                        vfs,
                        env,
                        hooks.safety_policy,
                        &mut active_write_handles,
                    )
                };
                progress_res = os_call.resume(ext_res, PrintWriter::Callback(&mut writer));
            }
            Ok(ReplProgress::ResolveFutures(state)) => {
                writer.flush_pending();
                return (
                    state.into_repl(),
                    Err(MontyException::new(
                        ExcType::RuntimeError,
                        Some(ASYNC_FUTURE_UNSUPPORTED_MSG.to_owned()),
                    )),
                );
            }
            Err(err_box) => {
                writer.flush_pending();
                return (err_box.repl, Err(err_box.error));
            }
        }
    }
}

/// In-process `monty` Python command handler for `flm-box` shell pipelines (`python` / `python3`).
#[derive(Debug, Clone, Default)]
pub struct MontyBoxCommandHandler;

impl BoxCommandHandler for MontyBoxCommandHandler {
    fn supports(&self, applet: &str) -> bool {
        matches!(applet, APPLET_PYTHON | APPLET_PYTHON3)
    }

    fn execute(
        &self,
        applet: &str,
        args: &[String],
        vfs: &dyn BoxVfs,
        env: &mut BoxEnv,
    ) -> Result<CommandOutput, BoxError> {
        if args
            .iter()
            .any(|a| a == FLAG_VERSION_SHORT || a == FLAG_VERSION_LONG)
        {
            return Ok(CommandOutput::success(PYTHON_VERSION_BANNER.to_owned()));
        }

        let default_policy = (env.sandboxed && vfs.root_path() != PATH_SEP_STR).then(|| {
            CommandSafetyPolicy::new(AllowedWorkspaceRoots::new(vec![vfs.root_path().to_owned()]))
        });
        let (raw_code, script_argv) =
            parse_python_cli_invocation(applet, args, vfs, env, default_policy.as_ref())?;
        let escaped_stdin =
            serde_json::to_string(&env.stdin).map_err(|err| BoxError::InvalidArgument {
                applet: applet.to_owned(),
                detail: format!("failed to serialize stdin as JSON: {err}"),
            })?;
        let escaped_argv =
            serde_json::to_string(&script_argv).map_err(|err| BoxError::InvalidArgument {
                applet: applet.to_owned(),
                detail: format!("failed to serialize sys.argv as JSON: {err}"),
            })?;
        let box_preamble = format!(
            "import sys\nsys.argv = {escaped_argv}\nsys.stdin = __FlmStdin({escaped_stdin})\nSTDIN = {escaped_stdin}\n"
        );
        let combined_code = crate::tools::python_bridge::insert_python_preamble_after_header(
            &raw_code,
            &box_preamble,
        );
        let local_expanded = crate::tools::python_stdlib::expand_local_workspace_imports(
            &combined_code,
            |mod_name| {
                let candidates =
                    crate::tools::python_stdlib::workspace_module_candidate_paths(mod_name)?;
                for cand in &candidates {
                    let resolved = match resolve_confined_box_path(
                        env,
                        default_policy.as_ref(),
                        cand,
                    ) {
                        Ok(p) => p,
                        Err(err) => {
                            tracing::trace!(error = %err.summary(), candidate = %cand, "flm-box python local module path did not resolve");
                            continue;
                        }
                    };
                    if vfs.exists(&resolved) && !vfs.is_dir(&resolved) {
                        match vfs.read_to_string(&resolved) {
                            Ok(src) => return Some(src),
                            Err(err) => {
                                tracing::debug!(error = %err, path = %resolved, "failed reading flm-box python local module");
                            }
                        }
                    }
                }
                None
            },
        );
        let rewritten_code = crate::tools::python::rewrite_tools_namespace_calls(
            &local_expanded,
            sandboxed_python_tool_names_slice(),
        );

        let repl = MontyRepl::new(
            SHELL_PYTHON_FILENAME,
            ResourceTracker::new(ResourceLimits::default()),
            CompileOptions::default(),
        );
        let mut stdout_buf = String::new();
        let hooks = BoxPythonExecHooks {
            safety_policy: default_policy.as_ref(),
            ..BoxPythonExecHooks::default()
        };
        let _http_script_guard = crate::tools::python_stdlib::enter_python_http_script_scope(
            crate::tools::python_stdlib::PythonHttpScriptContext {
                expanded_code: local_expanded,
                inputs_json: None,
                session_globals: std::collections::BTreeMap::new(),
                initial_cwd: Some(env.cwd.clone()),
            },
        );
        let (_repl, eval_res) = drive_box_python_repl_snippet_full(
            repl,
            &rewritten_code,
            Vec::new(),
            vfs,
            env,
            &mut stdout_buf,
            hooks,
        );
        match eval_res {
            Ok(val) => {
                if stdout_buf.is_empty()
                    && !matches!(
                        monty_types::unstable::root_node(&val),
                        monty_types::unstable::MontyNode::None
                    )
                {
                    let rendered = val.to_string();
                    stdout_buf.push_str(&rendered);
                    stdout_buf.push('\n');
                }
                Ok(CommandOutput::success(stdout_buf))
            }
            Err(exc) => Ok(CommandOutput {
                stdout: stdout_buf,
                stderr: format!("{}\n", exc.summary()),
                exit_code: EXIT_CODE_ERROR,
            }),
        }
    }
}

fn parse_python_cli_invocation(
    applet: &str,
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
    safety_policy: Option<&CommandSafetyPolicy>,
) -> Result<(String, Vec<String>), BoxError> {
    if let Some(c_idx) = args.iter().position(|a| a == FLAG_COMMAND_CODE) {
        let code = args
            .get(c_idx + 1)
            .cloned()
            .ok_or_else(|| BoxError::InvalidArgument {
                applet: applet.to_owned(),
                detail: "missing code argument after -c".to_owned(),
            })?;
        let mut sys_argv = vec![FLAG_COMMAND_CODE.to_owned()];
        if let Some(rest) = args.get(c_idx + 2..) {
            sys_argv.extend_from_slice(rest);
        }
        return Ok((code, sys_argv));
    }
    if let Some(m_idx) = args.iter().position(|a| a == FLAG_MODULE_NAME) {
        let mod_name = args
            .get(m_idx + 1)
            .cloned()
            .ok_or_else(|| BoxError::InvalidArgument {
                applet: applet.to_owned(),
                detail: "missing module argument after -m".to_owned(),
            })?;
        let mod_args = args.get(m_idx + 2..).unwrap_or(&[]);
        let mut sys_argv = vec![mod_name.clone()];
        sys_argv.extend_from_slice(mod_args);
        if mod_name == MODULE_HTTP_SERVER {
            let (port, bind, directory) =
                crate::tools::python_stdlib::parse_http_server_module_args(mod_args);
            let bind_lit = serde_json::to_string(&bind).unwrap_or_else(|err| {
                tracing::debug!(error = %err, "failed serializing http.server bind literal");
                "\"127.0.0.1\"".to_owned()
            });
            let dir_lit = serde_json::to_string(&directory).unwrap_or_else(|err| {
                tracing::debug!(error = %err, "failed serializing http.server directory literal");
                "\".\"".to_owned()
            });
            let code = format!(
                "import http.server\nhttp.server.test(port={port}, bind={bind_lit}, directory={dir_lit})\n"
            );
            return Ok((code, sys_argv));
        }
        let candidate = format!("{mod_name}.py");
        let resolved =
            resolve_confined_box_path(env, safety_policy, &candidate).map_err(|exc| {
                BoxError::PermissionDenied {
                    path: candidate.clone(),
                    reason: exc.summary(),
                }
            })?;
        if vfs.exists(&resolved) {
            let code = vfs.read_to_string(&resolved)?;
            return Ok((code, sys_argv));
        }
        return Ok((format!("import {mod_name}\n"), sys_argv));
    }
    if let Some((script_idx, script_arg)) = args
        .iter()
        .enumerate()
        .find(|(_, a)| !a.starts_with('-') && a.as_str() != STDIN_SCRIPT_NAME)
    {
        let resolved =
            resolve_confined_box_path(env, safety_policy, script_arg).map_err(|exc| {
                BoxError::PermissionDenied {
                    path: script_arg.clone(),
                    reason: exc.summary(),
                }
            })?;
        let code = vfs.read_to_string(&resolved)?;
        let sys_argv = match args.get(script_idx..) {
            Some(slice) => slice.to_vec(),
            None => Vec::new(),
        };
        return Ok((code, sys_argv));
    }
    Ok((env.stdin.clone(), vec![STDIN_SCRIPT_NAME.to_owned()]))
}

pub(super) fn resolve_confined_box_glob_root(
    env: &BoxEnv,
    safety_policy: Option<&CommandSafetyPolicy>,
    pattern: &str,
) -> Result<String, MontyException> {
    let cwd_confined = resolve_confined_box_path(env, safety_policy, CURRENT_DIR_DOT)?;
    if safety_policy.is_some() {
        let trimmed = pattern.trim_start();
        if trimmed.starts_with('~') {
            return Err(MontyException::new(
                ExcType::PermissionError,
                Some(
                    "home directory expansion ('~') outside workspace root is forbidden".to_owned(),
                ),
            ));
        }
        if trimmed.split(PATH_SEP_CHAR).any(|seg| seg == "..") {
            let zero_star_probe: Vec<&str> = trimmed
                .split(PATH_SEP_CHAR)
                .filter(|seg| *seg != RECURSIVE_GLOB_DOUBLESTAR)
                .map(|seg| {
                    if seg.contains(['*', '?', '[']) {
                        "x"
                    } else {
                        seg
                    }
                })
                .collect();
            let probe = zero_star_probe.join(PATH_SEP_STR);
            if !probe.is_empty() {
                let _checked = resolve_confined_box_path(env, safety_policy, &probe)?;
            }
            let min_depth_probe: Vec<&str> = trimmed
                .split(PATH_SEP_CHAR)
                .filter(|seg| !seg.contains(['*', '?', '[']))
                .collect();
            let collapsed = min_depth_probe.join(PATH_SEP_STR);
            if !collapsed.is_empty() {
                let _checked = resolve_confined_box_path(env, safety_policy, &collapsed)?;
            }
        }
        if trimmed.starts_with(PATH_SEP_CHAR) {
            let non_wild_prefix: String = trimmed
                .split(PATH_SEP_CHAR)
                .take_while(|seg| !seg.contains(['*', '?', '[']))
                .collect::<Vec<_>>()
                .join(PATH_SEP_STR);
            let check_target = if non_wild_prefix.is_empty() {
                PATH_SEP_STR
            } else {
                non_wild_prefix.as_str()
            };
            let _checked = resolve_confined_box_path(env, safety_policy, check_target)?;
        }
    }
    Ok(cwd_confined)
}

pub(crate) fn is_shell_python_host_function(name: &str) -> bool {
    matches!(
        name,
        "open"
            | "__virtual_open"
            | "read_file"
            | "write_file"
            | "replace_file_content"
            | "__os_getcwd"
            | "__os_chdir"
            | "__os_path_exists"
            | "__os_path_isfile"
            | "__os_path_isdir"
            | "__os_listdir"
            | "__os_remove"
            | "__os_mkdir"
            | "__tools_list"
    ) || bridge::is_monty_host_bridge_function(name)
        || super::flm_box_python_standalone::is_virtual_bridge_host_function(name)
        || crate::tools::python_stdlib::is_stdlib_host_function(name)
        || (crate::tools::python_stdlib::is_http_server_registration_only()
            && crate::tools::python_requests::is_virtual_requests_call(name))
        || SANDBOXED_PYTHON_TOOL_NAMES.contains(&name)
}
