#![forbid(unsafe_code)]
//! Virtual filesystem, POSIX stdlib, agent tool, and dynamic host bridge syscall handlers
//! for `flm-box` Python and [`crate::terminal::MontyReplEngine`] (`L92.A.1`, `L181.B`).

use std::{
    collections::BTreeSet,
    sync::atomic::{AtomicBool, Ordering},
};

use flm_box::{
    AllowedWorkspaceRoots, AutomatedApprovalBroker, BoxEnv, BoxError, BoxVfs, CommandSafetyPolicy,
    execute_pipeline_with_policy, policy::CommandApprovalDecision,
};
use monty_types::{ExcType, ExtFunctionResult, MontyException, MontyObject, OsFunctionCall};

use super::{
    BoxPythonToolDispatcher, CURRENT_DIR_DOT, CURRENT_DIR_SLASH_PREFIX, MONTY_PYTHON_TOOLS_LIST,
    PATH_SEP_CHAR, PATH_SEP_STR, RECURSIVE_GLOB_DOUBLESTAR, SANDBOXED_PYTHON_TOOL_NAMES,
    bridge::{
        MontyHostBridgeError, MontyHostBridgeProvider, MontyLlmBridgeMethod,
        try_dispatch_monty_host_bridge,
    },
};

const ENV_KEY_PWD: &str = "PWD";
const ENV_KEY_OLDPWD: &str = "OLDPWD";
const KWARG_PATH: &str = "path";
const DEFAULT_GLOB_ALL_PATTERN: &str = "*";
const GLOB_META_CHARS: [char; 3] = ['*', '?', '['];
const HTTP_SERVER_DIR_ARG_INDEX: usize = 2;
const MAX_SANDBOX_SLEEP_SECS: f64 = 30.0;
#[cfg(not(target_arch = "wasm32"))]
const CANCEL_POLL_SLICE_MS: u64 = 10;
const KEYBOARD_INTERRUPT_MSG: &str = "KeyboardInterrupt: execution interrupted by user";

fn extract_str_arg(obj: &MontyObject) -> Option<String> {
    crate::tools::python_vfs::extract_monty_str(obj)
}

pub(crate) fn box_err_to_monty_exc(err: &BoxError) -> MontyException {
    match err {
        BoxError::SafetyPolicyViolation { reason, .. }
        | BoxError::PermissionDenied { reason, .. } => {
            MontyException::new(ExcType::PermissionError, Some(reason.clone()))
        }
        other => MontyException::new(ExcType::OSError, Some(other.to_string())),
    }
}

pub(crate) fn resolve_confined_box_path(
    env: &BoxEnv,
    safety_policy: Option<&CommandSafetyPolicy>,
    raw_path: &str,
) -> Result<String, MontyException> {
    if safety_policy.is_some() && raw_path.trim_start().starts_with('~') {
        return Err(MontyException::new(
            ExcType::PermissionError,
            Some("home directory expansion ('~') outside workspace root is forbidden".to_owned()),
        ));
    }
    let resolved = env
        .resolve_path(raw_path)
        .map_err(|err| box_err_to_monty_exc(&err))?;
    if let Some(policy) = safety_policy {
        let roots = policy.allowed_roots().roots();
        let allowed = roots.iter().any(|root| {
            if root == PATH_SEP_STR {
                false
            } else {
                let trimmed_root = root.trim_end_matches(PATH_SEP_CHAR);
                resolved == trimmed_root
                    || resolved
                        .strip_prefix(trimmed_root)
                        .is_some_and(|rest| rest.starts_with(PATH_SEP_CHAR))
            }
        });
        if !allowed {
            return Err(MontyException::new(
                ExcType::PermissionError,
                Some(format!(
                    "resolved path '{resolved}' escapes AllowedWorkspaceRoots {roots:?}"
                )),
            ));
        }
    }
    Ok(resolved)
}

pub(crate) fn keyboard_interrupt_exc() -> MontyException {
    MontyException::new(
        ExcType::KeyboardInterrupt,
        Some(KEYBOARD_INTERRUPT_MSG.to_owned()),
    )
}

fn handle_box_python_open(
    args: &[MontyObject],
    kwargs: &[(MontyObject, MontyObject)],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
    safety_policy: Option<&CommandSafetyPolicy>,
    active_write_handles: &mut BTreeSet<String>,
) -> ExtFunctionResult {
    let (path_str, file_mode, is_exclusive) =
        match crate::tools::python_vfs::parse_python_open_args(args, kwargs) {
            Ok(parsed) => parsed,
            Err(exc) => return ExtFunctionResult::Error(exc),
        };
    open_box_file_handle(
        &path_str,
        file_mode,
        is_exclusive,
        vfs,
        env,
        safety_policy,
        active_write_handles,
    )
}

fn open_box_file_handle(
    path_str: &str,
    file_mode: monty_types::FileMode,
    is_exclusive: bool,
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
    safety_policy: Option<&CommandSafetyPolicy>,
    active_write_handles: &mut BTreeSet<String>,
) -> ExtFunctionResult {
    let resolved = match resolve_confined_box_path(env, safety_policy, path_str) {
        Ok(p) => p,
        Err(exc) => return ExtFunctionResult::Error(exc),
    };
    if is_exclusive && vfs.exists(&resolved) {
        return ExtFunctionResult::Error(MontyException::new(
            ExcType::FileExistsError,
            Some(format!("File exists: '{path_str}'")),
        ));
    }
    if file_mode.writable() {
        if (!file_mode.is_append() || !vfs.exists(&resolved))
            && let Err(err) = vfs.write_file(&resolved, &[])
        {
            return ExtFunctionResult::Error(box_err_to_monty_exc(&err));
        }
        active_write_handles.insert(resolved.clone());
    } else if !vfs.exists(&resolved) {
        let msg = if env.cwd != "/workspace" && resolved != path_str {
            format!(
                "No such file or directory: '{path_str}' (resolved as '{resolved}' in active cwd '{}')",
                env.cwd
            )
        } else {
            format!("No such file or directory: '{path_str}'")
        };
        return ExtFunctionResult::Error(MontyException::new(
            ExcType::FileNotFoundError,
            Some(msg),
        ));
    } else if vfs.is_dir(&resolved) {
        return ExtFunctionResult::Error(MontyException::new(
            ExcType::IsADirectoryError,
            Some(format!("Is a directory: '{path_str}'")),
        ));
    }
    ExtFunctionResult::Return(MontyObject::file_handle(monty_types::MontyFileHandle {
        path: resolved,
        mode: file_mode,
        position: 0,
    }))
}

#[derive(Clone, Copy)]
struct BoxWriteTarget<'a> {
    raw_path: &'a str,
    payload: &'a [u8],
    append: bool,
    returned_len: usize,
}

fn apply_box_write(
    target: BoxWriteTarget<'_>,
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
    safety_policy: Option<&CommandSafetyPolicy>,
    active_write_handles: &BTreeSet<String>,
) -> ExtFunctionResult {
    let resolved = match resolve_confined_box_path(env, safety_policy, target.raw_path) {
        Ok(p) => p,
        Err(exc) => return ExtFunctionResult::Error(exc),
    };
    let should_append = target.append || active_write_handles.contains(&resolved);
    let mut combined = if should_append && vfs.exists(&resolved) {
        match vfs.read_file(&resolved) {
            Ok(bytes) => bytes,
            Err(err) => return ExtFunctionResult::Error(box_err_to_monty_exc(&err)),
        }
    } else {
        Vec::new()
    };
    combined.extend_from_slice(target.payload);
    if let Err(err) = vfs.write_file(&resolved, &combined) {
        return ExtFunctionResult::Error(box_err_to_monty_exc(&err));
    }
    match i64::try_from(target.returned_len) {
        Ok(len_i64) => ExtFunctionResult::Return(MontyObject::int(len_i64)),
        Err(err) => ExtFunctionResult::Error(MontyException::new(
            ExcType::OverflowError,
            Some(format!("write length overflow: {err}")),
        )),
    }
}

pub(crate) fn handle_box_python_os_call(
    call: &OsFunctionCall,
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
    safety_policy: Option<&CommandSafetyPolicy>,
    active_write_handles: &mut BTreeSet<String>,
) -> ExtFunctionResult {
    match call {
        OsFunctionCall::Open(open_args) => open_box_file_handle(
            open_args.path.as_str(),
            open_args.mode,
            false,
            vfs,
            env,
            safety_policy,
            active_write_handles,
        ),
        OsFunctionCall::ReadText(path) | OsFunctionCall::ReadBytes(path) => {
            let is_bytes = matches!(call, OsFunctionCall::ReadBytes(_));
            let resolved = match resolve_confined_box_path(env, safety_policy, path.as_str()) {
                Ok(p) => p,
                Err(exc) => return ExtFunctionResult::Error(exc),
            };
            let data = match vfs.read_file(&resolved) {
                Ok(b) => b,
                Err(err) => {
                    return ExtFunctionResult::Error(MontyException::new(
                        ExcType::FileNotFoundError,
                        Some(err.to_string()),
                    ));
                }
            };
            if is_bytes {
                ExtFunctionResult::Return(MontyObject::bytes(data))
            } else {
                ExtFunctionResult::Return(MontyObject::string(
                    String::from_utf8_lossy(&data).into_owned(),
                ))
            }
        }
        OsFunctionCall::WriteText(a) => apply_box_write(
            BoxWriteTarget {
                raw_path: a.path.as_str(),
                payload: a.data.as_bytes(),
                append: false,
                returned_len: a.data.chars().count(),
            },
            vfs,
            env,
            safety_policy,
            active_write_handles,
        ),
        OsFunctionCall::AppendText(a) => apply_box_write(
            BoxWriteTarget {
                raw_path: a.path.as_str(),
                payload: a.data.as_bytes(),
                append: true,
                returned_len: a.data.chars().count(),
            },
            vfs,
            env,
            safety_policy,
            active_write_handles,
        ),
        OsFunctionCall::WriteBytes(a) => apply_box_write(
            BoxWriteTarget {
                raw_path: a.path.as_str(),
                payload: &a.data,
                append: false,
                returned_len: a.data.len(),
            },
            vfs,
            env,
            safety_policy,
            active_write_handles,
        ),
        OsFunctionCall::AppendBytes(a) => apply_box_write(
            BoxWriteTarget {
                raw_path: a.path.as_str(),
                payload: &a.data,
                append: true,
                returned_len: a.data.len(),
            },
            vfs,
            env,
            safety_policy,
            active_write_handles,
        ),
        _ => match super::handle_readonly_box_python_os_call(call, vfs, env, safety_policy) {
            Ok(obj) => ExtFunctionResult::Return(obj),
            Err(exc) => ExtFunctionResult::Error(exc),
        },
    }
}

pub(crate) struct BoxFunctionCallEnv<'a, 'd> {
    pub(crate) vfs: &'a dyn BoxVfs,
    pub(crate) env: &'a mut BoxEnv,
    pub(crate) active_write_handles: &'a mut BTreeSet<String>,
    pub(crate) tool_dispatcher: &'a mut Option<BoxPythonToolDispatcher<'d>>,
    pub(crate) host_bridge: Option<&'a dyn MontyHostBridgeProvider>,
    pub(crate) cancel_flag: Option<&'a AtomicBool>,
    pub(crate) safety_policy: Option<&'a CommandSafetyPolicy>,
}

pub(crate) fn handle_box_python_function_call(
    function_name: &str,
    args: &[MontyObject],
    kwargs: &[(MontyObject, MontyObject)],
    ctx: &mut BoxFunctionCallEnv<'_, '_>,
) -> ExtFunctionResult {
    if ctx
        .cancel_flag
        .is_some_and(|flag| flag.load(Ordering::Acquire))
    {
        return ExtFunctionResult::Error(keyboard_interrupt_exc());
    }
    if ctx.host_bridge.is_none() {
        if let Some(llm_method) = MontyLlmBridgeMethod::from_rewritten_name(function_name)
            && llm_method != MontyLlmBridgeMethod::Models
        {
            let detail =
                super::super::flm_box_python_standalone::check_unattached_llm_call(function_name)
                    .and_then(|exc| exc.message().map(str::to_owned))
                    .unwrap_or_else(|| {
                        "no InferenceBackend / host bridge provider registered on MontyReplEngine"
                            .to_owned()
                    });
            return ExtFunctionResult::Error(
                MontyHostBridgeError::unavailable("llm", llm_method.as_str(), detail)
                    .into_monty_exception(),
            );
        }
        if function_name == "__agent_status" && ctx.tool_dispatcher.is_none() {
            let params =
                build_box_python_tool_args(crate::tools::TOOL_NAME_RUNTIME_STATUS, args, kwargs);
            return match super::super::flm_box_python_standalone::dispatch_standalone_box_python_tool(
                crate::tools::TOOL_NAME_RUNTIME_STATUS,
                &params,
                ctx.vfs,
                ctx.env,
                ctx.safety_policy,
            ) {
                Ok(res_json) => ExtFunctionResult::Return(
                    crate::tools::python_bridge::json_to_monty(&res_json),
                ),
                Err(exc) => ExtFunctionResult::Error(exc),
            };
        }
    }
    if let Some(bridge_res) =
        try_dispatch_monty_host_bridge(function_name, args, kwargs, ctx.host_bridge)
    {
        return bridge_res;
    }
    if let Some(os_res) = try_dispatch_virtual_os_call(function_name, args, kwargs, ctx) {
        return os_res;
    }
    match function_name {
        "open" | "__virtual_open" => handle_box_python_open(
            args,
            kwargs,
            ctx.vfs,
            ctx.env,
            ctx.safety_policy,
            ctx.active_write_handles,
        ),
        "read_file"
            if kwargs.is_empty()
                && args.len() == 1
                && args.first().and_then(extract_str_arg).is_some() =>
        {
            let Some(path_str) = args.first().and_then(extract_str_arg) else {
                return ExtFunctionResult::Return(MontyObject::none());
            };
            let resolved = match resolve_confined_box_path(ctx.env, ctx.safety_policy, &path_str) {
                Ok(p) => p,
                Err(exc) => return ExtFunctionResult::Error(exc),
            };
            match ctx.vfs.read_to_string(&resolved) {
                Ok(text) => ExtFunctionResult::Return(MontyObject::string(text)),
                Err(err) => ExtFunctionResult::Error(box_err_to_monty_exc(&err)),
            }
        }
        "write_file" if kwargs.is_empty() && args.len() == 2 => {
            if let (Some(path_str), Some(content_str)) = (
                args.first().and_then(extract_str_arg),
                args.get(1).and_then(extract_str_arg),
            ) {
                let resolved =
                    match resolve_confined_box_path(ctx.env, ctx.safety_policy, &path_str) {
                        Ok(p) => p,
                        Err(exc) => return ExtFunctionResult::Error(exc),
                    };
                if let Err(err) = ctx.vfs.write_file(&resolved, content_str.as_bytes()) {
                    return ExtFunctionResult::Error(box_err_to_monty_exc(&err));
                }
            }
            ExtFunctionResult::Return(MontyObject::none())
        }
        "replace_file_content" => {
            handle_replace_file_content(args, ctx.vfs, ctx.env, ctx.safety_policy)
        }
        "__tools_list" | "__tools_help" | "__tools_catalog" => {
            ExtFunctionResult::Return(MontyObject::list(
                MONTY_PYTHON_TOOLS_LIST
                    .get_or_init(|| {
                        SANDBOXED_PYTHON_TOOL_NAMES
                            .iter()
                            .map(|&s| MontyObject::string(s))
                            .collect()
                    })
                    .clone(),
            ))
        }
        "__tools_info" => {
            let target = args.first().and_then(extract_str_arg);
            let exists = target
                .as_deref()
                .is_some_and(|name| SANDBOXED_PYTHON_TOOL_NAMES.contains(&name));
            ExtFunctionResult::Return(MontyObject::bool(exists))
        }
        _ if crate::tools::python_stdlib::is_http_server_registration_only()
            && crate::tools::python_requests::is_virtual_requests_call(function_name) =>
        {
            crate::tools::python_stdlib::mark_registration_network_short_circuit();
            ExtFunctionResult::Error(MontyException::new(
                ExcType::RuntimeError,
                Some(crate::tools::python_stdlib::REGISTRATION_SHORT_CIRCUIT_MSG.to_owned()),
            ))
        }
        _ => match function_name.parse::<crate::tools::python_stdlib::StdlibHostFunction>() {
            Ok(host_fn) => {
                match dispatch_box_stdlib_host_function(
                    host_fn,
                    args,
                    ctx.vfs,
                    ctx.env,
                    ctx.safety_policy,
                    ctx.cancel_flag,
                ) {
                    Ok(obj) => ExtFunctionResult::Return(obj),
                    Err(exc) => ExtFunctionResult::Error(exc),
                }
            }
            Err(_unknown_fn_err) => dispatch_box_python_fallback(
                function_name,
                args,
                kwargs,
                ctx.vfs,
                ctx.env,
                ctx.tool_dispatcher,
                ctx.safety_policy,
            ),
        },
    }
}

fn extract_chdir_path_arg(
    args: &[MontyObject],
    kwargs: &[(MontyObject, MontyObject)],
) -> Option<String> {
    if let Some(first) = args.first() {
        return extract_str_arg(first);
    }
    for (k, v) in kwargs {
        if k.as_ref().as_str() == Some(KWARG_PATH) {
            return extract_str_arg(v);
        }
    }
    None
}

fn try_dispatch_virtual_os_call(
    function_name: &str,
    args: &[MontyObject],
    kwargs: &[(MontyObject, MontyObject)],
    ctx: &mut BoxFunctionCallEnv<'_, '_>,
) -> Option<ExtFunctionResult> {
    let result = match function_name {
        "__os_getcwd" => ExtFunctionResult::Return(MontyObject::string(ctx.env.cwd.clone())),
        "__os_chdir" => {
            let Some(target) = extract_chdir_path_arg(args, kwargs) else {
                return Some(ExtFunctionResult::Error(MontyException::new(
                    ExcType::TypeError,
                    Some("chdir: path should be string or PathLike".to_owned()),
                )));
            };
            if target.is_empty() {
                return Some(ExtFunctionResult::Error(MontyException::new(
                    ExcType::FileNotFoundError,
                    Some("No such file or directory: ''".to_owned()),
                )));
            }
            let resolved = match resolve_confined_box_path(ctx.env, ctx.safety_policy, &target) {
                Ok(p) => p,
                Err(exc) => return Some(ExtFunctionResult::Error(exc)),
            };
            if !ctx.vfs.exists(&resolved) {
                return Some(ExtFunctionResult::Error(MontyException::new(
                    ExcType::FileNotFoundError,
                    Some(format!("No such file or directory: '{target}'")),
                )));
            }
            if !ctx.vfs.is_dir(&resolved) {
                return Some(ExtFunctionResult::Error(MontyException::new(
                    ExcType::NotADirectoryError,
                    Some(format!("Not a directory: '{target}'")),
                )));
            }
            if !ctx.env.cwd.is_empty() {
                ctx.env
                    .vars
                    .insert(ENV_KEY_OLDPWD.to_owned(), ctx.env.cwd.clone());
            }
            ctx.env.cwd.clone_from(&resolved);
            ctx.env
                .vars
                .insert(ENV_KEY_PWD.to_owned(), resolved.clone());
            ExtFunctionResult::Return(MontyObject::string(resolved))
        }
        "__os_path_exists" => {
            let Some(p) = args.first().and_then(extract_str_arg) else {
                return Some(ExtFunctionResult::Return(MontyObject::bool(false)));
            };
            let exists = match resolve_confined_box_path(ctx.env, ctx.safety_policy, &p) {
                Ok(res) => ctx.vfs.exists(&res),
                Err(_err) => false,
            };
            ExtFunctionResult::Return(MontyObject::bool(exists))
        }
        "__os_path_isfile" => {
            let Some(p) = args.first().and_then(extract_str_arg) else {
                return Some(ExtFunctionResult::Return(MontyObject::bool(false)));
            };
            let is_file = match resolve_confined_box_path(ctx.env, ctx.safety_policy, &p) {
                Ok(res) => ctx.vfs.exists(&res) && !ctx.vfs.is_dir(&res),
                Err(_err) => false,
            };
            ExtFunctionResult::Return(MontyObject::bool(is_file))
        }
        "__os_path_isdir" => {
            let Some(p) = args.first().and_then(extract_str_arg) else {
                return Some(ExtFunctionResult::Return(MontyObject::bool(false)));
            };
            let is_dir = match resolve_confined_box_path(ctx.env, ctx.safety_policy, &p) {
                Ok(res) => ctx.vfs.is_dir(&res),
                Err(_err) => false,
            };
            ExtFunctionResult::Return(MontyObject::bool(is_dir))
        }
        "__os_listdir" => {
            let dir_arg = match args.first().and_then(extract_str_arg) {
                Some(d) => d,
                None => CURRENT_DIR_DOT.to_owned(),
            };
            let resolved = match resolve_confined_box_path(ctx.env, ctx.safety_policy, &dir_arg) {
                Ok(p) => p,
                Err(exc) => return Some(ExtFunctionResult::Error(exc)),
            };
            let entries = match ctx.vfs.read_dir(&resolved) {
                Ok(list) => list,
                Err(err) => return Some(ExtFunctionResult::Error(box_err_to_monty_exc(&err))),
            };
            let mut names: Vec<String> = entries.into_iter().map(|e| e.name).collect();
            names.sort();
            ExtFunctionResult::Return(MontyObject::list(
                names.into_iter().map(MontyObject::string),
            ))
        }
        "__os_mkdir" => {
            let Some(dir_arg) = args.first().and_then(extract_str_arg) else {
                return Some(ExtFunctionResult::Return(MontyObject::none()));
            };
            let resolved = match resolve_confined_box_path(ctx.env, ctx.safety_policy, &dir_arg) {
                Ok(p) => p,
                Err(exc) => return Some(ExtFunctionResult::Error(exc)),
            };
            if let Err(err) = ctx.vfs.mkdir_p(&resolved) {
                return Some(ExtFunctionResult::Error(box_err_to_monty_exc(&err)));
            }
            ExtFunctionResult::Return(MontyObject::none())
        }
        "__os_remove" => {
            let Some(path_arg) = args.first().and_then(extract_str_arg) else {
                return Some(ExtFunctionResult::Return(MontyObject::none()));
            };
            let resolved = match resolve_confined_box_path(ctx.env, ctx.safety_policy, &path_arg) {
                Ok(p) => p,
                Err(exc) => return Some(ExtFunctionResult::Error(exc)),
            };
            if let Err(err) = ctx.vfs.remove_file(&resolved) {
                return Some(ExtFunctionResult::Error(box_err_to_monty_exc(&err)));
            }
            ExtFunctionResult::Return(MontyObject::none())
        }
        _ => return None,
    };
    Some(result)
}

fn handle_replace_file_content(
    args: &[MontyObject],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
    safety_policy: Option<&CommandSafetyPolicy>,
) -> ExtFunctionResult {
    let (Some(path_str), Some(target), Some(replacement)) = (
        args.first().and_then(extract_str_arg),
        args.get(1).and_then(extract_str_arg),
        args.get(2).and_then(extract_str_arg),
    ) else {
        return ExtFunctionResult::Error(MontyException::new(
            ExcType::TypeError,
            Some("replace_file_content(path, target, replacement) missing arguments".to_owned()),
        ));
    };
    let resolved = match resolve_confined_box_path(env, safety_policy, &path_str) {
        Ok(p) => p,
        Err(exc) => return ExtFunctionResult::Error(exc),
    };
    let content = match vfs.read_to_string(&resolved) {
        Ok(s) => s,
        Err(err) => return ExtFunctionResult::Error(box_err_to_monty_exc(&err)),
    };
    let count = content.matches(&target).count();
    let updated = content.replace(&target, &replacement);
    if let Err(err) = vfs.write_file(&resolved, updated.as_bytes()) {
        return ExtFunctionResult::Error(box_err_to_monty_exc(&err));
    }
    let count_i64 = match i64::try_from(count) {
        Ok(v) => v,
        Err(err) => {
            tracing::warn!(
                ?err,
                count,
                "replace_file_content match count overflowed i64"
            );
            0
        }
    };
    ExtFunctionResult::Return(MontyObject::int(count_i64))
}

#[derive(serde::Serialize)]
struct BoxShellExecWire<'a> {
    command: &'a str,
    exit_code: i32,
    stdout: &'a str,
    stderr: &'a str,
}

fn serialize_box_wire<T: serde::Serialize>(dto: &T) -> serde_json::Value {
    match serde_json::to_value(dto) {
        Ok(val) => val,
        Err(err) => {
            tracing::warn!(?err, "failed serializing flm_box_python wire DTO");
            serde_json::Value::Object(serde_json::Map::new())
        }
    }
}

fn dispatch_box_python_fallback(
    function_name: &str,
    args: &[MontyObject],
    kwargs: &[(MontyObject, MontyObject)],
    vfs: &dyn BoxVfs,
    env: &mut BoxEnv,
    tool_dispatcher: &mut Option<BoxPythonToolDispatcher<'_>>,
    safety_policy: Option<&CommandSafetyPolicy>,
) -> ExtFunctionResult {
    let resolved_name =
        super::super::flm_box_python_standalone::resolve_canonical_bridge_tool(function_name)
            .unwrap_or(function_name);
    if let Some(mobile_tool) =
        super::super::flm_box_python_standalone::resolve_mobile_host_tool(resolved_name)
    {
        let params = build_box_python_tool_args(mobile_tool, args, kwargs);
        if let Some(disp) = tool_dispatcher.as_mut() {
            let res_json = disp(mobile_tool, &params);
            return ExtFunctionResult::Return(crate::tools::python_bridge::json_to_monty(
                &res_json,
            ));
        }
        return ExtFunctionResult::Error(
            MontyHostBridgeError::unavailable(
                "mobile",
                mobile_tool,
                "mobile bridge requires an attached host dispatcher",
            )
            .into_monty_exception(),
        );
    }
    if resolved_name == "shell" && tool_dispatcher.is_none() {
        let params = build_box_python_tool_args(resolved_name, args, kwargs);
        let Some(cmd_str) = params
            .get("command")
            .or_else(|| params.get("cmd"))
            .and_then(serde_json::Value::as_str)
        else {
            return ExtFunctionResult::Error(MontyException::new(
                ExcType::TypeError,
                Some("tools.shell() missing required string argument 'command'".to_owned()),
            ));
        };
        let default_policy;
        let policy = if let Some(explicit) = safety_policy {
            explicit
        } else {
            default_policy =
                CommandSafetyPolicy::new(AllowedWorkspaceRoots::new(vec![env.cwd.clone()]));
            &default_policy
        };
        let broker = AutomatedApprovalBroker::new(CommandApprovalDecision::Deny);
        let out = match execute_pipeline_with_policy(cmd_str, vfs, env, policy, &broker) {
            Ok(cmd_out) => serialize_box_wire(&BoxShellExecWire {
                command: cmd_str,
                exit_code: cmd_out.exit_code,
                stdout: &cmd_out.stdout,
                stderr: &cmd_out.stderr,
            }),
            Err(err) => serialize_box_wire(&BoxShellExecWire {
                command: cmd_str,
                exit_code: flm_box::EXIT_CODE_ERROR,
                stdout: "",
                stderr: &err.to_string(),
            }),
        };
        return ExtFunctionResult::Return(crate::tools::python_bridge::json_to_monty(&out));
    }
    if SANDBOXED_PYTHON_TOOL_NAMES.contains(&resolved_name)
        || matches!(
            resolved_name,
            "read_file" | "write_file" | "file_read" | "file_write" | "consult_advisor"
        )
    {
        let params = build_box_python_tool_args(resolved_name, args, kwargs);
        if let Some(disp) = tool_dispatcher.as_mut() {
            let res_json = disp(resolved_name, &params);
            return ExtFunctionResult::Return(crate::tools::python_bridge::json_to_monty(
                &res_json,
            ));
        }
        return match super::super::flm_box_python_standalone::dispatch_standalone_box_python_tool(
            resolved_name,
            &params,
            vfs,
            env,
            safety_policy,
        ) {
            Ok(res_json) => {
                ExtFunctionResult::Return(crate::tools::python_bridge::json_to_monty(&res_json))
            }
            Err(exc) => ExtFunctionResult::Error(exc),
        };
    }
    ExtFunctionResult::Error(MontyException::new(
        ExcType::NameError,
        Some(format!("name '{function_name}' is not defined")),
    ))
}

fn build_box_python_tool_args(
    tool_name: &str,
    args: &[MontyObject],
    kwargs: &[(MontyObject, MontyObject)],
) -> serde_json::Value {
    if kwargs.is_empty()
        && let [first] = args
        && matches!(
            monty_types::unstable::root_node(first),
            monty_types::unstable::MontyNode::Dict(_)
        )
    {
        return crate::tools::python_bridge::monty_to_json(first);
    }
    let mut map = serde_json::Map::new();
    let positional_keys: &[&str] = match tool_name {
        "calculator" => &["expression"],
        "clock" => &["format"],
        "read_skill" => &["name"],
        "discover_tools" => &["action", "group", "query"],
        "wikipedia" => &["query", "action", "lang"],
        "memory_get" => &["key"],
        "memory_put" => &["key", "value"],
        "memory_search" | "trajectory_search" | "conversation_search" => &["query"],
        "schedule" => &["prompt", "delay_seconds"],
        "manage_tasks" => &["action", "id"],
        "spawn_subagent" => &["prompt", "role"],
        "send_message" => &["to", "message"],
        "shell" => &["command"],
        "read_file" | "file_read" | "list_dir" | "fs_stat" | "fs_delete" => &["path"],
        "write_file" | "file_write" => &["path", "content"],
        "edit_file" => &["path", "old_string", "new_string"],
        "fs_copy" | "fs_move" => &["src", "dst"],
        "find_files" | "glob" | "grep" | "search_files" => &["pattern", "path"],
        _ => &["query", "path"],
    };
    for (idx, pos_val) in args.iter().enumerate() {
        if let Some(&key) = positional_keys.get(idx) {
            map.insert(
                key.to_owned(),
                crate::tools::python_bridge::monty_to_json(pos_val),
            );
        }
    }
    for (k, v) in kwargs {
        let key_str = k
            .as_ref()
            .as_str()
            .map_or_else(|| k.to_string(), str::to_owned);
        map.insert(key_str, crate::tools::python_bridge::monty_to_json(v));
    }
    serde_json::Value::Object(map)
}

fn execute_cancellable_sleep(
    args: &[MontyObject],
    cancel_flag: Option<&AtomicBool>,
) -> Result<MontyObject, MontyException> {
    let raw_secs = match args.first().map(monty_types::unstable::root_node) {
        Some(monty_types::unstable::MontyNode::Float(f)) => *f,
        Some(monty_types::unstable::MontyNode::Int(i)) => {
            const MIN_SLEEP_INT_SECS: i64 = -3600;
            const MAX_SLEEP_INT_SECS: i64 = 3600;
            let clamped = (*i).clamp(MIN_SLEEP_INT_SECS, MAX_SLEEP_INT_SECS);
            let secs_i32 = i32::try_from(clamped).map_err(|err| {
                MontyException::new(
                    ExcType::OverflowError,
                    Some(format!("sleep seconds out of range: {err}")),
                )
            })?;
            f64::from(secs_i32)
        }
        None => 0.0,
        Some(_) => {
            let got = args
                .first()
                .map_or_else(|| "None".to_owned(), ToString::to_string);
            return Err(MontyException::new(
                ExcType::TypeError,
                Some(format!("time.sleep() expected float or int, got {got}")),
            ));
        }
    };
    if raw_secs.is_nan() || raw_secs < 0.0 {
        return Err(MontyException::new(
            ExcType::ValueError,
            Some("sleep length must be non-negative".to_owned()),
        ));
    }
    let capped = raw_secs.min(MAX_SANDBOX_SLEEP_SECS);
    if capped <= 0.0 {
        return Ok(MontyObject::none());
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let total = std::time::Duration::from_secs_f64(capped);
        let deadline = std::time::Instant::now() + total;
        let poll_slice = std::time::Duration::from_millis(CANCEL_POLL_SLICE_MS);
        loop {
            if cancel_flag.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                return Err(keyboard_interrupt_exc());
            }
            let now = std::time::Instant::now();
            if now >= deadline {
                break;
            }
            let remaining = deadline.saturating_duration_since(now);
            std::thread::sleep(remaining.min(poll_slice));
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        let target_dur = std::time::Duration::from_secs_f64(capped);
        let start = flm_common::Instant::now();
        while start.elapsed() < target_dur {
            if cancel_flag.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                return Err(keyboard_interrupt_exc());
            }
            core::hint::spin_loop();
        }
    }
    Ok(MontyObject::none())
}

fn dispatch_box_stdlib_host_function(
    host_fn: crate::tools::python_stdlib::StdlibHostFunction,
    args: &[MontyObject],
    vfs: &dyn BoxVfs,
    env: &BoxEnv,
    safety_policy: Option<&CommandSafetyPolicy>,
    cancel_flag: Option<&AtomicBool>,
) -> Result<MontyObject, MontyException> {
    use crate::tools::python_stdlib::{StdlibHostFunction, try_handle_pure_stdlib_function};
    if host_fn == StdlibHostFunction::OsGetenv {
        let key = args.first().and_then(extract_str_arg).ok_or_else(|| {
            MontyException::new(
                ExcType::TypeError,
                Some("os.getenv() missing required argument 'key'".to_owned()),
            )
        })?;
        if let Some(val) = env.vars.get(&key) {
            return Ok(MontyObject::string(val.clone()));
        }
        if key == ENV_KEY_PWD {
            return Ok(MontyObject::string(env.cwd.clone()));
        }
        return match args.get(1) {
            Some(default_val) => Ok(default_val.clone()),
            None => Ok(MontyObject::none()),
        };
    }
    if host_fn == StdlibHostFunction::TimeSleep {
        return execute_cancellable_sleep(args, cancel_flag);
    }
    if let Some(pure_res) = try_handle_pure_stdlib_function(host_fn, args, &env.cwd) {
        return pure_res;
    }
    match host_fn {
        StdlibHostFunction::OsPathGetsize => {
            let p = args.first().and_then(extract_str_arg).ok_or_else(|| {
                MontyException::new(
                    ExcType::TypeError,
                    Some("os.path.getsize() missing required argument 'path'".to_owned()),
                )
            })?;
            let resolved = resolve_confined_box_path(env, safety_policy, &p)?;
            let bytes = vfs
                .read_file(&resolved)
                .map_err(|e| box_err_to_monty_exc(&e))?;
            let size_i64 = i64::try_from(bytes.len()).map_err(|conv_err| {
                MontyException::new(
                    ExcType::OverflowError,
                    Some(format!("file size overflow: {conv_err}")),
                )
            })?;
            Ok(MontyObject::int(size_i64))
        }
        StdlibHostFunction::OsRename | StdlibHostFunction::ShutilCopy => {
            let is_move = host_fn == StdlibHostFunction::OsRename;
            let (Some(src), Some(dst)) = (
                args.first().and_then(extract_str_arg),
                args.get(1).and_then(extract_str_arg),
            ) else {
                return Err(MontyException::new(
                    ExcType::TypeError,
                    Some("missing (src, dst) arguments".to_owned()),
                ));
            };
            let src_res = resolve_confined_box_path(env, safety_policy, &src)?;
            let dst_res = resolve_confined_box_path(env, safety_policy, &dst)?;
            let bytes = vfs
                .read_file(&src_res)
                .map_err(|e| box_err_to_monty_exc(&e))?;
            vfs.write_file(&dst_res, &bytes)
                .map_err(|e| box_err_to_monty_exc(&e))?;
            if is_move {
                vfs.remove_file(&src_res)
                    .map_err(|e| box_err_to_monty_exc(&e))?;
                Ok(MontyObject::none())
            } else {
                Ok(MontyObject::string(dst))
            }
        }
        StdlibHostFunction::ShutilRmtree => {
            let Some(target) = args.first().and_then(extract_str_arg) else {
                return Err(MontyException::new(
                    ExcType::TypeError,
                    Some("shutil.rmtree(path) missing argument".to_owned()),
                ));
            };
            let resolved = resolve_confined_box_path(env, safety_policy, &target)?;
            vfs.remove_dir_all(&resolved)
                .map_err(|e| box_err_to_monty_exc(&e))?;
            Ok(MontyObject::none())
        }
        StdlibHostFunction::OsWalk => {
            let top = args
                .first()
                .and_then(extract_str_arg)
                .unwrap_or_else(|| CURRENT_DIR_DOT.to_owned());
            let resolved_top = resolve_confined_box_path(env, safety_policy, &top)?;
            let mut tuples = Vec::new();
            let mut visited = 0usize;
            collect_box_walk_tuples(
                vfs,
                &resolved_top,
                &top,
                &mut tuples,
                &mut visited,
                flm_config::DEFAULT_MAX_TRAVERSAL_ENTRIES,
            )?;
            Ok(MontyObject::list(tuples))
        }
        StdlibHostFunction::GlobGlob => {
            let pattern = args
                .first()
                .and_then(extract_str_arg)
                .unwrap_or_else(|| DEFAULT_GLOB_ALL_PATTERN.to_owned());
            let clean_pat = pattern
                .strip_prefix(CURRENT_DIR_SLASH_PREFIX)
                .unwrap_or(pattern.as_str());
            let confined_cwd = super::resolve_confined_box_glob_root(env, safety_policy, &pattern)?;
            let dir_probe = match clean_pat.find(GLOB_META_CHARS) {
                Some(meta_idx) => {
                    let before_meta = clean_pat.get(..meta_idx).unwrap_or("");
                    match before_meta.rfind(PATH_SEP_CHAR) {
                        Some(slash_idx) => before_meta.get(..=slash_idx).unwrap_or(CURRENT_DIR_DOT),
                        None => CURRENT_DIR_DOT,
                    }
                }
                None => clean_pat,
            };
            let _confined_probe = resolve_confined_box_path(env, safety_policy, dir_probe)?;
            let mut matches = Vec::new();
            let mut visited = 0usize;
            collect_box_glob_matches(
                vfs,
                &confined_cwd,
                "",
                clean_pat,
                &mut matches,
                &mut visited,
                flm_config::DEFAULT_MAX_TRAVERSAL_ENTRIES,
            )?;
            matches.sort();
            Ok(MontyObject::list(
                matches.into_iter().map(MontyObject::string),
            ))
        }
        StdlibHostFunction::HttpServerStart => {
            let dir_arg = args
                .get(HTTP_SERVER_DIR_ARG_INDEX)
                .and_then(extract_str_arg)
                .unwrap_or_else(|| CURRENT_DIR_DOT.to_owned());
            let confined_dir = resolve_confined_box_path(env, safety_policy, &dir_arg)?;
            let mut confined_args = args.to_vec();
            if confined_args.len() > HTTP_SERVER_DIR_ARG_INDEX {
                if let Some(slot) = confined_args.get_mut(HTTP_SERVER_DIR_ARG_INDEX) {
                    *slot = MontyObject::string(confined_dir);
                }
            } else {
                while confined_args.len() < HTTP_SERVER_DIR_ARG_INDEX {
                    confined_args.push(MontyObject::none());
                }
                confined_args.push(MontyObject::string(confined_dir));
            }
            crate::tools::python_stdlib::execute_box_vfs_http_server_start(&confined_args, vfs, env)
        }
        StdlibHostFunction::HttpServerStop => {
            crate::tools::python_stdlib::execute_sandboxed_http_server_stop(args)
        }
        StdlibHostFunction::OsPathJoin
        | StdlibHostFunction::OsPathBasename
        | StdlibHostFunction::OsPathDirname
        | StdlibHostFunction::OsPathSplitext
        | StdlibHostFunction::OsPathAbspath
        | StdlibHostFunction::OsGetenv
        | StdlibHostFunction::HashlibSha256Hex
        | StdlibHostFunction::HashlibSha1Hex
        | StdlibHostFunction::HashlibMd5Hex
        | StdlibHostFunction::TimeTime
        | StdlibHostFunction::TimeSleep
        | StdlibHostFunction::TimeStrftime
        | StdlibHostFunction::TimeParseIso
        | StdlibHostFunction::UuidUuid4
        | StdlibHostFunction::BuiltinDir
        | StdlibHostFunction::BuiltinVars
        | StdlibHostFunction::BuiltinCallable => Ok(MontyObject::none()),
    }
}

fn collect_box_walk_tuples(
    vfs: &dyn BoxVfs,
    abs_dir: &str,
    display_dir: &str,
    out: &mut Vec<MontyObject>,
    visited_entries: &mut usize,
    max_entries: usize,
) -> Result<(), MontyException> {
    let entries = vfs
        .read_dir(abs_dir)
        .map_err(|err| box_err_to_monty_exc(&err))?;
    let mut subdirs = Vec::new();
    let mut files = Vec::new();
    for entry in entries {
        *visited_entries = visited_entries.saturating_add(1);
        if *visited_entries > max_entries {
            return Err(MontyException::new(
                ExcType::RuntimeError,
                Some(format!(
                    "os.walk exceeded maximum traversal budget of {max_entries} entries"
                )),
            ));
        }
        let child_abs = if abs_dir == PATH_SEP_STR {
            format!("{PATH_SEP_STR}{}", entry.name)
        } else {
            format!("{abs_dir}{PATH_SEP_STR}{}", entry.name)
        };
        if entry.is_dir() {
            subdirs.push((entry.name, child_abs));
        } else {
            files.push(entry.name);
        }
    }
    subdirs.sort_by(|a, b| a.0.cmp(&b.0));
    files.sort();
    let dir_objs = subdirs.iter().map(|(n, _)| MontyObject::string(n.clone()));
    let file_objs = files.into_iter().map(MontyObject::string);
    out.push(MontyObject::tuple([
        MontyObject::string(display_dir),
        MontyObject::list(dir_objs),
        MontyObject::list(file_objs),
    ]));
    for (sub_name, sub_abs) in subdirs {
        let sub_disp = if display_dir == CURRENT_DIR_DOT || display_dir.is_empty() {
            sub_name
        } else {
            format!(
                "{}{PATH_SEP_STR}{sub_name}",
                display_dir.trim_end_matches(PATH_SEP_CHAR)
            )
        };
        collect_box_walk_tuples(vfs, &sub_abs, &sub_disp, out, visited_entries, max_entries)?;
    }
    Ok(())
}

fn collect_box_glob_matches(
    vfs: &dyn BoxVfs,
    abs_dir: &str,
    rel_prefix: &str,
    clean_pat: &str,
    out: &mut Vec<String>,
    visited_entries: &mut usize,
    max_entries: usize,
) -> Result<(), MontyException> {
    let is_recursive = clean_pat.contains(RECURSIVE_GLOB_DOUBLESTAR);
    let entries = vfs
        .read_dir(abs_dir)
        .map_err(|err| box_err_to_monty_exc(&err))?;
    for entry in entries {
        *visited_entries = visited_entries.saturating_add(1);
        if *visited_entries > max_entries {
            return Err(MontyException::new(
                ExcType::RuntimeError,
                Some(format!(
                    "glob.glob exceeded maximum traversal budget of {max_entries} entries"
                )),
            ));
        }
        let rel = if rel_prefix.is_empty() {
            entry.name.clone()
        } else {
            format!("{rel_prefix}{PATH_SEP_STR}{}", entry.name)
        };
        if crate::tools::python_stdlib::glob_pattern_matches(clean_pat, &rel, &entry.name) {
            out.push(rel.clone());
        }
        if entry.is_dir() && (is_recursive || clean_pat.contains(PATH_SEP_CHAR)) {
            let child_abs = if abs_dir == PATH_SEP_STR {
                format!("{PATH_SEP_STR}{}", entry.name)
            } else {
                format!("{abs_dir}{PATH_SEP_STR}{}", entry.name)
            };
            collect_box_glob_matches(
                vfs,
                &child_abs,
                &rel,
                clean_pat,
                out,
                visited_entries,
                max_entries,
            )?;
        }
    }
    Ok(())
}
