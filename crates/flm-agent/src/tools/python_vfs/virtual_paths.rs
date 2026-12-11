#![forbid(unsafe_code)]
//! Virtual POSIX path translation between `monty 1.6.0`'s sandbox working directory
//! (`MontyRun::set_cwd` + `resolve_call_paths`) and [`crate::tools::FsSandbox`].

use std::{
    collections::BTreeSet,
    path::{Component, Path, PathBuf},
};

use monty_types::{ExcType, ExtFunctionResult, MontyException, MontyObject, OsFunctionCall};

use crate::Permission;

const DEFAULT_STAT_FILE_MODE: i64 = 0o644;
pub(crate) const DEFAULT_STAT_DIR_MODE: i64 = 0o755;
const KWARG_PATH: &str = "path";
const ERR_CHDIR_ARG_TYPE: &str = "chdir: path should be string or PathLike";
const ERR_CHDIR_MISSING_WS: &str = "os.chdir requires an active WorkspaceContext";

/// Fallback virtual POSIX mount root used when the host sandbox root is strictly nested beneath
/// [`crate::tools::python_stdlib::VIRTUAL_WORKSPACE_ROOT`] (e.g., `/workspace/myproj`), preventing
/// collisions between sandbox-internal virtual paths and real sibling host paths under `/workspace`.
pub(crate) const MONTY_VFS_FALLBACK_ROOT: &str = "/__flm_monty_vfs_root__";

/// Virtual POSIX prefix used for opened external-file handles on hosts whose absolute paths do not
/// start with `/` (for example Windows drive-letter paths when explicitly authorized outside the
/// workspace).
const MONTY_VFS_EXT_HANDLE_PREFIX: &str = "/__flm_monty_vfs_ext__/";

const POSIX_SEP_CHAR: char = '/';
const POSIX_SEP_STR: &str = "/";
const CURRENT_DIR_DOT: &str = ".";

/// Origin of a path passed to `open_file_in_sandbox`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OpenPathOrigin {
    /// Direct `__virtual_open` / `open` external function call (Monty did not apply `resolve_call_paths`).
    DirectCall,
    /// `OsFunctionCall::Open` (Monty already resolved relative paths against `MontyRun`'s virtual `cwd`).
    MontyOsCall,
}

/// Canonical host target and user-facing policy path pinned when a Python file handle is opened.
#[derive(Debug, Clone)]
pub(crate) struct OpenedFileTarget {
    pub(crate) resolved_path: PathBuf,
    pub(crate) policy_path: String,
}

/// Selects the POSIX virtual mount root exposed to `monty` for `sandbox_root`.
#[must_use]
pub(crate) fn monty_virtual_mount_root(sandbox_root: &Path) -> &'static str {
    let virtual_ws = Path::new(crate::tools::python_stdlib::VIRTUAL_WORKSPACE_ROOT);
    if sandbox_root.starts_with(virtual_ws) && sandbox_root != virtual_ws {
        MONTY_VFS_FALLBACK_ROOT
    } else {
        crate::tools::python_stdlib::VIRTUAL_WORKSPACE_ROOT
    }
}

/// Selects the POSIX virtual mount root for the active `PythonTool` state without performing host
/// filesystem I/O.
#[must_use]
pub(crate) fn monty_virtual_mount_root_for_state(
    workspace_context: Option<&crate::workspace_context::SharedWorkspaceContext>,
    tools: &std::collections::HashMap<
        crate::types::ToolName,
        std::sync::Arc<dyn crate::tool::Tool>,
    >,
) -> &'static str {
    if let Some(ws_ctx) = workspace_context {
        let root = ws_ctx.root();
        return monty_virtual_mount_root(&root);
    }
    for tool in tools.values() {
        if let Some(fw) = tool
            .as_any()
            .and_then(|a| a.downcast_ref::<crate::tools::FileWriteTool>())
        {
            return monty_virtual_mount_root(fw.sandbox().root());
        }
    }
    crate::tools::python_stdlib::VIRTUAL_WORKSPACE_ROOT
}

/// Computes the canonical POSIX virtual working directory for [`monty::MontyRun::set_cwd`]
/// and `os.getcwd()` without performing host filesystem I/O.
#[must_use]
pub(crate) fn monty_initial_virtual_cwd(
    workspace_context: Option<&crate::workspace_context::SharedWorkspaceContext>,
    tools: &std::collections::HashMap<
        crate::types::ToolName,
        std::sync::Arc<dyn crate::tool::Tool>,
    >,
) -> String {
    let mount_root = monty_virtual_mount_root_for_state(workspace_context, tools);
    if let Some(ws_ctx) = workspace_context {
        let cwd_rel = ws_ctx.cwd_relative();
        return join_virtual_mount_and_rel(mount_root, cwd_rel.as_str());
    }
    for tool in tools.values() {
        if let Some(fw) = tool
            .as_any()
            .and_then(|a| a.downcast_ref::<crate::tools::FileWriteTool>())
        {
            let cwd_rel = fw.sandbox().workspace_context().cwd_relative();
            return join_virtual_mount_and_rel(mount_root, cwd_rel.as_str());
        }
    }
    mount_root.to_owned()
}

/// Joins a canonical POSIX `mount_root` (starting with `/`, no trailing `/`) with a POSIX
/// relative subpath (`""` yields `mount_root`).
#[must_use]
fn join_virtual_mount_and_rel(mount_root: &str, rel_posix: &str) -> String {
    let trimmed = rel_posix.trim_matches(POSIX_SEP_CHAR);
    if trimmed.is_empty() {
        mount_root.to_owned()
    } else {
        format!("{mount_root}{POSIX_SEP_STR}{trimmed}")
    }
}

/// Converts a relative host [`Path`] beneath `sandbox.root()` to a normalized POSIX relative path.
#[must_use]
fn relative_path_to_posix(rel: &Path) -> String {
    let mut segments = Vec::new();
    for comp in rel.components() {
        if let Component::Normal(seg) = comp {
            segments.push(seg.to_string_lossy().into_owned());
        }
    }
    segments.join(POSIX_SEP_STR)
}

/// Encodes an already-authorized opened file target into a POSIX virtual handle path that always
/// starts with `/` (so `monty 1.6.0`'s `resolve_call_paths` and `apply_open_name` never prepend
/// `vm.env.cwd` to it) together with its user-facing policy path.
#[must_use]
pub(crate) fn encode_opened_file_handle_path(
    sandbox: &crate::tools::FsSandbox,
    resolved_path: &Path,
    raw_input_path: &str,
    next_external_id: &mut u64,
) -> (String, String) {
    match resolved_path.strip_prefix(sandbox.root()) {
        Ok(rel) => {
            let rel_posix = relative_path_to_posix(rel);
            let mount_root = monty_virtual_mount_root(sandbox.root());
            let handle_virtual_path = join_virtual_mount_and_rel(mount_root, &rel_posix);
            let policy_path = if rel_posix.is_empty() {
                CURRENT_DIR_DOT.to_owned()
            } else {
                rel_posix
            };
            return (handle_virtual_path, policy_path);
        }
        Err(strip_err) => {
            tracing::trace!(
                error = %strip_err,
                path = %resolved_path.display(),
                "opened file handle resolved outside sandbox root; encoding external handle"
            );
        }
    }

    let resolved_str = resolved_path.to_string_lossy().into_owned();
    let policy_path = if raw_input_path.trim().is_empty() {
        resolved_str.clone()
    } else {
        raw_input_path.to_owned()
    };
    if resolved_str.starts_with(POSIX_SEP_CHAR) {
        (resolved_str, policy_path)
    } else {
        *next_external_id = next_external_id.saturating_add(1);
        let handle_virtual_path = format!("{MONTY_VFS_EXT_HANDLE_PREFIX}{}", *next_external_id);
        (handle_virtual_path, policy_path)
    }
}

/// Extracts the relative subpath when `raw_os_path` resides under `mount_root`.
///
/// Rejects double-slash smuggling (`<mount_root>//etc/passwd`) by refusing remainders that begin
/// with `/`.
#[must_use]
fn strip_virtual_mount_relative<'a>(raw_os_path: &'a str, mount_root: &str) -> Option<&'a str> {
    if raw_os_path == mount_root {
        return Some("");
    }
    let after_root = raw_os_path.strip_prefix(mount_root)?;
    let rest = after_root.strip_prefix(POSIX_SEP_CHAR)?;
    if rest.starts_with(POSIX_SEP_CHAR) {
        return None;
    }
    Some(rest)
}

/// Lexically resolves a mount-root-relative POSIX path, rejecting NUL bytes, root prefixes, and
/// any `..` traversal that climbs above the workspace root.
fn normalize_mount_relative_components(rel: &str) -> Result<String, String> {
    if rel.contains('\0') {
        return Err("path contains forbidden NUL (\\0) byte".to_owned());
    }
    let mut stack = Vec::new();
    for comp in Path::new(rel).components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(seg) => stack.push(seg.to_string_lossy().into_owned()),
            Component::ParentDir => {
                if stack.pop().is_none() {
                    return Err(format!(
                        "SandboxEscape: path '{rel}' escapes workspace root"
                    ));
                }
            }
            Component::RootDir | Component::Prefix(_) => {
                return Err(format!(
                    "SandboxEscape: path '{rel}' escapes workspace root"
                ));
            }
        }
    }
    Ok(stack.join(POSIX_SEP_STR))
}

/// Produces a clone of `call` whose virtual mount paths and opened-handle keys are translated into
/// clean user-facing paths for security policy evaluation and approval UI display.
#[must_use]
pub(crate) fn translate_os_call_for_policy(
    call: &OsFunctionCall,
    mount_root: &str,
    file_table: &super::VirtualFileTable,
) -> OsFunctionCall {
    let mut translated = call.clone();
    for path in translated.fs_paths_mut() {
        if let Some(target) = file_table.lookup_opened_handle(path.as_str()) {
            *path = monty_types::MontyPath::new(target.policy_path.clone());
        } else if let Some(rel) = strip_virtual_mount_relative(path.as_str(), mount_root) {
            let display = match normalize_mount_relative_components(rel) {
                Ok(clean) if clean.is_empty() => CURRENT_DIR_DOT.to_owned(),
                Ok(clean) => clean,
                Err(_escape) => rel.to_owned(),
            };
            *path = monty_types::MontyPath::new(display);
        }
    }
    translated
}

/// Resolves a path emitted by `monty 1.6.0` inside an `OsFunctionCall` against `sandbox`,
/// strictly preserving workspace containment and rejecting `..` escapes or unauthorized host paths.
pub(crate) fn resolve_monty_os_path(
    sandbox: &crate::tools::FsSandbox,
    tool_name: &crate::types::ToolName,
    raw_os_path: &str,
    file_table: &super::VirtualFileTable,
) -> Result<PathBuf, crate::tool::ToolError> {
    if let Some(target) = file_table.lookup_opened_handle(raw_os_path) {
        let target_str = target.resolved_path.to_string_lossy();
        return sandbox.resolve_path(tool_name, target_str.as_ref());
    }

    let mount_root = monty_virtual_mount_root(sandbox.root());
    if let Some(rel) = strip_virtual_mount_relative(raw_os_path, mount_root) {
        let clean_rel = normalize_mount_relative_components(rel).map_err(|reason| {
            crate::tool::ToolError::PermissionDenied {
                name: tool_name.clone(),
                permission: Permission::ReadLocal,
                reason,
            }
        })?;
        let candidate = if clean_rel.is_empty() {
            sandbox.root().to_path_buf()
        } else {
            sandbox.root().join(&clean_rel)
        };
        let candidate_str = candidate.to_string_lossy();
        return sandbox.resolve_path(tool_name, candidate_str.as_ref());
    }

    sandbox.resolve_path(tool_name, raw_os_path)
}

/// Encodes a confined host path back into its virtual POSIX mount path so `Path.resolve()` /
/// `Path.absolute()` never expose host filesystem prefixes.
#[must_use]
fn encode_virtual_path_in_sandbox(
    sandbox: &crate::tools::FsSandbox,
    resolved_path: &Path,
) -> String {
    let mount_root = monty_virtual_mount_root(sandbox.root());
    match resolved_path.strip_prefix(sandbox.root()) {
        Ok(rel) => {
            let rel_posix = relative_path_to_posix(rel);
            join_virtual_mount_and_rel(mount_root, &rel_posix)
        }
        Err(strip_err) => {
            tracing::trace!(
                error = %strip_err,
                path = %resolved_path.display(),
                "encode_virtual_path_in_sandbox fallback for path outside sandbox root"
            );
            mount_root.to_owned()
        }
    }
}

fn extract_chdir_target_arg(
    args: &[MontyObject],
    kwargs: &[(MontyObject, MontyObject)],
) -> Option<String> {
    if let Some(first) = args.first() {
        return super::extract_monty_str(first);
    }
    for (k, v) in kwargs {
        if k.as_ref().as_str() == Some(KWARG_PATH) {
            return super::extract_monty_str(v);
        }
    }
    None
}

/// Executes `__os_chdir` against the active [`crate::workspace_context::SharedWorkspaceContext`]
/// and returns the updated canonical POSIX virtual `cwd` so `__flm_sync_os_chdir` immediately
/// synchronizes `monty 1.6.0`'s internal `vm.env.cwd`.
pub(crate) fn execute_python_os_chdir(
    args: &[MontyObject],
    kwargs: &[(MontyObject, MontyObject)],
    workspace_context: Option<&crate::workspace_context::SharedWorkspaceContext>,
    tools: &std::collections::HashMap<
        crate::types::ToolName,
        std::sync::Arc<dyn crate::tool::Tool>,
    >,
    tool_name: &crate::types::ToolName,
    file_table: &mut super::VirtualFileTable,
) -> Result<ExtFunctionResult, crate::tool::ToolError> {
    let Some(target_dir) = extract_chdir_target_arg(args, kwargs) else {
        return Ok(ExtFunctionResult::Error(MontyException::new(
            ExcType::TypeError,
            Some(ERR_CHDIR_ARG_TYPE.to_owned()),
        )));
    };
    if target_dir.is_empty() {
        return Ok(ExtFunctionResult::Error(MontyException::new(
            ExcType::FileNotFoundError,
            Some("No such file or directory: ''".to_owned()),
        )));
    }
    let fallback_ws_ctx = if workspace_context.is_none() {
        tools.values().find_map(|tool| {
            tool.as_any()
                .and_then(|a| a.downcast_ref::<crate::tools::FileWriteTool>())
                .map(|fw| fw.sandbox().workspace_context().clone())
        })
    } else {
        None
    };
    let Some(ws_ctx) = workspace_context.or(fallback_ws_ctx.as_ref()) else {
        return Err(crate::tool::ToolError::ExecutionFailed {
            name: tool_name.clone(),
            message: ERR_CHDIR_MISSING_WS.to_owned(),
        });
    };

    let ws_root = ws_ctx.root();
    let mount_root = monty_virtual_mount_root(&ws_root);
    let chdir_input: PathBuf =
        if let Some(rel) = strip_virtual_mount_relative(&target_dir, mount_root) {
            let clean_rel = normalize_mount_relative_components(rel).map_err(|reason| {
                crate::tool::ToolError::PermissionDenied {
                    name: tool_name.clone(),
                    permission: Permission::WriteLocal,
                    reason,
                }
            })?;
            if clean_rel.is_empty() {
                ws_root
            } else {
                ws_root.join(clean_rel)
            }
        } else {
            PathBuf::from(&target_dir)
        };

    match ws_ctx.chdir(&chdir_input) {
        Ok(new_abs) => {
            for tool in tools.values() {
                if let Some(fw) = tool
                    .as_any()
                    .and_then(|a| a.downcast_ref::<crate::tools::FileWriteTool>())
                    && let Err(sync_err) = fw.sandbox().workspace_context().chdir(&new_abs)
                {
                    tracing::debug!(
                        error = %sync_err,
                        path = %new_abs.display(),
                        "failed syncing FileWriteTool workspace_context after os.chdir"
                    );
                }
            }
            let new_virtual_cwd = monty_initial_virtual_cwd(workspace_context, tools);
            file_table.set_pending_chdir_sync(new_virtual_cwd.clone());
            Ok(ExtFunctionResult::Return(MontyObject::string(
                new_virtual_cwd,
            )))
        }
        Err(crate::sandbox::SandboxEscape::BaseNotFound { detail }) => {
            let exc_type = match ws_ctx.snapshot().resolve(&chdir_input) {
                Ok(existing) if existing.exists() && !existing.is_dir() => {
                    ExcType::NotADirectoryError
                }
                Ok(_) => ExcType::FileNotFoundError,
                Err(resolve_err) => {
                    tracing::trace!(error = %resolve_err, "chdir target resolve returned error");
                    ExcType::FileNotFoundError
                }
            };
            Ok(ExtFunctionResult::Error(MontyException::new(
                exc_type,
                Some(detail),
            )))
        }
        Err(err) => Err(crate::tool::ToolError::PermissionDenied {
            name: tool_name.clone(),
            permission: Permission::WriteLocal,
            reason: err.to_string(),
        }),
    }
}

fn metadata_mtime_secs(meta: &std::fs::Metadata) -> f64 {
    match meta.modified() {
        Ok(ts) => match ts.duration_since(std::time::UNIX_EPOCH) {
            Ok(dur) => dur.as_secs_f64(),
            Err(pre_epoch_err) => {
                tracing::trace!(error = %pre_epoch_err, "file mtime predates UNIX_EPOCH");
                0.0
            }
        },
        Err(io_err) => {
            tracing::trace!(error = %io_err, "platform metadata.modified() unavailable");
            0.0
        }
    }
}

/// Handles read-only `pathlib.Path` / `os` [`OsFunctionCall`] variants (`Stat`, `Exists`, `IsFile`,
/// `IsDir`, `IsSymlink`, `Iterdir`, `Resolve`, `Absolute`) under strict [`crate::tools::FsSandbox`]
/// confinement while honoring uncommitted [`super::VirtualFileTable`] writes.
pub(crate) fn handle_readonly_python_os_call(
    sandbox: &crate::tools::FsSandbox,
    tool_name: &crate::types::ToolName,
    call: &OsFunctionCall,
    file_table: &super::VirtualFileTable,
) -> Option<ExtFunctionResult> {
    match call {
        OsFunctionCall::Stat(path) => {
            let resolved =
                match resolve_monty_os_path(sandbox, tool_name, path.as_str(), file_table) {
                    Ok(p) => p,
                    Err(err) => {
                        return Some(ExtFunctionResult::Error(MontyException::new(
                            ExcType::PermissionError,
                            Some(err.to_string()),
                        )));
                    }
                };
            if let Some(staged) = file_table.staged_bytes(&resolved) {
                let size_i64 = match i64::try_from(staged.len()) {
                    Ok(sz) => sz,
                    Err(err) => {
                        return Some(ExtFunctionResult::Error(MontyException::new(
                            ExcType::OverflowError,
                            Some(format!("staged file size overflow: {err}")),
                        )));
                    }
                };
                return Some(ExtFunctionResult::Return(monty_types::file_stat(
                    DEFAULT_STAT_FILE_MODE,
                    size_i64,
                    0.0,
                )));
            }
            match std::fs::metadata(&resolved) {
                Ok(meta) if meta.is_dir() => Some(ExtFunctionResult::Return(
                    monty_types::dir_stat(DEFAULT_STAT_DIR_MODE, metadata_mtime_secs(&meta)),
                )),
                Ok(meta) => {
                    let size_i64 = match i64::try_from(meta.len()) {
                        Ok(sz) => sz,
                        Err(err) => {
                            return Some(ExtFunctionResult::Error(MontyException::new(
                                ExcType::OverflowError,
                                Some(format!("file size overflow: {err}")),
                            )));
                        }
                    };
                    Some(ExtFunctionResult::Return(monty_types::file_stat(
                        DEFAULT_STAT_FILE_MODE,
                        size_i64,
                        metadata_mtime_secs(&meta),
                    )))
                }
                Err(io_err) => Some(ExtFunctionResult::Error(MontyException::new(
                    ExcType::FileNotFoundError,
                    Some(format!(
                        "No such file or directory: '{}': {io_err}",
                        path.as_str()
                    )),
                ))),
            }
        }
        OsFunctionCall::Exists(path) => {
            let resolved =
                match resolve_monty_os_path(sandbox, tool_name, path.as_str(), file_table) {
                    Ok(p) => p,
                    Err(err) => {
                        return Some(ExtFunctionResult::Error(MontyException::new(
                            ExcType::PermissionError,
                            Some(err.to_string()),
                        )));
                    }
                };
            let exists = file_table.has_staged_write(&resolved) || resolved.exists();
            Some(ExtFunctionResult::Return(MontyObject::bool(exists)))
        }
        OsFunctionCall::IsFile(path) => {
            let resolved =
                match resolve_monty_os_path(sandbox, tool_name, path.as_str(), file_table) {
                    Ok(p) => p,
                    Err(err) => {
                        return Some(ExtFunctionResult::Error(MontyException::new(
                            ExcType::PermissionError,
                            Some(err.to_string()),
                        )));
                    }
                };
            let is_file = file_table.has_staged_write(&resolved) || resolved.is_file();
            Some(ExtFunctionResult::Return(MontyObject::bool(is_file)))
        }
        OsFunctionCall::IsDir(path) => {
            let resolved =
                match resolve_monty_os_path(sandbox, tool_name, path.as_str(), file_table) {
                    Ok(p) => p,
                    Err(err) => {
                        return Some(ExtFunctionResult::Error(MontyException::new(
                            ExcType::PermissionError,
                            Some(err.to_string()),
                        )));
                    }
                };
            let is_dir = !file_table.has_staged_write(&resolved) && resolved.is_dir();
            Some(ExtFunctionResult::Return(MontyObject::bool(is_dir)))
        }
        OsFunctionCall::IsSymlink(path) => {
            let resolved =
                match resolve_monty_os_path(sandbox, tool_name, path.as_str(), file_table) {
                    Ok(p) => p,
                    Err(err) => {
                        return Some(ExtFunctionResult::Error(MontyException::new(
                            ExcType::PermissionError,
                            Some(err.to_string()),
                        )));
                    }
                };
            let is_sym = match std::fs::symlink_metadata(&resolved) {
                Ok(meta) => meta.file_type().is_symlink(),
                Err(io_err) => {
                    tracing::trace!(error = %io_err, path = %resolved.display(), "symlink_metadata absent");
                    false
                }
            };
            Some(ExtFunctionResult::Return(MontyObject::bool(is_sym)))
        }
        OsFunctionCall::Iterdir(path) => {
            let resolved =
                match resolve_monty_os_path(sandbox, tool_name, path.as_str(), file_table) {
                    Ok(p) => p,
                    Err(err) => {
                        return Some(ExtFunctionResult::Error(MontyException::new(
                            ExcType::PermissionError,
                            Some(err.to_string()),
                        )));
                    }
                };
            if file_table.has_staged_write(&resolved) || resolved.is_file() {
                return Some(ExtFunctionResult::Error(MontyException::new(
                    ExcType::NotADirectoryError,
                    Some(format!("Not a directory: '{}'", path.as_str())),
                )));
            }
            let mut names = BTreeSet::new();
            for staged_path in file_table.staged_paths() {
                if staged_path.parent() == Some(resolved.as_path())
                    && let Some(file_name) = staged_path.file_name()
                {
                    names.insert(file_name.to_string_lossy().into_owned());
                }
            }
            match std::fs::read_dir(&resolved) {
                Ok(entries) => {
                    for entry_res in entries {
                        match entry_res {
                            Ok(entry) => {
                                names.insert(entry.file_name().to_string_lossy().into_owned());
                            }
                            Err(io_err) => {
                                return Some(ExtFunctionResult::Error(MontyException::new(
                                    ExcType::OSError,
                                    Some(format!("iterdir entry error: {io_err}")),
                                )));
                            }
                        }
                    }
                }
                Err(io_err) if names.is_empty() => {
                    return Some(ExtFunctionResult::Error(MontyException::new(
                        ExcType::FileNotFoundError,
                        Some(format!(
                            "No such file or directory: '{}': {io_err}",
                            path.as_str()
                        )),
                    )));
                }
                Err(io_err) => {
                    tracing::trace!(
                        error = %io_err,
                        path = %resolved.display(),
                        "directory exists only via staged writes during Iterdir"
                    );
                }
            }
            Some(ExtFunctionResult::Return(MontyObject::list(
                names.into_iter().map(MontyObject::path),
            )))
        }
        OsFunctionCall::Resolve(path) | OsFunctionCall::Absolute(path) => {
            let resolved =
                match resolve_monty_os_path(sandbox, tool_name, path.as_str(), file_table) {
                    Ok(p) => p,
                    Err(err) => {
                        return Some(ExtFunctionResult::Error(MontyException::new(
                            ExcType::PermissionError,
                            Some(err.to_string()),
                        )));
                    }
                };
            let virtual_path = encode_virtual_path_in_sandbox(sandbox, &resolved);
            Some(ExtFunctionResult::Return(MontyObject::path(virtual_path)))
        }
        _ => None,
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    #[test]
    fn test_resolve_monty_os_path_maps_virtual_workspace_and_rejects_escapes() -> TestResult {
        let temp = tempfile::tempdir()?;
        std::fs::create_dir_all(temp.path().join("sub_a"))?;
        let sandbox = crate::tools::FsSandbox::new(temp.path())?;
        let tool_name = crate::types::ToolName::new(crate::TOOL_NAME_PYTHON);
        let file_table = super::super::VirtualFileTable::default();

        // 1. Virtual workspace relative path resolves strictly inside tempdir
        let portal =
            resolve_monty_os_path(&sandbox, &tool_name, "/workspace/portal.html", &file_table)?;
        assert_eq!(portal, sandbox.root().join("portal.html"));

        // 2. Subdir path + upward navigation staying within workspace resolves cleanly
        let sibling = resolve_monty_os_path(
            &sandbox,
            &tool_name,
            "/workspace/sub_a/../portal.html",
            &file_table,
        )?;
        assert_eq!(sibling, sandbox.root().join("portal.html"));

        // 3. Traversal escaping workspace root must be rejected
        let escape_err = resolve_monty_os_path(
            &sandbox,
            &tool_name,
            "/workspace/../../etc/passwd",
            &file_table,
        );
        assert!(matches!(
            escape_err,
            Err(crate::tool::ToolError::PermissionDenied { .. })
        ));

        // 4. True host-absolute path outside workspace must be rejected
        let host_abs_err = resolve_monty_os_path(&sandbox, &tool_name, "/portal.html", &file_table);
        assert!(matches!(
            host_abs_err,
            Err(crate::tool::ToolError::PermissionDenied { .. })
        ));

        let etc_err = resolve_monty_os_path(&sandbox, &tool_name, "/etc/passwd", &file_table);
        assert!(matches!(
            etc_err,
            Err(crate::tool::ToolError::PermissionDenied { .. })
        ));

        // 5. Double-slash after mount root must remain strictly confined inside sandbox root
        //    (never host `/etc/passwd`) and double-slash traversal must be rejected.
        let double_slash_confined =
            resolve_monty_os_path(&sandbox, &tool_name, "/workspace//etc/passwd", &file_table)?;
        assert_eq!(
            double_slash_confined,
            sandbox.root().join("etc").join("passwd")
        );
        assert!(double_slash_confined.starts_with(sandbox.root()));

        let double_slash_escape = resolve_monty_os_path(
            &sandbox,
            &tool_name,
            "/workspace//../../etc/passwd",
            &file_table,
        );
        assert!(matches!(
            double_slash_escape,
            Err(crate::tool::ToolError::PermissionDenied { .. })
        ));
        Ok(())
    }

    #[test]
    fn test_monty_virtual_mount_root_avoids_nested_workspace_collision() {
        assert_eq!(
            monty_virtual_mount_root(Path::new("/tmp/project")),
            crate::tools::python_stdlib::VIRTUAL_WORKSPACE_ROOT
        );
        assert_eq!(
            monty_virtual_mount_root(Path::new("/workspace")),
            crate::tools::python_stdlib::VIRTUAL_WORKSPACE_ROOT
        );
        assert_eq!(
            monty_virtual_mount_root(Path::new("/workspace/nested_app")),
            MONTY_VFS_FALLBACK_ROOT
        );
    }

    #[test]
    fn test_pinned_opened_handle_survives_workspace_chdir() -> TestResult {
        let temp = tempfile::tempdir()?;
        std::fs::create_dir_all(temp.path().join("sub_a"))?;
        std::fs::create_dir_all(temp.path().join("sub_b"))?;
        let sandbox = crate::tools::FsSandbox::new(temp.path())?;
        let tool_name = crate::types::ToolName::new(crate::TOOL_NAME_PYTHON);
        let mut file_table = super::super::VirtualFileTable::default();

        let entered = sandbox.workspace_context().chdir("sub_a")?;
        assert!(entered.ends_with("sub_a"));
        let resolved_in_a = sandbox.resolve_path(&tool_name, "pinned.txt")?;
        let handle_key = file_table.register_opened_handle(&sandbox, &resolved_in_a, "pinned.txt");
        assert!(
            handle_key.starts_with(POSIX_SEP_CHAR),
            "handle key must be POSIX absolute: {handle_key}"
        );

        let moved = sandbox.workspace_context().chdir("../sub_b")?;
        assert!(moved.ends_with("sub_b"));
        let resolved_after_chdir =
            resolve_monty_os_path(&sandbox, &tool_name, &handle_key, &file_table)?;
        assert_eq!(
            resolved_after_chdir,
            sandbox.root().join("sub_a").join("pinned.txt")
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_python_tool_open_and_pathlib_stay_confined_across_chdir() -> TestResult {
        use crate::tool::Tool as _;

        let temp = tempfile::tempdir()?;
        std::fs::create_dir_all(temp.path().join("sub_a"))?;
        std::fs::create_dir_all(temp.path().join("sub_b"))?;
        let sandbox = crate::tools::FsSandbox::new(temp.path())?;
        let mut policy = crate::Policy::default_desktop();
        policy.auto_approve.insert(Permission::WriteLocal);
        let py_tool = crate::tools::PythonTool::new()
            .with_policy(policy)
            .with_sandbox(sandbox);

        // 1. Opened handle stays pinned across os.chdir, and relative pathlib.Path resolves against live cwd.
        let ok_args = serde_json::to_value(crate::tools::PythonToolArgs {
            code: concat!(
                "import os\n",
                "from pathlib import Path\n",
                "os.chdir('sub_a')\n",
                "f = open('pinned.txt', 'w')\n",
                "os.chdir('../sub_b')\n",
                "f.write('stayed_in_sub_a')\n",
                "f.close()\n",
                "Path('via_pathlib.txt').write_text('pathlib_ok')\n",
                "with open('via_pathlib.txt') as rf:\n",
                "    assert rf.read() == 'pathlib_ok'\n",
                "assert Path('via_pathlib.txt').exists()\n",
                "assert 'via_pathlib.txt' in [p.name for p in Path('.').iterdir()]\n",
                "Path('via_pathlib.txt').read_text()\n",
            )
            .to_owned(),
            inputs: None,
            session: None,
            reset_session: None,
        })?;
        let ok_res = py_tool.execute(&ok_args).await?;
        assert_eq!(ok_res["result"], "pathlib_ok");
        assert_eq!(
            std::fs::read_to_string(temp.path().join("sub_a/pinned.txt"))?,
            "stayed_in_sub_a"
        );
        assert_eq!(
            std::fs::read_to_string(temp.path().join("sub_b/via_pathlib.txt"))?,
            "pathlib_ok"
        );
        assert!(!temp.path().join("via_pathlib.txt").exists());

        // 2. Host-absolute path `/portal.html` and traversal `../../etc/passwd` remain rejected even in sub_b.
        for escape_code in [
            "from pathlib import Path\nPath('/portal.html').write_text('escape')\n",
            "from pathlib import Path\nPath('../../etc/passwd').read_text()\n",
            "with open('/portal.html', 'w') as f:\n    f.write('escape')\n",
            "import os\nos.chdir('../../etc')\n",
        ] {
            let args = serde_json::to_value(crate::tools::PythonToolArgs {
                code: escape_code.to_owned(),
                inputs: None,
                session: None,
                reset_session: None,
            })?;
            let err = py_tool.execute(&args).await;
            assert!(
                matches!(err, Err(crate::tool::ToolError::PermissionDenied { .. })),
                "escape code `{escape_code}` must fail with PermissionDenied, got: {err:?}"
            );
        }
        Ok(())
    }
}
