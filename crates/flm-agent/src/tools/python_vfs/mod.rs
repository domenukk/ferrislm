#![forbid(unsafe_code)]
//! Virtual sandboxed file I/O (`open`) and `replace_file_content` bridge for the embedded `monty` Python runtime (`L91.B.1`, `L91.B.2`).

use monty_types::{ExtFunctionResult, MontyFileHandle, MontyObject};

use crate::{Permission, TOOL_NAME_PYTHON};

/// Performs an atomic write-replace of `data` to `resolved_path` confined within `sandbox` (`L91.B.1`, `L91.B.2`).
///
/// # Errors
/// Returns [`crate::tool::ToolError`] if directory creation, temporary file creation, atomic rename,
/// or post-write TOCTOU sandbox verification fails.
pub fn atomic_write_sandboxed(
    sandbox: &crate::tools::FsSandbox,
    tool_name: &crate::types::ToolName,
    resolved_path: &std::path::Path,
    data: &[u8],
) -> Result<Option<crate::tools::fs::RevertHandle>, crate::tool::ToolError> {
    if crate::tools::fs::is_protected_config_resolved_path(resolved_path, sandbox.root()) {
        return Err(crate::tool::ToolError::PermissionDenied {
            name: tool_name.clone(),
            permission: Permission::WriteLocal,
            reason: crate::tools::fs::ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED.to_owned(),
        });
    }
    let parent = resolved_path
        .parent()
        .ok_or_else(|| crate::tool::ToolError::ExecutionFailed {
            name: tool_name.clone(),
            message: format!("path '{}' has no parent directory", resolved_path.display()),
        })?;
    std::fs::create_dir_all(parent).map_err(|err| crate::tool::ToolError::ExecutionFailed {
        name: tool_name.clone(),
        message: format!("failed to create parent directories: {err}"),
    })?;
    sandbox.verify_post_write(tool_name, parent)?;

    let rel_path = match resolved_path.strip_prefix(sandbox.root()) {
        Ok(p) => p.to_string_lossy().into_owned(),
        Err(strip_err) => {
            tracing::trace!("strip_prefix failed for resolved path: {strip_err}");
            resolved_path.to_string_lossy().into_owned()
        }
    };

    let old_bytes = match std::fs::read(resolved_path) {
        Ok(bytes) => Some(bytes),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
        Err(err) => {
            tracing::warn!("failed reading existing file for diff: {err}");
            None
        }
    };
    let old_content = match old_bytes.as_deref() {
        Some(b) => match std::str::from_utf8(b) {
            Ok(s) => s,
            Err(utf_err) => {
                tracing::warn!("existing file is not valid utf-8 for diff: {utf_err}");
                ""
            }
        },
        None => "",
    };
    let new_content = match std::str::from_utf8(data) {
        Ok(s) => s,
        Err(utf_err) => {
            tracing::warn!("written data is not valid utf-8 for diff: {utf_err}");
            ""
        }
    };
    let unified_diff = flm_config::compute_unified_diff(&rel_path, old_content, new_content);
    let (lines_added, lines_removed) = crate::tools::fs::count_diff_stats(&unified_diff);

    let vcs_guard = sandbox.begin_vcs_tool_step(tool_name.as_str(), None);
    let mode = crate::tools::fs::ledger::perform_atomic_write_bytes(
        tool_name,
        resolved_path,
        data,
        &rel_path,
    )?;
    sandbox.verify_post_write(tool_name, resolved_path)?;
    let revert_handle = sandbox.finish_vcs_tool_step(tool_name.as_str(), vcs_guard);

    let write_kind = if old_bytes.is_some() {
        crate::tools::fs::ledger::FileWriteKind::Overwrite
    } else {
        crate::tools::fs::ledger::FileWriteKind::Create
    };
    let actor = sandbox.effective_actor(tool_name.as_str());
    let event = sandbox.ledger().record_write(
        &rel_path,
        write_kind,
        (old_bytes.as_deref(), data),
        (lines_added, lines_removed),
        mode,
        actor,
    );
    if event.seq == 0 {
        return Err(crate::tool::ToolError::Internal {
            name: tool_name.clone(),
            message: "ledger write sequence must be non-zero".to_owned(),
        });
    }
    Ok(revert_handle)
}

/// High-level file content replacement helper backed by [`crate::tools::FsSandbox`] atomic write-replace (`L91.B.2`).
///
/// Replaces `target` with `replacement` in `path` (up to `count` occurrences when specified, or all
/// occurrences when `count` is `None`), returning the exact number of replacements applied.
///
/// # Errors
/// Returns [`crate::tool::ToolError::InvalidArgs`] (mapped to Python `ValueError`) if `target` is empty
/// or not found in `path`, or [`crate::tool::ToolError::PermissionDenied`] on sandbox escape.
pub fn replace_file_content(
    sandbox: &crate::tools::FsSandbox,
    path: &str,
    target: &str,
    replacement: &str,
    count: Option<usize>,
) -> Result<usize, crate::tool::ToolError> {
    let tool_name = crate::types::ToolName::new(TOOL_NAME_PYTHON);
    if crate::tools::fs::is_ferrislm_path(path) {
        return Err(crate::tool::ToolError::PermissionDenied {
            name: tool_name,
            permission: Permission::WriteLocal,
            reason: crate::tools::fs::ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED.to_owned(),
        });
    }
    let resolved_path = sandbox.resolve_path(&tool_name, path)?;
    if !resolved_path.exists() {
        return Err(crate::tool::ToolError::NotFound {
            name: tool_name,
            detail: format!("file '{path}' does not exist"),
        });
    }
    let content = std::fs::read_to_string(&resolved_path).map_err(|err| {
        crate::tool::ToolError::ExecutionFailed {
            name: tool_name.clone(),
            message: format!("failed to read '{path}': {err}"),
        }
    })?;
    if target.is_empty() || !content.contains(target) {
        return Err(crate::tool::ToolError::InvalidArgs {
            name: tool_name,
            reason: format!("target substring not found in '{path}'"),
        });
    }
    let total_matches = content.matches(target).count();
    let (applied, updated) = match count {
        Some(0) => (0, content),
        Some(expected) => {
            if total_matches != expected {
                return Err(crate::tool::ToolError::InvalidArgs {
                    name: tool_name,
                    reason: format!(
                        "target substring matched {total_matches} occurrences in '{path}', but expected_count={expected}"
                    ),
                });
            }
            (expected, content.replace(target, replacement))
        }
        None => {
            if total_matches > 1 {
                return Err(crate::tool::ToolError::InvalidArgs {
                    name: tool_name,
                    reason: format!(
                        "target substring matched {total_matches} occurrences in '{path}'; expected 1 (pass expected_count={total_matches} to replace all)"
                    ),
                });
            }
            (total_matches, content.replace(target, replacement))
        }
    };
    if applied > 0 {
        let handle =
            atomic_write_sandboxed(sandbox, &tool_name, &resolved_path, updated.as_bytes())?;
        if handle.is_none() && sandbox.vcs_engine().is_some() {
            return Err(crate::tool::ToolError::Internal {
                name: tool_name,
                message: "revert handle expected when vcs is enabled".to_owned(),
            });
        }
    }
    Ok(applied)
}

/// Tracks staged virtual file handles opened inside embedded Python (`L91.B.1`).
#[derive(Debug, Default)]
pub struct VirtualFileTable {
    staged_writes: std::collections::BTreeMap<std::path::PathBuf, Vec<u8>>,
    dirty: std::collections::BTreeSet<std::path::PathBuf>,
    active_write_handles: std::collections::BTreeSet<std::path::PathBuf>,
    opened_handles: std::collections::BTreeMap<String, virtual_paths::OpenedFileTarget>,
    next_external_handle_id: u64,
    pending_chdir_sync_path: Option<String>,
}

impl VirtualFileTable {
    /// Stages or updates in-memory content for `path`, marking it dirty.
    pub fn stage_write(&mut self, path: std::path::PathBuf, data: Vec<u8>) {
        self.dirty.insert(path.clone());
        self.staged_writes.insert(path, data);
    }

    /// Marks `path` as having an active open writable file handle whose buffer was already initialized at `open()` time.
    pub fn register_open_write_handle(&mut self, path: std::path::PathBuf, initial_bytes: Vec<u8>) {
        self.active_write_handles.insert(path.clone());
        self.stage_write(path, initial_bytes);
    }

    /// Registers an opened file handle's resolved host target and returns the POSIX absolute virtual
    /// path placed into [`MontyFileHandle::path`] so `monty 1.6.0` preserves handle identity across
    /// `resolve_call_paths` and subsequent `os.chdir()` calls.
    pub(crate) fn register_opened_handle(
        &mut self,
        sandbox: &crate::tools::FsSandbox,
        resolved_path: &std::path::Path,
        raw_input_path: &str,
    ) -> String {
        let (handle_virtual_path, policy_path) = virtual_paths::encode_opened_file_handle_path(
            sandbox,
            resolved_path,
            raw_input_path,
            &mut self.next_external_handle_id,
        );
        self.opened_handles.insert(
            handle_virtual_path.clone(),
            virtual_paths::OpenedFileTarget {
                resolved_path: resolved_path.to_path_buf(),
                policy_path,
            },
        );
        handle_virtual_path
    }

    pub(crate) fn lookup_opened_handle(
        &self,
        virtual_path: &str,
    ) -> Option<&virtual_paths::OpenedFileTarget> {
        self.opened_handles.get(virtual_path)
    }

    pub(crate) fn set_pending_chdir_sync(&mut self, virtual_cwd: String) {
        self.pending_chdir_sync_path = Some(virtual_cwd);
    }

    pub(crate) fn take_matching_chdir_sync(&mut self, stat_path: &str) -> bool {
        if self.pending_chdir_sync_path.as_deref() == Some(stat_path) {
            self.pending_chdir_sync_path = None;
            true
        } else {
            false
        }
    }

    pub(crate) fn staged_bytes(&self, resolved_path: &std::path::Path) -> Option<&[u8]> {
        self.staged_writes.get(resolved_path).map(Vec::as_slice)
    }

    pub(crate) fn has_staged_write(&self, resolved_path: &std::path::Path) -> bool {
        self.staged_writes.contains_key(resolved_path)
    }

    pub(crate) fn staged_paths(&self) -> impl Iterator<Item = &std::path::PathBuf> {
        self.staged_writes.keys()
    }

    /// Flushes all staged write buffers atomically via `sandbox`.
    ///
    /// # Errors
    /// Returns [`crate::tool::ToolError`] if any staged buffer fails atomic flush.
    pub fn flush_all(
        &mut self,
        sandbox: &crate::tools::FsSandbox,
        tool_name: &crate::types::ToolName,
    ) -> Result<(), crate::tool::ToolError> {
        let dirty_paths: Vec<_> = std::mem::take(&mut self.dirty).into_iter().collect();
        for resolved_path in &dirty_paths {
            if let Some(bytes) = self.staged_writes.get(resolved_path) {
                let handle = atomic_write_sandboxed(
                    sandbox,
                    tool_name,
                    resolved_path.as_path(),
                    bytes.as_slice(),
                )?;
                if handle.is_none() && sandbox.vcs_engine().is_some() {
                    return Err(crate::tool::ToolError::Internal {
                        name: tool_name.clone(),
                        message: "revert handle expected when vcs is enabled".to_owned(),
                    });
                }
            }
        }
        Ok(())
    }
}

pub(crate) fn extract_monty_str(obj: &MontyObject) -> Option<String> {
    match monty_types::unstable::root_node(obj) {
        monty_types::unstable::MontyNode::String(s) | monty_types::unstable::MontyNode::Path(s) => {
            Some(s.clone())
        }
        _ => None,
    }
}

/// Parses positional and keyword arguments to Python `open(file, mode='r', encoding=None)`,
/// returning `(path_str, file_mode, is_exclusive)`.
///
/// # Errors
/// Returns [`monty_types::MontyException`] (`TypeError` or `ValueError`) if `file` is missing/invalid,
/// `mode` is invalid, or `encoding` is not UTF-8.
pub(crate) fn parse_python_open_args(
    args: &[MontyObject],
    kwargs: &[(MontyObject, MontyObject)],
) -> Result<(String, monty_types::FileMode, bool), monty_types::MontyException> {
    let mut raw_path = args.first().and_then(extract_monty_str);
    if !args.is_empty() && raw_path.is_none() {
        return Err(monty_types::MontyException::new(
            monty_types::ExcType::TypeError,
            Some("open() argument 'file' must be str or Path".to_owned()),
        ));
    }
    let mut raw_mode = if let Some(second) = args.get(1) {
        let Some(m) = extract_monty_str(second) else {
            return Err(monty_types::MontyException::new(
                monty_types::ExcType::TypeError,
                Some("open() argument 'mode' must be str".to_owned()),
            ));
        };
        m
    } else {
        String::from("r")
    };
    let mut raw_encoding = args.get(2).and_then(extract_monty_str);
    for (k, v) in kwargs {
        if let Some(key) = k.as_ref().as_str() {
            match key {
                "file" | "path" => raw_path = extract_monty_str(v).or(raw_path),
                "mode" => {
                    if let Some(m) = extract_monty_str(v) {
                        raw_mode = m;
                    }
                }
                "encoding" => match monty_types::unstable::root_node(v) {
                    monty_types::unstable::MontyNode::String(enc) => {
                        raw_encoding = Some(enc.clone());
                    }
                    monty_types::unstable::MontyNode::None => raw_encoding = None,
                    _ => {}
                },
                _ => {}
            }
        }
    }
    if let Some(ref enc) = raw_encoding {
        let lower = enc.to_ascii_lowercase();
        if lower != "utf-8" && lower != "utf8" {
            return Err(monty_types::MontyException::new(
                monty_types::ExcType::ValueError,
                Some(format!(
                    "unsupported encoding '{enc}'; only 'utf-8' is supported"
                )),
            ));
        }
    }
    let Some(path_str) = raw_path else {
        return Err(monty_types::MontyException::new(
            monty_types::ExcType::TypeError,
            Some("open() missing required argument 'file'".to_owned()),
        ));
    };
    let is_exclusive = matches!(raw_mode.as_str(), "x" | "xt" | "xb" | "bx");
    let file_mode = if is_exclusive {
        monty_types::FileMode::Write(raw_mode.contains('b'))
    } else {
        match raw_mode.parse::<monty_types::FileMode>() {
            Ok(fm) => fm,
            Err(err) => {
                return Err(monty_types::MontyException::new(
                    monty_types::ExcType::ValueError,
                    Some(err.to_string()),
                ));
            }
        }
    };
    Ok((path_str, file_mode, is_exclusive))
}

#[derive(Clone, Copy)]
struct OpenSandboxRequest<'a> {
    path_str: &'a str,
    file_mode: monty_types::FileMode,
    is_exclusive: bool,
    origin: virtual_paths::OpenPathOrigin,
}

pub(crate) fn handle_python_open_call(
    sandbox: &crate::tools::FsSandbox,
    tool_name: &crate::types::ToolName,
    args: &[MontyObject],
    kwargs: &[(MontyObject, MontyObject)],
    file_table: &mut VirtualFileTable,
) -> ExtFunctionResult {
    let (path_str, file_mode, is_exclusive) = match parse_python_open_args(args, kwargs) {
        Ok(parsed) => parsed,
        Err(exc) => return ExtFunctionResult::Error(exc),
    };
    open_file_in_sandbox(
        sandbox,
        tool_name,
        OpenSandboxRequest {
            path_str: &path_str,
            file_mode,
            is_exclusive,
            origin: virtual_paths::OpenPathOrigin::DirectCall,
        },
        file_table,
    )
}

fn open_file_in_sandbox(
    sandbox: &crate::tools::FsSandbox,
    tool_name: &crate::types::ToolName,
    req: OpenSandboxRequest<'_>,
    file_table: &mut VirtualFileTable,
) -> ExtFunctionResult {
    let OpenSandboxRequest {
        path_str,
        file_mode,
        is_exclusive,
        origin,
    } = req;
    if file_mode.writable() && crate::tools::fs::is_ferrislm_path(path_str) {
        return ExtFunctionResult::Error(monty_types::MontyException::new(
            monty_types::ExcType::PermissionError,
            Some(crate::tools::fs::ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED.to_owned()),
        ));
    }
    let resolved_res = match origin {
        virtual_paths::OpenPathOrigin::DirectCall => sandbox.resolve_path(tool_name, path_str),
        virtual_paths::OpenPathOrigin::MontyOsCall => {
            virtual_paths::resolve_monty_os_path(sandbox, tool_name, path_str, file_table)
        }
    };
    let resolved_path = match resolved_res {
        Ok(p) => p,
        Err(err) => {
            return ExtFunctionResult::Error(monty_types::MontyException::new(
                monty_types::ExcType::PermissionError,
                Some(err.to_string()),
            ));
        }
    };
    if file_mode.writable()
        && crate::tools::fs::is_protected_config_resolved_path(&resolved_path, sandbox.root())
    {
        return ExtFunctionResult::Error(monty_types::MontyException::new(
            monty_types::ExcType::PermissionError,
            Some(crate::tools::fs::ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED.to_owned()),
        ));
    }
    if is_exclusive
        && (resolved_path.exists() || file_table.staged_writes.contains_key(&resolved_path))
    {
        return ExtFunctionResult::Error(monty_types::MontyException::new(
            monty_types::ExcType::FileExistsError,
            Some(format!("File exists: '{path_str}'")),
        ));
    }
    let handle_virtual_path = if file_mode.writable() {
        let initial_bytes = if file_mode.is_append() {
            file_table
                .staged_writes
                .get(&resolved_path)
                .cloned()
                .unwrap_or_else(|| {
                    if resolved_path.exists() {
                        match std::fs::read(&resolved_path) {
                            Ok(bytes) => bytes,
                            Err(err) => {
                                tracing::warn!(
                                    ?err,
                                    path = %resolved_path.display(),
                                    "failed to read existing file during append open; starting with empty buffer"
                                );
                                Vec::new()
                            }
                        }
                    } else {
                        Vec::new()
                    }
                })
        } else {
            Vec::new()
        };
        let handle_key = file_table.register_opened_handle(sandbox, &resolved_path, path_str);
        file_table.register_open_write_handle(resolved_path, initial_bytes);
        handle_key
    } else if !resolved_path.exists() && !file_table.staged_writes.contains_key(&resolved_path) {
        let active_cwd = sandbox.workspace_context().cwd_relative();
        let detail = if !active_cwd.as_str().is_empty()
            && active_cwd.as_str() != "."
            && let Ok(rel) = resolved_path.strip_prefix(sandbox.root())
        {
            let rel_str = rel.to_string_lossy().replace('\\', "/");
            if rel_str == path_str {
                format!("No such file or directory: '{path_str}'")
            } else {
                format!(
                    "No such file or directory: '{path_str}' (resolved as '{rel_str}' relative to active cwd '{active_cwd}')"
                )
            }
        } else {
            format!("No such file or directory: '{path_str}'")
        };
        return ExtFunctionResult::Error(monty_types::MontyException::new(
            monty_types::ExcType::FileNotFoundError,
            Some(detail),
        ));
    } else if resolved_path.is_dir() {
        return ExtFunctionResult::Error(monty_types::MontyException::new(
            monty_types::ExcType::IsADirectoryError,
            Some(format!("Is a directory: '{path_str}'")),
        ));
    } else {
        file_table.register_opened_handle(sandbox, &resolved_path, path_str)
    };
    ExtFunctionResult::Return(MontyObject::file_handle(MontyFileHandle {
        path: handle_virtual_path,
        mode: file_mode,
        position: 0,
    }))
}

fn apply_sandboxed_write(
    sandbox: &crate::tools::FsSandbox,
    tool_name: &crate::types::ToolName,
    raw_path: &str,
    payload: &[u8],
    append: bool,
    returned_len: usize,
    file_table: &mut VirtualFileTable,
) -> ExtFunctionResult {
    if crate::tools::fs::is_ferrislm_path(raw_path) {
        return ExtFunctionResult::Error(monty_types::MontyException::new(
            monty_types::ExcType::PermissionError,
            Some(crate::tools::fs::ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED.to_owned()),
        ));
    }
    let resolved =
        match virtual_paths::resolve_monty_os_path(sandbox, tool_name, raw_path, file_table) {
            Ok(p) => p,
            Err(err) => {
                return ExtFunctionResult::Error(monty_types::MontyException::new(
                    monty_types::ExcType::PermissionError,
                    Some(err.to_string()),
                ));
            }
        };
    if crate::tools::fs::is_protected_config_resolved_path(&resolved, sandbox.root()) {
        return ExtFunctionResult::Error(monty_types::MontyException::new(
            monty_types::ExcType::PermissionError,
            Some(crate::tools::fs::ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED.to_owned()),
        ));
    }
    let should_append = append || file_table.active_write_handles.contains(&resolved);
    let mut combined = if should_append {
        file_table
            .staged_writes
            .remove(&resolved)
            .unwrap_or_else(|| match std::fs::read(&resolved) {
                Ok(bytes) => bytes,
                Err(err) => {
                    tracing::debug!(
                        ?err,
                        path = %resolved.display(),
                        "failed to read existing file during sandboxed append write; starting with empty buffer"
                    );
                    Vec::new()
                }
            })
    } else {
        Vec::new()
    };
    combined.extend_from_slice(payload);
    file_table.stage_write(resolved, combined);
    match i64::try_from(returned_len) {
        Ok(len_i64) => ExtFunctionResult::Return(MontyObject::int(len_i64)),
        Err(err) => ExtFunctionResult::Error(monty_types::MontyException::new(
            monty_types::ExcType::OverflowError,
            Some(format!("write length overflow: {err}")),
        )),
    }
}

pub(crate) fn handle_python_os_call(
    sandbox: &crate::tools::FsSandbox,
    tool_name: &crate::types::ToolName,
    call: &monty_types::OsFunctionCall,
    file_table: &mut VirtualFileTable,
) -> ExtFunctionResult {
    match call {
        monty_types::OsFunctionCall::Open(open_args) => open_file_in_sandbox(
            sandbox,
            tool_name,
            OpenSandboxRequest {
                path_str: open_args.path.as_str(),
                file_mode: open_args.mode,
                is_exclusive: false,
                origin: virtual_paths::OpenPathOrigin::MontyOsCall,
            },
            file_table,
        ),
        monty_types::OsFunctionCall::ReadText(path)
        | monty_types::OsFunctionCall::ReadBytes(path) => {
            let is_bytes = matches!(call, monty_types::OsFunctionCall::ReadBytes(_));
            let resolved = match virtual_paths::resolve_monty_os_path(
                sandbox,
                tool_name,
                path.as_str(),
                file_table,
            ) {
                Ok(p) => p,
                Err(err) => {
                    return ExtFunctionResult::Error(monty_types::MontyException::new(
                        monty_types::ExcType::PermissionError,
                        Some(err.to_string()),
                    ));
                }
            };
            let data = match file_table.staged_writes.get(&resolved) {
                Some(staged) => staged.clone(),
                None => match std::fs::read(&resolved) {
                    Ok(b) => b,
                    Err(err) => {
                        return ExtFunctionResult::Error(monty_types::MontyException::new(
                            monty_types::ExcType::FileNotFoundError,
                            Some(format!("failed reading '{}': {err}", path.as_str())),
                        ));
                    }
                },
            };
            let rel_path = match resolved.strip_prefix(sandbox.root()) {
                Ok(p) => p.to_string_lossy().into_owned(),
                Err(strip_err) => {
                    tracing::trace!("strip_prefix failed for read path: {strip_err}");
                    path.as_str().to_owned()
                }
            };
            let actor = sandbox.effective_actor(tool_name.as_str());
            let total_lines = data.split(|&b| b == b'\n').count();
            let _event =
                sandbox
                    .ledger()
                    .record_read(&rel_path, &data, 1, total_lines, total_lines, actor);

            if is_bytes {
                ExtFunctionResult::Return(MontyObject::bytes(data))
            } else {
                ExtFunctionResult::Return(MontyObject::string(
                    String::from_utf8_lossy(&data).into_owned(),
                ))
            }
        }
        monty_types::OsFunctionCall::WriteText(a) => apply_sandboxed_write(
            sandbox,
            tool_name,
            a.path.as_str(),
            a.data.as_bytes(),
            false,
            a.data.chars().count(),
            file_table,
        ),
        monty_types::OsFunctionCall::AppendText(a) => apply_sandboxed_write(
            sandbox,
            tool_name,
            a.path.as_str(),
            a.data.as_bytes(),
            true,
            a.data.chars().count(),
            file_table,
        ),
        monty_types::OsFunctionCall::WriteBytes(a) => apply_sandboxed_write(
            sandbox,
            tool_name,
            a.path.as_str(),
            &a.data,
            false,
            a.data.len(),
            file_table,
        ),
        monty_types::OsFunctionCall::AppendBytes(a) => apply_sandboxed_write(
            sandbox,
            tool_name,
            a.path.as_str(),
            &a.data,
            true,
            a.data.len(),
            file_table,
        ),
        _ => {
            if let Some(readonly_res) =
                virtual_paths::handle_readonly_python_os_call(sandbox, tool_name, call, file_table)
            {
                readonly_res
            } else {
                let raw_call = format!("{call:?}");
                if let Some(after_import) = raw_call.strip_prefix("Import(") {
                    let mod_name = after_import
                        .trim_end_matches(')')
                        .trim()
                        .trim_matches('"')
                        .trim_matches('\'');
                    return ExtFunctionResult::Error(monty_types::MontyException::new(
                        monty_types::ExcType::ModuleNotFoundError,
                        Some(format!(
                            "No module named '{mod_name}' in embedded monty runtime; use bundled modules (os, sys, json, re, math, io, csv, uuid, hashlib, time, datetime, http.server, http.client, urllib.request, urllib.parse, requests, socket, socketserver, threading, subprocess, functools, mobile) or agent tools (http_request, web_fetch)"
                        )),
                    ));
                }
                let call_summary = raw_call
                    .split('(')
                    .next()
                    .map_or(raw_call.as_str(), str::trim);
                ExtFunctionResult::Error(monty_types::MontyException::new(
                    monty_types::ExcType::PermissionError,
                    Some(format!(
                        "direct OS syscall '{call_summary}' is disabled in the monty sandbox; use open(), replace_file_content(), http.server, io, or the exposed agent tools (web_fetch, http_fetch) instead"
                    )),
                ))
            }
        }
    }
}

pub(crate) fn handle_python_replace_file_content_call(
    sandbox: &crate::tools::FsSandbox,
    args: &[MontyObject],
    kwargs: &[(MontyObject, MontyObject)],
    file_table: &mut VirtualFileTable,
) -> ExtFunctionResult {
    let mut path_arg = args.first().and_then(extract_monty_str);
    let mut target_arg = args.get(1).and_then(extract_monty_str);
    let mut replacement_arg = args.get(2).and_then(extract_monty_str);
    let mut count_arg: Option<usize> = None;

    let parse_count = |obj: &MontyObject| -> Result<Option<usize>, monty_types::MontyException> {
        match monty_types::unstable::root_node(obj) {
            monty_types::unstable::MontyNode::Int(n) => {
                usize::try_from(*n).map(Some).map_err(|_e| {
                    monty_types::MontyException::new(
                        monty_types::ExcType::ValueError,
                        Some(
                            "replace_file_content() argument 'count' must be non-negative"
                                .to_owned(),
                        ),
                    )
                })
            }
            monty_types::unstable::MontyNode::None => Ok(None),
            _ => Err(monty_types::MontyException::new(
                monty_types::ExcType::TypeError,
                Some("replace_file_content() argument 'count' must be int or None".to_owned()),
            )),
        }
    };
    if let Some(fourth) = args.get(3) {
        match parse_count(fourth) {
            Ok(c) => count_arg = c,
            Err(exc) => return ExtFunctionResult::Error(exc),
        }
    }
    for (k, v) in kwargs {
        if let Some(key) = k.as_ref().as_str() {
            match key {
                "path" | "file" => path_arg = extract_monty_str(v).or(path_arg),
                "target" | "old" => target_arg = extract_monty_str(v).or(target_arg),
                "replacement" | "new" => replacement_arg = extract_monty_str(v).or(replacement_arg),
                "count" | "expected_count" => match parse_count(v) {
                    Ok(c) => count_arg = c,
                    Err(exc) => return ExtFunctionResult::Error(exc),
                },
                _ => {}
            }
        }
    }
    let (Some(path), Some(target), Some(replacement)) = (path_arg, target_arg, replacement_arg)
    else {
        return ExtFunctionResult::Error(monty_types::MontyException::new(
            monty_types::ExcType::TypeError,
            Some("replace_file_content(path, target, replacement, count=None) missing required arguments".to_owned()),
        ));
    };

    let tool_name = crate::types::ToolName::new(TOOL_NAME_PYTHON);
    if let Err(err) = file_table.flush_all(sandbox, &tool_name) {
        return ExtFunctionResult::Error(monty_types::MontyException::new(
            monty_types::ExcType::OSError,
            Some(err.to_string()),
        ));
    }

    match replace_file_content(sandbox, &path, &target, &replacement, count_arg) {
        Ok(applied) => {
            match sandbox.resolve_path(&tool_name, &path) {
                Ok(resolved) => {
                    if let std::collections::btree_map::Entry::Occupied(mut entry) =
                        file_table.staged_writes.entry(resolved)
                    {
                        match std::fs::read(entry.key()) {
                            Ok(bytes) => {
                                entry.insert(bytes);
                            }
                            Err(read_err) => {
                                tracing::trace!(error = %read_err, path = %path, "skipping staged_writes cache refresh after replace_file_content");
                            }
                        }
                    }
                }
                Err(resolve_err) => {
                    tracing::trace!(error = %resolve_err, path = %path, "skipping staged_writes cache refresh after replace_file_content");
                }
            }
            match i64::try_from(applied) {
                Ok(applied_i64) => ExtFunctionResult::Return(MontyObject::int(applied_i64)),
                Err(err) => ExtFunctionResult::Error(monty_types::MontyException::new(
                    monty_types::ExcType::OverflowError,
                    Some(format!("replacement count overflow: {err}")),
                )),
            }
        }
        Err(crate::tool::ToolError::InvalidArgs { reason, .. }) => ExtFunctionResult::Error(
            monty_types::MontyException::new(monty_types::ExcType::ValueError, Some(reason)),
        ),
        Err(crate::tool::ToolError::NotFound { detail, .. }) => ExtFunctionResult::Error(
            monty_types::MontyException::new(monty_types::ExcType::FileNotFoundError, Some(detail)),
        ),
        Err(crate::tool::ToolError::PermissionDenied { reason, .. }) => ExtFunctionResult::Error(
            monty_types::MontyException::new(monty_types::ExcType::PermissionError, Some(reason)),
        ),
        Err(err) => ExtFunctionResult::Error(monty_types::MontyException::new(
            monty_types::ExcType::RuntimeError,
            Some(err.to_string()),
        )),
    }
}

pub(crate) fn resolve_python_sandbox(
    workspace_context: Option<&crate::workspace_context::SharedWorkspaceContext>,
    tools: &std::collections::HashMap<
        crate::types::ToolName,
        std::sync::Arc<dyn crate::tool::Tool>,
    >,
    tool_name: &crate::types::ToolName,
) -> Result<crate::tools::FsSandbox, crate::tool::ToolError> {
    for tool in tools.values() {
        if let Some(fw) = tool
            .as_any()
            .and_then(|a| a.downcast_ref::<crate::tools::FileWriteTool>())
        {
            return Ok(fw.sandbox().clone());
        }
    }
    if let Some(ws_ctx) = workspace_context {
        let root = ws_ctx.snapshot().root().to_path_buf();
        return crate::tools::FsSandbox::new(&root)
            .map(|sb| sb.with_workspace_context(ws_ctx.clone()));
    }
    let cwd = std::env::current_dir().map_err(|err| crate::tool::ToolError::ExecutionFailed {
        name: tool_name.clone(),
        message: format!("failed resolving current working directory for sandbox: {err}"),
    })?;
    crate::tools::FsSandbox::new(cwd)
}

pub(crate) fn try_handle_python_special_function(
    function_name: &str,
    call_args: (&[MontyObject], &[(MontyObject, MontyObject)]),
    workspace_context: Option<&crate::workspace_context::SharedWorkspaceContext>,
    tools: &std::collections::HashMap<
        crate::types::ToolName,
        std::sync::Arc<dyn crate::tool::Tool>,
    >,
    tool_name: &crate::types::ToolName,
    file_table: &mut VirtualFileTable,
    enable_vfs: bool,
) -> Result<Option<ExtFunctionResult>, crate::tool::ToolError> {
    let (args, kwargs) = call_args;
    if !enable_vfs
        && matches!(
            function_name,
            "__os_getcwd"
                | "__os_chdir"
                | "open"
                | "__virtual_open"
                | "replace_file_content"
                | "__os_path_exists"
                | "__os_path_isfile"
                | "__os_path_isdir"
                | "__os_listdir"
                | "__os_remove"
                | "__os_mkdir"
        )
    {
        return Err(crate::tool::ToolError::PermissionDenied {
            name: tool_name.clone(),
            permission: Permission::ReadLocal,
            reason: "Python virtual filesystem (open, os.path.*, replace_file_content) is disabled by [tools].python_enable_vfs = false".to_owned(),
        });
    }
    if function_name == "__os_getcwd" {
        let pwd = monty_initial_virtual_cwd(workspace_context, tools);
        return Ok(Some(ExtFunctionResult::Return(MontyObject::string(pwd))));
    }
    if function_name == "__os_chdir" {
        let res = virtual_paths::execute_python_os_chdir(
            args,
            kwargs,
            workspace_context,
            tools,
            tool_name,
            file_table,
        )?;
        return Ok(Some(res));
    }
    if function_name == "open" || function_name == "__virtual_open" {
        let sandbox = resolve_python_sandbox(workspace_context, tools, tool_name)?;
        return Ok(Some(handle_python_open_call(
            &sandbox, tool_name, args, kwargs, file_table,
        )));
    }
    if function_name == "replace_file_content" {
        let sandbox = resolve_python_sandbox(workspace_context, tools, tool_name)?;
        return Ok(Some(handle_python_replace_file_content_call(
            &sandbox, args, kwargs, file_table,
        )));
    }
    if function_name == "__os_path_exists" {
        let sandbox = resolve_python_sandbox(workspace_context, tools, tool_name)?;
        file_table.flush_all(&sandbox, tool_name)?;
        return Ok(Some(handle_python_path_exists_call(
            &sandbox, tool_name, args, kwargs,
        )));
    }
    if function_name == "__os_path_isfile" {
        let sandbox = resolve_python_sandbox(workspace_context, tools, tool_name)?;
        file_table.flush_all(&sandbox, tool_name)?;
        return Ok(Some(handle_python_path_isfile_call(
            &sandbox, tool_name, args, kwargs,
        )));
    }
    if function_name == "__os_path_isdir" {
        let sandbox = resolve_python_sandbox(workspace_context, tools, tool_name)?;
        file_table.flush_all(&sandbox, tool_name)?;
        return Ok(Some(handle_python_path_isdir_call(
            &sandbox, tool_name, args, kwargs,
        )));
    }
    if function_name == "__os_listdir" {
        let sandbox = resolve_python_sandbox(workspace_context, tools, tool_name)?;
        file_table.flush_all(&sandbox, tool_name)?;
        return Ok(Some(handle_python_listdir_call(
            &sandbox, tool_name, args, kwargs,
        )));
    }
    if function_name == "__os_remove" {
        let sandbox = resolve_python_sandbox(workspace_context, tools, tool_name)?;
        file_table.flush_all(&sandbox, tool_name)?;
        return Ok(Some(handle_python_remove_call(
            &sandbox, tool_name, args, kwargs,
        )));
    }
    if function_name == "__os_mkdir" {
        let sandbox = resolve_python_sandbox(workspace_context, tools, tool_name)?;
        file_table.flush_all(&sandbox, tool_name)?;
        return Ok(Some(handle_python_mkdir_call(
            &sandbox, tool_name, args, kwargs,
        )));
    }
    if crate::tools::python_stdlib::is_stdlib_host_function(function_name) {
        let is_fs_stdlib =
            crate::tools::python_stdlib::is_filesystem_stdlib_host_function(function_name);
        if is_fs_stdlib && !enable_vfs {
            return Err(crate::tool::ToolError::PermissionDenied {
                name: tool_name.clone(),
                permission: Permission::ReadLocal,
                reason:
                    "Python virtual filesystem is disabled by [tools].python_enable_vfs = false"
                        .to_owned(),
            });
        }
        let sandbox = resolve_python_sandbox(workspace_context, tools, tool_name)?;
        if is_fs_stdlib {
            file_table.flush_all(&sandbox, tool_name)?;
        }
        return Ok(crate::tools::python_stdlib::try_handle_stdlib_function(
            function_name,
            args,
            &sandbox,
            tool_name,
        ));
    }
    if function_name == "__tools_list" {
        let mut list_entries = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for name in tools.keys() {
            let s = name.as_str();
            list_entries.push(s.to_owned());
            seen.insert(s.to_owned());
            if let Some(rest) = s.strip_prefix(crate::mcp::MCP_CANONICAL_TOOL_PREFIX)
                && let Some((server_id, tool_name)) = rest.split_once("__")
            {
                let friendly = format!("{server_id}.{tool_name}");
                if seen.insert(friendly.clone()) {
                    list_entries.push(friendly);
                }
            }
        }
        list_entries.sort();
        return Ok(Some(ExtFunctionResult::Return(MontyObject::list(
            list_entries.into_iter().map(MontyObject::string),
        ))));
    }
    if function_name == "__tools_help" || function_name == "__tools_info" {
        let query = args
            .first()
            .and_then(extract_monty_str)
            .unwrap_or_else(String::new);
        let mut specs = Vec::new();
        let mut enabled_tools = std::collections::HashSet::new();
        for (name, tool) in tools {
            specs.push(tool.spec().clone());
            enabled_tools.insert(name.clone());
        }
        let caps = crate::host_capabilities::HostCapabilities::desktop();
        let snapshot = crate::catalog::ToolCatalogSnapshot::new(
            specs,
            enabled_tools,
            caps,
            workspace_context.cloned(),
        );
        let help_text = snapshot.format_help(&query);
        return Ok(Some(ExtFunctionResult::Return(MontyObject::string(
            help_text,
        ))));
    }
    if function_name == "__tools_catalog" {
        let mut specs = Vec::new();
        let mut enabled_tools = std::collections::HashSet::new();
        for (name, tool) in tools {
            specs.push(tool.spec().clone());
            enabled_tools.insert(name.clone());
        }
        let caps = crate::host_capabilities::HostCapabilities::desktop();
        let snapshot = crate::catalog::ToolCatalogSnapshot::new(
            specs,
            enabled_tools,
            caps,
            workspace_context.cloned(),
        );
        let catalog_json = snapshot.to_catalog_dict();
        return Ok(Some(ExtFunctionResult::Return(
            crate::tools::python_bridge::json_to_monty(&catalog_json),
        )));
    }
    Ok(None)
}

pub(crate) fn handle_python_path_exists_call(
    sandbox: &crate::tools::FsSandbox,
    tool_name: &crate::types::ToolName,
    args: &[MontyObject],
    kwargs: &[(MontyObject, MontyObject)],
) -> ExtFunctionResult {
    let path = args.first().and_then(extract_monty_str).or_else(|| {
        kwargs.iter().find_map(|(k, v)| {
            if k.as_ref().as_str() == Some("path") {
                extract_monty_str(v)
            } else {
                None
            }
        })
    });
    let Some(p) = path else {
        return ExtFunctionResult::Error(monty_types::MontyException::new(
            monty_types::ExcType::TypeError,
            Some("os.path.exists() missing required argument 'path'".to_owned()),
        ));
    };
    match sandbox.resolve_path(tool_name, &p) {
        Ok(resolved) => ExtFunctionResult::Return(MontyObject::bool(resolved.exists())),
        Err(err) => {
            tracing::trace!(error = %err, "Path resolution failed for exists");
            ExtFunctionResult::Return(MontyObject::bool(false))
        }
    }
}

mod python_vfs_tail;
mod virtual_paths;
pub(crate) use python_vfs_tail::{
    execute_sandboxed_os_rename, execute_sandboxed_shutil_copy, execute_sandboxed_shutil_rmtree,
    handle_python_listdir_call, handle_python_mkdir_call, handle_python_path_isdir_call,
    handle_python_path_isfile_call, handle_python_remove_call,
};
pub(crate) use virtual_paths::{
    DEFAULT_STAT_DIR_MODE, monty_initial_virtual_cwd, monty_virtual_mount_root_for_state,
    translate_os_call_for_policy,
};

pub use super::python_vfs_classify::{
    PythonVfsCallClassification, classify_python_os_call, classify_python_vfs_call,
};
