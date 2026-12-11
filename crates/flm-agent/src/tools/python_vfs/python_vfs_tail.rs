//! Submodule `python_vfs_tail` extracted from `python_vfs.rs` (`L113.B`).

pub(super) use super::*;

pub(crate) fn handle_python_path_isfile_call(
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
            Some("os.path.isfile() missing required argument 'path'".to_owned()),
        ));
    };
    match sandbox.resolve_path(tool_name, &p) {
        Ok(resolved) => ExtFunctionResult::Return(MontyObject::bool(resolved.is_file())),
        Err(err) => {
            tracing::trace!(error = %err, "Path resolution failed for isfile");
            ExtFunctionResult::Return(MontyObject::bool(false))
        }
    }
}

pub(crate) fn handle_python_path_isdir_call(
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
            Some("os.path.isdir() missing required argument 'path'".to_owned()),
        ));
    };
    match sandbox.resolve_path(tool_name, &p) {
        Ok(resolved) => ExtFunctionResult::Return(MontyObject::bool(resolved.is_dir())),
        Err(err) => {
            tracing::trace!(error = %err, "Path resolution failed for isdir");
            ExtFunctionResult::Return(MontyObject::bool(false))
        }
    }
}

pub(crate) fn handle_python_listdir_call(
    sandbox: &crate::tools::FsSandbox,
    tool_name: &crate::types::ToolName,
    args: &[MontyObject],
    kwargs: &[(MontyObject, MontyObject)],
) -> ExtFunctionResult {
    let path = args
        .first()
        .and_then(extract_monty_str)
        .or_else(|| {
            kwargs.iter().find_map(|(k, v)| {
                if k.as_ref().as_str() == Some("path") {
                    extract_monty_str(v)
                } else {
                    None
                }
            })
        })
        .unwrap_or_else(|| ".".to_owned());

    let resolved = match sandbox.resolve_path(tool_name, &path) {
        Ok(p) => p,
        Err(err) => {
            return ExtFunctionResult::Error(monty_types::MontyException::new(
                monty_types::ExcType::PermissionError,
                Some(err.to_string()),
            ));
        }
    };
    let read_dir = match std::fs::read_dir(&resolved) {
        Ok(rd) => rd,
        Err(err) => {
            return ExtFunctionResult::Error(monty_types::MontyException::new(
                monty_types::ExcType::FileNotFoundError,
                Some(format!("failed reading directory '{path}': {err}")),
            ));
        }
    };
    let mut names = Vec::new();
    for entry in read_dir {
        match entry {
            Ok(e) => {
                if let Some(s) = e.file_name().to_str() {
                    names.push(MontyObject::string(s));
                }
            }
            Err(err) => {
                tracing::debug!(error = %err, "Failed to read directory entry");
            }
        }
    }
    ExtFunctionResult::Return(MontyObject::list(names))
}

pub(crate) fn handle_python_remove_call(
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
            Some("os.remove() missing required argument 'path'".to_owned()),
        ));
    };
    if crate::tools::fs::is_ferrislm_path(&p) {
        return ExtFunctionResult::Error(monty_types::MontyException::new(
            monty_types::ExcType::PermissionError,
            Some(crate::tools::fs::ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED.to_owned()),
        ));
    }
    let resolved = match sandbox.resolve_path(tool_name, &p) {
        Ok(res) => res,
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
    let old_bytes = match std::fs::read(&resolved) {
        Ok(bytes) => Some(bytes),
        Err(err) => {
            tracing::trace!(error = %err, path = %p, "failed reading file before os.remove");
            None
        }
    };
    let vcs_guard = sandbox.begin_vcs_tool_step(tool_name.as_str(), None);
    match std::fs::remove_file(&resolved) {
        Ok(()) => {
            let _revert_handle = sandbox.finish_vcs_tool_step(tool_name.as_str(), vcs_guard);
            let actor = sandbox.effective_actor(tool_name.as_str());
            let _event = sandbox.ledger().record_write(
                &p,
                crate::tools::fs::ledger::FileWriteKind::Delete,
                (old_bytes.as_deref(), &[]),
                (0, 0),
                None,
                actor,
            );
            ExtFunctionResult::Return(MontyObject::none())
        }
        Err(err) => ExtFunctionResult::Error(monty_types::MontyException::new(
            monty_types::ExcType::OSError,
            Some(format!("failed to remove file '{p}': {err}")),
        )),
    }
}

pub(crate) fn handle_python_mkdir_call(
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
            Some("os.mkdir() missing required argument 'path'".to_owned()),
        ));
    };
    if crate::tools::fs::is_ferrislm_path(&p) {
        return ExtFunctionResult::Error(monty_types::MontyException::new(
            monty_types::ExcType::PermissionError,
            Some(crate::tools::fs::ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED.to_owned()),
        ));
    }
    let resolved = match sandbox.resolve_path(tool_name, &p) {
        Ok(res) => res,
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
    match std::fs::create_dir_all(&resolved) {
        Ok(()) => {
            if let Err(err) = sandbox.verify_post_write(tool_name, &resolved) {
                return ExtFunctionResult::Error(monty_types::MontyException::new(
                    monty_types::ExcType::PermissionError,
                    Some(err.to_string()),
                ));
            }
            ExtFunctionResult::Return(MontyObject::none())
        }
        Err(err) => ExtFunctionResult::Error(monty_types::MontyException::new(
            monty_types::ExcType::OSError,
            Some(format!("failed to create directory '{p}': {err}")),
        )),
    }
}

pub(crate) fn execute_sandboxed_os_rename(
    sandbox: &crate::tools::FsSandbox,
    tool_name: &crate::types::ToolName,
    src: &str,
    dst: &str,
    fn_label: &str,
) -> Result<(), monty_types::MontyException> {
    if crate::tools::fs::is_ferrislm_path(src) || crate::tools::fs::is_ferrislm_path(dst) {
        return Err(monty_types::MontyException::new(
            monty_types::ExcType::PermissionError,
            Some(crate::tools::fs::ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED.to_owned()),
        ));
    }
    let src_res = sandbox.resolve_path(tool_name, src).map_err(|err| {
        monty_types::MontyException::new(
            monty_types::ExcType::PermissionError,
            Some(err.to_string()),
        )
    })?;
    let dst_res = sandbox.resolve_path(tool_name, dst).map_err(|err| {
        monty_types::MontyException::new(
            monty_types::ExcType::PermissionError,
            Some(err.to_string()),
        )
    })?;
    if crate::tools::fs::is_protected_config_resolved_path(&src_res, sandbox.root())
        || crate::tools::fs::is_protected_config_resolved_path(&dst_res, sandbox.root())
    {
        return Err(monty_types::MontyException::new(
            monty_types::ExcType::PermissionError,
            Some(crate::tools::fs::ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED.to_owned()),
        ));
    }
    let from_bytes = if src_res.is_file() {
        match std::fs::read(&src_res) {
            Ok(bytes) => Some(bytes),
            Err(err) => {
                tracing::trace!(error = %err, src = %src, "failed reading source before os.rename");
                None
            }
        }
    } else {
        None
    };
    if let Some(parent) = dst_res.parent() {
        std::fs::create_dir_all(parent).map_err(|io_err| {
            monty_types::MontyException::new(
                monty_types::ExcType::OSError,
                Some(format!(
                    "{fn_label} failed creating parent directory for '{dst}': {io_err}"
                )),
            )
        })?;
        sandbox
            .verify_post_write(tool_name, parent)
            .map_err(|err| {
                monty_types::MontyException::new(
                    monty_types::ExcType::PermissionError,
                    Some(err.to_string()),
                )
            })?;
    }
    let vcs_guard = sandbox.begin_vcs_tool_step(tool_name.as_str(), None);
    std::fs::rename(&src_res, &dst_res).map_err(|io_err| {
        monty_types::MontyException::new(
            monty_types::ExcType::OSError,
            Some(format!("{fn_label}('{src}', '{dst}'): {io_err}")),
        )
    })?;
    sandbox
        .verify_post_write(tool_name, &dst_res)
        .map_err(|err| {
            monty_types::MontyException::new(
                monty_types::ExcType::PermissionError,
                Some(err.to_string()),
            )
        })?;
    let _revert_handle = sandbox.finish_vcs_tool_step(tool_name.as_str(), vcs_guard);
    let mode = crate::tools::fs::ledger::read_file_mode(&dst_res);
    let actor = sandbox.effective_actor(tool_name.as_str());
    let _event = sandbox.ledger().record_write(
        dst,
        crate::tools::fs::ledger::FileWriteKind::Move {
            from_path: src.to_owned(),
        },
        (from_bytes.as_deref(), from_bytes.as_deref().unwrap_or(&[])),
        (0, 0),
        mode,
        actor,
    );
    Ok(())
}

pub(crate) fn execute_sandboxed_shutil_copy(
    sandbox: &crate::tools::FsSandbox,
    tool_name: &crate::types::ToolName,
    src: &str,
    dst: &str,
    fn_label: &str,
) -> Result<(), monty_types::MontyException> {
    if crate::tools::fs::is_ferrislm_path(src) || crate::tools::fs::is_ferrislm_path(dst) {
        return Err(monty_types::MontyException::new(
            monty_types::ExcType::PermissionError,
            Some(crate::tools::fs::ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED.to_owned()),
        ));
    }
    let src_res = sandbox.resolve_path(tool_name, src).map_err(|err| {
        monty_types::MontyException::new(
            monty_types::ExcType::PermissionError,
            Some(err.to_string()),
        )
    })?;
    let mut dst_res = sandbox.resolve_path(tool_name, dst).map_err(|err| {
        monty_types::MontyException::new(
            monty_types::ExcType::PermissionError,
            Some(err.to_string()),
        )
    })?;
    if dst_res.is_dir()
        && let Some(file_name) = src_res.file_name()
    {
        dst_res.push(file_name);
    }
    if crate::tools::fs::is_protected_config_resolved_path(&src_res, sandbox.root())
        || crate::tools::fs::is_protected_config_resolved_path(&dst_res, sandbox.root())
    {
        return Err(monty_types::MontyException::new(
            monty_types::ExcType::PermissionError,
            Some(crate::tools::fs::ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED.to_owned()),
        ));
    }
    let bytes = std::fs::read(&src_res).map_err(|io_err| {
        monty_types::MontyException::new(
            monty_types::ExcType::OSError,
            Some(format!("{fn_label}('{src}', '{dst}'): {io_err}")),
        )
    })?;
    let line_count = std::str::from_utf8(&bytes)
        .map_or(0, |s| s.lines().count())
        .max(1);
    let actor = sandbox.effective_actor(tool_name.as_str());
    let _read_ev = sandbox
        .ledger()
        .record_read(src, &bytes, 1, line_count, line_count, actor);
    let _revert_handle =
        atomic_write_sandboxed(sandbox, tool_name, &dst_res, &bytes).map_err(|err| match err {
            crate::tool::ToolError::PermissionDenied { reason, .. } => {
                monty_types::MontyException::new(
                    monty_types::ExcType::PermissionError,
                    Some(reason),
                )
            }
            other => monty_types::MontyException::new(
                monty_types::ExcType::OSError,
                Some(format!("{fn_label}('{src}', '{dst}'): {other}")),
            ),
        })?;
    Ok(())
}

pub(crate) fn execute_sandboxed_shutil_rmtree(
    sandbox: &crate::tools::FsSandbox,
    tool_name: &crate::types::ToolName,
    target: &str,
    fn_label: &str,
) -> Result<(), monty_types::MontyException> {
    if crate::tools::fs::is_ferrislm_path(target) {
        return Err(monty_types::MontyException::new(
            monty_types::ExcType::PermissionError,
            Some(crate::tools::fs::ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED.to_owned()),
        ));
    }
    let resolved = sandbox.resolve_path(tool_name, target).map_err(|err| {
        monty_types::MontyException::new(
            monty_types::ExcType::PermissionError,
            Some(err.to_string()),
        )
    })?;
    if crate::tools::fs::is_protected_config_resolved_path(&resolved, sandbox.root())
        || resolved == sandbox.root()
        || sandbox.root().starts_with(&resolved)
    {
        return Err(monty_types::MontyException::new(
            monty_types::ExcType::PermissionError,
            Some(crate::tools::fs::ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED.to_owned()),
        ));
    }
    let vcs_guard = sandbox.begin_vcs_tool_step(tool_name.as_str(), None);
    std::fs::remove_dir_all(&resolved).map_err(|io_err| {
        monty_types::MontyException::new(
            monty_types::ExcType::OSError,
            Some(format!("{fn_label}('{target}'): {io_err}")),
        )
    })?;
    let _revert_handle = sandbox.finish_vcs_tool_step(tool_name.as_str(), vcs_guard);
    let actor = sandbox.effective_actor(tool_name.as_str());
    let _event = sandbox.ledger().record_write(
        target,
        crate::tools::fs::ledger::FileWriteKind::Delete,
        (None, &[]),
        (0, 0),
        None,
        actor,
    );
    Ok(())
}
