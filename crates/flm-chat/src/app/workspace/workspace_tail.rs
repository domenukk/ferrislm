//! Submodule `workspace_tail` extracted from `workspace.rs` (`L113.B`).

pub(super) use super::*;

pub(super) fn entry_from_metadata(
    name: String,
    rel_path: String,
    meta: &fs::Metadata,
) -> WorkspaceEntry {
    let is_dir = meta.is_dir();
    let mime = if is_dir {
        MIME_INODE_DIRECTORY.to_owned()
    } else {
        mime_for_name(&name)
    };
    WorkspaceEntry {
        name,
        rel_path,
        is_dir,
        size_bytes: if is_dir { 0 } else { meta.len() },
        modified_at_ms: modified_ms(meta),
        mime,
    }
}

pub(super) fn symlink_metadata_or_not_found(
    absolute: &Path,
    rel_path: &str,
) -> Result<fs::Metadata, WorkspaceError> {
    fs::symlink_metadata(absolute).map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound {
            WorkspaceError::NotFound {
                rel_path: rel_path.to_owned(),
            }
        } else {
            WorkspaceError::Io {
                rel_path: rel_path.to_owned(),
                message: err.to_string(),
            }
        }
    })
}

pub(super) fn verify_inside_root(
    resolved: &ResolvedRoot,
    absolute: &Path,
    rel_path: &str,
) -> Result<(), WorkspaceError> {
    let canonical =
        flm_config::security::canonicalize_clean(absolute).map_err(|err| WorkspaceError::Io {
            rel_path: rel_path.to_owned(),
            message: format!("post-access verification failed: {err}"),
        })?;
    if canonical.starts_with(resolved.sandbox.root()) {
        Ok(())
    } else {
        Err(WorkspaceError::PathEscape {
            root_id: resolved.root.id.clone(),
            rel_path: rel_path.to_owned(),
            reason: "target resolved outside the root after access".to_owned(),
        })
    }
}

pub(super) fn map_sandbox_violation(
    root_id: &str,
    rel_path: &str,
    err: SandboxViolation,
) -> WorkspaceError {
    match err {
        SandboxViolation::InvalidInput { reason } => WorkspaceError::InvalidPath {
            rel_path: rel_path.to_owned(),
            reason,
        },
        SandboxViolation::EscapeDetected { reason } => WorkspaceError::PathEscape {
            root_id: root_id.to_owned(),
            rel_path: rel_path.to_owned(),
            reason,
        },
        SandboxViolation::ResolutionFailed { message } => WorkspaceError::Io {
            rel_path: rel_path.to_owned(),
            message,
        },
        SandboxViolation::BaseNotFound { detail } => WorkspaceError::NotFound { rel_path: detail },
    }
}

pub(super) fn map_tool_error(root_id: &str, rel_path: &str, err: ToolError) -> WorkspaceError {
    match err {
        ToolError::PermissionDenied { reason, .. } => WorkspaceError::PathEscape {
            root_id: root_id.to_owned(),
            rel_path: rel_path.to_owned(),
            reason,
        },
        ToolError::InvalidArgs { reason, .. } => WorkspaceError::InvalidPath {
            rel_path: rel_path.to_owned(),
            reason,
        },
        ToolError::NotFound { detail, .. } => WorkspaceError::NotFound { rel_path: detail },
        other => WorkspaceError::Io {
            rel_path: rel_path.to_owned(),
            message: other.to_string(),
        },
    }
}
