#![forbid(unsafe_code)]
//! Workspace-confined `.flm/plans/<session_id>.md` plan artifact path validation (`L130.D.1`, `SEC-08`).

use std::path::{Component, Path};

/// Workspace-relative directory prefix for plan artifacts permitted in `PlanReadOnly` mode (`L130.D.1`).
pub const PLAN_ARTIFACTS_DIR_PREFIX: &str = ".flm/plans/";
/// Subpath marker for plan artifacts when an absolute or prefixed path is provided (`L130.D.1`).
pub const PLAN_ARTIFACTS_SUBPATH_MARKER: &str = "/.flm/plans/";
/// Required Markdown file extension for plan artifacts (`L130.D.1`).
pub const PLAN_ARTIFACT_EXTENSION: &str = ".md";

const FLM_DIR_COMPONENT: &str = ".flm";
const PLANS_DIR_COMPONENT: &str = "plans";
const PARENT_DIR_TRAVERSAL_TOKEN: &str = "..";
const CURRENT_DIR_PREFIX: &str = "./";
const TOOL_WRITE_FILE: &str = "write_file";
const TOOL_EDIT_FILE: &str = "edit_file";
const TOOL_FILE_WRITE: &str = "file_write";
const TOOL_WRITE_ALIAS: &str = "write";
const TOOL_EDIT_ALIAS: &str = "edit";

fn is_symlink_on_disk(path: &Path) -> bool {
    match std::fs::symlink_metadata(path) {
        Ok(meta) => meta.file_type().is_symlink(),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => false,
        Err(err) => {
            tracing::trace!(
                error = %err,
                path = %path.display(),
                "symlink_metadata unavailable while validating plan artifact path"
            );
            false
        }
    }
}

fn has_windows_drive_prefix(normalized: &str) -> bool {
    let bytes = normalized.as_bytes();
    bytes.first().is_some_and(u8::is_ascii_alphabetic) && bytes.get(1) == Some(&b':')
}

fn is_valid_relative_plan_tail(tail: &str) -> bool {
    tail.len() > PLAN_ARTIFACT_EXTENSION.len()
        && tail.ends_with(PLAN_ARTIFACT_EXTENSION)
        && !tail.contains('/')
        && !tail.contains('\\')
        && !tail.contains('\0')
        && tail != PARENT_DIR_TRAVERSAL_TOKEN
}

/// Validates that `input` resolves strictly inside `workspace_root/.flm/plans/<name>.md` (`SEC-08`).
///
/// Rejects paths outside `workspace_root`, `..` traversal, and symlinks on `.flm`, `.flm/plans`,
/// or the target file via [`crate::security::resolve_sandboxed_path`].
#[must_use]
pub fn is_plan_artifact_path_in_workspace(workspace_root: &Path, input: &str) -> bool {
    let trimmed = input.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return false;
    }
    let normalized = trimmed.replace('\\', "/");
    if normalized.contains(PARENT_DIR_TRAVERSAL_TOKEN)
        || !normalized.ends_with(PLAN_ARTIFACT_EXTENSION)
    {
        return false;
    }

    let canon_ws = match crate::security::canonicalize_clean(workspace_root) {
        Ok(canon) => canon,
        Err(err) => {
            tracing::trace!(
                error = %err,
                workspace_root = %workspace_root.display(),
                "workspace_root not on disk; falling back to try_resolve_path_preserving_nonexistent"
            );
            let Ok(fallback) =
                crate::security::try_resolve_path_preserving_nonexistent(workspace_root)
            else {
                return false;
            };
            fallback
        }
    };

    let flm_dir = canon_ws.join(FLM_DIR_COMPONENT);
    let plans_dir = flm_dir.join(PLANS_DIR_COMPONENT);
    if is_symlink_on_disk(&flm_dir) || is_symlink_on_disk(&plans_dir) {
        return false;
    }

    let Ok(resolved) = crate::security::resolve_sandboxed_path(&canon_ws, trimmed) else {
        return false;
    };
    if is_symlink_on_disk(&resolved) {
        return false;
    }
    let Ok(rel) = resolved.strip_prefix(&canon_ws) else {
        return false;
    };
    let mut comps = rel.components();
    let Some(Component::Normal(c0)) = comps.next() else {
        return false;
    };
    let Some(Component::Normal(c1)) = comps.next() else {
        return false;
    };
    let Some(Component::Normal(c2)) = comps.next() else {
        return false;
    };
    if comps.next().is_some() {
        return false;
    }
    let Some(file_str) = c2.to_str() else {
        return false;
    };
    c0 == FLM_DIR_COMPONENT && c1 == PLANS_DIR_COMPONENT && is_valid_relative_plan_tail(file_str)
}

/// Checks whether `input` is a strictly workspace-relative `.flm/plans/<name>.md` path (`SEC-08`).
///
/// Rejects arbitrary absolute paths outside the active workspace (such as `"/other_root/other_repo/.flm/plans/pwn.md"`)
/// and verifies `.flm` / `.flm/plans` in the current working directory are not symlinks.
#[must_use]
pub fn is_plan_artifact_path(input: &str) -> bool {
    let trimmed = input.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return false;
    }
    let normalized = trimmed.replace('\\', "/");
    if normalized.starts_with('/')
        || has_windows_drive_prefix(&normalized)
        || normalized.contains(PARENT_DIR_TRAVERSAL_TOKEN)
        || !normalized.ends_with(PLAN_ARTIFACT_EXTENSION)
    {
        return false;
    }
    let mut clean = normalized.as_str();
    while let Some(rest) = clean.strip_prefix(CURRENT_DIR_PREFIX) {
        clean = rest;
    }
    let Some(tail) = clean.strip_prefix(PLAN_ARTIFACTS_DIR_PREFIX) else {
        return false;
    };
    if !is_valid_relative_plan_tail(tail) {
        return false;
    }
    match std::env::current_dir() {
        Ok(cwd) => is_plan_artifact_path_in_workspace(&cwd, clean),
        Err(err) => {
            tracing::trace!(
                error = %err,
                "current_dir unavailable in is_plan_artifact_path; relative structural check passed"
            );
            true
        }
    }
}

/// Returns `true` if `tool_name` is a file write/edit tool eligible for the `.flm/plans/<session_id>.md`
/// exception in `PlanReadOnly` mode (`L130.D.1`).
#[must_use]
pub fn is_plan_artifact_mutation_tool(tool_name: &str) -> bool {
    matches!(
        tool_name.trim(),
        TOOL_WRITE_FILE | TOOL_EDIT_FILE | TOOL_FILE_WRITE | TOOL_WRITE_ALIAS | TOOL_EDIT_ALIAS
    )
}
