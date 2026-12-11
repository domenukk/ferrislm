#![forbid(unsafe_code)]
//! Outside-workspace filesystem security gate (`UserQuestionBroker` approval vs. `Policy::yolo()`).
//!
//! When a filesystem tool (`file_read`, `read_file`, `file_write`, `edit_file`, `apply_patch`,
//! `list_dir`, `search_files`, `find_files`, `fs_stat`, `fs_copy`, `fs_move`, `fs_delete`)
//! resolves a path outside the workspace root (`FsSandbox::root()`):
//! 1. Direct writes/edits to `.ferrislm/*`, `agent.toml`, `config.toml`, `flm.toml`, or `mcp.json`
//!    are unconditionally blocked (`ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED`), even in YOLO mode.
//! 2. In **YOLO mode** (`Policy::yolo()` / `SessionExecutionMode::Yolo`), outside-workspace reads
//!    and edits are permitted automatically without prompting.
//! 3. In **Standard mode** (`!is_yolo()`), an interactive security question is emitted via
//!    [`crate::tools::UserQuestionBroker`]. If approved by the user (`"Allow once"` or
//!    `"Allow for session"`), the path is authorized; otherwise `ToolError::PermissionDenied` is returned.

use std::{
    collections::HashSet,
    path::{Path, PathBuf},
    sync::{Arc, RwLock},
};

use flm_config::SessionExecutionMode;

use crate::{
    permission::Permission,
    policy::Policy,
    tool::ToolError,
    tools::{
        AskQuestionArgs, UserQuestionAnswer, UserQuestionBroker,
        fs::{
            ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED, is_ferrislm_path,
            is_protected_config_resolved_path,
        },
    },
    types::ToolName,
};

/// Option label allowing outside-workspace access for the current operation.
pub const OPTION_ALLOW_OUTSIDE_ONCE: &str = "(Recommended) Allow once";
/// Option label allowing outside-workspace access for the remainder of the session.
pub const OPTION_ALLOW_OUTSIDE_SESSION: &str = "Allow for session";
/// Option label denying outside-workspace access.
pub const OPTION_DENY_OUTSIDE: &str = "Deny";

/// Shared state attached to [`super::FsSandbox`] for outside-workspace security prompts and YOLO evaluation.
#[derive(Debug, Clone)]
pub struct OutsideWorkspaceApprovalBridge {
    policy: Arc<RwLock<Policy>>,
    question_broker: Arc<RwLock<Option<UserQuestionBroker>>>,
    approved_paths: Arc<RwLock<HashSet<PathBuf>>>,
    approved_once_paths: Arc<RwLock<HashSet<PathBuf>>>,
}

impl Default for OutsideWorkspaceApprovalBridge {
    fn default() -> Self {
        Self::new(Policy::default_desktop(), None)
    }
}

impl OutsideWorkspaceApprovalBridge {
    /// Creates a new [`OutsideWorkspaceApprovalBridge`].
    #[must_use]
    pub fn new(policy: Policy, question_broker: Option<UserQuestionBroker>) -> Self {
        Self {
            policy: Arc::new(RwLock::new(policy)),
            question_broker: Arc::new(RwLock::new(question_broker)),
            approved_paths: Arc::new(RwLock::new(HashSet::new())),
            approved_once_paths: Arc::new(RwLock::new(HashSet::new())),
        }
    }

    /// Updates the active [`Policy`] on this bridge.
    pub fn set_policy(&self, policy: Policy) {
        let mut guard = match self.policy.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = policy;
    }

    /// Reads a clone of the active [`Policy`].
    #[must_use]
    pub fn policy(&self) -> Policy {
        match self.policy.read() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    /// Updates the attached [`UserQuestionBroker`].
    pub fn set_question_broker(&self, broker: Option<UserQuestionBroker>) {
        let mut guard = match self.question_broker.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = broker;
    }

    /// Reads a clone of the attached [`UserQuestionBroker`], if any.
    #[must_use]
    pub fn question_broker(&self) -> Option<UserQuestionBroker> {
        match self.question_broker.read() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    /// Returns `true` if the active policy is in YOLO mode (`SessionExecutionMode::Yolo`).
    #[must_use]
    pub fn is_yolo(&self) -> bool {
        self.policy().execution_mode == SessionExecutionMode::Yolo
    }

    /// Records `path` (and its canonical form if resolvable) as approved for outside-workspace access.
    pub fn approve_path(&self, path: &Path) {
        let canon = match flm_config::security::canonicalize_clean(path) {
            Ok(c) => Some(c),
            Err(err) => {
                tracing::debug!(path = %path.display(), error = %err, "canonicalize_clean skipped during approve_path");
                None
            }
        };
        let mut guard = match self.approved_paths.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.insert(path.to_path_buf());
        if let Some(canon_path) = canon {
            guard.insert(canon_path);
        }
    }

    /// Records `path` (and its canonical form if resolvable) as approved for a single outside-workspace operation (`AllowOnce`).
    pub fn approve_path_once(&self, path: &Path) {
        let canon = match flm_config::security::canonicalize_clean(path) {
            Ok(c) => Some(c),
            Err(err) => {
                tracing::debug!(path = %path.display(), error = %err, "canonicalize_clean skipped during approve_path_once");
                None
            }
        };
        let mut guard = match self.approved_once_paths.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.insert(path.to_path_buf());
        if let Some(canon_path) = canon {
            guard.insert(canon_path);
        }
    }
}

/// Returns `true` if `path` matches any unconditionally blocked sensitive patterns or hard denylist paths.
#[must_use]
pub fn is_sensitive_outside_path(path: &Path) -> bool {
    if flm_config::FlmConfig::default().is_path_hard_denied(path) {
        return true;
    }
    let path_str = path.to_string_lossy();
    for sensitive in flm_box::policy::SENSITIVE_PATH_PATTERNS {
        if path_str.contains(sensitive) {
            return true;
        }
    }
    for dotenv in flm_box::policy::SENSITIVE_DOTENV_NAMES {
        if path_str.ends_with(dotenv) {
            return true;
        }
    }
    let expanded = flm_config::security::expand_tilde(path);
    let normalized = match flm_config::security::canonicalize_clean(&expanded) {
        Ok(c) => c,
        Err(err) => {
            tracing::trace!(path = %expanded.display(), error = %err, "canonicalize_clean fallback to normalize_path");
            flm_config::security::normalize_path(&expanded)
        }
    };
    if flm_config::FlmConfig::default().is_path_hard_denied(&normalized) {
        return true;
    }
    let norm_str = normalized.to_string_lossy();
    for sensitive in flm_box::policy::SENSITIVE_PATH_PATTERNS {
        if norm_str.contains(sensitive) {
            return true;
        }
    }
    for dotenv in flm_box::policy::SENSITIVE_DOTENV_NAMES {
        if norm_str.ends_with(dotenv) {
            return true;
        }
    }
    false
}

impl OutsideWorkspaceApprovalBridge {
    fn has_once_approval(&self, path: &Path) -> bool {
        let guard = match self.approved_once_paths.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if guard.contains(path) {
            return true;
        }
        match flm_config::security::canonicalize_clean(path) {
            Ok(canon) => guard.contains(&canon),
            Err(err) => {
                tracing::debug!(error = %err, path = %path.display(), "failed to canonicalize for approval check");
                false
            }
        }
    }

    fn consume_once_approval(&self, path: &Path) -> bool {
        let canon_opt = match flm_config::security::canonicalize_clean(path) {
            Ok(canon) => Some(canon),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
            Err(err) => {
                tracing::trace!(
                    error = %err,
                    path = %path.display(),
                    "canonicalize_clean skipped in consume_once_approval"
                );
                None
            }
        };
        let mut guard = match self.approved_once_paths.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let mut matched = guard.remove(path);
        if let Some(canon) = canon_opt {
            matched |= guard.remove(&canon);
        }
        drop(guard);
        matched
    }

    /// Returns `true` if `path` is approved (either via YOLO mode or explicit user session approval),
    /// resolving symlinks fail-closed so symlinks inside approved directories cannot escape (`SEC-09`).
    #[must_use]
    pub fn is_path_approved(&self, path: &Path) -> bool {
        if is_sensitive_outside_path(path) || self.policy().is_path_hard_denied(path) {
            return false;
        }
        let Ok(resolved_target) =
            flm_config::security::try_resolve_path_preserving_nonexistent(path)
        else {
            return false;
        };
        if is_sensitive_outside_path(&resolved_target)
            || self.policy().is_path_hard_denied(&resolved_target)
        {
            return false;
        }
        if self.is_yolo() {
            return true;
        }
        let guard = match self.approved_paths.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.iter().any(|approved| {
            flm_config::security::try_resolve_path_preserving_nonexistent(approved).is_ok_and(
                |resolved_approved| {
                    resolved_target == resolved_approved
                        || resolved_target.starts_with(&resolved_approved)
                },
            )
        })
    }

    /// Synchronously resolves an outside-workspace path, checking YOLO mode and `UserQuestionBroker`.
    ///
    /// # Errors
    /// Returns [`ToolError::PermissionDenied`] if the path targets a protected config file or if
    /// the user denies (or does not approve) outside-workspace access when not in YOLO mode.
    pub fn resolve_outside_workspace_sync(
        &self,
        sandbox_root: &Path,
        cwd: &Path,
        tool_name: &ToolName,
        raw_path: &str,
    ) -> Result<PathBuf, ToolError> {
        let normalized = normalize_outside_candidate(cwd, raw_path, tool_name)?;
        let is_write = is_mutating_fs_tool(tool_name.as_str());
        let perm = if is_write {
            Permission::WriteLocal
        } else {
            Permission::ReadLocal
        };

        let raw_candidate = Path::new(raw_path.trim());
        let active_policy = self.policy();
        if is_sensitive_outside_path(raw_candidate)
            || is_sensitive_outside_path(&normalized)
            || active_policy.is_path_hard_denied(raw_candidate)
            || active_policy.is_path_hard_denied(&normalized)
        {
            return Err(ToolError::PermissionDenied {
                name: tool_name.clone(),
                permission: perm,
                reason: format!(
                    "Path '{}' matches a sensitive protected path pattern or hard denylist outside workspace sandbox and is unconditionally blocked",
                    normalized.display()
                ),
            });
        }

        if is_write
            && (is_ferrislm_path(raw_path)
                || is_protected_config_resolved_path(&normalized, sandbox_root))
        {
            return Err(ToolError::PermissionDenied {
                name: tool_name.clone(),
                permission: Permission::WriteLocal,
                reason: ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED.to_owned(),
            });
        }

        if self.is_path_approved(&normalized) {
            self.approve_path(&normalized);
            return Ok(normalized);
        }
        if self.consume_once_approval(&normalized) {
            return Ok(normalized);
        }

        if let Some(broker) = self.question_broker() {
            let q_args = build_outside_workspace_question_args(
                tool_name,
                &normalized,
                sandbox_root,
                is_write,
            );
            let (_req, mut rx) = broker.request_question(q_args);
            match rx.try_recv() {
                Ok(answer) => match evaluate_question_grant(&answer) {
                    OutsideAccessGrant::AllowSession => {
                        self.approve_path(&normalized);
                        return Ok(normalized);
                    }
                    OutsideAccessGrant::AllowOnce => {
                        return Ok(normalized);
                    }
                    OutsideAccessGrant::Deny => {
                        return Err(ToolError::PermissionDenied {
                            name: tool_name.clone(),
                            permission: perm,
                            reason: format!(
                                "Outside-workspace access to '{}' was denied by user",
                                normalized.display()
                            ),
                        });
                    }
                },
                Err(err) => {
                    tracing::debug!(error = %err, "outside-workspace question broker had no synchronous answer ready");
                }
            }
        }

        let rel_hint = raw_path
            .trim()
            .strip_prefix('/')
            .filter(|s| !s.is_empty() && !s.starts_with('/'))
            .map_or_else(
                String::new,
                |suggested| {
                    format!(
                        "; to access a file inside workspace '{}', pass a relative path such as '{suggested}' without a leading '/'",
                        sandbox_root.display()
                    )
                },
            );
        Err(ToolError::PermissionDenied {
            name: tool_name.clone(),
            permission: perm,
            reason: format!(
                "Outside-workspace access to '{}' requires user approval via ask_question (denied or not in YOLO mode){rel_hint}",
                normalized.display()
            ),
        })
    }

    /// Asynchronously pre-authorizes any outside-workspace paths in `args` via `UserQuestionBroker`
    /// (unless in YOLO mode, which auto-approves non-config outside-workspace paths).
    ///
    /// # Errors
    /// Returns [`ToolError::PermissionDenied`] if a path targets a protected config file or if
    /// user approval via `ask_question` is denied or unavailable outside YOLO mode.
    pub async fn authorize_outside_args_async(
        &self,
        sandbox_root: &Path,
        cwd: &Path,
        tool_name: &ToolName,
        args: &serde_json::Value,
    ) -> Result<(), ToolError> {
        if !is_sandboxed_fs_tool(tool_name.as_str()) {
            return Ok(());
        }
        let candidate_paths = extract_candidate_paths_from_args(tool_name.as_str(), args);
        if candidate_paths.is_empty() {
            return Ok(());
        }
        let is_write = is_mutating_fs_tool(tool_name.as_str());
        let perm = if is_write {
            Permission::WriteLocal
        } else {
            Permission::ReadLocal
        };

        for raw_path in candidate_paths {
            let trimmed = raw_path.trim();
            if trimmed.is_empty() {
                continue;
            }
            let normalized = normalize_outside_candidate(cwd, trimmed, tool_name)?;
            let is_inside = normalized.starts_with(sandbox_root)
                || (cfg!(all(target_vendor = "apple", not(target_os = "macos")))
                    && crate::sandbox::strip_ios_virtual_root_prefix(
                        sandbox_root,
                        Path::new(trimmed),
                    )
                    .is_some());

            if is_write
                && (is_ferrislm_path(trimmed)
                    || is_protected_config_resolved_path(&normalized, sandbox_root))
            {
                return Err(ToolError::PermissionDenied {
                    name: tool_name.clone(),
                    permission: Permission::WriteLocal,
                    reason: ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED.to_owned(),
                });
            }

            if is_inside {
                continue;
            }

            let raw_candidate = Path::new(trimmed);
            let active_policy = self.policy();
            if is_sensitive_outside_path(raw_candidate)
                || is_sensitive_outside_path(&normalized)
                || active_policy.is_path_hard_denied(raw_candidate)
                || active_policy.is_path_hard_denied(&normalized)
            {
                return Err(ToolError::PermissionDenied {
                    name: tool_name.clone(),
                    permission: perm,
                    reason: format!(
                        "Path '{}' matches a sensitive protected path pattern or hard denylist outside workspace sandbox and is unconditionally blocked",
                        normalized.display()
                    ),
                });
            }

            if self.is_path_approved(&normalized) {
                self.approve_path(&normalized);
                continue;
            }
            if self.has_once_approval(&normalized) {
                continue;
            }

            if let Some(broker) = self.question_broker()
                && (broker.has_auto_responder() || broker.subscriber_count() > 0)
            {
                let q_args = build_outside_workspace_question_args(
                    tool_name,
                    &normalized,
                    sandbox_root,
                    is_write,
                );
                let (_req, rx) = broker.request_question(q_args);
                match tokio::time::timeout(std::time::Duration::from_secs(30), rx).await {
                    Ok(Ok(answer)) => match evaluate_question_grant(&answer) {
                        OutsideAccessGrant::AllowSession => {
                            self.approve_path(&normalized);
                            continue;
                        }
                        OutsideAccessGrant::AllowOnce => {
                            self.approve_path_once(&normalized);
                            continue;
                        }
                        OutsideAccessGrant::Deny => {
                            return Err(ToolError::PermissionDenied {
                                name: tool_name.clone(),
                                permission: perm,
                                reason: format!(
                                    "Outside-workspace access to '{}' was denied by user",
                                    normalized.display()
                                ),
                            });
                        }
                    },
                    Ok(Err(recv_err)) => {
                        tracing::debug!(
                            error = %recv_err,
                            path = %normalized.display(),
                            "outside-workspace approval channel closed before user responded"
                        );
                    }
                    Err(elapsed) => {
                        tracing::debug!(
                            error = %elapsed,
                            path = %normalized.display(),
                            "outside-workspace approval request timed out"
                        );
                    }
                }
            }

            return Err(ToolError::PermissionDenied {
                name: tool_name.clone(),
                permission: perm,
                reason: format!(
                    "Outside-workspace access to '{}' requires user approval via ask_question (denied or not in YOLO mode)",
                    normalized.display()
                ),
            });
        }
        Ok(())
    }

    /// Records user approval for non-sensitive candidate filesystem paths in `args`.
    ///
    /// Invoked when an interactive tool approval (`TurnEvent::ApprovalRequest`) is granted.
    pub fn approve_tool_call_paths(
        &self,
        cwd: &Path,
        tool_name: &ToolName,
        args: &serde_json::Value,
        session_scope: bool,
    ) {
        if !is_sandboxed_fs_tool(tool_name.as_str()) {
            return;
        }
        for raw_path in extract_candidate_paths_from_args(tool_name.as_str(), args) {
            let trimmed = raw_path.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(normalized) = normalize_outside_candidate(cwd, trimmed, tool_name) else {
                continue;
            };
            let raw_candidate = Path::new(trimmed);
            let active_policy = self.policy();
            if is_sensitive_outside_path(raw_candidate)
                || is_sensitive_outside_path(&normalized)
                || active_policy.is_path_hard_denied(raw_candidate)
                || active_policy.is_path_hard_denied(&normalized)
            {
                continue;
            }
            if session_scope {
                self.approve_path(&normalized);
            } else {
                self.approve_path_once(&normalized);
            }
        }
    }
}

fn extract_candidate_paths_from_args(tool_name: &str, args: &serde_json::Value) -> Vec<String> {
    let mut out = Vec::new();
    let Some(obj) = args.as_object() else {
        return out;
    };
    for key in [
        "path",
        "file_path",
        "filepath",
        "file",
        "target_file",
        "dir",
        "directory",
        "root",
        "source",
        "destination",
        "from",
        "to",
        "from_path",
        "to_path",
        "src",
        "dst",
        "dest",
    ] {
        if let Some(val) = obj.get(key).and_then(serde_json::Value::as_str) {
            out.push(val.to_owned());
        }
    }
    for arr_key in ["paths", "files"] {
        if let Some(arr) = obj.get(arr_key).and_then(serde_json::Value::as_array) {
            for item in arr {
                if let Some(val) = item.as_str() {
                    out.push(val.to_owned());
                }
            }
        }
    }
    if let Some(edits) = obj.get("edits").and_then(serde_json::Value::as_array) {
        for edit_item in edits {
            if let Some(edit_obj) = edit_item.as_object() {
                for key in ["path", "file_path", "filepath", "file"] {
                    if let Some(val) = edit_obj.get(key).and_then(serde_json::Value::as_str) {
                        out.push(val.to_owned());
                    }
                }
            }
        }
    }
    if let Some(patch) = obj.get("patch").and_then(serde_json::Value::as_str) {
        out.extend(crate::tools::fs::patch::extract_patch_target_paths(patch));
    }
    if tool_name.is_empty() {
        tracing::trace!("extract_candidate_paths_from_args invoked with empty tool_name");
    }
    out
}

/// Returns `true` if `tool_name` is a mutating filesystem tool.
#[must_use]
pub fn is_mutating_fs_tool(tool_name: &str) -> bool {
    matches!(
        tool_name,
        "file_write"
            | "write_file"
            | "write"
            | "fs_write"
            | "edit_file"
            | "edit"
            | "multiedit"
            | "replace_in_file"
            | "apply_patch"
            | "fs_delete"
            | "delete_file"
            | "fs_move"
            | "move_file"
            | "fs_copy"
            | "copy_file"
    )
}

/// Returns `true` if `tool_name` is any filesystem or search tool backed by [`super::FsSandbox`].
#[must_use]
pub fn is_sandboxed_fs_tool(tool_name: &str) -> bool {
    is_mutating_fs_tool(tool_name)
        || matches!(
            tool_name,
            "file_read"
                | "read_file"
                | "read"
                | "view_file"
                | "fs_read"
                | "list_dir"
                | "search_files"
                | "codesearch"
                | "grep"
                | "find_files"
                | "glob"
                | "fs_stat"
                | "lsp"
        )
}

/// Normalizes a candidate path against `cwd`, canonicalizing existing ancestor directories.
///
/// # Errors
/// Returns [`ToolError::InvalidArgs`] if the path is empty or invalid.
pub fn normalize_outside_candidate(
    cwd: &Path,
    raw_path: &str,
    tool_name: &ToolName,
) -> Result<PathBuf, ToolError> {
    let trimmed = raw_path.trim();
    if trimmed.is_empty() {
        return Err(ToolError::InvalidArgs {
            name: tool_name.clone(),
            reason: "path must not be empty".to_owned(),
        });
    }
    let expanded = flm_config::security::expand_tilde(Path::new(trimmed));
    let joined = if expanded.is_absolute() || expanded.has_root() {
        expanded
    } else {
        cwd.join(expanded)
    };

    flm_config::security::try_resolve_path_preserving_nonexistent(&joined).map_err(|err| {
        ToolError::PermissionDenied {
            name: tool_name.clone(),
            permission: Permission::ReadLocal,
            reason: format!("outside-workspace path resolution failed for '{trimmed}': {err}"),
        }
    })
}

/// Builds the [`AskQuestionArgs`] security prompt for outside-workspace access.
#[must_use]
pub fn build_outside_workspace_question_args(
    tool_name: &ToolName,
    resolved_path: &Path,
    workspace_root: &Path,
    is_write: bool,
) -> AskQuestionArgs {
    let op_verb = if is_write { "write/edit" } else { "read" };
    AskQuestionArgs {
        question: format!(
            "Allow `{}` to {} outside-workspace path '{}'?",
            tool_name.as_str(),
            op_verb,
            resolved_path.display()
        ),
        options: vec![
            OPTION_ALLOW_OUTSIDE_ONCE.to_owned(),
            OPTION_ALLOW_OUTSIDE_SESSION.to_owned(),
            OPTION_DENY_OUTSIDE.to_owned(),
        ],
        allow_multiple: false,
        context_why: Some(format!(
            "Security gate: tool `{}` requested {} access to '{}', which is outside the workspace sandbox root '{}'.",
            tool_name.as_str(),
            op_verb,
            resolved_path.display(),
            workspace_root.display()
        )),
        questions: Vec::new(),
    }
}

/// Granularity of an outside-workspace user approval response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutsideAccessGrant {
    /// Allow only the current tool execution.
    AllowOnce,
    /// Allow for the remainder of the session.
    AllowSession,
    /// Deny outside-workspace access.
    Deny,
}

/// Evaluates the exact [`OutsideAccessGrant`] (`AllowOnce`, `AllowSession`, or `Deny`) from a [`UserQuestionAnswer`].
#[must_use]
pub fn evaluate_question_grant(answer: &UserQuestionAnswer) -> OutsideAccessGrant {
    if !evaluate_question_answer(answer) {
        return OutsideAccessGrant::Deny;
    }
    let is_session = |s: &str| -> bool {
        let lower = s.trim().to_ascii_lowercase();
        lower.contains("session") || lower.contains("always")
    };
    if answer.selected_options.iter().any(|opt| is_session(opt))
        || answer.write_in_text.as_deref().is_some_and(is_session)
        || answer
            .per_question_answers
            .iter()
            .any(|pqa| !pqa.skipped && pqa.selected_options.iter().any(|opt| is_session(opt)))
    {
        OutsideAccessGrant::AllowSession
    } else {
        OutsideAccessGrant::AllowOnce
    }
}

/// Evaluates whether a [`UserQuestionAnswer`] grants permission for outside-workspace access.
#[must_use]
pub fn evaluate_question_answer(answer: &UserQuestionAnswer) -> bool {
    if answer.skipped {
        return false;
    }
    let check_text = |s: &str| -> bool {
        let lower = s.trim().to_ascii_lowercase();
        (lower.contains("allow") || lower.contains("approve") || lower == "yes")
            && !lower.contains("deny")
    };
    if answer.selected_options.iter().any(|opt| check_text(opt)) {
        return true;
    }
    if let Some(ref text) = answer.write_in_text
        && check_text(text)
    {
        return true;
    }
    answer
        .per_question_answers
        .iter()
        .any(|pqa| !pqa.skipped && pqa.selected_options.iter().any(|opt| check_text(opt)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_yolo_blocks_custom_policy_hard_denylist_outside_workspace() {
        let mut cfg = flm_config::FlmConfig::default();
        cfg.execution.default_mode = SessionExecutionMode::Yolo;
        cfg.filesystem
            .denylist
            .paths
            .push("/opt/custom_secret_vault".to_owned());
        let policy = Policy::from_flm_config(&cfg);
        assert!(policy.is_path_hard_denied(Path::new("/opt/custom_secret_vault/keys.json")));
        assert!(
            policy
                .is_path_hard_denied(Path::new("/workspace/../opt/custom_secret_vault/keys.json"))
        );

        let bridge = OutsideWorkspaceApprovalBridge::new(policy, None);
        assert!(bridge.is_yolo());
        assert!(!bridge.is_path_approved(Path::new("/opt/custom_secret_vault/keys.json")));

        let ws = Path::new("/workspace");
        let tool = ToolName::new("read_file");
        let sync_res = bridge.resolve_outside_workspace_sync(
            ws,
            ws,
            &tool,
            "../opt/custom_secret_vault/keys.json",
        );
        assert!(matches!(sync_res, Err(ToolError::PermissionDenied { .. })));

        let async_res = bridge
            .authorize_outside_args_async(
                ws,
                ws,
                &tool,
                &serde_json::json!({ "path": "/opt/custom_secret_vault/keys.json" }),
            )
            .await;
        assert!(matches!(async_res, Err(ToolError::PermissionDenied { .. })));
    }

    #[tokio::test]
    async fn test_approve_tool_call_paths_once_survives_async_preauth_and_consumes_on_sync() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ws = dir.path().join("workspace");
        std::fs::create_dir_all(&ws).expect("create workspace");
        let outside_file = dir.path().join("probe.txt");
        let raw_outside = outside_file.to_string_lossy().into_owned();

        let bridge = OutsideWorkspaceApprovalBridge::new(Policy::default_desktop(), None);
        let tool = ToolName::new("file_write");
        let args = serde_json::json!({ "path": raw_outside, "content": "ok" });

        bridge.approve_tool_call_paths(&ws, &tool, &args, false);

        bridge
            .authorize_outside_args_async(&ws, &ws, &tool, &args)
            .await
            .expect("once-approved path should pass async pre-authorization");

        let resolved = bridge
            .resolve_outside_workspace_sync(&ws, &ws, &tool, &raw_outside)
            .expect("once-approved path should be consumed by sync resolution");
        assert!(resolved.ends_with("probe.txt"));

        let second = bridge.resolve_outside_workspace_sync(&ws, &ws, &tool, &raw_outside);
        assert!(
            matches!(second, Err(ToolError::PermissionDenied { .. })),
            "one-shot approval should be consumed after first sync resolution"
        );
    }

    #[test]
    fn test_strip_ios_virtual_root_prefix() {
        let ios_root =
            Path::new("/private/var/mobile/Containers/Data/Application/UUID/Library/workspace");
        assert_eq!(
            crate::sandbox::strip_ios_virtual_root_prefix(
                ios_root,
                Path::new("/tmp/l170_probe.txt")
            ),
            Some(Path::new("l170_probe.txt"))
        );
        assert_eq!(
            crate::sandbox::strip_ios_virtual_root_prefix(
                ios_root,
                Path::new("/private/var/tmp/l170_probe.txt")
            ),
            Some(Path::new("l170_probe.txt"))
        );
        assert_eq!(
            crate::sandbox::strip_ios_virtual_root_prefix(
                ios_root,
                Path::new("/workspace/sub/a.rs")
            ),
            Some(Path::new("sub/a.rs"))
        );
        assert_eq!(
            crate::sandbox::strip_ios_virtual_root_prefix(ios_root, Path::new("/etc/passwd")),
            None
        );
    }
}
