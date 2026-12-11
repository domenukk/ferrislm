//! Interactive Plan Mode transition tools (`plan_enter` and `plan_exit`, `L130.D.1`).
//!
//! Enables an agent in `Build` (`SessionExecutionMode::Standard`) mode to enter read-only
//! `Plan` (`SessionExecutionMode::PlanReadOnly`) mode via `plan_enter` to draft a structured
//! plan at `.flm/plans/<session_id>.md`, and to request user approval and transition back to
//! `Build` mode via `plan_exit` once the plan artifact has been written.

#![forbid(unsafe_code)]

use std::{
    fs,
    path::PathBuf,
    sync::{Arc, RwLock},
};

use flm_config::SessionExecutionMode;
use serde::{Deserialize, Serialize};

pub use crate::policy::{is_plan_artifact_mutation_tool, is_plan_artifact_path};
use crate::{
    permission::Permission,
    policy::{PLAN_ARTIFACT_EXTENSION, PLAN_ARTIFACTS_DIR_PREFIX},
    tool::{Tool, ToolError, ToolFuture, ToolSpec},
    types::ToolName,
};

/// Canonical wire name for the `plan_enter` tool.
pub const TOOL_NAME_PLAN_ENTER: &str = "plan_enter";

/// Canonical wire name for the `plan_exit` tool.
pub const TOOL_NAME_PLAN_EXIT: &str = "plan_exit";

/// Default session identifier used when `session_id` is omitted.
pub const DEFAULT_PLAN_SESSION_ID: &str = "session-1";

/// Relative directory prefix where session plan markdown files are stored.
pub const PLAN_ARTIFACTS_RELATIVE_DIR: &str = ".flm/plans";

/// Description for `plan_enter`.
pub const PLAN_ENTER_DESCRIPTION: &str = "Enter read-only plan mode to research and draft .flm/plans/<session_id>.md before editing code. Optional: `session_id`, `goal`.";

/// Description for `plan_exit`.
pub const PLAN_EXIT_DESCRIPTION: &str = "Verify .flm/plans/<session_id>.md exists, submit plan for approval, and return to build mode. Optional: `session_id`, `summary`.";

const STATUS_ENTERED_PLAN_MODE: &str = "entered_plan_mode";
const STATUS_EXITED_PLAN_MODE: &str = "exited_plan_mode";
const ERR_INVALID_SESSION_ID: &str =
    "session_id must not be empty or contain path separators or '..' segments";
const ERR_MISSING_PLAN_ARTIFACT_PREFIX: &str =
    "cannot exit plan mode before writing a non-empty plan artifact at ";

/// Formats the canonical workspace-relative plan artifact path (`.flm/plans/<session_id>.md`).
///
/// # Errors
/// Returns [`ToolError::InvalidArgs`] if `session_id` contains path separators or `..`.
pub fn format_plan_artifact_relative_path(
    tool_name: &ToolName,
    session_id: &str,
) -> Result<String, ToolError> {
    let trimmed = session_id.trim();
    let clean = trimmed
        .strip_suffix(PLAN_ARTIFACT_EXTENSION)
        .unwrap_or(trimmed);
    if clean.is_empty()
        || clean.contains('/')
        || clean.contains('\\')
        || clean.contains("..")
        || clean.contains('\0')
    {
        return Err(ToolError::InvalidArgs {
            name: tool_name.clone(),
            reason: ERR_INVALID_SESSION_ID.to_owned(),
        });
    }
    Ok(format!(
        "{PLAN_ARTIFACTS_DIR_PREFIX}{clean}{PLAN_ARTIFACT_EXTENSION}"
    ))
}

/// Per-session state tracked across `plan_enter` and `plan_exit` transitions (`L130.D.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanModeSessionState {
    /// Current execution mode (`PlanReadOnly` while planning, `Standard` after `plan_exit`).
    pub active_mode: SessionExecutionMode,
    /// Session identifier owning the plan file.
    pub session_id: String,
    /// Workspace-relative path to the plan artifact (`.flm/plans/<session_id>.md`).
    pub plan_file_path: PathBuf,
    /// Whether the plan has been approved to transition back to `Standard` (`Build`) mode.
    pub approved_by_user: bool,
    /// Optional summary provided when exiting plan mode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
}

impl Default for PlanModeSessionState {
    fn default() -> Self {
        Self {
            active_mode: SessionExecutionMode::Standard,
            session_id: DEFAULT_PLAN_SESSION_ID.to_owned(),
            plan_file_path: PathBuf::from(format!(
                "{PLAN_ARTIFACTS_DIR_PREFIX}{DEFAULT_PLAN_SESSION_ID}{PLAN_ARTIFACT_EXTENSION}"
            )),
            approved_by_user: false,
            summary: None,
        }
    }
}

/// Thread-safe handle to [`PlanModeSessionState`] shared between [`PlanEnterTool`], [`PlanExitTool`],
/// and the session runtime (`L130.D.1`).
#[derive(Debug, Clone)]
pub struct SharedPlanModeState {
    inner: Arc<RwLock<PlanModeSessionState>>,
    by_session: Arc<RwLock<std::collections::BTreeMap<String, PlanModeSessionState>>>,
    workspace_root: Arc<RwLock<PathBuf>>,
}

impl Default for SharedPlanModeState {
    fn default() -> Self {
        Self::new(PathBuf::from("."))
    }
}

impl SharedPlanModeState {
    /// Creates a new shared plan mode state rooted at `workspace_root`.
    #[must_use]
    pub fn new(workspace_root: PathBuf) -> Self {
        let initial = PlanModeSessionState::default();
        let mut map = std::collections::BTreeMap::new();
        map.insert(initial.session_id.clone(), initial.clone());
        Self {
            inner: Arc::new(RwLock::new(initial)),
            by_session: Arc::new(RwLock::new(map)),
            workspace_root: Arc::new(RwLock::new(workspace_root)),
        }
    }

    /// Updates the workspace root directory used to resolve `.flm/plans/<session_id>.md`.
    pub fn set_workspace_root(&self, workspace_root: PathBuf) {
        let mut guard = match self.workspace_root.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = workspace_root;
    }

    /// Returns the currently configured workspace root directory.
    #[must_use]
    pub fn workspace_root(&self) -> PathBuf {
        match self.workspace_root.read() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    fn resolve_session_id(explicit: Option<&str>, fallback: &str) -> String {
        if let Some(raw) = explicit
            && !raw.trim().is_empty()
        {
            return raw.trim().to_owned();
        }
        if let Some(run_id) = crate::tool_outcome::current_tool_ctx().and_then(|ctx| ctx.run_id) {
            let trimmed = run_id.trim();
            if !trimmed.is_empty() && trimmed != "app_root" {
                return trimmed.to_owned();
            }
        }
        fallback.to_owned()
    }

    /// Returns a snapshot of the [`PlanModeSessionState`] for a specific `session_id`.
    #[must_use]
    pub fn snapshot_for_session(&self, session_id: &str) -> PlanModeSessionState {
        let clean = session_id.trim();
        {
            let map_guard = match self.by_session.read() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            if let Some(found) = map_guard.get(clean) {
                return found.clone();
            }
        }
        PlanModeSessionState {
            active_mode: SessionExecutionMode::Standard,
            session_id: clean.to_owned(),
            plan_file_path: PathBuf::from(format!("{PLAN_ARTIFACTS_DIR_PREFIX}{clean}.md")),
            approved_by_user: false,
            summary: None,
        }
    }

    /// Synchronizes the tracked execution mode for `session_id` (or the active session) with an
    /// external mode switch such as `/plan on`, `/plan off`, or UI mode toggles (`P0-5`).
    pub fn sync_execution_mode(&self, session_id: Option<&str>, mode: SessionExecutionMode) {
        let updated = {
            let mut guard = match self.inner.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            let target_session_id = Self::resolve_session_id(session_id, &guard.session_id);
            let plan_file_path = match format_plan_artifact_relative_path(
                &ToolName::new(TOOL_NAME_PLAN_ENTER),
                &target_session_id,
            ) {
                Ok(rel) => PathBuf::from(rel),
                Err(err) => {
                    tracing::debug!(error = %err, session = %target_session_id, "keeping prior plan_file_path during sync_execution_mode");
                    guard.plan_file_path.clone()
                }
            };
            let state = PlanModeSessionState {
                active_mode: mode,
                session_id: target_session_id,
                plan_file_path,
                approved_by_user: mode == SessionExecutionMode::Standard,
                summary: guard.summary.clone(),
            };
            *guard = state.clone();
            state
        };
        let mut map_guard = match self.by_session.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        map_guard.insert(updated.session_id.clone(), updated);
    }

    /// Returns a snapshot of the current [`PlanModeSessionState`].
    #[must_use]
    pub fn snapshot(&self) -> PlanModeSessionState {
        if let Some(run_id) = crate::tool_outcome::current_tool_ctx().and_then(|ctx| ctx.run_id) {
            let trimmed = run_id.trim();
            if !trimmed.is_empty() && trimmed != "app_root" {
                let map_guard = match self.by_session.read() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                if let Some(found) = map_guard.get(trimmed) {
                    return found.clone();
                }
            }
        }
        match self.inner.read() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    /// Transitions the state into [`SessionExecutionMode::PlanReadOnly`] for `session_id`.
    ///
    /// # Errors
    /// Returns [`ToolError`] if `session_id` is invalid or `.flm/plans` cannot be created.
    pub fn enter_plan_mode(
        &self,
        tool_name: &ToolName,
        session_id: Option<&str>,
    ) -> Result<PlanModeSessionState, ToolError> {
        let next_state = {
            let mut guard = match self.inner.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            let target_session_id = Self::resolve_session_id(session_id, &guard.session_id);
            let rel_path = format_plan_artifact_relative_path(tool_name, &target_session_id)?;
            debug_assert!(is_plan_artifact_path(&rel_path));

            let root = self.workspace_root();
            let plans_dir = root.join(PLAN_ARTIFACTS_RELATIVE_DIR);
            if let Err(err) = fs::create_dir_all(&plans_dir) {
                tracing::debug!(
                    error = %err,
                    dir = %plans_dir.display(),
                    "Could not pre-create .flm/plans directory during plan_enter"
                );
            }

            let state = PlanModeSessionState {
                active_mode: SessionExecutionMode::PlanReadOnly,
                session_id: target_session_id,
                plan_file_path: PathBuf::from(rel_path),
                approved_by_user: false,
                summary: None,
            };
            *guard = state.clone();
            drop(guard);
            state
        };
        {
            let mut map_guard = match self.by_session.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            map_guard.insert(next_state.session_id.clone(), next_state.clone());
        }
        Ok(next_state)
    }

    /// Verifies that `.flm/plans/<session_id>.md` exists and transitions back to [`SessionExecutionMode::Standard`].
    ///
    /// # Errors
    /// Returns [`ToolError`] if the plan artifact file does not exist or is empty.
    pub fn exit_plan_mode(
        &self,
        tool_name: &ToolName,
        session_id: Option<&str>,
        summary: Option<String>,
    ) -> Result<(PlanModeSessionState, u64), ToolError> {
        let (effective_session_id, session_state, len) = {
            let mut guard = match self.inner.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            let effective_session_id = Self::resolve_session_id(session_id, &guard.session_id);
            let mut session_state = {
                let map_guard = match self.by_session.read() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                map_guard
                    .get(&effective_session_id)
                    .cloned()
                    .unwrap_or_else(|| guard.clone())
            };
            if session_id.is_some_and(|raw| !raw.trim().is_empty())
                || session_state.session_id != effective_session_id
            {
                let rel_path =
                    format_plan_artifact_relative_path(tool_name, &effective_session_id)?;
                session_state.session_id.clone_from(&effective_session_id);
                session_state.plan_file_path = PathBuf::from(rel_path);
            }

            let rel_str = session_state
                .plan_file_path
                .to_string_lossy()
                .replace('\\', "/");
            let root = self.workspace_root();
            if !flm_config::is_plan_artifact_path_in_workspace(&root, &rel_str) {
                return Err(ToolError::InvalidArgs {
                    name: tool_name.clone(),
                    reason: format!(
                        "plan artifact path '{rel_str}' is outside {PLAN_ARTIFACTS_DIR_PREFIX}"
                    ),
                });
            }

            let resolved = root.join(&session_state.plan_file_path);
            let metadata = fs::metadata(&resolved).map_err(|err| ToolError::ExecutionFailed {
                name: tool_name.clone(),
                message: format!("{ERR_MISSING_PLAN_ARTIFACT_PREFIX}{rel_str}: {err}"),
            })?;
            if !metadata.is_file() || metadata.len() == 0 {
                return Err(ToolError::ExecutionFailed {
                    name: tool_name.clone(),
                    message: format!("{ERR_MISSING_PLAN_ARTIFACT_PREFIX}{rel_str}"),
                });
            }

            session_state.active_mode = SessionExecutionMode::Standard;
            session_state.approved_by_user = true;
            session_state.summary = summary;
            *guard = session_state.clone();
            drop(guard);
            (effective_session_id, session_state, metadata.len())
        };
        {
            let mut map_guard = match self.by_session.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            map_guard.insert(effective_session_id, session_state.clone());
        }
        Ok((session_state, len))
    }
}

/// Arguments for [`PlanEnterTool`] (`plan_enter`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PlanEnterArgs {
    /// Optional session identifier used to name `.flm/plans/<session_id>.md`.
    #[serde(default)]
    pub session_id: Option<String>,
    /// Optional description of the planning goal or scope.
    #[serde(default)]
    pub goal: Option<String>,
}

/// Structured result returned by [`PlanEnterTool`] (`plan_enter`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanEnterResult {
    /// Machine-readable transition status (`"entered_plan_mode"`).
    pub status: String,
    /// Active session execution mode (`"plan_read_only"`).
    pub active_mode: SessionExecutionMode,
    /// Session identifier owning the plan artifact.
    pub session_id: String,
    /// Workspace-relative path where the plan markdown must be written (`.flm/plans/<session_id>.md`).
    pub plan_file_path: String,
    /// Optional planning goal echoed back.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub goal: Option<String>,
}

/// Built-in `plan_enter` tool switching the session into [`SessionExecutionMode::PlanReadOnly`] (`L130.D.1`).
#[derive(Debug, Clone)]
pub struct PlanEnterTool {
    spec: ToolSpec,
    state: SharedPlanModeState,
}

impl Default for PlanEnterTool {
    fn default() -> Self {
        Self::new(SharedPlanModeState::default())
    }
}

impl PlanEnterTool {
    /// Creates a new [`PlanEnterTool`] bound to `state`.
    #[must_use]
    pub fn new(state: SharedPlanModeState) -> Self {
        let desc = crate::prompts::tool_prompts::render_tool_plan_enter_description();
        let spec = ToolSpec::for_rust_tool::<Self>(&desc).with_idempotent(true);
        Self { spec, state }
    }

    /// Returns a reference to the shared [`SharedPlanModeState`].
    #[must_use]
    pub const fn state(&self) -> &SharedPlanModeState {
        &self.state
    }
}

crate::impl_stateful_llm_tool!(
    PlanEnterTool,
    PlanEnterArgs,
    TOOL_NAME_PLAN_ENTER,
    PLAN_ENTER_DESCRIPTION,
    crate::prompts::tool_prompts::render_tool_plan_enter_description
);

impl Tool for PlanEnterTool {
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Pure
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let parsed: PlanEnterArgs =
            serde_json::from_value(args.clone()).map_err(|err| ToolError::InvalidArgs {
                name: self.spec.name.clone(),
                reason: format!("invalid plan_enter arguments: {err}"),
            })?;
        let state = self
            .state
            .enter_plan_mode(&self.spec.name, parsed.session_id.as_deref())?;
        let result = PlanEnterResult {
            status: STATUS_ENTERED_PLAN_MODE.to_owned(),
            active_mode: state.active_mode,
            session_id: state.session_id,
            plan_file_path: state.plan_file_path.to_string_lossy().replace('\\', "/"),
            goal: parsed.goal,
        };
        serde_json::to_value(result).map_err(|err| ToolError::Internal {
            name: self.spec.name.clone(),
            message: format!("failed to serialize PlanEnterResult: {err}"),
        })
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(async move { self.execute_sync(args) })
    }
}

/// Arguments for [`PlanExitTool`] (`plan_exit`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PlanExitArgs {
    /// Optional session identifier locating `.flm/plans/<session_id>.md`.
    #[serde(default)]
    pub session_id: Option<String>,
    /// Optional summary of the completed plan presented for user approval.
    #[serde(default)]
    pub summary: Option<String>,
}

/// Structured result returned by [`PlanExitTool`] (`plan_exit`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanExitResult {
    /// Machine-readable transition status (`"exited_plan_mode"`).
    pub status: String,
    /// Active session execution mode after exit (`"standard"`).
    pub active_mode: SessionExecutionMode,
    /// Session identifier owning the plan artifact.
    pub session_id: String,
    /// Workspace-relative path of the verified plan artifact (`.flm/plans/<session_id>.md`).
    pub plan_file_path: String,
    /// Size of the verified plan artifact in bytes.
    pub plan_bytes: u64,
    /// Whether user/session approval was recorded for the transition to `Build` mode.
    pub approved_by_user: bool,
    /// Optional summary of the plan.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
}

/// Built-in `plan_exit` tool verifying `.flm/plans/<session_id>.md` and transitioning back to
/// [`SessionExecutionMode::Standard`] (`Build` mode, `L130.D.1`).
#[derive(Debug, Clone)]
pub struct PlanExitTool {
    spec: ToolSpec,
    state: SharedPlanModeState,
}

impl Default for PlanExitTool {
    fn default() -> Self {
        Self::new(SharedPlanModeState::default())
    }
}

impl PlanExitTool {
    /// Creates a new [`PlanExitTool`] bound to `state`.
    #[must_use]
    pub fn new(state: SharedPlanModeState) -> Self {
        let desc = crate::prompts::tool_prompts::render_tool_plan_exit_description();
        let spec = ToolSpec::for_rust_tool::<Self>(&desc).with_idempotent(false);
        Self { spec, state }
    }

    /// Returns a reference to the shared [`SharedPlanModeState`].
    #[must_use]
    pub const fn state(&self) -> &SharedPlanModeState {
        &self.state
    }
}

crate::impl_stateful_llm_tool!(
    PlanExitTool,
    PlanExitArgs,
    TOOL_NAME_PLAN_EXIT,
    PLAN_EXIT_DESCRIPTION,
    crate::prompts::tool_prompts::render_tool_plan_exit_description
);

impl Tool for PlanExitTool {
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Pure
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let parsed: PlanExitArgs =
            serde_json::from_value(args.clone()).map_err(|err| ToolError::InvalidArgs {
                name: self.spec.name.clone(),
                reason: format!("invalid plan_exit arguments: {err}"),
            })?;
        let (state, plan_bytes) = self.state.exit_plan_mode(
            &self.spec.name,
            parsed.session_id.as_deref(),
            parsed.summary,
        )?;
        let result = PlanExitResult {
            status: STATUS_EXITED_PLAN_MODE.to_owned(),
            active_mode: state.active_mode,
            session_id: state.session_id,
            plan_file_path: state.plan_file_path.to_string_lossy().replace('\\', "/"),
            plan_bytes,
            approved_by_user: state.approved_by_user,
            summary: state.summary,
        };
        serde_json::to_value(result).map_err(|err| ToolError::Internal {
            name: self.spec.name.clone(),
            message: format!("failed to serialize PlanExitResult: {err}"),
        })
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(async move { self.execute_sync(args) })
    }
}
