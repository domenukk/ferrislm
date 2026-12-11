#![forbid(unsafe_code)]
//! Revert handles and workspace undo support for filesystem mutations (`L98.D.3`, §10.11).

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::{tool::ToolError, types::ToolName};

/// Revert handle returned for a completed workspace mutation (`L98.D.3`, §10.11).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RevertHandle {
    /// Commit ID representing the mutation in VCS.
    pub commit_id: String,
    /// Parent commit ID before the mutation was applied.
    pub parent_commit_id: String,
    /// Change ID of the mutation in VCS.
    pub change_id: String,
    /// Human-readable label or description of the mutation for `/undo` display.
    pub description: String,
    /// List of relative paths modified by this mutation.
    pub modified_paths: Vec<String>,
    /// Monotonic sequence number of this mutation within the sandbox.
    pub mutation_seq: u64,
}

impl RevertHandle {
    /// Creates a new [`RevertHandle`].
    #[must_use]
    pub fn new(
        commit_id: impl Into<String>,
        parent_commit_id: impl Into<String>,
        change_id: impl Into<String>,
        description: impl Into<String>,
        modified_paths: Vec<String>,
        mutation_seq: u64,
    ) -> Self {
        Self {
            commit_id: commit_id.into(),
            parent_commit_id: parent_commit_id.into(),
            change_id: change_id.into(),
            description: description.into(),
            modified_paths,
            mutation_seq,
        }
    }

    /// Returns the commit ID string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.commit_id
    }

    /// Returns the commit ID string slice.
    #[must_use]
    pub fn commit_id(&self) -> &str {
        &self.commit_id
    }

    /// Returns the parent commit ID string slice.
    #[must_use]
    pub fn parent_commit_id(&self) -> &str {
        &self.parent_commit_id
    }

    /// Returns the change ID string slice.
    #[must_use]
    pub fn change_id(&self) -> &str {
        &self.change_id
    }

    /// Returns the list of modified paths.
    #[must_use]
    pub fn modified_paths(&self) -> &[String] {
        &self.modified_paths
    }

    /// Formats an interactive `/undo` command string referencing this mutation handle.
    #[must_use]
    pub fn undo_command_hint(&self) -> String {
        format!("/undo {}", self.commit_id)
    }
}

impl fmt::Display for RevertHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.commit_id)
    }
}

impl super::FsSandbox {
    /// Returns all [`RevertHandle`]s recorded for mutations in this sandbox in chronological order (`L98.D.3`, §10.11).
    #[must_use]
    pub fn revert_handles(&self) -> Vec<RevertHandle> {
        match self.revert_handles.lock() {
            Ok(h) => h.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    /// Returns the most recent [`RevertHandle`] if any mutations occurred (`L98.D.3`, §10.11).
    #[must_use]
    pub fn last_revert_handle(&self) -> Option<RevertHandle> {
        match self.revert_handles.lock() {
            Ok(h) => h.last().cloned(),
            Err(poisoned) => poisoned.into_inner().last().cloned(),
        }
    }

    /// Reverts the specified [`RevertHandle`], restoring all affected files to their pre-mutation state (`L98.D.3`, §10.11).
    ///
    /// # Errors
    /// Returns [`ToolError::ExecutionFailed`] if the VCS engine is missing or restoration fails.
    pub fn revert_handle(&self, handle: &RevertHandle) -> Result<Vec<String>, ToolError> {
        let vcs = self
            .vcs_engine
            .as_ref()
            .ok_or_else(|| ToolError::ExecutionFailed {
                name: ToolName::new(crate::names::TOOL_NAME_FS_SANDBOX),
                message: "cannot revert: VCS engine is not attached to this sandbox".to_owned(),
            })?;
        let mut engine = vcs.lock().map_err(|poisoned| ToolError::ExecutionFailed {
            name: ToolName::new(crate::names::TOOL_NAME_FS_SANDBOX),
            message: format!("VCS lock poisoned during revert: {poisoned}"),
        })?;

        let commit_id = flm_vcs::CommitId(handle.commit_id.clone());
        let restored =
            engine
                .revert_commit(&commit_id, None)
                .map_err(|err| ToolError::ExecutionFailed {
                    name: ToolName::new(crate::names::TOOL_NAME_FS_SANDBOX),
                    message: format!("failed to revert commit '{}': {err}", handle.commit_id),
                })?;
        drop(engine);
        Ok(restored)
    }

    /// Pops and reverts the most recent [`RevertHandle`] in this sandbox (`/undo`, `L98.D.3`, §10.11).
    ///
    /// # Errors
    /// Returns [`ToolError::ExecutionFailed`] if the VCS engine is missing or restoration fails.
    pub fn undo(&self) -> Result<Option<RevertHandle>, ToolError> {
        let last_handle = {
            let mut handles =
                self.revert_handles
                    .lock()
                    .map_err(|poisoned| ToolError::ExecutionFailed {
                        name: ToolName::new(crate::names::TOOL_NAME_FS_SANDBOX),
                        message: format!("revert_handles lock poisoned: {poisoned}"),
                    })?;
            handles.pop()
        };
        let Some(handle) = last_handle else {
            return Ok(None);
        };
        self.revert_handle(&handle)?;
        Ok(Some(handle))
    }
}
