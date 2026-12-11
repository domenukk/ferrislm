#![forbid(unsafe_code)]
//! Task persistence, recovery, and execution errors.

use std::io;

use crate::types::TaskId;

/// Typed errors encountered during task storage, recovery, or execution.
#[derive(Debug, thiserror::Error)]
pub enum TaskError {
    /// IO error during task store access.
    #[error("task I/O error: {0}")]
    Io(#[from] io::Error),

    /// Serialization or deserialization error.
    #[error("task serialization error: {0}")]
    Serialization(#[from] serde_json::Error),

    /// Task record was not found in the store.
    #[error("task '{id}' not found")]
    NotFound {
        /// Identifier of missing task.
        id: TaskId,
    },

    /// Corrupted checkpoint or invalid state data.
    #[error("corrupt task checkpoint for '{id}': {details}")]
    CorruptCheckpoint {
        /// Task identifier.
        id: TaskId,
        /// Description of corruption.
        details: String,
    },

    /// Invalid state transition for task.
    #[error("invalid task state transition for '{id}' from {from} to {to}")]
    InvalidStateTransition {
        /// Task identifier.
        id: TaskId,
        /// Original status.
        from: String,
        /// Target status.
        to: String,
    },

    /// Execution failure during task execution.
    #[error("task execution failed: {0}")]
    Execution(String),
}
