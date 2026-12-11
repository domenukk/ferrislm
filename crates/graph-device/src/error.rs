//! Strongly typed error definitions for graph coprocessor execution.

use std::time::Duration;

use thiserror::Error;

use crate::{
    ticket::Ticket,
    tier::{BackendId, OracleTier},
};

/// Strongly typed errors encountered during graph preparation, submission, and polling.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum GraphError {
    /// Graph execution is still in flight; polling returned no completed output.
    #[error("graph output not ready")]
    NotReady,

    /// Provided execution ticket is structurally invalid or zero.
    #[error("invalid ticket: {0}")]
    InvalidTicket(Ticket),

    /// Provided execution ticket was not found in active tracking.
    #[error("ticket not found: {0}")]
    TicketNotFound(Ticket),

    /// Execution corresponding to the ticket was aborted.
    #[error("ticket {0} was aborted")]
    Aborted(Ticket),

    /// Execution deadline was exceeded for the specified ticket.
    #[error("deadline exceeded for ticket {ticket}: overdue by {overdue:?}")]
    DeadlineExceeded {
        /// The ticket whose deadline was exceeded.
        ticket: Ticket,
        /// Duration by which the deadline was exceeded.
        overdue: Duration,
    },

    /// The underlying hardware coprocessor or device context was lost.
    #[error("coprocessor device lost: {reason}")]
    DeviceLost {
        /// Explanation for device loss.
        reason: String,
    },

    /// Underlying backend runtime or platform driver failure.
    #[error("backend error: {message}")]
    Backend {
        /// Error message from the backend.
        message: String,
    },

    /// Input tensor dimensions or element count did not match expected shape.
    #[error("invalid input shape: expected {expected} elements, got {actual} elements")]
    InvalidInputShape {
        /// Expected element count.
        expected: usize,
        /// Actual element count provided.
        actual: usize,
    },

    /// Requested oracle tier is unsupported on this platform or configuration.
    #[error("unsupported oracle tier: {0}")]
    UnsupportedTier(OracleTier),

    /// Requested hardware backend is unsupported on this platform.
    #[error("unsupported backend: {0}")]
    UnsupportedBackend(BackendId),

    /// Graph execution or dispatch failed.
    #[error("graph execution failed: {reason}")]
    ExecutionFailed {
        /// Failure details.
        reason: String,
    },

    /// Graph artifact or payload could not be parsed or is corrupted.
    #[error("graph payload corrupted: {reason}")]
    PayloadCorrupted {
        /// Reason payload is invalid.
        reason: String,
    },

    /// An I/O error occurred while loading graph artifacts.
    #[error("I/O error: {0}")]
    Io(String),

    /// Hardware accelerator or backend runtime is unavailable on this host/platform.
    #[error("graph backend unavailable: {0}")]
    Unavailable(String),
}

impl From<std::io::Error> for GraphError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err.to_string())
    }
}

/// Convenience result alias for graph device operations.
pub type Result<T> = core::result::Result<T, GraphError>;

#[cfg(test)]
mod tests {
    use core::num::NonZeroU64;

    use super::*;

    #[test]
    fn error_display_formatting() {
        let ticket = Ticket::new(NonZeroU64::new(42).unwrap());
        let err = GraphError::DeadlineExceeded {
            ticket,
            overdue: Duration::from_millis(15),
        };
        let formatted = err.to_string();
        assert!(formatted.contains("deadline exceeded for ticket Ticket(42)"));
        assert!(formatted.contains("15ms"));

        let err_shape = GraphError::InvalidInputShape {
            expected: 1536,
            actual: 512,
        };
        assert_eq!(
            err_shape.to_string(),
            "invalid input shape: expected 1536 elements, got 512 elements"
        );

        let io_err = std::io::Error::new(std::io::ErrorKind::NotFound, "file missing");
        let graph_io: GraphError = io_err.into();
        assert!(graph_io.to_string().contains("file missing"));
    }
}
