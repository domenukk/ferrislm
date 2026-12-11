//! Standardized conformance test suite for [`crate::PreparedGraph`] implementations.
//!
//! Enforces the critical invariant that [`crate::PreparedGraph::try_take`] and
//! [`crate::PreparedGraph::is_ready`] **never block** the caller and return in under 500 microseconds.

use std::{
    num::NonZeroU64,
    thread,
    time::{Duration, Instant},
};

use crate::{deadline::Deadline, device::PreparedGraph, error::GraphError, ticket::Ticket};

/// Maximum allowed wall-clock duration for any single non-blocking poll call (500 microseconds).
pub const MAX_POLL_DURATION: Duration = Duration::from_micros(500);

/// Polling sleep interval during in-flight wait loops (50 microseconds).
pub const POLL_INTERVAL: Duration = Duration::from_micros(50);

/// Maximum overall timeout waiting for eventual graph completion (2 seconds).
pub const EVENTUAL_COMPLETION_TIMEOUT: Duration = Duration::from_secs(2);

/// Test input vector used for conformance validation.
pub const CONFORMANCE_INPUTS: [f32; 4] = [1.0, 2.0, 3.0, 4.0];

/// Fabricated ticket raw value for invalid ticket rejection checks.
pub const FABRICATED_INVALID_TICKET_RAW: u64 = 0xFFFF_FFFF_FFFF_0000;

/// Error message when `try_take` violates the non-blocking time bound.
pub const ERR_TRY_TAKE_BLOCKED: &str =
    "non-blocking contract violated: try_take poll exceeded 500 microseconds";

/// Error message when `is_ready` violates the non-blocking time bound.
pub const ERR_IS_READY_BLOCKED: &str =
    "non-blocking contract violated: is_ready poll exceeded 500 microseconds";

/// Error message when graph execution times out.
pub const ERR_EVENTUAL_COMPLETION_TIMEOUT: &str =
    "conformance timeout waiting for prepared graph execution";

/// Error message when invalid ticket was accepted without error.
pub const ERR_INVALID_TICKET_ACCEPTED: &str =
    "invalid ticket was unexpectedly accepted without error";

/// Error message when expired deadline was not rejected.
pub const ERR_DEADLINE_NOT_ENFORCED: &str =
    "expired deadline was not rejected with DeadlineExceeded";

/// Error message when output vector is empty.
pub const ERR_EMPTY_OUTPUT: &str = "graph returned empty output vector on completion";

/// Error message when `is_ready` reported completion but `try_take` returned `None`.
pub const ERR_READY_WITHOUT_OUTPUT: &str =
    "is_ready returned true but subsequent try_take returned None";

/// Error message when aborted ticket was completed.
pub const ERR_ABORTED_TICKET_NOT_ABORTED: &str =
    "aborted ticket was completed or accepted unexpectedly";

/// Validates that submitting work and polling for completion is strictly non-blocking.
///
/// # Errors
///
/// Returns [`GraphError`] if polling blocks longer than 500 microseconds or times out.
pub fn check_submission_and_non_blocking_completion(
    graph: &dyn PreparedGraph,
) -> Result<(), GraphError> {
    let deadline = Deadline::from_secs(5);
    let ticket = graph.submit(&CONFORMANCE_INPUTS, Some(deadline))?;
    let start_time = Instant::now();

    loop {
        // Measure is_ready duration
        let t_ready_start = Instant::now();
        let ready = graph.is_ready(ticket)?;
        let t_ready_elapsed = t_ready_start.elapsed();
        if t_ready_elapsed > MAX_POLL_DURATION {
            return Err(GraphError::ExecutionFailed {
                reason: ERR_IS_READY_BLOCKED.to_owned(),
            });
        }

        // Measure try_take duration
        let t_take_start = Instant::now();
        let take_res = graph.try_take(ticket)?;
        let t_take_elapsed = t_take_start.elapsed();
        if t_take_elapsed > MAX_POLL_DURATION {
            return Err(GraphError::ExecutionFailed {
                reason: ERR_TRY_TAKE_BLOCKED.to_owned(),
            });
        }

        if let Some(outputs) = take_res {
            if outputs.is_empty() {
                return Err(GraphError::ExecutionFailed {
                    reason: ERR_EMPTY_OUTPUT.to_owned(),
                });
            }
            return Ok(());
        }

        if ready {
            return Err(GraphError::ExecutionFailed {
                reason: ERR_READY_WITHOUT_OUTPUT.to_owned(),
            });
        }

        if start_time.elapsed() > EVENTUAL_COMPLETION_TIMEOUT {
            return Err(GraphError::ExecutionFailed {
                reason: ERR_EVENTUAL_COMPLETION_TIMEOUT.to_owned(),
            });
        }

        thread::sleep(POLL_INTERVAL);
    }
}

/// Validates that unknown or fabricated tickets are rejected.
///
/// # Errors
///
/// Returns [`GraphError`] if invalid tickets are accepted without error.
pub fn check_invalid_ticket_rejection(graph: &dyn PreparedGraph) -> Result<(), GraphError> {
    let invalid_nz = match NonZeroU64::new(FABRICATED_INVALID_TICKET_RAW) {
        Some(v) => v,
        None => NonZeroU64::MIN,
    };
    let invalid_ticket = Ticket::new(invalid_nz);

    // try_take must fail with InvalidTicket or TicketNotFound
    match graph.try_take(invalid_ticket) {
        Err(GraphError::InvalidTicket(_) | GraphError::TicketNotFound(_)) => (),
        Ok(_) => {
            return Err(GraphError::ExecutionFailed {
                reason: ERR_INVALID_TICKET_ACCEPTED.to_owned(),
            });
        }
        Err(other) => return Err(other),
    }

    // is_ready must fail or return Ok(false)
    match graph.is_ready(invalid_ticket) {
        Err(GraphError::InvalidTicket(_) | GraphError::TicketNotFound(_)) | Ok(false) => (),
        Ok(true) => {
            return Err(GraphError::ExecutionFailed {
                reason: ERR_INVALID_TICKET_ACCEPTED.to_owned(),
            });
        }
        Err(other) => return Err(other),
    }

    // abort must fail or succeed idempotently
    match graph.abort(invalid_ticket) {
        Err(GraphError::InvalidTicket(_) | GraphError::TicketNotFound(_)) | Ok(()) => (),
        Err(other) => return Err(other),
    }

    Ok(())
}

/// Validates that expired deadlines are rejected with [`GraphError::DeadlineExceeded`].
///
/// # Errors
///
/// Returns [`GraphError`] if an expired deadline is not enforced.
pub fn check_deadline_handling(graph: &dyn PreparedGraph) -> Result<(), GraphError> {
    let expired_deadline = Deadline::from_micros(0);
    thread::sleep(Duration::from_millis(2));

    match graph.submit(&CONFORMANCE_INPUTS, Some(expired_deadline)) {
        Err(GraphError::DeadlineExceeded { .. }) => Ok(()),
        Ok(ticket) => {
            let start = Instant::now();
            loop {
                let t0 = Instant::now();
                let res = graph.try_take(ticket);
                let elapsed = t0.elapsed();
                if elapsed > MAX_POLL_DURATION {
                    return Err(GraphError::ExecutionFailed {
                        reason: ERR_TRY_TAKE_BLOCKED.to_owned(),
                    });
                }

                match res {
                    Err(GraphError::DeadlineExceeded { .. }) => return Ok(()),
                    Ok(None) => {
                        if start.elapsed() > Duration::from_millis(500) {
                            return Err(GraphError::ExecutionFailed {
                                reason: ERR_DEADLINE_NOT_ENFORCED.to_owned(),
                            });
                        }
                        thread::sleep(POLL_INTERVAL);
                    }
                    Ok(Some(_)) => {
                        return Err(GraphError::ExecutionFailed {
                            reason: ERR_DEADLINE_NOT_ENFORCED.to_owned(),
                        });
                    }
                    Err(other) => return Err(other),
                }
            }
        }
        Err(other) => Err(other),
    }
}

/// Validates that aborting an in-flight ticket cancels completion.
///
/// # Errors
///
/// Returns [`GraphError`] if cancellation fails.
pub fn check_abort_behavior(graph: &dyn PreparedGraph) -> Result<(), GraphError> {
    let ticket = graph.submit(&CONFORMANCE_INPUTS, None)?;
    graph.abort(ticket)?;

    let t0 = Instant::now();
    let res = graph.try_take(ticket);
    let elapsed = t0.elapsed();
    if elapsed > MAX_POLL_DURATION {
        return Err(GraphError::ExecutionFailed {
            reason: ERR_TRY_TAKE_BLOCKED.to_owned(),
        });
    }

    match res {
        Err(
            GraphError::Aborted(_) | GraphError::InvalidTicket(_) | GraphError::TicketNotFound(_),
        )
        | Ok(None) => Ok(()),
        Ok(Some(_)) => Err(GraphError::ExecutionFailed {
            reason: ERR_ABORTED_TICKET_NOT_ABORTED.to_owned(),
        }),
        Err(other) => Err(other),
    }
}

/// Executes the standardized coprocessor conformance suite against any [`PreparedGraph`].
///
/// # Errors
///
/// Returns [`GraphError`] if any conformance invariant is violated.
pub fn run_oracle_conformance(graph: &dyn PreparedGraph) -> Result<(), GraphError> {
    check_submission_and_non_blocking_completion(graph)?;
    check_invalid_ticket_rejection(graph)?;
    check_deadline_handling(graph)?;
    check_abort_behavior(graph)?;
    Ok(())
}
