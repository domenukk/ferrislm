//! Device abstractions and prepared graph traits for coprocessor execution.

use std::sync::Arc;

use crate::{
    caps::GraphCaps,
    deadline::Deadline,
    error::GraphError,
    source::GraphSource,
    ticket::Ticket,
    tier::{BackendId, OracleTier},
};

/// Coprocessor device capable of preparing executable graphs and reporting hardware capabilities.
pub trait GraphDevice: Send + Sync + core::fmt::Debug {
    /// Returns the capability description for this device.
    fn caps(&self) -> &GraphCaps;

    /// Prepares an executable graph instance from the given source representation.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] if compilation, initialization, or graph loading fails.
    fn prepare(&self, source: &GraphSource) -> Result<Arc<dyn PreparedGraph>, GraphError>;

    /// Returns the oracle tier supported by this device.
    fn tier(&self) -> OracleTier;

    /// Returns the concrete backend identifier for this device.
    fn backend_id(&self) -> BackendId;
}

/// Prepared fixed-shape graph executable on a coprocessor or background queue.
pub trait PreparedGraph: Send + Sync + core::fmt::Debug {
    /// Submits inputs for asynchronous execution.
    ///
    /// **Returns immediately and never blocks.**
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::InvalidInputShape`] if input dimensions do not match,
    /// [`GraphError::DeadlineExceeded`] if the deadline is already expired,
    /// or other [`GraphError`] on dispatch failure.
    fn submit(&self, inputs: &[f32], deadline: Option<Deadline>) -> Result<Ticket, GraphError>;

    /// Polls for the execution result of the given ticket.
    ///
    /// **Never blocks the calling thread.**
    ///
    /// Returns `Ok(Some(outputs))` if execution has completed, or `Ok(None)` if still in flight.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::InvalidTicket`] or [`GraphError::TicketNotFound`] if the ticket is unknown,
    /// [`GraphError::DeadlineExceeded`] if execution passed its deadline,
    /// [`GraphError::Aborted`] if execution was cancelled,
    /// or other [`GraphError`] on device failure.
    fn try_take(&self, ticket: Ticket) -> Result<Option<Vec<f32>>, GraphError>;

    /// Polls for the execution result of the given ticket, writing outputs directly into `out`
    /// without heap allocation (`L75.H.6`).
    ///
    /// Returns `Ok(true)` if execution completed and `out` was populated, or `Ok(false)` if still in flight.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] on unknown ticket, expired deadline, or device failure.
    fn try_take_into(&self, ticket: Ticket, out: &mut [f32]) -> Result<bool, GraphError> {
        if let Some(outputs) = self.try_take(ticket)? {
            if out.len() != outputs.len() {
                return Err(GraphError::InvalidInputShape {
                    expected: outputs.len(),
                    actual: out.len(),
                });
            }
            for (dst, &src) in out.iter_mut().zip(outputs.iter()) {
                *dst = src;
            }
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Checks whether execution for the given ticket has completed.
    ///
    /// **Never blocks.**
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::InvalidTicket`] or [`GraphError::TicketNotFound`] if unknown,
    /// or other [`GraphError`] on device query error.
    fn is_ready(&self, ticket: Ticket) -> Result<bool, GraphError>;

    /// Cancels or abandons execution of the given ticket.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::InvalidTicket`] if unknown, or other [`GraphError`] on cancellation failure.
    fn abort(&self, ticket: Ticket) -> Result<(), GraphError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug)]
    struct DummyGraph;

    impl PreparedGraph for DummyGraph {
        fn submit(
            &self,
            _inputs: &[f32],
            _deadline: Option<Deadline>,
        ) -> Result<Ticket, GraphError> {
            Err(GraphError::ExecutionFailed {
                reason: "dummy".to_owned(),
            })
        }

        fn try_take(&self, ticket: Ticket) -> Result<Option<Vec<f32>>, GraphError> {
            Err(GraphError::TicketNotFound(ticket))
        }

        fn is_ready(&self, ticket: Ticket) -> Result<bool, GraphError> {
            Err(GraphError::TicketNotFound(ticket))
        }

        fn abort(&self, ticket: Ticket) -> Result<(), GraphError> {
            Err(GraphError::TicketNotFound(ticket))
        }
    }

    #[derive(Debug)]
    struct DummyDevice {
        caps: GraphCaps,
    }

    impl GraphDevice for DummyDevice {
        fn caps(&self) -> &GraphCaps {
            &self.caps
        }

        fn prepare(&self, _source: &GraphSource) -> Result<Arc<dyn PreparedGraph>, GraphError> {
            Ok(Arc::new(DummyGraph))
        }

        fn tier(&self) -> OracleTier {
            OracleTier::Tier4CpuScalarReference
        }

        fn backend_id(&self) -> BackendId {
            BackendId::CpuScalar
        }
    }

    #[test]
    fn dummy_device_and_graph_interface() {
        let dev = DummyDevice {
            caps: GraphCaps::cpu_reference(),
        };
        assert_eq!(dev.tier(), OracleTier::Tier4CpuScalarReference);
        assert_eq!(dev.backend_id(), BackendId::CpuScalar);
        let prep = dev.prepare(&GraphSource::Native);
        assert!(prep.is_ok());
    }

    #[derive(Debug)]
    struct FixedOutputGraph;

    impl PreparedGraph for FixedOutputGraph {
        fn submit(
            &self,
            _inputs: &[f32],
            _deadline: Option<Deadline>,
        ) -> Result<Ticket, GraphError> {
            Ok(Ticket::new(core::num::NonZeroU64::MIN))
        }

        fn try_take(&self, _ticket: Ticket) -> Result<Option<Vec<f32>>, GraphError> {
            Ok(Some(vec![1.0, 2.0, 3.0]))
        }

        fn is_ready(&self, _ticket: Ticket) -> Result<bool, GraphError> {
            Ok(true)
        }

        fn abort(&self, _ticket: Ticket) -> Result<(), GraphError> {
            Ok(())
        }
    }

    #[test]
    fn try_take_into_rejects_length_mismatch() {
        let graph = FixedOutputGraph;
        let ticket = Ticket::new(core::num::NonZeroU64::MIN);
        let mut short_out = [0.0_f32; 2];
        let err = graph
            .try_take_into(ticket, &mut short_out)
            .expect_err("length mismatch must fail");
        assert!(matches!(
            err,
            GraphError::InvalidInputShape {
                expected: 3,
                actual: 2,
            }
        ));

        let mut exact_out = [0.0_f32; 3];
        let taken = graph
            .try_take_into(ticket, &mut exact_out)
            .expect("matching length must succeed");
        assert!(taken);
        assert_eq!(
            exact_out.map(f32::to_bits),
            [1.0_f32, 2.0, 3.0].map(f32::to_bits)
        );
    }
}
