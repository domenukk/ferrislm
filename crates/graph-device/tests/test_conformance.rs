// verification-level: V6
//! Integration and conformance test suite for graph-device.
#![cfg(test)]

use std::{
    collections::HashMap,
    num::NonZeroU64,
    sync::Mutex,
    time::{Duration, Instant},
};

use graph_device::{
    BackendId, Deadline, GraphCaps, GraphError, GraphSource, OracleTier, PreparedGraph, Ticket,
    TicketAllocator, run_oracle_conformance,
};

#[derive(Debug)]
struct MockJob {
    inputs: Vec<f32>,
    deadline: Option<Deadline>,
    submit_time: Instant,
    delay: Duration,
    aborted: bool,
}

#[derive(Debug)]
struct ConformingGraph {
    jobs: Mutex<HashMap<Ticket, MockJob>>,
    allocator: TicketAllocator,
    delay: Duration,
}

impl ConformingGraph {
    fn new(delay: Duration) -> Self {
        Self {
            jobs: Mutex::new(HashMap::new()),
            allocator: TicketAllocator::new(),
            delay,
        }
    }
}

impl PreparedGraph for ConformingGraph {
    fn submit(&self, inputs: &[f32], deadline: Option<Deadline>) -> Result<Ticket, GraphError> {
        if let Some(dl) = deadline
            && let Some(overdue) = dl.overdue()
        {
            return Err(GraphError::DeadlineExceeded {
                ticket: Ticket::new(NonZeroU64::MIN),
                overdue,
            });
        }

        let ticket = self.allocator.next_ticket();
        let job = MockJob {
            inputs: inputs.to_vec(),
            deadline,
            submit_time: Instant::now(),
            delay: self.delay,
            aborted: false,
        };

        self.jobs
            .lock()
            .map_err(|e| GraphError::Backend {
                message: e.to_string(),
            })?
            .insert(ticket, job);

        Ok(ticket)
    }

    fn try_take(&self, ticket: Ticket) -> Result<Option<Vec<f32>>, GraphError> {
        let mut guard = self.jobs.lock().map_err(|e| GraphError::Backend {
            message: e.to_string(),
        })?;
        let job = guard
            .get_mut(&ticket)
            .ok_or(GraphError::TicketNotFound(ticket))?;

        if job.aborted {
            guard.remove(&ticket);
            drop(guard);
            return Err(GraphError::Aborted(ticket));
        }

        if let Some(dl) = &job.deadline
            && let Some(overdue) = dl.overdue()
        {
            guard.remove(&ticket);
            drop(guard);
            return Err(GraphError::DeadlineExceeded { ticket, overdue });
        }

        if job.submit_time.elapsed() < job.delay {
            drop(guard);
            return Ok(None);
        }

        let completed = guard
            .remove(&ticket)
            .ok_or(GraphError::TicketNotFound(ticket))?;
        drop(guard);
        let output = completed.inputs.iter().map(|x| x * 2.0).collect();
        Ok(Some(output))
    }

    fn is_ready(&self, ticket: Ticket) -> Result<bool, GraphError> {
        let guard = self.jobs.lock().map_err(|e| GraphError::Backend {
            message: e.to_string(),
        })?;
        let job = guard
            .get(&ticket)
            .ok_or(GraphError::TicketNotFound(ticket))?;

        if job.aborted {
            drop(guard);
            return Err(GraphError::Aborted(ticket));
        }

        if let Some(dl) = &job.deadline
            && let Some(overdue) = dl.overdue()
        {
            drop(guard);
            return Err(GraphError::DeadlineExceeded { ticket, overdue });
        }

        let ready = job.submit_time.elapsed() >= job.delay;
        drop(guard);
        Ok(ready)
    }

    fn abort(&self, ticket: Ticket) -> Result<(), GraphError> {
        let mut guard = self.jobs.lock().map_err(|e| GraphError::Backend {
            message: e.to_string(),
        })?;
        let job = guard
            .get_mut(&ticket)
            .ok_or(GraphError::TicketNotFound(ticket))?;
        job.aborted = true;
        drop(guard);
        Ok(())
    }
}

#[derive(Debug)]
struct BlockingPollGraph {
    inner: ConformingGraph,
    block_duration: Duration,
}

impl BlockingPollGraph {
    fn new(delay: Duration, block_duration: Duration) -> Self {
        Self {
            inner: ConformingGraph::new(delay),
            block_duration,
        }
    }
}

impl PreparedGraph for BlockingPollGraph {
    fn submit(&self, inputs: &[f32], deadline: Option<Deadline>) -> Result<Ticket, GraphError> {
        self.inner.submit(inputs, deadline)
    }

    fn try_take(&self, ticket: Ticket) -> Result<Option<Vec<f32>>, GraphError> {
        // Intentionally sleep to violate the < 100 microsecond non-blocking contract
        std::thread::sleep(self.block_duration);
        self.inner.try_take(ticket)
    }

    fn is_ready(&self, ticket: Ticket) -> Result<bool, GraphError> {
        self.inner.is_ready(ticket)
    }

    fn abort(&self, ticket: Ticket) -> Result<(), GraphError> {
        self.inner.abort(ticket)
    }
}

#[test]
fn conforming_mock_passes_oracle_conformance() {
    let mock = ConformingGraph::new(Duration::from_millis(5));
    let result = run_oracle_conformance(&mock);
    assert!(
        result.is_ok(),
        "Expected conforming mock to pass: {result:?}"
    );
}

#[test]
fn blocking_mock_fails_oracle_conformance() {
    // 1 millisecond sleep = 1000 µs >> 100 µs limit
    let blocking = BlockingPollGraph::new(Duration::from_millis(5), Duration::from_millis(1));
    let result = run_oracle_conformance(&blocking);

    assert!(
        result.is_err(),
        "Expected blocking mock to fail conformance"
    );
    let err_str = result.unwrap_err().to_string();
    assert!(
        err_str.contains("non-blocking contract violated"),
        "Unexpected error message: {err_str}"
    );
}

#[test]
fn unit_ticket_and_allocator() {
    let alloc = TicketAllocator::new();
    let t1 = alloc.next_ticket();
    let t2 = alloc.next_ticket();
    assert_ne!(t1, t2);
    assert_eq!(t1.as_u64(), 1);
    assert_eq!(t2.as_u64(), 2);
    assert_eq!(Ticket::from_raw(0), None);
    assert_eq!(Ticket::from_raw(1), Some(t1));
}

#[test]
fn unit_deadline_behavior() {
    let dl = Deadline::from_micros(500);
    assert!(!dl.has_expired());
    assert!(dl.remaining().is_some());
    assert_eq!(dl.overdue(), None);

    std::thread::sleep(Duration::from_millis(2));
    assert!(dl.has_expired());
    assert_eq!(dl.remaining(), None);
    assert!(dl.overdue().is_some());
    assert!(dl.status().is_expired());
}

#[test]
fn unit_oracle_tier_conversions() {
    let tiers = [
        (OracleTier::Tier1VendorNpu, "tier1-vendor-npu", 1),
        (
            OracleTier::Tier2AsyncVulkanQueue,
            "tier2-async-vulkan-queue",
            2,
        ),
        (OracleTier::Tier3InlineVulkan, "tier3-inline-vulkan", 3),
        (
            OracleTier::Tier4CpuScalarReference,
            "tier4-cpu-scalar-reference",
            4,
        ),
    ];

    for (tier, s, num) in tiers {
        assert_eq!(tier.as_str(), s);
        assert_eq!(tier.tier_number(), num);
        assert_eq!(s.parse::<OracleTier>().unwrap(), tier);
    }
}

#[test]
fn unit_backend_id_conversions() {
    let backends = [
        (
            BackendId::TensorNpu,
            "tensor-npu",
            OracleTier::Tier1VendorNpu,
        ),
        (BackendId::Hexagon, "hexagon", OracleTier::Tier1VendorNpu),
        (
            BackendId::NeuroPilot,
            "neuropilot",
            OracleTier::Tier1VendorNpu,
        ),
        (BackendId::CoreMl, "core-ml", OracleTier::Tier1VendorNpu),
        (
            BackendId::VulkanAsync,
            "vulkan-async",
            OracleTier::Tier2AsyncVulkanQueue,
        ),
        (
            BackendId::VulkanInline,
            "vulkan-inline",
            OracleTier::Tier3InlineVulkan,
        ),
        (
            BackendId::CpuScalar,
            "cpu-scalar",
            OracleTier::Tier4CpuScalarReference,
        ),
    ];

    for (backend, s, tier) in backends {
        assert_eq!(backend.as_str(), s);
        assert_eq!(backend.tier(), tier);
        assert_eq!(s.parse::<BackendId>().unwrap(), backend);
    }
}

#[test]
fn unit_graph_caps() {
    let caps = GraphCaps::async_vulkan();
    assert!(caps.supports_tier(OracleTier::Tier2AsyncVulkanQueue));
    assert!(caps.supports_tier(OracleTier::Tier3InlineVulkan));
    assert!(caps.supports_tier(OracleTier::Tier4CpuScalarReference));
    assert!(!caps.supports_tier(OracleTier::Tier1VendorNpu));
}

#[test]
fn unit_graph_source() {
    let floats = [1.0f32, -2.5, 3.5];
    let src = GraphSource::from_f32_slice(&floats);
    assert_eq!(src.as_f32_slice(), Some(floats.as_slice()));
    assert!(src.is_bytes());
}
