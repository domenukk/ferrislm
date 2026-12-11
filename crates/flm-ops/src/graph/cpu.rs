//! Single-threaded CPU scalar reference graph implementation (Tier 4).

#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    sync::{
        Arc, RwLock,
        mpsc::{Sender, channel},
    },
    thread::{self, JoinHandle},
};

use graph_device::{
    BackendId, Deadline, DeadlineStatus, GraphCaps, GraphDevice, GraphError, GraphSource,
    OracleTier, PreparedGraph, Ticket, TicketAllocator,
};

use crate::{
    graph::weights::PrerouterWeights,
    kernels::prerouter::{PrerouterCpuInputs, prerouter_cpu},
};

#[derive(Debug)]
enum CpuJobStatus {
    Pending { deadline: Option<Deadline> },
    Completed { output: Vec<f32> },
    Aborted,
}

struct JobMessage {
    ticket: Ticket,
    in_feats: Vec<f32>,
    deadline: Option<Deadline>,
}

/// Tier 4 CPU scalar reference prepared graph.
pub struct CpuGraph {
    weights: Arc<PrerouterWeights>,
    allocator: TicketAllocator,
    jobs: Arc<RwLock<HashMap<Ticket, CpuJobStatus>>>,
    tx: Option<Sender<JobMessage>>,
    worker: Option<JoinHandle<()>>,
}

impl core::fmt::Debug for CpuGraph {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "CpuGraph {{ feat_dim: {}, hidden_dim: {}, num_experts: {} }}",
            self.weights.feat_dim, self.weights.hidden_dim, self.weights.num_experts
        )
    }
}

impl CpuGraph {
    /// Creates a new [`CpuGraph`] with the given weights.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::Backend`] if worker thread spawning fails.
    pub fn new(weights: Arc<PrerouterWeights>) -> Result<Self, GraphError> {
        let (tx, rx) = channel::<JobMessage>();
        let jobs = Arc::new(RwLock::new(HashMap::new()));

        let weights_clone = Arc::clone(&weights);
        let jobs_clone = Arc::clone(&jobs);

        let worker = thread::Builder::new()
            .name("flm-cpu-graph-worker".to_owned())
            .spawn(move || {
                while let Ok(msg) = rx.recv() {
                    let Ok(jobs_lock) = jobs_clone.read() else {
                        break;
                    };
                    if matches!(jobs_lock.get(&msg.ticket), Some(CpuJobStatus::Aborted)) {
                        continue;
                    }
                    drop(jobs_lock);

                    if msg.deadline.as_ref().is_some_and(Deadline::has_expired) {
                        continue;
                    }

                    let mut out_logits = vec![0.0f32; weights_clone.num_experts];
                    let mut cpu_inputs = PrerouterCpuInputs {
                        in_feats: &msg.in_feats,
                        w_init: &weights_clone.w_init,
                        w_fc1: &weights_clone.w_fc1,
                        w_fc2: &weights_clone.w_fc2,
                        feat_dim: weights_clone.feat_dim,
                        hidden_dim: weights_clone.hidden_dim,
                        num_experts: weights_clone.num_experts,
                        out_logits: &mut out_logits,
                    };
                    prerouter_cpu(&mut cpu_inputs);

                    match jobs_clone.write() {
                        Ok(mut jobs_lock) => {
                            let status_slot = jobs_lock.get_mut(&msg.ticket);
                            if let Some(status @ CpuJobStatus::Pending { .. }) = status_slot {
                                *status = CpuJobStatus::Completed { output: out_logits };
                            }
                        }
                        Err(err) => {
                            tracing::error!("Failed to acquire CPU jobs write lock: {err}");
                        }
                    }
                }
            })
            .map_err(|e| GraphError::Backend {
                message: format!("failed to spawn CPU worker thread: {e}"),
            })?;

        Ok(Self {
            weights,
            allocator: TicketAllocator::new(),
            jobs,
            tx: Some(tx),
            worker: Some(worker),
        })
    }

    /// Creates a [`CpuGraph`] configured with conformance test weights.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] on worker thread initialization failure.
    pub fn conformance() -> Result<Self, GraphError> {
        Self::new(Arc::new(PrerouterWeights::conformance()))
    }

    /// Creates a [`CpuGraph`] configured with default 8B model weights.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] on worker thread initialization failure.
    pub fn default_8b() -> Result<Self, GraphError> {
        Self::new(Arc::new(PrerouterWeights::default_8b()))
    }

    /// Returns a reference to the prerouter weights.
    #[must_use]
    pub fn weights(&self) -> &PrerouterWeights {
        &self.weights
    }
}

impl Drop for CpuGraph {
    fn drop(&mut self) {
        self.tx = None;
        if let Some(handle) = self.worker.take()
            && let Err(e) = handle.join()
        {
            tracing::warn!("cpu graph worker thread panicked during shutdown: {e:?}");
        }
    }
}

impl PreparedGraph for CpuGraph {
    fn submit(&self, inputs: &[f32], deadline: Option<Deadline>) -> Result<Ticket, GraphError> {
        if inputs.is_empty() || inputs.len() > self.weights.feat_dim {
            return Err(GraphError::InvalidInputShape {
                expected: self.weights.feat_dim,
                actual: inputs.len(),
            });
        }

        let ticket = self.allocator.next_ticket();

        if let Some(dl) = deadline
            && let DeadlineStatus::Expired { overdue } = dl.status()
        {
            return Err(GraphError::DeadlineExceeded { ticket, overdue });
        }

        let mut in_feats = vec![0.0f32; self.weights.feat_dim];
        let dest =
            in_feats
                .get_mut(..inputs.len())
                .ok_or_else(|| GraphError::InvalidInputShape {
                    expected: self.weights.feat_dim,
                    actual: inputs.len(),
                })?;
        dest.copy_from_slice(inputs);

        {
            let mut jobs = self
                .jobs
                .write()
                .map_err(|err| GraphError::ExecutionFailed {
                    reason: format!("CPU graph jobs rwlock poisoned: {err}"),
                })?;
            jobs.insert(ticket, CpuJobStatus::Pending { deadline });
        }

        if let Some(tx) = &self.tx {
            tx.send(JobMessage {
                ticket,
                in_feats,
                deadline,
            })
            .map_err(|err| GraphError::ExecutionFailed {
                reason: format!("CPU worker thread disconnected: {err}"),
            })?;
        } else {
            return Err(GraphError::ExecutionFailed {
                reason: "CPU worker thread already shut down".to_owned(),
            });
        }

        Ok(ticket)
    }

    fn try_take(&self, ticket: Ticket) -> Result<Option<Vec<f32>>, GraphError> {
        // Fast-path read check first to avoid write lock contention during polling
        {
            let jobs = self
                .jobs
                .read()
                .map_err(|err| GraphError::ExecutionFailed {
                    reason: format!("CPU graph jobs rwlock poisoned: {err}"),
                })?;

            match jobs.get(&ticket) {
                None => return Err(GraphError::TicketNotFound(ticket)),
                Some(CpuJobStatus::Pending { deadline }) => {
                    if let Some(dl) = deadline
                        && let DeadlineStatus::Expired { .. } = dl.status()
                    {
                        // Needs write lock to remove expired job
                    } else {
                        return Ok(None);
                    }
                }
                _ => {}
            }
        }

        let mut jobs = self
            .jobs
            .write()
            .map_err(|err| GraphError::ExecutionFailed {
                reason: format!("CPU graph jobs rwlock poisoned: {err}"),
            })?;

        match jobs.get(&ticket) {
            None => Err(GraphError::TicketNotFound(ticket)),
            Some(CpuJobStatus::Aborted) => {
                jobs.remove(&ticket);
                Err(GraphError::Aborted(ticket))
            }
            Some(CpuJobStatus::Pending { deadline }) => {
                if let Some(dl) = deadline
                    && let DeadlineStatus::Expired { overdue } = dl.status()
                {
                    jobs.remove(&ticket);
                    return Err(GraphError::DeadlineExceeded { ticket, overdue });
                }
                Ok(None)
            }
            Some(CpuJobStatus::Completed { .. }) => {
                if let Some(CpuJobStatus::Completed { output }) = jobs.remove(&ticket) {
                    Ok(Some(output))
                } else {
                    Ok(None)
                }
            }
        }
    }

    fn try_take_into(&self, ticket: Ticket, out: &mut [f32]) -> Result<bool, GraphError> {
        let mut jobs = self
            .jobs
            .write()
            .map_err(|err| GraphError::ExecutionFailed {
                reason: format!("CPU graph jobs rwlock poisoned: {err}"),
            })?;

        match jobs.get(&ticket) {
            None => Err(GraphError::TicketNotFound(ticket)),
            Some(CpuJobStatus::Aborted) => {
                jobs.remove(&ticket);
                Err(GraphError::Aborted(ticket))
            }
            Some(CpuJobStatus::Pending { deadline }) => {
                if let Some(dl) = deadline
                    && let DeadlineStatus::Expired { overdue } = dl.status()
                {
                    jobs.remove(&ticket);
                    return Err(GraphError::DeadlineExceeded { ticket, overdue });
                }
                Ok(false)
            }
            Some(CpuJobStatus::Completed { output }) => {
                for (dst, &src) in out.iter_mut().zip(output.iter()) {
                    *dst = src;
                }
                jobs.remove(&ticket);
                drop(jobs);
                Ok(true)
            }
        }
    }

    fn is_ready(&self, ticket: Ticket) -> Result<bool, GraphError> {
        let status = self
            .jobs
            .read()
            .map_err(|err| GraphError::ExecutionFailed {
                reason: format!("CPU graph jobs rwlock poisoned: {err}"),
            })?
            .get(&ticket)
            .map(|s| match s {
                CpuJobStatus::Aborted => Err(GraphError::Aborted(ticket)),
                CpuJobStatus::Pending { deadline } => {
                    if let Some(dl) = deadline
                        && let DeadlineStatus::Expired { overdue } = dl.status()
                    {
                        return Err(GraphError::DeadlineExceeded { ticket, overdue });
                    }
                    Ok(false)
                }
                CpuJobStatus::Completed { .. } => Ok(true),
            });

        status.unwrap_or(Err(GraphError::TicketNotFound(ticket)))
    }

    fn abort(&self, ticket: Ticket) -> Result<(), GraphError> {
        let mut jobs = self
            .jobs
            .write()
            .map_err(|err| GraphError::ExecutionFailed {
                reason: format!("CPU graph jobs rwlock poisoned: {err}"),
            })?;

        let Some(status) = jobs.get_mut(&ticket) else {
            return Err(GraphError::TicketNotFound(ticket));
        };

        *status = CpuJobStatus::Aborted;
        drop(jobs);
        Ok(())
    }
}

/// Tier 4 CPU scalar reference graph device.
#[derive(Debug)]
pub struct CpuGraphDevice {
    caps: GraphCaps,
    weights: Arc<PrerouterWeights>,
}

impl CpuGraphDevice {
    /// Creates a new [`CpuGraphDevice`] with the given weights.
    #[must_use]
    pub fn new(weights: Arc<PrerouterWeights>) -> Self {
        Self {
            caps: GraphCaps::cpu_reference(),
            weights,
        }
    }

    /// Creates a [`CpuGraphDevice`] configured with conformance test weights.
    #[must_use]
    pub fn conformance() -> Self {
        Self::new(Arc::new(PrerouterWeights::conformance()))
    }

    /// Creates a [`CpuGraphDevice`] configured with default 8B model weights.
    #[must_use]
    pub fn default_8b() -> Self {
        Self::new(Arc::new(PrerouterWeights::default_8b()))
    }

    /// Returns a reference to the prerouter weights.
    #[must_use]
    pub fn weights(&self) -> &PrerouterWeights {
        &self.weights
    }
}

impl GraphDevice for CpuGraphDevice {
    fn caps(&self) -> &GraphCaps {
        &self.caps
    }

    fn prepare(&self, source: &GraphSource) -> Result<Arc<dyn PreparedGraph>, GraphError> {
        match source {
            GraphSource::Native => {
                let graph = CpuGraph::new(Arc::clone(&self.weights))?;
                Ok(Arc::new(graph))
            }
            GraphSource::Bytes(bytes) => {
                let weights = PrerouterWeights::from_bytes(bytes)?;
                let graph = CpuGraph::new(Arc::new(weights))?;
                Ok(Arc::new(graph))
            }
            GraphSource::File(path) => {
                let bytes = std::fs::read(path)?;
                let weights = PrerouterWeights::from_bytes(&bytes)?;
                let graph = CpuGraph::new(Arc::new(weights))?;
                Ok(Arc::new(graph))
            }
        }
    }

    fn tier(&self) -> OracleTier {
        OracleTier::Tier4CpuScalarReference
    }

    fn backend_id(&self) -> BackendId {
        BackendId::CpuScalar
    }
}
