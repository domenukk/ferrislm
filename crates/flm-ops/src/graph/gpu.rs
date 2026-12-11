//! Shared GPU compute execution engine for Tier 2 and Tier 3 graph backends.

#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

use gpu_compute::{
    ComputeDevice, ComputeKernel, DeviceBuffer, KernelSource, KernelSpec,
    buffer::{BufferDesc, BufferRef},
    dispatch::Dispatch,
    recorder::Submission,
};
use graph_device::{Deadline, DeadlineStatus, GraphError, Ticket, TicketAllocator};

use crate::{
    graph::weights::PrerouterWeights,
    kernels::prerouter::{
        DEFAULT_WORKGROUP_SIZE as PREROUTER_WORKGROUP_SIZE, PREROUTER_ENTRY, PrerouterParams,
    },
};

const ERR_PREROUTER_HIDDEN_DIM: &str = "prerouter hidden_dim must be a non-zero u32";
const F32_BYTES: usize = size_of::<f32>();
const INITIAL_SLOT_CAPACITY: usize = 4;

struct GpuSlot {
    in_feats_buf: Arc<dyn DeviceBuffer>,
    out_logits_buf: Arc<dyn DeviceBuffer>,
    in_use: bool,
    retiring_submission: Option<Box<dyn Submission>>,
}

#[derive(Debug)]
struct InFlightGpuJob {
    slot_idx: usize,
    submission: Box<dyn Submission>,
    deadline: Option<Deadline>,
    aborted: bool,
    completed_output: Option<Vec<f32>>,
}

struct GpuWeightBuffers {
    init: Arc<dyn DeviceBuffer>,
    fc1: Arc<dyn DeviceBuffer>,
    fc2: Arc<dyn DeviceBuffer>,
}

fn upload_weight_buffers(
    ctx: &dyn ComputeDevice,
    weights: &PrerouterWeights,
) -> Result<GpuWeightBuffers, GraphError> {
    let upload = |name: &str, data: &[f32]| -> Result<Arc<dyn DeviceBuffer>, GraphError> {
        let bytes = bytemuck::cast_slice(data);
        let buf = ctx
            .alloc(&BufferDesc::storage(bytes.len() as u64))
            .map_err(|e| GraphError::Backend {
                message: format!("failed to alloc {name} buffer: {e}"),
            })?;
        buf.write_bytes(0, bytes).map_err(|e| GraphError::Backend {
            message: format!("failed to upload {name} buffer: {e}"),
        })?;
        Ok(buf)
    };
    Ok(GpuWeightBuffers {
        init: upload("w_init", &weights.w_init)?,
        fc1: upload("w_fc1", &weights.w_fc1)?,
        fc2: upload("w_fc2", &weights.w_fc2)?,
    })
}

fn compile_prerouter_kernel(
    ctx: &dyn ComputeDevice,
    hidden_dim: usize,
) -> Result<Arc<dyn ComputeKernel>, GraphError> {
    let hidden_dim_u32 = u32::try_from(hidden_dim).map_err(|err| GraphError::Backend {
        message: format!("{ERR_PREROUTER_HIDDEN_DIM} (got {hidden_dim}: {err})"),
    })?;
    if hidden_dim_u32 == 0 {
        return Err(GraphError::Backend {
            message: format!("{ERR_PREROUTER_HIDDEN_DIM} (got {hidden_dim})"),
        });
    }
    let expanded = crate::shader::prerouter::Params::builder()
        .scalar(crate::shader::prerouter::Scalar::F32)
        .workgroup_size(PREROUTER_WORKGROUP_SIZE)
        .prerouter_hidden_dim(hidden_dim_u32)
        .build()
        .expand()
        .map_err(|e| GraphError::Backend {
            message: format!("failed to expand prerouter WGSL template: {e}"),
        })?;

    let spec = KernelSpec {
        id: crate::kernels::prerouter::ID_PREROUTER,
        entry_point: PREROUTER_ENTRY,
        source: KernelSource::Wgsl {
            source: &expanded,
            template: None,
        },
    };

    ctx.compile(&spec).map_err(|e| GraphError::Backend {
        message: format!("failed to compile prerouter kernel: {e}"),
    })
}

fn create_slot(
    ctx: &dyn ComputeDevice,
    feat_dim: usize,
    num_experts: usize,
) -> Result<GpuSlot, GraphError> {
    let in_feats_buf = ctx
        .alloc(&BufferDesc::storage((feat_dim * F32_BYTES) as u64))
        .map_err(|e| GraphError::Backend {
            message: format!("failed to suballocate in_feats buffer: {e}"),
        })?;
    let out_logits_buf = ctx
        .alloc(&BufferDesc::storage((num_experts * F32_BYTES) as u64))
        .map_err(|e| GraphError::Backend {
            message: format!("failed to suballocate out_logits buffer: {e}"),
        })?;
    Ok(GpuSlot {
        in_feats_buf,
        out_logits_buf,
        in_use: false,
        retiring_submission: None,
    })
}

fn create_initial_slots(
    ctx: &dyn ComputeDevice,
    feat_dim: usize,
    num_experts: usize,
) -> Result<Vec<GpuSlot>, GraphError> {
    let mut initial_slots = Vec::with_capacity(INITIAL_SLOT_CAPACITY);
    for _ in 0..INITIAL_SLOT_CAPACITY {
        initial_slots.push(create_slot(ctx, feat_dim, num_experts)?);
    }
    Ok(initial_slots)
}

fn reclaim_completed_retiring_slots(slots: &mut [GpuSlot]) -> Result<usize, GraphError> {
    let mut reclaimed = 0usize;
    for slot in slots {
        let ready = match slot.retiring_submission.as_ref() {
            Some(sub) => sub.is_complete().map_err(|e| GraphError::Backend {
                message: format!("retiring slot submission check failed: {e}"),
            })?,
            None => false,
        };
        if ready {
            let finished = slot.retiring_submission.take();
            drop(finished);
            slot.in_use = false;
            reclaimed += 1;
        }
    }
    Ok(reclaimed)
}

/// Shared GPU compute execution core for in-tree prerouter graphs.
pub struct GpuGraphCore {
    ctx: Arc<dyn ComputeDevice>,
    weights: Arc<PrerouterWeights>,
    kernel: Arc<dyn ComputeKernel>,
    w_init_buf: Arc<dyn DeviceBuffer>,
    w_fc1_buf: Arc<dyn DeviceBuffer>,
    w_fc2_buf: Arc<dyn DeviceBuffer>,
    allocator: TicketAllocator,
    slots: Mutex<Vec<GpuSlot>>,
    jobs: Mutex<HashMap<Ticket, InFlightGpuJob>>,
    use_transfer_queue: bool,
}

impl core::fmt::Debug for GpuGraphCore {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "GpuGraphCore {{ feat_dim: {}, hidden_dim: {}, num_experts: {}, slots: {}, retiring_slots: {}, use_transfer_queue: {} }}",
            self.weights.feat_dim,
            self.weights.hidden_dim,
            self.weights.num_experts,
            self.slot_count(),
            self.retiring_slot_count(),
            self.use_transfer_queue
        )
    }
}

enum GpuTakeAction {
    Aborted(Box<dyn Submission>),
    DeadlineExceeded {
        overdue: std::time::Duration,
        submission: Box<dyn Submission>,
    },
    Completed {
        output: Vec<f32>,
        submission: Box<dyn Submission>,
    },
    ReadyOnGpu(Box<dyn Submission>),
    NotReady,
}

impl GpuGraphCore {
    /// Creates a new [`GpuGraphCore`] defaulting to primary compute queue.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::Backend`] on shader compilation or buffer upload failure.
    pub fn new(
        ctx: Arc<dyn ComputeDevice>,
        weights: Arc<PrerouterWeights>,
    ) -> Result<Self, GraphError> {
        Self::with_queue_preference(ctx, weights, false)
    }

    /// Creates a new [`GpuGraphCore`] with explicit queue preference.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::Backend`] on shader compilation or buffer upload failure.
    pub fn with_queue_preference(
        ctx: Arc<dyn ComputeDevice>,
        weights: Arc<PrerouterWeights>,
        use_transfer_queue: bool,
    ) -> Result<Self, GraphError> {
        let weight_buffers = upload_weight_buffers(ctx.as_ref(), &weights)?;
        let kernel = compile_prerouter_kernel(ctx.as_ref(), weights.hidden_dim)?;

        let initial_slots =
            create_initial_slots(ctx.as_ref(), weights.feat_dim, weights.num_experts)?;

        Ok(Self {
            ctx,
            weights,
            kernel,
            w_init_buf: weight_buffers.init,
            w_fc1_buf: weight_buffers.fc1,
            w_fc2_buf: weight_buffers.fc2,
            allocator: TicketAllocator::new(),
            slots: Mutex::new(initial_slots),
            jobs: Mutex::new(HashMap::new()),
            use_transfer_queue,
        })
    }

    fn acquire_slot(&self, slots: &mut Vec<GpuSlot>) -> Result<usize, GraphError> {
        let _reclaimed = reclaim_completed_retiring_slots(slots)?;
        if let Some(idx) = slots
            .iter()
            .position(|s| !s.in_use && s.retiring_submission.is_none())
        {
            Ok(idx)
        } else {
            let slot = create_slot(
                self.ctx.as_ref(),
                self.weights.feat_dim,
                self.weights.num_experts,
            )?;
            slots.push(slot);
            Ok(slots.len() - 1)
        }
    }

    fn release_slot(&self, slot_idx: usize) -> Result<(), GraphError> {
        let mut slots = self
            .slots
            .lock()
            .map_err(|err| GraphError::ExecutionFailed {
                reason: format!("GPU graph slots mutex poisoned: {err}"),
            })?;
        if let Some(slot) = slots.get_mut(slot_idx) {
            slot.retiring_submission = None;
            slot.in_use = false;
        }
        drop(slots);
        Ok(())
    }

    fn park_retiring_slot(
        &self,
        slot_idx: usize,
        submission: Box<dyn Submission>,
    ) -> Result<(), GraphError> {
        let mut slots = self
            .slots
            .lock()
            .map_err(|err| GraphError::ExecutionFailed {
                reason: format!("GPU graph slots mutex poisoned: {err}"),
            })?;
        if let Some(slot) = slots.get_mut(slot_idx) {
            slot.in_use = true;
            slot.retiring_submission = Some(submission);
        }
        drop(slots);
        Ok(())
    }

    /// Retires `slot_idx` once `submission` has finished executing on the GPU (`L180.D`).
    ///
    /// If `submission.is_complete()` is already `true`, releases the slot immediately without
    /// blocking; otherwise parks `submission` on the slot and keeps `in_use = true` so subsequent
    /// [`Self::submit`] calls never overwrite a buffer still referenced by an in-flight GPU pass.
    fn retire_slot_when_complete(
        &self,
        slot_idx: usize,
        submission: Box<dyn Submission>,
    ) -> Result<(), GraphError> {
        match submission.is_complete() {
            Ok(true) => {
                drop(submission);
                self.release_slot(slot_idx)
            }
            Ok(false) => self.park_retiring_slot(slot_idx, submission),
            Err(err) => {
                self.park_retiring_slot(slot_idx, submission)?;
                Err(GraphError::Backend {
                    message: format!("submission retirement check failed: {err}"),
                })
            }
        }
    }

    fn stage_inputs(&self, slot_buf: &dyn DeviceBuffer, inputs: &[f32]) -> Result<(), GraphError> {
        let mut data = vec![0.0f32; self.weights.feat_dim];
        let Some(dst) = data.get_mut(..inputs.len()) else {
            return Err(GraphError::ExecutionFailed {
                reason: format!(
                    "input length {} exceeds feat_dim {}",
                    inputs.len(),
                    data.len()
                ),
            });
        };
        dst.copy_from_slice(inputs);
        let bytes = bytemuck::cast_slice(&data);
        slot_buf
            .write_bytes(0, bytes)
            .map_err(|e| GraphError::Backend {
                message: format!("failed to upload input buffer: {e}"),
            })
    }

    fn read_and_release_slot(&self, slot_idx: usize) -> Result<Vec<f32>, GraphError> {
        let mut out = vec![0.0f32; self.weights.num_experts];
        let mut slots = self
            .slots
            .lock()
            .map_err(|err| GraphError::ExecutionFailed {
                reason: format!("GPU graph slots mutex poisoned: {err}"),
            })?;
        let slot = slots
            .get_mut(slot_idx)
            .ok_or_else(|| GraphError::ExecutionFailed {
                reason: "invalid slot index".to_owned(),
            })?;
        let out_bytes = bytemuck::cast_slice_mut(&mut out);
        slot.out_logits_buf
            .read_bytes(0, out_bytes)
            .map_err(|e| GraphError::Backend {
                message: format!("failed to read fallback logits: {e}"),
            })?;
        slot.in_use = false;
        drop(slots);
        Ok(out)
    }

    fn record_slot_dispatch(
        &self,
        slot: &GpuSlot,
        _ticket: Ticket,
    ) -> Result<Box<dyn Submission>, GraphError> {
        let feat_dim =
            u32::try_from(self.weights.feat_dim).map_err(|e| GraphError::ExecutionFailed {
                reason: format!("feat_dim overflows u32: {e}"),
            })?;
        let hidden_dim =
            u32::try_from(self.weights.hidden_dim).map_err(|e| GraphError::ExecutionFailed {
                reason: format!("hidden_dim overflows u32: {e}"),
            })?;
        let num_experts =
            u32::try_from(self.weights.num_experts).map_err(|e| GraphError::ExecutionFailed {
                reason: format!("num_experts overflows u32: {e}"),
            })?;
        let params = PrerouterParams {
            feat_dim,
            hidden_dim,
            num_experts,
            topk: 0,
        };

        let mut cmd = if self.use_transfer_queue {
            self.ctx
                .transfer_recorder()
                .map_err(|e| GraphError::Backend {
                    message: format!("failed to create transfer command recorder: {e}"),
                })?
        } else {
            self.ctx.recorder().map_err(|e| GraphError::Backend {
                message: format!("failed to create command recorder: {e}"),
            })?
        };

        cmd.dispatch(
            self.kernel.as_ref(),
            Dispatch::linear(1),
            &[
                BufferRef::entire(slot.in_feats_buf.as_ref()),
                BufferRef::entire(self.w_init_buf.as_ref()),
                BufferRef::entire(self.w_fc1_buf.as_ref()),
                BufferRef::entire(self.w_fc2_buf.as_ref()),
                BufferRef::entire(slot.out_logits_buf.as_ref()),
            ],
            bytemuck::bytes_of(&params),
        )
        .map_err(|e| GraphError::Backend {
            message: format!("failed to record dispatch: {e}"),
        })?;

        let submission = cmd.submit().map_err(|e| GraphError::Backend {
            message: format!("failed to submit GPU command list: {e}"),
        })?;

        Ok(submission)
    }

    fn dispatch_to_slot(
        &self,
        inputs: &[f32],
        ticket: Ticket,
    ) -> Result<(usize, Box<dyn Submission>), GraphError> {
        let mut slots = self
            .slots
            .lock()
            .map_err(|err| GraphError::ExecutionFailed {
                reason: format!("GPU graph slots mutex poisoned: {err}"),
            })?;
        let slot_idx = self.acquire_slot(&mut slots)?;
        let slot = slots
            .get_mut(slot_idx)
            .ok_or_else(|| GraphError::ExecutionFailed {
                reason: "invalid slot index".to_owned(),
            })?;
        slot.in_use = true;
        self.stage_inputs(slot.in_feats_buf.as_ref(), inputs)?;
        let submission = self.record_slot_dispatch(slot, ticket)?;
        drop(slots);
        Ok((slot_idx, submission))
    }

    /// Submits inputs for asynchronous execution.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::InvalidInputShape`] if input dimensions mismatch,
    /// [`GraphError::DeadlineExceeded`] if the deadline passed,
    /// or other [`GraphError`] on dispatch failure.
    pub fn submit(&self, inputs: &[f32], deadline: Option<Deadline>) -> Result<Ticket, GraphError> {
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

        let (slot_idx, submission) = self.dispatch_to_slot(inputs, ticket)?;

        self.jobs
            .lock()
            .map_err(|e| GraphError::Backend {
                message: format!("jobs lock poisoned: {e}"),
            })?
            .insert(
                ticket,
                InFlightGpuJob {
                    slot_idx,
                    submission,
                    deadline,
                    aborted: false,
                    completed_output: None,
                },
            );

        Ok(ticket)
    }

    /// Polls for completion without blocking.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::TicketNotFound`] if unknown,
    /// [`GraphError::Aborted`] if cancelled,
    /// or [`GraphError::DeadlineExceeded`] if overdue.
    pub fn try_take(&self, ticket: Ticket) -> Result<Option<Vec<f32>>, GraphError> {
        let (action, slot_idx) = {
            let mut jobs = self.jobs.lock().map_err(|e| GraphError::Backend {
                message: format!("jobs lock poisoned: {e}"),
            })?;

            let Some(job) = jobs.get_mut(&ticket) else {
                return Err(GraphError::TicketNotFound(ticket));
            };

            let slot_idx = job.slot_idx;
            let action = if job.aborted {
                let Some(removed) = jobs.remove(&ticket) else {
                    return Err(GraphError::TicketNotFound(ticket));
                };
                drop(jobs);
                GpuTakeAction::Aborted(removed.submission)
            } else if let Some(dl) = job.deadline
                && let DeadlineStatus::Expired { overdue } = dl.status()
                && job.completed_output.is_none()
            {
                let Some(removed) = jobs.remove(&ticket) else {
                    return Err(GraphError::TicketNotFound(ticket));
                };
                drop(jobs);
                GpuTakeAction::DeadlineExceeded {
                    overdue,
                    submission: removed.submission,
                }
            } else if let Some(output) = job.completed_output.take() {
                let Some(removed) = jobs.remove(&ticket) else {
                    return Err(GraphError::TicketNotFound(ticket));
                };
                drop(jobs);
                GpuTakeAction::Completed {
                    output,
                    submission: removed.submission,
                }
            } else if job
                .submission
                .is_complete()
                .map_err(|e| GraphError::Backend {
                    message: format!("submission check failed: {e}"),
                })?
            {
                let Some(removed) = jobs.remove(&ticket) else {
                    return Err(GraphError::TicketNotFound(ticket));
                };
                drop(jobs);
                GpuTakeAction::ReadyOnGpu(removed.submission)
            } else {
                drop(jobs);
                GpuTakeAction::NotReady
            };
            (action, slot_idx)
        };

        match action {
            GpuTakeAction::Aborted(submission) => {
                self.retire_slot_when_complete(slot_idx, submission)?;
                Err(GraphError::Aborted(ticket))
            }
            GpuTakeAction::DeadlineExceeded {
                overdue,
                submission,
            } => {
                self.retire_slot_when_complete(slot_idx, submission)?;
                Err(GraphError::DeadlineExceeded { ticket, overdue })
            }
            GpuTakeAction::Completed { output, submission } => {
                self.retire_slot_when_complete(slot_idx, submission)?;
                Ok(Some(output))
            }
            GpuTakeAction::ReadyOnGpu(submission) => {
                drop(submission);
                let output = self.read_and_release_slot(slot_idx)?;
                Ok(Some(output))
            }
            GpuTakeAction::NotReady => Ok(None),
        }
    }

    /// Checks if the ticket is ready without blocking.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::TicketNotFound`] if unknown.
    pub fn is_ready(&self, ticket: Ticket) -> Result<bool, GraphError> {
        let mut jobs = self.jobs.lock().map_err(|e| GraphError::Backend {
            message: format!("jobs lock poisoned: {e}"),
        })?;
        let Some(job) = jobs.get_mut(&ticket) else {
            return Err(GraphError::TicketNotFound(ticket));
        };

        if job.aborted {
            return Err(GraphError::Aborted(ticket));
        }
        if let Some(dl) = job.deadline
            && let DeadlineStatus::Expired { overdue } = dl.status()
            && job.completed_output.is_none()
        {
            return Err(GraphError::DeadlineExceeded { ticket, overdue });
        }

        let has_completed = job.completed_output.is_some();
        if has_completed {
            return Ok(true);
        }
        let complete = job
            .submission
            .is_complete()
            .map_err(|e| GraphError::Backend {
                message: format!("submission check failed: {e}"),
            })?;
        drop(jobs);
        Ok(complete)
    }

    /// Aborts an in-flight ticket, deferring slot buffer reuse until GPU execution retires (`L180.D`).
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::TicketNotFound`] if unknown.
    pub fn abort(&self, ticket: Ticket) -> Result<(), GraphError> {
        let removed = self
            .jobs
            .lock()
            .map_err(|e| GraphError::Backend {
                message: format!("jobs lock poisoned: {e}"),
            })?
            .remove(&ticket)
            .ok_or(GraphError::TicketNotFound(ticket))?;
        self.retire_slot_when_complete(removed.slot_idx, removed.submission)
    }

    /// Polls all retiring slots without blocking and returns the number reclaimed into the free pool (`L180.D`).
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] if the slot mutex is poisoned or a backend completion query fails.
    pub fn poll_retiring_slots(&self) -> Result<usize, GraphError> {
        let mut slots = self
            .slots
            .lock()
            .map_err(|err| GraphError::ExecutionFailed {
                reason: format!("GPU graph slots mutex poisoned: {err}"),
            })?;
        reclaim_completed_retiring_slots(&mut slots)
    }

    /// Returns the total number of allocated input/output buffer slots (`L180.D`).
    #[must_use]
    pub fn slot_count(&self) -> usize {
        self.slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns the number of aborted/expired slots still awaiting GPU completion before reuse (`L180.D`).
    #[must_use]
    pub fn retiring_slot_count(&self) -> usize {
        self.slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .filter(|s| s.retiring_submission.is_some())
            .count()
    }

    /// Returns a reference to the prerouter weights.
    #[must_use]
    pub fn weights(&self) -> &PrerouterWeights {
        &self.weights
    }

    /// Returns a reference to the compute device.
    #[must_use]
    pub const fn context(&self) -> &Arc<dyn ComputeDevice> {
        &self.ctx
    }
}

impl Drop for GpuGraphCore {
    fn drop(&mut self) {
        let mut submissions = Vec::new();
        {
            let mut jobs = self
                .jobs
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for (_ticket, job) in jobs.drain() {
                submissions.push(job.submission);
            }
        }
        {
            let mut slots = self
                .slots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for slot in slots.iter_mut() {
                if let Some(sub) = slot.retiring_submission.take() {
                    submissions.push(sub);
                }
                slot.in_use = false;
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        if !self.ctx.is_lost() {
            for sub in &mut submissions {
                match sub.is_complete() {
                    Ok(true) => {}
                    Ok(false) => {
                        if let Err(err) = sub.wait() {
                            tracing::warn!(
                                error = %err,
                                "GpuGraphCore teardown wait on pending GPU submission failed"
                            );
                        }
                    }
                    Err(err) => {
                        tracing::warn!(
                            error = %err,
                            "GpuGraphCore teardown completion query failed"
                        );
                    }
                }
            }
        }
        drop(submissions);
    }
}
