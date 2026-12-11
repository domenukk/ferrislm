//! A reusable record / submit / wait cycle over a [`ComputeDevice`].
//!
//! [`CommandRecorder::submit`] consumes its recorder, because that is what WebGPU's
//! `CommandEncoder` does. Model code, however, wants a long-lived object it can record into,
//! submit, wait on, and record into again, once per token. [`CommandStream`] provides that:
//! it owns the device, acquires a fresh recorder whenever one is needed, and tracks where it is
//! in the cycle with a sealed `StreamState`.

#![forbid(unsafe_code)]

use core::any::Any;
use std::sync::Arc;

use crate::{
    buffer::{Binding, BufferDesc, BufferRef, DeviceBuffer},
    device::ComputeDevice,
    dispatch::Dispatch,
    error::DeviceError,
    kernel::ComputeKernel,
    layout::ShaderType,
    recorder::{
        CommandRecorder, INDIRECT_DISPATCH_ALIGNMENT, INDIRECT_DISPATCH_ARGS_BYTES, Stage,
        Submission,
    },
    typed::{TypedBuffer, byte_len as checked_byte_len},
};

/// The largest number of bindings a single dispatch may carry.
pub const MAX_BINDINGS_PER_DISPATCH: usize = 16;

const MIN_TRANSIENT_STORAGE_BYTES: u64 = 4;

const ERR_NO_BINDINGS: &str = "a dispatch must bind at least one buffer";
const ERR_NOT_RECORDING: &str = "command stream is not recording; call begin() first";
const ERR_ALREADY_RECORDING: &str = "command stream is already recording";
const ERR_IN_FLIGHT: &str = "command stream has work in flight; call wait() first";
const ERR_NOTHING_SUBMITTED: &str = "command stream has no submission to read timestamps from";

pub mod hazard_tracker;
pub use hazard_tracker::*;

mod verify;
pub use verify::{BarrierVerificationReport, verify_against_full_barrier_schedule};

/// Where a [`CommandStream`] is in its record / submit / wait cycle.
#[derive(Debug)]
enum StreamState {
    Idle,
    Recording(Box<dyn CommandRecorder>),
    Submitted(Box<dyn Submission>),
    Completed(Box<dyn Submission>),
}

/// A reusable command buffer over any [`ComputeDevice`].
#[derive(Debug)]
pub struct CommandStream {
    device: Arc<dyn ComputeDevice>,
    // Declared before `transient_scratch` / `retained_buffers` so dropping an in-flight stream
    // waits on the backend submission fence before releasing any transient buffer memory.
    state: StreamState,
    transient_scratch: Option<Arc<dyn DeviceBuffer>>,
    retained_buffers: Vec<Arc<dyn DeviceBuffer>>,
    dispatch_histogram: std::collections::BTreeMap<&'static str, usize>,
    workgroup_histogram: std::collections::BTreeMap<&'static str, usize>,
    histogram_enabled: bool,
    barrier_schedule_mode: BarrierScheduleMode,
    hazard_tracker: HazardTracker,
    hazards_scratch: Vec<DetectedHazard>,
}

impl CommandStream {
    /// Creates an idle stream bound to `device` with [`BarrierScheduleMode::HazardTracked`].
    #[must_use]
    pub const fn new(device: Arc<dyn ComputeDevice>) -> Self {
        Self::with_barrier_schedule_mode(device, BarrierScheduleMode::HazardTracked)
    }

    /// Creates an idle stream bound to `device` with an explicit [`BarrierScheduleMode`] (`L142.A.3`).
    #[must_use]
    pub const fn with_barrier_schedule_mode(
        device: Arc<dyn ComputeDevice>,
        barrier_schedule_mode: BarrierScheduleMode,
    ) -> Self {
        Self {
            device,
            state: StreamState::Idle,
            transient_scratch: None,
            retained_buffers: Vec::new(),
            dispatch_histogram: std::collections::BTreeMap::new(),
            workgroup_histogram: std::collections::BTreeMap::new(),
            histogram_enabled: true,
            barrier_schedule_mode,
            hazard_tracker: HazardTracker::new(),
            hazards_scratch: Vec::new(),
        }
    }

    /// Creates a stream that is already recording, ready to accept commands.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if the device cannot supply a recorder.
    pub fn recording(device: Arc<dyn ComputeDevice>) -> Result<Self, DeviceError> {
        let mut stream = Self::new(device);
        stream.begin()?;
        Ok(stream)
    }

    /// Creates a stream that is already recording under `barrier_schedule_mode` (`L142.A.3`).
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if the device cannot supply a recorder.
    pub fn recording_with_mode(
        device: Arc<dyn ComputeDevice>,
        barrier_schedule_mode: BarrierScheduleMode,
    ) -> Result<Self, DeviceError> {
        let mut stream = Self::with_barrier_schedule_mode(device, barrier_schedule_mode);
        stream.set_access_trace_enabled(true);
        stream.begin()?;
        Ok(stream)
    }

    /// Enables or disables detailed per-dispatch read/write [`BufferRange`] slice logging (`L174.B.2`).
    pub fn set_access_trace_enabled(&mut self, enabled: bool) {
        self.hazard_tracker.set_access_trace_enabled(enabled);
    }

    /// Returns `true` if detailed per-dispatch read/write [`BufferRange`] slice logging is enabled (`L174.B.2`).
    #[must_use]
    pub const fn is_access_trace_enabled(&self) -> bool {
        self.hazard_tracker.is_access_trace_enabled()
    }

    /// The device this stream records for.
    #[must_use]
    pub fn device(&self) -> &Arc<dyn ComputeDevice> {
        &self.device
    }

    /// Whether the stream is currently accepting commands.
    #[must_use]
    pub const fn is_recording(&self) -> bool {
        matches!(self.state, StreamState::Recording(_))
    }

    /// Whether the stream has a submission currently in flight awaiting [`Self::wait`].
    #[must_use]
    pub const fn is_submitted(&self) -> bool {
        matches!(self.state, StreamState::Submitted(_))
    }

    /// Returns the active [`BarrierScheduleMode`] (`L142.A.3`).
    #[must_use]
    pub const fn barrier_schedule_mode(&self) -> BarrierScheduleMode {
        self.barrier_schedule_mode
    }

    /// Sets the active [`BarrierScheduleMode`] (`L142.A.3`).
    pub const fn set_barrier_schedule_mode(&mut self, mode: BarrierScheduleMode) {
        self.barrier_schedule_mode = mode;
    }

    /// Returns the stream's [`HazardTracker`] (`L142.A.3`).
    #[must_use]
    pub const fn hazard_tracker(&self) -> &HazardTracker {
        &self.hazard_tracker
    }

    /// Returns the per-dispatch read/write buffer access log for the current/last recording (`L142.A.3`).
    #[must_use]
    pub fn dispatch_access_log(&self) -> &[DispatchAccessRecord] {
        self.hazard_tracker.dispatch_log()
    }

    /// Returns the trace of emitted compute barriers for the current/last recording (`L142.A.3`).
    #[must_use]
    pub fn barrier_trace(&self) -> &[BarrierTraceEntry] {
        self.hazard_tracker.barrier_log()
    }

    /// Returns the number of compute barriers emitted in the current/last recording (`L142.A.3`).
    #[must_use]
    pub const fn emitted_barrier_count(&self) -> usize {
        self.hazard_tracker.emitted_barriers()
    }

    /// Returns the number of inter-dispatch barriers elided in the current/last recording (`L142.A.3`).
    #[must_use]
    pub const fn elided_barrier_count(&self) -> usize {
        self.hazard_tracker.elided_barriers()
    }

    /// Returns the number of manual `barrier_compute` calls coalesced by hazard tracking (`L142.A.3`).
    #[must_use]
    pub const fn coalesced_manual_barrier_count(&self) -> usize {
        self.hazard_tracker.coalesced_manual_barriers()
    }

    /// Returns the number of times a kernel with `kernel_id` was dispatched in the current/last recording (`L110.A.2`).
    #[must_use]
    pub fn dispatch_count_for(&self, kernel_id: &str) -> usize {
        match self.dispatch_histogram.get(kernel_id) {
            Some(&count) => count,
            None => 0,
        }
    }

    /// Returns the total number of workgroups (`grid.x * grid.y * grid.z`) launched for `kernel_id` (`L110.B.2`).
    #[must_use]
    pub fn workgroups_launched_for(&self, kernel_id: &str) -> usize {
        match self.workgroup_histogram.get(kernel_id) {
            Some(&count) => count,
            None => 0,
        }
    }

    /// Returns the histogram of per-kernel dispatch counts in the current/last recording (`L110.A.2`).
    #[must_use]
    pub const fn shader_histogram(&self) -> &std::collections::BTreeMap<&'static str, usize> {
        &self.dispatch_histogram
    }

    /// Controls whether per-kernel dispatch/workgroup `BTreeMap` histograms are updated on each
    /// dispatch (defaults to `true`). Disable in latency-critical loops that never query
    /// [`Self::dispatch_count_for`], [`Self::workgroups_launched_for`], or [`Self::shader_histogram`].
    pub const fn set_histogram_enabled(&mut self, enabled: bool) {
        self.histogram_enabled = enabled;
    }

    /// Returns whether per-kernel dispatch/workgroup histogram tracking is currently active.
    #[must_use]
    pub const fn is_histogram_enabled(&self) -> bool {
        self.histogram_enabled
    }

    fn clear_recording_telemetry(&mut self) {
        for count in self.dispatch_histogram.values_mut() {
            *count = 0;
        }
        for count in self.workgroup_histogram.values_mut() {
            *count = 0;
        }
        self.hazard_tracker.reset();
        self.hazards_scratch.clear();
    }

    fn release_transient_buffers(&mut self) {
        self.transient_scratch = None;
        self.retained_buffers.clear();
    }

    /// Acquires a stream-scoped storage buffer holding `len` elements of `T`, kept alive by this
    /// [`CommandStream`] until the active submission completes on the device.
    ///
    /// Reuses this stream's current recording scratch when large enough, moves any superseded
    /// smaller allocation into the submission-retained list until [`Self::wait`] succeeds, and
    /// releases all transient buffers once waited, reset, or dropped — preventing both concurrent
    /// cross-session scratch aliasing and post-completion VRAM or device retention.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError`] if the stream is not recording, the element byte length overflows,
    /// or buffer allocation fails.
    pub fn acquire_transient_storage<T: ShaderType + Send + Sync + 'static>(
        &mut self,
        len: usize,
    ) -> Result<TypedBuffer<T>, DeviceError> {
        if !self.is_recording() {
            return Err(DeviceError::Backend {
                message: ERR_NOT_RECORDING.to_owned(),
            });
        }
        let needed_bytes = checked_byte_len::<T>(len)?;
        if let Some(ref existing) = self.transient_scratch
            && existing.size_bytes() >= needed_bytes
        {
            return TypedBuffer::from_raw_storage(Arc::clone(existing), len);
        }
        let alloc_bytes = needed_bytes.max(MIN_TRANSIENT_STORAGE_BYTES);
        let fresh = self.device.alloc(&BufferDesc::storage(alloc_bytes))?;
        if let Some(prev) = self.transient_scratch.replace(Arc::clone(&fresh)) {
            self.retained_buffers.push(prev);
        }
        TypedBuffer::from_raw_storage(fresh, len)
    }

    /// Returns the number of transient recording buffers currently retained by this stream.
    #[must_use]
    pub fn retained_transient_buffer_count(&self) -> usize {
        self.retained_buffers
            .len()
            .saturating_add(usize::from(self.transient_scratch.is_some()))
    }

    /// Opens a fresh recorder.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if the stream is already recording or has work in flight,
    /// or if the device cannot supply a recorder.
    pub fn begin(&mut self) -> Result<(), DeviceError> {
        match &self.state {
            StreamState::Recording(_) => {
                return Err(DeviceError::Backend {
                    message: ERR_ALREADY_RECORDING.to_owned(),
                });
            }
            StreamState::Submitted(_) => {
                return Err(DeviceError::Backend {
                    message: ERR_IN_FLIGHT.to_owned(),
                });
            }
            StreamState::Completed(_) | StreamState::Idle => {}
        }
        self.release_transient_buffers();
        if let StreamState::Completed(submission) =
            std::mem::replace(&mut self.state, StreamState::Idle)
            && let Some(recorder) = submission.recycle()?
        {
            self.clear_recording_telemetry();
            self.state = StreamState::Recording(recorder);
            return Ok(());
        }
        self.clear_recording_telemetry();
        self.state = StreamState::Recording(self.device.recorder()?);
        Ok(())
    }

    /// Discards any recorded-but-unsubmitted work and reopens a fresh recorder.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if waiting fails or the device cannot supply a recorder.
    pub fn reset(&mut self) -> Result<(), DeviceError> {
        self.wait()?;
        self.release_transient_buffers();
        self.clear_recording_telemetry();
        match std::mem::replace(&mut self.state, StreamState::Idle) {
            StreamState::Recording(mut recorder) => {
                if recorder.reset_in_place()? {
                    self.state = StreamState::Recording(recorder);
                    return Ok(());
                }
            }
            StreamState::Completed(submission) => {
                if let Some(recorder) = submission.recycle()? {
                    self.state = StreamState::Recording(recorder);
                    return Ok(());
                }
            }
            StreamState::Idle | StreamState::Submitted(_) => {}
        }
        self.begin()
    }

    /// Records a kernel dispatch with the given bindings and strongly-typed push constants `P`.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::BindingCountExceeded`] if too many buffers are bound or [`DeviceError::Backend`] if not recording.
    pub fn dispatch_pushed<P: ShaderType>(
        &mut self,
        kernel: &dyn ComputeKernel,
        grid: Dispatch,
        bindings: &[&dyn Binding],
        push_constants: &P,
    ) -> Result<(), DeviceError> {
        self.dispatch_with(kernel, grid, bindings, bytemuck::bytes_of(push_constants))
    }

    /// Records a kernel dispatch with the given bindings and push constants.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::BindingCountExceeded`] if too many buffers are bound or [`DeviceError::Backend`] if not recording.
    pub fn dispatch_with(
        &mut self,
        kernel: &dyn ComputeKernel,
        grid: Dispatch,
        bindings: &[&dyn Binding],
        push_constants: &[u8],
    ) -> Result<(), DeviceError> {
        let count = bindings.len();
        if count == 0 {
            return Err(DeviceError::Backend {
                message: ERR_NO_BINDINGS.to_owned(),
            });
        }
        if count > MAX_BINDINGS_PER_DISPATCH {
            return Err(DeviceError::BindingCountExceeded {
                actual: count,
                max: MAX_BINDINGS_PER_DISPATCH,
            });
        }
        let kernel_bindings = kernel.bindings();
        let mut accesses = [BufferAccess::Read; MAX_BINDINGS_PER_DISPATCH];
        for (i, (&binding, acc)) in bindings.iter().zip(accesses.iter_mut()).enumerate() {
            let is_write = kernel_bindings.get(i).map_or_else(
                || binding.binding_type().is_write_default(),
                |info| info.is_write,
            );
            if is_write {
                *acc = BufferAccess::Write;
            }
        }
        let active_accesses = accesses.get(..count).ok_or_else(|| DeviceError::Backend {
            message: "invalid accesses slice".to_owned(),
        })?;
        self.dispatch_with_accesses(kernel, grid, bindings, active_accesses, push_constants)
    }

    /// Records a kernel dispatch with explicit per-binding [`BufferAccess`] directions (`L142.A.3`).
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::BindingCountExceeded`] if counts are invalid or [`DeviceError::Backend`] if not recording.
    pub fn dispatch_with_accesses(
        &mut self,
        kernel: &dyn ComputeKernel,
        grid: Dispatch,
        bindings: &[&dyn Binding],
        accesses: &[BufferAccess],
        push_constants: &[u8],
    ) -> Result<(), DeviceError> {
        let Some(&first) = bindings.first() else {
            return Err(DeviceError::Backend {
                message: ERR_NO_BINDINGS.to_owned(),
            });
        };
        let count = bindings.len();
        if count > MAX_BINDINGS_PER_DISPATCH {
            return Err(DeviceError::BindingCountExceeded {
                actual: count,
                max: MAX_BINDINGS_PER_DISPATCH,
            });
        }
        if accesses.len() != count {
            return Err(DeviceError::BindingCountExceeded {
                actual: accesses.len(),
                max: count,
            });
        }
        let first_ref = buffer_ref_of(first);
        let first_access = BufferRangeAccess::new(
            BufferRange::from_binding(first),
            accesses.first().copied().unwrap_or(BufferAccess::Read),
        );
        let mut refs: [BufferRef<'_>; MAX_BINDINGS_PER_DISPATCH] =
            [first_ref; MAX_BINDINGS_PER_DISPATCH];
        let mut range_accesses: [BufferRangeAccess; MAX_BINDINGS_PER_DISPATCH] =
            [first_access; MAX_BINDINGS_PER_DISPATCH];
        for (i, &binding) in bindings.iter().enumerate().skip(1) {
            if let Some(r) = refs.get_mut(i) {
                *r = buffer_ref_of(binding);
            }
            let access = accesses.get(i).copied().unwrap_or(BufferAccess::Read);
            if let Some(ra) = range_accesses.get_mut(i) {
                *ra = BufferRangeAccess::new(BufferRange::from_binding(binding), access);
            }
        }
        let bound = refs.get(..count).ok_or_else(|| DeviceError::Backend {
            message: "invalid bound refs slice".to_owned(),
        })?;
        let bound_accesses = range_accesses
            .get(..count)
            .ok_or_else(|| DeviceError::Backend {
                message: "invalid bound accesses slice".to_owned(),
            })?;

        let had_unbarriered_compute_consumer = self
            .hazard_tracker
            .has_unbarriered_for_consumer(Stage::Compute);
        self.hazards_scratch.clear();
        let mut transfer_hazard_len = 0usize;
        if had_unbarriered_compute_consumer {
            self.hazard_tracker.detect_stage_pair_hazards_into(
                Stage::Transfer,
                Stage::Compute,
                bound_accesses,
                &mut self.hazards_scratch,
            );
            transfer_hazard_len = self.hazards_scratch.len();
            self.hazard_tracker.detect_stage_pair_hazards_into(
                Stage::Compute,
                Stage::Compute,
                bound_accesses,
                &mut self.hazards_scratch,
            );
        }
        let detected_hazard = self.hazards_scratch.first().copied();
        let (emit_transfer_to_compute, emit_compute_to_compute) = match self.barrier_schedule_mode {
            BarrierScheduleMode::HazardTracked => (
                transfer_hazard_len > 0,
                self.hazards_scratch.len() > transfer_hazard_len,
            ),
            BarrierScheduleMode::FullBarrier | BarrierScheduleMode::ForceWholeBufferOnDisjoint => (
                self.hazard_tracker
                    .has_unbarriered_stage_pair(Stage::Transfer, Stage::Compute),
                self.hazard_tracker
                    .has_unbarriered_stage_pair(Stage::Compute, Stage::Compute),
            ),
        };
        let should_emit_barrier = emit_transfer_to_compute || emit_compute_to_compute;

        let mode = self.barrier_schedule_mode;
        let recorder = Self::recorder_from_state_mut(&mut self.state)?;
        if emit_transfer_to_compute {
            recorder.barrier(Stage::Transfer, Stage::Compute)?;
        }
        if emit_compute_to_compute {
            let compute_hazards = match self.hazards_scratch.get(transfer_hazard_len..) {
                Some(slice) => slice,
                None => &[],
            };
            Self::emit_compute_barrier(recorder, mode, compute_hazards)?;
        }
        recorder.dispatch(kernel, grid, bound, push_constants)?;

        if emit_transfer_to_compute {
            self.hazard_tracker
                .clear_stage_pair(Stage::Transfer, Stage::Compute);
        }
        if emit_compute_to_compute {
            self.hazard_tracker
                .clear_stage_pair(Stage::Compute, Stage::Compute);
        }
        if should_emit_barrier {
            self.hazard_tracker
                .record_barrier_telemetry(&self.hazards_scratch, detected_hazard);
        } else if had_unbarriered_compute_consumer {
            self.hazard_tracker.record_elided_barrier();
        }
        self.hazard_tracker.record_dispatch_accesses(
            kernel.id(),
            bound_accesses,
            should_emit_barrier,
            detected_hazard,
        );
        self.record_kernel_histogram(kernel.id().as_str(), grid);
        Ok(())
    }

    fn record_kernel_histogram(&mut self, kernel_name: &'static str, grid: Dispatch) {
        if !self.histogram_enabled {
            return;
        }
        if let Some(slot) = self.dispatch_histogram.get_mut(kernel_name) {
            *slot = slot.saturating_add(1);
        } else {
            self.dispatch_histogram.insert(kernel_name, 1);
        }
        let wg_count = (grid.x as usize)
            .saturating_mul(grid.y as usize)
            .saturating_mul(grid.z as usize);
        if let Some(wg_slot) = self.workgroup_histogram.get_mut(kernel_name) {
            *wg_slot = wg_slot.saturating_add(wg_count);
        } else {
            self.workgroup_histogram.insert(kernel_name, wg_count);
        }
    }

    /// Records a kernel dispatch with no push constants.
    ///
    /// # Errors
    ///
    /// As [`Self::dispatch_with`].
    pub fn dispatch(
        &mut self,
        kernel: &dyn ComputeKernel,
        grid: Dispatch,
        bindings: &[&dyn Binding],
    ) -> Result<(), DeviceError> {
        self.dispatch_with(kernel, grid, bindings, &[])
    }

    /// Records an indirect kernel dispatch with strongly-typed push constants `P`, reading 3 `u32`
    /// workgroup counts `[x, y, z]` (`12` bytes, `4`-byte aligned) from `indirect_buffer` at
    /// `indirect_offset_bytes` without host readback (`L192.A`).
    ///
    /// # Errors
    ///
    /// As [`Self::dispatch_indirect_with`].
    pub fn dispatch_indirect_pushed<P: ShaderType>(
        &mut self,
        kernel: &dyn ComputeKernel,
        bindings: &[&dyn Binding],
        push_constants: &P,
        indirect_buffer: &dyn Binding,
        indirect_offset_bytes: u64,
    ) -> Result<(), DeviceError> {
        self.dispatch_indirect_with(
            kernel,
            bindings,
            bytemuck::bytes_of(push_constants),
            indirect_buffer,
            indirect_offset_bytes,
        )
    }

    /// Records an indirect kernel dispatch with no push constants (`L192.A`).
    ///
    /// # Errors
    ///
    /// As [`Self::dispatch_indirect_with`].
    pub fn dispatch_indirect(
        &mut self,
        kernel: &dyn ComputeKernel,
        bindings: &[&dyn Binding],
        indirect_buffer: &dyn Binding,
        indirect_offset_bytes: u64,
    ) -> Result<(), DeviceError> {
        self.dispatch_indirect_with(
            kernel,
            bindings,
            &[],
            indirect_buffer,
            indirect_offset_bytes,
        )
    }

    /// Records an indirect kernel dispatch with hazard tracking across both `bindings` and the
    /// 12-byte `[workgroup_count_x, workgroup_count_y, workgroup_count_z]` slice of
    /// `indirect_buffer` at `indirect_offset_bytes` (`L192.A`).
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::BindingCountExceeded`] if too many buffers are bound,
    /// [`DeviceError::UnalignedOffset`] if the resolved indirect byte offset is not 4-byte aligned,
    /// [`DeviceError::OutOfBounds`] if the 12-byte indirect slice leaves `indirect_buffer`,
    /// [`DeviceError::UnsupportedFeature`] if the backend lacks indirect dispatch, or
    /// [`DeviceError::Backend`] if not recording.
    pub fn dispatch_indirect_with(
        &mut self,
        kernel: &dyn ComputeKernel,
        bindings: &[&dyn Binding],
        push_constants: &[u8],
        indirect_buffer: &dyn Binding,
        indirect_offset_bytes: u64,
    ) -> Result<(), DeviceError> {
        const MAX_TRACKED_ACCESSES: usize = MAX_BINDINGS_PER_DISPATCH + 1;
        let Some(&first) = bindings.first() else {
            return Err(DeviceError::Backend {
                message: ERR_NO_BINDINGS.to_owned(),
            });
        };
        let count = bindings.len();
        if count > MAX_BINDINGS_PER_DISPATCH {
            return Err(DeviceError::BindingCountExceeded {
                actual: count,
                max: MAX_BINDINGS_PER_DISPATCH,
            });
        }
        let indirect_ref = sub_range(
            indirect_buffer,
            indirect_offset_bytes,
            INDIRECT_DISPATCH_ARGS_BYTES,
        )?;
        if !indirect_ref
            .offset_bytes
            .is_multiple_of(INDIRECT_DISPATCH_ALIGNMENT)
        {
            return Err(DeviceError::UnalignedOffset {
                offset: indirect_ref.offset_bytes,
                required_alignment: INDIRECT_DISPATCH_ALIGNMENT,
            });
        }

        let kernel_bindings = kernel.bindings();
        let indirect_access = BufferRangeAccess::read(BufferRange::from_buffer_ref(&indirect_ref));
        let mut refs: [BufferRef<'_>; MAX_BINDINGS_PER_DISPATCH] =
            [buffer_ref_of(first); MAX_BINDINGS_PER_DISPATCH];
        let mut range_accesses: [BufferRangeAccess; MAX_TRACKED_ACCESSES] =
            [indirect_access; MAX_TRACKED_ACCESSES];
        for (i, &binding) in bindings.iter().enumerate() {
            if let Some(r) = refs.get_mut(i) {
                *r = buffer_ref_of(binding);
            }
            let is_write = kernel_bindings.get(i).map_or_else(
                || binding.binding_type().is_write_default(),
                |info| info.is_write,
            );
            let access = if is_write {
                BufferAccess::Write
            } else {
                BufferAccess::Read
            };
            if let Some(ra) = range_accesses.get_mut(i) {
                *ra = BufferRangeAccess::new(BufferRange::from_binding(binding), access);
            }
        }
        let access_count = count + 1;
        let bound = refs.get(..count).ok_or_else(|| DeviceError::Backend {
            message: "invalid indirect bound refs slice".to_owned(),
        })?;
        let tracked_accesses =
            range_accesses
                .get(..access_count)
                .ok_or_else(|| DeviceError::Backend {
                    message: "invalid indirect tracked accesses slice".to_owned(),
                })?;

        let had_unbarriered_compute_consumer = self
            .hazard_tracker
            .has_unbarriered_for_consumer(Stage::Compute);
        self.hazards_scratch.clear();
        let mut transfer_hazard_len = 0usize;
        if had_unbarriered_compute_consumer {
            self.hazard_tracker.detect_stage_pair_hazards_into(
                Stage::Transfer,
                Stage::Compute,
                tracked_accesses,
                &mut self.hazards_scratch,
            );
            transfer_hazard_len = self.hazards_scratch.len();
            self.hazard_tracker.detect_stage_pair_hazards_into(
                Stage::Compute,
                Stage::Compute,
                tracked_accesses,
                &mut self.hazards_scratch,
            );
        }
        let detected_hazard = self.hazards_scratch.first().copied();
        let (emit_transfer_to_compute, emit_compute_to_compute) = match self.barrier_schedule_mode {
            BarrierScheduleMode::HazardTracked => (
                transfer_hazard_len > 0,
                self.hazards_scratch.len() > transfer_hazard_len,
            ),
            BarrierScheduleMode::FullBarrier | BarrierScheduleMode::ForceWholeBufferOnDisjoint => (
                self.hazard_tracker
                    .has_unbarriered_stage_pair(Stage::Transfer, Stage::Compute),
                self.hazard_tracker
                    .has_unbarriered_stage_pair(Stage::Compute, Stage::Compute),
            ),
        };
        let should_emit_barrier = emit_transfer_to_compute || emit_compute_to_compute;

        let mode = self.barrier_schedule_mode;
        let recorder = Self::recorder_from_state_mut(&mut self.state)?;
        if emit_transfer_to_compute {
            recorder.barrier(Stage::Transfer, Stage::Compute)?;
        }
        if emit_compute_to_compute {
            let compute_hazards = match self.hazards_scratch.get(transfer_hazard_len..) {
                Some(slice) => slice,
                None => &[],
            };
            Self::emit_compute_barrier(recorder, mode, compute_hazards)?;
        }
        recorder.dispatch_indirect(kernel, bound, push_constants, indirect_ref)?;

        if emit_transfer_to_compute {
            self.hazard_tracker
                .clear_stage_pair(Stage::Transfer, Stage::Compute);
        }
        if emit_compute_to_compute {
            self.hazard_tracker
                .clear_stage_pair(Stage::Compute, Stage::Compute);
        }
        if should_emit_barrier {
            self.hazard_tracker
                .record_barrier_telemetry(&self.hazards_scratch, detected_hazard);
        } else if had_unbarriered_compute_consumer {
            self.hazard_tracker.record_elided_barrier();
        }
        self.hazard_tracker.record_dispatch_accesses(
            kernel.id(),
            tracked_accesses,
            should_emit_barrier,
            detected_hazard,
        );
        self.record_kernel_histogram(kernel.id().as_str(), Dispatch::new(0, 0, 0));
        Ok(())
    }

    /// Records a timestamp query tagged with `label`, returning its query index.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if not recording or [`DeviceError::UnsupportedFeature`].
    pub fn timestamp(&mut self, label: &str) -> Result<u32, DeviceError> {
        self.recorder_mut()?.timestamp(label)
    }

    /// Records or coalesces a compute-to-compute execution and memory barrier (`L142.A.3`).
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if the stream is not recording.
    pub fn barrier_compute(&mut self) -> Result<(), DeviceError> {
        if !self.is_recording() {
            return self.recorder_mut()?.barrier(Stage::Compute, Stage::Compute);
        }
        match self.barrier_schedule_mode {
            BarrierScheduleMode::HazardTracked => {
                self.hazard_tracker.record_manual_barrier_elided();
                Ok(())
            }
            BarrierScheduleMode::FullBarrier | BarrierScheduleMode::ForceWholeBufferOnDisjoint => {
                if self
                    .hazard_tracker
                    .has_unbarriered_stage_pair(Stage::Compute, Stage::Compute)
                {
                    self.recorder_mut()?
                        .barrier(Stage::Compute, Stage::Compute)?;
                    self.hazard_tracker
                        .clear_stage_pair(Stage::Compute, Stage::Compute);
                    self.hazard_tracker.record_barrier_telemetry(&[], None);
                } else {
                    self.hazard_tracker.record_manual_barrier_elided();
                }
                Ok(())
            }
        }
    }

    /// Records a barrier between two arbitrary stages.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if the stream is not recording.
    pub fn barrier(&mut self, src: Stage, dst: Stage) -> Result<(), DeviceError> {
        if src == Stage::Compute && dst == Stage::Compute {
            return self.barrier_compute();
        }
        self.recorder_mut()?.barrier(src, dst)?;
        self.hazard_tracker.clear_stage_pair(src, dst);
        Ok(())
    }

    /// Records a copy of `size_bytes` from the start of `src` to the start of `dst`.
    ///
    /// # Errors
    ///
    /// As [`Self::copy_buffer_offsets`].
    pub fn copy_buffer(
        &mut self,
        src: &dyn Binding,
        dst: &dyn Binding,
        size_bytes: u64,
    ) -> Result<(), DeviceError> {
        self.copy_buffer_offsets(src, 0, dst, 0, size_bytes)
    }

    /// Records a copy of `size_bytes` between two bindings at explicit extra offsets.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::OutOfBounds`] if either range leaves its buffer.
    pub fn copy_buffer_offsets(
        &mut self,
        src: &dyn Binding,
        src_offset_bytes: u64,
        dst: &dyn Binding,
        dst_offset_bytes: u64,
        size_bytes: u64,
    ) -> Result<(), DeviceError> {
        if size_bytes == 0 {
            return Ok(());
        }
        let src_ref = sub_range(src, src_offset_bytes, size_bytes)?;
        let dst_ref = sub_range(dst, dst_offset_bytes, size_bytes)?;
        let copy_accesses = [
            BufferRangeAccess::read(BufferRange::from_buffer_ref(&src_ref)),
            BufferRangeAccess::write(BufferRange::from_buffer_ref(&dst_ref)),
        ];
        self.hazards_scratch.clear();
        self.hazard_tracker.detect_stage_pair_hazards_into(
            Stage::Compute,
            Stage::Transfer,
            &copy_accesses,
            &mut self.hazards_scratch,
        );
        let c2t_hazard_len = self.hazards_scratch.len();
        self.hazard_tracker.detect_stage_pair_hazards_into(
            Stage::Transfer,
            Stage::Transfer,
            &copy_accesses,
            &mut self.hazards_scratch,
        );
        let detected_hazard = self.hazards_scratch.first().copied();
        let (emit_compute_to_transfer, emit_transfer_to_transfer) = match self.barrier_schedule_mode
        {
            BarrierScheduleMode::HazardTracked => (
                c2t_hazard_len > 0,
                self.hazards_scratch.len() > c2t_hazard_len,
            ),
            BarrierScheduleMode::FullBarrier | BarrierScheduleMode::ForceWholeBufferOnDisjoint => (
                self.hazard_tracker
                    .has_unbarriered_stage_pair(Stage::Compute, Stage::Transfer),
                self.hazard_tracker
                    .has_unbarriered_stage_pair(Stage::Transfer, Stage::Transfer),
            ),
        };
        let should_emit_barrier = emit_compute_to_transfer || emit_transfer_to_transfer;
        let recorder = Self::recorder_from_state_mut(&mut self.state)?;
        if emit_compute_to_transfer {
            recorder.barrier(Stage::Compute, Stage::Transfer)?;
        }
        if emit_transfer_to_transfer {
            recorder.barrier(Stage::Transfer, Stage::Transfer)?;
        }
        recorder.copy(src_ref, dst_ref)?;
        if emit_compute_to_transfer {
            self.hazard_tracker
                .clear_stage_pair(Stage::Compute, Stage::Transfer);
        }
        if emit_transfer_to_transfer {
            self.hazard_tracker
                .clear_stage_pair(Stage::Transfer, Stage::Transfer);
        }
        if should_emit_barrier {
            self.hazard_tracker
                .record_barrier_telemetry(&self.hazards_scratch, detected_hazard);
        }
        self.hazard_tracker.record_copy_accesses(&copy_accesses);
        Ok(())
    }

    /// Runs `record_fn` under both [`BarrierScheduleMode::HazardTracked`] and [`BarrierScheduleMode::FullBarrier`] (`L142.A.3`).
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError`] if recording, submission, buffer readback, or output comparison fails.
    pub fn verify_schedule<F>(
        &self,
        tracked_bindings: &[&dyn Binding],
        record_fn: F,
    ) -> Result<BarrierVerificationReport, DeviceError>
    where
        F: FnMut(&mut Self) -> Result<(), DeviceError>,
    {
        verify_against_full_barrier_schedule(Arc::clone(&self.device), tracked_bindings, record_fn)
    }

    /// Submits the recorded work without waiting for it.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if the stream is not recording.
    pub fn submit_async(&mut self) -> Result<(), DeviceError> {
        if !matches!(self.state, StreamState::Recording(_)) {
            return Err(DeviceError::Backend {
                message: ERR_NOT_RECORDING.to_owned(),
            });
        }
        let StreamState::Recording(recorder) =
            std::mem::replace(&mut self.state, StreamState::Idle)
        else {
            return Err(DeviceError::Backend {
                message: ERR_NOT_RECORDING.to_owned(),
            });
        };
        self.state = StreamState::Submitted(recorder.submit()?);
        Ok(())
    }

    /// Submits the recorded commands asynchronously, waiting on a timeline semaphore to reach `wait_value`.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if the stream is not recording or submission fails.
    pub fn submit_async_waiting_on_timeline(
        &mut self,
        timeline_semaphore_handle: u64,
        wait_value: u64,
    ) -> Result<(), DeviceError> {
        if !matches!(self.state, StreamState::Recording(_)) {
            return Err(DeviceError::Backend {
                message: ERR_NOT_RECORDING.to_owned(),
            });
        }
        let StreamState::Recording(recorder) =
            std::mem::replace(&mut self.state, StreamState::Idle)
        else {
            return Err(DeviceError::Backend {
                message: ERR_NOT_RECORDING.to_owned(),
            });
        };
        self.state = StreamState::Submitted(
            recorder.submit_with_timeline_wait(timeline_semaphore_handle, wait_value)?,
        );
        Ok(())
    }

    /// Waits for any in-flight submission to complete.
    ///
    /// # Errors
    ///
    /// Returns whatever the backend reports while waiting.
    pub fn wait(&mut self) -> Result<(), DeviceError> {
        if !matches!(self.state, StreamState::Submitted(_)) {
            return Ok(());
        }
        let StreamState::Submitted(mut submission) =
            std::mem::replace(&mut self.state, StreamState::Idle)
        else {
            return Ok(());
        };
        let outcome = submission.wait();
        self.state = StreamState::Completed(submission);
        match &outcome {
            Ok(()) => self.release_transient_buffers(),
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    "keeping transient buffers attached after failed submission wait"
                );
            }
        }
        outcome
    }

    /// Submits the recorded work and blocks until it completes.
    ///
    /// # Errors
    ///
    /// As [`Self::submit_async`] and [`Self::wait`].
    pub fn submit_and_wait(&mut self) -> Result<(), DeviceError> {
        self.submit_async()?;
        self.wait()
    }

    /// Timestamp query results from the most recent submission, in milliseconds.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if nothing has been submitted yet.
    pub fn timestamp_results_ms(&self) -> Result<Vec<(String, f64)>, DeviceError> {
        match &self.state {
            StreamState::Submitted(submission) | StreamState::Completed(submission) => {
                submission.timestamp_results_ms()
            }
            StreamState::Idle | StreamState::Recording(_) => Err(DeviceError::Backend {
                message: ERR_NOTHING_SUBMITTED.to_owned(),
            }),
        }
    }

    /// The open recorder as a mutable [`Any`], for backend-specific extensions.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if the stream is not currently recording.
    pub fn recorder_any_mut(&mut self) -> Result<&mut dyn Any, DeviceError> {
        Ok(self.recorder_mut()?.as_any_mut())
    }

    fn recorder_mut(&mut self) -> Result<&mut dyn CommandRecorder, DeviceError> {
        Self::recorder_from_state_mut(&mut self.state)
    }

    fn recorder_from_state_mut(
        state: &mut StreamState,
    ) -> Result<&mut dyn CommandRecorder, DeviceError> {
        match state {
            StreamState::Recording(recorder) => Ok(recorder.as_mut()),
            StreamState::Idle | StreamState::Completed(_) => Err(DeviceError::Backend {
                message: ERR_NOT_RECORDING.to_owned(),
            }),
            StreamState::Submitted(_) => Err(DeviceError::Backend {
                message: ERR_IN_FLIGHT.to_owned(),
            }),
        }
    }

    #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
    fn emit_compute_barrier(
        recorder: &mut dyn CommandRecorder,
        mode: BarrierScheduleMode,
        hazards: &[DetectedHazard],
    ) -> Result<(), DeviceError> {
        if mode == BarrierScheduleMode::HazardTracked
            && !hazards.is_empty()
            && let Some(cmd_list) = recorder
                .as_any_mut()
                .downcast_mut::<crate::vulkan::CommandList>()
        {
            const MAX_STACK_BARRIER_RANGES: usize = 128;
            use ash::vk::Handle;
            if hazards.len() <= MAX_STACK_BARRIER_RANGES {
                let mut stack_ranges =
                    [(ash::vk::Buffer::null(), 0u64, 0u64); MAX_STACK_BARRIER_RANGES];
                for (dst, h) in stack_ranges.iter_mut().zip(hazards.iter()) {
                    *dst = (
                        ash::vk::Buffer::from_raw(h.range.handle.0),
                        h.range.offset_bytes,
                        h.range.size_bytes,
                    );
                }
                let sub_ranges = stack_ranges.get(..hazards.len()).unwrap_or(&[]);
                return cmd_list.barrier_sub_buffer_ranges(sub_ranges).map_err(|e| {
                    DeviceError::Backend {
                        message: e.to_string(),
                    }
                });
            }
            let ranges: Vec<(ash::vk::Buffer, u64, u64)> = hazards
                .iter()
                .map(|h| {
                    (
                        ash::vk::Buffer::from_raw(h.range.handle.0),
                        h.range.offset_bytes,
                        h.range.size_bytes,
                    )
                })
                .collect();
            return cmd_list
                .barrier_sub_buffer_ranges(&ranges)
                .map_err(|e| DeviceError::Backend {
                    message: e.to_string(),
                });
        }
        recorder.barrier(Stage::Compute, Stage::Compute)
    }

    #[cfg(not(all(feature = "vulkan", not(target_arch = "wasm32"))))]
    fn emit_compute_barrier(
        recorder: &mut dyn CommandRecorder,
        _mode: BarrierScheduleMode,
        _hazards: &[DetectedHazard],
    ) -> Result<(), DeviceError> {
        recorder.barrier(Stage::Compute, Stage::Compute)
    }
}

fn buffer_ref_of(binding: &dyn Binding) -> BufferRef<'_> {
    BufferRef {
        buffer: binding.buffer(),
        offset_bytes: binding.offset_bytes(),
        len_bytes: binding.size_bytes(),
    }
}

fn sub_range(
    binding: &dyn Binding,
    extra_offset: u64,
    size_bytes: u64,
) -> Result<BufferRef<'_>, DeviceError> {
    let available = binding.size_bytes();
    if extra_offset
        .checked_add(size_bytes)
        .is_none_or(|end| end > available)
    {
        return Err(DeviceError::OutOfBounds {
            offset: extra_offset,
            size: size_bytes,
            buffer_size: available,
        });
    }
    let combined_offset =
        binding
            .offset_bytes()
            .checked_add(extra_offset)
            .ok_or(DeviceError::OutOfBounds {
                offset: extra_offset,
                size: size_bytes,
                buffer_size: available,
            })?;
    Ok(BufferRef {
        buffer: binding.buffer(),
        offset_bytes: combined_offset,
        len_bytes: size_bytes,
    })
}

#[cfg(test)]
mod tests;
