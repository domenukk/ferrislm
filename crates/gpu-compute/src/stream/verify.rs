//! Differential barrier schedule verification (`L142.A.3`).

#![forbid(unsafe_code)]

use std::sync::Arc;

use crate::{
    buffer::{Binding, BufferHandle},
    device::ComputeDevice,
    error::DeviceError,
    stream::{BarrierScheduleMode, BarrierTraceEntry, CommandStream, DispatchAccessRecord},
};

const ERR_BUFFER_SIZE_OVERFLOW: &str = "tracked buffer size exceeds host usize";

/// Comparison report produced by [`verify_against_full_barrier_schedule`] (`L142.A.3`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BarrierVerificationReport {
    /// Total dispatches recorded in each schedule run.
    pub dispatch_count: usize,
    /// Number of compute barriers emitted under [`BarrierScheduleMode::HazardTracked`].
    pub hazard_tracked_barriers: usize,
    /// Number of inter-dispatch compute barriers elided under [`BarrierScheduleMode::HazardTracked`].
    pub elided_barriers: usize,
    /// Number of compute barriers emitted under [`BarrierScheduleMode::FullBarrier`].
    pub full_schedule_barriers: usize,
    /// Hardware Vulkan command-list trace barrier count for the hazard-tracked run, if available.
    pub vulkan_hazard_tracked_barriers: Option<usize>,
    /// Hardware Vulkan command-list trace barrier count for the full-barrier run, if available.
    pub vulkan_full_schedule_barriers: Option<usize>,
    /// Per-dispatch read/write buffer access records from the hazard-tracked run.
    pub dispatch_access_log: Vec<DispatchAccessRecord>,
    /// Emitted barrier trace entries from the hazard-tracked run.
    pub barrier_trace: Vec<BarrierTraceEntry>,
    /// Verified post-execution byte contents of each tracked binding.
    pub verified_outputs: Vec<Vec<u8>>,
}

/// Verifies bit-exact output parity between hazard-tracked and full-barrier schedules (`L142.A.3`).
///
/// # Errors
///
/// Returns [`DeviceError`] if snapshots, recording, submission, auditing, or comparison fails.
pub fn verify_against_full_barrier_schedule<F>(
    device: Arc<dyn ComputeDevice>,
    tracked_bindings: &[&dyn Binding],
    mut record_fn: F,
) -> Result<BarrierVerificationReport, DeviceError>
where
    F: FnMut(&mut CommandStream) -> Result<(), DeviceError>,
{
    let initial_snapshots = snapshot_bindings(tracked_bindings)?;
    let mut hazard_stream = CommandStream::recording_with_mode(
        Arc::clone(&device),
        BarrierScheduleMode::HazardTracked,
    )?;
    enable_backend_trace(&mut hazard_stream)?;
    record_fn(&mut hazard_stream)?;
    let vulkan_hazard_tracked_barriers = audit_and_count_backend_trace(&mut hazard_stream)?;
    hazard_stream.submit_and_wait()?;
    let hazard_outputs = snapshot_bindings(tracked_bindings)?;

    restore_bindings(tracked_bindings, &initial_snapshots)?;
    let mut full_stream =
        CommandStream::recording_with_mode(device, BarrierScheduleMode::FullBarrier)?;
    enable_backend_trace(&mut full_stream)?;
    record_fn(&mut full_stream)?;
    let vulkan_full_schedule_barriers = audit_and_count_backend_trace(&mut full_stream)?;
    full_stream.submit_and_wait()?;
    let full_outputs = snapshot_bindings(tracked_bindings)?;

    for (idx, (hazard_bytes, full_bytes)) in
        hazard_outputs.iter().zip(full_outputs.iter()).enumerate()
    {
        if hazard_bytes != full_bytes {
            let min_len = hazard_bytes.len().min(full_bytes.len());
            let first_diff = hazard_bytes
                .iter()
                .zip(full_bytes.iter())
                .position(|(a, b)| a != b)
                .unwrap_or(min_len);
            let handle = tracked_bindings
                .get(idx)
                .map_or(BufferHandle(0), |b| b.buffer().handle());
            return Err(DeviceError::ExecutionFailed {
                reason: format!(
                    "hazard-tracked output diverged from full-barrier schedule at binding {idx} ({handle}) byte offset {first_diff}"
                ),
            });
        }
    }

    Ok(BarrierVerificationReport {
        dispatch_count: hazard_stream.dispatch_access_log().len(),
        hazard_tracked_barriers: hazard_stream.emitted_barrier_count(),
        elided_barriers: hazard_stream.elided_barrier_count(),
        full_schedule_barriers: full_stream.emitted_barrier_count(),
        vulkan_hazard_tracked_barriers,
        vulkan_full_schedule_barriers,
        dispatch_access_log: hazard_stream.dispatch_access_log().to_vec(),
        barrier_trace: hazard_stream.barrier_trace().to_vec(),
        verified_outputs: hazard_outputs,
    })
}

fn snapshot_bindings(bindings: &[&dyn Binding]) -> Result<Vec<Vec<u8>>, DeviceError> {
    let mut snapshots = Vec::with_capacity(bindings.len());
    for &binding in bindings {
        let len = usize::try_from(binding.size_bytes()).map_err(|_err| DeviceError::Backend {
            message: ERR_BUFFER_SIZE_OVERFLOW.to_owned(),
        })?;
        let mut bytes = vec![0_u8; len];
        binding
            .buffer()
            .read_bytes(binding.offset_bytes(), &mut bytes)?;
        snapshots.push(bytes);
    }
    Ok(snapshots)
}

fn restore_bindings(bindings: &[&dyn Binding], snapshots: &[Vec<u8>]) -> Result<(), DeviceError> {
    for (&binding, bytes) in bindings.iter().zip(snapshots.iter()) {
        binding
            .buffer()
            .write_bytes(binding.offset_bytes(), bytes)?;
    }
    Ok(())
}

fn enable_backend_trace(stream: &mut CommandStream) -> Result<(), DeviceError> {
    let any_rec = stream.recorder_any_mut()?;
    #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
    if let Some(vk_cmd) = any_rec.downcast_mut::<crate::vulkan::CommandList>() {
        vk_cmd.enable_tracing(true);
    }
    #[cfg(not(all(feature = "vulkan", not(target_arch = "wasm32"))))]
    let _type_id = any_rec.type_id();
    Ok(())
}

fn audit_and_count_backend_trace(stream: &mut CommandStream) -> Result<Option<usize>, DeviceError> {
    let any_rec = stream.recorder_any_mut()?;
    #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
    if let Some(vk_cmd) = any_rec.downcast_mut::<crate::vulkan::CommandList>()
        && let Some(trace) = vk_cmd.trace()
    {
        trace
            .audit_barriers()
            .map_err(|err| DeviceError::ExecutionFailed {
                reason: err.to_string(),
            })?;
        return Ok(Some(trace.barrier_count()));
    }
    #[cfg(not(all(feature = "vulkan", not(target_arch = "wasm32"))))]
    let _type_id = any_rec.type_id();
    Ok(None)
}
