//! GPU device loss recovery and engine recreation logic (DESIGN §8.3).
//!
//! When `VK_ERROR_DEVICE_LOST` or a lost compute context is encountered,
//! the runtime catches the fault, fails the in-flight generation, drains pending
//! queue requests, and cleanly re-initializes a fresh Vulkan context and engine.

use std::{
    collections::VecDeque,
    sync::{
        Arc, RwLock,
        atomic::{AtomicUsize, Ordering},
    },
};

use flm_engine::{
    Engine,
    device::{DevicePreference, select_compute_device},
};
use gpu_compute::ComputeDevice;
use tokio::sync::mpsc;

use crate::{
    error::RuntimeError,
    session::SessionRegistry,
    stats::StatsCollector,
    types::TokenEvent,
    worker::{
        WorkerCommand,
        decode::send_event_bounded,
        types::{ActiveSliceTask, PrefillAdmissionQueue},
    },
};

/// Recreate an [`Engine`] using a fresh compute context while preserving model weights.
///
/// # Errors
/// Returns [`flm_common::Error`] if model allocation fails on the new context.
pub fn recreate_engine_default(
    engine: &Engine,
    context: Arc<dyn ComputeDevice>,
) -> flm_common::Result<Engine> {
    let new_model = Arc::new(engine.model.rebind_context(context));
    Engine::with_stream_options(
        new_model,
        Arc::clone(&engine.tokenizer),
        engine.default_gen_config.clone(),
        engine.stream_options.clone(),
    )
}

fn fail_worker_command_on_device_loss(cmd: WorkerCommand) -> usize {
    match cmd {
        WorkerCommand::Generate {
            event_tx,
            cancel_token,
            ..
        } => {
            let err = RuntimeError::DeviceLost(
                "Device lost: request cancelled during GPU context reset".to_owned(),
            );
            if !send_event_bounded(&event_tx, TokenEvent::Failed(err), Some(&cancel_token)) {
                tracing::trace!("Client dropped or full receiver during queue drain");
            }
            1
        }
        WorkerCommand::TrimMemory { reply_tx, .. } => {
            if let Some(tx) = reply_tx
                && let Err(e) = tx.send(0)
            {
                tracing::trace!(
                    error = %e,
                    "TrimMemory reply receiver dropped during queue drain"
                );
            }
            0
        }
        WorkerCommand::Shutdown
        | WorkerCommand::SnapshotAnchor { .. }
        | WorkerCommand::YieldSlot { .. }
        | WorkerCommand::SetMemoryPressure { .. }
        | WorkerCommand::MemoryPressure(_)
        | WorkerCommand::SetThermalState { .. } => {
            tracing::debug!("Control command encountered while draining queue");
            0
        }
    }
}

/// Drain all pending commands from the worker channel and thread-local buffer upon device loss.
///
/// Each drained request receives [`TokenEvent::Failed`] with typed [`RuntimeError::DeviceLost`].
pub fn drain_pending_commands(
    command_rx: &mut mpsc::Receiver<WorkerCommand>,
    stats: &StatsCollector,
    in_flight: &Arc<AtomicUsize>,
) -> usize {
    let mut drained_count = 0;
    for cmd in crate::worker::slice::drain_pending_thread_local_commands() {
        drained_count += fail_worker_command_on_device_loss(cmd);
    }
    while let Ok(command) = command_rx.try_recv() {
        drained_count += fail_worker_command_on_device_loss(command);
    }
    match in_flight.try_update(Ordering::SeqCst, Ordering::SeqCst, |c| {
        Some(c.saturating_sub(drained_count))
    }) {
        Ok(prev) => {
            tracing::trace!(prev, drained_count, "Updated in_flight count");
        }
        Err(prev) => {
            tracing::trace!(prev, drained_count, "Failed to update in_flight count");
        }
    }
    stats.set_queue_depth(0);
    if drained_count > 0 {
        tracing::info!(drained_count, "Drained pending queue following device loss");
    }
    drained_count
}

/// Drain all pending round-robin tasks upon device loss.
///
/// Each drained request receives [`TokenEvent::Failed`] with typed [`RuntimeError::DeviceLost`].
pub(crate) fn drain_round_robin_queue(
    round_robin_queue: &mut VecDeque<ActiveSliceTask>,
    stats: &StatsCollector,
    in_flight: &Arc<AtomicUsize>,
) -> usize {
    let mut drained_count = 0;
    while let Some(task) = round_robin_queue.pop_front() {
        let err = RuntimeError::DeviceLost(
            "Device lost: round-robin task cancelled during GPU context reset".to_owned(),
        );
        if !send_event_bounded(
            &task.event_tx,
            TokenEvent::Failed(err),
            Some(&task.cancel_token),
        ) {
            tracing::trace!("Client dropped or full receiver during round-robin queue drain");
        }
        drained_count += 1;
    }
    match in_flight.try_update(Ordering::SeqCst, Ordering::SeqCst, |c| {
        Some(c.saturating_sub(drained_count))
    }) {
        Ok(prev) => {
            tracing::trace!(prev, drained_count, "Updated in_flight count");
        }
        Err(prev) => {
            tracing::trace!(prev, drained_count, "Failed to update in_flight count");
        }
    }
    stats.set_queue_depth(0);
    if drained_count > 0 {
        tracing::info!(
            drained_count,
            "Drained round-robin queue following device loss"
        );
    }
    drained_count
}

pub(crate) fn drain_prefill_admission_queue(
    prefill_queue: &mut PrefillAdmissionQueue,
    stats: &StatsCollector,
    in_flight: &Arc<AtomicUsize>,
) -> usize {
    let mut drained_count = 0usize;
    while prefill_queue.active_slots() > 0 {
        prefill_queue.release_slot();
    }
    while let Some(queued) = prefill_queue.try_acquire_next() {
        prefill_queue.release_slot();
        let err = RuntimeError::DeviceLost(
            "Device lost: queued prefill task cancelled during GPU context reset".to_owned(),
        );
        if !send_event_bounded(
            &queued.event_tx,
            TokenEvent::Failed(err),
            Some(&queued.cancel_token),
        ) {
            tracing::trace!("Client dropped or full receiver during prefill queue drain");
        }
        drained_count += 1;
    }
    match in_flight.try_update(Ordering::SeqCst, Ordering::SeqCst, |c| {
        Some(c.saturating_sub(drained_count))
    }) {
        Ok(prev) => {
            tracing::trace!(
                prev,
                drained_count,
                "Updated in_flight count for prefill drain"
            );
        }
        Err(prev) => {
            tracing::trace!(
                prev,
                drained_count,
                "Failed to update in_flight count for prefill drain"
            );
        }
    }
    stats.set_queue_depth(0);
    drained_count
}

/// Reset session states and recreate context and engine following a device loss event.
///
/// Synchronizes the shared engine handle so host-side references remain valid.
/// Returns `true` if recovery succeeded, or `false` if context/engine recreation failed.
pub(crate) fn perform_device_loss_recovery(
    worker_state: &mut crate::worker::types::WorkerState<'_>,
    command_rx: &mut mpsc::Receiver<WorkerCommand>,
) -> bool {
    let current_engine: &mut Arc<Engine> = worker_state.engine;
    let shared_engine: &Arc<RwLock<Arc<Engine>>> = worker_state.shared_engine;
    let cached_base_template: &mut crate::worker::types::CachedBaseChatTemplate =
        &mut worker_state.cached_base_template;
    let session_registry: &mut SessionRegistry = worker_state.session_registry;
    let prefill_queue: &mut PrefillAdmissionQueue = &mut worker_state.prefill_queue;
    let round_robin_queue: &mut VecDeque<ActiveSliceTask> = &mut worker_state.round_robin_queue;
    let stats: &StatsCollector = worker_state.stats;
    let in_flight: &Arc<AtomicUsize> = worker_state.in_flight;
    tracing::warn!("Initiating device-loss recovery sequence");

    // 1. Drain pending queue & thread-local pending commands
    drain_pending_commands(command_rx, stats, in_flight);

    // 2. Drain prefill admission queue & round-robin queue
    drain_prefill_admission_queue(prefill_queue, stats, in_flight);
    drain_round_robin_queue(round_robin_queue, stats, in_flight);

    // 3. Clear all in-memory session states (associated with dead GPU memory), preserving disk prefix cache
    session_registry.clear_in_memory();
    stats.set_active_sessions(0);
    stats.set_memory_bytes(0);

    // 4. Create fresh compute context matching the engine's backend (WGPU or Vulkan)
    let new_context: Arc<dyn ComputeDevice> = if current_engine.model.context.supports_spirv() {
        match select_compute_device(DevicePreference::Vulkan) {
            Ok(ctx) => ctx,
            Err(err) => {
                tracing::error!(error = %err, "Failed to create new Vulkan Context during device loss recovery");
                return false;
            }
        }
    } else {
        let wgpu_opts = recovery_wgpu_device_options(current_engine.model.context.as_ref());
        match gpu_compute::wgpu::WgpuDevice::new_with_options(wgpu_opts) {
            Ok(dev) => Arc::new(dev),
            Err(err) => {
                tracing::error!(error = %err, "Failed to create new WgpuDevice during device loss recovery");
                return false;
            }
        }
    };

    // 5. Recreate Engine with fresh context and preserved model weights
    match recreate_engine_default(current_engine, new_context) {
        Ok(new_engine) => {
            let engine_arc = Arc::new(new_engine);
            *current_engine = Arc::clone(&engine_arc);
            cached_base_template.refresh_for_engine(&engine_arc);
            match shared_engine.write() {
                Ok(mut guard) => {
                    *guard = Arc::clone(&engine_arc);
                }
                Err(poison) => {
                    tracing::error!(error = %poison, "Engine lock poisoned during recovery update");
                    *poison.into_inner() = Arc::clone(&engine_arc);
                }
            }
            tracing::info!(
                "Device loss recovery completed successfully; engine re-initialized with preserved weights"
            );
            true
        }
        Err(err) => {
            tracing::error!(error = %err, "Failed to recreate Engine during device loss recovery");
            false
        }
    }
}

/// Preserves the lost `WgpuDevice`'s configured [`gpu_compute::WgpuShaderBoundsPolicy`] during
/// device-loss recovery, defaulting safely to [`gpu_compute::WgpuShaderBoundsPolicy::Checked`]
/// when the previous context was not a `WgpuDevice` (preventing silent downgrade to unchecked
/// shaders after a GPU fault/TDR).
#[must_use]
pub(crate) fn recovery_wgpu_device_options(
    prev: &dyn ComputeDevice,
) -> gpu_compute::wgpu::WgpuDeviceOptions {
    let policy = prev
        .as_any()
        .downcast_ref::<gpu_compute::wgpu::WgpuDevice>()
        .map_or(
            gpu_compute::WgpuShaderBoundsPolicy::Checked,
            gpu_compute::wgpu::WgpuDevice::shader_bounds_policy,
        );
    gpu_compute::wgpu::WgpuDeviceOptions::default().with_shader_bounds_policy(policy)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_recovery_wgpu_device_options_defaults_to_checked_for_non_wgpu_device() {
        let cpu_dev = flm_engine::device::create_cpu_device();
        let opts = recovery_wgpu_device_options(cpu_dev.as_ref());
        assert_eq!(
            opts.shader_bounds_policy,
            gpu_compute::WgpuShaderBoundsPolicy::Checked
        );
    }

    #[test]
    fn test_recovery_wgpu_device_options_preserves_wgpu_checked_and_trusted_policy() {
        let checked_dev = match gpu_compute::wgpu::WgpuDevice::new_with_options(
            gpu_compute::wgpu::WgpuDeviceOptions::default()
                .with_shader_bounds_policy(gpu_compute::WgpuShaderBoundsPolicy::Checked),
        ) {
            Ok(dev) => dev,
            Err(err) => {
                tracing::debug!(error = %err, "skipping live WgpuDevice recovery test on headless runner without WGPU adapter");
                return;
            }
        };
        let recovered_checked = recovery_wgpu_device_options(&checked_dev);
        assert_eq!(
            recovered_checked.shader_bounds_policy,
            checked_dev.shader_bounds_policy()
        );
        assert_eq!(
            recovered_checked.shader_bounds_policy,
            gpu_compute::WgpuShaderBoundsPolicy::Checked
        );

        let trusted_dev = gpu_compute::wgpu::WgpuDevice::new_with_options(
            gpu_compute::wgpu::WgpuDeviceOptions::default()
                .with_shader_bounds_policy(gpu_compute::WgpuShaderBoundsPolicy::Trusted),
        )
        .expect("trusted WgpuDevice creation after checked WgpuDevice succeeded");
        let recovered_trusted = recovery_wgpu_device_options(&trusted_dev);
        assert_eq!(
            recovered_trusted.shader_bounds_policy,
            trusted_dev.shader_bounds_policy()
        );
    }
}
