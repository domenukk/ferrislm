//! Synchronization primitives: Stages, Fences, and Timeline Semaphores.

use std::{sync::Arc, time::Duration};

use ash::vk::{self, Handle};

use super::{CommandList, CommandListState};
use crate::vulkan::{Error, Result, context::Inner};

/// Execution and access stages for pipeline barriers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Stage {
    /// Compute shader stage.
    Compute,
    /// Buffer copy / transfer stage.
    Transfer,
    /// Host CPU access.
    Host,
}

impl Stage {
    pub(crate) fn to_vk(self) -> (vk::PipelineStageFlags, vk::AccessFlags) {
        match self {
            Self::Compute => (
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            ),
            Self::Transfer => (
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
            ),
            Self::Host => (
                vk::PipelineStageFlags::HOST,
                vk::AccessFlags::HOST_READ | vk::AccessFlags::HOST_WRITE,
            ),
        }
    }
}

/// A handle for waiting on an asynchronous submission.
#[derive(Debug)]
pub struct Fence<'a> {
    pub(crate) cmd: &'a mut CommandList,
}

impl Fence<'_> {
    /// Waits for the submission to complete using the context's configured timeout.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Timeout`] if execution times out, or [`Error::DeviceLost`] if the device is
    /// lost.
    pub fn wait(self) -> Result<()> {
        let timeout = self.cmd.ctx.timeout;
        self.wait_timeout(timeout)
    }

    /// Waits for the submission to complete within the specified duration.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Timeout`] if execution times out, or [`Error::DeviceLost`] if the device is
    /// lost.
    pub fn wait_timeout(self, timeout: Duration) -> Result<()> {
        if !self.cmd.is_submitted()
            || self
                .cmd
                .fence_retired
                .load(std::sync::atomic::Ordering::Acquire)
        {
            self.cmd.state = CommandListState::Ended;
            return Ok(());
        }
        let timeout_ns = match u64::try_from(timeout.as_nanos()) {
            Ok(ns) => ns,
            Err(err) => {
                tracing::trace!(error = %err, "timeout exceeds u64; clamping to u64::MAX");
                u64::MAX
            }
        };
        let device = &self.cmd.ctx.device;
        // SAFETY: Fence belongs to device and is valid.
        let res = unsafe { device.wait_for_fences(&[self.cmd.fence], true, timeout_ns) };
        match res {
            Ok(()) => {
                self.cmd
                    .fence_retired
                    .store(true, std::sync::atomic::Ordering::Release);
                self.cmd.state = CommandListState::Ended;
                Ok(())
            }
            Err(vk::Result::TIMEOUT) => {
                self.cmd.ctx.mark_lost();
                Err(Error::Timeout(timeout))
            }
            Err(vk::Result::ERROR_DEVICE_LOST) => {
                self.cmd.ctx.mark_lost();
                Err(Error::DeviceLost)
            }
            Err(e) => {
                self.cmd.ctx.mark_lost();
                Err(Error::Vulkan(e))
            }
        }
    }
}

/// A timeline semaphore for host-device or device-device synchronisation with monotonically increasing counter values.
pub struct TimelineSemaphore {
    pub(crate) ctx: Arc<Inner>,
    pub(crate) handle: vk::Semaphore,
    pub(crate) host_signals: std::sync::Mutex<u64>,
}

impl std::fmt::Debug for TimelineSemaphore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TimelineSemaphore")
            .field("handle", &self.handle)
            .finish_non_exhaustive()
    }
}

impl Drop for TimelineSemaphore {
    fn drop(&mut self) {
        // SAFETY: Destroy semaphore owned by this struct.
        unsafe {
            self.ctx.device.destroy_semaphore(self.handle, None);
        }
    }
}

impl TimelineSemaphore {
    /// Queries the current counter value of this timeline semaphore from the host.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DeviceLost`] if device is lost, or a Vulkan error on failure.
    pub fn value(&self) -> Result<u64> {
        self.ctx.check_not_lost()?;
        // SAFETY: Context is not lost and semaphore handle is valid.
        let val = unsafe { self.ctx.device.get_semaphore_counter_value(self.handle)? };
        Ok(val)
    }

    /// Blocks the calling host thread until the semaphore counter reaches at least `target_value`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Timeout`] if wait times out, or [`Error::DeviceLost`] if device is lost.
    pub fn wait(&self, target_value: u64, timeout: Duration) -> Result<()> {
        self.ctx.check_not_lost()?;
        let semaphores = [self.handle];
        let values = [target_value];
        let wait_info = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        let timeout_ns = match u64::try_from(timeout.as_nanos()) {
            Ok(ns) => ns,
            Err(err) => {
                tracing::trace!(error = %err, "timeout exceeds u64; clamping to u64::MAX");
                u64::MAX
            }
        };
        // SAFETY: Context is not lost, semaphore handle is valid, and wait_info is valid.
        let res = unsafe { self.ctx.device.wait_semaphores(&wait_info, timeout_ns) };
        match res {
            Ok(()) => Ok(()),
            Err(vk::Result::TIMEOUT) => Err(Error::Timeout(timeout)),
            Err(vk::Result::ERROR_DEVICE_LOST) => {
                self.ctx.mark_lost();
                Err(Error::DeviceLost)
            }
            Err(e) => Err(Error::Vulkan(e)),
        }
    }

    /// Signals the timeline semaphore from the host, setting its counter to `new_value`.
    ///
    /// Serializes concurrent host signal operations on the semaphore and ensures monotonic
    /// counter progression (`L100.C.4`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::DeviceLost`] if device is lost, or a Vulkan error on failure.
    pub fn signal(&self, new_value: u64) -> Result<()> {
        self.ctx.check_not_lost()?;
        let mut guard = match self.host_signals.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        // SAFETY: Context is not lost and semaphore handle is valid.
        let current = unsafe { self.ctx.device.get_semaphore_counter_value(self.handle)? };
        if new_value > current {
            let signal_info = vk::SemaphoreSignalInfo::default()
                .semaphore(self.handle)
                .value(new_value);
            // SAFETY: Context is not lost, semaphore handle is valid, and signal_info is valid.
            unsafe {
                self.ctx.device.signal_semaphore(&signal_info)?;
            }
        }
        *guard = guard.saturating_add(1);
        drop(guard);
        Ok(())
    }

    /// Returns the number of times [`Self::signal`] has been invoked from the host (`L100.C.4`).
    #[must_use]
    pub fn host_signal_count(&self) -> u64 {
        match self.host_signals.lock() {
            Ok(guard) => *guard,
            Err(poisoned) => *poisoned.into_inner(),
        }
    }

    /// Returns the underlying raw `VkSemaphore` handle.
    #[must_use]
    pub const fn raw(&self) -> vk::Semaphore {
        self.handle
    }

    /// Returns the underlying raw Vulkan semaphore handle as a `u64`.
    #[must_use]
    pub fn raw_handle(&self) -> u64 {
        self.handle.as_raw()
    }
}

const MAX_STACK_SEMS: usize = 6;

#[derive(Clone, Copy, Default)]
struct SerialSyncPair {
    extra_wait: Option<(vk::Semaphore, u64)>,
    transfer_wait: Option<(vk::Semaphore, u64)>,
    extra_signal: Option<(vk::Semaphore, u64)>,
}

unsafe fn submit_raw_with_optional_serial(
    device: &ash::Device,
    queue: vk::Queue,
    command_buffer: vk::CommandBuffer,
    fence: vk::Fence,
    waits: &[(vk::Semaphore, u64)],
    signals: &[(vk::Semaphore, u64)],
    serial: SerialSyncPair,
) -> std::result::Result<(), vk::Result> {
    let extra_wait = serial.extra_wait;
    let transfer_wait = serial.transfer_wait;
    let extra_signal = serial.extra_signal;
    let command_buffers = [command_buffer];
    let total_waits = waits
        .len()
        .saturating_add(usize::from(extra_wait.is_some()))
        .saturating_add(usize::from(transfer_wait.is_some()));
    let total_signals = signals
        .len()
        .saturating_add(usize::from(extra_signal.is_some()));

    if total_waits <= MAX_STACK_SEMS && total_signals <= MAX_STACK_SEMS {
        let mut wait_handles = [vk::Semaphore::null(); MAX_STACK_SEMS];
        let mut wait_values = [0u64; MAX_STACK_SEMS];
        let wait_stages = [vk::PipelineStageFlags::ALL_COMMANDS; MAX_STACK_SEMS];
        let mut w_idx = 0usize;
        for &(h, v) in waits {
            if let (Some(wh), Some(wv)) = (wait_handles.get_mut(w_idx), wait_values.get_mut(w_idx))
            {
                *wh = h;
                *wv = v;
                w_idx += 1;
            }
        }
        for pair in [extra_wait, transfer_wait].into_iter().flatten() {
            if let (Some(wh), Some(wv)) = (wait_handles.get_mut(w_idx), wait_values.get_mut(w_idx))
            {
                *wh = pair.0;
                *wv = pair.1;
                w_idx += 1;
            }
        }

        let mut signal_handles = [vk::Semaphore::null(); MAX_STACK_SEMS];
        let mut signal_values = [0u64; MAX_STACK_SEMS];
        let mut s_idx = 0usize;
        for &(h, v) in signals {
            if let (Some(sh), Some(sv)) =
                (signal_handles.get_mut(s_idx), signal_values.get_mut(s_idx))
            {
                *sh = h;
                *sv = v;
                s_idx += 1;
            }
        }
        if let Some((h, v)) = extra_signal
            && let (Some(sh), Some(sv)) =
                (signal_handles.get_mut(s_idx), signal_values.get_mut(s_idx))
        {
            *sh = h;
            *sv = v;
            s_idx += 1;
        }

        let w_handles = wait_handles.get(..w_idx).unwrap_or(&[]);
        let w_values = wait_values.get(..w_idx).unwrap_or(&[]);
        let w_stages = wait_stages.get(..w_idx).unwrap_or(&[]);
        let s_handles = signal_handles.get(..s_idx).unwrap_or(&[]);
        let s_values = signal_values.get(..s_idx).unwrap_or(&[]);

        let mut timeline_info = vk::TimelineSemaphoreSubmitInfo::default();
        if !w_values.is_empty() {
            timeline_info = timeline_info.wait_semaphore_values(w_values);
        }
        if !s_values.is_empty() {
            timeline_info = timeline_info.signal_semaphore_values(s_values);
        }

        let mut submit_info = vk::SubmitInfo::default().command_buffers(&command_buffers);
        if !w_handles.is_empty() {
            submit_info = submit_info
                .wait_semaphores(w_handles)
                .wait_dst_stage_mask(w_stages);
        }
        if !s_handles.is_empty() {
            submit_info = submit_info.signal_semaphores(s_handles);
        }
        if !w_values.is_empty() || !s_values.is_empty() {
            submit_info = submit_info.push_next(&mut timeline_info);
        }

        // SAFETY: Caller holds external queue lock and all handles/arrays live on stack across `queue_submit`.
        return unsafe { device.queue_submit(queue, &[submit_info], fence) };
    }

    let mut wait_handles: Vec<vk::Semaphore> = waits.iter().map(|&(h, _)| h).collect();
    let mut wait_values: Vec<u64> = waits.iter().map(|&(_, v)| v).collect();
    for (h, v) in [extra_wait, transfer_wait].into_iter().flatten() {
        wait_handles.push(h);
        wait_values.push(v);
    }
    let wait_stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; wait_handles.len()];

    let mut signal_handles: Vec<vk::Semaphore> = signals.iter().map(|&(h, _)| h).collect();
    let mut signal_values: Vec<u64> = signals.iter().map(|&(_, v)| v).collect();
    if let Some((h, v)) = extra_signal {
        signal_handles.push(h);
        signal_values.push(v);
    }

    let mut timeline_info = vk::TimelineSemaphoreSubmitInfo::default();
    if !wait_values.is_empty() {
        timeline_info = timeline_info.wait_semaphore_values(&wait_values);
    }
    if !signal_values.is_empty() {
        timeline_info = timeline_info.signal_semaphore_values(&signal_values);
    }

    let mut submit_info = vk::SubmitInfo::default().command_buffers(&command_buffers);
    if !wait_handles.is_empty() {
        submit_info = submit_info
            .wait_semaphores(&wait_handles)
            .wait_dst_stage_mask(&wait_stages);
    }
    if !signal_handles.is_empty() {
        submit_info = submit_info.signal_semaphores(&signal_handles);
    }
    if !wait_values.is_empty() || !signal_values.is_empty() {
        submit_info = submit_info.push_next(&mut timeline_info);
    }

    // SAFETY: Caller holds external queue lock and all handles/vectors outlive `queue_submit`.
    unsafe { device.queue_submit(queue, &[submit_info], fence) }
}

impl CommandList {
    pub(super) fn timeout_ns(&self) -> u64 {
        u64::try_from(self.ctx.timeout.as_nanos()).unwrap_or_else(|err| {
            tracing::trace!(error = %err, "Timeout exceeds u64; clamping to u64::MAX");
            u64::MAX
        })
    }

    pub(super) fn wait_fence_timeout(&mut self) -> Result<()> {
        if self
            .fence_retired
            .load(std::sync::atomic::Ordering::Acquire)
        {
            self.state = CommandListState::Ended;
            return Ok(());
        }
        let timeout_ns = self.timeout_ns();
        // SAFETY: self.fence was submitted and is valid on self.ctx.device.
        let res = unsafe {
            self.ctx
                .device
                .wait_for_fences(&[self.fence], true, timeout_ns)
        };
        if let Err(e) = res {
            self.ctx.mark_lost();
            return Err(match e {
                vk::Result::TIMEOUT => Error::Timeout(self.ctx.timeout),
                vk::Result::ERROR_DEVICE_LOST => Error::DeviceLost,
                other => Error::Vulkan(other),
            });
        }
        self.fence_retired
            .store(true, std::sync::atomic::Ordering::Release);
        self.state = CommandListState::Ended;
        Ok(())
    }

    fn submit_single_cb_locked(
        &self,
        command_buffer: vk::CommandBuffer,
        waits: &[(vk::Semaphore, u64)],
        signals: &[(vk::Semaphore, u64)],
    ) -> Result<()> {
        if self.target_queue == self.ctx.compute_queue {
            let mut submit = self.ctx.submit.lock().map_err(|_err| Error::Poisoned)?;
            let prev_serial = submit.last_serial_value;
            let next_serial = prev_serial.saturating_add(1);
            let latest_transfer = self
                .ctx
                .last_transfer_serial
                .load(std::sync::atomic::Ordering::Acquire);
            let transfer_wait = self.ctx.transfer_serial_semaphore.and_then(|t_sem| {
                (latest_transfer > submit.last_waited_transfer_serial)
                    .then_some((t_sem, latest_transfer))
            });
            let serial = SerialSyncPair {
                extra_wait: submit
                    .serial_semaphore
                    .and_then(|sem| (prev_serial > 0).then_some((sem, prev_serial))),
                transfer_wait,
                extra_signal: submit.serial_semaphore.map(|sem| (sem, next_serial)),
            };
            // SAFETY: `self.target_queue` is `self.ctx.compute_queue` protected by `submit` lock;
            // `latest_transfer` was Release-published strictly after its signal submit on
            // `transfer_queue`, and all handles are valid on `self.ctx.device`.
            unsafe {
                submit_raw_with_optional_serial(
                    &self.ctx.device,
                    self.target_queue,
                    command_buffer,
                    self.fence,
                    waits,
                    signals,
                    serial,
                )?;
            }
            if serial.extra_signal.is_some() {
                submit.last_serial_value = next_serial;
                self.ctx
                    .last_compute_serial
                    .store(next_serial, std::sync::atomic::Ordering::Release);
            }
            if transfer_wait.is_some() {
                submit.last_waited_transfer_serial = latest_transfer;
            }
        } else {
            let mut transfer = self
                .ctx
                .transfer_submit
                .lock()
                .map_err(|_err| Error::Poisoned)?;
            let prev_t = transfer.last_serial_value;
            let next_t = prev_t.saturating_add(1);
            let serial = SerialSyncPair {
                extra_wait: self
                    .ctx
                    .transfer_serial_semaphore
                    .and_then(|sem| (prev_t > 0).then_some((sem, prev_t))),
                transfer_wait: None,
                extra_signal: self.ctx.transfer_serial_semaphore.map(|sem| (sem, next_t)),
            };
            // SAFETY: `self.target_queue` is the secondary transfer queue protected by
            // `transfer_submit` lock; command buffer, semaphores, and fence are valid on `self.ctx.device`.
            unsafe {
                submit_raw_with_optional_serial(
                    &self.ctx.device,
                    self.target_queue,
                    command_buffer,
                    self.fence,
                    waits,
                    signals,
                    serial,
                )?;
            }
            if serial.extra_signal.is_some() {
                transfer.last_serial_value = next_t;
                self.ctx
                    .last_transfer_serial
                    .store(next_t, std::sync::atomic::Ordering::Release);
            }
            drop(transfer);
        }
        Ok(())
    }

    fn wait_host_semaphores_before_custom(&self, waits: &[(vk::Semaphore, u64)]) -> Result<()> {
        let timeout_ns = self.timeout_ns();
        let mut handles: Vec<vk::Semaphore> = waits.iter().map(|&(h, _)| h).collect();
        let mut values: Vec<u64> = waits.iter().map(|&(_, v)| v).collect();
        if self.target_queue == self.ctx.compute_queue {
            let submit = self.ctx.submit.lock().map_err(|_err| Error::Poisoned)?;
            if let Some(c_sem) = submit.serial_semaphore
                && submit.last_serial_value > 0
            {
                handles.push(c_sem);
                values.push(submit.last_serial_value);
            }
            let latest_transfer = self
                .ctx
                .last_transfer_serial
                .load(std::sync::atomic::Ordering::Acquire);
            if let Some(t_sem) = self.ctx.transfer_serial_semaphore
                && latest_transfer > submit.last_waited_transfer_serial
            {
                handles.push(t_sem);
                values.push(latest_transfer);
            }
        } else {
            let transfer = self
                .ctx
                .transfer_submit
                .lock()
                .map_err(|_err| Error::Poisoned)?;
            if let Some(t_sem) = self.ctx.transfer_serial_semaphore
                && transfer.last_serial_value > 0
            {
                handles.push(t_sem);
                values.push(transfer.last_serial_value);
            }
        }
        if handles.is_empty() {
            return Ok(());
        }
        let wait_info = vk::SemaphoreWaitInfo::default()
            .semaphores(&handles)
            .values(&values);
        // SAFETY: All timeline semaphores and counter values were previously signal-submitted on
        // `self.ctx.device`.
        match unsafe { self.ctx.device.wait_semaphores(&wait_info, timeout_ns) } {
            Ok(()) => Ok(()),
            Err(vk::Result::TIMEOUT) => {
                self.ctx.mark_lost();
                Err(Error::Timeout(self.ctx.timeout))
            }
            Err(vk::Result::ERROR_DEVICE_LOST) => {
                self.ctx.mark_lost();
                Err(Error::DeviceLost)
            }
            Err(other) => {
                self.ctx.mark_lost();
                Err(Error::Vulkan(other))
            }
        }
    }

    fn flush_deferred_segments(
        &mut self,
        initial_waits: &mut bool,
        waits: &[(vk::Semaphore, u64)],
    ) -> Result<()> {
        let segments = core::mem::take(&mut self.deferred_segments);
        let mut iter = segments.into_iter();
        let mut step_result: Result<()> = Ok(());
        for seg in iter.by_ref() {
            match seg {
                super::recorder::DeferredSegment::Vulkan(cb) => {
                    let seg_waits: &[(vk::Semaphore, u64)] = if *initial_waits {
                        *initial_waits = false;
                        waits
                    } else {
                        &[]
                    };
                    let run = (|| -> Result<()> {
                        // SAFETY: `self.fence` is idle prior to each ordered segment submit.
                        unsafe {
                            self.ctx.device.reset_fences(&[self.fence])?;
                        }
                        self.fence_retired
                            .store(false, std::sync::atomic::Ordering::Release);
                        self.submit_single_cb_locked(cb, seg_waits, &[])?;
                        self.state = CommandListState::Submitted;
                        self.wait_fence_timeout()
                    })();
                    if !self.ctx.is_lost() {
                        // SAFETY: Either submit failed before reaching the queue or
                        // `wait_fence_timeout` retired `cb`; `cb` belongs to `self.command_pool`.
                        unsafe {
                            self.ctx
                                .device
                                .free_command_buffers(self.command_pool, &[cb]);
                        }
                    }
                    if let Err(err) = run {
                        step_result = Err(err);
                        break;
                    }
                }
                super::recorder::DeferredSegment::Metal(metal_dispatch) => {
                    let custom_waits: &[(vk::Semaphore, u64)] = if *initial_waits {
                        *initial_waits = false;
                        waits
                    } else {
                        &[]
                    };
                    if let Err(err) = self
                        .wait_host_semaphores_before_custom(custom_waits)
                        .and_then(|()| metal_dispatch.execute())
                    {
                        step_result = Err(err);
                        break;
                    }
                }
                #[cfg(test)]
                super::recorder::DeferredSegment::HostCallback(cb_fn) => {
                    let custom_waits: &[(vk::Semaphore, u64)] = if *initial_waits {
                        *initial_waits = false;
                        waits
                    } else {
                        &[]
                    };
                    if let Err(err) = self
                        .wait_host_semaphores_before_custom(custom_waits)
                        .and_then(|()| cb_fn())
                    {
                        step_result = Err(err);
                        break;
                    }
                }
            }
        }
        if step_result.is_err() && !self.ctx.is_lost() {
            let remaining_vk: Vec<vk::CommandBuffer> = iter
                .filter_map(|rem| match rem {
                    super::recorder::DeferredSegment::Vulkan(cb) => Some(cb),
                    super::recorder::DeferredSegment::Metal(_) => None,
                    #[cfg(test)]
                    super::recorder::DeferredSegment::HostCallback(_) => None,
                })
                .collect();
            if !remaining_vk.is_empty() {
                // SAFETY: Remaining segments were never submitted to any queue.
                unsafe {
                    self.ctx
                        .device
                        .free_command_buffers(self.command_pool, &remaining_vk);
                }
            }
        }
        step_result
    }

    /// Submits the recorded commands and synchronizes with raw timeline semaphores.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DeviceLost`] if the device is lost, or a Vulkan error on submission failure.
    pub fn submit_synced_raw(
        &mut self,
        waits: &[(vk::Semaphore, u64)],
        signals: &[(vk::Semaphore, u64)],
    ) -> Result<Fence<'_>> {
        self.ctx.check_not_lost()?;

        if self.is_submitted() {
            self.wait_fence_timeout()?;
        }

        if self.is_recording() {
            // SAFETY: End command buffer on initial submit.
            unsafe {
                self.ctx.device.end_command_buffer(self.command_buffer)?;
            }
            self.state = CommandListState::Ended;
        }

        let mut initial_waits = !waits.is_empty();
        if !self.deferred_segments.is_empty() {
            self.flush_deferred_segments(&mut initial_waits, waits)?;
        }
        let tail_waits: &[(vk::Semaphore, u64)] = if initial_waits { waits } else { &[] };

        // SAFETY: Reset fence before submission.
        unsafe {
            self.ctx.device.reset_fences(&[self.fence])?;
        }
        self.fence_retired
            .store(false, std::sync::atomic::Ordering::Release);

        self.submit_single_cb_locked(self.command_buffer, tail_waits, signals)?;

        self.state = CommandListState::Submitted;
        Ok(Fence { cmd: self })
    }

    /// Submits the recorded commands and synchronizes with timeline semaphores.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DeviceLost`] if the device is lost, or a Vulkan error on submission failure.
    pub fn submit_synced(
        &mut self,
        waits: &[(&TimelineSemaphore, u64)],
        signals: &[(&TimelineSemaphore, u64)],
    ) -> Result<Fence<'_>> {
        let raw_waits: Vec<(vk::Semaphore, u64)> =
            waits.iter().map(|(t, v)| (t.handle, *v)).collect();
        let raw_signals: Vec<(vk::Semaphore, u64)> =
            signals.iter().map(|(t, v)| (t.handle, *v)).collect();
        self.submit_synced_raw(&raw_waits, &raw_signals)
    }

    /// Submits the recorded commands asynchronously and returns immediately.
    ///
    /// The caller must call [`Self::wait`] later before re-recording.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DeviceLost`] if the device is lost, or a Vulkan error on submission failure.
    pub fn submit_async(&mut self) -> Result<()> {
        self.submit_internal()
    }

    /// Waits for any in-flight submission on this command list to complete.
    ///
    /// If no submission is currently in flight, returns `Ok()` immediately.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Timeout`] if execution times out, or [`Error::DeviceLost`] if the device is
    /// lost.
    pub fn wait(&mut self) -> Result<()> {
        self.ctx.check_not_lost()?;
        if self.is_submitted() {
            self.wait_fence_timeout()?;
        }
        Ok(())
    }

    pub(crate) fn submit_internal(&mut self) -> Result<()> {
        let fence = self.submit_synced(&[], &[])?;
        if fence.cmd.is_submitted() {
            Ok(())
        } else {
            Err(Error::CommandListState("Submission failed".to_owned()))
        }
    }

    /// Submits the recorded commands and returns a [`Fence`] to wait for completion.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DeviceLost`] if the device is lost, or a Vulkan error if submission fails.
    pub fn submit(&mut self) -> Result<Fence<'_>> {
        self.submit_synced(&[], &[])
    }

    /// Submits the recorded commands and signals a [`TimelineSemaphore`] with `signal_value`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DeviceLost`] if the device is lost, or a Vulkan error on submission failure.
    pub fn submit_signal(
        &mut self,
        timeline: &TimelineSemaphore,
        signal_value: u64,
    ) -> Result<Fence<'_>> {
        self.submit_synced(&[], &[(timeline, signal_value)])
    }

    /// Submits the recorded commands waiting for a [`TimelineSemaphore`] to reach `wait_value`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DeviceLost`] if the device is lost, or a Vulkan error on submission failure.
    pub fn submit_wait(
        &mut self,
        timeline: &TimelineSemaphore,
        wait_value: u64,
    ) -> Result<Fence<'_>> {
        self.submit_synced(&[(timeline, wait_value)], &[])
    }

    /// Submits the recorded commands and immediately waits for completion using the default
    /// timeout.
    ///
    /// # Errors
    ///
    /// Returns an error if submission fails, the wait times out, or the device is lost.
    pub fn submit_and_wait(&mut self) -> Result<()> {
        self.submit()?.wait()
    }
}
