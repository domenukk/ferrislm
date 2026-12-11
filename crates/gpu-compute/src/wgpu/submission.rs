//! Asynchronous submission handle and GPU execution completion tracking.

use core::{
    fmt,
    future::Future,
    pin::Pin,
    task::{Context, Poll, Waker},
};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicU64, Ordering},
};

use crate::{error::DeviceError, recorder::Submission};

/// Lock-free monotonic queue submission & completion tracker shared across a [`super::WgpuDevice`],
/// its [`super::WgpuBuffer`]s, recorders, replay plans, and [`WgpuSubmission`] handles.
///
/// Allows Apple Silicon UMA `StorageModeShared` buffers to perform zero-copy coherent host reads
/// and writes whenever the queue is provably idle (`completed >= submitted` and no unflushed
/// `queue.write_buffer` staging writes are pending), eliminating per-token Blit command buffers
/// without risking CPU/GPU data races.
#[derive(Debug, Default)]
pub(crate) struct WgpuQueueTracker {
    submitted: AtomicU64,
    completed: AtomicU64,
    pending_write: AtomicU64,
}

impl WgpuQueueTracker {
    /// Creates a fresh idle tracker.
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            submitted: AtomicU64::new(0),
            completed: AtomicU64::new(0),
            pending_write: AtomicU64::new(0),
        }
    }

    /// Records that a staged `queue.write_buffer` write has not yet been flushed and retired by a
    /// completed queue submission.
    #[inline]
    pub(crate) fn note_pending_queue_write(&self) {
        let next_needed = self.submitted.load(Ordering::Acquire).saturating_add(1);
        self.pending_write.fetch_max(next_needed, Ordering::AcqRel);
    }

    /// Records a new `queue.submit(...)` and returns its monotonic generation token.
    #[inline]
    pub(crate) fn note_submit(&self) -> u64 {
        self.submitted
            .fetch_add(1, Ordering::AcqRel)
            .saturating_add(1)
    }

    /// Records that submission `epoch` (and therefore all earlier queue work & pending writes) has
    /// completed on the GPU.
    #[inline]
    pub(crate) fn note_completed(&self, epoch: u64) {
        self.completed.fetch_max(epoch, Ordering::AcqRel);
    }

    /// Returns `true` iff every submitted command buffer and every staged `queue.write_buffer`
    /// write on this device has completed on the GPU.
    #[cfg(target_vendor = "apple")]
    #[inline]
    #[must_use]
    pub(crate) fn is_idle(&self) -> bool {
        let comp = self.completed.load(Ordering::Acquire);
        let sub = self.submitted.load(Ordering::Acquire);
        let pwg = self.pending_write.load(Ordering::Acquire);
        comp >= sub && comp >= pwg
    }
}

struct SubmissionWaiterState {
    completed: Arc<AtomicBool>,
    queue_tracker: Option<(Arc<WgpuQueueTracker>, u64)>,
    waker: Mutex<Option<Waker>>,
}

struct SubmissionWaitFuture {
    device: crate::wgpu_send_sync::SendSyncWgpu<::wgpu::Device>,
    submission_index: crate::wgpu_send_sync::SendSyncWgpu<::wgpu::SubmissionIndex>,
    state: Arc<SubmissionWaiterState>,
    #[cfg(target_arch = "wasm32")]
    fence_buffer: Option<crate::wgpu_send_sync::SendSyncWgpu<::wgpu::Buffer>>,
}

impl Future for SubmissionWaitFuture {
    type Output = Result<(), DeviceError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        if self.state.completed.load(Ordering::Acquire) {
            if let Some((ref tracker, epoch)) = self.state.queue_tracker {
                tracker.note_completed(epoch);
            }
            #[cfg(target_arch = "wasm32")]
            if let Some(buf) = &self.fence_buffer {
                buf.unmap();
            }
            return Poll::Ready(Ok(()));
        }

        *self.state.waker.lock().unwrap_or_else(|err| {
            tracing::warn!("wgpu submission waker mutex poisoned: {err}");
            err.into_inner()
        }) = Some(cx.waker().clone());

        if self.state.completed.load(Ordering::Acquire) {
            if let Some((ref tracker, epoch)) = self.state.queue_tracker {
                tracker.note_completed(epoch);
            }
            #[cfg(target_arch = "wasm32")]
            if let Some(buf) = &self.fence_buffer {
                buf.unmap();
            }
            return Poll::Ready(Ok(()));
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            match self.device.poll(::wgpu::PollType::Wait {
                submission_index: Some(self.submission_index.inner().clone()),
                timeout: None,
            }) {
                Ok(status) => {
                    tracing::trace!(?status, "SubmissionWaitFuture native poll completed");
                    self.state.completed.store(true, Ordering::Release);
                    if let Some((ref tracker, epoch)) = self.state.queue_tracker {
                        tracker.note_completed(epoch);
                    }
                    Poll::Ready(Ok(()))
                }
                Err(e) => Poll::Ready(Err(DeviceError::ExecutionFailed {
                    reason: e.to_string(),
                })),
            }
        }

        #[cfg(target_arch = "wasm32")]
        {
            match self.device.poll(::wgpu::PollType::Poll) {
                Ok(status) => {
                    tracing::trace!(
                        ?status,
                        sub_idx = ?self.submission_index,
                        "SubmissionWaitFuture wasm32 poll"
                    );
                    Poll::Pending
                }
                Err(e) => Poll::Ready(Err(DeviceError::ExecutionFailed {
                    reason: e.to_string(),
                })),
            }
        }
    }
}

/// Handle representing an in-flight command buffer submission on the WGPU device.
pub struct WgpuSubmission {
    device: crate::wgpu_send_sync::SendSyncWgpu<::wgpu::Device>,
    queue: Option<crate::wgpu_send_sync::SendSyncWgpu<::wgpu::Queue>>,
    submission_index: crate::wgpu_send_sync::SendSyncWgpu<::wgpu::SubmissionIndex>,
    additional_submissions: Vec<crate::wgpu_send_sync::SendSyncWgpu<::wgpu::SubmissionIndex>>,
    completed: Arc<AtomicBool>,
    queue_tracker: Option<(Arc<WgpuQueueTracker>, u64)>,
    timestamp_readback: Option<super::recorder::timestamps::WgpuTimestampReadback>,
    recycled_recorder: Option<Box<dyn crate::recorder::CommandRecorder>>,
    last_error: Option<Arc<Mutex<Option<String>>>>,
}

impl fmt::Debug for WgpuSubmission {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WgpuSubmission")
            .field("submission_index", &self.submission_index)
            .field(
                "additional_submissions_count",
                &self.additional_submissions.len(),
            )
            .field("completed", &self.completed.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl WgpuSubmission {
    /// Creates a new submission handle.
    #[must_use]
    pub fn new(device: Arc<::wgpu::Device>, submission_index: ::wgpu::SubmissionIndex) -> Self {
        Self {
            device: crate::wgpu_send_sync::SendSyncWgpu::from_arc(device),
            queue: None,
            submission_index: crate::wgpu_send_sync::SendSyncWgpu::new(submission_index),
            additional_submissions: Vec::new(),
            completed: Arc::new(AtomicBool::new(false)),
            queue_tracker: None,
            timestamp_readback: None,
            recycled_recorder: None,
            last_error: None,
        }
    }

    /// Creates a submission handle wired to an optional `::wgpu::Queue` for lazy completion tracking.
    #[must_use]
    pub fn new_with_queue(
        device: Arc<::wgpu::Device>,
        queue: Arc<::wgpu::Queue>,
        submission_index: ::wgpu::SubmissionIndex,
    ) -> Self {
        Self {
            device: crate::wgpu_send_sync::SendSyncWgpu::from_arc(device),
            queue: Some(crate::wgpu_send_sync::SendSyncWgpu::from_arc(queue)),
            submission_index: crate::wgpu_send_sync::SendSyncWgpu::new(submission_index),
            additional_submissions: Vec::new(),
            completed: Arc::new(AtomicBool::new(false)),
            queue_tracker: None,
            timestamp_readback: None,
            recycled_recorder: None,
            last_error: None,
        }
    }

    /// Attaches resolved GPU timestamp query readback state to this submission.
    #[must_use]
    pub(crate) fn with_timestamp_readback(
        mut self,
        timestamp_readback: Option<super::recorder::timestamps::WgpuTimestampReadback>,
    ) -> Self {
        self.timestamp_readback = timestamp_readback;
        self
    }

    /// Attaches the owning device's queue completion tracker and submission generation token.
    #[must_use]
    pub(crate) fn with_queue_tracker(
        mut self,
        queue_tracker: Option<(Arc<WgpuQueueTracker>, u64)>,
    ) -> Self {
        self.queue_tracker = queue_tracker;
        self
    }

    #[inline]
    fn mark_completed(&self) {
        self.completed.store(true, Ordering::Release);
        if let Some((ref tracker, epoch)) = self.queue_tracker {
            tracker.note_completed(epoch);
        }
    }

    /// Attaches additional intermediate submission indices produced by chunked execution.
    #[must_use]
    pub fn with_additional_submissions(mut self, indices: Vec<::wgpu::SubmissionIndex>) -> Self {
        self.additional_submissions = indices
            .into_iter()
            .map(crate::wgpu_send_sync::SendSyncWgpu::new)
            .collect();
        self
    }

    /// Returns the count of intermediate submissions produced prior to the final command buffer.
    #[must_use]
    pub const fn additional_submission_count(&self) -> usize {
        self.additional_submissions.len()
    }

    /// Attaches device-level uncaptured error tracking to enrich poll failures.
    #[must_use]
    pub fn with_last_error(mut self, last_error: Option<Arc<Mutex<Option<String>>>>) -> Self {
        self.last_error = last_error;
        self
    }

    /// Attaches a cleared command recorder to be returned by [`Submission::recycle`], preserving
    /// its pre-grown operation buffer across submissions with zero heap reallocations.
    #[must_use]
    pub fn with_recycled_recorder(
        mut self,
        recorder: Box<dyn crate::recorder::CommandRecorder>,
    ) -> Self {
        self.recycled_recorder = Some(recorder);
        self
    }

    /// Registers a completion callback on `queue` via `on_submitted_work_done` that marks this submission complete.
    pub fn register_queue_callback(&self, queue: &::wgpu::Queue) {
        let completed_cb = Arc::clone(&self.completed);
        let tracker_cb = self.queue_tracker.clone();
        queue.on_submitted_work_done(move || {
            completed_cb.store(true, Ordering::Release);
            if let Some((ref tracker, epoch)) = tracker_cb {
                tracker.note_completed(epoch);
            }
        });
    }

    /// Returns a reference to the underlying [`::wgpu::Device`].
    #[must_use]
    pub const fn raw_device(&self) -> &::wgpu::Device {
        self.device.inner()
    }

    /// Returns a reference to the underlying [`::wgpu::SubmissionIndex`].
    #[must_use]
    pub const fn submission_index(&self) -> &::wgpu::SubmissionIndex {
        self.submission_index.inner()
    }

    /// Asynchronously waits for submitted work completion using `on_submitted_work_done` on the provided queue.
    ///
    /// # Errors
    /// Returns [`DeviceError::ExecutionFailed`] if device polling fails.
    pub fn wait_with_queue_async(
        &self,
        queue: &::wgpu::Queue,
    ) -> impl Future<Output = Result<(), DeviceError>> + Send + use<> {
        let already_completed = self.completed.load(Ordering::Acquire);
        if already_completed && let Some((ref tracker, epoch)) = self.queue_tracker {
            tracker.note_completed(epoch);
        }
        let state = Arc::new(SubmissionWaiterState {
            completed: Arc::clone(&self.completed),
            queue_tracker: self.queue_tracker.clone(),
            waker: Mutex::new(None),
        });
        if !already_completed {
            let state_cb = Arc::clone(&state);
            queue.on_submitted_work_done(move || {
                state_cb.completed.store(true, Ordering::Release);
                if let Some((ref tracker, epoch)) = state_cb.queue_tracker {
                    tracker.note_completed(epoch);
                }
                let waker = state_cb
                    .waker
                    .lock()
                    .unwrap_or_else(|err| {
                        tracing::warn!("wgpu submission waker mutex poisoned: {err}");
                        err.into_inner()
                    })
                    .take();
                if let Some(w) = waker {
                    w.wake();
                }
            });
        }
        let device = self.device.clone();
        let submission_index = self.submission_index.clone();
        async move {
            if already_completed {
                return Ok(());
            }
            SubmissionWaitFuture {
                device,
                submission_index,
                state,
                #[cfg(target_arch = "wasm32")]
                fence_buffer: None,
            }
            .await
        }
    }

    /// Asynchronously waits for submitted work to complete on the GPU.
    ///
    /// Uses `on_submitted_work_done` if a queue is attached, or WebGPU `mapAsync` fence / `PollType::Wait` otherwise.
    ///
    /// # Errors
    /// Returns [`DeviceError::ExecutionFailed`] if execution or polling fails.
    pub async fn wait_async(&self) -> Result<(), DeviceError> {
        if self.completed.load(Ordering::Acquire) {
            self.mark_completed();
            return Ok(());
        }
        if let Some(queue) = &self.queue {
            return self.wait_with_queue_async(queue).await;
        }
        let state = Arc::new(SubmissionWaiterState {
            completed: Arc::clone(&self.completed),
            queue_tracker: self.queue_tracker.clone(),
            waker: Mutex::new(None),
        });
        #[cfg(target_arch = "wasm32")]
        let fence_buffer = {
            let buf = self.device.create_buffer(&::wgpu::BufferDescriptor {
                label: Some("wgpu_submission_fence_buffer"),
                size: 4,
                usage: ::wgpu::BufferUsages::MAP_READ | ::wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let state_cb = Arc::clone(&state);
            buf.slice(..).map_async(::wgpu::MapMode::Read, move |res| {
                if let Err(err) = res {
                    tracing::warn!(error = %err, "submission fence map_async failed");
                }
                state_cb.completed.store(true, Ordering::Release);
                if let Some((ref tracker, epoch)) = state_cb.queue_tracker {
                    tracker.note_completed(epoch);
                }
                let waker = state_cb
                    .waker
                    .lock()
                    .unwrap_or_else(|err| {
                        tracing::warn!("wgpu submission waker mutex poisoned: {err}");
                        err.into_inner()
                    })
                    .take();
                if let Some(w) = waker {
                    w.wake();
                }
            });
            Some(crate::wgpu_send_sync::SendSyncWgpu::new(buf))
        };

        SubmissionWaitFuture {
            device: self.device.clone(),
            submission_index: self.submission_index.clone(),
            state,
            #[cfg(target_arch = "wasm32")]
            fence_buffer,
        }
        .await
    }
}

impl Submission for WgpuSubmission {
    fn wait(&mut self) -> Result<(), DeviceError> {
        if self.completed.load(Ordering::Acquire) {
            self.mark_completed();
            return Ok(());
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            let status = self
                .device
                .poll(::wgpu::PollType::Wait {
                    submission_index: Some(self.submission_index.inner().clone()),
                    timeout: None,
                })
                .map_err(|e| {
                    let detail = self.last_error.as_ref().and_then(|err_mutex| {
                        err_mutex
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .clone()
                    });
                    let reason = match detail {
                        Some(msg) if !msg.is_empty() => {
                            format!("{e} (uncaptured WGPU error: {msg})")
                        }
                        _ => e.to_string(),
                    };
                    DeviceError::ExecutionFailed { reason }
                })?;
            tracing::trace!(?status, "WgpuSubmission::wait completed");
            self.mark_completed();
            Ok(())
        }

        #[cfg(target_arch = "wasm32")]
        {
            let status = self.device.poll(::wgpu::PollType::Poll).map_err(|e| {
                DeviceError::ExecutionFailed {
                    reason: e.to_string(),
                }
            })?;
            tracing::trace!(?status, "WgpuSubmission::wait wasm32 non-blocking poll");
            Self::validate_wasm32_sync_wait(self.completed.load(Ordering::Acquire))
        }
    }

    fn is_complete(&self) -> Result<bool, DeviceError> {
        if self.completed.load(Ordering::Acquire) {
            self.mark_completed();
            return Ok(true);
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            let status =
                self.device
                    .poll(::wgpu::PollType::Poll)
                    .map_err(|e| DeviceError::Backend {
                        message: e.to_string(),
                    })?;
            if status.is_queue_empty() {
                self.mark_completed();
                return Ok(true);
            }
            Ok(false)
        }

        #[cfg(target_arch = "wasm32")]
        {
            let status =
                self.device
                    .poll(::wgpu::PollType::Poll)
                    .map_err(|e| DeviceError::Backend {
                        message: e.to_string(),
                    })?;
            tracing::trace!(?status, "WgpuSubmission::is_complete wasm32 poll");
            Ok(self.completed.load(Ordering::Acquire))
        }
    }

    fn recycle(
        mut self: Box<Self>,
    ) -> Result<Option<Box<dyn crate::recorder::CommandRecorder>>, DeviceError> {
        Ok(self.recycled_recorder.take())
    }

    fn timestamp_results_ms(&self) -> Result<Vec<(String, f64)>, DeviceError> {
        match &self.timestamp_readback {
            Some(ts) => ts.read_results_ms(),
            None => Ok(Vec::new()),
        }
    }
}

impl WgpuSubmission {
    /// Validates synchronous `wait` semantics on `wasm32`, returning `Ok()` only if the
    /// submission was already resolved via `wait_async` or `on_submitted_work_done`, and
    /// failing loudly with [`DeviceError::Unsupported`] otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Unsupported`] when `completed` is `false`.
    pub fn validate_wasm32_sync_wait(completed: bool) -> Result<(), DeviceError> {
        if completed {
            Ok(())
        } else {
            Err(DeviceError::Unsupported(
                "synchronous WgpuSubmission::wait() is unsupported on wasm32 when not pre-resolved; use wait_async(), enqueue_read(), or poll_read()"
                    .to_owned(),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wasm32_sync_wait_fails_loudly_with_unsupported_when_unresolved() {
        let err = WgpuSubmission::validate_wasm32_sync_wait(false)
            .expect_err("unresolved wasm32 wait must fail loudly");
        assert!(
            matches!(err, DeviceError::Unsupported(_)),
            "expected DeviceError::Unsupported, got {err:?}"
        );
        assert!(
            WgpuSubmission::validate_wasm32_sync_wait(true).is_ok(),
            "pre-resolved wasm32 wait must succeed"
        );
    }
}
