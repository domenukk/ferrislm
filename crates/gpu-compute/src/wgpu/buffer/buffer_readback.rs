//! Batched and asynchronous host readback operations for [`super::WgpuBuffer`].

use core::{
    future::Future,
    pin::Pin,
    task::{Context, Poll, Waker},
};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Condvar;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};
#[cfg(not(target_arch = "wasm32"))]
use std::time::{Duration, Instant};

use super::{WgpuBuffer, aligned_wgpu_buffer_size};
#[cfg(not(target_arch = "wasm32"))]
use crate::buffer::DeviceBuffer;
use crate::error::DeviceError;

static PENDING_WRITE_BYTES: AtomicU64 = AtomicU64::new(0);

#[cfg(not(target_arch = "wasm32"))]
const PENDING_WRITE_AUTO_FLUSH_BYTES: u64 = 32 * 1024 * 1024;

/// Maximum unretired background `write_buffer` staging batches kept in flight before retiring
/// the oldest batch (`4 * 32 MiB = 128 MiB` ceiling, zero blocking mid-upload stalls during
/// overlapped decode, `L188.C`).
#[cfg(not(target_arch = "wasm32"))]
const MAX_INFLIGHT_WRITE_SUBMISSIONS: usize = 4;

#[cfg(not(target_arch = "wasm32"))]
static INFLIGHT_WRITE_RING: Mutex<(usize, std::collections::VecDeque<::wgpu::SubmissionIndex>)> =
    Mutex::new((0, std::collections::VecDeque::new()));

/// Resets the counter of unsubmitted `queue.write_buffer` staging bytes upon queue submission.
pub(in crate::wgpu) fn reset_pending_write_bytes() {
    PENDING_WRITE_BYTES.store(0, Ordering::Release);
    #[cfg(not(target_arch = "wasm32"))]
    match INFLIGHT_WRITE_RING.lock() {
        Ok(mut guard) => guard.1.clear(),
        Err(poison) => poison.into_inner().1.clear(),
    }
}

#[cfg(not(target_arch = "wasm32"))]
const MAP_ASYNC_POLL_WAIT_STEP: Duration = Duration::from_millis(2);
#[cfg(not(target_arch = "wasm32"))]
const MAP_ASYNC_TOTAL_TIMEOUT: Duration = Duration::from_secs(30);
#[cfg(not(target_arch = "wasm32"))]
const BATCHED_READBACK_MAP_CONTEXT: &str = "wgpu_batched_readback";

/// Synchronously maps a `MAP_READ` buffer slice and waits until the `map_async` callback fires.
///
/// Under multi-threaded access to a shared `::wgpu::Device`, another thread's `device.poll(...)`
/// can drain `UserClosures` and release the internal device lock before invoking callbacks,
/// allowing this thread's `PollType::Wait` to return before our closure writes its result.
/// Synchronizing on a `(Mutex, Condvar)` with bounded `PollType::Poll` fallbacks eliminates
/// that race while preventing indefinite hangs.
#[cfg(not(target_arch = "wasm32"))]
pub(super) fn map_slice_read_blocking(
    device: &::wgpu::Device,
    slice: ::wgpu::BufferSlice<'_>,
    submission_index: ::wgpu::SubmissionIndex,
    context_label: &'static str,
) -> Result<(), DeviceError> {
    let completion = Arc::new((
        Mutex::new(None::<Result<(), ::wgpu::BufferAsyncError>>),
        Condvar::new(),
    ));
    let completion_cb = Arc::clone(&completion);
    slice.map_async(::wgpu::MapMode::Read, move |res| {
        let (lock, cvar) = &*completion_cb;
        let mut guard = lock.lock().unwrap_or_else(|err| {
            tracing::warn!("wgpu buffer mutex poisoned: {err}");
            err.into_inner()
        });
        *guard = Some(res);
        drop(guard);
        cvar.notify_all();
    });

    device
        .poll(::wgpu::PollType::Wait {
            submission_index: Some(submission_index),
            timeout: None,
        })
        .map_err(|e| DeviceError::Backend {
            message: e.to_string(),
        })?;

    let (lock, cvar) = &*completion;
    let start = Instant::now();
    let mut guard = lock.lock().unwrap_or_else(|err| {
        tracing::warn!("wgpu buffer mutex poisoned: {err}");
        err.into_inner()
    });
    loop {
        if let Some(map_res) = guard.take() {
            return map_res.map_err(|e| DeviceError::Backend {
                message: e.to_string(),
            });
        }
        let elapsed = start.elapsed();
        if elapsed >= MAP_ASYNC_TOTAL_TIMEOUT {
            return Err(DeviceError::Backend {
                message: format!(
                    "{context_label}: map_async callback did not complete within {}s after device.poll(Wait)",
                    MAP_ASYNC_TOTAL_TIMEOUT.as_secs()
                ),
            });
        }
        let wait_step = MAP_ASYNC_TOTAL_TIMEOUT
            .saturating_sub(elapsed)
            .min(MAP_ASYNC_POLL_WAIT_STEP);
        let (next_guard, wait_res) = cvar.wait_timeout(guard, wait_step).unwrap_or_else(|err| {
            tracing::warn!("wgpu buffer condvar mutex poisoned: {err}");
            err.into_inner()
        });
        guard = next_guard;
        if guard.is_some() {
            continue;
        }
        if wait_res.timed_out() {
            // Release lock before polling so an inline callback on this thread cannot deadlock.
            drop(guard);
            device
                .poll(::wgpu::PollType::Poll)
                .map_err(|e| DeviceError::Backend {
                    message: e.to_string(),
                })?;
            guard = lock.lock().unwrap_or_else(|err| {
                tracing::warn!("wgpu buffer mutex poisoned: {err}");
                err.into_inner()
            });
        }
    }
}

struct MapAsyncInner {
    result: Option<Result<(), ::wgpu::BufferAsyncError>>,
    waker: Option<Waker>,
}

struct MapAsyncState {
    inner: Mutex<MapAsyncInner>,
}

struct MapAsyncFuture {
    device: crate::wgpu_send_sync::SendSyncWgpu<::wgpu::Device>,
    submission_index: crate::wgpu_send_sync::SendSyncWgpu<::wgpu::SubmissionIndex>,
    state: Arc<MapAsyncState>,
}

impl Future for MapAsyncFuture {
    type Output = Result<(), DeviceError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        {
            let mut inner = self.state.inner.lock().unwrap_or_else(|err| {
                tracing::warn!("wgpu buffer mutex poisoned: {err}");
                err.into_inner()
            });
            if let Some(res) = inner.result.take() {
                return Poll::Ready(res.map_err(|e| DeviceError::Backend {
                    message: e.to_string(),
                }));
            }
            inner.waker = Some(cx.waker().clone());
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Err(e) = self.device.poll(::wgpu::PollType::Wait {
                submission_index: Some(self.submission_index.inner().clone()),
                timeout: None,
            }) {
                return Poll::Ready(Err(DeviceError::Backend {
                    message: e.to_string(),
                }));
            }

            let post_poll_res = self
                .state
                .inner
                .lock()
                .unwrap_or_else(|err| {
                    tracing::warn!("wgpu buffer mutex poisoned: {err}");
                    err.into_inner()
                })
                .result
                .take();
            if let Some(res) = post_poll_res {
                return Poll::Ready(res.map_err(|e| DeviceError::Backend {
                    message: e.to_string(),
                }));
            }
        }

        #[cfg(target_arch = "wasm32")]
        {
            match self.device.poll(::wgpu::PollType::Poll) {
                Ok(status) => {
                    tracing::trace!(
                        ?status,
                        sub_idx = ?self.submission_index,
                        "MapAsyncFuture wasm32 poll"
                    );
                }
                Err(e) => {
                    return Poll::Ready(Err(DeviceError::Backend {
                        message: e.to_string(),
                    }));
                }
            }
        }

        Poll::Pending
    }
}

struct PreparedAsyncReadback {
    staging: crate::wgpu_send_sync::SendSyncWgpu<::wgpu::Buffer>,
    staging_cap: u64,
    len_usize: usize,
    prefix_usize: usize,
    copy_size: u64,
    fut: MapAsyncFuture,
}

impl WgpuBuffer {
    /// Reads multiple `(buffer, offset, dst)` slices in bounded single-submission batches on `WgpuBuffer` (`<= 64 MiB` per batch),
    /// falling back to per-buffer `read_bytes` when buffers belong to another backend or distinct devices.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError`] if any range is out of bounds or GPU readback mapping fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_many_bytes(
        requests: &mut [(&dyn DeviceBuffer, u64, &mut [u8])],
    ) -> Result<(), DeviceError> {
        const MAX_BATCH_STAGING_BYTES: u64 = 64 * 1024 * 1024;

        struct PreparedCopy {
            req_idx: usize,
            aligned_offset: u64,
            prefix_usize: usize,
            copy_size: u64,
            dst_offset: u64,
            dst_usize: usize,
        }

        let mut first_wgpu: Option<&Self> = None;
        let mut all_same_wgpu = true;
        let mut non_empty_indices = Vec::with_capacity(requests.len());

        for (idx, (buf, offset, out)) in requests.iter().enumerate() {
            let len_u64 = u64::try_from(out.len()).map_err(|e| DeviceError::Backend {
                message: e.to_string(),
            })?;
            let end = offset
                .checked_add(len_u64)
                .ok_or_else(|| DeviceError::OutOfBounds {
                    offset: *offset,
                    size: len_u64,
                    buffer_size: buf.size_bytes(),
                })?;
            if end > buf.size_bytes() {
                return Err(DeviceError::OutOfBounds {
                    offset: *offset,
                    size: len_u64,
                    buffer_size: buf.size_bytes(),
                });
            }
            if out.is_empty() {
                continue;
            }
            non_empty_indices.push(idx);
            if let Some(wb) = buf.as_any().downcast_ref::<Self>() {
                if let Some(first) = first_wgpu {
                    if !crate::wgpu_send_sync::SendSyncWgpu::ptr_eq(&wb.device, &first.device) {
                        all_same_wgpu = false;
                    }
                } else {
                    first_wgpu = Some(wb);
                }
            } else {
                all_same_wgpu = false;
            }
        }

        let Some(first) = (if all_same_wgpu { first_wgpu } else { None }) else {
            for (buf, offset, out) in requests {
                if !out.is_empty() {
                    buf.read_bytes(*offset, out)?;
                }
            }
            return Ok(());
        };

        let max_buf_limit = first.device.limits().max_buffer_size;
        let batch_cap = MAX_BATCH_STAGING_BYTES.min(max_buf_limit);

        let mut cursor = 0usize;
        while cursor < non_empty_indices.len() {
            let mut batch: Vec<PreparedCopy> = Vec::new();
            let mut total_staging_bytes = 0u64;

            while let Some(&req_idx) = non_empty_indices.get(cursor) {
                let Some((_, offset, out)) = requests.get(req_idx) else {
                    break;
                };
                let len_u64 = out.len() as u64;
                let aligned_offset = offset & !(::wgpu::COPY_BUFFER_ALIGNMENT - 1);
                let prefix_u64 = offset - aligned_offset;
                let prefix_usize =
                    usize::try_from(prefix_u64).map_err(|e| DeviceError::Backend {
                        message: e.to_string(),
                    })?;
                let copy_size = aligned_wgpu_buffer_size(prefix_u64.saturating_add(len_u64));
                if copy_size > max_buf_limit {
                    break;
                }
                if !batch.is_empty() && total_staging_bytes.saturating_add(copy_size) > batch_cap {
                    break;
                }
                let dst_usize =
                    usize::try_from(total_staging_bytes).map_err(|e| DeviceError::Backend {
                        message: e.to_string(),
                    })?;
                batch.push(PreparedCopy {
                    req_idx,
                    aligned_offset,
                    prefix_usize,
                    copy_size,
                    dst_offset: total_staging_bytes,
                    dst_usize,
                });
                total_staging_bytes = total_staging_bytes.saturating_add(copy_size);
                cursor += 1;
            }

            if batch.is_empty() {
                if let Some(&req_idx) = non_empty_indices.get(cursor)
                    && let Some((buf, offset, out)) = requests.get_mut(req_idx)
                {
                    buf.read_bytes(*offset, out)?;
                }
                cursor += 1;
                continue;
            }

            let staging = first.device.create_buffer(&::wgpu::BufferDescriptor {
                label: Some("wgpu_batched_readback_staging"),
                size: total_staging_bytes,
                usage: ::wgpu::BufferUsages::MAP_READ | ::wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut encoder =
                first
                    .device
                    .create_command_encoder(&::wgpu::CommandEncoderDescriptor {
                        label: Some("wgpu_batched_readback_encoder"),
                    });
            for item in &batch {
                if let Some((buf, _, _)) = requests.get(item.req_idx)
                    && let Some(wb) = buf.as_any().downcast_ref::<Self>()
                {
                    encoder.copy_buffer_to_buffer(
                        wb.raw_buffer(),
                        item.aligned_offset,
                        &staging,
                        item.dst_offset,
                        item.copy_size,
                    );
                }
            }
            let batch_epoch = first.queue_tracker.as_ref().map(|t| t.note_submit());
            let sub_idx = first.queue.submit(Some(encoder.finish()));

            let slice = staging.slice(..total_staging_bytes);
            map_slice_read_blocking(&first.device, slice, sub_idx, BATCHED_READBACK_MAP_CONTEXT)?;
            if let (Some(tracker), Some(epoch)) = (&first.queue_tracker, batch_epoch) {
                tracker.note_completed(epoch);
            }

            {
                let view = slice.get_mapped_range().map_err(|e| DeviceError::Backend {
                    message: e.to_string(),
                })?;
                for item in &batch {
                    if let Some((_, _, out)) = requests.get_mut(item.req_idx) {
                        let src_start = item.dst_usize.saturating_add(item.prefix_usize);
                        let src_end = src_start.saturating_add(out.len());
                        if let Some(sub) = view.get(src_start..src_end) {
                            out.copy_from_slice(sub);
                        }
                    }
                }
            }
            staging.unmap();
        }

        Ok(())
    }

    fn prepare_read_bytes_async(
        &self,
        offset: u64,
        size: u64,
    ) -> Result<Option<PreparedAsyncReadback>, DeviceError> {
        let end = offset.checked_add(size).ok_or(DeviceError::OutOfBounds {
            offset,
            size,
            buffer_size: self.size_bytes,
        })?;

        if end > self.size_bytes {
            return Err(DeviceError::OutOfBounds {
                offset,
                size,
                buffer_size: self.size_bytes,
            });
        }

        let len_usize = usize::try_from(size).map_err(|e| DeviceError::Backend {
            message: e.to_string(),
        })?;

        if len_usize == 0 {
            return Ok(None);
        }

        let aligned_offset = offset & !(::wgpu::COPY_BUFFER_ALIGNMENT - 1);
        let prefix_u64 = offset - aligned_offset;
        let prefix_usize = usize::try_from(prefix_u64).map_err(|e| DeviceError::Backend {
            message: e.to_string(),
        })?;
        let copy_size = aligned_wgpu_buffer_size(prefix_u64.saturating_add(size));

        let (staging, staging_cap) = self.take_or_create_read_staging(copy_size);

        let mut encoder = self
            .device
            .create_command_encoder(&::wgpu::CommandEncoderDescriptor {
                label: Some("wgpu_readback_async_command_encoder"),
            });

        encoder.copy_buffer_to_buffer(self.raw_buffer(), aligned_offset, &staging, 0, copy_size);
        let async_epoch = self.queue_tracker.as_ref().map(|t| t.note_submit());
        let sub_idx = self.queue.submit(Some(encoder.finish()));

        let state = Arc::new(MapAsyncState {
            inner: Mutex::new(MapAsyncInner {
                result: None,
                waker: None,
            }),
        });
        let state_cb = Arc::clone(&state);
        let tracker_cb = self.queue_tracker.clone().zip(async_epoch);

        staging
            .slice(..copy_size)
            .map_async(::wgpu::MapMode::Read, move |res| {
                if res.is_ok()
                    && let Some((tracker, epoch)) = tracker_cb
                {
                    tracker.note_completed(epoch);
                }
                let waker = {
                    let mut inner = state_cb.inner.lock().unwrap_or_else(|err| {
                        tracing::warn!("wgpu buffer mutex poisoned: {err}");
                        err.into_inner()
                    });
                    inner.result = Some(res);
                    inner.waker.take()
                };
                if let Some(w) = waker {
                    w.wake();
                }
            });

        let fut = MapAsyncFuture {
            device: self.device.clone(),
            submission_index: crate::wgpu_send_sync::SendSyncWgpu::new(sub_idx),
            state,
        };
        Ok(Some(PreparedAsyncReadback {
            staging,
            staging_cap,
            len_usize,
            prefix_usize,
            copy_size,
            fut,
        }))
    }

    /// Asynchronously reads `size` bytes starting at `offset` from the GPU buffer.
    ///
    /// Uses `::wgpu::BufferSlice::map_async(::wgpu::MapMode::Read, ...)` and future resolution,
    /// supporting both native and `wasm32` targets without blocking the browser event loop.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::OutOfBounds`] if `offset + size` exceeds buffer size, or
    /// [`DeviceError::Backend`] if mapping or device polling fails.
    pub async fn read_bytes_async(&self, offset: u64, size: u64) -> Result<Vec<u8>, DeviceError> {
        let Some(PreparedAsyncReadback {
            staging,
            staging_cap,
            len_usize,
            prefix_usize,
            copy_size,
            fut,
        }) = self.prepare_read_bytes_async(offset, size)?
        else {
            return Ok(Vec::new());
        };

        fut.await?;

        let mut out = Vec::with_capacity(len_usize);
        {
            let view = staging.slice(..copy_size).get_mapped_range().map_err(|e| {
                DeviceError::Backend {
                    message: e.to_string(),
                }
            })?;
            let slice_end = prefix_usize.saturating_add(len_usize);
            if let Some(sub) = view.get(prefix_usize..slice_end) {
                out.extend_from_slice(sub);
            } else {
                out.extend_from_slice(&view);
            }
        }
        staging.unmap();
        self.return_read_staging(staging, staging_cap);
        Ok(out)
    }

    /// Coalesced two-buffer synchronous readback executing a single `CommandEncoder`, a single
    /// `queue.submit`, and a single `device.poll(Wait)` (`L188.C`).
    ///
    /// Eliminates the `FenceFallback` triple `poll(Wait)` per MoE layer when reading
    /// `router_masks_buf` alongside `router.indices`.
    ///
    /// # Errors
    /// Returns [`DeviceError`] on out-of-bounds offsets, cross-device buffers, or map failure.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_pair_bytes(
        &self,
        first_offset: u64,
        first_out: &mut [u8],
        second: &Self,
        second_offset: u64,
        second_out: &mut [u8],
    ) -> Result<(), DeviceError> {
        if self.device.inner() != second.device.inner() {
            return Err(DeviceError::Backend {
                message: "read_pair_bytes requires both buffers on the same WgpuDevice".to_owned(),
            });
        }
        if first_out.is_empty() {
            return second.read_bytes(second_offset, second_out);
        }
        if second_out.is_empty() {
            return self.read_bytes(first_offset, first_out);
        }
        let align = ::wgpu::COPY_BUFFER_ALIGNMENT;
        let len1 = u64::try_from(first_out.len()).map_err(|e| DeviceError::Backend {
            message: e.to_string(),
        })?;
        let len2 = u64::try_from(second_out.len()).map_err(|e| DeviceError::Backend {
            message: e.to_string(),
        })?;
        if first_offset
            .checked_add(len1)
            .is_none_or(|e| e > self.size_bytes)
        {
            return Err(DeviceError::OutOfBounds {
                offset: first_offset,
                size: len1,
                buffer_size: self.size_bytes,
            });
        }
        if second_offset
            .checked_add(len2)
            .is_none_or(|e| e > second.size_bytes)
        {
            return Err(DeviceError::OutOfBounds {
                offset: second_offset,
                size: len2,
                buffer_size: second.size_bytes,
            });
        }
        #[cfg(target_vendor = "apple")]
        if self.try_read_shared_direct(first_offset, first_out) {
            if second.try_read_shared_direct(second_offset, second_out) {
                return Ok(());
            }
            return second.read_bytes(second_offset, second_out);
        }
        #[cfg(target_vendor = "apple")]
        if second.try_read_shared_direct(second_offset, second_out) {
            return self.read_bytes(first_offset, first_out);
        }
        let src1 = first_offset & !(align - 1);
        let pre1 = first_offset - src1;
        let copy1 = aligned_wgpu_buffer_size(pre1.saturating_add(len1));
        let src2 = second_offset & !(align - 1);
        let pre2 = second_offset - src2;
        let copy2 = aligned_wgpu_buffer_size(pre2.saturating_add(len2));
        let dst2_off = copy1;
        let total_copy = copy1.saturating_add(copy2);

        let (staging, staging_cap) = self.take_or_create_read_staging(total_copy);
        let mut encoder = self
            .device
            .create_command_encoder(&::wgpu::CommandEncoderDescriptor {
                label: Some(super::STAGING_READBACK_BUFFER_LABEL),
            });
        encoder.copy_buffer_to_buffer(self.raw_buffer(), src1, &staging, 0, copy1);
        encoder.copy_buffer_to_buffer(second.raw_buffer(), src2, &staging, dst2_off, copy2);
        reset_pending_write_bytes();
        let pair_epoch = self.queue_tracker.as_ref().map(|t| t.note_submit());
        let sub_idx = self.queue.submit(core::iter::once(encoder.finish()));

        let map_res = (|| -> Result<(), DeviceError> {
            let slice = staging.slice(..total_copy);
            let ready = Arc::new((
                Mutex::new(None::<Result<(), ::wgpu::BufferAsyncError>>),
                Condvar::new(),
            ));
            let ready_cb = Arc::clone(&ready);
            slice.map_async(::wgpu::MapMode::Read, move |status| {
                match ready_cb.0.lock() {
                    Ok(mut slot) => *slot = Some(status),
                    Err(poison) => *poison.into_inner() = Some(status),
                }
                ready_cb.1.notify_one();
            });
            self.device
                .poll(::wgpu::PollType::Wait {
                    submission_index: Some(sub_idx),
                    timeout: None,
                })
                .map_err(|e| DeviceError::Backend {
                    message: e.to_string(),
                })?;
            if let (Some(tracker), Some(epoch)) = (&self.queue_tracker, pair_epoch) {
                tracker.note_completed(epoch);
            }
            let status = ready
                .0
                .lock()
                .map_err(|e| DeviceError::Backend {
                    message: format!("read_pair_bytes map mutex poisoned: {e}"),
                })?
                .take()
                .ok_or_else(|| DeviceError::Backend {
                    message: "read_pair_bytes map_async callback missing after poll(Wait)".into(),
                })?;
            status.map_err(|e| DeviceError::Backend {
                message: e.to_string(),
            })?;
            let view = slice.get_mapped_range().map_err(|e| DeviceError::Backend {
                message: e.to_string(),
            })?;
            let p1 = usize::try_from(pre1).map_err(|e| DeviceError::Backend {
                message: e.to_string(),
            })?;
            let p2 = usize::try_from(dst2_off.saturating_add(pre2)).map_err(|e| {
                DeviceError::Backend {
                    message: e.to_string(),
                }
            })?;
            let sub1 = view
                .get(p1..p1.saturating_add(first_out.len()))
                .ok_or_else(|| DeviceError::Backend {
                    message: "read_pair_bytes first mapped slice out of bounds".to_owned(),
                })?;
            let sub2 = view
                .get(p2..p2.saturating_add(second_out.len()))
                .ok_or_else(|| DeviceError::Backend {
                    message: "read_pair_bytes second mapped slice out of bounds".to_owned(),
                })?;
            first_out.copy_from_slice(sub1);
            second_out.copy_from_slice(sub2);
            Ok(())
        })();
        match map_res {
            Ok(()) => {
                staging.unmap();
                self.return_read_staging(staging, staging_cap);
                Ok(())
            }
            Err(err) => {
                staging.destroy();
                Err(err)
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn record_and_maybe_flush_pending_writes(
        &self,
        written_bytes: u64,
    ) -> Result<(), DeviceError> {
        let prev = PENDING_WRITE_BYTES.fetch_add(written_bytes, Ordering::AcqRel);
        let accumulated = prev.saturating_add(written_bytes);
        if accumulated < PENDING_WRITE_AUTO_FLUSH_BYTES {
            return Ok(());
        }
        // Only the thread that claims the threshold submits the async staging batch.
        if PENDING_WRITE_BYTES
            .compare_exchange(accumulated, 0, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            return Ok(());
        }
        if let Some(tracker) = &self.queue_tracker {
            tracker.note_submit();
        }
        let sub_idx = self.queue.submit(None);
        // Non-blocking poll reclaims already-retired staging belts without stalling IoPool workers
        // or blocking overlapping GPU decode compute (`L188.C`).
        if let Err(err) = self.device.poll(::wgpu::PollType::Poll) {
            tracing::debug!(error = %err, "non-blocking wgpu staging belt poll warning");
        }
        let device_key = self
            .bind_group_cache
            .as_ref()
            .map_or(0usize, |c| Arc::as_ptr(c) as usize);
        let oldest_to_retire = match INFLIGHT_WRITE_RING.lock() {
            Ok(mut ring) => {
                if ring.0 != device_key {
                    ring.0 = device_key;
                    ring.1.clear();
                }
                ring.1.push_back(sub_idx);
                if ring.1.len() > MAX_INFLIGHT_WRITE_SUBMISSIONS {
                    ring.1.pop_front()
                } else {
                    None
                }
            }
            Err(poison) => {
                tracing::warn!("INFLIGHT_WRITE_RING mutex poisoned; resetting staging ring");
                let mut ring = poison.into_inner();
                ring.0 = device_key;
                ring.1.clear();
                None
            }
        };
        if let Some(oldest) = oldest_to_retire {
            self.device
                .poll(::wgpu::PollType::Wait {
                    submission_index: Some(oldest),
                    timeout: None,
                })
                .map_err(|e| DeviceError::Backend {
                    message: e.to_string(),
                })?;
        }
        Ok(())
    }
}
