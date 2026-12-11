//! Pass-boundary `wgpu::QuerySet` GPU timestamp profiling for [`super::WgpuCommandRecorder`].
//!
//! Uses only standard WebGPU `wgpu::Features::TIMESTAMP_QUERY` (`ComputePassTimestampWrites`),
//! making per-stage GPU profiling work portably across Apple Metal (macOS & iOS), Vulkan, and
//! DX12 with zero allocations or pass splits when no timestamps are recorded.

use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Mutex;

use crate::error::DeviceError;
#[cfg(not(target_arch = "wasm32"))]
use crate::wgpu_send_sync::SendSyncWgpu;

#[cfg(not(target_arch = "wasm32"))]
const TIMESTAMP_QUERY_STRIDE_BYTES: u64 = 8;
#[cfg(not(target_arch = "wasm32"))]
const NS_TO_MS: f64 = 1.0e-6;

/// Resolved GPU timestamp query metadata retained on a [`crate::wgpu::submission::WgpuSubmission`]
/// so [`crate::recorder::Submission::timestamp_results_ms`] can read back exact per-label ms.
#[derive(Debug)]
pub(crate) struct WgpuTimestampReadback {
    #[cfg(not(target_arch = "wasm32"))]
    device: SendSyncWgpu<::wgpu::Device>,
    #[cfg(not(target_arch = "wasm32"))]
    readback_buf: Option<SendSyncWgpu<::wgpu::Buffer>>,
    labels: Vec<String>,
    #[cfg(not(target_arch = "wasm32"))]
    logical_to_hw_slot: Vec<Option<u32>>,
    #[cfg(not(target_arch = "wasm32"))]
    used_hw_slots: u32,
    #[cfg(not(target_arch = "wasm32"))]
    timestamp_period_ns: f32,
}

impl WgpuTimestampReadback {
    /// Reads back resolved GPU timestamps in milliseconds, paired with their recorded labels.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError`] if mapping or polling the timestamp readback buffer fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn read_results_ms(&self) -> Result<Vec<(String, f64)>, DeviceError> {
        let Some(ref readback_buf) = self.readback_buf else {
            return Ok(self.labels.iter().map(|l| (l.clone(), 0.0)).collect());
        };
        if self.used_hw_slots == 0 {
            return Ok(self.labels.iter().map(|l| (l.clone(), 0.0)).collect());
        }
        let byte_len = u64::from(self.used_hw_slots).saturating_mul(TIMESTAMP_QUERY_STRIDE_BYTES);
        let slice = readback_buf.slice(..byte_len);
        let map_status: Arc<Mutex<Option<Result<(), ::wgpu::BufferAsyncError>>>> =
            Arc::new(Mutex::new(None));
        let status_cb = Arc::clone(&map_status);
        slice.map_async(::wgpu::MapMode::Read, move |res| {
            let mut guard = status_cb
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *guard = Some(res);
        });
        self.device
            .poll(::wgpu::PollType::wait_indefinitely())
            .map_err(|err| DeviceError::ExecutionFailed {
                reason: format!("wgpu timestamp readback poll failed: {err}"),
            })?;
        let map_res = map_status
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        match map_res {
            Some(Ok(())) => {}
            Some(Err(err)) => {
                return Err(DeviceError::ExecutionFailed {
                    reason: format!("wgpu timestamp buffer map failed: {err}"),
                });
            }
            None => {
                return Err(DeviceError::ExecutionFailed {
                    reason: "wgpu timestamp buffer map callback did not fire".to_owned(),
                });
            }
        }
        let ticks: Vec<u64> = {
            let view = slice
                .get_mapped_range()
                .map_err(|err| DeviceError::ExecutionFailed {
                    reason: format!("wgpu timestamp mapped range failed: {err}"),
                })?;
            view.as_chunks::<8>()
                .0
                .iter()
                .copied()
                .map(u64::from_le_bytes)
                .collect()
        };
        readback_buf.unmap();

        let Some(&base) = ticks.first() else {
            return Ok(Vec::new());
        };
        let period_ms = f64::from(self.timestamp_period_ns) * NS_TO_MS;
        let mut out = Vec::with_capacity(self.labels.len());
        for (idx, label) in self.labels.iter().enumerate() {
            let ms = self
                .logical_to_hw_slot
                .get(idx)
                .copied()
                .flatten()
                .and_then(|slot| ticks.get(slot as usize).copied())
                .map_or(0.0, |t| {
                    let rel = t.saturating_sub(base);
                    let [b0, b1, b2, b3, b4, b5, b6, b7] = rel.to_le_bytes();
                    let lo = f64::from(u32::from_le_bytes([b0, b1, b2, b3]));
                    let hi = f64::from(u32::from_le_bytes([b4, b5, b6, b7]));
                    hi.mul_add(4_294_967_296.0, lo) * period_ms
                });
            out.push((label.clone(), ms));
        }
        Ok(out)
    }

    /// Timestamp readback is disabled on `wasm32` (sync wait unsupported).
    ///
    /// # Errors
    ///
    /// Always returns [`DeviceError::UnsupportedFeature`] on `wasm32`.
    #[cfg(target_arch = "wasm32")]
    pub(crate) fn read_results_ms(&self) -> Result<Vec<(String, f64)>, DeviceError> {
        tracing::debug!(
            label_count = self.labels.len(),
            "wgpu timestamp readback is unsupported on wasm32"
        );
        Err(DeviceError::UnsupportedFeature {
            feature: "timestamp queries",
        })
    }
}

/// Active pass-boundary timestamp query allocator used during [`super::metal_exec::encode_recorded_ops_stream`].
pub(super) struct WgpuTimestampPassTracker {
    query_set: ::wgpu::QuerySet,
    capacity: u32,
    next_slot: u32,
    labels: Vec<String>,
    logical_to_hw_slot: Vec<Option<u32>>,
    pending_pre_pass: Vec<u32>,
    open_pass_end_slot: Option<u32>,
    last_closed_end_slot: Option<u32>,
}

impl WgpuTimestampPassTracker {
    /// Creates a new tracker when `labels` is non-empty, sizing the `QuerySet` for `max_passes`.
    pub(super) fn new(device: &::wgpu::Device, labels: Vec<String>, max_passes: usize) -> Self {
        let capacity = u32::try_from(max_passes.saturating_mul(2))
            .map_or(::wgpu::QUERY_SET_MAX_QUERIES, |v| {
                v.clamp(2, ::wgpu::QUERY_SET_MAX_QUERIES)
            });
        let query_set = device.create_query_set(&::wgpu::QuerySetDescriptor {
            label: Some("wgpu_decode_timestamp_queries"),
            ty: ::wgpu::QueryType::Timestamp,
            count: capacity,
        });
        let count = labels.len();
        Self {
            query_set,
            capacity,
            next_slot: 0,
            labels,
            logical_to_hw_slot: vec![None; count],
            pending_pre_pass: Vec::new(),
            open_pass_end_slot: None,
            last_closed_end_slot: None,
        }
    }

    /// Allocates a `(begin, end)` timestamp query pair for an opening compute pass and binds any
    /// pending pre-pass logical timestamps to `begin`.
    pub(super) fn begin_pass_writes(&mut self) -> Option<::wgpu::ComputePassTimestampWrites<'_>> {
        if self.next_slot.saturating_add(2) > self.capacity {
            self.open_pass_end_slot = None;
            return None;
        }
        let begin_slot = self.next_slot;
        let end_slot = self.next_slot + 1;
        self.next_slot += 2;
        for logical in self.pending_pre_pass.drain(..) {
            if let Some(entry) = self.logical_to_hw_slot.get_mut(logical as usize) {
                *entry = Some(begin_slot);
            }
        }
        self.open_pass_end_slot = Some(end_slot);
        Some(::wgpu::ComputePassTimestampWrites {
            query_set: &self.query_set,
            beginning_of_pass_write_index: Some(begin_slot),
            end_of_pass_write_index: Some(end_slot),
        })
    }

    /// Marks the currently open compute pass closed, preserving its end-of-pass hardware slot.
    pub(super) const fn on_pass_closed(&mut self) {
        if let Some(end_slot) = self.open_pass_end_slot.take() {
            self.last_closed_end_slot = Some(end_slot);
        }
    }

    /// Records logical timestamp `logical_idx`; `pass_was_open` must be `true` iff a compute pass
    /// was just closed immediately prior to calling this method.
    pub(super) fn on_timestamp(&mut self, logical_idx: u32, pass_was_open: bool) {
        if pass_was_open {
            if let Some(entry) = self.logical_to_hw_slot.get_mut(logical_idx as usize) {
                *entry = self.last_closed_end_slot;
            }
        } else {
            self.pending_pre_pass.push(logical_idx);
        }
    }

    /// Resolves all written hardware queries into a host-readable staging buffer on `encoder`.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn finish(
        mut self,
        device: &Arc<::wgpu::Device>,
        encoder: &mut ::wgpu::CommandEncoder,
        timestamp_period_ns: f32,
    ) -> WgpuTimestampReadback {
        for logical in self.pending_pre_pass.drain(..) {
            if let Some(entry) = self.logical_to_hw_slot.get_mut(logical as usize) {
                *entry = self.last_closed_end_slot;
            }
        }
        let used = self.next_slot;
        let readback_buf = if used > 0 {
            let byte_len = u64::from(used).saturating_mul(TIMESTAMP_QUERY_STRIDE_BYTES);
            let resolve_buf = device.create_buffer(&::wgpu::BufferDescriptor {
                label: Some("wgpu_timestamp_resolve"),
                size: byte_len,
                usage: ::wgpu::BufferUsages::QUERY_RESOLVE | ::wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let readback = device.create_buffer(&::wgpu::BufferDescriptor {
                label: Some("wgpu_timestamp_readback"),
                size: byte_len,
                usage: ::wgpu::BufferUsages::COPY_DST | ::wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            encoder.resolve_query_set(&self.query_set, 0..used, &resolve_buf, 0);
            encoder.copy_buffer_to_buffer(&resolve_buf, 0, &readback, 0, byte_len);
            Some(SendSyncWgpu::new(readback))
        } else {
            None
        };
        WgpuTimestampReadback {
            device: SendSyncWgpu::from_arc(Arc::clone(device)),
            readback_buf,
            labels: self.labels,
            logical_to_hw_slot: self.logical_to_hw_slot,
            used_hw_slots: used,
            timestamp_period_ns,
        }
    }

    /// Returns an empty readback handle on `wasm32` where synchronous timestamp polling is unsupported.
    #[cfg(target_arch = "wasm32")]
    pub(super) fn finish(
        self,
        _device: &Arc<::wgpu::Device>,
        _encoder: &mut ::wgpu::CommandEncoder,
        _timestamp_period_ns: f32,
    ) -> WgpuTimestampReadback {
        WgpuTimestampReadback {
            labels: self.labels,
        }
    }
}
