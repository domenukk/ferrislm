//! Structured GPU dispatch tracing and barrier hazard auditing (`docs/design/conformance_and_benchmarks.md` §9.10, I4 & I5).

use serde::{Deserialize, Serialize};

use crate::vulkan::BindingType;

/// Detailed record of a resource bound to a kernel dispatch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BindingTraceRecord {
    /// Zero-based binding index in descriptor set.
    pub binding_index: u32,
    /// Descriptor type (Storage or Uniform).
    pub binding_type: BindingType,
    /// Underlying Vulkan buffer handle as raw u64.
    pub buffer_handle: u64,
    /// Byte offset within the Vulkan buffer.
    pub offset_bytes: u64,
    /// Size of bound range in bytes.
    pub size_bytes: u64,
    /// Whether this binding is written to during execution.
    pub is_write: bool,
}

/// Structured record of an individual compute kernel dispatch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DispatchTraceRecord {
    /// Unique kernel identifier or entry point name.
    pub kernel_name: String,
    /// 3-D workgroup grid dimensions `[x, y, z]`.
    pub grid: [u32; 3],
    /// Raw push constant bytes.
    pub push_constants: Vec<u8>,
    /// Bound buffers and ranges.
    pub bindings: Vec<BindingTraceRecord>,
    /// Raw `vk::Pipeline` handle actually bound for this dispatch (`0` when unknown).
    ///
    /// `kernel_name` is not unique: several specializations of one shader (row lanes, `Scalar`,
    /// subgroup width, register caching) share a [`crate::KernelId`]. Consumers that re-bind a
    /// recorded dispatch (secondary-buffer decode replay) must match on this handle.
    #[serde(default)]
    pub pipeline_handle: u64,
}

/// An event recorded during command list execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TraceEvent {
    /// Compute kernel dispatch.
    Dispatch(DispatchTraceRecord),
    /// Explicit compute memory barrier.
    ComputeBarrier,
    /// Buffer-to-buffer memory copy.
    BufferCopy {
        /// Source Vulkan buffer handle.
        src_handle: u64,
        /// Source byte offset.
        src_offset_bytes: u64,
        /// Destination Vulkan buffer handle.
        dst_handle: u64,
        /// Destination byte offset.
        dst_offset_bytes: u64,
        /// Number of bytes copied.
        size_bytes: u64,
    },
}

/// Barrier hazard audit failure describing a read-after-write hazard without an intervening barrier.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error(
    "Hazard detected without barrier: '{writer}' wrote range [{range_start}..{range_end}] on buffer {buffer_handle:#x}, followed by '{reader}' without compute barrier"
)]
pub struct BarrierAuditError {
    /// Name of the earlier dispatch that wrote the buffer range.
    pub writer: String,
    /// Name of the subsequent dispatch that accessed the overlapping buffer range.
    pub reader: String,
    /// Raw Vulkan buffer handle.
    pub buffer_handle: u64,
    /// Start byte of overlapping range.
    pub range_start: u64,
    /// End byte of overlapping range.
    pub range_end: u64,
}

/// Full structured execution trace of a recorded GPU command list.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DispatchTrace {
    /// Sequence of recorded dispatch, barrier, and copy events.
    pub events: Vec<TraceEvent>,
}

impl DispatchTrace {
    /// Create a new empty dispatch trace.
    #[must_use]
    pub const fn new() -> Self {
        Self { events: Vec::new() }
    }

    /// Record a kernel dispatch event.
    pub fn record_dispatch(
        &mut self,
        kernel_name: String,
        grid: [u32; 3],
        push_constants: &[u8],
        bindings: &[&dyn crate::vulkan::Binding],
    ) {
        self.record_dispatch_with_access(kernel_name, grid, push_constants, bindings, |idx| {
            bindings
                .get(idx)
                .is_some_and(|b| b.binding_type() == BindingType::Storage)
        });
    }

    /// Tags the most recent dispatch event with the raw `vk::Pipeline` handle it bound.
    pub fn set_last_dispatch_pipeline(&mut self, pipeline_handle: u64) {
        if let Some(TraceEvent::Dispatch(record)) = self.events.last_mut() {
            record.pipeline_handle = pipeline_handle;
        }
    }

    /// Record a kernel dispatch event with explicit per-binding write access predicate.
    pub fn record_dispatch_with_access(
        &mut self,
        kernel_name: String,
        grid: [u32; 3],
        push_constants: &[u8],
        bindings: &[&dyn crate::vulkan::Binding],
        is_write_fn: impl Fn(usize) -> bool,
    ) {
        let mut binding_records = Vec::with_capacity(bindings.len());
        for (idx, b) in bindings.iter().enumerate() {
            let idx_u32 = match u32::try_from(idx) {
                Ok(i) => i,
                Err(err) => {
                    tracing::trace!(error = %err, "Binding index exceeds u32");
                    u32::MAX
                }
            };
            binding_records.push(BindingTraceRecord {
                binding_index: idx_u32,
                binding_type: b.binding_type(),
                buffer_handle: ash::vk::Handle::as_raw(b.raw_buffer()),
                offset_bytes: b.offset_bytes(),
                size_bytes: b.size_bytes(),
                is_write: is_write_fn(idx),
            });
        }
        self.events.push(TraceEvent::Dispatch(DispatchTraceRecord {
            kernel_name,
            grid,
            push_constants: push_constants.to_vec(),
            bindings: binding_records,
            pipeline_handle: 0,
        }));
    }

    /// Record an explicit compute barrier event.
    pub fn record_barrier(&mut self) {
        self.events.push(TraceEvent::ComputeBarrier);
    }

    /// Record a buffer memory copy event.
    pub fn record_copy(
        &mut self,
        src_handle: u64,
        src_offset_bytes: u64,
        dst_handle: u64,
        dst_offset_bytes: u64,
        size_bytes: u64,
    ) {
        self.events.push(TraceEvent::BufferCopy {
            src_handle,
            src_offset_bytes,
            dst_handle,
            dst_offset_bytes,
            size_bytes,
        });
    }

    /// Number of recorded trace events.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.events.len()
    }

    /// Returns `true` if no events have been recorded.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    /// Number of kernel dispatches in the trace.
    #[must_use]
    pub fn dispatch_count(&self) -> usize {
        self.events
            .iter()
            .filter(|e| matches!(e, TraceEvent::Dispatch(_)))
            .count()
    }

    /// Number of compute barriers in the trace.
    #[must_use]
    pub fn barrier_count(&self) -> usize {
        self.events
            .iter()
            .filter(|e| matches!(e, TraceEvent::ComputeBarrier))
            .count()
    }

    /// Export the trace to machine-diffable JSON format (`docs/design/conformance_and_benchmarks.md` §9.10).
    ///
    /// # Errors
    /// Returns [`serde_json::Error`] if serialization fails.
    pub fn export_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    /// Audit the trace to verify that every read-after-write hazard between dispatches
    /// is separated by an explicit compute barrier (I5 / L13.58).
    ///
    /// # Errors
    /// Returns [`BarrierAuditError`] if an unbarriered memory dependency is detected.
    pub fn audit_barriers(&self) -> Result<(), BarrierAuditError> {
        let mut unbarriered_writes: Vec<(u64, u64, u64, String)> = Vec::new();

        for event in &self.events {
            match event {
                TraceEvent::ComputeBarrier => {
                    unbarriered_writes.clear();
                }
                TraceEvent::Dispatch(dispatch) => {
                    for b in &dispatch.bindings {
                        let b_start = b.offset_bytes;
                        let b_end = b.offset_bytes.saturating_add(b.size_bytes);
                        for &(w_handle, w_start, w_end, ref w_kernel) in &unbarriered_writes {
                            if w_handle == b.buffer_handle && b_start < w_end && w_start < b_end {
                                return Err(BarrierAuditError {
                                    writer: w_kernel.clone(),
                                    reader: dispatch.kernel_name.clone(),
                                    buffer_handle: b.buffer_handle,
                                    range_start: b_start.max(w_start),
                                    range_end: b_end.min(w_end),
                                });
                            }
                        }
                    }
                    for b in &dispatch.bindings {
                        if b.is_write {
                            let b_start = b.offset_bytes;
                            let b_end = b.offset_bytes.saturating_add(b.size_bytes);
                            unbarriered_writes.push((
                                b.buffer_handle,
                                b_start,
                                b_end,
                                dispatch.kernel_name.clone(),
                            ));
                        }
                    }
                }
                TraceEvent::BufferCopy {
                    dst_handle,
                    dst_offset_bytes,
                    size_bytes,
                    ..
                } => {
                    let dst_end = dst_offset_bytes.saturating_add(*size_bytes);
                    unbarriered_writes.push((
                        *dst_handle,
                        *dst_offset_bytes,
                        dst_end,
                        "copy_buffer".to_owned(),
                    ));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_trace_json_export_and_counts() {
        let mut trace = DispatchTrace::new();
        assert!(trace.is_empty());
        assert_eq!(trace.len(), 0);

        trace.events.push(TraceEvent::Dispatch(DispatchTraceRecord {
            kernel_name: "test_kernel".to_owned(),
            grid: [1, 1, 1],
            push_constants: vec![1, 2, 3, 4],
            bindings: vec![BindingTraceRecord {
                binding_index: 0,
                binding_type: BindingType::Storage,
                buffer_handle: 0x1000,
                offset_bytes: 0,
                size_bytes: 256,
                is_write: true,
            }],
            pipeline_handle: 0,
        }));
        trace.events.push(TraceEvent::ComputeBarrier);

        assert_eq!(trace.len(), 2);
        assert_eq!(trace.dispatch_count(), 1);
        assert_eq!(trace.barrier_count(), 1);

        let json = trace.export_json().expect("json export should succeed");
        assert!(json.contains("test_kernel"));
        assert!(json.contains("ComputeBarrier"));
    }

    #[test]
    fn test_audit_barriers_detects_hazard() {
        let mut trace = DispatchTrace::new();
        trace.events.push(TraceEvent::Dispatch(DispatchTraceRecord {
            kernel_name: "writer_k".to_owned(),
            grid: [1, 1, 1],
            push_constants: vec![],
            bindings: vec![BindingTraceRecord {
                binding_index: 0,
                binding_type: BindingType::Storage,
                buffer_handle: 0x2000,
                offset_bytes: 0,
                size_bytes: 128,
                is_write: true,
            }],
            pipeline_handle: 0,
        }));
        trace.events.push(TraceEvent::Dispatch(DispatchTraceRecord {
            kernel_name: "reader_k".to_owned(),
            grid: [1, 1, 1],
            push_constants: vec![],
            bindings: vec![BindingTraceRecord {
                binding_index: 0,
                binding_type: BindingType::Storage,
                buffer_handle: 0x2000,
                offset_bytes: 64,
                size_bytes: 128,
                is_write: false,
            }],
            pipeline_handle: 0,
        }));

        let err = trace.audit_barriers().unwrap_err();
        assert_eq!(err.writer, "writer_k");
        assert_eq!(err.reader, "reader_k");
        assert_eq!(err.buffer_handle, 0x2000);
        assert_eq!(err.range_start, 64);
        assert_eq!(err.range_end, 128);
    }

    #[test]
    fn test_audit_barriers_passes_with_barrier() {
        let mut trace = DispatchTrace::new();
        trace.events.push(TraceEvent::Dispatch(DispatchTraceRecord {
            kernel_name: "writer_k".to_owned(),
            grid: [1, 1, 1],
            push_constants: vec![],
            bindings: vec![BindingTraceRecord {
                binding_index: 0,
                binding_type: BindingType::Storage,
                buffer_handle: 0x2000,
                offset_bytes: 0,
                size_bytes: 128,
                is_write: true,
            }],
            pipeline_handle: 0,
        }));
        trace.events.push(TraceEvent::ComputeBarrier);
        trace.events.push(TraceEvent::Dispatch(DispatchTraceRecord {
            kernel_name: "reader_k".to_owned(),
            grid: [1, 1, 1],
            push_constants: vec![],
            bindings: vec![BindingTraceRecord {
                binding_index: 0,
                binding_type: BindingType::Storage,
                buffer_handle: 0x2000,
                offset_bytes: 64,
                size_bytes: 128,
                is_write: false,
            }],
            pipeline_handle: 0,
        }));

        assert!(trace.audit_barriers().is_ok());
    }

    #[test]
    fn test_audit_barriers_passes_disjoint_ranges() {
        let mut trace = DispatchTrace::new();
        trace.events.push(TraceEvent::Dispatch(DispatchTraceRecord {
            kernel_name: "writer_k".to_owned(),
            grid: [1, 1, 1],
            push_constants: vec![],
            bindings: vec![BindingTraceRecord {
                binding_index: 0,
                binding_type: BindingType::Storage,
                buffer_handle: 0x2000,
                offset_bytes: 0,
                size_bytes: 128,
                is_write: true,
            }],
            pipeline_handle: 0,
        }));
        trace.events.push(TraceEvent::Dispatch(DispatchTraceRecord {
            kernel_name: "reader_k".to_owned(),
            grid: [1, 1, 1],
            push_constants: vec![],
            bindings: vec![BindingTraceRecord {
                binding_index: 0,
                binding_type: BindingType::Storage,
                buffer_handle: 0x2000,
                offset_bytes: 128,
                size_bytes: 128,
                is_write: false,
            }],
            pipeline_handle: 0,
        }));

        assert!(trace.audit_barriers().is_ok());
    }
}
