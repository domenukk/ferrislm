//! Error types for the streaming subsystem.

use flm_common::{ExpertId, LayerIdx, SlotId};
use thiserror::Error;

/// Errors that can occur during expert streaming, slot management, or residency operations.
#[derive(Debug, Error)]
pub enum StreamError {
    /// Core data or tensor error.
    #[error("Core error: {0}")]
    Core(#[from] flm_common::Error),

    /// Compute device error.
    #[error("Device error: {0}")]
    Device(#[from] gpu_compute::DeviceError),

    /// Standard I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Requested expert not found in safetensors store.
    #[error("Expert {expert} not found in layer {layer}")]
    ExpertNotFound {
        /// Layer index.
        layer: LayerIdx,
        /// Expert identifier.
        expert: ExpertId,
    },

    /// All slots are pinned; eviction impossible without override.
    #[error("Slot pool exhausted: all {slots} slots are pinned and cannot be evicted")]
    AllSlotsPinned {
        /// Total number of assignable slots.
        slots: usize,
    },

    /// Invalid slot ID requested.
    #[error("Invalid slot ID: {slot}, pool capacity is {capacity}")]
    InvalidSlot {
        /// Requested slot.
        slot: SlotId,
        /// Pool capacity.
        capacity: usize,
    },

    /// IO pool task execution or channel failure.
    #[error("IO task error: {0}")]
    IoTask(String),

    /// A multi-chunk slot window crosses a chunk boundary.
    #[error(
        "Slot window crosses chunk boundary: base {base}, count {count}, start chunk {start_chunk}, end chunk {end_chunk}"
    )]
    WindowCrossesChunk {
        /// Starting slot index.
        base: SlotId,
        /// Number of slots in window.
        count: usize,
        /// Starting chunk index.
        start_chunk: usize,
        /// Ending chunk index.
        end_chunk: usize,
    },

    /// A slot window starting at the overflow slot spans past the single-slot overflow chunk.
    #[error("Overflow window spans past single-slot overflow chunk: count {count}")]
    OverflowWindowSpansPastChunk {
        /// Requested slot count.
        count: usize,
    },

    /// Non-mapped memory encountered where persistently mapped memory was expected.
    #[error("Memory is not persistently mapped for slot {0}")]
    MemoryNotMapped(SlotId),

    /// A device binding was requested from a pool that is backed by host memory only.
    #[error("Slot pool is backed by host memory and cannot produce device bindings")]
    HostOnlyStorage,

    /// A Vulkan-only streaming resource was requested on a non-Vulkan compute device.
    #[error("Slot pool arenas require a Vulkan compute device: {0}")]
    NotVulkanDevice(String),

    /// The device reported an upload strategy with no Vulkan memory policy mapping.
    #[error("No Vulkan memory policy is defined for upload strategy {0}")]
    UnsupportedUploadStrategy(String),

    /// Slot size mismatch during bundle copy.
    #[error("Slot capacity {slot_bytes} bytes is smaller than bundle size {bundle_bytes} bytes")]
    SlotTooSmall {
        /// Capacity of slot in bytes.
        slot_bytes: usize,
        /// Required bundle size in bytes.
        bundle_bytes: usize,
    },

    /// Expert bundle corruption or short read on streaming path (`docs/design/gpu_and_streaming.md` §7.8, `docs/security_model.md` §2).
    #[error(
        "Corrupt expert bundle for layer {layer} expert {expert}: expected {expected_bytes} bytes, got {actual_bytes} bytes"
    )]
    CorruptExpertBundle {
        /// Layer index.
        layer: LayerIdx,
        /// Expert identifier.
        expert: ExpertId,
        /// Expected byte length.
        expected_bytes: usize,
        /// Actual byte length.
        actual_bytes: usize,
    },

    /// Expert bundle integrity checksum mismatch (`docs/design/gpu_and_streaming.md` §7.8, `docs/security_model.md` §2).
    #[error(
        "Integrity hash mismatch for layer {layer} expert {expert}: expected {expected_hash:#018x}, got {actual_hash:#018x}"
    )]
    IntegrityHashMismatch {
        /// Layer index.
        layer: LayerIdx,
        /// Expert identifier.
        expert: ExpertId,
        /// Expected hash.
        expected_hash: u64,
        /// Actual computed hash.
        actual_hash: u64,
    },

    /// JSON serialization or deserialization error.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// Invalid trace data encountered during LRU tuning.
    #[error("Invalid trace: {0}")]
    InvalidTrace(String),

    /// Invalid argument or configuration input.
    #[error("Invalid argument: {0}")]
    InvalidArgument(String),

    /// Platform capability or filesystem operation unsupported on current target architecture.
    #[error("Unsupported operation: {0}")]
    Unsupported(String),

    /// The model's router `top_k` is larger than the per-layer stack ticket arrays
    /// (`MAX_STACK_LAYER_EXPERTS`) that bound lookahead prefetch and repair without heap allocation.
    #[error(
        "Router top_k {top_k} exceeds the per-layer stack prefetch bound {max_stack} (MAX_STACK_LAYER_EXPERTS)"
    )]
    RoutingTopKExceedsStackBound {
        /// Router `top_k` from the model configuration.
        top_k: usize,
        /// Compile-time stack bound.
        max_stack: usize,
    },

    /// An in-flight ticket was evicted from the `TicketSlab` before completion (`L83.F.1`).
    #[error("Ticket {ticket_id} was evicted from the completion slab")]
    TicketEvicted {
        /// Monotonic ticket identifier.
        ticket_id: u64,
    },
}

impl From<StreamError> for flm_common::Error {
    fn from(err: StreamError) -> Self {
        match err {
            StreamError::Core(core_err) => core_err,
            StreamError::Io(io_err) => Self::Io(io_err),
            StreamError::Device(dev_err) => Self::Device(dev_err),
            StreamError::TicketEvicted { ticket_id } => {
                Self::TicketEvicted(format!("ticket {ticket_id} evicted from TicketSlab"))
            }
            other => Self::Compute(other.to_string()),
        }
    }
}

impl StreamError {
    /// Returns `true` if this error represents an unsupported platform capability.
    #[must_use]
    pub const fn is_unsupported(&self) -> bool {
        matches!(self, Self::Unsupported(_))
    }
}

/// Result alias for streaming operations.
pub type Result<T> = std::result::Result<T, StreamError>;

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_UNSUPPORTED_MSG: &str = "feature not supported on target";
    const EXPECTED_ERROR_PREFIX: &str = "Unsupported operation: feature not supported on target";

    #[test]
    fn test_stream_error_unsupported() {
        let err = StreamError::Unsupported(TEST_UNSUPPORTED_MSG.to_owned());
        assert!(err.is_unsupported());
        assert_eq!(err.to_string(), EXPECTED_ERROR_PREFIX);

        let io_err = StreamError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            TEST_UNSUPPORTED_MSG,
        ));
        assert!(!io_err.is_unsupported());
    }
}
