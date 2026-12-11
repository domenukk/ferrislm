//! Staged GPU readback, polled or waited for (`L67.2.1`, `L89.A.1`).
//!
//! [`PendingReadbacks`] is implemented once in [`crate::readback`] over `&dyn ComputeDevice`
//! and re-exported here for the Vulkan backend.

#![forbid(unsafe_code)]

pub use crate::readback::{
    COPY_ALIGNMENT_BYTES, ERR_UNALIGNED_BUFFER_TAIL, PendingReadbacks, VULKAN_READBACK_RING_SLOTS,
};
