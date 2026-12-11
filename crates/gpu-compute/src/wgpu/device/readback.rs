//! Pending readback ticket table helpers for [`super::WgpuDevice`].

use std::sync::{Arc, Mutex};

use super::super::buffer::ReadStagingSlot;
#[cfg(not(target_arch = "wasm32"))]
use super::super::submission::WgpuQueueTracker;

#[derive(Debug, Clone)]
pub(super) enum ReadbackMapStatus {
    Pending,
    Ready,
    Failed(String),
}

pub(super) struct ReadbackCallbackState {
    pub(super) status: ReadbackMapStatus,
    pub(super) waker: Option<core::task::Waker>,
}

pub(super) struct PendingWgpuReadback {
    pub(super) staging_buffer: Option<crate::wgpu_send_sync::SendSyncWgpu<::wgpu::Buffer>>,
    pub(super) staging_return: Option<(ReadStagingSlot, u64)>,
    pub(super) offset_in_staging: usize,
    pub(super) copy_size: u64,
    pub(super) len: usize,
    pub(super) ready_bytes: Option<Vec<u8>>,
    pub(super) state: Arc<Mutex<ReadbackCallbackState>>,
    /// Submission carrying the staging copy, `None` for zero-length or direct UMA readbacks.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) submission: Option<crate::wgpu_send_sync::SendSyncWgpu<::wgpu::SubmissionIndex>>,
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) queue_tracker: Option<(Arc<WgpuQueueTracker>, u64)>,
}

impl PendingWgpuReadback {
    pub(super) fn empty_ready() -> Self {
        Self::with_ready_bytes(Vec::new())
    }

    pub(super) fn with_ready_bytes(bytes: Vec<u8>) -> Self {
        let len = bytes.len();
        let state = Arc::new(Mutex::new(ReadbackCallbackState {
            status: ReadbackMapStatus::Ready,
            waker: None,
        }));
        Self {
            staging_buffer: None,
            staging_return: None,
            offset_in_staging: 0,
            copy_size: 0,
            len,
            ready_bytes: Some(bytes),
            state,
            #[cfg(not(target_arch = "wasm32"))]
            submission: None,
            #[cfg(not(target_arch = "wasm32"))]
            queue_tracker: None,
        }
    }
}
