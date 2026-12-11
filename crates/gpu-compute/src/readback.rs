//! Readback range validation and the host-memory readback queue.
//!
//! [`crate::device::ComputeDevice::enqueue_read`] and [`crate::device::ComputeDevice::poll_read`]
//! are required trait methods (`L67.2.1`): a backend must state how its readbacks complete rather
//! than inherit a blocking one by omission. This module holds the two pieces every backend shares:
//! the bounds check, and — for backends whose buffers are ordinary host memory — a queue that
//! completes immediately.

#![forbid(unsafe_code)]

use std::{collections::BTreeMap, sync::Mutex};

pub use crate::device::ReadbackTicket;
use crate::{buffer::DeviceBuffer, error::DeviceError};

/// Reported when a ticket is unknown to the queue it was presented to, or was already consumed.
pub const ERR_UNKNOWN_TICKET: &str = "unknown or already consumed ReadbackTicket";

/// Reported when a freshly minted ticket collides with a pending one.
pub const ERR_DUPLICATE_TICKET: &str = "ReadbackTicket collided with a pending readback";

/// Reported when a validated byte count does not fit in the host address space.
pub const ERR_LENGTH_OVERFLOW: &str = "readback length exceeds the host address space";

/// A byte range of a [`DeviceBuffer`], bounds-checked against that buffer at construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadbackRange {
    offset_bytes: u64,
    len_bytes: u64,
}

impl ReadbackRange {
    /// Validates that `offset .. offset + len` lies inside `buffer`.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::OutOfBounds`] if the range leaves the buffer or overflows, and
    /// [`DeviceError::Backend`] if `offset` or `len` does not fit in a `u64`.
    pub fn validate(
        buffer: &dyn DeviceBuffer,
        offset: usize,
        len: usize,
    ) -> Result<Self, DeviceError> {
        let buffer_size = buffer.size_bytes();
        let offset_bytes = u64::try_from(offset).map_err(|err| DeviceError::Backend {
            message: err.to_string(),
        })?;
        let len_bytes = u64::try_from(len).map_err(|err| DeviceError::Backend {
            message: err.to_string(),
        })?;
        let out_of_bounds = || DeviceError::OutOfBounds {
            offset: offset_bytes,
            size: len_bytes,
            buffer_size,
        };
        let end_bytes = offset_bytes
            .checked_add(len_bytes)
            .ok_or_else(out_of_bounds)?;
        if end_bytes > buffer_size {
            return Err(out_of_bounds());
        }
        Ok(Self {
            offset_bytes,
            len_bytes,
        })
    }

    /// First byte of the range, relative to the start of the buffer.
    #[must_use]
    pub const fn offset_bytes(self) -> u64 {
        self.offset_bytes
    }

    /// Length of the range in bytes.
    #[must_use]
    pub const fn len_bytes(self) -> u64 {
        self.len_bytes
    }

    /// One past the last byte of the range, relative to the start of the buffer.
    #[must_use]
    pub const fn end_bytes(self) -> u64 {
        self.offset_bytes.saturating_add(self.len_bytes)
    }

    /// Whether the range covers no bytes at all.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.len_bytes == 0
    }

    /// Length of the range as a host byte count.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if the length exceeds the host address space.
    pub fn host_len(self) -> Result<usize, DeviceError> {
        usize::try_from(self.len_bytes).map_err(|err| DeviceError::Backend {
            message: format!("{ERR_LENGTH_OVERFLOW}: {err}"),
        })
    }
}

/// Readback queue for backends whose buffers are ordinary host memory.
///
/// On such a backend [`DeviceBuffer::read_bytes`] is a host copy with no device timeline to wait
/// for, so the copy happens in [`HostReadbackQueue::enqueue`] and
/// [`HostReadbackQueue::poll`] hands the bytes over exactly once.
///
/// Backends with a real device timeline — `wgpu` and Vulkan — must **not** use this queue: their
/// readbacks have to be ordered after the work that produced the data, which means a staged copy
/// and a completion the host polls. Holding this queue is a backend's explicit statement that its
/// memory is host memory, which is why the trait declares the two methods as required.
#[derive(Debug, Default)]
pub struct HostReadbackQueue {
    completed: Mutex<BTreeMap<ReadbackTicket, Vec<u8>>>,
}

impl HostReadbackQueue {
    /// Creates an empty queue.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            completed: Mutex::new(BTreeMap::new()),
        }
    }

    /// Copies `len` bytes at `offset` out of `buffer` and returns the ticket holding them.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::OutOfBounds`] if the range leaves `buffer`, or
    /// [`DeviceError::Backend`] if the copy fails or the new ticket collides with a pending one.
    pub fn enqueue(
        &self,
        buffer: &dyn DeviceBuffer,
        offset: usize,
        len: usize,
    ) -> Result<ReadbackTicket, DeviceError> {
        let range = ReadbackRange::validate(buffer, offset, len)?;
        let mut bytes = vec![0u8; range.host_len()?];
        if !range.is_empty() {
            buffer.read_bytes(range.offset_bytes(), &mut bytes)?;
        }
        let ticket = ReadbackTicket::next();
        let displaced = self
            .completed
            .lock()
            .unwrap_or_else(|err| {
                tracing::warn!("readback mutex poisoned: {err}");
                err.into_inner()
            })
            .insert(ticket, bytes);
        if displaced.is_some() {
            return Err(DeviceError::Backend {
                message: format!("{ERR_DUPLICATE_TICKET}({})", ticket.id()),
            });
        }
        Ok(ticket)
    }

    /// Consumes `ticket` and returns its bytes.
    ///
    /// Host readbacks are complete the moment they are enqueued, so this never reports a transfer
    /// still in flight.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if `ticket` is unknown to this queue or already consumed.
    pub fn poll(&self, ticket: ReadbackTicket) -> Result<Option<Vec<u8>>, DeviceError> {
        self.completed
            .lock()
            .unwrap_or_else(|err| {
                tracing::warn!("readback mutex poisoned: {err}");
                err.into_inner()
            })
            .remove(&ticket)
            .map(Some)
            .ok_or_else(|| DeviceError::Backend {
                message: format!("{ERR_UNKNOWN_TICKET}({})", ticket.id()),
            })
    }
}

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use crate::{buffer::BufferDesc, device::ComputeDevice};

/// Default byte capacity per slot in [`ReadbackRing`] (`256 B` for small async scalar/metadata readbacks).
pub const DEFAULT_READBACK_RING_SLOT_BYTES: usize = 256;

/// Smallest slot capacity a [`ReadbackRing`] will allocate, so tiny requests still get a usable staging buffer.
pub const MIN_READBACK_RING_SLOT_BYTES: usize = 64;

/// Strong references a slot's staging buffer has while no readback is using it: the ring's own.
///
/// [`ReadbackRing::acquire_slot`] hands out a clone of that `Arc`, and the caller keeps it alive
/// until the ticket's bytes are consumed, so any count above this means the slot is still owed.
const IDLE_SLOT_STRONG_REFS: usize = 1;

/// Occupancy of one [`ReadbackRing`] slot, derived from who holds its staging buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlotState {
    /// No staging buffer has been allocated for the slot yet.
    Unallocated,
    /// A buffer exists and only the ring references it, so it may be handed out.
    Idle,
    /// A caller still holds the buffer returned by [`ReadbackRing::acquire_slot`]; its bytes are
    /// owed to a ticket that has not been polled, so the slot must not be reused.
    InFlight,
}

impl SlotState {
    /// Classifies `slot` under the slot's mutex.
    ///
    /// Clones of the slot's `Arc` are only ever minted by [`ReadbackRing::acquire_slot`] while the
    /// same mutex is held, so a count of [`IDLE_SLOT_STRONG_REFS`] observed here cannot rise
    /// concurrently; a higher count can only fall, which makes `InFlight` a conservative answer.
    fn of(slot: Option<&Arc<dyn DeviceBuffer>>) -> Self {
        match slot {
            None => Self::Unallocated,
            Some(buf) if Arc::strong_count(buf) > IDLE_SLOT_STRONG_REFS => Self::InFlight,
            Some(_) => Self::Idle,
        }
    }
}

/// Pre-allocated ring of `N` mapped staging buffers for zero-allocation pipelined device-to-host readback (`L75.H.1`).
///
/// A slot is in flight from [`ReadbackRing::acquire_slot`] until every clone of the `Arc` it
/// returned has been dropped — for a staged readback that is the moment its ticket is polled and
/// the bytes are consumed. While in flight the slot is never handed out again; when all `N` slots
/// are in flight `acquire_slot` reports [`DeviceError::ReadbackRingFull`] instead of overwriting
/// bytes that a pending ticket still owes.
#[derive(Debug)]
pub struct ReadbackRing<const N: usize> {
    slots: [Mutex<Option<Arc<dyn DeviceBuffer>>>; N],
    cursor: AtomicUsize,
    slot_bytes: usize,
}

impl<const N: usize> Default for ReadbackRing<N> {
    fn default() -> Self {
        Self::new(DEFAULT_READBACK_RING_SLOT_BYTES)
    }
}

impl<const N: usize> ReadbackRing<N> {
    /// Creates a new `ReadbackRing<N>` whose slots allocate up to `slot_bytes` on first use and reuse thereafter.
    #[must_use]
    pub fn new(slot_bytes: usize) -> Self {
        Self {
            slots: std::array::from_fn(|_unused| Mutex::new(None)),
            cursor: AtomicUsize::new(0),
            slot_bytes: slot_bytes.max(MIN_READBACK_RING_SLOT_BYTES),
        }
    }

    /// Pre-allocates all `N` staging buffers on `device` so subsequent readbacks perform zero allocations.
    ///
    /// # Errors
    /// Returns [`DeviceError`] if buffer allocation fails.
    pub fn with_device(device: &dyn ComputeDevice, slot_bytes: usize) -> Result<Self, DeviceError> {
        let ring = Self::new(slot_bytes);
        let desc = BufferDesc::storage(ring.slot_bytes as u64);
        for slot in &ring.slots {
            let buf = device.alloc(&desc)?;
            *slot.lock().unwrap_or_else(|err| {
                tracing::warn!("readback mutex poisoned: {err}");
                err.into_inner()
            }) = Some(buf);
        }
        Ok(ring)
    }

    /// Acquires the next idle ring slot's staging buffer, allocating once if not yet populated.
    ///
    /// Slots whose buffer is still held by an unconsumed readback are skipped; the returned
    /// `Arc` keeps its slot in flight until it is dropped.
    ///
    /// # Errors
    /// Returns [`DeviceError::ReadbackRingFull`] if every slot is still in flight, or another
    /// [`DeviceError`] if lazy allocation fails.
    pub fn acquire_slot(
        &self,
        device: &dyn ComputeDevice,
        min_bytes: usize,
    ) -> Result<(usize, Arc<dyn DeviceBuffer>), DeviceError> {
        let n = N.max(1);
        let start = self.cursor.fetch_add(1, Ordering::Relaxed);
        let alloc_bytes = self.slot_bytes.max(min_bytes);
        for probe in 0..N {
            let slot_idx = start.wrapping_add(probe) % n;
            let slot = self.slots.get(slot_idx).ok_or(DeviceError::OutOfBounds {
                offset: slot_idx as u64,
                size: 1,
                buffer_size: N as u64,
            })?;
            let mut guard = slot.lock().unwrap_or_else(|err| {
                tracing::warn!("readback mutex poisoned: {err}");
                err.into_inner()
            });
            let reusable = match SlotState::of(guard.as_ref()) {
                SlotState::InFlight => continue,
                SlotState::Idle => guard
                    .as_ref()
                    .filter(|buf| buf.size_bytes() >= alloc_bytes as u64)
                    .map(Arc::clone),
                SlotState::Unallocated => None,
            };
            let buf = if let Some(buf) = reusable {
                buf
            } else {
                let buf = device.alloc(&BufferDesc::storage(alloc_bytes as u64))?;
                *guard = Some(Arc::clone(&buf));
                buf
            };
            drop(guard);
            return Ok((slot_idx, buf));
        }
        Err(DeviceError::ReadbackRingFull { slots: N })
    }

    /// Reads `dst.len` 32-bit words from `slot_idx` at `offset_bytes` with zero heap allocation.
    ///
    /// # Errors
    /// Returns [`DeviceError`] if `slot_idx` is out of bounds or the read fails.
    pub fn read_slot_words(
        &self,
        slot_idx: usize,
        offset_bytes: u64,
        dst: &mut [u32],
    ) -> Result<(), DeviceError> {
        let slot = self.slots.get(slot_idx).ok_or(DeviceError::OutOfBounds {
            offset: slot_idx as u64,
            size: 1,
            buffer_size: N as u64,
        })?;
        let guard = slot.lock().unwrap_or_else(|err| {
            tracing::warn!("readback mutex poisoned: {err}");
            err.into_inner()
        });
        let buf = guard.as_ref().ok_or_else(|| DeviceError::Backend {
            message: format!("ReadbackRing slot {slot_idx} is uninitialized"),
        })?;
        let res = buf.read_bytes(offset_bytes, bytemuck::cast_slice_mut(dst));
        drop(guard);
        res
    }
}

/// Alignment, in bytes, required of copy offsets and sizes by command recorders.
pub const COPY_ALIGNMENT_BYTES: u64 = 4;

/// Reported when the aligned copy region of a readback would run past the end of its source buffer.
pub const ERR_UNALIGNED_BUFFER_TAIL: &str = "Vulkan readback cannot stage the tail of a buffer whose size is not a multiple of the copy alignment";

/// Number of pre-allocated slots in [`PendingReadbacks`]'s [`ReadbackRing`].
pub const VULKAN_READBACK_RING_SLOTS: usize = 8;

/// A readback staged on a [`ComputeDevice`], waiting for its copy submission to complete.
#[derive(Debug)]
enum PendingReadback {
    /// Zero-length request: nothing was submitted and no bytes are owed.
    Empty,
    /// A copy whose bytes live in `staging` once `submission` reports completion.
    Staged {
        /// Host-visible destination of the staged copy.
        staging: Arc<dyn DeviceBuffer>,
        /// Submission carrying the copy; its fence is the completion signal.
        submission: Box<dyn crate::recorder::Submission>,
        /// Offset of the requested bytes within `staging`, which starts at an aligned boundary.
        offset_in_staging_bytes: u64,
        /// Number of bytes the ticket was issued for.
        len: usize,
    },
}

impl PendingReadback {
    /// Whether the staged copy has completed on the device.
    fn is_ready(&self) -> Result<bool, DeviceError> {
        match self {
            Self::Empty => Ok(true),
            Self::Staged { submission, .. } => submission.is_complete(),
        }
    }

    /// Parks the calling thread in the copy's fence until the copy has completed on the device.
    fn wait(&mut self) -> Result<(), DeviceError> {
        match self {
            Self::Empty => Ok(()),
            Self::Staged { submission, .. } => submission.wait(),
        }
    }

    /// Consumes the entry and returns the bytes its ticket was issued for.
    fn into_bytes(self) -> Result<Vec<u8>, DeviceError> {
        match self {
            Self::Empty => Ok(Vec::new()),
            Self::Staged {
                staging,
                offset_in_staging_bytes,
                len,
                ..
            } => {
                let mut bytes = vec![0u8; len];
                staging.read_bytes(offset_in_staging_bytes, &mut bytes)?;
                Ok(bytes)
            }
        }
    }
}

/// Staged readbacks recorded on a [`ComputeDevice`] via [`ReadbackRing`] and `Submission` fences (`L67.2.1`, `L89.A.1`).
#[derive(Debug, Default)]
pub struct PendingReadbacks {
    entries: Mutex<BTreeMap<ReadbackTicket, PendingReadback>>,
    ring: ReadbackRing<VULKAN_READBACK_RING_SLOTS>,
}

impl PendingReadbacks {
    /// Creates an empty set of pending readbacks.
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: Mutex::new(BTreeMap::new()),
            ring: ReadbackRing::new(DEFAULT_READBACK_RING_SLOT_BYTES),
        }
    }

    /// Reference to the underlying [`ReadbackRing`] (`L75.H.1`).
    #[must_use]
    pub const fn ring(&self) -> &ReadbackRing<VULKAN_READBACK_RING_SLOTS> {
        &self.ring
    }

    /// Stages a copy of `len` bytes at `offset` of `buffer` on `device` and returns its ticket.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::OutOfBounds`] if the range leaves `buffer`,
    /// [`DeviceError::Unsupported`] if the aligned copy region would leave it,
    /// and [`DeviceError::AllocationFailed`] or [`DeviceError::ExecutionFailed`] if staging the
    /// copy fails.
    pub fn enqueue(
        &self,
        device: &dyn ComputeDevice,
        buffer: &dyn DeviceBuffer,
        offset: usize,
        len: usize,
    ) -> Result<ReadbackTicket, DeviceError> {
        let range = ReadbackRange::validate(buffer, offset, len)?;
        let pending = if range.is_empty() {
            PendingReadback::Empty
        } else {
            self.stage(device, buffer, range)?
        };
        let ticket = ReadbackTicket::next();
        let displaced = self
            .entries
            .lock()
            .unwrap_or_else(|err| {
                tracing::warn!("readback mutex poisoned: {err}");
                err.into_inner()
            })
            .insert(ticket, pending);
        if displaced.is_some() {
            return Err(DeviceError::Backend {
                message: format!("{ERR_DUPLICATE_TICKET}({})", ticket.id()),
            });
        }
        Ok(ticket)
    }

    /// Records and submits the staging copy backing one readback.
    fn stage(
        &self,
        device: &dyn ComputeDevice,
        buffer: &dyn DeviceBuffer,
        range: ReadbackRange,
    ) -> Result<PendingReadback, DeviceError> {
        let buffer_size_bytes = buffer.size_bytes();
        let copy_start_bytes = range.offset_bytes() - range.offset_bytes() % COPY_ALIGNMENT_BYTES;
        let copy_end_bytes = range.end_bytes().next_multiple_of(COPY_ALIGNMENT_BYTES);
        if copy_end_bytes > buffer_size_bytes {
            return Err(DeviceError::Unsupported(format!(
                "{ERR_UNALIGNED_BUFFER_TAIL}: bytes {}..{} of a {buffer_size_bytes}-byte buffer",
                range.offset_bytes(),
                range.end_bytes(),
            )));
        }
        let copy_len_bytes = copy_end_bytes - copy_start_bytes;

        let staging = if copy_len_bytes <= DEFAULT_READBACK_RING_SLOT_BYTES as u64 {
            let copy_len =
                usize::try_from(copy_len_bytes).map_err(|err| DeviceError::AllocationFailed {
                    size_bytes: copy_len_bytes,
                    reason: err.to_string(),
                })?;
            let (_, ring_buf) = self.ring.acquire_slot(device, copy_len)?;
            ring_buf
        } else {
            device.alloc(&BufferDesc::storage(copy_len_bytes))?
        };
        let mut recorder = device.recorder()?;
        recorder.barrier(
            crate::recorder::Stage::Compute,
            crate::recorder::Stage::Transfer,
        )?;
        recorder.copy(
            crate::buffer::BufferRef {
                buffer,
                offset_bytes: copy_start_bytes,
                len_bytes: copy_len_bytes,
            },
            crate::buffer::BufferRef {
                buffer: staging.as_ref(),
                offset_bytes: 0,
                len_bytes: copy_len_bytes,
            },
        )?;
        recorder.barrier(
            crate::recorder::Stage::Transfer,
            crate::recorder::Stage::Host,
        )?;
        let submission = recorder.submit()?;

        Ok(PendingReadback::Staged {
            offset_in_staging_bytes: range.offset_bytes() - copy_start_bytes,
            len: range.host_len()?,
            staging,
            submission,
        })
    }

    /// Returns the bytes of `ticket` once its copy has completed, or `None` while it is in flight.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if `ticket` is unknown or already consumed, if the device
    /// was lost, or if mapping the staging buffer fails.
    pub fn poll(&self, ticket: ReadbackTicket) -> Result<Option<Vec<u8>>, DeviceError> {
        let unknown_ticket = || DeviceError::Backend {
            message: format!("{ERR_UNKNOWN_TICKET}({})", ticket.id()),
        };
        let mut guard = self.entries.lock().unwrap_or_else(|err| {
            tracing::warn!("readback mutex poisoned: {err}");
            err.into_inner()
        });
        if !guard.get(&ticket).ok_or_else(unknown_ticket)?.is_ready()? {
            return Ok(None);
        }
        let entry = guard.remove(&ticket).ok_or_else(unknown_ticket)?;
        drop(guard);
        entry.into_bytes().map(Some)
    }

    /// Blocks until the copy behind `ticket` has completed and returns its bytes (`L89.A.1`).
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if `ticket` is unknown or already consumed, if the device
    /// was lost, or if mapping the staging buffer fails, and [`DeviceError::ExecutionFailed`] if
    /// the fence wait times out.
    pub fn wait(&self, ticket: ReadbackTicket) -> Result<Vec<u8>, DeviceError> {
        let mut guard = self.entries.lock().unwrap_or_else(|err| {
            tracing::warn!("readback mutex poisoned: {err}");
            err.into_inner()
        });
        let mut entry = guard.remove(&ticket).ok_or_else(|| DeviceError::Backend {
            message: format!("{ERR_UNKNOWN_TICKET}({})", ticket.id()),
        })?;
        drop(guard);
        entry.wait()?;
        entry.into_bytes()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::buffer::BufferHandle;

    /// Handle reported by [`HostTestBuffer`]; the queue never interprets it.
    const TEST_BUFFER_HANDLE: BufferHandle = BufferHandle(1);

    /// Host-memory buffer standing in for a backend allocation.
    #[derive(Debug)]
    struct HostTestBuffer {
        bytes: Mutex<Vec<u8>>,
    }

    impl HostTestBuffer {
        fn with_contents(contents: &[u8]) -> Self {
            Self {
                bytes: Mutex::new(contents.to_vec()),
            }
        }

        fn range(&self, offset: u64, len: usize) -> Result<(usize, usize), DeviceError> {
            let start = usize::try_from(offset).map_err(|err| DeviceError::Backend {
                message: err.to_string(),
            })?;
            let end = start
                .checked_add(len)
                .ok_or_else(|| DeviceError::OutOfBounds {
                    offset,
                    size: self.size_bytes(),
                    buffer_size: self.size_bytes(),
                })?;
            Ok((start, end))
        }
    }

    impl DeviceBuffer for HostTestBuffer {
        fn as_any(&self) -> &dyn core::any::Any {
            self
        }

        fn handle(&self) -> BufferHandle {
            TEST_BUFFER_HANDLE
        }

        fn size_bytes(&self) -> u64 {
            let len = self
                .bytes
                .lock()
                .unwrap_or_else(|err| {
                    tracing::warn!("readback mutex poisoned: {err}");
                    err.into_inner()
                })
                .len();
            u64::try_from(len).expect("test buffer length fits in u64")
        }

        fn write_bytes(&self, offset: u64, data: &[u8]) -> Result<(), DeviceError> {
            let (start, end) = self.range(offset, data.len())?;
            let mut guard = self.bytes.lock().unwrap_or_else(|err| {
                tracing::warn!("readback mutex poisoned: {err}");
                err.into_inner()
            });
            guard[start..end].copy_from_slice(data);
            drop(guard);
            Ok(())
        }

        fn read_bytes(&self, offset: u64, out: &mut [u8]) -> Result<(), DeviceError> {
            let (start, end) = self.range(offset, out.len())?;
            let guard = self.bytes.lock().unwrap_or_else(|err| {
                tracing::warn!("readback mutex poisoned: {err}");
                err.into_inner()
            });
            out.copy_from_slice(&guard[start..end]);
            drop(guard);
            Ok(())
        }
    }

    const BUFFER_CONTENTS: [u8; 8] = [10, 20, 30, 40, 50, 60, 70, 80];
    const READ_OFFSET: usize = 2;
    const READ_LEN: usize = 4;

    #[test]
    fn host_queue_round_trips_the_requested_slice() {
        let buffer = HostTestBuffer::with_contents(&BUFFER_CONTENTS);
        let queue = HostReadbackQueue::new();

        let ticket = queue
            .enqueue(&buffer, READ_OFFSET, READ_LEN)
            .expect("enqueue host readback");

        assert_eq!(
            queue.poll(ticket).expect("poll host readback").as_deref(),
            Some(&BUFFER_CONTENTS[READ_OFFSET..READ_OFFSET + READ_LEN])
        );
    }

    #[test]
    fn host_queue_rejects_a_second_poll_of_the_same_ticket() {
        let buffer = HostTestBuffer::with_contents(&BUFFER_CONTENTS);
        let queue = HostReadbackQueue::new();
        let ticket = queue
            .enqueue(&buffer, 0, BUFFER_CONTENTS.len())
            .expect("enqueue host readback");
        queue.poll(ticket).expect("first poll").expect("bytes");

        let err = queue
            .poll(ticket)
            .expect_err("second poll must fail loudly");

        assert!(
            err.to_string().contains(ERR_UNKNOWN_TICKET),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn host_queue_rejects_a_range_past_the_end_of_the_buffer() {
        let buffer = HostTestBuffer::with_contents(&BUFFER_CONTENTS);
        let queue = HostReadbackQueue::new();

        let err = queue
            .enqueue(&buffer, BUFFER_CONTENTS.len(), 1)
            .expect_err("out-of-bounds readback must fail loudly");

        assert!(matches!(err, DeviceError::OutOfBounds { .. }), "{err}");
    }

    #[test]
    fn host_queue_rejects_a_ticket_it_never_issued() {
        let queue = HostReadbackQueue::new();

        let err = queue
            .poll(ReadbackTicket::next())
            .expect_err("foreign ticket must fail loudly");

        assert!(
            err.to_string().contains(ERR_UNKNOWN_TICKET),
            "unexpected error: {err}"
        );
    }

    #[derive(Debug)]
    struct MockSubmission;
    impl crate::Submission for MockSubmission {
        fn is_complete(&self) -> Result<bool, DeviceError> {
            Ok(true)
        }
        fn wait(&mut self) -> Result<(), DeviceError> {
            Ok(())
        }
    }

    #[derive(Debug)]
    struct MockRecorder;
    impl crate::CommandRecorder for MockRecorder {
        fn dispatch(
            &mut self,
            _kernel: &dyn crate::ComputeKernel,
            _grid: crate::Dispatch,
            _bindings: &[crate::BufferRef<'_>],
            _params: &[u8],
        ) -> Result<(), DeviceError> {
            Ok(())
        }
        fn copy(
            &mut self,
            src: crate::BufferRef<'_>,
            dst: crate::BufferRef<'_>,
        ) -> Result<(), DeviceError> {
            let len = usize::try_from(src.len_bytes).expect("len_bytes fits in usize");
            let mut tmp = vec![0u8; len];
            src.buffer.read_bytes(src.offset_bytes, &mut tmp)?;
            dst.buffer.write_bytes(dst.offset_bytes, &tmp)
        }
        fn barrier(&mut self, _src: crate::Stage, _dst: crate::Stage) -> Result<(), DeviceError> {
            Ok(())
        }
        fn submit(self: Box<Self>) -> Result<Box<dyn crate::Submission>, DeviceError> {
            Ok(Box::new(MockSubmission))
        }
    }

    #[derive(Debug)]
    struct MockReadbackDevice {
        caps: crate::DeviceCaps,
    }
    impl MockReadbackDevice {
        fn new() -> Self {
            Self {
                caps: crate::DeviceCaps {
                    subgroup: crate::SubgroupSupport::CPU_REFERENCE,
                    max_storage_buffer_range: 1 << 20,
                    max_buffer_size: 1 << 20,
                    min_storage_buffer_offset_alignment: 256,
                    max_bindings_per_dispatch: 8,
                    max_push_constant_size: 128,
                    supports_f16: false,
                    supports_timestamps: false,
                    supports_cooperative_matrix: false,
                    supports_cooperative_matrix2: false,
                    supports_shader_bfloat16: false,
                    supports_metal_objects: false,
                    has_integer_dot_product: false,
                    max_workgroup_invocations: 256,
                    supports_aliased_storage_bindings: true,
                    mailbox_support: crate::MailboxSupport::PersistentlyMapped,
                    upload_strategy: crate::UploadStrategy::DirectUnified,
                    kind_hint: crate::DeviceKindHint::Cpu,
                    vendor_id: 0,
                    device_id: 0,
                    driver_version: 0,
                    architecture: crate::caps::GpuArchitecture::Generic,
                    kernel_tuning: crate::caps::GpuArchitecture::Generic.kernel_tuning(),
                },
            }
        }
    }
    impl ComputeDevice for MockReadbackDevice {
        fn as_any(&self) -> &dyn core::any::Any {
            self
        }
        fn backend_kind(&self) -> crate::BackendKind {
            crate::BackendKind::Wgpu
        }
        fn caps(&self) -> &crate::DeviceCaps {
            &self.caps
        }
        fn alloc(&self, desc: &BufferDesc) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
            let len =
                usize::try_from(desc.size_bytes).map_err(|err| DeviceError::AllocationFailed {
                    size_bytes: desc.size_bytes,
                    reason: err.to_string(),
                })?;
            Ok(Arc::new(HostTestBuffer::with_contents(&vec![0u8; len])))
        }
        fn compile(
            &self,
            _spec: &crate::KernelSpec<'_>,
        ) -> Result<Arc<dyn crate::ComputeKernel>, DeviceError> {
            Err(DeviceError::Backend {
                message: "unused".into(),
            })
        }
        fn recorder(&self) -> Result<Box<dyn crate::CommandRecorder>, DeviceError> {
            Ok(Box::new(MockRecorder))
        }
        fn enqueue_read(
            &self,
            _src: &dyn DeviceBuffer,
            _offset_bytes: usize,
            _len_bytes: usize,
        ) -> Result<ReadbackTicket, DeviceError> {
            Ok(ReadbackTicket(1))
        }
        fn poll_read(&self, _ticket: ReadbackTicket) -> Result<Option<Vec<u8>>, DeviceError> {
            Ok(None)
        }
        fn wait_read(&self, _ticket: ReadbackTicket) -> Result<Vec<u8>, DeviceError> {
            Ok(Vec::new())
        }
    }

    #[test]
    fn pending_readbacks_stages_polls_and_waits_via_compute_device() {
        let device = MockReadbackDevice::new();
        let src = HostTestBuffer::with_contents(&BUFFER_CONTENTS);
        let pending = PendingReadbacks::new();

        let poll_ticket = pending
            .enqueue(&device, &src, READ_OFFSET, READ_LEN)
            .expect("stage readback for poll");
        assert_eq!(
            pending
                .poll(poll_ticket)
                .expect("poll staged readback")
                .as_deref(),
            Some(&BUFFER_CONTENTS[READ_OFFSET..READ_OFFSET + READ_LEN])
        );

        let wait_ticket = pending
            .enqueue(&device, &src, 0, BUFFER_CONTENTS.len())
            .expect("stage readback for wait");
        assert_eq!(
            pending.wait(wait_ticket).expect("wait staged readback"),
            BUFFER_CONTENTS
        );

        let empty_ticket = pending
            .enqueue(&device, &src, 0, 0)
            .expect("stage empty readback");
        assert_eq!(
            pending.wait(empty_ticket).expect("wait empty readback"),
            Vec::<u8>::new()
        );
    }

    #[test]
    fn pending_readbacks_rejects_unaligned_buffer_tail() {
        let device = MockReadbackDevice::new();
        let unaligned_buffer = HostTestBuffer::with_contents(&[1, 2, 3, 4, 5, 6]);
        let pending = PendingReadbacks::new();

        let err = pending
            .enqueue(&device, &unaligned_buffer, 4, 2)
            .expect_err("unaligned buffer tail must fail loudly");
        assert!(
            err.to_string().contains(ERR_UNALIGNED_BUFFER_TAIL),
            "unexpected error: {err}"
        );
    }
}
