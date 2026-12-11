#![forbid(unsafe_code)]
//! Single-owner lock-free `64 KiB` [`LogRingBuffer`] (`TODO L72.F.2`) and lock-free
//! [`RunInboxSlot`] (`ArrayQueue<AgentInboxMessage>` + `#[repr(u8)] RunParkState` atomic CAS wakeup, `TODO L72.F.5`).

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use crossbeam_queue::{ArrayQueue, SegQueue};
use tokio::sync::Notify;

use crate::{
    inbox::AgentInboxMessage,
    tools::schedule::manage::{
        INLINE_LOG_COMPLETENESS_BYTES, LogWindow, MAX_LOG_WINDOW_BYTES, OutputWindowCompleteness,
    },
};

/// Fixed byte capacity of each task/subagent [`LogRingBuffer`] (`64 KiB = 65,536 B`).
pub const LOG_RING_BUFFER_CAPACITY_BYTES: usize = 65_536;

/// Bitmask for fast power-of-two modulo indexing into [`LogRingBuffer`] (`65,535`).
const LOG_RING_BUFFER_MASK: usize = LOG_RING_BUFFER_CAPACITY_BYTES - 1;

/// Bounded capacity of the primary lock-free [`ArrayQueue`] inside [`RunInboxSlot`] (`256` messages).
pub const MAX_INBOX_QUEUE_DEPTH: usize = 256;

/// Canonical 30-second periodic progress check / alarm interval for running background tasks.
pub const DEFAULT_PROGRESS_ALARM_INTERVAL: std::time::Duration = std::time::Duration::from_secs(30);

/// Maximum character length of the single-line log preview included in a 30-second progress alarm (`160` chars).
pub const ALARM_SINGLE_LINE_MAX_CHARS: usize = 160;

/// Maximum character length of the single-line log preview included in `PendingAsync` promotion summaries (`120` chars).
pub const PENDING_ASYNC_PREVIEW_MAX_CHARS: usize = 120;

tokio::task_local! {
    static ACTIVE_TASK_LOG_RING: std::sync::Arc<LogRingBuffer>;
}

/// Scopes `fut` to an active task [`LogRingBuffer`].
///
/// Subprocess `stdout`/`stderr` and Python incremental `stdout` automatically stream
/// into the task's ring buffer both before and after background promotion.
pub async fn with_active_task_log_ring<F: Future>(
    ring: std::sync::Arc<LogRingBuffer>,
    fut: F,
) -> F::Output {
    ACTIVE_TASK_LOG_RING.scope(ring, fut).await
}

/// Appends `chunk` into the task-local [`LogRingBuffer`] if the caller is executing inside [`with_active_task_log_ring`].
pub fn append_to_active_task_log_ring(chunk: &str) {
    if chunk.is_empty() {
        return;
    }
    if let Err(err) = ACTIVE_TASK_LOG_RING.try_with(|ring| {
        let _written = ring.append(chunk);
    }) {
        tracing::trace!(?err, "no active task-local LogRingBuffer in scope");
    }
}

/// Preallocated `64 KiB` circular ring buffer (`Box<[AtomicU8; 65536]>`) (`L72.F.2`).
///
/// Tracks a monotonic `AtomicU64` `total_bytes_written` cursor supporting wait-free
/// `Ordering::Acquire` UTF-8 window slicing.
pub struct LogRingBuffer {
    buf: Box<[AtomicU8]>,
    total_bytes_written: AtomicU64,
    base_ptr_addr: usize,
}

impl std::fmt::Debug for LogRingBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LogRingBuffer")
            .field("capacity", &LOG_RING_BUFFER_CAPACITY_BYTES)
            .field(
                "total_bytes_written",
                &self.total_bytes_written.load(Ordering::Acquire),
            )
            .finish_non_exhaustive()
    }
}

impl Default for LogRingBuffer {
    fn default() -> Self {
        Self::new()
    }
}

/// Ring capacity in the width of the monotonic `total_bytes_written` cursor.
const LOG_RING_BUFFER_CAPACITY_U64: u64 = LOG_RING_BUFFER_CAPACITY_BYTES as u64;

/// Ring mask in the width of the monotonic `total_bytes_written` cursor.
const LOG_RING_BUFFER_MASK_U64: u64 = LOG_RING_BUFFER_MASK as u64;

/// Largest `usize` reported for a monotonic byte counter that no longer fits this platform.
const PLATFORM_BYTE_COUNTER_CEILING: usize = usize::MAX;

/// Narrows a byte count that is already bounded by the ring capacity (`<= 65,536`) to `usize`.
///
/// The bound makes the conversion infallible on every supported target; the `Err` arm stays
/// explicit (logged and clamped to the capacity) instead of silently saturating.
fn ring_bounded_len(bytes: u64) -> usize {
    match usize::try_from(bytes.min(LOG_RING_BUFFER_CAPACITY_U64)) {
        Ok(len) => len,
        Err(err) => {
            tracing::error!(
                error = %err,
                bytes,
                "ring-bounded byte count does not fit usize; clamping to the ring capacity"
            );
            LOG_RING_BUFFER_CAPACITY_BYTES
        }
    }
}

/// Maps a monotonic byte cursor to its slot inside the ring (`cursor mod 65,536`).
fn ring_slot(cursor: u64) -> usize {
    ring_bounded_len(cursor & LOG_RING_BUFFER_MASK_U64)
}

/// Returns `true` for a UTF-8 continuation byte (`0b10xx_xxxx`).
const fn is_utf8_continuation_byte(byte: u8) -> bool {
    (byte & 0b1100_0000) == 0b1000_0000
}

impl LogRingBuffer {
    /// Allocates a single fixed `64 KiB` ring buffer on the heap (`0` reallocations ever after).
    #[must_use]
    pub fn new() -> Self {
        const CHUNK_SHIFT: u32 = 10;
        const CHUNK_LEN: usize = 1 << CHUNK_SHIFT;
        const CHUNK_COUNT: usize = LOG_RING_BUFFER_CAPACITY_BYTES >> CHUNK_SHIFT;
        let mut vec = Vec::with_capacity(LOG_RING_BUFFER_CAPACITY_BYTES);
        for _ in 0..CHUNK_COUNT {
            vec.extend([const { AtomicU8::new(0) }; CHUNK_LEN]);
        }
        let buf: Box<[AtomicU8]> = vec.into_boxed_slice();
        let base_ptr_addr = buf.as_ptr() as usize;
        Self {
            buf,
            total_bytes_written: AtomicU64::new(0),
            base_ptr_addr,
        }
    }

    /// Allocates a ring buffer (ignoring caller capacity hint in favor of the fixed `64 KiB` zero-realloc slab).
    #[must_use]
    pub fn with_capacity(_capacity_bytes: usize) -> Self {
        Self::new()
    }

    /// Appends raw bytes to the ring buffer.
    pub fn write_bytes(&self, bytes: &[u8]) {
        let text = String::from_utf8_lossy(bytes);
        let _total = self.append(&text);
    }

    /// Returns a snapshot of the retained ring buffer bytes.
    #[must_use]
    pub fn snapshot(&self) -> Vec<u8> {
        self.latest_tail().into_bytes()
    }

    /// Returns the fixed heap address of the underlying `64 KiB` buffer (`0` reallocations invariant).
    #[must_use]
    pub fn data_ptr_addr(&self) -> usize {
        self.buf.as_ptr() as usize
    }

    /// Returns `true` if the underlying `64 KiB` backing array has never reallocated since construction.
    #[must_use]
    pub fn has_zero_reallocations(&self) -> bool {
        self.data_ptr_addr() == self.base_ptr_addr
    }

    /// Monotonic total bytes written since task start (`Ordering::Acquire`).
    #[must_use]
    pub fn total_bytes_written(&self) -> u64 {
        self.total_bytes_written.load(Ordering::Acquire)
    }

    /// Number of bytes currently retained in the `64 KiB` circular buffer (`<= 65,536`).
    #[must_use]
    pub fn retained_bytes(&self) -> usize {
        ring_bounded_len(self.total_bytes_written.load(Ordering::Acquire))
    }

    /// Wait-free single-writer append into the `64 KiB` circular ring buffer (`0` heap allocations).
    ///
    /// Returns the updated monotonic `total_bytes_written` watermark.
    pub fn append(&self, chunk: &str) -> u64 {
        let bytes = chunk.as_bytes();
        if bytes.is_empty() {
            return self.total_bytes_written.load(Ordering::Acquire);
        }
        let prev = self.total_bytes_written.load(Ordering::Relaxed);
        // If `bytes` is larger than 64 KiB, only the newest 64 KiB need to be copied into the ring.
        let skip = bytes.len().saturating_sub(LOG_RING_BUFFER_CAPACITY_BYTES);
        let start_pos = prev.wrapping_add(skip as u64);
        // Walk the ring from `start_pos`, wrapping once at most (`newest.len <= capacity`).
        let (wrapped, first) = self.buf.split_at(ring_slot(start_pos));
        let newest = bytes.iter().skip(skip);
        for (slot, &b) in first.iter().chain(wrapped).zip(newest) {
            slot.store(b, Ordering::Relaxed);
        }
        let next_total = prev.saturating_add(bytes.len() as u64);
        self.total_bytes_written
            .store(next_total, Ordering::Release);
        next_total
    }

    /// Reads the newest retained bytes (`<= 64 KiB`) as valid UTF-8, advancing past any overwritten
    /// multi-byte UTF-8 continuation bytes at the ring wrap boundary.
    #[must_use]
    pub fn latest_tail(&self) -> String {
        let total = self.total_bytes_written.load(Ordering::Acquire);
        if total == 0 {
            return String::new();
        }
        let oldest = total.saturating_sub(LOG_RING_BUFFER_CAPACITY_U64);
        self.read_utf8_range(oldest, total, oldest > 0)
    }

    /// Returns `(total_bytes_written, single_line_preview)` containing only the single most recent
    /// non-empty line clamped to `<= max_chars` Unicode characters (`\n`/`\r` stripped), preventing
    /// periodic progress alarms from overwhelming the agent context window.
    #[must_use]
    pub fn latest_single_line_preview(&self, max_chars: usize) -> (u64, String) {
        let total = self.total_bytes_written.load(Ordering::Acquire);
        if total == 0 {
            return (0, String::new());
        }
        let oldest = total.saturating_sub(LOG_RING_BUFFER_CAPACITY_U64);
        let tail = self.read_utf8_range(oldest, total, oldest > 0);
        let last_line = tail
            .lines()
            .rev()
            .map(str::trim)
            .find(|line| !line.is_empty())
            .unwrap_or("");
        let mut preview = String::new();
        let mut char_count = 0usize;
        for ch in last_line.chars() {
            if ch == '\n' || ch == '\r' {
                continue;
            }
            if char_count >= max_chars {
                preview.push_str("...");
                break;
            }
            preview.push(ch);
            char_count = char_count.saturating_add(1);
        }
        (total, preview)
    }

    /// Wait-free `Ordering::Acquire` UTF-8 window slice for `manage_tasks(action="logs")`.
    ///
    /// The second tuple element is the monotonic `total_bytes_written` watermark narrowed to
    /// `usize`; a watermark beyond this platform's `usize` (32-bit targets after 4 GiB of logs)
    /// is reported as `PLATFORM_BYTE_COUNTER_CEILING` and logged.
    #[must_use]
    pub fn slice_window(&self, window: LogWindow) -> (String, usize, OutputWindowCompleteness) {
        let total = self.total_bytes_written.load(Ordering::Acquire);
        let oldest = total.saturating_sub(LOG_RING_BUFFER_CAPACITY_U64);
        let (slice_str, end) = if let Some(n_lines) = window.tail_lines {
            let full_tail = self.read_utf8_range(oldest, total, oldest > 0);
            let collected: Vec<&str> = full_tail.lines().rev().take(n_lines).collect();
            let mut joined = String::new();
            for (idx, line) in collected.into_iter().rev().enumerate() {
                if idx > 0 {
                    joined.push('\n');
                }
                joined.push_str(line);
            }
            (joined, total)
        } else {
            let start = window.since_byte_offset.max(oldest).min(total);
            let cap = window.max_bytes.min(MAX_LOG_WINDOW_BYTES) as u64;
            let end = start.saturating_add(cap).min(total);
            (self.read_utf8_range(start, end, start > 0), end)
        };
        let completeness =
            if slice_str.len() <= INLINE_LOG_COMPLETENESS_BYTES && end == total && oldest == 0 {
                OutputWindowCompleteness::CompleteInline {
                    body: slice_str.clone(),
                }
            } else {
                let head: String = slice_str.chars().take(256).collect();
                let tail: String = slice_str
                    .chars()
                    .rev()
                    .take(512)
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                    .collect();
                OutputWindowCompleteness::TruncatedWithPointer {
                    head_preview: head,
                    tail_preview: tail,
                    next_offset: end,
                }
            };
        let total_usize = match usize::try_from(total) {
            Ok(v) => v,
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    total,
                    "total_bytes_written exceeds usize on this platform; reporting the ceiling"
                );
                PLATFORM_BYTE_COUNTER_CEILING
            }
        };
        (slice_str, total_usize, completeness)
    }

    fn read_utf8_range(&self, start: u64, end: u64, align_leading_utf8: bool) -> String {
        // Callers clamp `start >= total - capacity`, so the span is ring-bounded.
        let len = ring_bounded_len(end.saturating_sub(start));
        if len == 0 {
            return String::new();
        }
        let (wrapped, first) = self.buf.split_at(ring_slot(start));
        let ring_bytes = first
            .iter()
            .chain(wrapped)
            .take(len)
            .map(|slot| slot.load(Ordering::Relaxed));
        let raw: Vec<u8> = if align_leading_utf8 {
            // Skip continuation bytes whose lead byte was already overwritten by the ring wrap.
            ring_bytes
                .skip_while(|byte| is_utf8_continuation_byte(*byte))
                .collect()
        } else {
            ring_bytes.collect()
        };
        match std::str::from_utf8(&raw) {
            Ok(s) => s.to_owned(),
            Err(err) => {
                // Keep the longest valid prefix; the tail may hold a partially written character.
                let (valid, _incomplete_tail) = raw.split_at(err.valid_up_to());
                String::from_utf8_lossy(valid).into_owned()
            }
        }
    }
}

/// Lock-free atomic park state of an agent run (`#[repr(u8)]`, `L72.F.5`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunParkState {
    /// Turn is actively executing or draining messages (`0`).
    Active = 0,
    /// Turn is parked in `IdleAwaitingInbox` waiting for a producer wakeup (`1`).
    Parked = 1,
    /// A winning producer thread transitioned `Parked -> Waking` (`2`) and notified the task.
    Waking = 2,
}

impl RunParkState {
    const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Parked,
            2 => Self::Waking,
            _ => Self::Active,
        }
    }
}

/// Cache-line-aligned atomic wrapper around [`RunParkState`] (`#[repr(align(64))]`).
#[repr(align(64))]
#[derive(Debug, Default)]
pub struct AtomicParkState(AtomicU8);

impl AtomicParkState {
    /// Creates a new [`AtomicParkState`] initialized to `initial`.
    #[must_use]
    pub const fn new(initial: RunParkState) -> Self {
        Self(AtomicU8::new(initial as u8))
    }

    /// Loads the current [`RunParkState`].
    #[inline]
    #[must_use]
    pub fn load(&self, order: Ordering) -> RunParkState {
        RunParkState::from_u8(self.0.load(order))
    }

    /// Returns `true` if the current state is [`RunParkState::Parked`].
    #[inline]
    #[must_use]
    pub fn is_parked(&self) -> bool {
        self.0.load(Ordering::Acquire) == (RunParkState::Parked as u8)
    }

    /// Stores `state` into the atomic byte.
    #[inline]
    pub fn store(&self, state: RunParkState, order: Ordering) {
        self.0.store(state as u8, order);
    }

    /// Atomically transitions `current -> new`, returning the previous state.
    ///
    /// # Errors
    /// Returns the actual [`RunParkState`] if the atomic byte did not equal `current`.
    #[inline]
    pub fn compare_exchange(
        &self,
        current: RunParkState,
        new: RunParkState,
        success: Ordering,
        failure: Ordering,
    ) -> Result<RunParkState, RunParkState> {
        self.0
            .compare_exchange(current as u8, new as u8, success, failure)
            .map(RunParkState::from_u8)
            .map_err(RunParkState::from_u8)
    }
}

#[repr(align(64))]
#[derive(Debug, Default)]
struct CacheAlignedAtomicU64(AtomicU64);

/// Wait-free $O(1)$ activity snapshot returned by [`RunInboxSlot::activity_snapshot`] and [`crate::inbox::AgentInbox::activity_snapshot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InboxActivitySnapshot {
    /// Currently queued unread inbox messages.
    pub queued_messages: u64,
    /// Monotonic total messages delivered to this slot.
    pub total_delivered: u64,
    /// Monotonic total messages drained from this slot.
    pub total_drained: u64,
    /// Number of `Parked -> Waking` CAS wakeup transitions triggered.
    pub wake_transitions: u64,
    /// Current `RunParkState` of the run.
    pub park_state: RunParkState,
}

/// Per-run lock-free inbox slot (`ArrayQueue<AgentInboxMessage>` + `AtomicParkState` + `Notify`, `L72.F.5`).
pub struct RunInboxSlot {
    queue: ArrayQueue<AgentInboxMessage>,
    overflow: SegQueue<AgentInboxMessage>,
    park_state: AtomicParkState,
    notify: Notify,
    delivered_seq: CacheAlignedAtomicU64,
    drained_seq: CacheAlignedAtomicU64,
    wake_transitions: CacheAlignedAtomicU64,
}

impl std::fmt::Debug for RunInboxSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let snap = self.activity_snapshot();
        f.debug_struct("RunInboxSlot")
            .field("queued", &snap.queued_messages)
            .field("park_state", &snap.park_state)
            .finish_non_exhaustive()
    }
}

impl Default for RunInboxSlot {
    fn default() -> Self {
        Self::new()
    }
}

impl RunInboxSlot {
    /// Creates a new lock-free [`RunInboxSlot`] with a preallocated `256`-entry [`ArrayQueue`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            queue: ArrayQueue::new(MAX_INBOX_QUEUE_DEPTH),
            overflow: SegQueue::new(),
            park_state: AtomicParkState::new(RunParkState::Active),
            notify: Notify::new(),
            delivered_seq: CacheAlignedAtomicU64(AtomicU64::new(0)),
            drained_seq: CacheAlignedAtomicU64(AtomicU64::new(0)),
            wake_transitions: CacheAlignedAtomicU64(AtomicU64::new(0)),
        }
    }

    /// Enqueues `message` into the lock-free `ArrayQueue` and executes
    /// `compare_exchange(RunParkState::Parked, RunParkState::Waking, Ordering::AcqRel, Ordering::Acquire)`
    /// so only the winning producer thread calls `notify.notify_one`.
    #[inline]
    pub fn deliver(&self, message: AgentInboxMessage) -> bool {
        self.delivered_seq.0.fetch_add(1, Ordering::Release);
        if let Err(returned) = self.queue.push(message) {
            self.overflow.push(returned);
        }
        if self.park_state.is_parked() && self.try_claim_wakeup() {
            self.wake_transitions.0.fetch_add(1, Ordering::Relaxed);
            self.notify.notify_one();
            return true;
        }
        self.notify.notify_waiters();
        false
    }

    /// Attempts the `Parked -> Waking` CAS; only the winning producer observes `true`.
    #[inline]
    fn try_claim_wakeup(&self) -> bool {
        match self.park_state.compare_exchange(
            RunParkState::Parked,
            RunParkState::Waking,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_previous) => true,
            Err(observed) => {
                // Another producer already claimed the wakeup or the run is not parked.
                tracing::trace!(?observed, "lost the Parked -> Waking wakeup race");
                false
            }
        }
    }

    /// Enqueues `message` into the lock-free `ArrayQueue` without transitioning `Parked -> Waking`
    /// (used when `WakePolicy::All` still has remaining unsettled handles in `pending_handles`, `L72.B.5`).
    #[inline]
    pub fn enqueue_without_waking(&self, message: AgentInboxMessage) {
        self.delivered_seq.0.fetch_add(1, Ordering::Release);
        if let Err(returned) = self.queue.push(message) {
            self.overflow.push(returned);
        }
    }

    /// Marks the run as `Parked` (`RunParkState::Parked`). If messages are already queued,
    /// immediately transitions to `Waking` and signals `notify` so no wakeup can ever be lost.
    #[inline]
    pub fn mark_parked(&self) {
        self.park_state
            .store(RunParkState::Parked, Ordering::Release);
        let drained = self.drained_seq.0.load(Ordering::Acquire);
        let delivered = self.delivered_seq.0.load(Ordering::Acquire);
        if delivered > drained && self.try_claim_wakeup() {
            self.wake_transitions.0.fetch_add(1, Ordering::Relaxed);
            self.notify.notify_one();
        }
    }

    /// Drains all currently queued messages from the lock-free `ArrayQueue` (and any burst overflow),
    /// resetting `park_state` to `RunParkState::Active`.
    #[must_use]
    pub fn drain(&self) -> Vec<AgentInboxMessage> {
        self.park_state
            .store(RunParkState::Active, Ordering::Release);
        let mut out = Vec::new();
        while let Some(msg) = self.queue.pop() {
            out.push(msg);
        }
        while let Some(msg) = self.overflow.pop() {
            out.push(msg);
        }
        let drained_n = out.len() as u64;
        if drained_n > 0 {
            self.drained_seq.0.fetch_add(drained_n, Ordering::Release);
        }
        out
    }

    /// Returns the current number of items in the primary `ArrayQueue` (`<= MAX_INBOX_QUEUE_DEPTH`).
    #[inline]
    #[must_use]
    pub fn queue_len(&self) -> usize {
        self.queue.len()
    }

    /// Returns the total number of pending items in both queue and overflow.
    #[inline]
    #[must_use]
    pub fn pending_len(&self) -> usize {
        self.queue.len() + self.overflow.len()
    }

    /// Returns a reference to the underlying [`Notify`] primitive.
    #[must_use]
    pub const fn notify(&self) -> &Notify {
        &self.notify
    }

    /// Returns the atomic park state handle.
    #[must_use]
    pub const fn park_state(&self) -> &AtomicParkState {
        &self.park_state
    }

    /// Wait-free $O(1)$ activity snapshot (zero locks, zero allocations).
    ///
    /// Loads `drained_seq` with `Ordering::Acquire` *before* `delivered_seq` so that by
    /// happens-before transitivity (`delivered -> queue -> drained`), `total_drained <= total_delivered`
    /// holds monotonically for every concurrent reader.
    #[inline]
    #[must_use]
    pub fn activity_snapshot(&self) -> InboxActivitySnapshot {
        let total_drained = self.drained_seq.0.load(Ordering::Acquire);
        let total_delivered = self.delivered_seq.0.load(Ordering::Acquire);
        InboxActivitySnapshot {
            queued_messages: total_delivered.saturating_sub(total_drained),
            total_delivered,
            total_drained,
            wake_transitions: self.wake_transitions.0.load(Ordering::Acquire),
            park_state: self.park_state.load(Ordering::Acquire),
        }
    }
}
