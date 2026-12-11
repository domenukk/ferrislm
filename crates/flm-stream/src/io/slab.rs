//! Lock-free set-associative ticket completion slab and audit call-log ring for [`super::IoPool`].

use crate::residency::Ticket;

/// Maximum number of in-flight tickets per slab way (must be >= `DEFAULT_QUEUE_CAPACITY` * 2).
pub(super) const SLAB_CAPACITY: usize = 4096;

/// Associativity per slab bucket so modulo-`SLAB_CAPACITY` wraparound tickets never clobber
/// concurrently pending tickets or their deferred timeline semaphore targets.
pub(super) const SLAB_WAYS: usize = 16;
const DEFERRED_SIGNAL_MASK: u64 = 0xFFFF_FFFF;
const DEFERRED_OWNER_SHIFT: u32 = 32;

/// Strongly-typed index and generation tag into the fixed-capacity ticket completion slab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TicketSlot {
    /// Slab array index (`ticket_id % SLAB_CAPACITY`).
    pub index: usize,
    /// Full 64-bit ticket ID used to prevent modulo-4096 wraparound state aliasing.
    pub ticket_id: u64,
}

/// Status of an I/O task executed by the background worker pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TaskState {
    /// Slot is empty and available for a new ticket.
    Empty = 0,
    /// Task is queued or in flight.
    Pending = 1,
    /// Task completed successfully and expert weights are resident.
    Completed = 2,
    /// Task failed (error details are logged by the worker).
    Failed = 3,
}

impl TaskState {
    #[must_use]
    pub(super) const fn from_u8(val: u8) -> Self {
        match val {
            1 => Self::Pending,
            2 => Self::Completed,
            3 => Self::Failed,
            _ => Self::Empty,
        }
    }
}

#[derive(Debug)]
struct SlabWay {
    packed_state: std::sync::atomic::AtomicU64,
    deferred_timeline_signal: std::sync::atomic::AtomicU64,
}

impl SlabWay {
    const fn new() -> Self {
        Self {
            packed_state: std::sync::atomic::AtomicU64::new(0),
            deferred_timeline_signal: std::sync::atomic::AtomicU64::new(0),
        }
    }
}

/// Pre-allocated, fixed-capacity set-associative slab of atomics for ticket completion state.
#[derive(Debug)]
pub(super) struct TicketSlab {
    buckets: Box<[[SlabWay; SLAB_WAYS]]>,
}

impl TicketSlab {
    #[must_use]
    pub(super) fn new() -> Self {
        Self {
            buckets: (0..SLAB_CAPACITY)
                .map(|_idx| std::array::from_fn(|_way| SlabWay::new()))
                .collect(),
        }
    }

    #[must_use]
    pub(super) const fn slot(ticket: &Ticket) -> TicketSlot {
        const _: () = assert!(SLAB_CAPACITY == 4096);
        let ticket_id = ticket.id.get();
        let [b0, b1, ..] = ticket_id.to_le_bytes();
        let mut idx_bytes = [0u8; size_of::<usize>()];
        idx_bytes[0] = b0;
        idx_bytes[1] = b1 & 0x0F;
        let index = usize::from_le_bytes(idx_bytes);
        TicketSlot { index, ticket_id }
    }

    const fn owner_tag(ticket_id: u64) -> u64 {
        ticket_id & DEFERRED_SIGNAL_MASK
    }

    fn find_way(&self, slot: TicketSlot) -> Option<&SlabWay> {
        let ways = self.buckets.get(slot.index)?;
        for way in ways {
            let packed = way.packed_state.load(std::sync::atomic::Ordering::SeqCst);
            if packed != 0 && (packed >> 2) == slot.ticket_id {
                return Some(way);
            }
        }
        None
    }

    #[must_use]
    pub(super) fn get(&self, slot: TicketSlot) -> TaskState {
        let Some(way) = self.find_way(slot) else {
            return TaskState::Empty;
        };
        let packed = way.packed_state.load(std::sync::atomic::Ordering::SeqCst);
        if (packed >> 2) != slot.ticket_id {
            return TaskState::Empty;
        }
        let state_bits = (packed & 0b11) as u8;
        TaskState::from_u8(state_bits)
    }

    fn clear_stale_deferred_signal(way: &SlabWay, owner_tag: u64) {
        loop {
            let old_def = way
                .deferred_timeline_signal
                .load(std::sync::atomic::Ordering::SeqCst);
            if old_def == 0 || (old_def >> DEFERRED_OWNER_SHIFT) == owner_tag {
                break;
            }
            match way.deferred_timeline_signal.compare_exchange(
                old_def,
                0,
                std::sync::atomic::Ordering::SeqCst,
                std::sync::atomic::Ordering::SeqCst,
            ) {
                Ok(_prev) => break,
                Err(observed) => {
                    std::hint::black_box(observed);
                }
            }
        }
    }

    /// Update an existing ticket state or claim an available (`Empty`/`Completed`/`Failed`) way.
    ///
    /// Returns `false` if `slot` is not already present and all [`SLAB_WAYS`] in `slot.index`
    /// currently hold live [`TaskState::Pending`] tickets for other IDs (never overwriting a
    /// live pending ticket or touching `deferred_timeline_signal` prior to winning CAS).
    pub(super) fn try_set(&self, slot: TicketSlot, state: TaskState) -> bool {
        let Some(ways) = self.buckets.get(slot.index) else {
            return false;
        };
        if state == TaskState::Empty {
            if let Some(way) = self.find_way(slot) {
                loop {
                    let cur = way.packed_state.load(std::sync::atomic::Ordering::SeqCst);
                    if cur == 0 || (cur >> 2) != slot.ticket_id {
                        break;
                    }
                    let old_def = way
                        .deferred_timeline_signal
                        .load(std::sync::atomic::Ordering::SeqCst);
                    if old_def != 0
                        && (old_def >> DEFERRED_OWNER_SHIFT) == Self::owner_tag(slot.ticket_id)
                    {
                        match way.deferred_timeline_signal.compare_exchange(
                            old_def,
                            0,
                            std::sync::atomic::Ordering::SeqCst,
                            std::sync::atomic::Ordering::SeqCst,
                        ) {
                            Ok(_prev) => {}
                            Err(observed) => {
                                std::hint::black_box(observed);
                            }
                        }
                    }
                    match way.packed_state.compare_exchange(
                        cur,
                        0,
                        std::sync::atomic::Ordering::SeqCst,
                        std::sync::atomic::Ordering::SeqCst,
                    ) {
                        Ok(_prev) => break,
                        Err(observed) => {
                            std::hint::black_box(observed);
                        }
                    }
                }
            }
            return true;
        }
        let next_packed = (slot.ticket_id << 2) | u64::from(state as u8);
        let owner_tag = Self::owner_tag(slot.ticket_id);
        if let Some(way) = self.find_way(slot) {
            loop {
                let cur = way.packed_state.load(std::sync::atomic::Ordering::SeqCst);
                if cur == 0 || (cur >> 2) != slot.ticket_id {
                    break;
                }
                match way.packed_state.compare_exchange(
                    cur,
                    next_packed,
                    std::sync::atomic::Ordering::SeqCst,
                    std::sync::atomic::Ordering::SeqCst,
                ) {
                    Ok(_prev) => {
                        if state == TaskState::Pending {
                            way.deferred_timeline_signal
                                .store(0, std::sync::atomic::Ordering::SeqCst);
                        }
                        return true;
                    }
                    Err(observed) => {
                        std::hint::black_box(observed);
                    }
                }
            }
        }
        for way in ways {
            if way.packed_state.load(std::sync::atomic::Ordering::SeqCst) == 0 {
                match way.packed_state.compare_exchange(
                    0,
                    next_packed,
                    std::sync::atomic::Ordering::SeqCst,
                    std::sync::atomic::Ordering::SeqCst,
                ) {
                    Ok(_prev) => {
                        Self::clear_stale_deferred_signal(way, owner_tag);
                        return true;
                    }
                    Err(observed) => {
                        std::hint::black_box(observed);
                    }
                }
            }
        }
        for way in ways {
            let cur = way.packed_state.load(std::sync::atomic::Ordering::SeqCst);
            let cur_state = TaskState::from_u8((cur & 0b11) as u8);
            if cur_state != TaskState::Pending {
                let old_def = way
                    .deferred_timeline_signal
                    .load(std::sync::atomic::Ordering::SeqCst);
                if old_def != 0
                    && (cur >> 2) != slot.ticket_id
                    && (old_def >> DEFERRED_OWNER_SHIFT) == owner_tag
                {
                    continue;
                }
                match way.packed_state.compare_exchange(
                    cur,
                    next_packed,
                    std::sync::atomic::Ordering::SeqCst,
                    std::sync::atomic::Ordering::SeqCst,
                ) {
                    Ok(_prev) => {
                        Self::clear_stale_deferred_signal(way, owner_tag);
                        return true;
                    }
                    Err(observed) => {
                        std::hint::black_box(observed);
                    }
                }
            }
        }
        false
    }

    pub(super) fn set(&self, slot: TicketSlot, state: TaskState) {
        if !self.try_set(slot, state) {
            tracing::warn!(
                bucket = slot.index,
                ticket_id = slot.ticket_id,
                ?state,
                "TicketSlab::set found all ways Pending; refusing to overwrite active ticket"
            );
        }
    }

    pub(super) fn set_deferred_timeline_signal(&self, slot: TicketSlot, target: u64) {
        if let Some(way) = self.find_way(slot) {
            let tagged = (Self::owner_tag(slot.ticket_id) << DEFERRED_OWNER_SHIFT)
                | (target & DEFERRED_SIGNAL_MASK);
            way.deferred_timeline_signal
                .store(tagged, std::sync::atomic::Ordering::SeqCst);
        }
    }

    #[must_use]
    pub(super) fn take_deferred_timeline_signal(&self, slot: TicketSlot) -> u64 {
        let Some(way) = self.find_way(slot) else {
            return 0;
        };
        let raw = way
            .deferred_timeline_signal
            .swap(0, std::sync::atomic::Ordering::SeqCst);
        if raw != 0 && (raw >> DEFERRED_OWNER_SHIFT) == Self::owner_tag(slot.ticket_id) {
            raw & DEFERRED_SIGNAL_MASK
        } else {
            0
        }
    }
}

/// Bounded ring capacity for lock-free [`super::IoPool::call_log`] auditing (`L174.B.2`).
pub const CALL_LOG_RING_CAPACITY: usize = 256;
const CALL_LOG_TAG_EMPTY: u8 = 0;
const CALL_LOG_TAG_WAIT_TICKETS: u8 = 1;
const CALL_LOG_TAG_WAIT_TICKETS_ASYNC: u8 = 2;
const CALL_LOG_TAG_SUBMIT_BATCH: u8 = 3;

#[derive(Debug)]
struct CallLogSlot {
    seq: std::sync::atomic::AtomicU64,
    ticket_count: std::sync::atomic::AtomicUsize,
    tag: std::sync::atomic::AtomicU8,
}

/// Lock-free fixed-capacity ring buffer recording recent [`crate::timeline_gate::IoPoolCall`] events (`L174.B.2`).
#[derive(Debug)]
pub(super) struct CallLogRing {
    slots: [CallLogSlot; CALL_LOG_RING_CAPACITY],
    write_cursor: std::sync::atomic::AtomicU64,
    clear_cursor: std::sync::atomic::AtomicU64,
}

impl CallLogRing {
    #[must_use]
    pub(super) fn new() -> Self {
        Self {
            slots: std::array::from_fn(|_idx| CallLogSlot {
                seq: std::sync::atomic::AtomicU64::new(0),
                ticket_count: std::sync::atomic::AtomicUsize::new(0),
                tag: std::sync::atomic::AtomicU8::new(CALL_LOG_TAG_EMPTY),
            }),
            write_cursor: std::sync::atomic::AtomicU64::new(0),
            clear_cursor: std::sync::atomic::AtomicU64::new(0),
        }
    }

    #[must_use]
    const fn slot_index(seq: u64) -> usize {
        const _: () = assert!(CALL_LOG_RING_CAPACITY == 256);
        let [b0, ..] = seq.to_le_bytes();
        b0 as usize
    }

    pub(super) fn push(&self, call: &crate::timeline_gate::IoPoolCall) {
        let (tag, count) = match *call {
            crate::timeline_gate::IoPoolCall::WaitTickets { ticket_count } => {
                (CALL_LOG_TAG_WAIT_TICKETS, ticket_count)
            }
            crate::timeline_gate::IoPoolCall::WaitTicketsAsync { ticket_count } => {
                (CALL_LOG_TAG_WAIT_TICKETS_ASYNC, ticket_count)
            }
            crate::timeline_gate::IoPoolCall::SubmitBatch { ticket_count } => {
                (CALL_LOG_TAG_SUBMIT_BATCH, ticket_count)
            }
        };
        let seq = self
            .write_cursor
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if let Some(slot) = self.slots.get(Self::slot_index(seq)) {
            slot.ticket_count
                .store(count, std::sync::atomic::Ordering::Relaxed);
            slot.tag.store(tag, std::sync::atomic::Ordering::Relaxed);
            slot.seq
                .store(seq.wrapping_add(1), std::sync::atomic::Ordering::Release);
        }
    }

    pub(super) fn clear(&self) {
        let now = self.write_cursor.load(std::sync::atomic::Ordering::Acquire);
        self.clear_cursor
            .store(now, std::sync::atomic::Ordering::Release);
    }

    #[must_use]
    pub(super) fn snapshot(&self) -> Vec<crate::timeline_gate::IoPoolCall> {
        let end = self.write_cursor.load(std::sync::atomic::Ordering::Acquire);
        let clear = self.clear_cursor.load(std::sync::atomic::Ordering::Acquire);
        let start = end.saturating_sub(CALL_LOG_RING_CAPACITY as u64).max(clear);
        let mut out = Vec::with_capacity(CALL_LOG_RING_CAPACITY);
        for seq in start..end {
            let Some(slot) = self.slots.get(Self::slot_index(seq)) else {
                continue;
            };
            if slot.seq.load(std::sync::atomic::Ordering::Acquire) != seq.wrapping_add(1) {
                continue;
            }
            let tag = slot.tag.load(std::sync::atomic::Ordering::Relaxed);
            let ticket_count = slot.ticket_count.load(std::sync::atomic::Ordering::Relaxed);
            let decoded = match tag {
                CALL_LOG_TAG_WAIT_TICKETS => {
                    Some(crate::timeline_gate::IoPoolCall::WaitTickets { ticket_count })
                }
                CALL_LOG_TAG_WAIT_TICKETS_ASYNC => {
                    Some(crate::timeline_gate::IoPoolCall::WaitTicketsAsync { ticket_count })
                }
                CALL_LOG_TAG_SUBMIT_BATCH => {
                    Some(crate::timeline_gate::IoPoolCall::SubmitBatch { ticket_count })
                }
                _ => None,
            };
            if let Some(call) = decoded {
                out.push(call);
            }
        }
        out
    }
}
