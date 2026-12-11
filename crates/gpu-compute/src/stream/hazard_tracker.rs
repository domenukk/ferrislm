//! Fine-grained sub-buffer range hazard tracking and barrier scheduling (`L142.A.3`, `L152.B.1`).

#![forbid(unsafe_code)]

use core::fmt;

use crate::{
    buffer::{Binding, BufferHandle, BufferRef},
    kernel::KernelId,
    recorder::Stage,
};

/// How a compute dispatch or transfer accesses a bound buffer range (`L142.A.3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BufferAccess {
    /// Read-only access (`var<storage, read>` or `var<uniform>`).
    Read,
    /// Write access (`var<storage, read_write>` or copy destination).
    Write,
    /// Explicit combined read-and-write access.
    ReadWrite,
}

impl BufferAccess {
    /// Returns `true` if this access reads from the buffer range.
    #[must_use]
    pub const fn reads(self) -> bool {
        matches!(self, Self::Read | Self::ReadWrite)
    }

    /// Returns `true` if this access writes to the buffer range.
    #[must_use]
    pub const fn writes(self) -> bool {
        matches!(self, Self::Write | Self::ReadWrite)
    }
}

/// A contiguous byte range within a device buffer identified by [`BufferHandle`] (`L142.A.3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferRange {
    /// Opaque handle of the underlying [`crate::buffer::DeviceBuffer`].
    pub handle: BufferHandle,
    /// Starting byte offset within the buffer.
    pub offset_bytes: u64,
    /// Length of the range in bytes.
    pub size_bytes: u64,
}

impl BufferRange {
    /// Creates a new [`BufferRange`].
    #[must_use]
    pub const fn new(handle: BufferHandle, offset_bytes: u64, size_bytes: u64) -> Self {
        Self {
            handle,
            offset_bytes,
            size_bytes,
        }
    }

    /// Extracts the [`BufferRange`] covered by a [`Binding`].
    #[must_use]
    pub fn from_binding(binding: &dyn Binding) -> Self {
        Self::new(
            binding.buffer().handle(),
            binding
                .buffer()
                .suballocation_offset_bytes()
                .saturating_add(binding.offset_bytes()),
            binding.size_bytes(),
        )
    }

    /// Extracts the [`BufferRange`] covered by a [`BufferRef`].
    #[must_use]
    pub fn from_buffer_ref(buffer_ref: &BufferRef<'_>) -> Self {
        Self::new(
            buffer_ref.buffer.handle(),
            buffer_ref
                .buffer
                .suballocation_offset_bytes()
                .saturating_add(buffer_ref.offset_bytes),
            buffer_ref.len_bytes,
        )
    }

    /// Starting byte offset within the buffer.
    #[must_use]
    pub const fn start_bytes(&self) -> u64 {
        self.offset_bytes
    }

    /// Exclusive end byte offset (`offset_bytes + size_bytes`, saturated).
    #[must_use]
    pub const fn end_bytes(&self) -> u64 {
        self.offset_bytes.saturating_add(self.size_bytes)
    }

    /// Half-open byte interval `[offset, offset + size)`.
    #[must_use]
    pub const fn byte_range(&self) -> core::ops::Range<u64> {
        self.offset_bytes..self.end_bytes()
    }

    /// Returns `true` if `self` and `other` refer to the same buffer and their byte intervals overlap.
    #[must_use]
    pub const fn overlaps(&self, other: &Self) -> bool {
        if self.handle.0 != other.handle.0 || self.size_bytes == 0 || other.size_bytes == 0 {
            return false;
        }
        self.offset_bytes < other.end_bytes() && other.offset_bytes < self.end_bytes()
    }

    /// Returns the overlapping byte sub-range when `self.overlaps(other)` is `true`.
    #[must_use]
    pub const fn intersection(&self, other: &Self) -> Self {
        let start = if self.offset_bytes > other.offset_bytes {
            self.offset_bytes
        } else {
            other.offset_bytes
        };
        let self_end = self.end_bytes();
        let other_end = other.end_bytes();
        let end = if self_end < other_end {
            self_end
        } else {
            other_end
        };
        Self::new(self.handle, start, end.saturating_sub(start))
    }
}

/// A buffer byte range paired with its [`BufferAccess`] direction (`L142.A.3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferRangeAccess {
    /// Target buffer byte range.
    pub range: BufferRange,
    /// Access direction (`Read`, `Write`, or `ReadWrite`).
    pub access: BufferAccess,
}

impl BufferRangeAccess {
    /// Creates a new [`BufferRangeAccess`].
    #[must_use]
    pub const fn new(range: BufferRange, access: BufferAccess) -> Self {
        Self { range, access }
    }

    /// Creates a read-only [`BufferRangeAccess`].
    #[must_use]
    pub const fn read(range: BufferRange) -> Self {
        Self::new(range, BufferAccess::Read)
    }

    /// Creates a write [`BufferRangeAccess`].
    #[must_use]
    pub const fn write(range: BufferRange) -> Self {
        Self::new(range, BufferAccess::Write)
    }

    /// Creates a combined read-and-write [`BufferRangeAccess`].
    #[must_use]
    pub const fn read_write(range: BufferRange) -> Self {
        Self::new(range, BufferAccess::ReadWrite)
    }
}

/// Classification of a memory dependency hazard between dispatches (`L142.A.3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HazardKind {
    /// Read-after-write (RAW): a dispatch reads a buffer range written since the last barrier.
    ReadAfterWrite,
    /// Write-after-read (WAR): a dispatch writes a buffer range read since the last barrier.
    WriteAfterRead,
    /// Write-after-write (WAW): a dispatch writes a buffer range written since the last barrier.
    WriteAfterWrite,
}

impl fmt::Display for HazardKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ReadAfterWrite => f.write_str("RAW"),
            Self::WriteAfterRead => f.write_str("WAR"),
            Self::WriteAfterWrite => f.write_str("WAW"),
        }
    }
}

/// Details of a memory hazard that required a compute barrier before a dispatch (`L142.A.3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DetectedHazard {
    /// Hazard classification (`ReadAfterWrite`, `WriteAfterRead`, or `WriteAfterWrite`).
    pub kind: HazardKind,
    /// Overlapping buffer sub-range that triggered the hazard.
    pub range: BufferRange,
}

impl DetectedHazard {
    /// Starting byte offset of the overlapping hazard range.
    #[must_use]
    pub const fn offset(&self) -> u64 {
        self.range.offset_bytes
    }

    /// Length in bytes of the overlapping hazard range.
    #[must_use]
    pub const fn size(&self) -> u64 {
        self.range.size_bytes
    }

    /// Exclusive end byte offset of the overlapping hazard range.
    #[must_use]
    pub const fn end(&self) -> u64 {
        self.range.end_bytes()
    }

    /// Half-open byte interval `[offset, offset + size)`.
    #[must_use]
    pub const fn byte_range(&self) -> core::ops::Range<u64> {
        self.range.byte_range()
    }
}

/// Fine-grained sub-buffer hazard record tracking exact byte offset range `[offset, offset + size)` (`L152.B.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SubBufferHazardRecord {
    /// Hazard classification (`RAW`, `WAR`, or `WAW`).
    pub kind: HazardKind,
    /// Opaque buffer handle.
    pub buffer_handle: BufferHandle,
    /// Starting byte offset of the hazard interval.
    pub offset_bytes: u64,
    /// Byte length of the hazard interval.
    pub size_bytes: u64,
}

impl SubBufferHazardRecord {
    /// Creates a new [`SubBufferHazardRecord`].
    #[must_use]
    pub const fn new(
        kind: HazardKind,
        buffer_handle: BufferHandle,
        offset_bytes: u64,
        size_bytes: u64,
    ) -> Self {
        Self {
            kind,
            buffer_handle,
            offset_bytes,
            size_bytes,
        }
    }

    /// Converts a [`DetectedHazard`] into a [`SubBufferHazardRecord`].
    #[must_use]
    pub const fn from_hazard(hazard: DetectedHazard) -> Self {
        Self {
            kind: hazard.kind,
            buffer_handle: hazard.range.handle,
            offset_bytes: hazard.range.offset_bytes,
            size_bytes: hazard.range.size_bytes,
        }
    }

    /// Exclusive end byte offset of the hazard interval.
    #[must_use]
    pub const fn end_offset_bytes(&self) -> u64 {
        self.offset_bytes.saturating_add(self.size_bytes)
    }

    /// Half-open byte range `[offset, offset + size)`.
    #[must_use]
    pub const fn byte_range(&self) -> core::ops::Range<u64> {
        self.offset_bytes..self.end_offset_bytes()
    }
}

/// Recorded read/write buffer ranges and barrier decision for a single dispatch (`L142.A.3`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DispatchAccessRecord {
    /// Zero-based dispatch index within the current recording pass.
    pub dispatch_index: usize,
    /// Kernel identifier of the recorded dispatch.
    pub kernel_id: KernelId,
    /// Buffer ranges read by this dispatch.
    pub reads: Vec<BufferRange>,
    /// Buffer ranges written by this dispatch.
    pub writes: Vec<BufferRange>,
    /// Whether a compute barrier was emitted immediately before this dispatch.
    pub barrier_before: bool,
    /// The detected hazard that triggered the barrier before this dispatch, if any.
    pub hazard: Option<DetectedHazard>,
}

/// Trace entry for a compute barrier emitted by `CommandStream` (`L142.A.3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BarrierTraceEntry {
    /// Index of the dispatch immediately following this barrier (or total dispatches if trailing).
    pub before_dispatch_index: usize,
    /// Hazard that triggered this barrier (`None` when forced by `FullBarrier` mode without a hazard).
    pub hazard: Option<DetectedHazard>,
}

/// Barrier insertion policy for a `CommandStream` (`L142.A.3`, `L152.B.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BarrierScheduleMode {
    /// Default mode: tracks buffer read/write ranges per dispatch and inserts a compute barrier
    /// only on RAW, WAR, or WAW overlap, coalescing redundant manual `barrier_compute` calls.
    #[default]
    HazardTracked,
    /// Debug/reference mode: inserts a compute barrier between every pair of consecutive dispatches
    /// and honours trailing manual `barrier_compute` calls.
    FullBarrier,
    /// Gate R mode: forces whole-buffer barrier emission even on disjoint sub-buffer ranges (`L152.B.1`).
    ForceWholeBufferOnDisjoint,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct StagePairBucket {
    reads: Vec<BufferRange>,
    writes: Vec<BufferRange>,
}

impl StagePairBucket {
    const fn new() -> Self {
        Self {
            reads: Vec::new(),
            writes: Vec::new(),
        }
    }

    fn clear(&mut self) {
        self.reads.clear();
        self.writes.clear();
    }

    const fn is_empty(&self) -> bool {
        self.reads.is_empty() && self.writes.is_empty()
    }

    fn push_accesses(&mut self, accesses: &[BufferRangeAccess]) {
        for &item in accesses {
            if item.access.reads() {
                self.reads.push(item.range);
            }
            if item.access.writes() {
                self.writes.push(item.range);
            }
        }
    }

    fn detect_single(&self, access: BufferRangeAccess) -> Option<DetectedHazard> {
        if access.access.reads() {
            for prior_write in &self.writes {
                if access.range.overlaps(prior_write) {
                    return Some(DetectedHazard {
                        kind: HazardKind::ReadAfterWrite,
                        range: access.range.intersection(prior_write),
                    });
                }
            }
        }
        if access.access.writes() {
            for prior_write in &self.writes {
                if access.range.overlaps(prior_write) {
                    return Some(DetectedHazard {
                        kind: HazardKind::WriteAfterWrite,
                        range: access.range.intersection(prior_write),
                    });
                }
            }
            for prior_read in &self.reads {
                if access.range.overlaps(prior_read) {
                    return Some(DetectedHazard {
                        kind: HazardKind::WriteAfterRead,
                        range: access.range.intersection(prior_read),
                    });
                }
            }
        }
        None
    }

    fn detect_into(&self, access: BufferRangeAccess, out: &mut Vec<DetectedHazard>) {
        if access.access.reads() {
            for prior_write in &self.writes {
                if access.range.overlaps(prior_write) {
                    out.push(DetectedHazard {
                        kind: HazardKind::ReadAfterWrite,
                        range: access.range.intersection(prior_write),
                    });
                }
            }
        }
        if access.access.writes() {
            for prior_write in &self.writes {
                if access.range.overlaps(prior_write) {
                    out.push(DetectedHazard {
                        kind: HazardKind::WriteAfterWrite,
                        range: access.range.intersection(prior_write),
                    });
                }
            }
            for prior_read in &self.reads {
                if access.range.overlaps(prior_read) {
                    out.push(DetectedHazard {
                        kind: HazardKind::WriteAfterRead,
                        range: access.range.intersection(prior_read),
                    });
                }
            }
        }
    }
}

/// Tracks unbarriered buffer reads and writes across dispatches and transfers per `(src, dst)` stage pair (`L142.A.3`, `L152.B.1`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HazardTracker {
    compute_to_compute: StagePairBucket,
    compute_to_transfer: StagePairBucket,
    transfer_to_compute: StagePairBucket,
    transfer_to_transfer: StagePairBucket,
    dispatch_log: Vec<DispatchAccessRecord>,
    dispatch_log_len: usize,
    barrier_log: Vec<BarrierTraceEntry>,
    sub_buffer_records: Vec<SubBufferHazardRecord>,
    emitted_barriers: usize,
    elided_barriers: usize,
    coalesced_manual_barriers: usize,
    unbarriered_dispatches: usize,
    access_trace_enabled: bool,
}

impl HazardTracker {
    /// Creates a new empty [`HazardTracker`].
    #[must_use]
    pub const fn new() -> Self {
        Self::with_access_trace(false)
    }

    /// Creates a new [`HazardTracker`] with explicit per-dispatch access range logging (`L174.B.2`).
    #[must_use]
    pub const fn with_access_trace(access_trace_enabled: bool) -> Self {
        Self {
            compute_to_compute: StagePairBucket::new(),
            compute_to_transfer: StagePairBucket::new(),
            transfer_to_compute: StagePairBucket::new(),
            transfer_to_transfer: StagePairBucket::new(),
            dispatch_log: Vec::new(),
            dispatch_log_len: 0,
            barrier_log: Vec::new(),
            sub_buffer_records: Vec::new(),
            emitted_barriers: 0,
            elided_barriers: 0,
            coalesced_manual_barriers: 0,
            unbarriered_dispatches: 0,
            access_trace_enabled,
        }
    }

    /// Enables or disables per-dispatch `reads`/`writes` [`BufferRange`] slice recording (`L174.B.2`).
    ///
    /// Hazard detection remains unconditionally active.
    pub fn set_access_trace_enabled(&mut self, enabled: bool) {
        if self.access_trace_enabled && !enabled {
            for record in &mut self.dispatch_log {
                record.reads = Vec::new();
                record.writes = Vec::new();
            }
        }
        self.access_trace_enabled = enabled;
    }

    /// Returns `true` if per-dispatch `reads`/`writes` [`BufferRange`] logging is enabled (`L174.B.2`).
    #[must_use]
    pub const fn is_access_trace_enabled(&self) -> bool {
        self.access_trace_enabled
    }

    /// Resets all tracked state and counters for a new command recording pass.
    pub fn reset(&mut self) {
        self.clear_pending();
        if self.access_trace_enabled {
            for record in self.dispatch_log.iter_mut().take(self.dispatch_log_len) {
                record.reads.clear();
                record.writes.clear();
            }
        }
        self.dispatch_log_len = 0;
        self.barrier_log.clear();
        self.sub_buffer_records.clear();
        self.emitted_barriers = 0;
        self.elided_barriers = 0;
        self.coalesced_manual_barriers = 0;
    }

    /// Clears pending unbarriered read and write ranges across all GPU stage pairs.
    pub fn clear_pending(&mut self) {
        self.compute_to_compute.clear();
        self.compute_to_transfer.clear();
        self.transfer_to_compute.clear();
        self.transfer_to_transfer.clear();
        self.unbarriered_dispatches = 0;
    }

    /// Clears ONLY the pending hazard bucket satisfied by an execution barrier from `src` to `dst`.
    ///
    /// Host-facing barriers (`Stage::Host`) never clear GPU-to-GPU `(Compute|Transfer -> Compute|Transfer)` hazards.
    pub fn clear_stage_pair(&mut self, src: Stage, dst: Stage) {
        match (src, dst) {
            (Stage::Compute, Stage::Compute) => self.compute_to_compute.clear(),
            (Stage::Compute, Stage::Transfer) => self.compute_to_transfer.clear(),
            (Stage::Transfer, Stage::Compute) => self.transfer_to_compute.clear(),
            (Stage::Transfer, Stage::Transfer) => self.transfer_to_transfer.clear(),
            (Stage::Host, _) | (_, Stage::Host) => {}
        }
        if self.compute_to_compute.is_empty()
            && self.compute_to_transfer.is_empty()
            && self.transfer_to_compute.is_empty()
            && self.transfer_to_transfer.is_empty()
        {
            self.unbarriered_dispatches = 0;
        }
    }

    /// Returns `true` if there is unbarriered activity from `src` awaiting a `(src -> dst)` barrier.
    #[must_use]
    pub const fn has_unbarriered_stage_pair(&self, src: Stage, dst: Stage) -> bool {
        match (src, dst) {
            (Stage::Compute, Stage::Compute) => !self.compute_to_compute.is_empty(),
            (Stage::Compute, Stage::Transfer) => !self.compute_to_transfer.is_empty(),
            (Stage::Transfer, Stage::Compute) => !self.transfer_to_compute.is_empty(),
            (Stage::Transfer, Stage::Transfer) => !self.transfer_to_transfer.is_empty(),
            (Stage::Host, _) | (_, Stage::Host) => false,
        }
    }

    /// Returns `true` if any prior GPU stage has unbarriered reads/writes targeting consumer `dst`.
    #[must_use]
    pub const fn has_unbarriered_for_consumer(&self, dst: Stage) -> bool {
        self.has_unbarriered_stage_pair(Stage::Compute, dst)
            || self.has_unbarriered_stage_pair(Stage::Transfer, dst)
    }

    /// Appends all hazards from `src` to `dst` across `accesses` into `out`.
    pub fn detect_stage_pair_hazards_into(
        &self,
        src: Stage,
        dst: Stage,
        accesses: &[BufferRangeAccess],
        out: &mut Vec<DetectedHazard>,
    ) {
        let bucket = match (src, dst) {
            (Stage::Compute, Stage::Compute) => &self.compute_to_compute,
            (Stage::Compute, Stage::Transfer) => &self.compute_to_transfer,
            (Stage::Transfer, Stage::Compute) => &self.transfer_to_compute,
            (Stage::Transfer, Stage::Transfer) => &self.transfer_to_transfer,
            (Stage::Host, _) | (_, Stage::Host) => return,
        };
        for &access in accesses {
            bucket.detect_into(access, out);
        }
    }

    /// Returns `true` if any dispatch or copy has been recorded since all stage-pair barriers cleared.
    #[must_use]
    pub const fn has_unbarriered_activity(&self) -> bool {
        self.unbarriered_dispatches > 0
            || self.has_unbarriered_for_consumer(Stage::Compute)
            || self.has_unbarriered_for_consumer(Stage::Transfer)
    }

    /// Returns the currently unbarriered `Compute -> Compute` read buffer ranges.
    #[must_use]
    pub fn pending_reads(&self) -> &[BufferRange] {
        &self.compute_to_compute.reads
    }

    /// Returns the currently unbarriered `Compute -> Compute` write buffer ranges.
    #[must_use]
    pub fn pending_writes(&self) -> &[BufferRange] {
        &self.compute_to_compute.writes
    }

    /// Returns the per-dispatch read/write access log for the current/last recording.
    #[must_use]
    pub fn dispatch_log(&self) -> &[DispatchAccessRecord] {
        match self.dispatch_log.get(..self.dispatch_log_len) {
            Some(slice) => slice,
            None => &[],
        }
    }

    /// Returns the trace of emitted compute barriers for the current/last recording.
    #[must_use]
    pub fn barrier_log(&self) -> &[BarrierTraceEntry] {
        &self.barrier_log
    }

    /// Returns the log of fine-grained sub-buffer hazard records (`L152.B.1`).
    #[must_use]
    pub fn sub_buffer_records(&self) -> &[SubBufferHazardRecord] {
        &self.sub_buffer_records
    }

    /// Returns the number of compute barriers emitted in the current/last recording.
    #[must_use]
    pub const fn emitted_barriers(&self) -> usize {
        self.emitted_barriers
    }

    /// Returns the number of inter-dispatch barriers elided in the current/last recording.
    #[must_use]
    pub const fn elided_barriers(&self) -> usize {
        self.elided_barriers
    }

    /// Returns the number of manual `barrier_compute` calls coalesced/deferred by hazard tracking.
    #[must_use]
    pub const fn coalesced_manual_barriers(&self) -> usize {
        self.coalesced_manual_barriers
    }

    /// Checks a single [`BufferRangeAccess`] against unbarriered prior `Compute`/`Transfer` accesses targeting `Compute`.
    #[must_use]
    pub fn detect_access_hazard(&self, access: BufferRangeAccess) -> Option<DetectedHazard> {
        self.compute_to_compute
            .detect_single(access)
            .or_else(|| self.transfer_to_compute.detect_single(access))
    }

    /// Checks a single [`BufferRangeAccess`] against unbarriered prior accesses targeting `Compute` into `out` (`L152.B.1`).
    pub fn detect_access_hazards_into(
        &self,
        access: BufferRangeAccess,
        out: &mut Vec<DetectedHazard>,
    ) {
        self.compute_to_compute.detect_into(access, out);
        self.transfer_to_compute.detect_into(access, out);
    }

    /// Detects all memory hazards across all prior pending reads/writes for a single access (`L152.B.1`).
    #[must_use]
    pub fn detect_access_hazards(&self, access: BufferRangeAccess) -> Vec<DetectedHazard> {
        let mut hazards = Vec::new();
        self.detect_access_hazards_into(access, &mut hazards);
        hazards
    }

    /// Checks all bindings of a prospective dispatch against unbarriered prior reads and writes.
    #[must_use]
    pub fn detect_dispatch_hazard(&self, accesses: &[BufferRangeAccess]) -> Option<DetectedHazard> {
        for &access in accesses {
            if let Some(hazard) = self.detect_access_hazard(access) {
                return Some(hazard);
            }
        }
        None
    }

    /// Appends all hazards across all bindings of a prospective dispatch into `out` (`L152.B.1`).
    pub fn detect_all_dispatch_hazards_into(
        &self,
        accesses: &[BufferRangeAccess],
        out: &mut Vec<DetectedHazard>,
    ) {
        for &access in accesses {
            self.detect_access_hazards_into(access, out);
        }
    }

    /// Detects all hazards across all bindings of a prospective dispatch (`L152.B.1`).
    #[must_use]
    pub fn detect_all_dispatch_hazards(
        &self,
        accesses: &[BufferRangeAccess],
    ) -> Vec<DetectedHazard> {
        let mut all_hazards = Vec::new();
        self.detect_all_dispatch_hazards_into(accesses, &mut all_hazards);
        all_hazards
    }

    /// Returns `true` if all prospective accesses are completely disjoint from prior pending reads and writes (`L152.B.1`).
    #[must_use]
    pub fn is_disjoint_dispatch(&self, accesses: &[BufferRangeAccess]) -> bool {
        self.detect_dispatch_hazard(accesses).is_none()
    }

    /// Records barrier trace and sub-buffer telemetry without wiping un-satisfied stage pairs.
    pub fn record_barrier_telemetry(
        &mut self,
        hazards: &[DetectedHazard],
        fallback_hazard: Option<DetectedHazard>,
    ) {
        let before_dispatch_index = self.dispatch_log_len;
        if hazards.is_empty() {
            if let Some(h) = fallback_hazard {
                self.sub_buffer_records
                    .push(SubBufferHazardRecord::from_hazard(h));
            }
        } else {
            for &h in hazards {
                self.sub_buffer_records
                    .push(SubBufferHazardRecord::from_hazard(h));
            }
        }
        self.emitted_barriers = self.emitted_barriers.saturating_add(1);
        self.barrier_log.push(BarrierTraceEntry {
            before_dispatch_index,
            hazard: hazards.first().copied().or(fallback_hazard),
        });
    }

    /// Records that a compute barrier was emitted before the next dispatch, clearing `Compute -> Compute` and `Transfer -> Compute`.
    pub fn record_barrier(&mut self, hazard: Option<DetectedHazard>) {
        self.clear_stage_pair(Stage::Compute, Stage::Compute);
        self.clear_stage_pair(Stage::Transfer, Stage::Compute);
        self.record_barrier_telemetry(&[], hazard);
    }

    /// Records that a scoped sub-buffer compute barrier was emitted covering only `hazards` (`L152.B.1`).
    ///
    /// Subtracts each barriered byte range in `hazards` from pending `Compute -> Compute` and
    /// `Transfer -> Compute` ranges, preserving any unbarriered buffers and non-overlapping
    /// sub-ranges so subsequent dispatches touching those ranges still receive their required
    /// memory barriers. When `hazards` is empty, behaves as a global compute barrier.
    pub fn record_barriers(&mut self, hazards: &[DetectedHazard]) {
        if hazards.is_empty() {
            self.clear_stage_pair(Stage::Compute, Stage::Compute);
            self.clear_stage_pair(Stage::Transfer, Stage::Compute);
        } else {
            for &h in hazards {
                subtract_range_in_place(&mut self.compute_to_compute.reads, h.range);
                subtract_range_in_place(&mut self.compute_to_compute.writes, h.range);
                subtract_range_in_place(&mut self.transfer_to_compute.reads, h.range);
                subtract_range_in_place(&mut self.transfer_to_compute.writes, h.range);
            }
            if self.compute_to_compute.is_empty()
                && self.compute_to_transfer.is_empty()
                && self.transfer_to_compute.is_empty()
                && self.transfer_to_transfer.is_empty()
            {
                self.unbarriered_dispatches = 0;
            }
        }
        self.record_barrier_telemetry(hazards, None);
    }

    /// Records that a global compute barrier was emitted in response to `hazards`.
    ///
    /// Unlike [`Self::record_barriers`], a global compute barrier flushes and invalidates all
    /// compute-consumer pending reads and writes (`Compute -> Compute` and `Transfer -> Compute`).
    pub fn record_global_barriers(&mut self, hazards: &[DetectedHazard]) {
        self.clear_stage_pair(Stage::Compute, Stage::Compute);
        self.clear_stage_pair(Stage::Transfer, Stage::Compute);
        self.record_barrier_telemetry(hazards, None);
    }

    /// Records that an inter-dispatch barrier was elided because no RAW/WAR/WAW hazard existed.
    pub const fn record_elided_barrier(&mut self) {
        self.elided_barriers = self.elided_barriers.saturating_add(1);
    }

    /// Records that a manual `barrier_compute` call was coalesced into the hazard tracker.
    pub const fn record_manual_barrier_elided(&mut self) {
        self.coalesced_manual_barriers = self.coalesced_manual_barriers.saturating_add(1);
    }

    /// Records the read and write buffer ranges of a `Stage::Compute` dispatch after any pre-dispatch barrier.
    pub fn record_dispatch_accesses(
        &mut self,
        kernel_id: KernelId,
        accesses: &[BufferRangeAccess],
        barrier_before: bool,
        hazard: Option<DetectedHazard>,
    ) {
        self.compute_to_compute.push_accesses(accesses);
        self.compute_to_transfer.push_accesses(accesses);
        let dispatch_index = self.dispatch_log_len;
        if dispatch_index < self.dispatch_log.len() {
            if let Some(record) = self.dispatch_log.get_mut(dispatch_index) {
                record.dispatch_index = dispatch_index;
                record.kernel_id = kernel_id;
                record.reads.clear();
                record.writes.clear();
                if self.access_trace_enabled {
                    for &item in accesses {
                        if item.access.reads() {
                            record.reads.push(item.range);
                        }
                        if item.access.writes() {
                            record.writes.push(item.range);
                        }
                    }
                }
                record.barrier_before = barrier_before;
                record.hazard = hazard;
            }
        } else if self.access_trace_enabled {
            let mut reads = Vec::with_capacity(accesses.len());
            let mut writes = Vec::with_capacity(accesses.len());
            for &item in accesses {
                if item.access.reads() {
                    reads.push(item.range);
                }
                if item.access.writes() {
                    writes.push(item.range);
                }
            }
            self.dispatch_log.push(DispatchAccessRecord {
                dispatch_index,
                kernel_id,
                reads,
                writes,
                barrier_before,
                hazard,
            });
        } else {
            self.dispatch_log.push(DispatchAccessRecord {
                dispatch_index,
                kernel_id,
                reads: Vec::new(),
                writes: Vec::new(),
                barrier_before,
                hazard,
            });
        }
        self.dispatch_log_len = self.dispatch_log_len.saturating_add(1);
        self.unbarriered_dispatches = self.unbarriered_dispatches.saturating_add(1);
    }

    /// Records the source read and destination write of a `Stage::Transfer` buffer copy operation.
    pub fn record_copy_accesses(&mut self, accesses: &[BufferRangeAccess]) {
        self.transfer_to_compute.push_accesses(accesses);
        self.transfer_to_transfer.push_accesses(accesses);
        self.unbarriered_dispatches = self.unbarriered_dispatches.saturating_add(1);
    }
}

fn subtract_range_in_place(ranges: &mut Vec<BufferRange>, cleared: BufferRange) {
    if cleared.size_bytes == 0 || ranges.is_empty() {
        return;
    }
    let cleared_end = cleared.end_bytes();
    let mut idx = 0;
    while idx < ranges.len() {
        let Some(&cur) = ranges.get(idx) else {
            break;
        };
        if !cur.overlaps(&cleared) {
            idx += 1;
            continue;
        }
        let cur_end = cur.end_bytes();
        let left = (cur.offset_bytes < cleared.offset_bytes).then(|| {
            BufferRange::new(
                cur.handle,
                cur.offset_bytes,
                cleared.offset_bytes - cur.offset_bytes,
            )
        });
        let right = (cleared_end < cur_end)
            .then(|| BufferRange::new(cur.handle, cleared_end, cur_end - cleared_end));
        match (left, right) {
            (Some(l), Some(r)) => {
                if let Some(slot) = ranges.get_mut(idx) {
                    *slot = l;
                }
                ranges.insert(idx + 1, r);
                idx += 2;
            }
            (Some(rem), None) | (None, Some(rem)) => {
                if let Some(slot) = ranges.get_mut(idx) {
                    *slot = rem;
                }
                idx += 1;
            }
            (None, None) => {
                ranges.swap_remove(idx);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_l174_b2_default_tracker_skips_per_dispatch_range_vec_allocs_while_detecting_hazards() {
        let mut tracker = HazardTracker::new();
        let buf = BufferRange::new(BufferHandle(42), 0, 256);
        tracker.record_dispatch_accesses(
            KernelId::new("k_write"),
            &[BufferRangeAccess::write(buf)],
            false,
            None,
        );
        assert_eq!(
            tracker.detect_access_hazard(BufferRangeAccess::read(buf)),
            Some(DetectedHazard {
                kind: HazardKind::ReadAfterWrite,
                range: buf,
            }),
            "pending_writes hazard detection must remain active by default"
        );
        assert_eq!(tracker.dispatch_log().len(), 1);
        assert_eq!(
            tracker.dispatch_log()[0].writes.capacity(),
            0,
            "default HazardTracker must not heap-allocate per-dispatch writes Vec<BufferRange>"
        );
        assert_eq!(
            tracker.dispatch_log()[0].reads.capacity(),
            0,
            "default HazardTracker must not heap-allocate per-dispatch reads Vec<BufferRange>"
        );
    }
}
