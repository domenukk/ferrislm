//! Streaming I/O tickets and cumulative cache metrics.
//!
//! Split out of [`crate::residency`] to keep that module within the repository's file-length
//! budget; these types are the vocabulary its API speaks rather than part of its cache policy.

use flm_common::{ExpertId, LayerIdx, SlotId};

/// Priority tier for I/O loading requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Priority {
    /// Normal priority: speculative lookahead prefetch issued during token t-1.
    Normal,
    /// High priority: synchronous repair for an unpredicted expert needed immediately.
    High,
}

/// Streaming ticket submission kind: speculative prefetch vs synchronous demand load (`L83.A.8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SubmitKind {
    /// Speculative lookahead prefetch ticket (`Priority::Normal`).
    Prefetch,
    /// Synchronous demand load repair ticket (`Priority::High`).
    Demand,
}

impl SubmitKind {
    /// Convert to internal [`Priority`].
    #[must_use]
    pub const fn to_priority(self) -> Priority {
        match self {
            Self::Prefetch => Priority::Normal,
            Self::Demand => Priority::High,
        }
    }
}

impl From<SubmitKind> for Priority {
    fn from(kind: SubmitKind) -> Self {
        kind.to_priority()
    }
}

/// Strongly-typed asynchronous I/O ticket identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TicketId(pub u64);

impl TicketId {
    /// Create a new `TicketId`.
    #[must_use]
    pub const fn new(id: u64) -> Self {
        Self(id)
    }

    /// Inner numeric identifier.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Engine-global monotonic ticket ID generator so all sessions sharing an `IoPool`
/// draw non-colliding `TicketSlab` tags (`L83.F.1`).
static GLOBAL_NEXT_TICKET_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Allocate the next engine-global monotonic [`TicketId`] (`L83.F.1`).
#[must_use]
#[inline]
pub fn next_global_ticket_id() -> u64 {
    GLOBAL_NEXT_TICKET_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// Trait converting a session identifier (`u64`, `usize`, `&str`, `SessionId`) into a
/// non-zero 64-bit session pin scope key (`L83.F.1`).
pub trait SessionPinScope {
    /// Convert this session identifier into a non-zero `u64` scope key.
    #[must_use]
    fn session_pin_key(&self) -> u64;

    /// Consume this session identifier and return its non-zero `u64` scope key.
    #[must_use]
    #[inline]
    fn into_session_pin_key(self) -> u64
    where
        Self: Sized,
    {
        self.session_pin_key()
    }
}

impl SessionPinScope for u64 {
    #[inline]
    fn session_pin_key(&self) -> u64 {
        (*self).max(1)
    }
}

impl SessionPinScope for usize {
    #[inline]
    fn session_pin_key(&self) -> u64 {
        (*self as u64).max(1)
    }
}

impl SessionPinScope for u32 {
    #[inline]
    fn session_pin_key(&self) -> u64 {
        u64::from(*self).max(1)
    }
}

impl SessionPinScope for str {
    #[inline]
    fn session_pin_key(&self) -> u64 {
        const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
        const FNV_PRIME: u64 = 0x0100_0000_01b3;
        let mut hash = FNV_OFFSET;
        for &b in self.as_bytes() {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(FNV_PRIME);
        }
        hash.max(1)
    }
}

impl SessionPinScope for &str {
    #[inline]
    fn session_pin_key(&self) -> u64 {
        (*self).session_pin_key()
    }
}

impl SessionPinScope for String {
    #[inline]
    fn session_pin_key(&self) -> u64 {
        self.as_str().session_pin_key()
    }
}

impl SessionPinScope for &String {
    #[inline]
    fn session_pin_key(&self) -> u64 {
        self.as_str().session_pin_key()
    }
}

/// Asynchronous load ticket issued when requesting an expert bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Ticket {
    /// Unique ticket identifier.
    pub id: TicketId,
    /// Target layer index.
    pub layer: LayerIdx,
    /// Target expert ID.
    pub expert: ExpertId,
    /// Slot assigned in the slot pool.
    pub slot: SlotId,
    /// Priority of the request.
    pub priority: Priority,
    /// Associated timeline semaphore target signal value (0 if untracked, L100.C.4).
    pub timeline_signal: u64,
}

impl Ticket {
    /// Construct a new `Ticket` with default [`Priority::Normal`].
    #[must_use]
    pub const fn new(id: u64, layer: LayerIdx, expert: ExpertId, slot: SlotId) -> Self {
        Self {
            id: TicketId::new(id),
            layer,
            expert,
            slot,
            priority: Priority::Normal,
            timeline_signal: 0,
        }
    }

    /// Construct a new `Ticket` with an explicit [`Priority`].
    #[must_use]
    pub const fn with_priority(
        id: u64,
        layer: LayerIdx,
        expert: ExpertId,
        slot: SlotId,
        priority: Priority,
    ) -> Self {
        Self {
            id: TicketId::new(id),
            layer,
            expert,
            slot,
            priority,
            timeline_signal: 0,
        }
    }

    /// Attach a timeline semaphore signal value to this ticket (`L100.C.4`).
    #[must_use]
    pub const fn with_timeline_signal(mut self, signal: u64) -> Self {
        self.timeline_signal = signal;
        self
    }

    /// Numerical ticket identifier value.
    #[must_use]
    pub const fn id(&self) -> u64 {
        self.id.get()
    }

    /// Return the [`SubmitKind`] of this ticket (`L83.A.8`).
    #[must_use]
    pub const fn kind(&self) -> SubmitKind {
        match self.priority {
            Priority::Normal => SubmitKind::Prefetch,
            Priority::High => SubmitKind::Demand,
        }
    }
}

/// Performance and cache hit metrics for the streaming subsystem.
#[derive(Debug, Clone, Default)]
pub struct StreamingMetrics {
    /// Number of cache hits during expert lookups.
    pub cache_hits: u64,
    /// Number of cache misses during expert lookups.
    pub cache_misses: u64,
    /// Number of prefetch hits (requested expert was predicted and loading/loaded).
    pub prefetch_hits: u64,
    /// Number of synchronous repairs (unpredicted expert had to be loaded on demand).
    pub sync_repairs: u64,
    /// Number of slot evictions.
    pub evictions: u64,
    /// Number of pin overrides under severe slot exhaustion.
    pub pin_overrides: u64,
    /// Number of wasted prefetches (predicted but not routed).
    pub wasted_prefetch: u64,
    /// Total bytes loaded into the slot pool.
    pub bytes_loaded: u64,
    /// Total time spent waiting for IO tasks in nanoseconds.
    pub io_wait_nanos: u64,
    /// Total cold page-cache bytes evicted via `MADV_DONTNEED` (`L43.2`).
    pub page_cache_bytes_evicted: u64,
    /// Number of event loop yields performed during async residency repair (`L67.1.4`).
    pub event_loop_yields: u64,
    /// Number of on-device soft-miss tail drops (`router.miss_mask` cleared when `m_miss <= epsilon_miss_mass`).
    pub soft_miss_drops: usize,
    /// Number of speculative prefetch tickets submitted (`L83.A.8`).
    pub prefetch_tickets_submitted: u64,
    /// Number of demand repair tickets submitted (`L83.A.8`).
    pub demand_tickets_submitted: u64,
    /// Number of times `end_token` was called (`L100.D.1`).
    pub end_token_calls: u64,
    /// Host-to-device upload bytes per cold expert miss (`8192` for CPU cold QMV delta vs `1,327,104` for full slot bundle, `L110.D.1`).
    pub host_to_device_bytes_per_miss: u64,
    /// Latest Tier-2 positional-read RAM bundle cache telemetry snapshot (`L185.C`).
    pub pread_bundle_cache: Option<crate::io::PreadBundleCacheStats>,
    /// Prefetch hits strictly on prerouter-owned consumer layers (excluding headless layers, `L188.B`).
    pub consumer_prefetch_hits: u64,
    /// Synchronous cold-miss repairs strictly on prerouter-owned consumer layers (`L188.B`).
    pub consumer_sync_repairs: u64,
    /// Exact top-k set-overlap hits `|pred ∩ actual|` across prerouter-owned consumer layers (`L188.B`).
    pub prerouter_overlap_hits: u64,
    /// Total evaluated top-k slots across prerouter-owned consumer layers (`L188.B`).
    pub prerouter_overlap_total: u64,
}

fn u64_to_f64_lossy(val: u64) -> f64 {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = val.to_le_bytes();
    let lo = u32::from_le_bytes([b0, b1, b2, b3]);
    let hi = u32::from_le_bytes([b4, b5, b6, b7]);
    f64::from(hi) * 4_294_967_296.0 + f64::from(lo)
}

impl StreamingMetrics {
    /// Cache hit rate as a fraction in `[0.0, 1.0]`.
    #[must_use]
    pub fn hit_rate(&self) -> f64 {
        let total = self.cache_hits + self.cache_misses;
        if total == 0 {
            0.0
        } else {
            u64_to_f64_lossy(self.cache_hits) / u64_to_f64_lossy(total)
        }
    }

    /// Prefetch accuracy rate as a fraction of hits.
    #[must_use]
    pub fn prefetch_hit_rate(&self) -> f64 {
        let total = self.prefetch_hits + self.sync_repairs;
        if total == 0 {
            0.0
        } else {
            u64_to_f64_lossy(self.prefetch_hits) / u64_to_f64_lossy(total)
        }
    }

    /// Cold-miss repair rate `consumer_prefetch_hits / (consumer_prefetch_hits + consumer_sync_repairs)`
    /// strictly across prerouter-owned consumer layers, excluding headless layers (`L188.B`).
    #[must_use]
    pub fn consumer_prefetch_hit_rate(&self) -> f64 {
        let total = self.consumer_prefetch_hits + self.consumer_sync_repairs;
        if total == 0 {
            0.0
        } else {
            u64_to_f64_lossy(self.consumer_prefetch_hits) / u64_to_f64_lossy(total)
        }
    }

    /// Exact set-overlap accuracy `|pred ∩ actual| / top_k` on prerouter-owned layers (`L188.B`).
    #[must_use]
    pub fn prerouter_overlap_accuracy(&self) -> f64 {
        if self.prerouter_overlap_total == 0 {
            0.0
        } else {
            u64_to_f64_lossy(self.prerouter_overlap_hits)
                / u64_to_f64_lossy(self.prerouter_overlap_total)
        }
    }

    /// Total megabytes loaded into the slot pool.
    #[must_use]
    pub fn mb_read(&self) -> f64 {
        u64_to_f64_lossy(self.bytes_loaded) / (1024.0 * 1024.0)
    }

    /// Total I/O wait time in milliseconds.
    #[must_use]
    pub fn io_wait_ms(&self) -> f64 {
        u64_to_f64_lossy(self.io_wait_nanos) / 1_000_000.0
    }

    /// Total number of event loop yields performed during async residency repair (`L67.1.4`).
    #[must_use]
    pub const fn event_loop_yields(&self) -> u64 {
        self.event_loop_yields
    }

    /// Number of submitted tickets for the specified [`SubmitKind`] (`L83.A.8`).
    #[must_use]
    pub const fn submitted_tickets(&self, kind: SubmitKind) -> u64 {
        match kind {
            SubmitKind::Prefetch => self.prefetch_tickets_submitted,
            SubmitKind::Demand => self.demand_tickets_submitted,
        }
    }
}
