//! Lock-free multimodal media embedding cache (`docs/design/multimodal_tokenizer.md` §5.5, Track L68.C.4).
//!
//! Provides [`MediaEmbeddingCache`] with fixed device slots holding `(rows × hidden, f16)`
//! vision tower output representations, keyed by `(digest, processor_fp, tower_fp)`.
//! Slot acquisition is zero-mutex and lock-free using atomic generation counters and seqlock versioning.
//! Eviction operates on-demand by replacing the least-recently accessed generation.
//! Resent images across multi-turn conversations produce cache hits and cost 0 tower dispatches.

#![forbid(unsafe_code)]

use std::sync::{
    Arc,
    atomic::{AtomicU32, AtomicU64, Ordering},
};

use gpu_compute::{ComputeDevice, DeviceBuffer, buffer::BufferDesc};

const STATE_EMPTY: u32 = 0;
const STATE_ACQUIRED: u32 = 1;
const STATE_READY: u32 = 2;
const BYTES_PER_F16: usize = 2;
const DEFAULT_MAX_RETRIES: usize = 4096;
const YIELD_ONLY_ATTEMPTS: usize = 64;
const BACKOFF_SLEEP_MICROS: u64 = 50;

const ERR_ZERO_SLOTS: &str = "Media cache must have at least 1 slot";
const ERR_ZERO_ROWS: &str = "Media cache max_rows must be non-zero";
const ERR_ZERO_HIDDEN: &str = "Media cache hidden_dim must be non-zero";

/// Domain errors encountered in the media embedding cache.
#[derive(Debug, thiserror::Error)]
pub enum MediaCacheError {
    /// Device buffer allocation failure.
    #[error("Failed to allocate device buffer for media cache slot: {0}")]
    DeviceAllocation(String),
    /// Requested token rows exceed the fixed slot maximum capacity.
    #[error("Media rows {requested} exceeds slot capacity {max_rows}")]
    RowsExceedCapacity {
        /// Requested token row count.
        requested: usize,
        /// Maximum allowable row count per slot.
        max_rows: usize,
    },
    /// Contention when acquiring a slot lock-free.
    #[error("Cache slots contention: failed to acquire a slot after retries")]
    Contention,
    /// Invalid cache configuration.
    #[error("Invalid cache configuration: {0}")]
    InvalidConfig(String),
}

/// Content-addressed cache key identifying a media item's target embedding representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MediaCacheKey {
    /// SHA-256 digest of the raw media bytes + processor fingerprint.
    pub digest: [u8; 32],
    /// Processor fingerprint (geometry, antialias, normalisation constants).
    pub processor_fp: u64,
    /// Vision tower architecture and weight fingerprint.
    pub tower_fp: u64,
}

impl MediaCacheKey {
    /// Constructs a new [`MediaCacheKey`].
    #[must_use]
    pub const fn new(digest: [u8; 32], processor_fp: u64, tower_fp: u64) -> Self {
        Self {
            digest,
            processor_fp,
            tower_fp,
        }
    }
}

/// Strongly-typed slot index in the [`MediaEmbeddingCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MediaSlotIndex(pub usize);

impl MediaSlotIndex {
    /// Returns the inner numeric index.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }
}

/// Configuration sizing for fixed device slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MediaCacheConfig {
    /// Number of preallocated device slots.
    pub num_slots: usize,
    /// Maximum number of tokens/rows representable in a single slot.
    pub max_rows: usize,
    /// Hidden dimension of the language model / projection bridge.
    pub hidden_dim: usize,
}

impl MediaCacheConfig {
    /// Create a new cache configuration.
    ///
    /// # Errors
    /// Returns [`MediaCacheError::InvalidConfig`] if any dimension is zero.
    pub fn new(
        num_slots: usize,
        max_rows: usize,
        hidden_dim: usize,
    ) -> Result<Self, MediaCacheError> {
        if num_slots == 0 {
            return Err(MediaCacheError::InvalidConfig(ERR_ZERO_SLOTS.to_owned()));
        }
        if max_rows == 0 {
            return Err(MediaCacheError::InvalidConfig(ERR_ZERO_ROWS.to_owned()));
        }
        if hidden_dim == 0 {
            return Err(MediaCacheError::InvalidConfig(ERR_ZERO_HIDDEN.to_owned()));
        }
        Ok(Self {
            num_slots,
            max_rows,
            hidden_dim,
        })
    }

    /// Total byte size allocated for each device slot (`max_rows * hidden_dim * 2`).
    #[must_use]
    pub const fn slot_bytes(&self) -> usize {
        self.max_rows * self.hidden_dim * BYTES_PER_F16
    }

    /// Total byte footprint across all slots.
    #[must_use]
    pub const fn total_bytes(&self) -> usize {
        self.num_slots * self.slot_bytes()
    }
}

fn bytes_to_u64_quad(digest: &[u8; 32]) -> [u64; 4] {
    let mut q0 = [0u8; 8];
    let mut q1 = [0u8; 8];
    let mut q2 = [0u8; 8];
    let mut q3 = [0u8; 8];
    q0.copy_from_slice(&digest[0..8]);
    q1.copy_from_slice(&digest[8..16]);
    q2.copy_from_slice(&digest[16..24]);
    q3.copy_from_slice(&digest[24..32]);
    [
        u64::from_le_bytes(q0),
        u64::from_le_bytes(q1),
        u64::from_le_bytes(q2),
        u64::from_le_bytes(q3),
    ]
}

fn u64_quad_to_bytes(quad: [u64; 4]) -> [u8; 32] {
    let mut out = [0u8; 32];
    out[0..8].copy_from_slice(&quad[0].to_le_bytes());
    out[8..16].copy_from_slice(&quad[1].to_le_bytes());
    out[16..24].copy_from_slice(&quad[2].to_le_bytes());
    out[24..32].copy_from_slice(&quad[3].to_le_bytes());
    out
}

/// Atomic representation of a 32-byte SHA-256 digest without unsafe code.
struct AtomicDigest {
    parts: [AtomicU64; 4],
}

impl AtomicDigest {
    fn new(digest: [u8; 32]) -> Self {
        let q = bytes_to_u64_quad(&digest);
        Self {
            parts: [
                AtomicU64::new(q[0]),
                AtomicU64::new(q[1]),
                AtomicU64::new(q[2]),
                AtomicU64::new(q[3]),
            ],
        }
    }

    fn store(&self, digest: &[u8; 32], order: Ordering) {
        let q = bytes_to_u64_quad(digest);
        self.parts[0].store(q[0], order);
        self.parts[1].store(q[1], order);
        self.parts[2].store(q[2], order);
        self.parts[3].store(q[3], order);
    }

    fn load(&self, order: Ordering) -> [u8; 32] {
        let q = [
            self.parts[0].load(order),
            self.parts[1].load(order),
            self.parts[2].load(order),
            self.parts[3].load(order),
        ];
        u64_quad_to_bytes(q)
    }
}

/// A fixed device slot within the cache.
pub struct MediaCacheSlot {
    slot_idx: MediaSlotIndex,
    buffer: Arc<dyn DeviceBuffer>,
    generation: AtomicU64,
    version: AtomicU64,
    state: AtomicU32,
    rows: AtomicU32,
    digest: AtomicDigest,
    processor_fp: AtomicU64,
    tower_fp: AtomicU64,
}

impl MediaCacheSlot {
    fn new(slot_idx: MediaSlotIndex, buffer: Arc<dyn DeviceBuffer>) -> Self {
        Self {
            slot_idx,
            buffer,
            generation: AtomicU64::new(0),
            version: AtomicU64::new(0),
            state: AtomicU32::new(STATE_EMPTY),
            rows: AtomicU32::new(0),
            digest: AtomicDigest::new([0u8; 32]),
            processor_fp: AtomicU64::new(0),
            tower_fp: AtomicU64::new(0),
        }
    }

    /// Check if this slot matches `key` and is ready. Returns number of rows on match.
    fn matches_key(&self, key: &MediaCacheKey) -> Option<usize> {
        if self.state.load(Ordering::Acquire) != STATE_READY {
            return None;
        }
        let v1 = self.version.load(Ordering::Acquire);
        if !v1.is_multiple_of(2) {
            return None;
        }
        let d = self.digest.load(Ordering::Relaxed);
        let p = self.processor_fp.load(Ordering::Relaxed);
        let t = self.tower_fp.load(Ordering::Relaxed);
        let r = self.rows.load(Ordering::Relaxed) as usize;
        let v2 = self.version.load(Ordering::Acquire);
        if v1 == v2 && d == key.digest && p == key.processor_fp && t == key.tower_fp {
            Some(r)
        } else {
            None
        }
    }

    /// Check if this slot is currently acquiring `key`.
    fn is_acquiring_key(&self, key: &MediaCacheKey) -> bool {
        if self.state.load(Ordering::Acquire) != STATE_ACQUIRED {
            return false;
        }
        let d = self.digest.load(Ordering::Acquire);
        let p = self.processor_fp.load(Ordering::Acquire);
        let t = self.tower_fp.load(Ordering::Acquire);
        self.state.load(Ordering::Acquire) == STATE_ACQUIRED
            && d == key.digest
            && p == key.processor_fp
            && t == key.tower_fp
    }

    /// Try to acquire this slot for writing lock-free at `expected_version`.
    /// Returns the prior slot state (`STATE_EMPTY` or `STATE_READY`) on success.
    fn try_acquire(
        &self,
        key: &MediaCacheKey,
        rows: usize,
        expected_version: u64,
        gen_id: u64,
    ) -> Option<u32> {
        if !expected_version.is_multiple_of(2) {
            return None;
        }
        let prev_state = self.state.load(Ordering::Acquire);
        let Ok(_prior) = self.version.compare_exchange(
            expected_version,
            expected_version + 1,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) else {
            return None;
        };
        self.state.store(STATE_EMPTY, Ordering::Release);
        self.digest.store(&key.digest, Ordering::Relaxed);
        self.processor_fp.store(key.processor_fp, Ordering::Relaxed);
        self.tower_fp.store(key.tower_fp, Ordering::Relaxed);
        self.rows.store(
            match u32::try_from(rows).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => u32::MAX,
            },
            Ordering::Relaxed,
        );
        self.generation.store(gen_id, Ordering::Release);
        self.state.store(STATE_ACQUIRED, Ordering::Release);
        Some(prev_state)
    }

    /// Abort an in-flight acquisition, returning the slot to `STATE_EMPTY`.
    fn abort_acquire(&self) {
        self.state.store(STATE_EMPTY, Ordering::Release);
        self.generation.store(0, Ordering::Release);
        let _prior_version = self.version.fetch_add(1, Ordering::Release);
    }

    /// Commit the slot as ready after the tower writes embeddings.
    fn commit_ready(&self) {
        self.state.store(STATE_READY, Ordering::Release);
        let _prior_version = self.version.fetch_add(1, Ordering::Release);
    }
}

impl std::fmt::Debug for MediaCacheSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MediaCacheSlot")
            .field("slot_idx", &self.slot_idx)
            .field("generation", &self.generation.load(Ordering::Relaxed))
            .field("state", &self.state.load(Ordering::Relaxed))
            .field("rows", &self.rows.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

/// A successful cache lookup hit.
#[derive(Clone)]
pub struct MediaSlotHit {
    /// Slot index within the cache.
    pub slot_index: MediaSlotIndex,
    /// Number of valid token rows in this slot.
    pub rows: usize,
    /// Device buffer containing the `rows × hidden_dim` f16 embeddings.
    pub buffer: Arc<dyn DeviceBuffer>,
}

impl std::fmt::Debug for MediaSlotHit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MediaSlotHit")
            .field("slot_index", &self.slot_index)
            .field("rows", &self.rows)
            .finish_non_exhaustive()
    }
}

/// An in-flight slot reservation holding exclusive rights to write embeddings.
pub struct MediaSlotReservation<'a> {
    cache: &'a MediaEmbeddingCache,
    slot_index: MediaSlotIndex,
    rows: usize,
    buffer: Arc<dyn DeviceBuffer>,
    committed: bool,
}

impl std::fmt::Debug for MediaSlotReservation<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MediaSlotReservation")
            .field("slot_index", &self.slot_index)
            .field("rows", &self.rows)
            .finish_non_exhaustive()
    }
}

impl MediaSlotReservation<'_> {
    /// Returns the target slot index.
    #[must_use]
    pub const fn slot_index(&self) -> MediaSlotIndex {
        self.slot_index
    }

    /// Returns the token rows reserved.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Returns a reference to the destination device buffer.
    #[must_use]
    pub fn buffer(&self) -> &Arc<dyn DeviceBuffer> {
        &self.buffer
    }

    /// Commits the slot as valid and ready for subsequent lookups.
    #[must_use]
    pub fn commit_ready(mut self) -> MediaSlotHit {
        self.committed = true;
        if let Some(slot) = self.cache.slots.get(self.slot_index.0) {
            slot.commit_ready();
        }
        MediaSlotHit {
            slot_index: self.slot_index,
            rows: self.rows,
            buffer: Arc::clone(&self.buffer),
        }
    }
}

impl Drop for MediaSlotReservation<'_> {
    fn drop(&mut self) {
        if !self.committed
            && let Some(slot) = self.cache.slots.get(self.slot_index.0)
        {
            slot.abort_acquire();
        }
    }
}

/// Result of looking up or reserving a slot in the cache.
#[derive(Debug)]
pub enum MediaSlotResolution<'a> {
    /// Cache hit: previously computed embeddings are already resident in this slot.
    Hit(MediaSlotHit),
    /// Cache miss: caller must run the tower dispatch and call `commit_ready`.
    Miss(MediaSlotReservation<'a>),
}

/// Observability metrics for the media embedding cache.
#[derive(Debug, Default)]
pub struct MediaCacheMetrics {
    hits: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
    tower_dispatches: AtomicU64,
}

impl MediaCacheMetrics {
    /// Number of cache hits.
    #[must_use]
    pub fn hits(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    /// Number of cache misses.
    #[must_use]
    pub fn misses(&self) -> u64 {
        self.misses.load(Ordering::Relaxed)
    }

    /// Number of on-demand slot evictions.
    #[must_use]
    pub fn evictions(&self) -> u64 {
        self.evictions.load(Ordering::Relaxed)
    }

    /// Number of vision tower kernel dispatches executed.
    #[must_use]
    pub fn tower_dispatches(&self) -> u64 {
        self.tower_dispatches.load(Ordering::Relaxed)
    }
}

/// Device-resident cache of media embeddings (`docs/design/multimodal_tokenizer.md` §5.5).
pub struct MediaEmbeddingCache {
    device: Arc<dyn ComputeDevice>,
    config: MediaCacheConfig,
    slots: Box<[MediaCacheSlot]>,
    global_generation: AtomicU64,
    metrics: MediaCacheMetrics,
}

impl std::fmt::Debug for MediaEmbeddingCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MediaEmbeddingCache")
            .field("config", &self.config)
            .field("slots", &self.slots)
            .field("metrics", &self.metrics)
            .finish_non_exhaustive()
    }
}

impl MediaEmbeddingCache {
    /// Creates a new [`MediaEmbeddingCache`] on the specified compute device.
    ///
    /// # Errors
    /// Returns [`MediaCacheError::DeviceAllocation`] if allocating slot buffers fails.
    pub fn new(
        device: Arc<dyn ComputeDevice>,
        config: MediaCacheConfig,
    ) -> Result<Self, MediaCacheError> {
        let slot_bytes = config.slot_bytes() as u64;
        let mut slots = Vec::with_capacity(config.num_slots);

        for idx in 0..config.num_slots {
            let buf = device
                .alloc(&BufferDesc::storage(slot_bytes))
                .map_err(|e| MediaCacheError::DeviceAllocation(e.to_string()))?;
            slots.push(MediaCacheSlot::new(MediaSlotIndex(idx), buf));
        }

        Ok(Self {
            device,
            config,
            slots: slots.into_boxed_slice(),
            global_generation: AtomicU64::new(1),
            metrics: MediaCacheMetrics::default(),
        })
    }

    /// Looks up an existing resident entry for `key`.
    ///
    /// On hit, updates the LRU generation counter and increments `metrics.hits`.
    /// Does **NOT** increment `tower_dispatches`.
    #[must_use]
    pub fn lookup(&self, key: &MediaCacheKey) -> Option<MediaSlotHit> {
        for slot in &self.slots {
            if let Some(rows) = slot.matches_key(key) {
                let gen_id = self.global_generation.fetch_add(1, Ordering::Relaxed);
                slot.generation.store(gen_id, Ordering::Relaxed);
                self.metrics.hits.fetch_add(1, Ordering::Relaxed);
                return Some(MediaSlotHit {
                    slot_index: slot.slot_idx,
                    rows,
                    buffer: Arc::clone(&slot.buffer),
                });
            }
        }
        None
    }

    /// Resolves `key` by returning an existing hit or reserving an empty/evicted slot.
    ///
    /// # Errors
    /// Returns [`MediaCacheError::RowsExceedCapacity`] if `rows > config.max_rows`,
    /// or [`MediaCacheError::Contention`] if slot reservation fails after retries.
    pub fn acquire_or_get(
        &self,
        key: &MediaCacheKey,
        rows: usize,
    ) -> Result<MediaSlotResolution<'_>, MediaCacheError> {
        if rows > self.config.max_rows {
            return Err(MediaCacheError::RowsExceedCapacity {
                requested: rows,
                max_rows: self.config.max_rows,
            });
        }

        for attempt in 0..DEFAULT_MAX_RETRIES {
            if let Some(hit) = self.lookup(key) {
                return Ok(MediaSlotResolution::Hit(hit));
            }

            let mut key_in_flight = false;
            let mut empty_candidate: Option<(usize, u64)> = None;
            let mut lru_candidate: Option<(usize, u64, u64)> = None;

            for (idx, slot) in self.slots.iter().enumerate() {
                let v = slot.version.load(Ordering::Acquire);
                let st = slot.state.load(Ordering::Acquire);
                if !v.is_multiple_of(2) {
                    if st != STATE_ACQUIRED || slot.is_acquiring_key(key) {
                        key_in_flight = true;
                        break;
                    }
                    continue;
                }
                if st == STATE_EMPTY {
                    if empty_candidate.is_none() {
                        empty_candidate = Some((idx, v));
                    }
                } else {
                    let slot_gen = slot.generation.load(Ordering::Acquire);
                    if lru_candidate.is_none_or(|(_, _, min_gen)| slot_gen < min_gen) {
                        lru_candidate = Some((idx, v, slot_gen));
                    }
                }
            }

            if key_in_flight {
                Self::backoff(attempt);
                continue;
            }

            let target = empty_candidate.or_else(|| lru_candidate.map(|(idx, v, _)| (idx, v)));

            if let Some((idx, expected_version)) = target
                && let Some(slot) = self.slots.get(idx)
            {
                let gen_id = self.global_generation.fetch_add(1, Ordering::AcqRel);
                if let Some(prev_state) = slot.try_acquire(key, rows, expected_version, gen_id) {
                    if self.has_duplicate_in_flight_or_ready(key, idx, gen_id) {
                        slot.abort_acquire();
                        Self::backoff(attempt);
                        continue;
                    }
                    self.metrics.misses.fetch_add(1, Ordering::Relaxed);
                    self.metrics
                        .tower_dispatches
                        .fetch_add(1, Ordering::Relaxed);
                    if prev_state == STATE_READY {
                        self.metrics.evictions.fetch_add(1, Ordering::Relaxed);
                    }
                    return Ok(MediaSlotResolution::Miss(MediaSlotReservation {
                        cache: self,
                        slot_index: slot.slot_idx,
                        rows,
                        buffer: Arc::clone(&slot.buffer),
                        committed: false,
                    }));
                }
            }

            Self::backoff(attempt);
        }

        Err(MediaCacheError::Contention)
    }

    fn backoff(attempt: usize) {
        if attempt < YIELD_ONLY_ATTEMPTS {
            std::thread::yield_now();
        } else {
            std::thread::sleep(std::time::Duration::from_micros(BACKOFF_SLEEP_MICROS));
        }
    }

    fn has_duplicate_in_flight_or_ready(
        &self,
        key: &MediaCacheKey,
        owned_idx: usize,
        owned_gen: u64,
    ) -> bool {
        for (other_idx, other) in self.slots.iter().enumerate() {
            if other_idx == owned_idx {
                continue;
            }
            for _ in 0..YIELD_ONLY_ATTEMPTS {
                let v = other.version.load(Ordering::Acquire);
                let st = other.state.load(Ordering::Acquire);
                if v.is_multiple_of(2) || st == STATE_ACQUIRED {
                    break;
                }
                std::thread::yield_now();
            }
            if other.matches_key(key).is_some() {
                return true;
            }
            if other.is_acquiring_key(key) {
                let other_gen = other.generation.load(Ordering::Acquire);
                if (other_gen, other_idx) < (owned_gen, owned_idx) {
                    return true;
                }
            }
        }
        false
    }

    /// High-level helper: returns cached embedding slot or computes it via `populate_fn`.
    ///
    /// Resent images result in a cache hit and `populate_fn` is **never invoked**,
    /// asserting zero tower dispatches for repeated references.
    ///
    /// # Errors
    /// Returns error from `acquire_or_get` or from `populate_fn`.
    pub fn get_or_populate<F, E>(
        &self,
        key: &MediaCacheKey,
        rows: usize,
        populate_fn: F,
    ) -> Result<MediaSlotHit, E>
    where
        F: FnOnce(&dyn DeviceBuffer, usize) -> Result<(), E>,
        E: From<MediaCacheError>,
    {
        match self.acquire_or_get(key, rows)? {
            MediaSlotResolution::Hit(hit) => Ok(hit),
            MediaSlotResolution::Miss(reservation) => {
                populate_fn(reservation.buffer.as_ref(), rows)?;
                Ok(reservation.commit_ready())
            }
        }
    }

    /// Reference to the underlying compute device.
    #[must_use]
    pub fn device(&self) -> &Arc<dyn ComputeDevice> {
        &self.device
    }

    /// Configuration parameters of this cache.
    #[must_use]
    pub const fn config(&self) -> &MediaCacheConfig {
        &self.config
    }

    /// Returns cache telemetry and hit/miss/dispatch counters.
    #[must_use]
    pub const fn metrics(&self) -> &MediaCacheMetrics {
        &self.metrics
    }

    /// Number of tower kernel dispatches executed through this cache.
    #[must_use]
    pub fn dispatch_count(&self) -> u64 {
        self.metrics.tower_dispatches()
    }

    /// Number of cache hits.
    #[must_use]
    pub fn hit_count(&self) -> u64 {
        self.metrics.hits()
    }

    /// Number of cache misses.
    #[must_use]
    pub fn miss_count(&self) -> u64 {
        self.metrics.misses()
    }

    /// Number of slot evictions.
    #[must_use]
    pub fn eviction_count(&self) -> u64 {
        self.metrics.evictions()
    }
}
