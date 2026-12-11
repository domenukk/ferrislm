#![forbid(unsafe_code)]
//! Reusable `#![forbid(unsafe_code)]` hitcounts coverage map infrastructure for `LibAFL` (`L182.A`).
//!
//! Bridges deterministic in-harness AFL-style edge transitions `(prev >> 1) ^ cur` into
//! `LibAFL`'s genuine [`StdMapObserver`], [`HitcountsMapObserver`], [`MaxMapFeedback`], and
//! [`IndexesLenTimeMinimizerScheduler`] without raw pointers, plus thread-local [`CoverageMapObserver`]
//! compatibility helpers serialized under a single process-wide [`InprocExecWriteGuard`].

use std::{
    borrow::Cow,
    cell::RefCell,
    num::NonZeroUsize,
    ops::{Deref, DerefMut},
    sync::{
        Arc, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard,
        atomic::{AtomicU8, AtomicUsize, Ordering},
    },
};

use libafl::{
    HasNamedMetadata,
    corpus::{Corpus, InMemoryCorpus},
    events::SimpleEventManager,
    executors::{ExitKind, inprocess::InProcessExecutor},
    feedbacks::{CrashFeedback, MapFeedbackMetadata, MaxMapFeedback},
    fuzzer::{Evaluator, Fuzzer, StdFuzzer},
    inputs::{BytesInput, Input},
    monitors::NopMonitor,
    mutators::{HavocScheduledMutator, Mutator, havoc_mutations},
    observers::{CanTrack, HitcountsMapObserver, MapObserver, Observer, StdMapObserver},
    schedulers::{IndexesLenTimeMinimizerScheduler, QueueScheduler},
    stages::StdMutationalStage,
    state::{HasCorpus, HasExecutions, HasSolutions, StdState},
};
use libafl_bolts::{HasLen, Named, ownedref::OwnedMutSlice, rands::StdRand, tuples::tuple_list};
use serde::{Deserialize, Serialize};

/// Default coverage hitcount map length (`1024` 8-bit edge buckets, aligned for SIMD reducers).
pub const DEFAULT_COVERAGE_MAP_SIZE: usize = 1024;

/// Minimum supported coverage map length (`64` 8-bit edge buckets).
pub const MIN_COVERAGE_MAP_SIZE: usize = 64;

/// Number of 8-bit AFL-style hitcount buckets in [`CoverageMapObserver`] (`4 KiB`).
pub const COVERAGE_MAP_SIZE: usize = 4096;

/// Default maximum mutational iterations per `StdMutationalStage` round so newly discovered
/// corpus items are scheduled promptly during bounded campaigns.
pub const DEFAULT_STAGE_MAX_ITERATIONS: usize = 8;

/// Observer handle name registered in `StdState`'s named metadata map for `MaxMapFeedback`.
pub const COVERAGE_OBSERVER_NAME: &str = "flm_fuzz_hitcounts_edges";

const EDGE_PREV_SHIFT: u32 = 1;
const BRANCH_SITE_PRIME: usize = 131;
const BRANCH_ARM_PRIME: usize = 17;
const EDGE_HASH_PRIME: usize = 0x9E37_79B9;
const VALUE_CLASS_STRIDE: usize = 67;
const COMPAT_STAGE_ITERS: usize = 2;
const COMPAT_HAVOC_STACK_POW: usize = 3;
const COMPAT_FALLBACK_SEED_BYTE: u8 = 0x42;
const COMPAT_DEFAULT_SEED_LEN: usize = 32;

/// Process-wide reader-writer lock coordinating `LibAFL` `InProcessExecutor` signal/panic-hook
/// registration across parallel `--test-threads=2` test threads (`L182.A`).
///
/// - `InProcessExecutor` campaigns hold an exclusive [`InprocExecWriteGuard`], uninstalling
///   `LibAFL`'s process-global `inproc_crash_handler` panic hook before releasing the write lock.
/// - Non-`InProcessExecutor` assertions hold a shared [`NonInprocTestReadGuard`] so unit tests
///   still execute concurrently with each other while never overlapping with `inproc_crash_handler`.
static INPROC_EXEC_LOCK: RwLock<()> = RwLock::new(());

/// Exclusive RAII guard held for the lifetime of a `LibAFL` `InProcessExecutor`.
///
/// Restores Rust's default panic hook via [`std::panic::take_hook`] before releasing the
/// exclusive write lock so sibling threads never enter `inproc_crash_handler`.
#[derive(Debug)]
pub struct InprocExecWriteGuard {
    _guard: RwLockWriteGuard<'static, ()>,
}

impl Drop for InprocExecWriteGuard {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            drop(std::panic::take_hook());
        }
    }
}

/// Shared RAII guard held by non-`InProcessExecutor` test and verification blocks so assertions
/// run concurrently with each other while never overlapping with `LibAFL`'s global panic hook.
#[derive(Debug)]
pub struct NonInprocTestReadGuard {
    _guard: RwLockReadGuard<'static, ()>,
}

/// Acquire the exclusive `InProcessExecutor` serialization guard.
pub fn acquire_inproc_exec_lock() -> InprocExecWriteGuard {
    let guard = INPROC_EXEC_LOCK
        .write()
        .unwrap_or_else(PoisonError::into_inner);
    InprocExecWriteGuard { _guard: guard }
}

/// Alias for [`acquire_inproc_exec_lock`] serializing [`InProcessExecutor`] runs safely.
#[must_use]
pub fn acquire_inprocess_executor_lock() -> InprocExecWriteGuard {
    acquire_inproc_exec_lock()
}

/// Acquire a shared read guard guaranteeing no `InProcessExecutor` global panic hook is active.
pub fn acquire_non_inproc_test_guard() -> NonInprocTestReadGuard {
    let guard = INPROC_EXEC_LOCK
        .read()
        .unwrap_or_else(PoisonError::into_inner);
    NonInprocTestReadGuard { _guard: guard }
}

#[derive(Debug)]
struct CoverageSink {
    exec_counters: Box<[AtomicU8]>,
    cumulative_bitmap: Box<[AtomicU8]>,
    prev_loc: AtomicUsize,
}

impl CoverageSink {
    fn new(map_size: usize) -> Self {
        let len = map_size.max(MIN_COVERAGE_MAP_SIZE).next_power_of_two();
        let mut exec_counters = Vec::with_capacity(len);
        let mut cumulative_bitmap = Vec::with_capacity(len);
        for _bucket in 0..len {
            exec_counters.push(AtomicU8::new(0));
            cumulative_bitmap.push(AtomicU8::new(0));
        }
        Self {
            exec_counters: exec_counters.into_boxed_slice(),
            cumulative_bitmap: cumulative_bitmap.into_boxed_slice(),
            prev_loc: AtomicUsize::new(0),
        }
    }

    fn reset_for_exec(&self) {
        self.prev_loc.store(0, Ordering::Relaxed);
        for slot in &self.exec_counters {
            slot.store(0, Ordering::Relaxed);
        }
    }

    fn copy_into_slice(&self, dst: &mut [u8]) {
        for (dst_slot, src_slot) in dst.iter_mut().zip(self.exec_counters.iter()) {
            *dst_slot = src_slot.load(Ordering::Relaxed);
        }
    }

    fn record_edge(&self, prev_loc: usize, cur_loc: usize) {
        let mask = self.exec_counters.len().saturating_sub(1);
        let idx = ((prev_loc >> EDGE_PREV_SHIFT) ^ cur_loc) & mask;
        if let Some(slot) = self.exec_counters.get(idx) {
            let cur = slot.load(Ordering::Relaxed);
            slot.store(cur.saturating_add(1), Ordering::Relaxed);
        }
        if let Some(cum) = self.cumulative_bitmap.get(idx) {
            cum.store(1, Ordering::Relaxed);
        }
    }

    fn record_loc(&self, cur_loc: usize) {
        let prev = self.prev_loc.swap(cur_loc, Ordering::Relaxed);
        self.record_edge(prev, cur_loc);
    }

    fn covered_edges(&self) -> usize {
        self.cumulative_bitmap
            .iter()
            .filter(|slot| slot.load(Ordering::Relaxed) != 0)
            .count()
    }
}

/// Thread-safe, zero-`unsafe` AFL-style edge hitcount recorder observed by [`SyncedHitcountsMapObserver`].
#[derive(Debug, Clone)]
pub struct CoverageRecorder {
    sink: Arc<CoverageSink>,
}

impl Default for CoverageRecorder {
    fn default() -> Self {
        Self::new(DEFAULT_COVERAGE_MAP_SIZE)
    }
}

impl CoverageRecorder {
    /// Create a new [`CoverageRecorder`] with `map_size` (rounded up to a power of two `>= 64`).
    #[must_use]
    pub fn new(map_size: usize) -> Self {
        Self {
            sink: Arc::new(CoverageSink::new(map_size)),
        }
    }

    /// Return the underlying map bucket count.
    #[must_use]
    pub fn map_size(&self) -> usize {
        self.sink.exec_counters.len()
    }

    /// Record an explicit AFL-style `(prev_loc >> 1) ^ cur_loc` edge transition with saturating
    /// 8-bit counter update.
    pub fn record_edge(&self, prev_loc: usize, cur_loc: usize) {
        self.sink.record_edge(prev_loc, cur_loc);
    }

    /// Advance the execution path cursor to `cur_loc` and record `(prev_loc >> 1) ^ cur_loc`.
    pub fn record_loc(&self, cur_loc: usize) {
        self.sink.record_loc(cur_loc);
    }

    /// Record a branch or variant arm `(site_id, arm)` into the coverage map.
    pub fn record_branch(&self, site_id: usize, arm: usize) {
        let loc = site_id
            .wrapping_mul(BRANCH_SITE_PRIME)
            .wrapping_add(arm.wrapping_mul(BRANCH_ARM_PRIME))
            .wrapping_add(1);
        self.record_loc(loc);
    }

    /// Record a logarithmic magnitude bucket for `value` at `site_id`.
    pub fn record_value_bucket(&self, site_id: usize, value: u64) {
        let bucket = (u64::BITS.saturating_sub(value.leading_zeros())) as usize;
        self.record_branch(site_id, bucket);
    }

    /// Return the total number of distinct map buckets hit at least once across this campaign.
    #[must_use]
    pub fn covered_edges(&self) -> usize {
        self.sink.covered_edges()
    }

    /// Construct a `LibAFL` [`SyncedHitcountsMapObserver`] wired to this recorder.
    #[must_use]
    pub fn build_observer(&self, name: &'static str) -> SyncedHitcountsMapObserver {
        SyncedHitcountsMapObserver::with_recorder(name, self)
    }
}

/// Safe `LibAFL` [`MapObserver`] wrapping [`HitcountsMapObserver`] over [`StdMapObserver`].
///
/// Synchronizes per-execution edge hitcounts from [`CoverageRecorder`] before AFL bucket classification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyncedHitcountsMapObserver {
    inner: HitcountsMapObserver<StdMapObserver<'static, u8, false>>,
    #[serde(skip)]
    sink: Option<Arc<CoverageSink>>,
}

impl SyncedHitcountsMapObserver {
    /// Build a [`SyncedHitcountsMapObserver`] backed by [`StdMapObserver::owned`] and `recorder`.
    #[must_use]
    pub fn with_recorder(name: &'static str, recorder: &CoverageRecorder) -> Self {
        let base = StdMapObserver::owned(name, vec![0_u8; recorder.map_size()]);
        Self {
            inner: HitcountsMapObserver::new(base),
            sink: Some(Arc::clone(&recorder.sink)),
        }
    }
}

impl Deref for SyncedHitcountsMapObserver {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.inner
    }
}

impl DerefMut for SyncedHitcountsMapObserver {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.inner
    }
}

impl Named for SyncedHitcountsMapObserver {
    fn name(&self) -> &Cow<'static, str> {
        self.inner.name()
    }
}

impl HasLen for SyncedHitcountsMapObserver {
    fn len(&self) -> usize {
        self.inner.len()
    }
}

impl AsRef<Self> for SyncedHitcountsMapObserver {
    fn as_ref(&self) -> &Self {
        self
    }
}

impl AsMut<Self> for SyncedHitcountsMapObserver {
    fn as_mut(&mut self) -> &mut Self {
        self
    }
}

impl MapObserver for SyncedHitcountsMapObserver {
    type Entry = u8;

    fn get(&self, idx: usize) -> u8 {
        self.inner.get(idx)
    }

    fn set(&mut self, idx: usize, val: u8) {
        self.inner.set(idx, val);
    }

    fn usable_count(&self) -> usize {
        self.inner.usable_count()
    }

    fn count_bytes(&self) -> u64 {
        self.inner.count_bytes()
    }

    fn initial(&self) -> u8 {
        self.inner.initial()
    }

    fn reset_map(&mut self) -> Result<(), libafl::Error> {
        self.inner.reset_map()
    }

    fn to_vec(&self) -> Vec<u8> {
        self.inner.to_vec()
    }

    fn how_many_set(&self, indexes: &[usize]) -> usize {
        self.inner.how_many_set(indexes)
    }
}

impl<I, S> Observer<I, S> for SyncedHitcountsMapObserver {
    fn flush(&mut self) -> Result<(), libafl::Error> {
        <HitcountsMapObserver<StdMapObserver<'static, u8, false>> as Observer<I, S>>::flush(
            &mut self.inner,
        )
    }

    fn pre_exec(&mut self, state: &mut S, input: &I) -> Result<(), libafl::Error> {
        if let Some(sink) = &self.sink {
            sink.reset_for_exec();
        }
        self.inner.pre_exec(state, input)
    }

    fn post_exec(
        &mut self,
        state: &mut S,
        input: &I,
        exit_kind: &ExitKind,
    ) -> Result<(), libafl::Error> {
        if let Some(sink) = &self.sink {
            sink.copy_into_slice(&mut self.inner);
        }
        self.inner.post_exec(state, input, exit_kind)
    }
}

/// Telemetry summarizing a coverage-guided `LibAFL` campaign (`MaxMapFeedback` + `HitcountsMapObserver`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct CorpusGrowthReport {
    /// Number of seed inputs initially loaded into `state.corpus()`.
    pub initial_corpus_count: usize,
    /// Final number of corpus entries retained by `MaxMapFeedback` after mutation stages.
    pub final_corpus_count: usize,
    /// Number of non-zero edge buckets recorded in `MaxMapFeedback`'s `history_map`.
    pub nonzero_map_edges: usize,
    /// Total target harness executions performed (`*state.executions()`).
    pub executions: usize,
}

impl CorpusGrowthReport {
    /// Return `true` when coverage-guided mutation discovered novel edges and grew the corpus.
    #[must_use]
    pub const fn corpus_grew(&self) -> bool {
        self.final_corpus_count > self.initial_corpus_count
    }

    /// Return the number of newly discovered corpus entries added beyond the initial seeds.
    #[must_use]
    pub const fn new_corpus_entries(&self) -> usize {
        self.final_corpus_count
            .saturating_sub(self.initial_corpus_count)
    }
}

/// Extract the count of non-zero entries in `MaxMapFeedback`'s `MapFeedbackMetadata<u8>` history map.
#[must_use]
pub fn count_history_map_nonzero_edges<S: HasNamedMetadata>(
    state: &S,
    feedback_name: &str,
) -> usize {
    state
        .named_metadata_map()
        .get::<MapFeedbackMetadata<u8>>(feedback_name)
        .map_or(0, |meta| {
            meta.history_map.iter().filter(|&&v| v != 0).count()
        })
}

fn bounded_stage_iterations(max_per_round: usize) -> NonZeroUsize {
    match NonZeroUsize::new(max_per_round.max(1)) {
        Some(val) => val,
        None => NonZeroUsize::MIN,
    }
}

/// Execute a coverage-guided `LibAFL` campaign over arbitrary `I: Input + HasLen` inputs.
///
/// Wires [`SyncedHitcountsMapObserver`], [`MaxMapFeedback`], and [`IndexesLenTimeMinimizerScheduler`].
///
/// # Errors
/// Returns a [`libafl::Error`] if state, executor, seed evaluation, or mutational stages fail.
pub fn run_coverage_guided_custom_campaign<I, M, FSeed, H>(
    seed: u64,
    map_size: usize,
    build_seeds: FSeed,
    target_executions: usize,
    mutator: M,
    mut harness_fn: H,
) -> Result<CorpusGrowthReport, libafl::Error>
where
    I: Input + HasLen,
    M: Mutator<I, StdState<InMemoryCorpus<I>, I, StdRand, InMemoryCorpus<I>>>,
    FSeed: FnOnce(
        &mut StdState<InMemoryCorpus<I>, I, StdRand, InMemoryCorpus<I>>,
    ) -> Result<Vec<I>, libafl::Error>,
    H: FnMut(&I, &CoverageRecorder) -> ExitKind,
{
    let _exec_guard = acquire_inproc_exec_lock();
    let recorder = CoverageRecorder::new(map_size);
    let observer = recorder
        .build_observer(COVERAGE_OBSERVER_NAME)
        .track_indices();
    let mut feedback = MaxMapFeedback::new(&observer);
    let feedback_name = feedback.name().to_string();
    let mut objective = CrashFeedback::new();

    let mut state = StdState::new(
        StdRand::with_seed(seed),
        InMemoryCorpus::new(),
        InMemoryCorpus::new(),
        &mut feedback,
        &mut objective,
    )?;

    let seed_inputs = build_seeds(&mut state)?;

    let scheduler = IndexesLenTimeMinimizerScheduler::new(&observer, QueueScheduler::new());
    let mut fuzzer = StdFuzzer::new(scheduler, feedback, objective);
    let mut mgr = SimpleEventManager::new(NopMonitor::new());

    let mut wrapped_harness = |input: &I| harness_fn(input, &recorder);

    let mut executor = InProcessExecutor::builder()
        .crashdump(false)
        .harness(&mut wrapped_harness)
        .observers(tuple_list!(observer))
        .fuzzer(&mut fuzzer)
        .state(&mut state)
        .event_mgr(&mut mgr)
        .build()?;

    for seed_input in seed_inputs {
        fuzzer.add_input(&mut state, &mut executor, &mut mgr, seed_input)?;
    }
    let initial_corpus_count = state.corpus().count();

    let stage_cap =
        bounded_stage_iterations(DEFAULT_STAGE_MAX_ITERATIONS.min(target_executions.max(1)));
    let mut stages = tuple_list!(StdMutationalStage::with_max_iterations(mutator, stage_cap));

    let goal_u64 = match u64::try_from(target_executions.max(1)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u64::MAX,
    };
    while *state.executions() < goal_u64 {
        fuzzer.fuzz_one(&mut stages, &mut executor, &mut state, &mut mgr)?;
    }

    drop(executor);

    let final_corpus_count = state.corpus().count();
    let history_edges = count_history_map_nonzero_edges(&state, &feedback_name);
    let nonzero_map_edges = history_edges.min(recorder.covered_edges());
    let executions = match usize::try_from(*state.executions()).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => usize::MAX,
    };

    Ok(CorpusGrowthReport {
        initial_corpus_count,
        final_corpus_count,
        nonzero_map_edges,
        executions,
    })
}

/// Execute a coverage-guided `LibAFL` campaign over [`BytesInput`] using [`HavocScheduledMutator`],
/// [`SyncedHitcountsMapObserver`], [`MaxMapFeedback`], and [`IndexesLenTimeMinimizerScheduler`].
///
/// # Errors
/// Returns a [`libafl::Error`] if `LibAFL` campaign initialization or execution fails.
pub fn run_coverage_guided_bytes_campaign<H>(
    seed: u64,
    seed_inputs: Vec<BytesInput>,
    target_executions: usize,
    harness_fn: H,
) -> Result<CorpusGrowthReport, libafl::Error>
where
    H: FnMut(&BytesInput, &CoverageRecorder) -> ExitKind,
{
    let seeds = if seed_inputs.is_empty() {
        vec![BytesInput::new(vec![0_u8; 16])]
    } else {
        seed_inputs
    };
    let mutator = HavocScheduledMutator::new(havoc_mutations());
    run_coverage_guided_custom_campaign(
        seed,
        DEFAULT_COVERAGE_MAP_SIZE,
        |_state| Ok(seeds),
        target_executions,
        mutator,
        harness_fn,
    )
}

#[derive(Debug, Clone)]
struct ThreadCoverageState {
    hitcounts: [u8; COVERAGE_MAP_SIZE],
    cumulative: [u8; COVERAGE_MAP_SIZE],
    prev_location: usize,
}

impl ThreadCoverageState {
    const fn new() -> Self {
        Self {
            hitcounts: [0_u8; COVERAGE_MAP_SIZE],
            cumulative: [0_u8; COVERAGE_MAP_SIZE],
            prev_location: 0,
        }
    }

    fn clear_execution(&mut self) {
        self.hitcounts.fill(0);
        self.prev_location = 0;
    }

    fn clear_campaign(&mut self) {
        self.hitcounts.fill(0);
        self.cumulative.fill(0);
        self.prev_location = 0;
    }

    fn bump_bucket(&mut self, raw_index: usize) {
        let idx = raw_index % COVERAGE_MAP_SIZE;
        if let Some(slot) = self.hitcounts.get_mut(idx) {
            *slot = slot.saturating_add(1);
        }
    }

    fn record_transition(&mut self, location_id: usize) {
        let mixed_loc = location_id.wrapping_mul(EDGE_HASH_PRIME);
        let edge_idx = (self.prev_location >> EDGE_PREV_SHIFT) ^ mixed_loc;
        self.bump_bucket(edge_idx);
        self.prev_location = mixed_loc;
    }

    fn flush_classified_into(&mut self, dst: &mut [u8]) {
        for ((out_slot, &raw_hit), cum_slot) in dst
            .iter_mut()
            .zip(self.hitcounts.iter())
            .zip(self.cumulative.iter_mut())
        {
            let bucketed = classify_hitcount(raw_hit);
            *out_slot = bucketed;
            *cum_slot |= bucketed;
        }
    }

    fn cumulative_covered_entries(&self) -> usize {
        self.cumulative.iter().filter(|&&b| b != 0).count()
    }
}

thread_local! {
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static THREAD_COVERAGE: RefCell<ThreadCoverageState> = const {
        RefCell::new(ThreadCoverageState::new())
    };
}

/// Classify a raw 8-bit hitcount into AFL power-of-two hitcount buckets (`0, 1, 2, 4, 8, 16, 32, 64, 128`).
#[must_use]
pub const fn classify_hitcount(raw: u8) -> u8 {
    match raw {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 4,
        4..=7 => 8,
        8..=15 => 16,
        16..=31 => 32,
        32..=127 => 64,
        128..=u8::MAX => 128,
    }
}

/// Reset per-execution thread-local coverage hitcounts and edge-transition state.
pub fn reset_execution_coverage() {
    THREAD_COVERAGE.with(|cell| {
        cell.borrow_mut().clear_execution();
    });
}

/// Reset both per-execution and cumulative campaign coverage bitmaps on the current thread.
pub fn reset_campaign_coverage() {
    THREAD_COVERAGE.with(|cell| {
        cell.borrow_mut().clear_campaign();
    });
}

/// Record a direct edge hit at `edge_id` into the thread-local `[u8; COVERAGE_MAP_SIZE]` buffer.
pub fn record_edge(edge_id: usize) {
    THREAD_COVERAGE.with(|cell| {
        cell.borrow_mut()
            .bump_bucket(edge_id.wrapping_mul(EDGE_HASH_PRIME));
    });
}

/// Record an AFL-style `(prev_location >> 1) ^ location_id` state-transition edge.
pub fn record_state(location_id: usize) {
    THREAD_COVERAGE.with(|cell| {
        cell.borrow_mut().record_transition(location_id);
    });
}

/// Record a conditional branch outcome (`taken`) at `site_id`.
pub fn record_branch(site_id: usize, taken: bool) {
    let tag = site_id
        .wrapping_mul(2)
        .wrapping_add(usize::from(taken))
        .wrapping_add(1);
    record_state(tag);
}

/// Record a log2 magnitude class (`0..=64`) for `value` at `site_id`.
pub fn record_value_class(site_id: usize, value: u64) {
    let class_idx = if value == 0 {
        0_usize
    } else {
        match usize::try_from(65_u32.saturating_sub(value.leading_zeros())).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 64,
        }
    };
    let tag = site_id
        .wrapping_mul(VALUE_CLASS_STRIDE)
        .wrapping_add(class_idx)
        .wrapping_add(1);
    record_state(tag);
}

/// Return the number of distinct coverage map buckets hit since [`reset_campaign_coverage`].
#[must_use]
pub fn campaign_covered_entries() -> usize {
    THREAD_COVERAGE.with(|cell| cell.borrow().cumulative_covered_entries())
}

/// Safe slice-backed `LibAFL` [`MapObserver`] synchronizing thread-local edge hitcounts into an
/// owned [`StdMapObserver`] (`StdMapObserver::from_mut_slice`) for [`MaxMapFeedback`].
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct CoverageMapObserver {
    inner: StdMapObserver<'static, u8, false>,
}

impl CoverageMapObserver {
    /// Construct a new [`COVERAGE_MAP_SIZE`]-byte coverage observer backed by [`StdMapObserver::from_mut_slice`].
    #[must_use]
    pub fn new(name: &'static str) -> Self {
        let backing = OwnedMutSlice::from(vec![0_u8; COVERAGE_MAP_SIZE]);
        Self {
            inner: StdMapObserver::from_mut_slice(name, backing),
        }
    }
}

impl Default for CoverageMapObserver {
    fn default() -> Self {
        Self::new(COVERAGE_OBSERVER_NAME)
    }
}

impl Deref for CoverageMapObserver {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.inner
    }
}

impl DerefMut for CoverageMapObserver {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.inner
    }
}

impl Named for CoverageMapObserver {
    fn name(&self) -> &Cow<'static, str> {
        self.inner.name()
    }
}

impl HasLen for CoverageMapObserver {
    fn len(&self) -> usize {
        self.inner.len()
    }
}

impl AsRef<Self> for CoverageMapObserver {
    fn as_ref(&self) -> &Self {
        self
    }
}

impl AsMut<Self> for CoverageMapObserver {
    fn as_mut(&mut self) -> &mut Self {
        self
    }
}

impl MapObserver for CoverageMapObserver {
    type Entry = u8;

    fn get(&self, idx: usize) -> u8 {
        self.inner.get(idx)
    }

    fn set(&mut self, idx: usize, val: u8) {
        self.inner.set(idx, val);
    }

    fn usable_count(&self) -> usize {
        self.inner.usable_count()
    }

    fn count_bytes(&self) -> u64 {
        self.inner.count_bytes()
    }

    fn initial(&self) -> u8 {
        self.inner.initial()
    }

    fn reset_map(&mut self) -> Result<(), libafl::Error> {
        reset_execution_coverage();
        self.inner.reset_map()
    }

    fn to_vec(&self) -> Vec<u8> {
        self.inner.to_vec()
    }

    fn how_many_set(&self, indexes: &[usize]) -> usize {
        self.inner.how_many_set(indexes)
    }
}

impl<I, S> Observer<I, S> for CoverageMapObserver {
    fn pre_exec(&mut self, _state: &mut S, _input: &I) -> Result<(), libafl::Error> {
        self.reset_map()
    }

    fn post_exec(
        &mut self,
        _state: &mut S,
        _input: &I,
        _exit_kind: &ExitKind,
    ) -> Result<(), libafl::Error> {
        let slice = &mut *self.inner;
        THREAD_COVERAGE.with(|cell| {
            cell.borrow_mut().flush_classified_into(slice);
        });
        Ok(())
    }
}

/// Concrete `LibAFL` [`StdState`] instantiated by thread-local coverage-guided campaigns.
pub type FuzzStdState =
    StdState<InMemoryCorpus<BytesInput>, BytesInput, StdRand, InMemoryCorpus<BytesInput>>;

/// Summary telemetry returned by [`run_coverage_guided_campaign`] and [`run_coverage_guided_campaign_with_mutator`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoverageCampaignStats {
    /// Total harness executions completed (initial seed evaluations + mutational executions).
    pub executions: usize,
    /// Number of initial seed inputs provided.
    pub initial_seeds: usize,
    /// Final number of interesting testcases retained in the `InMemoryCorpus` by `MaxMapFeedback`.
    pub corpus_count: usize,
    /// Number of crash solutions captured by `CrashFeedback`.
    pub solutions_count: usize,
    /// Number of distinct coverage map buckets (`0..4096`) hit across the campaign.
    pub covered_map_entries: usize,
}

/// Execute a coverage-guided `LibAFL` (`CoverageMapObserver` + `MaxMapFeedback` + `CrashFeedback`)
/// campaign with standard `HavocScheduledMutator` over `seeds`.
///
/// # Errors
/// Returns [`libafl::Error`] if `StdState`, `InProcessExecutor`, seed evaluation, or `fuzz_one` fails.
pub fn run_coverage_guided_campaign<H>(
    harness_fn: &mut H,
    eval_count: &AtomicUsize,
    target_iterations: usize,
    seed: u64,
    seeds: Vec<Vec<u8>>,
) -> Result<CoverageCampaignStats, libafl::Error>
where
    H: FnMut(&BytesInput) -> ExitKind,
{
    let extra_mutator = HavocScheduledMutator::with_max_stack_pow(havoc_mutations(), 2);
    run_coverage_guided_campaign_with_mutator(
        harness_fn,
        eval_count,
        target_iterations,
        seed,
        seeds,
        extra_mutator,
    )
}

/// Execute a coverage-guided `LibAFL` (`CoverageMapObserver` + `MaxMapFeedback` + `CrashFeedback`)
/// campaign pairing `HavocScheduledMutator` with a custom domain [`Mutator`] (`Autarkie` or `Nautilus`).
///
/// # Errors
/// Returns [`libafl::Error`] if `StdState`, `InProcessExecutor`, seed evaluation, or `fuzz_one` fails.
pub fn run_coverage_guided_campaign_with_mutator<H, M>(
    harness_fn: &mut H,
    eval_count: &AtomicUsize,
    target_iterations: usize,
    seed: u64,
    seeds: Vec<Vec<u8>>,
    custom_mutator: M,
) -> Result<CoverageCampaignStats, libafl::Error>
where
    H: FnMut(&BytesInput) -> ExitKind,
    M: Mutator<BytesInput, FuzzStdState>,
{
    let _guard = acquire_inproc_exec_lock();
    reset_campaign_coverage();

    let observer = CoverageMapObserver::new(COVERAGE_OBSERVER_NAME);
    let mut feedback = MaxMapFeedback::new(&observer);
    let mut objective = CrashFeedback::new();

    let mut state: FuzzStdState = StdState::new(
        StdRand::with_seed(seed.max(1)),
        InMemoryCorpus::new(),
        InMemoryCorpus::new(),
        &mut feedback,
        &mut objective,
    )?;

    let mut fuzzer = StdFuzzer::new(QueueScheduler::new(), feedback, objective);
    let mut mgr = SimpleEventManager::new(NopMonitor::new());
    let mut executor = InProcessExecutor::builder()
        .crashdump(false)
        .harness(harness_fn)
        .observers(tuple_list!(observer))
        .fuzzer(&mut fuzzer)
        .state(&mut state)
        .event_mgr(&mut mgr)
        .build()?;

    let seed_list = if seeds.is_empty() {
        vec![vec![0_u8; COMPAT_DEFAULT_SEED_LEN]]
    } else {
        seeds
    };
    let initial_seeds = seed_list.len();
    for raw_seed in seed_list {
        let seed_input = BytesInput::new(raw_seed);
        let _eval_res = fuzzer.evaluate_input(&mut state, &mut executor, &mut mgr, &seed_input)?;
    }
    if state.corpus().count() == 0 {
        let _fallback_id = state.corpus_mut().add(
            BytesInput::new(vec![COMPAT_FALLBACK_SEED_BYTE; COMPAT_DEFAULT_SEED_LEN]).into(),
        )?;
    }

    let stage_iters = bounded_stage_iterations(COMPAT_STAGE_ITERS);
    let havoc =
        HavocScheduledMutator::with_max_stack_pow(havoc_mutations(), COMPAT_HAVOC_STACK_POW);
    let mut stages = tuple_list!(
        StdMutationalStage::with_max_iterations(custom_mutator, stage_iters),
        StdMutationalStage::with_max_iterations(havoc, stage_iters),
    );

    let goal = target_iterations.max(1);
    while eval_count.load(Ordering::Relaxed) < goal {
        let _corpus_id = fuzzer.fuzz_one(&mut stages, &mut executor, &mut state, &mut mgr)?;
    }

    drop(executor);

    Ok(CoverageCampaignStats {
        executions: eval_count.load(Ordering::Relaxed),
        initial_seeds,
        corpus_count: state.corpus().count(),
        solutions_count: state.solutions().count(),
        covered_map_entries: campaign_covered_entries(),
    })
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use libafl::{executors::ExitKind, inputs::BytesInput};

    use super::{
        COVERAGE_MAP_SIZE, acquire_non_inproc_test_guard, classify_hitcount, record_branch,
        record_edge, record_value_class, run_coverage_guided_campaign,
    };

    #[test]
    fn coverage_guided_campaign_grows_corpus_on_multi_branch_target()
    -> Result<(), Box<dyn std::error::Error>> {
        {
            let _guard = acquire_non_inproc_test_guard();
            assert_eq!(classify_hitcount(0), 0);
            assert_eq!(classify_hitcount(1), 1);
            assert_eq!(classify_hitcount(3), 4);
            assert_eq!(classify_hitcount(200), 128);
        }

        let evals = AtomicUsize::new(0);
        let mut harness = |input: &BytesInput| {
            let _idx = evals.fetch_add(1, Ordering::Relaxed);
            let bytes = input.as_ref();
            record_value_class(1, bytes.len() as u64);
            if let Some(&b0) = bytes.first() {
                record_edge(usize::from(b0 % 16));
                record_branch(2, b0 > 127);
            }
            if let Some(&b1) = bytes.get(1) {
                record_branch(3, b1.is_multiple_of(3));
            }
            ExitKind::Ok
        };

        let stats = run_coverage_guided_campaign(
            &mut harness,
            &evals,
            128,
            0xC07E_182A,
            vec![vec![0_u8; 8]],
        )?;

        let _guard = acquire_non_inproc_test_guard();
        assert!(stats.executions >= 128);
        assert_eq!(stats.initial_seeds, 1);
        assert!(
            stats.corpus_count > stats.initial_seeds,
            "MaxMapFeedback must grow corpus beyond single seed (got {})",
            stats.corpus_count
        );
        assert!(
            stats.covered_map_entries >= 4 && stats.covered_map_entries <= COVERAGE_MAP_SIZE,
            "Expected >= 4 covered map buckets, got {}",
            stats.covered_map_entries
        );
        assert_eq!(stats.solutions_count, 0);
        Ok(())
    }
}
