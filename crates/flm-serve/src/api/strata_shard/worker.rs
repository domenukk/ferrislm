//! Worker executor, bounded session LRU, zero-alloc decode snapshot path, and dedicated
//! persistent OS compute thread (`flm-strata-exec`) for `Strata` (`qwen4exp`) shards.

#![forbid(unsafe_code)]

#[cfg(not(target_arch = "wasm32"))]
use std::sync::{OnceLock, atomic::AtomicU64};
use std::{
    collections::BTreeMap,
    ops::Range,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use flm_common::Error;
use flm_config::placement::DEFAULT_MAX_WORKER_SESSIONS;
use flm_engine::device::LayerRangeWorkerInfo;
use flm_model::strata::{
    StrataGpuAccel, StrataModel, StrataRangeStateSnapshot, StrataSessionState,
    forward::{MAX_STRATA_CLUSTER_PHONES, StrataShardBatchPacket},
    session::StrataEngine,
};

use super::{
    DEFAULT_STRATA_WORKER_SESSIONS, MAX_RING_HOPS, MAX_STRATA_SPECULATIVE_BATCH,
    STRATA_COLD_SESSION_DIAGNOSTIC,
};

const DEFAULT_STATELESS_SESSION_KEY: &str = "__default__";
const LAYER_WEIGHT_PROBE_BUDGET_BYTES: u64 = 1_u64 << 50;
const MAX_STRATA_WORKER_SNAPSHOTS: usize = MAX_STRATA_SPECULATIVE_BATCH + 1;
/// Bounded queue depth on the persistent `"flm-strata-exec"` compute thread.
#[cfg(not(target_arch = "wasm32"))]
const STRATA_EXEC_QUEUE_BOUND: usize = 16;
/// Coalescing cooldown (ms) preventing duplicate CPU DVFS pre-wake bursts within 15 ms.
#[cfg(not(target_arch = "wasm32"))]
pub(super) const STRATA_CPU_PREWAKE_COOLDOWN_MS: u64 = 15;
/// Parallel CPU DVFS ramp burst duration in microseconds (`1.2 ms`) per hop-ahead wake.
#[cfg(not(target_arch = "wasm32"))]
const STRATA_CPU_DVFS_BURST_MICROS: u64 = 1_200;
/// Inner FMA iterations between `Instant::now()` checks during a CPU DVFS ramp burst.
#[cfg(not(target_arch = "wasm32"))]
const DVFS_SPIN_INNER_ITERS: u32 = 256;

#[derive(Debug)]
struct StrataWorkerSession {
    state: StrataSessionState,
    snapshots: BTreeMap<usize, StrataRangeStateSnapshot>,
    scratch_snapshots: Vec<StrataRangeStateSnapshot>,
}

impl StrataWorkerSession {
    fn new(state: StrataSessionState) -> Self {
        Self {
            state,
            snapshots: BTreeMap::new(),
            scratch_snapshots: Vec::with_capacity(MAX_STRATA_SPECULATIVE_BATCH),
        }
    }

    fn reset(&mut self) {
        self.state.reset();
        self.snapshots.clear();
        self.scratch_snapshots.clear();
    }

    fn prune_before(&mut self, min_pos: usize) {
        self.snapshots.retain(|&pos, _| pos >= min_pos);
    }

    fn enforce_snapshot_cap(&mut self) {
        while self.snapshots.len() > MAX_STRATA_WORKER_SNAPSHOTS {
            let Some(&oldest) = self.snapshots.keys().next() else {
                break;
            };
            self.snapshots.remove(&oldest);
        }
    }

    fn commit_scratch_snapshots(&mut self, min_pos: usize) {
        self.prune_before(min_pos);
        for snap in self.scratch_snapshots.drain(..) {
            self.snapshots.insert(snap.pos, snap);
        }
        self.enforce_snapshot_cap();
    }

    fn push_single_snapshot(&mut self, min_pos: usize, snap: StrataRangeStateSnapshot) {
        self.prune_before(min_pos);
        self.snapshots.insert(snap.pos, snap);
        self.enforce_snapshot_cap();
    }
}

#[derive(Clone, Debug)]
pub(crate) enum StrataModelHandle {
    Model(Arc<StrataModel>),
    Engine(StrataEngine),
}

impl StrataModelHandle {
    #[inline]
    #[must_use]
    pub(crate) fn as_model(&self) -> &StrataModel {
        match self {
            Self::Model(arc) => arc.as_ref(),
            Self::Engine(engine) => engine.model(),
        }
    }
}

#[derive(Debug)]
struct StrataSessionSlot {
    state: Arc<Mutex<StrataWorkerSession>>,
    last_access_tick: u64,
}

#[derive(Debug, Default)]
struct StrataSessionLru {
    entries: BTreeMap<String, StrataSessionSlot>,
    clock: u64,
}

impl StrataSessionLru {
    const fn next_tick(&mut self) -> u64 {
        self.clock = self.clock.saturating_add(1);
        self.clock
    }

    fn get_and_touch(&mut self, key: &str) -> Option<Arc<Mutex<StrataWorkerSession>>> {
        let tick = self.next_tick();
        let slot = self.entries.get_mut(key)?;
        slot.last_access_tick = tick;
        Some(Arc::clone(&slot.state))
    }

    fn evict_lru_if_full(
        &mut self,
        max_sessions: usize,
    ) -> Option<Arc<Mutex<StrataWorkerSession>>> {
        if self.entries.len() < max_sessions {
            return None;
        }
        let victim_key = self
            .entries
            .iter()
            .min_by_key(|(_key, slot)| slot.last_access_tick)
            .map(|(key, _slot)| key.clone())?;
        self.entries.remove(&victim_key).map(|slot| slot.state)
    }

    fn insert(&mut self, key: String, state: Arc<Mutex<StrataWorkerSession>>) {
        let tick = self.next_tick();
        self.entries.insert(
            key,
            StrataSessionSlot {
                state,
                last_access_tick: tick,
            },
        );
    }
}

fn normalize_session_key(session_id: Option<&str>) -> &str {
    match session_id.map(str::trim).filter(|s| !s.is_empty()) {
        Some(explicit) => explicit,
        None => DEFAULT_STATELESS_SESSION_KEY,
    }
}

fn compute_served_layer_weight_bytes(model: &StrataModel, range: &Range<usize>) -> u64 {
    let n_layers = model.geometry().n_layers;
    if n_layers > 0 && n_layers <= MAX_STRATA_CLUSTER_PHONES {
        let budgets = vec![LAYER_WEIGHT_PROBE_BUDGET_BYTES; n_layers];
        match model.solve_phone_cluster_plan_with_context(&budgets, 0) {
            Ok(plan) => {
                let total: u64 = plan
                    .shards
                    .iter()
                    .filter(|s| s.layers.start >= range.start && s.layers.end <= range.end)
                    .fold(0_u64, |acc, s| acc.saturating_add(s.resident_weight_bytes));
                if total > 0 {
                    return total;
                }
            }
            Err(err) => {
                tracing::debug!(error = %err, "Strata layer weight probe fallback to fit plan");
            }
        }
    }
    let span = match u64::try_from(range.len()) {
        Ok(v) if v > 0 => v,
        _ => 1,
    };
    let denom = match u64::try_from(n_layers.max(1)) {
        Ok(v) if v > 0 => v,
        _ => 1,
    };
    model
        .fit_plan()
        .estimated_peak_rss_bytes
        .saturating_mul(span)
        .div_ceil(denom)
}

#[derive(Debug)]
struct StrataWorkerCore {
    model: StrataModelHandle,
    served_range: Range<usize>,
    max_sessions: AtomicUsize,
    active_layer_weight_bytes: u64,
    sessions: Mutex<StrataSessionLru>,
    #[cfg(not(target_arch = "wasm32"))]
    last_dvfs_activity_ms: AtomicU64,
}

impl StrataWorkerCore {
    fn max_sessions(&self) -> usize {
        self.max_sessions.load(Ordering::Acquire).max(1)
    }

    fn acquire_session_slot(
        &self,
        session_id: Option<&str>,
        start_pos: usize,
    ) -> flm_common::Result<Arc<Mutex<StrataWorkerSession>>> {
        let key = normalize_session_key(session_id);
        let mut guard = match self.sessions.lock() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!("StrataLayerRangeWorker LRU mutex poisoned; recovering");
                poisoned.into_inner()
            }
        };
        if let Some(existing) = guard.get_and_touch(key) {
            return Ok(existing);
        }
        if start_pos > 0 {
            return Err(Error::InvalidArgument(format!(
                "strata shard start_pos ({start_pos}) {STRATA_COLD_SESSION_DIAGNOSTIC} (0) for session '{key}'"
            )));
        }
        let session_arc = match guard.evict_lru_if_full(self.max_sessions()) {
            Some(reusable) if Arc::strong_count(&reusable) == 1 => {
                match reusable.lock() {
                    Ok(mut st) => st.reset(),
                    Err(poisoned) => {
                        tracing::warn!("Evicted StrataSessionState mutex poisoned; resetting");
                        poisoned.into_inner().reset();
                    }
                }
                reusable
            }
            Some(_) | None => Arc::new(Mutex::new(StrataWorkerSession::new(
                self.model.as_model().new_session_state()?,
            ))),
        };
        guard.insert(key.to_owned(), Arc::clone(&session_arc));
        drop(guard);
        Ok(session_arc)
    }

    fn forward_batch(
        &self,
        session_id: Option<&str>,
        req_range: Range<usize>,
        packet: &mut StrataShardBatchPacket,
    ) -> flm_common::Result<()> {
        if req_range.is_empty()
            || req_range.start < self.served_range.start
            || req_range.end > self.served_range.end
        {
            return Err(Error::InvalidArgument(format!(
                "requested Strata layer range [{}..{}) outside worker served range [{}..{})",
                req_range.start, req_range.end, self.served_range.start, self.served_range.end
            )));
        }
        let slot = self.acquire_session_slot(session_id, packet.start_pos)?;
        let mut sess_guard = match slot.lock() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!("StrataSessionState mutex poisoned; recovering");
                poisoned.into_inner()
            }
        };
        let sess = &mut *sess_guard;
        let model = self.model.as_model();
        let cur_pos = sess.state.position();
        if packet.start_pos == 0 {
            if cur_pos > 0 {
                sess.reset();
            }
        } else if packet.start_pos > cur_pos {
            drop(sess_guard);
            return Err(Error::InvalidArgument(format!(
                "strata shard start_pos ({}) {STRATA_COLD_SESSION_DIAGNOSTIC} ({cur_pos})",
                packet.start_pos
            )));
        } else if packet.start_pos < cur_pos {
            if let Some(snap) = sess.snapshots.get(&packet.start_pos) {
                model.restore_range_snapshot(&mut sess.state, snap);
                drop(
                    sess.snapshots
                        .split_off(&(packet.start_pos.saturating_add(1))),
                );
            } else {
                drop(sess_guard);
                return Err(Error::InvalidArgument(format!(
                    "strata shard start_pos ({}) precedes recurrent worker sequence position ({cur_pos}); reset with start_pos=0",
                    packet.start_pos
                )));
            }
        }
        let batch_start = packet.start_pos;
        let capture_spec =
            batch_start > 0 && (2..=MAX_STRATA_SPECULATIVE_BATCH).contains(&packet.batch_tokens);
        let result = if capture_spec {
            sess.scratch_snapshots.clear();
            let r = model.forward_layer_range_speculative_batch(
                &mut sess.state,
                req_range,
                packet,
                &mut sess.scratch_snapshots,
            );
            if matches!(r, Ok(())) {
                sess.commit_scratch_snapshots(batch_start);
            } else {
                sess.scratch_snapshots.clear();
            }
            r
        } else {
            let r =
                model.forward_layer_range_batch(&mut sess.state, req_range.clone(), packet, None);
            if matches!(r, Ok(())) {
                let end_pos = sess.state.position();
                if batch_start > 0 && packet.batch_tokens == 1 {
                    sess.prune_before(end_pos);
                } else {
                    let end_snap = model.capture_range_snapshot(&sess.state, req_range, end_pos);
                    sess.push_single_snapshot(batch_start, end_snap);
                }
            }
            r
        };
        drop(sess_guard);
        #[cfg(not(target_arch = "wasm32"))]
        self.last_dvfs_activity_ms.store(
            flm_runtime::ring_stream::current_epoch_ms(),
            Ordering::Release,
        );
        result
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct StrataExecJob {
    session_id: Option<String>,
    req_range: Range<usize>,
    packet: StrataShardBatchPacket,
    reply: tokio::sync::oneshot::Sender<flm_common::Result<StrataShardBatchPacket>>,
}

#[cfg(not(target_arch = "wasm32"))]
enum StrataExecCmd {
    Forward(Box<StrataExecJob>),
    CpuDvfsPrewake { seq_pos: u32 },
}

#[cfg(not(target_arch = "wasm32"))]
fn run_strata_cpu_dvfs_burst(seq_pos: u32) {
    let pool = flm_common::global_cpu_thread_pool();
    let ran_all = flm_common::parallel_scoped::broadcast_all_threads(&|| {
        let deadline = std::time::Instant::now()
            + std::time::Duration::from_micros(STRATA_CPU_DVFS_BURST_MICROS);
        let mut acc = 1.0_f32;
        while std::time::Instant::now() < deadline {
            for _ in 0..DVFS_SPIN_INNER_ITERS {
                acc = acc.mul_add(1.000_001_f32, 0.000_001_f32);
            }
            acc = std::hint::black_box(acc);
        }
        if !acc.is_finite() {
            tracing::trace!(acc, "Strata DVFS warmup accumulator saturated");
        }
    });
    tracing::trace!(
        seq_pos,
        threads = pool.num_threads(),
        ran_all,
        "Completed Strata hop-ahead CPU DVFS pre-wake burst"
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
struct StrataExecThread {
    tx: Option<tokio::sync::mpsc::Sender<StrataExecCmd>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl StrataExecThread {
    fn spawn(core: Arc<StrataWorkerCore>) -> Result<Self, String> {
        let (tx, mut rx) = tokio::sync::mpsc::channel::<StrataExecCmd>(STRATA_EXEC_QUEUE_BOUND);
        let handle = std::thread::Builder::new()
            .name("flm-strata-exec".to_owned())
            .spawn(move || {
                while let Some(cmd) = rx.blocking_recv() {
                    match cmd {
                        StrataExecCmd::Forward(job) => {
                            let StrataExecJob {
                                session_id,
                                req_range,
                                mut packet,
                                reply,
                            } = *job;
                            let res = core
                                .forward_batch(session_id.as_deref(), req_range, &mut packet)
                                .map(|()| packet);
                            if let Err(unsent) = reply.send(res) {
                                match unsent {
                                    Ok(pkt) => tracing::trace!(
                                        batch_tokens = pkt.batch_tokens,
                                        "Strata persistent worker caller dropped reply channel"
                                    ),
                                    Err(err) => tracing::trace!(
                                        error = %err,
                                        "Strata persistent worker caller dropped error reply channel"
                                    ),
                                }
                            }
                        }
                        StrataExecCmd::CpuDvfsPrewake { seq_pos } => {
                            run_strata_cpu_dvfs_burst(seq_pos);
                        }
                    }
                }
            })
            .map_err(|err| format!("failed spawning flm-strata-exec thread: {err}"))?;
        Ok(Self {
            tx: Some(tx),
            handle: Some(handle),
        })
    }

    const fn sender(&self) -> Option<&tokio::sync::mpsc::Sender<StrataExecCmd>> {
        self.tx.as_ref()
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for StrataExecThread {
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(handle) = self.handle.take()
            && handle.thread().id() != std::thread::current().id()
            && let Err(panic_err) = handle.join()
        {
            tracing::warn!(error = ?panic_err, "flm-strata-exec thread panicked before exit");
        }
    }
}

/// Worker executor serving a contiguous `[start_layer..end_layer)` shard of a [`StrataModel`]
/// across a bounded LRU table (`max_sessions`, default `8`) of [`StrataSessionState`]s.
#[derive(Debug)]
pub struct StrataLayerRangeWorker {
    core: Arc<StrataWorkerCore>,
    #[cfg(not(target_arch = "wasm32"))]
    exec_thread: OnceLock<Result<StrataExecThread, String>>,
}

impl StrataLayerRangeWorker {
    /// Creates a worker serving `served_range` over `model` with default bounded session LRU (`8`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidArgument`] if `served_range` is empty or exceeds `n_layers`.
    pub fn new(model: Arc<StrataModel>, served_range: Range<usize>) -> flm_common::Result<Self> {
        Self::from_handle(StrataModelHandle::Model(model), served_range)
    }

    /// Creates a worker serving `served_range` over a loaded [`StrataEngine`] (local or HTTP `Range`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidArgument`] if `served_range` is empty or exceeds `n_layers`.
    pub fn from_engine(
        engine: StrataEngine,
        served_range: Range<usize>,
    ) -> flm_common::Result<Self> {
        Self::from_handle(StrataModelHandle::Engine(engine), served_range)
    }

    pub(crate) fn from_handle(
        model: StrataModelHandle,
        served_range: Range<usize>,
    ) -> flm_common::Result<Self> {
        let n_layers = model.as_model().geometry().n_layers;
        if served_range.is_empty() || served_range.end > n_layers {
            return Err(Error::InvalidArgument(format!(
                "invalid Strata worker layer range [{}..{}) for model with {n_layers} layers",
                served_range.start, served_range.end
            )));
        }
        let active_layer_weight_bytes =
            compute_served_layer_weight_bytes(model.as_model(), &served_range);
        let default_sessions = DEFAULT_STRATA_WORKER_SESSIONS.max(DEFAULT_MAX_WORKER_SESSIONS);
        Ok(Self {
            core: Arc::new(StrataWorkerCore {
                model,
                served_range,
                max_sessions: AtomicUsize::new(default_sessions),
                active_layer_weight_bytes,
                sessions: Mutex::new(StrataSessionLru::default()),
                #[cfg(not(target_arch = "wasm32"))]
                last_dvfs_activity_ms: AtomicU64::new(0),
            }),
            #[cfg(not(target_arch = "wasm32"))]
            exec_thread: OnceLock::new(),
        })
    }

    /// Sets the maximum concurrent [`StrataSessionState`] slots retained before LRU eviction (`>= 1`).
    #[must_use]
    pub fn with_max_sessions(self, max_sessions: usize) -> Self {
        self.core
            .max_sessions
            .store(max_sessions.max(1), Ordering::Release);
        self
    }

    /// Underlying [`StrataModel`].
    #[must_use]
    pub fn model(&self) -> &StrataModel {
        self.core.model.as_model()
    }

    /// Contiguous `[start_layer..end_layer)` served by this worker.
    #[must_use]
    pub fn served_range(&self) -> Range<usize> {
        self.core.served_range.clone()
    }

    /// Maximum session slots retained before LRU eviction.
    #[must_use]
    pub fn max_sessions(&self) -> usize {
        self.core.max_sessions()
    }

    /// Number of session slots currently resident in the bounded LRU table.
    #[must_use]
    pub fn active_session_count(&self) -> usize {
        match self.core.sessions.lock() {
            Ok(guard) => guard.entries.len(),
            Err(poisoned) => {
                tracing::warn!("StrataLayerRangeWorker LRU mutex poisoned; recovering");
                poisoned.into_inner().entries.len()
            }
        }
    }

    /// Returns `true` when `session_id` currently occupies a slot in the bounded LRU table.
    #[must_use]
    pub fn has_session(&self, session_id: &str) -> bool {
        let key = normalize_session_key(Some(session_id));
        match self.core.sessions.lock() {
            Ok(guard) => guard.entries.contains_key(key),
            Err(poisoned) => {
                tracing::warn!("StrataLayerRangeWorker LRU mutex poisoned; recovering");
                poisoned.into_inner().entries.contains_key(key)
            }
        }
    }

    /// Returns `(retained_snapshot_count, total_qsa_bookmark_bytes)` for `session_id` (`(0, 0)` if absent).
    #[must_use]
    pub fn session_snapshot_metrics(&self, session_id: Option<&str>) -> (usize, usize) {
        let key = normalize_session_key(session_id);
        let slot = match self.core.sessions.lock() {
            Ok(guard) => guard.entries.get(key).map(|s| Arc::clone(&s.state)),
            Err(poisoned) => poisoned
                .into_inner()
                .entries
                .get(key)
                .map(|s| Arc::clone(&s.state)),
        };
        let Some(slot_arc) = slot else {
            return (0, 0);
        };
        let sess = match slot_arc.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let qsa_bytes = sess
            .snapshots
            .values()
            .fold(0usize, |acc, s| acc.saturating_add(s.qsa_bookmark_bytes()));
        (sess.snapshots.len(), qsa_bytes)
    }

    /// Returns `true` when hardware GPU compute weights are active on this worker.
    #[must_use]
    pub fn gpu_enabled(&self) -> bool {
        self.core
            .model
            .as_model()
            .gpu()
            .is_some_and(StrataGpuAccel::has_any_gpu_weights)
    }

    /// Live [`LayerRangeWorkerInfo`] exposed via `GET /v1/flm/capabilities`.
    #[must_use]
    pub fn worker_info(&self) -> LayerRangeWorkerInfo {
        LayerRangeWorkerInfo {
            start_layer: self.core.served_range.start,
            end_layer: self.core.served_range.end,
            active_layer_weight_bytes: self.core.active_layer_weight_bytes,
            active_sessions: self.active_session_count(),
            max_sessions: self.max_sessions(),
            gpu_enabled: self.gpu_enabled(),
            max_ring_hops: MAX_RING_HOPS,
        }
    }

    /// Executes `req_range` over `packet` inside `session_id`'s state, capturing per-token
    /// speculative rollback snapshots on multi-token speculative decode micro-batches
    /// (`2 <= batch_tokens <= 16`) while skipping redundant snapshot allocations on single-token
    /// decode steps (`batch_tokens == 1`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidArgument`] on invalid range or unrecorded `start_pos`, or propagates
    /// [`StrataModel::forward_layer_range_batch`] errors.
    pub fn forward_batch(
        &self,
        session_id: Option<&str>,
        req_range: Range<usize>,
        packet: &mut StrataShardBatchPacket,
    ) -> flm_common::Result<()> {
        self.core.forward_batch(session_id, req_range, packet)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn exec_sender(&self) -> flm_common::Result<&tokio::sync::mpsc::Sender<StrataExecCmd>> {
        let init = self
            .exec_thread
            .get_or_init(|| StrataExecThread::spawn(Arc::clone(&self.core)));
        match init {
            Ok(thread) => thread.sender().ok_or_else(|| {
                Error::Compute("flm-strata-exec worker channel is closed".to_owned())
            }),
            Err(msg) => Err(Error::Compute(msg.clone())),
        }
    }

    /// Dispatches `forward_batch` onto this worker's dedicated persistent `"flm-strata-exec"` OS
    /// thread so L1/L2 caches and CPU core affinity remain warm across ring hops.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) async fn forward_batch_async(
        &self,
        session_id: Option<String>,
        req_range: Range<usize>,
        packet: StrataShardBatchPacket,
    ) -> flm_common::Result<StrataShardBatchPacket> {
        let sender = self.exec_sender()?;
        let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
        sender
            .send(StrataExecCmd::Forward(Box::new(StrataExecJob {
                session_id,
                req_range,
                packet,
                reply: reply_tx,
            })))
            .await
            .map_err(|err| Error::Compute(format!("flm-strata-exec channel closed: {err}")))?;
        reply_rx
            .await
            .map_err(|err| Error::Compute(format!("flm-strata-exec reply dropped: {err}")))?
    }

    /// Schedules a rate-limited (`>= 15 ms` coalescing) `1.2 ms` parallel CPU DVFS warmup burst
    /// on the persistent `"flm-strata-exec"` thread + global CPU thread pool.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn trigger_cpu_dvfs_prewake(
        &self,
        state: &crate::state::AppState,
        seq_pos: u32,
    ) -> bool {
        if state.config.device_power_snapshot().is_some_and(|power| {
            power.thermal_throttling
                || power.thermal_status_level >= crate::embedded::THERMAL_STATUS_MODERATE
        }) {
            tracing::trace!(
                seq_pos,
                "Skipped Strata CPU DVFS pre-wake under thermal throttling"
            );
            return false;
        }
        let now_ms = flm_runtime::ring_stream::current_epoch_ms();
        if let Err(prev_ms) = self.core.last_dvfs_activity_ms.try_update(
            Ordering::AcqRel,
            Ordering::Acquire,
            |prev| {
                if prev > 0 && now_ms.saturating_sub(prev) < STRATA_CPU_PREWAKE_COOLDOWN_MS {
                    None
                } else {
                    Some(now_ms)
                }
            },
        ) {
            tracing::trace!(
                prev_ms,
                seq_pos,
                "Coalesced Strata CPU DVFS pre-wake within cooldown window"
            );
            return false;
        }
        let sender = match self.exec_sender() {
            Ok(tx) => tx,
            Err(err) => {
                tracing::debug!(error = %err, "Failed obtaining flm-strata-exec thread for DVFS pre-wake");
                return false;
            }
        };
        match sender.try_send(StrataExecCmd::CpuDvfsPrewake { seq_pos }) {
            Ok(()) => true,
            Err(err) => {
                tracing::trace!(error = %err, seq_pos, "Skipped Strata CPU DVFS pre-wake because exec queue is busy");
                false
            }
        }
    }
}
