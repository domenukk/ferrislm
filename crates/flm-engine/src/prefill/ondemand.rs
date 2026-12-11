//! Adaptive streamed-MoE prefill mode, crossover, and whole-layer CSR staging (`L192.C`).

#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    fmt,
    str::FromStr,
    sync::{
        Arc, Mutex, OnceLock, Weak,
        atomic::{AtomicU64, Ordering},
    },
    thread::ThreadId,
};

use flm_common::{Error, ExpertId, LayerIdx, Result, SlotId};
use flm_model::{MlpModule, model::Model, modules::MoeBlock};
use flm_stream::{
    MoePrefetchStrategy, ResidencyManager, SlotPool, StreamMode, Ticket, next_global_ticket_id,
};
use gpu_compute::CommandStream;

use super::{
    gpu_batched::{GpuPrefillScratch, GpuPrefillTraceEvent, record_gpu_prefill_trace_event},
    gpu_batched_mlp::{
        GpuChunkExecEnv, execute_fully_resident_moe_tokens, readback_boundary_token_router_topk,
        submit_wait_reset,
    },
};
use crate::{
    decode::helpers::map_compute_error, state::SessionState,
    state_machine::slots::MAX_SCOPED_WINDOW_CHUNKS,
};

/// Canonical string label for [`StreamedPrefillMode::Auto`].
pub const STREAMED_PREFILL_MODE_AUTO: &str = "auto";
/// Canonical string label for [`StreamedPrefillMode::WholeLayer`].
pub const STREAMED_PREFILL_MODE_WHOLE_LAYER: &str = "whole-layer";
/// Canonical string label for [`StreamedPrefillMode::OnDemand`].
pub const STREAMED_PREFILL_MODE_ONDEMAND: &str = "ondemand";

/// Residency ratio (`slots / total_routed_experts`) at or above which all experts are resident.
pub const FULL_RESIDENCY_RATIO: f64 = 1.0;
/// Relative GPU memory-bandwidth cost of one unbatched `M = 1` expert `gather_qmv` dispatch
/// normalized against a cold expert bundle upload (`L192.C`).
pub const ONDEMAND_QMV_DISPATCH_WEIGHT: f64 = 0.045;
/// Cross-layer cache-thrash weight applied to warm slots during whole-layer staging (`L192.C`).
pub const WHOLE_LAYER_CACHE_THRASH_WEIGHT: f64 = 0.5;
/// Fixed CSR bucket-build and single-pass weight-read cost as a fraction of one expert upload.
pub const WHOLE_LAYER_CSR_OVERHEAD_FRACTION: f64 = 0.02;

/// Minimum chunk token count required to invoke GPU CSR whole-layer batched MoE prefill.
const MIN_WHOLE_LAYER_CSR_TOKENS: usize = 2;
/// Bit mask extracting the lower 16 bits of a `u64` (`0xFFFF`).
const U16_MASK: u64 = 0xFFFF;
/// Bit shift per 16-bit limb when converting `u64` to `f64`.
const U16_SHIFT: u32 = 16;
/// Scale factor `2^16` when accumulating 16-bit limbs into `f64`.
const TWO_POW_16_F64: f64 = 65_536.0;
/// Zero ratio constant.
const ZERO_RATIO: f64 = 0.0;
/// Zero counter constant.
const ZERO_COUNT: u64 = 0;

/// Execution strategy for multi-token streamed-MoE prompt prefill (`L192.C`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum StreamedPrefillMode {
    /// Analytically route short streamed prompts to [`Self::OnDemand`] and long prompts to [`Self::WholeLayer`].
    #[default]
    Auto,
    /// Stage all layer experts in one batch and execute a single GPU CSR-bucketed MoE pass.
    WholeLayer,
    /// Preserve per-layer slot partitions and upload only activated cold-miss experts (`--prefill-ondemand`).
    OnDemand,
}

impl StreamedPrefillMode {
    /// Canonical kebab-case identifier for CLI/telemetry surfaces.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => STREAMED_PREFILL_MODE_AUTO,
            Self::WholeLayer => STREAMED_PREFILL_MODE_WHOLE_LAYER,
            Self::OnDemand => STREAMED_PREFILL_MODE_ONDEMAND,
        }
    }

    /// Map legacy boolean `--prefill-ondemand` flag to the corresponding [`Self`] variant.
    #[must_use]
    pub const fn from_ondemand_flag(ondemand: bool) -> Self {
        if ondemand { Self::OnDemand } else { Self::Auto }
    }
}

impl fmt::Display for StreamedPrefillMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for StreamedPrefillMode {
    type Err = Error;

    fn from_str(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case(STREAMED_PREFILL_MODE_AUTO) {
            Ok(Self::Auto)
        } else if trimmed.eq_ignore_ascii_case(STREAMED_PREFILL_MODE_WHOLE_LAYER)
            || trimmed.eq_ignore_ascii_case("whole_layer")
            || trimmed.eq_ignore_ascii_case("wholelayer")
        {
            Ok(Self::WholeLayer)
        } else if trimmed.eq_ignore_ascii_case(STREAMED_PREFILL_MODE_ONDEMAND)
            || trimmed.eq_ignore_ascii_case("on-demand")
            || trimmed.eq_ignore_ascii_case("on_demand")
        {
            Ok(Self::OnDemand)
        } else {
            Err(Error::Config(format!(
                "invalid streamed prefill mode '{raw}'; expected '{STREAMED_PREFILL_MODE_AUTO}', \
                 '{STREAMED_PREFILL_MODE_WHOLE_LAYER}', or '{STREAMED_PREFILL_MODE_ONDEMAND}'"
            )))
        }
    }
}

fn usize_to_f64(value: usize) -> f64 {
    let mut rem = value as u64;
    let mut scale = FULL_RESIDENCY_RATIO;
    let mut acc = ZERO_RATIO;
    while rem > 0 {
        let limb = (rem & U16_MASK) as u16;
        acc = f64::from(limb).mul_add(scale, acc);
        scale *= TWO_POW_16_F64;
        rem >>= U16_SHIFT;
    }
    acc
}

fn sanitize_resident_ratio(resident_ratio: f64) -> f64 {
    if resident_ratio.is_nan() || resident_ratio <= ZERO_RATIO {
        ZERO_RATIO
    } else if resident_ratio >= FULL_RESIDENCY_RATIO {
        FULL_RESIDENCY_RATIO
    } else {
        resident_ratio
    }
}

/// Expected distinct routed experts activated in one MoE layer across `prompt_tokens` (`L192.C`).
///
/// Evaluates `E * (1 - (1 - top_k / E)^M)` under independent uniform top-`k` routing.
#[must_use]
pub fn expected_active_experts(prompt_tokens: usize, n_experts: usize, top_k: usize) -> f64 {
    if prompt_tokens == 0 || n_experts == 0 || top_k == 0 {
        return ZERO_RATIO;
    }
    let e_f64 = usize_to_f64(n_experts);
    if top_k >= n_experts {
        return e_f64;
    }
    let k_f64 = usize_to_f64(top_k);
    let m_f64 = usize_to_f64(prompt_tokens);
    let log_single_miss = (-k_f64 / e_f64).ln_1p();
    let active_fraction = -(m_f64 * log_single_miss).exp_m1();
    (e_f64 * active_fraction).clamp(ZERO_RATIO, e_f64)
}

/// Analytical crossover between on-demand and whole-layer streamed MoE prefill (`L192.C`).
///
/// Returns `true` for slot-preserving on-demand active-expert streaming and `false` for coalesced
/// whole-layer CSR batched prefill:
/// - [`StreamedPrefillMode::WholeLayer`] always returns `false`.
/// - Resident layers/models (`resident_ratio >= 1.0`) and degenerate zero dimensions always
///   return `false` so zero-I/O resident CSR prefill runs unimpeded.
/// - [`StreamedPrefillMode::OnDemand`] returns `true` for every streamed configuration
///   (`resident_ratio < 1.0`, `prompt_tokens >= 1`, `n_experts >= 1`, `top_k >= 1`).
/// - [`StreamedPrefillMode::Auto`] selects on-demand when expected cold active-expert uploads plus
///   unbatched QMV bandwidth are strictly cheaper than whole-layer reload plus slot-cache thrash.
#[must_use]
pub fn should_use_ondemand_streamed_prefill(
    mode: StreamedPrefillMode,
    prompt_tokens: usize,
    n_experts: usize,
    top_k: usize,
    resident_ratio: f64,
) -> bool {
    if mode == StreamedPrefillMode::WholeLayer || prompt_tokens == 0 || n_experts == 0 || top_k == 0
    {
        return false;
    }
    let ratio = sanitize_resident_ratio(resident_ratio);
    if ratio >= FULL_RESIDENCY_RATIO {
        return false;
    }
    match mode {
        StreamedPrefillMode::WholeLayer => false,
        StreamedPrefillMode::OnDemand => true,
        StreamedPrefillMode::Auto => {
            if top_k >= n_experts {
                return false;
            }
            let e_f64 = usize_to_f64(n_experts);
            let e_active = expected_active_experts(prompt_tokens, n_experts, top_k);
            let cold_fraction = FULL_RESIDENCY_RATIO - ratio;
            let expected_cold_reads = cold_fraction * e_active;
            let qmv_cost =
                ONDEMAND_QMV_DISPATCH_WEIGHT * usize_to_f64(prompt_tokens.saturating_mul(top_k));
            let ondemand_cost = expected_cold_reads + qmv_cost;
            let whole_layer_cost = e_f64
                * (cold_fraction
                    + WHOLE_LAYER_CACHE_THRASH_WEIGHT * ratio
                    + WHOLE_LAYER_CSR_OVERHEAD_FRACTION);
            ondemand_cost < whole_layer_cost
        }
    }
}

/// Compute the fraction of total routed experts currently resident in `state`'s slot pool.
#[must_use]
pub fn compute_session_resident_ratio(model: &Model, state: &SessionState) -> f64 {
    if state.is_fully_resident && !state.is_streaming_active() {
        return FULL_RESIDENCY_RATIO;
    }
    let total_experts: usize = model
        .layers
        .iter()
        .filter(|l| l.is_active())
        .filter_map(|l| match &l.mlp {
            MlpModule::Moe(moe) => Some(moe.num_experts),
            MlpModule::Dense(_) => None,
        })
        .sum();
    if total_experts == 0 {
        return FULL_RESIDENCY_RATIO;
    }
    let Some(res) = state
        .coordinator
        .as_ref()
        .map(flm_stream::PrefetchCoordinator::residency)
        .or_else(|| state.residency())
    else {
        return if state.slot_pool().is_some() {
            ZERO_RATIO
        } else {
            FULL_RESIDENCY_RATIO
        };
    };
    if res.is_fully_resident() {
        return FULL_RESIDENCY_RATIO;
    }
    let resident_total: usize = (0..model.layers.len())
        .map(|layer_idx| res.layer_resident_count(layer_idx))
        .sum();
    if resident_total >= total_experts {
        return FULL_RESIDENCY_RATIO;
    }
    (usize_to_f64(resident_total) / usize_to_f64(total_experts))
        .clamp(ZERO_RATIO, FULL_RESIDENCY_RATIO)
}

/// Whether boundary prerouter evaluation and lookahead prefetching are active for `state` (`L192.C`).
///
/// Returns `false` when `--no-prerouter` disabled lookahead (`MoePrefetchStrategy::Disabled` or
/// `prefetch_depth == 0` outside `StreamMode::Replace`) and on fully resident sessions without an
/// explicit host oracle.
#[must_use]
pub fn is_prefill_prerouter_enabled(state: &SessionState) -> bool {
    if let Some(coord) = state.coordinator.as_ref() {
        if coord.mode() == StreamMode::Replace {
            return true;
        }
        if coord.mode() == StreamMode::Resident && coord.residency().is_fully_resident() {
            return state.oracle.is_some();
        }
        return coord.prefetch_depth() > 0
            && (coord.strategy() != MoePrefetchStrategy::Disabled || state.oracle.is_some());
    }
    !state.is_fully_resident || state.oracle.is_some()
}

type PoolModeEntry = (usize, Weak<dyn SlotPool>, StreamedPrefillMode);
type ModelModeEntry = (usize, Weak<Model>, StreamedPrefillMode);

fn pool_mode_registry() -> &'static Mutex<Vec<PoolModeEntry>> {
    static REGISTRY: OnceLock<Mutex<Vec<PoolModeEntry>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(Vec::new()))
}

fn model_mode_registry() -> &'static Mutex<Vec<ModelModeEntry>> {
    static REGISTRY: OnceLock<Mutex<Vec<ModelModeEntry>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(Vec::new()))
}

pub(crate) fn register_engine_streamed_prefill_mode(
    model: &Arc<Model>,
    slot_pool: Option<&Arc<dyn SlotPool>>,
    mode: StreamedPrefillMode,
) {
    if let Some(pool) = slot_pool {
        let addr = Arc::as_ptr(pool).cast::<()>().addr();
        let weak = Arc::downgrade(pool);
        let mut guard = pool_mode_registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.retain(|(k, w, _)| w.strong_count() > 0 && (*k != addr || !w.ptr_eq(&weak)));
        guard.push((addr, weak, mode));
    } else {
        let addr = Arc::as_ptr(model).addr();
        let weak = Arc::downgrade(model);
        let mut guard = model_mode_registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.retain(|(k, w, _)| w.strong_count() > 0 && (*k != addr || !w.ptr_eq(&weak)));
        guard.push((addr, weak, mode));
    }
}

pub(crate) fn lookup_engine_streamed_prefill_mode(
    model: &Arc<Model>,
    slot_pool: Option<&Arc<dyn SlotPool>>,
    prefill_whole_layer_fallback: bool,
) -> StreamedPrefillMode {
    if let Some(pool) = slot_pool
        && let Some(mode) = lookup_slot_pool_mode(pool)
    {
        return mode;
    }
    if slot_pool.is_none() {
        let addr = Arc::as_ptr(model).addr();
        let weak = Arc::downgrade(model);
        let mut guard = model_mode_registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.retain(|(_, w, _)| w.strong_count() > 0);
        if let Some((_, _, mode)) = guard.iter().find(|(k, w, _)| *k == addr && w.ptr_eq(&weak)) {
            return *mode;
        }
    }
    StreamedPrefillMode::from_ondemand_flag(!prefill_whole_layer_fallback)
}

fn lookup_slot_pool_mode(pool: &Arc<dyn SlotPool>) -> Option<StreamedPrefillMode> {
    let addr = Arc::as_ptr(pool).cast::<()>().addr();
    let weak = Arc::downgrade(pool);
    let mut guard = pool_mode_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.retain(|(_, w, _)| w.strong_count() > 0);
    guard
        .iter()
        .find(|(k, w, _)| *k == addr && w.ptr_eq(&weak))
        .map(|(_, _, mode)| *mode)
}

fn scoped_mode_map() -> &'static Mutex<HashMap<ThreadId, StreamedPrefillMode>> {
    static MAP: OnceLock<Mutex<HashMap<ThreadId, StreamedPrefillMode>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

fn current_scoped_mode() -> Option<StreamedPrefillMode> {
    let tid = std::thread::current().id();
    let guard = scoped_mode_map()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.get(&tid).copied()
}

/// RAII guard installing an explicit [`StreamedPrefillMode`] for the current thread's prefill call.
pub(crate) struct ScopedStreamedPrefillMode {
    tid: ThreadId,
    prev: Option<StreamedPrefillMode>,
}

impl ScopedStreamedPrefillMode {
    pub(crate) fn enter(mode: StreamedPrefillMode) -> Self {
        let tid = std::thread::current().id();
        let mut guard = scoped_mode_map()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let prev = guard.insert(tid, mode);
        drop(guard);
        Self { tid, prev }
    }
}

impl Drop for ScopedStreamedPrefillMode {
    fn drop(&mut self) {
        let mut guard = scoped_mode_map()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match self.prev {
            Some(prev_mode) => {
                guard.insert(self.tid, prev_mode);
            }
            None => {
                guard.remove(&self.tid);
            }
        }
    }
}

/// Resolve the active [`StreamedPrefillMode`] for `state` (`L192.C`).
#[must_use]
pub fn resolve_session_streamed_prefill_mode(state: &SessionState) -> StreamedPrefillMode {
    if let Some(scoped) = current_scoped_mode() {
        return scoped;
    }
    if let Some(pool) = state.slot_pool.as_ref()
        && let Some(mode) = lookup_slot_pool_mode(pool)
    {
        return mode;
    }
    StreamedPrefillMode::Auto
}

static STREAMED_PREFILL_ONDEMAND_LAYERS_TOTAL: AtomicU64 = AtomicU64::new(ZERO_COUNT);
static STREAMED_PREFILL_WHOLE_LAYER_LAYERS_TOTAL: AtomicU64 = AtomicU64::new(ZERO_COUNT);
static STREAMED_PREFILL_EXPERT_UPLOADS_TOTAL: AtomicU64 = AtomicU64::new(ZERO_COUNT);

/// Total streamed-MoE prefill layer evaluations dispatched via slot-preserving `OnDemand` waves.
#[must_use]
pub fn streamed_prefill_ondemand_layers_total() -> u64 {
    STREAMED_PREFILL_ONDEMAND_LAYERS_TOTAL.load(Ordering::Relaxed)
}

/// Total streamed-MoE prefill layer evaluations dispatched via coalesced `WholeLayer` CSR batching.
#[must_use]
pub fn streamed_prefill_whole_layer_layers_total() -> u64 {
    STREAMED_PREFILL_WHOLE_LAYER_LAYERS_TOTAL.load(Ordering::Relaxed)
}

/// Total cold expert bundle uploads performed during GPU streamed-MoE prefill (`L192.C`).
#[must_use]
pub fn streamed_prefill_expert_uploads_total() -> u64 {
    STREAMED_PREFILL_EXPERT_UPLOADS_TOTAL.load(Ordering::Relaxed)
}

/// Reset all streamed-MoE prefill mode and upload counters to zero (`L192.C`).
pub fn reset_streamed_prefill_counters() {
    STREAMED_PREFILL_ONDEMAND_LAYERS_TOTAL.store(ZERO_COUNT, Ordering::Relaxed);
    STREAMED_PREFILL_WHOLE_LAYER_LAYERS_TOTAL.store(ZERO_COUNT, Ordering::Relaxed);
    STREAMED_PREFILL_EXPERT_UPLOADS_TOTAL.store(ZERO_COUNT, Ordering::Relaxed);
}

/// Check whether `idx` can execute coalesced whole-layer GPU CSR prefill on `state`'s slot pool.
pub(super) fn can_execute_whole_layer_streamed_moe(
    env: &GpuChunkExecEnv<'_>,
    state: &SessionState,
    scratch: &GpuPrefillScratch,
    moe: &MoeBlock,
) -> bool {
    if env.m_len < MIN_WHOLE_LAYER_CSR_TOKENS
        || moe.num_experts == 0
        || scratch.moe_csr_batch.is_none()
        || scratch.h_tokens.len() > 1
        || scratch.indices_tokens.len() > 1
    {
        return false;
    }
    let Some(coord) = state.coordinator.as_ref() else {
        return false;
    };
    if coord.mode() == StreamMode::SoftMiss || coord.io_pool().is_none() {
        return false;
    }
    let Some(pool) = state.slot_pool() else {
        return false;
    };
    if pool.num_slots() < moe.num_experts {
        return false;
    }
    if pool.num_chunks() > 1 {
        let chunks_covered = pool.num_slots().div_ceil(pool.slots_per_chunk().max(1));
        if chunks_covered > MAX_SCOPED_WINDOW_CHUNKS {
            return false;
        }
    }
    true
}

/// Decide whether layer `idx` will use whole-layer CSR batching (`true`) or on-demand waves (`false`).
pub(super) fn will_use_whole_layer_streamed_moe(
    env: &GpuChunkExecEnv<'_>,
    state: &SessionState,
    scratch: &GpuPrefillScratch,
    idx: LayerIdx,
    resident_ratio: f64,
) -> bool {
    let Some(layer) = env.model.layers.get(idx.get()) else {
        return false;
    };
    let MlpModule::Moe(moe) = &layer.mlp else {
        return false;
    };
    if !can_execute_whole_layer_streamed_moe(env, state, scratch, moe) {
        return false;
    }
    let prefill_mode = resolve_session_streamed_prefill_mode(state);
    !should_use_ondemand_streamed_prefill(
        prefill_mode,
        env.m_len,
        moe.num_experts,
        moe.top_k,
        resident_ratio,
    )
}

fn sync_state_residency_snapshot(dst: &mut Option<ResidencyManager>, src: &ResidencyManager) {
    match dst {
        Some(existing) => existing.clone_from(src),
        None => *dst = Some(src.clone()),
    }
}

fn collect_occupied_slots(model: &Model, res: &ResidencyManager, num_slots: usize) -> Vec<bool> {
    let mut occupied = vec![false; num_slots];
    for (l_idx, layer) in model.layers.iter().enumerate() {
        let MlpModule::Moe(moe) = &layer.mlp else {
            continue;
        };
        let lid = LayerIdx::new(l_idx);
        for exp_idx in 0..moe.num_experts {
            if let Some(slot) = res.get_resident_slot(lid, ExpertId::new(exp_idx))
                && let Some(flag) = occupied.get_mut(slot.get())
            {
                *flag = true;
            }
        }
    }
    occupied
}

struct WholeLayerStagePlan {
    hits_count: u64,
    evictions_count: u64,
    tickets: Vec<Ticket>,
    borrowed_experts: Vec<ExpertId>,
    restore_window_slots: Option<usize>,
}

fn plan_whole_layer_staging(
    model: &Model,
    res: &ResidencyManager,
    pool: &dyn SlotPool,
    idx: LayerIdx,
    num_experts: usize,
) -> Result<WholeLayerStagePlan> {
    let num_slots = pool.num_slots();
    let occupied = collect_occupied_slots(model, res, num_slots);
    let orig_partition = res.layer_partition(idx);
    let restore_window_slots = if orig_partition.is_some() {
        Some(pool.max_window_slots())
    } else {
        None
    };
    let (part_start, part_end) = orig_partition.map_or((0, 0), |p| {
        (p.base().get(), p.base().get().saturating_add(p.len()))
    });

    let mut reserved_slots = vec![false; num_slots];
    let mut missing_experts = Vec::with_capacity(num_experts);
    let mut hits_count = 0_u64;
    for exp_idx in 0..num_experts {
        let exp = ExpertId::new(exp_idx);
        if let Some(slot) = res.get_resident_slot(idx, exp) {
            if let Some(flag) = reserved_slots.get_mut(slot.get()) {
                *flag = true;
            }
            hits_count = hits_count.saturating_add(1);
        } else {
            missing_experts.push(exp);
        }
    }

    let mut free_part_slots = Vec::new();
    for slot_idx in part_start..part_end.min(num_slots) {
        if !occupied.get(slot_idx).copied().unwrap_or(false)
            && !reserved_slots.get(slot_idx).copied().unwrap_or(false)
        {
            free_part_slots.push(slot_idx);
        }
    }

    let mut tickets = Vec::with_capacity(missing_experts.len());
    let mut borrowed_experts = Vec::with_capacity(missing_experts.len());
    let mut evictions_count = 0_u64;
    let mut borrow_cursor = 0_usize;
    let mut free_part_iter = free_part_slots.into_iter();

    for exp in missing_experts {
        let (slot_idx, is_borrowed) = if let Some(part_slot) = free_part_iter.next() {
            (part_slot, false)
        } else {
            let found = loop {
                if borrow_cursor >= num_slots {
                    return Err(Error::Compute(format!(
                        "whole-layer prefill ran out of slots on layer {} (slots={num_slots}, experts={num_experts})",
                        idx.get()
                    )));
                }
                let cand = borrow_cursor;
                borrow_cursor += 1;
                let in_own_part = cand >= part_start && cand < part_end;
                let is_reserved = reserved_slots.get(cand).copied().unwrap_or(true);
                if !in_own_part && !is_reserved {
                    break cand;
                }
            };
            (found, true)
        };
        if let Some(flag) = reserved_slots.get_mut(slot_idx) {
            *flag = true;
        }
        if is_borrowed {
            if occupied.get(slot_idx).copied().unwrap_or(false) {
                evictions_count = evictions_count.saturating_add(1);
            }
            borrowed_experts.push(exp);
        }
        tickets.push(Ticket::new(
            next_global_ticket_id(),
            idx,
            exp,
            SlotId::new(slot_idx),
        ));
    }

    Ok(WholeLayerStagePlan {
        hits_count,
        evictions_count,
        tickets,
        borrowed_experts,
        restore_window_slots,
    })
}

fn restore_whole_layer_residency(
    env: &GpuChunkExecEnv<'_>,
    state: &mut SessionState,
    idx: LayerIdx,
    borrowed_experts: &[ExpertId],
    restore_window_slots: Option<usize>,
) -> Result<()> {
    if let Some(coord) = state.coordinator.as_mut() {
        let res = coord.residency_mut();
        for &exp in borrowed_experts {
            let evicted = res.evict_expert(idx, exp);
            tracing::trace!(
                layer = idx.get(),
                expert = exp.get(),
                evicted,
                "released borrowed whole-layer prefill slot"
            );
        }
        if let Some(max_win) = restore_window_slots {
            res.set_layer_partitions(max_win).map_err(|e| {
                Error::Compute(format!(
                    "restore layer partitions after whole-layer prefill on layer {}: {e}",
                    idx.get()
                ))
            })?;
        }
        env.gpu.sync_residency_lut(coord.residency().device_lut())?;
        sync_state_residency_snapshot(&mut state.residency, coord.residency());
    }
    Ok(())
}

/// Execute coalesced whole-layer CSR batched MoE prefill on streamed layer `idx` (`L192.C`).
pub(super) fn execute_whole_layer_streamed_moe(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    state: &mut SessionState,
    scratch: &GpuPrefillScratch,
    idx: LayerIdx,
    moe: &MoeBlock,
    record_host_boundary_topk: bool,
) -> Result<()> {
    let layer_idx = idx.get();
    if record_host_boundary_topk {
        readback_boundary_token_router_topk(env, state, scratch, layer_idx, moe.top_k)?;
    }
    let pool = state
        .slot_pool
        .as_ref()
        .map(Arc::clone)
        .ok_or_else(|| Error::Compute(format!("missing slot_pool on layer {layer_idx}")))?;

    let (io_pool, stage_plan) = {
        let coord = state
            .coordinator
            .as_mut()
            .ok_or_else(|| Error::Compute(format!("missing coordinator on layer {layer_idx}")))?;
        coord
            .complete_layer_prefetches(idx)
            .map_err(|e| Error::Compute(format!("complete_layer_prefetches: {e}")))?;
        coord.settle_in_flight_tickets();
        coord.residency_mut().clear_pins();
        let io = coord
            .io_pool()
            .cloned()
            .ok_or_else(|| Error::Compute(format!("missing io_pool on layer {layer_idx}")))?;
        let plan = plan_whole_layer_staging(
            env.model,
            coord.residency(),
            pool.as_ref(),
            idx,
            moe.num_experts,
        )?;
        (io, plan)
    };

    let nocache_guard = (flm_common::memory_budget::OS_MEMORY_KILLER_PLATFORM
        && !stage_plan.borrowed_experts.is_empty())
    .then(flm_safetensors::BulkLoadPageCacheBypass::begin);
    let batch_cap = io_pool.queue_capacity().max(1);
    let mut total_bytes_loaded = 0_u64;
    for ticket_batch in stage_plan.tickets.chunks(batch_cap) {
        io_pool.submit_batch(ticket_batch).map_err(|e| {
            Error::Compute(format!("whole-layer submit_batch layer {layer_idx}: {e}"))
        })?;
        let (_, batch_bytes) = io_pool.wait_tickets(ticket_batch).map_err(|e| {
            Error::Compute(format!("whole-layer wait_tickets layer {layer_idx}: {e}"))
        })?;
        total_bytes_loaded = total_bytes_loaded.saturating_add(batch_bytes);
    }
    drop(nocache_guard);

    let upload_count = stage_plan.tickets.len() as u64;
    {
        let coord = state
            .coordinator
            .as_mut()
            .ok_or_else(|| Error::Compute(format!("missing coordinator on layer {layer_idx}")))?;
        let res = coord.residency_mut();
        for ticket in &stage_plan.tickets {
            res.mark_resident(ticket.layer, ticket.expert, ticket.slot);
        }
        let metrics = res.metrics_mut();
        metrics.cache_hits = metrics.cache_hits.saturating_add(stage_plan.hits_count);
        metrics.cache_misses = metrics.cache_misses.saturating_add(upload_count);
        metrics.sync_repairs = metrics.sync_repairs.saturating_add(upload_count);
        metrics.evictions = metrics.evictions.saturating_add(stage_plan.evictions_count);
        metrics.bytes_loaded = metrics.bytes_loaded.saturating_add(total_bytes_loaded);
        res.clear_layer_partitions();
        env.gpu.sync_residency_lut(coord.residency().device_lut())?;
        sync_state_residency_snapshot(&mut state.residency, coord.residency());
    }

    STREAMED_PREFILL_WHOLE_LAYER_LAYERS_TOTAL.fetch_add(1, Ordering::Relaxed);
    STREAMED_PREFILL_EXPERT_UPLOADS_TOTAL.fetch_add(upload_count, Ordering::Relaxed);

    let dispatch_res = execute_fully_resident_moe_tokens(cmd, env, state, scratch, idx, moe)
        .and_then(|()| submit_wait_reset(cmd, env.model));

    let restore_res = restore_whole_layer_residency(
        env,
        state,
        idx,
        &stage_plan.borrowed_experts,
        stage_plan.restore_window_slots,
    );
    dispatch_res?;
    restore_res
}

/// Record streamed `OnDemand` MoE layer waves and accumulate cold expert upload telemetry (`L192.C`).
pub(super) fn record_ondemand_upload_delta<F>(state: &mut SessionState, run: F) -> Result<()>
where
    F: FnOnce(&mut SessionState) -> Result<()>,
{
    let misses_before = state
        .coordinator
        .as_ref()
        .map_or(ZERO_COUNT, |c| c.residency().metrics().cache_misses);
    STREAMED_PREFILL_ONDEMAND_LAYERS_TOTAL.fetch_add(1, Ordering::Relaxed);
    run(state)?;
    let misses_after = state
        .coordinator
        .as_ref()
        .map_or(misses_before, |c| c.residency().metrics().cache_misses);
    STREAMED_PREFILL_EXPERT_UPLOADS_TOTAL.fetch_add(
        misses_after.saturating_sub(misses_before),
        Ordering::Relaxed,
    );
    Ok(())
}

/// Re-export [`execute_streaming_moe_waves`] signature verification helper for tests/telemetry.
#[inline]
pub(super) fn has_cold_partition_prefetch_budget(
    model: &Model,
    state: &SessionState,
    owner_layer: usize,
) -> bool {
    if !is_prefill_prerouter_enabled(state) {
        return false;
    }
    let next_layer_idx = owner_layer + 1;
    if !matches!(
        model.layers.get(next_layer_idx).map(|l| &l.mlp),
        Some(MlpModule::Moe(_))
    ) {
        return false;
    }
    let Some(coord) = state.coordinator.as_ref() else {
        return false;
    };
    if coord.prefetch_depth() == 0
        || (coord.mode() == StreamMode::Resident && coord.residency().is_fully_resident())
        || coord.residency().is_layer_fully_resident(next_layer_idx)
    {
        return false;
    }
    let unpinned = coord
        .residency()
        .num_slots()
        .saturating_sub(coord.residency().num_pinned());
    if unpinned == 0 {
        return false;
    }
    let partition_budget = coord
        .residency()
        .layer_partition(LayerIdx::new(next_layer_idx))
        .map_or(unpinned, |part| {
            part.len()
                .saturating_sub(coord.residency().layer_resident_count(next_layer_idx))
        });
    partition_budget > 0
}

/// Issue boundary-only cold-partition cross-layer prefetch from token `m_len - 1` (`L192.C`).
///
/// Only runs on the final prompt chunk when `layer l + 1` has genuinely empty cold partition slots
/// (never evicting warm preloaded slots and never reading back `0..m_len - 1`).
pub(super) fn issue_boundary_cold_partition_lookahead(
    model: &Model,
    state: &mut SessionState,
    scratch: &mut GpuPrefillScratch,
    owner_layer: usize,
    m_len: usize,
    hidden_dim: usize,
    device_boundary_recorded: bool,
) -> Result<usize> {
    if let Some(coord_mut) = state.coordinator_mut() {
        coord_mut
            .complete_layer_prefetches(LayerIdx::new(owner_layer))
            .map_err(|e| Error::Compute(format!("complete_layer_prefetches: {e}")))?;
    }
    if m_len == 0 || !has_cold_partition_prefetch_budget(model, state, owner_layer) {
        return Ok(0);
    }
    let next_layer_idx = owner_layer + 1;
    let Some(MlpModule::Moe(next_moe)) = model.layers.get(next_layer_idx).map(|l| &l.mlp) else {
        return Ok(0);
    };

    if device_boundary_recorded && let Some(coord) = state.coordinator.as_ref() {
        let unpinned = coord
            .residency()
            .num_slots()
            .saturating_sub(coord.residency().num_pinned());
        let partition_budget = coord
            .residency()
            .layer_partition(LayerIdx::new(next_layer_idx))
            .map_or(unpinned, |part| {
                part.len()
                    .saturating_sub(coord.residency().layer_resident_count(next_layer_idx))
            });
        let top_k = next_moe.top_k.max(1);
        let max_budget = (coord.prefetch_depth() * coord.routing_top_k())
            .min((unpinned >> 1).max(1))
            .min(partition_budget)
            .max(1);
        let top_k_prefetch = top_k
            .min(max_budget)
            .min(next_moe.num_experts)
            .clamp(1, flm_stream::MAX_STACK_LAYER_EXPERTS);
        let read_len = top_k.min(scratch.chunk_predictions_buf.len());
        let mut boundary_preds = vec![0_u32; read_len];
        scratch
            .chunk_predictions_buf
            .read_into(&mut boundary_preds)
            .map_err(|e| map_compute_error(model, &e))?;
        let union = crate::prerouter_device::DevicePrerouterStage::union_chunk_predictions(
            &boundary_preds,
            1,
            top_k,
            next_moe.num_experts,
            top_k_prefetch,
        );
        let union_ids: Vec<ExpertId> = union.iter().copied().map(ExpertId::new).collect();
        state
            .predicted_experts
            .insert(next_layer_idx, union.clone());
        if let Some(oracle) = &mut state.oracle {
            oracle.stage_prediction(next_layer_idx, Vec::new(), union);
        }
        if let Some(coord_mut) = state.coordinator_mut() {
            let scheduled = coord_mut
                .submit_speculative_bundles(&[(next_layer_idx, union_ids)])
                .map_err(|err| {
                    Error::Compute(format!(
                        "boundary device lookahead prefetch failed for layer {next_layer_idx}: {err}"
                    ))
                })?;
            record_gpu_prefill_trace_event(
                GpuPrefillTraceEvent::CrossLayerLookaheadTicketsSubmitted {
                    owner_layer,
                    target_layer: next_layer_idx,
                    tickets_submitted: scheduled,
                    used_device_prerouter: true,
                },
            );
            return Ok(scheduled);
        }
        return Ok(0);
    }

    let last_t = m_len - 1;
    let elem_off = last_t.saturating_mul(hidden_dim);
    if let Some(host_boundary) = scratch.host_h.get_mut(..hidden_dim)
        && elem_off.saturating_add(hidden_dim) <= scratch.m_in_batch_buf.len()
    {
        scratch
            .m_in_batch_buf
            .read_into_at(elem_off, host_boundary)
            .map_err(|e| map_compute_error(model, &e))?;
        let scheduled =
            state.schedule_prefill_cross_layer_lookahead(model, owner_layer, host_boundary)?;
        if let Some(preds) = state.predicted_experts.get(&next_layer_idx).cloned()
            && let Some(oracle) = &mut state.oracle
        {
            oracle.stage_prediction(next_layer_idx, Vec::new(), preds);
        }
        record_gpu_prefill_trace_event(GpuPrefillTraceEvent::CrossLayerLookaheadTicketsSubmitted {
            owner_layer,
            target_layer: next_layer_idx,
            tickets_submitted: scheduled,
            used_device_prerouter: false,
        });
        return Ok(scheduled);
    }
    Ok(0)
}

/// Rewrite GPU [`SlotPool`] entries displaced from `template` back to initial state (`L192.C`).
///
/// # Errors
/// Returns [`flm_common::Error::Compute`] if rewriting a displaced expert bundle into its slot fails.
pub(crate) fn restore_displaced_template_slots(
    model: &Model,
    pool: &dyn SlotPool,
    io_pool: Option<&flm_stream::IoPool>,
    template: &ResidencyManager,
    current: &ResidencyManager,
) -> Result<usize> {
    let mut displaced: Vec<(LayerIdx, ExpertId, SlotId)> = Vec::new();
    for (layer_idx, layer) in model.layers.iter().enumerate() {
        if !layer.is_active() {
            continue;
        }
        let MlpModule::Moe(moe) = &layer.mlp else {
            continue;
        };
        let lid = LayerIdx::new(layer_idx);
        for exp_idx in 0..moe.num_experts {
            let eid = ExpertId::new(exp_idx);
            let Some(template_slot) = template.get_resident_slot(lid, eid) else {
                continue;
            };
            if current.get_resident_slot(lid, eid) != Some(template_slot) {
                displaced.push((lid, eid, template_slot));
            }
        }
    }
    if displaced.is_empty() {
        return Ok(0);
    }
    if let Some(io) = io_pool {
        let batch_cap = io.queue_capacity().max(1);
        let tickets: Vec<Ticket> = displaced
            .iter()
            .map(|&(lid, eid, slot)| Ticket::new(next_global_ticket_id(), lid, eid, slot))
            .collect();
        for batch in tickets.chunks(batch_cap) {
            io.submit_batch(batch).map_err(|err| {
                Error::Compute(format!("submit_batch restoring template slots: {err}"))
            })?;
            let (_, bytes) = io.wait_tickets(batch).map_err(|err| {
                Error::Compute(format!("wait_tickets restoring template slots: {err}"))
            })?;
            tracing::trace!(
                restored_batch = batch.len(),
                bytes,
                "restored displaced template slot batch via IoPool"
            );
        }
        return Ok(displaced.len());
    }
    for &(lid, eid, slot) in &displaced {
        if let Some(layer) = model.layers.get(lid.get())
            && let MlpModule::Moe(moe) = &layer.mlp
            && let Some(expert) = moe.experts.iter().find(|e| e.expert_id == eid.get())
        {
            let written = expert.write_into_slot(pool, slot).map_err(|err| {
                Error::Compute(format!(
                    "restore template expert (layer={}, expert={}, slot={}): {err}",
                    lid.get(),
                    eid.get(),
                    slot.get()
                ))
            })?;
            tracing::trace!(written, "restored displaced template expert inline");
        }
    }
    Ok(displaced.len())
}
