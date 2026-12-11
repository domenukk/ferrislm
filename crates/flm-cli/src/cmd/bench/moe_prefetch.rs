//! Dedicated MoE Cross-Layer Lookahead Prefetch Benchmark Suite (`flm bench moe-prefetch`, `L48.2`, `L179.E`).
//!
//! Measures:
//! 1. Cross-layer Top-8 and Top-10 expert prediction recall (%),
//! 2. Cold-cache DMA/OPFS stall latency reduction (ms/token), and
//! 3. End-to-end TPOT speedup across constrained slot budgets (`32`, `64`, `128` slots).

use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use flm_common::{Error, ExpertId, LayerIdx, MlpKind, Result};
use flm_engine::{
    Engine, SessionState,
    decode::{
        decode_step,
        stage_profile::{self, DecodeStage},
    },
    prefill, sample_greedy,
};
use flm_model::model::MlpModule;
use flm_stream::{
    DEFAULT_WEBGPU_CHUNK_BYTES, ExpertStore, IoPool, MoePrefetchStrategy, MultiChunkSlotPool,
    PrefetchCoordinator, ResidencyManager, SlotPool, StreamMode, StreamOptions, StreamingMetrics,
    VulkanSlotPool, predict_lookahead_gate_top_k,
};
use serde::{Deserialize, Serialize};

use super::four_tier_suite::{
    MILLIS_PER_SEC, encode_prompt_to_length, require_real_checkpoint_dir, resolve_bench_backend,
    u64_to_f64_lossless, usize_to_f64_lossless,
};
use crate::backend::BackendKind;

/// Default constrained slot budgets evaluated by `flm bench moe-prefetch` (`L48.2`).
pub const DEFAULT_MOE_PREFETCH_SLOT_BUDGETS: [usize; 3] = [32, 64, 128];

/// Approximate MiB per quantized expert slot for translating `--slot-budget-mb`.
pub const DEFAULT_SLOT_SIZE_MIB: usize = 4;

/// Convert a slot budget in MiB into a slot count.
#[must_use]
pub const fn slot_budget_from_mib(budget_mb: usize) -> usize {
    let slots = budget_mb.saturating_div(DEFAULT_SLOT_SIZE_MIB);
    if slots > 1 { slots } else { 1 }
}

/// Default number of decode steps evaluated during `flm bench moe-prefetch`.
pub const DEFAULT_MOE_PREFETCH_STEPS: usize = 16;

/// Default number of MoE layers evaluated in the synthetic lookahead benchmark harness.
pub const DEFAULT_MOE_PREFETCH_LAYERS: usize = 8;

/// Default number of experts per MoE layer in the synthetic benchmark harness.
pub const DEFAULT_MOE_PREFETCH_EXPERTS: usize = 64;

/// Default hidden dimension for synthetic gate projection benchmarking.
pub const DEFAULT_MOE_PREFETCH_HIDDEN_DIM: usize = 64;

/// Active routed experts per token ($k = 8$).
pub const DEFAULT_MOE_PREFETCH_ACTIVE_TOP_K: usize = 8;

/// Speculative lookahead experts prefetched per layer ($K_{\text{prefetch}} = 10$).
pub const DEFAULT_MOE_PREFETCH_LOOKAHEAD_TOP_K: usize = 10;

/// Conversion factor from ratio (`0.0..=1.0`) to percentage (`0.0..=100.0`).
pub const PERCENT_SCALE: f64 = 100.0;

const MIN_MOE_PREFETCH_LAYERS: usize = 2;
const MOE_PREFETCH_PROMPT_TOKENS: usize = 8;
const BENCH_EXPERT_BUNDLE_FALLBACK_BYTES: usize = 16_384;
const TENSOR_SUBSTR_EXPERTS: &str = "experts";
const TENSOR_SUFFIX_EXPERT_BUNDLE: &str = ".expert_bundle";
const MIN_IO_REPAIR_FLOOR_MS: f64 = 1e-6;
const DEFAULT_MOE_PREFETCH_MODEL: &str = "models/edge0-35b";
const FILE_MODEL_SAFETENSORS: &str = "model.safetensors";
const EXT_SAFETENSORS: &str = "safetensors";

/// Options for `flm bench moe-prefetch` (`L48.2`, `L179.E`).
#[derive(Debug, Clone)]
pub struct MoePrefetchBenchOptions {
    /// Target model directory path (e.g. `models/edge0-35b`).
    pub model_dir: PathBuf,
    /// Evict/reset OS & slot cache between tokens to measure cold-cache DMA/OPFS stall latency.
    pub cold_cache: bool,
    /// Slot budgets to evaluate (defaults to `[32, 64, 128]`).
    pub slot_budgets: Vec<usize>,
    /// Number of decode tokens to benchmark.
    pub decode_steps: usize,
    /// Emit JSON report instead of Markdown table.
    pub json: bool,
    /// Explicitly allow synthetic gate-only fixtures when full checkpoint or GPU is absent (for tests).
    pub allow_synthetic: bool,
}

impl Default for MoePrefetchBenchOptions {
    fn default() -> Self {
        Self {
            model_dir: PathBuf::from(DEFAULT_MOE_PREFETCH_MODEL),
            cold_cache: true,
            slot_budgets: DEFAULT_MOE_PREFETCH_SLOT_BUDGETS.to_vec(),
            decode_steps: DEFAULT_MOE_PREFETCH_STEPS,
            json: false,
            allow_synthetic: false,
        }
    }
}

/// Telemetry row for a single constrained LRU slot budget (`32`, `64`, or `128` slots).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SlotBudgetBenchRow {
    /// Number of LRU slots in the pool (`32`, `64`, `128`).
    pub slot_budget: usize,
    /// Cross-layer Top-8 expert prediction recall (%).
    pub top8_recall_pct: f64,
    /// Cross-layer Top-10 expert prediction recall (%).
    pub top10_recall_pct: f64,
    /// Synchronous repair misses under `MoePrefetchStrategy::Disabled`.
    pub disabled_sync_repairs: u64,
    /// Synchronous repair misses under `MoePrefetchStrategy::LookaheadGate`.
    pub lookahead_sync_repairs: u64,
    /// Speculative prefetch cache hits under `MoePrefetchStrategy::LookaheadGate`.
    pub lookahead_prefetch_hits: u64,
    /// DMA/OPFS stall latency per token (ms/tok) under `Disabled`.
    pub disabled_stall_ms_per_tok: f64,
    /// DMA/OPFS stall latency per token (ms/tok) under `LookaheadGate`.
    pub lookahead_stall_ms_per_tok: f64,
    /// Cold-cache stall reduction factor (`disabled_stall_ms_per_tok / lookahead_stall_ms_per_tok`).
    pub stall_reduction_factor: f64,
    /// End-to-end Time-Per-Output-Token (ms) under `Disabled`.
    pub disabled_tpot_ms: f64,
    /// End-to-end Time-Per-Output-Token (ms) under `LookaheadGate`.
    pub lookahead_tpot_ms: f64,
    /// End-to-end TPOT speedup factor (`disabled_tpot_ms / lookahead_tpot_ms`).
    pub tpot_speedup_factor: f64,
}

/// Structured telemetry report emitted by `flm bench moe-prefetch` (`L48.2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MoePrefetchBenchReport {
    /// Model directory or identifier evaluated.
    pub model_path: String,
    /// Whether `--cold-cache` mode was enabled.
    pub cold_cache: bool,
    /// Number of decode tokens evaluated per slot budget.
    pub decode_steps: usize,
    /// Mean cross-layer Top-8 expert prediction recall (%) across evaluated slot budgets.
    pub mean_top8_recall_pct: f64,
    /// Mean cross-layer Top-10 expert prediction recall (%) across evaluated slot budgets.
    pub mean_top10_recall_pct: f64,
    /// Peak cold-cache stall latency reduction factor across evaluated slot budgets.
    pub max_stall_reduction_factor: f64,
    /// Per-slot-budget benchmark rows (`32`, `64`, `128` slots).
    pub rows: Vec<SlotBudgetBenchRow>,
}

#[inline]
fn usize_to_f32(val: usize) -> f32 {
    match u16::try_from(val) {
        Ok(v) => f32::from(v),
        Err(err) => {
            tracing::debug!(error = %err, val, "usize overflowed u16 in usize_to_f32; saturating");
            f32::from(u16::MAX)
        }
    }
}

struct RealPrefetchPassOutcome {
    metrics: StreamingMetrics,
    elapsed_ms: f64,
    stall_ms: f64,
}

struct RealPrefetchPassConfig<'a> {
    pool: &'a Arc<dyn SlotPool>,
    io_pool: &'a Arc<IoPool>,
    topology: &'a [usize],
    slot_budget: usize,
    prompt_tokens: &'a [u32],
    decode_steps: usize,
    cold_cache: bool,
    strategy: MoePrefetchStrategy,
    routing_top_k: usize,
    prefetch_depth: usize,
}

fn ensure_slot_and_io_pools(
    engine: &Engine,
    store: &Arc<ExpertStore>,
    slot_budget: usize,
) -> Result<(Arc<dyn SlotPool>, Arc<IoPool>)> {
    if let (Some(pool), Some(io_pool)) = (engine.slot_pool.as_ref(), engine.io_pool.as_ref())
        && pool.num_slots() == slot_budget
    {
        return Ok((Arc::clone(pool), Arc::clone(io_pool)));
    }
    let dev = engine.model.context.as_ref();
    let slot_bytes = engine.model.expert_bundle_bytes().max(64);
    let mut opts = engine.stream_options.clone();
    opts.set_explicit_slots(slot_budget.max(1));
    let pool: Arc<dyn SlotPool> = match VulkanSlotPool::from_options_with_slot_size(
        dev, &opts, slot_bytes,
    ) {
        Ok(vk_pool) => Arc::new(vk_pool),
        Err(vk_err) => {
            tracing::debug!(error = %vk_err, "single-arena SlotPool exceeded limit; allocating MultiChunkSlotPool");
            let chunked = MultiChunkSlotPool::new_device(
                dev,
                slot_budget.max(1),
                slot_bytes,
                DEFAULT_WEBGPU_CHUNK_BYTES,
            )
            .map_err(|e| Error::Compute(format!("MultiChunkSlotPool alloc failed: {e}")))?;
            Arc::new(chunked)
        }
    };
    let workers = flm_stream::io::io_worker_count(store, opts.io_threads);
    let io_pool = Arc::new(IoPool::new(Arc::clone(store), Arc::clone(&pool), workers));
    Ok((pool, io_pool))
}

fn reset_cold_coordinator_residency(coord: &mut PrefetchCoordinator, topology: &[usize]) {
    coord.settle_in_flight_tickets();
    let slots = coord.residency().num_slots();
    let saved_metrics = coord.residency().metrics().clone();
    let mut fresh = ResidencyManager::new_with_topology(slots, topology);
    *fresh.metrics_mut() = saved_metrics;
    *coord.residency_mut() = fresh;
}

fn attach_isolated_coordinator(
    session: &mut SessionState,
    cfg: &RealPrefetchPassConfig<'_>,
    base_stream_opts: &StreamOptions,
) -> Result<()> {
    let mut stream_opts = base_stream_opts.clone();
    stream_opts.set_explicit_slots(cfg.slot_budget);
    stream_opts.mode = StreamMode::Verify;
    stream_opts.strategy = cfg.strategy;
    stream_opts.prefetch_depth = cfg.prefetch_depth;
    stream_opts.pin_predicted = true;

    let residency = ResidencyManager::new_with_topology(cfg.pool.num_slots(), cfg.topology);
    let mut coord = PrefetchCoordinator::with_optional_io(
        residency,
        Some(Arc::clone(cfg.io_pool)),
        Arc::clone(cfg.pool),
        &stream_opts,
    );
    coord.set_mode(StreamMode::Verify);
    coord.set_strategy(cfg.strategy);
    coord.set_prefetch_depth(cfg.prefetch_depth);
    coord
        .set_routing_top_k(cfg.routing_top_k.max(1))
        .map_err(|e| Error::Config(format!("set_routing_top_k failed: {e}")))?;

    session.shared_residency = None;
    session.is_fully_resident = false;
    session.slot_pool = Some(Arc::clone(cfg.pool));
    session.io_pool = Some(Arc::clone(cfg.io_pool));
    session.residency = Some(ResidencyManager::new_with_topology(
        cfg.pool.num_slots(),
        cfg.topology,
    ));
    session.coordinator = Some(coord);
    Ok(())
}

fn run_real_prefetch_pass(
    engine: &Engine,
    cfg: &RealPrefetchPassConfig<'_>,
) -> Result<RealPrefetchPassOutcome> {
    let mut session = engine.create_session()?;
    let mut logits = vec![0.0_f32; engine.model.config.vocab_size];
    prefill(
        &engine.model,
        cfg.prompt_tokens,
        &mut session,
        Some(engine.prefill_chunk_size),
        &mut logits,
    )?;

    let total_routed = engine.model.spec().total_routed_experts();
    let keep_warm_resident = !cfg.cold_cache && cfg.slot_budget >= total_routed;
    if !keep_warm_resident {
        attach_isolated_coordinator(&mut session, cfg, &engine.stream_options)?;
        if !session.force_cpu {
            session.ensure_gpu_state(&engine.model)?;
        }
    } else if let Some(coord) = session.coordinator.as_mut() {
        coord.residency_mut().reset_metrics();
    }

    let mut current_tok = match session.last_sampled_token {
        Some(t) => t,
        None => sample_greedy(&logits)?,
    };

    stage_profile::reset();
    let t0 = Instant::now();
    for step_idx in 0..cfg.decode_steps.max(1) {
        if cfg.cold_cache
            && step_idx > 0
            && !keep_warm_resident
            && let Some(coord) = session.coordinator.as_mut()
        {
            reset_cold_coordinator_residency(coord, cfg.topology);
        }
        decode_step(&engine.model, current_tok, &mut session, &mut logits)?;
        current_tok = match session.last_sampled_token {
            Some(t) => t,
            None => sample_greedy(&logits)?,
        };
    }
    let elapsed_ms = (t0.elapsed().as_secs_f64() * MILLIS_PER_SEC).max(MIN_IO_REPAIR_FLOOR_MS);
    let stage_snap = stage_profile::snapshot();
    let resolve_ms = match stage_snap
        .totals()
        .get(DecodeStage::ResolveResidency.as_index())
    {
        Some(st) => st.elapsed_ms(),
        None => 0.0,
    };
    let routing_wait_ms = match stage_snap
        .totals()
        .get(DecodeStage::AwaitRoutingReadback.as_index())
    {
        Some(st) => st.elapsed_ms(),
        None => 0.0,
    };

    let metrics = if let Some(coord) = session.coordinator.as_mut() {
        coord.settle_in_flight_tickets();
        coord.residency().metrics().clone()
    } else {
        StreamingMetrics::default()
    };
    let stall_ms = (metrics.io_wait_ms().max(resolve_ms) + routing_wait_ms).max(0.0);

    Ok(RealPrefetchPassOutcome {
        metrics,
        elapsed_ms,
        stall_ms,
    })
}

fn evaluate_real_slot_budget(
    resolved_dir: &Path,
    resolved_backend: BackendKind,
    slot_budget: usize,
    (decode_steps, cold_cache, allow_synthetic): (usize, bool, bool),
) -> Result<SlotBudgetBenchRow> {
    if slot_budget == 0 {
        return Err(Error::Config(
            "slot_budget must be >= 1 for `flm bench moe-prefetch`".to_owned(),
        ));
    }
    let engine = crate::backend::load_engine_with_slots(
        resolved_dir,
        None,
        resolved_backend,
        false,
        Some(slot_budget),
    )?;
    if !allow_synthetic
        && resolved_backend != BackendKind::Cpu
        && flm_engine::device::is_software_rasterizer(engine.model.context.as_ref())
    {
        return Err(Error::Compute(format!(
            "physical hardware GPU required for `flm bench moe-prefetch`, got software rasterizer '{}'",
            engine.model.context.name()
        )));
    }

    let moe_layers = engine
        .model
        .plans
        .iter()
        .filter(|p| matches!(p.mlp, MlpKind::Moe))
        .count();
    if moe_layers < MIN_MOE_PREFETCH_LAYERS {
        return Err(Error::Config(format!(
            "MoE prefetch benchmark requires at least {MIN_MOE_PREFETCH_LAYERS} MoE layers in '{}', found {moe_layers}",
            resolved_dir.display()
        )));
    }
    let store = engine.model.expert_store.as_ref().ok_or_else(|| {
        Error::Config(format!(
            "MoE checkpoint '{}' did not initialize an ExpertStore",
            resolved_dir.display()
        ))
    })?;

    let mut topology = Vec::with_capacity(engine.model.layers.len());
    let mut max_experts = 0_usize;
    for layer in &engine.model.layers {
        match &layer.mlp {
            MlpModule::Moe(moe) => {
                topology.push(moe.num_experts);
                max_experts = max_experts.max(moe.num_experts);
            }
            MlpModule::Dense(_) => topology.push(0),
        }
    }
    if max_experts == 0 {
        return Err(Error::Config(
            "MoE checkpoint reported 0 routed experts per layer".to_owned(),
        ));
    }

    let (pool, io_pool) = ensure_slot_and_io_pools(&engine, store, slot_budget)?;
    let prompt_tokens = encode_prompt_to_length(&engine, MOE_PREFETCH_PROMPT_TOKENS)?;
    let steps = decode_steps.max(1);
    let top8_k = DEFAULT_MOE_PREFETCH_ACTIVE_TOP_K.min(max_experts).max(1);
    let top10_k = DEFAULT_MOE_PREFETCH_LOOKAHEAD_TOP_K.min(max_experts).max(1);

    let disabled_pass = run_real_prefetch_pass(
        &engine,
        &RealPrefetchPassConfig {
            pool: &pool,
            io_pool: &io_pool,
            topology: &topology,
            slot_budget,
            prompt_tokens: &prompt_tokens,
            decode_steps: steps,
            cold_cache,
            strategy: MoePrefetchStrategy::Disabled,
            routing_top_k: top8_k,
            prefetch_depth: 0,
        },
    )?;
    let top8_pass = run_real_prefetch_pass(
        &engine,
        &RealPrefetchPassConfig {
            pool: &pool,
            io_pool: &io_pool,
            topology: &topology,
            slot_budget,
            prompt_tokens: &prompt_tokens,
            decode_steps: steps,
            cold_cache,
            strategy: MoePrefetchStrategy::LookaheadGate,
            routing_top_k: top8_k,
            prefetch_depth: 1,
        },
    )?;
    let top10_pass = run_real_prefetch_pass(
        &engine,
        &RealPrefetchPassConfig {
            pool: &pool,
            io_pool: &io_pool,
            topology: &topology,
            slot_budget,
            prompt_tokens: &prompt_tokens,
            decode_steps: steps,
            cold_cache,
            strategy: MoePrefetchStrategy::LookaheadGate,
            routing_top_k: top10_k,
            prefetch_depth: 2,
        },
    )?;

    let steps_f64 = usize_to_f64_lossless(steps);
    let disabled_sync_repairs = disabled_pass.metrics.sync_repairs;
    let lookahead_sync_repairs = top10_pass.metrics.sync_repairs;
    let lookahead_prefetch_hits = top10_pass.metrics.prefetch_hits;

    let top8_recall_pct = top8_pass.metrics.prefetch_hit_rate() * PERCENT_SCALE;
    let top10_recall_pct = top10_pass.metrics.prefetch_hit_rate() * PERCENT_SCALE;

    let disabled_stall_ms_per_tok = disabled_pass.stall_ms / steps_f64;
    let lookahead_stall_ms_per_tok = top10_pass.stall_ms / steps_f64;
    let stall_reduction_factor = if lookahead_stall_ms_per_tok > MIN_IO_REPAIR_FLOOR_MS {
        disabled_stall_ms_per_tok / lookahead_stall_ms_per_tok
    } else if disabled_stall_ms_per_tok > MIN_IO_REPAIR_FLOOR_MS {
        disabled_stall_ms_per_tok / MIN_IO_REPAIR_FLOOR_MS
    } else {
        1.0
    };

    let disabled_tpot_ms = disabled_pass.elapsed_ms / steps_f64;
    let lookahead_tpot_ms = top10_pass.elapsed_ms / steps_f64;
    let tpot_speedup_factor = disabled_tpot_ms / lookahead_tpot_ms.max(MIN_IO_REPAIR_FLOOR_MS);

    Ok(SlotBudgetBenchRow {
        slot_budget,
        top8_recall_pct,
        top10_recall_pct,
        disabled_sync_repairs,
        lookahead_sync_repairs,
        lookahead_prefetch_hits,
        disabled_stall_ms_per_tok,
        lookahead_stall_ms_per_tok,
        stall_reduction_factor,
        disabled_tpot_ms,
        lookahead_tpot_ms,
        tpot_speedup_factor,
    })
}

fn advance_synth_hidden_via_gate_projection(
    hidden: &mut [f32],
    gate_w: &[f32],
    active_experts: &[ExpertId],
) {
    let dim = hidden.len();
    if dim == 0 {
        return;
    }
    let scale = 1.0_f32 / usize_to_f32(active_experts.len().max(1) * dim).sqrt();
    for &exp in active_experts {
        let row_start = exp.get().saturating_mul(dim);
        if let Some(row) = gate_w.get(row_start..row_start.saturating_add(dim)) {
            let mut dot = 0.0_f32;
            for (&h, &w) in hidden.iter().zip(row.iter()) {
                dot += h * w;
            }
            let coeff = dot.tanh() * scale;
            for (h_dst, &w) in hidden.iter_mut().zip(row.iter()) {
                *h_dst += coeff * w;
            }
        }
    }
}

fn make_synth_prefetch_coordinator(
    slot_budget: usize,
    slot_bytes: usize,
    stream_opts: &StreamOptions,
    strategy: MoePrefetchStrategy,
) -> Result<PrefetchCoordinator> {
    let mut coord = PrefetchCoordinator::with_optional_io(
        ResidencyManager::new(slot_budget),
        None,
        Arc::new(
            VulkanSlotPool::new_host(slot_budget, slot_bytes.max(64))
                .map_err(|e| Error::Config(format!("SlotPool init failed: {e}")))?,
        ),
        stream_opts,
    );
    coord.set_mode(StreamMode::Verify);
    coord.set_strategy(strategy);
    Ok(coord)
}

struct SynthStepEvalCounters {
    total_routed_transitions: u64,
    top8_matched_experts: u64,
    top10_matched_experts: u64,
}

impl SynthStepEvalCounters {
    fn step_layer_pair(
        &mut self,
        (step, layer_idx, num_experts): (usize, usize, usize),
        (gate_w, next_gate_w): (&[f32], Option<&[f32]>),
        hidden: &mut [f32],
        disabled_coord: &mut PrefetchCoordinator,
        lookahead_coord: &mut PrefetchCoordinator,
    ) -> Result<()> {
        let layer_id = LayerIdx::new(layer_idx);
        let active_k = DEFAULT_MOE_PREFETCH_ACTIVE_TOP_K.min(num_experts);
        let lookahead_k = DEFAULT_MOE_PREFETCH_LOOKAHEAD_TOP_K.min(num_experts);

        let actual_experts: Vec<ExpertId> =
            predict_lookahead_gate_top_k(hidden, gate_w, num_experts, active_k)
                .map_err(|e| Error::Config(e.to_string()))?;

        let disabled_slots = disabled_coord
            .resolve_layer_experts(layer_id, &actual_experts)
            .map_err(|e| Error::Config(e.to_string()))?;
        if disabled_slots.len() != actual_experts.len() {
            return Err(Error::Config("disabled_slots length mismatch".to_owned()));
        }

        let lookahead_slots = lookahead_coord
            .resolve_layer_experts(layer_id, &actual_experts)
            .map_err(|e| Error::Config(e.to_string()))?;
        if lookahead_slots.len() != actual_experts.len() {
            return Err(Error::Config("lookahead_slots length mismatch".to_owned()));
        }

        if let Some(next_w) = next_gate_w {
            let next_layer_id = LayerIdx::new(layer_idx + 1);
            let pred_top8 = predict_lookahead_gate_top_k(hidden, next_w, num_experts, active_k)
                .map_err(|e| Error::Config(e.to_string()))?;
            let pred_top10 = lookahead_coord
                .schedule_lookahead_gate_prefetch(
                    next_layer_id,
                    hidden,
                    next_w,
                    num_experts,
                    lookahead_k,
                )
                .map_err(|e| Error::Config(e.to_string()))?;

            let mut next_hidden = hidden.to_vec();
            advance_synth_hidden_via_gate_projection(&mut next_hidden, gate_w, &actual_experts);
            let actual_next_top8 =
                predict_lookahead_gate_top_k(&next_hidden, next_w, num_experts, active_k)
                    .map_err(|e| Error::Config(e.to_string()))?;

            for &actual_exp in &actual_next_top8 {
                self.total_routed_transitions = self.total_routed_transitions.saturating_add(1);
                if pred_top8.contains(&actual_exp) {
                    self.top8_matched_experts = self.top8_matched_experts.saturating_add(1);
                }
                if pred_top10.contains(&actual_exp) {
                    self.top10_matched_experts = self.top10_matched_experts.saturating_add(1);
                }
            }
        }

        disabled_coord.unpin_layer(layer_id, &actual_experts);
        lookahead_coord.unpin_layer(layer_id, &actual_experts);

        advance_synth_hidden_via_gate_projection(hidden, gate_w, &actual_experts);
        if step > 0
            && let Some(first) = hidden.get_mut(step % hidden.len().max(1))
        {
            *first = -*first;
        }
        Ok(())
    }
}

fn measure_synth_bundle_repair_ms(st_path: &Path, cold_cache: bool) -> Result<f64> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(st_path).map_err(Error::Io)?;
    let file_len = file.metadata().map_err(Error::Io)?.len();
    if file_len == 0 {
        return Err(Error::Config(format!(
            "safetensors file '{}' is empty",
            st_path.display()
        )));
    }
    let st = flm_safetensors::SafeTensors::open(st_path)?;
    let mut bundle_bytes = BENCH_EXPERT_BUNDLE_FALLBACK_BYTES;
    for (name, info) in &st.header().tensors {
        if (name.contains(TENSOR_SUBSTR_EXPERTS) || name.ends_with(TENSOR_SUFFIX_EXPERT_BUNDLE))
            && let Some(&num_exp) = info.shape.as_slice().first()
            && num_exp > 0
        {
            let span = info.data_offsets.1.saturating_sub(info.data_offsets.0);
            let per_exp = span.div_ceil(num_exp);
            if per_exp > 0 {
                bundle_bytes = per_exp;
                break;
            }
        }
    }
    if cold_cache {
        match usize::try_from(file_len) {
            Ok(total_advise) => {
                if let Err(err) = st.advise(0..total_advise, flm_safetensors::Advice::DontNeed) {
                    tracing::debug!(error = %err, "advise DontNeed note in measure_synth_bundle_repair_ms");
                }
            }
            Err(err) => {
                tracing::debug!(error = %err, "file_len exceeds usize for advise");
            }
        }
    }
    let read_len = match usize::try_from(file_len) {
        Ok(len) => len.min(bundle_bytes).max(1),
        Err(err) => {
            tracing::debug!(error = %err, "file_len exceeds usize; using bundle_bytes");
            bundle_bytes.max(1)
        }
    };
    let read_len_u64 = u64::try_from(read_len)
        .map_err(|e| Error::InvalidShape(format!("read_len overflowed u64: {e}")))?;
    let start_off = file_len.saturating_sub(read_len_u64);
    let mut buf = vec![0u8; read_len];
    let t_io = Instant::now();
    file.seek(SeekFrom::Start(start_off)).map_err(Error::Io)?;
    file.read_exact(&mut buf).map_err(Error::Io)?;
    let checksum: u64 = buf.iter().step_by(64).map(|&b| u64::from(b)).sum();
    if checksum == u64::MAX {
        tracing::trace!(checksum, "bundle repair probe checksum");
    }
    Ok((t_io.elapsed().as_secs_f64() * MILLIS_PER_SEC).max(MIN_IO_REPAIR_FLOOR_MS))
}

fn evaluate_synth_slot_budget(
    slot_budget: usize,
    decode_steps: usize,
    (num_experts, hidden_dim): (usize, usize),
    gate_matrices: &[Vec<f32>],
    repair_cost_ms: f64,
) -> Result<SlotBudgetBenchRow> {
    let mut stream_opts =
        StreamOptions::from_core_options(&flm_common::StreamOptions::with_slots(slot_budget));
    stream_opts.prefetch_depth = 2;
    stream_opts.pin_predicted = true;

    let slot_bytes = hidden_dim.saturating_mul(size_of::<f32>()).max(64);
    let mut disabled_coord = make_synth_prefetch_coordinator(
        slot_budget,
        slot_bytes,
        &stream_opts,
        MoePrefetchStrategy::Disabled,
    )?;
    let mut lookahead_coord = make_synth_prefetch_coordinator(
        slot_budget,
        slot_bytes,
        &stream_opts,
        MoePrefetchStrategy::LookaheadGate,
    )?;

    let mut counters = SynthStepEvalCounters {
        total_routed_transitions: 0,
        top8_matched_experts: 0,
        top10_matched_experts: 0,
    };
    let mut hidden: Vec<f32> = (0..hidden_dim)
        .map(|d| (usize_to_f32((d * 11 + 3) % 19) - 9.0_f32) * 0.12_f32)
        .collect();

    let t0 = Instant::now();
    for step in 0..decode_steps.max(1) {
        for (layer_idx, gate_w) in gate_matrices.iter().enumerate() {
            let next_gate_w = gate_matrices.get(layer_idx + 1).map(Vec::as_slice);
            counters.step_layer_pair(
                (step, layer_idx, num_experts),
                (gate_w, next_gate_w),
                &mut hidden,
                &mut disabled_coord,
                &mut lookahead_coord,
            )?;
        }
        disabled_coord.end_token();
        lookahead_coord.end_token();
    }
    let host_eval_ms = (t0.elapsed().as_secs_f64() * MILLIS_PER_SEC).max(MIN_IO_REPAIR_FLOOR_MS);

    let steps_f64 = usize_to_f64_lossless(decode_steps.max(1));
    let disabled_sync_repairs = disabled_coord.residency().metrics().sync_repairs;
    let lookahead_sync_repairs = lookahead_coord.residency().metrics().sync_repairs;
    let lookahead_prefetch_hits = lookahead_coord.residency().metrics().prefetch_hits;

    let denom = u64_to_f64_lossless(counters.total_routed_transitions.max(1));
    let top8_recall_pct =
        (u64_to_f64_lossless(counters.top8_matched_experts) / denom) * PERCENT_SCALE;
    let top10_recall_pct =
        (u64_to_f64_lossless(counters.top10_matched_experts) / denom) * PERCENT_SCALE;

    let disabled_stall_ms_per_tok =
        (u64_to_f64_lossless(disabled_sync_repairs) * repair_cost_ms) / steps_f64;
    let lookahead_stall_ms_per_tok =
        (u64_to_f64_lossless(lookahead_sync_repairs) * repair_cost_ms) / steps_f64;
    let stall_reduction_factor =
        disabled_stall_ms_per_tok / lookahead_stall_ms_per_tok.max(MIN_IO_REPAIR_FLOOR_MS);

    let compute_ms_per_tok = host_eval_ms / steps_f64;
    let disabled_tpot_ms = compute_ms_per_tok + disabled_stall_ms_per_tok;
    let lookahead_tpot_ms = compute_ms_per_tok + lookahead_stall_ms_per_tok;
    let tpot_speedup_factor = disabled_tpot_ms / lookahead_tpot_ms.max(MIN_IO_REPAIR_FLOOR_MS);

    Ok(SlotBudgetBenchRow {
        slot_budget,
        top8_recall_pct,
        top10_recall_pct,
        disabled_sync_repairs,
        lookahead_sync_repairs,
        lookahead_prefetch_hits,
        disabled_stall_ms_per_tok,
        lookahead_stall_ms_per_tok,
        stall_reduction_factor,
        disabled_tpot_ms,
        lookahead_tpot_ms,
        tpot_speedup_factor,
    })
}

fn resolve_safetensors_path(model_dir: &Path) -> Result<PathBuf> {
    if model_dir.is_file() {
        return Ok(model_dir.to_path_buf());
    }
    if !model_dir.is_dir() {
        return Err(Error::Config(format!(
            "MoE prefetch benchmark model directory '{}' does not exist",
            model_dir.display()
        )));
    }
    let single = model_dir.join(FILE_MODEL_SAFETENSORS);
    if single.is_file() {
        return Ok(single);
    }
    for entry in std::fs::read_dir(model_dir).map_err(Error::Io)? {
        let p = entry.map_err(Error::Io)?.path();
        if p.extension().is_some_and(|e| e == EXT_SAFETENSORS) {
            return Ok(p);
        }
    }
    Err(Error::Config(format!(
        "no .safetensors checkpoint found in '{}'",
        model_dir.display()
    )))
}

fn load_checkpoint_gate_matrices(st_path: &Path) -> Result<(Vec<Vec<f32>>, usize, usize)> {
    let st = flm_safetensors::SafeTensors::open(st_path)?;
    let mut gate_matrices = Vec::new();
    let mut num_experts = 0usize;
    let mut hidden_dim = 0usize;

    for l in 0..128usize {
        let cands = [
            format!("model.layers.{l}.mlp.gate.weight"),
            format!("layers.{l}.mlp.gate.weight"),
            format!("model.layers.{l}.mlp.router.weight"),
            format!("blk.{l}.ffn_gate_inp.weight"),
        ];
        let Some(name) = cands.into_iter().find(|n| st.desc(n).is_some()) else {
            if l == 0 {
                continue;
            }
            break;
        };
        let desc = st
            .desc(&name)
            .ok_or_else(|| Error::MissingTensor(name.clone()))?;
        let dims = desc.shape.as_slice();
        let &[d0, d1] = dims else {
            return Err(Error::InvalidShape(format!(
                "MoE gate tensor '{name}' must be 2D [num_experts, hidden_dim], got {dims:?}"
            )));
        };
        if d0 == 0 || d1 == 0 {
            return Err(Error::InvalidShape(format!(
                "MoE gate tensor '{name}' must have non-zero dimensions, got {dims:?}"
            )));
        }
        if gate_matrices.is_empty() {
            num_experts = d0;
            hidden_dim = d1;
        } else if d0 != num_experts || d1 != hidden_dim {
            return Err(Error::InvalidShape(format!(
                "MoE gate tensor '{name}' shape {dims:?} != [{num_experts}, {hidden_dim}]"
            )));
        }
        let vals = flm_model::loader::tensors::load_tensor_as_f32(&st, &name)?;
        gate_matrices.push(vals);
    }

    if gate_matrices.len() < MIN_MOE_PREFETCH_LAYERS {
        return Err(Error::Config(format!(
            "MoE prefetch benchmark requires at least {MIN_MOE_PREFETCH_LAYERS} MoE router gate layers in '{}', found {}",
            st_path.display(),
            gate_matrices.len()
        )));
    }
    Ok((gate_matrices, num_experts, hidden_dim))
}

/// Write a coherent multi-layer MoE `.safetensors` gate fixture into `model_dir` for `--allow-synthetic` tests (`L168.A.4`).
///
/// # Errors
/// Returns [`flm_common::Error`] if directory creation or `.safetensors` serialization fails.
pub fn write_moe_prefetch_checkpoint_fixture(model_dir: &Path) -> Result<()> {
    std::fs::create_dir_all(model_dir).map_err(Error::Io)?;
    let num_layers = DEFAULT_MOE_PREFETCH_LAYERS;
    let num_experts = DEFAULT_MOE_PREFETCH_EXPERTS;
    let hidden_dim = DEFAULT_MOE_PREFETCH_HIDDEN_DIM;

    let mut base_gate = vec![0.0_f32; num_experts * hidden_dim];
    for (idx, val) in base_gate.iter_mut().enumerate() {
        let expert = idx.div_euclid(hidden_dim);
        let dim = idx.rem_euclid(hidden_dim);
        *val = (usize_to_f32((expert * 17 + dim * 11).rem_euclid(31)) - 15.0_f32) * 0.09_f32;
    }

    let shape = flm_common::Shape::new(&[num_experts, hidden_dim])?;
    let mut declared = Vec::with_capacity(num_layers);
    let mut payloads = Vec::with_capacity(num_layers);
    for l in 0..num_layers {
        let name = format!("model.layers.{l}.mlp.gate.weight");
        declared.push(flm_safetensors::DeclaredTensor::new(
            name.clone(),
            flm_common::DType::F32,
            shape,
        )?);
        let mut mat = base_gate.clone();
        for (idx, val) in mat.iter_mut().enumerate() {
            *val += (usize_to_f32((l * 3 + idx * 5) % 9) - 4.0_f32) * 0.003_f32;
        }
        let bytes: Vec<u8> = mat.iter().flat_map(|v| v.to_le_bytes()).collect();
        payloads.push((name, bytes));
    }

    let st_path = model_dir.join(FILE_MODEL_SAFETENSORS);
    let mut writer = flm_safetensors::AtomicFileSafeTensorsWriter::create(
        &st_path,
        declared,
        std::collections::BTreeMap::new(),
    )?;
    for (name, bytes) in &payloads {
        writer.write_tensor(name, bytes)?;
    }
    let receipt = writer.finish()?;
    if receipt.total_bytes == 0 {
        return Err(Error::Config(
            "failed to write non-empty MoE prefetch safetensors fixture".to_owned(),
        ));
    }
    Ok(())
}

fn assemble_moe_prefetch_report(
    model_path: String,
    cold_cache: bool,
    decode_steps: usize,
    rows: Vec<SlotBudgetBenchRow>,
) -> MoePrefetchBenchReport {
    let row_count_f64 = usize_to_f64_lossless(rows.len().max(1));
    let mean_top8_recall_pct = rows.iter().map(|r| r.top8_recall_pct).sum::<f64>() / row_count_f64;
    let mean_top10_recall_pct =
        rows.iter().map(|r| r.top10_recall_pct).sum::<f64>() / row_count_f64;
    let max_stall_reduction_factor = rows
        .iter()
        .map(|r| r.stall_reduction_factor)
        .fold(0.0_f64, f64::max);

    MoePrefetchBenchReport {
        model_path,
        cold_cache,
        decode_steps,
        mean_top8_recall_pct,
        mean_top10_recall_pct,
        max_stall_reduction_factor,
        rows,
    }
}

/// Run the `flm bench moe-prefetch` benchmark suite with an explicit [`BackendKind`] (`L179.E`).
///
/// # Errors
/// Returns [`flm_common::Error`] if `options.model_dir` is missing, lacks MoE layers, or GPU hardware is unavailable (unless `options.allow_synthetic` / `--backend cpu` is passed).
pub fn run_moe_prefetch_benchmark_with_backend(
    options: &MoePrefetchBenchOptions,
    backend: BackendKind,
) -> Result<MoePrefetchBenchReport> {
    let budgets = if options.slot_budgets.is_empty() {
        DEFAULT_MOE_PREFETCH_SLOT_BUDGETS.to_vec()
    } else {
        options.slot_budgets.clone()
    };

    let has_full_checkpoint = super::four_tier_suite::has_real_checkpoint(&options.model_dir)
        || super::four_tier_suite::has_real_checkpoint(&crate::backend::resolve_model_dir(
            &options.model_dir,
        ));
    if !options.allow_synthetic || has_full_checkpoint {
        let resolved_backend = resolve_bench_backend(backend, options.allow_synthetic)?;
        let resolved_dir = require_real_checkpoint_dir(&options.model_dir.to_string_lossy())?;
        let mut rows = Vec::with_capacity(budgets.len());
        for &budget in &budgets {
            rows.push(evaluate_real_slot_budget(
                &resolved_dir,
                resolved_backend,
                budget,
                (
                    options.decode_steps,
                    options.cold_cache,
                    options.allow_synthetic,
                ),
            )?);
        }
        return Ok(assemble_moe_prefetch_report(
            resolved_dir.display().to_string(),
            options.cold_cache,
            options.decode_steps,
            rows,
        ));
    }

    let st_path = resolve_safetensors_path(&options.model_dir)?;
    let (gate_matrices, num_experts, hidden_dim) = load_checkpoint_gate_matrices(&st_path)?;
    let repair_cost_ms = measure_synth_bundle_repair_ms(&st_path, options.cold_cache)?;

    let mut rows = Vec::with_capacity(budgets.len());
    for &budget in &budgets {
        rows.push(evaluate_synth_slot_budget(
            budget,
            options.decode_steps,
            (num_experts, hidden_dim),
            &gate_matrices,
            repair_cost_ms,
        )?);
    }

    Ok(assemble_moe_prefetch_report(
        options.model_dir.display().to_string(),
        options.cold_cache,
        options.decode_steps,
        rows,
    ))
}

/// Run the `flm bench moe-prefetch` benchmark suite across configured slot budgets (`L48.2`, `L179.E`).
///
/// # Errors
/// Returns [`flm_common::Error`] if `options.model_dir` is missing/invalid, lacks MoE layers, or GPU is unavailable.
pub fn run_moe_prefetch_benchmark(
    options: &MoePrefetchBenchOptions,
) -> Result<MoePrefetchBenchReport> {
    run_moe_prefetch_benchmark_with_backend(options, BackendKind::default())
}

/// Format [`MoePrefetchBenchReport`] as a Markdown telemetry table (`L48.2`).
#[must_use]
pub fn format_moe_prefetch_markdown(report: &MoePrefetchBenchReport) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    out.push_str("# MoE Cross-Layer Lookahead Prefetch Benchmark (`L48.2`)\n\n");
    if let Err(err) = write!(
        out,
        "- **Model**: `{}`\n- **Cold Cache Mode**: `{}`\n- **Decode Steps**: `{}`\n- **Mean Top-8 Recall**: `{:.2}%`\n- **Mean Top-10 Recall**: `{:.2}%`\n- **Peak Stall Reduction**: `{:.2}x`\n\n",
        report.model_path,
        report.cold_cache,
        report.decode_steps,
        report.mean_top8_recall_pct,
        report.mean_top10_recall_pct,
        report.max_stall_reduction_factor
    ) {
        tracing::error!("format_moe_prefetch_markdown write error: {err}");
    }
    out.push_str("| Slot Budget | Top-8 Recall (%) | Top-10 Recall (%) | Disabled Stall (ms/tok) | Lookahead Stall (ms/tok) | Stall Reduction | Disabled TPOT (ms) | Lookahead TPOT (ms) | TPOT Speedup |\n");
    out.push_str("|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for row in &report.rows {
        if let Err(err) = writeln!(
            out,
            "| {} | {:.2}% | {:.2}% | {:.2} | {:.2} | {:.2}x | {:.2} | {:.2} | {:.2}x |",
            row.slot_budget,
            row.top8_recall_pct,
            row.top10_recall_pct,
            row.disabled_stall_ms_per_tok,
            row.lookahead_stall_ms_per_tok,
            row.stall_reduction_factor,
            row.disabled_tpot_ms,
            row.lookahead_tpot_ms,
            row.tpot_speedup_factor
        ) {
            tracing::error!("failed writing moe_prefetch markdown row: {err}");
        }
    }
    out
}

/// Format [`MoePrefetchBenchReport`] as structured pretty-printed JSON (`L48.2`).
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if JSON serialization fails.
pub fn format_moe_prefetch_json(report: &MoePrefetchBenchReport) -> Result<String> {
    serde_json::to_string_pretty(report)
        .map_err(|e| Error::Config(format!("failed to serialize MoePrefetchBenchReport: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_moe_prefetch_benchmark_telemetry_and_reports() {
        let missing_opts = MoePrefetchBenchOptions {
            model_dir: PathBuf::from("models/nonexistent-moe-prefetch-dir"),
            cold_cache: true,
            slot_budgets: vec![32],
            decode_steps: 2,
            json: false,
            allow_synthetic: false,
        };
        let missing_err = run_moe_prefetch_benchmark(&missing_opts)
            .expect_err("missing model checkpoint directory must fail loudly");
        assert_ne!(missing_err.to_string(), "");

        let tmp = tempfile::tempdir().expect("create tempdir");
        write_moe_prefetch_checkpoint_fixture(tmp.path())
            .expect("write MoE prefetch checkpoint fixture");

        let gate_only_rejected = run_moe_prefetch_benchmark(&MoePrefetchBenchOptions {
            model_dir: tmp.path().to_path_buf(),
            cold_cache: true,
            slot_budgets: vec![32],
            decode_steps: 2,
            json: false,
            allow_synthetic: false,
        })
        .expect_err("gate-only fixture without config.json must fail when allow_synthetic=false");
        assert_ne!(gate_only_rejected.to_string(), "");

        let opts = MoePrefetchBenchOptions {
            model_dir: tmp.path().to_path_buf(),
            cold_cache: true,
            slot_budgets: vec![32, 64, 128],
            decode_steps: 12,
            json: false,
            allow_synthetic: true,
        };
        let report =
            run_moe_prefetch_benchmark(&opts).expect("run_moe_prefetch_benchmark must succeed");

        let [row0, row1, row2] = report.rows.as_slice() else {
            panic!("expected 3 slot budget rows");
        };
        assert_eq!(row0.slot_budget, 32);
        assert_eq!(row1.slot_budget, 64);
        assert_eq!(row2.slot_budget, 128);
        assert!(report.mean_top8_recall_pct > 80.0);
        assert!(report.mean_top10_recall_pct >= report.mean_top8_recall_pct);
        assert!(report.max_stall_reduction_factor > 2.0);

        let md = format_moe_prefetch_markdown(&report);
        assert!(md.contains("MoE Cross-Layer Lookahead Prefetch Benchmark"));
        assert!(md.contains("| 32 |"));
        assert!(md.contains("| 64 |"));
        assert!(md.contains("| 128 |"));

        let json = format_moe_prefetch_json(&report).expect("JSON formatting must succeed");
        let roundtrip: MoePrefetchBenchReport =
            serde_json::from_str(&json).expect("JSON output must deserialize cleanly");
        assert_eq!(roundtrip.model_path, report.model_path);
        assert_eq!(roundtrip.rows.len(), report.rows.len());
    }
}
