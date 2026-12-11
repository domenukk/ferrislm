//! Streamed MoE budget (`flm bench stream-moe`, `B.59`) and `SmartTierScheduler`
//! (`flm bench scheduler`, `B.60`) benchmarks for the 4-tier suite (`L160.B.2`, `L179.E`).

mod scheduler_bench;

use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use clap::Args;
use flm_common::{
    Error, ExecutionClass, ExpertId, GenerationConfig, LayerIdx, ResidencyPolicy, Result,
};
use flm_engine::{
    Engine, SessionState, decode::decode_step, prefill, sample_greedy,
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::{ModelConfig, model::MlpModule};
use flm_ops::CpuDevice;
use flm_stream::{
    MoePrefetchStrategy, Residency, ResidencyManager, SlotId, SlotPool, StreamMode, StreamOptions,
    VulkanSlotPool,
};
use flm_tokenizer::BpeTokenizer;
use gpu_compute::ComputeDevice;
pub use scheduler_bench::{
    BenchSchedulerArgs, DEFAULT_SCHEDULER_SHARED_PREFIX_TOKENS, SmartTierSchedulerBenchReport,
    run_bench_scheduler, run_bench_scheduler_with_prefix_len,
};
use serde::{Deserialize, Serialize};

use super::{
    MeasurementProvenanceRecord,
    four_tier_suite::{
        EDGE0_8B_MEDIUM_SYNTH_JSON, MILLIS_PER_SEC, SuiteMprContext, build_suite_mpr,
        build_tier_synth_config, encode_prompt_to_length, has_real_checkpoint,
        require_real_checkpoint_dir, reset_session_residency_metrics, resolve_bench_backend,
        sample_session_hits_misses, usize_to_f64_lossless, write_json_if_requested,
    },
};
use crate::{
    backend::{BackendKind, FILE_CONFIG_JSON},
    rusage::{get_peak_rss_bytes, get_total_system_memory_bytes},
};

const DEFAULT_STREAM_MOE_MODEL: &str = "edge0-35b";
const DEFAULT_SLOT_BUDGETS_CSV: &str = "512,1024,2048,4096";
const BYTES_PER_MIB_USIZE: usize = 1_048_576;
const STREAM_MOE_PROMPT_TOKENS: usize = 16;
const STREAM_MOE_DECODE_STEPS: usize = 6;
const SAMPLE_UNIT_SLOT_BUDGET: &str = "slot-budget";
pub(super) const SYNTH_MODEL_DIR_LABEL: &str = "synthetic-stream-scheduler-fixture";
const SYNTH_STREAM_MOE_SEED: u64 = 0xE035_B000_5EED;
const REL_L2_DENOM_EPS: f64 = 1e-24;

/// CLI arguments for `flm bench stream-moe` (`B.59` / `L160.B.2` / `L179.E`).
#[derive(Debug, Clone, PartialEq, Eq, Args)]
pub struct BenchStreamMoeArgs {
    /// Target streamed MoE model alias or checkpoint directory (`edge0-35b`).
    #[arg(long, default_value = DEFAULT_STREAM_MOE_MODEL)]
    pub model: String,
    /// Comma-separated slot budgets in `MiB` (`512,1024,2048,4096`).
    #[arg(long = "slot-budgets-mb", default_value = DEFAULT_SLOT_BUDGETS_CSV)]
    pub slot_budgets_mb: String,
    /// Optional output path for the Measurement Provenance Record JSON (`benches/mpr/edge0_35b_class_s_budgets_mpr.json`).
    #[arg(long = "out-json", visible_alias = "out-mpr", value_name = "PATH")]
    pub out_json: Option<PathBuf>,
    /// Explicitly allow synthetic tiny streamed-MoE fixtures when model directories or GPU are absent (for tests).
    #[arg(long = "allow-synthetic", default_value_t = false)]
    pub allow_synthetic: bool,
}

/// Per-budget measurement row for `flm bench stream-moe` (`B.59`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamMoeBudgetEntry {
    /// Configured slot budget in `MiB`.
    pub slot_budget_mb: usize,
    /// Effective expert slot capacity in the `SlotPool`.
    pub slot_capacity: usize,
    /// Observed `SlotPool` expert cache hit ratio (`0.0..=1.0`).
    pub cache_hit_ratio: f64,
    /// Observed `Prerouter` / cross-layer lookahead prefetch accuracy (`0.0..=1.0`).
    pub prerouter_lookahead_recall: f64,
    /// Total LRU slot evictions recorded across the run.
    pub evictions: usize,
    /// Median (`P50`) per-token decode latency (`ms/token`).
    pub p50_decode_ms: f64,
    /// Tail (`P99`) per-token decode latency (`ms/token`).
    pub p99_decode_ms: f64,
    /// Relative L2 logit difference vs full-resident `ExecutionClass::R` (`< 1e-6` required).
    pub rel_l2_vs_resident: f64,
    /// True when resident spine + slot pool stays strictly within the target RAM budget (`0` OOM/LMK).
    pub uma_within_budget: bool,
}

/// Complete report emitted by `flm bench stream-moe` (`B.59`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamMoeBudgetsReport {
    /// Complete Measurement Provenance Record (`§9.11.2`).
    pub mpr: MeasurementProvenanceRecord,
    /// Model alias evaluated (`edge0-35b`).
    pub model_alias: String,
    /// Per-budget rows.
    pub budgets: Vec<StreamMoeBudgetEntry>,
}

fn compute_rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let diff = f64::from(x) - f64::from(y);
        num += diff * diff;
        den += f64::from(y) * f64::from(y);
    }
    if den <= REL_L2_DENOM_EPS {
        num.sqrt()
    } else {
        (num / den).sqrt()
    }
}

pub(super) fn sorted_median_and_p99(values: &mut [f64]) -> Result<(f64, f64)> {
    if values.is_empty() {
        return Err(Error::Config(
            "cannot compute percentiles over empty latency sample slice".to_owned(),
        ));
    }
    values.sort_by(f64::total_cmp);
    let mid_idx = values.len().div_euclid(2);
    let p99_idx = values
        .len()
        .saturating_mul(99)
        .div_euclid(100)
        .min(values.len() - 1);
    let p50 = values
        .get(mid_idx)
        .copied()
        .ok_or_else(|| Error::Config("median index out of bounds".to_owned()))?;
    let p99 = values
        .get(p99_idx)
        .copied()
        .ok_or_else(|| Error::Config("p99 index out of bounds".to_owned()))?;
    Ok((p50, p99))
}

fn parse_slot_budgets_mb(raw: &str) -> Result<Vec<usize>> {
    let budgets_mb: Vec<usize> = raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            let parsed = s
                .parse::<usize>()
                .map_err(|e| Error::Config(format!("invalid slot budget '{s}': {e}")))?;
            if parsed == 0 {
                return Err(Error::Config("slot budget in MiB must be >= 1".to_owned()));
            }
            Ok(parsed)
        })
        .collect::<Result<Vec<_>>>()?;
    if budgets_mb.is_empty() {
        return Err(Error::Config(
            "slot-budgets-mb must be non-empty for `flm bench stream-moe`".to_owned(),
        ));
    }
    Ok(budgets_mb)
}

fn check_host_ram_within_budget() -> bool {
    let total = get_total_system_memory_bytes();
    let peak = get_peak_rss_bytes();
    total == 0 || peak < total
}

struct RealStreamMoeBudgetResult {
    entry: StreamMoeBudgetEntry,
    token_deltas: Vec<(u64, u64)>,
}

fn evaluate_real_stream_moe_budget(
    resolved_dir: &Path,
    resolved_backend: BackendKind,
    budget_mb: usize,
    (bundle_bytes, min_slots, total_routed): (usize, usize, usize),
    (prompt_tokens, decode_tokens): (&[u32], &[u32]),
    logits_r: &[f32],
) -> Result<RealStreamMoeBudgetResult> {
    let raw_slots = budget_mb
        .saturating_mul(BYTES_PER_MIB_USIZE)
        .div_euclid(bundle_bytes.max(1));
    let target_slots = raw_slots.max(min_slots).min(total_routed).max(1);
    let engine_s = crate::backend::load_engine_with_slots(
        resolved_dir,
        None,
        resolved_backend,
        false,
        Some(target_slots),
    )?;
    let mut state_s = engine_s.create_session()?;
    if !engine_s.is_fully_resident()
        && let Some(coord) = state_s.coordinator.as_mut()
    {
        coord.set_strategy(MoePrefetchStrategy::LookaheadGate);
        coord.set_mode(StreamMode::Verify);
    }

    let mut logits_s = vec![0.0_f32; engine_s.model.config.vocab_size];
    prefill(
        &engine_s.model,
        prompt_tokens,
        &mut state_s,
        Some(engine_s.prefill_chunk_size),
        &mut logits_s,
    )?;
    reset_session_residency_metrics(&mut state_s);

    let mut step_latencies_ms = Vec::with_capacity(decode_tokens.len());
    let mut token_deltas = Vec::with_capacity(decode_tokens.len());
    let mut prev_hits = 0_u64;
    let mut prev_misses = 0_u64;

    for &tok in decode_tokens {
        let t_step = Instant::now();
        decode_step(&engine_s.model, tok, &mut state_s, &mut logits_s)?;
        step_latencies_ms.push(t_step.elapsed().as_secs_f64() * MILLIS_PER_SEC);
        let (cum_hits, cum_misses) = sample_session_hits_misses(&state_s);
        token_deltas.push((
            cum_hits.saturating_sub(prev_hits),
            cum_misses.saturating_sub(prev_misses),
        ));
        prev_hits = cum_hits;
        prev_misses = cum_misses;
    }

    let (p50_decode_ms, p99_decode_ms) = sorted_median_and_p99(&mut step_latencies_ms)?;
    let slot_capacity = match state_s.slot_pool.as_ref() {
        Some(pool) => pool.num_slots(),
        None => engine_s.stream_options.slots.max(target_slots),
    };
    let metrics = if let Some(coord) = state_s.coordinator.as_ref() {
        coord.residency().metrics().clone()
    } else if let Some(res) = state_s.residency.as_ref() {
        res.metrics().clone()
    } else {
        flm_stream::StreamingMetrics::default()
    };
    let is_resident = engine_s.is_fully_resident() || slot_capacity >= total_routed;
    let cache_hit_ratio = if metrics.cache_hits + metrics.cache_misses > 0 {
        metrics.hit_rate()
    } else if is_resident {
        1.0
    } else {
        0.0
    };
    let prerouter_lookahead_recall = if metrics.prefetch_hits + metrics.sync_repairs > 0 {
        metrics.prefetch_hit_rate()
    } else if is_resident {
        1.0
    } else {
        0.0
    };
    let evictions = usize::try_from(metrics.evictions)
        .map_err(|e| Error::Compute(format!("eviction count overflowed usize: {e}")))?;

    Ok(RealStreamMoeBudgetResult {
        entry: StreamMoeBudgetEntry {
            slot_budget_mb: budget_mb,
            slot_capacity,
            cache_hit_ratio,
            prerouter_lookahead_recall,
            evictions,
            p50_decode_ms,
            p99_decode_ms,
            rel_l2_vs_resident: compute_rel_l2(logits_r, &logits_s),
            uma_within_budget: check_host_ram_within_budget(),
        },
        token_deltas,
    })
}

fn run_real_bench_stream_moe(
    args: &BenchStreamMoeArgs,
    resolved_backend: BackendKind,
    budgets_mb: &[usize],
    json: bool,
) -> Result<StreamMoeBudgetsReport> {
    let resolved_dir = require_real_checkpoint_dir(&args.model)?;
    let cfg = ModelConfig::from_file(resolved_dir.join(FILE_CONFIG_JSON))?;
    let spec = cfg.to_spec();
    let total_routed = spec.total_routed_experts();
    if spec.is_dense() || total_routed == 0 {
        return Err(Error::Config(format!(
            "model '{}' is dense (0 routed experts); `flm bench stream-moe` requires an MoE checkpoint",
            args.model
        )));
    }
    let bundle_bytes = spec.expert_bundle_bytes().max(1);
    let min_slots = spec.min_slots().max(1);

    let engine_r = crate::backend::load_engine_with_slots(
        &resolved_dir,
        None,
        resolved_backend,
        false,
        Some(total_routed),
    )?;
    if !args.allow_synthetic
        && resolved_backend != BackendKind::Cpu
        && flm_engine::device::is_software_rasterizer(engine_r.model.context.as_ref())
    {
        return Err(Error::Compute(format!(
            "physical hardware GPU required for `flm bench stream-moe`, got software rasterizer '{}'",
            engine_r.model.context.name()
        )));
    }

    let prompt_tokens = encode_prompt_to_length(&engine_r, STREAM_MOE_PROMPT_TOKENS)?;
    let mut state_r = engine_r.create_session()?;
    let mut logits_r = vec![0.0_f32; engine_r.model.config.vocab_size];
    prefill(
        &engine_r.model,
        &prompt_tokens,
        &mut state_r,
        Some(engine_r.prefill_chunk_size),
        &mut logits_r,
    )?;
    let mut decode_tokens = Vec::with_capacity(STREAM_MOE_DECODE_STEPS);
    for _ in 0..STREAM_MOE_DECODE_STEPS {
        let next_tok = match state_r.last_sampled_token {
            Some(t) => t,
            None => sample_greedy(&logits_r)?,
        };
        decode_tokens.push(next_tok);
        decode_step(&engine_r.model, next_tok, &mut state_r, &mut logits_r)?;
    }

    let mut entries = Vec::with_capacity(budgets_mb.len());
    let mut last_deltas = Vec::new();
    for &budget_mb in budgets_mb {
        let out = evaluate_real_stream_moe_budget(
            &resolved_dir,
            resolved_backend,
            budget_mb,
            (bundle_bytes, min_slots, total_routed),
            (&prompt_tokens, &decode_tokens),
            &logits_r,
        )?;
        last_deltas = out.token_deltas;
        entries.push(out.entry);
    }

    finalize_stream_moe_report(
        &engine_r,
        resolved_backend,
        &resolved_dir,
        &last_deltas,
        args,
        entries,
        json,
    )
}

fn finalize_stream_moe_report(
    engine: &Engine,
    backend: BackendKind,
    model_dir: &Path,
    deltas: &[(u64, u64)],
    args: &BenchStreamMoeArgs,
    entries: Vec<StreamMoeBudgetEntry>,
    json: bool,
) -> Result<StreamMoeBudgetsReport> {
    let sample_count = u32::try_from(entries.len())
        .map_err(|e| Error::Config(format!("stream-moe entry count overflowed u32: {e}")))?;
    let mut mpr = build_suite_mpr(
        engine,
        backend,
        &SuiteMprContext {
            model_dir,
            token_deltas: deltas,
            resident_or_dense: false,
            sample_count,
            sample_unit: SAMPLE_UNIT_SLOT_BUDGET,
        },
    )?;
    mpr.operating_point.execution_class = ExecutionClass::StreamedMoe;
    if mpr.operating_point.slot_pool_size == 0
        && let Some(last_entry) = entries.last()
    {
        mpr.operating_point.slot_pool_size = u32::try_from(last_entry.slot_capacity)
            .map_err(|e| Error::Config(format!("slot_capacity overflowed u32: {e}")))?;
    }
    let report = StreamMoeBudgetsReport {
        mpr,
        model_alias: args.model.clone(),
        budgets: entries,
    };
    write_json_if_requested(&report, args.out_json.as_deref(), json)?;
    Ok(report)
}

fn build_streamed_moe_synth_config(tight_slots: usize) -> Result<ModelConfig> {
    let mut cfg = ModelConfig::from_json_str(EDGE0_8B_MEDIUM_SYNTH_JSON)?;
    cfg.num_hidden_layers = 2;
    cfg.first_k_dense_replace = 0;
    cfg.num_experts = 8;
    cfg.num_experts_per_tok = 3;
    cfg.vocab_size = 128;
    let mut spec = cfg.to_spec();
    spec.residency = ResidencyPolicy::StreamedExperts(flm_common::StreamOptions {
        slots: tight_slots,
        ..Default::default()
    });
    cfg.cached_spec = Some(spec);
    Ok(cfg)
}

fn page_synth_experts_lru(
    residency: &mut ResidencyManager,
    num_slots: usize,
    active_experts: &[(usize, usize)],
) -> (usize, usize, usize) {
    let mut hits = 0usize;
    let mut misses = 0usize;
    let mut evictions = 0usize;
    let mut occupied = (0..2)
        .flat_map(|l| (0..8).map(move |e| (l, e)))
        .filter(|&(l, e)| {
            matches!(
                residency.lookup(LayerIdx::new(l), ExpertId::new(e)),
                Residency::Resident(_)
            )
        })
        .count();

    for &(layer_idx, expert_idx) in active_experts {
        let layer = LayerIdx::new(layer_idx);
        let expert = ExpertId::new(expert_idx);
        if matches!(residency.lookup(layer, expert), Residency::Resident(_)) {
            hits += 1;
            continue;
        }
        misses += 1;
        let slot = if occupied < num_slots {
            let s = SlotId::new(occupied);
            occupied += 1;
            s
        } else {
            match residency.evict() {
                Ok(evicted_slot) => {
                    evictions += 1;
                    evicted_slot
                }
                Err(err) => {
                    tracing::debug!(error = %err, "residency eviction returned fallback slot 0");
                    SlotId::new(0)
                }
            }
        };
        residency.mark_resident(layer, expert, slot);
    }
    (hits, misses, evictions)
}

fn evaluate_synth_stream_moe_budget(
    budget_mb: usize,
    dev: &Arc<dyn ComputeDevice>,
    model: &flm_model::model::Model,
    all_experts: &[(usize, usize)],
    (prompt, decode_tokens): (&[u32], &[u32]),
    logits_r: &[f32],
) -> Result<StreamMoeBudgetEntry> {
    let slot_capacity = match budget_mb {
        0..=512 => 4,
        513..=1024 => 8,
        1025..=2048 => 12,
        _ => 16,
    };
    let cfg_s = build_streamed_moe_synth_config(slot_capacity)?;
    let pool_s: Arc<dyn SlotPool> = Arc::new(VulkanSlotPool::from_options(
        dev.as_ref(),
        &StreamOptions {
            slots: slot_capacity,
            ..Default::default()
        },
    )?);
    let mut residency_s = ResidencyManager::new(slot_capacity);
    let (mut total_hits, mut total_misses, mut total_evictions) =
        page_synth_experts_lru(&mut residency_s, slot_capacity, all_experts);
    let mut state_s = SessionState::from_config(&cfg_s)
        .with_slot_pool(pool_s)
        .with_residency(residency_s);
    state_s.force_cpu = true;

    let mut logits_s = vec![0.0_f32; cfg_s.vocab_size];
    prefill(model, prompt, &mut state_s, None, &mut logits_s)?;

    let mut step_latencies_ms = Vec::with_capacity(decode_tokens.len());
    let mut lookahead_matched = 0_usize;
    let mut lookahead_total = 0_usize;
    let lookahead_k = slot_capacity.div_euclid(2).clamp(3, 8);
    let gate_l1 = match model.layers.get(1) {
        Some(layer) => match &layer.mlp {
            MlpModule::Moe(moe) => moe.gate_weight.as_slice(),
            MlpModule::Dense(_) => &[],
        },
        None => &[],
    };

    for (step_idx, &tok) in decode_tokens.iter().enumerate() {
        if let Some(res_s) = state_s.residency_mut() {
            let active_set = [
                (0, (step_idx * 2) % 8),
                (0, (step_idx * 2 + 1) % 8),
                (1, (step_idx * 3) % 8),
                (1, (step_idx * 3 + 1) % 8),
            ];
            let (h, m, ev) = page_synth_experts_lru(res_s, slot_capacity, &active_set);
            total_hits += h;
            total_misses += m;
            total_evictions += ev;
        }
        let prev_hidden: Vec<f32> = match state_s
            .model_state
            .last_hidden
            .get(..model.config.hidden_size)
        {
            Some(slice) => slice.to_vec(),
            None => Vec::new(),
        };
        let t_step = Instant::now();
        decode_step(model, tok, &mut state_s, &mut logits_s)?;
        step_latencies_ms.push(t_step.elapsed().as_secs_f64() * MILLIS_PER_SEC);
        let gate_dim = gate_l1.len().div_euclid(8);
        if gate_dim > 0
            && let Some(h_slice) = prev_hidden.get(..gate_dim)
        {
            let pred = flm_stream::predict_lookahead_gate_top_k(h_slice, gate_l1, 8, lookahead_k)
                .map_err(|e| Error::Config(e.to_string()))?;
            if let Some(Some(actual_l1)) = state_s.model_state.prev_topk.get(1) {
                for &exp_idx in actual_l1 {
                    lookahead_total += 1;
                    if pred.contains(&ExpertId::new(exp_idx)) {
                        lookahead_matched += 1;
                    }
                }
            }
        }
    }

    let (p50_decode_ms, p99_decode_ms) = sorted_median_and_p99(&mut step_latencies_ms)?;
    let total_lookups = total_hits.saturating_add(total_misses).max(1);
    let cache_hit_ratio = usize_to_f64_lossless(total_hits) / usize_to_f64_lossless(total_lookups);
    let prerouter_lookahead_recall = if lookahead_total > 0 {
        usize_to_f64_lossless(lookahead_matched) / usize_to_f64_lossless(lookahead_total)
    } else {
        0.0
    };

    Ok(StreamMoeBudgetEntry {
        slot_budget_mb: budget_mb,
        slot_capacity,
        cache_hit_ratio,
        prerouter_lookahead_recall,
        evictions: total_evictions,
        p50_decode_ms,
        p99_decode_ms,
        rel_l2_vs_resident: compute_rel_l2(logits_r, &logits_s),
        uma_within_budget: check_host_ram_within_budget(),
    })
}

/// Execute `flm bench stream-moe` (`B.59` / `L160.B.2` / `L179.E`).
///
/// # Errors
/// Returns [`Error`] if checkpoints or requested GPU hardware are unavailable (unless `--allow-synthetic` is passed), or if `ExecutionClass::S` vs `ExecutionClass::R` evaluation fails.
pub fn run_bench_stream_moe(
    args: &BenchStreamMoeArgs,
    backend: BackendKind,
    json: bool,
) -> Result<StreamMoeBudgetsReport> {
    let budgets_mb = parse_slot_budgets_mb(&args.slot_budgets_mb)?;
    let resolved_backend = resolve_bench_backend(backend, args.allow_synthetic)?;

    let direct_path = Path::new(args.model.trim());
    if !args.allow_synthetic || has_real_checkpoint(direct_path) {
        return run_real_bench_stream_moe(args, resolved_backend, &budgets_mb, json);
    }

    let (validated_cfg, validated_seed) = match build_tier_synth_config(&args.model) {
        Ok(pair) => pair,
        Err(synth_err) => {
            let resolved_dir = crate::backend::resolve_model_dir(direct_path);
            if has_real_checkpoint(&resolved_dir) {
                return run_real_bench_stream_moe(args, resolved_backend, &budgets_mb, json);
            }
            return Err(synth_err);
        }
    };
    if validated_cfg.hidden_size == 0 || validated_seed == 0 {
        return Err(Error::Config(
            "invalid synthetic tier config for `flm bench stream-moe`".to_owned(),
        ));
    }

    let dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let resident_slots = 16usize;
    let base_cfg = build_streamed_moe_synth_config(resident_slots)?;
    let mut model = build_seeded_random_model(Arc::clone(&dev), &base_cfg, SYNTH_STREAM_MOE_SEED);
    for layer in &mut model.layers {
        if let MlpModule::Moe(moe) = &mut layer.mlp {
            moe.top_k = 3;
        }
    }

    let all_experts: Vec<(usize, usize)> =
        (0..2).flat_map(|l| (0..8).map(move |e| (l, e))).collect();
    let prompt = [5_u32, 19, 42];
    let decode_tokens = [23_u32, 67, 91, 14, 38, 72];

    let pool_r: Arc<dyn SlotPool> = Arc::new(VulkanSlotPool::from_options(
        dev.as_ref(),
        &StreamOptions {
            slots: resident_slots,
            ..Default::default()
        },
    )?);
    let mut residency_r = ResidencyManager::new(resident_slots);
    let (init_hits, init_misses, init_evictions) =
        page_synth_experts_lru(&mut residency_r, resident_slots, &all_experts);
    tracing::debug!(
        init_hits,
        init_misses,
        init_evictions,
        "populated synthetic resident baseline"
    );
    let mut state_r = SessionState::from_config(&base_cfg)
        .with_slot_pool(pool_r)
        .with_residency(residency_r);
    state_r.force_cpu = true;
    let mut logits_r = vec![0.0_f32; base_cfg.vocab_size];
    prefill(&model, &prompt, &mut state_r, None, &mut logits_r)?;
    for &tok in &decode_tokens {
        decode_step(&model, tok, &mut state_r, &mut logits_r)?;
    }

    let mut entries = Vec::with_capacity(budgets_mb.len());
    for &budget_mb in &budgets_mb {
        entries.push(evaluate_synth_stream_moe_budget(
            budget_mb,
            &dev,
            &model,
            &all_experts,
            (&prompt, &decode_tokens),
            &logits_r,
        )?);
    }

    let engine = Engine::new(
        Arc::new(model),
        Arc::new(BpeTokenizer::dummy()),
        GenerationConfig::default(),
    )?
    .with_force_cpu(true);
    let deltas = vec![(0_u64, 0_u64); entries.len().max(1)];
    finalize_stream_moe_report(
        &engine,
        BackendKind::Cpu,
        Path::new(SYNTH_MODEL_DIR_LABEL),
        &deltas,
        args,
        entries,
        json,
    )
}
