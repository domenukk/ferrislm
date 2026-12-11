//! Workload hit-rate benchmarking (`W1ColdStart`, `W2SteadyState`, `W3LongContext`, `W4MultiTurn`)
//! and benchmark prompt/trace artifact helpers.

use std::path::Path;

use flm_common::Result;
use flm_engine::{Engine, prefill, sample_greedy};

use super::{
    BenchCycleMetrics, CoActivationTracker, DEFAULT_BENCH_PROMPT, ENV_BENCH_GENERATED_IDS_PATH,
    ENV_BENCH_PROMPT_IDS_PATH, ENV_TRACE_COACTIVATION_PATH, HitRateWorkload,
    MeasuredHitRateDistribution, compute_hit_rate_distribution, execute_decode_step_with_tracking,
    init_benchmark_residency, save_coactivation_trace,
};

/// Execute one of the four canonical §9.13.2 hit-rate workloads (`W1ColdStart`, `W2SteadyState`, `W3LongContext`, `W4MultiTurn`) and return its [`MeasuredHitRateDistribution`] (`L79.C.2`).
///
/// For `W1ColdStart`, a genuinely cold empty [`flm_stream::ResidencyManager`] (`0` pre-populated slots) is constructed at `t=0`.
///
/// # Errors
/// Returns [`flm_common::Error`] if session creation, prefill, or decode fails.
pub fn run_workload_hit_rate_bench(
    engine: &Engine,
    plan: &flm_common::ExecutionPlan,
    workload: HitRateWorkload,
) -> Result<MeasuredHitRateDistribution> {
    let mut session = engine.create_session()?;
    let mut logits = vec![0.0f32; engine.model.config.vocab_size];
    let mut tracker = CoActivationTracker::new(&engine.model);
    let mut residency = if workload.requires_cold_pool() {
        flm_stream::ResidencyManager::new(plan.slot_pool_size)
    } else {
        init_benchmark_residency(&engine.model, plan.slot_pool_size)
    };

    let prompt_str = workload.prompt();
    let prompt_tokens = engine.tokenizer.encode(&prompt_str, true)?;
    let mut token_deltas = Vec::new();

    for _turn in 0..workload.turns() {
        prefill(
            &engine.model,
            &prompt_tokens,
            &mut session,
            Some(engine.prefill_chunk_size),
            &mut logits,
        )?;
        let mut current_token = sample_greedy(&logits)?;

        for warm_idx in 0..workload.warmup_tokens() {
            execute_decode_step_with_tracking(
                &engine.model,
                current_token,
                &mut session,
                &mut logits,
                warm_idx,
                &mut tracker,
                &mut residency,
            )?;
            current_token = match session.last_sampled_token {
                Some(tok) => tok,
                None => sample_greedy(&logits)?,
            };
        }
        residency.reset_metrics();
        let mut prev_hits = 0u64;
        let mut prev_misses = 0u64;

        for step_idx in 0..workload.timed_tokens_per_turn() {
            execute_decode_step_with_tracking(
                &engine.model,
                current_token,
                &mut session,
                &mut logits,
                step_idx,
                &mut tracker,
                &mut residency,
            )?;
            let m = residency.metrics();
            token_deltas.push((
                m.cache_hits.saturating_sub(prev_hits),
                m.cache_misses.saturating_sub(prev_misses),
            ));
            prev_hits = m.cache_hits;
            prev_misses = m.cache_misses;
            current_token = match session.last_sampled_token {
                Some(tok) => tok,
                None => sample_greedy(&logits)?,
            };
        }
    }

    let total_routed = engine.model.spec().total_routed_experts();
    let resident_or_dense = matches!(
        plan.class,
        flm_common::ExecutionClass::ResidentMoe | flm_common::ExecutionClass::Dense
    ) || (!workload.requires_cold_pool()
        && total_routed > 0
        && residency.num_slots() >= total_routed);

    Ok(compute_hit_rate_distribution(
        &token_deltas,
        resident_or_dense,
    ))
}

pub(super) fn load_bench_prompt_tokens(engine: &Engine, prompt: Option<&str>) -> Result<Vec<u32>> {
    let prompt_text = prompt.unwrap_or(DEFAULT_BENCH_PROMPT);
    match std::env::var(ENV_BENCH_PROMPT_IDS_PATH) {
        Ok(path) => {
            let raw = std::fs::read_to_string(&path).map_err(|e| {
                flm_common::Error::Config(format!("{ENV_BENCH_PROMPT_IDS_PATH}={path}: {e}"))
            })?;
            serde_json::from_str(&raw).map_err(|e| {
                flm_common::Error::Config(format!("{ENV_BENCH_PROMPT_IDS_PATH}={path}: {e}"))
            })
        }
        Err(err) => {
            tracing::debug!("{ENV_BENCH_PROMPT_IDS_PATH} not set: {err}");
            engine.tokenizer.encode(prompt_text, true)
        }
    }
}

pub(super) fn persist_bench_trace_artifacts(metrics: &BenchCycleMetrics) -> Result<()> {
    match std::env::var(ENV_BENCH_GENERATED_IDS_PATH) {
        Ok(path) => {
            let json = serde_json::to_string(&metrics.generated_tokens).map_err(|e| {
                flm_common::Error::Config(format!("{ENV_BENCH_GENERATED_IDS_PATH}: {e}"))
            })?;
            std::fs::write(&path, json).map_err(|e| {
                flm_common::Error::Config(format!("{ENV_BENCH_GENERATED_IDS_PATH}={path}: {e}"))
            })?;
        }
        Err(err) => tracing::debug!("{ENV_BENCH_GENERATED_IDS_PATH} not set: {err}"),
    }

    if let Some(ref trace) = metrics.coactivation_trace {
        match std::env::var(ENV_TRACE_COACTIVATION_PATH) {
            Ok(trace_path) if !trace_path.is_empty() => {
                save_coactivation_trace(trace, Path::new(&trace_path))?;
            }
            Ok(_) => {}
            Err(err) => tracing::debug!("{ENV_TRACE_COACTIVATION_PATH} not set: {err}"),
        }
    }
    Ok(())
}
