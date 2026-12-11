//! Inference performance benchmark suite.

pub mod coactivation;
pub mod community;
pub mod direct_io;
pub mod energy;
pub mod kv_cache;

pub use community::*;
pub use direct_io::*;
pub use kv_cache::{
    BenchKvCacheArgs, BenchKvCacheCliReport, PairedModelKvReport, parse_seq_lens_csv,
    run_bench_kv_cache,
};
pub mod browser;
pub mod cpu_bench;
pub mod cpu_bench_schema;
pub use cpu_bench::*;
pub mod llama_bench;
pub use llama_bench::*;
mod load_probe;
use load_probe::{IoMark, build_load_insights, probe_model_page_cache};
mod matmul_plan;
pub mod op_matrix;
pub use op_matrix::*;
pub mod four_tier_stream_scheduler;
pub mod four_tier_suite;
pub mod microbench;
pub mod moe_prefetch;
pub mod mpr;
mod multi_prompt_verify;
mod prefill_warmup;
pub mod protocol;
pub mod provenance;
pub mod report;
pub mod ttft;
pub mod ttft_script;
pub mod ttft_trace;
pub mod types;
mod workload_hit_rate;
use std::{path::Path, sync::atomic::Ordering, time::Instant};

pub use browser::*;
pub use coactivation::*;
use flm_common::Result;
use flm_engine::{Engine, KernelStage, sample_greedy};
pub use flm_runtime::{
    ModelBenchmarkConfig, ModelBenchmarkEvent, ModelBenchmarkPhaseProgress, ModelBenchmarkPreset,
    ModelBenchmarkReport, PhaseBreakdownEntry, ResidencyAndMemoryReceipt, run_model_benchmark,
};
pub use four_tier_suite::*;
pub use microbench::*;
pub use moe_prefetch::*;
pub use mpr::*;
pub use protocol::{
    BenchmarkProtocolSpec, DEFAULT_BENCH_PROFILED_TOKENS, DEFAULT_BENCH_ROUNDS,
    DEFAULT_BENCH_SLOTS, DEFAULT_BENCH_TIMED_TOKENS, DEFAULT_BENCH_WARMUP_TOKENS,
    LONG_PROMPT_PARA_EN, LONG_PROMPT_PARA_ZH, PROMPT_EDGE0_8B, PROMPT_EDGE0_35B,
    PROTOCOL_SPEC_VERSION, ProtocolBenchmarkResult, ProtocolRoundMetrics,
    build_long_context_prompt, prompt_for_tier,
};
pub use provenance::*;
pub use report::*;
pub use ttft::*;
pub use ttft_script::*;
pub use ttft_trace::*;
pub use types::*;
pub use workload_hit_rate::run_workload_hit_rate_bench;
use workload_hit_rate::{load_bench_prompt_tokens, persist_bench_trace_artifacts};

use crate::rusage::get_peak_rss_bytes;

/// Default benchmark prompt text.
const DEFAULT_BENCH_PROMPT: &str = concat!(
    "",
    "Explain the key architectural components of a modern mixture of experts language model."
);

/// Environment variable specifying an output file path for expert co-activation JSON traces.
const ENV_TRACE_COACTIVATION_PATH: &str = "FLM_TRACE_COACTIVATION_PATH";
/// Path to a JSON array of prompt token ids that replaces tokenizer encoding of `--prompt`.
const ENV_BENCH_PROMPT_IDS_PATH: &str = "FLM_BENCH_PROMPT_IDS_PATH";
/// Path where the greedy generated token ids of the timed decode are written as JSON.
const ENV_BENCH_GENERATED_IDS_PATH: &str = "FLM_BENCH_GENERATED_IDS_PATH";

/// Number of bytes in one Mebibyte (`1024.0 * 1024.0`).
const BYTES_PER_MIB: f64 = 1_048_576.0;

fn record_tracked_layer_topk(
    model: &flm_model::model::Model,
    layer: flm_common::LayerIdx,
    prev_topk: &[usize],
    (step_idx, has_session_residency): (usize, bool),
    (tracker, fallback_residency): (&mut CoActivationTracker, &mut flm_stream::ResidencyManager),
) -> Result<()> {
    const MAX_STACK_TOPK: usize = 32;
    let mut stack_readback = [0u32; MAX_STACK_TOPK];
    let count = prev_topk.len().min(MAX_STACK_TOPK);
    for (dst, &idx) in stack_readback.iter_mut().zip(prev_topk.iter().take(count)) {
        let val = u32::try_from(idx).map_err(|err| {
            flm_common::Error::InvalidShape(format!(
                "expert index overflow in benchmark tracking: {err}"
            ))
        })?;
        *dst = val;
    }
    if let Some(slice) = stack_readback.get(..count) {
        tracker.record_layer_routing(layer.get(), step_idx, slice);
        // A streaming session counts hits and misses in its own residency, so
        // replaying the routing into the unpartitioned fallback cache would only
        // add an eviction scan per routed layer to the timed decode step.
        if !has_session_residency {
            record_residency_lookups(model, fallback_residency, layer, slice);
        }
    }
    Ok(())
}

pub(crate) fn execute_decode_step_with_tracking(
    model: &flm_model::model::Model,
    token: u32,
    session: &mut flm_engine::SessionState,
    logits: &mut [f32],
    step_idx: usize,
    tracker: &mut CoActivationTracker,
    fallback_residency: &mut flm_stream::ResidencyManager,
) -> Result<()> {
    if session.force_cpu || session.gpu_state.is_none() {
        forward_cpu_token_with_tracking(
            model,
            token,
            &mut session.model_state,
            logits,
            Some(step_idx),
            tracker,
            fallback_residency,
        )?;
        session.step += 1;
        session.token_history.push(token);
        session.last_sampled_token = None;
        return Ok(());
    }

    if !session.profile_timestamps {
        flm_engine::decode::decode_step(model, token, session, logits)?;
        let has_session_residency = session.residency.is_some() || session.coordinator.is_some();
        for (layer_idx, layer_def) in model.layers.iter().enumerate() {
            if matches!(layer_def.mlp, flm_model::MlpModule::Moe(_))
                && let Some(Some(prev_topk)) = session.model_state.prev_topk.get(layer_idx)
                && !prev_topk.is_empty()
            {
                record_tracked_layer_topk(
                    model,
                    flm_common::LayerIdx::new(layer_idx),
                    prev_topk,
                    (step_idx, has_session_residency),
                    (tracker, fallback_residency),
                )?;
            }
        }
        return Ok(());
    }

    let mut sm = flm_engine::DecodeStateMachine::new(model, token, session, logits)?;
    if sm.is_done() {
        return Ok(());
    }
    while !sm.is_done() {
        match sm.step() {
            flm_engine::DecodeStep::Record(_) => {
                sm.advance_record()?;
            }
            flm_engine::DecodeStep::AwaitRouting(layer) => {
                sm.wait_routing_sync(layer)?;
                let has_session_residency =
                    sm.state.residency.is_some() || sm.state.coordinator.is_some();
                if let Some(Some(prev_topk)) = sm.state.model_state.prev_topk.get(layer.get()) {
                    record_tracked_layer_topk(
                        model,
                        layer,
                        prev_topk,
                        (step_idx, has_session_residency),
                        (tracker, fallback_residency),
                    )?;
                }
            }
            flm_engine::DecodeStep::AwaitToken => {
                sm.wait_token_sync()?;
            }
            flm_engine::DecodeStep::Done(_) => break,
        }
    }
    Ok(())
}

/// Runs one prefill + decode cycle and returns its timings, residency hit rates, and co-activation trace.
///
/// # Errors
/// Returns the underlying [`flm_common::Error`] if prefill or any decode step fails; a
/// lost device arrives here as [`flm_common::Error::DeviceLost`] and must abort the run
/// rather than be measured.
#[cfg(test)]
pub(crate) fn run_inference_bench(
    engine: &Engine,
    plan: &flm_common::ExecutionPlan,
    prompt_tokens: &[u32],
    tokens: usize,
) -> Result<BenchCycleMetrics> {
    run_inference_bench_with_cold_cache(
        engine,
        plan,
        prompt_tokens,
        DecodePhasePlan {
            warmup: 0,
            measured: tokens,
            profiled: 1,
        },
        false,
    )
}

fn reset_cold_cache_preserving_metrics(
    session: &mut flm_engine::SessionState,
    fallback_residency: &mut flm_stream::ResidencyManager,
) {
    let fb_slots = fallback_residency.num_slots();
    let fb_m = fallback_residency.metrics().clone();
    *fallback_residency = flm_stream::ResidencyManager::new(fb_slots);
    *fallback_residency.metrics_mut() = fb_m;
    if let Some(res) = session.residency.as_mut() {
        let n = res.num_slots();
        let m = res.metrics().clone();
        *res = flm_stream::ResidencyManager::new(n);
        *res.metrics_mut() = m;
    }
}

pub(crate) fn sample_step_hits_misses(
    plan: &flm_common::ExecutionPlan,
    session: &flm_engine::SessionState,
    fallback_residency: &flm_stream::ResidencyManager,
) -> (u64, u64) {
    let (mut step_cum_hits, mut step_cum_misses) = if let Some(coord) = session.coordinator.as_ref()
    {
        let m = coord.residency().metrics();
        (m.cache_hits, m.cache_misses)
    } else if let Some(res) = session.residency.as_ref() {
        let m = res.metrics();
        (m.cache_hits, m.cache_misses)
    } else {
        (0u64, 0u64)
    };
    if step_cum_hits + step_cum_misses == 0 && plan.class != flm_common::ExecutionClass::Dense {
        let fb = fallback_residency.metrics();
        step_cum_hits = fb.cache_hits;
        step_cum_misses = fb.cache_misses;
    }
    (step_cum_hits, step_cum_misses)
}

fn u64_to_f64(v: u64) -> f64 {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = v.to_le_bytes();
    let low = u32::from_le_bytes([b0, b1, b2, b3]);
    let high = u32::from_le_bytes([b4, b5, b6, b7]);
    f64::from(high) * 4_294_967_296.0 + f64::from(low)
}

pub(crate) fn aggregate_residency_stats(
    engine: &Engine,
    plan: &flm_common::ExecutionPlan,
    session: &flm_engine::SessionState,
    fallback_residency: &flm_stream::ResidencyManager,
) -> AggregatedResidencyStats {
    let resolved_slot_pool_size = if let Some(coord) = session.coordinator.as_ref() {
        coord.residency().num_slots()
    } else if let Some(res) = session.residency.as_ref() {
        res.num_slots()
    } else {
        fallback_residency.num_slots()
    };

    let active_metrics = if let Some(coord) = session.coordinator.as_ref() {
        Some((
            coord.residency().metrics(),
            coord.has_prerouter_consumer_layers(),
        ))
    } else {
        session.residency.as_ref().map(|r| (r.metrics(), false))
    };
    let (
        mut hits,
        mut misses,
        mut evictions,
        mut bytes_streamed,
        prerouter_hit_rate,
        prerouter_overlap_accuracy,
    ) = if let Some((m, has_consumer_mask)) = active_metrics {
        let cold_miss_repair_rate =
            if has_consumer_mask && (m.consumer_prefetch_hits + m.consumer_sync_repairs > 0) {
                m.consumer_prefetch_hit_rate()
            } else if has_consumer_mask && engine.model.has_prerouter() {
                0.0
            } else {
                m.prefetch_hit_rate()
            };
        (
            m.cache_hits,
            m.cache_misses,
            m.evictions,
            m.bytes_loaded,
            cold_miss_repair_rate,
            m.prerouter_overlap_accuracy(),
        )
    } else {
        (0u64, 0u64, 0u64, 0u64, 0.0, 0.0)
    };

    if hits + misses == 0 && plan.class != flm_common::ExecutionClass::Dense {
        let fb = fallback_residency.metrics();
        hits = fb.cache_hits;
        misses = fb.cache_misses;
        evictions = fb.evictions;
        bytes_streamed = fb.bytes_loaded;
    }

    let total_routed_experts = engine.model.spec().total_routed_experts();
    let resident_or_dense = matches!(
        plan.class,
        flm_common::ExecutionClass::ResidentMoe | flm_common::ExecutionClass::Dense
    ) || (total_routed_experts > 0
        && resolved_slot_pool_size >= total_routed_experts);

    let expert_cache_hit_rate = if hits + misses > 0 {
        u64_to_f64(hits) / u64_to_f64(hits + misses)
    } else if misses == 0 && resident_or_dense {
        1.0
    } else {
        0.0
    };

    AggregatedResidencyStats {
        resolved_slot_pool_size,
        hits,
        misses,
        evictions,
        bytes_streamed,
        resident_or_dense,
        expert_cache_hit_rate,
        prerouter_hit_rate,
        prerouter_overlap_accuracy,
    }
}

/// How many decode steps each benchmark phase runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DecodePhasePlan {
    /// Untimed steps that warm pipelines, caches and clocks before measuring.
    pub(crate) warmup: usize,
    /// Timed steps behind the headline throughput and the latency distribution.
    pub(crate) measured: usize,
    /// Steps run with GPU timestamp queries, for the kernel breakdown and GPU busy fraction.
    ///
    /// Kept separate from `measured` so timestamp overhead never pollutes the headline numbers.
    pub(crate) profiled: usize,
}

/// Measurements over the timed (`measured`) decode window.
struct MeasuredWindow {
    decode_ms: f64,
    decode_tok_per_sec: f64,
    token_latencies_ms: Vec<f64>,
    token_deltas: Vec<(u64, u64)>,
    stage_totals_ms: std::collections::BTreeMap<String, f64>,
    counters_delta: Option<flm_common::ProcessResourceCounters>,
    io_before: OsIoSnapshot,
    io_after: OsIoSnapshot,
    stats: AggregatedResidencyStats,
}

/// Measurements over the GPU-timestamp-profiled decode window.
#[derive(Default)]
struct ProfiledWindow {
    token_latencies_ms: Vec<f64>,
    gpu_ms: Vec<f64>,
    /// Sums of the disjoint, measured kernel spans (they partition `total_gpu_ms`).
    kernel_sums_ms: std::collections::BTreeMap<String, f64>,
    /// Sums of every legacy breakdown key, including derived aliases (wire compatibility).
    legacy_kernel_sums_ms: std::collections::BTreeMap<String, f64>,
    kernel_samples: usize,
    stage_totals_ms: std::collections::BTreeMap<String, f64>,
}

struct DecodeLoopOutput {
    measured: MeasuredWindow,
    profiled: ProfiledWindow,
    generated_tokens: Vec<u32>,
    before_measured_compiles: u64,
    after_measured_compiles: u64,
}

/// Mutable state threaded through every decode step of a benchmark cycle.
struct DecodeLoopCtx<'a> {
    engine: &'a Engine,
    plan: &'a flm_common::ExecutionPlan,
    session: &'a mut flm_engine::SessionState,
    logits: &'a mut [f32],
    tracker: &'a mut CoActivationTracker,
    /// Receives routing from warmup and profiled steps so the reported co-activation trace
    /// covers exactly the measured window, like the hit-rate statistics.
    scratch_tracker: CoActivationTracker,
    record_coactivation: bool,
    fallback_residency: &'a mut flm_stream::ResidencyManager,
    cold_cache: bool,
    step_idx: usize,
    current_token: u32,
    generated_tokens: Vec<u32>,
    generated_cap: usize,
}

impl DecodeLoopCtx<'_> {
    /// Run one decode step and return its wall-clock latency in milliseconds.
    fn step(&mut self) -> Result<f64> {
        if self.generated_tokens.len() < self.generated_cap {
            self.generated_tokens.push(self.current_token);
        }
        if self.cold_cache {
            reset_cold_cache_preserving_metrics(self.session, self.fallback_residency);
        }
        let tracker = if self.record_coactivation {
            &mut *self.tracker
        } else {
            &mut self.scratch_tracker
        };
        let start = Instant::now();
        execute_decode_step_with_tracking(
            &self.engine.model,
            self.current_token,
            self.session,
            self.logits,
            self.step_idx,
            tracker,
            self.fallback_residency,
        )?;
        self.current_token = match self.session.last_sampled_token {
            Some(tok) => tok,
            None => sample_greedy(self.logits)?,
        };
        self.step_idx += 1;
        Ok(start.elapsed().as_secs_f64() * 1000.0)
    }
}

/// Host decode stage totals (milliseconds) accumulated since the last `stage_profile::reset`.
fn stage_totals_ms() -> std::collections::BTreeMap<String, f64> {
    flm_engine::decode::stage_profile::snapshot()
        .totals()
        .iter()
        .map(|total| (total.stage.as_str().to_owned(), total.elapsed_ms()))
        .collect()
}

fn run_measured_window(ctx: &mut DecodeLoopCtx<'_>, tokens: usize) -> Result<MeasuredWindow> {
    let io_before = sample_os_io_snapshot();
    let counters_before = flm_common::probe_process_resource_counters();
    let mut token_latencies_ms = Vec::with_capacity(tokens);
    let mut token_deltas = Vec::with_capacity(tokens);
    let mut prev_hits = 0u64;
    let mut prev_misses = 0u64;
    let window_start = Instant::now();
    for _ in 0..tokens {
        token_latencies_ms.push(ctx.step()?);
        let (step_cum_hits, step_cum_misses) =
            sample_step_hits_misses(ctx.plan, ctx.session, ctx.fallback_residency);
        token_deltas.push((
            step_cum_hits.saturating_sub(prev_hits),
            step_cum_misses.saturating_sub(prev_misses),
        ));
        prev_hits = step_cum_hits;
        prev_misses = step_cum_misses;
    }
    let elapsed = window_start.elapsed();
    let counters_delta = flm_common::probe_process_resource_counters()
        .zip(counters_before)
        .map(|(after, before)| after.delta_since(&before));
    let io_after = sample_os_io_snapshot();
    let decode_ms = elapsed.as_secs_f64() * 1000.0;
    let decode_tok_per_sec = u64_to_f64(match u64::try_from(tokens).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u64::MAX,
    }) / elapsed.as_secs_f64().max(1e-6);
    Ok(MeasuredWindow {
        decode_ms,
        decode_tok_per_sec,
        token_latencies_ms,
        token_deltas,
        stage_totals_ms: stage_totals_ms(),
        counters_delta,
        io_before,
        io_after,
        stats: aggregate_residency_stats(ctx.engine, ctx.plan, ctx.session, ctx.fallback_residency),
    })
}

fn run_profiled_window(ctx: &mut DecodeLoopCtx<'_>, tokens: usize) -> Result<ProfiledWindow> {
    let mut window = ProfiledWindow::default();
    if tokens == 0 {
        return Ok(window);
    }
    flm_engine::decode::stage_profile::reset();
    ctx.session.profile_timestamps = true;
    for _ in 0..tokens {
        let latency = ctx.step();
        let latency = match latency {
            Ok(ms) => ms,
            Err(err) => {
                ctx.session.profile_timestamps = false;
                return Err(err);
            }
        };
        window.token_latencies_ms.push(latency);
        if let Some(breakdown) = ctx.session.kernel_breakdown() {
            let per_kernel = KernelStage::to_string_map(breakdown);
            if let Some(&gpu_ms) = per_kernel.get(flm_model::model::profile::KEY_TOTAL_GPU_MS) {
                window.gpu_ms.push(gpu_ms);
            }
            for (kernel, ms) in per_kernel {
                if flm_model::model::profile::DISJOINT_MEASURED_KERNEL_KEYS
                    .contains(&kernel.as_str())
                    && ms > flm_model::model::profile::BREAKDOWN_FLOOR_MS
                {
                    *window.kernel_sums_ms.entry(kernel.clone()).or_insert(0.0) += ms;
                }
                *window.legacy_kernel_sums_ms.entry(kernel).or_insert(0.0) += ms;
            }
            window.kernel_samples += 1;
        }
    }
    ctx.session.profile_timestamps = false;
    window.stage_totals_ms = stage_totals_ms();
    Ok(window)
}

/// Run the warmup, measured and profiled decode phases of one benchmark cycle.
fn run_decode_bench_loop(
    engine: &Engine,
    plan: &flm_common::ExecutionPlan,
    session: &mut flm_engine::SessionState,
    logits: &mut [f32],
    (phases, cold_cache): (DecodePhasePlan, bool),
    tracker: &mut CoActivationTracker,
    fallback_residency: &mut flm_stream::ResidencyManager,
) -> Result<DecodeLoopOutput> {
    let current_token = sample_greedy(logits)?;
    session.set_cpu_logits_required(false);
    session.profile_timestamps = false;
    let mut ctx = DecodeLoopCtx {
        engine,
        plan,
        session,
        logits,
        tracker,
        scratch_tracker: CoActivationTracker::new(&engine.model),
        record_coactivation: false,
        fallback_residency,
        cold_cache,
        step_idx: 0,
        current_token,
        generated_tokens: Vec::with_capacity(phases.measured),
        generated_cap: phases.measured,
    };
    for _ in 0..phases.warmup {
        ctx.step()?;
    }
    reset_decode_measurement_state(ctx.session, ctx.fallback_residency);
    let before_measured_compiles = prefill_warmup::sample_device_compile_count(engine);
    ctx.record_coactivation = true;
    let measured = run_measured_window(&mut ctx, phases.measured)?;
    let after_measured_compiles = prefill_warmup::sample_device_compile_count(engine);
    ctx.record_coactivation = false;
    let profiled = run_profiled_window(&mut ctx, phases.profiled)?;
    Ok(DecodeLoopOutput {
        measured,
        profiled,
        generated_tokens: ctx.generated_tokens,
        before_measured_compiles,
        after_measured_compiles,
    })
}

fn reset_decode_measurement_state(
    session: &mut flm_engine::SessionState,
    fallback_residency: &mut flm_stream::ResidencyManager,
) {
    if let Some(res) = session.residency.as_mut() {
        res.reset_metrics();
    }
    if let Some(coord) = session.coordinator.as_mut() {
        coord.residency_mut().reset_metrics();
        coord.sync_to_shared_residency();
    }
    fallback_residency.reset_metrics();
    flm_engine::decode::stage_profile::reset();
    matmul_plan::begin_decode_plan_capture();
}

fn compute_bytes_per_token(bytes_streamed: u64, tokens: usize) -> f64 {
    if tokens == 0 {
        return 0.0;
    }
    let tokens_u64 = match u64::try_from(tokens).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u64::MAX,
    };
    let whole = bytes_streamed.div_euclid(tokens_u64);
    let rem = bytes_streamed.rem_euclid(tokens_u64);
    let whole_f = f64::from(match u32::try_from(whole).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u32::MAX,
    });
    let rem_f = f64::from(match u32::try_from(rem).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u32::MAX,
    });
    let tokens_f = f64::from(match u32::try_from(tokens).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u32::MAX,
    });
    whole_f + (rem_f / tokens_f)
}

/// Divide each per-window total by `count`, producing per-token means.
fn per_token_means(
    totals: &std::collections::BTreeMap<String, f64>,
    count: usize,
) -> std::collections::BTreeMap<String, f64> {
    let denom = u64_to_f64(match u64::try_from(count.max(1)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u64::MAX,
    });
    totals
        .iter()
        .map(|(key, total)| (key.clone(), total / denom))
        .collect()
}

/// Derive latency distributions, bottleneck attribution and noise assessment from one cycle.
fn build_decode_insights(
    phases: DecodePhasePlan,
    decode: &DecodeLoopOutput,
    pipeline_compiles: PipelineCompileTelemetry,
) -> DecodeInsights {
    let measured = &decode.measured;
    let profiled = &decode.profiled;
    let token_latency = flm_common::bench_stats::latency_stats(&measured.token_latencies_ms);
    let profiled_token_latency =
        flm_common::bench_stats::latency_stats(&profiled.token_latencies_ms);
    let gpu_ms_per_token = flm_common::bench_stats::latency_stats(&profiled.gpu_ms);
    let per_stage_ms_per_token =
        per_token_means(&measured.stage_totals_ms, measured.token_latencies_ms.len());
    let profiling_overhead_ratio = profiled_token_latency
        .zip(token_latency)
        .filter(|(_, m)| m.p50_ms > 0.0)
        .map(|(p, m)| p.p50_ms / m.p50_ms);
    // Attribute on one consistent set of tokens: the profiled ones carry GPU time, so their
    // wall time and host stages are used together; otherwise fall back to the measured window.
    let attribution = match (profiled_token_latency, gpu_ms_per_token) {
        (Some(wall), Some(gpu)) => flm_common::bench_stats::attribute_decode(
            wall.mean_ms,
            Some(gpu.mean_ms),
            &per_token_means(&profiled.stage_totals_ms, profiled.token_latencies_ms.len()),
        ),
        _ => flm_common::bench_stats::attribute_decode(
            token_latency.map_or(0.0, |s| s.mean_ms),
            None,
            &per_stage_ms_per_token,
        ),
    };
    let swap = flm_common::probe_host_swap_bytes();
    let loadavg_1m = flm_common::host_os::probe_in_process_loadavg().map(|[one, _, _]| one);
    let total_ram_bytes = Some(crate::rusage::get_total_system_memory_bytes()).filter(|b| *b > 0);
    let noise = flm_common::bench_stats::assess_noise(&flm_common::bench_stats::NoiseInput {
        tokens: phases.measured,
        major_faults: measured.counters_delta.map_or(0, |c| c.major_faults),
        involuntary_ctx_switches: measured
            .counters_delta
            .map_or(0, |c| c.involuntary_ctx_switches),
        swap_used_bytes: swap.map(|s| s.used_bytes),
        total_ram_bytes,
        loadavg_1m,
        logical_cores: std::thread::available_parallelism().map_or(0, std::num::NonZero::get),
        latency_cv: token_latency.map(|s| s.cv),
    });
    DecodeInsights {
        warmup_tokens: phases.warmup,
        measured_tokens: phases.measured,
        profiled_tokens: phases.profiled,
        token_latency,
        profiled_token_latency,
        profiling_overhead_ratio,
        gpu_ms_per_token,
        per_kernel_ms_per_token: per_token_means(&profiled.kernel_sums_ms, profiled.kernel_samples),
        per_stage_ms_per_token,
        attribution,
        window_counters: measured.counters_delta,
        memory: flm_common::probe_process_memory_snapshot(),
        swap,
        loadavg_1m,
        pipeline_compiles,
        noise,
    }
}

fn build_io_identity_validation(
    engine: &Engine,
    stats: &AggregatedResidencyStats,
    tokens: usize,
    io_before: &OsIoSnapshot,
    io_after: &OsIoSnapshot,
    cold_cache: bool,
) -> Option<IoIdentityValidation> {
    let os_read_delta = match (&io_before.read_bytes, &io_after.read_bytes) {
        (Measured::Value(b0), Measured::Value(b1)) => Measured::Value(b1.saturating_sub(*b0)),
        (_, other) => other.clone(),
    };
    let ru_inblock_delta = match (&io_before.ru_inblock_bytes, &io_after.ru_inblock_bytes) {
        (Measured::Value(b0), Measured::Value(b1)) => Measured::Value(b1.saturating_sub(*b0)),
        (_, other) => other.clone(),
    };
    let spec = engine.model.spec();
    let l_moe = spec
        .layers
        .iter()
        .filter(|l| matches!(l.mlp, flm_common::MlpKind::Moe))
        .count();
    match validate_hit_rate_against_os_io(&IoIdentityInput {
        cumulative_h: stats.expert_cache_hit_rate,
        k: engine.model.config.num_experts_per_tok,
        bundle_bytes: spec.expert_bundle_bytes() as u64,
        l_moe,
        decode_tokens: tokens,
        software_bytes_loaded: stats.bytes_streamed,
        os_read_bytes: os_read_delta,
        ru_inblock_bytes: ru_inblock_delta,
        cold_cache,
        tolerance_fraction: 0.25,
    }) {
        Ok(report) => Some(report),
        Err(err) => {
            tracing::debug!(%err, "OS I/O identity validation did not pass or was unavailable");
            None
        }
    }
}

pub(crate) fn run_inference_bench_with_cold_cache(
    engine: &Engine,
    plan: &flm_common::ExecutionPlan,
    prompt_tokens: &[u32],
    phases: DecodePhasePlan,
    cold_cache: bool,
) -> Result<BenchCycleMetrics> {
    let mut session = engine.create_session()?;
    let mut logits = vec![0.0f32; engine.model.config.vocab_size];
    let prompt_len = prompt_tokens.len().max(1);
    let mut tracker = CoActivationTracker::new(&engine.model);
    let mut fallback_residency = init_benchmark_residency(&engine.model, plan.slot_pool_size);

    let gpu_mark = IoMark::now();
    let gpu_ready = !session.force_cpu
        && match session.ensure_gpu_capacity(&engine.model, prompt_len) {
            Ok(_) => true,
            Err(err) => {
                tracing::debug!(error = %err, "ensure_gpu_capacity unavailable; running host bench");
                false
            }
        };
    let prefill_warmup_tokens = if gpu_ready {
        prefill_warmup::warm_prefill_pipelines_and_reset(
            engine,
            &mut session,
            prompt_tokens,
            &mut logits,
            cold_cache,
        )?
    } else {
        0
    };
    let gpu_init = gpu_mark.phase();

    let before_prefill_compiles = prefill_warmup::sample_device_compile_count(engine);
    let prefill_start = Instant::now();
    flm_engine::prefill_with_streamed_mode(
        &engine.model,
        prompt_tokens,
        &mut session,
        Some(engine.prefill_chunk_size),
        engine.streamed_prefill_mode(),
        &mut logits,
    )?;
    let prefill_duration = prefill_start.elapsed();
    let after_prefill_compiles = prefill_warmup::sample_device_compile_count(engine);
    let prefill_ms = prefill_duration.as_secs_f64() * 1000.0;
    let prefill_tok_per_sec = u64_to_f64(match u64::try_from(prompt_len).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u64::MAX,
    }) / prefill_duration.as_secs_f64().max(1e-6);
    let prefill_plan_sample = matmul_plan::sample_prefill_plan(&session);

    let decode_out = run_decode_bench_loop(
        engine,
        plan,
        &mut session,
        &mut logits,
        (phases, cold_cache),
        &mut tracker,
        &mut fallback_residency,
    )?;
    let matmul_plan_telemetry = matmul_plan::assemble_matmul_plan_telemetry(
        prefill_plan_sample,
        matmul_plan::sample_decode_plan(),
        engine.model.context.caps(),
    );

    let tokens = phases.measured;
    let pipeline_compiles = prefill_warmup::build_pipeline_compile_telemetry(
        before_prefill_compiles,
        after_prefill_compiles,
        decode_out.before_measured_compiles,
        decode_out.after_measured_compiles,
        prefill_warmup_tokens,
    );
    let insights = build_decode_insights(phases, &decode_out, pipeline_compiles);
    let measured = decode_out.measured;
    let stats = measured.stats;
    let measured_h = compute_hit_rate_distribution(&measured.token_deltas, stats.resident_or_dense);
    let io_identity = build_io_identity_validation(
        engine,
        &stats,
        tokens,
        &measured.io_before,
        &measured.io_after,
        cold_cache,
    );
    let bytes_per_token = compute_bytes_per_token(stats.bytes_streamed, tokens);

    Ok(BenchCycleMetrics {
        prefill_tok_per_sec,
        decode_tok_per_sec: measured.decode_tok_per_sec,
        prefill_ms,
        decode_ms: measured.decode_ms,
        cache_hits: stats.hits,
        cache_misses: stats.misses,
        cache_evictions: stats.evictions,
        bytes_streamed: stats.bytes_streamed,
        bytes_per_token,
        expert_cache_hit_rate: stats.expert_cache_hit_rate,
        prerouter_hit_rate: stats.prerouter_hit_rate,
        prerouter_overlap_accuracy: stats.prerouter_overlap_accuracy,
        mb_read_per_token: bytes_per_token / BYTES_PER_MIB,
        per_kernel_ms: per_token_means(
            &decode_out.profiled.legacy_kernel_sums_ms,
            decode_out.profiled.kernel_samples,
        ),
        per_stage_ms: measured.stage_totals_ms,
        coactivation_trace: tracker.finalize(),
        resolved_slot_pool_size: stats.resolved_slot_pool_size,
        measured_h,
        io_identity,
        generated_tokens: decode_out.generated_tokens,
        matmul_plan: matmul_plan_telemetry,
        decode_insights: insights,
        gpu_init,
    })
}

fn assemble_benchmark_report(
    engine: &Engine,
    opts: &BenchOptions<'_>,
    plan: &flm_common::ExecutionPlan,
    metrics: BenchCycleMetrics,
    energy: Option<energy::EnergyMeasurement>,
    thermal_pre: Measured<String>,
    thermal_post: Measured<String>,
) -> Result<BenchmarkReport> {
    let peak_rss = get_peak_rss_bytes();
    let t1_fires = engine.model.clip_guard_counter.load(Ordering::Relaxed);
    let provenance = collect_provenance(engine, opts.backend);
    let prerouter_active = !opts.no_prerouter && engine.model.has_prerouter();
    let operating_point = resolve_operating_point_for_engine(
        engine,
        plan,
        Some(metrics.resolved_slot_pool_size),
        prerouter_active,
        metrics.measured_h.clone(),
    );
    let warmup_count = match u32::try_from(opts.warmup_tokens) {
        Ok(c) => c,
        Err(err) => {
            tracing::debug!(error = %err, warmup = opts.warmup_tokens, "Warmup token count overflowed u32; clamping to u32::MAX");
            u32::MAX
        }
    };
    let sampling = SamplingPlan {
        warmup_count,
        sample_count: match u32::try_from(opts.tokens.max(1)) {
            Ok(c) => c,
            Err(err) => {
                tracing::debug!(error = %err, tokens = opts.tokens, "Benchmark token count overflowed u32; defaulting to 1");
                1
            }
        },
        sample_unit: "decode-token".to_owned(),
        headline_statistic: Statistic::Median,
    };
    let mpr = collect_mpr(
        engine,
        opts.backend,
        opts.model_dir,
        operating_point.clone(),
        sampling,
        thermal_pre,
        thermal_post,
    );
    let peak_gpu_allocated_bytes = if opts.backend == crate::backend::BackendKind::Cpu
        || (opts.backend == crate::backend::BackendKind::Auto
            && engine.model.context.name() == "cpu")
    {
        0
    } else {
        engine
            .model
            .context
            .memory_usage()
            .ok_or_else(|| {
                flm_common::Error::Compute(
                    "compute backend does not report device memory accounting; peak GPU allocation is required by the benchmark report".to_owned(),
                )
            })?
            .peak_allocated_bytes
    };

    Ok(BenchmarkReport {
        provenance,
        mpr,
        execution_class: operating_point.execution_class,
        host_tier: operating_point.host_tier,
        slot_pool_size: operating_point.slot_pool_size as usize,
        prefetch_depth: operating_point.prefetch_depth.map_or(0, |d| d as usize),
        kv_budget_bytes: plan.kv_budget_bytes,
        operating_point,
        measured_h: metrics.measured_h,
        io_identity: metrics.io_identity,
        prefill_tok_per_sec: metrics.prefill_tok_per_sec,
        decode_tok_per_sec: metrics.decode_tok_per_sec,
        prefill_latency_ms: metrics.prefill_ms,
        decode_latency_ms: metrics.decode_ms,
        peak_host_rss_bytes: peak_rss,
        peak_gpu_allocated_bytes,
        cache_hits: metrics.cache_hits,
        cache_misses: metrics.cache_misses,
        cache_evictions: metrics.cache_evictions,
        bytes_streamed: metrics.bytes_streamed,
        bytes_per_token: metrics.bytes_per_token,
        expert_cache_hit_rate: metrics.expert_cache_hit_rate,
        prerouter_hit_rate: metrics.prerouter_hit_rate,
        prerouter_overlap_accuracy: metrics.prerouter_overlap_accuracy,
        mb_read_per_token: metrics.mb_read_per_token,
        per_kernel_ms: metrics.per_kernel_ms,
        per_stage_ms: metrics.per_stage_ms,
        t1_clip_guard_fires: t1_fires,
        coactivation: metrics.coactivation_trace.map(|t| t.summary),
        energy: energy.unwrap_or_else(|| energy::EnergyMeasurement {
            source: energy::EnergySensorSource::UnavailableOnHost {
                reason: "Uninitialized".to_owned(),
            },
            total_joules: None,
            joules_per_token: None,
            avg_watts: None,
        }),
        matmul_plan: metrics.matmul_plan,
        decode_insights: Some(metrics.decode_insights),
        load_insights: None,
    })
}

/// Run inference throughput and resource benchmark with optional baseline comparison and publishing.
///
/// # Errors
/// Returns an error if the model fails to load, configuration is missing, or benchmarking fails.
pub fn run_bench_with_options(opts: &BenchOptions<'_>) -> Result<BenchmarkReport> {
    if super::inkling_cmd::is_inkling_model(opts.model_dir) {
        return super::inkling_cmd::run_inkling_benchmark(opts);
    }
    let page_cache = probe_model_page_cache(opts.model_dir, opts.drop_page_cache);
    let load_mark = IoMark::now();
    let mut engine = crate::backend::load_engine_with_slots_and_ondemand(
        opts.model_dir,
        opts.arch,
        opts.backend,
        opts.no_prerouter,
        opts.slots,
        opts.prefill_ondemand,
    )?;
    let engine_load = load_mark.phase();
    if let Some(mode) = opts.stream_mode {
        engine.stream_options.mode = mode;
    }
    let plan = crate::backend::derive_execution_plan_for_engine(&engine, opts.slots)?;
    let prompt_tokens = load_bench_prompt_tokens(&engine, opts.prompt)?;
    let prompt_len = prompt_tokens.len().max(1);

    let thermal_pre = probe_thermal_state();
    let monitor = energy::EnergyMonitor::new();
    let metrics = run_inference_bench_with_cold_cache(
        &engine,
        &plan,
        &prompt_tokens,
        DecodePhasePlan {
            warmup: opts.warmup_tokens,
            measured: opts.tokens,
            profiled: opts.profile_tokens,
        },
        opts.cold_cache,
    )?;
    let energy = monitor.finish(opts.tokens);
    let thermal_post = probe_thermal_state();

    persist_bench_trace_artifacts(&metrics)?;
    let load_insights = build_load_insights(
        &page_cache,
        opts.drop_page_cache,
        engine_load,
        metrics.gpu_init,
    );
    let mut report = assemble_benchmark_report(
        &engine,
        opts,
        &plan,
        metrics,
        energy,
        thermal_pre,
        thermal_post,
    )?;
    report.load_insights = Some(load_insights);

    if let Some(baseline_path) = opts.generate_baseline {
        save_baseline_report(&report, baseline_path)?;
    }

    let comparison_table = resolve_baseline_table(opts, &report)?;
    if let (Some(table), Some(out_path)) = (&comparison_table, opts.output_markdown) {
        publish_comparison_markdown(table, out_path)?;
    }

    if let Some(community_path) = opts.community_json {
        let community_report =
            CommunityBenchReport::from_benchmark_report(&report, opts, prompt_len);
        emit_community_bench_json(community_path, &community_report)?;
    }

    if opts.json_output {
        crate::out_json!(&report);
    } else if opts.community_json != Some(Path::new(COMMUNITY_JSON_STDOUT_SENTINEL)) {
        print_benchmark_table(&report, opts.model_dir, prompt_len, opts.tokens);
        if let Some(table) = &comparison_table {
            crate::out_println!("{}", table.to_terminal());
        }
    }

    if std::env::var(multi_prompt_verify::ENV_VERIFY_MULTI_PROMPT).is_ok_and(|v| v == "1") {
        multi_prompt_verify::run_multi_prompt_caching_verify(engine)?;
    }

    Ok(report)
}

/// Generate a measured benchmark baseline report and write it to the specified path.
///
/// Runs a full measured benchmark on available device/hardware with real provenance collection,
/// and writes the provenanced baseline JSON report to `baseline_path`.
///
/// # Errors
/// Returns an error if the model fails to load, benchmarking fails, or baseline serialization fails.
pub fn generate_baseline(opts: &BenchOptions<'_>, baseline_path: &Path) -> Result<BenchmarkReport> {
    let mut options = opts.clone();
    options.generate_baseline = Some(baseline_path);
    run_bench_with_options(&options)
}

/// Run inference throughput and resource benchmark.
///
/// # Errors
/// Returns an error if the model fails to load, configuration is missing, or benchmarking fails.
pub fn run_bench(
    model_dir: &Path,
    tokens: usize,
    prompt: Option<&str>,
    json_output: bool,
) -> Result<BenchmarkReport> {
    run_bench_with_options(&BenchOptions {
        model_dir,
        arch: None,
        tokens,
        warmup_tokens: DEFAULT_BENCH_WARMUP_TOKENS,
        profile_tokens: DEFAULT_BENCH_PROFILED_TOKENS,
        drop_page_cache: false,
        prompt,
        json_output,
        baseline_path: None,
        output_markdown: None,
        generate_baseline: None,
        community_json: None,
        backend: crate::backend::BackendKind::default(),
        no_prerouter: false,
        slots: None,
        cold_cache: false,
        stream_mode: None,
        prefill_ondemand: false,
    })
}

#[cfg(test)]
mod tests;
