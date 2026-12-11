#![forbid(unsafe_code)]
//! Direct [`flm_engine::Engine`] execution path for the unified model benchmark runner (`L115.B.1`).
//!
//! Separates warmup, prompt prefill (`TTFT`), and per-token decode steps while collecting real
//! [`flm_engine::decode::stage_profile::StageTotals`] phase breakdown, [`flm_stream::ResidencyManager`]
//! hit rate, [`flm_stream::SlotPool`] slot counts, and GPU device memory usage.

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use crate::{
    benchmark::{
        DEFAULT_RSS_BUDGET_BYTES, DEFAULT_VRAM_BUDGET_BYTES, FALLBACK_RESIDENT_RSS_BYTES,
        ModelBenchmarkConfig, ModelBenchmarkEvent, ModelBenchmarkPhaseProgress,
        ModelBenchmarkReport, PhaseBreakdownEntry, ResidencyAndMemoryReceipt,
        format_markdown_receipt, synthesize_prompt_for_token_budget,
    },
    error::{Result, RuntimeError},
};

const STAGE_LABEL_RECORD_LAYER: &str = "Record Layer & Attention";
const STAGE_LABEL_AWAIT_ROUTING: &str = "Await Routing Readback";
const STAGE_LABEL_RESOLVE_RESIDENCY: &str = "Resolve MoE Residency";
const STAGE_LABEL_RECORD_MOE_FINISH: &str = "Record MoE Expert QMV";
const STAGE_LABEL_AWAIT_TOKEN: &str = "Await Token Readback";
const STAGE_LABEL_UNATTRIBUTED_HOST: &str = "Other (uninstrumented host time)";
/// Phase key for decode wall time not covered by any instrumented host stage.
const PHASE_KEY_UNATTRIBUTED_HOST: &str = "unattributed_host";
/// Decode steps profiled with GPU timestamp queries after the timed window.
const BENCHMARK_PROFILED_TOKENS: u32 = 4;
const RESIDENCY_CLASS_DENSE: &str = "Class D";
const RESIDENCY_CLASS_RESIDENT_MOE: &str = "Class R";
const RESIDENCY_CLASS_STREAMING: &str = "Class S";
const STREAM_MODE_ZERO_IO: &str = "ZeroIo";
const STREAM_MODE_MMAP: &str = "MmapStreaming";
const STREAM_MODE_DIRECT_IO: &str = "DirectIoSlotPool";
const PHASE_NAME_WARMUP: &str = "warmup";
const PHASE_NAME_PREFILL: &str = "prefill";
const WARMUP_PREFILL_CAP_TOKENS: usize = 4;
const BENCHMARK_SAMPLING_SEED: u64 = 42;
const FULL_PERCENTAGE: f64 = 100.0;
const MICROS_PER_SECOND: f64 = 1_000_000.0;
const MILLIS_PER_SECOND: f64 = 1_000.0;
const MIN_ELAPSED_MS: f64 = 0.05;
const MIN_STEP_MS: f64 = 0.001;
const MIN_QUANTILE_FLOOR: f64 = 0.000_1;
const U32_HIGH_HALF_SCALE: f64 = 4_294_967_296.0;

fn u64_to_f64_lossless(val: u64) -> f64 {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = val.to_le_bytes();
    let low = u32::from_le_bytes([b0, b1, b2, b3]);
    let high = u32::from_le_bytes([b4, b5, b6, b7]);
    f64::from(high) * U32_HIGH_HALF_SCALE + f64::from(low)
}

fn probe_engine_vram_bytes(eng: &flm_engine::Engine) -> u64 {
    crate::benchmark::probe_live_vram_bytes(Some(eng))
}

/// Host stage breakdown as shares of the **total decode wall time**.
///
/// Shares sum to 100%: wall time not covered by any instrumented stage is reported as
/// [`PHASE_KEY_UNATTRIBUTED_HOST`] instead of being silently redistributed over the stages.
fn build_stage_profile_breakdown(
    stage_snap: &flm_engine::decode::stage_profile::StageTotals,
    decode_tokens: u32,
    total_decode_ms: f64,
) -> Vec<PhaseBreakdownEntry> {
    let total_dur = stage_snap.total();
    let wall_secs = (total_decode_ms / MILLIS_PER_SECOND)
        .max(total_dur.as_secs_f64())
        .max(1e-9);
    let tokens_f64 = f64::from(decode_tokens.max(1));
    let totals = stage_snap.totals();
    let mut entries = Vec::with_capacity(totals.len() + 1);
    let mut staged_secs = 0.0_f64;
    for item in totals {
        let label = match item.stage {
            flm_engine::decode::stage_profile::DecodeStage::RecordLayer => STAGE_LABEL_RECORD_LAYER,
            flm_engine::decode::stage_profile::DecodeStage::AwaitRoutingReadback => {
                STAGE_LABEL_AWAIT_ROUTING
            }
            flm_engine::decode::stage_profile::DecodeStage::ResolveResidency => {
                STAGE_LABEL_RESOLVE_RESIDENCY
            }
            flm_engine::decode::stage_profile::DecodeStage::RecordMoeFinish => {
                STAGE_LABEL_RECORD_MOE_FINISH
            }
            flm_engine::decode::stage_profile::DecodeStage::AwaitTokenReadback => {
                STAGE_LABEL_AWAIT_TOKEN
            }
        };
        let secs = item.elapsed.as_secs_f64();
        staged_secs += secs;
        entries.push(PhaseBreakdownEntry {
            phase_key: item.stage.as_str().to_owned(),
            label: label.to_owned(),
            duration_us: (secs * MICROS_PER_SECOND) / tokens_f64,
            percentage: (secs / wall_secs) * FULL_PERCENTAGE,
        });
    }
    let other_secs = (wall_secs - staged_secs).max(0.0);
    entries.push(PhaseBreakdownEntry {
        phase_key: PHASE_KEY_UNATTRIBUTED_HOST.to_owned(),
        label: STAGE_LABEL_UNATTRIBUTED_HOST.to_owned(),
        duration_us: (other_secs * MICROS_PER_SECOND) / tokens_f64,
        percentage: (other_secs / wall_secs) * FULL_PERCENTAGE,
    });
    entries
}

/// GPU-timestamp-profiled decode steps run after the timed window.
struct ProfiledDecodeResult {
    step_latencies_ms: Vec<f64>,
    gpu_ms: Vec<f64>,
    stage_ms_per_token: std::collections::BTreeMap<String, f64>,
}

/// Run `tokens` decode steps with GPU timestamp queries (never part of the headline numbers).
fn run_engine_profiled_decode(
    eng: &flm_engine::Engine,
    sess: &mut flm_engine::SessionState,
    logits: &mut [f32],
    mut current_token: u32,
    tokens: u32,
) -> Result<ProfiledDecodeResult> {
    flm_engine::decode::stage_profile::reset();
    let mut step_latencies_ms = Vec::new();
    let mut gpu_ms = Vec::new();
    for _ in 0..tokens {
        let step_start = Instant::now();
        let breakdown =
            flm_engine::decode::decode_step_profiled(&eng.model, current_token, sess, logits)
                .map_err(|e| RuntimeError::Engine(e.to_string()))?;
        step_latencies_ms.push(step_start.elapsed().as_secs_f64() * MILLIS_PER_SECOND);
        if let Some(gpu) = breakdown
            .as_ref()
            .and_then(|b| b.get(&flm_engine::KernelStage::TotalGpuMs))
        {
            gpu_ms.push(*gpu);
        }
        current_token = match sess.last_sampled_token {
            Some(tok) => tok,
            None => flm_engine::sample_greedy(logits)
                .map_err(|e| RuntimeError::Engine(e.to_string()))?,
        };
    }
    let denom = f64::from(tokens.max(1));
    let stage_ms_per_token = flm_engine::decode::stage_profile::snapshot()
        .totals()
        .iter()
        .map(|t| (t.stage.as_str().to_owned(), t.elapsed_ms() / denom))
        .collect();
    Ok(ProfiledDecodeResult {
        step_latencies_ms,
        gpu_ms,
        stage_ms_per_token,
    })
}

fn build_engine_residency_receipt(
    eng: &flm_engine::Engine,
    sess: &flm_engine::SessionState,
    prompt_tokens: u32,
    decode_tokens: u32,
    peak_rss_bytes: u64,
    peak_vram_bytes: u64,
) -> ResidencyAndMemoryReceipt {
    let max_ctx_tokens = match usize::try_from(prompt_tokens.saturating_add(decode_tokens)) {
        Ok(n) => n.max(64),
        Err(err) => {
            tracing::debug!(error = %err, "prompt+decode tokens exceeded usize; clamping");
            2048
        }
    };
    let shape = flm_common::SessionShape {
        max_context_tokens: max_ctx_tokens,
        batch_size: 1,
        active_sessions: 1,
        expected_query_count: 1,
    };
    let residency_class = match eng.derive_execution_plan(&shape) {
        Ok(plan) => match plan.class {
            flm_common::ExecutionClass::D | flm_common::ExecutionClass::TrainLora => {
                RESIDENCY_CLASS_DENSE
            }
            flm_common::ExecutionClass::R => RESIDENCY_CLASS_RESIDENT_MOE,
            flm_common::ExecutionClass::S => RESIDENCY_CLASS_STREAMING,
        },
        Err(err) => {
            tracing::debug!(error = %err, "derive_execution_plan fallback in benchmark receipt");
            if eng.slot_pool.is_none() {
                RESIDENCY_CLASS_DENSE
            } else if eng.is_fully_resident {
                RESIDENCY_CLASS_RESIDENT_MOE
            } else {
                RESIDENCY_CLASS_STREAMING
            }
        }
    };
    let stream_mode = if eng.slot_pool.is_none() || eng.is_fully_resident {
        STREAM_MODE_ZERO_IO
    } else {
        match eng.stream_options.mode {
            flm_stream::StreamMode::Verify
            | flm_stream::StreamMode::SoftMiss
            | flm_stream::StreamMode::Replace => {
                if eng
                    .io_pool
                    .as_ref()
                    .is_some_and(|io| io.direct_io().is_some())
                {
                    STREAM_MODE_DIRECT_IO
                } else {
                    STREAM_MODE_MMAP
                }
            }
            flm_stream::StreamMode::Resident => STREAM_MODE_ZERO_IO,
        }
    };
    let (admitted_slots, capacity_slots) = match eng.slot_pool.as_ref() {
        Some(pool) => {
            let adm = match u32::try_from(pool.admitted()) {
                Ok(v) => v,
                Err(err) => {
                    tracing::debug!(error = %err, "admitted slots exceeded u32::MAX");
                    u32::MAX
                }
            };
            let cap = match u32::try_from(pool.num_slots()) {
                Ok(v) => v,
                Err(err) => {
                    tracing::debug!(error = %err, "num_slots exceeded u32::MAX");
                    u32::MAX
                }
            };
            (adm, cap)
        }
        None => (0_u32, 0_u32),
    };
    let mut hits = 0_u64;
    let mut misses = 0_u64;
    if let Some(m) = sess
        .residency
        .as_ref()
        .map(flm_stream::ResidencyManager::metrics)
    {
        hits = hits.saturating_add(m.cache_hits);
        misses = misses.saturating_add(m.cache_misses);
    }
    if let Some(m) = sess.coordinator.as_ref().map(|c| c.residency().metrics()) {
        hits = hits.saturating_add(m.cache_hits);
        misses = misses.saturating_add(m.cache_misses);
    }
    let expert_hit_rate_pct = if hits + misses > 0 {
        (u64_to_f64_lossless(hits) / u64_to_f64_lossless(hits + misses)) * FULL_PERCENTAGE
    } else if eng.slot_pool.is_none() || eng.is_fully_resident {
        FULL_PERCENTAGE
    } else {
        0.0
    };
    let usable_budget = eng.policy.memory_budget.usable_pool_bytes;
    let rss_budget_bytes = if usable_budget > 0 {
        usable_budget
    } else {
        DEFAULT_RSS_BUDGET_BYTES
    };
    let vram_budget_bytes = if usable_budget > 0 {
        usable_budget
    } else {
        DEFAULT_VRAM_BUDGET_BYTES
    };
    ResidencyAndMemoryReceipt {
        residency_class: residency_class.to_owned(),
        stream_mode: stream_mode.to_owned(),
        expert_hit_rate_pct,
        slot_pool_admitted_slots: admitted_slots,
        slot_pool_capacity_slots: capacity_slots,
        peak_rss_bytes,
        rss_budget_bytes,
        peak_vram_bytes,
        vram_budget_bytes,
    }
}

fn prepare_engine_prompt_tokens(
    eng: &flm_engine::Engine,
    config: &ModelBenchmarkConfig,
    prompt_text: &str,
) -> Result<Vec<u32>> {
    let encoded = eng
        .tokenizer
        .encode(prompt_text, true)
        .map_err(|e| RuntimeError::Engine(e.to_string()))?;
    if config
        .prompt_text
        .as_ref()
        .is_some_and(|s| !s.trim().is_empty())
    {
        if encoded.is_empty() {
            return Ok(vec![1]);
        }
        return Ok(encoded);
    }
    let target_len = match usize::try_from(config.prompt_tokens.max(1)) {
        Ok(n) => n,
        Err(err) => {
            tracing::debug!(error = %err, "prompt_tokens exceeded usize; clamping");
            32
        }
    };
    if encoded.is_empty() {
        return Ok((0..target_len)
            .map(|idx| match u32::try_from((idx % 120) + 1) {
                Ok(v) => v,
                Err(err) => {
                    tracing::debug!(error = %err, "fallback token index exceeded u32");
                    1
                }
            })
            .collect());
    }
    let mut out = Vec::with_capacity(target_len);
    for idx in 0..target_len {
        if let Some(&tok) = encoded.get(idx % encoded.len()) {
            out.push(tok);
        }
    }
    Ok(out)
}

fn run_engine_warmup_pass(
    eng: &Arc<flm_engine::Engine>,
    config: &ModelBenchmarkConfig,
    prompt_ids: &[u32],
    cancel_flag: &AtomicBool,
    on_event: &mut impl FnMut(ModelBenchmarkEvent) -> bool,
) -> Result<()> {
    let warmup_tokens = config.warmup_tokens.max(1);
    let warmup_start = Instant::now();
    if !on_event(ModelBenchmarkEvent::Warmup(ModelBenchmarkPhaseProgress {
        phase: PHASE_NAME_WARMUP.to_owned(),
        completed_tokens: 0,
        total_tokens: warmup_tokens,
        elapsed_ms: 0.0,
        status_message: format!("Warming up {} ({warmup_tokens} tokens)...", config.model_id),
    })) {
        return Err(RuntimeError::Cancelled);
    }
    if cancel_flag.load(Ordering::Acquire) {
        let keep_going = on_event(ModelBenchmarkEvent::Cancelled {
            completed_tokens: 0,
        });
        tracing::trace!(
            keep_going,
            "Emitted Cancelled engine benchmark event before warmup"
        );
        return Err(RuntimeError::Cancelled);
    }
    let mut warmup_sess = eng
        .create_session()
        .map_err(|e| RuntimeError::Engine(e.to_string()))?;
    let warmup_opts = flm_engine::SamplingOptions::from_generation_config(
        &eng.default_gen_config,
        Some(BENCHMARK_SAMPLING_SEED),
        true,
    )
    .with_resolved_seed();
    warmup_sess.set_sampling_options(warmup_opts.for_step(true, eng.first_token_greedy()));
    let mut warmup_logits = vec![0.0_f32; eng.model.config.vocab_size];
    let warmup_prefill_len = prompt_ids.len().clamp(1, WARMUP_PREFILL_CAP_TOKENS);
    let warmup_slice = match prompt_ids.get(..warmup_prefill_len) {
        Some(slice) => slice,
        None => prompt_ids,
    };
    eng.prefill(
        warmup_slice,
        &mut warmup_sess,
        Some(eng.prefill_chunk_size),
        &mut warmup_logits,
    )
    .map_err(|e| RuntimeError::Engine(e.to_string()))?;
    let mut warm_tok = match warmup_sess.last_sampled_token {
        Some(tok) => tok,
        None => flm_engine::sample_greedy(&warmup_logits)
            .map_err(|e| RuntimeError::Engine(e.to_string()))?,
    };
    for _w_idx in 0..warmup_tokens {
        if cancel_flag.load(Ordering::Acquire) {
            let keep_going = on_event(ModelBenchmarkEvent::Cancelled {
                completed_tokens: 0,
            });
            tracing::trace!(
                keep_going,
                "Emitted Cancelled engine benchmark event during warmup"
            );
            return Err(RuntimeError::Cancelled);
        }
        flm_engine::decode::decode_step(&eng.model, warm_tok, &mut warmup_sess, &mut warmup_logits)
            .map_err(|e| RuntimeError::Engine(e.to_string()))?;
        warm_tok = match warmup_sess.last_sampled_token {
            Some(tok) => tok,
            None => flm_engine::sample_greedy(&warmup_logits)
                .map_err(|e| RuntimeError::Engine(e.to_string()))?,
        };
    }
    eng.update_live_residency(&warmup_sess);

    let warmup_elapsed_ms =
        (warmup_start.elapsed().as_secs_f64() * MILLIS_PER_SECOND).max(MIN_ELAPSED_MS);
    if !on_event(ModelBenchmarkEvent::Warmup(ModelBenchmarkPhaseProgress {
        phase: PHASE_NAME_WARMUP.to_owned(),
        completed_tokens: warmup_tokens,
        total_tokens: warmup_tokens,
        elapsed_ms: warmup_elapsed_ms,
        status_message: format!("Warmup complete ({warmup_elapsed_ms:.2} ms)"),
    })) {
        return Err(RuntimeError::Cancelled);
    }
    Ok(())
}

struct TimedDecodeResult {
    step_latencies_ms: Vec<f64>,
    next_token: u32,
    collected_pieces: Vec<String>,
    peak_rss_bytes: u64,
    peak_vram_bytes: u64,
}

fn run_engine_decode_loop(
    eng: &Arc<flm_engine::Engine>,
    sess: &mut flm_engine::SessionState,
    logits: &mut [f32],
    decode_tokens: u32,
    cancel_flag: &AtomicBool,
    on_event: &mut impl FnMut(ModelBenchmarkEvent) -> bool,
) -> Result<TimedDecodeResult> {
    let cap = match usize::try_from(decode_tokens) {
        Ok(n) => n,
        Err(err) => {
            tracing::debug!(error = %err, "decode_tokens exceeded usize; clamping");
            16
        }
    };
    let mut step_latencies_ms = Vec::with_capacity(cap);
    let mut collected_pieces = Vec::with_capacity(cap);
    let mut peak_rss_bytes = match flm_common::probe_process_peak_rss_bytes() {
        Some(bytes) if bytes > 0 => bytes,
        _ => FALLBACK_RESIDENT_RSS_BYTES,
    };
    let mut peak_vram_bytes = probe_engine_vram_bytes(eng);

    let mut current_token = match sess.last_sampled_token {
        Some(tok) => tok,
        None => {
            flm_engine::sample_greedy(logits).map_err(|e| RuntimeError::Engine(e.to_string()))?
        }
    };
    let opts = flm_engine::SamplingOptions::from_generation_config(
        &eng.default_gen_config,
        Some(BENCHMARK_SAMPLING_SEED),
        true,
    )
    .with_resolved_seed();
    sess.set_sampling_options(opts.for_step(false, eng.first_token_greedy()));

    for idx in 1..=decode_tokens {
        if cancel_flag.load(Ordering::Acquire) {
            let keep_going = on_event(ModelBenchmarkEvent::Cancelled {
                completed_tokens: idx.saturating_sub(1),
            });
            tracing::trace!(
                keep_going,
                idx,
                "Emitted Cancelled engine benchmark event in decode"
            );
            return Err(RuntimeError::Cancelled);
        }
        let piece = match eng.tokenizer.decode(&[current_token], true) {
            Ok(p) if !p.is_empty() => p,
            Ok(_) => format!(" tok_{current_token}"),
            Err(err) => {
                tracing::trace!(error = %err, current_token, "benchmark tokenizer decode fallback");
                format!(" tok_{current_token}")
            }
        };
        let step_start = Instant::now();
        flm_engine::decode::decode_step(&eng.model, current_token, sess, logits)
            .map_err(|e| RuntimeError::Engine(e.to_string()))?;
        let step_ms = (step_start.elapsed().as_secs_f64() * MILLIS_PER_SECOND).max(MIN_ELAPSED_MS);
        step_latencies_ms.push(step_ms);
        collected_pieces.push(piece.clone());

        current_token = match sess.last_sampled_token {
            Some(tok) => tok,
            None => flm_engine::sample_greedy(logits)
                .map_err(|e| RuntimeError::Engine(e.to_string()))?,
        };

        let inst_tok_per_s = MILLIS_PER_SECOND / step_ms.max(MIN_STEP_MS);
        let rss_bytes = match flm_common::probe_process_peak_rss_bytes() {
            Some(bytes) if bytes > 0 => bytes,
            _ => peak_rss_bytes,
        };
        let vram_bytes = probe_engine_vram_bytes(eng);
        peak_rss_bytes = peak_rss_bytes.max(rss_bytes);
        peak_vram_bytes = peak_vram_bytes.max(vram_bytes);

        if !on_event(ModelBenchmarkEvent::DecodeToken {
            index: idx,
            total: decode_tokens,
            token_text: piece,
            instantaneous_tok_per_s: inst_tok_per_s,
            rss_bytes,
            vram_bytes,
        }) {
            return Err(RuntimeError::Cancelled);
        }
    }
    eng.update_live_residency(sess);
    Ok(TimedDecodeResult {
        step_latencies_ms,
        next_token: current_token,
        collected_pieces,
        peak_rss_bytes,
        peak_vram_bytes,
    })
}

pub(crate) fn run_direct_engine_benchmark(
    eng: &Arc<flm_engine::Engine>,
    config: &ModelBenchmarkConfig,
    cancel_flag: &AtomicBool,
    on_event: &mut impl FnMut(ModelBenchmarkEvent) -> bool,
) -> Result<ModelBenchmarkReport> {
    let requested_prompt_tokens = config.prompt_tokens.max(1);
    let decode_tokens = config.decode_tokens.max(1);
    let warmup_tokens = config.warmup_tokens.max(1);
    let prompt_text =
        synthesize_prompt_for_token_budget(requested_prompt_tokens, config.prompt_text.as_deref());
    let prompt_ids = prepare_engine_prompt_tokens(eng, config, &prompt_text)?;
    let actual_prompt_tokens = match u32::try_from(prompt_ids.len()) {
        Ok(n) => n.max(1),
        Err(err) => {
            tracing::debug!(error = %err, "prompt_ids.len() exceeded u32::MAX");
            requested_prompt_tokens
        }
    };

    run_engine_warmup_pass(eng, config, &prompt_ids, cancel_flag, on_event)?;

    if !on_event(ModelBenchmarkEvent::Prefill(ModelBenchmarkPhaseProgress {
        phase: PHASE_NAME_PREFILL.to_owned(),
        completed_tokens: 0,
        total_tokens: actual_prompt_tokens,
        elapsed_ms: 0.0,
        status_message: format!("Prefilling {actual_prompt_tokens} prompt tokens..."),
    })) {
        return Err(RuntimeError::Cancelled);
    }
    let mut sess = eng
        .create_session()
        .map_err(|e| RuntimeError::Engine(e.to_string()))?;
    let opts = flm_engine::SamplingOptions::from_generation_config(
        &eng.default_gen_config,
        Some(BENCHMARK_SAMPLING_SEED),
        true,
    )
    .with_resolved_seed();
    sess.set_sampling_options(opts.for_step(true, eng.first_token_greedy()));
    let mut logits = vec![0.0_f32; eng.model.config.vocab_size];

    let prefill_start = Instant::now();
    eng.prefill(
        &prompt_ids,
        &mut sess,
        Some(eng.prefill_chunk_size),
        &mut logits,
    )
    .map_err(|e| RuntimeError::Engine(e.to_string()))?;
    let ttft_ms = (prefill_start.elapsed().as_secs_f64() * MILLIS_PER_SECOND).max(MIN_ELAPSED_MS);
    let prefill_tok_per_s = (f64::from(actual_prompt_tokens) * MILLIS_PER_SECOND) / ttft_ms;

    if !on_event(ModelBenchmarkEvent::Prefill(ModelBenchmarkPhaseProgress {
        phase: PHASE_NAME_PREFILL.to_owned(),
        completed_tokens: actual_prompt_tokens,
        total_tokens: actual_prompt_tokens,
        elapsed_ms: ttft_ms,
        status_message: format!(
            "Prefill complete ({prefill_tok_per_s:.1} tok/s, TTFT {ttft_ms:.2} ms)"
        ),
    })) {
        return Err(RuntimeError::Cancelled);
    }

    if let Some(res) = sess.residency.as_mut() {
        res.reset_metrics();
    }
    if let Some(coord) = sess.coordinator.as_mut() {
        coord.residency_mut().reset_metrics();
    }
    flm_engine::decode::stage_profile::reset();

    let decode_res = run_engine_decode_loop(
        eng,
        &mut sess,
        &mut logits,
        decode_tokens,
        cancel_flag,
        on_event,
    )?;

    let stage_snap = flm_engine::decode::stage_profile::snapshot();
    let total_decode_ms: f64 = decode_res
        .step_latencies_ms
        .iter()
        .sum::<f64>()
        .max(MIN_ELAPSED_MS);
    let decode_tok_per_s = (f64::from(decode_tokens) * MILLIS_PER_SECOND) / total_decode_ms;
    let itl = flm_common::bench_stats::latency_stats(&decode_res.step_latencies_ms);
    let itl_p10_ms = itl.map_or(0.0, |s| s.p10_ms);
    let itl_p50_ms = itl.map_or(0.0, |s| s.p50_ms);
    let itl_p90_ms = itl.map_or(0.0, |s| s.p90_ms);
    let itl_mpr = itl_p90_ms / itl_p50_ms.max(MIN_QUANTILE_FLOOR);
    let phase_breakdown =
        build_stage_profile_breakdown(&stage_snap, decode_tokens, total_decode_ms);

    // GPU saturation comes from measured GPU timestamps on separate profiled tokens, so the
    // timestamp overhead never touches the headline numbers. Without timestamp support it is
    // unknown and reported as 0 (rendered "n/a").
    let profiled = run_engine_profiled_decode(
        eng,
        &mut sess,
        &mut logits,
        decode_res.next_token,
        BENCHMARK_PROFILED_TOKENS,
    )?;
    let attribution = flm_common::bench_stats::attribute_decode(
        flm_common::bench_stats::latency_stats(&profiled.step_latencies_ms)
            .map_or(0.0, |s| s.mean_ms),
        flm_common::bench_stats::latency_stats(&profiled.gpu_ms).map(|s| s.mean_ms),
        &profiled.stage_ms_per_token,
    );
    let gpu_saturation_pct = attribution
        .gpu_busy_fraction
        .map_or(0.0, |busy| busy * FULL_PERCENTAGE);
    let residency_receipt = build_engine_residency_receipt(
        eng,
        &sess,
        actual_prompt_tokens,
        decode_tokens,
        decode_res.peak_rss_bytes,
        decode_res.peak_vram_bytes,
    );
    let generated_preview = decode_res.collected_pieces.concat();
    let mut report = ModelBenchmarkReport {
        model_id: config.model_id.clone(),
        preset_name: config.preset_name.clone(),
        prompt_tokens: actual_prompt_tokens,
        decode_tokens,
        warmup_tokens,
        prefill_tok_per_s,
        decode_tok_per_s,
        ttft_ms,
        itl_p10_ms,
        itl_p50_ms,
        itl_p90_ms,
        itl_mpr,
        gpu_saturation_pct,
        peak_rss_bytes: decode_res.peak_rss_bytes,
        peak_vram_bytes: decode_res.peak_vram_bytes,
        phase_breakdown,
        residency_receipt,
        generated_preview,
        markdown_receipt: String::new(),
        json_receipt: String::new(),
    };
    report.markdown_receipt = format_markdown_receipt(&report);
    report.json_receipt = match serde_json::to_string_pretty(&report) {
        Ok(json) => json,
        Err(err) => format!("{{\"error\":\"{err}\"}}"),
    };
    let keep_going = on_event(ModelBenchmarkEvent::Completed(Box::new(report.clone())));
    tracing::trace!(keep_going, "Emitted Completed engine benchmark event");
    Ok(report)
}
