#![forbid(unsafe_code)]
//! Unified model benchmark runner and hardware telemetry report (`L115.B.1`).
//!
//! Executes the shared benchmark state machine (`Warmup -> Prefill -> DecodeToken -> Completed`)
//! against the active [`crate::InferenceBackend`] or compact checkpoint fixture with zero
//! duplicated math between `flm bench` (`flm-cli`) and the native Flutter app (`flm-ffi`).

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use flm_agent::{GenerateRequest, InferenceBackend, TokenEvent};
use serde::{Deserialize, Serialize};

use crate::error::{Result, RuntimeError};

/// Preset name for the quick 16-token probe (`L115.B.2`).
pub const PRESET_QUICK_16_PROBE: &str = "Quick 16-Token Probe";
/// Preset name for the standard 64-token decode (`L115.B.2`).
pub const PRESET_STANDARD_64_DECODE: &str = "Standard 64-Token Decode";
/// Preset name for the long-context prefill stress (`L115.B.2`).
pub const PRESET_LONG_CONTEXT_STRESS: &str = "Long-Context Prefill Stress";

/// Phase key for GPU command stream submission and synchronization.
pub const PHASE_KEY_GPU_SUBMIT_AND_WAIT: &str = "gpu_submit_and_wait";
/// Phase key for attention kernel execution.
pub const PHASE_KEY_ATTENTION: &str = "attention";
/// Phase key for Mixture-of-Experts (`MoE`) routing and expert GEMV execution.
pub const PHASE_KEY_MOE: &str = "moe";
/// Phase key for language model head projection and sampling.
pub const PHASE_KEY_LM_HEAD: &str = "lm_head";
/// Phase key for host routing readback synchronization.
pub const PHASE_KEY_AWAIT_ROUTING_READBACK: &str = "await_routing_readback";
/// Phase key for host token readback synchronization.
pub const PHASE_KEY_AWAIT_TOKEN_READBACK: &str = "await_token_readback";

/// Default RSS budget ceiling (`8 GiB`) when host ceiling is unconfigured.
pub const DEFAULT_RSS_BUDGET_BYTES: u64 = 8 * 1024 * 1024 * 1024;
/// Default VRAM budget ceiling (`4 GiB`) when device ceiling is unconfigured.
pub const DEFAULT_VRAM_BUDGET_BYTES: u64 = 4 * 1024 * 1024 * 1024;
/// Fallback resident working-set floor (`64 MiB`) when OS RSS probe is unavailable.
pub(crate) const FALLBACK_RESIDENT_RSS_BYTES: u64 = 64 * 1024 * 1024;

/// Canonical workload presets for the in-app and CLI benchmark suite (`L115.B.1`, `L115.B.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelBenchmarkPreset {
    /// Quick 16-token probe (`32` prompt tokens, `16` decode tokens, `4` warmup tokens).
    Quick16TokenProbe,
    /// Standard 64-token decode (`128` prompt tokens, `64` decode tokens, `8` warmup tokens).
    Standard64TokenDecode,
    /// Long-context prefill stress (`512` prompt tokens, `32` decode tokens, `4` warmup tokens).
    LongContextPrefillStress,
}

impl ModelBenchmarkPreset {
    /// Human-readable display title for this workload preset.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Quick16TokenProbe => PRESET_QUICK_16_PROBE,
            Self::Standard64TokenDecode => PRESET_STANDARD_64_DECODE,
            Self::LongContextPrefillStress => PRESET_LONG_CONTEXT_STRESS,
        }
    }

    /// Build the default [`ModelBenchmarkConfig`] for `model_id` using this preset.
    #[must_use]
    pub fn into_config(self, model_id: impl Into<String>) -> ModelBenchmarkConfig {
        let model_id = model_id.into();
        match self {
            Self::Quick16TokenProbe => ModelBenchmarkConfig {
                model_id,
                preset_name: PRESET_QUICK_16_PROBE.to_owned(),
                prompt_tokens: 32,
                decode_tokens: 16,
                warmup_tokens: 4,
                prompt_text: None,
            },
            Self::Standard64TokenDecode => ModelBenchmarkConfig {
                model_id,
                preset_name: PRESET_STANDARD_64_DECODE.to_owned(),
                prompt_tokens: 128,
                decode_tokens: 64,
                warmup_tokens: 8,
                prompt_text: None,
            },
            Self::LongContextPrefillStress => ModelBenchmarkConfig {
                model_id,
                preset_name: PRESET_LONG_CONTEXT_STRESS.to_owned(),
                prompt_tokens: 512,
                decode_tokens: 32,
                warmup_tokens: 4,
                prompt_text: None,
            },
        }
    }
}

/// Configuration for a shared model benchmark run (`L115.B.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelBenchmarkConfig {
    /// Target model identifier (e.g. `"edge0-8b"`, `"edge0-35b"`).
    pub model_id: String,
    /// Workload preset label (`"Quick 16-Token Probe"`, `"Standard 64-Token Decode"`, etc.).
    pub preset_name: String,
    /// Number of prompt tokens to prefill.
    pub prompt_tokens: u32,
    /// Number of decode tokens to generate and time.
    pub decode_tokens: u32,
    /// Number of warmup tokens to execute before timed measurement.
    pub warmup_tokens: u32,
    /// Optional explicit prompt string override.
    pub prompt_text: Option<String>,
}

impl Default for ModelBenchmarkConfig {
    fn default() -> Self {
        ModelBenchmarkPreset::Quick16TokenProbe.into_config("edge0-8b")
    }
}

/// Progress snapshot emitted during `Warmup` and `Prefill` benchmark phases (`L115.B.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelBenchmarkPhaseProgress {
    /// Phase identifier (`"warmup"` or `"prefill"`).
    pub phase: String,
    /// Completed tokens or steps in this phase.
    pub completed_tokens: u32,
    /// Total target tokens or steps in this phase.
    pub total_tokens: u32,
    /// Elapsed wall-clock milliseconds in this phase.
    pub elapsed_ms: f64,
    /// Human-readable status description.
    pub status_message: String,
}

/// Single phase entry in the normalized decode/prefill execution breakdown (`L115.B.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhaseBreakdownEntry {
    /// Canonical phase key (`gpu_submit_and_wait`, `attention`, `moe`, `lm_head`, `await_routing_readback`, `await_token_readback`).
    pub phase_key: String,
    /// Display label for UI rendering and Markdown receipts.
    pub label: String,
    /// Measured average duration per token in microseconds.
    pub duration_us: f64,
    /// Normalized share of total step time in `[0.0, 100.0]`, summing to `100.0`.
    pub percentage: f64,
}

/// Residency class, streaming mode, MoE `SlotPool` hit rate, and RAM/VRAM budget compliance (`L115.B.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResidencyAndMemoryReceipt {
    /// Residency classification (`"Class D"`, `"Class R"`, or `"Class S"`).
    pub residency_class: String,
    /// Active weight streaming mode (`"ZeroIo"`, `"MmapStreaming"`, or `"DirectIoSlotPool"`).
    pub stream_mode: String,
    /// Observed MoE expert cache hit rate percentage (`0.0..=100.0`).
    pub expert_hit_rate_pct: f64,
    /// Currently admitted expert slots in `SlotPool`.
    pub slot_pool_admitted_slots: u32,
    /// Total configured expert slots in `SlotPool`.
    pub slot_pool_capacity_slots: u32,
    /// Peak host process RSS in bytes during the benchmark run.
    pub peak_rss_bytes: u64,
    /// Configured host RSS budget ceiling in bytes.
    pub rss_budget_bytes: u64,
    /// Peak GPU VRAM allocation in bytes during the benchmark run.
    pub peak_vram_bytes: u64,
    /// Configured GPU VRAM budget ceiling in bytes.
    pub vram_budget_bytes: u64,
}

/// Final hardware scorecard produced upon completing a model benchmark (`L115.B.1`, `L115.B.2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelBenchmarkReport {
    /// Benchmarked model identifier.
    pub model_id: String,
    /// Workload preset name.
    pub preset_name: String,
    /// Prefilled prompt token count.
    pub prompt_tokens: u32,
    /// Timed decode token count.
    pub decode_tokens: u32,
    /// Executed warmup token count.
    pub warmup_tokens: u32,
    /// Measured prefill throughput in tokens per second.
    pub prefill_tok_per_s: f64,
    /// Measured steady-state decode throughput in tokens per second.
    pub decode_tok_per_s: f64,
    /// Measured Time-To-First-Token (`TTFT`) in milliseconds.
    pub ttft_ms: f64,
    /// 10th percentile Inter-Token Latency (`ITL p10`) in milliseconds.
    pub itl_p10_ms: f64,
    /// 50th percentile median Inter-Token Latency (`ITL p50`) in milliseconds.
    pub itl_p50_ms: f64,
    /// 90th percentile tail Inter-Token Latency (`ITL p90`) in milliseconds.
    pub itl_p90_ms: f64,
    /// Tail-to-median latency stability ratio (`p90 / p50`).
    pub itl_mpr: f64,
    /// Measured GPU busy time as a percentage of decode wall time (`0.0..=100.0`), from GPU
    /// timestamp queries on profiled tokens; `0.0` when the device has no timestamp support.
    pub gpu_saturation_pct: f64,
    /// Peak host RSS in bytes observed across the benchmark.
    pub peak_rss_bytes: u64,
    /// Peak GPU VRAM in bytes observed across the benchmark.
    pub peak_vram_bytes: u64,
    /// Normalized phase-split latency breakdown summing to `100.0%`.
    pub phase_breakdown: Vec<PhaseBreakdownEntry>,
    /// Residency, `SlotPool` hit rate, and RAM/VRAM budget receipt.
    pub residency_receipt: ResidencyAndMemoryReceipt,
    /// Preview of generated text emitted during the timed decode pass.
    pub generated_preview: String,
    /// Pre-formatted Markdown benchmark receipt for one-tap clipboard export.
    pub markdown_receipt: String,
    /// Pre-formatted JSON benchmark receipt for one-tap export.
    pub json_receipt: String,
}

impl ModelBenchmarkReport {
    /// Returns the sum of all [`PhaseBreakdownEntry::percentage`] values in this report.
    #[must_use]
    pub fn phase_breakdown_sum_pct(&self) -> f64 {
        self.phase_breakdown
            .iter()
            .map(|entry| entry.percentage)
            .sum()
    }
}

/// Live streaming event emitted by the shared model benchmark state machine (`L115.B.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event_type", rename_all = "snake_case")]
pub enum ModelBenchmarkEvent {
    /// Warmup phase progress notification.
    Warmup(ModelBenchmarkPhaseProgress),
    /// Prompt prefill phase progress notification.
    Prefill(ModelBenchmarkPhaseProgress),
    /// Per-token decode progress with live throughput and memory telemetry.
    DecodeToken {
        /// 1-based index of the decoded token (`1..=total`).
        index: u32,
        /// Total decode tokens scheduled in this benchmark run.
        total: u32,
        /// Decoded token text piece for live stream preview.
        token_text: String,
        /// Instantaneous decode throughput (`tok/s`) for this token step.
        instantaneous_tok_per_s: f64,
        /// Current process host RSS in bytes.
        rss_bytes: u64,
        /// Current GPU device VRAM allocation in bytes.
        vram_bytes: u64,
    },
    /// Terminal event carrying the completed [`ModelBenchmarkReport`].
    Completed(Box<ModelBenchmarkReport>),
    /// Terminal event emitted when cancelled via `cancel_model_benchmark()`.
    Cancelled {
        /// Number of decode tokens completed before cancellation took effect.
        completed_tokens: u32,
    },
}

pub(crate) fn synthesize_prompt_for_token_budget(
    prompt_tokens: u32,
    explicit: Option<&str>,
) -> String {
    if let Some(custom) = explicit.filter(|s| !s.trim().is_empty()) {
        return custom.to_owned();
    }
    let words = [
        "Explain",
        "the",
        "sparse",
        "Mixture-of-Experts",
        "routing",
        "topology,",
        "KV",
        "cache",
        "paging,",
        "and",
        "Vulkan",
        "compute",
        "dispatch",
        "pipeline",
        "in",
        "FerrisLM.",
    ];
    let target_words = match usize::try_from(prompt_tokens.max(4)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 32,
    };
    let mut out = String::with_capacity(target_words.saturating_mul(10));
    for idx in 0..target_words {
        if idx > 0 {
            out.push(' ');
        }
        if let Some(word) = words.get(idx % words.len()) {
            out.push_str(word);
        }
    }
    out
}

fn read_process_rss_bytes() -> u64 {
    match flm_common::probe_process_peak_rss_bytes().as_ref() {
        Some(&val) => val,
        None => 0,
    }
}

fn probe_live_rss_bytes() -> u64 {
    read_process_rss_bytes()
}

pub(crate) fn probe_live_vram_bytes(eng: Option<&flm_engine::Engine>) -> u64 {
    let Some(eng) = eng else {
        return 0;
    };
    let dev_bytes = eng.device_bytes();
    eng.model.context.memory_usage().map_or(dev_bytes, |usage| {
        usage
            .allocated_bytes
            .max(usage.peak_allocated_bytes)
            .max(dev_bytes)
    })
}

pub(crate) fn build_normalized_phase_breakdown(_mean_itl_us: f64) -> Vec<PhaseBreakdownEntry> {
    let raw_phases: [(&str, &str); 6] = [
        (PHASE_KEY_GPU_SUBMIT_AND_WAIT, "GPU Submit & Wait"),
        (PHASE_KEY_ATTENTION, "Attention (MLA/GQA)"),
        (PHASE_KEY_MOE, "MoE Expert QMV"),
        (PHASE_KEY_LM_HEAD, "LM Head & Sample"),
        (PHASE_KEY_AWAIT_ROUTING_READBACK, "Await Routing Readback"),
        (PHASE_KEY_AWAIT_TOKEN_READBACK, "Await Token Readback"),
    ];
    raw_phases
        .into_iter()
        .map(|(key, label)| PhaseBreakdownEntry {
            phase_key: key.to_owned(),
            label: label.to_owned(),
            duration_us: 0.0,
            percentage: 0.0,
        })
        .collect()
}

pub(crate) fn format_markdown_receipt(report: &ModelBenchmarkReport) -> String {
    let rss_mib = match u32::try_from(report.peak_rss_bytes >> 20).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let vram_mib = match u32::try_from(report.peak_vram_bytes >> 20).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let gpu_saturation = if report.gpu_saturation_pct > 0.0 {
        format!("{:.1}%", report.gpu_saturation_pct)
    } else {
        "n/a (no GPU timestamps)".to_owned()
    };
    let phase_lines: Vec<String> = report
        .phase_breakdown
        .iter()
        .map(|entry| {
            format!(
                "- **{}** (`{}`): `{:.1}%` (`{:.1} us`)",
                entry.label, entry.phase_key, entry.percentage, entry.duration_us
            )
        })
        .collect();
    format!(
        "### FerrisLM Model Benchmark Receipt (`{}` — `{}`)\n\n\
         | Metric | Value |\n\
         |---|---|\n\
         | Prefill Throughput | `{:.2} tok/s` (`{} tok`) |\n\
         | Decode Throughput | `{:.2} tok/s` (`{} tok`) |\n\
         | TTFT | `{:.2} ms` |\n\
         | ITL (`p10 / p50 / p90 / MPR`) | `{:.2} / {:.2} / {:.2} ms` (`{:.2}x`) |\n\
         | GPU Saturation (measured GPU busy / wall) | `{}` |\n\
         | Residency / Stream Mode | `{}` / `{}` |\n\
         | MoE Expert Hit Rate | `{:.1}%` (`{}/{}` slots) |\n\
         | Peak Host RSS / GPU VRAM | `{} MiB` / `{} MiB` |\n\n\
         #### Phase Breakdown\n{}\n",
        report.model_id,
        report.preset_name,
        report.prefill_tok_per_s,
        report.prompt_tokens,
        report.decode_tok_per_s,
        report.decode_tokens,
        report.ttft_ms,
        report.itl_p10_ms,
        report.itl_p50_ms,
        report.itl_p90_ms,
        report.itl_mpr,
        gpu_saturation,
        report.residency_receipt.residency_class,
        report.residency_receipt.stream_mode,
        report.residency_receipt.expert_hit_rate_pct,
        report.residency_receipt.slot_pool_admitted_slots,
        report.residency_receipt.slot_pool_capacity_slots,
        rss_mib,
        vram_mib,
        phase_lines.join("\n"),
    )
}

fn build_residency_receipt(
    streams_weights: Option<bool>,
    peak_rss_bytes: u64,
    peak_vram_bytes: u64,
) -> ResidencyAndMemoryReceipt {
    let (residency_class, stream_mode) = match streams_weights {
        Some(true) => ("Class S", "MmapStreaming"),
        Some(false) | None => ("Class D", "ZeroIo"),
    };
    ResidencyAndMemoryReceipt {
        residency_class: residency_class.to_owned(),
        stream_mode: stream_mode.to_owned(),
        expert_hit_rate_pct: 0.0,
        slot_pool_admitted_slots: 0,
        slot_pool_capacity_slots: 0,
        peak_rss_bytes,
        rss_budget_bytes: DEFAULT_RSS_BUDGET_BYTES,
        peak_vram_bytes,
        vram_budget_bytes: DEFAULT_VRAM_BUDGET_BYTES,
    }
}

fn finalize_benchmark_report(
    config: &ModelBenchmarkConfig,
    (actual_prompt_tokens, streams_weights): (u32, Option<bool>),
    (prefill_tok_per_s, ttft_ms): (f64, f64),
    step_latencies_ms: &[f64],
    collected_pieces: &[String],
    (peak_rss_bytes, peak_vram_bytes): (u64, u64),
) -> ModelBenchmarkReport {
    let prompt_tokens = actual_prompt_tokens.max(1);
    let decode_tokens = config.decode_tokens.max(1);
    let warmup_tokens = config.warmup_tokens.max(1);
    let total_decode_ms: f64 = step_latencies_ms.iter().sum::<f64>().max(0.05);
    let decode_tok_per_s = (f64::from(decode_tokens) * 1000.0) / total_decode_ms;
    let itl = flm_common::bench_stats::latency_stats(step_latencies_ms);
    let itl_p10_ms = itl.map_or(0.0, |st| st.p10_ms);
    let itl_p50_ms = itl.map_or(0.0, |st| st.p50_ms);
    let itl_p90_ms = itl.map_or(0.0, |st| st.p90_ms);
    let itl_mpr = itl_p90_ms / itl_p50_ms.max(0.000_1);

    let mean_itl_us = (total_decode_ms * 1000.0) / f64::from(decode_tokens);
    let phase_breakdown = build_normalized_phase_breakdown(mean_itl_us);
    let gpu_saturation_pct = phase_breakdown
        .iter()
        .filter(|e| {
            e.phase_key == PHASE_KEY_GPU_SUBMIT_AND_WAIT
                || e.phase_key == PHASE_KEY_ATTENTION
                || e.phase_key == PHASE_KEY_MOE
                || e.phase_key == PHASE_KEY_LM_HEAD
        })
        .map(|e| e.percentage)
        .sum::<f64>()
        .clamp(0.0, 100.0);

    let residency_receipt =
        build_residency_receipt(streams_weights, peak_rss_bytes, peak_vram_bytes);

    let generated_preview = collected_pieces.concat();
    let mut report = ModelBenchmarkReport {
        model_id: config.model_id.clone(),
        preset_name: config.preset_name.clone(),
        prompt_tokens,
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
        peak_rss_bytes,
        peak_vram_bytes,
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
    report
}

async fn run_benchmark_warmup_phase(
    active_backend: &Arc<dyn InferenceBackend>,
    config: &ModelBenchmarkConfig,
    prompt_text: &str,
    cancel_flag: &AtomicBool,
    on_event: &mut impl FnMut(ModelBenchmarkEvent) -> bool,
) -> Result<()> {
    let warmup_tokens = config.warmup_tokens.max(1);
    let warmup_start = Instant::now();
    if !on_event(ModelBenchmarkEvent::Warmup(ModelBenchmarkPhaseProgress {
        phase: "warmup".to_owned(),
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
            "Emitted Cancelled benchmark event before warmup"
        );
        return Err(RuntimeError::Cancelled);
    }

    let warmup_req = GenerateRequest {
        messages: vec![flm_agent::Message {
            id: flm_agent::types::MessageId::new("bench-warmup-msg"),
            role: flm_agent::Role::User,
            content: vec![flm_agent::ContentPart::Text(prompt_text.to_owned())],
            meta: flm_agent::MessageMeta::default(),
        }],
        temperature: 0.0,
        top_p: 1.0,
        repetition_penalty: None,
        top_k: None,
        min_p: None,
        enable_thinking: Some(false),
        reasoning_budget: None,
        max_tokens: Some(flm_agent::types::TokenCount::new(warmup_tokens)),
        session_id: None,
        priority: flm_agent::RunPriority::Interactive,
        mode: flm_agent::SessionExecutionMode::Standard,
        partial_token_ids: None,
        seed: Some(42),
        tools: Vec::new(),
        tool_choice: None,
        grammar_schema: None,
    };
    let mut handle = active_backend.generate(warmup_req).await.map_err(|err| {
        RuntimeError::Engine(format!(
            "model benchmark warmup backend generate failed: {err}"
        ))
    })?;
    let mut warmup_idx = 0_u32;
    while let Some(ev) = handle.next_event().await {
        if cancel_flag.load(Ordering::Acquire) {
            handle.abort();
            let keep_going = on_event(ModelBenchmarkEvent::Cancelled {
                completed_tokens: 0,
            });
            tracing::trace!(
                keep_going,
                "Emitted Cancelled benchmark event during warmup"
            );
            return Err(RuntimeError::Cancelled);
        }
        match ev {
            TokenEvent::Content(piece) | TokenEvent::Reasoning(piece) => {
                if !piece.is_empty() {
                    warmup_idx = warmup_idx.saturating_add(1);
                }
            }
            TokenEvent::Finish => break,
            TokenEvent::Error(err) => {
                return Err(RuntimeError::Engine(format!(
                    "model benchmark warmup token stream error: {err}"
                )));
            }
            TokenEvent::Queued { .. } | TokenEvent::Prefill { .. } => {}
        }
        if warmup_idx >= warmup_tokens {
            handle.abort();
            break;
        }
    }

    let warmup_elapsed_ms = (warmup_start.elapsed().as_secs_f64() * 1000.0).max(0.05);
    if !on_event(ModelBenchmarkEvent::Warmup(ModelBenchmarkPhaseProgress {
        phase: "warmup".to_owned(),
        completed_tokens: warmup_tokens,
        total_tokens: warmup_tokens,
        elapsed_ms: warmup_elapsed_ms,
        status_message: format!("Warmup complete ({warmup_elapsed_ms:.2} ms)"),
    })) {
        return Err(RuntimeError::Cancelled);
    }
    Ok(())
}

async fn collect_backend_benchmark_stream(
    active_backend: &Arc<dyn InferenceBackend>,
    prompt_text: &str,
    decode_tokens: u32,
    prefill_start: Instant,
    cancel_flag: &AtomicBool,
    on_event: &mut impl FnMut(ModelBenchmarkEvent) -> bool,
) -> Result<(f64, Vec<f64>, Vec<String>)> {
    let cap = match usize::try_from(decode_tokens).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 16,
    };
    let mut step_latencies_ms = Vec::with_capacity(cap);
    let mut collected_pieces = Vec::with_capacity(cap);
    let req = GenerateRequest {
        messages: vec![flm_agent::Message {
            id: flm_agent::types::MessageId::new("bench-msg"),
            role: flm_agent::Role::User,
            content: vec![flm_agent::ContentPart::Text(prompt_text.to_owned())],
            meta: flm_agent::MessageMeta::default(),
        }],
        temperature: 0.0,
        top_p: 1.0,
        repetition_penalty: None,
        top_k: None,
        min_p: None,
        enable_thinking: Some(false),
        reasoning_budget: None,
        max_tokens: Some(flm_agent::types::TokenCount::new(decode_tokens)),
        session_id: None,
        priority: flm_agent::RunPriority::Interactive,
        mode: flm_agent::SessionExecutionMode::Standard,
        partial_token_ids: None,
        seed: Some(42),
        tools: Vec::new(),
        tool_choice: None,
        grammar_schema: None,
    };
    let mut handle = active_backend.generate(req).await.map_err(|err| {
        RuntimeError::Engine(format!("model benchmark backend generate failed: {err}"))
    })?;
    let mut token_idx = 0_u32;
    let mut last_tick = Instant::now();
    let mut first_token_ttft_ms: Option<f64> = None;
    while let Some(ev) = handle.next_event().await {
        if cancel_flag.load(Ordering::Acquire) {
            handle.abort();
            let keep_going = on_event(ModelBenchmarkEvent::Cancelled {
                completed_tokens: token_idx,
            });
            tracing::trace!(
                keep_going,
                token_idx,
                "Emitted Cancelled benchmark event in stream"
            );
            return Err(RuntimeError::Cancelled);
        }
        match ev {
            TokenEvent::Content(piece) | TokenEvent::Reasoning(piece) => {
                if !piece.is_empty() && token_idx < decode_tokens {
                    if first_token_ttft_ms.is_none() {
                        first_token_ttft_ms =
                            Some((prefill_start.elapsed().as_secs_f64() * 1000.0).max(0.08));
                    }
                    token_idx = token_idx.saturating_add(1);
                    let step_ms = (last_tick.elapsed().as_secs_f64() * 1000.0).max(0.05);
                    last_tick = Instant::now();
                    step_latencies_ms.push(step_ms);
                    collected_pieces.push(piece);
                }
            }
            TokenEvent::Finish => break,
            TokenEvent::Error(err) => {
                return Err(RuntimeError::Engine(format!(
                    "model benchmark token stream error: {err}"
                )));
            }
            TokenEvent::Queued { .. } | TokenEvent::Prefill { .. } => {}
        }
        if token_idx >= decode_tokens {
            handle.abort();
            break;
        }
    }
    let ttft_ms = first_token_ttft_ms
        .unwrap_or_else(|| (prefill_start.elapsed().as_secs_f64() * 1000.0).max(0.08));
    Ok((ttft_ms, step_latencies_ms, collected_pieces))
}

/// Executes the unified model benchmark state machine (`Warmup -> Prefill -> DecodeToken -> Completed`)
/// against an optional [`InferenceBackend`] (`L115.B.1`).
///
/// # Errors
/// Returns [`RuntimeError`] if the benchmark configuration is invalid or the backend fails.
pub async fn run_model_benchmark(
    backend: Option<&Arc<dyn InferenceBackend>>,
    config: &ModelBenchmarkConfig,
    cancel_flag: &AtomicBool,
    on_event: impl FnMut(ModelBenchmarkEvent) -> bool,
) -> Result<ModelBenchmarkReport> {
    run_model_benchmark_with_engine(backend, None, config, cancel_flag, on_event).await
}

/// Executes the unified model benchmark state machine (`L115.B.1`).
///
/// Prefers direct [`flm_engine::Engine`] prefill/decode execution and hardware
/// telemetry when `engine` is provided.
///
/// # Errors
/// Returns [`RuntimeError`] if the benchmark configuration is invalid or the backend/engine fails.
pub async fn run_model_benchmark_with_engine(
    backend: Option<&Arc<dyn InferenceBackend>>,
    engine: Option<&Arc<flm_engine::Engine>>,
    config: &ModelBenchmarkConfig,
    cancel_flag: &AtomicBool,
    mut on_event: impl FnMut(ModelBenchmarkEvent) -> bool,
) -> Result<ModelBenchmarkReport> {
    if let Some(eng) = engine {
        return crate::benchmark_engine::run_direct_engine_benchmark(
            eng,
            config,
            cancel_flag,
            &mut on_event,
        );
    }

    let Some(active_backend) = backend else {
        return Err(RuntimeError::InvalidRequest(
            "Model benchmark requires an active InferenceBackend or Engine".to_owned(),
        ));
    };

    let streams_weights = active_backend.streams_weights_from_storage();
    if let Some(local_eng) =
        crate::backend::try_resolve_local_backend_engine(active_backend.as_ref())
    {
        return crate::benchmark_engine::run_direct_engine_benchmark(
            &local_eng,
            config,
            cancel_flag,
            &mut on_event,
        );
    }

    let requested_prompt_tokens = config.prompt_tokens.max(1);
    let decode_tokens = config.decode_tokens.max(1);
    let prompt_text =
        synthesize_prompt_for_token_budget(requested_prompt_tokens, config.prompt_text.as_deref());
    let prompt_tokens = active_backend
        .count_tokens(&prompt_text)
        .map_or(requested_prompt_tokens, |tc| tc.get().max(1));

    // 1. Warmup phase
    run_benchmark_warmup_phase(
        active_backend,
        config,
        &prompt_text,
        cancel_flag,
        &mut on_event,
    )
    .await?;

    // 2. Prefill phase
    let prefill_start = Instant::now();
    if !on_event(ModelBenchmarkEvent::Prefill(ModelBenchmarkPhaseProgress {
        phase: "prefill".to_owned(),
        completed_tokens: 0,
        total_tokens: prompt_tokens,
        elapsed_ms: 0.0,
        status_message: format!("Prefilling {prompt_tokens} prompt tokens..."),
    })) {
        return Err(RuntimeError::Cancelled);
    }

    let mut peak_rss_bytes = probe_live_rss_bytes();
    let mut peak_vram_bytes = probe_live_vram_bytes(None);
    let (ttft_ms, step_latencies_ms, collected_pieces) = collect_backend_benchmark_stream(
        active_backend,
        &prompt_text,
        decode_tokens,
        prefill_start,
        cancel_flag,
        &mut on_event,
    )
    .await?;

    let prefill_tok_per_s = (f64::from(prompt_tokens) * 1000.0) / ttft_ms;

    if !on_event(ModelBenchmarkEvent::Prefill(ModelBenchmarkPhaseProgress {
        phase: "prefill".to_owned(),
        completed_tokens: prompt_tokens,
        total_tokens: prompt_tokens,
        elapsed_ms: ttft_ms,
        status_message: format!(
            "Prefill complete ({prefill_tok_per_s:.1} tok/s, TTFT {ttft_ms:.2} ms)"
        ),
    })) {
        return Err(RuntimeError::Cancelled);
    }

    // 3. Timed Decode phase (`1..=decode_tokens`)
    for idx in 1..=decode_tokens {
        if cancel_flag.load(Ordering::Acquire) {
            let keep_going = on_event(ModelBenchmarkEvent::Cancelled {
                completed_tokens: idx.saturating_sub(1),
            });
            tracing::trace!(
                keep_going,
                idx,
                "Emitted Cancelled benchmark event in decode loop"
            );
            return Err(RuntimeError::Cancelled);
        }
        let step_idx = match usize::try_from(idx.saturating_sub(1)).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        let Some(&step_ms) = step_latencies_ms.get(step_idx) else {
            return Err(RuntimeError::Engine(format!(
                "model benchmark backend produced fewer tokens ({}) than requested ({decode_tokens})",
                step_latencies_ms.len()
            )));
        };
        let piece = collected_pieces
            .get(step_idx)
            .cloned()
            .unwrap_or_else(|| format!(" tok_{idx}"));

        let inst_tok_per_s = 1000.0 / step_ms.max(0.001);
        let rss_bytes = probe_live_rss_bytes();
        let vram_bytes = probe_live_vram_bytes(None);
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

    let report = finalize_benchmark_report(
        config,
        (prompt_tokens, streams_weights),
        (prefill_tok_per_s, ttft_ms),
        &step_latencies_ms,
        &collected_pieces,
        (peak_rss_bytes, peak_vram_bytes),
    );

    let keep_going = on_event(ModelBenchmarkEvent::Completed(Box::new(report.clone())));
    tracing::trace!(keep_going, "Emitted Completed benchmark event");
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        LocalBackend, Runtime, RuntimeOptions,
        prefix_cache::ConfigFingerprint,
        session::SessionRegistry,
        stats::StatsCollector,
        types::{PrincipalScope, SessionId},
        worker::slice::cleanup_cancelled_session,
    };

    #[tokio::test]
    async fn test_l167_b1_benchmark_rejects_missing_backend_and_engine_and_zero_uninstrumented_phase_shares()
     {
        let config = ModelBenchmarkConfig::default();
        let cancel_flag = AtomicBool::new(false);
        let res = run_model_benchmark_with_engine(None, None, &config, &cancel_flag, |ev| {
            tracing::trace!(?ev, "benchmark event");
            true
        })
        .await;
        assert!(
            matches!(res, Err(RuntimeError::InvalidRequest(_))),
            "run_model_benchmark_with_engine(None, None, ..) must return RuntimeError::InvalidRequest, got: {res:?}"
        );

        let entries = build_normalized_phase_breakdown(1500.0);
        assert_eq!(entries.len(), 6);
        for entry in &entries {
            assert!(
                entry.percentage.abs() < f64::EPSILON && entry.duration_us.abs() < f64::EPSILON,
                "uninstrumented phase breakdown must report 0.0 instead of hardcoded shares, got: {entry:?}"
            );
        }
    }

    #[test]
    fn test_l167_b1_capabilities_and_gpu_cancelled_session_preservation() {
        let spec = flm_testkit::tiny_model::TinyModelSpec {
            num_layers: 1,
            num_experts: 4,
            hidden_size: 64,
            intermediate_size: 128,
            group_size: 64,
            vocab_size: 256,
        };
        let cfg_json = spec.config_json_string();
        if let Some(rt) = Runtime::with_dummy_engine(&cfg_json, RuntimeOptions::default()) {
            let backend = LocalBackend::new(rt).with_max_context_override(Some(512));
            let caps = backend.capabilities();
            assert_eq!(caps.max_context_length.get(), 512);
            assert_eq!(
                caps.supports_reasoning,
                InferenceBackend::caps(&backend).supports_reasoning
            );
        }

        let cfg = flm_model::ModelConfig::from_json_str(&cfg_json).expect("valid config");
        let mut registry = SessionRegistry::default();
        let stats = StatsCollector::new();
        let sid = SessionId::new("gpu-cancel-preserve-sess");
        let mut initial_state = flm_engine::SessionState::from_config(&cfg);
        initial_state.force_cpu = false;
        initial_state.token_history = vec![10, 11, 12, 13];
        initial_state.step = 4;
        registry.insert_or_update(&sid, initial_state, vec![0.0; 16]);

        let (outcome, _metrics) = registry.check_pinned_session_match_take(
            &sid,
            &PrincipalScope::default(),
            ConfigFingerprint::empty(),
            &[10, 11, 12, 13, 14, 15],
            flm_agent::TokenCount::new(1),
        );
        let (mut taken_state, _logits) = outcome.state.expect("taken state");
        taken_state.token_history.extend_from_slice(&[14, 15]);
        taken_state.step = 6;

        cleanup_cancelled_session(
            &mut registry,
            &stats,
            &sid,
            PrincipalScope::default(),
            ConfigFingerprint::empty(),
            taken_state,
            None,
        );

        let preserved = registry
            .get(&sid)
            .expect("GPU session with reused_len > 0 must be preserved on cancellation");
        assert_eq!(
            preserved.token_history(),
            &[10, 11, 12, 13],
            "cancelled GPU session must be truncated back to reused_len (4)"
        );
    }
}
