//! CLI wiring for `inkling2_loop` looped zero-`RoPE` `MoE` checkpoints (`GGUF` & `SafeTensors`,
//! `flm run`, `flm serve`, and `flm bench`, `Tracks L199.C, L200 & L202`).
//!
//! Honors explicit `--backend vulkan|wgpu|cpu|auto` and `--slots N` (`StreamedExperts` LRU),
//! failing loudly if an explicitly requested GPU backend cannot initialize (zero silent CPU fallback).

#![forbid(unsafe_code)]

mod bench_sweep;

use std::{
    collections::BTreeMap,
    io::{self, Write},
    path::Path,
    sync::Arc,
    time::Instant,
};

use flm_agent::{ParserDialect, StreamEvent, StreamingToolParser};
use flm_common::{Error, GenerationConfig, KvPrecision, Result};
use flm_model::modules::looped_core::{InklingGpuOptions, InklingGpuResidencyMode};
use flm_serve::{
    InferenceBackend, InklingBackend, ServeConfig,
    api::flm_slash::ServeAgentBackendAdapter,
    inkling_backend::{InklingBenchStats, is_inkling_checkpoint, validate_inkling_kv_precision},
};
use flm_tokenizer::{
    ChatMessage, ChatTemplate, ChatTemplateStyle, ThinkingOption,
    chat_template::dialects::inkling2::{
        INKLING2_MESSAGE_MODEL, INKLING2_MESSAGE_SYSTEM, INKLING2_MESSAGE_USER,
    },
};
use serde::Serialize;

pub use self::bench_sweep::{
    ResolvedInklingBenchSweep, filter_inkling_bench_generated_text,
    resolve_inkling_bench_prompt_with_counter, resolve_inkling_bench_sweep,
    synthesize_inkling_bench_prompt_with_counter,
};
use super::{
    ServeArgs,
    bench::{
        BenchOptions, BenchmarkReport, ExecutionPath, LlamaBenchFlags, MatmulPlanTelemetry,
        MeasurementProvenanceRecord, OperatingPoint, Provenance,
    },
    run::{RunArgs, is_run_interrupted},
};
use crate::{backend::BackendKind, rusage::get_peak_rss_bytes};

const DEFAULT_KV_PRECISION: KvPrecision = KvPrecision::F32;
const BENCHMARK_DEFAULT_PROMPT: &str =
    include_str!("../../../prompts/inkling_default_bench.tmpl.md").trim_ascii();
const DEFAULT_TOP_K: usize = 40;
const KV_LABEL_F32: &str = "f32";
const KV_LABEL_WHT_KV4: &str = "wht-kv4";
const UNIT_MS: &str = "ms";
const PERCENTILE_P50: f64 = 0.50;
const PERCENTILE_P90: f64 = 0.90;
const PERCENTILE_P99: f64 = 0.99;
const BYTES_PER_MIB_F64: f64 = 1_048_576.0;
const MS_PER_SEC: f64 = 1_000.0;
const TWO_POW_32_F64: f64 = 4_294_967_296.0;

fn u64_as_f64(val: u64) -> f64 {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = val.to_le_bytes();
    let lo = u32::from_le_bytes([b0, b1, b2, b3]);
    let hi = u32::from_le_bytes([b4, b5, b6, b7]);
    f64::from(hi) * TWO_POW_32_F64 + f64::from(lo)
}

fn usize_as_f64(val: usize) -> f64 {
    let src = val.to_le_bytes();
    let mut buf = [0u8; 8];
    for (dst, &byte) in buf.iter_mut().zip(src.iter()) {
        *dst = byte;
    }
    u64_as_f64(u64::from_le_bytes(buf))
}

#[derive(Debug, Serialize)]
struct InklingRunJsonOutput<'a> {
    model: String,
    prompt: &'a str,
    text: &'a str,
    max_tokens: usize,
    greedy: bool,
    execution_plan: &'a str,
    residency: &'a str,
    gpu_allocated_mb: f64,
    context_len: Option<usize>,
}

#[derive(Debug, Serialize)]
struct InklingStageProfileJson {
    unit: &'static str,
    attn_proj_ms: f64,
    nope_attn_ms: f64,
    attn_out_ms: f64,
    moe_nvfp4_ms: f64,
    moe_kquant_ms: f64,
    lm_head_ms: f64,
    total_gpu_ms: f64,
    host_record_ms: f64,
    host_wait_ms: f64,
}

#[derive(Debug, Serialize)]
struct InklingBenchJsonOutput<'a> {
    model: String,
    execution_plan: &'a str,
    residency: &'a str,
    kv_precision: &'static str,
    load_ms: f64,
    prompt_tokens: usize,
    prefill_ms: f64,
    pp_tok_per_sec: f64,
    decode_tokens: usize,
    decode_ms: f64,
    tg_tok_per_sec: f64,
    p50_ms: f64,
    p90_ms: f64,
    p99_ms: f64,
    gpu_allocated_mb: f64,
    gpu_kv_mb: f64,
    gpu_pool_mb: f64,
    peak_rss_mb: f64,
    cache_hits: u64,
    cache_misses: u64,
    bytes_streamed: u64,
    text: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    stage_profile: Option<InklingStageProfileJson>,
}

const CLI_THINK_OPEN: &str = "<think>\n";
const CLI_THINK_CLOSE: &str = "\n</think>\n\n";
const CLI_THINK_CLOSE_TRAILING: &str = "\n</think>";

/// Returns `true` when `model_dir` resolves to an `inkling2_loop` `GGUF` or `SafeTensors`
/// checkpoint.
#[must_use]
pub fn is_inkling_model(model_dir: &Path) -> bool {
    let resolved = crate::backend::resolve_model_dir(model_dir);
    is_inkling_checkpoint(&resolved)
}

pub(super) fn prepare_inkling_run_prompt(
    raw_prompt: &str,
    enable_thinking: bool,
) -> Result<String> {
    if raw_prompt.contains(INKLING2_MESSAGE_USER)
        || raw_prompt.contains(INKLING2_MESSAGE_SYSTEM)
        || raw_prompt.contains(INKLING2_MESSAGE_MODEL)
    {
        return Ok(raw_prompt.to_owned());
    }
    let thinking = if enable_thinking {
        ThinkingOption::On
    } else {
        ThinkingOption::Off
    };
    ChatTemplate::new()
        .with_style(ChatTemplateStyle::Inkling2)
        .with_thinking(thinking)
        .render(&[ChatMessage::user(raw_prompt)], true)
}

pub(super) struct InklingCliStreamFilter {
    parser: StreamingToolParser,
    show_thinking: bool,
    in_thinking: bool,
    rendered: String,
    visible: String,
}

impl InklingCliStreamFilter {
    pub(super) fn new(show_thinking: bool) -> Self {
        Self {
            parser: StreamingToolParser::new().with_dialect(ParserDialect::Inkling2Json),
            show_thinking,
            in_thinking: false,
            rendered: String::new(),
            visible: String::new(),
        }
    }

    pub(super) fn push_chunk(&mut self, piece: &str) -> String {
        let events = self.parser.push(piece);
        self.format_events(events, false)
    }

    pub(super) fn finish(&mut self) -> String {
        let events = self.parser.finish();
        let mut out = self.format_events(events, true);
        if self.in_thinking {
            out.push_str(CLI_THINK_CLOSE_TRAILING);
            self.rendered.push_str(CLI_THINK_CLOSE_TRAILING);
            self.in_thinking = false;
        }
        out
    }

    fn format_events(&mut self, events: Vec<StreamEvent>, _is_finish: bool) -> String {
        let mut delta = String::new();
        for ev in events {
            match ev {
                StreamEvent::Reasoning(r) => {
                    if self.show_thinking && !r.is_empty() {
                        if !self.in_thinking {
                            delta.push_str(CLI_THINK_OPEN);
                            self.rendered.push_str(CLI_THINK_OPEN);
                            self.in_thinking = true;
                        }
                        delta.push_str(&r);
                        self.rendered.push_str(&r);
                    }
                }
                StreamEvent::Content(c) => {
                    if !c.is_empty() {
                        if self.in_thinking {
                            delta.push_str(CLI_THINK_CLOSE);
                            self.rendered.push_str(CLI_THINK_CLOSE);
                            self.in_thinking = false;
                        }
                        delta.push_str(&c);
                        self.rendered.push_str(&c);
                        self.visible.push_str(&c);
                    }
                }
                StreamEvent::ToolCall(tc) => {
                    if self.in_thinking {
                        delta.push_str(CLI_THINK_CLOSE);
                        self.rendered.push_str(CLI_THINK_CLOSE);
                        self.in_thinking = false;
                    }
                    if let Some(name) = tc.name {
                        let summary = format!("{name}({})", tc.arguments_buffer);
                        delta.push_str(&summary);
                        self.rendered.push_str(&summary);
                        self.visible.push_str(&summary);
                    }
                }
            }
        }
        delta
    }
}

fn resolve_effective_kv_precision() -> Result<KvPrecision> {
    let kv = match crate::backend::cli_kv_precision_override() {
        Some(p) => p,
        None => DEFAULT_KV_PRECISION,
    };
    validate_inkling_kv_precision(kv)?;
    Ok(kv)
}

fn kv_precision_label(kv: KvPrecision) -> Result<&'static str> {
    match kv {
        KvPrecision::WhtKv4 => Ok(KV_LABEL_WHT_KV4),
        KvPrecision::F32 => Ok(KV_LABEL_F32),
        KvPrecision::Bf16 | KvPrecision::Fp8E4m3 => Err(Error::Config(format!(
            "Unsupported --kv-precision '{}': inkling2_loop supports only '{KV_LABEL_F32}' and '{KV_LABEL_WHT_KV4}' KV caches",
            kv.as_str()
        ))),
    }
}

fn validate_inkling_run_args(args: &RunArgs<'_>) -> Result<()> {
    let mut unsupported: Vec<&'static str> = Vec::new();
    if args.grammar_file.is_some() {
        unsupported.push("--grammar-file");
    }
    if args.min_p.is_some() {
        unsupported.push("--min-p");
    }
    if !unsupported.is_empty() {
        return Err(Error::Config(format!(
            "Unsupported flm run flag(s) for inkling2_loop checkpoints: {}",
            unsupported.join(", ")
        )));
    }
    Ok(())
}

fn validate_inkling_bench_options(opts: &BenchOptions<'_>) -> Result<()> {
    let mut unsupported: Vec<&'static str> = Vec::new();
    if opts.generate_baseline.is_some() {
        unsupported.push("--generate-baseline");
    }
    if opts.baseline_path.is_some() {
        unsupported.push("--baseline");
    }
    if opts.output_markdown.is_some() {
        unsupported.push("--output-markdown");
    }
    if opts.community_json.is_some() {
        unsupported.push("--community-json");
    }
    if opts.cold_cache {
        unsupported.push("--cold-cache");
    }
    if opts.drop_page_cache {
        unsupported.push("--drop-page-cache");
    }
    if opts.stream_mode.is_some() {
        unsupported.push("--stream-mode");
    }
    if !unsupported.is_empty() {
        return Err(Error::Config(format!(
            "Unsupported flm bench flag(s) for inkling2_loop checkpoints: {}",
            unsupported.join(", ")
        )));
    }
    Ok(())
}

fn open_inkling_backend(
    model_dir: &Path,
    backend_kind: BackendKind,
    slots: Option<usize>,
) -> Result<(InklingBackend, ExecutionPath)> {
    let resolved = crate::backend::resolve_model_dir(model_dir);
    let kv_precision = resolve_effective_kv_precision()?;
    let gpu_options = InklingGpuOptions {
        residency: InklingGpuResidencyMode::Auto,
        streamed_expert_slots: slots,
        ..InklingGpuOptions::default()
    };
    match backend_kind {
        BackendKind::Cpu => {
            let b = InklingBackend::open(&resolved, kv_precision)?;
            Ok((b, ExecutionPath::CpuReference))
        }
        BackendKind::Vulkan => {
            let dev = crate::backend::init_context(BackendKind::Vulkan)?;
            let b = InklingBackend::open_with_device(&resolved, kv_precision, dev, gpu_options)?;
            Ok((b, ExecutionPath::Gpu))
        }
        BackendKind::Wgpu => {
            let dev = crate::backend::init_context(BackendKind::Wgpu)?;
            let b = InklingBackend::open_with_device(&resolved, kv_precision, dev, gpu_options)?;
            Ok((b, ExecutionPath::WebGpu))
        }
        BackendKind::Auto => {
            let dev = crate::backend::init_context(BackendKind::Auto)?;
            match crate::backend::backend_kind_of(dev.as_ref()) {
                BackendKind::Cpu => {
                    let b = InklingBackend::open(&resolved, kv_precision)?;
                    Ok((b, ExecutionPath::CpuReference))
                }
                BackendKind::Vulkan => {
                    let b = InklingBackend::open_with_device(
                        &resolved,
                        kv_precision,
                        dev,
                        gpu_options,
                    )?;
                    Ok((b, ExecutionPath::Gpu))
                }
                BackendKind::Wgpu => {
                    let b = InklingBackend::open_with_device(
                        &resolved,
                        kv_precision,
                        dev,
                        gpu_options,
                    )?;
                    Ok((b, ExecutionPath::WebGpu))
                }
                BackendKind::Auto => Err(Error::Compute(
                    "init_context(Auto) resolved to ambiguous Auto backend".to_owned(),
                )),
            }
        }
    }
}

fn percentile_sorted(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let last = sorted.len() - 1;
    let last_f = usize_as_f64(last);
    let raw_idx = (last_f * pct).round().clamp(0.0, last_f);
    let idx = match format!("{raw_idx:.0}").parse::<usize>() {
        Ok(v) => v.min(last),
        Err(_err) => last,
    };
    if let Some(&v) = sorted.get(idx) {
        return v;
    }
    0.0
}

/// Executes `flm run` over an `inkling2_loop` GGUF checkpoint with live token streaming.
///
/// # Errors
/// Returns [`Error`] if opening the checkpoint, initializing the requested backend, or executing
/// generation fails (no silent CPU fallback on explicit GPU selection).
pub fn run_inkling_generation(args: &RunArgs<'_>) -> Result<()> {
    validate_inkling_run_args(args)?;
    let resolved = crate::backend::resolve_model_dir(args.model_dir);
    let (backend, _exec_path) = open_inkling_backend(&resolved, args.backend, args.slots)?;
    let banner = backend.banner_summary();
    tracing::info!(model = %backend.model_name(), plan = %banner, "Loaded Inkling looped GGUF runner");

    let temp_f64 = args.temp.map_or(0.0, f64::from);
    let top_p_f64 = args.top_p.map_or(1.0, f64::from);
    let gen_cfg = GenerationConfig {
        temperature: temp_f64,
        top_p: top_p_f64,
        top_k: args.top_k.unwrap_or(DEFAULT_TOP_K),
        repetition_penalty: args.repeat_penalty.map(f64::from),
        ..GenerationConfig::default()
    };
    let enable_thinking = args.thinking && !args.no_thinking;
    let formatted_prompt = prepare_inkling_run_prompt(args.prompt, enable_thinking)?;
    let is_greedy = args.greedy || args.temp.is_some_and(|t| t <= 0.0);
    let is_json = crate::output::is_json();
    let stop_seqs = args.stop;
    let mut filter = InklingCliStreamFilter::new(enable_thinking);
    let mut stdout = io::stdout();

    let raw_text = backend
        .generate_stream(
            &formatted_prompt,
            Some(&gen_cfg),
            Some(args.max_tokens),
            args.seed,
            is_greedy,
            &mut |piece, _tok_id| {
                if is_run_interrupted() {
                    return Ok(false);
                }
                let out_delta = filter.push_chunk(piece);
                if stop_seqs
                    .iter()
                    .any(|stop| !stop.is_empty() && filter.visible.contains(stop))
                {
                    return Ok(false);
                }
                if !is_json && !out_delta.is_empty() {
                    stdout
                        .write_all(out_delta.as_bytes())
                        .map_err(|err| err.to_string())?;
                    stdout.flush().map_err(|err| err.to_string())?;
                }
                Ok(true)
            },
        )
        .map_err(Error::Compute)?;
    tracing::debug!(
        raw_bytes = raw_text.len(),
        visible_bytes = filter.visible.len(),
        "Completed Inkling generation stream"
    );

    let tail_delta = filter.finish();
    if !is_json && !tail_delta.is_empty() {
        stdout.write_all(tail_delta.as_bytes())?;
        stdout.flush()?;
    }

    if is_json {
        let gpu_mb = u64_as_f64(backend.gpu_allocated_bytes()) / BYTES_PER_MIB_F64;
        let payload = InklingRunJsonOutput {
            model: resolved.display().to_string(),
            prompt: args.prompt,
            text: filter.rendered.trim(),
            max_tokens: args.max_tokens,
            greedy: is_greedy,
            execution_plan: &banner,
            residency: backend.residency_label(),
            gpu_allocated_mb: gpu_mb,
            context_len: backend.max_context_length(),
        };
        crate::out_json!(&payload);
    } else {
        crate::out_println!();
    }
    Ok(())
}

/// Builds the HTTP serving and agent backends for `flm serve` on an `inkling2_loop` GGUF checkpoint.
///
/// # Errors
/// Returns [`Error`] if opening the checkpoint, initializing the requested backend, or loading the
/// tokenizer fails.
pub fn prepare_inkling_serve_backends(
    args: &ServeArgs<'_>,
    config: &ServeConfig,
) -> Result<(
    Arc<dyn InferenceBackend>,
    Arc<dyn flm_agent::InferenceBackend>,
)> {
    let resolved = crate::backend::resolve_model_dir(args.model_dir);
    let (inkling_raw, _exec_path) = open_inkling_backend(&resolved, args.backend, args.slots)?;
    let inkling = Arc::new(inkling_raw);
    crate::out_println!(
        "Serving Inkling looped MoE model '{}' on {}:{} ({})",
        inkling.model_name(),
        config.host,
        config.port,
        inkling.banner_summary()
    );
    let serve_b: Arc<dyn InferenceBackend> = inkling;
    let agent_b: Arc<dyn flm_agent::InferenceBackend> =
        Arc::new(ServeAgentBackendAdapter::new(Arc::clone(&serve_b)));
    Ok((serve_b, agent_b))
}

struct InklingBenchMetrics {
    load_ms: f64,
    decode_tokens: usize,
    decode_ms: f64,
    pp_tps: f64,
    tg_tps: f64,
    p50_ms: f64,
    p90_ms: f64,
    p99_ms: f64,
    peak_rss_bytes: u64,
    peak_gpu_allocated_bytes: u64,
    gpu_allocated_mb: f64,
    gpu_kv_mb: f64,
    gpu_pool_mb: f64,
    peak_rss_mb: f64,
    cache_hits: u64,
    cache_misses: u64,
    bytes_streamed: u64,
    hit_rate: f64,
    bytes_per_token: f64,
}

fn compute_inkling_bench_metrics(stats: &InklingBenchStats, load_ms: f64) -> InklingBenchMetrics {
    let decode_tokens = stats.decode_latencies_ms.len();
    let decode_ms: f64 = stats.decode_latencies_ms.iter().sum();
    let pp_tps = if stats.prefill_ms > 0.0 {
        usize_as_f64(stats.prompt_tokens) * MS_PER_SEC / stats.prefill_ms
    } else {
        0.0
    };
    let tg_tps = if decode_ms > 0.0 && decode_tokens > 0 {
        usize_as_f64(decode_tokens) * MS_PER_SEC / decode_ms
    } else {
        0.0
    };
    let mut sorted = stats.decode_latencies_ms.clone();
    sorted.sort_by(f64::total_cmp);
    let p50_ms = percentile_sorted(&sorted, PERCENTILE_P50);
    let p90_ms = percentile_sorted(&sorted, PERCENTILE_P90);
    let p99_ms = percentile_sorted(&sorted, PERCENTILE_P99);

    let peak_rss_bytes = get_peak_rss_bytes();
    let gpu_total_bytes = stats.gpu_weight_bytes.saturating_add(stats.gpu_state_bytes);
    let peak_gpu_allocated_bytes = stats.device_peak_allocated_bytes.unwrap_or(gpu_total_bytes);
    let gpu_allocated_mb = u64_as_f64(gpu_total_bytes) / BYTES_PER_MIB_F64;
    let gpu_kv_mb = u64_as_f64(stats.gpu_kv_bytes) / BYTES_PER_MIB_F64;
    let gpu_pool_mb = u64_as_f64(stats.gpu_pool_bytes) / BYTES_PER_MIB_F64;
    let peak_rss_mb = u64_as_f64(peak_rss_bytes) / BYTES_PER_MIB_F64;

    let (cache_hits, cache_misses, bytes_streamed) = match stats.streamed_stats {
        Some(st) => (st.hits, st.misses, st.uploaded_bytes),
        None => (0, 0, 0),
    };
    let total_lookups = cache_hits.saturating_add(cache_misses);
    let hit_rate = if total_lookups > 0 {
        u64_as_f64(cache_hits) / u64_as_f64(total_lookups)
    } else {
        1.0
    };
    let bytes_per_token = if decode_tokens > 0 {
        u64_as_f64(bytes_streamed) / usize_as_f64(decode_tokens)
    } else {
        0.0
    };

    InklingBenchMetrics {
        load_ms,
        decode_tokens,
        decode_ms,
        pp_tps,
        tg_tps,
        p50_ms,
        p90_ms,
        p99_ms,
        peak_rss_bytes,
        peak_gpu_allocated_bytes,
        gpu_allocated_mb,
        gpu_kv_mb,
        gpu_pool_mb,
        peak_rss_mb,
        cache_hits,
        cache_misses,
        bytes_streamed,
        hit_rate,
        bytes_per_token,
    }
}

fn emit_inkling_bench_output(
    resolved: &Path,
    banner: &str,
    kv_label: &'static str,
    json_mode: bool,
    stats: &InklingBenchStats,
    metrics: &InklingBenchMetrics,
) {
    let stage_profile_json = stats.stage_profile.map(|p| InklingStageProfileJson {
        unit: UNIT_MS,
        attn_proj_ms: p.attn_proj_ms,
        nope_attn_ms: p.nope_attn_ms,
        attn_out_ms: p.attn_out_ms,
        moe_nvfp4_ms: p.moe_nvfp4_ms,
        moe_kquant_ms: p.moe_kquant_ms,
        lm_head_ms: p.lm_head_ms,
        total_gpu_ms: p.total_gpu_ms,
        host_record_ms: p.host_record_ms,
        host_wait_ms: p.host_wait_ms,
    });

    if json_mode {
        let out = InklingBenchJsonOutput {
            model: resolved.display().to_string(),
            execution_plan: banner,
            residency: stats.residency,
            kv_precision: kv_label,
            load_ms: metrics.load_ms,
            prompt_tokens: stats.prompt_tokens,
            prefill_ms: stats.prefill_ms,
            pp_tok_per_sec: metrics.pp_tps,
            decode_tokens: metrics.decode_tokens,
            decode_ms: metrics.decode_ms,
            tg_tok_per_sec: metrics.tg_tps,
            p50_ms: metrics.p50_ms,
            p90_ms: metrics.p90_ms,
            p99_ms: metrics.p99_ms,
            gpu_allocated_mb: metrics.gpu_allocated_mb,
            gpu_kv_mb: metrics.gpu_kv_mb,
            gpu_pool_mb: metrics.gpu_pool_mb,
            peak_rss_mb: metrics.peak_rss_mb,
            cache_hits: metrics.cache_hits,
            cache_misses: metrics.cache_misses,
            bytes_streamed: metrics.bytes_streamed,
            text: &stats.generated_text,
            stage_profile: stage_profile_json,
        };
        crate::out_json!(&out);
        return;
    }

    crate::out_println!("Inkling bench: {banner}");
    crate::out_println!(
        "  load: {:.1} ms | pp ({} tok): {:.2} tok/s ({:.1} ms) | tg ({} tok): {:.2} tok/s ({:.1} ms/tok)",
        metrics.load_ms,
        stats.prompt_tokens,
        metrics.pp_tps,
        stats.prefill_ms,
        metrics.decode_tokens,
        metrics.tg_tps,
        if metrics.decode_tokens > 0 {
            metrics.decode_ms / usize_as_f64(metrics.decode_tokens)
        } else {
            0.0
        },
    );
    if metrics.gpu_pool_mb > 0.0 {
        crate::out_println!(
            "  latency p50/p90/p99: {:.1}/{:.1}/{:.1} ms | residency: {} | gpu: {:.1} MiB (kv {:.1} MiB, pool {:.1} MiB) | peak_rss: {:.1} MiB",
            metrics.p50_ms,
            metrics.p90_ms,
            metrics.p99_ms,
            stats.residency,
            metrics.gpu_allocated_mb,
            metrics.gpu_kv_mb,
            metrics.gpu_pool_mb,
            metrics.peak_rss_mb,
        );
    } else {
        crate::out_println!(
            "  latency p50/p90/p99: {:.1}/{:.1}/{:.1} ms | residency: {} | gpu: {:.1} MiB (kv {:.1} MiB) | peak_rss: {:.1} MiB",
            metrics.p50_ms,
            metrics.p90_ms,
            metrics.p99_ms,
            stats.residency,
            metrics.gpu_allocated_mb,
            metrics.gpu_kv_mb,
            metrics.peak_rss_mb,
        );
    }
    if let Some(p) = stats.stage_profile {
        crate::out_println!(
            "  gpu_stages (ms): total={:.2} rec={:.2} wait={:.2} | attn_proj={:.2} nope_attn={:.2} attn_out={:.2} moe_nvfp4={:.2} moe_kq={:.2} lm_head={:.2}",
            p.total_gpu_ms,
            p.host_record_ms,
            p.host_wait_ms,
            p.attn_proj_ms,
            p.nope_attn_ms,
            p.attn_out_ms,
            p.moe_nvfp4_ms,
            p.moe_kquant_ms,
            p.lm_head_ms,
        );
    }
    crate::out_println!("  text: {:?}", stats.generated_text);
}

/// Runs `flm bench` over an `inkling2_loop` checkpoint with default sweep flags.
///
/// # Errors
/// Returns [`Error`] on unsupported flags, model load, backend initialization, or inference failure.
pub fn run_inkling_benchmark(opts: &BenchOptions<'_>) -> Result<BenchmarkReport> {
    run_inkling_benchmark_with_sweep(opts, &LlamaBenchFlags::default())
}

/// Runs `flm bench [<inkling_dir>] [--pp <PP>] [--tg <TG>] [--pg <PP,TG>] [--output json]`
/// natively on an `inkling2_loop` checkpoint without routing through generic `llama_bench`.
///
/// Wraps prompts via `prepare_inkling_run_prompt(..., false)` and strips `<|...|>` control tags
/// via `InklingCliStreamFilter::new(false)` before emitting JSON or human output.
///
/// # Errors
/// Returns [`Error`] on unsupported flags, invalid sweep arguments, model load, backend
/// initialization, or inference failure.
pub fn run_inkling_benchmark_with_sweep(
    opts: &BenchOptions<'_>,
    llama_bench: &LlamaBenchFlags,
) -> Result<BenchmarkReport> {
    validate_inkling_bench_options(opts)?;
    let sweep = resolve_inkling_bench_sweep(llama_bench, opts.tokens)?;
    let resolved = crate::backend::resolve_model_dir(opts.model_dir);
    let t_load = Instant::now();
    let (backend, exec_path) = open_inkling_backend(&resolved, opts.backend, opts.slots)?;
    let load_ms = t_load.elapsed().as_secs_f64() * MS_PER_SEC;
    let banner = backend.banner_summary();
    let kv_label = kv_precision_label(backend.kv_precision())?;
    let prompt = resolve_inkling_bench_prompt_with_counter(opts.prompt, sweep.n_pp, |text| {
        backend
            .encode(text, true)
            .map(|ids| ids.len())
            .map_err(Error::Compute)
    })?;
    let mut stats = backend.benchmark_tokens(
        &prompt,
        opts.warmup_tokens,
        sweep.n_tg,
        opts.profile_tokens > 0,
    )?;
    stats.generated_text = filter_inkling_bench_generated_text(&stats.generated_text);
    let metrics = compute_inkling_bench_metrics(&stats, load_ms);
    emit_inkling_bench_output(
        &resolved,
        &banner,
        kv_label,
        opts.json_output || sweep.output_json || crate::output::is_json(),
        &stats,
        &metrics,
    );

    let mut per_kernel_ms = BTreeMap::new();
    if let Some(p) = stats.stage_profile {
        per_kernel_ms.insert("attn_proj".to_owned(), p.attn_proj_ms);
        per_kernel_ms.insert("nope_attn".to_owned(), p.nope_attn_ms);
        per_kernel_ms.insert("attn_out".to_owned(), p.attn_out_ms);
        per_kernel_ms.insert("moe_nvfp4".to_owned(), p.moe_nvfp4_ms);
        per_kernel_ms.insert("moe_kquant".to_owned(), p.moe_kquant_ms);
        per_kernel_ms.insert("lm_head".to_owned(), p.lm_head_ms);
    }
    let provenance = Provenance {
        vulkan_driver_name: backend.adapter_name(),
        execution_path: exec_path,
        ..Provenance::default()
    };
    Ok(BenchmarkReport {
        provenance,
        mpr: MeasurementProvenanceRecord::default(),
        operating_point: OperatingPoint::default(),
        measured_h: super::bench::MeasuredHitRateDistribution::default(),
        io_identity: None,
        execution_class: if stats.residency == InklingGpuResidencyMode::AllResident.as_str() {
            flm_common::ExecutionClass::ResidentMoe
        } else {
            flm_common::ExecutionClass::StreamedMoe
        },
        host_tier: flm_common::HostTier::T0,
        slot_pool_size: stats.slot_pool_capacity,
        prefetch_depth: 0,
        kv_budget_bytes: stats.gpu_kv_bytes,
        prefill_tok_per_sec: metrics.pp_tps,
        decode_tok_per_sec: metrics.tg_tps,
        prefill_latency_ms: stats.prefill_ms,
        decode_latency_ms: metrics.decode_ms,
        peak_host_rss_bytes: metrics.peak_rss_bytes,
        peak_gpu_allocated_bytes: metrics.peak_gpu_allocated_bytes,
        cache_hits: metrics.cache_hits,
        cache_misses: metrics.cache_misses,
        cache_evictions: 0,
        bytes_streamed: metrics.bytes_streamed,
        bytes_per_token: metrics.bytes_per_token,
        expert_cache_hit_rate: metrics.hit_rate,
        prerouter_hit_rate: 0.0,
        prerouter_overlap_accuracy: 0.0,
        mb_read_per_token: metrics.bytes_per_token / BYTES_PER_MIB_F64,
        per_kernel_ms,
        per_stage_ms: BTreeMap::new(),
        t1_clip_guard_fires: 0,
        coactivation: None,
        energy: super::bench::energy::EnergyMeasurement::default(),
        matmul_plan: MatmulPlanTelemetry::default(),
        decode_insights: None,
        load_insights: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn sample_bench_options(model_dir: &Path) -> BenchOptions<'_> {
        BenchOptions {
            model_dir,
            arch: None,
            tokens: 8,
            warmup_tokens: 1,
            profile_tokens: 0,
            drop_page_cache: false,
            prompt: None,
            json_output: false,
            baseline_path: None,
            output_markdown: None,
            generate_baseline: None,
            community_json: None,
            backend: BackendKind::Cpu,
            no_prerouter: false,
            slots: None,
            cold_cache: false,
            stream_mode: None,
            prefill_ondemand: false,
        }
    }

    #[test]
    fn kv_precision_label_rejects_bf16_and_fp8() {
        assert_eq!(
            kv_precision_label(KvPrecision::F32).expect("f32"),
            KV_LABEL_F32
        );
        assert_eq!(
            kv_precision_label(KvPrecision::WhtKv4).expect("wht-kv4"),
            KV_LABEL_WHT_KV4
        );
        for unsupported in [KvPrecision::Bf16, KvPrecision::Fp8E4m3] {
            let err = kv_precision_label(unsupported).expect_err("must reject unsupported KV");
            assert!(matches!(err, Error::Config(_)));
        }
    }

    #[test]
    fn validate_inkling_run_args_rejects_unsupported_flags() {
        let model_dir = Path::new("/tmp/inkling");
        let base = RunArgs::new(model_dir, "hello");
        assert!(validate_inkling_run_args(&base).is_ok());

        let mut with_grammar = base;
        with_grammar.grammar_file = Some(Path::new("/tmp/grammar.gbnf"));
        let err = validate_inkling_run_args(&with_grammar).expect_err("must reject grammar_file");
        assert!(matches!(err, Error::Config(ref msg) if msg.contains("--grammar-file")));

        let mut with_min_p = base;
        with_min_p.min_p = Some(0.05);
        let err = validate_inkling_run_args(&with_min_p).expect_err("must reject min_p");
        assert!(matches!(err, Error::Config(ref msg) if msg.contains("--min-p")));
    }

    #[test]
    fn validate_inkling_bench_options_rejects_unsupported_flags() {
        let model_dir = Path::new("/tmp/inkling");
        let sample_path = Path::new("/tmp/out");
        let base = sample_bench_options(model_dir);
        assert!(validate_inkling_bench_options(&base).is_ok());

        let mut with_gen = base.clone();
        with_gen.generate_baseline = Some(sample_path);
        assert!(matches!(
            validate_inkling_bench_options(&with_gen),
            Err(Error::Config(ref msg)) if msg.contains("--generate-baseline")
        ));

        let mut with_base = base.clone();
        with_base.baseline_path = Some(sample_path);
        assert!(matches!(
            validate_inkling_bench_options(&with_base),
            Err(Error::Config(ref msg)) if msg.contains("--baseline")
        ));

        let mut with_md = base.clone();
        with_md.output_markdown = Some(sample_path);
        assert!(matches!(
            validate_inkling_bench_options(&with_md),
            Err(Error::Config(ref msg)) if msg.contains("--output-markdown")
        ));

        let mut with_comm = base.clone();
        with_comm.community_json = Some(sample_path);
        assert!(matches!(
            validate_inkling_bench_options(&with_comm),
            Err(Error::Config(ref msg)) if msg.contains("--community-json")
        ));

        let mut with_cold = base.clone();
        with_cold.cold_cache = true;
        assert!(matches!(
            validate_inkling_bench_options(&with_cold),
            Err(Error::Config(ref msg)) if msg.contains("--cold-cache")
        ));

        let mut with_drop = base.clone();
        with_drop.drop_page_cache = true;
        assert!(matches!(
            validate_inkling_bench_options(&with_drop),
            Err(Error::Config(ref msg)) if msg.contains("--drop-page-cache")
        ));

        let mut with_stream = base;
        with_stream.stream_mode = Some(flm_stream::StreamMode::Verify);
        assert!(matches!(
            validate_inkling_bench_options(&with_stream),
            Err(Error::Config(ref msg)) if msg.contains("--stream-mode")
        ));
    }

    #[test]
    fn compute_inkling_bench_metrics_includes_streamed_pool_and_device_peak() {
        const MIB: u64 = 1_048_576;
        let stats = InklingBenchStats {
            prompt_tokens: 16,
            prefill_ms: 40.0,
            decode_latencies_ms: vec![10.0, 20.0, 30.0, 40.0],
            generated_text: "Paris".to_owned(),
            gpu_weight_bytes: 2_000 * MIB,
            gpu_kv_bytes: 336 * MIB,
            gpu_pool_bytes: 1_300 * MIB,
            gpu_state_bytes: 1_700 * MIB,
            device_peak_allocated_bytes: Some(3_900 * MIB),
            slot_pool_capacity: 128,
            residency: InklingGpuResidencyMode::StreamedExperts.as_str(),
            stage_profile: None,
            streamed_stats: Some(flm_model::modules::looped_core::InklingStreamedCacheStats {
                hits: 30,
                misses: 10,
                uploaded_bytes: 40 * MIB,
                pool_bytes: 1_300 * MIB,
            }),
        };
        let metrics = compute_inkling_bench_metrics(&stats, 500.0);
        assert!((metrics.gpu_allocated_mb - 3_700.0).abs() < 1.0e-3);
        assert!((metrics.gpu_kv_mb - 336.0).abs() < 1.0e-3);
        assert!((metrics.gpu_pool_mb - 1_300.0).abs() < 1.0e-3);
        assert_eq!(metrics.peak_gpu_allocated_bytes, 3_900 * MIB);
        assert!((metrics.bytes_per_token - 10.0 * BYTES_PER_MIB_F64).abs() < 1.0);
        assert!((metrics.hit_rate - 0.75).abs() < 1.0e-6);

        let mut no_peak = stats;
        no_peak.device_peak_allocated_bytes = None;
        let fallback_metrics = compute_inkling_bench_metrics(&no_peak, 500.0);
        assert_eq!(fallback_metrics.peak_gpu_allocated_bytes, 3_700 * MIB);
    }

    #[test]
    fn prepare_inkling_run_prompt_wraps_plain_prompt_and_preserves_preformatted() {
        let plain_off = prepare_inkling_run_prompt("Capital of France?", false).expect("off");
        assert_eq!(
            plain_off,
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Capital of France?<|end_message|>"
        );
        let plain_on = prepare_inkling_run_prompt("Capital of France?", true).expect("on");
        assert!(plain_on.contains("Thinking effort level: 0.9"));

        let preformatted = "<|message_user|><|content_text|>Raw<|end_message|>";
        let kept = prepare_inkling_run_prompt(preformatted, false).expect("preformatted");
        assert_eq!(kept, preformatted);
    }

    #[test]
    fn inkling_cli_stream_filter_suppresses_or_wraps_thinking_without_tag_leaks() {
        let raw_stream = concat!(
            "<|message_model|><|content_thinking|>Brief check.<|end_message|>",
            "<|message_model|><|content_text|>The capital of France is Paris.<|end_message|>",
            "<|content_model_end_sampling|>"
        );
        for chunk_len in [1usize, 3, 7, raw_stream.len()] {
            let mut hidden = InklingCliStreamFilter::new(false);
            let mut shown = InklingCliStreamFilter::new(true);
            let mut out_hidden = String::new();
            let mut out_shown = String::new();
            let mut pos = 0;
            while pos < raw_stream.len() {
                let end = (pos + chunk_len).min(raw_stream.len());
                let chunk = &raw_stream[pos..end];
                out_hidden.push_str(&hidden.push_chunk(chunk));
                out_shown.push_str(&shown.push_chunk(chunk));
                pos = end;
            }
            out_hidden.push_str(&hidden.finish());
            out_shown.push_str(&shown.finish());

            assert_eq!(out_hidden, "The capital of France is Paris.");
            assert!(!out_hidden.contains("<|"));
            assert_eq!(
                out_shown,
                "<think>\nBrief check.\n</think>\n\nThe capital of France is Paris."
            );
            assert!(!out_shown.contains("<|"));
        }
    }
}
