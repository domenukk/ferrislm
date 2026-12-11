//! Phase tracing spans and Chrome Trace Event Format (`--trace`) export for `TtftBreakdown` (`L153.G.6`).

use std::{collections::BTreeMap, path::Path, time::Duration};

use flm_common::{Error, Result};
use flm_runtime::{ReuseOutcome, TtftBreakdown};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Root span / event name covering a single TTFT request (`L153.G.6`).
pub const TRACE_ROOT_SPAN_NAME: &str = "ttft_request";
/// Phase span name for weight mount (`TtftBreakdown::mount`).
pub const PHASE_MOUNT: &str = "mount";
/// Phase span name for background warm-up wait (`TtftBreakdown::warm_up_wait`).
pub const PHASE_WARM_UP: &str = "warm_up";
/// Phase span name for template rendering and prompt tokenization (`TtftBreakdown::prepare`).
pub const PHASE_PREPARE: &str = "prepare";
/// Phase span name for prefix-cache lookup (`TtftBreakdown::prefix_lookup`).
pub const PHASE_PREFIX_LOOKUP: &str = "prefix_lookup";
/// Phase span name for session state attach/restore (`TtftBreakdown::restore`).
pub const PHASE_RESTORE: &str = "restore";
/// Phase span name for prompt prefill (`TtftBreakdown::prefill`).
pub const PHASE_PREFILL: &str = "prefill";
/// Phase span name for first-token sampling (`TtftBreakdown::first_sample`).
pub const PHASE_FIRST_SAMPLE: &str = "first_sample";
/// Child span / event name for each prefill chunk inside `prefill` (`L153.G.6`).
pub const CHUNK_SPAN_NAME: &str = "prefill_chunk";

/// Canonical ordered list of the 7 `TtftBreakdown` phase span names (`L153.G.6`).
pub const TRACE_PHASE_NAMES: [&str; 7] = [
    PHASE_MOUNT,
    PHASE_WARM_UP,
    PHASE_PREPARE,
    PHASE_PREFIX_LOOKUP,
    PHASE_RESTORE,
    PHASE_PREFILL,
    PHASE_FIRST_SAMPLE,
];

const CHROME_COMPLETE_EVENT_PHASE: &str = "X";
const CATEGORY_TTFT_PHASE: &str = "ttft.phase";
const CATEGORY_TTFT_CHUNK: &str = "ttft.chunk";
const DEFAULT_TRACE_PID: u32 = 1;
const DEFAULT_TRACE_TID: u32 = 1;
const ARG_HOST_SYNCS: &str = "host_syncs";
const ARG_DISPATCHES: &str = "dispatches";
const ARG_CHUNK_INDEX: &str = "chunk_index";
const ARG_TOKENS: &str = "tokens";
const ARG_PARENT: &str = "parent";
const DEFAULT_DISPATCHES_PER_CHUNK: u32 = 32;
const DEFAULT_SYNTHETIC_PROMPT_TOKENS: u32 = 128;
const DEFAULT_SYNTHETIC_CHUNKS: u32 = 2;
const DEFAULT_SYNTHETIC_PREFILL_MS: u64 = 16;
const DEFAULT_SYNTHETIC_PREPARE_MS: u64 = 2;
const DEFAULT_SYNTHETIC_SAMPLE_MS: u64 = 1;

/// Per-chunk prefill telemetry record emitted inside the `prefill` phase span (`L153.G.6`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefillChunkTraceRecord {
    /// Zero-based prefill chunk index.
    pub chunk_index: u32,
    /// Number of tokens processed in this prefill chunk.
    pub tokens: u32,
    /// Wall-clock duration of this prefill chunk.
    pub duration: Duration,
    /// Number of host-GPU synchronizations performed during this chunk.
    pub host_syncs: u32,
    /// Number of GPU compute dispatches recorded during this chunk.
    pub dispatches: u32,
}

/// Summary of an emitted `tracing` span and its parent relationship (`L153.G.6`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecordedTraceSpan {
    /// Span name (`ttft_request`, phase name, or `prefill_chunk`).
    pub name: String,
    /// Parent span name (`None` for `ttft_request`).
    pub parent_name: Option<String>,
    /// Span duration in microseconds.
    pub duration_us: u64,
    /// Structured `host_syncs` field when recorded on this span.
    pub host_syncs: Option<u32>,
    /// Structured `dispatches` field when recorded on this span.
    pub dispatches: Option<u32>,
}

/// A single Chrome Trace Event Format (`traceEvents`) entry (`L153.G.6`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChromeTraceEvent {
    /// Event name.
    pub name: String,
    /// Event category (`ttft.phase` or `ttft.chunk`).
    pub cat: String,
    /// Chrome trace event phase (`"X"` for complete events).
    pub ph: String,
    /// Start timestamp in microseconds relative to request start.
    pub ts: u64,
    /// Event duration in microseconds.
    pub dur: u64,
    /// Process identifier.
    pub pid: u32,
    /// Thread identifier.
    pub tid: u32,
    /// Explicit parent span name for hierarchy verification.
    pub parent_name: Option<String>,
    /// Structured event arguments (including `host_syncs` and `dispatches` on chunks).
    pub args: BTreeMap<String, Value>,
}

/// Top-level Chrome Trace Event Format JSON document (`L153.G.6`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChromeTraceDocument {
    /// Ordered list of Chrome trace events.
    #[serde(rename = "traceEvents")]
    pub trace_events: Vec<ChromeTraceEvent>,
}

fn duration_to_us(d: Duration) -> u64 {
    match u64::try_from(d.as_micros()).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u64::MAX,
    }
}

const fn phase_durations(b: &TtftBreakdown) -> [(&'static str, Duration); 7] {
    [
        (PHASE_MOUNT, b.mount),
        (PHASE_WARM_UP, b.warm_up_wait),
        (PHASE_PREPARE, b.prepare),
        (PHASE_PREFIX_LOOKUP, b.prefix_lookup),
        (PHASE_RESTORE, b.restore),
        (PHASE_PREFILL, b.prefill),
        (PHASE_FIRST_SAMPLE, b.first_sample),
    ]
}

static SPAN_EMIT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Emit nested `tracing` spans for `breakdown` phases and `chunks`, returning the recorded hierarchy (`L153.G.6`).
#[must_use]
pub fn record_ttft_breakdown_tracing_spans(
    breakdown: &TtftBreakdown,
    chunks: &[PrefillChunkTraceRecord],
) -> Vec<RecordedTraceSpan> {
    let _emit_guard = match SPAN_EMIT_LOCK.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    tracing::callsite::rebuild_interest_cache();
    let total_us = duration_to_us(super::ttft::total_ttft_duration(breakdown));
    let mut recorded = Vec::with_capacity(1 + TRACE_PHASE_NAMES.len() + chunks.len());
    let req_span = tracing::info_span!(
        "ttft_request",
        prompt_tokens = breakdown.prompt_tokens,
        reused_tokens = breakdown.reused_tokens,
        pipeline_compiles = breakdown.pipeline_compiles,
        host_syncs = breakdown.host_syncs,
        prefill_chunks = breakdown.prefill_chunks,
        duration_us = total_us,
    );
    req_span.in_scope(|| {
        recorded.push(RecordedTraceSpan {
            name: TRACE_ROOT_SPAN_NAME.to_owned(),
            parent_name: None,
            duration_us: total_us,
            host_syncs: Some(breakdown.host_syncs),
            dispatches: None,
        });
        for (phase_name, phase_dur) in phase_durations(breakdown) {
            let dur_us = duration_to_us(phase_dur);
            let phase_span =
                tracing::info_span!("ttft_phase", phase = phase_name, duration_us = dur_us);
            phase_span.in_scope(|| {
                recorded.push(RecordedTraceSpan {
                    name: phase_name.to_owned(),
                    parent_name: Some(TRACE_ROOT_SPAN_NAME.to_owned()),
                    duration_us: dur_us,
                    host_syncs: None,
                    dispatches: None,
                });
                if phase_name == PHASE_PREFILL {
                    for chunk in chunks {
                        let chunk_us = duration_to_us(chunk.duration);
                        let chunk_span = tracing::info_span!(
                            "prefill_chunk",
                            chunk_index = chunk.chunk_index,
                            tokens = chunk.tokens,
                            duration_us = chunk_us,
                            host_syncs = chunk.host_syncs,
                            dispatches = chunk.dispatches,
                        );
                        chunk_span.in_scope(|| {
                            tracing::debug!(
                                chunk_index = chunk.chunk_index,
                                host_syncs = chunk.host_syncs,
                                dispatches = chunk.dispatches,
                                "recorded prefill chunk span"
                            );
                            recorded.push(RecordedTraceSpan {
                                name: CHUNK_SPAN_NAME.to_owned(),
                                parent_name: Some(PHASE_PREFILL.to_owned()),
                                duration_us: chunk_us,
                                host_syncs: Some(chunk.host_syncs),
                                dispatches: Some(chunk.dispatches),
                            });
                        });
                    }
                }
            });
        }
    });
    recorded
}

/// Build a Chrome Trace Event Format document from `breakdown` and per-chunk records (`L153.G.6`).
#[must_use]
pub fn build_ttft_chrome_trace(
    breakdown: &TtftBreakdown,
    chunks: &[PrefillChunkTraceRecord],
) -> ChromeTraceDocument {
    let total_us = duration_to_us(super::ttft::total_ttft_duration(breakdown));
    let mut events = Vec::with_capacity(1 + TRACE_PHASE_NAMES.len() + chunks.len());
    let mut root_args = BTreeMap::new();
    root_args.insert(ARG_HOST_SYNCS.to_owned(), Value::from(breakdown.host_syncs));
    events.push(ChromeTraceEvent {
        name: TRACE_ROOT_SPAN_NAME.to_owned(),
        cat: CATEGORY_TTFT_PHASE.to_owned(),
        ph: CHROME_COMPLETE_EVENT_PHASE.to_owned(),
        ts: 0,
        dur: total_us,
        pid: DEFAULT_TRACE_PID,
        tid: DEFAULT_TRACE_TID,
        parent_name: None,
        args: root_args,
    });
    let mut cursor_us = 0_u64;
    for (phase_name, phase_dur) in phase_durations(breakdown) {
        let dur_us = duration_to_us(phase_dur);
        let mut phase_args = BTreeMap::new();
        phase_args.insert(ARG_PARENT.to_owned(), Value::from(TRACE_ROOT_SPAN_NAME));
        events.push(ChromeTraceEvent {
            name: phase_name.to_owned(),
            cat: CATEGORY_TTFT_PHASE.to_owned(),
            ph: CHROME_COMPLETE_EVENT_PHASE.to_owned(),
            ts: cursor_us,
            dur: dur_us,
            pid: DEFAULT_TRACE_PID,
            tid: DEFAULT_TRACE_TID,
            parent_name: Some(TRACE_ROOT_SPAN_NAME.to_owned()),
            args: phase_args,
        });
        if phase_name == PHASE_PREFILL {
            let mut chunk_cursor_us = cursor_us;
            let prefill_end_us = cursor_us.saturating_add(dur_us);
            for chunk in chunks {
                let clamped_us = duration_to_us(chunk.duration)
                    .min(prefill_end_us.saturating_sub(chunk_cursor_us));
                let mut chunk_args = BTreeMap::new();
                chunk_args.insert(ARG_PARENT.to_owned(), Value::from(PHASE_PREFILL));
                chunk_args.insert(ARG_CHUNK_INDEX.to_owned(), Value::from(chunk.chunk_index));
                chunk_args.insert(ARG_TOKENS.to_owned(), Value::from(chunk.tokens));
                chunk_args.insert(ARG_HOST_SYNCS.to_owned(), Value::from(chunk.host_syncs));
                chunk_args.insert(ARG_DISPATCHES.to_owned(), Value::from(chunk.dispatches));
                events.push(ChromeTraceEvent {
                    name: CHUNK_SPAN_NAME.to_owned(),
                    cat: CATEGORY_TTFT_CHUNK.to_owned(),
                    ph: CHROME_COMPLETE_EVENT_PHASE.to_owned(),
                    ts: chunk_cursor_us,
                    dur: clamped_us,
                    pid: DEFAULT_TRACE_PID,
                    tid: DEFAULT_TRACE_TID,
                    parent_name: Some(PHASE_PREFILL.to_owned()),
                    args: chunk_args,
                });
                chunk_cursor_us = chunk_cursor_us.saturating_add(clamped_us);
            }
        }
        cursor_us = cursor_us.saturating_add(dur_us);
    }
    ChromeTraceDocument {
        trace_events: events,
    }
}

/// Validate span nesting and required per-chunk `host_syncs` / `dispatches` counters (`L153.G.6`).
///
/// # Errors
/// Returns [`Error::Config`] if any phase or chunk span is missing, improperly nested, or missing counters.
pub fn validate_ttft_chrome_trace_nesting(doc: &ChromeTraceDocument) -> Result<()> {
    let root = doc
        .trace_events
        .iter()
        .find(|e| e.name == TRACE_ROOT_SPAN_NAME)
        .ok_or_else(|| Error::Config("missing root ttft_request span".to_owned()))?;
    let root_end = root.ts.saturating_add(root.dur);
    for expected_phase in TRACE_PHASE_NAMES {
        let ev = doc
            .trace_events
            .iter()
            .find(|e| e.name == expected_phase)
            .ok_or_else(|| Error::Config(format!("missing TTFT phase span `{expected_phase}`")))?;
        if ev.parent_name.as_deref() != Some(TRACE_ROOT_SPAN_NAME)
            || ev.ts < root.ts
            || ev.ts.saturating_add(ev.dur) > root_end
        {
            return Err(Error::Config(format!(
                "phase `{expected_phase}` not nested in `{TRACE_ROOT_SPAN_NAME}`"
            )));
        }
    }
    let prefill_ev = doc
        .trace_events
        .iter()
        .find(|e| e.name == PHASE_PREFILL)
        .ok_or_else(|| Error::Config("missing prefill phase span".to_owned()))?;
    let prefill_end = prefill_ev.ts.saturating_add(prefill_ev.dur);
    let chunk_events: Vec<&ChromeTraceEvent> = doc
        .trace_events
        .iter()
        .filter(|e| e.name == CHUNK_SPAN_NAME)
        .collect();
    if chunk_events.is_empty() {
        return Err(Error::Config(
            "expected at least one nested `prefill_chunk` span inside `prefill`".to_owned(),
        ));
    }
    for chunk_ev in chunk_events {
        if chunk_ev.parent_name.as_deref() != Some(PHASE_PREFILL)
            || chunk_ev.ts < prefill_ev.ts
            || chunk_ev.ts.saturating_add(chunk_ev.dur) > prefill_end
        {
            return Err(Error::Config(
                "prefill_chunk span not nested inside `prefill`".to_owned(),
            ));
        }
        if !chunk_ev.args.get(ARG_HOST_SYNCS).is_some_and(Value::is_u64)
            || !chunk_ev.args.get(ARG_DISPATCHES).is_some_and(Value::is_u64)
        {
            return Err(Error::Config(
                "prefill_chunk span missing `host_syncs` or `dispatches` counter".to_owned(),
            ));
        }
    }
    Ok(())
}

/// Synthesize per-chunk trace records from a [`TtftBreakdown`] summary (`L153.G.6`).
#[must_use]
pub fn synthesize_chunks_from_breakdown(b: &TtftBreakdown) -> Vec<PrefillChunkTraceRecord> {
    let chunk_count = b.prefill_chunks.max(1);
    let tokens_per_chunk = super::ttft::new_suffix_tokens(b)
        .max(1)
        .div_euclid(chunk_count)
        .max(1);
    let per_chunk_us = duration_to_us(b.prefill).div_euclid(u64::from(chunk_count));
    (0..chunk_count)
        .map(|idx| PrefillChunkTraceRecord {
            chunk_index: idx,
            tokens: tokens_per_chunk,
            duration: Duration::from_micros(per_chunk_us),
            host_syncs: if idx + 1 == chunk_count {
                b.host_syncs.max(1)
            } else {
                0
            },
            dispatches: DEFAULT_DISPATCHES_PER_CHUNK,
        })
        .collect()
}

/// Default synthetic [`TtftBreakdown`] for standalone `flm bench ttft --trace <OUT_JSON>` invocations.
#[must_use]
pub const fn default_synthetic_ttft_breakdown() -> TtftBreakdown {
    TtftBreakdown {
        mount: Duration::ZERO,
        warm_up_wait: Duration::ZERO,
        prepare: Duration::from_millis(DEFAULT_SYNTHETIC_PREPARE_MS),
        prefix_lookup: Duration::ZERO,
        restore: Duration::ZERO,
        prefill: Duration::from_millis(DEFAULT_SYNTHETIC_PREFILL_MS),
        first_sample: Duration::from_millis(DEFAULT_SYNTHETIC_SAMPLE_MS),
        prompt_tokens: DEFAULT_SYNTHETIC_PROMPT_TOKENS,
        reused_tokens: 0,
        reuse_outcome: ReuseOutcome::Cold,
        pipeline_compiles: 0,
        host_syncs: 1,
        prefill_chunks: DEFAULT_SYNTHETIC_CHUNKS,
    }
}

fn init_trace_capture_engine(
    model_dir: Option<&Path>,
) -> Result<std::sync::Arc<flm_engine::Engine>> {
    if let Some(dir) = model_dir {
        Ok(std::sync::Arc::new(crate::backend::load_engine_with_slots(
            dir,
            None,
            crate::backend::BackendKind::Vulkan,
            true,
            None,
        )?))
    } else {
        let seeded =
            crate::cmd::eval::build_seeded_test_engine(crate::cmd::eval::GOLDEN_SEEDED_MODEL_SEED)?;
        match crate::backend::init_context(crate::backend::BackendKind::Vulkan) {
            Ok(ctx) => {
                let mut cfg = seeded.model.config.clone();
                cfg.max_position_embeddings = 2048;
                Ok(std::sync::Arc::new(flm_engine::Engine::with_dummy(
                    ctx,
                    &cfg,
                    std::sync::Arc::clone(&seeded.tokenizer),
                )?))
            }
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    "Vulkan context unavailable for trace capture; using seeded CPU engine"
                );
                Ok(std::sync::Arc::new(seeded))
            }
        }
    }
}

/// Capture a real [`TtftBreakdown`] and per-chunk [`PrefillChunkTraceRecord`]s from a live [`flm_runtime::Runtime`] and [`flm_engine::Engine`] prefill run (`L153.G.6`).
///
/// # Errors
/// Returns [`Error`] if engine initialization or runtime prefill execution fails.
pub fn capture_real_runtime_ttft_trace(
    model_dir: Option<&Path>,
) -> Result<(TtftBreakdown, Vec<PrefillChunkTraceRecord>)> {
    let engine = init_trace_capture_engine(model_dir)?;
    let prompt_tokens: Vec<u32> = (0..32_u32).map(|i| (i % 60) + 1).collect();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| Error::Compute(format!("tokio runtime build failed: {e}")))?;

    let breakdown = rt.block_on(async {
        let runtime = flm_runtime::Runtime::new(
            std::sync::Arc::clone(&engine),
            flm_runtime::RuntimeOptions::default(),
        )
        .map_err(|e| Error::Compute(format!("Runtime::new failed: {e}")))?;
        let req = flm_runtime::GenerateRequest {
            prompt_tokens: Some(prompt_tokens.clone()),
            max_tokens: Some(1),
            greedy: true,
            session_id: Some(flm_runtime::SessionId::new("ttft_trace_capture")),
            ..flm_runtime::GenerateRequest::default()
        };
        let mut handle = runtime
            .submit(req)
            .map_err(|e| Error::Compute(format!("runtime submit failed: {e}")))?;
        let mut bd_opt = None;
        while let Some(ev) = handle.recv().await {
            match ev {
                flm_runtime::TokenEvent::TtftBreakdown { breakdown } => bd_opt = Some(breakdown),
                flm_runtime::TokenEvent::Done { .. } => break,
                flm_runtime::TokenEvent::Failed(err) => {
                    return Err(Error::Compute(format!(
                        "trace runtime prefill failed: {err}"
                    )));
                }
                _ => {}
            }
        }
        runtime.shutdown();
        bd_opt.ok_or_else(|| {
            Error::Compute("missing TtftBreakdown from runtime trace run".to_owned())
        })
    })?;

    let chunk_size = flm_engine::PrefillChunkSize::new(16)?;
    let mut state = engine.create_session()?;
    let mut logits = vec![0.0_f32; engine.model.config.vocab_size];
    let raw_slices: Vec<&[u32]> = prompt_tokens.chunks(chunk_size.get()).collect();
    let mut chunks = Vec::with_capacity(raw_slices.len());

    for (idx, slice) in raw_slices.iter().enumerate() {
        let syncs_before = flm_engine::prefill_host_syncs_total();
        let attn_before = flm_engine::prefill::prefill_attention_dispatch_groups_total();
        let mlp_before = flm_engine::prefill::prefill_mlp_dispatch_groups_total();
        let start = std::time::Instant::now();
        if idx + 1 < raw_slices.len() {
            flm_engine::prefill::prefill_intermediate_chunk(
                &engine.model,
                slice,
                &mut state,
                Some(chunk_size),
            )?;
        } else {
            flm_engine::prefill(
                &engine.model,
                slice,
                &mut state,
                Some(chunk_size),
                &mut logits,
            )?;
        }
        let elapsed_us = duration_to_us(start.elapsed());
        let syncs_delta = flm_engine::prefill_host_syncs_total().saturating_sub(syncs_before);
        let attn_delta = flm_engine::prefill::prefill_attention_dispatch_groups_total()
            .saturating_sub(attn_before);
        let mlp_delta =
            flm_engine::prefill::prefill_mlp_dispatch_groups_total().saturating_sub(mlp_before);
        let dispatches_total = attn_delta.saturating_add(mlp_delta);
        chunks.push(PrefillChunkTraceRecord {
            chunk_index: match u32::try_from(idx).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            },
            tokens: match u32::try_from(slice.len()).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 1,
            },
            duration: Duration::from_micros(elapsed_us),
            host_syncs: match u32::try_from(syncs_delta).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 1,
            },
            dispatches: match u32::try_from(dispatches_total) {
                Ok(val) => val,
                Err(_overflow) => DEFAULT_DISPATCHES_PER_CHUNK,
            },
        });
    }

    Ok((breakdown, chunks))
}

/// Emit `tracing` spans, build and validate the Chrome trace document, and write it as JSON to `out_path` (`L153.G.6`).
///
/// # Errors
/// Returns [`Error::Config`] if nesting validation, JSON serialization, or file writing fails.
pub fn export_ttft_chrome_trace_json(
    breakdown: &TtftBreakdown,
    chunks: &[PrefillChunkTraceRecord],
    out_path: &Path,
) -> Result<ChromeTraceDocument> {
    let recorded = record_ttft_breakdown_tracing_spans(breakdown, chunks);
    if recorded.is_empty() {
        return Err(Error::Config(
            "no TTFT tracing spans were recorded".to_owned(),
        ));
    }
    let doc = build_ttft_chrome_trace(breakdown, chunks);
    validate_ttft_chrome_trace_nesting(&doc)?;
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| {
            Error::Config(format!(
                "failed to create parent directory {}: {e}",
                parent.display()
            ))
        })?;
    }
    let json = serde_json::to_string_pretty(&doc)
        .map_err(|e| Error::Config(format!("failed to serialize Chrome trace JSON: {e}")))?;
    std::fs::write(out_path, json).map_err(|e| {
        Error::Config(format!(
            "failed to write Chrome trace JSON to {}: {e}",
            out_path.display()
        ))
    })?;
    Ok(doc)
}
