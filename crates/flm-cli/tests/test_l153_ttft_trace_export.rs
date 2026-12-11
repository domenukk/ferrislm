// verification-level: V5
//! Acceptance tests for TTFT phase `tracing` spans and Chrome trace export (`flm bench ttft --trace`, `L153.G.6`).
#![cfg(test)]

use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use flm_cli::cmd::bench::{
    BenchTtftArgs, CHUNK_SPAN_NAME, ChromeTraceDocument, PHASE_FIRST_SAMPLE, PHASE_MOUNT,
    PHASE_PREFILL, PHASE_PREFIX_LOOKUP, PHASE_PREPARE, PHASE_RESTORE, PHASE_WARM_UP,
    PrefillChunkTraceRecord, TRACE_PHASE_NAMES, TRACE_ROOT_SPAN_NAME, build_ttft_chrome_trace,
    export_ttft_chrome_trace_json, record_ttft_breakdown_tracing_spans, run_bench_ttft,
    validate_ttft_chrome_trace_nesting,
};
use flm_runtime::{ReuseOutcome, TtftBreakdown};
use tracing::{
    Id, Subscriber,
    field::{Field, Visit},
    span::{Attributes, Record},
};
use tracing_subscriber::{Layer, layer::Context, prelude::*, registry::LookupSpan};

const MOUNT_MS: u64 = 3;
const WARM_UP_MS: u64 = 2;
const PREPARE_MS: u64 = 4;
const PREFIX_LOOKUP_MS: u64 = 1;
const RESTORE_MS: u64 = 2;
const PREFILL_MS: u64 = 20;
const FIRST_SAMPLE_MS: u64 = 3;
const PROMPT_TOKENS: u32 = 512;
const REUSED_TOKENS: u32 = 128;
const PIPELINE_COMPILES: u32 = 0;
const TOTAL_HOST_SYNCS: u32 = 1;
const CHUNK_COUNT: u32 = 2;
const CHUNK_0_INDEX: u32 = 0;
const CHUNK_1_INDEX: u32 = 1;
const CHUNK_TOKENS: u32 = 192;
const CHUNK_0_MS: u64 = 9;
const CHUNK_1_MS: u64 = 11;
const CHUNK_0_HOST_SYNCS: u32 = 0;
const CHUNK_1_HOST_SYNCS: u32 = 1;
const CHUNK_0_DISPATCHES: u32 = 28;
const CHUNK_1_DISPATCHES: u32 = 36;
const TRACE_OUT_FILENAME: &str = "ttft_trace_out.json";
const CLI_TRACE_OUT_FILENAME: &str = "cli_ttft_trace_out.json";

#[derive(Debug, Clone)]
struct CapturedSpan {
    name: String,
    parent_name: Option<String>,
    fields: std::collections::BTreeMap<String, u64>,
}

#[derive(Default)]
struct U64FieldVisitor {
    values: std::collections::BTreeMap<String, u64>,
}

impl Visit for U64FieldVisitor {
    fn record_u64(&mut self, field: &Field, value: u64) {
        self.values.insert(field.name().to_owned(), value);
    }

    fn record_debug(&mut self, _field: &Field, _value: &dyn std::fmt::Debug) {}
}

struct SpanCaptureLayer {
    spans: Arc<Mutex<Vec<CapturedSpan>>>,
}

impl<S> Layer<S> for SpanCaptureLayer
where
    S: Subscriber + for<'a> LookupSpan<'a>,
{
    fn on_new_span(&self, attrs: &Attributes<'_>, id: &Id, ctx: Context<'_, S>) {
        let mut visitor = U64FieldVisitor::default();
        attrs.record(&mut visitor);
        let parent_name = ctx
            .span(id)
            .and_then(|s| s.parent())
            .map(|p| p.name().to_owned());
        match self.spans.lock() {
            Ok(mut guard) => {
                guard.push(CapturedSpan {
                    name: attrs.metadata().name().to_owned(),
                    parent_name,
                    fields: visitor.values,
                });
            }
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "Captured spans lock poisoned");
            }
        }
    }

    fn on_record(&self, _id: &Id, _values: &Record<'_>, _ctx: Context<'_, S>) {}
}

const fn sample_breakdown() -> TtftBreakdown {
    TtftBreakdown {
        mount: Duration::from_millis(MOUNT_MS),
        warm_up_wait: Duration::from_millis(WARM_UP_MS),
        prepare: Duration::from_millis(PREPARE_MS),
        prefix_lookup: Duration::from_millis(PREFIX_LOOKUP_MS),
        restore: Duration::from_millis(RESTORE_MS),
        prefill: Duration::from_millis(PREFILL_MS),
        first_sample: Duration::from_millis(FIRST_SAMPLE_MS),
        prompt_tokens: PROMPT_TOKENS,
        reused_tokens: REUSED_TOKENS,
        reuse_outcome: ReuseOutcome::Extension,
        pipeline_compiles: PIPELINE_COMPILES,
        host_syncs: TOTAL_HOST_SYNCS,
        prefill_chunks: CHUNK_COUNT,
    }
}

fn sample_chunks() -> Vec<PrefillChunkTraceRecord> {
    vec![
        PrefillChunkTraceRecord {
            chunk_index: CHUNK_0_INDEX,
            tokens: CHUNK_TOKENS,
            duration: Duration::from_millis(CHUNK_0_MS),
            host_syncs: CHUNK_0_HOST_SYNCS,
            dispatches: CHUNK_0_DISPATCHES,
        },
        PrefillChunkTraceRecord {
            chunk_index: CHUNK_1_INDEX,
            tokens: CHUNK_TOKENS,
            duration: Duration::from_millis(CHUNK_1_MS),
            host_syncs: CHUNK_1_HOST_SYNCS,
            dispatches: CHUNK_1_DISPATCHES,
        },
    ]
}

#[test]
fn test_l153_ttft_tracing_spans_and_chunk_counters_nested() {
    let breakdown = sample_breakdown();
    let chunks = sample_chunks();
    let captured: Arc<Mutex<Vec<CapturedSpan>>> = Arc::new(Mutex::new(Vec::new()));
    let subscriber = tracing_subscriber::registry().with(SpanCaptureLayer {
        spans: Arc::clone(&captured),
    });

    let recorded = tracing::subscriber::with_default(subscriber, || {
        record_ttft_breakdown_tracing_spans(&breakdown, &chunks)
    });

    let root = recorded
        .iter()
        .find(|s| s.name == TRACE_ROOT_SPAN_NAME)
        .expect("root ttft_request span must be recorded");
    assert_eq!(root.parent_name, None);

    for expected_phase in [
        PHASE_MOUNT,
        PHASE_WARM_UP,
        PHASE_PREPARE,
        PHASE_PREFIX_LOOKUP,
        PHASE_RESTORE,
        PHASE_PREFILL,
        PHASE_FIRST_SAMPLE,
    ] {
        let phase_span = recorded
            .iter()
            .find(|s| s.name == expected_phase)
            .expect("every TtftBreakdown phase span must be recorded");
        assert_eq!(
            phase_span.parent_name.as_deref(),
            Some(TRACE_ROOT_SPAN_NAME)
        );
    }

    let chunk_spans: Vec<_> = recorded
        .iter()
        .filter(|s| s.name == CHUNK_SPAN_NAME)
        .collect();
    assert_eq!(chunk_spans.len(), chunks.len());
    assert_eq!(chunk_spans[0].parent_name.as_deref(), Some(PHASE_PREFILL));
    assert_eq!(chunk_spans[0].host_syncs, Some(CHUNK_0_HOST_SYNCS));
    assert_eq!(chunk_spans[0].dispatches, Some(CHUNK_0_DISPATCHES));
    assert_eq!(chunk_spans[1].parent_name.as_deref(), Some(PHASE_PREFILL));
    assert_eq!(chunk_spans[1].host_syncs, Some(CHUNK_1_HOST_SYNCS));
    assert_eq!(chunk_spans[1].dispatches, Some(CHUNK_1_DISPATCHES));

    let live_spans = captured.lock().expect("lock captured spans").clone();
    let live_chunks: Vec<_> = live_spans
        .iter()
        .filter(|s| s.name == CHUNK_SPAN_NAME)
        .collect();
    assert_eq!(live_chunks.len(), chunks.len());
    for (idx, live_chunk) in live_chunks.iter().enumerate() {
        assert_eq!(live_chunk.parent_name.as_deref(), Some("ttft_phase"));
        assert_eq!(
            live_chunk.fields.get("host_syncs").copied(),
            Some(u64::from(chunks[idx].host_syncs))
        );
        assert_eq!(
            live_chunk.fields.get("dispatches").copied(),
            Some(u64::from(chunks[idx].dispatches))
        );
    }
}

#[test]
fn test_l153_ttft_chrome_trace_export_and_cli_flag_roundtrip() {
    let breakdown = sample_breakdown();
    let chunks = sample_chunks();
    let tmp = tempfile::tempdir().expect("create tempdir");
    let out_path = tmp.path().join(TRACE_OUT_FILENAME);

    let exported = export_ttft_chrome_trace_json(&breakdown, &chunks, &out_path)
        .expect("export Chrome trace JSON");
    validate_ttft_chrome_trace_nesting(&exported).expect("nesting must validate");
    assert_eq!(
        exported.trace_events.len(),
        1 + TRACE_PHASE_NAMES.len() + chunks.len()
    );

    let raw = std::fs::read_to_string(&out_path).expect("read exported trace JSON");
    let roundtrip: ChromeTraceDocument =
        serde_json::from_str(&raw).expect("deserialize ChromeTraceDocument");
    assert_eq!(roundtrip, exported);
    validate_ttft_chrome_trace_nesting(&roundtrip).expect("roundtrip nesting must validate");

    let no_chunk_doc = build_ttft_chrome_trace(&breakdown, &[]);
    let err = validate_ttft_chrome_trace_nesting(&no_chunk_doc)
        .expect_err("removing prefill_chunk spans must fail nesting validation");
    assert!(err.to_string().contains(CHUNK_SPAN_NAME));

    let cli_trace_path = tmp.path().join(CLI_TRACE_OUT_FILENAME);
    let args = BenchTtftArgs {
        check: None,
        trace: Some(cli_trace_path.clone()),
        ..BenchTtftArgs::default()
    };
    let report = run_bench_ttft(&args, true).expect("flm bench ttft --trace must succeed");
    assert!(report.passed());
    let cli_raw = std::fs::read_to_string(&cli_trace_path).expect("read CLI trace output");
    let cli_doc: ChromeTraceDocument =
        serde_json::from_str(&cli_raw).expect("deserialize CLI Chrome trace");
    validate_ttft_chrome_trace_nesting(&cli_doc).expect("CLI Chrome trace nesting must validate");
}
