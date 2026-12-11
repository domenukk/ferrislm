//! Prometheus metrics endpoint (`L145.B.1`).
//!
//! Enforces `docs/design/multi_arch.md` §14.13 and `docs/design/llama_cpp_parity_ecosystem.md` §7.2:
//! `GET /metrics` exposing canonical `flm_*` series, latency histograms (`TTFT`, `ITL`, `queue_wait`),
//! per-drafter speculative decoding counters, and optional `llamacpp:*` series when
//! `[serve.metrics] llamacpp_names = true`.

#![forbid(unsafe_code)]

use std::{
    fmt::{Display, Write as _},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use axum::{extract::State, response::IntoResponse};
use flm_engine::speculative::governor::DEFAULT_INITIAL_DRAFT_LEN;

use crate::{
    names::{self, DrafterKind, MetricName},
    state::{AppState, LATENCY_HISTOGRAM_BUCKETS_SECS, LatencyHistogramSnapshot},
};

static SPEC_DECODE_GOVERNOR_DRAFT_LEN: AtomicUsize = AtomicUsize::new(0);

/// Update the exported Prometheus gauge for the adaptive speculative decoding governor draft length (`L152.C.2`).
pub fn set_spec_decode_governor_draft_len(draft_len: usize) {
    SPEC_DECODE_GOVERNOR_DRAFT_LEN.store(draft_len, Ordering::Relaxed);
}

/// Read the current adaptive speculative decoding governor draft length gauge (`L152.C.2`).
#[must_use]
pub fn spec_decode_governor_draft_len() -> usize {
    let manual = SPEC_DECODE_GOVERNOR_DRAFT_LEN.load(Ordering::Relaxed);
    if manual > 0 {
        manual
    } else {
        flm_engine::speculative::last_governor_draft_len().max(DEFAULT_INITIAL_DRAFT_LEN)
    }
}

fn write_metric_header(out: &mut String, name: &str, metric_type: &str, help: &str) {
    out.push_str("# HELP ");
    out.push_str(name);
    out.push(' ');
    out.push_str(help);
    out.push('\n');
    out.push_str("# TYPE ");
    out.push_str(name);
    out.push(' ');
    out.push_str(metric_type);
    out.push('\n');
}

fn format_scalar_metric<V: Display>(
    out: &mut String,
    metric: MetricName,
    value: V,
    emit_llamacpp: bool,
) {
    let flm_name = metric.flm_name();
    let type_str = metric.metric_type().as_str();
    let help = metric.help();
    write_metric_header(out, flm_name, type_str, help);
    if let Err(e) = writeln!(out, "{flm_name} {value}") {
        tracing::warn!("Failed to write Prometheus metric {flm_name}: {e}");
    }
    if emit_llamacpp && let Some(llama_name) = metric.llamacpp_name() {
        write_metric_header(out, llama_name, type_str, help);
        if let Err(e) = writeln!(out, "{llama_name} {value}") {
            tracing::warn!("Failed to write Prometheus llamacpp metric {llama_name}: {e}");
        }
    }
}

fn format_gauges(out: &mut String, state: &AppState, emit_llamacpp: bool) {
    let up_val = u64::from(!state.is_shutting_down());
    format_scalar_metric(out, MetricName::Up, up_val, emit_llamacpp);

    let active_val = state.active_requests.load(Ordering::Relaxed);
    format_scalar_metric(out, MetricName::ActiveRequests, active_val, emit_llamacpp);

    let deferred_val = state.deferred_requests_count();
    format_scalar_metric(
        out,
        MetricName::DeferredRequests,
        deferred_val,
        emit_llamacpp,
    );

    let sessions_val = u64::from(state.is_inference_active());
    format_scalar_metric(out, MetricName::SessionsActive, sessions_val, emit_llamacpp);

    let queue_depth = match u64::try_from(state.queue_depth()) {
        Ok(q) => q,
        Err(e) => {
            tracing::warn!("Failed to convert queue depth to u64: {e}");
            0
        }
    };
    format_scalar_metric(out, MetricName::QueueDepth, queue_depth, emit_llamacpp);

    format_scalar_metric(
        out,
        MetricName::PromptTokensPerSecond,
        format_args!("{:.6}", state.prompt_tokens_per_second()),
        emit_llamacpp,
    );
    format_scalar_metric(
        out,
        MetricName::PredictedTokensPerSecond,
        format_args!("{:.6}", state.predicted_tokens_per_second()),
        emit_llamacpp,
    );
    format_scalar_metric(
        out,
        MetricName::BusySessionsPerDecode,
        format_args!("{:.6}", state.busy_sessions_per_decode()),
        emit_llamacpp,
    );
    format_scalar_metric(
        out,
        MetricName::MaxTokens,
        state.max_tokens_count(),
        emit_llamacpp,
    );
    format_scalar_metric(
        out,
        MetricName::SpecDecodeGovernorDraftLen,
        spec_decode_governor_draft_len(),
        emit_llamacpp,
    );
}

fn format_speculative_counters(out: &mut String, state: &AppState, emit_llamacpp: bool) {
    let draft_metric = MetricName::SpecDecodeDraftTokensTotal;
    write_metric_header(
        out,
        draft_metric.flm_name(),
        draft_metric.metric_type().as_str(),
        draft_metric.help(),
    );
    for &kind in DrafterKind::ALL {
        let count = state.spec_draft_tokens_by_kind(kind);
        if let Err(err) = writeln!(
            out,
            "{}{{drafter=\"{}\"}} {}",
            draft_metric.flm_name(),
            kind.as_str(),
            count
        ) {
            tracing::warn!(error = %err, "Failed to write spec_decode_draft_tokens_total");
        }
    }
    if emit_llamacpp && let Some(llama_name) = draft_metric.llamacpp_name() {
        write_metric_header(
            out,
            llama_name,
            draft_metric.metric_type().as_str(),
            draft_metric.help(),
        );
        if let Err(err) = writeln!(out, "{llama_name} {}", state.spec_draft_tokens_total()) {
            tracing::warn!(error = %err, "Failed to write llamacpp draft tokens total");
        }
    }

    let accepted_metric = MetricName::SpecDecodeAcceptedTokensTotal;
    write_metric_header(
        out,
        accepted_metric.flm_name(),
        accepted_metric.metric_type().as_str(),
        accepted_metric.help(),
    );
    for &kind in DrafterKind::ALL {
        let count = state.spec_accepted_tokens_by_kind(kind);
        if let Err(err) = writeln!(
            out,
            "{}{{drafter=\"{}\"}} {}",
            accepted_metric.flm_name(),
            kind.as_str(),
            count
        ) {
            tracing::warn!(error = %err, "Failed to write spec_decode_accepted_tokens_total");
        }
    }
    if emit_llamacpp && let Some(llama_name) = accepted_metric.llamacpp_name() {
        write_metric_header(
            out,
            llama_name,
            accepted_metric.metric_type().as_str(),
            accepted_metric.help(),
        );
        if let Err(err) = writeln!(out, "{llama_name} {}", state.spec_accepted_tokens_total()) {
            tracing::warn!(error = %err, "Failed to write llamacpp accepted tokens total");
        }
    }

    format_scalar_metric(
        out,
        MetricName::SpecDecodeDraftsTotal,
        state.spec_drafts_total_count(),
        emit_llamacpp,
    );

    let per_pos_metric = MetricName::SpecDecodeAcceptedTokensPerPosTotal;
    let per_pos_snap = state.spec_accepted_per_pos_snapshot();
    write_metric_header(
        out,
        per_pos_metric.flm_name(),
        per_pos_metric.metric_type().as_str(),
        per_pos_metric.help(),
    );
    for (pos, count) in per_pos_snap.iter().enumerate() {
        if let Err(err) = writeln!(
            out,
            "{}{{pos=\"{pos}\"}} {count}",
            per_pos_metric.flm_name()
        ) {
            tracing::warn!(error = %err, "Failed to write spec_decode_accepted_tokens_per_pos_total");
        }
    }
    if emit_llamacpp && let Some(llama_name) = per_pos_metric.llamacpp_name() {
        write_metric_header(
            out,
            llama_name,
            per_pos_metric.metric_type().as_str(),
            per_pos_metric.help(),
        );
        for (pos, count) in per_pos_snap.iter().enumerate() {
            if let Err(err) = writeln!(out, "{llama_name}{{pos=\"{pos}\"}} {count}") {
                tracing::warn!(error = %err, "Failed to write llamacpp accepted_tokens_per_pos_total");
            }
        }
    }
}

fn format_counters(out: &mut String, state: &AppState, emit_llamacpp: bool) {
    format_scalar_metric(
        out,
        MetricName::RequestsTotal,
        state.total_requests_count(),
        emit_llamacpp,
    );
    format_scalar_metric(
        out,
        MetricName::TokensGeneratedTotal,
        state.total_completion_tokens_count(),
        emit_llamacpp,
    );
    format_scalar_metric(
        out,
        MetricName::TokensPredictedSecondsTotal,
        format_args!("{:.6}", state.decode_seconds_total()),
        emit_llamacpp,
    );
    format_scalar_metric(
        out,
        MetricName::PromptTokensTotal,
        state.total_prompt_tokens_count(),
        emit_llamacpp,
    );
    format_scalar_metric(
        out,
        MetricName::PromptSecondsTotal,
        format_args!("{:.6}", state.prompt_seconds_total()),
        emit_llamacpp,
    );
    format_scalar_metric(
        out,
        MetricName::PromptTokensCachedTotal,
        state.total_prefix_reused_tokens_count(),
        emit_llamacpp,
    );
    format_scalar_metric(
        out,
        MetricName::PrefixCacheReusedTokensTotal,
        state.total_prefix_reused_tokens_count(),
        emit_llamacpp,
    );
    format_scalar_metric(
        out,
        MetricName::PrefixCacheHitsTotal,
        state.total_prefix_hits_count(),
        emit_llamacpp,
    );
    format_scalar_metric(
        out,
        MetricName::PrefixCacheMissesTotal,
        state.total_prefix_misses_count(),
        emit_llamacpp,
    );
    format_scalar_metric(
        out,
        MetricName::DecodeCallsTotal,
        state.decode_calls_total(),
        emit_llamacpp,
    );
    format_speculative_counters(out, state, emit_llamacpp);
}

fn format_latency_histogram(out: &mut String, metric: MetricName, snap: &LatencyHistogramSnapshot) {
    let name = metric.flm_name();
    write_metric_header(out, name, metric.metric_type().as_str(), metric.help());
    for ((_, le_label), count) in LATENCY_HISTOGRAM_BUCKETS_SECS
        .iter()
        .zip(snap.cumulative_buckets.iter())
    {
        if let Err(err) = writeln!(out, "{name}_bucket{{le=\"{le_label}\"}} {count}") {
            tracing::warn!(error = %err, metric = name, "Failed to write latency histogram bucket");
        }
    }
    if let Err(err) = writeln!(out, "{name}_bucket{{le=\"+Inf\"}} {}", snap.count) {
        tracing::warn!(error = %err, metric = name, "Failed to write latency histogram +Inf bucket");
    }
    if let Err(err) = writeln!(out, "{name}_sum {:.6}", snap.sum_seconds) {
        tracing::warn!(error = %err, metric = name, "Failed to write latency histogram sum");
    }
    if let Err(err) = writeln!(out, "{name}_count {}", snap.count) {
        tracing::warn!(error = %err, metric = name, "Failed to write latency histogram count");
    }
}

fn format_histograms(out: &mut String, state: &AppState) {
    let snap = state.decode_batch_size_histogram();
    let batch_metric = MetricName::DecodeBatchSize;
    write_metric_header(
        out,
        batch_metric.flm_name(),
        batch_metric.metric_type().as_str(),
        batch_metric.help(),
    );
    for (le_label, bucket_val) in [
        ("1", snap.bucket_1),
        ("2", snap.bucket_2),
        ("4", snap.bucket_4),
        ("8", snap.bucket_8),
        ("+Inf", snap.count),
    ] {
        if let Err(err) = writeln!(
            out,
            "{}_bucket{{le=\"{le_label}\"}} {bucket_val}",
            batch_metric.flm_name()
        ) {
            tracing::warn!(error = %err, "Failed to write decode batch histogram bucket");
        }
    }
    if let Err(err) = writeln!(out, "{}_sum {}", batch_metric.flm_name(), snap.sum) {
        tracing::warn!(error = %err, "Failed to write decode batch histogram sum");
    }
    if let Err(err) = writeln!(out, "{}_count {}", batch_metric.flm_name(), snap.count) {
        tracing::warn!(error = %err, "Failed to write decode batch histogram count");
    }

    format_latency_histogram(
        out,
        MetricName::TimeToFirstTokenSeconds,
        &state.ttft_histogram.snapshot(),
    );
    format_latency_histogram(
        out,
        MetricName::InterTokenLatencySeconds,
        &state.itl_histogram.snapshot(),
    );
    format_latency_histogram(
        out,
        MetricName::QueueWaitSeconds,
        &state.queue_wait_histogram.snapshot(),
    );
}

/// Render the full Prometheus text exposition for `state` (`L145.B.1`).
#[must_use]
pub fn render_prometheus_metrics(state: &AppState) -> String {
    let mut out = String::with_capacity(4096);
    let emit_llamacpp = state.config.metrics.llamacpp_names;
    format_gauges(&mut out, state, emit_llamacpp);
    format_counters(&mut out, state, emit_llamacpp);
    format_histograms(&mut out, state);
    out
}

/// Handle `GET /metrics` requests.
pub async fn handle_metrics(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let out = render_prometheus_metrics(&state);
    (
        [(http::header::CONTENT_TYPE, names::MIME_PROMETHEUS_TEXT)],
        out,
    )
}
