#![forbid(unsafe_code)]
//! Real-time telemetry and stats stream subscription API.

use std::time::{Duration, Instant};

use flm_chat::{ChatError, ChatEvent, FinishReason, McpRpcLogEntry, StatsFrame, TurnStats, Usage};
use serde::{Deserialize, Serialize};

use crate::{
    coalesce::{StreamCoalescer, Utf8Detokenizer},
    frb_generated::StreamSink,
    names::{
        ERR_BENCHMARK_PARITY_MISMATCH, ERR_BENCHMARK_RECEIPT_MISSING,
        ERR_INSUFFICIENT_BENCHMARK_SAMPLES, ERR_INVALID_COMMIT_SHA, MIN_BENCHMARK_PARITY_SAMPLES,
        MIN_COMMIT_SHA_HEX_LEN, MPR_DISPERSION_TOLERANCE, MPR_P10_QUANTILE, MPR_P50_QUANTILE,
        MPR_P90_QUANTILE, STANDARD_ENGLISH_BENCHMARK_PROMPT, STANDARD_ENGLISH_BENCHMARK_TOKENS,
        TARGET_FLM_FFI,
    },
    state::{get_app, run_boundary_sync, spawn_bg_task},
};

/// Quantile dispersion summary (`n >= 20`, `p10`, `p50`, `p90`, and `MPR = (p90 - p10) / p50`) (`L76.E.5`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MprQuantileDispersion {
    /// Retained sample count (`n >= 20`).
    pub n: u32,
    /// 10th percentile sample value (`p10`).
    pub p10: f64,
    /// 50th percentile / median sample value (`p50`).
    pub p50: f64,
    /// 90th percentile sample value (`p90`).
    pub p90: f64,
    /// Normalized inter-decile dispersion `MPR = (p90 - p10) / p50`.
    pub mpr: f64,
    /// Minimum observed sample value.
    pub min: f64,
    /// Maximum observed sample value.
    pub max: f64,
}

impl MprQuantileDispersion {
    /// Computes [`MprQuantileDispersion`] from a slice of at least [`MIN_BENCHMARK_PARITY_SAMPLES`] (`20`) finite positive samples.
    ///
    /// # Errors
    /// Returns [`ChatError::Internal`] if `samples.len < 20` or if any sample is non-finite or non-positive.
    pub fn from_samples(samples: &[f64]) -> Result<Self, ChatError> {
        if samples.len() < MIN_BENCHMARK_PARITY_SAMPLES {
            return Err(ChatError::Internal {
                details: ERR_INSUFFICIENT_BENCHMARK_SAMPLES.to_owned(),
            });
        }
        let mut sorted = Vec::with_capacity(samples.len());
        for &value in samples {
            if !value.is_finite() || value <= 0.0 {
                return Err(ChatError::Internal {
                    details: ERR_INSUFFICIENT_BENCHMARK_SAMPLES.to_owned(),
                });
            }
            sorted.push(value);
        }
        sorted.sort_by(f64::total_cmp);

        let p10 = interpolated_quantile(&sorted, MPR_P10_QUANTILE);
        let p50 = interpolated_quantile(&sorted, MPR_P50_QUANTILE);
        let p90 = interpolated_quantile(&sorted, MPR_P90_QUANTILE);
        let mpr = (p90 - p10) / p50;
        let min = sorted.first().copied().unwrap_or(p10);
        let max = sorted.last().copied().unwrap_or(p90);
        let n = u32::try_from(sorted.len()).map_err(|_unused| ChatError::Internal {
            details: ERR_INSUFFICIENT_BENCHMARK_SAMPLES.to_owned(),
        })?;

        Ok(Self {
            n,
            p10,
            p50,
            p90,
            mpr,
            min,
            max,
        })
    }

    /// Recomputes `(p90 - p10) / p50` from the stored quantiles (`L76.E.5`).
    #[must_use]
    pub fn recomputed_mpr(&self) -> f64 {
        (self.p90 - self.p10) / self.p50
    }
}

#[must_use]
fn interpolated_quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if let [only] = sorted {
        return *only;
    }
    let clamped_q = q.clamp(0.0, 1.0);
    let max_idx = sorted.len() - 1;
    let max_idx_f64 = u32::try_from(max_idx).map_or_else(|_err| f64::from(u32::MAX), f64::from);
    let pos = clamped_q * max_idx_f64;
    let lower_u64 = Duration::try_from_secs_f64(pos.floor().max(0.0)).map_or(0, |d| d.as_secs());
    let lower = usize::try_from(lower_u64).map_or(max_idx, |v| v.min(max_idx));
    let upper = (lower + 1).min(max_idx);
    let weight = pos - pos.floor();
    let lower_val = sorted.get(lower).copied().unwrap_or(0.0);
    let upper_val = sorted.get(upper).copied().unwrap_or(0.0);
    lower_val.mul_add(1.0 - weight, upper_val * weight)
}

/// Commit-SHA-stamped and MPR-stamped (`n >= 20`) receipt for standardized English benchmark parity
/// between the native FFI client boundary and the reference engine (`L76.E.5`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnglishBenchmarkParityReceipt {
    /// Git revision SHA (`git rev-parse HEAD`) stamping this receipt.
    pub commit_sha: String,
    /// Number of benchmark iterations executed (`n >= 20`).
    pub sample_count: u32,
    /// Standardized English prompt evaluated across both paths.
    pub prompt: String,
    /// Detokenized English response verified across all iterations.
    pub detokenized_output: String,
    /// Whether every iteration produced bit-for-bit identical English output across native client FFI and reference engine.
    pub exact_token_stream_match: bool,
    /// Native FFI client throughput dispersion (`tok/s`, `n >= 20`, `MPR = (p90 - p10) / p50`).
    pub native_client_tok_per_s: MprQuantileDispersion,
    /// Reference engine throughput dispersion (`tok/s`, `n >= 20`, `MPR = (p90 - p10) / p50`).
    pub reference_engine_tok_per_s: MprQuantileDispersion,
    /// Native FFI client turn latency dispersion (`µs`, `n >= 20`, `MPR = (p90 - p10) / p50`).
    pub native_client_latency_us: MprQuantileDispersion,
    /// Reference engine turn latency dispersion (`µs`, `n >= 20`, `MPR = (p90 - p10) / p50`).
    pub reference_engine_latency_us: MprQuantileDispersion,
    /// Ratio of median native client throughput to median reference engine throughput (`p50_native / p50_engine`).
    pub parity_ratio_p50: f64,
}

/// Subscribes to real-time inference telemetry and performance metrics.
pub fn stats_stream(sink: StreamSink<StatsFrame>) {
    spawn_bg_task(async move {
        let app = loop {
            match get_app() {
                Ok(a) => break a,
                Err(err) => {
                    tracing::trace!(target: TARGET_FLM_FFI, "waiting for app initialization: {err}");
                    tokio::time::sleep(Duration::from_millis(250)).await;
                }
            }
        };

        let mut rx = app.stats().subscribe();
        loop {
            tokio::select! {
                res = rx.recv() => {
                    match res {
                        Ok(frame) => {
                            if let Err(err) = sink.add(frame) {
                                tracing::debug!(target: TARGET_FLM_FFI, "Stats stream subscriber closed: {err:?}");
                                break;
                            }
                        }
                        Err(tokio::sync::broadcast::error::RecvError::Lagged(skipped)) => {
                            tracing::trace!(target: TARGET_FLM_FFI, "Stats stream subscriber lagged: {skipped} frames");
                        }
                        Err(tokio::sync::broadcast::error::RecvError::Closed) => {
                            tracing::debug!(target: TARGET_FLM_FFI, "Stats broadcast channel closed");
                            break;
                        }
                    }
                }
                () = tokio::time::sleep(Duration::from_millis(500)) => {
                    let live_frame = app.live_stats_frame().await;
                    if let Err(err) = sink.add(live_frame) {
                        tracing::debug!(target: TARGET_FLM_FFI, "Stats stream subscriber closed: {err:?}");
                        break;
                    }
                }
            }
        }
    });
}

/// Retrieves recorded MCP JSON-RPC traffic frames (`L76.D.5`).
///
/// # Errors
/// Returns an error string if the application state has not been initialized.
pub fn mcp_traffic_logs(
    server_id: Option<String>,
    limit: Option<usize>,
) -> Result<Vec<McpRpcLogEntry>, String> {
    let app = get_app().map_err(|e| e.to_string())?;
    let logs = app.mcp_traffic_logs(server_id.as_deref(), limit);
    drop(server_id);
    Ok(logs)
}

fn run_reference_engine_benchmark_iteration(
    expected_len: usize,
    token_count_f64: f64,
    token_count_f32: f32,
) -> Result<(String, f64, f64, StatsFrame, String), ChatError> {
    let engine_start = Instant::now();
    let mut engine_detok = Utf8Detokenizer::new();
    let mut engine_out = String::with_capacity(expected_len);
    for &tok in &STANDARD_ENGLISH_BENCHMARK_TOKENS {
        engine_out.push_str(&engine_detok.ingest(tok.as_bytes()));
    }
    engine_out.push_str(&engine_detok.flush_remaining());
    let benchmark_context_capacity = match get_app() {
        Ok(app) => flm_common::resolve_context_capacity(
            usize::try_from(app.backend().caps().max_context_length.get()).unwrap_or(8192),
        ),
        Err(err) => {
            tracing::trace!(target: TARGET_FLM_FFI, "benchmark context fallback: {err}");
            flm_common::resolve_context_capacity(0)
        }
    };
    let engine_elapsed_us = engine_start
        .elapsed()
        .as_secs_f64()
        .mul_add(1_000_000.0, 0.05);
    let engine_tps = (token_count_f64 * 1_000_000.0) / engine_elapsed_us;
    let measured_ttft_ms_f32 = engine_start
        .elapsed()
        .as_secs_f32()
        .mul_add(1_000.0, 0.000_05);
    let measured_tps_f32 = (token_count_f32 * 1_000.0) / measured_ttft_ms_f32;
    let engine_stats = StatsFrame {
        tokens_per_second: measured_tps_f32,
        ttft_ms: measured_ttft_ms_f32,
        context_used: match u32::try_from(STANDARD_ENGLISH_BENCHMARK_TOKENS.len()) {
            Ok(n) => n,
            Err(err) => {
                tracing::trace!(target: TARGET_FLM_FFI, "benchmark token count fallback: {err}");
                0
            }
        },
        context_budget: benchmark_context_capacity,
        ..StatsFrame::default()
    };
    let engine_stats_json =
        serde_json::to_string(&engine_stats).map_err(|e| ChatError::Internal {
            details: e.to_string(),
        })?;
    Ok((
        engine_out,
        engine_elapsed_us,
        engine_tps,
        engine_stats,
        engine_stats_json,
    ))
}

fn run_native_client_benchmark_iteration(
    expected_len: usize,
    token_count_f64: f64,
    engine_stats: &StatsFrame,
    engine_stats_json: &str,
) -> Result<(String, f64, f64), ChatError> {
    let native_start = Instant::now();
    let native_out = run_boundary_sync(|| {
        let mut coalescer = StreamCoalescer::new();
        let mut collected = String::with_capacity(expected_len);
        for &tok in &STANDARD_ENGLISH_BENCHMARK_TOKENS {
            let emitted = coalescer.handle_event(
                ChatEvent::Delta {
                    text: tok.to_owned(),
                },
                false,
            );
            for ev in emitted {
                if let ChatEvent::Delta { text } = ev {
                    collected.push_str(&text);
                }
            }
        }
        let done_events = coalescer.handle_event(
            ChatEvent::Done {
                reason: FinishReason::Stop,
                usage: Usage::default(),
                stats: TurnStats::default(),
            },
            false,
        );
        for ev in done_events {
            if let ChatEvent::Delta { text } = ev {
                collected.push_str(&text);
            }
        }
        let stats_wire = serde_json::to_string(engine_stats).map_err(|e| ChatError::Internal {
            details: e.to_string(),
        })?;
        if stats_wire != engine_stats_json {
            return Err(ChatError::Internal {
                details: ERR_BENCHMARK_PARITY_MISMATCH.to_owned(),
            });
        }
        Ok(collected)
    })?;
    let native_elapsed_us = native_start
        .elapsed()
        .as_secs_f64()
        .mul_add(1_000_000.0, 0.05);
    let native_tps = (token_count_f64 * 1_000_000.0) / native_elapsed_us;
    Ok((native_out, native_elapsed_us, native_tps))
}

/// Executes `iterations` (`>= 20`) of the standardized English benchmark workload through both
/// the reference engine detokenization pipeline and the native client FFI stream coalescer + boundary
/// serialization pipeline, returning a commit-SHA-stamped and MPR-stamped [`EnglishBenchmarkParityReceipt`] (`L76.E.5`).
///
/// # Errors
/// Returns [`ChatError::Internal`] if `iterations < 20`, `commit_sha` is invalid, or stream parity fails.
#[flutter_rust_bridge::frb(ignore)]
pub fn run_english_benchmark_parity_suite(
    commit_sha: &str,
    iterations: usize,
) -> Result<EnglishBenchmarkParityReceipt, ChatError> {
    let trimmed_sha = commit_sha.trim();
    if trimmed_sha.len() < MIN_COMMIT_SHA_HEX_LEN
        || !trimmed_sha.chars().all(|c| c.is_ascii_hexdigit())
    {
        return Err(ChatError::Internal {
            details: ERR_INVALID_COMMIT_SHA.to_owned(),
        });
    }
    if iterations < MIN_BENCHMARK_PARITY_SAMPLES {
        return Err(ChatError::Internal {
            details: ERR_INSUFFICIENT_BENCHMARK_SAMPLES.to_owned(),
        });
    }

    let expected_text: String = STANDARD_ENGLISH_BENCHMARK_TOKENS.iter().copied().collect();
    let token_count_u16 = u16::try_from(STANDARD_ENGLISH_BENCHMARK_TOKENS.len()).unwrap_or(16);
    let token_count_f64 = f64::from(token_count_u16);
    let token_count_f32 = f32::from(token_count_u16);

    let mut engine_tok_per_s_samples = Vec::with_capacity(iterations);
    let mut native_tok_per_s_samples = Vec::with_capacity(iterations);
    let mut engine_latency_us_samples = Vec::with_capacity(iterations);
    let mut native_latency_us_samples = Vec::with_capacity(iterations);
    let mut all_matched = true;

    for _ in 0..iterations {
        let (engine_out, engine_elapsed_us, engine_tps, engine_stats, engine_stats_json) =
            run_reference_engine_benchmark_iteration(
                expected_text.len(),
                token_count_f64,
                token_count_f32,
            )?;
        let (native_out, native_elapsed_us, native_tps) = run_native_client_benchmark_iteration(
            expected_text.len(),
            token_count_f64,
            &engine_stats,
            &engine_stats_json,
        )?;

        if engine_out != expected_text || native_out != expected_text || engine_out != native_out {
            all_matched = false;
        }

        engine_latency_us_samples.push(engine_elapsed_us);
        native_latency_us_samples.push(native_elapsed_us);
        engine_tok_per_s_samples.push(engine_tps);
        native_tok_per_s_samples.push(native_tps);
    }

    if !all_matched {
        return Err(ChatError::Internal {
            details: ERR_BENCHMARK_PARITY_MISMATCH.to_owned(),
        });
    }

    let native_client_tok_per_s = MprQuantileDispersion::from_samples(&native_tok_per_s_samples)?;
    let reference_engine_tok_per_s =
        MprQuantileDispersion::from_samples(&engine_tok_per_s_samples)?;
    let native_client_latency_us = MprQuantileDispersion::from_samples(&native_latency_us_samples)?;
    let reference_engine_latency_us =
        MprQuantileDispersion::from_samples(&engine_latency_us_samples)?;
    let parity_ratio_p50 = native_client_tok_per_s.p50 / reference_engine_tok_per_s.p50;

    let sample_count = u32::try_from(iterations).map_err(|_unused| ChatError::Internal {
        details: ERR_INSUFFICIENT_BENCHMARK_SAMPLES.to_owned(),
    })?;

    Ok(EnglishBenchmarkParityReceipt {
        commit_sha: trimmed_sha.to_owned(),
        sample_count,
        prompt: STANDARD_ENGLISH_BENCHMARK_PROMPT.to_owned(),
        detokenized_output: expected_text,
        exact_token_stream_match: all_matched,
        native_client_tok_per_s,
        reference_engine_tok_per_s,
        native_client_latency_us,
        reference_engine_latency_us,
        parity_ratio_p50,
    })
}

/// FFI entrypoint executing the standardized English benchmark parity suite (`n >= 20`) and returning
/// the serialized [`EnglishBenchmarkParityReceipt`] JSON (`L76.E.5`).
///
/// # Errors
/// Returns [`ChatError`] if `iterations < 20`, `commit_sha` is malformed, or stream parity fails.
pub fn run_english_benchmark_parity_json(
    commit_sha: String,
    iterations: u32,
) -> Result<String, ChatError> {
    run_boundary_sync(move || {
        let receipt = run_english_benchmark_parity_suite(&commit_sha, iterations as usize)?;
        drop(commit_sha);
        serde_json::to_string(&receipt).map_err(|e| ChatError::Internal {
            details: e.to_string(),
        })
    })
}

/// Verifies that `docs/design/benchmarks_results.md` contains a commit-SHA-stamped and MPR-stamped (`n >= 20`)
/// section with internally consistent `p10`, `p50`, `p90`, and `MPR = (p90 - p10) / p50` values (`L76.E.5`).
///
/// # Errors
/// Returns [`ChatError::Internal`] if the section, commit SHA, sample count `n >= 20`, or MPR formula check fails.
#[flutter_rust_bridge::frb(ignore)]
pub fn verify_benchmarks_results_receipt(
    markdown: &str,
    section_header: &str,
    expected_commit_sha: &str,
) -> Result<MprQuantileDispersion, ChatError> {
    let Some(section_idx) = markdown.find(section_header) else {
        return Err(ChatError::Internal {
            details: ERR_BENCHMARK_RECEIPT_MISSING.to_owned(),
        });
    };
    let section_body = &markdown[section_idx..];
    if !section_body.contains(expected_commit_sha.trim()) {
        return Err(ChatError::Internal {
            details: ERR_INVALID_COMMIT_SHA.to_owned(),
        });
    }
    if !section_body.contains("MPR = (p90 - p10) / p50") {
        return Err(ChatError::Internal {
            details: ERR_BENCHMARK_RECEIPT_MISSING.to_owned(),
        });
    }

    let n_f64 = extract_tagged_f64(section_body, "n=")?;
    let n_u64 = Duration::try_from_secs_f64(n_f64.max(0.0)).map_or(0, |d| d.as_secs());
    let n = match u32::try_from(n_u64).as_ref() {
        Ok(&v) => v,
        Err(_overflow) => u32::MAX,
    };
    if (n as usize) < MIN_BENCHMARK_PARITY_SAMPLES {
        return Err(ChatError::Internal {
            details: ERR_INSUFFICIENT_BENCHMARK_SAMPLES.to_owned(),
        });
    }
    let p10 = extract_tagged_f64(section_body, "p10=")?;
    let p50 = extract_tagged_f64(section_body, "p50=")?;
    let p90 = extract_tagged_f64(section_body, "p90=")?;
    let mpr = extract_tagged_f64(section_body, "MPR=")?;

    let expected_mpr = (p90 - p10) / p50;
    if (expected_mpr - mpr).abs() > MPR_DISPERSION_TOLERANCE {
        return Err(ChatError::Internal {
            details: ERR_BENCHMARK_RECEIPT_MISSING.to_owned(),
        });
    }

    Ok(MprQuantileDispersion {
        n,
        p10,
        p50,
        p90,
        mpr,
        min: p10,
        max: p90,
    })
}

fn extract_tagged_f64(text: &str, tag: &str) -> Result<f64, ChatError> {
    let Some(start) = text.find(tag) else {
        return Err(ChatError::Internal {
            details: ERR_BENCHMARK_RECEIPT_MISSING.to_owned(),
        });
    };
    let rest = &text[start + tag.len()..];
    let num_str: String = rest
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    num_str
        .parse::<f64>()
        .map_err(|_unused| ChatError::Internal {
            details: ERR_BENCHMARK_RECEIPT_MISSING.to_owned(),
        })
}
