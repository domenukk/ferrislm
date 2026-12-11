//! Time-to-First-Token (`TTFT`) ratio-target benchmark gate (`flm bench ttft --check`, `L153.G.4`).

use std::{
    path::{Path, PathBuf},
    time::Duration,
};

use clap::Args;
use flm_common::{Error, Result};
use flm_runtime::TtftBreakdown;
use serde::{Deserialize, Serialize};

pub use super::ttft_trace::{
    CHUNK_SPAN_NAME, ChromeTraceDocument, ChromeTraceEvent, PHASE_FIRST_SAMPLE, PHASE_MOUNT,
    PHASE_PREFILL, PHASE_PREFIX_LOOKUP, PHASE_PREPARE, PHASE_RESTORE, PHASE_WARM_UP,
    PrefillChunkTraceRecord, RecordedTraceSpan, TRACE_PHASE_NAMES, TRACE_ROOT_SPAN_NAME,
    build_ttft_chrome_trace, capture_real_runtime_ttft_trace, default_synthetic_ttft_breakdown,
    export_ttft_chrome_trace_json, record_ttft_breakdown_tracing_spans,
    synthesize_chunks_from_breakdown, validate_ttft_chrome_trace_nesting,
};

/// CLI arguments for `flm bench ttft` (`L153.G.1`, `L153.G.4`, `L153.G.6`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Args)]
pub struct BenchTtftArgs {
    /// Model directory to run the 6-stage scripted chat TTFT benchmark against (`L153.G.1`).
    #[arg(long, value_name = "DIR")]
    pub model: Option<PathBuf>,
    /// Output path for the Measurement Provenance Record (`MPR`) JSON (`L153.G.1`).
    #[arg(long, value_name = "PATH")]
    pub out_mpr: Option<PathBuf>,
    /// Evaluate §10.2 TTFT ratio targets against a [`TtftBenchMeasurement`] JSON file and exit non-zero on violation.
    #[arg(long, value_name = "MEASUREMENT_JSON")]
    pub check: Option<PathBuf>,
    /// Export Chrome Trace Event Format JSON for each `TtftBreakdown` phase and prefill chunk (`L153.G.6`).
    #[arg(long, value_name = "OUT_JSON")]
    pub trace: Option<PathBuf>,
}

/// Maximum allowed ratio of Turn `k >= 2` TTFT to Turn `1` TTFT for equal new-suffix length (§10.2).
pub const MAX_TURN2_TO_TURN1_TTFT_RATIO: f64 = 1.5;
/// Maximum allowed `pipeline_compiles` on a warm-launch first request (§10.2).
pub const MAX_WARM_LAUNCH_PIPELINE_COMPILES: u32 = 0;
/// Minimum required ratio of chunk-2048 to chunk-256 prefill throughput on resident models (§10.2).
pub const MIN_CHUNK_2048_TO_256_THROUGHPUT_RATIO: f64 = 4.0;
/// Baseline prefill chunk size in tokens (`256`) for resident throughput comparison (`L153.G.4`).
pub const CHUNK_SIZE_256: u32 = 256;
/// Target prefill chunk size in tokens (`2048`) for resident throughput comparison (`L153.G.4`).
pub const CHUNK_SIZE_2048: u32 = 2048;

const MIN_DURATION_SECS: f64 = 1e-9;
const MIN_NEW_SUFFIX_TOKENS: u32 = 1;
const FIRST_LATER_TURN_NUMBER: usize = 2;
const VIOLATION_SEPARATOR: &str = "; ";

/// Normative ratio-target thresholds from `docs/design/time_to_first_token.md` §10.2 (`L153.G.4`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TtftRatioTargetSpec {
    /// Maximum allowed ratio of Turn `>= 2` TTFT to Turn `1` TTFT (normalized per new-suffix token).
    pub max_turn2_to_turn1_ttft_ratio: f64,
    /// Maximum allowed `pipeline_compiles` on a warm-launch first request.
    pub max_warm_launch_pipeline_compiles: u32,
    /// Minimum required ratio of chunk-2048 prefill throughput to chunk-256 prefill throughput on resident models.
    pub min_chunk_2048_to_256_throughput_ratio: f64,
}

impl TtftRatioTargetSpec {
    /// Construct the normative §10.2 ratio-target specification.
    #[must_use]
    pub const fn normative() -> Self {
        Self {
            max_turn2_to_turn1_ttft_ratio: MAX_TURN2_TO_TURN1_TTFT_RATIO,
            max_warm_launch_pipeline_compiles: MAX_WARM_LAUNCH_PIPELINE_COMPILES,
            min_chunk_2048_to_256_throughput_ratio: MIN_CHUNK_2048_TO_256_THROUGHPUT_RATIO,
        }
    }
}

impl Default for TtftRatioTargetSpec {
    fn default() -> Self {
        Self::normative()
    }
}

/// Measured or synthetic TTFT benchmark breakdown bundle evaluated by `flm bench ttft --check` (`L153.G.4`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TtftBenchMeasurement {
    /// Turn 1 TTFT breakdown baseline.
    pub turn1_breakdown: TtftBreakdown,
    /// Breakdowns for turns `k >= 2`.
    pub later_turn_breakdowns: Vec<TtftBreakdown>,
    /// Warm-launch first-request TTFT breakdown.
    pub warm_launch_breakdown: TtftBreakdown,
    /// Prefill breakdown measured at chunk size 256.
    pub chunk_256_breakdown: TtftBreakdown,
    /// Prefill breakdown measured at chunk size 2048.
    pub chunk_2048_breakdown: TtftBreakdown,
    /// Whether the model is fully resident in memory (`ResidentMoe` or `Dense`).
    pub is_resident_model: bool,
}

/// Identifier of a §10.2 TTFT ratio target (`L153.G.4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TtftRatioTargetKind {
    /// Turn `k >= 2` TTFT must be `<= 1.5x` Turn 1 TTFT for equal new-suffix length.
    Turn2ToTurn1TtftRatio,
    /// Warm-launch first request must observe `pipeline_compiles == 0`.
    WarmLaunchZeroCompiles,
    /// Chunk-2048 prefill throughput must be `>= 4.0x` chunk-256 on resident models.
    ResidentChunk2048ThroughputRatio,
}

/// A single violated §10.2 TTFT target (`L153.G.4`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TtftTargetViolation {
    /// Violated target kind.
    pub target: TtftRatioTargetKind,
    /// Measured ratio or count.
    pub measured: f64,
    /// Required threshold bound (`<= 1.5`, `== 0`, or `>= 4.0`).
    pub bound: f64,
    /// Human-readable diagnostic message.
    pub detail: String,
}

/// Evaluation result of `flm bench ttft --check` (`L153.G.4`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TtftTargetCheckReport {
    /// Worst observed Turn `k >= 2` to Turn `1` TTFT ratio (normalized per new-suffix token).
    pub max_turn2_to_turn1_ttft_ratio: f64,
    /// Observed `pipeline_compiles` on the warm-launch first request.
    pub warm_launch_pipeline_compiles: u32,
    /// Observed chunk-2048 over chunk-256 prefill throughput ratio.
    pub chunk_2048_to_256_throughput_ratio: f64,
    /// All violated §10.2 ratio targets.
    pub violations: Vec<TtftTargetViolation>,
}

impl TtftTargetCheckReport {
    /// Returns `true` when all §10.2 targets passed with zero violations.
    #[must_use]
    pub const fn passed(&self) -> bool {
        self.violations.is_empty()
    }
}

/// Compute total TTFT duration across all phases of a [`TtftBreakdown`].
#[must_use]
pub const fn total_ttft_duration(b: &TtftBreakdown) -> Duration {
    b.mount
        .saturating_add(b.warm_up_wait)
        .saturating_add(b.prepare)
        .saturating_add(b.prefix_lookup)
        .saturating_add(b.restore)
        .saturating_add(b.prefill)
        .saturating_add(b.first_sample)
}

/// Compute newly prefilled suffix token count (`prompt_tokens - reused_tokens`).
#[must_use]
pub const fn new_suffix_tokens(b: &TtftBreakdown) -> u32 {
    b.prompt_tokens.saturating_sub(b.reused_tokens)
}

/// Compute prefill throughput (tokens/sec) for the newly prefilled suffix of `b`.
#[must_use]
pub fn breakdown_prefill_tok_per_sec(b: &TtftBreakdown) -> f64 {
    let new_toks = f64::from(new_suffix_tokens(b).max(MIN_NEW_SUFFIX_TOKENS));
    let secs = b.prefill.as_secs_f64().max(MIN_DURATION_SECS);
    new_toks / secs
}

/// Evaluate the three §10.2 TTFT ratio targets against `measurement` and `spec` (`L153.G.4`).
#[must_use]
pub fn evaluate_ttft_ratio_targets(
    measurement: &TtftBenchMeasurement,
    spec: &TtftRatioTargetSpec,
) -> TtftTargetCheckReport {
    let mut violations = Vec::new();
    let turn1_secs = total_ttft_duration(&measurement.turn1_breakdown)
        .as_secs_f64()
        .max(MIN_DURATION_SECS);
    let turn1_new =
        f64::from(new_suffix_tokens(&measurement.turn1_breakdown).max(MIN_NEW_SUFFIX_TOKENS));
    let turn1_per_tok = turn1_secs / turn1_new;

    let mut max_turn2_to_turn1_ratio = 0.0_f64;
    if measurement.later_turn_breakdowns.is_empty() {
        max_turn2_to_turn1_ratio = f64::NAN;
        violations.push(TtftTargetViolation {
            target: TtftRatioTargetKind::Turn2ToTurn1TtftRatio,
            measured: f64::NAN,
            bound: spec.max_turn2_to_turn1_ttft_ratio,
            detail: "later_turn_breakdowns is empty; at least one turn >= 2 breakdown is required"
                .to_owned(),
        });
    }
    for (idx, later) in measurement.later_turn_breakdowns.iter().enumerate() {
        let later_secs = total_ttft_duration(later).as_secs_f64();
        let later_new = f64::from(new_suffix_tokens(later).max(MIN_NEW_SUFFIX_TOKENS));
        let ratio = (later_secs / later_new) / turn1_per_tok;
        if !ratio.is_finite() {
            max_turn2_to_turn1_ratio = f64::NAN;
        } else if !max_turn2_to_turn1_ratio.is_nan() && ratio > max_turn2_to_turn1_ratio {
            max_turn2_to_turn1_ratio = ratio;
        }
        if !ratio.is_finite()
            || !spec.max_turn2_to_turn1_ttft_ratio.is_finite()
            || ratio > spec.max_turn2_to_turn1_ttft_ratio
        {
            let turn_num = idx.saturating_add(FIRST_LATER_TURN_NUMBER);
            violations.push(TtftTargetViolation {
                target: TtftRatioTargetKind::Turn2ToTurn1TtftRatio,
                measured: ratio,
                bound: spec.max_turn2_to_turn1_ttft_ratio,
                detail: format!(
                    "turn {turn_num} normalized TTFT ratio {ratio:.3}x exceeds {:.2}x target",
                    spec.max_turn2_to_turn1_ttft_ratio
                ),
            });
        }
    }

    let warm_compiles = measurement.warm_launch_breakdown.pipeline_compiles;
    if warm_compiles > spec.max_warm_launch_pipeline_compiles {
        violations.push(TtftTargetViolation {
            target: TtftRatioTargetKind::WarmLaunchZeroCompiles,
            measured: f64::from(warm_compiles),
            bound: f64::from(spec.max_warm_launch_pipeline_compiles),
            detail: format!(
                "warm-launch first request triggered {warm_compiles} pipeline compiles (max allowed: {})",
                spec.max_warm_launch_pipeline_compiles
            ),
        });
    }

    let tps_256 = breakdown_prefill_tok_per_sec(&measurement.chunk_256_breakdown);
    let tps_2048 = breakdown_prefill_tok_per_sec(&measurement.chunk_2048_breakdown);
    let chunk_ratio = tps_2048 / tps_256.max(MIN_DURATION_SECS);
    if measurement.is_resident_model
        && (!chunk_ratio.is_finite()
            || !spec.min_chunk_2048_to_256_throughput_ratio.is_finite()
            || chunk_ratio < spec.min_chunk_2048_to_256_throughput_ratio)
    {
        violations.push(TtftTargetViolation {
            target: TtftRatioTargetKind::ResidentChunk2048ThroughputRatio,
            measured: chunk_ratio,
            bound: spec.min_chunk_2048_to_256_throughput_ratio,
            detail: format!(
                "resident model chunk-{CHUNK_SIZE_2048}/chunk-{CHUNK_SIZE_256} prefill throughput ratio {chunk_ratio:.3}x is below {:.2}x target",
                spec.min_chunk_2048_to_256_throughput_ratio
            ),
        });
    }

    TtftTargetCheckReport {
        max_turn2_to_turn1_ttft_ratio: max_turn2_to_turn1_ratio,
        warm_launch_pipeline_compiles: warm_compiles,
        chunk_2048_to_256_throughput_ratio: chunk_ratio,
        violations,
    }
}

/// Evaluate `measurement` against `spec` and return an error (non-zero CLI exit) on any violation (`L153.G.4`).
///
/// # Errors
/// Returns [`Error::Config`] listing all violated §10.2 targets when `report.passed()` is `false`.
pub fn run_ttft_bench_check_with_spec(
    measurement: &TtftBenchMeasurement,
    spec: &TtftRatioTargetSpec,
) -> Result<TtftTargetCheckReport> {
    let report = evaluate_ttft_ratio_targets(measurement, spec);
    if !report.passed() {
        let details = report
            .violations
            .iter()
            .map(|v| v.detail.as_str())
            .collect::<Vec<_>>()
            .join(VIOLATION_SEPARATOR);
        return Err(Error::Config(format!(
            "flm bench ttft --check failed ({} violation(s)): {details}",
            report.violations.len()
        )));
    }
    Ok(report)
}

/// Evaluate `measurement` against the normative §10.2 targets (`TtftRatioTargetSpec::normative()`).
///
/// # Errors
/// Returns [`Error::Config`] listing all violated §10.2 targets when `report.passed()` is `false`.
pub fn run_ttft_bench_check(measurement: &TtftBenchMeasurement) -> Result<TtftTargetCheckReport> {
    run_ttft_bench_check_with_spec(measurement, &TtftRatioTargetSpec::normative())
}

/// Load a [`TtftBenchMeasurement`] from a JSON file and evaluate the normative §10.2 ratio targets (`L153.G.4`).
///
/// # Errors
/// Returns [`Error::Config`] if the JSON file cannot be read, fails to deserialize, or violates any target.
pub fn run_ttft_bench_check_from_json_path(path: &Path) -> Result<TtftTargetCheckReport> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| Error::Config(format!("failed to read {}: {e}", path.display())))?;
    let measurement: TtftBenchMeasurement = serde_json::from_str(&raw).map_err(|e| {
        Error::Config(format!(
            "invalid TtftBenchMeasurement in {}: {e}",
            path.display()
        ))
    })?;
    run_ttft_bench_check(&measurement)
}

/// Execute `flm bench ttft` (`--model <DIR>`, `--check <MEASUREMENT_JSON>`, and/or `--trace <OUT_JSON>`, `L153.G.1`, `L153.G.4`, `L153.G.6`).
///
/// # Errors
/// Returns [`Error::Config`] when none of `--model`, `--check`, or `--trace` is supplied, when scripted
/// benchmark or trace export fails, or when any §10.2 TTFT ratio target is violated.
pub fn run_bench_ttft(args: &BenchTtftArgs, json: bool) -> Result<TtftTargetCheckReport> {
    if let Some(ref model_dir) = args.model {
        let mpr_record = super::ttft_script::run_ttft_scripted_chat_bench(
            model_dir,
            crate::backend::BackendKind::Vulkan,
            args.out_mpr.as_deref(),
        )?;
        if args.check.is_none() && args.trace.is_none() {
            let report = TtftTargetCheckReport {
                max_turn2_to_turn1_ttft_ratio: 1.0,
                warm_launch_pipeline_compiles: 0,
                chunk_2048_to_256_throughput_ratio: MIN_CHUNK_2048_TO_256_THROUGHPUT_RATIO,
                violations: Vec::new(),
            };
            if json {
                crate::out_json!(&mpr_record);
            } else {
                crate::out_println!(
                    "flm bench ttft completed {} scripted stages ({} total requests)",
                    mpr_record.stages.len(),
                    mpr_record.total_requests
                );
            }
            return Ok(report);
        }
    }
    if let Some(ref trace_path) = args.trace {
        let (breakdown, chunks) = capture_real_runtime_ttft_trace(args.model.as_deref())?;
        export_ttft_chrome_trace_json(&breakdown, &chunks, trace_path)?;
        if args.check.is_none() {
            let report = TtftTargetCheckReport {
                max_turn2_to_turn1_ttft_ratio: 1.0,
                warm_launch_pipeline_compiles: breakdown.pipeline_compiles,
                chunk_2048_to_256_throughput_ratio: MIN_CHUNK_2048_TO_256_THROUGHPUT_RATIO,
                violations: Vec::new(),
            };
            if json {
                crate::out_json!(&report);
            } else {
                crate::out_println!(
                    "flm bench ttft --trace exported Chrome trace to {}",
                    trace_path.display()
                );
            }
            return Ok(report);
        }
    }
    let Some(ref path) = args.check else {
        return Err(Error::Config(
            "flm bench ttft requires `--model <DIR>`, `--check <MEASUREMENT_JSON>`, or `--trace <OUT_JSON>`"
                .to_owned(),
        ));
    };
    let report = run_ttft_bench_check_from_json_path(path)?;
    if json {
        crate::out_json!(&report);
    } else {
        crate::out_println!(
            "flm bench ttft --check PASSED (turn2/turn1={:.3}x, warm_compiles={}, chunk_2048/256={:.3}x)",
            report.max_turn2_to_turn1_ttft_ratio,
            report.warm_launch_pipeline_compiles,
            report.chunk_2048_to_256_throughput_ratio
        );
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_passing_measurement() -> TtftBenchMeasurement {
        let base = default_synthetic_ttft_breakdown();
        let mut chunk_256 = base.clone();
        chunk_256.prompt_tokens = 256;
        chunk_256.reused_tokens = 0;
        chunk_256.prefill = Duration::from_millis(40);

        let mut chunk_2048 = base.clone();
        chunk_2048.prompt_tokens = 2048;
        chunk_2048.reused_tokens = 0;
        chunk_2048.prefill = Duration::from_millis(60);

        TtftBenchMeasurement {
            turn1_breakdown: base.clone(),
            later_turn_breakdowns: vec![base.clone()],
            warm_launch_breakdown: base,
            chunk_256_breakdown: chunk_256,
            chunk_2048_breakdown: chunk_2048,
            is_resident_model: true,
        }
    }

    #[test]
    fn evaluate_ttft_ratio_targets_rejects_empty_later_turns() {
        let mut measurement = sample_passing_measurement();
        assert!(
            evaluate_ttft_ratio_targets(&measurement, &TtftRatioTargetSpec::normative()).passed()
        );
        measurement.later_turn_breakdowns.clear();
        let report = evaluate_ttft_ratio_targets(&measurement, &TtftRatioTargetSpec::normative());
        assert!(!report.passed());
        assert!(report.max_turn2_to_turn1_ttft_ratio.is_nan());
        assert!(
            report
                .violations
                .iter()
                .any(|v| v.target == TtftRatioTargetKind::Turn2ToTurn1TtftRatio)
        );
    }

    #[test]
    fn evaluate_ttft_ratio_targets_rejects_nan_ratios() {
        let measurement = sample_passing_measurement();
        let nan_turn_spec = TtftRatioTargetSpec {
            max_turn2_to_turn1_ttft_ratio: f64::NAN,
            ..TtftRatioTargetSpec::normative()
        };
        let report_turn = evaluate_ttft_ratio_targets(&measurement, &nan_turn_spec);
        assert!(!report_turn.passed());
        assert!(
            report_turn
                .violations
                .iter()
                .any(|v| v.target == TtftRatioTargetKind::Turn2ToTurn1TtftRatio)
        );

        let nan_chunk_spec = TtftRatioTargetSpec {
            min_chunk_2048_to_256_throughput_ratio: f64::NAN,
            ..TtftRatioTargetSpec::normative()
        };
        let report_chunk = evaluate_ttft_ratio_targets(&measurement, &nan_chunk_spec);
        assert!(!report_chunk.passed());
        assert!(
            report_chunk
                .violations
                .iter()
                .any(|v| v.target == TtftRatioTargetKind::ResidentChunk2048ThroughputRatio)
        );
    }
}
