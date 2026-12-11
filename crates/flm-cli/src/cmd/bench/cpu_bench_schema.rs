//! Schema, CLI argument parsing, and JSON validation for `flm bench cpu` (`L141.C.3`).
//!
//! (`docs/design/llama_cpp_parity.md` §11.3–§11.4, `docs/roadmap/TODO_benchmarks.md` §H B.40–B.41).

use std::path::Path;

use flm_common::{Error, Result};
use flm_quant::{
    TILE_ROWS,
    flm_cpu_kernels::{CpuKernelTier, QK_K, supported_tiers},
};
use serde::{Deserialize, Serialize};

use super::MeasurementProvenanceRecord;

/// Required JSON field name for the normative Measurement Provenance Record ID.
pub const COL_CPU_BENCH_MPR_ID: &str = "mpr_id";
/// Required JSON field name for the evaluated [`CpuKernelTier`].
pub const COL_CPU_BENCH_TIER: &str = "tier";
/// Required JSON field name for the configured [`flm_common::CpuThreadPool`] worker thread count.
pub const COL_CPU_BENCH_THREADS: &str = "threads";
/// Required JSON field name for whether 4-row tile weight repacking (`Q4_Tile4x8`) is active.
pub const COL_CPU_BENCH_REPACK: &str = "repack";
/// Required JSON field name for host GEMV throughput in `GFLOP/s`.
pub const COL_CPU_BENCH_GEMV_GFLOPS: &str = "gemv_throughput_gflops";
/// Required JSON field name for host GEMV decode equivalent throughput in `tokens/s`.
pub const COL_CPU_BENCH_GEMV_TPS: &str = "gemv_tok_per_sec";
/// Required JSON field name for host GEMM throughput in `GFLOP/s`.
pub const COL_CPU_BENCH_GEMM_GFLOPS: &str = "gemm_throughput_gflops";
/// Required JSON field name for host GEMM prefill equivalent throughput in `tokens/s`.
pub const COL_CPU_BENCH_GEMM_TPS: &str = "gemm_tok_per_sec";
/// Required JSON field name for host GEMV effective memory bandwidth in `GB/s`.
pub const COL_CPU_BENCH_BANDWIDTH_GBPS: &str = "effective_bandwidth_gbps";
/// Required JSON field name for host GEMM effective memory bandwidth in `GB/s`.
pub const COL_CPU_BENCH_GEMM_BANDWIDTH_GBPS: &str = "gemm_effective_bandwidth_gbps";
/// Required JSON field name for [`flm_common::CpuThreadPool`] barrier time per layer in microseconds (`µs`).
pub const COL_CPU_BENCH_BARRIER_US: &str = "barrier_time_per_layer_us";
/// Required JSON field name for [`flm_common::CpuThreadPool`] barrier time per layer in nanoseconds (`ns`).
pub const COL_CPU_BENCH_BARRIER_NS: &str = "barrier_time_per_layer_ns";

/// Canonical required fields on every row in `flm bench cpu` JSON output (`L141.C.3`).
pub const CPU_BENCH_REQUIRED_ROW_FIELDS: &[&str] = &[
    COL_CPU_BENCH_MPR_ID,
    COL_CPU_BENCH_TIER,
    COL_CPU_BENCH_THREADS,
    COL_CPU_BENCH_REPACK,
    COL_CPU_BENCH_GEMV_GFLOPS,
    COL_CPU_BENCH_GEMV_TPS,
    COL_CPU_BENCH_GEMM_GFLOPS,
    COL_CPU_BENCH_GEMM_TPS,
    COL_CPU_BENCH_BANDWIDTH_GBPS,
    COL_CPU_BENCH_GEMM_BANDWIDTH_GBPS,
    COL_CPU_BENCH_BARRIER_US,
    COL_CPU_BENCH_BARRIER_NS,
];

/// Default input feature dimension (`K`) for host kernel microbenchmarks (`multiple of 256`).
pub const DEFAULT_CPU_BENCH_IN_FEATURES: usize = 512;
/// Default output feature dimension (`N`) for host kernel microbenchmarks (`multiple of 4`).
pub const DEFAULT_CPU_BENCH_OUT_FEATURES: usize = 256;
/// Default batch token count (`M`) for host GEMM microbenchmarks.
pub const DEFAULT_CPU_BENCH_BATCH_SIZE: usize = 8;
/// Default simulated transformer layer count for per-layer barrier latency measurement.
pub const DEFAULT_CPU_BENCH_LAYERS: usize = 16;
/// Default number of timed repetitions per `(tier, threads)` point.
pub const DEFAULT_CPU_BENCH_REPS: usize = 100;
/// Quantization group size used for `Affine4` host GEMV/GEMM benchmarks.
pub const DEFAULT_CPU_BENCH_GROUP_SIZE: usize = 32;

/// Parsed CLI configuration for `flm bench cpu --tier <tier> --threads <list>` (`L141.C.3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpuBenchCliArgs {
    /// Validated CPU kernel tiers to benchmark (`--tier`).
    pub tiers: Vec<CpuKernelTierValue>,
    /// Worker thread counts to benchmark (`--threads`).
    pub threads: Vec<usize>,
    /// Whether 4-row interleaved tile weight repacking (`Q4_Tile4x8`) is enabled (`--repack` / `--no-repack`).
    pub repack: bool,
    /// Input feature dimension `K` (`--in-features`).
    pub in_features: usize,
    /// Output feature dimension `N` (`--out-features`).
    pub out_features: usize,
    /// Batch token count `M` for GEMM (`--batch-size`).
    pub batch_size: usize,
    /// Number of transformer layers for barrier timing (`--layers`).
    pub layers: usize,
    /// Number of timed repetitions per `(tier, threads)` configuration (`--reps`).
    pub reps: usize,
}

/// Serde-compatible wrapper around [`CpuKernelTier`] using its canonical lowercase identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CpuKernelTierValue(pub CpuKernelTier);

impl CpuKernelTierValue {
    /// Return the inner [`CpuKernelTier`].
    #[must_use]
    pub const fn tier(self) -> CpuKernelTier {
        self.0
    }

    /// Return the canonical string name of the tier (`scalar`, `avx2_fma`, `avx_vnni`, etc.).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        self.0.as_str()
    }
}

impl std::fmt::Display for CpuKernelTierValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0.as_str())
    }
}

impl Serialize for CpuKernelTierValue {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(self.0.as_str())
    }
}

impl<'de> Deserialize<'de> for CpuKernelTierValue {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        let tier = CpuKernelTier::parse_unvalidated(&raw).map_err(serde::de::Error::custom)?;
        Ok(Self(tier))
    }
}

/// A single `(tier, threads)` measurement row emitted by `flm bench cpu` (`L141.C.3`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CpuBenchRow {
    /// Normative Measurement Provenance Record ID (`mpr_id`).
    pub mpr_id: String,
    /// Active CPU SIMD kernel tier (`tier`, e.g. `"scalar"`, `"avx2_fma"`, `"avx512_vnni"`).
    pub tier: String,
    /// Configured [`flm_common::CpuThreadPool`] worker thread count (`threads`).
    pub threads: usize,
    /// Whether 4-row interleaved tile weight repacking (`Q4_Tile4x8`) was used (`repack`).
    pub repack: bool,
    /// Input feature dimension (`K`).
    pub in_features: usize,
    /// Output feature dimension (`N`).
    pub out_features: usize,
    /// Batch size (`M`) for GEMM.
    pub batch_size: usize,
    /// Simulated transformer layer count for per-layer barrier timing.
    pub layers: usize,
    /// Timed repetitions executed.
    pub reps: usize,
    /// Host GEMV throughput in `GFLOP/s` (`gemv_throughput_gflops`).
    pub gemv_throughput_gflops: f64,
    /// Host GEMV decode token throughput in `tokens/s` (`gemv_tok_per_sec`).
    pub gemv_tok_per_sec: f64,
    /// Host GEMM throughput in `GFLOP/s` (`gemm_throughput_gflops`).
    pub gemm_throughput_gflops: f64,
    /// Host GEMM prefill token throughput in `tokens/s` (`gemm_tok_per_sec`).
    pub gemm_tok_per_sec: f64,
    /// Host GEMV effective memory bandwidth in `GB/s` (`effective_bandwidth_gbps`).
    pub effective_bandwidth_gbps: f64,
    /// Host GEMM effective memory bandwidth in `GB/s` (`gemm_effective_bandwidth_gbps`).
    pub gemm_effective_bandwidth_gbps: f64,
    /// Spin-then-park barrier latency per layer in microseconds (`barrier_time_per_layer_us`).
    pub barrier_time_per_layer_us: f64,
    /// Spin-then-park barrier latency per layer in nanoseconds (`barrier_time_per_layer_ns`).
    pub barrier_time_per_layer_ns: f64,
    /// Number of pool barrier generations completed during this row's measurement.
    pub completed_pool_generations: usize,
    /// Deterministic numerical checksum of kernel outputs across all evaluated projections.
    pub checksum: f64,
}

/// Complete JSON report emitted by `flm bench cpu` (`L141.C.3`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CpuBenchReport {
    /// Schema version (`MPR_SCHEMA_VERSION`).
    pub schema_version: u32,
    /// Normative Measurement Provenance Record ID (`mpr_id`).
    pub mpr_id: String,
    /// Full Measurement Provenance Record (`mpr`).
    pub mpr: MeasurementProvenanceRecord,
    /// Summary of detected CPU hardware features (`detected_features`).
    pub detected_features: String,
    /// All kernel tiers supported by the current host CPU (`supported_tiers`).
    pub supported_tiers: Vec<String>,
    /// Highest capability kernel tier supported by the current host CPU (`highest_tier`).
    pub highest_tier: String,
    /// Primary row's kernel tier (`tier`).
    pub tier: String,
    /// Primary row's worker thread count (`threads`).
    pub threads: usize,
    /// Primary row's repack mode (`repack`).
    pub repack: bool,
    /// Primary row's GEMV throughput in `GFLOP/s` (`gemv_throughput_gflops`).
    pub gemv_throughput_gflops: f64,
    /// Primary row's GEMV decode throughput in `tokens/s` (`gemv_tok_per_sec`).
    pub gemv_tok_per_sec: f64,
    /// Primary row's GEMM throughput in `GFLOP/s` (`gemm_throughput_gflops`).
    pub gemm_throughput_gflops: f64,
    /// Primary row's GEMM prefill throughput in `tokens/s` (`gemm_tok_per_sec`).
    pub gemm_tok_per_sec: f64,
    /// Primary row's GEMV effective bandwidth in `GB/s` (`effective_bandwidth_gbps`).
    pub effective_bandwidth_gbps: f64,
    /// Primary row's GEMM effective bandwidth in `GB/s` (`gemm_effective_bandwidth_gbps`).
    pub gemm_effective_bandwidth_gbps: f64,
    /// Primary row's barrier latency per layer in microseconds (`barrier_time_per_layer_us`).
    pub barrier_time_per_layer_us: f64,
    /// Primary row's barrier latency per layer in nanoseconds (`barrier_time_per_layer_ns`).
    pub barrier_time_per_layer_ns: f64,
    /// All measured `(tier, threads)` rows (`rows`).
    pub rows: Vec<CpuBenchRow>,
}

/// Parse a comma-separated list of [`CpuKernelTier`] selections (`scalar`, `auto`, `all`, `avx2_fma`, etc.).
///
/// Every requested tier is validated against [`flm_quant::flm_cpu_kernels::CpuFeatureSet::detect`]
/// so unknown or unsupported tiers fail immediately with a loud [`Error::Config`] error (`L141.C.3`).
///
/// # Errors
/// Returns [`Error::Config`] if `raw` is empty, names an unknown tier, or names a tier unsupported by the host CPU.
pub fn parse_cpu_bench_tiers(raw: &str) -> Result<Vec<CpuKernelTierValue>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(Error::Config("--tier argument cannot be empty".to_owned()));
    }
    let mut out = Vec::new();
    for segment in trimmed.split(',') {
        let token = segment.trim();
        if token.is_empty() {
            return Err(Error::Config(format!(
                "empty element in --tier list '{raw}'"
            )));
        }
        if token.eq_ignore_ascii_case("all") {
            for tier in supported_tiers() {
                let val = CpuKernelTierValue(tier);
                if !out.contains(&val) {
                    out.push(val);
                }
            }
            continue;
        }
        let selected =
            CpuKernelTier::select(token).map_err(|err| Error::Config(err.to_string()))?;
        let val = CpuKernelTierValue(selected);
        if !out.contains(&val) {
            out.push(val);
        }
    }
    if out.is_empty() {
        return Err(Error::Config(
            "--tier resolved to zero supported tiers".to_owned(),
        ));
    }
    Ok(out)
}

/// Parse a comma-separated list of worker thread counts (e.g. `"1,2,4,8"` or `"1,all"`).
///
/// # Errors
/// Returns [`Error::Config`] if `raw` is empty, contains `0`, or fails integer parsing.
pub fn parse_cpu_bench_threads(raw: &str) -> Result<Vec<usize>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(Error::Config(
            "--threads argument cannot be empty".to_owned(),
        ));
    }
    let mut out = Vec::new();
    for segment in trimmed.split(',') {
        let token = segment.trim();
        if token.is_empty() {
            return Err(Error::Config(format!(
                "empty element in --threads list '{raw}'"
            )));
        }
        let count = if token.eq_ignore_ascii_case("all") || token.eq_ignore_ascii_case("auto") {
            flm_common::Parallelism::current().worker_count().max(1)
        } else {
            token.parse::<usize>().map_err(|err| {
                Error::Config(format!(
                    "invalid thread count '{token}' in --threads: {err}"
                ))
            })?
        };
        if count == 0 {
            return Err(Error::Config(
                "--threads values must be >= 1 (got 0)".to_owned(),
            ));
        }
        out.push(count);
    }
    Ok(out)
}

struct CpuBenchParseState {
    tiers: Option<Vec<CpuKernelTierValue>>,
    threads: Option<Vec<usize>>,
    repack: bool,
    in_features: usize,
    out_features: usize,
    batch_size: usize,
    layers: usize,
    reps: usize,
}

impl Default for CpuBenchParseState {
    fn default() -> Self {
        Self {
            tiers: None,
            threads: None,
            repack: true,
            in_features: DEFAULT_CPU_BENCH_IN_FEATURES,
            out_features: DEFAULT_CPU_BENCH_OUT_FEATURES,
            batch_size: DEFAULT_CPU_BENCH_BATCH_SIZE,
            layers: DEFAULT_CPU_BENCH_LAYERS,
            reps: DEFAULT_CPU_BENCH_REPS,
        }
    }
}

impl CpuBenchParseState {
    fn apply_flag_value(&mut self, flag: &str, val: &str) -> Result<()> {
        match flag {
            "--tier" => {
                let parsed = parse_cpu_bench_tiers(val)?;
                match self.tiers.as_mut() {
                    Some(existing) => {
                        for item in parsed {
                            if !existing.contains(&item) {
                                existing.push(item);
                            }
                        }
                    }
                    None => self.tiers = Some(parsed),
                }
            }
            "--threads" | "-t" => {
                let parsed = parse_cpu_bench_threads(val)?;
                match self.threads.as_mut() {
                    Some(existing) => existing.extend(parsed),
                    None => self.threads = Some(parsed),
                }
            }
            "--repack" => {
                self.repack = match val.trim().to_ascii_lowercase().as_str() {
                    "true" | "1" | "yes" | "on" => true,
                    "false" | "0" | "no" | "off" => false,
                    other => {
                        return Err(Error::Config(format!(
                            "invalid boolean '{other}' for --repack; expected true or false"
                        )));
                    }
                };
            }
            "--in-features" | "-k" => {
                let parsed = val.parse::<usize>().map_err(|err| {
                    Error::Config(format!("invalid --in-features integer '{val}': {err}"))
                })?;
                if parsed == 0 || !parsed.is_multiple_of(QK_K) {
                    return Err(Error::Config(format!(
                        "--in-features ({parsed}) must be a non-zero multiple of {QK_K}"
                    )));
                }
                self.in_features = parsed;
            }
            "--out-features" | "-n" => {
                let parsed = val.parse::<usize>().map_err(|err| {
                    Error::Config(format!("invalid --out-features integer '{val}': {err}"))
                })?;
                if parsed == 0 || !parsed.is_multiple_of(TILE_ROWS) {
                    return Err(Error::Config(format!(
                        "--out-features ({parsed}) must be a non-zero multiple of {TILE_ROWS}"
                    )));
                }
                self.out_features = parsed;
            }
            "--batch-size" | "-b" => {
                let parsed = val.parse::<usize>().map_err(|err| {
                    Error::Config(format!("invalid --batch-size integer '{val}': {err}"))
                })?;
                if parsed == 0 {
                    return Err(Error::Config("--batch-size must be >= 1".to_owned()));
                }
                self.batch_size = parsed;
            }
            "--layers" => {
                let parsed = val.parse::<usize>().map_err(|err| {
                    Error::Config(format!("invalid --layers integer '{val}': {err}"))
                })?;
                if parsed == 0 {
                    return Err(Error::Config("--layers must be >= 1".to_owned()));
                }
                self.layers = parsed;
            }
            "--reps" | "-r" => {
                let parsed = val.parse::<usize>().map_err(|err| {
                    Error::Config(format!("invalid --reps integer '{val}': {err}"))
                })?;
                if parsed == 0 {
                    return Err(Error::Config("--reps must be >= 1".to_owned()));
                }
                self.reps = parsed;
            }
            "--backend" | "--log-level" | "--log-file" => {}
            other => {
                return Err(Error::Config(format!(
                    "unknown `flm bench cpu` option '{other}'; supported flags: --tier, --threads, --repack, --no-repack, --in-features, --out-features, --batch-size, --layers, --reps"
                )));
            }
        }
        Ok(())
    }
    fn into_cli_args(self) -> Result<CpuBenchCliArgs> {
        let resolved_tiers = if let Some(list) = self.tiers {
            list
        } else {
            let auto_tier =
                CpuKernelTier::select("auto").map_err(|err| Error::Config(err.to_string()))?;
            vec![CpuKernelTierValue(auto_tier)]
        };
        let resolved_threads = if let Some(list) = self.threads {
            list
        } else {
            let hw = flm_common::Parallelism::current().worker_count().max(1);
            if hw > 1 { vec![1, hw] } else { vec![1] }
        };

        Ok(CpuBenchCliArgs {
            tiers: resolved_tiers,
            threads: resolved_threads,
            repack: self.repack,
            in_features: self.in_features,
            out_features: self.out_features,
            batch_size: self.batch_size,
            layers: self.layers,
            reps: self.reps,
        })
    }
}

/// Parse `flm bench cpu` CLI arguments when the `cpu` subcommand is invoked (`L141.C.3`).
///
/// Returns `Ok(None)` when the invocation is not `flm bench cpu`.
///
/// # Errors
/// Returns [`Error::Config`] if any `--tier`, `--threads`, or dimension flag is invalid or unsupported.
pub fn parse_cpu_bench_cli_args<I, S>(
    raw_args: I,
    fallback_model_dir: Option<&Path>,
) -> Result<Option<CpuBenchCliArgs>>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let tokens: Vec<String> = raw_args
        .into_iter()
        .map(|item| item.as_ref().to_owned())
        .collect();

    let mut tail_start = None;
    if let Some(bench_idx) = tokens.iter().position(|tok| tok == "bench") {
        let after_bench = tokens.get(bench_idx.saturating_add(1)..).unwrap_or(&[]);
        if after_bench.first().is_some_and(|sub| sub == "cpu") {
            tail_start = Some(bench_idx.saturating_add(2));
        }
    }
    if tail_start.is_none()
        && fallback_model_dir
            .and_then(Path::to_str)
            .is_some_and(|s| s == "cpu")
    {
        tail_start = Some(tokens.len());
    }

    let Some(start_idx) = tail_start else {
        return Ok(None);
    };
    let tail = tokens.get(start_idx..).unwrap_or(&[]);
    let mut state = CpuBenchParseState::default();

    let mut cursor = 0usize;
    while cursor < tail.len() {
        let Some(arg) = tail.get(cursor) else {
            break;
        };
        if arg == "--repack" {
            if let Some(next_str) = tail.get(cursor.saturating_add(1)).map(String::as_str)
                && matches!(
                    next_str.trim().to_ascii_lowercase().as_str(),
                    "true" | "false" | "1" | "0" | "yes" | "no" | "on" | "off"
                )
            {
                state.apply_flag_value("--repack", next_str)?;
                cursor = cursor.saturating_add(2);
            } else {
                state.repack = true;
                cursor = cursor.saturating_add(1);
            }
            continue;
        }
        if arg == "--no-repack" {
            state.repack = false;
            cursor = cursor.saturating_add(1);
            continue;
        }
        if matches!(
            arg.as_str(),
            "--json" | "--quiet" | "-q" | "--verbose" | "-v"
        ) {
            cursor = cursor.saturating_add(1);
            continue;
        }

        let (flag, val, step) = if let Some((f, inline_val)) = arg.split_once('=') {
            (f, inline_val, 1usize)
        } else {
            let next_val = tail
                .get(cursor.saturating_add(1))
                .map(String::as_str)
                .ok_or_else(|| Error::Config(format!("missing value for {arg}")))?;
            (arg.as_str(), next_val, 2usize)
        };

        state.apply_flag_value(flag, val)?;
        cursor = cursor.saturating_add(step);
    }

    state.into_cli_args().map(Some)
}

/// Serialize a [`CpuBenchReport`] to pretty-printed JSON (`L141.C.3`).
///
/// # Errors
/// Returns [`Error::Config`] if JSON serialization fails.
pub fn format_cpu_bench_json(report: &CpuBenchReport) -> Result<String> {
    serde_json::to_string_pretty(report)
        .map_err(|err| Error::Config(format!("failed to serialize CPU bench JSON: {err}")))
}

fn validate_row_metrics(
    row_obj: &serde_json::Map<String, serde_json::Value>,
    row_label: &str,
) -> Result<()> {
    for &positive_metric in &[
        COL_CPU_BENCH_GEMV_GFLOPS,
        COL_CPU_BENCH_GEMV_TPS,
        COL_CPU_BENCH_GEMM_GFLOPS,
        COL_CPU_BENCH_GEMM_TPS,
        COL_CPU_BENCH_BANDWIDTH_GBPS,
        COL_CPU_BENCH_GEMM_BANDWIDTH_GBPS,
    ] {
        let val = row_obj
            .get(positive_metric)
            .and_then(serde_json::Value::as_f64)
            .ok_or_else(|| {
                Error::Config(format!(
                    "CPU bench JSON {row_label} field '{positive_metric}' must be a finite number"
                ))
            })?;
        if !val.is_finite() || val <= 0.0 {
            return Err(Error::Config(format!(
                "CPU bench JSON {row_label} field '{positive_metric}' must be > 0.0 (got {val})"
            )));
        }
    }

    for &non_neg_metric in &[COL_CPU_BENCH_BARRIER_US, COL_CPU_BENCH_BARRIER_NS] {
        let val = row_obj
            .get(non_neg_metric)
            .and_then(serde_json::Value::as_f64)
            .ok_or_else(|| {
                Error::Config(format!(
                    "CPU bench JSON {row_label} field '{non_neg_metric}' must be a finite number"
                ))
            })?;
        if !val.is_finite() || val < 0.0 {
            return Err(Error::Config(format!(
                "CPU bench JSON {row_label} field '{non_neg_metric}' must be >= 0.0 (got {val})"
            )));
        }
    }
    Ok(())
}

fn validate_row_object(
    row_obj: &serde_json::Map<String, serde_json::Value>,
    row_label: &str,
) -> Result<()> {
    for &field in CPU_BENCH_REQUIRED_ROW_FIELDS {
        if !row_obj.contains_key(field) {
            return Err(Error::Config(format!(
                "CPU bench JSON {row_label} missing required field '{field}'"
            )));
        }
    }

    let mpr_id = row_obj
        .get(COL_CPU_BENCH_MPR_ID)
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| {
            Error::Config(format!(
                "CPU bench JSON {row_label} field '{COL_CPU_BENCH_MPR_ID}' must be a string"
            ))
        })?;
    if mpr_id.trim().is_empty() {
        return Err(Error::Config(format!(
            "CPU bench JSON {row_label} field '{COL_CPU_BENCH_MPR_ID}' must be non-empty"
        )));
    }

    let tier_str = row_obj
        .get(COL_CPU_BENCH_TIER)
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| {
            Error::Config(format!(
                "CPU bench JSON {row_label} field '{COL_CPU_BENCH_TIER}' must be a string"
            ))
        })?;
    if tier_str.trim().is_empty() {
        return Err(Error::Config(format!(
            "CPU bench JSON {row_label} field '{COL_CPU_BENCH_TIER}' must be non-empty"
        )));
    }
    CpuKernelTier::parse_unvalidated(tier_str).map_err(|err| {
        Error::Config(format!(
            "CPU bench JSON {row_label} has invalid '{COL_CPU_BENCH_TIER}' value '{tier_str}': {err}"
        ))
    })?;

    let threads = row_obj
        .get(COL_CPU_BENCH_THREADS)
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| {
            Error::Config(format!(
                "CPU bench JSON {row_label} field '{COL_CPU_BENCH_THREADS}' must be an unsigned integer"
            ))
        })?;
    if threads == 0 {
        return Err(Error::Config(format!(
            "CPU bench JSON {row_label} field '{COL_CPU_BENCH_THREADS}' must be >= 1"
        )));
    }

    if !row_obj
        .get(COL_CPU_BENCH_REPACK)
        .is_some_and(serde_json::Value::is_boolean)
    {
        return Err(Error::Config(format!(
            "CPU bench JSON {row_label} field '{COL_CPU_BENCH_REPACK}' must be a boolean"
        )));
    }

    validate_row_metrics(row_obj, row_label)
}

/// Validate that a rendered `flm bench cpu` JSON document satisfies the required schema (`L141.C.3`).
///
/// Verifies top-level provenance (`mpr`, `mpr_id`, `tier`, `threads`, throughput, bandwidth, and
/// barrier fields) as well as every entry in `rows`, then deserializes and returns the typed
/// [`CpuBenchReport`].
///
/// # Errors
/// Returns [`Error::Config`] naming any missing or invalid field (including `tier` for Gate R).
pub fn validate_cpu_bench_json_schema(rendered: &str) -> Result<CpuBenchReport> {
    let raw_val: serde_json::Value = serde_json::from_str(rendered)
        .map_err(|err| Error::Config(format!("invalid CPU bench JSON: {err}")))?;
    let root = raw_val
        .as_object()
        .ok_or_else(|| Error::Config("CPU bench JSON root must be an object".to_owned()))?;

    validate_row_object(root, "root")?;

    if !root.get("mpr").is_some_and(serde_json::Value::is_object) {
        return Err(Error::Config(
            "CPU bench JSON root missing required 'mpr' object".to_owned(),
        ));
    }

    let rows_arr = root
        .get("rows")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| Error::Config("CPU bench JSON root missing 'rows' array".to_owned()))?;
    if rows_arr.is_empty() {
        return Err(Error::Config(
            "CPU bench JSON 'rows' array must contain at least 1 row".to_owned(),
        ));
    }

    for (idx, item) in rows_arr.iter().enumerate() {
        let row_obj = item
            .as_object()
            .ok_or_else(|| Error::Config(format!("CPU bench JSON row {idx} is not an object")))?;
        validate_row_object(row_obj, &format!("row {idx}"))?;
    }

    let report: CpuBenchReport = serde_json::from_str(rendered).map_err(|err| {
        Error::Config(format!(
            "CPU bench JSON failed typed CpuBenchReport deserialization: {err}"
        ))
    })?;
    let missing_mpr = report.mpr.missing_fields();
    if !missing_mpr.is_empty() {
        return Err(Error::Config(format!(
            "CPU bench MPR is incomplete; missing fields: {}",
            missing_mpr.join(", ")
        )));
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_cpu_bench_cli_args_accepts_repack_standalone_and_explicit_bool() {
        let standalone =
            parse_cpu_bench_cli_args(["flm", "bench", "cpu", "--repack", "--reps", "5"], None)
                .expect("parse standalone --repack")
                .expect("matched cpu bench");
        assert!(standalone.repack);
        assert_eq!(standalone.reps, 5);

        let explicit_false = parse_cpu_bench_cli_args(
            ["flm", "bench", "cpu", "--repack", "false", "--reps", "5"],
            None,
        )
        .expect("parse --repack false")
        .expect("matched cpu bench");
        assert!(!explicit_false.repack);
        assert_eq!(explicit_false.reps, 5);
    }
}
