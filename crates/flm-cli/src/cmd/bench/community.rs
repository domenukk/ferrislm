//! Strongly-typed community benchmark JSON output schema (`L188.F(5)`, upstream `Edge0` PR `#151`).
//!
//! Emits a stable, portable JSON summary suitable for community leaderboard submissions and
//! automated cross-engine comparison (`flm bench <model> --community-json [PATH]`).

#![forbid(unsafe_code)]

use std::path::Path;

use flm_common::{Error, Result};
use serde::{Deserialize, Serialize};

use super::types::{BenchOptions, BenchmarkReport};

/// Canonical schema version tag for community benchmark JSON reports.
pub const COMMUNITY_BENCH_SCHEMA_VERSION: &str = "edge0-community-bench-v1";
/// Engine identifier recorded in community benchmark JSON reports.
pub const COMMUNITY_BENCH_ENGINE_NAME: &str = "ferrislm";
/// Sentinel path value indicating stdout emission for `--community-json`.
pub const COMMUNITY_JSON_STDOUT_SENTINEL: &str = "-";

const BYTES_PER_MIB_F64: f64 = 1_048_576.0;
const RATIO_TO_PERCENT_F64: f64 = 100.0;

/// Hardware and runtime environment descriptor inside [`CommunityBenchReport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommunityHardwareInfo {
    /// Host machine identifier / architecture.
    pub host_machine: String,
    /// CPU model description.
    pub cpu_model: String,
    /// OS and kernel version string.
    pub os_kernel: String,
    /// GPU device / Vulkan driver string.
    pub gpu_device: String,
    /// Execution path (`gpu`, `wgpu`, `cpu-reference`).
    pub execution_path: String,
}

/// Model & execution-configuration metadata inside [`CommunityBenchReport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommunityModelInfo {
    /// Model directory basename or identifier.
    pub model_id: String,
    /// Execution class (`dense`, `resident_moe`, `streamed_moe`).
    pub execution_class: String,
    /// Resolved expert LRU slot pool size (`0` for dense models).
    pub slot_pool_size: usize,
    /// Active streaming mode (`verify`, `replace`, `resident`, `soft_miss`, or `"auto"`).
    pub stream_mode: String,
    /// Whether speculative lookahead prerouter was enabled.
    pub prerouter_enabled: bool,
    /// Whether `--prefill-ondemand` mode was enabled.
    pub prefill_ondemand: bool,
}

/// Measured throughput, latency, memory, and MoE residency metrics inside [`CommunityBenchReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CommunityBenchMetrics {
    /// Number of prompt tokens processed during prefill.
    pub prompt_tokens: usize,
    /// Number of timed decode tokens generated.
    pub decode_tokens: usize,
    /// Measured prefill throughput in tokens/second.
    pub prefill_tok_per_sec: f64,
    /// Measured decode throughput in tokens/second.
    pub decode_tok_per_sec: f64,
    /// Measured prefill latency in milliseconds.
    pub prefill_latency_ms: f64,
    /// Measured decode latency per token in milliseconds.
    pub decode_latency_ms: f64,
    /// Peak host process RSS in MiB.
    pub peak_host_rss_mib: f64,
    /// Peak GPU device memory allocated in MiB.
    pub peak_gpu_allocated_mib: f64,
    /// Expert LRU cache hit rate in percent (`0.0..=100.0`).
    pub expert_cache_hit_rate_pct: f64,
    /// Prerouter cold-miss prefetch hit rate in percent (`0.0..=100.0`).
    pub prerouter_hit_rate_pct: f64,
    /// Prerouter predicted-vs-actual set-overlap accuracy in percent (`0.0..=100.0`).
    pub prerouter_overlap_accuracy_pct: f64,
    /// Disk/streaming traffic per generated token in MiB/token.
    pub mb_read_per_token: f64,
}

/// Top-level community benchmark JSON payload (`PR #151`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CommunityBenchReport {
    /// Stable schema version identifier.
    pub schema_version: String,
    /// Inference engine name (`ferrislm`).
    pub engine: String,
    /// Git commit SHA recorded in provenance.
    pub commit_sha: String,
    /// UTC RFC-3339 timestamp of the benchmark run.
    pub timestamp: String,
    /// Hardware & backend provenance summary.
    pub hardware: CommunityHardwareInfo,
    /// Model & streaming configuration summary.
    pub model: CommunityModelInfo,
    /// Measured performance and resource metrics.
    pub metrics: CommunityBenchMetrics,
}

impl CommunityBenchReport {
    /// Convert a measured [`BenchmarkReport`] into the portable community JSON schema.
    #[must_use]
    pub fn from_benchmark_report(
        report: &BenchmarkReport,
        opts: &BenchOptions<'_>,
        prompt_tokens: usize,
    ) -> Self {
        let model_id = opts
            .model_dir
            .file_name()
            .and_then(|n| n.to_str())
            .map_or_else(|| opts.model_dir.display().to_string(), str::to_owned);
        let stream_mode = opts.stream_mode.map_or_else(
            || "auto".to_owned(),
            |m| format!("{m:?}").to_ascii_lowercase(),
        );
        Self {
            schema_version: COMMUNITY_BENCH_SCHEMA_VERSION.to_owned(),
            engine: COMMUNITY_BENCH_ENGINE_NAME.to_owned(),
            commit_sha: report.provenance.commit_sha.clone(),
            timestamp: report.provenance.timestamp.clone(),
            hardware: CommunityHardwareInfo {
                host_machine: report.provenance.host_machine.clone(),
                cpu_model: report.provenance.cpu_model.clone(),
                os_kernel: report.provenance.os_kernel_version.clone(),
                gpu_device: report.provenance.vulkan_driver_name.clone(),
                execution_path: report.provenance.execution_path.as_str().to_owned(),
            },
            model: CommunityModelInfo {
                model_id,
                execution_class: format!("{:?}", report.execution_class),
                slot_pool_size: report.slot_pool_size,
                stream_mode,
                prerouter_enabled: !opts.no_prerouter,
                prefill_ondemand: opts.prefill_ondemand,
            },
            metrics: CommunityBenchMetrics {
                prompt_tokens,
                decode_tokens: opts.tokens,
                prefill_tok_per_sec: report.prefill_tok_per_sec,
                decode_tok_per_sec: report.decode_tok_per_sec,
                prefill_latency_ms: report.prefill_latency_ms,
                decode_latency_ms: report.decode_latency_ms,
                peak_host_rss_mib: bytes_to_mib_f64(report.peak_host_rss_bytes),
                peak_gpu_allocated_mib: bytes_to_mib_f64(report.peak_gpu_allocated_bytes),
                expert_cache_hit_rate_pct: report.expert_cache_hit_rate * RATIO_TO_PERCENT_F64,
                prerouter_hit_rate_pct: report.prerouter_hit_rate * RATIO_TO_PERCENT_F64,
                prerouter_overlap_accuracy_pct: report.prerouter_overlap_accuracy
                    * RATIO_TO_PERCENT_F64,
                mb_read_per_token: report.mb_read_per_token,
            },
        }
    }
}

fn bytes_to_mib_f64(bytes: u64) -> f64 {
    const TWO_POW_32_F64: f64 = 4_294_967_296.0;
    let [b0, b1, b2, b3, b4, b5, b6, b7] = bytes.to_le_bytes();
    let lo = f64::from(u32::from_le_bytes([b0, b1, b2, b3]));
    let hi = f64::from(u32::from_le_bytes([b4, b5, b6, b7]));
    (hi * TWO_POW_32_F64 + lo) / BYTES_PER_MIB_F64
}

/// Write a [`CommunityBenchReport`] to `dest_path` (or stdout if `dest_path == "-"`).
///
/// # Errors
/// Returns an error if serialization or file I/O fails.
pub fn emit_community_bench_json(dest_path: &Path, report: &CommunityBenchReport) -> Result<()> {
    if dest_path == Path::new(COMMUNITY_JSON_STDOUT_SENTINEL) {
        crate::out_json!(report);
        return Ok(());
    }
    let json = serde_json::to_string_pretty(report)
        .map_err(|err| Error::Config(format!("failed serializing community bench JSON: {err}")))?;
    if let Some(parent) = dest_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|err| {
            Error::Config(format!(
                "failed creating parent directory {}: {err}",
                parent.display()
            ))
        })?;
    }
    std::fs::write(dest_path, format!("{json}\n")).map_err(|err| {
        Error::Config(format!(
            "failed writing community bench JSON to {}: {err}",
            dest_path.display()
        ))
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::cmd::bench::types::{
        BenchmarkReport, ExecutionPath, MatmulPlanTelemetry, Provenance,
    };

    fn sample_report() -> BenchmarkReport {
        BenchmarkReport {
            provenance: Provenance {
                commit_sha: "abc1234".to_owned(),
                host_machine: "x86_64-linux".to_owned(),
                cpu_model: "Threadripper PRO".to_owned(),
                os_kernel_version: "Linux 6.12".to_owned(),
                vulkan_driver_name: "AMD Radeon PRO W6400".to_owned(),
                vulkan_device_id: "1002:7422".to_owned(),
                execution_path: ExecutionPath::Gpu,
                binary_path: "target/release/flm".to_owned(),
                command: "flm bench models/edge0-8b".to_owned(),
                kernel_providers: Vec::new(),
                timestamp: "2026-11-26T00:00:00Z".to_owned(),
            },
            mpr: crate::cmd::bench::mpr::MeasurementProvenanceRecord::default(),
            execution_class: flm_common::ExecutionClass::StreamedMoe,
            host_tier: flm_common::HostTier::T0,
            slot_pool_size: 512,
            prefetch_depth: 1,
            kv_budget_bytes: 256 * 1024 * 1024,
            operating_point: crate::cmd::bench::mpr::OperatingPoint::default(),
            measured_h: crate::cmd::bench::mpr::MeasuredHitRateDistribution::default(),
            io_identity: None,
            prefill_tok_per_sec: 412.5,
            decode_tok_per_sec: 21.4,
            prefill_latency_ms: 155.2,
            decode_latency_ms: 46.7,
            peak_host_rss_bytes: 1_073_741_824,
            peak_gpu_allocated_bytes: 536_870_912,
            cache_hits: 900,
            cache_misses: 100,
            cache_evictions: 40,
            bytes_streamed: 12_000_000,
            bytes_per_token: 93_750.0,
            expert_cache_hit_rate: 0.90,
            prerouter_hit_rate: 0.72,
            prerouter_overlap_accuracy: 0.65,
            mb_read_per_token: 12.5,
            per_kernel_ms: BTreeMap::new(),
            per_stage_ms: BTreeMap::new(),
            t1_clip_guard_fires: 0,
            coactivation: None,
            energy: crate::cmd::bench::energy::EnergyMeasurement {
                source: crate::cmd::bench::energy::EnergySensorSource::UnavailableOnHost {
                    reason: "test".to_owned(),
                },
                total_joules: None,
                joules_per_token: None,
                avg_watts: None,
            },
            matmul_plan: MatmulPlanTelemetry::default(),
            decode_insights: None,
            load_insights: None,
        }
    }

    #[test]
    fn test_l188f_community_bench_json_schema_round_trip_and_file_write() {
        let model_path = Path::new("models/edge0-8b");
        let opts = BenchOptions {
            model_dir: model_path,
            arch: None,
            tokens: 128,
            warmup_tokens: 4,
            profile_tokens: 8,
            drop_page_cache: false,
            prompt: None,
            json_output: false,
            baseline_path: None,
            output_markdown: None,
            generate_baseline: None,
            community_json: None,
            backend: crate::backend::BackendKind::Auto,
            no_prerouter: false,
            slots: Some(512),
            cold_cache: false,
            stream_mode: Some(flm_stream::StreamMode::Replace),
            prefill_ondemand: true,
        };
        let report = sample_report();
        let community = CommunityBenchReport::from_benchmark_report(&report, &opts, 64);

        assert_eq!(community.schema_version, COMMUNITY_BENCH_SCHEMA_VERSION);
        assert_eq!(community.engine, COMMUNITY_BENCH_ENGINE_NAME);
        assert_eq!(community.model.model_id, "edge0-8b");
        assert_eq!(community.model.slot_pool_size, 512);
        assert!(community.model.prerouter_enabled);
        assert!(community.model.prefill_ondemand);
        assert_eq!(community.metrics.prompt_tokens, 64);
        assert_eq!(community.metrics.decode_tokens, 128);
        assert!((community.metrics.peak_host_rss_mib - 1024.0).abs() < 1e-6);
        assert!((community.metrics.peak_gpu_allocated_mib - 512.0).abs() < 1e-6);
        assert!((community.metrics.expert_cache_hit_rate_pct - 90.0).abs() < 1e-6);
        assert!((community.metrics.prerouter_hit_rate_pct - 72.0).abs() < 1e-6);
        assert!((community.metrics.prerouter_overlap_accuracy_pct - 65.0).abs() < 1e-6);

        let tmp = tempfile::tempdir().expect("tempdir");
        let out_file = tmp.path().join("nested").join("community_bench.json");
        emit_community_bench_json(&out_file, &community).expect("write community JSON");
        let parsed: CommunityBenchReport =
            serde_json::from_str(&std::fs::read_to_string(&out_file).expect("read written JSON"))
                .expect("round-trip deserialize");
        assert_eq!(parsed, community);
    }
}
