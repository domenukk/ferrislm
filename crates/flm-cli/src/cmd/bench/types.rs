//! Data structures, options, and constants for benchmark reports and comparisons.

use std::{collections::BTreeMap, path::Path};

use serde::{Deserialize, Serialize};

pub use super::coactivation::{
    CoActivatedPair, CoActivationSummary, CoActivationTrace, CoActivationTracker,
    LayerCoActivationSummary, StepRoutingRecord,
};
use crate::backend::BackendKind;

/// Default path to the baseline benchmark JSON file.
pub const DEFAULT_BASELINE_PATH: &str = "benches/baseline.json";
/// Default path to the llama.cpp dense baseline benchmark JSON fixture.
pub const DEFAULT_LLAMACPP_DENSE_BASELINE_PATH: &str = "benches/llamacpp_dense_baseline.json";
/// Default path to publish the comparative Markdown report.
pub const DEFAULT_COMPARISON_PATH: &str = "benches/comparison.md";

/// Default peak GPU allocation ceiling in bytes (~1.0 GB).
pub const PEAK_GPU_ALLOCATED_BYTES_CEILING: u64 = 1_073_741_824;

/// Key for 4-bit GEMV decode kernel latency breakdown.
pub const KEY_QMV_4BIT: &str = "qmv_4bit";
/// Key for expert-gathered 4-bit GEMV decode kernel latency breakdown.
pub const KEY_GATHER_QMV_4BIT: &str = "gather_qmv_4bit";
/// Key for attention decode kernel latency breakdown.
pub const KEY_ATTENTION: &str = "attention";
/// Key for normalization and elementwise kernels latency breakdown.
pub const KEY_NORM_AND_ELEMENTWISE: &str = "norm_and_elementwise";

/// Label for prefill throughput metric.
pub const METRIC_PREFILL_THROUGHPUT: &str = "Prefill Throughput";
/// Label for prefill latency metric.
pub const METRIC_PREFILL_LATENCY: &str = "Prefill Latency";
/// Label for decode throughput metric.
pub const METRIC_DECODE_THROUGHPUT: &str = "Decode Throughput";
/// Label for decode latency metric.
pub const METRIC_DECODE_LATENCY: &str = "Decode Latency";
/// Label for peak host RSS metric.
pub const METRIC_PEAK_HOST_RSS: &str = "Peak Host RSS";
/// Label for peak GPU allocation metric.
pub const METRIC_PEAK_GPU_RAM: &str = "Peak GPU Allocation";
/// Label for expert cache hit rate metric.
pub const METRIC_EXPERT_CACHE_HIT_RATE: &str = "Expert LRU Hit Rate";
/// Label for prerouter hit rate metric.
pub const METRIC_PREROUTER_HIT_RATE: &str = "Prerouter Hit Rate";
/// Label for disk traffic per token metric.
pub const METRIC_DISK_TRAFFIC: &str = "Disk Traffic";
/// Label for 4-bit QMV kernel latency metric.
pub const METRIC_KERNEL_QMV_4BIT: &str = "Kernel: qmv_4bit";
/// Label for gather 4-bit QMV kernel latency metric.
pub const METRIC_KERNEL_GATHER_QMV_4BIT: &str = "Kernel: gather_qmv_4bit";
/// Label for attention decode kernel latency metric.
pub const METRIC_KERNEL_ATTENTION: &str = "Kernel: attention";
/// Label for normalization and elementwise kernels latency metric.
pub const METRIC_KERNEL_NORM_ELEMENTWISE: &str = "Kernel: norm_and_elementwise";
/// Label for Trap T1 clip guard fires metric.
pub const METRIC_T1_CLIP_FIRES: &str = "Trap T1 Clip Fires";

/// Unit string for tokens per second.
pub const UNIT_TOK_PER_SEC: &str = "tok/s";
/// Unit string for milliseconds.
pub const UNIT_MS: &str = "ms";
/// Unit string for Megabytes.
pub const UNIT_MB: &str = "MB";
/// Unit string for percentage.
pub const UNIT_PERCENT: &str = "%";
/// Unit string for Megabytes per token.
pub const UNIT_MB_PER_TOK: &str = "MB/tok";
/// Unit string for occurrence count.
pub const UNIT_FIRES: &str = "fires";

/// Column header for metric description.
pub const HEADER_METRIC: &str = "Metric";
/// Column header for Python/MLX baseline measurements.
pub const HEADER_PYTHON_MLX: &str = "Python/MLX Baseline";
/// Column header for Rust Flm measurements.
pub const HEADER_RUST_FLM: &str = "Rust (Flm)";
/// Column header for speedup factor or difference percentage.
pub const HEADER_SPEEDUP_DIFF: &str = "Speedup / Diff";
/// Column header for measurement unit.
pub const HEADER_UNIT: &str = "Unit";

/// Title string for comparative benchmark evaluation report.
pub const TITLE_COMPARISON: &str = "Flm vs Python/MLX Baseline Benchmark Comparison";
/// Clean status string for zero Trap T1 guard fires.
pub const STATUS_CLEAN: &str = "0 (clean)";
/// Markdown table header alignment delimiter.
pub const MD_DIVIDER: &str = "|---|---|---|---|---|";
/// ASCII double-line table separator.
pub const DIVIDER_DOUBLE: &str = "====================================================================================================";
/// ASCII single-line table separator.
pub const DIVIDER_SINGLE: &str = "--------------------------------+---------------------+--------------+-------------------------+--------";

/// Execution path discriminator for benchmark provenance (Golden Rule 7, TODO L9.9).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum ExecutionPath {
    /// Vulkan GPU compute execution path.
    #[default]
    Gpu,
    /// Host CPU scalar reference execution path.
    CpuReference,
    /// Portable `wgpu` / WebGPU compute execution path.
    WebGpu,
}

impl ExecutionPath {
    /// Return the static string identifier for this execution path.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gpu => "gpu",
            Self::CpuReference => "cpu-reference",
            Self::WebGpu => "wgpu",
        }
    }
}

impl std::fmt::Display for ExecutionPath {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Structured provenance metadata tracking host environment (TODO L9.9, L25.4).
///
/// Records machine architecture, CPU model, OS/kernel version, Vulkan driver and device,
/// commit SHA, execution path, binary path, active kernel providers, and timestamp.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Provenance {
    /// Git commit SHA of the execution binary.
    pub commit_sha: String,
    /// Host machine architecture / identifier.
    pub host_machine: String,
    /// CPU model name or description.
    pub cpu_model: String,
    /// Operating system and kernel version.
    pub os_kernel_version: String,
    /// Vulkan driver name / device name.
    pub vulkan_driver_name: String,
    /// Vulkan device ID (vendor:device pair).
    pub vulkan_device_id: String,
    /// Execution path (`gpu` or `cpu-reference`).
    pub execution_path: ExecutionPath,
    /// Path to the executing binary.
    pub binary_path: String,
    /// Command line invoked.
    pub command: String,
    /// Active kernel provider identifiers (empty for standard portable WGSL baseline).
    #[serde(default)]
    pub kernel_providers: Vec<String>,
    /// UTC timestamp (ISO-8601 / RFC 3339) of the benchmark run.
    pub timestamp: String,
}

impl Default for Provenance {
    fn default() -> Self {
        Self {
            commit_sha: String::new(),
            host_machine: String::new(),
            cpu_model: String::new(),
            os_kernel_version: String::new(),
            vulkan_driver_name: String::new(),
            vulkan_device_id: String::new(),
            execution_path: ExecutionPath::Gpu,
            binary_path: String::new(),
            command: String::new(),
            kernel_providers: Vec::new(),
            timestamp: String::new(),
        }
    }
}

impl Provenance {
    /// Return whether all required provenance fields are populated.
    #[must_use]
    pub const fn is_populated(&self) -> bool {
        !self.commit_sha.is_empty()
            && !self.host_machine.is_empty()
            && !self.cpu_model.is_empty()
            && !self.os_kernel_version.is_empty()
            && !self.vulkan_driver_name.is_empty()
            && !self.vulkan_device_id.is_empty()
            && !self.binary_path.is_empty()
            && !self.command.is_empty()
            && !self.timestamp.is_empty()
    }
}

const fn default_execution_class() -> flm_common::ExecutionClass {
    flm_common::ExecutionClass::StreamedMoe
}

const fn default_host_tier() -> flm_common::HostTier {
    flm_common::HostTier::T0
}

/// Reason recorded when a report predates the matmul-plan telemetry or the run produced no plan.
pub const MATMUL_PLAN_REASON_NOT_MEASURED: &str =
    "matmul plan telemetry was not measured on this run";
/// Reason recorded when the GPU prefill trace holds no `MatmulPlanSelected` event (CPU prefill path).
pub const MATMUL_PLAN_REASON_NO_PREFILL_TRACE: &str =
    "prefill recorded no GPU MatmulPlanSelected event (cpu-reference or lost-device path)";
/// Reason recorded when the decode loop recorded no `MatmulPlanSelected` event (CPU decode path).
pub const MATMUL_PLAN_REASON_NO_DECODE_TRACE: &str =
    "decode recorded no GPU MatmulPlanSelected event (cpu-reference path)";
/// Reason recorded when the session owns no primary `CommandStream` to read dispatch counts from.
pub const MATMUL_PLAN_REASON_NO_COMMAND_STREAM: &str =
    "session owns no primary CommandStream after prefill (cpu-reference path)";

/// Serialisable mirror of [`flm_ops::registry::MatmulPlan`] for benchmark telemetry (`L148.D.1`).
///
/// Variant order and names follow the engine enum one-to-one; `From` in both directions is total.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MatmulPlanKind {
    /// Single-token (`M == 1`) subgroup-collaborative `QMV` / `MMV`.
    Mmv,
    /// Small-batch (`M in 2..=8`) register-accumulated `MMQ`.
    SmallMMmq,
    /// Large-batch integer dot-product `MMQ` over `BlockQ8_1` activations.
    IntegerMmq,
    /// Large-batch `VK_KHR_cooperative_matrix` `16x16x16` MMA.
    CoopMat16,
    /// Large-batch `VK_NV_cooperative_matrix2` direct-dequant MMA (`L148.E.1`).
    CoopMat2Direct,
    /// Large-batch Apple Metal `simdgroup_matrix<float, 8, 8>` MMA.
    SimdgroupMatrix8,
    /// Fallback 2D workgroup-tiled WGSL GEMM.
    HandTiledWgsl,
}

impl From<flm_ops::registry::MatmulPlan> for MatmulPlanKind {
    fn from(plan: flm_ops::registry::MatmulPlan) -> Self {
        use flm_ops::registry::MatmulPlan as P;
        match plan {
            P::Mmv => Self::Mmv,
            P::SmallMMmq => Self::SmallMMmq,
            P::IntegerMmq => Self::IntegerMmq,
            P::CoopMat16 => Self::CoopMat16,
            P::CoopMat2Direct => Self::CoopMat2Direct,
            P::SimdgroupMatrix8 => Self::SimdgroupMatrix8,
            P::HandTiledWgsl => Self::HandTiledWgsl,
        }
    }
}

impl From<MatmulPlanKind> for flm_ops::registry::MatmulPlan {
    fn from(kind: MatmulPlanKind) -> Self {
        match kind {
            MatmulPlanKind::Mmv => Self::Mmv,
            MatmulPlanKind::SmallMMmq => Self::SmallMMmq,
            MatmulPlanKind::IntegerMmq => Self::IntegerMmq,
            MatmulPlanKind::CoopMat16 => Self::CoopMat16,
            MatmulPlanKind::CoopMat2Direct => Self::CoopMat2Direct,
            MatmulPlanKind::SimdgroupMatrix8 => Self::SimdgroupMatrix8,
            MatmulPlanKind::HandTiledWgsl => Self::HandTiledWgsl,
        }
    }
}

impl PartialEq<flm_ops::registry::MatmulPlan> for MatmulPlanKind {
    fn eq(&self, other: &flm_ops::registry::MatmulPlan) -> bool {
        flm_ops::registry::MatmulPlan::from(*self) == *other
    }
}

impl MatmulPlanKind {
    /// Stable identifier shared with [`flm_ops::registry::MatmulPlan::as_str`].
    #[must_use]
    pub fn as_str(self) -> &'static str {
        flm_ops::registry::MatmulPlan::from(self).as_str()
    }
}

impl std::fmt::Display for MatmulPlanKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Cooperative-matrix tier probed on the measuring device (`docs/design/llama_cpp_parity.md` §2.2, §2.6).
///
/// `VK_KHR_cooperative_matrix` (`DeviceCaps::supports_cooperative_matrix`) and
/// `VK_NV_cooperative_matrix2` (`DeviceCaps::supports_cooperative_matrix2`, `L148.E.1`) are probed;
/// the NV tier wins when both are advertised because the NV extension requires the KHR one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CoopmatTier {
    /// The device advertises no cooperative-matrix extension.
    Unsupported,
    /// `VK_KHR_cooperative_matrix` is advertised.
    Khr,
    /// `VK_NV_cooperative_matrix2` is advertised (direct-dequant tensor loads).
    Nv2,
}

impl CoopmatTier {
    /// Derive the tier from probed device capabilities.
    #[must_use]
    pub const fn from_caps(caps: &gpu_compute::DeviceCaps) -> Self {
        if caps.supports_cooperative_matrix2 {
            Self::Nv2
        } else if caps.supports_cooperative_matrix {
            Self::Khr
        } else {
            Self::Unsupported
        }
    }

    /// Static identifier for terminal output.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unsupported => "unsupported",
            Self::Khr => "khr",
            Self::Nv2 => "nv2",
        }
    }
}

impl std::fmt::Display for CoopmatTier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One `MatmulPlanSelected` event the engine recorded during the measured run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeasuredMatmulPlan {
    /// Plan the engine selected.
    pub plan: MatmulPlanKind,
    /// Activation batch row count `M` the plan was resolved for.
    pub m_tokens: usize,
}

impl std::fmt::Display for MeasuredMatmulPlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.plan.as_str())?;
        f.write_str(" (M=")?;
        std::fmt::Display::fmt(&self.m_tokens, f)?;
        f.write_str(")")
    }
}

/// Matmul plan telemetry for one `flm bench` run (`docs/design/llama_cpp_parity.md` §2.2, §8.5, `L148.D.1`).
///
/// Every field is sourced from the measured run: `prefill` from the last
/// `GpuPrefillTraceEvent::MatmulPlanSelected` of the timed prefill, `decode` from the last
/// `GpuMatmulTraceEvent::MatmulPlanSelected` of the timed decode loop, `coopmat_tier` from the
/// probed `DeviceCaps`, and `q8_1_quantize_dispatches` from `CommandStream::dispatch_count_for`
/// on the primary stream after the last prefill chunk. Unmeasured values are
/// [`super::mpr::Measured::Unavailable`] with a reason, never a default plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MatmulPlanTelemetry {
    /// Plan selected for the last prefill chunk.
    pub prefill: super::mpr::Measured<MeasuredMatmulPlan>,
    /// Plan selected for the last decode projection dispatch.
    pub decode: super::mpr::Measured<MeasuredMatmulPlan>,
    /// Cooperative-matrix tier of the measuring device.
    pub coopmat_tier: super::mpr::Measured<CoopmatTier>,
    /// `quantize_q8_1` dispatches recorded in the last prefill command buffer.
    pub q8_1_quantize_dispatches: super::mpr::Measured<u64>,
}

impl Default for MatmulPlanTelemetry {
    fn default() -> Self {
        fn unavailable<T>() -> super::mpr::Measured<T> {
            super::mpr::Measured::Unavailable {
                reason: MATMUL_PLAN_REASON_NOT_MEASURED.to_owned(),
            }
        }
        Self {
            prefill: unavailable(),
            decode: unavailable(),
            coopmat_tier: unavailable(),
            q8_1_quantize_dispatches: unavailable(),
        }
    }
}

/// Benchmark performance metrics report per `docs/design/conformance_and_benchmarks.md` §9.8 and TODO L9.9.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkReport {
    /// Structured provenance metadata (TODO L9.9).
    #[serde(default)]
    pub provenance: Provenance,
    /// Normative Measurement Provenance Record (`docs/design/conformance_and_benchmarks.md` §9.11, `L79.C.2`).
    #[serde(default)]
    pub mpr: super::mpr::MeasurementProvenanceRecord,
    /// Resolved `DESIGN.md` §1.6 operating point (`docs/design/conformance_and_benchmarks.md` §9.12.1, `L79.C.3`).
    #[serde(default)]
    pub operating_point: super::mpr::OperatingPoint,
    /// Measured per-token expert cache hit rate distribution (`[p10, p50, p90]`, `§9.13.3`, `L79.C.2`).
    #[serde(default)]
    pub measured_h: super::mpr::MeasuredHitRateDistribution,
    /// Cross-validated I/O counter identity (`§9.13.4`, `L79.C.2`).
    #[serde(default)]
    pub io_identity: Option<super::mpr::IoIdentityValidation>,
    /// Derived execution class (`S`, `R`, or `D`) (`L41.4`).
    #[serde(default = "default_execution_class")]
    pub execution_class: flm_common::ExecutionClass,
    /// Host memory tier (`T0`, `T1`, `T2`, or `T3`) (`L41.4`).
    #[serde(default = "default_host_tier")]
    pub host_tier: flm_common::HostTier,
    /// Assigned expert slot pool capacity (`L41.4`).
    #[serde(default)]
    pub slot_pool_size: usize,
    /// Lookahead prefetch depth (`L41.4`).
    #[serde(default)]
    pub prefetch_depth: usize,
    /// Total KV / latent cache budget in bytes (`L41.4`).
    #[serde(default)]
    pub kv_budget_bytes: u64,
    /// Prefill throughput in tokens/second.
    pub prefill_tok_per_sec: f64,
    /// Decode throughput in tokens/second over the measured (post-warmup, unprofiled) tokens.
    pub decode_tok_per_sec: f64,
    /// Prefill total duration in milliseconds.
    pub prefill_latency_ms: f64,
    /// Decode duration in milliseconds over the measured (post-warmup, unprofiled) tokens.
    pub decode_latency_ms: f64,
    /// Peak host resident set size in bytes.
    ///
    /// On unified-memory GPUs this excludes GPU buffers; see
    /// [`DecodeInsights::memory`] (`phys_footprint` on Apple) for the full process footprint.
    pub peak_host_rss_bytes: u64,
    /// Peak GPU buffer allocation in bytes.
    pub peak_gpu_allocated_bytes: u64,
    /// Measured expert cache hits during decode (`L39.1`).
    #[serde(default)]
    pub cache_hits: u64,
    /// Measured expert cache misses during decode (`L39.1`).
    #[serde(default)]
    pub cache_misses: u64,
    /// Measured LRU slot evictions during decode (`L39.1`).
    #[serde(default)]
    pub cache_evictions: u64,
    /// Measured total bytes streamed into the slot pool during decode (`L39.1`).
    #[serde(default)]
    pub bytes_streamed: u64,
    /// Measured streamed bytes per generated token (`L39.1`).
    #[serde(default)]
    pub bytes_per_token: f64,
    /// Hit rate of the expert LRU cache (`L39.1`).
    pub expert_cache_hit_rate: f64,
    /// Cold-miss repair rate `prefetch_hits / (prefetch_hits + sync_repairs)` across prerouter-owned
    /// consumer layers (excluding headless layers when prerouter heads are active, `L39.1`, `L188.B`).
    pub prerouter_hit_rate: f64,
    /// True set-overlap accuracy `|pred ∩ actual| / top_k` on prerouter-owned consumer layers (`L188.B`).
    #[serde(default)]
    pub prerouter_overlap_accuracy: f64,
    /// Disk traffic per generated token in Megabytes.
    pub mb_read_per_token: f64,
    /// Mean GPU milliseconds **per profiled token** for each legacy breakdown key (GPU timestamp
    /// queries). Includes derived aliases (`qmv_4bit`, `gather_qmv_4bit`, `norm_and_elementwise`)
    /// that overlap other keys; use [`DecodeInsights::per_kernel_ms_per_token`] for a partition.
    pub per_kernel_ms: BTreeMap<String, f64>,
    /// **Total** host wall-clock milliseconds per decode stage over the measured tokens
    /// (`record_layer`, `await_routing_readback`, `resolve_residency`, `record_moe_finish`,
    /// `await_token_readback`). Per-token means are in [`DecodeInsights::per_stage_ms_per_token`].
    #[serde(default)]
    pub per_stage_ms: BTreeMap<String, f64>,
    /// Number of times the Trap T1 NaN/clamp guard fired.
    pub t1_clip_guard_fires: usize,
    /// Per-layer expert co-activation matrix summary (`L39.2`).
    #[serde(default)]
    pub coactivation: Option<CoActivationSummary>,
    /// Energy measurement collected over the benchmark task.
    #[serde(default)]
    pub energy: crate::cmd::bench::energy::EnergyMeasurement,
    /// Matmul plan the engine selected for prefill and decode (`L148.D.1`).
    #[serde(default)]
    pub matmul_plan: MatmulPlanTelemetry,
    /// Latency distribution, bottleneck attribution, memory and noise assessment of the decode.
    #[serde(default)]
    pub decode_insights: Option<DecodeInsights>,
    /// Model load timing qualified by page-cache state and storage traffic.
    #[serde(default)]
    pub load_insights: Option<LoadInsights>,
}

/// Wall time and storage traffic of one load phase.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct LoadPhase {
    /// Wall-clock milliseconds.
    pub ms: f64,
    /// Bytes read from storage (page-cache misses) during the phase.
    pub storage_read_bytes: Option<u64>,
    /// Major page faults during the phase.
    pub major_faults: Option<u64>,
}

/// Model load measurement that is comparable across runs.
///
/// Load time is dominated by whether the weights are already in the OS page cache (the same
/// model loaded in 1.1 s warm and 39 s cold). Every load is therefore reported together with
/// the page-cache residency of the model files measured *before* loading and the storage bytes
/// actually read; only loads with the same [`Self::page_cache_state`] are comparable.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoadInsights {
    /// Total size of the model weight files.
    pub model_file_bytes: u64,
    /// Bytes of the model files resident in the page cache before loading.
    pub page_cache_resident_bytes_before: Option<u64>,
    /// Cold / partial / warm classification of [`Self::page_cache_resident_bytes_before`].
    pub page_cache_state: flm_common::PageCacheState,
    /// Whether `--drop-page-cache` was requested.
    pub page_cache_eviction_requested: bool,
    /// Whether the OS honoured the eviction (`false` where unprivileged eviction does not exist).
    pub page_cache_evicted: Option<bool>,
    /// Engine construction: weight file mapping, parsing and non-expert uploads.
    pub engine_load: LoadPhase,
    /// GPU state initialisation: expert uploads / slot pool, pipelines, buffers.
    pub gpu_init: LoadPhase,
    /// `engine_load + gpu_init` wall time.
    pub total_ms: f64,
    /// Storage read throughput over the whole load (MiB/s), when storage bytes are known.
    pub storage_read_mib_per_s: Option<f64>,
}

/// Decode measurement insights: what the numbers mean and whether they can be trusted.
///
/// Phases run in order: `warmup_tokens` untimed, `measured_tokens` timed (headline numbers and
/// [`Self::token_latency`]), then `profiled_tokens` with GPU timestamp queries (kernel breakdown,
/// [`Self::gpu_ms_per_token`] and [`Self::attribution`]).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecodeInsights {
    /// Untimed warmup decode tokens.
    pub warmup_tokens: usize,
    /// Timed decode tokens.
    pub measured_tokens: usize,
    /// GPU-timestamp-profiled decode tokens.
    pub profiled_tokens: usize,
    /// Per-token latency distribution over the measured tokens.
    pub token_latency: Option<flm_common::bench_stats::LatencyStats>,
    /// Per-token latency distribution over the profiled tokens.
    pub profiled_token_latency: Option<flm_common::bench_stats::LatencyStats>,
    /// Profiled / measured median latency: how much timestamp queries slow a token down.
    pub profiling_overhead_ratio: Option<f64>,
    /// Per-token GPU execution time over the profiled tokens.
    pub gpu_ms_per_token: Option<flm_common::bench_stats::LatencyStats>,
    /// Mean GPU milliseconds per profiled token for each **measured, disjoint** kernel span
    /// (`flm_model::model::profile::DISJOINT_MEASURED_KERNEL_KEYS`); together they sum to
    /// [`Self::gpu_ms_per_token`]'s mean. Spans that never ran are omitted.
    pub per_kernel_ms_per_token: BTreeMap<String, f64>,
    /// Mean host milliseconds per measured token for each decode stage.
    pub per_stage_ms_per_token: BTreeMap<String, f64>,
    /// Split of per-token wall time into GPU, recording and waiting, and the bottleneck.
    pub attribution: flm_common::bench_stats::DecodeAttribution,
    /// Page faults, context switches and CPU time accumulated over the measured window.
    pub window_counters: Option<flm_common::ProcessResourceCounters>,
    /// Process memory at the end of the run (`RSS`, anon/file split, Apple `phys_footprint`).
    pub memory: flm_common::ProcessMemorySnapshot,
    /// Host swap usage at the end of the run.
    pub swap: Option<flm_common::HostSwapBytes>,
    /// Host 1-minute load average at the end of the run.
    pub loadavg_1m: Option<f64>,
    /// Honest cold (init + warm-up) vs warm (timed prefill + decode) pipeline compile counts (`L192.C`).
    #[serde(default)]
    pub pipeline_compiles: PipelineCompileTelemetry,
    /// Whether the measurement is clean, with reasons when it is not.
    pub noise: flm_common::bench_stats::MeasurementNoise,
}

/// Cold (load + untimed warm-up) versus warm (timed prefill + measured decode) GPU shader
/// pipeline compile counts sampled from [`gpu_compute::ComputeDevice::compile_count`] (`L192.C`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PipelineCompileTelemetry {
    /// Pipelines compiled during engine initialization and untimed prefill warm-up.
    pub cold_pipeline_compiles: u64,
    /// Total pipelines compiled across timed prefill and measured decode (`prefill + decode`).
    pub warm_pipeline_compiles: u64,
    /// Pipelines compiled strictly during timed prefill.
    pub warm_prefill_compiles: u64,
    /// Pipelines compiled strictly during measured decode (excluding decode warm-up tokens).
    pub warm_decode_compiles: u64,
    /// Prompt tokens executed in the untimed prefill pipeline warm-up pass before timed prefill.
    pub prefill_warmup_tokens: usize,
}

/// A single row comparing a performance or resource metric between Flm and baseline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComparisonRow {
    /// Name or description of the metric.
    pub metric: String,
    /// Baseline (Python/MLX) value.
    pub baseline: f64,
    /// Flm (Rust) measured value.
    pub current: f64,
    /// Formatted speedup or delta string (e.g. "+15.2%", "1.18x (-15.3%)", "0 (clean)").
    pub diff: String,
    /// Unit of measurement.
    pub unit: String,
}

/// Comparative benchmark table comparing Rust (Flm) against the Python/MLX reference baseline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BaselineComparisonTable {
    /// Structured comparison rows.
    pub rows: Vec<ComparisonRow>,
}

impl BaselineComparisonTable {
    /// Format the comparison table as a GitHub-flavored Markdown table.
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let mut lines = Vec::with_capacity(self.rows.len() + 3);
        lines.push(format!("# {TITLE_COMPARISON}\n"));
        lines.push(format!(
            "| {HEADER_METRIC} | {HEADER_PYTHON_MLX} | {HEADER_RUST_FLM} | {HEADER_SPEEDUP_DIFF} | {HEADER_UNIT} |"
        ));
        lines.push(MD_DIVIDER.to_owned());
        for row in &self.rows {
            let (b_str, c_str) = if row.metric == METRIC_T1_CLIP_FIRES {
                (
                    format!("{:.0}", row.baseline),
                    format!("{:.0}", row.current),
                )
            } else {
                (
                    format!("{:.2}", row.baseline),
                    format!("{:.2}", row.current),
                )
            };
            lines.push(format!(
                "| {} | {} | {} | {} | {} |",
                row.metric, b_str, c_str, row.diff, row.unit
            ));
        }
        let mut out = lines.join("\n");
        out.push('\n');
        out
    }

    /// Format the comparison table as an aligned ASCII terminal table.
    #[must_use]
    pub fn to_terminal(&self) -> String {
        let mut lines = Vec::with_capacity(self.rows.len() + 6);
        lines.push(DIVIDER_DOUBLE.to_owned());
        lines.push(TITLE_COMPARISON.to_owned());
        lines.push(DIVIDER_DOUBLE.to_owned());
        lines.push(format!(
            "{HEADER_METRIC:<31} | {HEADER_PYTHON_MLX:>19} | {HEADER_RUST_FLM:>12} | {HEADER_SPEEDUP_DIFF:<23} | {HEADER_UNIT}"
        ));
        lines.push(DIVIDER_SINGLE.to_owned());
        for row in &self.rows {
            let (b_str, c_str) = if row.metric == METRIC_T1_CLIP_FIRES {
                (
                    format!("{:.0}", row.baseline),
                    format!("{:.0}", row.current),
                )
            } else {
                (
                    format!("{:.2}", row.baseline),
                    format!("{:.2}", row.current),
                )
            };
            lines.push(format!(
                "{:<31} | {:>19} | {:>12} | {:<23} | {}",
                row.metric, b_str, c_str, row.diff, row.unit
            ));
        }
        lines.push(DIVIDER_DOUBLE.to_owned());
        lines.join("\n")
    }
}

/// Options for configuring a benchmark execution run.
#[derive(Debug, Clone)]
pub struct BenchOptions<'a> {
    /// Path to model directory.
    pub model_dir: &'a Path,
    /// Explicit architecture identifier override.
    pub arch: Option<&'a str>,
    /// Number of timed decode tokens.
    pub tokens: usize,
    /// Untimed decode tokens run before the timed window.
    pub warmup_tokens: usize,
    /// Decode tokens run after the timed window with GPU timestamp queries (`0` disables).
    pub profile_tokens: usize,
    /// Evict the model files from the OS page cache before loading (cold-load measurement).
    pub drop_page_cache: bool,
    /// Custom benchmark prompt text.
    pub prompt: Option<&'a str>,
    /// Output benchmark results strictly as JSON.
    pub json_output: bool,
    /// Optional path to baseline JSON file for comparison.
    pub baseline_path: Option<&'a Path>,
    /// Optional path to write Markdown comparison table.
    pub output_markdown: Option<&'a Path>,
    /// Optional path to generate and write a baseline JSON report from this benchmark run.
    pub generate_baseline: Option<&'a Path>,
    /// Optional path to emit the community benchmark JSON schema (`-` prints to stdout, `PR #151`).
    pub community_json: Option<&'a Path>,
    /// Execution backend to use for compute.
    pub backend: BackendKind,
    /// Disable speculative lookahead prerouter.
    pub no_prerouter: bool,
    /// Optional expert LRU slot capacity override.
    pub slots: Option<usize>,
    /// Evict / reset slot cache between tokens to measure cold-cache stall latency.
    pub cold_cache: bool,
    /// Stream mode override (`Verify`, `Replace`, `Resident`).
    pub stream_mode: Option<flm_stream::StreamMode>,
    /// Skip eager whole-layer expert preload and load experts on demand (`--prefill-ondemand`, `PR #111/#112`).
    pub prefill_ondemand: bool,
}

/// Baseline comparison error detail.
#[derive(Debug, Clone, PartialEq)]
pub struct BaselineRegression {
    /// Metric identifier name.
    pub metric: &'static str,
    /// Baseline value recorded in the committed baseline report.
    pub baseline: f64,
    /// Minimum acceptable threshold according to tolerance band.
    pub threshold: f64,
    /// Measured value in current benchmark run.
    pub measured: f64,
}

/// Intermediate metrics measured during benchmark inference cycles.
pub(crate) struct BenchCycleMetrics {
    pub(crate) prefill_tok_per_sec: f64,
    pub(crate) decode_tok_per_sec: f64,
    pub(crate) prefill_ms: f64,
    pub(crate) decode_ms: f64,
    pub(crate) cache_hits: u64,
    pub(crate) cache_misses: u64,
    pub(crate) cache_evictions: u64,
    pub(crate) bytes_streamed: u64,
    pub(crate) bytes_per_token: f64,
    pub(crate) expert_cache_hit_rate: f64,
    pub(crate) prerouter_hit_rate: f64,
    pub(crate) prerouter_overlap_accuracy: f64,
    pub(crate) mb_read_per_token: f64,
    pub(crate) per_kernel_ms: BTreeMap<String, f64>,
    pub(crate) per_stage_ms: BTreeMap<String, f64>,
    pub(crate) coactivation_trace: Option<CoActivationTrace>,
    pub(crate) resolved_slot_pool_size: usize,
    pub(crate) measured_h: super::mpr::MeasuredHitRateDistribution,
    pub(crate) io_identity: Option<super::mpr::IoIdentityValidation>,
    /// Greedy token ids fed into each timed decode step (first entry is the prefill argmax).
    pub(crate) generated_tokens: Vec<u32>,
    /// Matmul plan telemetry measured on this cycle (`L148.D.1`).
    pub(crate) matmul_plan: MatmulPlanTelemetry,
    /// Latency, attribution, memory and noise insights for this cycle.
    pub(crate) decode_insights: DecodeInsights,
    /// GPU state initialisation measured in this cycle.
    pub(crate) gpu_init: LoadPhase,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct AggregatedResidencyStats {
    pub(crate) resolved_slot_pool_size: usize,
    pub(crate) hits: u64,
    pub(crate) misses: u64,
    pub(crate) evictions: u64,
    pub(crate) bytes_streamed: u64,
    pub(crate) resident_or_dense: bool,
    pub(crate) expert_cache_hit_rate: f64,
    pub(crate) prerouter_hit_rate: f64,
    pub(crate) prerouter_overlap_accuracy: f64,
}
