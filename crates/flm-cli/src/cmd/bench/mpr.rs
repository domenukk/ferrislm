//! Measurement Provenance Record (MPR), `measured_h` distribution, and OS I/O cross-validation (`docs/design/conformance_and_benchmarks.md` §9.11, §9.13.2–§9.13.5, `L79.C.2`, `L79.C.3`).

use std::{collections::BTreeMap, path::Path};

pub use flm_common::plan::{Dispersion, MeasuredHitRateDistribution, OperatingPoint};
use flm_common::{Error, ExecutionClass, Result};
use serde::{Deserialize, Serialize};

use super::protocol::{PROMPT_EDGE0_8B, build_long_context_prompt};

/// Schema version of the Measurement Provenance Record (`§9.11.2`).
pub const MPR_SCHEMA_VERSION: u32 = 1;
/// Minimum retained sample count `n` required for any published dispersion (`§9.11.5`).
pub const MIN_PUBLISHED_DISPERSION_SAMPLES: u32 = 5;
/// Minimum retained sample count `n` required for comparative "A is faster than B" claims (`§9.11.5`).
pub const MIN_COMPARATIVE_CLAIM_SAMPLES: u32 = 20;
/// Number of decode tokens in canonical workload W1 cold start (`§9.13.2`).
pub const W1_COLD_START_TOKENS: usize = 32;
/// Untimed warmup tokens before canonical workload W2 steady state (`§9.13.2`).
pub const W2_WARMUP_TOKENS: usize = 32;
/// Timed decode tokens in canonical workload W2 steady state (`§9.13.2`).
pub const W2_STEADY_STATE_TOKENS: usize = 200;
/// Timed decode tokens in canonical workload W3 long context (`§9.13.2`).
pub const W3_LONG_CONTEXT_TOKENS: usize = 200;
/// Number of turns in canonical workload W4 multi-turn (`§9.13.2`).
pub const W4_MULTI_TURN_COUNT: usize = 8;
/// Timed decode tokens per turn in canonical workload W4 (`§9.13.2`).
pub const W4_TOKENS_PER_TURN: usize = 200;
/// Block size in bytes for POSIX `ru_inblock` accounting (`512` B).
pub const RUSAGE_BLOCK_BYTES: u64 = 512;
/// Warmup threshold fraction of final cumulative `h` (`0.90` per `§9.13.3`).
pub const WARMUP_H_THRESHOLD_FRACTION: f64 = 0.90;

/// A value that may legitimately be unobtainable on the measuring host (`§9.11.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Measured<T> {
    /// A value actually observed on this host by this run.
    Value(T),
    /// The sensor or counter does not exist here; `reason` states why.
    Unavailable {
        /// Explanation of why the sensor or counter is unavailable.
        reason: String,
    },
    /// The value requires hardware this host does not have.
    PendingHardware {
        /// Target hardware class required for this measurement.
        target: HardwareTarget,
    },
}

/// Prefix printed before the reason of a [`Measured::Unavailable`] value.
const MEASURED_UNAVAILABLE_PREFIX: &str = "unavailable (";
/// Prefix printed before the target of a [`Measured::PendingHardware`] value.
const MEASURED_PENDING_PREFIX: &str = "pending hardware: ";

impl<T: std::fmt::Display> std::fmt::Display for Measured<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Value(value) => value.fmt(f),
            Self::Unavailable { reason } => {
                f.write_str(MEASURED_UNAVAILABLE_PREFIX)?;
                f.write_str(reason)?;
                f.write_str(")")
            }
            Self::PendingHardware { target } => {
                f.write_str(MEASURED_PENDING_PREFIX)?;
                f.write_str(target.as_str())
            }
        }
    }
}

/// Hardware this repository targets but cannot measure on the CI/dev host (`§9.11.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum HardwareTarget {
    /// Any discrete `PCIe` GPU (NVIDIA / AMD / Intel Arc).
    PhysicalGpu,
    /// Apple Silicon running MoltenVK, and the MLX reference alongside it.
    AppleSilicon,
    /// An Android handset or emulator with a real Adreno/Mali driver.
    AndroidHandset,
}

impl HardwareTarget {
    /// Static identifier matching the serde `kebab-case` representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PhysicalGpu => "physical-gpu",
            Self::AppleSilicon => "apple-silicon",
            Self::AndroidHandset => "android-handset",
        }
    }
}

/// Host CPU, memory and operating system (`§9.11.2`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct HostIdentity {
    /// `model name` from `/proc/cpuinfo`, or the platform equivalent.
    pub cpu_model: String,
    /// Logical CPU count as seen by the process.
    pub cpu_logical_cores: u32,
    /// Total physical memory in bytes.
    pub mem_total_bytes: u64,
    /// `<os> <kernel-release>`, e.g. `linux 6.12.0-generic-amd64`.
    pub os_kernel: String,
    /// Target triple the binary was built for.
    pub target_triple: String,
    /// Hostname, or the architecture string when no hostname is resolvable.
    pub host_machine: String,
}

/// Compute device identity, including which ICD was loaded (`§9.11.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceIdentity {
    /// `VkPhysicalDeviceProperties::deviceName`.
    pub device_name: String,
    /// `DeviceInfo::kind` — `Discrete`, `Integrated`, `Virtual` or `Cpu`.
    pub device_kind: String,
    /// `VkPhysicalDeviceProperties::driverVersion`, raw.
    pub driver_version_raw: u32,
    /// `driver_version_raw` decoded as `major.minor.patch`.
    pub driver_version: String,
    /// `0x{vendor:04x}:0x{device:04x}`.
    pub device_id: String,
    /// Value of `VK_DRIVER_FILES`, or of `VK_ICD_FILENAMES` when only the legacy variable is set.
    pub icd_files: Measured<String>,
    /// Which environment variable supplied `icd_files`.
    pub icd_source: Option<String>,
    /// Instance API version the context requested.
    pub vulkan_api_version: String,
    /// Subgroup width reported by the device.
    pub subgroup_size: u32,
    /// Kernel providers active in this run; empty means the portable WGSL path.
    pub kernel_providers: Vec<String>,
}

impl Default for DeviceIdentity {
    fn default() -> Self {
        Self {
            device_name: String::new(),
            device_kind: String::new(),
            driver_version_raw: 0,
            driver_version: String::new(),
            device_id: String::new(),
            icd_files: Measured::Unavailable {
                reason: "uninitialized".to_owned(),
            },
            icd_source: None,
            vulkan_api_version: String::new(),
            subgroup_size: 0,
            kernel_providers: Vec::new(),
        }
    }
}

/// Source revision and compiler settings (`§9.11.2`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct BuildIdentity {
    /// `VERGEN_GIT_SHA` captured at compile time.
    pub commit_sha: String,
    /// True when the working tree had uncommitted changes at build/run time.
    pub dirty: bool,
    /// `release` or `dev`.
    pub profile: String,
    /// Full `rustc --version` string.
    pub rustc_version: String,
    /// Cargo features enabled for the binary under measurement.
    pub features: Vec<String>,
}

/// The literal command that produced the number (`§9.11.2`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Invocation {
    /// `std::env::args` joined with a single space, verbatim.
    pub command: String,
    /// Absolute path of the running executable.
    pub binary_path: String,
    /// Environment variables that change numerics or device selection, captured verbatim.
    pub relevant_env: BTreeMap<String, String>,
    /// Model directory the run was pointed at.
    pub model_dir: String,
    /// SHA-256 of the model's `config.json`, so a geometry change invalidates the record.
    pub model_config_digest: String,
}

/// The statistic a headline number reports (`§9.11.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Statistic {
    /// Median of the retained samples. The default for latency and throughput.
    #[default]
    Median,
    /// Arithmetic mean. Permitted only for additive totals (bytes read, joules).
    Mean,
    /// Maximum. The only honest statistic for a peak (RSS, device bytes).
    Peak,
}

/// Sampling plan and the dispersion contract (`§9.11.2`, `§9.11.5`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SamplingPlan {
    /// Untimed warmup iterations discarded before measurement.
    pub warmup_count: u32,
    /// Timed samples retained. Must be >= 5 for any published dispersion.
    pub sample_count: u32,
    /// What one sample is: `decode-token`, `prefill-call`, `full-round`.
    pub sample_unit: String,
    /// Which statistic the headline number reports.
    pub headline_statistic: Statistic,
}

fn default_thermal_unavailable() -> Measured<String> {
    Measured::Unavailable {
        reason: "thermal sensor not sampled".to_owned(),
    }
}

/// The mandatory header for every published number (`docs/design/conformance_and_benchmarks.md` §9.11.2, `L79.C.2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeasurementProvenanceRecord {
    /// Always `MPR_SCHEMA_VERSION`.
    pub schema_version: u32,
    /// Stable identifier for this record, referenced from result tables as `MPR: <id>`.
    pub id: String,
    /// RFC 3339 UTC timestamp of the run.
    pub timestamp: String,
    /// Host CPU, memory and OS.
    pub host: HostIdentity,
    /// Compute device and the ICD that produced it.
    pub device: DeviceIdentity,
    /// Source revision and compiler settings.
    pub build: BuildIdentity,
    /// The literal command that produced the number.
    pub invocation: Invocation,
    /// `DESIGN.md` §1.6 operating point (`§9.12`).
    pub operating_point: OperatingPoint,
    /// Sampling plan and dispersion contract (`§9.11.5`).
    pub sampling: SamplingPlan,
    /// Host thermal state observed before the measurement window (`L79.C.2`).
    #[serde(default = "default_thermal_unavailable")]
    pub thermal_pre: Measured<String>,
    /// Host thermal state observed after the measurement window (`L79.C.2`).
    #[serde(default = "default_thermal_unavailable")]
    pub thermal_post: Measured<String>,
}

impl Default for MeasurementProvenanceRecord {
    fn default() -> Self {
        Self {
            schema_version: MPR_SCHEMA_VERSION,
            id: String::new(),
            timestamp: String::new(),
            host: HostIdentity::default(),
            device: DeviceIdentity::default(),
            build: BuildIdentity::default(),
            invocation: Invocation::default(),
            operating_point: OperatingPoint::default(),
            sampling: SamplingPlan::default(),
            thermal_pre: default_thermal_unavailable(),
            thermal_post: default_thermal_unavailable(),
        }
    }
}

impl MeasurementProvenanceRecord {
    /// Dotted paths of every required field that is empty, absent or a placeholder (`§9.11.2`).
    #[must_use]
    pub fn missing_fields(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self.schema_version != MPR_SCHEMA_VERSION {
            out.push("schema_version");
        }
        if self.id.trim().is_empty() {
            out.push("id");
        }
        if self.timestamp.trim().is_empty() {
            out.push("timestamp");
        }
        if self.host.cpu_model.trim().is_empty() {
            out.push("host.cpu_model");
        }
        if self.host.cpu_logical_cores == 0 {
            out.push("host.cpu_logical_cores");
        }
        if self.host.mem_total_bytes == 0 {
            out.push("host.mem_total_bytes");
        }
        if self.host.os_kernel.trim().is_empty() {
            out.push("host.os_kernel");
        }
        if self.host.target_triple.trim().is_empty() {
            out.push("host.target_triple");
        }
        if self.host.host_machine.trim().is_empty() {
            out.push("host.host_machine");
        }
        if self.device.device_name.trim().is_empty() {
            out.push("device.device_name");
        }
        if self.device.device_kind.trim().is_empty() {
            out.push("device.device_kind");
        }
        if self.device.driver_version.trim().is_empty() {
            out.push("device.driver_version");
        }
        if self.device.device_id.trim().is_empty() || self.device.device_id == "(unreported)" {
            out.push("device.device_id");
        }
        if self.device.vulkan_api_version.trim().is_empty() {
            out.push("device.vulkan_api_version");
        }
        if self.device.subgroup_size == 0 {
            out.push("device.subgroup_size");
        }
        if self.build.commit_sha.trim().is_empty() {
            out.push("build.commit_sha");
        }
        if self.build.profile.trim().is_empty() {
            out.push("build.profile");
        }
        if self.build.rustc_version.trim().is_empty() {
            out.push("build.rustc_version");
        }
        if self.invocation.command.trim().is_empty() {
            out.push("invocation.command");
        }
        if self.invocation.binary_path.trim().is_empty() {
            out.push("invocation.binary_path");
        }
        if self.invocation.model_dir.trim().is_empty() {
            out.push("invocation.model_dir");
        }
        let digest = self.invocation.model_config_digest.trim();
        if digest.is_empty() || digest.starts_with('<') {
            out.push("invocation.model_config_digest");
        }
        if !self.operating_point.is_populated() {
            if self.operating_point.tier_basis_bytes == 0 {
                out.push("operating_point.tier_basis_bytes");
            }
            if self.operating_point.kv_budget_tokens == 0 {
                out.push("operating_point.kv_budget_tokens");
            }
            if !matches!(self.operating_point.execution_class, ExecutionClass::Dense)
                && self.operating_point.slot_pool_size == 0
            {
                out.push("operating_point.slot_pool_size");
            }
        }
        if self.sampling.sample_count == 0 {
            out.push("sampling.sample_count");
        }
        if self.sampling.sample_unit.trim().is_empty() {
            out.push("sampling.sample_unit");
        }
        out
    }

    /// True when `missing_fields` is empty (`§9.11.2`).
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.missing_fields().is_empty()
    }

    /// Validate the §9.11.4 publishing gate and §9.11.5 dispersion contract (`n >= 5`, `dispersion.n == sampling.sample_count`, hardware consistency).
    ///
    /// # Errors
    /// Returns [`Error::Config`] naming the exact violated clause when the number may not be published.
    pub fn validate_publishable(
        &self,
        dispersion: &Dispersion,
        claimed_hardware: Option<HardwareTarget>,
    ) -> Result<()> {
        let missing = self.missing_fields();
        if !missing.is_empty() {
            return Err(Error::Config(format!(
                "MPR '{}' is incomplete; missing fields: {}",
                self.id,
                missing.join(", ")
            )));
        }
        if self.sampling.sample_count < MIN_PUBLISHED_DISPERSION_SAMPLES {
            return Err(Error::Config(format!(
                "[Single-sample, not publishable — MPR: {}]: sample_count {} < minimum {}",
                self.id, self.sampling.sample_count, MIN_PUBLISHED_DISPERSION_SAMPLES
            )));
        }
        if dispersion.n != self.sampling.sample_count {
            return Err(Error::Config(format!(
                "publishing gate violation for MPR '{}': number.dispersion.n ({}) != mpr.sampling.sample_count ({})",
                self.id, dispersion.n, self.sampling.sample_count
            )));
        }
        if let Some(target) = claimed_hardware {
            let is_software = self.device.device_kind.eq_ignore_ascii_case("cpu")
                || self
                    .device
                    .device_name
                    .to_ascii_lowercase()
                    .contains("llvmpipe")
                || self
                    .device
                    .device_name
                    .to_ascii_lowercase()
                    .contains("lavapipe");
            if is_software {
                return Err(Error::Config(format!(
                    "hardware claim {:?} contradicts software device '{}' ({})",
                    target, self.device.device_name, self.device.device_kind
                )));
            }
        }
        Ok(())
    }

    /// Validate the §9.11.5 comparative claim gate (`n >= 20` on both runs and matching operating point).
    ///
    /// # Errors
    /// Returns [`Error::Config`] if either run fails `validate_publishable`, has `n < 20`, or differs in operating point.
    pub fn validate_comparative_claim(
        &self,
        disp_a: &Dispersion,
        other: &Self,
        disp_b: &Dispersion,
    ) -> Result<()> {
        self.validate_publishable(disp_a, None)?;
        other.validate_publishable(disp_b, None)?;
        if self.sampling.sample_count < MIN_COMPARATIVE_CLAIM_SAMPLES
            || other.sampling.sample_count < MIN_COMPARATIVE_CLAIM_SAMPLES
        {
            return Err(Error::Config(format!(
                "comparative claim requires n >= {MIN_COMPARATIVE_CLAIM_SAMPLES}; got n_a={}, n_b={}",
                self.sampling.sample_count, other.sampling.sample_count
            )));
        }
        if self.operating_point.execution_class != other.operating_point.execution_class
            || self.operating_point.host_tier != other.operating_point.host_tier
            || self.operating_point.slot_pool_size != other.operating_point.slot_pool_size
        {
            return Err(Error::Config(format!(
                "cannot compare across operating points: ({:?}, {:?}, slots={}) vs ({:?}, {:?}, slots={})",
                self.operating_point.execution_class,
                self.operating_point.host_tier,
                self.operating_point.slot_pool_size,
                other.operating_point.execution_class,
                other.operating_point.host_tier,
                other.operating_point.slot_pool_size
            )));
        }
        Ok(())
    }

    /// Format the mandatory §9.11.4 placeholder string for an unpublishable record.
    #[must_use]
    pub fn unpublishable_marker(&self, claimed_hardware: Option<HardwareTarget>) -> String {
        match claimed_hardware {
            Some(HardwareTarget::PhysicalGpu) => "[Pending Physical GPU Target]".to_owned(),
            Some(HardwareTarget::AppleSilicon) => "[Pending Apple Silicon]".to_owned(),
            Some(HardwareTarget::AndroidHandset) => "[Pending Android Handset]".to_owned(),
            None if self.sampling.sample_count == 0 => "[Unmeasured]".to_owned(),
            None => format!("[Single-sample, not publishable — MPR: {}]", self.id),
        }
    }
}

fn sorted_quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted.first().copied().unwrap_or(0.0);
    }
    let last_idx = sorted.len() - 1;
    let pos = q.clamp(0.0, 1.0) * usize_to_f64(last_idx);
    let lo = std::time::Duration::try_from_secs_f64(pos.floor().max(0.0))
        .map_or(0, |d| usize::try_from(d.as_secs()).unwrap_or(last_idx))
        .min(last_idx);
    let hi = std::time::Duration::try_from_secs_f64(pos.ceil().max(0.0))
        .map_or(0, |d| usize::try_from(d.as_secs()).unwrap_or(last_idx))
        .min(last_idx);
    let frac = pos - usize_to_f64(lo);
    let lo_val = sorted.get(lo).copied().unwrap_or(0.0);
    let hi_val = sorted.get(hi).copied().unwrap_or(lo_val);
    lo_val + frac * (hi_val - lo_val)
}

/// Compute a [`Dispersion`] summary from a slice of samples (`§9.11.5`).
#[must_use]
pub fn compute_dispersion(samples: &[f64]) -> Dispersion {
    if samples.is_empty() {
        return Dispersion::default();
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = match u32::try_from(sorted.len()).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u32::MAX,
    };
    let min = sorted.first().copied().unwrap_or(0.0);
    let max = sorted.last().copied().unwrap_or(0.0);
    let median = sorted_quantile(&sorted, 0.50);
    let p05 = sorted_quantile(&sorted, 0.05);
    let p95 = sorted_quantile(&sorted, 0.95);
    let p25 = sorted_quantile(&sorted, 0.25);
    let p75 = sorted_quantile(&sorted, 0.75);
    Dispersion {
        n,
        median,
        p05,
        p95,
        min,
        max,
        iqr: (p75 - p25).max(0.0),
    }
}

/// Compute a publishable [`Dispersion`] summary, rejecting `n < 5` (`§9.11.5`).
///
/// # Errors
/// Returns [`Error::Config`] when `samples.len < MIN_PUBLISHED_DISPERSION_SAMPLES`.
pub fn try_compute_published_dispersion(samples: &[f64]) -> Result<Dispersion> {
    if samples.len() < MIN_PUBLISHED_DISPERSION_SAMPLES as usize {
        return Err(Error::Config(format!(
            "cannot publish dispersion with n={} < minimum {}",
            samples.len(),
            MIN_PUBLISHED_DISPERSION_SAMPLES
        )));
    }
    Ok(compute_dispersion(samples))
}

fn u64_to_f64(v: u64) -> f64 {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = v.to_le_bytes();
    let low = u32::from_le_bytes([b0, b1, b2, b3]);
    let high = u32::from_le_bytes([b4, b5, b6, b7]);
    f64::from(high) * 4_294_967_296.0 + f64::from(low)
}

fn usize_to_f64(v: usize) -> f64 {
    u64_to_f64(match u64::try_from(v).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u64::MAX,
    })
}

/// Compute a [`MeasuredHitRateDistribution`] (`[p10, p50, p90]`, `Dispersion`, 20-bucket histogram, and warmup index) from per-token `(delta_hits, delta_misses)` pairs (`§9.13.3`).
#[must_use]
pub fn compute_hit_rate_distribution(
    token_deltas: &[(u64, u64)],
    resident_or_dense: bool,
) -> MeasuredHitRateDistribution {
    let mut per_token_h = Vec::with_capacity(token_deltas.len());
    let mut total_hits = 0u64;
    let mut total_misses = 0u64;
    let mut running_cumulative = Vec::with_capacity(token_deltas.len());

    for &(dh, dm) in token_deltas {
        total_hits = total_hits.saturating_add(dh);
        total_misses = total_misses.saturating_add(dm);
        let denom = dh.saturating_add(dm);
        let h_t = if denom > 0 {
            u64_to_f64(dh) / u64_to_f64(denom)
        } else if resident_or_dense {
            1.0
        } else {
            0.0
        };
        per_token_h.push(h_t);
        let cum_denom = total_hits.saturating_add(total_misses);
        let cum_h = if cum_denom > 0 {
            u64_to_f64(total_hits) / u64_to_f64(cum_denom)
        } else if resident_or_dense {
            1.0
        } else {
            0.0
        };
        running_cumulative.push(cum_h);
    }

    let final_cum_h = running_cumulative
        .last()
        .copied()
        .unwrap_or(if resident_or_dense { 1.0 } else { 0.0 });
    let threshold = WARMUP_H_THRESHOLD_FRACTION * final_cum_h;
    let warmup_token_index = if final_cum_h > 0.0 {
        running_cumulative.iter().position(|&c| c >= threshold)
    } else {
        None
    };

    let mut histogram_20 = [0u32; 20];
    for &h_t in &per_token_h {
        let idx = std::time::Duration::try_from_secs_f64((h_t.clamp(0.0, 1.0) * 20.0).floor())
            .map_or(0, |d| usize::try_from(d.as_secs()).unwrap_or(19))
            .min(19);
        if let Some(bucket) = histogram_20.get_mut(idx) {
            *bucket = bucket.saturating_add(1);
        }
    }

    let mut sorted = per_token_h.clone();
    sorted.sort_by(f64::total_cmp);
    let disp = compute_dispersion(&per_token_h);
    let p10 = sorted_quantile(&sorted, 0.10);
    let p50 = disp.median;
    let p90 = sorted_quantile(&sorted, 0.90);

    MeasuredHitRateDistribution {
        n: disp.n,
        p10,
        p50,
        p90,
        quantiles: [p10, p50, p90],
        median: disp.median,
        p05: disp.p05,
        p95: disp.p95,
        min: disp.min,
        max: disp.max,
        iqr: disp.iqr,
        cumulative_h: final_cum_h,
        histogram_20,
        warmup_token_index,
        total_hits,
        total_misses,
        per_token_h,
    }
}

/// Canonical hit-rate workloads defined in `docs/design/conformance_and_benchmarks.md` §9.13.2 (`L79.C.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HitRateWorkload {
    /// **W1 cold start**: `PROMPT_EDGE0_8B`, first 32 decode tokens, pool empty at `t=0`.
    W1ColdStart,
    /// **W2 steady state**: `PROMPT_EDGE0_8B`, tokens 33–232 after a 32-token untimed warmup.
    W2SteadyState,
    /// **W3 long context**: `build_long_context_prompt` (~3k tokens), 200 decode tokens.
    W3LongContext,
    /// **W4 multi-turn**: 8 turns of W1 prompt with growing history, 200 decode tokens per turn.
    W4MultiTurn,
}

impl HitRateWorkload {
    /// Returns true when the workload requires a genuinely cold empty slot pool at `t=0` (`W1ColdStart`).
    #[must_use]
    pub const fn requires_cold_pool(self) -> bool {
        matches!(self, Self::W1ColdStart)
    }

    /// Untimed warmup decode tokens prior to sampling `h_t`.
    #[must_use]
    pub const fn warmup_tokens(self) -> usize {
        match self {
            Self::W1ColdStart | Self::W3LongContext | Self::W4MultiTurn => 0,
            Self::W2SteadyState => W2_WARMUP_TOKENS,
        }
    }

    /// Timed decode tokens per turn.
    #[must_use]
    pub const fn timed_tokens_per_turn(self) -> usize {
        match self {
            Self::W1ColdStart => W1_COLD_START_TOKENS,
            Self::W2SteadyState => W2_STEADY_STATE_TOKENS,
            Self::W3LongContext => W3_LONG_CONTEXT_TOKENS,
            Self::W4MultiTurn => W4_TOKENS_PER_TURN,
        }
    }

    /// Number of conversation turns in the workload.
    #[must_use]
    pub const fn turns(self) -> usize {
        match self {
            Self::W1ColdStart | Self::W2SteadyState | Self::W3LongContext => 1,
            Self::W4MultiTurn => W4_MULTI_TURN_COUNT,
        }
    }

    /// Prompt text for the workload.
    #[must_use]
    pub fn prompt(self) -> String {
        match self {
            Self::W1ColdStart | Self::W2SteadyState | Self::W4MultiTurn => {
                PROMPT_EDGE0_8B.to_owned()
            }
            Self::W3LongContext => build_long_context_prompt(),
        }
    }
}

/// Validate the lookup denominator identity `hits + misses == k * L_moe * decode_tokens + prefill_lookups` (`§9.13.1`, `§9.13.5`).
///
/// # Errors
/// Returns [`Error::Config`] when the observed lookup count disagrees with `k * L_moe * decode_tokens + prefill_lookups`.
pub fn validate_lookup_denominator(
    total_hits: u64,
    total_misses: u64,
    k: usize,
    l_moe: usize,
    decode_tokens: usize,
    prefill_lookups: u64,
) -> Result<()> {
    let observed = total_hits.saturating_add(total_misses);
    let expected_decode = (k as u64)
        .saturating_mul(l_moe as u64)
        .saturating_mul(decode_tokens as u64);
    let expected = expected_decode.saturating_add(prefill_lookups);
    if observed != expected {
        return Err(Error::Config(format!(
            "lookup denominator mismatch: observed hits+misses={observed}, expected k({k})*L_moe({l_moe})*tokens({decode_tokens})+prefill({prefill_lookups})={expected}"
        )));
    }
    Ok(())
}

/// OS I/O counter snapshot (`§9.13.4`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OsIoSnapshot {
    /// Bytes this process read from storage (page-cache misses): `/proc/self/io` `read_bytes`
    /// on Linux/Android, `proc_pid_rusage` `ri_diskio_bytesread` on Apple.
    pub read_bytes: Measured<u64>,
    /// `ru_inblock` from `getrusage(RUSAGE_SELF)` × 512 B (Linux/Android only: XNU counts
    /// variable-size operations, so no byte conversion exists there).
    pub ru_inblock_bytes: Measured<u64>,
}

/// Sample current process I/O counters (`§9.13.4`).
#[must_use]
pub fn sample_os_io_snapshot() -> OsIoSnapshot {
    let read_bytes = flm_common::probe_process_disk_read_bytes().map_or_else(
        || Measured::Unavailable {
            reason: "no per-process storage read counter on this platform".to_owned(),
        },
        Measured::Value,
    );
    let ru_inblock_bytes = match flm_common::probe_process_resource_counters() {
        Some(counters) => counters.block_input_bytes().map_or_else(
            || Measured::Unavailable {
                reason: "ru_inblock counts variable-size operations on this OS; use read_bytes"
                    .to_owned(),
            },
            Measured::Value,
        ),
        None => Measured::Unavailable {
            reason: "getrusage unavailable".to_owned(),
        },
    };
    OsIoSnapshot {
        read_bytes,
        ru_inblock_bytes,
    }
}

/// Cross-validation result reconciling software `bytes_loaded`, predicted `(1 - h) * k * B * L_moe * tokens`, and OS block-read counters (`§9.13.4`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IoIdentityValidation {
    /// Software counter `StreamingMetrics::bytes_loaded`.
    pub software_bytes_loaded: u64,
    /// Software bytes loaded per decode token.
    pub software_bytes_per_token: f64,
    /// Predicted total bytes `(1 - h) * k * B * L_moe * decode_tokens`.
    pub predicted_bytes_loaded: f64,
    /// Predicted bytes per decode token `(1 - h) * k * B * L_moe`.
    pub predicted_bytes_per_token: f64,
    /// Measured OS `/proc/self/io` `read_bytes` delta over the timed window.
    pub os_read_bytes: Measured<u64>,
    /// Measured OS `ru_inblock * 512` delta over the timed window.
    pub ru_inblock_bytes: Measured<u64>,
    /// Ratio `software_bytes_loaded / predicted_bytes_loaded` (`1.0` when both are zero).
    pub software_to_predicted_ratio: f64,
    /// Ratio `effective_os_read_bytes / software_bytes_loaded` when OS counter is available.
    pub os_to_software_ratio: Option<f64>,
    /// Whether this validation was performed under a cold page-cache guarantee.
    pub cold_cache: bool,
}

/// Input parameters for [`validate_hit_rate_against_os_io`] (`L79.C.2`).
#[derive(Debug, Clone)]
pub struct IoIdentityInput {
    /// Measured cumulative expert cache hit rate $h \in [0, 1]$.
    pub cumulative_h: f64,
    /// Active experts per token ($k$).
    pub k: usize,
    /// Size of a single expert bundle in bytes ($B$).
    pub bundle_bytes: u64,
    /// Number of MoE layers ($L_{\text{moe}}$).
    pub l_moe: usize,
    /// Number of decode tokens in the measurement window.
    pub decode_tokens: usize,
    /// Total bytes loaded reported by software telemetry.
    pub software_bytes_loaded: u64,
    /// OS `/proc/self/io` `read_bytes` delta.
    pub os_read_bytes: Measured<u64>,
    /// OS `getrusage` `ru_inblock * 512` delta.
    pub ru_inblock_bytes: Measured<u64>,
    /// Whether this validation was performed under a cold page-cache guarantee.
    pub cold_cache: bool,
    /// Allowed relative tolerance between software and predicted bytes.
    pub tolerance_fraction: f64,
}

/// Cross-validate the §1.6.2 / §9.13.4 byte-streaming identity `bytes/token = (1 - h) * k * B * L_moe` against software `bytes_loaded` and OS block-read counters (`L79.C.2`).
///
/// # Errors
/// Returns [`Error::Config`] if `software_bytes_loaded` diverges from `(1 - h) * k * B * L_moe * tokens` beyond `tolerance_fraction`
/// (naming the residual bytes and candidate causes), or if a cold-cache run's OS block-read counter disagrees with the hit rate / reports fake zero-disk streaming.
pub fn validate_hit_rate_against_os_io(input: &IoIdentityInput) -> Result<IoIdentityValidation> {
    if !input.cumulative_h.is_finite() || !input.tolerance_fraction.is_finite() {
        return Err(Error::Config(format!(
            "validate_hit_rate_against_os_io requires finite cumulative_h ({}) and tolerance_fraction ({})",
            input.cumulative_h, input.tolerance_fraction
        )));
    }
    let cumulative_h = input.cumulative_h;
    let k = input.k;
    let bundle_bytes = input.bundle_bytes;
    let l_moe = input.l_moe;
    let decode_tokens = input.decode_tokens;
    let software_bytes_loaded = input.software_bytes_loaded;
    let os_read_bytes = &input.os_read_bytes;
    let ru_inblock_bytes = &input.ru_inblock_bytes;
    let cold_cache = input.cold_cache;
    let tolerance_fraction = input.tolerance_fraction;
    let clamped_h = cumulative_h.clamp(0.0, 1.0);
    let predicted_bytes_per_token =
        (1.0 - clamped_h) * usize_to_f64(k) * u64_to_f64(bundle_bytes) * usize_to_f64(l_moe);
    let predicted_bytes_loaded = predicted_bytes_per_token * usize_to_f64(decode_tokens);
    let software_bytes_per_token = if decode_tokens > 0 {
        u64_to_f64(software_bytes_loaded) / usize_to_f64(decode_tokens)
    } else {
        0.0
    };

    let software_to_predicted_ratio = if predicted_bytes_loaded > 0.0 {
        u64_to_f64(software_bytes_loaded) / predicted_bytes_loaded
    } else if software_bytes_loaded == 0 {
        1.0
    } else {
        f64::INFINITY
    };

    let residual_bytes = u64_to_f64(software_bytes_loaded) - predicted_bytes_loaded;
    if !software_to_predicted_ratio.is_finite()
        || (software_to_predicted_ratio - 1.0).abs() > tolerance_fraction
    {
        return Err(Error::Config(format!(
            "bytes_loaded identity mismatch: software_bytes_loaded={software_bytes_loaded} B vs predicted={predicted_bytes_loaded:.1} B (ratio={software_to_predicted_ratio:.4}, residual={residual_bytes:+.1} B; candidate causes: shared-expert bundles, prefill amortisation, slot rounding)"
        )));
    }

    let effective_os_bytes = match (&os_read_bytes, &ru_inblock_bytes) {
        (Measured::Value(r), Measured::Value(b)) => Some((*r).max(*b)),
        (Measured::Value(r), _) => Some(*r),
        (_, Measured::Value(b)) => Some(*b),
        _ => None,
    };

    let os_to_software_ratio = effective_os_bytes.map(|os_b| {
        if software_bytes_loaded > 0 {
            u64_to_f64(os_b) / u64_to_f64(software_bytes_loaded)
        } else if os_b == 0 {
            1.0
        } else {
            f64::INFINITY
        }
    });

    if let Some(os_b) = effective_os_bytes {
        if cold_cache {
            if software_bytes_loaded > 0 && os_b == 0 {
                return Err(Error::Config(format!(
                    "cold-cache fake zero-disk streaming rejected: software_bytes_loaded={software_bytes_loaded} B (h={clamped_h:.4}), but OS block-read counter is 0 B"
                )));
            }
            let os_vs_predicted_diff = (u64_to_f64(os_b) - predicted_bytes_loaded).abs();
            let allowed_diff =
                predicted_bytes_loaded.max(u64_to_f64(bundle_bytes)) * tolerance_fraction;
            if os_vs_predicted_diff > allowed_diff {
                return Err(Error::Config(format!(
                    "OS block-read counter ({os_b} B) disagrees with hit-rate prediction ({predicted_bytes_loaded:.1} B at h={clamped_h:.4}) by {os_vs_predicted_diff:.1} B (allowed {allowed_diff:.1} B)"
                )));
            }
        } else if clamped_h >= 0.999 && os_b > bundle_bytes {
            return Err(Error::Config(format!(
                "synthetic hit rate h={clamped_h:.4} claims zero misses, but OS block-read counter recorded {os_b} B"
            )));
        }
    }

    Ok(IoIdentityValidation {
        software_bytes_loaded,
        software_bytes_per_token,
        predicted_bytes_loaded,
        predicted_bytes_per_token,
        os_read_bytes: os_read_bytes.clone(),
        ru_inblock_bytes: ru_inblock_bytes.clone(),
        software_to_predicted_ratio,
        os_to_software_ratio,
        cold_cache,
    })
}

const SHA256_ROUND_CONSTANTS: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

fn sha256_compress_block(state: &mut [u32; 8], chunk: &[u8]) {
    let mut schedule = [0u32; 64];
    for (slot, &word_bytes) in schedule.iter_mut().zip(chunk.as_chunks::<4>().0.iter()) {
        *slot = u32::from_be_bytes(word_bytes);
    }
    for idx in 16..64 {
        let w_minus_15 = match schedule.get(idx - 15) {
            Some(&val) => val,
            None => 0,
        };
        let w_minus_2 = match schedule.get(idx - 2) {
            Some(&val) => val,
            None => 0,
        };
        let w_minus_16 = match schedule.get(idx - 16) {
            Some(&val) => val,
            None => 0,
        };
        let w_minus_7 = match schedule.get(idx - 7) {
            Some(&val) => val,
            None => 0,
        };
        let s0 = w_minus_15.rotate_right(7) ^ w_minus_15.rotate_right(18) ^ (w_minus_15 >> 3);
        let s1 = w_minus_2.rotate_right(17) ^ w_minus_2.rotate_right(19) ^ (w_minus_2 >> 10);
        if let Some(target) = schedule.get_mut(idx) {
            *target = w_minus_16
                .wrapping_add(s0)
                .wrapping_add(w_minus_7)
                .wrapping_add(s1);
        }
    }
    let [
        mut v0,
        mut v1,
        mut v2,
        mut v3,
        mut v4,
        mut v5,
        mut v6,
        mut v7,
    ] = *state;
    for (&k_val, &w_val) in SHA256_ROUND_CONSTANTS.iter().zip(schedule.iter()) {
        let s1 = v4.rotate_right(6) ^ v4.rotate_right(11) ^ v4.rotate_right(25);
        let ch = (v4 & v5) ^ ((!v4) & v6);
        let temp1 = v7
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(k_val)
            .wrapping_add(w_val);
        let s0 = v0.rotate_right(2) ^ v0.rotate_right(13) ^ v0.rotate_right(22);
        let maj = (v0 & v1) ^ (v0 & v2) ^ (v1 & v2);
        let temp2 = s0.wrapping_add(maj);
        v7 = v6;
        v6 = v5;
        v5 = v4;
        v4 = v3.wrapping_add(temp1);
        v3 = v2;
        v2 = v1;
        v1 = v0;
        v0 = temp1.wrapping_add(temp2);
    }
    let [s0, s1, s2, s3, s4, s5, s6, s7] = *state;
    *state = [
        s0.wrapping_add(v0),
        s1.wrapping_add(v1),
        s2.wrapping_add(v2),
        s3.wrapping_add(v3),
        s4.wrapping_add(v4),
        s5.wrapping_add(v5),
        s6.wrapping_add(v6),
        s7.wrapping_add(v7),
    ];
}

/// Compute SHA-256 hex digest of a byte slice (FIPS 180-4) for `Invocation::model_config_digest`.
#[must_use]
pub fn sha256_hex(data: &[u8]) -> String {
    let mut state: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = data.to_vec();
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0x00);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.as_chunks::<64>().0 {
        sha256_compress_block(&mut state, chunk);
    }
    let [h0, h1, h2, h3, h4, h5, h6, h7] = state;
    format!("{h0:08x}{h1:08x}{h2:08x}{h3:08x}{h4:08x}{h5:08x}{h6:08x}{h7:08x}")
}

/// Compute SHA-256 hex digest of `<model_dir>/config.json` (`§9.11.2`).
#[must_use]
pub fn compute_model_config_digest(model_dir: &Path) -> String {
    let cfg_path = model_dir.join("config.json");
    match std::fs::read(&cfg_path) {
        Ok(bytes) => sha256_hex(&bytes),
        Err(err) => sha256_hex(format!("{}:{err}", model_dir.display()).as_bytes()),
    }
}
