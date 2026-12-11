//! Shared decode-benchmark statistics, bottleneck attribution, and noise assessment.
//!
//! One implementation for every benchmark front-end (`flm bench`, the on-device FFI benchmark)
//! so that the same run always yields the same numbers and the same conclusions:
//!
//! * [`latency_stats`] — per-token latency distribution (interpolated quantiles, CV).
//! * [`attribute_decode`] — splits per-token wall time into GPU execution, host command
//!   recording and host waiting, and names the bottleneck from *measured* GPU busy time.
//! * [`assess_noise`] — flags measurements polluted by paging, swap pressure or CPU contention,
//!   so a slow run on a loaded machine is not mistaken for a code regression.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

const PERMILLE: usize = 1_000;
const PERMILLE_F64: f64 = 1_000.0;

/// GPU busy fraction at or above which a decode step is GPU-bound.
pub const GPU_BOUND_BUSY_FRACTION: f64 = 0.80;
/// Share of wall time spent recording commands at or above which decode is host-record-bound.
pub const HOST_RECORD_BOUND_FRACTION: f64 = 0.40;
/// Coefficient of variation of token latency above which a run is flagged as unstable.
pub const UNSTABLE_LATENCY_CV: f64 = 0.15;
/// Swap usage, as a fraction of physical RAM, above which a run is flagged as memory-pressured.
pub const SWAP_PRESSURE_FRACTION_OF_RAM: f64 = 0.25;
/// 1-minute load average, as a fraction of logical cores, above which the host is contended.
pub const LOADAVG_CONTENTION_FRACTION: f64 = 0.75;
/// Involuntary context switches per token above which CPU contention is flagged.
pub const CONTENTION_PREEMPTIONS_PER_TOKEN: f64 = 20.0;

/// Host stage key for command recording (matches `DecodeStage::RecordLayer`).
pub const STAGE_RECORD_LAYER: &str = "record_layer";
/// Host stage keys that represent the CPU blocking on the GPU.
pub const STAGE_WAIT_KEYS: [&str; 2] = ["await_token_readback", "await_routing_readback"];

fn u64_to_f64(v: u64) -> f64 {
    flm_config::u64_to_f64(v)
}

fn usize_to_f64(v: usize) -> f64 {
    u64::try_from(v).map_or(f64::MAX, u64_to_f64)
}

/// Distribution of per-token latencies in milliseconds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LatencyStats {
    /// Number of samples.
    pub count: usize,
    /// Arithmetic mean.
    pub mean_ms: f64,
    /// Population standard deviation.
    pub stddev_ms: f64,
    /// Coefficient of variation (`stddev / mean`); `> 0.15` means the run is unstable.
    pub cv: f64,
    /// Minimum.
    pub min_ms: f64,
    /// 10th percentile.
    pub p10_ms: f64,
    /// Median.
    pub p50_ms: f64,
    /// 90th percentile.
    pub p90_ms: f64,
    /// 99th percentile.
    pub p99_ms: f64,
    /// Maximum.
    pub max_ms: f64,
}

/// Linearly interpolated quantile (`numpy` default) of an ascending slice at `permille / 1000`.
#[must_use]
pub fn sorted_quantile_permille(sorted: &[f64], permille: usize) -> f64 {
    let Some(last) = sorted.len().checked_sub(1) else {
        return 0.0;
    };
    let pos = last.saturating_mul(permille.min(PERMILLE));
    let lo = pos.div_euclid(PERMILLE);
    let frac = usize_to_f64(pos.rem_euclid(PERMILLE)) / PERMILLE_F64;
    let lo_val = sorted.get(lo).copied().unwrap_or(0.0);
    let hi_val = sorted.get(lo.saturating_add(1)).copied().unwrap_or(lo_val);
    (hi_val - lo_val).mul_add(frac, lo_val)
}

/// Summarise per-token latencies; `None` when there are no samples.
#[must_use]
pub fn latency_stats(samples_ms: &[f64]) -> Option<LatencyStats> {
    if samples_ms.is_empty() {
        return None;
    }
    let mut sorted = samples_ms.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = usize_to_f64(sorted.len());
    let mean_ms = sorted.iter().sum::<f64>() / n;
    let variance = sorted
        .iter()
        .map(|v| (v - mean_ms) * (v - mean_ms))
        .sum::<f64>()
        / n;
    let stddev_ms = variance.sqrt();
    Some(LatencyStats {
        count: sorted.len(),
        mean_ms,
        stddev_ms,
        cv: if mean_ms > 0.0 {
            stddev_ms / mean_ms
        } else {
            0.0
        },
        min_ms: sorted.first().copied().unwrap_or(0.0),
        p10_ms: sorted_quantile_permille(&sorted, 100),
        p50_ms: sorted_quantile_permille(&sorted, 500),
        p90_ms: sorted_quantile_permille(&sorted, 900),
        p99_ms: sorted_quantile_permille(&sorted, 990),
        max_ms: sorted.last().copied().unwrap_or(0.0),
    })
}

/// What limits decode throughput, derived from measured GPU busy time and host stage timings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecodeBottleneck {
    /// The GPU executes for most of the token: optimise kernels / memory bandwidth.
    GpuBound,
    /// The CPU spends most of the token recording commands: cache or batch command buffers.
    HostRecordBound,
    /// The GPU is idle while the CPU waits: submit/readback latency, driver overhead, or
    /// paging stalls. Pipeline tokens and cut round-trips.
    SyncLatencyBound,
    /// No GPU timing available (no timestamp support, or profiling disabled).
    Unknown,
}

/// Per-token decomposition of decode wall time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecodeAttribution {
    /// Mean wall-clock milliseconds per token.
    pub wall_ms_per_token: f64,
    /// Mean GPU execution milliseconds per token (timestamp queries), when measured.
    pub gpu_ms_per_token: Option<f64>,
    /// Mean host milliseconds per token spent recording commands.
    pub record_ms_per_token: f64,
    /// Mean host milliseconds per token spent blocked on the GPU (readbacks).
    pub wait_ms_per_token: f64,
    /// Wall time not covered by any instrumented host stage.
    pub unaccounted_ms_per_token: f64,
    /// `gpu_ms_per_token / wall_ms_per_token`, when GPU time is measured.
    pub gpu_busy_fraction: Option<f64>,
    /// Wait time during which the GPU was *not* executing: `wait - gpu`, when measured.
    pub gpu_idle_wait_ms_per_token: Option<f64>,
    /// The resulting bottleneck classification.
    pub bottleneck: DecodeBottleneck,
}

/// Attribute per-token wall time to GPU execution, host recording and host waiting.
///
/// `stage_ms_per_token` holds host stage means keyed by stage name ([`STAGE_RECORD_LAYER`],
/// [`STAGE_WAIT_KEYS`], ...). `gpu_ms_per_token` must be measured on the same kind of tokens as
/// `wall_ms_per_token` (ideally the very same tokens) for the busy fraction to be meaningful.
#[must_use]
pub fn attribute_decode(
    wall_ms_per_token: f64,
    gpu_ms_per_token: Option<f64>,
    stage_ms_per_token: &BTreeMap<String, f64>,
) -> DecodeAttribution {
    let record_ms_per_token = stage_ms_per_token
        .get(STAGE_RECORD_LAYER)
        .copied()
        .unwrap_or(0.0);
    let wait_ms_per_token: f64 = STAGE_WAIT_KEYS
        .iter()
        .filter_map(|k| stage_ms_per_token.get(*k))
        .sum();
    let staged: f64 = stage_ms_per_token.values().sum();
    let unaccounted_ms_per_token = (wall_ms_per_token - staged).max(0.0);
    let gpu_busy_fraction = if wall_ms_per_token > 0.0 {
        gpu_ms_per_token.map(|gpu| (gpu / wall_ms_per_token).clamp(0.0, 1.0))
    } else {
        None
    };
    let gpu_idle_wait_ms_per_token = gpu_ms_per_token.map(|gpu| (wait_ms_per_token - gpu).max(0.0));
    let record_share = if wall_ms_per_token > 0.0 {
        record_ms_per_token / wall_ms_per_token
    } else {
        0.0
    };
    let bottleneck = match gpu_busy_fraction {
        None => DecodeBottleneck::Unknown,
        Some(busy) if busy >= GPU_BOUND_BUSY_FRACTION => DecodeBottleneck::GpuBound,
        Some(_) if record_share >= HOST_RECORD_BOUND_FRACTION => DecodeBottleneck::HostRecordBound,
        Some(_) => DecodeBottleneck::SyncLatencyBound,
    };
    DecodeAttribution {
        wall_ms_per_token,
        gpu_ms_per_token,
        record_ms_per_token,
        wait_ms_per_token,
        unaccounted_ms_per_token,
        gpu_busy_fraction,
        gpu_idle_wait_ms_per_token,
        bottleneck,
    }
}

/// Inputs to [`assess_noise`], all measured over the timed decode window.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct NoiseInput {
    /// Timed decode tokens.
    pub tokens: usize,
    /// Major page faults during the window.
    pub major_faults: u64,
    /// Involuntary context switches during the window.
    pub involuntary_ctx_switches: u64,
    /// Host swap in use at the end of the window.
    pub swap_used_bytes: Option<u64>,
    /// Physical RAM.
    pub total_ram_bytes: Option<u64>,
    /// 1-minute load average at the end of the window.
    pub loadavg_1m: Option<f64>,
    /// Logical CPU cores.
    pub logical_cores: usize,
    /// Coefficient of variation of token latency.
    pub latency_cv: Option<f64>,
}

/// Whether a measurement can be trusted, with human-readable reasons when it cannot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeasurementNoise {
    /// `true` when no warning fired.
    pub clean: bool,
    /// Major page faults per timed token.
    pub major_faults_per_token: f64,
    /// Involuntary context switches per timed token.
    pub preemptions_per_token: f64,
    /// Swap in use as a fraction of physical RAM.
    pub swap_fraction_of_ram: Option<f64>,
    /// 1-minute load average as a fraction of logical cores.
    pub load_fraction_of_cores: Option<f64>,
    /// Human-readable reasons the run may not be representative.
    pub warnings: Vec<String>,
}

/// Flag measurements polluted by paging, swap pressure, CPU contention or unstable latency.
#[must_use]
pub fn assess_noise(input: &NoiseInput) -> MeasurementNoise {
    let tokens = usize_to_f64(input.tokens.max(1));
    let major_faults_per_token = u64_to_f64(input.major_faults) / tokens;
    let preemptions_per_token = u64_to_f64(input.involuntary_ctx_switches) / tokens;
    let swap_fraction_of_ram = match (input.swap_used_bytes, input.total_ram_bytes) {
        (Some(used), Some(total)) if total > 0 => {
            Some(u64_to_f64(used >> 20) / u64_to_f64(total >> 20))
        }
        _ => None,
    };
    let load_fraction_of_cores = if input.logical_cores > 0 {
        input
            .loadavg_1m
            .map(|l| l / usize_to_f64(input.logical_cores))
    } else {
        None
    };

    let mut warnings = Vec::new();
    if input.major_faults > 0 {
        warnings.push(format!(
            "{} major page faults during timed decode ({major_faults_per_token:.1}/token): \
             timings include disk/swap stalls",
            input.major_faults
        ));
    }
    if let Some(frac) = swap_fraction_of_ram.filter(|f| *f > SWAP_PRESSURE_FRACTION_OF_RAM) {
        warnings.push(format!(
            "host swap in use is {:.0}% of RAM: GPU/weight buffers may be compressed or swapped",
            frac * 100.0
        ));
    }
    if let Some(frac) = load_fraction_of_cores.filter(|f| *f > LOADAVG_CONTENTION_FRACTION) {
        warnings.push(format!(
            "1-minute load average is {:.0}% of logical cores: other processes compete for CPU",
            frac * 100.0
        ));
    }
    if preemptions_per_token > CONTENTION_PREEMPTIONS_PER_TOKEN {
        warnings.push(format!(
            "{preemptions_per_token:.0} involuntary context switches per token: CPU contention"
        ));
    }
    if let Some(cv) = input.latency_cv.filter(|cv| *cv > UNSTABLE_LATENCY_CV) {
        warnings.push(format!(
            "token latency CV is {:.0}%: run is unstable, compare medians across repeated runs",
            cv * 100.0
        ));
    }
    MeasurementNoise {
        clean: warnings.is_empty(),
        major_faults_per_token,
        preemptions_per_token,
        swap_fraction_of_ram,
        load_fraction_of_cores,
        warnings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f64 = 1e-9;

    #[test]
    fn quantiles_match_numpy_linear_interpolation() {
        let sorted = [1.0, 2.0, 3.0, 4.0, 5.0];
        assert!((sorted_quantile_permille(&sorted, 500) - 3.0).abs() < EPS);
        assert!((sorted_quantile_permille(&sorted, 100) - 1.4).abs() < EPS);
        assert!((sorted_quantile_permille(&sorted, 900) - 4.6).abs() < EPS);
        assert!((sorted_quantile_permille(&sorted, 1_000) - 5.0).abs() < EPS);
        assert!(sorted_quantile_permille(&[], 500).abs() < EPS);
        assert!((sorted_quantile_permille(&[7.0], 990) - 7.0).abs() < EPS);
    }

    #[test]
    fn latency_stats_reports_spread() {
        let stats = latency_stats(&[10.0, 10.0, 10.0, 30.0]).expect("non-empty samples");
        assert_eq!(stats.count, 4);
        assert!((stats.mean_ms - 15.0).abs() < EPS);
        assert!((stats.p50_ms - 10.0).abs() < EPS);
        assert!((stats.max_ms - 30.0).abs() < EPS);
        assert!(stats.cv > UNSTABLE_LATENCY_CV);
        assert!(latency_stats(&[]).is_none());
    }

    #[test]
    fn attribution_names_the_bottleneck_from_measured_gpu_time() {
        let stages = BTreeMap::from([
            (STAGE_RECORD_LAYER.to_owned(), 2.0),
            ("await_token_readback".to_owned(), 36.0),
        ]);
        let gpu_bound = attribute_decode(40.0, Some(36.0), &stages);
        assert_eq!(gpu_bound.bottleneck, DecodeBottleneck::GpuBound);
        assert!((gpu_bound.unaccounted_ms_per_token - 2.0).abs() < EPS);
        assert!(
            gpu_bound
                .gpu_idle_wait_ms_per_token
                .is_some_and(|w| w.abs() < EPS)
        );

        let sync_bound = attribute_decode(40.0, Some(5.0), &stages);
        assert_eq!(sync_bound.bottleneck, DecodeBottleneck::SyncLatencyBound);
        assert!(
            sync_bound
                .gpu_idle_wait_ms_per_token
                .is_some_and(|w| (w - 31.0).abs() < EPS)
        );

        let record = BTreeMap::from([(STAGE_RECORD_LAYER.to_owned(), 20.0)]);
        assert_eq!(
            attribute_decode(40.0, Some(10.0), &record).bottleneck,
            DecodeBottleneck::HostRecordBound
        );
        assert_eq!(
            attribute_decode(40.0, None, &stages).bottleneck,
            DecodeBottleneck::Unknown
        );
    }

    #[test]
    fn noise_assessment_flags_paging_swap_and_contention() {
        let clean = assess_noise(&NoiseInput {
            tokens: 48,
            logical_cores: 8,
            loadavg_1m: Some(1.0),
            swap_used_bytes: Some(0),
            total_ram_bytes: Some(16 << 30),
            latency_cv: Some(0.05),
            ..NoiseInput::default()
        });
        assert!(clean.clean, "{:?}", clean.warnings);

        let noisy = assess_noise(&NoiseInput {
            tokens: 48,
            major_faults: 960,
            involuntary_ctx_switches: 4_800,
            swap_used_bytes: Some(15 << 30),
            total_ram_bytes: Some(16 << 30),
            loadavg_1m: Some(12.0),
            logical_cores: 8,
            latency_cv: Some(0.4),
        });
        assert!(!noisy.clean);
        assert_eq!(noisy.warnings.len(), 5);
        assert!((noisy.major_faults_per_token - 20.0).abs() < EPS);
    }

    #[test]
    fn u64_and_usize_to_f64_preserve_values_above_u32_max() {
        let ten_billion_u64: u64 = 10_000_000_000;
        assert!((u64_to_f64(ten_billion_u64) - 10_000_000_000.0).abs() < EPS);
        assert!((usize_to_f64(1_048_576) - 1_048_576.0).abs() < EPS);
    }
}
