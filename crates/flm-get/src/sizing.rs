//! Hardware-calibrated memory fit estimation, mobile unified OS reserve modeling, and
//! small-VRAM discrete GPU `PCIe` GTT throughput estimation (`L115.A.1`, `L202`).
#![forbid(unsafe_code)]

#[cfg(any(test, all(not(target_arch = "wasm32"), target_os = "linux")))]
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::ranking::DEFAULT_CLUSTER_NODE_COUNT;

const STRATA_PACK_TAGS: &[&str] = &["latent-moe", "latent_moe", "stratapack", "strata-pack"];
const TAG_EDGE0_LOWER: &str = "edge0";
const TAG_GGUF_LOWER: &str = "gguf";
const PREFIX_EDGE0_OWNER: &str = "edge0/";
const STRATA_EDGE0_REPO_MARKERS: &[&str] =
    &["-q3k", "-nvfp4", "latent-moe", "strata-pack", "stratapack"];

/// Bytes per Mebibyte (`1_048_576`).
pub(crate) const BYTES_PER_MIB_U64: u64 = 1_024 * 1_024;
/// Bytes per Gibibyte (`1_073_741_824`).
pub(crate) const BYTES_PER_GIB_U64: u64 = 1_024 * BYTES_PER_MIB_U64;

/// Single-node unified RAM ceiling (`16 GiB`) at or below which undiscounted physical RAM budgets
/// apply the Android/mobile OS memory reserve for dense model residency.
pub const MOBILE_UNIFIED_MAX_TOTAL_RAM_BYTES: u64 = 16 * BYTES_PER_GIB_U64;
/// Numerator of usable dense RAM on undiscounted mobile unified hosts (`62%`, accounting for a
/// real `38%` Android/mobile OS reserve: e.g. `12 GiB` physical -> `~7.44 GiB` usable).
pub const MOBILE_UNIFIED_USABLE_RAM_NUM: u64 = 62;
/// Denominator for [`MOBILE_UNIFIED_USABLE_RAM_NUM`].
pub const MOBILE_UNIFIED_USABLE_RAM_DENOM: u64 = 100;
/// Discrete GPU VRAM-to-host-RAM ratio divisor detecting a small-VRAM `PCIe` GTT cliff
/// (`0 < vram_bytes < total_ram_bytes / 2`).
pub const DISCRETE_VRAM_HOST_RAM_DIVISOR: u64 = 2;

/// Base runtime, KV-cache, and compute-scratch overhead in MiB (`512 MiB`) for resident models.
pub const RESIDENT_RAM_OVERHEAD_MB: u64 = 512;
/// Base runtime, KV-cache, and compute-scratch overhead in bytes (`512 MiB`).
pub const DENSE_RESIDENT_OVERHEAD_BYTES: u64 = RESIDENT_RAM_OVERHEAD_MB * BYTES_PER_MIB_U64;
/// Proportional KV-cache + staging overhead numerator (`15%`) for resident dense models.
pub const DENSE_KV_SCRATCH_OVERHEAD_NUM: u64 = 15;
/// Proportional KV-cache + staging overhead denominator (`100`).
pub const DENSE_KV_SCRATCH_OVERHEAD_DENOM: u64 = 100;

/// Resident trunk + latent `D`/`U` projection footprint in MiB (`7.5 GiB`) required to stream
/// multi-file `StrataPack` checkpoints (`Edge0-120B`, `Edge0-145B`) in `MobileLowRam` mode.
pub const STRATA_PACK_RESIDENT_MB: u64 = 7_680;
/// Active per-token read footprint in MiB (`2.0 GiB`) for latent sparse `StrataPack` checkpoints.
pub const STRATA_PACK_ACTIVE_BANDWIDTH_MB: u64 = 2_048;

const MIN_DEVICE_BUDGET_MB: u64 = 1_024;
const DEFAULT_UNKNOWN_DISK_MB: u64 = 2_400;
const MIN_BANDWIDTH_ESTIMATE_MB: u64 = 500;
const RESIDENT_BANDWIDTH_NUMERATOR: f32 = 120_000.0;
const STREAMED_BANDWIDTH_NUMERATOR: f32 = 64_000.0;
/// Sustained `PCIe` 4.0 x4 GTT read bandwidth in MiB/s (`~8.0 GB/s`, calibrated to W6400 `7.88 GB/s`).
const DISCRETE_PCIE_GTT_BANDWIDTH_MIB_S: f32 = 8_000.0;
/// On-card VRAM reserve in MiB (`256 MiB`) held for runtime KV/scratch/display buffers before bulk weights.
const DISCRETE_VRAM_RUNTIME_RESERVE_MB: u64 = 256;
/// Fraction of sparse MoE per-token active reads served by 100%-active spine weights uploaded to VRAM first (`40%`).
const SPINE_ACTIVE_VRAM_NUM: u64 = 40;
const SPINE_ACTIVE_VRAM_DENOM: u64 = 100;
/// Default inverse active-parameter ratio (`1/6`) for MoE checkpoints without an explicit `A*B` token.
pub(crate) const UNTAGGED_MOE_ACTIVE_DIVISOR: u64 = 6;
const MIN_RESIDENT_TOK_S: f32 = 8.0;
const MIN_GTT_SPILLOVER_TOK_S: f32 = 0.2;
const MAX_RESIDENT_TOK_S: f32 = 95.0;
const MIN_STREAMED_TOK_S: f32 = 12.0;
const MAX_STREAMED_TOK_S: f32 = 48.0;
const STREAMED_MOE_MIN_SLOT_POOL_MB: u64 = 1_024;
const STREAMED_MOE_MAX_SLOT_POOL_MB: u64 = 2_560;
const STREAMED_MOE_MAX_SLOT_POOL_MB_U16: u16 = 2_560;
const STREAMED_MOE_RAM_DIVISOR: u64 = 10;
const PARAMS_PER_MILLION_U64: u64 = 1_000_000;
const PARAM_TO_4BIT_MB_NUM: u64 = 55;
const PARAM_TO_4BIT_MB_DENOM: u64 = 100;
const TENTHS_ROUND_SCALE: f32 = 10.0;
const MIB_PER_GIB_F64: f64 = 1_024.0;
const TWO_POW_16_F32: f32 = 65_536.0;
const TWO_POW_32_F64: f64 = 4_294_967_296.0;
const SUB_UNIT_TOK_S_THRESHOLD: f32 = 1.0;

#[cfg(any(test, all(not(target_arch = "wasm32"), target_os = "linux")))]
const SYSFS_DRM_VRAM_REL_PATH: &str = "device/mem_info_vram_total";
#[cfg(all(not(target_arch = "wasm32"), target_os = "linux"))]
const SYSFS_DRM_DIR: &str = "/sys/class/drm";

/// Exact lossless conversion from `u64` to `f64` without precision-loss casts.
#[must_use]
pub(crate) fn u64_to_f64(value: u64) -> f64 {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = value.to_be_bytes();
    let hi = u32::from_be_bytes([b0, b1, b2, b3]);
    let lo = u32::from_be_bytes([b4, b5, b6, b7]);
    f64::from(hi).mul_add(TWO_POW_32_F64, f64::from(lo))
}

fn u64_mb_to_f32(mb: u64) -> f32 {
    let clamped = mb.min(u64::from(u32::MAX));
    let as_u32 = match u32::try_from(clamped) {
        Ok(v) => v,
        Err(err) => {
            tracing::debug!(error = %err, mb, "clamping MiB count to u32::MAX");
            u32::MAX
        }
    };
    let [b0, b1, b2, b3] = as_u32.to_be_bytes();
    let hi = u16::from_be_bytes([b0, b1]);
    let lo = u16::from_be_bytes([b2, b3]);
    f32::from(hi).mul_add(TWO_POW_16_F32, f32::from(lo))
}

/// Computes the resident memory footprint in MiB required for a model with `disk_mb` weights,
/// adding base runtime overhead (`512 MiB`) plus `15%` KV-cache and staging headroom.
#[must_use]
pub const fn dense_resident_ram_mb(disk_mb: u64) -> u64 {
    let kv_scratch_mb = disk_mb
        .saturating_mul(DENSE_KV_SCRATCH_OVERHEAD_NUM)
        .div_euclid(DENSE_KV_SCRATCH_OVERHEAD_DENOM);
    disk_mb
        .saturating_add(kv_scratch_mb)
        .saturating_add(RESIDENT_RAM_OVERHEAD_MB)
}

/// Computes the resident memory footprint in bytes required for a model with `disk_bytes` weights,
/// adding base runtime overhead (`512 MiB`) plus `15%` KV-cache and staging headroom.
#[must_use]
pub const fn dense_resident_ram_bytes(disk_bytes: u64) -> u64 {
    let kv_scratch_bytes = disk_bytes
        .saturating_mul(DENSE_KV_SCRATCH_OVERHEAD_NUM)
        .div_euclid(DENSE_KV_SCRATCH_OVERHEAD_DENOM);
    disk_bytes
        .saturating_add(kv_scratch_bytes)
        .saturating_add(DENSE_RESIDENT_OVERHEAD_BYTES)
}

/// Hardware memory and discrete-GPU VRAM profile used to calibrate [`DeviceFitSummary`] and
/// [`crate::ranking::OptimalRankContext`] (`L202`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareFitProfile {
    /// Usable host RAM budget in bytes (measured `MemAvailable`, explicit budget, or raw `MemTotal`).
    pub usable_ram_bytes: u64,
    /// Total installed physical host RAM in bytes.
    pub total_ram_bytes: u64,
    /// Dedicated discrete GPU VRAM in bytes, or `None` on unified-memory hosts.
    #[serde(default)]
    pub vram_bytes: Option<u64>,
    /// Number of cluster nodes contributing to `usable_ram_bytes` (`1` for a single device).
    pub cluster_node_count: u16,
}

impl HardwareFitProfile {
    /// Constructs a [`HardwareFitProfile`] with explicit usable RAM, total RAM, discrete VRAM, and node count.
    #[must_use]
    pub const fn new(
        usable_ram_bytes: u64,
        total_ram_bytes: u64,
        vram_bytes: Option<u64>,
        cluster_node_count: u16,
    ) -> Self {
        let normalized_nodes = if cluster_node_count == 0 {
            DEFAULT_CLUSTER_NODE_COUNT
        } else {
            cluster_node_count
        };
        let normalized_vram = match vram_bytes {
            Some(v) if v > 0 => Some(v),
            _ => None,
        };
        Self {
            usable_ram_bytes,
            total_ram_bytes: if total_ram_bytes > 0 {
                total_ram_bytes
            } else {
                usable_ram_bytes
            },
            vram_bytes: normalized_vram,
            cluster_node_count: normalized_nodes,
        }
    }

    /// Constructs a single-node unified-memory profile whose usable budget equals raw physical RAM.
    #[must_use]
    pub const fn unified_total_ram(total_ram_bytes: u64) -> Self {
        Self::new(
            total_ram_bytes,
            total_ram_bytes,
            None,
            DEFAULT_CLUSTER_NODE_COUNT,
        )
    }

    /// Probes the current host's physical RAM, `MemAvailable`, and Linux sysfs discrete GPU VRAM.
    #[must_use]
    pub fn probed_device() -> Self {
        let vram_bytes = probe_sysfs_vram_bytes();
        match flm_common::sys_mem::probe_host_memory() {
            Some(mem) if mem.total_bytes > 0 => {
                let usable = if mem.available_bytes > 0 {
                    mem.available_bytes.min(mem.total_bytes)
                } else {
                    mem.total_bytes
                };
                Self::new(
                    usable,
                    mem.total_bytes,
                    vram_bytes,
                    DEFAULT_CLUSTER_NODE_COUNT,
                )
            }
            _ => {
                let fallback =
                    DeviceFitSummary::DEFAULT_DEVICE_BUDGET_MB.saturating_mul(BYTES_PER_MIB_U64);
                Self::new(fallback, fallback, vram_bytes, DEFAULT_CLUSTER_NODE_COUNT)
            }
        }
    }

    /// Returns `true` when this is a single-node unified-memory mobile/edge host (`<= 16 GiB`)
    /// whose `usable_ram_bytes` has not already been discounted to measured `MemAvailable`.
    #[must_use]
    pub const fn needs_mobile_unified_os_reserve(&self) -> bool {
        self.cluster_node_count <= DEFAULT_CLUSTER_NODE_COUNT
            && self.vram_bytes.is_none()
            && self.total_ram_bytes > 0
            && self.total_ram_bytes <= MOBILE_UNIFIED_MAX_TOTAL_RAM_BYTES
            && self.usable_ram_bytes >= self.total_ram_bytes
    }

    /// Returns `true` for any single-node unified-memory host at or below `16 GiB` physical RAM.
    #[must_use]
    pub const fn is_mobile_unified_host(&self) -> bool {
        self.cluster_node_count <= DEFAULT_CLUSTER_NODE_COUNT
            && self.vram_bytes.is_none()
            && self.total_ram_bytes > 0
            && self.total_ram_bytes <= MOBILE_UNIFIED_MAX_TOTAL_RAM_BYTES
    }

    /// Effective usable RAM in bytes for dense model residency, deducting the `38%` mobile OS
    /// reserve when [`Self::needs_mobile_unified_os_reserve`] holds.
    #[must_use]
    pub const fn effective_dense_ram_bytes(&self) -> u64 {
        if self.needs_mobile_unified_os_reserve() {
            self.total_ram_bytes
                .saturating_mul(MOBILE_UNIFIED_USABLE_RAM_NUM)
                .div_euclid(MOBILE_UNIFIED_USABLE_RAM_DENOM)
        } else {
            self.usable_ram_bytes
        }
    }

    /// Effective usable RAM in MiB for dense model residency (floored at `MIN_DEVICE_BUDGET_MB`).
    #[must_use]
    pub const fn effective_dense_ram_mb(&self) -> u64 {
        let mb = self
            .effective_dense_ram_bytes()
            .div_euclid(BYTES_PER_MIB_U64);
        if mb < MIN_DEVICE_BUDGET_MB {
            MIN_DEVICE_BUDGET_MB
        } else {
            mb
        }
    }

    /// Returns `Some(vram_bytes)` when this single-node host has a small-VRAM discrete GPU
    /// (`0 < vram_bytes < total_ram_bytes / 2`) subject to `PCIe` GTT spillover cliffs.
    #[must_use]
    pub const fn small_discrete_vram_bytes(&self) -> Option<u64> {
        if self.cluster_node_count > DEFAULT_CLUSTER_NODE_COUNT {
            return None;
        }
        match self.vram_bytes {
            Some(vram)
                if vram > 0
                    && self.total_ram_bytes > 0
                    && vram
                        < self
                            .total_ram_bytes
                            .div_euclid(DISCRETE_VRAM_HOST_RAM_DIVISOR) =>
            {
                Some(vram)
            }
            _ => None,
        }
    }

    /// Small-VRAM discrete GPU capacity in MiB, when [`Self::small_discrete_vram_bytes`] applies.
    #[must_use]
    pub const fn small_discrete_vram_mb(&self) -> Option<u64> {
        match self.small_discrete_vram_bytes() {
            Some(bytes) => {
                let mb = bytes.div_euclid(BYTES_PER_MIB_U64);
                if mb > 0 { Some(mb) } else { None }
            }
            None => None,
        }
    }
}

/// Scans a Linux DRM sysfs directory (e.g. `/sys/class/drm`) for the largest non-zero discrete
/// GPU `device/mem_info_vram_total` byte count.
#[cfg(any(test, all(not(target_arch = "wasm32"), target_os = "linux")))]
#[must_use]
pub(crate) fn probe_sysfs_vram_bytes_from_dir(drm_dir: &Path) -> Option<u64> {
    let entries = match std::fs::read_dir(drm_dir) {
        Ok(rd) => rd,
        Err(err) => {
            tracing::trace!(path = %drm_dir.display(), error = %err, "sysfs drm directory unavailable");
            return None;
        }
    };
    let mut best_vram: Option<u64> = None;
    for entry_res in entries {
        let entry = match entry_res {
            Ok(e) => e,
            Err(err) => {
                tracing::trace!(error = %err, "failed iterating sysfs drm entry");
                continue;
            }
        };
        let vram_path = entry.path().join(SYSFS_DRM_VRAM_REL_PATH);
        let raw = match std::fs::read_to_string(&vram_path) {
            Ok(text) => text,
            Err(err) => {
                tracing::trace!(path = %vram_path.display(), error = %err, "sysfs vram file absent");
                continue;
            }
        };
        match raw.trim().parse::<u64>() {
            Ok(bytes) if bytes > 0 => {
                best_vram = Some(best_vram.map_or(bytes, |prev| prev.max(bytes)));
            }
            Ok(_) => {}
            Err(err) => {
                tracing::trace!(path = %vram_path.display(), error = %err, "malformed sysfs vram byte count");
            }
        }
    }
    best_vram
}

#[cfg(all(not(target_arch = "wasm32"), target_os = "linux"))]
fn probe_sysfs_vram_bytes() -> Option<u64> {
    probe_sysfs_vram_bytes_from_dir(Path::new(SYSFS_DRM_DIR))
}

#[cfg(not(all(not(target_arch = "wasm32"), target_os = "linux")))]
const fn probe_sysfs_vram_bytes() -> Option<u64> {
    None
}

/// Hardware RAM/VRAM execution fit estimate for a discovered Hub model (`L115.A.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "fit_class", rename_all = "snake_case")]
pub enum DeviceFitSummary {
    /// Model fits entirely in device RAM / VRAM (`Class A` resident dense or small MoE).
    ClassADenseResident {
        /// Required resident memory in MiB.
        required_ram_mb: u64,
        /// Estimated decode throughput in tokens/sec.
        estimated_tok_s: f32,
    },
    /// Sparse MoE model fits via `Class S` `SlotPool` expert streaming without full RAM residency.
    ClassSStreamedMoe {
        /// Resident `SlotPool` + shared attention footprint in MiB.
        slot_pool_mb: u64,
        /// Estimated decode throughput in tokens/sec.
        estimated_tok_s: f32,
    },
    /// Model exceeds the target device RAM/VRAM budget.
    ExceedsBudget {
        /// Estimated required memory in MiB.
        required_ram_mb: u64,
        /// Available device memory budget in MiB.
        budget_ram_mb: u64,
    },
}

/// Returns `true` when `repo_id` and `tags` identify a multi-file streamable `StrataPack`.
///
/// Matches `latent-moe`, `edge0` + `gguf`, or `Edge0/*` `StrataPack` quant suffixes, while
/// excluding single-file `.strata` archives.
#[must_use]
pub fn is_strata_pack_metadata(repo_id: &str, tags: &[String]) -> bool {
    let mut has_edge0_tag = false;
    let mut has_gguf_tag = false;
    for tag in tags {
        let lower = tag.trim().to_ascii_lowercase();
        if STRATA_PACK_TAGS.contains(&lower.as_str()) {
            return true;
        }
        if lower == TAG_EDGE0_LOWER {
            has_edge0_tag = true;
        } else if lower == TAG_GGUF_LOWER {
            has_gguf_tag = true;
        }
    }
    if has_edge0_tag && has_gguf_tag {
        return true;
    }
    let lower_repo = repo_id.trim().to_ascii_lowercase();
    lower_repo.starts_with(PREFIX_EDGE0_OWNER)
        && STRATA_EDGE0_REPO_MARKERS
            .iter()
            .any(|marker| lower_repo.contains(marker))
}

fn clamp_mb_to_u16(mb: u64, min_mb: u64, fallback_max: u16) -> u16 {
    let bounded = mb.clamp(min_mb, u64::from(fallback_max));
    match u16::try_from(bounded) {
        Ok(v) => v,
        Err(err) => {
            tracing::debug!(error = %err, mb, "clamping bandwidth estimate MiB to u16 bound");
            fallback_max
        }
    }
}

fn estimate_active_moe_bandwidth_mb(
    parameter_count: Option<u64>,
    disk_mb: u64,
    required_ram_mb: u64,
    active_params: u64,
) -> u64 {
    let active_weight_mb = if let Some(total_params) =
        parameter_count.filter(|&total| total > active_params)
        && disk_mb > 0
    {
        let scaled = u128::from(disk_mb)
            .saturating_mul(u128::from(active_params))
            .div_euclid(u128::from(total_params));
        match u64::try_from(scaled) {
            Ok(v) => v,
            Err(err) => {
                tracing::debug!(error = %err, "clamping active MoE weight MiB to disk_mb");
                disk_mb
            }
        }
    } else {
        active_params
            .div_euclid(PARAMS_PER_MILLION_U64)
            .saturating_mul(PARAM_TO_4BIT_MB_NUM)
            .div_euclid(PARAM_TO_4BIT_MB_DENOM)
    };
    active_weight_mb
        .saturating_add(RESIDENT_RAM_OVERHEAD_MB)
        .min(required_ram_mb)
}

fn estimate_discrete_gpu_resident_tok_s(
    required_ram_mb: u64,
    effective_bw_mb: u64,
    vram_mb: u64,
    is_moe: bool,
) -> f32 {
    if required_ram_mb <= vram_mb {
        let bw_f32 = u64_mb_to_f32(effective_bw_mb.max(MIN_BANDWIDTH_ESTIMATE_MB));
        return (RESIDENT_BANDWIDTH_NUMERATOR / bw_f32)
            .clamp(MIN_RESIDENT_TOK_S, MAX_RESIDENT_TOK_S);
    }

    let reserve_mb = DISCRETE_VRAM_RUNTIME_RESERVE_MB.min(vram_mb.div_euclid(4));
    let vram_usable_mb = vram_mb.saturating_sub(reserve_mb);
    let (vram_read_mb, gtt_read_mb) = if is_moe {
        let active_mb = effective_bw_mb.max(MIN_BANDWIDTH_ESTIMATE_MB);
        let spine_mb = active_mb
            .saturating_mul(SPINE_ACTIVE_VRAM_NUM)
            .div_euclid(SPINE_ACTIVE_VRAM_DENOM)
            .min(vram_usable_mb);
        let rem_vram = vram_usable_mb.saturating_sub(spine_mb);
        let rem_model = required_ram_mb.saturating_sub(spine_mb).max(1);
        let routed_active = active_mb.saturating_sub(spine_mb);
        let routed_vram = u64::try_from(
            u128::from(routed_active)
                .saturating_mul(u128::from(rem_vram.min(rem_model)))
                .div_euclid(u128::from(rem_model)),
        )
        .unwrap_or_else(|err| {
            tracing::debug!(error = %err, "clamping routed_vram MiB to routed_active");
            routed_active
        });
        let routed_gtt = routed_active.saturating_sub(routed_vram);
        (spine_mb.saturating_add(routed_vram), routed_gtt)
    } else {
        let vram_part = required_ram_mb.min(vram_usable_mb);
        let gtt_part = required_ram_mb.saturating_sub(vram_part);
        (vram_part, gtt_part)
    };

    let secs_per_tok = u64_mb_to_f32(vram_read_mb) / RESIDENT_BANDWIDTH_NUMERATOR
        + u64_mb_to_f32(gtt_read_mb) / DISCRETE_PCIE_GTT_BANDWIDTH_MIB_S;
    if secs_per_tok <= 0.0 || !secs_per_tok.is_finite() {
        return MAX_RESIDENT_TOK_S;
    }
    (1.0 / secs_per_tok).clamp(MIN_GTT_SPILLOVER_TOK_S, MAX_RESIDENT_TOK_S)
}

fn round_tenths(val: f32) -> f32 {
    (val * TENTHS_ROUND_SCALE).round() / TENTHS_ROUND_SCALE
}

fn resolve_disk_mb(parameter_count: Option<u64>, estimated_disk_bytes: Option<u64>) -> u64 {
    estimated_disk_bytes
        .map(|b| b.div_euclid(BYTES_PER_MIB_U64))
        .or_else(|| {
            parameter_count.map(|p| {
                p.div_euclid(PARAMS_PER_MILLION_U64)
                    .saturating_mul(PARAM_TO_4BIT_MB_NUM)
                    .div_euclid(PARAM_TO_4BIT_MB_DENOM)
            })
        })
        .unwrap_or(DEFAULT_UNKNOWN_DISK_MB)
}

fn detect_moe_signals(repo_id: &str, tags: &[String], is_strata_pack: bool) -> (bool, Option<u64>) {
    let lower_repo = repo_id.to_ascii_lowercase();
    let active_params =
        crate::search_wire::parse_active_param_token_from_text(repo_id).or_else(|| {
            tags.iter()
                .find_map(|t| crate::search_wire::parse_active_param_token_from_text(t))
        });
    let is_moe = is_strata_pack
        || active_params.is_some()
        || lower_repo.contains("moe")
        || lower_repo.contains("a3b")
        || lower_repo.contains("a4b")
        || lower_repo.contains("mixtral")
        || tags.iter().any(|t| {
            let lt = t.to_ascii_lowercase();
            lt.contains("moe") || lt.contains("qwen3_moe")
        });
    (is_moe, active_params)
}

fn compute_resident_tok_s(
    parameter_count: Option<u64>,
    disk_mb: u64,
    required_ram_mb: u64,
    active_params: Option<u64>,
    is_strata_pack: bool,
    is_moe: bool,
    profile: HardwareFitProfile,
) -> f32 {
    let effective_bw_mb = if is_moe {
        if let Some(active) = active_params {
            estimate_active_moe_bandwidth_mb(parameter_count, disk_mb, required_ram_mb, active)
        } else if is_strata_pack {
            STRATA_PACK_ACTIVE_BANDWIDTH_MB.min(required_ram_mb)
        } else {
            disk_mb
                .div_euclid(UNTAGGED_MOE_ACTIVE_DIVISOR)
                .saturating_add(RESIDENT_RAM_OVERHEAD_MB)
                .min(required_ram_mb)
        }
    } else {
        required_ram_mb
    };
    let tok_s = if let Some(vram_mb) = profile.small_discrete_vram_mb() {
        estimate_discrete_gpu_resident_tok_s(required_ram_mb, effective_bw_mb, vram_mb, is_moe)
    } else {
        let clamped_bw_mb = clamp_mb_to_u16(effective_bw_mb, MIN_BANDWIDTH_ESTIMATE_MB, u16::MAX);
        (RESIDENT_BANDWIDTH_NUMERATOR / f32::from(clamped_bw_mb))
            .clamp(MIN_RESIDENT_TOK_S, MAX_RESIDENT_TOK_S)
    };
    round_tenths(tok_s)
}

impl DeviceFitSummary {
    /// Default desktop/mobile reference budget in MiB (`8192` MiB = 8 GiB usable budget).
    pub const DEFAULT_DEVICE_BUDGET_MB: u64 = 8_192;

    /// Probes the current host's physical memory budget in MiB via [`flm_common::sys_mem::probe_host_memory`],
    /// falling back to [`Self::DEFAULT_DEVICE_BUDGET_MB`] only when OS probing is unavailable.
    #[must_use]
    pub fn probed_device_budget_mb() -> u64 {
        flm_common::sys_mem::probe_host_memory()
            .and_then(|mem| {
                let mb = mem.total_bytes.div_euclid(BYTES_PER_MIB_U64);
                (mb > 0).then_some(mb)
            })
            .unwrap_or(Self::DEFAULT_DEVICE_BUDGET_MB)
    }

    /// Probes the current host's full [`HardwareFitProfile`] (usable RAM, total RAM, and discrete VRAM).
    #[must_use]
    pub fn probed_hardware_profile() -> HardwareFitProfile {
        HardwareFitProfile::probed_device()
    }

    /// Infers a [`DeviceFitSummary`] from model parameter count, disk size, architecture, tags, and
    /// a unified RAM budget in MiB.
    #[must_use]
    pub fn estimate(
        parameter_count: Option<u64>,
        estimated_disk_bytes: Option<u64>,
        repo_id: &str,
        tags: &[String],
        device_budget_mb: u64,
    ) -> Self {
        let raw_bytes = device_budget_mb
            .max(MIN_DEVICE_BUDGET_MB)
            .saturating_mul(BYTES_PER_MIB_U64);
        Self::estimate_for_hardware(
            parameter_count,
            estimated_disk_bytes,
            repo_id,
            tags,
            HardwareFitProfile::unified_total_ram(raw_bytes),
        )
    }

    /// Infers a hardware-calibrated [`DeviceFitSummary`] against a full [`HardwareFitProfile`],
    /// accounting for mobile unified OS memory reserves and small-VRAM discrete GPU `PCIe` GTT cliffs.
    #[must_use]
    pub fn estimate_for_hardware(
        parameter_count: Option<u64>,
        estimated_disk_bytes: Option<u64>,
        repo_id: &str,
        tags: &[String],
        profile: HardwareFitProfile,
    ) -> Self {
        let raw_budget_mb = profile
            .usable_ram_bytes
            .div_euclid(BYTES_PER_MIB_U64)
            .max(MIN_DEVICE_BUDGET_MB);
        let dense_budget_mb = profile.effective_dense_ram_mb();
        let disk_mb = resolve_disk_mb(parameter_count, estimated_disk_bytes);
        let required_ram_mb = dense_resident_ram_mb(disk_mb);
        let is_strata_pack = is_strata_pack_metadata(repo_id, tags);
        let (is_moe, active_params) = detect_moe_signals(repo_id, tags, is_strata_pack);

        if required_ram_mb <= dense_budget_mb {
            let estimated_tok_s = compute_resident_tok_s(
                parameter_count,
                disk_mb,
                required_ram_mb,
                active_params,
                is_strata_pack,
                is_moe,
                profile,
            );
            Self::ClassADenseResident {
                required_ram_mb,
                estimated_tok_s,
            }
        } else if is_strata_pack {
            if raw_budget_mb >= STRATA_PACK_RESIDENT_MB {
                let resident_u16 = clamp_mb_to_u16(
                    STRATA_PACK_RESIDENT_MB,
                    STREAMED_MOE_MIN_SLOT_POOL_MB,
                    u16::MAX,
                );
                let tok_s = (STREAMED_BANDWIDTH_NUMERATOR / f32::from(resident_u16))
                    .clamp(MIN_STREAMED_TOK_S, MAX_STREAMED_TOK_S);
                Self::ClassSStreamedMoe {
                    slot_pool_mb: STRATA_PACK_RESIDENT_MB,
                    estimated_tok_s: round_tenths(tok_s),
                }
            } else {
                Self::ExceedsBudget {
                    required_ram_mb: STRATA_PACK_RESIDENT_MB,
                    budget_ram_mb: raw_budget_mb,
                }
            }
        } else if is_moe {
            let slot_pool_mb = required_ram_mb
                .div_euclid(STREAMED_MOE_RAM_DIVISOR)
                .clamp(STREAMED_MOE_MIN_SLOT_POOL_MB, STREAMED_MOE_MAX_SLOT_POOL_MB);
            let slot_pool_u16 = clamp_mb_to_u16(
                slot_pool_mb,
                STREAMED_MOE_MIN_SLOT_POOL_MB,
                STREAMED_MOE_MAX_SLOT_POOL_MB_U16,
            );
            let tok_s = (STREAMED_BANDWIDTH_NUMERATOR / f32::from(slot_pool_u16))
                .clamp(MIN_STREAMED_TOK_S, MAX_STREAMED_TOK_S);
            Self::ClassSStreamedMoe {
                slot_pool_mb,
                estimated_tok_s: round_tenths(tok_s),
            }
        } else {
            Self::ExceedsBudget {
                required_ram_mb,
                budget_ram_mb: dense_budget_mb,
            }
        }
    }

    /// Formats a compact human-readable badge for UI cards and CLI tables (`L115.A.2`).
    #[must_use]
    pub fn badge(&self) -> String {
        match self {
            Self::ClassADenseResident {
                estimated_tok_s, ..
            } => {
                if *estimated_tok_s < SUB_UNIT_TOK_S_THRESHOLD {
                    format!("Fits in RAM • ~{estimated_tok_s:.1} tok/s")
                } else {
                    format!("Fits in RAM • ~{estimated_tok_s:.0} tok/s")
                }
            }
            Self::ClassSStreamedMoe {
                slot_pool_mb,
                estimated_tok_s,
            } => {
                let slot_pool_u32 = match u32::try_from(*slot_pool_mb) {
                    Ok(v) => v,
                    Err(err) => {
                        tracing::debug!(error = %err, "slot_pool_mb overflow");
                        u32::MAX
                    }
                };
                let gb = f64::from(slot_pool_u32) / MIB_PER_GIB_F64;
                format!("Streams in {gb:.1} GB RAM • ~{estimated_tok_s:.0} tok/s")
            }
            Self::ExceedsBudget {
                required_ram_mb,
                budget_ram_mb,
            } => format!("Exceeds RAM ({required_ram_mb} MB > {budget_ram_mb} MB)"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB_4: u64 = 4 * BYTES_PER_GIB_U64;
    const GIB_12: u64 = 12 * BYTES_PER_GIB_U64;
    const GIB_250: u64 = 250 * BYTES_PER_GIB_U64;
    const MEASURED_AVAIL_7_4_GIB: u64 = 7_945_689_497; // ~7.4 GiB

    #[test]
    fn mobile_12gb_unified_os_reserve_rejects_oversized_dense_and_keeps_edge0_8b_and_moe() {
        let phone_undiscounted = HardwareFitProfile::unified_total_ram(GIB_12);
        assert!(phone_undiscounted.needs_mobile_unified_os_reserve());
        let usable_dense_mb = phone_undiscounted.effective_dense_ram_mb();
        assert!(
            (7_400..=7_900).contains(&usable_dense_mb),
            "expected ~7.4 GiB usable on 12 GiB phone, got {usable_dense_mb} MiB"
        );

        // 6.8 GB and 8.4 GB dense models must ExceedsBudget on a 12 GB phone.
        for (label, disk_bytes) in [("6.8GB", 6_800_000_000_u64), ("8.4GB", 8_400_000_000_u64)] {
            let fit = DeviceFitSummary::estimate_for_hardware(
                Some(12_000_000_000),
                Some(disk_bytes),
                "org/Dense-12B-4bit",
                &["qwen3".to_owned()],
                phone_undiscounted,
            );
            assert!(
                matches!(fit, DeviceFitSummary::ExceedsBudget { .. }),
                "{label} dense model on 12 GiB phone must ExceedsBudget, got {fit:?}"
            );
        }

        // <= 4.5 GB model like edge0-8b fits comfortably and runs fast.
        let fit_edge8 = DeviceFitSummary::estimate_for_hardware(
            Some(8_000_000_000),
            Some(4_510_000_000),
            "Edge0/Edge0-8B-A1B-preview",
            &["qwen3_moe".to_owned()],
            phone_undiscounted,
        );
        assert!(
            matches!(
                fit_edge8,
                DeviceFitSummary::ClassADenseResident {
                    estimated_tok_s, ..
                } if estimated_tok_s >= 40.0
            ),
            "edge0-8b (4.51 GB) must fit fast on 12 GiB phone, got {fit_edge8:?}"
        );

        // Sparse MoE (edge0-35b) and StrataPack (edge0-120b) stream cleanly.
        let fit_edge35 = DeviceFitSummary::estimate_for_hardware(
            Some(35_000_000_000),
            Some(19_250_000_000),
            "Edge0/Edge0-35B-A3B-preview",
            &["qwen3_moe".to_owned()],
            phone_undiscounted,
        );
        assert!(
            matches!(fit_edge35, DeviceFitSummary::ClassSStreamedMoe { .. }),
            "edge0-35b must stream on 12 GiB phone, got {fit_edge35:?}"
        );

        let fit_strata = DeviceFitSummary::estimate_for_hardware(
            Some(120_000_000_000),
            Some(56 * BYTES_PER_GIB_U64),
            "Edge0/Edge0-120B-q3k",
            &[
                "edge0".to_owned(),
                "gguf".to_owned(),
                "latent-moe".to_owned(),
            ],
            phone_undiscounted,
        );
        assert!(
            matches!(
                fit_strata,
                DeviceFitSummary::ClassSStreamedMoe {
                    slot_pool_mb: STRATA_PACK_RESIDENT_MB,
                    ..
                }
            ),
            "edge0-120b StrataPack must stream on 12 GiB phone, got {fit_strata:?}"
        );

        // Measured MemAvailable (< total_ram_bytes) must NOT be double-discounted!
        let phone_measured = HardwareFitProfile::new(
            MEASURED_AVAIL_7_4_GIB,
            GIB_12,
            None,
            DEFAULT_CLUSTER_NODE_COUNT,
        );
        assert!(!phone_measured.needs_mobile_unified_os_reserve());
        assert_eq!(
            phone_measured.effective_dense_ram_bytes(),
            MEASURED_AVAIL_7_4_GIB
        );
    }

    #[test]
    fn discrete_gpu_4gib_vram_pcie_gtt_cliff_penalizes_oversized_dense_vs_vram_and_sparse_moe() {
        let w6400 = HardwareFitProfile::new(GIB_250, GIB_250, Some(GIB_4), 1);
        assert_eq!(w6400.small_discrete_vram_bytes(), Some(GIB_4));
        assert!(!w6400.needs_mobile_unified_os_reserve());

        let tps_of = |fit: &DeviceFitSummary| -> f32 {
            match fit {
                DeviceFitSummary::ClassADenseResident {
                    estimated_tok_s, ..
                }
                | DeviceFitSummary::ClassSStreamedMoe {
                    estimated_tok_s, ..
                } => *estimated_tok_s,
                DeviceFitSummary::ExceedsBudget { .. } => 0.0,
            }
        };

        let fit_qwen2b = DeviceFitSummary::estimate_for_hardware(
            Some(2_000_000_000),
            Some(1_400_000_000),
            "mlx-community/Qwen3.5-2B-MLX-4bit",
            &["qwen3".to_owned()],
            w6400,
        );
        let fit_gemma_e2b = DeviceFitSummary::estimate_for_hardware(
            Some(2_600_000_000),
            Some(2_600_000_000),
            "mlx-community/gemma-4-e2b-it-4bit",
            &["gemma4".to_owned()],
            w6400,
        );
        let fit_edge8 = DeviceFitSummary::estimate_for_hardware(
            Some(8_000_000_000),
            Some(4_510_000_000),
            "Edge0/Edge0-8B-A1B-preview",
            &["qwen3_moe".to_owned()],
            w6400,
        );
        let fit_edge35 = DeviceFitSummary::estimate_for_hardware(
            Some(35_000_000_000),
            Some(19_250_000_000),
            "Edge0/Edge0-35B-A3B-preview",
            &["qwen3_moe".to_owned()],
            w6400,
        );
        let fit_edge120 = DeviceFitSummary::estimate_for_hardware(
            Some(120_000_000_000),
            Some(56 * BYTES_PER_GIB_U64),
            "Edge0/Edge0-120B-q3k",
            &[
                "edge0".to_owned(),
                "gguf".to_owned(),
                "latent-moe".to_owned(),
            ],
            w6400,
        );
        let fit_dense_14b = DeviceFitSummary::estimate_for_hardware(
            Some(14_000_000_000),
            Some(8_400_000_000),
            "Qwen/Qwen3-14B-4bit",
            &["qwen3".to_owned()],
            w6400,
        );
        let fit_dense_32b = DeviceFitSummary::estimate_for_hardware(
            Some(32_000_000_000),
            Some(18_500_000_000),
            "Qwen/Qwen3-32B-MLX-4bit",
            &["qwen3".to_owned()],
            w6400,
        );

        let t_qwen2b = tps_of(&fit_qwen2b);
        let t_gemma_e2b = tps_of(&fit_gemma_e2b);
        let t_edge8 = tps_of(&fit_edge8);
        let t_edge35 = tps_of(&fit_edge35);
        let t_edge120 = tps_of(&fit_edge120);
        let t_dense14 = tps_of(&fit_dense_14b);
        let t_dense32 = tps_of(&fit_dense_32b);

        assert!(t_qwen2b > 40.0, "qwen3.5-2b VRAM-resident tps={t_qwen2b}");
        assert!(
            t_gemma_e2b > 30.0,
            "gemma-4-e2b VRAM-resident tps={t_gemma_e2b}"
        );
        assert!(t_edge8 > 20.0, "edge0-8b sparse MoE tps={t_edge8}");
        assert!(
            t_edge35 > t_dense14 * 3.0 && t_edge35 > t_dense32 * 8.0,
            "edge0-35b ({t_edge35}) must beat GTT-spilled dense 14B ({t_dense14}) & 32B ({t_dense32})"
        );
        assert!(
            t_edge120 > t_dense32 * 8.0,
            "edge0-120b Strata ({t_edge120}) must beat GTT-spilled dense 32B ({t_dense32})"
        );
        assert!(
            t_dense32 < 1.0,
            "32B dense over 4 GiB PCIe GTT must be < 1 tok/s, got {t_dense32}"
        );
        assert!(
            fit_dense_32b.badge().contains("0."),
            "sub-1 tok/s badge must not round to ~0 tok/s: {}",
            fit_dense_32b.badge()
        );
    }

    #[test]
    fn sysfs_vram_probe_picks_largest_nonzero_card() -> std::io::Result<()> {
        let dir = tempfile::tempdir()?;
        let card0_dev = dir.path().join("card0/device");
        let card1_dev = dir.path().join("card1/device");
        std::fs::create_dir_all(&card0_dev)?;
        std::fs::create_dir_all(&card1_dev)?;
        std::fs::write(card0_dev.join("mem_info_vram_total"), "536870912\n")?;
        std::fs::write(card1_dev.join("mem_info_vram_total"), "4278190080\n")?;
        assert_eq!(
            probe_sysfs_vram_bytes_from_dir(dir.path()),
            Some(4_278_190_080)
        );
        Ok(())
    }
}
