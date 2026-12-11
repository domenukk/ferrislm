#![forbid(unsafe_code)]
//! Hardware tier auto-probe for first-run onboarding (`L84.I.2`).
//!
//! Detects host GPU/NPU name, available VRAM/RAM in MiB, and recommends
//! either `"edge0-8b-q4"` (Class R resident tier) or `"edge0-8b-streaming"`
//! (Class S weight-streaming tier).

use serde::{Deserialize, Serialize};

/// Minimum available VRAM (MiB) to recommend resident `edge0-8b-q4`.
pub const RESIDENT_VRAM_THRESHOLD_MIB: u64 = 8_192;

/// Minimum available system RAM (MiB) to recommend resident `edge0-8b-q4` on GPU hardware.
pub const RESIDENT_RAM_THRESHOLD_MIB: u64 = 12_288;

pub use crate::names::{
    BYTES_PER_KIB, BYTES_PER_MIB, COMPACT_4B_RAM_THRESHOLD_MIB, DEFAULT_ACCELERATOR_NAME,
    DEFAULT_CPU_MODEL, DEFAULT_FALLBACK_RAM_MIB, DEFAULT_FALLBACK_VRAM_MIB, HARDWARE_TIER_CPU_ONLY,
    HARDWARE_TIER_RESIDENT, HARDWARE_TIER_STREAMING, KIB_PER_MIB, PRESET_EDGE0_8B_Q4,
    PRESET_EDGE0_8B_STREAMING, PRESET_QWEN35_0_8B, PRESET_QWEN35_4B,
    STREAMING_8B_RAM_THRESHOLD_MIB, STREAMING_8B_VRAM_THRESHOLD_MIB,
};

/// Default logical CPU core count when OS parallelism probing is unavailable (`L150.E.2`).
pub const DEFAULT_CPU_CORES: u32 = 4;

/// Result of probing host GPU/NPU and memory capabilities (`L84.I.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareProbeResult {
    /// Detected GPU or NPU accelerator name.
    pub gpu_or_npu_name: String,
    /// Available VRAM in MiB (`0` if unified/shared memory or CPU-only).
    pub available_vram_mib: u64,
    /// Available system RAM in MiB.
    pub available_ram_mib: u64,
    /// Recommended model preset (`"edge0-8b-q4"`, `"edge0-8b-streaming"`, `"qwen3.5-4b"`, or `"qwen3.5-0.8b"`).
    pub recommended_model_preset: String,
    /// Hardware tier classification (`"class_r_resident"`, `"class_s_streaming"`, or `"cpu_only"`).
    pub hardware_tier: String,
}

#[flutter_rust_bridge::frb(ignore)]
fn is_software_or_cpu_only_adapter(normalized_name: &str, vram_budget_mib: u64) -> bool {
    let lower = normalized_name.to_ascii_lowercase();
    if lower == crate::names::ADAPTER_NAME_CPU_EXACT
        || crate::names::SOFTWARE_OR_CPU_ADAPTER_MARKERS
            .iter()
            .any(|marker| lower.contains(marker))
        || lower
            .split(|c: char| !c.is_ascii_alphanumeric())
            .any(|word| word == crate::names::SOFTWARE_ADAPTER_WORD_WARP)
    {
        return true;
    }
    vram_budget_mib == 0 && lower.starts_with(crate::names::ADAPTER_NAME_CPU_EXACT)
}

/// Computes a [`HardwareProbeResult`] for explicit accelerator and memory budgets (`L84.I.2`).
#[must_use]
pub fn probe_hardware_for_memory(
    gpu_or_npu_name: &str,
    vram_budget_mib: u64,
    system_ram_mib: u64,
) -> HardwareProbeResult {
    let normalized_name = if gpu_or_npu_name.trim().is_empty() {
        DEFAULT_ACCELERATOR_NAME.to_owned()
    } else {
        gpu_or_npu_name.trim().to_owned()
    };
    let is_cpu_or_sw = is_software_or_cpu_only_adapter(&normalized_name, vram_budget_mib);
    let effective_vram_mib = if is_cpu_or_sw { 0 } else { vram_budget_mib };
    let (recommended_model_preset, hardware_tier) = if is_cpu_or_sw {
        let preset = if system_ram_mib >= COMPACT_4B_RAM_THRESHOLD_MIB {
            PRESET_QWEN35_4B
        } else {
            PRESET_QWEN35_0_8B
        };
        (preset, HARDWARE_TIER_CPU_ONLY)
    } else if effective_vram_mib >= RESIDENT_VRAM_THRESHOLD_MIB
        || system_ram_mib >= RESIDENT_RAM_THRESHOLD_MIB
    {
        (PRESET_EDGE0_8B_Q4, HARDWARE_TIER_RESIDENT)
    } else if effective_vram_mib >= STREAMING_8B_VRAM_THRESHOLD_MIB
        || system_ram_mib >= STREAMING_8B_RAM_THRESHOLD_MIB
    {
        (PRESET_EDGE0_8B_STREAMING, HARDWARE_TIER_STREAMING)
    } else if system_ram_mib >= COMPACT_4B_RAM_THRESHOLD_MIB {
        (PRESET_QWEN35_4B, HARDWARE_TIER_STREAMING)
    } else {
        (PRESET_QWEN35_0_8B, HARDWARE_TIER_STREAMING)
    };
    HardwareProbeResult {
        gpu_or_npu_name: normalized_name,
        available_vram_mib: effective_vram_mib,
        available_ram_mib: system_ram_mib,
        recommended_model_preset: recommended_model_preset.to_owned(),
        hardware_tier: hardware_tier.to_owned(),
    }
}

static CACHED_HARDWARE_PROBE: std::sync::OnceLock<HardwareProbeResult> = std::sync::OnceLock::new();
static CACHED_CPU_MODEL: std::sync::OnceLock<String> = std::sync::OnceLock::new();
static CACHED_CPU_CORES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();

/// Probes the current host's GPU/NPU name, available VRAM/RAM, and recommended model preset (`L84.I.2`).
#[must_use]
pub fn probe_hardware() -> HardwareProbeResult {
    CACHED_HARDWARE_PROBE
        .get_or_init(|| {
            let system_ram_mib = detect_available_ram_mib().unwrap_or_else(|| {
                tracing::warn!("OS available RAM probe returned None during hardware_probe");
                0
            });
            let (gpu_name, vram_budget_mib) = detect_gpu_and_vram_mib(system_ram_mib);
            probe_hardware_for_memory(&gpu_name, vram_budget_mib, system_ram_mib)
        })
        .clone()
}

/// Returns the host hardware probe serialized as JSON (`L84.I.2`).
#[must_use]
pub fn probe_hardware_json() -> String {
    let result = probe_hardware();
    serde_json::to_string(&result).unwrap_or_else(|err| {
        tracing::warn!(error = %err, "failed serializing hardware probe result to JSON");
        String::new()
    })
}

fn detect_available_ram_mib() -> Option<u64> {
    let info = flm_common::sys_mem::probe_host_memory()?;
    let bytes = if info.available_bytes > 0 {
        info.available_bytes
    } else {
        info.total_bytes
    };
    (bytes > 0).then(|| bytes.div_euclid(BYTES_PER_MIB))
}

fn detect_sysfs_vram_mib() -> Option<u64> {
    if cfg!(target_os = "android") {
        return None;
    }
    let entries = match std::fs::read_dir("/sys/class/drm") {
        Ok(rd) => rd,
        Err(err) => {
            tracing::trace!("read_dir /sys/class/drm error: {err}");
            return None;
        }
    };
    for entry_res in entries {
        let entry = match entry_res {
            Ok(e) => e,
            Err(err) => {
                tracing::trace!("read_dir entry /sys/class/drm error: {err}");
                continue;
            }
        };
        let vram_path = entry.path().join("device/mem_info_vram_total");
        match std::fs::read_to_string(&vram_path) {
            Ok(raw) => match raw.trim().parse::<u64>() {
                Ok(bytes) if bytes > 0 => {
                    return Some(bytes.div_euclid(BYTES_PER_MIB));
                }
                Ok(_) => {}
                Err(err) => {
                    tracing::trace!("parse vram total error: {err}");
                }
            },
            Err(err) => {
                tracing::trace!("read vram sysfs error: {err}");
            }
        }
    }
    None
}

fn detect_gpu_and_vram_mib(_available_ram_mib: u64) -> (String, u64) {
    let sysfs_vram_mib = detect_sysfs_vram_mib();
    #[cfg(not(target_arch = "wasm32"))]
    match crate::mount::shared_compute_device() {
        Ok(dev) => {
            let is_sw = flm_engine::device::is_software_rasterizer(dev.as_ref());
            if let Some(vk) = dev.as_any().downcast_ref::<gpu_compute::vulkan::Context>() {
                let info = vk.device_info();
                let name = if info.name.trim().is_empty() {
                    DEFAULT_ACCELERATOR_NAME.to_owned()
                } else {
                    info.name.trim().to_owned()
                };
                let vram_mib = if is_sw {
                    0
                } else if let Some(vram) = sysfs_vram_mib {
                    vram
                } else if info.kind == gpu_compute::vulkan::DeviceKind::Discrete {
                    let heap_bytes: u64 = info
                        .memory_heaps
                        .iter()
                        .filter(|h| h.is_device_local)
                        .map(|h| h.size)
                        .sum();
                    heap_bytes.div_euclid(BYTES_PER_MIB)
                } else {
                    0
                };
                return (name, vram_mib);
            }
            let dev_name = dev.name().trim();
            let name = if dev_name.is_empty() {
                DEFAULT_ACCELERATOR_NAME.to_owned()
            } else {
                dev_name.to_owned()
            };
            // `wgpu` exposes only per-allocation `max_buffer_size` limits rather than physical
            // device-local VRAM; report `0` unless OS sysfs provided a real VRAM byte count.
            let vram_mib = if is_sw {
                0
            } else {
                sysfs_vram_mib.unwrap_or(0)
            };
            return (name, vram_mib);
        }
        Err(err) => {
            tracing::trace!(
                "shared_compute_device unavailable during detect_gpu_and_vram_mib: {err}"
            );
        }
    }
    if let Some(vram_mib) = sysfs_vram_mib {
        return (crate::names::DISCRETE_DRM_GPU_LABEL.to_owned(), vram_mib);
    }
    (DEFAULT_ACCELERATOR_NAME.to_owned(), 0)
}

/// Detects total and available physical system RAM in bytes (`L150.E.2`).
#[must_use]
pub fn detect_total_and_available_ram_bytes() -> (u64, u64) {
    if let Some(info) = flm_common::sys_mem::probe_host_memory() {
        let total = info.total_bytes.max(info.available_bytes);
        let avail = if info.available_bytes > 0 {
            info.available_bytes
        } else {
            total
        };
        if total > 0 {
            return (total, avail);
        }
    }
    tracing::warn!(
        "OS host memory discovery unavailable during detect_total_and_available_ram_bytes"
    );
    (0, 0)
}

/// Detects the host CPU model string (`L150.E.2`).
#[must_use]
pub fn detect_cpu_model() -> String {
    CACHED_CPU_MODEL
        .get_or_init(|| {
            let cpuinfo = match std::fs::read_to_string("/proc/cpuinfo") {
                Ok(content) => content,
                Err(err) => {
                    tracing::debug!(error = %err, "/proc/cpuinfo unavailable during CPU model probe");
                    return DEFAULT_CPU_MODEL.to_owned();
                }
            };
            for line in cpuinfo.lines() {
                if let Some((key, value)) = line.split_once(':') {
                    let key_trimmed = key.trim();
                    if key_trimmed == "model name"
                        || key_trimmed == "Hardware"
                        || key_trimmed == "Processor"
                    {
                        let model = value.trim();
                        if !model.is_empty() && !model.chars().all(|c| c.is_ascii_digit()) {
                            return model.to_owned();
                        }
                    }
                }
            }
            DEFAULT_CPU_MODEL.to_owned()
        })
        .clone()
}

/// Detects the logical CPU core count via [`std::thread::available_parallelism`] (`L150.E.2`).
#[must_use]
pub fn detect_cpu_cores() -> u32 {
    *CACHED_CPU_CORES.get_or_init(|| match std::thread::available_parallelism() {
        Ok(parallelism) => match u32::try_from(parallelism.get()) {
            Ok(cores) if cores > 0 => cores,
            Ok(_) => DEFAULT_CPU_CORES,
            Err(err) => {
                tracing::debug!(error = %err, "CPU core count exceeded u32; using fallback CPU core count");
                DEFAULT_CPU_CORES
            }
        },
        Err(err) => {
            tracing::debug!(error = %err, "available_parallelism unavailable; using fallback CPU core count");
            DEFAULT_CPU_CORES
        }
    })
}

/// Probes the current host hardware, returning [`HardwareProbeResult`] (`L84.I.2`).
#[must_use]
pub fn flm_ffi_probe_hardware() -> HardwareProbeResult {
    probe_hardware()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_probe_hardware_selects_q4_for_resident_and_streaming_for_low_memory() {
        let high = probe_hardware_for_memory("Apple M3 Max GPU", 24_576, 32_768);
        assert_eq!(high.recommended_model_preset, PRESET_EDGE0_8B_Q4);
        assert_eq!(high.hardware_tier, HARDWARE_TIER_RESIDENT);

        let mid_gpu = probe_hardware_for_memory("Adreno 740 Mobile GPU", 3_072, 6_144);
        assert_eq!(mid_gpu.recommended_model_preset, PRESET_EDGE0_8B_STREAMING);
        assert_eq!(mid_gpu.hardware_tier, HARDWARE_TIER_STREAMING);

        let small_gpu = probe_hardware_for_memory("Mali-G610 Mobile GPU", 1_024, 4_096);
        assert_eq!(small_gpu.recommended_model_preset, PRESET_QWEN35_4B);
        assert_eq!(small_gpu.hardware_tier, HARDWARE_TIER_STREAMING);

        let tiny_gpu = probe_hardware_for_memory("Mali-G57 Mobile GPU", 512, 2_048);
        assert_eq!(tiny_gpu.recommended_model_preset, PRESET_QWEN35_0_8B);
        assert_eq!(tiny_gpu.hardware_tier, HARDWARE_TIER_STREAMING);

        let sw_lavapipe =
            probe_hardware_for_memory("llvmpipe (LLVM 19.1.0, 256 bits)", 8_192, 32_768);
        assert_eq!(sw_lavapipe.hardware_tier, HARDWARE_TIER_CPU_ONLY);
        assert_eq!(sw_lavapipe.available_vram_mib, 0);
        assert_eq!(sw_lavapipe.recommended_model_preset, PRESET_QWEN35_4B);

        for sw_win in [
            "Microsoft Basic Render Driver",
            "Microsoft WARP",
            "D3D12 WARP Adapter",
        ] {
            let probed = probe_hardware_for_memory(sw_win, 4_096, 16_384);
            assert_eq!(probed.hardware_tier, HARDWARE_TIER_CPU_ONLY);
            assert_eq!(probed.available_vram_mib, 0);
            assert_eq!(probed.recommended_model_preset, PRESET_QWEN35_4B);
        }

        let low_ram_cpu_only = probe_hardware_for_memory("cpu", 0, 2_048);
        assert_eq!(low_ram_cpu_only.hardware_tier, HARDWARE_TIER_CPU_ONLY);
        assert_eq!(
            low_ram_cpu_only.recommended_model_preset,
            PRESET_QWEN35_0_8B
        );
    }

    #[test]
    fn test_flm_ffi_probe_hardware_returns_valid_payload() {
        let result = flm_ffi_probe_hardware();
        assert_ne!(result.gpu_or_npu_name, "");
        assert!(result.available_ram_mib > 0);
        assert!(matches!(
            result.recommended_model_preset.as_str(),
            PRESET_EDGE0_8B_Q4 | PRESET_EDGE0_8B_STREAMING | PRESET_QWEN35_4B | PRESET_QWEN35_0_8B
        ));
        assert!(matches!(
            result.hardware_tier.as_str(),
            HARDWARE_TIER_RESIDENT | HARDWARE_TIER_STREAMING | HARDWARE_TIER_CPU_ONLY
        ));
    }

    #[test]
    fn test_probe_hardware_json_roundtrip() {
        let json = probe_hardware_json();
        assert_ne!(json, "");
        let parsed: Result<HardwareProbeResult, _> = serde_json::from_str(&json);
        assert!(parsed.is_ok());
    }

    #[test]
    fn test_detect_total_and_available_ram_bytes_matches_sys_mem() {
        let (total_bytes, avail_bytes) = detect_total_and_available_ram_bytes();
        let host_mem = flm_common::sys_mem::probe_host_memory();
        assert!(host_mem.is_some());
        assert!(total_bytes > 0);
        assert!(avail_bytes > 0);
        assert!(avail_bytes <= total_bytes);
    }
}
