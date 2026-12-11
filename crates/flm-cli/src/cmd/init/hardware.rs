//! Dynamic GPU/VRAM/RAM capability probing, Flutter-aligned Class R / Class S tier fitness,
//! and multi-format checkpoint validation (`.safetensors`, `.gguf`, `model_spec.json`) for `flm init` (`L181.A`).

#![forbid(unsafe_code)]

use std::{fs, io::Read, path::Path};

use flm_agent::{MODEL_ID_EDGE0_8B, MODEL_ID_EDGE0_35B};
use flm_common::{Error, Result, constants::GIB, model_fitness::evaluate_model_fitness};
use gpu_compute::DeviceKindHint;
use serde::{Deserialize, Serialize};

use super::{
    CHECKPOINT_CONFIG_JSON, CHECKPOINT_MODEL_SPEC_JSON, CHECKPOINT_SHARDED_INDEX_JSON,
    CHECKPOINT_SINGLE_SAFETENSORS, DEFAULT_LOCAL_MODEL, FALLBACK_HOST_RAM_BYTES, GGUF_MAGIC_BYTES,
    HardwareCompatibilityBadge,
};
use crate::{backend::BackendKind, cmd::device::DesktopCliDeviceBridge};

/// Minimum discrete VRAM (`8 GiB`) matching Flutter's `RESIDENT_VRAM_THRESHOLD_MIB` (`Class R`).
pub const CLASS_R_RESIDENT_VRAM_BYTES: u64 = 8 * GIB;

/// Minimum available RAM (`12 GiB`) matching Flutter's `RESIDENT_RAM_THRESHOLD_MIB` (`Class R`).
pub const CLASS_R_RESIDENT_RAM_BYTES: u64 = 12 * GIB;

const EXT_GGUF: &str = "gguf";
const EXT_SAFETENSORS: &str = "safetensors";
const LINUX_DRM_SYSFS_DIR: &str = "/sys/class/drm";
const LINUX_DRM_VRAM_REL_PATH: &str = "device/mem_info_vram_total";
const NO_DISCRETE_VRAM_BYTES: u64 = 0;

/// Live or test-overridden host hardware capabilities used by `flm init` (`L181.A`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct InitHardwareCapabilities {
    /// Available host RAM in bytes.
    pub available_ram_bytes: u64,
    /// Available discrete GPU VRAM in bytes (`0` when CPU-only or unified memory without dedicated VRAM).
    pub available_vram_bytes: u64,
    /// True when a physical hardware GPU compute backend (`Vulkan` / `Metal` / `WebGPU`) is available.
    pub has_gpu_compute: bool,
    /// True when the accelerator shares unified memory with host RAM.
    pub unified_memory: bool,
}

impl InitHardwareCapabilities {
    /// Constructs deterministic capabilities from an explicit RAM override (`0` discrete VRAM).
    #[must_use]
    pub const fn from_ram_bytes(available_ram_bytes: u64) -> Self {
        Self {
            available_ram_bytes,
            available_vram_bytes: 0,
            has_gpu_compute: false,
            unified_memory: true,
        }
    }

    /// Effective memory budget in bytes for single-model fitness evaluation.
    #[must_use]
    pub const fn effective_memory_budget_bytes(&self) -> u64 {
        if self.has_gpu_compute && self.available_vram_bytes > self.available_ram_bytes {
            self.available_vram_bytes
        } else {
            self.available_ram_bytes
        }
    }

    /// Probes live host RAM, Linux DRM sysfs VRAM, and physical GPU compute capabilities.
    #[must_use]
    pub fn probe_host() -> Self {
        let bridge = DesktopCliDeviceBridge::new();
        let bridge_ram = match bridge.probe_available_ram_bytes() {
            Ok(bytes) if bytes > 0 => Some(bytes),
            Ok(_) => None,
            Err(err) => {
                tracing::trace!(error = %err, "DesktopCliDeviceBridge RAM probe returned error");
                None
            }
        };
        let available_ram_bytes = bridge_ram
            .or_else(|| {
                flm_common::sys_mem::probe_host_memory().map(|info| {
                    if info.available_bytes > 0 {
                        info.available_bytes
                    } else {
                        info.total_bytes
                    }
                })
            })
            .filter(|&b| b > 0)
            .unwrap_or(FALLBACK_HOST_RAM_BYTES);

        let sysfs_vram_bytes = probe_linux_sysfs_vram_bytes();
        match crate::backend::init_context(BackendKind::Auto) {
            Ok(dev) if !flm_engine::device::is_software_rasterizer(dev.as_ref()) => {
                if let Some(vk) = dev.as_any().downcast_ref::<gpu_compute::vulkan::Context>() {
                    let info = vk.device_info();
                    let is_discrete = info.kind == gpu_compute::vulkan::DeviceKind::Discrete;
                    let heap_vram: u64 = info
                        .memory_heaps
                        .iter()
                        .filter(|h| h.is_device_local)
                        .map(|h| h.size)
                        .sum();
                    let vram_bytes = if let Some(sysfs) = sysfs_vram_bytes {
                        sysfs
                    } else if is_discrete {
                        heap_vram
                    } else {
                        0
                    };
                    return Self {
                        available_ram_bytes,
                        available_vram_bytes: vram_bytes,
                        has_gpu_compute: true,
                        unified_memory: !is_discrete && vram_bytes == 0,
                    };
                }
                let kind_hint = dev.caps().kind_hint;
                let is_cpu = kind_hint == DeviceKindHint::Cpu;
                let is_discrete = kind_hint == DeviceKindHint::DiscreteGpu;
                let vram_bytes = sysfs_vram_bytes.unwrap_or_else(|| {
                    if is_discrete {
                        dev.caps().max_buffer_size
                    } else {
                        0
                    }
                });
                Self {
                    available_ram_bytes,
                    available_vram_bytes: vram_bytes,
                    has_gpu_compute: !is_cpu,
                    unified_memory: !is_discrete && vram_bytes == 0,
                }
            }
            Ok(sw_dev) => {
                tracing::debug!(
                    device = sw_dev.name(),
                    "Software rasterizer ignored during flm init hardware probe"
                );
                Self {
                    available_ram_bytes,
                    available_vram_bytes: sysfs_vram_bytes.unwrap_or(NO_DISCRETE_VRAM_BYTES),
                    has_gpu_compute: sysfs_vram_bytes.is_some(),
                    unified_memory: sysfs_vram_bytes.is_none(),
                }
            }
            Err(err) => {
                tracing::debug!(error = %err, "GPU context unavailable during flm init hardware probe");
                Self {
                    available_ram_bytes,
                    available_vram_bytes: sysfs_vram_bytes.unwrap_or(NO_DISCRETE_VRAM_BYTES),
                    has_gpu_compute: sysfs_vram_bytes.is_some(),
                    unified_memory: sysfs_vram_bytes.is_none(),
                }
            }
        }
    }
}

fn probe_linux_sysfs_vram_bytes() -> Option<u64> {
    if cfg!(target_os = "android") {
        return None;
    }
    let entries = match fs::read_dir(LINUX_DRM_SYSFS_DIR) {
        Ok(rd) => rd,
        Err(err) => {
            tracing::trace!(error = %err, "Linux DRM sysfs unavailable during flm init probe");
            return None;
        }
    };
    let mut best_vram = 0_u64;
    for entry_res in entries {
        let entry = match entry_res {
            Ok(e) => e,
            Err(err) => {
                tracing::trace!(error = %err, "Skipping unreadable /sys/class/drm entry");
                continue;
            }
        };
        let vram_path = entry.path().join(LINUX_DRM_VRAM_REL_PATH);
        match fs::read_to_string(&vram_path) {
            Ok(raw) => match raw.trim().parse::<u64>() {
                Ok(bytes) if bytes > best_vram => best_vram = bytes,
                Ok(_) => {}
                Err(err) => {
                    tracing::trace!(path = %vram_path.display(), error = %err, "Invalid mem_info_vram_total");
                }
            },
            Err(err) => {
                tracing::trace!(path = %vram_path.display(), error = %err, "mem_info_vram_total absent");
            }
        }
    }
    (best_vram > 0).then_some(best_vram)
}

fn select_constrained_fallback_model(effective_budget: u64) -> String {
    if evaluate_model_fitness(DEFAULT_LOCAL_MODEL, 0, None, effective_budget).can_load() {
        DEFAULT_LOCAL_MODEL.to_owned()
    } else if evaluate_model_fitness(
        flm_get::constants::SHORT_ALIAS_QWEN35_2B,
        0,
        None,
        effective_budget,
    )
    .can_load()
    {
        flm_get::constants::SHORT_ALIAS_QWEN35_2B.to_owned()
    } else {
        flm_get::constants::SHORT_ALIAS_QWEN35_0_8B.to_owned()
    }
}

/// Evaluates [`HardwareCompatibilityBadge`] and recommended tier from [`InitHardwareCapabilities`],
/// aligned with Flutter's `Class R` (`8 GiB` VRAM / `12 GiB` RAM) and [`evaluate_model_fitness`].
#[must_use]
pub fn evaluate_official_model_compatibility_for_hardware(
    caps: &InitHardwareCapabilities,
    preferred_model: Option<&str>,
) -> (HardwareCompatibilityBadge, String) {
    let effective_budget = caps.effective_memory_budget_bytes();
    let is_class_r_resident = (caps.has_gpu_compute
        && caps.available_vram_bytes >= CLASS_R_RESIDENT_VRAM_BYTES)
        || caps.available_ram_bytes >= CLASS_R_RESIDENT_RAM_BYTES;

    let fit_35b = evaluate_model_fitness(MODEL_ID_EDGE0_35B, 0, None, effective_budget);
    let fit_8b = evaluate_model_fitness(MODEL_ID_EDGE0_8B, 0, None, effective_budget);

    let badge = if effective_budget >= CLASS_R_RESIDENT_RAM_BYTES && fit_35b.can_load() {
        HardwareCompatibilityBadge::ReadyForEdge035BAnd8B
    } else if is_class_r_resident || fit_8b.can_load() {
        HardwareCompatibilityBadge::RecommendedEdge08B
    } else {
        HardwareCompatibilityBadge::LowMemoryConstrained
    };

    let selected = match preferred_model {
        Some(req) if req.eq_ignore_ascii_case(MODEL_ID_EDGE0_35B) => match badge {
            HardwareCompatibilityBadge::ReadyForEdge035BAnd8B => MODEL_ID_EDGE0_35B.to_owned(),
            HardwareCompatibilityBadge::RecommendedEdge08B => MODEL_ID_EDGE0_8B.to_owned(),
            HardwareCompatibilityBadge::LowMemoryConstrained => {
                select_constrained_fallback_model(effective_budget)
            }
        },
        Some(req) if req.eq_ignore_ascii_case(MODEL_ID_EDGE0_8B) => {
            if badge == HardwareCompatibilityBadge::LowMemoryConstrained {
                select_constrained_fallback_model(effective_budget)
            } else {
                MODEL_ID_EDGE0_8B.to_owned()
            }
        }
        Some(other) => other.to_owned(),
        None => match badge {
            HardwareCompatibilityBadge::ReadyForEdge035BAnd8B => MODEL_ID_EDGE0_35B.to_owned(),
            HardwareCompatibilityBadge::RecommendedEdge08B => MODEL_ID_EDGE0_8B.to_owned(),
            HardwareCompatibilityBadge::LowMemoryConstrained => {
                select_constrained_fallback_model(effective_budget)
            }
        },
    };

    (badge, selected)
}

fn verify_gguf_file_magic(file_path: &Path) -> Result<()> {
    let mut file = fs::File::open(file_path).map_err(|err| {
        Error::Config(format!(
            "failed opening GGUF checkpoint '{}': {err}",
            file_path.display()
        ))
    })?;
    let mut magic = [0_u8; 4];
    file.read_exact(&mut magic).map_err(|err| {
        Error::Config(format!(
            "GGUF checkpoint '{}' is truncated or unreadable: {err}",
            file_path.display()
        ))
    })?;
    if &magic != GGUF_MAGIC_BYTES {
        return Err(Error::Config(format!(
            "GGUF checkpoint '{}' has invalid header magic (expected 'GGUF')",
            file_path.display()
        )));
    }
    Ok(())
}

fn verify_non_empty_file(file_path: &Path, kind: &str) -> Result<()> {
    let meta = fs::metadata(file_path).map_err(|err| {
        Error::Config(format!(
            "failed reading {kind} metadata at '{}': {err}",
            file_path.display()
        ))
    })?;
    if meta.len() == 0 {
        return Err(Error::Config(format!(
            "{kind} file '{}' must not be empty",
            file_path.display()
        )));
    }
    Ok(())
}

fn verify_json_file(file_path: &Path, label: &str) -> Result<()> {
    let raw = fs::read_to_string(file_path).map_err(|err| {
        Error::Config(format!(
            "failed reading {label} '{}': {err}",
            file_path.display()
        ))
    })?;
    let val: serde_json::Value = serde_json::from_str(&raw).map_err(|err| {
        Error::Config(format!(
            "invalid JSON in {label} '{}': {err}",
            file_path.display()
        ))
    })?;
    if !val.is_object() {
        return Err(Error::Config(format!(
            "{label} '{}' must contain a JSON object",
            file_path.display()
        )));
    }
    Ok(())
}

fn has_valid_json_config_or_spec(dir: &Path) -> Result<bool> {
    let config_file = dir.join(CHECKPOINT_CONFIG_JSON);
    let spec_file = dir.join(CHECKPOINT_MODEL_SPEC_JSON);
    let has_config = if config_file.is_file() {
        verify_json_file(&config_file, CHECKPOINT_CONFIG_JSON)?;
        true
    } else {
        false
    };
    let has_spec = if spec_file.is_file() {
        verify_json_file(&spec_file, CHECKPOINT_MODEL_SPEC_JSON)?;
        true
    } else {
        false
    };
    Ok(has_config || has_spec)
}

/// Validates a local checkpoint directory or direct `.gguf` / `.safetensors` file (`Pathway 3`, `L181.A`).
///
/// Recognizes:
/// - Standalone `.gguf` files (verified via `"GGUF"` magic bytes) or directories containing `.gguf` files.
/// - Standalone `.safetensors` files whose parent directory contains valid `config.json` or `model_spec.json`.
/// - Checkpoint directories containing `config.json` or `model_spec.json` plus `model.safetensors`,
///   `model.safetensors.index.json`, or sharded `*.safetensors` weight files.
///
/// # Errors
/// Returns [`Error::Config`] if the path does not exist, lacks valid metadata/weights, or has malformed headers.
pub fn validate_local_checkpoint_path(path: &Path) -> Result<()> {
    if path.is_file() {
        let ext = path.extension().and_then(|e| e.to_str());
        if ext.is_some_and(|e| e.eq_ignore_ascii_case(EXT_GGUF)) {
            return verify_gguf_file_magic(path);
        }
        if ext.is_some_and(|e| e.eq_ignore_ascii_case(EXT_SAFETENSORS)) {
            verify_non_empty_file(path, EXT_SAFETENSORS)?;
            let parent = path.parent().ok_or_else(|| {
                Error::Config(format!(
                    "safetensors file '{}' has no parent directory containing '{}' or '{}'",
                    path.display(),
                    CHECKPOINT_CONFIG_JSON,
                    CHECKPOINT_MODEL_SPEC_JSON
                ))
            })?;
            if !has_valid_json_config_or_spec(parent)? {
                return Err(Error::Config(format!(
                    "parent directory '{}' of '{}' is missing required '{}' or '{}'",
                    parent.display(),
                    path.display(),
                    CHECKPOINT_CONFIG_JSON,
                    CHECKPOINT_MODEL_SPEC_JSON
                )));
            }
            return Ok(());
        }
        return Err(Error::Config(format!(
            "local checkpoint file '{}' must have a '.gguf' or '.safetensors' extension",
            path.display()
        )));
    }

    if !path.is_dir() {
        return Err(Error::Config(format!(
            "local checkpoint '{}' does not exist or is neither a directory nor a '.gguf'/'.safetensors' file",
            path.display()
        )));
    }

    let mut gguf_files = Vec::new();
    let mut safetensor_shards = Vec::new();
    let entries = fs::read_dir(path).map_err(|err| {
        Error::Config(format!(
            "failed reading local checkpoint directory '{}': {err}",
            path.display()
        ))
    })?;
    for entry_res in entries {
        let entry = entry_res.map_err(|err| {
            Error::Config(format!(
                "failed reading entry in checkpoint directory '{}': {err}",
                path.display()
            ))
        })?;
        let entry_path = entry.path();
        if !entry_path.is_file() {
            continue;
        }
        let ext = entry_path.extension().and_then(|e| e.to_str());
        if ext.is_some_and(|e| e.eq_ignore_ascii_case(EXT_GGUF)) {
            gguf_files.push(entry_path);
        } else if ext.is_some_and(|e| e.eq_ignore_ascii_case(EXT_SAFETENSORS)) {
            safetensor_shards.push(entry_path);
        }
    }

    if !gguf_files.is_empty() {
        for gguf in &gguf_files {
            verify_gguf_file_magic(gguf)?;
        }
        return Ok(());
    }

    if !has_valid_json_config_or_spec(path)? {
        return Err(Error::Config(format!(
            "local checkpoint directory '{}' is missing required '{}', '{}', or '.gguf' weights",
            path.display(),
            CHECKPOINT_CONFIG_JSON,
            CHECKPOINT_MODEL_SPEC_JSON
        )));
    }

    let single_safetensors = path.join(CHECKPOINT_SINGLE_SAFETENSORS);
    let sharded_index = path.join(CHECKPOINT_SHARDED_INDEX_JSON);
    if single_safetensors.is_file() {
        verify_non_empty_file(&single_safetensors, EXT_SAFETENSORS)?;
        return Ok(());
    }
    if sharded_index.is_file() {
        verify_json_file(&sharded_index, CHECKPOINT_SHARDED_INDEX_JSON)?;
        return Ok(());
    }
    if !safetensor_shards.is_empty() {
        for shard in &safetensor_shards {
            verify_non_empty_file(shard, EXT_SAFETENSORS)?;
        }
        return Ok(());
    }

    Err(Error::Config(format!(
        "local checkpoint directory '{}' must contain '{}', '{}', sharded '*.safetensors', or '*.gguf' weights",
        path.display(),
        CHECKPOINT_SINGLE_SAFETENSORS,
        CHECKPOINT_SHARDED_INDEX_JSON
    )))
}
