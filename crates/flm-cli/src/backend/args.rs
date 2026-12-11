//! CLI argument parsing extensions for reasoning budgets (`L140.C.3`) and multi-device placement (`L140.A.2`).

#![forbid(unsafe_code)]

use std::sync::{Arc, RwLock};

use flm_common::Result;
pub use flm_config::schema::{EnginePlacementConfig, SplitMode};
use gpu_compute::ComputeDevice;

use crate::backend::BackendKind;

/// Long flag name for reasoning token budget (`--reasoning-budget`).
pub const REASONING_BUDGET_FLAG: &str = "--reasoning-budget";
/// Long flag name for multi-device partitioning mode (`--split-mode`).
pub const SPLIT_MODE_FLAG: &str = "--split-mode";
/// Long flag name for multi-device device indices (`--devices`).
pub const DEVICES_FLAG: &str = "--devices";
/// Long flag name for multi-device proportional tensor split weights (`--tensor-split`).
pub const TENSOR_SPLIT_FLAG: &str = "--tensor-split";

/// Delimiters used to parse comma-, colon-, or space-separated lists.
const LIST_DELIMITERS: [char; 3] = [',', ':', ' '];

/// Default maximum number of virtual CPU devices supported for multi-device execution (`L140.A.2`).
pub const DEFAULT_MAX_CPU_DEVICES: usize = 2;

/// Scanned command-line overrides for `[engine.placement]` (`L140.A.2`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CliPlacementFlags {
    /// Partitioning mode override (`--split-mode`).
    pub split_mode: Option<SplitMode>,
    /// Device indices override (`--devices`).
    pub devices: Option<Vec<usize>>,
    /// Proportional split weights override (`--tensor-split`).
    pub tensor_split: Option<Vec<f32>>,
}

static CURRENT_PLACEMENT_OVERRIDES: RwLock<Option<CliPlacementFlags>> = RwLock::new(None);
static LAST_PLACEMENT_PLAN: RwLock<Option<flm_engine::device::DevicePlacementPlan>> =
    RwLock::new(None);
static LAST_PLACEMENT_STAGES: RwLock<Vec<flm_engine::state_machine::step::Stage>> =
    RwLock::new(Vec::new());

/// Retrieve the last resolved [`flm_engine::device::DevicePlacementPlan`] (`L140.A.2`).
#[must_use]
pub fn last_placement_plan() -> Option<flm_engine::device::DevicePlacementPlan> {
    match LAST_PLACEMENT_PLAN.read() {
        Ok(guard) => guard.clone(),
        Err(poisoned) => poisoned.into_inner().clone(),
    }
}

/// Record the most recently resolved [`flm_engine::device::DevicePlacementPlan`] (`L140.A.2`).
pub fn record_last_placement_plan(plan: flm_engine::device::DevicePlacementPlan) {
    match LAST_PLACEMENT_PLAN.write() {
        Ok(mut guard) => *guard = Some(plan),
        Err(poisoned) => *poisoned.into_inner() = Some(plan),
    }
}

/// Retrieve the recorded stages from the last multi-device placement execution (`L140.A.2`).
#[must_use]
pub fn last_placement_stages() -> Vec<flm_engine::state_machine::step::Stage> {
    match LAST_PLACEMENT_STAGES.read() {
        Ok(guard) => guard.clone(),
        Err(poisoned) => poisoned.into_inner().clone(),
    }
}

/// Record stages into the process-wide placement execution trace (`L140.A.2`).
pub fn record_placement_stages(stages: &[flm_engine::state_machine::step::Stage]) {
    match LAST_PLACEMENT_STAGES.write() {
        Ok(mut guard) => guard.extend_from_slice(stages),
        Err(poisoned) => poisoned.into_inner().extend_from_slice(stages),
    }
}

/// Clear recorded placement stages (`L140.A.2`).
pub fn clear_placement_stages() {
    match LAST_PLACEMENT_STAGES.write() {
        Ok(mut guard) => guard.clear(),
        Err(poisoned) => poisoned.into_inner().clear(),
    }
}

/// Set thread-safe explicit placement overrides for testing or programmatic entry (`L140.A.2`).
pub fn set_cli_placement_overrides(overrides: Option<CliPlacementFlags>) {
    match CURRENT_PLACEMENT_OVERRIDES.write() {
        Ok(mut guard) => *guard = overrides,
        Err(poisoned) => *poisoned.into_inner() = overrides,
    }
}

/// Retrieve explicit placement overrides if set, or parse from process arguments (`L140.A.2`).
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if CLI arguments contain invalid placement options.
pub fn active_placement_overrides() -> Result<CliPlacementFlags> {
    let explicit = match CURRENT_PLACEMENT_OVERRIDES.read() {
        Ok(guard) => guard.clone(),
        Err(poisoned) => poisoned.into_inner().clone(),
    };
    match explicit {
        Some(flags) => Ok(flags),
        None => detect_placement_flags(),
    }
}

/// Detect `--split-mode`, `--devices`, and `--tensor-split` from `std::env::args()` (`L140.A.2`).
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if any flag contains invalid or unparseable values.
pub fn detect_placement_flags() -> Result<CliPlacementFlags> {
    let args: Vec<String> = std::env::args().collect();
    parse_placement_flags_from_slice(&args)
}

/// Parse placement flags from a slice of command-line argument strings (`L140.A.2`).
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if parsing fails.
pub fn parse_placement_flags_from_slice(args: &[String]) -> Result<CliPlacementFlags> {
    let mut flags = CliPlacementFlags::default();
    let mut i = 0usize;
    while let Some(arg) = args.get(i) {
        if arg == SPLIT_MODE_FLAG
            && let Some(next_arg) = args.get(i + 1)
        {
            let mode =
                SplitMode::parse(next_arg).map_err(|e| flm_common::Error::Config(e.to_string()))?;
            flags.split_mode = Some(mode);
            i += 2;
            continue;
        }
        if let Some(stripped) = arg.strip_prefix("--split-mode=") {
            let mode =
                SplitMode::parse(stripped).map_err(|e| flm_common::Error::Config(e.to_string()))?;
            flags.split_mode = Some(mode);
            i += 1;
            continue;
        }
        if arg == DEVICES_FLAG
            && let Some(next_arg) = args.get(i + 1)
        {
            let devs = parse_devices_arg(next_arg)?;
            flags.devices = Some(devs);
            i += 2;
            continue;
        }
        if let Some(stripped) = arg.strip_prefix("--devices=") {
            let devs = parse_devices_arg(stripped)?;
            flags.devices = Some(devs);
            i += 1;
            continue;
        }
        if arg == TENSOR_SPLIT_FLAG
            && let Some(next_arg) = args.get(i + 1)
        {
            let split = parse_tensor_split_arg(next_arg)?;
            flags.tensor_split = Some(split);
            i += 2;
            continue;
        }
        if let Some(stripped) = arg.strip_prefix("--tensor-split=") {
            let split = parse_tensor_split_arg(stripped)?;
            flags.tensor_split = Some(split);
            i += 1;
            continue;
        }
        i += 1;
    }
    Ok(flags)
}

fn parse_devices_arg(raw: &str) -> Result<Vec<usize>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(flm_common::Error::Config(
            "--devices specification cannot be empty".to_owned(),
        ));
    }
    let mut devices = Vec::new();
    for part in trimmed.split(LIST_DELIMITERS) {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let dev = p.parse::<usize>().map_err(|e| {
            flm_common::Error::Config(format!("invalid device index '{p}' in --devices: {e}"))
        })?;
        devices.push(dev);
    }
    if devices.is_empty() {
        return Err(flm_common::Error::Config(
            "--devices specification contains no device indices".to_owned(),
        ));
    }
    Ok(devices)
}

fn parse_tensor_split_arg(raw: &str) -> Result<Vec<f32>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(flm_common::Error::Config(
            "--tensor-split specification cannot be empty".to_owned(),
        ));
    }
    let mut weights = Vec::new();
    for part in trimmed.split(LIST_DELIMITERS) {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let w = p.parse::<f32>().map_err(|e| {
            flm_common::Error::Config(format!("invalid float '{p}' in --tensor-split: {e}"))
        })?;
        if !w.is_finite() || w < 0.0 {
            return Err(flm_common::Error::Config(format!(
                "--tensor-split weight must be finite and non-negative, got {w}"
            )));
        }
        weights.push(w);
    }
    if weights.is_empty() {
        return Err(flm_common::Error::Config(
            "--tensor-split specification contains no weights".to_owned(),
        ));
    }
    Ok(weights)
}

/// Apply parsed placement flags onto an existing [`EnginePlacementConfig`] (`L140.A.2`).
pub fn apply_placement_cli_overrides(
    placement: &mut EnginePlacementConfig,
    flags: &CliPlacementFlags,
) {
    if let Some(mode) = flags.split_mode {
        placement.split_mode = mode;
    }
    if let Some(ref devs) = flags.devices {
        placement.devices.clone_from(devs);
    }
    if let Some(ref split) = flags.tensor_split {
        placement.tensor_split.clone_from(split);
    }
}

/// Determine the number of available compute devices for the specified backend (`L140.A.2`).
#[must_use]
pub fn available_device_count(backend: BackendKind) -> usize {
    match backend {
        BackendKind::Vulkan => match gpu_compute::vulkan::Context::available_devices() {
            Ok(devs) => devs.len().max(1),
            Err(err) => {
                tracing::debug!(error = %err, "Failed querying available Vulkan devices");
                1
            }
        },
        BackendKind::Cpu | BackendKind::Auto => match std::env::var("FLM_AVAILABLE_DEVICES") {
            Ok(val) => match val.parse::<usize>() {
                Ok(parsed) => parsed.max(1),
                Err(err) => {
                    tracing::debug!(error = %err, "Failed parsing FLM_AVAILABLE_DEVICES");
                    DEFAULT_MAX_CPU_DEVICES
                }
            },
            Err(err) => {
                tracing::trace!(error = %err, "No FLM_AVAILABLE_DEVICES set");
                DEFAULT_MAX_CPU_DEVICES
            }
        },
        BackendKind::Wgpu => 1,
    }
}

/// Validate that every requested device index exists and is available on the backend (`L140.A.2`).
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if any listed device is missing or out of bounds.
pub fn validate_placement_devices(backend: BackendKind, devices: &[usize]) -> Result<()> {
    let available = available_device_count(backend);
    for &d in devices {
        if d >= available {
            return Err(flm_common::Error::Config(format!(
                "device index {d} is missing or unavailable: only {available} devices found for {backend:?}"
            )));
        }
    }
    Ok(())
}

/// Initialize compute device handles for all listed device indices (`L140.A.2`).
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if device validation or context creation fails.
pub fn init_placement_devices(
    backend: BackendKind,
    device_indices: &[usize],
) -> Result<Vec<Arc<dyn ComputeDevice>>> {
    validate_placement_devices(backend, device_indices)?;
    let mut devices = Vec::with_capacity(device_indices.len());
    for &idx in device_indices {
        let dev: Arc<dyn ComputeDevice> = match backend {
            BackendKind::Cpu => Arc::new(flm_ops::CpuDevice::new()),
            BackendKind::Auto => crate::backend::init_context(BackendKind::Auto)?,
            BackendKind::Vulkan => {
                let ctx = gpu_compute::vulkan::Context::builder()
                    .device_index(idx)
                    .build()
                    .map_err(|e| {
                        flm_common::Error::Compute(format!(
                            "failed to initialize Vulkan device {idx}: {e}"
                        ))
                    })?;
                Arc::new(ctx)
            }
            BackendKind::Wgpu => {
                return Err(flm_common::Error::Config(
                    "WGPU multi-device placement is not supported".to_owned(),
                ));
            }
        };
        devices.push(dev);
    }
    Ok(devices)
}

/// Build a [`flm_engine::device::DevicePlacementPlan`] for `num_layers` and placement configuration (`L140.A.2`).
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if partition weights are invalid or partitioning fails.
pub fn build_placement_plan(
    num_layers: usize,
    placement_cfg: &EnginePlacementConfig,
) -> Result<flm_engine::device::DevicePlacementPlan> {
    let mode = match placement_cfg.split_mode {
        SplitMode::None => flm_engine::device::SplitMode::None,
        SplitMode::Layer => flm_engine::device::SplitMode::Layer,
        SplitMode::Row => flm_engine::device::SplitMode::Row,
    };

    let dev_count = if !placement_cfg.devices.is_empty() {
        placement_cfg.devices.len()
    } else if !placement_cfg.tensor_split.is_empty() {
        placement_cfg.tensor_split.len()
    } else {
        1
    };

    if mode == flm_engine::device::SplitMode::None || dev_count <= 1 {
        let dev = match placement_cfg.devices.first() {
            Some(&d) => d,
            None => 0,
        };
        let plan = flm_engine::device::DevicePlacementPlan::single_device(num_layers, dev);
        record_last_placement_plan(plan.clone());
        return Ok(plan);
    }

    let weights: Vec<f64> = if placement_cfg.tensor_split.is_empty() {
        vec![1.0; dev_count]
    } else {
        placement_cfg
            .tensor_split
            .iter()
            .map(|&w| f64::from(w))
            .collect()
    };
    let plan = flm_engine::device::DevicePlacementPlan::from_weights(num_layers, mode, &weights)?;
    record_last_placement_plan(plan.clone());
    Ok(plan)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_placement_plan_respects_tensor_split_without_explicit_devices() {
        let cfg = EnginePlacementConfig {
            split_mode: SplitMode::Layer,
            devices: Vec::new(),
            tensor_split: vec![1.0, 3.0],
        };
        let plan = build_placement_plan(8, &cfg).expect("build placement plan");
        assert_eq!(plan.device_for_layer(0), Some(0));
        assert_eq!(plan.device_for_layer(1), Some(0));
        assert_eq!(plan.device_for_layer(2), Some(1));
        assert_eq!(plan.device_for_layer(7), Some(1));
    }
}
