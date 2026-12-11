//! Typed `wgpu` compute device initialization and [`WgpuShaderBoundsPolicy`] resolution for
//! `flm-cli` (`L192.B`, closing `L188.M(a)`).

#![forbid(unsafe_code)]

use std::{
    path::PathBuf,
    sync::{Arc, RwLock},
};

use flm_common::{Error, Result};
use flm_config::{ConfigLoader, WgpuShaderBoundsConfig};
use gpu_compute::{
    ComputeDevice, WgpuShaderBoundsPolicy, resolve_wgpu_shader_bounds_policy,
    vulkan::Context,
    wgpu::{WgpuDevice, WgpuDeviceOptions},
};

/// Canonical long CLI flag enabling trusted first-party shader compilation on native `wgpu`.
pub const FLAG_WGPU_TRUSTED_SHADERS: &str = "--wgpu-trusted-shaders";

static CLI_WGPU_TRUSTED_SHADERS: RwLock<Option<bool>> = RwLock::new(None);
static CLI_KV_PRECISION: RwLock<Option<flm_common::KvPrecision>> = RwLock::new(None);
static CLI_SPARSE_KV_MODE: RwLock<Option<flm_common::SparseKvMode>> = RwLock::new(None);

/// Records or clears the active `--kv-precision` CLI override (`Track L197.B-2`).
pub fn set_cli_kv_precision_override(precision: Option<flm_common::KvPrecision>) {
    match CLI_KV_PRECISION.write() {
        Ok(mut guard) => *guard = precision,
        Err(poisoned) => *poisoned.into_inner() = precision,
    }
}

/// Returns the active `--kv-precision` CLI override, if any.
#[must_use]
pub fn cli_kv_precision_override() -> Option<flm_common::KvPrecision> {
    match CLI_KV_PRECISION.read() {
        Ok(guard) => *guard,
        Err(poisoned) => *poisoned.into_inner(),
    }
}

/// Records or clears the active `--sparse-kv` CLI override (`Track L197.B-2`).
pub fn set_cli_sparse_kv_mode_override(mode: Option<flm_common::SparseKvMode>) {
    match CLI_SPARSE_KV_MODE.write() {
        Ok(mut guard) => *guard = mode,
        Err(poisoned) => *poisoned.into_inner() = mode,
    }
}

/// Returns the active `--sparse-kv` CLI override, if any.
#[must_use]
pub fn cli_sparse_kv_mode_override() -> Option<flm_common::SparseKvMode> {
    match CLI_SPARSE_KV_MODE.read() {
        Ok(guard) => *guard,
        Err(poisoned) => *poisoned.into_inner(),
    }
}

/// Applies configured `[engine]` KV precision / sparse KV settings and CLI overrides onto `policy`.
pub fn apply_cli_kv_policy_overrides(policy: &mut flm_common::policy::ExecutionPolicy) {
    let loader = match std::env::current_dir() {
        Ok(dir) => ConfigLoader::new().with_workdir(&dir),
        Err(err) => {
            tracing::debug!(error = %err, "current_dir unavailable when loading engine KV config");
            ConfigLoader::new()
        }
    };
    match loader.load() {
        Ok(resolved) => {
            if let Some(cfg_kv) = resolved.config.engine.kv_cache_type {
                policy.quant.kv = cfg_kv.into();
            }
            policy.quant.sparse_kv = resolved.config.engine.sparse_kv.into();
        }
        Err(err) => {
            tracing::debug!(error = %err, "ConfigLoader skipped when resolving engine KV config");
        }
    }
    if let Some(cli_kv) = cli_kv_precision_override() {
        policy.quant.kv = cli_kv;
    }
    if let Some(cli_sparse) = cli_sparse_kv_mode_override() {
        policy.quant.sparse_kv.mode = cli_sparse;
    }
}

/// Records or clears the active `--wgpu-trusted-shaders` CLI flag override.
pub fn set_cli_wgpu_trusted_shaders_override(enabled: Option<bool>) {
    match CLI_WGPU_TRUSTED_SHADERS.write() {
        Ok(mut guard) => *guard = enabled,
        Err(poisoned) => *poisoned.into_inner() = enabled,
    }
}

/// Returns the explicitly recorded `--wgpu-trusted-shaders` override, if any.
#[must_use]
pub fn cli_wgpu_trusted_shaders_override() -> Option<bool> {
    match CLI_WGPU_TRUSTED_SHADERS.read() {
        Ok(guard) => *guard,
        Err(poisoned) => *poisoned.into_inner(),
    }
}

/// Maps `[engine].wgpu_shader_bounds` and the CLI `--wgpu-trusted-shaders` flag into the
/// programmatic [`WgpuShaderBoundsPolicy`] prior to environment override resolution.
#[must_use]
pub const fn resolve_cli_wgpu_shader_bounds_policy(
    config_policy: WgpuShaderBoundsConfig,
    cli_trusted_flag: bool,
) -> WgpuShaderBoundsPolicy {
    if cli_trusted_flag {
        return WgpuShaderBoundsPolicy::Trusted;
    }
    match config_policy {
        WgpuShaderBoundsConfig::Checked => WgpuShaderBoundsPolicy::Checked,
        WgpuShaderBoundsConfig::Trusted => WgpuShaderBoundsPolicy::Trusted,
    }
}

fn load_configured_wgpu_shader_bounds() -> WgpuShaderBoundsConfig {
    let cwd = match std::env::current_dir() {
        Ok(dir) => dir,
        Err(err) => {
            tracing::debug!(error = %err, "current_dir unavailable when loading wgpu_shader_bounds");
            PathBuf::from(".")
        }
    };
    match ConfigLoader::new().with_workdir(&cwd).load() {
        Ok(resolved) => resolved.config.engine.wgpu_shader_bounds,
        Err(err) => {
            let fallback = WgpuShaderBoundsConfig::default_for_native_platform();
            tracing::debug!(
                error = %err,
                %fallback,
                "ConfigLoader failed when resolving engine.wgpu_shader_bounds; using native platform default"
            );
            fallback
        }
    }
}

/// Resolves the effective [`WgpuShaderBoundsPolicy`] for CLI `wgpu` context creation across
/// `[engine].wgpu_shader_bounds` -> `--wgpu-trusted-shaders` -> `GPU_COMPUTE_WGPU_TRUSTED_SHADERS`.
#[must_use]
pub fn active_wgpu_shader_bounds_policy() -> WgpuShaderBoundsPolicy {
    let cli_flag = matches!(cli_wgpu_trusted_shaders_override(), Some(true));
    let config_policy = load_configured_wgpu_shader_bounds();
    let programmatic = resolve_cli_wgpu_shader_bounds_policy(config_policy, cli_flag);
    resolve_wgpu_shader_bounds_policy(programmatic)
}

/// Initializes a [`WgpuDevice`] with an explicit [`WgpuShaderBoundsPolicy`].
///
/// # Errors
/// Returns [`Error::Compute`] if WGPU adapter negotiation or device initialization fails.
pub fn init_wgpu_device_with_policy(
    policy: WgpuShaderBoundsPolicy,
) -> Result<Arc<dyn ComputeDevice>> {
    let options = WgpuDeviceOptions::default().with_shader_bounds_policy(policy);
    let dev = WgpuDevice::new_with_options(options)
        .map_err(|err| Error::Compute(format!("WGPU device creation failed: {err}")))?;
    Ok(Arc::new(dev))
}

/// Initializes a [`WgpuDevice`] honoring `[engine].wgpu_shader_bounds`, `--wgpu-trusted-shaders`,
/// and `GPU_COMPUTE_WGPU_TRUSTED_SHADERS`.
///
/// # Errors
/// Returns [`Error::Compute`] if WGPU adapter negotiation or device initialization fails.
pub fn init_wgpu_device() -> Result<Arc<dyn ComputeDevice>> {
    init_wgpu_device_with_policy(active_wgpu_shader_bounds_policy())
}

/// Executes the `Auto` hardware device cascade (`Vulkan -> Wgpu -> Cpu`), threading the resolved
/// [`WgpuShaderBoundsPolicy`] into the `Wgpu` candidate.
///
/// # Errors
/// Infallible under fallback to host SIMD CPU; returns `Ok` with the selected device.
pub fn init_auto_device() -> Result<Arc<dyn ComputeDevice>> {
    match Context::builder()
        .shader_bundle_blake3(flm_ops::shader_bundle_blake3())
        .build()
    {
        Ok(vk) => {
            let dev: Arc<dyn ComputeDevice> = Arc::new(vk);
            if !flm_engine::device::is_software_rasterizer(dev.as_ref()) {
                return Ok(dev);
            }
            tracing::info!(
                adapter = dev.name(),
                "Auto device cascade: Vulkan adapter is a software rasterizer; checking WebGPU or CPU SIMD"
            );
        }
        Err(err) => {
            tracing::debug!("Auto device cascade: Vulkan unavailable ({err}); trying WebGPU");
        }
    }
    match init_wgpu_device() {
        Ok(dev) => {
            if !flm_engine::device::is_software_rasterizer(dev.as_ref()) {
                return Ok(dev);
            }
            tracing::info!(
                adapter = dev.name(),
                "Auto device cascade: WebGPU adapter is a software rasterizer; preferring native SIMD CPU device"
            );
        }
        Err(err) => {
            tracing::debug!(
                "Auto device cascade: WebGPU unavailable ({err}); selecting CPU device"
            );
        }
    }
    Ok(flm_engine::device::create_cpu_device())
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;

    use flm_config::WgpuShaderBoundsConfig;
    use gpu_compute::{WgpuShaderBoundsPolicy, resolve_wgpu_shader_bounds_policy_with_env};

    use super::resolve_cli_wgpu_shader_bounds_policy;

    #[test]
    fn cli_flag_and_config_precedence_with_env_kill_switch() {
        assert_eq!(
            resolve_cli_wgpu_shader_bounds_policy(WgpuShaderBoundsConfig::Checked, false),
            WgpuShaderBoundsPolicy::Checked
        );
        assert_eq!(
            resolve_cli_wgpu_shader_bounds_policy(WgpuShaderBoundsConfig::Trusted, false),
            WgpuShaderBoundsPolicy::Trusted
        );
        // --wgpu-trusted-shaders overrides Checked config -> Trusted.
        let cli_promoted =
            resolve_cli_wgpu_shader_bounds_policy(WgpuShaderBoundsConfig::Checked, true);
        assert_eq!(cli_promoted, WgpuShaderBoundsPolicy::Trusted);
        // Emergency kill-switch GPU_COMPUTE_WGPU_TRUSTED_SHADERS=0 overrides back to Checked.
        assert_eq!(
            resolve_wgpu_shader_bounds_policy_with_env(cli_promoted, Some(OsStr::new("0"))),
            WgpuShaderBoundsPolicy::Checked
        );
        // Native Apple defaults to Trusted unless config explicitly selects Checked or env sets 0/false.
        let apple_default = resolve_cli_wgpu_shader_bounds_policy(
            WgpuShaderBoundsConfig::default_for_target(true, false),
            false,
        );
        assert_eq!(apple_default, WgpuShaderBoundsPolicy::Trusted);
        assert_eq!(
            resolve_wgpu_shader_bounds_policy_with_env(apple_default, Some(OsStr::new("false"))),
            WgpuShaderBoundsPolicy::Checked
        );
        assert_eq!(
            resolve_cli_wgpu_shader_bounds_policy(WgpuShaderBoundsConfig::Checked, false),
            WgpuShaderBoundsPolicy::Checked
        );
    }
}
