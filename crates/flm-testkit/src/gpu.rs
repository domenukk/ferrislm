//! GPU availability detection and test skipping helpers.

use std::sync::{
    Mutex, MutexGuard,
    atomic::{AtomicBool, Ordering},
};

static WARNED_NO_GPU: AtomicBool = AtomicBool::new(false);

/// Environment variable name to require GPU tests to fail rather than skip.
pub const ENV_REQUIRE_GPU: &str = "FLM_REQUIRE_GPU";

/// Environment variable name to enable tests requiring real model checkpoint weights.
pub const ENV_TEST_REAL_WEIGHTS: &str = "FLM_TEST_REAL_WEIGHTS";

/// Device name identifier for the host CPU reference device.
pub const DEVICE_NAME_CPU: &str = "cpu";

/// Device name identifier for the Vulkan compute device.
pub const DEVICE_NAME_VULKAN: &str = "vulkan";

/// Device name identifier for the WebGPU / WGPU compute device.
pub const DEVICE_NAME_WGPU: &str = "wgpu";

const ENV_VAL_ONE: &str = "1";
const ENV_VAL_TRUE: &str = "true";
const WARN_NO_VULKAN: &str =
    "[flm-testkit] Note: No Vulkan compute device available. Skipping GPU test.";

#[cfg(feature = "devices")]
const ERR_VULKAN_INIT_FAILED: &str =
    "Vulkan compute device initialization failed while FLM_REQUIRE_GPU is set";

#[cfg(feature = "devices")]
const ERR_WGPU_INIT_FAILED: &str =
    "WGPU compute device initialization failed while FLM_REQUIRE_GPU is set";

/// Process-wide lock for tests that build and tear down their own compute device.
static DEVICE_LIFECYCLE_LOCK: Mutex<()> = Mutex::new(());

/// Serialises tests that each create their own Vulkan or wgpu device.
///
/// Mesa Lavapipe's LLVM JIT is not safe against concurrent device lifecycles inside one
/// process: under full-workspace load, suites whose tests each build a device crash with
/// `SIGSEGV`, often only at process exit. Hold the guard for the whole test body. A
/// poisoned lock is recovered so one panicking test cannot cascade into its siblings.
pub fn serial_guard() -> MutexGuard<'static, ()> {
    DEVICE_LIFECYCLE_LOCK.lock().unwrap_or_else(|poison| {
        tracing::warn!(error = %poison, "DEVICE_LIFECYCLE_LOCK mutex poisoned; recovering inner guard");
        poison.into_inner()
    })
}

/// Whether the boolean environment flag `name` is set to `1` or `true`.
#[must_use]
pub(crate) fn env_flag_enabled(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v == ENV_VAL_ONE || v.eq_ignore_ascii_case(ENV_VAL_TRUE))
}

/// Messages of the Vulkan initialisation errors that mean "this host has no usable driver".
///
/// `ash` renders `VK_ERROR_INCOMPATIBLE_DRIVER` as prose, which is what a runner with the loader
/// but no installed ICD reports.
const VULKAN_ABSENT_REASONS: [&str; 5] = [
    "could not load the Vulkan loader",
    "no Vulkan physical device is available",
    "Unable to find a Vulkan driver",
    "ERROR_INCOMPATIBLE_DRIVER",
    "Vulkan feature is not enabled",
];

/// Whether `reason` says the host has no Vulkan loader, driver, or device, as opposed to a real
/// initialisation failure on a host that has one.
#[must_use]
pub fn is_vulkan_absent(reason: &str) -> bool {
    VULKAN_ABSENT_REASONS
        .iter()
        .any(|absent| reason.contains(absent))
}

/// Records that a Vulkan test is being skipped because device creation failed with `reason`.
///
/// # Panics
///
/// Panics if [`require_gpu_env`] is set, or if `reason` is anything but a missing driver.
pub fn skip_without_vulkan(reason: &str) {
    assert!(
        !require_gpu_env() && is_vulkan_absent(reason),
        "Vulkan compute device required ({ENV_REQUIRE_GPU}={}) failed: {reason}",
        require_gpu_env()
    );
    warn_gpu_skip(DEVICE_NAME_VULKAN, reason);
}

/// Checks if GPU tests should fail rather than skip when no device is available.
#[must_use]
pub fn require_gpu_env() -> bool {
    env_flag_enabled(ENV_REQUIRE_GPU)
}

/// Checks if tests using real model weights (e.g. multi-gigabyte safetensors) are explicitly enabled.
#[must_use]
pub fn real_weights_enabled() -> bool {
    env_flag_enabled(ENV_TEST_REAL_WEIGHTS)
}

/// Warn once if GPU is unavailable.
pub fn warn_no_gpu() {
    if !WARNED_NO_GPU.swap(true, Ordering::Relaxed) {
        tracing::warn!("{WARN_NO_VULKAN}");
    }
}

/// Report a skipped GPU backend with its concrete initialization failure reason (`L164.E.5`).
pub fn warn_gpu_skip(backend_name: &str, reason: &str) {
    tracing::warn!(
        backend = backend_name,
        reason = %reason,
        "[flm-testkit] Skipping unavailable GPU compute backend"
    );
}

/// A named compute device under test.
#[derive(Clone, Debug)]
pub struct TestDevice {
    /// Device identifier name (e.g. `"cpu"` or `"vulkan"`).
    pub name: &'static str,
    /// Underlying compute device instance.
    pub device: std::sync::Arc<dyn gpu_compute::device::ComputeDevice>,
}

/// Diagnostic record for a GPU backend that was skipped during `devices_under_test_with_skips` (`L164.E.5`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SkippedTestDevice {
    /// Device identifier name (e.g. `"vulkan"` or `"wgpu"`).
    pub name: &'static str,
    /// Initialization failure message explaining why the backend was skipped.
    pub reason: String,
}

/// Enumerates compute devices available for testing along with explicit skip diagnostics (`L164.E.5`).
///
/// # Panics
///
/// Panics if Vulkan or WGPU initialization fails and [`require_gpu_env`] is true.
#[cfg(feature = "devices")]
#[must_use]
pub fn devices_under_test_with_skips() -> (Vec<TestDevice>, Vec<SkippedTestDevice>) {
    let mut devices = Vec::with_capacity(3);
    let mut skipped = Vec::new();
    devices.push(TestDevice {
        name: DEVICE_NAME_CPU,
        device: std::sync::Arc::new(flm_ops::device::cpu::CpuDevice::new()),
    });

    match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => {
            devices.push(TestDevice {
                name: DEVICE_NAME_VULKAN,
                device: std::sync::Arc::new(ctx),
            });
        }
        Err(err) => {
            let reason = err.to_string();
            assert!(
                !require_gpu_env(),
                "{ERR_VULKAN_INIT_FAILED} ({ENV_REQUIRE_GPU}): {reason}"
            );
            warn_gpu_skip(DEVICE_NAME_VULKAN, &reason);
            skipped.push(SkippedTestDevice {
                name: DEVICE_NAME_VULKAN,
                reason,
            });
        }
    }

    match gpu_compute::wgpu::WgpuDevice::new() {
        Ok(wgpu_dev) => {
            devices.push(TestDevice {
                name: DEVICE_NAME_WGPU,
                device: std::sync::Arc::new(wgpu_dev),
            });
        }
        Err(err) => {
            let reason = err.to_string();
            assert!(
                !require_gpu_env(),
                "{ERR_WGPU_INIT_FAILED} ({ENV_REQUIRE_GPU}): {reason}"
            );
            warn_gpu_skip(DEVICE_NAME_WGPU, &reason);
            skipped.push(SkippedTestDevice {
                name: DEVICE_NAME_WGPU,
                reason,
            });
        }
    }

    (devices, skipped)
}

/// Enumerates compute devices available for testing.
///
/// Always includes the CPU reference device (`"cpu"`).
/// If a Vulkan compute device is available, it is also included (`"vulkan"`).
/// If a WGPU compute device is available, it is also included (`"wgpu"`).
///
/// # Panics
///
/// Panics if Vulkan or WGPU initialization fails and [`require_gpu_env`] is true.
#[cfg(feature = "devices")]
#[must_use]
pub fn devices_under_test() -> Vec<TestDevice> {
    devices_under_test_with_skips().0
}
