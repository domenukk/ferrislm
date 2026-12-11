// verification-level: V5
//! Acceptance test for Build-Time SPIR-V for Default & Subgroup Specializations (`Track L153.H.2` / `L169.B.2`).
//!
//! Asserts that:
//! 1. Embedded build-time SPIR-V is only substituted for the *exact* specialization requested
//!    (matched by expanded-source fingerprint), so device-specialized kernels (subgroup size,
//!    workgroup size) are never silently replaced by a different variant.
//! 2. Even with an empty `FLM_SPIRV_CACHE_DIR` (cold disk cache), `KernelRegistry::new(device)`
//!    across `SUBGROUP: false` and `subgroup_size ∈ {16, 32, 64}` (`SUBGROUP: true`) across all
//!    `GpuArchitecture` tuning presets incurs `0` runtime Naga WGSL-to-SPIR-V invocations and `0`
//!    embedded SPIR-V lookup misses.
//! 3. Gate R: disabling embedded SPIR-V (with a cold disk cache) forces runtime Naga compiles.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex, atomic::Ordering};

use flm_common::DType;
use flm_ops::{
    GATE_R_DISABLE_EMBEDDED_SPIRV, KernelRegistry, embedded_spirv::is_embedded_spirv_enabled,
};
use gpu_compute::{
    ComputeDevice, DeviceCaps, SubgroupSupport,
    buffer::{BufferDesc, DeviceBuffer},
    caps::GpuArchitecture,
    device::BackendKind,
    error::DeviceError,
    kernel::{ComputeKernel, KernelSpec},
    recorder::CommandRecorder,
    reflect::{reset_runtime_naga_invocations_total, runtime_naga_invocations_total},
    vulkan::Context,
};

static TEST_MUTEX: Mutex<()> = Mutex::new(());

#[derive(Debug)]
struct CapsOverrideVulkanDevice {
    inner: Arc<dyn ComputeDevice>,
    caps: DeviceCaps,
}

impl ComputeDevice for CapsOverrideVulkanDevice {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn backend_kind(&self) -> BackendKind {
        self.inner.backend_kind()
    }

    fn supports_spirv(&self) -> bool {
        true
    }

    fn name(&self) -> &str {
        self.inner.name()
    }

    fn caps(&self) -> &DeviceCaps {
        &self.caps
    }

    fn target_dialect(&self) -> wgsl_tmpl::TargetDialect {
        wgsl_tmpl::TargetDialect::Vulkan
    }

    fn alloc(&self, desc: &BufferDesc) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        self.inner.alloc(desc)
    }

    fn compile(&self, spec: &KernelSpec<'_>) -> Result<Arc<dyn ComputeKernel>, DeviceError> {
        self.inner.compile(spec)
    }

    fn compile_count(&self) -> usize {
        self.inner.compile_count()
    }

    fn recorder(&self) -> Result<Box<dyn CommandRecorder>, DeviceError> {
        self.inner.recorder()
    }

    fn enqueue_read(
        &self,
        buffer: &dyn DeviceBuffer,
        offset: usize,
        len: usize,
    ) -> Result<gpu_compute::ReadbackTicket, DeviceError> {
        self.inner.enqueue_read(buffer, offset, len)
    }

    fn poll_read(
        &self,
        ticket: gpu_compute::ReadbackTicket,
    ) -> Result<Option<Vec<u8>>, DeviceError> {
        self.inner.poll_read(ticket)
    }
}

fn fresh_cache_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("flm_spirv_cache_{tag}_{}", std::process::id()));
    if dir.exists()
        && let Err(err) = std::fs::remove_dir_all(&dir)
    {
        tracing::debug!(?dir, error = %err, "failed to clean pre-existing temp spirv cache dir");
    }
    dir
}

fn clean_cache_dir(dir: &std::path::Path) {
    if dir.exists()
        && let Err(err) = std::fs::remove_dir_all(dir)
    {
        tracing::debug!(?dir, error = %err, "failed to remove temp spirv cache dir");
    }
}

fn subgroup_test_configs(
    base_device: &dyn ComputeDevice,
) -> Vec<(&'static str, GpuArchitecture, SubgroupSupport, bool)> {
    vec![
        (
            "host_native",
            base_device.caps().architecture,
            base_device.caps().subgroup,
            base_device.caps().supports_cooperative_matrix,
        ),
        (
            "unsupported_subgroup",
            GpuArchitecture::Generic,
            SubgroupSupport {
                subgroup_size: 1,
                supports_basic: false,
                supports_arithmetic: false,
            },
            false,
        ),
        (
            "apple_m_sg32",
            GpuArchitecture::AppleM,
            SubgroupSupport {
                subgroup_size: 32,
                supports_basic: true,
                supports_arithmetic: true,
            },
            false,
        ),
        (
            "nvidia_ampere_sg32_coop",
            GpuArchitecture::NvidiaAmpereOrNewer,
            SubgroupSupport {
                subgroup_size: 32,
                supports_basic: true,
                supports_arithmetic: true,
            },
            true,
        ),
        (
            "amd_rdna3_sg32",
            GpuArchitecture::AmdRdna3,
            SubgroupSupport {
                subgroup_size: 32,
                supports_basic: true,
                supports_arithmetic: true,
            },
            true,
        ),
        (
            "qualcomm_adreno_sg64",
            GpuArchitecture::Adreno,
            SubgroupSupport {
                subgroup_size: 64,
                supports_basic: true,
                supports_arithmetic: true,
            },
            false,
        ),
        (
            "amd_wave64_sg64_coop",
            GpuArchitecture::AmdRdna2,
            SubgroupSupport {
                subgroup_size: 64,
                supports_basic: true,
                supports_arithmetic: true,
            },
            true,
        ),
        (
            "arm_mali_sg16",
            GpuArchitecture::Mali,
            SubgroupSupport {
                subgroup_size: 16,
                supports_basic: true,
                supports_arithmetic: true,
            },
            false,
        ),
    ]
}

#[test]
fn test_registry_needs_zero_naga_compiles_on_cold_cache_across_subgroup_geometries()
-> Result<(), Box<dyn std::error::Error>> {
    let _lock = TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    GATE_R_DISABLE_EMBEDDED_SPIRV.store(false, Ordering::SeqCst);
    assert!(
        is_embedded_spirv_enabled(),
        "Embedded build-time SPIR-V must be active by default"
    );

    let Ok(ctx) = Context::new() else {
        return Ok(());
    };
    let base_device: Arc<dyn ComputeDevice> = Arc::new(ctx);

    for (label, arch, subgroup, coop_mat) in subgroup_test_configs(base_device.as_ref()) {
        let cache = fresh_cache_dir(label);
        gpu_compute::vulkan::spirv_cache::set_spirv_cache_dir(Some(cache.clone()));

        let mut caps = base_device.caps().clone();
        caps.architecture = arch;
        caps.kernel_tuning = arch.kernel_tuning();
        caps.subgroup = subgroup;
        caps.supports_cooperative_matrix = coop_mat;

        let dev: Arc<dyn ComputeDevice> = Arc::new(CapsOverrideVulkanDevice {
            inner: Arc::clone(&base_device),
            caps,
        });

        let (hits_before, misses_before) = flm_ops::embedded_spirv::embedded_spirv_lookup_stats();
        reset_runtime_naga_invocations_total();
        let registry = KernelRegistry::new(Arc::clone(&dev))?;
        let _kv_write_kernel =
            flm_ops::kernels::kv_precision::get_or_compile_kv_cache_write_f32_kernel(&dev)?;
        let naga_calls = runtime_naga_invocations_total();
        let (hits_after, misses_after) = flm_ops::embedded_spirv::embedded_spirv_lookup_stats();

        gpu_compute::vulkan::spirv_cache::set_spirv_cache_dir(None);
        clean_cache_dir(&cache);

        assert_eq!(registry.dtype, DType::F32);
        assert!(
            hits_after > hits_before,
            "[{label}] exact-fingerprint embedded SPIR-V must be used"
        );
        assert_eq!(
            misses_after,
            misses_before,
            "[{label}] KernelRegistry::new must have 0 embedded SPIR-V misses on cold cache, missed: {:?}",
            flm_ops::embedded_spirv::embedded_spirv_missed_kernels()
        );
        assert_eq!(
            naga_calls,
            0,
            "[{label}] KernelRegistry::new on cold cache must incur 0 runtime Naga compiles, got {naga_calls}; misses: {:?}",
            flm_ops::embedded_spirv::embedded_spirv_missed_kernels()
        );
    }

    Ok(())
}

#[test]
fn test_gate_r_disabling_embedded_spirv_triggers_runtime_naga_invocations() {
    let _lock = TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Ok(ctx) = Context::new() else {
        return;
    };
    let device = Arc::new(ctx);

    // Turn ON Gate R perturbation: disable embedded SPIR-V, with a cold disk cache.
    let cache = fresh_cache_dir("gate_r");
    gpu_compute::vulkan::spirv_cache::set_spirv_cache_dir(Some(cache.clone()));
    GATE_R_DISABLE_EMBEDDED_SPIRV.store(true, Ordering::SeqCst);
    reset_runtime_naga_invocations_total();

    let registry_res = KernelRegistry::new(device);
    let naga_calls = runtime_naga_invocations_total();

    // Reset immediately
    GATE_R_DISABLE_EMBEDDED_SPIRV.store(false, Ordering::SeqCst);
    gpu_compute::vulkan::spirv_cache::set_spirv_cache_dir(None);
    clean_cache_dir(&cache);

    assert!(
        registry_res.is_ok(),
        "Registry must build even with embedded SPIR-V disabled"
    );
    assert!(
        naga_calls > 0,
        "Gate R perturbation: with embedded SPIR-V disabled, runtime Naga invocations must be > 0 (got {naga_calls})"
    );
}

#[test]
fn test_wgpu_device_does_not_receive_spirv() -> Result<(), Box<dyn std::error::Error>> {
    let _lock = TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _serial = flm_testkit::gpu::serial_guard();
    GATE_R_DISABLE_EMBEDDED_SPIRV.store(false, Ordering::SeqCst);

    let Ok(wgpu_dev) = gpu_compute::wgpu::WgpuDevice::new() else {
        return Ok(());
    };
    assert!(
        !wgpu_dev.supports_spirv(),
        "WgpuDevice must not claim SPIR-V support"
    );

    let device = Arc::new(wgpu_dev);
    let registry = KernelRegistry::new(device)?;
    assert_eq!(registry.argmax.id(), flm_ops::registry::ID_ARGMAX);
    Ok(())
}
