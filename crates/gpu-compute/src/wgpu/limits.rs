//! Hardware limits negotiation, floor enforcement, and device capabilities reporting.

use super::error::WgpuError;
pub use crate::caps::{
    GpuArchitecture, KernelTuning, MAX_EMULATED_PUSH_CONSTANT_SIZE, MIN_BUFFER_SIZE,
    MIN_COMPUTE_INVOCATIONS_PER_WORKGROUP, MIN_COMPUTE_WORKGROUP_STORAGE_SIZE,
    MIN_STORAGE_BUFFER_BINDING_SIZE, MIN_STORAGE_BUFFERS_PER_STAGE,
};
use crate::{DeviceCaps, DeviceKindHint, MailboxSupport, SubgroupSupport, UploadStrategy};

/// Validates that an adapter satisfies all WebGPU architectural floor constraints.
///
/// # Errors
///
/// Returns [`WgpuError::LimitsFloorNotMet`] if any floor limit is violated.
pub fn check_adapter_limit_floor(limits: &::wgpu::Limits) -> Result<(), WgpuError> {
    if limits.max_storage_buffers_per_shader_stage < MIN_STORAGE_BUFFERS_PER_STAGE {
        return Err(WgpuError::LimitsFloorNotMet {
            limit: "max_storage_buffers_per_shader_stage",
            required: u64::from(MIN_STORAGE_BUFFERS_PER_STAGE),
            actual: u64::from(limits.max_storage_buffers_per_shader_stage),
        });
    }

    if limits.max_buffer_size < MIN_BUFFER_SIZE {
        return Err(WgpuError::LimitsFloorNotMet {
            limit: "max_buffer_size",
            required: MIN_BUFFER_SIZE,
            actual: limits.max_buffer_size,
        });
    }

    if limits.max_storage_buffer_binding_size < MIN_STORAGE_BUFFER_BINDING_SIZE {
        return Err(WgpuError::LimitsFloorNotMet {
            limit: "max_storage_buffer_binding_size",
            required: MIN_STORAGE_BUFFER_BINDING_SIZE,
            actual: limits.max_storage_buffer_binding_size,
        });
    }

    if limits.max_compute_invocations_per_workgroup < MIN_COMPUTE_INVOCATIONS_PER_WORKGROUP {
        return Err(WgpuError::LimitsFloorNotMet {
            limit: "max_compute_invocations_per_workgroup",
            required: u64::from(MIN_COMPUTE_INVOCATIONS_PER_WORKGROUP),
            actual: u64::from(limits.max_compute_invocations_per_workgroup),
        });
    }

    if limits.max_compute_workgroup_storage_size < MIN_COMPUTE_WORKGROUP_STORAGE_SIZE {
        return Err(WgpuError::LimitsFloorNotMet {
            limit: "max_compute_workgroup_storage_size",
            required: u64::from(MIN_COMPUTE_WORKGROUP_STORAGE_SIZE),
            actual: u64::from(limits.max_compute_workgroup_storage_size),
        });
    }

    Ok(())
}

/// Default maximum single buffer size requested when not forcing downlevel limits (2 GiB).
pub const DEFAULT_MAX_BUFFER_SIZE: u64 = 2_147_483_648;

/// Maximum single buffer size when forcing WebGPU downlevel limits (256 MiB).
pub const DOWNLEVEL_MAX_BUFFER_SIZE: u64 = 268_435_456;

/// Maximum bind groups when forcing WebGPU downlevel limits.
pub const DOWNLEVEL_MAX_BIND_GROUPS: u32 = 4;

/// Builds requested device limits, either negotiating raised limits or enforcing downlevel defaults.
#[must_use]
pub fn build_required_limits(
    adapter_limits: &::wgpu::Limits,
    force_downlevel: bool,
) -> ::wgpu::Limits {
    if force_downlevel {
        let mut limits = ::wgpu::Limits::downlevel_defaults();
        limits.max_storage_buffers_per_shader_stage = MIN_STORAGE_BUFFERS_PER_STAGE;
        limits.max_compute_invocations_per_workgroup = MIN_COMPUTE_INVOCATIONS_PER_WORKGROUP;
        limits.max_compute_workgroup_storage_size = MIN_COMPUTE_WORKGROUP_STORAGE_SIZE;
        limits.max_storage_buffer_binding_size = MIN_STORAGE_BUFFER_BINDING_SIZE;
        limits.max_buffer_size = DOWNLEVEL_MAX_BUFFER_SIZE.min(adapter_limits.max_buffer_size);
        limits.max_bind_groups = DOWNLEVEL_MAX_BIND_GROUPS;
        limits
    } else {
        let mut limits = adapter_limits.clone();
        limits.max_buffer_size = adapter_limits.max_buffer_size.min(DEFAULT_MAX_BUFFER_SIZE);
        limits
    }
}

/// Minimum fixed hardware subgroup width recognized from `wgpu::AdapterInfo`.
const MIN_FIXED_SUBGROUP_SIZE: u32 = 4;
/// Maximum fixed hardware subgroup width recognized from `wgpu::AdapterInfo`.
const MAX_FIXED_SUBGROUP_SIZE: u32 = 128;
/// Dynamic runtime `@builtin(subgroup_size)` sentinel (`1` is power-of-two and `>= 1`).
const DYNAMIC_SUBGROUP_SIZE: u32 = 1;
/// Fixed hardware subgroup width on NVIDIA and Apple GPUs.
const FIXED_SUBGROUP_WIDTH_32: u32 = 32;
/// Fixed hardware subgroup width on ARM Mali GPUs.
const FIXED_SUBGROUP_WIDTH_16: u32 = 16;

/// Returns the subgroup width to report when `wgpu::Features::SUBGROUP` is granted (`L188.E`).
///
/// - Software/CPU adapters return `None` so subgroups remain disabled.
/// - Adapters whose hardware SIMD width is invariant (`subgroup_min_size == subgroup_max_size`,
///   or native NVIDIA / Apple / Mali) return `Some(fixed_width)`.
/// - Variable-width GPU adapters (`AmdRdna1/2/3`, `IntelXe2`, `Adreno`, `Generic`) and
///   `BrowserWebGpu` (`wasm32`) return `Some(1)` so `wgpu::Features::SUBGROUP` is requested
///   and every subgroup shader reads `@builtin(subgroup_size)` dynamically at runtime.
#[must_use]
pub fn wgpu_fixed_subgroup_size(info: &::wgpu::AdapterInfo) -> Option<u32> {
    if info.device_type == ::wgpu::DeviceType::Cpu {
        return None;
    }
    if info.subgroup_min_size == info.subgroup_max_size
        && info.subgroup_min_size >= MIN_FIXED_SUBGROUP_SIZE
        && info.subgroup_min_size <= MAX_FIXED_SUBGROUP_SIZE
        && info.subgroup_min_size.is_power_of_two()
    {
        return Some(info.subgroup_min_size);
    }
    if cfg!(target_arch = "wasm32") || info.backend == ::wgpu::Backend::BrowserWebGpu {
        return Some(DYNAMIC_SUBGROUP_SIZE);
    }
    match GpuArchitecture::derive(info.vendor, info.device, &info.name) {
        GpuArchitecture::NvidiaTuring
        | GpuArchitecture::NvidiaAmpereOrNewer
        | GpuArchitecture::AppleM => Some(FIXED_SUBGROUP_WIDTH_32),
        GpuArchitecture::Mali => Some(FIXED_SUBGROUP_WIDTH_16),
        GpuArchitecture::AmdRdna1
        | GpuArchitecture::AmdRdna2
        | GpuArchitecture::AmdRdna3
        | GpuArchitecture::IntelXe2
        | GpuArchitecture::Adreno
        | GpuArchitecture::Generic => Some(DYNAMIC_SUBGROUP_SIZE),
    }
}

/// Constructs [`DeviceCaps`] from granted device limits, features, and adapter metadata.
#[must_use]
pub fn build_device_caps(
    limits: &::wgpu::Limits,
    features: &::wgpu::Features,
    info: &::wgpu::AdapterInfo,
    force_disable_subgroups: bool,
) -> DeviceCaps {
    let subgroup = if !force_disable_subgroups
        && features.contains(::wgpu::Features::SUBGROUP)
        && let Some(subgroup_size) = wgpu_fixed_subgroup_size(info)
    {
        SubgroupSupport {
            subgroup_size,
            supports_basic: true,
            supports_arithmetic: true,
        }
    } else {
        SubgroupSupport {
            subgroup_size: DYNAMIC_SUBGROUP_SIZE,
            supports_basic: false,
            supports_arithmetic: false,
        }
    };

    let kind_hint = match info.device_type {
        ::wgpu::DeviceType::DiscreteGpu => DeviceKindHint::DiscreteGpu,
        ::wgpu::DeviceType::IntegratedGpu => DeviceKindHint::IntegratedGpu,
        ::wgpu::DeviceType::VirtualGpu => DeviceKindHint::VirtualGpu,
        ::wgpu::DeviceType::Cpu => DeviceKindHint::Cpu,
        ::wgpu::DeviceType::Other => DeviceKindHint::Other,
    };

    let max_workgroup_invocations = limits.max_compute_invocations_per_workgroup;

    DeviceCaps {
        subgroup,
        max_storage_buffer_range: limits.max_storage_buffer_binding_size,
        max_buffer_size: limits.max_buffer_size,
        min_storage_buffer_offset_alignment: u64::from(limits.min_storage_buffer_offset_alignment),
        max_bindings_per_dispatch: limits.max_storage_buffers_per_shader_stage,
        max_push_constant_size: MAX_EMULATED_PUSH_CONSTANT_SIZE,
        supports_f16: features.contains(::wgpu::Features::SHADER_F16),
        supports_timestamps: cfg!(not(target_arch = "wasm32"))
            && features.contains(::wgpu::Features::TIMESTAMP_QUERY),
        supports_cooperative_matrix: false,
        supports_cooperative_matrix2: false,
        supports_shader_bfloat16: false,
        supports_metal_objects: false,
        has_integer_dot_product: false,
        max_workgroup_invocations,
        supports_aliased_storage_bindings: false,
        upload_strategy: UploadStrategy::DirectUnified,
        kind_hint,
        mailbox_support: MailboxSupport::FenceFallback,
        vendor_id: info.vendor,
        device_id: info.device,
        driver_version: 0,
        architecture: GpuArchitecture::derive(info.vendor, info.device, &info.name),
        kernel_tuning: GpuArchitecture::derive(info.vendor, info.device, &info.name)
            .kernel_tuning(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn adapter_info(
        vendor: u32,
        device: u32,
        name: &str,
        device_type: ::wgpu::DeviceType,
        backend: ::wgpu::Backend,
        sg_min: u32,
        sg_max: u32,
    ) -> ::wgpu::AdapterInfo {
        ::wgpu::AdapterInfo {
            name: name.to_owned(),
            vendor,
            device,
            device_type,
            device_pci_bus_id: String::new(),
            driver: String::new(),
            driver_info: String::new(),
            backend,
            subgroup_min_size: sg_min,
            subgroup_max_size: sg_max,
            transient_saves_memory: Some(false),
            limit_bucket: None,
        }
    }

    #[test]
    fn test_l188e_wgpu_subgroup_size_enables_dynamic_and_fixed_gpus_but_skips_cpu() {
        let amd_rdna2 = adapter_info(
            0x1002,
            0x7422,
            "AMD Radeon PRO W6400",
            ::wgpu::DeviceType::DiscreteGpu,
            ::wgpu::Backend::Vulkan,
            32,
            64,
        );
        assert_eq!(wgpu_fixed_subgroup_size(&amd_rdna2), Some(1));
        let caps = build_device_caps(
            &::wgpu::Limits::default(),
            &::wgpu::Features::SUBGROUP,
            &amd_rdna2,
            false,
        );
        assert!(caps.subgroup.supports_basic && caps.subgroup.supports_arithmetic);
        assert_eq!(caps.subgroup.subgroup_size, 1);

        let browser_dynamic = adapter_info(
            0,
            0,
            "WebGPU Adapter",
            ::wgpu::DeviceType::Other,
            ::wgpu::Backend::BrowserWebGpu,
            4,
            128,
        );
        assert_eq!(wgpu_fixed_subgroup_size(&browser_dynamic), Some(1));

        let browser_fixed = adapter_info(
            0,
            0,
            "WebGPU Fixed32",
            ::wgpu::DeviceType::Other,
            ::wgpu::Backend::BrowserWebGpu,
            32,
            32,
        );
        assert_eq!(wgpu_fixed_subgroup_size(&browser_fixed), Some(32));

        let cpu = adapter_info(
            0x10005,
            0,
            "llvmpipe",
            ::wgpu::DeviceType::Cpu,
            ::wgpu::Backend::Vulkan,
            8,
            8,
        );
        assert_eq!(wgpu_fixed_subgroup_size(&cpu), None);
    }
}
