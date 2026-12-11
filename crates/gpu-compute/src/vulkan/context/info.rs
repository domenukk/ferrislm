//! Physical device information, capabilities and properties.

use std::ffi::CStr;

use ash::{Instance, vk};

use super::features::{
    EXT_COOPERATIVE_MATRIX, EXT_COOPERATIVE_MATRIX2, EXT_EXTERNAL_MEMORY_HOST, EXT_MEMORY_BUDGET,
    EXT_MEMORY_PRIORITY, EXT_METAL_OBJECTS, EXT_SHADER_BFLOAT16, EXT_SHADER_INTEGER_DOT_PRODUCT,
    EXT_SUBGROUP_SIZE_CONTROL, Feature,
};
use crate::{
    caps::{
        DeviceCaps, GpuArchitecture, MailboxSupport, SubgroupSupport, UploadStrategy,
        contains_ignore_ascii_case,
    },
    device::DeviceKindHint,
    vulkan::{Error, Result},
};

/// Canonical extension name for `VK_KHR_driver_properties` (promoted to Vulkan 1.2 core, `L184.C`).
pub const EXT_DRIVER_PROPERTIES: &CStr = c"VK_KHR_driver_properties";

/// Case-insensitive identifier matching the `MoltenVK` Vulkan-over-Metal driver (`L184.C`).
pub const MOLTENVK_DRIVER_IDENTIFIER: &str = "moltenvk";

/// Alias for [`MOLTENVK_DRIVER_IDENTIFIER`] (`L184.C.1`).
pub const DRIVER_NAME_MOLTENVK: &str = MOLTENVK_DRIVER_IDENTIFIER;

/// Driver identification fields probed from `VkPhysicalDeviceDriverProperties` and
/// `VkPhysicalDeviceProperties` (`L184.C`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VulkanDriverIdentity<'a> {
    /// `VkPhysicalDeviceDriverProperties::driverID`, or `None` when unreported (`0`).
    pub driver_id: Option<vk::DriverId>,
    /// `VkPhysicalDeviceDriverProperties::driverName` (empty when unreported).
    pub driver_name: &'a str,
    /// `VkPhysicalDeviceDriverProperties::driverInfo` (empty when unreported).
    pub driver_info: &'a str,
    /// `VkPhysicalDeviceProperties::deviceName`.
    pub device_name: &'a str,
    /// Whether `VK_EXT_metal_objects` ([`Feature::METAL_OBJECTS`]) is advertised by the ICD.
    pub has_metal_objects: bool,
}

impl<'a> VulkanDriverIdentity<'a> {
    /// Constructs a [`VulkanDriverIdentity`] from probed driver and device properties.
    #[must_use]
    pub const fn new(
        driver_id: Option<vk::DriverId>,
        driver_name: &'a str,
        driver_info: &'a str,
        device_name: &'a str,
        has_metal_objects: bool,
    ) -> Self {
        Self {
            driver_id,
            driver_name,
            driver_info,
            device_name,
            has_metal_objects,
        }
    }

    /// Returns `true` when the physical device is driven by `MoltenVK` (`L184.C`).
    ///
    /// Checks `vk::DriverId::MOLTENVK` primarily, falls back to ASCII case-insensitive matching
    /// of [`MOLTENVK_DRIVER_IDENTIFIER`] across `driver_name`, `driver_info`, and `device_name`,
    /// and treats `VK_EXT_metal_objects` as a Vulkan-over-Metal fallback when driver properties
    /// were not reported by the ICD.
    #[must_use]
    pub fn is_moltenvk(&self) -> bool {
        self.driver_id == Some(vk::DriverId::MOLTENVK)
            || contains_ignore_ascii_case(self.driver_name, MOLTENVK_DRIVER_IDENTIFIER)
            || contains_ignore_ascii_case(self.driver_info, MOLTENVK_DRIVER_IDENTIFIER)
            || contains_ignore_ascii_case(self.device_name, MOLTENVK_DRIVER_IDENTIFIER)
            || (self.driver_id.is_none() && self.driver_name.is_empty() && self.has_metal_objects)
    }
}

/// Returns whether a Vulkan driver supports binding two distinct sub-ranges of the same
/// storage `VkBuffer` within a single compute dispatch (`L184.C`).
///
/// Conformant native Vulkan drivers (`RADV`, Mesa `Lavapipe`, Intel `ANV`, `NVIDIA`, ARM `Mali`,
/// `PanVK`, Qualcomm `Adreno`, Mesa `Turnip`, Asahi `Honeykrisp`) allow non-overlapping sub-buffer
/// aliasing and return `true`. `MoltenVK` returns `false` because its underlying Metal runtime
/// rejects binding read-only and read-write sub-ranges of one buffer in the same dispatch, so
/// callers allocate dedicated per-region scratch buffers instead.
#[must_use]
pub fn vulkan_supports_aliased_storage_bindings(driver: &VulkanDriverIdentity<'_>) -> bool {
    !driver.is_moltenvk()
}

/// Returns `true` when driver or device metadata identifies a `MoltenVK` driver (`L184.C.1`).
#[must_use]
pub fn is_moltenvk_driver(
    driver_id: Option<vk::DriverId>,
    driver_name: &str,
    device_name: &str,
    features: Feature,
) -> bool {
    VulkanDriverIdentity::new(
        driver_id,
        driver_name,
        "",
        device_name,
        features.contains(Feature::METAL_OBJECTS),
    )
    .is_moltenvk()
}

/// Returns whether a Vulkan driver supports aliased read+write storage slices (`L184.C.1`).
#[must_use]
pub fn driver_supports_aliased_storage_bindings(
    driver_id: Option<vk::DriverId>,
    driver_name: &str,
    device_name: &str,
    features: Feature,
) -> bool {
    !is_moltenvk_driver(driver_id, driver_name, device_name, features)
}

/// Device extensions whose presence in the extension list alone implies a [`Feature`] bit
/// (no `VkPhysicalDevice*Features` query is needed), in probe order (`L148.E.1`, `L89.E.1`, `L188.I`).
pub const EXTENSION_LIST_FEATURES: [(&CStr, Feature); 8] = [
    (EXT_MEMORY_BUDGET, Feature::MEMORY_BUDGET),
    (EXT_EXTERNAL_MEMORY_HOST, Feature::EXTERNAL_MEMORY_HOST),
    (EXT_COOPERATIVE_MATRIX, Feature::COOPERATIVE_MATRIX),
    (EXT_COOPERATIVE_MATRIX2, Feature::COOPERATIVE_MATRIX2),
    (EXT_METAL_OBJECTS, Feature::METAL_OBJECTS),
    (EXT_SHADER_BFLOAT16, Feature::SHADER_BFLOAT16),
    (EXT_MEMORY_PRIORITY, Feature::MEMORY_PRIORITY),
    (EXT_SUBGROUP_SIZE_CONTROL, Feature::SUBGROUP_SIZE_CONTROL),
];

/// Maps a device extension name list onto the [`Feature`] bits of [`EXTENSION_LIST_FEATURES`].
///
/// Pure and device-free so the list→bits step is testable with a mocked extension list
/// (`crates/gpu-compute/tests/test_l148_optional_vulkan_extensions.rs`); names not in the
/// table contribute nothing.
#[must_use]
pub fn extension_list_features(extension_names: impl IntoIterator<Item: AsRef<CStr>>) -> Feature {
    let mut feat = Feature::NONE;
    for name in extension_names {
        let name_ref = name.as_ref();
        for &(ext_name, bit) in &EXTENSION_LIST_FEATURES {
            if name_ref == ext_name {
                feat |= bit;
            }
        }
    }
    feat
}

/// Describes a physical device that can run compute work.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct DeviceInfo {
    /// Human readable device name, e.g. `"Apple M1 Pro"`.
    pub name: String,
    /// Whether the device is discrete, integrated, virtual or a CPU rasteriser.
    pub kind: DeviceKind,
    /// `VkPhysicalDeviceLimits::maxPushConstantsSize`, in bytes.
    pub max_push_constant_size: u32,
    /// `VkPhysicalDeviceLimits::maxComputeWorkGroupCount`.
    pub max_workgroup_count: [u32; 3],
    /// `VkPhysicalDeviceLimits::maxComputeWorkGroupSize`.
    pub max_workgroup_size: [u32; 3],
    /// `VkPhysicalDeviceLimits::maxComputeWorkGroupInvocations`.
    pub max_workgroup_invocations: u32,
    /// `VkPhysicalDeviceLimits::maxPerStageDescriptorStorageBuffers`.
    pub max_storage_buffer_bindings: u32,
    /// `VkPhysicalDeviceLimits::maxPerStageDescriptorUniformBuffers`.
    pub max_uniform_buffer_bindings: u32,
    /// `VkPhysicalDeviceLimits::maxStorageBufferRange`.
    ///
    /// This bounds a single *binding window*, not a single allocation. An arena larger than this
    /// is legal so long as every descriptor bound from it spans at most this many bytes; see
    /// [`Self::max_memory_allocation_size`].
    pub max_storage_buffer_range: vk::DeviceSize,
    /// `VkPhysicalDeviceMaintenance3Properties::maxMemoryAllocationSize`, clamped to the largest
    /// reported memory heap.
    ///
    /// On mobile drivers that report the Vulkan-minimum `maxStorageBufferRange` of 128 MiB this is
    /// frequently orders of magnitude larger, and is what actually bounds a single `VkBuffer`.
    pub max_memory_allocation_size: vk::DeviceSize,
    /// `VkPhysicalDeviceLimits::maxUniformBufferRange`.
    pub max_uniform_buffer_range: vk::DeviceSize,
    /// `VkPhysicalDeviceLimits::minStorageBufferOffsetAlignment`.
    pub min_storage_buffer_offset_alignment: vk::DeviceSize,
    /// `VkPhysicalDeviceLimits::minUniformBufferOffsetAlignment`.
    pub min_uniform_buffer_offset_alignment: vk::DeviceSize,
    /// `VkPhysicalDeviceLimits::maxMemoryAllocationCount`.
    pub max_memory_allocation_count: u32,
    /// `VkPhysicalDeviceLimits::nonCoherentAtomSize`.
    pub non_coherent_atom_size: vk::DeviceSize,
    /// `VkPhysicalDeviceLimits::timestampPeriod`.
    pub timestamp_period: f32,
    /// `VkPhysicalDeviceProperties::driverVersion`.
    pub driver_version: u32,
    /// `VkPhysicalDeviceDriverProperties::driverID`, when reported by the ICD (`L184.C`).
    pub driver_id: Option<vk::DriverId>,
    /// `VkPhysicalDeviceDriverProperties::driverName` (empty when unreported, `L184.C`).
    pub driver_name: String,
    /// `VkPhysicalDeviceProperties::vendorID`.
    pub vendor_id: u32,
    /// `VkPhysicalDeviceProperties::deviceID`.
    pub device_id: u32,
    /// `VkPhysicalDeviceProperties::pipelineCacheUUID`.
    pub pipeline_cache_uuid: [u8; 16],
    /// Available device memory heaps.
    pub memory_heaps: Vec<crate::vulkan::limits::MemoryHeapInfo>,
    /// Available device memory types.
    pub memory_types: Vec<crate::vulkan::limits::MemoryTypeInfo>,
    /// Hardware SIMD / subgroup execution width (e.g. 32 on Apple Silicon).
    pub subgroup_size: u32,
    /// Hardware SIMD / subgroup execution capabilities.
    pub subgroup_support: SubgroupSupport,
    /// Standard hardware capabilities and execution limits.
    pub caps: DeviceCaps,
    /// Planned secondary transfer queue family index, matching
    /// [`crate::vulkan::Context::transfer_queue_family_index`].
    ///
    /// May equal the primary compute queue family when the driver exposes multiple hardware queues
    /// in a non-graphics `COMPUTE | TRANSFER` family (e.g. `RADV` async compute), or name a
    /// separate secondary family when [`crate::vulkan::Context::has_dedicated_transfer_queue`]
    /// is `true`. `None` when only a single queue is available.
    pub transfer_queue_family: Option<u32>,
    /// Whether a secondary async transfer queue is planned (`transfer_queue_family.is_some()`).
    pub has_async_transfer: bool,
    /// Capabilities and features supported by the physical device.
    pub features: Feature,
    /// Capabilities and features enabled on this logical device.
    pub enabled_features: Feature,
    /// Minimum alignment in bytes required for host pointer importation via `VK_EXT_external_memory_host`,
    /// if supported by the physical device.
    pub min_imported_host_pointer_alignment: Option<vk::DeviceSize>,
}

/// Coarse classification of a physical device, ordered from most to least preferred.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[non_exhaustive]
pub enum DeviceKind {
    /// A dedicated GPU on its own card.
    Discrete,
    /// A GPU sharing memory with the CPU, such as Apple Silicon.
    Integrated,
    /// A GPU exposed through a hypervisor.
    Virtual,
    /// A software rasteriser such as `lavapipe` or `SwiftShader`.
    Cpu,
    /// The driver did not report a recognised device type.
    Other,
}

impl DeviceKind {
    pub(crate) const fn from_vk(ty: vk::PhysicalDeviceType) -> Self {
        match ty {
            vk::PhysicalDeviceType::DISCRETE_GPU => Self::Discrete,
            vk::PhysicalDeviceType::INTEGRATED_GPU => Self::Integrated,
            vk::PhysicalDeviceType::VIRTUAL_GPU => Self::Virtual,
            vk::PhysicalDeviceType::CPU => Self::Cpu,
            _ => Self::Other,
        }
    }
}

pub(crate) fn properties(
    instance: &Instance,
    pd: vk::PhysicalDevice,
) -> vk::PhysicalDeviceProperties {
    // SAFETY: `pd` came from `enumerate_physical_devices` on this instance.
    unsafe { instance.get_physical_device_properties(pd) }
}

pub(crate) fn query_supported_features(
    instance: &Instance,
    pd: vk::PhysicalDevice,
    available_exts: &[vk::ExtensionProperties],
    limits: &vk::PhysicalDeviceLimits,
) -> (Feature, SubgroupSupport) {
    let mut feat = Feature::NONE;

    let has_ext = |target: &CStr| {
        available_exts
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(target))
    };

    // Subgroups in compute shaders (Vulkan 1.1 query)
    let mut subgroup_props = vk::PhysicalDeviceSubgroupProperties::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup_props);
    // SAFETY: pd is valid on this instance.
    unsafe { instance.get_physical_device_properties2(pd, &mut props2) };
    let supports_compute = subgroup_props
        .supported_stages
        .contains(vk::ShaderStageFlags::COMPUTE);
    let supports_basic = supports_compute
        && subgroup_props
            .supported_operations
            .contains(vk::SubgroupFeatureFlags::BASIC);
    let supports_arithmetic = supports_compute
        && subgroup_props
            .supported_operations
            .contains(vk::SubgroupFeatureFlags::ARITHMETIC);
    if supports_compute && subgroup_props.subgroup_size > 0 {
        feat |= Feature::SUBGROUPS;
    }
    let subgroup = SubgroupSupport {
        subgroup_size: subgroup_props.subgroup_size.max(1),
        supports_basic,
        supports_arithmetic,
    };

    let (has_shader_int64, has_f16, has_timeline, has_bda, has_int_dot) = {
        let mut float16_features = vk::PhysicalDeviceShaderFloat16Int8Features::default();
        let mut storage_16bit_features = vk::PhysicalDevice16BitStorageFeatures::default();
        let mut timeline_features = vk::PhysicalDeviceTimelineSemaphoreFeatures::default();
        let mut bda_features = vk::PhysicalDeviceBufferDeviceAddressFeatures::default();
        let mut int_dot_features = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default();

        let mut features2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut float16_features)
            .push_next(&mut storage_16bit_features)
            .push_next(&mut timeline_features)
            .push_next(&mut bda_features)
            .push_next(&mut int_dot_features);

        // SAFETY: pd is valid on this instance.
        unsafe { instance.get_physical_device_features2(pd, &mut features2) };

        (
            features2.features.shader_int64 == vk::TRUE,
            float16_features.shader_float16 == vk::TRUE
                && storage_16bit_features.storage_buffer16_bit_access == vk::TRUE,
            timeline_features.timeline_semaphore == vk::TRUE,
            bda_features.buffer_device_address == vk::TRUE,
            int_dot_features.shader_integer_dot_product == vk::TRUE,
        )
    };

    if has_ext(c"VK_KHR_shader_float16_int8") && has_ext(c"VK_KHR_16bit_storage") && has_f16 {
        feat |= Feature::F16;
    }
    if has_ext(c"VK_KHR_timeline_semaphore") && has_timeline {
        feat |= Feature::TIMELINE_SEMAPHORES;
    }
    if (has_ext(c"VK_KHR_buffer_device_address") || has_ext(c"VK_EXT_buffer_device_address"))
        && has_bda
    {
        feat |= Feature::BUFFER_DEVICE_ADDRESS;
    }
    feat |= extension_list_features(available_exts.iter().filter_map(|ext| {
        match ext.extension_name_as_c_str() {
            Ok(name) => Some(name),
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "driver reported a malformed device extension name; skipping it"
                );
                None
            }
        }
    }));
    if has_ext(EXT_SHADER_INTEGER_DOT_PRODUCT) && has_int_dot {
        feat |= Feature::INTEGER_DOT_PRODUCT;
    }

    if has_shader_int64 {
        feat |= Feature::INT64;
    }

    // 32-bit atomics in storage buffers are guaranteed for compute devices
    feat |= Feature::ATOMICS;

    // SAFETY: pd is valid on this instance.
    let families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
    if families
        .iter()
        .any(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE) && f.timestamp_valid_bits > 0)
        && limits.timestamp_period > 0.0
    {
        feat |= Feature::TIMESTAMPS;
    }

    (feat, subgroup)
}

/// Derives `(transfer_queue_family, has_async_transfer)` for [`DeviceInfo`] from the same
/// queue-planning helper used by logical device creation so [`DeviceInfo::transfer_queue_family`]
/// always matches [`crate::vulkan::Context::transfer_queue_family_index`].
pub(crate) fn planned_transfer_queue_info(
    families: &[vk::QueueFamilyProperties],
) -> (Option<u32>, bool) {
    let Some(compute_family) = super::device::select_compute_family_index(families) else {
        return (None, false);
    };
    let plan = super::device::plan_queues_from_families(families, compute_family);
    (plan.transfer_family, plan.transfer_family.is_some())
}

pub(crate) fn device_info(
    instance: &Instance,
    pd: vk::PhysicalDevice,
    enabled_features: Feature,
) -> Result<DeviceInfo> {
    let props = properties(instance, pd);
    let name = props
        .device_name_as_c_str()
        .map_err(|e| Error::Reflection(format!("driver reported a malformed device name: {e}")))?
        .to_string_lossy()
        .into_owned();

    // SAFETY: `pd` is a valid physical device on this instance.
    let mem_props = unsafe { instance.get_physical_device_memory_properties(pd) };
    let Ok(heap_count) = usize::try_from(mem_props.memory_heap_count) else {
        return Err(Error::Reflection(
            "memory_heap_count exceeds usize".to_owned(),
        ));
    };
    let memory_heaps: Vec<crate::vulkan::limits::MemoryHeapInfo> = mem_props
        .memory_heaps
        .get(..heap_count)
        .ok_or_else(|| Error::Reflection("heap_count exceeds memory_heaps slice".to_owned()))?
        .iter()
        .zip(0u32..)
        .map(|(heap, idx)| crate::vulkan::limits::MemoryHeapInfo::from_vk(idx, heap))
        .collect();

    let Ok(type_count) = usize::try_from(mem_props.memory_type_count) else {
        return Err(Error::Reflection(
            "memory_type_count exceeds usize".to_owned(),
        ));
    };
    let memory_types = mem_props
        .memory_types
        .get(..type_count)
        .ok_or_else(|| Error::Reflection("type_count exceeds memory_types slice".to_owned()))?
        .iter()
        .zip(0u32..)
        .map(|(ty, idx)| crate::vulkan::limits::MemoryTypeInfo::from_vk(idx, *ty))
        .collect();

    // SAFETY: `pd` is valid.
    let available_exts = unsafe { instance.enumerate_device_extension_properties(pd)? };
    let (features, mut subgroup_support) =
        query_supported_features(instance, pd, &available_exts, &props.limits);
    let architecture = GpuArchitecture::derive(props.vendor_id, props.device_id, &name);
    if matches!(
        architecture,
        GpuArchitecture::AmdRdna1 | GpuArchitecture::AmdRdna2 | GpuArchitecture::AmdRdna3
    ) && available_exts
        .iter()
        .any(|e| e.extension_name_as_c_str() == Ok(c"VK_EXT_subgroup_size_control"))
    {
        let mut sg_ctrl_props = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut sg_props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sg_ctrl_props);
        let mut sg_ctrl_feats = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
        let mut sg_feats2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut sg_ctrl_feats);
        // SAFETY: `pd` is a valid physical device of `instance`.
        unsafe { instance.get_physical_device_properties2(pd, &mut sg_props2) };
        // SAFETY: `pd` is a valid physical device of `instance`.
        unsafe { instance.get_physical_device_features2(pd, &mut sg_feats2) };
        let target_sg = architecture.kernel_tuning().subgroup_size;
        if sg_ctrl_feats.subgroup_size_control == vk::TRUE
            && sg_ctrl_props
                .required_subgroup_size_stages
                .contains(vk::ShaderStageFlags::COMPUTE)
            && target_sg >= sg_ctrl_props.min_subgroup_size
            && target_sg <= sg_ctrl_props.max_subgroup_size
        {
            subgroup_support.subgroup_size = target_sg;
        }
    }

    let mut maint3_props = vk::PhysicalDeviceMaintenance3Properties::default();
    let mut maint_props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut maint3_props);
    // SAFETY: pd is valid on this instance.
    unsafe { instance.get_physical_device_properties2(pd, &mut maint_props2) };
    let max_memory_allocation_size = if maint3_props.max_memory_allocation_size > 0 {
        maint3_props.max_memory_allocation_size
    } else {
        vk::DeviceSize::from(props.limits.max_storage_buffer_range)
    };
    let effective_max_storage_range =
        vk::DeviceSize::from(props.limits.max_storage_buffer_range).min(max_memory_allocation_size);

    let min_imported_host_pointer_alignment = if features.contains(Feature::EXTERNAL_MEMORY_HOST) {
        let mut host_props = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut host_props);
        // SAFETY: pd is valid on this instance.
        unsafe { instance.get_physical_device_properties2(pd, &mut props2) };
        Some(host_props.min_imported_host_pointer_alignment)
    } else {
        None
    };

    // SAFETY: pd is valid.
    let families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
    let (transfer_queue_family, has_async_transfer) = planned_transfer_queue_info(&families);

    let kind = DeviceKind::from_vk(props.device_type);
    let max_heap_bytes = memory_heaps
        .iter()
        .map(|h| h.size)
        .max()
        .unwrap_or(effective_max_storage_range);
    let max_storage_buffer_range = if kind == DeviceKind::Cpu {
        effective_max_storage_range.max((1_u64 << 30).min(max_heap_bytes))
    } else {
        effective_max_storage_range
    };
    // A single `VkBuffer` is bounded by `maxMemoryAllocationSize`, not by `maxStorageBufferRange`,
    // which only bounds one descriptor's window into that buffer. The reported heap size is
    // deliberately NOT used as a clamp here: on unified-memory mobile parts the device-local heap
    // is a nominal figure that understates what the allocator will actually serve (measured on
    // PowerVR C-Series: a 500 MB reported heap serviced a 721 MB allocation). Budgeting against
    // real system memory is the policy layer's job, not this limit's.
    let effective_max_allocation = max_memory_allocation_size.max(max_storage_buffer_range);
    let probed_driver = query_driver_properties(instance, pd, props.api_version, &available_exts);
    let identity = DeviceIdentity {
        vendor_id: props.vendor_id,
        device_id: props.device_id,
        driver_version: props.driver_version,
        driver: VulkanDriverIdentity::new(
            probed_driver.id,
            &probed_driver.name,
            &probed_driver.info,
            &name,
            features.contains(Feature::METAL_OBJECTS),
        ),
    };
    let caps = build_caps(
        kind,
        &props.limits,
        (max_storage_buffer_range, effective_max_allocation),
        (features, enabled_features),
        subgroup_support,
        &identity,
    );

    Ok(DeviceInfo {
        name,
        kind,
        max_push_constant_size: props.limits.max_push_constants_size,
        max_workgroup_count: props.limits.max_compute_work_group_count,
        max_workgroup_size: props.limits.max_compute_work_group_size,
        max_workgroup_invocations: props.limits.max_compute_work_group_invocations,
        max_storage_buffer_bindings: props.limits.max_per_stage_descriptor_storage_buffers,
        max_uniform_buffer_bindings: props.limits.max_per_stage_descriptor_uniform_buffers,
        max_storage_buffer_range,
        max_memory_allocation_size: effective_max_allocation,
        max_uniform_buffer_range: vk::DeviceSize::from(props.limits.max_uniform_buffer_range),
        min_storage_buffer_offset_alignment: props.limits.min_storage_buffer_offset_alignment,
        min_uniform_buffer_offset_alignment: props.limits.min_uniform_buffer_offset_alignment,
        max_memory_allocation_count: props.limits.max_memory_allocation_count,
        non_coherent_atom_size: props.limits.non_coherent_atom_size,
        timestamp_period: props.limits.timestamp_period,
        driver_version: props.driver_version,
        driver_id: probed_driver.id,
        driver_name: probed_driver.name,
        vendor_id: props.vendor_id,
        device_id: props.device_id,
        pipeline_cache_uuid: props.pipeline_cache_uuid,
        memory_heaps,
        memory_types,
        subgroup_size: subgroup_support.subgroup_size,
        subgroup_support,
        caps,
        transfer_queue_family,
        has_async_transfer,
        features,
        enabled_features,
        min_imported_host_pointer_alignment,
    })
}

struct ProbedDriverProperties {
    id: Option<vk::DriverId>,
    name: String,
    info: String,
}

fn query_driver_properties(
    instance: &Instance,
    pd: vk::PhysicalDevice,
    api_version: u32,
    available_exts: &[vk::ExtensionProperties],
) -> ProbedDriverProperties {
    let has_driver_props_ext = available_exts
        .iter()
        .any(|ext| ext.extension_name_as_c_str() == Ok(EXT_DRIVER_PROPERTIES));
    if api_version < vk::API_VERSION_1_2 && !has_driver_props_ext {
        return ProbedDriverProperties {
            id: None,
            name: String::new(),
            info: String::new(),
        };
    }
    let mut driver_props = vk::PhysicalDeviceDriverProperties::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut driver_props);
    // SAFETY: `pd` came from `enumerate_physical_devices` on `instance`, and `driver_props`
    // outlives this call.
    unsafe { instance.get_physical_device_properties2(pd, &mut props2) };
    let id = (driver_props.driver_id != vk::DriverId::default()).then_some(driver_props.driver_id);
    let name = match driver_props.driver_name_as_c_str() {
        Ok(cstr) => cstr.to_string_lossy().into_owned(),
        Err(err) => {
            tracing::warn!(
                error = %err,
                "driver reported a malformed driverName in VkPhysicalDeviceDriverProperties"
            );
            String::new()
        }
    };
    let info = match driver_props.driver_info_as_c_str() {
        Ok(cstr) => cstr.to_string_lossy().into_owned(),
        Err(err) => {
            tracing::warn!(
                error = %err,
                "driver reported a malformed driverInfo in VkPhysicalDeviceDriverProperties"
            );
            String::new()
        }
    };
    ProbedDriverProperties { id, name, info }
}

struct DeviceIdentity<'a> {
    vendor_id: u32,
    device_id: u32,
    driver_version: u32,
    driver: VulkanDriverIdentity<'a>,
}

fn build_caps(
    kind: DeviceKind,
    limits: &vk::PhysicalDeviceLimits,
    (max_storage_buffer_range, max_buffer_size): (u64, u64),
    (features, enabled_features): (Feature, Feature),
    subgroup: SubgroupSupport,
    identity: &DeviceIdentity<'_>,
) -> DeviceCaps {
    let kind_hint = match kind {
        DeviceKind::Discrete => DeviceKindHint::DiscreteGpu,
        DeviceKind::Integrated => DeviceKindHint::IntegratedGpu,
        DeviceKind::Virtual => DeviceKindHint::VirtualGpu,
        DeviceKind::Cpu => DeviceKindHint::Cpu,
        DeviceKind::Other => DeviceKindHint::Other,
    };
    let upload_strategy = match kind {
        DeviceKind::Integrated | DeviceKind::Cpu => UploadStrategy::DirectUnified,
        DeviceKind::Discrete | DeviceKind::Virtual | DeviceKind::Other => {
            UploadStrategy::StagingBufferCopy
        }
    };
    let architecture = GpuArchitecture::derive(
        identity.vendor_id,
        identity.device_id,
        identity.driver.device_name,
    );
    let kernel_tuning = architecture.kernel_tuning();
    let supports_aliased_storage_bindings =
        vulkan_supports_aliased_storage_bindings(&identity.driver);
    DeviceCaps {
        subgroup,
        max_storage_buffer_range,
        max_buffer_size,
        min_storage_buffer_offset_alignment: limits.min_storage_buffer_offset_alignment,
        max_bindings_per_dispatch: limits.max_per_stage_descriptor_storage_buffers,
        max_push_constant_size: limits.max_push_constants_size as usize,
        supports_f16: enabled_features.contains(Feature::F16),
        supports_timestamps: enabled_features.contains(Feature::TIMESTAMPS),
        supports_cooperative_matrix: enabled_features.contains(Feature::COOPERATIVE_MATRIX),
        supports_cooperative_matrix2: features.contains(Feature::COOPERATIVE_MATRIX2),
        supports_shader_bfloat16: features.contains(Feature::SHADER_BFLOAT16),
        supports_metal_objects: enabled_features.contains(Feature::METAL_OBJECTS),
        has_integer_dot_product: enabled_features.contains(Feature::INTEGER_DOT_PRODUCT),
        max_workgroup_invocations: limits.max_compute_work_group_invocations,
        supports_aliased_storage_bindings,
        upload_strategy,
        kind_hint,
        mailbox_support: MailboxSupport::PersistentlyMapped,
        vendor_id: identity.vendor_id,
        device_id: identity.device_id,
        driver_version: identity.driver_version,
        architecture,
        kernel_tuning,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::caps::{VENDOR_ID_AMD, VENDOR_ID_APPLE};

    const TEST_STORAGE_RANGE: u64 = 256 * 1024 * 1024;
    const TEST_SUBGROUP_SIZE: u32 = 32;

    fn sample_subgroup() -> SubgroupSupport {
        SubgroupSupport {
            subgroup_size: TEST_SUBGROUP_SIZE,
            supports_basic: true,
            supports_arithmetic: true,
        }
    }

    #[test]
    fn moltenvk_detection_disables_aliased_storage_bindings() {
        let limits = vk::PhysicalDeviceLimits::default();
        let mvk_by_id = DeviceIdentity {
            vendor_id: VENDOR_ID_APPLE,
            device_id: 0,
            driver_version: 1,
            driver: VulkanDriverIdentity::new(
                Some(vk::DriverId::MOLTENVK),
                "",
                "",
                "Apple M4 Pro",
                false,
            ),
        };
        let caps_id = build_caps(
            DeviceKind::Integrated,
            &limits,
            (TEST_STORAGE_RANGE, TEST_STORAGE_RANGE),
            (Feature::SUBGROUPS, Feature::SUBGROUPS),
            sample_subgroup(),
            &mvk_by_id,
        );
        assert!(
            !caps_id.supports_aliased_storage_bindings,
            "vk::DriverId::MOLTENVK must set supports_aliased_storage_bindings = false"
        );
        assert_eq!(caps_id.architecture, GpuArchitecture::AppleM);

        assert!(
            !driver_supports_aliased_storage_bindings(
                None,
                "MoltenVK",
                "Apple A18 Pro",
                Feature::NONE
            ),
            "driverName MoltenVK fallback must disable aliased storage bindings"
        );
        assert!(
            !driver_supports_aliased_storage_bindings(
                None,
                "",
                "Apple M1 (MoltenVK)",
                Feature::NONE
            ),
            "deviceName MoltenVK fallback must disable aliased storage bindings"
        );
        assert!(
            !driver_supports_aliased_storage_bindings(
                None,
                "",
                "Apple M3 Max",
                Feature::METAL_OBJECTS
            ),
            "VK_EXT_metal_objects must disable aliased storage bindings"
        );
    }

    #[test]
    fn native_vulkan_drivers_preserve_aliased_storage_bindings() {
        /// `VK_DRIVER_ID_MESA_HONEYKRISP` (26): native Linux Vulkan driver on Apple silicon.
        const VK_DRIVER_ID_MESA_HONEYKRISP_RAW: i32 = 26;
        let limits = vk::PhysicalDeviceLimits::default();
        let radv = DeviceIdentity {
            vendor_id: VENDOR_ID_AMD,
            device_id: 0x743F,
            driver_version: 1,
            driver: VulkanDriverIdentity::new(
                Some(vk::DriverId::MESA_RADV),
                "radv",
                "",
                "AMD Radeon PRO W6400",
                false,
            ),
        };
        let radv_caps = build_caps(
            DeviceKind::Discrete,
            &limits,
            (TEST_STORAGE_RANGE, TEST_STORAGE_RANGE),
            (Feature::SUBGROUPS, Feature::SUBGROUPS),
            sample_subgroup(),
            &radv,
        );
        assert!(radv_caps.supports_aliased_storage_bindings);

        assert!(driver_supports_aliased_storage_bindings(
            Some(vk::DriverId::MESA_LLVMPIPE),
            "llvmpipe",
            "llvmpipe (LLVM 19, 256 bits)",
            Feature::SUBGROUPS,
        ));
        assert!(
            driver_supports_aliased_storage_bindings(
                Some(vk::DriverId::from_raw(VK_DRIVER_ID_MESA_HONEYKRISP_RAW)),
                "Honeykrisp",
                "Apple M2",
                Feature::SUBGROUPS,
            ),
            "native Linux Vulkan driver on Apple silicon must keep aliased storage bindings enabled"
        );
    }
}
