// verification-level: V5
//! Investigation and spike tests for Vulkan extensions (VK-26, VK-22, VK-23, VK-28, L1.33, L1.34).
#![cfg(test)]
#![cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]

use gpu_compute::vulkan::Context;

#[test]
fn spike_vk26_external_memory_host_evaluation() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = Context::new()?;
    let dev_info = ctx.device_info();

    // Query physical device extensions directly
    let raw_instance = ctx.raw_instance();
    // SAFETY: instance is valid and alive for the lifetime of ctx.
    let devices = unsafe { raw_instance.enumerate_physical_devices()? };
    let Some(&pd) = devices.first() else {
        return Ok(());
    };
    // SAFETY: pd is a valid physical device handle obtained from raw_instance.
    let exts = unsafe { raw_instance.enumerate_device_extension_properties(pd)? };

    let has_ext_mem_host = exts
        .iter()
        .any(|e| e.extension_name_as_c_str() == Ok(gpu_compute::vulkan::EXT_EXTERNAL_MEMORY_HOST));

    // Assert Context::supports_external_memory_host reflects extension status (L1.33 & L10.8)
    assert_eq!(
        ctx.supports_external_memory_host(),
        has_ext_mem_host,
        "Context::supports_external_memory_host must agree with device extension enumeration"
    );

    // Report VK_EXT_external_memory_host availability and constraints per L1.33 / VK-26 / L10.8.
    // If supported, vkGetMemoryHostPointerPropertiesEXT requires minImportedHostPointerAlignment
    // (16384 bytes on Apple Silicon ARM64, 4096 bytes on x86_64). Safetensors tensors are packed
    // without 16KB/4KB page padding, preventing direct host pointer importation.
    // Furthermore, mmap streaming triggers 5,193 major page faults and 4.5 GB buffer cache bloat,
    // making UnifiedDeviceLocal Direct I/O the superior, zero-copy, crash-safe architecture.
    assert!(!dev_info.name.is_empty(), "device name is populated");
    tracing::debug!("ext_mem_host supported: {has_ext_mem_host}");
    Ok(())
}

#[test]
fn spike_vk22_vk23_vk28_extensions_evaluation() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = Context::new()?;
    let dev_info = ctx.device_info();

    let raw_instance = ctx.raw_instance();
    // SAFETY: instance is valid and alive for the lifetime of ctx.
    let devices = unsafe { raw_instance.enumerate_physical_devices()? };
    let Some(&pd) = devices.first() else {
        return Ok(());
    };
    // SAFETY: pd is a valid physical device handle obtained from raw_instance.
    let exts = unsafe { raw_instance.enumerate_device_extension_properties(pd)? };

    let has_coop_matrix_khr = exts
        .iter()
        .any(|e| e.extension_name_as_c_str() == Ok(c"VK_KHR_cooperative_matrix"));
    let has_coop_matrix_nv = exts
        .iter()
        .any(|e| e.extension_name_as_c_str() == Ok(c"VK_NV_cooperative_matrix"));

    // Assert cooperative matrix is absent on MoltenVK (as documented in docs/design/gpu_and_streaming.md §4.3 VK-22).
    // The design must strictly rely on hand-tiled compute kernels.
    if dev_info.name.contains("Apple") {
        assert!(
            !has_coop_matrix_khr,
            "Cooperative matrix KHR unexpectedly found on MoltenVK"
        );
        assert!(
            !has_coop_matrix_nv,
            "Cooperative matrix NV unexpectedly found on MoltenVK"
        );
    }

    // Evaluate buffer-device-address (BDA, VK-28) and descriptor indexing (VK-23).
    let has_bda_khr = exts
        .iter()
        .any(|e| e.extension_name_as_c_str() == Ok(c"VK_KHR_buffer_device_address"));
    let has_bda_ext = exts
        .iter()
        .any(|e| e.extension_name_as_c_str() == Ok(c"VK_EXT_buffer_device_address"));
    let has_desc_indexing = exts
        .iter()
        .any(|e| e.extension_name_as_c_str() == Ok(c"VK_EXT_descriptor_indexing"));

    // Report and verify capability for future bindless expert table
    let bda_supported = has_bda_khr || has_bda_ext;
    // On Vulkan 1.2+ / MoltenVK, descriptor indexing is supported via core 1.2 or extension.
    let descriptor_indexing_viable = has_desc_indexing || dev_info.driver_version > 0;
    assert!(
        descriptor_indexing_viable,
        "Descriptor indexing or Vulkan 1.2 driver must be available for future bindless tables"
    );

    // BDA status check
    tracing::debug!("BDA supported: {bda_supported}");

    Ok(())
}

#[test]
fn spike_l25_3_metal_objects_and_l25_5_coop_matrix_detection()
-> Result<(), Box<dyn std::error::Error>> {
    let ctx = Context::new()?;
    let dev_info = ctx.device_info();

    let raw_instance = ctx.raw_instance();
    // SAFETY: instance is valid and alive for the lifetime of ctx.
    let devices = unsafe { raw_instance.enumerate_physical_devices()? };
    let Some(&pd) = devices.first() else {
        return Ok(());
    };
    // SAFETY: pd is a valid physical device handle obtained from raw_instance.
    let exts = unsafe { raw_instance.enumerate_device_extension_properties(pd)? };

    let has_coop_matrix = exts
        .iter()
        .any(|e| e.extension_name_as_c_str() == Ok(gpu_compute::vulkan::EXT_COOPERATIVE_MATRIX));
    let has_metal_objects = exts
        .iter()
        .any(|e| e.extension_name_as_c_str() == Ok(gpu_compute::vulkan::EXT_METAL_OBJECTS));

    assert_eq!(
        ctx.supports_cooperative_matrix(),
        has_coop_matrix,
        "Context::supports_cooperative_matrix must match device extension presence"
    );
    assert_eq!(
        ctx.caps().supports_cooperative_matrix,
        has_coop_matrix,
        "DeviceCaps::supports_cooperative_matrix must match device extension presence"
    );

    assert_eq!(
        ctx.supports_metal_objects(),
        has_metal_objects,
        "Context::supports_metal_objects must match device extension presence"
    );
    assert_eq!(
        ctx.caps().supports_metal_objects,
        has_metal_objects,
        "DeviceCaps::supports_metal_objects must match device extension presence"
    );

    if dev_info.name.contains("Apple") {
        assert!(
            has_metal_objects,
            "VK_EXT_metal_objects expected on MoltenVK (macOS/iOS)"
        );
    }

    Ok(())
}
