// verification-level: V5
//! Integration test for `L110.D.2`: Desktop/Linux `VK_EXT_external_memory_host` Zero-Copy Host-Pointer Import
//! with Strict Android `VmPin` Cap (`MAX_ANDROID_VM_PIN_BYTES = 16 MiB`).
#![cfg(test)]
#![cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]

use gpu_compute::{
    GpuError,
    vulkan::{
        DEFAULT_MIN_IMPORTED_HOST_POINTER_ALIGNMENT, ExternalHostMemoryImporter, HostImportPolicy,
        MAX_ANDROID_VM_PIN_BYTES, set_simulated_proc_status_vm_pin, set_simulated_vm_pin_bytes,
    },
};

const MIB: u64 = 1024 * 1024;
const ALIGNED_FAKE_HOST_ADDR: usize = 0x1000_0000;

#[test]
fn test_android_vmpin_budget_rejects_excess_host_import() {
    assert_eq!(MAX_ANDROID_VM_PIN_BYTES, 16 * 1024 * 1024);

    let android_policy = HostImportPolicy::AndroidBounded {
        max_vm_pin_bytes: 16 * 1024 * 1024,
    };
    let importer = ExternalHostMemoryImporter::new(
        android_policy,
        DEFAULT_MIN_IMPORTED_HOST_POINTER_ALIGNMENT,
    );
    let aligned_ptr = ALIGNED_FAKE_HOST_ADDR as *const u8;

    // Case 1: Attempting to import a 32 MiB host mapping on Android with 0 B current VmPin
    // must be rejected before calling vkImportMemoryHostPointerEXT.
    set_simulated_vm_pin_bytes(Some(0));
    let requested_32_mib = 32 * MIB;
    let res_32_mib = importer.try_import_host_mapping(aligned_ptr, requested_32_mib);
    assert!(
        matches!(
            res_32_mib,
            Err(GpuError::AndroidVmPinCapExceeded {
                requested_bytes,
                current_vm_pin_bytes: 0,
                cap_bytes,
            }) if requested_bytes == requested_32_mib && cap_bytes == MAX_ANDROID_VM_PIN_BYTES
        ),
        "Expected Err(GpuError::AndroidVmPinCapExceeded) for 32 MiB host import, got: {res_32_mib:?}"
    );
    assert_eq!(
        importer.vk_import_call_count(),
        0,
        "vkImportMemoryHostPointerEXT must NOT be called when 32 MiB exceeds MAX_ANDROID_VM_PIN_BYTES"
    );

    // Case 2: Simulated /proc/self/status reporting "VmPin: 15000 kB" (15,360,000 B).
    // Attempting to import a 2 MiB (2,097,152 B) host mapping exceeds 16 MiB (16,777,216 B)
    // and must return Err(GpuError::AndroidVmPinCapExceeded) without calling vkImportMemoryHostPointerEXT.
    set_simulated_proc_status_vm_pin(
        "Name:\tflm-worker\nVmPin:\t   15000 kB\nVmRSS:\t  120000 kB\n",
    );
    let small_import_bytes = 2 * MIB;
    let expected_current_vm_pin = 15_000 * 1024;
    let res_active_pin = importer.try_import_host_mapping(aligned_ptr, small_import_bytes);
    assert!(
        matches!(
            res_active_pin,
            Err(GpuError::AndroidVmPinCapExceeded {
                requested_bytes,
                current_vm_pin_bytes,
                cap_bytes,
            }) if requested_bytes == small_import_bytes
                && current_vm_pin_bytes == expected_current_vm_pin
                && cap_bytes == MAX_ANDROID_VM_PIN_BYTES
        ),
        "Expected Err(GpuError::AndroidVmPinCapExceeded) when VmPin: 15000 kB is active, got: {res_active_pin:?}"
    );
    assert_eq!(
        importer.vk_import_call_count(),
        0,
        "vkImportMemoryHostPointerEXT must NOT be called when current_vm_pin_bytes + size > MAX_ANDROID_VM_PIN_BYTES"
    );

    // Case 3: DesktopUnbounded allows importing the 32 MiB page-aligned .flm mmap range.
    let desktop_importer = ExternalHostMemoryImporter::new(
        HostImportPolicy::DesktopUnbounded,
        DEFAULT_MIN_IMPORTED_HOST_POINTER_ALIGNMENT,
    );
    let desktop_res = desktop_importer.try_import_host_mapping(aligned_ptr, requested_32_mib);
    assert!(
        desktop_res.is_ok(),
        "DesktopUnbounded policy must permit aligned 32 MiB host mapping import"
    );
    assert_eq!(desktop_importer.vk_import_call_count(), 1);

    // Restore OS /proc/self/status reading.
    set_simulated_vm_pin_bytes(None);
}
