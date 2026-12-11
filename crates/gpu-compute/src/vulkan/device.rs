//! Vulkan device host-pointer import extension re-exports (`L110.D.2`).

pub use crate::vulkan::external_host_mem::{
    DEFAULT_MIN_IMPORTED_HOST_POINTER_ALIGNMENT, ExternalHostMemoryImporter, GpuError,
    HostImportPolicy, HostImportedMappingReceipt, ImportedHostVkBuffer, KIB_TO_BYTES,
    MAX_ANDROID_VM_PIN_BYTES, PROC_SELF_STATUS_PATH, VM_PIN_FIELD_PREFIX, import_host_pointer_vk,
    parse_proc_status_vm_pin_bytes, read_proc_self_vm_pin_bytes, set_simulated_proc_status_vm_pin,
    set_simulated_vm_pin_bytes, validate_host_pointer_import,
};
