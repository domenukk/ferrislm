// verification-level: V5
//! Integration test for `flm_testkit::devices_under_test`.
//!
//! Verifies task L20.15: `devices_under_test` returns the CPU device always,
//! plus the Vulkan device when available. Each device is verified for valid
//! capabilities and functional buffer allocation, writing, and reading.
#![cfg(test)]
#![cfg(feature = "devices")]

use flm_testkit::{DEVICE_NAME_CPU, DEVICE_NAME_VULKAN, DEVICE_NAME_WGPU, devices_under_test};
use gpu_compute::BufferDesc;

const TEST_BUFFER_LABEL: &str = "testkit_device_probe_buffer";
const TEST_PAYLOAD: [u8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
const BUFFER_SIZE_BYTES: u64 = 16;
const BUFFER_OFFSET_ZERO: u64 = 0;

const ERR_DEVICE_ALLOC: &str = "device buffer allocation failed";
const ERR_DEVICE_WRITE: &str = "device buffer write_bytes failed";
const ERR_DEVICE_READ: &str = "device buffer read_bytes failed";

const ASSERT_AT_LEAST_ONE_DEVICE: &str = "devices_under_test must return at least 1 device";
const ASSERT_CPU_DEVICE_PRESENT: &str = "devices_under_test must always include CPU device";
const ASSERT_VALID_NAME: &str = "device name must be either 'cpu', 'vulkan', or 'wgpu'";
const ASSERT_VALID_STORAGE_RANGE: &str = "max_storage_buffer_range must be > 0";
const ASSERT_VALID_BINDINGS: &str = "max_bindings_per_dispatch must be > 0";
const ASSERT_BUFFER_CAPACITY: &str = "allocated buffer size must be at least requested size";
const ASSERT_PAYLOAD_EQUAL: &str = "readback buffer content must match written test payload";

#[test]
fn test_devices_under_test_enumeration_and_buffer_ops() -> Result<(), Box<dyn std::error::Error>> {
    let devices = devices_under_test();

    // 1. Must return at least 1 device (CpuDevice is always present)
    assert!(!devices.is_empty(), "{ASSERT_AT_LEAST_ONE_DEVICE}");

    let mut found_cpu = false;
    for test_dev in &devices {
        // Device name must be either cpu, vulkan, or wgpu
        assert!(
            test_dev.name == DEVICE_NAME_CPU
                || test_dev.name == DEVICE_NAME_VULKAN
                || test_dev.name == DEVICE_NAME_WGPU,
            "{ASSERT_VALID_NAME}: got {}",
            test_dev.name
        );
        if test_dev.name == DEVICE_NAME_CPU {
            found_cpu = true;
        }

        // 2. Caps must be valid and non-zero
        let caps = test_dev.device.caps();
        assert!(
            caps.max_storage_buffer_range > 0,
            "[{}] {ASSERT_VALID_STORAGE_RANGE}",
            test_dev.name
        );
        assert!(
            caps.max_bindings_per_dispatch > 0,
            "[{}] {ASSERT_VALID_BINDINGS}",
            test_dev.name
        );

        // 3. Allocate a small buffer, write known bytes, read back, and verify
        let desc = BufferDesc::storage(BUFFER_SIZE_BYTES).with_label(TEST_BUFFER_LABEL);
        let buffer = test_dev
            .device
            .alloc(&desc)
            .map_err(|e| format!("[{}] {ERR_DEVICE_ALLOC}: {e}", test_dev.name))?;

        assert!(
            buffer.size_bytes() >= BUFFER_SIZE_BYTES,
            "[{}] {ASSERT_BUFFER_CAPACITY}",
            test_dev.name
        );

        buffer
            .write_bytes(BUFFER_OFFSET_ZERO, &TEST_PAYLOAD)
            .map_err(|e| format!("[{}] {ERR_DEVICE_WRITE}: {e}", test_dev.name))?;

        let mut readback = [0u8; 16];
        buffer
            .read_bytes(BUFFER_OFFSET_ZERO, &mut readback)
            .map_err(|e| format!("[{}] {ERR_DEVICE_READ}: {e}", test_dev.name))?;

        assert_eq!(
            readback, TEST_PAYLOAD,
            "[{}] {ASSERT_PAYLOAD_EQUAL}",
            test_dev.name
        );

        // 4. Verify Clone and Debug implementations
        let cloned = test_dev.clone();
        assert_eq!(cloned.name, test_dev.name);
        let debug_repr = format!("{cloned:?}");
        assert_ne!(debug_repr, "");
    }

    assert!(found_cpu, "{ASSERT_CPU_DEVICE_PRESENT}");

    Ok(())
}
