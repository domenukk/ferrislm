// verification-level: V5
//! Limit-conformance tests verifying [`WgpuDevice`] under forced WebGPU downlevel limits.
//!
//! Enforces WebGPU architectural minimum constraints (L21.6, `docs/design/gpu_and_streaming.md` §21.7):
//! - 8 storage buffer bindings per shader stage
//! - 256 maximum compute invocations per workgroup
//! - 16 KiB maximum workgroup storage size
//! - Subgroup operations disabled (workgroup-shared memory tree reduction fallback)
#![cfg(test)]
#![cfg(feature = "wgpu")]

use std::sync::Arc;

use gpu_compute::{
    caps::DeviceCaps,
    conformance::serial_guard,
    device::ComputeDevice,
    error::DeviceError,
    wgpu::{
        MIN_COMPUTE_INVOCATIONS_PER_WORKGROUP, MIN_COMPUTE_WORKGROUP_STORAGE_SIZE,
        MIN_STORAGE_BUFFER_BINDING_SIZE, MIN_STORAGE_BUFFERS_PER_STAGE, WgpuDevice,
        WgpuDeviceOptions,
    },
};

fn create_downlevel_device() -> Result<Arc<WgpuDevice>, DeviceError> {
    let dev = WgpuDevice::new_with_options(WgpuDeviceOptions {
        force_downlevel_limits: true,
        force_disable_subgroups: true,
        ..Default::default()
    })?;
    Ok(Arc::new(dev))
}

#[test]
fn test_downlevel_caps_and_limits() -> Result<(), DeviceError> {
    let _serial = serial_guard();
    let dev = create_downlevel_device()?;
    let caps: &DeviceCaps = dev.caps();

    assert_eq!(
        caps.max_bindings_per_dispatch,
        MIN_STORAGE_BUFFERS_PER_STAGE
    );
    assert_eq!(
        caps.max_storage_buffer_range,
        MIN_STORAGE_BUFFER_BINDING_SIZE
    );
    assert_eq!(caps.subgroup.subgroup_size, 1);
    assert!(!caps.subgroup.supports_arithmetic);
    assert!(!caps.subgroup.supports_basic);
    assert_eq!(u64::from(MIN_COMPUTE_INVOCATIONS_PER_WORKGROUP), 256);
    assert_eq!(MIN_COMPUTE_WORKGROUP_STORAGE_SIZE, 16_384);
    Ok(())
}

#[test]
fn test_downlevel_conformance_suite() {
    let _serial = serial_guard();
    let dev = create_downlevel_device().expect("downlevel device initialization");
    gpu_compute::conformance::run_conformance(dev.as_ref())
        .expect("conformance suite passed on downlevel device");
}
