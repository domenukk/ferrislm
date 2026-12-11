// verification-level: V5
//! Integration test for `L111.A.2` — iOS Backend Reconciliation (`WgpuDevice` Metal Primary,
//! MoltenVK Fallback) in `crates/flm-ffi/src/mount.rs`.
#![cfg(test)]
#![forbid(unsafe_code)]

use flm_ffi::mount::{
    GpuBackendKind, NATIVE_BACKEND_ORDER_TABLE, NativeTargetClass, backend_order_for_target,
};

#[test]
fn test_ios_backend_order_is_wgpu_then_vulkan_and_other_native_targets_are_vulkan_then_wgpu() {
    assert_eq!(
        backend_order_for_target(NativeTargetClass::Ios),
        &[GpuBackendKind::Wgpu, GpuBackendKind::Vulkan],
        "iOS must initialize WgpuDevice (Metal) primary and Vulkan (MoltenVK) fallback"
    );

    for target in [
        NativeTargetClass::MacOs,
        NativeTargetClass::Android,
        NativeTargetClass::Linux,
        NativeTargetClass::Windows,
    ] {
        assert_eq!(
            backend_order_for_target(target),
            &[GpuBackendKind::Vulkan, GpuBackendKind::Wgpu],
            "Native target {target:?} must initialize Vulkan primary and Wgpu fallback"
        );
    }

    assert_eq!(
        NATIVE_BACKEND_ORDER_TABLE.len(),
        NativeTargetClass::ALL.len(),
        "NATIVE_BACKEND_ORDER_TABLE must contain one entry per NativeTargetClass"
    );
    for expected_target in NativeTargetClass::ALL {
        assert_eq!(
            NATIVE_BACKEND_ORDER_TABLE
                .iter()
                .filter(|(t, _)| *t == expected_target)
                .count(),
            1,
            "Each NativeTargetClass ({expected_target:?}) must appear exactly once in NATIVE_BACKEND_ORDER_TABLE"
        );
    }
}
