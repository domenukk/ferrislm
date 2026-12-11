// verification-level: V7
//! Formalized evaluation of `VK_EXT_external_memory_host` (VK-26, L10.8).
//!
//! Evaluates runtime support for `VK_EXT_external_memory_host` on the active Vulkan
//! driver, asserting its behavior on `MoltenVK` / Apple Silicon, validating error
//! behavior when required, and documenting alignment constraints.
#![cfg(test)]
#![cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]

use gpu_compute::vulkan::{Context, EXT_EXTERNAL_MEMORY_HOST, Error, Feature};

/// Canonical Apple platform string identifier for platform detection.
const PLATFORM_APPLE_SUBSTRING: &str = "Apple";

/// Standard page size alignment in bytes on `x86_64` systems (4 KiB).
const MIN_PAGE_ALIGNMENT_X86: u64 = 4096;
/// Standard page size alignment in bytes on ARM64 Apple Silicon systems (16 KiB).
const MIN_PAGE_ALIGNMENT_ARM64: u64 = 16384;

#[test]
fn test_external_memory_host_runtime_capability() -> Result<(), Box<dyn std::error::Error>> {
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
    let raw_ext_present = exts
        .iter()
        .any(|e| e.extension_name_as_c_str() == Ok(EXT_EXTERNAL_MEMORY_HOST));

    // Assert that Context::supports_external_memory_host accurately reflects extension presence
    assert_eq!(
        ctx.supports_external_memory_host(),
        raw_ext_present,
        "Context::supports_external_memory_host must match raw physical device extension query"
    );

    let is_apple = dev_info.name.contains(PLATFORM_APPLE_SUBSTRING);

    if ctx.supports_external_memory_host() {
        let align = ctx.min_imported_host_pointer_alignment();
        assert!(
            align.is_some(),
            "min_imported_host_pointer_alignment must be Some when extension is supported"
        );
        if let Some(align_bytes) = align {
            assert!(
                align_bytes >= MIN_PAGE_ALIGNMENT_X86,
                "Imported host pointer alignment must be at least page size (>= 4096 bytes)"
            );
            if is_apple {
                assert!(
                    align_bytes >= MIN_PAGE_ALIGNMENT_ARM64,
                    "Apple Silicon page alignment must be at least 16384 bytes (16 KiB)"
                );
            }
        }
    } else {
        assert!(
            ctx.min_imported_host_pointer_alignment().is_none(),
            "min_imported_host_pointer_alignment must be None when extension is unsupported"
        );
    }

    Ok(())
}

#[test]
fn test_external_memory_host_feature_requirement() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = Context::new()?;
    let supported = ctx.supports_external_memory_host();

    let build_result = Context::builder()
        .require(Feature::EXTERNAL_MEMORY_HOST)
        .build();

    if supported {
        let custom_ctx = build_result?;
        assert!(
            custom_ctx
                .device_info()
                .enabled_features
                .contains(Feature::EXTERNAL_MEMORY_HOST),
            "Enabled features must contain EXTERNAL_MEMORY_HOST when granted"
        );
    } else {
        match build_result {
            Err(Error::UnsupportedFeature(feat)) => {
                assert!(
                    feat.contains(Feature::EXTERNAL_MEMORY_HOST),
                    "Returned UnsupportedFeature error must specify EXTERNAL_MEMORY_HOST"
                );
            }
            Err(other) => {
                panic!("Expected Error::UnsupportedFeature, got: {other:?}");
            }
            Ok(_) => {
                panic!("Context build should fail when requiring unsupported EXTERNAL_MEMORY_HOST");
            }
        }
    }

    Ok(())
}
