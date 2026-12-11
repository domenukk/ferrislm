//! Unit regression tests for `VK_EXT_external_memory_host` guards and `HostWeightOwner`.

use super::*;
use crate::vulkan::{Context, Feature};

#[test]
fn import_host_pointer_vk_rejects_null_and_zero_size_and_disabled_ext() {
    let Ok(ctx) = Context::new() else {
        return;
    };
    let policy = ctx.default_host_import_policy();
    // SAFETY: Passing null/0 bytes intentionally to confirm explicit fail-closed guard.
    let err_null = unsafe { import_host_pointer_vk(&ctx, policy, core::ptr::null_mut(), 4096) }
        .expect_err("null host pointer must be rejected");
    assert!(err_null.to_string().contains("null"));

    let mut page = vec![0u8; 4096];
    // SAFETY: Testing zero-length rejection prior to any Vulkan call.
    let err_zero = unsafe { import_host_pointer_vk(&ctx, policy, page.as_mut_ptr().cast(), 0) }
        .expect_err("zero-byte import must be rejected");
    assert!(err_zero.to_string().contains("zero-byte"));

    // Context created via default `Context::new()` does NOT enable `Feature::EXTERNAL_MEMORY_HOST`,
    // so `import_host_pointer_vk` must refuse safely instead of invoking a null fn pointer.
    if !ctx
        .device_info()
        .enabled_features
        .contains(Feature::EXTERNAL_MEMORY_HOST)
    {
        // SAFETY: Testing the disabled-extension guard prior to any Vulkan FFI call.
        let err_ext =
            unsafe { import_host_pointer_vk(&ctx, policy, page.as_mut_ptr().cast(), 4096) }
                .expect_err("unenabled VK_EXT_external_memory_host must fail cleanly");
        assert!(err_ext.to_string().contains("not enabled"));
    }
}

#[test]
fn import_host_weight_owner_fallback_path_returns_readable_storage() {
    struct OwnedWords(Vec<u8>);
    // SAFETY: Backing `Vec<u8>` allocation lives unchanged for the lifetime of `Arc<Self>`.
    unsafe impl HostWeightOwner for OwnedWords {
        fn as_weight_bytes(&self) -> &[u8] {
            &self.0
        }
    }

    let Ok(ctx) = Context::new() else {
        return;
    };
    let owner = Arc::new(OwnedWords(vec![1, 2, 3, 4, 5, 6, 7, 8]));
    let (storage, outcome) = import_host_weight_owner(
        &ctx,
        ctx.default_host_import_policy(),
        owner,
        HostImportExtensionPolicy::SimulateExtensionUnavailable,
    )
    .expect("fallback copy should succeed");
    assert!(matches!(
        outcome,
        HostPointerWeightImportOutcome::FallbackToHostCopy { .. }
    ));
    let words = storage.read().expect("read words");
    assert_eq!(
        words,
        vec![
            u32::from_le_bytes([1, 2, 3, 4]),
            u32::from_le_bytes([5, 6, 7, 8])
        ]
    );
}
