//! Kernel provider abstractions, identifiers, and provider registries (DESIGN §3.5.3, TODO L25.4).

#![forbid(unsafe_code)]

extern crate alloc;
use alloc::{sync::Arc, vec::Vec};
use core::fmt;

use serde::{Deserialize, Serialize};

use crate::{
    caps::DeviceCaps,
    error::DeviceError,
    kernel::{ComputeKernel, KernelId, KernelSpec},
};

/// Ordered compute backend preference for `wgpu` adapter selection (`L188.I`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WgpuBackendPreference {
    /// Native Vulkan ICD (preferred on Linux, Android, and Windows ahead of DX12).
    Vulkan,
    /// Direct3D 12 hardware backend (Windows fallback when native Vulkan ICD is unavailable).
    Dx12,
    /// Native Apple Metal backend (macOS and iOS).
    Metal,
    /// Browser WebGPU API (`wasm32`).
    BrowserWebGpu,
}

/// Ordered hardware backend preference for Windows: native Vulkan ICD first, DX12 fallback second.
const WINDOWS_WGPU_BACKEND_ORDER: &[WgpuBackendPreference] =
    &[WgpuBackendPreference::Vulkan, WgpuBackendPreference::Dx12];

/// Ordered hardware backend preference for Apple platforms (`macOS` / `iOS`).
const APPLE_WGPU_BACKEND_ORDER: &[WgpuBackendPreference] = &[WgpuBackendPreference::Metal];

/// Ordered hardware backend preference for Linux and Android.
const VULKAN_ONLY_BACKEND_ORDER: &[WgpuBackendPreference] = &[WgpuBackendPreference::Vulkan];

/// Ordered backend preference for `wasm32` browser WebGPU.
const BROWSER_WGPU_BACKEND_ORDER: &[WgpuBackendPreference] =
    &[WgpuBackendPreference::BrowserWebGpu];

/// Returns the deterministic hardware `wgpu` backend preference order for `target_os` (`L188.I`).
///
/// On Windows, native Vulkan ICD is preferred over Direct3D 12 so compute shaders avoid
/// DXIL translation overhead when a Vulkan driver is installed, while retaining clean DX12
/// hardware fallback before falling back to software emulation.
#[must_use]
pub fn preferred_wgpu_backends_for_os(target_os: &str) -> &'static [WgpuBackendPreference] {
    match target_os {
        "windows" => WINDOWS_WGPU_BACKEND_ORDER,
        "macos" | "ios" => APPLE_WGPU_BACKEND_ORDER,
        "wasm32" | "emscripten" | "unknown" => BROWSER_WGPU_BACKEND_ORDER,
        _ => VULKAN_ONLY_BACKEND_ORDER,
    }
}

/// Selects the highest-priority hardware backend from `available` according to `target_os`
/// preference order (`L188.I`).
#[must_use]
pub fn select_preferred_wgpu_backend(
    target_os: &str,
    available: &[WgpuBackendPreference],
) -> Option<WgpuBackendPreference> {
    preferred_wgpu_backends_for_os(target_os)
        .iter()
        .copied()
        .find(|candidate| available.contains(candidate))
}

/// A stable, statically-named identifier for a kernel provider (DESIGN §3.5.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ProviderId(pub &'static str);

impl ProviderId {
    /// Creates a new static provider identifier.
    #[must_use]
    pub const fn new(name: &'static str) -> Self {
        Self(name)
    }

    /// Returns the static string slice identifying the provider.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        self.0
    }
}

impl fmt::Display for ProviderId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

/// Supplies an accelerated implementation of specific kernels for a device (DESIGN §3.5.3).
///
/// Registered providers are consulted at registry build time; an empty registry is the norm.
pub trait KernelProvider: Send + Sync + fmt::Debug + 'static {
    /// Stable identity for banners, metrics and the "which path ran" question.
    fn id(&self) -> ProviderId;

    /// Which kernels this provider claims, given the queried capabilities.
    /// Returning an empty set is the common, tested case.
    fn claims(&self, caps: &DeviceCaps) -> &[KernelId];

    /// Compile a claimed kernel. Failure is not fatal: the registry falls back to WGSL.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError`] if provider-specific kernel compilation or pipeline creation fails.
    fn compile(
        &self,
        id: KernelId,
        spec: &KernelSpec<'_>,
    ) -> Result<Arc<dyn ComputeKernel>, DeviceError>;
}

/// Registry of kernel providers for vendor acceleration and per-kernel overrides.
#[derive(Debug, Clone, Default)]
pub struct KernelProviderRegistry {
    providers: Vec<Arc<dyn KernelProvider>>,
}

impl KernelProviderRegistry {
    /// Creates a new empty kernel provider registry.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            providers: Vec::new(),
        }
    }

    /// Registers a new kernel provider into the registry.
    pub fn register(&mut self, provider: Arc<dyn KernelProvider>) {
        self.providers.push(provider);
    }

    /// Builder pattern: adds a kernel provider and returns `self`.
    #[must_use]
    pub fn with_provider(mut self, provider: Arc<dyn KernelProvider>) -> Self {
        self.register(provider);
        self
    }

    /// Returns all registered providers in order of registration.
    #[must_use]
    pub fn providers(&self) -> &[Arc<dyn KernelProvider>] {
        &self.providers
    }

    /// Returns `true` if no kernel providers are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.providers.is_empty()
    }

    /// Returns the number of registered kernel providers.
    #[must_use]
    pub fn len(&self) -> usize {
        self.providers.len()
    }

    /// Finds the first registered provider that claims `id` under `caps`.
    #[must_use]
    pub fn find_provider(
        &self,
        id: KernelId,
        caps: &DeviceCaps,
    ) -> Option<Arc<dyn KernelProvider>> {
        for provider in &self.providers {
            if provider.claims(caps).contains(&id) {
                return Some(Arc::clone(provider));
            }
        }
        None
    }

    /// Returns all provider IDs that claim at least one kernel under `caps`.
    #[must_use]
    pub fn active_provider_ids(&self, caps: &DeviceCaps) -> Vec<ProviderId> {
        let mut active = Vec::new();
        for provider in &self.providers {
            if !provider.claims(caps).is_empty() {
                let id = provider.id();
                if !active.contains(&id) {
                    active.push(id);
                }
            }
        }
        active
    }

    /// Returns all registered provider IDs.
    #[must_use]
    pub fn all_provider_ids(&self) -> Vec<ProviderId> {
        self.providers.iter().map(|p| p.id()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        caps::{GpuArchitecture, MailboxSupport, SubgroupSupport, UploadStrategy},
        device::DeviceKindHint,
    };

    const TEST_PROVIDER_ID: ProviderId = ProviderId::new("metal_simdgroup");
    const TEST_KERNEL_ID: KernelId = KernelId::new("qmv_4bit");
    const OTHER_KERNEL_ID: KernelId = KernelId::new("swiglu");

    #[derive(Debug)]
    struct MockKernel(KernelId);

    impl ComputeKernel for MockKernel {
        fn as_any(&self) -> &dyn core::any::Any {
            self
        }

        fn id(&self) -> KernelId {
            self.0
        }

        fn workgroup_size(&self) -> [u32; 3] {
            [64, 1, 1]
        }
    }

    #[derive(Debug)]
    struct MockProvider {
        claimed: Vec<KernelId>,
        should_fail: bool,
    }

    impl KernelProvider for MockProvider {
        fn id(&self) -> ProviderId {
            TEST_PROVIDER_ID
        }

        fn claims(&self, caps: &DeviceCaps) -> &[KernelId] {
            if caps.supports_metal_objects {
                &self.claimed
            } else {
                &[]
            }
        }

        fn compile(
            &self,
            id: KernelId,
            _spec: &KernelSpec<'_>,
        ) -> Result<Arc<dyn ComputeKernel>, DeviceError> {
            if self.should_fail {
                Err(DeviceError::CompilationFailed {
                    id,
                    reason: "mock compilation failed".to_owned(),
                })
            } else {
                Ok(Arc::new(MockKernel(id)))
            }
        }
    }

    fn test_caps(metal: bool) -> DeviceCaps {
        DeviceCaps {
            subgroup: SubgroupSupport::CPU_REFERENCE,
            max_storage_buffer_range: 1 << 30,
            max_buffer_size: 1 << 30,
            min_storage_buffer_offset_alignment: 256,
            max_bindings_per_dispatch: 8,
            max_push_constant_size: 128,
            supports_f16: true,
            supports_timestamps: false,
            supports_cooperative_matrix: false,
            supports_cooperative_matrix2: false,
            supports_shader_bfloat16: false,
            supports_metal_objects: metal,
            has_integer_dot_product: false,
            max_workgroup_invocations: 256,
            supports_aliased_storage_bindings: true,
            upload_strategy: UploadStrategy::DirectUnified,
            kind_hint: DeviceKindHint::IntegratedGpu,
            mailbox_support: MailboxSupport::PersistentlyMapped,
            vendor_id: 0,
            device_id: 0,
            driver_version: 0,
            architecture: GpuArchitecture::Generic,
            kernel_tuning: GpuArchitecture::Generic.kernel_tuning(),
        }
    }

    #[test]
    fn provider_id_display_and_as_str() {
        assert_eq!(TEST_PROVIDER_ID.as_str(), "metal_simdgroup");
        assert_eq!(format!("{TEST_PROVIDER_ID}"), "metal_simdgroup");
    }

    #[test]
    fn empty_registry_defaults() {
        let reg = KernelProviderRegistry::new();
        assert!(reg.is_empty());
        assert_eq!(reg.len(), 0);
        assert!(reg.providers().is_empty());
        let caps = test_caps(true);
        assert!(reg.find_provider(TEST_KERNEL_ID, &caps).is_none());
        assert_eq!(reg.active_provider_ids(&caps), Vec::<ProviderId>::new());
    }

    #[test]
    fn provider_registration_and_lookup() {
        let mut reg = KernelProviderRegistry::new();
        let provider = Arc::new(MockProvider {
            claimed: vec![TEST_KERNEL_ID],
            should_fail: false,
        });
        reg.register(provider);
        assert_eq!(reg.len(), 1);
        assert!(!reg.is_empty());

        let metal_caps = test_caps(true);
        let non_metal_caps = test_caps(false);

        // Claims under metal caps
        let found = reg.find_provider(TEST_KERNEL_ID, &metal_caps);
        assert!(found.is_some());
        if let Some(p) = found {
            assert_eq!(p.id(), TEST_PROVIDER_ID);
        }

        // Does not claim under non-metal caps
        assert!(reg.find_provider(TEST_KERNEL_ID, &non_metal_caps).is_none());

        // Does not claim unlisted kernel
        assert!(reg.find_provider(OTHER_KERNEL_ID, &metal_caps).is_none());
    }

    #[test]
    fn provider_compile_success_and_failure() {
        let spec = KernelSpec::new(TEST_KERNEL_ID, "fn main() {}");

        let good = MockProvider {
            claimed: vec![TEST_KERNEL_ID],
            should_fail: false,
        };
        let kernel = good.compile(TEST_KERNEL_ID, &spec);
        match kernel {
            Ok(k) => assert_eq!(k.id(), TEST_KERNEL_ID),
            Err(err) => panic!("expected compile success: {err:?}"),
        }

        let bad = MockProvider {
            claimed: vec![TEST_KERNEL_ID],
            should_fail: true,
        };
        let err = bad.compile(TEST_KERNEL_ID, &spec);
        assert!(err.is_err());
    }
}
