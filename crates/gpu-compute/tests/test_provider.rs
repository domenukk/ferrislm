// verification-level: V5
//! Conformance and unit tests for `KernelProvider` and `KernelProviderRegistry` (DESIGN §3.5.3, TODO L25.4).
#![cfg(test)]

use std::sync::Arc;

use gpu_compute::{
    ComputeKernel, DeviceCaps, DeviceError, DeviceKindHint, Dispatch, KernelId, KernelProvider,
    KernelProviderRegistry, KernelSpec, ProviderId, SubgroupSupport, UploadStrategy,
};

const PROVIDER_A_ID: ProviderId = ProviderId::new("vendor_accelerator_a");
const PROVIDER_B_ID: ProviderId = ProviderId::new("vendor_accelerator_b");
const KERNEL_QMV: KernelId = KernelId::new("qmv_4bit");
const KERNEL_SWIGLU: KernelId = KernelId::new("swiglu");
const KERNEL_RMSNORM: KernelId = KernelId::new("rmsnorm");

#[derive(Debug)]
struct DummyKernel {
    id: KernelId,
    _tag: &'static str,
}

impl ComputeKernel for DummyKernel {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn id(&self) -> KernelId {
        self.id
    }

    fn workgroup_size(&self) -> [u32; 3] {
        [32, 1, 1]
    }

    fn linear(&self, items: u32) -> Dispatch {
        Dispatch::x(items.div_ceil(32))
    }
}

#[derive(Debug)]
struct DummyProvider {
    id: ProviderId,
    claims: Vec<KernelId>,
    require_metal: bool,
    require_coop: bool,
    fail_on_compile: bool,
}

impl KernelProvider for DummyProvider {
    fn id(&self) -> ProviderId {
        self.id
    }

    fn claims(&self, caps: &DeviceCaps) -> &[KernelId] {
        if self.require_metal && !caps.supports_metal_objects {
            return &[];
        }
        if self.require_coop && !caps.supports_cooperative_matrix {
            return &[];
        }
        &self.claims
    }

    fn compile(
        &self,
        id: KernelId,
        _spec: &KernelSpec<'_>,
    ) -> Result<Arc<dyn ComputeKernel>, DeviceError> {
        if self.fail_on_compile {
            Err(DeviceError::CompilationFailed {
                id,
                reason: format!("provider {} failed compiling kernel", self.id),
            })
        } else {
            Ok(Arc::new(DummyKernel {
                id,
                _tag: self.id.as_str(),
            }))
        }
    }
}

const fn make_caps(metal: bool, coop: bool) -> DeviceCaps {
    DeviceCaps {
        subgroup: SubgroupSupport::CPU_REFERENCE,
        max_storage_buffer_range: 1 << 28,
        max_buffer_size: 1 << 28,
        min_storage_buffer_offset_alignment: 256,
        max_bindings_per_dispatch: 8,
        max_push_constant_size: 128,
        supports_f16: true,
        supports_timestamps: true,
        supports_cooperative_matrix: coop,
        supports_cooperative_matrix2: false,
        supports_shader_bfloat16: false,
        supports_metal_objects: metal,
        has_integer_dot_product: false,
        max_workgroup_invocations: 512,
        supports_aliased_storage_bindings: true,
        upload_strategy: UploadStrategy::DirectUnified,
        kind_hint: DeviceKindHint::IntegratedGpu,
        mailbox_support: gpu_compute::MailboxSupport::FenceFallback,
        vendor_id: 0,
        device_id: 0,
        driver_version: 0,
        architecture: gpu_compute::caps::GpuArchitecture::Generic,
        kernel_tuning: gpu_compute::caps::TUNING_GENERIC,
    }
}

#[test]
fn test_kernel_provider_registry_empty_default() {
    let registry = KernelProviderRegistry::default();
    assert!(registry.is_empty());
    assert_eq!(registry.len(), 0);
    assert_eq!(registry.providers().len(), 0);
    assert_eq!(registry.all_provider_ids().len(), 0);

    let caps = make_caps(true, true);
    assert!(registry.find_provider(KERNEL_QMV, &caps).is_none());
    assert_eq!(registry.active_provider_ids(&caps).len(), 0);
}

#[test]
fn test_kernel_provider_registration_and_chaining() {
    let p_a = Arc::new(DummyProvider {
        id: PROVIDER_A_ID,
        claims: vec![KERNEL_QMV],
        require_metal: false,
        require_coop: false,
        fail_on_compile: false,
    });
    let p_b = Arc::new(DummyProvider {
        id: PROVIDER_B_ID,
        claims: vec![KERNEL_SWIGLU],
        require_metal: true,
        require_coop: false,
        fail_on_compile: false,
    });

    let registry = KernelProviderRegistry::new()
        .with_provider(p_a)
        .with_provider(p_b);

    assert_eq!(registry.len(), 2);
    assert!(!registry.is_empty());
    let ids = registry.all_provider_ids();
    assert_eq!(ids.len(), 2);
    assert_eq!(ids[0], PROVIDER_A_ID);
    assert_eq!(ids[1], PROVIDER_B_ID);
}

#[test]
fn test_kernel_provider_claims_gated_by_caps() {
    let p_metal = Arc::new(DummyProvider {
        id: PROVIDER_A_ID,
        claims: vec![KERNEL_QMV],
        require_metal: true,
        require_coop: false,
        fail_on_compile: false,
    });
    let p_coop = Arc::new(DummyProvider {
        id: PROVIDER_B_ID,
        claims: vec![KERNEL_SWIGLU],
        require_metal: false,
        require_coop: true,
        fail_on_compile: false,
    });

    let mut registry = KernelProviderRegistry::new();
    registry.register(p_metal);
    registry.register(p_coop);

    // Caps with neither metal nor cooperative matrix
    let base_caps = make_caps(false, false);
    assert!(registry.find_provider(KERNEL_QMV, &base_caps).is_none());
    assert!(registry.find_provider(KERNEL_SWIGLU, &base_caps).is_none());
    assert_eq!(registry.active_provider_ids(&base_caps).len(), 0);

    // Caps with Metal objects enabled
    let metal_caps = make_caps(true, false);
    let found_metal = registry.find_provider(KERNEL_QMV, &metal_caps);
    assert!(found_metal.is_some());
    if let Some(p) = found_metal {
        assert_eq!(p.id(), PROVIDER_A_ID);
    }
    assert!(registry.find_provider(KERNEL_SWIGLU, &metal_caps).is_none());
    assert_eq!(
        registry.active_provider_ids(&metal_caps),
        vec![PROVIDER_A_ID]
    );

    // Caps with Cooperative matrix enabled
    let coop_caps = make_caps(false, true);
    assert!(registry.find_provider(KERNEL_QMV, &coop_caps).is_none());
    let found_coop = registry.find_provider(KERNEL_SWIGLU, &coop_caps);
    assert!(found_coop.is_some());
    if let Some(p) = found_coop {
        assert_eq!(p.id(), PROVIDER_B_ID);
    }
    assert_eq!(
        registry.active_provider_ids(&coop_caps),
        vec![PROVIDER_B_ID]
    );

    // Caps with both enabled
    let both_caps = make_caps(true, true);
    assert_eq!(
        registry.active_provider_ids(&both_caps),
        vec![PROVIDER_A_ID, PROVIDER_B_ID]
    );
}

#[test]
fn test_kernel_provider_compile_and_dispatch() {
    let provider = DummyProvider {
        id: PROVIDER_A_ID,
        claims: vec![KERNEL_QMV],
        require_metal: false,
        require_coop: false,
        fail_on_compile: false,
    };
    let spec = KernelSpec::new(KERNEL_QMV, "fn main() {}");
    let compiled = provider.compile(KERNEL_QMV, &spec);
    match compiled {
        Ok(kernel) => {
            assert_eq!(kernel.id(), KERNEL_QMV);
            assert_eq!(kernel.workgroup_size(), [32, 1, 1]);
            assert_eq!(kernel.linear(64), Dispatch::x(2));
        }
        Err(err) => panic!("expected successful compile: {err:?}"),
    }

    let failing_provider = DummyProvider {
        id: PROVIDER_B_ID,
        claims: vec![KERNEL_RMSNORM],
        require_metal: false,
        require_coop: false,
        fail_on_compile: true,
    };
    let failed = failing_provider.compile(KERNEL_RMSNORM, &spec);
    assert!(failed.is_err());
}
