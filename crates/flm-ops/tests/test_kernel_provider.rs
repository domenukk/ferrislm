// verification-level: V2
//! Integration tests for the `KernelProvider` seam, fallback mechanism, and active provider tracking (DESIGN §3.5.3, TODO L25.4).
#![cfg(test)]

use std::sync::Arc;

use flm_ops::{
    CpuDevice, DType, KernelRegistry,
    device::cpu::device::CPU_DEVICE_CAPS,
    kernels::{
        elementwise::{ElementwiseParams, ID_GELU_ERF, ID_SILU, ID_SWIGLU},
        qgemm::ID_QMV_4BIT,
    },
};
use gpu_compute::{
    buffer::{BufferDesc, BufferRef},
    caps::DeviceCaps,
    device::ComputeDevice,
    dispatch::Dispatch,
    error::DeviceError,
    kernel::{ComputeKernel, KernelId, KernelSpec},
    provider::{KernelProvider, KernelProviderRegistry, ProviderId},
};

const MOCK_PROVIDER_A_ID: ProviderId = ProviderId::new("mock_vendor_a");
const MOCK_PROVIDER_B_ID: ProviderId = ProviderId::new("mock_vendor_b");

#[derive(Debug)]
struct MockKernel {
    id: KernelId,
}

impl ComputeKernel for MockKernel {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn id(&self) -> KernelId {
        self.id
    }

    fn workgroup_size(&self) -> [u32; 3] {
        [64, 1, 1]
    }
}

#[derive(Debug)]
struct MockVendorProvider {
    id: ProviderId,
    claimed: Vec<KernelId>,
    should_fail: bool,
    requires_metal: bool,
}

impl KernelProvider for MockVendorProvider {
    fn id(&self) -> ProviderId {
        self.id
    }

    fn claims(&self, caps: &DeviceCaps) -> &[KernelId] {
        if self.requires_metal && !caps.supports_metal_objects {
            return &[];
        }
        &self.claimed
    }

    fn compile(
        &self,
        id: KernelId,
        _spec: &KernelSpec<'_>,
    ) -> Result<Arc<dyn ComputeKernel>, DeviceError> {
        if self.should_fail {
            Err(DeviceError::CompilationFailed {
                id,
                reason: format!("provider {} forced failure for kernel {}", self.id, id),
            })
        } else {
            Ok(Arc::new(MockKernel { id }))
        }
    }
}

fn execute_silu_and_verify(
    device: &dyn ComputeDevice,
    kernel: &dyn ComputeKernel,
) -> Result<(), Box<dyn std::error::Error>> {
    let n = 4usize;
    let n_u32 = u32::try_from(n)?;
    let desc = BufferDesc::storage((n * size_of::<f32>()) as u64);
    let in_buf = device.alloc(&desc)?;
    let out_buf = device.alloc(&desc)?;

    let input_vals = [0.0f32, 1.0, -1.0, 2.0];
    in_buf.write_bytes(0, bytemuck::cast_slice(&input_vals))?;

    let mut recorder = device.recorder()?;
    let in_ref = BufferRef::entire(in_buf.as_ref());
    let out_ref = BufferRef::entire(out_buf.as_ref());
    let params = ElementwiseParams {
        num_elements: n_u32,
        alpha: 0.0,
    };

    recorder.dispatch(
        kernel,
        Dispatch::linear(n_u32),
        &[in_ref, out_ref],
        bytemuck::bytes_of(&params),
    )?;

    let mut output_vals = [0.0f32; 4];
    out_buf.read_bytes(0, bytemuck::cast_slice_mut(&mut output_vals))?;

    let expected_0 = 0.0 * (1.0 / (1.0 + (-0.0f32).exp()));
    let expected_1 = 1.0 * (1.0 / (1.0 + (-1.0f32).exp()));
    let out0 = *output_vals.first().ok_or("missing idx 0")?;
    let out1 = *output_vals.get(1).ok_or("missing idx 1")?;
    assert!((out0 - expected_0).abs() < 1e-5);
    assert!((out1 - expected_1).abs() < 1e-5);
    Ok(())
}

#[test]
fn test_kernel_provider_default_empty_registry() -> Result<(), Box<dyn std::error::Error>> {
    let device = Arc::new(CpuDevice::new());
    let registry = KernelRegistry::new_with_providers(
        device.clone(),
        DType::F32,
        KernelProviderRegistry::new(),
    )?;

    assert!(
        registry.active_providers().is_empty(),
        "default KernelRegistry must have zero active providers"
    );
    assert!(
        registry.providers().is_empty(),
        "default provider registry must be empty"
    );

    execute_silu_and_verify(device.as_ref(), registry.silu.as_ref())
}

#[test]
fn test_kernel_provider_override_and_active_providers() -> Result<(), Box<dyn std::error::Error>> {
    let device = Arc::new(CpuDevice::new());
    let mut providers = KernelProviderRegistry::new();
    providers.register(Arc::new(MockVendorProvider {
        id: MOCK_PROVIDER_A_ID,
        claimed: vec![ID_SILU, ID_SWIGLU],
        should_fail: false,
        requires_metal: false,
    }));

    let registry = KernelRegistry::new_with_providers(device.clone(), DType::F32, providers)?;

    assert_eq!(
        registry.active_providers(),
        &[MOCK_PROVIDER_A_ID],
        "active_providers must contain registered provider that claimed kernels"
    );
    assert_eq!(registry.silu.id(), ID_SILU);
    assert_eq!(registry.swiglu.id(), ID_SWIGLU);

    // Verify mock kernel runs through device
    execute_silu_and_verify(device.as_ref(), registry.silu.as_ref())
}

#[test]
fn test_kernel_provider_compilation_failure_fallback_to_wgsl()
-> Result<(), Box<dyn std::error::Error>> {
    let device = Arc::new(CpuDevice::new());
    let mut providers = KernelProviderRegistry::new();
    providers.register(Arc::new(MockVendorProvider {
        id: MOCK_PROVIDER_A_ID,
        claimed: vec![ID_SILU],
        should_fail: true,
        requires_metal: false,
    }));

    // Registry build must NOT fail when a provider fails to compile; it falls back to WGSL/baseline.
    let registry = KernelRegistry::new_with_providers(device.clone(), DType::F32, providers)?;

    assert!(
        registry.active_providers().is_empty(),
        "failed provider must not be recorded in active_providers"
    );
    assert_eq!(registry.silu.id(), ID_SILU);

    // Baseline kernel must still work properly
    execute_silu_and_verify(device.as_ref(), registry.silu.as_ref())
}

#[test]
fn test_kernel_provider_device_caps_gating() -> Result<(), Box<dyn std::error::Error>> {
    let mut providers = KernelProviderRegistry::new();
    providers.register(Arc::new(MockVendorProvider {
        id: MOCK_PROVIDER_A_ID,
        claimed: vec![ID_QMV_4BIT],
        should_fail: false,
        requires_metal: true,
    }));

    // Case A: Device without metal objects support does not claim provider
    let standard_device = Arc::new(CpuDevice::new());
    let reg_standard =
        KernelRegistry::new_with_providers(standard_device, DType::F32, providers.clone())?;
    assert!(
        reg_standard.active_providers().is_empty(),
        "active_providers must be empty when capabilities are not met"
    );

    // Case B: Device with metal objects support claims provider
    let mut metal_caps = CPU_DEVICE_CAPS;
    metal_caps.supports_metal_objects = true;
    let metal_device = Arc::new(CpuDevice::with_caps(metal_caps));
    let reg_metal = KernelRegistry::new_with_providers(metal_device, DType::F32, providers)?;
    assert_eq!(
        reg_metal.active_providers(),
        &[MOCK_PROVIDER_A_ID],
        "active_providers must contain provider when capabilities are met"
    );
    Ok(())
}

#[test]
fn test_kernel_provider_multi_provider_priority() -> Result<(), Box<dyn std::error::Error>> {
    let device = Arc::new(CpuDevice::new());
    let mut providers = KernelProviderRegistry::new();
    providers.register(Arc::new(MockVendorProvider {
        id: MOCK_PROVIDER_A_ID,
        claimed: vec![ID_SILU, ID_GELU_ERF],
        should_fail: false,
        requires_metal: false,
    }));
    providers.register(Arc::new(MockVendorProvider {
        id: MOCK_PROVIDER_B_ID,
        claimed: vec![ID_SILU, ID_SWIGLU],
        should_fail: false,
        requires_metal: false,
    }));

    let registry = KernelRegistry::new_with_providers(device, DType::F32, providers)?;

    assert_eq!(
        registry.active_providers().len(),
        2,
        "both providers should be active across claimed kernels"
    );
    assert!(registry.active_providers().contains(&MOCK_PROVIDER_A_ID));
    assert!(registry.active_providers().contains(&MOCK_PROVIDER_B_ID));
    Ok(())
}
