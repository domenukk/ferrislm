// verification-level: V5
//! Acceptance test for `L148.E.1` (plan half): [`MatmulPlan::resolve`] returns
//! [`MatmulPlan::CoopMat2Direct`] only when `DeviceCaps::supports_cooperative_matrix2` is set,
//! and [`KernelRegistry::matmul_plan`] never hands the plan to a dispatcher while no provider
//! registers [`KERNEL_ID_QMM_COOPMAT2_DIRECT`] (`docs/design/llama_cpp_parity.md` §2.2).
//!
//! Lives in `flm-ops` (not next to the probe test in `gpu-compute`) because `MatmulPlan` depends
//! on `flm_common::WeightScheme` and `gpu-compute` sits below both crates.
//!
//! `Gate R`: ignoring the capability bit in `resolve` (always taking the KHR branch) fails
//! [`resolve_selects_coop_mat_2_direct_only_when_bit_set`].
#![cfg(test)]

use std::sync::Arc;

use flm_common::WeightScheme;
use flm_ops::registry::{
    COOPMAT_MIN_M, KERNEL_ID_QMM_COOPMAT2_DIRECT, KernelRegistry, MatmulPlan, SMALL_M_MAX,
};
use gpu_compute::{
    DeviceKindHint, MailboxSupport, ReadbackTicket, SubgroupSupport, UploadStrategy,
    buffer::{BufferDesc, DeviceBuffer},
    caps::{DeviceCaps, MemoryUsage},
    device::ComputeDevice,
    error::DeviceError,
    kernel::{ComputeKernel, KernelSpec},
    recorder::CommandRecorder,
};

const AFFINE4: WeightScheme = WeightScheme::Affine4 { group: 64 };
/// Token counts at or above the cooperative-matrix threshold.
const LARGE_M_VALUES: [usize; 3] = [COOPMAT_MIN_M, 64, 512];
/// Token counts strictly between the small-M window and the cooperative-matrix threshold.
const MID_M_VALUES: [usize; 2] = [SMALL_M_MAX + 1, COOPMAT_MIN_M - 1];
/// Stable telemetry identifier the new plan must render as.
const COOP_MAT_2_DIRECT_STR: &str = "coop_mat_2_direct";
/// Kernel id the registry resolves the KHR tier through.
const KERNEL_ID_QMM_4BIT: &str = "qmm_4bit";

/// Which optional cooperative-matrix extensions the mocked device advertises.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CoopmatAdvertised {
    Neither,
    KhrOnly,
    Nv2Only,
    Both,
}

const fn make_caps(advertised: CoopmatAdvertised, integer_dot: bool) -> DeviceCaps {
    let (khr, nv2) = match advertised {
        CoopmatAdvertised::Neither => (false, false),
        CoopmatAdvertised::KhrOnly => (true, false),
        CoopmatAdvertised::Nv2Only => (false, true),
        CoopmatAdvertised::Both => (true, true),
    };
    DeviceCaps {
        subgroup: SubgroupSupport {
            subgroup_size: 32,
            supports_basic: true,
            supports_arithmetic: true,
        },
        max_storage_buffer_range: 128 * 1024 * 1024,
        max_buffer_size: 128 * 1024 * 1024,
        min_storage_buffer_offset_alignment: 64,
        max_bindings_per_dispatch: 8,
        max_push_constant_size: 128,
        supports_f16: true,
        supports_timestamps: false,
        supports_cooperative_matrix: khr,
        supports_cooperative_matrix2: nv2,
        supports_shader_bfloat16: false,
        supports_metal_objects: false,
        has_integer_dot_product: integer_dot,
        max_workgroup_invocations: 256,
        supports_aliased_storage_bindings: true,
        upload_strategy: UploadStrategy::DirectUnified,
        kind_hint: DeviceKindHint::DiscreteGpu,
        mailbox_support: MailboxSupport::PersistentlyMapped,
        vendor_id: 0,
        device_id: 0,
        driver_version: 0,
        architecture: gpu_compute::caps::GpuArchitecture::Generic,
        kernel_tuning: gpu_compute::caps::TUNING_GENERIC,
    }
}

#[test]
fn resolve_selects_coop_mat_2_direct_only_when_bit_set() {
    for integer_dot in [false, true] {
        // Bit set (with or without the KHR bit): every large M resolves to the direct plan.
        for advertised in [CoopmatAdvertised::Nv2Only, CoopmatAdvertised::Both] {
            let caps = make_caps(advertised, integer_dot);
            for m in LARGE_M_VALUES {
                assert_eq!(
                    MatmulPlan::resolve(m, AFFINE4, &caps),
                    MatmulPlan::CoopMat2Direct,
                    "{advertised:?} integer_dot={integer_dot} m={m}"
                );
            }
            // Below the threshold the direct plan is never chosen, like the KHR plan.
            for m in MID_M_VALUES {
                let plan = MatmulPlan::resolve(m, AFFINE4, &caps);
                assert_ne!(
                    plan,
                    MatmulPlan::CoopMat2Direct,
                    "{advertised:?} m={m} is below COOPMAT_MIN_M"
                );
                assert_ne!(plan, MatmulPlan::CoopMat16, "{advertised:?} m={m}");
            }
            assert_eq!(MatmulPlan::resolve(1, AFFINE4, &caps), MatmulPlan::Mmv);
            assert_eq!(
                MatmulPlan::resolve(SMALL_M_MAX, AFFINE4, &caps),
                MatmulPlan::SmallMMmq
            );
        }

        // Bit clear: the direct plan is never produced for any M, whatever else is advertised.
        for advertised in [CoopmatAdvertised::Neither, CoopmatAdvertised::KhrOnly] {
            let caps = make_caps(advertised, integer_dot);
            for m in LARGE_M_VALUES
                .into_iter()
                .chain(MID_M_VALUES)
                .chain([1, SMALL_M_MAX])
            {
                let plan = MatmulPlan::resolve(m, AFFINE4, &caps);
                assert_ne!(
                    plan,
                    MatmulPlan::CoopMat2Direct,
                    "{advertised:?} integer_dot={integer_dot} m={m}"
                );
            }
            let expected_large = if advertised == CoopmatAdvertised::KhrOnly {
                MatmulPlan::CoopMat16
            } else if integer_dot {
                MatmulPlan::IntegerMmq
            } else {
                MatmulPlan::HandTiledWgsl
            };
            assert_eq!(
                MatmulPlan::resolve(COOPMAT_MIN_M, AFFINE4, &caps),
                expected_large,
                "{advertised:?} integer_dot={integer_dot}"
            );
        }
    }
}

#[test]
fn coop_mat_2_direct_has_a_distinct_stable_identifier() {
    assert_eq!(MatmulPlan::CoopMat2Direct.as_str(), COOP_MAT_2_DIRECT_STR);
    assert_ne!(
        MatmulPlan::CoopMat2Direct.as_str(),
        MatmulPlan::CoopMat16.as_str()
    );
}

/// A CPU-backed device that reports caller-chosen [`DeviceCaps`] so the registry's plan gating can
/// be driven without a physical `VK_NV_cooperative_matrix2` part.
#[derive(Debug)]
struct CapsOverrideDevice {
    inner: flm_ops::CpuDevice,
    caps: DeviceCaps,
}

impl ComputeDevice for CapsOverrideDevice {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
    fn caps(&self) -> &DeviceCaps {
        &self.caps
    }
    fn memory_usage(&self) -> Option<MemoryUsage> {
        self.inner.memory_usage()
    }
    fn alloc(&self, desc: &BufferDesc) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        self.inner.alloc(desc)
    }
    fn compile(&self, spec: &KernelSpec<'_>) -> Result<Arc<dyn ComputeKernel>, DeviceError> {
        self.inner.compile(spec)
    }
    fn compile_count(&self) -> usize {
        self.inner.compile_count()
    }
    fn recorder(&self) -> Result<Box<dyn CommandRecorder>, DeviceError> {
        self.inner.recorder()
    }
    fn enqueue_read(
        &self,
        buffer: &dyn DeviceBuffer,
        offset: usize,
        len: usize,
    ) -> Result<ReadbackTicket, DeviceError> {
        self.inner.enqueue_read(buffer, offset, len)
    }
    fn poll_read(&self, ticket: ReadbackTicket) -> Result<Option<Vec<u8>>, DeviceError> {
        self.inner.poll_read(ticket)
    }
}

#[test]
fn registry_downgrades_coop_mat_2_direct_until_a_kernel_is_registered()
-> Result<(), flm_common::Error> {
    let device = Arc::new(CapsOverrideDevice {
        inner: flm_ops::CpuDevice::new(),
        caps: make_caps(CoopmatAdvertised::Both, true),
    });
    let mut reg = KernelRegistry::new_for_device(device)?;

    // The pure resolver picks the direct plan for this device ...
    assert_eq!(
        MatmulPlan::resolve(COOPMAT_MIN_M, AFFINE4, reg.device.caps()),
        MatmulPlan::CoopMat2Direct
    );
    // ... but no provider registers the direct-dequant kernel, so the registry must not
    // hand the plan to a dispatcher; it cascades to the KHR tier exactly like `CoopMat16`.
    assert!(!reg.has_kernel(KERNEL_ID_QMM_COOPMAT2_DIRECT));
    assert_eq!(
        reg.matmul_plan(COOPMAT_MIN_M, AFFINE4),
        MatmulPlan::CoopMat16
    );

    // With the KHR kernel disabled the same cascade reaches integer MMQ, then hand-tiled.
    reg.disable_kernel(KERNEL_ID_QMM_4BIT);
    assert_eq!(
        reg.matmul_plan(COOPMAT_MIN_M, AFFINE4),
        MatmulPlan::IntegerMmq
    );
    reg.disable_kernel("mmq_4bit");
    assert_eq!(
        reg.matmul_plan(COOPMAT_MIN_M, AFFINE4),
        MatmulPlan::HandTiledWgsl
    );
    Ok(())
}
