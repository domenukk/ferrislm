//! CPU compute device implementation for host-side reference evaluation.

use std::sync::Arc;

use gpu_compute::{
    buffer::{BufferDesc, DeviceBuffer},
    caps::{
        DeviceCaps, GpuArchitecture, MailboxSupport, SubgroupSupport, TUNING_GENERIC,
        UploadStrategy,
    },
    device::{ComputeDevice, DeviceKindHint},
    error::DeviceError,
    kernel::{ComputeKernel, KernelSpec},
    recorder::CommandRecorder,
};

use crate::device::cpu::{
    buffer::CpuBuffer,
    dispatch::{CanonicalKernel, CpuKernel},
    recorder::CpuCommandRecorder,
};

const ERR_KERNEL_NOT_RECOGNIZED: &str = "kernel identifier is not recognized by CpuDevice";

/// Hardware capabilities and execution limits for [`CpuDevice`].
pub const CPU_DEVICE_CAPS: DeviceCaps = DeviceCaps {
    subgroup: SubgroupSupport::CPU_REFERENCE,
    max_storage_buffer_range: u64::MAX >> 1,
    max_buffer_size: u64::MAX >> 1,
    min_storage_buffer_offset_alignment: 256,
    max_bindings_per_dispatch: 16,
    max_push_constant_size: 1024,
    supports_f16: false,
    supports_timestamps: false,
    supports_cooperative_matrix: false,
    supports_cooperative_matrix2: false,
    supports_shader_bfloat16: false,
    supports_metal_objects: false,
    has_integer_dot_product: false,
    max_workgroup_invocations: 1024,
    supports_aliased_storage_bindings: true,
    upload_strategy: UploadStrategy::DirectUnified,
    kind_hint: DeviceKindHint::Cpu,
    mailbox_support: MailboxSupport::PersistentlyMapped,
    vendor_id: 0,
    device_id: 0,
    driver_version: 0,
    architecture: GpuArchitecture::Generic,
    kernel_tuning: TUNING_GENERIC,
};

/// A host CPU reference device implementing [`ComputeDevice`].
///
/// Dispatches look up kernel operations in a table of exact CPU reference functions.
///
/// # Concurrency & Validation Semantics
///
/// `CpuDevice` verifies **dataflow, never concurrency**. It cannot catch missing memory
/// barriers, overlapping writes, race conditions, or subgroup execution assumptions.
/// Conformance and graph validation on GPU backends (e.g. Vulkan) remain mandatory.
#[derive(Debug)]
pub struct CpuDevice {
    caps: DeviceCaps,
    readbacks: gpu_compute::readback::HostReadbackQueue,
    compile_count: std::sync::atomic::AtomicUsize,
}

impl Clone for CpuDevice {
    fn clone(&self) -> Self {
        Self {
            caps: self.caps.clone(),
            readbacks: gpu_compute::readback::HostReadbackQueue::new(),
            compile_count: std::sync::atomic::AtomicUsize::new(
                self.compile_count
                    .load(std::sync::atomic::Ordering::Relaxed),
            ),
        }
    }
}

impl CpuDevice {
    /// Creates a new CPU device instance with standard CPU capabilities.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            caps: CPU_DEVICE_CAPS,
            readbacks: gpu_compute::readback::HostReadbackQueue::new(),
            compile_count: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    /// Creates a new CPU device instance with custom capabilities.
    #[must_use]
    pub const fn with_caps(caps: DeviceCaps) -> Self {
        Self {
            caps,
            readbacks: gpu_compute::readback::HostReadbackQueue::new(),
            compile_count: std::sync::atomic::AtomicUsize::new(0),
        }
    }
}

impl Default for CpuDevice {
    fn default() -> Self {
        Self::new()
    }
}

impl ComputeDevice for CpuDevice {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn name(&self) -> &'static str {
        "cpu"
    }

    fn caps(&self) -> &DeviceCaps {
        &self.caps
    }

    fn memory_usage(&self) -> Option<gpu_compute::caps::MemoryUsage> {
        Some(super::buffer::current_memory_usage())
    }

    fn alloc(&self, desc: &BufferDesc) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        Ok(Arc::new(CpuBuffer::new(desc)))
    }

    fn compile(&self, spec: &KernelSpec<'_>) -> Result<Arc<dyn ComputeKernel>, DeviceError> {
        let canonical =
            CanonicalKernel::try_from(spec.id).map_err(|err| DeviceError::CompilationFailed {
                id: spec.id,
                reason: format!("{ERR_KERNEL_NOT_RECOGNIZED}: '{}' ({err})", spec.id),
            })?;
        let cpu_kernel = CpuKernel::from_spec(canonical, spec)?;
        self.compile_count
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(Arc::new(cpu_kernel))
    }

    fn compile_count(&self) -> usize {
        self.compile_count
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    fn recorder(&self) -> Result<Box<dyn CommandRecorder>, DeviceError> {
        Ok(Box::new(CpuCommandRecorder::new(
            self.caps.max_push_constant_size,
            self.caps.max_bindings_per_dispatch,
        )))
    }

    fn enqueue_read(
        &self,
        buffer: &dyn DeviceBuffer,
        offset: usize,
        len: usize,
    ) -> Result<gpu_compute::ReadbackTicket, DeviceError> {
        self.readbacks.enqueue(buffer, offset, len)
    }

    fn poll_read(
        &self,
        ticket: gpu_compute::ReadbackTicket,
    ) -> Result<Option<Vec<u8>>, DeviceError> {
        self.readbacks.poll(ticket)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::elementwise::ID_SILU;

    #[test]
    fn test_cpu_device_alloc_and_compile() {
        let device = CpuDevice::new();
        assert_eq!(device.caps().kind_hint, DeviceKindHint::Cpu);

        let desc = BufferDesc::storage(64);
        let buf = device.alloc(&desc).unwrap();
        assert_eq!(buf.size_bytes(), 64);

        let spec = KernelSpec::new(ID_SILU, "");
        let kernel = device.compile(&spec).unwrap();
        assert_eq!(kernel.id(), ID_SILU);
    }
}
