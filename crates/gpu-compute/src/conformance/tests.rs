//! Unit tests for the backend conformance suite.

use std::sync::{Arc, Mutex, atomic::AtomicU64};

use super::*;
use crate::{
    caps::{GpuArchitecture, MailboxSupport, SubgroupSupport, UploadStrategy},
    device::{DeviceKindHint, ReadbackTicket},
    kernel::KernelSpec,
    readback::HostReadbackQueue,
    recorder::{CommandRecorder, Submission},
};

#[derive(Debug)]
struct MockBuffer {
    handle: BufferHandle,
    data: Mutex<Vec<u8>>,
}

impl crate::buffer::DeviceBuffer for MockBuffer {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn handle(&self) -> BufferHandle {
        self.handle
    }

    fn size_bytes(&self) -> u64 {
        let data_len = match self.data.lock() {
            Ok(guard) => guard.len(),
            Err(poisoned) => poisoned.into_inner().len(),
        };
        u64::try_from(data_len).expect("MockBuffer data length fits in u64")
    }

    fn write_bytes(&self, offset: u64, data: &[u8]) -> Result<(), DeviceError> {
        let start = usize::try_from(offset).map_err(|e| DeviceError::Backend {
            message: e.to_string(),
        })?;
        let data_len = data.len();
        let data_len_u64 = u64::try_from(data_len).map_err(|e| DeviceError::Backend {
            message: e.to_string(),
        })?;
        let mut guard = self.data.lock().map_err(|e| DeviceError::Backend {
            message: e.to_string(),
        })?;
        let total = u64::try_from(guard.len()).map_err(|e| DeviceError::Backend {
            message: e.to_string(),
        })?;
        let end = offset
            .checked_add(data_len_u64)
            .ok_or(DeviceError::OutOfBounds {
                offset,
                size: data_len_u64,
                buffer_size: total,
            })?;
        if end > total {
            return Err(DeviceError::OutOfBounds {
                offset,
                size: data_len_u64,
                buffer_size: total,
            });
        }
        let end_idx = start
            .checked_add(data_len)
            .ok_or(DeviceError::OutOfBounds {
                offset,
                size: data_len_u64,
                buffer_size: total,
            })?;
        guard[start..end_idx].copy_from_slice(data);
        drop(guard);
        Ok(())
    }

    fn read_bytes(&self, offset: u64, out: &mut [u8]) -> Result<(), DeviceError> {
        let start = usize::try_from(offset).map_err(|e| DeviceError::Backend {
            message: e.to_string(),
        })?;
        let out_len = out.len();
        let out_len_u64 = u64::try_from(out_len).map_err(|e| DeviceError::Backend {
            message: e.to_string(),
        })?;
        let guard = self.data.lock().map_err(|e| DeviceError::Backend {
            message: e.to_string(),
        })?;
        let total = u64::try_from(guard.len()).map_err(|e| DeviceError::Backend {
            message: e.to_string(),
        })?;
        let end = offset
            .checked_add(out_len_u64)
            .ok_or(DeviceError::OutOfBounds {
                offset,
                size: out_len_u64,
                buffer_size: total,
            })?;
        if end > total {
            return Err(DeviceError::OutOfBounds {
                offset,
                size: out_len_u64,
                buffer_size: total,
            });
        }
        let end_idx = start.checked_add(out_len).ok_or(DeviceError::OutOfBounds {
            offset,
            size: out_len_u64,
            buffer_size: total,
        })?;
        out.copy_from_slice(&guard[start..end_idx]);
        drop(guard);
        Ok(())
    }
}

#[derive(Debug)]
struct MockRecorder {
    max_push: usize,
}

impl CommandRecorder for MockRecorder {
    fn dispatch(
        &mut self,
        _kernel: &dyn ComputeKernel,
        _grid: Dispatch,
        _bindings: &[BufferRef<'_>],
        params: &[u8],
    ) -> Result<(), DeviceError> {
        if params.len() > self.max_push {
            return Err(DeviceError::ParamsSizeExceeded {
                actual: params.len(),
                max: self.max_push,
            });
        }
        Ok(())
    }

    fn barrier(&mut self, _src: Stage, _dst: Stage) -> Result<(), DeviceError> {
        Ok(())
    }

    fn copy(&mut self, src: BufferRef<'_>, dst: BufferRef<'_>) -> Result<(), DeviceError> {
        if src.len_bytes != dst.len_bytes {
            return Err(DeviceError::OutOfBounds {
                offset: src.offset_bytes,
                size: src.len_bytes,
                buffer_size: src.buffer.size_bytes(),
            });
        }
        let copy_len = usize::try_from(src.len_bytes).map_err(|e| DeviceError::Backend {
            message: e.to_string(),
        })?;
        let mut data = vec![0u8; copy_len];
        src.buffer.read_bytes(src.offset_bytes, &mut data)?;
        dst.buffer.write_bytes(dst.offset_bytes, &data)?;
        Ok(())
    }

    fn submit(self: Box<Self>) -> Result<Box<dyn Submission>, DeviceError> {
        Ok(Box::new(MockSubmission))
    }
}

#[derive(Debug)]
struct MockSubmission;

impl Submission for MockSubmission {
    fn wait(&mut self) -> Result<(), DeviceError> {
        Ok(())
    }

    fn is_complete(&self) -> Result<bool, DeviceError> {
        Ok(true)
    }
}

#[derive(Debug)]
struct MockDevice {
    caps: DeviceCaps,
    next_handle: AtomicU64,
    readbacks: HostReadbackQueue,
}

impl MockDevice {
    fn valid() -> Self {
        Self {
            caps: DeviceCaps {
                subgroup: SubgroupSupport {
                    subgroup_size: 32,
                    supports_basic: true,
                    supports_arithmetic: true,
                },
                max_storage_buffer_range: 65_536,
                max_buffer_size: 65_536,
                min_storage_buffer_offset_alignment: 256,
                max_bindings_per_dispatch: 4,
                max_push_constant_size: 128,
                supports_f16: true,
                supports_timestamps: true,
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
                kernel_tuning: GpuArchitecture::Generic.kernel_tuning(),
            },
            next_handle: AtomicU64::new(1),
            readbacks: HostReadbackQueue::new(),
        }
    }
}

impl ComputeDevice for MockDevice {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn caps(&self) -> &DeviceCaps {
        &self.caps
    }

    fn alloc(&self, desc: &BufferDesc) -> Result<Arc<dyn crate::DeviceBuffer>, DeviceError> {
        let handle = self
            .next_handle
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let len = usize::try_from(desc.size_bytes).map_err(|e| DeviceError::AllocationFailed {
            size_bytes: desc.size_bytes,
            reason: e.to_string(),
        })?;
        Ok(Arc::new(MockBuffer {
            handle: BufferHandle(handle),
            data: Mutex::new(vec![0u8; len]),
        }))
    }

    fn compile(&self, spec: &KernelSpec<'_>) -> Result<Arc<dyn ComputeKernel>, DeviceError> {
        Err(DeviceError::CompilationFailed {
            id: spec.id,
            reason: "MockDevice does not compile shaders".to_owned(),
        })
    }

    fn recorder(&self) -> Result<Box<dyn CommandRecorder>, DeviceError> {
        Ok(Box::new(MockRecorder {
            max_push: self.caps.max_push_constant_size,
        }))
    }

    fn enqueue_read(
        &self,
        buffer: &dyn crate::DeviceBuffer,
        offset: usize,
        len: usize,
    ) -> Result<ReadbackTicket, DeviceError> {
        self.readbacks.enqueue(buffer, offset, len)
    }

    fn poll_read(&self, ticket: ReadbackTicket) -> Result<Option<Vec<u8>>, DeviceError> {
        self.readbacks.poll(ticket)
    }
}

#[test]
fn mock_device_passes_full_conformance() {
    let dev = MockDevice::valid();
    assert!(run_conformance(&dev).is_ok());
}

#[test]
fn caps_subgroup_size_zero_rejected() {
    let mut dev = MockDevice::valid();
    dev.caps.subgroup.subgroup_size = 0;
    let err = check_caps_self_consistency(dev.caps());
    assert!(matches!(err, Err(DeviceError::ExecutionFailed { .. })));
}

#[test]
fn caps_subgroup_size_non_power_of_two_rejected() {
    let mut dev = MockDevice::valid();
    dev.caps.subgroup.subgroup_size = 3;
    let err = check_caps_self_consistency(dev.caps());
    assert!(matches!(err, Err(DeviceError::ExecutionFailed { .. })));
}

#[test]
fn caps_subgroup_arithmetic_without_basic_rejected() {
    let mut dev = MockDevice::valid();
    dev.caps.subgroup.supports_basic = false;
    dev.caps.subgroup.supports_arithmetic = true;
    let err = check_caps_self_consistency(dev.caps());
    assert!(matches!(err, Err(DeviceError::ExecutionFailed { .. })));
}

#[test]
fn caps_subgroup_disabled_is_valid() {
    let mut dev = MockDevice::valid();
    dev.caps.subgroup.subgroup_size = 1;
    dev.caps.subgroup.supports_basic = false;
    dev.caps.subgroup.supports_arithmetic = false;
    assert!(check_caps_self_consistency(dev.caps()).is_ok());
}

#[test]
fn caps_storage_range_too_small_rejected() {
    let mut dev = MockDevice::valid();
    dev.caps.max_storage_buffer_range = 65_535;
    let err = check_caps_self_consistency(dev.caps());
    assert!(matches!(err, Err(DeviceError::ExecutionFailed { .. })));
}

#[test]
fn caps_push_constants_too_small_rejected() {
    let mut dev = MockDevice::valid();
    dev.caps.max_push_constant_size = 127;
    let err = check_caps_self_consistency(dev.caps());
    assert!(matches!(err, Err(DeviceError::ExecutionFailed { .. })));
}

#[test]
fn caps_bindings_per_dispatch_too_small_rejected() {
    let mut dev = MockDevice::valid();
    dev.caps.max_bindings_per_dispatch = 3;
    let err = check_caps_self_consistency(dev.caps());
    assert!(matches!(err, Err(DeviceError::ExecutionFailed { .. })));
}

const ERR_MOCK_CORRUPT_COMPILE: &str = "CorruptBufferDevice does not compile shaders";
const ERR_MOCK_UNCHECKED_COMPILE: &str = "UncheckedDevice does not compile shaders";

#[derive(Debug)]
struct CorruptBuffer {
    handle: BufferHandle,
}

impl crate::buffer::DeviceBuffer for CorruptBuffer {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
    fn handle(&self) -> BufferHandle {
        self.handle
    }
    fn size_bytes(&self) -> u64 {
        ROUNDTRIP_BUFFER_SIZE
    }
    fn write_bytes(&self, _offset: u64, _data: &[u8]) -> Result<(), DeviceError> {
        Ok(())
    }
    fn read_bytes(&self, _offset: u64, out: &mut [u8]) -> Result<(), DeviceError> {
        out.fill(0);
        Ok(())
    }
}

#[derive(Debug)]
struct CorruptBufferDevice {
    caps: DeviceCaps,
    readbacks: HostReadbackQueue,
}

impl ComputeDevice for CorruptBufferDevice {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
    fn caps(&self) -> &DeviceCaps {
        &self.caps
    }
    fn alloc(&self, _desc: &BufferDesc) -> Result<Arc<dyn crate::DeviceBuffer>, DeviceError> {
        Ok(Arc::new(CorruptBuffer {
            handle: BufferHandle(1),
        }))
    }
    fn compile(&self, spec: &KernelSpec<'_>) -> Result<Arc<dyn ComputeKernel>, DeviceError> {
        Err(DeviceError::CompilationFailed {
            id: spec.id,
            reason: ERR_MOCK_CORRUPT_COMPILE.to_owned(),
        })
    }
    fn recorder(&self) -> Result<Box<dyn CommandRecorder>, DeviceError> {
        Ok(Box::new(MockRecorder {
            max_push: self.caps.max_push_constant_size,
        }))
    }

    fn enqueue_read(
        &self,
        buffer: &dyn crate::DeviceBuffer,
        offset: usize,
        len: usize,
    ) -> Result<ReadbackTicket, DeviceError> {
        self.readbacks.enqueue(buffer, offset, len)
    }

    fn poll_read(&self, ticket: ReadbackTicket) -> Result<Option<Vec<u8>>, DeviceError> {
        self.readbacks.poll(ticket)
    }
}

#[test]
fn roundtrip_data_mismatch_fails_conformance() {
    let dev = CorruptBufferDevice {
        caps: MockDevice::valid().caps,
        readbacks: HostReadbackQueue::new(),
    };
    let err = check_alloc_write_read_roundtrip(&dev);
    assert!(matches!(err, Err(DeviceError::ExecutionFailed { .. })));
}

#[derive(Debug)]
struct NoBoundsCheckBuffer {
    handle: BufferHandle,
}

impl crate::buffer::DeviceBuffer for NoBoundsCheckBuffer {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
    fn handle(&self) -> BufferHandle {
        self.handle
    }
    fn size_bytes(&self) -> u64 {
        ROUNDTRIP_BUFFER_SIZE
    }
    fn write_bytes(&self, _offset: u64, _data: &[u8]) -> Result<(), DeviceError> {
        Ok(())
    }
    fn read_bytes(&self, offset: u64, out: &mut [u8]) -> Result<(), DeviceError> {
        if offset == 0 {
            out.copy_from_slice(&TEST_PATTERN_8B);
        } else {
            out.copy_from_slice(&TEST_PATTERN_ALT_8B);
        }
        Ok(())
    }
}

#[derive(Debug)]
struct NoBoundsCheckDevice {
    caps: DeviceCaps,
    readbacks: HostReadbackQueue,
}

impl ComputeDevice for NoBoundsCheckDevice {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
    fn caps(&self) -> &DeviceCaps {
        &self.caps
    }
    fn alloc(&self, _desc: &BufferDesc) -> Result<Arc<dyn crate::DeviceBuffer>, DeviceError> {
        Ok(Arc::new(NoBoundsCheckBuffer {
            handle: BufferHandle(1),
        }))
    }
    fn compile(&self, spec: &KernelSpec<'_>) -> Result<Arc<dyn ComputeKernel>, DeviceError> {
        Err(DeviceError::CompilationFailed {
            id: spec.id,
            reason: ERR_MOCK_UNCHECKED_COMPILE.to_owned(),
        })
    }
    fn recorder(&self) -> Result<Box<dyn CommandRecorder>, DeviceError> {
        Ok(Box::new(MockRecorder {
            max_push: self.caps.max_push_constant_size,
        }))
    }

    fn enqueue_read(
        &self,
        buffer: &dyn crate::DeviceBuffer,
        offset: usize,
        len: usize,
    ) -> Result<ReadbackTicket, DeviceError> {
        self.readbacks.enqueue(buffer, offset, len)
    }

    fn poll_read(&self, ticket: ReadbackTicket) -> Result<Option<Vec<u8>>, DeviceError> {
        self.readbacks.poll(ticket)
    }
}

#[test]
fn sub_buffer_oob_write_acceptance_fails_conformance() {
    let dev = NoBoundsCheckDevice {
        caps: MockDevice::valid().caps,
        readbacks: HostReadbackQueue::new(),
    };
    let err = check_sub_buffer_offsets_and_bounds(&dev);
    assert!(matches!(err, Err(DeviceError::ExecutionFailed { .. })));
}

#[derive(Debug)]
struct UncheckedRecorder;

impl CommandRecorder for UncheckedRecorder {
    fn dispatch(
        &mut self,
        _kernel: &dyn ComputeKernel,
        _grid: Dispatch,
        _bindings: &[BufferRef<'_>],
        _params: &[u8],
    ) -> Result<(), DeviceError> {
        Ok(())
    }
    fn barrier(&mut self, _src: Stage, _dst: Stage) -> Result<(), DeviceError> {
        Ok(())
    }
    fn copy(&mut self, _src: BufferRef<'_>, _dst: BufferRef<'_>) -> Result<(), DeviceError> {
        Ok(())
    }
    fn submit(self: Box<Self>) -> Result<Box<dyn Submission>, DeviceError> {
        Ok(Box::new(MockSubmission))
    }
}

#[derive(Debug)]
struct UncheckedParamsDevice {
    mock: MockDevice,
}

impl ComputeDevice for UncheckedParamsDevice {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
    fn caps(&self) -> &DeviceCaps {
        self.mock.caps()
    }
    fn alloc(&self, desc: &BufferDesc) -> Result<Arc<dyn crate::DeviceBuffer>, DeviceError> {
        self.mock.alloc(desc)
    }
    fn compile(&self, spec: &KernelSpec<'_>) -> Result<Arc<dyn ComputeKernel>, DeviceError> {
        self.mock.compile(spec)
    }
    fn recorder(&self) -> Result<Box<dyn CommandRecorder>, DeviceError> {
        Ok(Box::new(UncheckedRecorder))
    }

    fn enqueue_read(
        &self,
        buffer: &dyn crate::DeviceBuffer,
        offset: usize,
        len: usize,
    ) -> Result<ReadbackTicket, DeviceError> {
        self.mock.enqueue_read(buffer, offset, len)
    }

    fn poll_read(&self, ticket: ReadbackTicket) -> Result<Option<Vec<u8>>, DeviceError> {
        self.mock.poll_read(ticket)
    }
}

#[test]
fn oversized_params_acceptance_fails_conformance() {
    let dev = UncheckedParamsDevice {
        mock: MockDevice::valid(),
    };
    let err = check_params_size_validation(&dev);
    assert!(matches!(err, Err(DeviceError::ExecutionFailed { .. })));
}
