//! Unit tests for `ComputeDevice` wrappers and metrics.

use super::*;

#[derive(Debug)]
struct ForwardingTestDevice {
    caps: DeviceCaps,
    zero_copy_supported: bool,
    queues: usize,
    chunk_alloc_calls: core::sync::atomic::AtomicUsize,
}

impl ComputeDevice for ForwardingTestDevice {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
    fn caps(&self) -> &DeviceCaps {
        &self.caps
    }
    fn alloc(&self, desc: &BufferDesc) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        Err(DeviceError::AllocationFailed {
            size_bytes: desc.size_bytes,
            reason: "ForwardingTestDevice does not allocate buffers".to_owned(),
        })
    }
    fn alloc_init_chunks(
        &self,
        desc: &BufferDesc,
        _chunk_bytes: usize,
        _init_chunk: &mut dyn FnMut(usize, &mut [u8]),
    ) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        self.chunk_alloc_calls.fetch_add(1, Ordering::Relaxed);
        Err(DeviceError::AllocationFailed {
            size_bytes: desc.size_bytes,
            reason: "ForwardingTestDevice recorded alloc_init_chunks".to_owned(),
        })
    }
    fn can_import_host_pages_zero_copy(&self, bytes: &[u8]) -> bool {
        self.zero_copy_supported && !bytes.is_empty()
    }
    fn compile(&self, spec: &KernelSpec<'_>) -> Result<Arc<dyn ComputeKernel>, DeviceError> {
        Err(DeviceError::CompilationFailed {
            id: spec.id,
            reason: "ForwardingTestDevice does not compile kernels".to_owned(),
        })
    }
    fn recorder(&self) -> Result<Box<dyn CommandRecorder>, DeviceError> {
        Err(DeviceError::Backend {
            message: "ForwardingTestDevice does not record commands".to_owned(),
        })
    }
    fn queue_count(&self) -> usize {
        self.queues
    }
    fn enqueue_read(
        &self,
        _buffer: &dyn DeviceBuffer,
        _offset: usize,
        _len: usize,
    ) -> Result<ReadbackTicket, DeviceError> {
        Err(DeviceError::Backend {
            message: "ForwardingTestDevice does not enqueue reads".to_owned(),
        })
    }
    fn poll_read(&self, _ticket: ReadbackTicket) -> Result<Option<Vec<u8>>, DeviceError> {
        Ok(None)
    }
}

#[test]
fn device_kind_hints_are_distinct() {
    assert_ne!(DeviceKindHint::DiscreteGpu, DeviceKindHint::IntegratedGpu);
    assert_ne!(DeviceKindHint::IntegratedGpu, DeviceKindHint::Cpu);
    assert_ne!(DeviceKindHint::VirtualGpu, DeviceKindHint::Other);
}

#[test]
fn readback_tickets_are_unique_and_monotonic() {
    let t1 = ReadbackTicket::next();
    let t2 = ReadbackTicket::next();
    assert!(t2.id() > t1.id());
}

#[test]
fn pipeline_tracking_device_forwards_zero_copy_and_queue_count() {
    let caps = DeviceCaps {
        subgroup: crate::SubgroupSupport::CPU_REFERENCE,
        max_storage_buffer_range: 1 << 20,
        max_buffer_size: 1 << 20,
        min_storage_buffer_offset_alignment: 256,
        max_bindings_per_dispatch: 8,
        max_push_constant_size: 128,
        supports_f16: false,
        supports_timestamps: false,
        supports_cooperative_matrix: false,
        supports_cooperative_matrix2: false,
        supports_shader_bfloat16: false,
        supports_metal_objects: false,
        has_integer_dot_product: false,
        max_workgroup_invocations: 256,
        supports_aliased_storage_bindings: true,
        mailbox_support: crate::MailboxSupport::PersistentlyMapped,
        upload_strategy: crate::UploadStrategy::DirectUnified,
        kind_hint: DeviceKindHint::Cpu,
        vendor_id: 0,
        device_id: 0,
        driver_version: 0,
        architecture: crate::caps::GpuArchitecture::Generic,
        kernel_tuning: crate::caps::GpuArchitecture::Generic.kernel_tuning(),
    };
    let inner_raw = Arc::new(ForwardingTestDevice {
        caps,
        zero_copy_supported: true,
        queues: 2,
        chunk_alloc_calls: core::sync::atomic::AtomicUsize::new(0),
    });
    let inner_cloned = Arc::clone(&inner_raw);
    let inner: Arc<dyn ComputeDevice> = inner_cloned;
    let wrapper = PipelineTrackingDevice::new(inner);
    assert!(wrapper.can_import_host_pages_zero_copy(&[1, 2, 3, 4]));
    assert!(!wrapper.can_import_host_pages_zero_copy(&[]));
    assert_eq!(wrapper.queue_count(), 2);
    let err = wrapper
        .alloc_init_chunks(&BufferDesc::storage(16), 8, &mut |_off, _dst| {})
        .expect_err("ForwardingTestDevice should fail after recording forwarding");
    assert!(
        matches!(err, DeviceError::AllocationFailed { .. }),
        "unexpected error: {err}"
    );
    assert_eq!(
        inner_raw.chunk_alloc_calls.load(Ordering::Relaxed),
        1,
        "PipelineTrackingDevice must forward alloc_init_chunks to inner device"
    );
}

#[test]
fn pipeline_tracking_device_does_not_count_failed_compiles() {
    let before = pipeline_compiles_total();
    let stub = Arc::new(ForwardingTestDevice {
        caps: crate::caps::stub_test_caps(),
        zero_copy_supported: false,
        queues: 1,
        chunk_alloc_calls: core::sync::atomic::AtomicUsize::new(0),
    });
    let tracking = PipelineTrackingDevice::new(stub);
    let spec = KernelSpec::new(crate::kernel::KernelId::new("failing_kernel"), "bad wgsl");
    assert!(tracking.compile(&spec).is_err());
    assert_eq!(
        pipeline_compiles_total(),
        before,
        "failed inner.compile() must not increment pipeline_compiles_total"
    );
}
