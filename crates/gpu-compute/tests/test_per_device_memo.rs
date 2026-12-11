// verification-level: V5
//! `PerDevice` memoizes one value per live device and forgets devices once they drop.

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use gpu_compute::{
    ComputeDevice, ComputeKernel, DeviceBuffer, DeviceCaps, DeviceError, KernelSpec, PerDevice,
    ReadbackTicket, recorder::CommandRecorder,
};

#[derive(Debug)]
struct StubDevice {
    caps: DeviceCaps,
}

impl ComputeDevice for StubDevice {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
    fn caps(&self) -> &DeviceCaps {
        &self.caps
    }
    fn alloc(&self, desc: &gpu_compute::BufferDesc) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        Err(DeviceError::AllocationFailed {
            size_bytes: desc.size_bytes,
            reason: "stub".to_owned(),
        })
    }
    fn compile(&self, spec: &KernelSpec<'_>) -> Result<Arc<dyn ComputeKernel>, DeviceError> {
        Err(DeviceError::CompilationFailed {
            id: spec.id,
            reason: "stub".to_owned(),
        })
    }
    fn recorder(&self) -> Result<Box<dyn CommandRecorder>, DeviceError> {
        Err(DeviceError::Backend {
            message: "stub".to_owned(),
        })
    }
    fn enqueue_read(
        &self,
        _buffer: &dyn DeviceBuffer,
        _offset: usize,
        _len: usize,
    ) -> Result<ReadbackTicket, DeviceError> {
        Err(DeviceError::Backend {
            message: "stub".to_owned(),
        })
    }
    fn poll_read(&self, _ticket: ReadbackTicket) -> Result<Option<Vec<u8>>, DeviceError> {
        Ok(None)
    }
}

const fn stub_caps() -> DeviceCaps {
    DeviceCaps {
        subgroup: gpu_compute::SubgroupSupport::CPU_REFERENCE,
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
        upload_strategy: gpu_compute::UploadStrategy::DirectUnified,
        kind_hint: gpu_compute::device::DeviceKindHint::Cpu,
        mailbox_support: gpu_compute::MailboxSupport::FenceFallback,
        vendor_id: 0,
        device_id: 0,
        driver_version: 0,
        architecture: gpu_compute::caps::GpuArchitecture::Generic,
        kernel_tuning: gpu_compute::caps::TUNING_GENERIC,
    }
}

fn stub() -> Arc<dyn ComputeDevice> {
    Arc::new(StubDevice { caps: stub_caps() })
}

#[test]
fn initializes_once_per_device_and_separately_for_each_device() {
    static MEMO: PerDevice<usize> = PerDevice::new();
    let inits = AtomicUsize::new(0);
    let next = || inits.fetch_add(1, Ordering::Relaxed);
    let (a, b) = (stub(), stub());

    let first_a = MEMO.get_or_init(&a, next);
    assert_eq!(MEMO.get_or_init(&a, next), first_a);
    let first_b = MEMO.get_or_init(&b, next);
    assert_ne!(first_a, first_b);
    assert_eq!(inits.load(Ordering::Relaxed), 2);
}

#[test]
fn a_dropped_device_is_not_kept_alive_and_its_entry_is_pruned() {
    let memo: PerDevice<Arc<()>> = PerDevice::new();
    let device = stub();
    let weak = Arc::downgrade(&device);
    let value = memo.get_or_init(&device, || Arc::new(()));
    drop(device);
    assert_eq!(weak.strong_count(), 0, "the memo must not own the device");

    let replacement = stub();
    let fresh = memo.get_or_init(&replacement, || Arc::new(()));
    assert!(
        !Arc::ptr_eq(&value, &fresh),
        "a new device never sees a dead device's value"
    );
    assert_eq!(Arc::strong_count(&value), 1, "the dead entry was pruned");
}

#[test]
fn errors_are_not_cached_and_forget_drops_the_entry() {
    let memo: PerDevice<u32> = PerDevice::new();
    let device = stub();
    assert!(memo.get_or_try_init(&device, || Err("boom")).is_err());
    assert_eq!(memo.get(&device), None);
    assert_eq!(memo.get_or_try_init::<()>(&device, || Ok(7)), Ok(7));
    assert_eq!(memo.get(&device), Some(7));
    memo.forget(&device);
    assert_eq!(memo.get(&device), None);
}

#[test]
fn dead_entries_dropped_during_init_are_pruned_before_push() {
    let memo: PerDevice<Arc<()>> = PerDevice::new();
    let mut first = Some(stub());
    let first_val = memo.get_or_init(first.as_ref().expect("first live"), || Arc::new(()));
    let second = stub();
    let _second_val = memo.get_or_init(&second, || {
        // Drop `first` AFTER `memo.get(&second)` has already run, right inside `init()`!
        drop(first.take());
        Arc::new(())
    });
    assert_eq!(
        Arc::strong_count(&first_val),
        1,
        "entry whose device died during concurrent init() must be pruned before pushing new entry"
    );
}
