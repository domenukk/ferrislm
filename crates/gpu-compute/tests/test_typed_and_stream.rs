// verification-level: V5
//! Behavioural tests for [`TypedBuffer`], [`TypedSlice`] and [`CommandStream`].
//!
//! All of them run against one in-memory reference device defined here, so the tests exercise the
//! neutral abstractions rather than any particular backend.
#![cfg(test)]

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};

use gpu_compute::{
    Binding, BufferDesc, BufferHandle, BufferRef, CommandRecorder, CommandStream, ComputeDevice,
    ComputeKernel, DeviceBuffer, DeviceCaps, DeviceError, DeviceKindHint, Dispatch, KernelId,
    KernelSpec, MAX_BINDINGS_PER_DISPATCH, MemoryUsage, ReadbackRing, Stage, SubgroupSupport,
    Submission, TypedBuffer, UploadStrategy,
    layout::{BindingType, ShaderType},
};

const TIMESTAMP_LABEL: &str = "frame";
const TIMESTAMP_MS: f64 = 1.5;

const SATURATED_U64: u64 = u64::MAX;
const SATURATED_USIZE: usize = usize::MAX;
const SATURATED_U32: u32 = u32::MAX;

fn usize_to_u64_saturated(val: usize) -> u64 {
    u64::try_from(val).unwrap_or(SATURATED_U64)
}

fn u64_to_usize_saturated(val: u64) -> usize {
    usize::try_from(val).unwrap_or(SATURATED_USIZE)
}

fn usize_to_u32_saturated(val: usize) -> u32 {
    u32::try_from(val).unwrap_or(SATURATED_U32)
}

/// An out-of-bounds error for the in-memory buffer, in byte units.
fn oob(offset: u64, size: usize, buffer_len: usize) -> DeviceError {
    DeviceError::OutOfBounds {
        offset,
        size: usize_to_u64_saturated(size),
        buffer_size: usize_to_u64_saturated(buffer_len),
    }
}

#[derive(Debug)]
struct MemBuffer {
    handle: BufferHandle,
    bytes: Mutex<Vec<u8>>,
}

impl DeviceBuffer for MemBuffer {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn handle(&self) -> BufferHandle {
        self.handle
    }

    fn size_bytes(&self) -> u64 {
        let guard = self
            .bytes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        usize_to_u64_saturated(guard.len())
    }

    fn write_bytes(&self, offset: u64, data: &[u8]) -> Result<(), DeviceError> {
        let start = u64_to_usize_saturated(offset);
        let end = start.saturating_add(data.len());
        let mut guard = self
            .bytes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let total = guard.len();
        let outcome = match guard.get_mut(start..end) {
            Some(window) => {
                window.copy_from_slice(data);
                Ok(())
            }
            None => Err(oob(offset, data.len(), total)),
        };
        drop(guard);
        outcome
    }

    fn read_bytes(&self, offset: u64, out: &mut [u8]) -> Result<(), DeviceError> {
        let start = u64_to_usize_saturated(offset);
        let end = start.saturating_add(out.len());
        let guard = self
            .bytes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let total = guard.len();
        let outcome = match guard.get(start..end) {
            Some(window) => {
                out.copy_from_slice(window);
                Ok(())
            }
            None => Err(oob(offset, out.len(), total)),
        };
        drop(guard);
        outcome
    }
}

#[derive(Debug)]
struct MemKernel;

impl ComputeKernel for MemKernel {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
    fn id(&self) -> KernelId {
        KernelId::new("mem")
    }
    fn workgroup_size(&self) -> [u32; 3] {
        [1, 1, 1]
    }
}

#[derive(Debug, Default)]
struct MemRecorder {
    dispatches: usize,
    barriers: usize,
    timestamps: Vec<String>,
}

impl CommandRecorder for MemRecorder {
    fn timestamp(&mut self, label: &str) -> Result<u32, DeviceError> {
        let index = usize_to_u32_saturated(self.timestamps.len());
        self.timestamps.push(label.to_owned());
        Ok(index)
    }

    fn dispatch(
        &mut self,
        _kernel: &dyn ComputeKernel,
        _grid: Dispatch,
        _bindings: &[BufferRef<'_>],
        _params: &[u8],
    ) -> Result<(), DeviceError> {
        self.dispatches += 1;
        Ok(())
    }

    fn barrier(&mut self, _src: Stage, _dst: Stage) -> Result<(), DeviceError> {
        self.barriers += 1;
        Ok(())
    }

    fn copy(&mut self, src: BufferRef<'_>, dst: BufferRef<'_>) -> Result<(), DeviceError> {
        let len = u64_to_usize_saturated(src.len_bytes);
        let mut staging = vec![0_u8; len];
        src.buffer.read_bytes(src.offset_bytes, &mut staging)?;
        dst.buffer.write_bytes(dst.offset_bytes, &staging)
    }

    fn submit(self: Box<Self>) -> Result<Box<dyn Submission>, DeviceError> {
        Ok(Box::new(MemSubmission {
            dispatches: self.dispatches,
        }))
    }
}

#[derive(Debug)]
struct MemSubmission {
    dispatches: usize,
}

impl Submission for MemSubmission {
    fn wait(&mut self) -> Result<(), DeviceError> {
        Ok(())
    }
    fn is_complete(&self) -> Result<bool, DeviceError> {
        Ok(true)
    }
    fn timestamp_results_ms(&self) -> Result<Vec<(String, f64)>, DeviceError> {
        Ok(vec![(
            TIMESTAMP_LABEL.to_owned(),
            TIMESTAMP_MS * f64::from(usize_to_u32_saturated(self.dispatches)),
        )])
    }
}

#[derive(Debug)]
struct MemDevice {
    caps: DeviceCaps,
    next_handle: AtomicU64,
    readbacks: gpu_compute::readback::HostReadbackQueue,
}

impl MemDevice {
    const fn new() -> Self {
        Self {
            caps: DeviceCaps {
                subgroup: SubgroupSupport {
                    subgroup_size: 32,
                    supports_basic: true,
                    supports_arithmetic: true,
                },
                max_storage_buffer_range: 1 << 20,
                max_buffer_size: 1 << 20,
                min_storage_buffer_offset_alignment: 256,
                max_bindings_per_dispatch: 16,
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
                mailbox_support: gpu_compute::MailboxSupport::FenceFallback,
                upload_strategy: UploadStrategy::DirectUnified,
                kind_hint: DeviceKindHint::Cpu,
                vendor_id: 0,
                device_id: 0,
                driver_version: 0,
                architecture: gpu_compute::caps::GpuArchitecture::Generic,
                kernel_tuning: gpu_compute::caps::TUNING_GENERIC,
            },
            next_handle: AtomicU64::new(1),
            readbacks: gpu_compute::readback::HostReadbackQueue::new(),
        }
    }
}

impl ComputeDevice for MemDevice {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn caps(&self) -> &DeviceCaps {
        &self.caps
    }

    fn is_lost(&self) -> bool {
        false
    }

    fn memory_usage(&self) -> Option<MemoryUsage> {
        None
    }

    fn alloc(&self, desc: &BufferDesc) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        let len =
            usize::try_from(desc.size_bytes).map_err(|err| DeviceError::AllocationFailed {
                size_bytes: desc.size_bytes,
                reason: err.to_string(),
            })?;
        Ok(Arc::new(MemBuffer {
            handle: BufferHandle(self.next_handle.fetch_add(1, Ordering::Relaxed)),
            bytes: Mutex::new(vec![0_u8; len]),
        }))
    }

    fn compile(&self, _spec: &KernelSpec<'_>) -> Result<Arc<dyn ComputeKernel>, DeviceError> {
        Ok(Arc::new(MemKernel))
    }

    fn recorder(&self) -> Result<Box<dyn CommandRecorder>, DeviceError> {
        Ok(Box::new(MemRecorder::default()))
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

fn device() -> Arc<dyn ComputeDevice> {
    Arc::new(MemDevice::new())
}

// ---------------------------------------------------------------- typed buffers

#[test]
fn write_then_read_round_trips() {
    let dev = device();
    let buf = TypedBuffer::<u32>::storage_from(dev.as_ref(), &[1, 2, 3, 4]).unwrap();
    assert_eq!(buf.len(), 4);
    assert_eq!(buf.size_bytes(), 16);
    assert_eq!(buf.read().unwrap(), vec![1, 2, 3, 4]);
}

#[test]
fn write_at_offsets_only_the_targeted_elements() {
    let dev = device();
    let buf = TypedBuffer::<u32>::storage_from(dev.as_ref(), &[0; 4]).unwrap();
    buf.write_at(2, &[7, 8]).unwrap();
    assert_eq!(buf.read().unwrap(), vec![0, 0, 7, 8]);
}

#[test]
fn read_into_at_reads_the_requested_window() {
    let dev = device();
    let buf = TypedBuffer::<u32>::storage_from(dev.as_ref(), &[5, 6, 7, 8]).unwrap();
    let mut out = [0_u32; 2];
    buf.read_into_at(1, &mut out).unwrap();
    assert_eq!(out, [6, 7]);
}

#[test]
fn fill_range_touches_only_that_range() {
    let dev = device();
    let buf = TypedBuffer::<u32>::storage_from(dev.as_ref(), &[0; 5]).unwrap();
    buf.fill_range(1..4, 9).unwrap();
    assert_eq!(buf.read().unwrap(), vec![0, 9, 9, 9, 0]);
}

#[test]
fn fill_sets_every_element() {
    let dev = device();
    let buf = TypedBuffer::<u32>::storage(dev.as_ref(), 3).unwrap();
    buf.fill(42).unwrap();
    assert_eq!(buf.read().unwrap(), vec![42, 42, 42]);
}

#[test]
fn writing_past_the_end_is_rejected() {
    let dev = device();
    let buf = TypedBuffer::<u32>::storage(dev.as_ref(), 2).unwrap();
    let err = buf.write_at(1, &[1, 2]).unwrap_err();
    assert!(
        matches!(err, DeviceError::OutOfBounds { .. }),
        "expected OutOfBounds, got {err:?}"
    );
}

#[test]
fn storage_from_bytes_rejects_a_partial_element() {
    let dev = device();
    let err = TypedBuffer::<u32>::storage_from_bytes(dev.as_ref(), &[0_u8; 6]).unwrap_err();
    assert!(
        matches!(err, DeviceError::AllocationFailed { .. }),
        "expected AllocationFailed, got {err:?}"
    );
}

#[test]
fn slices_carry_the_byte_offset_into_the_binding() {
    let dev = device();
    let buf = TypedBuffer::<u32>::storage_from(dev.as_ref(), &[1, 2, 3, 4]).unwrap();
    let slice = buf.try_slice(1..3).unwrap();
    assert_eq!(slice.len(), 2);
    assert_eq!(slice.size_bytes(), 8);
    assert_eq!(Binding::offset_bytes(&slice), 4);
    assert_eq!(slice.as_buffer_ref().offset_bytes, 4);
}

#[test]
fn slicing_out_of_range_is_rejected() {
    let dev = device();
    let buf = TypedBuffer::<u32>::storage(dev.as_ref(), 4).unwrap();
    let err = buf.try_slice(2..9).unwrap_err();
    assert!(
        matches!(err, DeviceError::OutOfBounds { .. }),
        "expected OutOfBounds, got {err:?}"
    );
}

#[test]
fn nested_slices_accumulate_offsets() {
    let dev = device();
    let buf = TypedBuffer::<u32>::storage_from(dev.as_ref(), &[0, 1, 2, 3, 4, 5]).unwrap();
    let inner = buf.try_slice(2..6).unwrap().try_slice(1..3).unwrap();
    assert_eq!(Binding::offset_bytes(&inner), 12);
    assert_eq!(inner.len(), 2);
}

#[test]
fn binding_reports_the_element_type_and_count() {
    let dev = device();
    let buf = TypedBuffer::<u32>::storage(dev.as_ref(), 3).unwrap();
    assert_eq!(Binding::element_count(&buf), 3);
    assert_eq!(Binding::binding_type(&buf), BindingType::Storage);
    assert!(Binding::element_type_name(&buf).ends_with("u32"));
    assert_eq!(
        format!("{:?}", Binding::element_layout(&buf)),
        format!("{:?}", &<u32 as ShaderType>::LAYOUT)
    );
}

#[test]
fn uniform_buffers_bind_as_uniforms() {
    let dev = device();
    let buf = TypedBuffer::<u32>::uniform_from(dev.as_ref(), &[1]).unwrap();
    assert_eq!(Binding::binding_type(&buf), BindingType::Uniform);
}

// ---------------------------------------------------------------- command stream

#[test]
fn a_new_stream_is_idle_and_refuses_commands() {
    let dev = device();
    let mut stream = CommandStream::new(Arc::clone(&dev));
    assert!(!stream.is_recording());
    let buf = TypedBuffer::<u32>::storage(dev.as_ref(), 1).unwrap();
    let kernel = MemKernel;
    let err = stream
        .dispatch(&kernel, Dispatch::linear(1), &[&buf])
        .unwrap_err();
    assert!(
        matches!(err, DeviceError::Backend { .. }),
        "expected Backend, got {err:?}"
    );
}

#[test]
fn begin_twice_is_rejected() {
    let dev = device();
    let mut stream = CommandStream::recording(dev).unwrap();
    assert!(stream.is_recording());
    let err = stream.begin().unwrap_err();
    assert!(
        matches!(err, DeviceError::Backend { .. }),
        "expected Backend, got {err:?}"
    );
}

#[test]
fn recording_after_submit_is_rejected_until_waited() {
    let dev = device();
    let mut stream = CommandStream::recording(dev).unwrap();
    stream.submit_async().unwrap();
    let err = stream.barrier_compute().unwrap_err();
    assert!(
        matches!(err, DeviceError::Backend { .. }),
        "expected Backend, got {err:?}"
    );
    stream.wait().unwrap();
}

#[test]
fn submitting_without_recording_is_rejected() {
    let dev = device();
    let mut stream = CommandStream::new(dev);
    let err = stream.submit_async().unwrap_err();
    assert!(
        matches!(err, DeviceError::Backend { .. }),
        "expected Backend, got {err:?}"
    );
}

#[test]
fn waiting_with_nothing_in_flight_is_a_no_op() {
    let dev = device();
    let mut stream = CommandStream::new(dev);
    stream.wait().unwrap();
    assert!(!stream.is_recording());
}

#[test]
fn reset_reopens_a_fresh_recorder_after_a_submission() {
    let dev = device();
    let mut stream = CommandStream::recording(dev).unwrap();
    stream.submit_async().unwrap();
    stream.reset().unwrap();
    assert!(stream.is_recording());
    stream.barrier_compute().unwrap();
}

#[test]
fn timestamps_are_readable_after_waiting_and_not_before_submitting() {
    let dev = device();
    let mut stream = CommandStream::recording(Arc::clone(&dev)).unwrap();
    let err = stream.timestamp_results_ms().unwrap_err();
    assert!(
        matches!(err, DeviceError::Backend { .. }),
        "expected Backend, got {err:?}"
    );

    let buf = TypedBuffer::<u32>::storage(dev.as_ref(), 1).unwrap();
    let kernel = MemKernel;
    stream
        .dispatch(&kernel, Dispatch::linear(1), &[&buf])
        .unwrap();
    stream.submit_and_wait().unwrap();

    let stamps = stream.timestamp_results_ms().unwrap();
    assert_eq!(stamps, vec![(TIMESTAMP_LABEL.to_owned(), TIMESTAMP_MS)]);
}

#[test]
fn a_dispatch_must_bind_something() {
    let dev = device();
    let mut stream = CommandStream::recording(dev).unwrap();
    let kernel = MemKernel;
    let err = stream
        .dispatch(&kernel, Dispatch::linear(1), &[])
        .unwrap_err();
    assert!(
        matches!(err, DeviceError::Backend { .. }),
        "expected Backend, got {err:?}"
    );
}

#[test]
fn too_many_bindings_are_rejected() {
    let dev = device();
    let mut stream = CommandStream::recording(Arc::clone(&dev)).unwrap();
    let buf = TypedBuffer::<u32>::storage(dev.as_ref(), 1).unwrap();
    let binding: &dyn Binding = &buf;
    let bindings = vec![binding; MAX_BINDINGS_PER_DISPATCH + 1];
    let kernel = MemKernel;
    let err = stream
        .dispatch(&kernel, Dispatch::linear(1), &bindings)
        .unwrap_err();
    assert!(
        matches!(err, DeviceError::BindingCountExceeded { .. }),
        "expected BindingCountExceeded, got {err:?}"
    );
}

#[test]
fn exactly_the_maximum_number_of_bindings_is_accepted() {
    let dev = device();
    let mut stream = CommandStream::recording(Arc::clone(&dev)).unwrap();
    let buf = TypedBuffer::<u32>::storage(dev.as_ref(), 1).unwrap();
    let binding: &dyn Binding = &buf;
    let bindings = vec![binding; MAX_BINDINGS_PER_DISPATCH];
    let kernel = MemKernel;
    stream
        .dispatch(&kernel, Dispatch::linear(1), &bindings)
        .unwrap();
}

#[test]
fn copy_buffer_offsets_moves_exactly_the_requested_window() {
    let dev = device();
    let mut stream = CommandStream::recording(Arc::clone(&dev)).unwrap();
    let src = TypedBuffer::<u32>::storage_from(dev.as_ref(), &[1, 2, 3, 4]).unwrap();
    let dst = TypedBuffer::<u32>::storage_from(dev.as_ref(), &[0; 4]).unwrap();
    stream.copy_buffer_offsets(&src, 4, &dst, 8, 8).unwrap();
    stream.submit_and_wait().unwrap();
    assert_eq!(dst.read().unwrap(), vec![0, 0, 2, 3]);
}

#[test]
fn a_zero_length_copy_is_a_no_op() {
    let dev = device();
    let mut stream = CommandStream::recording(Arc::clone(&dev)).unwrap();
    let src = TypedBuffer::<u32>::storage_from(dev.as_ref(), &[1, 2]).unwrap();
    let dst = TypedBuffer::<u32>::storage_from(dev.as_ref(), &[9, 9]).unwrap();
    stream.copy_buffer(&src, &dst, 0).unwrap();
    stream.submit_and_wait().unwrap();
    assert_eq!(dst.read().unwrap(), vec![9, 9]);
}

#[test]
fn a_copy_past_the_end_of_a_binding_is_rejected() {
    let dev = device();
    let mut stream = CommandStream::recording(Arc::clone(&dev)).unwrap();
    let src = TypedBuffer::<u32>::storage(dev.as_ref(), 2).unwrap();
    let dst = TypedBuffer::<u32>::storage(dev.as_ref(), 2).unwrap();
    let err = stream.copy_buffer_offsets(&src, 4, &dst, 0, 8).unwrap_err();
    assert!(
        matches!(err, DeviceError::OutOfBounds { .. }),
        "expected OutOfBounds, got {err:?}"
    );
}

// ---------------------------------------------------------------- readback ring

/// Slots in the ring under test; small so the ring saturates quickly.
const RING_SLOTS: usize = 4;
/// Byte capacity of every ring slot.
const RING_SLOT_BYTES: usize = 64;
/// Words written to and read back from each slot.
const RING_WORDS: usize = 4;
/// Marker pattern a late, illegal writer would leave in a recycled slot.
const RING_CLOBBER_WORDS: [u32; RING_WORDS] = [0xDEAD_BEEF; RING_WORDS];
/// Distinct marker for word `word` of the readback issued `issue`-th.
fn ring_marker(issue: usize, word: usize) -> u32 {
    usize_to_u32_saturated(issue * RING_WORDS + word + 1)
}

/// Issues one readback into the ring and stamps its staging buffer with `issue`'s markers,
/// returning the slot and the buffer handle a pending ticket would keep alive.
fn issue_ring_readback(
    ring: &ReadbackRing<RING_SLOTS>,
    dev: &dyn ComputeDevice,
    issue: usize,
) -> Result<(usize, Arc<dyn DeviceBuffer>), DeviceError> {
    let (slot, buf) = ring.acquire_slot(dev, RING_SLOT_BYTES)?;
    let words: [u32; RING_WORDS] = core::array::from_fn(|word| ring_marker(issue, word));
    buf.write_bytes(0, bytemuck::cast_slice(&words))?;
    Ok((slot, buf))
}

#[test]
fn readback_ring_refuses_to_recycle_a_slot_whose_ticket_is_unpolled() {
    let dev = device();
    let ring = ReadbackRing::<RING_SLOTS>::with_device(dev.as_ref(), RING_SLOT_BYTES).unwrap();

    // N readbacks in flight, none polled yet: every staging buffer is still held.
    let mut in_flight: Vec<(usize, Arc<dyn DeviceBuffer>)> = (0..RING_SLOTS)
        .map(|issue| issue_ring_readback(&ring, dev.as_ref(), issue).unwrap())
        .collect();
    let mut slots: Vec<usize> = in_flight.iter().map(|(slot, _)| *slot).collect();
    slots.sort_unstable();
    slots.dedup();
    assert_eq!(
        slots.len(),
        RING_SLOTS,
        "N readbacks must occupy N distinct slots"
    );

    // The (N+1)-th readback must be refused. With the overwrite bug it is handed slot 0 again,
    // and the copy it records lands on top of the first ticket's bytes.
    let overflow = ring.acquire_slot(dev.as_ref(), RING_SLOT_BYTES);
    match &overflow {
        Ok((_, recycled)) => {
            recycled
                .write_bytes(0, bytemuck::cast_slice(&RING_CLOBBER_WORDS))
                .unwrap();
        }
        Err(_expected_ring_full) => {}
    }

    // (b) The first ticket's bytes are intact when it is finally polled.
    let (first_slot, _) = in_flight[0];
    let mut words = [0_u32; RING_WORDS];
    ring.read_slot_words(first_slot, 0, &mut words).unwrap();
    let expected: [u32; RING_WORDS] = core::array::from_fn(|word| ring_marker(0, word));
    assert_eq!(words, expected, "first ticket's bytes were overwritten");

    // (a) The (N+1)-th acquire failed with the typed ring-full error.
    assert!(
        matches!(
            overflow,
            Err(DeviceError::ReadbackRingFull { slots: RING_SLOTS })
        ),
        "expected ReadbackRingFull, got {overflow:?}"
    );

    // Polling the first ticket releases its buffer, and only then is its slot reusable.
    drop(in_flight.remove(0));
    let (reused, _buf) = ring.acquire_slot(dev.as_ref(), RING_SLOT_BYTES).unwrap();
    assert_eq!(
        reused, first_slot,
        "the released slot must be the one recycled"
    );
}

#[test]
fn readback_ring_skips_an_in_flight_slot_when_others_are_idle() {
    let dev = device();
    let ring = ReadbackRing::<RING_SLOTS>::with_device(dev.as_ref(), RING_SLOT_BYTES).unwrap();

    // Hold the first slot as an unpolled ticket would, then cycle the rest of the ring.
    let (held_slot, _held) = issue_ring_readback(&ring, dev.as_ref(), 0).unwrap();
    for issue in 1..RING_SLOTS {
        let (slot, _buf) = issue_ring_readback(&ring, dev.as_ref(), issue).unwrap();
        assert_ne!(slot, held_slot);
    }

    // The cursor now points back at the held slot; the ring must step past it.
    let (slot, _buf) = ring.acquire_slot(dev.as_ref(), RING_SLOT_BYTES).unwrap();
    assert_ne!(slot, held_slot, "an in-flight slot was handed out again");
}
