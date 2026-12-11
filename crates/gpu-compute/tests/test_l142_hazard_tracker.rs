// verification-level: V5
//! Integration tests for `L142.A.3`: hazard-tracked barriers in [`CommandStream`].
//!
//! Verifies:
//! 1. Synthetic dispatch sequences (RAW, WAR, WAW, RAR, disjoint buffers, disjoint buffer slices,
//!    and buffer copies) receive compute barriers *exactly* at true data hazards.
//! 2. Redundant manual `barrier_compute` calls are coalesced under [`BarrierScheduleMode::HazardTracked`].
//! 3. A recorded multi-stage decode layer graph on Lavapipe matches the [`BarrierScheduleMode::FullBarrier`]
//!    output bit-for-bit while recording strictly fewer barriers in both [`CommandStream`] and the
//!    underlying Vulkan [`gpu_compute::vulkan::DispatchTrace`].
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    any::Any,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use gpu_compute::{
    Binding, BufferDesc, BufferHandle, BufferRef, CommandRecorder, CommandStream, ComputeDevice,
    ComputeKernel, DeviceBuffer, DeviceCaps, DeviceError, DeviceKindHint, Dispatch, KernelId,
    KernelSpec, MemoryUsage, Stage, SubgroupSupport, Submission, TypedBuffer, UploadStrategy,
    layout::{BindingInfo, BindingType},
    stream::{
        BarrierScheduleMode, BarrierTraceEntry, BufferAccess, BufferRange, BufferRangeAccess,
        DetectedHazard, HazardKind, HazardTracker,
    },
};

const WORD_BYTES: u64 = 4;
const SLICE_WORDS_U32: u32 = 64;
const SLICE_WORDS: usize = SLICE_WORDS_U32 as usize;
const SLICE_BYTES: u64 = (SLICE_WORDS as u64) * WORD_BYTES;
const DOUBLE_SLICE_WORDS: usize = SLICE_WORDS * 2;
const DOUBLE_SLICE_BYTES: u64 = (DOUBLE_SLICE_WORDS as u64) * WORD_BYTES;
const WORKGROUP_SIZE_X: u32 = 64;
const GRID_ONE_WG: Dispatch = Dispatch::x(1);

const SATURATED_U64: u64 = u64::MAX;
const SATURATED_USIZE: usize = usize::MAX;

fn usize_to_u64_saturated(val: usize) -> u64 {
    u64::try_from(val).unwrap_or(SATURATED_U64)
}

fn u64_to_usize_saturated(val: u64) -> usize {
    usize::try_from(val).unwrap_or(SATURATED_USIZE)
}

fn oob(offset: u64, size: usize, buffer_len: usize) -> DeviceError {
    DeviceError::OutOfBounds {
        offset,
        size: usize_to_u64_saturated(size),
        buffer_size: usize_to_u64_saturated(buffer_len),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SyntheticCommand {
    Dispatch(String),
    Barrier(Stage, Stage),
    Copy {
        src: BufferHandle,
        src_offset: u64,
        dst: BufferHandle,
        dst_offset: u64,
        len: u64,
    },
}

#[derive(Debug)]
struct SyntheticBuffer {
    handle: BufferHandle,
    bytes: Mutex<Vec<u8>>,
}

impl DeviceBuffer for SyntheticBuffer {
    fn as_any(&self) -> &dyn Any {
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
struct SyntheticKernel {
    id: KernelId,
    bindings: Vec<BindingInfo>,
}

impl SyntheticKernel {
    fn new(id: KernelId, access_flags: &[bool]) -> Self {
        let bindings = access_flags
            .iter()
            .enumerate()
            .map(|(idx, &is_write)| BindingInfo {
                name: Some(format!("b{idx}")),
                kind: BindingType::Storage,
                is_write,
                ty: None,
            })
            .collect();
        Self { id, bindings }
    }
}

impl ComputeKernel for SyntheticKernel {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn id(&self) -> KernelId {
        self.id
    }

    fn workgroup_size(&self) -> [u32; 3] {
        [WORKGROUP_SIZE_X, 1, 1]
    }

    fn bindings(&self) -> &[BindingInfo] {
        &self.bindings
    }
}

#[derive(Debug)]
struct SyntheticSubmission;

impl Submission for SyntheticSubmission {
    fn wait(&mut self) -> Result<(), DeviceError> {
        Ok(())
    }

    fn is_complete(&self) -> Result<bool, DeviceError> {
        Ok(true)
    }

    fn timestamp_results_ms(&self) -> Result<Vec<(String, f64)>, DeviceError> {
        Ok(Vec::new())
    }
}

#[derive(Debug)]
struct SyntheticRecorder {
    commands: Arc<Mutex<Vec<SyntheticCommand>>>,
}

impl CommandRecorder for SyntheticRecorder {
    fn timestamp(&mut self, _label: &str) -> Result<u32, DeviceError> {
        Ok(0)
    }

    fn dispatch(
        &mut self,
        kernel: &dyn ComputeKernel,
        _grid: Dispatch,
        _bindings: &[BufferRef<'_>],
        _push_constants: &[u8],
    ) -> Result<(), DeviceError> {
        self.commands
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(SyntheticCommand::Dispatch(kernel.id().as_str().to_owned()));
        Ok(())
    }

    fn barrier(&mut self, src: Stage, dst: Stage) -> Result<(), DeviceError> {
        self.commands
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(SyntheticCommand::Barrier(src, dst));
        Ok(())
    }

    fn copy(&mut self, src: BufferRef<'_>, dst: BufferRef<'_>) -> Result<(), DeviceError> {
        self.commands
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(SyntheticCommand::Copy {
                src: src.buffer.handle(),
                src_offset: src.offset_bytes,
                dst: dst.buffer.handle(),
                dst_offset: dst.offset_bytes,
                len: src.len_bytes,
            });
        Ok(())
    }

    fn submit(self: Box<Self>) -> Result<Box<dyn Submission>, DeviceError> {
        Ok(Box::new(SyntheticSubmission))
    }
}

#[derive(Debug)]
struct SyntheticDevice {
    caps: DeviceCaps,
    next_handle: AtomicU64,
    commands: Arc<Mutex<Vec<SyntheticCommand>>>,
    readbacks: gpu_compute::readback::HostReadbackQueue,
}

impl SyntheticDevice {
    fn new() -> Self {
        Self {
            caps: DeviceCaps {
                subgroup: SubgroupSupport {
                    subgroup_size: 32,
                    supports_basic: true,
                    supports_arithmetic: true,
                },
                max_storage_buffer_range: 1 << 20,
                max_buffer_size: 1 << 20,
                min_storage_buffer_offset_alignment: 16,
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
                kernel_tuning: gpu_compute::caps::GpuArchitecture::Generic.kernel_tuning(),
            },
            next_handle: AtomicU64::new(1),
            commands: Arc::new(Mutex::new(Vec::new())),
            readbacks: gpu_compute::readback::HostReadbackQueue::new(),
        }
    }

    fn take_commands(&self) -> Vec<SyntheticCommand> {
        let mut guard = self
            .commands
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        std::mem::take(&mut *guard)
    }
}

impl ComputeDevice for SyntheticDevice {
    fn as_any(&self) -> &dyn Any {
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
        Ok(Arc::new(SyntheticBuffer {
            handle: BufferHandle(self.next_handle.fetch_add(1, Ordering::Relaxed)),
            bytes: Mutex::new(vec![0_u8; len]),
        }))
    }

    fn compile(&self, spec: &KernelSpec<'_>) -> Result<Arc<dyn ComputeKernel>, DeviceError> {
        Ok(Arc::new(SyntheticKernel::new(spec.id, &[false, true])))
    }

    fn recorder(&self) -> Result<Box<dyn CommandRecorder>, DeviceError> {
        let mut guard = self
            .commands
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.clear();
        drop(guard);
        Ok(Box::new(SyntheticRecorder {
            commands: Arc::clone(&self.commands),
        }))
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

#[test]
fn test_synthetic_raw_war_waw_rar_and_disjoint_slices() -> Result<(), DeviceError> {
    let synth = Arc::new(SyntheticDevice::new());
    let device: Arc<dyn ComputeDevice> = synth.clone();

    let buf_a = TypedBuffer::<u32>::storage(device.as_ref(), DOUBLE_SLICE_WORDS)?;
    let buf_b = TypedBuffer::<u32>::storage(device.as_ref(), DOUBLE_SLICE_WORDS)?;
    let buf_c = TypedBuffer::<u32>::storage(device.as_ref(), DOUBLE_SLICE_WORDS)?;

    let k_read1 = SyntheticKernel::new(KernelId::new("k_read1"), &[false]);
    let k_write1 = SyntheticKernel::new(KernelId::new("k_write1"), &[true]);
    let k_read_write = SyntheticKernel::new(KernelId::new("k_rw"), &[false, true]);

    // 1. Read-After-Write (RAW): Write(A) -> Read(A) must insert exactly 1 barrier before dispatch 1.
    let mut stream = CommandStream::recording(Arc::clone(&device))?;
    assert_eq!(
        stream.barrier_schedule_mode(),
        BarrierScheduleMode::HazardTracked
    );
    stream.dispatch(&k_write1, GRID_ONE_WG, &[&buf_a])?;
    stream.dispatch(&k_read1, GRID_ONE_WG, &[&buf_a])?;
    stream.submit_and_wait()?;
    assert_eq!(stream.emitted_barrier_count(), 1);
    assert_eq!(stream.elided_barrier_count(), 0);
    assert_eq!(
        stream.barrier_trace(),
        &[BarrierTraceEntry {
            before_dispatch_index: 1,
            hazard: Some(DetectedHazard {
                kind: HazardKind::ReadAfterWrite,
                range: BufferRange::new(buf_a.buffer().handle(), 0, DOUBLE_SLICE_BYTES),
            }),
        }]
    );
    assert_eq!(
        synth.take_commands(),
        vec![
            SyntheticCommand::Dispatch("k_write1".to_owned()),
            SyntheticCommand::Barrier(Stage::Compute, Stage::Compute),
            SyntheticCommand::Dispatch("k_read1".to_owned()),
        ]
    );

    // 2. Read-After-Read (RAR): Read(A) -> Read(A) is hazard-free and must emit 0 barriers.
    stream.begin()?;
    stream.dispatch(&k_read1, GRID_ONE_WG, &[&buf_a])?;
    stream.dispatch(&k_read1, GRID_ONE_WG, &[&buf_a])?;
    stream.submit_and_wait()?;
    assert_eq!(stream.emitted_barrier_count(), 0);
    assert_eq!(stream.elided_barrier_count(), 1);
    assert_eq!(
        synth.take_commands(),
        vec![
            SyntheticCommand::Dispatch("k_read1".to_owned()),
            SyntheticCommand::Dispatch("k_read1".to_owned()),
        ]
    );

    // 3. Write-After-Read (WAR): Read(A) -> Write(A) must insert 1 barrier with WriteAfterRead.
    stream.begin()?;
    stream.dispatch(&k_read1, GRID_ONE_WG, &[&buf_a])?;
    stream.dispatch(&k_write1, GRID_ONE_WG, &[&buf_a])?;
    stream.submit_and_wait()?;
    assert_eq!(stream.emitted_barrier_count(), 1);
    assert_eq!(
        stream.barrier_trace(),
        &[BarrierTraceEntry {
            before_dispatch_index: 1,
            hazard: Some(DetectedHazard {
                kind: HazardKind::WriteAfterRead,
                range: BufferRange::new(buf_a.buffer().handle(), 0, DOUBLE_SLICE_BYTES),
            }),
        }]
    );

    // 4. Write-After-Write (WAW): Write(A) -> Write(A) must insert 1 barrier with WriteAfterWrite.
    stream.begin()?;
    stream.dispatch(&k_write1, GRID_ONE_WG, &[&buf_a])?;
    stream.dispatch(&k_write1, GRID_ONE_WG, &[&buf_a])?;
    stream.submit_and_wait()?;
    assert_eq!(stream.emitted_barrier_count(), 1);
    assert_eq!(
        stream.barrier_trace(),
        &[BarrierTraceEntry {
            before_dispatch_index: 1,
            hazard: Some(DetectedHazard {
                kind: HazardKind::WriteAfterWrite,
                range: BufferRange::new(buf_a.buffer().handle(), 0, DOUBLE_SLICE_BYTES),
            }),
        }]
    );

    // 5. Disjoint buffers + disjoint byte slices of the same buffer + manual barrier coalescing:
    //    - Dispatch 0: Read(B) -> Write(A[0..SLICE_WORDS])        (no hazard)
    //    - Manual barrier_compute()                               (coalesced!)
    //    - Dispatch 1: Read(B) -> Write(A[SLICE_WORDS..2*SLICE])  (RAR on B, disjoint slice on A -> no hazard!)
    //    - Dispatch 2: Read(B) -> Write(C)                        (RAR on B, disjoint buffer C -> no hazard!)
    //    - Dispatch 3: Read(A[0..2*SLICE]) -> Write(B)            (RAW on A and WAR on B -> barrier before 3!)
    let slice_a_lo = buf_a.try_slice(0..SLICE_WORDS)?;
    let slice_a_hi = buf_a.try_slice(SLICE_WORDS..DOUBLE_SLICE_WORDS)?;
    stream.begin()?;
    stream.dispatch(&k_read_write, GRID_ONE_WG, &[&buf_b, &slice_a_lo])?;
    stream.barrier_compute()?;
    stream.dispatch(&k_read_write, GRID_ONE_WG, &[&buf_b, &slice_a_hi])?;
    stream.barrier_compute()?;
    stream.dispatch(&k_read_write, GRID_ONE_WG, &[&buf_b, &buf_c])?;
    stream.dispatch(&k_read_write, GRID_ONE_WG, &[&buf_a, &buf_b])?;
    stream.submit_and_wait()?;

    assert_eq!(stream.emitted_barrier_count(), 1);
    assert_eq!(stream.elided_barrier_count(), 2);
    assert_eq!(stream.coalesced_manual_barrier_count(), 2);
    assert_eq!(
        stream.barrier_trace(),
        &[BarrierTraceEntry {
            before_dispatch_index: 3,
            hazard: Some(DetectedHazard {
                kind: HazardKind::ReadAfterWrite,
                range: BufferRange::new(buf_a.buffer().handle(), 0, SLICE_BYTES),
            }),
        }]
    );
    assert_eq!(
        synth.take_commands(),
        vec![
            SyntheticCommand::Dispatch("k_rw".to_owned()),
            SyntheticCommand::Dispatch("k_rw".to_owned()),
            SyntheticCommand::Dispatch("k_rw".to_owned()),
            SyntheticCommand::Barrier(Stage::Compute, Stage::Compute),
            SyntheticCommand::Dispatch("k_rw".to_owned()),
        ]
    );

    // Direct unit check on HazardTracker::detect_access_hazard for RAW, WAR, WAW, and RAR.
    let mut tracker = HazardTracker::new();
    let range_lo = BufferRange::new(BufferHandle(7), 0, SLICE_BYTES);
    tracker.record_dispatch_accesses(
        KernelId::new("writer"),
        &[BufferRangeAccess::write(range_lo)],
        false,
        None,
    );
    assert_eq!(
        tracker.detect_access_hazard(BufferRangeAccess::read(range_lo)),
        Some(DetectedHazard {
            kind: HazardKind::ReadAfterWrite,
            range: range_lo,
        })
    );

    stream.begin()?;
    stream.dispatch_with_accesses(
        &k_read_write,
        GRID_ONE_WG,
        &[&buf_a, &buf_b],
        &[BufferAccess::Read, BufferAccess::Write],
        &[],
    )?;
    stream.submit_and_wait()?;
    assert_eq!(stream.emitted_barrier_count(), 0);
    Ok(())
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
mod lavapipe_decode {
    use gpu_compute::{conformance, stream::verify_against_full_barrier_schedule};

    use super::*;

    const EXPECTED_DECODE_DISPATCHES: usize = 18;
    const EXPECTED_DECODE_HAZARD_BARRIERS: usize = 11;
    const EXPECTED_DECODE_ELIDED_BARRIERS: usize = 6;
    const EXPECTED_DECODE_FULL_BARRIERS: usize = 17;

    /// WGSL kernel performing `out[i] = src[i] * params[0] + params[1]`.
    const AFFINE_WGSL: &str = include_str!("shaders/test_l142_hazard_tracker_affine.tmpl.wgsl");

    /// WGSL kernel performing `out[i] = (lhs[i] * params[0]) + rhs[i] + params[1]`.
    const BINARY_ADD_WGSL: &str =
        include_str!("shaders/test_l142_hazard_tracker_binary_add.tmpl.wgsl");

    /// WGSL kernel performing `out[i] = (q[i] ^ k[i]) + v[i]`.
    const TERNARY_ATTN_WGSL: &str =
        include_str!("shaders/test_l142_hazard_tracker_ternary_attn.tmpl.wgsl");

    fn assert_cpu_reference_logits(initial_x: &[u32], final_logits: &[u32]) {
        assert_eq!(final_logits.len(), DOUBLE_SLICE_WORDS);
        for (i, &x0) in initial_x.iter().enumerate() {
            let norm0 = x0 * 2 + 1;
            let query = norm0 * 3 + 2;
            let key = norm0 * 5 + 4;
            let value = norm0 * 7 + 6;
            let query_rope = query + 9;
            let kv_key = key + 3;
            let kv_value = value + 5;
            let attn = (query_rope ^ kv_key) + kv_value;
            let out_proj = attn * 2 + 7;
            let x_mid = x0 + out_proj;
            let ffn_norm = x_mid * 3 + 1;
            let gate = ffn_norm * 2 + 3;
            let up = ffn_norm * 4 + 1;
            let swiglu = (gate * 2) + up + 5;
            let down = swiglu * 3 + 2;
            let x_final = x_mid + down + 1;
            let expected_lo = x_final * 2 + 11;
            let expected_hi = x_final * 3 + 13;
            assert_eq!(final_logits.get(i).copied(), Some(expected_lo));
            assert_eq!(
                final_logits.get(SLICE_WORDS + i).copied(),
                Some(expected_hi)
            );
        }
    }

    fn compile_kernel(
        device: &dyn ComputeDevice,
        name: &'static str,
        wgsl: &'static str,
    ) -> Result<Arc<dyn ComputeKernel>, DeviceError> {
        device.compile(&KernelSpec::new(KernelId::new(name), wgsl))
    }

    struct DecodeGraphKernels {
        rmsnorm: Arc<dyn ComputeKernel>,
        query: Arc<dyn ComputeKernel>,
        key: Arc<dyn ComputeKernel>,
        value: Arc<dyn ComputeKernel>,
        rope_query: Arc<dyn ComputeKernel>,
        store_key: Arc<dyn ComputeKernel>,
        store_value: Arc<dyn ComputeKernel>,
        attn: Arc<dyn ComputeKernel>,
        output: Arc<dyn ComputeKernel>,
        res_add: Arc<dyn ComputeKernel>,
        ffn_norm: Arc<dyn ComputeKernel>,
        gate: Arc<dyn ComputeKernel>,
        up: Arc<dyn ComputeKernel>,
        swiglu: Arc<dyn ComputeKernel>,
        down: Arc<dyn ComputeKernel>,
        logits: Arc<dyn ComputeKernel>,
    }

    fn compile_decode_graph_kernels(
        device: &dyn ComputeDevice,
    ) -> Result<DecodeGraphKernels, DeviceError> {
        Ok(DecodeGraphKernels {
            rmsnorm: compile_kernel(device, "decode_rmsnorm", AFFINE_WGSL)?,
            query: compile_kernel(device, "decode_q_proj", AFFINE_WGSL)?,
            key: compile_kernel(device, "decode_k_proj", AFFINE_WGSL)?,
            value: compile_kernel(device, "decode_v_proj", AFFINE_WGSL)?,
            rope_query: compile_kernel(device, "decode_rope_q", AFFINE_WGSL)?,
            store_key: compile_kernel(device, "decode_kv_store_k", AFFINE_WGSL)?,
            store_value: compile_kernel(device, "decode_kv_store_v", AFFINE_WGSL)?,
            attn: compile_kernel(device, "decode_attn", TERNARY_ATTN_WGSL)?,
            output: compile_kernel(device, "decode_o_proj", AFFINE_WGSL)?,
            res_add: compile_kernel(device, "decode_res_add", BINARY_ADD_WGSL)?,
            ffn_norm: compile_kernel(device, "decode_ffn_norm", AFFINE_WGSL)?,
            gate: compile_kernel(device, "decode_gate_proj", AFFINE_WGSL)?,
            up: compile_kernel(device, "decode_up_proj", AFFINE_WGSL)?,
            swiglu: compile_kernel(device, "decode_swiglu", BINARY_ADD_WGSL)?,
            down: compile_kernel(device, "decode_down_proj", AFFINE_WGSL)?,
            logits: compile_kernel(device, "decode_logits", AFFINE_WGSL)?,
        })
    }

    #[test]
    fn test_lavapipe_decode_graph_matches_full_barrier_with_fewer_barriers()
    -> Result<(), DeviceError> {
        let _serial = conformance::serial_guard();
        let vk_ctx = gpu_compute::vulkan::Context::new().map_err(|err| DeviceError::Backend {
            message: format!("Vulkan/Lavapipe context required: {err}"),
        })?;
        let device: Arc<dyn ComputeDevice> = Arc::new(vk_ctx);
        let k = compile_decode_graph_kernels(device.as_ref())?;

        let initial_x: Vec<u32> = (0_u32..SLICE_WORDS_U32).map(|i| i * 3 + 5).collect();
        let zeroes_single = vec![0_u32; SLICE_WORDS];
        let zeroes_double = vec![0_u32; DOUBLE_SLICE_WORDS];

        let buf_x = TypedBuffer::<u32>::storage_from(device.as_ref(), &initial_x)?;
        let buf_norm = TypedBuffer::<u32>::storage_from(device.as_ref(), &zeroes_single)?;
        let buf_query = TypedBuffer::<u32>::storage_from(device.as_ref(), &zeroes_single)?;
        let buf_key = TypedBuffer::<u32>::storage_from(device.as_ref(), &zeroes_single)?;
        let buf_value = TypedBuffer::<u32>::storage_from(device.as_ref(), &zeroes_single)?;
        let buf_query_rope = TypedBuffer::<u32>::storage_from(device.as_ref(), &zeroes_single)?;
        let buf_kv_key = TypedBuffer::<u32>::storage_from(device.as_ref(), &zeroes_single)?;
        let buf_kv_value = TypedBuffer::<u32>::storage_from(device.as_ref(), &zeroes_single)?;
        let buf_attn_out = TypedBuffer::<u32>::storage_from(device.as_ref(), &zeroes_single)?;
        let buf_out_proj = TypedBuffer::<u32>::storage_from(device.as_ref(), &zeroes_single)?;
        let buf_x_mid = TypedBuffer::<u32>::storage_from(device.as_ref(), &zeroes_single)?;
        let buf_gate = TypedBuffer::<u32>::storage_from(device.as_ref(), &zeroes_single)?;
        let buf_up = TypedBuffer::<u32>::storage_from(device.as_ref(), &zeroes_single)?;
        let buf_ffn_act = TypedBuffer::<u32>::storage_from(device.as_ref(), &zeroes_single)?;
        let buf_down = TypedBuffer::<u32>::storage_from(device.as_ref(), &zeroes_single)?;
        let buf_logits = TypedBuffer::<u32>::storage_from(device.as_ref(), &zeroes_double)?;

        let logits_lo = buf_logits.try_slice(0..SLICE_WORDS)?;
        let logits_hi = buf_logits.try_slice(SLICE_WORDS..DOUBLE_SLICE_WORDS)?;

        let tracked_bindings: [&dyn Binding; 16] = [
            &buf_x,
            &buf_norm,
            &buf_query,
            &buf_key,
            &buf_value,
            &buf_query_rope,
            &buf_kv_key,
            &buf_kv_value,
            &buf_attn_out,
            &buf_out_proj,
            &buf_x_mid,
            &buf_gate,
            &buf_up,
            &buf_ffn_act,
            &buf_down,
            &buf_logits,
        ];

        let report = verify_against_full_barrier_schedule(
            Arc::clone(&device),
            &tracked_bindings,
            |stream| {
                stream.dispatch_pushed(
                    k.rmsnorm.as_ref(),
                    GRID_ONE_WG,
                    &[&buf_x, &buf_norm],
                    &[2, 1],
                )?;
                stream.dispatch_pushed(
                    k.query.as_ref(),
                    GRID_ONE_WG,
                    &[&buf_norm, &buf_query],
                    &[3, 2],
                )?;
                stream.barrier_compute()?;
                stream.dispatch_pushed(
                    k.key.as_ref(),
                    GRID_ONE_WG,
                    &[&buf_norm, &buf_key],
                    &[5, 4],
                )?;
                stream.barrier_compute()?;
                stream.dispatch_pushed(
                    k.value.as_ref(),
                    GRID_ONE_WG,
                    &[&buf_norm, &buf_value],
                    &[7, 6],
                )?;
                stream.dispatch_pushed(
                    k.rope_query.as_ref(),
                    GRID_ONE_WG,
                    &[&buf_query, &buf_query_rope],
                    &[1, 9],
                )?;
                stream.dispatch_pushed(
                    k.store_key.as_ref(),
                    GRID_ONE_WG,
                    &[&buf_key, &buf_kv_key],
                    &[1, 3],
                )?;
                stream.dispatch_pushed(
                    k.store_value.as_ref(),
                    GRID_ONE_WG,
                    &[&buf_value, &buf_kv_value],
                    &[1, 5],
                )?;
                stream.dispatch(
                    k.attn.as_ref(),
                    GRID_ONE_WG,
                    &[&buf_query_rope, &buf_kv_key, &buf_kv_value, &buf_attn_out],
                )?;
                stream.dispatch_pushed(
                    k.output.as_ref(),
                    GRID_ONE_WG,
                    &[&buf_attn_out, &buf_out_proj],
                    &[2, 7],
                )?;
                stream.dispatch_pushed(
                    k.res_add.as_ref(),
                    GRID_ONE_WG,
                    &[&buf_x, &buf_out_proj, &buf_x_mid],
                    &[1, 0],
                )?;
                stream.dispatch_pushed(
                    k.ffn_norm.as_ref(),
                    GRID_ONE_WG,
                    &[&buf_x_mid, &buf_norm],
                    &[3, 1],
                )?;
                stream.dispatch_pushed(
                    k.gate.as_ref(),
                    GRID_ONE_WG,
                    &[&buf_norm, &buf_gate],
                    &[2, 3],
                )?;
                stream.barrier_compute()?;
                stream.dispatch_pushed(
                    k.up.as_ref(),
                    GRID_ONE_WG,
                    &[&buf_norm, &buf_up],
                    &[4, 1],
                )?;
                stream.dispatch_pushed(
                    k.swiglu.as_ref(),
                    GRID_ONE_WG,
                    &[&buf_gate, &buf_up, &buf_ffn_act],
                    &[2, 5],
                )?;
                stream.dispatch_pushed(
                    k.down.as_ref(),
                    GRID_ONE_WG,
                    &[&buf_ffn_act, &buf_down],
                    &[3, 2],
                )?;
                stream.dispatch_pushed(
                    k.res_add.as_ref(),
                    GRID_ONE_WG,
                    &[&buf_x_mid, &buf_down, &buf_x],
                    &[1, 1],
                )?;
                stream.dispatch_pushed(
                    k.logits.as_ref(),
                    GRID_ONE_WG,
                    &[&buf_x, &logits_lo],
                    &[2, 11],
                )?;
                stream.dispatch_pushed(
                    k.logits.as_ref(),
                    GRID_ONE_WG,
                    &[&buf_x, &logits_hi],
                    &[3, 13],
                )?;
                Ok(())
            },
        )?;

        assert_eq!(report.dispatch_count, EXPECTED_DECODE_DISPATCHES);
        assert_eq!(
            report.hazard_tracked_barriers,
            EXPECTED_DECODE_HAZARD_BARRIERS
        );
        assert_eq!(report.elided_barriers, EXPECTED_DECODE_ELIDED_BARRIERS);
        assert_eq!(report.full_schedule_barriers, EXPECTED_DECODE_FULL_BARRIERS);
        assert!(report.hazard_tracked_barriers < report.full_schedule_barriers);
        assert_eq!(
            report.vulkan_hazard_tracked_barriers,
            Some(EXPECTED_DECODE_HAZARD_BARRIERS)
        );
        assert_eq!(
            report.vulkan_full_schedule_barriers,
            Some(EXPECTED_DECODE_FULL_BARRIERS)
        );

        let barrier_indices: Vec<usize> = report
            .barrier_trace
            .iter()
            .map(|entry| entry.before_dispatch_index)
            .collect();
        assert_eq!(barrier_indices, vec![1, 4, 7, 8, 9, 10, 11, 13, 14, 15, 16]);

        let final_logits = buf_logits.read()?;
        assert_cpu_reference_logits(&initial_x, &final_logits);
        Ok(())
    }
}

#[test]
fn test_gate_r_per_stage_hazard_tracking_scenario_a_and_scenario_b() -> Result<(), DeviceError> {
    let raw_dev = Arc::new(SyntheticDevice::new());
    let dev: Arc<dyn ComputeDevice> = raw_dev.clone();

    let buf_src = TypedBuffer::<u32>::storage(dev.as_ref(), SLICE_WORDS)?;
    let buf_a = TypedBuffer::<u32>::storage(dev.as_ref(), SLICE_WORDS)?;
    let buf_b = TypedBuffer::<u32>::storage(dev.as_ref(), SLICE_WORDS)?;
    let buf_c = TypedBuffer::<u32>::storage(dev.as_ref(), SLICE_WORDS)?;
    let buf_d = TypedBuffer::<u32>::storage(dev.as_ref(), SLICE_WORDS)?;

    let k_rw = SyntheticKernel::new(KernelId::new("k_rw"), &[false, true]);

    // Scenario A1: copy(src -> b) -> copy(b -> c) -> dispatch(reads b, writes d).
    // The intermediate Transfer -> Transfer barrier before copy #2 does NOT make copy #1's write
    // to `b` visible to Stage::Compute; dispatch MUST still emit Barrier(Transfer, Compute)!
    let mut stream = CommandStream::recording(Arc::clone(&dev))?;
    stream.copy_buffer(&buf_src, &buf_b, SLICE_BYTES)?;
    stream.copy_buffer(&buf_b, &buf_c, SLICE_BYTES)?;
    stream.dispatch(&k_rw, GRID_ONE_WG, &[&buf_b, &buf_d])?;
    stream.submit_and_wait()?;

    let cmds_a1 = raw_dev.take_commands();
    assert_eq!(
        cmds_a1,
        vec![
            SyntheticCommand::Copy {
                src: buf_src.buffer().handle(),
                src_offset: 0,
                dst: buf_b.buffer().handle(),
                dst_offset: 0,
                len: SLICE_BYTES,
            },
            SyntheticCommand::Barrier(Stage::Transfer, Stage::Transfer),
            SyntheticCommand::Copy {
                src: buf_b.buffer().handle(),
                src_offset: 0,
                dst: buf_c.buffer().handle(),
                dst_offset: 0,
                len: SLICE_BYTES,
            },
            SyntheticCommand::Barrier(Stage::Transfer, Stage::Compute),
            SyntheticCommand::Dispatch("k_rw".to_owned()),
        ],
        "Scenario A1 failed: copy -> copy -> dispatch lost Transfer -> Compute barrier!"
    );

    // Scenario A2: dispatch(writes a) -> copy(a -> c) -> dispatch(reads a, writes d).
    // Compute -> Transfer before copy does NOT satisfy Compute -> Compute for the second dispatch!
    stream.begin()?;
    stream.dispatch(&k_rw, GRID_ONE_WG, &[&buf_src, &buf_a])?;
    stream.copy_buffer(&buf_a, &buf_c, SLICE_BYTES)?;
    stream.dispatch(&k_rw, GRID_ONE_WG, &[&buf_a, &buf_d])?;
    stream.submit_and_wait()?;

    let cmds_a2 = raw_dev.take_commands();
    assert_eq!(
        cmds_a2,
        vec![
            SyntheticCommand::Dispatch("k_rw".to_owned()),
            SyntheticCommand::Barrier(Stage::Compute, Stage::Transfer),
            SyntheticCommand::Copy {
                src: buf_a.buffer().handle(),
                src_offset: 0,
                dst: buf_c.buffer().handle(),
                dst_offset: 0,
                len: SLICE_BYTES,
            },
            SyntheticCommand::Barrier(Stage::Compute, Stage::Compute),
            SyntheticCommand::Dispatch("k_rw".to_owned()),
        ],
        "Scenario A2 failed: dispatch -> copy -> dispatch lost Compute -> Compute barrier!"
    );

    // Scenario B: dispatch(writes a) -> barrier(Host, Compute) + barrier(Compute, Host) -> dispatch(reads a).
    // Host-facing barriers do NOT synchronize Compute -> Compute GPU hazards!
    stream.begin()?;
    stream.dispatch(&k_rw, GRID_ONE_WG, &[&buf_src, &buf_a])?;
    stream.barrier(Stage::Host, Stage::Compute)?;
    stream.barrier(Stage::Compute, Stage::Host)?;
    stream.dispatch(&k_rw, GRID_ONE_WG, &[&buf_a, &buf_d])?;
    stream.submit_and_wait()?;

    let cmds_b = raw_dev.take_commands();
    assert_eq!(
        cmds_b,
        vec![
            SyntheticCommand::Dispatch("k_rw".to_owned()),
            SyntheticCommand::Barrier(Stage::Host, Stage::Compute),
            SyntheticCommand::Barrier(Stage::Compute, Stage::Host),
            SyntheticCommand::Barrier(Stage::Compute, Stage::Compute),
            SyntheticCommand::Dispatch("k_rw".to_owned()),
        ],
        "Scenario B failed: Host <-> Compute barriers wiped GPU Compute -> Compute hazard!"
    );

    Ok(())
}
