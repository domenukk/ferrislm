// verification-level: V5
//! Integration tests for `L152.B.1`: fine-grained sub-buffer range barriers in [`HazardTracker`].
//!
//! Verifies:
//! 1. Disjoint sub-buffer writes across dispatches (e.g. 8 parallel MoE expert projections
//!    and MHA Q/K/V projections) emit zero pipeline stalls / zero barriers under
//!    [`BarrierScheduleMode::HazardTracked`].
//! 2. Overlapping sub-ranges emit exact byte-range barriers with [`SubBufferHazardRecord`]
//!    identifying `[offset, offset + size)`.
//! 3. Vulkan [`CommandList`](gpu_compute::vulkan::CommandList) records exact byte-range sub-buffer barriers.
//! 4. Gate R: forcing whole-buffer barrier emission on disjoint ranges
//!    ([`BarrierScheduleMode::ForceWholeBufferOnDisjoint`]) causes the zero-barrier assertion to fail.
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
    BufferDesc, BufferHandle, BufferRef, CommandRecorder, CommandStream, ComputeDevice,
    ComputeKernel, DeviceBuffer, DeviceCaps, DeviceError, DeviceKindHint, Dispatch, KernelId,
    KernelSpec, MemoryUsage, Stage, SubgroupSupport, Submission, TypedBuffer, UploadStrategy,
    layout::{BindingInfo, BindingType},
    stream::{
        BarrierScheduleMode, BufferRange, BufferRangeAccess, HazardKind, HazardTracker,
        SubBufferHazardRecord,
    },
};

const EXPERT_COUNT: usize = 8;
const EXPERT_SLICE_BYTES: u64 = 512;
const MOE_ARENA_SIZE_BYTES: u64 = (EXPERT_COUNT as u64) * EXPERT_SLICE_BYTES;

const EXPERT_NAMES: [&str; EXPERT_COUNT] = [
    "expert_0", "expert_1", "expert_2", "expert_3", "expert_4", "expert_5", "expert_6", "expert_7",
];
const GATE_R_NAMES: [&str; EXPERT_COUNT] = [
    "gate_0", "gate_1", "gate_2", "gate_3", "gate_4", "gate_5", "gate_6", "gate_7",
];
const PANIC_NAMES: [&str; EXPERT_COUNT] = [
    "panic_0", "panic_1", "panic_2", "panic_3", "panic_4", "panic_5", "panic_6", "panic_7",
];

const QKV_PROJECTION_BYTES: u64 = 1024;

const WORKGROUP_SIZE_X: u32 = 16;
const GRID_ONE_WG: Dispatch = Dispatch::x(1);

const SATURATED_U64: u64 = u64::MAX;
const SATURATED_USIZE: usize = usize::MAX;

fn usize_to_u64_saturated(val: usize) -> u64 {
    u64::try_from(val).unwrap_or(SATURATED_U64)
}

fn u64_to_usize_saturated(val: u64) -> usize {
    usize::try_from(val).unwrap_or(SATURATED_USIZE)
}

fn out_of_bounds_err(offset: u64, size: usize, buffer_len: usize) -> DeviceError {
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
        let guard = match self.bytes.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        usize_to_u64_saturated(guard.len())
    }

    fn write_bytes(&self, offset: u64, data: &[u8]) -> Result<(), DeviceError> {
        let start = u64_to_usize_saturated(offset);
        let end = start.saturating_add(data.len());
        let mut guard = match self.bytes.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let total = guard.len();
        match guard.get_mut(start..end) {
            Some(window) => {
                window.copy_from_slice(data);
                Ok(())
            }
            None => Err(out_of_bounds_err(offset, data.len(), total)),
        }
    }

    fn read_bytes(&self, offset: u64, out: &mut [u8]) -> Result<(), DeviceError> {
        let start = u64_to_usize_saturated(offset);
        let end = start.saturating_add(out.len());
        let guard = match self.bytes.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let total = guard.len();
        match guard.get(start..end) {
            Some(window) => {
                out.copy_from_slice(window);
                Ok(())
            }
            None => Err(out_of_bounds_err(offset, out.len(), total)),
        }
    }
}

#[derive(Debug)]
struct SyntheticKernel {
    id: KernelId,
    bindings: Vec<BindingInfo>,
}

impl SyntheticKernel {
    fn new(id: KernelId, is_write: bool) -> Self {
        let bindings = vec![BindingInfo {
            name: Some("arena_slice".to_owned()),
            kind: BindingType::Storage,
            is_write,
            ty: None,
        }];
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
        let cmd = SyntheticCommand::Dispatch(kernel.id().as_str().to_owned());
        let mut guard = match self.commands.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.push(cmd);
        drop(guard);
        Ok(())
    }

    fn barrier(&mut self, src: Stage, dst: Stage) -> Result<(), DeviceError> {
        let cmd = SyntheticCommand::Barrier(src, dst);
        let mut guard = match self.commands.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.push(cmd);
        drop(guard);
        Ok(())
    }

    fn copy(&mut self, _src: BufferRef<'_>, _dst: BufferRef<'_>) -> Result<(), DeviceError> {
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
    const fn new(commands: Arc<Mutex<Vec<SyntheticCommand>>>) -> Self {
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
            commands,
            readbacks: gpu_compute::readback::HostReadbackQueue::new(),
        }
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
        Ok(Arc::new(SyntheticKernel::new(spec.id, true)))
    }

    fn recorder(&self) -> Result<Box<dyn CommandRecorder>, DeviceError> {
        let mut guard = match self.commands.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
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
fn test_moe_disjoint_sub_buffer_writes_elide_barriers() {
    let mut tracker = HazardTracker::new();
    let arena_handle = BufferHandle(42);

    for expert_idx in 0..EXPERT_COUNT {
        let offset = (expert_idx as u64) * EXPERT_SLICE_BYTES;
        let range = BufferRange::new(arena_handle, offset, EXPERT_SLICE_BYTES);
        let access = BufferRangeAccess::write(range);

        assert!(
            tracker.is_disjoint_dispatch(&[access]),
            "expert {expert_idx} projection must be detected as disjoint"
        );
        let detected = tracker.detect_dispatch_hazard(&[access]);
        assert_eq!(detected, None);

        let had_unbarriered = tracker.has_unbarriered_activity();
        if had_unbarriered {
            tracker.record_elided_barrier();
        }

        tracker.record_dispatch_accesses(KernelId::new("moe_expert_proj"), &[access], false, None);
    }

    assert_eq!(tracker.emitted_barriers(), 0);
    assert_eq!(tracker.elided_barriers(), EXPERT_COUNT - 1);
    assert_eq!(tracker.sub_buffer_records().len(), 0);
    assert_eq!(tracker.dispatch_log().len(), EXPERT_COUNT);
}

#[test]
fn test_mha_qkv_disjoint_writes_and_overlapping_reads() {
    let mut tracker = HazardTracker::new();
    let qkv_handle = BufferHandle(99);

    let q_range = BufferRange::new(qkv_handle, 0, QKV_PROJECTION_BYTES);
    let k_range = BufferRange::new(qkv_handle, QKV_PROJECTION_BYTES, QKV_PROJECTION_BYTES);
    let v_range = BufferRange::new(
        qkv_handle,
        QKV_PROJECTION_BYTES.saturating_mul(2),
        QKV_PROJECTION_BYTES,
    );

    let q_access = BufferRangeAccess::write(q_range);
    let k_access = BufferRangeAccess::write(k_range);
    let v_access = BufferRangeAccess::write(v_range);

    // Q projection
    assert!(tracker.is_disjoint_dispatch(&[q_access]));
    tracker.record_dispatch_accesses(KernelId::new("proj_q"), &[q_access], false, None);

    // K projection: disjoint from Q
    assert!(tracker.is_disjoint_dispatch(&[k_access]));
    tracker.record_elided_barrier();
    tracker.record_dispatch_accesses(KernelId::new("proj_k"), &[k_access], false, None);

    // V projection: disjoint from Q and K
    assert!(tracker.is_disjoint_dispatch(&[v_access]));
    tracker.record_elided_barrier();
    tracker.record_dispatch_accesses(KernelId::new("proj_v"), &[v_access], false, None);

    assert_eq!(tracker.emitted_barriers(), 0);
    assert_eq!(tracker.elided_barriers(), 2);

    // Now an overlapping attention dispatch reading across Q and K boundaries: [512, 1536)
    let overlap_read_range = BufferRange::new(qkv_handle, 512, 1024);
    let overlap_read_access = BufferRangeAccess::read(overlap_read_range);

    assert!(!tracker.is_disjoint_dispatch(&[overlap_read_access]));
    let all_hazards = tracker.detect_all_dispatch_hazards(&[overlap_read_access]);
    assert_eq!(all_hazards.len(), 2);

    assert_eq!(all_hazards[0].kind, HazardKind::ReadAfterWrite);
    assert_eq!(all_hazards[0].offset(), 512);
    assert_eq!(all_hazards[0].size(), 512);
    assert_eq!(all_hazards[0].end(), 1024);

    assert_eq!(all_hazards[1].kind, HazardKind::ReadAfterWrite);
    assert_eq!(all_hazards[1].offset(), 1024);
    assert_eq!(all_hazards[1].size(), 512);
    assert_eq!(all_hazards[1].end(), 1536);

    // Record the barrier with fine-grained sub-buffer records
    tracker.record_barriers(&all_hazards);
    assert_eq!(tracker.emitted_barriers(), 1);

    let sub_records = tracker.sub_buffer_records();
    assert_eq!(sub_records.len(), 2);
    let expected_0 = SubBufferHazardRecord::new(HazardKind::ReadAfterWrite, qkv_handle, 512, 512);
    assert_eq!(sub_records[0], expected_0);
    assert_eq!(sub_records[0].byte_range(), 512..1024);

    let expected_1 = SubBufferHazardRecord::new(HazardKind::ReadAfterWrite, qkv_handle, 1024, 512);
    assert_eq!(sub_records[1], expected_1);
    assert_eq!(sub_records[1].byte_range(), 1024..1536);
}

#[test]
fn test_war_and_waw_sub_buffer_ranges() {
    let mut tracker = HazardTracker::new();
    let handle = BufferHandle(77);

    // 1. WAR hazard on sub-range: read [0, 2048), write [1024, 3072) -> overlap [1024, 2048)
    let read_access = BufferRangeAccess::read(BufferRange::new(handle, 0, 2048));
    tracker.record_dispatch_accesses(KernelId::new("reader"), &[read_access], false, None);

    let write_access = BufferRangeAccess::write(BufferRange::new(handle, 1024, 2048));
    let war_hazards_list = tracker.detect_all_dispatch_hazards(&[write_access]);
    assert_eq!(war_hazards_list.len(), 1);
    assert_eq!(war_hazards_list[0].kind, HazardKind::WriteAfterRead);
    assert_eq!(war_hazards_list[0].offset(), 1024);
    assert_eq!(war_hazards_list[0].size(), 1024);

    tracker.record_barriers(&war_hazards_list);
    assert_eq!(tracker.emitted_barriers(), 1);
    let sub_records = tracker.sub_buffer_records();
    assert_eq!(sub_records.len(), 1);
    assert_eq!(sub_records[0].kind, HazardKind::WriteAfterRead);
    assert_eq!(sub_records[0].offset_bytes, 1024);
    assert_eq!(sub_records[0].size_bytes, 1024);

    // 2. WAW hazard on sub-range: write [0, 2048), write [1024, 3072) -> overlap [1024, 2048)
    let write1 = BufferRangeAccess::write(BufferRange::new(handle, 0, 2048));
    tracker.record_dispatch_accesses(KernelId::new("writer1"), &[write1], false, None);

    let write2 = BufferRangeAccess::write(BufferRange::new(handle, 1024, 2048));
    let waw_conflicts_list = tracker.detect_all_dispatch_hazards(&[write2]);
    assert_eq!(waw_conflicts_list.len(), 1);
    assert_eq!(waw_conflicts_list[0].kind, HazardKind::WriteAfterWrite);
    assert_eq!(waw_conflicts_list[0].offset(), 1024);
    assert_eq!(waw_conflicts_list[0].size(), 1024);

    tracker.record_barriers(&waw_conflicts_list);
    assert_eq!(tracker.emitted_barriers(), 2);
    let all_sub_records = tracker.sub_buffer_records();
    assert_eq!(all_sub_records.len(), 2);
    assert_eq!(all_sub_records[1].kind, HazardKind::WriteAfterWrite);
    assert_eq!(all_sub_records[1].offset_bytes, 1024);
    assert_eq!(all_sub_records[1].size_bytes, 1024);
}

#[test]
fn test_synthetic_stream_disjoint_moe_elides_barriers_in_hazard_tracked_mode()
-> Result<(), DeviceError> {
    let commands = Arc::new(Mutex::new(Vec::new()));
    let device: Arc<dyn ComputeDevice> = Arc::new(SyntheticDevice::new(Arc::clone(&commands)));

    let arena_bytes = usize::try_from(MOE_ARENA_SIZE_BYTES)
        .map_err(|err| DeviceError::Unsupported(format!("arena size overflow: {err}")))?;
    let arena = TypedBuffer::<u8>::storage(device.as_ref(), arena_bytes)?;

    let mut stream = CommandStream::new(Arc::clone(&device));
    assert_eq!(
        stream.barrier_schedule_mode(),
        BarrierScheduleMode::HazardTracked
    );
    stream.begin()?;

    let kernels: Vec<SyntheticKernel> = (0..EXPERT_COUNT)
        .map(|idx| SyntheticKernel::new(KernelId::new(EXPERT_NAMES[idx]), true))
        .collect();

    let slice_bytes = usize::try_from(EXPERT_SLICE_BYTES)
        .map_err(|err| DeviceError::Unsupported(format!("slice size overflow: {err}")))?;
    for (expert_idx, kernel) in kernels.iter().enumerate().take(EXPERT_COUNT) {
        let start = expert_idx * slice_bytes;
        let end = start + slice_bytes;
        let slice = arena.try_slice(start..end)?;
        stream.dispatch(kernel, GRID_ONE_WG, &[&slice])?;
    }

    assert_eq!(stream.hazard_tracker().emitted_barriers(), 0);
    assert_eq!(stream.hazard_tracker().elided_barriers(), EXPERT_COUNT - 1);

    let recorded = match commands.lock() {
        Ok(g) => g.clone(),
        Err(p) => p.into_inner().clone(),
    };

    let barrier_commands = recorded
        .iter()
        .filter(|cmd| matches!(cmd, SyntheticCommand::Barrier(..)))
        .count();
    let dispatch_commands = recorded
        .iter()
        .filter(|cmd| matches!(cmd, SyntheticCommand::Dispatch(..)))
        .count();

    assert_eq!(dispatch_commands, EXPERT_COUNT);
    assert_eq!(
        barrier_commands, 0,
        "zero pipeline barriers must be emitted for disjoint MoE expert dispatches"
    );

    Ok(())
}

#[test]
fn test_gate_r_force_whole_buffer_on_disjoint_emits_barriers() -> Result<(), DeviceError> {
    let commands = Arc::new(Mutex::new(Vec::new()));
    let device: Arc<dyn ComputeDevice> = Arc::new(SyntheticDevice::new(Arc::clone(&commands)));

    let arena_bytes = usize::try_from(MOE_ARENA_SIZE_BYTES)
        .map_err(|err| DeviceError::Unsupported(format!("arena size overflow: {err}")))?;
    let arena = TypedBuffer::<u8>::storage(device.as_ref(), arena_bytes)?;

    let mut stream = CommandStream::new(Arc::clone(&device));
    stream.set_barrier_schedule_mode(BarrierScheduleMode::ForceWholeBufferOnDisjoint);
    assert_eq!(
        stream.barrier_schedule_mode(),
        BarrierScheduleMode::ForceWholeBufferOnDisjoint
    );
    stream.begin()?;

    let kernels: Vec<SyntheticKernel> = (0..EXPERT_COUNT)
        .map(|idx| SyntheticKernel::new(KernelId::new(GATE_R_NAMES[idx]), true))
        .collect();

    let slice_bytes = usize::try_from(EXPERT_SLICE_BYTES)
        .map_err(|err| DeviceError::Unsupported(format!("slice size overflow: {err}")))?;
    for (expert_idx, kernel) in kernels.iter().enumerate().take(EXPERT_COUNT) {
        let start = expert_idx * slice_bytes;
        let end = start + slice_bytes;
        let slice = arena.try_slice(start..end)?;
        stream.dispatch(kernel, GRID_ONE_WG, &[&slice])?;
    }

    // Gate R proof: under ForceWholeBufferOnDisjoint, every dispatch after the first emits a barrier!
    assert_eq!(
        stream.hazard_tracker().emitted_barriers(),
        EXPERT_COUNT - 1,
        "Gate R: ForceWholeBufferOnDisjoint must force whole-buffer barrier emission on disjoint ranges"
    );

    let recorded = match commands.lock() {
        Ok(g) => g.clone(),
        Err(p) => p.into_inner().clone(),
    };

    let barrier_commands = recorded
        .iter()
        .filter(|cmd| matches!(cmd, SyntheticCommand::Barrier(..)))
        .count();

    assert_eq!(
        barrier_commands,
        EXPERT_COUNT - 1,
        "Gate R: exactly 7 barriers must be emitted when whole-buffer barriers are forced on disjoint ranges"
    );

    Ok(())
}

#[test]
#[should_panic(
    expected = "assertion `left == right` failed: zero barriers expected on disjoint slices"
)]
fn test_gate_r_panics_when_asserting_zero_barriers_under_forced_mode() {
    let commands = Arc::new(Mutex::new(Vec::new()));
    let device: Arc<dyn ComputeDevice> = Arc::new(SyntheticDevice::new(Arc::clone(&commands)));

    let arena_bytes = match usize::try_from(MOE_ARENA_SIZE_BYTES) {
        Ok(b) => b,
        Err(err) => panic!("arena size overflow: {err}"),
    };
    let arena = match TypedBuffer::<u8>::storage(device.as_ref(), arena_bytes) {
        Ok(buf) => buf,
        Err(err) => panic!("storage failed: {err}"),
    };

    let mut stream = CommandStream::new(Arc::clone(&device));
    stream.set_barrier_schedule_mode(BarrierScheduleMode::ForceWholeBufferOnDisjoint);
    if let Err(err) = stream.begin() {
        panic!("begin failed: {err}");
    }

    let kernels: Vec<SyntheticKernel> = (0..EXPERT_COUNT)
        .map(|idx| SyntheticKernel::new(KernelId::new(PANIC_NAMES[idx]), true))
        .collect();

    let slice_bytes = match usize::try_from(EXPERT_SLICE_BYTES) {
        Ok(b) => b,
        Err(err) => panic!("slice size overflow: {err}"),
    };
    for (expert_idx, kernel) in kernels.iter().enumerate().take(EXPERT_COUNT) {
        let start = expert_idx * slice_bytes;
        let end = start + slice_bytes;
        let slice = match arena.try_slice(start..end) {
            Ok(s) => s,
            Err(err) => panic!("try_slice failed: {err}"),
        };
        if let Err(err) = stream.dispatch(kernel, GRID_ONE_WG, &[&slice]) {
            panic!("dispatch failed: {err}");
        }
    }

    // This assertion MUST fail under ForceWholeBufferOnDisjoint mode (Gate R evidence)
    assert_eq!(
        stream.hazard_tracker().emitted_barriers(),
        0,
        "zero barriers expected on disjoint slices"
    );
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
#[test]
fn test_vulkan_command_list_records_sub_buffer_barriers() -> Result<(), Box<dyn std::error::Error>>
{
    use gpu_compute::vulkan::Binding;
    let ctx = match gpu_compute::vulkan::Context::new() {
        Ok(c) => c,
        Err(err) => {
            tracing::warn!("Skipping Vulkan CommandList test: {err}");
            return Ok(());
        }
    };

    let buf = ctx.storage::<u32>(1024)?;
    let raw_buf = buf.raw_buffer();

    let mut cmd = ctx.command_list()?;

    cmd.barrier_sub_buffer_range(raw_buf, 1024, 512)?;
    cmd.barrier_sub_buffer_ranges(&[(raw_buf, 2048, 256), (raw_buf, 3072, 128)])?;

    let recorded = cmd.recorded_sub_buffer_barriers();
    assert_eq!(recorded.len(), 3);
    assert_eq!(recorded[0], (raw_buf, 1024, 512));
    assert_eq!(recorded[1], (raw_buf, 2048, 256));
    assert_eq!(recorded[2], (raw_buf, 3072, 128));

    let fence = cmd.submit()?;
    fence.wait()?;

    Ok(())
}

#[test]
fn test_scoped_sub_buffer_barrier_preserves_unrelated_pending_hazards() {
    let mut tracker = HazardTracker::new();
    let buf_a = BufferHandle(10);
    let buf_b = BufferHandle(20);

    // Dispatch 0 writes Buffer A [0, 1024) and Buffer B [0, 512).
    let write_a = BufferRangeAccess::write(BufferRange::new(buf_a, 0, 1024));
    let write_b = BufferRangeAccess::write(BufferRange::new(buf_b, 0, 512));
    tracker.record_dispatch_accesses(KernelId::new("d0_writer"), &[write_a, write_b], false, None);

    // Dispatch 1 reads only the middle sub-range of Buffer A [256, 768).
    let read_a_mid = BufferRangeAccess::read(BufferRange::new(buf_a, 256, 512));
    let d1_hazards = tracker.detect_all_dispatch_hazards(&[read_a_mid]);
    assert_eq!(d1_hazards.len(), 1);
    assert_eq!(d1_hazards[0].range, BufferRange::new(buf_a, 256, 512));

    // Scoped sub-buffer barrier clears only Buffer A [256, 768); Buffer B [0, 512) and
    // Buffer A [0, 256) / [768, 1024) remain unbarriered!
    tracker.record_barriers(&d1_hazards);
    tracker.record_dispatch_accesses(
        KernelId::new("d1_reader_a_mid"),
        &[read_a_mid],
        true,
        d1_hazards.first().copied(),
    );

    // Re-reading Buffer A [256, 768) is now hazard-free:
    assert_eq!(tracker.detect_all_dispatch_hazards(&[read_a_mid]), &[]);

    // Reading Buffer B [0, 512) MUST still detect the RAW hazard from Dispatch 0!
    let read_b = BufferRangeAccess::read(BufferRange::new(buf_b, 0, 512));
    let d2_hazards = tracker.detect_all_dispatch_hazards(&[read_b]);
    assert_eq!(d2_hazards.len(), 1);
    assert_eq!(d2_hazards[0].kind, HazardKind::ReadAfterWrite);
    assert_eq!(d2_hazards[0].range, BufferRange::new(buf_b, 0, 512));

    // Reading Buffer A's unbarriered prefix [0, 256) and suffix [768, 1024) MUST also detect RAW!
    let read_a_full = BufferRangeAccess::read(BufferRange::new(buf_a, 0, 1024));
    let d3_hazards = tracker.detect_all_dispatch_hazards(&[read_a_full]);
    assert_eq!(d3_hazards.len(), 2);
    assert_eq!(d3_hazards[0].range, BufferRange::new(buf_a, 0, 256));
    assert_eq!(d3_hazards[1].range, BufferRange::new(buf_a, 768, 256));
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
#[test]
fn test_vulkan_stream_flushes_all_pending_writes_when_barrier_triggers()
-> Result<(), Box<dyn std::error::Error>> {
    use ash::vk::Handle as _;
    use gpu_compute::Binding as _;

    const WRITE_WGSL: &str = include_str!("shaders/double_into.tmpl.wgsl");
    let ctx = match gpu_compute::vulkan::Context::new() {
        Ok(c) => Arc::new(c),
        Err(err) => {
            tracing::warn!("Skipping Vulkan stream barrier flush test: {err}");
            return Ok(());
        }
    };
    let dev: Arc<dyn ComputeDevice> = ctx;
    let kernel = dev.compile(&KernelSpec::new(KernelId::new("double_into"), WRITE_WGSL))?;

    let src = TypedBuffer::<u32>::storage_from(dev.as_ref(), &[1, 2, 3, 4])?;
    let buf_a = TypedBuffer::<u32>::storage_from(dev.as_ref(), &[0; 4])?;
    let buf_b = TypedBuffer::<u32>::storage_from(dev.as_ref(), &[0; 4])?;
    let dst_a = TypedBuffer::<u32>::storage_from(dev.as_ref(), &[0; 4])?;
    let dst_b = TypedBuffer::<u32>::storage_from(dev.as_ref(), &[0; 4])?;

    let rw = [
        gpu_compute::stream::BufferAccess::Read,
        gpu_compute::stream::BufferAccess::Write,
    ];
    let mut stream = CommandStream::recording(Arc::clone(&dev))?;
    // D0 writes buf_a; D1 writes buf_b (disjoint -> 0 barriers so far).
    stream.dispatch_with_accesses(kernel.as_ref(), GRID_ONE_WG, &[&src, &buf_a], &rw, &[])?;
    stream.dispatch_with_accesses(kernel.as_ref(), GRID_ONE_WG, &[&src, &buf_b], &rw, &[])?;
    assert_eq!(stream.emitted_barrier_count(), 0);

    // D2 reads buf_a (triggers barrier #1); D3 reads buf_b (parallel with D2 -> still 1 barrier!).
    stream.dispatch_with_accesses(kernel.as_ref(), GRID_ONE_WG, &[&buf_a, &dst_a], &rw, &[])?;
    stream.dispatch_with_accesses(kernel.as_ref(), GRID_ONE_WG, &[&buf_b, &dst_b], &rw, &[])?;
    assert_eq!(stream.emitted_barrier_count(), 1);

    // Inspect underlying Vulkan CommandList: buf_a receives the triggering sub-buffer hazard
    // telemetry, and a global VkMemoryBarrier (or explicit buf_b barrier) guarantees D3's read of
    // buf_b has a valid SHADER_WRITE -> SHADER_READ memory dependency!
    let cmd_list = stream
        .recorder_any_mut()?
        .downcast_mut::<gpu_compute::vulkan::CommandList>()
        .expect("Vulkan CommandList");
    let raw_a = ash::vk::Buffer::from_raw(buf_a.buffer().handle().0);
    let raw_b = ash::vk::Buffer::from_raw(buf_b.buffer().handle().0);
    let recorded = cmd_list.recorded_sub_buffer_barriers().to_vec();
    let global_barriers = cmd_list.recorded_global_memory_barriers();
    assert!(
        recorded.iter().any(|&(b, _, _)| b == raw_a),
        "buf_a must receive a recorded sub-buffer hazard entry: {recorded:?}"
    );
    assert!(
        global_barriers >= 1 || recorded.iter().any(|&(b, _, _)| b == raw_b),
        "buf_b must be covered by a global VkMemoryBarrier or explicit sub-buffer barrier when pending writes are cleared: global={global_barriers}, recorded={recorded:?}"
    );

    stream.submit_and_wait()?;
    assert_eq!(dst_a.read()?, vec![4, 8, 12, 16]);
    assert_eq!(dst_b.read()?, vec![4, 8, 12, 16]);
    Ok(())
}
