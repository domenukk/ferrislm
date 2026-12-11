//! Focused unit and real-GPU verification tests for batched Strata async MoE GPU sync barriers.

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};

use flm_common::{Error, Shape, WeightScheme};
use flm_ops::{CpuDevice, kernels::qmv_kquant::kquant_weight_words, tensor::GpuTensor};
use flm_simd::Q8_BLOCK_ELEMS;
use gpu_compute::{
    buffer::{BufferDesc, BufferHandle, BufferRef, DeviceBuffer},
    caps::DeviceCaps,
    device::{ComputeDevice, ReadbackTicket},
    dispatch::Dispatch,
    error::DeviceError,
    kernel::{ComputeKernel, KernelId, KernelSpec},
    readback::HostReadbackQueue,
    recorder::{CommandRecorder, Stage, Submission},
};

use super::{
    StrataGpuAccel, StrataGpuKernels, StrataGpuPolicy,
    moe_batch::{
        AsyncMoePhase1Outputs, AsyncMoePhase1Request, AsyncMoePhase2Inputs, AsyncMoePhase2Outputs,
        SharedExpertPhase1Outcome,
    },
    upload::{
        GpuHostScratch, GpuLinearKind, ResidentGpuLinear, ResidentLayerLatentDuGpu,
        ResidentLayerSharedExpertGpu, align_f32_stride, usize_to_u64_saturating,
    },
};
use crate::strata::ops_hc_ple::silu_f32;

const TEST_WIDTH: usize = Q8_BLOCK_ELEMS;
const TEST_ELL: usize = Q8_BLOCK_ELEMS;
const TEST_SH_FF: usize = Q8_BLOCK_ELEMS;
const TEST_N_EXPERT: usize = 8;
const TEST_NUM_GROUPS: usize = 3;
const BF16_PER_U32: usize = 2;

const WEIGHT_TAG_ROUTER: u16 = 11;
const WEIGHT_TAG_LATENT_D: u16 = 23;
const WEIGHT_TAG_LATENT_U_BASE: u16 = 30;
const WEIGHT_TAG_SHARED_GATE: u16 = 41;
const WEIGHT_TAG_SHARED_UP: u16 = 53;
const WEIGHT_TAG_SHARED_DOWN: u16 = 67;

const MOCK_GEMV_STEP: f32 = 0.25;
const MOCK_SWIGLU_STEP: f32 = 0.5;
const FUSED_SWIGLU_BINDINGS: usize = 5;
const GEMV_BINDINGS: usize = 3;
const F32_BYTES: usize = size_of::<f32>();
const U32_BYTES: usize = size_of::<u32>();
const FLOAT_TOL: f32 = 1.0e-5;

#[derive(Debug, Clone, Copy)]
struct ByteRange {
    start: usize,
    end: usize,
}

#[derive(Debug, Default)]
struct MockCounters {
    submits: AtomicU64,
    dispatches: AtomicU64,
    copies: AtomicU64,
    barriers: AtomicU64,
    enqueue_reads: AtomicU64,
}

impl MockCounters {
    fn submits(&self) -> u64 {
        self.submits.load(Ordering::Relaxed)
    }

    fn dispatches(&self) -> u64 {
        self.dispatches.load(Ordering::Relaxed)
    }

    fn copies(&self) -> u64 {
        self.copies.load(Ordering::Relaxed)
    }

    fn enqueue_reads(&self) -> u64 {
        self.enqueue_reads.load(Ordering::Relaxed)
    }
}

#[derive(Debug)]
struct MockBuffer {
    handle: BufferHandle,
    size_bytes: u64,
    data: Mutex<Vec<u8>>,
}

impl MockBuffer {
    fn new(handle: BufferHandle, size_bytes: u64) -> Self {
        let len = usize::try_from(size_bytes).expect("mock buffer size fits usize");
        Self {
            handle,
            size_bytes,
            data: Mutex::new(vec![0u8; len]),
        }
    }

    fn checked_range(&self, offset: u64, len: usize) -> Result<ByteRange, DeviceError> {
        let len_u64 = usize_to_u64_saturating(len);
        let end = offset
            .checked_add(len_u64)
            .ok_or(DeviceError::OutOfBounds {
                offset,
                size: len_u64,
                buffer_size: self.size_bytes,
            })?;
        if end > self.size_bytes {
            return Err(DeviceError::OutOfBounds {
                offset,
                size: len_u64,
                buffer_size: self.size_bytes,
            });
        }
        let start = usize::try_from(offset).map_err(|err| DeviceError::Backend {
            message: err.to_string(),
        })?;
        let end_usize = usize::try_from(end).map_err(|err| DeviceError::Backend {
            message: err.to_string(),
        })?;
        Ok(ByteRange {
            start,
            end: end_usize,
        })
    }
}

impl DeviceBuffer for MockBuffer {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn handle(&self) -> BufferHandle {
        self.handle
    }

    fn size_bytes(&self) -> u64 {
        self.size_bytes
    }

    fn write_bytes(&self, offset: u64, data: &[u8]) -> Result<(), DeviceError> {
        let range = self.checked_range(offset, data.len())?;
        let mut guard = match self.data.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard[range.start..range.end].copy_from_slice(data);
        drop(guard);
        Ok(())
    }

    fn read_bytes(&self, offset: u64, out: &mut [u8]) -> Result<(), DeviceError> {
        let range = self.checked_range(offset, out.len())?;
        let guard = match self.data.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        out.copy_from_slice(&guard[range.start..range.end]);
        drop(guard);
        Ok(())
    }
}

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

    fn push_constant_size(&self) -> u32 {
        32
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
struct MockRecorder {
    counters: Arc<MockCounters>,
}

fn read_first_f32(binding: &BufferRef<'_>) -> Result<f32, DeviceError> {
    let mut raw = [0u8; F32_BYTES];
    binding.buffer.read_bytes(binding.offset_bytes, &mut raw)?;
    Ok(f32::from_le_bytes(raw))
}

fn read_first_u16_tag(binding: &BufferRef<'_>) -> Result<u16, DeviceError> {
    let mut raw = [0u8; U32_BYTES];
    binding.buffer.read_bytes(binding.offset_bytes, &mut raw)?;
    let word = u32::from_le_bytes(raw);
    u16::try_from(word).map_err(|err| DeviceError::Backend {
        message: format!("mock weight tag overflows u16: {err}"),
    })
}

fn write_f32_pattern(dst: &BufferRef<'_>, base: f32, step: f32) -> Result<(), DeviceError> {
    let byte_len = usize::try_from(dst.len_bytes).map_err(|err| DeviceError::Backend {
        message: err.to_string(),
    })?;
    let count = byte_len.div_euclid(F32_BYTES);
    let mut vals = Vec::with_capacity(count);
    for idx in 0..count {
        let idx_u16 = u16::try_from(idx).map_err(|err| DeviceError::Backend {
            message: err.to_string(),
        })?;
        vals.push(f32::from(idx_u16).mul_add(step, base));
    }
    dst.buffer
        .write_bytes(dst.offset_bytes, bytemuck::cast_slice(&vals))
}

impl CommandRecorder for MockRecorder {
    fn dispatch(
        &mut self,
        _kernel: &dyn ComputeKernel,
        _grid: Dispatch,
        bindings: &[BufferRef<'_>],
        _params: &[u8],
    ) -> Result<(), DeviceError> {
        self.counters.dispatches.fetch_add(1, Ordering::Relaxed);
        match bindings.len() {
            GEMV_BINDINGS => {
                let x0 = read_first_f32(&bindings[0])?;
                let tag = read_first_u16_tag(&bindings[1])?;
                write_f32_pattern(&bindings[2], f32::from(tag) + x0, MOCK_GEMV_STEP)
            }
            FUSED_SWIGLU_BINDINGS => {
                let g0 = read_first_f32(&bindings[0])?;
                let u0 = read_first_f32(&bindings[1])?;
                let tag = read_first_u16_tag(&bindings[3])?;
                write_f32_pattern(
                    &bindings[4],
                    g0.mul_add(u0, f32::from(tag)),
                    MOCK_SWIGLU_STEP,
                )
            }
            other => Err(DeviceError::Backend {
                message: format!("unexpected mock binding count {other}"),
            }),
        }
    }

    fn barrier(&mut self, _src: Stage, _dst: Stage) -> Result<(), DeviceError> {
        self.counters.barriers.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn copy(&mut self, src: BufferRef<'_>, dst: BufferRef<'_>) -> Result<(), DeviceError> {
        self.counters.copies.fetch_add(1, Ordering::Relaxed);
        let len = usize::try_from(src.len_bytes).map_err(|err| DeviceError::Backend {
            message: err.to_string(),
        })?;
        let mut tmp = vec![0u8; len];
        src.buffer.read_bytes(src.offset_bytes, &mut tmp)?;
        dst.buffer.write_bytes(dst.offset_bytes, &tmp)
    }

    fn submit(self: Box<Self>) -> Result<Box<dyn Submission>, DeviceError> {
        self.counters.submits.fetch_add(1, Ordering::Relaxed);
        Ok(Box::new(MockSubmission))
    }
}

#[derive(Debug)]
struct MockStrataDevice {
    caps: DeviceCaps,
    next_handle: AtomicU64,
    readbacks: HostReadbackQueue,
    counters: Arc<MockCounters>,
}

impl MockStrataDevice {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            caps: CpuDevice::new().caps().clone(),
            next_handle: AtomicU64::new(1),
            readbacks: HostReadbackQueue::new(),
            counters: Arc::new(MockCounters::default()),
        })
    }
}

impl ComputeDevice for MockStrataDevice {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn name(&self) -> &'static str {
        "mock-strata-gpu"
    }

    fn caps(&self) -> &DeviceCaps {
        &self.caps
    }

    fn alloc(&self, desc: &BufferDesc) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        let handle = BufferHandle(self.next_handle.fetch_add(1, Ordering::Relaxed));
        Ok(Arc::new(MockBuffer::new(handle, desc.size_bytes)))
    }

    fn compile(&self, spec: &KernelSpec<'_>) -> Result<Arc<dyn ComputeKernel>, DeviceError> {
        Ok(Arc::new(MockKernel { id: spec.id }))
    }

    fn recorder(&self) -> Result<Box<dyn CommandRecorder>, DeviceError> {
        Ok(Box::new(MockRecorder {
            counters: Arc::clone(&self.counters),
        }))
    }

    fn enqueue_read(
        &self,
        buffer: &dyn DeviceBuffer,
        offset: usize,
        len: usize,
    ) -> Result<ReadbackTicket, DeviceError> {
        self.counters.enqueue_reads.fetch_add(1, Ordering::Relaxed);
        self.readbacks.enqueue(buffer, offset, len)
    }

    fn poll_read(&self, ticket: ReadbackTicket) -> Result<Option<Vec<u8>>, DeviceError> {
        self.readbacks.poll(ticket)
    }
}

fn poll_ready<F: Future>(fut: F) -> F::Output {
    let waker = std::task::Waker::noop();
    let mut cx = std::task::Context::from_waker(waker);
    match core::pin::pin!(fut).poll(&mut cx) {
        std::task::Poll::Ready(val) => val,
        std::task::Poll::Pending => panic!("mock async future must resolve immediately"),
    }
}

fn tagged_u32_tensor(dev: &Arc<dyn ComputeDevice>, words: usize, tag: u16) -> GpuTensor {
    let mut buf = vec![0u32; words.max(1)];
    buf[0] = u32::from(tag);
    GpuTensor::from_u32(Arc::clone(dev), Shape::from([buf.len()]), &buf)
        .expect("alloc tagged weight tensor")
}

const fn q4_scheme() -> WeightScheme {
    WeightScheme::Affine4 {
        group: Q8_BLOCK_ELEMS,
    }
}

fn build_mock_router(
    dev: &Arc<dyn ComputeDevice>,
    kernels: &StrataGpuKernels,
) -> ResidentGpuLinear {
    let words = (TEST_N_EXPERT * TEST_WIDTH).div_euclid(BF16_PER_U32);
    ResidentGpuLinear {
        kind: GpuLinearKind::Bf16 {
            kernel: Arc::clone(&kernels.bf16_gemv),
        },
        w_q: tagged_u32_tensor(dev, words, WEIGHT_TAG_ROUTER),
        x_buf: GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([TEST_WIDTH])).expect("x_buf"),
        y_buf: GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([TEST_N_EXPERT])).expect("y_buf"),
        in_features: TEST_WIDTH,
        out_features: TEST_N_EXPERT,
        uploaded_bytes: 0,
    }
}

fn build_mock_latent_du(
    dev: &Arc<dyn ComputeDevice>,
    kernels: &StrataGpuKernels,
) -> ResidentLayerLatentDuGpu {
    let scheme = q4_scheme();
    let d_words =
        kquant_weight_words(scheme, TEST_NUM_GROUPS * TEST_ELL, TEST_WIDTH).expect("d_words");
    let u_words = kquant_weight_words(scheme, TEST_WIDTH, TEST_ELL).expect("u_words");
    let mut u_group_w_q = Vec::with_capacity(TEST_NUM_GROUPS);
    let mut u_x_groups = Vec::with_capacity(TEST_NUM_GROUPS);
    for grp in 0..TEST_NUM_GROUPS {
        let tag = WEIGHT_TAG_LATENT_U_BASE + u16::try_from(grp).expect("grp fits u16");
        u_group_w_q.push(tagged_u32_tensor(dev, u_words, tag));
        u_x_groups
            .push(GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([TEST_ELL])).expect("u_x_buf"));
    }
    let u_y_stride_elems = align_f32_stride(TEST_WIDTH);
    ResidentLayerLatentDuGpu {
        scheme,
        kernel: Arc::clone(&kernels.qmv_q4_0),
        d_w_q: tagged_u32_tensor(dev, d_words, WEIGHT_TAG_LATENT_D),
        d_in_buf: GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([TEST_WIDTH]))
            .expect("d_in_buf"),
        d_out_buf: GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([TEST_NUM_GROUPS * TEST_ELL]))
            .expect("d_out_buf"),
        u_group_w_q,
        u_x_groups,
        u_y_buf: GpuTensor::alloc_f32(
            Arc::clone(dev),
            Shape::from([TEST_NUM_GROUPS * u_y_stride_elems]),
        )
        .expect("u_y_buf"),
        u_y_stride_elems,
        num_groups: TEST_NUM_GROUPS,
        width: TEST_WIDTH,
        ell: TEST_ELL,
        uploaded_bytes: 0,
    }
}

struct SharedDownParts {
    down_kind: GpuLinearKind,
    down_fused: Option<(WeightScheme, Arc<dyn ComputeKernel>)>,
    down_words: usize,
    mid_buf: Option<GpuTensor>,
}

fn build_mock_shared_expert(
    dev: &Arc<dyn ComputeDevice>,
    kernels: &StrataGpuKernels,
    fused_down: bool,
) -> ResidentLayerSharedExpertGpu {
    let scheme = q4_scheme();
    let gu_words = kquant_weight_words(scheme, TEST_SH_FF, TEST_WIDTH).expect("gu_words");
    let gate_kind = GpuLinearKind::KQuant {
        scheme,
        kernel: Arc::clone(&kernels.qmv_q4_0),
    };
    let up_kind = GpuLinearKind::KQuant {
        scheme,
        kernel: Arc::clone(&kernels.qmv_q4_0),
    };
    let down_parts = if fused_down {
        let down_words = kquant_weight_words(scheme, TEST_WIDTH, TEST_SH_FF).expect("down_words");
        SharedDownParts {
            down_kind: GpuLinearKind::KQuant {
                scheme,
                kernel: Arc::clone(&kernels.qmv_q4_0),
            },
            down_fused: Some((scheme, Arc::clone(&kernels.swiglu_down_q4_0))),
            down_words,
            mid_buf: None,
        }
    } else {
        let down_words = (TEST_WIDTH * TEST_SH_FF).div_euclid(BF16_PER_U32);
        SharedDownParts {
            down_kind: GpuLinearKind::Bf16 {
                kernel: Arc::clone(&kernels.bf16_gemv),
            },
            down_fused: None,
            down_words,
            mid_buf: Some(
                GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([TEST_SH_FF])).expect("mid_buf"),
            ),
        }
    };
    let sh_ff_stride_elems = align_f32_stride(TEST_SH_FF);
    ResidentLayerSharedExpertGpu {
        gate_kind,
        up_kind,
        down_kind: down_parts.down_kind,
        down_fused: down_parts.down_fused,
        gate_w_q: tagged_u32_tensor(dev, gu_words, WEIGHT_TAG_SHARED_GATE),
        up_w_q: tagged_u32_tensor(dev, gu_words, WEIGHT_TAG_SHARED_UP),
        down_w_q: tagged_u32_tensor(dev, down_parts.down_words, WEIGHT_TAG_SHARED_DOWN),
        x_buf: GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([TEST_WIDTH])).expect("sh x_buf"),
        gate_up_y_buf: GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([2 * sh_ff_stride_elems]))
            .expect("gate_up_y_buf"),
        sh_ff_stride_elems,
        mid_buf: down_parts.mid_buf,
        down_y_buf: GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([TEST_WIDTH]))
            .expect("down_y_buf"),
        width: TEST_WIDTH,
        sh_ff: TEST_SH_FF,
        uploaded_bytes: 0,
    }
}

#[derive(Clone, Copy)]
struct MockLayerFlags {
    has_router: bool,
    has_du: bool,
    has_shared: bool,
    fused_shared_down: bool,
}

struct MockAccelHarness {
    accel: StrataGpuAccel,
    counters: Arc<MockCounters>,
}

fn build_mock_accel(flags: MockLayerFlags) -> MockAccelHarness {
    let mock = MockStrataDevice::new();
    let counters = Arc::clone(&mock.counters);
    let dev: Arc<dyn ComputeDevice> = mock;
    let kernels = StrataGpuKernels::compile(&dev).expect("compile mock kernels");
    let routers = vec![flags.has_router.then(|| build_mock_router(&dev, &kernels))];
    let latent_du = vec![flags.has_du.then(|| build_mock_latent_du(&dev, &kernels))];
    let shared_experts = vec![
        flags
            .has_shared
            .then(|| build_mock_shared_expert(&dev, &kernels, flags.fused_shared_down)),
    ];
    let accel = StrataGpuAccel {
        device: dev,
        policy: StrataGpuPolicy::ForceAll,
        kernels,
        lm_head: None,
        routers,
        latent_du,
        shared_experts,
        host_scratch: Mutex::new(GpuHostScratch::with_capacities(TEST_WIDTH, TEST_WIDTH * 4)),
        cached_stream: Mutex::new(None),
        packed_readback: Mutex::new(None),
        vram_bytes_used: 0,
        dispatch_all_uploaded_layers: true,
        dispatch_count: AtomicU64::new(0),
        sync_count: AtomicU64::new(0),
    };
    MockAccelHarness { accel, counters }
}

fn assert_close(label: &str, actual: f32, expected: f32) {
    assert!(
        (actual - expected).abs() <= FLOAT_TOL,
        "{label}: actual {actual} != expected {expected}"
    );
}

#[test]
fn batched_async_moe_fused_shared_collapses_four_syncs_into_two() {
    let MockAccelHarness { accel, counters } = build_mock_accel(MockLayerFlags {
        has_router: true,
        has_du: true,
        has_shared: true,
        fused_shared_down: true,
    });
    let x = vec![2.0_f32; TEST_WIDTH];
    let mut router_logits = vec![0.0_f32; TEST_N_EXPERT];
    let mut xl_groups = vec![0.0_f32; TEST_NUM_GROUPS * TEST_ELL];
    let mut shared_mid = vec![0.0_f32; TEST_SH_FF];
    let mut shared_down = vec![0.0_f32; TEST_WIDTH];

    // Phase 1: router + latent_D + fused shared_expert in ONE submission & ONE sync barrier.
    let p1 = poll_ready(accel.try_moe_phase1_gpu_async(
        0,
        &x,
        AsyncMoePhase1Request {
            include_router: true,
            include_shared_expert: true,
        },
        AsyncMoePhase1Outputs {
            router_logits: &mut router_logits,
            xl_groups: &mut xl_groups,
            shared_mid: &mut shared_mid,
            shared_down: &mut shared_down,
        },
    ))
    .expect("phase1 fused");

    assert!(p1.router_done);
    assert!(p1.latent_d_done);
    assert_eq!(p1.shared_outcome, SharedExpertPhase1Outcome::DownReady);
    assert_eq!(counters.submits(), 1);
    assert_eq!(accel.gpu_sync_count(), 1);
    assert_eq!(counters.dispatches(), 5);
    assert_eq!(accel.gpu_dispatch_count(), 5);
    assert_eq!(counters.copies(), 3);

    // Check every output slice was scattered accurately from the single packed readback.
    assert_close(
        "router[0]",
        router_logits[0],
        f32::from(WEIGHT_TAG_ROUTER) + 2.0,
    );
    assert_close(
        "router[7]",
        router_logits[7],
        f32::from(WEIGHT_TAG_ROUTER) + 2.0 + 7.0 * MOCK_GEMV_STEP,
    );
    assert_close(
        "xl_groups[0]",
        xl_groups[0],
        f32::from(WEIGHT_TAG_LATENT_D) + 2.0,
    );
    let last_d = TEST_NUM_GROUPS * TEST_ELL - 1;
    let last_d_f = f32::from(u16::try_from(last_d).expect("last_d fits u16"));
    assert_close(
        "xl_groups[last]",
        xl_groups[last_d],
        f32::from(WEIGHT_TAG_LATENT_D) + 2.0 + last_d_f * MOCK_GEMV_STEP,
    );
    let expected_gate0 = f32::from(WEIGHT_TAG_SHARED_GATE) + 2.0;
    let expected_up0 = f32::from(WEIGHT_TAG_SHARED_UP) + 2.0;
    let expected_sh_base = expected_gate0.mul_add(expected_up0, f32::from(WEIGHT_TAG_SHARED_DOWN));
    assert_close("shared_down[0]", shared_down[0], expected_sh_base);
    assert_close(
        "shared_down[3]",
        shared_down[3],
        3.0_f32.mul_add(MOCK_SWIGLU_STEP, expected_sh_base),
    );

    // Phase 2: latent_U over non-contiguous active groups [0, 2] in ONE submission & ZERO pack copies.
    let active_groups = [0usize, 2usize];
    let mut pooled = vec![0.0_f32; active_groups.len() * TEST_ELL];
    pooled[..TEST_ELL].fill(1.0_f32);
    pooled[TEST_ELL..].fill(3.0_f32);
    let mut block_out = vec![0.0_f32; TEST_WIDTH];
    let mut unused_sh_down = vec![0.0_f32; TEST_WIDTH];

    let p2 = poll_ready(accel.try_moe_phase2_gpu_async(
        0,
        AsyncMoePhase2Inputs {
            active_groups: &active_groups,
            pooled_yl_per_active: &pooled,
            unfused_shared_mid: None,
        },
        AsyncMoePhase2Outputs {
            block_out: &mut block_out,
            shared_down: &mut unused_sh_down,
        },
    ))
    .expect("phase2 latent_u");

    assert!(p2.latent_u_done);
    assert!(!p2.shared_down_done);
    assert_eq!(counters.submits(), 2);
    assert_eq!(accel.gpu_sync_count(), 2);
    assert_eq!(counters.dispatches(), 7);
    assert_eq!(accel.gpu_dispatch_count(), 7);
    // Phase 2 single-output fast path must not perform extra device-to-device pack copies.
    assert_eq!(counters.copies(), 3);
    if cfg!(target_arch = "wasm32") {
        assert_eq!(counters.enqueue_reads(), 2);
    } else {
        assert_eq!(counters.enqueue_reads(), 0);
    }

    let u0_base = f32::from(WEIGHT_TAG_LATENT_U_BASE) + 1.0;
    let u2_base = f32::from(WEIGHT_TAG_LATENT_U_BASE + 2) + 3.0;
    assert_close("block_out[0]", block_out[0], u0_base + u2_base);
    assert_close(
        "block_out[4]",
        block_out[4],
        (u0_base + 4.0 * MOCK_GEMV_STEP) + (u2_base + 4.0 * MOCK_GEMV_STEP),
    );
}

#[test]
fn batched_async_moe_unfused_shared_down_collapses_five_syncs_into_two() {
    let MockAccelHarness { accel, counters } = build_mock_accel(MockLayerFlags {
        has_router: true,
        has_du: true,
        has_shared: true,
        fused_shared_down: false,
    });
    let x = vec![1.0_f32; TEST_WIDTH];
    let mut router_logits = vec![0.0_f32; TEST_N_EXPERT];
    let mut xl_groups = vec![0.0_f32; TEST_NUM_GROUPS * TEST_ELL];
    let mut shared_mid = vec![0.0_f32; TEST_SH_FF];
    let mut shared_down = vec![0.0_f32; TEST_WIDTH];

    // Phase 1: router + latent_D + unfused shared (gate + up) -> ONE submission.
    let p1 = poll_ready(accel.try_moe_phase1_gpu_async(
        0,
        &x,
        AsyncMoePhase1Request {
            include_router: true,
            include_shared_expert: true,
        },
        AsyncMoePhase1Outputs {
            router_logits: &mut router_logits,
            xl_groups: &mut xl_groups,
            shared_mid: &mut shared_mid,
            shared_down: &mut shared_down,
        },
    ))
    .expect("phase1 unfused");

    assert!(p1.router_done);
    assert!(p1.latent_d_done);
    assert_eq!(
        p1.shared_outcome,
        SharedExpertPhase1Outcome::MidReadyNeedsDown
    );
    assert_eq!(counters.submits(), 1);
    assert_eq!(accel.gpu_sync_count(), 1);
    assert_eq!(counters.dispatches(), 4);

    let g0 = f32::from(WEIGHT_TAG_SHARED_GATE) + 1.0;
    let u0 = f32::from(WEIGHT_TAG_SHARED_UP) + 1.0;
    let expected_mid0 = silu_f32(g0) * u0;
    assert_close("shared_mid[0]", shared_mid[0], expected_mid0);

    // Phase 2: latent_U + unfused shared_down packed into ONE submission -> total 2 sync barriers.
    let active_groups = [1usize];
    let pooled = vec![4.0_f32; TEST_ELL];
    let mut block_out = vec![0.0_f32; TEST_WIDTH];

    let p2 = poll_ready(accel.try_moe_phase2_gpu_async(
        0,
        AsyncMoePhase2Inputs {
            active_groups: &active_groups,
            pooled_yl_per_active: &pooled,
            unfused_shared_mid: Some(&shared_mid),
        },
        AsyncMoePhase2Outputs {
            block_out: &mut block_out,
            shared_down: &mut shared_down,
        },
    ))
    .expect("phase2 unfused packed");

    assert!(p2.latent_u_done);
    assert!(p2.shared_down_done);
    assert_eq!(counters.submits(), 2);
    assert_eq!(accel.gpu_sync_count(), 2);
    assert_eq!(counters.dispatches(), 6);
    assert_eq!(accel.gpu_dispatch_count(), 6);
    // Phase 1 copied 3 slots, Phase 2 copied 2 slots.
    assert_eq!(counters.copies(), 5);

    assert_close(
        "block_out[0]",
        block_out[0],
        f32::from(WEIGHT_TAG_LATENT_U_BASE + 1) + 4.0,
    );
    assert_close(
        "shared_down[0]",
        shared_down[0],
        f32::from(WEIGHT_TAG_SHARED_DOWN) + expected_mid0,
    );
}

#[test]
fn single_target_auto_shared_expert_avoids_pack_copy_and_validates_shapes() {
    let MockAccelHarness { accel, counters } = build_mock_accel(MockLayerFlags {
        has_router: false,
        has_du: false,
        has_shared: true,
        fused_shared_down: true,
    });
    let x = vec![1.5_f32; TEST_WIDTH];
    let mut router_logits = vec![0.0_f32; TEST_N_EXPERT];
    let mut xl_groups = vec![0.0_f32; TEST_NUM_GROUPS * TEST_ELL];
    let mut shared_mid = vec![0.0_f32; TEST_SH_FF];
    let mut short_down = vec![0.0_f32; TEST_WIDTH - 1];

    // Undersized output must fail loudly before submitting any GPU work.
    let err = poll_ready(accel.try_moe_phase1_gpu_async(
        0,
        &x,
        AsyncMoePhase1Request {
            include_router: false,
            include_shared_expert: true,
        },
        AsyncMoePhase1Outputs {
            router_logits: &mut router_logits,
            xl_groups: &mut xl_groups,
            shared_mid: &mut shared_mid,
            shared_down: &mut short_down,
        },
    ))
    .expect_err("undersized shared_down must fail loudly");
    assert!(matches!(err, Error::InvalidShape(_)));
    assert_eq!(counters.submits(), 0);

    // Valid single-target Auto dispatch performs 1 submit and 0 device-to-device pack copies.
    let mut shared_down = vec![0.0_f32; TEST_WIDTH];
    let p1 = poll_ready(accel.try_moe_phase1_gpu_async(
        0,
        &x,
        AsyncMoePhase1Request {
            include_router: false,
            include_shared_expert: true,
        },
        AsyncMoePhase1Outputs {
            router_logits: &mut router_logits,
            xl_groups: &mut xl_groups,
            shared_mid: &mut shared_mid,
            shared_down: &mut shared_down,
        },
    ))
    .expect("phase1 single target");

    assert!(!p1.router_done);
    assert!(!p1.latent_d_done);
    assert_eq!(p1.shared_outcome, SharedExpertPhase1Outcome::DownReady);
    assert_eq!(counters.submits(), 1);
    assert_eq!(counters.copies(), 0);
    assert_eq!(accel.gpu_sync_count(), 1);
    assert_eq!(accel.gpu_dispatch_count(), 3);
}

#[test]
fn empty_active_groups_and_unuploaded_layer_perform_zero_gpu_submits() {
    let MockAccelHarness { accel, counters } = build_mock_accel(MockLayerFlags {
        has_router: false,
        has_du: true,
        has_shared: false,
        fused_shared_down: true,
    });
    let x = vec![1.0_f32; TEST_WIDTH];
    let mut router_logits = vec![0.0_f32; TEST_N_EXPERT];
    let mut xl_groups = vec![0.0_f32; TEST_NUM_GROUPS * TEST_ELL];
    let mut shared_mid = vec![0.0_f32; TEST_SH_FF];
    let mut shared_down = vec![0.0_f32; TEST_WIDTH];

    // Out-of-range layer 1 has no uploaded weights and must not submit.
    let p1_empty = poll_ready(accel.try_moe_phase1_gpu_async(
        1,
        &x,
        AsyncMoePhase1Request {
            include_router: true,
            include_shared_expert: true,
        },
        AsyncMoePhase1Outputs {
            router_logits: &mut router_logits,
            xl_groups: &mut xl_groups,
            shared_mid: &mut shared_mid,
            shared_down: &mut shared_down,
        },
    ))
    .expect("phase1 unuploaded layer");
    assert!(!p1_empty.router_done);
    assert!(!p1_empty.latent_d_done);
    assert_eq!(
        p1_empty.shared_outcome,
        SharedExpertPhase1Outcome::NotDispatched
    );
    assert_eq!(counters.submits(), 0);

    // Empty active_groups in Phase 2 zeros block_out without submitting a GPU pass.
    let mut block_out = vec![9.0_f32; TEST_WIDTH];
    let p2_empty = poll_ready(accel.try_moe_phase2_gpu_async(
        0,
        AsyncMoePhase2Inputs {
            active_groups: &[],
            pooled_yl_per_active: &[],
            unfused_shared_mid: None,
        },
        AsyncMoePhase2Outputs {
            block_out: &mut block_out,
            shared_down: &mut shared_down,
        },
    ))
    .expect("phase2 empty active_groups");
    assert!(p2_empty.latent_u_done);
    assert!(!p2_empty.shared_down_done);
    assert_eq!(counters.submits(), 0);
    assert!(block_out.iter().all(|&v| v.to_bits() == 0));
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
#[test]
fn vulkan_force_all_async_decode_uses_two_sync_barriers_per_layer_with_cpu_parity() {
    use flm_common::{
        memory_budget::{GIB_BYTES, StrataDuChoice, StrataResidencyMode},
        policy::{DeviceProfile, MemoryArchitecture, MemoryPressure, MemoryProfile},
    };

    use crate::strata::{
        StrataExpertFormat, SyntheticStrataOptions, build_synthetic_strata_byte_sources,
        session::{StrataEngine, StrataLoadOptions, argmax_tie_lowest},
    };

    const ENV_REQUIRE_GPU: &str = "FLM_REQUIRE_GPU";
    const ENV_ENABLED: &str = "1";
    const MAX_FORCE_ALL_REL_L2: f64 = 1.5e-2;

    let require_gpu = match std::env::var(ENV_REQUIRE_GPU) {
        Ok(val) => val == ENV_ENABLED,
        Err(_missing) => false,
    };
    let dev: Arc<dyn ComputeDevice> = match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            assert!(
                !require_gpu,
                "FLM_REQUIRE_GPU=1 set but Vulkan Context::new failed: {err}"
            );
            return;
        }
    };

    let sources = build_synthetic_strata_byte_sources(SyntheticStrataOptions {
        expert_format: StrataExpertFormat::Q3kIq4Nl,
        seed: 0x191C_B47C,
        nvfp4_ple: false,
    })
    .expect("build synthetic strata byte sources");

    let profile = DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: 64 * GIB_BYTES,
            available_budget_bytes: 32 * GIB_BYTES,
            device_local_budget_bytes: 4 * GIB_BYTES,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Discrete,
            reclaimable_breakdown: None,
        },
        ..DeviceProfile::default()
    };

    let cpu_engine = StrataEngine::from_byte_sources(
        sources.clone(),
        StrataLoadOptions {
            residency_mode: StrataResidencyMode::LowRamStream,
            du_choice: StrataDuChoice::Q4,
            max_context_len: 128,
            device_profile: Some(profile.clone()),
            gpu_device: None,
            gpu_policy: StrataGpuPolicy::Disabled,
            ..StrataLoadOptions::default()
        },
    )
    .expect("load CPU reference");
    let gpu_engine = StrataEngine::from_byte_sources(
        sources,
        StrataLoadOptions {
            residency_mode: StrataResidencyMode::LowRamStream,
            du_choice: StrataDuChoice::Q4,
            max_context_len: 128,
            device_profile: Some(profile),
            gpu_device: Some(dev),
            gpu_policy: StrataGpuPolicy::ForceAll,
            ..StrataLoadOptions::default()
        },
    )
    .expect("load ForceAll GPU engine");

    let gpu = gpu_engine.model().gpu().expect("gpu active");
    let n_layers = gpu_engine.model().geom.n_layers;
    assert_eq!(gpu.uploaded_router_count(), n_layers);
    assert_eq!(gpu.uploaded_latent_du_count(), n_layers);
    assert_eq!(gpu.uploaded_shared_expert_count(), n_layers);

    let prompt = [7u32, 19, 31, 43];
    let mut cpu_sess = cpu_engine.new_session().expect("cpu session");
    let cpu_pf = cpu_sess.prefill(&prompt).expect("cpu prefill").to_vec();
    let next_tok = argmax_tie_lowest(&cpu_pf);
    let cpu_dc = cpu_sess.decode_step(next_tok).expect("cpu decode").to_vec();

    let mut gpu_sess = gpu_engine.new_session().expect("gpu session");
    let syncs_before_pf = gpu.gpu_sync_count();
    let gpu_pf = poll_ready(gpu_sess.prefill_async(&prompt))
        .expect("gpu prefill_async")
        .to_vec();
    let pf_syncs = gpu.gpu_sync_count() - syncs_before_pf;
    let lm_head_syncs = u64::from(gpu.has_gpu_lm_head());
    let expected_pf_syncs =
        usize_to_u64_saturating(prompt.len() * 2 * n_layers).saturating_add(lm_head_syncs);
    assert_eq!(
        pf_syncs, expected_pf_syncs,
        "prefill_async must execute strictly 2 MoE sync barriers per layer per token + lm_head"
    );

    let syncs_before_dc = gpu.gpu_sync_count();
    let gpu_dc = poll_ready(gpu_sess.decode_step_async(next_tok))
        .expect("gpu decode_step_async")
        .to_vec();
    let dc_syncs = gpu.gpu_sync_count() - syncs_before_dc;
    let expected_dc_syncs = usize_to_u64_saturating(2 * n_layers).saturating_add(lm_head_syncs);
    assert_eq!(
        dc_syncs, expected_dc_syncs,
        "decode_step_async must execute strictly 2 MoE sync barriers per layer + lm_head"
    );

    let rel_l2 = |a: &[f32], b: &[f32]| -> f64 {
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for (&va, &vb) in a.iter().zip(b.iter()) {
            assert!(va.is_finite() && vb.is_finite());
            let diff = f64::from(va) - f64::from(vb);
            num += diff * diff;
            den += f64::from(vb) * f64::from(vb);
        }
        (num / (den + 1.0e-30)).sqrt()
    };
    let err_pf = rel_l2(&gpu_pf, &cpu_pf);
    let err_dc = rel_l2(&gpu_dc, &cpu_dc);
    assert!(
        err_pf < MAX_FORCE_ALL_REL_L2 && err_dc < MAX_FORCE_ALL_REL_L2,
        "batched async GPU vs CPU rel_l2 exceeded {MAX_FORCE_ALL_REL_L2} (pf={err_pf}, dc={err_dc})"
    );
}
