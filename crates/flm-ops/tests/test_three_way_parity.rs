// verification-level: V5
//! Three-way parity tests verifying CPU, Vulkan, and WebGPU/wgpu kernel execution.
#![cfg(test)]

use std::sync::{Arc, MutexGuard, OnceLock};

use fast_rands::{Rand, RomuDuoJrRand};
use flm_ops::{
    kernels::{
        conv::{ConvParams, SHORT_CONV_KERNEL_SIZE, SHORT_CONV_STATE_LEN, short_conv1d_decode_cpu},
        elementwise::{
            ElementwiseParams, SwigluParams, clip_nan_guard_cpu, gelu_erf_cpu, silu_cpu, swiglu_cpu,
        },
        kda::{
            KDA_HEAD_DIM, KDA_NUM_HEADS, KdaGatingCpuInputs, KdaGatingParams, KdaNormQkParams,
            KdaParams, kda_gating_cpu, kda_norm_qk_cpu, kda_recurrent_cpu,
        },
        moe::{
            MoeCombineParams, NUM_EXPERTS, ROUTER_DENOM_EPS, RouterParams, TOPK, moe_combine_cpu,
            router_sigmoid_group_cpu,
        },
        norm::{NormGatedParams, NormParams, rmsnorm_cpu, rmsnorm_gated_cpu},
        qgemm::{
            DequantParams, GatherQmvCpuInputs, GatherQmvParams, QUANT_GROUP_SIZE, QmvParams,
            dequant_4bit_cpu, gather_qmv_cpu, qmv_cpu,
        },
        rope::{RopeParams, rope_interleaved_cpu},
        sampling::{ArgmaxParams, argmax_cpu, argmax_masked_cpu},
    },
    registry::KernelRegistry,
};
use flm_testkit::{
    DEVICE_NAME_CPU, DEVICE_NAME_VULKAN, DEVICE_NAME_WGPU, devices_under_test,
    tolerance::{TOL_CPU_GPU_F32, assert_rel_l2},
};
use gpu_compute::{
    buffer::{BufferDesc, BufferRef, DeviceBuffer},
    device::ComputeDevice,
    dispatch::Dispatch,
    kernel::ComputeKernel,
    recorder::Stage,
};
type TestResult = Result<(), Box<dyn std::error::Error>>;
const RMS_NORM_EPS_STABILITY: f32 = 1e-6;
/// Radix used to fold two byte-sized fields into one integer.
const BYTE_RADIX: f32 = 256.0;
/// `1 / 2^24`: scales a 24-bit integer (the full `f32` mantissa) into `[0, 1)`.
const F32_UNIFORM_SCALE: f32 = 1.0 / 16_777_216.0;
/// Deterministic `RomuDuoJr` generator for reproducible test inputs.
struct TestRand(RomuDuoJrRand);
type FastRng = TestRand;
impl TestRand {
    fn new(seed: u64) -> Self {
        Self(RomuDuoJrRand::with_seed(seed))
    }
    /// Low 32 bits of the next 64-bit output (all 64 are uniformly random).
    fn next_u32(&mut self) -> u32 {
        let [b0, b1, b2, b3, ..] = self.0.next().to_le_bytes();
        u32::from_le_bytes([b0, b1, b2, b3])
    }
    /// Uniform sample in `[0, 1)` built from 24 random bits, so no lossy cast is needed.
    fn next_f32(&mut self) -> f32 {
        let [lo, mid, hi, ..] = self.0.next().to_le_bytes();
        let mantissa = f32::from(u16::from_le_bytes([mid, hi])) * BYTE_RADIX + f32::from(lo);
        mantissa * F32_UNIFORM_SCALE
    }
    fn next_f32_range(&mut self, min: f32, max: f32) -> f32 {
        min + (max - min) * self.next_f32()
    }
}
/// Device harness holding device instance and compiled kernel registry.
struct DeviceHarness {
    name: &'static str,
    device: Arc<dyn ComputeDevice>,
    registry: Arc<KernelRegistry>,
}
type DeviceOutputsResult = Result<Vec<(&'static str, Vec<f32>)>, Box<dyn std::error::Error>>;
type HarnessGuardResult =
    Result<(&'static [DeviceHarness], MutexGuard<'static, ()>), Box<dyn std::error::Error>>;

fn get_harnesses() -> HarnessGuardResult {
    static HARNESSES: OnceLock<Vec<DeviceHarness>> = OnceLock::new();
    let guard = flm_testkit::gpu::serial_guard();
    let harnesses = if let Some(h) = HARNESSES.get() {
        h.as_slice()
    } else {
        let mut out = Vec::new();
        for td in devices_under_test() {
            let reg = KernelRegistry::new(td.device.clone())?;
            out.push(DeviceHarness {
                name: td.name,
                device: td.device,
                registry: Arc::new(reg),
            });
        }
        HARNESSES.get_or_init(move || out).as_slice()
    };
    Ok((harnesses, guard))
}
fn alloc_storage(
    dev: &dyn ComputeDevice,
    bytes: usize,
) -> Result<Arc<dyn DeviceBuffer>, Box<dyn std::error::Error>> {
    let size_u64 = u64::try_from(bytes)?;
    let desc = BufferDesc::storage(size_u64);
    Ok(dev.alloc(&desc)?)
}
fn create_buffer_with_data<T: bytemuck::NoUninit>(
    dev: &dyn ComputeDevice,
    data: &[T],
) -> Result<Arc<dyn DeviceBuffer>, Box<dyn std::error::Error>> {
    let bytes = bytemuck::cast_slice(data);
    let buf = alloc_storage(dev, bytes.len())?;
    buf.write_bytes(0, bytes)?;
    Ok(buf)
}
fn read_buffer_vec<T: bytemuck::Pod>(
    buf: &dyn DeviceBuffer,
    count: usize,
) -> Result<Vec<T>, Box<dyn std::error::Error>> {
    let mut out = vec![T::zeroed(); count];
    buf.read_bytes(0, bytemuck::cast_slice_mut(&mut out))?;
    Ok(out)
}
fn record_and_submit<P: bytemuck::NoUninit>(
    dev: &dyn ComputeDevice,
    kernel: &dyn ComputeKernel,
    grid: Dispatch,
    buffers: &[&dyn DeviceBuffer],
    params: &P,
) -> TestResult {
    let mut recorder = dev.recorder()?;
    let buf_refs: Vec<BufferRef<'_>> = buffers.iter().map(|b| BufferRef::entire(*b)).collect();
    recorder.dispatch(kernel, grid, &buf_refs, bytemuck::bytes_of(params))?;
    recorder.barrier(Stage::Compute, Stage::Host)?;
    let mut sub = recorder.submit()?;
    sub.wait()?;
    Ok(())
}
fn assert_three_way_parity_f32(
    _test_name: &str,
    cpu_ref: &[f32],
    device_outputs: &[(&'static str, Vec<f32>)],
) -> TestResult {
    let cpu_dev = device_outputs
        .iter()
        .find(|(name, _)| *name == DEVICE_NAME_CPU)
        .ok_or("CpuDevice must always be present in devices_under_test")?;
    assert_rel_l2(&cpu_dev.1, cpu_ref, TOL_CPU_GPU_F32);
    for (_name, out) in device_outputs
        .iter()
        .filter(|(n, _)| *n == DEVICE_NAME_VULKAN || *n == DEVICE_NAME_WGPU)
    {
        assert_rel_l2(out, cpu_ref, TOL_CPU_GPU_F32);
        assert_rel_l2(out, &cpu_dev.1, TOL_CPU_GPU_F32);
    }
    Ok(())
}
fn assert_three_way_parity_u32(
    test_name: &str,
    cpu_ref: &[u32],
    device_outputs: &[(&'static str, Vec<u32>)],
) -> TestResult {
    let cpu_dev = device_outputs
        .iter()
        .find(|(name, _)| *name == DEVICE_NAME_CPU)
        .ok_or("CpuDevice must always be present in devices_under_test")?;
    assert_eq!(&cpu_dev.1[..], cpu_ref, "{test_name}: CpuDevice mismatch");
    for (name, out) in device_outputs
        .iter()
        .filter(|(n, _)| *n == DEVICE_NAME_VULKAN || *n == DEVICE_NAME_WGPU)
    {
        assert_eq!(
            &out[..],
            cpu_ref,
            "{test_name}: {name} vs CPU reference mismatch"
        );
        assert_eq!(
            &out[..],
            &cpu_dev.1[..],
            "{test_name}: {name} vs CpuDevice mismatch"
        );
    }
    Ok(())
}
fn run_unary_op<P: bytemuck::NoUninit>(
    kernel_fn: impl Fn(&KernelRegistry) -> &dyn ComputeKernel,
    input: &[f32],
    params: &P,
) -> DeviceOutputsResult {
    let n = input.len();
    let n_u32 = u32::try_from(n)?;
    let grid = Dispatch::x(n_u32.div_ceil(256));
    let mut device_outputs = Vec::new();
    let (harnesses, _serial_guard) = get_harnesses()?;
    for h in harnesses {
        let in_buf = create_buffer_with_data(h.device.as_ref(), input)?;
        let out_buf = alloc_storage(h.device.as_ref(), size_of_val(input))?;
        record_and_submit(
            h.device.as_ref(),
            kernel_fn(&h.registry),
            grid,
            &[in_buf.as_ref(), out_buf.as_ref()],
            params,
        )?;
        let out = read_buffer_vec::<f32>(out_buf.as_ref(), n)?;
        device_outputs.push((h.name, out));
    }
    Ok(device_outputs)
}
#[test]
fn test_three_way_parity_silu() -> TestResult {
    let n = 256usize;
    let mut rng = FastRng::new(1001);
    let input: Vec<f32> = (0..n).map(|_idx| rng.next_f32_range(-6.0, 6.0)).collect();
    let expected_cpu: Vec<f32> = input.iter().copied().map(silu_cpu).collect();
    let params = ElementwiseParams {
        num_elements: u32::try_from(n)?,
        alpha: 0.0,
    };
    let device_outputs = run_unary_op(|r| r.silu.as_ref(), &input, &params)?;
    assert_three_way_parity_f32("silu", &expected_cpu, &device_outputs)
}
#[test]
fn test_three_way_parity_gelu_erf() -> TestResult {
    let n = 256usize;
    let mut rng = FastRng::new(1002);
    let input: Vec<f32> = (0..n).map(|_idx| rng.next_f32_range(-5.0, 5.0)).collect();
    let expected_cpu: Vec<f32> = input.iter().copied().map(gelu_erf_cpu).collect();
    let params = ElementwiseParams {
        num_elements: u32::try_from(n)?,
        alpha: 0.0,
    };
    let device_outputs = run_unary_op(|r| r.gelu_erf.as_ref(), &input, &params)?;
    assert_three_way_parity_f32("gelu_erf", &expected_cpu, &device_outputs)
}
fn run_binary_op<P: bytemuck::NoUninit>(
    kernel_fn: impl Fn(&KernelRegistry) -> &dyn ComputeKernel,
    grid: Dispatch,
    a: &[f32],
    b: &[f32],
    params: &P,
) -> DeviceOutputsResult {
    let n = a.len();
    let mut device_outputs = Vec::new();
    let (harnesses, _serial_guard) = get_harnesses()?;
    for h in harnesses {
        let a_buf = create_buffer_with_data(h.device.as_ref(), a)?;
        let b_buf = create_buffer_with_data(h.device.as_ref(), b)?;
        let out_buf = alloc_storage(h.device.as_ref(), size_of_val(a))?;
        record_and_submit(
            h.device.as_ref(),
            kernel_fn(&h.registry),
            grid,
            &[a_buf.as_ref(), b_buf.as_ref(), out_buf.as_ref()],
            params,
        )?;
        let out = read_buffer_vec::<f32>(out_buf.as_ref(), n)?;
        device_outputs.push((h.name, out));
    }
    Ok(device_outputs)
}
#[test]
fn test_three_way_parity_swiglu() -> TestResult {
    let n = 256usize;
    let n_u32 = u32::try_from(n)?;
    let mut rng = FastRng::new(1003);
    let gate: Vec<f32> = (0..n).map(|_idx| rng.next_f32_range(-4.0, 4.0)).collect();
    let up: Vec<f32> = (0..n).map(|_idx| rng.next_f32_range(-4.0, 4.0)).collect();
    let mut expected_cpu = vec![0.0f32; n];
    swiglu_cpu(&gate, &up, &mut expected_cpu);
    let params = SwigluParams {
        num_elements: n_u32,
        mode: 0,
    };
    let grid = Dispatch::x(n_u32.div_ceil(256));
    let device_outputs = run_binary_op(|r| r.swiglu.as_ref(), grid, &gate, &up, &params)?;
    assert_three_way_parity_f32("swiglu", &expected_cpu, &device_outputs)
}
#[test]
fn test_three_way_parity_clip_nan_guard() -> TestResult {
    let mut rng = FastRng::new(1004);
    let mut input = Vec::with_capacity(256);
    input.extend([-2500.0, -1000.0, -500.0, 0.0, 500.0, 1000.0, 2500.0]);
    input.extend([f32::NAN, -f32::NAN]);
    let n = 256usize;
    while input.len() < n {
        input.push(rng.next_f32_range(-1500.0, 1500.0));
    }
    let n_u32 = u32::try_from(n)?;
    let mut expected_cpu = input.clone();
    clip_nan_guard_cpu(&mut expected_cpu, 1000.0);
    let params = ElementwiseParams {
        num_elements: n_u32,
        alpha: 1000.0,
    };
    let grid = Dispatch::x(n_u32.div_ceil(256));
    let mut device_outputs = Vec::new();
    let (harnesses, _serial_guard) = get_harnesses()?;
    for h in harnesses {
        let in_buf = create_buffer_with_data(h.device.as_ref(), &input)?;
        let out_buf = alloc_storage(h.device.as_ref(), n * size_of::<f32>())?;
        let counter_buf = create_buffer_with_data(h.device.as_ref(), &[0u32])?;
        record_and_submit(
            h.device.as_ref(),
            h.registry.clip_nan_guard.as_ref(),
            grid,
            &[in_buf.as_ref(), out_buf.as_ref(), counter_buf.as_ref()],
            &params,
        )?;
        let out = read_buffer_vec::<f32>(out_buf.as_ref(), n)?;
        device_outputs.push((h.name, out));
    }
    assert_three_way_parity_f32("clip_nan_guard", &expected_cpu, &device_outputs)
}
#[test]
fn test_three_way_parity_rmsnorm() -> TestResult {
    let dim = 256usize;
    let dim_u32 = u32::try_from(dim)?;
    let mut rng = FastRng::new(2001);
    let x: Vec<f32> = (0..dim).map(|_idx| rng.next_f32_range(-3.0, 3.0)).collect();
    let weight: Vec<f32> = (0..dim).map(|_idx| rng.next_f32_range(0.5, 1.5)).collect();
    let mut expected_cpu = vec![0.0f32; dim];
    rmsnorm_cpu(&x, &weight, RMS_NORM_EPS_STABILITY, &mut expected_cpu);
    let params = NormParams {
        hidden_dim: dim_u32,
        eps: RMS_NORM_EPS_STABILITY,
    };
    let device_outputs =
        run_binary_op(|r| r.rmsnorm.as_ref(), Dispatch::x(1), &x, &weight, &params)?;
    assert_three_way_parity_f32("rmsnorm", &expected_cpu, &device_outputs)
}
#[test]
fn test_three_way_parity_rmsnorm_gated() -> TestResult {
    let dim = 256usize;
    let dim_u32 = u32::try_from(dim)?;
    let mut rng = FastRng::new(2002);
    let x: Vec<f32> = (0..dim).map(|_idx| rng.next_f32_range(-2.0, 2.0)).collect();
    let weight: Vec<f32> = (0..dim).map(|_idx| rng.next_f32_range(0.5, 1.5)).collect();
    let gate: Vec<f32> = (0..dim).map(|_idx| rng.next_f32_range(-3.0, 3.0)).collect();
    let mut expected_cpu = vec![0.0f32; dim];
    rmsnorm_gated_cpu(
        &x,
        &weight,
        &gate,
        RMS_NORM_EPS_STABILITY,
        &mut expected_cpu,
    );
    let params = NormGatedParams {
        hidden_dim: dim_u32,
        eps: RMS_NORM_EPS_STABILITY,
        use_silu: 0,
    };
    let grid = Dispatch::x(1);
    let mut device_outputs = Vec::new();
    let (harnesses, _serial_guard) = get_harnesses()?;
    for h in harnesses {
        let x_buf = create_buffer_with_data(h.device.as_ref(), &x)?;
        let w_buf = create_buffer_with_data(h.device.as_ref(), &weight)?;
        let g_buf = create_buffer_with_data(h.device.as_ref(), &gate)?;
        let out_buf = alloc_storage(h.device.as_ref(), dim * size_of::<f32>())?;
        record_and_submit(
            h.device.as_ref(),
            h.registry.rmsnorm_gated.as_ref(),
            grid,
            &[
                x_buf.as_ref(),
                w_buf.as_ref(),
                g_buf.as_ref(),
                out_buf.as_ref(),
            ],
            &params,
        )?;
        let out = read_buffer_vec::<f32>(out_buf.as_ref(), dim)?;
        device_outputs.push((h.name, out));
    }
    assert_three_way_parity_f32("rmsnorm_gated", &expected_cpu, &device_outputs)
}
#[test]
fn test_three_way_parity_qmv_4bit() -> TestResult {
    let out_features = 128usize;
    let in_features = 128usize;
    let out_u32 = u32::try_from(out_features)?;
    let in_u32 = u32::try_from(in_features)?;
    let num_groups = in_features.div_ceil(QUANT_GROUP_SIZE);
    let words_per_row = in_features.div_ceil(8);
    let total_words = out_features * words_per_row;
    let total_groups = out_features * num_groups;
    let mut rng = FastRng::new(3001);
    let x: Vec<f32> = (0..in_features)
        .map(|_idx| rng.next_f32_range(-1.0, 1.0))
        .collect();
    let w_q: Vec<u32> = (0..total_words).map(|_idx| rng.next_u32()).collect();
    let scales: Vec<f32> = (0..total_groups)
        .map(|_idx| rng.next_f32_range(0.01, 0.05))
        .collect();
    let biases: Vec<f32> = (0..total_groups)
        .map(|_idx| rng.next_f32_range(-0.5, 0.5))
        .collect();
    let mut expected_cpu = vec![0.0f32; out_features];
    qmv_cpu(
        &x,
        &w_q,
        &scales,
        &biases,
        out_features,
        in_features,
        &mut expected_cpu,
    )?;
    let params = QmvParams {
        out_features: out_u32,
        in_features: in_u32,
    };
    let grid = Dispatch::x(out_u32);
    let mut device_outputs = Vec::new();
    let (harnesses, _serial_guard) = get_harnesses()?;
    for h in harnesses {
        let x_buf = create_buffer_with_data(h.device.as_ref(), &x)?;
        let w_buf = create_buffer_with_data(h.device.as_ref(), &w_q)?;
        let s_buf = create_buffer_with_data(h.device.as_ref(), &scales)?;
        let b_buf = create_buffer_with_data(h.device.as_ref(), &biases)?;
        let out_buf = alloc_storage(h.device.as_ref(), out_features * size_of::<f32>())?;
        record_and_submit(
            h.device.as_ref(),
            h.registry.qmv_4bit.as_ref(),
            grid,
            &[
                x_buf.as_ref(),
                w_buf.as_ref(),
                s_buf.as_ref(),
                b_buf.as_ref(),
                out_buf.as_ref(),
            ],
            &params,
        )?;
        let out = read_buffer_vec::<f32>(out_buf.as_ref(), out_features)?;
        device_outputs.push((h.name, out));
    }
    assert_three_way_parity_f32("qmv_4bit", &expected_cpu, &device_outputs)
}
#[test]
fn test_three_way_parity_gather_qmv_4bit() -> TestResult {
    let num_experts = 8usize;
    let top_k = 4usize;
    let out_features = 64usize;
    let in_features = 64usize;
    let out_u32 = u32::try_from(out_features)?;
    let in_u32 = u32::try_from(in_features)?;
    let topk_u32 = u32::try_from(top_k)?;
    let num_groups = in_features.div_ceil(QUANT_GROUP_SIZE);
    let words_per_row = in_features.div_ceil(8);
    let total_words = num_experts * out_features * words_per_row;
    let total_groups = num_experts * out_features * num_groups;
    let mut rng = FastRng::new(3002);
    let x: Vec<f32> = (0..in_features)
        .map(|_idx| rng.next_f32_range(-1.0, 1.0))
        .collect();
    let expert_indices: Vec<u32> = vec![0, 2, 5, 7];
    let w_q: Vec<u32> = (0..total_words).map(|_idx| rng.next_u32()).collect();
    let scales: Vec<f32> = (0..total_groups)
        .map(|_idx| rng.next_f32_range(0.01, 0.05))
        .collect();
    let biases: Vec<f32> = (0..total_groups)
        .map(|_idx| rng.next_f32_range(-0.5, 0.5))
        .collect();
    let mut expected_cpu = vec![0.0f32; top_k * out_features];
    let mut inputs = GatherQmvCpuInputs {
        x: &x,
        expert_indices: &expert_indices,
        w_q: &w_q,
        scales: &scales,
        biases: &biases,
        out_features,
        in_features,
        out: &mut expected_cpu,
    };
    gather_qmv_cpu(&mut inputs)?;
    let params = GatherQmvParams {
        out_features: out_u32,
        in_features: in_u32,
        top_k: topk_u32,
        num_experts: u32::try_from(num_experts)?,
        ..Default::default()
    };
    let grid = Dispatch::new(out_u32, topk_u32, 1);
    let mut device_outputs = Vec::new();
    let (harnesses, _serial_guard) = get_harnesses()?;
    for h in harnesses {
        let x_buf = create_buffer_with_data(h.device.as_ref(), &x)?;
        let idx_buf = create_buffer_with_data(h.device.as_ref(), &expert_indices)?;
        let w_buf = create_buffer_with_data(h.device.as_ref(), &w_q)?;
        let s_buf = create_buffer_with_data(h.device.as_ref(), &scales)?;
        let b_buf = create_buffer_with_data(h.device.as_ref(), &biases)?;
        let out_buf = alloc_storage(h.device.as_ref(), top_k * out_features * size_of::<f32>())?;
        record_and_submit(
            h.device.as_ref(),
            h.registry.gather_qmv_4bit.as_ref(),
            grid,
            &[
                x_buf.as_ref(),
                idx_buf.as_ref(),
                w_buf.as_ref(),
                s_buf.as_ref(),
                b_buf.as_ref(),
                out_buf.as_ref(),
            ],
            &params,
        )?;
        let out = read_buffer_vec::<f32>(out_buf.as_ref(), top_k * out_features)?;
        device_outputs.push((h.name, out));
    }
    assert_three_way_parity_f32("gather_qmv_4bit", &expected_cpu, &device_outputs)
}
#[test]
fn test_three_way_parity_dequant_4bit() -> TestResult {
    let rows = 32usize;
    let in_features = 64usize;
    let total_elements = rows * in_features;
    let total_u32 = u32::try_from(total_elements)?;
    let in_u32 = u32::try_from(in_features)?;
    let num_groups = in_features.div_ceil(QUANT_GROUP_SIZE);
    let words_per_row = in_features.div_ceil(8);
    let total_words = rows * words_per_row;
    let total_groups = rows * num_groups;
    let mut rng = FastRng::new(3003);
    let w_q: Vec<u32> = (0..total_words).map(|_idx| rng.next_u32()).collect();
    let scales: Vec<f32> = (0..total_groups)
        .map(|_idx| rng.next_f32_range(0.01, 0.05))
        .collect();
    let biases: Vec<f32> = (0..total_groups)
        .map(|_idx| rng.next_f32_range(-0.5, 0.5))
        .collect();
    let mut expected_cpu = vec![0.0f32; total_elements];
    dequant_4bit_cpu(&w_q, &scales, &biases, rows, in_features, &mut expected_cpu)?;
    let params = DequantParams {
        total_elements: total_u32,
        in_features: in_u32,
    };
    let grid = Dispatch::x(total_u32.div_ceil(256));
    let mut device_outputs = Vec::new();
    let (harnesses, _serial_guard) = get_harnesses()?;
    for h in harnesses {
        let w_buf = create_buffer_with_data(h.device.as_ref(), &w_q)?;
        let s_buf = create_buffer_with_data(h.device.as_ref(), &scales)?;
        let b_buf = create_buffer_with_data(h.device.as_ref(), &biases)?;
        let out_buf = alloc_storage(h.device.as_ref(), total_elements * size_of::<f32>())?;
        record_and_submit(
            h.device.as_ref(),
            h.registry.dequant_4bit.as_ref(),
            grid,
            &[
                w_buf.as_ref(),
                s_buf.as_ref(),
                b_buf.as_ref(),
                out_buf.as_ref(),
            ],
            &params,
        )?;
        let out = read_buffer_vec::<f32>(out_buf.as_ref(), total_elements)?;
        device_outputs.push((h.name, out));
    }
    assert_three_way_parity_f32("dequant_4bit", &expected_cpu, &device_outputs)
}
#[test]
fn test_three_way_parity_rope_interleaved() -> TestResult {
    let total_tokens = 2usize;
    let num_heads = 4usize;
    let head_dim = 64usize;
    let pos_offset = 5usize;
    let total_elements = total_tokens * num_heads * head_dim;
    let mut rng = FastRng::new(4001);
    let input: Vec<f32> = (0..total_elements)
        .map(|_idx| rng.next_f32_range(-2.0, 2.0))
        .collect();
    let mut expected_cpu = input.clone();
    rope_interleaved_cpu(
        &mut expected_cpu,
        total_tokens,
        num_heads,
        head_dim,
        pos_offset,
    );
    let params = RopeParams::linear(
        u32::try_from(total_tokens)?,
        u32::try_from(num_heads)?,
        u32::try_from(head_dim)?,
        u32::try_from(pos_offset)?,
        0.0,
    );
    let grid = Dispatch::new(u32::try_from(total_tokens)?, u32::try_from(num_heads)?, 1);
    let mut device_outputs = Vec::new();
    let (harnesses, _serial_guard) = get_harnesses()?;
    for h in harnesses {
        let in_out_buf = create_buffer_with_data(h.device.as_ref(), &input)?;
        record_and_submit(
            h.device.as_ref(),
            h.registry.rope_interleaved.as_ref(),
            grid,
            &[in_out_buf.as_ref()],
            &params,
        )?;
        let out = read_buffer_vec::<f32>(in_out_buf.as_ref(), total_elements)?;
        device_outputs.push((h.name, out));
    }
    assert_three_way_parity_f32("rope_interleaved", &expected_cpu, &device_outputs)
}
type DeviceU32Outputs = Vec<(&'static str, Vec<u32>)>;
fn run_device_argmax_pipeline(
    logits: &[f32],
    mask_words: Option<&[u32]>,
    params: ArgmaxParams,
) -> Result<DeviceU32Outputs, Box<dyn std::error::Error>> {
    let mut outputs = Vec::new();
    let grid = Dispatch::linear(1);
    let (harnesses, _serial_guard) = get_harnesses()?;
    for h in harnesses {
        let logits_buf = create_buffer_with_data(h.device.as_ref(), logits)?;
        let out_buf = alloc_storage(h.device.as_ref(), size_of::<u32>())?;
        if let Some(mask) = mask_words {
            let mask_buf = create_buffer_with_data(h.device.as_ref(), mask)?;
            record_and_submit(
                h.device.as_ref(),
                h.registry.argmax_masked.as_ref(),
                grid,
                &[logits_buf.as_ref(), out_buf.as_ref(), mask_buf.as_ref()],
                &params,
            )?;
        } else {
            record_and_submit(
                h.device.as_ref(),
                h.registry.argmax.as_ref(),
                grid,
                &[logits_buf.as_ref(), out_buf.as_ref()],
                &params,
            )?;
        }
        let out = read_buffer_vec::<u32>(out_buf.as_ref(), 1)?;
        outputs.push((h.name, out));
    }
    Ok(outputs)
}
#[test]
fn test_three_way_parity_argmax() -> TestResult {
    let size = 1024usize;
    let size_u32 = u32::try_from(size)?;
    let mut rng = FastRng::new(4002);
    let mut logits: Vec<f32> = (0..size)
        .map(|_idx| rng.next_f32_range(-10.0, 10.0))
        .collect();
    logits[42] = 99.0;
    let expected_cpu = argmax_cpu(&logits)?.get();
    let params = ArgmaxParams { size: size_u32 };
    let device_outputs = run_device_argmax_pipeline(&logits, None, params)?;
    assert_three_way_parity_u32("argmax", &[expected_cpu], &device_outputs)
}
#[test]
fn test_three_way_parity_argmax_masked() -> TestResult {
    let size = 1024usize;
    let size_u32 = u32::try_from(size)?;
    let mut rng = FastRng::new(4003);
    let mut logits: Vec<f32> = (0..size)
        .map(|_idx| rng.next_f32_range(-10.0, 10.0))
        .collect();
    let unmasked_peak = 100usize;
    let masked_highest = 42usize;
    logits[unmasked_peak] = 50.0;
    logits[masked_highest] = 99.0;
    let num_mask_words = size.div_ceil(32);
    let mut mask_words = vec![u32::MAX; num_mask_words];
    mask_words[masked_highest >> 5] &= !(1u32 << (masked_highest & 31));
    let expected_cpu = argmax_masked_cpu(&logits, &mask_words)?.get();
    assert_eq!(expected_cpu, u32::try_from(unmasked_peak)?);
    let params = ArgmaxParams { size: size_u32 };
    let device_outputs = run_device_argmax_pipeline(&logits, Some(&mask_words), params)?;
    assert_three_way_parity_u32("argmax_masked", &[expected_cpu], &device_outputs)
}
#[test]
fn test_three_way_parity_short_conv1d_decode() -> TestResult {
    let channels = 64usize;
    let channels_u32 = u32::try_from(channels)?;
    let state_len = channels * SHORT_CONV_STATE_LEN;
    let weight_len = channels * SHORT_CONV_KERNEL_SIZE;
    let mut rng = FastRng::new(4003);
    let x: Vec<f32> = (0..channels)
        .map(|_idx| rng.next_f32_range(-2.0, 2.0))
        .collect();
    let weight: Vec<f32> = (0..weight_len)
        .map(|_idx| rng.next_f32_range(-1.0, 1.0))
        .collect();
    let init_state: Vec<f32> = (0..state_len)
        .map(|_idx| rng.next_f32_range(-0.5, 0.5))
        .collect();
    let mut cpu_state = init_state.clone();
    let mut expected_cpu = vec![0.0f32; channels];
    short_conv1d_decode_cpu(&x, &weight, &mut cpu_state, &mut expected_cpu);
    let params = ConvParams {
        channels: channels_u32,
        seq_len: 1,
    };
    let grid = Dispatch::linear(channels_u32.div_ceil(256));
    let mut out_outputs = Vec::new();
    let mut state_outputs = Vec::new();
    let (harnesses, _serial_guard) = get_harnesses()?;
    for h in harnesses {
        let x_buf = create_buffer_with_data(h.device.as_ref(), &x)?;
        let w_buf = create_buffer_with_data(h.device.as_ref(), &weight)?;
        let s_buf = create_buffer_with_data(h.device.as_ref(), &init_state)?;
        let out_buf = alloc_storage(h.device.as_ref(), channels * size_of::<f32>())?;
        record_and_submit(
            h.device.as_ref(),
            h.registry.short_conv1d_decode.as_ref(),
            grid,
            &[
                x_buf.as_ref(),
                w_buf.as_ref(),
                s_buf.as_ref(),
                out_buf.as_ref(),
            ],
            &params,
        )?;
        let out = read_buffer_vec::<f32>(out_buf.as_ref(), channels)?;
        let st = read_buffer_vec::<f32>(s_buf.as_ref(), state_len)?;
        out_outputs.push((h.name, out));
        state_outputs.push((h.name, st));
    }
    assert_three_way_parity_f32("short_conv1d_out", &expected_cpu, &out_outputs)?;
    assert_three_way_parity_f32("short_conv1d_state", &cpu_state, &state_outputs)
}
mod three_way_parity_kda_moe;
