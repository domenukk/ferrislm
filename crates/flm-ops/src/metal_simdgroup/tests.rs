use std::sync::Mutex;

use fast_rands::{Rand, RomuDuoJrRand};
use gpu_compute::{
    BufferDesc, BufferRef, CommandRecorder, Dispatch, ReadbackTicket, Stage, Submission,
};

use super::*;
use crate::kernels::gemm::{GemmCpuInputs, GemmTensors, gemm_cpu};

const METAL_TEST_SEED: u64 = 0x172A_2002;
const METAL_PARITY_TOL: f32 = 1e-5;

#[derive(Debug, Clone, PartialEq, Eq)]
struct RecordedMetalDispatch {
    id: KernelId,
    binding_count: usize,
    push_words: Vec<u32>,
    grid: Dispatch,
}

#[derive(Debug)]
struct TestMetalDevice {
    inner: crate::CpuDevice,
    caps: DeviceCaps,
    dispatched: Arc<Mutex<Vec<KernelId>>>,
    dispatch_log: Arc<Mutex<Vec<RecordedMetalDispatch>>>,
    msl_compiles: core::sync::atomic::AtomicUsize,
}

impl TestMetalDevice {
    fn new(supports_metal: bool) -> Self {
        let mut caps = crate::device::cpu::CPU_DEVICE_CAPS;
        caps.kind_hint = gpu_compute::DeviceKindHint::IntegratedGpu;
        caps.supports_f16 = true;
        caps.supports_metal_objects = supports_metal;
        Self {
            inner: crate::CpuDevice::new(),
            caps,
            dispatched: Arc::new(Mutex::new(Vec::new())),
            dispatch_log: Arc::new(Mutex::new(Vec::new())),
            msl_compiles: core::sync::atomic::AtomicUsize::new(0),
        }
    }

    fn msl_compile_count(&self) -> usize {
        self.msl_compiles
            .load(core::sync::atomic::Ordering::Relaxed)
    }

    fn take_dispatched(&self) -> Result<Vec<KernelId>> {
        let mut guard = self
            .dispatched
            .lock()
            .map_err(|e| Error::Compute(e.to_string()))?;
        Ok(core::mem::take(&mut *guard))
    }

    fn take_dispatch_log(&self) -> Result<Vec<RecordedMetalDispatch>> {
        let mut guard = self
            .dispatch_log
            .lock()
            .map_err(|e| Error::Compute(e.to_string()))?;
        Ok(core::mem::take(&mut *guard))
    }
}

#[derive(Debug)]
struct TestMetalRecorder {
    inner: Box<dyn CommandRecorder>,
    dispatched: Arc<Mutex<Vec<KernelId>>>,
    dispatch_log: Arc<Mutex<Vec<RecordedMetalDispatch>>>,
}

fn read_metal_binding_bytes(br: &BufferRef<'_>) -> std::result::Result<Vec<u8>, DeviceError> {
    let byte_len = if br.len_bytes > 0 {
        br.len_bytes
    } else {
        br.buffer.size_bytes().saturating_sub(br.offset_bytes)
    };
    let len = usize::try_from(byte_len).map_err(|e| DeviceError::ExecutionFailed {
        reason: e.to_string(),
    })?;
    let mut buf = vec![0u8; len];
    br.buffer.read_bytes(br.offset_bytes, &mut buf)?;
    Ok(buf)
}

impl CommandRecorder for TestMetalRecorder {
    fn copy(
        &mut self,
        src: BufferRef<'_>,
        dst: BufferRef<'_>,
    ) -> std::result::Result<(), DeviceError> {
        self.inner.copy(src, dst)
    }
    fn barrier(&mut self, src: Stage, dst: Stage) -> std::result::Result<(), DeviceError> {
        self.inner.barrier(src, dst)
    }
    fn dispatch(
        &mut self,
        kernel: &dyn ComputeKernel,
        grid: Dispatch,
        bindings: &[BufferRef<'_>],
        push_constants: &[u8],
    ) -> std::result::Result<(), DeviceError> {
        self.dispatched
            .lock()
            .map_err(|e| DeviceError::ExecutionFailed {
                reason: e.to_string(),
            })?
            .push(kernel.id());
        let push_words = bytemuck::try_cast_slice::<u8, u32>(push_constants)
            .map_err(|e| DeviceError::ExecutionFailed {
                reason: format!("misaligned Metal push constants: {e}"),
            })?
            .to_vec();
        self.dispatch_log
            .lock()
            .map_err(|e| DeviceError::ExecutionFailed {
                reason: e.to_string(),
            })?
            .push(RecordedMetalDispatch {
                id: kernel.id(),
                binding_count: bindings.len(),
                push_words: push_words.clone(),
                grid,
            });
        if kernel.as_any().is::<MetalSimdgroupKernel>() {
            let &[m_u, n_raw, k_u, g_u] =
                push_words
                    .as_slice()
                    .try_into()
                    .map_err(|e| DeviceError::ExecutionFailed {
                        reason: format!("expected 4 Metal push constant words: {e}"),
                    })?;
            let accum = (n_raw & METAL_SIMDGROUP_ACCUM_FLAG_BIT) != 0;
            let n_u = n_raw & !METAL_SIMDGROUP_ACCUM_FLAG_BIT;
            let to_usize = |v: u32| -> std::result::Result<usize, DeviceError> {
                usize::try_from(v).map_err(|e| DeviceError::ExecutionFailed {
                    reason: e.to_string(),
                })
            };
            let dims = (
                to_usize(m_u)?,
                to_usize(n_u)?,
                to_usize(k_u)?,
                to_usize(g_u)?,
            );
            let mut delta = vec![0.0f32; dims.0.saturating_mul(dims.1)];
            let out_binding = if kernel.id() == crate::coop_matrix_qmm::ID_QMM_PACKED {
                let [b0, b1, b2, b3] = bindings else {
                    return Err(DeviceError::ExecutionFailed {
                        reason: format!("expected 4 packed Metal bindings, got {}", bindings.len()),
                    });
                };
                let (ab, wb, psb) = (
                    read_metal_binding_bytes(b0)?,
                    read_metal_binding_bytes(b1)?,
                    read_metal_binding_bytes(b2)?,
                );
                let packed_words: &[u32] = bytemuck::cast_slice(&psb);
                let scales: Vec<f32> = packed_words
                    .iter()
                    .map(|&sb| f32::from_bits(sb << 16))
                    .collect();
                let biases: Vec<f32> = packed_words
                    .iter()
                    .map(|&sb| f32::from_bits(sb & 0xFFFF_0000))
                    .collect();
                execute_simdgroup_tiled_qmm_4bit(
                    bytemuck::cast_slice(&ab),
                    bytemuck::cast_slice(&wb),
                    &scales,
                    &biases,
                    dims,
                    &mut delta,
                )
                .map_err(|e| DeviceError::ExecutionFailed {
                    reason: e.to_string(),
                })?;
                b3
            } else {
                let [b0, b1, b2, b3, b4] = bindings else {
                    return Err(DeviceError::ExecutionFailed {
                        reason: format!(
                            "expected 5 separate Metal bindings, got {}",
                            bindings.len()
                        ),
                    });
                };
                let (ab, wb, sb, bb) = (
                    read_metal_binding_bytes(b0)?,
                    read_metal_binding_bytes(b1)?,
                    read_metal_binding_bytes(b2)?,
                    read_metal_binding_bytes(b3)?,
                );
                execute_simdgroup_tiled_qmm_4bit(
                    bytemuck::cast_slice(&ab),
                    bytemuck::cast_slice(&wb),
                    bytemuck::cast_slice(&sb),
                    bytemuck::cast_slice(&bb),
                    dims,
                    &mut delta,
                )
                .map_err(|e| DeviceError::ExecutionFailed {
                    reason: e.to_string(),
                })?;
                b4
            };
            if accum {
                let prior_bytes = read_metal_binding_bytes(out_binding)?;
                let prior_f32: &[f32] = bytemuck::cast_slice(&prior_bytes);
                for (dst, &prev) in delta.iter_mut().zip(prior_f32.iter()) {
                    *dst += prev;
                }
            }
            return out_binding
                .buffer
                .write_bytes(out_binding.offset_bytes, bytemuck::cast_slice(&delta));
        }
        self.inner.dispatch(kernel, grid, bindings, push_constants)
    }
    fn submit(self: Box<Self>) -> std::result::Result<Box<dyn Submission>, DeviceError> {
        self.inner.submit()
    }
}

impl ComputeDevice for TestMetalDevice {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
    fn name(&self) -> &'static str {
        "test_metal_device"
    }
    fn caps(&self) -> &DeviceCaps {
        &self.caps
    }
    fn alloc(&self, d: &BufferDesc) -> std::result::Result<Arc<dyn DeviceBuffer>, DeviceError> {
        self.inner.alloc(d)
    }
    fn compile(
        &self,
        spec: &KernelSpec<'_>,
    ) -> std::result::Result<Arc<dyn ComputeKernel>, DeviceError> {
        if let KernelSource::Msl {
            source,
            workgroup_size,
            push_constant_size,
            ..
        } = &spec.source
        {
            self.msl_compiles
                .fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            if spec.id == crate::coop_matrix_qmm::ID_QMM_PACKED {
                validate_metal_simdgroup_packed_msl_source(
                    source,
                    spec.entry_point,
                    *workgroup_size,
                )
                .map_err(|reason| DeviceError::CompilationFailed {
                    id: spec.id,
                    reason,
                })?;
                return Ok(Arc::new(MetalSimdgroupKernel {
                    id: spec.id,
                    workgroup_size: *workgroup_size,
                    push_constant_size: *push_constant_size,
                    msl_source: (*source).to_owned(),
                }));
            }
            return MetalSimdgroupGemmProvider::new().compile(spec.id, spec);
        }
        self.inner.compile(spec)
    }
    fn recorder(&self) -> std::result::Result<Box<dyn CommandRecorder>, DeviceError> {
        Ok(Box::new(TestMetalRecorder {
            inner: self.inner.recorder()?,
            dispatched: Arc::clone(&self.dispatched),
            dispatch_log: Arc::clone(&self.dispatch_log),
        }))
    }
    fn enqueue_read(
        &self,
        b: &dyn DeviceBuffer,
        o: usize,
        l: usize,
    ) -> std::result::Result<ReadbackTicket, DeviceError> {
        self.inner.enqueue_read(b, o, l)
    }
    fn poll_read(&self, t: ReadbackTicket) -> std::result::Result<Option<Vec<u8>>, DeviceError> {
        self.inner.poll_read(t)
    }
    fn supports_msl(&self) -> bool {
        self.caps.supports_metal_objects
    }
}

#[test]
fn test_metal_simdgroup_msl_validation_and_non_apple_capability_error() -> Result<()> {
    let provider = MetalSimdgroupGemmProvider::new();
    let tmpl = metal_simdgroup_qmm_template();
    let valid_spec = KernelSpec::from_msl(
        crate::coop_matrix_qmm::ID_QMM,
        METAL_SIMDGROUP_QMM_MSL_SOURCE,
        &METAL_GEMM_BINDINGS,
        [64, 1, 1],
    )
    .with_template(&tmpl)
    .with_entry_point(METAL_GEMM_ENTRY_POINT)
    .with_push_constant_size(METAL_GEMM_PUSH_CONSTANT_BYTES);

    let compiled = provider
        .compile(crate::coop_matrix_qmm::ID_QMM, &valid_spec)
        .map_err(|e| Error::Compute(e.to_string()))?;
    assert_eq!(compiled.id(), crate::coop_matrix_qmm::ID_QMM);
    assert_eq!(compiled.workgroup_size(), [64, 1, 1]);

    let broken_msl = "kernel void gemm_4bit_simdgroup_kernel(device float* a [[buffer(0)]]) {}";
    let broken_spec = KernelSpec::from_msl(
        crate::coop_matrix_qmm::ID_QMM,
        broken_msl,
        &METAL_GEMM_BINDINGS,
        [64, 1, 1],
    )
    .with_entry_point(METAL_GEMM_ENTRY_POINT);
    assert!(
        matches!(
            provider.compile(crate::coop_matrix_qmm::ID_QMM, &broken_spec),
            Err(DeviceError::CompilationFailed { .. })
        ),
        "MSL missing simdgroup_matrix and buffer(1..5) bindings must fail compilation"
    );

    let cpu_dev = crate::CpuDevice::new();
    assert!(
        matches!(
            provider.compile_for_device(&cpu_dev),
            Err(Error::Compute(_))
        ),
        "compile_for_device must fail with typed error when Metal simdgroup_matrix is unavailable"
    );
    Ok(())
}

#[test]
fn test_metal_simdgroup_dispatch_and_accurate_fallback_telemetry() -> Result<()> {
    let mut rng = RomuDuoJrRand::with_seed(METAL_TEST_SEED);
    let (m, n, k, gs) = (18usize, 24usize, 64usize, 64usize);
    let (w_row, g_row) = (k.div_euclid(NIBBLES_PER_U32), k.div_euclid(gs));
    let next_u16_mod = |rng: &mut RomuDuoJrRand, modulo: u64| -> u16 {
        let [b0, b1, ..] = (rng.next() % modulo).to_le_bytes();
        u16::from_le_bytes([b0, b1])
    };
    let a: Vec<f32> =
        core::iter::repeat_with(|| -0.5 + f32::from(next_u16_mod(&mut rng, 1000)) * 0.001)
            .take(m * k)
            .collect();
    let w_q: Vec<u32> = core::iter::repeat_with(|| {
        let [b0, b1, b2, b3, ..] = rng.next().to_le_bytes();
        u32::from_le_bytes([b0, b1, b2, b3])
    })
    .take(n * w_row)
    .collect();
    let scales: Vec<f32> =
        core::iter::repeat_with(|| 0.01 + f32::from(next_u16_mod(&mut rng, 400)) * 0.0001)
            .take(n * g_row)
            .collect();
    let biases: Vec<f32> =
        core::iter::repeat_with(|| -0.1 + f32::from(next_u16_mod(&mut rng, 200)) * 0.001)
            .take(n * g_row)
            .collect();
    let proj_bias: Vec<f32> = (0..n)
        .map(|i| {
            let [b0, ..] = (i as u64).to_le_bytes();
            f32::from(b0) * 0.05
        })
        .collect();

    let mut cpu_ref = vec![0.0f32; m * n];
    gemm_cpu(&mut GemmCpuInputs {
        a: &a,
        w_q: &w_q,
        scales: &scales,
        biases: &biases,
        proj_bias: None,
        m,
        n,
        k,
        out_c: &mut cpu_ref,
    })?;

    let metal_dev = Arc::new(TestMetalDevice::new(true));
    let dev_dyn: Arc<dyn ComputeDevice> = Arc::<TestMetalDevice>::clone(&metal_dev);
    let mut metal_out = vec![0.0f32; m * n];
    let v_metal = execute_metal_simdgroup_qmm_on_device(
        Arc::clone(&dev_dyn),
        &a,
        &w_q,
        &scales,
        &biases,
        (m, n, k, gs),
        &mut metal_out,
    )?;
    assert_eq!(v_metal, QmmBackendVariant::MetalSimdgroupMatrix);
    assert_eq!(
        metal_dev.take_dispatched()?,
        vec![crate::coop_matrix_qmm::ID_QMM]
    );
    for (&got, &exp) in metal_out.iter().zip(cpu_ref.iter()) {
        assert!((got - exp).abs() <= METAL_PARITY_TOL);
    }

    let mut reg = crate::registry::KernelRegistry::new_for_device(Arc::clone(&dev_dyn))?;
    let a_g = crate::tensor::GpuTensor::from_f32(
        Arc::clone(&dev_dyn),
        flm_common::Shape::from([m, k]),
        &a,
    )?;
    let w_g = crate::tensor::GpuTensor::from_u32(
        Arc::clone(&dev_dyn),
        flm_common::Shape::from([n, w_row]),
        &w_q,
    )?;
    let s_g = crate::tensor::GpuTensor::from_f32(
        Arc::clone(&dev_dyn),
        flm_common::Shape::from([n, g_row]),
        &scales,
    )?;
    let b_g = crate::tensor::GpuTensor::from_f32(
        Arc::clone(&dev_dyn),
        flm_common::Shape::from([n, g_row]),
        &biases,
    )?;
    let pb_g = crate::tensor::GpuTensor::from_f32(
        Arc::clone(&dev_dyn),
        flm_common::Shape::from([n]),
        &proj_bias,
    )?;
    let out_g =
        crate::tensor::GpuTensor::alloc_f32(Arc::clone(&dev_dyn), flm_common::Shape::from([m, n]))?;

    let v_bias = dispatch_metal_simdgroup_or_fallback(
        &reg,
        &GemmTensors {
            a: &a_g,
            w_q: &w_g,
            scales: &s_g,
            biases: &b_g,
            out_c: &out_g,
            proj_bias: Some(&pb_g),
        },
        m,
        n,
        k,
    )?;
    assert_eq!(v_bias, QmmBackendVariant::HandTiledWgsl);
    assert_eq!(
        metal_dev.take_dispatched()?,
        vec![crate::kernels::gemm::ID_GEMM_BIAS]
    );

    reg.disable_kernel("qmm_4bit");
    let v_dis = dispatch_metal_simdgroup_or_fallback(
        &reg,
        &GemmTensors {
            a: &a_g,
            w_q: &w_g,
            scales: &s_g,
            biases: &b_g,
            out_c: &out_g,
            proj_bias: None,
        },
        m,
        n,
        k,
    )?;
    assert_eq!(v_dis, QmmBackendVariant::HandTiledWgsl);
    assert_eq!(
        metal_dev.take_dispatched()?,
        vec![crate::kernels::gemm::ID_GEMM]
    );

    let fb_dev = Arc::new(TestMetalDevice::new(false));
    let fb_dyn: Arc<dyn ComputeDevice> = Arc::<TestMetalDevice>::clone(&fb_dev);
    let mut fb_out = vec![0.0f32; m * n];
    let v_fb = execute_metal_simdgroup_qmm_on_device(
        fb_dyn,
        &a,
        &w_q,
        &scales,
        &biases,
        (m, n, k, gs),
        &mut fb_out,
    )?;
    assert_eq!(v_fb, QmmBackendVariant::HandTiledWgsl);
    assert_eq!(
        fb_dev.take_dispatched()?,
        vec![crate::kernels::gemm::ID_GEMM]
    );
    Ok(())
}

#[test]
fn test_record_metal_simdgroup_device_cache_reuses_kernel_without_recompile() -> Result<()> {
    const REPEAT_RECORDS: usize = 4;
    let (m, n, k, w_row, g_row) = (16usize, 16usize, 64usize, 8usize, 1usize);
    let md1 = Arc::new(TestMetalDevice::new(true));
    let dev1: Arc<dyn ComputeDevice> = Arc::<TestMetalDevice>::clone(&md1);
    let k_first = get_or_compile_metal_simdgroup_kernel(&dev1)?;
    let k_second = get_or_compile_metal_simdgroup_kernel(&dev1)?;
    assert!(Arc::ptr_eq(&k_first, &k_second));
    assert_eq!(md1.msl_compile_count(), 1);

    let reg = crate::registry::KernelRegistry::new_for_device(Arc::clone(&dev1))?;
    let a_g = crate::tensor::GpuTensor::from_f32(
        Arc::clone(&dev1),
        flm_common::Shape::from([m, k]),
        &vec![0.1f32; m * k],
    )?;
    let w_g = crate::tensor::GpuTensor::from_u32(
        Arc::clone(&dev1),
        flm_common::Shape::from([n, w_row]),
        &vec![0x3210_7654u32; n * w_row],
    )?;
    let s_g = crate::tensor::GpuTensor::from_f32(
        Arc::clone(&dev1),
        flm_common::Shape::from([n, g_row]),
        &vec![0.02f32; n * g_row],
    )?;
    let b_g = crate::tensor::GpuTensor::from_f32(
        Arc::clone(&dev1),
        flm_common::Shape::from([n, g_row]),
        &vec![-0.05f32; n * g_row],
    )?;
    let out_g =
        crate::tensor::GpuTensor::alloc_f32(Arc::clone(&dev1), flm_common::Shape::from([m, n]))?;
    let tensors = GemmTensors {
        a: &a_g,
        w_q: &w_g,
        scales: &s_g,
        biases: &b_g,
        out_c: &out_g,
        proj_bias: None,
    };
    let mut stream = gpu_compute::CommandStream::recording(Arc::clone(&dev1))
        .map_err(|e| crate::kernels::device_error(&e))?;
    for _ in 0..REPEAT_RECORDS {
        let v = record_metal_simdgroup_or_fallback(&mut stream, &reg, &tensors, m, n, k)?;
        assert_eq!(v, QmmBackendVariant::MetalSimdgroupMatrix);
    }
    stream
        .submit_and_wait()
        .map_err(|e| crate::kernels::device_error(&e))?;
    assert_eq!(md1.msl_compile_count(), 1);
    assert_eq!(
        md1.take_dispatched()?,
        vec![crate::coop_matrix_qmm::ID_QMM; REPEAT_RECORDS]
    );

    let weak_k = Arc::downgrade(&k_first);
    drop((stream, out_g, b_g, s_g, w_g, a_g, reg));
    drop((k_first, k_second, dev1, md1));

    let md2 = Arc::new(TestMetalDevice::new(true));
    let dev2: Arc<dyn ComputeDevice> = Arc::<TestMetalDevice>::clone(&md2);
    let k_fresh = get_or_compile_metal_simdgroup_kernel(&dev2)?;
    assert_eq!(weak_k.strong_count(), 0);
    assert_eq!(md2.msl_compile_count(), 1);
    assert!(Arc::ptr_eq(
        &k_fresh,
        &get_or_compile_metal_simdgroup_kernel(&dev2)?
    ));
    assert_eq!(md2.msl_compile_count(), 1);
    Ok(())
}

#[test]
fn test_metal_simdgroup_packed_sb_accum_and_apple_a18_g17_fp32_overflow_safety() -> Result<()> {
    let tmpl = metal_simdgroup_qmm_packed_template();
    let expanded = tmpl
        .expand_for(wgsl_tmpl::TargetDialect::Msl)
        .map_err(|e| Error::Compute(e.to_string()))?
        .into_string();
    validate_metal_simdgroup_packed_msl_source(
        &expanded,
        METAL_GEMM_ENTRY_POINT,
        [METAL_SIMDGROUP_SIZE, 1, 1],
    )
    .map_err(Error::Compute)?;
    assert!(
        !expanded.contains("[[buffer(5)]]"),
        "PACKED_SB Metal kernel must use only 5 buffers (<= 8 descriptor limit)"
    );
    assert!(
        expanded.contains("simdgroup_matrix<float,"),
        "Apple A18 g17 NAX safety: accumulator must remain FP32"
    );

    // Regression: dot products exceeding f16::MAX (65504.0) must not overflow under FP32 accumulation.
    let (m, n, k, gs) = (8usize, 8usize, 64usize, 64usize);
    let a = vec![200.0f32; m * k];
    let w_q = vec![0xFFFF_FFFFu32; n * k.div_euclid(NIBBLES_PER_U32)];
    let scales = vec![1.0f32; n * k.div_euclid(gs)];
    let biases = vec![0.0f32; n * k.div_euclid(gs)];
    let mut out = vec![0.0f32; m * n];
    execute_simdgroup_tiled_qmm_4bit(&a, &w_q, &scales, &biases, (m, n, k, gs), &mut out)?;
    let expected = 64.0f32 * 200.0f32 * 15.0f32; // 192,000.0 > 65,504.0 (f16::MAX)
    assert!(expected > 65_504.0f32);
    for &val in &out {
        assert!(
            val.is_finite(),
            "FP32 simdgroup accumulation overflowed: {val}"
        );
        assert!(
            (val - expected).abs() < 1e-2,
            "unexpected magnitude: got {val}, expected {expected}"
        );
    }
    Ok(())
}

fn pack_metal_bf16x2_pair(scale: f32, bias: f32) -> (u32, f32, f32) {
    let sc_hi = scale.to_bits() & 0xFFFF_0000;
    let bi_hi = bias.to_bits() & 0xFFFF_0000;
    (
        bi_hi | (sc_hi >> 16),
        f32::from_bits(sc_hi),
        f32::from_bits(bi_hi),
    )
}

fn metal_buf_from_slice<T: bytemuck::Pod + gpu_compute::ShaderType + Send + Sync + 'static>(
    dev: &dyn ComputeDevice,
    data: &[T],
) -> Result<gpu_compute::TypedBuffer<T>> {
    gpu_compute::TypedBuffer::<T>::storage_with(dev, data.len(), |dst| dst.copy_from_slice(data))
        .map_err(|e| crate::kernels::device_error(&e))
}

struct MetalRuntimeInputs<'a> {
    act: &'a [f32],
    w_q: &'a [u32],
    packed_sb: &'a [u32],
    scales: &'a [f32],
    biases: &'a [f32],
    c_init: &'a [f32],
    cpu_gemm: &'a [f32],
    cpu_accum: &'a [f32],
}

fn verify_metal_bindings_runtime_on_device(
    dev: &Arc<dyn ComputeDevice>,
    (m, n, k, gs): (usize, usize, usize, usize),
    inp: &MetalRuntimeInputs<'_>,
) -> Result<()> {
    let map_dev = |e: DeviceError| crate::kernels::device_error(&e);
    let a_buf = metal_buf_from_slice(dev.as_ref(), inp.act)?;
    let w_buf = metal_buf_from_slice(dev.as_ref(), inp.w_q)?;
    let psb_buf = metal_buf_from_slice(dev.as_ref(), inp.packed_sb)?;
    let sc_buf = metal_buf_from_slice(dev.as_ref(), inp.scales)?;
    let bi_buf = metal_buf_from_slice(dev.as_ref(), inp.biases)?;
    let out_buf = gpu_compute::TypedBuffer::<f32>::storage(dev.as_ref(), m * n).map_err(map_dev)?;
    let mut got = vec![0.0f32; m * n];

    // 1. PackedBf16x2, accumulate = false
    let mut stream = gpu_compute::CommandStream::recording(Arc::clone(dev)).map_err(map_dev)?;
    record_metal_simdgroup_packed_bindings(
        &mut stream,
        dev,
        [&a_buf, &w_buf, &psb_buf, &out_buf],
        (m, n, k, gs),
        false,
    )?;
    stream.submit_and_wait().map_err(map_dev)?;
    out_buf.read_into(&mut got).map_err(map_dev)?;
    for (&x, &y) in got.iter().zip(inp.cpu_gemm.iter()) {
        assert!(
            (x - y).abs() <= METAL_PARITY_TOL,
            "metal packed accum=false: got={x} exp={y}"
        );
    }

    // 2. PackedBf16x2, accumulate = true
    out_buf.write(inp.c_init).map_err(map_dev)?;
    let mut stream = gpu_compute::CommandStream::recording(Arc::clone(dev)).map_err(map_dev)?;
    record_metal_simdgroup_packed_bindings(
        &mut stream,
        dev,
        [&a_buf, &w_buf, &psb_buf, &out_buf],
        (m, n, k, gs),
        true,
    )?;
    stream.submit_and_wait().map_err(map_dev)?;
    out_buf.read_into(&mut got).map_err(map_dev)?;
    for (&x, &y) in got.iter().zip(inp.cpu_accum.iter()) {
        assert!(
            (x - y).abs() <= METAL_PARITY_TOL,
            "metal packed accum=true: got={x} exp={y}"
        );
    }

    // 3. SeparateF32, accumulate = false
    out_buf.write(inp.c_init).map_err(map_dev)?;
    let mut stream = gpu_compute::CommandStream::recording(Arc::clone(dev)).map_err(map_dev)?;
    record_metal_simdgroup_separate_bindings(
        &mut stream,
        dev,
        [&a_buf, &w_buf, &sc_buf, &bi_buf, &out_buf],
        (m, n, k, gs),
        false,
    )?;
    stream.submit_and_wait().map_err(map_dev)?;
    out_buf.read_into(&mut got).map_err(map_dev)?;
    for (&x, &y) in got.iter().zip(inp.cpu_gemm.iter()) {
        assert!(
            (x - y).abs() <= METAL_PARITY_TOL,
            "metal separate accum=false: got={x} exp={y}"
        );
    }

    // 4. SeparateF32, accumulate = true
    out_buf.write(inp.c_init).map_err(map_dev)?;
    let mut stream = gpu_compute::CommandStream::recording(Arc::clone(dev)).map_err(map_dev)?;
    record_metal_simdgroup_separate_bindings(
        &mut stream,
        dev,
        [&a_buf, &w_buf, &sc_buf, &bi_buf, &out_buf],
        (m, n, k, gs),
        true,
    )?;
    stream.submit_and_wait().map_err(map_dev)?;
    out_buf.read_into(&mut got).map_err(map_dev)?;
    for (&x, &y) in got.iter().zip(inp.cpu_accum.iter()) {
        assert!(
            (x - y).abs() <= METAL_PARITY_TOL,
            "metal separate accum=true: got={x} exp={y}"
        );
    }
    Ok(())
}

#[test]
fn test_record_metal_simdgroup_packed_and_separate_bindings_runtime_and_accumulate() -> Result<()> {
    const EXP_METAL_N: u32 = 24;
    let mut rng = RomuDuoJrRand::with_seed(METAL_TEST_SEED ^ 0x188D);
    let (m, n, k, gs) = (18usize, 24usize, 64usize, 64usize);
    let (w_row, g_row) = (k.div_euclid(NIBBLES_PER_U32), k.div_euclid(gs));
    let gf = |rng: &mut RomuDuoJrRand, len: usize, lo: f32, st: f32, mv: u64| -> Vec<f32> {
        (0..len)
            .map(|i| {
                let [b0, b1, ..] = ((rng.next() ^ (i as u64)) % mv).to_le_bytes();
                lo + f32::from(u16::from_le_bytes([b0, b1])) * st
            })
            .collect()
    };
    let act = gf(&mut rng, m * k, -0.5, 0.001, 1000);
    let w_q: Vec<u32> = (0..n * w_row)
        .map(|i| {
            let [r0, r1, r2, r3, ..] = (rng.next() ^ (i as u64)).to_le_bytes();
            u32::from_le_bytes([r0, r1, r2, r3])
        })
        .collect();
    let raw_sc = gf(&mut rng, n * g_row, 0.02, 0.0002, 300);
    let raw_bi = gf(&mut rng, n * g_row, -0.1, 0.001, 200);
    let mut packed_sb = Vec::with_capacity(n * g_row);
    let mut scales = Vec::with_capacity(n * g_row);
    let mut biases = Vec::with_capacity(n * g_row);
    for (&s, &b) in raw_sc.iter().zip(raw_bi.iter()) {
        let (p, sr, br) = pack_metal_bf16x2_pair(s, b);
        packed_sb.push(p);
        scales.push(sr);
        biases.push(br);
    }
    let c_init = gf(&mut rng, m * n, 1.5, 0.002, 400);

    let mut cpu_gemm = vec![0.0f32; m * n];
    gemm_cpu(&mut GemmCpuInputs {
        a: &act,
        w_q: &w_q,
        scales: &scales,
        biases: &biases,
        proj_bias: None,
        m,
        n,
        k,
        out_c: &mut cpu_gemm,
    })?;
    let cpu_accum: Vec<f32> = c_init
        .iter()
        .zip(cpu_gemm.iter())
        .map(|(&c, &g)| c + g)
        .collect();

    let runtime_inp = MetalRuntimeInputs {
        act: &act,
        w_q: &w_q,
        packed_sb: &packed_sb,
        scales: &scales,
        biases: &biases,
        c_init: &c_init,
        cpu_gemm: &cpu_gemm,
        cpu_accum: &cpu_accum,
    };
    let md = Arc::new(TestMetalDevice::new(true));
    let dev: Arc<dyn ComputeDevice> = Arc::<TestMetalDevice>::clone(&md);
    verify_metal_bindings_runtime_on_device(&dev, (m, n, k, gs), &runtime_inp)?;
    let log = md.take_dispatch_log()?;
    let [d0, d1, d2, d3] = log.as_slice() else {
        return Err(Error::Compute(format!(
            "expected 4 Metal simdgroup dispatches, got {}",
            log.len()
        )));
    };
    let exp_grid = Dispatch::xy(3, 3);
    assert_eq!(d0.id, crate::coop_matrix_qmm::ID_QMM_PACKED);
    assert_eq!(d0.binding_count, 4);
    assert_eq!(d0.push_words, vec![18, EXP_METAL_N, 64, 64]);
    assert_eq!(d0.grid, exp_grid);
    assert_eq!(d1.id, crate::coop_matrix_qmm::ID_QMM_PACKED);
    assert_eq!(d1.binding_count, 4);
    assert_eq!(
        d1.push_words,
        vec![18, EXP_METAL_N | METAL_SIMDGROUP_ACCUM_FLAG_BIT, 64, 64]
    );
    assert_eq!(d2.id, crate::coop_matrix_qmm::ID_QMM);
    assert_eq!(d2.binding_count, 5);
    assert_eq!(d2.push_words, vec![18, EXP_METAL_N, 64, 64]);
    assert_eq!(d3.id, crate::coop_matrix_qmm::ID_QMM);
    assert_eq!(d3.binding_count, 5);
    assert_eq!(
        d3.push_words,
        vec![18, EXP_METAL_N | METAL_SIMDGROUP_ACCUM_FLAG_BIT, 64, 64]
    );
    assert_eq!(md.msl_compile_count(), 2);

    // BindingSlice sub-slice + accumulate = true + cache reuse (0 new compiles).
    let map_dev = |e: DeviceError| crate::kernels::device_error(&e);
    let mut padded_out = vec![-7.0f32; m * n * 2];
    if let Some(tail) = padded_out.get_mut(m * n..) {
        tail.copy_from_slice(&c_init);
    }
    let a_b = metal_buf_from_slice(dev.as_ref(), &act)?;
    let w_b = metal_buf_from_slice(dev.as_ref(), &w_q)?;
    let p_b = metal_buf_from_slice(dev.as_ref(), &packed_sb)?;
    let o_b = metal_buf_from_slice(dev.as_ref(), &padded_out)?;
    let o_slice = gpu_compute::BindingSlice::elements(&o_b, m * n, m * n).map_err(map_dev)?;
    let mut stream = gpu_compute::CommandStream::recording(Arc::clone(&dev)).map_err(map_dev)?;
    record_metal_simdgroup_packed_bindings(
        &mut stream,
        &dev,
        [&a_b, &w_b, &p_b, &o_slice],
        (m, n, k, gs),
        true,
    )?;
    stream.submit_and_wait().map_err(map_dev)?;
    let mut read_padded = vec![0.0f32; m * n * 2];
    o_b.read_into(&mut read_padded).map_err(map_dev)?;
    let (head, tail) = read_padded.split_at(m * n);
    for &untouched in head {
        assert!((untouched - (-7.0f32)).abs() <= f32::EPSILON);
    }
    for (&x, &y) in tail.iter().zip(cpu_accum.iter()) {
        assert!((x - y).abs() <= METAL_PARITY_TOL);
    }
    assert_eq!(md.msl_compile_count(), 2);

    // Non-Metal devices & misaligned k must return typed InvalidShape errors.
    let no_metal_devs: [Arc<dyn ComputeDevice>; 2] = [
        Arc::new(TestMetalDevice::new(false)),
        Arc::new(crate::CpuDevice::new()),
    ];
    for no_metal in no_metal_devs {
        assert!(!can_record_metal_simdgroup_packed(
            no_metal.as_ref(),
            (m, n, k, gs)
        ));
        let na = metal_buf_from_slice(no_metal.as_ref(), &act)?;
        let nw = metal_buf_from_slice(no_metal.as_ref(), &w_q)?;
        let np = metal_buf_from_slice(no_metal.as_ref(), &packed_sb)?;
        let ns = metal_buf_from_slice(no_metal.as_ref(), &scales)?;
        let nb = metal_buf_from_slice(no_metal.as_ref(), &biases)?;
        let no =
            gpu_compute::TypedBuffer::<f32>::storage(no_metal.as_ref(), m * n).map_err(map_dev)?;
        let mut nm_stream =
            gpu_compute::CommandStream::recording(Arc::clone(&no_metal)).map_err(map_dev)?;
        assert!(matches!(
            record_metal_simdgroup_packed_bindings(
                &mut nm_stream,
                &no_metal,
                [&na, &nw, &np, &no],
                (m, n, k, gs),
                true,
            ),
            Err(Error::InvalidShape(_))
        ));
        assert!(matches!(
            record_metal_simdgroup_separate_bindings(
                &mut nm_stream,
                &no_metal,
                [&na, &nw, &ns, &nb, &no],
                (m, n, k, gs),
                true,
            ),
            Err(Error::InvalidShape(_))
        ));
    }

    // Live hardware device probe across discovered backends (live Metal dispatch on macOS,
    // explicit capability rejection on non-Metal GPUs).
    #[cfg(not(target_arch = "wasm32"))]
    for td in flm_testkit::gpu::devices_under_test() {
        let hw_dev = td.device;
        if MetalSimdgroupGemmProvider::is_hardware_supported(hw_dev.as_ref()) {
            verify_metal_bindings_runtime_on_device(&hw_dev, (m, n, k, gs), &runtime_inp)?;
        } else {
            assert!(!can_record_metal_simdgroup_packed(
                hw_dev.as_ref(),
                (m, n, k, gs)
            ));
        }
    }
    Ok(())
}
