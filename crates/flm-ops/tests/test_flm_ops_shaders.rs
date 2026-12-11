// verification-level: V2
//! Compile and downlevel execution coverage for `flm-ops` WGSL kernels on the WebGPU (`wgpu`) backend.
//!
//! [`flm_ops::registry::KernelRegistry`] is device-agnostic: it takes a
//! `&dyn ComputeDevice` and compiles every shader/entry-point pair the engine
//! uses. These tests point it at a real [`WgpuDevice`] (both standard and forced
//! downlevel limits) and require that all of them build and execute accurately.
//!
//! Neither test skips on error. If no `wgpu` adapter exists, device creation
//! fails and the test fails with it.
#![cfg(test)]

use core::mem::size_of;
use std::{
    panic::{self, AssertUnwindSafe},
    sync::{Arc, Mutex},
};

use flm_ops::{
    kernels::{
        elementwise::{SwigluParams, swiglu_cpu},
        kda::{KDA_HEAD_DIM, KDA_NUM_HEADS, KdaNormQkParams, kda_norm_qk_cpu},
        norm::{NormParams, rmsnorm_cpu},
        qgemm::{QUANT_GROUP_SIZE, QmvParams, qmv_cpu},
    },
    registry::KernelRegistry,
};
use flm_testkit::tolerance::{TOL_CPU_GPU_F32, assert_rel_l2};
use gpu_compute::{
    buffer::{BufferDesc, BufferRef, DeviceBuffer},
    caps::{DeviceCaps, MemoryUsage},
    device::ComputeDevice,
    dispatch::Dispatch,
    error::DeviceError,
    kernel::{ComputeKernel, KernelId, KernelSpec},
    recorder::{CommandRecorder, Stage},
    wgpu::{WgpuDevice, WgpuDeviceOptions},
};

/// Number of `device.compile` calls `KernelRegistry::new` + `warm_all_lazy_pipelines` is expected
/// to make (`117` eager/lazy base & parameterized variants + `4` non-affine4 quant schemes +
/// `8` `DecodeIndirectKernels` pipelines = `129`).
///
/// Asserted exactly so that a registry which silently stops building kernels
/// cannot produce a vacuously green run. Update it when kernels are added.
const EXPECTED_KERNEL_COMPILES: usize = 129;

/// Panic payload text used when a panic carries a non-string payload.
const UNKNOWN_PANIC_PAYLOAD: &str = "<non-string panic payload>";

/// Workgroup size reported by the stand-in kernel returned after a failure.
const STUB_WORKGROUP_SIZE: [u32; 3] = [1, 1, 1];

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// Outcome of a single `ComputeDevice::compile` call seen by [`CompileProbeDevice`].
#[derive(Debug, Clone)]
struct CompileOutcome {
    /// Kernel identifier requested by the registry.
    id: KernelId,
    /// Entry point requested by the registry.
    entry_point: String,
    /// Verbatim backend error text, or `None` when compilation succeeded.
    error: Option<String>,
}

/// Placeholder kernel handed back after a failed compile.
///
/// It exists solely so the registry can keep building and the probe can observe
/// every kernel in one run; it is never dispatched.
#[derive(Debug)]
struct StubKernel {
    /// Identifier of the kernel that failed to compile.
    id: KernelId,
}

impl ComputeKernel for StubKernel {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn id(&self) -> KernelId {
        self.id
    }

    fn workgroup_size(&self) -> [u32; 3] {
        STUB_WORKGROUP_SIZE
    }

    fn linear(&self, _items: u32) -> Dispatch {
        Dispatch::x(1)
    }

    fn grid(&self, _width: u32, _height: u32) -> Dispatch {
        Dispatch::xy(1, 1)
    }
}

/// A [`ComputeDevice`] that forwards to a real device while recording compile results.
#[derive(Debug)]
struct CompileProbeDevice {
    /// The real backend under test.
    inner: Arc<WgpuDevice>,
    /// Compile outcomes in registry build order.
    outcomes: Mutex<Vec<CompileOutcome>>,
}

impl CompileProbeDevice {
    /// Wraps `inner`, recording every compile request made against it.
    const fn new(inner: Arc<WgpuDevice>) -> Self {
        Self {
            inner,
            outcomes: Mutex::new(Vec::new()),
        }
    }

    /// Returns the recorded outcomes in the order the registry requested them.
    fn outcomes(&self) -> Vec<CompileOutcome> {
        match self.outcomes.lock() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    /// Appends one outcome to the record.
    fn record(&self, outcome: CompileOutcome) {
        match self.outcomes.lock() {
            Ok(mut guard) => guard.push(outcome),
            Err(poisoned) => poisoned.into_inner().push(outcome),
        }
    }
}

/// Extracts human-readable text from a caught panic payload.
fn panic_text(payload: &(dyn core::any::Any + Send)) -> String {
    payload.downcast_ref::<String>().map_or_else(
        || {
            payload
                .downcast_ref::<&str>()
                .map_or_else(|| UNKNOWN_PANIC_PAYLOAD.to_owned(), |s| (*s).to_owned())
        },
        Clone::clone,
    )
}

impl ComputeDevice for CompileProbeDevice {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn name(&self) -> &str {
        self.inner.name()
    }

    fn caps(&self) -> &DeviceCaps {
        self.inner.caps()
    }

    fn is_lost(&self) -> bool {
        false
    }

    fn memory_usage(&self) -> Option<MemoryUsage> {
        None
    }

    fn alloc(&self, desc: &BufferDesc) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        self.inner.alloc(desc)
    }

    fn compile(&self, spec: &KernelSpec<'_>) -> Result<Arc<dyn ComputeKernel>, DeviceError> {
        // `wgpu` reports pipeline validation failures through its uncaptured
        // error handler, which panics by default, so a plain `Result` match is
        // not enough to survey every kernel in one run.
        let caught = panic::catch_unwind(AssertUnwindSafe(|| self.inner.compile(spec)));
        let error = match caught {
            Ok(Ok(kernel)) => {
                self.record(CompileOutcome {
                    id: spec.id,
                    entry_point: spec.entry_point.to_owned(),
                    error: None,
                });
                return Ok(kernel);
            }
            Ok(Err(err)) => err.to_string(),
            Err(payload) => panic_text(payload.as_ref()),
        };
        self.record(CompileOutcome {
            id: spec.id,
            entry_point: spec.entry_point.to_owned(),
            error: Some(error),
        });
        Ok(Arc::new(StubKernel { id: spec.id }))
    }

    fn recorder(&self) -> Result<Box<dyn CommandRecorder>, DeviceError> {
        self.inner.recorder()
    }

    fn enqueue_read(
        &self,
        buffer: &dyn DeviceBuffer,
        offset: usize,
        len: usize,
    ) -> Result<gpu_compute::ReadbackTicket, DeviceError> {
        self.inner.enqueue_read(buffer, offset, len)
    }

    fn poll_read(
        &self,
        ticket: gpu_compute::ReadbackTicket,
    ) -> Result<Option<Vec<u8>>, DeviceError> {
        self.inner.poll_read(ticket)
    }
}

fn create_downlevel_device() -> Result<Arc<WgpuDevice>, DeviceError> {
    #[cfg(target_os = "windows")]
    let _vk_preinit = gpu_compute::vulkan::Context::new();

    let dev = WgpuDevice::new_with_options(WgpuDeviceOptions {
        force_downlevel_limits: true,
        force_disable_subgroups: true,
        ..Default::default()
    })?;
    Ok(Arc::new(dev))
}

fn create_buf<T: bytemuck::Pod>(
    dev: &dyn ComputeDevice,
    data: &[T],
) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
    let bytes = bytemuck::cast_slice(data);
    let size_bytes = u64::try_from(bytes.len()).map_err(|e| DeviceError::Backend {
        message: e.to_string(),
    })?;
    let desc = BufferDesc::storage(size_bytes);
    let buf = dev.alloc(&desc)?;
    buf.write_bytes(0, bytes)?;
    Ok(buf)
}

fn read_buf<T: bytemuck::Pod + Default + Clone>(
    buf: &dyn DeviceBuffer,
    count: usize,
) -> Result<Vec<T>, DeviceError> {
    let mut out = vec![T::default(); count];
    let bytes = bytemuck::cast_slice_mut(&mut out);
    buf.read_bytes(0, bytes)?;
    Ok(out)
}

fn record_and_wait<P: bytemuck::Pod>(
    dev: &dyn ComputeDevice,
    kernel: &dyn ComputeKernel,
    grid: Dispatch,
    buffers: &[&dyn DeviceBuffer],
    params: &P,
) -> Result<(), DeviceError> {
    let mut recorder = dev.recorder()?;
    let refs: Vec<BufferRef<'_>> = buffers.iter().map(|b| BufferRef::entire(*b)).collect();
    recorder.dispatch(kernel, grid, &refs, bytemuck::bytes_of(params))?;
    recorder.barrier(Stage::Compute, Stage::Host)?;
    let mut submission = recorder.submit()?;
    submission.wait()
}

#[test]
fn registry_builds_on_wgpu_device() {
    let _serial = flm_testkit::gpu::serial_guard();
    let device: Arc<dyn ComputeDevice> =
        Arc::new(WgpuDevice::new().expect("wgpu compute device initialization"));
    let registry = KernelRegistry::new(device).expect("flm-ops KernelRegistry builds on wgpu");
    assert_eq!(registry.argmax.id(), flm_ops::registry::ID_ARGMAX);
}

#[test]
fn every_kernel_compiles_on_wgpu_device() {
    let _serial = flm_testkit::gpu::serial_guard();
    let backend = Arc::new(WgpuDevice::new().expect("wgpu compute device initialization"));
    let probe = Arc::new(CompileProbeDevice::new(backend));
    let probe_handle: Arc<CompileProbeDevice> = Arc::clone(&probe);
    let device: Arc<dyn ComputeDevice> = probe_handle;

    // Quieten the default hook: every panic raised during the sweep is caught
    // and reported through `CompileOutcome::error` instead.
    let previous_hook = panic::take_hook();
    panic::set_hook(Box::new(|_panic_info| {}));
    let build = panic::catch_unwind(AssertUnwindSafe(
        || -> Result<KernelRegistry, flm_ops::Error> {
            let reg = KernelRegistry::new(device)?;
            let _warmed = reg.warm_all_lazy_pipelines()?;
            Ok(reg)
        },
    ));
    panic::set_hook(previous_hook);

    let outcomes = probe.outcomes();
    for outcome in &outcomes {
        match outcome.error.as_ref() {
            Some(err) => println!(
                "FAIL {id} (entry `{entry}`)\n{err}",
                id = outcome.id,
                entry = outcome.entry_point
            ),
            None => println!(
                "PASS {id} (entry `{entry}`)",
                id = outcome.id,
                entry = outcome.entry_point
            ),
        }
    }

    let failures: Vec<&CompileOutcome> = outcomes
        .iter()
        .filter(|outcome| outcome.error.is_some())
        .collect();
    assert!(
        failures.is_empty(),
        "{count} of {total} flm-ops kernels failed to compile on wgpu: {failures:#?}",
        count = failures.len(),
        total = outcomes.len()
    );

    match build {
        Ok(Ok(_registry)) => {}
        Ok(Err(err)) => panic!("KernelRegistry::new failed on wgpu: {err}"),
        Err(payload) => panic!(
            "KernelRegistry::new panicked on wgpu: {}",
            panic_text(payload.as_ref())
        ),
    }

    assert_eq!(
        outcomes.len(),
        EXPECTED_KERNEL_COMPILES,
        "registry compiled {} kernels, expected {EXPECTED_KERNEL_COMPILES}",
        outcomes.len()
    );
}

#[test]
fn test_downlevel_registry_compilation() -> TestResult {
    let _serial = flm_testkit::gpu::serial_guard();
    let dev = create_downlevel_device()?;
    let _registry = KernelRegistry::new(dev)?;
    Ok(())
}

#[test]
fn test_downlevel_rmsnorm_fallback() -> TestResult {
    let _serial = flm_testkit::gpu::serial_guard();
    let dev = create_downlevel_device()?;
    let registry = KernelRegistry::new(dev.clone())?;

    let hidden_dim = 128u16;
    let eps = 1e-5f32;
    let x: Vec<f32> = (0..hidden_dim).map(|i| f32::from(i) * 0.05 - 1.0).collect();
    let weight: Vec<f32> = (0..hidden_dim).map(|i| 0.5 + f32::from(i) * 0.01).collect();

    let mut expected = vec![0.0f32; usize::from(hidden_dim)];
    rmsnorm_cpu(&x, &weight, eps, &mut expected);

    let x_buf = create_buf(dev.as_ref(), &x)?;
    let w_buf = create_buf(dev.as_ref(), &weight)?;
    let out_desc = BufferDesc::storage(u64::try_from(usize::from(hidden_dim) * size_of::<f32>())?);
    let out_buf = dev.alloc(&out_desc)?;

    let params = NormParams {
        hidden_dim: u32::from(hidden_dim),
        eps,
    };
    let grid = Dispatch::x(1);

    record_and_wait(
        dev.as_ref(),
        registry.rmsnorm.as_ref(),
        grid,
        &[x_buf.as_ref(), w_buf.as_ref(), out_buf.as_ref()],
        &params,
    )?;

    let result = read_buf::<f32>(out_buf.as_ref(), usize::from(hidden_dim))?;
    assert_rel_l2(&result, &expected, TOL_CPU_GPU_F32);
    Ok(())
}

#[test]
fn test_downlevel_qmv_fallback() -> TestResult {
    let _serial = flm_testkit::gpu::serial_guard();
    let dev = create_downlevel_device()?;
    let registry = KernelRegistry::new(dev.clone())?;

    let out_features = 64usize;
    let in_features = 64u16;
    let in_usize = usize::from(in_features);
    let num_groups = in_usize.div_ceil(QUANT_GROUP_SIZE);
    let words_per_row = in_usize.div_ceil(8);
    let total_words = u32::try_from(out_features * words_per_row)?;
    let total_groups = u16::try_from(out_features * num_groups)?;

    let x: Vec<f32> = (0..in_features)
        .map(|i| f32::from(i) * 0.03 - 0.5)
        .collect();
    let w_q: Vec<u32> = (0..total_words).map(|i| 0x1234_5678u32 ^ i).collect();
    let scales: Vec<f32> = (0..total_groups)
        .map(|i| 0.02 + f32::from(i) * 0.001)
        .collect();
    let biases: Vec<f32> = (0..total_groups)
        .map(|i| -0.1 + f32::from(i) * 0.005)
        .collect();

    let mut expected = vec![0.0f32; out_features];
    qmv_cpu(
        &x,
        &w_q,
        &scales,
        &biases,
        out_features,
        in_usize,
        &mut expected,
    )?;

    let x_buf = create_buf(dev.as_ref(), &x)?;
    let w_buf = create_buf(dev.as_ref(), &w_q)?;
    let s_buf = create_buf(dev.as_ref(), &scales)?;
    let b_buf = create_buf(dev.as_ref(), &biases)?;
    let out_desc = BufferDesc::storage(u64::try_from(out_features * size_of::<f32>())?);
    let out_buf = dev.alloc(&out_desc)?;

    let params = QmvParams {
        out_features: u32::try_from(out_features)?,
        in_features: u32::from(in_features),
    };
    let grid = Dispatch::x(u32::try_from(out_features)?);

    record_and_wait(
        dev.as_ref(),
        registry.qmv_4bit.as_ref(),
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

    let result = read_buf::<f32>(out_buf.as_ref(), out_features)?;
    assert_rel_l2(&result, &expected, TOL_CPU_GPU_F32);
    Ok(())
}

#[test]
fn test_downlevel_swiglu_fallback() -> TestResult {
    let _serial = flm_testkit::gpu::serial_guard();
    let dev = create_downlevel_device()?;
    let registry = KernelRegistry::new(dev.clone())?;

    let n = 256u16;
    let gate: Vec<f32> = (0..n).map(|i| f32::from(i) * 0.05 - 1.0).collect();
    let up: Vec<f32> = (0..n).map(|i| 1.0 - f32::from(i) * 0.02).collect();

    let mut expected = vec![0.0f32; usize::from(n)];
    swiglu_cpu(&gate, &up, &mut expected);

    let g_buf = create_buf(dev.as_ref(), &gate)?;
    let u_buf = create_buf(dev.as_ref(), &up)?;
    let out_desc = BufferDesc::storage(u64::try_from(usize::from(n) * size_of::<f32>())?);
    let out_buf = dev.alloc(&out_desc)?;

    let params = SwigluParams {
        num_elements: u32::from(n),
        mode: 0,
    };
    let grid = registry.swiglu.linear(u32::from(n));

    record_and_wait(
        dev.as_ref(),
        registry.swiglu.as_ref(),
        grid,
        &[g_buf.as_ref(), u_buf.as_ref(), out_buf.as_ref()],
        &params,
    )?;

    let result = read_buf::<f32>(out_buf.as_ref(), usize::from(n))?;
    assert_rel_l2(&result, &expected, TOL_CPU_GPU_F32);
    Ok(())
}

#[test]
fn test_downlevel_kda_norm_qk_fallback() -> TestResult {
    let _serial = flm_testkit::gpu::serial_guard();
    let dev = create_downlevel_device()?;
    let registry = KernelRegistry::new(dev.clone())?;

    let num_heads = KDA_NUM_HEADS;
    let head_dim = KDA_HEAD_DIM;
    let total_u16 = u16::try_from(num_heads * head_dim)?;
    let total = usize::from(total_u16);
    let eps = 1e-5f32;
    let head_dim_u16 = u16::try_from(head_dim)?;
    let scale = 1.0f32 / f32::from(head_dim_u16).sqrt();

    let q_in: Vec<f32> = (0..total_u16).map(|i| f32::from(i) * 0.02 - 0.5).collect();
    let k_in: Vec<f32> = (0..total_u16).map(|i| 0.5 - f32::from(i) * 0.01).collect();

    let mut expected_q = q_in.clone();
    let mut expected_k = k_in.clone();
    kda_norm_qk_cpu(
        &mut expected_q,
        &mut expected_k,
        num_heads,
        head_dim,
        scale,
        eps,
    );

    let q_buf = create_buf(dev.as_ref(), &q_in)?;
    let k_buf = create_buf(dev.as_ref(), &k_in)?;

    let params = KdaNormQkParams {
        num_heads: u32::try_from(num_heads)?,
        head_dim: u32::try_from(head_dim)?,
        scale,
        eps,
        use_rms_norm: 0,
    };
    let grid = Dispatch::x(u32::try_from(num_heads)?);

    record_and_wait(
        dev.as_ref(),
        registry.kda_norm_qk.as_ref(),
        grid,
        &[q_buf.as_ref(), k_buf.as_ref()],
        &params,
    )?;

    let result_q = read_buf::<f32>(q_buf.as_ref(), total)?;
    let result_k = read_buf::<f32>(k_buf.as_ref(), total)?;
    assert_rel_l2(&result_q, &expected_q, TOL_CPU_GPU_F32);
    assert_rel_l2(&result_k, &expected_k, TOL_CPU_GPU_F32);
    Ok(())
}
