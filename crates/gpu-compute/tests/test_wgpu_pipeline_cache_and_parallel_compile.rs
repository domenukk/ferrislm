// verification-level: V3
//! Integration and unit tests for `L169.B.3` (`WgpuDevice` persistent `wgpu::PipelineCache`
//! and parallel `ComputeDevice::compile_batch`) and `L169.D.1` (`gpu-compute 0.2.0`
//! `compile_template`, `compile_wgsl_to_spirv_words_cached`, `Context::vk_pipeline_cache`,
//! and `LazyComputeKernel`).

#![cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]

use std::{
    path::PathBuf,
    sync::{Arc, Mutex, OnceLock},
};

use gpu_compute::{
    BufferDesc, BufferRef, CommandRecorder, ComputeDevice, Dispatch, KernelId, KernelSpec,
    LazyComputeKernel, Template,
    device::PipelineTrackingDevice,
    wgpu::{WgpuDevice, WgpuDeviceOptions},
};

const TINY_SHADER_WGSL: &str = include_str!("shaders/spirv_cache_tiny.tmpl.wgsl");
#[cfg(feature = "vulkan")]
const SPIRV_MAGIC_WORD: u32 = 0x0723_0203;
const BUFFER_ELEMENTS: usize = 64;
const BUFFER_SIZE_BYTES: u64 = (BUFFER_ELEMENTS * size_of::<u32>()) as u64;

fn test_device_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

fn unique_temp_dir(tag: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "gpu_compute_l169_{tag}_{}_{nanos}",
        std::process::id()
    ));
    if dir.exists()
        && let Err(err) = std::fs::remove_dir_all(&dir)
    {
        tracing::debug!(?err, "temp dir cleanup before test");
    }
    dir
}

fn cleanup_temp_dir(dir: &PathBuf) {
    if dir.exists()
        && let Err(err) = std::fs::remove_dir_all(dir)
    {
        tracing::debug!(?err, "temp dir cleanup after test");
    }
}

fn execute_u32_kernel(
    device: &dyn ComputeDevice,
    kernel: &Arc<dyn gpu_compute::ComputeKernel>,
    initial: &[u32],
) -> Result<Vec<u32>, gpu_compute::DeviceError> {
    let input_bytes: &[u8] = bytemuck::cast_slice(initial);
    let buf = device.alloc_init(&BufferDesc::storage(BUFFER_SIZE_BYTES), input_bytes)?;

    let mut recorder: Box<dyn CommandRecorder> = device.recorder()?;
    let bindings = [BufferRef::entire(buf.as_ref())];
    recorder.dispatch(kernel.as_ref(), Dispatch::x(1), &bindings, &[])?;
    let mut submission = recorder.submit()?;
    submission.wait()?;

    let mut out_bytes = vec![0u8; input_bytes.len()];
    buf.read_bytes(0, &mut out_bytes)?;
    Ok(bytemuck::cast_slice::<u8, u32>(&out_bytes).to_vec())
}

#[test]
fn test_wgpu_corrupt_pipeline_cache_fallback_and_warm_persistence_roundtrip() {
    let guard = test_device_lock().lock().expect("test device lock");
    let dir = unique_temp_dir("wgpu_cache_roundtrip");
    std::fs::create_dir_all(&dir).expect("create temp cache dir");
    let cache_path = dir.join("wgpu_pipeline_cache_test.bin");

    // 1. Seed a corrupt cache file on disk and verify fallback: true recovers cleanly.
    std::fs::write(&cache_path, b"corrupt_wgpu_pipeline_cache_payload")
        .expect("write corrupt cache file");

    let opts = WgpuDeviceOptions {
        pipeline_cache_path: Some(cache_path.clone()),
        ..WgpuDeviceOptions::default()
    };
    let Ok(dev_cold) = WgpuDevice::new_with_options(opts.clone()) else {
        cleanup_temp_dir(&dir);
        drop(guard);
        return;
    };

    assert_eq!(dev_cold.pipeline_cache_path(), Some(cache_path.as_path()));
    assert!(
        !dev_cold.is_pipeline_cache_warm(),
        "corrupt cache file must not be reported as a warm cache hit"
    );

    if dev_cold.has_hardware_pipeline_cache() {
        let (_fallback_cache, is_warm) = dev_cold
            .create_pipeline_cache_with_fallback(Some(b"corrupt_inline_bytes"))
            .expect("create_pipeline_cache_with_fallback must succeed when supported");
        assert!(
            !is_warm,
            "corrupt inline bytes must fall back to a cold pipeline cache"
        );
    }

    let spec = KernelSpec::new(KernelId::new("l169_cache_roundtrip"), TINY_SHADER_WGSL);
    let kernel_cold = dev_cold.compile(&spec).expect("compile on cold device");
    let input: Vec<u32> = (10..10 + u32::try_from(BUFFER_ELEMENTS).expect("u32 len")).collect();
    let out_cold =
        execute_u32_kernel(&dev_cold, &kernel_cold, &input).expect("execute cold u32 kernel");
    assert_eq!(out_cold.len(), BUFFER_ELEMENTS);

    let saved = dev_cold
        .save_pipeline_cache()
        .expect("save_pipeline_cache must not fail");
    dev_cold
        .sync_pipeline_cache()
        .expect("sync_pipeline_cache must succeed");
    drop(dev_cold);

    // 2. Re-open WgpuDevice against the persisted cache file and verify warm load + bit-identical execution.
    if saved {
        let persisted_bytes = std::fs::read(&cache_path).expect("read persisted wgpu cache");
        assert!(
            persisted_bytes.len() >= 16
                && persisted_bytes.as_slice() != b"corrupt_wgpu_pipeline_cache_payload",
            "corrupt cache file must be atomically replaced by valid wgpu pipeline cache data"
        );

        let dev_warm = WgpuDevice::new_with_options(opts).expect("create warm WgpuDevice");
        assert!(
            dev_warm.is_pipeline_cache_warm(),
            "second WgpuDevice must load the persisted pipeline cache as warm"
        );
        let kernel_warm = dev_warm.compile(&spec).expect("compile on warm device");
        let out_warm =
            execute_u32_kernel(&dev_warm, &kernel_warm, &input).expect("execute warm u32 kernel");
        assert_eq!(out_cold, out_warm);
    }

    cleanup_temp_dir(&dir);
    drop(guard);
}

#[test]
fn test_compile_batch_preserves_order_and_matches_sequential_execution() {
    let guard = test_device_lock().lock().expect("test device lock");
    let dir = unique_temp_dir("wgpu_compile_batch");
    std::fs::create_dir_all(&dir).expect("create temp cache dir");
    let batch_opts = WgpuDeviceOptions {
        pipeline_cache_path: Some(dir.join("batch_cache.bin")),
        ..WgpuDeviceOptions::default()
    };
    let Ok(raw_dev) = WgpuDevice::new_with_options(batch_opts) else {
        cleanup_temp_dir(&dir);
        drop(guard);
        return;
    };
    let dev = PipelineTrackingDevice::new(Arc::new(raw_dev));

    let ids = [
        KernelId::new("batch_k0"),
        KernelId::new("batch_k1"),
        KernelId::new("batch_k2"),
        KernelId::new("batch_k3"),
        KernelId::new("batch_k4"),
        KernelId::new("batch_k5"),
    ];
    let tmpl = Template::new(TINY_SHADER_WGSL);
    let specs: Vec<KernelSpec<'_>> = ids
        .iter()
        .map(|&id| KernelSpec::from_template(id, &tmpl))
        .collect();

    let batch_kernels = dev.compile_batch(&specs).expect("parallel compile_batch");
    assert_eq!(batch_kernels.len(), specs.len());
    for (compiled, spec) in batch_kernels.iter().zip(specs.iter()) {
        assert_eq!(
            compiled.id(),
            spec.id,
            "compile_batch must preserve exact input order"
        );
    }

    let seq_opts = WgpuDeviceOptions {
        pipeline_cache_path: Some(dir.join("seq_cache.bin")),
        ..WgpuDeviceOptions::default()
    };
    let Ok(seq_dev) = WgpuDevice::new_with_options(seq_opts) else {
        cleanup_temp_dir(&dir);
        drop(guard);
        return;
    };
    let seq_kernels: Vec<Arc<dyn gpu_compute::ComputeKernel>> = specs
        .iter()
        .map(|spec| seq_dev.compile(spec).expect("sequential compile"))
        .collect();

    let input: Vec<u32> = (10..10 + u32::try_from(BUFFER_ELEMENTS).expect("u32 len")).collect();
    for (batch_k, seq_k) in batch_kernels.iter().zip(seq_kernels.iter()) {
        let out_batch = execute_u32_kernel(&dev, batch_k, &input).expect("execute batch kernel");
        let out_seq =
            execute_u32_kernel(&seq_dev, seq_k, &input).expect("execute sequential kernel");
        assert_eq!(
            out_batch, out_seq,
            "parallel compile_batch and sequential compile must produce bit-identical results"
        );
    }
    drop(seq_kernels);
    drop(seq_dev);
    drop(batch_kernels);
    drop(dev);
    cleanup_temp_dir(&dir);
    drop(guard);
}

#[test]
fn test_l169_d1_compile_template_lazy_kernel_and_vulkan_hooks() {
    let guard = test_device_lock().lock().expect("test device lock");
    let lazy_tiny = LazyComputeKernel::new(KernelId::new("lazy_tiny_kernel"), TINY_SHADER_WGSL);

    assert!(!lazy_tiny.is_compiled());
    assert!(lazy_tiny.get().is_none());

    let dir = unique_temp_dir("wgpu_d1_hooks");
    std::fs::create_dir_all(&dir).expect("create temp cache dir");
    let d1_opts = WgpuDeviceOptions {
        pipeline_cache_path: Some(dir.join("d1_cache.bin")),
        ..WgpuDeviceOptions::default()
    };
    match WgpuDevice::new_with_options(d1_opts) {
        Ok(dev) => {
            let k_lazy_1 = lazy_tiny
                .get_or_compile(&dev)
                .expect("LazyComputeKernel::get_or_compile first call");
            assert!(lazy_tiny.is_compiled());
            let k_lazy_2 = lazy_tiny
                .get_or_compile(&dev)
                .expect("LazyComputeKernel::get_or_compile second call");
            assert!(
                Arc::ptr_eq(k_lazy_1, k_lazy_2),
                "LazyComputeKernel must memoize the compiled kernel across accesses"
            );

            let input: Vec<u32> = (0..u32::try_from(BUFFER_ELEMENTS).expect("u32 len")).collect();
            let out_lazy = execute_u32_kernel(&dev, k_lazy_1, &input).expect("execute lazy kernel");
            #[cfg(feature = "wgsl")]
            {
                let tmpl = Template::new(TINY_SHADER_WGSL);
                let k_tmpl = dev
                    .compile_template(KernelId::new("tmpl_helper_kernel"), &tmpl)
                    .expect("compile_template must succeed");
                assert_eq!(k_tmpl.id(), KernelId::new("tmpl_helper_kernel"));
                let out_tmpl =
                    execute_u32_kernel(&dev, &k_tmpl, &input).expect("execute template kernel");
                assert_eq!(out_tmpl, out_lazy);
            }
            #[cfg(not(feature = "wgsl"))]
            assert_eq!(out_lazy.len(), BUFFER_ELEMENTS);
            drop(lazy_tiny);
            drop(dev);
        }
        Err(err) => {
            tracing::debug!(?err, "WgpuDevice unavailable in test environment");
        }
    }
    cleanup_temp_dir(&dir);

    #[cfg(feature = "vulkan")]
    {
        let spirv_dir = unique_temp_dir("spirv_words_cached");
        gpu_compute::vulkan::spirv_cache::set_spirv_cache_dir(Some(spirv_dir.clone()));
        gpu_compute::vulkan::spirv_cache::reset_spirv_cache_stats();

        let words_cold =
            gpu_compute::vulkan::compile_wgsl_to_spirv_words_cached(TINY_SHADER_WGSL, "main")
                .expect("first compile_wgsl_to_spirv_words_cached");
        assert_eq!(words_cold.first().copied(), Some(SPIRV_MAGIC_WORD));
        let (hits_after_first, misses_after_first) =
            gpu_compute::vulkan::spirv_cache::spirv_cache_stats();
        assert_eq!(hits_after_first, 0);
        assert_eq!(misses_after_first, 1);

        let words_warm =
            gpu_compute::vulkan::compile_wgsl_to_spirv_words_cached(TINY_SHADER_WGSL, "main")
                .expect("second compile_wgsl_to_spirv_words_cached");
        let (hits_after_second, misses_after_second) =
            gpu_compute::vulkan::spirv_cache::spirv_cache_stats();
        assert_eq!(hits_after_second, 1);
        assert_eq!(misses_after_second, 1);
        assert_eq!(words_cold, words_warm);

        gpu_compute::vulkan::spirv_cache::set_spirv_cache_dir(None);
        cleanup_temp_dir(&spirv_dir);

        match gpu_compute::vulkan::Context::new() {
            Ok(ctx) => {
                let vk_cache = ctx.vk_pipeline_cache();
                assert!(
                    !ash::vk::Handle::is_null(vk_cache),
                    "Context::vk_pipeline_cache() must expose a non-null VkPipelineCache handle"
                );
            }
            Err(err) => {
                tracing::debug!(?err, "Vulkan Context unavailable in test environment");
            }
        }
    }
    drop(guard);
}
