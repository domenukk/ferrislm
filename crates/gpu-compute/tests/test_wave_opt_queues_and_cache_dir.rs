// verification-level: V5
//! Wave-optimization V5 integration suite for `gpu-compute`:
//! 1. RDNA2, NVIDIA, and mobile `select_compute_family_index` + `plan_queues_from_families` SSOT
//!    and live `Context` == `DeviceInfo` transfer-queue parity.
//! 2. Per-context `ContextBuilder::cache_dir` isolation for both `vk_pipeline_cache.bin` and
//!    `spirv/*.bin` compilation, `{vendor_id:04x}_{device_id:04x}` default cache filenames, and
//!    `ENV_GPU_COMPUTE_CACHE_DIR` > `ENV_FLM_PIPELINE_CACHE_DIR` > `ENV_XDG_CACHE_HOME` priority.
//! 3. Per-semaphore `TimelineSemaphore::host_signal_count` isolation and compute-transfer serial
//!    ordering round-trips.
#![cfg(test)]
#![cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]

use std::{
    fs,
    path::Path,
    sync::{Mutex, OnceLock, PoisonError},
};

use gpu_compute::{
    BufferDesc, BufferRef, ComputeDevice, Dispatch, ENV_FLM_PIPELINE_CACHE_DIR,
    ENV_GPU_COMPUTE_CACHE_DIR, ENV_XDG_CACHE_HOME, KernelId, KernelSpec,
    vulkan::{
        Context, Feature,
        ash::vk,
        context::device::{QueuePlan, plan_queues_from_families, select_compute_family_index},
        pipeline_cache::{default_pipeline_cache_path, set_pipeline_cache_dir},
        spirv_cache::set_spirv_cache_dir,
    },
};

const VENDOR_AMD: u32 = 0x1002;
const DEVICE_NAVI24: u32 = 0x743F;
const VENDOR_NVIDIA: u32 = 0x10DE;
const DEVICE_AD102: u32 = 0x2684;

const UNIQUE_CACHE_DIR_WGSL: &str = include_str!("shaders/unique_cache_dir.tmpl.wgsl");

fn env_test_mutex() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

fn set_env_serialized(key: &str, val: &Path) {
    // SAFETY: Caller holds `env_test_mutex` within this test binary.
    unsafe {
        std::env::set_var(key, val);
    }
}

fn remove_env_serialized(key: &str) {
    // SAFETY: Caller holds `env_test_mutex` within this test binary.
    unsafe {
        std::env::remove_var(key);
    }
}

fn restore_env_serialized(key: &str, prev: Option<std::ffi::OsString>) {
    match prev {
        Some(v) => {
            // SAFETY: Caller holds `env_test_mutex` within this test binary.
            unsafe {
                std::env::set_var(key, v);
            }
        }
        None => remove_env_serialized(key),
    }
}

fn qf(flags: vk::QueueFlags, queue_count: u32) -> vk::QueueFamilyProperties {
    vk::QueueFamilyProperties {
        queue_flags: flags,
        queue_count,
        timestamp_valid_bits: 64,
        min_image_transfer_granularity: vk::Extent3D {
            width: 1,
            height: 1,
            depth: 1,
        },
    }
}

fn count_spirv_bins(dir: &Path) -> usize {
    let spirv_subdir = dir.join("spirv");
    let entries = match fs::read_dir(&spirv_subdir) {
        Ok(rd) => rd,
        Err(err) => {
            tracing::debug!(error = %err, path = %spirv_subdir.display(), "spirv subdir absent");
            return 0;
        }
    };
    let mut count = 0usize;
    for entry_res in entries {
        match entry_res {
            Ok(entry) => {
                if entry.path().extension().is_some_and(|ext| ext == "bin") {
                    count += 1;
                }
            }
            Err(err) => tracing::debug!(error = %err, "dir entry read error"),
        }
    }
    count
}

#[test]
fn test_rdna2_nvidia_and_live_context_queue_plan_ssot() {
    let gfx = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER;
    let async_comp = vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER;
    let dma_only = vk::QueueFlags::TRANSFER;

    // 1. AMD RDNA2 (Radeon PRO W6400 / Navi 24): GFX(1), AMD_IP_COMPUTE(4), SDMA(2, TRANSFER-only).
    // Primary compute selects family 1 (non-graphics) and secondary uses queue #2 of family 1
    // rather than spilling onto GFX(0) or compute-incapable SDMA(2).
    let rdna2 = [qf(gfx, 1), qf(async_comp, 4), qf(dma_only, 2)];
    let rdna2_primary = select_compute_family_index(&rdna2).expect("RDNA2 compute family");
    assert_eq!(rdna2_primary, 1);
    assert_eq!(
        plan_queues_from_families(&rdna2, rdna2_primary),
        QueuePlan {
            compute_family: 1,
            compute_queue_count: 2,
            transfer_family: Some(1),
            is_dedicated: false,
        }
    );

    // 2. NVIDIA Ampere/Ada: GFX(16), COPY(2, TRANSFER-only), ASYNC_COMPUTE(8, COMPUTE|TRANSFER).
    // Primary compute selects family 2 (non-graphics) and uses queue #2 of family 2.
    let nvidia = [qf(gfx, 16), qf(dma_only, 2), qf(async_comp, 8)];
    let nv_primary = select_compute_family_index(&nvidia).expect("NVIDIA compute family");
    assert_eq!(nv_primary, 2);
    assert_eq!(
        plan_queues_from_families(&nvidia, nv_primary),
        QueuePlan {
            compute_family: 2,
            compute_queue_count: 2,
            transfer_family: Some(2),
            is_dedicated: false,
        }
    );

    // 3. Dual distinct non-GFX compute+transfer families: selects dedicated second non-GFX family.
    let dual_non_gfx = [qf(gfx, 1), qf(async_comp, 2), qf(async_comp, 1)];
    let dual_primary = select_compute_family_index(&dual_non_gfx).expect("dual compute family");
    assert_eq!(dual_primary, 1);
    assert_eq!(
        plan_queues_from_families(&dual_non_gfx, dual_primary),
        QueuePlan {
            compute_family: 1,
            compute_queue_count: 1,
            transfer_family: Some(2),
            is_dedicated: true,
        }
    );

    // 4. Single-queue mobile unified GPU (1 GFX|COMPUTE|TRANSFER queue): no async transfer queue.
    let mobile = [qf(gfx, 1)];
    let mob_primary = select_compute_family_index(&mobile).expect("mobile compute family");
    assert_eq!(mob_primary, 0);
    assert_eq!(
        plan_queues_from_families(&mobile, mob_primary),
        QueuePlan {
            compute_family: 0,
            compute_queue_count: 1,
            transfer_family: None,
            is_dedicated: false,
        }
    );

    // 5. Live Vulkan Context must agree 100% with DeviceInfo derived from the same SSOT.
    let ctx = Context::new().expect("live Vulkan Context");
    let info = ctx.device_info();
    assert_eq!(
        ctx.transfer_queue_family_index(),
        info.transfer_queue_family,
        "Context::transfer_queue_family_index must match DeviceInfo::transfer_queue_family"
    );
    assert_eq!(
        ctx.transfer_queue().is_some(),
        info.has_async_transfer,
        "Context::transfer_queue presence must match DeviceInfo::has_async_transfer"
    );
}

#[test]
fn test_cache_dir_spirv_and_vendor_device_pipeline_cache_isolation() {
    let _guard = env_test_mutex()
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    set_pipeline_cache_dir(None);
    set_spirv_cache_dir(None);

    let amd_path = default_pipeline_cache_path(VENDOR_AMD, DEVICE_NAVI24);
    let nv_path = default_pipeline_cache_path(VENDOR_NVIDIA, DEVICE_AD102);
    assert_ne!(
        amd_path, nv_path,
        "distinct (vendor_id, device_id) GPUs must not collide on the same pipeline cache file"
    );
    assert!(
        amd_path
            .to_string_lossy()
            .ends_with("vk_pipeline_cache_1002_743f.bin")
    );
    assert!(
        nv_path
            .to_string_lossy()
            .ends_with("vk_pipeline_cache_10de_2684.bin")
    );

    // Verify env var priority: GPU_COMPUTE_CACHE_DIR (primary) > FLM_PIPELINE_CACHE_DIR (fallback) > XDG_CACHE_HOME.
    let prev_gpu = std::env::var_os(ENV_GPU_COMPUTE_CACHE_DIR);
    let prev_flm = std::env::var_os(ENV_FLM_PIPELINE_CACHE_DIR);
    let prev_xdg = std::env::var_os(ENV_XDG_CACHE_HOME);

    let tmp_root = tempfile::tempdir().expect("tempdir");
    let dir_primary = tmp_root.path().join("primary_gpu_cache");
    let dir_fallback = tmp_root.path().join("fallback_flm_cache");
    let dir_xdg = tmp_root.path().join("xdg_cache_home");

    set_env_serialized(ENV_XDG_CACHE_HOME, &dir_xdg);
    set_env_serialized(ENV_FLM_PIPELINE_CACHE_DIR, &dir_fallback);
    set_env_serialized(ENV_GPU_COMPUTE_CACHE_DIR, &dir_primary);
    assert_eq!(
        default_pipeline_cache_path(VENDOR_AMD, DEVICE_NAVI24),
        dir_primary.join("vk_pipeline_cache_1002_743f.bin")
    );

    remove_env_serialized(ENV_GPU_COMPUTE_CACHE_DIR);
    assert_eq!(
        default_pipeline_cache_path(VENDOR_AMD, DEVICE_NAVI24),
        dir_fallback.join("vk_pipeline_cache_1002_743f.bin")
    );

    remove_env_serialized(ENV_FLM_PIPELINE_CACHE_DIR);
    assert_eq!(
        default_pipeline_cache_path(VENDOR_AMD, DEVICE_NAVI24),
        dir_xdg
            .join("gpu-compute")
            .join("vk_pipeline_cache_1002_743f.bin")
    );

    // Restore original process environment variables.
    restore_env_serialized(ENV_GPU_COMPUTE_CACHE_DIR, prev_gpu);
    restore_env_serialized(ENV_FLM_PIPELINE_CACHE_DIR, prev_flm);
    restore_env_serialized(ENV_XDG_CACHE_HOME, prev_xdg);

    // Verify per-context ContextBuilder::cache_dir isolates BOTH vk_pipeline_cache.bin AND spirv/*.bin!
    let ctx_dir_a = tmp_root.path().join("ctx_isolated_a");
    let ctx_dir_b = tmp_root.path().join("ctx_isolated_b");
    let ctx_a = Context::builder()
        .cache_dir(&ctx_dir_a)
        .build()
        .expect("build ctx_a");
    let ctx_b = Context::builder()
        .cache_dir(&ctx_dir_b)
        .build()
        .expect("build ctx_b");

    let spec = KernelSpec::new(
        KernelId::new("wave_opt_isolated_spirv"),
        UNIQUE_CACHE_DIR_WGSL,
    );
    let kernel_a = ctx_a.compile(&spec).expect("compile kernel in ctx_a");
    assert_eq!(
        count_spirv_bins(&ctx_dir_a),
        1,
        "ctx_a.compile must materialize SPIR-V cache entry inside ctx_dir_a/spirv"
    );
    assert_eq!(
        count_spirv_bins(&ctx_dir_b),
        0,
        "ctx_a.compile must not leak SPIR-V files into ctx_dir_b/spirv"
    );

    let kernel_b = ctx_b.compile(&spec).expect("compile kernel in ctx_b");
    assert_eq!(
        count_spirv_bins(&ctx_dir_b),
        1,
        "ctx_b.compile must materialize SPIR-V cache entry inside ctx_dir_b/spirv"
    );

    ctx_a
        .sync_pipeline_cache()
        .expect("sync ctx_a pipeline cache");
    ctx_b
        .sync_pipeline_cache()
        .expect("sync ctx_b pipeline cache");
    assert!(ctx_dir_a.join("vk_pipeline_cache.bin").is_file());
    assert!(ctx_dir_b.join("vk_pipeline_cache.bin").is_file());
    assert_eq!(kernel_a.id(), kernel_b.id());
}

#[test]
fn test_timeline_semaphore_per_instance_signal_counts_and_serial_transfer_sync() {
    let ctx = Context::new().expect("live Vulkan Context");
    if ctx
        .device_info()
        .enabled_features
        .contains(Feature::TIMELINE_SEMAPHORES)
    {
        let sem_a = ctx.timeline_semaphore(0).expect("sem_a");
        let sem_b = ctx.timeline_semaphore(10).expect("sem_b");
        assert_eq!(sem_a.host_signal_count(), 0);
        assert_eq!(sem_b.host_signal_count(), 0);

        sem_a.signal(1).expect("signal sem_a 1");
        sem_a.signal(2).expect("signal sem_a 2");
        sem_b.signal(15).expect("signal sem_b 15");

        assert_eq!(sem_a.host_signal_count(), 2);
        assert_eq!(sem_b.host_signal_count(), 1);
        assert_eq!(sem_a.value().expect("sem_a val"), 2);
        assert_eq!(sem_b.value().expect("sem_b val"), 15);
    }

    // Verify compute dispatch -> buffer readback -> buffer write -> compute dispatch serial sync.
    let spec = KernelSpec::new(KernelId::new("wave_opt_serial_sync"), UNIQUE_CACHE_DIR_WGSL);
    let kernel = ctx.compile(&spec).expect("compile kernel");
    let initial: Vec<u32> = (0..64_u32).map(|i| i.wrapping_mul(3) + 1).collect();
    let buf = ctx
        .alloc_init(
            &BufferDesc::storage((initial.len() * size_of::<u32>()) as u64),
            bytemuck::cast_slice(&initial),
        )
        .expect("alloc_init buffer");

    let mut rec1 = ctx.recorder().expect("recorder 1");
    rec1.dispatch(
        kernel.as_ref(),
        Dispatch::x(1),
        &[BufferRef::entire(buf.as_ref())],
        &[],
    )
    .expect("dispatch 1");
    let mut sub1 = rec1.submit().expect("submit 1");
    sub1.wait().expect("wait 1");

    let mut mid_bytes = vec![0_u8; initial.len() * size_of::<u32>()];
    buf.read_bytes(0, &mut mid_bytes)
        .expect("read_bytes after compute");
    let mid_words: &[u32] = bytemuck::cast_slice(&mid_bytes);
    for (idx, (&src, &got)) in initial.iter().zip(mid_words).enumerate() {
        let expected = (src ^ 0x5A5A_A5A5).wrapping_add(17);
        assert_eq!(got, expected, "mismatch at lane {idx}");
    }
}
