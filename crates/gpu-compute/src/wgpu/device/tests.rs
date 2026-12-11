use super::*;

const POLL_SLEEP_INTERVAL: core::time::Duration = core::time::Duration::from_millis(1);
const ENV_REQUIRE_GPU: &str = "GPU_COMPUTE_REQUIRE_GPU";
const LEGACY_ENV_REQUIRE_GPU: &str = "FLM_REQUIRE_GPU";
const ENV_TRUTHY_ONE: &str = "1";
const ENV_TRUTHY_TRUE: &str = "true";

fn env_is_truthy(name: &str) -> bool {
    match std::env::var(name) {
        Ok(val) => val == ENV_TRUTHY_ONE || val.eq_ignore_ascii_case(ENV_TRUTHY_TRUE),
        Err(err) => {
            tracing::trace!(error = %err, var = name, "env flag not set");
            false
        }
    }
}

fn try_wgpu_device_for_test() -> Option<WgpuDevice> {
    let require_gpu = env_is_truthy(ENV_REQUIRE_GPU) || env_is_truthy(LEGACY_ENV_REQUIRE_GPU);
    match WgpuDevice::new() {
        Ok(dev) => Some(dev),
        Err(err) => {
            assert!(
                !require_gpu,
                "WgpuDevice::new failed while {ENV_REQUIRE_GPU}/{LEGACY_ENV_REQUIRE_GPU}=1: {err}"
            );
            tracing::warn!(
                error = %err,
                "Skipping WgpuDevice test on headless host without WebGPU adapter"
            );
            None
        }
    }
}

#[test]
fn test_wgpu_device_enqueue_read_and_poll_read() {
    if let Some(dev) = try_wgpu_device_for_test() {
        let buf = dev.alloc(&BufferDesc::storage(32)).expect("alloc buffer");
        let expected = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        buf.write_bytes(4, &expected).expect("write_bytes");

        let ticket = dev
            .enqueue_read(buf.as_ref(), 4, expected.len())
            .expect("enqueue_read");

        let start = std::time::Instant::now();
        let mut polled_bytes = None;
        while start.elapsed() < READBACK_WAIT_TIMEOUT {
            if let Some(bytes) = dev.poll_read(ticket).expect("poll_read") {
                polled_bytes = Some(bytes);
                break;
            }
            std::thread::sleep(POLL_SLEEP_INTERVAL);
        }
        assert_eq!(polled_bytes.as_deref(), Some(expected.as_slice()));

        // Gate R: unaligned offset (7) + unaligned length (5) must succeed via 4-byte aligned staging
        // and reuse the pooled MAP_READ staging buffer on subsequent reads.
        let unaligned_ticket = dev
            .enqueue_read(buf.as_ref(), 7, 5)
            .expect("unaligned enqueue_read(offset=7, len=5)");
        let unaligned_bytes = dev
            .wait_read(unaligned_ticket)
            .expect("wait_read unaligned");
        assert_eq!(unaligned_bytes.as_slice(), &expected[3..8]);

        let wgpu_buf = buf
            .as_any()
            .downcast_ref::<WgpuBuffer>()
            .expect("WgpuBuffer");
        let pooled_cap = wgpu_buf
            .read_staging_slot()
            .lock()
            .expect("lock staging slot")
            .as_ref()
            .map(|(_, cap)| *cap);
        assert!(
            pooled_cap.is_some_and(|c| c >= 256),
            "MAP_READ staging buffer must be returned to WgpuBuffer pool for zero-alloc reuse"
        );
    }
}

#[test]
fn test_wgpu_options_cache_dir_sets_pipeline_cache_base() {
    let dir = std::env::temp_dir().join(format!("gpu_compute_wgpu_cd_{}", std::process::id()));
    let opts = WgpuDeviceOptions::default().cache_dir(&dir);
    assert_eq!(opts.cache_dir.as_deref(), Some(dir.as_path()));
    assert!(!opts.trusted_shaders);
    let trusted_opts = opts.with_trusted_shaders(true);
    assert!(trusted_opts.trusted_shaders);
}

#[test]
fn test_wgpu_device_programmatic_trusted_shaders_executes() {
    let opts = WgpuDeviceOptions::default().with_trusted_shaders(true);
    let Ok(dev) = WgpuDevice::new_with_options(opts) else {
        return;
    };
    assert!(dev.trusted_shaders());
    let buf = dev.alloc(&BufferDesc::storage(16)).expect("alloc");
    let data = [42u8; 16];
    buf.write_bytes(0, &data).expect("write");
    let ticket = dev.enqueue_read(buf.as_ref(), 0, 16).expect("enqueue");
    assert_eq!(dev.wait_read(ticket).expect("wait"), data);
}

#[test]
fn test_deeply_nested_wgpu_handles_satisfy_send_sync_without_recursion_cap() {
    fn assert_send_sync<T: Send + Sync>() {}
    fn assert_send<T: Send>() {}
    type NestedSharedHandles = Option<
        Arc<
            Mutex<
                std::collections::HashMap<
                    u64,
                    Vec<
                        Option<(
                            WgpuDevice,
                            WgpuBuffer,
                            WgpuKernel,
                            BindGroupCache,
                            ShadowBufferCache,
                            UniformBufferRing,
                        )>,
                    >,
                >,
            >,
        >,
    >;
    type NestedOwnedHandles = Option<
        Mutex<
            std::collections::HashMap<
                u64,
                Vec<Option<(WgpuCommandRecorder, super::super::WgpuSubmission)>>,
            >,
        >,
    >;
    assert_send_sync::<NestedSharedHandles>();
    assert_send::<NestedOwnedHandles>();
}

#[test]
fn test_reclaim_ephemeral_buffers_preserves_bind_group_cache() {
    let Some(dev) = try_wgpu_device_for_test() else {
        return;
    };
    let buf = dev.alloc(&BufferDesc::storage(64)).expect("alloc storage");
    let layout = dev
        .raw_device()
        .create_bind_group_layout(&::wgpu::BindGroupLayoutDescriptor {
            label: Some("reclaim_ephemeral_test_bgl"),
            entries: &[::wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: ::wgpu::ShaderStages::COMPUTE,
                ty: ::wgpu::BindingType::Buffer {
                    ty: ::wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
    let binding = BufferRef {
        buffer: buf.as_ref(),
        offset_bytes: 0,
        len_bytes: 64,
    };
    let bg = dev
        .bind_group_cache()
        .get_or_create(
            dev.raw_device(),
            KernelId::new("reclaim_ephemeral_test_kernel"),
            &layout,
            &[binding],
        )
        .expect("populate bind_group_cache");
    assert_ne!(format!("{bg:?}"), "");
    assert_eq!(dev.bind_group_cache().len(), 1);

    let mut used_shadows = Vec::new();
    let shadow = dev
        .shadow_cache()
        .get_or_allocate(&dev.device_arc(), &dev.queue_arc(), 64, &mut used_shadows)
        .expect("populate shadow_cache");
    assert!(shadow.size_bytes() >= 64);
    assert_eq!(used_shadows.len(), 1);
    used_shadows.clear();
    assert_eq!(dev.shadow_cache().len(), 1);

    ComputeDevice::reclaim_ephemeral_buffers(&dev);
    assert!(
        dev.shadow_cache().is_empty(),
        "reclaim_ephemeral_buffers must clear shadow_cache"
    );
    assert_eq!(
        dev.bind_group_cache().len(),
        1,
        "reclaim_ephemeral_buffers must preserve warm bind_group_cache entries"
    );

    ComputeDevice::reclaim_transient_caches(&dev);
    assert!(
        dev.bind_group_cache().is_empty(),
        "reclaim_transient_caches must still clear bind_group_cache on teardown/reset"
    );
}
