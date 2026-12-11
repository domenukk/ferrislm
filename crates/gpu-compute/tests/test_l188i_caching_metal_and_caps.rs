// verification-level: V5
//! End-to-end and hermetic tests for `L188.I`:
//! - Precompiled Apple `KernelSource::Metallib` & BLAKE3-verified `MTLBinaryArchive` disk cache
//! - `wgpu` Metal HAL interop abstractions & `MetalIndirectCommandBatch` validation
//! - Batched `UniformBufferRing` single-upload per command stream (`350 -> 1` `queue.write_buffer`)
//!   verified on live GPU (`wgpu` / Vulkan)
//! - Generic `DeviceCaps` (`supports_bfloat16`, `supports_subgroup_size_control`,
//!   `allow_distinct_slice_outputs` vs `supports_aliased_storage_bindings`)
//! - Android `VkPipelineCache` UUID-keyed atomic writes (`Mali` / `Adreno` / `Xclipse`)
//! - Windows native Vulkan-over-DX12 preference with clean DX12 fallback
//! - Deterministic `WgpuPipelineCacheKey` across simulated browser reloads

use gpu_compute::{
    BindingType, ComputeDevice, DeviceCaps, DeviceKindHint, KernelId, KernelSource, KernelSpec,
    MailboxSupport, MetalBinaryArchiveKey, MetalIndirectCommandBatch, MetalObjectsExport,
    StorageBindingPolicy, SubgroupSupport, UploadStrategy, WgpuBackendPreference,
    WgpuMetalInteropCaps,
    caps::{GpuArchitecture, VENDOR_ID_AMD, VENDOR_ID_APPLE, VENDOR_ID_ARM, VENDOR_ID_QUALCOMM},
    metal::{
        archive_path_in, decode_archive_envelope, encode_archive_envelope, load_archive_payload,
        os_version_hash_from_str, save_archive_payload, validate_metallib_magic,
    },
    preferred_wgpu_backends_for_os, select_preferred_wgpu_backend,
};

#[test]
fn metallib_kernel_source_and_binary_archive_os_upgrade_invalidation() {
    const ID: KernelId = KernelId::new("l188i_metallib_test");
    let valid_mtlb = b"MTLB\x01\x00\x00\x00synthetic_metal_library_payload";
    let bindings = [BindingType::StorageReadOnly, BindingType::Storage];

    let spec = KernelSpec::from_metallib(ID, valid_mtlb, &bindings, [64, 1, 1])
        .with_entry_point("gemm_main")
        .with_push_constant_size(32);
    assert_eq!(spec.source.format_name(), "Metallib");
    assert!(matches!(
        spec.source,
        KernelSource::Metallib {
            push_constant_size: 32,
            ..
        }
    ));

    let same_spec = KernelSpec::from_metallib(ID, valid_mtlb, &bindings, [64, 1, 1])
        .with_entry_point("gemm_main")
        .with_push_constant_size(32);
    assert_eq!(spec.key(), same_spec.key());

    // Invalid magic fails cleanly before touching Apple Metal runtime.
    let export = MetalObjectsExport::new(
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
    );
    let bad_err = export
        .compile_metallib_kernel(ID, "gemm_main", b"NOT_MTLB", [64, 1, 1], 0)
        .expect_err("corrupt magic must fail loudly");
    assert!(
        bad_err.to_string().contains("MTLB"),
        "expected MTLB magic diagnostic: {bad_err}"
    );
    assert!(validate_metallib_magic(valid_mtlb));

    // BLAKE3-verified MTLBinaryArchive envelope + OS upgrade invalidation.
    let dir = tempfile::tempdir().expect("tempdir");
    let bundle_hash = *blake3::hash(b"generic-shader-bundle-v1").as_bytes();
    let os_15_3 = os_version_hash_from_str("macOS 15.3 (24D60)");
    let os_15_4 = os_version_hash_from_str("macOS 15.4 (24E248)");
    let key_old = MetalBinaryArchiveKey::new(VENDOR_ID_APPLE, 0x0020, os_15_3, bundle_hash);
    let key_new = MetalBinaryArchiveKey::new(VENDOR_ID_APPLE, 0x0020, os_15_4, bundle_hash);

    let archive_path = archive_path_in(dir.path(), &key_old);
    let file_name = archive_path
        .file_name()
        .and_then(|s| s.to_str())
        .expect("utf-8 filename");
    assert!(
        file_name.starts_with("mtl_binary_archive_106b_0020_") && file_name.ends_with(".metallib"),
        "unexpected archive name: {file_name}"
    );

    let encoded = encode_archive_envelope(&key_old, valid_mtlb);
    assert_eq!(
        decode_archive_envelope(&encoded, &key_old),
        Some(valid_mtlb.as_slice())
    );
    assert!(decode_archive_envelope(&encoded, &key_new).is_none());

    save_archive_payload(&archive_path, &key_old, valid_mtlb).expect("atomic save");
    assert_eq!(
        load_archive_payload(&archive_path, &key_old).as_deref(),
        Some(valid_mtlb.as_slice())
    );
    // Loading old archive file under upgraded OS hash must invalidate and clean up.
    assert!(load_archive_payload(&archive_path, &key_new).is_none());
    assert!(!archive_path.exists());
}

#[test]
fn device_caps_bfloat16_subgroup_control_and_distinct_output_policy_split() {
    let base_caps = DeviceCaps {
        subgroup: SubgroupSupport {
            subgroup_size: 32,
            supports_basic: true,
            supports_arithmetic: true,
        },
        max_storage_buffer_range: 1 << 30,
        max_buffer_size: 1 << 30,
        min_storage_buffer_offset_alignment: 256,
        max_bindings_per_dispatch: 8,
        max_push_constant_size: 128,
        supports_f16: true,
        supports_timestamps: true,
        supports_cooperative_matrix: false,
        supports_cooperative_matrix2: false,
        supports_shader_bfloat16: false,
        supports_metal_objects: false,
        has_integer_dot_product: true,
        max_workgroup_invocations: 256,
        supports_aliased_storage_bindings: false,
        upload_strategy: UploadStrategy::DirectUnified,
        kind_hint: DeviceKindHint::IntegratedGpu,
        mailbox_support: MailboxSupport::FenceFallback,
        vendor_id: VENDOR_ID_APPLE,
        device_id: 0,
        driver_version: 1,
        architecture: GpuArchitecture::AppleM,
        kernel_tuning: GpuArchitecture::AppleM.kernel_tuning(),
    };

    // WebGPU / MoltenVK forbids same-buffer read+write aliasing, yet still permits fused
    // multi-output kernels targeting distinct non-aliased output buffers.
    assert!(!base_caps.supports_aliased_storage_bindings);
    assert!(base_caps.allow_distinct_slice_outputs());
    assert_eq!(
        base_caps.storage_binding_policy(),
        StorageBindingPolicy::DistinctBuffersOnly
    );
    assert!(!base_caps.supports_bfloat16());

    // Apple Silicon with Metal objects enabled exposes native `bfloat`.
    let mut apple_metal = base_caps.clone();
    apple_metal.supports_metal_objects = true;
    assert!(apple_metal.supports_bfloat16());

    // Vulkan with VK_KHR_shader_bfloat16 + persistent mapping exposes both bf16 and subgroup control.
    let mut vk_gpu = base_caps;
    vk_gpu.vendor_id = VENDOR_ID_AMD;
    vk_gpu.architecture = GpuArchitecture::AmdRdna3;
    vk_gpu.supports_shader_bfloat16 = true;
    vk_gpu.supports_aliased_storage_bindings = true;
    vk_gpu.mailbox_support = MailboxSupport::PersistentlyMapped;
    assert!(vk_gpu.supports_bfloat16());
    assert!(vk_gpu.supports_subgroup_size_control());
    assert_eq!(
        vk_gpu.storage_binding_policy(),
        StorageBindingPolicy::AliasedSameBufferAllowed
    );

    // WgpuMetalInteropCaps verification.
    let caps_apple = WgpuMetalInteropCaps::for_backend(true, true, true);
    assert!(caps_apple.supports_metal_objects && caps_apple.supports_zero_copy_uma);
    let batch = MetalIndirectCommandBatch::new();
    assert!(batch.is_empty());
}

#[test]
fn windows_prefers_vulkan_icd_over_dx12_with_clean_dx12_fallback() {
    assert_eq!(
        preferred_wgpu_backends_for_os("windows"),
        &[WgpuBackendPreference::Vulkan, WgpuBackendPreference::Dx12]
    );
    assert_eq!(
        select_preferred_wgpu_backend(
            "windows",
            &[WgpuBackendPreference::Dx12, WgpuBackendPreference::Vulkan]
        ),
        Some(WgpuBackendPreference::Vulkan)
    );
    assert_eq!(
        select_preferred_wgpu_backend("windows", &[WgpuBackendPreference::Dx12]),
        Some(WgpuBackendPreference::Dx12)
    );
    assert_eq!(
        preferred_wgpu_backends_for_os("macos"),
        &[WgpuBackendPreference::Metal]
    );
    assert_eq!(
        preferred_wgpu_backends_for_os("ios"),
        &[WgpuBackendPreference::Metal]
    );
    assert_eq!(
        preferred_wgpu_backends_for_os("linux"),
        &[WgpuBackendPreference::Vulkan]
    );
    assert_eq!(
        preferred_wgpu_backends_for_os("android"),
        &[WgpuBackendPreference::Vulkan]
    );
    assert_eq!(
        preferred_wgpu_backends_for_os("wasm32"),
        &[WgpuBackendPreference::BrowserWebGpu]
    );
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
#[test]
fn android_vk_pipeline_cache_uuid_keyed_atomic_writes_across_mali_adreno_xclipse() {
    use gpu_compute::vulkan::{
        EXT_SUBGROUP_SIZE_CONTROL, Feature,
        context::info::extension_list_features,
        pipeline_cache::{
            PipelineCacheKey, load_or_create_pipeline_cache, pipeline_cache_path_for_key,
        },
    };

    // Verify VK_EXT_subgroup_size_control extension list mapping.
    let feats = extension_list_features([EXT_SUBGROUP_SIZE_CONTROL]);
    assert!(feats.contains(Feature::SUBGROUP_SIZE_CONTROL));

    let cache_dir = tempfile::tempdir().expect("sandboxed Android context.cacheDir");
    let bundle_hash = *blake3::hash(b"android-shader-bundle").as_bytes();
    let android_gpus: [(&str, u32, u32, [u8; 16]); 3] = [
        ("Mali-G715", VENDOR_ID_ARM, 0xA867, [0x11; 16]),
        ("Adreno-750", VENDOR_ID_QUALCOMM, 0x4305, [0x22; 16]),
        ("Xclipse-940", VENDOR_ID_AMD, 0x73BF, [0x33; 16]),
    ];

    for (label, vendor, device, uuid_v1) in android_gpus {
        let key_v1 = PipelineCacheKey::new(vendor, device, 100, uuid_v1, bundle_hash);
        let path_v1 = pipeline_cache_path_for_key(cache_dir.path(), &key_v1);
        let seed_blob = format!("vk-cache-blob-{label}-v1").into_bytes();

        let (loaded_cold, warm_cold) =
            load_or_create_pipeline_cache(&path_v1, &key_v1, &seed_blob).expect("cold create");
        assert!(!warm_cold, "{label} cold cache must not report warm");
        assert_eq!(loaded_cold, seed_blob);

        let (loaded_warm, warm_hit) =
            load_or_create_pipeline_cache(&path_v1, &key_v1, b"unused").expect("warm hit");
        assert!(warm_hit, "{label} second load must hit warm cache");
        assert_eq!(loaded_warm, seed_blob);

        // Simulated Android OTA driver update changes pipeline_cache_uuid -> distinct path + clean rebuild.
        let mut uuid_v2 = uuid_v1;
        uuid_v2[0] ^= 0xFF;
        let key_v2 = PipelineCacheKey::new(vendor, device, 101, uuid_v2, bundle_hash);
        let path_v2 = pipeline_cache_path_for_key(cache_dir.path(), &key_v2);
        assert_ne!(path_v1, path_v2, "{label} OTA UUID must isolate cache file");

        // Trying to load the old file under the new UUID must invalidate cleanly.
        let (_, warm_after_ota) =
            load_or_create_pipeline_cache(&path_v1, &key_v2, b"rebuilt-v2").expect("ota rebuild");
        assert!(
            !warm_after_ota,
            "{label} UUID mismatch must invalidate stale cache"
        );
    }
}

#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
#[test]
fn wgpu_batched_uniform_ring_uploads_350_dispatches_in_single_queue_write() {
    use std::sync::Arc;

    use gpu_compute::{
        CommandStream, Dispatch, TypedBuffer,
        metal::{export_wgpu_metal_objects, wgpu_supports_metal_interop},
        wgpu::{WgpuDevice, WgpuPipelineCacheKey},
    };

    const WRITE_PARAM_WGSL: &str = include_str!("shaders/write_param.tmpl.wgsl");
    const DISPATCH_COUNT: u32 = 350;

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct WriteParams {
        slot_idx: u32,
        value: u32,
        _pad: [u32; 2],
    }

    let wgpu_dev = match WgpuDevice::new() {
        Ok(dev) => Arc::new(dev),
        Err(err) => {
            assert!(
                std::env::var_os("FLM_REQUIRE_GPU").is_none(),
                "FLM_REQUIRE_GPU=1 is set but WgpuDevice::new() failed: {err}"
            );
            return;
        }
    };
    let device: Arc<dyn ComputeDevice> = wgpu_dev.clone();

    // Verify deterministic WebGPU pipeline cache key across reloads.
    let kernel = device
        .compile(&KernelSpec::new(
            KernelId::new("l188i_write_param"),
            WRITE_PARAM_WGSL,
        ))
        .expect("compile write_param on wgpu");

    let key1 = WgpuPipelineCacheKey::compute(WRITE_PARAM_WGSL, "main", kernel.bindings(), true);
    let reloaded_wgsl = format!(
        "// browser reload\r\n{}",
        WRITE_PARAM_WGSL.replace('\n', "\r\n")
    );
    let key2 = WgpuPipelineCacheKey::compute(&reloaded_wgsl, "main", kernel.bindings(), true);
    assert_eq!(key1, key2);
    assert_eq!(key1.deterministic_label(), key2.deterministic_label());

    // On Linux/Windows Vulkan wgpu, Metal interop cleanly reports false/None.
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        assert!(!wgpu_supports_metal_interop(wgpu_dev.raw_device()));
        assert!(export_wgpu_metal_objects(wgpu_dev.raw_device(), wgpu_dev.raw_queue()).is_none());
    }
    // On macOS/iOS `wgpu` runs on Metal, so the interop bridge must export live native handles.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        assert!(wgpu_supports_metal_interop(wgpu_dev.raw_device()));
        assert!(export_wgpu_metal_objects(wgpu_dev.raw_device(), wgpu_dev.raw_queue()).is_some());
    }

    // Batch 350 dispatches in one CommandStream and prove UniformBufferRing issues strictly 1
    // `queue.write_buffer` upload for all 350 parameter blocks!
    let buf = TypedBuffer::<u32>::storage(device.as_ref(), DISPATCH_COUNT as usize)
        .expect("alloc storage buffer");

    wgpu_dev.uniform_ring().reset_write_telemetry();
    let mut stream = CommandStream::recording(Arc::clone(&device)).expect("create command stream");

    for step in 0..DISPATCH_COUNT {
        let params = WriteParams {
            slot_idx: step,
            value: step * 7 + 3,
            _pad: [0, 0],
        };
        stream
            .dispatch_with(
                kernel.as_ref(),
                Dispatch::x(1),
                &[&buf],
                bytemuck::bytes_of(&params),
            )
            .expect("record dispatch");
    }
    stream
        .submit_and_wait()
        .expect("submit batched 350-dispatch stream");

    let queue_writes = wgpu_dev.uniform_ring().queue_write_calls_total();
    let staged_blocks = wgpu_dev.uniform_ring().staged_param_blocks_total();
    assert_eq!(staged_blocks, u64::from(DISPATCH_COUNT));
    assert_eq!(
        queue_writes, 1,
        "350 batched uniform dispatches must coalesce into 1 queue.write_buffer upload (got {queue_writes})"
    );

    let out_u32 = buf.read().expect("read back output");
    assert_eq!(out_u32.len(), DISPATCH_COUNT as usize);
    for (idx, &val) in out_u32.iter().enumerate() {
        let expected = u32::try_from(idx).expect("idx fits u32") * 7 + 3;
        assert_eq!(val, expected, "slot {idx}: got {val}, expected {expected}");
    }
}
