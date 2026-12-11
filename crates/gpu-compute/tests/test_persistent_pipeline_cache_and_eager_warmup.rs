// verification-level: V5
//! Acceptance test for L83.G.1:
//! Disk-Backed `VkPipelineCache` Serialization, Corruption Recovery, and Cold/Warm Reload.
#![cfg(test)]
#![cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]

use std::{fs, time::SystemTime};

use gpu_compute::{
    ComputeDevice, KernelId, KernelSpec,
    vulkan::pipeline_cache::{
        PipelineCacheFreshness, PipelineCacheKey, VK_PIPELINE_CACHE_HEADER_VERSION_ONE_BYTES,
        atomic_write_cache, default_pipeline_cache_path, save_pipeline_cache_with_merger,
        serialize_cache_blob, validate_and_extract,
    },
};

const TEST_VENDOR_ID: u32 = 0x10DE;
const TEST_DEVICE_ID: u32 = 0x2204;
const TEST_DRIVER_VERSION: u32 = 0x0053_5000;
const TEST_UUID: [u8; 16] = [
    0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F, 0x10,
];
const TEST_SHADER_BUNDLE_HASH: [u8; 32] = [0xA5; 32];
const DUMMY_DRIVER_PAYLOAD: &[u8] = b"MOCK_VULKAN_PIPELINE_CACHE_DATA_WITH_OPTIMIZED_SHADERS";
const TEST_KERNEL_ID: KernelId = KernelId::new("add_one_cache_test");

const SIMPLE_WGSL_SOURCE: &str = include_str!("shaders/increment.tmpl.wgsl");

const fn create_test_key() -> PipelineCacheKey {
    PipelineCacheKey::new(
        TEST_VENDOR_ID,
        TEST_DEVICE_ID,
        TEST_DRIVER_VERSION,
        TEST_UUID,
        TEST_SHADER_BUNDLE_HASH,
    )
}

#[test]
fn test_pipeline_cache_serialization_and_roundtrip() {
    let key = create_test_key();
    let blob = serialize_cache_blob(&key, DUMMY_DRIVER_PAYLOAD);
    assert!(!blob.is_empty(), "serialized cache blob must not be empty");

    let extracted = validate_and_extract(&blob, &key);
    assert_eq!(
        extracted.as_deref(),
        Some(DUMMY_DRIVER_PAYLOAD),
        "extracted payload must match original driver payload"
    );
}

#[test]
fn test_pipeline_cache_corruption_recovery_and_invalidation() {
    let key = create_test_key();
    let blob = serialize_cache_blob(&key, DUMMY_DRIVER_PAYLOAD);

    // 1. Corrupted magic header
    let mut bad_magic_blob = blob.clone();
    bad_magic_blob[0] = b'X';
    assert!(
        validate_and_extract(&bad_magic_blob, &key).is_none(),
        "invalid magic must trigger cache invalidation"
    );

    // 2. Mismatched vendor ID
    let mut bad_vendor_key = key;
    bad_vendor_key.vendor_id ^= 0xFF;
    assert!(
        validate_and_extract(&blob, &bad_vendor_key).is_none(),
        "mismatched vendor_id must trigger cache invalidation"
    );

    // 3. Mismatched device ID
    let mut bad_device_key = key;
    bad_device_key.device_id ^= 0xFF;
    assert!(
        validate_and_extract(&blob, &bad_device_key).is_none(),
        "mismatched device_id must trigger cache invalidation"
    );

    // 4. Mismatched driver version
    let mut bad_driver_key = key;
    bad_driver_key.driver_version ^= 0xFF;
    assert!(
        validate_and_extract(&blob, &bad_driver_key).is_none(),
        "mismatched driver_version must trigger cache invalidation"
    );

    // 5. Mismatched pipeline cache UUID
    let mut bad_uuid_key = key;
    bad_uuid_key.pipeline_cache_uuid[0] ^= 0xFF;
    assert!(
        validate_and_extract(&blob, &bad_uuid_key).is_none(),
        "mismatched pipeline_cache_uuid must trigger cache invalidation"
    );

    // 6. Mismatched shader bundle hash (e.g. WGSL shader modified)
    let mut bad_shader_key = key;
    bad_shader_key.shader_bundle_blake3[0] ^= 0xFF;
    assert!(
        validate_and_extract(&blob, &bad_shader_key).is_none(),
        "mismatched shader_bundle_blake3 must trigger cache invalidation"
    );

    // 7. Corrupted payload content (checksum mismatch)
    let mut corrupted_payload_blob = blob.clone();
    let last_idx = corrupted_payload_blob.len() - 1;
    corrupted_payload_blob[last_idx] ^= 0xAA;
    assert!(
        validate_and_extract(&corrupted_payload_blob, &key).is_none(),
        "corrupted payload bytes must fail integrity validation"
    );

    // 8. Truncated file
    let truncated_blob = &blob[..blob.len().div_euclid(2)];
    assert!(
        validate_and_extract(truncated_blob, &key).is_none(),
        "truncated blob must fail validation"
    );
}

#[test]
fn test_atomic_write_cache_and_disk_persistence() {
    let nanos = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let temp_dir =
        std::env::temp_dir().join(format!("gpu_test_cache_{}_{nanos}", std::process::id()));
    let cache_file = temp_dir.join("vk_pipeline_cache.bin");

    let key = create_test_key();

    atomic_write_cache(&cache_file, &key, DUMMY_DRIVER_PAYLOAD)
        .expect("atomic write cache must succeed");
    assert!(
        cache_file.exists(),
        "target cache file must exist after atomic rename"
    );

    let read_bytes = fs::read(&cache_file).expect("read written cache file");
    let extracted = validate_and_extract(&read_bytes, &key);
    assert_eq!(
        extracted.as_deref(),
        Some(DUMMY_DRIVER_PAYLOAD),
        "disk-read payload must match original"
    );

    fs::remove_file(&cache_file).expect("remove file must succeed");
    fs::remove_dir(&temp_dir).expect("remove temp_dir must succeed");
}

#[test]
fn test_default_pipeline_cache_path_resolution() {
    let resolved = default_pipeline_cache_path(TEST_VENDOR_ID, TEST_DEVICE_ID);
    let expected_name = format!("vk_pipeline_cache_{TEST_VENDOR_ID:04x}_{TEST_DEVICE_ID:04x}.bin");
    assert_eq!(
        resolved.file_name().and_then(std::ffi::OsStr::to_str),
        Some(expected_name.as_str()),
        "pipeline cache filename must include vendor/device IDs, got: {}",
        resolved.display()
    );
    let other = default_pipeline_cache_path(0x1002, 0x743f);
    assert_ne!(
        resolved, other,
        "distinct GPUs must resolve to distinct pipeline cache files"
    );
}

#[test]
fn test_vulkan_context_pipeline_cache_cold_to_warm_reload() {
    let nanos = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let temp_cache_dir =
        std::env::temp_dir().join(format!("gpu_vkpc_warmup_{}_{nanos}", std::process::id()));
    let cache_path = temp_cache_dir.join("vk_pipeline_cache.bin");

    let ctx_cold = gpu_compute::vulkan::Context::builder()
        .pipeline_cache_path(&cache_path)
        .shader_bundle_blake3(TEST_SHADER_BUNDLE_HASH)
        .build()
        .expect("build cold Vulkan context");

    assert!(
        !ctx_cold.is_pipeline_cache_warm(),
        "cold start without existing cache file must report cold"
    );

    let spec = KernelSpec::new(TEST_KERNEL_ID, SIMPLE_WGSL_SOURCE);
    let kernel = ctx_cold.compile(&spec).expect("compile test kernel");
    assert_eq!(kernel.id(), TEST_KERNEL_ID);

    ctx_cold
        .sync_pipeline_cache()
        .expect("sync pipeline cache to disk");
    assert!(
        cache_path.exists(),
        "vk_pipeline_cache.bin must exist on disk after sync"
    );

    let ctx_warm = gpu_compute::vulkan::Context::builder()
        .pipeline_cache_path(&cache_path)
        .shader_bundle_blake3(TEST_SHADER_BUNDLE_HASH)
        .build()
        .expect("build warm Vulkan context");
    assert!(
        ctx_warm.is_pipeline_cache_warm(),
        "second startup with persisted cache must report warm"
    );

    fs::remove_file(&cache_path).expect("remove cache file");
    fs::remove_dir(&temp_cache_dir).expect("remove temp cache dir");
}

const DOUBLE_WGSL_SOURCE: &str = include_str!("shaders/double.tmpl.wgsl");
const DOUBLE_KERNEL_ID: KernelId = KernelId::new("double_cache_merge_test");

fn unique_cache_path(tag: &str) -> (std::path::PathBuf, std::path::PathBuf) {
    let nanos = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!("gpu_vkpc_{tag}_{}_{nanos}", std::process::id()));
    let path = dir.join("vk_pipeline_cache.bin");
    (dir, path)
}

fn context_at(path: &std::path::Path) -> gpu_compute::vulkan::Context {
    gpu_compute::vulkan::Context::builder()
        .pipeline_cache_path(path)
        .shader_bundle_blake3(TEST_SHADER_BUNDLE_HASH)
        .build()
        .expect("build Vulkan context")
}

fn persisted_payload_len(path: &std::path::Path, ctx: &gpu_compute::vulkan::Context) -> usize {
    let bytes = fs::read(path).expect("read persisted cache");
    validate_and_extract(&bytes, ctx.pipeline_cache_key())
        .expect("persisted cache validates")
        .len()
}

const SLOT_ID_SKIP_TEST: u64 = 0x5107_0001;
const SLOT_ID_WRITER_A: u64 = 0x5107_0002;
const SLOT_ID_WRITER_B: u64 = 0x5107_0003;
const SYNTH_ENTRY_K1: &[u8] = b"VKPC_ENTRY_INCREMENT_V1";
const SYNTH_ENTRY_K2: &[u8] = b"VKPC_ENTRY_DOUBLE_V1_EXTENDED";

fn build_synthetic_driver_payload(entries: &[&[u8]]) -> Vec<u8> {
    let mut out = vec![0xCA; VK_PIPELINE_CACHE_HEADER_VERSION_ONE_BYTES];
    for entry in entries {
        out.extend_from_slice(entry);
    }
    out
}

fn union_synthetic_driver_payloads(live: &[u8], disk: &[u8]) -> Vec<u8> {
    let header_len = VK_PIPELINE_CACHE_HEADER_VERSION_ONE_BYTES;
    let mut out = live[..header_len].to_vec();
    let disk_entries = &disk[header_len..];
    let live_entries = &live[header_len..];
    out.extend_from_slice(disk_entries);
    if live_entries != disk_entries {
        out.extend_from_slice(live_entries);
    }
    out
}

/// A sync with nothing newly compiled must not touch the disk (no fsync on hot paths).
#[test]
fn test_vulkan_pipeline_cache_sync_skips_unchanged_data() {
    let (dir, path) = unique_cache_path("skip");
    let ctx = context_at(&path);
    let _kernel = ctx
        .compile(&KernelSpec::new(TEST_KERNEL_ID, SIMPLE_WGSL_SOURCE))
        .expect("compile test kernel");
    ctx.sync_pipeline_cache().expect("first sync");
    assert!(path.exists(), "first sync with a new pipeline must persist");
    let first_len = persisted_payload_len(&path, &ctx);

    fs::remove_file(&path).expect("remove persisted cache");
    ctx.sync_pipeline_cache().expect("second sync");
    assert!(
        !path.exists(),
        "a sync without newly compiled pipelines must not rewrite the cache file"
    );

    let _second = ctx
        .compile(&KernelSpec::new(DOUBLE_KERNEL_ID, DOUBLE_WGSL_SOURCE))
        .expect("compile second kernel");
    ctx.sync_pipeline_cache().expect("third sync");
    if first_len > VK_PIPELINE_CACHE_HEADER_VERSION_ONE_BYTES {
        assert!(
            path.exists(),
            "a sync after a new pipeline on a multi-entry ICD must persist again"
        );
    } else {
        assert_eq!(
            first_len, VK_PIPELINE_CACHE_HEADER_VERSION_ONE_BYTES,
            "header-only Vulkan ICD (e.g. Mesa Lavapipe) emits exact 32B VkPipelineCacheHeaderVersionOne"
        );
        assert!(
            !path.exists(),
            "unchanged 32B header-only ICD data must remain deduplicated"
        );
    }

    // Unconditionally verify multi-entry skip -> growth persistence via the SSOT save helper on
    // every host (including header-only Mesa Lavapipe).
    let (synth_dir, synth_path) = unique_cache_path("skip_multi_entry");
    let key = *ctx.pipeline_cache_key();
    let payload_k1 = build_synthetic_driver_payload(&[SYNTH_ENTRY_K1]);
    let payload_k1_k2 = build_synthetic_driver_payload(&[SYNTH_ENTRY_K1, SYNTH_ENTRY_K2]);
    save_pipeline_cache_with_merger(SLOT_ID_SKIP_TEST, &payload_k1, &synth_path, &key, |disk| {
        Ok(union_synthetic_driver_payloads(&payload_k1, disk))
    })
    .expect("first multi-entry save");
    assert!(synth_path.exists(), "initial multi-entry save must persist");
    fs::remove_file(&synth_path).expect("remove multi-entry cache");
    save_pipeline_cache_with_merger(SLOT_ID_SKIP_TEST, &payload_k1, &synth_path, &key, |disk| {
        Ok(union_synthetic_driver_payloads(&payload_k1, disk))
    })
    .expect("unchanged multi-entry save");
    assert!(
        !synth_path.exists(),
        "unchanged multi-entry live payload must skip disk write"
    );
    save_pipeline_cache_with_merger(
        SLOT_ID_SKIP_TEST,
        &payload_k1_k2,
        &synth_path,
        &key,
        |disk| Ok(union_synthetic_driver_payloads(&payload_k1_k2, disk)),
    )
    .expect("expanded multi-entry save");
    assert!(
        synth_path.exists(),
        "expanded multi-entry live payload must persist again"
    );

    drop(ctx);
    fs::remove_dir_all(&dir).expect("remove temp cache dir");
    fs::remove_dir_all(&synth_dir).expect("remove synthetic cache dir");
}

/// Two contexts sharing one cache file must not drop each other's pipelines (last writer wins
/// was the old behaviour): the second save merges what the first one persisted.
#[test]
fn test_vulkan_pipeline_cache_sync_merges_concurrent_writers() {
    let (dir, path) = unique_cache_path("merge");
    let ctx_a = context_at(&path);
    let ctx_b = context_at(&path);

    let _kernel_a = ctx_a
        .compile(&KernelSpec::new(TEST_KERNEL_ID, SIMPLE_WGSL_SOURCE))
        .expect("compile kernel in context A");
    ctx_a.sync_pipeline_cache().expect("sync A");
    let only_a = persisted_payload_len(&path, &ctx_a);

    let _kernel_b = ctx_b
        .compile(&KernelSpec::new(DOUBLE_KERNEL_ID, DOUBLE_WGSL_SOURCE))
        .expect("compile kernel in context B");
    let (probe_dir, probe_path) = unique_cache_path("merge_probe");
    let probe = context_at(&probe_path);
    let _probe_kernel = probe
        .compile(&KernelSpec::new(DOUBLE_KERNEL_ID, DOUBLE_WGSL_SOURCE))
        .expect("compile probe kernel");
    probe.sync_pipeline_cache().expect("sync probe");
    let only_b = persisted_payload_len(&probe_path, &probe);

    ctx_b.sync_pipeline_cache().expect("sync B");
    let merged = persisted_payload_len(&path, &ctx_b);
    if only_a > VK_PIPELINE_CACHE_HEADER_VERSION_ONE_BYTES
        || only_b > VK_PIPELINE_CACHE_HEADER_VERSION_ONE_BYTES
    {
        assert!(
            merged > only_a.max(only_b),
            "B's save must merge A's persisted pipelines (A {only_a} B {only_b} merged {merged} bytes)"
        );
    } else {
        assert_eq!(only_a, VK_PIPELINE_CACHE_HEADER_VERSION_ONE_BYTES);
        assert_eq!(only_b, VK_PIPELINE_CACHE_HEADER_VERSION_ONE_BYTES);
        assert_eq!(merged, VK_PIPELINE_CACHE_HEADER_VERSION_ONE_BYTES);
    }

    // Unconditionally verify concurrent writer union via the SSOT save helper on every host.
    let (synth_dir, synth_path) = unique_cache_path("merge_multi_entry");
    let key = *ctx_a.pipeline_cache_key();
    let first_writer_live = build_synthetic_driver_payload(&[SYNTH_ENTRY_K1]);
    let second_writer_live = build_synthetic_driver_payload(&[SYNTH_ENTRY_K2]);
    save_pipeline_cache_with_merger(
        SLOT_ID_WRITER_A,
        &first_writer_live,
        &synth_path,
        &key,
        |disk| Ok(union_synthetic_driver_payloads(&first_writer_live, disk)),
    )
    .expect("writer A save");
    let synth_only_a = persisted_payload_len(&synth_path, &ctx_a);
    let synth_only_b = second_writer_live.len();
    save_pipeline_cache_with_merger(
        SLOT_ID_WRITER_B,
        &second_writer_live,
        &synth_path,
        &key,
        |disk| Ok(union_synthetic_driver_payloads(&second_writer_live, disk)),
    )
    .expect("writer B save");
    let synth_merged = persisted_payload_len(&synth_path, &ctx_b);
    assert!(
        synth_merged > synth_only_a.max(synth_only_b),
        "writer B save must merge writer A's persisted entries (A {synth_only_a} B {synth_only_b} merged {synth_merged} bytes)"
    );

    drop((ctx_a, ctx_b, probe));
    fs::remove_dir_all(&dir).expect("remove temp cache dir");
    fs::remove_dir_all(&probe_dir).expect("remove probe cache dir");
    fs::remove_dir_all(&synth_dir).expect("remove synthetic merge dir");
}

/// An app update that changes some shaders must keep the driver cache as a seed: unchanged
/// kernels still hit, so only the changed ones recompile (previously everything was discarded).
#[test]
fn test_vulkan_pipeline_cache_reuses_stale_shader_bundle_seed() {
    let (dir, path) = unique_cache_path("stale_seed");
    let old_bundle = context_at(&path);
    let _kernel = old_bundle
        .compile(&KernelSpec::new(TEST_KERNEL_ID, SIMPLE_WGSL_SOURCE))
        .expect("compile test kernel");
    old_bundle.sync_pipeline_cache().expect("sync old bundle");
    drop(old_bundle);

    let mut updated_hash = TEST_SHADER_BUNDLE_HASH;
    updated_hash[0] ^= 0xFF;
    let updated = gpu_compute::vulkan::Context::builder()
        .pipeline_cache_path(&path)
        .shader_bundle_blake3(updated_hash)
        .build()
        .expect("build updated-bundle context");
    assert!(
        !updated.is_pipeline_cache_warm(),
        "warm keeps meaning an exact shader-bundle match"
    );
    assert_eq!(
        updated.pipeline_cache_seeded_from(),
        Some(PipelineCacheFreshness::StaleShaderBundle),
        "a cache from an older shader bundle on the same driver must seed the new context"
    );
    updated
        .sync_pipeline_cache()
        .expect("re-save under the new bundle hash");
    let bytes = fs::read(&path).expect("read re-saved cache");
    assert!(
        validate_and_extract(&bytes, updated.pipeline_cache_key()).is_some(),
        "the first sync must rewrite the seed under the current bundle hash"
    );

    drop(updated);
    fs::remove_dir_all(&dir).expect("remove temp cache dir");
}
