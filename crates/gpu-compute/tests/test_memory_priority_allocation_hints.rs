// verification-level: V5
//! Acceptance test for `L89.E.1`: VRAM Allocation Priority Hints (`VK_EXT_memory_priority`).
//!
//! Verifies:
//! 1. `extension_list_features` maps `VK_EXT_memory_priority` onto `Feature::MEMORY_PRIORITY`.
//! 2. `Heap::new_with_priority` / `Context::heap_with_priority` chains priority hints when supported,
//!    and cleanly falls back as a no-op on unsupported drivers / Lavapipe.
//! 3. Priority hints for `PRIORITY_HIGH` (1.0, Zone 0 KV / trunk weights) and `PRIORITY_LOW` (0.25, `SlotPool`).
#![cfg(test)]
#![cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]

use std::ffi::CStr;

use gpu_compute::vulkan::{
    Context, Feature, MemoryPolicy,
    context::{
        features::{EXT_MEMORY_PRIORITY, FEATURE_NAME_MEMORY_PRIORITY},
        info::extension_list_features,
    },
    heap::Heap,
};

const UNRELATED_EXTENSIONS: [&CStr; 3] = [
    c"VK_KHR_swapchain",
    c"VK_KHR_shader_float16_int8",
    c"VK_NV_cooperative_matrix",
];

const TEST_HEAP_CAPACITY_BYTES: u64 = 64 * 1024;
const TEST_WORDS: [u32; 2] = [0x1234_5678, 0x9ABC_DEF0];

#[test]
fn test_extension_list_features_maps_memory_priority() {
    let absent = extension_list_features(UNRELATED_EXTENSIONS);
    assert!(
        !absent.contains(Feature::MEMORY_PRIORITY),
        "MEMORY_PRIORITY must be clear without VK_EXT_memory_priority"
    );

    let with_priority = [
        UNRELATED_EXTENSIONS[0],
        EXT_MEMORY_PRIORITY,
        UNRELATED_EXTENSIONS[1],
    ];
    let feat = extension_list_features(with_priority);
    assert!(
        feat.contains(Feature::MEMORY_PRIORITY),
        "VK_EXT_memory_priority must set Feature::MEMORY_PRIORITY"
    );
    assert!(feat.names().contains(&FEATURE_NAME_MEMORY_PRIORITY));
}

#[test]
fn test_memory_priority_allocation_hints_on_context() {
    let ctx = match Context::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!(
                "Skipping test_memory_priority_allocation_hints_on_context: Vulkan context unavailable: {e}"
            );
            return;
        }
    };

    // Tag high-priority heap (1.0) for Zone 0 KV / trunk weights
    let high_heap = ctx
        .heap_with_priority(
            MemoryPolicy::Upload,
            TEST_HEAP_CAPACITY_BYTES,
            Heap::PRIORITY_HIGH,
        )
        .expect("allocate high-priority heap");
    assert_eq!(high_heap.priority(), Some(Heap::PRIORITY_HIGH));
    assert_eq!(high_heap.capacity(), TEST_HEAP_CAPACITY_BYTES);

    // Write and read test
    let buf = high_heap
        .alloc::<u32>(TEST_WORDS.len())
        .expect("alloc from high heap");
    buf.write(&TEST_WORDS).expect("write to buffer");
    let read_back = buf.read().expect("read from buffer");
    assert_eq!(read_back, TEST_WORDS);

    // Tag low-priority heap (0.25) for ephemeral SlotPool expert pages
    let low_heap = ctx
        .heap_with_priority(
            MemoryPolicy::Upload,
            TEST_HEAP_CAPACITY_BYTES,
            Heap::PRIORITY_LOW,
        )
        .expect("allocate low-priority heap");
    assert_eq!(low_heap.priority(), Some(Heap::PRIORITY_LOW));
    assert_eq!(low_heap.capacity(), TEST_HEAP_CAPACITY_BYTES);

    // Default allocation (None priority)
    let default_heap = ctx
        .heap(MemoryPolicy::Upload, TEST_HEAP_CAPACITY_BYTES)
        .expect("allocate default heap");
    assert_eq!(default_heap.priority(), None);

    // Standalone buffer with explicit low-priority streaming-cache hint (`L180.D`)
    let slot_buf = ctx
        .storage_uninit_with_priority::<u32>(
            TEST_WORDS.len(),
            gpu_compute::device::MemoryPriority::Low,
        )
        .expect("allocate low-priority standalone storage buffer");
    slot_buf
        .write(&TEST_WORDS)
        .expect("write low-priority buffer");
    assert_eq!(
        slot_buf.read().expect("read low-priority buffer"),
        TEST_WORDS
    );
}

#[test]
fn test_resolve_memory_priority_clamping_and_feature_gate() {
    use gpu_compute::vulkan::heap::{
        MEMORY_PRIORITY_MAX, MEMORY_PRIORITY_MIN, resolve_memory_priority,
    };

    assert_eq!(
        resolve_memory_priority(false, Some(Heap::PRIORITY_HIGH)),
        None
    );
    assert_eq!(resolve_memory_priority(true, None), None);
    assert_eq!(
        resolve_memory_priority(true, Some(Heap::PRIORITY_HIGH)),
        Some(Heap::PRIORITY_HIGH)
    );
    assert_eq!(
        resolve_memory_priority(true, Some(Heap::PRIORITY_LOW)),
        Some(Heap::PRIORITY_LOW)
    );
    assert_eq!(
        resolve_memory_priority(true, Some(-2.5)),
        Some(MEMORY_PRIORITY_MIN)
    );
    assert_eq!(
        resolve_memory_priority(true, Some(4.0)),
        Some(MEMORY_PRIORITY_MAX)
    );
    assert_eq!(
        resolve_memory_priority(true, Some(f32::NAN)),
        Some(Heap::PRIORITY_DEFAULT)
    );
}

#[test]
fn test_context_builder_cache_dir_persists_per_context_pipeline_cache() {
    let unique_dir = std::env::temp_dir().join(format!(
        "gpu_compute_ctx_cache_dir_{}_{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    if unique_dir.exists() {
        std::fs::remove_dir_all(&unique_dir).expect("clean stale temp cache dir");
    }
    let ctx = Context::builder()
        .cache_dir(&unique_dir)
        .build()
        .expect("build Vulkan Context with cache_dir");
    assert_eq!(ctx.cache_dir(), Some(unique_dir.as_path()));
    let expected_file =
        gpu_compute::vulkan::pipeline_cache::pipeline_cache_path_in_dir(&unique_dir);
    assert_eq!(ctx.pipeline_cache_path(), Some(expected_file.as_path()));
    let info = ctx.device_info();
    let is_moltenvk = info.features.contains(Feature::METAL_OBJECTS);
    assert_eq!(
        info.caps.supports_aliased_storage_bindings, !is_moltenvk,
        "aliased storage bindings must be reported on native ICDs and withheld on MoltenVK ({})",
        info.name
    );
    ctx.sync_pipeline_cache().expect("sync pipeline cache");
    assert!(
        expected_file.is_file(),
        "sync_pipeline_cache must materialize cache file under ContextBuilder::cache_dir"
    );
    drop(ctx);
    std::fs::remove_dir_all(&unique_dir).expect("remove temp cache dir");
}
