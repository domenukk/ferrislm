// verification-level: V5
//! Acceptance test for L83.G.1:
//! Disk-Backed `VkPipelineCache` Serialization & Eager Load-Time Warmup of All Parameterized WGSL Specializations.
//!
//! Asserts:
//! 1. `KernelRegistry::new` eager pre-compilation warms all parameterized variants
//!    (`ID_MLA_DECODE_SPLITK`, `ID_MLA_DECODE_REDUCE`, `ID_QMM_SMALL_M`, `ID_GATHER_QMM_SMALL_M`, `ID_LORA_DOWN_BATCH`, `ID_SAMPLE_REDUCE`).
//! 2. `KernelRegistry::compile_count_after_init` remains strictly 0 across prefill (`M = 1..=64`) and decode.
#![cfg(test)]

use std::{fs, sync::Arc, time::SystemTime};

use flm_ops::{
    kernels::{ID_LORA_DOWN_BATCH, ID_SAMPLE_REDUCE, sampling::ID_QMM_SMALL_M},
    registry::KernelRegistry,
    shader_bundle_blake3,
};

#[test]
fn test_eager_warmup_and_zero_compilations_across_prefill_and_decode() {
    let nanos = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let temp_cache_dir =
        std::env::temp_dir().join(format!("flm_vkpc_warmup_{}_{nanos}", std::process::id()));
    let cache_path = temp_cache_dir.join("vk_pipeline_cache.bin");

    // 1. Cold startup with pipeline cache configured
    let ctx_cold = Arc::new(
        gpu_compute::vulkan::Context::builder()
            .pipeline_cache_path(&cache_path)
            .shader_bundle_blake3(shader_bundle_blake3())
            .build()
            .expect("build cold Vulkan context"),
    );

    assert!(
        !ctx_cold.is_pipeline_cache_warm(),
        "cold start without existing cache file must report cold"
    );

    let device_cold: Arc<dyn gpu_compute::ComputeDevice> = ctx_cold.clone();
    let registry =
        KernelRegistry::new(device_cold).expect("create KernelRegistry with eager prewarm");

    // 2. Verify all required parameterized kernels are pre-compiled and present
    assert!(
        registry.has_kernel("mla_decode_splitk"),
        "missing mla_decode_splitk"
    );
    assert!(
        registry.has_kernel("mla_decode_reduce"),
        "missing mla_decode_reduce"
    );
    assert!(registry.has_kernel("qmm_small_m"), "missing qmm_small_m");
    assert!(
        registry.has_kernel("gather_qmm_small_m"),
        "missing gather_qmm_small_m"
    );
    assert!(
        registry.has_kernel("lora_down_batch"),
        "missing lora_down_batch"
    );
    assert!(
        registry.has_kernel("sample_reduce"),
        "missing sample_reduce"
    );

    // 3. Gate: compile_count_after_init must be strictly 0 immediately after init
    let count_init = registry.compile_count_after_init();
    assert_eq!(
        count_init, 0,
        "compile_count_after_init must be 0 immediately after registry creation"
    );

    // 4. Simulate prefill across batch sizes M = 1..=64
    for m in 1..=64 {
        if m == 1 {
            // Decode step: access standard and LoRA/sample kernels
            let k_lora = registry
                .lora_down_batch_variant(16)
                .expect("lora_down_batch_variant(16)");
            assert_eq!(k_lora.id(), ID_LORA_DOWN_BATCH);
            let k_sample = registry
                .sample_reduce_variant(4)
                .expect("sample_reduce_variant(4)");
            assert_eq!(k_sample.id(), ID_SAMPLE_REDUCE);
        } else if m <= 8 {
            // SmallBatch regime (M in 2..=8): query small-m kernels
            let tile_m = 8;
            let group_size = 32;
            let qmm = registry
                .qmm_small_m_variant(tile_m, group_size)
                .expect("qmm_small_m_variant(8, 32)");
            assert_eq!(qmm.id(), ID_QMM_SMALL_M);
            let gather = registry
                .gather_qmm_small_m_variant(tile_m, group_size)
                .expect("gather_qmm_small_m_variant(8, 32)");
            assert_eq!(
                gather.id(),
                flm_ops::kernels::sampling::ID_GATHER_QMM_SMALL_M
            );
        } else {
            // LargeChunk regime (M > 8): chunked execution using tile_m = 8, group_sizes 32, 64, 128
            for &gs in &[32u32, 64u32, 128u32] {
                for &tm in &[2u32, 4u32, 8u32] {
                    let qmm = registry
                        .qmm_small_m_variant(tm, gs)
                        .expect("qmm_small_m_variant");
                    assert_eq!(qmm.id(), ID_QMM_SMALL_M);
                    let gather = registry
                        .gather_qmm_small_m_variant(tm, gs)
                        .expect("gather_qmm_small_m_variant");
                    assert_eq!(
                        gather.id(),
                        flm_ops::kernels::sampling::ID_GATHER_QMM_SMALL_M
                    );
                }
            }
        }
        // Also simulate dynamic LoRA ranks (8, 16, 32, 64)
        for &rank in &[8u32, 16u32, 32u32, 64u32] {
            let k_lora = registry
                .lora_down_batch_variant(rank)
                .expect("lora_down_batch_variant");
            assert_eq!(k_lora.id(), ID_LORA_DOWN_BATCH);
        }

        // Also simulate sampling reductions (top_k = 4, 8, 16)
        for &top_k in &[4u32, 8u32, 16u32] {
            let k_sample = registry
                .sample_reduce_variant(top_k)
                .expect("sample_reduce_variant");
            assert_eq!(k_sample.id(), ID_SAMPLE_REDUCE);
        }
    }

    // 5. Gate: compile_count_after_init must still be strictly 0 after all prefill (M=1..=64) and decode accesses
    assert_eq!(
        registry.compile_count_after_init(),
        0,
        "compile_count_after_init must remain 0 across prefill (M = 1..=64) and decode"
    );

    // 6. Sync pipeline cache to disk and verify warm reload
    ctx_cold
        .sync_pipeline_cache()
        .expect("sync pipeline cache to disk");
    assert!(
        cache_path.exists(),
        "vk_pipeline_cache.bin must exist on disk after sync"
    );

    let ctx_warm = gpu_compute::vulkan::Context::builder()
        .pipeline_cache_path(&cache_path)
        .shader_bundle_blake3(shader_bundle_blake3())
        .build()
        .expect("build warm Vulkan context");
    assert!(
        ctx_warm.is_pipeline_cache_warm(),
        "second startup with persisted cache must report warm"
    );

    let rm_file = fs::remove_file(&cache_path);
    assert!(rm_file.is_ok(), "remove cache file");
    let rm_dir = fs::remove_dir(&temp_cache_dir);
    assert!(rm_dir.is_ok(), "remove temp cache dir");
}
