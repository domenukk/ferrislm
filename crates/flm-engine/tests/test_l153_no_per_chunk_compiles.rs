// verification-level: V5
//! Acceptance test for `L153.D.1`: Memoize kernel compiles across Vulkan `ComputeDevice::compile`
//! and `GpuPrefillScratch` so multi-chunk GPU prefill performs zero per-chunk shader/pipeline
//! compilations after the first sub-chunk.
#![cfg(test)]

use std::sync::Arc;

use flm_common::Result;
use flm_engine::{
    SessionState,
    prefill::{ChunkedPrefill, PrefillChunkSize, prefill, prefill_intermediate_chunk},
};
use flm_model::{ModelConfig, model::Model};
use flm_ops::kernels::sampling::ID_GATHER_QMM_SMALL_M;
use flm_testkit::TinyModelSpec;
use gpu_compute::{
    ComputeDevice, KernelId, KernelSource, KernelSpec,
    device::{pipeline_compiles_total, reset_pipeline_compiles_total},
    vulkan::{Context, context::KernelCacheKey},
};

const GATHER_QMM_SMALL_M_ENTRY: &str = "gather_qmm_small_m_4bit_kernel";
const ALT_KERNEL_ID: KernelId = KernelId::new("gather_qmm_small_m_alt_id");
const WORKGROUP_SIZE_64: u32 = 64;
const WORKGROUP_UNIT_AXIS: u32 = 1;
const QUANT_GROUP_SIZE_32: u32 = 32;
const TILE_M_8: u32 = 8;
const TILE_M_16: u32 = 16;
const SPEC_CONST_ID_0: u32 = 0;
const SPEC_CONST_BYTES_A: [u8; 4] = [8, 0, 0, 0];
const SPEC_CONST_BYTES_B: [u8; 4] = [16, 0, 0, 0];

const TEST_NUM_LAYERS: usize = 2;
const TEST_NUM_EXPERTS: usize = 8;
const TEST_HIDDEN_SIZE: usize = 64;
const TEST_INTERMEDIATE_SIZE: usize = 128;
const TEST_GROUP_SIZE: usize = 64;
const TEST_VOCAB_SIZE: usize = 256;
const TEST_MAX_POSITION_EMBEDDINGS: usize = 2048;
const TEST_MODEL_SEED: u64 = 0x5EED_0153_00D1;

const TOTAL_PREFILL_TOKENS: usize = 1024;
const SUB_CHUNK_TOKENS: usize = 256;
const SUB_CHUNK_COUNT: usize = TOTAL_PREFILL_TOKENS.div_euclid(SUB_CHUNK_TOKENS);
const FIRST_SUB_CHUNK_INDEX: usize = 0;
const EXPECTED_ZERO_COMPILES: usize = 0;
const EXPECTED_SINGLE_COMPILE: usize = 1;
const TOKEN_ID_MODULUS: usize = 200;
const TOKEN_ID_OFFSET: u32 = 1;

const ERR_EXPAND_GATHER_QMM: &str = "failed to expand gather_qmm_small_m shader template";
const ERR_VULKAN_CONTEXT: &str = "failed to initialize Vulkan Context on Lavapipe";
const ERR_COMPILE_KERNEL: &str = "failed to compile kernel on Vulkan Context";
const ERR_CACHE_KEY_FROM_SPEC: &str = "failed to derive KernelCacheKey from KernelSpec";
const ERR_SLICE_BOUNDS: &str = "sub-chunk token slice out of bounds";

fn expand_slot_pool_gather_wgsl(max_m: u32) -> Result<String> {
    flm_ops::shader::gather_qmm_small_m::Params::builder()
        .scalar(flm_ops::shader::gather_qmm_small_m::Scalar::F32)
        .workgroup_size(WORKGROUP_SIZE_64)
        .quant_group_size(QUANT_GROUP_SIZE_32)
        .max_m(max_m)
        .use_q8_1_activation(false)
        .has_packed_dot4(false)
        .with_slot_pool(true)
        .build()
        .expand()
        .map_err(|e| flm_common::Error::Compute(format!("{ERR_EXPAND_GATHER_QMM}: {e}")))
}

fn setup_vulkan_tiny_model() -> Result<(Arc<Context>, ModelConfig, Model)> {
    let raw_ctx = Context::new()
        .map_err(|e| flm_common::Error::Compute(format!("{ERR_VULKAN_CONTEXT}: {e}")))?;
    let vulkan_ctx = Arc::new(raw_ctx);
    let cloned_ctx: Arc<Context> = Arc::clone(&vulkan_ctx);
    let compute_dev: Arc<dyn ComputeDevice> = cloned_ctx;
    let spec = TinyModelSpec {
        num_layers: TEST_NUM_LAYERS,
        num_experts: TEST_NUM_EXPERTS,
        hidden_size: TEST_HIDDEN_SIZE,
        intermediate_size: TEST_INTERMEDIATE_SIZE,
        group_size: TEST_GROUP_SIZE,
        vocab_size: TEST_VOCAB_SIZE,
    };
    let mut config = ModelConfig::from_json_str(&spec.config_json_string())?;
    config.max_position_embeddings = TEST_MAX_POSITION_EMBEDDINGS;
    let model = flm_engine::state_machine::drivers::build_seeded_random_model(
        compute_dev,
        &config,
        TEST_MODEL_SEED,
    );
    Ok((vulkan_ctx, config, model))
}

#[test]
fn test_vulkan_compile_memoizes_by_kernel_cache_key() -> Result<()> {
    let ctx = Context::new()
        .map_err(|e| flm_common::Error::Compute(format!("{ERR_VULKAN_CONTEXT}: {e}")))?;
    let expanded_m8 = expand_slot_pool_gather_wgsl(TILE_M_8)?;
    let spec_m8 = KernelSpec {
        id: ID_GATHER_QMM_SMALL_M,
        entry_point: GATHER_QMM_SMALL_M_ENTRY,
        source: KernelSource::Wgsl {
            source: &expanded_m8,
            template: None,
        },
    };

    let key_m8 = KernelCacheKey::from_spec(&spec_m8)
        .map_err(|e| flm_common::Error::Compute(format!("{ERR_CACHE_KEY_FROM_SPEC}: {e}")))?;
    let key_m8_repeat = KernelCacheKey::from_spec(&spec_m8)
        .map_err(|e| flm_common::Error::Compute(format!("{ERR_CACHE_KEY_FROM_SPEC}: {e}")))?;
    assert_eq!(
        key_m8, key_m8_repeat,
        "Identical KernelSpecs must produce identical KernelCacheKeys"
    );
    assert_eq!(key_m8.template_id, ID_GATHER_QMM_SMALL_M);
    assert_eq!(key_m8.entry_point, GATHER_QMM_SMALL_M_ENTRY);
    assert_eq!(
        key_m8.workgroup_size,
        [WORKGROUP_SIZE_64, WORKGROUP_UNIT_AXIS, WORKGROUP_UNIT_AXIS]
    );
    assert_ne!(key_m8.expanded_source_hash, 0);

    let key_with_spec_a = key_m8
        .clone()
        .with_specialization_constants(vec![(SPEC_CONST_ID_0, SPEC_CONST_BYTES_A.to_vec())]);
    let key_with_spec_b = key_m8
        .clone()
        .with_specialization_constants(vec![(SPEC_CONST_ID_0, SPEC_CONST_BYTES_B.to_vec())]);
    assert_ne!(
        key_with_spec_a, key_with_spec_b,
        "Different specialization constants must produce distinct KernelCacheKeys"
    );

    let key_alt_wg = key_m8.clone().with_workgroup_size([
        WORKGROUP_SIZE_64,
        WORKGROUP_SIZE_64,
        WORKGROUP_UNIT_AXIS,
    ]);
    assert_ne!(
        key_m8, key_alt_wg,
        "Different workgroup sizes must produce distinct KernelCacheKeys"
    );

    let spec_alt_id = KernelSpec {
        id: ALT_KERNEL_ID,
        entry_point: GATHER_QMM_SMALL_M_ENTRY,
        source: KernelSource::Wgsl {
            source: &expanded_m8,
            template: None,
        },
    };
    let key_alt_id = KernelCacheKey::from_spec(&spec_alt_id)
        .map_err(|e| flm_common::Error::Compute(format!("{ERR_CACHE_KEY_FROM_SPEC}: {e}")))?;
    assert_ne!(
        key_m8, key_alt_id,
        "Different template IDs must produce distinct KernelCacheKeys"
    );

    assert!(
        !ctx.contains_cached_kernel(&key_m8),
        "KernelCacheKey must not be present before first compile"
    );
    let baseline_compiles = ctx.pipeline_compile_count();
    let baseline_misses = ctx.kernel_cache_misses();
    let baseline_hits = ctx.kernel_cache_hits();

    let first_kernel = ComputeDevice::compile(&ctx, &spec_m8)
        .map_err(|e| flm_common::Error::Compute(format!("{ERR_COMPILE_KERNEL}: {e}")))?;
    assert!(
        ctx.contains_cached_kernel(&key_m8),
        "KernelCacheKey must be present in Context cache after first compile"
    );
    assert_eq!(
        ctx.pipeline_compile_count()
            .saturating_sub(baseline_compiles),
        EXPECTED_SINGLE_COMPILE,
        "First compile must compile exactly 1 Vulkan pipeline"
    );
    assert_eq!(
        ctx.kernel_cache_misses().saturating_sub(baseline_misses),
        EXPECTED_SINGLE_COMPILE,
        "First compile must record 1 cache miss"
    );
    assert_eq!(
        ctx.kernel_cache_hits().saturating_sub(baseline_hits),
        EXPECTED_ZERO_COMPILES,
        "First compile must record 0 cache hits"
    );

    let compiles_after_first = ctx.pipeline_compile_count();
    let misses_after_first = ctx.kernel_cache_misses();
    for _ in 0..SUB_CHUNK_COUNT {
        let cached_kernel = ComputeDevice::compile(&ctx, &spec_m8)
            .map_err(|e| flm_common::Error::Compute(format!("{ERR_COMPILE_KERNEL}: {e}")))?;
        assert!(
            Arc::ptr_eq(&first_kernel, &cached_kernel),
            "Repeatedly compiling identical KernelSpec must return the memoized Arc<dyn ComputeKernel>"
        );
    }

    let additional_compiles = ctx
        .pipeline_compile_count()
        .saturating_sub(compiles_after_first);
    let additional_misses = ctx.kernel_cache_misses().saturating_sub(misses_after_first);
    let hits_delta = ctx.kernel_cache_hits().saturating_sub(baseline_hits);
    assert_eq!(
        additional_compiles, EXPECTED_ZERO_COMPILES,
        "Repeated compiles of identical KernelSpec must add 0 pipeline compiles (got {additional_compiles})"
    );
    assert_eq!(
        additional_misses, EXPECTED_ZERO_COMPILES,
        "Repeated compiles of identical KernelSpec must add 0 cache misses (got {additional_misses})"
    );
    assert_eq!(
        hits_delta, SUB_CHUNK_COUNT,
        "Repeated compiles must increment kernel_cache_hits by {SUB_CHUNK_COUNT} (got {hits_delta})"
    );

    // Distinct specialization (TILE_M_16) must miss once and then hit
    let expanded_m16 = expand_slot_pool_gather_wgsl(TILE_M_16)?;
    let spec_m16 = KernelSpec {
        id: ID_GATHER_QMM_SMALL_M,
        entry_point: GATHER_QMM_SMALL_M_ENTRY,
        source: KernelSource::Wgsl {
            source: &expanded_m16,
            template: None,
        },
    };
    let key_m16 = KernelCacheKey::from_spec(&spec_m16)
        .map_err(|e| flm_common::Error::Compute(format!("{ERR_CACHE_KEY_FROM_SPEC}: {e}")))?;
    assert_ne!(
        key_m8, key_m16,
        "Different expanded shader sources must produce distinct KernelCacheKeys"
    );
    let kernel_m16_first = ComputeDevice::compile(&ctx, &spec_m16)
        .map_err(|e| flm_common::Error::Compute(format!("{ERR_COMPILE_KERNEL}: {e}")))?;
    assert_eq!(
        ctx.pipeline_compile_count()
            .saturating_sub(compiles_after_first),
        EXPECTED_SINGLE_COMPILE,
        "Distinct specialization must compile exactly 1 new pipeline"
    );
    let kernel_m16_second = ComputeDevice::compile(&ctx, &spec_m16)
        .map_err(|e| flm_common::Error::Compute(format!("{ERR_COMPILE_KERNEL}: {e}")))?;
    assert!(Arc::ptr_eq(&kernel_m16_first, &kernel_m16_second));
    assert_eq!(
        ctx.pipeline_compile_count()
            .saturating_sub(compiles_after_first),
        EXPECTED_SINGLE_COMPILE,
        "Second compile of distinct specialization must add 0 pipelines"
    );

    Ok(())
}

#[test]
fn test_1024_token_prefill_in_256_token_subchunks_adds_zero_compiles_after_first_subchunk()
-> Result<()> {
    reset_pipeline_compiles_total();
    let (vulkan_ctx, config, model) = setup_vulkan_tiny_model()?;
    let chunk_size = PrefillChunkSize::new(SUB_CHUNK_TOKENS)?;

    let prompt_tokens: Vec<u32> = (0..TOTAL_PREFILL_TOKENS)
        .map(|i| {
            let rem = i % TOKEN_ID_MODULUS;
            match u32::try_from(rem) {
                Ok(v) => v + TOKEN_ID_OFFSET,
                Err(_overflow) => TOKEN_ID_OFFSET,
            }
        })
        .collect();

    let mut state = SessionState::for_model(&model);
    state.is_fully_resident = true;
    let mut logits = vec![0.0_f32; config.vocab_size];

    let mut compiles_after_first_subchunk = 0usize;
    let mut misses_after_first_subchunk = 0usize;
    let mut global_compiles_after_first_subchunk = 0u64;

    for chunk_idx in 0..SUB_CHUNK_COUNT {
        let start = chunk_idx * SUB_CHUNK_TOKENS;
        let end = start + SUB_CHUNK_TOKENS;
        let sub_chunk = prompt_tokens
            .get(start..end)
            .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_BOUNDS.to_owned()))?;

        if chunk_idx + 1 < SUB_CHUNK_COUNT {
            prefill_intermediate_chunk(&model, sub_chunk, &mut state, Some(chunk_size))?;
        } else {
            prefill(&model, sub_chunk, &mut state, Some(chunk_size), &mut logits)?;
        }

        if chunk_idx == FIRST_SUB_CHUNK_INDEX {
            compiles_after_first_subchunk = vulkan_ctx.pipeline_compile_count();
            misses_after_first_subchunk = vulkan_ctx.kernel_cache_misses();
            global_compiles_after_first_subchunk = pipeline_compiles_total();
            assert!(
                compiles_after_first_subchunk > EXPECTED_ZERO_COMPILES,
                "First 256-token sub-chunk must compile initial pipelines (got {compiles_after_first_subchunk})"
            );
        } else {
            let current_compiles = vulkan_ctx.pipeline_compile_count();
            let compile_delta = current_compiles.saturating_sub(compiles_after_first_subchunk);
            let current_misses = vulkan_ctx.kernel_cache_misses();
            let miss_delta = current_misses.saturating_sub(misses_after_first_subchunk);
            let current_global = pipeline_compiles_total();
            let global_delta = current_global.saturating_sub(global_compiles_after_first_subchunk);

            assert_eq!(
                compile_delta, EXPECTED_ZERO_COMPILES,
                "Sub-chunk {chunk_idx} ({start}..{end}) must add 0 pipeline compiles after sub-chunk 0 (after sub-chunk 0: {compiles_after_first_subchunk}, after sub-chunk {chunk_idx}: {current_compiles}, delta: {compile_delta})"
            );
            assert_eq!(
                miss_delta, EXPECTED_ZERO_COMPILES,
                "Sub-chunk {chunk_idx} ({start}..{end}) must add 0 kernel cache misses after sub-chunk 0 (delta: {miss_delta})"
            );
            assert_eq!(
                global_delta, EXPECTED_ZERO_COMPILES as u64,
                "Sub-chunk {chunk_idx} ({start}..{end}) must add 0 global pipeline compiles after sub-chunk 0 (delta: {global_delta})"
            );
        }
    }

    assert_eq!(state.step, TOTAL_PREFILL_TOKENS);
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "All output logits after 1,024-token chunked prefill must be finite"
    );

    // Also verify across 4 warm sub-chunks that total compile delta is 0 (and equals SUB_CHUNK_COUNT = 4 if cache is bypassed)
    let mut second_state = SessionState::for_model(&model);
    second_state.is_fully_resident = true;
    let baseline_warm_compiles = vulkan_ctx.pipeline_compile_count();
    let driver = ChunkedPrefill::new(chunk_size);
    for chunk_idx in 0..SUB_CHUNK_COUNT {
        let start = chunk_idx * SUB_CHUNK_TOKENS;
        let end = start + SUB_CHUNK_TOKENS;
        let sub_chunk = prompt_tokens
            .get(start..end)
            .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_BOUNDS.to_owned()))?;
        driver.run_gpu_batched_intermediate(&model, sub_chunk, &mut second_state)?;
    }
    let warm_compile_delta = vulkan_ctx
        .pipeline_compile_count()
        .saturating_sub(baseline_warm_compiles);
    assert_eq!(
        warm_compile_delta, EXPECTED_ZERO_COMPILES,
        "4 sub-chunks of 256 tokens after warmup must add 0 compiles (got delta {warm_compile_delta}, expected 0 vs {SUB_CHUNK_COUNT} when uncached)"
    );

    Ok(())
}
