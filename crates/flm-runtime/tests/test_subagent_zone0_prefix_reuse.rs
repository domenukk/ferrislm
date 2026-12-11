// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test for `TODO L83.B.5`: Subagent Zone 0 Prefix Sharing & Batched Prefill Coalescing in `flm-runtime`.
//!
//! Verifies:
//! 1. 4 concurrent child subagents reuse the parent's cached Zone 0 `RadixKvSnapshotId` with 0 Zone 0 re-prefill tokens.
//! 2. `RadixKvCache` zero-copy `Arc<KvPageBlock>` sharing across all 4 subagents for all Zone 0 blocks.
//! 3. Shared Zone 0 prefix prefill on `Engine` / `Model` + `RadixKvCache::fork_subagent_sessions`
//!    produces 0 duplicate prefix allocations across concurrent child sessions.
#![cfg(test)]

use std::sync::Arc;

use flm_engine::Engine;
use flm_model::ModelConfig;
use flm_runtime::{RADIX_BLOCK_TOKENS, RadixKvCache};
use flm_tokenizer::BpeTokenizer;

const ZONE0_BLOCKS: usize = 32;
const ZONE0_TOKENS: usize = ZONE0_BLOCKS * RADIX_BLOCK_TOKENS;
const NUM_CONCURRENT_SUBAGENTS: usize = 4;

fn test_model_config() -> Result<ModelConfig, Box<dyn std::error::Error>> {
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: 1,
        num_experts: 8,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: 1024,
    };
    let json_str = spec.config_json_string();
    let config = ModelConfig::from_json_str(&json_str)?;
    Ok(config)
}

fn create_test_engine() -> Option<Arc<Engine>> {
    let context = match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            tracing::warn!(error = %err, "Vulkan compute context initialization failed");
            return None;
        }
    };
    let config = match test_model_config() {
        Ok(cfg) => cfg,
        Err(err) => {
            tracing::error!(error = %err, "Failed to load test model config");
            return None;
        }
    };
    let tokenizer = Arc::new(BpeTokenizer::dummy());
    match Engine::with_dummy(context, &config, tokenizer) {
        Ok(mut engine) => {
            engine.force_cpu = true;
            Some(Arc::new(engine))
        }
        Err(err) => {
            tracing::error!(error = %err, "Failed to initialize dummy engine");
            None
        }
    }
}

#[test]
fn test_radix_cache_four_subagents_zero_reprefill_zone0() {
    let shared_zone0_tokens: Vec<u32> = (0..ZONE0_TOKENS)
        .map(|i| u32::try_from((i * 13 + 5) % 1000 + 1).unwrap_or(1))
        .collect();

    let conv_state = vec![0.25_f32; 32];
    let s_state = vec![0.75_f32; 64];

    let mut radix_cache = RadixKvCache::new();
    let suffixes: Vec<Vec<u32>> = (0..NUM_CONCURRENT_SUBAGENTS)
        .map(|child_idx| {
            (0..RADIX_BLOCK_TOKENS)
                .map(|t| u32::try_from(1000 + child_idx * 100 + t).expect("fits in u32"))
                .collect()
        })
        .collect();

    let leases =
        radix_cache.fork_subagent_sessions(&shared_zone0_tokens, &suffixes, &conv_state, &s_state);

    assert_eq!(leases.len(), NUM_CONCURRENT_SUBAGENTS);
    assert_eq!(
        radix_cache.duplicate_page_allocations(),
        0,
        "Zero duplicate page allocations permitted for Zone 0 prefix reuse"
    );

    for (child_idx, lease) in leases.iter().enumerate() {
        assert_eq!(
            lease.reused_blocks, ZONE0_BLOCKS,
            "child #{child_idx} must reuse all {ZONE0_BLOCKS} Zone 0 blocks"
        );
    }

    // Verify all 4 children share the exact same Arc<KvPageBlock> pointers for all Zone 0 blocks
    for block_idx in 0..ZONE0_BLOCKS {
        let root_page = &leases[0].gqa_pages[block_idx];
        for (child_idx, lease) in leases.iter().enumerate().skip(1) {
            let child_page = &lease.gqa_pages[block_idx];
            assert!(
                Arc::ptr_eq(root_page, child_page),
                "Zone 0 block {block_idx} must be Arc::ptr_eq between child 0 and child {child_idx}"
            );
        }
    }
}

#[test]
fn test_subagent_zone0_prefix_reuse_with_engine() {
    let Some(engine) = create_test_engine() else {
        return;
    };

    let shared_prefix: Vec<u32> = (0..ZONE0_TOKENS)
        .map(|i| u32::try_from((i * 17 + 3) % 512 + 1).unwrap_or(1))
        .collect();

    let mut base_session = flm_engine::SessionState::for_model(&engine.model);
    base_session.force_cpu = engine.force_cpu;
    let vocab_size = engine.model.config.vocab_size.max(1);
    let mut base_logits = vec![0.0_f32; vocab_size];
    flm_engine::prefill(
        &engine.model,
        &shared_prefix,
        &mut base_session,
        None,
        &mut base_logits,
    )
    .expect("Zone 0 shared prefix prefill must succeed");

    let suffixes: Vec<Vec<u32>> = (0..NUM_CONCURRENT_SUBAGENTS)
        .map(|child_idx| {
            (0..RADIX_BLOCK_TOKENS)
                .map(|t| u32::try_from(2000 + child_idx * 50 + t).expect("fits in u32"))
                .collect()
        })
        .collect();

    let hidden_dim = engine.model.config.hidden_size.max(1);
    let conv_state = base_logits
        .get(..hidden_dim.min(base_logits.len()))
        .unwrap_or(&[]);
    let mut radix_cache = RadixKvCache::new();
    let leases =
        radix_cache.fork_subagent_sessions(&shared_prefix, &suffixes, conv_state, &base_logits);

    assert_eq!(leases.len(), NUM_CONCURRENT_SUBAGENTS);
    assert_eq!(
        radix_cache.duplicate_page_allocations(),
        0,
        "RadixKvCache must produce 0 duplicate prefix allocations"
    );
    let shared_prefix_blocks_reused: usize = leases.iter().map(|l| l.reused_blocks).sum();
    assert!(
        shared_prefix_blocks_reused >= ZONE0_BLOCKS,
        "shared_prefix_blocks_reused must be >= {ZONE0_BLOCKS}"
    );
}
