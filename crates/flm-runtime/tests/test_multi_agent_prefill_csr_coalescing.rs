// verification-level: V5
//! Acceptance test for L83.A.6: Multi-Agent Prefill CSR Coalescing, `ChunkedPrefillPolicy`,
//!
//! and fail-closed `Runtime::from_engine`.
#![forbid(unsafe_code)]
#![cfg(test)]

use std::{sync::Arc, time::Duration};

use flm_engine::{Engine, prefill::chunked::ChunkedPrefill};
use flm_model::ModelConfig;
use flm_runtime::{ChunkedPrefillPolicy, RadixKvCache, Runtime, RuntimeError};
use flm_tokenizer::BpeTokenizer;

const TEST_CHUNK_TOKENS: usize = 64;
const TEST_MAX_TBT_MS: u64 = 50;
const TEST_BURST_CAPACITY: usize = 4;
const TEST_TOP_K: usize = 4;
const TEST_NUM_EXPERTS: usize = 12;
const TEST_SLOT_HEAD_COUNT: usize = 4;
const EXPECTED_NAIVE_LOADS: usize = 16;
const EXPECTED_UNIQUE_LOADS: usize = 8;

#[test]
fn test_multi_agent_prefill_csr_coalescing_under_policy() {
    let policy =
        ChunkedPrefillPolicy::new(TEST_CHUNK_TOKENS, Duration::from_millis(TEST_MAX_TBT_MS));
    assert_eq!(policy.prefill_chunk_tokens, TEST_CHUNK_TOKENS);
    assert_eq!(
        policy.max_time_between_tokens,
        Duration::from_millis(TEST_MAX_TBT_MS)
    );

    // 4 concurrent subagent prefill requests with shared prefix and overlapping MoE expert routes
    let shared_prefix = vec![101u32, 102, 103, 104];
    let suffixes: [&[u32]; TEST_BURST_CAPACITY] =
        [&[201, 202], &[203, 204], &[205, 206], &[207, 208]];
    let conv_state = vec![0.0f32; TEST_SLOT_HEAD_COUNT];
    let s_state = vec![0.0f32; TEST_SLOT_HEAD_COUNT];
    let mut radix_cache = RadixKvCache::new();
    let leases =
        radix_cache.fork_subagent_sessions(&shared_prefix, &suffixes, &conv_state, &s_state);
    assert_eq!(leases.len(), TEST_BURST_CAPACITY);
    assert_eq!(radix_cache.duplicate_page_allocations(), 0);

    let routed_experts: [[u32; TEST_TOP_K]; TEST_BURST_CAPACITY] =
        [[1, 3, 5, 7], [3, 5, 8, 9], [1, 5, 7, 10], [3, 7, 9, 11]];
    let top_k_indices: Vec<u32> = routed_experts.iter().flatten().copied().collect();
    let csr_buckets = ChunkedPrefill::build_csr_expert_buckets(
        &top_k_indices,
        TEST_BURST_CAPACITY,
        TEST_TOP_K,
        TEST_NUM_EXPERTS,
    );

    // Naive sum of 4 requests each with 4 experts = 16
    assert_eq!(top_k_indices.len(), EXPECTED_NAIVE_LOADS);

    // Overlapping experts: union of {1, 3, 5, 7}, {3, 5, 8, 9}, {1, 5, 7, 10}, {3, 7, 9, 11}
    // Unique experts: {1, 3, 5, 7, 8, 9, 10, 11} = 8
    let coalesced_unique_expert_loads = csr_buckets.active_expert_count();
    assert_eq!(coalesced_unique_expert_loads, EXPECTED_UNIQUE_LOADS);

    // Core acceptance criteria: coalesced unique expert loads < total naive expert loads
    assert!(
        coalesced_unique_expert_loads < EXPECTED_NAIVE_LOADS,
        "CsrExpertBuckets must share expert loads across concurrent subagents"
    );

    // Verify CsrExpertBuckets correctly grouped contiguous slots for shared expert 5
    // Expert 5 is needed by agent 0, agent 1, and agent 2
    let exp_5_len = csr_buckets.offsets[6] - csr_buckets.offsets[5];
    assert_eq!(
        exp_5_len, 3,
        "Expert 5 must be shared by exactly 3 subagent streams"
    );

    // Verify bucket offsets are monotonic
    for window in csr_buckets.offsets.windows(2) {
        if let [curr, next] = *window {
            assert!(curr <= next, "CSR bucket offsets must be non-decreasing");
        }
    }
}

const TEST_MODEL_NUM_LAYERS: usize = 1;
const TEST_MODEL_NUM_EXPERTS: usize = 8;
const TEST_MODEL_HIDDEN_SIZE: usize = 64;
const TEST_MODEL_INTERMEDIATE_SIZE: usize = 128;
const TEST_MODEL_GROUP_SIZE: usize = 64;
const TEST_MODEL_VOCAB_SIZE: usize = 1024;
const IMPOSSIBLE_HIDDEN_SIZE_FOR_PLAN_SHORTFALL: usize = 5_000_000_000;

#[test]
fn test_runtime_from_engine_fails_closed_on_plan_error() {
    let ctx_raw = match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => ctx,
        Err(err) => {
            tracing::warn!(error = %err, "Failed to create Vulkan context for plan error test");
            assert!(
                !flm_testkit::gpu::require_gpu_env(),
                "Vulkan compute context is required but failed to initialize: {err}"
            );
            flm_testkit::gpu::warn_no_gpu();
            return;
        }
    };
    let ctx: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(ctx_raw);

    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: TEST_MODEL_NUM_LAYERS,
        num_experts: TEST_MODEL_NUM_EXPERTS,
        hidden_size: TEST_MODEL_HIDDEN_SIZE,
        intermediate_size: TEST_MODEL_INTERMEDIATE_SIZE,
        group_size: TEST_MODEL_GROUP_SIZE,
        vocab_size: TEST_MODEL_VOCAB_SIZE,
    };
    let json_str = spec.config_json_string();
    let config = ModelConfig::from_json_str(&json_str).expect("Valid baseline test config");

    let tokenizer = Arc::new(BpeTokenizer::dummy());
    let mut dummy_engine = Engine::with_dummy(Arc::clone(&ctx), &config, tokenizer)
        .expect("Engine creation must succeed");

    // Intentionally corrupt config and canonical ModelSpec on the already-allocated tiny model
    // (~10 TiB memory floor without usize/u64 wrapping, allocating zero multi-GB buffers) so
    // Engine::derive_execution_plan deterministically returns Err(Error::PlanShortfall).
    let mut corrupted_config = config;
    corrupted_config.hidden_size = IMPOSSIBLE_HIDDEN_SIZE_FOR_PLAN_SHORTFALL;
    let corrupted_spec = corrupted_config.to_spec();
    let mut corrupted_model = dummy_engine.model.rebind_context(Arc::clone(&ctx));
    corrupted_model.config = corrupted_config;
    dummy_engine.model = Arc::new(corrupted_model.with_spec(corrupted_spec));

    let engine = Arc::new(dummy_engine);

    // Runtime::from_engine must fail closed and return Err, NEVER falling back to RuntimeOptions::default
    let runtime_res = Runtime::from_engine(engine);
    match runtime_res {
        Err(RuntimeError::Internal(ref msg)) => {
            assert!(
                msg.contains("Failed to derive execution plan"),
                "Error message must indicate plan derivation failure, got: {msg}"
            );
        }
        Ok(_) => {
            panic!("Runtime::from_engine must fail closed on plan errors, but succeeded!");
        }
        Err(other) => {
            panic!("Expected RuntimeError::Internal, got: {other:?}");
        }
    }
}
