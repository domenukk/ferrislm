// verification-level: V5
//! Integration tests for speculative decoding, verification, prompt lookup drafter,
//! and bit-identical output guarantees (`docs/design/numerics_and_quant.md` §6.10, TODO L24.6–L24.9).
#![cfg(test)]

use std::{path::PathBuf, sync::Arc};

use flm_engine::{
    Drafter, Engine, PromptLookupDrafter, SpeculativeMetrics, SpeculativeOptions,
    compute_expert_union_ratio,
};
use flm_model::ModelConfig;
use flm_tokenizer::BpeTokenizer;

const TEST_VOCAB_SIZE: usize = 256;

fn test_model_config() -> flm_common::Result<ModelConfig> {
    let config_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/edge0-8b/config.json");
    let mut config = ModelConfig::from_file(&config_path)?;
    config.num_hidden_layers = 3;
    config.num_experts = 8;
    config.vocab_size = TEST_VOCAB_SIZE;
    config.intermediate_size = 512;
    Ok(config)
}

fn get_shared_engine() -> Option<Arc<Engine>> {
    static SHARED_ENGINE: std::sync::OnceLock<Option<Arc<Engine>>> = std::sync::OnceLock::new();
    SHARED_ENGINE
        .get_or_init(|| {
            let context: Arc<dyn gpu_compute::ComputeDevice> =
                match gpu_compute::vulkan::Context::new() {
                    Ok(ctx) => Arc::new(ctx),
                    Err(err) => {
                        tracing::warn!(
                            "skipping GPU tests: gpu_compute::vulkan::Context::new failed: {err}"
                        );
                        return None;
                    }
                };
            let config = match test_model_config() {
                Ok(cfg) => cfg,
                Err(err) => {
                    tracing::warn!("skipping: test_model_config failed: {err}");
                    return None;
                }
            };
            let tokenizer = Arc::new(BpeTokenizer::dummy());
            match Engine::with_dummy(context, &config, tokenizer) {
                Ok(engine) => Some(Arc::new(engine)),
                Err(err) => {
                    tracing::warn!("skipping: Engine::with_dummy failed: {err}");
                    None
                }
            }
        })
        .clone()
}

#[test]
fn test_prompt_lookup_drafter_empty_and_bounds() {
    let mut drafter = PromptLookupDrafter::default();
    assert_eq!(drafter.draft(&[], 4).len(), 0);
    assert_eq!(drafter.draft(&[1, 2, 3], 0).len(), 0);

    drafter.reset();
    assert_eq!(drafter.max_n, 4);
    assert_eq!(drafter.min_n, 1);
}

#[test]
fn test_prompt_lookup_drafter_matching() {
    let mut drafter = PromptLookupDrafter::new(3, 1);

    // Sequence with repeated 3-gram: [10, 20, 30, 40, 50, 60, 10, 20, 30]
    // After [10, 20, 30], continuation was [40, 50, 60].
    let history = vec![10, 20, 30, 40, 50, 60, 10, 20, 30];
    let result_tokens = drafter.draft(&history, 3);
    assert_eq!(result_tokens, vec![40, 50, 60]);

    // Requesting fewer tokens than continuation length
    let drafted_short = drafter.draft(&history, 2);
    assert_eq!(drafted_short, vec![40, 50]);

    // Fallback to smaller n-gram when 3-gram doesn't match
    let history_2gram = vec![10, 20, 99, 10, 20];
    let drafted_2gram = drafter.draft(&history_2gram, 1);
    assert_eq!(drafted_2gram, vec![99]);

    // No match
    let history_no_match = vec![1, 2, 3, 4, 5];
    assert_eq!(drafter.draft(&history_no_match, 4).len(), 0);
}

#[test]
fn test_speculative_metrics_and_memory_traffic() {
    let mut metrics = SpeculativeMetrics::default();
    assert!((metrics.mean_acceptance_a() - 1.0).abs() < f64::EPSILON);
    assert!((metrics.mean_expert_union_ratio_r() - 1.0).abs() < f64::EPSILON);

    // Record round with K=4, A=2.5, r=1.5
    metrics.record_round(4, 2, Some(1.5));
    metrics.record_round(4, 3, Some(1.5));
    assert_eq!(metrics.speculative_rounds, 2);
    assert_eq!(metrics.draft_tokens_total, 8);
    assert_eq!(metrics.accepted_tokens_total, 5);
    assert!((metrics.mean_acceptance_a() - 2.5).abs() < f64::EPSILON);
    assert!((metrics.mean_expert_union_ratio_r() - 1.5).abs() < f64::EPSILON);

    // Table docs/design/numerics_and_quant.md §6.10.1: K=4, A=2.5, r=1.5 => (296.1 + 258.8 * 1.5) / 2.5 = 273.72 MiB/token
    let traffic = metrics.mib_per_accepted_token();
    assert!((traffic - 273.72).abs() < 1e-2);
}

#[test]
fn test_expert_union_ratio_calculation() {
    // 2 layers, top_k = 8
    // Layer 0 routes: [0, 1, 2, 3, 4, 5, 6, 7] (8 unique / 8 = 1.0)
    // Layer 1 routes: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] (12 unique / 8 = 1.5)
    // Average r = (1.0 + 1.5) / 2 = 1.25
    let routes = vec![
        vec![0, 1, 2, 3, 4, 5, 6, 7],
        vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    ];
    let r = compute_expert_union_ratio(&routes, 8);
    assert!((r - 1.25).abs() < 1e-6);

    assert!((compute_expert_union_ratio(&[], 8) - 1.0).abs() < f64::EPSILON);
    assert!((compute_expert_union_ratio(&[vec![1, 2]], 0) - 1.0).abs() < f64::EPSILON);
}

#[test]
fn test_greedy_speculative_bit_identical_to_serial() {
    let Some(engine) = get_shared_engine() else {
        tracing::warn!("Vulkan context unavailable; skipping GPU engine test");
        return;
    };

    let prompt_tokens = vec![5, 12, 42, 100, 5, 12];
    let gen_len = 8;

    // 1. Run standard serial greedy decode
    let mut serial_gen = engine
        .generator(&prompt_tokens, None, Some(gen_len), None, true)
        .expect("Failed to create serial generator");
    let mut serial_tokens = Vec::new();
    for res in serial_gen.by_ref() {
        serial_tokens.push(res.expect("Serial token step"));
    }

    assert_eq!(
        serial_tokens.len(),
        gen_len,
        "Serial generation must produce requested token count"
    );

    // 2. Run speculative greedy decode with PromptLookupDrafter
    let drafter = Box::new(PromptLookupDrafter::default());
    let spec_options = SpeculativeOptions {
        max_tokens: Some(gen_len),
        greedy: true,
        ..Default::default()
    };
    let mut spec_gen = engine
        .speculative_generator(&prompt_tokens, drafter, 4, spec_options)
        .expect("Failed to create speculative generator");

    let mut spec_tokens = Vec::new();
    for res in spec_gen.by_ref() {
        spec_tokens.push(res.expect("Speculative token step"));
    }

    assert_eq!(
        spec_tokens.len(),
        gen_len,
        "Speculative generation must produce requested token count"
    );

    // docs/design/numerics_and_quant.md §6.10.4: Greedy speculative decoding is bit-identical to greedy serial decoding
    assert_eq!(
        serial_tokens, spec_tokens,
        "Greedy speculative decoding MUST be bit-identical to greedy serial decoding"
    );

    let metrics = spec_gen.metrics();
    assert!(
        metrics.speculative_rounds > 0,
        "Speculative rounds must be recorded"
    );
}

#[derive(Debug)]
struct MockInjectingDrafter {
    candidate_pool: Vec<u32>,
}

impl Drafter for MockInjectingDrafter {
    fn draft(&mut self, _history: &[u32], max_k: usize) -> Vec<u32> {
        let count = self.candidate_pool.len().min(max_k);
        self.candidate_pool
            .get(..count)
            .map_or_else(Vec::new, <[u32]>::to_vec)
    }

    fn reset(&mut self) {}
}

#[test]
fn test_deferred_commit_with_mixed_draft_rejection() {
    let Some(engine) = get_shared_engine() else {
        tracing::warn!("Vulkan context unavailable; skipping GPU engine test");
        return;
    };

    let prompt_tokens = vec![1, 2, 3];
    let gen_len = 6;

    // Get ground-truth serial greedy tokens
    let mut serial_gen = engine
        .generator(&prompt_tokens, None, Some(gen_len), None, true)
        .expect("Serial generator");
    let serial_tokens: Vec<u32> = serial_gen.by_ref().map(|r| r.expect("token")).collect();

    // Mock drafter that injects wrong tokens (to test rejection and deferred commit)
    let bogus_token =
        serial_tokens[1].wrapping_add(1) % u32::try_from(TEST_VOCAB_SIZE).expect("vocab fits u32");
    let mock_drafter = Box::new(MockInjectingDrafter {
        // First draft is correct, second is intentionally bogus but within vocabulary bounds
        candidate_pool: vec![serial_tokens[0], bogus_token],
    });

    let spec_options = SpeculativeOptions {
        max_tokens: Some(gen_len),
        greedy: true,
        ..Default::default()
    };
    let mut spec_gen = engine
        .speculative_generator(&prompt_tokens, mock_drafter, 2, spec_options)
        .expect("Speculative generator with mock");

    let spec_tokens: Vec<u32> = spec_gen.by_ref().map(|r| r.expect("token")).collect();

    // Verification of bit-identity even when drafts are rejected
    assert_eq!(
        serial_tokens, spec_tokens,
        "Deferred commit must preserve exact bit-identity under draft rejections"
    );
}
