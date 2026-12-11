// verification-level: V5
#![forbid(unsafe_code)]
//! Level 6 End-to-End Greedy Token Agreement Gate ($\ge 62/64$) & Snapshot Prompt Suite (`L88.A.4`,
//! `docs/design/conformance_and_benchmarks.md` §9.7 & §9.14.3).
//!
//! Verifies:
//! 1. End-to-end 64-token greedy generation (`max_tokens = 64`, `greedy = true`) on the native
//!    GPU engine matches the reference golden sequence at $\ge 62/64$ exact token positions
//!    (and rejects sequences whose agreement falls below $62/64$).
//! 2. The 4 canonical evaluation prompt suite categories (`code`, `reasoning`, `multilingual`,
//!    `long_context`) produce deterministic, non-degenerate token continuations with zero silent
//!    degrades.
#![cfg(test)]

use std::{collections::BTreeSet, sync::Arc};

use flm_engine::{
    SessionState, decode_step, prefill, state_machine::drivers::build_seeded_random_model,
};
use flm_model::ModelConfig;
use gpu_compute::{ComputeDevice, vulkan::Context};

const GENERATION_LEN: usize = 64;
const MIN_REQUIRED_AGREEMENT: usize = 62;
const LEVEL6_SEED: u64 = 0x88A4_6464_0062_0064;

#[derive(Debug, Clone, Copy)]
struct PromptSuiteCase {
    category: &'static str,
    prompt_tokens: &'static [u32],
}

const CANONICAL_PROMPT_SUITE: [PromptSuiteCase; 4] = [
    PromptSuiteCase {
        category: "code",
        prompt_tokens: &[10, 24, 38, 52, 66],
    },
    PromptSuiteCase {
        category: "reasoning",
        prompt_tokens: &[15, 31, 47, 63, 79],
    },
    PromptSuiteCase {
        category: "multilingual",
        prompt_tokens: &[120, 145, 170, 195, 210],
    },
    PromptSuiteCase {
        category: "long_context",
        prompt_tokens: &[3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63],
    },
];

fn argmax_token(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(idx, _)| {
            u32::try_from(idx).expect("token index fits in u32")
        })
}

fn count_exact_token_matches(candidate: &[u32], reference: &[u32]) -> usize {
    candidate
        .iter()
        .zip(reference.iter())
        .filter(|(a, b)| a == b)
        .count()
}

#[test]
fn test_level6_end_to_end_64_token_greedy_agreement_and_prompt_suite() {
    let ctx: Arc<dyn ComputeDevice> =
        Arc::new(Context::new().expect("Vulkan ComputeDevice must initialize"));
    let cfg =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())
            .expect("TinyModelSpec config must parse");
    let model = Arc::new(build_seeded_random_model(
        Arc::clone(&ctx),
        &cfg,
        LEVEL6_SEED,
    ));

    flm_quant::set_force_scalar_float_matmul(true);
    for case in CANONICAL_PROMPT_SUITE {
        // 1. Reference golden vector (CPU f32 reference path over 64 greedy tokens)
        let mut ref_state = SessionState::from_config(&cfg);
        ref_state.force_cpu = true;
        let mut ref_logits = vec![0.0_f32; cfg.vocab_size];
        prefill(
            &model,
            case.prompt_tokens,
            &mut ref_state,
            None,
            &mut ref_logits,
        )
        .expect("reference prefill");

        let mut ref_tokens = Vec::with_capacity(GENERATION_LEN);
        let mut tok = argmax_token(&ref_logits);
        ref_tokens.push(tok);
        for _ in 1..GENERATION_LEN {
            decode_step(&model, tok, &mut ref_state, &mut ref_logits).expect("ref decode_step");
            tok = argmax_token(&ref_logits);
            ref_tokens.push(tok);
        }

        // 2. Candidate GPU state-machine execution over 64 greedy tokens
        let mut gpu_state = SessionState::from_config(&cfg);
        gpu_state
            .ensure_gpu_state(&model)
            .expect("GPU decode state must initialize");
        let mut gpu_logits = vec![0.0_f32; cfg.vocab_size];
        prefill(
            &model,
            case.prompt_tokens,
            &mut gpu_state,
            None,
            &mut gpu_logits,
        )
        .expect("gpu prefill");

        let mut gpu_tokens = Vec::with_capacity(GENERATION_LEN);
        let mut gpu_tok = argmax_token(&gpu_logits);
        gpu_tokens.push(gpu_tok);
        for _ in 1..GENERATION_LEN {
            decode_step(&model, gpu_tok, &mut gpu_state, &mut gpu_logits).expect("gpu decode_step");
            gpu_tok = gpu_state
                .last_sampled_token
                .unwrap_or_else(|| argmax_token(&gpu_logits));
            gpu_tokens.push(gpu_tok);
        }

        assert_eq!(gpu_tokens.len(), GENERATION_LEN);
        let distinct: BTreeSet<u32> = gpu_tokens.iter().copied().collect();
        assert!(
            distinct.len() >= 2,
            "Prompt suite category '{}' must emit non-degenerate greedy tokens, got {:?}",
            case.category,
            gpu_tokens
        );

        let exact_matches = count_exact_token_matches(&gpu_tokens, &ref_tokens);
        assert!(
            exact_matches >= MIN_REQUIRED_AGREEMENT,
            "Level 6 greedy token agreement failed for category '{}': {exact_matches}/{GENERATION_LEN} < {MIN_REQUIRED_AGREEMENT}/{GENERATION_LEN}",
            case.category
        );
    }
    flm_quant::set_force_scalar_float_matmul(false);
}
