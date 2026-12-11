// verification-level: V5
#![forbid(unsafe_code)]
//! Level 4 GPU Graph Structural Validation & Bit-Determinism CI Gate (`L88.A.2`,
//! `docs/design/conformance_and_benchmarks.md` §9.5 & §9.5.1).
//!
//! Verifies:
//! 1. Exercising the full multi-layer GPU decode graph (`build_seeded_random_model`, MLA + MoE +
//!    shared expert + routed experts + `sample_reduce`) completes with zero synchronization hazards
//!    or validation errors.
//! 2. Running $N = 10$ consecutive greedy decode invocations on the same device produces
//!    bit-identical logits (`to_bits` exact equality, variance `0.0`) and identical token IDs.
#![cfg(test)]

use std::sync::Arc;

use flm_engine::{
    SessionState, decode_step, prefill, state_machine::drivers::build_seeded_random_model,
};
use flm_model::ModelConfig;
use gpu_compute::{ComputeDevice, vulkan::Context};

const NUM_CONSECUTIVE_RUNS: usize = 10;
const PROMPT_TOKENS: [u32; 3] = [5, 19, 42];
const DECODE_STEPS: usize = 4;
const BIT_DETERMINISM_SEED: u64 = 0x88A2_5EED_0010_0001;

fn argmax_token(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(idx, _)| {
            u32::try_from(idx).expect("token index fits in u32")
        })
}

fn compute_logit_variance_across_runs(runs: &[Vec<f32>]) -> f64 {
    if runs.is_empty() {
        return 0.0;
    }
    let dim = runs[0].len();
    let n = f64::from(u32::try_from(runs.len()).unwrap_or(1));
    let mut max_var = 0.0_f64;
    for col in 0..dim {
        let mean = runs.iter().map(|r| f64::from(r[col])).sum::<f64>() / n;
        let var = runs
            .iter()
            .map(|r| {
                let d = f64::from(r[col]) - mean;
                d * d
            })
            .sum::<f64>()
            / n;
        if var > max_var {
            max_var = var;
        }
    }
    max_var
}

#[test]
fn test_gpu_graph_synchronization_and_bit_determinism_across_10_runs() {
    let ctx: Arc<dyn ComputeDevice> =
        Arc::new(Context::new().expect("Vulkan ComputeDevice must initialize"));
    let cfg =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())
            .expect("TinyModelSpec config must parse");
    let model = Arc::new(build_seeded_random_model(
        Arc::clone(&ctx),
        &cfg,
        BIT_DETERMINISM_SEED,
    ));

    let mut all_final_logits: Vec<Vec<f32>> = Vec::with_capacity(NUM_CONSECUTIVE_RUNS);
    let mut all_sampled_sequences: Vec<Vec<u32>> = Vec::with_capacity(NUM_CONSECUTIVE_RUNS);

    for run_idx in 0..NUM_CONSECUTIVE_RUNS {
        let mut state = SessionState::from_config(&cfg);
        state
            .ensure_gpu_state(&model)
            .expect("GPU decode state must initialize");
        let mut logits = vec![0.0_f32; cfg.vocab_size];
        prefill(&model, &PROMPT_TOKENS, &mut state, None, &mut logits)
            .expect("prefill must succeed with zero synchronization errors");

        let mut sampled_tokens = Vec::with_capacity(DECODE_STEPS);
        let mut current_token = PROMPT_TOKENS[PROMPT_TOKENS.len() - 1];
        for step_idx in 0..DECODE_STEPS {
            decode_step(&model, current_token, &mut state, &mut logits).unwrap_or_else(|e| {
                panic!("GPU graph decode step {step_idx} in run {run_idx} failed: {e}")
            });
            let next_tok = state
                .last_sampled_token
                .unwrap_or_else(|| argmax_token(&logits));
            let gpu = state
                .gpu_state
                .as_ref()
                .expect("GPU decode state must remain attached");
            let token_state = gpu
                .device_token_state_buf
                .read()
                .expect("device_token_state_buf readback must succeed");
            let out_tok = gpu
                .out_token_id_buf
                .read()
                .expect("out_token_id_buf readback must succeed");
            assert_eq!(
                out_tok[0], next_tok,
                "out_token_id_buf[0] must equal sampled token at step {step_idx}"
            );
            assert_eq!(
                token_state[0], next_tok,
                "device_token_state_buf[0] must equal sampled token (full vocab reduction) at step {step_idx}"
            );
            let expected_pos = u32::try_from(step_idx + 1).expect("step index fits in u32");
            assert_eq!(
                token_state[1], expected_pos,
                "device_token_state_buf[1] must increment on each inline GPU sampling step"
            );
            sampled_tokens.push(next_tok);
            current_token = next_tok;
        }

        all_final_logits.push(logits);
        all_sampled_sequences.push(sampled_tokens);
    }

    let max_variance = compute_logit_variance_across_runs(&all_final_logits);
    assert!(
        max_variance <= f64::EPSILON,
        "Greedy decode across {NUM_CONSECUTIVE_RUNS} consecutive runs must have 0.0 logit variance, got {max_variance:.3e}"
    );

    let baseline_bits: Vec<u32> = all_final_logits[0].iter().map(|x| x.to_bits()).collect();
    let baseline_tokens = &all_sampled_sequences[0];
    for (run_idx, (logits, tokens)) in all_final_logits
        .iter()
        .zip(all_sampled_sequences.iter())
        .enumerate()
        .skip(1)
    {
        let bits: Vec<u32> = logits.iter().map(|x| x.to_bits()).collect();
        assert_eq!(
            bits, baseline_bits,
            "Run {run_idx} logits must be bit-identical to run 0"
        );
        assert_eq!(
            tokens, baseline_tokens,
            "Run {run_idx} greedy token sequence must match run 0"
        );
    }
}
