// verification-level: V5
//! Acceptance & `Gate R` verification tests for `L112.A.2`:
//! Suffix-Only Role Injection (`Rule CoW-Role-Suffix`) & Dynamic Split-and-Rejoin Micro-Batching
//! Across Asymmetric Tool Gaps (`Heterogeneous Position Vector p_vec = [p_1, ..., p_M]`).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_engine::{
    Engine,
    decode::{HeterogeneousBranchSlot, PositionVectorMode, decode_step_heterogeneous_lockstep},
};
use flm_model::{ModelConfig, model::LayerState, modules::mla::PAGE_TOKENS};
use flm_runtime::{
    prefix_cache::RadixKvCache,
    worker::slice::{
        BranchSlotStatus, EnsembleForkMode, MultiBranchDecodeGroup, prefill_tokens_executed_count,
        reset_cancellation_telemetry,
    },
};
use flm_testkit::tiny_model::TinyModelSpec;
use flm_tokenizer::{
    BpeTokenizer,
    chat_template::{
        ChatMessage, ChatTemplate, ENSEMBLE_ROLE_DIRECTIVE_CLOSE, ENSEMBLE_ROLE_DIRECTIVE_OPEN,
    },
};

fn build_test_engine() -> flm_common::Result<Option<Engine>> {
    let spec = TinyModelSpec {
        num_layers: 1,
        num_experts: 16,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: 256,
    };
    let config = ModelConfig::from_json_str(&spec.config_json_string())?;
    let Ok(raw_ctx) = gpu_compute::vulkan::Context::new() else {
        return Ok(None);
    };
    let context = Arc::new(raw_ctx);
    let tokenizer = Arc::new(BpeTokenizer::dummy());
    let engine = Engine::with_dummy(context, &config, tokenizer)?.with_force_cpu(true);
    Ok(Some(engine))
}

static TEST_METRIC_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn test_suffix_only_role_injection_preserves_100_percent_shared_mla_pages() -> flm_common::Result<()>
{
    let _guard = match TEST_METRIC_LOCK.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    reset_cancellation_telemetry();
    let Some(engine) = build_test_engine()? else {
        return Ok(());
    };
    let mut radix_cache = RadixKvCache::new();
    let tokenizer = BpeTokenizer::dummy();
    let tpl = ChatTemplate::new();

    let messages = vec![
        ChatMessage::system(
            "You are ferrisLM, an edge-first systems architecture and security assistant.",
        ),
        ChatMessage::user(
            "Analyze the lockstep micro-batching scheduler and propose an implementation.",
        ),
    ];

    let branch_overrides = [
        (
            "Minimal Zero-Copy Coder",
            Some(
                "Prioritize in-place zero-copy slices and stack arrays with zero heap allocation.",
            ),
        ),
        (
            "Defensive Security Auditor",
            Some("Audit every bounds check, integer conversion, and concurrency invariant."),
        ),
    ];

    let plan =
        tpl.render_ensemble_shared_prefix_and_suffixes(&messages, &branch_overrides, &tokenizer)?;

    assert!(plan.branch_suffix_prompts[0].contains(ENSEMBLE_ROLE_DIRECTIVE_OPEN));
    assert!(plan.branch_suffix_prompts[0].contains(ENSEMBLE_ROLE_DIRECTIVE_CLOSE));
    assert!(plan.branch_suffix_prompts[1].contains(ENSEMBLE_ROLE_DIRECTIVE_OPEN));
    assert_ne!(
        plan.branch_suffix_tokens[0], plan.branch_suffix_tokens[1],
        "Distinct system_prompt_override strings must produce distinct suffix token vectors"
    );

    // Expand shared_prefix_tokens to >= 2 * PAGE_TOKENS (140 tokens) so multiple 64-token MLA pages are sealed
    let mut shared_tokens: Vec<u32> = plan
        .shared_prefix_tokens
        .iter()
        .map(|&t| (t % 120).max(1))
        .collect();
    while shared_tokens.len() < 2 * PAGE_TOKENS + 12 {
        shared_tokens.push(u32::try_from((shared_tokens.len() % 120) + 1).unwrap_or(1));
    }
    let delta_1: Vec<u32> = plan.branch_suffix_tokens[0]
        .iter()
        .map(|&t| (t % 120).max(1))
        .collect();
    let delta_2: Vec<u32> = plan.branch_suffix_tokens[1]
        .iter()
        .map(|&t| (t % 120).max(1))
        .collect();

    let group = MultiBranchDecodeGroup::from_shared_prefill_with_role_suffixes(
        &engine,
        &mut radix_cache,
        &shared_tokens,
        &[delta_1.clone(), delta_2.clone()],
        2,
        EnsembleForkMode::CowZeroCopy,
    );
    let group = match group {
        Ok(g) => g,
        Err(err) => return Err(flm_common::Error::Compute(err.to_string())),
    };

    // 1. Verify prefill count is T_shared + Delta_1 + Delta_2 (never 2 * T_shared)
    let expected_total_prefill = shared_tokens.len() + delta_1.len() + delta_2.len();
    assert_eq!(group.shared_prefill_tokens, shared_tokens.len());
    assert_eq!(
        group.total_suffix_prefill_tokens,
        delta_1.len() + delta_2.len()
    );
    assert_eq!(
        prefill_tokens_executed_count(),
        expected_total_prefill as u64,
        "Total prefill tokens must equal T_shared + Delta_1 + Delta_2"
    );

    // 2. Verify 100% of sealed MlaKvPage pointers over [0..T_shared] satisfy Arc::ptr_eq
    let sealed_shared_pages_count = shared_tokens.len().div_euclid(PAGE_TOKENS);
    assert!(sealed_shared_pages_count >= 2);
    for (la, lb) in group.branches[0]
        .state
        .model_state
        .layers
        .iter()
        .zip(group.branches[1].state.model_state.layers.iter())
    {
        if let (LayerState::Mla(ma), LayerState::Mla(mb)) = (la, lb) {
            for page_idx in 0..sealed_shared_pages_count {
                assert!(
                    Arc::ptr_eq(&ma.prefix_pages()[page_idx], &mb.prefix_pages()[page_idx]),
                    "Sealed MlaKvPage {page_idx} over [0..T_shared] must be 100% Arc::ptr_eq across branches"
                );
            }
        }
    }

    Ok(())
}

#[test]
fn test_dynamic_shrink_and_heterogeneous_position_rejoin_bit_exact_logits() -> flm_common::Result<()>
{
    let _guard = match TEST_METRIC_LOCK.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    let Some(engine) = build_test_engine()? else {
        return Ok(());
    };
    let mut radix_cache = RadixKvCache::new();
    let shared_len = 2 * PAGE_TOKENS + 8; // 136 tokens
    let shared_tokens: Vec<u32> = (0..shared_len)
        .map(|i| u32::try_from((i % 100) + 1).unwrap_or(1))
        .collect();

    let group = MultiBranchDecodeGroup::from_shared_prefill_with_role_suffixes(
        &engine,
        &mut radix_cache,
        &shared_tokens,
        &[vec![11, 12, 13, 14], vec![21, 22, 23, 24, 25, 26]],
        2,
        EnsembleForkMode::CowZeroCopy,
    );
    let mut group = match group {
        Ok(g) => g,
        Err(err) => return Err(flm_common::Error::Compute(err.to_string())),
    };

    // Step both branches in lockstep (M=2) up to step +42
    for _ in 0..42 {
        let m = match group.step_lockstep(&engine) {
            Ok(res) => res,
            Err(err) => return Err(flm_common::Error::Compute(err.to_string())),
        };
        assert_eq!(m.active_branches_m, 2);
    }

    // Branch A yields for a tool call at step +42 (`ToolGap`) -> group shrinks M=2 -> M=1
    let active_after_shrink = match group.yield_branch_for_tool_call(0) {
        Ok(cnt) => cnt,
        Err(err) => return Err(flm_common::Error::Compute(err.to_string())),
    };
    assert_eq!(active_after_shrink, 1);
    assert!(matches!(
        group.branches[0].status,
        BranchSlotStatus::ToolGap { .. }
    ));

    // Branch B continues decoding for 68 steps (to +110 total decode steps) with zero stall at M=1
    for _ in 0..68 {
        let m = match group.step_lockstep(&engine) {
            Ok(res) => res,
            Err(err) => return Err(flm_common::Error::Compute(err.to_string())),
        };
        assert_eq!(m.active_branches_m, 1);
    }

    // Branch A finishes its tool call and mini-prefills a 50-token <tool_response> observation
    let tool_obs_tokens: Vec<u32> = (0..50)
        .map(|i| u32::try_from((i % 90) + 5).unwrap_or(5))
        .collect();
    let active_after_rejoin =
        match group.rejoin_branch_with_tool_observation(&engine, 0, &tool_obs_tokens) {
            Ok(cnt) => cnt,
            Err(err) => return Err(flm_common::Error::Compute(err.to_string())),
        };
    assert_eq!(active_after_rejoin, 2);

    let p_vec = group.active_position_vector();
    let p_a = p_vec[0];
    let p_b = p_vec[1];
    assert_ne!(
        p_a, p_b,
        "After asymmetric tool gap (50 obs tokens vs 68 decode tokens), p_A ({p_a}) != p_B ({p_b})"
    );

    // Clone Branch A and Branch B states before the rejoined M=2 step to run separate M=1 reference steps
    let mut ref_state_a = group.branches[0].state.fork_cow();
    let mut ref_logits_a = vec![0.0_f32; engine.model.config.vocab_size];
    let token_a = group.branches[0].next_token;

    let mut ref_state_b = group.branches[1].state.fork_cow();
    let mut ref_logits_b = vec![0.0_f32; engine.model.config.vocab_size];
    let token_b = group.branches[1].next_token;

    // Separate M=1 reference decode for Branch A at p_A and Branch B at p_B
    let mut slot_a = [HeterogeneousBranchSlot {
        branch_idx: 0,
        token: token_a,
        pos_offset: p_a,
        seq_len: p_a,
        state: &mut ref_state_a,
        out_logits: &mut ref_logits_a,
    }];
    decode_step_heterogeneous_lockstep(
        &engine.model,
        &mut slot_a,
        PositionVectorMode::HeterogeneousVector,
    )?;

    let mut slot_b = [HeterogeneousBranchSlot {
        branch_idx: 1,
        token: token_b,
        pos_offset: p_b,
        seq_len: p_b,
        state: &mut ref_state_b,
        out_logits: &mut ref_logits_b,
    }];
    decode_step_heterogeneous_lockstep(
        &engine.model,
        &mut slot_b,
        PositionVectorMode::HeterogeneousVector,
    )?;

    // Execute rejoined M=2 lockstep decode step with HeterogeneousVector `p_vec = [p_A, p_B]`
    let rejoin_metrics = match group.step_lockstep(&engine) {
        Ok(m) => m,
        Err(err) => return Err(flm_common::Error::Compute(err.to_string())),
    };
    assert_eq!(rejoin_metrics.active_branches_m, 2);
    assert_eq!(rejoin_metrics.pos_offsets, vec![p_a, p_b]);

    // Verify bit-exact logits against separate M=1 runs at positions p_A and p_B
    for (idx, (&la, &ra)) in group.branches[0]
        .last_logits
        .iter()
        .zip(ref_logits_a.iter())
        .enumerate()
    {
        assert_eq!(
            la.to_bits(),
            ra.to_bits(),
            "Branch A logit[{idx}] at p_A={p_a} must be bit-exact to M=1 run"
        );
    }
    for (idx, (&lb, &rb)) in group.branches[1]
        .last_logits
        .iter()
        .zip(ref_logits_b.iter())
        .enumerate()
    {
        assert_eq!(
            lb.to_bits(),
            rb.to_bits(),
            "Branch B logit[{idx}] at p_B={p_b} must be bit-exact to M=1 run"
        );
    }

    // Gate R Red-Before-Green Proof:
    // Passing a scalar pos_offset (`ScalarUniform(p_a)`, using p_A for both branches after rejoin)
    // MUST fail the bit-exact logit parity check against Branch B's true position p_B.
    let mut scalar_state_b = ref_state_b.fork_cow();
    let mut scalar_logits_b = vec![0.0_f32; engine.model.config.vocab_size];
    let mut scalar_slot_b = [HeterogeneousBranchSlot {
        branch_idx: 1,
        token: token_b,
        pos_offset: p_b,
        seq_len: p_b,
        state: &mut scalar_state_b,
        out_logits: &mut scalar_logits_b,
    }];
    decode_step_heterogeneous_lockstep(
        &engine.model,
        &mut scalar_slot_b,
        PositionVectorMode::ScalarUniform(p_a),
    )?;

    let any_bit_mismatch = scalar_logits_b
        .iter()
        .zip(ref_logits_b.iter())
        .any(|(&s, &r)| s.to_bits() != r.to_bits());
    assert!(
        any_bit_mismatch,
        "Gate R: Using scalar pos_offset (p_A={p_a}) instead of p_B={p_b} must fail bit-exact logit parity"
    );

    Ok(())
}
