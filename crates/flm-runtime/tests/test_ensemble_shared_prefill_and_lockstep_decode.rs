// verification-level: V5
//! Acceptance & `Gate R` verification tests for `L112.A.1`:
//! Single-Prefill Shared Prefix (`Rule CoW-1` MLA Pages + `19.265 MiB` KDA State Clone) &
//! Lockstep `MultiBranchDecodeGroup` ($M=K$) Micro-Batching.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_engine::{Engine, SessionState};
use flm_model::{
    ModelConfig,
    constants::{MLA_KV_LORA_RANK, MLA_QK_ROPE_HEAD_DIM},
    model::LayerState,
    modules::mla::{MlaKvCache, PAGE_TOKENS},
};
use flm_runtime::{
    prefix_cache::RadixKvCache,
    worker::slice::{
        EnsembleDecodeScheduleMode, EnsembleForkMode, MultiBranchDecodeGroup,
        prefill_tokens_executed_count, reset_cancellation_telemetry,
    },
};
use flm_testkit::tiny_model::TinyModelSpec;
use flm_tokenizer::BpeTokenizer;

fn build_test_engine() -> flm_common::Result<Option<Engine>> {
    let spec = TinyModelSpec {
        num_layers: 2,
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

fn ensure_hybrid_mla_and_kda_layers(state: &mut SessionState, seq_len: usize) {
    for (layer_idx, layer) in state.model_state.layers.iter_mut().enumerate() {
        if layer_idx % 2 == 1 {
            let mut mla = MlaKvCache::new();
            for t in 0..seq_len {
                let v = f32::from(match u16::try_from(t % 256).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                }) * 0.125_f32
                    + 1.0_f32;
                mla.push(&vec![v; MLA_KV_LORA_RANK], &vec![-v; MLA_QK_ROPE_HEAD_DIM]);
            }
            *layer = LayerState::Mla(mla);
        } else if let LayerState::Kda {
            ref mut conv_q,
            ref mut conv_k,
            ref mut conv_v,
            ref mut ssm,
        } = *layer
        {
            for (i, slot) in conv_q.buffer.iter_mut().enumerate() {
                *slot = f32::from(match u16::try_from((layer_idx + i) % 128).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                }) * 0.05_f32
                    + 0.5_f32;
            }
            conv_k.buffer.fill(0.5_f32);
            conv_v.buffer.fill(0.5_f32);
            for (i, slot) in ssm.state.iter_mut().enumerate() {
                *slot = f32::from(match u16::try_from((layer_idx + i) % 128).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                }) * 0.025_f32
                    + 0.25_f32;
            }
        }
    }
}

static TEST_METRIC_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn test_single_prefill_shared_mla_pages_and_isolated_kda_states() -> flm_common::Result<()> {
    let _guard = TEST_METRIC_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_cancellation_telemetry();
    let Some(engine) = build_test_engine()? else {
        return Ok(());
    };
    let mut radix_cache = RadixKvCache::new();

    // Shared prompt prefix of length T = 144 tokens (2 sealed 64-token MLA pages + 16 tail tokens)
    let prompt_len_t = 2 * PAGE_TOKENS + 16;
    let shared_tokens: Vec<u32> = (0..prompt_len_t)
        .map(|i| u32::try_from((i % 120) + 1).unwrap_or(1))
        .collect();

    let group = MultiBranchDecodeGroup::from_shared_prefill_with_role_suffixes(
        &engine,
        &mut radix_cache,
        &shared_tokens,
        &[],
        2,
        EnsembleForkMode::CowZeroCopy,
    );
    let mut group = match group {
        Ok(g) => g,
        Err(err) => return Err(flm_common::Error::Compute(err.to_string())),
    };

    // 1. Verify prefill token count for K=2 branches equals T (never 2T)
    assert_eq!(group.shared_prefill_tokens, prompt_len_t);
    assert_eq!(group.total_suffix_prefill_tokens, 0);
    assert_eq!(
        prefill_tokens_executed_count(),
        prompt_len_t as u64,
        "Prefill token count for K=2 branches must equal T ({prompt_len_t}), never 2T"
    );

    // Ensure hybrid MLA + KDA layers on a parent state and verify SessionState::fork_cow() invariants
    let mut parent = engine.create_session()?;
    parent.token_history = shared_tokens.clone();
    parent.step = prompt_len_t;
    ensure_hybrid_mla_and_kda_layers(&mut parent, prompt_len_t);
    let branch_a = parent.fork_cow();
    let branch_b = parent.fork_cow();

    assert_eq!(
        SessionState::KDA_F32_RECURRENT_STATE_BYTES,
        20_200_960,
        "Canonical 19.265 MiB KDA state constant must be 20,200,960 bytes"
    );
    assert!(
        branch_a.mla_sealed_pages_ptr_eq(&branch_b),
        "All sealed MlaKvPage blocks must satisfy Arc::ptr_eq across branches"
    );
    assert!(
        branch_a.kda_recurrent_states_isolated(&branch_b),
        "KDA recurrent and conv states must be isolated (!std::ptr::eq) across branches"
    );
    assert!(branch_a.kda_recurrent_state_bytes() > 0);

    // Inject hybrid MLA + KDA layers into the MultiBranchDecodeGroup branches and step lockstep
    group.branches[0].state = branch_a;
    group.branches[1].state = branch_b;
    let next_tok_0 = group.branches[0].next_token;
    let vocab_size_u32 = match u32::try_from(engine.model.config.vocab_size).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 256,
    };
    group.branches[1].next_token = if (next_tok_0 + 1) < vocab_size_u32 {
        next_tok_0 + 1
    } else {
        1
    };

    let metrics = match group.step_lockstep(&engine) {
        Ok(m) => m,
        Err(err) => return Err(flm_common::Error::Compute(err.to_string())),
    };

    // 2. Verify KDA recurrent states mutated independently without cross-branch drift
    for (la, lb) in group.branches[0]
        .state
        .model_state
        .layers
        .iter()
        .zip(group.branches[1].state.model_state.layers.iter())
    {
        if let (
            LayerState::Kda {
                conv_q: ca,
                ssm: ra,
                ..
            },
            LayerState::Kda {
                conv_q: cb,
                ssm: rb,
                ..
            },
        ) = (la, lb)
        {
            assert!(!std::ptr::eq(ca.buffer.as_ptr(), cb.buffer.as_ptr()));
            assert!(!std::ptr::eq(ra.state.as_ptr(), rb.state.as_ptr()));
            assert!(
                ca.buffer
                    .iter()
                    .zip(cb.buffer.iter())
                    .any(|(a, b)| (a - b).abs() > 1e-5_f32),
                "Branch A and Branch B KDA conv states must mutate independently"
            );
            assert!(
                ra.state
                    .iter()
                    .zip(rb.state.iter())
                    .any(|(a, b)| (a - b).abs() > 1e-5_f32),
                "Branch A and Branch B KDA recurrent S_T matrices must mutate independently"
            );
        }
    }

    // Sealed prefix pages remain 100% Arc::ptr_eq shared after decode step
    assert!(
        group.branches[0]
            .state
            .mla_sealed_pages_ptr_eq(&group.branches[1].state)
    );

    // 3. Verify lockstep decode weight bytes read per token and > 1.8x throughput speedup
    assert_eq!(metrics.active_branches_m, 2);
    assert_eq!(metrics.dense_weight_reads_per_layer, 1);
    assert!(
        metrics.throughput_speedup_factor > 1.80,
        "Expected > 1.8x aggregate token throughput speedup, got {:.3}x",
        metrics.throughput_speedup_factor
    );
    let moe_delta_bytes = metrics
        .total_weight_bytes_read
        .saturating_sub(metrics.single_branch_weight_bytes);
    assert!(
        moe_delta_bytes.saturating_mul(5) < metrics.single_branch_weight_bytes,
        "Lockstep K=2 weight bytes must match 1x decode plus only deduplicated MoE expert delta"
    );

    Ok(())
}

#[test]
fn test_gate_r_deep_clone_and_separate_m1_loops_detected() -> flm_common::Result<()> {
    let _guard = TEST_METRIC_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(engine) = build_test_engine()? else {
        return Ok(());
    };
    let mut radix_cache = RadixKvCache::new();
    let prompt_len_t = 2 * PAGE_TOKENS + 8;
    let shared_tokens: Vec<u32> = (0..prompt_len_t)
        .map(|i| u32::try_from((i % 100) + 1).unwrap_or(1))
        .collect();

    // Gate R Check 1: Deep-cloning MLA pages MUST fail the Arc::ptr_eq check
    let mut parent = engine.create_session()?;
    parent.token_history = shared_tokens.clone();
    parent.step = prompt_len_t;
    ensure_hybrid_mla_and_kda_layers(&mut parent, prompt_len_t);
    let mut deep_cloned_child = parent.fork_cow();
    for layer in &mut deep_cloned_child.model_state.layers {
        if let LayerState::Mla(ref mut mla) = *layer {
            let deep_pages: Vec<Arc<flm_model::MlaKvPage>> = mla
                .prefix_pages()
                .iter()
                .map(|p| Arc::from(p.as_ref().to_vec()))
                .collect();
            let (_, tail) = mla.to_warm_pages();
            let prec = mla.precision;
            *mla = MlaKvCache::from_warm_pages(deep_pages, &tail, prec, mla.token_dims());
        }
    }
    assert!(
        !parent.mla_sealed_pages_ptr_eq(&deep_cloned_child),
        "Gate R: deep-cloning MLA pages must fail mla_sealed_pages_ptr_eq"
    );

    // Gate R Check 2: Separate M=1 decode loops MUST fail the lockstep weight read & throughput check
    let group = MultiBranchDecodeGroup::from_shared_prefill_with_role_suffixes(
        &engine,
        &mut radix_cache,
        &shared_tokens,
        &[],
        2,
        EnsembleForkMode::DeepCloneMlaPages,
    );
    let mut group = match group {
        Ok(g) => g,
        Err(err) => return Err(flm_common::Error::Compute(err.to_string())),
    };
    group.schedule_mode = EnsembleDecodeScheduleMode::SeparateM1Loops;

    let perturbed_metrics = match group.step_lockstep(&engine) {
        Ok(m) => m,
        Err(err) => return Err(flm_common::Error::Compute(err.to_string())),
    };
    assert_eq!(perturbed_metrics.dense_weight_reads_per_layer, 2);
    assert!(
        perturbed_metrics.throughput_speedup_factor <= 1.01,
        "Gate R: Separate M=1 decode loops must fail the > 1.8x speedup check"
    );

    Ok(())
}
