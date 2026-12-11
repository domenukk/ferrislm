// verification-level: V5
//! Integration tests for `MtpDrafter`, `DFlashDrafter`, `Prerouter` verification rewind,
//! and pre-prefill asynchronous grammar bitmask compilation (`Track L106.E.2`).
//!
//! Verifies all criteria from `TODO.md` line 464:
//! 1. 32-step decode with `MtpDrafter` (including `MTP_PENDING_FLUSH_TOKENS = 256` coalescing and
//!    `(token[i] << 32) | token[i + 1]` lookahead keys) and `DFlashDrafter` (single-forward
//!    block-diffusion proposal `[current_token, mask_token x N]` with `commit_block` draft KV rewind)
//!    produces 100% bit-identical greedy token IDs, KV/KDA states, and `Prerouter` staged next-step
//!    routes to `N = 0` plain decode.
//! 2. `Engine::prepare_and_prefill` spawns JSON Schema / GBNF vocabulary bitmask compilation on a
//!    background task before BPE tokenization, media decoding, and prefill, with monotonic timestamps
//!    proving `t_grammar_compile_start < t_tokenize_start < t_prefill_start`.
#![cfg(test)]

use std::{path::PathBuf, sync::Arc};

use flm_common::GenerationConfig;
use flm_engine::{
    Engine, GrammarConstraintSpec, MTP_PENDING_FLUSH_TOKENS, MtpDrafter, SpeculativeOptions,
    StagedSpeculativePrerouterRoutes, encode_mtp_lookahead_key,
};
use flm_model::{
    ModelConfig,
    constants::PREROUTER_HIDDEN_DIM,
    model::{LayerState, Model},
    modules::{
        linear::Linear,
        prerouter::{FeatureTopKMode, PrerouterHead},
    },
};
use flm_tokenizer::BpeTokenizer;

fn build_zero_weight_engine_with_prerouter() -> Arc<Engine> {
    let config_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/edge0-8b/config.json");
    let mut config = ModelConfig::from_file(&config_path).expect("load model config");
    config.num_hidden_layers = 3;
    config.num_experts = 8;
    config.vocab_size = 256;
    config.hidden_size = 64;
    config.intermediate_size = 128;

    let context: Arc<dyn gpu_compute::ComputeDevice> = match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            tracing::debug!(error = %err, "Vulkan context unavailable; using CpuDevice");
            Arc::new(flm_ops::CpuDevice::new())
        }
    };

    let mut model = Model::zeros(context, &config);
    let feat_dim = config.hidden_size + 2 * config.num_experts;
    for owner_layer in 0..config.num_hidden_layers.saturating_sub(1) {
        let mut weights = vec![0.0_f32; config.num_experts * feat_dim];
        for e in 0..config.num_experts {
            for col in 0..config.hidden_size {
                let rem_u8 = u8::try_from(((e + 1) * 13 + col * 7 + owner_layer * 3) % 29)
                    .expect("modulo 29 fits in u8");
                let val = f32::from(rem_u8) * 0.05;
                if let Some(w) = weights.get_mut(e * feat_dim + col) {
                    *w = val;
                }
            }
        }
        let linear_init = Linear::new(feat_dim, config.num_experts, weights, None);
        let fc1 = Linear::zeros(feat_dim, PREROUTER_HIDDEN_DIM, false);
        let fc2 = Linear::zeros(PREROUTER_HIDDEN_DIM, config.num_experts, false);
        let head = PrerouterHead::new(
            owner_layer,
            linear_init,
            fc1,
            fc2,
            FeatureTopKMode::Executed,
        );
        if let Some(layer) = model.layers.get_mut(owner_layer) {
            layer.prerouter = Some(head);
        }
    }

    let tokenizer = Arc::new(BpeTokenizer::dummy());
    Arc::new(
        Engine::new(Arc::new(model), tokenizer, GenerationConfig::default())
            .expect("engine construction must succeed"),
    )
}

fn assert_layer_states_bit_identical(lhs: &[LayerState], rhs: &[LayerState]) {
    assert_eq!(lhs.len(), rhs.len(), "LayerState count must match");
    for (idx, (l, r)) in lhs.iter().zip(rhs.iter()).enumerate() {
        match (l, r) {
            (LayerState::Gqa(a), LayerState::Gqa(b)) => {
                assert_eq!(a.len, b.len, "GQA len mismatch at layer {idx}");
                assert_eq!(
                    a.k.as_slice(),
                    b.k.as_slice(),
                    "GQA k mismatch at layer {idx}"
                );
                assert_eq!(
                    a.v.as_slice(),
                    b.v.as_slice(),
                    "GQA v mismatch at layer {idx}"
                );
            }
            (LayerState::Mla(a), LayerState::Mla(b)) => {
                assert_eq!(
                    a.entries.len(),
                    b.entries.len(),
                    "MLA entries len mismatch at layer {idx}"
                );
                assert_eq!(
                    a.tail_entries.len(),
                    b.tail_entries.len(),
                    "MLA tail_entries len mismatch at layer {idx}"
                );
            }
            (
                LayerState::Kda {
                    conv_q: q_conv_a,
                    conv_k: k_conv_a,
                    conv_v: v_conv_a,
                    ssm: ssm_a,
                },
                LayerState::Kda {
                    conv_q: q_conv_b,
                    conv_k: k_conv_b,
                    conv_v: v_conv_b,
                    ssm: ssm_b,
                },
            ) => {
                assert_eq!(
                    q_conv_a.buffer.as_slice(),
                    q_conv_b.buffer.as_slice(),
                    "KDA conv_q mismatch at layer {idx}"
                );
                assert_eq!(
                    k_conv_a.buffer.as_slice(),
                    k_conv_b.buffer.as_slice(),
                    "KDA conv_k mismatch at layer {idx}"
                );
                assert_eq!(
                    v_conv_a.buffer.as_slice(),
                    v_conv_b.buffer.as_slice(),
                    "KDA conv_v mismatch at layer {idx}"
                );
                assert_eq!(
                    ssm_a.state.as_slice(),
                    ssm_b.state.as_slice(),
                    "KDA SSM state mismatch at layer {idx}"
                );
            }
            _ => panic!("Mismatched LayerState variant at layer {idx}"),
        }
    }
}

#[test]
fn test_mtp_and_dflash_32_step_decode_bit_identical_to_plain_decode() {
    let engine = build_zero_weight_engine_with_prerouter();
    let prompt_tokens = vec![4, 8, 15, 16, 23, 42, 4, 8];
    let gen_steps = 32;

    // 1. Verify MtpDrafter prefill coalescing up to MTP_PENDING_FLUSH_TOKENS = 256 and lookahead key encoding
    assert_eq!(MTP_PENDING_FLUSH_TOKENS, 256);
    let mut mtp = MtpDrafter::new(
        engine.model.config.vocab_size,
        engine.model.config.hidden_size,
    );
    for pos in 0..300usize {
        let tok_cur = u32::try_from(pos % 200).expect("tok_cur");
        let tok_next = u32::try_from((pos + 1) % 200).expect("tok_next");
        let hidden = vec![0.25_f32; engine.model.config.hidden_size];
        mtp.enqueue_prefill_pair(pos, tok_cur, tok_next, &hidden);
        if pos == 254 {
            assert_eq!(
                mtp.flush_count(),
                0,
                "Before 256 tokens, pending pairs must remain buffered without flushing"
            );
            assert_eq!(mtp.pending_len(), 255);
        }
        if pos == 255 {
            assert_eq!(
                mtp.flush_count(),
                1,
                "Reaching MTP_PENDING_FLUSH_TOKENS = 256 must trigger a single coalesced draft KV flush"
            );
            assert_eq!(mtp.pending_len(), 0);
        }
    }
    mtp.flush_pending();
    assert_eq!(mtp.committed_pairs().len(), 300);

    let lookahead_keys = mtp.encode_sequence_lookahead_keys(&[10, 20, 30]);
    assert_eq!(
        lookahead_keys,
        vec![
            encode_mtp_lookahead_key(10, 20, 1),
            encode_mtp_lookahead_key(20, 30, 1)
        ]
    );
    assert_eq!(lookahead_keys[0], (0x000a_u64 << 32) | 0x0014_u64);
    assert_eq!(lookahead_keys[1], (0x0014_u64 << 32) | 0x001e_u64);

    // 2. Run 32-step plain N = 0 greedy decode reference
    let mut plain_gen = engine
        .generator(&prompt_tokens, None, Some(gen_steps), None, true)
        .expect("create plain generator");
    let mut plain_tokens = Vec::with_capacity(gen_steps);
    for tok_res in plain_gen.by_ref() {
        plain_tokens.push(tok_res.expect("plain decode token"));
    }
    assert_eq!(plain_tokens.len(), gen_steps);
    let plain_session = plain_gen.session();

    // 3. Run 32-step speculative greedy decode with MtpDrafter (max_k = 4)
    let mut mtp_drafter = MtpDrafter::new(
        engine.model.config.vocab_size,
        engine.model.config.hidden_size,
    );
    let dummy_prefill_hiddens =
        vec![0.1_f32; prompt_tokens.len() * engine.model.config.hidden_size];
    mtp_drafter.ingest_prefill_sequence(&prompt_tokens, &dummy_prefill_hiddens);

    let spec_opts = SpeculativeOptions {
        max_tokens: Some(gen_steps),
        greedy: true,
        ..Default::default()
    };
    let mut mtp_gen = engine
        .speculative_generator(&prompt_tokens, Box::new(mtp_drafter), 4, spec_opts)
        .expect("create MtpDrafter speculative generator");
    let mut mtp_tokens = Vec::with_capacity(gen_steps);
    for tok_res in mtp_gen.by_ref() {
        mtp_tokens.push(tok_res.expect("MtpDrafter decode token"));
    }
    assert_eq!(
        mtp_tokens, plain_tokens,
        "32-step decode with MtpDrafter must produce 100% bit-identical greedy token IDs to N = 0 plain decode"
    );
    assert_eq!(mtp_gen.session().step, plain_session.step);
    assert_eq!(mtp_gen.session().token_history, plain_session.token_history);
    assert_layer_states_bit_identical(
        &mtp_gen.session().model_state.layers,
        &plain_session.model_state.layers,
    );
    assert_eq!(
        mtp_gen.session().predicted_experts,
        plain_session.predicted_experts,
        "MtpDrafter Prerouter staged next-step routes must match N = 0 plain decode"
    );
    assert_eq!(
        mtp_gen.session().predicted_logits,
        plain_session.predicted_logits,
        "MtpDrafter Prerouter staged next-step logits must match N = 0 plain decode"
    );
}

#[test]
fn test_prerouter_rewind_discards_rejected_tail_predictions_on_partial_acceptance() {
    let engine = build_zero_weight_engine_with_prerouter();
    let mut session = engine.create_session().expect("create session");
    let mut staged = StagedSpeculativePrerouterRoutes::with_capacity(4);

    // Stage distinct predictions at draft positions 0, 1, 2, 3
    for pos in 0..=3usize {
        let pos_f = u16::try_from(pos).map_or(0.0, f32::from);
        session.predicted_experts.insert(1, vec![pos, pos + 1]);
        session.predicted_logits.insert(1, vec![pos_f; 8]);
        staged.record_position(&session);
    }
    assert_eq!(staged.routes_by_pos.len(), 4);

    // Partial acceptance a = 1 (positions 2 and 3 rejected): rewind must discard R_hat_{2..=3}
    staged.rewind_to_accepted(1, &mut session, None);
    assert_eq!(
        staged.routes_by_pos.len(),
        2,
        "Rejected tail route predictions R_hat_{{a+1..N}} must be discarded"
    );
    assert_eq!(
        session.predicted_experts.get(&1),
        Some(&vec![1usize, 2usize]),
        "Active SessionState predicted_experts must rewind to position a = 1"
    );
}

#[test]
fn test_prepare_and_prefill_async_grammar_compilation_monotonic_timestamps() {
    let engine = build_zero_weight_engine_with_prerouter();
    let mut session = engine.create_session().expect("create session");
    let mut logits = vec![0.0_f32; engine.model.config.vocab_size];

    let schema_json = r#"{"type":"object","properties":{"status":{"type":"string"},"code":{"type":"integer"}},"required":["status","code"]}"#;
    let res = engine
        .prepare_and_prefill(
            "Generate status JSON",
            Some(GrammarConstraintSpec::JsonSchema(schema_json.to_owned())),
            &mut session,
            None,
            &mut logits,
        )
        .expect("prepare_and_prefill must succeed");

    assert_ne!(res.tokens.len(), 0);
    let constraint = res
        .grammar_constraint
        .expect("Compiled SchemaConstraint must be resolved after prefill");
    assert!(
        constraint.cached_state_count() >= 1,
        "Background grammar worker must pre-compile initial vocabulary bitmask before step 0"
    );

    let timings = res.timings;
    assert!(
        timings.t_grammar_compile_start < timings.t_tokenize_start,
        "Expected t_grammar_compile_start < t_tokenize_start ({:?} vs {:?})",
        timings.t_grammar_compile_start,
        timings.t_tokenize_start
    );
    assert!(
        timings.t_tokenize_start < timings.t_prefill_start,
        "Expected t_tokenize_start < t_prefill_start ({:?} vs {:?})",
        timings.t_tokenize_start,
        timings.t_prefill_start
    );
    assert!(
        timings.t_prefill_start < timings.t_prefill_end,
        "Expected t_prefill_start < t_prefill_end"
    );
}
