// verification-level: V5
//! Integration and Gate R verification tests for Zero-RAM Draftless Speculative Decoding (`L110.E.1`).
//!
//! Verifies:
//! 1. `test_speculative_greedy_token_identity_and_pass_reduction`:
//!    128-token generation on a seeded `Engine` (`MlaAttention` + `KdaAttention` + `MoeBlock`)
//!    over a code-refactoring prompt where >70% of output spans repeat prompt identifiers:
//!    - 128 generated tokens with `PromptLookupDrafter` (`max_draft_tokens = 6`) are 100%
//!      element-for-element identical to baseline `M = 1` autoregressive decode.
//!    - `engine_metrics.total_forward_passes <= 50` (>= 60% reduction from 128 passes).
//!    - `kv_cache.seq_len() == prompt_len + 128` with zero leaked draft KV rows.
//! 2. `NgramSessionCache` 64 KiB L1-resident footprint and `Class S` `miss_mask` popcount depth cap.
//! 3. Gate R verification that skipping `kv_cache.truncate(accepted_seq_len)` or
//!    `kda_state.restore_anchor(accepted_seq_len)` on a 2-of-6 partial draft rejection
//!    pollutes the next forward pass and fails token identity.
#![cfg(test)]

use std::sync::Arc;

use flm_common::{GenerationConfig, Result};
use flm_engine::{
    Drafter, Engine, PromptLookupDrafter, SamplingOptions, decode_step, prefill,
    speculative::{
        KdaStateAnchorController, NGRAM_SESSION_CACHE_BYTES, NgramCascadeDrafter,
        NgramSessionCache, SpeculativeEngineMetrics, SpeculativeKvCache, SpeculativeRollbackPolicy,
        SpeculativeVerifyContext, cap_draft_depth_by_miss_mask,
        verify_speculative_draft_batch_with_probs,
    },
};
use flm_model::{
    ModelConfig,
    model::{AttentionModule, MlpModule, Model},
    modules::linear::{QuantBuffer, QuantLinear},
};
use flm_tokenizer::BpeTokenizer;

const SEEDED_CONFIG_JSON: &str = include_str!("../src/eval/seeded_model_config.json");
const TEST_VOCAB_SIZE: usize = 128;
const TEST_HIDDEN_SIZE: usize = 64;
const TEST_INTERMEDIATE_SIZE: usize = 128;
const TEST_MOE_INTERMEDIATE_SIZE: usize = 64;
const TEST_NUM_LAYERS: usize = 2;
const TEST_NUM_EXPERTS: usize = 4;
const TEST_TOP_K: usize = 2;
const TEST_NUM_HEADS: usize = 4;
const TEST_HEAD_DIM: usize = 16;
const CYCLE_SPAN_LEN: u32 = 60;
const POISON_TOKEN_START: u32 = 100;
const POISON_SINK_TOKEN_KDA: usize = 126;
const POISON_SINK_TOKEN_MLA: usize = 127;

/// Encode a dense `f32` matrix `[out_features, in_features]` into a 4-bit affine `QuantLinear`
/// so each row `r` has exact dequantized weights matching `dense[r * in_features .. (r + 1) * in_features]`.
fn randomize_quant_linear(ql: &mut QuantLinear, dense: &[f32]) {
    let out_f = ql.out_features;
    let in_f = ql.in_features;
    let gs = ql.group_size;
    assert_eq!(dense.len(), out_f * in_f);
    let groups_per_row = in_f.div_euclid(gs);
    let words_per_row = in_f.div_euclid(8);

    let mut w_q = vec![0_u32; out_f * words_per_row];
    let mut scales = vec![half::bf16::from_f32(0.0); out_f * groups_per_row];
    let mut biases = vec![half::bf16::from_f32(0.0); out_f * groups_per_row];

    for r in 0..out_f {
        for g in 0..groups_per_row {
            let group_idx = r * groups_per_row + g;
            let base = r * in_f + g * gs;
            let slice = &dense[base..base + gs];
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            for &v in slice {
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }
            let span = (max_v - min_v).max(1e-6_f32);
            let scale = span / 15.0_f32;
            let bias = min_v;
            scales[group_idx] = half::bf16::from_f32(scale);
            biases[group_idx] = half::bf16::from_f32(bias);

            let deq_scale = scales[group_idx].to_f32();
            let deq_bias = biases[group_idx].to_f32();

            for (elem_idx, &v) in slice.iter().enumerate() {
                let col = g * gs + elem_idx;
                let word_idx = r * words_per_row + col.div_euclid(8);
                let nibble_shift = (col % 8) * 4;
                let q_f32 = if deq_scale > 1e-12 {
                    ((v - deq_bias) / deq_scale).round().clamp(0.0, 15.0)
                } else {
                    0.0
                };
                let mut nib = 0u32;
                for cand in 0u8..=15 {
                    if (f32::from(cand) - q_f32).abs() <= 0.5 {
                        nib = u32::from(cand);
                        break;
                    }
                }
                w_q[word_idx] |= nib << nibble_shift;
            }
        }
    }

    ql.w_q = QuantBuffer::Owned(Arc::from(w_q));
    ql.scales = QuantBuffer::Owned(Arc::from(scales));
    ql.biases = QuantBuffer::Owned(Arc::from(biases));
}

/// Build a deterministic seeded hybrid `Engine` containing `KdaAttention` (layer 0),
/// `MlaAttention` (layer 1), and `MoeBlock` (layers 0..1).
fn build_seeded_refactoring_engine() -> Result<Engine> {
    let mut config = ModelConfig::from_json_str(SEEDED_CONFIG_JSON)?;
    config.vocab_size = TEST_VOCAB_SIZE;
    config.hidden_size = TEST_HIDDEN_SIZE;
    config.intermediate_size = TEST_INTERMEDIATE_SIZE;
    config.moe_intermediate_size = TEST_MOE_INTERMEDIATE_SIZE;
    config.num_hidden_layers = 4;
    config.num_experts = TEST_NUM_EXPERTS;
    config.num_experts_per_tok = TEST_TOP_K;
    config.num_attention_heads = TEST_NUM_HEADS;
    config.num_key_value_heads = TEST_NUM_HEADS;
    config.head_dim = TEST_HEAD_DIM;
    config.q_lora_rank = 32;
    config.kv_lora_rank = 32;
    config.qk_nope_head_dim = 8;
    config.qk_rope_head_dim = 8;
    config.v_head_dim = 8;
    config.first_k_dense_replace = 1;

    let context: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let mut model = Model::zeros(context, &config);
    model.layers.remove(2);
    model.layers.remove(0);
    model.plans.remove(2);
    model.plans.remove(0);
    model.config.num_hidden_layers = TEST_NUM_LAYERS;

    // 1. Seed `word_embeddings` (`[vocab_size = 128, hidden_size = 64]`):
    // - Dims 0..30 encode a 2D phase rotor for deterministic refactoring cycle `t -> (t + 1) % 60`.
    // - Dims 32..48 (KDA subspace) and 48..64 (MLA subspace) are `-1.5` for normal tokens `0..60`
    //   and `+24.0` for rejected draft tokens `100..110`.
    let mut emb = vec![0.0_f32; TEST_VOCAB_SIZE * TEST_HIDDEN_SIZE];
    for tok in 0..TEST_VOCAB_SIZE {
        let row = &mut emb[tok * TEST_HIDDEN_SIZE..(tok + 1) * TEST_HIDDEN_SIZE];
        let tok_u32 = u32::try_from(tok).expect("tok fits in u32");
        if tok_u32 < CYCLE_SPAN_LEN {
            let next_tok = (tok_u32 + 1) % CYCLE_SPAN_LEN;
            let pair_idx = usize::try_from(next_tok % 30).unwrap_or(0);
            let sign = if next_tok < 30 { 1.0_f32 } else { -1.0_f32 };
            row[pair_idx] = 8.0_f32 * sign;
            row[30] = 1.0_f32;
            if tok >= 25 {
                row[31] = 8.0_f32;
            }
            for item in row.iter_mut().take(TEST_HIDDEN_SIZE).skip(32) {
                *item = -1.5_f32;
            }
        } else if tok_u32 >= POISON_TOKEN_START {
            row[30] = 1.0_f32;
            for item in row.iter_mut().take(TEST_HIDDEN_SIZE).skip(32) {
                *item = 24.0_f32;
            }
        }
    }
    randomize_quant_linear(&mut model.word_embeddings, &emb);

    // 2. Seed `KdaAttention` (layer 0 -> subspace 32..48) and `MlaAttention` (layer 1 -> subspace 48..64)
    let mut has_mla = false;
    let mut has_kda = false;
    let mut has_moe = false;

    for layer in &mut model.layers {
        if matches!(layer.mlp, MlpModule::Moe(_)) {
            has_moe = true;
        }
        match &mut layer.attention {
            AttentionModule::Kda(kda) => {
                has_kda = true;
                let proj_dim = kda.proj_dim;
                let mut q_w = vec![0.0_f32; proj_dim * TEST_HIDDEN_SIZE];
                let mut k_w = vec![0.0_f32; proj_dim * TEST_HIDDEN_SIZE];
                let mut v_w = vec![0.0_f32; proj_dim * TEST_HIDDEN_SIZE];
                let mut g_w = vec![0.0_f32; proj_dim * TEST_HIDDEN_SIZE];
                let mut b_w = vec![0.0_f32; kda.num_heads * TEST_HIDDEN_SIZE];
                let mut o_w = vec![0.0_f32; TEST_HIDDEN_SIZE * proj_dim];

                for d in 32..48 {
                    q_w[d * TEST_HIDDEN_SIZE + 30] = 4.0_f32;
                    k_w[d * TEST_HIDDEN_SIZE + 30] = 4.0_f32;
                    v_w[d * TEST_HIDDEN_SIZE + d] = 4.0_f32;
                    g_w[d * TEST_HIDDEN_SIZE + 30] = 4.0_f32;
                    for c in 32..48 {
                        o_w[d * proj_dim + c] = 6.0_f32;
                    }
                }
                for h in 0..kda.num_heads {
                    b_w[h * TEST_HIDDEN_SIZE + 31] = 12.0_f32;
                    for d in 32..48 {
                        b_w[h * TEST_HIDDEN_SIZE + d] = 2.0_f32;
                    }
                }
                kda.dt_bias.fill(-10.0_f32);
                randomize_quant_linear(&mut kda.q_proj, &q_w);
                randomize_quant_linear(&mut kda.k_proj, &k_w);
                randomize_quant_linear(&mut kda.v_proj, &v_w);
                randomize_quant_linear(&mut kda.g_proj, &g_w);
                randomize_quant_linear(&mut kda.b_proj, &b_w);
                randomize_quant_linear(&mut kda.o_proj, &o_w);

                for c in 0..proj_dim {
                    kda.q_conv_weight[c * 4 + 3] = 1.0_f32;
                    kda.k_conv_weight[c * 4 + 3] = 1.0_f32;
                    kda.v_conv_weight[c * 4 + 3] = 1.0_f32;
                }
            }
            AttentionModule::Mla(mla) => {
                has_mla = true;
                let q_rank = mla.q_a_proj.out_features;
                let q_out = mla.q_b_proj.out_features;
                let kv_latent_projection_dim = mla.kv_a_proj_with_mqa.out_features;
                let kv_rank = mla.kv_b_proj.in_features;
                let uncompressed_kv_dim = mla.kv_b_proj.out_features;
                let dense_in = mla.dense.in_features;

                let mut query_compression_matrix = vec![0.0_f32; q_rank * TEST_HIDDEN_SIZE];
                let mut query_decompression_buffer = vec![0.0_f32; q_out * q_rank];
                let mut key_value_first_pass =
                    vec![0.0_f32; kv_latent_projection_dim * TEST_HIDDEN_SIZE];
                let mut key_value_second_pass = vec![0.0_f32; uncompressed_kv_dim * kv_rank];
                let mut dense_w = vec![0.0_f32; TEST_HIDDEN_SIZE * dense_in];

                query_compression_matrix[30] = 2.0_f32;
                query_decompression_buffer[0] = 2.0_f32;
                for d in 48..TEST_HIDDEN_SIZE {
                    key_value_first_pass[d] = 2.0_f32;
                    key_value_first_pass[TEST_HIDDEN_SIZE + d] = 2.0_f32;
                }
                let v_offset = mla.qk_nope_head_dim;
                if v_offset < uncompressed_kv_dim {
                    key_value_second_pass[v_offset * kv_rank + 1] = 3.0_f32;
                }
                for d in 48..TEST_HIDDEN_SIZE {
                    dense_w[d * dense_in] = 3.0_f32;
                }

                randomize_quant_linear(&mut mla.q_a_proj, &query_compression_matrix);
                randomize_quant_linear(&mut mla.q_b_proj, &query_decompression_buffer);
                randomize_quant_linear(&mut mla.kv_a_proj_with_mqa, &key_value_first_pass);
                randomize_quant_linear(&mut mla.kv_b_proj, &key_value_second_pass);
                randomize_quant_linear(&mut mla.dense, &dense_w);
                if let Some(ref mut g_proj) = mla.g_proj {
                    let g_out = g_proj.out_features;
                    let mut gw = vec![0.0_f32; g_out * TEST_HIDDEN_SIZE];
                    for h in 0..g_out {
                        gw[h * TEST_HIDDEN_SIZE + 30] = 2.0_f32;
                    }
                    randomize_quant_linear(g_proj, &gw);
                }
            }
            AttentionModule::Gqa(_) | AttentionModule::Mamba2(_) | AttentionModule::Rwkv7(_) => {}
        }
    }

    assert!(has_mla, "Seeded model must include MlaAttention");
    assert!(has_kda, "Seeded model must include KdaAttention");
    assert!(has_moe, "Seeded model must include MoeBlock");

    // 3. Seed `lm_head` (`[vocab_size = 128, hidden_size = 64]`):
    // - Tokens `0..60` match their corresponding phase rotor in dims `0..30`.
    // - `POISON_SINK_TOKEN_KDA` (`126`) reads dims `32..48` (KDA recurrent subspace).
    // - `POISON_SINK_TOKEN_MLA` (`127`) reads dims `48..64` (MLA KV subspace).
    let mut head_w = vec![0.0_f32; TEST_VOCAB_SIZE * TEST_HIDDEN_SIZE];
    for tok in 0..(CYCLE_SPAN_LEN as usize) {
        let row = &mut head_w[tok * TEST_HIDDEN_SIZE..(tok + 1) * TEST_HIDDEN_SIZE];
        let pair_idx = tok % 30;
        let sign = if tok < 30 { 1.0_f32 } else { -1.0_f32 };
        row[pair_idx] = 6.0_f32 * sign;
    }
    for d in 32..48 {
        head_w[POISON_SINK_TOKEN_KDA * TEST_HIDDEN_SIZE + d] = 20.0_f32;
    }
    for d in 48..TEST_HIDDEN_SIZE {
        head_w[POISON_SINK_TOKEN_MLA * TEST_HIDDEN_SIZE + d] = 20.0_f32;
    }
    randomize_quant_linear(&mut model.lm_head, &head_w);

    let tokenizer = Arc::new(BpeTokenizer::dummy());
    Ok(Engine::new(Arc::new(model), tokenizer, GenerationConfig::default())?.with_force_cpu(true))
}

/// Build the 64-token code-refactoring prompt where:
/// - Tokens `0..8` (`[16, 17, 18, 19, 100, 101, 102, 103]`) form the partial-match refactor clause
///   at the start of the prompt so when generation reaches `[16, 17]`, `PromptLookupDrafter` (`max_draft_tokens = 6`)
///   proposes `[18, 19, 100, 101, 102, 103]` — matching **2 of 6** draft tokens (`18, 19`) and
///   rejecting the 4 tail draft tokens (`100, 101, 102, 103`).
/// - Tokens `8..64` (`20..60` followed by `0..16`, 56 normal tokens with `-1.5` bias in dims `32..64`)
///   provide the identifier span library and ensure dims `32..64` are strictly negative at the end of prefill.
fn build_refactoring_prompt() -> Vec<u32> {
    let mut prompt = vec![16, 17, 18, 19, 100, 101, 102, 103, 59];
    prompt.extend(20..CYCLE_SPAN_LEN);
    prompt.extend(0..16);
    prompt
}

#[test]
fn test_speculative_greedy_token_identity_and_pass_reduction() -> Result<()> {
    let engine = build_seeded_refactoring_engine()?;
    let prompt = build_refactoring_prompt();
    let prompt_len = prompt.len();
    let gen_len = 128usize;
    let greedy_opts =
        SamplingOptions::from_generation_config(&GenerationConfig::default(), None, true);

    // 1. Baseline M = 1 serial autoregressive decode (`128` forward passes)
    let mut baseline_session = engine.create_session()?;
    let mut baseline_logits = vec![0.0_f32; engine.model.config.vocab_size];
    prefill(
        &engine.model,
        &prompt,
        &mut baseline_session,
        None,
        &mut baseline_logits,
    )?;

    let mut baseline_tokens = Vec::with_capacity(gen_len);
    for _ in 0..gen_len {
        let next_tok = baseline_session.sample_token_step_with_workspace(
            &mut baseline_logits,
            &baseline_session.token_history,
            &greedy_opts,
            None,
            None,
        )?;
        decode_step(
            &engine.model,
            next_tok,
            &mut baseline_session,
            &mut baseline_logits,
        )?;
        baseline_tokens.push(next_tok);
    }
    assert_eq!(baseline_tokens.len(), gen_len);

    // Verify that >70% of the generated 128 tokens repeat prompt identifiers
    let prompt_repeated_count = baseline_tokens
        .iter()
        .filter(|t| prompt.contains(t))
        .count();
    assert!(
        prompt_repeated_count * 100 >= 70 * gen_len,
        "Expected >= 70% of output tokens to repeat prompt identifiers, got {prompt_repeated_count}/{gen_len}"
    );

    // 2. Speculative decoding with `PromptLookupDrafter` (`max_draft_tokens = 6`)
    let run_spec_with_policy =
        |drafter: &mut dyn Drafter,
         max_new_tokens: usize,
         policy: &SpeculativeRollbackPolicy|
         -> Result<(Vec<u32>, SpeculativeKvCache, SpeculativeEngineMetrics)> {
            let mut session = engine.create_session()?;
            let mut logits = vec![0.0_f32; engine.model.config.vocab_size];
            prefill(&engine.model, &prompt, &mut session, None, &mut logits)?;
            let mut kv_cache = SpeculativeKvCache::from_session(&session);
            let mut kda_state = KdaStateAnchorController::new();
            let mut engine_metrics = SpeculativeEngineMetrics::default();
            let mut generated_tokens = Vec::with_capacity(max_new_tokens);
            while generated_tokens.len() < max_new_tokens {
                let remaining = max_new_tokens - generated_tokens.len();
                let max_k = policy.max_draft_tokens.min(remaining.saturating_sub(1));
                let drafts = drafter.draft(&session.token_history, max_k);
                let draft_probs: Vec<Option<f32>> =
                    (0..drafts.len()).map(|i| drafter.draft_prob(i)).collect();
                let mut verify_ctx = SpeculativeVerifyContext {
                    model: &engine.model,
                    state: &mut session,
                    current_logits: &mut logits,
                    sampling_options: &greedy_opts,
                    kv_cache: &mut kv_cache,
                    kda_state: &mut kda_state,
                    policy,
                    engine_metrics: &mut engine_metrics,
                };
                let round = verify_speculative_draft_batch_with_probs(
                    &mut verify_ctx,
                    &drafts,
                    &draft_probs,
                    0,
                )?;
                drafter.on_verification_round(round.drafts_accepted, round.drafts_proposed);
                for tok in round.tokens {
                    if generated_tokens.len() < max_new_tokens {
                        generated_tokens.push(tok);
                    }
                }
            }
            Ok((generated_tokens, kv_cache, engine_metrics))
        };

    let mut drafter = PromptLookupDrafter::for_code_lookup();
    let default_policy = SpeculativeRollbackPolicy {
        max_draft_tokens: 6,
        class_s_max_miss_popcount: Some(12),
        truncate_kv_cache_on_reject: true,
        restore_kda_anchor_on_reject: true,
    };

    let (spec_tokens, spec_kv, spec_metrics) =
        run_spec_with_policy(&mut drafter, gen_len, &default_policy)?;

    // Assert 100% element-for-element greedy token identity with M = 1 decode
    assert_eq!(
        spec_tokens, baseline_tokens,
        "Speculative generation with PromptLookupDrafter (max_draft_tokens = 6) must be 100% element-for-element identical to M = 1 decode"
    );

    // Assert forward pass reduction: `engine_metrics.total_forward_passes <= 50` (>= 60% reduction from 128 passes)
    assert!(
        spec_metrics.total_forward_passes <= 50,
        "Expected total_forward_passes <= 50 (>= 60% reduction from 128), got {}",
        spec_metrics.total_forward_passes
    );

    // Assert `kv_cache.seq_len() == prompt_len + 128` with zero leaked draft KV rows
    assert_eq!(
        spec_kv.seq_len(),
        prompt_len + gen_len,
        "Expected kv_cache.seq_len() == prompt_len + 128 ({}), got {}",
        prompt_len + gen_len,
        spec_kv.seq_len()
    );

    // Assert that at least one partial rejection with `2` of `6` draft tokens matched occurred and was rolled back
    assert!(
        spec_metrics.two_of_six_rejection_rounds >= 1,
        "Expected at least one 2-of-6 partial draft rejection round during generation, got {}",
        spec_metrics.two_of_six_rejection_rounds
    );

    // 3. Verify `NgramSessionCache` (64 KiB L1-resident hash table) and `NgramCascadeDrafter`
    let mut standalone_cache = NgramSessionCache::new();
    assert_eq!(standalone_cache.byte_footprint(), NGRAM_SESSION_CACHE_BYTES);
    standalone_cache.observe_sequence(&prompt);
    assert_eq!(standalone_cache.lookup_2gram(0, 1), Some(2));
    assert_eq!(standalone_cache.lookup_3gram(0, 1, 2), Some(3));

    let short_gen_len = 16usize;
    let mut ngram_drafter = NgramCascadeDrafter::new(6);
    assert_eq!(
        ngram_drafter.dynamic_cache.byte_footprint(),
        NGRAM_SESSION_CACHE_BYTES
    );
    let (ngram_tokens, ngram_kv, _) =
        run_spec_with_policy(&mut ngram_drafter, short_gen_len, &default_policy)?;
    assert_eq!(ngram_tokens, &baseline_tokens[..short_gen_len]);
    assert_eq!(ngram_kv.seq_len(), prompt_len + short_gen_len);

    // Verify Class S `miss_mask` popcount capping helper
    assert_eq!(cap_draft_depth_by_miss_mask(6, 0b1111, Some(8)), 6);
    assert_eq!(cap_draft_depth_by_miss_mask(6, 0xFFFF, Some(8)), 3);

    // 4. Verify that skipping `kv_cache.truncate(accepted_seq_len)` or `kda_state.restore_anchor(accepted_seq_len)`
    //    on partial draft rejection (2 of 6 matching) pollutes the state and diverges from baseline M = 1
    //    on the very next forward pass!
    let mut drafter_no_kv_trunc = PromptLookupDrafter::for_code_lookup();
    let policy_no_kv_trunc = SpeculativeRollbackPolicy {
        max_draft_tokens: 6,
        class_s_max_miss_popcount: Some(12),
        truncate_kv_cache_on_reject: false,
        restore_kda_anchor_on_reject: true,
    };
    let (polluted_kv_tokens, polluted_kv_cache, _) =
        run_spec_with_policy(&mut drafter_no_kv_trunc, short_gen_len, &policy_no_kv_trunc)?;
    assert!(
        polluted_kv_tokens != baseline_tokens[..short_gen_len]
            || polluted_kv_cache.seq_len() != prompt_len + short_gen_len,
        "Skipping kv_cache.truncate(accepted_seq_len) on partial draft rejection MUST corrupt generation or leak draft KV rows"
    );

    let mut drafter_no_kda_restore = PromptLookupDrafter::for_code_lookup();
    let policy_no_kda_restore = SpeculativeRollbackPolicy {
        max_draft_tokens: 6,
        class_s_max_miss_popcount: Some(12),
        truncate_kv_cache_on_reject: true,
        restore_kda_anchor_on_reject: false,
    };
    let (polluted_kda_tokens, _, _) = run_spec_with_policy(
        &mut drafter_no_kda_restore,
        short_gen_len,
        &policy_no_kda_restore,
    )?;
    assert_ne!(
        polluted_kda_tokens,
        &baseline_tokens[..short_gen_len],
        "Skipping kda_state.restore_anchor(accepted_seq_len) on partial draft rejection MUST corrupt KDA recurrent state and fail token identity"
    );

    Ok(())
}

#[test]
fn test_leviathan_rejection_sampling_and_residual_resampling() -> Result<()> {
    let engine = build_seeded_refactoring_engine()?;
    let session = engine.create_session()?;
    let stochastic_opts = SamplingOptions {
        temperature: 1.0,
        top_k: None,
        top_p: None,
        repetition_penalty: None,
        seed: Some(12345),
        greedy: false,
        ..SamplingOptions::default()
    };

    // 1. When target probability p(draft_tok) == 1.0 and q(draft_tok) <= 1.0, min(1, p/q) == 1.0 -> always accepted!
    let mut concentrated_logits = vec![f32::NEG_INFINITY; TEST_VOCAB_SIZE];
    concentrated_logits[7] = 20.0;
    let (acc_high, tok_high) = flm_engine::speculative::leviathan_verify_or_resample(
        &session,
        &mut concentrated_logits,
        &[1, 2, 3],
        7,
        Some(0.5),
        &stochastic_opts,
    )?;
    assert!(acc_high);
    assert_eq!(tok_high, 7);

    // 2. When p(draft_tok) == 0.0 and q(draft_tok) == 1.0, min(1, p/q) == 0.0 -> rejected and resampled from residual p'(x) = norm(max(0, p(x) - q(x)))!
    let mut reject_logits = vec![f32::NEG_INFINITY; TEST_VOCAB_SIZE];
    reject_logits[7] = f32::NEG_INFINITY; // p(7) = 0
    reject_logits[11] = 10.0;
    reject_logits[12] = 10.0;
    let (acc_low, resampled_tok) = flm_engine::speculative::leviathan_verify_or_resample(
        &session,
        &mut reject_logits,
        &[1, 2, 3],
        7,
        Some(1.0),
        &stochastic_opts,
    )?;
    assert!(!acc_low);
    assert!(
        resampled_tok == 11 || resampled_tok == 12,
        "Expected residual resampling from {{11, 12}}, got {resampled_tok}"
    );
    Ok(())
}
