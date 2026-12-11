// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L137.D.1`:
//! - `ExternalModelDrafter` & tokenizer compatibility digest verification (`§5.1`)
//! - `StaticNgramCache` binary persistence & 3-tier `NgramCascadeDrafter` (`§5.2`)
//! - `ReasoningBudget` FSM (`Idle -> Counting -> WaitingUtf8 -> Forcing -> Idle`) & `ThinkingDfa` integration (`§5.3`)
//! - `Engine` speculative cascade & `Class S` MoE union verification wiring (`§5.1`)
#![cfg(test)]

use std::sync::Arc;

use flm_common::{GenerationConfig, Result, TokenId};
use flm_engine::{
    CompiledSchema, Engine, ModelConfig, SamplingOptions, SpeculativeDepthController,
    SpeculativeOptions, ThinkingDfa,
    constrained::{
        MAX_UTF8_CONTINUATION_TOKENS, ReasoningBudget, ReasoningBudgetState, ThinkingPhase,
    },
    speculative::{
        Drafter, ExternalDraftConfig, ExternalModelDrafter, NgramCascadeDrafter, NgramSessionCache,
        NgramTier, PromptLookupDrafter, SpeculativeCascadeDrafter, SpeculativeRollbackPolicy,
        SpeculativeTier, StaticNgramCache, StreamingHealthSnapshot, compute_tokenizer_digest,
        tokenizer_digest, verify_tokenizer_digest,
    },
};
use flm_model::BatchedPrerouter;
use flm_ops::CpuDevice;
use flm_tokenizer::{DecodeOptions, EncodeOptions, EncodeScratch, Tokenizer};

#[derive(Debug, Clone)]
struct SyntheticTokenizer {
    pieces: Vec<Vec<u8>>,
    eos_id: u32,
    bos_id: u32,
}

impl SyntheticTokenizer {
    fn new_reasoning_vocab() -> Self {
        let pieces: Vec<Vec<u8>> = vec![
            b"<unk>".to_vec(),         // 0
            b"<think>".to_vec(),       // 1: open thinking tag
            b"\n".to_vec(),            // 2: close_seq[0]
            b"</think>".to_vec(),      // 3: close_seq[1]
            b"\n".to_vec(),            // 4: close_seq[2]
            b"step ".to_vec(),         // 5: ASCII reasoning
            b"alpha=".to_vec(),        // 6: ASCII reasoning
            b"1 ".to_vec(),            // 7: ASCII reasoning
            b"2 ".to_vec(),            // 8: ASCII reasoning
            "é".as_bytes().to_vec(),   // 9: complete 2-byte UTF-8 [0xC3, 0xA9]
            "€".as_bytes().to_vec(),   // 10: complete 3-byte UTF-8 [0xE2, 0x82, 0xAC]
            "🦀".as_bytes().to_vec(),  // 11: complete 4-byte UTF-8 [0xF0, 0x9F, 0xA6, 0x80]
            vec![0xC3],                // 12: 2-byte UTF-8 lead byte
            vec![0xA9],                // 13: 2-byte UTF-8 continuation byte
            vec![0xE2],                // 14: 3-byte UTF-8 lead byte
            vec![0x82],                // 15: 3-byte UTF-8 middle continuation byte
            vec![0xAC],                // 16: 3-byte UTF-8 final continuation byte
            vec![0xF0],                // 17: 4-byte UTF-8 lead byte
            vec![0x9F],                // 18: 4-byte UTF-8 2nd byte
            vec![0xA6],                // 19: 4-byte UTF-8 3rd byte
            vec![0x80],                // 20: 4-byte UTF-8 4th byte
            vec![0xE2, 0x82],          // 21: 3-byte UTF-8 2-byte prefix
            vec![0xF0, 0x9F],          // 22: 4-byte UTF-8 2-byte prefix
            vec![0xF0, 0x9F, 0xA6],    // 23: 4-byte UTF-8 3-byte prefix
            b"{\"ok\":true}".to_vec(), // 24: post-thinking JSON
            b"</s>".to_vec(),          // 25: EOS
        ];
        Self {
            pieces,
            eos_id: 25,
            bos_id: 0,
        }
    }

    fn new_with_salt(vocab_size: usize, salt: u8) -> Self {
        let mut pieces = Vec::with_capacity(vocab_size);
        for idx in 0..vocab_size {
            let rem_b = match u8::try_from(idx % 251).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            let low_b = match u8::try_from(idx & 0xFF).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            let b = rem_b.wrapping_add(salt);
            pieces.push(vec![b't', b, low_b]);
        }
        let eos_id = match u32::try_from(vocab_size.saturating_sub(1)).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        Self {
            pieces,
            eos_id,
            bos_id: 0,
        }
    }
}

impl Tokenizer for SyntheticTokenizer {
    fn encode_into(
        &self,
        text: &str,
        _options: EncodeOptions,
        _scratch: &mut EncodeScratch,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        for b in text.as_bytes() {
            let id = u32::from(*b) % u32::try_from(self.pieces.len().max(1)).unwrap_or(1);
            out.push(id);
        }
        Ok(())
    }

    fn decode_into(&self, ids: &[u32], _options: DecodeOptions, out: &mut Vec<u8>) -> Result<()> {
        for &id in ids {
            if let Some(piece) = self.pieces.get(id as usize) {
                out.extend_from_slice(piece);
            }
        }
        Ok(())
    }

    fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    fn eos_token_id(&self) -> Option<u32> {
        Some(self.eos_id)
    }

    fn bos_token_id(&self) -> Option<u32> {
        Some(self.bos_id)
    }
}

fn tiny_model_config(vocab_size: usize) -> Result<ModelConfig> {
    let json = format!(
        r#"{{
            "eos_token_id": {},
            "first_k_dense_replace": 1,
            "head_dim": 8,
            "hidden_act": "silu",
            "hidden_size": 16,
            "intermediate_size": 32,
            "layer_group_size": 1,
            "max_position_embeddings": 128,
            "moe_intermediate_size": 16,
            "moe_shared_expert_intermediate_size": 16,
            "n_group": 1,
            "num_attention_heads": 2,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "num_hidden_layers": 2,
            "num_key_value_heads": 2,
            "qk_head_dim": 8,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "rotary_dim": 8,
            "routed_scaling_factor": 1.0,
            "score_function": "sigmoid",
            "topk_group": 1,
            "topk_method": "greedy",
            "v_head_dim": 8,
            "vocab_size": {}
        }}"#,
        vocab_size.saturating_sub(1),
        vocab_size
    );
    ModelConfig::from_json_str(&json)
}

fn argmax_id(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    u32::try_from(best_idx).unwrap_or(0)
}

#[test]
fn test_reasoning_budget_forces_close() -> Result<()> {
    let tok = SyntheticTokenizer::new_reasoning_vocab();
    let close_sequence = vec![TokenId::new(2), TokenId::new(3), TokenId::new(4)]; // \n</think>\n
    let budget_limit = 32i32;
    let max_allowed_after_open = usize::try_from(budget_limit).unwrap_or(32)
        + usize::from(MAX_UTF8_CONTINUATION_TOKENS)
        + close_sequence.len();

    let mut waiting_utf8_triggered_runs = 0usize;

    for seed in 0u64..100u64 {
        let mut dfa = ThinkingDfa::new(CompiledSchema::json_object()).with_reasoning_budget(
            ReasoningBudget::new(Some(budget_limit), close_sequence.clone())
                .with_vocab_bytes(tok.pieces.clone()),
        );

        // Emit `<think>` (token 1) to transition `Idle -> Counting`.
        dfa.feed_token_bytes(TokenId::new(1), &tok.pieces[1])?;
        assert_eq!(
            dfa.reasoning_budget().map(ReasoningBudget::state),
            Some(ReasoningBudgetState::Counting)
        );
        assert_eq!(
            dfa.reasoning_budget().map(ReasoningBudget::remaining),
            Some(budget_limit)
        );

        let mut raw_reasoning_and_close_bytes = Vec::new();
        let mut steps_after_open = 0usize;
        let mut closed_at_step = None;
        let mut rng_state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);

        for step in 0..(max_allowed_after_open + 8) {
            rng_state = rng_state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);

            // Build synthetic logits where `</think>` (token 3) and EOS (token 25) have very negative
            // logits (-50.0) so `</think>` can ONLY be emitted if `ReasoningBudget` enters `Forcing` (Gate R).
            let mut logits = vec![-50.0_f32; tok.pieces.len()];
            for (id, val) in logits.iter_mut().enumerate().take(23 + 1).skip(5) {
                let pseudo = u16::try_from((rng_state >> ((id % 7) * 5)) & 0x3F).unwrap_or(1);
                *val = f32::from(pseudo) * 0.1_f32;
            }

            // On step 31 (the 32nd reasoning token, where `remaining` hits 0) for half the seeds,
            // boost a multi-byte UTF-8 lead/prefix token (2-byte, 3-byte, or 4-byte) so `WaitingUtf8` is tested.
            if step == 31 && seed % 2 == 0 {
                let split_lead = match seed % 6 {
                    0 => 12, // [0xC3] (needs 1 continuation byte)
                    2 => 14, // [0xE2] (needs 2 continuation bytes)
                    _ => 17, // [0xF0] (needs 3 continuation bytes)
                };
                logits[split_lead] = 25.0_f32;
            }

            if dfa.reasoning_budget().map(ReasoningBudget::state)
                == Some(ReasoningBudgetState::WaitingUtf8)
            {
                waiting_utf8_triggered_runs += 1;
                // Prefer single-byte continuation tokens [13, 15, 16, 18, 19, 20] so multi-step continuation is exercised.
                for &cont_id in &[13usize, 15, 16, 18, 19, 20] {
                    logits[cont_id] = 15.0_f32;
                }
            }

            dfa.apply_reasoning_budget_to_logits(&mut logits);
            let chosen = argmax_id(&logits);
            let piece = &tok.pieces[chosen as usize];
            raw_reasoning_and_close_bytes.extend_from_slice(piece);
            steps_after_open += 1;

            dfa.feed_token_bytes(TokenId::new(chosen), piece)?;

            if !dfa.is_thinking_mode()
                && dfa.reasoning_budget().map(ReasoningBudget::state)
                    == Some(ReasoningBudgetState::Idle)
            {
                closed_at_step = Some(steps_after_open);
                break;
            }
        }

        let close_pos = closed_at_step.expect("ReasoningBudget must force </think> close");
        assert!(
            close_pos <= max_allowed_after_open,
            "seed {seed}: close_pos {close_pos} exceeded max_allowed_after_open {max_allowed_after_open}"
        );

        let emitted_str = std::str::from_utf8(&raw_reasoning_and_close_bytes)
            .expect("emitted reasoning + forced close byte stream must be valid UTF-8");
        assert!(
            emitted_str.ends_with("\n</think>\n"),
            "seed {seed}: expected emitted stream to end with '\\n</think>\\n', got {emitted_str:?}"
        );

        // Post-thinking JSON token must now be accepted by `ThinkingDfa`.
        dfa.feed_token_bytes(TokenId::new(24), &tok.pieces[24])?;
        assert!(dfa.is_accepting());
    }

    assert!(
        waiting_utf8_triggered_runs >= 50,
        "WaitingUtf8 must be exercised across split UTF-8 seeds"
    );

    // Verify `budget = Some(0)` transitions `Idle -> Forcing` immediately upon `<think>`.
    let mut zero_budget =
        ReasoningBudget::new(Some(0), close_sequence.clone()).with_vocab_bytes(tok.pieces.clone());
    zero_budget.advance_token_bytes(TokenId::new(1), b"<think>");
    assert_eq!(zero_budget.state(), ReasoningBudgetState::Forcing);
    for (idx, &expected_id) in close_sequence.iter().enumerate() {
        assert_eq!(zero_budget.forcing_cursor(), idx);
        let mut logits = vec![1.0_f32; tok.pieces.len()];
        zero_budget.apply_to_logits(&mut logits);
        assert_eq!(argmax_id(&logits), expected_id.get());
        zero_budget.advance_token_bytes(expected_id, &tok.pieces[expected_id.get() as usize]);
    }
    assert_eq!(zero_budget.state(), ReasoningBudgetState::Idle);

    // Verify speculative `rollback(n)` restores `Counting` state and `remaining` budget.
    let mut rollback_dfa = ThinkingDfa::new(CompiledSchema::json_object()).with_reasoning_budget(
        ReasoningBudget::new(Some(2), close_sequence).with_vocab_bytes(tok.pieces.clone()),
    );
    rollback_dfa.feed_token_bytes(TokenId::new(1), b"<think>")?;
    rollback_dfa.feed_token_bytes(TokenId::new(5), b"step ")?;
    rollback_dfa.feed_token_bytes(TokenId::new(6), b"alpha=")?;
    assert_eq!(
        rollback_dfa.reasoning_budget().map(ReasoningBudget::state),
        Some(ReasoningBudgetState::Forcing)
    );
    rollback_dfa.rollback(1);
    assert_eq!(
        rollback_dfa.reasoning_budget().map(ReasoningBudget::state),
        Some(ReasoningBudgetState::Counting)
    );
    assert_eq!(
        rollback_dfa
            .reasoning_budget()
            .map(ReasoningBudget::remaining),
        Some(1)
    );
    assert_eq!(
        rollback_dfa.phase(),
        ThinkingPhase::Thinking { ac_state: 0 }
    );

    Ok(())
}

#[test]
fn test_external_model_drafter_and_tokenizer_digest_check() -> Result<()> {
    let vocab_size = 64usize;
    let cfg = tiny_model_config(vocab_size)?;
    let tok_a: Arc<dyn Tokenizer> = Arc::new(SyntheticTokenizer::new_with_salt(vocab_size, 0));
    let tok_b: Arc<dyn Tokenizer> = Arc::new(SyntheticTokenizer::new_with_salt(vocab_size, 7));

    let digest_a = tokenizer_digest(tok_a.as_ref());
    let digest_b = compute_tokenizer_digest(tok_b.as_ref());
    assert_ne!(digest_a, digest_b);

    // Incompatible tokenizer digests must fail loud with both hex digests in the error message.
    let mismatch_err = verify_tokenizer_digest(digest_a, digest_b)
        .expect_err("mismatched tokenizer digests must fail");
    let err_msg = mismatch_err.to_string();
    assert!(err_msg.contains(&format!("{digest_a:#018x}")));
    assert!(err_msg.contains(&format!("{digest_b:#018x}")));

    let target_engine = Engine::with_dummy(Arc::new(CpuDevice::new()), &cfg, Arc::clone(&tok_a))?;
    let bad_draft_engine =
        Engine::with_dummy(Arc::new(CpuDevice::new()), &cfg, Arc::clone(&tok_b))?;
    assert!(
        ExternalModelDrafter::from_engines(&target_engine, &bad_draft_engine, 4, 1, 0.0).is_err()
    );

    // Compatible draft engine succeeds and supports `prefill_prompt`, `propose`, and `commit` KV truncation.
    let good_draft_engine = Engine::with_dummy(Arc::new(CpuDevice::new()), &cfg, tok_a)?;
    let mut drafter =
        ExternalModelDrafter::from_engines(&target_engine, &good_draft_engine, 4, 1, 0.0)?;
    assert_eq!(drafter.tokenizer_digest(), digest_a);

    let prompt = vec![1u32, 2, 3, 4, 5];
    let pos_0 = drafter.prefill_prompt(&prompt)?;
    assert_eq!(pos_0, prompt.len());
    assert_eq!(drafter.kv_seq_len(), pos_0);

    let proposed = drafter.propose(&prompt, 4)?;
    assert_eq!(proposed.len(), 4);
    assert_eq!(drafter.kv_seq_len(), pos_0 + 4);

    // Simulate target verification accepting 2 of 4 draft tokens + 1 bonus token (token 9).
    let committed_len = drafter.commit(2, 9)?;
    assert_eq!(committed_len, pos_0 + 2 + 1);
    assert_eq!(drafter.kv_seq_len(), pos_0 + 3);
    assert_eq!(drafter.session().token_history.len(), pos_0 + 3);

    Ok(())
}

#[test]
fn test_static_ngram_cache_and_3tier_cascade_drafter() -> Result<()> {
    // Corpus sequence representing common code-editing token idioms that are NOT in the short prompt prefix.
    let corpus_seq = vec![
        10u32, 11, 12, 13, 14, 15, 16, 17, 10, 11, 12, 13, 14, 15, 16, 17, 20, 21, 22, 23, 24, 25,
        20, 21, 22, 23, 24, 25,
    ];
    let static_cache = StaticNgramCache::from_corpus_tokens(&corpus_seq).with_min_hit_count(2);
    assert!(static_cache.populated_entries() > 0);
    assert_eq!(static_cache.lookup_4gram(10, 11, 12, 13), Some((14, 2)));
    assert_eq!(static_cache.lookup_3gram(11, 12, 13), Some((14, 2)));
    assert_eq!(static_cache.lookup_2gram(12, 13), Some((14, 2)));

    // Save and load `StaticNgramCache` via versioned binary format with checksum verification.
    let tmp_dir = std::env::temp_dir();
    let static_path = tmp_dir.join("test_l137_static_ngram.flmngram");
    static_cache.save_to_file(&static_path)?;
    let loaded_static = StaticNgramCache::load_from_file(&static_path)?;
    let _removed_static = std::fs::remove_file(&static_path);
    assert_eq!(
        loaded_static.draft_continuation(&[10, 11, 12, 13], 4),
        vec![14, 15, 16, 17]
    );

    // Flipping a payload byte must fail checksum verification.
    let mut corrupted = static_cache.to_bytes();
    if let Some(last) = corrupted.last_mut() {
        *last ^= 0xFF;
    }
    assert!(StaticNgramCache::from_bytes(&corrupted).is_err());

    // Verify `NgramSessionCache` binary save/load roundtrip.
    let mut dyn_cache = NgramSessionCache::new();
    dyn_cache.observe_sequence(&[30, 31, 32, 33, 34]);
    let dyn_path = tmp_dir.join("test_l137_dynamic_ngram.flmdyng");
    dyn_cache.save_to_file(&dyn_path)?;
    let loaded_dyn = NgramSessionCache::load_from_file(&dyn_path)?;
    let _removed_dyn = std::fs::remove_file(&dyn_path);
    assert_eq!(
        loaded_dyn.draft_continuation(&[30, 31, 32], 2),
        vec![33, 34]
    );

    // Verify 3-tier priority (`Context -> Dynamic -> Static`) in `NgramCascadeDrafter`.
    let mut cascade_ngram = NgramCascadeDrafter::new(4)
        .with_static_cache(loaded_static)
        .with_dynamic_cache(loaded_dyn);

    // 1. Suffix `[10, 11, 12, 13]` appears only once in `history`, not in `dynamic`, but in `static` -> `NgramTier::Static`.
    let (tier_s, draft_s) = cascade_ngram.draft_with_tier(&[1, 2, 10, 11, 12, 13], 4);
    assert_eq!(tier_s, Some(NgramTier::Static));
    assert_eq!(draft_s, vec![14, 15, 16, 17]);

    // 2. Suffix `[30, 31, 32]` appears in `dynamic` -> `NgramTier::Dynamic` preempts `Static`.
    let (tier_d, draft_d) = cascade_ngram.draft_with_tier(&[1, 2, 30, 31, 32], 2);
    assert_eq!(tier_d, Some(NgramTier::Dynamic));
    assert_eq!(draft_d, vec![33, 34]);

    // 3. Suffix `[40, 41, 42]` appears earlier in `history` (Context) -> `NgramTier::Context` preempts `Dynamic` and `Static`.
    let (tier_c, draft_c) = cascade_ngram.draft_with_tier(&[40, 41, 42, 99, 100, 1, 40, 41, 42], 2);
    assert_eq!(tier_c, Some(NgramTier::Context));
    assert_eq!(draft_c, vec![99, 100]);

    // Code-editing fixture acceptance comparison: `NgramCascadeDrafter` vs `PromptLookupDrafter` alone.
    let mut prompt_only = PromptLookupDrafter::new(4, 2);
    let queries: &[(&[u32], &[u32])] = &[
        (&[1, 10, 11, 12, 13], &[14, 15, 16, 17]),
        (&[2, 20, 21, 22, 23], &[24, 25]),
        (&[3, 30, 31, 32], &[33, 34]),
        (&[40, 41, 42, 99, 100, 40, 41, 42], &[99, 100]),
    ];
    let mut prompt_hits = 0usize;
    let mut cascade_hits = 0usize;
    let mut total_expected = 0usize;
    for &(hist, expected) in queries {
        total_expected += expected.len();
        let p_draft = prompt_only.draft(hist, expected.len());
        prompt_hits += p_draft
            .iter()
            .zip(expected.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let c_draft = cascade_ngram.draft(hist, expected.len());
        cascade_hits += c_draft
            .iter()
            .zip(expected.iter())
            .take_while(|(a, b)| a == b)
            .count();
    }
    let total_exp_u32 = u32::try_from(total_expected).unwrap_or(1);
    let prompt_hits_u32 = match u32::try_from(prompt_hits).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let cascade_hits_u32 = match u32::try_from(cascade_hits).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let prompt_rate = f64::from(prompt_hits_u32) / f64::from(total_exp_u32);
    let cascade_rate = f64::from(cascade_hits_u32) / f64::from(total_exp_u32);
    assert!(
        cascade_rate >= prompt_rate + 0.15,
        "expected NgramCascadeDrafter acceptance rate ({cascade_rate:.2}) >= PromptLookupDrafter ({prompt_rate:.2}) + 0.15"
    );

    Ok(())
}

#[test]
fn test_speculative_generator_wires_cascade_and_moe_union() -> Result<()> {
    let vocab_size = 32usize;
    let cfg = tiny_model_config(vocab_size)?;
    let tok: Arc<dyn Tokenizer> = Arc::new(SyntheticTokenizer::new_with_salt(vocab_size, 0));
    let engine = Engine::with_dummy(Arc::new(CpuDevice::new()), &cfg, Arc::clone(&tok))?;
    let draft_engine = Engine::with_dummy(Arc::new(CpuDevice::new()), &cfg, tok)?;

    let static_cache = StaticNgramCache::from_corpus_tokens(&[1, 2, 3, 0, 0, 0, 1, 2, 3, 0, 0, 0])
        .with_min_hit_count(1);
    let ext_drafter = ExternalModelDrafter::from_engines(&engine, &draft_engine, 3, 1, 0.0)?;

    let prompt = vec![1u32, 2, 3];
    let gen_cfg = GenerationConfig {
        max_new_tokens: Some(6),
        ..GenerationConfig::default()
    };
    let spec_opts = SpeculativeOptions {
        cfg_override: Some(&gen_cfg),
        max_tokens: Some(6),
        seed: Some(42),
        greedy: true,
    };

    // 1. `Engine::speculative_cascade_generator`
    let cascade_gen = engine.speculative_cascade_generator(
        &prompt,
        Some(static_cache.clone()),
        Some(ext_drafter),
        3,
        spec_opts,
    )?;
    let cascade_tokens: Vec<u32> = cascade_gen.collect::<Result<Vec<u32>>>()?;
    assert_ne!(cascade_tokens.len(), 0);

    // 2. `Engine::speculative_ngram_cascade_generator`
    let ngram_gen =
        engine.speculative_ngram_cascade_generator(&prompt, static_cache.clone(), 3, spec_opts)?;
    let ngram_tokens: Vec<u32> = ngram_gen.collect::<Result<Vec<u32>>>()?;
    assert_eq!(ngram_tokens, cascade_tokens);

    // 3. `Engine::speculative_external_model_generator`
    let ext_gen = engine.speculative_external_model_generator(
        &prompt,
        &draft_engine,
        ExternalDraftConfig {
            draft_k: 3,
            draft_min: 1,
            draft_p_min: 0.0,
        },
        spec_opts,
    )?;
    let ext_tokens: Vec<u32> = ext_gen.collect::<Result<Vec<u32>>>()?;
    assert_eq!(ext_tokens, cascade_tokens);

    // 4. `Engine::generate_speculative_cascade_with_moe_union`
    let ext_for_cascade = ExternalModelDrafter::from_engines(&engine, &draft_engine, 3, 1, 0.0)?;
    let mut cascade = SpeculativeCascadeDrafter::new()
        .with_static_ngram_cache(static_cache)
        .with_external_drafter(ext_for_cascade);
    let mut depth_ctrl = SpeculativeDepthController::new(4);
    let health = StreamingHealthSnapshot::new(0.95, 0, 0.0);
    let feat_dim = cfg.hidden_size + 2 * cfg.num_experts;
    let prerouter = BatchedPrerouter {
        owner_layers: vec![0],
        feat_dim,
        hidden_dim: 8,
        num_experts: cfg.num_experts,
        linear_init: vec![0.01_f32; cfg.num_experts * feat_dim],
        fc1: vec![0.01_f32; 8 * feat_dim],
        fc2: vec![0.01_f32; cfg.num_experts * 8],
    };
    let sampling_options = SamplingOptions::greedy();
    let policy = SpeculativeRollbackPolicy::default();

    let (moe_out, reports) = engine.generate_speculative_cascade_with_moe_union(
        &prompt,
        6,
        &mut cascade,
        &mut depth_ctrl,
        (&health, &prerouter),
        (&sampling_options, &policy),
    )?;
    assert_eq!(moe_out.generated_tokens.len(), 6);
    assert!(!reports.is_empty());
    assert!(matches!(
        reports[0].cascade_draft.tier_used,
        SpeculativeTier::PromptLookup | SpeculativeTier::ExternalModel
    ));

    Ok(())
}
