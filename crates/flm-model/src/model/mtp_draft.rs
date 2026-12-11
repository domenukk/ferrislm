//! Teacher-forced KV prefill and multi-step self-speculative drafting for in-model
//! [`NativeMtpModule`] layers on [`Model`].

use flm_common::{Error, Result};

use super::{AttentionModule, Model};
use crate::modules::mtp::{NativeMtpModule, NativeMtpState, forward_quant_linear_prefix_rows};

/// Greedy argmax over a single vocabulary logit vector (`0` on empty/non-finite fallback).
#[must_use]
pub fn argmax_mtp_logits(logits: &[f32]) -> u32 {
    let mut best_val = f32::NEG_INFINITY;
    let mut best_idx = 0usize;
    for (idx, &val) in logits.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    match u32::try_from(best_idx) {
        Ok(tok) => tok,
        Err(err) => {
            tracing::warn!(best_idx, error = %err, "MTP argmax token index overflowed u32");
            0
        }
    }
}

impl Model {
    /// Attach loaded in-model Multi-Token Prediction (`MTP` / `nextn`) modules to this model.
    #[must_use]
    pub fn with_mtp_layers(mut self, mtp_layers: Vec<NativeMtpModule>) -> Self {
        self.mtp_layers = mtp_layers;
        self.sync_spec_to_mtp_layers();
        self
    }

    pub(crate) fn sync_spec_to_mtp_layers(&mut self) {
        let attn_mult = self.spec.quirks.attention_multiplier();
        for mtp in &mut self.mtp_layers {
            for layer in mtp.decoder_layers_mut() {
                let AttentionModule::Gqa(ref mut gqa) = layer.attention else {
                    continue;
                };
                if gqa.inv_freqs().is_empty() {
                    let mut layer_rope = self.spec.rope.clone();
                    layer_rope.theta = gqa.rope_theta;
                    *gqa = gqa.clone().with_rope_spec(&layer_rope);
                }
                if let Some(scale) = attn_mult {
                    *gqa = gqa.clone().with_attention_scale(scale);
                }
            }
        }
    }

    /// Returns `true` when this model has at least one active loaded [`NativeMtpModule`].
    #[must_use]
    pub const fn has_mtp(&self) -> bool {
        !self.mtp_layers.is_empty()
    }

    /// Returns the number of loaded in-model [`NativeMtpModule`] predictor blocks.
    #[must_use]
    pub const fn mtp_layer_count(&self) -> usize {
        self.mtp_layers.len()
    }

    /// Returns total host-resident weight bytes across all loaded [`NativeMtpModule`]s.
    #[must_use]
    pub fn mtp_host_bytes(&self) -> usize {
        self.mtp_layers
            .iter()
            .fold(0usize, |acc, m| acc.saturating_add(m.host_bytes()))
    }

    /// Allocates a fresh KV-consistent [`NativeMtpState`] matching [`Self::mtp_layers`].
    #[must_use]
    pub fn new_mtp_state(&self) -> NativeMtpState {
        NativeMtpState::for_modules(
            &self.mtp_layers,
            self.config.hidden_size,
            self.config.vocab_size,
        )
    }

    fn embed_single_token_for_mtp(&self, token_id: u32, out_embed: &mut [f32]) -> Result<()> {
        self.word_embeddings
            .embed_gather(core::slice::from_ref(&token_id), None, out_embed)?;
        if let Some(mult) = self.embedding_multiplier() {
            for val in out_embed.iter_mut() {
                *val *= mult;
            }
        }
        if let Some(ext) = self.gemma4_ext.as_deref() {
            for val in out_embed.iter_mut() {
                *val *= ext.embed_scale;
            }
        }
        Ok(())
    }

    fn run_mtp_module_hidden(
        &self,
        mod_idx: usize,
        token_id: u32,
        prev_hidden: Option<&[f32]>,
        state: &mut NativeMtpState,
    ) -> Result<()> {
        let hidden = self.config.hidden_size;
        let Some(mtp_mod) = self.mtp_layers.get(mod_idx) else {
            return Err(Error::Config(format!(
                "MTP module index {mod_idx} out of bounds (count={})",
                self.mtp_layers.len()
            )));
        };
        state.scratch.ensure_dims(hidden);
        self.embed_single_token_for_mtp(token_id, &mut state.scratch.embed)?;
        let res_mult = self.residual_multiplier();
        let (layer_states, kda_snaps, scratch) = state.module_slices_and_scratch(mod_idx)?;
        mtp_mod.forward_scratch_step(prev_hidden, layer_states, kda_snaps, res_mult, scratch)?;
        Self::apply_t1_guard_bound(
            &mut scratch.h_cur,
            &self.clip_guard_counter,
            self.hidden_clip,
        );
        Ok(())
    }

    fn project_mtp_module_logits(
        &self,
        mod_idx: usize,
        state: &mut NativeMtpState,
        logits_out: &mut [f32],
    ) -> Result<()> {
        let vocab = self.config.vocab_size;
        if logits_out.len() != vocab {
            return Err(Error::InvalidShape(format!(
                "MTP logits buffer holds {} elements, expected vocab_size {vocab}",
                logits_out.len()
            )));
        }
        let Some(mtp_mod) = self.mtp_layers.get(mod_idx) else {
            return Err(Error::Config(format!(
                "MTP module index {mod_idx} out of bounds (count={})",
                self.mtp_layers.len()
            )));
        };
        mtp_mod
            .head_norm
            .forward(&state.scratch.h_cur, &mut state.scratch.head_normed);
        if let Some(ref dedicated_head) = mtp_mod.shared_head {
            dedicated_head.forward(&state.scratch.head_normed, logits_out);
            self.apply_final_logit_softcap(logits_out);
        } else {
            self.project_final_head(&state.scratch.head_normed, logits_out);
        }
        Ok(())
    }

    /// Projects `state.scratch.h_cur` onto `0..active_vocab` rows (`draftVocab = 65_536` when
    /// sliced mode is active and no full-vocab `LoRA` overlay is attached), returning `active_vocab`.
    fn project_mtp_module_draft_logits(
        &self,
        mod_idx: usize,
        state: &mut NativeMtpState,
        logits_out: &mut Vec<f32>,
    ) -> Result<usize> {
        let vocab = self.config.vocab_size;
        let Some(mtp_mod) = self.mtp_layers.get(mod_idx) else {
            return Err(Error::Config(format!(
                "MTP module index {mod_idx} out of bounds (count={})",
                self.mtp_layers.len()
            )));
        };
        let target_head = mtp_mod.shared_head.as_ref().unwrap_or(&self.lm_head);
        let has_shared_lora = mtp_mod.shared_head.is_none() && self.lm_head_lora.is_some();
        let active_rows = if has_shared_lora {
            vocab
        } else {
            state.active_projection_vocab(vocab)
        };
        if logits_out.len() < active_rows {
            logits_out.resize(active_rows, 0.0);
        }
        mtp_mod
            .head_norm
            .forward(&state.scratch.h_cur, &mut state.scratch.head_normed);
        let computed_rows = if has_shared_lora {
            let logits_len = logits_out.len();
            let full_dst = logits_out.get_mut(..vocab).ok_or_else(|| {
                Error::InvalidShape(format!(
                    "MTP logits scratch len {logits_len} < vocab {vocab}",
                ))
            })?;
            self.project_final_head(&state.scratch.head_normed, full_dst);
            vocab
        } else {
            let rows = forward_quant_linear_prefix_rows(
                target_head,
                &state.scratch.head_normed,
                active_rows,
                logits_out,
            )?;
            if let Some(active_slice) = logits_out.get_mut(..rows) {
                self.apply_final_logit_softcap(active_slice);
            }
            rows
        };
        state.record_head_projection(computed_rows);
        Ok(computed_rows)
    }

    /// Commits one verified teacher-forced transition `(next_token_id, prev_hidden)` into `state`,
    /// advancing `state.committed_pos` by `1` so causal `MTP` attention covers every verified step.
    ///
    /// For multi-module `MTP` (`mtp_layers.len() > 1`), also cascades the prior step's pending
    /// intermediate hidden state `h^{(m)}` combined with `next_token_id` through predictor `m`.
    ///
    /// # Errors
    /// Returns [`Error`] on shape mismatch or layer execution failure.
    pub fn commit_mtp_verified_step(
        &self,
        next_token_id: u32,
        prev_hidden: &[f32],
        state: &mut NativeMtpState,
    ) -> Result<()> {
        if self.mtp_layers.is_empty() {
            return Ok(());
        }
        let hidden = self.config.hidden_size;
        if prev_hidden.len() != hidden {
            return Err(Error::InvalidShape(format!(
                "Model::commit_mtp_verified_step expected hidden {hidden}, got {}",
                prev_hidden.len()
            )));
        }
        let mod_count = self.mtp_layers.len();
        // Advance higher-order predictors `m = mod_count - 1 ..= 1` using the prior step's output
        // from predictor `m - 1`, paired with the newly verified token `next_token_id`.
        for mod_idx in (1..mod_count).rev() {
            if let Some(prev_chain_h) = state.take_pending_chain(mod_idx - 1) {
                self.run_mtp_module_hidden(mod_idx, next_token_id, Some(&prev_chain_h), state)?;
                if mod_idx + 1 < mod_count {
                    state.store_pending_chain_from_cur(mod_idx);
                }
            }
        }
        // Advance primary predictor `0` on `(embed(next_token_id), prev_hidden)`.
        self.run_mtp_module_hidden(0, next_token_id, Some(prev_hidden), state)?;
        if mod_count > 1 {
            state.store_pending_chain_from_cur(0);
        }
        state.committed_pos = state.committed_pos.saturating_add(1);
        state.observe_committed_token(next_token_id);
        Ok(())
    }

    /// Teacher-forces an entire verified prompt `prompt_tokens` (`[P]`) with pre-`final_norm`
    /// trunk hidden states `prompt_hiddens` (`[P * hidden_size]`) into `state` (resetting first),
    /// feeding `(prompt_tokens[i + 1], h_i)` at position `i` for `i in 0..P - 1`, and returning
    /// the final trunk hidden state `h_{P - 1}` ready to combine with the first sampled token `t_P`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `prompt_tokens` is empty or `prompt_hiddens` is mis-sized.
    pub fn prefill_mtp_teacher_forced(
        &self,
        prompt_tokens: &[u32],
        prompt_hiddens: &[f32],
        state: &mut NativeMtpState,
    ) -> Result<Vec<f32>> {
        let hidden = self.config.hidden_size;
        if prompt_tokens.is_empty() {
            return Err(Error::InvalidShape(
                "Model::prefill_mtp_teacher_forced requires at least 1 prompt token".to_owned(),
            ));
        }
        let expected_elems = prompt_tokens.len().saturating_mul(hidden);
        if prompt_hiddens.len() != expected_elems {
            return Err(Error::InvalidShape(format!(
                "prompt_hiddens holds {} elements, expected prompt_len ({}) * hidden ({hidden}) = {expected_elems}",
                prompt_hiddens.len(),
                prompt_tokens.len()
            )));
        }
        state.reset();
        if let Some(&first_tok) = prompt_tokens.first() {
            state.observe_verified_token(first_tok);
        }
        if self.mtp_layers.is_empty() {
            let last_start = prompt_tokens.len().saturating_sub(1).saturating_mul(hidden);
            return Ok(prompt_hiddens
                .get(last_start..last_start + hidden)
                .map_or_else(Vec::new, <[f32]>::to_vec));
        }
        for idx in 0..prompt_tokens.len().saturating_sub(1) {
            let Some(&next_tok) = prompt_tokens.get(idx + 1) else {
                break;
            };
            let h_start = idx.saturating_mul(hidden);
            let Some(h_i) = prompt_hiddens.get(h_start..h_start + hidden) else {
                break;
            };
            self.commit_mtp_verified_step(next_tok, h_i, state)?;
        }
        let last_start = prompt_tokens.len().saturating_sub(1).saturating_mul(hidden);
        let last_h = prompt_hiddens
            .get(last_start..last_start + hidden)
            .ok_or_else(|| Error::InvalidShape("missing final prompt hidden slice".to_owned()))?;
        Ok(last_h.to_vec())
    }

    /// Computes next-token `MTP` vocabulary logits for `(last_token, prev_hidden)` without
    /// permanently mutating `state` (rolling back the tentative KV entry before returning).
    ///
    /// # Errors
    /// Returns [`Error`] if the model has no `MTP` layers or buffer shapes mismatch.
    pub fn forward_mtp_step_logits(
        &self,
        last_token: u32,
        prev_hidden: &[f32],
        state: &mut NativeMtpState,
        logits_out: &mut [f32],
    ) -> Result<Vec<f32>> {
        if self.mtp_layers.is_empty() {
            return Err(Error::Config(
                "Model::forward_mtp_step_logits called on model without MTP layers".to_owned(),
            ));
        }
        let saved_lens = state.snapshot_sub_layer_lengths();
        let step_res = (|| -> Result<Vec<f32>> {
            self.run_mtp_module_hidden(0, last_token, Some(prev_hidden), state)?;
            let out_hidden = state.scratch.h_cur.clone();
            self.project_mtp_module_logits(0, state, logits_out)?;
            Ok(out_hidden)
        })();
        state.restore_sub_layer_lengths(&saved_lens)?;
        step_res
    }

    /// Greedily drafts up to `max_draft_tokens` (`K`) speculative continuation tokens
    /// `[hat_t_{p+2}, ..., hat_t_{p+1+K}]` locally in-process with zero network hops:
    ///
    /// - Step `d = 0`: evaluates `mtp_layers[0]` on `(embed(last_token), prev_hidden)` at the
    ///   exact committed KV position `p`.
    /// - Step `d = 1..K - 1`: evaluates dedicated `mtp_layers[d]` when available (after warming
    ///   its causal KV entry at `p - 1`), or autoregressively recycles `mtp_layers[0]` at position
    ///   `p + d` on `(embed(hat_t_{p+1+d}), h^{(d)}_{p+d})`.
    /// - Rolls all tentative `MTP` KV entries back to `state.committed_pos` immediately before
    ///   returning so verification commits only true target-model teacher-forced states.
    ///
    /// # Errors
    /// Returns [`Error`] on shape mismatch or state rollback error.
    pub fn draft_mtp_tokens(
        &self,
        last_token: u32,
        prev_hidden: &[f32],
        state: &mut NativeMtpState,
        max_draft_tokens: usize,
    ) -> Result<Vec<u32>> {
        if max_draft_tokens == 0 || self.mtp_layers.is_empty() {
            return Ok(Vec::new());
        }
        let hidden = self.config.hidden_size;
        let vocab = self.config.vocab_size;
        if prev_hidden.len() != hidden {
            return Err(Error::InvalidShape(format!(
                "Model::draft_mtp_tokens expected prev_hidden of len {hidden}, got {}",
                prev_hidden.len()
            )));
        }
        state.scratch.ensure_dims(hidden);
        let active_init = if self.lm_head_lora.is_some() {
            vocab
        } else {
            state.active_projection_vocab(vocab)
        };
        state.scratch.ensure_vocab(active_init);

        let saved_lens = state.snapshot_sub_layer_lengths();
        let mod_count = self.mtp_layers.len();

        let draft_res = (|| -> Result<Vec<u32>> {
            let mut drafts = Vec::with_capacity(max_draft_tokens);
            let mut cur_token = last_token;
            state.scratch.h_chain.clear();
            state.scratch.h_chain.extend_from_slice(prev_hidden);

            // Track transient chain outputs for catching up multi-module KV caches during drafting
            // without mutating committed `pending_chain_hidden` (skipped when `mod_count == 1`).
            let mut transient_prev: Vec<Option<Vec<f32>>> = if mod_count > 1 {
                (0..mod_count)
                    .map(|m| state.clone_pending_chain(m))
                    .collect()
            } else {
                Vec::new()
            };

            for step_d in 0..max_draft_tokens {
                let target_mod = if step_d < mod_count { step_d } else { 0 };
                if target_mod > 0
                    && let Some(warm_h) = transient_prev
                        .get_mut(target_mod - 1)
                        .and_then(Option::take)
                {
                    let warm_tok = if target_mod == 1 {
                        last_token
                    } else {
                        drafts.get(target_mod - 2).copied().unwrap_or(last_token)
                    };
                    self.run_mtp_module_hidden(target_mod, warm_tok, Some(&warm_h), state)?;
                    if target_mod + 1 < mod_count
                        && let Some(slot) = transient_prev.get_mut(target_mod)
                    {
                        let buf = slot.get_or_insert_with(|| Vec::with_capacity(hidden));
                        buf.clone_from(&state.scratch.h_cur);
                    }
                }

                self.run_mtp_module_hidden(target_mod, cur_token, None, state)?;

                let mut step_logits = std::mem::take(&mut state.scratch.logits);
                let proj_res =
                    self.project_mtp_module_draft_logits(target_mod, state, &mut step_logits);
                state.scratch.logits = step_logits;
                let rows = proj_res?;
                std::mem::swap(&mut state.scratch.h_chain, &mut state.scratch.h_cur);
                let active_slice = state
                    .scratch
                    .logits
                    .get(..rows)
                    .unwrap_or(&state.scratch.logits);
                let next_draft = argmax_mtp_logits(active_slice);

                drafts.push(next_draft);
                cur_token = next_draft;
            }
            Ok(drafts)
        })();

        state.restore_sub_layer_lengths(&saved_lens)?;
        draft_res
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modules::{
        linear::QuantLinear,
        mtp::{
            DEFAULT_MTP_DRAFT_VOCAB, DRAFT_VOCAB_DISABLE_MISS_RATE, DRAFT_VOCAB_REENABLE_MISS_RATE,
            NativeMtpState,
        },
    };

    const QWEN_VOCAB: usize = 248_320;
    const TEST_HIDDEN: usize = 64;
    const TEST_GROUP: usize = 64;

    #[test]
    fn sliced_draft_vocab_computes_3_8x_fewer_rows_and_auto_falls_back_with_hysteresis()
    -> Result<()> {
        let mut state = NativeMtpState::for_modules(&[], TEST_HIDDEN, QWEN_VOCAB);
        assert_eq!(state.draft_vocab(), DEFAULT_MTP_DRAFT_VOCAB);
        assert!(state.is_draft_vocab_sliced_active());
        assert_eq!(
            state.active_projection_vocab(QWEN_VOCAB),
            DEFAULT_MTP_DRAFT_VOCAB
        );
        // 248_320 / 65_536 = 3.789x fewer rows evaluated on low-ID tokens.
        const { assert!(QWEN_VOCAB * 10 > DEFAULT_MTP_DRAFT_VOCAB * 37) };

        // Special ChatML/EOS tokens in top 1,024 IDs never falsely trigger fallback.
        for ctrl in (QWEN_VOCAB - 1_024..QWEN_VOCAB).step_by(17) {
            let ctrl_u32 =
                u32::try_from(ctrl).map_err(|e| Error::InvalidShape(format!("overflow: {e}")))?;
            state.observe_verified_token(ctrl_u32);
        }
        assert!(state.is_draft_vocab_sliced_active());
        assert_eq!(state.draft_vocab_miss_ema(), 0.0);

        // Verify exact row-sliced projection parity against full QuantLinear::forward.
        let full_rows = 256usize;
        let sliced_rows = 64usize;
        let mut w_words = Vec::with_capacity(full_rows * TEST_HIDDEN.div_euclid(8));
        for i in 0..full_rows * TEST_HIDDEN.div_euclid(8) {
            let wi = u32::try_from(i).map_err(|e| Error::InvalidShape(format!("overflow: {e}")))?;
            w_words.push(wi.wrapping_mul(0x9e37_79b1));
        }
        let scales: Vec<half::bf16> = (0..full_rows)
            .map(|r| half::bf16::from_f32(0.02 + (f32::from(u8::try_from(r).unwrap_or(1)) * 0.001)))
            .collect();
        let biases: Vec<half::bf16> = (0..full_rows)
            .map(|r| half::bf16::from_f32(-0.15 + f32::from(u8::try_from(r).unwrap_or(1)) * 0.0005))
            .collect();
        let linear = QuantLinear::new(TEST_HIDDEN, full_rows, TEST_GROUP, w_words, scales, biases);
        let x: Vec<f32> = (0..TEST_HIDDEN)
            .map(|i| (f32::from(u8::try_from(i).unwrap_or(1)) - 32.0) * 0.03)
            .collect();
        let mut full_out = vec![0.0_f32; full_rows];
        linear.forward(&x, &mut full_out);
        let mut sliced_out = vec![f32::NAN; sliced_rows];
        let computed = forward_quant_linear_prefix_rows(&linear, &x, sliced_rows, &mut sliced_out)?;
        assert_eq!(computed, sliced_rows);
        for (idx, (&a, &b)) in sliced_out.iter().zip(full_out.iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1.0e-5,
                "row {idx} mismatch: sliced={a} full={b}"
            );
        }

        // High-ID multilingual tokens (>= 65_536, below top-1024 control range) disable slicing.
        state.observe_verified_token(90_000);
        state.observe_verified_token(120_000);
        assert!(state.draft_vocab_miss_ema() > DRAFT_VOCAB_DISABLE_MISS_RATE);
        assert!(!state.is_draft_vocab_sliced_active());
        assert_eq!(state.active_projection_vocab(QWEN_VOCAB), QWEN_VOCAB);

        // Sustained low-ID tokens drive miss EMA below 2.5% and re-enable sliced projection.
        for tok in 0..64_u32 {
            state.observe_verified_token(tok + 100);
        }
        assert!(state.draft_vocab_miss_ema() < DRAFT_VOCAB_REENABLE_MISS_RATE);
        assert!(state.is_draft_vocab_sliced_active());
        assert_eq!(
            state.active_projection_vocab(QWEN_VOCAB),
            DEFAULT_MTP_DRAFT_VOCAB
        );

        // Explicit with_draft_vocab(0) pins full vocabulary permanently.
        let full_pinned = state.with_draft_vocab(0);
        assert!(!full_pinned.is_draft_vocab_sliced_active());
        assert_eq!(full_pinned.active_projection_vocab(QWEN_VOCAB), QWEN_VOCAB);
        Ok(())
    }

    #[test]
    fn round_boundary_token_is_observed_strictly_once_and_q4_0_repacked_prefix_matches()
    -> Result<()> {
        use gpu_compute::DeviceAlloc;

        // 1. Round-boundary dedup: pending observation suppresses duplicate commit, not repeats.
        let mut st = NativeMtpState::for_modules(&[], TEST_HIDDEN, QWEN_VOCAB);
        st.observe_pending_verified_token(90_000);
        let after_first = st.draft_vocab_miss_ema();
        assert!((after_first - crate::modules::mtp::DRAFT_VOCAB_EMA_ALPHA).abs() <= 1.0e-7);
        st.observe_committed_token(90_000);
        assert!((st.draft_vocab_miss_ema() - after_first).abs() <= 1.0e-7);
        // Second identical consecutive token MUST be observed once more.
        st.observe_committed_token(90_000);
        assert!(st.draft_vocab_miss_ema() > after_first);

        // 2. Repacked Affine4Bf16 and Q4_0 prefix QMV match full QMV without Q8_1 drift.
        let (rows, cols, prefix) = (128usize, 64usize, 48usize);
        let w_word_count = rows * cols.div_euclid(8);
        let mut w_words = Vec::with_capacity(w_word_count);
        for i in 0..w_word_count {
            let wi = u32::try_from(i).map_err(|e| Error::InvalidShape(e.to_string()))?;
            w_words.push(wi.wrapping_mul(0x9e37_79b1));
        }
        let scales: Vec<half::bf16> = (0..rows)
            .map(|r| {
                half::bf16::from_f32(0.03 + f32::from(u8::try_from(r % 251).unwrap_or(1)) * 0.001)
            })
            .collect();
        let biases: Vec<half::bf16> = (0..rows)
            .map(|r| {
                half::bf16::from_f32(-0.12 + f32::from(u8::try_from(r % 251).unwrap_or(1)) * 0.0004)
            })
            .collect();
        let aff_mat = flm_quant::QuantizedMatrix::from_dims(
            &w_words, &scales, &biases, rows, cols, TEST_GROUP,
        );
        let aff_tile = crate::modules::linear::RepackedTiles::Affine4Bf16(
            flm_quant::repack_q4_tile_4x8(&aff_mat)?,
        );
        let x: Vec<f32> = (0..cols)
            .map(|i| (f32::from(u8::try_from(i).unwrap_or(1)) - 31.5) * 0.04)
            .collect();
        let mut full = vec![0.0_f32; rows];
        aff_tile.qmv(&x, &mut full)?;
        let mut part = vec![0.0_f32; prefix];
        aff_tile.qmv_row_range(0, prefix, &x, &mut part)?;
        for (idx, (&a, &b)) in part.iter().zip(full.iter()).enumerate() {
            assert!((a - b).abs() <= 1.0e-4, "affine4 row {idx}: {a} vs {b}");
        }

        // 3. Q4_0 prefix parity against Q4_0x8Matrix::qmv (exact Q8_1 activation quantization).
        let raw_q4: Vec<u8> = (0..rows * cols.div_euclid(32) * flm_quant::BLOCK_Q4_0_BYTES)
            .map(|i| {
                let off = i % flm_quant::BLOCK_Q4_0_BYTES;
                if off == 0 {
                    0x00
                } else if off == 1 {
                    0x34 // small positive f16 scale
                } else {
                    i.wrapping_mul(37).to_le_bytes()[0]
                }
            })
            .collect();
        let q4_mat = flm_quant::Q4_0x8Matrix::from_gguf_bytes(&raw_q4, rows, cols)?;
        let tile = crate::modules::linear::RepackedTiles::Q4_0(q4_mat);
        let mut q4_full = vec![0.0_f32; rows];
        tile.qmv(&x, &mut q4_full)?;
        let mut q4_part = vec![0.0_f32; prefix];
        tile.qmv_row_range(0, prefix, &x, &mut q4_part)?;
        for (idx, (&a, &b)) in q4_part.iter().zip(q4_full.iter()).enumerate() {
            assert!((a - b).abs() <= 1.0e-4, "q4_0 row {idx}: {a} vs {b}");
        }

        // 4. DeviceUploaded QuantLinear prefix readback matches host forward.
        let dev: std::sync::Arc<dyn gpu_compute::ComputeDevice> =
            std::sync::Arc::new(flm_ops::CpuDevice::new());
        let dev_buf = std::sync::Arc::new(
            dev.storage_from(&w_words)
                .map_err(|e| Error::Compute(e.to_string()))?,
        );
        let mut uploaded = QuantLinear::new(cols, rows, TEST_GROUP, w_words, scales, biases);
        uploaded.w_q = crate::modules::linear::QuantBuffer::DeviceUploaded { len: w_word_count };
        uploaded.device_weights = Some(dev_buf);
        let mut up_full = vec![0.0_f32; rows];
        uploaded.forward(&x, &mut up_full);
        let mut up_part = vec![0.0_f32; prefix];
        assert_eq!(
            forward_quant_linear_prefix_rows(&uploaded, &x, prefix, &mut up_part)?,
            prefix
        );
        for (idx, (&a, &b)) in up_part.iter().zip(up_full.iter()).enumerate() {
            assert!((a - b).abs() <= 1.0e-5, "uploaded row {idx}: {a} vs {b}");
        }
        Ok(())
    }
}
