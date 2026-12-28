//! CPU forward execution, Trap T1 vectorized NaN/clip guard, and Gemma-4 softcap/RoPE helpers.

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use gpu_compute::ComputeDevice;
use wide::f32x8;

use super::{Model, ModelState};

const T1_SIMD_LANES: usize = 8;
const ERR_FORWARD_EMPTY_TOKENS: &str = "forward called with no tokens";
const ERR_TREE_FORWARD_EMPTY_TOKENS: &str =
    "forward_batch_tree_masked_logits called with no tokens";
const ERR_ROPE_CACHE_POISONED: &str = "Gemma4 RoPE kernel cache";

/// Name of a [`ModelState`] scratch buffer, for "too short" diagnostics.
pub(crate) const SCRATCH_H: &str = "h";
pub(crate) const SCRATCH_H_NORM: &str = "h_norm";
pub(crate) const SCRATCH_H_ATTN: &str = "h_attn";
pub(crate) const SCRATCH_M_IN: &str = "m_in";
pub(crate) const SCRATCH_H_MLP: &str = "h_mlp";
pub(crate) const SCRATCH_LAST_HIDDEN: &str = "last_hidden";
pub(crate) const SCRATCH_FINAL_NORMED: &str = "final_normed";
pub(crate) const SCRATCH_PLE_TOK: &str = "ple_tok";
pub(crate) const SCRATCH_PLE_PROJ: &str = "ple_proj";
pub(crate) const SCRATCH_PLE_GATE: &str = "ple_gate";

#[inline]
fn repair_t1_lane(val: &mut f32, alpha: f32, clip_enabled: bool) -> usize {
    let v = *val;
    if v.is_nan() {
        *val = 0.0;
        1
    } else if clip_enabled && v > alpha {
        *val = alpha;
        1
    } else if clip_enabled && v < -alpha {
        *val = -alpha;
        1
    } else {
        0
    }
}

/// Borrow the first `hidden_dim` elements of a scratch buffer, or say which one was too short.
pub(crate) fn scratch_slice<'a>(
    buffer: &'a mut [f32],
    hidden_dim: usize,
    name: &str,
) -> flm_common::Result<&'a mut [f32]> {
    let len = buffer.len();
    buffer.get_mut(..hidden_dim).ok_or_else(|| {
        flm_common::Error::InvalidShape(format!(
            "scratch buffer {name} holds {len} elements, hidden_size is {hidden_dim}"
        ))
    })
}

impl Model {
    /// Applies Trap T1 mandatory NaN & hidden-state clipping guard in-place:
    /// `h = where(isnan(h), 0, min(max(h, -1000), 1000))`.
    ///
    /// Increments the counter whenever a NaN or clipped value is detected.
    pub fn apply_t1_guard(h: &mut [f32], counter: &AtomicUsize) -> usize {
        Self::apply_t1_guard_bound(h, counter, Some(crate::constants::LING_HIDDEN_CLIP))
    }

    /// Applies Trap T1 NaN & hidden-state clipping guard with an optional custom bound:
    /// scrubs `NaN` to `0.0` and clips `|h| > alpha` when `hidden_clip` is `Some(alpha)`.
    pub fn apply_t1_guard_bound(
        h: &mut [f32],
        counter: &AtomicUsize,
        hidden_clip: Option<f32>,
    ) -> usize {
        let Some(alpha) = hidden_clip else {
            return 0;
        };
        let clip_enabled = alpha > 0.0;
        let alpha_vec = f32x8::splat(alpha);
        let mut triggered = 0usize;
        let (chunks, tail) = h.as_chunks_mut::<T1_SIMD_LANES>();
        for chunk in chunks {
            let v = f32x8::new(*chunk);
            let clean = if clip_enabled {
                v.abs().simd_le(alpha_vec).all()
            } else {
                v.simd_eq(v).all()
            };
            if !clean {
                for lane in chunk.iter_mut() {
                    triggered += repair_t1_lane(lane, alpha, clip_enabled);
                }
            }
        }
        for lane in tail {
            triggered += repair_t1_lane(lane, alpha, clip_enabled);
        }
        if triggered > 0 {
            counter.fetch_add(triggered, Ordering::Relaxed);
        }
        triggered
    }

    /// Return the total number of times the Trap T1 clip guard fired.
    #[must_use]
    pub fn clip_guard_fire_count(&self) -> usize {
        self.clip_guard_counter.load(Ordering::Relaxed)
    }

    /// Reset the Trap T1 clip guard trigger counter.
    pub fn reset_clip_guard_counter(&self) {
        self.clip_guard_counter.store(0, Ordering::Relaxed);
    }

    /// Configure optional final logit `tanh` soft-capping (`tanh(logits / cap) * cap`, `GigaChat-4`).
    #[must_use]
    pub const fn with_final_logit_softcapping(mut self, cap: Option<f32>) -> Self {
        self.final_logit_softcapping = cap;
        self
    }

    /// Returns the active positive finite final-logit `tanh` soft-cap threshold (`Some(cap)` with
    /// `cap.is_finite() && cap > 0.0`), checking [`Self::final_logit_softcapping`] first and falling
    /// back to `gemma4_ext.final_logit_softcap`. Non-positive or non-finite values are filtered out
    /// before fallback so `Some(0.0)` never shadows a positive extension soft-cap.
    #[must_use]
    pub fn effective_final_logit_softcap(&self) -> Option<f32> {
        let valid = |c: &f32| c.is_finite() && *c > 0.0;
        self.final_logit_softcapping.filter(valid).or_else(|| {
            self.gemma4_ext
                .as_deref()
                .and_then(|ext| ext.final_logit_softcap)
                .filter(valid)
        })
    }

    /// Applies architecture logit scaling (`Granite` `1 / logits_scaling`, `Cohere-2` `logit_scale`,
    /// `MiniCPM` `dim_model_base / hidden_size`) and optional `final_logit_softcapping`
    /// (`tanh(v / cap) * cap` on `GigaChat-4` / `Gemma-4`) in-place when enabled.
    pub fn apply_final_logit_softcap(&self, logits: &mut [f32]) {
        if let Some(scale) = self.logit_scale() {
            for v in logits.iter_mut() {
                *v *= scale;
            }
        }
        if let Some(softcap) = self.effective_final_logit_softcap() {
            let inv_cap = 1.0 / softcap;
            for v in logits.iter_mut() {
                *v = (*v * inv_cap).tanh() * softcap;
            }
        }
    }

    /// Execute a single token through embedding lookup, all [`super::DecoderLayer::forward_token`]
    /// blocks, Trap T1 guard, and optional final `lm_head` using preallocated [`ModelState`] scratch
    /// buffers with zero dynamic heap allocations (`L179.C`, Gate 6).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `token` is out of bounds, `out_logits` length mismatches, or a layer fails.
    pub fn step_token(
        &self,
        token: u32,
        state: &mut ModelState,
        out_logits: Option<&mut [f32]>,
    ) -> flm_common::Result<()> {
        if self.gemma4_ext.is_some() || self.has_runtime_extensions() {
            return self.forward_batch(core::slice::from_ref(&token), state, out_logits);
        }
        if let Some(ref logits) = out_logits
            && logits.len() != self.config.vocab_size
        {
            return Err(flm_common::Error::InvalidShape(format!(
                "logit buffer holds {} elements but vocab_size is {}",
                logits.len(),
                self.config.vocab_size
            )));
        }
        self.step_token_with_optional_gpu(None, token, state)?;
        if let Some(logits) = out_logits {
            self.evaluate_final_head(state, logits)?;
        }
        Ok(())
    }

    /// Execute a single token driving recurrent (`Mamba2` / `Rwkv7`) layers via
    /// [`super::DecoderLayer::forward_token_gpu`] with zero dynamic heap allocations (`L179.C`, Gate 6).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `token` is out of bounds, `out_logits` length mismatches, or GPU execution fails.
    pub fn step_token_gpu(
        &self,
        registry: &flm_ops::registry::KernelRegistry,
        token: u32,
        state: &mut ModelState,
        out_logits: Option<&mut [f32]>,
    ) -> flm_common::Result<()> {
        if self.gemma4_ext.is_some() || self.has_runtime_extensions() {
            return self.forward_batch(core::slice::from_ref(&token), state, out_logits);
        }
        if let Some(ref logits) = out_logits
            && logits.len() != self.config.vocab_size
        {
            return Err(flm_common::Error::InvalidShape(format!(
                "logit buffer holds {} elements but vocab_size is {}",
                logits.len(),
                self.config.vocab_size
            )));
        }
        self.step_token_with_optional_gpu(Some(registry), token, state)?;
        if let Some(logits) = out_logits {
            self.evaluate_final_head(state, logits)?;
        }
        Ok(())
    }

    fn step_token_with_optional_gpu(
        &self,
        registry: Option<&flm_ops::registry::KernelRegistry>,
        token: u32,
        state: &mut ModelState,
    ) -> flm_common::Result<()> {
        let hidden_dim = self.config.hidden_size;
        state.ensure_scratch_capacity(hidden_dim);
        let res_mult = self.residual_multiplier();
        {
            let ModelState {
                ref mut layers,
                ref mut prev_topk,
                ref mut prev_prev_topk,
                ref mut topk_recycle_pool,
                ref mut layer_m_in,
                ref mut h,
                ref mut h_norm,
                ref mut h_attn,
                ref mut m_in,
                ref mut h_mlp,
                ref mut last_hidden,
                ..
            } = *state;

            let h_cur = scratch_slice(h, hidden_dim, SCRATCH_H)?;
            let last_hidden_slice = scratch_slice(last_hidden, hidden_dim, SCRATCH_LAST_HIDDEN)?;
            let mut layer_scratch = super::LayerTokenScratch {
                h_norm: scratch_slice(h_norm, hidden_dim, SCRATCH_H_NORM)?,
                h_attn: scratch_slice(h_attn, hidden_dim, SCRATCH_H_ATTN)?,
                m_in: scratch_slice(m_in, hidden_dim, SCRATCH_M_IN)?,
                h_mlp: scratch_slice(h_mlp, hidden_dim, SCRATCH_H_MLP)?,
            };

            self.word_embeddings
                .embed_gather(core::slice::from_ref(&token), None, h_cur)?;
            self.finish_embedding(h_cur);
            for (layer_idx, layer) in self.layers.iter().enumerate() {
                if !layer.is_active() {
                    continue;
                }
                let layer_state = layers.get_mut(layer_idx).ok_or_else(|| {
                    flm_common::Error::Config(format!("layer {layer_idx}: missing execution state"))
                })?;
                if let Some(reg) = registry
                    && matches!(
                        layer.attention,
                        super::AttentionModule::Mamba2(_) | super::AttentionModule::Rwkv7(_)
                    )
                {
                    layer.forward_token_gpu(
                        reg,
                        h_cur,
                        layer_state,
                        res_mult,
                        &mut layer_scratch,
                    )?;
                } else {
                    layer.forward_token(h_cur, layer_state, res_mult, &mut layer_scratch)?;
                }
                super::record_cpu_layer_moe_routing(
                    &layer.mlp,
                    layer_idx,
                    layer_scratch.m_in,
                    (1, hidden_dim),
                    (layer_m_in, topk_recycle_pool),
                    prev_topk,
                    prev_prev_topk,
                );
                self.finish_layer_residual(flm_common::LayerIdx::new(layer_idx), h_cur);
            }
            last_hidden_slice.copy_from_slice(h_cur);
            self.norm.forward(h_cur, layer_scratch.h_norm);
        }
        Ok(())
    }

    fn should_route_recurrent_to_gpu(&self, state: &ModelState) -> bool {
        !self.has_runtime_extensions()
            && self.has_recurrent_ssm_layers()
            && !crate::modules::vision_transformer::gpu::is_cpu_device(&self.context)
            && state.layers.iter().any(|ls| match ls {
                super::LayerState::Mamba2(m) => m.gpu_slot.is_requested_or_allocated(),
                super::LayerState::Rwkv7(r) => r.gpu_slot.is_requested_or_allocated(),
                super::LayerState::Gqa(_)
                | super::LayerState::Mla(_)
                | super::LayerState::Kda { .. } => false,
            })
    }

    /// Execute embedding lookup, all decoder layers (driving `Mamba2` / `Rwkv7` via GPU
    /// `step_token_gpu` and any hybrid layers via [`super::DecoderLayer::forward_token`]), and
    /// final `RMSNorm` into preallocated [`ModelState`] scratch buffers (`L179.C`).
    fn forward_recurrent_layers_gpu(
        &self,
        registry: &flm_ops::registry::KernelRegistry,
        tokens: &[u32],
        state: &mut ModelState,
    ) -> flm_common::Result<()> {
        if tokens.is_empty() {
            return Err(flm_common::Error::Config(
                ERR_FORWARD_EMPTY_TOKENS.to_owned(),
            ));
        }
        let hidden_dim = self.config.hidden_size;
        let total_elems = tokens.len().saturating_mul(hidden_dim);
        state.ensure_scratch_capacity(total_elems);

        let residual_mult = self.residual_multiplier();
        let ModelState {
            ref mut layers,
            ref mut prev_topk,
            ref mut prev_prev_topk,
            ref mut topk_recycle_pool,
            ref mut layer_m_in,
            ref mut h,
            ref mut h_norm,
            ref mut h_attn,
            ref mut m_in,
            ref mut h_mlp,
            ref mut last_hidden,
            ref mut final_normed,
            ..
        } = *state;

        let h_cur = scratch_slice(h, hidden_dim, SCRATCH_H)?;
        let h_norm_batch = scratch_slice(h_norm, total_elems, SCRATCH_H_NORM)?;
        let mut token_scratch = super::LayerTokenScratch {
            h_norm: scratch_slice(final_normed, hidden_dim, SCRATCH_FINAL_NORMED)?,
            h_attn: scratch_slice(h_attn, hidden_dim, SCRATCH_H_ATTN)?,
            m_in: scratch_slice(m_in, hidden_dim, SCRATCH_M_IN)?,
            h_mlp: scratch_slice(h_mlp, hidden_dim, SCRATCH_H_MLP)?,
        };
        let last_hidden_slice = scratch_slice(last_hidden, hidden_dim, SCRATCH_LAST_HIDDEN)?;

        for (&tok, out_norm_row) in tokens.iter().zip(h_norm_batch.chunks_exact_mut(hidden_dim)) {
            self.word_embeddings
                .embed_gather(core::slice::from_ref(&tok), None, h_cur)?;
            self.finish_embedding(h_cur);
            for (layer_idx, layer) in self.layers.iter().enumerate() {
                if !layer.is_active() {
                    continue;
                }
                let layer_state = layers.get_mut(layer_idx).ok_or_else(|| {
                    flm_common::Error::Config(format!("layer {layer_idx}: missing execution state"))
                })?;
                if matches!(
                    layer.attention,
                    super::AttentionModule::Mamba2(_) | super::AttentionModule::Rwkv7(_)
                ) {
                    layer.forward_token_gpu(
                        registry,
                        h_cur,
                        layer_state,
                        residual_mult,
                        &mut token_scratch,
                    )?;
                } else {
                    layer.forward_token(h_cur, layer_state, residual_mult, &mut token_scratch)?;
                }
                super::record_cpu_layer_moe_routing(
                    &layer.mlp,
                    layer_idx,
                    token_scratch.m_in,
                    (1, hidden_dim),
                    (layer_m_in, topk_recycle_pool),
                    prev_topk,
                    prev_prev_topk,
                );
                self.finish_layer_residual(flm_common::LayerIdx::new(layer_idx), h_cur);
            }
            self.norm.forward(h_cur, out_norm_row);
        }
        last_hidden_slice.copy_from_slice(h_cur);
        Ok(())
    }

    /// Execute a full causal forward pass over `tokens` driving recurrent (`Mamba2` / `Rwkv7`)
    /// decoder layers via GPU `step_token_gpu` with preallocated [`ModelState`] scratch (`L179.C`, Gate 6).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `tokens` is empty, `out_logits` size mismatches, or any GPU step fails.
    pub fn forward_recurrent_gpu(
        &self,
        registry: &flm_ops::registry::KernelRegistry,
        tokens: &[u32],
        state: &mut ModelState,
        out_logits: &mut [f32],
    ) -> flm_common::Result<()> {
        if self.has_runtime_extensions() {
            return self.forward(tokens, state, out_logits);
        }
        if out_logits.len() != self.config.vocab_size {
            return Err(flm_common::Error::InvalidShape(format!(
                "logit buffer holds {} elements but vocab_size is {}",
                out_logits.len(),
                self.config.vocab_size
            )));
        }
        self.forward_recurrent_layers_gpu(registry, tokens, state)?;
        self.evaluate_final_head(state, out_logits)
    }

    /// Evaluate embedding lookup and all transformer layers in Layer-Major Batched order without
    /// evaluating the final `norm` + `lm_head` projection (used for intermediate prefill chunks).
    ///
    /// When `state` holds allocated GPU recurrent state buffers on a `Mamba2`/`Rwkv7` model,
    /// dispatches recurrent layers through GPU `step_token_gpu` automatically (`L179.C`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `tokens` is empty, a token id is out of bounds, or layer states disagree.
    pub fn forward_layers_only(
        &self,
        tokens: &[u32],
        state: &mut ModelState,
    ) -> flm_common::Result<()> {
        if tokens.is_empty() {
            return Err(flm_common::Error::Config(
                ERR_FORWARD_EMPTY_TOKENS.to_owned(),
            ));
        }
        if self.has_runtime_extensions() {
            return self.forward_layers_with_extensions(tokens, state);
        }
        if self.should_route_recurrent_to_gpu(state) {
            let kernels = self.ensure_kernels()?;
            return self.forward_recurrent_layers_gpu(&kernels, tokens, state);
        }
        if let [single_tok] = *tokens
            && self.has_pure_recurrent_layers()
        {
            return self.step_token(single_tok, state, None);
        }
        let hidden_dim = self.config.hidden_size;
        let num_tokens = tokens.len();
        let total_elems = num_tokens * hidden_dim;
        state.ensure_scratch_capacity(total_elems);

        {
            let h_batch = scratch_slice(&mut state.h, total_elems, SCRATCH_H)?;
            self.word_embeddings.embed_gather(tokens, None, h_batch)?;
        }
        self.run_layers_on_state_h(tokens, num_tokens, state)
    }

    /// Evaluate the full forward pass (layers + final `RMSNorm` + `lm_head`) over `tokens`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `tokens` is empty, `out_logits` length is invalid, or layer state mismatches.
    pub fn forward(
        &self,
        tokens: &[u32],
        state: &mut ModelState,
        out_logits: &mut [f32],
    ) -> flm_common::Result<()> {
        if out_logits.len() != self.config.vocab_size {
            return Err(flm_common::Error::InvalidShape(format!(
                "logit buffer holds {} elements but vocab_size is {}",
                out_logits.len(),
                self.config.vocab_size
            )));
        }
        if !self.has_runtime_extensions() && self.should_route_recurrent_to_gpu(state) {
            let kernels = self.ensure_kernels()?;
            return self.forward_recurrent_gpu(&kernels, tokens, state, out_logits);
        }
        self.forward_layers_only(tokens, state)?;
        self.evaluate_final_head(state, out_logits)
    }

    /// Project a normalized hidden vector `[hidden_size]` through `lm_head`, optional `lm_head_lora`,
    /// and optional Gemma-4 `final_logit_softcap` into `out_logits` (`[vocab_size]`).
    pub fn project_final_head(&self, final_normed: &[f32], out_logits: &mut [f32]) {
        self.lm_head.forward(final_normed, out_logits);
        if let Some(ref lora) = self.lm_head_lora {
            lora.apply(final_normed, out_logits);
        }
        self.apply_final_logit_softcap(out_logits);
    }

    pub(crate) fn evaluate_final_head(
        &self,
        state: &mut ModelState,
        out_logits: &mut [f32],
    ) -> flm_common::Result<()> {
        let hidden_dim = self.config.hidden_size;
        let last_hidden = scratch_slice(&mut state.last_hidden, hidden_dim, SCRATCH_LAST_HIDDEN)?;
        if let Some(ref flung) = self.flung_runtime {
            flung.project_output_head(last_hidden, out_logits)?;
            if let Some(ref lora) = self.lm_head_lora {
                lora.apply(last_hidden, out_logits);
            }
            self.apply_final_logit_softcap(out_logits);
            return Ok(());
        }
        let final_normed =
            scratch_slice(&mut state.final_normed, hidden_dim, SCRATCH_FINAL_NORMED)?;
        self.norm.forward(last_hidden, final_normed);
        self.project_final_head(final_normed, out_logits);
        Ok(())
    }

    /// Evaluate a batch of `tokens` (`M == 1` single-token GEMV, `2 <= M <= 8` small-M tile GEMM,
    /// or `M > 8` CSR-bucketed batch GEMM), computing `out_logits` only when requested (for the
    /// final prefill chunk).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `tokens` is empty, `out_logits` length is invalid, or layer state mismatches.
    pub fn forward_batch(
        &self,
        tokens: &[u32],
        state: &mut ModelState,
        out_logits: Option<&mut [f32]>,
    ) -> flm_common::Result<()> {
        match out_logits {
            Some(logits) => self.forward(tokens, state, logits),
            None => self.forward_layers_only(tokens, state),
        }
    }

    /// Evaluate a batch of `tokens` (`M = tokens.len()`) through all decoder layers, final `RMSNorm`,
    /// and batched `lm_head.forward_batch` (`qmm` with 4-row SIMD register blocking), producing
    /// `[M, vocab_size]` logits in `out_logits_batch` in a single weight sweep (`docs/design/numerics_and_quant.md` §6.10).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `tokens` is empty, `out_logits_batch.len() != tokens.len() * vocab_size`, or layer state mismatches.
    pub fn forward_batch_all_logits(
        &self,
        tokens: &[u32],
        state: &mut ModelState,
        out_logits_batch: &mut [f32],
    ) -> flm_common::Result<()> {
        let num_tokens = tokens.len();
        let expected_logits_len = num_tokens.saturating_mul(self.config.vocab_size);
        if out_logits_batch.len() != expected_logits_len {
            return Err(flm_common::Error::InvalidShape(format!(
                "out_logits_batch holds {} elements but tokens.len() * vocab_size is {expected_logits_len}",
                out_logits_batch.len(),
            )));
        }
        self.forward_layers_only(tokens, state)?;
        let total_elems = num_tokens.saturating_mul(self.config.hidden_size);
        let normed_batch = scratch_slice(&mut state.h_norm, total_elems, SCRATCH_H_NORM)?;
        if let Some(ref flung) = self.flung_runtime {
            for (normed_row, logits_row) in normed_batch
                .chunks_exact(self.config.hidden_size)
                .zip(out_logits_batch.chunks_exact_mut(self.config.vocab_size))
            {
                flung.project_output_head(normed_row, logits_row)?;
            }
        } else {
            self.lm_head
                .forward_batch(normed_batch, num_tokens, out_logits_batch);
        }
        if let Some(ref lora) = self.lm_head_lora {
            for (normed_row, logits_row) in normed_batch
                .chunks_exact(self.config.hidden_size)
                .zip(out_logits_batch.chunks_exact_mut(self.config.vocab_size))
            {
                lora.apply(normed_row, logits_row);
            }
        }
        self.apply_final_logit_softcap(out_logits_batch);
        Ok(())
    }

    /// Evaluate a speculative candidate token tree (`M = tokens.len()`) with a 2D boolean ancestor mask (`L166.B.3`).
    ///
    /// Runs `tree_mask` (`[M * M]`) in a single batched forward pass across all decoder layers, final `RMSNorm`,
    /// and `lm_head.forward_batch`. Each candidate node `i` attends strictly to prefix KV history `[0..base_pos]`
    /// plus its tree ancestors `{ base_pos + j : tree_mask[i * M + j] }`, with `RoPE` applied at `base_pos + depth(i)`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `tokens` is empty, `tree_mask.len() != M * M`, or `out_logits_batch` length mismatches.
    pub fn forward_batch_tree_masked_logits(
        &self,
        tokens: &[u32],
        tree_mask: &[bool],
        state: &mut ModelState,
        out_logits_batch: &mut [f32],
    ) -> flm_common::Result<()> {
        if tokens.is_empty() {
            return Err(flm_common::Error::Config(
                ERR_TREE_FORWARD_EMPTY_TOKENS.to_owned(),
            ));
        }
        let num_tokens = tokens.len();
        if tree_mask.len() != num_tokens.saturating_mul(num_tokens) {
            return Err(flm_common::Error::InvalidShape(format!(
                "tree_mask holds {} elements, expected {} ({num_tokens}x{num_tokens})",
                tree_mask.len(),
                num_tokens.saturating_mul(num_tokens)
            )));
        }
        let expected_logits_len = num_tokens.saturating_mul(self.config.vocab_size);
        if out_logits_batch.len() != expected_logits_len {
            return Err(flm_common::Error::InvalidShape(format!(
                "out_logits_batch holds {} elements but tokens.len() * vocab_size is {expected_logits_len}",
                out_logits_batch.len(),
            )));
        }
        let hidden_dim = self.config.hidden_size;
        let total_elems = num_tokens.saturating_mul(hidden_dim);
        state.ensure_scratch_capacity(total_elems);
        {
            let h_batch = scratch_slice(&mut state.h, total_elems, SCRATCH_H)?;
            self.word_embeddings.embed_gather(tokens, None, h_batch)?;
        }
        self.run_layers_on_state_h_with_tree_mask(tokens, num_tokens, Some(tree_mask), state)?;
        let normed_batch = scratch_slice(&mut state.h_norm, total_elems, SCRATCH_H_NORM)?;
        if let Some(ref flung) = self.flung_runtime {
            for (normed_row, logits_row) in normed_batch
                .chunks_exact(self.config.hidden_size)
                .zip(out_logits_batch.chunks_exact_mut(self.config.vocab_size))
            {
                flung.project_output_head(normed_row, logits_row)?;
            }
        } else {
            self.lm_head
                .forward_batch(normed_batch, num_tokens, out_logits_batch);
        }
        if let Some(ref lora) = self.lm_head_lora {
            for (normed_row, logits_row) in normed_batch
                .chunks_exact(self.config.hidden_size)
                .zip(out_logits_batch.chunks_exact_mut(self.config.vocab_size))
            {
                lora.apply(normed_row, logits_row);
            }
        }
        self.apply_final_logit_softcap(out_logits_batch);
        Ok(())
    }

    /// Returns the activation arena layout for this model (`docs/design/numerics_and_quant.md` §6.7.2).
    #[must_use]
    pub fn activation_arena_layout(&self) -> crate::arena::ActivationArenaLayout {
        crate::arena::ActivationArenaLayout::from_config(&self.config)
    }

    /// Generates the complete dispatch and compute barrier execution plan for this model (`docs/design/numerics_and_quant.md` §6.7.3–§6.7.4).
    #[must_use]
    pub fn barrier_plan(&self) -> crate::graph::BarrierPlan {
        crate::graph::BarrierPlan::build(&self.plans)
    }

    /// Derive a typed [`flm_common::ExecutionPlan`] for this model and session shape (`L41.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::PlanShortfall`] if the host capabilities cannot satisfy the model's requirements.
    pub fn derive_execution_plan(
        &self,
        shape: &flm_common::SessionShape,
    ) -> flm_common::Result<flm_common::ExecutionPlan> {
        let caps = flm_common::host_capabilities(self.context.as_ref());
        if self.config.hidden_size != self.spec.dims.hidden_size
            || self.config.vocab_size != self.spec.dims.vocab_size
            || self.config.max_position_embeddings != self.spec.dims.max_position_embeddings
        {
            let mut synced_spec = self.spec.clone();
            synced_spec.dims.hidden_size = self.config.hidden_size;
            synced_spec.dims.vocab_size = self.config.vocab_size;
            synced_spec.dims.max_position_embeddings = self.config.max_position_embeddings;
            return flm_common::ExecutionPlan::derive(&synced_spec, &caps, shape);
        }
        flm_common::ExecutionPlan::derive(self.spec(), &caps, shape)
    }

    /// Create an active [`crate::execution::ModelExecutionSession`] bound to the given [`flm_common::ExecutionPlan`] (`L41.5`, `L41.6`, `L41.7`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if session or slot pool initialization fails.
    pub fn create_execution_session(
        &self,
        plan: flm_common::ExecutionPlan,
    ) -> flm_common::Result<crate::execution::ModelExecutionSession> {
        crate::execution::ModelExecutionSession::new(self, plan)
    }
}

struct CachedGemma4RopeKernelEntry {
    device: std::sync::Weak<dyn ComputeDevice>,
    dtype: flm_common::DType,
    layout: flm_ops::kernels::rope::RopeLayout,
    kernel: std::sync::Weak<dyn gpu_compute::ComputeKernel>,
}

/// Compile (or fetch from ABA-safe per-device `Weak<dyn ComputeDevice>` cache) the table-driven
/// `RoPE` compute kernel shared across Gemma-4 decode and batched prefill (`L172.B.1`).
///
/// # Errors
/// Returns [`flm_common::Error`] if the cache mutex is poisoned or shader compilation fails.
pub fn get_or_compile_gemma4_rope_table_kernel(
    device: &Arc<dyn ComputeDevice>,
    dtype: flm_common::DType,
    layout: flm_ops::kernels::rope::RopeLayout,
) -> flm_common::Result<Arc<dyn gpu_compute::ComputeKernel>> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<Vec<CachedGemma4RopeKernelEntry>>> =
        std::sync::OnceLock::new();
    let mut entries = CACHE
        .get_or_init(|| std::sync::Mutex::new(Vec::new()))
        .lock()
        .map_err(|err| flm_common::Error::Compute(format!("{ERR_ROPE_CACHE_POISONED}: {err}")))?;
    entries.retain(|e| e.device.strong_count() > 0 && e.kernel.strong_count() > 0);
    let key = Arc::downgrade(device);
    if let Some(hit) = entries
        .iter()
        .find(|e| {
            std::sync::Weak::ptr_eq(&e.device, &key) && e.dtype == dtype && e.layout == layout
        })
        .and_then(|e| e.kernel.upgrade())
    {
        return Ok(hit);
    }
    let compiled =
        flm_ops::kernels::rope::compile_rope_table_kernel(device.as_ref(), dtype, layout)?;
    entries.push(CachedGemma4RopeKernelEntry {
        device: key,
        dtype,
        layout,
        kernel: Arc::downgrade(&compiled),
    });
    drop(entries);
    Ok(compiled)
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    use flm_testkit::TinyModelSpec;
    use gpu_compute::ComputeDevice;

    use crate::{
        ModelConfig,
        loader::make_dummy_model,
        model::{Gemma4ModelExt, Model},
    };

    const TEST_ALPHA: f32 = 250.0;
    const NEGATIVE_QNAN_BITS: u32 = 0xFFC0_0001;
    const TEST_SOFTCAP: f32 = 30.0;

    fn scalar_reference_t1(h: &mut [f32], hidden_clip: Option<f32>) -> usize {
        let Some(alpha) = hidden_clip else {
            return 0;
        };
        let mut count = 0usize;
        for slot in h.iter_mut() {
            let v = *slot;
            if v.is_nan() {
                *slot = 0.0;
                count += 1;
            } else if alpha > 0.0 && v > alpha {
                *slot = alpha;
                count += 1;
            } else if alpha > 0.0 && v < -alpha {
                *slot = -alpha;
                count += 1;
            }
        }
        count
    }

    #[test]
    fn apply_t1_guard_bound_vectorized_matches_scalar_across_dirty_and_odd_slices() {
        let neg_nan = f32::from_bits(NEGATIVE_QNAN_BITS);
        let corpus: [f32; 53] = [
            // Chunk 0: all clean
            0.0,
            -0.0,
            1.5,
            -TEST_ALPHA,
            TEST_ALPHA,
            -249.75,
            249.75,
            42.0,
            // Chunk 1: isolated negative-only clip (< -alpha, no NaN or > +alpha)
            1.0,
            -2.0,
            3.0,
            -(TEST_ALPHA + 12.0),
            5.0,
            -6.0,
            7.0,
            -8.0,
            // Chunk 2: isolated positive-only clip (> +alpha, no NaN or < -alpha)
            1.0,
            2.0,
            TEST_ALPHA + 0.5,
            4.0,
            5.0,
            6.0,
            7.0,
            8.0,
            // Chunk 3: isolated single NaN lane (all other 7 lanes in [-alpha, alpha])
            -1.0,
            2.0,
            -3.0,
            4.0,
            f32::NAN,
            6.0,
            -7.0,
            8.0,
            // Chunk 4: mixed NaN, neg-NaN, +inf, -inf
            f32::NAN,
            neg_nan,
            f32::INFINITY,
            f32::NEG_INFINITY,
            12.5,
            -12.5,
            0.0,
            -0.0,
            // Chunk 5: Clean chunk
            -1.0,
            2.0,
            -3.0,
            4.0,
            -5.0,
            6.0,
            -7.0,
            8.0,
            // 5-element odd scalar tail with mixed dirty + clean lanes
            f32::NAN,
            f32::INFINITY,
            -(TEST_ALPHA * 2.0),
            0.25,
            f32::NEG_INFINITY,
        ];

        for len in [0usize, 1, 7, 8, 9, 15, 16, 24, 32, 40, 48, 53] {
            for bound in [None, Some(0.0), Some(-5.0), Some(TEST_ALPHA)] {
                let mut actual = corpus[..len].to_vec();
                let mut expected = corpus[..len].to_vec();
                let ptr_before = actual.as_ptr();
                let cap_before = actual.capacity();
                let counter = AtomicUsize::new(0);

                let got_trig = Model::apply_t1_guard_bound(&mut actual, &counter, bound);
                let exp_trig = scalar_reference_t1(&mut expected, bound);

                assert_eq!(got_trig, exp_trig, "triggered mismatch at len={len}");
                assert_eq!(counter.load(Ordering::Relaxed), exp_trig);
                assert_eq!(actual.as_ptr(), ptr_before, "slice buffer reallocated");
                assert_eq!(actual.capacity(), cap_before, "slice capacity mutated");
                for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        e.to_bits(),
                        "lane {idx} bit mismatch at len={len}, bound={bound:?}: got {a}, expected {e}"
                    );
                }
            }
        }
    }

    #[test]
    fn apply_final_logit_softcap_applies_tanh_bound_when_configured() -> flm_common::Result<()> {
        let dev: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
        let cfg = ModelConfig::from_json_str(&TinyModelSpec::default().config_json_string())?;
        let base_model = make_dummy_model(Arc::clone(&dev), &cfg);

        let mut unchanged = [-100.0_f32, 0.0, 45.0];
        let orig = unchanged;
        base_model.apply_final_logit_softcap(&mut unchanged);
        assert_eq!(unchanged.map(f32::to_bits), orig.map(f32::to_bits));

        let capped_model = make_dummy_model(dev, &cfg).with_gemma4_ext(Gemma4ModelExt {
            embed_scale: 1.0,
            final_logit_softcap: Some(TEST_SOFTCAP),
            per_layer_embed: None,
            layers: Vec::new(),
        });
        let mut logits = [-60.0_f32, 0.0, 15.0, 90.0];
        let expected = logits.map(|x| (x / TEST_SOFTCAP).tanh() * TEST_SOFTCAP);
        capped_model.apply_final_logit_softcap(&mut logits);
        for (got, exp) in logits.iter().zip(expected.iter()) {
            assert_eq!(got.to_bits(), exp.to_bits());
        }
        Ok(())
    }
}
