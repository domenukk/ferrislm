#![forbid(unsafe_code)]
//! Segment-recomputing `TinyCpuTrainer` backward pass, SGD step, and masked sequence loss.

use flm_ops::kernels::{
    elementwise::{add_cpu, silu_cpu},
    norm::rmsnorm_cpu,
};

use super::{
    ERR_SEQ_LEN_MISMATCH, FrozenLinear4Bit, LoraAdapterGradients, TinyCpuTrainer, TinyLayerWeights,
    apply_rope_interleaved_token, rmsnorm_backward_token, rope_interleaved_backward_token,
    swiglu_backward_token,
};
use crate::{
    ops::SavedTensorId,
    tape::{BackwardExecutionReport, Tape},
};

impl TinyCpuTrainer {
    /// Execute the forward pass followed by the segment-recomputing backward pass over `tape`.
    ///
    /// # Errors
    /// Returns an error if `forward_with_tape` or saved tensor retrieval fails.
    pub fn forward_and_backward(
        &self,
        tape: &mut Tape,
        tokens: &[u32],
        targets: &[u32],
    ) -> Result<(f32, Vec<LoraAdapterGradients>, BackwardExecutionReport), &'static str> {
        let loss = self.forward_with_tape(tape, tokens, targets)?;
        let report = tape.plan_backward_traversal();
        let (seq_len, h, eps) = (
            tokens.len(),
            self.config.hidden_size.max(1),
            self.config.rms_norm_eps,
        );
        let final_in = tape.saved().auxiliary(SavedTensorId::new(0))?.to_vec();
        let d_final_normed = tape.saved().auxiliary(SavedTensorId::new(1))?.to_vec();
        let mut d_h = vec![0.0_f32; seq_len * h];
        let fn_rows = final_in.chunks_exact(h).zip(d_final_normed.chunks_exact(h));
        for ((x_tok, dy_tok), dh_tok) in fn_rows.zip(d_h.chunks_exact_mut(h)) {
            rmsnorm_backward_token(x_tok, &self.final_norm, dy_tok, eps, dh_tok);
        }
        let mut grads: Vec<LoraAdapterGradients> = self
            .adapters
            .iter()
            .map(LoraAdapterGradients::zeros_like)
            .collect();
        for &layer_idx in &report.recomputed_layers {
            let Some(layer) = self.layers.get(layer_idx.get()) else {
                continue;
            };
            let x_boundary = tape.saved().layer_boundary(layer_idx)?.to_vec();
            tape.saved_mut()
                .recompute_scratch_mut()
                .copy_from_slice(&x_boundary);
            let mut d_h_prev = vec![0.0_f32; seq_len * h];
            let l_rows = x_boundary.chunks_exact(h).zip(d_h.chunks_exact(h));
            for (t, ((x_tok, dy_tok), dx_prev_tok)) in
                l_rows.zip(d_h_prev.chunks_exact_mut(h)).enumerate()
            {
                self.recompute_and_backward_token(layer, t, x_tok, dy_tok, &mut grads, dx_prev_tok);
            }
            d_h.copy_from_slice(&d_h_prev);
        }
        Ok((loss, grads, report))
    }

    fn recompute_and_backward_token(
        &self,
        layer: &TinyLayerWeights,
        pos: usize,
        x_tok: &[f32],
        dy_tok: &[f32],
        grads: &mut [LoraAdapterGradients],
        dx_out: &mut [f32],
    ) {
        let (h, inter, eps) = (
            self.config.hidden_size.max(1),
            self.config.intermediate_size,
            self.config.rms_norm_eps,
        );
        let ([x_norm1, h_mid], [gate, up, swiglu]) = self.forward_token_acts(layer, pos, x_tok);

        let mut d_swiglu = vec![0.0_f32; inter];
        layer
            .down_proj
            .backward_input_accumulate(dy_tok, &mut d_swiglu);
        if let Some((ad, gr)) = self
            .adapters
            .get(layer.down_lora_idx)
            .zip(grads.get_mut(layer.down_lora_idx))
        {
            ad.backward_accumulate_token(&swiglu, dy_tok, gr, &mut d_swiglu);
        }
        let (mut d_gate, mut d_up, mut d_x_norm2) =
            (vec![0.0_f32; inter], vec![0.0_f32; inter], vec![0.0_f32; h]);
        swiglu_backward_token(&gate, &up, &d_swiglu, &mut d_gate, &mut d_up);
        layer
            .gate_proj
            .backward_input_accumulate(&d_gate, &mut d_x_norm2);
        layer
            .up_proj
            .backward_input_accumulate(&d_up, &mut d_x_norm2);

        let (mut d_h_mid, mut d_norm2_in) = (dy_tok.to_vec(), vec![0.0_f32; h]);
        rmsnorm_backward_token(
            &h_mid,
            &layer.post_attention_layernorm,
            &d_x_norm2,
            eps,
            &mut d_norm2_in,
        );
        for (dh_i, &dn_i) in d_h_mid.iter_mut().zip(&d_norm2_in) {
            *dh_i += dn_i;
        }
        let mut d_attn_vec = d_h_mid.clone();
        rope_interleaved_backward_token(&mut d_attn_vec, pos);

        let (mut d_x_norm1, mut d_norm1_in) = (vec![0.0_f32; h], vec![0.0_f32; h]);
        layer
            .attn_proj
            .backward_input_accumulate(&d_attn_vec, &mut d_x_norm1);
        if let Some((ad, gr)) = self
            .adapters
            .get(layer.attn_lora_idx)
            .zip(grads.get_mut(layer.attn_lora_idx))
        {
            ad.backward_accumulate_token(&x_norm1, &d_attn_vec, gr, &mut d_x_norm1);
        }
        rmsnorm_backward_token(
            x_tok,
            &layer.input_layernorm,
            &d_x_norm1,
            eps,
            &mut d_norm1_in,
        );
        add_cpu(&d_h_mid, &d_norm1_in, dx_out);
    }

    /// Apply an in-place gradient descent step (`param -= lr * grad`) to all trainable `LoRA` parameters.
    pub fn apply_sgd_step(&mut self, grads: &[LoraAdapterGradients], lr: f32) {
        for (adapter, grad) in self.adapters.iter_mut().zip(grads) {
            for (p, &g) in adapter.lora_a.iter_mut().zip(&grad.d_lora_a) {
                *p -= lr * g;
            }
            for (p, &g) in adapter.lora_b.iter_mut().zip(&grad.d_lora_b) {
                *p -= lr * g;
            }
        }
    }

    /// Execute masked forward + segment-recomputing backward pass honoring `SFT_IGNORE_INDEX` (`-100`)
    /// and [`crate::forward::SequenceMaskPlan`] per-position RoPE IDs (`Wave 3D`).
    ///
    /// # Errors
    /// Returns an error if `tokens` / `labels` / `mask_plan` lengths mismatch or any token/label is out of bounds.
    pub fn forward_and_backward_masked(
        &self,
        tape: &mut Tape,
        tokens: &[u32],
        labels: &[i32],
        mask_plan: &crate::forward::SequenceMaskPlan,
    ) -> Result<(f32, Vec<LoraAdapterGradients>, BackwardExecutionReport), &'static str> {
        if tokens.len() != labels.len() || !mask_plan.is_valid_for_seq_len(tokens.len()) {
            return Err(ERR_SEQ_LEN_MISMATCH);
        }

        let v = self.config.vocab_size.max(1);
        for &tok in tokens {
            if (tok as usize) >= v {
                return Err("input token_id out of vocabulary bounds");
            }
        }
        let (_, ce_report) = self.forward_and_chunked_loss_with_tape(
            tape,
            tokens,
            labels,
            mask_plan,
            crate::forward::ChunkedCrossEntropyConfig::default(),
        )?;
        let report = tape.plan_backward_traversal();
        let (seq_len, h, inter, eps) = (
            tokens.len(),
            self.config.hidden_size.max(1),
            self.config.intermediate_size,
            self.config.rms_norm_eps,
        );
        let mut scratch = crate::forward::LayerForwardScratch::new(seq_len, h, inter);
        let mut current_h = vec![0.0_f32; seq_len * h];
        if let Some(last_layer) = self.layers.last() {
            let last_in = tape.saved().layer_boundary(last_layer.layer_idx)?;
            self.run_layer_forward_masked_with_scratch(
                last_layer,
                mask_plan,
                last_in,
                &mut current_h,
                &mut scratch,
            );
        }
        let mut d_h = vec![0.0_f32; seq_len * h];
        for ((x_tok, dy_tok), dh_tok) in current_h
            .chunks_exact(h)
            .zip(ce_report.d_hidden.chunks_exact(h))
            .zip(d_h.chunks_exact_mut(h))
        {
            rmsnorm_backward_token(x_tok, &self.final_norm, dy_tok, eps, dh_tok);
        }
        let mut grads: Vec<LoraAdapterGradients> = self
            .adapters
            .iter()
            .map(LoraAdapterGradients::zeros_like)
            .collect();
        for &layer_idx in &report.recomputed_layers {
            let Some(layer) = self.layers.get(layer_idx.get()) else {
                continue;
            };
            let x_boundary = tape.saved().layer_boundary(layer_idx)?.to_vec();
            tape.saved_mut()
                .recompute_scratch_mut()
                .copy_from_slice(&x_boundary);
            let mut d_h_prev = vec![0.0_f32; seq_len * h];
            self.recompute_and_backward_layer_masked(
                layer,
                mask_plan,
                &x_boundary,
                &d_h,
                &mut grads,
                &mut d_h_prev,
            );
            d_h.copy_from_slice(&d_h_prev);
        }
        Ok((ce_report.loss, grads, report))
    }

    fn recompute_and_backward_layer_masked(
        &self,
        layer: &TinyLayerWeights,
        mask_plan: &crate::forward::SequenceMaskPlan,
        x_in: &[f32],
        dy: &[f32],
        grads: &mut [LoraAdapterGradients],
        dx_out: &mut [f32],
    ) {
        let (h, inter, eps) = (
            self.config.hidden_size.max(1),
            self.config.intermediate_size,
            self.config.rms_norm_eps,
        );
        let seq_len = mask_plan.seq_len();
        let mut x_norm1_all = vec![0.0_f32; seq_len * h];
        let mut per_pos_attn = vec![0.0_f32; seq_len * h];

        for (((x_tok, xn1_tok), attn_tok), &pos_u32) in x_in
            .chunks_exact(h)
            .zip(x_norm1_all.chunks_exact_mut(h))
            .zip(per_pos_attn.chunks_exact_mut(h))
            .zip(&mask_plan.position_ids)
        {
            rmsnorm_cpu(x_tok, &layer.input_layernorm, eps, xn1_tok);
            layer.attn_proj.forward_token(xn1_tok, attn_tok);
            if let Some(ad) = self.adapters.get(layer.attn_lora_idx) {
                ad.forward_add_token(xn1_tok, attn_tok);
            }
            apply_rope_interleaved_token(attn_tok, pos_u32 as usize);
        }

        let mut d_mixed_all = vec![0.0_f32; seq_len * h];
        let mut d_res_all = vec![0.0_f32; seq_len * h];
        let mut mixed_attn = vec![0.0_f32; h];
        let mut h_mid = vec![0.0_f32; h];
        let mut x_norm2 = vec![0.0_f32; h];
        let (mut gate, mut up, mut swiglu) = (
            vec![0.0_f32; inter],
            vec![0.0_f32; inter],
            vec![0.0_f32; inter],
        );
        let (mut d_swiglu, mut d_gate, mut d_up) = (
            vec![0.0_f32; inter],
            vec![0.0_f32; inter],
            vec![0.0_f32; inter],
        );
        let (mut d_x_norm2, mut d_norm2_in) = (vec![0.0_f32; h], vec![0.0_f32; h]);
        let mut contiguous_seg_start = mask_plan.has_contiguous_segments().then_some(0_usize);

        for (t, (((x_tok, dy_tok), d_mixed_tok), d_res_tok)) in x_in
            .chunks_exact(h)
            .zip(dy.chunks_exact(h))
            .zip(d_mixed_all.chunks_exact_mut(h))
            .zip(d_res_all.chunks_exact_mut(h))
            .enumerate()
        {
            mask_plan.mix_causal_peers(
                t,
                h,
                &mut contiguous_seg_start,
                &per_pos_attn,
                &mut mixed_attn,
            );
            add_cpu(x_tok, &mixed_attn, &mut h_mid);
            rmsnorm_cpu(&h_mid, &layer.post_attention_layernorm, eps, &mut x_norm2);
            layer.gate_proj.forward_token(&x_norm2, &mut gate);
            layer.up_proj.forward_token(&x_norm2, &mut up);
            for ((&g, &u), o) in gate.iter().zip(&up).zip(&mut swiglu) {
                *o = silu_cpu(g) * u;
            }

            d_swiglu.fill(0.0);
            layer
                .down_proj
                .backward_input_accumulate(dy_tok, &mut d_swiglu);
            if let Some((ad, gr)) = self
                .adapters
                .get(layer.down_lora_idx)
                .zip(grads.get_mut(layer.down_lora_idx))
            {
                ad.backward_accumulate_token(&swiglu, dy_tok, gr, &mut d_swiglu);
            }
            swiglu_backward_token(&gate, &up, &d_swiglu, &mut d_gate, &mut d_up);
            d_x_norm2.fill(0.0);
            layer
                .gate_proj
                .backward_input_accumulate(&d_gate, &mut d_x_norm2);
            layer
                .up_proj
                .backward_input_accumulate(&d_up, &mut d_x_norm2);
            rmsnorm_backward_token(
                &h_mid,
                &layer.post_attention_layernorm,
                &d_x_norm2,
                eps,
                &mut d_norm2_in,
            );
            add_cpu(dy_tok, &d_norm2_in, d_mixed_tok);
            d_res_tok.copy_from_slice(d_mixed_tok);
        }

        let mut d_per_pos = vec![0.0_f32; seq_len * h];
        mask_plan.accumulate_causal_peers_backward(h, &d_mixed_all, &mut d_per_pos);

        let (mut d_x_norm1, mut d_norm1_in) = (vec![0.0_f32; h], vec![0.0_f32; h]);
        for (((((x_tok, xn1_tok), d_attn_tok), d_res_tok), dx_tok), &pos_u32) in x_in
            .chunks_exact(h)
            .zip(x_norm1_all.chunks_exact(h))
            .zip(d_per_pos.chunks_exact_mut(h))
            .zip(d_res_all.chunks_exact(h))
            .zip(dx_out.chunks_exact_mut(h))
            .zip(&mask_plan.position_ids)
        {
            rope_interleaved_backward_token(d_attn_tok, pos_u32 as usize);
            d_x_norm1.fill(0.0);
            layer
                .attn_proj
                .backward_input_accumulate(d_attn_tok, &mut d_x_norm1);
            if let Some((ad, gr)) = self
                .adapters
                .get(layer.attn_lora_idx)
                .zip(grads.get_mut(layer.attn_lora_idx))
            {
                ad.backward_accumulate_token(xn1_tok, d_attn_tok, gr, &mut d_x_norm1);
            }
            rmsnorm_backward_token(
                x_tok,
                &layer.input_layernorm,
                &d_x_norm1,
                eps,
                &mut d_norm1_in,
            );
            add_cpu(d_res_tok, &d_norm1_in, dx_tok);
        }
    }

    /// Measure live host RAM capacity bytes held by this [`TinyCpuTrainer`].
    #[must_use]
    pub fn live_host_bytes(&self) -> u64 {
        let f_lin = |lin: &FrozenLinear4Bit| -> u64 {
            let w = (lin.quantized.w_q.capacity() * size_of::<u32>()) as u64;
            let s = (lin.quantized.scales.capacity() * size_of::<f32>()) as u64;
            let b = (lin.quantized.biases.capacity() * size_of::<f32>()) as u64;
            w + s + b
        };
        let mut bytes = ((self.embeddings.capacity() + self.final_norm.capacity())
            * size_of::<f32>()) as u64
            + f_lin(&self.lm_head);
        for l in &self.layers {
            bytes += ((l.input_layernorm.capacity() + l.post_attention_layernorm.capacity())
                * size_of::<f32>()) as u64;
            bytes +=
                f_lin(&l.attn_proj) + f_lin(&l.gate_proj) + f_lin(&l.up_proj) + f_lin(&l.down_proj);
        }
        for a in &self.adapters {
            bytes += ((a.lora_a.capacity() + a.lora_b.capacity()) * size_of::<f32>()) as u64;
        }
        bytes
    }
}
