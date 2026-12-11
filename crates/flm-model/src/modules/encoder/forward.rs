//! Forward pass, pooling, and cross-encoder scoring for `BidirectionalEncoderModel`.

use super::{
    BidirectionalEncoderLayer, BidirectionalEncoderModel, Error, PoolingMode, Result,
    activate_scalar, apply_norm_row, dim_to_f32_checked, matvec_f32, pool_and_normalize,
};

impl BidirectionalEncoderModel {
    fn embed_tokens_and_positions(&self, token_ids: &[u32]) -> Result<Vec<f32>> {
        let seq_len = token_ids.len();
        let hidden = self.config.hidden_size;
        let mut h = vec![0.0_f32; seq_len * hidden];
        for (t, &tok) in token_ids.iter().enumerate() {
            let tok_usize = usize::try_from(tok).map_err(|e| Error::InvalidShape(e.to_string()))?;
            if tok_usize >= self.config.vocab_size {
                return Err(Error::InvalidShape(format!(
                    "token_id {tok_usize} exceeds vocab_size {}",
                    self.config.vocab_size
                )));
            }
            let emb_start = tok_usize * hidden;
            let dst_start = t * hidden;
            if let (Some(src), Some(dst)) = (
                self.token_embeddings.get(emb_start..emb_start + hidden),
                h.get_mut(dst_start..dst_start + hidden),
            ) {
                if let Some(ref pos_emb) = self.position_embeddings {
                    let max_pos = pos_emb.len().div_euclid(hidden).max(1);
                    let pos_row_idx = t % max_pos;
                    let pos_row = pos_emb
                        .get(pos_row_idx * hidden..(pos_row_idx + 1) * hidden)
                        .unwrap_or(&[]);
                    for ((&e_val, &p_val), dst_elem) in
                        src.iter().zip(pos_row.iter()).zip(dst.iter_mut())
                    {
                        *dst_elem = e_val + p_val;
                    }
                } else {
                    for (k, (&e_val, dst_elem)) in src.iter().zip(dst.iter_mut()).enumerate() {
                        let pos_angle =
                            dim_to_f32_checked(t + 1) * dim_to_f32_checked(k + 1) * 0.013_f32;
                        *dst_elem = e_val + 0.02_f32 * pos_angle.sin();
                    }
                }
            }
        }
        Ok(h)
    }

    fn project_layer_qkv(
        &self,
        layer: &BidirectionalEncoderLayer,
        h: &[f32],
        seq_len: usize,
        q_dim: usize,
        kv_dim: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let hidden = self.config.hidden_size;
        let mut q_all = vec![0.0_f32; seq_len * q_dim];
        let mut k_all = vec![0.0_f32; seq_len * kv_dim];
        let mut v_all = vec![0.0_f32; seq_len * kv_dim];
        for t in 0..seq_len {
            let h_tok = h.get(t * hidden..(t + 1) * hidden).unwrap_or(&[]);
            let normed = apply_norm_row(
                h_tok,
                &layer.input_norm_weight,
                &layer.input_norm_bias,
                self.config.norm_eps,
                self.config.norm_kind,
            );
            if let Some(q_dst) = q_all.get_mut(t * q_dim..(t + 1) * q_dim) {
                q_dst.copy_from_slice(&matvec_f32(&layer.q_proj, q_dim, hidden, &normed));
            }
            if let Some(k_dst) = k_all.get_mut(t * kv_dim..(t + 1) * kv_dim) {
                k_dst.copy_from_slice(&matvec_f32(&layer.k_proj, kv_dim, hidden, &normed));
            }
            if let Some(v_dst) = v_all.get_mut(t * kv_dim..(t + 1) * kv_dim) {
                v_dst.copy_from_slice(&matvec_f32(&layer.v_proj, kv_dim, hidden, &normed));
            }
        }
        (q_all, k_all, v_all)
    }

    fn forward_layer_attention(
        &self,
        layer: &BidirectionalEncoderLayer,
        h: &mut [f32],
        seq_len: usize,
        attention_mask: Option<&[bool]>,
    ) {
        let hidden = self.config.hidden_size;
        let n_heads = self.config.num_attention_heads.max(1);
        let n_kv_heads = self.config.num_key_value_heads.max(1);
        let head_dim = hidden.div_euclid(n_heads).max(1);
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let gqa_group = n_heads.div_euclid(n_kv_heads).max(1);
        let scale = 1.0_f32 / dim_to_f32_checked(head_dim).sqrt();

        let (q_all, k_all, v_all) = self.project_layer_qkv(layer, h, seq_len, q_dim, kv_dim);
        let mut attn_concat = vec![0.0_f32; q_dim];

        for q_pos in 0..seq_len {
            attn_concat.fill(0.0);
            for head_idx in 0..n_heads {
                let kv_head_idx = head_idx.div_euclid(gqa_group).min(n_kv_heads - 1);
                let q_offset = q_pos * q_dim + head_idx * head_dim;
                let q_slice = q_all.get(q_offset..q_offset + head_dim).unwrap_or(&[]);

                let mut scores = Vec::with_capacity(seq_len);
                let mut max_score = f32::NEG_INFINITY;
                for k_pos in 0..seq_len {
                    if self
                        .config
                        .mask_mode
                        .allows_attention(q_pos, k_pos, attention_mask)
                    {
                        let k_offset = k_pos * kv_dim + kv_head_idx * head_dim;
                        let k_slice = k_all.get(k_offset..k_offset + head_dim).unwrap_or(&[]);
                        let dot: f32 = q_slice
                            .iter()
                            .zip(k_slice.iter())
                            .map(|(&qv, &kv)| qv * kv)
                            .sum();
                        let s = dot * scale;
                        max_score = max_score.max(s);
                        scores.push((k_pos, s));
                    }
                }
                if scores.is_empty() {
                    continue;
                }

                let mut exp_sum = 0.0_f32;
                let mut weights = Vec::with_capacity(scores.len());
                for &(k_pos, s) in &scores {
                    let w = (s - max_score).exp();
                    exp_sum += w;
                    weights.push((k_pos, w));
                }
                let inv_sum = if exp_sum > 0.0 { 1.0 / exp_sum } else { 0.0 };

                if let Some(head_out) =
                    attn_concat.get_mut(head_idx * head_dim..(head_idx + 1) * head_dim)
                {
                    for (k_pos, w) in weights {
                        let prob = w * inv_sum;
                        let v_offset = k_pos * kv_dim + kv_head_idx * head_dim;
                        let v_slice = v_all.get(v_offset..v_offset + head_dim).unwrap_or(&[]);
                        for (dst, &vv) in head_out.iter_mut().zip(v_slice.iter()) {
                            *dst += prob * vv;
                        }
                    }
                }
            }

            let o_tok = matvec_f32(&layer.o_proj, hidden, q_dim, &attn_concat);
            if let Some(h_slice) = h.get_mut(q_pos * hidden..(q_pos + 1) * hidden) {
                for (dst, &ov) in h_slice.iter_mut().zip(o_tok.iter()) {
                    *dst += ov;
                }
            }
        }
    }

    fn forward_layer_mlp(&self, layer: &BidirectionalEncoderLayer, h: &mut [f32], seq_len: usize) {
        let hidden = self.config.hidden_size;
        let inter = self.config.intermediate_size;
        for t in 0..seq_len {
            let h_tok = h.get(t * hidden..(t + 1) * hidden).unwrap_or(&[]);
            let normed = apply_norm_row(
                h_tok,
                &layer.post_attn_norm_weight,
                &layer.post_attn_norm_bias,
                self.config.norm_eps,
                self.config.norm_kind,
            );
            let up = matvec_f32(&layer.mlp_up_proj, inter, hidden, &normed);
            let activated: Vec<f32> = if let Some(ref gate_w) = layer.mlp_gate_proj {
                let gate = matvec_f32(gate_w, inter, hidden, &normed);
                gate.into_iter()
                    .zip(up)
                    .map(|(g, u)| activate_scalar(g, self.config.act_kind) * u)
                    .collect()
            } else {
                up.into_iter()
                    .map(|u| activate_scalar(u, self.config.act_kind))
                    .collect()
            };
            let down = matvec_f32(&layer.mlp_down_proj, hidden, inter, &activated);
            if let Some(h_slice) = h.get_mut(t * hidden..(t + 1) * hidden) {
                for (dst, &dv) in h_slice.iter_mut().zip(down.iter()) {
                    *dst += dv;
                }
            }
        }
    }

    /// Execute the encoder forward pass across `token_ids`, returning the final normalized hidden
    /// states of shape `[seq_len * hidden_size]`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `token_ids` is empty or any token ID is out of vocabulary bounds.
    pub fn forward_hidden(
        &self,
        token_ids: &[u32],
        attention_mask: Option<&[bool]>,
    ) -> Result<Vec<f32>> {
        let seq_len = token_ids.len();
        if seq_len == 0 {
            return Err(Error::InvalidShape(
                "BidirectionalEncoderModel::forward_hidden requires non-empty token_ids".to_owned(),
            ));
        }
        if let Some(mask) = attention_mask
            && mask.len() != seq_len
        {
            return Err(Error::InvalidShape(format!(
                "attention_mask length ({}) != token_ids length ({seq_len})",
                mask.len()
            )));
        }

        let hidden = self.config.hidden_size;
        let mut h = self.embed_tokens_and_positions(token_ids)?;
        for layer in &self.layers {
            self.forward_layer_attention(layer, &mut h, seq_len, attention_mask);
            self.forward_layer_mlp(layer, &mut h, seq_len);
        }

        let mut final_h = vec![0.0_f32; seq_len * hidden];
        for t in 0..seq_len {
            let h_tok = h.get(t * hidden..(t + 1) * hidden).unwrap_or(&[]);
            let normed = apply_norm_row(
                h_tok,
                &self.final_norm_weight,
                &self.final_norm_bias,
                self.config.norm_eps,
                self.config.norm_kind,
            );
            if let Some(dst) = final_h.get_mut(t * hidden..(t + 1) * hidden) {
                dst.copy_from_slice(&normed);
            }
        }
        Ok(final_h)
    }

    /// Execute the bidirectional encoder forward pass and pool + normalize the output into a single
    /// `[hidden_size]` embedding vector (`L137.G.1`).
    ///
    /// # Errors
    /// Returns [`Error`] if `forward_hidden` or `pool_and_normalize` fails.
    pub fn encode_pooled(
        &self,
        token_ids: &[u32],
        attention_mask: Option<&[bool]>,
        pooling_override: Option<PoolingMode>,
        normalize_override: Option<bool>,
    ) -> Result<Vec<f32>> {
        let hidden_states = self.forward_hidden(token_ids, attention_mask)?;
        let mode = pooling_override.unwrap_or(self.config.default_pooling);
        let l2_norm = normalize_override.unwrap_or(self.config.l2_normalize);
        pool_and_normalize(
            &hidden_states,
            token_ids.len(),
            self.config.hidden_size,
            attention_mask,
            mode,
            l2_norm,
        )
    }

    /// Score a tokenized `(query, document)` sequence using the cross-encoder classification head
    /// (`classifier.weight` / `classifier.bias`, `L137.G.1`).
    ///
    /// # Errors
    /// Returns [`Error`] if no classification head is attached or if the forward pass fails.
    pub fn score_sequence(
        &self,
        token_ids: &[u32],
        attention_mask: Option<&[bool]>,
    ) -> Result<f32> {
        let Some(ref classifier) = self.classifier else {
            return Err(Error::Config(format!(
                "Encoder architecture '{}' has no SequenceClassifierHead attached",
                self.config.arch
            )));
        };
        let hidden_states = self.forward_hidden(token_ids, attention_mask)?;
        let pooled = pool_and_normalize(
            &hidden_states,
            token_ids.len(),
            self.config.hidden_size,
            attention_mask,
            self.config.default_pooling,
            false,
        )?;
        classifier.score_relevance(&pooled)
    }
}
