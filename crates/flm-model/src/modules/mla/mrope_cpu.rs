//! CPU 3D `M-RoPE` forward evaluation for [`super::MlaAttention`] (`L180.E`).

use flm_ops::kernels::rope::{RopeLayout, UNIT_ROPE_ATTENTION_SCALING};

use super::{
    ERR_INPUT_DIM_MISMATCH, ERR_OUTPUT_DIM_MISMATCH, IndexerKvCache, MlaAttention, MlaKvCache,
};
use crate::modules::gqa::mrope_cpu::apply_mrope_3d_heads_cpu;

impl MlaAttention {
    fn prepare_mrope_expanded_kvs(
        &self,
        cache: &MlaKvCache,
        kv_latents_batch: &[f32],
        num_tokens: usize,
        prior_len: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let kv_rank = self.kv_a_layernorm.dim;
        let kv_b_dim = self.num_heads * (self.qk_nope_head_dim + self.v_head_dim);
        let mut expanded_kvs = vec![0.0_f32; num_tokens * kv_b_dim];
        self.kv_b_proj
            .forward_batch(kv_latents_batch, num_tokens, &mut expanded_kvs);
        if let Some(ref lora) = self.kv_b_lora {
            for (lat_tok, exp_tok) in kv_latents_batch
                .chunks_exact(kv_rank)
                .zip(expanded_kvs.chunks_exact_mut(kv_b_dim))
            {
                lora.apply(lat_tok, exp_tok);
            }
        }
        let mut prior_exp = vec![0.0_f32; prior_len * kv_b_dim];
        if prior_len > 0 {
            let mut prior_latents = vec![0.0_f32; prior_len * kv_rank];
            let mut unpacked = Vec::new();
            for (entry, p_lat) in self
                .cache_views(cache, &mut unpacked)
                .iter()
                .zip(prior_latents.chunks_exact_mut(kv_rank))
            {
                p_lat.copy_from_slice(entry.latent);
            }
            self.kv_b_proj
                .forward_batch(&prior_latents, prior_len, &mut prior_exp);
            if let Some(ref lora) = self.kv_b_lora {
                for (lat_tok, exp_tok) in prior_latents
                    .chunks_exact(kv_rank)
                    .zip(prior_exp.chunks_exact_mut(kv_b_dim))
                {
                    lora.apply(lat_tok, exp_tok);
                }
            }
        }
        (expanded_kvs, prior_exp)
    }

    /// Batched CPU MLA prefill applying explicit 3D `M-RoPE` coordinates `[t, h, w]` and `sections` (`L180.E`).
    pub(crate) fn forward_batch_mrope(
        &self,
        x_batch: &[f32],
        num_tokens: usize,
        (coords, sections): (&[[u32; 3]], [u32; 3]),
        cache: &mut MlaKvCache,
        out_batch: &mut [f32],
    ) -> flm_common::Result<()> {
        if x_batch.len() != num_tokens.saturating_mul(self.hidden_size) {
            return Err(flm_common::Error::InvalidShape(
                ERR_INPUT_DIM_MISMATCH.to_owned(),
            ));
        }
        if out_batch.len() != num_tokens.saturating_mul(self.hidden_size) {
            return Err(flm_common::Error::InvalidShape(
                ERR_OUTPUT_DIM_MISMATCH.to_owned(),
            ));
        }
        if coords.len() < num_tokens {
            return Err(flm_common::Error::InvalidShape(format!(
                "MLA M-RoPE coords length ({}) < num_tokens ({num_tokens})",
                coords.len()
            )));
        }
        if num_tokens == 0 {
            return Ok(());
        }

        let q_rank = self.q_a_layernorm.dim;
        let q_out_dim = self.num_heads * self.qk_head_dim;
        let latent_cache_dim = self.kv_a_layernorm.dim + self.qk_rope_head_dim;
        let total_v_dim = self.num_heads * self.v_head_dim;

        let mut q_a_batch = vec![0.0_f32; num_tokens * q_rank];
        self.q_a_proj
            .forward_batch(x_batch, num_tokens, &mut q_a_batch);
        self.q_a_layernorm
            .forward_batch_inplace(&mut q_a_batch, num_tokens);

        let mut q_batch = vec![0.0_f32; num_tokens * q_out_dim];
        self.q_b_proj
            .forward_batch(&q_a_batch, num_tokens, &mut q_batch);
        if let Some(ref lora) = self.q_b_lora {
            for (qa_tok, q_tok) in q_a_batch
                .chunks_exact(q_rank)
                .zip(q_batch.chunks_exact_mut(q_out_dim))
            {
                lora.apply(qa_tok, q_tok);
            }
        }

        let mut compressed_batch = vec![0.0_f32; num_tokens * latent_cache_dim];
        self.kv_a_proj_with_mqa
            .forward_batch(x_batch, num_tokens, &mut compressed_batch);

        let kv_rank = self.kv_a_layernorm.dim;
        let mut kv_latents_batch = vec![0.0_f32; num_tokens * kv_rank];
        for (comp_tok, kv_lat) in compressed_batch
            .chunks_exact_mut(latent_cache_dim)
            .zip(kv_latents_batch.chunks_exact_mut(kv_rank))
        {
            let (lat, _) = comp_tok.split_at_mut(kv_rank);
            self.kv_a_layernorm.forward_inplace(lat);
            kv_lat.copy_from_slice(lat);
        }

        let prior_len = cache.len();
        let use_absorbed_batch =
            self.kv_b_lora.is_none() && num_tokens < flm_common::MLA_CROSSOVER_QUERY_COUNT;
        let (expanded_kvs_batch, prior_expanded) = if use_absorbed_batch {
            (Vec::new(), Vec::new())
        } else {
            self.prepare_mrope_expanded_kvs(cache, &kv_latents_batch, num_tokens, prior_len)
        };

        let mut gate_batch = if let Some(ref g_proj) = self.g_proj {
            let mut gb = vec![0.0_f32; num_tokens * self.num_heads];
            g_proj.forward_batch(x_batch, num_tokens, &mut gb);
            if let Some(ref lora) = self.g_lora {
                for (x_tok, g_tok) in x_batch
                    .chunks_exact(self.hidden_size)
                    .zip(gb.chunks_exact_mut(self.num_heads))
                {
                    lora.apply(x_tok, g_tok);
                }
            }
            Some(gb)
        } else {
            None
        };

        let mut attn_out_batch = vec![0.0_f32; num_tokens * total_v_dim];
        let rope_cfg = (
            self.rope_inv_freqs(),
            UNIT_ROPE_ATTENTION_SCALING,
            self.rope_theta,
        );

        for (tok_idx, &coord) in coords.iter().take(num_tokens).enumerate() {
            let pos = cache.len();
            let Some(q_tok) = q_batch.get_mut(tok_idx * q_out_dim..(tok_idx + 1) * q_out_dim)
            else {
                continue;
            };
            apply_mrope_3d_heads_cpu(
                q_tok,
                (self.num_heads, self.qk_head_dim),
                RopeLayout::Interleaved,
                rope_cfg,
                coord,
                sections,
            );

            let Some(comp_tok) = compressed_batch
                .get_mut(tok_idx * latent_cache_dim..(tok_idx + 1) * latent_cache_dim)
            else {
                continue;
            };
            let (kv_latent, k_pe) = comp_tok.split_at_mut(self.kv_a_layernorm.dim);
            apply_mrope_3d_heads_cpu(
                k_pe,
                (1, self.qk_rope_head_dim),
                RopeLayout::Interleaved,
                rope_cfg,
                coord,
                sections,
            );
            cache.push(kv_latent, k_pe);

            let Some(attn_out_tok) =
                attn_out_batch.get_mut(tok_idx * total_v_dim..(tok_idx + 1) * total_v_dim)
            else {
                continue;
            };
            if let Some(ref indexer) = self.dsa_indexer
                && self.kv_b_lora.is_none()
                && let (Some(x_tok), Some(q_lat_tok)) = (
                    x_batch.get(tok_idx * self.hidden_size..(tok_idx + 1) * self.hidden_size),
                    q_a_batch.get(tok_idx * q_rank..(tok_idx + 1) * q_rank),
                )
            {
                let selected_positions = {
                    let idx_cache = cache.indexer_cache.get_or_insert_with(|| {
                        IndexerKvCache::from_spec(indexer.spec, flm_common::KvPrecision::Fp8E4m3)
                    });
                    let (_scores, topk) =
                        indexer.step_and_select_positions(x_tok, q_lat_tok, pos, idx_cache);
                    topk
                };
                self.attend_sparse_absorbed_into(q_tok, cache, &selected_positions, attn_out_tok);
            } else if use_absorbed_batch {
                self.attend_absorbed_into(q_tok, cache, attn_out_tok);
            } else {
                let seq_len = prior_len + tok_idx + 1;
                self.attend_batch_token(
                    q_tok,
                    cache,
                    (&prior_expanded, prior_len),
                    &expanded_kvs_batch,
                    seq_len,
                    attn_out_tok,
                );
            }

            if let Some(ref mut gb) = gate_batch
                && let Some(gate_logits) =
                    gb.get(tok_idx * self.num_heads..(tok_idx + 1) * self.num_heads)
            {
                for (g_logit, out_slice) in gate_logits
                    .iter()
                    .zip(attn_out_tok.chunks_exact_mut(self.v_head_dim))
                {
                    let g = 1.0 / (1.0 + (-g_logit).exp());
                    for v in out_slice {
                        *v *= g;
                    }
                }
            }
        }

        self.dense
            .forward_batch(&attn_out_batch, num_tokens, out_batch);
        if let Some(ref lora) = self.dense_lora {
            for (attn_tok, out_tok) in attn_out_batch
                .chunks_exact(total_v_dim)
                .zip(out_batch.chunks_exact_mut(self.hidden_size))
            {
                lora.apply(attn_tok, out_tok);
            }
        }
        Ok(())
    }
}
