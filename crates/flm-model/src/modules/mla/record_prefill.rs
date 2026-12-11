//! Absorbed and expanded multi-token prefill kernel handles and projection helpers for Multi-Head Latent Attention (MLA) (`L110.B.1`).

use flm_ops::registry::KernelRegistry;
use gpu_compute::{CommandStream, ComputeKernel, Dispatch};

use super::{
    MlaAttention,
    record::{MlaParams, MlaRecordBindings, MlaRecordKernels, dim_u32},
};
use crate::modules::ComputeResultExt;

/// Absorbed and expanded multi-token prefill kernel handles (`L110.B.1`).
#[derive(Debug, Clone, Copy)]
pub struct MlaPrefillKernels<'a> {
    /// Absorbed multi-token prefill kernel (`ID_MLA_PREFILL_ABSORBED`, `1 < T < 170`).
    pub prefill_absorbed: &'a dyn ComputeKernel,
    /// Latent KV up-projection kernel (`ID_KV_B_PROJ`, `T >= 170`).
    pub kv_b_proj: &'a dyn ComputeKernel,
    /// Expanded multi-token prefill kernel (`ID_MLA_PREFILL_EXPANDED`, `T >= 170`).
    pub prefill_expanded: &'a dyn ComputeKernel,
}

impl<'a> MlaPrefillKernels<'a> {
    /// Resolve compiled absorbed + expanded MLA prefill kernels from `registry` (`L110.B.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if lazy compilation of any of the 3 WGSL kernels fails.
    pub fn from_registry(registry: &'a KernelRegistry) -> flm_common::Result<Self> {
        let (prefill_absorbed, kv_b_proj, prefill_expanded) =
            registry.mla_prefill_absorbed_kernels()?;
        Ok(Self {
            prefill_absorbed,
            kv_b_proj,
            prefill_expanded,
        })
    }
}

impl MlaAttention {
    /// Record GPU prefill execution for MLA attention across `num_tokens` queries with `past_len`
    /// previously cached tokens (`L110.B.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dispatch recording or barrier submission fails.
    pub fn record_prefill(
        &self,
        cmd: &mut CommandStream,
        kernels: &MlaRecordKernels<'_>,
        bindings: &MlaRecordBindings<'_>,
        past_len: usize,
        num_tokens: usize,
    ) -> flm_common::Result<()> {
        let num_heads_u32 = dim_u32(self.num_heads, "num_heads")?;
        let past_len_u32 = dim_u32(past_len, "past_len")?;
        let num_tokens_u32 = dim_u32(num_tokens, "num_tokens")?;
        let total_seq_u32 = past_len_u32.saturating_add(num_tokens_u32);

        if let (Some(score_k), Some(topk_k), Some(dsa_scratch)) = (
            kernels.dsa_score,
            kernels.dsa_topk,
            kernels.dsa_scratch.as_ref(),
        ) {
            let dims = self.dims()?;
            self.record_dsa_scratch_inputs(
                cmd,
                kernels,
                bindings,
                dsa_scratch,
                dims,
                total_seq_u32 as usize,
            )?;
            let selected_count = self.record_dsa_indexer_topk(
                cmd,
                (score_k, topk_k),
                dsa_scratch.score_bindings(),
                dsa_scratch.out_pos,
                total_seq_u32 as usize,
                false,
            )?;
            let mla_params = MlaParams {
                seq_len: selected_count,
                num_heads: num_heads_u32,
                scale: self.scale,
            };
            if num_tokens_u32 == 1 {
                cmd.dispatch_with(
                    kernels.mla_decode_dsa,
                    Dispatch::linear(num_heads_u32),
                    &[
                        bindings.scratch.q_full,
                        bindings.kv_cache,
                        bindings.require_kv_b_weights()?,
                        bindings.scratch.attn_out,
                        dsa_scratch.out_pos,
                    ],
                    bytemuck::bytes_of(&mla_params),
                )
                .compute()?;
            } else {
                let attn_binds = bindings.core_attn_bindings()?;
                cmd.dispatch_with(
                    kernels.mla_prefill,
                    Dispatch::new(num_heads_u32, num_tokens_u32, 1),
                    &attn_binds,
                    bytemuck::bytes_of(&mla_params),
                )
                .compute()?;
            }
            return cmd.barrier_compute().compute();
        }

        if let Some(prefill_k) = kernels.prefill_absorbed {
            let absorbed_params = flm_ops::kernels::mla::MlaPrefillAbsorbedParams {
                past_len: past_len_u32,
                num_tokens: num_tokens_u32,
                num_heads: num_heads_u32,
                scale: self.scale,
            };
            let use_absorbed = self.kv_b_lora.is_none()
                && (num_tokens < flm_common::MLA_CROSSOVER_QUERY_COUNT
                    || bindings.scratch.expanded_kv.is_none());

            if use_absorbed {
                let attn_binds = bindings.core_attn_bindings()?;
                cmd.dispatch_with(
                    prefill_k.prefill_absorbed,
                    Dispatch::new(num_heads_u32, num_tokens_u32, 1),
                    &attn_binds,
                    bytemuck::bytes_of(&absorbed_params),
                )
                .compute()?;
                return cmd.barrier_compute().compute();
            }

            if let Some(expanded_kv) = bindings.scratch.expanded_kv {
                let total_expanded_dim = dim_u32(
                    self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
                    "total_expanded_dim",
                )?;
                let col_blocks =
                    total_expanded_dim.div_ceil(flm_ops::kernels::mla::MLA_WORKGROUP_SIZE);
                cmd.dispatch_with(
                    prefill_k.kv_b_proj,
                    Dispatch::new(col_blocks, total_seq_u32, 1),
                    &[
                        bindings.scratch.q_full,
                        bindings.kv_cache,
                        bindings.require_kv_b_weights()?,
                        expanded_kv,
                    ],
                    bytemuck::bytes_of(&absorbed_params),
                )
                .compute()?;
                cmd.barrier_compute().compute()?;

                cmd.dispatch_with(
                    prefill_k.prefill_expanded,
                    Dispatch::new(num_heads_u32, num_tokens_u32, 1),
                    &[
                        bindings.scratch.q_full,
                        bindings.kv_cache,
                        expanded_kv,
                        bindings.scratch.attn_out,
                    ],
                    bytemuck::bytes_of(&absorbed_params),
                )
                .compute()?;
                return cmd.barrier_compute().compute();
            }
        }

        let mla_params = MlaParams {
            seq_len: total_seq_u32,
            num_heads: num_heads_u32,
            scale: self.scale,
        };
        let attn_binds = bindings.core_attn_bindings()?;
        cmd.dispatch_with(
            kernels.mla_prefill,
            Dispatch::new(num_heads_u32, num_tokens_u32, 1),
            &attn_binds,
            bytemuck::bytes_of(&mla_params),
        )
        .compute()?;
        cmd.barrier_compute().compute()
    }

    /// Returns the dense `[4096, 512]` (`[num_heads * (qk_nope + v), kv_lora_rank]`) matrix of
    /// `kv_b_proj` weights reconstructed from the absorbed `w_uk` and `w_uv` matrices (`L110.B.1`).
    #[must_use]
    pub fn dequantized_kv_b_proj(&self) -> Vec<f32> {
        let (out_features, in_features) = (self.kv_b_proj.out_features, self.kv_b_proj.in_features);
        let mut mat = vec![0.0f32; out_features * in_features];
        let mut basis = vec![0.0f32; in_features];
        let mut col = vec![0.0f32; out_features];
        for c in 0..in_features {
            if let Some(slot) = basis.get_mut(c) {
                *slot = 1.0;
            }
            self.kv_b_proj.forward(&basis, &mut col);
            if let Some(slot) = basis.get_mut(c) {
                *slot = 0.0;
            }
            for (r, &val) in col.iter().enumerate() {
                if let Some(dst) = mat.get_mut(r * in_features + c) {
                    *dst = val;
                }
            }
        }
        mat
    }

    /// Projects a batch of `num_tokens` embeddings starting at position `past_len` into
    /// `(q_batch, kv_compressed_batch)` with `RoPE` applied (`L110.B.1`).
    #[must_use]
    pub fn project_prefill_q_and_kv(
        &self,
        x_batch: &[f32],
        past_len: usize,
        num_tokens: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let q_rank = self.q_a_layernorm.dim;
        let q_out_dim = self.num_heads * self.qk_head_dim;
        let kv_rank = self.kv_a_layernorm.dim;
        let latent_cache_dim = kv_rank + self.qk_rope_head_dim;
        let mut q_a_batch = vec![0.0f32; num_tokens * q_rank];
        self.q_a_proj
            .forward_batch(x_batch, num_tokens, &mut q_a_batch);
        self.q_a_layernorm
            .forward_batch_inplace(&mut q_a_batch, num_tokens);
        let mut q_batch = vec![0.0f32; num_tokens * q_out_dim];
        self.q_b_proj
            .forward_batch(&q_a_batch, num_tokens, &mut q_batch);
        let mut compressed_batch = vec![0.0f32; num_tokens * latent_cache_dim];
        self.kv_a_proj_with_mqa
            .forward_batch(x_batch, num_tokens, &mut compressed_batch);
        for comp_tok in compressed_batch.chunks_exact_mut(latent_cache_dim) {
            let (lat, _) = comp_tok.split_at_mut(kv_rank);
            self.kv_a_layernorm.forward_inplace(lat);
        }
        let mut rope_cos_sin = vec![(0.0f32, 0.0f32); self.qk_rope_head_dim >> 1];
        for tok_idx in 0..num_tokens {
            self.fill_rope_cos_sin(past_len + tok_idx, &mut rope_cos_sin);
            if let Some(q_tok) = q_batch.get_mut(tok_idx * q_out_dim..(tok_idx + 1) * q_out_dim) {
                for head_q in q_tok.chunks_exact_mut(self.qk_head_dim) {
                    let (_q_nope, q_rope) = head_q.split_at_mut(self.qk_nope_head_dim);
                    Self::apply_rope_with_cos_sin(q_rope, &rope_cos_sin);
                }
            }
            if let Some(comp_tok) = compressed_batch
                .get_mut(tok_idx * latent_cache_dim..(tok_idx + 1) * latent_cache_dim)
            {
                let (_kv_latent, k_pe) = comp_tok.split_at_mut(kv_rank);
                Self::apply_rope_with_cos_sin(k_pe, &rope_cos_sin);
            }
        }
        (q_batch, compressed_batch)
    }
}
