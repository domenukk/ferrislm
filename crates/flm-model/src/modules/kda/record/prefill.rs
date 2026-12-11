//! Chunkwise parallel WY prefill recording and host reference preparation for [`KdaAttention`].

use flm_ops::registry::KernelRegistry;
use gpu_compute::{Binding, CommandStream, ComputeKernel, Dispatch};

use super::{DECODE_SEQ_LEN, KdaAttention, KdaDims, dim_u32};
use crate::modules::ComputeResultExt;

const DIM_CHUNK_START: &str = "chunk_start";
const DIM_CHUNK_LEN: &str = "chunk_len";
const DIM_TOK: &str = "tok";
const SOFTPLUS_LINEAR_THRESHOLD: f32 = 20.0;

/// Batch of prefilled KDA tensors `(q_conv, k_conv, v_conv, decay, beta)`.
pub type KdaPrefillTensors = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

/// Kernel handles for KDA chunkwise parallel WY prefill (`L110.C.1`).
#[derive(Debug, Clone, Copy)]
pub struct KdaPrefillKernels<'a> {
    /// Chunkwise parallel WY transform kernel (`ID_KDA_CHUNKWISE_WY`).
    pub kda_chunkwise_wy: &'a dyn ComputeKernel,
    /// Single-token recurrent tail kernel (`ID_KDA_RECURRENT_STEP_KERNEL`).
    pub kda_recurrent_step: &'a dyn ComputeKernel,
}

impl<'a> KdaPrefillKernels<'a> {
    /// Resolve compiled KDA chunkwise parallel WY and recurrent tail kernels from `registry` (`L110.C.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if lazy compilation of either WGSL kernel fails.
    pub fn from_registry(registry: &'a KernelRegistry) -> flm_common::Result<Self> {
        Ok(Self {
            kda_chunkwise_wy: registry.kda_chunkwise_wy_kernel()?,
            kda_recurrent_step: registry.kda_recurrent_step_batch_kernel()?,
        })
    }
}

/// Buffer bindings for KDA chunkwise parallel WY prefill (`L110.C.1`).
#[derive(Debug, Clone, Copy)]
pub struct KdaPrefillBindings<'a> {
    /// Normalized query batch `[num_tokens, num_heads, head_dim]`.
    pub q: &'a dyn Binding,
    /// Normalized key batch `[num_tokens, num_heads, head_dim]`.
    pub k: &'a dyn Binding,
    /// Convolved value batch `[num_tokens, num_heads, head_dim]`.
    pub v: &'a dyn Binding,
    /// Safe decay batch `[num_tokens, num_heads, head_dim]`.
    pub decay: &'a dyn Binding,
    /// Beta gate batch `[num_tokens, num_heads]`.
    pub beta: &'a dyn Binding,
    /// Recurrent state matrix `[num_heads, head_dim, head_dim]`.
    pub state: &'a dyn Binding,
    /// Output head vectors `[num_tokens, num_heads, head_dim]`.
    pub out_y: &'a dyn Binding,
}

impl KdaAttention {
    /// Record GPU prefill execution for KDA gated delta recurrence across `num_tokens` tokens
    /// using the chunkwise parallel WY transform (`chunk_size = 64` or `32`, `L110.C.1`).
    ///
    /// Partitions `num_tokens` into chunks of `chunk_size` (1 dispatch + 1 barrier per chunk),
    /// executing only the `< chunk_size` tail tokens via `kda_recurrent_step_kernel`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dimension conversion, dispatch recording, or barrier
    /// submission fails.
    pub fn record_prefill(
        &self,
        cmd: &mut CommandStream,
        kernels: &KdaPrefillKernels<'_>,
        bindings: &KdaPrefillBindings<'_>,
        num_tokens: usize,
        chunk_size: usize,
    ) -> flm_common::Result<()> {
        let dims = KdaDims::of(self)?;
        let eff_chunk = chunk_size.max(1);
        let operands: [&dyn Binding; 7] = [
            bindings.q,
            bindings.k,
            bindings.v,
            bindings.decay,
            bindings.beta,
            bindings.state,
            bindings.out_y,
        ];

        let full_chunks = if num_tokens >= flm_ops::kernels::kda::KDA_CHUNKWISE_WY_MIN_TOKENS {
            num_tokens.div_euclid(eff_chunk)
        } else {
            0
        };
        let bulk_tokens = full_chunks * eff_chunk;

        for c_idx in 0..full_chunks {
            let chunk_start = dim_u32(c_idx * eff_chunk, DIM_CHUNK_START)?;
            let chunk_len = dim_u32(eff_chunk, DIM_CHUNK_LEN)?;
            let params = flm_ops::kernels::kda::KdaChunkwiseWyParams {
                num_heads: dims.heads,
                head_dim: dims.head_dim,
                chunk_start,
                chunk_len,
            };
            cmd.dispatch_with(
                kernels.kda_chunkwise_wy,
                Dispatch::linear(dims.heads),
                &operands,
                bytemuck::bytes_of(&params),
            )
            .compute()?;
            cmd.barrier_compute().compute()?;
        }

        for tok in bulk_tokens..num_tokens {
            let chunk_start = dim_u32(tok, DIM_TOK)?;
            let params = flm_ops::kernels::kda::KdaChunkwiseWyParams {
                num_heads: dims.heads,
                head_dim: dims.head_dim,
                chunk_start,
                chunk_len: DECODE_SEQ_LEN,
            };
            cmd.dispatch_with(
                kernels.kda_recurrent_step,
                Dispatch::linear(dims.heads),
                &operands,
                bytemuck::bytes_of(&params),
            )
            .compute()?;
            cmd.barrier_compute().compute()?;
        }

        Ok(())
    }

    /// Projects a batch of `num_tokens` embeddings through KDA's projections (`q/k/v/f/b`),
    /// causal short convolutions, L2 `normalize_qk`, and safe gating, returning
    /// `(q_conv_batch, k_conv_batch, v_conv_batch, decay_batch, beta_batch)` (`L110.C.1`).
    #[must_use]
    pub fn prepare_prefill_qkv_decay_beta(
        &self,
        x_batch: &[f32],
        num_tokens: usize,
        (conv_q, conv_k, conv_v): (
            &mut super::super::KdaConvState,
            &mut super::super::KdaConvState,
            &mut super::super::KdaConvState,
        ),
    ) -> KdaPrefillTensors {
        let p_dim = self.proj_dim;
        let n_heads = self.num_heads;

        let mut q_raw = vec![0.0f32; num_tokens * p_dim];
        let mut k_raw = vec![0.0f32; num_tokens * p_dim];
        let mut v_raw = vec![0.0f32; num_tokens * p_dim];
        let mut decay_batch = vec![0.0f32; num_tokens * p_dim];
        let mut beta_batch = vec![0.0f32; num_tokens * n_heads];

        self.q_proj.forward_batch(x_batch, num_tokens, &mut q_raw);
        self.k_proj.forward_batch(x_batch, num_tokens, &mut k_raw);
        self.v_proj.forward_batch(x_batch, num_tokens, &mut v_raw);
        if self.is_qwen && self.f_proj.out_features == n_heads {
            let mut f_heads = vec![0.0f32; num_tokens * n_heads];
            self.f_proj.forward_batch(x_batch, num_tokens, &mut f_heads);
            for (fh_tok, d_tok) in f_heads
                .chunks_exact(n_heads)
                .zip(decay_batch.chunks_exact_mut(p_dim))
            {
                for (&fh, d_head) in fh_tok.iter().zip(d_tok.chunks_exact_mut(self.head_dim)) {
                    d_head.fill(fh);
                }
            }
        } else {
            self.f_proj
                .forward_batch(x_batch, num_tokens, &mut decay_batch);
        }
        self.b_proj
            .forward_batch(x_batch, num_tokens, &mut beta_batch);

        let mut q_conv = vec![0.0f32; num_tokens * p_dim];
        let mut k_conv = vec![0.0f32; num_tokens * p_dim];
        let mut v_conv = vec![0.0f32; num_tokens * p_dim];
        conv_q.prefill(&q_raw, &self.q_conv_weight, num_tokens, &mut q_conv);
        conv_k.prefill(&k_raw, &self.k_conv_weight, num_tokens, &mut k_conv);
        conv_v.prefill(&v_raw, &self.v_conv_weight, num_tokens, &mut v_conv);

        for (q_tok, k_tok) in q_conv
            .chunks_exact_mut(p_dim)
            .zip(k_conv.chunks_exact_mut(p_dim))
        {
            self.normalize_qk(q_tok, k_tok);
        }

        let beta_scale = self.beta_scale();
        for beta_val in &mut beta_batch {
            *beta_val = beta_scale / (1.0 + (-*beta_val).exp());
        }
        for decay_tok in decay_batch.chunks_exact_mut(p_dim) {
            for ((&a_log_val, decay_head), dt_head) in self
                .a_log
                .iter()
                .zip(decay_tok.chunks_exact_mut(self.head_dim))
                .zip(self.dt_bias.chunks_exact(self.head_dim))
            {
                let a = a_log_val.exp();
                for (d_val, &dt_val) in decay_head.iter_mut().zip(dt_head) {
                    let g_pre = *d_val + dt_val;
                    if self.is_qwen {
                        let softplus = if g_pre > SOFTPLUS_LINEAR_THRESHOLD {
                            g_pre
                        } else {
                            g_pre.exp().ln_1p()
                        };
                        *d_val = (-a * softplus).exp();
                    } else {
                        let sig = 1.0 / (1.0 + (-a * g_pre).exp());
                        *d_val = (self.lower_bound * sig).exp();
                    }
                }
            }
        }

        (q_conv, k_conv, v_conv, decay_batch, beta_batch)
    }
}
