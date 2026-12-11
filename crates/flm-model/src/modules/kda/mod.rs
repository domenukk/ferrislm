//! Kimi Delta Attention (KDA) linear attention with gated delta-rule recurrence.

use crate::{
    constants::{KDA_HEAD_DIM, KDA_L2_NORM_EPS, KDA_SAFE_GATE_LOWER_BOUND},
    modules::{dim_to_f32_checked, linear::QuantLinear, lora::LoraDelta, norm::RmsNorm},
};

pub mod batch;
pub mod decode_fused;
pub mod record;
pub mod state;
mod step;
pub use batch::{KdaBatchBindings, KdaBatchKernels};
pub use decode_fused::prewarm_kda_decode_fused_kernel;
pub use record::{
    ConvChannelBindings, KdaConvChannels, KdaGateBindings, KdaOutNormBindings, KdaPrefillBindings,
    KdaPrefillKernels, KdaProjBindings, KdaRawBindings, KdaRecordBindings, KdaRecordKernels,
    KdaSsmBindings,
};
pub use state::{
    Fp8E4m3Anchor, KDA_HEAD_MATRIX_ELEMENTS, KDA_LAYER_STATE_ELEMENTS, KDA_NUM_HEADS_EDGE0_8B,
    KDA_NUM_LAYERS_EDGE0_8B, KDA_STATE_BF16_HOT_BYTES, KDA_STATE_F32_BYTES,
    KDA_STATE_FP8_ANCHOR_MAX_BYTES, KDA_STATE_FP8_ANCHOR_WARM_BYTES, KDA_TOTAL_STATE_ELEMENTS,
    KdaBf16HotState, KdaConvState, KdaFp8AnchorCheckpoint, KdaRecurrentState,
    KdaSpeculativeStateRing, KdaSpeculativeStepSnapshot, KdaStatePrecision,
};
use step::{KDA_DECODE_SCRATCH, KdaHeadStepInputs, step_kda_head_f32};

const ERR_INPUT_DIM_MISMATCH: &str = "KDA input dimension mismatch";
const ERR_OUTPUT_DIM_MISMATCH: &str = "KDA output dimension mismatch";
const MIN_PARALLEL_KDA_HEADS: usize = 8;
const MIN_PARALLEL_KDA_HEAD_SQ: usize = 4096;

/// KDA Attention module with safe-gate delta recurrence.
#[derive(Debug, Clone)]
pub struct KdaAttention {
    /// Hidden dimension ($1536$).
    pub hidden_size: usize,
    /// Number of heads ($16$).
    pub num_heads: usize,
    /// Dimension per head ($128$).
    pub head_dim: usize,
    /// Total projection dimension ($2048$).
    pub proj_dim: usize,
    /// Scale factor ($128^{-0.5}$).
    pub scale: f32,
    /// Safe-gate lower bound clamp ($-5.0$).
    pub lower_bound: f32,
    /// Whether this layer uses Qwen `GatedDeltaNet` numerics (softplus decay, `RMSNorm` Q/K).
    pub is_qwen: bool,
    /// Whether the output gate uses `sigmoid(z)` instead of `silu(z)` when `is_qwen` is enabled
    /// (`GigaChat4` `GatedDeltaOutNorm`).
    pub use_sigmoid_gate: bool,
    /// When `true` (`OLMicro` / DeltaNet-2 `linear_allow_neg_eigval`), scales `beta = 2 * sigmoid(beta_raw)`
    /// so the Householder transition `I - beta k k^T` covers negative eigenvalues in `[-1, 1)`.
    pub allow_neg_eigval: bool,

    /// Query projection ($1536 \to 2048$).
    pub q_proj: QuantLinear,
    /// Key projection ($1536 \to 2048$).
    pub k_proj: QuantLinear,
    /// Value projection ($1536 \to 2048$).
    pub v_proj: QuantLinear,
    /// Forget gate projection ($1536 \to 2048$).
    pub f_proj: QuantLinear,
    /// Beta write strength projection ($1536 \to 16$).
    pub b_proj: QuantLinear,
    /// Output gate projection ($1536 \to 2048$).
    pub g_proj: QuantLinear,
    /// Output projection ($2048 \to 1536$).
    pub o_proj: QuantLinear,

    /// Depthwise short convolution weights for Q: `[2048 x 4]`.
    pub q_conv_weight: Vec<f32>,
    /// Depthwise short convolution weights for K: `[2048 x 4]`.
    pub k_conv_weight: Vec<f32>,
    /// Depthwise short convolution weights for V: `[2048 x 4]`.
    pub v_conv_weight: Vec<f32>,

    /// Per-head log decay rates: `[16]`.
    pub a_log: Vec<f32>,
    /// Channel delta-t biases: `[2048]`.
    pub dt_bias: Vec<f32>,
    /// Head output `RMSNorm` ($128$).
    pub o_norm: RmsNorm,

    /// Optional `LoRA` on `q_proj`.
    pub q_lora: Option<LoraDelta>,
    /// Optional `LoRA` on `k_proj`.
    pub k_lora: Option<LoraDelta>,
    /// Optional `LoRA` on `v_proj`.
    pub v_lora: Option<LoraDelta>,
    /// Optional `LoRA` on `f_proj`.
    pub f_lora: Option<LoraDelta>,
    /// Optional `LoRA` on `b_proj`.
    pub b_lora: Option<LoraDelta>,
    /// Optional `LoRA` on `g_proj`.
    pub g_lora: Option<LoraDelta>,
    /// Optional `LoRA` on `o_proj`.
    pub o_lora: Option<LoraDelta>,
}

/// Linear projections belonging to a KDA Attention block.
#[derive(Debug, Clone)]
pub struct KdaProjections {
    /// Query projection ($1536 \to 2048$).
    pub q_proj: QuantLinear,
    /// Key projection ($1536 \to 2048$).
    pub k_proj: QuantLinear,
    /// Value projection ($1536 \to 2048$).
    pub v_proj: QuantLinear,
    /// Forget gate projection ($1536 \to 2048$).
    pub f_proj: QuantLinear,
    /// Beta write strength projection ($1536 \to 16$).
    pub b_proj: QuantLinear,
    /// Output gate projection ($1536 \to 2048$).
    pub g_proj: QuantLinear,
    /// Output projection ($2048 \to 1536$).
    pub o_proj: QuantLinear,
}

/// Host-side (`Vec<f32>`) convolution and recurrent parameters of a KDA attention block; the
/// device-resident counterpart is [`crate::model::graph_weights::KdaWeights`].
#[derive(Debug, Clone)]
pub struct KdaCpuWeights {
    /// Depthwise short convolution weights for Q: `[2048 x 4]`.
    pub q_conv_weight: Vec<f32>,
    /// Depthwise short convolution weights for K: `[2048 x 4]`.
    pub k_conv_weight: Vec<f32>,
    /// Depthwise short convolution weights for V: `[2048 x 4]`.
    pub v_conv_weight: Vec<f32>,
    /// Per-head log decay rates: `[16]`.
    pub a_log: Vec<f32>,
    /// Channel delta-t biases: `[2048]`.
    pub dt_bias: Vec<f32>,
    /// Head output `RMSNorm` ($128$).
    pub o_norm: RmsNorm,
}

#[derive(Debug)]
struct KdaRawBatch {
    q_raw: Vec<f32>,
    k_raw: Vec<f32>,
    v_raw: Vec<f32>,
    decay: Vec<f32>,
    beta: Vec<f32>,
    gate: Vec<f32>,
}

impl KdaAttention {
    /// Create a new KDA Attention module.
    #[must_use]
    pub fn new(projections: KdaProjections, weights: KdaCpuWeights) -> Self {
        let hidden_size = projections.q_proj.in_features;
        let proj_dim = projections.q_proj.out_features;
        let num_heads = projections.b_proj.out_features;
        let head_dim = weights.o_norm.weight.len();
        let scale = dim_to_f32_checked(head_dim).powf(-0.5);
        Self {
            hidden_size,
            num_heads,
            head_dim,
            proj_dim,
            scale,
            lower_bound: KDA_SAFE_GATE_LOWER_BOUND,
            is_qwen: false,
            use_sigmoid_gate: false,
            allow_neg_eigval: false,
            q_proj: projections.q_proj,
            k_proj: projections.k_proj,
            v_proj: projections.v_proj,
            f_proj: projections.f_proj,
            b_proj: projections.b_proj,
            g_proj: projections.g_proj,
            o_proj: projections.o_proj,
            q_conv_weight: weights.q_conv_weight,
            k_conv_weight: weights.k_conv_weight,
            v_conv_weight: weights.v_conv_weight,
            a_log: weights.a_log,
            dt_bias: weights.dt_bias,
            o_norm: weights.o_norm,
            q_lora: None,
            k_lora: None,
            v_lora: None,
            f_lora: None,
            b_lora: None,
            g_lora: None,
            o_lora: None,
        }
    }

    /// Enable or disable Qwen `GatedDeltaNet` numerics mode.
    #[must_use]
    pub const fn with_qwen_mode(mut self, is_qwen: bool) -> Self {
        self.is_qwen = is_qwen;
        self
    }

    /// Enable or disable `sigmoid(z)` output gating when `is_qwen` is active (`GigaChat4`).
    #[must_use]
    pub const fn with_sigmoid_gate(mut self, use_sigmoid_gate: bool) -> Self {
        self.use_sigmoid_gate = use_sigmoid_gate;
        self
    }

    /// Enable or disable negative-eigenvalue DeltaNet-2 (`beta = 2 * sigmoid(beta_raw)`, `OLMicro`).
    #[must_use]
    pub const fn with_allow_neg_eigval(mut self, allow_neg_eigval: bool) -> Self {
        self.allow_neg_eigval = allow_neg_eigval;
        self
    }

    /// Multiplicative beta scale (`2.0` when `allow_neg_eigval` is enabled, `1.0` otherwise).
    #[must_use]
    pub const fn beta_scale(&self) -> f32 {
        if self.allow_neg_eigval { 2.0 } else { 1.0 }
    }

    /// Returns `true` when the output norm gate applies `SiLU(z)` instead of `sigmoid(z)`.
    #[must_use]
    pub const fn uses_silu_output_gate(&self) -> bool {
        self.is_qwen && !self.use_sigmoid_gate
    }

    /// Returns `true` if any KDA projection has an active `LoRA` delta adapter.
    #[must_use]
    pub const fn has_active_lora(&self) -> bool {
        self.q_lora.is_some()
            || self.k_lora.is_some()
            || self.v_lora.is_some()
            || self.f_lora.is_some()
            || self.b_lora.is_some()
            || self.g_lora.is_some()
            || self.o_lora.is_some()
    }

    /// Returns `true` when every projection keeps host-readable weights, which the CPU-side
    /// projections of [`Self::forward_batch_gpu`] require. Large projections of GPU-resident models
    /// drop their host copy after upload (`QuantBuffer::DeviceUploaded`) and read as empty on CPU.
    #[must_use]
    pub fn has_host_projection_weights(&self) -> bool {
        [
            &self.q_proj,
            &self.k_proj,
            &self.v_proj,
            &self.f_proj,
            &self.b_proj,
            &self.g_proj,
            &self.o_proj,
        ]
        .into_iter()
        .all(QuantLinear::has_host_weights)
    }

    fn normalize_qk(&self, q_conv: &mut [f32], k_conv: &mut [f32]) {
        for (q_head, k_head) in q_conv
            .chunks_exact_mut(self.head_dim)
            .zip(k_conv.chunks_exact_mut(self.head_dim))
        {
            if self.is_qwen {
                let dim_f32 = dim_to_f32_checked(self.head_dim);
                let q_rms: f32 =
                    (q_head.iter().map(|&v| v * v).sum::<f32>() / dim_f32 + KDA_L2_NORM_EPS).sqrt();
                let q_scale = (self.scale * self.scale) / q_rms;
                for v in q_head {
                    *v *= q_scale;
                }

                let k_rms: f32 =
                    (k_head.iter().map(|&v| v * v).sum::<f32>() / dim_f32 + KDA_L2_NORM_EPS).sqrt();
                let k_scale = self.scale / k_rms;
                for v in k_head {
                    *v *= k_scale;
                }
            } else {
                let q_norm: f32 = q_head.iter().map(|&v| v * v).sum::<f32>().sqrt();
                let q_scale = self.scale / (q_norm + KDA_L2_NORM_EPS);
                for v in q_head {
                    *v *= q_scale;
                }

                let k_norm: f32 = k_head.iter().map(|&v| v * v).sum::<f32>().sqrt();
                let k_scale = 1.0 / (k_norm + KDA_L2_NORM_EPS);
                for v in k_head {
                    *v *= k_scale;
                }
            }
        }
    }

    fn apply_safe_gating_inplace(&self, beta: &mut [f32], decay: &mut [f32]) {
        let beta_scale = self.beta_scale();
        for beta_val in beta.iter_mut() {
            *beta_val = beta_scale / (1.0 + (-*beta_val).exp());
        }

        for ((&a_log_val, decay_head), dt_head) in self
            .a_log
            .iter()
            .zip(decay.chunks_exact_mut(self.head_dim))
            .zip(self.dt_bias.chunks_exact(self.head_dim))
        {
            let a = a_log_val.exp();
            for (d_val, &dt_val) in decay_head.iter_mut().zip(dt_head) {
                let g_pre = *d_val + dt_val;
                if self.is_qwen {
                    let softplus = if g_pre > 20.0 {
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

    /// Irreducible sequential state recurrence step for a single token across all heads (`L83.A.5`).
    #[inline]
    pub fn kda_recurrent_step(
        &self,
        qkv_conv: (&[f32], &[f32], &[f32]),
        beta: &[f32],
        decay: &[f32],
        ssm: &mut KdaRecurrentState,
        y_heads: &mut [f32],
    ) {
        self.recurrent_step_into(qkv_conv, beta, decay, ssm, y_heads);
    }

    fn recurrent_step_into(
        &self,
        (q_conv, k_conv, v_conv): (&[f32], &[f32], &[f32]),
        beta: &[f32],
        decay: &[f32],
        ssm: &mut KdaRecurrentState,
        y_heads: &mut [f32],
    ) {
        let head_dim = self.head_dim;
        let head_sq = head_dim * head_dim;
        if head_dim == 0 {
            return;
        }
        let n_heads = beta
            .len()
            .min(q_conv.chunks_exact(head_dim).len())
            .min(k_conv.chunks_exact(head_dim).len())
            .min(v_conv.chunks_exact(head_dim).len())
            .min(decay.chunks_exact(head_dim).len())
            .min(y_heads.chunks_exact(head_dim).len())
            .min(ssm.state.chunks_exact(head_sq).len());

        if n_heads >= MIN_PARALLEL_KDA_HEADS
            && head_sq >= MIN_PARALLEL_KDA_HEAD_SQ
            && flm_common::parallelism::active_parallel_scopes() == 0
            && let (Some(out_active), Some(state_active)) = (
                y_heads.get_mut(..n_heads * head_dim),
                ssm.state.get_mut(..n_heads * head_sq),
            )
        {
            flm_common::parallel_scoped::scoped_chunks2_mut(
                out_active,
                head_dim,
                state_active,
                head_sq,
                |h, out_slice, state_head| {
                    let h_range = h * head_dim..(h + 1) * head_dim;
                    if let (Some(q_s), Some(k_s), Some(v_s), Some(d_s), Some(&b_val)) = (
                        q_conv.get(h_range.clone()),
                        k_conv.get(h_range.clone()),
                        v_conv.get(h_range.clone()),
                        decay.get(h_range),
                        beta.get(h),
                    ) {
                        step_kda_head_f32(
                            KdaHeadStepInputs {
                                q: q_s,
                                k: k_s,
                                v: v_s,
                                d: d_s,
                                b_val,
                                head_dim,
                            },
                            state_head,
                            out_slice,
                        );
                    }
                },
            );
            return;
        }

        for (((((q_slice, k_slice), v_slice), d_slice), out_slice), (&b_val, state_head)) in q_conv
            .chunks_exact(head_dim)
            .zip(k_conv.chunks_exact(head_dim))
            .zip(v_conv.chunks_exact(head_dim))
            .zip(decay.chunks_exact(head_dim))
            .zip(y_heads.chunks_exact_mut(head_dim))
            .zip(beta.iter().zip(ssm.state.chunks_exact_mut(head_sq)))
        {
            step_kda_head_f32(
                KdaHeadStepInputs {
                    q: q_slice,
                    k: k_slice,
                    v: v_slice,
                    d: d_slice,
                    b_val,
                    head_dim,
                },
                state_head,
                out_slice,
            );
        }
    }

    fn apply_output_gate_inplace(&self, gate: &[f32], y_heads: &mut [f32]) {
        for (head_out, gate_head) in y_heads
            .chunks_exact_mut(self.head_dim)
            .zip(gate.chunks_exact(self.head_dim))
        {
            self.o_norm.forward_inplace(head_out);

            for (v, &g) in head_out.iter_mut().zip(gate_head) {
                let sig = 1.0 / (1.0 + (-g).exp());
                let act = if self.uses_silu_output_gate() {
                    g * sig
                } else {
                    sig
                };
                *v *= act;
            }
        }
    }

    /// Single-token forward pass executing short convs, safe gating, and gated delta rule.
    ///
    /// # Panics
    /// Panics if `x.len != self.hidden_size` or `out.len != self.hidden_size`.
    pub fn forward(
        &self,
        x: &[f32],
        conv_q: &mut KdaConvState,
        conv_k: &mut KdaConvState,
        conv_v: &mut KdaConvState,
        ssm: &mut KdaRecurrentState,
        out: &mut [f32],
    ) {
        assert_eq!(x.len(), self.hidden_size, "{ERR_INPUT_DIM_MISMATCH}");
        assert_eq!(out.len(), self.hidden_size, "{ERR_OUTPUT_DIM_MISMATCH}");

        let p_dim = self.proj_dim;
        let n_heads = self.num_heads;

        KDA_DECODE_SCRATCH.with(|cell| {
            let mut scratch = cell.take();
            scratch.reserve(p_dim, n_heads);
            if let (
                Some(q_raw),
                Some(k_raw),
                Some(v_raw),
                Some(q_conv),
                Some(k_conv),
                Some(v_conv),
                Some(decay),
                Some(gate),
                Some(y_heads),
                Some(beta),
            ) = (
                scratch.q_raw.get_mut(..p_dim),
                scratch.k_raw.get_mut(..p_dim),
                scratch.v_raw.get_mut(..p_dim),
                scratch.q_conv.get_mut(..p_dim),
                scratch.k_conv.get_mut(..p_dim),
                scratch.v_conv.get_mut(..p_dim),
                scratch.decay.get_mut(..p_dim),
                scratch.gate.get_mut(..p_dim),
                scratch.y_heads.get_mut(..p_dim),
                scratch.beta.get_mut(..n_heads),
            ) {
                let compact_f = self.is_qwen && self.f_proj.out_features == n_heads;
                if compact_f {
                    self.q_proj.forward(x, q_raw);
                    self.k_proj.forward(x, k_raw);
                    self.v_proj.forward(x, v_raw);
                    for (lora, dst) in [
                        (&self.q_lora, &mut *q_raw),
                        (&self.k_lora, &mut *k_raw),
                        (&self.v_lora, &mut *v_raw),
                    ] {
                        if let Some(lora) = lora {
                            lora.apply(x, dst);
                        }
                    }
                    // Project only `num_heads` forget-gate scalars (128x less work than `[proj_dim]`),
                    // then scatter into head offsets consumed by `apply_safe_gating_inplace`.
                    if let Some(f_heads) = decay.get_mut(..n_heads) {
                        self.f_proj.forward(x, f_heads);
                        if let Some(ref lora) = self.f_lora {
                            lora.apply(x, f_heads);
                        }
                    }
                    for h in (0..n_heads).rev() {
                        if let Some(&fh) = decay.get(h)
                            && let Some(head_slice) =
                                decay.get_mut(h * self.head_dim..(h + 1) * self.head_dim)
                        {
                            head_slice.fill(fh);
                        }
                    }
                } else {
                    // 1. Grouped input projections: [q, k, v, f] share repacked/streamed tier; [b, g] share stored tier.
                    QuantLinear::forward_group(
                        [&self.q_proj, &self.k_proj, &self.v_proj, &self.f_proj],
                        x,
                        1,
                        [&mut *q_raw, &mut *k_raw, &mut *v_raw, &mut *decay],
                    );
                    for (lora, dst) in [
                        (&self.q_lora, &mut *q_raw),
                        (&self.k_lora, &mut *k_raw),
                        (&self.v_lora, &mut *v_raw),
                        (&self.f_lora, &mut *decay),
                    ] {
                        if let Some(lora) = lora {
                            lora.apply(x, dst);
                        }
                    }
                }

                QuantLinear::forward_group(
                    [&self.b_proj, &self.g_proj],
                    x,
                    1,
                    [&mut *beta, &mut *gate],
                );
                if let Some(ref lora) = self.b_lora {
                    lora.apply(x, beta);
                }
                if let Some(ref lora) = self.g_lora {
                    lora.apply(x, gate);
                }

                // 2. Short causal convolutions
                conv_q.step(q_raw, &self.q_conv_weight, q_conv);
                conv_k.step(k_raw, &self.k_conv_weight, k_conv);
                conv_v.step(v_raw, &self.v_conv_weight, v_conv);

                // 3. Per-head normalization on Q and K
                self.normalize_qk(q_conv, k_conv);

                // 4. Safe gating
                self.apply_safe_gating_inplace(beta, decay);

                // 5. Gated delta rule recurrence
                self.recurrent_step_into((q_conv, k_conv, v_conv), beta, decay, ssm, y_heads);

                // 6. Gated output RMSNorm
                self.apply_output_gate_inplace(gate, y_heads);

                // 7. Output projection: o_proj
                self.o_proj.forward(y_heads, out);
                if let Some(ref lora) = self.o_lora {
                    lora.apply(y_heads, out);
                }
            }
            cell.set(scratch);
        });
    }

    fn project_input_batch(&self, x_batch: &[f32], num_tokens: usize) -> KdaRawBatch {
        let p_dim = self.proj_dim;
        let n_heads = self.num_heads;

        let mut q_raw = vec![0.0f32; num_tokens * p_dim];
        let mut k_raw = vec![0.0f32; num_tokens * p_dim];
        let mut v_raw = vec![0.0f32; num_tokens * p_dim];
        let mut decay = vec![0.0f32; num_tokens * p_dim];
        let mut beta = vec![0.0f32; num_tokens * n_heads];
        let mut gate = vec![0.0f32; num_tokens * p_dim];

        if self.is_qwen && self.f_proj.out_features == n_heads {
            self.q_proj.forward_batch(x_batch, num_tokens, &mut q_raw);
            self.k_proj.forward_batch(x_batch, num_tokens, &mut k_raw);
            self.v_proj.forward_batch(x_batch, num_tokens, &mut v_raw);
            let mut f_heads = vec![0.0f32; num_tokens * n_heads];
            self.f_proj.forward_batch(x_batch, num_tokens, &mut f_heads);
            if let Some(ref lora) = self.f_lora {
                for (x_tok, fh_tok) in x_batch
                    .chunks_exact(self.hidden_size)
                    .zip(f_heads.chunks_exact_mut(n_heads))
                {
                    lora.apply(x_tok, fh_tok);
                }
            }
            for (fh_tok, d_tok) in f_heads
                .chunks_exact(n_heads)
                .zip(decay.chunks_exact_mut(p_dim))
            {
                for (&fh, d_head) in fh_tok.iter().zip(d_tok.chunks_exact_mut(self.head_dim)) {
                    d_head.fill(fh);
                }
            }
            for (lora, dst) in [
                (&self.q_lora, &mut q_raw),
                (&self.k_lora, &mut k_raw),
                (&self.v_lora, &mut v_raw),
            ] {
                if let Some(lora) = lora {
                    for (x_tok, dst_tok) in x_batch
                        .chunks_exact(self.hidden_size)
                        .zip(dst.chunks_exact_mut(p_dim))
                    {
                        lora.apply(x_tok, dst_tok);
                    }
                }
            }
        } else {
            QuantLinear::forward_group(
                [&self.q_proj, &self.k_proj, &self.v_proj, &self.f_proj],
                x_batch,
                num_tokens,
                [&mut q_raw, &mut k_raw, &mut v_raw, &mut decay],
            );
            for (lora, dst) in [
                (&self.q_lora, &mut q_raw),
                (&self.k_lora, &mut k_raw),
                (&self.v_lora, &mut v_raw),
                (&self.f_lora, &mut decay),
            ] {
                if let Some(lora) = lora {
                    for (x_tok, dst_tok) in x_batch
                        .chunks_exact(self.hidden_size)
                        .zip(dst.chunks_exact_mut(p_dim))
                    {
                        lora.apply(x_tok, dst_tok);
                    }
                }
            }
        }

        QuantLinear::forward_group(
            [&self.b_proj, &self.g_proj],
            x_batch,
            num_tokens,
            [&mut beta, &mut gate],
        );
        if let Some(ref lora) = self.b_lora {
            for (x_tok, b_tok) in x_batch
                .chunks_exact(self.hidden_size)
                .zip(beta.chunks_exact_mut(n_heads))
            {
                lora.apply(x_tok, b_tok);
            }
        }
        if let Some(ref lora) = self.g_lora {
            for (x_tok, g_tok) in x_batch
                .chunks_exact(self.hidden_size)
                .zip(gate.chunks_exact_mut(p_dim))
            {
                lora.apply(x_tok, g_tok);
            }
        }

        KdaRawBatch {
            q_raw,
            k_raw,
            v_raw,
            decay,
            beta,
            gate,
        }
    }

    /// Batched multi-token prefill forward pass executing all 7 linear projections (`q/k/v/f/b/g/o_proj`)
    /// as `[num_tokens, dim]` batched matrix multiplications (`qmm`), stepping only the short causal
    /// convolutions and delta-rule recurrence across `0..num_tokens`.
    ///
    /// # Panics
    /// Panics if `x_batch.len != num_tokens * self.hidden_size` or `out_batch.len != num_tokens * self.hidden_size`.
    pub fn forward_batch(
        &self,
        x_batch: &[f32],
        num_tokens: usize,
        (conv_q, conv_k, conv_v): (&mut KdaConvState, &mut KdaConvState, &mut KdaConvState),
        ssm: &mut KdaRecurrentState,
        out_batch: &mut [f32],
    ) {
        self.forward_batch_with_snapshots(
            x_batch,
            num_tokens,
            (conv_q, conv_k, conv_v),
            ssm,
            out_batch,
            None,
        );
    }

    /// Batched multi-token forward pass that optionally captures a [`KdaSpeculativeStepSnapshot`]
    /// after each token step `0..num_tokens` for exact `O(1)` speculative / prefix rollback (`L162.F.4`).
    ///
    /// # Panics
    /// Panics if `x_batch.len != num_tokens * self.hidden_size` or `out_batch.len != num_tokens * self.hidden_size`.
    pub fn forward_batch_with_snapshots(
        &self,
        x_batch: &[f32],
        num_tokens: usize,
        (conv_q, conv_k, conv_v): (&mut KdaConvState, &mut KdaConvState, &mut KdaConvState),
        ssm: &mut KdaRecurrentState,
        out_batch: &mut [f32],
        snapshots_out: Option<&mut Vec<KdaSpeculativeStepSnapshot>>,
    ) {
        assert_eq!(
            x_batch.len(),
            num_tokens.saturating_mul(self.hidden_size),
            "{ERR_INPUT_DIM_MISMATCH}"
        );
        assert_eq!(
            out_batch.len(),
            num_tokens.saturating_mul(self.hidden_size),
            "{ERR_OUTPUT_DIM_MISMATCH}"
        );
        if num_tokens == 0 {
            return;
        }
        if num_tokens == 1 {
            self.forward(x_batch, conv_q, conv_k, conv_v, ssm, out_batch);
            if let Some(sink) = snapshots_out {
                sink.push(KdaSpeculativeStepSnapshot {
                    step_idx: 0,
                    h: ssm.state.clone(),
                    conv_q: conv_q.buffer.clone(),
                    conv_k: conv_k.buffer.clone(),
                    conv_v: conv_v.buffer.clone(),
                });
            }
            return;
        }

        let p_dim = self.proj_dim;
        let mut y_heads_batch = vec![0.0f32; num_tokens * p_dim];

        let KdaRawBatch {
            q_raw: q_raw_batch,
            k_raw: k_raw_batch,
            v_raw: v_raw_batch,
            decay: mut decay_batch,
            beta: mut beta_batch,
            gate: gate_batch,
        } = self.project_input_batch(x_batch, num_tokens);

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
                        let softplus = if g_pre > 20.0 {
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

        if let Some(sink) = snapshots_out {
            self.step_batch_recurrence_capturing_snapshots(
                (&q_raw_batch, &k_raw_batch, &v_raw_batch),
                (&decay_batch, &beta_batch),
                num_tokens,
                (conv_q, conv_k, conv_v),
                ssm,
                (&mut y_heads_batch, sink),
            );
        } else {
            self.step_batch_recurrence_prefill(
                (&q_raw_batch, &k_raw_batch, &v_raw_batch),
                (&decay_batch, &beta_batch),
                num_tokens,
                (conv_q, conv_k, conv_v),
                ssm,
                &mut y_heads_batch,
            );
        }

        for (y_tok, gate_tok) in y_heads_batch
            .chunks_exact_mut(p_dim)
            .zip(gate_batch.chunks_exact(p_dim))
        {
            for (head_out, gate_head) in y_tok
                .chunks_exact_mut(self.head_dim)
                .zip(gate_tok.chunks_exact(self.head_dim))
            {
                self.o_norm.forward_inplace(head_out);
                for (v, &g) in head_out.iter_mut().zip(gate_head) {
                    let sig = 1.0 / (1.0 + (-g).exp());
                    let act = if self.uses_silu_output_gate() {
                        g * sig
                    } else {
                        sig
                    };
                    *v *= act;
                }
            }
        }

        self.o_proj
            .forward_batch(&y_heads_batch, num_tokens, out_batch);
        if let Some(ref lora) = self.o_lora {
            for (y_tok, out_tok) in y_heads_batch
                .chunks_exact(p_dim)
                .zip(out_batch.chunks_exact_mut(self.hidden_size))
            {
                lora.apply(y_tok, out_tok);
            }
        }
    }

    fn step_batch_recurrence_capturing_snapshots(
        &self,
        (q_raw_batch, k_raw_batch, v_raw_batch): (&[f32], &[f32], &[f32]),
        (decay_batch, beta_batch): (&[f32], &[f32]),
        num_tokens: usize,
        (conv_q, conv_k, conv_v): (&mut KdaConvState, &mut KdaConvState, &mut KdaConvState),
        ssm: &mut KdaRecurrentState,
        (y_heads_batch, sink): (&mut [f32], &mut Vec<KdaSpeculativeStepSnapshot>),
    ) {
        let p_dim = self.proj_dim;
        let n_heads = self.num_heads;
        let mut q_conv = vec![0.0f32; p_dim];
        let mut k_conv = vec![0.0f32; p_dim];
        let mut v_conv = vec![0.0f32; p_dim];
        for tok_idx in 0..num_tokens {
            let p_range = tok_idx * p_dim..(tok_idx + 1) * p_dim;
            let h_range = tok_idx * n_heads..(tok_idx + 1) * n_heads;
            let (
                Some(q_raw),
                Some(k_raw),
                Some(v_raw),
                Some(decay_tok),
                Some(beta_tok),
                Some(y_tok),
            ) = (
                q_raw_batch.get(p_range.clone()),
                k_raw_batch.get(p_range.clone()),
                v_raw_batch.get(p_range.clone()),
                decay_batch.get(p_range.clone()),
                beta_batch.get(h_range),
                y_heads_batch.get_mut(p_range),
            )
            else {
                continue;
            };
            conv_q.step(q_raw, &self.q_conv_weight, &mut q_conv);
            conv_k.step(k_raw, &self.k_conv_weight, &mut k_conv);
            conv_v.step(v_raw, &self.v_conv_weight, &mut v_conv);
            self.normalize_qk(&mut q_conv, &mut k_conv);
            self.kda_recurrent_step((&q_conv, &k_conv, &v_conv), beta_tok, decay_tok, ssm, y_tok);
            sink.push(KdaSpeculativeStepSnapshot {
                step_idx: tok_idx,
                h: ssm.state.clone(),
                conv_q: conv_q.buffer.clone(),
                conv_k: conv_k.buffer.clone(),
                conv_v: conv_v.buffer.clone(),
            });
        }
    }

    fn step_batch_recurrence_prefill(
        &self,
        (q_raw_batch, k_raw_batch, v_raw_batch): (&[f32], &[f32], &[f32]),
        (decay_batch, beta_batch): (&[f32], &[f32]),
        num_tokens: usize,
        (conv_q, conv_k, conv_v): (&mut KdaConvState, &mut KdaConvState, &mut KdaConvState),
        ssm: &mut KdaRecurrentState,
        y_heads_batch: &mut [f32],
    ) {
        let p_dim = self.proj_dim;
        let n_heads = self.num_heads;
        let mut q_conv_batch = vec![0.0f32; num_tokens * p_dim];
        let mut k_conv_batch = vec![0.0f32; num_tokens * p_dim];
        let mut v_conv_batch = vec![0.0f32; num_tokens * p_dim];

        conv_q.prefill(
            q_raw_batch,
            &self.q_conv_weight,
            num_tokens,
            &mut q_conv_batch,
        );
        conv_k.prefill(
            k_raw_batch,
            &self.k_conv_weight,
            num_tokens,
            &mut k_conv_batch,
        );
        conv_v.prefill(
            v_raw_batch,
            &self.v_conv_weight,
            num_tokens,
            &mut v_conv_batch,
        );

        for (q_tok, k_tok) in q_conv_batch
            .chunks_exact_mut(p_dim)
            .zip(k_conv_batch.chunks_exact_mut(p_dim))
        {
            self.normalize_qk(q_tok, k_tok);
        }

        if num_tokens >= flm_ops::kernels::kda::KDA_CHUNKWISE_WY_MIN_TOKENS
            && self.num_heads == flm_ops::kernels::kda::KDA_NUM_HEADS
            && self.head_dim == flm_ops::kernels::kda::KDA_HEAD_DIM
        {
            let mut wy_inputs = flm_ops::kernels::kda::KdaChunkInputs {
                q: &q_conv_batch,
                k: &k_conv_batch,
                v: &v_conv_batch,
                decay: decay_batch,
                beta: beta_batch,
                state: &mut ssm.state,
                seq_len: num_tokens,
                out: y_heads_batch,
            };
            flm_ops::kernels::kda::kda_chunkwise_wy_cpu(
                &mut wy_inputs,
                flm_ops::kernels::kda::KDA_CHUNKWISE_WY_DEFAULT_CHUNK,
            );
        } else if n_heads >= 2 && self.head_dim > 0 {
            let head_dim = self.head_dim;
            let head_sq = head_dim * head_dim;
            let mut y_by_head = vec![0.0f32; num_tokens * p_dim];
            flm_common::parallel_scoped::scoped_chunks2_mut(
                &mut y_by_head,
                num_tokens * head_dim,
                &mut ssm.state,
                head_sq,
                |h, y_head_toks, state_head| {
                    if h >= n_heads {
                        return;
                    }
                    for (tok_idx, out_slice) in y_head_toks.chunks_exact_mut(head_dim).enumerate() {
                        let base = tok_idx * p_dim + h * head_dim;
                        let h_range = base..base + head_dim;
                        if let (Some(q_s), Some(k_s), Some(v_s), Some(d_s), Some(&b_val)) = (
                            q_conv_batch.get(h_range.clone()),
                            k_conv_batch.get(h_range.clone()),
                            v_conv_batch.get(h_range.clone()),
                            decay_batch.get(h_range),
                            beta_batch.get(tok_idx * n_heads + h),
                        ) {
                            step_kda_head_f32(
                                KdaHeadStepInputs {
                                    q: q_s,
                                    k: k_s,
                                    v: v_s,
                                    d: d_s,
                                    b_val,
                                    head_dim,
                                },
                                state_head,
                                out_slice,
                            );
                        }
                    }
                },
            );
            for (h, y_head_toks) in y_by_head.chunks_exact(num_tokens * head_dim).enumerate() {
                for (tok_idx, src) in y_head_toks.chunks_exact(head_dim).enumerate() {
                    let dst_base = tok_idx * p_dim + h * head_dim;
                    if let Some(dst) = y_heads_batch.get_mut(dst_base..dst_base + head_dim) {
                        dst.copy_from_slice(src);
                    }
                }
            }
        } else {
            for tok_idx in 0..num_tokens {
                let p_range = tok_idx * p_dim..(tok_idx + 1) * p_dim;
                let h_range = tok_idx * n_heads..(tok_idx + 1) * n_heads;
                let (
                    Some(q_conv),
                    Some(k_conv),
                    Some(v_conv),
                    Some(decay_tok),
                    Some(beta_tok),
                    Some(y_tok),
                ) = (
                    q_conv_batch.get(p_range.clone()),
                    k_conv_batch.get(p_range.clone()),
                    v_conv_batch.get(p_range.clone()),
                    decay_batch.get(p_range.clone()),
                    beta_batch.get(h_range),
                    y_heads_batch.get_mut(p_range),
                )
                else {
                    continue;
                };

                self.kda_recurrent_step((q_conv, k_conv, v_conv), beta_tok, decay_tok, ssm, y_tok);
            }
        }
    }

    /// Execute a single-token gated delta-rule recurrence step in full `f32` (`KdaStatePrecision::F32`).
    pub fn recurrent_step_f32(
        &self,
        qkv: (&[f32], &[f32], &[f32]),
        beta: &[f32],
        decay: &[f32],
        ssm: &mut KdaRecurrentState,
        y_heads: &mut [f32],
    ) {
        self.recurrent_step_into(qkv, beta, decay, ssm, y_heads);
    }

    /// Execute a single-token gated delta-rule recurrence step using `Bf16WithF32Accum` (`L103.G.1`).
    ///
    /// Unpacks `bf16` state elements into `f32` registers, performs the delta-rule decay/write/readout
    /// in `f32`, and packs updated state back to `bf16`.
    pub fn recurrent_step_bf16_with_f32_accum(
        &self,
        qkv: (&[f32], &[f32], &[f32]),
        beta: &[f32],
        decay: &[f32],
        ssm_bf16: &mut [u16],
        y_heads: &mut [f32],
    ) {
        let (q_conv, k_conv, v_conv) = qkv;
        let mut v_old = [0.0_f32; KDA_HEAD_DIM];
        let head_sq = self.head_dim * self.head_dim;

        for (((((q_slice, k_slice), v_slice), d_slice), out_slice), (&b_val, state_head)) in q_conv
            .chunks_exact(self.head_dim)
            .zip(k_conv.chunks_exact(self.head_dim))
            .zip(v_conv.chunks_exact(self.head_dim))
            .zip(decay.chunks_exact(self.head_dim))
            .zip(y_heads.chunks_exact_mut(self.head_dim))
            .zip(beta.iter().zip(ssm_bf16.chunks_exact_mut(head_sq)))
        {
            for (v_old_elem, s_row) in v_old.iter_mut().zip(state_head.chunks_exact(self.head_dim))
            {
                let sum: f32 = s_row
                    .iter()
                    .zip(d_slice)
                    .zip(k_slice)
                    .map(|((&s_bits, &d), &k)| flm_quant::bf16_bits_to_f32(s_bits) * d * k)
                    .sum();
                *v_old_elem = if sum.is_nan() { 0.0 } else { sum };
            }

            for ((out_acc_elem, (&v_val, &v_old_val)), s_row) in out_slice
                .iter_mut()
                .zip(v_slice.iter().zip(&v_old))
                .zip(state_head.chunks_exact_mut(self.head_dim))
            {
                let v_clean = if v_val.is_nan() { 0.0 } else { v_val };
                let v_new = v_clean - v_old_val;

                let mut out_acc = 0.0_f32;
                for (s_bits_elem, (&d_val, (&k_val, &q_val))) in s_row
                    .iter_mut()
                    .zip(d_slice.iter().zip(k_slice.iter().zip(q_slice)))
                {
                    let s_f32 = flm_quant::bf16_bits_to_f32(*s_bits_elem);
                    let s_clean = if s_f32.is_nan() { 0.0 } else { s_f32 };
                    let updated_s = s_clean * d_val + b_val * v_new * k_val;
                    let clean_s = if updated_s.is_nan() { 0.0 } else { updated_s };
                    *s_bits_elem = flm_quant::f32_to_bf16_bits(clean_s);
                    out_acc += clean_s * q_val;
                }
                *out_acc_elem = if out_acc.is_nan() { 0.0 } else { out_acc };
            }
        }
    }
}
