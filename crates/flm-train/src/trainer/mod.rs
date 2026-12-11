//! Complete CPU reference `QLoRA` trainer for multi-layer tiny models (`L74.C.1`, `docs/design/training_and_quant.md` §4.2).
//!
//! Uses existing forward CPU reference implementations from `flm-ops` (`rmsnorm_cpu`,
//! `rope_interleaved_cpu`, `swiglu_cpu`, `add_cpu`, `gemv_lora_a_cpu`, `gemv_lora_b_add_cpu`)
//! and `flm-quant` (`qmv_4bit_cpu`, `quantize_affine4_default`, `dequant_row`) without forking
//! any forward kernel.

mod gpu_lora;
pub(crate) mod gpu_resident;

use flm_common::LayerIdx;
use flm_ops::kernels::{
    elementwise::{add_cpu, silu_cpu},
    gemv_lora::{gemv_lora_a_cpu, gemv_lora_b_add_cpu},
    norm::rmsnorm_cpu,
    rope::{
        ROPE_THETA, ROTARY_DIM, RopeLayout, compute_inv_freq_standard, rope_cpu_with_freqs,
        rope_interleaved_cpu,
    },
};
use flm_quant::{
    Estimator, GROUP_SIZE, QuantizedAffine4, QuantizedMatrix, QuantizedShape, dequant_affine_row,
    qmv_generic, quantize_affine4,
};
pub use gpu_lora::*;

pub use crate::backward::{
    ALL_LORA_PROJECTION_TARGETS, BackwardBackend, FrozenMoeExpert4Bit, GqaQueryMode, KdaDecayMode,
    KdaLayerParams, LoraAttentionVariant, LoraFfnVariant, LoraLayerArch, LoraOptimizerMoments,
    LoraProjectionTarget, LoraRotaryMode, MoeLayerParams, MultiTargetLayerWeights,
    MultiTargetLoraConfig, NUM_LORA_PROJECTION_TARGETS, NormGateActivation,
};
use crate::{
    ops::{LoraRef, Op},
    tape::Tape,
};

/// Default `RMSNorm` epsilon for tiny model training.
pub const DEFAULT_TINY_RMS_EPS: f32 = 1e-5;
pub(super) const ERR_SEQ_LEN_MISMATCH: &str =
    "tokens and targets must be non-empty and of equal length";
pub(super) const TINY_SEED_LAYER_STRIDE: u64 = 1000;
pub(super) const TINY_ROPE_THETA: f32 = 6_000_000.0;
pub(super) const MIN_CE_TARGET_PROB: f32 = 1.0e-12;
pub(super) const TINY_NORM_INIT_SCALE: f32 = 0.05;
pub(super) const TINY_PROJ_INIT_SCALE: f32 = 0.15;
pub(super) const TINY_EMBED_INIT_SCALE: f32 = 0.25;
pub(super) const TINY_HEAD_INIT_SCALE: f32 = 0.20;
pub(super) const MIN_AFFINE4_GROUP_SIZE: usize = 8;
pub(super) const PACKED_U4_PER_U32: usize = 8;
pub(super) const SPLITMIX64_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
pub(super) const SPLITMIX64_MIX1: u64 = 0xBF58_476D_1CE4_E5B9;
pub(super) const SPLITMIX64_MIX2: u64 = 0x94D0_49BB_1331_11EB;
pub(super) const U16_HALF_RANGE_F32: f32 = 32_768.0;
pub(super) const U16_SPAN_F32: f32 = 65_536.0;
pub(super) const FINAL_NORM_SEED_OFFSET: u64 = 99;
pub(super) const LM_HEAD_SEED_OFFSET: u64 = 101;

/// Configuration for the CPU reference [`TinyCpuTrainer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TinyTrainConfig {
    /// Number of transformer decoder layers (e.g. `2`).
    pub num_layers: usize,
    /// Hidden state dimension (must be a multiple of [`GROUP_SIZE`] `= 64` and `>= ROTARY_DIM`).
    pub hidden_size: usize,
    /// `SwiGLU` intermediate dimension (must be a multiple of [`GROUP_SIZE`] `= 64`).
    pub intermediate_size: usize,
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Quantization group size (`64`).
    pub group_size: usize,
    /// `LoRA` rank ($r$).
    pub lora_rank: usize,
    /// `LoRA` scaling factor ($\alpha / r$).
    pub lora_scale: f32,
    /// `RMSNorm` stability epsilon.
    pub rms_norm_eps: f32,
}

impl TinyTrainConfig {
    /// Construct a [`TinyTrainConfig`] from explicit model dimensions.
    #[must_use]
    pub const fn new(
        num_layers: usize,
        hidden_size: usize,
        intermediate_size: usize,
        vocab_size: usize,
        lora_rank: usize,
        lora_scale: f32,
    ) -> Self {
        Self {
            num_layers,
            hidden_size,
            intermediate_size,
            vocab_size,
            group_size: GROUP_SIZE,
            lora_rank,
            lora_scale,
            rms_norm_eps: DEFAULT_TINY_RMS_EPS,
        }
    }
}

/// Frozen 4-bit affine projection storing packed 4-bit weights and `f32`/`bf16` group scales/biases.
#[derive(Debug, Clone)]
pub struct FrozenLinear4Bit {
    /// Output dimension ($M$).
    pub out_features: usize,
    /// Input dimension ($K$).
    pub in_features: usize,
    /// Quantized 4-bit affine buffer (`flm_quant::QuantizedAffine4`).
    pub quantized: QuantizedAffine4,
}

impl FrozenLinear4Bit {
    /// Quantize a dense `f32` weight matrix `[out_features, in_features]` into a frozen 4-bit projection.
    #[must_use]
    pub fn from_f32_weights(weights: &[f32], out_features: usize, in_features: usize) -> Self {
        let group_size = GROUP_SIZE.min(in_features).max(MIN_AFFINE4_GROUP_SIZE);
        let quantized = match quantize_affine4(
            weights,
            out_features,
            in_features,
            group_size,
            Estimator::RoundToNearest,
        ) {
            Ok(q) => q,
            Err(err) => {
                tracing::warn!(error = %err, "quantize_affine4 zero init in FrozenLinear4Bit");
                let words = out_features * in_features.div_ceil(PACKED_U4_PER_U32);
                let groups = out_features * in_features.div_ceil(group_size);
                QuantizedAffine4 {
                    w_q: vec![0_u32; words],
                    scales_f16: vec![0_u16; groups],
                    biases_f16: vec![0_u16; groups],
                    scales_bf16: vec![0_u16; groups],
                    biases_bf16: vec![0_u16; groups],
                    scales: vec![0.0_f32; groups],
                    biases: vec![0.0_f32; groups],
                    scale_dtype: flm_common::DType::F16,
                    out_features,
                    in_features,
                    group_size,
                    estimator: Estimator::RoundToNearest,
                }
            }
        };
        Self {
            out_features,
            in_features,
            quantized,
        }
    }

    /// Execute the forward 4-bit matrix-vector product for a single token using `flm_quant::qmv_generic`.
    pub fn forward_token(&self, x: &[f32], out: &mut [f32]) {
        let group_size = self.quantized.group_size.max(MIN_AFFINE4_GROUP_SIZE);
        let mat = QuantizedMatrix {
            w_q: &self.quantized.w_q,
            scales: &self.quantized.scales,
            biases: &self.quantized.biases,
            shape: QuantizedShape {
                out_features: self.out_features,
                in_features: self.in_features,
                group_size,
            },
        };
        if let Err(err) =
            flm_quant::q8_act::with_exact_f32_activations(|| qmv_generic(x, &mat, None, out))
        {
            tracing::warn!(error = %err, "qmv_generic failed in FrozenLinear4Bit::forward_token");
        }
    }

    /// Dequantize the frozen 4-bit matrix into a dense row-major `f32` buffer `[out_features, in_features]`.
    #[must_use]
    pub fn dequantize_f32(&self) -> Vec<f32> {
        let gs = self.quantized.group_size.max(MIN_AFFINE4_GROUP_SIZE);
        let (wpr, gpr) = (
            self.in_features.div_ceil(PACKED_U4_PER_U32),
            self.in_features.div_ceil(gs),
        );
        let mut out = vec![0.0_f32; self.out_features * self.in_features];
        for (row, dst_row) in out.chunks_exact_mut(self.in_features).enumerate() {
            let (ws, ss) = (row * wpr, row * gpr);
            let (Some(wr), Some(sr), Some(br)) = (
                self.quantized.w_q.get(ws..ws + wpr),
                self.quantized.scales.get(ss..ss + gpr),
                self.quantized.biases.get(ss..ss + gpr),
            ) else {
                continue;
            };
            dequant_affine_row(wr, sr, br, self.in_features, gs, dst_row);
        }
        out
    }

    /// Propagate upstream gradient `dy` (`[out_features]`) through the transposed frozen 4-bit matrix: `dx += W_deq^T dy`.
    pub fn backward_input_accumulate(&self, dy: &[f32], dx: &mut [f32]) {
        let gs = self.quantized.group_size.max(MIN_AFFINE4_GROUP_SIZE);
        let (wpr, gpr) = (
            self.in_features.div_euclid(PACKED_U4_PER_U32),
            self.in_features.div_euclid(gs),
        );
        let mut deq = vec![0.0_f32; self.in_features];
        for (row, &dy_v) in dy.iter().enumerate().filter(|&(_, &v)| v != 0.0) {
            let (ws, ss) = (row * wpr, row * gpr);
            let (Some(wr), Some(sr), Some(br)) = (
                self.quantized.w_q.get(ws..ws + wpr),
                self.quantized.scales.get(ss..ss + gpr),
                self.quantized.biases.get(ss..ss + gpr),
            ) else {
                continue;
            };
            dequant_affine_row(wr, sr, br, self.in_features, gs, &mut deq);
            for (dx_v, &w_v) in dx.iter_mut().zip(&deq) {
                *dx_v += dy_v * w_v;
            }
        }
    }
}

/// Trainable `f32` master parameters for a single `LoRA` adapter (`y += scale * B (A x)`).
#[derive(Debug, Clone)]
pub struct TrainableLoraAdapter {
    /// Strongly-typed tape reference for this adapter.
    pub lora_ref: LoraRef,
    /// Input feature dimension ($K$).
    pub in_features: usize,
    /// Output feature dimension ($M$).
    pub out_features: usize,
    /// Down-projection matrix $A$ (`[rank, in_features]`).
    pub lora_a: Vec<f32>,
    /// Up-projection matrix $B$ (`[out_features, rank]`).
    pub lora_b: Vec<f32>,
}

impl TrainableLoraAdapter {
    /// Apply the forward `LoRA` delta to `out_y` using existing `flm_ops::kernels::gemv_lora` CPU reference kernels.
    pub fn forward_add_token(&self, x: &[f32], out_y: &mut [f32]) {
        let mut h = vec![0.0_f32; self.lora_ref.rank];
        gemv_lora_a_cpu(
            x,
            &self.lora_a,
            self.lora_ref.rank,
            self.in_features,
            &mut h,
        );
        gemv_lora_b_add_cpu(
            &h,
            &self.lora_b,
            self.lora_ref.rank,
            self.out_features,
            self.lora_ref.scale,
            out_y,
        );
    }

    /// Accumulate parameter gradients `(dA, dB)` and input gradient `dx` for a single token (`docs/design/training_and_quant.md` §4.3).
    pub fn backward_accumulate_token(
        &self,
        x: &[f32],
        dy: &[f32],
        grad: &mut LoraAdapterGradients,
        dx: &mut [f32],
    ) {
        let rank = self.lora_ref.rank;
        if rank == 0 || self.in_features == 0 {
            return;
        }
        let scale = self.lora_ref.scale;
        let mut u = vec![0.0_f32; rank];
        gemv_lora_a_cpu(x, &self.lora_a, rank, self.in_features, &mut u);

        // dB[o, r] += scale * dy[o] * u[r]; du[r] += scale * B[o, r] * dy[o]
        let mut du = vec![0.0_f32; rank];
        let b_rows = self
            .lora_b
            .chunks_exact(rank)
            .zip(grad.d_lora_b.chunks_exact_mut(rank));
        for (&dy_o, (b_row, db_row)) in dy.iter().zip(b_rows) {
            for (((db_r, du_r), &b_r), &u_r) in db_row.iter_mut().zip(&mut du).zip(b_row).zip(&u) {
                *db_r += scale * dy_o * u_r;
                *du_r += scale * b_r * dy_o;
            }
        }
        // dA[r, i] += du[r] * x[i]; dx[i] += A[r, i] * du[r]
        let a_rows = self
            .lora_a
            .chunks_exact(self.in_features)
            .zip(grad.d_lora_a.chunks_exact_mut(self.in_features));
        for (&du_r, (a_row, da_row)) in du.iter().zip(a_rows) {
            for (((da_i, dx_i), &a_i), &x_i) in da_row.iter_mut().zip(&mut *dx).zip(a_row).zip(x) {
                *da_i += du_r * x_i;
                *dx_i += a_i * du_r;
            }
        }
    }
}

/// Accumulated parameter gradients `(dA, dB)` for a [`TrainableLoraAdapter`].
#[derive(Debug, Clone)]
pub struct LoraAdapterGradients {
    /// Adapter reference metadata.
    pub lora_ref: LoraRef,
    /// Gradient with respect to `lora_a` (`[rank, in_features]`).
    pub d_lora_a: Vec<f32>,
    /// Gradient with respect to `lora_b` (`[out_features, rank]`).
    pub d_lora_b: Vec<f32>,
}

impl LoraAdapterGradients {
    /// Allocate zeroed gradient buffers matching `adapter`.
    #[must_use]
    pub fn zeros_like(adapter: &TrainableLoraAdapter) -> Self {
        Self {
            lora_ref: adapter.lora_ref,
            d_lora_a: vec![0.0_f32; adapter.lora_a.len()],
            d_lora_b: vec![0.0_f32; adapter.lora_b.len()],
        }
    }

    /// Squared `L2` norm of both `d_lora_a` and `d_lora_b`.
    #[must_use]
    pub fn norm_sq(&self) -> f32 {
        let sa: f32 = self.d_lora_a.iter().map(|&v| v * v).sum();
        let sb: f32 = self.d_lora_b.iter().map(|&v| v * v).sum();
        sa + sb
    }
}

/// Per-layer frozen 4-bit weights and `RMSNorm` scales for [`TinyCpuTrainer`].
#[derive(Debug, Clone)]
pub struct TinyLayerWeights {
    /// Zero-based layer index.
    pub layer_idx: LayerIdx,
    /// Pre-attention `RMSNorm` weight (`[hidden_size]`).
    pub input_layernorm: Vec<f32>,
    /// Attention projection (`[hidden_size, hidden_size]`) + trainable `LoRA` adapter index.
    pub attn_proj: FrozenLinear4Bit,
    /// Global adapter index for `attn_proj`.
    pub attn_lora_idx: usize,
    /// Post-attention `RMSNorm` weight (`[hidden_size]`).
    pub post_attention_layernorm: Vec<f32>,
    /// `SwiGLU` gate projection (`[intermediate_size, hidden_size]`).
    pub gate_proj: FrozenLinear4Bit,
    /// `SwiGLU` up projection (`[intermediate_size, hidden_size]`).
    pub up_proj: FrozenLinear4Bit,
    /// `SwiGLU` down projection (`[hidden_size, intermediate_size]`) + trainable `LoRA` adapter index.
    pub down_proj: FrozenLinear4Bit,
    /// Global adapter index for `down_proj`.
    pub down_lora_idx: usize,
}

/// Complete deterministic CPU reference `QLoRA` trainer for multi-layer tiny models (`L74.C.1`).
#[derive(Debug, Clone)]
pub struct TinyCpuTrainer {
    /// Model & adapter configuration.
    pub config: TinyTrainConfig,
    /// Token embedding lookup table (`[vocab_size, hidden_size]`).
    pub embeddings: Vec<f32>,
    /// Per-layer frozen 4-bit weights.
    pub layers: Vec<TinyLayerWeights>,
    /// Final `RMSNorm` scale weight (`[hidden_size]`).
    pub final_norm: Vec<f32>,
    /// Frozen 4-bit `lm_head` projection (`[vocab_size, hidden_size]`).
    pub lm_head: FrozenLinear4Bit,
    /// Trainable `LoRA` adapters across all decoder layers.
    pub adapters: Vec<TrainableLoraAdapter>,
}

pub(crate) fn deterministic_val(seed: u64, idx: usize, scale: f32) -> f32 {
    let mut x = seed.wrapping_add((idx as u64).wrapping_mul(SPLITMIX64_GAMMA));
    x = (x ^ (x >> 30)).wrapping_mul(SPLITMIX64_MIX1);
    x = (x ^ (x >> 27)).wrapping_mul(SPLITMIX64_MIX2);
    x ^= x >> 31;
    let [lo, hi, ..] = x.to_le_bytes();
    let unit = (f32::from(u16::from_le_bytes([lo, hi])) / U16_HALF_RANGE_F32) - 1.0;
    unit * scale
}

pub(crate) fn usize_to_f32_bounded(n: usize) -> f32 {
    let [b0, b1, b2, b3] = crate::usize_clamped_u32_le_bytes(n);
    f32::from(u16::from_le_bytes([b2, b3])) * U16_SPAN_F32 + f32::from(u16::from_le_bytes([b0, b1]))
}

pub(crate) fn rmsnorm_backward_token(
    x: &[f32],
    weight: &[f32],
    dy: &[f32],
    eps: f32,
    dx: &mut [f32],
) {
    let d = usize_to_f32_bounded(x.len()).max(1.0);
    let ms: f32 = x.iter().map(|&v| v * v).sum::<f32>() / d;
    let inv_rms = 1.0 / (ms + eps).sqrt();
    let dot_ux: f32 = dy
        .iter()
        .zip(weight)
        .zip(x)
        .map(|((&g, &w), &xi)| (g * w) * xi)
        .sum::<f32>()
        / d;
    let inv_rms_cubed = inv_rms * inv_rms * inv_rms;
    for (((dx_i, &dy_i), &w_i), &x_i) in dx.iter_mut().zip(dy).zip(weight).zip(x) {
        let u_i = dy_i * w_i;
        *dx_i = inv_rms * u_i - inv_rms_cubed * dot_ux * x_i;
    }
}

pub(crate) fn apply_rope_interleaved_token(vec: &mut [f32], pos: usize) {
    let rot_dim = ROTARY_DIM.min(vec.len()) & !1;
    let Some(slice) = (rot_dim > 0).then(|| vec.get_mut(..rot_dim)).flatten() else {
        return;
    };
    if rot_dim == ROTARY_DIM {
        rope_interleaved_cpu(slice, 1, 1, rot_dim, pos);
    } else {
        let f = compute_inv_freq_standard(rot_dim, ROPE_THETA);
        rope_cpu_with_freqs(slice, 1, 1, rot_dim, pos, RopeLayout::Interleaved, Some(&f));
    }
}

pub(crate) fn rope_interleaved_backward_token(dy: &mut [f32], pos: usize) {
    let rot_dim = ROTARY_DIM.min(dy.len()) & !1;
    let half_rot = rot_dim.div_euclid(2);
    let rot_dim_f32 = usize_to_f32_bounded(rot_dim).max(1.0);
    let pos_f32 = usize_to_f32_bounded(pos);
    for (pair, [dy0, dy1]) in dy
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .take(half_rot)
        .enumerate()
    {
        let freq_exp = usize_to_f32_bounded(2 * pair) / rot_dim_f32;
        let inv_freq = 1.0 / TINY_ROPE_THETA.powf(freq_exp);
        let angle = pos_f32 * inv_freq;
        let (sin_a, cos_a) = angle.sin_cos();
        let (old0, old1) = (*dy0, *dy1);
        *dy0 = old0 * cos_a + old1 * sin_a;
        *dy1 = -old0 * sin_a + old1 * cos_a;
    }
}

pub(crate) fn swiglu_backward_token(
    gate: &[f32],
    up: &[f32],
    d_swiglu: &[f32],
    d_gate: &mut [f32],
    d_up: &mut [f32],
) {
    for ((((dg_i, du_i), &g), &u), &dg_out) in d_gate
        .iter_mut()
        .zip(d_up.iter_mut())
        .zip(gate)
        .zip(up)
        .zip(d_swiglu)
    {
        let sig = 1.0 / (1.0 + (-g).exp());
        let silu_g = g * sig;
        let silu_prime = sig * (1.0 + g * (1.0 - sig));
        *du_i = dg_out * silu_g;
        *dg_i = dg_out * u * silu_prime;
    }
}

impl TinyCpuTrainer {
    /// Deterministically initialize a multi-layer [`TinyCpuTrainer`] from `config` and `seed`.
    #[must_use]
    pub fn new_seeded(config: TinyTrainConfig, seed: u64) -> Self {
        let (h, inter, v, r) = (
            config.hidden_size,
            config.intermediate_size,
            config.vocab_size,
            config.lora_rank,
        );
        let svec = |s: u64, n: usize, sc: f32| -> Vec<f32> {
            (0..n).map(|i| deterministic_val(s, i, sc)).collect()
        };
        let nvec = |s: u64| -> Vec<f32> {
            let f = |i| 1.0 + deterministic_val(s, i, TINY_NORM_INIT_SCALE);
            (0..h).map(f).collect()
        };
        let mk_p = |s: u64, out_f: usize, in_f: usize, sc: f32| {
            FrozenLinear4Bit::from_f32_weights(&svec(s, out_f * in_f, sc), out_f, in_f)
        };
        let embeddings = svec(seed.wrapping_add(1), v * h, TINY_EMBED_INIT_SCALE);
        let mut layers = Vec::with_capacity(config.num_layers);
        let mut adapters = Vec::with_capacity(config.num_layers * 2);

        for l in 0..config.num_layers {
            let layer_idx = LayerIdx::new(l);
            let l_seed = seed.wrapping_add(((l + 1) as u64) * TINY_SEED_LAYER_STRIDE);
            let mut push_ad = |in_f: usize, off: u64| {
                let idx = adapters.len();
                adapters.push(TrainableLoraAdapter {
                    lora_ref: LoraRef::new(layer_idx, idx, r, config.lora_scale),
                    in_features: in_f,
                    out_features: h,
                    lora_a: svec(l_seed + off, r * in_f, TINY_PROJ_INIT_SCALE),
                    lora_b: svec(l_seed + off + 1, h * r, TINY_EMBED_INIT_SCALE),
                });
                idx
            };
            let attn_lora_idx = push_ad(h, 7);
            let down_lora_idx = push_ad(inter, 9);
            layers.push(TinyLayerWeights {
                layer_idx,
                input_layernorm: nvec(l_seed + 1),
                attn_proj: mk_p(l_seed + 3, h, h, TINY_PROJ_INIT_SCALE),
                attn_lora_idx,
                post_attention_layernorm: nvec(l_seed + 2),
                gate_proj: mk_p(l_seed + 4, inter, h, TINY_PROJ_INIT_SCALE),
                up_proj: mk_p(l_seed + 5, inter, h, TINY_PROJ_INIT_SCALE),
                down_proj: mk_p(l_seed + 6, h, inter, TINY_PROJ_INIT_SCALE),
                down_lora_idx,
            });
        }
        Self {
            config,
            embeddings,
            layers,
            final_norm: nvec(seed.wrapping_add(FINAL_NORM_SEED_OFFSET)),
            lm_head: mk_p(
                seed.wrapping_add(LM_HEAD_SEED_OFFSET),
                v,
                h,
                TINY_HEAD_INIT_SCALE,
            ),
            adapters,
        }
    }

    pub(super) fn forward_token_acts(
        &self,
        layer: &TinyLayerWeights,
        pos: usize,
        x_tok: &[f32],
    ) -> ([Vec<f32>; 2], [Vec<f32>; 3]) {
        let c = &self.config;
        let (h, inter, eps) = (c.hidden_size.max(1), c.intermediate_size, c.rms_norm_eps);
        let [mut xn1, mut av, mut hm, mut xn2] = [
            vec![0.0_f32; h],
            vec![0.0_f32; h],
            vec![0.0_f32; h],
            vec![0.0_f32; h],
        ];
        let [mut gate, mut up, mut sw] = [
            vec![0.0_f32; inter],
            vec![0.0_f32; inter],
            vec![0.0_f32; inter],
        ];
        rmsnorm_cpu(x_tok, &layer.input_layernorm, eps, &mut xn1);
        layer.attn_proj.forward_token_ieee_f32(&xn1, &mut av);
        if let Some(ad) = self.adapters.get(layer.attn_lora_idx) {
            ad.forward_add_token(&xn1, &mut av);
        }
        apply_rope_interleaved_token(&mut av, pos);
        add_cpu(x_tok, &av, &mut hm);
        rmsnorm_cpu(&hm, &layer.post_attention_layernorm, eps, &mut xn2);
        layer.gate_proj.forward_token_ieee_f32(&xn2, &mut gate);
        layer.up_proj.forward_token_ieee_f32(&xn2, &mut up);
        for ((&g, &u), o) in gate.iter().zip(&up).zip(&mut sw) {
            *o = silu_cpu(g) * u;
        }
        ([xn1, hm], [gate, up, sw])
    }

    /// Execute a single layer's forward pass on `x_in` (`[seq_len * hidden_size]`), writing `x_out`.
    pub(super) fn run_layer_forward(&self, layer_idx: usize, x_in: &[f32], x_out: &mut [f32]) {
        let h = self.config.hidden_size.max(1);
        let Some(layer) = self.layers.get(layer_idx) else {
            return;
        };
        let Some(down_adapter) = self.adapters.get(layer.down_lora_idx) else {
            return;
        };
        let mut mlp_out = vec![0.0_f32; h];
        for (t, (x_tok, out_tok)) in x_in
            .chunks_exact(h)
            .zip(x_out.chunks_exact_mut(h))
            .enumerate()
        {
            let ([_, h_mid], [_, _, swiglu]) = self.forward_token_acts(layer, t, x_tok);
            layer
                .down_proj
                .forward_token_ieee_f32(&swiglu, &mut mlp_out);
            down_adapter.forward_add_token(&swiglu, &mut mlp_out);
            add_cpu(&h_mid, &mlp_out, out_tok);
        }
    }

    pub(super) fn record_decoder_layer_tape_ops(&self, tape: &mut Tape, layer: &TinyLayerWeights) {
        let (h, inter, eps, layer_idx) = (
            self.config.hidden_size,
            self.config.intermediate_size,
            self.config.rms_norm_eps,
            layer.layer_idx,
        );
        let attn_lora = self.adapters.get(layer.attn_lora_idx).map(|a| a.lora_ref);
        let down_lora = self.adapters.get(layer.down_lora_idx).map(|a| a.lora_ref);
        let gqa_op = Op::AttentionGqa {
            layer_idx,
            num_q_heads: 1,
            num_kv_heads: 1,
            head_dim: h,
        };
        let rope_op = Op::Rope {
            rotary_dim: ROTARY_DIM.min(h) & !1,
            theta: TINY_ROPE_THETA,
        };
        let (rn, ra) = (
            Op::RmsNorm { layer_idx, eps },
            Op::ResidualAdd { layer_idx },
        );
        let (lin0, sw) = (
            Op::Linear4Bit { lora: None },
            Op::SwiGlu {
                intermediate_size: inter,
            },
        );
        let a0 = [rn, Op::Linear4Bit { lora: attn_lora }, rope_op, gqa_op, ra];
        let a1 = [rn, lin0, lin0, sw, Op::Linear4Bit { lora: down_lora }, ra];
        for op in a0.into_iter().chain(a1) {
            tape.record_op(op, Vec::new());
        }
    }

    /// Compute the forward cross-entropy loss on `tokens` and `targets` while recording [`Op`]s and layer-boundary checkpoints onto `tape`.
    ///
    /// # Errors
    /// Returns an error if `tokens.is_empty`, `tokens.len != targets.len`, or `tape.saved` capacity does not match `tokens.len * hidden_size`.
    pub fn forward_with_tape(
        &self,
        tape: &mut Tape,
        tokens: &[u32],
        targets: &[u32],
    ) -> Result<f32, &'static str> {
        if tokens.is_empty() || tokens.len() != targets.len() {
            return Err(ERR_SEQ_LEN_MISMATCH);
        }
        tape.reset_step();
        let (seq_len, h, v, eps) = (
            tokens.len(),
            self.config.hidden_size.max(1),
            self.config.vocab_size.max(1),
            self.config.rms_norm_eps,
        );
        let mut current_h = vec![0.0_f32; seq_len * h];
        for (dst_tok, &tok_id) in current_h.chunks_exact_mut(h).zip(tokens) {
            let id = tok_id as usize;
            if id >= v {
                return Err("input token_id out of vocabulary bounds");
            }
            if let Some(src_emb) = self.embeddings.get(id * h..(id + 1) * h) {
                dst_tok.copy_from_slice(src_emb);
            }
        }
        let emb_op = Op::Embedding {
            vocab_size: v,
            hidden_size: h,
        };
        tape.record_op(emb_op, Vec::new());

        let mut next_h = vec![0.0_f32; seq_len * h];
        for (l, layer) in self.layers.iter().enumerate() {
            tape.begin_layer_segment(layer.layer_idx, &current_h)?;
            self.record_decoder_layer_tape_ops(tape, layer);
            self.run_layer_forward(l, &current_h, &mut next_h);
            current_h.copy_from_slice(&next_h);
            tape.end_layer_segment();
        }

        let final_in_id = tape.saved_mut().save_auxiliary(current_h.clone());
        let (total_loss, d_final_normed) = self.compute_head_loss_and_grad(&current_h, targets)?;
        let inv_seq = 1.0_f32 / usize_to_f32_bounded(seq_len).max(1.0);
        let d_final_normed_id = tape.saved_mut().save_auxiliary(d_final_normed);
        let fn_op = Op::RmsNorm {
            layer_idx: LayerIdx::new(self.config.num_layers),
            eps,
        };
        tape.record_op(fn_op, vec![final_in_id]);
        let ce_op = Op::ChunkedCrossEntropy {
            vocab_size: v,
            ignore_index: None,
        };
        tape.record_op(ce_op, vec![d_final_normed_id]);
        Ok(total_loss * inv_seq)
    }

    pub(super) fn compute_head_loss_and_grad(
        &self,
        current_h: &[f32],
        targets: &[u32],
    ) -> Result<(f32, Vec<f32>), &'static str> {
        let (seq_len, h, v, eps) = (
            targets.len(),
            self.config.hidden_size.max(1),
            self.config.vocab_size.max(1),
            self.config.rms_norm_eps,
        );
        let inv_seq = 1.0_f32 / usize_to_f32_bounded(seq_len).max(1.0);
        let (mut norm_tok, mut d_final_normed) = (vec![0.0_f32; h], vec![0.0_f32; seq_len * h]);
        let (mut logits, mut d_logits, mut total_loss) =
            (vec![0.0_f32; v], vec![0.0_f32; v], 0.0_f32);
        let tok_rows = current_h
            .chunks_exact(h)
            .zip(d_final_normed.chunks_exact_mut(h));
        for ((x_tok, d_norm_tok), &tgt_id) in tok_rows.zip(targets) {
            let target = tgt_id as usize;
            if target >= v {
                return Err("target token_id out of vocabulary bounds");
            }
            rmsnorm_cpu(x_tok, &self.final_norm, eps, &mut norm_tok);
            self.lm_head.forward_token_ieee_f32(&norm_tok, &mut logits);
            let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum_exp = 0.0_f32;
            for (dl, &lg) in d_logits.iter_mut().zip(&logits) {
                *dl = (lg - max_logit).exp();
                sum_exp += *dl;
            }
            let target_exp = match d_logits.get(target) {
                Some(&val) => val,
                None => 0.0,
            };
            let prob_target = (target_exp / sum_exp).max(MIN_CE_TARGET_PROB);
            total_loss += -prob_target.ln();
            for (idx, dl) in d_logits.iter_mut().enumerate() {
                *dl = (*dl / sum_exp - if idx == target { 1.0 } else { 0.0 }) * inv_seq;
            }
            self.lm_head
                .backward_input_accumulate(&d_logits, d_norm_tok);
        }
        Ok((total_loss, d_final_normed))
    }
}

mod masked_backward;
