//! Architectural layer variants and per-layer auxiliary parameter containers (`L179.D`).

use core::mem::size_of;

use flm_ops::kernels::{
    backward::RouterTopkMode,
    conv::{SHORT_CONV_KERNEL_SIZE, SHORT_CONV_STATE_LEN},
};
use flm_quant::GROUP_SIZE;
use serde::{Deserialize, Serialize};

use super::{LoraProjectionTarget, MultiTargetLoraConfig};
use crate::trainer::{FrozenLinear4Bit, deterministic_val};

const F32_BYTES: usize = size_of::<f32>();
const MIN_ROTARY_DIM: usize = 2;
const MAX_KDA_HEAD_DIM: usize = 128;
const Q_GATE_EXPANSION_FACTOR: usize = 2;
const SEED_KDA_OFFSET: u64 = 300;
const SEED_MOE_OFFSET: u64 = 700;
const SEED_EXPERT_STRIDE: u64 = 17;
const KDA_CONV_WEIGHT_SCALE: f32 = 0.14;
const KDA_CONV_BIAS_SCALE: f32 = 0.04;
const KDA_CONV_STATE_SCALE: f32 = 0.06;
const KDA_FB_SCALE: f32 = 0.12;
const KDA_ALOG_SCALE: f32 = 0.15;
const KDA_DT_BIAS_SCALE: f32 = 0.08;
const KDA_INIT_STATE_SCALE: f32 = 0.05;
const KDA_PROJ_SCALE: f32 = 0.10;
const KDA_NORM_SCALE: f32 = 0.05;
const MOE_ROUTER_PROJ_SCALE: f32 = 0.14;
const MOE_EXPERT_PROJ_SCALE: f32 = 0.09;

/// Query projection mode for Grouped-Query Attention (`GQA`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GqaQueryMode {
    /// Standard `q_proj` (`[hidden_size -> hidden_size]`).
    Standard,
    /// Fused `q_proj_and_gate` (`[hidden_size -> 2 * hidden_size]`) with post-attention sigmoid gate (`gqa_q_gate_backward`).
    SigmoidQGate,
}

/// Rotary position embedding variant for attention layers (`rope_backward` vs `mrope_backward`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LoraRotaryMode {
    /// Standard 1D Rotary Position Embedding (`rope_backward_gpu` / `rope_backward_cpu`).
    Standard1D,
    /// Multimodal 3D Rotary Position Embedding (`mrope_backward_gpu` / `mrope_backward_cpu`).
    Multimodal3D {
        /// Pair counts `[temporal_pairs, height_pairs, width_pairs]` partitioning `rotary_dim / 2`.
        section: [u32; 3],
        /// Spatial raster width (`> 0`) decomposing linear token position into `(pos, pos / width, pos % width)`.
        spatial_grid_width: u32,
    },
}

/// Log-decay parameterization for `fused_kda_gate_backward`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum KdaDecayMode {
    /// Softplus decay `-exp(a_log) * softplus(f_raw + dt_bias)` (`Qwen3.5` / `KDA`).
    Softplus,
    /// Bounded sigmoid decay `lower_bound * sigmoid(exp(a_log) * (f_raw + dt_bias))`.
    BoundedSigmoid {
        /// Negative log-decay floor (e.g. `-8.0`).
        lower_bound: f32,
    },
}

impl KdaDecayMode {
    pub(crate) const fn flags_and_bound(self) -> (bool, f32) {
        match self {
            Self::Softplus => (true, 0.0),
            Self::BoundedSigmoid { lower_bound } => (false, lower_bound),
        }
    }
}

/// Gate activation function for `rmsnorm_gated_backward`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NormGateActivation {
    /// Sigmoid gate `y = rmsnorm(x) * w * sigmoid(z)`.
    Sigmoid,
    /// `SiLU` gate `y = rmsnorm(x) * w * silu(z)`.
    Silu,
}

impl NormGateActivation {
    pub(crate) const fn uses_silu(self) -> bool {
        matches!(self, Self::Silu)
    }
}

/// Sequence-mixing / attention block architecture for a [`super::MultiTargetLayerWeights`] layer.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum LoraAttentionVariant {
    /// Grouped-Query Attention (`attention_gqa_backward`, optional `gqa_q_gate_backward`).
    Gqa {
        /// Standard `q_proj` or sigmoid-gated `q_proj_and_gate`.
        query_mode: GqaQueryMode,
    },
    /// Multi-Head Latent Attention in compressed latent space (`attention_mla_backward`).
    Mla {
        /// Compressed KV latent rank (`R_c`).
        kv_lora_rank: usize,
        /// Decoupled rotary key/query width (`R_pe`, even `>= 2`).
        rope_dim: usize,
        /// Uncompressed reference head width reported in [`flm_ops::kernels::backward::MlaBackwardMemoryReport`].
        uncompressed_head_dim: usize,
    },
    /// Gated `DeltaNet` (`KDA`) recurrent block (`short_conv1d` + `l2norm` + `fused_kda_gate` + `kda_chunk` + `rmsnorm_gated`).
    Kda {
        /// Low-rank decay gate bottleneck width (`R`).
        gate_rank: usize,
        /// Softplus or bounded-sigmoid log-decay mode.
        decay_mode: KdaDecayMode,
        /// Output gated `RMSNorm` activation (`SiLU` or `Sigmoid`).
        norm_gate: NormGateActivation,
    },
}

/// Feed-forward / `MoE` block architecture for a [`super::MultiTargetLayerWeights`] layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LoraFfnVariant {
    /// Fused `SwiGLU` dense MLP (`swiglu_backward`).
    SwiGlu,
    /// Tanh-approximation `GeGLU` MLP (`gelu(gate) * up`, `gelu_backward`).
    GeluMlp,
    /// Decomposed `SiLU` gated MLP (`silu(gate) * up`, `silu_backward`).
    SiluMlp,
    /// Sparse `MoE` top-$k$ router + frozen 4-bit routed experts + shared `SwiGLU` expert (`router_topk_backward` + `qmv_transposed_4bit`).
    SparseMoe {
        /// Total number of routed experts (`E`).
        num_experts: usize,
        /// Active routed experts selected per token (`k <= E`).
        top_k: usize,
        /// Combine weight scaling factor (`routed_scaling > 0.0`).
        routed_scaling: f32,
        /// Router combine weight normalization (`NormalizedSoftmax` or `ScaledSigmoid`).
        router_mode: RouterTopkMode,
    },
}

/// Complete per-layer attention, rotary, and FFN architecture descriptor (`L179.D`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoraLayerArch {
    /// Attention or recurrent `KDA` block variant.
    pub attention: LoraAttentionVariant,
    /// `1D RoPE` or `3D M-RoPE` rotary embedding mode.
    pub rotary: LoraRotaryMode,
    /// Dense (`SwiGLU` / `GELU` / `SiLU`) or sparse `MoE` FFN variant.
    pub ffn: LoraFfnVariant,
}

impl Default for LoraLayerArch {
    fn default() -> Self {
        Self {
            attention: LoraAttentionVariant::Gqa {
                query_mode: GqaQueryMode::Standard,
            },
            rotary: LoraRotaryMode::Standard1D,
            ffn: LoraFfnVariant::SwiGlu,
        }
    }
}

impl LoraLayerArch {
    /// Compute `(in_features, out_features)` for `target` under this layer architecture.
    #[must_use]
    pub const fn projection_io_dims(
        self,
        target: LoraProjectionTarget,
        h: usize,
        kv: usize,
        inter: usize,
        num_q_heads: usize,
    ) -> (usize, usize) {
        match (self.attention, target) {
            (
                LoraAttentionVariant::Gqa {
                    query_mode: GqaQueryMode::SigmoidQGate,
                },
                LoraProjectionTarget::QProj,
            ) => (h, Q_GATE_EXPANSION_FACTOR * h),
            (
                LoraAttentionVariant::Mla {
                    kv_lora_rank,
                    rope_dim,
                    ..
                },
                LoraProjectionTarget::QProj,
            ) => (h, num_q_heads * (kv_lora_rank + rope_dim)),
            (LoraAttentionVariant::Mla { kv_lora_rank, .. }, LoraProjectionTarget::KProj) => {
                (h, kv_lora_rank)
            }
            (LoraAttentionVariant::Mla { rope_dim, .. }, LoraProjectionTarget::VProj) => {
                (h, rope_dim)
            }
            (LoraAttentionVariant::Mla { kv_lora_rank, .. }, LoraProjectionTarget::OProj) => {
                (num_q_heads * kv_lora_rank, h)
            }
            _ => target.io_dims(h, kv, inter),
        }
    }

    pub(crate) fn validate(self, cfg: &MultiTargetLoraConfig) -> Result<(), String> {
        let mut active_rotary_dim = cfg.rotary_dim();
        match self.attention {
            LoraAttentionVariant::Gqa { .. } => {}
            LoraAttentionVariant::Mla {
                kv_lora_rank,
                rope_dim,
                uncompressed_head_dim,
            } => {
                let latent_out = cfg.num_q_heads.saturating_mul(kv_lora_rank);
                if kv_lora_rank == 0
                    || rope_dim < MIN_ROTARY_DIM
                    || !rope_dim.is_multiple_of(MIN_ROTARY_DIM)
                    || uncompressed_head_dim == 0
                    || latent_out < GROUP_SIZE
                    || !latent_out.is_multiple_of(GROUP_SIZE)
                {
                    return Err(format!(
                        "invalid MLA layer geometry: kv_lora_rank={kv_lora_rank}, rope_dim={rope_dim}, uncompressed_head_dim={uncompressed_head_dim}, num_q_heads={}",
                        cfg.num_q_heads
                    ));
                }
                active_rotary_dim = rope_dim;
            }
            LoraAttentionVariant::Kda {
                gate_rank,
                decay_mode,
                ..
            } => {
                let hd = cfg.head_dim();
                if gate_rank == 0 || hd == 0 || hd > MAX_KDA_HEAD_DIM {
                    return Err(format!(
                        "invalid KDA layer geometry: gate_rank={gate_rank}, head_dim={hd}"
                    ));
                }
                if let KdaDecayMode::BoundedSigmoid { lower_bound } = decay_mode
                    && (!lower_bound.is_finite() || lower_bound >= 0.0)
                {
                    return Err(format!(
                        "KDA BoundedSigmoid lower_bound must be finite and negative, got {lower_bound}"
                    ));
                }
            }
        }
        if let LoraRotaryMode::Multimodal3D {
            section,
            spatial_grid_width,
        } = self.rotary
        {
            let total_pairs = (section[0] as usize)
                .saturating_add(section[1] as usize)
                .saturating_add(section[2] as usize);
            if spatial_grid_width == 0
                || active_rotary_dim < MIN_ROTARY_DIM
                || total_pairs * MIN_ROTARY_DIM != active_rotary_dim
            {
                return Err(format!(
                    "invalid Multimodal3D M-RoPE section {section:?} for rotary_dim={active_rotary_dim}, grid_width={spatial_grid_width}"
                ));
            }
        }
        if let LoraFfnVariant::SparseMoe {
            num_experts,
            top_k,
            routed_scaling,
            ..
        } = self.ffn
            && (num_experts == 0
                || top_k == 0
                || top_k > num_experts
                || !routed_scaling.is_finite()
                || routed_scaling <= 0.0)
        {
            return Err(format!(
                "invalid SparseMoe layer geometry: num_experts={num_experts}, top_k={top_k}, routed_scaling={routed_scaling}"
            ));
        }
        Ok(())
    }
}

/// Frozen auxiliary convolution, decay-gate, recurrent-state, and gated-norm parameters for a `KDA` layer.
#[derive(Debug, Clone)]
pub struct KdaLayerParams {
    /// Causal depthwise `ShortConv1d` taps `[hidden_size * 4]` for queries.
    pub conv_q_weight: Vec<f32>,
    /// Causal `ShortConv1d` bias `[hidden_size]` for queries.
    pub conv_q_bias: Vec<f32>,
    /// Initial `ShortConv1d` history `[hidden_size * 3]` for queries.
    pub conv_q_init: Vec<f32>,
    /// Causal depthwise `ShortConv1d` taps `[hidden_size * 4]` for keys.
    pub conv_k_weight: Vec<f32>,
    /// Causal `ShortConv1d` bias `[hidden_size]` for keys.
    pub conv_k_bias: Vec<f32>,
    /// Initial `ShortConv1d` history `[hidden_size * 3]` for keys.
    pub conv_k_init: Vec<f32>,
    /// Causal depthwise `ShortConv1d` taps `[hidden_size * 4]` for values.
    pub conv_v_weight: Vec<f32>,
    /// Causal `ShortConv1d` bias `[hidden_size]` for values.
    pub conv_v_bias: Vec<f32>,
    /// Initial `ShortConv1d` history `[hidden_size * 3]` for values.
    pub conv_v_init: Vec<f32>,
    /// Frozen 4-bit low-rank decay bottleneck projection `f_a` (`[gate_rank, hidden_size]`).
    pub f_a_proj: FrozenLinear4Bit,
    /// Low-rank decay up-projection matrix `f_b` (`[hidden_size, gate_rank]`).
    pub f_b_weight: Vec<f32>,
    /// Per-head log-decay scale `a_log` (`[num_q_heads]`).
    pub a_log: Vec<f32>,
    /// Per-channel decay bias `dt_bias` (`[hidden_size]`).
    pub dt_bias: Vec<f32>,
    /// Frozen 4-bit step-gate projection `b_proj` (`[num_q_heads, hidden_size]`).
    pub b_proj: FrozenLinear4Bit,
    /// Initial recurrent state `S_0` (`[num_q_heads * head_dim * head_dim]`).
    pub init_state: Vec<f32>,
    /// Frozen 4-bit output norm gate projection `z_proj` (`[hidden_size, hidden_size]`).
    pub z_proj: FrozenLinear4Bit,
    /// Output gated `RMSNorm` weight (`[hidden_size]`).
    pub gated_norm_weight: Vec<f32>,
}

impl KdaLayerParams {
    pub(crate) fn new_seeded(
        seed: u64,
        hidden_size: usize,
        num_heads: usize,
        head_dim: usize,
        gate_rank: usize,
    ) -> Self {
        let base = seed.wrapping_add(SEED_KDA_OFFSET);
        let mk = |off: u64, len: usize, sc: f32| -> Vec<f32> {
            (0..len)
                .map(|i| deterministic_val(base.wrapping_add(off), i, sc))
                .collect()
        };
        let fa_w = mk(10, gate_rank * hidden_size, KDA_PROJ_SCALE);
        let bp_w = mk(11, num_heads * hidden_size, KDA_PROJ_SCALE);
        let zp_w = mk(12, hidden_size * hidden_size, KDA_PROJ_SCALE);
        let gated_norm_weight = (0..hidden_size)
            .map(|i| 1.0_f32 + deterministic_val(base.wrapping_add(13), i, KDA_NORM_SCALE))
            .collect();
        Self {
            conv_q_weight: mk(
                1,
                hidden_size * SHORT_CONV_KERNEL_SIZE,
                KDA_CONV_WEIGHT_SCALE,
            ),
            conv_q_bias: mk(2, hidden_size, KDA_CONV_BIAS_SCALE),
            conv_q_init: mk(3, hidden_size * SHORT_CONV_STATE_LEN, KDA_CONV_STATE_SCALE),
            conv_k_weight: mk(
                4,
                hidden_size * SHORT_CONV_KERNEL_SIZE,
                KDA_CONV_WEIGHT_SCALE,
            ),
            conv_k_bias: mk(5, hidden_size, KDA_CONV_BIAS_SCALE),
            conv_k_init: mk(6, hidden_size * SHORT_CONV_STATE_LEN, KDA_CONV_STATE_SCALE),
            conv_v_weight: mk(
                7,
                hidden_size * SHORT_CONV_KERNEL_SIZE,
                KDA_CONV_WEIGHT_SCALE,
            ),
            conv_v_bias: mk(8, hidden_size, KDA_CONV_BIAS_SCALE),
            conv_v_init: mk(9, hidden_size * SHORT_CONV_STATE_LEN, KDA_CONV_STATE_SCALE),
            f_a_proj: FrozenLinear4Bit::from_f32_weights(&fa_w, gate_rank, hidden_size),
            f_b_weight: mk(14, hidden_size * gate_rank, KDA_FB_SCALE),
            a_log: mk(15, num_heads, KDA_ALOG_SCALE),
            dt_bias: mk(16, hidden_size, KDA_DT_BIAS_SCALE),
            b_proj: FrozenLinear4Bit::from_f32_weights(&bp_w, num_heads, hidden_size),
            init_state: mk(17, num_heads * head_dim * head_dim, KDA_INIT_STATE_SCALE),
            z_proj: FrozenLinear4Bit::from_f32_weights(&zp_w, hidden_size, hidden_size),
            gated_norm_weight,
        }
    }

    pub(crate) fn host_capacity_bytes(&self, f_lin: impl Fn(&FrozenLinear4Bit) -> u64) -> u64 {
        let f32_elems = self.conv_q_weight.capacity()
            + self.conv_q_bias.capacity()
            + self.conv_q_init.capacity()
            + self.conv_k_weight.capacity()
            + self.conv_k_bias.capacity()
            + self.conv_k_init.capacity()
            + self.conv_v_weight.capacity()
            + self.conv_v_bias.capacity()
            + self.conv_v_init.capacity()
            + self.f_b_weight.capacity()
            + self.a_log.capacity()
            + self.dt_bias.capacity()
            + self.init_state.capacity()
            + self.gated_norm_weight.capacity();
        ((f32_elems * F32_BYTES) as u64)
            + f_lin(&self.f_a_proj)
            + f_lin(&self.b_proj)
            + f_lin(&self.z_proj)
    }
}

/// Frozen 4-bit `SwiGLU` expert projections for a routed `SparseMoe` layer (`L179.D`).
#[derive(Debug, Clone)]
pub struct FrozenMoeExpert4Bit {
    /// Frozen 4-bit expert gate projection (`[intermediate_size, hidden_size]`).
    pub gate_proj: FrozenLinear4Bit,
    /// Frozen 4-bit expert up projection (`[intermediate_size, hidden_size]`).
    pub up_proj: FrozenLinear4Bit,
    /// Frozen 4-bit expert down projection (`[hidden_size, intermediate_size]`).
    pub down_proj: FrozenLinear4Bit,
}

/// Per-layer router projection, optional trainable router `LoRA` slot, and frozen 4-bit routed experts.
#[derive(Debug, Clone)]
pub struct MoeLayerParams {
    /// Frozen 4-bit router gate projection (`[num_experts, hidden_size]`).
    pub router_proj: FrozenLinear4Bit,
    /// Optional trainable `LoRA` adapter index in `GpuLoraTrainer::adapters` attached to `router_proj`.
    pub router_lora_slot: Option<usize>,
    /// Frozen 4-bit routed `SwiGLU` experts (`len == num_experts`).
    pub experts: Vec<FrozenMoeExpert4Bit>,
}

impl MoeLayerParams {
    pub(crate) fn new_seeded(
        seed: u64,
        hidden_size: usize,
        intermediate_size: usize,
        num_experts: usize,
        router_lora_slot: Option<usize>,
    ) -> Self {
        let base = seed.wrapping_add(SEED_MOE_OFFSET);
        let mk = |off: u64, len: usize, sc: f32| -> Vec<f32> {
            (0..len)
                .map(|i| deterministic_val(base.wrapping_add(off), i, sc))
                .collect()
        };
        let rw = mk(1, num_experts * hidden_size, MOE_ROUTER_PROJ_SCALE);
        let router_proj = FrozenLinear4Bit::from_f32_weights(&rw, num_experts, hidden_size);
        let mut experts = Vec::with_capacity(num_experts);
        for e_idx in 0..num_experts {
            let e_off = 10 + (e_idx as u64) * SEED_EXPERT_STRIDE;
            let gw = mk(
                e_off,
                intermediate_size * hidden_size,
                MOE_EXPERT_PROJ_SCALE,
            );
            let uw = mk(
                e_off + 1,
                intermediate_size * hidden_size,
                MOE_EXPERT_PROJ_SCALE,
            );
            let dw = mk(
                e_off + 2,
                hidden_size * intermediate_size,
                MOE_EXPERT_PROJ_SCALE,
            );
            experts.push(FrozenMoeExpert4Bit {
                gate_proj: FrozenLinear4Bit::from_f32_weights(&gw, intermediate_size, hidden_size),
                up_proj: FrozenLinear4Bit::from_f32_weights(&uw, intermediate_size, hidden_size),
                down_proj: FrozenLinear4Bit::from_f32_weights(&dw, hidden_size, intermediate_size),
            });
        }
        Self {
            router_proj,
            router_lora_slot,
            experts,
        }
    }

    pub(crate) fn host_capacity_bytes(&self, f_lin: impl Fn(&FrozenLinear4Bit) -> u64) -> u64 {
        let mut total = f_lin(&self.router_proj);
        for exp in &self.experts {
            total += f_lin(&exp.gate_proj) + f_lin(&exp.up_proj) + f_lin(&exp.down_proj);
        }
        total
    }
}
