//! Softcapped `SwiGLU` `MoE` (`SiTU` softcaps) and validated weight containers for
//! [`super::LoopedCoreRunner`] (`Track L198.B`).

use flm_common::{Error, Result, sampling::f64_to_f32_lossy};

use super::{
    attn_rel::{CausalShortConv1d, DynamicRelPosBias},
    attn_res::AttnResWeights,
    gate_recurrence::{InterPassGateBank, stable_sigmoid},
    kv_f32::{ONE_F32, ONE_F64, ZERO_F32, ZERO_F64, ZERO_USIZE, arg_err, checked_mul, shape_err},
};
use crate::arch::inkling::InklingLoopConfig;

/// Applies tanh softcapping `softcap(x, cap) = cap * tanh(x / cap)`.
///
/// # Errors
/// Returns [`Error::InvalidArgument`] if `cap` is non-finite or `<= 0.0`.
#[inline]
pub fn softcap(x: f32, cap: f32) -> Result<f32> {
    if !cap.is_finite() || cap <= ZERO_F32 {
        return Err(arg_err(format!(
            "softcap requires finite cap > 0, got {cap}"
        )));
    }
    Ok(cap * (x / cap).tanh())
}

/// Evaluates softcapped `SwiGLU` (`SiTU`): `silu(softcap(gate, gate_cap)) * softcap(up, up_cap)`.
///
/// # Errors
/// Returns [`Error::InvalidArgument`] if either provided cap is non-finite or `<= 0.0`.
#[inline]
pub fn softcapped_swiglu(
    gate: f32,
    up: f32,
    gate_softcap: Option<f32>,
    up_softcap: Option<f32>,
) -> Result<f32> {
    let gated = match gate_softcap {
        Some(cap) => softcap(gate, cap)?,
        None => gate,
    };
    let lifted = match up_softcap {
        Some(cap) => softcap(up, cap)?,
        None => up,
    };
    Ok(gated * stable_sigmoid(gated) * lifted)
}

/// Evaluates exact `Inkling-2` `SiTU` (`llama.cpp` `LLM_FFN_SITU`):
/// `(beta * tanh(gate / beta)) * sigmoid(gate) * (linear_beta * tanh(up / linear_beta))`.
///
/// Unlike [`softcapped_swiglu`], the logistic gate `sigmoid(gate)` is evaluated on the **raw**
/// `gate` pre-activation rather than the softcapped gate value.
///
/// # Errors
/// Returns [`Error::InvalidArgument`] if either provided cap is non-finite or `<= 0.0`.
#[inline]
pub fn situ_activation(
    gate: f32,
    up: f32,
    beta: Option<f32>,
    linear_beta: Option<f32>,
) -> Result<f32> {
    let capped_gate = match beta {
        Some(cap) => softcap(gate, cap)?,
        None => gate,
    };
    let capped_up = match linear_beta {
        Some(cap) => softcap(up, cap)?,
        None => up,
    };
    Ok(capped_gate * stable_sigmoid(gate) * capped_up)
}

/// Expert selection and normalization strategy for [`SoftcappedSwigluMoeWeights`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RouterKind {
    /// Sigmoid affinity with optional selection bias, normalized top-k, scaled by `route_scale`.
    SigmoidTopK {
        /// Post-normalization scaling multiplier (`8.0` in `Inkling-2-Mini`).
        route_scale: f32,
        /// Whether top-k scores are renormalized to sum to `1.0` before scaling.
        norm_topk: bool,
    },
    /// Softmax top-k routing with optional renormalization and scaling.
    SoftmaxTopK {
        /// Post-normalization scaling multiplier (`1.0` for standard softmax routing).
        route_scale: f32,
        /// Whether top-k probabilities are renormalized to sum to `1.0`.
        norm_topk: bool,
    },
}

/// Stacked `f32` weights for one softcapped `SwiGLU` `MoE` layer.
#[derive(Debug, Clone, PartialEq)]
pub struct SoftcappedSwigluMoeWeights {
    /// Hidden dimension (`d_model`).
    pub hidden_size: usize,
    /// Per-expert intermediate width (`intermediate_size`).
    pub intermediate_size: usize,
    /// Total routed experts (`n_routed_experts`).
    pub n_routed_experts: usize,
    /// Active routed experts selected per token (`num_experts_per_tok`).
    pub top_k: usize,
    /// Routing strategy.
    pub router_kind: RouterKind,
    /// Optional softcap on expert gate projections (`mlp_gate_softcap` / `situ_beta`).
    pub gate_softcap: Option<f32>,
    /// Optional softcap on expert up projections (`mlp_up_softcap` / `situ_linear_beta`).
    pub up_softcap: Option<f32>,
    /// Router projection `[n_routed_experts, hidden_size]`.
    pub router_weight: Vec<f32>,
    /// Optional additive router expert bias `[n_routed_experts]`.
    pub router_bias: Option<Vec<f32>>,
    /// Stacked gate projection `[n_routed_experts, intermediate_size, hidden_size]`.
    pub gate_weights: Vec<f32>,
    /// Stacked up projection `[n_routed_experts, intermediate_size, hidden_size]`.
    pub up_weights: Vec<f32>,
    /// Stacked down projection `[n_routed_experts, hidden_size, intermediate_size]`.
    pub down_weights: Vec<f32>,
}

impl SoftcappedSwigluMoeWeights {
    /// Validates shapes, routing parameters, softcaps, and weight finiteness.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::InvalidArgument`] on mismatch.
    pub fn validate(&self) -> Result<()> {
        if self.hidden_size == ZERO_USIZE
            || self.intermediate_size == ZERO_USIZE
            || self.n_routed_experts == ZERO_USIZE
            || self.top_k == ZERO_USIZE
            || self.top_k > self.n_routed_experts
        {
            return Err(shape_err(format!(
                "invalid MoE geometry: hidden={}, inter={}, routed={}, top_k={}",
                self.hidden_size, self.intermediate_size, self.n_routed_experts, self.top_k
            )));
        }
        if let Some(cap) = self.gate_softcap
            && (!cap.is_finite() || cap <= ZERO_F32)
        {
            return Err(arg_err(format!("invalid gate_softcap: {cap}")));
        }
        if let Some(cap) = self.up_softcap
            && (!cap.is_finite() || cap <= ZERO_F32)
        {
            return Err(arg_err(format!("invalid up_softcap: {cap}")));
        }
        if let RouterKind::SigmoidTopK { route_scale, .. } = self.router_kind
            && (!route_scale.is_finite() || route_scale <= ZERO_F32)
        {
            return Err(arg_err(format!("invalid route_scale: {route_scale}")));
        }
        let router_len = checked_mul(self.n_routed_experts, self.hidden_size, "router_weight")?;
        let expert_mat = checked_mul(self.intermediate_size, self.hidden_size, "expert_mat")?;
        let stacked_len = checked_mul(self.n_routed_experts, expert_mat, "stacked_experts")?;
        if self.router_weight.len() != router_len
            || self.gate_weights.len() != stacked_len
            || self.up_weights.len() != stacked_len
            || self.down_weights.len() != stacked_len
        {
            return Err(shape_err(
                "MoE weight buffer length mismatches declared geometry".to_owned(),
            ));
        }
        if let Some(bias) = &self.router_bias
            && bias.len() != self.n_routed_experts
        {
            return Err(shape_err(format!(
                "router_bias len {} != n_routed_experts {}",
                bias.len(),
                self.n_routed_experts
            )));
        }
        ensure_finite_slice(&self.router_weight, "router_weight")?;
        if let Some(bias) = &self.router_bias {
            ensure_finite_slice(bias, "router_bias")?;
        }
        ensure_finite_slice(&self.gate_weights, "gate_weights")?;
        ensure_finite_slice(&self.up_weights, "up_weights")?;
        ensure_finite_slice(&self.down_weights, "down_weights")
    }

    /// Evaluates the softcapped `SwiGLU` `MoE` block for one normalized token `x_norm`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on slice mismatch.
    pub fn forward_token_into(&self, x_norm: &[f32], out: &mut [f32]) -> Result<()> {
        if x_norm.len() != self.hidden_size || out.len() != self.hidden_size {
            return Err(shape_err(format!(
                "MoE token mismatch: in={}, out={}, expected {}",
                x_norm.len(),
                out.len(),
                self.hidden_size
            )));
        }
        let selected = self.route_token(x_norm)?;
        out.fill(ZERO_F32);
        let expert_stride = checked_mul(self.intermediate_size, self.hidden_size, "expert_stride")?;
        let mut hidden_act = vec![ZERO_F32; self.intermediate_size];
        for (expert_idx, weight) in selected {
            let base = expert_idx * expert_stride;
            let gate_mat = self
                .gate_weights
                .get(base..base + expert_stride)
                .ok_or_else(|| shape_err("gate_weights expert OOB".to_owned()))?;
            let up_mat = self
                .up_weights
                .get(base..base + expert_stride)
                .ok_or_else(|| shape_err("up_weights expert OOB".to_owned()))?;
            let down_mat = self
                .down_weights
                .get(base..base + expert_stride)
                .ok_or_else(|| shape_err("down_weights expert OOB".to_owned()))?;
            for ((g_row, u_row), act_slot) in gate_mat
                .chunks_exact(self.hidden_size)
                .zip(up_mat.chunks_exact(self.hidden_size))
                .zip(hidden_act.iter_mut())
            {
                let mut g_val = ZERO_F32;
                let mut u_val = ZERO_F32;
                for ((&gw, &uw), &xv) in g_row.iter().zip(u_row.iter()).zip(x_norm.iter()) {
                    g_val += gw * xv;
                    u_val += uw * xv;
                }
                *act_slot = softcapped_swiglu(g_val, u_val, self.gate_softcap, self.up_softcap)?;
            }
            for (d_row, dst) in down_mat
                .chunks_exact(self.intermediate_size)
                .zip(out.iter_mut())
            {
                let mut acc = ZERO_F32;
                for (&dw, &av) in d_row.iter().zip(hidden_act.iter()) {
                    acc += dw * av;
                }
                *dst += weight * acc;
            }
        }
        Ok(())
    }

    fn route_token(&self, x_norm: &[f32]) -> Result<Vec<(usize, f32)>> {
        let mut raw_logits = vec![ZERO_F32; self.n_routed_experts];
        matvec(
            &self.router_weight,
            x_norm,
            self.hidden_size,
            &mut raw_logits,
        );
        let mut base_scores = Vec::with_capacity(self.n_routed_experts);
        match self.router_kind {
            RouterKind::SigmoidTopK { .. } => {
                for &logit in &raw_logits {
                    base_scores.push(stable_sigmoid(logit));
                }
            }
            RouterKind::SoftmaxTopK { .. } => {
                let mut max_l = f32::NEG_INFINITY;
                for &logit in &raw_logits {
                    if logit > max_l {
                        max_l = logit;
                    }
                }
                let mut denom = ZERO_F64;
                for &logit in &raw_logits {
                    let exp_val = f64::from(logit - max_l).exp();
                    denom += exp_val;
                    base_scores.push(f64_to_f32_lossy(exp_val, ZERO_F32));
                }
                let inv = f64_to_f32_lossy(ONE_F64 / denom.max(f64::MIN_POSITIVE), ZERO_F32);
                for slot in &mut base_scores {
                    *slot *= inv;
                }
            }
        }
        let mut ranked = Vec::with_capacity(self.n_routed_experts);
        for (idx, &score) in base_scores.iter().enumerate() {
            let selection = match &self.router_bias {
                Some(bias) => {
                    let b = *bias
                        .get(idx)
                        .ok_or_else(|| shape_err("router_bias OOB".to_owned()))?;
                    score + b
                }
                None => score,
            };
            ranked.push((idx, selection, score));
        }
        ranked.sort_by(|lhs, rhs| rhs.1.total_cmp(&lhs.1).then_with(|| lhs.0.cmp(&rhs.0)));
        ranked.truncate(self.top_k);
        let (norm_topk, route_scale) = match self.router_kind {
            RouterKind::SigmoidTopK {
                route_scale,
                norm_topk,
            }
            | RouterKind::SoftmaxTopK {
                route_scale,
                norm_topk,
            } => (norm_topk, route_scale),
        };
        let sum_selected: f64 = ranked.iter().map(|entry| f64::from(entry.2)).sum();
        let inv_sum = if norm_topk && sum_selected > ZERO_F64 {
            f64_to_f32_lossy(ONE_F64 / sum_selected, ONE_F32)
        } else {
            ONE_F32
        };
        Ok(ranked
            .into_iter()
            .map(|(idx, _, score)| (idx, score * inv_sum * route_scale))
            .collect())
    }
}

/// Physical transformer layer weights shared across loop passes (`0..num_physical_layers`).
#[derive(Debug, Clone, PartialEq)]
pub struct PhysicalLayerWeights {
    /// Query head count for this layer.
    pub q_heads: usize,
    /// KV head count for this layer.
    pub kv_heads: usize,
    /// Per-head dimension for this layer.
    pub head_dim: usize,
    /// Pre-attention `RMSNorm` scale `[hidden_size]`.
    pub attn_norm: Vec<f32>,
    /// Query projection `[q_heads * head_dim, hidden_size]`.
    pub q_proj: Vec<f32>,
    /// Key projection `[kv_heads * head_dim, hidden_size]`.
    pub k_proj: Vec<f32>,
    /// Value projection `[kv_heads * head_dim, hidden_size]`.
    pub v_proj: Vec<f32>,
    /// Output projection `[hidden_size, q_heads * head_dim]`.
    pub o_proj: Vec<f32>,
    /// Optional sigmoid attention output gate projection `[q_heads * head_dim, hidden_size]`.
    pub gate_attn_proj: Option<Vec<f32>>,
    /// Shift-invariant zero-`RoPE` dynamic relative position bias.
    pub rel_bias: DynamicRelPosBias,
    /// Causal depthwise short convolution on keys `[kv_heads * head_dim, sconv_kernel_size]`.
    pub k_sconv: CausalShortConv1d,
    /// Causal depthwise short convolution on values `[kv_heads * head_dim, sconv_kernel_size]`.
    pub v_sconv: CausalShortConv1d,
    /// Optional per-head explicit attention sink logit `[q_heads]`.
    pub attn_sink_logits: Option<Vec<f32>>,
    /// Pre-MLP `RMSNorm` scale `[hidden_size]`.
    pub mlp_norm: Vec<f32>,
    /// Softcapped `SwiGLU` `MoE` block weights.
    pub moe: SoftcappedSwigluMoeWeights,
}

impl PhysicalLayerWeights {
    /// Validates all tensor dimensions and finiteness against `config`.
    ///
    /// # Errors
    /// Returns [`Error`] on any dimension mismatch or non-finite weight.
    pub fn validate(&self, config: &InklingLoopConfig, physical_layer: usize) -> Result<()> {
        let (exp_q, exp_kv, exp_hd) = if config.is_physical_layer_local(physical_layer) {
            (
                config.swa_num_attention_heads,
                config.swa_num_key_value_heads,
                config.swa_head_dim,
            )
        } else {
            (
                config.num_attention_heads,
                config.num_key_value_heads,
                config.head_dim,
            )
        };
        if self.q_heads != exp_q || self.kv_heads != exp_kv || self.head_dim != exp_hd {
            return Err(shape_err(format!(
                "physical layer {physical_layer} head geometry mismatch"
            )));
        }
        let hidden_dim = config.hidden_size;
        let q_dim = checked_mul(self.q_heads, self.head_dim, "q_dim")?;
        let kv_dim = checked_mul(self.kv_heads, self.head_dim, "kv_dim")?;
        if self.attn_norm.len() != hidden_dim
            || self.mlp_norm.len() != hidden_dim
            || self.q_proj.len() != checked_mul(q_dim, hidden_dim, "q_proj")?
            || self.k_proj.len() != checked_mul(kv_dim, hidden_dim, "k_proj")?
            || self.v_proj.len() != checked_mul(kv_dim, hidden_dim, "v_proj")?
            || self.o_proj.len() != checked_mul(hidden_dim, q_dim, "o_proj")?
        {
            return Err(shape_err(format!(
                "physical layer {physical_layer} projection length mismatch"
            )));
        }
        if let Some(gate) = &self.gate_attn_proj
            && gate.len() != checked_mul(q_dim, hidden_dim, "gate_attn_proj")?
        {
            return Err(shape_err(format!(
                "physical layer {physical_layer} gate_attn_proj mismatch"
            )));
        }
        if let Some(sinks) = &self.attn_sink_logits
            && sinks.len() != self.q_heads
        {
            return Err(shape_err(format!(
                "physical layer {physical_layer} attn_sink_logits mismatch"
            )));
        }
        self.rel_bias.validate()?;
        if self.rel_bias.num_heads != self.q_heads
            || self.rel_bias.hidden_size != hidden_dim
            || self.rel_bias.d_rel != config.d_rel
            || self.rel_bias.rel_extent != config.rel_extent
        {
            return Err(shape_err(format!(
                "physical layer {physical_layer} rel_bias mismatches config"
            )));
        }
        self.k_sconv.validate()?;
        self.v_sconv.validate()?;
        if self.k_sconv.channels != kv_dim
            || self.v_sconv.channels != kv_dim
            || self.k_sconv.kernel_size != config.sconv_kernel_size
            || self.v_sconv.kernel_size != config.sconv_kernel_size
        {
            return Err(shape_err(format!(
                "physical layer {physical_layer} sconv dimensions mismatch config"
            )));
        }
        self.moe.validate()?;
        if self.moe.hidden_size != hidden_dim
            || self.moe.intermediate_size != config.intermediate_size
            || self.moe.n_routed_experts != config.n_routed_experts
            || self.moe.top_k != config.num_experts_per_tok
        {
            return Err(shape_err(format!(
                "physical layer {physical_layer} MoE mismatches config"
            )));
        }
        Ok(())
    }
}

/// Complete host-resident weights for a looped zero-`RoPE` transformer (`Inkling-2-Mini`).
#[derive(Debug, Clone, PartialEq)]
pub struct LoopedModelWeights {
    /// Validated architecture & loop schedule configuration.
    pub config: InklingLoopConfig,
    /// Token embeddings `[vocab_size, hidden_size]`.
    pub embed: Vec<f32>,
    /// Optional post-embedding `RMSNorm` scale `[hidden_size]`.
    pub embed_norm: Option<Vec<f32>>,
    /// Physical weight layers (`len == config.num_physical_layers`).
    pub physical_layers: Vec<PhysicalLayerWeights>,
    /// Per-pass gated inter-pass recurrence bank (`len == config.schedule.num_passes`).
    pub inter_pass_gates: InterPassGateBank,
    /// Optional `AttnRes` depth query bank (required iff `config.attn_res.enabled`).
    pub attn_res_weights: Option<AttnResWeights>,
    /// Final `RMSNorm` scale `[hidden_size]`.
    pub final_norm: Vec<f32>,
    /// Unembedding head `[vocab_size, hidden_size]`.
    pub lm_head: Vec<f32>,
}

impl LoopedModelWeights {
    /// Validates every weight matrix and config invariant loudly.
    ///
    /// # Errors
    /// Returns [`Error`] on missing/mismatched tensor shapes or invalid config.
    pub fn validate(&self) -> Result<()> {
        let hidden_dim = self.config.hidden_size;
        let embed_len = checked_mul(self.config.vocab_size, hidden_dim, "embed")?;
        if self.embed.len() != embed_len || self.lm_head.len() != embed_len {
            return Err(shape_err(
                "embed or lm_head length mismatches vocab_size * hidden_size".to_owned(),
            ));
        }
        if let Some(en) = &self.embed_norm
            && en.len() != hidden_dim
        {
            return Err(shape_err(
                "embed_norm length mismatches hidden_size".to_owned(),
            ));
        }
        if self.final_norm.len() != hidden_dim {
            return Err(shape_err(
                "final_norm length mismatches hidden_size".to_owned(),
            ));
        }
        if self.physical_layers.len() != self.config.num_physical_layers {
            return Err(shape_err(format!(
                "physical_layers len {} != expected {}",
                self.physical_layers.len(),
                self.config.num_physical_layers
            )));
        }
        for (phys_idx, layer) in self.physical_layers.iter().enumerate() {
            layer.validate(&self.config, phys_idx)?;
        }
        if self.inter_pass_gates.num_passes() != self.config.schedule.num_passes
            || self.inter_pass_gates.hidden_size() != hidden_dim
            || self.inter_pass_gates.gate_rank() != self.config.schedule.gate_rank
        {
            return Err(shape_err(
                "inter_pass_gates mismatches LoopSchedule or hidden_size".to_owned(),
            ));
        }
        match (self.config.attn_res.enabled, &self.attn_res_weights) {
            (true, Some(w)) => {
                w.validate()?;
                if w.hidden_size != hidden_dim
                    || w.logical_layers != self.config.logical_layer_count()
                {
                    return Err(shape_err(
                        "attn_res_weights mismatches hidden_size or logical_layer_count".to_owned(),
                    ));
                }
            }
            (true, None) => {
                return Err(Error::MissingTensor(
                    "attn_res is enabled in config but attn_res_weights is None".to_owned(),
                ));
            }
            (false, Some(_)) => {
                return Err(Error::Config(
                    "attn_res_weights provided while attn_res.enabled == false".to_owned(),
                ));
            }
            (false, None) => {}
        }
        Ok(())
    }
}

pub(super) fn matvec(weight: &[f32], input: &[f32], in_dim: usize, out: &mut [f32]) {
    for (row, dst) in weight.chunks_exact(in_dim).zip(out.iter_mut()) {
        let mut acc = ZERO_F32;
        for (&w, &x) in row.iter().zip(input.iter()) {
            acc += w * x;
        }
        *dst = acc;
    }
}

pub(super) fn rms_norm_weighted(
    x: &[f32],
    weight: &[f32],
    eps: f64,
    out: &mut [f32],
) -> Result<()> {
    let len_u32 = u32::try_from(x.len())
        .map_err(|err| arg_err(format!("rms_norm len exceeds u32: {err}")))?;
    let mut sum_sq = ZERO_F64;
    for &val in x {
        let vf = f64::from(val);
        sum_sq += vf * vf;
    }
    let inv_rms = f64_to_f32_lossy(
        ONE_F64 / (sum_sq / f64::from(len_u32) + eps).sqrt(),
        ONE_F32,
    );
    for ((&xv, &wv), dst) in x.iter().zip(weight.iter()).zip(out.iter_mut()) {
        *dst = xv * inv_rms * wv;
    }
    Ok(())
}

fn ensure_finite_slice(slice: &[f32], label: &str) -> Result<()> {
    if slice.iter().any(|val| !val.is_finite()) {
        return Err(arg_err(format!(
            "tensor '{label}' contains non-finite value"
        )));
    }
    Ok(())
}
